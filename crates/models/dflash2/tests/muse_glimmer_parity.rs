//! End-to-end DFlash-2 parity and alignment verification for the
//! `meta-models/Muse-Glimmer-1.5-30B-assistant` contract:
//!
//! 1. Synthetic unquantized BF16 `DFlash2DraftModel` checkpoint with an
//!    unaligned safetensors header (`(8 + header_bytes) % 16 == 8`), matching
//!    `conv_kernel_size = 2`, `conv_group_size = 16`, `selector_rank = 256`,
//!    `selector_top_k = 16`, `sliding_window = 2048`, `num_attention_heads = 32`,
//!    `num_key_value_heads = 8`, `head_dim = 128`, `num_target_layers = 52`,
//!    `target_layer_ids = [1, 13, 25, 37, 49]`, and `block_size = 16`.
//! 2. `Drafter::open` + `Drafter::upload` via aligned `PreadTransport` with
//!    zero double-residency (`staging_bytes == largest_tensor.length`) and
//!    bit-exact upload of unquantized BF16 tensors.
//! 3. `TargetVocabulary::from_metal(MetalVocabularyRef { .. })` verifying:
//!    - `draftEmbeddingNorm = false` (scaling target embedding norms changes
//!      draft logits rather than cancelling out),
//!    - `draftSoftcap = false` (raw logits with `|logit| > 20.0` pass through
//!      un-softcapped).
//! 4. Full draft-logit parity (`15 * vocab_size` mask rows) and selector
//!    candidate/unary/pair score parity against an independent CPU FP32
//!    reference matching upstream `DFlash2DraftModel`.

mod support;

use std::io::Write;
use std::path::PathBuf;

use dflash2::ledger::Header;
use dflash2::model::{
    CAPTURE_PROJECTION, FINAL_NORM, HIDDEN_NORM, PREDECESSOR_CODEBOOK, SELECTOR_PROJECTION,
    SUCCESSOR_CODEBOOK,
};
use dflash2::quant::{f32_to_bf16_rne, quantize_bf16_to_q4g64, should_quantize_bf16_tensor};
use dflash2::{
    Drafter, LayerTensors, MetalVocabHead, MetalVocabularyRef, TargetVocabulary,
    STANDALONE_DRAFTER_KERNELS,
};
use metal::dflash::{DraftAttentionShape, RMS_EPSILON};
use metal::nn::{
    Device, EmbedWeight, HardwareTier, LinearScratch, LinearWeight, WeightFormat,
    EMBED_GATHER_BF16_KERNEL, F32_TO_BF16_KERNEL, F32_TO_F16_KERNEL,
};
use serde_json::{json, Value};
use support::{TempDir, Tensor};

const HIDDEN_SIZE: usize = 128;
const INTERMEDIATE_SIZE: usize = 256;
const NUM_HIDDEN_LAYERS: usize = 1;
const NUM_TARGET_LAYERS: usize = 52;
const TARGET_LAYER_IDS: [usize; 5] = [1, 13, 25, 37, 49];
const QUERY_HEADS: usize = 32;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const QUERY_DIM: usize = QUERY_HEADS * HEAD_DIM;
const KV_DIM: usize = KV_HEADS * HEAD_DIM;
const BLOCK_SIZE: usize = 16;
const PROPOSALS: usize = BLOCK_SIZE - 1;
const SLIDING_WINDOW: usize = 2048;
const CONV_STAGES: usize = 2;
const CONV_KERNEL_SIZE: usize = 2;
const CONV_GROUP_SIZE: usize = 16;
const CONV_GROUPS: usize = HIDDEN_SIZE / CONV_GROUP_SIZE;
const DYNAMIC_WIDTH: usize = CONV_STAGES * CONV_KERNEL_SIZE * CONV_GROUPS;
const SELECTOR_RANK: usize = 256;
const SELECTOR_TOP_K: usize = 16;
const VOCAB_SIZE: usize = 64;
const MASK_TOKEN_ID: u32 = 63;
const ROPE_THETA: f32 = 500_000.0;
const CONTEXT_ROWS: usize = 4;

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = ((state & 0x00ff_ffff) as f32 / (0x0080_0000 as f32)) - 1.0;
            unit * scale
        })
        .collect()
}

fn f32s_to_bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for &v in values {
        bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    bytes
}

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
        .collect()
}

/// Dequantize a BF16 weight matrix the exact same way `Drafter::upload` stores it:
/// online Q4G64 where `should_quantize_bf16_tensor` holds, raw BF16 otherwise.
fn effective_resident_weight_f32(
    name: &str,
    bf16_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    if !should_quantize_bf16_tensor(name, out_features, in_features) {
        return bf16_bytes_to_f32(bf16_bytes);
    }
    let (packed, scales, biases) =
        quantize_bf16_to_q4g64(bf16_bytes, out_features, in_features).expect("q4g64 quantize");
    let groups = in_features / 64;
    let packed_row_bytes = (in_features / 8) * 4;
    let meta_row_bytes = groups * 2;
    let mut out = vec![0.0f32; out_features * in_features];
    for r in 0..out_features {
        let p_row = &packed[r * packed_row_bytes..(r + 1) * packed_row_bytes];
        let s_row = &scales[r * meta_row_bytes..(r + 1) * meta_row_bytes];
        let b_row = &biases[r * meta_row_bytes..(r + 1) * meta_row_bytes];
        for g in 0..groups {
            let s = bf16_to_f32(u16::from_le_bytes([s_row[2 * g], s_row[2 * g + 1]]));
            let b = bf16_to_f32(u16::from_le_bytes([b_row[2 * g], b_row[2 * g + 1]]));
            for w in 0..8 {
                let off = (g * 8 + w) * 4;
                let word = u32::from_le_bytes([
                    p_row[off],
                    p_row[off + 1],
                    p_row[off + 2],
                    p_row[off + 3],
                ]);
                for n in 0..8 {
                    let q = ((word >> (n * 4)) & 0x0f) as f32;
                    out[r * in_features + g * 64 + w * 8 + n] = q * s + b;
                }
            }
        }
    }
    out
}

/// Write a safetensors file padded via `__metadata__.pad` so `(8 + header_bytes) % 16 == 8`.
fn write_unaligned_checkpoint(dir: &std::path::Path, tensors: &[Tensor]) -> (PathBuf, usize) {
    let build_header = |pad_len: usize| -> String {
        let mut header = serde_json::Map::new();
        header.insert(
            "__metadata__".to_string(),
            json!({ "format": "pt", "pad": "x".repeat(pad_len) }),
        );
        let mut cursor = 0usize;
        for t in tensors {
            let end = cursor + t.bytes.len();
            header.insert(
                t.name.clone(),
                json!({
                    "dtype": t.dtype,
                    "shape": t.shape,
                    "data_offsets": [cursor, end],
                }),
            );
            cursor = end;
        }
        serde_json::to_string(&Value::Object(header)).expect("header json")
    };

    let base_len = build_header(0).len();
    let rem = (8 + base_len) % 16;
    let pad_len = (8 + 16 - rem) % 16;
    let header_text = build_header(pad_len);
    let data_base = 8 + header_text.len();
    assert_eq!(
        data_base % 16,
        8,
        "synthetic shard must have data_base % 16 == 8"
    );

    let path = dir.join("model.safetensors");
    let mut file = std::fs::File::create(&path).expect("create checkpoint");
    file.write_all(&(header_text.len() as u64).to_le_bytes())
        .expect("write header length");
    file.write_all(header_text.as_bytes())
        .expect("write header json");
    for t in tensors {
        file.write_all(&t.bytes).expect("write tensor payload");
    }
    file.flush().expect("flush checkpoint");
    (path, data_base)
}

fn matmul_row_major(x: &[f32], w: &[f32], rows: usize, out_f: usize, in_f: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_f];
    for r in 0..rows {
        let xr = &x[r * in_f..(r + 1) * in_f];
        for o in 0..out_f {
            let wr = &w[o * in_f..(o + 1) * in_f];
            let mut acc = 0.0f64;
            for k in 0..in_f {
                acc += (xr[k] as f64) * (wr[k] as f64);
            }
            out[r * out_f + o] = acc as f32;
        }
    }
    out
}

fn rmsnorm(x: &[f32], w: &[f32], rows: usize, width: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    for r in 0..rows {
        let xr = &x[r * width..(r + 1) * width];
        let sq: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0f64 / ((sq / width as f64) + RMS_EPSILON as f64).sqrt();
        for c in 0..width {
            out[r * width + c] = ((xr[c] as f64) * inv * (w[c] as f64)) as f32;
        }
    }
    out
}

fn conv_stage_ref(
    input: &[f32],
    base: &[f32],
    dynamic: &[f32],
    residual: Option<&[f32]>,
    rows: usize,
    stage: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * HIDDEN_SIZE];
    for r in 0..rows {
        for c in 0..HIDDEN_SIZE {
            let group = c / CONV_GROUP_SIZE;
            let mut acc = 0.0f64;
            for tap in 0..CONV_KERNEL_SIZE {
                if tap > r {
                    continue;
                }
                let bw = base[(stage * CONV_KERNEL_SIZE + tap) * HIDDEN_SIZE + c] as f64;
                let dyn_w = dynamic[r * DYNAMIC_WIDTH
                    + stage * CONV_KERNEL_SIZE * CONV_GROUPS
                    + tap * CONV_GROUPS
                    + group] as f64;
                let xv = input[(r - tap) * HIDDEN_SIZE + c] as f64;
                acc += (bw + dyn_w) * xv;
            }
            if let Some(res) = residual {
                acc += res[r * HIDDEN_SIZE + c] as f64;
            }
            out[r * HIDDEN_SIZE + c] = acc as f32;
        }
    }
    out
}

fn apply_rope_rotate_half(x: &mut [f32], rows: usize, heads: usize, start_pos: usize) {
    let pairs = HEAD_DIM / 2;
    let inv_freq: Vec<f32> = (0..pairs)
        .map(|p| ROPE_THETA.powf(-(2.0 * p as f32) / HEAD_DIM as f32))
        .collect();
    for r in 0..rows {
        let pos = (start_pos + r) as f32;
        for h in 0..heads {
            let base = (r * heads + h) * HEAD_DIM;
            for d in 0..pairs {
                let angle = pos * inv_freq[d];
                let (s, c) = angle.sin_cos();
                let x0 = x[base + d];
                let x1 = x[base + d + pairs];
                x[base + d] = x0 * c - x1 * s;
                x[base + d + pairs] = x1 * c + x0 * s;
            }
        }
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice lengths must match");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn open_test_device() -> Option<Device> {
    let probe = Device::open(&[]).ok()?;
    let tier = HardwareTier::from_device(&probe);
    let mut kernels =
        metal::nn::required_linear_kernels(&[WeightFormat::Q4G64, WeightFormat::Bf16], tier, false);
    for &k in STANDALONE_DRAFTER_KERNELS {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    for k in [
        EMBED_GATHER_BF16_KERNEL,
        F32_TO_F16_KERNEL,
        F32_TO_BF16_KERNEL,
        "dflash_select_candidates",
        "dflash_select_edges",
    ] {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    Device::open(&kernels).ok()
}

struct SyntheticWeights {
    input_norm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    attn_conv_base: Vec<f32>,
    attn_conv_proj: Vec<f32>,
    o_proj: Vec<f32>,
    post_attn_norm: Vec<f32>,
    mlp_conv_base: Vec<f32>,
    mlp_conv_proj: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
    fc: Vec<f32>,
    hidden_norm: Vec<f32>,
    final_norm: Vec<f32>,
    selector_proj: Vec<f32>,
    pred_codebook: Vec<f32>,
    succ_codebook: Vec<f32>,
}

fn build_fixture(dir: &TempDir) -> (PathBuf, usize, SyntheticWeights, Vec<(String, Vec<u8>)>) {
    let mut value = support::default_config_value();
    value["hidden_size"] = json!(HIDDEN_SIZE);
    value["intermediate_size"] = json!(INTERMEDIATE_SIZE);
    value["num_hidden_layers"] = json!(NUM_HIDDEN_LAYERS);
    value["num_attention_heads"] = json!(QUERY_HEADS);
    value["num_key_value_heads"] = json!(KV_HEADS);
    value["num_target_layers"] = json!(NUM_TARGET_LAYERS);
    value["sliding_window"] = json!(SLIDING_WINDOW);
    value["vocab_size"] = json!(VOCAB_SIZE);
    value["rope_parameters"] = json!({ "rope_theta": ROPE_THETA, "rope_type": "default" });
    value
        .as_object_mut()
        .expect("config object")
        .remove("quantization_config");
    value["dflash_config"] = json!({
        "block_size": BLOCK_SIZE,
        "conv_group_size": CONV_GROUP_SIZE,
        "conv_kernel_size": CONV_KERNEL_SIZE,
        "mask_token_id": MASK_TOKEN_ID,
        "selector_rank": SELECTOR_RANK,
        "selector_top_k": SELECTOR_TOP_K,
        "target_layer_ids": TARGET_LAYER_IDS,
    });
    support::write_config_value(dir.path(), &value);

    let names = LayerTensors::new(0);
    let mut tensors = Vec::new();
    let mut raw_exact = Vec::new();
    let mut add =
        |name: String, shape: &[usize], seed: u64, scale: f32, keep_raw: bool| -> Vec<f32> {
            let len: usize = shape.iter().product();
            let vals = det_vec(len, seed, scale);
            let bytes = f32s_to_bf16_bytes(&vals);
            if keep_raw {
                raw_exact.push((name.clone(), bytes.clone()));
            }
            let eff = if shape.len() == 2 {
                effective_resident_weight_f32(&name, &bytes, shape[0], shape[1])
            } else {
                bf16_bytes_to_f32(&bytes)
            };
            tensors.push(Tensor {
                name,
                dtype: "BF16".to_string(),
                shape: shape.to_vec(),
                bytes,
            });
            eff
        };

    let capture_in = TARGET_LAYER_IDS.len() * HIDDEN_SIZE;
    let w = SyntheticWeights {
        input_norm: add(names.input_norm(), &[HIDDEN_SIZE], 1, 0.8, true),
        q_proj: add(names.q_proj(), &[QUERY_DIM, HIDDEN_SIZE], 2, 0.08, false),
        k_proj: add(names.k_proj(), &[KV_DIM, HIDDEN_SIZE], 3, 0.08, false),
        v_proj: add(names.v_proj(), &[KV_DIM, HIDDEN_SIZE], 4, 0.08, false),
        q_norm: add(names.q_norm(), &[HEAD_DIM], 5, 0.9, true),
        k_norm: add(names.k_norm(), &[HEAD_DIM], 6, 0.9, true),
        attn_conv_base: add(
            names.attention_conv_base(),
            &[CONV_STAGES, CONV_KERNEL_SIZE, HIDDEN_SIZE],
            7,
            0.12,
            true,
        ),
        attn_conv_proj: add(
            names.attention_conv_projection(),
            &[DYNAMIC_WIDTH, HIDDEN_SIZE],
            8,
            0.05,
            false,
        ),
        o_proj: add(names.o_proj(), &[HIDDEN_SIZE, QUERY_DIM], 9, 0.04, false),
        post_attn_norm: add(names.post_attention_norm(), &[HIDDEN_SIZE], 10, 0.8, true),
        mlp_conv_base: add(
            names.mlp_conv_base(),
            &[CONV_STAGES, CONV_KERNEL_SIZE, HIDDEN_SIZE],
            11,
            0.12,
            true,
        ),
        mlp_conv_proj: add(
            names.mlp_conv_projection(),
            &[DYNAMIC_WIDTH, HIDDEN_SIZE],
            12,
            0.05,
            false,
        ),
        gate_proj: add(
            names.gate_proj(),
            &[INTERMEDIATE_SIZE, HIDDEN_SIZE],
            13,
            0.07,
            false,
        ),
        up_proj: add(
            names.up_proj(),
            &[INTERMEDIATE_SIZE, HIDDEN_SIZE],
            14,
            0.07,
            false,
        ),
        down_proj: add(
            names.down_proj(),
            &[HIDDEN_SIZE, INTERMEDIATE_SIZE],
            15,
            0.07,
            false,
        ),
        fc: add(
            CAPTURE_PROJECTION.to_string(),
            &[HIDDEN_SIZE, capture_in],
            16,
            0.04,
            false,
        ),
        hidden_norm: add(HIDDEN_NORM.to_string(), &[HIDDEN_SIZE], 17, 0.8, true),
        final_norm: add(FINAL_NORM.to_string(), &[HIDDEN_SIZE], 18, 0.9, true),
        selector_proj: add(
            SELECTOR_PROJECTION.to_string(),
            &[SELECTOR_RANK, HIDDEN_SIZE],
            19,
            0.06,
            false,
        ),
        pred_codebook: add(
            PREDECESSOR_CODEBOOK.to_string(),
            &[VOCAB_SIZE, SELECTOR_RANK],
            20,
            0.06,
            true,
        ),
        succ_codebook: add(
            SUCCESSOR_CODEBOOK.to_string(),
            &[VOCAB_SIZE, SELECTOR_RANK],
            21,
            0.06,
            true,
        ),
    };

    let (ckpt_path, data_base) = write_unaligned_checkpoint(dir.path(), &tensors);
    (ckpt_path, data_base, w, raw_exact)
}

fn cpu_select_edges_for_ids(
    w: &SyntheticWeights,
    sel_h: &[f32],
    anchor: usize,
    ids: &[u32],
) -> Vec<f32> {
    let mut edge_pairs = vec![0.0f32; PROPOSALS * SELECTOR_TOP_K * SELECTOR_TOP_K];
    for p in 0..PROPOSALS {
        let rh = &sel_h[(p + 1) * SELECTOR_RANK..(p + 2) * SELECTOR_RANK];
        for pi in 0..SELECTOR_TOP_K {
            let pred_tok = if p == 0 {
                anchor
            } else {
                ids[(p - 1) * SELECTOR_TOP_K + pi] as usize
            };
            for si in 0..SELECTOR_TOP_K {
                let succ_tok = ids[p * SELECTOR_TOP_K + si] as usize;
                let mut dot = 0.0f64;
                for (d, &rh_val) in rh.iter().enumerate() {
                    let pv = w.pred_codebook[pred_tok * SELECTOR_RANK + d] as f64;
                    let sv = w.succ_codebook[succ_tok * SELECTOR_RANK + d] as f64;
                    dot += (pv * rh_val as f64) * sv;
                }
                edge_pairs[p * SELECTOR_TOP_K * SELECTOR_TOP_K + pi * SELECTOR_TOP_K + si] =
                    dot as f32;
            }
        }
    }
    edge_pairs
}

#[allow(clippy::too_many_arguments)]
fn cpu_reference_forward_and_select(
    w: &SyntheticWeights,
    embed_f32: &[f32],
    head_f32: &[f32],
    capture_rows: &[f32],
    tokens: &[u32],
) -> (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>) {
    // 1. Committed context rings from `capture_rows` (`[CONTEXT_ROWS, capture_in]`).
    let capture_in = TARGET_LAYER_IDS.len() * HIDDEN_SIZE;
    let projected_ctx =
        matmul_row_major(capture_rows, &w.fc, CONTEXT_ROWS, HIDDEN_SIZE, capture_in);
    let ctx_hidden = rmsnorm(&projected_ctx, &w.hidden_norm, CONTEXT_ROWS, HIDDEN_SIZE);
    let mut ctx_k = matmul_row_major(&ctx_hidden, &w.k_proj, CONTEXT_ROWS, KV_DIM, HIDDEN_SIZE);
    let ctx_v = matmul_row_major(&ctx_hidden, &w.v_proj, CONTEXT_ROWS, KV_DIM, HIDDEN_SIZE);
    ctx_k = rmsnorm(&ctx_k, &w.k_norm, CONTEXT_ROWS * KV_HEADS, HEAD_DIM);
    apply_rope_rotate_half(&mut ctx_k, CONTEXT_ROWS, KV_HEADS, 0);

    // 2. Raw stored embedding lookup (draftEmbeddingNorm = false).
    let rows = BLOCK_SIZE;
    let mut hidden = vec![0.0f32; rows * HIDDEN_SIZE];
    for (r, &tok) in tokens.iter().enumerate() {
        let src = &embed_f32[tok as usize * HIDDEN_SIZE..(tok as usize + 1) * HIDDEN_SIZE];
        hidden[r * HIDDEN_SIZE..(r + 1) * HIDDEN_SIZE].copy_from_slice(src);
    }

    // 3. Layer 0: attention conv + GQA-4 non-causal sliding-window attention + residual conv.
    let norm0 = rmsnorm(&hidden, &w.input_norm, rows, HIDDEN_SIZE);
    let dyn_attn = matmul_row_major(&norm0, &w.attn_conv_proj, rows, DYNAMIC_WIDTH, HIDDEN_SIZE);
    let conv0 = conv_stage_ref(&norm0, &w.attn_conv_base, &dyn_attn, None, rows, 0);
    let mut q = matmul_row_major(&conv0, &w.q_proj, rows, QUERY_DIM, HIDDEN_SIZE);
    let mut k = matmul_row_major(&conv0, &w.k_proj, rows, KV_DIM, HIDDEN_SIZE);
    let v = matmul_row_major(&conv0, &w.v_proj, rows, KV_DIM, HIDDEN_SIZE);
    q = rmsnorm(&q, &w.q_norm, rows * QUERY_HEADS, HEAD_DIM);
    k = rmsnorm(&k, &w.k_norm, rows * KV_HEADS, HEAD_DIM);
    apply_rope_rotate_half(&mut q, rows, QUERY_HEADS, CONTEXT_ROWS);
    apply_rope_rotate_half(&mut k, rows, KV_HEADS, CONTEXT_ROWS);

    let repeat = QUERY_HEADS / KV_HEADS;
    let total_kv = CONTEXT_ROWS + rows;
    let scale = 1.0f64 / (HEAD_DIM as f64).sqrt();
    let mut attn_out = vec![0.0f32; rows * QUERY_DIM];
    for r in 0..rows {
        for qh in 0..QUERY_HEADS {
            let kvh = qh / repeat;
            let qr = &q[(r * QUERY_HEADS + qh) * HEAD_DIM..(r * QUERY_HEADS + qh + 1) * HEAD_DIM];
            let mut scores = Vec::with_capacity(total_kv);
            let mut max_s = f64::NEG_INFINITY;
            for kv_t in 0..total_kv {
                let kr = if kv_t < CONTEXT_ROWS {
                    &ctx_k
                        [(kv_t * KV_HEADS + kvh) * HEAD_DIM..(kv_t * KV_HEADS + kvh + 1) * HEAD_DIM]
                } else {
                    let bt = kv_t - CONTEXT_ROWS;
                    &k[(bt * KV_HEADS + kvh) * HEAD_DIM..(bt * KV_HEADS + kvh + 1) * HEAD_DIM]
                };
                let mut dot = 0.0f64;
                for d in 0..HEAD_DIM {
                    dot += (qr[d] as f64) * (kr[d] as f64);
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let denom: f64 = exps.iter().sum();
            let out_r = &mut attn_out
                [(r * QUERY_HEADS + qh) * HEAD_DIM..(r * QUERY_HEADS + qh + 1) * HEAD_DIM];
            for d in 0..HEAD_DIM {
                let mut acc = 0.0f64;
                for (kv_t, &e) in exps.iter().enumerate() {
                    let vv = if kv_t < CONTEXT_ROWS {
                        ctx_v[(kv_t * KV_HEADS + kvh) * HEAD_DIM + d]
                    } else {
                        let bt = kv_t - CONTEXT_ROWS;
                        v[(bt * KV_HEADS + kvh) * HEAD_DIM + d]
                    };
                    acc += (e / denom) * (vv as f64);
                }
                out_r[d] = acc as f32;
            }
        }
    }

    let o_out = matmul_row_major(&attn_out, &w.o_proj, rows, HIDDEN_SIZE, QUERY_DIM);
    let resid = conv_stage_ref(&o_out, &w.attn_conv_base, &dyn_attn, Some(&hidden), rows, 1);

    // 4. MLP conv + SwiGLU + residual conv.
    let norm1 = rmsnorm(&resid, &w.post_attn_norm, rows, HIDDEN_SIZE);
    let dyn_mlp = matmul_row_major(&norm1, &w.mlp_conv_proj, rows, DYNAMIC_WIDTH, HIDDEN_SIZE);
    let conv_m0 = conv_stage_ref(&norm1, &w.mlp_conv_base, &dyn_mlp, None, rows, 0);
    let gate = matmul_row_major(&conv_m0, &w.gate_proj, rows, INTERMEDIATE_SIZE, HIDDEN_SIZE);
    let up = matmul_row_major(&conv_m0, &w.up_proj, rows, INTERMEDIATE_SIZE, HIDDEN_SIZE);
    let act: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let sig = 1.0f32 / (1.0f32 + (-g).exp());
            (g * sig) * u
        })
        .collect();
    let down = matmul_row_major(&act, &w.down_proj, rows, HIDDEN_SIZE, INTERMEDIATE_SIZE);
    let hidden_out = conv_stage_ref(&down, &w.mlp_conv_base, &dyn_mlp, Some(&resid), rows, 1);

    // 5. Final RMSNorm, selector projection, and un-softcapped linear head (draftSoftcap = false).
    let final_h = rmsnorm(&hidden_out, &w.final_norm, rows, HIDDEN_SIZE);
    let sel_h = matmul_row_major(&final_h, &w.selector_proj, rows, SELECTOR_RANK, HIDDEN_SIZE);
    let mask_h = &final_h[HIDDEN_SIZE..];
    let logits = matmul_row_major(mask_h, head_f32, PROPOSALS, VOCAB_SIZE, HIDDEN_SIZE);

    // 6. Selector top-k ids & unary scores.
    let mut ids = Vec::with_capacity(PROPOSALS * SELECTOR_TOP_K);
    let mut unary = Vec::with_capacity(PROPOSALS * SELECTOR_TOP_K);
    for p in 0..PROPOSALS {
        let mut pairs_idx: Vec<(usize, f32)> = (0..VOCAB_SIZE)
            .map(|v| (v, logits[p * VOCAB_SIZE + v]))
            .collect();
        pairs_idx.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(tok, score) in pairs_idx.iter().take(SELECTOR_TOP_K) {
            ids.push(tok as u32);
            unary.push(score);
        }
    }

    (logits, sel_h, ids, unary)
}

#[test]
fn muse_glimmer_unaligned_shard_metal_vocab_and_draft_logit_parity() {
    let Some(device) = open_test_device() else {
        return;
    };
    let dir = TempDir::new("muse-glimmer-parity");
    let (ckpt_path, data_base, weights, raw_exact) = build_fixture(&dir);

    // 1. Verify synthetic unaligned safetensors header (`data_base % 16 == 8`).
    let header = Header::read(&ckpt_path).expect("read unaligned header");
    assert_eq!(header.payload_base(), data_base);
    assert_eq!(header.payload_base() % 16, 8);
    assert!(!header.is_payload_aligned());

    // 2. Open and upload via PreadTransport with zero double-residency.
    let mut drafter = Drafter::open(dir.path()).expect("open drafter");
    assert_eq!(
        drafter.staging_bytes(),
        drafter
            .ledger()
            .largest_tensor()
            .expect("non-empty ledger")
            .length,
        "staging high-water must equal largest single tensor (no double-residency)"
    );
    drafter
        .upload(&device)
        .expect("upload unaligned BF16 shard via PreadTransport");
    let uploaded = drafter.weights().expect("weights uploaded");

    // Verify bit-exact upload of unquantized BF16 tensors from the unaligned shard.
    let layer0 = &uploaded.layers[0];
    for (name, want_bytes) in &raw_exact {
        let got = match name.as_str() {
            HIDDEN_NORM => uploaded.hidden_norm.norm_buffer().unwrap().read_bytes(),
            FINAL_NORM => uploaded.final_norm.norm_buffer().unwrap().read_bytes(),
            PREDECESSOR_CODEBOOK => uploaded.predecessor_codebook.read_bytes(),
            SUCCESSOR_CODEBOOK => uploaded.successor_codebook.read_bytes(),
            n if n.ends_with("input_layernorm.weight") => {
                layer0.input_norm.norm_buffer().unwrap().read_bytes()
            }
            n if n.ends_with("post_attention_layernorm.weight") => layer0
                .post_attention_norm
                .norm_buffer()
                .unwrap()
                .read_bytes(),
            n if n.ends_with("q_norm.weight") => layer0.q_norm.norm_buffer().unwrap().read_bytes(),
            n if n.ends_with("k_norm.weight") => layer0.k_norm.norm_buffer().unwrap().read_bytes(),
            n if n.ends_with("attention_conv.base_kernel") => {
                layer0.attention_conv_base.kernel().unwrap().read_bytes()
            }
            n if n.ends_with("mlp_conv.base_kernel") => {
                layer0.mlp_conv_base.kernel().unwrap().read_bytes()
            }
            other => panic!("unexpected tensor {other}"),
        };
        assert_eq!(
            &got, want_bytes,
            "bit-exact unaligned upload mismatch for {name}"
        );
    }

    // 3. Build raw BF16 TargetVocabInner::Metal (`draftEmbeddingNorm = false`, `draftSoftcap = false`).
    let embed_bytes = f32s_to_bf16_bytes(&det_vec(VOCAB_SIZE * HIDDEN_SIZE, 100, 0.35));
    let embed_f32 = bf16_bytes_to_f32(&embed_bytes);
    // Intentionally scale head weights so raw logits exceed Muse Glimmer's target softcap (20.0).
    let head_bytes = f32s_to_bf16_bytes(&det_vec(VOCAB_SIZE * HIDDEN_SIZE, 200, 4.0));
    let head_f32 = bf16_bytes_to_f32(&head_bytes);

    let embed_buf = device
        .buffer_from_bytes(&embed_bytes)
        .expect("embed buffer");
    let head_buf = device.buffer_from_bytes(&head_bytes).expect("head buffer");
    let vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
        device: &device,
        vocab_size: VOCAB_SIZE,
        head_vocab_size: VOCAB_SIZE,
        hidden_size: HIDDEN_SIZE,
        embed: EmbedWeight::Bf16 { table: &embed_buf },
        head: MetalVocabHead::Linear(LinearWeight::Bf16 { weight: &head_buf }),
        linear_scratch: LinearScratch::new(),
    });

    // 4. Commit 4 target capture rows into the sliding-window ring buffer.
    let mut scratch = drafter.new_scratch(&device).expect("new scratch");
    let mut context = drafter.new_context(&device).expect("new context");
    let capture_in = TARGET_LAYER_IDS.len() * HIDDEN_SIZE;
    let capture_rows = det_vec(CONTEXT_ROWS * capture_in, 300, 0.25);
    let capture_bytes: Vec<u8> = capture_rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    scratch
        .capture
        .write_bytes(&capture_bytes)
        .expect("write capture rows");
    let ctx_shape = DraftAttentionShape {
        rows: CONTEXT_ROWS,
        query_heads: QUERY_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        window: SLIDING_WINDOW,
        context_rows: 0,
        causal: false,
    };
    let (cos_vals, sin_vals) = drafter.rope_tables(0, CONTEXT_ROWS);
    let cos_bytes: Vec<u8> = cos_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sin_bytes: Vec<u8> = sin_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cos_buf = device.buffer_from_bytes(&cos_bytes).expect("cos buf");
    let sin_buf = device.buffer_from_bytes(&sin_bytes).expect("sin buf");
    let enc = device.encode().expect("encode context commit");
    drafter
        .commit_context_with_rope(
            &enc,
            &scratch,
            &mut context,
            ctx_shape,
            &cos_buf,
            &sin_buf,
            0,
            CONTEXT_ROWS,
        )
        .expect("commit context");
    enc.finish().expect("finish context commit");
    assert_eq!(context.context_rows(&drafter.geometry()), CONTEXT_ROWS);

    // 5. Run full `block_size = 16` forward + selector scoring on GPU.
    let mut tokens = vec![5u32];
    tokens.resize(BLOCK_SIZE, MASK_TOKEN_ID);
    let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    scratch
        .tokens
        .write_bytes(&token_bytes)
        .expect("write tokens");

    let enc = device.encode().expect("encode forward");
    drafter
        .forward(
            &enc,
            &mut scratch,
            &context,
            &vocab,
            CONTEXT_ROWS as u64,
            BLOCK_SIZE,
        )
        .expect("drafter forward");
    drafter
        .select_tree_scores(&enc, &scratch)
        .expect("select tree scores");
    enc.finish().expect("finish forward");

    let gpu_logits =
        scratch.logits.read_f32().expect("read logits")[..PROPOSALS * VOCAB_SIZE].to_vec();
    let gpu_ids = scratch.select_ids.read_u32().expect("read select ids");
    let gpu_unary = scratch.select_unary.read_f32().expect("read select unary");
    let gpu_pairs = scratch.select_pairs.read_f32().expect("read select pairs");

    // 6. Compare against independent CPU FP32 reference.
    let (ref_logits, ref_sel_h, ref_ids, ref_unary) =
        cpu_reference_forward_and_select(&weights, &embed_f32, &head_f32, &capture_rows, &tokens);

    // Metal `bm=16` BF16 MMA and FP16-activation Q4G64 matmul introduce ~0.2%
    // rounding relative to the logit scale (`max |logit|`), amplified by the
    // 4.0x head scale used to push raw logits past the target's softcap (20.0).
    // Compare against `max_logit_mag` so cancelling dot products are bounded by
    // the matmul's true accumulation error floor.
    const TOLERANCE_ABS: f32 = 5.0e-3;
    const TOLERANCE_REL: f32 = 3.0e-3;
    let max_logit_mag = gpu_logits.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert!(
        max_logit_mag > 20.0,
        "draftSoftcap = false must pass raw logits > 20.0 through un-softcapped (got max |logit| = {max_logit_mag})"
    );
    let logit_diff = max_abs_diff(&gpu_logits, &ref_logits);
    let logit_limit = TOLERANCE_ABS + TOLERANCE_REL * max_logit_mag;
    assert!(
        logit_diff <= logit_limit,
        "draft logit max-abs diff {logit_diff} exceeded {logit_limit} (max |logit|={max_logit_mag})"
    );
    for p in 0..PROPOSALS {
        let g_row = &gpu_logits[p * VOCAB_SIZE..(p + 1) * VOCAB_SIZE];
        let r_row = &ref_logits[p * VOCAB_SIZE..(p + 1) * VOCAB_SIZE];
        let g_arg = g_row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let r_arg = r_row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(g_arg, r_arg, "proposal row {p} argmax mismatch");
    }

    // Verify exact top-k set membership (allowing near-tie rank swaps under
    // BF16 MMA rounding), exact top-1 id, and exact unary gather from GPU logits.
    for p in 0..PROPOSALS {
        let g_slice = &gpu_ids[p * SELECTOR_TOP_K..(p + 1) * SELECTOR_TOP_K];
        let r_slice = &ref_ids[p * SELECTOR_TOP_K..(p + 1) * SELECTOR_TOP_K];
        let g_set: std::collections::BTreeSet<u32> = g_slice.iter().copied().collect();
        let r_set: std::collections::BTreeSet<u32> = r_slice.iter().copied().collect();
        assert_eq!(
            g_set, r_set,
            "proposal row {p} top-k candidate set mismatch"
        );
        assert_eq!(g_slice[0], r_slice[0], "proposal row {p} top-1 id mismatch");
        for (k, &tok) in g_slice.iter().enumerate() {
            let gpu_score = gpu_unary[p * SELECTOR_TOP_K + k];
            let logit_score = gpu_logits[p * VOCAB_SIZE + tok as usize];
            assert_eq!(
                gpu_score, logit_score,
                "selector unary[{p},{k}] must equal gpu_logits[{p},{tok}] exactly"
            );
        }
    }
    let unary_diff = max_abs_diff(&gpu_unary[..ref_unary.len()], &ref_unary);
    assert!(
        unary_diff <= logit_limit,
        "selector unary max-abs diff {unary_diff} exceeded {logit_limit}"
    );
    let ref_pairs = cpu_select_edges_for_ids(
        &weights,
        &ref_sel_h,
        tokens[0] as usize,
        &gpu_ids[..ref_ids.len()],
    );
    let pairs_diff = max_abs_diff(&gpu_pairs[..ref_pairs.len()], &ref_pairs);
    assert!(
        pairs_diff < 1.0e-2,
        "selector pairs max-abs diff {pairs_diff} exceeded tolerance"
    );

    // 7. Negative control for `draftEmbeddingNorm = false`:
    //    scaling target embedding vectors by 3.0x must change the drafter logits.
    let scaled_embed_bytes =
        f32s_to_bf16_bytes(&embed_f32.iter().map(|&v| v * 3.0).collect::<Vec<f32>>());
    let scaled_embed_buf = device
        .buffer_from_bytes(&scaled_embed_bytes)
        .expect("scaled embed buffer");
    let scaled_vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
        device: &device,
        vocab_size: VOCAB_SIZE,
        head_vocab_size: VOCAB_SIZE,
        hidden_size: HIDDEN_SIZE,
        embed: EmbedWeight::Bf16 {
            table: &scaled_embed_buf,
        },
        head: MetalVocabHead::Linear(LinearWeight::Bf16 { weight: &head_buf }),
        linear_scratch: LinearScratch::new(),
    });
    let enc = device.encode().expect("encode scaled forward");
    drafter
        .forward(
            &enc,
            &mut scratch,
            &context,
            &scaled_vocab,
            CONTEXT_ROWS as u64,
            BLOCK_SIZE,
        )
        .expect("scaled drafter forward");
    enc.finish().expect("finish scaled forward");
    let scaled_logits =
        scratch.logits.read_f32().expect("read scaled logits")[..PROPOSALS * VOCAB_SIZE].to_vec();
    let embed_scale_diff = max_abs_diff(&gpu_logits, &scaled_logits);
    assert!(
        embed_scale_diff > 1.0,
        "draftEmbeddingNorm = false requires raw embedding scaling to affect logits (diff = {embed_scale_diff})"
    );
}

#[test]
fn muse_glimmer_drop_row_major_q4_for_mxu_parity() {
    let Some(device) = open_test_device() else {
        return;
    };
    let dir = TempDir::new("muse-glimmer-mxu-only-parity");
    let (_ckpt_path, _data_base, _weights, _raw_exact) = build_fixture(&dir);

    let mut drafter = Drafter::open(dir.path()).expect("open drafter");
    drafter.upload(&device).expect("upload drafter");

    let embed_bytes = f32s_to_bf16_bytes(&det_vec(VOCAB_SIZE * HIDDEN_SIZE, 401, 0.35));
    let head_bytes = f32s_to_bf16_bytes(&det_vec(VOCAB_SIZE * HIDDEN_SIZE, 402, 0.8));
    let embed_buf = device
        .buffer_from_bytes(&embed_bytes)
        .expect("embed buffer");
    let head_buf = device.buffer_from_bytes(&head_bytes).expect("head buffer");
    let vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
        device: &device,
        vocab_size: VOCAB_SIZE,
        head_vocab_size: VOCAB_SIZE,
        hidden_size: HIDDEN_SIZE,
        embed: EmbedWeight::Bf16 { table: &embed_buf },
        head: MetalVocabHead::Linear(LinearWeight::Bf16 { weight: &head_buf }),
        linear_scratch: LinearScratch::new(),
    });

    // Build 5 target capture slot buffers matching `TARGET_LAYER_IDS`.
    let slot_rows = BLOCK_SIZE;
    let slot_buffers: Vec<metal::nn::Buffer> = (0..TARGET_LAYER_IDS.len())
        .map(|i| {
            let vals = det_vec(slot_rows * HIDDEN_SIZE, 500 + i as u64 * 17, 0.25);
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            device.buffer_from_bytes(&bytes).expect("capture slot")
        })
        .collect();
    let capture_ref = dflash2::CaptureSlotsRef {
        layer_count: TARGET_LAYER_IDS.len(),
        hidden_size: HIDDEN_SIZE,
        max_rows: slot_rows,
        slots: &slot_buffers,
    };

    let run_case = |drafter: &Drafter, commit_rows: usize| -> (Vec<f32>, Vec<u32>, Vec<f32>) {
        let mut scratch = drafter.new_scratch(&device).expect("new scratch");
        let mut context = drafter.new_context(&device).expect("new context");
        let mut tokens = vec![5u32];
        tokens.resize(BLOCK_SIZE, MASK_TOKEN_ID);
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        scratch
            .tokens
            .write_bytes(&token_bytes)
            .expect("write tokens");
        drafter
            .prepare_commit_rope_tables(&mut scratch, 0, commit_rows)
            .expect("commit rope");
        let enc = device.encode().expect("encode commit+draft");
        drafter
            .encode_commit_and_draft_tree_scores_from_slots(
                &enc,
                &mut scratch,
                &mut context,
                Some(capture_ref),
                commit_rows,
                &vocab,
                commit_rows as u64,
                BLOCK_SIZE,
            )
            .expect("encode_commit_and_draft_tree_scores_from_slots");
        enc.finish().expect("finish commit+draft");
        let logits =
            scratch.logits.read_f32().expect("read logits")[..PROPOSALS * VOCAB_SIZE].to_vec();
        let ids = scratch.select_ids.read_u32().expect("read ids");
        let unary = scratch.select_unary.read_f32().expect("read unary");
        (logits, ids, unary)
    };

    // Baseline outputs before releasing row-major Q4Affine buffers.
    let baseline: Vec<_> = [1usize, 4, 8, 16]
        .into_iter()
        .map(|cr| {
            let (l, ids, u) = run_case(&drafter, cr);
            (cr, l, ids, u)
        })
        .collect();

    let converted = drafter.drop_row_major_q4_for_mxu();
    if device.supports_w4a8_mxu() {
        assert!(
            converted > 0,
            "expected MXU-repacked Q4Affine slots to convert to Q4Mxu on Apple10+"
        );
        assert_eq!(
            drafter.drop_row_major_q4_for_mxu(),
            0,
            "second drop_row_major_q4_for_mxu call must be an idempotent no-op"
        );
    } else {
        assert_eq!(
            converted, 0,
            "non-MXU devices must retain row-major Q4Affine buffers"
        );
    }

    // Verify commit + draft parity across rows = 1, 4, 8, 16 after dropping Q4Affine.
    for (cr, base_logits, base_ids, _base_unary) in &baseline {
        let (got_logits, got_ids, _) = run_case(&drafter, *cr);
        let max_mag = base_logits.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let diff = max_abs_diff(&got_logits, base_logits);
        let tol = 5.0e-3 + 5.0e-3 * max_mag;
        assert!(
            diff <= tol,
            "Q4Mxu commit_rows={cr} logit diff {diff} exceeded {tol} (max_mag={max_mag})"
        );
        for p in 0..PROPOSALS {
            assert_eq!(
                got_ids[p * SELECTOR_TOP_K],
                base_ids[p * SELECTOR_TOP_K],
                "Q4Mxu commit_rows={cr} proposal {p} top-1 mismatch"
            );
        }
    }

    // Also exercise `commit_captured_slots_from_ref` + negative control on invalid slot count.
    let mut ctx_ref = drafter.new_context(&device).expect("ctx_ref");
    drafter
        .commit_captured_slots_from_ref(&device, &mut ctx_ref, capture_ref, 0, 16, 0)
        .expect("commit_captured_slots_from_ref 16 rows");
    assert_eq!(ctx_ref.context_rows(&drafter.geometry()), 16);

    let bad_ref = dflash2::CaptureSlotsRef {
        layer_count: TARGET_LAYER_IDS.len() - 1,
        hidden_size: HIDDEN_SIZE,
        max_rows: slot_rows,
        slots: &slot_buffers,
    };
    let err = drafter
        .commit_captured_slots_from_ref(&device, &mut ctx_ref, bad_ref, 0, 4, 16)
        .expect_err("mismatched CaptureSlotsRef layer_count must fail");
    assert!(matches!(err, dflash2::DrafterError::CaptureShape(_)));
}
