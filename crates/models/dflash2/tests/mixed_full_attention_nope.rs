//! End-to-end synthetic `> 4,500`-token (`4,608` tokens) GPU-vs-FP64-CPU parity
//! and variable-length snapshot verification for mixed `sliding_attention` +
//! `full_attention`, `no_rope_layers = [4]`, `tap_mode = "block_readout"`,
//! `conv_kernel_size = 4`, and GQA `repeat = 3` (`24 Q / 8 KV`, `head_dim = 128`).
//!
//! Matches the `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` attention, KV, RoPE,
//! and convolution geometry while keeping `hidden_size = 128` / `vocab_size = 1024`
//! so an independent FP64 CPU reference over all `4,608` committed tokens runs
//! offline in under a second with zero downloaded weights.

mod support;

use std::io::Write;
use std::path::PathBuf;

use dflash2::model::{
    BatchDraftLane, CaptureSlotsRef, DrafterBatchScratch, DrafterContext, DrafterContextSnapshot,
    DrafterGpuStateCapture, PendingCommitSpec, CAPTURE_PROJECTION, FINAL_NORM, HIDDEN_NORM,
    PREDECESSOR_CODEBOOK, SELECTOR_PROJECTION, SUCCESSOR_CODEBOOK,
};
use dflash2::quant::{f32_to_bf16_rne, quantize_bf16_to_q4g64, should_quantize_bf16_tensor};
use dflash2::{
    DflashLayerType, DflashTapMode, Drafter, LayerTensors, MetalVocabHead, MetalVocabularyRef,
    TargetVocabulary, STANDALONE_DRAFTER_KERNELS,
};
use metal::dflash::RMS_EPSILON;
use metal::nn::{
    Device, EmbedWeight, HardwareTier, LinearScratch, LinearWeight, WeightFormat,
    EMBED_GATHER_BF16_KERNEL, F32_TO_BF16_KERNEL, F32_TO_F16_KERNEL,
};
use serde_json::{json, Value};
use support::{TempDir, Tensor};

const HIDDEN_SIZE: usize = 128;
const INTERMEDIATE_SIZE: usize = 256;
const NUM_HIDDEN_LAYERS: usize = 5;
const NUM_TARGET_LAYERS: usize = 40;
const TARGET_LAYER_IDS: [usize; 5] = [0, 10, 19, 29, 39];
const QUERY_HEADS: usize = 24;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const QUERY_DIM: usize = QUERY_HEADS * HEAD_DIM; // 3072
const KV_DIM: usize = KV_HEADS * HEAD_DIM; // 1024
const BLOCK_SIZE: usize = 16;
const PROPOSALS: usize = BLOCK_SIZE - 1;
const SLIDING_WINDOW: usize = 4096;
const TOTAL_CONTEXT_TOKENS: usize = 4608; // > 4500, wraps sliding layers by 512 tokens
const CONV_STAGES: usize = 2;
const CONV_KERNEL_SIZE: usize = 4;
const CONV_GROUP_SIZE: usize = 16;
const CONV_GROUPS: usize = HIDDEN_SIZE / CONV_GROUP_SIZE;
const DYNAMIC_WIDTH: usize = CONV_STAGES * CONV_KERNEL_SIZE * CONV_GROUPS;
const SELECTOR_RANK: usize = 64;
const SELECTOR_TOP_K: usize = 16;
const VOCAB_SIZE: usize = 1024;
const MASK_TOKEN_ID: u32 = 999;
const ROPE_THETA: f32 = 1_000_000.0;

fn bf16_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

fn f64_round_bf16(v: f64) -> f64 {
    bf16_to_f64(f32_to_bf16_rne(v as f32))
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

fn bf16_bytes_to_f64(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f64(u16::from_le_bytes(c)))
        .collect()
}

fn effective_resident_weight_f64(
    name: &str,
    bf16_bytes: &[u8],
    out_features: usize,
    in_features: usize,
) -> Vec<f64> {
    if !should_quantize_bf16_tensor(name, out_features, in_features) {
        return bf16_bytes_to_f64(bf16_bytes);
    }
    let (packed, scales, biases) =
        quantize_bf16_to_q4g64(bf16_bytes, out_features, in_features).expect("q4g64 quantize");
    let groups = in_features / 64;
    let packed_row_bytes = (in_features / 8) * 4;
    let meta_row_bytes = groups * 2;
    let mut out = vec![0.0f64; out_features * in_features];
    for r in 0..out_features {
        let p_row = &packed[r * packed_row_bytes..(r + 1) * packed_row_bytes];
        let s_row = &scales[r * meta_row_bytes..(r + 1) * meta_row_bytes];
        let b_row = &biases[r * meta_row_bytes..(r + 1) * meta_row_bytes];
        for g in 0..groups {
            let s = bf16_to_f64(u16::from_le_bytes([s_row[2 * g], s_row[2 * g + 1]]));
            let b = bf16_to_f64(u16::from_le_bytes([b_row[2 * g], b_row[2 * g + 1]]));
            for w in 0..8 {
                let off = (g * 8 + w) * 4;
                let word = u32::from_le_bytes([
                    p_row[off],
                    p_row[off + 1],
                    p_row[off + 2],
                    p_row[off + 3],
                ]);
                for n in 0..8 {
                    let q = f64::from((word >> (n * 4)) & 0x0f);
                    out[r * in_features + g * 64 + w * 8 + n] = q * s + b;
                }
            }
        }
    }
    out
}

fn write_safetensors(dir: &std::path::Path, tensors: &[Tensor]) -> PathBuf {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".to_string(), json!({ "format": "pt" }));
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
    let header_text = serde_json::to_string(&Value::Object(header)).expect("header json");
    let path = dir.join("model.safetensors");
    let mut file = std::fs::File::create(&path).expect("create safetensors");
    file.write_all(&(header_text.len() as u64).to_le_bytes())
        .expect("write header len");
    file.write_all(header_text.as_bytes())
        .expect("write header");
    for t in tensors {
        file.write_all(&t.bytes).expect("write payload");
    }
    file.flush().expect("flush");
    path
}

struct CpuLayer {
    input_norm: Vec<f64>,
    post_attn_norm: Vec<f64>,
    q_norm: Vec<f64>,
    k_norm: Vec<f64>,
    attn_conv_base: Vec<f64>,
    attn_conv_proj: Vec<f64>,
    mlp_conv_base: Vec<f64>,
    mlp_conv_proj: Vec<f64>,
    q_proj: Vec<f64>,
    k_proj: Vec<f64>,
    v_proj: Vec<f64>,
    o_proj: Vec<f64>,
    gate_proj: Vec<f64>,
    up_proj: Vec<f64>,
    down_proj: Vec<f64>,
}

struct CpuDrafter {
    capture_proj: Vec<f64>,
    hidden_norm: Vec<f64>,
    final_norm: Vec<f64>,
    layers: Vec<CpuLayer>,
    embed: Vec<f64>,
    lm_head: Vec<f64>,
}

fn cpu_rmsnorm(x: &[f64], w: &[f64], rows: usize, width: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * width];
    let eps = f64::from(RMS_EPSILON);
    for r in 0..rows {
        let row = &x[r * width..(r + 1) * width];
        let mean_sq = row.iter().map(|&v| v * v).sum::<f64>() / width as f64;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for c in 0..width {
            out[r * width + c] = row[c] * inv * w[c];
        }
    }
    out
}

fn cpu_linear(x: &[f64], w: &[f64], rows: usize, in_f: usize, out_f: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * out_f];
    for r in 0..rows {
        let xr = &x[r * in_f..(r + 1) * in_f];
        for o in 0..out_f {
            let wr = &w[o * in_f..(o + 1) * in_f];
            let mut acc = 0.0f64;
            for k in 0..in_f {
                acc += xr[k] * wr[k];
            }
            out[r * out_f + o] = acc;
        }
    }
    out
}

fn cpu_conv_stage(
    input: &[f64],
    base: &[f64],
    dynamic: &[f64],
    residual: Option<&[f64]>,
    rows: usize,
    stage: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * HIDDEN_SIZE];
    let slice = stage * CONV_KERNEL_SIZE * CONV_GROUPS;
    for t in 0..rows {
        for c in 0..HIDDEN_SIZE {
            let g = c / CONV_GROUP_SIZE;
            let mut acc = 0.0f64;
            for tap in 0..CONV_KERNEL_SIZE {
                if tap > t {
                    continue;
                }
                let bw = base[(stage * CONV_KERNEL_SIZE + tap) * HIDDEN_SIZE + c];
                let dw = dynamic[t * DYNAMIC_WIDTH + slice + tap * CONV_GROUPS + g];
                acc += input[(t - tap) * HIDDEN_SIZE + c] * (bw + dw);
            }
            if let Some(res) = residual {
                acc += res[t * HIDDEN_SIZE + c];
            }
            out[t * HIDDEN_SIZE + c] = acc;
        }
    }
    out
}

fn cpu_head_norm_and_maybe_rope(
    x: &[f64],
    norm: &[f64],
    rows: usize,
    heads: usize,
    pos_start: u64,
    apply_rope: bool,
) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * heads * HEAD_DIM];
    let eps = f64::from(RMS_EPSILON);
    let pairs = HEAD_DIM / 2;
    let inv_freq: Vec<f64> = (0..pairs)
        .map(|p| {
            let exp = (2 * p) as f64 / HEAD_DIM as f64;
            1.0 / f64::from(ROPE_THETA).powf(exp)
        })
        .collect();
    for r in 0..rows {
        let pos = (pos_start + r as u64) as f64;
        for h in 0..heads {
            let off = (r * heads + h) * HEAD_DIM;
            let src = &x[off..off + HEAD_DIM];
            let mean_sq = src.iter().map(|&v| v * v).sum::<f64>() / HEAD_DIM as f64;
            let inv = 1.0 / (mean_sq + eps).sqrt();
            let mut normed = [0.0f64; HEAD_DIM];
            for d in 0..HEAD_DIM {
                normed[d] = src[d] * inv * norm[d];
            }
            if apply_rope {
                for p in 0..pairs {
                    let (s, c) = (pos * inv_freq[p]).sin_cos();
                    let lo = normed[p];
                    let hi = normed[p + pairs];
                    out[off + p] = lo * c - hi * s;
                    out[off + p + pairs] = hi * c + lo * s;
                }
            } else {
                out[off..off + HEAD_DIM].copy_from_slice(&normed);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn cpu_forward_fp64(
    cpu: &CpuDrafter,
    ctx_keys: &[Vec<f64>],
    ctx_values: &[Vec<f64>],
    layer_ctx_rows: &[usize],
    layer_uses_rope: &[bool],
    tokens: &[u32],
    rotary_pos: u64,
) -> Vec<f64> {
    let rows = tokens.len();
    let mut hidden = vec![0.0f64; rows * HIDDEN_SIZE];
    for (r, &tok) in tokens.iter().enumerate() {
        let t = tok as usize;
        hidden[r * HIDDEN_SIZE..(r + 1) * HIDDEN_SIZE]
            .copy_from_slice(&cpu.embed[t * HIDDEN_SIZE..(t + 1) * HIDDEN_SIZE]);
    }
    let scale = 1.0 / (HEAD_DIM as f64).sqrt();
    let repeat = QUERY_HEADS / KV_HEADS;

    for (l, layer) in cpu.layers.iter().enumerate() {
        let norm1 = cpu_rmsnorm(&hidden, &layer.input_norm, rows, HIDDEN_SIZE);
        let dyn1 = cpu_linear(
            &norm1,
            &layer.attn_conv_proj,
            rows,
            HIDDEN_SIZE,
            DYNAMIC_WIDTH,
        );
        let conv1 = cpu_conv_stage(&norm1, &layer.attn_conv_base, &dyn1, None, rows, 0);

        let q_raw = cpu_linear(&conv1, &layer.q_proj, rows, HIDDEN_SIZE, QUERY_DIM);
        let k_raw = cpu_linear(&conv1, &layer.k_proj, rows, HIDDEN_SIZE, KV_DIM);
        let v_blk = cpu_linear(&conv1, &layer.v_proj, rows, HIDDEN_SIZE, KV_DIM);

        let apply_rope = layer_uses_rope[l];
        let q = cpu_head_norm_and_maybe_rope(
            &q_raw,
            &layer.q_norm,
            rows,
            QUERY_HEADS,
            rotary_pos,
            apply_rope,
        );
        let k_blk = cpu_head_norm_and_maybe_rope(
            &k_raw,
            &layer.k_norm,
            rows,
            KV_HEADS,
            rotary_pos,
            apply_rope,
        );

        let ctx_len = layer_ctx_rows[l];
        let total_k = ctx_len + rows;
        let mut attn_out = vec![0.0f64; rows * QUERY_DIM];
        for r in 0..rows {
            for h in 0..QUERY_HEADS {
                let kh = h / repeat;
                let q_off = (r * QUERY_HEADS + h) * HEAD_DIM;
                let mut scores = vec![0.0f64; total_k];
                let mut max_s = f64::NEG_INFINITY;
                for (j, slot) in scores.iter_mut().enumerate().take(total_k) {
                    let k_slice = if j < ctx_len {
                        let off = (j * KV_HEADS + kh) * HEAD_DIM;
                        &ctx_keys[l][off..off + HEAD_DIM]
                    } else {
                        let off = ((j - ctx_len) * KV_HEADS + kh) * HEAD_DIM;
                        &k_blk[off..off + HEAD_DIM]
                    };
                    let mut dot = 0.0f64;
                    for d in 0..HEAD_DIM {
                        dot += q[q_off + d] * k_slice[d];
                    }
                    let s = dot * scale;
                    *slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let inv_d = 1.0 / denom;
                let out_off = (r * QUERY_HEADS + h) * HEAD_DIM;
                for (j, &w) in scores.iter().enumerate() {
                    let prob = w * inv_d;
                    let v_slice = if j < ctx_len {
                        let off = (j * KV_HEADS + kh) * HEAD_DIM;
                        &ctx_values[l][off..off + HEAD_DIM]
                    } else {
                        let off = ((j - ctx_len) * KV_HEADS + kh) * HEAD_DIM;
                        &v_blk[off..off + HEAD_DIM]
                    };
                    for d in 0..HEAD_DIM {
                        attn_out[out_off + d] += prob * v_slice[d];
                    }
                }
            }
        }

        let proj = cpu_linear(&attn_out, &layer.o_proj, rows, QUERY_DIM, HIDDEN_SIZE);
        let res1 = cpu_conv_stage(&proj, &layer.attn_conv_base, &dyn1, Some(&hidden), rows, 1);

        let norm2 = cpu_rmsnorm(&res1, &layer.post_attn_norm, rows, HIDDEN_SIZE);
        let dyn2 = cpu_linear(
            &norm2,
            &layer.mlp_conv_proj,
            rows,
            HIDDEN_SIZE,
            DYNAMIC_WIDTH,
        );
        let conv2 = cpu_conv_stage(&norm2, &layer.mlp_conv_base, &dyn2, None, rows, 0);

        let gate = cpu_linear(
            &conv2,
            &layer.gate_proj,
            rows,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
        );
        let up = cpu_linear(&conv2, &layer.up_proj, rows, HIDDEN_SIZE, INTERMEDIATE_SIZE);
        let mut act = vec![0.0f64; rows * INTERMEDIATE_SIZE];
        for i in 0..act.len() {
            let g = gate[i];
            let silu = g / (1.0 + (-g).exp());
            act[i] = silu * up[i];
        }
        let down = cpu_linear(&act, &layer.down_proj, rows, INTERMEDIATE_SIZE, HIDDEN_SIZE);
        hidden = cpu_conv_stage(&down, &layer.mlp_conv_base, &dyn2, Some(&res1), rows, 1);
    }

    let normed = cpu_rmsnorm(&hidden, &cpu.final_norm, rows, HIDDEN_SIZE);
    let mask_hidden = &normed[HIDDEN_SIZE..rows * HIDDEN_SIZE];
    cpu_linear(
        mask_hidden,
        &cpu.lm_head,
        PROPOSALS,
        HIDDEN_SIZE,
        VOCAB_SIZE,
    )
}

fn build_synthetic_mixed_drafter(dir: &TempDir) -> (Drafter, CpuDrafter, Vec<u8>, Vec<u8>) {
    let config_json = json!({
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "num_target_layers": NUM_TARGET_LAYERS,
        "vocab_size": VOCAB_SIZE,
        "is_causal": false,
        "sliding_window": SLIDING_WINDOW,
        "num_attention_heads": QUERY_HEADS,
        "num_key_value_heads": KV_HEADS,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention"
        ],
        "no_rope_layers": [4],
        "rope_parameters": {
            "rope_theta": ROPE_THETA,
            "rope_type": "default"
        },
        "dflash_config": {
            "block_size": BLOCK_SIZE,
            "conv_group_size": CONV_GROUP_SIZE,
            "conv_kernel_size": CONV_KERNEL_SIZE,
            "selector_rank": SELECTOR_RANK,
            "selector_top_k": SELECTOR_TOP_K,
            "target_layer_ids": TARGET_LAYER_IDS,
            "mask_token_id": MASK_TOKEN_ID,
            "tap_mode": "block_readout"
        }
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config_json).expect("config json"),
    )
    .expect("write config.json");

    let mut tensors = Vec::new();
    let push_bf16 = |tensors: &mut Vec<Tensor>,
                     name: String,
                     shape: Vec<usize>,
                     seed: u64,
                     scale: f32|
     -> Vec<u8> {
        let len: usize = shape.iter().product();
        let raw = det_vec(len, seed, scale);
        let bytes = f32s_to_bf16_bytes(&raw);
        tensors.push(Tensor {
            name,
            dtype: "BF16".to_string(),
            shape,
            bytes: bytes.clone(),
        });
        bytes
    };

    let capture_in = TARGET_LAYER_IDS.len() * HIDDEN_SIZE;
    let capture_bytes = push_bf16(
        &mut tensors,
        CAPTURE_PROJECTION.to_string(),
        vec![HIDDEN_SIZE, capture_in],
        101,
        0.04,
    );
    let capture_proj =
        effective_resident_weight_f64(CAPTURE_PROJECTION, &capture_bytes, HIDDEN_SIZE, capture_in);

    let hidden_norm_raw: Vec<f32> = (0..HIDDEN_SIZE)
        .map(|i| 0.85 + 0.3 * ((i % 11) as f32 / 10.0))
        .collect();
    let hidden_norm_bytes = f32s_to_bf16_bytes(&hidden_norm_raw);
    tensors.push(Tensor {
        name: HIDDEN_NORM.to_string(),
        dtype: "BF16".to_string(),
        shape: vec![HIDDEN_SIZE],
        bytes: hidden_norm_bytes.clone(),
    });
    let hidden_norm = bf16_bytes_to_f64(&hidden_norm_bytes);

    let final_norm_raw: Vec<f32> = (0..HIDDEN_SIZE)
        .map(|i| 0.90 + 0.25 * ((i % 7) as f32 / 6.0))
        .collect();
    let final_norm_bytes = f32s_to_bf16_bytes(&final_norm_raw);
    tensors.push(Tensor {
        name: FINAL_NORM.to_string(),
        dtype: "BF16".to_string(),
        shape: vec![HIDDEN_SIZE],
        bytes: final_norm_bytes.clone(),
    });
    let final_norm = bf16_bytes_to_f64(&final_norm_bytes);

    push_bf16(
        &mut tensors,
        SELECTOR_PROJECTION.to_string(),
        vec![SELECTOR_RANK, HIDDEN_SIZE],
        202,
        0.05,
    );
    push_bf16(
        &mut tensors,
        PREDECESSOR_CODEBOOK.to_string(),
        vec![VOCAB_SIZE, SELECTOR_RANK],
        203,
        0.05,
    );
    push_bf16(
        &mut tensors,
        SUCCESSOR_CODEBOOK.to_string(),
        vec![VOCAB_SIZE, SELECTOR_RANK],
        204,
        0.05,
    );

    let mut cpu_layers = Vec::with_capacity(NUM_HIDDEN_LAYERS);
    for l in 0..NUM_HIDDEN_LAYERS {
        let names = LayerTensors::new(l);
        let base_seed = 1000 + (l as u64) * 100;

        let mk_norm = |seed_off: u64, len: usize| -> Vec<u8> {
            let vals: Vec<f32> = (0..len)
                .map(|i| 0.8 + 0.4 * (((i + seed_off as usize) % 13) as f32 / 12.0))
                .collect();
            f32s_to_bf16_bytes(&vals)
        };

        let input_norm_b = mk_norm(base_seed + 1, HIDDEN_SIZE);
        tensors.push(Tensor {
            name: names.input_norm(),
            dtype: "BF16".to_string(),
            shape: vec![HIDDEN_SIZE],
            bytes: input_norm_b.clone(),
        });
        let post_attn_norm_b = mk_norm(base_seed + 2, HIDDEN_SIZE);
        tensors.push(Tensor {
            name: names.post_attention_norm(),
            dtype: "BF16".to_string(),
            shape: vec![HIDDEN_SIZE],
            bytes: post_attn_norm_b.clone(),
        });
        let q_norm_b = mk_norm(base_seed + 3, HEAD_DIM);
        tensors.push(Tensor {
            name: names.q_norm(),
            dtype: "BF16".to_string(),
            shape: vec![HEAD_DIM],
            bytes: q_norm_b.clone(),
        });
        let k_norm_b = mk_norm(base_seed + 4, HEAD_DIM);
        tensors.push(Tensor {
            name: names.k_norm(),
            dtype: "BF16".to_string(),
            shape: vec![HEAD_DIM],
            bytes: k_norm_b.clone(),
        });

        let attn_conv_base_b = push_bf16(
            &mut tensors,
            names.attention_conv_base(),
            vec![CONV_STAGES, CONV_KERNEL_SIZE, HIDDEN_SIZE],
            base_seed + 5,
            0.12,
        );
        let attn_conv_proj_b = push_bf16(
            &mut tensors,
            names.attention_conv_projection(),
            vec![DYNAMIC_WIDTH, HIDDEN_SIZE],
            base_seed + 6,
            0.05,
        );
        let mlp_conv_base_b = push_bf16(
            &mut tensors,
            names.mlp_conv_base(),
            vec![CONV_STAGES, CONV_KERNEL_SIZE, HIDDEN_SIZE],
            base_seed + 7,
            0.12,
        );
        let mlp_conv_proj_b = push_bf16(
            &mut tensors,
            names.mlp_conv_projection(),
            vec![DYNAMIC_WIDTH, HIDDEN_SIZE],
            base_seed + 8,
            0.05,
        );

        let q_b = push_bf16(
            &mut tensors,
            names.q_proj(),
            vec![QUERY_DIM, HIDDEN_SIZE],
            base_seed + 9,
            0.05,
        );
        let k_b = push_bf16(
            &mut tensors,
            names.k_proj(),
            vec![KV_DIM, HIDDEN_SIZE],
            base_seed + 10,
            0.05,
        );
        let v_b = push_bf16(
            &mut tensors,
            names.v_proj(),
            vec![KV_DIM, HIDDEN_SIZE],
            base_seed + 11,
            0.05,
        );
        let o_b = push_bf16(
            &mut tensors,
            names.o_proj(),
            vec![HIDDEN_SIZE, QUERY_DIM],
            base_seed + 12,
            0.03,
        );
        let gate_b = push_bf16(
            &mut tensors,
            names.gate_proj(),
            vec![INTERMEDIATE_SIZE, HIDDEN_SIZE],
            base_seed + 13,
            0.05,
        );
        let up_b = push_bf16(
            &mut tensors,
            names.up_proj(),
            vec![INTERMEDIATE_SIZE, HIDDEN_SIZE],
            base_seed + 14,
            0.05,
        );
        let down_b = push_bf16(
            &mut tensors,
            names.down_proj(),
            vec![HIDDEN_SIZE, INTERMEDIATE_SIZE],
            base_seed + 15,
            0.05,
        );

        cpu_layers.push(CpuLayer {
            input_norm: bf16_bytes_to_f64(&input_norm_b),
            post_attn_norm: bf16_bytes_to_f64(&post_attn_norm_b),
            q_norm: bf16_bytes_to_f64(&q_norm_b),
            k_norm: bf16_bytes_to_f64(&k_norm_b),
            attn_conv_base: bf16_bytes_to_f64(&attn_conv_base_b),
            attn_conv_proj: effective_resident_weight_f64(
                &names.attention_conv_projection(),
                &attn_conv_proj_b,
                DYNAMIC_WIDTH,
                HIDDEN_SIZE,
            ),
            mlp_conv_base: bf16_bytes_to_f64(&mlp_conv_base_b),
            mlp_conv_proj: effective_resident_weight_f64(
                &names.mlp_conv_projection(),
                &mlp_conv_proj_b,
                DYNAMIC_WIDTH,
                HIDDEN_SIZE,
            ),
            q_proj: effective_resident_weight_f64(&names.q_proj(), &q_b, QUERY_DIM, HIDDEN_SIZE),
            k_proj: effective_resident_weight_f64(&names.k_proj(), &k_b, KV_DIM, HIDDEN_SIZE),
            v_proj: effective_resident_weight_f64(&names.v_proj(), &v_b, KV_DIM, HIDDEN_SIZE),
            o_proj: effective_resident_weight_f64(&names.o_proj(), &o_b, HIDDEN_SIZE, QUERY_DIM),
            gate_proj: effective_resident_weight_f64(
                &names.gate_proj(),
                &gate_b,
                INTERMEDIATE_SIZE,
                HIDDEN_SIZE,
            ),
            up_proj: effective_resident_weight_f64(
                &names.up_proj(),
                &up_b,
                INTERMEDIATE_SIZE,
                HIDDEN_SIZE,
            ),
            down_proj: effective_resident_weight_f64(
                &names.down_proj(),
                &down_b,
                HIDDEN_SIZE,
                INTERMEDIATE_SIZE,
            ),
        });
    }

    write_safetensors(dir.path(), &tensors);
    let drafter = Drafter::open(dir.path()).expect("open synthetic mixed drafter");
    assert_eq!(drafter.tap_mode(), DflashTapMode::BlockReadout);
    assert_eq!(drafter.target_layer_ids(), &TARGET_LAYER_IDS);
    assert_eq!(drafter.mask_token_id(), MASK_TOKEN_ID);
    for l in 0..4 {
        assert!(drafter.layer_uses_rope(l));
        assert!(!drafter.layer_is_full_attention(l));
    }
    assert!(!drafter.layer_uses_rope(4));
    assert!(drafter.layer_is_full_attention(4));

    let embed_bytes = f32s_to_bf16_bytes(&det_vec(VOCAB_SIZE * HIDDEN_SIZE, 9001, 0.25));
    let lm_head_bytes = f32s_to_bf16_bytes(&det_vec(VOCAB_SIZE * HIDDEN_SIZE, 9002, 0.25));
    let cpu = CpuDrafter {
        capture_proj,
        hidden_norm,
        final_norm,
        layers: cpu_layers,
        embed: bf16_bytes_to_f64(&embed_bytes),
        lm_head: bf16_bytes_to_f64(&lm_head_bytes),
    };
    (drafter, cpu, embed_bytes, lm_head_bytes)
}

fn open_test_device() -> Option<Device> {
    let mut kernels: Vec<&str> = STANDALONE_DRAFTER_KERNELS.to_vec();
    kernels.extend_from_slice(&[
        EMBED_GATHER_BF16_KERNEL,
        F32_TO_BF16_KERNEL,
        F32_TO_F16_KERNEL,
    ]);
    for tier in [
        HardwareTier::BaselineMma,
        HardwareTier::HalfMma,
        HardwareTier::TensorOps,
    ] {
        for k in metal::nn::required_linear_kernels(&[WeightFormat::Bf16], tier, false) {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
    }
    Device::open(&kernels).ok()
}

#[test]
fn mixed_5layer_4608_token_nope_full_attention_gqa3_parity_and_snapshot() {
    let Some(device) = open_test_device() else {
        return;
    };
    let dir = TempDir::new("mixed-5layer-4608");
    let (mut drafter, cpu, embed_bytes, lm_head_bytes) = build_synthetic_mixed_drafter(&dir);
    drafter.upload(&device).expect("upload drafter");
    let geometry = drafter.geometry();
    assert_eq!(
        geometry.layer_types,
        Some(vec![
            DflashLayerType::SlidingAttention,
            DflashLayerType::SlidingAttention,
            DflashLayerType::SlidingAttention,
            DflashLayerType::SlidingAttention,
            DflashLayerType::FullAttention,
        ])
    );
    assert_eq!(geometry.no_rope_layers, vec![4]);
    assert_eq!(geometry.conv_kernel_size, CONV_KERNEL_SIZE);
    assert_eq!(geometry.attention.query_heads, QUERY_HEADS);
    assert_eq!(geometry.attention.kv_heads, KV_HEADS);
    assert_eq!(geometry.attention.group_width(), 3);

    // Build synthetic target capture slots for 4,608 tokens across 5 tap layers.
    // Give pre-4096 tokens (0..512) a distinct large-amplitude signature so any
    // accidental wrap/truncation of Layer 4 at 4096 causes a massive logit delta.
    let mut host_slots: Vec<Vec<f32>> = Vec::with_capacity(TARGET_LAYER_IDS.len());
    let mut gpu_slots = Vec::with_capacity(TARGET_LAYER_IDS.len());
    for tap_idx in 0..TARGET_LAYER_IDS.len() {
        let mut slot = det_vec(
            TOTAL_CONTEXT_TOKENS * HIDDEN_SIZE,
            50_000 + tap_idx as u64,
            0.12,
        );
        for tok in 0..512 {
            for c in 0..HIDDEN_SIZE {
                let sign = if (tok + c + tap_idx) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                slot[tok * HIDDEN_SIZE + c] += sign * 0.45;
            }
        }
        let mut buf = device
            .buffer(slot.len() * std::mem::size_of::<f32>())
            .expect("slot buffer");
        buf.write_f32(&slot).expect("write slot");
        host_slots.push(slot);
        gpu_slots.push(buf);
    }

    // Commit all 4,608 tokens on GPU (first 4,600 via commit_captured_slots_batched,
    // then 8 via single-lane commit_context to exercise both paths past 4,096).
    let mut context = drafter
        .new_context_with_max_context(&device, Some(8192))
        .expect("new_context_with_max_context");
    let mut scratch = drafter.new_scratch(&device).expect("new_scratch");

    drafter
        .commit_captured_slots_batched(
            &device,
            &mut context,
            &TARGET_LAYER_IDS,
            HIDDEN_SIZE,
            TOTAL_CONTEXT_TOKENS,
            &gpu_slots,
            0,
            4600,
            0,
        )
        .expect("batched commit 4600 tokens");
    assert_eq!(context.committed, 4600);
    for l in 0..4 {
        assert_eq!(context.layer_capacity(l, &geometry), SLIDING_WINDOW);
        assert_eq!(context.layer_context_rows(l, &geometry), SLIDING_WINDOW);
    }
    assert!(context.layer_capacity(4, &geometry) >= 4600);
    assert_eq!(context.layer_context_rows(4, &geometry), 4600);

    // Commit remaining 8 tokens via single-lane encode_commit_captured_slots_small.
    {
        let enc = device.encode().expect("encoder");
        drafter
            .encode_commit_captured_slots_small(
                &enc,
                &mut scratch,
                &mut context,
                &TARGET_LAYER_IDS,
                HIDDEN_SIZE,
                TOTAL_CONTEXT_TOKENS,
                &gpu_slots,
                4600,
                8,
                4600,
            )
            .expect("small commit 8 tokens");
        enc.finish().expect("finish small commit");
    }
    assert_eq!(context.committed, TOTAL_CONTEXT_TOKENS as u64);
    for l in 0..4 {
        assert_eq!(context.layer_capacity(l, &geometry), SLIDING_WINDOW);
        assert_eq!(context.layer_context_rows(l, &geometry), SLIDING_WINDOW);
    }
    assert_eq!(
        context.layer_context_rows(4, &geometry),
        TOTAL_CONTEXT_TOKENS
    );

    // Build FP64 CPU reference KV buffers for all 5 layers:
    // - Layers 0..4 wrap into [0..4096) with RoPE.
    // - Layer 4 retains all 4,608 tokens linearly with ZERO RoPE.
    let mut cpu_ctx_keys: Vec<Vec<f64>> = (0..NUM_HIDDEN_LAYERS)
        .map(|l| {
            let rows = if l < 4 {
                SLIDING_WINDOW
            } else {
                TOTAL_CONTEXT_TOKENS
            };
            vec![0.0f64; rows * KV_DIM]
        })
        .collect();
    let mut cpu_ctx_values: Vec<Vec<f64>> = (0..NUM_HIDDEN_LAYERS)
        .map(|l| {
            let rows = if l < 4 {
                SLIDING_WINDOW
            } else {
                TOTAL_CONTEXT_TOKENS
            };
            vec![0.0f64; rows * KV_DIM]
        })
        .collect();

    // Process CPU context commit in 256-row chunks for speed and clarity.
    let capture_in = TARGET_LAYER_IDS.len() * HIDDEN_SIZE;
    for chunk_start in (0..TOTAL_CONTEXT_TOKENS).step_by(256) {
        let chunk_len = (TOTAL_CONTEXT_TOKENS - chunk_start).min(256);
        let mut cap = vec![0.0f64; chunk_len * capture_in];
        for r in 0..chunk_len {
            let tok = chunk_start + r;
            for (tap_idx, slot) in host_slots.iter().enumerate() {
                for c in 0..HIDDEN_SIZE {
                    cap[r * capture_in + tap_idx * HIDDEN_SIZE + c] =
                        f64::from(slot[tok * HIDDEN_SIZE + c]);
                }
            }
        }
        let proj = cpu_linear(&cap, &cpu.capture_proj, chunk_len, capture_in, HIDDEN_SIZE);
        let norm = cpu_rmsnorm(&proj, &cpu.hidden_norm, chunk_len, HIDDEN_SIZE);
        for (l, layer) in cpu.layers.iter().enumerate() {
            let k_raw = cpu_linear(&norm, &layer.k_proj, chunk_len, HIDDEN_SIZE, KV_DIM);
            let v_raw = cpu_linear(&norm, &layer.v_proj, chunk_len, HIDDEN_SIZE, KV_DIM);
            let apply_rope = l < 4;
            let k_rot = cpu_head_norm_and_maybe_rope(
                &k_raw,
                &layer.k_norm,
                chunk_len,
                KV_HEADS,
                chunk_start as u64,
                apply_rope,
            );
            for r in 0..chunk_len {
                let tok = chunk_start + r;
                let dst_slot = if l < 4 { tok % SLIDING_WINDOW } else { tok };
                for d in 0..KV_DIM {
                    cpu_ctx_keys[l][dst_slot * KV_DIM + d] = f64_round_bf16(k_rot[r * KV_DIM + d]);
                    cpu_ctx_values[l][dst_slot * KV_DIM + d] =
                        f64_round_bf16(v_raw[r * KV_DIM + d]);
                }
            }
        }
    }

    // Verify GPU committed KV matches FP64 CPU reference on every layer,
    // including wrapped slots 0..512 on Layers 0..3 and preserved pre-4096
    // slots 0..512 + post-4096 slots 4096..4608 on Layer 4.
    let row_bytes = KV_DIM * 2;
    for l in 0..NUM_HIDDEN_LAYERS {
        let rows = if l < 4 {
            SLIDING_WINDOW
        } else {
            TOTAL_CONTEXT_TOKENS
        };
        let gpu_k = bf16_bytes_to_f64(
            &context.keys[l]
                .read_range(0, rows * row_bytes)
                .expect("read gpu k"),
        );
        let gpu_v = bf16_bytes_to_f64(
            &context.values[l]
                .read_range(0, rows * row_bytes)
                .expect("read gpu v"),
        );
        // BF16 has 7 mantissa bits (1 ULP = 1/128 = 7.8e-3 relative) plus FP16
        // activation rounding in `commit_captured_slots_batched`.
        const KV_TOL_ABS: f64 = 1.0e-2;
        const KV_TOL_REL: f64 = 1.5e-2;
        let max_k_mag = cpu_ctx_keys[l].iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let max_v_mag = cpu_ctx_values[l]
            .iter()
            .fold(0.0f64, |m, &v| m.max(v.abs()));
        let max_k_diff = gpu_k
            .iter()
            .zip(cpu_ctx_keys[l].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let max_v_diff = gpu_v
            .iter()
            .zip(cpu_ctx_values[l].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let k_limit = KV_TOL_ABS + KV_TOL_REL * max_k_mag;
        let v_limit = KV_TOL_ABS + KV_TOL_REL * max_v_mag;
        assert!(
            max_k_diff <= k_limit,
            "layer {l} committed K diverged from FP64 reference: max_diff={max_k_diff} > {k_limit} (max_mag={max_k_mag})"
        );
        assert!(
            max_v_diff <= v_limit,
            "layer {l} committed V diverged from FP64 reference: max_diff={max_v_diff} > {v_limit} (max_mag={max_v_mag})"
        );
    }

    // Build Metal target vocabulary (BF16 embed + BF16 lm_head).
    let embed_buf = device.buffer_from_bytes(&embed_bytes).expect("embed buf");
    let head_buf = device.buffer_from_bytes(&lm_head_bytes).expect("head buf");
    let vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
        device: &device,
        vocab_size: VOCAB_SIZE,
        head_vocab_size: VOCAB_SIZE,
        hidden_size: HIDDEN_SIZE,
        embed: EmbedWeight::Bf16 { table: &embed_buf },
        head: MetalVocabHead::Linear(LinearWeight::Bf16 { weight: &head_buf }),
        linear_scratch: LinearScratch::new(),
    });

    // Run 16-row draft forward at rotary_position = 4608 (exercises GQA repeat=3
    // 8-SG Split-KV ring_mode=3 on both sliding layers 0..3 and full-attention Layer 4).
    let mut draft_tokens = vec![MASK_TOKEN_ID; BLOCK_SIZE];
    draft_tokens[0] = 42;
    let draft_token_bytes: Vec<u8> = draft_tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    scratch
        .tokens
        .write_bytes(&draft_token_bytes)
        .expect("write draft tokens");
    {
        let enc = device.encode().expect("forward encoder");
        drafter
            .forward(
                &enc,
                &mut scratch,
                &context,
                &vocab,
                TOTAL_CONTEXT_TOKENS as u64,
                BLOCK_SIZE,
            )
            .expect("drafter forward");
        enc.finish().expect("finish forward");
    }
    let gpu_logits = scratch
        .logits
        .read_f32()
        .expect("read gpu logits")
        .into_iter()
        .take(PROPOSALS * VOCAB_SIZE)
        .collect::<Vec<f32>>();

    let layer_ctx_rows = [
        SLIDING_WINDOW,
        SLIDING_WINDOW,
        SLIDING_WINDOW,
        SLIDING_WINDOW,
        TOTAL_CONTEXT_TOKENS,
    ];
    let layer_uses_rope = [true, true, true, true, false];
    let cpu_logits = cpu_forward_fp64(
        &cpu,
        &cpu_ctx_keys,
        &cpu_ctx_values,
        &layer_ctx_rows,
        &layer_uses_rope,
        &draft_tokens,
        TOTAL_CONTEXT_TOKENS as u64,
    );

    let max_logit_diff = gpu_logits
        .iter()
        .zip(cpu_logits.iter())
        .map(|(&g, &c)| (f64::from(g) - c).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_logit_diff <= 2e-2,
        "GPU 5-layer mixed drafter logits diverged from FP64 CPU reference at 4608 tokens: max_diff={max_logit_diff}"
    );

    // Negative controls on the FP64 CPU reference:
    // 1. If Layer 4 were wrongly truncated to 4096 rows, logits MUST diverge.
    let truncated_rows = [SLIDING_WINDOW; NUM_HIDDEN_LAYERS];
    let cpu_truncated = cpu_forward_fp64(
        &cpu,
        &cpu_ctx_keys,
        &cpu_ctx_values,
        &truncated_rows,
        &layer_uses_rope,
        &draft_tokens,
        TOTAL_CONTEXT_TOKENS as u64,
    );
    let trunc_diff = cpu_logits
        .iter()
        .zip(cpu_truncated.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        trunc_diff > 5e-3,
        "negative control: truncating Layer 4 at 4096 must visibly change logits (got {trunc_diff})"
    );

    // 2. If Layer 4 wrongly applied RoPE, logits MUST diverge.
    let all_rope = [true; NUM_HIDDEN_LAYERS];
    let cpu_wrong_rope = cpu_forward_fp64(
        &cpu,
        &cpu_ctx_keys,
        &cpu_ctx_values,
        &layer_ctx_rows,
        &all_rope,
        &draft_tokens,
        TOTAL_CONTEXT_TOKENS as u64,
    );
    let rope_diff = cpu_logits
        .iter()
        .zip(cpu_wrong_rope.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        rope_diff > 5e-3,
        "negative control: applying RoPE to Layer 4 must visibly change logits (got {rope_diff})"
    );

    // Variable-length DrafterContextSnapshot: CPU snapshot, GPU snapshot, binary
    // codec round-trip, reset -> restore, and fresh-context restore_with_device.
    let cpu_snap = context.snapshot(&geometry).expect("cpu snapshot");
    assert_eq!(cpu_snap.committed, TOTAL_CONTEXT_TOKENS as u64);
    assert_eq!(cpu_snap.active_rows, TOTAL_CONTEXT_TOKENS);
    for l in 0..4 {
        assert_eq!(cpu_snap.layer_rows(l, row_bytes), Some(SLIDING_WINDOW));
    }
    assert_eq!(
        cpu_snap.layer_rows(4, row_bytes),
        Some(TOTAL_CONTEXT_TOKENS)
    );

    let mut gpu_cap =
        DrafterGpuStateCapture::new_with_max_context(&device, &geometry, TOTAL_CONTEXT_TOKENS)
            .expect("gpu state capture");
    {
        let enc = device.encode().expect("gpu snapshot encoder");
        context
            .encode_gpu_snapshot(&enc, &geometry, &mut gpu_cap)
            .expect("encode_gpu_snapshot");
        enc.finish().expect("finish gpu snapshot");
    }
    let gpu_snap = gpu_cap.materialize().expect("materialize gpu snapshot");
    assert_eq!(gpu_snap.committed, cpu_snap.committed);
    assert_eq!(gpu_snap.active_rows, cpu_snap.active_rows);
    assert_eq!(gpu_snap.keys, cpu_snap.keys);
    assert_eq!(gpu_snap.values, cpu_snap.values);

    // Binary codec round-trip + negative controls.
    let encoded = cpu_snap.to_bytes();
    let decoded = DrafterContextSnapshot::from_bytes(&encoded).expect("decode snapshot");
    assert_eq!(decoded.committed, cpu_snap.committed);
    assert_eq!(decoded.active_rows, cpu_snap.active_rows);
    assert_eq!(decoded.keys, cpu_snap.keys);
    assert_eq!(decoded.values, cpu_snap.values);

    assert!(
        DrafterContextSnapshot::from_bytes(&encoded[..10]).is_err(),
        "truncated header must fail"
    );
    let mut bad_magic = encoded.clone();
    bad_magic[0] = b'X';
    assert!(
        DrafterContextSnapshot::from_bytes(&bad_magic).is_err(),
        "bad magic must fail"
    );
    let mut with_trailing = encoded.clone();
    with_trailing.push(0xAA);
    assert!(
        DrafterContextSnapshot::from_bytes(&with_trailing).is_err(),
        "trailing bytes must fail"
    );

    // Zero out live context KV buffers + reset committed = 0, then restore and
    // verify bit-exact identical draft logits.
    let zero_sliding = vec![0u8; SLIDING_WINDOW * row_bytes];
    let zero_full = vec![0u8; TOTAL_CONTEXT_TOKENS * row_bytes];
    for l in 0..4 {
        context.keys[l]
            .write_range(0, &zero_sliding)
            .expect("zero sliding k");
        context.values[l]
            .write_range(0, &zero_sliding)
            .expect("zero sliding v");
    }
    context.keys[4]
        .write_range(0, &zero_full)
        .expect("zero full k");
    context.values[4]
        .write_range(0, &zero_full)
        .expect("zero full v");
    context.committed = 0;

    context
        .restore(&decoded, &geometry)
        .expect("restore into reset context");
    assert_eq!(context.committed, TOTAL_CONTEXT_TOKENS as u64);

    scratch
        .tokens
        .write_bytes(&draft_token_bytes)
        .expect("write tokens");
    {
        let enc = device.encode().expect("restored forward encoder");
        drafter
            .forward(
                &enc,
                &mut scratch,
                &context,
                &vocab,
                TOTAL_CONTEXT_TOKENS as u64,
                BLOCK_SIZE,
            )
            .expect("restored forward");
        enc.finish().expect("finish restored forward");
    }
    let restored_logits = scratch
        .logits
        .read_f32()
        .expect("read restored logits")
        .into_iter()
        .take(PROPOSALS * VOCAB_SIZE)
        .collect::<Vec<f32>>();
    assert_eq!(
        restored_logits, gpu_logits,
        "reset -> restore must reproduce bit-exact draft logits at 4608 tokens"
    );

    // Also restore into a brand-new context (starting at 4096 capacity) via
    // restore_with_device, verifying automatic Layer 4 buffer growth.
    let mut fresh_ctx = drafter.new_context(&device).expect("fresh context");
    assert_eq!(fresh_ctx.layer_capacity(4, &geometry), SLIDING_WINDOW);
    fresh_ctx
        .restore_with_device(&device, &decoded, &geometry)
        .expect("restore_with_device into fresh context");
    assert!(fresh_ctx.layer_capacity(4, &geometry) >= TOTAL_CONTEXT_TOKENS);
    assert_eq!(
        fresh_ctx.layer_context_rows(4, &geometry),
        TOTAL_CONTEXT_TOKENS
    );
    scratch
        .tokens
        .write_bytes(&draft_token_bytes)
        .expect("write tokens");
    {
        let enc = device.encode().expect("fresh restored forward encoder");
        drafter
            .forward(
                &enc,
                &mut scratch,
                &fresh_ctx,
                &vocab,
                TOTAL_CONTEXT_TOKENS as u64,
                BLOCK_SIZE,
            )
            .expect("fresh restored forward");
        enc.finish().expect("finish fresh restored forward");
    }
    let fresh_restored_logits = scratch
        .logits
        .read_f32()
        .expect("read fresh restored logits")
        .into_iter()
        .take(PROPOSALS * VOCAB_SIZE)
        .collect::<Vec<f32>>();
    assert_eq!(
        fresh_restored_logits, gpu_logits,
        "fresh restore_with_device must reproduce bit-exact draft logits at 4608 tokens"
    );

    // Verify multi-lane batched commit & forward (c = 2) honors the `_pair` guard
    // and Layer 4 NoPE + full-attention growth identically to single-lane.
    let mut lane0 = drafter.new_context(&device).expect("lane0");
    let mut lane1 = drafter.new_context(&device).expect("lane1");
    // Restore 4600 tokens into both lanes, then commit the last 8 tokens via batched commit.
    let snap_4600 = {
        let mut tmp = drafter.new_context(&device).expect("tmp 4600");
        drafter
            .commit_captured_slots_batched(
                &device,
                &mut tmp,
                &TARGET_LAYER_IDS,
                HIDDEN_SIZE,
                TOTAL_CONTEXT_TOKENS,
                &gpu_slots,
                0,
                4600,
                0,
            )
            .expect("commit 4600");
        tmp.snapshot(&geometry).expect("snap 4600")
    };
    lane0
        .restore_with_device(&device, &snap_4600, &geometry)
        .expect("restore lane0");
    lane1
        .restore_with_device(&device, &snap_4600, &geometry)
        .expect("restore lane1");

    let mut batch = DrafterBatchScratch::new(&device, &geometry, drafter.selector_geometry(), 2)
        .expect("batch scratch");
    let cap_ref = CaptureSlotsRef {
        layer_count: TARGET_LAYER_IDS.len(),
        hidden_size: HIDDEN_SIZE,
        max_rows: TOTAL_CONTEXT_TOKENS,
        slots: &gpu_slots,
    };
    {
        let mut lanes = vec![
            BatchDraftLane {
                context: &mut lane0,
                pending_commit: Some(PendingCommitSpec {
                    slot_row_offset: 4600,
                    rows: 8,
                    rotary_base: 4600,
                }),
                tokens: &draft_tokens,
                rotary_position: TOTAL_CONTEXT_TOKENS as u64,
                allow_vocab_subset: false,
            },
            BatchDraftLane {
                context: &mut lane1,
                pending_commit: Some(PendingCommitSpec {
                    slot_row_offset: 4600,
                    rows: 8,
                    rotary_base: 4600,
                }),
                tokens: &draft_tokens,
                rotary_position: TOTAL_CONTEXT_TOKENS as u64,
                allow_vocab_subset: false,
            },
        ];
        let prepared = drafter
            .prepare_batch_tree_scores(&mut batch, &mut [], &mut lanes, &vocab, PROPOSALS)
            .expect("prepare_batch_tree_scores");
        let enc = device.encode().expect("batch encoder");
        drafter
            .encode_batch_tree_scores_from_slots(
                &enc,
                &mut batch,
                &prepared,
                Some(cap_ref),
                &mut [],
                &mut lanes,
                &vocab,
                "mixed-test",
            )
            .expect("encode_batch_tree_scores_from_slots");
        enc.finish().expect("finish batch commit+forward");
    }
    assert_eq!(lane0.committed, TOTAL_CONTEXT_TOKENS as u64);
    assert_eq!(lane1.committed, TOTAL_CONTEXT_TOKENS as u64);
    assert_eq!(lane0.layer_context_rows(4, &geometry), TOTAL_CONTEXT_TOKENS);
    assert_eq!(lane1.layer_context_rows(4, &geometry), TOTAL_CONTEXT_TOKENS);

    let batch_logits = batch.logits.read_f32().expect("read batch logits");
    let lane_stride = PROPOSALS * VOCAB_SIZE;
    let max_logit_mag = gpu_logits.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let batch_limit = 1.0e-2f32 + 3.0e-3f32 * max_logit_mag;
    for lane_idx in 0..2 {
        let slice = &batch_logits[lane_idx * lane_stride..(lane_idx + 1) * lane_stride];
        let diff = slice
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff <= batch_limit,
            "batched lane {lane_idx} logits diverged from single-lane at 4608 tokens: max_diff={diff} > {batch_limit}"
        );
        for p in 0..PROPOSALS {
            let b_row = &slice[p * VOCAB_SIZE..(p + 1) * VOCAB_SIZE];
            let s_row = &gpu_logits[p * VOCAB_SIZE..(p + 1) * VOCAB_SIZE];
            let b_arg = b_row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let s_arg = s_row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(
                b_arg, s_arg,
                "batched lane {lane_idx} proposal {p} argmax mismatch vs single-lane"
            );
        }
    }

    // Active max_context bound enforcement: a context capped at 4096 must fail
    // closed when asked to commit past 4096 on a full_attention layer.
    let mut capped_ctx =
        DrafterContext::new_with_max_context(&device, geometry.clone(), Some(4096))
            .expect("capped context");
    let err = drafter.commit_captured_slots_batched(
        &device,
        &mut capped_ctx,
        &TARGET_LAYER_IDS,
        HIDDEN_SIZE,
        TOTAL_CONTEXT_TOKENS,
        &gpu_slots,
        0,
        4200,
        0,
    );
    assert!(
        err.is_err(),
        "full_attention commit exceeding max_context=4096 must fail closed"
    );

    // Active max_context < sliding_window must ALSO fail closed before
    // `needed_rows <= current_cap` short-circuits, and restore() must reject
    // snapshots whose committed > max_context.
    let mut tightly_capped =
        DrafterContext::new_with_max_context(&device, geometry.clone(), Some(512))
            .expect("tightly capped context");
    assert!(
        tightly_capped
            .reserve_full_attention(&device, &geometry, 1024)
            .is_err(),
        "reserve_full_attention must enforce max_context=512 even when current_cap=4096"
    );
    assert!(
        tightly_capped.restore(&decoded, &geometry).is_err(),
        "restore must reject snapshot with committed=4608 > max_context=512"
    );

    // Crafted snapshot invariants: committed=4096, active_rows=1 must be rejected
    // by restore() on both full-attention and sliding-only geometries.
    let crafted_mismatch = DrafterContextSnapshot {
        committed: 4096,
        active_rows: 1,
        keys: vec![vec![0u8; row_bytes]; NUM_HIDDEN_LAYERS],
        values: vec![vec![0u8; row_bytes]; NUM_HIDDEN_LAYERS],
    };
    assert!(
        fresh_ctx.restore(&crafted_mismatch, &geometry).is_err(),
        "restore must reject crafted committed=4096, active_rows=1 on full-attention geometry"
    );
    let mut sliding_only_geom = geometry.clone();
    sliding_only_geom.layer_types = None;
    let mut sliding_ctx =
        DrafterContext::new(&device, sliding_only_geom.clone()).expect("sliding context");
    assert!(
        sliding_ctx
            .restore(&crafted_mismatch, &sliding_only_geom)
            .is_err(),
        "restore must reject crafted committed=4096, active_rows=1 on sliding-only geometry"
    );

    // Snapshot codec invariants: active_rows > committed, inconsistent zero/non-zero,
    // and empty layers with active_rows > 0 must fail closed in from_bytes().
    let mut bad_active_gt_committed = DrafterContextSnapshot {
        committed: 4,
        active_rows: 5,
        keys: vec![vec![1u8; 8]],
        values: vec![vec![1u8; 8]],
    }
    .to_bytes();
    assert!(
        DrafterContextSnapshot::from_bytes(&bad_active_gt_committed).is_err(),
        "from_bytes must reject active_rows > committed"
    );
    // Patch committed=4096, active_rows=0 on a 1-layer snapshot.
    bad_active_gt_committed[8..16].copy_from_slice(&4096u64.to_le_bytes());
    bad_active_gt_committed[16..24].copy_from_slice(&0u64.to_le_bytes());
    assert!(
        DrafterContextSnapshot::from_bytes(&bad_active_gt_committed).is_err(),
        "from_bytes must reject committed > 0 with active_rows == 0"
    );

    // DrafterGpuStateCapture::new_with_max_context must return Err (never panic) on overflow.
    assert!(
        DrafterGpuStateCapture::new_with_max_context(&device, &geometry, usize::MAX).is_err(),
        "DrafterGpuStateCapture::new_with_max_context must return Err on overflow"
    );

    // Drafter::planned_resident_bytes_with_max_context must accurately price Layer 4
    // at 128K (512 MiB for 8 KV heads * 128 head_dim * 2 B * 2 K/V) vs sliding_window=4096 (16 MiB).
    let base_bytes = drafter
        .planned_resident_bytes()
        .expect("planned_resident_bytes");
    let bytes_128k = drafter
        .planned_resident_bytes_with_max_context(131_072)
        .expect("planned_resident_bytes_with_max_context(128K)");
    let expected_layer4_delta = (131_072 - SLIDING_WINDOW) * row_bytes * 2;
    assert_eq!(
        bytes_128k - base_bytes,
        expected_layer4_delta,
        "planned_resident_bytes_with_max_context(128K) must add exact Layer 4 full-attention delta"
    );
}

#[test]
fn upload_plan_refuses_mismatched_conv_kernel_size_tensor_shapes() {
    let dir = TempDir::new("mixed-bad-conv-shape");
    let config_json = json!({
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "num_hidden_layers": 1,
        "num_target_layers": NUM_TARGET_LAYERS,
        "vocab_size": VOCAB_SIZE,
        "is_causal": false,
        "sliding_window": SLIDING_WINDOW,
        "num_attention_heads": QUERY_HEADS,
        "num_key_value_heads": KV_HEADS,
        "rope_parameters": {
            "rope_theta": ROPE_THETA,
            "rope_type": "default"
        },
        "dflash_config": {
            "block_size": BLOCK_SIZE,
            "conv_group_size": CONV_GROUP_SIZE,
            "conv_kernel_size": 4,
            "selector_rank": SELECTOR_RANK,
            "selector_top_k": SELECTOR_TOP_K,
            "target_layer_ids": TARGET_LAYER_IDS,
            "mask_token_id": MASK_TOKEN_ID,
            "tap_mode": "block_readout"
        }
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config_json).expect("config json"),
    )
    .expect("write config.json");

    let names = LayerTensors::new(0);
    // Provide conv_kernel_size = 2 shaped base_kernel when config declares conv_kernel_size = 4.
    let bad_base = Tensor {
        name: names.attention_conv_base(),
        dtype: "BF16".to_string(),
        shape: vec![CONV_STAGES, 2, HIDDEN_SIZE],
        bytes: vec![0u8; CONV_STAGES * 2 * HIDDEN_SIZE * 2],
    };
    write_safetensors(dir.path(), &[bad_base]);
    let err = Drafter::open(dir.path()).expect_err("mismatched conv base_kernel shape must fail");
    assert!(
        err.to_string().contains("attention_conv.base_kernel"),
        "expected error to name attention_conv.base_kernel, got: {err}"
    );

    // Now provide valid base_kernel (taps = 4) but truncated kernel_projection (taps = 2).
    let good_base = Tensor {
        name: names.attention_conv_base(),
        dtype: "BF16".to_string(),
        shape: vec![CONV_STAGES, 4, HIDDEN_SIZE],
        bytes: vec![0u8; CONV_STAGES * 4 * HIDDEN_SIZE * 2],
    };
    let bad_proj = Tensor {
        name: names.attention_conv_projection(),
        dtype: "BF16".to_string(),
        shape: vec![CONV_STAGES * 2 * CONV_GROUPS, HIDDEN_SIZE],
        bytes: vec![0u8; CONV_STAGES * 2 * CONV_GROUPS * HIDDEN_SIZE * 2],
    };
    write_safetensors(dir.path(), &[good_base, bad_proj]);
    let err =
        Drafter::open(dir.path()).expect_err("truncated conv kernel_projection shape must fail");
    assert!(
        err.to_string().contains("attention_conv.kernel_projection"),
        "expected error to name attention_conv.kernel_projection, got: {err}"
    );
}
