//! End-to-end GPU numerical tests for mixed-precision `Qwen3_5` checkpoints
//! (`Q4G64`, `Q6G64`, `Q8G64`, and unquantized `BF16`), including untied and
//! tied embeddings and the `VocabularyRef` (`QuantizedWeightRef`) seam shared
//! with DFlash2.

#![cfg(feature = "device-tests")]

use std::collections::BTreeMap;
use std::path::PathBuf;

use metal::validation::q6_q8_affine::{pack_q6_words, pack_q8_words};
use qwen3_5::model::{Model, DRAFTER_KERNELS};
use qwen3_5::QuantBits;
use serde_json::json;

#[derive(Clone, Copy, Debug)]
enum Spec {
    Q4,
    Q6,
    Q8,
    Bf16Explicit,
    Bf16Implicit,
}

struct CpuMatrix {
    out: usize,
    input: usize,
    dequant_f64: Vec<f64>,
}

impl CpuMatrix {
    fn matmul(&self, x: &[f64], rows: usize) -> Vec<f64> {
        assert_eq!(x.len(), rows * self.input);
        let mut y = vec![0.0f64; rows * self.out];
        for r in 0..rows {
            let xr = &x[r * self.input..(r + 1) * self.input];
            for o in 0..self.out {
                let wr = &self.dequant_f64[o * self.input..(o + 1) * self.input];
                let mut sum = 0.0f64;
                for k in 0..self.input {
                    sum += xr[k] * wr[k];
                }
                y[r * self.out + o] = sum;
            }
        }
        y
    }

    fn gather(&self, tokens: &[u32]) -> Vec<f64> {
        let mut out = Vec::with_capacity(tokens.len() * self.input);
        for &t in tokens {
            let row = t as usize;
            out.extend_from_slice(&self.dequant_f64[row * self.input..(row + 1) * self.input]);
        }
        out
    }
}

fn bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn bf16_to_f64(bits: u16) -> f64 {
    f32::from_bits(u32::from(bits) << 16) as f64
}

fn pack_q4_words(values: &[u8]) -> Vec<u32> {
    assert_eq!(values.len() % 8, 0);
    values
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| {
            let mut w = 0u32;
            for (i, &q) in chunk.iter().enumerate() {
                w |= u32::from(q & 0x0F) << (i * 4);
            }
            w
        })
        .collect()
}

struct ShardBuilder {
    entries: BTreeMap<String, (String, Vec<usize>, usize, usize)>,
    payload: Vec<u8>,
}

impl ShardBuilder {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            payload: Vec::new(),
        }
    }

    fn align(&mut self, alignment: usize) {
        let rem = self.payload.len() % alignment;
        if rem != 0 {
            self.payload
                .resize(self.payload.len() + (alignment - rem), 0);
        }
    }

    fn push_raw(&mut self, key: &str, dtype: &str, shape: Vec<usize>, bytes: &[u8]) {
        self.align(16);
        let start = self.payload.len();
        self.payload.extend_from_slice(bytes);
        let end = self.payload.len();
        self.entries
            .insert(key.to_string(), (dtype.to_string(), shape, start, end));
    }

    fn push_bf16_vec(&mut self, key: &str, shape: Vec<usize>, values: &[f32]) -> Vec<f64> {
        let mut raw = Vec::with_capacity(values.len() * 2);
        let mut out = Vec::with_capacity(values.len());
        for &v in values {
            let b = bf16_bits(v);
            raw.extend_from_slice(&b.to_le_bytes());
            out.push(bf16_to_f64(b));
        }
        self.push_raw(key, "BF16", shape, &raw);
        out
    }

    fn push_f32_vec(&mut self, key: &str, shape: Vec<usize>, values: &[f32]) -> Vec<f64> {
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push_raw(key, "F32", shape, &raw);
        values.iter().map(|&v| v as f64).collect()
    }

    fn push_linear(
        &mut self,
        base_key: &str,
        out: usize,
        input: usize,
        spec: Spec,
        seed: u64,
    ) -> CpuMatrix {
        let mut state = seed | 1;
        let mut next_u64 = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state
        };

        match spec {
            Spec::Bf16Explicit | Spec::Bf16Implicit => {
                let mut raw = Vec::with_capacity(out * input * 2);
                let mut dequant_f64 = Vec::with_capacity(out * input);
                for _ in 0..(out * input) {
                    let unit = ((next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
                    let v = (unit * 2.0 - 1.0) * 0.12;
                    let b = bf16_bits(v);
                    raw.extend_from_slice(&b.to_le_bytes());
                    dequant_f64.push(bf16_to_f64(b));
                }
                self.push_raw(
                    &format!("{base_key}.weight"),
                    "BF16",
                    vec![out, input],
                    &raw,
                );
                CpuMatrix {
                    out,
                    input,
                    dequant_f64,
                }
            }
            Spec::Q4 | Spec::Q6 | Spec::Q8 => {
                assert_eq!(input % 64, 0);
                let groups = input / 64;
                let (bits, q_mask, mid, step): (usize, u8, f32, f32) = match spec {
                    Spec::Q4 => (4, 0x0F, 7.5, 0.015),
                    Spec::Q6 => (6, 0x3F, 31.5, 0.0035),
                    Spec::Q8 => (8, 0xFF, 127.5, 0.0009),
                    _ => unreachable!(),
                };
                let mut quants = Vec::with_capacity(out * input);
                for _ in 0..(out * input) {
                    quants.push(((next_u64() >> 48) as u8) & q_mask);
                }
                let mut scales_u16 = Vec::with_capacity(out * groups);
                let mut biases_u16 = Vec::with_capacity(out * groups);
                for r in 0..out {
                    for g in 0..groups {
                        let s = step * (0.7 + ((r * 7 + g * 3) % 19) as f32 * 0.04);
                        let b = -mid * s + (((r + g) % 11) as f32 - 5.0) * 0.002;
                        scales_u16.push(bf16_bits(s));
                        biases_u16.push(bf16_bits(b));
                    }
                }

                let words_per_row = input * bits / 32;
                let mut packed_words = Vec::with_capacity(out * words_per_row);
                let mut dequant_f64 = Vec::with_capacity(out * input);
                for r in 0..out {
                    let q_row = &quants[r * input..(r + 1) * input];
                    match bits {
                        4 => packed_words.extend_from_slice(&pack_q4_words(q_row)),
                        6 => packed_words.extend_from_slice(&pack_q6_words(q_row)),
                        8 => packed_words.extend_from_slice(&pack_q8_words(q_row)),
                        _ => unreachable!(),
                    }
                    for g in 0..groups {
                        let sc = bf16_to_f64(scales_u16[r * groups + g]);
                        let bi = bf16_to_f64(biases_u16[r * groups + g]);
                        for e in 0..64 {
                            dequant_f64.push((q_row[g * 64 + e] as f64) * sc + bi);
                        }
                    }
                }

                let packed_bytes: Vec<u8> =
                    packed_words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let scales_bytes: Vec<u8> =
                    scales_u16.iter().flat_map(|w| w.to_le_bytes()).collect();
                let biases_bytes: Vec<u8> =
                    biases_u16.iter().flat_map(|w| w.to_le_bytes()).collect();

                self.push_raw(
                    &format!("{base_key}.weight"),
                    "U32",
                    vec![out, words_per_row],
                    &packed_bytes,
                );
                self.push_raw(
                    &format!("{base_key}.scales"),
                    "BF16",
                    vec![out, groups],
                    &scales_bytes,
                );
                self.push_raw(
                    &format!("{base_key}.biases"),
                    "BF16",
                    vec![out, groups],
                    &biases_bytes,
                );

                CpuMatrix {
                    out,
                    input,
                    dequant_f64,
                }
            }
        }
    }

    fn write_safetensors(&self, path: &std::path::Path) {
        let mut map = serde_json::Map::new();
        map.insert("__metadata__".to_string(), json!({"format": "mlx"}));
        for (k, (dtype, shape, start, end)) in &self.entries {
            map.insert(
                k.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(map)).unwrap();
        let mut file_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&self.payload);
        std::fs::write(path, file_bytes).unwrap();
    }
}

fn rmsnorm_f64(x: &[f64], w: &[f64], rows: usize, width: usize, eps: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * width];
    for r in 0..rows {
        let xr = &x[r * width..(r + 1) * width];
        let sum_sq: f64 = xr.iter().map(|&v| v * v).sum();
        let scale = 1.0 / (sum_sq / (width as f64) + eps).sqrt();
        for c in 0..width {
            out[r * width + c] = xr[c] * scale * w[c];
        }
    }
    out
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

struct CpuQwen35Ref {
    hidden: usize,
    intermediate: usize,
    vocab: usize,
    eps: f64,
    // Layer 0: Gated Delta
    k_heads: usize,
    k_head_dim: usize,
    v_heads: usize,
    v_head_dim: usize,
    embed: CpuMatrix,
    l0_in_norm: Vec<f64>,
    l0_post_norm: Vec<f64>,
    l0_qkv: CpuMatrix,
    l0_z: CpuMatrix,
    l0_a: CpuMatrix,
    l0_b: CpuMatrix,
    l0_out: CpuMatrix,
    l0_conv: Vec<f64>, // [conv_dim, 4]
    l0_norm: Vec<f64>, // [v_head_dim]
    l0_a_log: Vec<f64>,
    l0_dt_bias: Vec<f64>,
    l0_gate: CpuMatrix,
    l0_up: CpuMatrix,
    l0_down: CpuMatrix,
    // Layer 1: Full Attention
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f64,
    l1_in_norm: Vec<f64>,
    l1_post_norm: Vec<f64>,
    l1_q: CpuMatrix,
    l1_k: CpuMatrix,
    l1_v: CpuMatrix,
    l1_o: CpuMatrix,
    l1_q_norm: Vec<f64>,
    l1_k_norm: Vec<f64>,
    l1_gate: CpuMatrix,
    l1_up: CpuMatrix,
    l1_down: CpuMatrix,
    final_norm: Vec<f64>,
    lm_head: CpuMatrix,
}

impl CpuQwen35Ref {
    fn forward_sequence(&self, tokens: &[u32]) -> Vec<f32> {
        let rows = tokens.len();
        let mut x = self.embed.gather(tokens);

        // --- Layer 0: Gated Delta ---
        let normed0 = rmsnorm_f64(&x, &self.l0_in_norm, rows, self.hidden, self.eps);
        let mut conv_qkv = self.l0_qkv.matmul(&normed0, rows);
        let z = self.l0_z.matmul(&normed0, rows);
        let a = self.l0_a.matmul(&normed0, rows);
        let b = self.l0_b.matmul(&normed0, rows);

        let key_total = self.k_heads * self.k_head_dim;
        let val_total = self.v_heads * self.v_head_dim;
        let conv_dim = 2 * key_total + val_total;

        // Causal conv1d (kernel=4, zero initial state) + SiLU
        let mut conv_state = vec![0.0f64; 3 * conv_dim];
        for t in 0..rows {
            for ch in 0..conv_dim {
                let w = &self.l0_conv[ch * 4..ch * 4 + 4];
                let s0 = conv_state[ch];
                let s1 = conv_state[conv_dim + ch];
                let s2 = conv_state[2 * conv_dim + ch];
                let x3 = conv_qkv[t * conv_dim + ch];
                let acc = w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * x3;
                conv_qkv[t * conv_dim + ch] = silu_f64(acc);
                conv_state[ch] = s1;
                conv_state[conv_dim + ch] = s2;
                conv_state[2 * conv_dim + ch] = x3;
            }
        }

        // normalize_qk
        let inv_scale = (self.k_head_dim as f64).powf(-0.5);
        let q_factor = inv_scale * inv_scale;
        let rms_eps = 1e-6 * inv_scale * inv_scale;
        for t in 0..rows {
            let row = &mut conv_qkv[t * conv_dim..(t + 1) * conv_dim];
            for h in 0..self.k_heads {
                let qh = &mut row[h * self.k_head_dim..(h + 1) * self.k_head_dim];
                let q_sq: f64 = qh.iter().map(|&v| v * v).sum();
                let qs = q_factor / (q_sq / (self.k_head_dim as f64) + rms_eps).sqrt();
                for v in qh.iter_mut() {
                    *v *= qs;
                }
                let kh = &mut row
                    [key_total + h * self.k_head_dim..key_total + (h + 1) * self.k_head_dim];
                let k_sq: f64 = kh.iter().map(|&v| v * v).sum();
                let ks = inv_scale / (k_sq / (self.k_head_dim as f64) + rms_eps).sqrt();
                for v in kh.iter_mut() {
                    *v *= ks;
                }
            }
        }

        // gdn_gates + gdn_step
        let key_repeat = self.v_heads / self.k_heads;
        let mut rec_state = vec![0.0f64; self.v_heads * self.v_head_dim * self.k_head_dim];
        let mut delta = vec![0.0f64; rows * val_total];
        for t in 0..rows {
            let row = &conv_qkv[t * conv_dim..(t + 1) * conv_dim];
            for vh in 0..self.v_heads {
                let kh = vh / key_repeat;
                let qh = &row[kh * self.k_head_dim..(kh + 1) * self.k_head_dim];
                let kh_slice =
                    &row[key_total + kh * self.k_head_dim..key_total + (kh + 1) * self.k_head_dim];
                let av = a[t * self.v_heads + vh];
                let bv = b[t * self.v_heads + vh];
                let softplus = (1.0 + (av + self.l0_dt_bias[vh]).exp()).ln();
                let g = (-self.l0_a_log[vh].exp() * softplus).exp();
                let beta = sigmoid_f64(bv);

                for vd in 0..self.v_head_dim {
                    let srow = &mut rec_state[(vh * self.v_head_dim + vd) * self.k_head_dim
                        ..(vh * self.v_head_dim + vd + 1) * self.k_head_dim];
                    let mut memory = 0.0f64;
                    for d in 0..self.k_head_dim {
                        srow[d] *= g;
                        memory += kh_slice[d] * srow[d];
                    }
                    let v_elem = row[2 * key_total + vh * self.v_head_dim + vd];
                    let corr = (v_elem - memory) * beta;
                    let mut y = 0.0f64;
                    for d in 0..self.k_head_dim {
                        srow[d] += kh_slice[d] * corr;
                        y += srow[d] * qh[d];
                    }
                    delta[(t * self.v_heads + vh) * self.v_head_dim + vd] = y;
                }
            }
        }

        // gdn_norm_gate
        let mut gated = vec![0.0f64; rows * val_total];
        for t in 0..rows {
            for vh in 0..self.v_heads {
                let base = (t * self.v_heads + vh) * self.v_head_dim;
                let dh = &delta[base..base + self.v_head_dim];
                let zh = &z[base..base + self.v_head_dim];
                let sq: f64 = dh.iter().map(|&v| v * v).sum();
                let sc = 1.0 / (sq / (self.v_head_dim as f64) + self.eps).sqrt();
                for vd in 0..self.v_head_dim {
                    gated[base + vd] = silu_f64(zh[vd]) * (dh[vd] * sc * self.l0_norm[vd]);
                }
            }
        }
        let proj0 = self.l0_out.matmul(&gated, rows);
        for i in 0..x.len() {
            x[i] += proj0[i];
        }

        // Layer 0 MLP
        let mlp_in0 = rmsnorm_f64(&x, &self.l0_post_norm, rows, self.hidden, self.eps);
        let g0 = self.l0_gate.matmul(&mlp_in0, rows);
        let u0 = self.l0_up.matmul(&mlp_in0, rows);
        let act0: Vec<f64> = g0
            .iter()
            .zip(&u0)
            .map(|(&gv, &uv)| silu_f64(gv) * uv)
            .collect();
        let d0 = self.l0_down.matmul(&act0, rows);
        for i in 0..x.len() {
            x[i] += d0[i];
        }
        assert_eq!(act0.len(), rows * self.intermediate);

        // --- Layer 1: Full Attention ---
        let normed1 = rmsnorm_f64(&x, &self.l1_in_norm, rows, self.hidden, self.eps);
        let qg = self.l1_q.matmul(&normed1, rows);
        let mut k = self.l1_k.matmul(&normed1, rows);
        let v = self.l1_v.matmul(&normed1, rows);

        let q_width = self.q_heads * self.head_dim;
        let kv_width = self.kv_heads * self.head_dim;
        let mut q = vec![0.0f64; rows * q_width];
        let mut out_gate = vec![0.0f64; rows * q_width];
        for t in 0..rows {
            for h in 0..self.q_heads {
                let src = t * (2 * q_width) + h * (2 * self.head_dim);
                let dst = t * q_width + h * self.head_dim;
                q[dst..dst + self.head_dim].copy_from_slice(&qg[src..src + self.head_dim]);
                out_gate[dst..dst + self.head_dim]
                    .copy_from_slice(&qg[src + self.head_dim..src + 2 * self.head_dim]);
            }
        }
        q = rmsnorm_f64(
            &q,
            &self.l1_q_norm,
            rows * self.q_heads,
            self.head_dim,
            self.eps,
        );
        k = rmsnorm_f64(
            &k,
            &self.l1_k_norm,
            rows * self.kv_heads,
            self.head_dim,
            self.eps,
        );

        // Non-traditional RoPE on q and k
        let rot_half = self.rotary_dim / 2;
        for t in 0..rows {
            for h in 0..self.q_heads {
                let base = (t * self.q_heads + h) * self.head_dim;
                for i in 0..rot_half {
                    let freq = (t as f64)
                        * self
                            .rope_theta
                            .powf(-2.0 * (i as f64) / (self.rotary_dim as f64));
                    let (s, c) = freq.sin_cos();
                    let (x0, x1) = (q[base + i], q[base + i + rot_half]);
                    q[base + i] = x0 * c - x1 * s;
                    q[base + i + rot_half] = x0 * s + x1 * c;
                }
            }
            for h in 0..self.kv_heads {
                let base = (t * self.kv_heads + h) * self.head_dim;
                for i in 0..rot_half {
                    let freq = (t as f64)
                        * self
                            .rope_theta
                            .powf(-2.0 * (i as f64) / (self.rotary_dim as f64));
                    let (s, c) = freq.sin_cos();
                    let (x0, x1) = (k[base + i], k[base + i + rot_half]);
                    k[base + i] = x0 * c - x1 * s;
                    k[base + i + rot_half] = x0 * s + x1 * c;
                }
            }
        }

        // Causal GQA + sigmoid output gate
        let attn_scale = (self.head_dim as f64).powf(-0.5);
        let group_rep = self.q_heads / self.kv_heads;
        let mut attn_out = vec![0.0f64; rows * q_width];
        for t in 0..rows {
            for qh in 0..self.q_heads {
                let kvh = qh / group_rep;
                let q_vec = &q[(t * self.q_heads + qh) * self.head_dim
                    ..(t * self.q_heads + qh + 1) * self.head_dim];
                let mut scores = Vec::with_capacity(t + 1);
                let mut max_s = f64::NEG_INFINITY;
                for s_pos in 0..=t {
                    let k_vec = &k[(s_pos * kv_width + kvh * self.head_dim)
                        ..(s_pos * kv_width + (kvh + 1) * self.head_dim)];
                    let dot: f64 = q_vec.iter().zip(k_vec).map(|(&qv, &kv)| qv * kv).sum();
                    let sc = dot * attn_scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut denom = 0.0f64;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    denom += *sc;
                }
                let dst_base = (t * self.q_heads + qh) * self.head_dim;
                for d in 0..self.head_dim {
                    let mut acc = 0.0f64;
                    for (s_pos, &w) in scores.iter().enumerate() {
                        acc += (w / denom) * v[s_pos * kv_width + kvh * self.head_dim + d];
                    }
                    attn_out[dst_base + d] = acc * sigmoid_f64(out_gate[dst_base + d]);
                }
            }
        }

        let proj1 = self.l1_o.matmul(&attn_out, rows);
        for i in 0..x.len() {
            x[i] += proj1[i];
        }

        // Layer 1 MLP
        let mlp_in1 = rmsnorm_f64(&x, &self.l1_post_norm, rows, self.hidden, self.eps);
        let g1 = self.l1_gate.matmul(&mlp_in1, rows);
        let u1 = self.l1_up.matmul(&mlp_in1, rows);
        let act1: Vec<f64> = g1
            .iter()
            .zip(&u1)
            .map(|(&gv, &uv)| silu_f64(gv) * uv)
            .collect();
        let d1 = self.l1_down.matmul(&act1, rows);
        for i in 0..x.len() {
            x[i] += d1[i];
        }

        // Final norm + lm_head
        let final_h = rmsnorm_f64(&x, &self.final_norm, rows, self.hidden, self.eps);
        let logits = self.lm_head.matmul(&final_h, rows);
        assert_eq!(logits.len(), rows * self.vocab);
        logits.into_iter().map(|v| v as f32).collect()
    }
}

fn make_temp_model_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("genie-mixed-qwen35-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn build_mixed_model_fixture(
    tag: &str,
    tie_embeddings: bool,
    embed_spec: Spec,
) -> (PathBuf, CpuQwen35Ref) {
    let dir = make_temp_model_dir(tag);
    let hidden = 64usize;
    let intermediate = 128usize;
    let vocab = 64usize;
    let q_heads = 2usize;
    let kv_heads = 1usize;
    let head_dim = 32usize;
    let rotary_dim = 16usize;
    let rope_theta = 10_000.0f64;
    let k_heads = 2usize;
    let k_head_dim = 32usize;
    let v_heads = 2usize;
    let v_head_dim = 32usize;
    let eps = 1e-6f64;

    let mut sb = ShardBuilder::new();
    let embed = sb.push_linear(
        "language_model.model.embed_tokens",
        vocab,
        hidden,
        embed_spec,
        101,
    );
    let lm_head = if tie_embeddings {
        CpuMatrix {
            out: embed.out,
            input: embed.input,
            dequant_f64: embed.dequant_f64.clone(),
        }
    } else {
        sb.push_linear("language_model.lm_head", vocab, hidden, Spec::Q6, 102)
    };

    let norm_vec = |n: usize, seed: u64| -> Vec<f32> {
        (0..n)
            .map(|i| 0.85 + (((i as u64 + seed) * 13 % 17) as f32) * 0.02)
            .collect()
    };

    // Pre-sanitized MLX norms (`conv1d.weight` shape `[conv_dim, 4, 1]`)
    let final_norm = sb.push_bf16_vec(
        "language_model.model.norm.weight",
        vec![hidden],
        &norm_vec(hidden, 1),
    );

    // Layer 0: Gated Delta
    let l0 = "language_model.model.layers.0";
    let l0_in_norm = sb.push_bf16_vec(
        &format!("{l0}.input_layernorm.weight"),
        vec![hidden],
        &norm_vec(hidden, 2),
    );
    let l0_post_norm = sb.push_bf16_vec(
        &format!("{l0}.post_attention_layernorm.weight"),
        vec![hidden],
        &norm_vec(hidden, 3),
    );
    let conv_dim = 2 * k_heads * k_head_dim + v_heads * v_head_dim; // 192
    let l0_qkv = sb.push_linear(
        &format!("{l0}.linear_attn.in_proj_qkv"),
        conv_dim,
        hidden,
        Spec::Q6,
        201,
    );
    let l0_z = sb.push_linear(
        &format!("{l0}.linear_attn.in_proj_z"),
        v_heads * v_head_dim,
        hidden,
        Spec::Q4,
        202,
    );
    let l0_a = sb.push_linear(
        &format!("{l0}.linear_attn.in_proj_a"),
        v_heads,
        hidden,
        Spec::Bf16Explicit,
        203,
    );
    let l0_b = sb.push_linear(
        &format!("{l0}.linear_attn.in_proj_b"),
        v_heads,
        hidden,
        Spec::Bf16Implicit,
        204,
    );
    let l0_out = sb.push_linear(
        &format!("{l0}.linear_attn.out_proj"),
        hidden,
        v_heads * v_head_dim,
        Spec::Q8,
        205,
    );
    let conv_vals: Vec<f32> = (0..conv_dim * 4)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.03)
        .collect();
    let l0_conv = sb.push_bf16_vec(
        &format!("{l0}.linear_attn.conv1d.weight"),
        vec![conv_dim, 4, 1],
        &conv_vals,
    );
    let l0_norm = sb.push_bf16_vec(
        &format!("{l0}.linear_attn.norm.weight"),
        vec![v_head_dim],
        &norm_vec(v_head_dim, 4),
    );
    let l0_a_log = sb.push_f32_vec(
        &format!("{l0}.linear_attn.A_log"),
        vec![v_heads],
        &[-1.2f32, -0.7f32],
    );
    let l0_dt_bias = sb.push_f32_vec(
        &format!("{l0}.linear_attn.dt_bias"),
        vec![v_heads],
        &[0.15f32, -0.1f32],
    );
    // Mixed MLP on layer 0: Q4 gate + Q6 up + Q8 down (forces unfused gate+up and declines ANE FFN)
    let l0_gate = sb.push_linear(
        &format!("{l0}.mlp.gate_proj"),
        intermediate,
        hidden,
        Spec::Q4,
        210,
    );
    let l0_up = sb.push_linear(
        &format!("{l0}.mlp.up_proj"),
        intermediate,
        hidden,
        Spec::Q6,
        211,
    );
    let l0_down = sb.push_linear(
        &format!("{l0}.mlp.down_proj"),
        hidden,
        intermediate,
        Spec::Q8,
        212,
    );

    // Layer 1: Full Attention (`full_attention_interval = 2`)
    let l1 = "language_model.model.layers.1";
    let l1_in_norm = sb.push_bf16_vec(
        &format!("{l1}.input_layernorm.weight"),
        vec![hidden],
        &norm_vec(hidden, 5),
    );
    let l1_post_norm = sb.push_bf16_vec(
        &format!("{l1}.post_attention_layernorm.weight"),
        vec![hidden],
        &norm_vec(hidden, 6),
    );
    // Mixed QKV + BF16 o_proj
    let l1_q = sb.push_linear(
        &format!("{l1}.self_attn.q_proj"),
        q_heads * head_dim * 2,
        hidden,
        Spec::Q6,
        301,
    );
    let l1_k = sb.push_linear(
        &format!("{l1}.self_attn.k_proj"),
        kv_heads * head_dim,
        hidden,
        Spec::Q8,
        302,
    );
    let l1_v = sb.push_linear(
        &format!("{l1}.self_attn.v_proj"),
        kv_heads * head_dim,
        hidden,
        Spec::Q4,
        303,
    );
    let l1_o = sb.push_linear(
        &format!("{l1}.self_attn.o_proj"),
        hidden,
        q_heads * head_dim,
        Spec::Bf16Explicit,
        304,
    );
    let l1_q_norm = sb.push_bf16_vec(
        &format!("{l1}.self_attn.q_norm.weight"),
        vec![head_dim],
        &norm_vec(head_dim, 7),
    );
    let l1_k_norm = sb.push_bf16_vec(
        &format!("{l1}.self_attn.k_norm.weight"),
        vec![head_dim],
        &norm_vec(head_dim, 8),
    );
    let l1_gate = sb.push_linear(
        &format!("{l1}.mlp.gate_proj"),
        intermediate,
        hidden,
        Spec::Q4,
        310,
    );
    let l1_up = sb.push_linear(
        &format!("{l1}.mlp.up_proj"),
        intermediate,
        hidden,
        Spec::Q4,
        311,
    );
    let l1_down = sb.push_linear(
        &format!("{l1}.mlp.down_proj"),
        hidden,
        intermediate,
        Spec::Q6,
        312,
    );

    sb.write_safetensors(&dir.join("model.safetensors"));

    let mut quant_map = serde_json::Map::new();
    quant_map.insert("mode".into(), json!("affine"));
    quant_map.insert("bits".into(), json!(4));
    quant_map.insert("group_size".into(), json!(64));
    match embed_spec {
        Spec::Q4 => {}
        Spec::Q6 => {
            quant_map.insert(
                "language_model.model.embed_tokens".into(),
                json!({"bits": 6, "group_size": 64}),
            );
        }
        Spec::Q8 => {
            quant_map.insert(
                "language_model.model.embed_tokens".into(),
                json!({"bits": 8, "group_size": 64}),
            );
        }
        Spec::Bf16Explicit => {
            quant_map.insert("language_model.model.embed_tokens".into(), json!(false));
        }
        Spec::Bf16Implicit => {}
    }
    if !tie_embeddings {
        quant_map.insert(
            "language_model.lm_head".into(),
            json!({"bits": 6, "group_size": 64}),
        );
    }
    quant_map.insert(
        "language_model.model.layers.0.linear_attn.in_proj_qkv".into(),
        json!({"bits": 6, "group_size": 64}),
    );
    quant_map.insert(
        "language_model.model.layers.0.linear_attn.in_proj_a".into(),
        json!(false),
    );
    quant_map.insert(
        "language_model.model.layers.0.linear_attn.out_proj".into(),
        json!({"bits": 8, "group_size": 64}),
    );
    quant_map.insert(
        "language_model.model.layers.0.mlp.up_proj".into(),
        json!({"bits": 6, "group_size": 64}),
    );
    quant_map.insert(
        "language_model.model.layers.0.mlp.down_proj".into(),
        json!({"bits": 8, "group_size": 64}),
    );
    quant_map.insert(
        "model.language_model.layers.1.self_attn.q_proj".into(),
        json!({"bits": 6, "group_size": 64}),
    );
    quant_map.insert(
        "model.language_model.layers.1.self_attn.k_proj".into(),
        json!({"bits": 8, "group_size": 64}),
    );
    quant_map.insert(
        "model.language_model.layers.1.self_attn.o_proj".into(),
        json!(false),
    );
    quant_map.insert(
        "model.language_model.layers.1.mlp.down_proj".into(),
        json!({"bits": 6, "group_size": 64}),
    );

    let config_doc = json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "language_model_only": true,
        "tie_word_embeddings": tie_embeddings,
        "quantization": serde_json::Value::Object(quant_map),
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_hidden_layers": 2,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "full_attention_interval": 2,
            "linear_num_key_heads": k_heads,
            "linear_key_head_dim": k_head_dim,
            "linear_num_value_heads": v_heads,
            "linear_value_head_dim": v_head_dim,
            "linear_conv_kernel_dim": 4,
            "attention_bias": false,
            "attn_output_gate": true,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "vocab_size": vocab,
            "max_position_embeddings": 512,
            "tie_word_embeddings": tie_embeddings,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5
            }
        }
    });
    std::fs::write(dir.join("config.json"), config_doc.to_string()).unwrap();

    let cpu_ref = CpuQwen35Ref {
        hidden,
        intermediate,
        vocab,
        eps,
        k_heads,
        k_head_dim,
        v_heads,
        v_head_dim,
        embed,
        l0_in_norm,
        l0_post_norm,
        l0_qkv,
        l0_z,
        l0_a,
        l0_b,
        l0_out,
        l0_conv,
        l0_norm,
        l0_a_log,
        l0_dt_bias,
        l0_gate,
        l0_up,
        l0_down,
        q_heads,
        kv_heads,
        head_dim,
        rotary_dim,
        rope_theta,
        l1_in_norm,
        l1_post_norm,
        l1_q,
        l1_k,
        l1_v,
        l1_o,
        l1_q_norm,
        l1_k_norm,
        l1_gate,
        l1_up,
        l1_down,
        final_norm,
        lm_head,
    };
    (dir, cpu_ref)
}

fn assert_logits_close(label: &str, want: &[f32], got: &[f32], tol_abs: f32) {
    assert_eq!(want.len(), got.len(), "{label}: length mismatch");
    let mut worst = 0.0f32;
    for (i, (&w, &g)) in want.iter().zip(got).enumerate() {
        assert!(
            w.is_finite() && g.is_finite(),
            "{label}[{i}] non-finite: want={w}, got={g}"
        );
        let diff = (w - g).abs();
        worst = worst.max(diff);
        assert!(
            diff <= tol_abs,
            "{label}[{i}] mismatch: want={w}, got={g}, diff={diff:.3e} > tol={tol_abs:.3e}"
        );
    }
}

#[test]
fn mixed_precision_qwen3_5_decode_and_block_forward_match_cpu_f64_reference() {
    let (dir, cpu_ref) = build_mixed_model_fixture("untied-q8-q6-q4-bf16", false, Spec::Q8);
    let mut model = Model::open(&dir, 32).expect("mixed-precision Qwen3.5 model opens");

    // Non-Q4 FFN weights must cleanly decline ANE FFN staging.
    assert!(
        model.ane_ffn_weights().is_empty(),
        "ANE FFN weights must be empty when any FFN weight is non-Q4"
    );

    // 1. Single-token decode forward (`rows = 1`, exercising `q6_matmul_row`, `q8_matmul_row`,
    //    `bf16_matmul` row path, and `embed_gather_q8`) across 4 sequential tokens.
    let decode_tokens: [u32; 4] = [3, 17, 42, 9];
    let want_seq = cpu_ref.forward_sequence(&decode_tokens);
    for (step_idx, &tok) in decode_tokens.iter().enumerate() {
        model
            .forward(tok, |_, _| Ok(()))
            .expect("single-token mixed-precision forward succeeds");
        let got_row = model.last_logits().expect("read decode logits");
        let want_row = &want_seq[step_idx * cpu_ref.vocab..(step_idx + 1) * cpu_ref.vocab];
        assert_logits_close(
            &format!("decode_step_{step_idx}"),
            want_row,
            &got_row,
            5.0e-3,
        );
    }

    // 2. Multi-row block forward (`rows = 12`, exercising `q6_matmul_mma`, `q8_matmul_mma`,
    //    `bf16_matmul` MMA path, and unfused mixed MLP / QKV projections).
    model.reset();
    let block_tokens: [u32; 12] = [5, 12, 0, 63, 21, 34, 8, 19, 44, 2, 57, 31];
    let want_block = cpu_ref.forward_sequence(&block_tokens);
    model
        .forward_block(&block_tokens, |_, _| Ok(()))
        .expect("12-row mixed-precision block forward succeeds");
    let mut got_block = model
        .block_logits()
        .expect("block_logits buffer")
        .read_f32()
        .expect("read block_logits");
    got_block.truncate(block_tokens.len() * cpu_ref.vocab);
    assert_logits_close("block_12_rows", &want_block, &got_block, 1.5e-2);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tied_embeddings_and_vocabulary_ref_work_across_q6_q8_and_bf16() {
    for (tag, spec, expected_bits) in [
        ("tied-q6", Spec::Q6, Some(QuantBits::Q6)),
        ("tied-q8", Spec::Q8, Some(QuantBits::Q8)),
        ("tied-bf16", Spec::Bf16Explicit, None),
    ] {
        let (dir, cpu_ref) = build_mixed_model_fixture(tag, true, spec);
        let mut model = Model::open_identifying(&dir, 16, DRAFTER_KERNELS, false)
            .expect("tied mixed-precision model opens with drafter kernels");

        let prompt: [u32; 4] = [2, 19, 37, 61];
        let want = cpu_ref.forward_sequence(&prompt);
        model
            .forward_block(&prompt, |_, _| Ok(()))
            .expect("tied block forward succeeds");
        let mut got = model.block_logits().unwrap().read_f32().unwrap();
        got.truncate(prompt.len() * cpu_ref.vocab);
        assert_logits_close(&format!("{tag}_forward_block"), &want, &got, 1.5e-2);

        // Exercise the borrowed `VocabularyRef` (`embed().encode_rows` + `head().encode_matmul`)
        // used by DFlash2 speculative decoding when target vocab is Q6G64 / Q8G64 / BF16.
        let vocab_ref = model.borrow_vocabulary();
        let head = vocab_ref.head();
        assert_eq!(head.bits(), expected_bits);
        assert!(
            head.q4_buffers().is_none(),
            "{tag}: non-Q4 head must never expose raw Q4 nibble buffers"
        );

        let dev = vocab_ref.device();
        let tok_bytes: Vec<u8> = prompt.iter().flat_map(|t| t.to_le_bytes()).collect();
        let tok_buf = dev.buffer_from_bytes(&tok_bytes).unwrap();
        let emb_buf = dev.buffer(prompt.len() * cpu_ref.hidden * 4).unwrap();
        let partial_buf = dev.buffer(4096).unwrap();
        let head_out_buf = dev.buffer(prompt.len() * cpu_ref.vocab * 4).unwrap();

        let enc = dev.encode().unwrap();
        vocab_ref
            .embed()
            .encode_rows(&enc, &tok_buf, &emb_buf, prompt.len())
            .expect("VocabularyRef::embed::encode_rows succeeds");
        head.encode_matmul(&enc, prompt.len(), &emb_buf, &partial_buf, &head_out_buf)
            .expect("VocabularyRef::head::encode_matmul succeeds");
        enc.finish().unwrap();

        let want_emb = cpu_ref.embed.gather(&prompt);
        let want_head: Vec<f32> = cpu_ref
            .lm_head
            .matmul(&want_emb, prompt.len())
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let got_head = head_out_buf.read_f32().unwrap();
        assert_logits_close(&format!("{tag}_vocab_seam"), &want_head, &got_head, 5.0e-3);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
