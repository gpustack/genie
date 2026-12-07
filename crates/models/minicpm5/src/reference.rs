#![forbid(unsafe_code)]

//! Exact FP64/FP32 CPU reference implementation of `minicpm5_moe`
//! (`MiniCPM5MoEForCausalLM`) for deterministic numerical verification.

use crate::config::{MiniCpm5Config, MiniCpm5MlpKind};
use crate::weights::{MiniCpm5MlpWeights, MiniCpm5Weights, MiniCpm5WeightsError};

const ROUTE_NORM_EPS: f64 = 1e-20;

struct RefAttention {
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
}

struct RefDenseMlp {
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
    intermediate_size: usize,
}

struct RefMoeMlp {
    router_weight: Vec<f32>,
    e_score_correction_bias: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
    shared_experts: Option<RefDenseMlp>,
}

enum RefMlp {
    Dense(RefDenseMlp),
    Moe(RefMoeMlp),
}

struct RefLayer {
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    self_attn: RefAttention,
    mlp: RefMlp,
}

/// Stateful per-layer KV cache for [`MiniCpm5Reference`].
#[derive(Debug, Clone)]
pub struct MiniCpm5ReferenceSession {
    /// `[layer][pos * kv_heads * head_dim + h * head_dim + d]`
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    seq_len: usize,
}

impl MiniCpm5ReferenceSession {
    pub fn new(num_layers: usize) -> Self {
        Self {
            k_cache: vec![Vec::new(); num_layers],
            v_cache: vec![Vec::new(); num_layers],
            seq_len: 0,
        }
    }

    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn reset(&mut self) {
        for k in &mut self.k_cache {
            k.clear();
        }
        for v in &mut self.v_cache {
            v.clear();
        }
        self.seq_len = 0;
    }
}

/// CPU FP64/FP32 reference model built from dequantized [`MiniCpm5Weights`].
pub struct MiniCpm5Reference {
    pub config: MiniCpm5Config,
    embed_tokens: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    layers: Vec<RefLayer>,
}

impl MiniCpm5Reference {
    /// Materialize the exact FP32 reference weights from `weights`.
    pub fn from_weights(weights: &MiniCpm5Weights) -> Result<Self, MiniCpm5WeightsError> {
        let embed_tokens = weights.dequantize_linear_f32(&weights.embed_tokens)?;
        let final_norm = weights.read_f32(&weights.final_norm)?;
        let lm_head = weights.dequantize_linear_f32(&weights.lm_head)?;

        let mut layers = Vec::with_capacity(weights.layers.len());
        for (layer_idx, layer) in weights.layers.iter().enumerate() {
            let input_layernorm = weights.read_f32(&layer.input_layernorm)?;
            let post_attention_layernorm = weights.read_f32(&layer.post_attention_layernorm)?;
            let self_attn = RefAttention {
                q_proj: weights.dequantize_linear_f32(&layer.self_attn.q_proj)?,
                k_proj: weights.dequantize_linear_f32(&layer.self_attn.k_proj)?,
                v_proj: weights.dequantize_linear_f32(&layer.self_attn.v_proj)?,
                o_proj: weights.dequantize_linear_f32(&layer.self_attn.o_proj)?,
            };
            let mlp = match (&layer.mlp, weights.config.layer_mlp_kind(layer_idx)) {
                (MiniCpm5MlpWeights::Dense(d), MiniCpm5MlpKind::Dense) => {
                    RefMlp::Dense(RefDenseMlp {
                        gate_proj: weights.dequantize_linear_f32(&d.gate_proj)?,
                        up_proj: weights.dequantize_linear_f32(&d.up_proj)?,
                        down_proj: weights.dequantize_linear_f32(&d.down_proj)?,
                        intermediate_size: weights.config.intermediate_size,
                    })
                }
                (MiniCpm5MlpWeights::Moe(m), MiniCpm5MlpKind::Moe) => {
                    let shared_experts = match &m.shared_experts {
                        Some(s) => Some(RefDenseMlp {
                            gate_proj: weights.dequantize_linear_f32(&s.gate_proj)?,
                            up_proj: weights.dequantize_linear_f32(&s.up_proj)?,
                            down_proj: weights.dequantize_linear_f32(&s.down_proj)?,
                            intermediate_size: weights.config.shared_intermediate_size(),
                        }),
                        None => None,
                    };
                    RefMlp::Moe(RefMoeMlp {
                        router_weight: weights.dequantize_linear_f32(&m.router_weight)?,
                        e_score_correction_bias: weights.read_f32(&m.e_score_correction_bias)?,
                        gate_proj: weights.dequantize_expert_3d_f32(&m.gate_proj)?,
                        up_proj: weights.dequantize_expert_3d_f32(&m.up_proj)?,
                        down_proj: weights.dequantize_expert_3d_f32(&m.down_proj)?,
                        shared_experts,
                    })
                }
                _ => unreachable!("layer MLP kind mismatch"),
            };
            layers.push(RefLayer {
                input_layernorm,
                post_attention_layernorm,
                self_attn,
                mlp,
            });
        }

        Ok(Self {
            config: weights.config.clone(),
            embed_tokens,
            final_norm,
            lm_head,
            layers,
        })
    }

    /// Create an empty reference session.
    pub fn new_session(&self) -> MiniCpm5ReferenceSession {
        MiniCpm5ReferenceSession::new(self.config.num_hidden_layers)
    }

    /// Run one forward step (prefill or decode) over `tokens` and return
    /// `[tokens.len(), vocab_size]` logits in FP32.
    pub fn forward(&self, session: &mut MiniCpm5ReferenceSession, tokens: &[u32]) -> Vec<f32> {
        let t_len = tokens.len();
        let h = self.config.hidden_size;
        let num_q = self.config.num_attention_heads;
        let num_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let repeat = num_q / num_kv;
        let offset = session.seq_len;

        // 1. Embedding lookup.
        let mut hidden = vec![0.0f32; t_len * h];
        for (ti, &tok) in tokens.iter().enumerate() {
            let row = tok as usize;
            hidden[ti * h..(ti + 1) * h]
                .copy_from_slice(&self.embed_tokens[row * h..(row + 1) * h]);
        }

        // 2. Transformer layers.
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let norm_x = rmsnorm(
                &hidden,
                &layer.input_layernorm,
                t_len,
                h,
                self.config.rms_norm_eps,
            );

            // Q / K / V projections.
            let q_out = self.config.q_proj_out_features();
            let kv_out = self.config.kv_proj_out_features();
            let q_raw = matmul_f64(&norm_x, &layer.self_attn.q_proj, t_len, q_out, h);
            let mut k = matmul_f64(&norm_x, &layer.self_attn.k_proj, t_len, kv_out, h);
            let v = matmul_f64(&norm_x, &layer.self_attn.v_proj, t_len, kv_out, h);

            let (mut q, gate) = if self.config.use_gated_attention {
                let mut q_buf = vec![0.0f32; t_len * num_q * hd];
                let mut g_buf = vec![0.0f32; t_len * num_q * hd];
                for ti in 0..t_len {
                    for head in 0..num_q {
                        let src = (ti * num_q + head) * (2 * hd);
                        let dst = (ti * num_q + head) * hd;
                        q_buf[dst..dst + hd].copy_from_slice(&q_raw[src..src + hd]);
                        g_buf[dst..dst + hd].copy_from_slice(&q_raw[src + hd..src + 2 * hd]);
                    }
                }
                (q_buf, Some(g_buf))
            } else {
                (q_raw, None)
            };

            // Full-head non-traditional RoPE (`traditional = false`).
            apply_rope_inplace(&mut q, t_len, num_q, hd, offset, self.config.rope_theta);
            apply_rope_inplace(&mut k, t_len, num_kv, hd, offset, self.config.rope_theta);

            // Append K and V to session cache.
            session.k_cache[layer_idx].extend_from_slice(&k);
            session.v_cache[layer_idx].extend_from_slice(&v);

            // Causal GQA scaled dot-product attention.
            let scale = 1.0 / (hd as f64).sqrt();
            let mut attn_out = vec![0.0f32; t_len * num_q * hd];
            let k_all = &session.k_cache[layer_idx];
            let v_all = &session.v_cache[layer_idx];
            for ti in 0..t_len {
                let visible = offset + ti + 1;
                for qh in 0..num_q {
                    let kvh = qh / repeat;
                    let q_slice = &q[(ti * num_q + qh) * hd..(ti * num_q + qh + 1) * hd];
                    let mut scores = Vec::with_capacity(visible);
                    let mut max_score = f64::NEG_INFINITY;
                    for pos in 0..visible {
                        let k_slice =
                            &k_all[(pos * num_kv + kvh) * hd..(pos * num_kv + kvh + 1) * hd];
                        let dot: f64 = q_slice
                            .iter()
                            .zip(k_slice.iter())
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        let s = dot * scale;
                        if s > max_score {
                            max_score = s;
                        }
                        scores.push(s);
                    }
                    let mut denom = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - max_score).exp();
                        denom += *s;
                    }
                    let dst = &mut attn_out[(ti * num_q + qh) * hd..(ti * num_q + qh + 1) * hd];
                    let mut acc = vec![0.0f64; hd];
                    for (pos, &w) in scores.iter().enumerate() {
                        let prob = w / denom;
                        let v_slice =
                            &v_all[(pos * num_kv + kvh) * hd..(pos * num_kv + kvh + 1) * hd];
                        for d in 0..hd {
                            acc[d] += prob * f64::from(v_slice[d]);
                        }
                    }
                    for d in 0..hd {
                        dst[d] = acc[d] as f32;
                    }
                }
            }

            // Output gating: `attn_out * sigmoid(gate)` before `o_proj`.
            if let Some(ref g) = gate {
                for (a, &gv) in attn_out.iter_mut().zip(g.iter()) {
                    let sig = 1.0 / (1.0 + (-f64::from(gv)).exp());
                    *a = (f64::from(*a) * sig) as f32;
                }
            }

            let o_out = matmul_f64(&attn_out, &layer.self_attn.o_proj, t_len, h, num_q * hd);
            for (dst, &delta) in hidden.iter_mut().zip(o_out.iter()) {
                *dst += delta;
            }

            // Post-attention RMSNorm + MLP / MoE.
            let mlp_in = rmsnorm(
                &hidden,
                &layer.post_attention_layernorm,
                t_len,
                h,
                self.config.rms_norm_eps,
            );
            let mlp_out = match &layer.mlp {
                RefMlp::Dense(d) => dense_swiglu_f64(&mlp_in, d, t_len, h),
                RefMlp::Moe(m) => self.moe_forward_f64(&mlp_in, m, t_len),
            };
            for (dst, &delta) in hidden.iter_mut().zip(mlp_out.iter()) {
                *dst += delta;
            }
        }

        session.seq_len += t_len;

        // 3. Final RMSNorm + lm_head.
        let normed = rmsnorm(
            &hidden,
            &self.final_norm,
            t_len,
            h,
            self.config.rms_norm_eps,
        );
        matmul_f64(&normed, &self.lm_head, t_len, self.config.vocab_size, h)
    }

    fn moe_forward_f64(&self, x: &[f32], moe: &RefMoeMlp, t_len: usize) -> Vec<f32> {
        let h = self.config.hidden_size;
        let inter = self.config.moe_intermediate_size;
        let e_count = self.config.n_routed_experts;
        let top_k = self.config.num_experts_per_tok;
        let n_group = self.config.n_group;
        let topk_group = self.config.topk_group;
        let route_scale = f64::from(self.config.routed_scaling_factor);

        let logits = matmul_f64(x, &moe.router_weight, t_len, e_count, h);
        let mut out = vec![0.0f32; t_len * h];

        let w1_stride = inter * h;
        let w2_stride = h * inter;

        for ti in 0..t_len {
            let row_logits = &logits[ti * e_count..(ti + 1) * e_count];
            let scores: Vec<f64> = row_logits
                .iter()
                .map(|&z| 1.0 / (1.0 + (-f64::from(z)).exp()))
                .collect();
            let mut ranking: Vec<f64> = scores
                .iter()
                .zip(moe.e_score_correction_bias.iter())
                .map(|(&s, &b)| s + f64::from(b))
                .collect();

            if topk_group < n_group {
                let per_group = e_count / n_group;
                let mut group_scores: Vec<(f64, usize)> = Vec::with_capacity(n_group);
                for g in 0..n_group {
                    let mut vals: Vec<f64> = ranking[g * per_group..(g + 1) * per_group].to_vec();
                    vals.sort_by(|a, b| b.total_cmp(a));
                    let sum2: f64 = vals.iter().take(2).copied().sum();
                    group_scores.push((sum2, g));
                }
                group_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let mut kept = vec![false; n_group];
                for &(_, g) in group_scores.iter().take(topk_group) {
                    kept[g] = true;
                }
                for (g, &is_kept) in kept.iter().enumerate() {
                    if !is_kept {
                        for slot in &mut ranking[g * per_group..(g + 1) * per_group] {
                            *slot = f64::NEG_INFINITY;
                        }
                    }
                }
            }

            let mut order: Vec<(f64, usize)> = ranking
                .iter()
                .enumerate()
                .map(|(eid, &r)| (r, eid))
                .collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let winners = &order[..top_k];
            let scale = if self.config.norm_topk_prob {
                let sum: f64 = winners.iter().map(|&(_, eid)| scores[eid]).sum();
                route_scale / (sum + ROUTE_NORM_EPS)
            } else {
                route_scale
            };

            let x_row = &x[ti * h..(ti + 1) * h];
            let mut acc = vec![0.0f64; h];
            for &(_, eid) in winners {
                let rw = scores[eid] * scale;
                let gate_w = &moe.gate_proj[eid * w1_stride..(eid + 1) * w1_stride];
                let up_w = &moe.up_proj[eid * w1_stride..(eid + 1) * w1_stride];
                let down_w = &moe.down_proj[eid * w2_stride..(eid + 1) * w2_stride];

                let mut act = vec![0.0f64; inter];
                for j in 0..inter {
                    let g_dot: f64 = gate_w[j * h..(j + 1) * h]
                        .iter()
                        .zip(x_row.iter())
                        .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                        .sum();
                    let u_dot: f64 = up_w[j * h..(j + 1) * h]
                        .iter()
                        .zip(x_row.iter())
                        .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                        .sum();
                    let silu = g_dot / (1.0 + (-g_dot).exp());
                    act[j] = silu * u_dot;
                }
                for d in 0..h {
                    let y: f64 = down_w[d * inter..(d + 1) * inter]
                        .iter()
                        .zip(act.iter())
                        .map(|(&w, &av)| f64::from(w) * av)
                        .sum();
                    acc[d] += rw * y;
                }
            }
            for d in 0..h {
                out[ti * h + d] = acc[d] as f32;
            }
        }

        if let Some(ref shared) = moe.shared_experts {
            let shared_out = dense_swiglu_f64(x, shared, t_len, h);
            for (dst, &s) in out.iter_mut().zip(shared_out.iter()) {
                *dst += s;
            }
        }
        out
    }
}

fn rmsnorm(x: &[f32], weight: &[f32], rows: usize, width: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    let eps64 = f64::from(eps);
    for r in 0..rows {
        let src = &x[r * width..(r + 1) * width];
        let dst = &mut out[r * width..(r + 1) * width];
        let mean_sq: f64 = src
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (width as f64);
        let inv_rms = 1.0 / (mean_sq + eps64).sqrt();
        for c in 0..width {
            dst[c] = (f64::from(src[c]) * inv_rms * f64::from(weight[c])) as f32;
        }
    }
    out
}

fn matmul_f64(x: &[f32], w: &[f32], rows: usize, out_f: usize, in_f: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_f];
    for r in 0..rows {
        let xr = &x[r * in_f..(r + 1) * in_f];
        for o in 0..out_f {
            let wr = &w[o * in_f..(o + 1) * in_f];
            let acc: f64 = xr
                .iter()
                .zip(wr.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            out[r * out_f + o] = acc as f32;
        }
    }
    out
}

fn dense_swiglu_f64(x: &[f32], mlp: &RefDenseMlp, rows: usize, hidden: usize) -> Vec<f32> {
    let inter = mlp.intermediate_size;
    let gate = matmul_f64(x, &mlp.gate_proj, rows, inter, hidden);
    let up = matmul_f64(x, &mlp.up_proj, rows, inter, hidden);
    let mut act = vec![0.0f32; rows * inter];
    for i in 0..rows * inter {
        let g = f64::from(gate[i]);
        let silu = g / (1.0 + (-g).exp());
        act[i] = (silu * f64::from(up[i])) as f32;
    }
    matmul_f64(&act, &mlp.down_proj, rows, hidden, inter)
}

fn apply_rope_inplace(
    buf: &mut [f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    offset: usize,
    theta_base: f32,
) {
    let half = head_dim / 2;
    let base = f64::from(theta_base);
    for t in 0..tokens {
        let pos = (offset + t) as f64;
        for h in 0..heads {
            let row = &mut buf[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
            for i in 0..half {
                let freq = pos * base.powf(-2.0 * (i as f64) / (head_dim as f64));
                let (s, c) = freq.sin_cos();
                let x0 = f64::from(row[i]);
                let x1 = f64::from(row[i + half]);
                row[i] = (x0 * c - x1 * s) as f32;
                row[i + half] = (x0 * s + x1 * c) as f32;
            }
        }
    }
}
