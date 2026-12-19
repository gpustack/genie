#![forbid(unsafe_code)]

//! Complete end-to-end FP64/FP32 CPU reference forward pass for `qwen4_moe`.
//!
//! Combines every Qwen4 language-model component into a deterministic oracle
//! used to verify prefill-vs-decode equivalence, prefix-cache state
//! snapshot/restore, and upcoming Metal GPU parity:
//! - Token embedding lookup + 4-stream hyper-connection expansion
//! - Layer-1 Per-Layer N-gram Embedding (`PLE`) with EOS-aware hashing and
//!   dilated depthwise `Conv1d`
//! - 4-stream gated residual hyper-connections (`attn` + `mlp` + final
//!   `MixOnly` mixer)
//! - Hybrid GDN (`linear_attention` with `sigmoid`/`silu` output norm gating)
//!   and QSA (`full_attention` with 4-token compressed block indexer + sparse
//!   top-k GQA)
//! - Top-k Sparse MoE + sigmoid-gated shared expert
//! - Output `lm_head` projection

use std::cmp::Ordering;
use std::fmt;

use crate::config::{OutputGateType, Qwen4LayerType, Qwen4TextConfig};
use crate::hc::{
    expand_streams_cpu, grouped_rmsnorm_zero_centered_cpu, hc_inject_cpu, hc_mix_cpu,
    matmul_nt_cpu, sigmoid_f64, silu_f64, HcCpuWeights, HcError,
};
use crate::ple::{
    ple_forward_cpu, InMemoryPleTable, PleCpuWeights, PleError, PleHashSpec, PleRowCache, PleState,
    PleStateSnapshot,
};
use crate::qsa::{
    apply_interleaved_mrope_cpu, qsa_block_sparse_gqa_cpu, qsa_indexer_select_cpu, QsaError,
    QsaIndexerCpuWeights, QsaIndexerSnapshot, QsaIndexerState,
};

/// Errors returned by the CPU reference forward pass.
#[derive(Debug)]
pub enum ReferenceError {
    InvalidShape {
        context: &'static str,
        detail: String,
    },
    Hc(HcError),
    Ple(PleError),
    Qsa(QsaError),
}

impl fmt::Display for ReferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape { context, detail } => {
                write!(f, "Qwen4 CPU reference shape error in {context}: {detail}")
            }
            Self::Hc(err) => write!(f, "Qwen4 CPU reference HC error: {err}"),
            Self::Ple(err) => write!(f, "Qwen4 CPU reference PLE error: {err}"),
            Self::Qsa(err) => write!(f, "Qwen4 CPU reference QSA error: {err}"),
        }
    }
}

impl std::error::Error for ReferenceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidShape { .. } => None,
            Self::Hc(err) => Some(err),
            Self::Ple(err) => Some(err),
            Self::Qsa(err) => Some(err),
        }
    }
}

impl From<HcError> for ReferenceError {
    fn from(err: HcError) -> Self {
        Self::Hc(err)
    }
}

impl From<PleError> for ReferenceError {
    fn from(err: PleError) -> Self {
        Self::Ple(err)
    }
}

impl From<QsaError> for ReferenceError {
    fn from(err: QsaError) -> Self {
        Self::Qsa(err)
    }
}

/// CPU FP32 weights for one Gated DeltaNet (`linear_attention`) layer.
#[derive(Debug, Clone)]
pub struct GdnCpuWeights {
    /// `[conv_dim, hidden_size]` where `conv_dim = 2 * key_dim + value_dim`.
    pub in_proj_qkv: Vec<f32>,
    /// `[value_dim, hidden_size]`
    pub in_proj_z: Vec<f32>,
    /// `[linear_num_value_heads, hidden_size]`
    pub in_proj_a: Vec<f32>,
    /// `[linear_num_value_heads, hidden_size]`
    pub in_proj_b: Vec<f32>,
    /// `[conv_dim, linear_conv_kernel_dim]`
    pub conv1d_weight: Vec<f32>,
    /// `[linear_num_value_heads]`
    pub a_log: Vec<f32>,
    /// `[linear_num_value_heads]`
    pub dt_bias: Vec<f32>,
    /// One-centered RMSNorm weights `[linear_value_head_dim]`.
    pub norm_weight: Vec<f32>,
    /// `[hidden_size, value_dim]`
    pub out_proj: Vec<f32>,
}

/// CPU FP32 weights for one QSA (`full_attention`) layer.
#[derive(Debug, Clone)]
pub struct QsaAttnCpuWeights {
    /// `[2 * num_attention_heads * head_dim, hidden_size]` (per-head `[q | gate]`).
    pub q_proj: Vec<f32>,
    /// `[num_key_value_heads * head_dim, hidden_size]`
    pub k_proj: Vec<f32>,
    /// `[num_key_value_heads * head_dim, hidden_size]`
    pub v_proj: Vec<f32>,
    /// `[hidden_size, num_attention_heads * head_dim]`
    pub o_proj: Vec<f32>,
    /// Zero-centered per-head query RMSNorm `[head_dim]`.
    pub q_norm: Vec<f32>,
    /// Zero-centered per-head key RMSNorm `[head_dim]`.
    pub k_norm: Vec<f32>,
    /// Compressed block indexer weights.
    pub indexer: QsaIndexerCpuWeights,
}

/// Attention branch weights for one decoder layer.
#[derive(Debug, Clone)]
pub enum LayerAttnCpuWeights {
    Gdn(GdnCpuWeights),
    Qsa(QsaAttnCpuWeights),
}

/// SwiGLU projection triple for one routed or shared expert.
#[derive(Debug, Clone)]
pub struct SwigluCpuWeights {
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

/// Sparse MoE + sigmoid-gated shared expert weights for one layer.
#[derive(Debug, Clone)]
pub struct MoeCpuWeights {
    /// Router logits `[num_experts, hidden_size]`.
    pub router_gate: Vec<f32>,
    /// Routed experts (`len == num_experts`).
    pub experts: Vec<SwigluCpuWeights>,
    /// Shared expert SwiGLU weights.
    pub shared_expert: SwigluCpuWeights,
    /// Scalar gate projection `[1, hidden_size]`.
    pub shared_expert_gate: Vec<f32>,
}

/// Optional PLE layer weights + in-memory embedding table for CPU reference.
#[derive(Debug, Clone)]
pub struct LayerPleCpuBundle {
    pub hash_spec: PleHashSpec,
    pub table: InMemoryPleTable,
    pub weights: PleCpuWeights,
}

/// Complete CPU weights for one decoder layer.
#[derive(Debug, Clone)]
pub struct Qwen4LayerCpuWeights {
    pub ple: Option<LayerPleCpuBundle>,
    pub attn_hc: HcCpuWeights,
    pub attn: LayerAttnCpuWeights,
    pub mlp_hc: HcCpuWeights,
    pub mlp: MoeCpuWeights,
}

/// Complete CPU reference model weights.
#[derive(Debug, Clone)]
pub struct Qwen4CpuModel {
    pub config: Qwen4TextConfig,
    /// `[vocab_size, hidden_size]`
    pub embed_tokens: Vec<f32>,
    pub layers: Vec<Qwen4LayerCpuWeights>,
    /// Final `MixOnly` hyper-connection mixer before `lm_head`.
    pub hyper_connection_mixer: HcCpuWeights,
    /// `[vocab_size, hidden_size]`
    pub lm_head: Vec<f32>,
}

/// Per-layer GDN rolling conv1d and recurrent state.
#[derive(Debug, Clone, PartialEq)]
pub struct GdnLayerState {
    pub conv_state: Vec<f32>,
    pub conv_state_len: usize,
    pub conv_dim: usize,
    pub recurrent_state: Vec<f32>,
}

/// Per-layer QSA KV cache and block indexer state.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaLayerState {
    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,
    pub indexer: QsaIndexerState,
}

/// Per-layer attention cache variant.
#[derive(Debug, Clone, PartialEq)]
pub enum LayerAttnState {
    Gdn(GdnLayerState),
    Qsa(QsaLayerState),
}

/// Mutable inference cache for [`Qwen4CpuModel`].
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4CpuCache {
    pub position_offset: usize,
    pub layers: Vec<LayerAttnState>,
    pub ple_states: Vec<Option<PleState>>,
}

/// Owned snapshot of [`Qwen4CpuCache`] for prefix-cache save/restore testing.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4CpuCacheSnapshot {
    pub position_offset: usize,
    pub layers: Vec<LayerAttnState>,
    pub ple_snapshots: Vec<Option<PleStateSnapshot>>,
    pub qsa_indexers: Vec<Option<QsaIndexerSnapshot>>,
}

impl Qwen4CpuCache {
    /// Allocate a zero-initialized cache matching `config`.
    pub fn new(config: &Qwen4TextConfig) -> Result<Self, ReferenceError> {
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut ple_states = Vec::with_capacity(config.num_hidden_layers);
        let eos = config.primary_eos_token_id().unwrap_or(0);

        for (layer_idx, &layer_type) in config.layer_types.iter().enumerate() {
            match layer_type {
                Qwen4LayerType::LinearAttention => {
                    let conv_dim = config.gdn_conv_dim();
                    let conv_state_len = config.linear_conv_kernel_dim.saturating_sub(1);
                    let rec_elems = config.linear_num_value_heads
                        * config.linear_value_head_dim
                        * config.linear_key_head_dim;
                    layers.push(LayerAttnState::Gdn(GdnLayerState {
                        conv_state: vec![0.0f32; conv_state_len * conv_dim],
                        conv_state_len,
                        conv_dim,
                        recurrent_state: vec![0.0f32; rec_elems],
                    }));
                }
                Qwen4LayerType::QwenSparseAttention => {
                    layers.push(LayerAttnState::Qsa(QsaLayerState {
                        k_cache: Vec::new(),
                        v_cache: Vec::new(),
                        indexer: QsaIndexerState::new(
                            config.indexer_head_dim,
                            config.indexer_compress_ratio,
                        )?,
                    }));
                }
            }
            if config.is_ple_layer(layer_idx) {
                ple_states.push(Some(PleState::new(
                    config.ngram_size,
                    config.ple_conv_kernel_size,
                    config.hc_hidden_size(),
                    eos,
                )?));
            } else {
                ple_states.push(None);
            }
        }

        Ok(Self {
            position_offset: 0,
            layers,
            ple_states,
        })
    }

    /// Capture an immutable snapshot of all GDN, QSA, and PLE states.
    pub fn snapshot(&self) -> Qwen4CpuCacheSnapshot {
        let ple_snapshots = self
            .ple_states
            .iter()
            .map(|opt| opt.as_ref().map(PleState::snapshot))
            .collect();
        let qsa_indexers = self
            .layers
            .iter()
            .map(|l| match l {
                LayerAttnState::Qsa(q) => Some(q.indexer.snapshot()),
                LayerAttnState::Gdn(_) => None,
            })
            .collect();
        Qwen4CpuCacheSnapshot {
            position_offset: self.position_offset,
            layers: self.layers.clone(),
            ple_snapshots,
            qsa_indexers,
        }
    }

    /// Restore all GDN, QSA, and PLE states from `snap`.
    pub fn restore(&mut self, snap: &Qwen4CpuCacheSnapshot) -> Result<(), ReferenceError> {
        if snap.layers.len() != self.layers.len()
            || snap.ple_snapshots.len() != self.ple_states.len()
        {
            return Err(ReferenceError::InvalidShape {
                context: "Qwen4CpuCache::restore",
                detail: "snapshot layer count mismatch".to_owned(),
            });
        }
        self.position_offset = snap.position_offset;
        self.layers = snap.layers.clone();
        for (dst, src) in self.ple_states.iter_mut().zip(snap.ple_snapshots.iter()) {
            match (dst, src) {
                (Some(s), Some(snap_s)) => s.restore(snap_s)?,
                (None, None) => {}
                _ => {
                    return Err(ReferenceError::InvalidShape {
                        context: "Qwen4CpuCache::restore",
                        detail: "snapshot PLE layer presence mismatch".to_owned(),
                    });
                }
            }
        }
        for (layer, idx_snap) in self.layers.iter_mut().zip(snap.qsa_indexers.iter()) {
            if let (LayerAttnState::Qsa(q), Some(s)) = (layer, idx_snap) {
                q.indexer.restore(s)?;
            }
        }
        Ok(())
    }
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn gdn_forward_cpu(
    cfg: &Qwen4TextConfig,
    weights: &GdnCpuWeights,
    x: &[f32],
    tokens: usize,
    state: &mut GdnLayerState,
) -> Result<Vec<f32>, ReferenceError> {
    let h = cfg.hidden_size;
    let hk = cfg.linear_num_key_heads;
    let hv = cfg.linear_num_value_heads;
    let dk = cfg.linear_key_head_dim;
    let dv = cfg.linear_value_head_dim;
    let key_dim = hk * dk;
    let val_dim = hv * dv;
    let conv_dim = 2 * key_dim + val_dim;
    let k_size = cfg.linear_conv_kernel_dim;
    let state_len = state.conv_state_len;

    let qkv_raw = matmul_nt_cpu(x, &weights.in_proj_qkv, tokens, conv_dim, h);
    let z = matmul_nt_cpu(x, &weights.in_proj_z, tokens, val_dim, h);
    let a = matmul_nt_cpu(x, &weights.in_proj_a, tokens, hv, h);
    let b = matmul_nt_cpu(x, &weights.in_proj_b, tokens, hv, h);

    // Causal depthwise Conv1d + SiLU over `[old_conv_state, qkv_raw]`.
    let mut conv_out = vec![0.0f32; tokens * conv_dim];
    let k_minus_1 = (k_size - 1) as isize;
    for t in 0..tokens {
        let t_i = t as isize;
        for c in 0..conv_dim {
            let mut acc = 0.0f64;
            for k in 0..k_size {
                let src_pos = t_i - (k_minus_1 - k as isize);
                let xv = if src_pos < 0 {
                    let h_idx = (state_len as isize) + src_pos;
                    if h_idx >= 0 && (h_idx as usize) < state_len {
                        state.conv_state[(h_idx as usize) * conv_dim + c]
                    } else {
                        0.0
                    }
                } else {
                    qkv_raw[(src_pos as usize) * conv_dim + c]
                };
                acc += f64::from(weights.conv1d_weight[c * k_size + k]) * f64::from(xv);
            }
            conv_out[t * conv_dim + c] = silu_f64(acc) as f32;
        }
    }

    // Advance conv_state to trailing `state_len` rows of `[old_conv_state, qkv_raw]`.
    if state_len > 0 {
        let total = state_len + tokens;
        let mut next_state = vec![0.0f32; state_len * conv_dim];
        for s in 0..state_len {
            let src = total - state_len + s;
            let dst = &mut next_state[s * conv_dim..(s + 1) * conv_dim];
            if src < state_len {
                dst.copy_from_slice(&state.conv_state[src * conv_dim..(src + 1) * conv_dim]);
            } else {
                let r = src - state_len;
                dst.copy_from_slice(&qkv_raw[r * conv_dim..(r + 1) * conv_dim]);
            }
        }
        state.conv_state = next_state;
    }

    // Recurrent delta rule per token and value head.
    let v_per_k = hv / hk;
    let q_scale = 1.0f64 / (dk as f64).sqrt();
    let mut y_gated = vec![0.0f32; tokens * val_dim];

    for t in 0..tokens {
        let row = &conv_out[t * conv_dim..(t + 1) * conv_dim];
        let q_all = &row[0..key_dim];
        let k_all = &row[key_dim..2 * key_dim];
        let v_all = &row[2 * key_dim..conv_dim];

        // L2-normalize each key head (epsilon after sum of squares), scaling q by dk^-0.5.
        let mut q_normed = vec![0.0f64; key_dim];
        let mut k_normed = vec![0.0f64; key_dim];
        for kh in 0..hk {
            let off = kh * dk;
            let mut q_sq = 0.0f64;
            let mut k_sq = 0.0f64;
            for d in 0..dk {
                let qv = f64::from(q_all[off + d]);
                let kv = f64::from(k_all[off + d]);
                q_sq += qv * qv;
                k_sq += kv * kv;
            }
            let q_inv = q_scale / (q_sq + 1e-6).sqrt();
            let k_inv = 1.0 / (k_sq + 1e-6).sqrt();
            for d in 0..dk {
                q_normed[off + d] = f64::from(q_all[off + d]) * q_inv;
                k_normed[off + d] = f64::from(k_all[off + d]) * k_inv;
            }
        }

        for vh in 0..hv {
            let kh = vh / v_per_k;
            let q_h = &q_normed[kh * dk..(kh + 1) * dk];
            let k_h = &k_normed[kh * dk..(kh + 1) * dk];
            let v_h = &v_all[vh * dv..(vh + 1) * dv];
            let z_h = &z[t * val_dim + vh * dv..t * val_dim + (vh + 1) * dv];

            let decay = (-f64::from(weights.a_log[vh]).exp()
                * softplus_f64(f64::from(a[t * hv + vh]) + f64::from(weights.dt_bias[vh])))
            .exp();
            let beta = sigmoid_f64(f64::from(b[t * hv + vh]));

            let s_base = vh * dv * dk;
            let mut y_h = vec![0.0f64; dv];
            for iv in 0..dv {
                let s_row = &mut state.recurrent_state[s_base + iv * dk..s_base + (iv + 1) * dk];
                let mut memory = 0.0f64;
                for ik in 0..dk {
                    let decayed = f64::from(s_row[ik]) * decay;
                    s_row[ik] = decayed as f32;
                    memory += decayed * k_h[ik];
                }
                let delta = beta * (f64::from(v_h[iv]) - memory);
                let mut out_val = 0.0f64;
                for ik in 0..dk {
                    let updated = f64::from(s_row[ik]) + delta * k_h[ik];
                    s_row[ik] = updated as f32;
                    out_val += updated * q_h[ik];
                }
                y_h[iv] = out_val;
            }

            // One-centered RMSNorm + OutputGateType (sigmoid for Qwen4, silu fallback).
            let mut sum_sq = 0.0f64;
            for &yv in &y_h {
                sum_sq += yv * yv;
            }
            let inv_rms = 1.0 / (sum_sq / (dv as f64) + f64::from(cfg.rms_norm_eps)).sqrt();
            let dst = &mut y_gated[t * val_dim + vh * dv..t * val_dim + (vh + 1) * dv];
            for iv in 0..dv {
                let normed = y_h[iv] * inv_rms * f64::from(weights.norm_weight[iv]);
                let g_val = match cfg.output_gate_type {
                    OutputGateType::Sigmoid => sigmoid_f64(f64::from(z_h[iv])),
                    OutputGateType::Silu => silu_f64(f64::from(z_h[iv])),
                };
                dst[iv] = (normed * g_val) as f32;
            }
        }
    }

    Ok(matmul_nt_cpu(
        &y_gated,
        &weights.out_proj,
        tokens,
        h,
        val_dim,
    ))
}

fn qsa_attn_forward_cpu(
    cfg: &Qwen4TextConfig,
    weights: &QsaAttnCpuWeights,
    x: &[f32],
    positions: &[[i32; 3]],
    state: &mut QsaLayerState,
) -> Result<Vec<f32>, ReferenceError> {
    let tokens = positions.len();
    let h = cfg.hidden_size;
    let nq = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let rotary_dim =
        cfg.rope_parameters
            .rotary_dim(hd)
            .map_err(|e| ReferenceError::InvalidShape {
                context: "qsa_attn_forward_cpu.rotary_dim",
                detail: e.to_string(),
            })?;

    // 1. Indexer block selection (updates indexer raw + pooled block key cache).
    let selection = qsa_indexer_select_cpu(&weights.indexer, x, positions, &mut state.indexer)?;

    // 2. Project Q+gate (`[T, nq, 2*hd]`), K (`[T, nkv, hd]`), V (`[T, nkv, hd]`).
    let q_and_gate = matmul_nt_cpu(x, &weights.q_proj, tokens, 2 * nq * hd, h);
    let k_raw = matmul_nt_cpu(x, &weights.k_proj, tokens, nkv * hd, h);
    let v_raw = matmul_nt_cpu(x, &weights.v_proj, tokens, nkv * hd, h);

    let mut q_raw = vec![0.0f32; tokens * nq * hd];
    let mut gate = vec![0.0f32; tokens * nq * hd];
    for t in 0..tokens {
        for qh in 0..nq {
            let src = (t * nq + qh) * (2 * hd);
            let dst = (t * nq + qh) * hd;
            q_raw[dst..dst + hd].copy_from_slice(&q_and_gate[src..src + hd]);
            gate[dst..dst + hd].copy_from_slice(&q_and_gate[src + hd..src + 2 * hd]);
        }
    }

    // 3. Zero-centered q_norm & k_norm + interleaved 3D MRoPE.
    let mut q_norm_tiled = Vec::with_capacity(nq * hd);
    for _ in 0..nq {
        q_norm_tiled.extend_from_slice(&weights.q_norm);
    }
    let mut k_norm_tiled = Vec::with_capacity(nkv * hd);
    for _ in 0..nkv {
        k_norm_tiled.extend_from_slice(&weights.k_norm);
    }
    let q_normed =
        grouped_rmsnorm_zero_centered_cpu(&q_raw, &q_norm_tiled, tokens, nq, hd, cfg.rms_norm_eps)?;
    let k_normed = grouped_rmsnorm_zero_centered_cpu(
        &k_raw,
        &k_norm_tiled,
        tokens,
        nkv,
        hd,
        cfg.rms_norm_eps,
    )?;
    let mrope_section = [
        cfg.rope_parameters.mrope_section[0] as u32,
        cfg.rope_parameters.mrope_section[1] as u32,
        cfg.rope_parameters.mrope_section[2] as u32,
    ];
    let q_rot = apply_interleaved_mrope_cpu(
        &q_normed,
        positions,
        tokens,
        nq,
        hd,
        rotary_dim,
        mrope_section,
        cfg.rope_parameters.rope_theta,
    )?;
    let k_rot = apply_interleaved_mrope_cpu(
        &k_normed,
        positions,
        tokens,
        nkv,
        hd,
        rotary_dim,
        mrope_section,
        cfg.rope_parameters.rope_theta,
    )?;

    // 4. Append K/V to cache and run block-sparse GQA (dense when <= budget).
    state.k_cache.extend_from_slice(&k_rot);
    state.v_cache.extend_from_slice(&v_raw);

    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut attn_out = qsa_block_sparse_gqa_cpu(
        &q_rot,
        &state.k_cache,
        &state.v_cache,
        &selection,
        nq,
        nkv,
        hd,
        scale,
    )?;

    // 5. Multiply by sigmoid(gate) before o_proj.
    for (o, &g) in attn_out.iter_mut().zip(gate.iter()) {
        *o = (f64::from(*o) * sigmoid_f64(f64::from(g))) as f32;
    }

    Ok(matmul_nt_cpu(
        &attn_out,
        &weights.o_proj,
        tokens,
        h,
        nq * hd,
    ))
}

fn swiglu_single_row(x: &[f32], w: &SwigluCpuWeights, hidden: usize, inter: usize) -> Vec<f32> {
    let gate = matmul_nt_cpu(x, &w.gate_proj, 1, inter, hidden);
    let up = matmul_nt_cpu(x, &w.up_proj, 1, inter, hidden);
    let mut act = vec![0.0f32; inter];
    for i in 0..inter {
        act[i] = (silu_f64(f64::from(gate[i])) * f64::from(up[i])) as f32;
    }
    matmul_nt_cpu(&act, &w.down_proj, 1, hidden, inter)
}

fn moe_forward_cpu(
    cfg: &Qwen4TextConfig,
    weights: &MoeCpuWeights,
    x: &[f32],
    tokens: usize,
) -> Vec<f32> {
    let h = cfg.hidden_size;
    let num_experts = cfg.num_experts;
    let top_k = cfg.num_experts_per_tok;
    let moe_inter = cfg.moe_intermediate_size;
    let shared_inter = cfg.shared_expert_intermediate_size;

    let router_logits = matmul_nt_cpu(x, &weights.router_gate, tokens, num_experts, h);
    let shared_gates = matmul_nt_cpu(x, &weights.shared_expert_gate, tokens, 1, h);

    let mut out = vec![0.0f32; tokens * h];
    for t in 0..tokens {
        let x_row = &x[t * h..(t + 1) * h];
        let logits = &router_logits[t * num_experts..(t + 1) * num_experts];

        // Softmax over all experts in FP64.
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f64)> = logits
            .iter()
            .enumerate()
            .map(|(idx, &l)| (idx, (f64::from(l) - f64::from(max_l)).exp()))
            .collect();
        let sum_p: f64 = probs.iter().map(|&(_, p)| p).sum();
        for (_, p) in &mut probs {
            *p /= sum_p;
        }

        // Top-k experts (descending prob, tie-break by smaller expert index).
        probs.sort_by(|&(ia, pa), &(ib, pb)| pb.total_cmp(&pa).then_with(|| ia.cmp(&ib)));
        let mut chosen: Vec<(usize, f64)> = probs.into_iter().take(top_k).collect();
        if cfg.norm_topk_prob {
            let top_sum: f64 = chosen.iter().map(|&(_, p)| p).sum();
            if top_sum > 0.0 {
                for (_, p) in &mut chosen {
                    *p /= top_sum;
                }
            }
        }

        let mut acc = vec![0.0f64; h];
        for (expert_idx, prob) in chosen {
            let exp_out = swiglu_single_row(x_row, &weights.experts[expert_idx], h, moe_inter);
            for d in 0..h {
                acc[d] += prob * f64::from(exp_out[d]);
            }
        }

        // Sigmoid-gated shared expert.
        let se_scale = sigmoid_f64(f64::from(shared_gates[t]));
        let se_out = swiglu_single_row(x_row, &weights.shared_expert, h, shared_inter);
        let dst = &mut out[t * h..(t + 1) * h];
        for d in 0..h {
            dst[d] = (acc[d] + se_scale * f64::from(se_out[d])) as f32;
        }
    }
    out
}

impl Qwen4CpuModel {
    /// Execute a full prefill or incremental decode forward pass over
    /// `input_ids`, advancing `cache` in place and returning `[tokens, vocab_size]`
    /// logits.
    ///
    /// Pass `positions = None` for standard 1D text positions starting at
    /// `cache.position_offset`.
    pub fn forward(
        &self,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        cache: &mut Qwen4CpuCache,
    ) -> Result<Vec<f32>, ReferenceError> {
        self.forward_with_vision_embeddings(input_ids, positions, None, cache)
    }

    /// Like [`Self::forward`], replacing token embeddings at `vision_indices`
    /// with `vision_embeddings` (`[vision_indices.len(), hidden_size]`).
    pub fn forward_with_vision_embeddings(
        &self,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision_overrides: Option<(&[usize], &[f32])>,
        cache: &mut Qwen4CpuCache,
    ) -> Result<Vec<f32>, ReferenceError> {
        let tokens = input_ids.len();
        let h = self.config.hidden_size;
        let final_hidden = self.forward_post_hc_with_vision_embeddings(
            input_ids,
            positions,
            vision_overrides,
            cache,
        )?;
        let logits = matmul_nt_cpu(
            &final_hidden,
            &self.lm_head,
            tokens,
            self.config.vocab_size,
            h,
        );
        Ok(logits)
    }

    /// Execute a full prefill or incremental decode forward pass through all
    /// decoder layers and the final `MixOnly` `hyper_connection_mixer`,
    /// advancing `cache` in place and returning `[tokens, hidden_size]` FP32
    /// post-HC hidden states without projecting `lm_head`.
    pub fn forward_post_hc_with_vision_embeddings(
        &self,
        input_ids: &[u32],
        positions: Option<&[[i32; 3]]>,
        vision_overrides: Option<(&[usize], &[f32])>,
        cache: &mut Qwen4CpuCache,
    ) -> Result<Vec<f32>, ReferenceError> {
        let tokens = input_ids.len();
        if tokens == 0 {
            return Err(ReferenceError::InvalidShape {
                context: "Qwen4CpuModel::forward",
                detail: "input_ids must be non-empty".to_owned(),
            });
        }
        let h = self.config.hidden_size;
        let hc_count = self.config.hc_count;

        let default_positions: Vec<[i32; 3]>;
        let pos_slice: &[[i32; 3]] = match positions {
            Some(p) => {
                if p.len() != tokens {
                    return Err(ReferenceError::InvalidShape {
                        context: "Qwen4CpuModel::forward.positions",
                        detail: format!("expected {tokens} positions, got {}", p.len()),
                    });
                }
                p
            }
            None => {
                default_positions = (0..tokens)
                    .map(|t| {
                        let p = (cache.position_offset + t) as i32;
                        [p, p, p]
                    })
                    .collect();
                &default_positions
            }
        };

        // 1. Token embedding lookup + optional vision embedding overrides ->
        //    expand across `hc_count` residual streams.
        let mut emb = Vec::with_capacity(tokens * h);
        for &tok in input_ids {
            let idx = tok as usize;
            if idx >= self.config.vocab_size {
                return Err(ReferenceError::InvalidShape {
                    context: "Qwen4CpuModel::forward.embed_tokens",
                    detail: format!("token {idx} >= vocab_size {}", self.config.vocab_size),
                });
            }
            emb.extend_from_slice(&self.embed_tokens[idx * h..(idx + 1) * h]);
        }
        if let Some((indices, vis_embs)) = vision_overrides {
            if vis_embs.len() != indices.len() * h {
                return Err(ReferenceError::InvalidShape {
                    context: "Qwen4CpuModel::forward.vision_overrides",
                    detail: format!(
                        "expected {} vision embedding elements for {} indices, got {}",
                        indices.len() * h,
                        indices.len(),
                        vis_embs.len()
                    ),
                });
            }
            for (slot, &tok_idx) in indices.iter().enumerate() {
                if tok_idx >= tokens {
                    return Err(ReferenceError::InvalidShape {
                        context: "Qwen4CpuModel::forward.vision_overrides",
                        detail: format!("vision token index {tok_idx} >= tokens {tokens}"),
                    });
                }
                emb[tok_idx * h..(tok_idx + 1) * h]
                    .copy_from_slice(&vis_embs[slot * h..(slot + 1) * h]);
            }
        }
        let mut hyper = expand_streams_cpu(&emb, tokens, hc_count, h)?;

        // 2. Hybrid decoder layers.
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(ple_bundle) = &layer.ple {
                let ple_state = cache.ple_states[layer_idx].as_mut().ok_or_else(|| {
                    ReferenceError::InvalidShape {
                        context: "Qwen4CpuModel::forward.ple",
                        detail: format!("missing PLE state at layer {layer_idx}"),
                    }
                })?;
                let mut row_cache = PleRowCache::new(ple_bundle.table.clone(), 0);
                hyper = ple_forward_cpu(
                    &ple_bundle.hash_spec,
                    &ple_bundle.weights,
                    &mut row_cache,
                    &hyper,
                    input_ids,
                    ple_state,
                )?;
            }

            let attn_mix = hc_mix_cpu(&layer.attn_hc, &hyper, tokens)?;
            let attn_inject =
                attn_mix
                    .inject_weights
                    .ok_or_else(|| ReferenceError::InvalidShape {
                        context: "Qwen4CpuModel::forward.attn_hc",
                        detail: "decoder attn_hc must provide injection weights".to_owned(),
                    })?;

            let attn_branch = match (&layer.attn, &mut cache.layers[layer_idx]) {
                (LayerAttnCpuWeights::Gdn(w), LayerAttnState::Gdn(s)) => {
                    gdn_forward_cpu(&self.config, w, &attn_mix.mixed, tokens, s)?
                }
                (LayerAttnCpuWeights::Qsa(w), LayerAttnState::Qsa(s)) => {
                    qsa_attn_forward_cpu(&self.config, w, &attn_mix.mixed, pos_slice, s)?
                }
                _ => {
                    return Err(ReferenceError::InvalidShape {
                        context: "Qwen4CpuModel::forward.layer_kind",
                        detail: format!("layer {layer_idx} weight/cache kind mismatch"),
                    });
                }
            };
            hyper = hc_inject_cpu(&hyper, &attn_branch, &attn_inject, tokens, hc_count, h)?;

            let mlp_mix = hc_mix_cpu(&layer.mlp_hc, &hyper, tokens)?;
            let mlp_inject =
                mlp_mix
                    .inject_weights
                    .ok_or_else(|| ReferenceError::InvalidShape {
                        context: "Qwen4CpuModel::forward.mlp_hc",
                        detail: "decoder mlp_hc must provide injection weights".to_owned(),
                    })?;
            let mlp_branch = moe_forward_cpu(&self.config, &layer.mlp, &mlp_mix.mixed, tokens);
            hyper = hc_inject_cpu(&hyper, &mlp_branch, &mlp_inject, tokens, hc_count, h)?;
        }

        // 3. Final MixOnly hyper-connection mixer.
        let final_hidden = hc_mix_cpu(&self.hyper_connection_mixer, &hyper, tokens)?.mixed;
        cache.position_offset += tokens;
        Ok(final_hidden)
    }
}

/// Deterministic helper comparing two logit buffers; returns `(max_abs_diff, argmax_match)`.
pub fn compare_logits(a: &[f32], b: &[f32], vocab_size: usize) -> (f32, bool) {
    assert_eq!(a.len(), b.len());
    let max_diff = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let argmax = |row: &[f32]| -> usize {
        row.iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.total_cmp(y).then(Ordering::Equal))
            .map_or(0, |(i, _)| i)
    };
    let all_argmax_match = a
        .chunks_exact(vocab_size)
        .zip(b.chunks_exact(vocab_size))
        .all(|(ra, rb)| argmax(ra) == argmax(rb));
    (max_diff, all_argmax_match)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Qwen4Config;
    use crate::hc::HcCpuLayout;
    use crate::qsa::QsaIndexerConfig;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    }

    fn build_synthetic_4layer_model() -> Qwen4CpuModel {
        let cfg_json = r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 64,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-6,
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 24,
                "shared_expert_intermediate_size": 24,
                "norm_topk_prob": true,
                "hc_count": 4,
                "hc_lowrank": 16,
                "ple_layer_ids": [2],
                "ple_embed_dim": 32,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 11,
                "make_ngram_vocab_size_divisible_by": 4,
                "split_ngram_parts": 2,
                "seed": 42,
                "output_gate_type": "sigmoid",
                "eos_token_id": [15],
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [2, 1, 1],
                    "mrope_interleaved": true
                }
            }
        }"#;

        let cfg = Qwen4Config::from_json_str(cfg_json).unwrap().text;
        let h = cfg.hidden_size;
        let hc_count = cfg.hc_count;
        let hc_hidden = cfg.hc_hidden_size();
        let hc_lowrank = cfg.hc_lowrank;

        let make_hc = |seed: u64, folded: bool| -> HcCpuWeights {
            let layout = if folded {
                HcCpuLayout::Folded {
                    down_and_inject: det_vec((hc_lowrank + hc_count) * hc_hidden, seed + 3, 0.08),
                }
            } else {
                HcCpuLayout::Separate {
                    down: det_vec(hc_lowrank * hc_hidden, seed + 3, 0.08),
                    inject: det_vec(hc_count * hc_hidden, seed + 4, 0.08),
                }
            };
            HcCpuWeights {
                hc_count,
                hidden_size: h,
                hc_lowrank,
                rms_norm_eps: cfg.rms_norm_eps,
                hc_norm: det_vec(hc_hidden, seed + 1, 0.1),
                input_mix_up: det_vec(hc_hidden * hc_lowrank, seed + 2, 0.08),
                layout,
            }
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer_idx in 0..cfg.num_hidden_layers {
            let base = 1000 + (layer_idx as u64) * 100;
            let ple = if cfg.is_ple_layer(layer_idx) {
                let hash_spec = PleHashSpec::from_config(&cfg, layer_idx).unwrap();
                let table = InMemoryPleTable::new(
                    hash_spec.padded_vocab_size,
                    hash_spec.ple_head_dim,
                    det_vec(
                        hash_spec.padded_vocab_size * hash_spec.ple_head_dim,
                        base + 1,
                        0.25,
                    ),
                )
                .unwrap();
                let weights = PleCpuWeights {
                    hc_count,
                    hidden_size: h,
                    ple_embed_dim: cfg.ple_embed_dim,
                    ple_conv_kernel_size: cfg.ple_conv_kernel_size,
                    ngram_size: cfg.ngram_size,
                    rms_norm_eps: cfg.rms_norm_eps,
                    key_proj: det_vec(hc_hidden * cfg.ple_embed_dim, base + 2, 0.08),
                    value_proj: det_vec(h * cfg.ple_embed_dim, base + 3, 0.08),
                    norm_key: det_vec(hc_hidden, base + 4, 0.1),
                    norm_query: det_vec(hc_hidden, base + 5, 0.1),
                    norm_conv: det_vec(hc_hidden, base + 6, 0.1),
                    conv1d_weight: det_vec(hc_hidden * cfg.ple_conv_kernel_size, base + 7, 0.15),
                };
                Some(LayerPleCpuBundle {
                    hash_spec,
                    table,
                    weights,
                })
            } else {
                None
            };

            let attn = match cfg.layer_types[layer_idx] {
                Qwen4LayerType::LinearAttention => {
                    let conv_dim = cfg.gdn_conv_dim();
                    let val_dim = cfg.gdn_value_dim();
                    let hv = cfg.linear_num_value_heads;
                    LayerAttnCpuWeights::Gdn(GdnCpuWeights {
                        in_proj_qkv: det_vec(conv_dim * h, base + 10, 0.08),
                        in_proj_z: det_vec(val_dim * h, base + 11, 0.08),
                        in_proj_a: det_vec(hv * h, base + 12, 0.08),
                        in_proj_b: det_vec(hv * h, base + 13, 0.08),
                        conv1d_weight: det_vec(
                            conv_dim * cfg.linear_conv_kernel_dim,
                            base + 14,
                            0.15,
                        ),
                        a_log: det_vec(hv, base + 15, 0.3),
                        dt_bias: det_vec(hv, base + 16, 0.2),
                        norm_weight: det_vec(cfg.linear_value_head_dim, base + 17, 0.15)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect(),
                        out_proj: det_vec(h * val_dim, base + 18, 0.08),
                    })
                }
                Qwen4LayerType::QwenSparseAttention => {
                    let idx_cfg = QsaIndexerConfig::from_text_config(&cfg).unwrap();
                    let idx_out = (idx_cfg.num_heads + idx_cfg.kv_heads) * idx_cfg.head_dim;
                    LayerAttnCpuWeights::Qsa(QsaAttnCpuWeights {
                        q_proj: det_vec(
                            2 * cfg.num_attention_heads * cfg.head_dim * h,
                            base + 20,
                            0.08,
                        ),
                        k_proj: det_vec(
                            cfg.num_key_value_heads * cfg.head_dim * h,
                            base + 21,
                            0.08,
                        ),
                        v_proj: det_vec(
                            cfg.num_key_value_heads * cfg.head_dim * h,
                            base + 22,
                            0.08,
                        ),
                        o_proj: det_vec(
                            h * cfg.num_attention_heads * cfg.head_dim,
                            base + 23,
                            0.08,
                        ),
                        q_norm: det_vec(cfg.head_dim, base + 24, 0.1),
                        k_norm: det_vec(cfg.head_dim, base + 25, 0.1),
                        indexer: QsaIndexerCpuWeights {
                            config: idx_cfg.clone(),
                            hidden_size: h,
                            index_qk_proj: det_vec(idx_out * h, base + 26, 0.08),
                            q_layernorm: det_vec(idx_cfg.head_dim, base + 27, 0.1),
                            k_layernorm: det_vec(idx_cfg.head_dim, base + 28, 0.1),
                        },
                    })
                }
            };

            let experts = (0..cfg.num_experts)
                .map(|e| {
                    let es = base + 40 + (e as u64) * 5;
                    SwigluCpuWeights {
                        gate_proj: det_vec(cfg.moe_intermediate_size * h, es + 1, 0.08),
                        up_proj: det_vec(cfg.moe_intermediate_size * h, es + 2, 0.08),
                        down_proj: det_vec(h * cfg.moe_intermediate_size, es + 3, 0.08),
                    }
                })
                .collect();

            let mlp = MoeCpuWeights {
                router_gate: det_vec(cfg.num_experts * h, base + 30, 0.1),
                experts,
                shared_expert: SwigluCpuWeights {
                    gate_proj: det_vec(cfg.shared_expert_intermediate_size * h, base + 31, 0.08),
                    up_proj: det_vec(cfg.shared_expert_intermediate_size * h, base + 32, 0.08),
                    down_proj: det_vec(h * cfg.shared_expert_intermediate_size, base + 33, 0.08),
                },
                shared_expert_gate: det_vec(h, base + 34, 0.1),
            };

            // Mix Separate and Folded HC layouts across layers to cover both!
            layers.push(Qwen4LayerCpuWeights {
                ple,
                attn_hc: make_hc(base + 80, layer_idx % 2 == 1),
                attn,
                mlp_hc: make_hc(base + 90, layer_idx % 2 == 0),
                mlp,
            });
        }

        let hyper_connection_mixer = HcCpuWeights {
            hc_count,
            hidden_size: h,
            hc_lowrank,
            rms_norm_eps: cfg.rms_norm_eps,
            hc_norm: det_vec(hc_hidden, 9001, 0.1),
            input_mix_up: det_vec(hc_hidden * hc_lowrank, 9002, 0.08),
            layout: HcCpuLayout::MixOnly {
                down: det_vec(hc_lowrank * hc_hidden, 9003, 0.08),
            },
        };

        let vocab = cfg.vocab_size;
        Qwen4CpuModel {
            config: cfg,
            embed_tokens: det_vec(vocab * h, 9010, 0.3),
            layers,
            hyper_connection_mixer,
            lm_head: det_vec(vocab * h, 9020, 0.15),
        }
    }

    #[test]
    fn full_prefill_matches_step_by_step_cached_decode_within_1e4() {
        let model = build_synthetic_4layer_model();
        // 13 tokens: exceeds QSA budget (8 -> 3 complete blocks > block_topk=2) AND
        // PLE dilated conv1d state_len ((4-1)*3 = 9), with an EOS token (15) mid-sequence!
        let tokens = [3u32, 7, 12, 1, 15, 9, 4, 18, 22, 5, 11, 8, 2];

        let mut cache_prefill = Qwen4CpuCache::new(&model.config).unwrap();
        let logits_prefill = model.forward(&tokens, None, &mut cache_prefill).unwrap();

        let mut cache_decode = Qwen4CpuCache::new(&model.config).unwrap();
        let mut logits_decode = Vec::with_capacity(logits_prefill.len());
        for &tok in &tokens {
            let step_logits = model.forward(&[tok], None, &mut cache_decode).unwrap();
            logits_decode.extend_from_slice(&step_logits);
        }

        let (max_diff, argmax_match) =
            compare_logits(&logits_prefill, &logits_decode, model.config.vocab_size);
        assert!(
            max_diff < 1e-4,
            "prefill vs step-by-step decode max_abs_diff = {max_diff} >= 1e-4"
        );
        assert!(argmax_match, "prefill vs decode argmax mismatch");
        assert_eq!(cache_prefill.position_offset, cache_decode.position_offset);
    }

    #[test]
    fn prefix_cache_snapshot_restore_reproduces_exact_continuation() {
        let model = build_synthetic_4layer_model();
        let prefix = [3u32, 7, 12, 1, 15, 9];
        let suffix = [4u32, 18, 22, 5];

        let mut cache = Qwen4CpuCache::new(&model.config).unwrap();
        let _ = model.forward(&prefix, None, &mut cache).unwrap();
        let snap = cache.snapshot();

        let mut branch_a = Vec::new();
        for &tok in &suffix {
            branch_a.extend(model.forward(&[tok], None, &mut cache).unwrap());
        }

        cache.restore(&snap).unwrap();
        let mut branch_b = Vec::new();
        for &tok in &suffix {
            branch_b.extend(model.forward(&[tok], None, &mut cache).unwrap());
        }

        let (diff, argmax_ok) = compare_logits(&branch_a, &branch_b, model.config.vocab_size);
        assert_eq!(diff, 0.0, "snapshot/restore continuation must be bit-exact");
        assert!(argmax_ok);
    }
}
