#![forbid(unsafe_code)]

//! Deterministic FP64-accumulated CPU reference oracle for `clover_moe`
//! (`CloverMoeModelLM`), mirroring upstream `modeling_clover_moe.py` and
//! `sampling_clover_moe.py` verbatim.
//!
//! Supports causal autoregressive / prefill / verify execution
//! ([`CloverCpuModel::forward_causal`]), read-only `BD-GDN` block preview with
//! block-level MoE coreset masking ([`CloverCpuModel::forward_preview`] and
//! [`CloverCpuModel::forward_preview_with_trace`]), and test-only
//! `LowConfidence` block denoising ([`CloverCpuModel::generate_low_confidence`]).

use std::fmt;

use crate::config::{CloverConfigError, CloverLayerType, CloverMoeConfig, QUANT_GROUP_64};
use crate::penalty::CloverPenaltyState;
use crate::weights::{
    bf16_to_f32, cast_metadata_to_bf16, dequantize_affine_row_f32,
    expand_g128_metadata_to_g64_bf16, f16_to_f32, CloverLayerAttnSpec, CloverMoeExpertLayout,
    CloverWeights, CloverWeightsError, Dtype, GateUpSplitMode, LinearFormat, LinearTensorSpec,
    LoadedLinearBytes, NormWeightCentering, StackedLinearSpec, TensorMeta,
};

/// Errors produced by the CPU reference oracle.
#[derive(Debug)]
pub enum CloverReferenceError {
    Config(CloverConfigError),
    Weights(CloverWeightsError),
    InvalidInput(String),
}

impl fmt::Display for CloverReferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(err) => write!(f, "{err}"),
            Self::Weights(err) => write!(f, "{err}"),
            Self::InvalidInput(msg) => write!(f, "clover cpu reference invalid input: {msg}"),
        }
    }
}

impl std::error::Error for CloverReferenceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(err) => Some(err),
            Self::Weights(err) => Some(err),
            Self::InvalidInput(_) => None,
        }
    }
}

impl From<CloverConfigError> for CloverReferenceError {
    fn from(err: CloverConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<CloverWeightsError> for CloverReferenceError {
    fn from(err: CloverWeightsError) -> Self {
        Self::Weights(err)
    }
}

#[derive(Debug, Clone)]
struct CpuLinear {
    out_features: usize,
    in_features: usize,
    /// Row-major `[out_features, in_features]`.
    weight: Vec<f32>,
}

impl CpuLinear {
    fn from_spec(
        weights: &CloverWeights,
        spec: &LinearTensorSpec,
    ) -> Result<Self, CloverReferenceError> {
        let loaded = weights.load_linear_g64_bytes(spec)?;
        let out_f = spec.out_features;
        let in_f = spec.in_features;
        let weight = decode_loaded_linear_f32(&loaded, out_f, in_f)?;
        Ok(Self {
            out_features: out_f,
            in_features: in_f,
            weight,
        })
    }

    /// Compute `x @ W^T` for `x: [rows, in_features]` -> `[rows, out_features]`.
    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), rows * self.in_features);
        let mut out = vec![0.0f32; rows * self.out_features];
        for r in 0..rows {
            let x_row = &x[r * self.in_features..(r + 1) * self.in_features];
            let o_row = &mut out[r * self.out_features..(r + 1) * self.out_features];
            for (o, dst) in o_row.iter_mut().enumerate() {
                let w_row = &self.weight[o * self.in_features..(o + 1) * self.in_features];
                let mut acc = 0.0f64;
                for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
                    acc += f64::from(xv) * f64::from(wv);
                }
                *dst = acc as f32;
            }
        }
        out
    }

    /// Compute single-row `x @ W^T` for `x: [in_features]` -> `[out_features]`.
    fn forward_row(&self, x_row: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x_row.len(), self.in_features);
        let mut out = vec![0.0f32; self.out_features];
        for (o, dst) in out.iter_mut().enumerate() {
            let w_row = &self.weight[o * self.in_features..(o + 1) * self.in_features];
            let mut acc = 0.0f64;
            for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
                acc += f64::from(xv) * f64::from(wv);
            }
            *dst = acc as f32;
        }
        out
    }
}

#[derive(Debug, Clone)]
struct CpuLinearAttn {
    in_proj_qkv: CpuLinear,
    in_proj_z: CpuLinear,
    in_proj_a: CpuLinear,
    in_proj_b: CpuLinear,
    out_proj: CpuLinear,
    /// `[conv_dim, kernel_dim]`
    conv1d_weight: Vec<f32>,
    /// `[conv_dim, kernel_dim - 1]`
    conv_right_weight: Vec<f32>,
    /// `[value_heads]`
    a_log: Vec<f32>,
    /// `[value_heads]`
    dt_bias: Vec<f32>,
    /// `[value_heads]`
    bd_softmax_logit_scale: Vec<f32>,
    /// `[value_heads]`
    bd_softmax_history_bias: Vec<f32>,
    /// `[value_heads]`
    bd_softmax_history_c: Vec<f32>,
    /// One-centered `[value_head_dim]`
    norm_weight_1c: Vec<f32>,
}

#[derive(Debug, Clone)]
struct CpuFullAttn {
    q_proj: CpuLinear,
    k_proj: CpuLinear,
    v_proj: CpuLinear,
    o_proj: CpuLinear,
    /// One-centered `[head_dim]`
    q_norm_1c: Vec<f32>,
    /// One-centered `[head_dim]`
    k_norm_1c: Vec<f32>,
}

#[derive(Debug, Clone)]
enum CpuLayerAttn {
    Linear(Box<CpuLinearAttn>),
    Full(Box<CpuFullAttn>),
}

#[derive(Debug, Clone)]
struct CpuExpert {
    gate: CpuLinear,
    up: CpuLinear,
    down: CpuLinear,
}

#[derive(Debug, Clone)]
struct CpuMoeBlock {
    gate: CpuLinear,
    experts: Vec<CpuExpert>,
    shared_expert: Option<(CpuExpert, CpuLinear)>,
}

#[derive(Debug, Clone)]
struct CpuDecoderLayer {
    input_layernorm_1c: Vec<f32>,
    post_attention_layernorm_1c: Vec<f32>,
    attn: CpuLayerAttn,
    moe: CpuMoeBlock,
}

/// Per-layer CPU recurrent/KV state inside [`CloverCpuCache`].
#[derive(Debug, Clone)]
pub enum CloverCpuLayerState {
    Linear {
        /// `[kernel_dim - 1, conv_dim]` row-major history.
        conv_state: Vec<f32>,
        /// `[value_heads, value_dim, key_dim]` FP32 recurrent state.
        ssm_state: Vec<f32>,
    },
    Full {
        /// `[committed_len, kv_heads * head_dim]` rotated keys.
        keys: Vec<f32>,
        /// `[committed_len, kv_heads * head_dim]` values.
        values: Vec<f32>,
    },
}

/// Mutable clean-state cache for [`CloverCpuModel`].
#[derive(Debug, Clone)]
pub struct CloverCpuCache {
    committed_len: usize,
    layers: Vec<CloverCpuLayerState>,
}

impl CloverCpuCache {
    /// Create an empty clean-state cache matching `config`.
    pub fn new(config: &CloverMoeConfig) -> Self {
        let conv_dim = config.gdn_conv_dim();
        let right_w = config.gdn_right_conv_width();
        let ssm_elems = config.linear_num_value_heads
            * config.linear_value_head_dim
            * config.linear_key_head_dim;
        let layers = config
            .layer_types
            .iter()
            .map(|lt| match lt {
                CloverLayerType::LinearAttention => CloverCpuLayerState::Linear {
                    conv_state: vec![0.0f32; right_w * conv_dim],
                    ssm_state: vec![0.0f32; ssm_elems],
                },
                CloverLayerType::FullAttention => CloverCpuLayerState::Full {
                    keys: Vec::new(),
                    values: Vec::new(),
                },
            })
            .collect();
        Self {
            committed_len: 0,
            layers,
        }
    }

    /// Number of committed causal tokens currently held in this cache.
    pub const fn committed_len(&self) -> usize {
        self.committed_len
    }

    /// Per-layer states for inspection/comparison in parity tests.
    pub fn layers(&self) -> &[CloverCpuLayerState] {
        &self.layers
    }
}

/// Preview trace returning both final logits and per-layer post-layer hidden states.
#[derive(Debug, Clone)]
pub struct CloverCpuPreviewTrace {
    /// Post-layer hidden state `[block_len * hidden_size]` after each decoder layer.
    pub layer_hidden_states: Vec<Vec<f32>>,
    /// Post-final-norm hidden state `[block_len * hidden_size]`.
    pub final_hidden_state: Vec<f32>,
    /// Output logits `[block_len * vocab_size]`.
    pub logits: Vec<f32>,
}

/// FP64-accumulated CPU reference implementation of `CloverMoeModelLM`.
#[derive(Debug, Clone)]
pub struct CloverCpuModel {
    config: CloverMoeConfig,
    /// `[vocab_size, hidden_size]`
    embed_tokens: Vec<f32>,
    layers: Vec<CpuDecoderLayer>,
    /// One-centered `[hidden_size]`
    final_norm_1c: Vec<f32>,
    lm_head: CpuLinear,
}

impl CloverCpuModel {
    /// Load a [`CloverCpuModel`] directly from an opened [`CloverWeights`] checkpoint.
    pub fn from_weights(weights: &CloverWeights) -> Result<Self, CloverReferenceError> {
        let config = weights.config().clone();
        let embed_spec = weights.resolve_embed_tokens()?;
        let embed_linear = CpuLinear::from_spec(weights, &embed_spec)?;
        let lm_head_spec = weights.resolve_lm_head()?;
        let lm_head = CpuLinear::from_spec(weights, &lm_head_spec)?;
        let final_norm_meta = weights.resolve_final_norm()?;
        let final_norm_1c = read_norm_1c(weights, &final_norm_meta)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_idx in 0..config.num_hidden_layers {
            let spec = weights.resolve_layer(layer_idx)?;
            let input_layernorm_1c = read_norm_1c(weights, &spec.input_layernorm)?;
            let post_attention_layernorm_1c =
                read_norm_1c(weights, &spec.post_attention_layernorm)?;
            let attn = match spec.attn {
                CloverLayerAttnSpec::Linear(lin) => {
                    let conv1d_weight = weights.read_tensor_f32(&lin.conv1d_weight)?;
                    let conv_right_weight =
                        weights.read_bd_gdn_conv_right_f32(&lin.conv_right_weight)?;
                    let norm_weight_1c = read_norm_1c(weights, &lin.norm_weight)?;
                    CpuLayerAttn::Linear(Box::new(CpuLinearAttn {
                        in_proj_qkv: CpuLinear::from_spec(weights, &lin.in_proj_qkv)?,
                        in_proj_z: CpuLinear::from_spec(weights, &lin.in_proj_z)?,
                        in_proj_a: CpuLinear::from_spec(weights, &lin.in_proj_a)?,
                        in_proj_b: CpuLinear::from_spec(weights, &lin.in_proj_b)?,
                        out_proj: CpuLinear::from_spec(weights, &lin.out_proj)?,
                        conv1d_weight,
                        conv_right_weight,
                        a_log: weights.read_tensor_f32(&lin.a_log)?,
                        dt_bias: weights.read_tensor_f32(&lin.dt_bias)?,
                        bd_softmax_logit_scale: weights
                            .read_tensor_f32(&lin.bd_softmax_logit_scale)?,
                        bd_softmax_history_bias: weights
                            .read_tensor_f32(&lin.bd_softmax_history_bias)?,
                        bd_softmax_history_c: weights.read_tensor_f32(&lin.bd_softmax_history_c)?,
                        norm_weight_1c,
                    }))
                }
                CloverLayerAttnSpec::Full(full) => CpuLayerAttn::Full(Box::new(CpuFullAttn {
                    q_proj: CpuLinear::from_spec(weights, &full.q_proj)?,
                    k_proj: CpuLinear::from_spec(weights, &full.k_proj)?,
                    v_proj: CpuLinear::from_spec(weights, &full.v_proj)?,
                    o_proj: CpuLinear::from_spec(weights, &full.o_proj)?,
                    q_norm_1c: read_norm_1c(weights, &full.q_norm)?,
                    k_norm_1c: read_norm_1c(weights, &full.k_norm)?,
                })),
            };

            let gate = CpuLinear::from_spec(weights, &spec.moe.gate)?;
            let experts = load_cpu_experts(weights, &spec.moe.experts, &config)?;
            let shared_expert = match (
                &spec.moe.shared_expert_gate_proj,
                &spec.moe.shared_expert_up_proj,
                &spec.moe.shared_expert_down_proj,
                &spec.moe.shared_expert_gate,
            ) {
                (Some(sg), Some(su), Some(sd), Some(sgate)) => Some((
                    CpuExpert {
                        gate: CpuLinear::from_spec(weights, sg)?,
                        up: CpuLinear::from_spec(weights, su)?,
                        down: CpuLinear::from_spec(weights, sd)?,
                    },
                    CpuLinear::from_spec(weights, sgate)?,
                )),
                _ => None,
            };

            layers.push(CpuDecoderLayer {
                input_layernorm_1c,
                post_attention_layernorm_1c,
                attn,
                moe: CpuMoeBlock {
                    gate,
                    experts,
                    shared_expert,
                },
            });
        }

        Ok(Self {
            config,
            embed_tokens: embed_linear.weight,
            layers,
            final_norm_1c,
            lm_head,
        })
    }

    /// Model configuration.
    pub const fn config(&self) -> &CloverMoeConfig {
        &self.config
    }

    /// Create an empty clean-state cache.
    pub fn new_cache(&self) -> CloverCpuCache {
        CloverCpuCache::new(&self.config)
    }

    /// Run causal forward (`preview = false`) for `tokens` (prefill, `AR`, or causal verify),
    /// committing state updates into `cache` and returning flattened `[tokens.len(), vocab_size]` logits.
    pub fn forward_causal(
        &self,
        cache: &mut CloverCpuCache,
        tokens: &[u32],
    ) -> Result<Vec<f32>, CloverReferenceError> {
        self.forward_causal_with_top_k(cache, tokens, self.config.num_experts_per_tok)
    }

    /// Causal forward with an explicit verifier `top_k` (e.g., `8` default or `6` opt-in).
    pub fn forward_causal_with_top_k(
        &self,
        cache: &mut CloverCpuCache,
        tokens: &[u32],
        top_k: usize,
    ) -> Result<Vec<f32>, CloverReferenceError> {
        if tokens.is_empty() {
            return Err(CloverReferenceError::InvalidInput(
                "forward_causal requires at least 1 token".to_owned(),
            ));
        }
        if top_k == 0 || top_k > self.config.num_experts {
            return Err(CloverReferenceError::InvalidInput(format!(
                "invalid top_k {top_k} for num_experts {}",
                self.config.num_experts
            )));
        }
        if cache.committed_len + tokens.len() > self.config.max_position_embeddings {
            return Err(CloverReferenceError::InvalidInput(format!(
                "sequence length {} exceeds max_position_embeddings {}",
                cache.committed_len + tokens.len(),
                self.config.max_position_embeddings
            )));
        }

        let t = tokens.len();
        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let valid = vec![true; t];
        let mut hidden = self.embed_lookup(tokens)?;
        let prefix_len = cache.committed_len;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let norm_x = rmsnorm_rows(&hidden, t, h, &layer.input_layernorm_1c, eps);
            let attn_out = match (&layer.attn, &mut cache.layers[layer_idx]) {
                (
                    CpuLayerAttn::Linear(lin),
                    CloverCpuLayerState::Linear {
                        conv_state,
                        ssm_state,
                    },
                ) => self.linear_attn_causal(lin, &norm_x, t, conv_state, ssm_state),
                (CpuLayerAttn::Full(full), CloverCpuLayerState::Full { keys, values }) => {
                    self.full_attn_causal(full, &norm_x, t, prefix_len, keys, values)
                }
                _ => {
                    return Err(CloverReferenceError::InvalidInput(format!(
                        "cache layer {layer_idx} type mismatch"
                    )));
                }
            };
            add_inplace(&mut hidden, &attn_out);

            let mlp_in = rmsnorm_rows(&hidden, t, h, &layer.post_attention_layernorm_1c, eps);
            let moe_out = self.moe_forward(&layer.moe, &mlp_in, t, &valid, false, top_k);
            add_inplace(&mut hidden, &moe_out);
        }

        cache.committed_len += t;
        let final_h = rmsnorm_rows(&hidden, t, h, &self.final_norm_1c, eps);
        Ok(self.lm_head.forward(&final_h, t))
    }

    /// Run read-only `BD-GDN` block preview (`preview = true`), never mutating `cache`,
    /// returning flattened `[block_tokens.len(), vocab_size]` logits.
    pub fn forward_preview(
        &self,
        cache: &CloverCpuCache,
        block_tokens: &[u32],
        valid_mask: &[bool],
    ) -> Result<Vec<f32>, CloverReferenceError> {
        Ok(self
            .forward_preview_with_trace(
                cache,
                block_tokens,
                valid_mask,
                self.config.moe_block_coreset_enabled,
                self.config.moe_block_coreset_top_p,
            )?
            .logits)
    }

    /// Run read-only `BD-GDN` block preview (`preview = true`) with explicit coreset knobs
    /// and return per-layer hidden states + final hidden state + logits for parity checks.
    pub fn forward_preview_with_trace(
        &self,
        cache: &CloverCpuCache,
        block_tokens: &[u32],
        valid_mask: &[bool],
        coreset_enabled: bool,
        coreset_top_p: f32,
    ) -> Result<CloverCpuPreviewTrace, CloverReferenceError> {
        let t = block_tokens.len();
        if t == 0 || valid_mask.len() != t {
            return Err(CloverReferenceError::InvalidInput(format!(
                "forward_preview invalid block_tokens ({t}) / valid_mask ({})",
                valid_mask.len()
            )));
        }
        if cache.committed_len + t > self.config.max_position_embeddings {
            return Err(CloverReferenceError::InvalidInput(format!(
                "preview length {} exceeds max_position_embeddings {}",
                cache.committed_len + t,
                self.config.max_position_embeddings
            )));
        }

        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let prefix_len = cache.committed_len;
        let mut hidden = self.embed_lookup(block_tokens)?;
        let mut layer_hidden_states = Vec::with_capacity(self.layers.len());

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let norm_x = rmsnorm_rows(&hidden, t, h, &layer.input_layernorm_1c, eps);
            let attn_out = match (&layer.attn, &cache.layers[layer_idx]) {
                (
                    CpuLayerAttn::Linear(lin),
                    CloverCpuLayerState::Linear {
                        conv_state,
                        ssm_state,
                    },
                ) => self.linear_attn_preview(lin, &norm_x, t, valid_mask, conv_state, ssm_state),
                (CpuLayerAttn::Full(full), CloverCpuLayerState::Full { keys, values }) => {
                    self.full_attn_preview(full, &norm_x, t, valid_mask, prefix_len, keys, values)
                }
                _ => {
                    return Err(CloverReferenceError::InvalidInput(format!(
                        "cache layer {layer_idx} type mismatch"
                    )));
                }
            };
            add_inplace(&mut hidden, &attn_out);

            let mlp_in = rmsnorm_rows(&hidden, t, h, &layer.post_attention_layernorm_1c, eps);
            let moe_out = self.moe_forward_with_coreset(
                &layer.moe,
                &mlp_in,
                t,
                valid_mask,
                coreset_enabled,
                coreset_top_p,
                self.config.num_experts_per_tok,
            );
            add_inplace(&mut hidden, &moe_out);
            layer_hidden_states.push(hidden.clone());
        }

        let final_hidden_state = rmsnorm_rows(&hidden, t, h, &self.final_norm_1c, eps);
        let logits = self.lm_head.forward(&final_hidden_state, t);
        Ok(CloverCpuPreviewTrace {
            layer_hidden_states,
            final_hidden_state,
            logits,
        })
    }

    /// Test-only greedy `LowConfidence` block denoising loop mirroring
    /// `CloverMoeModelLM.generate(...)` in upstream `modeling_clover_moe.py` verbatim.
    ///
    /// Returns generated response tokens only (excluding `prompt`).
    pub fn generate_low_confidence(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        block_size: usize,
        threshold: f32,
        penalties: &mut CloverPenaltyState,
    ) -> Result<Vec<u32>, CloverReferenceError> {
        if prompt.is_empty() {
            return Err(CloverReferenceError::InvalidInput(
                "generate_low_confidence requires non-empty prompt".to_owned(),
            ));
        }
        if block_size == 0 || !self.config.block_size.is_multiple_of(block_size) {
            return Err(CloverReferenceError::InvalidInput(format!(
                "block_size ({block_size}) must be positive and divide {}",
                self.config.block_size
            )));
        }
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(CloverReferenceError::InvalidInput(format!(
                "threshold ({threshold}) must be in [0, 1]"
            )));
        }
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }

        let mut cache = self.new_cache();
        let _ = self.forward_causal(&mut cache, prompt)?;
        let valid = vec![true; block_size];
        let vocab = self.config.vocab_size;
        let mask_id = self.config.mask_token_id;
        let stop_ids = penalties.params().stop_token_ids.clone();

        let mut response = Vec::new();
        let mut stopped = false;

        while response.len() < max_new_tokens && !stopped {
            let remaining = block_size.min(max_new_tokens - response.len());
            let mut block = vec![mask_id; block_size];
            let mut pending = vec![true; block_size];

            for _ in 0..block_size {
                let mut logits = self.forward_preview(&cache, &block, &valid)?;
                for r in 0..block_size {
                    logits[r * vocab + (mask_id as usize)] = f32::NEG_INFINITY;
                }
                penalties.apply_to_block(&mut logits, Some(&block), mask_id)?;

                let mut predictions = vec![0u32; block_size];
                let mut confidences = vec![f32::NEG_INFINITY; block_size];
                for r in 0..block_size {
                    let row = &logits[r * vocab..(r + 1) * vocab];
                    let pred = CloverPenaltyState::greedy_argmax(row).unwrap_or(0);
                    predictions[r] = pred;
                    if pending[r] {
                        confidences[r] = softmax_prob_at(row, pred as usize);
                    }
                }

                let mut any_transfer = false;
                let mut transfer = vec![false; block_size];
                for r in 0..block_size {
                    if pending[r] && confidences[r] > threshold {
                        transfer[r] = true;
                        any_transfer = true;
                    }
                }
                if !any_transfer {
                    let mut best_pos = 0usize;
                    let mut best_conf = f32::NEG_INFINITY;
                    for (r, &c) in confidences.iter().enumerate() {
                        if pending[r] && (c > best_conf || best_conf.is_infinite()) {
                            best_conf = c;
                            best_pos = r;
                        }
                    }
                    transfer[best_pos] = true;
                }

                for r in 0..block_size {
                    if transfer[r] {
                        block[r] = predictions[r];
                        pending[r] = false;
                    }
                }
                if !pending.iter().any(|&p| p) {
                    break;
                }
            }

            let new_slice = &block[..remaining];
            let mut committed_in_block = 0usize;
            for &tok in new_slice {
                response.push(tok);
                committed_in_block += 1;
                if stop_ids.contains(&tok) {
                    stopped = true;
                    break;
                }
            }
            penalties.record_committed_slice(&new_slice[..committed_in_block]);

            if response.len() < max_new_tokens && !stopped {
                let _ = self.forward_causal(&mut cache, new_slice)?;
            }
        }

        Ok(response)
    }

    fn embed_lookup(&self, tokens: &[u32]) -> Result<Vec<f32>, CloverReferenceError> {
        let h = self.config.hidden_size;
        let mut out = vec![0.0f32; tokens.len() * h];
        for (i, &tok) in tokens.iter().enumerate() {
            let tid = tok as usize;
            if tid >= self.config.vocab_size {
                return Err(CloverReferenceError::InvalidInput(format!(
                    "token id {tok} >= vocab_size {}",
                    self.config.vocab_size
                )));
            }
            out[i * h..(i + 1) * h].copy_from_slice(&self.embed_tokens[tid * h..(tid + 1) * h]);
        }
        Ok(out)
    }

    fn linear_attn_causal(
        &self,
        lin: &CpuLinearAttn,
        x: &[f32],
        t: usize,
        conv_state: &mut [f32],
        ssm_state: &mut [f32],
    ) -> Vec<f32> {
        let kh = self.config.linear_num_key_heads;
        let vh = self.config.linear_num_value_heads;
        let kd = self.config.linear_key_head_dim;
        let vd = self.config.linear_value_head_dim;
        let key_total = kh * kd;
        let val_total = vh * vd;
        let conv_dim = 2 * key_total + val_total;
        let k_width = self.config.linear_conv_kernel_dim;
        let hist_len = k_width - 1;

        let raw_qkv = lin.in_proj_qkv.forward(x, t);
        let z = lin.in_proj_z.forward(x, t);
        let a = lin.in_proj_a.forward(x, t);
        let b = lin.in_proj_b.forward(x, t);

        // Causal depthwise conv1d + SiLU, updating conv_state [hist_len, conv_dim].
        let mut mixed = vec![0.0f32; t * conv_dim];
        for step in 0..t {
            let cur = &raw_qkv[step * conv_dim..(step + 1) * conv_dim];
            let dst = &mut mixed[step * conv_dim..(step + 1) * conv_dim];
            for c in 0..conv_dim {
                let mut acc = 0.0f64;
                for tap in 0..hist_len {
                    acc += f64::from(conv_state[tap * conv_dim + c])
                        * f64::from(lin.conv1d_weight[c * k_width + tap]);
                }
                acc += f64::from(cur[c]) * f64::from(lin.conv1d_weight[c * k_width + hist_len]);
                dst[c] = silu_f64(acc) as f32;
            }
            if hist_len > 0 {
                for tap in 0..hist_len - 1 {
                    let src_start = (tap + 1) * conv_dim;
                    conv_state.copy_within(src_start..src_start + conv_dim, tap * conv_dim);
                }
                conv_state[(hist_len - 1) * conv_dim..hist_len * conv_dim].copy_from_slice(cur);
            }
        }

        // Gated delta recurrence.
        let mut y = vec![0.0f32; t * val_total];
        let key_repeat = vh / kh;
        let inv_sqrt_kd = 1.0f64 / (kd as f64).sqrt();
        let mut q_hat = vec![0.0f64; key_total];
        let mut k_hat = vec![0.0f64; key_total];

        for step in 0..t {
            let row = &mixed[step * conv_dim..(step + 1) * conv_dim];
            for h_idx in 0..kh {
                let q_src = &row[h_idx * kd..(h_idx + 1) * kd];
                let k_src = &row[key_total + h_idx * kd..key_total + (h_idx + 1) * kd];
                let q_inv = l2_rsqrt_f64(q_src, 1e-6);
                let k_inv = l2_rsqrt_f64(k_src, 1e-6);
                for d in 0..kd {
                    q_hat[h_idx * kd + d] = f64::from(q_src[d]) * q_inv * inv_sqrt_kd;
                    k_hat[h_idx * kd + d] = f64::from(k_src[d]) * k_inv;
                }
            }

            let y_row = &mut y[step * val_total..(step + 1) * val_total];
            for h_idx in 0..vh {
                let k_head = h_idx / key_repeat;
                let a_val = f64::from(a[step * vh + h_idx]) + f64::from(lin.dt_bias[h_idx]);
                let sp = softplus_f64(a_val);
                let g_decay = (-f64::from(lin.a_log[h_idx]).exp() * sp).exp();
                let beta_val = sigmoid_f64(f64::from(b[step * vh + h_idx]));

                let q_vec = &q_hat[k_head * kd..(k_head + 1) * kd];
                let k_vec = &k_hat[k_head * kd..(k_head + 1) * kd];
                let v_vec = &row[2 * key_total + h_idx * vd..2 * key_total + (h_idx + 1) * vd];

                let state_head = &mut ssm_state[h_idx * vd * kd..(h_idx + 1) * vd * kd];
                for vi in 0..vd {
                    let s_row = &mut state_head[vi * kd..(vi + 1) * kd];
                    let mut mem = 0.0f64;
                    for ki in 0..kd {
                        let decayed = f64::from(s_row[ki]) * g_decay;
                        s_row[ki] = decayed as f32;
                        mem += decayed * k_vec[ki];
                    }
                    let delta = (f64::from(v_vec[vi]) - mem) * beta_val;
                    let mut out_val = 0.0f64;
                    for ki in 0..kd {
                        let updated = f64::from(s_row[ki]) + delta * k_vec[ki];
                        s_row[ki] = updated as f32;
                        out_val += updated * q_vec[ki];
                    }
                    y_row[h_idx * vd + vi] = out_val as f32;
                }
            }
        }

        let gated = gdn_norm_gate_rows(
            &y,
            &z,
            t,
            vh,
            vd,
            &lin.norm_weight_1c,
            self.config.rms_norm_eps,
        );
        lin.out_proj.forward(&gated, t)
    }

    fn linear_attn_preview(
        &self,
        lin: &CpuLinearAttn,
        x: &[f32],
        t: usize,
        valid: &[bool],
        clean_conv_state: &[f32],
        clean_ssm_state: &[f32],
    ) -> Vec<f32> {
        let h = self.config.hidden_size;
        let kh = self.config.linear_num_key_heads;
        let vh = self.config.linear_num_value_heads;
        let kd = self.config.linear_key_head_dim;
        let vd = self.config.linear_value_head_dim;
        let key_total = kh * kd;
        let val_total = vh * vd;
        let conv_dim = 2 * key_total + val_total;
        let k_width = self.config.linear_conv_kernel_dim;
        let hist_len = k_width - 1;

        let mut x_masked = x.to_vec();
        for (step, &is_v) in valid.iter().enumerate() {
            if !is_v {
                x_masked[step * h..(step + 1) * h].fill(0.0);
            }
        }
        let mut raw_qkv = lin.in_proj_qkv.forward(&x_masked, t);
        let z = lin.in_proj_z.forward(&x_masked, t);
        for (step, &is_v) in valid.iter().enumerate() {
            if !is_v {
                raw_qkv[step * conv_dim..(step + 1) * conv_dim].fill(0.0);
            }
        }

        let any_valid = valid.iter().any(|&v| v);
        let mut mixed = vec![0.0f32; t * conv_dim];
        for step in 0..t {
            if !valid[step] {
                continue;
            }
            for c in 0..conv_dim {
                let mut acc = 0.0f64;
                // Left causal taps (width = k_width).
                for tap in 0..k_width {
                    let pos = step as isize - (hist_len as isize) + (tap as isize);
                    let x_val = if pos < 0 {
                        if any_valid {
                            let h_idx = (pos + hist_len as isize) as usize;
                            f64::from(clean_conv_state[h_idx * conv_dim + c])
                        } else {
                            0.0
                        }
                    } else {
                        f64::from(raw_qkv[(pos as usize) * conv_dim + c])
                    };
                    acc += x_val * f64::from(lin.conv1d_weight[c * k_width + tap]);
                }
                // Right lookahead taps (`distance = 1..min(k_width, t)`).
                for dist in 1..k_width.min(t) {
                    if step + dist < t {
                        let x_r = f64::from(raw_qkv[(step + dist) * conv_dim + c]);
                        let w_r = f64::from(lin.conv_right_weight[c * hist_len + (dist - 1)]);
                        acc += x_r * w_r;
                    }
                }
                mixed[step * conv_dim + c] = silu_f64(acc) as f32;
            }
        }

        // BD-GDN local memory softmax preview (read-only over clean_ssm_state).
        let valid_count = valid.iter().filter(|&&v| v).count().max(1) as f64;
        let log_ratio = (valid_count / 32.0f64).ln();
        let inv_sqrt_kd = 1.0f64 / (kd as f64).sqrt();
        let key_repeat = vh / kh;

        // Precompute unit L2-normalized q_hat and k_hat for all steps.
        let mut q_hat = vec![0.0f64; t * key_total];
        let mut k_hat = vec![0.0f64; t * key_total];
        for step in 0..t {
            let row = &mixed[step * conv_dim..(step + 1) * conv_dim];
            for h_idx in 0..kh {
                let q_src = &row[h_idx * kd..(h_idx + 1) * kd];
                let k_src = &row[key_total + h_idx * kd..key_total + (h_idx + 1) * kd];
                let q_inv = l2_rsqrt_f64(q_src, 1e-6);
                let k_inv = l2_rsqrt_f64(k_src, 1e-6);
                for d in 0..kd {
                    q_hat[step * key_total + h_idx * kd + d] = f64::from(q_src[d]) * q_inv;
                    k_hat[step * key_total + h_idx * kd + d] = f64::from(k_src[d]) * k_inv;
                }
            }
        }

        let mut y = vec![0.0f32; t * val_total];
        let mut scores = vec![0.0f64; t + 1];
        for h_idx in 0..vh {
            let k_head = h_idx / key_repeat;
            let logit_scale = f64::from(lin.bd_softmax_logit_scale[h_idx]);
            let hist_logit = f64::from(lin.bd_softmax_history_bias[h_idx])
                + f64::from(lin.bd_softmax_history_c[h_idx]) * log_ratio;
            let state_head = &clean_ssm_state[h_idx * vd * kd..(h_idx + 1) * vd * kd];

            for step in 0..t {
                if !valid[step] {
                    continue;
                }
                let q_vec =
                    &q_hat[step * key_total + k_head * kd..step * key_total + (k_head + 1) * kd];

                let mut max_s = hist_logit;
                scores[t] = hist_logit;
                for s in 0..t {
                    if valid[s] {
                        let k_vec =
                            &k_hat[s * key_total + k_head * kd..s * key_total + (k_head + 1) * kd];
                        let mut dot = 0.0f64;
                        for d in 0..kd {
                            dot += q_vec[d] * k_vec[d];
                        }
                        let sc = dot * logit_scale;
                        scores[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    } else {
                        scores[s] = f64::NEG_INFINITY;
                    }
                }

                let mut sum_exp = 0.0f64;
                for sc in scores.iter_mut().take(t + 1) {
                    if sc.is_finite() {
                        *sc = (*sc - max_s).exp();
                        sum_exp += *sc;
                    } else {
                        *sc = 0.0;
                    }
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                for sc in scores.iter_mut().take(t + 1) {
                    *sc *= inv_sum;
                }
                let p_hist = scores[t];

                let y_dst =
                    &mut y[step * val_total + h_idx * vd..step * val_total + (h_idx + 1) * vd];
                for vi in 0..vd {
                    let s_row = &state_head[vi * kd..(vi + 1) * kd];
                    let mut hist_val = 0.0f64;
                    if any_valid {
                        for ki in 0..kd {
                            hist_val += f64::from(s_row[ki]) * q_vec[ki];
                        }
                        hist_val *= inv_sqrt_kd;
                    }
                    let mut acc = p_hist * hist_val;
                    for s in 0..t {
                        if valid[s] {
                            let v_val =
                                f64::from(mixed[s * conv_dim + 2 * key_total + h_idx * vd + vi]);
                            acc += scores[s] * v_val;
                        }
                    }
                    y_dst[vi] = acc as f32;
                }
            }
        }

        let gated = gdn_norm_gate_rows(
            &y,
            &z,
            t,
            vh,
            vd,
            &lin.norm_weight_1c,
            self.config.rms_norm_eps,
        );
        lin.out_proj.forward(&gated, t)
    }

    fn full_attn_causal(
        &self,
        full: &CpuFullAttn,
        x: &[f32],
        t: usize,
        prefix_len: usize,
        keys_cache: &mut Vec<f32>,
        values_cache: &mut Vec<f32>,
    ) -> Vec<f32> {
        let qh = self.config.num_attention_heads;
        let kvh = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let rd = self.config.rotary_dim();
        let theta = self.config.rope_parameters.rope_theta;
        let eps = self.config.rms_norm_eps;
        let kv_width = kvh * hd;

        let (mut q, gate) = self.project_q_and_gate(full, x, t);
        let mut k = full.k_proj.forward(x, t);
        let v = full.v_proj.forward(x, t);

        rmsnorm_rows_inplace(&mut q, t * qh, hd, &full.q_norm_1c, eps);
        rmsnorm_rows_inplace(&mut k, t * kvh, hd, &full.k_norm_1c, eps);
        apply_partial_rope_inplace(&mut q, t, qh, hd, rd, prefix_len, theta);
        apply_partial_rope_inplace(&mut k, t, kvh, hd, rd, prefix_len, theta);

        keys_cache.extend_from_slice(&k);
        values_cache.extend_from_slice(&v);
        debug_assert_eq!(keys_cache.len(), (prefix_len + t) * kv_width);

        let scale = 1.0f64 / (hd as f64).sqrt();
        let gqa_group = qh / kvh;
        let mut attn_y = vec![0.0f32; t * qh * hd];

        for qi in 0..t {
            let visible = prefix_len + qi + 1;
            for head in 0..qh {
                let kvh_idx = head / gqa_group;
                let q_vec = &q[(qi * qh + head) * hd..(qi * qh + head + 1) * hd];
                let mut scores = vec![0.0f64; visible];
                let mut max_s = f64::NEG_INFINITY;
                for (ki, sc_dst) in scores.iter_mut().enumerate() {
                    let k_vec =
                        &keys_cache[(ki * kvh + kvh_idx) * hd..(ki * kvh + kvh_idx + 1) * hd];
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += f64::from(q_vec[d]) * f64::from(k_vec[d]);
                    }
                    let sc = dot * scale;
                    *sc_dst = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_exp = 0.0f64;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_exp += *sc;
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                let out_vec = &mut attn_y[(qi * qh + head) * hd..(qi * qh + head + 1) * hd];
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for (ki, &p) in scores.iter().enumerate() {
                        acc +=
                            (p * inv_sum) * f64::from(values_cache[(ki * kvh + kvh_idx) * hd + d]);
                    }
                    out_vec[d] = acc as f32;
                }
            }
        }

        if let Some(g) = gate {
            for (dst, &gv) in attn_y.iter_mut().zip(g.iter()) {
                *dst = (f64::from(*dst) * sigmoid_f64(f64::from(gv))) as f32;
            }
        }
        full.o_proj.forward(&attn_y, t)
    }

    #[allow(clippy::too_many_arguments)]
    fn full_attn_preview(
        &self,
        full: &CpuFullAttn,
        x: &[f32],
        t: usize,
        valid: &[bool],
        prefix_len: usize,
        prefix_keys: &[f32],
        prefix_values: &[f32],
    ) -> Vec<f32> {
        let qh = self.config.num_attention_heads;
        let kvh = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let rd = self.config.rotary_dim();
        let theta = self.config.rope_parameters.rope_theta;
        let eps = self.config.rms_norm_eps;

        let (mut q, gate) = self.project_q_and_gate(full, x, t);
        let mut k = full.k_proj.forward(x, t);
        let v = full.v_proj.forward(x, t);

        rmsnorm_rows_inplace(&mut q, t * qh, hd, &full.q_norm_1c, eps);
        rmsnorm_rows_inplace(&mut k, t * kvh, hd, &full.k_norm_1c, eps);

        // Compute positions matching modeling_clover_moe.py:682-683:
        // positions = prefix_len + cumsum(valid) - 1, masked to 0 when !valid.
        let mut positions = vec![0usize; t];
        let mut running = prefix_len;
        for (i, &is_v) in valid.iter().enumerate() {
            if is_v {
                positions[i] = running;
                running += 1;
            }
        }
        apply_partial_rope_positions_inplace(&mut q, t, qh, hd, rd, &positions, theta);
        apply_partial_rope_positions_inplace(&mut k, t, kvh, hd, rd, &positions, theta);

        let total_k = prefix_len + t;
        let scale = 1.0f64 / (hd as f64).sqrt();
        let gqa_group = qh / kvh;
        let mut attn_y = vec![0.0f32; t * qh * hd];

        for qi in 0..t {
            if !valid[qi] {
                continue;
            }
            for head in 0..qh {
                let kvh_idx = head / gqa_group;
                let q_vec = &q[(qi * qh + head) * hd..(qi * qh + head + 1) * hd];
                let mut scores = vec![f64::NEG_INFINITY; total_k];
                let mut max_s = f64::NEG_INFINITY;

                for ki in 0..total_k {
                    if ki >= prefix_len && !valid[ki - prefix_len] {
                        continue;
                    }
                    let k_vec = if ki < prefix_len {
                        &prefix_keys[(ki * kvh + kvh_idx) * hd..(ki * kvh + kvh_idx + 1) * hd]
                    } else {
                        let bi = ki - prefix_len;
                        &k[(bi * kvh + kvh_idx) * hd..(bi * kvh + kvh_idx + 1) * hd]
                    };
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += f64::from(q_vec[d]) * f64::from(k_vec[d]);
                    }
                    let sc = dot * scale;
                    scores[ki] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_exp = 0.0f64;
                for sc in &mut scores {
                    if sc.is_finite() {
                        *sc = (*sc - max_s).exp();
                        sum_exp += *sc;
                    } else {
                        *sc = 0.0;
                    }
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                let out_vec = &mut attn_y[(qi * qh + head) * hd..(qi * qh + head + 1) * hd];
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for (ki, &p) in scores.iter().enumerate() {
                        if p == 0.0 {
                            continue;
                        }
                        let v_val = if ki < prefix_len {
                            prefix_values[(ki * kvh + kvh_idx) * hd + d]
                        } else {
                            let bi = ki - prefix_len;
                            v[(bi * kvh + kvh_idx) * hd + d]
                        };
                        acc += (p * inv_sum) * f64::from(v_val);
                    }
                    out_vec[d] = acc as f32;
                }
            }
        }

        if let Some(g) = gate {
            for (dst, &gv) in attn_y.iter_mut().zip(g.iter()) {
                *dst = (f64::from(*dst) * sigmoid_f64(f64::from(gv))) as f32;
            }
        }
        full.o_proj.forward(&attn_y, t)
    }

    fn project_q_and_gate(
        &self,
        full: &CpuFullAttn,
        x: &[f32],
        t: usize,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let qh = self.config.num_attention_heads;
        let hd = self.config.head_dim;
        if !self.config.attn_output_gate {
            return (full.q_proj.forward(x, t), None);
        }
        let qg = full.q_proj.forward(x, t);
        let mut q = vec![0.0f32; t * qh * hd];
        let mut gate = vec![0.0f32; t * qh * hd];
        for r in 0..t {
            for h_idx in 0..qh {
                let src = (r * qh + h_idx) * 2 * hd;
                let dst = (r * qh + h_idx) * hd;
                q[dst..dst + hd].copy_from_slice(&qg[src..src + hd]);
                gate[dst..dst + hd].copy_from_slice(&qg[src + hd..src + 2 * hd]);
            }
        }
        (q, Some(gate))
    }

    fn moe_forward(
        &self,
        moe: &CpuMoeBlock,
        x: &[f32],
        t: usize,
        valid: &[bool],
        preview: bool,
        top_k: usize,
    ) -> Vec<f32> {
        self.moe_forward_with_coreset(
            moe,
            x,
            t,
            valid,
            preview && self.config.moe_block_coreset_enabled,
            self.config.moe_block_coreset_top_p,
            top_k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_forward_with_coreset(
        &self,
        moe: &CpuMoeBlock,
        x: &[f32],
        t: usize,
        valid: &[bool],
        apply_coreset: bool,
        coreset_top_p: f32,
        top_k: usize,
    ) -> Vec<f32> {
        let h = self.config.hidden_size;
        let e = self.config.num_experts;
        let mut logits = moe.gate.forward(x, t);
        if apply_coreset {
            apply_coreset_mask_inplace(&mut logits, t, e, valid, top_k, coreset_top_p, 1e-9);
        }

        let mut out = vec![0.0f32; t * h];
        for r in 0..t {
            let row_logits = &logits[r * e..(r + 1) * e];
            let probs = softmax_vec_f64(row_logits);
            let mut order: Vec<usize> = (0..e).collect();
            order.sort_by(|&a, &b| {
                row_logits[b]
                    .total_cmp(&row_logits[a])
                    .then_with(|| a.cmp(&b))
            });
            let chosen = &order[..top_k];
            let mut w_sum = 0.0f64;
            for &eid in chosen {
                w_sum += probs[eid];
            }
            let denom = w_sum.max(1e-12);

            let x_row = &x[r * h..(r + 1) * h];
            let mut acc = vec![0.0f64; h];
            for &eid in chosen {
                let w = probs[eid] / denom;
                let expert = &moe.experts[eid];
                let gate_v = expert.gate.forward_row(x_row);
                let up_v = expert.up.forward_row(x_row);
                let mut act = vec![0.0f32; gate_v.len()];
                for i in 0..gate_v.len() {
                    act[i] = (silu_f64(f64::from(gate_v[i])) * f64::from(up_v[i])) as f32;
                }
                let down_v = expert.down.forward_row(&act);
                for i in 0..h {
                    acc[i] += w * f64::from(down_v[i]);
                }
            }

            if let Some((shared, shared_gate)) = &moe.shared_expert {
                let sg = shared.gate.forward_row(x_row);
                let su = shared.up.forward_row(x_row);
                let mut act = vec![0.0f32; sg.len()];
                for i in 0..sg.len() {
                    act[i] = (silu_f64(f64::from(sg[i])) * f64::from(su[i])) as f32;
                }
                let sd = shared.down.forward_row(&act);
                let g_scalar = sigmoid_f64(f64::from(shared_gate.forward_row(x_row)[0]));
                for i in 0..h {
                    acc[i] += g_scalar * f64::from(sd[i]);
                }
            }

            let dst = &mut out[r * h..(r + 1) * h];
            for i in 0..h {
                dst[i] = acc[i] as f32;
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn read_norm_1c(
    weights: &CloverWeights,
    meta: &TensorMeta,
) -> Result<Vec<f32>, CloverReferenceError> {
    let mut values = weights.read_tensor_f32(meta)?;
    if weights.norm_weight_centering_for_tensor(&meta.name) == NormWeightCentering::ZeroCentered {
        for v in &mut values {
            *v += 1.0;
        }
    }
    Ok(values)
}

fn decode_loaded_linear_f32(
    loaded: &LoadedLinearBytes,
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>, CloverReferenceError> {
    match loaded {
        LoadedLinearBytes::Bf16 { weight } => {
            let mut out = Vec::with_capacity(out_features * in_features);
            for &chunk in weight.as_chunks::<2>().0 {
                out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
            }
            Ok(out)
        }
        LoadedLinearBytes::F32 { weight } => {
            let mut out = Vec::with_capacity(out_features * in_features);
            for &chunk in weight.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
            Ok(out)
        }
        LoadedLinearBytes::AffineG64 {
            bits,
            weight,
            scales_bf16,
            biases_bf16,
            ..
        } => {
            let row_packed_bytes = bits.packed_words(in_features) * 4;
            let row_meta_bytes = (in_features / QUANT_GROUP_64) * 2;
            let mut out = vec![0.0f32; out_features * in_features];
            for r in 0..out_features {
                let p = &weight[r * row_packed_bytes..(r + 1) * row_packed_bytes];
                let s = &scales_bf16[r * row_meta_bytes..(r + 1) * row_meta_bytes];
                let b = &biases_bf16[r * row_meta_bytes..(r + 1) * row_meta_bytes];
                dequantize_affine_row_f32(
                    p,
                    s,
                    b,
                    *bits,
                    QUANT_GROUP_64,
                    Dtype::Bf16,
                    &mut out[r * in_features..(r + 1) * in_features],
                )?;
            }
            Ok(out)
        }
    }
}

fn decode_stacked_f32(
    weights: &CloverWeights,
    spec: &StackedLinearSpec,
) -> Result<Vec<f32>, CloverReferenceError> {
    let total_rows = spec.num_experts * spec.out_features;
    let in_f = spec.in_features;
    match spec.format {
        LinearFormat::Bf16 => {
            let raw = weights.read_tensor_bytes(&spec.weight)?;
            let mut out = Vec::with_capacity(total_rows * in_f);
            for &chunk in raw.as_chunks::<2>().0 {
                out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
            }
            Ok(out)
        }
        LinearFormat::F32 => {
            let raw = weights.read_tensor_bytes(&spec.weight)?;
            let mut out = Vec::with_capacity(total_rows * in_f);
            for &chunk in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
            Ok(out)
        }
        LinearFormat::Affine {
            bits,
            group_size,
            scale_dtype,
        } => {
            let s_meta = spec
                .scales
                .as_ref()
                .ok_or_else(|| CloverWeightsError::MissingTensor {
                    name: format!("{}.scales", spec.module_key),
                })?;
            let b_meta = spec
                .biases
                .as_ref()
                .ok_or_else(|| CloverWeightsError::MissingTensor {
                    name: format!("{}.biases", spec.module_key),
                })?;
            let raw_w = weights.read_tensor_bytes(&spec.weight)?;
            let raw_s = weights.read_tensor_bytes(s_meta)?;
            let raw_b = weights.read_tensor_bytes(b_meta)?;
            let (s_bf16, b_bf16) = if group_size == QUANT_GROUP_64 {
                (
                    cast_metadata_to_bf16(&raw_s, scale_dtype, s_meta.elements())?,
                    cast_metadata_to_bf16(&raw_b, scale_dtype, b_meta.elements())?,
                )
            } else {
                let g128 = in_f / group_size;
                (
                    expand_g128_metadata_to_g64_bf16(&raw_s, scale_dtype, total_rows, g128)?,
                    expand_g128_metadata_to_g64_bf16(&raw_b, scale_dtype, total_rows, g128)?,
                )
            };
            let loaded = LoadedLinearBytes::AffineG64 {
                bits,
                weight: raw_w.into_owned(),
                scales_bf16: s_bf16,
                biases_bf16: b_bf16,
                expanded_from_g128: group_size != QUANT_GROUP_64,
            };
            decode_loaded_linear_f32(&loaded, total_rows, in_f)
        }
    }
}

fn load_cpu_experts(
    weights: &CloverWeights,
    layout: &CloverMoeExpertLayout,
    config: &CloverMoeConfig,
) -> Result<Vec<CpuExpert>, CloverReferenceError> {
    let e = config.num_experts;
    let h = config.hidden_size;
    let inter = config.moe_intermediate_size;
    let mut out = Vec::with_capacity(e);

    match layout {
        CloverMoeExpertLayout::SwitchMlp { gate, up, down } => {
            let g_all = decode_stacked_f32(weights, gate)?;
            let u_all = decode_stacked_f32(weights, up)?;
            let d_all = decode_stacked_f32(weights, down)?;
            let gu_stride = inter * h;
            let d_stride = h * inter;
            for eid in 0..e {
                out.push(CpuExpert {
                    gate: CpuLinear {
                        out_features: inter,
                        in_features: h,
                        weight: g_all[eid * gu_stride..(eid + 1) * gu_stride].to_vec(),
                    },
                    up: CpuLinear {
                        out_features: inter,
                        in_features: h,
                        weight: u_all[eid * gu_stride..(eid + 1) * gu_stride].to_vec(),
                    },
                    down: CpuLinear {
                        out_features: h,
                        in_features: inter,
                        weight: d_all[eid * d_stride..(eid + 1) * d_stride].to_vec(),
                    },
                });
            }
        }
        CloverMoeExpertLayout::FusedGateUp {
            gate_up,
            down,
            split_mode,
        } => {
            let gu_all = decode_stacked_f32(weights, gate_up)?;
            let d_all = decode_stacked_f32(weights, down)?;
            let gu_stride = 2 * inter * h;
            let d_stride = h * inter;
            for eid in 0..e {
                let slice = &gu_all[eid * gu_stride..(eid + 1) * gu_stride];
                let (g_w, u_w) = match split_mode {
                    GateUpSplitMode::SplitHalves => (
                        slice[..inter * h].to_vec(),
                        slice[inter * h..2 * inter * h].to_vec(),
                    ),
                    GateUpSplitMode::Interleaved => {
                        let mut g_w = Vec::with_capacity(inter * h);
                        let mut u_w = Vec::with_capacity(inter * h);
                        for r in 0..inter {
                            let g_off = (2 * r) * h;
                            let u_off = (2 * r + 1) * h;
                            g_w.extend_from_slice(&slice[g_off..g_off + h]);
                            u_w.extend_from_slice(&slice[u_off..u_off + h]);
                        }
                        (g_w, u_w)
                    }
                };
                out.push(CpuExpert {
                    gate: CpuLinear {
                        out_features: inter,
                        in_features: h,
                        weight: g_w,
                    },
                    up: CpuLinear {
                        out_features: inter,
                        in_features: h,
                        weight: u_w,
                    },
                    down: CpuLinear {
                        out_features: h,
                        in_features: inter,
                        weight: d_all[eid * d_stride..(eid + 1) * d_stride].to_vec(),
                    },
                });
            }
        }
        CloverMoeExpertLayout::PerExpert { gate, up, down } => {
            for eid in 0..e {
                out.push(CpuExpert {
                    gate: CpuLinear::from_spec(weights, &gate[eid])?,
                    up: CpuLinear::from_spec(weights, &up[eid])?,
                    down: CpuLinear::from_spec(weights, &down[eid])?,
                });
            }
        }
    }
    Ok(out)
}

/// Apply block-level cumulative top-k routing-mass `top_p` coreset mask in-place,
/// mirroring `coreset_torch` in `modeling_clover_moe.py:451-464` verbatim.
pub fn apply_coreset_mask_inplace(
    logits: &mut [f32],
    block_len: usize,
    num_experts: usize,
    valid: &[bool],
    top_k: usize,
    top_p: f32,
    eps: f32,
) {
    let mut totals = vec![0.0f64; num_experts];
    for r in 0..block_len {
        if !valid[r] {
            continue;
        }
        let row = &logits[r * num_experts..(r + 1) * num_experts];
        let probs = softmax_vec_f64(row);
        let mut order: Vec<usize> = (0..num_experts).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
        for &eid in order.iter().take(top_k) {
            totals[eid] += probs[eid];
        }
    }
    let total_sum: f64 = totals.iter().sum::<f64>().max(f64::from(eps));
    let probs: Vec<f64> = totals.iter().map(|&v| v / total_sum).collect();
    let mut order: Vec<usize> = (0..num_experts).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));

    let mut allowed = vec![false; num_experts];
    let mut cum = 0.0f64;
    for (rank, &eid) in order.iter().enumerate() {
        if rank == 0 || cum < f64::from(top_p) {
            allowed[eid] = true;
        }
        cum += probs[eid];
    }

    for r in 0..block_len {
        if !valid[r] {
            continue;
        }
        let row = &mut logits[r * num_experts..(r + 1) * num_experts];
        for (eid, val) in row.iter_mut().enumerate() {
            if !allowed[eid] {
                *val = f32::NEG_INFINITY;
            }
        }
    }
}

fn rmsnorm_rows(x: &[f32], rows: usize, dim: usize, weight_1c: &[f32], eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    rmsnorm_rows_inplace(&mut out, rows, dim, weight_1c, eps);
    out
}

fn rmsnorm_rows_inplace(x: &mut [f32], rows: usize, dim: usize, weight_1c: &[f32], eps: f32) {
    let eps64 = f64::from(eps);
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut sq = 0.0f64;
        for &v in row.iter() {
            let fv = f64::from(v);
            sq += fv * fv;
        }
        let inv = 1.0f64 / (sq / (dim as f64) + eps64).sqrt();
        for (v, &w) in row.iter_mut().zip(weight_1c.iter()) {
            *v = (f64::from(*v) * inv * f64::from(w)) as f32;
        }
    }
}

fn gdn_norm_gate_rows(
    y: &[f32],
    z: &[f32],
    rows: usize,
    v_heads: usize,
    v_dim: usize,
    weight_1c: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; y.len()];
    let eps64 = f64::from(eps);
    let total_heads = rows * v_heads;
    for h_idx in 0..total_heads {
        let y_row = &y[h_idx * v_dim..(h_idx + 1) * v_dim];
        let z_row = &z[h_idx * v_dim..(h_idx + 1) * v_dim];
        let o_row = &mut out[h_idx * v_dim..(h_idx + 1) * v_dim];
        let mut sq = 0.0f64;
        for &v in y_row {
            let fv = f64::from(v);
            sq += fv * fv;
        }
        let inv = 1.0f64 / (sq / (v_dim as f64) + eps64).sqrt();
        for d in 0..v_dim {
            let normed = f64::from(y_row[d]) * inv * f64::from(weight_1c[d]);
            o_row[d] = (normed * silu_f64(f64::from(z_row[d]))) as f32;
        }
    }
    out
}

fn apply_partial_rope_inplace(
    x: &mut [f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    offset: usize,
    theta: f64,
) {
    let positions: Vec<usize> = (0..tokens).map(|i| offset + i).collect();
    apply_partial_rope_positions_inplace(x, tokens, heads, head_dim, rotary_dim, &positions, theta);
}

fn apply_partial_rope_positions_inplace(
    x: &mut [f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    positions: &[usize],
    theta: f64,
) {
    let half = rotary_dim / 2;
    for (t, &pos) in positions.iter().enumerate().take(tokens) {
        let p = pos as f64;
        for h in 0..heads {
            let base = (t * heads + h) * head_dim;
            for i in 0..half {
                let freq = 1.0 / theta.powf((2 * i) as f64 / (rotary_dim as f64));
                let angle = p * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let x0 = f64::from(x[base + i]);
                let x1 = f64::from(x[base + half + i]);
                x[base + i] = (x0 * cos_a - x1 * sin_a) as f32;
                x[base + half + i] = (x1 * cos_a + x0 * sin_a) as f32;
            }
        }
    }
}

fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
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

#[inline]
fn l2_rsqrt_f64(v: &[f32], eps: f64) -> f64 {
    let mut sq = 0.0f64;
    for &x in v {
        let fx = f64::from(x);
        sq += fx * fx;
    }
    1.0 / (sq + eps).sqrt()
}

fn softmax_vec_f64(logits: &[f32]) -> Vec<f64> {
    let mut max_v = f64::NEG_INFINITY;
    for &v in logits {
        let fv = f64::from(v);
        if fv.is_finite() && fv > max_v {
            max_v = fv;
        }
    }
    let mut out = vec![0.0f64; logits.len()];
    let mut sum = 0.0f64;
    for (dst, &v) in out.iter_mut().zip(logits.iter()) {
        let fv = f64::from(v);
        if fv.is_finite() {
            let e = (fv - max_v).exp();
            *dst = e;
            sum += e;
        }
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in &mut out {
            *v *= inv;
        }
    }
    out
}

fn softmax_prob_at(logits: &[f32], idx: usize) -> f32 {
    if idx >= logits.len() || !logits[idx].is_finite() {
        return 0.0;
    }
    let mut max_v = f64::NEG_INFINITY;
    for &v in logits {
        let fv = f64::from(v);
        if fv.is_finite() && fv > max_v {
            max_v = fv;
        }
    }
    let mut sum = 0.0f64;
    for &v in logits {
        let fv = f64::from(v);
        if fv.is_finite() {
            sum += (fv - max_v).exp();
        }
    }
    if sum <= 0.0 {
        return 0.0;
    }
    ((f64::from(logits[idx]) - max_v).exp() / sum) as f32
}

/// Keep `f16_to_f32` import live in case future reference helpers decode F16 weights directly.
#[allow(dead_code)]
fn _decode_f16_unused(bits: u16) -> f32 {
    f16_to_f32(bits)
}
