#![forbid(unsafe_code)]

//! Qwen Sparse Attention (`QSA`) compressed block indexer and block-sparse GQA
//! for `qwen4_moe`.
//!
//! Architecture summary:
//! - Projects hidden states through `index_qk_proj` into
//!   `q_idx [T, indexer_num_heads, indexer_head_dim]` and
//!   `k_raw [T, indexer_head_dim]`.
//! - Applies zero-centered `q_layernorm` (`1 + w`) and interleaved 3D MRoPE
//!   (`rotary_dim = 64`, `mrope_section = [11, 11, 10]`, `rope_theta = 1e7`) to
//!   `q_idx`.
//! - Mean-pools every complete `indexer_compress_ratio` (4-token) block of
//!   `k_raw`, applies zero-centered `k_layernorm` (`1 + w`), and rotates each
//!   pooled block key with interleaved 3D MRoPE at its block-start position
//!   `pos[b * compress_ratio]`.
//! - When `complete_blocks <= block_topk` (`indexer_budget / compress_ratio`),
//!   attends densely to all causal tokens `0..query_end`.
//! - When `complete_blocks > block_topk`, scores blocks in FP32 via
//!   `sum_h max(dot(q_idx[h], pooled_k[b]), 0) / sqrt(indexer_head_dim)`,
//!   selects the top-`block_topk` causal blocks (`b < query_end / compress_ratio`),
//!   and executes block-sparse GQA over those blocks plus the incomplete
//!   trailing block `[(query_end / compress_ratio) * compress_ratio .. query_end)`.

use std::cmp::Ordering;
use std::fmt;

use metal::kv_pool::KvFormat;
use metal::nn::gated_hc::{
    encode_block_indexer_q_f32_rmsnorm_mrope_bf16, encode_block_indexer_q_rmsnorm_mrope_bf16,
    encode_block_indexer_score_bf16, encode_block_pool_rmsnorm_mrope_bf16, BlockIndexerQPrepShape,
    BlockPoolRmsNormMropeShape,
};
use metal::nn::{
    build_interleaved_mrope_selector, encode_block_indexer_score, encode_block_indexer_topk,
    encode_block_pool_mean, encode_block_sparse_gqa, encode_block_sparse_gqa_direct,
    encode_block_sparse_gqa_tree_buf_direct, encode_block_sparse_gqa_tree_direct,
    encode_grouped_rmsnorm, encode_mrope_k, encode_mrope_q, BlockIndexerScoreShape,
    BlockIndexerTopkShape, BlockPoolMeanShape, BlockSparseGqaDirectShape, BlockSparseGqaShape,
    Buffer, Encoder, F32Act, GpuError, GroupedRmsNormShape, MropeError, MropeShape, RawBf16Act,
    BLOCK_INDEXER_SCORE_KERNEL, BLOCK_INDEXER_TOPK_KERNEL, BLOCK_POOL_MEAN_KERNEL,
    BLOCK_SPARSE_GQA_KERNEL, BLOCK_SPARSE_GQA_SPLIT_BF16_KERNEL,
    BLOCK_SPARSE_GQA_SPLIT_COMBINE_KERNEL, BLOCK_SPARSE_GQA_SPLIT_FP32_KERNEL,
    BLOCK_SPARSE_GQA_SPLIT_INT8_KERNEL, BLOCK_SPARSE_GQA_TREE_SPLIT_BF16_KERNEL,
    BLOCK_SPARSE_GQA_TREE_SPLIT_FP32_KERNEL, BLOCK_SPARSE_GQA_TREE_SPLIT_INT8_KERNEL,
    BLOCK_SPARSE_TENSOR_KERNELS, GROUPED_RMSNORM_KERNEL, MROPE_K_KERNEL, MROPE_Q_KERNEL,
};

use crate::config::Qwen4TextConfig;
use crate::hc::{grouped_rmsnorm_zero_centered_cpu, matmul_nt_cpu, HcError};
use crate::weights::{bf16_to_f32, f32_to_bf16_rne};

pub const QSA_STATE_MAGIC: [u8; 4] = *b"Q4QS";
const QSA_STATE_VERSION: u32 = 1;
pub const QSA_BF16_STATE_MAGIC: [u8; 4] = *b"Q4QB";
const QSA_BF16_STATE_VERSION: u32 = 1;

/// Errors produced by QSA indexer validation, CPU reference, state codec, or
/// Metal GPU encoding.
#[derive(Debug)]
pub enum QsaError {
    /// Invalid QSA configuration or mismatched slice/buffer shape.
    InvalidShape {
        context: &'static str,
        detail: String,
    },
    /// Malformed serialized indexer state.
    InvalidState(String),
    /// Underlying hyper-connection/norm error.
    Hc(HcError),
    /// Underlying MRoPE error.
    Mrope(MropeError),
    /// Underlying Metal GPU error.
    Gpu(GpuError),
}

impl fmt::Display for QsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape { context, detail } => {
                write!(f, "QSA shape error in {context}: {detail}")
            }
            Self::InvalidState(detail) => write!(f, "QSA state error: {detail}"),
            Self::Hc(err) => write!(f, "QSA norm error: {err}"),
            Self::Mrope(err) => write!(f, "QSA MRoPE error: {err}"),
            Self::Gpu(err) => write!(f, "QSA GPU error: {err}"),
        }
    }
}

impl std::error::Error for QsaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidShape { .. } | Self::InvalidState(_) => None,
            Self::Hc(err) => Some(err),
            Self::Mrope(err) => Some(err),
            Self::Gpu(err) => Some(err),
        }
    }
}

impl From<HcError> for QsaError {
    fn from(err: HcError) -> Self {
        Self::Hc(err)
    }
}

impl From<MropeError> for QsaError {
    fn from(err: MropeError) -> Self {
        Self::Mrope(err)
    }
}

impl From<GpuError> for QsaError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

/// Geometry and rotary parameters for a QSA block indexer.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaIndexerConfig {
    pub num_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub compress_ratio: usize,
    pub token_budget: usize,
    pub rotary_dim: usize,
    pub mrope_section: [u32; 3],
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
}

impl QsaIndexerConfig {
    /// Extract QSA indexer geometry from [`Qwen4TextConfig`].
    pub fn from_text_config(config: &Qwen4TextConfig) -> Result<Self, QsaError> {
        let rotary_dim = config
            .rope_parameters
            .rotary_dim(config.head_dim)
            .map_err(|err| QsaError::InvalidShape {
                context: "QsaIndexerConfig::from_text_config",
                detail: err.to_string(),
            })?;
        let cfg = Self {
            num_heads: config.indexer_num_heads,
            kv_heads: config.indexer_kv_heads,
            head_dim: config.indexer_head_dim,
            compress_ratio: config.indexer_compress_ratio,
            token_budget: config.indexer_budget,
            rotary_dim,
            mrope_section: [
                config.rope_parameters.mrope_section[0] as u32,
                config.rope_parameters.mrope_section[1] as u32,
                config.rope_parameters.mrope_section[2] as u32,
            ],
            rope_theta: config.rope_parameters.rope_theta,
            rms_norm_eps: config.rms_norm_eps,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Number of compressed blocks selected when sparse mode is active.
    pub const fn block_topk(&self) -> usize {
        self.token_budget / self.compress_ratio
    }

    /// Validate all indexer geometry invariants.
    pub fn validate(&self) -> Result<(), QsaError> {
        if self.num_heads == 0
            || self.kv_heads != 1
            || self.head_dim == 0
            || self.compress_ratio == 0
            || self.token_budget == 0
            || !self.token_budget.is_multiple_of(self.compress_ratio)
        {
            return Err(QsaError::InvalidShape {
                context: "QsaIndexerConfig::validate",
                detail: format!(
                    "invalid indexer geometry: num_heads={}, kv_heads={}, head_dim={}, compress_ratio={}, token_budget={}",
                    self.num_heads,
                    self.kv_heads,
                    self.head_dim,
                    self.compress_ratio,
                    self.token_budget
                ),
            });
        }
        if self.rotary_dim == 0
            || !self.rotary_dim.is_multiple_of(2)
            || self.rotary_dim > self.head_dim
        {
            return Err(QsaError::InvalidShape {
                context: "QsaIndexerConfig::validate",
                detail: format!(
                    "rotary_dim ({}) must be even, positive, and <= head_dim ({})",
                    self.rotary_dim, self.head_dim
                ),
            });
        }
        let section_sum = u64::from(self.mrope_section[0])
            + u64::from(self.mrope_section[1])
            + u64::from(self.mrope_section[2]);
        if section_sum != (self.rotary_dim / 2) as u64 {
            return Err(QsaError::InvalidShape {
                context: "QsaIndexerConfig::validate",
                detail: format!(
                    "mrope_section {:?} sums to {section_sum}, expected rotary_dim / 2 = {}",
                    self.mrope_section,
                    self.rotary_dim / 2
                ),
            });
        }
        Ok(())
    }
}

/// Apply split-half partial 3D interleaved MRoPE to `[tokens, num_heads, head_dim]`,
/// matching `crates/metal/kernels/nn_mrope.metal` (`mrope_q` / `mrope_k`).
#[allow(clippy::too_many_arguments)]
pub fn apply_interleaved_mrope_cpu(
    x: &[f32],
    positions: &[[i32; 3]],
    tokens: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    mrope_section: [u32; 3],
    rope_theta: f64,
) -> Result<Vec<f32>, QsaError> {
    if x.len() != tokens * num_heads * head_dim {
        return Err(QsaError::InvalidShape {
            context: "apply_interleaved_mrope_cpu.x",
            detail: format!(
                "expected {} elements, got {}",
                tokens * num_heads * head_dim,
                x.len()
            ),
        });
    }
    if positions.len() != tokens {
        return Err(QsaError::InvalidShape {
            context: "apply_interleaved_mrope_cpu.positions",
            detail: format!("expected {tokens} position rows, got {}", positions.len()),
        });
    }
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
        return Err(QsaError::InvalidShape {
            context: "apply_interleaved_mrope_cpu.rotary_dim",
            detail: format!(
                "rotary_dim ({rotary_dim}) must be positive, even, and <= head_dim ({head_dim})"
            ),
        });
    }
    let selector = build_interleaved_mrope_selector(mrope_section, rotary_dim)?;
    let rot_half = rotary_dim / 2;
    let mut out = x.to_vec();

    for (t, pos) in positions.iter().enumerate() {
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for i in 0..rot_half {
                let axis = usize::from(selector[i]);
                let coord = f64::from(pos[axis]);
                let freq = coord * rope_theta.powf(-2.0 * (i as f64) / (rotary_dim as f64));
                let (sin_f, cos_f) = freq.sin_cos();
                let x0 = f64::from(x[base + i]);
                let x1 = f64::from(x[base + i + rot_half]);
                out[base + i] = (x0 * cos_f - x1 * sin_f) as f32;
                out[base + i + rot_half] = (x0 * sin_f + x1 * cos_f) as f32;
            }
        }
    }
    Ok(out)
}

/// CPU FP32 weights for one QSA indexer (`q_layernorm` and `k_layernorm` are
/// raw zero-centered checkpoint weights; `1 + w` is applied during forward).
#[derive(Debug, Clone)]
pub struct QsaIndexerCpuWeights {
    pub config: QsaIndexerConfig,
    pub hidden_size: usize,
    /// `[ (num_heads + 1) * head_dim, hidden_size ]`
    pub index_qk_proj: Vec<f32>,
    /// Zero-centered `[head_dim]`
    pub q_layernorm: Vec<f32>,
    /// Zero-centered `[head_dim]`
    pub k_layernorm: Vec<f32>,
}

impl QsaIndexerCpuWeights {
    pub fn validate(&self) -> Result<(), QsaError> {
        self.config.validate()?;
        let out_features = (self.config.num_heads + self.config.kv_heads) * self.config.head_dim;
        if self.index_qk_proj.len() != out_features * self.hidden_size {
            return Err(QsaError::InvalidShape {
                context: "qsa.index_qk_proj",
                detail: format!(
                    "expected {}, got {}",
                    out_features * self.hidden_size,
                    self.index_qk_proj.len()
                ),
            });
        }
        if self.q_layernorm.len() != self.config.head_dim {
            return Err(QsaError::InvalidShape {
                context: "qsa.q_layernorm",
                detail: format!(
                    "expected {}, got {}",
                    self.config.head_dim,
                    self.q_layernorm.len()
                ),
            });
        }
        if self.k_layernorm.len() != self.config.head_dim {
            return Err(QsaError::InvalidShape {
                context: "qsa.k_layernorm",
                detail: format!(
                    "expected {}, got {}",
                    self.config.head_dim,
                    self.k_layernorm.len()
                ),
            });
        }
        Ok(())
    }
}

/// Incremental CPU state for one QSA layer's block indexer.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaIndexerState {
    pub head_dim: usize,
    pub compress_ratio: usize,
    /// Appended raw indexer keys `[token_count, head_dim]`.
    pub raw_keys: Vec<f32>,
    /// Appended 3D `(t, h, w)` positions `[token_count]`.
    pub positions: Vec<[i32; 3]>,
    /// Completed mean-pooled, normalized, MRoPE-rotated block keys
    /// `[complete_blocks, head_dim]`.
    pub pooled_keys: Vec<f32>,
}

/// Immutable snapshot of [`QsaIndexerState`].
#[derive(Debug, Clone, PartialEq)]
pub struct QsaIndexerSnapshot {
    pub head_dim: usize,
    pub compress_ratio: usize,
    pub raw_keys: Vec<f32>,
    pub positions: Vec<[i32; 3]>,
    pub pooled_keys: Vec<f32>,
}

impl QsaIndexerState {
    pub fn new(head_dim: usize, compress_ratio: usize) -> Result<Self, QsaError> {
        if head_dim == 0 || compress_ratio == 0 {
            return Err(QsaError::InvalidShape {
                context: "QsaIndexerState::new",
                detail: format!(
                    "head_dim ({head_dim}) and compress_ratio ({compress_ratio}) must be positive"
                ),
            });
        }
        Ok(Self {
            head_dim,
            compress_ratio,
            raw_keys: Vec::new(),
            positions: Vec::new(),
            pooled_keys: Vec::new(),
        })
    }

    /// Number of tokens currently recorded in the indexer history.
    pub fn token_count(&self) -> usize {
        self.positions.len()
    }

    /// Number of complete compressed blocks cached in `pooled_keys`.
    pub fn complete_blocks(&self) -> usize {
        self.pooled_keys.len() / self.head_dim
    }

    /// Clear all cached indexer keys and positions.
    pub fn reset(&mut self) {
        self.raw_keys.clear();
        self.positions.clear();
        self.pooled_keys.clear();
    }

    /// Capture an owned snapshot for prefix caching.
    pub fn snapshot(&self) -> QsaIndexerSnapshot {
        QsaIndexerSnapshot {
            head_dim: self.head_dim,
            compress_ratio: self.compress_ratio,
            raw_keys: self.raw_keys.clone(),
            positions: self.positions.clone(),
            pooled_keys: self.pooled_keys.clone(),
        }
    }

    /// Restore from a snapshot.
    pub fn restore(&mut self, snap: &QsaIndexerSnapshot) -> Result<(), QsaError> {
        if snap.head_dim != self.head_dim || snap.compress_ratio != self.compress_ratio {
            return Err(QsaError::InvalidState(
                "QSA snapshot geometry mismatch".to_owned(),
            ));
        }
        self.raw_keys = snap.raw_keys.clone();
        self.positions = snap.positions.clone();
        self.pooled_keys = snap.pooled_keys.clone();
        Ok(())
    }

    /// Serialize to a deterministic versioned byte buffer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let tok_count = self.token_count();
        let blk_count = self.complete_blocks();
        let mut out = Vec::with_capacity(
            24 + self.raw_keys.len() * 4 + tok_count * 12 + self.pooled_keys.len() * 4,
        );
        out.extend_from_slice(&QSA_STATE_MAGIC);
        out.extend_from_slice(&QSA_STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.head_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.compress_ratio as u32).to_le_bytes());
        out.extend_from_slice(&(tok_count as u32).to_le_bytes());
        out.extend_from_slice(&(blk_count as u32).to_le_bytes());
        for &v in &self.raw_keys {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for pos in &self.positions {
            for &coord in pos {
                out.extend_from_slice(&coord.to_le_bytes());
            }
        }
        for &v in &self.pooled_keys {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Deserialize from bytes produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, QsaError> {
        if bytes.len() < 24 {
            return Err(QsaError::InvalidState(format!(
                "QSA state buffer too short: {} bytes",
                bytes.len()
            )));
        }
        if bytes[0..4] != QSA_STATE_MAGIC {
            return Err(QsaError::InvalidState("invalid QSA state magic".to_owned()));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != QSA_STATE_VERSION {
            return Err(QsaError::InvalidState(format!(
                "unsupported QSA state version {version}"
            )));
        }
        let head_dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let compress_ratio = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let tok_count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let blk_count = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        if head_dim == 0 || compress_ratio == 0 || blk_count != tok_count / compress_ratio {
            return Err(QsaError::InvalidState(
                "inconsistent QSA state header dimensions".to_owned(),
            ));
        }

        let raw_elems = tok_count
            .checked_mul(head_dim)
            .ok_or_else(|| QsaError::InvalidState("QSA raw_keys overflow".to_owned()))?;
        let pooled_elems = blk_count
            .checked_mul(head_dim)
            .ok_or_else(|| QsaError::InvalidState("QSA pooled_keys overflow".to_owned()))?;
        let expected_len = 24usize
            .checked_add(raw_elems.saturating_mul(4))
            .and_then(|v| v.checked_add(tok_count.saturating_mul(12)))
            .and_then(|v| v.checked_add(pooled_elems.saturating_mul(4)))
            .ok_or_else(|| QsaError::InvalidState("QSA byte length overflow".to_owned()))?;
        if bytes.len() != expected_len {
            return Err(QsaError::InvalidState(format!(
                "QSA state byte count mismatch: expected {expected_len}, got {}",
                bytes.len()
            )));
        }

        let mut offset = 24;
        let mut raw_keys = Vec::with_capacity(raw_elems);
        for _ in 0..raw_elems {
            raw_keys.push(f32::from_le_bytes(
                bytes[offset..offset + 4].try_into().unwrap(),
            ));
            offset += 4;
        }
        let mut positions = Vec::with_capacity(tok_count);
        for _ in 0..tok_count {
            let t = i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            let h = i32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap());
            let w = i32::from_le_bytes(bytes[offset + 8..offset + 12].try_into().unwrap());
            positions.push([t, h, w]);
            offset += 12;
        }
        let mut pooled_keys = Vec::with_capacity(pooled_elems);
        for _ in 0..pooled_elems {
            pooled_keys.push(f32::from_le_bytes(
                bytes[offset..offset + 4].try_into().unwrap(),
            ));
            offset += 4;
        }

        Ok(Self {
            head_dim,
            compress_ratio,
            raw_keys,
            positions,
            pooled_keys,
        })
    }
}

/// Block selection returned by the QSA indexer for a batch of `tokens` queries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaSelection {
    pub tokens: usize,
    pub block_topk: usize,
    pub compress_ratio: usize,
    /// Selected compressed block IDs `[tokens, block_topk]`; `-1` marks unused slots.
    pub block_indices: Vec<i32>,
    /// Exclusive causal key upper bound `past_len + t + 1` per query `[tokens]`.
    pub query_ends: Vec<i32>,
    /// Number of complete causal blocks visible to each query `[tokens]`.
    pub complete_counts: Vec<usize>,
    /// `true` iff at least one query exceeds `block_topk` complete blocks and
    /// therefore drops lower-scoring compressed blocks.
    pub use_sparse: bool,
}

/// Select top-`block_topk` causal blocks per query from an FP32 score matrix
/// `[tokens, num_blocks]`.
///
/// Queries with `complete_blocks <= block_topk` deterministically select all
/// complete blocks `0..complete_blocks` (dense fallback), padded with `-1`.
pub fn select_topk_blocks_from_scores(
    scores: &[f32],
    tokens: usize,
    num_blocks: usize,
    block_topk: usize,
    compress_ratio: usize,
    query_offset: usize,
) -> Result<QsaSelection, QsaError> {
    if scores.len() != tokens * num_blocks {
        return Err(QsaError::InvalidShape {
            context: "select_topk_blocks_from_scores",
            detail: format!(
                "expected {} score elements, got {}",
                tokens * num_blocks,
                scores.len()
            ),
        });
    }
    let mut block_indices = vec![-1i32; tokens * block_topk];
    let mut query_ends = Vec::with_capacity(tokens);
    let mut complete_counts = Vec::with_capacity(tokens);
    let mut use_sparse = false;

    for t in 0..tokens {
        let query_end = query_offset + t + 1;
        let complete = query_end / compress_ratio;
        query_ends.push(query_end as i32);
        complete_counts.push(complete);

        let dst = &mut block_indices[t * block_topk..(t + 1) * block_topk];
        if complete <= block_topk {
            for (slot, blk) in dst.iter_mut().take(complete).enumerate() {
                *blk = slot as i32;
            }
        } else {
            use_sparse = true;
            let row = &scores[t * num_blocks..(t + 1) * num_blocks];
            let mut ranked: Vec<(usize, f32)> =
                (0..complete.min(num_blocks)).map(|b| (b, row[b])).collect();
            ranked.sort_by(|&(ia, sa), &(ib, sb)| sb.total_cmp(&sa).then_with(|| ia.cmp(&ib)));
            let mut winners: Vec<i32> = ranked
                .into_iter()
                .take(block_topk)
                .map(|(b, _)| b as i32)
                .collect();
            winners.sort_unstable();
            for (slot, blk) in winners.into_iter().enumerate() {
                dst[slot] = blk;
            }
        }
    }

    Ok(QsaSelection {
        tokens,
        block_topk,
        compress_ratio,
        block_indices,
        query_ends,
        complete_counts,
        use_sparse,
    })
}

/// CPU FP32 reference for the QSA block indexer:
/// projects `hidden_states [tokens, hidden_size]`, updates `state`, pools newly
/// completed blocks, scores causal blocks in FP32, and returns [`QsaSelection`].
pub fn qsa_indexer_select_cpu(
    weights: &QsaIndexerCpuWeights,
    hidden_states: &[f32],
    positions: &[[i32; 3]],
    state: &mut QsaIndexerState,
) -> Result<QsaSelection, QsaError> {
    weights.validate()?;
    let cfg = &weights.config;
    let tokens = positions.len();
    if tokens == 0 {
        return Err(QsaError::InvalidShape {
            context: "qsa_indexer_select_cpu",
            detail: "tokens must be non-zero".to_owned(),
        });
    }
    if hidden_states.len() != tokens * weights.hidden_size {
        return Err(QsaError::InvalidShape {
            context: "qsa_indexer_select_cpu.hidden_states",
            detail: format!(
                "expected {}, got {}",
                tokens * weights.hidden_size,
                hidden_states.len()
            ),
        });
    }
    if state.head_dim != cfg.head_dim || state.compress_ratio != cfg.compress_ratio {
        return Err(QsaError::InvalidShape {
            context: "qsa_indexer_select_cpu.state",
            detail: "indexer state geometry does not match config".to_owned(),
        });
    }

    let past_len = state.token_count();
    let total_heads = cfg.num_heads + cfg.kv_heads;
    let qk = matmul_nt_cpu(
        hidden_states,
        &weights.index_qk_proj,
        tokens,
        total_heads * cfg.head_dim,
        weights.hidden_size,
    );

    // Split `q_idx [tokens, num_heads, head_dim]` and `k_raw [tokens, head_dim]`.
    let mut q_idx = vec![0.0f32; tokens * cfg.num_heads * cfg.head_dim];
    let mut k_raw_new = vec![0.0f32; tokens * cfg.head_dim];
    for t in 0..tokens {
        let src = &qk[t * total_heads * cfg.head_dim..(t + 1) * total_heads * cfg.head_dim];
        let q_bytes = cfg.num_heads * cfg.head_dim;
        q_idx[t * q_bytes..(t + 1) * q_bytes].copy_from_slice(&src[..q_bytes]);
        k_raw_new[t * cfg.head_dim..(t + 1) * cfg.head_dim].copy_from_slice(&src[q_bytes..]);
    }

    // Append raw keys and positions to state.
    state.raw_keys.extend_from_slice(&k_raw_new);
    state.positions.extend_from_slice(positions);

    let total_tokens = state.token_count();
    let old_blocks = state.complete_blocks();
    let new_total_blocks = total_tokens / cfg.compress_ratio;

    // Pool any newly completed 4-token blocks: mean -> k_layernorm -> MRoPE(pos[b*R]).
    if new_total_blocks > old_blocks {
        let new_blocks = new_total_blocks - old_blocks;
        let mut pooled_raw = vec![0.0f32; new_blocks * cfg.head_dim];
        let mut block_positions = Vec::with_capacity(new_blocks);
        let inv_ratio = 1.0f64 / (cfg.compress_ratio as f64);

        for (local_b, abs_b) in (old_blocks..new_total_blocks).enumerate() {
            let start_tok = abs_b * cfg.compress_ratio;
            block_positions.push(state.positions[start_tok]);
            for d in 0..cfg.head_dim {
                let mut sum = 0.0f64;
                for off in 0..cfg.compress_ratio {
                    sum += f64::from(state.raw_keys[(start_tok + off) * cfg.head_dim + d]);
                }
                pooled_raw[local_b * cfg.head_dim + d] = (sum * inv_ratio) as f32;
            }
        }

        let pooled_normed = grouped_rmsnorm_zero_centered_cpu(
            &pooled_raw,
            &weights.k_layernorm,
            new_blocks,
            1,
            cfg.head_dim,
            cfg.rms_norm_eps,
        )?;
        let pooled_rot = apply_interleaved_mrope_cpu(
            &pooled_normed,
            &block_positions,
            new_blocks,
            1,
            cfg.head_dim,
            cfg.rotary_dim,
            cfg.mrope_section,
            cfg.rope_theta,
        )?;
        state.pooled_keys.extend_from_slice(&pooled_rot);
    }

    // Fast path: if every query in this batch has complete_blocks <= block_topk,
    // skip scoring and return dense block selection directly.
    let max_query_end = past_len + tokens;
    let block_topk = cfg.block_topk();
    if max_query_end / cfg.compress_ratio <= block_topk {
        return select_topk_blocks_from_scores(
            &vec![0.0f32; tokens * new_total_blocks],
            tokens,
            new_total_blocks,
            block_topk,
            cfg.compress_ratio,
            past_len,
        );
    }

    // Normalize q_idx (per-head zero-centered q_layernorm) and rotate with MRoPE.
    let mut q_norm_weight_tiled = Vec::with_capacity(cfg.num_heads * cfg.head_dim);
    for _ in 0..cfg.num_heads {
        q_norm_weight_tiled.extend_from_slice(&weights.q_layernorm);
    }
    let q_normed = grouped_rmsnorm_zero_centered_cpu(
        &q_idx,
        &q_norm_weight_tiled,
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        cfg.rms_norm_eps,
    )?;
    let q_rot = apply_interleaved_mrope_cpu(
        &q_normed,
        positions,
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        cfg.rotary_dim,
        cfg.mrope_section,
        cfg.rope_theta,
    )?;

    // Score blocks in FP32: sum_h max(dot(q[t, h], pooled_k[b]), 0) / sqrt(head_dim).
    let inv_sqrt_dim = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let mut scores = vec![f32::NEG_INFINITY; tokens * new_total_blocks];
    for t in 0..tokens {
        let complete = (past_len + t + 1) / cfg.compress_ratio;
        for b in 0..complete.min(new_total_blocks) {
            let k_row = &state.pooled_keys[b * cfg.head_dim..(b + 1) * cfg.head_dim];
            let mut total = 0.0f32;
            for h in 0..cfg.num_heads {
                let q_row = &q_rot[(t * cfg.num_heads + h) * cfg.head_dim
                    ..(t * cfg.num_heads + h + 1) * cfg.head_dim];
                let mut dot = 0.0f32;
                for d in 0..cfg.head_dim {
                    dot = q_row[d].mul_add(k_row[d], dot);
                }
                if dot > 0.0 {
                    total += dot;
                }
            }
            scores[t * new_total_blocks + b] = total * inv_sqrt_dim;
        }
    }

    select_topk_blocks_from_scores(
        &scores,
        tokens,
        new_total_blocks,
        block_topk,
        cfg.compress_ratio,
        past_len,
    )
}

/// Incremental BF16 state (`2 B/elem` raw and pooled keys) for one QSA layer's
/// block indexer, matching the GPU [`RawBf16Act`] indexer pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaIndexerBf16State {
    pub head_dim: usize,
    pub compress_ratio: usize,
    /// Appended raw BF16 indexer keys `[token_count, head_dim]`.
    pub raw_keys: Vec<u16>,
    /// Appended 3D `(t, h, w)` positions `[token_count]`.
    pub positions: Vec<[i32; 3]>,
    /// Completed mean-pooled, normalized, MRoPE-rotated BF16 block keys
    /// `[complete_blocks, head_dim]`.
    pub pooled_keys: Vec<u16>,
}

/// Immutable snapshot of [`QsaIndexerBf16State`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaIndexerBf16Snapshot {
    pub head_dim: usize,
    pub compress_ratio: usize,
    pub raw_keys: Vec<u16>,
    pub positions: Vec<[i32; 3]>,
    pub pooled_keys: Vec<u16>,
}

impl QsaIndexerBf16State {
    pub fn new(head_dim: usize, compress_ratio: usize) -> Result<Self, QsaError> {
        if head_dim == 0 || compress_ratio == 0 {
            return Err(QsaError::InvalidShape {
                context: "QsaIndexerBf16State::new",
                detail: format!(
                    "head_dim ({head_dim}) and compress_ratio ({compress_ratio}) must be positive"
                ),
            });
        }
        Ok(Self {
            head_dim,
            compress_ratio,
            raw_keys: Vec::new(),
            positions: Vec::new(),
            pooled_keys: Vec::new(),
        })
    }

    pub fn token_count(&self) -> usize {
        self.positions.len()
    }

    pub fn complete_blocks(&self) -> usize {
        self.pooled_keys.len() / self.head_dim
    }

    pub fn reset(&mut self) {
        self.raw_keys.clear();
        self.positions.clear();
        self.pooled_keys.clear();
    }

    pub fn snapshot(&self) -> QsaIndexerBf16Snapshot {
        QsaIndexerBf16Snapshot {
            head_dim: self.head_dim,
            compress_ratio: self.compress_ratio,
            raw_keys: self.raw_keys.clone(),
            positions: self.positions.clone(),
            pooled_keys: self.pooled_keys.clone(),
        }
    }

    pub fn restore(&mut self, snap: &QsaIndexerBf16Snapshot) -> Result<(), QsaError> {
        if snap.head_dim != self.head_dim || snap.compress_ratio != self.compress_ratio {
            return Err(QsaError::InvalidState(
                "QSA BF16 snapshot geometry mismatch".to_owned(),
            ));
        }
        self.raw_keys = snap.raw_keys.clone();
        self.positions = snap.positions.clone();
        self.pooled_keys = snap.pooled_keys.clone();
        Ok(())
    }

    /// Serialize to a deterministic versioned byte buffer (`2 B` per BF16 key element).
    pub fn to_bytes(&self) -> Vec<u8> {
        let tok_count = self.token_count();
        let blk_count = self.complete_blocks();
        let mut out = Vec::with_capacity(
            24 + self.raw_keys.len() * 2 + tok_count * 12 + self.pooled_keys.len() * 2,
        );
        out.extend_from_slice(&QSA_BF16_STATE_MAGIC);
        out.extend_from_slice(&QSA_BF16_STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.head_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.compress_ratio as u32).to_le_bytes());
        out.extend_from_slice(&(tok_count as u32).to_le_bytes());
        out.extend_from_slice(&(blk_count as u32).to_le_bytes());
        for &v in &self.raw_keys {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for pos in &self.positions {
            for &coord in pos {
                out.extend_from_slice(&coord.to_le_bytes());
            }
        }
        for &v in &self.pooled_keys {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Deserialize from bytes produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, QsaError> {
        if bytes.len() < 24 {
            return Err(QsaError::InvalidState(format!(
                "QSA BF16 state buffer too short: {} bytes",
                bytes.len()
            )));
        }
        if bytes[0..4] != QSA_BF16_STATE_MAGIC {
            return Err(QsaError::InvalidState(
                "invalid QSA BF16 state magic".to_owned(),
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != QSA_BF16_STATE_VERSION {
            return Err(QsaError::InvalidState(format!(
                "unsupported QSA BF16 state version {version}"
            )));
        }
        let head_dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let compress_ratio = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let tok_count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let blk_count = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        if head_dim == 0 || compress_ratio == 0 || blk_count != tok_count / compress_ratio {
            return Err(QsaError::InvalidState(
                "inconsistent QSA BF16 state header dimensions".to_owned(),
            ));
        }

        let raw_elems = tok_count
            .checked_mul(head_dim)
            .ok_or_else(|| QsaError::InvalidState("QSA BF16 raw_keys overflow".to_owned()))?;
        let pooled_elems = blk_count
            .checked_mul(head_dim)
            .ok_or_else(|| QsaError::InvalidState("QSA BF16 pooled_keys overflow".to_owned()))?;
        let expected_len = 24usize
            .checked_add(raw_elems.saturating_mul(2))
            .and_then(|v| v.checked_add(tok_count.saturating_mul(12)))
            .and_then(|v| v.checked_add(pooled_elems.saturating_mul(2)))
            .ok_or_else(|| QsaError::InvalidState("QSA BF16 byte length overflow".to_owned()))?;
        if bytes.len() != expected_len {
            return Err(QsaError::InvalidState(format!(
                "QSA BF16 state byte count mismatch: expected {expected_len}, got {}",
                bytes.len()
            )));
        }

        let mut offset = 24;
        let mut raw_keys = Vec::with_capacity(raw_elems);
        for _ in 0..raw_elems {
            raw_keys.push(u16::from_le_bytes(
                bytes[offset..offset + 2].try_into().unwrap(),
            ));
            offset += 2;
        }
        let mut positions = Vec::with_capacity(tok_count);
        for _ in 0..tok_count {
            let t = i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            let h = i32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap());
            let w = i32::from_le_bytes(bytes[offset + 8..offset + 12].try_into().unwrap());
            positions.push([t, h, w]);
            offset += 12;
        }
        let mut pooled_keys = Vec::with_capacity(pooled_elems);
        for _ in 0..pooled_elems {
            pooled_keys.push(u16::from_le_bytes(
                bytes[offset..offset + 2].try_into().unwrap(),
            ));
            offset += 2;
        }

        Ok(Self {
            head_dim,
            compress_ratio,
            raw_keys,
            positions,
            pooled_keys,
        })
    }
}

/// CPU reference for the BF16 QSA block indexer pipeline:
/// stores raw and pooled block keys in BF16 (RNE), performs FP64/FP32 mean-pooling +
/// zero-centered RMSNorm + interleaved 3D MRoPE, quantizes rotated queries to BF16,
/// and scores causal blocks in FP64/FP32.
pub fn qsa_indexer_select_bf16_cpu(
    weights: &QsaIndexerCpuWeights,
    hidden_states: &[f32],
    positions: &[[i32; 3]],
    state: &mut QsaIndexerBf16State,
) -> Result<QsaSelection, QsaError> {
    weights.validate()?;
    let cfg = &weights.config;
    let tokens = positions.len();
    if tokens == 0 {
        return Err(QsaError::InvalidShape {
            context: "qsa_indexer_select_bf16_cpu",
            detail: "tokens must be non-zero".to_owned(),
        });
    }
    if hidden_states.len() != tokens * weights.hidden_size {
        return Err(QsaError::InvalidShape {
            context: "qsa_indexer_select_bf16_cpu.hidden_states",
            detail: format!(
                "expected {}, got {}",
                tokens * weights.hidden_size,
                hidden_states.len()
            ),
        });
    }
    if state.head_dim != cfg.head_dim || state.compress_ratio != cfg.compress_ratio {
        return Err(QsaError::InvalidShape {
            context: "qsa_indexer_select_bf16_cpu.state",
            detail: "BF16 indexer state geometry does not match config".to_owned(),
        });
    }

    let past_len = state.token_count();
    let total_heads = cfg.num_heads + cfg.kv_heads;
    let qk = matmul_nt_cpu(
        hidden_states,
        &weights.index_qk_proj,
        tokens,
        total_heads * cfg.head_dim,
        weights.hidden_size,
    );

    let q_elems_per_tok = cfg.num_heads * cfg.head_dim;
    let mut q_idx = vec![0.0f32; tokens * q_elems_per_tok];
    state.raw_keys.reserve(tokens * cfg.head_dim);
    for t in 0..tokens {
        let src = &qk[t * total_heads * cfg.head_dim..(t + 1) * total_heads * cfg.head_dim];
        for (dst, &v) in q_idx[t * q_elems_per_tok..(t + 1) * q_elems_per_tok]
            .iter_mut()
            .zip(&src[..q_elems_per_tok])
        {
            *dst = bf16_to_f32(f32_to_bf16_rne(v));
        }
        for &v in &src[q_elems_per_tok..] {
            state.raw_keys.push(f32_to_bf16_rne(v));
        }
    }
    state.positions.extend_from_slice(positions);

    let total_tokens = state.token_count();
    let old_blocks = state.complete_blocks();
    let new_total_blocks = total_tokens / cfg.compress_ratio;

    if new_total_blocks > old_blocks {
        let new_blocks = new_total_blocks - old_blocks;
        let mut pooled_raw = vec![0.0f32; new_blocks * cfg.head_dim];
        let mut block_positions = Vec::with_capacity(new_blocks);
        let inv_ratio = 1.0f64 / (cfg.compress_ratio as f64);

        for (local_b, abs_b) in (old_blocks..new_total_blocks).enumerate() {
            let start_tok = abs_b * cfg.compress_ratio;
            block_positions.push(state.positions[start_tok]);
            for d in 0..cfg.head_dim {
                let mut sum = 0.0f64;
                for off in 0..cfg.compress_ratio {
                    sum += f64::from(bf16_to_f32(
                        state.raw_keys[(start_tok + off) * cfg.head_dim + d],
                    ));
                }
                pooled_raw[local_b * cfg.head_dim + d] = (sum * inv_ratio) as f32;
            }
        }

        let pooled_normed = grouped_rmsnorm_zero_centered_cpu(
            &pooled_raw,
            &weights.k_layernorm,
            new_blocks,
            1,
            cfg.head_dim,
            cfg.rms_norm_eps,
        )?;
        let pooled_rot = apply_interleaved_mrope_cpu(
            &pooled_normed,
            &block_positions,
            new_blocks,
            1,
            cfg.head_dim,
            cfg.rotary_dim,
            cfg.mrope_section,
            cfg.rope_theta,
        )?;
        state
            .pooled_keys
            .extend(pooled_rot.into_iter().map(f32_to_bf16_rne));
    }

    let max_query_end = past_len + tokens;
    let block_topk = cfg.block_topk();
    if max_query_end / cfg.compress_ratio <= block_topk {
        return select_topk_blocks_from_scores(
            &vec![0.0f32; tokens * new_total_blocks],
            tokens,
            new_total_blocks,
            block_topk,
            cfg.compress_ratio,
            past_len,
        );
    }

    let mut q_norm_weight_tiled = Vec::with_capacity(cfg.num_heads * cfg.head_dim);
    for _ in 0..cfg.num_heads {
        q_norm_weight_tiled.extend_from_slice(&weights.q_layernorm);
    }
    let q_normed = grouped_rmsnorm_zero_centered_cpu(
        &q_idx,
        &q_norm_weight_tiled,
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        cfg.rms_norm_eps,
    )?;
    let q_rot_f32 = apply_interleaved_mrope_cpu(
        &q_normed,
        positions,
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        cfg.rotary_dim,
        cfg.mrope_section,
        cfg.rope_theta,
    )?;
    let q_rot_bf16: Vec<f32> = q_rot_f32
        .into_iter()
        .map(|v| bf16_to_f32(f32_to_bf16_rne(v)))
        .collect();

    let inv_sqrt_dim = 1.0f64 / (cfg.head_dim as f64).sqrt();
    let mut scores = vec![f32::NEG_INFINITY; tokens * new_total_blocks];
    for t in 0..tokens {
        let complete = (past_len + t + 1) / cfg.compress_ratio;
        for b in 0..complete.min(new_total_blocks) {
            let k_row = &state.pooled_keys[b * cfg.head_dim..(b + 1) * cfg.head_dim];
            let mut total = 0.0f64;
            for h in 0..cfg.num_heads {
                let q_row = &q_rot_bf16[(t * cfg.num_heads + h) * cfg.head_dim
                    ..(t * cfg.num_heads + h + 1) * cfg.head_dim];
                let mut dot = 0.0f64;
                for d in 0..cfg.head_dim {
                    dot += f64::from(q_row[d]) * f64::from(bf16_to_f32(k_row[d]));
                }
                if dot > 0.0 {
                    total += dot;
                }
            }
            scores[t * new_total_blocks + b] = (total * inv_sqrt_dim) as f32;
        }
    }

    select_topk_blocks_from_scores(
        &scores,
        tokens,
        new_total_blocks,
        block_topk,
        cfg.compress_ratio,
        past_len,
    )
}

/// CPU FP64/FP32 reference for dense causal GQA attention:
/// `q [tokens, num_q_heads, head_dim]`, `k_cache/v_cache [cache_len, num_kv_heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn dense_causal_gqa_cpu(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    query_ends: &[i32],
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Vec<f32>, QsaError> {
    let tokens = query_ends.len();
    let kv_stride = num_kv_heads * head_dim;
    if q.len() != tokens * num_q_heads * head_dim {
        return Err(QsaError::InvalidShape {
            context: "dense_causal_gqa_cpu.q",
            detail: format!("unexpected q length {}", q.len()),
        });
    }
    if k_cache.len() != v_cache.len() || kv_stride == 0 || !k_cache.len().is_multiple_of(kv_stride)
    {
        return Err(QsaError::InvalidShape {
            context: "dense_causal_gqa_cpu.kv",
            detail: "k_cache/v_cache length mismatch".to_owned(),
        });
    }
    let cache_len = k_cache.len() / kv_stride;
    let gqa_factor = num_q_heads / num_kv_heads;
    let mut out = vec![0.0f32; tokens * num_q_heads * head_dim];

    for (t, &q_end_i) in query_ends.iter().enumerate() {
        let q_end = (q_end_i.max(0) as usize).min(cache_len);
        for qh in 0..num_q_heads {
            let kvh = qh / gqa_factor;
            let q_row =
                &q[(t * num_q_heads + qh) * head_dim..(t * num_q_heads + qh + 1) * head_dim];
            let mut max_s = f64::NEG_INFINITY;
            let mut logits = Vec::with_capacity(q_end);
            for pos in 0..q_end {
                let k_row = &k_cache
                    [pos * kv_stride + kvh * head_dim..pos * kv_stride + (kvh + 1) * head_dim];
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q_row[d]) * f64::from(k_row[d]);
                }
                let s = dot * f64::from(scale);
                if s > max_s {
                    max_s = s;
                }
                logits.push(s);
            }
            let mut sum_exp = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];
            for (pos, s) in logits.into_iter().enumerate() {
                let w = (s - max_s).exp();
                sum_exp += w;
                let v_row = &v_cache
                    [pos * kv_stride + kvh * head_dim..pos * kv_stride + (kvh + 1) * head_dim];
                for d in 0..head_dim {
                    acc[d] += w * f64::from(v_row[d]);
                }
            }
            let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let o_row =
                &mut out[(t * num_q_heads + qh) * head_dim..(t * num_q_heads + qh + 1) * head_dim];
            for d in 0..head_dim {
                o_row[d] = (acc[d] * inv) as f32;
            }
        }
    }
    Ok(out)
}

/// CPU FP64/FP32 reference for QSA block-sparse causal GQA over
/// `selection.block_indices` plus the incomplete causal trailing block
/// `[tail_start .. query_end)`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_block_sparse_gqa_cpu(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    selection: &QsaSelection,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Vec<f32>, QsaError> {
    let tokens = selection.tokens;
    let kv_stride = num_kv_heads * head_dim;
    if q.len() != tokens * num_q_heads * head_dim {
        return Err(QsaError::InvalidShape {
            context: "qsa_block_sparse_gqa_cpu.q",
            detail: format!("unexpected q length {}", q.len()),
        });
    }
    if k_cache.len() != v_cache.len() || kv_stride == 0 || !k_cache.len().is_multiple_of(kv_stride)
    {
        return Err(QsaError::InvalidShape {
            context: "qsa_block_sparse_gqa_cpu.kv",
            detail: "k_cache/v_cache length mismatch".to_owned(),
        });
    }
    let cache_len = k_cache.len() / kv_stride;
    let gqa_factor = num_q_heads / num_kv_heads;
    let block_size = selection.compress_ratio;
    let mut out = vec![0.0f32; tokens * num_q_heads * head_dim];

    for t in 0..tokens {
        let query_end = (selection.query_ends[t].max(0) as usize).min(cache_len);
        let tail_start = (query_end / block_size) * block_size;
        let tok_blocks =
            &selection.block_indices[t * selection.block_topk..(t + 1) * selection.block_topk];

        let mut attended_positions = Vec::new();
        for &blk in tok_blocks {
            if blk < 0 {
                continue;
            }
            let base = (blk as usize) * block_size;
            for off in 0..block_size {
                let pos = base + off;
                if pos < query_end {
                    attended_positions.push(pos);
                }
            }
        }
        for pos in tail_start..query_end {
            attended_positions.push(pos);
        }

        for qh in 0..num_q_heads {
            let kvh = qh / gqa_factor;
            let q_row =
                &q[(t * num_q_heads + qh) * head_dim..(t * num_q_heads + qh + 1) * head_dim];
            let mut max_s = f64::NEG_INFINITY;
            let mut logits = Vec::with_capacity(attended_positions.len());
            for &pos in &attended_positions {
                let k_row = &k_cache
                    [pos * kv_stride + kvh * head_dim..pos * kv_stride + (kvh + 1) * head_dim];
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q_row[d]) * f64::from(k_row[d]);
                }
                let s = dot * f64::from(scale);
                if s.total_cmp(&max_s) == Ordering::Greater {
                    max_s = s;
                }
                logits.push((pos, s));
            }
            let mut sum_exp = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];
            for (pos, s) in logits {
                let w = (s - max_s).exp();
                sum_exp += w;
                let v_row = &v_cache
                    [pos * kv_stride + kvh * head_dim..pos * kv_stride + (kvh + 1) * head_dim];
                for d in 0..head_dim {
                    acc[d] += w * f64::from(v_row[d]);
                }
            }
            let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let o_row =
                &mut out[(t * num_q_heads + qh) * head_dim..(t * num_q_heads + qh + 1) * head_dim];
            for d in 0..head_dim {
                o_row[d] = (acc[d] * inv) as f32;
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Metal GPU encoder helpers for QSA indexer & block-sparse GQA
// ---------------------------------------------------------------------------

/// Metal kernels required for QSA indexer pooling, norm, MRoPE, scoring,
/// zero-sync GPU top-K selection, and direct-KV block-sparse GQA (including
/// Apple10+ Metal 4 TensorOps variants, which `Device::open` skips on
/// non-TensorOps families).
pub fn required_qsa_kernels() -> Vec<&'static str> {
    let mut kernels = vec![
        GROUPED_RMSNORM_KERNEL,
        BLOCK_POOL_MEAN_KERNEL,
        BLOCK_INDEXER_SCORE_KERNEL,
        BLOCK_INDEXER_TOPK_KERNEL,
        BLOCK_SPARSE_GQA_KERNEL,
        BLOCK_SPARSE_GQA_SPLIT_FP32_KERNEL,
        BLOCK_SPARSE_GQA_SPLIT_BF16_KERNEL,
        BLOCK_SPARSE_GQA_SPLIT_INT8_KERNEL,
        BLOCK_SPARSE_GQA_TREE_SPLIT_FP32_KERNEL,
        BLOCK_SPARSE_GQA_TREE_SPLIT_BF16_KERNEL,
        BLOCK_SPARSE_GQA_TREE_SPLIT_INT8_KERNEL,
        BLOCK_SPARSE_GQA_SPLIT_COMBINE_KERNEL,
        MROPE_Q_KERNEL,
        MROPE_K_KERNEL,
    ];
    kernels.extend_from_slice(BLOCK_SPARSE_TENSOR_KERNELS);
    kernels
}

/// Encode fused BF16 mean-pooling + zero-centered `k_layernorm` (`1 + w`
/// pre-added) + interleaved 3D MRoPE (`block_pool_rmsnorm_mrope_bf16`) for newly
/// completed indexer blocks, reading BF16 [`RawBf16Act`] `raw_keys` and writing
/// rotated BF16 [`RawBf16Act`] `pooled_k_cache` at `dst_start_block` with zero
/// intermediate scratch buffers.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_pool_blocks_bf16_gpu(
    encoder: &Encoder<'_>,
    cfg: &QsaIndexerConfig,
    new_blocks: usize,
    raw_start_token: usize,
    dst_start_block: usize,
    raw_keys: &RawBf16Act,
    k_layernorm_one_centered: &Buffer,
    block_positions: &Buffer,
    mrope_selector: &Buffer,
    pooled_k_cache: &RawBf16Act,
) -> Result<(), QsaError> {
    if new_blocks == 0 {
        return Ok(());
    }
    let shape = BlockPoolRmsNormMropeShape::new(
        new_blocks,
        cfg.compress_ratio,
        cfg.head_dim,
        cfg.rotary_dim,
        raw_start_token,
        dst_start_block,
        dst_start_block,
        cfg.rms_norm_eps,
        cfg.rope_theta as f32,
    )?;
    encode_block_pool_rmsnorm_mrope_bf16(
        encoder,
        shape,
        raw_keys,
        k_layernorm_one_centered,
        block_positions,
        mrope_selector,
        pooled_k_cache,
    )?;
    Ok(())
}

/// Encode fused BF16 indexer query RMSNorm + interleaved 3D MRoPE + BF16->FP32
/// ReLU-summed block scoring over [`RawBf16Act`] `q_raw`, `q_rot_scratch`, and
/// `pooled_k_cache` (zero `q_norm_scratch` buffer).
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_indexer_score_bf16_gpu(
    encoder: &Encoder<'_>,
    cfg: &QsaIndexerConfig,
    tokens: usize,
    num_blocks: usize,
    query_offset: usize,
    q_raw: &RawBf16Act,
    q_layernorm_one_centered: &Buffer,
    tiled_norm_weight: bool,
    positions: &Buffer,
    mrope_selector: &Buffer,
    q_rot_scratch: &RawBf16Act,
    pooled_k_cache: &RawBf16Act,
    scores_out: &Buffer,
) -> Result<(), QsaError> {
    let prep_shape = BlockIndexerQPrepShape::new(
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        cfg.rotary_dim,
        query_offset,
        tiled_norm_weight,
        true,
        cfg.rms_norm_eps,
        cfg.rope_theta as f32,
    )?;
    encode_block_indexer_q_rmsnorm_mrope_bf16(
        encoder,
        prep_shape,
        q_raw,
        q_layernorm_one_centered,
        positions,
        mrope_selector,
        q_rot_scratch,
    )?;

    let score_shape = BlockIndexerScoreShape::new(
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        num_blocks,
        cfg.compress_ratio,
        query_offset,
    )?;
    encode_block_indexer_score_bf16(
        encoder,
        score_shape,
        q_rot_scratch,
        pooled_k_cache,
        scores_out,
    )?;
    Ok(())
}

/// Encode fused FP32->BF16 indexer query RMSNorm + interleaved 3D MRoPE +
/// BF16->FP32 ReLU-summed block scoring from [`F32Act`] `q_raw` and
/// [`RawBf16Act`] `pooled_k_cache` (zero `q_norm_scratch` buffer).
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_indexer_score_f32q_bf16_gpu(
    encoder: &Encoder<'_>,
    cfg: &QsaIndexerConfig,
    tokens: usize,
    num_blocks: usize,
    query_offset: usize,
    q_raw: &F32Act,
    q_layernorm_one_centered: &Buffer,
    tiled_norm_weight: bool,
    positions: &Buffer,
    mrope_selector: &Buffer,
    q_rot_scratch: &RawBf16Act,
    pooled_k_cache: &RawBf16Act,
    scores_out: &Buffer,
) -> Result<(), QsaError> {
    let prep_shape = BlockIndexerQPrepShape::new(
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        cfg.rotary_dim,
        query_offset,
        tiled_norm_weight,
        true,
        cfg.rms_norm_eps,
        cfg.rope_theta as f32,
    )?;
    encode_block_indexer_q_f32_rmsnorm_mrope_bf16(
        encoder,
        prep_shape,
        q_raw,
        q_layernorm_one_centered,
        positions,
        mrope_selector,
        q_rot_scratch,
    )?;

    let score_shape = BlockIndexerScoreShape::new(
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        num_blocks,
        cfg.compress_ratio,
        query_offset,
    )?;
    encode_block_indexer_score_bf16(
        encoder,
        score_shape,
        q_rot_scratch,
        pooled_k_cache,
        scores_out,
    )?;
    Ok(())
}

/// Encode BF16 indexer query MRoPE + BF16->FP32 block scoring for queries that
/// have already been normalized across a multi-lane batch (`[tokens, num_heads * head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_indexer_score_prenormed_bf16_gpu(
    encoder: &Encoder<'_>,
    cfg: &QsaIndexerConfig,
    tokens: usize,
    num_blocks: usize,
    query_offset: usize,
    q_norm: &RawBf16Act,
    positions: &Buffer,
    mrope_selector: &Buffer,
    q_rot_scratch: &RawBf16Act,
    pooled_k_cache: &RawBf16Act,
    scores_out: &Buffer,
) -> Result<(), QsaError> {
    let prep_shape = BlockIndexerQPrepShape::new(
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        cfg.rotary_dim,
        query_offset,
        false,
        false,
        cfg.rms_norm_eps,
        cfg.rope_theta as f32,
    )?;
    encode_block_indexer_q_rmsnorm_mrope_bf16(
        encoder,
        prep_shape,
        q_norm,
        q_norm.buf(),
        positions,
        mrope_selector,
        q_rot_scratch,
    )?;

    let score_shape = BlockIndexerScoreShape::new(
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        num_blocks,
        cfg.compress_ratio,
        query_offset,
    )?;
    encode_block_indexer_score_bf16(
        encoder,
        score_shape,
        q_rot_scratch,
        pooled_k_cache,
        scores_out,
    )?;
    Ok(())
}

/// Encode FP32->BF16 indexer query MRoPE + BF16->FP32 block scoring for FP32
/// queries that have already been normalized across a multi-lane batch
/// (`[tokens, num_heads * head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_indexer_score_prenormed_f32q_bf16_gpu(
    encoder: &Encoder<'_>,
    cfg: &QsaIndexerConfig,
    tokens: usize,
    num_blocks: usize,
    query_offset: usize,
    q_norm: &F32Act,
    positions: &Buffer,
    mrope_selector: &Buffer,
    q_rot_scratch: &RawBf16Act,
    pooled_k_cache: &RawBf16Act,
    scores_out: &Buffer,
) -> Result<(), QsaError> {
    let prep_shape = BlockIndexerQPrepShape::new(
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        cfg.rotary_dim,
        query_offset,
        false,
        false,
        cfg.rms_norm_eps,
        cfg.rope_theta as f32,
    )?;
    encode_block_indexer_q_f32_rmsnorm_mrope_bf16(
        encoder,
        prep_shape,
        q_norm,
        q_norm.buf(),
        positions,
        mrope_selector,
        q_rot_scratch,
    )?;

    let score_shape = BlockIndexerScoreShape::new(
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        num_blocks,
        cfg.compress_ratio,
        query_offset,
    )?;
    encode_block_indexer_score_bf16(
        encoder,
        score_shape,
        q_rot_scratch,
        pooled_k_cache,
        scores_out,
    )?;
    Ok(())
}

/// Encode mean-pooling + zero-centered `k_layernorm` (`1 + w` pre-added) +
/// interleaved 3D MRoPE for newly completed indexer blocks, appending rotated
/// block keys into `pooled_k_cache` starting at block `dst_start_block`.
///
/// Prefer [`encode_qsa_pool_blocks_bf16_gpu`] on Apple10+ Metal 4 devices to
/// eliminate intermediate FP32 scratch round-trips.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_pool_blocks_gpu(
    encoder: &Encoder<'_>,
    cfg: &QsaIndexerConfig,
    new_blocks: usize,
    raw_start_token: usize,
    dst_start_block: usize,
    max_pooled_blocks: usize,
    raw_keys: &Buffer,
    k_layernorm_one_centered: &Buffer,
    block_positions: &Buffer,
    mrope_selector: &Buffer,
    pooled_raw_scratch: &Buffer,
    pooled_norm_scratch: &Buffer,
    pooled_k_cache: &Buffer,
) -> Result<(), QsaError> {
    if new_blocks == 0 {
        return Ok(());
    }
    let pool_shape = BlockPoolMeanShape::new(
        new_blocks,
        cfg.compress_ratio,
        cfg.head_dim,
        raw_start_token,
        0,
    )?;
    encode_block_pool_mean(encoder, pool_shape, raw_keys, pooled_raw_scratch)?;

    let norm_shape = GroupedRmsNormShape::new(new_blocks, 1, cfg.head_dim, cfg.rms_norm_eps)?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        pooled_raw_scratch,
        k_layernorm_one_centered,
        pooled_norm_scratch,
    )?;

    let mrope_shape = MropeShape::new(
        new_blocks,
        1,
        1,
        cfg.head_dim,
        cfg.rotary_dim,
        dst_start_block,
        dst_start_block + new_blocks,
        max_pooled_blocks,
    )?;
    encode_mrope_k(
        encoder,
        mrope_shape,
        pooled_norm_scratch,
        block_positions,
        mrope_selector,
        pooled_k_cache,
    )?;
    Ok(())
}

/// Encode indexer query normalization (`q_layernorm_one_centered` tiled across
/// `num_heads`) + interleaved 3D MRoPE + FP32 ReLU-summed block scoring.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_indexer_score_gpu(
    encoder: &Encoder<'_>,
    cfg: &QsaIndexerConfig,
    tokens: usize,
    num_blocks: usize,
    query_offset: usize,
    positions_rows: usize,
    q_raw: &Buffer,
    q_layernorm_tiled_one_centered: &Buffer,
    positions: &Buffer,
    mrope_selector: &Buffer,
    q_norm_scratch: &Buffer,
    q_rot_scratch: &Buffer,
    pooled_k_cache: &Buffer,
    scores_out: &Buffer,
) -> Result<(), QsaError> {
    let norm_shape =
        GroupedRmsNormShape::new(tokens, cfg.num_heads, cfg.head_dim, cfg.rms_norm_eps)?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        q_raw,
        q_layernorm_tiled_one_centered,
        q_norm_scratch,
    )?;

    encode_qsa_indexer_score_prenormed_gpu(
        encoder,
        cfg,
        tokens,
        num_blocks,
        query_offset,
        positions_rows,
        q_norm_scratch,
        positions,
        mrope_selector,
        q_rot_scratch,
        pooled_k_cache,
        scores_out,
    )
}

/// GPU indexer query MRoPE + scoring for queries that have already been normalized
/// across a multi-lane batch (`[tokens, num_heads * head_dim]` FP32).
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_indexer_score_prenormed_gpu(
    encoder: &Encoder<'_>,
    cfg: &QsaIndexerConfig,
    tokens: usize,
    num_blocks: usize,
    query_offset: usize,
    positions_rows: usize,
    q_norm: &Buffer,
    positions: &Buffer,
    mrope_selector: &Buffer,
    q_rot_scratch: &Buffer,
    pooled_k_cache: &Buffer,
    scores_out: &Buffer,
) -> Result<(), QsaError> {
    let mrope_shape = MropeShape::new(
        tokens,
        cfg.num_heads,
        1,
        cfg.head_dim,
        cfg.rotary_dim,
        query_offset,
        positions_rows,
        positions_rows,
    )?;
    encode_mrope_q(
        encoder,
        mrope_shape,
        q_norm,
        positions,
        mrope_selector,
        q_rot_scratch,
    )?;

    let score_shape = BlockIndexerScoreShape::new(
        tokens,
        cfg.num_heads,
        cfg.head_dim,
        num_blocks,
        cfg.compress_ratio,
        query_offset,
    )?;
    encode_block_indexer_score(
        encoder,
        score_shape,
        q_rot_scratch,
        pooled_k_cache,
        scores_out,
    )?;
    Ok(())
}

/// Encode zero-sync GPU top-K causal block selection (`block_indexer_topk_i32`).
///
/// Matches [`select_topk_blocks_from_scores`] bit-for-bit (IEEE `total_cmp`
/// descending score order, ascending block index tie-breaking, strictly
/// ascending emitted block indices, `-1` padding for unused slots).
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_topk_gpu(
    encoder: &Encoder<'_>,
    cfg: &QsaIndexerConfig,
    tokens: usize,
    num_blocks: usize,
    query_offset: usize,
    dense_only: bool,
    scores: &Buffer,
    block_indices_out: &Buffer,
    query_ends_out: &Buffer,
) -> Result<(), QsaError> {
    encode_qsa_topk_gpu_with_limit(
        encoder,
        cfg,
        cfg.block_topk(),
        tokens,
        num_blocks,
        query_offset,
        dense_only,
        scores,
        block_indices_out,
        query_ends_out,
    )
}

/// Like [`encode_qsa_topk_gpu`], using an explicit `topk_blocks` stride (`<= cfg.block_topk()`)
/// so dense short-context decode steps emit only `new_blocks.max(1)` block slots instead of `512`.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_topk_gpu_with_limit(
    encoder: &Encoder<'_>,
    cfg: &QsaIndexerConfig,
    topk_blocks: usize,
    tokens: usize,
    num_blocks: usize,
    query_offset: usize,
    dense_only: bool,
    scores: &Buffer,
    block_indices_out: &Buffer,
    query_ends_out: &Buffer,
) -> Result<(), QsaError> {
    let shape = BlockIndexerTopkShape::new(
        tokens,
        num_blocks,
        topk_blocks.max(1),
        cfg.compress_ratio,
        query_offset,
        dense_only,
    )?;
    encode_block_indexer_topk(encoder, shape, scores, block_indices_out, query_ends_out)?;
    Ok(())
}

/// Encode direct-KV (`Fp32` / `Bf16` / `Int8`) block-sparse causal GQA on Metal GPU
/// without full-sequence KV dequantization.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_attention_direct_gpu(
    encoder: &Encoder<'_>,
    tokens: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_topk: usize,
    compress_ratio: usize,
    cache_len: usize,
    kv_format: KvFormat,
    kv_row_bytes: usize,
    kv_scales_offset: usize,
    scale: f32,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
    split_partial: &Buffer,
    split_meta: &Buffer,
    max_split_slots: usize,
) -> Result<(), QsaError> {
    let shape = BlockSparseGqaDirectShape::new(
        tokens,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_topk,
        compress_ratio,
        cache_len,
        kv_format,
        kv_row_bytes,
        kv_scales_offset,
        scale,
    )?;
    encode_block_sparse_gqa_direct(
        encoder,
        shape,
        q,
        k_cache,
        v_cache,
        block_indices,
        query_ends,
        out,
        split_partial,
        split_meta,
        max_split_slots,
    )?;
    Ok(())
}

/// Encode tree-masked direct-KV (`Fp32` / `Bf16` / `Int8`) block-sparse GQA on
/// Metal GPU for speculative tree verification (`tokens <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_attention_tree_direct_gpu(
    encoder: &Encoder<'_>,
    tokens: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_topk: usize,
    compress_ratio: usize,
    cache_len: usize,
    tree_base: usize,
    anc_masks: &[u32],
    kv_format: KvFormat,
    kv_row_bytes: usize,
    kv_scales_offset: usize,
    scale: f32,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
    split_partial: &Buffer,
    split_meta: &Buffer,
    max_split_slots: usize,
) -> Result<(), QsaError> {
    let shape = BlockSparseGqaDirectShape::new(
        tokens,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_topk,
        compress_ratio,
        cache_len,
        kv_format,
        kv_row_bytes,
        kv_scales_offset,
        scale,
    )?;
    encode_block_sparse_gqa_tree_direct(
        encoder,
        shape,
        tree_base,
        anc_masks,
        q,
        k_cache,
        v_cache,
        block_indices,
        query_ends,
        out,
        split_partial,
        split_meta,
        max_split_slots,
    )?;
    Ok(())
}

/// GPU-buffer ancestor-mask variant of [`encode_qsa_attention_tree_direct_gpu`]
/// for `1-sync` speculative tree verification.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_attention_tree_buf_direct_gpu(
    encoder: &Encoder<'_>,
    tokens: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_topk: usize,
    compress_ratio: usize,
    cache_len: usize,
    tree_base: usize,
    anc_masks_buf: &Buffer,
    anc_mask_offset: usize,
    kv_format: KvFormat,
    kv_row_bytes: usize,
    kv_scales_offset: usize,
    scale: f32,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
    split_partial: &Buffer,
    split_meta: &Buffer,
    max_split_slots: usize,
) -> Result<(), QsaError> {
    let shape = BlockSparseGqaDirectShape::new(
        tokens,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_topk,
        compress_ratio,
        cache_len,
        kv_format,
        kv_row_bytes,
        kv_scales_offset,
        scale,
    )?;
    encode_block_sparse_gqa_tree_buf_direct(
        encoder,
        shape,
        tree_base,
        anc_masks_buf,
        anc_mask_offset,
        q,
        k_cache,
        v_cache,
        block_indices,
        query_ends,
        out,
        split_partial,
        split_meta,
        max_split_slots,
    )?;
    Ok(())
}

/// Encode block-sparse causal GQA attention on Metal GPU.
#[allow(clippy::too_many_arguments)]
pub fn encode_qsa_attention_gpu(
    encoder: &Encoder<'_>,
    tokens: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_topk: usize,
    compress_ratio: usize,
    cache_len: usize,
    scale: f32,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_indices: &Buffer,
    query_ends: &Buffer,
    out: &Buffer,
) -> Result<(), QsaError> {
    let shape = BlockSparseGqaShape::new(
        tokens,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_topk,
        compress_ratio,
        cache_len,
        scale,
    )?;
    encode_block_sparse_gqa(
        encoder,
        shape,
        q,
        k_cache,
        v_cache,
        block_indices,
        query_ends,
        out,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn text_positions(start: usize, count: usize) -> Vec<[i32; 3]> {
        (start..start + count)
            .map(|p| [p as i32, p as i32, p as i32])
            .collect()
    }

    #[test]
    fn dense_fallback_matches_dense_gqa_exactly_when_within_budget() {
        let cfg = QsaIndexerConfig {
            num_heads: 4,
            kv_heads: 1,
            head_dim: 64,
            compress_ratio: 4,
            token_budget: 16, // block_topk = 4
            rotary_dim: 32,
            mrope_section: [6, 5, 5],
            rope_theta: 1e7,
            rms_norm_eps: 1e-6,
        };
        let hidden_size = 32;
        let weights = QsaIndexerCpuWeights {
            config: cfg.clone(),
            hidden_size,
            index_qk_proj: det_vec((cfg.num_heads + 1) * cfg.head_dim * hidden_size, 501, 0.2),
            q_layernorm: det_vec(cfg.head_dim, 502, 0.1),
            k_layernorm: det_vec(cfg.head_dim, 503, 0.1),
        };

        // 14 tokens -> 3 complete blocks <= block_topk (4): dense fallback!
        let tokens = 14;
        let hidden = det_vec(tokens * hidden_size, 504, 0.5);
        let positions = text_positions(0, tokens);
        let mut state = QsaIndexerState::new(cfg.head_dim, cfg.compress_ratio).unwrap();
        let selection = qsa_indexer_select_cpu(&weights, &hidden, &positions, &mut state).unwrap();
        assert!(!selection.use_sparse);

        let num_q_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 64;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let q = det_vec(tokens * num_q_heads * head_dim, 505, 0.4);
        let k = det_vec(tokens * num_kv_heads * head_dim, 506, 0.4);
        let v = det_vec(tokens * num_kv_heads * head_dim, 507, 0.4);

        let sparse_out = qsa_block_sparse_gqa_cpu(
            &q,
            &k,
            &v,
            &selection,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
        )
        .unwrap();
        let dense_out = dense_causal_gqa_cpu(
            &q,
            &k,
            &v,
            &selection.query_ends,
            num_q_heads,
            num_kv_heads,
            head_dim,
            scale,
        )
        .unwrap();
        assert!(
            max_abs_diff(&sparse_out, &dense_out) < 1e-6,
            "dense fallback must match dense GQA"
        );
    }

    #[test]
    fn sparse_mode_respects_budget_causality_and_incremental_state() {
        let cfg = QsaIndexerConfig {
            num_heads: 4,
            kv_heads: 1,
            head_dim: 64,
            compress_ratio: 4,
            token_budget: 8, // block_topk = 2
            rotary_dim: 32,
            mrope_section: [6, 5, 5],
            rope_theta: 1e7,
            rms_norm_eps: 1e-6,
        };
        let hidden_size = 32;
        let weights = QsaIndexerCpuWeights {
            config: cfg.clone(),
            hidden_size,
            index_qk_proj: det_vec((cfg.num_heads + 1) * cfg.head_dim * hidden_size, 601, 0.2),
            q_layernorm: det_vec(cfg.head_dim, 602, 0.1),
            k_layernorm: det_vec(cfg.head_dim, 603, 0.1),
        };

        // 22 tokens -> 5 complete blocks (> block_topk = 2) + 2-token tail [20, 21].
        let tokens = 22;
        let hidden = det_vec(tokens * hidden_size, 604, 0.5);
        let positions = text_positions(0, tokens);

        // Full prefill
        let mut state_prefill = QsaIndexerState::new(cfg.head_dim, cfg.compress_ratio).unwrap();
        let sel_prefill =
            qsa_indexer_select_cpu(&weights, &hidden, &positions, &mut state_prefill).unwrap();
        assert!(sel_prefill.use_sparse);

        // Verify causality: every selected block for token t is < (t + 1) / 4.
        for t in 0..tokens {
            let max_blk = ((t + 1) / cfg.compress_ratio) as i32;
            let row = &sel_prefill.block_indices[t * 2..(t + 1) * 2];
            for &b in row {
                assert!(
                    b < max_blk,
                    "causal violation at t={t}: selected {b} >= {max_blk}"
                );
            }
            if max_blk >= 2 {
                assert!(row[0] >= 0 && row[1] >= 0 && row[0] < row[1]);
            }
        }

        // Token-by-token incremental decode must yield identical pooled keys & selections.
        let mut state_step = QsaIndexerState::new(cfg.head_dim, cfg.compress_ratio).unwrap();
        let mut stepped_indices = Vec::new();
        for t in 0..tokens {
            let h_row = &hidden[t * hidden_size..(t + 1) * hidden_size];
            let sel =
                qsa_indexer_select_cpu(&weights, h_row, &positions[t..t + 1], &mut state_step)
                    .unwrap();
            stepped_indices.extend_from_slice(&sel.block_indices);
        }
        assert_eq!(sel_prefill.block_indices, stepped_indices);
        assert!(max_abs_diff(&state_prefill.pooled_keys, &state_step.pooled_keys) < 1e-6);

        // State codec roundtrip.
        let bytes = state_prefill.to_bytes();
        let decoded = QsaIndexerState::from_bytes(&bytes).unwrap();
        assert_eq!(state_prefill, decoded);
        assert!(QsaIndexerState::from_bytes(&bytes[..12]).is_err());
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_qsa_pooling_scoring_and_sparse_gqa() {
        use crate::hc::{
            buffer_from_f32, buffer_from_u32, one_centered_norm_weights, read_buffer_f32,
        };
        use metal::nn::Device;

        let device = Device::open(&required_qsa_kernels()).expect("open device with QSA kernels");

        let cfg = QsaIndexerConfig {
            num_heads: 4,
            kv_heads: 1,
            head_dim: 64,
            compress_ratio: 4,
            token_budget: 8, // block_topk = 2
            rotary_dim: 32,
            mrope_section: [6, 5, 5],
            rope_theta: 1e7,
            rms_norm_eps: 1e-6,
        };
        let hidden_size = 32;
        let tokens = 22;
        let num_blocks = tokens / cfg.compress_ratio; // 5
        let weights = QsaIndexerCpuWeights {
            config: cfg.clone(),
            hidden_size,
            index_qk_proj: det_vec((cfg.num_heads + 1) * cfg.head_dim * hidden_size, 701, 0.2),
            q_layernorm: det_vec(cfg.head_dim, 702, 0.1),
            k_layernorm: det_vec(cfg.head_dim, 703, 0.1),
        };
        let hidden = det_vec(tokens * hidden_size, 704, 0.5);
        let positions = text_positions(0, tokens);

        // CPU reference indexer
        let mut cpu_state = QsaIndexerState::new(cfg.head_dim, cfg.compress_ratio).unwrap();
        let cpu_sel =
            qsa_indexer_select_cpu(&weights, &hidden, &positions, &mut cpu_state).unwrap();

        // Prepare projected q_raw and k_raw on host (same projection) to test
        // pool + norm + MRoPE + score + block_sparse_gqa on GPU.
        let total_heads = cfg.num_heads + 1;
        let qk = matmul_nt_cpu(
            &hidden,
            &weights.index_qk_proj,
            tokens,
            total_heads * cfg.head_dim,
            hidden_size,
        );
        let mut q_raw = vec![0.0f32; tokens * cfg.num_heads * cfg.head_dim];
        let mut k_raw = vec![0.0f32; tokens * cfg.head_dim];
        for t in 0..tokens {
            let src = &qk[t * total_heads * cfg.head_dim..(t + 1) * total_heads * cfg.head_dim];
            let q_len = cfg.num_heads * cfg.head_dim;
            q_raw[t * q_len..(t + 1) * q_len].copy_from_slice(&src[..q_len]);
            k_raw[t * cfg.head_dim..(t + 1) * cfg.head_dim].copy_from_slice(&src[q_len..]);
        }

        let mut q_norm_tiled = Vec::with_capacity(cfg.num_heads * cfg.head_dim);
        for _ in 0..cfg.num_heads {
            q_norm_tiled.extend_from_slice(&one_centered_norm_weights(&weights.q_layernorm));
        }
        let k_norm_one = one_centered_norm_weights(&weights.k_layernorm);
        let selector_bytes =
            build_interleaved_mrope_selector(cfg.mrope_section, cfg.rotary_dim).unwrap();

        let pos_u32: Vec<u32> = positions
            .iter()
            .flat_map(|p| [p[0] as u32, p[1] as u32, p[2] as u32])
            .collect();
        let blk_pos_u32: Vec<u32> = (0..num_blocks)
            .flat_map(|b| {
                let p = positions[b * cfg.compress_ratio];
                [p[0] as u32, p[1] as u32, p[2] as u32]
            })
            .collect();

        let raw_k_buf = buffer_from_f32(&device, &k_raw).unwrap();
        let q_raw_buf = buffer_from_f32(&device, &q_raw).unwrap();
        let q_norm_buf = buffer_from_f32(&device, &q_norm_tiled).unwrap();
        let k_norm_buf = buffer_from_f32(&device, &k_norm_one).unwrap();
        let pos_buf = buffer_from_u32(&device, &pos_u32).unwrap();
        let blk_pos_buf = buffer_from_u32(&device, &blk_pos_u32).unwrap();
        let sel_buf = device.buffer_from_bytes(&selector_bytes).unwrap();
        let pooled_raw = device.buffer(num_blocks * cfg.head_dim * 4).unwrap();
        let pooled_norm = device.buffer(num_blocks * cfg.head_dim * 4).unwrap();
        let pooled_cache = device.buffer(num_blocks * cfg.head_dim * 4).unwrap();
        let q_norm_scratch = device
            .buffer(tokens * cfg.num_heads * cfg.head_dim * 4)
            .unwrap();
        let q_rot_scratch = device
            .buffer(tokens * cfg.num_heads * cfg.head_dim * 4)
            .unwrap();
        let scores_buf = device.buffer(tokens * num_blocks * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_qsa_pool_blocks_gpu(
            &enc,
            &cfg,
            num_blocks,
            0,
            0,
            num_blocks,
            &raw_k_buf,
            &k_norm_buf,
            &blk_pos_buf,
            &sel_buf,
            &pooled_raw,
            &pooled_norm,
            &pooled_cache,
        )
        .unwrap();
        encode_qsa_indexer_score_gpu(
            &enc,
            &cfg,
            tokens,
            num_blocks,
            0,
            tokens,
            &q_raw_buf,
            &q_norm_buf,
            &pos_buf,
            &sel_buf,
            &q_norm_scratch,
            &q_rot_scratch,
            &pooled_cache,
            &scores_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let gpu_pooled = read_buffer_f32(&pooled_cache, num_blocks * cfg.head_dim).unwrap();
        assert!(
            max_abs_diff(&gpu_pooled, &cpu_state.pooled_keys) < 1e-4,
            "pooled_keys GPU diff = {}",
            max_abs_diff(&gpu_pooled, &cpu_state.pooled_keys)
        );

        let gpu_scores = read_buffer_f32(&scores_buf, tokens * num_blocks).unwrap();
        let gpu_sel = select_topk_blocks_from_scores(
            &gpu_scores,
            tokens,
            num_blocks,
            cfg.block_topk(),
            cfg.compress_ratio,
            0,
        )
        .unwrap();
        assert_eq!(gpu_sel.block_indices, cpu_sel.block_indices);

        // Now verify block_sparse_gqa GPU parity against CPU!
        let num_q_heads = 4;
        let num_kv_heads = 2;
        let attn_head_dim = 64;
        let scale = 1.0 / (attn_head_dim as f32).sqrt();
        let q_attn = det_vec(tokens * num_q_heads * attn_head_dim, 705, 0.4);
        let k_attn = det_vec(tokens * num_kv_heads * attn_head_dim, 706, 0.4);
        let v_attn = det_vec(tokens * num_kv_heads * attn_head_dim, 707, 0.4);

        let cpu_attn = qsa_block_sparse_gqa_cpu(
            &q_attn,
            &k_attn,
            &v_attn,
            &cpu_sel,
            num_q_heads,
            num_kv_heads,
            attn_head_dim,
            scale,
        )
        .unwrap();

        let q_buf = buffer_from_f32(&device, &q_attn).unwrap();
        let k_buf = buffer_from_f32(&device, &k_attn).unwrap();
        let v_buf = buffer_from_f32(&device, &v_attn).unwrap();
        let blk_idx_u32: Vec<u32> = cpu_sel.block_indices.iter().map(|&i| i as u32).collect();
        let q_ends_u32: Vec<u32> = cpu_sel.query_ends.iter().map(|&i| i as u32).collect();
        let blk_idx_buf = buffer_from_u32(&device, &blk_idx_u32).unwrap();
        let q_ends_buf = buffer_from_u32(&device, &q_ends_u32).unwrap();
        let attn_out_buf = device
            .buffer(tokens * num_q_heads * attn_head_dim * 4)
            .unwrap();

        let enc = device.encode().unwrap();
        encode_qsa_attention_gpu(
            &enc,
            tokens,
            num_q_heads,
            num_kv_heads,
            attn_head_dim,
            cfg.block_topk(),
            cfg.compress_ratio,
            tokens,
            scale,
            &q_buf,
            &k_buf,
            &v_buf,
            &blk_idx_buf,
            &q_ends_buf,
            &attn_out_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let gpu_attn =
            read_buffer_f32(&attn_out_buf, tokens * num_q_heads * attn_head_dim).unwrap();
        assert!(
            max_abs_diff(&gpu_attn, &cpu_attn) < 1e-4,
            "block_sparse_gqa GPU diff = {}",
            max_abs_diff(&gpu_attn, &cpu_attn)
        );
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_qsa_zero_sync_topk_and_direct_kv_above_2048_tokens() {
        use crate::hc::{buffer_from_f32, read_buffer_f32};
        use metal::nn::{
            block_sparse_split_meta_bytes, block_sparse_split_partial_bytes,
            encode_state_codec_f32_to_bf16, encode_state_codec_quantize_i8_b32,
            state_codec_i8_b32_layer_bytes, state_codec_i8_b32_scales_offset, Device,
            StateCodecShape, STATE_CODEC_KERNELS,
        };

        let mut kernels = required_qsa_kernels();
        kernels.extend_from_slice(STATE_CODEC_KERNELS);
        let device = Device::open(&kernels).expect("open device for sparse >2048 QSA parity");

        // Exact production Qwen4-35B-A3B QSA geometry (`16Q / 2KV`, `HD = 256`,
        // `compress_ratio = 4`, `token_budget = 2048` -> `block_topk = 512`) with
        // `cache_len = 2400 > 2048` (600 complete blocks > 512 -> sparse regime).
        let cfg = QsaIndexerConfig {
            num_heads: 4,
            kv_heads: 1,
            head_dim: 128,
            compress_ratio: 4,
            token_budget: 2048,
            rotary_dim: 64,
            mrope_section: [11, 11, 10],
            rope_theta: 1e7,
            rms_norm_eps: 1e-6,
        };
        let num_q_heads = 16usize;
        let num_kv_heads = 2usize;
        let head_dim = 256usize;
        let kv_dim = num_kv_heads * head_dim;
        let cache_len = 2400usize;
        let num_blocks = cache_len / cfg.compress_ratio; // 600 > 512
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let k_f32 = det_vec(cache_len * kv_dim, 9101, 0.35);
        let v_f32 = det_vec(cache_len * kv_dim, 9102, 0.35);
        let k_f32_buf = buffer_from_f32(&device, &k_f32).unwrap();
        let v_f32_buf = buffer_from_f32(&device, &v_f32).unwrap();

        let bf16_row_bytes = kv_dim * 2;
        let k_bf16_buf = device.buffer(cache_len * bf16_row_bytes).unwrap();
        let v_bf16_buf = device.buffer(cache_len * bf16_row_bytes).unwrap();
        let i8_row_bytes = state_codec_i8_b32_layer_bytes(kv_dim).next_multiple_of(4);
        let i8_scales_off = state_codec_i8_b32_scales_offset(kv_dim);
        let k_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
        let v_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
        {
            let enc = device.encode().unwrap();
            let bf16_shape = StateCodecShape::packed_bf16(cache_len, kv_dim).unwrap();
            encode_state_codec_f32_to_bf16(&enc, bf16_shape, &k_f32_buf, 0, &k_bf16_buf, 0)
                .unwrap();
            encode_state_codec_f32_to_bf16(&enc, bf16_shape, &v_f32_buf, 0, &v_bf16_buf, 0)
                .unwrap();
            let i8_shape = StateCodecShape {
                layers: cache_len,
                elements_per_layer: kv_dim,
                state_layer_bytes: kv_dim * 4,
                encoded_layer_bytes: i8_row_bytes,
            };
            encode_state_codec_quantize_i8_b32(&enc, i8_shape, &k_f32_buf, 0, &k_i8_buf, 0)
                .unwrap();
            encode_state_codec_quantize_i8_b32(&enc, i8_shape, &v_f32_buf, 0, &v_i8_buf, 0)
                .unwrap();
            enc.finish().unwrap();
        }

        // Verify both decode (`rows = 1`) and prefill (`rows = 12`) in a single
        // GPU encoder with zero CPU readback between top-K and block-sparse GQA.
        for &rows in &[1usize, 12usize] {
            let query_offset = cache_len - rows;
            let mut scores = det_vec(rows * num_blocks, 9200 + rows as u64, 3.0);
            for s in scores.iter_mut().step_by(3) {
                *s = (*s * 4.0).round() * 0.25; // create deterministic ties
            }
            let cpu_sel = select_topk_blocks_from_scores(
                &scores,
                rows,
                num_blocks,
                cfg.block_topk(),
                cfg.compress_ratio,
                query_offset,
            )
            .unwrap();
            assert!(cpu_sel.use_sparse);

            let q_attn = det_vec(rows * num_q_heads * head_dim, 9300 + rows as u64, 0.35);
            let cpu_out = qsa_block_sparse_gqa_cpu(
                &q_attn,
                &k_f32,
                &v_f32,
                &cpu_sel,
                num_q_heads,
                num_kv_heads,
                head_dim,
                scale,
            )
            .unwrap();

            let scores_buf = buffer_from_f32(&device, &scores).unwrap();
            let blk_buf = device.buffer(rows * cfg.block_topk() * 4).unwrap();
            let qe_buf = device.buffer(rows * 4).unwrap();
            let q_buf = buffer_from_f32(&device, &q_attn).unwrap();
            let out_buf = device.buffer(q_attn.len() * 4).unwrap();
            let max_split_slots = (128 * num_q_heads).max(rows * num_q_heads);
            let partial_buf = device
                .buffer(block_sparse_split_partial_bytes(max_split_slots, head_dim))
                .unwrap();
            let meta_buf = device
                .buffer(block_sparse_split_meta_bytes(max_split_slots))
                .unwrap();

            for &(kv_fmt, kv_rb, sc_off, k_b, v_b, tol) in &[
                (
                    KvFormat::Fp32,
                    kv_dim * 4,
                    0usize,
                    &k_f32_buf,
                    &v_f32_buf,
                    1e-4f32,
                ),
                (
                    KvFormat::Bf16,
                    bf16_row_bytes,
                    0usize,
                    &k_bf16_buf,
                    &v_bf16_buf,
                    2e-3f32,
                ),
                (
                    KvFormat::Int8,
                    i8_row_bytes,
                    i8_scales_off,
                    &k_i8_buf,
                    &v_i8_buf,
                    4e-3f32,
                ),
            ] {
                // Single encoder: top-K + direct-KV block-sparse GQA without any sync!
                let enc = device.encode().unwrap();
                encode_qsa_topk_gpu(
                    &enc,
                    &cfg,
                    rows,
                    num_blocks,
                    query_offset,
                    false,
                    &scores_buf,
                    &blk_buf,
                    &qe_buf,
                )
                .unwrap();
                encode_qsa_attention_direct_gpu(
                    &enc,
                    rows,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    cfg.block_topk(),
                    cfg.compress_ratio,
                    cache_len,
                    kv_fmt,
                    kv_rb,
                    sc_off,
                    scale,
                    &q_buf,
                    k_b,
                    v_b,
                    &blk_buf,
                    &qe_buf,
                    &out_buf,
                    &partial_buf,
                    &meta_buf,
                    max_split_slots,
                )
                .unwrap();
                enc.finish().unwrap();

                let got_blk_bytes = blk_buf.read_range(0, rows * cfg.block_topk() * 4).unwrap();
                let got_blk: Vec<i32> = got_blk_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| i32::from_le_bytes(c))
                    .collect();
                assert_eq!(
                    got_blk, cpu_sel.block_indices,
                    "GPU top-K mismatch (rows={rows})"
                );

                let got_out = read_buffer_f32(&out_buf, q_attn.len()).unwrap();
                let err = max_abs_diff(&got_out, &cpu_out);
                assert!(
                    err < tol,
                    "KV>2048 direct QSA rows={rows} {kv_fmt:?} max_abs_diff={err} >= {tol}"
                );
            }

            // Negative control: corrupting a selected block index must fail parity!
            let mut bad_blk = cpu_sel.block_indices.clone();
            bad_blk[0] = (num_blocks - 1) as i32;
            let bad_blk_bytes: Vec<u8> = bad_blk.iter().flat_map(|v| v.to_le_bytes()).collect();
            let bad_blk_buf = device.buffer_from_bytes(&bad_blk_bytes).unwrap();
            let enc = device.encode().unwrap();
            encode_qsa_attention_direct_gpu(
                &enc,
                rows,
                num_q_heads,
                num_kv_heads,
                head_dim,
                cfg.block_topk(),
                cfg.compress_ratio,
                cache_len,
                KvFormat::Bf16,
                bf16_row_bytes,
                0,
                scale,
                &q_buf,
                &k_bf16_buf,
                &v_bf16_buf,
                &bad_blk_buf,
                &qe_buf,
                &out_buf,
                &partial_buf,
                &meta_buf,
                max_split_slots,
            )
            .unwrap();
            enc.finish().unwrap();
            let bad_out = read_buffer_f32(&out_buf, q_attn.len()).unwrap();
            let bad_err = max_abs_diff(&bad_out, &cpu_out);
            assert!(
                bad_err > 1e-4,
                "negative control failed: corrupted block index barely changed output ({bad_err})"
            );
        }
    }

    #[test]
    fn bf16_indexer_state_codec_and_incremental_decode_parity() {
        let cfg = QsaIndexerConfig {
            num_heads: 4,
            kv_heads: 1,
            head_dim: 64,
            compress_ratio: 4,
            token_budget: 8, // block_topk = 2
            rotary_dim: 32,
            mrope_section: [6, 5, 5],
            rope_theta: 1e7,
            rms_norm_eps: 1e-6,
        };
        let hidden_size = 32;
        let weights = QsaIndexerCpuWeights {
            config: cfg.clone(),
            hidden_size,
            index_qk_proj: det_vec((cfg.num_heads + 1) * cfg.head_dim * hidden_size, 8101, 0.2),
            q_layernorm: det_vec(cfg.head_dim, 8102, 0.1),
            k_layernorm: det_vec(cfg.head_dim, 8103, 0.1),
        };
        let tokens = 22;
        let hidden = det_vec(tokens * hidden_size, 8104, 0.5);
        let positions = text_positions(0, tokens);

        let mut state_prefill = QsaIndexerBf16State::new(cfg.head_dim, cfg.compress_ratio).unwrap();
        let sel_prefill =
            qsa_indexer_select_bf16_cpu(&weights, &hidden, &positions, &mut state_prefill).unwrap();
        assert!(sel_prefill.use_sparse);

        let mut state_step = QsaIndexerBf16State::new(cfg.head_dim, cfg.compress_ratio).unwrap();
        let mut stepped_indices = Vec::new();
        for t in 0..tokens {
            let h_row = &hidden[t * hidden_size..(t + 1) * hidden_size];
            let sel =
                qsa_indexer_select_bf16_cpu(&weights, h_row, &positions[t..t + 1], &mut state_step)
                    .unwrap();
            stepped_indices.extend_from_slice(&sel.block_indices);
        }
        assert_eq!(sel_prefill.block_indices, stepped_indices);
        assert_eq!(state_prefill.raw_keys, state_step.raw_keys);
        assert_eq!(state_prefill.pooled_keys, state_step.pooled_keys);

        let bytes = state_prefill.to_bytes();
        // Verify 2B/elem compact BF16 serialization (smaller than FP32 codec).
        let expected_bytes =
            24 + tokens * cfg.head_dim * 2 + tokens * 12 + (tokens / 4) * cfg.head_dim * 2;
        assert_eq!(bytes.len(), expected_bytes);
        let decoded = QsaIndexerBf16State::from_bytes(&bytes).unwrap();
        assert_eq!(state_prefill, decoded);

        // Negative controls on state codec & snapshot geometry.
        assert!(QsaIndexerBf16State::from_bytes(&bytes[..16]).is_err());
        assert!(QsaIndexerBf16State::from_bytes(&bytes[..bytes.len() - 2]).is_err());
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(QsaIndexerBf16State::from_bytes(&bad_magic).is_err());
        let snap = state_prefill.snapshot();
        let mut wrong_geom = QsaIndexerBf16State::new(128, 4).unwrap();
        assert!(wrong_geom.restore(&snap).is_err());
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_bf16_indexer_fused_pool_qprep_and_score() {
        use crate::hc::{
            buffer_from_f32, buffer_from_u32, one_centered_norm_weights, read_buffer_f32,
        };
        use metal::nn::Device;

        let device = Device::open(&required_qsa_kernels()).expect("open device with QSA kernels");
        if !device.supports_block_sparse_tensor() {
            return;
        }

        let u16_to_bytes =
            |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let read_bf16_as_f32 = |buf: &Buffer, count: usize| -> Vec<f32> {
            let raw = buf.read_range(0, count * 2).unwrap();
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect()
        };

        // Test both non-128 (`head_dim = 64, num_blocks = 7` -> simdgroup BF16 scorer)
        // and canonical (`head_dim = 128, num_blocks = 131 >= 64, tokens = 19` -> TensorOps BF16 scorer).
        for &(head_dim, rotary_dim, mrope_section, total_tokens, split_tok) in &[
            (64usize, 32usize, [6u32, 5, 5], 30usize, 12usize),
            (128usize, 64usize, [11u32, 11, 10], 527usize, 452usize),
        ] {
            let cfg = QsaIndexerConfig {
                num_heads: 4,
                kv_heads: 1,
                head_dim,
                compress_ratio: 4,
                token_budget: if head_dim == 64 { 16 } else { 256 },
                rotary_dim,
                mrope_section,
                rope_theta: 1e7,
                rms_norm_eps: 1e-6,
            };
            let hidden_size = 64usize;
            let weights = QsaIndexerCpuWeights {
                config: cfg.clone(),
                hidden_size,
                index_qk_proj: det_vec(
                    (cfg.num_heads + 1) * cfg.head_dim * hidden_size,
                    8200 + head_dim as u64,
                    0.25,
                ),
                q_layernorm: det_vec(cfg.head_dim, 8210 + head_dim as u64, 0.15),
                k_layernorm: det_vec(cfg.head_dim, 8220 + head_dim as u64, 0.15),
            };
            let hidden = det_vec(total_tokens * hidden_size, 8230 + head_dim as u64, 0.6);
            let positions = text_positions(0, total_tokens);

            // Two-chunk CPU BF16 reference (`0..split_tok`, then `split_tok..total_tokens`).
            let mut cpu_bf16 = QsaIndexerBf16State::new(cfg.head_dim, cfg.compress_ratio).unwrap();
            let _ = qsa_indexer_select_bf16_cpu(
                &weights,
                &hidden[..split_tok * hidden_size],
                &positions[..split_tok],
                &mut cpu_bf16,
            )
            .unwrap();
            let q_tokens = total_tokens - split_tok;
            let cpu_sel = qsa_indexer_select_bf16_cpu(
                &weights,
                &hidden[split_tok * hidden_size..],
                &positions[split_tok..],
                &mut cpu_bf16,
            )
            .unwrap();
            assert!(cpu_sel.use_sparse);

            let num_blocks = total_tokens / cfg.compress_ratio;
            let split_blocks = split_tok / cfg.compress_ratio;

            // Prepare chunk-2 raw queries (`[q_tokens, num_heads * head_dim]`) in both F32 and BF16.
            let total_heads = cfg.num_heads + 1;
            let qk2 = matmul_nt_cpu(
                &hidden[split_tok * hidden_size..],
                &weights.index_qk_proj,
                q_tokens,
                total_heads * cfg.head_dim,
                hidden_size,
            );
            let q_cols = cfg.num_heads * cfg.head_dim;
            let mut q2_f32 = vec![0.0f32; q_tokens * q_cols];
            let mut q2_bf16 = vec![0u16; q_tokens * q_cols];
            for t in 0..q_tokens {
                let src =
                    &qk2[t * total_heads * cfg.head_dim..(t + 1) * total_heads * cfg.head_dim];
                for c in 0..q_cols {
                    let bf = f32_to_bf16_rne(src[c]);
                    q2_bf16[t * q_cols + c] = bf;
                    q2_f32[t * q_cols + c] = bf16_to_f32(bf);
                }
            }

            let k_norm_one = one_centered_norm_weights(&weights.k_layernorm);
            let q_norm_one = one_centered_norm_weights(&weights.q_layernorm);
            let mut q_norm_tiled = Vec::with_capacity(q_cols);
            for _ in 0..cfg.num_heads {
                q_norm_tiled.extend_from_slice(&q_norm_one);
            }
            let selector_bytes =
                build_interleaved_mrope_selector(cfg.mrope_section, cfg.rotary_dim).unwrap();
            let pos_u32: Vec<u32> = positions
                .iter()
                .flat_map(|p| [p[0] as u32, p[1] as u32, p[2] as u32])
                .collect();
            let blk_pos_u32: Vec<u32> = (0..num_blocks)
                .flat_map(|b| {
                    let p = positions[b * cfg.compress_ratio];
                    [p[0] as u32, p[1] as u32, p[2] as u32]
                })
                .collect();

            let raw_k_act = RawBf16Act::unpadded(
                device
                    .buffer_from_bytes(&u16_to_bytes(&cpu_bf16.raw_keys))
                    .unwrap(),
                total_tokens,
                cfg.head_dim,
            )
            .unwrap();
            let pooled_k_act = RawBf16Act::unpadded(
                device.buffer(num_blocks * cfg.head_dim * 2).unwrap(),
                num_blocks,
                cfg.head_dim,
            )
            .unwrap();
            let q2_bf16_act = RawBf16Act::unpadded(
                device.buffer_from_bytes(&u16_to_bytes(&q2_bf16)).unwrap(),
                q_tokens,
                q_cols,
            )
            .unwrap();
            let q2_f32_act =
                F32Act::new(buffer_from_f32(&device, &q2_f32).unwrap(), q_tokens, q_cols).unwrap();
            let q_rot_act = RawBf16Act::unpadded(
                device.buffer(q_tokens * q_cols * 2).unwrap(),
                q_tokens,
                q_cols,
            )
            .unwrap();

            let k_norm_buf = buffer_from_f32(&device, &k_norm_one).unwrap();
            let q_norm_untiled_buf = buffer_from_f32(&device, &q_norm_one).unwrap();
            let q_norm_tiled_buf = buffer_from_f32(&device, &q_norm_tiled).unwrap();
            let pos_buf = buffer_from_u32(&device, &pos_u32).unwrap();
            let blk_pos_buf = buffer_from_u32(&device, &blk_pos_u32).unwrap();
            let sel_buf = device.buffer_from_bytes(&selector_bytes).unwrap();
            let scores_bf16_buf = device.buffer(q_tokens * num_blocks * 4).unwrap();
            let scores_f32q_buf = device.buffer(q_tokens * num_blocks * 4).unwrap();

            // Pool in two incremental calls (`0..split_blocks`, then `split_blocks..num_blocks`),
            // then score chunk 2 with both BF16-Q and FP32-Q fused paths.
            let enc = device.encode().unwrap();
            encode_qsa_pool_blocks_bf16_gpu(
                &enc,
                &cfg,
                split_blocks,
                0,
                0,
                &raw_k_act,
                &k_norm_buf,
                &blk_pos_buf,
                &sel_buf,
                &pooled_k_act,
            )
            .unwrap();
            encode_qsa_pool_blocks_bf16_gpu(
                &enc,
                &cfg,
                num_blocks - split_blocks,
                split_blocks * cfg.compress_ratio,
                split_blocks,
                &raw_k_act,
                &k_norm_buf,
                &blk_pos_buf,
                &sel_buf,
                &pooled_k_act,
            )
            .unwrap();
            encode_qsa_indexer_score_bf16_gpu(
                &enc,
                &cfg,
                q_tokens,
                num_blocks,
                split_tok,
                &q2_bf16_act,
                &q_norm_untiled_buf,
                false,
                &pos_buf,
                &sel_buf,
                &q_rot_act,
                &pooled_k_act,
                &scores_bf16_buf,
            )
            .unwrap();
            encode_qsa_indexer_score_f32q_bf16_gpu(
                &enc,
                &cfg,
                q_tokens,
                num_blocks,
                split_tok,
                &q2_f32_act,
                &q_norm_tiled_buf,
                true,
                &pos_buf,
                &sel_buf,
                &q_rot_act,
                &pooled_k_act,
                &scores_f32q_buf,
            )
            .unwrap();
            enc.finish().unwrap();

            let got_pooled = read_bf16_as_f32(pooled_k_act.buf(), num_blocks * cfg.head_dim);
            let ref_pooled: Vec<f32> = cpu_bf16
                .pooled_keys
                .iter()
                .map(|&u| bf16_to_f32(u))
                .collect();
            let pool_err = max_abs_diff(&got_pooled, &ref_pooled);
            assert!(
                pool_err <= 2e-2,
                "BF16 fused pooled_keys mismatch (hd={head_dim}): max_abs_diff={pool_err}"
            );

            let got_scores_bf16 = read_buffer_f32(&scores_bf16_buf, q_tokens * num_blocks).unwrap();
            let got_scores_f32q = read_buffer_f32(&scores_f32q_buf, q_tokens * num_blocks).unwrap();
            for (i, (&a, &b)) in got_scores_bf16.iter().zip(&got_scores_f32q).enumerate() {
                if a.is_infinite() || b.is_infinite() {
                    assert!(
                        a.is_infinite()
                            && a.is_sign_negative()
                            && b.is_infinite()
                            && b.is_sign_negative(),
                        "masked score mismatch at {i}: {a} vs {b}"
                    );
                } else {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "BF16-Q vs F32-Q fused score mismatch at {i}: {a} vs {b}"
                    );
                }
            }

            // Also verify pre-normed BF16 query MRoPE + scoring path.
            let mut q_norm_w_cpu = Vec::with_capacity(q_cols);
            for _ in 0..cfg.num_heads {
                q_norm_w_cpu.extend_from_slice(&weights.q_layernorm);
            }
            let q2_prenorm_f32 = grouped_rmsnorm_zero_centered_cpu(
                &q2_f32,
                &q_norm_w_cpu,
                q_tokens,
                cfg.num_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            )
            .unwrap();
            let q2_prenorm_bf16: Vec<u16> =
                q2_prenorm_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
            let q2_prenorm_act = RawBf16Act::unpadded(
                device
                    .buffer_from_bytes(&u16_to_bytes(&q2_prenorm_bf16))
                    .unwrap(),
                q_tokens,
                q_cols,
            )
            .unwrap();
            let scores_prenorm_buf = device.buffer(q_tokens * num_blocks * 4).unwrap();
            let enc = device.encode().unwrap();
            encode_qsa_indexer_score_prenormed_bf16_gpu(
                &enc,
                &cfg,
                q_tokens,
                num_blocks,
                split_tok,
                &q2_prenorm_act,
                &pos_buf,
                &sel_buf,
                &q_rot_act,
                &pooled_k_act,
                &scores_prenorm_buf,
            )
            .unwrap();
            enc.finish().unwrap();
            let got_scores_prenorm =
                read_buffer_f32(&scores_prenorm_buf, q_tokens * num_blocks).unwrap();
            for (i, (&a, &b)) in got_scores_bf16.iter().zip(&got_scores_prenorm).enumerate() {
                if !a.is_infinite() {
                    assert!(
                        (a - b).abs() < 3e-2,
                        "prenormed BF16 score mismatch at {i}: {a} vs {b}"
                    );
                }
            }

            // Compare GPU BF16 indexer scores directly against CPU BF16 reference scores.
            let q2_rot_cpu = apply_interleaved_mrope_cpu(
                &q2_prenorm_f32,
                &positions[split_tok..],
                q_tokens,
                cfg.num_heads,
                cfg.head_dim,
                cfg.rotary_dim,
                cfg.mrope_section,
                cfg.rope_theta,
            )
            .unwrap();
            let inv_sqrt = 1.0f64 / (cfg.head_dim as f64).sqrt();
            let mut max_score_err = 0.0f32;
            for t in 0..q_tokens {
                let complete = (split_tok + t + 1) / cfg.compress_ratio;
                for b in 0..num_blocks {
                    let got = got_scores_bf16[t * num_blocks + b];
                    if b >= complete {
                        assert!(got.is_infinite() && got.is_sign_negative());
                    } else {
                        let mut total = 0.0f64;
                        for h in 0..cfg.num_heads {
                            let mut dot = 0.0f64;
                            for d in 0..cfg.head_dim {
                                let qv = bf16_to_f32(f32_to_bf16_rne(
                                    q2_rot_cpu[(t * cfg.num_heads + h) * cfg.head_dim + d],
                                ));
                                let kv = ref_pooled[b * cfg.head_dim + d];
                                dot += f64::from(qv) * f64::from(kv);
                            }
                            if dot > 0.0 {
                                total += dot;
                            }
                        }
                        let exp_s = (total * inv_sqrt) as f32;
                        max_score_err = max_score_err.max((got - exp_s).abs());
                    }
                }
            }
            assert!(
                max_score_err < 2.5e-2,
                "BF16 indexer score vs CPU FP64 max_score_err={max_score_err} (hd={head_dim})"
            );

            // Negative control 1: unaligned 8-byte buffer sub-view must be rejected by host wrapper!
            let backing = device.buffer(num_blocks * cfg.head_dim * 2 + 16).unwrap();
            let unaligned_sub = backing
                .byte_slice(8, num_blocks * cfg.head_dim * 2)
                .unwrap();
            let unaligned_pooled =
                RawBf16Act::unpadded(unaligned_sub, num_blocks, cfg.head_dim).unwrap();
            let bad_enc = device.encode().unwrap();
            assert!(
                encode_qsa_pool_blocks_bf16_gpu(
                    &bad_enc,
                    &cfg,
                    1,
                    0,
                    0,
                    &raw_k_act,
                    &k_norm_buf,
                    &blk_pos_buf,
                    &sel_buf,
                    &unaligned_pooled,
                )
                .is_err(),
                "host wrapper must reject 8-byte unaligned RawBf16Act buffer offset"
            );
            // Negative control 2: overlapping input/output RawBf16Act views must be rejected!
            assert!(
                encode_qsa_pool_blocks_bf16_gpu(
                    &bad_enc,
                    &cfg,
                    1,
                    0,
                    0,
                    &pooled_k_act,
                    &k_norm_buf,
                    &blk_pos_buf,
                    &sel_buf,
                    &pooled_k_act,
                )
                .is_err(),
                "host wrapper must reject overlapping raw_keys and pooled_k_cache"
            );
            let _ = bad_enc.finish();
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_r8_tile_union_matches_m1_and_fp64_on_coherent_incoherent_and_tail_rows() {
        use crate::hc::{buffer_from_f32, buffer_from_u32, read_buffer_f32};
        use metal::nn::gated_hc::{
            block_sparse_r8_partial_bytes, encode_block_sparse_gqa_tensor,
            encode_block_sparse_gqa_tensor_r8,
        };
        use metal::nn::{
            block_sparse_split_meta_bytes, block_sparse_split_partial_bytes,
            encode_state_codec_f32_to_bf16, encode_state_codec_quantize_i8_b32,
            state_codec_i8_b32_layer_bytes, state_codec_i8_b32_scales_offset, Device,
            StateCodecShape, STATE_CODEC_KERNELS,
        };

        let mut kernels = required_qsa_kernels();
        kernels.extend_from_slice(STATE_CODEC_KERNELS);
        let device = Device::open(&kernels).expect("open device for r8 tile-union parity");
        if !device.supports_block_sparse_tensor() {
            return;
        }

        let num_q_heads = 16usize;
        let num_kv_heads = 2usize;
        let head_dim = 256usize;
        let kv_dim = num_kv_heads * head_dim;
        let block_size = 4usize;
        let block_topk = 64usize;
        let cache_len = 2560usize; // 640 blocks > 8 * 64 = 512 (allows 100% disjoint 8-row tiles!)
        let total_blocks = cache_len / block_size;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let k_f32 = det_vec(cache_len * kv_dim, 8401, 0.4);
        let v_f32 = det_vec(cache_len * kv_dim, 8402, 0.4);
        let k_f32_buf = buffer_from_f32(&device, &k_f32).unwrap();
        let v_f32_buf = buffer_from_f32(&device, &v_f32).unwrap();

        let bf16_row_bytes = kv_dim * 2;
        let k_bf16_buf = device.buffer(cache_len * bf16_row_bytes).unwrap();
        let v_bf16_buf = device.buffer(cache_len * bf16_row_bytes).unwrap();
        let i8_row_bytes = state_codec_i8_b32_layer_bytes(kv_dim).next_multiple_of(4);
        let i8_scales_off = state_codec_i8_b32_scales_offset(kv_dim);
        let k_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
        let v_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
        {
            let enc = device.encode().unwrap();
            let bf16_shape = StateCodecShape::packed_bf16(cache_len, kv_dim).unwrap();
            encode_state_codec_f32_to_bf16(&enc, bf16_shape, &k_f32_buf, 0, &k_bf16_buf, 0)
                .unwrap();
            encode_state_codec_f32_to_bf16(&enc, bf16_shape, &v_f32_buf, 0, &v_bf16_buf, 0)
                .unwrap();
            let i8_shape = StateCodecShape {
                layers: cache_len,
                elements_per_layer: kv_dim,
                state_layer_bytes: kv_dim * 4,
                encoded_layer_bytes: i8_row_bytes,
            };
            encode_state_codec_quantize_i8_b32(&enc, i8_shape, &k_f32_buf, 0, &k_i8_buf, 0)
                .unwrap();
            encode_state_codec_quantize_i8_b32(&enc, i8_shape, &v_f32_buf, 0, &v_i8_buf, 0)
                .unwrap();
            enc.finish().unwrap();
        }

        // Verify `rows = 5 < 8` fallback via `encode_qsa_attention_direct_gpu`,
        // `rows = 8` (exact 8-row tile), and `rows = 19` (2 full tiles + 3-row tail tile)
        // across both coherent (~87% overlap) and adversarial incoherent (0% overlap) selections.
        for &incoherent in &[false, true] {
            for &rows in &[5usize, 8usize, 19usize] {
                let query_offset = cache_len - rows;
                let mut block_indices = vec![-1i32; rows * block_topk];
                let mut query_ends = Vec::with_capacity(rows);
                let mut complete_counts = Vec::with_capacity(rows);
                for t in 0..rows {
                    let qe = query_offset + t + 1;
                    let complete = qe / block_size;
                    query_ends.push(qe as i32);
                    complete_counts.push(complete);
                    let row_dst = &mut block_indices[t * block_topk..(t + 1) * block_topk];
                    if incoherent {
                        // Completely disjoint blocks per row `t % 8` inside `[0..512)`!
                        let lane = t % 8;
                        for (s, slot) in row_dst.iter_mut().enumerate() {
                            let blk = s * 8 + lane;
                            assert!(blk < complete && blk < total_blocks);
                            *slot = blk as i32;
                        }
                    } else {
                        // ~87.5% shared blocks across consecutive rows + sliding local tail.
                        let shared = block_topk - 8;
                        for (s, slot) in row_dst.iter_mut().enumerate().take(shared) {
                            *slot = (s * 7) as i32;
                        }
                        for s in 0..8 {
                            row_dst[shared + s] = (shared * 7 + t * 2 + s) as i32;
                        }
                        row_dst.sort_unstable();
                    }
                }
                let sel = QsaSelection {
                    tokens: rows,
                    block_topk,
                    compress_ratio: block_size,
                    block_indices: block_indices.clone(),
                    query_ends: query_ends.clone(),
                    complete_counts,
                    use_sparse: true,
                };

                let q_attn = det_vec(
                    rows * num_q_heads * head_dim,
                    8500 + (rows as u64) * 10 + u64::from(incoherent),
                    0.45,
                );
                let cpu_out = qsa_block_sparse_gqa_cpu(
                    &q_attn,
                    &k_f32,
                    &v_f32,
                    &sel,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                )
                .unwrap();

                let q_buf = buffer_from_f32(&device, &q_attn).unwrap();
                let blk_u32: Vec<u32> = block_indices.iter().map(|&b| b as u32).collect();
                let qe_u32: Vec<u32> = query_ends.iter().map(|&q| q as u32).collect();
                let blk_buf = buffer_from_u32(&device, &blk_u32).unwrap();
                let qe_buf = buffer_from_u32(&device, &qe_u32).unwrap();
                let out_direct = device.buffer(q_attn.len() * 4).unwrap();
                let out_m1 = device.buffer(q_attn.len() * 4).unwrap();
                let out_r8 = device.buffer(q_attn.len() * 4).unwrap();
                let max_split_slots = 8 * rows * num_q_heads;
                let probe_shape = BlockSparseGqaDirectShape::new(
                    rows,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    block_topk,
                    block_size,
                    cache_len,
                    KvFormat::Int8,
                    i8_row_bytes,
                    i8_scales_off,
                    scale,
                )
                .unwrap();
                let partial_bytes = block_sparse_split_partial_bytes(max_split_slots, head_dim)
                    .max(block_sparse_r8_partial_bytes(probe_shape, 4));
                let partial_buf = device.buffer(partial_bytes).unwrap();
                let meta_buf = device
                    .buffer(block_sparse_split_meta_bytes(max_split_slots))
                    .unwrap();

                for &(kv_fmt, kv_rb, sc_off, k_b, v_b, tol_fp64) in &[
                    (
                        KvFormat::Bf16,
                        bf16_row_bytes,
                        0usize,
                        &k_bf16_buf,
                        &v_bf16_buf,
                        2.0e-3f32,
                    ),
                    (
                        KvFormat::Int8,
                        i8_row_bytes,
                        i8_scales_off,
                        &k_i8_buf,
                        &v_i8_buf,
                        4.0e-3f32,
                    ),
                ] {
                    let shape = BlockSparseGqaDirectShape::new(
                        rows,
                        num_q_heads,
                        num_kv_heads,
                        head_dim,
                        block_topk,
                        block_size,
                        cache_len,
                        kv_fmt,
                        kv_rb,
                        sc_off,
                        scale,
                    )
                    .unwrap();

                    // 1. Auto-routed `encode_qsa_attention_direct_gpu` (`rows < 8` -> M_tok=1, `rows >= 8` -> r8).
                    let enc = device.encode().unwrap();
                    encode_qsa_attention_direct_gpu(
                        &enc,
                        rows,
                        num_q_heads,
                        num_kv_heads,
                        head_dim,
                        block_topk,
                        block_size,
                        cache_len,
                        kv_fmt,
                        kv_rb,
                        sc_off,
                        scale,
                        &q_buf,
                        k_b,
                        v_b,
                        &blk_buf,
                        &qe_buf,
                        &out_direct,
                        &partial_buf,
                        &meta_buf,
                        max_split_slots,
                    )
                    .unwrap();
                    // 2. Reference `M_tok = 1` TensorOps (`splits = 1`).
                    encode_block_sparse_gqa_tensor(
                        &enc,
                        shape,
                        &q_buf,
                        k_b,
                        v_b,
                        &blk_buf,
                        &qe_buf,
                        &out_m1,
                        &partial_buf,
                        &meta_buf,
                        1,
                        block_topk,
                    )
                    .unwrap();
                    enc.finish().unwrap();

                    let got_direct = read_buffer_f32(&out_direct, q_attn.len()).unwrap();
                    let got_m1 = read_buffer_f32(&out_m1, q_attn.len()).unwrap();
                    let direct_vs_fp64 = max_abs_diff(&got_direct, &cpu_out);
                    assert!(
                        direct_vs_fp64 < tol_fp64,
                        "direct QSA (rows={rows}, incoherent={incoherent}, {kv_fmt:?}) vs FP64 diff {direct_vs_fp64} >= {tol_fp64}"
                    );

                    // 3. Explicit `r8` tile-union across `splits = 1` and `splits = 4`:
                    //    must match `M_tok = 1` within FP32 online-softmax reassociation (< 5e-5)
                    //    even on 100% disjoint incoherent prompts!
                    for &splits in &[1usize, 4usize] {
                        let bps = total_blocks.div_ceil(splits).max(1);
                        let enc = device.encode().unwrap();
                        encode_block_sparse_gqa_tensor_r8(
                            &enc,
                            shape,
                            &q_buf,
                            k_b,
                            v_b,
                            &blk_buf,
                            &qe_buf,
                            &out_r8,
                            &partial_buf,
                            &meta_buf,
                            splits,
                            bps,
                        )
                        .unwrap();
                        enc.finish().unwrap();

                        let got_r8 = read_buffer_f32(&out_r8, q_attn.len()).unwrap();
                        let r8_vs_m1 = max_abs_diff(&got_r8, &got_m1);
                        let r8_vs_fp64 = max_abs_diff(&got_r8, &cpu_out);
                        // `splits == 1` uses the identical global-max BF16 `P` rounding as `M_tok = 1`;
                        // `splits > 1` rounds BF16 `P` against split-local maxima (~1 BF16 ULP * P).
                        let m1_tol = if splits == 1 { 5e-5 } else { 5e-4 };
                        assert!(
                            r8_vs_m1 < m1_tol,
                            "r8 vs M_tok=1 equivalence failed (rows={rows}, incoherent={incoherent}, splits={splits}, {kv_fmt:?}): max_abs_diff={r8_vs_m1}"
                        );
                        assert!(
                            r8_vs_fp64 < tol_fp64,
                            "r8 vs FP64 failed (rows={rows}, incoherent={incoherent}, splits={splits}, {kv_fmt:?}): max_abs_diff={r8_vs_fp64} >= {tol_fp64}"
                        );
                    }
                }
            }
        }

        // Negative control: unaligned 4-byte `q` sub-view must be rejected by `encode_block_sparse_gqa_tensor_r8`.
        let shape_nc = BlockSparseGqaDirectShape::new(
            8,
            num_q_heads,
            num_kv_heads,
            head_dim,
            block_topk,
            block_size,
            cache_len,
            KvFormat::Int8,
            i8_row_bytes,
            i8_scales_off,
            scale,
        )
        .unwrap();
        let q_nc_raw = device.buffer(8 * num_q_heads * head_dim * 4 + 16).unwrap();
        let q_nc_unaligned = q_nc_raw
            .byte_slice(4, 8 * num_q_heads * head_dim * 4)
            .unwrap();
        let dummy_blk = device.buffer(8 * block_topk * 4).unwrap();
        let dummy_qe = device.buffer(8 * 4).unwrap();
        let dummy_out = device.buffer(8 * num_q_heads * head_dim * 4).unwrap();
        let dummy_partial = device
            .buffer(block_sparse_r8_partial_bytes(shape_nc, 1))
            .unwrap();
        let dummy_meta = device.buffer(8 * num_q_heads * 8).unwrap();
        let bad_enc = device.encode().unwrap();
        assert!(
            encode_block_sparse_gqa_tensor_r8(
                &bad_enc,
                shape_nc,
                &q_nc_unaligned,
                &k_i8_buf,
                &v_i8_buf,
                &dummy_blk,
                &dummy_qe,
                &dummy_out,
                &dummy_partial,
                &dummy_meta,
                1,
                total_blocks,
            )
            .is_err(),
            "encode_block_sparse_gqa_tensor_r8 must reject non-16B-aligned q sub-view"
        );
        let _ = bad_enc.finish();
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_r8_large_disjoint_union_and_block_size_8() {
        use crate::hc::{buffer_from_f32, buffer_from_u32, read_buffer_f32};
        use metal::nn::gated_hc::{
            block_sparse_r8_partial_bytes, encode_block_sparse_gqa_tensor,
            encode_block_sparse_gqa_tensor_r8,
        };
        use metal::nn::{
            block_sparse_split_meta_bytes, encode_state_codec_quantize_i8_b32,
            state_codec_i8_b32_layer_bytes, state_codec_i8_b32_scales_offset, Device,
            StateCodecShape, STATE_CODEC_KERNELS,
        };

        let mut kernels = required_qsa_kernels();
        kernels.extend_from_slice(STATE_CODEC_KERNELS);
        let device = Device::open(&kernels).expect("open device for r8 large-union parity");
        if !device.supports_block_sparse_tensor() {
            return;
        }

        let num_q_heads = 16usize;
        let num_kv_heads = 2usize;
        let head_dim = 256usize;
        let kv_dim = num_kv_heads * head_dim;
        let rows = 8usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let i8_row_bytes = state_codec_i8_b32_layer_bytes(kv_dim).next_multiple_of(4);
        let i8_scales_off = state_codec_i8_b32_scales_offset(kv_dim);

        // Case A: 100% disjoint union > 928 blocks (`topk = 160` x 8 rows = 1,280 blocks, `block_size = 4`).
        // Case B: `block_size = 8` with partial causal tail and mixed disjoint blocks.
        for &(block_size, block_topk, cache_len) in &[
            (4usize, 160usize, 5_200usize),
            (8usize, 64usize, 4_160usize),
        ] {
            let total_blocks = cache_len / block_size;
            let k_f32 = det_vec(cache_len * kv_dim, 8701 + block_size as u64, 0.35);
            let v_f32 = det_vec(cache_len * kv_dim, 8702 + block_size as u64, 0.35);
            let k_f32_buf = buffer_from_f32(&device, &k_f32).unwrap();
            let v_f32_buf = buffer_from_f32(&device, &v_f32).unwrap();
            let k_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
            let v_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
            {
                let enc = device.encode().unwrap();
                let i8_shape = StateCodecShape {
                    layers: cache_len,
                    elements_per_layer: kv_dim,
                    state_layer_bytes: kv_dim * 4,
                    encoded_layer_bytes: i8_row_bytes,
                };
                encode_state_codec_quantize_i8_b32(&enc, i8_shape, &k_f32_buf, 0, &k_i8_buf, 0)
                    .unwrap();
                encode_state_codec_quantize_i8_b32(&enc, i8_shape, &v_f32_buf, 0, &v_i8_buf, 0)
                    .unwrap();
                enc.finish().unwrap();
            }

            let query_offset = cache_len - rows - 1; // force non-aligned partial tail block
            let mut block_indices = vec![0u32; rows * block_topk];
            let mut query_ends = Vec::with_capacity(rows);
            for t in 0..rows {
                let qe = query_offset + t + 1;
                let complete = qe / block_size;
                query_ends.push(qe as u32);
                let dst = &mut block_indices[t * block_topk..(t + 1) * block_topk];
                for (s, slot) in dst.iter_mut().enumerate() {
                    let blk = s * 8 + t;
                    assert!(blk < complete && blk < total_blocks);
                    *slot = blk as u32;
                }
            }

            let q_vec = det_vec(rows * num_q_heads * head_dim, 8710 + block_size as u64, 0.4);
            let q_buf = buffer_from_f32(&device, &q_vec).unwrap();
            let blk_buf = buffer_from_u32(&device, &block_indices).unwrap();
            let qe_buf = buffer_from_u32(&device, &query_ends).unwrap();
            let out_m1 = device.buffer(q_vec.len() * 4).unwrap();
            let out_r8 = device.buffer(q_vec.len() * 4).unwrap();
            let shape = BlockSparseGqaDirectShape::new(
                rows,
                num_q_heads,
                num_kv_heads,
                head_dim,
                block_topk,
                block_size,
                cache_len,
                KvFormat::Int8,
                i8_row_bytes,
                i8_scales_off,
                scale,
            )
            .unwrap();
            let partial_buf = device
                .buffer(block_sparse_r8_partial_bytes(shape, 4).max(q_vec.len() * 4))
                .unwrap();
            let meta_buf = device
                .buffer(block_sparse_split_meta_bytes(4 * rows * num_q_heads))
                .unwrap();

            let enc = device.encode().unwrap();
            encode_block_sparse_gqa_tensor(
                &enc,
                shape,
                &q_buf,
                &k_i8_buf,
                &v_i8_buf,
                &blk_buf,
                &qe_buf,
                &out_m1,
                &partial_buf,
                &meta_buf,
                1,
                block_topk,
            )
            .unwrap();
            encode_block_sparse_gqa_tensor_r8(
                &enc,
                shape,
                &q_buf,
                &k_i8_buf,
                &v_i8_buf,
                &blk_buf,
                &qe_buf,
                &out_r8,
                &partial_buf,
                &meta_buf,
                1,
                total_blocks,
            )
            .unwrap();
            enc.finish().unwrap();

            let got_m1 = read_buffer_f32(&out_m1, q_vec.len()).unwrap();
            let got_r8 = read_buffer_f32(&out_r8, q_vec.len()).unwrap();
            let diff = max_abs_diff(&got_r8, &got_m1);
            assert!(
                diff < 5e-5,
                "r8 large-union/block_size={block_size} (topk={block_topk}) vs M_tok=1 diff={diff}"
            );
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn bench_qsa_49k_prefill_r8_tile_union_vs_m1() {
        use std::collections::BTreeSet;

        use crate::hc::{buffer_from_f32, buffer_from_u32, read_buffer_f32};
        use metal::nn::gated_hc::{
            block_sparse_r8_partial_bytes, encode_block_sparse_gqa_tensor,
            encode_block_sparse_gqa_tensor_r8,
        };
        use metal::nn::{state_codec_i8_b32_layer_bytes, state_codec_i8_b32_scales_offset, Device};

        let device =
            Device::open(&required_qsa_kernels()).expect("open device for 49K QSA benchmark");
        if !device.supports_block_sparse_tensor() {
            return;
        }

        // Exact 49K cold-prefill chunk geometry on Qwen4-35B-A3B (`10` QSA layers,
        // `cache_len = 49,152`, `chunk_rows = 2,048`, `16Q / 2KV`, `HD = 256`,
        // `compress_ratio = 4`, `token_budget = 2,048` -> `block_topk = 512`, `Int8` KV,
        // `indexer_heads = 4`, `indexer_head_dim = 128`, `rotary_dim = 64`).
        let num_layers = 10usize;
        let cache_len = 49_152usize;
        let rows = 2_048usize;
        let query_offset = cache_len - rows;
        let num_q_heads = 16usize;
        let num_kv_heads = 2usize;
        let head_dim = 256usize;
        let kv_dim = num_kv_heads * head_dim;
        let block_size = 4usize;
        let block_topk = 512usize;
        let total_blocks = cache_len / block_size; // 12,288
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let i8_row_bytes = state_codec_i8_b32_layer_bytes(kv_dim).next_multiple_of(4);
        let i8_scales_off = state_codec_i8_b32_scales_offset(kv_dim);

        // Build 10 distinct `(K_l, V_l)` 49K Int8 KV buffers (`535 MiB` total >> SLC)
        // and 10 distinct `Q_l` buffers (`335 MiB` total >> SLC) so neither KV nor Q
        // stays artificially warm across the 10 QSA layers.
        let mut kv_template = vec![0u8; cache_len * i8_row_bytes];
        let mut rng = 0x494B_0001u64;
        for row in 0..cache_len {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let base = row * i8_row_bytes;
            let fill = ((rng >> 32) as i8).clamp(-64, 64) as u8;
            kv_template[base..base + kv_dim].fill(fill);
            let sc_bits = f32_to_bf16_rne(0.008f32).to_le_bytes();
            for g in 0..(kv_dim / 32) {
                let off = base + i8_scales_off + g * 2;
                kv_template[off] = sc_bits[0];
                kv_template[off + 1] = sc_bits[1];
            }
        }
        let mut k_layers = Vec::with_capacity(num_layers);
        let mut v_layers = Vec::with_capacity(num_layers);
        let mut q_layers = Vec::with_capacity(num_layers);
        let q_vec = det_vec(rows * num_q_heads * head_dim, 8901, 0.35);
        for l in 0..num_layers {
            kv_template[0] = (l as u8).wrapping_add(1);
            k_layers.push(device.buffer_from_bytes(&kv_template).unwrap());
            kv_template[0] = (l as u8).wrapping_add(33);
            v_layers.push(device.buffer_from_bytes(&kv_template).unwrap());
            q_layers.push(buffer_from_f32(&device, &q_vec).unwrap());
        }
        drop(kv_template);

        // Coherent 49K prompt block selection with strictly unique ascending block IDs
        // per row (~85% shared across an 8-row tile -> ~590 unioned blocks vs 4,096 reads):
        let mut block_indices = vec![0u32; rows * block_topk];
        let mut query_ends = Vec::with_capacity(rows);
        for t in 0..rows {
            let qe = query_offset + t + 1;
            let complete = qe / block_size;
            query_ends.push(qe as u32);
            let tile_id = t / 8;
            let tile_complete_floor = (query_offset + tile_id * 8 + 1) / block_size;
            let span = tile_complete_floor - 128;

            let mut set = BTreeSet::new();
            for s in 0..32usize {
                set.insert(s as u32);
            }
            for s in 0..56usize {
                set.insert((complete - 64 + (t % 8) + s) as u32);
            }
            let tile_seed = (tile_id.wrapping_mul(7919)) ^ 0x5A17;
            let mut s = 0usize;
            while set.len() < 32 + 56 + 412 {
                let h = (tile_seed.wrapping_add(s.wrapping_mul(2654435761))) % span;
                set.insert((32 + h) as u32);
                s += 1;
            }
            let tok_seed = (t.wrapping_mul(104729)) ^ 0xC3E1;
            let mut ts = 0usize;
            while set.len() < block_topk {
                let h = (tok_seed.wrapping_add(ts.wrapping_mul(2246822519))) % span;
                set.insert((32 + h) as u32);
                ts += 1;
            }
            let dst = &mut block_indices[t * block_topk..(t + 1) * block_topk];
            for (slot, &bid) in dst.iter_mut().zip(set.iter()) {
                *slot = bid;
            }
        }

        let blk_buf = buffer_from_u32(&device, &block_indices).unwrap();
        let qe_buf = buffer_from_u32(&device, &query_ends).unwrap();
        let out_m1 = device.buffer(q_vec.len() * 4).unwrap();
        let out_r8 = device.buffer(q_vec.len() * 4).unwrap();

        let shape = BlockSparseGqaDirectShape::new(
            rows,
            num_q_heads,
            num_kv_heads,
            head_dim,
            block_topk,
            block_size,
            cache_len,
            KvFormat::Int8,
            i8_row_bytes,
            i8_scales_off,
            scale,
        )
        .unwrap();
        let partial_bytes = block_sparse_r8_partial_bytes(shape, 1).max(q_vec.len() * 4);
        let partial_buf = device.buffer(partial_bytes).unwrap();
        let meta_buf = device.buffer(rows * num_q_heads * 8).unwrap();

        // 1. Kernel-only 49K sparse GQA comparison (`M_tok = 1` vs `r8` tile-union).
        let run_gqa_10_layers = |use_r8: bool| -> f64 {
            let enc = device.encode().unwrap();
            for l in 0..num_layers {
                if use_r8 {
                    encode_block_sparse_gqa_tensor_r8(
                        &enc,
                        shape,
                        &q_layers[l],
                        &k_layers[l],
                        &v_layers[l],
                        &blk_buf,
                        &qe_buf,
                        &out_r8,
                        &partial_buf,
                        &meta_buf,
                        1,
                        total_blocks,
                    )
                    .unwrap();
                } else {
                    encode_block_sparse_gqa_tensor(
                        &enc,
                        shape,
                        &q_layers[l],
                        &k_layers[l],
                        &v_layers[l],
                        &blk_buf,
                        &qe_buf,
                        &out_m1,
                        &partial_buf,
                        &meta_buf,
                        1,
                        block_topk,
                    )
                    .unwrap();
                }
            }
            let timing = enc.finish_timed().unwrap();
            (timing.gpu_end_seconds - timing.gpu_start_seconds) * 1000.0
        };

        let _ = run_gqa_10_layers(false);
        let _ = run_gqa_10_layers(true);
        let mut gqa_m1_ms = f64::INFINITY;
        let mut gqa_r8_ms = f64::INFINITY;
        for _ in 0..3 {
            gqa_m1_ms = gqa_m1_ms.min(run_gqa_10_layers(false));
            gqa_r8_ms = gqa_r8_ms.min(run_gqa_10_layers(true));
        }

        // Verify numerical equivalence across ALL 2,048 rows x 16 heads x 256 dims.
        let got_m1 = read_buffer_f32(&out_m1, q_vec.len()).unwrap();
        let got_r8 = read_buffer_f32(&out_r8, q_vec.len()).unwrap();
        let diff_49k = max_abs_diff(&got_r8, &got_m1);
        let gqa_speedup = gqa_m1_ms / gqa_r8_ms.max(1e-6);

        // 2. Full 49K QSA prefill sublayer (`pool + qprep + indexer_score + topk + sparse_gqa`)
        //    comparing baseline FP32 indexer + `M_tok = 1` vs BF16 TensorOps indexer + `r8`.
        let idx_cfg = QsaIndexerConfig {
            num_heads: 4,
            kv_heads: 1,
            head_dim: 128,
            rotary_dim: 64,
            compress_ratio: 4,
            token_budget: 2_048,
            rms_norm_eps: 1e-6,
            rope_theta: 1e7,
            mrope_section: [11, 11, 10],
        };
        let chunk_blocks = rows / block_size; // 512 new blocks pooled in this 2K chunk
        let selector =
            build_interleaved_mrope_selector(idx_cfg.mrope_section, idx_cfg.rotary_dim).unwrap();
        let sel_buf = device.buffer_from_bytes(&selector).unwrap();
        let norm_w_f32 = vec![1.0f32; idx_cfg.head_dim];
        let norm_w_buf = buffer_from_f32(&device, &norm_w_f32).unwrap();
        let norm_w_tiled_f32 = vec![1.0f32; idx_cfg.num_heads * idx_cfg.head_dim];
        let norm_w_tiled_buf = buffer_from_f32(&device, &norm_w_tiled_f32).unwrap();
        let pos_vec: Vec<u32> = (0..(cache_len * 3)).map(|i| (i / 3) as u32).collect();
        let pos_buf = buffer_from_u32(&device, &pos_vec).unwrap();
        let blk_pos_vec: Vec<u32> = (0..(total_blocks * 3))
            .map(|i| ((i / 3) * block_size) as u32)
            .collect();
        let blk_pos_buf = buffer_from_u32(&device, &blk_pos_vec).unwrap();

        // FP32 indexer buffers
        let raw_k_f32 = det_vec(rows * idx_cfg.head_dim, 9102, 0.3);
        let raw_k_f32_buf = buffer_from_f32(&device, &raw_k_f32).unwrap();
        let pooled_scratch_f32 = device.buffer(chunk_blocks * idx_cfg.head_dim * 4).unwrap();
        let normed_scratch_f32 = device.buffer(chunk_blocks * idx_cfg.head_dim * 4).unwrap();
        let pooled_keys_f32 = device.buffer(total_blocks * idx_cfg.head_dim * 4).unwrap();
        let idx_q_f32 = buffer_from_f32(&device, &det_vec(rows * 4 * 128, 9101, 0.3)).unwrap();
        let idx_q_norm_f32 = device.buffer(rows * 4 * 128 * 4).unwrap();
        let idx_q_rot_f32 = device.buffer(rows * 4 * 128 * 4).unwrap();
        let scores_buf = device.buffer(rows * total_blocks * 4).unwrap();
        let topk_blk_out = device.buffer(rows * block_topk * 4).unwrap();
        let topk_qe_out = device.buffer(rows * 4).unwrap();

        // BF16 indexer buffers (`RawBf16Act`)
        let raw_k_bf16_bytes: Vec<u8> = raw_k_f32
            .iter()
            .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
            .collect();
        let raw_k_bf16 = RawBf16Act::unpadded(
            device.buffer_from_bytes(&raw_k_bf16_bytes).unwrap(),
            rows,
            idx_cfg.head_dim,
        )
        .unwrap();
        let pooled_keys_bf16 = RawBf16Act::unpadded(
            device.buffer(total_blocks * idx_cfg.head_dim * 2).unwrap(),
            total_blocks,
            idx_cfg.head_dim,
        )
        .unwrap();
        let idx_q_f32_act = F32Act::new(idx_q_f32.clone(), rows, 4 * 128).unwrap();
        let idx_q_rot_bf16 =
            RawBf16Act::unpadded(device.buffer(rows * 4 * 128 * 2).unwrap(), rows, 4 * 128)
                .unwrap();

        let run_full_qsa_10_layers = |use_p1: bool| -> f64 {
            let enc = device.encode().unwrap();
            for l in 0..num_layers {
                if use_p1 {
                    encode_qsa_pool_blocks_bf16_gpu(
                        &enc,
                        &idx_cfg,
                        chunk_blocks,
                        0,
                        total_blocks - chunk_blocks,
                        &raw_k_bf16,
                        &norm_w_buf,
                        &blk_pos_buf,
                        &sel_buf,
                        &pooled_keys_bf16,
                    )
                    .unwrap();
                    encode_qsa_indexer_score_f32q_bf16_gpu(
                        &enc,
                        &idx_cfg,
                        rows,
                        total_blocks,
                        query_offset,
                        &idx_q_f32_act,
                        &norm_w_buf,
                        false,
                        &pos_buf,
                        &sel_buf,
                        &idx_q_rot_bf16,
                        &pooled_keys_bf16,
                        &scores_buf,
                    )
                    .unwrap();
                    encode_qsa_topk_gpu_with_limit(
                        &enc,
                        &idx_cfg,
                        block_topk,
                        rows,
                        total_blocks,
                        query_offset,
                        false,
                        &scores_buf,
                        &topk_blk_out,
                        &topk_qe_out,
                    )
                    .unwrap();
                    encode_block_sparse_gqa_tensor_r8(
                        &enc,
                        shape,
                        &q_layers[l],
                        &k_layers[l],
                        &v_layers[l],
                        &blk_buf,
                        &qe_buf,
                        &out_r8,
                        &partial_buf,
                        &meta_buf,
                        1,
                        total_blocks,
                    )
                    .unwrap();
                } else {
                    encode_qsa_pool_blocks_gpu(
                        &enc,
                        &idx_cfg,
                        chunk_blocks,
                        0,
                        total_blocks - chunk_blocks,
                        total_blocks,
                        &raw_k_f32_buf,
                        &norm_w_buf,
                        &blk_pos_buf,
                        &sel_buf,
                        &pooled_scratch_f32,
                        &normed_scratch_f32,
                        &pooled_keys_f32,
                    )
                    .unwrap();
                    encode_qsa_indexer_score_gpu(
                        &enc,
                        &idx_cfg,
                        rows,
                        total_blocks,
                        query_offset,
                        cache_len,
                        &idx_q_f32,
                        &norm_w_tiled_buf,
                        &pos_buf,
                        &sel_buf,
                        &idx_q_norm_f32,
                        &idx_q_rot_f32,
                        &pooled_keys_f32,
                        &scores_buf,
                    )
                    .unwrap();
                    encode_qsa_topk_gpu_with_limit(
                        &enc,
                        &idx_cfg,
                        block_topk,
                        rows,
                        total_blocks,
                        query_offset,
                        false,
                        &scores_buf,
                        &topk_blk_out,
                        &topk_qe_out,
                    )
                    .unwrap();
                    encode_block_sparse_gqa_tensor(
                        &enc,
                        shape,
                        &q_layers[l],
                        &k_layers[l],
                        &v_layers[l],
                        &blk_buf,
                        &qe_buf,
                        &out_m1,
                        &partial_buf,
                        &meta_buf,
                        1,
                        block_topk,
                    )
                    .unwrap();
                }
            }
            let timing = enc.finish_timed().unwrap();
            (timing.gpu_end_seconds - timing.gpu_start_seconds) * 1000.0
        };

        let _ = run_full_qsa_10_layers(false);
        let _ = run_full_qsa_10_layers(true);
        let mut full_m1_ms = f64::INFINITY;
        let mut full_r8_ms = f64::INFINITY;
        for _ in 0..3 {
            full_m1_ms = full_m1_ms.min(run_full_qsa_10_layers(false));
            full_r8_ms = full_r8_ms.min(run_full_qsa_10_layers(true));
        }
        let full_speedup = full_m1_ms / full_r8_ms.max(1e-6);

        let max_tg = device
            .max_threads_per_threadgroup("block_sparse_gqa_tensor_hd256_int8_r8")
            .unwrap_or(0);
        // Sub-stage timing breakdown (10 layers) to verify where time is spent:
        let time_stage = |f: &dyn Fn(&metal::nn::Encoder<'_>)| -> f64 {
            let enc = device.encode().unwrap();
            for _ in 0..num_layers {
                f(&enc);
            }
            let t = enc.finish_timed().unwrap();
            (t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0
        };
        let t_idx_f32 = time_stage(&|enc| {
            encode_qsa_pool_blocks_gpu(
                enc,
                &idx_cfg,
                chunk_blocks,
                0,
                total_blocks - chunk_blocks,
                total_blocks,
                &raw_k_f32_buf,
                &norm_w_buf,
                &blk_pos_buf,
                &sel_buf,
                &pooled_scratch_f32,
                &normed_scratch_f32,
                &pooled_keys_f32,
            )
            .unwrap();
            encode_qsa_indexer_score_gpu(
                enc,
                &idx_cfg,
                rows,
                total_blocks,
                query_offset,
                cache_len,
                &idx_q_f32,
                &norm_w_tiled_buf,
                &pos_buf,
                &sel_buf,
                &idx_q_norm_f32,
                &idx_q_rot_f32,
                &pooled_keys_f32,
                &scores_buf,
            )
            .unwrap();
        });
        let t_idx_bf16 = time_stage(&|enc| {
            encode_qsa_pool_blocks_bf16_gpu(
                enc,
                &idx_cfg,
                chunk_blocks,
                0,
                total_blocks - chunk_blocks,
                &raw_k_bf16,
                &norm_w_buf,
                &blk_pos_buf,
                &sel_buf,
                &pooled_keys_bf16,
            )
            .unwrap();
            encode_qsa_indexer_score_f32q_bf16_gpu(
                enc,
                &idx_cfg,
                rows,
                total_blocks,
                query_offset,
                &idx_q_f32_act,
                &norm_w_buf,
                false,
                &pos_buf,
                &sel_buf,
                &idx_q_rot_bf16,
                &pooled_keys_bf16,
                &scores_buf,
            )
            .unwrap();
        });
        let t_topk = time_stage(&|enc| {
            encode_qsa_topk_gpu_with_limit(
                enc,
                &idx_cfg,
                block_topk,
                rows,
                total_blocks,
                query_offset,
                false,
                &scores_buf,
                &topk_blk_out,
                &topk_qe_out,
            )
            .unwrap();
        });
        eprintln!(
            "[MEASURED] 49K QSA 2048-tok x 10L Int8 prefill GPU time:\n  - sparse GQA kernel only: M_tok=1 = {gqa_m1_ms:.2} ms, r8 = {gqa_r8_ms:.2} ms -> {gqa_speedup:.2}x (full-2048-row max_diff={diff_49k:.2e}, max_tg={max_tg})\n  - indexer (pool+qprep+score): FP32 = {t_idx_f32:.2} ms, BF16 TensorOps = {t_idx_bf16:.2} ms -> {:.2}x (topk = {t_topk:.2} ms)\n  - full QSA prefill (pool + indexer + topk + sparse GQA): FP32+M_tok=1 = {full_m1_ms:.2} ms, BF16+r8 = {full_r8_ms:.2} ms -> {full_speedup:.2}x",
            t_idx_f32 / t_idx_bf16.max(1e-6)
        );
        assert!(
            diff_49k < 5e-5,
            "49K QSA r8 vs M_tok=1 full-2048-row numerical parity failed: max_abs_diff={diff_49k}"
        );
    }
}
