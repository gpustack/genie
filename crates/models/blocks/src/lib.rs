#![forbid(unsafe_code)]

//! Reusable, model-agnostic neural building blocks for looped, hybrid-window,
//! sparse-MoE, short-convolution, and depth-residual transformer architectures.
//!
//! Every module in this crate is pure safe Rust with no GPU or model-specific
//! dependencies:
//! - [`looped`] — virtual-to-physical loop schedules, residency weighting, and
//!   rank-`R` tanh gain/forget message controllers.
//! - [`swa`] — ring-indexed sliding-window KV caches with zero-replay
//!   speculative rollback, L2 clipping, log-position scaling, attention sinks,
//!   and relative positional GQA reference execution.
//! - [`moe`] — sigmoid/softmax top-`k` routing with deterministic tie-breaking,
//!   zero-atomic expert dispatch planning, `SwiGLU` / `SITU` activations, and
//!   grouped sparse MoE execution.
//! - [`moe_cache`] — UMA residency planning, visit-weighted layer slot
//!   budgeting, scan-resistant eviction, and epoch-pinned wave scheduling for
//!   streamed sparse MoE models.
//! - [`shortconv`] — causal depthwise short convolution over static and
//!   optional head-shared dynamic taps with an `O(1)` speculative verify ring.
//! - [`attn_res`] — block depth attention residuals (`AttnRes`) mixing normed
//!   checkpoint blocks against learned per-layer queries.
//! - [`ihc`] — multi-stream Implicit Hyper-Connections (`iHC`) pre/post/head
//!   reductions and residual stream helpers.
//! - [`engram`] — deterministic N-gram Engram rolling-XOR hashing (linear &
//!   speculative tree), bounded host-RAM Clock LRU row cache, and CPU apply
//!   reference.

pub mod attn_res;
pub mod engram;
pub mod ihc;
pub mod looped;
pub mod moe;
pub mod moe_cache;
pub mod shortconv;
pub mod swa;

pub use engram::{
    bf16_to_f32, derive_engram_multipliers, engram_apply, engram_gate_apply, engram_norm_rows,
    f32_to_bf16, mask_engram_valid, mask_engram_valid_token_id, EngramApplyWeights,
    EngramCacheStats, EngramClockCache, EngramError, EngramHasher, EngramModuleSpec, EngramRowKey,
    DEFAULT_ENGRAM_HEADS, DEFAULT_ENGRAM_HEADS_PER_NGRAM, DEFAULT_ENGRAM_NGRAM_SIZE,
    ENGRAM_CACHE_SLOT_BYTES, ENGRAM_EPS, ENGRAM_GATE_FLOOR, ENGRAM_ROW_DIM, ENGRAM_SEED_STRIDE,
};
pub use ihc::{
    hc_expand_streams, hc_head, hc_post, hc_post_in_place, hc_pre, IhcConfig, IhcError,
    DEFAULT_HC_EPS, DEFAULT_HC_MAGNITUDE, DEFAULT_HC_MULT, DEFAULT_HC_RMS_NORM_EPS,
};

pub use moe_cache::{
    plan_moe_residency, visit_weights_from_schedule, ExpertHotsetProfile, ExpertHotsetTracker,
    ExpertResidencyMode, ExpertResidencyPolicy, LayerExpertSpec, LayerHotset, MoeCacheError,
    MoeLayerCache, StreamedWavePlan, UmaResidencyInputs, UmaResidencyPlan, EXPERT_HOTSET_FILENAME,
    EXPERT_HOTSET_SAVE_INTERVAL, EXPERT_HOTSET_VERSION, MIN_EXPERT_HOTSET_TOKENS, SLOT_ABSENT,
};

use std::fmt;

/// Numerical validation errors shared by normalization helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormError {
    /// Vector dimension must be non-zero.
    ZeroDimension,
    /// Input, weight, or output slice length disagreed with `dim`.
    LengthMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// `eps` must be finite and strictly positive.
    InvalidEpsilon,
}

impl fmt::Display for NormError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension => formatter.write_str("RMSNorm dimension must be non-zero"),
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(
                formatter,
                "RMSNorm {field} length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidEpsilon => {
                formatter.write_str("RMSNorm eps must be finite and strictly positive")
            }
        }
    }
}

impl std::error::Error for NormError {}

/// Compute root-mean-square normalization in `f64` accumulation, optionally
/// scaling by `weight`.
pub fn rms_norm_f32(
    x: &[f32],
    weight: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) -> Result<(), NormError> {
    let dim = x.len();
    if dim == 0 {
        return Err(NormError::ZeroDimension);
    }
    if out.len() != dim {
        return Err(NormError::LengthMismatch {
            field: "out",
            expected: dim,
            actual: out.len(),
        });
    }
    if let Some(w) = weight {
        if w.len() != dim {
            return Err(NormError::LengthMismatch {
                field: "weight",
                expected: dim,
                actual: w.len(),
            });
        }
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(NormError::InvalidEpsilon);
    }

    let sum_sq: f64 = x
        .iter()
        .map(|&v| {
            let vf = f64::from(v);
            vf * vf
        })
        .sum();
    let inv_rms = 1.0 / (sum_sq / (dim as f64) + f64::from(eps)).sqrt();

    match weight {
        Some(w) => {
            for ((dst, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
                *dst = (f64::from(xv) * inv_rms * f64::from(wv)) as f32;
            }
        }
        None => {
            for (dst, &xv) in out.iter_mut().zip(x.iter()) {
                *dst = (f64::from(xv) * inv_rms) as f32;
            }
        }
    }
    Ok(())
}

/// Exact `f64` root-mean-square normalization oracle.
pub fn rms_norm_f64(
    x: &[f64],
    weight: Option<&[f64]>,
    eps: f64,
    out: &mut [f64],
) -> Result<(), NormError> {
    let dim = x.len();
    if dim == 0 {
        return Err(NormError::ZeroDimension);
    }
    if out.len() != dim {
        return Err(NormError::LengthMismatch {
            field: "out",
            expected: dim,
            actual: out.len(),
        });
    }
    if let Some(w) = weight {
        if w.len() != dim {
            return Err(NormError::LengthMismatch {
                field: "weight",
                expected: dim,
                actual: w.len(),
            });
        }
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(NormError::InvalidEpsilon);
    }

    let sum_sq: f64 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (sum_sq / (dim as f64) + eps).sqrt();
    match weight {
        Some(w) => {
            for ((dst, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
                *dst = xv * inv_rms * wv;
            }
        }
        None => {
            for (dst, &xv) in out.iter_mut().zip(x.iter()) {
                *dst = xv * inv_rms;
            }
        }
    }
    Ok(())
}
