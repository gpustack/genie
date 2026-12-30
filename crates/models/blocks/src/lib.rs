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
pub mod gguf;
pub mod gguf_dequant;
pub mod gguf_tokenizer;
pub mod ihc;
pub mod looped;
pub mod moe;
pub mod moe_cache;
pub mod shortconv;
pub mod swa;

pub use gguf::{
    discover_gguf_shards, discover_gguf_shards_with_auxiliary, is_ple_only_shard,
    DiscoveredGgufShards, GgmlType, GgufError, GgufFile, GgufMetadataArray, GgufMetadataValue,
    GgufShardSet, GgufShardTensor, GgufTensorInfo, GgufValueType, DEFAULT_GGUF_ALIGNMENT,
    GGUF_MAGIC, GGUF_MAX_DIMS, GGUF_VERSION_3, MIN_GGUF_ALIGNMENT, PLE_TENSOR_NAME,
};
pub use gguf_tokenizer::{
    EncodeOptions, GgufPreTokenizer, GgufStreamingDecoder, GgufTokenType, GgufTokenizer,
    GgufTokenizerError,
};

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
    anon_vm_ceiling_bytes, coupon_collector_burst_slots, distribute_layer_slots,
    distribute_layer_slots_with_hotset, hotset_mass_knee_slots, moe_burst_working_set_bytes,
    moe_min_working_set_bytes, moe_sustain_working_set_bytes, os_reserve_bytes, plan_moe_residency,
    plan_moe_residency_context_first, post_context_auto_pool_budget_bytes, safe_uma_budget_bytes,
    static_full_resident_moe_fits, usable_uma_bytes, visit_weights_from_schedule,
    ContextFirstResidencyInputs, ExpertHotsetProfile, ExpertHotsetTracker, ExpertResidencyMode,
    ExpertResidencyPolicy, HotsetKneeInputs, LayerExpertSpec, LayerHotset, LookaheadClaim,
    MoeCacheError, MoeLayerCache, MoeStepWorkload, StepPhase, StreamedWavePlan, UmaResidencyInputs,
    UmaResidencyPlan, DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES, EXPERT_HOTSET_FILENAME,
    EXPERT_HOTSET_SAVE_INTERVAL, EXPERT_HOTSET_VERSION, MIN_EXPERT_HOTSET_TOKENS,
    MIN_OS_RESERVE_BYTES, SLOT_ABSENT,
};

use std::fmt;

/// Aggregate mean threshold above which sampled weights look pre-shifted (`1 + w`)
/// despite structural detection reporting [`NormWeightCentering::ZeroCentered`].
const ZERO_CENTERED_WARN_AVG: f64 = 0.75;
/// Per-tensor mean threshold paired with [`ZERO_CENTERED_WARN_AVG`] (at least
/// 2/3 of sampled tensors must exceed this mean to emit a warning).
const ZERO_CENTERED_WARN_SAMPLE: f32 = 0.65;
/// Aggregate mean threshold below which sampled weights look zero-centered (`w`)
/// despite structural detection reporting [`NormWeightCentering::OneCentered`].
const ONE_CENTERED_WARN_AVG: f64 = 0.25;
/// Per-tensor mean threshold paired with [`ONE_CENTERED_WARN_AVG`] (at least
/// 2/3 of sampled tensors must sit below this mean to emit a warning).
const ONE_CENTERED_WARN_SAMPLE: f32 = 0.25;

/// Storage convention for RMSNorm weights in architectures whose HF reference
/// computes `(1 + w) * rms_norm(x)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormWeightCentering {
    /// Checkpoint stores raw zero-centered `w`; loader must add `+1.0`.
    ZeroCentered,
    /// Checkpoint already stores pre-sanitized `1 + w` (e.g. `mlx_lm.convert`);
    /// loader adds `0.0`.
    OneCentered,
}

impl NormWeightCentering {
    /// Additive load-time shift (`1.0` for zero-centered weights, `0.0` for
    /// already one-centered weights).
    pub const fn load_shift(self) -> f32 {
        match self {
            Self::ZeroCentered => 1.0,
            Self::OneCentered => 0.0,
        }
    }

    /// Whether loading must add `+1.0` to convert stored weights into the
    /// one-centered `1 + w` form expected by standard RMSNorm kernels.
    pub const fn needs_load_shift(self) -> bool {
        matches!(self, Self::ZeroCentered)
    }
}

/// Check sampled representative RMSNorm tensor means against the structurally
/// detected [`NormWeightCentering`] convention and return a warning string if
/// the aggregate distribution strongly contradicts it.
///
/// Always pass means across multiple layers/tensors rather than a single layer
/// (for example, Layer-0 `mlp_hyper_connection.hc_norm` can naturally sit near
/// `0.28` while the multi-layer average is around `1.20`). This check is
/// strictly diagnostic and never overrides structural detection.
pub fn norm_weight_centering_warning(
    model_label: &str,
    detected: NormWeightCentering,
    sample_means: &[f32],
) -> Option<String> {
    let finite: Vec<f32> = sample_means
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let total = finite.len();
    if total == 0 {
        return None;
    }

    let avg = finite.iter().map(|&v| f64::from(v)).sum::<f64>() / (total as f64);

    match detected {
        NormWeightCentering::ZeroCentered => {
            let high_count = finite
                .iter()
                .filter(|&&v| v > ZERO_CENTERED_WARN_SAMPLE)
                .count();
            if avg > ZERO_CENTERED_WARN_AVG && high_count * 3 >= total * 2 {
                Some(format!(
                    "genie: warning: {model_label}: norm weights detected as ZeroCentered (+1.0 load shift), \
                     but {high_count}/{total} sampled norm tensors have mean > {ZERO_CENTERED_WARN_SAMPLE:.2} \
                     (aggregate mean {avg:.3}); checkpoint may already store pre-shifted (1 + w) weights"
                ))
            } else {
                None
            }
        }
        NormWeightCentering::OneCentered => {
            let low_count = finite
                .iter()
                .filter(|&&v| v < ONE_CENTERED_WARN_SAMPLE)
                .count();
            if avg < ONE_CENTERED_WARN_AVG && low_count * 3 >= total * 2 {
                Some(format!(
                    "genie: warning: {model_label}: norm weights detected as OneCentered (+0.0 load shift), \
                     but {low_count}/{total} sampled norm tensors have mean < {ONE_CENTERED_WARN_SAMPLE:.2} \
                     (aggregate mean {avg:.3}); checkpoint may store raw zero-centered (w) weights"
                ))
            } else {
                None
            }
        }
    }
}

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

#[cfg(test)]
mod tests {
    use super::{norm_weight_centering_warning, NormWeightCentering};

    #[test]
    fn norm_weight_centering_shift_and_predicate() {
        assert_eq!(NormWeightCentering::ZeroCentered.load_shift(), 1.0);
        assert!(NormWeightCentering::ZeroCentered.needs_load_shift());
        assert_eq!(NormWeightCentering::OneCentered.load_shift(), 0.0);
        assert!(!NormWeightCentering::OneCentered.needs_load_shift());
    }

    #[test]
    fn norm_weight_centering_warning_ignores_empty_and_non_finite_samples() {
        assert_eq!(
            norm_weight_centering_warning("test", NormWeightCentering::ZeroCentered, &[]),
            None
        );
        assert_eq!(
            norm_weight_centering_warning(
                "test",
                NormWeightCentering::OneCentered,
                &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            ),
            None
        );
    }

    #[test]
    fn norm_weight_centering_warning_allows_normal_and_realistic_mixed_distributions() {
        // Normal zero-centered weights around 0.0.
        assert_eq!(
            norm_weight_centering_warning(
                "qwen3_5",
                NormWeightCentering::ZeroCentered,
                &[-0.08, 0.02, 0.11, 0.28, -0.03],
            ),
            None
        );

        // Normal one-centered weights around 1.0.
        assert_eq!(
            norm_weight_centering_warning(
                "qwen4",
                NormWeightCentering::OneCentered,
                &[0.95, 1.08, 1.24, 1.42],
            ),
            None
        );

        // Realistic mixed one-centered distribution where one tensor (e.g. Layer-0
        // `mlp_hyper_connection.hc_norm`) sits around 0.28 while other layers sit
        // in [0.9, 1.5].
        assert_eq!(
            norm_weight_centering_warning(
                "qwen4",
                NormWeightCentering::OneCentered,
                &[0.28, 0.92, 1.18, 1.35, 1.48],
            ),
            None
        );
        assert_eq!(
            norm_weight_centering_warning(
                "qwen4",
                NormWeightCentering::OneCentered,
                &[0.12, 0.94, 1.21, 1.49],
            ),
            None
        );

        // Single extreme outlier must not trigger when fewer than 2/3 of tensors
        // cross the per-tensor threshold.
        assert_eq!(
            norm_weight_centering_warning(
                "qwen3_5",
                NormWeightCentering::ZeroCentered,
                &[4.0, 0.04, -0.02, 0.08],
            ),
            None
        );
        assert_eq!(
            norm_weight_centering_warning(
                "qwen4",
                NormWeightCentering::OneCentered,
                &[-3.0, 1.02, 1.08, 1.15],
            ),
            None
        );
    }

    #[test]
    fn norm_weight_centering_warning_flags_contradictory_distributions() {
        // Detected ZeroCentered, but sampled tensors look pre-shifted (1 + w)
        // even with one lower-mean tensor at 0.28 (3/4 > 0.65, avg = 0.865 > 0.75).
        let warn_zero = norm_weight_centering_warning(
            "qwen4",
            NormWeightCentering::ZeroCentered,
            &[0.28, 0.96, 1.08, 1.14],
        )
        .expect("contradictory ZeroCentered weights must warn");
        assert!(warn_zero.starts_with("genie: warning:"), "got: {warn_zero}");
        assert!(warn_zero.contains("qwen4"), "got: {warn_zero}");
        assert!(warn_zero.contains("ZeroCentered"), "got: {warn_zero}");
        assert!(warn_zero.contains("1 + w"), "got: {warn_zero}");

        // Detected OneCentered, but sampled tensors look raw zero-centered (w).
        let warn_one = norm_weight_centering_warning(
            "qwen3_5",
            NormWeightCentering::OneCentered,
            &[-0.04, 0.03, 0.08, 0.12],
        )
        .expect("contradictory OneCentered weights must warn");
        assert!(warn_one.starts_with("genie: warning:"), "got: {warn_one}");
        assert!(warn_one.contains("qwen3_5"), "got: {warn_one}");
        assert!(warn_one.contains("OneCentered"), "got: {warn_one}");
        assert!(warn_one.contains("zero-centered"), "got: {warn_one}");
    }
}
