//! Model-agnostic multi-stream Implicit Hyper-Connections (`iHC`) CPU reference
//! and helpers.
//!
//! Operates in `f64` inner accumulation (writing `f32` outputs) over
//! `[num_tokens, hc_mult, hidden_size]` residual stream tensors:
//! - [`hc_pre`] — unweighted RMSNorm over flattened `[hc_mult * hidden_size]`,
//!   linear projection by `hc_fn [2 * hc_mult, hc_mult * hidden_size]`,
//!   sigmoid pre/post gating (`hc_scale`, `hc_base`, `hc_eps`, `hc_magnitude`),
//!   and weighted reduction across streams to `[num_tokens, hidden_size]`.
//! - [`hc_post`] / [`hc_post_in_place`] — residual scatter
//!   `x[t, h, d] += branch_out[t, d] * post[t, h]`.
//! - [`hc_head`] — final head collapse via `hc_head_fn [hc_mult, hc_mult * hidden_size]`,
//!   `hc_head_scale [1]`, and `hc_head_base [hc_mult]`.
//! - [`hc_expand_streams`] — broadcast `[num_tokens, hidden_size]` token embeddings
//!   into `[num_tokens, hc_mult, hidden_size]`.

use std::fmt;

use crate::{rms_norm_f64, NormError};

/// Default stream multiplicity for 4-stream Implicit Hyper-Connections.
pub const DEFAULT_HC_MULT: usize = 4;

/// Default additive floor `hc_eps` applied to pre/post stream weights.
pub const DEFAULT_HC_EPS: f32 = 1e-6;

/// Default upper magnitude multiplier `hc_magnitude` for post-branch weights.
pub const DEFAULT_HC_MAGNITUDE: f32 = 2.0;

/// Default RMSNorm epsilon used before the `hc_fn` / `hc_head_fn` projections.
pub const DEFAULT_HC_RMS_NORM_EPS: f32 = 1e-5;

/// Default Sinkhorn-Knopp iteration count for manifold-constrained Hyper-Connections (`mHC`).
pub const DEFAULT_MHC_SINKHORN_ITERS: usize = 20;

/// Default RMSNorm epsilon for `mHC` (`1e-20`, matching `deepseek41.cpp`).
pub const DEFAULT_MHC_RMS_NORM_EPS: f32 = 1e-20;

/// Errors produced by Implicit Hyper-Connections operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IhcError {
    /// A required dimension (`hc_mult`, `hidden_size`, `num_tokens`) is zero.
    ZeroDimension(&'static str),
    /// Derived buffer or matrix size overflowed `usize`.
    SizeOverflow,
    /// Input or output slice length disagreed with declared shape.
    ShapeMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A scalar hyperparameter (`hc_eps`, `hc_magnitude`, `rms_norm_eps`) is invalid.
    InvalidParameter(&'static str),
    /// Underlying RMSNorm error.
    Norm(NormError),
}

impl fmt::Display for IhcError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(field) => write!(formatter, "iHC {field} must be non-zero"),
            Self::SizeOverflow => {
                formatter.write_str("iHC tensor size calculation overflows usize")
            }
            Self::ShapeMismatch {
                field,
                expected,
                actual,
            } => write!(
                formatter,
                "iHC {field} length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidParameter(reason) => write!(formatter, "invalid iHC parameter: {reason}"),
            Self::Norm(err) => write!(formatter, "{err}"),
        }
    }
}

impl std::error::Error for IhcError {}

impl From<NormError> for IhcError {
    fn from(value: NormError) -> Self {
        Self::Norm(value)
    }
}

/// Configuration parameters for multi-stream Implicit Hyper-Connections (`iHC`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IhcConfig {
    /// Number of parallel residual streams (`hc_mult`, typically `4`).
    pub hc_mult: usize,
    /// Per-stream hidden width `D`.
    pub hidden_size: usize,
    /// Small positive floor added to every sigmoid pre/post weight (`1e-6`).
    pub hc_eps: f32,
    /// Scalar multiplier applied to the post-branch sigmoid (`2.0`).
    pub hc_magnitude: f32,
    /// Epsilon for unweighted RMSNorm over the flattened `hc_mult * hidden_size` vector (`1e-5`).
    pub rms_norm_eps: f32,
}

impl IhcConfig {
    /// Construct the standard 4-stream iHC configuration for `hidden_size`.
    pub const fn new_4stream(hidden_size: usize) -> Self {
        Self {
            hc_mult: DEFAULT_HC_MULT,
            hidden_size,
            hc_eps: DEFAULT_HC_EPS,
            hc_magnitude: DEFAULT_HC_MAGNITUDE,
            rms_norm_eps: DEFAULT_HC_RMS_NORM_EPS,
        }
    }

    /// Flattened width `hc_mult * hidden_size` of one token's stacked streams.
    pub fn flat_dim(&self) -> Result<usize, IhcError> {
        self.hc_mult
            .checked_mul(self.hidden_size)
            .ok_or(IhcError::SizeOverflow)
    }

    /// Validate dimensions and floating-point hyperparameters.
    pub fn validate(&self) -> Result<(), IhcError> {
        if self.hc_mult == 0 {
            return Err(IhcError::ZeroDimension("hc_mult"));
        }
        if self.hidden_size == 0 {
            return Err(IhcError::ZeroDimension("hidden_size"));
        }
        let _ = self.flat_dim()?;
        if !self.hc_eps.is_finite() || self.hc_eps < 0.0 {
            return Err(IhcError::InvalidParameter(
                "hc_eps must be finite and non-negative",
            ));
        }
        if !self.hc_magnitude.is_finite() || self.hc_magnitude <= 0.0 {
            return Err(IhcError::InvalidParameter(
                "hc_magnitude must be finite and strictly positive",
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(IhcError::Norm(NormError::InvalidEpsilon));
        }
        Ok(())
    }
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn check_len(field: &'static str, expected: usize, actual: usize) -> Result<(), IhcError> {
    if actual != expected {
        return Err(IhcError::ShapeMismatch {
            field,
            expected,
            actual,
        });
    }
    Ok(())
}

/// Broadcast `[num_tokens, hidden_size]` embeddings into `[num_tokens, hc_mult, hidden_size]`
/// by copying each token's vector identically into all `hc_mult` residual streams.
pub fn hc_expand_streams(
    x: &[f32],
    hc_mult: usize,
    hidden_size: usize,
    num_tokens: usize,
    out: &mut [f32],
) -> Result<(), IhcError> {
    if hc_mult == 0 {
        return Err(IhcError::ZeroDimension("hc_mult"));
    }
    if hidden_size == 0 {
        return Err(IhcError::ZeroDimension("hidden_size"));
    }
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }
    let in_len = num_tokens
        .checked_mul(hidden_size)
        .ok_or(IhcError::SizeOverflow)?;
    let flat_dim = hc_mult
        .checked_mul(hidden_size)
        .ok_or(IhcError::SizeOverflow)?;
    let out_len = num_tokens
        .checked_mul(flat_dim)
        .ok_or(IhcError::SizeOverflow)?;
    check_len("x", in_len, x.len())?;
    check_len("out", out_len, out.len())?;

    for tok in 0..num_tokens {
        let src = &x[tok * hidden_size..(tok + 1) * hidden_size];
        let tok_base = tok * flat_dim;
        for h in 0..hc_mult {
            let dst = &mut out[tok_base + h * hidden_size..tok_base + (h + 1) * hidden_size];
            dst.copy_from_slice(src);
        }
    }
    Ok(())
}

/// Implicit Hyper-Connections pre-branch reduction (`hc_pre`):
/// 1. Flatten each token's `[hc_mult, hidden_size]` streams into `[flat_dim]`.
/// 2. Apply unweighted RMSNorm (`eps = cfg.rms_norm_eps`).
/// 3. Project by `hc_fn [2 * hc_mult, flat_dim]` to produce `mixes [2 * hc_mult]`.
/// 4. Compute:
///    - `pre[h] = sigmoid(mixes[h] * hc_scale[0] + hc_base[h]) + hc_eps`
///    - `post[h] = hc_magnitude * sigmoid(mixes[hc_mult + h] * hc_scale[1] + hc_base[hc_mult + h]) + hc_eps`
/// 5. Reduce `cur_out[t, d] = sum_h x[t, h, d] * pre[h]` in `f64` accumulation.
#[allow(clippy::too_many_arguments)]
pub fn hc_pre(
    cfg: &IhcConfig,
    x: &[f32],
    hc_fn: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    num_tokens: usize,
    cur_out: &mut [f32],
    post_out: &mut [f32],
) -> Result<(), IhcError> {
    cfg.validate()?;
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }

    let h_mult = cfg.hc_mult;
    let d = cfg.hidden_size;
    let flat_dim = cfg.flat_dim()?;
    let two_h = h_mult.checked_mul(2).ok_or(IhcError::SizeOverflow)?;
    let x_len = num_tokens
        .checked_mul(flat_dim)
        .ok_or(IhcError::SizeOverflow)?;
    let fn_len = two_h.checked_mul(flat_dim).ok_or(IhcError::SizeOverflow)?;
    let cur_len = num_tokens.checked_mul(d).ok_or(IhcError::SizeOverflow)?;
    let post_len = num_tokens
        .checked_mul(h_mult)
        .ok_or(IhcError::SizeOverflow)?;

    check_len("x", x_len, x.len())?;
    check_len("hc_fn", fn_len, hc_fn.len())?;
    check_len("hc_scale", 2, hc_scale.len())?;
    check_len("hc_base", two_h, hc_base.len())?;
    check_len("cur_out", cur_len, cur_out.len())?;
    check_len("post_out", post_len, post_out.len())?;

    let scale_pre = f64::from(hc_scale[0]);
    let scale_post = f64::from(hc_scale[1]);
    let hc_eps = f64::from(cfg.hc_eps);
    let hc_mag = f64::from(cfg.hc_magnitude);
    let rms_eps = f64::from(cfg.rms_norm_eps);

    let mut raw_flat = vec![0.0f64; flat_dim];
    let mut norm_flat = vec![0.0f64; flat_dim];
    let mut pre = vec![0.0f64; h_mult];

    for tok in 0..num_tokens {
        let tok_x = &x[tok * flat_dim..(tok + 1) * flat_dim];
        for (dst, &src) in raw_flat.iter_mut().zip(tok_x.iter()) {
            *dst = f64::from(src);
        }
        rms_norm_f64(&raw_flat, None, rms_eps, &mut norm_flat)?;

        for h in 0..h_mult {
            let fn_row = &hc_fn[h * flat_dim..(h + 1) * flat_dim];
            let dot: f64 = norm_flat
                .iter()
                .zip(fn_row.iter())
                .map(|(&nv, &wv)| nv * f64::from(wv))
                .sum();
            pre[h] = sigmoid_f64(dot * scale_pre + f64::from(hc_base[h])) + hc_eps;
        }

        let dst_post = &mut post_out[tok * h_mult..(tok + 1) * h_mult];
        for h in 0..h_mult {
            let fn_row = &hc_fn[(h_mult + h) * flat_dim..(h_mult + h + 1) * flat_dim];
            let dot: f64 = norm_flat
                .iter()
                .zip(fn_row.iter())
                .map(|(&nv, &wv)| nv * f64::from(wv))
                .sum();
            let post_val =
                hc_mag * sigmoid_f64(dot * scale_post + f64::from(hc_base[h_mult + h])) + hc_eps;
            dst_post[h] = post_val as f32;
        }

        let dst_cur = &mut cur_out[tok * d..(tok + 1) * d];
        for col in 0..d {
            let mut acc = 0.0f64;
            for (h, &pw) in pre.iter().enumerate() {
                acc += raw_flat[h * d + col] * pw;
            }
            dst_cur[col] = acc as f32;
        }
    }
    Ok(())
}

/// Implicit Hyper-Connections post-branch residual update (`hc_post`):
/// `out[t, h, d] = residual[t, h, d] + branch_out[t, d] * post[t, h]` in FP32.
#[allow(clippy::too_many_arguments)]
pub fn hc_post(
    cfg: &IhcConfig,
    residual: &[f32],
    branch_out: &[f32],
    post: &[f32],
    num_tokens: usize,
    out: &mut [f32],
) -> Result<(), IhcError> {
    cfg.validate()?;
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }
    let h_mult = cfg.hc_mult;
    let d = cfg.hidden_size;
    let flat_dim = cfg.flat_dim()?;
    let x_len = num_tokens
        .checked_mul(flat_dim)
        .ok_or(IhcError::SizeOverflow)?;
    let branch_len = num_tokens.checked_mul(d).ok_or(IhcError::SizeOverflow)?;
    let post_len = num_tokens
        .checked_mul(h_mult)
        .ok_or(IhcError::SizeOverflow)?;

    check_len("residual", x_len, residual.len())?;
    check_len("branch_out", branch_len, branch_out.len())?;
    check_len("post", post_len, post.len())?;
    check_len("out", x_len, out.len())?;

    for tok in 0..num_tokens {
        let br = &branch_out[tok * d..(tok + 1) * d];
        let pw = &post[tok * h_mult..(tok + 1) * h_mult];
        let res_base = tok * flat_dim;
        for (h, &p_val) in pw.iter().enumerate() {
            let pf = f64::from(p_val);
            let off = res_base + h * d;
            for col in 0..d {
                out[off + col] = (f64::from(residual[off + col]) + f64::from(br[col]) * pf) as f32;
            }
        }
    }
    Ok(())
}

/// In-place Implicit Hyper-Connections post-branch residual update:
/// `streams[t, h, d] += branch_out[t, d] * post[t, h]` in FP32.
pub fn hc_post_in_place(
    cfg: &IhcConfig,
    streams: &mut [f32],
    branch_out: &[f32],
    post: &[f32],
    num_tokens: usize,
) -> Result<(), IhcError> {
    cfg.validate()?;
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }
    let h_mult = cfg.hc_mult;
    let d = cfg.hidden_size;
    let flat_dim = cfg.flat_dim()?;
    let x_len = num_tokens
        .checked_mul(flat_dim)
        .ok_or(IhcError::SizeOverflow)?;
    let branch_len = num_tokens.checked_mul(d).ok_or(IhcError::SizeOverflow)?;
    let post_len = num_tokens
        .checked_mul(h_mult)
        .ok_or(IhcError::SizeOverflow)?;

    check_len("streams", x_len, streams.len())?;
    check_len("branch_out", branch_len, branch_out.len())?;
    check_len("post", post_len, post.len())?;

    for tok in 0..num_tokens {
        let br = &branch_out[tok * d..(tok + 1) * d];
        let pw = &post[tok * h_mult..(tok + 1) * h_mult];
        let base = tok * flat_dim;
        for (h, &p_val) in pw.iter().enumerate() {
            let pf = f64::from(p_val);
            let off = base + h * d;
            for col in 0..d {
                streams[off + col] =
                    (f64::from(streams[off + col]) + f64::from(br[col]) * pf) as f32;
            }
        }
    }
    Ok(())
}

/// Implicit Hyper-Connections final head collapse (`hc_head`):
/// 1. Flatten `[hc_mult, hidden_size]` -> `[flat_dim]`, apply unweighted RMSNorm (`rms_norm_eps`).
/// 2. Project by `hc_head_fn [hc_mult, flat_dim]` -> `mixes [hc_mult]`.
/// 3. Compute `pre[h] = sigmoid(mixes[h] * hc_head_scale[0] + hc_head_base[h]) + hc_eps`.
/// 4. Reduce `out[t, d] = sum_h x[t, h, d] * pre[h]` in `f64` accumulation.
#[allow(clippy::too_many_arguments)]
pub fn hc_head(
    cfg: &IhcConfig,
    x: &[f32],
    hc_head_fn: &[f32],
    hc_head_scale: &[f32],
    hc_head_base: &[f32],
    num_tokens: usize,
    out: &mut [f32],
) -> Result<(), IhcError> {
    cfg.validate()?;
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }
    let h_mult = cfg.hc_mult;
    let d = cfg.hidden_size;
    let flat_dim = cfg.flat_dim()?;
    let x_len = num_tokens
        .checked_mul(flat_dim)
        .ok_or(IhcError::SizeOverflow)?;
    let fn_len = h_mult.checked_mul(flat_dim).ok_or(IhcError::SizeOverflow)?;
    let out_len = num_tokens.checked_mul(d).ok_or(IhcError::SizeOverflow)?;

    check_len("x", x_len, x.len())?;
    check_len("hc_head_fn", fn_len, hc_head_fn.len())?;
    check_len("hc_head_scale", 1, hc_head_scale.len())?;
    check_len("hc_head_base", h_mult, hc_head_base.len())?;
    check_len("out", out_len, out.len())?;

    let scale = f64::from(hc_head_scale[0]);
    let hc_eps = f64::from(cfg.hc_eps);
    let rms_eps = f64::from(cfg.rms_norm_eps);

    let mut raw_flat = vec![0.0f64; flat_dim];
    let mut norm_flat = vec![0.0f64; flat_dim];
    let mut pre = vec![0.0f64; h_mult];

    for tok in 0..num_tokens {
        let tok_x = &x[tok * flat_dim..(tok + 1) * flat_dim];
        for (dst, &src) in raw_flat.iter_mut().zip(tok_x.iter()) {
            *dst = f64::from(src);
        }
        rms_norm_f64(&raw_flat, None, rms_eps, &mut norm_flat)?;

        for h in 0..h_mult {
            let fn_row = &hc_head_fn[h * flat_dim..(h + 1) * flat_dim];
            let dot: f64 = norm_flat
                .iter()
                .zip(fn_row.iter())
                .map(|(&nv, &wv)| nv * f64::from(wv))
                .sum();
            pre[h] = sigmoid_f64(dot * scale + f64::from(hc_head_base[h])) + hc_eps;
        }

        let dst = &mut out[tok * d..(tok + 1) * d];
        for col in 0..d {
            let mut acc = 0.0f64;
            for (h, &pw) in pre.iter().enumerate() {
                acc += raw_flat[h * d + col] * pw;
            }
            dst[col] = acc as f32;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Manifold-Constrained Hyper-Connections (mHC, Sinkhorn-20 + lagged pre_prev)
// ---------------------------------------------------------------------------

/// Configuration parameters for 4-stream Sinkhorn-20 manifold-constrained
/// Hyper-Connections (`mHC`), matching `deepseek4.cpp` / `deepseek41.cpp`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MhcConfig {
    /// Number of parallel residual streams (`hc_mult`, typically `4`).
    pub hc_mult: usize,
    /// Per-stream hidden width `D`.
    pub hidden_size: usize,
    /// Small positive floor added to `pre` weights and Sinkhorn denominators (`1e-6`).
    pub hc_eps: f32,
    /// Scalar multiplier applied to the post-branch sigmoid (`2.0`).
    pub hc_magnitude: f32,
    /// Epsilon for unweighted RMSNorm over the flattened `hc_mult * hidden_size` vector (`1e-20`).
    pub rms_norm_eps: f32,
    /// Number of Sinkhorn-Knopp row/column normalization passes (`20`).
    pub sinkhorn_iters: usize,
}

impl MhcConfig {
    /// Construct the standard 4-stream Sinkhorn-20 mHC configuration for `hidden_size`.
    pub const fn new_4stream_sinkhorn20(hidden_size: usize) -> Self {
        Self {
            hc_mult: DEFAULT_HC_MULT,
            hidden_size,
            hc_eps: DEFAULT_HC_EPS,
            hc_magnitude: DEFAULT_HC_MAGNITUDE,
            rms_norm_eps: DEFAULT_MHC_RMS_NORM_EPS,
            sinkhorn_iters: DEFAULT_MHC_SINKHORN_ITERS,
        }
    }

    /// Flattened width `hc_mult * hidden_size` of one token's stacked streams.
    pub fn flat_dim(&self) -> Result<usize, IhcError> {
        self.hc_mult
            .checked_mul(self.hidden_size)
            .ok_or(IhcError::SizeOverflow)
    }

    /// Projection width `(2 + hc_mult) * hc_mult` (`24` for 4-stream mHC).
    pub fn mix_dim(&self) -> Result<usize, IhcError> {
        self.hc_mult
            .checked_add(2)
            .and_then(|v| v.checked_mul(self.hc_mult))
            .ok_or(IhcError::SizeOverflow)
    }

    /// Validate dimensions and floating-point hyperparameters.
    pub fn validate(&self) -> Result<(), IhcError> {
        if self.hc_mult == 0 {
            return Err(IhcError::ZeroDimension("hc_mult"));
        }
        if self.hidden_size == 0 {
            return Err(IhcError::ZeroDimension("hidden_size"));
        }
        if self.sinkhorn_iters == 0 {
            return Err(IhcError::ZeroDimension("sinkhorn_iters"));
        }
        let _ = self.flat_dim()?;
        let _ = self.mix_dim()?;
        if !self.hc_eps.is_finite() || self.hc_eps < 0.0 {
            return Err(IhcError::InvalidParameter(
                "hc_eps must be finite and non-negative",
            ));
        }
        if !self.hc_magnitude.is_finite() || self.hc_magnitude <= 0.0 {
            return Err(IhcError::InvalidParameter(
                "hc_magnitude must be finite and strictly positive",
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(IhcError::Norm(NormError::InvalidEpsilon));
        }
        Ok(())
    }
}

/// Output of one `mhc_mixes_f64` call (`pre`, `post`, and doubly-stochastic `comb`).
#[derive(Debug, Clone, PartialEq)]
pub struct MhcMixesF64 {
    /// `[num_tokens, hc_mult]` pre-branch stream weights (`sigmoid(...) + hc_eps`).
    pub pre: Vec<f64>,
    /// `[num_tokens, hc_mult]` post-branch residual weights (`hc_magnitude * sigmoid(...)`).
    pub post: Vec<f64>,
    /// `[num_tokens, hc_mult, hc_mult]` doubly-stochastic residual mixing matrix in `[src, dst]` order.
    pub comb: Vec<f64>,
}

/// Output of one `mhc_mixes_f32` call (`pre`, `post`, and doubly-stochastic `comb`).
#[derive(Debug, Clone, PartialEq)]
pub struct MhcMixesF32 {
    /// `[num_tokens, hc_mult]` pre-branch stream weights (`sigmoid(...) + hc_eps`).
    pub pre: Vec<f32>,
    /// `[num_tokens, hc_mult]` post-branch residual weights (`hc_magnitude * sigmoid(...)`).
    pub post: Vec<f32>,
    /// `[num_tokens, hc_mult, hc_mult]` doubly-stochastic residual mixing matrix in `[src, dst]` order.
    pub comb: Vec<f32>,
}

fn validate_sinkhorn_args(
    hc_mult: usize,
    num_tokens: usize,
    sinkhorn_iters: usize,
    logits_len: usize,
    out_len: usize,
) -> Result<usize, IhcError> {
    if hc_mult == 0 {
        return Err(IhcError::ZeroDimension("hc_mult"));
    }
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }
    if sinkhorn_iters == 0 {
        return Err(IhcError::ZeroDimension("sinkhorn_iters"));
    }
    let mat_len = hc_mult.checked_mul(hc_mult).ok_or(IhcError::SizeOverflow)?;
    let total_len = num_tokens
        .checked_mul(mat_len)
        .ok_or(IhcError::SizeOverflow)?;
    check_len("logits", total_len, logits_len)?;
    check_len("out", total_len, out_len)?;
    Ok(mat_len)
}

/// Exact FP64 Sinkhorn-Knopp doubly-stochastic matrix normalization matching
/// `deepseek4.cpp::build_hc_sinkhorn`:
/// 1. Row-wise softmax across `dst` (`[src, dst]` row-major) followed by `+ hc_eps`.
/// 2. Initial column normalization across `src` (`sum_src + hc_eps`).
/// 3. `sinkhorn_iters - 1` iterations of row normalization followed by column normalization.
pub fn mhc_sinkhorn_f64(
    logits: &[f64],
    hc_mult: usize,
    num_tokens: usize,
    sinkhorn_iters: usize,
    hc_eps: f64,
    out: &mut [f64],
) -> Result<(), IhcError> {
    if !hc_eps.is_finite() || hc_eps < 0.0 {
        return Err(IhcError::InvalidParameter(
            "hc_eps must be finite and non-negative",
        ));
    }
    let mat_len =
        validate_sinkhorn_args(hc_mult, num_tokens, sinkhorn_iters, logits.len(), out.len())?;

    for tok in 0..num_tokens {
        let src_mat = &logits[tok * mat_len..(tok + 1) * mat_len];
        let mat = &mut out[tok * mat_len..(tok + 1) * mat_len];

        // Row-wise softmax across dst + hc_eps.
        for r in 0..hc_mult {
            let row_in = &src_mat[r * hc_mult..(r + 1) * hc_mult];
            let row_out = &mut mat[r * hc_mult..(r + 1) * hc_mult];
            let vmax = row_in.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0f64;
            for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
                let e = (v - vmax).exp();
                *dst = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for dst in row_out.iter_mut() {
                *dst = *dst * inv + hc_eps;
            }
        }

        // Initial column normalization across src.
        for c in 0..hc_mult {
            let mut col_sum = hc_eps;
            for r in 0..hc_mult {
                col_sum += mat[r * hc_mult + c];
            }
            let inv = 1.0 / col_sum;
            for r in 0..hc_mult {
                mat[r * hc_mult + c] *= inv;
            }
        }

        // Remaining (sinkhorn_iters - 1) alternating row and column normalizations.
        for _ in 1..sinkhorn_iters {
            for r in 0..hc_mult {
                let row = &mut mat[r * hc_mult..(r + 1) * hc_mult];
                let row_sum: f64 = row.iter().sum::<f64>() + hc_eps;
                let inv = 1.0 / row_sum;
                for v in row.iter_mut() {
                    *v *= inv;
                }
            }
            for c in 0..hc_mult {
                let mut col_sum = hc_eps;
                for r in 0..hc_mult {
                    col_sum += mat[r * hc_mult + c];
                }
                let inv = 1.0 / col_sum;
                for r in 0..hc_mult {
                    mat[r * hc_mult + c] *= inv;
                }
            }
        }
    }
    Ok(())
}

/// FP32 Sinkhorn-Knopp doubly-stochastic matrix normalization matching
/// `deepseek4.cpp::build_hc_sinkhorn` and `kernel_dsv4_hc_comb_f32`.
pub fn mhc_sinkhorn_f32(
    logits: &[f32],
    hc_mult: usize,
    num_tokens: usize,
    sinkhorn_iters: usize,
    hc_eps: f32,
    out: &mut [f32],
) -> Result<(), IhcError> {
    if !hc_eps.is_finite() || hc_eps < 0.0 {
        return Err(IhcError::InvalidParameter(
            "hc_eps must be finite and non-negative",
        ));
    }
    let mat_len =
        validate_sinkhorn_args(hc_mult, num_tokens, sinkhorn_iters, logits.len(), out.len())?;

    for tok in 0..num_tokens {
        let src_mat = &logits[tok * mat_len..(tok + 1) * mat_len];
        let mat = &mut out[tok * mat_len..(tok + 1) * mat_len];

        for r in 0..hc_mult {
            let row_in = &src_mat[r * hc_mult..(r + 1) * hc_mult];
            let row_out = &mut mat[r * hc_mult..(r + 1) * hc_mult];
            let vmax = row_in.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (dst, &v) in row_out.iter_mut().zip(row_in.iter()) {
                let e = (v - vmax).exp();
                *dst = e;
                sum += e;
            }
            for dst in row_out.iter_mut() {
                *dst = *dst / sum + hc_eps;
            }
        }

        for c in 0..hc_mult {
            let mut col_sum = hc_eps;
            for r in 0..hc_mult {
                col_sum += mat[r * hc_mult + c];
            }
            for r in 0..hc_mult {
                mat[r * hc_mult + c] /= col_sum;
            }
        }

        for _ in 1..sinkhorn_iters {
            for r in 0..hc_mult {
                let row = &mut mat[r * hc_mult..(r + 1) * hc_mult];
                let row_sum: f32 = row.iter().sum::<f32>() + hc_eps;
                for v in row.iter_mut() {
                    *v /= row_sum;
                }
            }
            for c in 0..hc_mult {
                let mut col_sum = hc_eps;
                for r in 0..hc_mult {
                    col_sum += mat[r * hc_mult + c];
                }
                for r in 0..hc_mult {
                    mat[r * hc_mult + c] /= col_sum;
                }
            }
        }
    }
    Ok(())
}

/// Exact FP64 mHC mixing parameter projection (`pre`, `post`, and Sinkhorn `comb`).
pub fn mhc_mixes_f64(
    cfg: &MhcConfig,
    x: &[f64],
    hc_fn: &[f64],
    hc_scale: &[f64],
    hc_base: &[f64],
    num_tokens: usize,
) -> Result<MhcMixesF64, IhcError> {
    cfg.validate()?;
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }
    let hc = cfg.hc_mult;
    let flat_dim = cfg.flat_dim()?;
    let mix_dim = cfg.mix_dim()?;
    let mat_len = hc.checked_mul(hc).ok_or(IhcError::SizeOverflow)?;

    check_len(
        "x",
        num_tokens
            .checked_mul(flat_dim)
            .ok_or(IhcError::SizeOverflow)?,
        x.len(),
    )?;
    check_len(
        "hc_fn",
        mix_dim
            .checked_mul(flat_dim)
            .ok_or(IhcError::SizeOverflow)?,
        hc_fn.len(),
    )?;
    check_len("hc_scale", 3, hc_scale.len())?;
    check_len("hc_base", mix_dim, hc_base.len())?;

    let pre_len = num_tokens.checked_mul(hc).ok_or(IhcError::SizeOverflow)?;
    let comb_len = num_tokens
        .checked_mul(mat_len)
        .ok_or(IhcError::SizeOverflow)?;
    let mut pre = vec![0.0f64; pre_len];
    let mut post = vec![0.0f64; pre_len];
    let mut comb_logits = vec![0.0f64; comb_len];
    let mut norm_flat = vec![0.0f64; flat_dim];

    let eps = f64::from(cfg.hc_eps);
    let mag = f64::from(cfg.hc_magnitude);
    let rms_eps = f64::from(cfg.rms_norm_eps);

    for tok in 0..num_tokens {
        let tok_x = &x[tok * flat_dim..(tok + 1) * flat_dim];
        rms_norm_f64(tok_x, None, rms_eps, &mut norm_flat)?;

        let dot_row = |m: usize| -> f64 {
            let w_row = &hc_fn[m * flat_dim..(m + 1) * flat_dim];
            norm_flat
                .iter()
                .zip(w_row.iter())
                .map(|(&nv, &wv)| nv * wv)
                .sum()
        };

        for h in 0..hc {
            pre[tok * hc + h] = sigmoid_f64(dot_row(h) * hc_scale[0] + hc_base[h]) + eps;
            post[tok * hc + h] = mag * sigmoid_f64(dot_row(hc + h) * hc_scale[1] + hc_base[hc + h]);
        }
        for idx in 0..mat_len {
            let m = 2 * hc + idx;
            comb_logits[tok * mat_len + idx] = dot_row(m) * hc_scale[2] + hc_base[m];
        }
    }

    let mut comb = vec![0.0f64; comb_len];
    mhc_sinkhorn_f64(
        &comb_logits,
        hc,
        num_tokens,
        cfg.sinkhorn_iters,
        eps,
        &mut comb,
    )?;

    Ok(MhcMixesF64 { pre, post, comb })
}

/// FP32 mHC mixing parameter projection (`pre`, `post`, and Sinkhorn `comb`).
pub fn mhc_mixes_f32(
    cfg: &MhcConfig,
    x: &[f32],
    hc_fn: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    num_tokens: usize,
) -> Result<MhcMixesF32, IhcError> {
    cfg.validate()?;
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }
    let hc = cfg.hc_mult;
    let flat_dim = cfg.flat_dim()?;
    let mix_dim = cfg.mix_dim()?;
    let mat_len = hc.checked_mul(hc).ok_or(IhcError::SizeOverflow)?;

    check_len(
        "x",
        num_tokens
            .checked_mul(flat_dim)
            .ok_or(IhcError::SizeOverflow)?,
        x.len(),
    )?;
    check_len(
        "hc_fn",
        mix_dim
            .checked_mul(flat_dim)
            .ok_or(IhcError::SizeOverflow)?,
        hc_fn.len(),
    )?;
    check_len("hc_scale", 3, hc_scale.len())?;
    check_len("hc_base", mix_dim, hc_base.len())?;

    let pre_len = num_tokens.checked_mul(hc).ok_or(IhcError::SizeOverflow)?;
    let comb_len = num_tokens
        .checked_mul(mat_len)
        .ok_or(IhcError::SizeOverflow)?;
    let mut pre = vec![0.0f32; pre_len];
    let mut post = vec![0.0f32; pre_len];
    let mut comb_logits = vec![0.0f32; comb_len];
    let mut raw_flat = vec![0.0f64; flat_dim];
    let mut norm_flat = vec![0.0f64; flat_dim];

    let eps64 = f64::from(cfg.hc_eps);
    let mag64 = f64::from(cfg.hc_magnitude);
    let rms_eps64 = f64::from(cfg.rms_norm_eps);
    let s0 = f64::from(hc_scale[0]);
    let s1 = f64::from(hc_scale[1]);
    let s2 = f64::from(hc_scale[2]);

    for tok in 0..num_tokens {
        let tok_x = &x[tok * flat_dim..(tok + 1) * flat_dim];
        for (dst, &src) in raw_flat.iter_mut().zip(tok_x.iter()) {
            *dst = f64::from(src);
        }
        rms_norm_f64(&raw_flat, None, rms_eps64, &mut norm_flat)?;

        let dot_row = |m: usize| -> f64 {
            let w_row = &hc_fn[m * flat_dim..(m + 1) * flat_dim];
            norm_flat
                .iter()
                .zip(w_row.iter())
                .map(|(&nv, &wv)| nv * f64::from(wv))
                .sum()
        };

        for h in 0..hc {
            pre[tok * hc + h] =
                (sigmoid_f64(dot_row(h) * s0 + f64::from(hc_base[h])) + eps64) as f32;
            post[tok * hc + h] =
                (mag64 * sigmoid_f64(dot_row(hc + h) * s1 + f64::from(hc_base[hc + h]))) as f32;
        }
        for idx in 0..mat_len {
            let m = 2 * hc + idx;
            comb_logits[tok * mat_len + idx] = (dot_row(m) * s2 + f64::from(hc_base[m])) as f32;
        }
    }

    let mut comb = vec![0.0f32; comb_len];
    mhc_sinkhorn_f32(
        &comb_logits,
        hc,
        num_tokens,
        cfg.sinkhorn_iters,
        cfg.hc_eps,
        &mut comb,
    )?;

    Ok(MhcMixesF32 { pre, post, comb })
}

/// Exact FP64 mHC pre-branch stream collapse:
/// - `pre = Some(w)`: `out[t, d] = sum_h x[t, h, d] * w[t, h]`
/// - `pre = None` (Layer 0 attention identity collapse): `out[t, d] = x[t, 0, d]`
pub fn mhc_pre_f64(
    cfg: &MhcConfig,
    x: &[f64],
    pre: Option<&[f64]>,
    num_tokens: usize,
    out: &mut [f64],
) -> Result<(), IhcError> {
    cfg.validate()?;
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }
    let hc = cfg.hc_mult;
    let d = cfg.hidden_size;
    let flat_dim = cfg.flat_dim()?;
    check_len(
        "x",
        num_tokens
            .checked_mul(flat_dim)
            .ok_or(IhcError::SizeOverflow)?,
        x.len(),
    )?;
    check_len(
        "out",
        num_tokens.checked_mul(d).ok_or(IhcError::SizeOverflow)?,
        out.len(),
    )?;
    if let Some(weights) = pre {
        check_len(
            "pre",
            num_tokens.checked_mul(hc).ok_or(IhcError::SizeOverflow)?,
            weights.len(),
        )?;
        for tok in 0..num_tokens {
            let x_tok = &x[tok * flat_dim..(tok + 1) * flat_dim];
            let w_tok = &weights[tok * hc..(tok + 1) * hc];
            let dst = &mut out[tok * d..(tok + 1) * d];
            for col in 0..d {
                let mut acc = 0.0f64;
                for h in 0..hc {
                    acc += x_tok[h * d + col] * w_tok[h];
                }
                dst[col] = acc;
            }
        }
    } else {
        for tok in 0..num_tokens {
            let x0 = &x[tok * flat_dim..tok * flat_dim + d];
            out[tok * d..(tok + 1) * d].copy_from_slice(x0);
        }
    }
    Ok(())
}

/// FP32 mHC pre-branch stream collapse (`pre = None` copies stream `0`).
pub fn mhc_pre_f32(
    cfg: &MhcConfig,
    x: &[f32],
    pre: Option<&[f32]>,
    num_tokens: usize,
    out: &mut [f32],
) -> Result<(), IhcError> {
    cfg.validate()?;
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }
    let hc = cfg.hc_mult;
    let d = cfg.hidden_size;
    let flat_dim = cfg.flat_dim()?;
    check_len(
        "x",
        num_tokens
            .checked_mul(flat_dim)
            .ok_or(IhcError::SizeOverflow)?,
        x.len(),
    )?;
    check_len(
        "out",
        num_tokens.checked_mul(d).ok_or(IhcError::SizeOverflow)?,
        out.len(),
    )?;
    if let Some(weights) = pre {
        check_len(
            "pre",
            num_tokens.checked_mul(hc).ok_or(IhcError::SizeOverflow)?,
            weights.len(),
        )?;
        for tok in 0..num_tokens {
            let x_tok = &x[tok * flat_dim..(tok + 1) * flat_dim];
            let w_tok = &weights[tok * hc..(tok + 1) * hc];
            let dst = &mut out[tok * d..(tok + 1) * d];
            for col in 0..d {
                let mut acc = 0.0f64;
                for h in 0..hc {
                    acc += f64::from(x_tok[h * d + col]) * f64::from(w_tok[h]);
                }
                dst[col] = acc as f32;
            }
        }
    } else {
        for tok in 0..num_tokens {
            let x0 = &x[tok * flat_dim..tok * flat_dim + d];
            out[tok * d..(tok + 1) * d].copy_from_slice(x0);
        }
    }
    Ok(())
}

/// Exact FP64 mHC post-branch doubly-stochastic residual update:
/// `out[t, dst, d] = branch_out[t, d] * post[t, dst] + sum_{src} residual[t, src, d] * comb[t, src * hc_mult + dst]`.
#[allow(clippy::too_many_arguments)]
pub fn mhc_post_res_f64(
    cfg: &MhcConfig,
    residual: &[f64],
    branch_out: &[f64],
    post: &[f64],
    comb: &[f64],
    num_tokens: usize,
    out: &mut [f64],
) -> Result<(), IhcError> {
    cfg.validate()?;
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }
    let hc = cfg.hc_mult;
    let d = cfg.hidden_size;
    let flat_dim = cfg.flat_dim()?;
    let x_len = num_tokens
        .checked_mul(flat_dim)
        .ok_or(IhcError::SizeOverflow)?;
    let mat_len = hc.checked_mul(hc).ok_or(IhcError::SizeOverflow)?;

    check_len("residual", x_len, residual.len())?;
    check_len(
        "branch_out",
        num_tokens.checked_mul(d).ok_or(IhcError::SizeOverflow)?,
        branch_out.len(),
    )?;
    check_len(
        "post",
        num_tokens.checked_mul(hc).ok_or(IhcError::SizeOverflow)?,
        post.len(),
    )?;
    check_len(
        "comb",
        num_tokens
            .checked_mul(mat_len)
            .ok_or(IhcError::SizeOverflow)?,
        comb.len(),
    )?;
    check_len("out", x_len, out.len())?;

    for tok in 0..num_tokens {
        let br = &branch_out[tok * d..(tok + 1) * d];
        let res = &residual[tok * flat_dim..(tok + 1) * flat_dim];
        let pw = &post[tok * hc..(tok + 1) * hc];
        let cm = &comb[tok * mat_len..(tok + 1) * mat_len];
        let dst_tok = &mut out[tok * flat_dim..(tok + 1) * flat_dim];
        for dst_h in 0..hc {
            let p = pw[dst_h];
            let dst_slice = &mut dst_tok[dst_h * d..(dst_h + 1) * d];
            for col in 0..d {
                let mut acc = br[col] * p;
                for src_h in 0..hc {
                    acc += res[src_h * d + col] * cm[src_h * hc + dst_h];
                }
                dst_slice[col] = acc;
            }
        }
    }
    Ok(())
}

/// FP32 mHC post-branch doubly-stochastic residual update.
#[allow(clippy::too_many_arguments)]
pub fn mhc_post_res_f32(
    cfg: &MhcConfig,
    residual: &[f32],
    branch_out: &[f32],
    post: &[f32],
    comb: &[f32],
    num_tokens: usize,
    out: &mut [f32],
) -> Result<(), IhcError> {
    cfg.validate()?;
    if num_tokens == 0 {
        return Err(IhcError::ZeroDimension("num_tokens"));
    }
    let hc = cfg.hc_mult;
    let d = cfg.hidden_size;
    let flat_dim = cfg.flat_dim()?;
    let x_len = num_tokens
        .checked_mul(flat_dim)
        .ok_or(IhcError::SizeOverflow)?;
    let mat_len = hc.checked_mul(hc).ok_or(IhcError::SizeOverflow)?;

    check_len("residual", x_len, residual.len())?;
    check_len(
        "branch_out",
        num_tokens.checked_mul(d).ok_or(IhcError::SizeOverflow)?,
        branch_out.len(),
    )?;
    check_len(
        "post",
        num_tokens.checked_mul(hc).ok_or(IhcError::SizeOverflow)?,
        post.len(),
    )?;
    check_len(
        "comb",
        num_tokens
            .checked_mul(mat_len)
            .ok_or(IhcError::SizeOverflow)?,
        comb.len(),
    )?;
    check_len("out", x_len, out.len())?;

    for tok in 0..num_tokens {
        let br = &branch_out[tok * d..(tok + 1) * d];
        let res = &residual[tok * flat_dim..(tok + 1) * flat_dim];
        let pw = &post[tok * hc..(tok + 1) * hc];
        let cm = &comb[tok * mat_len..(tok + 1) * mat_len];
        let dst_tok = &mut out[tok * flat_dim..(tok + 1) * flat_dim];
        for dst_h in 0..hc {
            let p = f64::from(pw[dst_h]);
            let dst_slice = &mut dst_tok[dst_h * d..(dst_h + 1) * d];
            for col in 0..d {
                let mut acc = f64::from(br[col]) * p;
                for src_h in 0..hc {
                    acc += f64::from(res[src_h * d + col]) * f64::from(cm[src_h * hc + dst_h]);
                }
                dst_slice[col] = acc as f32;
            }
        }
    }
    Ok(())
}

/// Execute one transformer layer (`attn` + `ffn` sublayers) under DeepSeek-V4.1's
/// lagged-`pre_prev` mHC residual update schedule in FP64.
///
/// Matches `deepseek41.cpp`:
/// - Attention computes `attn_mix`, collapses `streams` with `pre_prev` (or stream `0` when
///   `pre_prev` is `None`), runs `attn_branch`, and updates `streams` via `mhc_post_res_f64`.
/// - FFN computes `ffn_mix`, stores `ffn_mix.pre` into `pre_prev` for the next layer (or final
///   output collapse), collapses `streams` with `attn_mix.pre`, runs `ffn_branch`, and updates
///   `streams` via `mhc_post_res_f64`.
#[allow(clippy::too_many_arguments)]
pub fn mhc_lagged_layer_f64<FA, FF>(
    cfg: &MhcConfig,
    streams: &mut [f64],
    pre_prev: &mut Option<Vec<f64>>,
    hc_attn_fn: &[f64],
    hc_attn_scale: &[f64],
    hc_attn_base: &[f64],
    hc_ffn_fn: &[f64],
    hc_ffn_scale: &[f64],
    hc_ffn_base: &[f64],
    num_tokens: usize,
    mut attn_branch: FA,
    mut ffn_branch: FF,
) -> Result<(), IhcError>
where
    FA: FnMut(&[f64], &mut [f64]) -> Result<(), IhcError>,
    FF: FnMut(&[f64], &mut [f64]) -> Result<(), IhcError>,
{
    let attn_mix = mhc_mixes_f64(
        cfg,
        streams,
        hc_attn_fn,
        hc_attn_scale,
        hc_attn_base,
        num_tokens,
    )?;
    let branch_len = num_tokens
        .checked_mul(cfg.hidden_size)
        .ok_or(IhcError::SizeOverflow)?;
    let mut cur = vec![0.0f64; branch_len];
    let mut branch_out = vec![0.0f64; branch_len];
    let mut next_streams = vec![0.0f64; streams.len()];

    mhc_pre_f64(cfg, streams, pre_prev.as_deref(), num_tokens, &mut cur)?;
    attn_branch(&cur, &mut branch_out)?;
    mhc_post_res_f64(
        cfg,
        streams,
        &branch_out,
        &attn_mix.post,
        &attn_mix.comb,
        num_tokens,
        &mut next_streams,
    )?;
    streams.copy_from_slice(&next_streams);

    let ffn_mix = mhc_mixes_f64(
        cfg,
        streams,
        hc_ffn_fn,
        hc_ffn_scale,
        hc_ffn_base,
        num_tokens,
    )?;
    *pre_prev = Some(ffn_mix.pre);

    mhc_pre_f64(cfg, streams, Some(&attn_mix.pre), num_tokens, &mut cur)?;
    ffn_branch(&cur, &mut branch_out)?;
    mhc_post_res_f64(
        cfg,
        streams,
        &branch_out,
        &ffn_mix.post,
        &ffn_mix.comb,
        num_tokens,
        &mut next_streams,
    )?;
    streams.copy_from_slice(&next_streams);
    Ok(())
}

/// Execute one transformer layer (`attn` + `ffn` sublayers) under DeepSeek-V4.1's
/// lagged-`pre_prev` mHC residual update schedule in FP32.
#[allow(clippy::too_many_arguments)]
pub fn mhc_lagged_layer_f32<FA, FF>(
    cfg: &MhcConfig,
    streams: &mut [f32],
    pre_prev: &mut Option<Vec<f32>>,
    hc_attn_fn: &[f32],
    hc_attn_scale: &[f32],
    hc_attn_base: &[f32],
    hc_ffn_fn: &[f32],
    hc_ffn_scale: &[f32],
    hc_ffn_base: &[f32],
    num_tokens: usize,
    mut attn_branch: FA,
    mut ffn_branch: FF,
) -> Result<(), IhcError>
where
    FA: FnMut(&[f32], &mut [f32]) -> Result<(), IhcError>,
    FF: FnMut(&[f32], &mut [f32]) -> Result<(), IhcError>,
{
    let attn_mix = mhc_mixes_f32(
        cfg,
        streams,
        hc_attn_fn,
        hc_attn_scale,
        hc_attn_base,
        num_tokens,
    )?;
    let branch_len = num_tokens
        .checked_mul(cfg.hidden_size)
        .ok_or(IhcError::SizeOverflow)?;
    let mut cur = vec![0.0f32; branch_len];
    let mut branch_out = vec![0.0f32; branch_len];
    let mut next_streams = vec![0.0f32; streams.len()];

    mhc_pre_f32(cfg, streams, pre_prev.as_deref(), num_tokens, &mut cur)?;
    attn_branch(&cur, &mut branch_out)?;
    mhc_post_res_f32(
        cfg,
        streams,
        &branch_out,
        &attn_mix.post,
        &attn_mix.comb,
        num_tokens,
        &mut next_streams,
    )?;
    streams.copy_from_slice(&next_streams);

    let ffn_mix = mhc_mixes_f32(
        cfg,
        streams,
        hc_ffn_fn,
        hc_ffn_scale,
        hc_ffn_base,
        num_tokens,
    )?;
    *pre_prev = Some(ffn_mix.pre);

    mhc_pre_f32(cfg, streams, Some(&attn_mix.pre), num_tokens, &mut cur)?;
    ffn_branch(&cur, &mut branch_out)?;
    mhc_post_res_f32(
        cfg,
        streams,
        &branch_out,
        &ffn_mix.post,
        &ffn_mix.comb,
        num_tokens,
        &mut next_streams,
    )?;
    streams.copy_from_slice(&next_streams);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let u = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
                let unit = ((u >> 40) as f32) / ((1u32 << 24) as f32);
                (unit * 2.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn hc_pre_post_head_match_independent_f64_reference() {
        let d = 16;
        let t = 3;
        let cfg = IhcConfig::new_4stream(d);
        let flat = cfg.flat_dim().unwrap();
        assert_eq!(flat, 64);

        let x = det_vec(t * flat, 11, 1.5);
        let hc_fn = det_vec(8 * flat, 23, 0.2);
        let hc_scale = [0.35f32, -0.42f32];
        let hc_base = [-0.5f32, 0.1, 0.25, -0.15, 0.3, -0.2, 0.05, 0.4];

        let mut cur = vec![0.0f32; t * d];
        let mut post = vec![0.0f32; t * 4];
        hc_pre(
            &cfg, &x, &hc_fn, &hc_scale, &hc_base, t, &mut cur, &mut post,
        )
        .unwrap();

        // Independent scalar f64 check on every token.
        for tok in 0..t {
            let row = &x[tok * flat..(tok + 1) * flat];
            let sum_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let inv_rms = 1.0 / (sum_sq / (flat as f64) + 1e-5).sqrt();
            let mut pre_w = [0.0f64; 4];
            for h in 0..4 {
                let mut dot = 0.0f64;
                for k in 0..flat {
                    dot += f64::from(row[k]) * inv_rms * f64::from(hc_fn[h * flat + k]);
                }
                let z = dot * f64::from(hc_scale[0]) + f64::from(hc_base[h]);
                pre_w[h] = 1.0 / (1.0 + (-z).exp()) + 1e-6;
            }
            for h in 0..4 {
                let mut dot = 0.0f64;
                for k in 0..flat {
                    dot += f64::from(row[k]) * inv_rms * f64::from(hc_fn[(4 + h) * flat + k]);
                }
                let z = dot * f64::from(hc_scale[1]) + f64::from(hc_base[4 + h]);
                let expected_post = 2.0 / (1.0 + (-z).exp()) + 1e-6;
                assert!(
                    (f64::from(post[tok * 4 + h]) - expected_post).abs() < 1e-6,
                    "post mismatch at tok={tok} h={h}"
                );
            }
            for col in 0..d {
                let expected_cur: f64 =
                    (0..4).map(|h| f64::from(row[h * d + col]) * pre_w[h]).sum();
                assert!(
                    (f64::from(cur[tok * d + col]) - expected_cur).abs() < 1e-6,
                    "cur mismatch at tok={tok} col={col}"
                );
            }
        }

        // hc_post vs hc_post_in_place exact equivalence.
        let branch = det_vec(t * d, 37, 0.8);
        let mut out_post = vec![0.0f32; t * flat];
        hc_post(&cfg, &x, &branch, &post, t, &mut out_post).unwrap();
        let mut in_place = x.clone();
        hc_post_in_place(&cfg, &mut in_place, &branch, &post, t).unwrap();
        assert_eq!(out_post, in_place);

        for tok in 0..t {
            for h in 0..4 {
                let p = f64::from(post[tok * 4 + h]);
                for col in 0..d {
                    let idx = tok * flat + h * d + col;
                    let expected =
                        (f64::from(x[idx]) + f64::from(branch[tok * d + col]) * p) as f32;
                    assert_eq!(out_post[idx], expected);
                }
            }
        }

        // hc_head check.
        let head_fn = det_vec(4 * flat, 51, 0.25);
        let head_scale = [0.75f32];
        let head_base = [0.1f32, -0.2, 0.3, -0.4];
        let mut head_out = vec![0.0f32; t * d];
        hc_head(
            &cfg,
            &out_post,
            &head_fn,
            &head_scale,
            &head_base,
            t,
            &mut head_out,
        )
        .unwrap();

        for tok in 0..t {
            let row = &out_post[tok * flat..(tok + 1) * flat];
            let sum_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let inv_rms = 1.0 / (sum_sq / (flat as f64) + 1e-5).sqrt();
            let mut pre_w = [0.0f64; 4];
            for h in 0..4 {
                let mut dot = 0.0f64;
                for k in 0..flat {
                    dot += f64::from(row[k]) * inv_rms * f64::from(head_fn[h * flat + k]);
                }
                let z = dot * f64::from(head_scale[0]) + f64::from(head_base[h]);
                pre_w[h] = 1.0 / (1.0 + (-z).exp()) + 1e-6;
            }
            for col in 0..d {
                let expected: f64 = (0..4).map(|h| f64::from(row[h * d + col]) * pre_w[h]).sum();
                assert!(
                    (f64::from(head_out[tok * d + col]) - expected).abs() < 1e-6,
                    "head_out mismatch at tok={tok} col={col}"
                );
            }
        }
    }

    #[test]
    fn hc_expand_streams_and_zero_scale_identity() {
        let d = 8;
        let t = 2;
        let cfg = IhcConfig::new_4stream(d);
        let emb = det_vec(t * d, 99, 1.0);
        let mut streams = vec![0.0f32; t * 4 * d];
        hc_expand_streams(&emb, 4, d, t, &mut streams).unwrap();

        for tok in 0..t {
            for h in 0..4 {
                let slice = &streams[tok * 4 * d + h * d..tok * 4 * d + (h + 1) * d];
                assert_eq!(slice, &emb[tok * d..(tok + 1) * d]);
            }
        }

        // With hc_scale = [0, 0] and hc_base = 0, sigmoid(0) = 0.5:
        // pre[h] = 0.5 + 1e-6, post[h] = 2.0 * 0.5 + 1e-6 = 1.0 + 1e-6.
        // Sum of 4 identical streams * (0.5 + 1e-6) = (2.0 + 4e-6) * emb.
        let hc_fn = vec![0.0f32; 8 * 4 * d];
        let mut cur = vec![0.0f32; t * d];
        let mut post = vec![0.0f32; t * 4];
        hc_pre(
            &cfg,
            &streams,
            &hc_fn,
            &[0.0, 0.0],
            &[0.0; 8],
            t,
            &mut cur,
            &mut post,
        )
        .unwrap();
        for &p in &post {
            assert!((p - (1.0 + 1e-6)).abs() < 1e-7);
        }
        for (idx, &c) in cur.iter().enumerate() {
            let expected = emb[idx] * (2.0 + 4e-6);
            assert!((c - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn ihc_rejects_invalid_configs_and_shapes() {
        assert_eq!(
            IhcConfig::new_4stream(0).validate(),
            Err(IhcError::ZeroDimension("hidden_size"))
        );
        let bad_mult = IhcConfig {
            hc_mult: 0,
            ..IhcConfig::new_4stream(8)
        };
        assert_eq!(bad_mult.validate(), Err(IhcError::ZeroDimension("hc_mult")));

        let bad_eps = IhcConfig {
            hc_eps: -1e-6,
            ..IhcConfig::new_4stream(8)
        };
        assert!(matches!(
            bad_eps.validate(),
            Err(IhcError::InvalidParameter(_))
        ));

        let bad_mag = IhcConfig {
            hc_magnitude: 0.0,
            ..IhcConfig::new_4stream(8)
        };
        assert!(matches!(
            bad_mag.validate(),
            Err(IhcError::InvalidParameter(_))
        ));

        let bad_rms = IhcConfig {
            rms_norm_eps: f32::NAN,
            ..IhcConfig::new_4stream(8)
        };
        assert_eq!(
            bad_rms.validate(),
            Err(IhcError::Norm(NormError::InvalidEpsilon))
        );

        let cfg = IhcConfig::new_4stream(4);
        let mut cur = vec![0.0f32; 4];
        let mut post = vec![0.0f32; 4];
        assert!(matches!(
            hc_pre(
                &cfg,
                &[0.0; 15],
                &[0.0; 8 * 16],
                &[1.0, 1.0],
                &[0.0; 8],
                1,
                &mut cur,
                &mut post
            ),
            Err(IhcError::ShapeMismatch { field: "x", .. })
        ));
        assert!(matches!(
            hc_pre(
                &cfg,
                &[0.0; 16],
                &[0.0; 8 * 16],
                &[1.0],
                &[0.0; 8],
                1,
                &mut cur,
                &mut post
            ),
            Err(IhcError::ShapeMismatch {
                field: "hc_scale",
                ..
            })
        ));
        assert!(matches!(
            hc_head(
                &cfg,
                &[0.0; 16],
                &[0.0; 4 * 16],
                &[1.0, 2.0],
                &[0.0; 4],
                1,
                &mut cur
            ),
            Err(IhcError::ShapeMismatch {
                field: "hc_head_scale",
                ..
            })
        ));
        assert!(matches!(
            hc_post(&cfg, &[0.0; 16], &[0.0; 4], &[0.0; 3], 1, &mut [0.0; 16]),
            Err(IhcError::ShapeMismatch { field: "post", .. })
        ));
    }

    #[test]
    fn mhc_sinkhorn20_doubly_stochastic_and_extreme_logit_stability() {
        let cfg = MhcConfig::new_4stream_sinkhorn20(16);
        assert_eq!(cfg.hc_mult, 4);
        assert_eq!(cfg.sinkhorn_iters, 20);
        assert_eq!(cfg.hc_eps, 1e-6);
        assert_eq!(cfg.rms_norm_eps, 1e-20);
        assert_eq!(cfg.mix_dim().unwrap(), 24);
        cfg.validate().unwrap();

        let num_tokens = 3;
        let logits_f32: Vec<f32> = vec![
            // Token 0: moderate spread
            0.2, -1.1, 0.7, 0.4, -0.5, 1.3, -0.2, 0.8, 1.0, -0.4, 0.3, -0.9, 0.1, 0.6, -1.2, 0.5,
            // Token 1: extreme dynamic range (must not overflow/NaN)
            1000.0, -1000.0, 250.0, -500.0, -1e20, 1e20, -1e20, 0.0, 1e30, -1e30, 500.0, -500.0,
            -800.0, 800.0, -800.0, 800.0, // Token 2: uniform zeros
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let logits_f64: Vec<f64> = logits_f32.iter().map(|&v| f64::from(v)).collect();

        let mut comb_f64 = vec![0.0f64; num_tokens * 16];
        let mut comb_f32 = vec![0.0f32; num_tokens * 16];
        mhc_sinkhorn_f64(
            &logits_f64,
            cfg.hc_mult,
            num_tokens,
            cfg.sinkhorn_iters,
            f64::from(cfg.hc_eps),
            &mut comb_f64,
        )
        .unwrap();
        mhc_sinkhorn_f32(
            &logits_f32,
            cfg.hc_mult,
            num_tokens,
            cfg.sinkhorn_iters,
            cfg.hc_eps,
            &mut comb_f32,
        )
        .unwrap();

        for tok in 0..num_tokens {
            let m64 = &comb_f64[tok * 16..(tok + 1) * 16];
            let m32 = &comb_f32[tok * 16..(tok + 1) * 16];
            for i in 0..16 {
                assert!(m64[i].is_finite() && m64[i] > 0.0);
                assert!(m32[i].is_finite() && m32[i] > 0.0);
                assert!(
                    (m64[i] - f64::from(m32[i])).abs() < 1e-5,
                    "f32/f64 sinkhorn drift at tok={tok} idx={i}: {} vs {}",
                    m64[i],
                    m32[i]
                );
            }
            // With denominator `sum + hc_eps`, the exact Sinkhorn fixed-point marginal sum is
            // `1.0 - hc_eps` (since `(1 - eps) / ((1 - eps) + eps) = 1 - eps`), which is within
            // `< 1e-5` of `1.0` in FP32 and `< 1e-12` of the fixed point in FP64.
            let fixed_point = 1.0f64 - f64::from(cfg.hc_eps);
            for r in 0..4 {
                let rsum64: f64 = (0..4).map(|c| m64[r * 4 + c]).sum();
                let rsum32: f32 = (0..4).map(|c| m32[r * 4 + c]).sum();
                if tok != 1 {
                    assert!(
                        (rsum64 - fixed_point).abs() < 1e-12,
                        "f64 row sum tok={tok} r={r}: {rsum64} vs {fixed_point}"
                    );
                    assert!(
                        (rsum32 - 1.0).abs() < 1e-5,
                        "f32 row sum tok={tok} r={r}: {rsum32}"
                    );
                }
            }
            for c in 0..4 {
                let csum64: f64 = (0..4).map(|r| m64[r * 4 + c]).sum();
                let csum32: f32 = (0..4).map(|r| m32[r * 4 + c]).sum();
                if tok != 1 {
                    assert!(
                        (csum64 - fixed_point).abs() < 1e-12,
                        "f64 col sum tok={tok} c={c}: {csum64} vs {fixed_point}"
                    );
                }
                assert!(
                    (csum32 - 1.0).abs() < 1e-5,
                    "f32 col sum tok={tok} c={c}: {csum32}"
                );
            }
        }

        // With `hc_eps = 0.0` on a positive doubly-stochastic-capable matrix,
        // Sinkhorn-20 achieves exact `|sum - 1.0| < 1e-12` in FP64 and `< 1e-5` in FP32.
        let mut exact64 = vec![0.0f64; 16];
        let mut exact32 = vec![0.0f32; 16];
        mhc_sinkhorn_f64(&logits_f64[..16], 4, 1, 20, 0.0, &mut exact64).unwrap();
        mhc_sinkhorn_f32(&logits_f32[..16], 4, 1, 20, 0.0, &mut exact32).unwrap();
        for r in 0..4 {
            let rsum64: f64 = (0..4).map(|c| exact64[r * 4 + c]).sum();
            let rsum32: f32 = (0..4).map(|c| exact32[r * 4 + c]).sum();
            assert!(
                (rsum64 - 1.0).abs() < 1e-12,
                "exact f64 row sum r={r}: {rsum64}"
            );
            assert!(
                (rsum32 - 1.0).abs() < 1e-5,
                "exact f32 row sum r={r}: {rsum32}"
            );
        }
        for c in 0..4 {
            let csum64: f64 = (0..4).map(|r| exact64[r * 4 + c]).sum();
            let csum32: f32 = (0..4).map(|r| exact32[r * 4 + c]).sum();
            assert!(
                (csum64 - 1.0).abs() < 1e-12,
                "exact f64 col sum c={c}: {csum64}"
            );
            assert!(
                (csum32 - 1.0).abs() < 1e-5,
                "exact f32 col sum c={c}: {csum32}"
            );
        }
    }

    #[test]
    fn mhc_mixes_pre_post_res_and_lagged_schedule_match_f64_oracle() {
        let d = 8;
        let t = 2;
        let cfg = MhcConfig::new_4stream_sinkhorn20(d);
        let flat = cfg.flat_dim().unwrap();
        let mix_dim = cfg.mix_dim().unwrap();

        let num_layers = 4;
        let x0_f32 = det_vec(t * flat, 77, 1.0);
        let x0_f64: Vec<f64> = x0_f32.iter().map(|&v| f64::from(v)).collect();

        // Deterministic per-layer attn + ffn mHC parameters and simple linear branch transforms.
        struct LayerWeights {
            attn_fn: Vec<f32>,
            attn_scale: [f32; 3],
            attn_base: Vec<f32>,
            ffn_fn: Vec<f32>,
            ffn_scale: [f32; 3],
            ffn_base: Vec<f32>,
            attn_proj: Vec<f32>,
            ffn_proj: Vec<f32>,
        }
        let layers: Vec<LayerWeights> = (0..num_layers)
            .map(|l| {
                let s = (l as u64 + 1) * 100;
                LayerWeights {
                    attn_fn: det_vec(mix_dim * flat, s + 1, 0.2),
                    attn_scale: [0.4, 0.5, 0.3],
                    attn_base: det_vec(mix_dim, s + 2, 0.25),
                    ffn_fn: det_vec(mix_dim * flat, s + 3, 0.2),
                    ffn_scale: [0.35, 0.45, 0.25],
                    ffn_base: det_vec(mix_dim, s + 4, 0.25),
                    attn_proj: det_vec(d * d, s + 5, 0.15),
                    ffn_proj: det_vec(d * d, s + 6, 0.15),
                }
            })
            .collect();

        // Run FP64 lagged-pre_prev sequence.
        let mut streams64 = x0_f64.clone();
        let mut pre_prev64: Option<Vec<f64>> = None;
        let mut recorded_pre_prev64 = Vec::new();
        for lw in &layers {
            let attn_fn64: Vec<f64> = lw.attn_fn.iter().map(|&v| f64::from(v)).collect();
            let attn_scale64 = lw.attn_scale.map(f64::from);
            let attn_base64: Vec<f64> = lw.attn_base.iter().map(|&v| f64::from(v)).collect();
            let ffn_fn64: Vec<f64> = lw.ffn_fn.iter().map(|&v| f64::from(v)).collect();
            let ffn_scale64 = lw.ffn_scale.map(f64::from);
            let ffn_base64: Vec<f64> = lw.ffn_base.iter().map(|&v| f64::from(v)).collect();

            // Verify single-step mixes + pre + post_res explicitly against lagged schedule.
            let attn_mix =
                mhc_mixes_f64(&cfg, &streams64, &attn_fn64, &attn_scale64, &attn_base64, t)
                    .unwrap();
            let mut cur_a = vec![0.0f64; t * d];
            mhc_pre_f64(&cfg, &streams64, pre_prev64.as_deref(), t, &mut cur_a).unwrap();
            if pre_prev64.is_none() {
                // Layer 0 attention collapse must equal stream 0 verbatim.
                for tok in 0..t {
                    assert_eq!(
                        &cur_a[tok * d..(tok + 1) * d],
                        &streams64[tok * flat..tok * flat + d]
                    );
                }
            }
            let mut br_a = vec![0.0f64; t * d];
            for tok in 0..t {
                for r in 0..d {
                    br_a[tok * d + r] = (0..d)
                        .map(|c| cur_a[tok * d + c] * f64::from(lw.attn_proj[r * d + c]))
                        .sum();
                }
            }
            let mut after_attn = vec![0.0f64; t * flat];
            mhc_post_res_f64(
                &cfg,
                &streams64,
                &br_a,
                &attn_mix.post,
                &attn_mix.comb,
                t,
                &mut after_attn,
            )
            .unwrap();

            let ffn_mix =
                mhc_mixes_f64(&cfg, &after_attn, &ffn_fn64, &ffn_scale64, &ffn_base64, t).unwrap();
            let mut cur_f = vec![0.0f64; t * d];
            mhc_pre_f64(&cfg, &after_attn, Some(&attn_mix.pre), t, &mut cur_f).unwrap();
            let mut br_f = vec![0.0f64; t * d];
            for tok in 0..t {
                for r in 0..d {
                    br_f[tok * d + r] = (0..d)
                        .map(|c| cur_f[tok * d + c] * f64::from(lw.ffn_proj[r * d + c]))
                        .sum();
                }
            }
            let mut after_ffn = vec![0.0f64; t * flat];
            mhc_post_res_f64(
                &cfg,
                &after_attn,
                &br_f,
                &ffn_mix.post,
                &ffn_mix.comb,
                t,
                &mut after_ffn,
            )
            .unwrap();

            // Verify mhc_lagged_layer_f64 produces identical streams and pre_prev.
            let mut step_streams = streams64.clone();
            let mut step_pre = pre_prev64.clone();
            mhc_lagged_layer_f64(
                &cfg,
                &mut step_streams,
                &mut step_pre,
                &attn_fn64,
                &attn_scale64,
                &attn_base64,
                &ffn_fn64,
                &ffn_scale64,
                &ffn_base64,
                t,
                |cur, out| {
                    for tok in 0..t {
                        for r in 0..d {
                            out[tok * d + r] = (0..d)
                                .map(|c| cur[tok * d + c] * f64::from(lw.attn_proj[r * d + c]))
                                .sum();
                        }
                    }
                    Ok(())
                },
                |cur, out| {
                    for tok in 0..t {
                        for r in 0..d {
                            out[tok * d + r] = (0..d)
                                .map(|c| cur[tok * d + c] * f64::from(lw.ffn_proj[r * d + c]))
                                .sum();
                        }
                    }
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(step_streams, after_ffn);
            assert_eq!(step_pre.as_ref().unwrap(), &ffn_mix.pre);

            streams64 = after_ffn;
            pre_prev64 = Some(ffn_mix.pre.clone());
            recorded_pre_prev64.push(ffn_mix.pre);
        }

        let mut final64 = vec![0.0f64; t * d];
        mhc_pre_f64(&cfg, &streams64, pre_prev64.as_deref(), t, &mut final64).unwrap();

        // Run FP32 lagged-pre_prev sequence and verify agreement with FP64 oracle.
        let mut streams32 = x0_f32;
        let mut pre_prev32: Option<Vec<f32>> = None;
        for (idx, lw) in layers.iter().enumerate() {
            mhc_lagged_layer_f32(
                &cfg,
                &mut streams32,
                &mut pre_prev32,
                &lw.attn_fn,
                &lw.attn_scale,
                &lw.attn_base,
                &lw.ffn_fn,
                &lw.ffn_scale,
                &lw.ffn_base,
                t,
                |cur, out| {
                    for tok in 0..t {
                        for r in 0..d {
                            out[tok * d + r] = (0..d)
                                .map(|c| cur[tok * d + c] * lw.attn_proj[r * d + c])
                                .sum();
                        }
                    }
                    Ok(())
                },
                |cur, out| {
                    for tok in 0..t {
                        for r in 0..d {
                            out[tok * d + r] = (0..d)
                                .map(|c| cur[tok * d + c] * lw.ffn_proj[r * d + c])
                                .sum();
                        }
                    }
                    Ok(())
                },
            )
            .unwrap();
            for (a, b) in pre_prev32
                .as_ref()
                .unwrap()
                .iter()
                .zip(recorded_pre_prev64[idx].iter())
            {
                assert!((f64::from(*a) - b).abs() < 1e-5);
            }
        }
        let mut final32 = vec![0.0f32; t * d];
        mhc_pre_f32(&cfg, &streams32, pre_prev32.as_deref(), t, &mut final32).unwrap();
        for (a, b) in final32.iter().zip(final64.iter()) {
            assert!((f64::from(*a) - b).abs() < 1e-5);
        }

        // Validation guards.
        let bad_iters = MhcConfig {
            sinkhorn_iters: 0,
            ..cfg
        };
        assert_eq!(
            bad_iters.validate(),
            Err(IhcError::ZeroDimension("sinkhorn_iters"))
        );
        assert!(matches!(
            mhc_mixes_f32(
                &cfg,
                &streams32,
                &layers[0].attn_fn,
                &[1.0, 1.0],
                &layers[0].attn_base,
                t
            ),
            Err(IhcError::ShapeMismatch {
                field: "hc_scale",
                ..
            })
        ));
    }
}
