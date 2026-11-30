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
}
