//! Sliding-window attention ring buffers, causal masking, L2 clipping,
//! log-position scaling, relative positional logits, and attention sinks.

use std::fmt;
use std::ops::Range;

use crate::{rms_norm_f64, NormError};

/// Numerical constant matching `inkling2_loop` L2 clipping denominator epsilon.
const L2_CLIP_EPS: f64 = 1e-6;

/// Errors returned by [`SwaWindowConfig`], [`SwaRingBuffer`], and attention references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwaError {
    /// A required size or count parameter is zero.
    ZeroDimension(&'static str),
    /// Derived buffer size overflowed `usize`.
    SizeOverflow,
    /// `num_q_heads` is not a multiple of `num_kv_heads`.
    InvalidGqaRatio {
        num_q_heads: usize,
        num_kv_heads: usize,
    },
    /// Slice length did not match declared geometry.
    ShapeMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Logical position requested is outside `0..logical_len` or already evicted.
    PositionUnavailable {
        position: usize,
        logical_len: usize,
        window_size: usize,
    },
    /// Rewind requested a target outside the valid snapshot window.
    InvalidRewind {
        snapshot_len: usize,
        keep_accepted: usize,
        current_len: usize,
        window_size: usize,
    },
    /// Snapshot came from a ring with incompatible configuration.
    IncompatibleSnapshot,
    /// Clip threshold or log-scaling hyperparameter is invalid.
    InvalidParameter(&'static str),
    /// Underlying normalization failure.
    Norm(NormError),
}

impl fmt::Display for SwaError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(field) => write!(formatter, "SWA {field} must be non-zero"),
            Self::SizeOverflow => formatter.write_str("SWA buffer size overflows usize"),
            Self::InvalidGqaRatio {
                num_q_heads,
                num_kv_heads,
            } => write!(
                formatter,
                "num_q_heads ({num_q_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
            ),
            Self::ShapeMismatch {
                field,
                expected,
                actual,
            } => write!(
                formatter,
                "SWA {field} length mismatch: expected {expected}, got {actual}"
            ),
            Self::PositionUnavailable {
                position,
                logical_len,
                window_size,
            } => write!(
                formatter,
                "logical position {position} is unavailable (logical_len={logical_len}, window_size={window_size})"
            ),
            Self::InvalidRewind {
                snapshot_len,
                keep_accepted,
                current_len,
                window_size,
            } => write!(
                formatter,
                "cannot rewind SWA ring from {current_len} to {snapshot_len}+{keep_accepted} (window_size={window_size})"
            ),
            Self::IncompatibleSnapshot => {
                formatter.write_str("snapshot configuration does not match target SWA ring")
            }
            Self::InvalidParameter(reason) => write!(formatter, "invalid SWA parameter: {reason}"),
            Self::Norm(err) => write!(formatter, "{err}"),
        }
    }
}

impl std::error::Error for SwaError {}

impl From<NormError> for SwaError {
    fn from(value: NormError) -> Self {
        Self::Norm(value)
    }
}

/// Sliding-window KV ring geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwaWindowConfig {
    /// Maximum number of causal positions retained in the sliding window.
    pub window_size: usize,
    /// Per-head key/value width.
    pub head_dim: usize,
    /// Number of key/value heads per token.
    pub num_kv_heads: usize,
}

impl SwaWindowConfig {
    /// Construct and validate a [`SwaWindowConfig`].
    pub fn new(window_size: usize, head_dim: usize, num_kv_heads: usize) -> Result<Self, SwaError> {
        let cfg = Self {
            window_size,
            head_dim,
            num_kv_heads,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate non-zero dimensions and non-overflowing ring capacity.
    pub fn validate(&self) -> Result<(), SwaError> {
        if self.window_size == 0 {
            return Err(SwaError::ZeroDimension("window_size"));
        }
        if self.head_dim == 0 {
            return Err(SwaError::ZeroDimension("head_dim"));
        }
        if self.num_kv_heads == 0 {
            return Err(SwaError::ZeroDimension("num_kv_heads"));
        }
        let kv_dim = self.kv_dim()?;
        self.window_size
            .checked_mul(kv_dim)
            .ok_or(SwaError::SizeOverflow)?;
        Ok(())
    }

    /// Concatenated KV width per token (`num_kv_heads * head_dim`).
    pub fn kv_dim(&self) -> Result<usize, SwaError> {
        self.num_kv_heads
            .checked_mul(self.head_dim)
            .ok_or(SwaError::SizeOverflow)
    }
}

/// Captured state of an [`SwaRingBuffer`] before speculative verification.
///
/// Enables both full rewind to `logical_len` and partial-accept rewind
/// (`logical_len + keep_accepted`) with zero token replay, even when rejected
/// speculative tokens wrapped around and overwrote older window entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwaSnapshot<T = f32> {
    config: SwaWindowConfig,
    logical_len: usize,
    k_ring: Vec<T>,
    v_ring: Vec<T>,
    slot_positions: Vec<Option<usize>>,
}

impl<T> SwaSnapshot<T> {
    /// Logical sequence length recorded when the snapshot was taken.
    pub const fn logical_len(&self) -> usize {
        self.logical_len
    }
}

/// Ring-indexed KV cache bounded to `window_size` entries.
#[derive(Debug, Clone)]
pub struct SwaRingBuffer<T = f32> {
    config: SwaWindowConfig,
    kv_dim: usize,
    logical_len: usize,
    k_ring: Vec<T>,
    v_ring: Vec<T>,
    slot_positions: Vec<Option<usize>>,
}

impl<T: Clone + Default> SwaRingBuffer<T> {
    /// Allocate a new ring buffer for `config`.
    pub fn new(config: SwaWindowConfig) -> Result<Self, SwaError> {
        config.validate()?;
        let kv_dim = config.kv_dim()?;
        let total = config
            .window_size
            .checked_mul(kv_dim)
            .ok_or(SwaError::SizeOverflow)?;
        Ok(Self {
            config,
            kv_dim,
            logical_len: 0,
            k_ring: vec![T::default(); total],
            v_ring: vec![T::default(); total],
            slot_positions: vec![None; config.window_size],
        })
    }

    /// Ring configuration.
    pub const fn config(&self) -> SwaWindowConfig {
        self.config
    }

    /// Total number of logical tokens pushed (minus any rewound tail).
    pub const fn logical_len(&self) -> usize {
        self.logical_len
    }

    /// True when no tokens are currently stored.
    pub const fn is_empty(&self) -> bool {
        self.logical_len == 0
    }

    /// Clear all cached entries and reset `logical_len` to `0`.
    pub fn reset(&mut self) {
        self.logical_len = 0;
        self.slot_positions.fill(None);
    }

    /// Push one token's `(k, v)` vectors (`[num_kv_heads * head_dim]`) at the
    /// next logical position, returning that logical position.
    pub fn push(&mut self, k: &[T], v: &[T]) -> Result<usize, SwaError> {
        if k.len() != self.kv_dim {
            return Err(SwaError::ShapeMismatch {
                field: "k",
                expected: self.kv_dim,
                actual: k.len(),
            });
        }
        if v.len() != self.kv_dim {
            return Err(SwaError::ShapeMismatch {
                field: "v",
                expected: self.kv_dim,
                actual: v.len(),
            });
        }
        let pos = self.logical_len;
        let next_len = pos.checked_add(1).ok_or(SwaError::SizeOverflow)?;
        let slot = pos % self.config.window_size;
        let start = slot * self.kv_dim;
        let end = start + self.kv_dim;
        self.k_ring[start..end].clone_from_slice(k);
        self.v_ring[start..end].clone_from_slice(v);
        self.slot_positions[slot] = Some(pos);
        self.logical_len = next_len;
        Ok(pos)
    }

    /// Causal sliding-window range `[start, query_pos + 1)` visible to `query_pos`.
    pub fn window_range(&self, query_pos: usize) -> Result<Range<usize>, SwaError> {
        if query_pos >= self.logical_len {
            return Err(SwaError::PositionUnavailable {
                position: query_pos,
                logical_len: self.logical_len,
                window_size: self.config.window_size,
            });
        }
        let end = query_pos + 1;
        let start = end.saturating_sub(self.config.window_size);
        let earliest_resident = self.logical_len.saturating_sub(self.config.window_size);
        if start < earliest_resident && query_pos < earliest_resident {
            return Err(SwaError::PositionUnavailable {
                position: query_pos,
                logical_len: self.logical_len,
                window_size: self.config.window_size,
            });
        }
        Ok(start.max(earliest_resident)..end)
    }

    /// Active resident logical range for the latest sequence state.
    pub fn current_window_range(&self) -> Range<usize> {
        self.logical_len.saturating_sub(self.config.window_size)..self.logical_len
    }

    /// Borrow `(k, v)` for `logical_pos` if it is still resident in the ring.
    pub fn entry(&self, logical_pos: usize) -> Result<(&[T], &[T]), SwaError> {
        if logical_pos >= self.logical_len {
            return Err(SwaError::PositionUnavailable {
                position: logical_pos,
                logical_len: self.logical_len,
                window_size: self.config.window_size,
            });
        }
        let slot = logical_pos % self.config.window_size;
        if self.slot_positions[slot] != Some(logical_pos) {
            return Err(SwaError::PositionUnavailable {
                position: logical_pos,
                logical_len: self.logical_len,
                window_size: self.config.window_size,
            });
        }
        let start = slot * self.kv_dim;
        let end = start + self.kv_dim;
        Ok((&self.k_ring[start..end], &self.v_ring[start..end]))
    }

    /// Capture a snapshot for zero-replay speculative verification rollback.
    pub fn snapshot(&self) -> SwaSnapshot<T> {
        SwaSnapshot {
            config: self.config,
            logical_len: self.logical_len,
            k_ring: self.k_ring.clone(),
            v_ring: self.v_ring.clone(),
            slot_positions: self.slot_positions.clone(),
        }
    }

    /// Rewind completely back to `snapshot.logical_len()`.
    pub fn rewind(&mut self, snapshot: &SwaSnapshot<T>) -> Result<(), SwaError> {
        self.rewind_keep(snapshot, 0)
    }

    /// Rewind speculative tail while keeping `keep_accepted` tokens pushed after
    /// `snapshot` (`target_len = snapshot.logical_len() + keep_accepted`),
    /// restoring any ring slots overwritten by rejected draft tokens directly
    /// from `snapshot` with zero token replay.
    pub fn rewind_keep(
        &mut self,
        snapshot: &SwaSnapshot<T>,
        keep_accepted: usize,
    ) -> Result<(), SwaError> {
        if snapshot.config != self.config {
            return Err(SwaError::IncompatibleSnapshot);
        }
        let target_len = snapshot
            .logical_len
            .checked_add(keep_accepted)
            .ok_or(SwaError::SizeOverflow)?;
        if target_len > self.logical_len {
            return Err(SwaError::InvalidRewind {
                snapshot_len: snapshot.logical_len,
                keep_accepted,
                current_len: self.logical_len,
                window_size: self.config.window_size,
            });
        }
        let pushed_since_snap = self.logical_len - snapshot.logical_len;
        if keep_accepted > 0 && pushed_since_snap > self.config.window_size {
            return Err(SwaError::InvalidRewind {
                snapshot_len: snapshot.logical_len,
                keep_accepted,
                current_len: self.logical_len,
                window_size: self.config.window_size,
            });
        }

        if keep_accepted == 0 {
            self.k_ring.clone_from(&snapshot.k_ring);
            self.v_ring.clone_from(&snapshot.v_ring);
            self.slot_positions.clone_from(&snapshot.slot_positions);
            self.logical_len = snapshot.logical_len;
            return Ok(());
        }

        // For every rejected position `p` in `target_len..self.logical_len`, its
        // physical slot `p % W` before `target_len` held either `p - W` (which
        // is `< snapshot.logical_len` since `self.logical_len - snapshot.logical_len <= W`)
        // or `None` if `p < W` — in both cases `snapshot` holds the exact prior
        // contents of that physical slot!
        for rejected_pos in target_len..self.logical_len {
            let slot = rejected_pos % self.config.window_size;
            let start = slot * self.kv_dim;
            let end = start + self.kv_dim;
            self.k_ring[start..end].clone_from_slice(&snapshot.k_ring[start..end]);
            self.v_ring[start..end].clone_from_slice(&snapshot.v_ring[start..end]);
            self.slot_positions[slot] = snapshot.slot_positions[slot];
        }
        self.logical_len = target_len;
        Ok(())
    }
}

/// Apply optional elementwise `scale` followed by L2 norm clipping to `threshold`:
/// `v = scale ? x * scale : x`, `out = v * min(1, threshold / (||v||_2 + 1e-6))`.
pub fn l2_clip(
    x: &[f32],
    scale: Option<&[f32]>,
    threshold: f32,
    out: &mut [f32],
) -> Result<(), SwaError> {
    let n = x.len();
    if n == 0 {
        return Err(SwaError::ZeroDimension("l2_clip_len"));
    }
    if out.len() != n {
        return Err(SwaError::ShapeMismatch {
            field: "out",
            expected: n,
            actual: out.len(),
        });
    }
    if let Some(sc) = scale {
        if sc.len() != n {
            return Err(SwaError::ShapeMismatch {
                field: "scale",
                expected: n,
                actual: sc.len(),
            });
        }
    }
    if !threshold.is_finite() || threshold <= 0.0 {
        return Err(SwaError::InvalidParameter(
            "l2_clip threshold must be finite and positive",
        ));
    }

    let mut sum_sq = 0.0f64;
    let mut scaled = vec![0.0f64; n];
    for (idx, dst) in scaled.iter_mut().enumerate() {
        let val = match scale {
            Some(sc) => f64::from(x[idx]) * f64::from(sc[idx]),
            None => f64::from(x[idx]),
        };
        *dst = val;
        sum_sq += val * val;
    }
    let norm = sum_sq.sqrt() + L2_CLIP_EPS;
    let factor = (f64::from(threshold) / norm).min(1.0);
    for (dst, &val) in out.iter_mut().zip(scaled.iter()) {
        *dst = (val * factor) as f32;
    }
    Ok(())
}

/// Compute log-position attention scaling factor:
/// `tau(pos) = 1 + alpha * ln(max(1, (pos + 1) / n_floor))`.
pub fn log_position_scale(pos: usize, n_floor: usize, alpha: f32) -> Result<f32, SwaError> {
    if n_floor == 0 {
        return Err(SwaError::ZeroDimension("log_scaling_n_floor"));
    }
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(SwaError::InvalidParameter(
            "log_scaling_alpha must be finite and non-negative",
        ));
    }
    let ratio = ((pos as f64) + 1.0) / (n_floor as f64);
    Ok((1.0 + f64::from(alpha) * ratio.max(1.0).ln()) as f32)
}

/// Optional Q/K L2 clipping configuration for [`SwaAttentionInput`].
#[derive(Debug, Clone, Copy)]
pub struct QkClipConfig<'a> {
    /// Maximum L2 norm threshold per head (e.g. `22.627417`).
    pub threshold: f32,
    /// Optional per-head (`[num_q_heads * head_dim]`) or shared (`[head_dim]`) query scale.
    pub q_scale: Option<&'a [f32]>,
    /// Whether cached keys should also be L2-clipped per KV head on read.
    pub clip_keys: bool,
}

/// Optional relative positional logit configuration for [`SwaAttentionInput`].
#[derive(Debug, Clone, Copy)]
pub struct RelPosConfig<'a> {
    /// Per-token relative query vectors `[num_queries, num_q_heads * d_rel]`.
    pub r_queries: &'a [f32],
    /// Distance projection matrix `[d_rel, rel_extent]`. Distances `>= rel_extent` map to `0`.
    pub rel_proj: &'a [f32],
    /// Per-head relative feature width.
    pub d_rel: usize,
    /// Maximum relative distance bucket count.
    pub rel_extent: usize,
    /// Optional L2 clip threshold applied to each head's `r_query` (e.g. `8.0`).
    pub clip_threshold: Option<f32>,
    /// Optional per-head (`[num_q_heads * d_rel]`) or shared (`[d_rel]`) `r_query` scale.
    pub clip_scale: Option<&'a [f32]>,
}

/// Optional log-position query/relative scaling (`tau(pos)`).
#[derive(Debug, Clone, Copy)]
pub struct LogScaleConfig {
    /// Position floor before log growth starts (e.g. `8192`).
    pub n_floor: usize,
    /// Log growth slope (e.g. `0.1`).
    pub alpha: f32,
}

/// Descriptor for exact FP64-accumulated global or sliding-window GQA attention.
#[derive(Debug, Clone, Copy)]
pub struct SwaAttentionInput<'a> {
    /// Query activations `[num_queries, num_q_heads * head_dim]`.
    pub q: &'a [f32],
    /// Logical sequence position of each query row (`[num_queries]`).
    pub query_positions: &'a [usize],
    /// Total query attention heads.
    pub num_q_heads: usize,
    /// Total KV attention heads (`num_q_heads % num_kv_heads == 0`).
    pub num_kv_heads: usize,
    /// Per-head feature dimension.
    pub head_dim: usize,
    /// Sliding window bound (`Some(W)` for SWA, `None` for full global causal).
    pub window_size: Option<usize>,
    /// Optional per-query attention sink logits `[num_queries, num_q_heads]`.
    pub sinks: Option<&'a [f32]>,
    /// Optional output gate logits `[num_queries, num_q_heads * head_dim]` (`out *= sigmoid(gate)`).
    pub attn_gate: Option<&'a [f32]>,
    /// Optional Q/K L2 clipping.
    pub qk_clip: Option<QkClipConfig<'a>>,
    /// Optional headless RMSNorm epsilon applied per KV head to `V` on read.
    pub value_rms_norm_eps: Option<f32>,
    /// Optional clipped relative positional logits.
    pub rel_pos: Option<RelPosConfig<'a>>,
    /// Optional log-position scaling applied to `Q` and `R`.
    pub log_scale: Option<LogScaleConfig>,
}

fn validate_attention_common(
    input: &SwaAttentionInput<'_>,
    out_len: usize,
) -> Result<(usize, usize, usize), SwaError> {
    if input.num_q_heads == 0 {
        return Err(SwaError::ZeroDimension("num_q_heads"));
    }
    if input.num_kv_heads == 0 {
        return Err(SwaError::ZeroDimension("num_kv_heads"));
    }
    if input.head_dim == 0 {
        return Err(SwaError::ZeroDimension("head_dim"));
    }
    if !input.num_q_heads.is_multiple_of(input.num_kv_heads) {
        return Err(SwaError::InvalidGqaRatio {
            num_q_heads: input.num_q_heads,
            num_kv_heads: input.num_kv_heads,
        });
    }
    if let Some(0) = input.window_size {
        return Err(SwaError::ZeroDimension("window_size"));
    }
    let num_queries = input.query_positions.len();
    let q_dim = input
        .num_q_heads
        .checked_mul(input.head_dim)
        .ok_or(SwaError::SizeOverflow)?;
    let kv_dim = input
        .num_kv_heads
        .checked_mul(input.head_dim)
        .ok_or(SwaError::SizeOverflow)?;
    let expected_q = num_queries
        .checked_mul(q_dim)
        .ok_or(SwaError::SizeOverflow)?;
    if input.q.len() != expected_q {
        return Err(SwaError::ShapeMismatch {
            field: "q",
            expected: expected_q,
            actual: input.q.len(),
        });
    }
    if out_len != expected_q {
        return Err(SwaError::ShapeMismatch {
            field: "out",
            expected: expected_q,
            actual: out_len,
        });
    }
    if let Some(sinks) = input.sinks {
        let expected_sinks = num_queries
            .checked_mul(input.num_q_heads)
            .ok_or(SwaError::SizeOverflow)?;
        if sinks.len() != expected_sinks {
            return Err(SwaError::ShapeMismatch {
                field: "sinks",
                expected: expected_sinks,
                actual: sinks.len(),
            });
        }
    }
    if let Some(gate) = input.attn_gate {
        if gate.len() != expected_q {
            return Err(SwaError::ShapeMismatch {
                field: "attn_gate",
                expected: expected_q,
                actual: gate.len(),
            });
        }
    }
    if let Some(qk) = input.qk_clip {
        if !qk.threshold.is_finite() || qk.threshold <= 0.0 {
            return Err(SwaError::InvalidParameter(
                "qk_clip threshold must be finite and positive",
            ));
        }
        if let Some(qsc) = qk.q_scale {
            if qsc.len() != q_dim && qsc.len() != input.head_dim {
                return Err(SwaError::ShapeMismatch {
                    field: "qk_clip.q_scale",
                    expected: q_dim,
                    actual: qsc.len(),
                });
            }
        }
    }
    if let Some(eps) = input.value_rms_norm_eps {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(SwaError::InvalidParameter(
                "value_rms_norm_eps must be finite and positive",
            ));
        }
    }
    if let Some(rel) = input.rel_pos {
        if rel.d_rel == 0 {
            return Err(SwaError::ZeroDimension("d_rel"));
        }
        if rel.rel_extent == 0 {
            return Err(SwaError::ZeroDimension("rel_extent"));
        }
        let r_row = input
            .num_q_heads
            .checked_mul(rel.d_rel)
            .ok_or(SwaError::SizeOverflow)?;
        let expected_r = num_queries
            .checked_mul(r_row)
            .ok_or(SwaError::SizeOverflow)?;
        if rel.r_queries.len() != expected_r {
            return Err(SwaError::ShapeMismatch {
                field: "rel_pos.r_queries",
                expected: expected_r,
                actual: rel.r_queries.len(),
            });
        }
        let expected_proj = rel
            .d_rel
            .checked_mul(rel.rel_extent)
            .ok_or(SwaError::SizeOverflow)?;
        if rel.rel_proj.len() != expected_proj {
            return Err(SwaError::ShapeMismatch {
                field: "rel_pos.rel_proj",
                expected: expected_proj,
                actual: rel.rel_proj.len(),
            });
        }
        if let Some(th) = rel.clip_threshold {
            if !th.is_finite() || th <= 0.0 {
                return Err(SwaError::InvalidParameter(
                    "rel_pos.clip_threshold must be finite and positive",
                ));
            }
        }
        if let Some(rsc) = rel.clip_scale {
            if rsc.len() != r_row && rsc.len() != rel.d_rel {
                return Err(SwaError::ShapeMismatch {
                    field: "rel_pos.clip_scale",
                    expected: r_row,
                    actual: rsc.len(),
                });
            }
        }
    }
    Ok((num_queries, q_dim, kv_dim))
}

fn l2_clip_vec_f64(src: &[f32], scale: Option<&[f32]>, threshold: Option<f32>) -> Vec<f64> {
    let mut v: Vec<f64> = match scale {
        Some(sc) => src
            .iter()
            .zip(sc.iter())
            .map(|(&x, &s)| f64::from(x) * f64::from(s))
            .collect(),
        None => src.iter().map(|&x| f64::from(x)).collect(),
    };
    if let Some(th) = threshold {
        let sum_sq: f64 = v.iter().map(|&x| x * x).sum();
        let factor = (f64::from(th) / (sum_sq.sqrt() + L2_CLIP_EPS)).min(1.0);
        for elem in &mut v {
            *elem *= factor;
        }
    }
    v
}

/// Core FP64 attention evaluation shared by flat-cache and ring-backed entry points.
fn eval_attention_with_kv<'a, F>(
    input: &SwaAttentionInput<'_>,
    out: &mut [f32],
    mut fetch_kv: F,
) -> Result<(), SwaError>
where
    F: FnMut(usize) -> Result<(&'a [f32], &'a [f32]), SwaError>,
{
    let (num_queries, q_dim, _kv_dim) = validate_attention_common(input, out.len())?;
    if num_queries == 0 {
        return Ok(());
    }

    let n_rep = input.num_q_heads / input.num_kv_heads;
    let hd = input.head_dim;
    let inv_sqrt_hd = 1.0 / (hd as f64).sqrt();

    for (qi, &pos) in input.query_positions.iter().enumerate() {
        let tau = match input.log_scale {
            Some(ls) => f64::from(log_position_scale(pos, ls.n_floor, ls.alpha)?),
            None => 1.0,
        };

        let k_end = pos.checked_add(1).ok_or(SwaError::SizeOverflow)?;
        let k_start = match input.window_size {
            Some(win) => k_end.saturating_sub(win),
            None => 0,
        };

        // Prepare per-head Q vectors in f64 (optional Q L2 clip + log-pos tau).
        let q_row = &input.q[qi * q_dim..(qi + 1) * q_dim];
        let mut q_heads = Vec::with_capacity(input.num_q_heads);
        for h in 0..input.num_q_heads {
            let q_slice = &q_row[h * hd..(h + 1) * hd];
            let (q_sc, q_th) = match input.qk_clip {
                Some(qk) => {
                    let sc = qk.q_scale.map(|s| {
                        if s.len() == q_dim {
                            &s[h * hd..(h + 1) * hd]
                        } else {
                            s
                        }
                    });
                    (sc, Some(qk.threshold))
                }
                None => (None, None),
            };
            let mut qh = l2_clip_vec_f64(q_slice, q_sc, q_th);
            if tau != 1.0 {
                for elem in &mut qh {
                    *elem *= tau;
                }
            }
            q_heads.push(qh);
        }

        // Prepare optional relative bias table `[num_q_heads][rel_extent + 1]`.
        let rel_table: Option<(usize, Vec<f64>)> = if let Some(rel) = input.rel_pos {
            let r_row_dim = input.num_q_heads * rel.d_rel;
            let r_row = &rel.r_queries[qi * r_row_dim..(qi + 1) * r_row_dim];
            let stride = rel.rel_extent + 1;
            let mut table = vec![0.0f64; input.num_q_heads * stride];
            let max_d = pos.min(rel.rel_extent - 1);
            for h in 0..input.num_q_heads {
                let r_slice = &r_row[h * rel.d_rel..(h + 1) * rel.d_rel];
                let r_sc = rel.clip_scale.map(|s| {
                    if s.len() == r_row_dim {
                        &s[h * rel.d_rel..(h + 1) * rel.d_rel]
                    } else {
                        s
                    }
                });
                let mut rh = l2_clip_vec_f64(r_slice, r_sc, rel.clip_threshold);
                if tau != 1.0 {
                    for elem in &mut rh {
                        *elem *= tau;
                    }
                }
                for d in 0..=max_d {
                    let mut acc = 0.0f64;
                    for (rc, &rv) in rh.iter().enumerate() {
                        acc += rv * f64::from(rel.rel_proj[rc * rel.rel_extent + d]);
                    }
                    table[h * stride + d] = acc;
                }
                table[h * stride + rel.rel_extent] = 0.0;
            }
            Some((rel.rel_extent, table))
        } else {
            None
        };

        // Gather visible KV vectors across `k_start..k_end`.
        let visible_len = k_end - k_start;
        let mut k_vis: Vec<Vec<f64>> = Vec::with_capacity(visible_len * input.num_kv_heads);
        let mut v_vis: Vec<Vec<f64>> = Vec::with_capacity(visible_len * input.num_kv_heads);
        for kp in k_start..k_end {
            let (k_tok, v_tok) = fetch_kv(kp)?;
            for kh in 0..input.num_kv_heads {
                let ks = &k_tok[kh * hd..(kh + 1) * hd];
                let vs = &v_tok[kh * hd..(kh + 1) * hd];
                let k_th = input
                    .qk_clip
                    .and_then(|qk| qk.clip_keys.then_some(qk.threshold));
                k_vis.push(l2_clip_vec_f64(ks, None, k_th));

                let mut vh: Vec<f64> = vs.iter().map(|&x| f64::from(x)).collect();
                if let Some(eps) = input.value_rms_norm_eps {
                    let raw = vh.clone();
                    rms_norm_f64(&raw, None, f64::from(eps), &mut vh)?;
                }
                v_vis.push(vh);
            }
        }

        // Exact two-pass softmax + weighted value sum per query head.
        let out_row = &mut out[qi * q_dim..(qi + 1) * q_dim];
        for (h, qh) in q_heads.iter().enumerate() {
            let kvh = h / n_rep;
            let mut scores = Vec::with_capacity(visible_len);
            let mut max_score = match input.sinks {
                Some(sinks) => f64::from(sinks[qi * input.num_q_heads + h]),
                None => f64::NEG_INFINITY,
            };

            for (step, kp) in (k_start..k_end).enumerate() {
                let kh_vec = &k_vis[step * input.num_kv_heads + kvh];
                let dot: f64 = qh.iter().zip(kh_vec.iter()).map(|(&a, &b)| a * b).sum();
                let rel_bias = match &rel_table {
                    Some((extent, tbl)) => {
                        let dist = (pos - kp).min(*extent);
                        tbl[h * (*extent + 1) + dist]
                    }
                    None => 0.0,
                };
                let sc = dot * inv_sqrt_hd + rel_bias;
                if sc > max_score {
                    max_score = sc;
                }
                scores.push(sc);
            }

            let mut denom = match input.sinks {
                Some(sinks) => (f64::from(sinks[qi * input.num_q_heads + h]) - max_score).exp(),
                None => 0.0,
            };
            let mut acc_v = vec![0.0f64; hd];
            for (step, &sc) in scores.iter().enumerate() {
                let w = (sc - max_score).exp();
                denom += w;
                let vh_vec = &v_vis[step * input.num_kv_heads + kvh];
                for (dst, &vv) in acc_v.iter_mut().zip(vh_vec.iter()) {
                    *dst += w * vv;
                }
            }

            let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            let head_out = &mut out_row[h * hd..(h + 1) * hd];
            for (j, dst) in head_out.iter_mut().enumerate() {
                let mut val = acc_v[j] * inv_denom;
                if let Some(gate) = input.attn_gate {
                    let g = f64::from(gate[qi * q_dim + h * hd + j]);
                    let sig = 1.0 / (1.0 + (-g).exp());
                    val *= sig;
                }
                *dst = val as f32;
            }
        }
    }
    Ok(())
}

/// Exact FP64-accumulated causal/sliding-window GQA attention over contiguous
/// `[cache_len, num_kv_heads * head_dim]` K/V caches.
pub fn swa_attention_reference(
    input: &SwaAttentionInput<'_>,
    k_cache: &[f32],
    v_cache: &[f32],
    cache_len: usize,
    out: &mut [f32],
) -> Result<(), SwaError> {
    let (_num_queries, _q_dim, kv_dim) = validate_attention_common(input, out.len())?;
    let expected_kv = cache_len
        .checked_mul(kv_dim)
        .ok_or(SwaError::SizeOverflow)?;
    if k_cache.len() != expected_kv {
        return Err(SwaError::ShapeMismatch {
            field: "k_cache",
            expected: expected_kv,
            actual: k_cache.len(),
        });
    }
    if v_cache.len() != expected_kv {
        return Err(SwaError::ShapeMismatch {
            field: "v_cache",
            expected: expected_kv,
            actual: v_cache.len(),
        });
    }
    for &pos in input.query_positions {
        if pos >= cache_len {
            return Err(SwaError::PositionUnavailable {
                position: pos,
                logical_len: cache_len,
                window_size: input.window_size.unwrap_or(cache_len),
            });
        }
    }

    eval_attention_with_kv(input, out, |kp| {
        let start = kp * kv_dim;
        let end = start + kv_dim;
        Ok((&k_cache[start..end], &v_cache[start..end]))
    })
}

/// Exact FP64-accumulated sliding-window GQA attention backed directly by an
/// [`SwaRingBuffer<f32>`].
pub fn swa_attention_ring_reference(
    input: &SwaAttentionInput<'_>,
    ring: &SwaRingBuffer<f32>,
    out: &mut [f32],
) -> Result<(), SwaError> {
    let expected_win = ring.config().window_size;
    if input.window_size != Some(expected_win) {
        return Err(SwaError::InvalidParameter(
            "ring-backed attention requires window_size == Some(ring.config().window_size)",
        ));
    }
    eval_attention_with_kv(input, out, |kp| ring.entry(kp))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_wraps_and_supports_zero_replay_partial_speculative_rollback() {
        let cfg = SwaWindowConfig::new(4, 2, 2).expect("valid config");
        let mut ring = SwaRingBuffer::<f32>::new(cfg).unwrap();

        let make_kv = |pos: usize| -> ([f32; 4], [f32; 4]) {
            let b = (pos as f32 + 1.0) * 10.0;
            (
                [b, b + 1.0, b + 2.0, b + 3.0],
                [-b, -b - 1.0, -b - 2.0, -b - 3.0],
            )
        };

        // Prefill 6 tokens (0..6) into window_size=4 -> resident window is 2..6.
        for pos in 0..6 {
            let (k, v) = make_kv(pos);
            assert_eq!(ring.push(&k, &v).unwrap(), pos);
        }
        assert_eq!(ring.logical_len(), 6);
        assert_eq!(ring.current_window_range(), 2..6);
        assert!(ring.entry(1).is_err(), "evicted position 1 must be refused");
        assert_eq!(ring.entry(2).unwrap().0, &make_kv(2).0);
        assert_eq!(ring.entry(5).unwrap().0, &make_kv(5).0);

        // Snapshot at len=6, then push W=4 speculative tokens (6, 7, 8, 9),
        // which overwrite ALL 4 slots in the ring!
        let snap = ring.snapshot();
        for draft_pos in 6..10 {
            let (mut k, mut v) = make_kv(draft_pos);
            // Tag draft tokens distinctively so stale draft bytes are unmistakable.
            for x in &mut k {
                *x += 999.0;
            }
            for x in &mut v {
                *x -= 999.0;
            }
            ring.push(&k, &v).unwrap();
        }
        assert_eq!(ring.logical_len(), 10);

        // Accept k = 2 draft tokens (positions 6 and 7), rejecting 8 and 9!
        // At target_len = 8, active window is 4..8: positions 4 and 5 MUST be
        // restored from `snap` (even though 8 and 9 overwrote their ring slots!),
        // while 6 and 7 stay from the verified draft batch with ZERO replay!
        ring.rewind_keep(&snap, 2).unwrap();
        assert_eq!(ring.logical_len(), 8);
        assert_eq!(ring.current_window_range(), 4..8);
        assert!(ring.entry(3).is_err());
        assert_eq!(ring.entry(4).unwrap().0, &make_kv(4).0);
        assert_eq!(ring.entry(5).unwrap().0, &make_kv(5).0);
        assert_eq!(ring.entry(6).unwrap().0[0], make_kv(6).0[0] + 999.0);
        assert_eq!(ring.entry(7).unwrap().0[0], make_kv(7).0[0] + 999.0);

        // Full rewind to snapshot len=6 restores 2..6 bit-for-bit.
        ring.rewind(&snap).unwrap();
        assert_eq!(ring.logical_len(), 6);
        for pos in 2..6 {
            let (k_ref, v_ref) = make_kv(pos);
            let (k_got, v_got) = ring.entry(pos).unwrap();
            assert_eq!(k_got, &k_ref);
            assert_eq!(v_got, &v_ref);
        }
    }

    #[test]
    fn swa_attention_matches_ring_and_verifies_sinks_relpos_clipping_and_log_scale() {
        let num_q_heads = 4usize;
        let num_kv_heads = 2usize;
        let head_dim = 4usize;
        let d_rel = 2usize;
        let rel_extent = 3usize;
        let window_size = 3usize;
        let seq_len = 5usize;

        let cfg = SwaWindowConfig::new(window_size, head_dim, num_kv_heads).unwrap();
        let mut ring = SwaRingBuffer::<f32>::new(cfg).unwrap();
        let mut k_flat = Vec::new();
        let mut v_flat = Vec::new();

        for t in 0..seq_len {
            let k: Vec<f32> = (0..num_kv_heads * head_dim)
                .map(|i| ((t * 7 + i) as f32 * 0.41).sin() * 3.0)
                .collect();
            let v: Vec<f32> = (0..num_kv_heads * head_dim)
                .map(|i| ((t * 5 + i + 1) as f32 * 0.29).cos() * 2.0)
                .collect();
            ring.push(&k, &v).unwrap();
            k_flat.extend_from_slice(&k);
            v_flat.extend_from_slice(&v);
        }

        // Query at the last two resident positions [3, 4] (both within ring's 2..5 window?
        // Wait: at pos=3 with window=3, window is 1..4 so pos 1 was evicted at len=5!
        // At pos=4 with window=3, window is 2..5 which is 100% resident in ring!).
        let q: Vec<f32> = (0..num_q_heads * head_dim)
            .map(|i| ((i as f32 + 0.5) * 0.73).cos() * 10.0)
            .collect();
        let q_scale: Vec<f32> = (0..num_q_heads * head_dim)
            .map(|i| 0.8 + 0.05 * (i as f32))
            .collect();
        let r_queries: Vec<f32> = (0..num_q_heads * d_rel)
            .map(|i| (i as f32 - 3.0) * 2.5)
            .collect();
        let r_scale: Vec<f32> = vec![1.2; num_q_heads * d_rel];
        let rel_proj: Vec<f32> = vec![0.3, -0.1, 0.2, -0.25, 0.4, -0.15];
        let sinks: Vec<f32> = vec![-0.5, 0.2, 1.0, -1.2];
        let gate: Vec<f32> = (0..num_q_heads * head_dim)
            .map(|i| (i as f32 - 7.5) * 0.2)
            .collect();

        let input = SwaAttentionInput {
            q: &q,
            query_positions: &[4],
            num_q_heads,
            num_kv_heads,
            head_dim,
            window_size: Some(window_size),
            sinks: Some(&sinks),
            attn_gate: Some(&gate),
            qk_clip: Some(QkClipConfig {
                threshold: 4.0,
                q_scale: Some(&q_scale),
                clip_keys: true,
            }),
            value_rms_norm_eps: Some(1e-6),
            rel_pos: Some(RelPosConfig {
                r_queries: &r_queries,
                rel_proj: &rel_proj,
                d_rel,
                rel_extent,
                clip_threshold: Some(2.0),
                clip_scale: Some(&r_scale),
            }),
            log_scale: Some(LogScaleConfig {
                n_floor: 2,
                alpha: 0.1,
            }),
        };

        let mut out_flat = vec![0.0f32; num_q_heads * head_dim];
        let mut out_ring = vec![0.0f32; num_q_heads * head_dim];
        swa_attention_reference(&input, &k_flat, &v_flat, seq_len, &mut out_flat).unwrap();
        swa_attention_ring_reference(&input, &ring, &mut out_ring).unwrap();

        // Flat-cache SWA and ring-backed SWA must match bit-for-bit (`0.0` tolerance).
        assert_eq!(out_flat, out_ring);

        // Huge sink score (+80.0) absorbs ~100% probability mass -> output approaches 0.
        let huge_sinks = vec![80.0f32; num_q_heads];
        let sink_dominated = SwaAttentionInput {
            sinks: Some(&huge_sinks),
            ..input
        };
        let mut out_zeroed = vec![1.0f32; num_q_heads * head_dim];
        swa_attention_ring_reference(&sink_dominated, &ring, &mut out_zeroed).unwrap();
        for &v in &out_zeroed {
            assert!(v.abs() < 1e-12, "expected ~0 under +80 sink, got {v}");
        }

        // Verify log_position_scale floor vs growth behavior.
        assert!((log_position_scale(8191, 8192, 0.1).unwrap() - 1.0).abs() < 1e-7);
        let grown = log_position_scale(16383, 8192, 0.1).unwrap();
        let expected_grown = (1.0 + 0.1 * 2.0f64.ln()) as f32;
        assert!((grown - expected_grown).abs() < 1e-7);
    }
}
