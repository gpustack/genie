//! Block depth attention residuals (`AttnRes`), mixing checkpointed depth blocks
//! and the active residual stream against learned per-layer query vectors.

use std::fmt;

use crate::{rms_norm_f64, NormError};

/// Errors produced by [`AttnResState`] and [`attn_res_mix`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttnResError {
    /// `layers_per_block`, `hidden_size`, `batch_size`, or `num_queries` is zero.
    ZeroDimension(&'static str),
    /// Derived buffer size overflowed `usize`.
    SizeOverflow,
    /// Slice length did not match declared shape.
    ShapeMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Invalid block range or token index.
    IndexOutOfBounds {
        field: &'static str,
        index: usize,
        len: usize,
    },
    /// Underlying RMSNorm error.
    Norm(NormError),
}

impl fmt::Display for AttnResError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(field) => write!(formatter, "AttnRes {field} must be non-zero"),
            Self::SizeOverflow => formatter.write_str("AttnRes buffer size overflows usize"),
            Self::ShapeMismatch {
                field,
                expected,
                actual,
            } => write!(
                formatter,
                "AttnRes {field} length mismatch: expected {expected}, got {actual}"
            ),
            Self::IndexOutOfBounds { field, index, len } => {
                write!(
                    formatter,
                    "AttnRes {field} index {index} out of bounds 0..{len}"
                )
            }
            Self::Norm(err) => write!(formatter, "{err}"),
        }
    }
}

impl std::error::Error for AttnResError {}

impl From<NormError> for AttnResError {
    fn from(value: NormError) -> Self {
        Self::Norm(value)
    }
}

/// Mix `[blocks..., cur]` (`n_states = blocks.len() + 1` vectors of width
/// `hidden_size`) against `num_queries` learned query vectors (`[num_queries, hidden_size]`).
///
/// Keys are always RMSNormed (`eps`) without gamma; values use the RMSNormed
/// states when `normalize_values` is `true` (as in `inkling2_loop`) or the raw
/// unnormalized states when `normalize_values` is `false`.
#[allow(clippy::too_many_arguments)]
pub fn attn_res_mix(
    blocks: &[&[f32]],
    cur: &[f32],
    queries: &[f32],
    num_queries: usize,
    hidden_size: usize,
    normalize_values: bool,
    eps: f32,
    out: &mut [f32],
) -> Result<(), AttnResError> {
    if hidden_size == 0 {
        return Err(AttnResError::ZeroDimension("hidden_size"));
    }
    if num_queries == 0 {
        return Err(AttnResError::ZeroDimension("num_queries"));
    }
    if cur.len() != hidden_size {
        return Err(AttnResError::ShapeMismatch {
            field: "cur",
            expected: hidden_size,
            actual: cur.len(),
        });
    }
    for &blk in blocks {
        if blk.len() != hidden_size {
            return Err(AttnResError::ShapeMismatch {
                field: "block",
                expected: hidden_size,
                actual: blk.len(),
            });
        }
    }
    let expected_q = num_queries
        .checked_mul(hidden_size)
        .ok_or(AttnResError::SizeOverflow)?;
    if queries.len() != expected_q {
        return Err(AttnResError::ShapeMismatch {
            field: "queries",
            expected: expected_q,
            actual: queries.len(),
        });
    }
    if out.len() != expected_q {
        return Err(AttnResError::ShapeMismatch {
            field: "out",
            expected: expected_q,
            actual: out.len(),
        });
    }

    let n_states = blocks.len() + 1;
    let mut raw_states: Vec<Vec<f64>> = Vec::with_capacity(n_states);
    let mut normed_states: Vec<Vec<f64>> = Vec::with_capacity(n_states);
    let eps64 = f64::from(eps);

    for &blk in blocks.iter().chain(std::iter::once(&cur)) {
        let raw: Vec<f64> = blk.iter().map(|&v| f64::from(v)).collect();
        let mut normed = vec![0.0f64; hidden_size];
        rms_norm_f64(&raw, None, eps64, &mut normed)?;
        raw_states.push(raw);
        normed_states.push(normed);
    }

    let values = if normalize_values {
        &normed_states
    } else {
        &raw_states
    };
    let inv_sqrt_d = 1.0 / (hidden_size as f64).sqrt();
    let mut scores = vec![0.0f64; n_states];

    for q_idx in 0..num_queries {
        let qv = &queries[q_idx * hidden_size..(q_idx + 1) * hidden_size];
        let mut max_score = f64::NEG_INFINITY;
        for (s_idx, key_state) in normed_states.iter().enumerate() {
            let dot: f64 = key_state
                .iter()
                .zip(qv.iter())
                .map(|(&sv, &q)| sv * f64::from(q))
                .sum();
            let sc = dot * inv_sqrt_d;
            scores[s_idx] = sc;
            if sc > max_score {
                max_score = sc;
            }
        }

        let mut sum = 0.0f64;
        for sc in &mut scores {
            *sc = (*sc - max_score).exp();
            sum += *sc;
        }
        let inv_sum = 1.0 / sum;

        let dst = &mut out[q_idx * hidden_size..(q_idx + 1) * hidden_size];
        let mut acc = vec![0.0f64; hidden_size];
        for (w_raw, val_state) in scores.iter().zip(values.iter()) {
            let w = *w_raw * inv_sum;
            for (d_acc, &vv) in acc.iter_mut().zip(val_state.iter()) {
                *d_acc += w * vv;
            }
        }
        for (d_out, &av) in dst.iter_mut().zip(acc.iter()) {
            *d_out = av as f32;
        }
    }
    Ok(())
}

/// Accumulator for block depth attention residuals across `[batch_size, hidden_size]`
/// activation streams.
#[derive(Debug, Clone)]
pub struct AttnResState {
    /// Virtual/physical layer interval at which a new block checkpoint is pushed.
    pub layers_per_block: usize,
    /// Whether softmax attention mixes RMSNormed values (`true`) or raw values (`false`).
    pub normalize_values: bool,
    hidden_size: usize,
    batch_size: usize,
    eps: f32,
    blocks: Vec<Vec<f32>>,
}

impl AttnResState {
    /// Construct a new [`AttnResState`] for `batch_size` tokens of width `hidden_size`.
    pub fn new(
        layers_per_block: usize,
        normalize_values: bool,
        hidden_size: usize,
        batch_size: usize,
        eps: f32,
    ) -> Result<Self, AttnResError> {
        if layers_per_block == 0 {
            return Err(AttnResError::ZeroDimension("layers_per_block"));
        }
        if hidden_size == 0 {
            return Err(AttnResError::ZeroDimension("hidden_size"));
        }
        if batch_size == 0 {
            return Err(AttnResError::ZeroDimension("batch_size"));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(AttnResError::Norm(NormError::InvalidEpsilon));
        }
        batch_size
            .checked_mul(hidden_size)
            .ok_or(AttnResError::SizeOverflow)?;

        Ok(Self {
            layers_per_block,
            normalize_values,
            hidden_size,
            batch_size,
            eps,
            blocks: Vec::new(),
        })
    }

    /// Number of accumulated block checkpoints.
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Borrow all accumulated block checkpoints (`[num_blocks][batch_size * hidden_size]`).
    pub fn blocks(&self) -> &[Vec<f32>] {
        &self.blocks
    }

    /// Whether `layer_index` starts a new residual block (`layer_index % layers_per_block == 0`).
    pub const fn is_block_boundary(&self, layer_index: usize) -> bool {
        layer_index.is_multiple_of(self.layers_per_block)
    }

    /// Push a `[batch_size * hidden_size]` block checkpoint explicitly.
    pub fn push_block(&mut self, block: &[f32]) -> Result<(), AttnResError> {
        let expected = self.batch_size * self.hidden_size;
        if block.len() != expected {
            return Err(AttnResError::ShapeMismatch {
                field: "block",
                expected,
                actual: block.len(),
            });
        }
        self.blocks.push(block.to_vec());
        Ok(())
    }

    /// Truncate accumulated blocks back to `count` (used when re-entering looped passes).
    pub fn truncate_blocks(&mut self, count: usize) -> Result<(), AttnResError> {
        if count > self.blocks.len() {
            return Err(AttnResError::IndexOutOfBounds {
                field: "block_count",
                index: count,
                len: self.blocks.len(),
            });
        }
        self.blocks.truncate(count);
        Ok(())
    }

    /// Apply the post-attention block-boundary rule:
    /// - When `layer_index % layers_per_block == 0`, pushes `residual` as a block
    ///   checkpoint and starts a fresh residual stream from `attn_sublayer_out`.
    /// - Otherwise returns `residual + attn_sublayer_out`.
    pub fn apply_attn_boundary(
        &mut self,
        layer_index: usize,
        residual: &[f32],
        attn_sublayer_out: &[f32],
    ) -> Result<Vec<f32>, AttnResError> {
        let expected = self.batch_size * self.hidden_size;
        if residual.len() != expected {
            return Err(AttnResError::ShapeMismatch {
                field: "residual",
                expected,
                actual: residual.len(),
            });
        }
        if attn_sublayer_out.len() != expected {
            return Err(AttnResError::ShapeMismatch {
                field: "attn_sublayer_out",
                expected,
                actual: attn_sublayer_out.len(),
            });
        }

        if self.is_block_boundary(layer_index) {
            self.blocks.push(residual.to_vec());
            Ok(attn_sublayer_out.to_vec())
        } else {
            Ok(residual
                .iter()
                .zip(attn_sublayer_out.iter())
                .map(|(&r, &a)| r + a)
                .collect())
        }
    }

    /// Mix `[blocks..., cur]` across all `batch_size` tokens against `queries`
    /// (`[num_queries, hidden_size]`), writing `[batch_size, num_queries, hidden_size]`.
    pub fn mix_batch(
        &self,
        cur: &[f32],
        queries: &[f32],
        num_queries: usize,
        out: &mut [f32],
    ) -> Result<(), AttnResError> {
        let d = self.hidden_size;
        let expected_cur = self.batch_size * d;
        if cur.len() != expected_cur {
            return Err(AttnResError::ShapeMismatch {
                field: "cur",
                expected: expected_cur,
                actual: cur.len(),
            });
        }
        let per_tok_out = num_queries
            .checked_mul(d)
            .ok_or(AttnResError::SizeOverflow)?;
        let expected_out = self
            .batch_size
            .checked_mul(per_tok_out)
            .ok_or(AttnResError::SizeOverflow)?;
        if out.len() != expected_out {
            return Err(AttnResError::ShapeMismatch {
                field: "out",
                expected: expected_out,
                actual: out.len(),
            });
        }

        let mut blk_refs: Vec<&[f32]> = Vec::with_capacity(self.blocks.len());
        for b in 0..self.batch_size {
            blk_refs.clear();
            for blk in &self.blocks {
                blk_refs.push(&blk[b * d..(b + 1) * d]);
            }
            attn_res_mix(
                &blk_refs,
                &cur[b * d..(b + 1) * d],
                queries,
                num_queries,
                d,
                self.normalize_values,
                self.eps,
                &mut out[b * per_tok_out..(b + 1) * per_tok_out],
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attn_res_state_accumulates_boundaries_and_mixes_normed_and_raw_values() {
        let d = 4usize;
        let mut state = AttnResState::new(6, true, d, 1, 1e-6).unwrap();
        assert!(state.is_block_boundary(0));
        assert!(!state.is_block_boundary(5));
        assert!(state.is_block_boundary(6));

        let embed = [1.0f32, -2.0, 0.5, 1.5];
        let a0 = [0.2f32, 0.4, -0.6, 0.8];
        let cur0 = state.apply_attn_boundary(0, &embed, &a0).unwrap();
        assert_eq!(state.num_blocks(), 1);
        assert_eq!(cur0, a0, "block boundary starts fresh residual stream");

        let a1 = [0.1f32, -0.1, 0.2, -0.2];
        let cur1 = state.apply_attn_boundary(1, &cur0, &a1).unwrap();
        assert_eq!(
            state.num_blocks(),
            1,
            "non-boundary keeps block count unchanged"
        );
        for i in 0..d {
            assert!((cur1[i] - (a0[i] + a1[i])).abs() <= 1e-7);
        }

        // Zero query vector gives uniform softmax weights `1 / (num_blocks + 1) = 0.5`!
        let zero_queries = vec![0.0f32; 2 * d];
        let mut mixed = vec![0.0f32; 2 * d];
        state
            .mix_batch(&cur1, &zero_queries, 2, &mut mixed)
            .unwrap();

        let mut n0 = [0.0f64; 4];
        let mut n1 = [0.0f64; 4];
        let e64: Vec<f64> = embed.iter().map(|&v| f64::from(v)).collect();
        let c64: Vec<f64> = cur1.iter().map(|&v| f64::from(v)).collect();
        rms_norm_f64(&e64, None, 1e-6, &mut n0).unwrap();
        rms_norm_f64(&c64, None, 1e-6, &mut n1).unwrap();

        for q in 0..2 {
            for i in 0..d {
                let want = (0.5 * (n0[i] + n1[i])) as f32;
                assert!(
                    (mixed[q * d + i] - want).abs() <= 1e-6,
                    "q={q} i={i}: got {}, want {want}",
                    mixed[q * d + i]
                );
            }
        }

        // Unnormalized value mode with zero query averages raw `[embed, cur1]`.
        let mut raw_out = vec![0.0f32; d];
        attn_res_mix(&[&embed], &cur1, &[0.0; 4], 1, d, false, 1e-6, &mut raw_out).unwrap();
        for i in 0..d {
            let want = 0.5 * (embed[i] + cur1[i]);
            assert!((raw_out[i] - want).abs() <= 1e-6);
        }
    }
}
