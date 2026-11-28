//! Sparse Mixture-of-Experts routing, zero-atomic token grouping, `SwiGLU` /
//! `SITU` gated activations, and grouped expert execution.

use std::borrow::Cow;
use std::fmt;

/// Numerical floor added to top-`k` probability sums before normalization.
const ROUTE_NORM_EPS: f64 = 1e-20;

/// Softcap pre-tanh clamp bound (`tanh(15.0) == 1.0` in `f32`).
const SITU_TANH_CLAMP: f64 = 15.0;

/// Errors returned by MoE routing, activations, and reference execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MoeError {
    /// A required count (`num_experts`, `top_k`, `hidden_size`, `intermediate_size`) is zero.
    ZeroDimension(&'static str),
    /// `top_k` exceeds `num_experts`.
    TopKExceedsExperts { top_k: usize, num_experts: usize },
    /// Derived shape overflowed `usize`.
    SizeOverflow,
    /// Slice length did not match declared shape.
    ShapeMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Router logits, biases, or hyperparameters contained non-finite or invalid values.
    InvalidParameter(&'static str),
    /// Dispatch plan referenced an out-of-range expert or token index.
    InvalidPlan(&'static str),
    /// Custom expert weight provider returned an error.
    ExpertLoad(String),
}

impl fmt::Display for MoeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(field) => write!(formatter, "MoE {field} must be non-zero"),
            Self::TopKExceedsExperts { top_k, num_experts } => write!(
                formatter,
                "MoE top_k ({top_k}) cannot exceed num_experts ({num_experts})"
            ),
            Self::SizeOverflow => formatter.write_str("MoE shape calculation overflows usize"),
            Self::ShapeMismatch {
                field,
                expected,
                actual,
            } => write!(
                formatter,
                "MoE {field} length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidParameter(reason) => write!(formatter, "invalid MoE parameter: {reason}"),
            Self::InvalidPlan(reason) => write!(formatter, "invalid ExpertDispatchPlan: {reason}"),
            Self::ExpertLoad(reason) => {
                write!(formatter, "expert weight provider failed: {reason}")
            }
        }
    }
}

impl std::error::Error for MoeError {}

/// Router probability function applied to raw gate logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeScoring {
    /// Independent elementwise sigmoid (`1 / (1 + exp(-z))`), used by `Inkling2Loop`.
    Sigmoid,
    /// Normalized softmax over `0..num_experts`.
    Softmax,
}

/// Sparse MoE router configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeRouterConfig {
    /// Total routed experts per layer.
    pub num_experts: usize,
    /// Number of experts selected per token.
    pub top_k: usize,
    /// Post-normalization routing scale (e.g. `8.0` for `Inkling2Loop`, `1.0` standard).
    pub route_scale: f32,
    /// Normalize selected top-`k` probabilities to sum to `1` before multiplying by `route_scale`.
    pub norm_topk_prob: bool,
}

impl MoeRouterConfig {
    /// Validate router invariants.
    pub fn validate(&self) -> Result<(), MoeError> {
        if self.num_experts == 0 {
            return Err(MoeError::ZeroDimension("num_experts"));
        }
        if self.top_k == 0 {
            return Err(MoeError::ZeroDimension("top_k"));
        }
        if self.top_k > self.num_experts {
            return Err(MoeError::TopKExceedsExperts {
                top_k: self.top_k,
                num_experts: self.num_experts,
            });
        }
        if !self.route_scale.is_finite() || self.route_scale <= 0.0 {
            return Err(MoeError::InvalidParameter(
                "route_scale must be finite and strictly positive",
            ));
        }
        Ok(())
    }
}

/// Compacted, deterministic token-to-expert grouping plan (mirroring the
/// zero-atomic GPU dispatch plan contract).
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertDispatchPlan {
    /// Number of routed tokens `M`.
    pub num_tokens: usize,
    /// Total experts `E` in the layer.
    pub num_experts: usize,
    /// Experts selected per token `K`.
    pub top_k: usize,
    /// Row-major `[num_tokens, top_k]` selected expert IDs.
    pub selected_experts: Vec<usize>,
    /// Row-major `[num_tokens, top_k]` normalized/scaled combining weights.
    pub selected_weights: Vec<f32>,
    /// Sorted unique expert IDs that received at least one token (`len = A`).
    pub active_experts: Vec<usize>,
    /// CSR offsets (`len = A + 1`) into `grouped_tokens` and `grouped_weights`.
    pub expert_offsets: Vec<usize>,
    /// Flat token indices grouped by `active_experts`, in ascending token order per expert.
    pub grouped_tokens: Vec<usize>,
    /// Flat combining weights paired 1:1 with `grouped_tokens`.
    pub grouped_weights: Vec<f32>,
}

impl ExpertDispatchPlan {
    /// Return `(expert_id, token_indices, combining_weights)` for `active_idx` in `0..active_experts.len()`.
    pub fn active_group(&self, active_idx: usize) -> Option<(usize, &[usize], &[f32])> {
        let &expert_id = self.active_experts.get(active_idx)?;
        let start = *self.expert_offsets.get(active_idx)?;
        let end = *self.expert_offsets.get(active_idx + 1)?;
        Some((
            expert_id,
            &self.grouped_tokens[start..end],
            &self.grouped_weights[start..end],
        ))
    }

    /// Look up grouped `(token_indices, combining_weights)` for `expert_id` (`Empty` if inactive).
    pub fn tokens_for_expert(&self, expert_id: usize) -> (&[usize], &[f32]) {
        match self.active_experts.binary_search(&expert_id) {
            Ok(active_idx) => {
                let start = self.expert_offsets[active_idx];
                let end = self.expert_offsets[active_idx + 1];
                (
                    &self.grouped_tokens[start..end],
                    &self.grouped_weights[start..end],
                )
            }
            Err(_) => (&[], &[]),
        }
    }
}

/// Deterministic top-`k` router with optional selection bias and compacted
/// token-to-expert grouping.
///
/// Selection scores use `prob[e] + bias[e]` with strict tie-breaking in favor of
/// smaller `expert_id`, while combining weights normalize the raw `prob[e]`
/// values of the winning experts.
pub fn route_topk(
    logits: &[f32],
    num_tokens: usize,
    config: &MoeRouterConfig,
    scoring: MoeScoring,
    bias: Option<&[f32]>,
) -> Result<ExpertDispatchPlan, MoeError> {
    config.validate()?;
    let expected_logits = num_tokens
        .checked_mul(config.num_experts)
        .ok_or(MoeError::SizeOverflow)?;
    if logits.len() != expected_logits {
        return Err(MoeError::ShapeMismatch {
            field: "logits",
            expected: expected_logits,
            actual: logits.len(),
        });
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(MoeError::InvalidParameter("router logits must be finite"));
    }
    if let Some(b) = bias {
        if b.len() != config.num_experts {
            return Err(MoeError::ShapeMismatch {
                field: "bias",
                expected: config.num_experts,
                actual: b.len(),
            });
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(MoeError::InvalidParameter("router bias must be finite"));
        }
    }

    let total_assignments = num_tokens
        .checked_mul(config.top_k)
        .ok_or(MoeError::SizeOverflow)?;
    let mut selected_experts = Vec::with_capacity(total_assignments);
    let mut selected_weights = Vec::with_capacity(total_assignments);
    let mut per_expert_lists: Vec<Vec<(usize, f32)>> = vec![Vec::new(); config.num_experts];

    let mut probs = vec![0.0f64; config.num_experts];
    let mut candidates: Vec<(f64, usize)> = Vec::with_capacity(config.num_experts);

    for tok in 0..num_tokens {
        let row = &logits[tok * config.num_experts..(tok + 1) * config.num_experts];
        match scoring {
            MoeScoring::Sigmoid => {
                for (dst, &z) in probs.iter_mut().zip(row.iter()) {
                    *dst = 1.0 / (1.0 + (-f64::from(z)).exp());
                }
            }
            MoeScoring::Softmax => {
                let max_z = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f64;
                for (dst, &z) in probs.iter_mut().zip(row.iter()) {
                    let e = (f64::from(z) - f64::from(max_z)).exp();
                    *dst = e;
                    sum += e;
                }
                let inv_sum = 1.0 / sum;
                for dst in &mut probs {
                    *dst *= inv_sum;
                }
            }
        }

        candidates.clear();
        for (eid, &pr) in probs.iter().enumerate() {
            let sel = match bias {
                Some(b) => pr + f64::from(b[eid]),
                None => pr,
            };
            candidates.push((sel, eid));
        }
        // Higher selection score first; smaller expert_id wins ties deterministically.
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let winners = &candidates[..config.top_k];
        let scale = if config.norm_topk_prob {
            let wsum: f64 = winners.iter().map(|&(_, eid)| probs[eid]).sum();
            f64::from(config.route_scale) / (wsum + ROUTE_NORM_EPS)
        } else {
            f64::from(config.route_scale)
        };

        for &(_, eid) in winners {
            let w = (probs[eid] * scale) as f32;
            selected_experts.push(eid);
            selected_weights.push(w);
            per_expert_lists[eid].push((tok, w));
        }
    }

    let mut active_experts = Vec::new();
    let mut expert_offsets = Vec::new();
    let mut grouped_tokens = Vec::with_capacity(total_assignments);
    let mut grouped_weights = Vec::with_capacity(total_assignments);
    expert_offsets.push(0);

    for (eid, list) in per_expert_lists.iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        active_experts.push(eid);
        for &(tok, w) in list {
            grouped_tokens.push(tok);
            grouped_weights.push(w);
        }
        expert_offsets.push(grouped_tokens.len());
    }

    Ok(ExpertDispatchPlan {
        num_tokens,
        num_experts: config.num_experts,
        top_k: config.top_k,
        selected_experts,
        selected_weights,
        active_experts,
        expert_offsets,
        grouped_tokens,
        grouped_weights,
    })
}

/// Gated FFN activation used inside routed experts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MoeActivation {
    /// Standard `SwiGLU`: `silu(gate) * up = (gate * sigmoid(gate)) * up`.
    SwiGlu,
    /// Softcapped `SITU`:
    /// `(beta * tanh(clamp(g / beta, -15, 15)) * sigmoid(g)) * (lb * tanh(clamp(u / lb, -15, 15)))`
    /// (`beta = 4.0`, `lb = 25.0` for `inkling2_loop`).
    Situ { gate_softcap: f32, up_softcap: f32 },
}

impl MoeActivation {
    /// Validate activation parameters.
    pub fn validate(self) -> Result<(), MoeError> {
        if let Self::Situ {
            gate_softcap,
            up_softcap,
        } = self
        {
            if !gate_softcap.is_finite() || gate_softcap <= 0.0 {
                return Err(MoeError::InvalidParameter(
                    "Situ gate_softcap must be finite and positive",
                ));
            }
            if !up_softcap.is_finite() || up_softcap <= 0.0 {
                return Err(MoeError::InvalidParameter(
                    "Situ up_softcap must be finite and positive",
                ));
            }
        }
        Ok(())
    }

    /// Evaluate one `(gate, up)` pair in `f64`.
    pub fn eval_pair_f64(self, gate: f64, up: f64) -> Result<f64, MoeError> {
        self.validate()?;
        Ok(match self {
            Self::SwiGlu => {
                let sig = 1.0 / (1.0 + (-gate).exp());
                (gate * sig) * up
            }
            Self::Situ {
                gate_softcap,
                up_softcap,
            } => {
                let beta = f64::from(gate_softcap);
                let lb = f64::from(up_softcap);
                let sig = 1.0 / (1.0 + (-gate).exp());
                let g_clamped = (gate / beta).clamp(-SITU_TANH_CLAMP, SITU_TANH_CLAMP);
                let u_clamped = (up / lb).clamp(-SITU_TANH_CLAMP, SITU_TANH_CLAMP);
                (beta * g_clamped.tanh() * sig) * (lb * u_clamped.tanh())
            }
        })
    }

    /// Evaluate one `(gate, up)` pair in `f32`.
    pub fn eval_pair(self, gate: f32, up: f32) -> Result<f32, MoeError> {
        Ok(self.eval_pair_f64(f64::from(gate), f64::from(up))? as f32)
    }
}

/// Grouped sparse MoE execution using an on-demand expert weight provider.
///
/// For each active expert `eid` (in ascending `expert_id` order), `load_expert(eid)`
/// returns `(w13_e, w2_e)` where `w13_e` has interleaved `[2 * intermediate_size, hidden_size]`
/// rows (`even = gate`, `odd = up`) and `w2_e` has `[hidden_size, intermediate_size]`.
pub fn moe_forward_grouped_with<'w, F>(
    hidden_states: &[f32],
    plan: &ExpertDispatchPlan,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivation,
    mut load_expert: F,
    out: &mut [f32],
) -> Result<(), MoeError>
where
    F: FnMut(usize) -> Result<(Cow<'w, [f32]>, Cow<'w, [f32]>), MoeError>,
{
    activation.validate()?;
    if hidden_size == 0 {
        return Err(MoeError::ZeroDimension("hidden_size"));
    }
    if intermediate_size == 0 {
        return Err(MoeError::ZeroDimension("intermediate_size"));
    }
    let expected_io = plan
        .num_tokens
        .checked_mul(hidden_size)
        .ok_or(MoeError::SizeOverflow)?;
    if hidden_states.len() != expected_io {
        return Err(MoeError::ShapeMismatch {
            field: "hidden_states",
            expected: expected_io,
            actual: hidden_states.len(),
        });
    }
    if out.len() != expected_io {
        return Err(MoeError::ShapeMismatch {
            field: "out",
            expected: expected_io,
            actual: out.len(),
        });
    }
    if plan.expert_offsets.len() != plan.active_experts.len() + 1 {
        return Err(MoeError::InvalidPlan(
            "expert_offsets length must equal active_experts.len() + 1",
        ));
    }

    let expected_w13_e = intermediate_size
        .checked_mul(2)
        .and_then(|v| v.checked_mul(hidden_size))
        .ok_or(MoeError::SizeOverflow)?;
    let expected_w2_e = hidden_size
        .checked_mul(intermediate_size)
        .ok_or(MoeError::SizeOverflow)?;

    let mut accum = vec![0.0f64; expected_io];
    let mut inter_act = vec![0.0f64; intermediate_size];

    for active_idx in 0..plan.active_experts.len() {
        let (expert_id, tok_indices, tok_weights) = plan
            .active_group(active_idx)
            .ok_or(MoeError::InvalidPlan("invalid active expert group bounds"))?;
        if expert_id >= plan.num_experts {
            return Err(MoeError::InvalidPlan("active expert_id out of range"));
        }

        let (w13_e, w2_e) = load_expert(expert_id)?;
        if w13_e.len() != expected_w13_e {
            return Err(MoeError::ShapeMismatch {
                field: "expert_w13",
                expected: expected_w13_e,
                actual: w13_e.len(),
            });
        }
        if w2_e.len() != expected_w2_e {
            return Err(MoeError::ShapeMismatch {
                field: "expert_w2",
                expected: expected_w2_e,
                actual: w2_e.len(),
            });
        }

        for (&tok_idx, &route_w) in tok_indices.iter().zip(tok_weights.iter()) {
            if tok_idx >= plan.num_tokens {
                return Err(MoeError::InvalidPlan("grouped token index out of range"));
            }
            let x = &hidden_states[tok_idx * hidden_size..(tok_idx + 1) * hidden_size];

            for (j, act_slot) in inter_act.iter_mut().enumerate() {
                let gate_row = &w13_e[(2 * j) * hidden_size..(2 * j + 1) * hidden_size];
                let up_row = &w13_e[(2 * j + 1) * hidden_size..(2 * j + 2) * hidden_size];
                let gate: f64 = gate_row
                    .iter()
                    .zip(x.iter())
                    .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                    .sum();
                let up: f64 = up_row
                    .iter()
                    .zip(x.iter())
                    .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                    .sum();
                *act_slot = activation.eval_pair_f64(gate, up)?;
            }

            let rw = f64::from(route_w);
            let dst_tok = &mut accum[tok_idx * hidden_size..(tok_idx + 1) * hidden_size];
            for (d, dst_elem) in dst_tok.iter_mut().enumerate() {
                let dn_row = &w2_e[d * intermediate_size..(d + 1) * intermediate_size];
                let y: f64 = dn_row
                    .iter()
                    .zip(inter_act.iter())
                    .map(|(&w, &av)| f64::from(w) * av)
                    .sum();
                *dst_elem += rw * y;
            }
        }
    }

    for (dst, &val) in out.iter_mut().zip(accum.iter()) {
        *dst = val as f32;
    }
    Ok(())
}

/// Exact grouped sparse MoE reference over stacked interleaved `w13`
/// (`[num_experts, 2 * intermediate_size, hidden_size]`, `even = gate`, `odd = up`)
/// and `w2` (`[num_experts, hidden_size, intermediate_size]`).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_reference(
    hidden_states: &[f32],
    plan: &ExpertDispatchPlan,
    w13: &[f32],
    w2: &[f32],
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivation,
    out: &mut [f32],
) -> Result<(), MoeError> {
    let w13_stride = intermediate_size
        .checked_mul(2)
        .and_then(|v| v.checked_mul(hidden_size))
        .ok_or(MoeError::SizeOverflow)?;
    let w2_stride = hidden_size
        .checked_mul(intermediate_size)
        .ok_or(MoeError::SizeOverflow)?;
    let expected_w13 = plan
        .num_experts
        .checked_mul(w13_stride)
        .ok_or(MoeError::SizeOverflow)?;
    let expected_w2 = plan
        .num_experts
        .checked_mul(w2_stride)
        .ok_or(MoeError::SizeOverflow)?;

    if w13.len() != expected_w13 {
        return Err(MoeError::ShapeMismatch {
            field: "w13",
            expected: expected_w13,
            actual: w13.len(),
        });
    }
    if w2.len() != expected_w2 {
        return Err(MoeError::ShapeMismatch {
            field: "w2",
            expected: expected_w2,
            actual: w2.len(),
        });
    }

    moe_forward_grouped_with(
        hidden_states,
        plan,
        hidden_size,
        intermediate_size,
        activation,
        |eid| {
            Ok((
                Cow::Borrowed(&w13[eid * w13_stride..(eid + 1) * w13_stride]),
                Cow::Borrowed(&w2[eid * w2_stride..(eid + 1) * w2_stride]),
            ))
        },
        out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_topk_breaks_ties_deterministically_and_builds_compacted_plan() {
        let cfg = MoeRouterConfig {
            num_experts: 6,
            top_k: 2,
            route_scale: 8.0,
            norm_topk_prob: true,
        };
        // Token 0: exact tie across experts 1, 3, 4 -> experts 1 and 3 must win!
        // Token 1: bias shifts expert 5 into top-2 while weights normalize raw sigmoid probs.
        let logits = [
            -2.0f32, 1.0, -1.0, 1.0, 1.0, -3.0, // tok 0
            0.2f32, 0.5, -1.0, 0.4, -0.5, -0.2, // tok 1
        ];
        let bias = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.6];

        let plan = route_topk(&logits, 2, &cfg, MoeScoring::Sigmoid, Some(&bias)).unwrap();
        assert_eq!(&plan.selected_experts[0..2], &[1, 3]);
        // Equal raw logits on 1 and 3 -> each gets half of route_scale = 4.0.
        assert!((plan.selected_weights[0] - 4.0).abs() <= 1e-6);
        assert!((plan.selected_weights[1] - 4.0).abs() <= 1e-6);

        // Token 1: sigmoid(0.5)=0.62246, sigmoid(-0.2)+0.6 = 0.45017+0.6 = 1.05017 -> 5 beats 1!
        assert_eq!(&plan.selected_experts[2..4], &[5, 1]);
        let sum_t1 = plan.selected_weights[2] + plan.selected_weights[3];
        assert!(
            (sum_t1 - 8.0).abs() <= 1e-5,
            "scaled weights sum to route_scale=8.0"
        );

        // Active experts sorted: [1, 3, 5]; expert 1 serves both token 0 and token 1!
        assert_eq!(plan.active_experts, vec![1, 3, 5]);
        assert_eq!(plan.expert_offsets, vec![0, 2, 3, 4]);
        assert_eq!(plan.tokens_for_expert(1).0, &[0, 1]);
        assert_eq!(plan.tokens_for_expert(3).0, &[0]);
        assert_eq!(plan.tokens_for_expert(5).0, &[1]);
        assert!(plan.tokens_for_expert(0).0.is_empty());

        // Non-finite logits must be rejected without panicking.
        let mut bad = logits;
        bad[0] = f32::NAN;
        assert!(matches!(
            route_topk(&bad, 2, &cfg, MoeScoring::Sigmoid, None),
            Err(MoeError::InvalidParameter(_))
        ));
    }

    #[test]
    fn situ_and_grouped_moe_forward_match_naive_token_by_token_oracle() {
        let situ = MoeActivation::Situ {
            gate_softcap: 4.0,
            up_softcap: 25.0,
        };
        // Extreme values saturate cleanly inside [-4 * 25, 4 * 25] = [-100, 100].
        let sat = situ.eval_pair(1_000.0, 1_000.0).unwrap();
        assert!((sat - 100.0).abs() <= 1e-5);
        assert_eq!(situ.eval_pair(0.0, 3.0).unwrap(), 0.0);

        let num_tokens = 3usize;
        let num_experts = 4usize;
        let top_k = 2usize;
        let d = 4usize;
        let inter = 3usize;

        let hidden: Vec<f32> = (0..num_tokens * d)
            .map(|i| ((i as f32 + 1.0) * 0.37).sin() * 2.0)
            .collect();
        let logits: Vec<f32> = (0..num_tokens * num_experts)
            .map(|i| ((i as f32 * 0.61) - 1.2).cos())
            .collect();
        let w13: Vec<f32> = (0..num_experts * 2 * inter * d)
            .map(|i| ((i as f32 * 0.17).sin()) * 0.5)
            .collect();
        let w2: Vec<f32> = (0..num_experts * d * inter)
            .map(|i| ((i as f32 * 0.29).cos()) * 0.4)
            .collect();

        let cfg = MoeRouterConfig {
            num_experts,
            top_k,
            route_scale: 8.0,
            norm_topk_prob: true,
        };
        let plan = route_topk(&logits, num_tokens, &cfg, MoeScoring::Softmax, None).unwrap();
        let mut out = vec![0.0f32; num_tokens * d];
        moe_forward_reference(&hidden, &plan, &w13, &w2, d, inter, situ, &mut out).unwrap();

        // Naive ungrouped token-major f64 oracle, tolerance 1e-6.
        for t in 0..num_tokens {
            let x = &hidden[t * d..(t + 1) * d];
            let mut want = vec![0.0f64; d];
            for k in 0..top_k {
                let eid = plan.selected_experts[t * top_k + k];
                let rw = f64::from(plan.selected_weights[t * top_k + k]);
                let w13_e = &w13[eid * 2 * inter * d..(eid + 1) * 2 * inter * d];
                let w2_e = &w2[eid * d * inter..(eid + 1) * d * inter];
                let mut act = vec![0.0f64; inter];
                for j in 0..inter {
                    let g: f64 = w13_e[2 * j * d..(2 * j + 1) * d]
                        .iter()
                        .zip(x.iter())
                        .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                        .sum();
                    let u: f64 = w13_e[(2 * j + 1) * d..(2 * j + 2) * d]
                        .iter()
                        .zip(x.iter())
                        .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                        .sum();
                    act[j] = situ.eval_pair_f64(g, u).unwrap();
                }
                for col in 0..d {
                    let y: f64 = w2_e[col * inter..(col + 1) * inter]
                        .iter()
                        .zip(act.iter())
                        .map(|(&w, &a)| f64::from(w) * a)
                        .sum();
                    want[col] += rw * y;
                }
            }
            for col in 0..d {
                let diff = (f64::from(out[t * d + col]) - want[col]).abs();
                assert!(diff <= 1e-6, "tok {t} col {col}: diff {diff}");
            }
        }
    }
}
