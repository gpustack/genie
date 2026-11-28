//! End-to-end `Inkling2Loop` CPU reference implementation composed directly
//! from [`blocks`] (`looped`, `swa`, `moe`, `shortconv`, and `attn_res`).
//!
//! Supports batched prompt prefill, single-token incremental decode, and
//! multi-token speculative verification with zero-replay `SWA` and `O(1)`
//! `ShortConv` partial-accept rollback.

use std::fmt;

use blocks::attn_res::{attn_res_mix, AttnResError, AttnResState};
use blocks::looped::{loop_control_step, LoopControllerWeights, LoopError, LoopSchedule};
use blocks::moe::{
    moe_forward_reference, route_topk, MoeActivation, MoeError, MoeRouterConfig, MoeScoring,
};
use blocks::shortconv::{ShortConvError, ShortConvSnapshot, ShortConvState, DEFAULT_SPEC_CAPACITY};
use blocks::swa::{
    l2_clip, swa_attention_reference, swa_attention_ring_reference, LogScaleConfig, QkClipConfig,
    RelPosConfig, SwaAttentionInput, SwaError, SwaRingBuffer, SwaSnapshot, SwaWindowConfig,
};
use blocks::{rms_norm_f32, NormError};

use crate::config::{ConfigError, Inkling2Config};
use crate::weights::{
    ControllerLinearSet, Inkling2Weights, LayerInputNorm, LayerKvShortConv, WeightsError,
};

/// Errors produced during `Inkling2Loop` reference initialization, forward execution, or rollback.
#[derive(Debug)]
pub enum ReferenceError {
    /// Model configuration is invalid.
    Config(ConfigError),
    /// Checkpoint weights failed to map or load.
    Weights(WeightsError),
    /// Loop schedule or controller failure.
    Loop(LoopError),
    /// Sliding-window or global attention failure.
    Swa(SwaError),
    /// Sparse MoE router or grouped execution failure.
    Moe(MoeError),
    /// Short-convolution state or step failure.
    ShortConv(ShortConvError),
    /// Block depth attention residual failure.
    AttnRes(AttnResError),
    /// RMSNorm failure.
    Norm(NormError),
    /// Empty token slice passed to prefill or verify.
    EmptyInput,
    /// Input token ID is outside `0..vocab_size`.
    TokenOutOfVocabulary { token: u32, vocab_size: usize },
    /// Speculative rollback requested an invalid target length or incompatible session.
    InvalidRollback(String),
}

impl fmt::Display for ReferenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(e) => write!(formatter, "{e}"),
            Self::Weights(e) => write!(formatter, "{e}"),
            Self::Loop(e) => write!(formatter, "{e}"),
            Self::Swa(e) => write!(formatter, "{e}"),
            Self::Moe(e) => write!(formatter, "{e}"),
            Self::ShortConv(e) => write!(formatter, "{e}"),
            Self::AttnRes(e) => write!(formatter, "{e}"),
            Self::Norm(e) => write!(formatter, "{e}"),
            Self::EmptyInput => formatter.write_str("token batch must be non-empty"),
            Self::TokenOutOfVocabulary { token, vocab_size } => {
                write!(
                    formatter,
                    "token ID {token} is out of vocabulary bounds 0..{vocab_size}"
                )
            }
            Self::InvalidRollback(reason) => {
                write!(formatter, "invalid session rollback: {reason}")
            }
        }
    }
}

impl std::error::Error for ReferenceError {}

impl From<ConfigError> for ReferenceError {
    fn from(value: ConfigError) -> Self {
        Self::Config(value)
    }
}

impl From<WeightsError> for ReferenceError {
    fn from(value: WeightsError) -> Self {
        Self::Weights(value)
    }
}

impl From<LoopError> for ReferenceError {
    fn from(value: LoopError) -> Self {
        Self::Loop(value)
    }
}

impl From<SwaError> for ReferenceError {
    fn from(value: SwaError) -> Self {
        Self::Swa(value)
    }
}

impl From<MoeError> for ReferenceError {
    fn from(value: MoeError) -> Self {
        Self::Moe(value)
    }
}

impl From<ShortConvError> for ReferenceError {
    fn from(value: ShortConvError) -> Self {
        Self::ShortConv(value)
    }
}

impl From<AttnResError> for ReferenceError {
    fn from(value: AttnResError) -> Self {
        Self::AttnRes(value)
    }
}

impl From<NormError> for ReferenceError {
    fn from(value: NormError) -> Self {
        Self::Norm(value)
    }
}

#[derive(Debug, Clone)]
struct ControllerWeightsOwned {
    w_down: Vec<f32>,
    w_forget: Vec<f32>,
    w_gain: Vec<f32>,
}

impl ControllerWeightsOwned {
    fn as_view(&self, hidden_size: usize, rank: usize) -> LoopControllerWeights<'_> {
        LoopControllerWeights {
            w_down: &self.w_down,
            w_forget: &self.w_forget,
            w_gain: &self.w_gain,
            hidden_size,
            rank,
        }
    }
}

#[derive(Debug, Clone)]
struct LayerControllersOwned {
    attn: ControllerWeightsOwned,
    k: ControllerWeightsOwned,
    v: ControllerWeightsOwned,
    mlp: ControllerWeightsOwned,
}

#[derive(Debug, Clone)]
enum LayerInputNormOwned {
    Local(Vec<f32>),
    Global {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
    },
}

#[derive(Debug, Clone)]
struct LayerKvSconvOwned {
    k_static: Vec<f32>,
    v_static: Vec<f32>,
    global_proj: Option<(Vec<f32>, Vec<f32>)>,
}

#[derive(Debug, Clone)]
struct ReferenceLayer {
    norm: LayerInputNormOwned,
    attn_query: Option<Vec<f32>>,
    mlp_query: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wr: Vec<f32>,
    wsink: Vec<f32>,
    wgate: Vec<f32>,
    wo: Vec<f32>,
    q_l2_clip: Vec<f32>,
    rel_l2_clip: Vec<f32>,
    rel_logits_proj: Vec<f32>,
    kv_sconv: LayerKvSconvOwned,
    attn_sconv: Vec<f32>,
    mlp_sconv: Vec<f32>,
    controllers: Option<LayerControllersOwned>,
    mlp_norm: Vec<f32>,
    router_gate: Vec<f32>,
    router_bias: Option<Vec<f32>>,
    experts_w13: Vec<f32>,
    experts_w2: Vec<f32>,
}

#[derive(Debug, Clone)]
enum VisitKvState {
    Local(SwaRingBuffer<f32>),
    Global {
        k_cache: Vec<f32>,
        v_cache: Vec<f32>,
        kv_dim: usize,
        len: usize,
    },
}

#[derive(Debug, Clone)]
struct VisitState {
    kv: VisitKvState,
    k_sconv: ShortConvState,
    v_sconv: ShortConvState,
    attn_sconv: ShortConvState,
    mlp_sconv: ShortConvState,
}

#[derive(Debug, Clone)]
enum VisitKvSnapshot {
    Local(SwaSnapshot<f32>),
    Global { len: usize },
}

#[derive(Debug, Clone)]
struct VisitSnapshot {
    kv: VisitKvSnapshot,
    k_sconv: ShortConvSnapshot,
    v_sconv: ShortConvSnapshot,
    attn_sconv: ShortConvSnapshot,
    mlp_sconv: ShortConvSnapshot,
}

/// Captured session state before speculative verification, enabling zero-replay
/// rollback (`accept k <= W`).
#[derive(Debug, Clone)]
pub struct Inkling2SessionSnapshot {
    seq_len: usize,
    visits: Vec<VisitSnapshot>,
}

impl Inkling2SessionSnapshot {
    /// Sequence length at the moment the snapshot was recorded.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }
}

/// Mutable per-sequence KV and ShortConv state across all virtual visits of [`Inkling2Reference`].
#[derive(Debug, Clone)]
pub struct Inkling2Session {
    seq_len: usize,
    visits: Vec<VisitState>,
}

impl Inkling2Session {
    /// Committed logical sequence length.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Clear all visit KV caches and ShortConv rings back to position `0`.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        for visit in &mut self.visits {
            match &mut visit.kv {
                VisitKvState::Local(ring) => ring.reset(),
                VisitKvState::Global {
                    k_cache,
                    v_cache,
                    len,
                    ..
                } => {
                    k_cache.clear();
                    v_cache.clear();
                    *len = 0;
                }
            }
            visit.k_sconv.reset();
            visit.v_sconv.reset();
            visit.attn_sconv.reset();
            visit.mlp_sconv.reset();
        }
    }

    /// Capture a snapshot across all virtual visits (`O(1)` per ShortConv ring,
    /// `O(window_size)` per local SWA ring, `O(1)` per global KV cache).
    pub fn snapshot(&self) -> Inkling2SessionSnapshot {
        let visits = self
            .visits
            .iter()
            .map(|v| VisitSnapshot {
                kv: match &v.kv {
                    VisitKvState::Local(ring) => VisitKvSnapshot::Local(ring.snapshot()),
                    VisitKvState::Global { len, .. } => VisitKvSnapshot::Global { len: *len },
                },
                k_sconv: v.k_sconv.snapshot(),
                v_sconv: v.v_sconv.snapshot(),
                attn_sconv: v.attn_sconv.snapshot(),
                mlp_sconv: v.mlp_sconv.snapshot(),
            })
            .collect();
        Inkling2SessionSnapshot {
            seq_len: self.seq_len,
            visits,
        }
    }

    /// Rewind completely back to `snapshot.seq_len()` with zero replay.
    pub fn rewind(&mut self, snapshot: &Inkling2SessionSnapshot) -> Result<(), ReferenceError> {
        self.rewind_keep(snapshot, 0)
    }

    /// Rewind rejected speculative tail while keeping `keep_accepted` verified
    /// draft tokens (`target_len = snapshot.seq_len() + keep_accepted`) with zero replay.
    pub fn rewind_keep(
        &mut self,
        snapshot: &Inkling2SessionSnapshot,
        keep_accepted: usize,
    ) -> Result<(), ReferenceError> {
        if snapshot.visits.len() != self.visits.len() {
            return Err(ReferenceError::InvalidRollback(
                "snapshot visit count does not match session".to_string(),
            ));
        }
        let target_len = snapshot
            .seq_len
            .checked_add(keep_accepted)
            .ok_or_else(|| ReferenceError::InvalidRollback("target length overflow".to_string()))?;
        if target_len > self.seq_len {
            return Err(ReferenceError::InvalidRollback(format!(
                "target length {target_len} exceeds current session length {}",
                self.seq_len
            )));
        }

        for (visit, snap) in self.visits.iter_mut().zip(snapshot.visits.iter()) {
            match (&mut visit.kv, &snap.kv) {
                (VisitKvState::Local(ring), VisitKvSnapshot::Local(ring_snap)) => {
                    ring.rewind_keep(ring_snap, keep_accepted)?;
                }
                (
                    VisitKvState::Global {
                        k_cache,
                        v_cache,
                        kv_dim,
                        len,
                    },
                    VisitKvSnapshot::Global { len: snap_len },
                ) => {
                    let want = snap_len + keep_accepted;
                    if want > *len {
                        return Err(ReferenceError::InvalidRollback(
                            "global KV snapshot exceeds current length".to_string(),
                        ));
                    }
                    k_cache.truncate(want * (*kv_dim));
                    v_cache.truncate(want * (*kv_dim));
                    *len = want;
                }
                _ => {
                    return Err(ReferenceError::InvalidRollback(
                        "mismatched local/global visit KV kind".to_string(),
                    ));
                }
            }
            visit.k_sconv.rewind_keep(snap.k_sconv, keep_accepted)?;
            visit.v_sconv.rewind_keep(snap.v_sconv, keep_accepted)?;
            visit
                .attn_sconv
                .rewind_keep(snap.attn_sconv, keep_accepted)?;
            visit.mlp_sconv.rewind_keep(snap.mlp_sconv, keep_accepted)?;
        }
        self.seq_len = target_len;
        Ok(())
    }
}

/// Deterministic row-major FP64-accumulated dense projection `y[M, N] = x[M, K] @ w[N, K]^T`.
fn matmul_nt_f32(x: &[f32], w: &[f32], m: usize, n: usize, k: usize, out: &mut [f32]) {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w.len(), n * k);
    debug_assert_eq!(out.len(), m * n);
    for row in 0..m {
        let x_row = &x[row * k..(row + 1) * k];
        let out_row = &mut out[row * n..(row + 1) * n];
        for (col, dst) in out_row.iter_mut().enumerate() {
            let w_row = &w[col * k..(col + 1) * k];
            let acc: f64 = x_row
                .iter()
                .zip(w_row.iter())
                .map(|(&xv, &wv)| f64::from(xv) * f64::from(wv))
                .sum();
            *dst = acc as f32;
        }
    }
}

/// SplitMix64 PRNG for deterministic synthetic model fixtures.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform_f32(&mut self, scale: f32) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        (unit * 2.0 - 1.0) * scale
    }

    fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.uniform_f32(scale)).collect()
    }
}

/// Composed CPU reference model for `Inkling2Loop`.
#[derive(Debug, Clone)]
pub struct Inkling2Reference {
    config: Inkling2Config,
    schedule: LoopSchedule,
    swa_config: SwaWindowConfig,
    router_config: MoeRouterConfig,
    moe_activation: MoeActivation,
    embed: Vec<f32>,
    embed_norm: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    output_query: Vec<f32>,
    core_msg_queries: Vec<Vec<f32>>,
    layers: Vec<ReferenceLayer>,
}

impl Inkling2Reference {
    /// Load and dequantize an [`Inkling2Reference`] from a validated checkpoint directory.
    pub fn from_weights(
        config: Inkling2Config,
        weights: &Inkling2Weights,
    ) -> Result<Self, ReferenceError> {
        let schedule = config.loop_schedule()?;
        let swa_config = config.swa_window_config()?;
        let router_config = config.moe_router_config()?;
        let moe_activation = config.moe_activation();

        let mapped = weights.map_architecture(&config)?;
        let t = &config.text;
        let core_len = t.loop_config.core_end - t.loop_config.core_start;

        let embed = weights.read_linear_2d_f32(&mapped.embed)?;
        let embed_norm = weights.read_f32(&mapped.embed_norm)?;
        let final_norm = weights.read_f32(&mapped.final_norm)?;
        let lm_head = weights.read_linear_2d_f32(&mapped.lm_head)?;
        let output_query = weights.read_f32(&mapped.output_query)?;
        let core_msg_queries =
            mapped
                .cross_pass_queries
                .load_per_core_layer(weights, core_len, t.hidden_size)?;

        let load_ctrl = |c: &ControllerLinearSet| -> Result<ControllerWeightsOwned, WeightsError> {
            Ok(ControllerWeightsOwned {
                w_down: weights.read_linear_2d_f32(&c.down)?,
                w_forget: weights.read_linear_2d_f32(&c.forget)?,
                w_gain: weights.read_linear_2d_f32(&c.gain)?,
            })
        };

        let mut layers = Vec::with_capacity(mapped.layers.len());
        for ml in &mapped.layers {
            let norm = match &ml.norm {
                LayerInputNorm::Local(m) => LayerInputNormOwned::Local(weights.read_f32(m)?),
                LayerInputNorm::Global { q, k, v } => LayerInputNormOwned::Global {
                    q: weights.read_f32(q)?,
                    k: weights.read_f32(k)?,
                    v: weights.read_f32(v)?,
                },
            };
            let attn_query = match &ml.attn_query {
                Some(m) => Some(weights.read_f32(m)?),
                None => None,
            };
            let mlp_query = weights.read_f32(&ml.mlp_query)?;

            let (k_static, v_static) =
                ml.kv_sconv
                    .load_static_kv(weights, t.kv_dim(), t.sconv_kernel_size)?;
            let global_proj = match &ml.kv_sconv {
                LayerKvShortConv::Local { .. } => None,
                LayerKvShortConv::Global { k_proj, v_proj, .. } => Some((
                    weights.read_linear_2d_f32(k_proj)?,
                    weights.read_linear_2d_f32(v_proj)?,
                )),
            };

            let controllers = match &ml.controllers {
                Some(mc) => Some(LayerControllersOwned {
                    attn: load_ctrl(&mc.attn)?,
                    k: load_ctrl(&mc.k)?,
                    v: load_ctrl(&mc.v)?,
                    mlp: load_ctrl(&mc.mlp)?,
                }),
                None => None,
            };

            let mut experts_w13 =
                Vec::with_capacity(t.n_routed_experts * 2 * t.intermediate_size * t.hidden_size);
            let mut experts_w2 =
                Vec::with_capacity(t.n_routed_experts * t.hidden_size * t.intermediate_size);
            for eid in 0..t.n_routed_experts {
                experts_w13.extend(weights.read_expert_f32(&ml.experts_w13, eid)?);
                experts_w2.extend(weights.read_expert_f32(&ml.experts_w2, eid)?);
            }

            layers.push(ReferenceLayer {
                norm,
                attn_query,
                mlp_query,
                wq: weights.read_linear_2d_f32(&ml.wq)?,
                wk: weights.read_linear_2d_f32(&ml.wk)?,
                wv: weights.read_linear_2d_f32(&ml.wv)?,
                wr: weights.read_linear_2d_f32(&ml.wr)?,
                wsink: weights.read_linear_2d_f32(&ml.wsink)?,
                wgate: weights.read_linear_2d_f32(&ml.wgate)?,
                wo: weights.read_linear_2d_f32(&ml.wo)?,
                q_l2_clip: weights.read_f32(&ml.q_l2_clip)?,
                rel_l2_clip: weights.read_f32(&ml.rel_l2_clip)?,
                rel_logits_proj: weights.read_f32(&ml.rel_logits_proj)?,
                kv_sconv: LayerKvSconvOwned {
                    k_static,
                    v_static,
                    global_proj,
                },
                attn_sconv: weights.read_f32(&ml.attn_sconv)?,
                mlp_sconv: weights.read_f32(&ml.mlp_sconv)?,
                controllers,
                mlp_norm: weights.read_f32(&ml.mlp_norm)?,
                router_gate: weights.read_linear_2d_f32(&ml.router_gate)?,
                router_bias: match &ml.router_bias {
                    Some(b) => Some(weights.read_f32(b)?),
                    None => None,
                },
                experts_w13,
                experts_w2,
            });
        }

        Ok(Self {
            config,
            schedule,
            swa_config,
            router_config,
            moe_activation,
            embed,
            embed_norm,
            final_norm,
            lm_head,
            output_query,
            core_msg_queries,
            layers,
        })
    }

    /// Generate a deterministic, non-trivial in-memory `Inkling2Reference` for
    /// tiny-scale numerical parity and speculative rollback tests.
    pub fn deterministic_synthetic(
        config: Inkling2Config,
        seed: u64,
    ) -> Result<Self, ReferenceError> {
        let schedule = config.loop_schedule()?;
        let swa_config = config.swa_window_config()?;
        let router_config = config.moe_router_config()?;
        let moe_activation = config.moe_activation();

        let t = &config.text;
        let d = t.hidden_size;
        let q_dim = t.q_dim();
        let kv_dim = t.kv_dim();
        let r_dim = t.r_dim();
        let k_sc = t.sconv_kernel_size;
        let rank = t.loop_config.gate_rank;
        let core_len = t.loop_config.core_end - t.loop_config.core_start;
        let scale = 1.0 / (d as f32).sqrt();

        let mut rng = SplitMix64::new(seed);
        let embed = rng.vec_f32(t.vocab_size * d, 0.5);
        let norm_weights = |rng: &mut SplitMix64, n: usize| -> Vec<f32> {
            (0..n).map(|_| 1.0 + rng.uniform_f32(0.25)).collect()
        };

        let embed_norm = norm_weights(&mut rng, d);
        let final_norm = norm_weights(&mut rng, d);
        let lm_head = rng.vec_f32(t.vocab_size * d, scale);
        let output_query = rng.vec_f32(d, 0.4);
        let core_msg_queries = (0..core_len).map(|_| rng.vec_f32(4 * d, 0.4)).collect();

        let make_ctrl = |rng: &mut SplitMix64| ControllerWeightsOwned {
            w_down: rng.vec_f32(rank * 2 * d, scale),
            w_forget: rng.vec_f32(d * rank, 0.35),
            w_gain: rng.vec_f32(d * rank, 0.35),
        };

        let mut layers = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            let local = t.is_local_layer(l);
            let is_core = l >= t.loop_config.core_start && l < t.loop_config.core_end;

            let norm = if local {
                LayerInputNormOwned::Local(norm_weights(&mut rng, d))
            } else {
                LayerInputNormOwned::Global {
                    q: norm_weights(&mut rng, d),
                    k: norm_weights(&mut rng, d),
                    v: norm_weights(&mut rng, d),
                }
            };
            let attn_query = if l > 0 {
                let nq = if local { 1 } else { 3 };
                Some(rng.vec_f32(nq * d, 0.4))
            } else {
                None
            };
            let mlp_query = rng.vec_f32(d, 0.4);

            let global_proj = (!local).then(|| {
                (
                    rng.vec_f32(t.num_key_value_heads * k_sc * d, scale),
                    rng.vec_f32(t.num_key_value_heads * k_sc * d, scale),
                )
            });

            let controllers = is_core.then(|| LayerControllersOwned {
                attn: make_ctrl(&mut rng),
                k: make_ctrl(&mut rng),
                v: make_ctrl(&mut rng),
                mlp: make_ctrl(&mut rng),
            });

            layers.push(ReferenceLayer {
                norm,
                attn_query,
                mlp_query,
                wq: rng.vec_f32(q_dim * d, scale),
                wk: rng.vec_f32(kv_dim * d, scale),
                wv: rng.vec_f32(kv_dim * d, scale),
                wr: rng.vec_f32(r_dim * d, scale),
                wsink: rng.vec_f32(t.num_attention_heads * d, scale),
                wgate: rng.vec_f32(q_dim * d, scale),
                wo: rng.vec_f32(d * q_dim, scale),
                q_l2_clip: norm_weights(&mut rng, q_dim),
                rel_l2_clip: norm_weights(&mut rng, r_dim),
                rel_logits_proj: rng.vec_f32(t.d_rel * t.rel_extent, 0.3),
                kv_sconv: LayerKvSconvOwned {
                    k_static: rng.vec_f32(kv_dim * k_sc, 0.5),
                    v_static: rng.vec_f32(kv_dim * k_sc, 0.5),
                    global_proj,
                },
                attn_sconv: rng.vec_f32(d * k_sc, 0.5),
                mlp_sconv: rng.vec_f32(d * k_sc, 0.5),
                controllers,
                mlp_norm: norm_weights(&mut rng, d),
                router_gate: rng.vec_f32(t.n_routed_experts * d, scale),
                router_bias: t
                    .use_gate_bias
                    .then(|| rng.vec_f32(t.n_routed_experts, 0.15)),
                experts_w13: rng.vec_f32(t.n_routed_experts * 2 * t.intermediate_size * d, scale),
                experts_w2: rng.vec_f32(
                    t.n_routed_experts * d * t.intermediate_size,
                    1.0 / (t.intermediate_size as f32).sqrt(),
                ),
            });
        }

        Ok(Self {
            config,
            schedule,
            swa_config,
            router_config,
            moe_activation,
            embed,
            embed_norm,
            final_norm,
            lm_head,
            output_query,
            core_msg_queries,
            layers,
        })
    }

    /// Borrow the model configuration.
    pub fn config(&self) -> &Inkling2Config {
        &self.config
    }

    /// Borrow the virtual-to-physical [`LoopSchedule`].
    pub const fn schedule(&self) -> LoopSchedule {
        self.schedule
    }

    /// Allocate a fresh [`Inkling2Session`] with [`DEFAULT_SPEC_CAPACITY`].
    pub fn new_session(&self) -> Result<Inkling2Session, ReferenceError> {
        self.new_session_with_spec_capacity(DEFAULT_SPEC_CAPACITY)
    }

    /// Allocate a fresh [`Inkling2Session`] with explicit `ShortConv` speculative capacity.
    pub fn new_session_with_spec_capacity(
        &self,
        spec_capacity: usize,
    ) -> Result<Inkling2Session, ReferenceError> {
        let total_visits = self.schedule.total_virtual_layers()?;
        let t = &self.config.text;
        let kv_dim = t.kv_dim();
        let d = t.hidden_size;
        let k_sc = t.sconv_kernel_size;

        let mut visits = Vec::with_capacity(total_visits);
        for v in 0..total_visits {
            let phys = self.schedule.physical_layer(v)?;
            let kv = if t.is_local_layer(phys) {
                VisitKvState::Local(SwaRingBuffer::new(self.swa_config)?)
            } else {
                VisitKvState::Global {
                    k_cache: Vec::new(),
                    v_cache: Vec::new(),
                    kv_dim,
                    len: 0,
                }
            };
            visits.push(VisitState {
                kv,
                k_sconv: ShortConvState::with_spec_capacity(kv_dim, k_sc, spec_capacity)?,
                v_sconv: ShortConvState::with_spec_capacity(kv_dim, k_sc, spec_capacity)?,
                attn_sconv: ShortConvState::with_spec_capacity(d, k_sc, spec_capacity)?,
                mlp_sconv: ShortConvState::with_spec_capacity(d, k_sc, spec_capacity)?,
            });
        }

        Ok(Inkling2Session { seq_len: 0, visits })
    }

    /// Batched multi-token forward pass across `tokens`, returning
    /// `[tokens.len() * effective_vocab_size()]` softcapped logits.
    pub fn prefill(
        &self,
        session: &mut Inkling2Session,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ReferenceError> {
        self.forward_batch(session, tokens)
    }

    /// Incremental single-token decode step, returning `[effective_vocab_size()]`
    /// softcapped logits.
    pub fn decode_step(
        &self,
        session: &mut Inkling2Session,
        token: u32,
    ) -> Result<Vec<f32>, ReferenceError> {
        self.forward_batch(session, &[token])
    }

    /// Snapshot `session`, verify all `draft_tokens` (`W = draft_tokens.len()`) in
    /// one batched pass, and return `(pre_verify_snapshot, verify_logits)`.
    ///
    /// After inspecting `verify_logits` to determine `k <= W` accepted draft tokens,
    /// call `session.rewind_keep(&snapshot, k)` to roll back any rejected tail in
    /// `O(1)` (`ShortConv` & global KV) + `O(window_size)` (`SWA`) with zero replay.
    pub fn verify_draft_tokens(
        &self,
        session: &mut Inkling2Session,
        draft_tokens: &[u32],
    ) -> Result<(Inkling2SessionSnapshot, Vec<f32>), ReferenceError> {
        if draft_tokens.is_empty() {
            return Err(ReferenceError::EmptyInput);
        }
        let snapshot = session.snapshot();
        let logits = self.forward_batch(session, draft_tokens)?;
        Ok((snapshot, logits))
    }

    fn forward_batch(
        &self,
        session: &mut Inkling2Session,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ReferenceError> {
        let batch = tokens.len();
        if batch == 0 {
            return Err(ReferenceError::EmptyInput);
        }
        let t = &self.config.text;
        let d = t.hidden_size;
        let eps = t.rms_norm_eps;
        let start_pos = session.seq_len;

        for &tok in tokens {
            if (tok as usize) >= t.vocab_size {
                return Err(ReferenceError::TokenOutOfVocabulary {
                    token: tok,
                    vocab_size: t.vocab_size,
                });
            }
        }

        // 1. Token embeddings + embedding RMSNorm.
        let mut cur = vec![0.0f32; batch * d];
        for (b, &tok) in tokens.iter().enumerate() {
            let row = &self.embed[(tok as usize) * d..(tok as usize + 1) * d];
            rms_norm_f32(
                row,
                Some(&self.embed_norm),
                eps,
                &mut cur[b * d..(b + 1) * d],
            )?;
        }

        // 2. Block depth Attention-Residuals accumulator.
        let mut attn_res = AttnResState::new(
            t.n_layers_per_attn_res_block,
            t.attn_res_normalize_values,
            d,
            batch,
            eps,
        )?;

        let core_start = t.loop_config.core_start;
        let core_end = t.loop_config.core_end;
        let num_passes = t.loop_config.num_passes;
        let mut visit_idx = 0usize;

        // Prelude: physical layers `0..core_start`.
        for ip in 0..core_start {
            debug_assert_eq!(self.schedule.physical_layer(visit_idx)?, ip);
            self.run_visit(
                ip,
                None,
                &mut cur,
                &mut attn_res,
                &mut session.visits[visit_idx],
                start_pos,
                batch,
            )?;
            visit_idx += 1;
        }

        // Looped Core: physical layers `core_start..core_end` x `num_passes`.
        let prelude_cur = cur.clone();
        let prelude_block_count = attn_res.num_blocks();
        let mut bank: Vec<Vec<f32>> = Vec::new();
        let mut bank_out: Vec<f32> = Vec::new();

        for pass_idx in 0..num_passes {
            if pass_idx > 0 {
                let skip = prelude_block_count
                    + usize::from(core_start.is_multiple_of(t.n_layers_per_attn_res_block));
                bank = attn_res.blocks().get(skip..).unwrap_or(&[]).to_vec();
                bank_out = cur;
                cur = prelude_cur.clone();
                attn_res.truncate_blocks(prelude_block_count)?;
            }

            for ip in core_start..core_end {
                debug_assert_eq!(self.schedule.physical_layer(visit_idx)?, ip);
                debug_assert_eq!(self.schedule.pass_index(visit_idx)?, pass_idx);

                let msgs_storage = if pass_idx > 0 {
                    let mq = &self.core_msg_queries[ip - core_start];
                    let mut msgs = vec![0.0f32; batch * 4 * d];
                    let mut bank_refs: Vec<&[f32]> = Vec::with_capacity(bank.len());
                    for b in 0..batch {
                        bank_refs.clear();
                        for blk in &bank {
                            bank_refs.push(&blk[b * d..(b + 1) * d]);
                        }
                        attn_res_mix(
                            &bank_refs,
                            &bank_out[b * d..(b + 1) * d],
                            mq,
                            4,
                            d,
                            t.attn_res_normalize_values,
                            eps,
                            &mut msgs[b * 4 * d..(b + 1) * 4 * d],
                        )?;
                    }
                    Some(msgs)
                } else {
                    None
                };

                self.run_visit(
                    ip,
                    msgs_storage.as_deref(),
                    &mut cur,
                    &mut attn_res,
                    &mut session.visits[visit_idx],
                    start_pos,
                    batch,
                )?;
                visit_idx += 1;
            }
        }

        // Coda: physical layers `core_end..num_hidden_layers`.
        for ip in core_end..t.num_hidden_layers {
            debug_assert_eq!(self.schedule.physical_layer(visit_idx)?, ip);
            self.run_visit(
                ip,
                None,
                &mut cur,
                &mut attn_res,
                &mut session.visits[visit_idx],
                start_pos,
                batch,
            )?;
            visit_idx += 1;
        }
        debug_assert_eq!(visit_idx, self.schedule.total_virtual_layers()?);

        // 3. Final output depth mix + final RMSNorm.
        let mut h_mixed = vec![0.0f32; batch * d];
        attn_res.mix_batch(&cur, &self.output_query, 1, &mut h_mixed)?;

        let mut h_norm = vec![0.0f32; batch * d];
        for b in 0..batch {
            rms_norm_f32(
                &h_mixed[b * d..(b + 1) * d],
                Some(&self.final_norm),
                eps,
                &mut h_norm[b * d..(b + 1) * d],
            )?;
        }

        // 4. Unembed (`[:effective_vocab_size()]`) + final logit softcapping (`30 * tanh(z / 30)`).
        let v_eff = t.effective_vocab_size();
        let mut logits = vec![0.0f32; batch * v_eff];
        matmul_nt_f32(
            &h_norm,
            &self.lm_head[..v_eff * d],
            batch,
            v_eff,
            d,
            &mut logits,
        );
        if let Some(cap) = t.final_logit_softcapping {
            let cap64 = f64::from(cap);
            let inv_cap = 1.0 / cap64;
            for z in &mut logits {
                *z = (cap64 * (f64::from(*z) * inv_cap).tanh()) as f32;
            }
        }

        session.seq_len = start_pos + batch;
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_visit(
        &self,
        phys_layer: usize,
        msgs: Option<&[f32]>,
        cur: &mut Vec<f32>,
        attn_res: &mut AttnResState,
        visit_state: &mut VisitState,
        start_pos: usize,
        batch: usize,
    ) -> Result<(), ReferenceError> {
        let t = &self.config.text;
        let layer = &self.layers[phys_layer];
        let d = t.hidden_size;
        let q_dim = t.q_dim();
        let kv_dim = t.kv_dim();
        let r_dim = t.r_dim();
        let hd = t.head_dim;
        let k_sc = t.sconv_kernel_size;
        let rank = t.loop_config.gate_rank;
        let eps = t.rms_norm_eps;
        let is_local = t.is_local_layer(phys_layer);

        let residual = cur.clone();
        let mut in0 = vec![0.0f32; batch * d];
        let mut in1 = vec![0.0f32; batch * d];
        let mut in2 = vec![0.0f32; batch * d];

        // Pre-attention AttnRes depth mix.
        if let Some(aq) = &layer.attn_query {
            if is_local {
                attn_res.mix_batch(cur, aq, 1, &mut in0)?;
                in1.copy_from_slice(&in0);
                in2.copy_from_slice(&in0);
            } else {
                let mut mixed3 = vec![0.0f32; batch * 3 * d];
                attn_res.mix_batch(cur, aq, 3, &mut mixed3)?;
                for b in 0..batch {
                    let base = b * 3 * d;
                    in0[b * d..(b + 1) * d].copy_from_slice(&mixed3[base..base + d]);
                    in1[b * d..(b + 1) * d].copy_from_slice(&mixed3[base + d..base + 2 * d]);
                    in2[b * d..(b + 1) * d].copy_from_slice(&mixed3[base + 2 * d..base + 3 * d]);
                }
            }
        } else {
            in0.copy_from_slice(cur);
            in1.copy_from_slice(cur);
            in2.copy_from_slice(cur);
        }

        // Optional cross-pass loop controllers (attn/q, k, v).
        if let Some(msg_buf) = msgs {
            let ctrls = layer.controllers.as_ref().ok_or_else(|| {
                ReferenceError::InvalidRollback(format!(
                    "missing loop controllers on core layer {phys_layer}"
                ))
            })?;
            let mut ctrl_out = vec![0.0f32; d];
            for b in 0..batch {
                let m_base = b * 4 * d;
                loop_control_step(
                    &in0[b * d..(b + 1) * d],
                    &msg_buf[m_base..m_base + d],
                    &ctrls.attn.as_view(d, rank),
                    eps,
                    &mut ctrl_out,
                )?;
                in0[b * d..(b + 1) * d].copy_from_slice(&ctrl_out);

                loop_control_step(
                    &in1[b * d..(b + 1) * d],
                    &msg_buf[m_base + d..m_base + 2 * d],
                    &ctrls.k.as_view(d, rank),
                    eps,
                    &mut ctrl_out,
                )?;
                in1[b * d..(b + 1) * d].copy_from_slice(&ctrl_out);

                loop_control_step(
                    &in2[b * d..(b + 1) * d],
                    &msg_buf[m_base + 2 * d..m_base + 3 * d],
                    &ctrls.v.as_view(d, rank),
                    eps,
                    &mut ctrl_out,
                )?;
                in2[b * d..(b + 1) * d].copy_from_slice(&ctrl_out);
            }
        }

        // Pre-attention RMSNorm(s).
        match &layer.norm {
            LayerInputNormOwned::Local(an) => {
                let mut tmp = vec![0.0f32; d];
                for b in 0..batch {
                    rms_norm_f32(&in0[b * d..(b + 1) * d], Some(an), eps, &mut tmp)?;
                    in0[b * d..(b + 1) * d].copy_from_slice(&tmp);
                    if msgs.is_some() {
                        rms_norm_f32(&in1[b * d..(b + 1) * d], Some(an), eps, &mut tmp)?;
                        in1[b * d..(b + 1) * d].copy_from_slice(&tmp);
                        rms_norm_f32(&in2[b * d..(b + 1) * d], Some(an), eps, &mut tmp)?;
                        in2[b * d..(b + 1) * d].copy_from_slice(&tmp);
                    } else {
                        in1[b * d..(b + 1) * d].copy_from_slice(&tmp);
                        in2[b * d..(b + 1) * d].copy_from_slice(&tmp);
                    }
                }
            }
            LayerInputNormOwned::Global { q, k, v } => {
                let mut tmp = vec![0.0f32; d];
                for b in 0..batch {
                    rms_norm_f32(&in0[b * d..(b + 1) * d], Some(q), eps, &mut tmp)?;
                    in0[b * d..(b + 1) * d].copy_from_slice(&tmp);
                    rms_norm_f32(&in1[b * d..(b + 1) * d], Some(k), eps, &mut tmp)?;
                    in1[b * d..(b + 1) * d].copy_from_slice(&tmp);
                    rms_norm_f32(&in2[b * d..(b + 1) * d], Some(v), eps, &mut tmp)?;
                    in2[b * d..(b + 1) * d].copy_from_slice(&tmp);
                }
            }
        }

        // Batched Q, K, V, R, Sink, Gate (+ optional dynamic K/V ShortConv) projections.
        let mut q_proj = vec![0.0f32; batch * q_dim];
        let mut k_raw = vec![0.0f32; batch * kv_dim];
        let mut v_raw = vec![0.0f32; batch * kv_dim];
        let mut r_raw = vec![0.0f32; batch * r_dim];
        let mut sinks = vec![0.0f32; batch * t.num_attention_heads];
        let mut gate_a = vec![0.0f32; batch * q_dim];

        matmul_nt_f32(&in0, &layer.wq, batch, q_dim, d, &mut q_proj);
        matmul_nt_f32(&in1, &layer.wk, batch, kv_dim, d, &mut k_raw);
        matmul_nt_f32(&in2, &layer.wv, batch, kv_dim, d, &mut v_raw);
        matmul_nt_f32(&in0, &layer.wr, batch, r_dim, d, &mut r_raw);
        matmul_nt_f32(
            &in0,
            &layer.wsink,
            batch,
            t.num_attention_heads,
            d,
            &mut sinks,
        );
        matmul_nt_f32(&in0, &layer.wgate, batch, q_dim, d, &mut gate_a);

        let dyn_kv = if let Some((kp, vp)) = &layer.kv_sconv.global_proj {
            let dyn_dim = t.num_key_value_heads * k_sc;
            let mut kd = vec![0.0f32; batch * dyn_dim];
            let mut vd = vec![0.0f32; batch * dyn_dim];
            matmul_nt_f32(&in1, kp, batch, dyn_dim, d, &mut kd);
            matmul_nt_f32(&in2, vp, batch, dyn_dim, d, &mut vd);
            Some((kd, vd, dyn_dim))
        } else {
            None
        };

        // Sequential causal K/V ShortConv + K L2 clip + V RMSNorm + KV store + GQA per token.
        let mut attn_out = vec![0.0f32; batch * q_dim];
        let mut k_conv = vec![0.0f32; kv_dim];
        let mut v_conv = vec![0.0f32; kv_dim];
        let mut k_clipped = vec![0.0f32; kv_dim];
        let mut v_normed = vec![0.0f32; kv_dim];

        for b in 0..batch {
            let pos_b = start_pos + b;
            let (k_dt, v_dt) = match &dyn_kv {
                Some((kd, vd, dyn_dim)) => (
                    Some((&kd[b * dyn_dim..(b + 1) * dyn_dim], t.num_key_value_heads)),
                    Some((&vd[b * dyn_dim..(b + 1) * dyn_dim], t.num_key_value_heads)),
                ),
                None => (None, None),
            };

            visit_state.k_sconv.step(
                &k_raw[b * kv_dim..(b + 1) * kv_dim],
                &layer.kv_sconv.k_static,
                k_dt,
                &mut k_conv,
            )?;
            visit_state.v_sconv.step(
                &v_raw[b * kv_dim..(b + 1) * kv_dim],
                &layer.kv_sconv.v_static,
                v_dt,
                &mut v_conv,
            )?;

            for kh in 0..t.num_key_value_heads {
                l2_clip(
                    &k_conv[kh * hd..(kh + 1) * hd],
                    None,
                    t.qk_l2_clip_threshold,
                    &mut k_clipped[kh * hd..(kh + 1) * hd],
                )?;
                rms_norm_f32(
                    &v_conv[kh * hd..(kh + 1) * hd],
                    None,
                    eps,
                    &mut v_normed[kh * hd..(kh + 1) * hd],
                )?;
            }

            let pos_slice = [pos_b];
            let attn_in = SwaAttentionInput {
                q: &q_proj[b * q_dim..(b + 1) * q_dim],
                query_positions: &pos_slice,
                num_q_heads: t.num_attention_heads,
                num_kv_heads: t.num_key_value_heads,
                head_dim: hd,
                window_size: is_local.then_some(t.sliding_window_size),
                sinks: Some(&sinks[b * t.num_attention_heads..(b + 1) * t.num_attention_heads]),
                attn_gate: Some(&gate_a[b * q_dim..(b + 1) * q_dim]),
                qk_clip: Some(QkClipConfig {
                    threshold: t.qk_l2_clip_threshold,
                    q_scale: Some(&layer.q_l2_clip),
                    clip_keys: false,
                }),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosConfig {
                    r_queries: &r_raw[b * r_dim..(b + 1) * r_dim],
                    rel_proj: &layer.rel_logits_proj,
                    d_rel: t.d_rel,
                    rel_extent: t.rel_extent,
                    clip_threshold: Some(t.rel_l2_clip_threshold),
                    clip_scale: Some(&layer.rel_l2_clip),
                }),
                log_scale: (!is_local).then_some(LogScaleConfig {
                    n_floor: t.log_scaling_n_floor,
                    alpha: t.log_scaling_alpha,
                }),
            };

            let dst_attn = &mut attn_out[b * q_dim..(b + 1) * q_dim];
            match &mut visit_state.kv {
                VisitKvState::Local(ring) => {
                    let pushed = ring.push(&k_clipped, &v_normed)?;
                    debug_assert_eq!(pushed, pos_b);
                    swa_attention_ring_reference(&attn_in, ring, dst_attn)?;
                }
                VisitKvState::Global {
                    k_cache,
                    v_cache,
                    len,
                    ..
                } => {
                    debug_assert_eq!(*len, pos_b);
                    k_cache.extend_from_slice(&k_clipped);
                    v_cache.extend_from_slice(&v_normed);
                    *len += 1;
                    swa_attention_reference(&attn_in, k_cache, v_cache, *len, dst_attn)?;
                }
            }
        }

        // O-projection + post-attention ShortConv + AttnRes block boundary.
        let mut o_proj = vec![0.0f32; batch * d];
        matmul_nt_f32(&attn_out, &layer.wo, batch, d, q_dim, &mut o_proj);
        let mut a_sconv = vec![0.0f32; batch * d];
        for b in 0..batch {
            visit_state.attn_sconv.step(
                &o_proj[b * d..(b + 1) * d],
                &layer.attn_sconv,
                None,
                &mut a_sconv[b * d..(b + 1) * d],
            )?;
        }

        *cur = attn_res.apply_attn_boundary(phys_layer, &residual, &a_sconv)?;

        // MoE sublayer: AttnRes mix + optional MLP controller + mlp_norm.
        let mlp_residual = cur.clone();
        let mut mlp_in = vec![0.0f32; batch * d];
        attn_res.mix_batch(cur, &layer.mlp_query, 1, &mut mlp_in)?;

        if let Some(msg_buf) = msgs {
            let ctrls = layer.controllers.as_ref().ok_or_else(|| {
                ReferenceError::InvalidRollback(format!(
                    "missing MLP loop controller on core layer {phys_layer}"
                ))
            })?;
            let mut ctrl_out = vec![0.0f32; d];
            for b in 0..batch {
                let m_mlp = &msg_buf[b * 4 * d + 3 * d..b * 4 * d + 4 * d];
                loop_control_step(
                    &mlp_in[b * d..(b + 1) * d],
                    m_mlp,
                    &ctrls.mlp.as_view(d, rank),
                    eps,
                    &mut ctrl_out,
                )?;
                mlp_in[b * d..(b + 1) * d].copy_from_slice(&ctrl_out);
            }
        }

        let mut tmp_norm = vec![0.0f32; d];
        for b in 0..batch {
            rms_norm_f32(
                &mlp_in[b * d..(b + 1) * d],
                Some(&layer.mlp_norm),
                eps,
                &mut tmp_norm,
            )?;
            mlp_in[b * d..(b + 1) * d].copy_from_slice(&tmp_norm);
        }

        // Top-k Sigmoid router + grouped sparse SITU MoE execution.
        let mut router_logits = vec![0.0f32; batch * t.n_routed_experts];
        matmul_nt_f32(
            &mlp_in,
            &layer.router_gate,
            batch,
            t.n_routed_experts,
            d,
            &mut router_logits,
        );
        let plan = route_topk(
            &router_logits,
            batch,
            &self.router_config,
            MoeScoring::Sigmoid,
            layer.router_bias.as_deref(),
        )?;
        let mut moe_out = vec![0.0f32; batch * d];
        moe_forward_reference(
            &mlp_in,
            &plan,
            &layer.experts_w13,
            &layer.experts_w2,
            d,
            t.intermediate_size,
            self.moe_activation,
            &mut moe_out,
        )?;

        // Post-MLP ShortConv + residual add.
        let mut m_sconv = vec![0.0f32; batch * d];
        for b in 0..batch {
            visit_state.mlp_sconv.step(
                &moe_out[b * d..(b + 1) * d],
                &layer.mlp_sconv,
                None,
                &mut m_sconv[b * d..(b + 1) * d],
            )?;
        }
        for ((dst, &r), &m) in cur.iter_mut().zip(mlp_residual.iter()).zip(m_sconv.iter()) {
            *dst = r + m;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Tiny 6-physical -> 10-virtual-visit `Inkling2Loop` config exercising:
    /// - Prelude (`0..2`), Looped Core (`2..4` x 3 passes = 6 visits with controllers), Coda (`4..6`)
    /// - Both local SWA layers (`0, 2, 3, 4`, `sliding_window_size = 4`) AND global
    ///   dynamic-ShortConv + log-scaled layers (`1, 5`, `log_scaling_n_floor = 2`)
    /// - Block depth Attention Residuals (`n_layers_per_attn_res_block = 2`)
    /// - Sparse Top-2 / 4-expert `SITU(4.0, 25.0)` MoE with router bias and `30.0` logit softcap
    fn tiny_inkling2_config() -> Inkling2Config {
        let doc = json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 15,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "model_max_length": 512,
                "hidden_size": 16,
                "num_hidden_layers": 6,
                "vocab_size": 24,
                "unpadded_vocab_size": 20,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 4,
                "d_rel": 4,
                "rel_extent": 6,
                "log_scaling_n_floor": 2,
                "log_scaling_alpha": 0.1,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "local_layer_ids": [0, 2, 3, 4],
                "sconv_kernel_size": 4,
                "final_logit_softcapping": 30.0,
                "sliding_window_size": 4,
                "n_layers_per_attn_res_block": 2,
                "attn_res_normalize_values": true,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "intermediate_size": 12,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": true,
                "loop_config": {
                    "core_start": 2,
                    "core_end": 4,
                    "num_passes": 3,
                    "gate_rank": 6,
                    "is_varloop": false
                }
            }
        });
        Inkling2Config::from_json(&doc.to_string()).expect("tiny Inkling2 config valid")
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn batched_prefill_matches_incremental_single_token_decode_within_1e_5() {
        let cfg = tiny_inkling2_config();
        let model = Inkling2Reference::deterministic_synthetic(cfg, 0x2026_1125).unwrap();
        assert_eq!(model.schedule().total_virtual_layers().unwrap(), 10);

        // Sequence length 7 > sliding_window_size 4 so SWA ring eviction & wraparound run!
        let prompt = [3u32, 7, 1, 14, 9, 2, 11];
        let v_eff = model.config().text.effective_vocab_size();

        let mut sess_prefill = model.new_session().unwrap();
        let prefill_logits = model.prefill(&mut sess_prefill, &prompt).unwrap();
        assert_eq!(prefill_logits.len(), prompt.len() * v_eff);

        let mut sess_serial = model.new_session().unwrap();
        for (step, &tok) in prompt.iter().enumerate() {
            let step_logits = model.decode_step(&mut sess_serial, tok).unwrap();
            assert!(step_logits.iter().all(|v| v.is_finite() && v.abs() <= 30.0));
            let want = &prefill_logits[step * v_eff..(step + 1) * v_eff];
            // Reference: serial decode_step, tolerance 1e-5.
            let diff = max_abs_diff(&step_logits, want);
            assert!(
                diff <= 1e-5,
                "prefill vs serial decode step {step} max_abs={diff}"
            );
        }

        // Subsequent decode steps after batched prefill vs serial decode must also match!
        for &next_tok in &[5u32, 18, 0] {
            let l_pre = model.decode_step(&mut sess_prefill, next_tok).unwrap();
            let l_ser = model.decode_step(&mut sess_serial, next_tok).unwrap();
            let diff = max_abs_diff(&l_pre, &l_ser);
            assert!(
                diff <= 1e-5,
                "post-prefill decode mismatch for tok {next_tok}: max_abs={diff}"
            );
        }
    }

    #[test]
    fn speculative_verify_partial_rollback_matches_exact_serial_decode_with_zero_replay() {
        let cfg = tiny_inkling2_config();
        let model = Inkling2Reference::deterministic_synthetic(cfg, 0xfeed_cafe).unwrap();
        let v_eff = model.config().text.effective_vocab_size();

        // Prefill 6 tokens (`> sliding_window_size = 4`) so the SWA ring is wrapped & full.
        let prefix = [2u32, 8, 5, 13, 4, 10];
        let draft_window = [6u32, 12, 17, 1]; // W = 4 candidate draft tokens

        for accept_k in [0usize, 1, 2, 3, 4] {
            // 1. Speculative session: prefill prefix, verify W=4 draft tokens, rewind to keep `accept_k`!
            let mut sess_spec = model.new_session().unwrap();
            let _ = model.prefill(&mut sess_spec, &prefix).unwrap();

            let (snap, verify_logits) = model
                .verify_draft_tokens(&mut sess_spec, &draft_window)
                .unwrap();
            assert_eq!(verify_logits.len(), draft_window.len() * v_eff);
            sess_spec.rewind_keep(&snap, accept_k).unwrap();
            assert_eq!(sess_spec.seq_len(), prefix.len() + accept_k);

            // 2. Oracle serial session: prefill prefix, then serially decode ONLY the `accept_k` accepted tokens!
            let mut sess_oracle = model.new_session().unwrap();
            let _ = model.prefill(&mut sess_oracle, &prefix).unwrap();
            for i in 0..accept_k {
                let oracle_i = model
                    .decode_step(&mut sess_oracle, draft_window[i])
                    .unwrap();
                let verified_i = &verify_logits[i * v_eff..(i + 1) * v_eff];
                let vdiff = max_abs_diff(verified_i, &oracle_i);
                assert!(
                    vdiff <= 1e-5,
                    "accept_k={accept_k} draft slot {i} verify vs serial max_abs={vdiff}"
                );
            }

            // 3. Feed bonus + continuation tokens to both sessions with ZERO replay of prefix or accepted tokens!
            for &cont_tok in &[19u32, 3, 7, 11] {
                let got = model.decode_step(&mut sess_spec, cont_tok).unwrap();
                let want = model.decode_step(&mut sess_oracle, cont_tok).unwrap();
                // Reference: exact serial decode oracle, tolerance 1e-5.
                let diff = max_abs_diff(&got, &want);
                assert!(
                    diff <= 1e-5,
                    "accept_k={accept_k} continuation tok {cont_tok} diverged: max_abs={diff}"
                );
            }
        }
    }

    #[test]
    fn negative_controls_detect_missing_rollback_and_reject_invalid_inputs() {
        let cfg = tiny_inkling2_config();
        let model = Inkling2Reference::deterministic_synthetic(cfg, 0x1234_5678).unwrap();

        let prefix = [1u32, 4, 9, 12, 6, 3];
        let mut sess_clean = model.new_session().unwrap();
        let mut sess_stale = model.new_session().unwrap();
        let _ = model.prefill(&mut sess_clean, &prefix).unwrap();
        let _ = model.prefill(&mut sess_stale, &prefix).unwrap();

        // Corrupt `sess_stale` by running 3 bogus draft tokens WITHOUT rewinding!
        let _ = model
            .verify_draft_tokens(&mut sess_stale, &[15, 16, 17])
            .unwrap();

        let clean_next = model.decode_step(&mut sess_clean, 8).unwrap();
        let stale_next = model.decode_step(&mut sess_stale, 8).unwrap();
        let drift = max_abs_diff(&clean_next, &stale_next);
        assert!(
            drift > 1e-3,
            "negative control failed: un-rewound draft state drifted by only {drift}"
        );

        // Out-of-vocabulary token and empty batch must return descriptive errors, never panic.
        assert!(matches!(
            model.prefill(&mut sess_clean, &[]),
            Err(ReferenceError::EmptyInput)
        ));
        assert!(matches!(
            model.decode_step(&mut sess_clean, 24),
            Err(ReferenceError::TokenOutOfVocabulary {
                token: 24,
                vocab_size: 24
            })
        ));

        let (snap, _) = model.verify_draft_tokens(&mut sess_clean, &[2, 5]).unwrap();
        assert!(matches!(
            sess_clean.rewind_keep(&snap, 3),
            Err(ReferenceError::InvalidRollback(_))
        ));
    }
}
