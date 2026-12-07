#![forbid(unsafe_code)]

//! Layer-1 Per-Layer N-gram Embedding (`PLE`) for `qwen4_moe`.
//!
//! Implements:
//! - Deterministic SplitMix64 n-gram multipliers and `k`-th prime per-head
//!   vocabulary sizing (overridable by checkpoint tensors when present).
//! - EOS-aware causal n-gram context shifting and per-head row index derivation.
//! - Zero-copy mmap table lookup through [`crate::weights::PleMmapTable`]
//!   (`ShardedFlat`, `PerHead`, and `SingleFlat`) with a bounded host LRU row
//!   cache.
//! - Stateful dilated depthwise `Conv1d` + signed-sqrt gated broadcast residual
//!   block with snapshot/restore and binary codec support for prefix caching.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use metal::nn::{
    encode_dilated_conv1d_silu_add, encode_dilated_conv1d_silu_add_tree,
    encode_gated_broadcast_mul, encode_grouped_rmsnorm, w4a8_scales_bytes, Buffer, Device,
    DilatedConvShape, Encoder, GatedBroadcastMulShape, GpuError, GroupedRmsNormShape,
};

use crate::config::Qwen4TextConfig;
use crate::hc::{
    encode_gpu_linear_pair, grouped_rmsnorm_zero_centered_cpu, matmul_nt_cpu, sigmoid_f64,
    silu_f64, HcError,
};
use crate::weights::{GpuLinearWeight, PleMmapLayout, PleMmapTable, Qwen4WeightError};

/// SplitMix64 additive increment (`floor(2^64 / phi)`).
pub const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// SplitMix64 mixing constant 1.
pub const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
/// SplitMix64 mixing constant 2.
pub const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
/// Prime multiplier separating PLE layers in the hash seed.
pub const LAYER_SEED_PRIME: u64 = 10_007;
/// Default bounded host row capacity for PLE n-gram table lookups (`2_097_152`
/// rows = `512 MiB` max lazy BF16 slab for `ple_head_dim = 128`, `0 B` upfront;
/// holds all unique n-gram rows of concurrent 128K prompts hot in RAM).
pub const DEFAULT_PLE_CACHE_ROWS: usize = 2_097_152;
/// Persistent NVMe `pread` worker threads used for parallel PLE miss batching.
/// 12 workers saturate Apple Silicon NVMe random `F_NOCACHE` IOPS without
/// oversubscribing CPU cores during speculative decode.
const DEFAULT_PLE_PREAD_THREADS: usize = 12;
/// Epsilon inside `sqrt(max(|raw_gate|, eps))` for signed-sqrt gating.
pub const PLE_GATE_EPS: f32 = 1e-6;

const PLE_STATE_MAGIC: [u8; 4] = *b"Q4PL";
const PLE_STATE_VERSION: u32 = 1;

/// Errors produced by PLE hashing, table lookup, state codec, or forward passes.
#[derive(Debug)]
pub enum PleError {
    /// Invalid PLE configuration, layer index, or tensor/buffer shape.
    InvalidShape {
        context: &'static str,
        detail: String,
    },
    /// Malformed or incompatible serialized PLE state.
    InvalidState(String),
    /// Underlying weight/mmap table error.
    Weight(Qwen4WeightError),
    /// Underlying hyper-connection helper error.
    Hc(HcError),
    /// Underlying Metal GPU error.
    Gpu(GpuError),
}

impl fmt::Display for PleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape { context, detail } => {
                write!(f, "PLE shape error in {context}: {detail}")
            }
            Self::InvalidState(detail) => write!(f, "PLE state error: {detail}"),
            Self::Weight(err) => write!(f, "PLE weight error: {err}"),
            Self::Hc(err) => write!(f, "PLE norm/HC error: {err}"),
            Self::Gpu(err) => write!(f, "PLE GPU error: {err}"),
        }
    }
}

impl std::error::Error for PleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidShape { .. } | Self::InvalidState(_) => None,
            Self::Weight(err) => Some(err),
            Self::Hc(err) => Some(err),
            Self::Gpu(err) => Some(err),
        }
    }
}

impl From<Qwen4WeightError> for PleError {
    fn from(err: Qwen4WeightError) -> Self {
        Self::Weight(err)
    }
}

impl From<HcError> for PleError {
    fn from(err: HcError) -> Self {
        Self::Hc(err)
    }
}

impl From<GpuError> for PleError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

/// Exact SplitMix64 mixing function used by Qwen4 PLE n-gram hashing.
#[inline]
pub const fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// Deterministic primality test for PLE head vocabulary sizing.
pub fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let limit = (value as f64).sqrt() as u64 + 1;
    let mut divisor = 3u64;
    while divisor <= limit && divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// Return the `count`-th prime strictly greater than `start` (`count >= 1`).
pub fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime = prime.saturating_add(1);
        while !is_prime(prime) {
            prime = prime.saturating_add(1);
        }
    }
    prime
}

/// Derive the `ngram_size` odd positive hash multipliers for a PLE layer.
pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long = i64::MAX as u64;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(LAYER_SEED_PRIME.wrapping_mul(ple_layer_index as u64));
    let mut multipliers = Vec::with_capacity(ngram_size);
    for index in 0..ngram_size {
        let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
        let odd = 2u64
            .wrapping_mul(splitmix64(value) % half_bound)
            .wrapping_add(1);
        multipliers.push(odd as i64);
    }
    multipliers
}

/// Deterministic n-gram hashing specification for one PLE decoder layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleHashSpec {
    pub layer_idx: usize,
    pub ple_layer_index: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_heads: usize,
    pub ple_head_dim: usize,
    pub eos_token_id: i64,
    pub layer_multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub total_vocab_size: usize,
    pub padded_vocab_size: usize,
}

impl PleHashSpec {
    /// Context window length (`ngram_size - 1`).
    pub const fn context_len(&self) -> usize {
        self.ngram_size - 1
    }

    /// Derive the PLE hash specification purely from [`Qwen4TextConfig`].
    pub fn from_config(config: &Qwen4TextConfig, layer_idx: usize) -> Result<Self, PleError> {
        let ple_layer_index =
            config
                .ple_layer_index(layer_idx)
                .ok_or_else(|| PleError::InvalidShape {
                    context: "PleHashSpec::from_config",
                    detail: format!(
                        "layer {layer_idx} is not in ple_layer_ids {:?}",
                        config.ple_layer_ids
                    ),
                })?;
        let eos = config
            .primary_eos_token_id()
            .ok_or_else(|| PleError::InvalidShape {
                context: "PleHashSpec::from_config",
                detail: "PLE requires at least one eos_token_id".to_owned(),
            })?;
        if config.ngram_size < 2 || config.heads_per_ngram == 0 {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::from_config",
                detail: format!(
                    "ngram_size ({}) must be >= 2 and heads_per_ngram ({}) >= 1",
                    config.ngram_size, config.heads_per_ngram
                ),
            });
        }
        let ngram_heads = config.ngram_heads();
        let ple_head_dim = config.ple_head_dim();
        if ple_head_dim == 0 || ngram_heads * ple_head_dim != config.ple_embed_dim {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::from_config",
                detail: format!(
                    "ple_embed_dim ({}) is not evenly divisible by ngram_heads ({ngram_heads})",
                    config.ple_embed_dim
                ),
            });
        }

        let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
        let mut head_offsets = Vec::with_capacity(ngram_heads);
        let mut total_vocab_size = 0usize;
        let base = config.ngram_vocab_size_base.saturating_sub(1) as u64;
        for head_idx in 0..ngram_heads {
            let global_head_idx = ple_layer_index * ngram_heads + head_idx;
            let size = find_nth_prime_after(base, global_head_idx + 1) as usize;
            head_vocab_sizes.push(size as i64);
            head_offsets.push(total_vocab_size as i64);
            total_vocab_size =
                total_vocab_size
                    .checked_add(size)
                    .ok_or_else(|| PleError::InvalidShape {
                        context: "PleHashSpec::from_config",
                        detail: "total PLE vocab size overflow".to_owned(),
                    })?;
        }

        let divisor = config.make_ngram_vocab_size_divisible_by.max(1);
        let padded_vocab_size = total_vocab_size.div_ceil(divisor) * divisor;
        let layer_multipliers = build_layer_multipliers(
            config.vocab_size,
            config.ngram_size,
            ple_layer_index,
            config.seed,
        );

        Ok(Self {
            layer_idx,
            ple_layer_index,
            ngram_size: config.ngram_size,
            heads_per_ngram: config.heads_per_ngram,
            ngram_heads,
            ple_head_dim,
            eos_token_id: i64::from(eos),
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            total_vocab_size,
            padded_vocab_size,
        })
    }

    /// Derive the PLE hash specification from `config`, overriding multipliers,
    /// head sizes, or head offsets with checkpoint tensors when present on
    /// `table`.
    pub fn from_config_and_table(
        config: &Qwen4TextConfig,
        table: &PleMmapTable,
    ) -> Result<Self, PleError> {
        let mut spec = Self::from_config(config, table.layer_idx())?;
        if table.row_width() != spec.ple_head_dim {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::from_config_and_table",
                detail: format!(
                    "table row_width ({}) != ple_head_dim ({})",
                    table.row_width(),
                    spec.ple_head_dim
                ),
            });
        }
        if let Some(mults) = &table.layer_multipliers {
            if mults.len() != spec.ngram_size {
                return Err(PleError::InvalidShape {
                    context: "layer_multipliers",
                    detail: format!("expected {}, got {}", spec.ngram_size, mults.len()),
                });
            }
            spec.layer_multipliers = mults.clone();
        }
        if let Some(sizes) = &table.ngram_heads_vocab_sizes {
            if sizes.len() != spec.ngram_heads {
                return Err(PleError::InvalidShape {
                    context: "ngram_heads_vocab_sizes",
                    detail: format!("expected {}, got {}", spec.ngram_heads, sizes.len()),
                });
            }
            if sizes.iter().any(|&s| s <= 0) {
                return Err(PleError::InvalidShape {
                    context: "ngram_heads_vocab_sizes",
                    detail: "all head vocab sizes must be positive".to_owned(),
                });
            }
            spec.head_vocab_sizes = sizes.clone();
        }
        if let Some(offsets) = &table.ngram_heads_offsets {
            if offsets.len() != spec.ngram_heads {
                return Err(PleError::InvalidShape {
                    context: "ngram_heads_offsets",
                    detail: format!("expected {}, got {}", spec.ngram_heads, offsets.len()),
                });
            }
            if offsets.iter().any(|&o| o < 0) {
                return Err(PleError::InvalidShape {
                    context: "ngram_heads_offsets",
                    detail: "all head offsets must be non-negative".to_owned(),
                });
            }
            spec.head_offsets = offsets.clone();
        }
        Ok(spec)
    }

    /// Compute per-head `(head_idx, local_row, global_row)` tuples for `input_ids`
    /// while advancing `token_context` in place.
    ///
    /// Output length is `input_ids.len() * self.ngram_heads`, ordered
    /// `[token_0_head_0, ..., token_0_head_{H-1}, token_1_head_0, ...]`.
    pub fn hash_tokens(
        &self,
        input_ids: &[u32],
        token_context: &mut [i64],
    ) -> Result<Vec<PleHeadLookup>, PleError> {
        let context_len = self.context_len();
        if token_context.len() != context_len {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::hash_tokens",
                detail: format!(
                    "expected token_context length {context_len}, got {}",
                    token_context.len()
                ),
            });
        }
        if input_ids.is_empty() {
            return Ok(Vec::new());
        }

        let total_len = context_len + input_ids.len();
        let mut history = Vec::with_capacity(total_len);
        history.extend_from_slice(token_context);
        for &tok in input_ids {
            history.push(i64::from(tok));
        }

        // Advance rolling token context to the trailing `context_len` tokens.
        token_context.copy_from_slice(&history[total_len - context_len..]);

        // For each position `p`, record the index of the latest EOS strictly
        // preceding `p` (`-1` if none). An EOS token does NOT mask itself.
        let mut prev_eos = vec![-1isize; total_len];
        let mut last_eos = -1isize;
        for (pos, &tok) in history.iter().enumerate() {
            prev_eos[pos] = last_eos;
            if tok == self.eos_token_id {
                last_eos = pos as isize;
            }
        }

        // Helper matching `_shift_right_ignore_eos` exactly.
        let shifted = |pos: usize, shift: usize| -> i64 {
            if shift == 0 {
                return history[pos];
            }
            let segment_start = prev_eos[pos] + 1;
            let pos_in_segment = (pos as isize) - segment_start;
            if pos >= shift && pos_in_segment >= (shift as isize) {
                history[pos - shift]
            } else {
                self.eos_token_id
            }
        };

        let mut out = Vec::with_capacity(input_ids.len() * self.ngram_heads);
        for tok_idx in 0..input_ids.len() {
            let pos = context_len + tok_idx;
            for ngram in 2..=self.ngram_size {
                let mut mixed = shifted(pos, 0).wrapping_mul(self.layer_multipliers[0]);
                for (shift, &multiplier) in self
                    .layer_multipliers
                    .iter()
                    .enumerate()
                    .take(ngram)
                    .skip(1)
                {
                    mixed ^= shifted(pos, shift).wrapping_mul(multiplier);
                }
                let head_base = (ngram - 2) * self.heads_per_ngram;
                for g in 0..self.heads_per_ngram {
                    let head_idx = head_base + g;
                    let vocab_size = self.head_vocab_sizes[head_idx];
                    let local_row = mixed.rem_euclid(vocab_size) as usize;
                    let global_row = (local_row as i64 + self.head_offsets[head_idx]) as usize;
                    out.push(PleHeadLookup {
                        head_idx,
                        local_row,
                        global_row,
                    });
                }
            }
        }
        Ok(out)
    }

    /// Non-mutating tree n-gram hashing for speculative tree verification (`parents[t] < t`,
    /// root `parents[0] == -1`). Produces exact EOS-aware ancestor n-grams along each node's
    /// root-to-node path matching sequential `hash_tokens` bit-for-bit.
    pub fn hash_tokens_tree(
        &self,
        input_ids: &[u32],
        parents: &[i32],
        token_context: &[i64],
    ) -> Result<Vec<PleHeadLookup>, PleError> {
        let context_len = self.context_len();
        if token_context.len() != context_len {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::hash_tokens_tree",
                detail: format!(
                    "expected token_context length {context_len}, got {}",
                    token_context.len()
                ),
            });
        }
        if input_ids.len() != parents.len() {
            return Err(PleError::InvalidShape {
                context: "PleHashSpec::hash_tokens_tree",
                detail: format!(
                    "input_ids len {} != parents len {}",
                    input_ids.len(),
                    parents.len()
                ),
            });
        }
        if input_ids.is_empty() {
            return Ok(Vec::new());
        }

        let mut out = Vec::with_capacity(input_ids.len() * self.ngram_heads);
        let mut window = vec![self.eos_token_id; self.ngram_size];
        for tok_idx in 0..input_ids.len() {
            // Collect up to `ngram_size` causal tokens ending at `tok_idx` (`window[0] = self`,
            // `window[1] = parent`, ...) stopping after the first strictly preceding EOS.
            window.fill(self.eos_token_id);
            window[0] = i64::from(input_ids[tok_idx]);
            let mut cur = parents[tok_idx];
            let mut past_steps = 0usize;
            for slot in window.iter_mut().take(self.ngram_size).skip(1) {
                let tok = if cur >= 0 {
                    let u = cur as usize;
                    let t = i64::from(input_ids[u]);
                    cur = parents[u];
                    t
                } else {
                    past_steps += 1;
                    if past_steps <= context_len {
                        token_context[context_len - past_steps]
                    } else {
                        self.eos_token_id
                    }
                };
                if tok == self.eos_token_id {
                    // Strictly preceding EOS masks itself and all earlier tokens in this n-gram.
                    break;
                }
                *slot = tok;
            }

            for ngram in 2..=self.ngram_size {
                let mut mixed = window[0].wrapping_mul(self.layer_multipliers[0]);
                for (shift, &multiplier) in self
                    .layer_multipliers
                    .iter()
                    .enumerate()
                    .take(ngram)
                    .skip(1)
                {
                    mixed ^= window[shift].wrapping_mul(multiplier);
                }
                let head_base = (ngram - 2) * self.heads_per_ngram;
                for g in 0..self.heads_per_ngram {
                    let head_idx = head_base + g;
                    let vocab_size = self.head_vocab_sizes[head_idx];
                    let local_row = mixed.rem_euclid(vocab_size) as usize;
                    let global_row = (local_row as i64 + self.head_offsets[head_idx]) as usize;
                    out.push(PleHeadLookup {
                        head_idx,
                        local_row,
                        global_row,
                    });
                }
            }
        }
        Ok(out)
    }
}

/// One resolved per-head lookup address for a single token and n-gram head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleHeadLookup {
    pub head_idx: usize,
    pub local_row: usize,
    pub global_row: usize,
}

/// Rolling state for one PLE layer (token n-gram history + dilated conv1d history).
#[derive(Debug, Clone, PartialEq)]
pub struct PleState {
    pub token_context: Vec<i64>,
    pub conv_state: Vec<f32>,
    pub conv_state_len: usize,
    pub channels: usize,
}

/// Owned snapshot of [`PleState`] for prefix-cache save/restore.
#[derive(Debug, Clone, PartialEq)]
pub struct PleStateSnapshot {
    pub token_context: Vec<i64>,
    pub conv_state: Vec<f32>,
    pub conv_state_len: usize,
    pub channels: usize,
}

impl PleState {
    /// Allocate a fresh PLE state initialized to `eos_token_id` token context
    /// and zeroed dilated-conv1d history.
    pub fn new(
        ngram_size: usize,
        ple_conv_kernel_size: usize,
        hc_hidden_size: usize,
        eos_token_id: u32,
    ) -> Result<Self, PleError> {
        if ngram_size < 2 || ple_conv_kernel_size == 0 || hc_hidden_size == 0 {
            return Err(PleError::InvalidShape {
                context: "PleState::new",
                detail: format!(
                    "invalid dimensions ngram_size={ngram_size}, kernel={ple_conv_kernel_size}, channels={hc_hidden_size}"
                ),
            });
        }
        let context_len = ngram_size - 1;
        let conv_state_len = (ple_conv_kernel_size - 1) * ngram_size;
        Ok(Self {
            token_context: vec![i64::from(eos_token_id); context_len],
            conv_state: vec![0.0f32; conv_state_len * hc_hidden_size],
            conv_state_len,
            channels: hc_hidden_size,
        })
    }

    /// Reset to initial empty-sequence state.
    pub fn reset(&mut self, eos_token_id: u32) {
        self.token_context.fill(i64::from(eos_token_id));
        self.conv_state.fill(0.0);
    }

    /// Capture an immutable snapshot of this state.
    pub fn snapshot(&self) -> PleStateSnapshot {
        PleStateSnapshot {
            token_context: self.token_context.clone(),
            conv_state: self.conv_state.clone(),
            conv_state_len: self.conv_state_len,
            channels: self.channels,
        }
    }

    /// Restore from a previously captured snapshot.
    pub fn restore(&mut self, snap: &PleStateSnapshot) -> Result<(), PleError> {
        if snap.token_context.len() != self.token_context.len()
            || snap.conv_state_len != self.conv_state_len
            || snap.channels != self.channels
            || snap.conv_state.len() != self.conv_state.len()
        {
            return Err(PleError::InvalidState(
                "snapshot dimensions do not match PLE state".to_owned(),
            ));
        }
        self.token_context.copy_from_slice(&snap.token_context);
        self.conv_state.copy_from_slice(&snap.conv_state);
        Ok(())
    }

    /// Serialize to a deterministic, versioned byte buffer for prefix-cache storage.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity(20 + self.token_context.len() * 8 + self.conv_state.len() * 4);
        out.extend_from_slice(&PLE_STATE_MAGIC);
        out.extend_from_slice(&PLE_STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.token_context.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.conv_state_len as u32).to_le_bytes());
        out.extend_from_slice(&(self.channels as u32).to_le_bytes());
        for &tok in &self.token_context {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        for &val in &self.conv_state {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    /// Deserialize from bytes produced by [`Self::to_bytes`], validating magic,
    /// version, and exact byte length.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PleError> {
        if bytes.len() < 20 {
            return Err(PleError::InvalidState(format!(
                "PLE state buffer too short: {} bytes",
                bytes.len()
            )));
        }
        if bytes[0..4] != PLE_STATE_MAGIC {
            return Err(PleError::InvalidState("invalid PLE state magic".to_owned()));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != PLE_STATE_VERSION {
            return Err(PleError::InvalidState(format!(
                "unsupported PLE state version {version}"
            )));
        }
        let ctx_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let conv_state_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let channels = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;

        let conv_elems = conv_state_len
            .checked_mul(channels)
            .ok_or_else(|| PleError::InvalidState("PLE conv state size overflow".to_owned()))?;
        let expected_len = 20usize
            .checked_add(ctx_len.saturating_mul(8))
            .and_then(|v| v.checked_add(conv_elems.saturating_mul(4)))
            .ok_or_else(|| PleError::InvalidState("PLE byte size overflow".to_owned()))?;
        if bytes.len() != expected_len {
            return Err(PleError::InvalidState(format!(
                "PLE state byte count mismatch: expected {expected_len}, got {}",
                bytes.len()
            )));
        }

        let mut offset = 20;
        let mut token_context = Vec::with_capacity(ctx_len);
        for _ in 0..ctx_len {
            token_context.push(i64::from_le_bytes(
                bytes[offset..offset + 8].try_into().unwrap(),
            ));
            offset += 8;
        }
        let mut conv_state = Vec::with_capacity(conv_elems);
        for _ in 0..conv_elems {
            conv_state.push(f32::from_le_bytes(
                bytes[offset..offset + 4].try_into().unwrap(),
            ));
            offset += 4;
        }

        Ok(Self {
            token_context,
            conv_state,
            conv_state_len,
            channels,
        })
    }
}

/// Abstract backing storage for PLE n-gram row reads (`PleMmapTable` or in-memory
/// test fixtures).
pub trait PleTableSource {
    fn row_width(&self) -> usize;
    fn read_lookup_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError>;
}

impl PleTableSource for PleMmapTable {
    fn row_width(&self) -> usize {
        PleMmapTable::row_width(self)
    }

    fn read_lookup_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError> {
        match self.layout() {
            PleMmapLayout::PerHead { .. } => {
                self.read_head_row_f32(lookup.head_idx, lookup.local_row, dst)?;
            }
            PleMmapLayout::ShardedFlat { .. } | PleMmapLayout::SingleFlat => {
                self.read_row_f32(lookup.global_row, dst)?;
            }
        }
        Ok(())
    }
}

/// Simple in-memory FP32 PLE embedding table for deterministic CPU reference and
/// synthetic unit tests.
#[derive(Debug, Clone)]
pub struct InMemoryPleTable {
    pub row_count: usize,
    pub row_width: usize,
    pub rows: Vec<f32>,
}

impl InMemoryPleTable {
    pub fn new(row_count: usize, row_width: usize, rows: Vec<f32>) -> Result<Self, PleError> {
        if rows.len() != row_count * row_width {
            return Err(PleError::InvalidShape {
                context: "InMemoryPleTable::new",
                detail: format!(
                    "expected {} elements for [{row_count}, {row_width}], got {}",
                    row_count * row_width,
                    rows.len()
                ),
            });
        }
        Ok(Self {
            row_count,
            row_width,
            rows,
        })
    }
}

impl PleTableSource for InMemoryPleTable {
    fn row_width(&self) -> usize {
        self.row_width
    }

    fn read_lookup_f32(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError> {
        if dst.len() != self.row_width {
            return Err(PleError::InvalidShape {
                context: "InMemoryPleTable::read_lookup_f32",
                detail: format!("expected width {}, got {}", self.row_width, dst.len()),
            });
        }
        if lookup.global_row >= self.row_count {
            return Err(PleError::InvalidShape {
                context: "InMemoryPleTable::read_lookup_f32",
                detail: format!(
                    "global_row {} out of bounds (row_count = {})",
                    lookup.global_row, self.row_count
                ),
            });
        }
        let start = lookup.global_row * self.row_width;
        dst.copy_from_slice(&self.rows[start..start + self.row_width]);
        Ok(())
    }
}

trait ErasedPleSource: Send + Sync {
    fn read_erased(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError>;
}

impl<S: PleTableSource + Send + Sync> ErasedPleSource for S {
    fn read_erased(&self, lookup: PleHeadLookup, dst: &mut [f32]) -> Result<(), PleError> {
        self.read_lookup_f32(lookup, dst)
    }
}

struct PlePreadJob {
    source: Arc<dyn ErasedPleSource>,
    width: usize,
    misses: Vec<PleHeadLookup>,
    rows: Vec<Mutex<Vec<f32>>>,
    first_err: Mutex<Option<PleError>>,
    next_idx: AtomicUsize,
    remaining: AtomicUsize,
    done_lock: Mutex<()>,
    done_cv: Condvar,
}

impl PlePreadJob {
    fn new(
        source: Arc<dyn ErasedPleSource>,
        width: usize,
        misses: Vec<PleHeadLookup>,
    ) -> Arc<Self> {
        let count = misses.len();
        let rows = (0..count).map(|_| Mutex::new(Vec::new())).collect();
        Arc::new(Self {
            source,
            width,
            misses,
            rows,
            first_err: Mutex::new(None),
            next_idx: AtomicUsize::new(0),
            remaining: AtomicUsize::new(count),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
        })
    }

    fn execute_index(&self, idx: usize) {
        let mut row = vec![0.0f32; self.width];
        match self.source.read_erased(self.misses[idx], &mut row) {
            Ok(()) => {
                let mut slot = self.rows[idx]
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *slot = row;
            }
            Err(err) => {
                let mut err_guard = self
                    .first_err
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if err_guard.is_none() {
                    *err_guard = Some(err);
                }
            }
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _done = self
                .done_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.done_cv.notify_all();
        }
    }

    fn drain_available(&self) {
        let len = self.misses.len();
        loop {
            let idx = self.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= len {
                break;
            }
            self.execute_index(idx);
        }
    }

    fn wait_completed(&self) {
        if self.remaining.load(Ordering::Acquire) == 0 {
            return;
        }
        // Help workers drain any unclaimed miss indices before blocking.
        self.drain_available();
        if self.remaining.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self
            .done_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while self.remaining.load(Ordering::Acquire) != 0 {
            guard = self
                .done_cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

struct PlePreadQueue {
    jobs: VecDeque<Arc<PlePreadJob>>,
    shutdown: bool,
}

struct PlePreadShared {
    queue: Mutex<PlePreadQueue>,
    work_cv: Condvar,
}

struct PlePreadPool {
    target_threads: usize,
    shared: Arc<PlePreadShared>,
    workers: Mutex<Option<Vec<JoinHandle<()>>>>,
}

impl fmt::Debug for PlePreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlePreadPool")
            .field("target_threads", &self.target_threads)
            .finish()
    }
}

impl PlePreadPool {
    fn new(target_threads: usize) -> Self {
        Self {
            target_threads: target_threads.max(1),
            shared: Arc::new(PlePreadShared {
                queue: Mutex::new(PlePreadQueue {
                    jobs: VecDeque::new(),
                    shutdown: false,
                }),
                work_cv: Condvar::new(),
            }),
            workers: Mutex::new(None),
        }
    }

    fn ensure_started(&self) -> usize {
        let mut guard = self
            .workers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = guard.as_ref() {
            return existing.len();
        }
        let mut handles = Vec::with_capacity(self.target_threads);
        for idx in 0..self.target_threads {
            let shared = Arc::clone(&self.shared);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("qwen4-ple-pread-{idx}"))
                .spawn(move || Self::worker_loop(shared))
            {
                handles.push(handle);
            }
        }
        let count = handles.len();
        *guard = Some(handles);
        count
    }

    fn worker_loop(shared: Arc<PlePreadShared>) {
        loop {
            let claimed = {
                let mut guard = shared
                    .queue
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                loop {
                    if let Some(job) = guard.jobs.front() {
                        let len = job.misses.len();
                        if job.next_idx.load(Ordering::Relaxed) < len {
                            break Some(Arc::clone(job));
                        }
                        guard.jobs.pop_front();
                    } else if guard.shutdown {
                        break None;
                    } else {
                        guard = shared
                            .work_cv
                            .wait(guard)
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                    }
                }
            };
            let Some(job) = claimed else {
                break;
            };
            job.drain_available();
        }
    }

    fn submit(
        &self,
        source: Arc<dyn ErasedPleSource>,
        width: usize,
        misses: Vec<PleHeadLookup>,
    ) -> Arc<PlePreadJob> {
        let count = misses.len();
        let job = PlePreadJob::new(source, width, misses);
        if count == 0 {
            return job;
        }
        let active_workers = self.ensure_started();
        if active_workers == 0 {
            for idx in 0..count {
                job.execute_index(idx);
            }
            return job;
        }
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.jobs.push_back(Arc::clone(&job));
        }
        // Wake only as many workers as there are distinct misses so small decode
        // miss batches (2..8 rows at 50-60 Hz) never trigger an all-core thundering herd.
        let wake = count.min(active_workers);
        if wake >= active_workers {
            self.shared.work_cv.notify_all();
        } else {
            for _ in 0..wake {
                self.shared.work_cv.notify_one();
            }
        }
        job
    }
}

impl Drop for PlePreadPool {
    fn drop(&mut self) {
        {
            let mut guard = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.shutdown = true;
        }
        self.shared.work_cv.notify_all();
        let handles = self
            .workers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(handles) = handles {
            for handle in handles {
                let _ = handle.join();
            }
        }
    }
}

#[inline]
fn pack_ple_key(head_idx: usize, local_row: usize) -> u64 {
    ((head_idx as u64) << 48) | ((local_row as u64) & 0x0000_FFFF_FFFF_FFFF)
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7FFF);
    (bits.wrapping_add(round) >> 16) as u16
}

#[inline]
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[derive(Debug, Clone, Copy)]
enum PleTicketSlot {
    Hit(u64),
    Miss(usize),
}

/// In-flight parallel PLE row gather ticket created by [`PleRowCache::prefetch_embeddings`].
pub struct PlePrefetchTicket {
    width: usize,
    slots: Vec<PleTicketSlot>,
    miss_keys: Vec<u64>,
    job: Option<Arc<PlePreadJob>>,
}

impl PlePrefetchTicket {
    /// Returns `true` when background `pread` workers are fetching uncached rows.
    pub const fn has_pending_io(&self) -> bool {
        self.job.is_some()
    }
}

impl fmt::Debug for PlePrefetchTicket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlePrefetchTicket")
            .field("width", &self.width)
            .field("lookups", &self.slots.len())
            .field("unique_misses", &self.miss_keys.len())
            .finish()
    }
}

#[derive(Debug)]
enum PleRowSlab {
    Fp32(Vec<f32>),
    Bf16(Vec<u16>),
}

impl PleRowSlab {
    fn push_row(&mut self, row: &[f32]) {
        match self {
            Self::Fp32(buf) => buf.extend_from_slice(row),
            Self::Bf16(buf) => {
                buf.reserve(row.len());
                for &v in row {
                    buf.push(f32_to_bf16_bits(v));
                }
            }
        }
    }

    fn overwrite_row(&mut self, slot: usize, row_width: usize, row: &[f32]) {
        let start = slot * row_width;
        match self {
            Self::Fp32(buf) => buf[start..start + row_width].copy_from_slice(row),
            Self::Bf16(buf) => {
                for (dst, &v) in buf[start..start + row_width].iter_mut().zip(row.iter()) {
                    *dst = f32_to_bf16_bits(v);
                }
            }
        }
    }

    fn copy_row_to_f32(&self, slot: usize, row_width: usize, dst: &mut [f32]) {
        let start = slot * row_width;
        match self {
            Self::Fp32(buf) => dst.copy_from_slice(&buf[start..start + row_width]),
            Self::Bf16(buf) => {
                for (out, &b) in dst.iter_mut().zip(buf[start..start + row_width].iter()) {
                    *out = bf16_bits_to_f32(b);
                }
            }
        }
    }

    fn write_row_to_le_bytes(&self, slot: usize, row_width: usize, out_slice: &mut [u8]) {
        let start = slot * row_width;
        match self {
            Self::Fp32(buf) => {
                for (c, &val) in buf[start..start + row_width].iter().enumerate() {
                    out_slice[c * 4..(c + 1) * 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            Self::Bf16(buf) => {
                for (c, &b) in buf[start..start + row_width].iter().enumerate() {
                    let bits = (b as u32) << 16;
                    out_slice[c * 4..(c + 1) * 4].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
    }
}

/// Bounded host row cache over any [`PleTableSource`], backed by a lazy flat
/// FP32 or BF16 slab with 1-bit CLOCK (second-chance) replacement once full.
#[derive(Debug)]
pub struct PleRowCache<S: PleTableSource> {
    source: Arc<S>,
    max_rows: usize,
    row_width: usize,
    entries: HashMap<u64, u32>,
    slot_keys: Vec<u64>,
    referenced: Vec<u8>,
    slab: PleRowSlab,
    evict_cursor: usize,
    hits: u64,
    misses: u64,
    pread_pool: PlePreadPool,
}

impl<S: PleTableSource> PleRowCache<S> {
    /// Wrap `source` with a bounded FP32 cache of `max_rows` rows (`0` disables caching).
    pub fn new(source: S, max_rows: usize) -> Self {
        Self::with_slab(source, max_rows, PleRowSlab::Fp32(Vec::new()))
    }

    /// Wrap `source` with a bounded compact BF16 cache of `max_rows` rows
    /// (`0` disables caching; half the RAM of FP32 and exact for BF16/Q4 tables).
    pub fn new_bf16(source: S, max_rows: usize) -> Self {
        Self::with_slab(source, max_rows, PleRowSlab::Bf16(Vec::new()))
    }

    fn with_slab(source: S, max_rows: usize, slab: PleRowSlab) -> Self {
        let row_width = source.row_width();
        Self {
            source: Arc::new(source),
            max_rows,
            row_width,
            entries: HashMap::new(),
            slot_keys: Vec::new(),
            referenced: Vec::new(),
            slab,
            evict_cursor: 0,
            hits: 0,
            misses: 0,
            pread_pool: PlePreadPool::new(DEFAULT_PLE_PREAD_THREADS),
        }
    }

    /// Borrow the underlying table source.
    pub fn source(&self) -> &S {
        self.source.as_ref()
    }

    /// Cache hit count since creation.
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Cache miss count since creation.
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Current cached row count.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache currently holds no rows.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn insert_cached_row(&mut self, key: u64, row: &[f32]) {
        if self.max_rows == 0 || row.len() != self.row_width {
            return;
        }
        if let Some(&slot) = self.entries.get(&key) {
            self.referenced[slot as usize] = 1;
            return;
        }
        if self.slot_keys.len() < self.max_rows {
            let slot = self.slot_keys.len();
            self.slot_keys.push(key);
            self.referenced.push(1);
            self.slab.push_row(row);
            self.entries.insert(key, slot as u32);
        } else {
            // 1-bit CLOCK (second-chance) eviction keeps hot English/code/JSON
            // bigrams and trigrams pinned in RAM across 128K multi-turn prompts.
            let mut slot = self.evict_cursor;
            loop {
                if self.referenced[slot] == 0 {
                    break;
                }
                self.referenced[slot] = 0;
                slot = if slot + 1 >= self.max_rows {
                    0
                } else {
                    slot + 1
                };
            }
            self.evict_cursor = if slot + 1 >= self.max_rows {
                0
            } else {
                slot + 1
            };
            let old_key = self.slot_keys[slot];
            self.entries.remove(&old_key);
            self.slot_keys[slot] = key;
            self.referenced[slot] = 1;
            self.slab.overwrite_row(slot, self.row_width, row);
            self.entries.insert(key, slot as u32);
        }
    }

    /// Gather concatenated per-head embeddings `[tokens, ngram_heads * ple_head_dim]`
    /// for `lookups`.
    pub fn gather_embeddings(
        &mut self,
        tokens: usize,
        ngram_heads: usize,
        lookups: &[PleHeadLookup],
    ) -> Result<Vec<f32>, PleError> {
        if lookups.len() != tokens * ngram_heads {
            return Err(PleError::InvalidShape {
                context: "PleRowCache::gather_embeddings",
                detail: format!(
                    "expected {} lookups, got {}",
                    tokens * ngram_heads,
                    lookups.len()
                ),
            });
        }
        let width = self.row_width;
        let mut out = vec![0.0f32; lookups.len() * width];
        for (idx, &lookup) in lookups.iter().enumerate() {
            let dst = &mut out[idx * width..(idx + 1) * width];
            let key = pack_ple_key(lookup.head_idx, lookup.local_row);
            if self.max_rows > 0 {
                if let Some(&slot) = self.entries.get(&key) {
                    let s = slot as usize;
                    self.referenced[s] = 1;
                    self.slab.copy_row_to_f32(s, width, dst);
                    self.hits += 1;
                    continue;
                }
            }
            self.source.read_lookup_f32(lookup, dst)?;
            self.misses += 1;
            if self.max_rows > 0 {
                self.insert_cached_row(key, dst);
            }
        }
        Ok(out)
    }
}

impl<S: PleTableSource + Send + Sync + 'static> PleRowCache<S> {
    /// Dispatch all unique cache misses in `lookups` asynchronously onto the
    /// persistent 32-thread `pread` pool so NVMe reads overlap with early GPU
    /// layer encoding and execution.
    pub fn prefetch_embeddings(
        &mut self,
        tokens: usize,
        ngram_heads: usize,
        lookups: &[PleHeadLookup],
    ) -> Result<PlePrefetchTicket, PleError> {
        if lookups.len() != tokens * ngram_heads {
            return Err(PleError::InvalidShape {
                context: "PleRowCache::prefetch_embeddings",
                detail: format!(
                    "expected {} lookups, got {}",
                    tokens * ngram_heads,
                    lookups.len()
                ),
            });
        }
        let width = self.source.row_width();
        let mut slots = Vec::with_capacity(lookups.len());
        let mut miss_index_by_key: HashMap<u64, usize> = HashMap::new();
        let mut unique_misses: Vec<PleHeadLookup> = Vec::new();
        let mut miss_keys: Vec<u64> = Vec::new();

        for &lookup in lookups {
            let key = pack_ple_key(lookup.head_idx, lookup.local_row);
            if self.max_rows > 0 {
                if let Some(&slot) = self.entries.get(&key) {
                    self.referenced[slot as usize] = 1;
                    self.hits += 1;
                    slots.push(PleTicketSlot::Hit(key));
                    continue;
                }
            }
            self.misses += 1;
            let miss_idx = if let Some(&existing) = miss_index_by_key.get(&key) {
                existing
            } else {
                let idx = unique_misses.len();
                miss_index_by_key.insert(key, idx);
                unique_misses.push(lookup);
                miss_keys.push(key);
                idx
            };
            slots.push(PleTicketSlot::Miss(miss_idx));
        }

        let job = if unique_misses.is_empty() {
            None
        } else {
            let erased: Arc<dyn ErasedPleSource> =
                Arc::clone(&self.source) as Arc<dyn ErasedPleSource>;
            Some(self.pread_pool.submit(erased, width, unique_misses))
        };

        Ok(PlePrefetchTicket {
            width,
            slots,
            miss_keys,
            job,
        })
    }

    /// Wait for `ticket` to finish, scatter little-endian FP32 bytes directly into
    /// `dst_bytes` (`tokens * ngram_heads * width * 4` bytes), and populate the cache.
    pub fn finish_prefetch_into_le_bytes(
        &mut self,
        ticket: PlePrefetchTicket,
        dst_bytes: &mut [u8],
    ) -> Result<(), PleError> {
        let expected_bytes = ticket.slots.len() * ticket.width * size_of::<f32>();
        if dst_bytes.len() != expected_bytes {
            return Err(PleError::InvalidShape {
                context: "PleRowCache::finish_prefetch_into_le_bytes",
                detail: format!(
                    "expected {expected_bytes} destination bytes, got {}",
                    dst_bytes.len()
                ),
            });
        }

        let mut fetched_rows: Vec<Vec<f32>> = Vec::new();
        if let Some(job) = ticket.job {
            job.wait_completed();
            if let Some(err) = job
                .first_err
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take()
            {
                return Err(err);
            }
            fetched_rows.reserve(job.rows.len());
            for m in &job.rows {
                let mut g = m.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                fetched_rows.push(std::mem::take(&mut *g));
            }
        }

        let row_bytes = ticket.width * size_of::<f32>();
        for (slot_idx, slot) in ticket.slots.iter().copied().enumerate() {
            let out_slice = &mut dst_bytes[slot_idx * row_bytes..(slot_idx + 1) * row_bytes];
            match slot {
                PleTicketSlot::Hit(key) => {
                    let &cache_slot = self.entries.get(&key).ok_or_else(|| {
                        PleError::InvalidState(
                            "cached PLE row disappeared before scatter".to_owned(),
                        )
                    })?;
                    self.slab
                        .write_row_to_le_bytes(cache_slot as usize, ticket.width, out_slice);
                }
                PleTicketSlot::Miss(miss_idx) => {
                    let src_f32 = &fetched_rows[miss_idx];
                    for (c, &val) in src_f32.iter().enumerate() {
                        out_slice[c * 4..(c + 1) * 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }

        if self.max_rows > 0 && !fetched_rows.is_empty() {
            let keep = fetched_rows.len().min(self.max_rows);
            let skip = fetched_rows.len() - keep;
            for (key, row) in ticket.miss_keys.into_iter().zip(fetched_rows).skip(skip) {
                self.insert_cached_row(key, &row);
            }
        }
        Ok(())
    }

    /// Wait for `ticket` to finish and insert all fetched rows into the cache
    /// without scattering into a destination byte buffer (used to overlap anchor
    /// PLE lookups with speculative drafting).
    pub fn finish_prefetch_warmup(&mut self, ticket: PlePrefetchTicket) -> Result<(), PleError> {
        let Some(job) = ticket.job else {
            return Ok(());
        };
        job.wait_completed();
        if let Some(err) = job
            .first_err
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            return Err(err);
        }
        if self.max_rows > 0 && !job.rows.is_empty() {
            let total = job.rows.len();
            let keep = total.min(self.max_rows);
            let skip = total - keep;
            for (key, m) in ticket.miss_keys.into_iter().zip(&job.rows).skip(skip) {
                let g = m.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                self.insert_cached_row(key, &g);
            }
        }
        Ok(())
    }
}

/// CPU FP32 weights for one PLE residual block (norms are raw zero-centered
/// checkpoint weights; `conv1d_weight` has shape `[hc_hidden_size, kernel_size]`).
#[derive(Debug, Clone)]
pub struct PleCpuWeights {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub rms_norm_eps: f32,
    pub key_proj: Vec<f32>,
    pub value_proj: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv1d_weight: Vec<f32>,
}

impl PleCpuWeights {
    /// Flattened multi-stream width (`hc_count * hidden_size`).
    pub const fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Validate all PLE projection, norm, and depthwise conv1d dimensions.
    pub fn validate(&self) -> Result<(), PleError> {
        let hc_hidden = self.hc_hidden_size();
        if self.hc_count == 0
            || self.hidden_size == 0
            || self.ple_embed_dim == 0
            || self.ple_conv_kernel_size == 0
            || self.ngram_size < 2
        {
            return Err(PleError::InvalidShape {
                context: "PleCpuWeights::validate",
                detail: "PLE dimensions must be positive with ngram_size >= 2".to_owned(),
            });
        }
        if self.key_proj.len() != hc_hidden * self.ple_embed_dim {
            return Err(PleError::InvalidShape {
                context: "ple.key_proj",
                detail: format!(
                    "expected {}, got {}",
                    hc_hidden * self.ple_embed_dim,
                    self.key_proj.len()
                ),
            });
        }
        if self.value_proj.len() != self.hidden_size * self.ple_embed_dim {
            return Err(PleError::InvalidShape {
                context: "ple.value_proj",
                detail: format!(
                    "expected {}, got {}",
                    self.hidden_size * self.ple_embed_dim,
                    self.value_proj.len()
                ),
            });
        }
        for (name, v) in [
            ("norm_key", &self.norm_key),
            ("norm_query", &self.norm_query),
            ("norm_conv", &self.norm_conv),
        ] {
            if v.len() != hc_hidden {
                return Err(PleError::InvalidShape {
                    context: name,
                    detail: format!("expected {hc_hidden}, got {}", v.len()),
                });
            }
        }
        if self.conv1d_weight.len() != hc_hidden * self.ple_conv_kernel_size {
            return Err(PleError::InvalidShape {
                context: "ple.conv1d_weight",
                detail: format!(
                    "expected {}, got {}",
                    hc_hidden * self.ple_conv_kernel_size,
                    self.conv1d_weight.len()
                ),
            });
        }
        Ok(())
    }
}

/// CPU FP64/FP32 reference for the PLE residual block:
/// `hyper_out = hyper_in + gated + silu(dilated_causal_conv1d(norm_conv(gated), conv1d_weight, state))`.
///
/// Updates `state.conv_state` in place to hold the trailing `(K - 1) * dilation`
/// normalized rows.
pub fn ple_residual_forward_cpu(
    weights: &PleCpuWeights,
    hyper_in: &[f32],
    ple_embeddings: &[f32],
    tokens: usize,
    state: &mut PleState,
) -> Result<Vec<f32>, PleError> {
    weights.validate()?;
    let hc_hidden = weights.hc_hidden_size();
    let expected_state_len = (weights.ple_conv_kernel_size - 1) * weights.ngram_size;
    if hyper_in.len() != tokens * hc_hidden {
        return Err(PleError::InvalidShape {
            context: "ple_residual_forward_cpu.hyper_in",
            detail: format!("expected {}, got {}", tokens * hc_hidden, hyper_in.len()),
        });
    }
    if ple_embeddings.len() != tokens * weights.ple_embed_dim {
        return Err(PleError::InvalidShape {
            context: "ple_residual_forward_cpu.ple_embeddings",
            detail: format!(
                "expected {}, got {}",
                tokens * weights.ple_embed_dim,
                ple_embeddings.len()
            ),
        });
    }
    if state.conv_state_len != expected_state_len
        || state.channels != hc_hidden
        || state.conv_state.len() != expected_state_len * hc_hidden
    {
        return Err(PleError::InvalidShape {
            context: "ple_residual_forward_cpu.state",
            detail: format!(
                "expected conv_state [{expected_state_len}, {hc_hidden}], got [{}, {}] ({})",
                state.conv_state_len,
                state.channels,
                state.conv_state.len()
            ),
        });
    }

    let keys_raw = matmul_nt_cpu(
        ple_embeddings,
        &weights.key_proj,
        tokens,
        hc_hidden,
        weights.ple_embed_dim,
    );
    let values = matmul_nt_cpu(
        ple_embeddings,
        &weights.value_proj,
        tokens,
        weights.hidden_size,
        weights.ple_embed_dim,
    );
    let keys = grouped_rmsnorm_zero_centered_cpu(
        &keys_raw,
        &weights.norm_key,
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;
    let queries = grouped_rmsnorm_zero_centered_cpu(
        hyper_in,
        &weights.norm_query,
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;

    // Signed-sqrt per-stream gate broadcast across hidden_size.
    let inv_sqrt_dim = 1.0f64 / (weights.hidden_size as f64).sqrt();
    let gate_eps = f64::from(PLE_GATE_EPS);
    let mut gated = vec![0.0f32; tokens * hc_hidden];
    for t in 0..tokens {
        let v_row = &values[t * weights.hidden_size..(t + 1) * weights.hidden_size];
        for s in 0..weights.hc_count {
            let row_off = (t * weights.hc_count + s) * weights.hidden_size;
            let mut dot = 0.0f64;
            for d in 0..weights.hidden_size {
                dot += f64::from(keys[row_off + d]) * f64::from(queries[row_off + d]);
            }
            let scaled = dot * inv_sqrt_dim;
            let sgn = if scaled > 0.0 {
                1.0
            } else if scaled < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = sigmoid_f64(sgn * scaled.abs().max(gate_eps).sqrt());
            for d in 0..weights.hidden_size {
                gated[row_off + d] = (gate * f64::from(v_row[d])) as f32;
            }
        }
    }

    let normed_conv = grouped_rmsnorm_zero_centered_cpu(
        &gated,
        &weights.norm_conv,
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;

    // Causal dilated depthwise Conv1d + SiLU + residual add.
    let state_len = state.conv_state_len;
    let dilation = weights.ngram_size;
    let kernel_size = weights.ple_conv_kernel_size;
    let k_minus_1 = (kernel_size - 1) as isize;
    let mut hyper_out = vec![0.0f32; tokens * hc_hidden];

    for t in 0..tokens {
        let t_i = t as isize;
        for c in 0..hc_hidden {
            let w_off = c * kernel_size;
            let mut acc = 0.0f64;
            for k in 0..kernel_size {
                let src_pos = t_i - (k_minus_1 - k as isize) * (dilation as isize);
                let xv = if src_pos < 0 {
                    let h_idx = (state_len as isize) + src_pos;
                    if h_idx >= 0 && (h_idx as usize) < state_len {
                        state.conv_state[(h_idx as usize) * hc_hidden + c]
                    } else {
                        0.0
                    }
                } else {
                    normed_conv[(src_pos as usize) * hc_hidden + c]
                };
                acc += f64::from(weights.conv1d_weight[w_off + k]) * f64::from(xv);
            }
            let idx = t * hc_hidden + c;
            hyper_out[idx] =
                (f64::from(hyper_in[idx]) + f64::from(gated[idx]) + silu_f64(acc)) as f32;
        }
    }

    // Update rolling dilated conv1d state to the trailing `state_len` rows of `[old_state, normed_conv]`.
    if state_len > 0 {
        let total_rows = state_len + tokens;
        let mut next_state = vec![0.0f32; state_len * hc_hidden];
        for s in 0..state_len {
            let src_row = total_rows - state_len + s;
            let dst = &mut next_state[s * hc_hidden..(s + 1) * hc_hidden];
            if src_row < state_len {
                dst.copy_from_slice(
                    &state.conv_state[src_row * hc_hidden..(src_row + 1) * hc_hidden],
                );
            } else {
                let x_row = src_row - state_len;
                dst.copy_from_slice(&normed_conv[x_row * hc_hidden..(x_row + 1) * hc_hidden]);
            }
        }
        state.conv_state = next_state;
    }

    Ok(hyper_out)
}

/// End-to-end CPU PLE forward: hash `input_ids`, gather embeddings via `cache`,
/// and apply [`ple_residual_forward_cpu`].
pub fn ple_forward_cpu<S: PleTableSource>(
    hash_spec: &PleHashSpec,
    weights: &PleCpuWeights,
    cache: &mut PleRowCache<S>,
    hyper_in: &[f32],
    input_ids: &[u32],
    state: &mut PleState,
) -> Result<Vec<f32>, PleError> {
    let lookups = hash_spec.hash_tokens(input_ids, &mut state.token_context)?;
    let ple_embeddings =
        cache.gather_embeddings(input_ids.len(), hash_spec.ngram_heads, &lookups)?;
    ple_residual_forward_cpu(weights, hyper_in, &ple_embeddings, input_ids.len(), state)
}

// ---------------------------------------------------------------------------
// Metal GPU encoder helpers for PLE residual block
// ---------------------------------------------------------------------------

/// Uploaded Metal GPU weights for one PLE layer's dense projections, norms, and
/// dilated depthwise Conv1d.
///
/// All three norm buffers hold pre-shifted one-centered FP32 weights (`1.0 + w`).
pub struct PleGpuWeights {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub rms_norm_eps: f32,
    pub key_proj: GpuLinearWeight,
    pub value_proj: GpuLinearWeight,
    pub norm_key_one_centered: Buffer,
    pub norm_query_one_centered: Buffer,
    pub norm_conv_one_centered: Buffer,
    pub conv1d_weight: Buffer,
}

impl fmt::Debug for PleGpuWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PleGpuWeights")
            .field("hc_count", &self.hc_count)
            .field("hidden_size", &self.hidden_size)
            .field("ple_embed_dim", &self.ple_embed_dim)
            .field("ple_conv_kernel_size", &self.ple_conv_kernel_size)
            .field("ngram_size", &self.ngram_size)
            .finish()
    }
}

/// Reusable GPU scratch buffers for [`encode_ple_residual_gpu`].
pub struct PleGpuScratch {
    pub keys_raw: Buffer,
    pub keys_normed: Buffer,
    pub queries_normed: Buffer,
    pub values: Buffer,
    pub gated: Buffer,
    pub normed_conv: Buffer,
    pub linear_activation: Buffer,
    pub linear_row_sums: Buffer,
}

impl fmt::Debug for PleGpuScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PleGpuScratch")
            .field("keys_raw_bytes", &self.keys_raw.len())
            .field("values_bytes", &self.values.len())
            .finish()
    }
}

impl PleGpuScratch {
    /// Allocate scratch buffers sized for up to `max_tokens`.
    pub fn new(
        device: &Device,
        max_tokens: usize,
        hc_count: usize,
        hidden_size: usize,
        ple_embed_dim: usize,
    ) -> Result<Self, GpuError> {
        let hc_hidden = hc_count * hidden_size;
        let padded_rows = max_tokens.next_multiple_of(64);
        let padded_k = ple_embed_dim.next_multiple_of(64);
        let groups = ple_embed_dim.div_ceil(64).max(1);
        let row_sums_bytes = (max_tokens * groups * size_of::<f32>())
            .max(w4a8_scales_bytes(max_tokens, padded_k))
            .max(64);

        Ok(Self {
            keys_raw: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            keys_normed: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            queries_normed: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            values: device.buffer(max_tokens * hidden_size * size_of::<f32>())?,
            gated: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            normed_conv: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            linear_activation: device.buffer(padded_rows * padded_k * size_of::<u16>())?,
            linear_row_sums: device.buffer(row_sums_bytes)?,
        })
    }
}

/// Encode the complete PLE residual block onto `encoder`, updating `conv_state`
/// in place. `hyper_out` may alias `hyper_in`.
#[allow(clippy::too_many_arguments)]
pub fn encode_ple_residual_gpu(
    encoder: &Encoder<'_>,
    weights: &PleGpuWeights,
    tokens: usize,
    hyper_in: &Buffer,
    ple_embeddings: &Buffer,
    conv_state: &Buffer,
    hyper_out: &Buffer,
    scratch: &PleGpuScratch,
) -> Result<(), PleError> {
    let act_scratch = Some(&scratch.linear_activation);
    let rs_scratch = Some(&scratch.linear_row_sums);

    encode_gpu_linear_pair(
        encoder,
        tokens,
        ple_embeddings,
        &weights.key_proj,
        &scratch.keys_raw,
        &weights.value_proj,
        &scratch.values,
        act_scratch,
        rs_scratch,
    )?;

    let norm_shape = GroupedRmsNormShape::new(
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        &scratch.keys_raw,
        &weights.norm_key_one_centered,
        &scratch.keys_normed,
    )?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        hyper_in,
        &weights.norm_query_one_centered,
        &scratch.queries_normed,
    )?;

    let gate_shape =
        GatedBroadcastMulShape::new(tokens, weights.hc_count, weights.hidden_size, PLE_GATE_EPS)?;
    encode_gated_broadcast_mul(
        encoder,
        gate_shape,
        &scratch.keys_normed,
        &scratch.queries_normed,
        &scratch.values,
        &scratch.gated,
    )?;

    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        &scratch.gated,
        &weights.norm_conv_one_centered,
        &scratch.normed_conv,
    )?;

    let conv_shape = DilatedConvShape::new(
        tokens,
        weights.hc_count * weights.hidden_size,
        weights.ple_conv_kernel_size,
        weights.ngram_size,
    )?;
    encode_dilated_conv1d_silu_add(
        encoder,
        conv_shape,
        &scratch.normed_conv,
        &weights.conv1d_weight,
        conv_state,
        hyper_in,
        &scratch.gated,
        hyper_out,
    )?;
    Ok(())
}

/// Non-mutating tree variant of [`encode_ple_residual_gpu`] for speculative tree
/// verification. Uses precomputed `[tokens, kernel_size]` gather indices `conv_idx`
/// and leaves `conv_state` untouched (accepted path compaction updates `conv_state`).
#[allow(clippy::too_many_arguments)]
pub fn encode_ple_residual_tree_gpu(
    encoder: &Encoder<'_>,
    weights: &PleGpuWeights,
    tokens: usize,
    hyper_in: &Buffer,
    ple_embeddings: &Buffer,
    conv_state: &Buffer,
    conv_idx: &Buffer,
    hyper_out: &Buffer,
    scratch: &PleGpuScratch,
) -> Result<(), PleError> {
    let act_scratch = Some(&scratch.linear_activation);
    let rs_scratch = Some(&scratch.linear_row_sums);

    encode_gpu_linear_pair(
        encoder,
        tokens,
        ple_embeddings,
        &weights.key_proj,
        &scratch.keys_raw,
        &weights.value_proj,
        &scratch.values,
        act_scratch,
        rs_scratch,
    )?;

    let norm_shape = GroupedRmsNormShape::new(
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        &scratch.keys_raw,
        &weights.norm_key_one_centered,
        &scratch.keys_normed,
    )?;
    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        hyper_in,
        &weights.norm_query_one_centered,
        &scratch.queries_normed,
    )?;

    let gate_shape =
        GatedBroadcastMulShape::new(tokens, weights.hc_count, weights.hidden_size, PLE_GATE_EPS)?;
    encode_gated_broadcast_mul(
        encoder,
        gate_shape,
        &scratch.keys_normed,
        &scratch.queries_normed,
        &scratch.values,
        &scratch.gated,
    )?;

    encode_grouped_rmsnorm(
        encoder,
        norm_shape,
        &scratch.gated,
        &weights.norm_conv_one_centered,
        &scratch.normed_conv,
    )?;

    let conv_shape = DilatedConvShape::new(
        tokens,
        weights.hc_count * weights.hidden_size,
        weights.ple_conv_kernel_size,
        weights.ngram_size,
    )?;
    encode_dilated_conv1d_silu_add_tree(
        encoder,
        conv_shape,
        &scratch.normed_conv,
        &weights.conv1d_weight,
        conv_state,
        hyper_in,
        &scratch.gated,
        conv_idx,
        hyper_out,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Qwen4Config;
    use crate::weights::{f32_to_bf16_rne, Qwen4Weights};
    use serde_json::{json, Map, Value};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("qwen4-ple-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_safetensors(path: &std::path::Path, entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = Map::new();
        let mut offset = 0usize;
        let mut payload = Vec::new();
        for (name, dtype, shape, data) in entries {
            let end = offset + data.len();
            header.insert(
                (*name).to_owned(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            payload.extend_from_slice(data);
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        fs::write(path, out).unwrap();
    }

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

    fn tiny_ple_config_json(vocab_base: usize, split_parts: usize) -> String {
        format!(
            r#"{{
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": {{
                    "model_type": "qwen4_moe_text",
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "vocab_size": 128,
                    "max_position_embeddings": 256,
                    "rms_norm_eps": 1e-6,
                    "full_attention_interval": 4,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 16,
                    "linear_value_head_dim": 16,
                    "linear_conv_kernel_dim": 4,
                    "indexer_n_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 16,
                    "indexer_budget": 8,
                    "indexer_compress_ratio": 4,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32,
                    "norm_topk_prob": true,
                    "hc_count": 4,
                    "hc_lowrank": 16,
                    "ple_layer_ids": [2],
                    "ple_embed_dim": 32,
                    "ple_conv_kernel_size": 4,
                    "ngram_size": 3,
                    "heads_per_ngram": 2,
                    "ngram_vocab_size_base": {vocab_base},
                    "make_ngram_vocab_size_divisible_by": 4,
                    "split_ngram_parts": {split_parts},
                    "seed": 42,
                    "output_gate_type": "sigmoid",
                    "eos_token_id": [15],
                    "rope_parameters": {{
                        "rope_theta": 10000000.0,
                        "partial_rotary_factor": 0.5,
                        "mrope_section": [2, 1, 1],
                        "mrope_interleaved": true
                    }}
                }}
            }}"#
        )
    }

    #[test]
    fn splitmix64_primes_and_multipliers_are_deterministic() {
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(find_nth_prime_after(10, 1), 11);
        assert_eq!(find_nth_prime_after(10, 2), 13);
        assert_eq!(find_nth_prime_after(10, 3), 17);
        assert_eq!(find_nth_prime_after(10, 4), 19);

        let m0 = build_layer_multipliers(248_320, 3, 0, 42);
        let m1 = build_layer_multipliers(248_320, 3, 1, 42);
        assert_eq!(m0.len(), 3);
        assert!(m0.iter().all(|&m| m > 0 && m % 2 == 1));
        assert_ne!(m0, m1);

        // Verify exact consistency with independent computation.
        let half_bound = ((i64::MAX as u64) / 248_320) / 2;
        let expected_0 =
            (2 * (splitmix64(42u64.wrapping_add(SPLITMIX_GAMMA)) % half_bound) + 1) as i64;
        assert_eq!(m0[0], expected_0);
    }

    #[test]
    fn eos_reset_masks_prior_context_but_not_eos_itself() {
        let cfg = Qwen4Config::from_json_str(&tiny_ple_config_json(11, 2)).unwrap();
        let spec = PleHashSpec::from_config(&cfg.text, 1).unwrap();
        assert_eq!(spec.eos_token_id, 15);
        assert_eq!(spec.ngram_heads, 4);

        // Sequence `[3, 4, 15, 5, 6]`:
        // - token 2 (`15` == EOS) should still see shifted[1]=4, shifted[2]=3!
        // - token 3 (`5`) immediately follows EOS, so shifted[1]=15, shifted[2]=15 (reset!).
        // - token 4 (`6`) sees shifted[1]=5, shifted[2]=15 (reset before EOS!).
        let mut ctx_full = vec![spec.eos_token_id; spec.context_len()];
        let full = spec.hash_tokens(&[3, 4, 15, 5, 6], &mut ctx_full).unwrap();

        let mut ctx_fresh = vec![spec.eos_token_id; spec.context_len()];
        let fresh_after_eos = spec.hash_tokens(&[5, 6], &mut ctx_fresh).unwrap();

        // Tokens 3 and 4 after EOS must hash identically to a brand-new sequence `[5, 6]`.
        assert_eq!(&full[3 * 4..5 * 4], &fresh_after_eos[..]);

        // Meanwhile token 2 (`15`) MUST differ from a fresh `[15]` because it still sees `[3, 4]`.
        let mut ctx_eos_only = vec![spec.eos_token_id; spec.context_len()];
        let fresh_eos = spec.hash_tokens(&[15], &mut ctx_eos_only).unwrap();
        assert_ne!(&full[2 * 4..3 * 4], &fresh_eos[..]);

        // Step-by-step single-token hashing must match full-sequence hashing identically.
        let mut ctx_step = vec![spec.eos_token_id; spec.context_len()];
        let mut stepped = Vec::new();
        for &tok in &[3u32, 4, 15, 5, 6] {
            stepped.extend(spec.hash_tokens(&[tok], &mut ctx_step).unwrap());
        }
        assert_eq!(full, stepped);
        assert_eq!(ctx_full, ctx_step);
    }

    #[test]
    fn mmap_lookup_matches_across_sharded_per_head_and_single_flat() {
        let cfg = Qwen4Config::from_json_str(&tiny_ple_config_json(11, 2)).unwrap();
        let spec = PleHashSpec::from_config(&cfg.text, 1).unwrap();
        let head_dim = spec.ple_head_dim;
        let total_rows = spec.padded_vocab_size;

        // Build deterministic BF16 rows so all 3 physical layouts carry identical values.
        let mut expected_rows = vec![0.0f32; total_rows * head_dim];
        let mut bf16_bytes = Vec::with_capacity(total_rows * head_dim * 2);
        for r in 0..total_rows {
            for d in 0..head_dim {
                let val = ((r * 13 + d * 7) % 97) as f32 * 0.03125 - 1.5;
                let bits = f32_to_bf16_rne(val);
                expected_rows[r * head_dim + d] = crate::weights::bf16_to_f32(bits);
                bf16_bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let tokens = [3u32, 7, 15, 9, 11, 2];

        // 1. SingleFlat
        let dir_single = temp_dir("single");
        fs::write(dir_single.join("config.json"), tiny_ple_config_json(11, 1)).unwrap();
        write_safetensors(
            &dir_single.join("model.safetensors"),
            &[(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight",
                "BF16",
                vec![total_rows, head_dim],
                bf16_bytes.clone(),
            )],
        );
        let w_single = Qwen4Weights::open(&dir_single).unwrap();
        let t_single = w_single.open_ple_table(1).unwrap();
        assert_eq!(t_single.layout(), PleMmapLayout::SingleFlat);

        // 2. ShardedFlat (2 shards)
        let dir_sharded = temp_dir("sharded");
        fs::write(dir_sharded.join("config.json"), tiny_ple_config_json(11, 2)).unwrap();
        let half = total_rows / 2;
        let split_byte = half * head_dim * 2;
        write_safetensors(
            &dir_sharded.join("model.safetensors"),
            &[
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
                    "BF16",
                    vec![half, head_dim],
                    bf16_bytes[..split_byte].to_vec(),
                ),
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shards.1.weight",
                    "BF16",
                    vec![total_rows - half, head_dim],
                    bf16_bytes[split_byte..].to_vec(),
                ),
            ],
        );
        let w_sharded = Qwen4Weights::open(&dir_sharded).unwrap();
        let t_sharded = w_sharded.open_ple_table(1).unwrap();
        assert_eq!(
            t_sharded.layout(),
            PleMmapLayout::ShardedFlat { shard_count: 2 }
        );

        // 3. PerHead (4 heads)
        let dir_per_head = temp_dir("perhead");
        fs::write(
            dir_per_head.join("config.json"),
            tiny_ple_config_json(11, 2),
        )
        .unwrap();
        let mut head_entries = Vec::new();
        for h in 0..spec.ngram_heads {
            let start_row = spec.head_offsets[h] as usize;
            let count = spec.head_vocab_sizes[h] as usize;
            let b0 = start_row * head_dim * 2;
            let b1 = (start_row + count) * head_dim * 2;
            head_entries.push((
                format!(
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.{h}.weight"
                ),
                "BF16",
                vec![count, head_dim],
                bf16_bytes[b0..b1].to_vec(),
            ));
        }
        let head_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = head_entries
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_safetensors(&dir_per_head.join("model.safetensors"), &head_refs);
        let w_per_head = Qwen4Weights::open(&dir_per_head).unwrap();
        let t_per_head = w_per_head.open_ple_table(1).unwrap();
        assert_eq!(
            t_per_head.layout(),
            PleMmapLayout::PerHead {
                head_count: spec.ngram_heads
            }
        );

        let mut ctx = vec![spec.eos_token_id; spec.context_len()];
        let lookups = spec.hash_tokens(&tokens, &mut ctx).unwrap();

        let mut c_single = PleRowCache::new(t_single, 16);
        let mut c_sharded = PleRowCache::new(t_sharded, 16);
        let mut c_per_head = PleRowCache::new(t_per_head, 16);

        let e_single = c_single
            .gather_embeddings(tokens.len(), spec.ngram_heads, &lookups)
            .unwrap();
        let e_sharded = c_sharded
            .gather_embeddings(tokens.len(), spec.ngram_heads, &lookups)
            .unwrap();
        let e_per_head = c_per_head
            .gather_embeddings(tokens.len(), spec.ngram_heads, &lookups)
            .unwrap();

        assert_eq!(e_single, e_sharded);
        assert_eq!(e_single, e_per_head);

        // Repeat lookup exercises bounded LRU cache hits.
        let prev_hits = c_single.hits();
        let _ = c_single
            .gather_embeddings(tokens.len(), spec.ngram_heads, &lookups)
            .unwrap();
        assert!(c_single.hits() > prev_hits);

        let _ = fs::remove_dir_all(&dir_single);
        let _ = fs::remove_dir_all(&dir_sharded);
        let _ = fs::remove_dir_all(&dir_per_head);
    }

    #[test]
    fn cpu_prefill_vs_token_by_token_decode_and_state_codec() {
        let cfg = Qwen4Config::from_json_str(&tiny_ple_config_json(11, 2)).unwrap();
        let spec = PleHashSpec::from_config(&cfg.text, 1).unwrap();
        let hc_count = cfg.text.hc_count;
        let hidden_size = cfg.text.hidden_size;
        let hc_hidden = hc_count * hidden_size;
        let ple_embed_dim = cfg.text.ple_embed_dim;
        let kernel = cfg.text.ple_conv_kernel_size;

        let table = InMemoryPleTable::new(
            spec.padded_vocab_size,
            spec.ple_head_dim,
            det_vec(spec.padded_vocab_size * spec.ple_head_dim, 301, 0.4),
        )
        .unwrap();
        let weights = PleCpuWeights {
            hc_count,
            hidden_size,
            ple_embed_dim,
            ple_conv_kernel_size: kernel,
            ngram_size: cfg.text.ngram_size,
            rms_norm_eps: cfg.text.rms_norm_eps,
            key_proj: det_vec(hc_hidden * ple_embed_dim, 302, 0.15),
            value_proj: det_vec(hidden_size * ple_embed_dim, 303, 0.15),
            norm_key: det_vec(hc_hidden, 304, 0.2),
            norm_query: det_vec(hc_hidden, 305, 0.2),
            norm_conv: det_vec(hc_hidden, 306, 0.2),
            conv1d_weight: det_vec(hc_hidden * kernel, 307, 0.25),
        };

        // 13 tokens (> state_len = (4-1)*3 = 9) including an EOS reset in the middle.
        let tokens = [4u32, 9, 2, 11, 15, 3, 8, 12, 1, 6, 10, 5, 7];
        let hyper_in = det_vec(tokens.len() * hc_hidden, 308, 0.5);

        let mut cache_prefill = PleRowCache::new(table.clone(), 64);
        let mut state_prefill = PleState::new(cfg.text.ngram_size, kernel, hc_hidden, 15).unwrap();
        let out_prefill = ple_forward_cpu(
            &spec,
            &weights,
            &mut cache_prefill,
            &hyper_in,
            &tokens,
            &mut state_prefill,
        )
        .unwrap();

        let mut cache_decode = PleRowCache::new(table, 64);
        let mut state_decode = PleState::new(cfg.text.ngram_size, kernel, hc_hidden, 15).unwrap();
        let mut out_decode = Vec::with_capacity(out_prefill.len());
        let mut mid_snapshot = None;
        for (t, &tok) in tokens.iter().enumerate() {
            if t == 6 {
                mid_snapshot = Some(state_decode.snapshot());
            }
            let slice = &hyper_in[t * hc_hidden..(t + 1) * hc_hidden];
            let step = ple_forward_cpu(
                &spec,
                &weights,
                &mut cache_decode,
                slice,
                &[tok],
                &mut state_decode,
            )
            .unwrap();
            out_decode.extend_from_slice(&step);
        }

        assert!(
            max_abs_diff(&out_prefill, &out_decode) < 1e-5,
            "PLE prefill vs decode diff = {}",
            max_abs_diff(&out_prefill, &out_decode)
        );
        assert_eq!(state_prefill.token_context, state_decode.token_context);
        assert!(max_abs_diff(&state_prefill.conv_state, &state_decode.conv_state) < 1e-5);

        // Snapshot/restore and binary codec roundtrip.
        let encoded = state_prefill.to_bytes();
        let decoded = PleState::from_bytes(&encoded).unwrap();
        assert_eq!(state_prefill, decoded);
        assert!(PleState::from_bytes(&encoded[..10]).is_err());

        let snap = mid_snapshot.unwrap();
        state_decode.restore(&snap).unwrap();
        let mut branch_out = Vec::new();
        for (t, &tok) in tokens.iter().enumerate().skip(6) {
            let slice = &hyper_in[t * hc_hidden..(t + 1) * hc_hidden];
            branch_out.extend(
                ple_forward_cpu(
                    &spec,
                    &weights,
                    &mut cache_decode,
                    slice,
                    &[tok],
                    &mut state_decode,
                )
                .unwrap(),
            );
        }
        assert_eq!(branch_out, out_decode[6 * hc_hidden..]);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_ple_residual_prefill_and_decode() {
        use crate::hc::{
            buffer_from_f32, one_centered_norm_weights, read_buffer_f32, required_hc_kernels,
        };
        use crate::weights::bf16_to_f32;
        use metal::nn::{required_linear_kernels, Device, HardwareTier, WeightFormat};

        let probe = Device::open(&[]).expect("open metal device");
        let tier = HardwareTier::from_device(&probe);
        let mut kernels = required_hc_kernels();
        for k in required_linear_kernels(&[WeightFormat::Bf16], tier, false) {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let device = Device::open(&kernels).expect("open device with ple kernels");

        let tokens = 6;
        let hc_count = 4;
        let hidden_size = 64;
        let hc_hidden = hc_count * hidden_size;
        let ple_embed_dim = 64;
        let kernel = 4;
        let ngram_size = 3;

        let quant_bf16 = |vals: &[f32]| -> (Vec<f32>, Vec<u8>) {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            let mut rounded = Vec::with_capacity(vals.len());
            for &v in vals {
                let bits = f32_to_bf16_rne(v);
                bytes.extend_from_slice(&bits.to_le_bytes());
                rounded.push(bf16_to_f32(bits));
            }
            (rounded, bytes)
        };

        let hyper_in = det_vec(tokens * hc_hidden, 401, 0.5);
        // Use BF16-exact input embeddings so BF16 matmul activation conversion
        // does not introduce extra input rounding before RMSNorm amplification.
        let (ple_emb, _) = quant_bf16(&det_vec(tokens * ple_embed_dim, 402, 0.4));
        let (kp_f32, kp_bf16) = quant_bf16(&det_vec(hc_hidden * ple_embed_dim, 403, 0.12));
        let (vp_f32, vp_bf16) = quant_bf16(&det_vec(hidden_size * ple_embed_dim, 404, 0.12));
        let norm_key = det_vec(hc_hidden, 405, 0.2);
        let norm_query = det_vec(hc_hidden, 406, 0.2);
        let norm_conv = det_vec(hc_hidden, 407, 0.2);
        let conv_w = det_vec(hc_hidden * kernel, 408, 0.2);

        let cpu_w = PleCpuWeights {
            hc_count,
            hidden_size,
            ple_embed_dim,
            ple_conv_kernel_size: kernel,
            ngram_size,
            rms_norm_eps: 1e-6,
            key_proj: kp_f32,
            value_proj: vp_f32,
            norm_key: norm_key.clone(),
            norm_query: norm_query.clone(),
            norm_conv: norm_conv.clone(),
            conv1d_weight: conv_w.clone(),
        };
        let mut cpu_state = PleState::new(ngram_size, kernel, hc_hidden, 0).unwrap();
        let cpu_out =
            ple_residual_forward_cpu(&cpu_w, &hyper_in, &ple_emb, tokens, &mut cpu_state).unwrap();

        let gpu_w = PleGpuWeights {
            hc_count,
            hidden_size,
            ple_embed_dim,
            ple_conv_kernel_size: kernel,
            ngram_size,
            rms_norm_eps: 1e-6,
            key_proj: GpuLinearWeight::Bf16 {
                out_features: hc_hidden,
                in_features: ple_embed_dim,
                weight: device.buffer_from_bytes(&kp_bf16).unwrap(),
            },
            value_proj: GpuLinearWeight::Bf16 {
                out_features: hidden_size,
                in_features: ple_embed_dim,
                weight: device.buffer_from_bytes(&vp_bf16).unwrap(),
            },
            norm_key_one_centered: buffer_from_f32(&device, &one_centered_norm_weights(&norm_key))
                .unwrap(),
            norm_query_one_centered: buffer_from_f32(
                &device,
                &one_centered_norm_weights(&norm_query),
            )
            .unwrap(),
            norm_conv_one_centered: buffer_from_f32(
                &device,
                &one_centered_norm_weights(&norm_conv),
            )
            .unwrap(),
            conv1d_weight: buffer_from_f32(&device, &conv_w).unwrap(),
        };
        let scratch =
            PleGpuScratch::new(&device, tokens, hc_count, hidden_size, ple_embed_dim).unwrap();
        let hyper_buf = buffer_from_f32(&device, &hyper_in).unwrap();
        let emb_buf = buffer_from_f32(&device, &ple_emb).unwrap();
        let state_len = (kernel - 1) * ngram_size;
        let state_buf = buffer_from_f32(&device, &vec![0.0f32; state_len * hc_hidden]).unwrap();
        let out_buf = device.buffer(tokens * hc_hidden * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_ple_residual_gpu(
            &enc, &gpu_w, tokens, &hyper_buf, &emb_buf, &state_buf, &out_buf, &scratch,
        )
        .unwrap();
        enc.finish().unwrap();

        let gpu_out = read_buffer_f32(&out_buf, tokens * hc_hidden).unwrap();
        let gpu_state = read_buffer_f32(&state_buf, state_len * hc_hidden).unwrap();
        assert!(
            max_abs_diff(&gpu_out, &cpu_out) < 5e-3,
            "PLE GPU output diff = {}",
            max_abs_diff(&gpu_out, &cpu_out)
        );
        assert!(
            max_abs_diff(&gpu_state, &cpu_state.conv_state) < 5e-3,
            "PLE GPU conv_state diff = {}",
            max_abs_diff(&gpu_state, &cpu_state.conv_state)
        );
    }

    #[test]
    fn parallel_prefetch_deduplicates_misses_and_matches_sync_gather_bit_for_bit() {
        #[derive(Debug)]
        struct CountingTable {
            inner: InMemoryPleTable,
            reads: AtomicUsize,
        }
        impl PleTableSource for CountingTable {
            fn row_width(&self) -> usize {
                self.inner.row_width()
            }
            fn read_lookup_f32(
                &self,
                lookup: PleHeadLookup,
                dst: &mut [f32],
            ) -> Result<(), PleError> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.inner.read_lookup_f32(lookup, dst)
            }
        }

        let rows = det_vec(64 * 16, 888, 0.5);
        let table_a = InMemoryPleTable::new(64, 16, rows.clone()).unwrap();
        let table_b = CountingTable {
            inner: InMemoryPleTable::new(64, 16, rows).unwrap(),
            reads: AtomicUsize::new(0),
        };
        let mut sync_cache = PleRowCache::new(table_a, 8);
        let mut async_cache = PleRowCache::new(table_b, 8);

        // Include duplicate lookups `(0, 3)` and `(1, 12)` in the same batch.
        let lookups = vec![
            PleHeadLookup {
                head_idx: 0,
                local_row: 3,
                global_row: 3,
            },
            PleHeadLookup {
                head_idx: 1,
                local_row: 12,
                global_row: 12,
            },
            PleHeadLookup {
                head_idx: 0,
                local_row: 3,
                global_row: 3,
            },
            PleHeadLookup {
                head_idx: 1,
                local_row: 12,
                global_row: 12,
            },
        ];

        let sync_emb = sync_cache.gather_embeddings(2, 2, &lookups).unwrap();
        let ticket = async_cache.prefetch_embeddings(2, 2, &lookups).unwrap();
        let mut async_bytes = vec![0u8; sync_emb.len() * 4];
        async_cache
            .finish_prefetch_into_le_bytes(ticket, &mut async_bytes)
            .unwrap();
        let async_emb: Vec<f32> = async_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        assert_eq!(sync_emb, async_emb);
        // 4 lookups over 2 unique rows -> only 2 underlying reads!
        assert_eq!(async_cache.source().reads.load(Ordering::Acquire), 2);

        // Second pass hits the LRU with 0 additional underlying reads.
        let ticket2 = async_cache.prefetch_embeddings(2, 2, &lookups).unwrap();
        async_cache
            .finish_prefetch_into_le_bytes(ticket2, &mut async_bytes)
            .unwrap();
        assert_eq!(async_cache.source().reads.load(Ordering::Acquire), 2);
        assert_eq!(async_cache.hits(), 4);
    }
}
