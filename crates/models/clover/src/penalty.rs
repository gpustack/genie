#![forbid(unsafe_code)]

//! Committed-response-only penalties and linear stop/think-end ramps for Clover.
//!
//! Mirrors upstream `sampling_clover_moe.py` verbatim:
//! 1. Only committed response tokens are counted (prompt tokens, uncommitted
//!    block slots, and rejected speculative drafts are never recorded).
//! 2. Applied in exact upstream FP32 order before temperature scaling/sampling
//!    or greedy argmax (`T = 0` and `T > 0`):
//!    1. `frequency_penalty`: `logits[id] -= count * frequency_penalty`
//!    2. `presence_penalty`: `logits[id] -= presence_penalty` for `count > 0`
//!    3. `repetition_penalty`: `if v < 0 { v * rep } else { v / rep }` for `count > 0`
//!    4. `dllm_length_penalty`: linear ramp over `[start, start + window]` on `stop_token_ids`
//!    5. `dllm_think_end_bias`: linear ramp over `[start, start + window]` on
//!       `dllm_think_end_token_id`, suppressed once committed, visible in block,
//!       or when `thinking_enabled == false`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::config::{CloverConfigError, CloverGenerationConfig, CloverMoeConfig};

static NEXT_PENALTY_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Validated penalty configuration for one Clover request.
#[derive(Debug, Clone, PartialEq)]
pub struct CloverPenaltyParams {
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub dllm_length_penalty: f32,
    pub dllm_length_penalty_start: usize,
    pub dllm_length_penalty_window: usize,
    pub dllm_think_end_bias: f32,
    pub dllm_think_end_start: usize,
    pub dllm_think_end_window: usize,
    pub dllm_think_end_token_id: Option<u32>,
    pub thinking_enabled: bool,
    pub stop_token_ids: Vec<u32>,
}

impl Default for CloverPenaltyParams {
    fn default() -> Self {
        Self {
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            dllm_length_penalty: 0.0,
            dllm_length_penalty_start: 8192,
            dllm_length_penalty_window: 8192,
            dllm_think_end_bias: 0.0,
            dllm_think_end_start: 4096,
            dllm_think_end_window: 4096,
            dllm_think_end_token_id: None,
            thinking_enabled: true,
            stop_token_ids: Vec::new(),
        }
    }
}

impl CloverPenaltyParams {
    /// Build validated [`CloverPenaltyParams`] from [`CloverGenerationConfig`] and [`CloverMoeConfig`].
    pub fn from_generation_config(
        gen: &CloverGenerationConfig,
        model_cfg: &CloverMoeConfig,
        thinking_enabled: bool,
    ) -> Result<Self, CloverConfigError> {
        let mut stop_ids = Vec::new();
        for &id in model_cfg
            .eos_token_ids
            .iter()
            .chain(gen.eos_token_ids.iter())
            .chain(gen.stop_token_ids.iter())
        {
            if (id as usize) < model_cfg.vocab_size && !stop_ids.contains(&id) {
                stop_ids.push(id);
            }
        }
        stop_ids.sort_unstable();

        let params = Self {
            presence_penalty: gen.presence_penalty,
            frequency_penalty: gen.frequency_penalty,
            repetition_penalty: gen.repetition_penalty,
            dllm_length_penalty: gen.dllm_length_penalty,
            dllm_length_penalty_start: gen.dllm_length_penalty_start,
            dllm_length_penalty_window: gen.dllm_length_penalty_window,
            dllm_think_end_bias: gen.dllm_think_end_bias,
            dllm_think_end_start: gen.dllm_think_end_start,
            dllm_think_end_window: gen.dllm_think_end_window,
            dllm_think_end_token_id: gen.dllm_think_end_token_id,
            thinking_enabled,
            stop_token_ids: stop_ids,
        };
        params.validate(model_cfg.vocab_size)?;
        Ok(params)
    }

    /// Replace `stop_token_ids` (sorted and deduplicated).
    pub fn with_stop_token_ids(mut self, mut stop_token_ids: Vec<u32>) -> Self {
        stop_token_ids.sort_unstable();
        stop_token_ids.dedup();
        self.stop_token_ids = stop_token_ids;
        self
    }

    /// Whether any token-count-dependent or positional penalty is active.
    pub fn is_active(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || self.repetition_penalty != 1.0
            || self.dllm_length_penalty != 0.0
            || (self.dllm_think_end_bias != 0.0 && self.thinking_enabled)
    }

    /// Validate penalty bounds against `vocab_size`.
    pub fn validate(&self, vocab_size: usize) -> Result<(), CloverConfigError> {
        if vocab_size == 0 {
            return Err(CloverConfigError::Invalid {
                field: "vocab_size".to_owned(),
                reason: "must be non-zero".to_owned(),
            });
        }
        if !self.presence_penalty.is_finite() || !(-2.0..=2.0).contains(&self.presence_penalty) {
            return Err(CloverConfigError::Invalid {
                field: "presence_penalty".to_owned(),
                reason: format!(
                    "expected finite presence_penalty in [-2.0, 2.0], got {}",
                    self.presence_penalty
                ),
            });
        }
        if !self.frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&self.frequency_penalty) {
            return Err(CloverConfigError::Invalid {
                field: "frequency_penalty".to_owned(),
                reason: format!(
                    "expected finite frequency_penalty in [-2.0, 2.0], got {}",
                    self.frequency_penalty
                ),
            });
        }
        if !self.repetition_penalty.is_finite()
            || self.repetition_penalty <= 0.0
            || self.repetition_penalty > 2.0
        {
            return Err(CloverConfigError::Invalid {
                field: "repetition_penalty".to_owned(),
                reason: format!(
                    "expected finite repetition_penalty in (0.0, 2.0], got {}",
                    self.repetition_penalty
                ),
            });
        }
        if !self.dllm_length_penalty.is_finite() || self.dllm_length_penalty < 0.0 {
            return Err(CloverConfigError::Invalid {
                field: "dllm_length_penalty".to_owned(),
                reason: format!(
                    "expected finite non-negative dllm_length_penalty, got {}",
                    self.dllm_length_penalty
                ),
            });
        }
        if self.dllm_length_penalty_window == 0 {
            return Err(CloverConfigError::Invalid {
                field: "dllm_length_penalty_window".to_owned(),
                reason: "window must be >= 1".to_owned(),
            });
        }
        if !self.dllm_think_end_bias.is_finite() || self.dllm_think_end_bias < 0.0 {
            return Err(CloverConfigError::Invalid {
                field: "dllm_think_end_bias".to_owned(),
                reason: format!(
                    "expected finite non-negative dllm_think_end_bias, got {}",
                    self.dllm_think_end_bias
                ),
            });
        }
        if self.dllm_think_end_window == 0 {
            return Err(CloverConfigError::Invalid {
                field: "dllm_think_end_window".to_owned(),
                reason: "window must be >= 1".to_owned(),
            });
        }
        if let Some(close_id) = self.dllm_think_end_token_id {
            if (close_id as usize) >= vocab_size {
                return Err(CloverConfigError::Invalid {
                    field: "dllm_think_end_token_id".to_owned(),
                    reason: format!("token id {close_id} >= vocab_size {vocab_size}"),
                });
            }
        } else if self.dllm_think_end_bias > 0.0 {
            return Err(CloverConfigError::Invalid {
                field: "dllm_think_end_token_id".to_owned(),
                reason: "dllm_think_end_bias > 0 requires dllm_think_end_token_id".to_owned(),
            });
        }
        for &stop_id in &self.stop_token_ids {
            if (stop_id as usize) >= vocab_size {
                return Err(CloverConfigError::Invalid {
                    field: "stop_token_ids".to_owned(),
                    reason: format!("stop token id {stop_id} >= vocab_size {vocab_size}"),
                });
            }
        }
        Ok(())
    }
}

/// Per-request response-only penalty state with snapshot/rollback support.
#[derive(Debug)]
pub struct CloverPenaltyState {
    params: CloverPenaltyParams,
    vocab_size: usize,
    committed_len: usize,
    counts: BTreeMap<u32, u32>,
    think_end_committed: bool,
    instance_id: u64,
    dirty_token_ids: Vec<u32>,
    full_counts_sync_needed: bool,
}

impl Clone for CloverPenaltyState {
    fn clone(&self) -> Self {
        Self {
            params: self.params.clone(),
            vocab_size: self.vocab_size,
            committed_len: self.committed_len,
            counts: self.counts.clone(),
            think_end_committed: self.think_end_committed,
            instance_id: NEXT_PENALTY_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            dirty_token_ids: Vec::new(),
            full_counts_sync_needed: true,
        }
    }
}

impl PartialEq for CloverPenaltyState {
    fn eq(&self, other: &Self) -> bool {
        self.params == other.params
            && self.vocab_size == other.vocab_size
            && self.committed_len == other.committed_len
            && self.counts == other.counts
            && self.think_end_committed == other.think_end_committed
    }
}

impl CloverPenaltyState {
    /// Construct a fresh response penalty state for `vocab_size`.
    pub fn new(params: CloverPenaltyParams, vocab_size: usize) -> Result<Self, CloverConfigError> {
        params.validate(vocab_size)?;
        Ok(Self {
            params,
            vocab_size,
            committed_len: 0,
            counts: BTreeMap::new(),
            think_end_committed: false,
            instance_id: NEXT_PENALTY_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            dirty_token_ids: Vec::new(),
            full_counts_sync_needed: true,
        })
    }

    /// Penalty parameters bound to this request state.
    pub const fn params(&self) -> &CloverPenaltyParams {
        &self.params
    }

    /// Model vocabulary size.
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Number of committed response tokens recorded so far (never includes prompt
    /// tokens or uncommitted/rejected drafts).
    pub const fn committed_len(&self) -> usize {
        self.committed_len
    }

    /// Committed response count for `token_id`.
    pub fn token_count(&self, token_id: u32) -> u32 {
        self.counts.get(&token_id).copied().unwrap_or(0)
    }

    /// Whether `dllm_think_end_token_id` has already been committed.
    pub const fn has_committed_think_end(&self) -> bool {
        self.think_end_committed
    }

    /// Capture an isolated snapshot before speculative verification/drafting.
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    /// Roll back to a previously captured snapshot on speculative rejection.
    pub fn restore(&mut self, snapshot: Self) {
        *self = snapshot;
    }

    /// Record one committed response token (updates length, seen count, and
    /// `</think>` commit tracking).
    pub fn record_committed(&mut self, token_id: u32) {
        self.committed_len = self.committed_len.saturating_add(1);
        if (token_id as usize) < self.vocab_size {
            if self.params.dllm_think_end_token_id == Some(token_id) {
                self.think_end_committed = true;
            }
            if self.params.is_active() {
                let entry = self.counts.entry(token_id).or_insert(0);
                *entry = entry.saturating_add(1);
                if !self.full_counts_sync_needed {
                    const MAX_DIRTY_TRACKED: usize = 8192;
                    if self.dirty_token_ids.len() >= MAX_DIRTY_TRACKED {
                        self.dirty_token_ids.clear();
                        self.full_counts_sync_needed = true;
                    } else {
                        self.dirty_token_ids.push(token_id);
                    }
                }
            }
        }
    }

    /// Iterate committed `(token_id, count)` pairs without allocating a dense vocab vector.
    pub fn iter_counts(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.counts.iter().map(|(&id, &count)| (id, count))
    }

    pub(crate) const fn instance_id(&self) -> u64 {
        self.instance_id
    }

    pub(crate) const fn needs_full_counts_sync(&self) -> bool {
        self.full_counts_sync_needed
    }

    pub(crate) fn take_dirty_counts_into(&mut self, out: &mut Vec<(u32, u32)>) {
        out.clear();
        if self.dirty_token_ids.is_empty() {
            return;
        }
        self.dirty_token_ids.sort_unstable();
        self.dirty_token_ids.dedup();
        for &tok_id in &self.dirty_token_ids {
            out.push((tok_id, self.token_count(tok_id)));
        }
        self.dirty_token_ids.clear();
    }

    pub(crate) fn mark_counts_synced(&mut self) {
        self.dirty_token_ids.clear();
        self.full_counts_sync_needed = false;
    }

    /// Record a slice of committed response tokens in order.
    pub fn record_committed_slice(&mut self, token_ids: &[u32]) {
        for &tok in token_ids {
            self.record_committed(tok);
        }
    }

    /// Linear ramp helper matching `((pos - start) / window).clamp(0, 1) * strength`.
    #[inline]
    pub fn ramp_value(
        committed_len: usize,
        position_offset: usize,
        start: usize,
        window: usize,
        strength: f32,
    ) -> f32 {
        let pos = committed_len
            .saturating_add(1)
            .saturating_add(position_offset) as f32;
        ((pos - (start as f32)) / (window as f32)).clamp(0.0, 1.0) * strength
    }

    /// Mutate one `[vocab_size]` FP32 logit row in exact upstream `sampling_clover_moe.py` order.
    pub fn apply_to_row(
        &self,
        logits: &mut [f32],
        position_offset: usize,
        visible_think_end: bool,
    ) -> Result<(), CloverConfigError> {
        if logits.len() != self.vocab_size {
            return Err(CloverConfigError::Invalid {
                field: "logits".to_owned(),
                reason: format!(
                    "expected row length {}, got {}",
                    self.vocab_size,
                    logits.len()
                ),
            });
        }
        if !self.params.is_active() {
            return Ok(());
        }

        // 1. frequency_penalty: logits -= counts.float() * frequency_penalty
        if self.params.frequency_penalty != 0.0 {
            for (&token_id, &count) in &self.counts {
                if count > 0 {
                    logits[token_id as usize] -= (count as f32) * self.params.frequency_penalty;
                }
            }
        }

        // 2. presence_penalty: logits -= seen * presence_penalty
        if self.params.presence_penalty != 0.0 {
            for (&token_id, &count) in &self.counts {
                if count > 0 {
                    logits[token_id as usize] -= self.params.presence_penalty;
                }
            }
        }

        // 3. repetition_penalty: divide positive logits, multiply negative logits
        if self.params.repetition_penalty != 1.0 {
            let rep = self.params.repetition_penalty;
            for (&token_id, &count) in &self.counts {
                if count > 0 {
                    let v = logits[token_id as usize];
                    logits[token_id as usize] = if v < 0.0 { v * rep } else { v / rep };
                }
            }
        }

        // 4. dllm_length_penalty: linear ramp over [start, start + window]
        if self.params.dllm_length_penalty != 0.0 && !self.params.stop_token_ids.is_empty() {
            let ramp = Self::ramp_value(
                self.committed_len,
                position_offset,
                self.params.dllm_length_penalty_start,
                self.params.dllm_length_penalty_window,
                self.params.dllm_length_penalty,
            );
            for &stop_id in &self.params.stop_token_ids {
                logits[stop_id as usize] += ramp;
            }
        }

        // 5. dllm_think_end_bias: suppressed once committed, visible in block, or thinking disabled
        if self.params.dllm_think_end_bias != 0.0
            && self.params.thinking_enabled
            && !self.think_end_committed
            && !visible_think_end
        {
            if let Some(close_id) = self.params.dllm_think_end_token_id {
                let ramp = Self::ramp_value(
                    self.committed_len,
                    position_offset,
                    self.params.dllm_think_end_start,
                    self.params.dllm_think_end_window,
                    self.params.dllm_think_end_bias,
                );
                logits[close_id as usize] += ramp;
            }
        }

        Ok(())
    }

    /// Mutate `[block_len, vocab_size]` flattened FP32 logits before sampling or greedy argmax.
    pub fn apply_to_block(
        &self,
        logits: &mut [f32],
        block_tokens: Option<&[u32]>,
        mask_token_id: u32,
    ) -> Result<(), CloverConfigError> {
        if logits.is_empty() || !logits.len().is_multiple_of(self.vocab_size) {
            return Err(CloverConfigError::Invalid {
                field: "logits".to_owned(),
                reason: format!(
                    "flattened logits length {} must be a positive multiple of vocab_size {}",
                    logits.len(),
                    self.vocab_size
                ),
            });
        }
        if !self.params.is_active() {
            return Ok(());
        }
        let visible_think_end = block_tokens.is_some_and(|blk| {
            self.params
                .dllm_think_end_token_id
                .is_some_and(|close| blk.iter().any(|&tok| tok != mask_token_id && tok == close))
        });
        for (pos_offset, row) in logits.chunks_exact_mut(self.vocab_size).enumerate() {
            self.apply_to_row(row, pos_offset, visible_think_end)?;
        }
        Ok(())
    }

    /// Convenience wrapper for single-step AR (`width = 1`, `position_offset = 0`).
    pub fn apply_to_logits(&self, logits: &mut [f32]) -> Result<(), CloverConfigError> {
        self.apply_to_row(logits, 0, false)
    }

    /// Materialize a dense `[vocab_size]` `u32` token count vector for GPU penalty kernels.
    pub fn counts_snapshot_for_gpu(&self) -> Vec<u32> {
        let mut dense = vec![0u32; self.vocab_size];
        for (&token_id, &count) in &self.counts {
            if let Some(slot) = dense.get_mut(token_id as usize) {
                *slot = count;
            }
        }
        dense
    }

    /// Deterministic FP32 greedy argmax (equivalent to `T = 0` after penalty application).
    pub fn greedy_argmax(logits: &[f32]) -> Option<u32> {
        let mut best_idx: Option<usize> = None;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if val.is_nan() {
                continue;
            }
            if best_idx.is_none() || val > best_val {
                best_val = val;
                best_idx = Some(idx);
            }
        }
        best_idx.and_then(|idx| u32::try_from(idx).ok())
    }
}
