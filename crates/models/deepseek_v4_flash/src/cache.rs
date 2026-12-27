#![forbid(unsafe_code)]

//! Demand-paged per-session GPU KV / Indexer / SWA state and exact prefix-cache
//! snapshot/restore codec for `DeepSeek-V4.1-Flash`.
//!
//! Variable-length compressed KV and DSA indexer key buffers are backed by
//! [`metal::kv_pool::PagedArenaBuffer`] so virtual reservations up to `131K`
//! fault physical pages only on demand.
//!
//! Snapshots capture every piece of state needed for `100.0%` greedy parity at
//! arbitrary depths — including `pos % 2 == 1` (odd `ratio = 2` compressor carry)
//! and `pos % 8 == 3` (partial `L20` candidate block) — plus a versioned binary
//! codec (`to_bytes` / `from_bytes`) ready for `T8`'s `ColdTier`.

use std::fmt;
use std::mem::size_of;

use metal::kv_pool::PagedArenaBuffer;
use metal::nn::loop_ops::encode_copy_f32;
use metal::nn::{Buffer, Device, Encoder, GpuError};

use crate::config::DeepSeekV4FlashConfig;
use crate::engram::ENGRAM_DEAD_TOKEN;

/// Default extra SWA ring slots beyond `sliding_window` so in-flight chunked
/// prefill up to `DEFAULT_SWA_CHUNK_HEADROOM` tokens never aliases live SWA slots.
pub const DEFAULT_SWA_CHUNK_HEADROOM: usize = 128;

const SNAPSHOT_MAGIC: [u8; 8] = *b"DSV4SNAP";
const SNAPSHOT_VERSION_V1: u32 = 1;
const SNAPSHOT_VERSION_V2: u32 = 2;

/// Errors returned while allocating, updating, snapshotting, or restoring session state.
#[derive(Debug)]
pub enum DeepSeekV4CacheError {
    Gpu(GpuError),
    ContextExceeded {
        requested_end: usize,
        max_context: usize,
    },
    SnapshotMismatch(String),
    CorruptSnapshot(String),
}

impl From<GpuError> for DeepSeekV4CacheError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

impl fmt::Display for DeepSeekV4CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gpu(err) => fmt::Display::fmt(err, f),
            Self::ContextExceeded {
                requested_end,
                max_context,
            } => write!(
                f,
                "sequence length {requested_end} exceeds state max_context ({max_context})"
            ),
            Self::SnapshotMismatch(msg) => write!(f, "prefix snapshot mismatch: {msg}"),
            Self::CorruptSnapshot(msg) => write!(f, "corrupt prefix snapshot: {msg}"),
        }
    }
}

impl std::error::Error for DeepSeekV4CacheError {}

/// Demand-paged compressed KV + indexer key storage + odd-token carry state for
/// one `kv_source_layer` (`L2, L8, L14, L20`).
pub struct CompressedSourceState {
    pub layer_idx: usize,
    pub ratio: usize,
    pub max_comp_slots: usize,
    /// Demand-paged FP16 `[max_comp_slots, head_dim]` post-YaRN-RoPE compressed KV.
    pub comp_kv: PagedArenaBuffer,
    /// Demand-paged FP16 `[max_comp_slots, idx_key_len]` post-YaRN-RoPE indexer keys.
    pub ik_cache: PagedArenaBuffer,
    /// FP32 `[head_dim]` odd-token carry-over KV latent (present only when `ratio > 1`).
    pub carry_kv: Option<Buffer>,
    /// FP32 `[head_dim]` odd-token carry-over gate logit (present only when `ratio > 1`).
    pub carry_score: Option<Buffer>,
    /// Whether `carry_kv`/`carry_score` currently hold an unpaired odd token.
    pub has_carry: bool,
    /// Number of committed compressed rows currently stored in `comp_kv` & `ik_cache`.
    pub comp_len: usize,
}

/// Per-layer verify rollback staging for one `ratio > 1` compressed KV source
/// layer (`L2, L8, L14`).
///
/// Because `ForwardScratch::comp_raw` and `comp_gate_logits` are shared across
/// compressed layers, saving each `ratio > 1` layer's pre-verify carry and its
/// verify-batch rows (`<= max_verify_tokens`, typically `6`) inside the verify
/// command buffer lets [`DeepSeekV4FlashState::encode_rollback_verify_to`]
/// restore exact GPU `(carry_kv, carry_score)` for any committed count
/// `0 <= committed_count <= verify_tokens` with zero CPU readback.
pub(crate) struct VerifyLayerRollback {
    pub layer_idx: usize,
    pub saved_carry_kv: Buffer,
    pub saved_carry_score: Buffer,
    pub verify_comp_raw: Buffer,
    pub verify_comp_gate: Buffer,
}

struct VerifyRollbackState {
    max_verify_tokens: usize,
    armed: bool,
    active: bool,
    seq_before: usize,
    verify_tokens: usize,
    engram_history_before: Vec<i32>,
    layers: Vec<VerifyLayerRollback>,
}

/// Complete per-sequence mutable GPU/host state for `DeepSeek-V4.1-Flash`.
pub struct DeepSeekV4FlashState {
    max_context_tokens: usize,
    num_layers: usize,
    head_dim: usize,
    idx_key_len: usize,
    sliding_window: usize,
    swa_ring_capacity: usize,
    swa_max_chunk_tokens: usize,
    candidate_source_layer: Option<usize>,
    candidate_block_size: usize,
    engram_history_cap: usize,

    seq_len: usize,
    /// Per-layer FP16 `[swa_ring_capacity, head_dim]` raw SWA ring (`K == V`).
    pub(crate) swa_kv: Vec<Buffer>,
    /// Compressed source state indexed by layer (`Some` only on `kv_source_layers`).
    pub(crate) comp_sources: Vec<Option<CompressedSourceState>>,
    /// Most recent `<= max_ngram - 1` committed token IDs for Engram hashing.
    engram_history: Vec<i32>,
    /// Lazily allocated speculative verify rollback checkpoint for `ratio > 1` layers.
    verify_rollback: Option<VerifyRollbackState>,
}

impl DeepSeekV4FlashState {
    /// Allocate demand-paged session state for up to `max_context_tokens`.
    pub fn allocate(
        device: &Device,
        config: &DeepSeekV4FlashConfig,
        max_context_tokens: usize,
        swa_chunk_headroom: usize,
    ) -> Result<Self, DeepSeekV4CacheError> {
        let max_ctx = max_context_tokens.clamp(1, config.max_context_length);
        let headroom = swa_chunk_headroom.max(1);
        let swa_ring_capacity = config.sliding_window + headroom;
        let swa_bytes = swa_ring_capacity * config.head_dim * size_of::<u16>();

        let mut swa_kv = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            let mut buf = device.buffer(swa_bytes)?;
            buf.zero();
            swa_kv.push(buf);
        }

        let mut comp_sources = Vec::with_capacity(config.num_layers);
        for il in 0..config.num_layers {
            if config.kv_src_for_layer[il] == Some(il) {
                let ratio = config.compress_ratios[il].max(1);
                let max_comp_slots = max_ctx.div_ceil(ratio).max(1);
                let comp_kv = PagedArenaBuffer::new(
                    device,
                    max_comp_slots,
                    config.head_dim * size_of::<u16>(),
                )?;
                let ik_cache = PagedArenaBuffer::new(
                    device,
                    max_comp_slots,
                    config.indexer.key_length * size_of::<u16>(),
                )?;
                let (carry_kv, carry_score) = if ratio > 1 {
                    let mut ckv = device.buffer(config.head_dim * size_of::<f32>())?;
                    let mut csc = device.buffer(config.head_dim * size_of::<f32>())?;
                    ckv.zero();
                    csc.zero();
                    (Some(ckv), Some(csc))
                } else {
                    (None, None)
                };
                comp_sources.push(Some(CompressedSourceState {
                    layer_idx: il,
                    ratio,
                    max_comp_slots,
                    comp_kv,
                    ik_cache,
                    carry_kv,
                    carry_score,
                    has_carry: false,
                    comp_len: 0,
                }));
            } else {
                comp_sources.push(None);
            }
        }

        let engram_history_cap = config
            .engram
            .as_ref()
            .map_or(0, |e| e.ngram_size.saturating_sub(1));

        Ok(Self {
            max_context_tokens: max_ctx,
            num_layers: config.num_layers,
            head_dim: config.head_dim,
            idx_key_len: config.indexer.key_length,
            sliding_window: config.sliding_window,
            swa_ring_capacity,
            swa_max_chunk_tokens: headroom,
            candidate_source_layer: config.indexer.candidate_source_layer,
            candidate_block_size: config.indexer.candidate_block_size,
            engram_history_cap,
            seq_len: 0,
            swa_kv,
            comp_sources,
            engram_history: Vec::with_capacity(engram_history_cap),
            verify_rollback: None,
        })
    }

    /// Arm speculative verify rollback capture on this state for batches of up to
    /// `max_verify_tokens` (`<= swa_max_chunk_tokens`, typically `block_size + 1 = 6`).
    ///
    /// Lazily allocates `72 KiB` per lane (plus `12 KiB` pre-verify carry staging)
    /// across `ratio > 1` compressed source layers (`L2, L8, L14`).
    pub fn arm_verify_rollback(
        &mut self,
        device: &Device,
        max_verify_tokens: usize,
    ) -> Result<(), DeepSeekV4CacheError> {
        let cap = max_verify_tokens.max(1);
        if cap > self.swa_max_chunk_tokens {
            return Err(DeepSeekV4CacheError::SnapshotMismatch(format!(
                "verify rollback max_verify_tokens ({cap}) exceeds swa_max_chunk_tokens ({})",
                self.swa_max_chunk_tokens
            )));
        }
        let needs_alloc = self
            .verify_rollback
            .as_ref()
            .is_none_or(|rb| rb.max_verify_tokens < cap);
        if needs_alloc {
            let row_bytes = self.head_dim * size_of::<f32>();
            let batch_bytes = cap * row_bytes;
            let mut layers = Vec::new();
            for src in self.comp_sources.iter().flatten() {
                if src.ratio > 1 {
                    let mut saved_carry_kv = device.buffer(row_bytes)?;
                    let mut saved_carry_score = device.buffer(row_bytes)?;
                    let mut verify_comp_raw = device.buffer(batch_bytes)?;
                    let mut verify_comp_gate = device.buffer(batch_bytes)?;
                    saved_carry_kv.zero();
                    saved_carry_score.zero();
                    verify_comp_raw.zero();
                    verify_comp_gate.zero();
                    layers.push(VerifyLayerRollback {
                        layer_idx: src.layer_idx,
                        saved_carry_kv,
                        saved_carry_score,
                        verify_comp_raw,
                        verify_comp_gate,
                    });
                }
            }
            self.verify_rollback = Some(VerifyRollbackState {
                max_verify_tokens: cap,
                armed: true,
                active: false,
                seq_before: 0,
                verify_tokens: 0,
                engram_history_before: Vec::with_capacity(self.engram_history_cap),
                layers,
            });
        } else if let Some(rb) = self.verify_rollback.as_mut() {
            rb.armed = true;
            rb.active = false;
        }
        Ok(())
    }

    /// Disarm speculative verify rollback capture on this state (retaining any
    /// allocated staging buffers for cheap re-arming).
    pub fn disarm_verify_rollback(&mut self) {
        if let Some(rb) = self.verify_rollback.as_mut() {
            rb.armed = false;
            rb.active = false;
        }
    }

    /// Whether verify rollback capture is currently armed for the next forward pass.
    pub fn is_verify_rollback_armed(&self) -> bool {
        self.verify_rollback.as_ref().is_some_and(|rb| rb.armed)
    }

    /// Record pre-verify host metadata when a verify forward begins.
    ///
    /// Returns `Ok(true)` when verify capture is armed and active for this step.
    pub(crate) fn begin_verify_capture(
        &mut self,
        verify_tokens: usize,
    ) -> Result<bool, DeepSeekV4CacheError> {
        let Some(rb) = self.verify_rollback.as_mut() else {
            return Ok(false);
        };
        if !rb.armed {
            rb.active = false;
            return Ok(false);
        }
        if verify_tokens == 0 || verify_tokens > rb.max_verify_tokens {
            return Err(DeepSeekV4CacheError::SnapshotMismatch(format!(
                "verify batch length ({verify_tokens}) exceeds armed rollback capacity ({})",
                rb.max_verify_tokens
            )));
        }
        rb.seq_before = self.seq_len;
        rb.verify_tokens = verify_tokens;
        rb.engram_history_before.clear();
        rb.engram_history_before
            .extend_from_slice(&self.engram_history);
        rb.active = true;
        Ok(true)
    }

    /// Clear any active verify capture flag without rolling back (e.g. if a forward fails).
    pub(crate) fn clear_active_verify_capture(&mut self) {
        if let Some(rb) = self.verify_rollback.as_mut() {
            rb.active = false;
        }
    }

    /// Look up the armed verify rollback staging buffers for `layer_idx`.
    pub(crate) fn verify_layer_rollback(&self, layer_idx: usize) -> Option<&VerifyLayerRollback> {
        let rb = self.verify_rollback.as_ref()?;
        if !rb.active {
            return None;
        }
        rb.layers.iter().find(|l| l.layer_idx == layer_idx)
    }

    /// Encode GPU rollback of the most recent armed verify forward down to
    /// `committed_count` (`0 <= committed_count <= verify_tokens`) committed tokens.
    ///
    /// Handles partial speculative acceptance (`a + 1`) as well as intra-block
    /// early termination (EOS, stop string, `max_tokens`, context limit, or
    /// `ThinkingStepOutcome::TriggerClose`). Restores `seq_len`, `comp_len`,
    /// `has_carry`, `engram_history`, and exact GPU `(carry_kv, carry_score)`
    /// across all `ratio > 1` compressed source layers inside the caller's
    /// command buffer (zero extra GPU submit).
    pub fn encode_rollback_verify_to(
        &mut self,
        enc: &Encoder<'_>,
        committed_count: usize,
        committed_tokens: &[u32],
    ) -> Result<(), DeepSeekV4CacheError> {
        let rb = self.verify_rollback.as_mut().ok_or_else(|| {
            DeepSeekV4CacheError::SnapshotMismatch(
                "rollback_verify_to called without armed verify rollback".to_owned(),
            )
        })?;
        if !rb.active {
            return Err(DeepSeekV4CacheError::SnapshotMismatch(
                "rollback_verify_to called with no active verify forward".to_owned(),
            ));
        }
        if committed_count > rb.verify_tokens {
            return Err(DeepSeekV4CacheError::SnapshotMismatch(format!(
                "committed_count ({committed_count}) exceeds verify_tokens ({})",
                rb.verify_tokens
            )));
        }
        if committed_tokens.len() != committed_count {
            return Err(DeepSeekV4CacheError::SnapshotMismatch(format!(
                "committed_tokens len ({}) != committed_count ({committed_count})",
                committed_tokens.len()
            )));
        }

        let seq_before = rb.seq_before;
        let verify_tokens = rb.verify_tokens;
        let expected_seq_now = seq_before + verify_tokens;
        if self.seq_len != expected_seq_now {
            return Err(DeepSeekV4CacheError::SnapshotMismatch(format!(
                "state seq_len ({}) != expected post-verify seq_len ({expected_seq_now})",
                self.seq_len
            )));
        }

        if committed_count == verify_tokens {
            rb.active = false;
            return Ok(());
        }

        let new_seq = seq_before + committed_count;
        self.seq_len = new_seq;
        self.engram_history.clear();
        self.engram_history
            .extend_from_slice(&rb.engram_history_before);
        if self.engram_history_cap > 0 && !committed_tokens.is_empty() {
            push_engram_history_u32(
                &mut self.engram_history,
                self.engram_history_cap,
                committed_tokens,
            );
        }

        let hd = self.head_dim;
        let row_bytes = hd * size_of::<f32>();
        for src in self.comp_sources.iter_mut().flatten() {
            src.comp_len = new_seq / src.ratio;
            src.has_carry = src.ratio > 1 && !new_seq.is_multiple_of(src.ratio);
            if src.ratio > 1 && src.has_carry {
                let rb_layer = rb
                    .layers
                    .iter()
                    .find(|l| l.layer_idx == src.layer_idx)
                    .ok_or_else(|| {
                        DeepSeekV4CacheError::SnapshotMismatch(format!(
                            "missing verify rollback buffer for layer {}",
                            src.layer_idx
                        ))
                    })?;
                let carry_kv = src.carry_kv.as_ref().ok_or_else(|| {
                    DeepSeekV4CacheError::SnapshotMismatch(format!(
                        "missing carry_kv on ratio={} layer {}",
                        src.ratio, src.layer_idx
                    ))
                })?;
                let carry_score = src.carry_score.as_ref().ok_or_else(|| {
                    DeepSeekV4CacheError::SnapshotMismatch(format!(
                        "missing carry_score on ratio={} layer {}",
                        src.ratio, src.layer_idx
                    ))
                })?;
                if committed_count == 0 {
                    encode_copy_f32(enc, &rb_layer.saved_carry_kv, carry_kv, hd)?;
                    encode_copy_f32(enc, &rb_layer.saved_carry_score, carry_score, hd)?;
                } else {
                    let row_idx = committed_count - 1;
                    let src_raw = rb_layer
                        .verify_comp_raw
                        .byte_slice(row_idx * row_bytes, row_bytes)?;
                    let src_gate = rb_layer
                        .verify_comp_gate
                        .byte_slice(row_idx * row_bytes, row_bytes)?;
                    encode_copy_f32(enc, &src_raw, carry_kv, hd)?;
                    encode_copy_f32(enc, &src_gate, carry_score, hd)?;
                }
            }
        }

        rb.active = false;
        Ok(())
    }

    /// Standalone synchronous convenience wrapper around [`Self::encode_rollback_verify_to`].
    pub fn rollback_verify_to(
        &mut self,
        device: &Device,
        committed_count: usize,
        committed_tokens: &[u32],
    ) -> Result<(), DeepSeekV4CacheError> {
        let enc = device.encode()?;
        self.encode_rollback_verify_to(&enc, committed_count, committed_tokens)?;
        enc.finish()?;
        Ok(())
    }

    /// Number of committed tokens currently stored in this session state.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Maximum context length reserved by this state.
    pub const fn max_context_tokens(&self) -> usize {
        self.max_context_tokens
    }

    /// Physical SWA ring capacity (`sliding_window + swa_max_chunk_tokens`).
    pub const fn swa_ring_capacity(&self) -> usize {
        self.swa_ring_capacity
    }

    /// Maximum tokens that may be processed in a single forward call without
    /// aliasing live SWA ring slots.
    pub const fn swa_max_chunk_tokens(&self) -> usize {
        self.swa_max_chunk_tokens
    }

    /// Recent committed token history (`<= max_ngram - 1`) used for Engram hashing.
    pub fn engram_history(&self) -> &[i32] {
        &self.engram_history
    }

    /// Partial candidate-block fill count (`comp_len % candidate_block_size`) on
    /// `candidate_source_layer` (`L20`).
    pub fn partial_candidate_block_fill(&self) -> usize {
        let Some(cs) = self.candidate_source_layer else {
            return 0;
        };
        if self.candidate_block_size == 0 {
            return 0;
        }
        let comp_len = self
            .comp_sources
            .get(cs)
            .and_then(Option::as_ref)
            .map_or(self.seq_len, |s| s.comp_len);
        comp_len % self.candidate_block_size
    }

    /// Whether all compressed KV / indexer arenas are backed by demand-paged VM.
    pub fn is_demand_paged(&self) -> bool {
        self.comp_sources
            .iter()
            .flatten()
            .all(|s| s.comp_kv.is_demand_paged() && s.ik_cache.is_demand_paged())
    }

    /// Reset this session to `seq_len = 0` and advise unused demand-paged rows reusable.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.engram_history.clear();
        if let Some(rb) = self.verify_rollback.as_mut() {
            rb.active = false;
        }
        for src in self.comp_sources.iter_mut().flatten() {
            let old = src.comp_len;
            src.comp_len = 0;
            src.has_carry = false;
            if old > 0 {
                let _ = src.comp_kv.advise_release_rows(0, old);
                let _ = src.ik_cache.advise_release_rows(0, old);
            }
        }
    }

    fn advance_seq_len(&mut self, delta: usize) {
        let new_seq = self.seq_len + delta;
        self.seq_len = new_seq;
        for src in self.comp_sources.iter_mut().flatten() {
            src.comp_len = new_seq / src.ratio;
            src.has_carry = src.ratio > 1 && !new_seq.is_multiple_of(src.ratio);
        }
    }

    /// Commit `tokens` into sequence counters, compressed lengths, carry flags,
    /// and Engram history after a GPU step completes.
    pub(crate) fn commit_tokens(&mut self, tokens: &[u32]) {
        self.advance_seq_len(tokens.len());
        if self.engram_history_cap > 0 && !tokens.is_empty() {
            push_engram_history_u32(&mut self.engram_history, self.engram_history_cap, tokens);
        }
    }

    /// Commit `token_count` image/embedding positions into sequence counters,
    /// compressed lengths, carry flags, and Engram rolling history (`ENGRAM_DEAD_TOKEN = -1`).
    pub(crate) fn commit_dead_tokens(&mut self, token_count: usize) {
        self.advance_seq_len(token_count);
        if self.engram_history_cap > 0 && token_count > 0 {
            push_engram_history_dead(
                &mut self.engram_history,
                self.engram_history_cap,
                token_count,
            );
        }
    }

    /// Capture an exact prefix-cache snapshot at the current `seq_len` (including
    /// odd-token `ratio = 2` carry, partial `L20` candidate block rows, SWA rings,
    /// and 3-token Engram history).
    pub fn capture_prefix_snapshot(
        &self,
    ) -> Result<DeepSeekV4PrefixSnapshot, DeepSeekV4CacheError> {
        // Capture full SWA rings so slot addresses `pos % swa_ring_capacity` restore identically.
        let swa_bytes = self.swa_ring_capacity * self.head_dim * size_of::<u16>();
        let mut swa_kv_bytes = Vec::with_capacity(self.num_layers);
        for buf in &self.swa_kv {
            swa_kv_bytes.push(buf.read_range(0, swa_bytes)?);
        }

        let mut comp_sources = Vec::new();
        for src in self.comp_sources.iter().flatten() {
            let comp_bytes = src.comp_len * self.head_dim * size_of::<u16>();
            let ik_bytes = src.comp_len * self.idx_key_len * size_of::<u16>();
            let comp_kv_bytes = if comp_bytes > 0 {
                src.comp_kv.read_range(0, comp_bytes)?
            } else {
                Vec::new()
            };
            let ik_cache_bytes = if ik_bytes > 0 {
                src.ik_cache.read_range(0, ik_bytes)?
            } else {
                Vec::new()
            };
            let carry_bytes = self.head_dim * size_of::<f32>();
            let carry_kv_bytes = if src.has_carry {
                match &src.carry_kv {
                    Some(b) => Some(b.read_range(0, carry_bytes)?),
                    None => None,
                }
            } else {
                None
            };
            let carry_score_bytes = if src.has_carry {
                match &src.carry_score {
                    Some(b) => Some(b.read_range(0, carry_bytes)?),
                    None => None,
                }
            } else {
                None
            };
            comp_sources.push(CompressedSourceSnapshot {
                layer_idx: src.layer_idx,
                ratio: src.ratio,
                comp_len: src.comp_len,
                has_carry: src.has_carry,
                comp_kv_bytes,
                ik_cache_bytes,
                carry_kv_bytes,
                carry_score_bytes,
            });
        }

        Ok(DeepSeekV4PrefixSnapshot {
            seq_len: self.seq_len,
            num_layers: self.num_layers,
            head_dim: self.head_dim,
            idx_key_len: self.idx_key_len,
            sliding_window: self.sliding_window,
            swa_ring_capacity: self.swa_ring_capacity,
            swa_kv_bytes,
            comp_sources,
            engram_history: self.engram_history.clone(),
            dspark_swa: None,
        })
    }

    /// Restore an exact prefix snapshot captured at any depth (including odd
    /// `pos % 2 == 1` and partial candidate block `pos % 8 == 3`).
    pub fn restore_prefix_snapshot(
        &mut self,
        snapshot: &DeepSeekV4PrefixSnapshot,
    ) -> Result<(), DeepSeekV4CacheError> {
        if snapshot.num_layers != self.num_layers
            || snapshot.head_dim != self.head_dim
            || snapshot.idx_key_len != self.idx_key_len
            || snapshot.sliding_window != self.sliding_window
        {
            return Err(DeepSeekV4CacheError::SnapshotMismatch(format!(
                "geometry mismatch: snapshot=({}L, hd={}, idx={}, swa={}) vs state=({}L, hd={}, idx={}, swa={})",
                snapshot.num_layers,
                snapshot.head_dim,
                snapshot.idx_key_len,
                snapshot.sliding_window,
                self.num_layers,
                self.head_dim,
                self.idx_key_len,
                self.sliding_window
            )));
        }
        if snapshot.seq_len > self.max_context_tokens {
            return Err(DeepSeekV4CacheError::ContextExceeded {
                requested_end: snapshot.seq_len,
                max_context: self.max_context_tokens,
            });
        }
        if snapshot.swa_kv_bytes.len() != self.num_layers {
            return Err(DeepSeekV4CacheError::SnapshotMismatch(
                "SWA layer count mismatch".to_owned(),
            ));
        }

        // Restore active SWA slots (handles both matching and differing ring capacities!).
        let row_bytes = self.head_dim * size_of::<u16>();
        for (il, bytes) in snapshot.swa_kv_bytes.iter().enumerate() {
            let snap_cap = snapshot.swa_ring_capacity;
            if bytes.len() != snap_cap * row_bytes {
                return Err(DeepSeekV4CacheError::SnapshotMismatch(format!(
                    "SWA layer {il} byte len {} != {}",
                    bytes.len(),
                    snap_cap * row_bytes
                )));
            }
            if snap_cap == self.swa_ring_capacity {
                self.swa_kv[il].write_range(0, bytes)?;
            } else {
                self.swa_kv[il].zero();
                let active_start = snapshot.seq_len.saturating_sub(self.sliding_window);
                for pos in active_start..snapshot.seq_len {
                    let src_slot = pos % snap_cap;
                    let dst_slot = pos % self.swa_ring_capacity;
                    let slice = &bytes[src_slot * row_bytes..(src_slot + 1) * row_bytes];
                    self.swa_kv[il].write_range(dst_slot * row_bytes, slice)?;
                }
            }
        }

        let expected_comp_count = self.comp_sources.iter().flatten().count();
        if snapshot.comp_sources.len() != expected_comp_count {
            return Err(DeepSeekV4CacheError::SnapshotMismatch(format!(
                "compressed source count {} != expected {expected_comp_count}",
                snapshot.comp_sources.len()
            )));
        }

        for snap_src in &snapshot.comp_sources {
            let dst_src = self
                .comp_sources
                .get_mut(snap_src.layer_idx)
                .and_then(Option::as_mut)
                .ok_or_else(|| {
                    DeepSeekV4CacheError::SnapshotMismatch(format!(
                        "snapshot references non-source layer {}",
                        snap_src.layer_idx
                    ))
                })?;
            if snap_src.ratio != dst_src.ratio {
                return Err(DeepSeekV4CacheError::SnapshotMismatch(format!(
                    "layer {} ratio {} != {}",
                    snap_src.layer_idx, snap_src.ratio, dst_src.ratio
                )));
            }
            if snap_src.comp_len > dst_src.max_comp_slots {
                return Err(DeepSeekV4CacheError::ContextExceeded {
                    requested_end: snap_src.comp_len * dst_src.ratio,
                    max_context: self.max_context_tokens,
                });
            }
            let expected_comp_bytes = snap_src.comp_len * self.head_dim * size_of::<u16>();
            let expected_ik_bytes = snap_src.comp_len * self.idx_key_len * size_of::<u16>();
            if snap_src.comp_kv_bytes.len() != expected_comp_bytes
                || snap_src.ik_cache_bytes.len() != expected_ik_bytes
            {
                return Err(DeepSeekV4CacheError::SnapshotMismatch(format!(
                    "layer {} compressed KV/IK byte length mismatch",
                    snap_src.layer_idx
                )));
            }
            let old_comp_len = dst_src.comp_len;
            if !snap_src.comp_kv_bytes.is_empty() {
                dst_src.comp_kv.write_range(0, &snap_src.comp_kv_bytes)?;
            }
            if !snap_src.ik_cache_bytes.is_empty() {
                dst_src.ik_cache.write_range(0, &snap_src.ik_cache_bytes)?;
            }
            if old_comp_len > snap_src.comp_len {
                let _ = dst_src
                    .comp_kv
                    .advise_release_rows(snap_src.comp_len, old_comp_len);
                let _ = dst_src
                    .ik_cache
                    .advise_release_rows(snap_src.comp_len, old_comp_len);
            }
            dst_src.comp_len = snap_src.comp_len;
            dst_src.has_carry = snap_src.has_carry;
            if snap_src.has_carry {
                let carry_bytes = self.head_dim * size_of::<f32>();
                let ckv_data = snap_src.carry_kv_bytes.as_ref().ok_or_else(|| {
                    DeepSeekV4CacheError::SnapshotMismatch(format!(
                        "layer {} has_carry=true but missing carry_kv_bytes",
                        snap_src.layer_idx
                    ))
                })?;
                let csc_data = snap_src.carry_score_bytes.as_ref().ok_or_else(|| {
                    DeepSeekV4CacheError::SnapshotMismatch(format!(
                        "layer {} has_carry=true but missing carry_score_bytes",
                        snap_src.layer_idx
                    ))
                })?;
                if ckv_data.len() != carry_bytes || csc_data.len() != carry_bytes {
                    return Err(DeepSeekV4CacheError::SnapshotMismatch(format!(
                        "layer {} carry byte len mismatch",
                        snap_src.layer_idx
                    )));
                }
                if let Some(buf) = dst_src.carry_kv.as_mut() {
                    buf.write_range(0, ckv_data)?;
                }
                if let Some(buf) = dst_src.carry_score.as_mut() {
                    buf.write_range(0, csc_data)?;
                }
            }
        }

        self.seq_len = snapshot.seq_len;
        if let Some(rb) = self.verify_rollback.as_mut() {
            rb.active = false;
        }
        self.engram_history.clear();
        let keep = snapshot.engram_history.len().min(self.engram_history_cap);
        let start = snapshot.engram_history.len() - keep;
        self.engram_history
            .extend_from_slice(&snapshot.engram_history[start..]);
        Ok(())
    }
}

/// Serialized state for one compressed KV + indexer key source layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedSourceSnapshot {
    pub layer_idx: usize,
    pub ratio: usize,
    pub comp_len: usize,
    pub has_carry: bool,
    pub comp_kv_bytes: Vec<u8>,
    pub ik_cache_bytes: Vec<u8>,
    pub carry_kv_bytes: Option<Vec<u8>>,
    pub carry_score_bytes: Option<Vec<u8>>,
}

/// Serialized DSpark 3-layer SWA ring state (`3 × 128 × 512 × 2 B = 384 KiB`)
/// optionally embedded inside `DSV4SNAP` v2 snapshots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DsparkSwaSnapshot {
    /// Deterministic SHA-256 fingerprint of the DSpark drafter GGUF file.
    pub drafter_fingerprint: [u8; 32],
    pub num_layers: usize,
    pub sliding_window: usize,
    pub head_dim: usize,
    /// Number of valid populated positions ending at `DeepSeekV4PrefixSnapshot::seq_len`
    /// (`<= sliding_window`).
    pub valid_tokens: usize,
    /// Per-layer FP16 `[sliding_window, head_dim]` SWA ring bytes.
    pub swa_kv_bytes: Vec<Vec<u8>>,
}

impl DsparkSwaSnapshot {
    /// Raw tensor payload bytes stored inside this DSpark SWA snapshot.
    pub fn payload_bytes(&self) -> usize {
        self.swa_kv_bytes.iter().map(Vec::len).sum()
    }
}

/// Immutable prefix-cache snapshot of [`DeepSeekV4FlashState`], ready for both
/// RAM radix prefix caching and `cache::cold::ColdTier` persistence (`T8`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeepSeekV4PrefixSnapshot {
    pub seq_len: usize,
    pub num_layers: usize,
    pub head_dim: usize,
    pub idx_key_len: usize,
    pub sliding_window: usize,
    pub swa_ring_capacity: usize,
    pub swa_kv_bytes: Vec<Vec<u8>>,
    pub comp_sources: Vec<CompressedSourceSnapshot>,
    pub engram_history: Vec<i32>,
    /// Optional fingerprint-verified DSpark 3-layer SWA ring (`DSV4SNAP` v2).
    pub dspark_swa: Option<DsparkSwaSnapshot>,
}

impl DeepSeekV4PrefixSnapshot {
    /// Attach an optional DSpark 3-layer SWA ring snapshot (`DSV4SNAP` v2).
    pub fn with_dspark_swa(mut self, swa: Option<DsparkSwaSnapshot>) -> Self {
        self.dspark_swa = swa;
        self
    }

    /// Total raw tensor payload bytes stored inside this snapshot.
    pub fn payload_bytes(&self) -> usize {
        let swa: usize = self.swa_kv_bytes.iter().map(Vec::len).sum();
        let comp: usize = self
            .comp_sources
            .iter()
            .map(|c| {
                c.comp_kv_bytes.len()
                    + c.ik_cache_bytes.len()
                    + c.carry_kv_bytes.as_ref().map_or(0, Vec::len)
                    + c.carry_score_bytes.as_ref().map_or(0, Vec::len)
            })
            .sum();
        let dspark = self
            .dspark_swa
            .as_ref()
            .map_or(0, DsparkSwaSnapshot::payload_bytes);
        swa + comp + self.engram_history.len() * size_of::<i32>() + dspark
    }

    /// Encode into a self-describing, bounds-checked binary format for SSD ColdTier.
    ///
    /// Emits `DSV4SNAP` v1 when `dspark_swa` is `None` (preserving byte-for-byte
    /// compatibility with existing caches) and v2 when `dspark_swa` is `Some`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let version = if self.dspark_swa.is_some() {
            SNAPSHOT_VERSION_V2
        } else {
            SNAPSHOT_VERSION_V1
        };
        let mut out = Vec::with_capacity(self.payload_bytes() + 320);
        out.extend_from_slice(&SNAPSHOT_MAGIC);
        out.extend_from_slice(&version.to_le_bytes());
        write_u64(&mut out, self.seq_len as u64);
        write_u64(&mut out, self.num_layers as u64);
        write_u64(&mut out, self.head_dim as u64);
        write_u64(&mut out, self.idx_key_len as u64);
        write_u64(&mut out, self.sliding_window as u64);
        write_u64(&mut out, self.swa_ring_capacity as u64);

        write_u64(&mut out, self.engram_history.len() as u64);
        for &tok in &self.engram_history {
            out.extend_from_slice(&tok.to_le_bytes());
        }

        write_u64(&mut out, self.swa_kv_bytes.len() as u64);
        for layer_bytes in &self.swa_kv_bytes {
            write_blob(&mut out, layer_bytes);
        }

        write_u64(&mut out, self.comp_sources.len() as u64);
        for c in &self.comp_sources {
            write_u64(&mut out, c.layer_idx as u64);
            write_u64(&mut out, c.ratio as u64);
            write_u64(&mut out, c.comp_len as u64);
            out.push(u8::from(c.has_carry));
            write_blob(&mut out, &c.comp_kv_bytes);
            write_blob(&mut out, &c.ik_cache_bytes);
            write_opt_blob(&mut out, c.carry_kv_bytes.as_deref());
            write_opt_blob(&mut out, c.carry_score_bytes.as_deref());
        }

        if let Some(dspark) = &self.dspark_swa {
            out.push(1);
            out.extend_from_slice(&dspark.drafter_fingerprint);
            write_u64(&mut out, dspark.num_layers as u64);
            write_u64(&mut out, dspark.sliding_window as u64);
            write_u64(&mut out, dspark.head_dim as u64);
            write_u64(&mut out, dspark.valid_tokens as u64);
            write_u64(&mut out, dspark.swa_kv_bytes.len() as u64);
            for layer_bytes in &dspark.swa_kv_bytes {
                write_blob(&mut out, layer_bytes);
            }
        }
        out
    }

    /// Decode and validate a `DSV4SNAP` v1 or v2 snapshot serialized by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DeepSeekV4CacheError> {
        let mut cur = ByteReader::new(bytes);
        let magic = cur.read_exact(8)?;
        if magic != SNAPSHOT_MAGIC {
            return Err(DeepSeekV4CacheError::CorruptSnapshot(
                "invalid snapshot magic".to_owned(),
            ));
        }
        let version = cur.read_u32()?;
        if version != SNAPSHOT_VERSION_V1 && version != SNAPSHOT_VERSION_V2 {
            return Err(DeepSeekV4CacheError::CorruptSnapshot(format!(
                "unsupported snapshot version {version}"
            )));
        }
        let seq_len = cur.read_usize()?;
        let num_layers = cur.read_usize()?;
        let head_dim = cur.read_usize()?;
        let idx_key_len = cur.read_usize()?;
        let sliding_window = cur.read_usize()?;
        let swa_ring_capacity = cur.read_usize()?;

        let hist_len = cur.read_usize()?;
        if hist_len > 16 {
            return Err(DeepSeekV4CacheError::CorruptSnapshot(format!(
                "engram_history length {hist_len} exceeds limit"
            )));
        }
        let mut engram_history = Vec::with_capacity(hist_len);
        for _ in 0..hist_len {
            engram_history.push(cur.read_i32()?);
        }

        let swa_count = cur.read_usize()?;
        if swa_count != num_layers {
            return Err(DeepSeekV4CacheError::CorruptSnapshot(
                "SWA count != num_layers".to_owned(),
            ));
        }
        let mut swa_kv_bytes = Vec::with_capacity(swa_count);
        for _ in 0..swa_count {
            swa_kv_bytes.push(cur.read_blob()?);
        }

        let comp_count = cur.read_usize()?;
        if comp_count > num_layers {
            return Err(DeepSeekV4CacheError::CorruptSnapshot(
                "comp_sources count > num_layers".to_owned(),
            ));
        }
        let mut comp_sources = Vec::with_capacity(comp_count);
        for _ in 0..comp_count {
            let layer_idx = cur.read_usize()?;
            let ratio = cur.read_usize()?;
            let comp_len = cur.read_usize()?;
            let has_carry = match cur.read_u8()? {
                0 => false,
                1 => true,
                other => {
                    return Err(DeepSeekV4CacheError::CorruptSnapshot(format!(
                        "invalid has_carry bool byte {other}"
                    )))
                }
            };
            let comp_kv_bytes = cur.read_blob()?;
            let ik_cache_bytes = cur.read_blob()?;
            let carry_kv_bytes = cur.read_opt_blob()?;
            let carry_score_bytes = cur.read_opt_blob()?;
            comp_sources.push(CompressedSourceSnapshot {
                layer_idx,
                ratio,
                comp_len,
                has_carry,
                comp_kv_bytes,
                ik_cache_bytes,
                carry_kv_bytes,
                carry_score_bytes,
            });
        }

        let dspark_swa = if version == SNAPSHOT_VERSION_V2 {
            match cur.read_u8()? {
                0 => None,
                1 => {
                    let fp_slice = cur.read_exact(32)?;
                    let mut drafter_fingerprint = [0u8; 32];
                    drafter_fingerprint.copy_from_slice(fp_slice);
                    let ds_layers = cur.read_usize()?;
                    let ds_swa = cur.read_usize()?;
                    let ds_hd = cur.read_usize()?;
                    let ds_valid = cur.read_usize()?;
                    let ds_swa_count = cur.read_usize()?;
                    if ds_swa_count != ds_layers {
                        return Err(DeepSeekV4CacheError::CorruptSnapshot(
                            "dspark_swa layer count != num_layers".to_owned(),
                        ));
                    }
                    if ds_valid > ds_swa {
                        return Err(DeepSeekV4CacheError::CorruptSnapshot(format!(
                            "dspark_swa valid_tokens ({ds_valid}) > sliding_window ({ds_swa})"
                        )));
                    }
                    let expected_layer_bytes = ds_swa
                        .checked_mul(ds_hd)
                        .and_then(|v| v.checked_mul(size_of::<u16>()))
                        .ok_or_else(|| {
                            DeepSeekV4CacheError::CorruptSnapshot(
                                "dspark_swa byte length overflow".to_owned(),
                            )
                        })?;
                    let mut ds_bytes = Vec::with_capacity(ds_swa_count);
                    for _ in 0..ds_swa_count {
                        let blob = cur.read_blob()?;
                        if blob.len() != expected_layer_bytes {
                            return Err(DeepSeekV4CacheError::CorruptSnapshot(format!(
                                "dspark_swa layer blob len {} != expected {expected_layer_bytes}",
                                blob.len()
                            )));
                        }
                        ds_bytes.push(blob);
                    }
                    Some(DsparkSwaSnapshot {
                        drafter_fingerprint,
                        num_layers: ds_layers,
                        sliding_window: ds_swa,
                        head_dim: ds_hd,
                        valid_tokens: ds_valid,
                        swa_kv_bytes: ds_bytes,
                    })
                }
                other => {
                    return Err(DeepSeekV4CacheError::CorruptSnapshot(format!(
                        "invalid dspark_swa presence tag {other}"
                    )))
                }
            }
        } else {
            None
        };

        if cur.remaining() != 0 {
            return Err(DeepSeekV4CacheError::CorruptSnapshot(format!(
                "unexpected {} trailing bytes in snapshot",
                cur.remaining()
            )));
        }

        Ok(Self {
            seq_len,
            num_layers,
            head_dim,
            idx_key_len,
            sliding_window,
            swa_ring_capacity,
            swa_kv_bytes,
            comp_sources,
            engram_history,
            dspark_swa,
        })
    }
}

fn push_engram_history_u32(history: &mut Vec<i32>, cap: usize, tokens: &[u32]) {
    if cap == 0 || tokens.is_empty() {
        return;
    }
    if tokens.len() >= cap {
        history.clear();
        let start = tokens.len() - cap;
        history.extend(
            tokens[start..]
                .iter()
                .map(|&tok| i32::try_from(tok).unwrap_or(ENGRAM_DEAD_TOKEN)),
        );
    } else {
        let total = history.len() + tokens.len();
        if total > cap {
            history.drain(..total - cap);
        }
        history.extend(
            tokens
                .iter()
                .map(|&tok| i32::try_from(tok).unwrap_or(ENGRAM_DEAD_TOKEN)),
        );
    }
}

fn push_engram_history_dead(history: &mut Vec<i32>, cap: usize, token_count: usize) {
    if cap == 0 || token_count == 0 {
        return;
    }
    let push_count = token_count.min(cap);
    let total = history.len() + push_count;
    if total > cap {
        history.drain(..total - cap);
    }
    history.extend(std::iter::repeat_n(ENGRAM_DEAD_TOKEN, push_count));
}

fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_blob(out: &mut Vec<u8>, data: &[u8]) {
    write_u64(out, data.len() as u64);
    out.extend_from_slice(data);
}

fn write_opt_blob(out: &mut Vec<u8>, data: Option<&[u8]>) {
    match data {
        Some(slice) => {
            out.push(1);
            write_blob(out, slice);
        }
        None => out.push(0),
    }
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], DeepSeekV4CacheError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| DeepSeekV4CacheError::CorruptSnapshot("offset overflow".to_owned()))?;
        if end > self.data.len() {
            return Err(DeepSeekV4CacheError::CorruptSnapshot(format!(
                "truncated snapshot: needed {n} bytes, {} remaining",
                self.remaining()
            )));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, DeepSeekV4CacheError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, DeepSeekV4CacheError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, DeepSeekV4CacheError> {
        let b = self.read_exact(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_usize(&mut self) -> Result<usize, DeepSeekV4CacheError> {
        let b = self.read_exact(8)?;
        let raw = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        usize::try_from(raw)
            .map_err(|_| DeepSeekV4CacheError::CorruptSnapshot("usize overflow".to_owned()))
    }

    fn read_blob(&mut self) -> Result<Vec<u8>, DeepSeekV4CacheError> {
        let len = self.read_usize()?;
        Ok(self.read_exact(len)?.to_vec())
    }

    fn read_opt_blob(&mut self) -> Result<Option<Vec<u8>>, DeepSeekV4CacheError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_blob()?)),
            other => Err(DeepSeekV4CacheError::CorruptSnapshot(format!(
                "invalid optional blob tag {other}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_binary_codec_roundtrip_and_corrupt_rejection() {
        let snap = DeepSeekV4PrefixSnapshot {
            seq_len: 131,
            num_layers: 2,
            head_dim: 16,
            idx_key_len: 8,
            sliding_window: 128,
            swa_ring_capacity: 256,
            swa_kv_bytes: vec![vec![7u8; 256 * 16 * 2]; 2],
            comp_sources: vec![CompressedSourceSnapshot {
                layer_idx: 1,
                ratio: 2,
                comp_len: 65,
                has_carry: true,
                comp_kv_bytes: vec![3u8; 65 * 16 * 2],
                ik_cache_bytes: vec![5u8; 65 * 8 * 2],
                carry_kv_bytes: Some(vec![9u8; 16 * 4]),
                carry_score_bytes: Some(vec![11u8; 16 * 4]),
            }],
            engram_history: vec![10, 20, 30],
            dspark_swa: None,
        };

        let bytes = snap.to_bytes();
        // v1 format emitted when dspark_swa is None.
        assert_eq!(
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            SNAPSHOT_VERSION_V1
        );
        let decoded = DeepSeekV4PrefixSnapshot::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, snap);

        // v2 format emitted and decoded cleanly when dspark_swa is Some.
        let ds_swa = DsparkSwaSnapshot {
            drafter_fingerprint: [0xABu8; 32],
            num_layers: 3,
            sliding_window: 128,
            head_dim: 16,
            valid_tokens: 128,
            swa_kv_bytes: vec![vec![0x5Au8; 128 * 16 * 2]; 3],
        };
        let v1_payload = snap.payload_bytes();
        let v2_snap = snap.clone().with_dspark_swa(Some(ds_swa.clone()));
        assert_eq!(v2_snap.payload_bytes(), v1_payload + ds_swa.payload_bytes());
        let v2_bytes = v2_snap.to_bytes();
        assert_eq!(
            u32::from_le_bytes([v2_bytes[8], v2_bytes[9], v2_bytes[10], v2_bytes[11]]),
            SNAPSHOT_VERSION_V2
        );
        let v2_decoded = DeepSeekV4PrefixSnapshot::from_bytes(&v2_bytes).unwrap();
        assert_eq!(v2_decoded, v2_snap);

        // Corrupt v2 payload (truncated DSpark tail) rejected.
        assert!(DeepSeekV4PrefixSnapshot::from_bytes(&v2_bytes[..v2_bytes.len() - 10]).is_err());

        // Corrupt magic rejected
        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 0xFF;
        assert!(DeepSeekV4PrefixSnapshot::from_bytes(&bad_magic).is_err());

        // Truncated rejected
        assert!(DeepSeekV4PrefixSnapshot::from_bytes(&bytes[..bytes.len() - 5]).is_err());

        // Trailing garbage rejected
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(DeepSeekV4PrefixSnapshot::from_bytes(&trailing).is_err());
    }

    #[test]
    fn dead_engram_history_rolling_updates_and_snapshot_roundtrip() {
        let mut hist = Vec::new();
        push_engram_history_u32(&mut hist, 3, &[10, 20]);
        assert_eq!(hist, vec![10, 20]);

        // Single image position appends DEAD while retaining prior tokens up to cap=3.
        push_engram_history_dead(&mut hist, 3, 1);
        assert_eq!(hist, vec![10, 20, ENGRAM_DEAD_TOKEN]);

        // Post-image text token shifts oldest out while keeping DEAD in the rolling window.
        push_engram_history_u32(&mut hist, 3, &[30]);
        assert_eq!(hist, vec![20, ENGRAM_DEAD_TOKEN, 30]);

        // Multi-token image block (>= cap) saturates history with DEAD in O(cap).
        push_engram_history_dead(&mut hist, 3, 256);
        assert_eq!(hist, vec![ENGRAM_DEAD_TOKEN; 3]);

        // Snapshot codec preserves negative ENGRAM_DEAD_TOKEN entries across serialization.
        for dead_hist in [
            vec![20, ENGRAM_DEAD_TOKEN, 30],
            vec![ENGRAM_DEAD_TOKEN, ENGRAM_DEAD_TOKEN, ENGRAM_DEAD_TOKEN],
            vec![ENGRAM_DEAD_TOKEN],
        ] {
            let snap = DeepSeekV4PrefixSnapshot {
                seq_len: 17,
                num_layers: 1,
                head_dim: 8,
                idx_key_len: 4,
                sliding_window: 16,
                swa_ring_capacity: 32,
                swa_kv_bytes: vec![vec![1u8; 32 * 8 * 2]],
                comp_sources: Vec::new(),
                engram_history: dead_hist.clone(),
                dspark_swa: None,
            };
            let encoded = snap.to_bytes();
            let decoded = DeepSeekV4PrefixSnapshot::from_bytes(&encoded).expect("decode snapshot");
            assert_eq!(decoded.engram_history, dead_hist);
            assert_eq!(decoded, snap);
        }
    }
}
