//! Native Qwen3.5 Multi-Token Prediction (`mtp.*`) self-speculation module.
//!
//! Loads the optional 1-layer embedded MTP head (`mtp.pre_fc_norm_embedding`,
//! `mtp.pre_fc_norm_hidden`, `mtp.fc`, `mtp.layers.0.*`, `mtp.norm`), shares
//! the target model's `embed_tokens` and `lm_head`, and executes prompt
//! ingestion plus chained multi-token drafting in a single Metal command
//! buffer on the model's device.

use std::sync::Arc;

use metal::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};
use metal::nn::{self, Buffer, Device, Encoder, GpuError};

use super::{
    encode_argmax, quantized, sanitized_norm, AttentionWeights, LayerState, Model, ModelError,
    PagedKvTable, Projection, QuantizedBuffer, RotaryOffset, ScalarKvWrite, Scratch, ShardBuffers,
    ARGMAX_LANES,
};
use crate::config::TextConfig;
use crate::weights::Weights;

/// Default number of chained tokens drafted per speculative round by the
/// embedded 1-layer MTP head (verifying `1 + 3 = 4` target rows per round).
pub const DEFAULT_MTP_DRAFT_TOKENS: usize = 3;

/// Hard upper bound on chained draft tokens per MTP call (matches the fixed
/// `draft_tokens_buf` GPU readback buffer).
pub const MAX_MTP_DRAFT_TOKENS: usize = 16;

/// 16-byte stride per slot in `draft_tokens_buf` so `encode_gdn_copy_f32_offsets`
/// satisfies Metal's 16-byte buffer offset alignment requirement.
const DRAFT_TOKEN_SLOT_BYTES: usize = 16;

const INITIAL_MTP_SCRATCH_ROWS: usize = 16;

/// Resident GPU weights for the embedded 1-layer MTP head.
pub(super) struct MtpWeights {
    pub(super) pre_fc_norm_embedding: Buffer,
    pub(super) pre_fc_norm_hidden: Buffer,
    pub(super) fc: QuantizedBuffer,
    pub(super) layer: AttentionWeights,
    pub(super) norm: Buffer,
}

impl MtpWeights {
    pub(super) fn load(
        device: &Device,
        shards: &ShardBuffers,
        weights: &Weights,
    ) -> Result<Self, ModelError> {
        let root = "mtp.layers.0";
        let attn = format!("{root}.self_attn");
        let mlp = format!("{root}.mlp");
        let layer = AttentionWeights {
            q: quantized(device, shards, weights, &format!("{attn}.q_proj.weight"))?,
            k: quantized(device, shards, weights, &format!("{attn}.k_proj.weight"))?,
            v: quantized(device, shards, weights, &format!("{attn}.v_proj.weight"))?,
            qkv_fused: None,
            qkv_mxu: None,
            o: quantized(device, shards, weights, &format!("{attn}.o_proj.weight"))?,
            q_norm: sanitized_norm(device, weights, &format!("{attn}.q_norm.weight"))?,
            k_norm: sanitized_norm(device, weights, &format!("{attn}.k_norm.weight"))?,
            input_layernorm: sanitized_norm(
                device,
                weights,
                &format!("{root}.input_layernorm.weight"),
            )?,
            post_attention_layernorm: sanitized_norm(
                device,
                weights,
                &format!("{root}.post_attention_layernorm.weight"),
            )?,
            gate_proj: quantized(device, shards, weights, &format!("{mlp}.gate_proj.weight"))?,
            up_proj: quantized(device, shards, weights, &format!("{mlp}.up_proj.weight"))?,
            gate_up_fused: None,
            gate_up_mxu: None,
            down_proj: quantized(device, shards, weights, &format!("{mlp}.down_proj.weight"))?,
        };
        Ok(Self {
            pre_fc_norm_embedding: sanitized_norm(
                device,
                weights,
                "mtp.pre_fc_norm_embedding.weight",
            )?,
            pre_fc_norm_hidden: sanitized_norm(device, weights, "mtp.pre_fc_norm_hidden.weight")?,
            fc: quantized(device, shards, weights, "mtp.fc.weight")?,
            layer,
            norm: sanitized_norm(device, weights, "mtp.norm.weight")?,
        })
    }

    pub(super) fn resident_bytes(&self) -> u64 {
        let layer_bytes = self.layer.q.resident_bytes()
            + self.layer.k.resident_bytes()
            + self.layer.v.resident_bytes()
            + self.layer.o.resident_bytes()
            + self.layer.q_norm.len() as u64
            + self.layer.k_norm.len() as u64
            + self.layer.input_layernorm.len() as u64
            + self.layer.post_attention_layernorm.len() as u64
            + self.layer.gate_proj.resident_bytes()
            + self.layer.up_proj.resident_bytes()
            + self.layer.down_proj.resident_bytes();
        self.pre_fc_norm_embedding.len() as u64
            + self.pre_fc_norm_hidden.len() as u64
            + self.fc.resident_bytes()
            + layer_bytes
            + self.norm.len() as u64
    }
}

/// Self-contained MTP weights, 1-layer paged KV cache, and reusable scratch.
pub(super) struct MtpModule {
    pub(super) weights: MtpWeights,
    pub(super) kv_pool: Arc<KvPagePool>,
    pub(super) kv: PagedKvTable,
    pub(super) kv_len: usize,
    /// Trailing post-`final_norm` hidden state from the last prompt prefill
    /// chunk (`[hidden_size]` F32), paired with the next token once known.
    pub(super) pending_hidden: Buffer,
    pub(super) has_pending_hidden: bool,
    /// Post-`final_norm` target hidden states captured from the most recent
    /// target forward (`[cap_rows, hidden_size]` F32).
    pub(super) captured_hidden: Buffer,
    pub(super) captured_rows: usize,
    /// `[cap_rows, 2 * hidden_size]` F32 buffer holding
    /// `concat([norm(embed), norm(hidden)])`.
    pub(super) scratch_concat: Buffer,
    /// `[1, hidden_size]` F32 buffer holding the post-`mtp.norm` hidden state
    /// chained across multi-token draft steps.
    pub(super) last_mtp_hidden: Buffer,
    /// `[MAX_MTP_DRAFT_TOKENS]` `u32` GPU readback buffer collecting chained
    /// draft token IDs inside a single Metal command buffer.
    pub(super) draft_tokens_buf: Buffer,
    pub(super) cap_rows: usize,
}

impl MtpModule {
    pub(super) fn open(
        device: &Device,
        shards: &ShardBuffers,
        weights: &Weights,
        config: &TextConfig,
        context: usize,
        kv_format: KvFormat,
        kv_page_size: usize,
    ) -> Result<Self, ModelError> {
        let mtp_weights = MtpWeights::load(device, shards, weights)?;
        let layout = KvPoolLayout::new(
            kv_format,
            1,
            kv_page_size,
            config.num_key_value_heads,
            config.head_dim,
        )
        .map_err(ModelError::Gpu)?;
        let pages = context.div_ceil(kv_page_size).saturating_add(2).max(2);
        let kv_pool = KvPagePool::new(device, layout, pages).map_err(ModelError::Gpu)?;
        let kv = PagedKvTable::new(device, Arc::clone(&kv_pool), context)?;
        let hidden = config.hidden_size;
        let cap_rows = INITIAL_MTP_SCRATCH_ROWS;
        Ok(Self {
            weights: mtp_weights,
            kv_pool,
            kv,
            kv_len: 0,
            pending_hidden: device.buffer(hidden * 4)?,
            has_pending_hidden: false,
            captured_hidden: device.buffer(cap_rows * hidden * 4)?,
            captured_rows: 0,
            scratch_concat: device.buffer(cap_rows * hidden * 2 * 4)?,
            last_mtp_hidden: device.buffer(hidden * 4)?,
            draft_tokens_buf: device.buffer(MAX_MTP_DRAFT_TOKENS * DRAFT_TOKEN_SLOT_BYTES)?,
            cap_rows,
        })
    }

    pub(super) fn ensure_capacity(
        &mut self,
        device: &Device,
        hidden: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        if rows <= self.cap_rows {
            return Ok(());
        }
        let next_cap = rows.next_power_of_two().max(INITIAL_MTP_SCRATCH_ROWS);
        self.captured_hidden = device.buffer(next_cap * hidden * 4)?;
        self.scratch_concat = device.buffer(next_cap * hidden * 2 * 4)?;
        self.cap_rows = next_cap;
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.kv.clear();
        self.kv_len = 0;
        self.has_pending_hidden = false;
        self.captured_rows = 0;
    }

    pub(super) fn resident_weight_bytes(&self) -> u64 {
        self.weights.resident_bytes()
    }

    pub(super) fn resident_kv_bytes(&self) -> u64 {
        self.kv_pool.total_bytes()
    }

    pub(super) fn resident_scratch_bytes(&self) -> u64 {
        (self.pending_hidden.len()
            + self.captured_hidden.len()
            + self.scratch_concat.len()
            + self.last_mtp_hidden.len()
            + self.draft_tokens_buf.len()) as u64
    }
}

impl Model {
    /// Whether this checkpoint includes a loaded embedded 1-layer native MTP
    /// self-speculation head (`mtp.*`).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Enable or disable automatic post-`final_norm` hidden-state capture for
    /// the embedded MTP head.
    pub fn set_mtp_capture(&mut self, enabled: bool) {
        self.mtp_capture_enabled = enabled && self.mtp.is_some();
        if !self.mtp_capture_enabled {
            if let Some(mtp) = self.mtp.as_mut() {
                mtp.reset();
            }
        }
    }

    /// Clear the embedded MTP head's KV cache and pending hidden state.
    pub fn mtp_reset(&mut self) {
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.reset();
        }
    }

    /// Number of committed token positions currently cached in the MTP KV.
    pub fn mtp_kv_len(&self) -> usize {
        self.mtp.as_ref().map_or(0, |mtp| mtp.kv_len)
    }

    /// Ensure MTP capture and concatenation scratch hold at least `rows` rows.
    pub(super) fn prepare_mtp_capture(&mut self, rows: usize) -> Result<(), ModelError> {
        if !self.mtp_capture_enabled {
            return Ok(());
        }
        let hidden = self.config.hidden_size;
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.ensure_capacity(&self.device, hidden, rows)?;
        }
        Ok(())
    }

    /// Record how many post-`final_norm` hidden rows were just captured by the
    /// target forward pass.
    pub(super) fn note_mtp_captured_rows(&mut self, rows: usize) {
        if self.mtp_capture_enabled {
            if let Some(mtp) = self.mtp.as_mut() {
                mtp.captured_rows = rows;
            }
        }
    }

    /// Ingest a prompt prefill chunk into the embedded MTP KV cache using the
    /// post-`final_norm` hidden states captured by the target prefill that just
    /// finished (`chunk_tokens.len() == captured_rows`).
    ///
    /// Pairs `(chunk_tokens[0], pending_hidden)` when a previous chunk left a
    /// trailing hidden state, pairs `(chunk_tokens[1..m], captured_hidden[0..m-1])`
    /// in one batched MTP pass, and saves `captured_hidden[m - 1]` as the new
    /// `pending_hidden`.
    pub fn mtp_ingest_prompt_chunk(&mut self, chunk_tokens: &[u32]) -> Result<(), ModelError> {
        if !self.mtp_capture_enabled || chunk_tokens.is_empty() {
            return Ok(());
        }
        let Some(mut mtp) = self.mtp.take() else {
            return Ok(());
        };
        let result = self.mtp_ingest_prompt_chunk_inner(&mut mtp, chunk_tokens);
        self.mtp = Some(mtp);
        result
    }

    fn mtp_ingest_prompt_chunk_inner(
        &mut self,
        mtp: &mut MtpModule,
        chunk_tokens: &[u32],
    ) -> Result<(), ModelError> {
        let m = chunk_tokens.len();
        let hidden = self.config.hidden_size;
        if mtp.captured_rows < m {
            return Ok(());
        }
        let pair_prev = mtp.has_pending_hidden;
        let bulk_rows = m.saturating_sub(1);
        let add_rows = usize::from(pair_prev) + bulk_rows;
        if mtp.kv_len + add_rows > self.context {
            mtp.reset();
            return Ok(());
        }
        mtp.ensure_capacity(&self.device, hidden, bulk_rows.max(1))?;
        if bulk_rows > 1 && self.block.as_ref().is_none_or(|b| b.rows < bulk_rows) {
            self.ensure_block_scratch(bulk_rows, false)?;
        }
        if add_rows > 0 {
            mtp.kv.ensure_pages_for_write(mtp.kv_len, add_rows)?;
        }

        if pair_prev {
            self.scratch
                .token
                .write_bytes(&chunk_tokens[0].to_le_bytes())?;
        }
        if bulk_rows == 1 {
            self.scratch
                .token
                .write_bytes(&chunk_tokens[1].to_le_bytes())?;
        } else if bulk_rows > 1 {
            let block = self.block.as_mut().expect("block scratch ensured");
            let bytes: Vec<u8> = chunk_tokens[1..]
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect();
            block.scratch.token.write_bytes(&bytes)?;
        }

        let kv_heads = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim;
        let cache_bytes = self.context * kv_heads * head_dim * 4;
        let mut mtp_state = [LayerState::Attention {
            attn_layer: 0,
            page_table: mtp.kv.page_table_buffer(),
        }];

        let encoder = self.device.encode()?;
        let encoded = (|| -> Result<(), GpuError> {
            let mut pos = mtp.kv_len;
            if pair_prev {
                self.encode_mtp_step(
                    &encoder,
                    &self.scratch,
                    mtp,
                    &mut mtp_state,
                    &self.scratch.token,
                    &mtp.pending_hidden,
                    pos,
                    1,
                    Projection::PerRow,
                    cache_bytes,
                )?;
                pos += 1;
            }
            if bulk_rows == 1 {
                if pair_prev {
                    // Re-upload would race on shared `self.scratch.token` if both ran in
                    // the same encoder; `bulk_rows == 1` only occurs for 2-token chunks,
                    // so handle it via `self.block` if available or a second command buffer.
                } else {
                    self.encode_mtp_step(
                        &encoder,
                        &self.scratch,
                        mtp,
                        &mut mtp_state,
                        &self.scratch.token,
                        &mtp.captured_hidden,
                        pos,
                        1,
                        Projection::PerRow,
                        cache_bytes,
                    )?;
                }
            } else if bulk_rows > 1 {
                let block = self.block.as_ref().expect("block scratch ensured");
                let path = self.block_projection();
                self.encode_mtp_step(
                    &encoder,
                    &block.scratch,
                    mtp,
                    &mut mtp_state,
                    &block.scratch.token,
                    &mtp.captured_hidden,
                    pos,
                    bulk_rows,
                    path,
                    cache_bytes,
                )?;
            }
            // Save trailing target hidden state `h_{m-1}` for the next chunk or first decode token.
            let last_off = (m - 1) * hidden * 4;
            nn::encode_gdn_copy_f32_at(
                &encoder,
                &mtp.captured_hidden,
                last_off,
                &mtp.pending_hidden,
                hidden,
            )?;
            Ok(())
        })();
        let closed = encoder.finish();
        encoded?;
        closed?;

        // Handle rare `pair_prev && bulk_rows == 1` (a 2-token chunk immediately after another chunk).
        if pair_prev && bulk_rows == 1 {
            self.scratch
                .token
                .write_bytes(&chunk_tokens[1].to_le_bytes())?;
            let encoder = self.device.encode()?;
            let encoded = self.encode_mtp_step(
                &encoder,
                &self.scratch,
                mtp,
                &mut mtp_state,
                &self.scratch.token,
                &mtp.captured_hidden,
                mtp.kv_len + 1,
                1,
                Projection::PerRow,
                cache_bytes,
            );
            let closed = encoder.finish();
            encoded?;
            closed?;
        }

        mtp.kv_len += add_rows;
        mtp.has_pending_hidden = true;
        Ok(())
    }

    /// Draft up to `draft_count` speculative tokens starting from the trailing
    /// prompt hidden state (`pending_hidden`) paired with `first_token`.
    pub fn mtp_draft_from_pending(
        &mut self,
        first_token: u32,
        draft_count: usize,
    ) -> Result<Vec<u32>, ModelError> {
        if !self.mtp_capture_enabled || draft_count == 0 {
            return Ok(Vec::new());
        }
        let Some(mut mtp) = self.mtp.take() else {
            return Ok(Vec::new());
        };
        if !mtp.has_pending_hidden {
            self.mtp = Some(mtp);
            return Ok(Vec::new());
        }
        let hidden = self.config.hidden_size;
        let copy_res = (|| -> Result<(), GpuError> {
            let encoder = self.device.encode()?;
            let ok = nn::encode_gdn_copy_f32(
                &encoder,
                &mtp.pending_hidden,
                &mtp.captured_hidden,
                hidden,
            );
            let closed = encoder.finish();
            ok?;
            closed
        })();
        if let Err(error) = copy_res {
            self.mtp = Some(mtp);
            return Err(ModelError::Gpu(error));
        }
        mtp.captured_rows = 1;
        mtp.has_pending_hidden = false;
        let result = self.mtp_draft_after_target_inner(&mut mtp, &[first_token], draft_count);
        self.mtp = Some(mtp);
        result
    }

    /// Ingest `verified_next_tokens` (length `n = accepted + 1`, paired with
    /// `captured_hidden[0..n]` from the immediately preceding target forward)
    /// into the MTP KV cache and chain `draft_count` greedy draft tokens in ONE
    /// Metal command buffer.
    pub fn mtp_draft_after_target(
        &mut self,
        verified_next_tokens: &[u32],
        draft_count: usize,
    ) -> Result<Vec<u32>, ModelError> {
        if !self.mtp_capture_enabled || verified_next_tokens.is_empty() {
            return Ok(Vec::new());
        }
        let Some(mut mtp) = self.mtp.take() else {
            return Ok(Vec::new());
        };
        let result = self.mtp_draft_after_target_inner(&mut mtp, verified_next_tokens, draft_count);
        self.mtp = Some(mtp);
        result
    }

    fn mtp_draft_after_target_inner(
        &mut self,
        mtp: &mut MtpModule,
        verified_next_tokens: &[u32],
        draft_count: usize,
    ) -> Result<Vec<u32>, ModelError> {
        let n = verified_next_tokens.len();
        let hidden = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        if mtp.captured_rows < n {
            return Ok(Vec::new());
        }
        let base_kv_len = mtp.kv_len;
        if base_kv_len + n > self.context {
            return Ok(Vec::new());
        }
        let actual_draft = draft_count
            .min(MAX_MTP_DRAFT_TOKENS)
            .min(self.context.saturating_sub(base_kv_len + n));
        let total_kv_span = n + actual_draft.saturating_sub(1);
        mtp.ensure_capacity(&self.device, hidden, n)?;
        if n > 1 && self.block.as_ref().is_none_or(|b| b.rows < n) {
            self.ensure_block_scratch(n, false)?;
        }
        mtp.kv.ensure_pages_for_write(base_kv_len, total_kv_span)?;

        if n == 1 {
            self.scratch
                .token
                .write_bytes(&verified_next_tokens[0].to_le_bytes())?;
        } else {
            let block = self.block.as_mut().expect("block scratch ensured");
            let bytes: Vec<u8> = verified_next_tokens
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect();
            block.scratch.token.write_bytes(&bytes)?;
        }

        let kv_heads = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim;
        let cache_bytes = self.context * kv_heads * head_dim * 4;
        let mut mtp_state = [LayerState::Attention {
            attn_layer: 0,
            page_table: mtp.kv.page_table_buffer(),
        }];

        let encoder = self.device.encode()?;
        let encoded = (|| -> Result<(), GpuError> {
            // 1. Ingest `n` verified `(next_token, target_hidden)` rows at `base_kv_len`.
            let ingest_scratch: &Scratch = if n == 1 {
                &self.scratch
            } else {
                &self.block.as_ref().expect("block scratch ensured").scratch
            };
            let ingest_path = if n == 1 {
                Projection::PerRow
            } else {
                self.block_projection()
            };
            self.encode_mtp_step(
                &encoder,
                ingest_scratch,
                mtp,
                &mut mtp_state,
                &ingest_scratch.token,
                &mtp.captured_hidden,
                base_kv_len,
                n,
                ingest_path,
                cache_bytes,
            )?;

            if actual_draft == 0 {
                return Ok(());
            }

            // Extract the final row's post-`mtp.norm` hidden state into `last_mtp_hidden`.
            let last_row_off = (n - 1) * hidden * 4;
            nn::encode_gdn_copy_f32_at(
                &encoder,
                &ingest_scratch.normed,
                last_row_off,
                &mtp.last_mtp_hidden,
                hidden,
            )?;
            // Project via shared `lm_head` + GPU argmax -> draft token `d_1` in `scratch.best_index`.
            self.matmul(
                &encoder,
                &self.scratch,
                &mtp.last_mtp_hidden,
                &self.lm_head,
                &self.scratch.logits,
                1,
                Projection::PerRow,
            )?;
            encode_argmax(
                &encoder,
                &self.scratch.logits,
                &self.scratch.argmax_value,
                &self.scratch.argmax_index,
                &self.scratch.best_index,
                &self.scratch.best_value,
                vocab,
            )?;
            nn::encode_gdn_copy_f32_offsets(
                &encoder,
                &self.scratch.best_index,
                0,
                &mtp.draft_tokens_buf,
                0,
                1,
            )?;

            // 2. Chain `actual_draft - 1` single-row MTP steps completely on GPU.
            for step in 1..actual_draft {
                let pos = base_kv_len + n + step - 1;
                self.encode_mtp_step(
                    &encoder,
                    &self.scratch,
                    mtp,
                    &mut mtp_state,
                    &self.scratch.best_index,
                    &mtp.last_mtp_hidden,
                    pos,
                    1,
                    Projection::PerRow,
                    cache_bytes,
                )?;
                nn::encode_gdn_copy_f32(
                    &encoder,
                    &self.scratch.normed,
                    &mtp.last_mtp_hidden,
                    hidden,
                )?;
                self.matmul(
                    &encoder,
                    &self.scratch,
                    &mtp.last_mtp_hidden,
                    &self.lm_head,
                    &self.scratch.logits,
                    1,
                    Projection::PerRow,
                )?;
                encode_argmax(
                    &encoder,
                    &self.scratch.logits,
                    &self.scratch.argmax_value,
                    &self.scratch.argmax_index,
                    &self.scratch.best_index,
                    &self.scratch.best_value,
                    vocab,
                )?;
                nn::encode_gdn_copy_f32_offsets(
                    &encoder,
                    &self.scratch.best_index,
                    0,
                    &mtp.draft_tokens_buf,
                    step * DRAFT_TOKEN_SLOT_BYTES,
                    1,
                )?;
            }
            Ok(())
        })();
        let closed = encoder.finish();
        encoded?;
        closed?;

        // Commit only the `n` verified rows; discard any speculative draft KV pages.
        mtp.kv_len = base_kv_len + n;
        mtp.kv.truncate_to_position(mtp.kv_len);
        mtp.has_pending_hidden = false;

        if actual_draft == 0 {
            return Ok(Vec::new());
        }
        let raw = mtp.draft_tokens_buf.as_bytes();
        let mut drafts = Vec::with_capacity(actual_draft);
        for step in 0..actual_draft {
            let off = step * DRAFT_TOKEN_SLOT_BYTES;
            drafts.push(u32::from_le_bytes([
                raw[off],
                raw[off + 1],
                raw[off + 2],
                raw[off + 3],
            ]));
        }
        Ok(drafts)
    }

    /// Encode one MTP forward pass for `rows` tokens:
    /// `embed(tokens)` -> `pre_fc_norm_embedding` + `pre_fc_norm_hidden(hidden)`
    /// -> `concat2_f32` -> `mtp.fc` -> `mtp.layers.0` (full attention + MLP)
    /// -> `mtp.norm` (written into `scratch.normed`).
    #[allow(clippy::too_many_arguments)]
    fn encode_mtp_step(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        mtp: &MtpModule,
        mtp_state: &mut [LayerState],
        token_buf: &Buffer,
        hidden_in: &Buffer,
        kv_pos: usize,
        rows: usize,
        path: Projection,
        cache_bytes: usize,
    ) -> Result<(), GpuError> {
        let hidden = self.config.hidden_size;
        let kv_heads = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim;

        // 1. Embed `token_buf` -> `scratch.x`, norm embedding -> `scratch.normed`,
        //    norm hidden -> `scratch.projected`, concat -> `mtp.scratch_concat`.
        self.embed_rows_from(encoder, token_buf, &scratch.x, rows)?;
        self.norm(
            encoder,
            &scratch.x,
            &mtp.weights.pre_fc_norm_embedding,
            &scratch.normed,
            hidden,
            rows,
        )?;
        self.norm(
            encoder,
            hidden_in,
            &mtp.weights.pre_fc_norm_hidden,
            &scratch.projected,
            hidden,
            rows,
        )?;
        nn::encode_concat2_f32(
            encoder,
            rows,
            hidden,
            &scratch.normed,
            &scratch.projected,
            &mtp.scratch_concat,
        )?;

        // 2. Project `[rows, 2 * hidden]` -> `[rows, hidden]` into `scratch.x`.
        self.matmul(
            encoder,
            scratch,
            &mtp.scratch_concat,
            &mtp.weights.fc,
            &scratch.x,
            rows,
            path,
        )?;

        // 3. Run the 1 full-attention + SwiGLU decoder layer on MTP's 1-layer KV pool.
        let mut rotary = RotaryOffset::default();
        rotary.seek(kv_pos);
        let write = ScalarKvWrite::new(
            rotary,
            0,
            [kv_heads, head_dim, rows],
            self.context,
            scratch.k.len(),
            cache_bytes,
        )?;
        scratch.allow_defer_down_bf16.set(false);
        scratch.pending_down_bf16.set(false);
        self.attention_layer_with_pool_tree_and_cpu(
            encoder,
            scratch,
            &mtp.kv_pool,
            &mtp.weights.layer,
            mtp_state,
            0,
            1,
            &[write],
            rows,
            path,
            None,
            None,
        )?;

        // 4. Final MTP RMSNorm (`mtp.norm`) -> `scratch.normed`.
        self.norm(
            encoder,
            &scratch.x,
            &mtp.weights.norm,
            &scratch.normed,
            hidden,
            rows,
        )
    }

    fn ensure_block_scratch(&mut self, rows: usize, scored: bool) -> Result<(), ModelError> {
        let few_row = self.affine4 == super::Affine4::FewRow;
        let scratch = Scratch::new(
            &self.device,
            &self.config,
            ARGMAX_LANES,
            rows,
            few_row,
            false,
            scored,
            self.has_incoherence,
        )?;
        self.block = Some(super::Block { rows, scratch });
        self.block_has_scores = scored;
        Ok(())
    }
}
