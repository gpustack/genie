#![forbid(unsafe_code)]

//! `encoder_bridge`, once-per-chunk static cross-attention K/V projection, and
//! batched `M = B` autoregressive GQA Transformer decoder (`transf_decoder._decoder`).

use std::collections::BTreeSet;
use std::mem::size_of;

use metal::nn::{
    encode_bias_add_scale_residual_f32, encode_decode_causal_attn_online_f32,
    encode_decode_cross_attn_batched_f32, encode_decoder_self_qkv_prep_f32, encode_embed_gather,
    encode_gather_strided_rows_f32, encode_qk_rmsnorm_rope_f32,
    encode_qkv_split_qk_rmsnorm_rope_f32, encode_rmsnorm, encode_self_kv_cache_write_f32,
    q4_tensor_padded_rows, skinny_row_sums_bytes, w4a8_codes_bytes, w4a8_scales_bytes,
    BiasResidualLaunch, Buffer, DecodeCausalAttnLaunch, DecodeCrossAttnLaunch,
    DecoderSelfQkvPrepLaunch, Device, Encoder, GpuError, ParamDtype, QkRmsNormRopeLaunch,
    QkvSplitQkRmsNormRopeLaunch, SelfKvCacheWriteLaunch,
};
use sampling::{Params as SamplingParams, Sampler};

use crate::config::CohereAsrV2Config;
use crate::encoder::{
    encode_cohere_linear, encode_cohere_swiglu_down, linear_scratch_bytes, LinearScratchPool,
};
use crate::weights::{CohereAsrV2GpuWeights, StackedCohereLinear};

/// Fixed 6-token prompt length for `cohere_asr_v2`.
pub const PROMPT_TOKEN_LEN: usize = 6;

/// Exact byte total of all GPU buffers allocated by [`DecoderWorkspace::allocate`]
/// (excluding `sampling::Sampler`'s internal small vocabulary scratch).
pub fn decoder_workspace_bytes(
    cfg: &CohereAsrV2Config,
    max_enc_rows: usize,
    max_length: usize,
) -> u64 {
    let enc_rows = max_enc_rows.max(8);
    let max_len = max_length
        .min(cfg.decoder_config.max_position_embeddings)
        .max(PROMPT_TOKEN_LEN + 1);
    let dec_cfg = &cfg.decoder_config;
    let dec_d = dec_cfg.hidden_size;
    let dec_i = dec_cfg.intermediate_size;
    let dec_kv = dec_cfg.num_key_value_heads.saturating_mul(dec_cfg.head_dim);
    let num_layers = dec_cfg.num_hidden_layers as u64;
    let vocab = cfg.vocab_size;

    let f32_bytes = |elems: usize| (elems.saturating_mul(size_of::<f32>())).max(64) as u64;
    let cross_bytes = f32_bytes(enc_rows.saturating_mul(dec_d));
    let cross_kv_tmp_bytes = f32_bytes(enc_rows.saturating_mul(dec_d.saturating_mul(2)));
    let self_kv_bytes = f32_bytes(max_len.saturating_mul(dec_kv));

    let max_lin_in = cfg.encoder_config.hidden_size.max(dec_d).max(dec_i);
    let max_lin_out = vocab
        .max(dec_i.saturating_mul(2))
        .max(dec_d.saturating_mul(2))
        .max(dec_d.saturating_add(dec_kv.saturating_mul(2)));
    let scratch_bytes =
        linear_scratch_bytes(enc_rows.max(PROMPT_TOKEN_LEN), max_lin_out, max_lin_in) as u64;

    let gate_up_width = dec_i
        .saturating_mul(2)
        .max(dec_d.saturating_add(dec_kv.saturating_mul(2)));
    let mut total = 0u64;
    // `bridged` + `cross_kv_tmp` + `2 * num_layers` cross-KV caches + `2 * num_layers` self-KV caches.
    total = total.saturating_add(cross_bytes);
    total = total.saturating_add(cross_kv_tmp_bytes);
    total = total.saturating_add(2u64.saturating_mul(num_layers).saturating_mul(cross_bytes));
    total = total.saturating_add(
        2u64.saturating_mul(num_layers)
            .saturating_mul(self_kv_bytes),
    );
    // Step buffers: `token_ids`, `valid_enc_lens`, 5 × `[PROMPT_TOKEN_LEN, dec_d]`, 2 × `kv_tmp`,
    // `ffn_gate_up` (`[PROMPT_TOKEN_LEN, gate_up_width]`), `ffn_act`, `last_h`, `last_norm`, `logits`.
    total = total.saturating_add((PROMPT_TOKEN_LEN * size_of::<u32>()).max(64) as u64);
    total = total.saturating_add(64);
    total = total
        .saturating_add(5u64.saturating_mul(f32_bytes(PROMPT_TOKEN_LEN.saturating_mul(dec_d))));
    total = total
        .saturating_add(2u64.saturating_mul(f32_bytes(PROMPT_TOKEN_LEN.saturating_mul(dec_kv))));
    total = total.saturating_add(f32_bytes(PROMPT_TOKEN_LEN.saturating_mul(gate_up_width)));
    total = total.saturating_add(f32_bytes(PROMPT_TOKEN_LEN.saturating_mul(dec_i)));
    total = total.saturating_add(2u64.saturating_mul(f32_bytes(dec_d)));
    total = total.saturating_add(f32_bytes(vocab));
    total = total.saturating_add(scratch_bytes);
    total
}

/// Per-chunk batch-scaled GPU byte footprint of [`DecoderWorkspace`] (covering
/// `ensure_cross_capacity(B * max_enc_t)` and `ensure_batch_capacity(B)`, including
/// `bridged`, `cross_kv_tmp`, cross-KV caches, self-KV caches, batched step buffers,
/// and row-scaled linear scratch).
pub fn decoder_per_chunk_workspace_bytes(
    cfg: &CohereAsrV2Config,
    max_enc_t: usize,
    max_length: usize,
) -> u64 {
    let enc_rows = max_enc_t.max(8);
    let max_len = max_length
        .min(cfg.decoder_config.max_position_embeddings)
        .max(PROMPT_TOKEN_LEN + 1);
    let dec_cfg = &cfg.decoder_config;
    let dec_d = dec_cfg.hidden_size;
    let dec_i = dec_cfg.intermediate_size;
    let dec_kv = dec_cfg.num_key_value_heads.saturating_mul(dec_cfg.head_dim);
    let num_layers = dec_cfg.num_hidden_layers as u64;
    let vocab = cfg.vocab_size;

    let f32_bytes = |elems: usize| (elems.saturating_mul(size_of::<f32>())).max(64) as u64;
    let cross_bytes = f32_bytes(enc_rows.saturating_mul(dec_d));
    let cross_kv_tmp_bytes = f32_bytes(enc_rows.saturating_mul(dec_d.saturating_mul(2)));
    let self_kv_bytes = f32_bytes(max_len.saturating_mul(dec_kv));

    let max_lin_in = cfg.encoder_config.hidden_size.max(dec_d).max(dec_i);
    let rows_per_chunk = enc_rows.max(PROMPT_TOKEN_LEN);
    let padded_rows = q4_tensor_padded_rows(rows_per_chunk.max(1));
    let row_scaled_scratch = (padded_rows
        .saturating_mul(max_lin_in)
        .saturating_mul(size_of::<u16>()) as u64)
        .saturating_add(w4a8_codes_bytes(rows_per_chunk, max_lin_in).max(256) as u64)
        .saturating_add(w4a8_scales_bytes(rows_per_chunk, max_lin_in).max(256) as u64);

    let gate_up_width = dec_i
        .saturating_mul(2)
        .max(dec_d.saturating_add(dec_kv.saturating_mul(2)));
    let mut total = 0u64;
    total = total.saturating_add(cross_bytes);
    total = total.saturating_add(cross_kv_tmp_bytes);
    total = total.saturating_add(2u64.saturating_mul(num_layers).saturating_mul(cross_bytes));
    total = total.saturating_add(
        2u64.saturating_mul(num_layers)
            .saturating_mul(self_kv_bytes),
    );
    total = total.saturating_add((PROMPT_TOKEN_LEN * size_of::<u32>()).max(64) as u64);
    total = total.saturating_add(64);
    total = total
        .saturating_add(5u64.saturating_mul(f32_bytes(PROMPT_TOKEN_LEN.saturating_mul(dec_d))));
    total = total
        .saturating_add(2u64.saturating_mul(f32_bytes(PROMPT_TOKEN_LEN.saturating_mul(dec_kv))));
    total = total.saturating_add(f32_bytes(PROMPT_TOKEN_LEN.saturating_mul(gate_up_width)));
    total = total.saturating_add(f32_bytes(PROMPT_TOKEN_LEN.saturating_mul(dec_i)));
    total = total.saturating_add(2u64.saturating_mul(f32_bytes(dec_d)));
    total = total.saturating_add(f32_bytes(vocab));
    total = total.saturating_add(row_scaled_scratch);
    total
}

/// Fixed batch-independent single-stream GPU overhead of [`DecoderWorkspace`]
/// (split-K partial scratch floor and skinny row-sums buffer).
pub fn decoder_fixed_overhead_bytes(cfg: &CohereAsrV2Config) -> u64 {
    let dec_cfg = &cfg.decoder_config;
    let dec_d = dec_cfg.hidden_size;
    let dec_i = dec_cfg.intermediate_size;
    let dec_kv = dec_cfg.num_key_value_heads.saturating_mul(dec_cfg.head_dim);
    let max_lin_in = cfg.encoder_config.hidden_size.max(dec_d).max(dec_i);
    let max_lin_out = cfg
        .vocab_size
        .max(dec_i.saturating_mul(2))
        .max(dec_d.saturating_mul(2))
        .max(dec_d.saturating_add(dec_kv.saturating_mul(2)));
    let split_k_floor = 4usize
        .saturating_mul(16)
        .saturating_mul(max_lin_out)
        .saturating_mul(size_of::<f32>())
        .max(256) as u64;
    let sums_bytes = skinny_row_sums_bytes(max_lin_in).max(256) as u64;
    split_k_floor.saturating_add(sums_bytes)
}

/// Reusable GPU workspace for `encoder_bridge`, static cross-KV caches, and
/// batched `M = B` autoregressive decoding.
pub struct DecoderWorkspace {
    pub bridged: Buffer,
    pub cross_kv_tmp: Buffer,
    pub cross_k_cache: Vec<Buffer>,
    pub cross_v_cache: Vec<Buffer>,
    pub self_k_cache: Vec<Buffer>,
    pub self_v_cache: Vec<Buffer>,
    pub token_ids: Buffer,
    pub valid_enc_lens: Buffer,
    pub dec_h: Buffer,
    pub dec_norm: Buffer,
    pub q_buf: Buffer,
    pub k_tmp: Buffer,
    pub v_tmp: Buffer,
    pub attn_out: Buffer,
    pub proj_out: Buffer,
    /// Shared scratch for stacked decoder `self_qkv` (`[step_rows, dec_d + 2 * dec_kv]`)
    /// and stacked decoder `ffn_gate_up` (`[step_rows, 2 * dec_i]`).
    pub ffn_gate_up: Buffer,
    pub ffn_act: Buffer,
    pub last_h: Buffer,
    pub last_norm: Buffer,
    pub logits: Buffer,
    pub sampler: Sampler,
    pub linear_scratch: LinearScratchPool,
    cap_enc_rows: usize,
    cap_batch: usize,
    max_length: usize,
}

impl DecoderWorkspace {
    /// Allocate decoder workspace for `max_enc_rows = batch_size * enc_seq_len`
    /// and `max_length` self-KV cache capacity (`512`).
    pub fn allocate(
        device: &Device,
        cfg: &CohereAsrV2Config,
        max_enc_rows: usize,
        max_length: usize,
    ) -> Result<Self, GpuError> {
        let enc_rows = max_enc_rows.max(8);
        let max_len = max_length
            .min(cfg.decoder_config.max_position_embeddings)
            .max(PROMPT_TOKEN_LEN + 1);
        let cap_batch = 1usize;
        let dec_cfg = &cfg.decoder_config;
        let dec_d = dec_cfg.hidden_size;
        let dec_i = dec_cfg.intermediate_size;
        let dec_kv = dec_cfg.num_key_value_heads * dec_cfg.head_dim;
        let num_layers = dec_cfg.num_hidden_layers;
        let vocab = cfg.vocab_size;

        let f32_bytes = |elems: usize| (elems * size_of::<f32>()).max(64);
        let cross_bytes = f32_bytes(enc_rows * dec_d);
        let cross_kv_tmp_bytes = f32_bytes(enc_rows * 2 * dec_d);
        let self_kv_bytes = f32_bytes(cap_batch * max_len * dec_kv);

        let mut cross_k_cache = Vec::with_capacity(num_layers);
        let mut cross_v_cache = Vec::with_capacity(num_layers);
        let mut self_k_cache = Vec::with_capacity(num_layers);
        let mut self_v_cache = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            cross_k_cache.push(device.buffer(cross_bytes)?);
            cross_v_cache.push(device.buffer(cross_bytes)?);
            self_k_cache.push(device.buffer(self_kv_bytes)?);
            self_v_cache.push(device.buffer(self_kv_bytes)?);
        }

        let mut linear_scratch = LinearScratchPool::new();
        let max_lin_in = cfg.encoder_config.hidden_size.max(dec_d).max(dec_i);
        let max_lin_out = vocab.max(2 * dec_i).max(2 * dec_d).max(dec_d + 2 * dec_kv);
        let step_rows = cap_batch * PROMPT_TOKEN_LEN;
        let gate_up_width = (2 * dec_i).max(dec_d + 2 * dec_kv);
        linear_scratch.ensure_capacity(device, enc_rows.max(step_rows), max_lin_out, max_lin_in)?;

        Ok(Self {
            bridged: device.buffer(cross_bytes)?,
            cross_kv_tmp: device.buffer(cross_kv_tmp_bytes)?,
            cross_k_cache,
            cross_v_cache,
            self_k_cache,
            self_v_cache,
            token_ids: device.buffer((step_rows * size_of::<u32>()).max(64))?,
            valid_enc_lens: device.buffer((cap_batch * size_of::<u32>()).max(64))?,
            dec_h: device.buffer(f32_bytes(step_rows * dec_d))?,
            dec_norm: device.buffer(f32_bytes(step_rows * dec_d))?,
            q_buf: device.buffer(f32_bytes(step_rows * dec_d))?,
            k_tmp: device.buffer(f32_bytes(step_rows * dec_kv))?,
            v_tmp: device.buffer(f32_bytes(step_rows * dec_kv))?,
            attn_out: device.buffer(f32_bytes(step_rows * dec_d))?,
            proj_out: device.buffer(f32_bytes(step_rows * dec_d))?,
            ffn_gate_up: device.buffer(f32_bytes(step_rows * gate_up_width))?,
            ffn_act: device.buffer(f32_bytes(step_rows * dec_i))?,
            last_h: device.buffer(f32_bytes(cap_batch * dec_d))?,
            last_norm: device.buffer(f32_bytes(cap_batch * dec_d))?,
            logits: device.buffer(f32_bytes(cap_batch * vocab))?,
            sampler: Sampler::new(device, vocab)?,
            linear_scratch,
            cap_enc_rows: enc_rows,
            cap_batch,
            max_length: max_len,
        })
    }

    /// Total GPU bytes currently owned by this decoder workspace (excluding `Sampler`).
    pub fn allocated_bytes(&self) -> u64 {
        let mut total = (self.bridged.len() + self.cross_kv_tmp.len()) as u64;
        for buf in self
            .cross_k_cache
            .iter()
            .chain(self.cross_v_cache.iter())
            .chain(self.self_k_cache.iter())
            .chain(self.self_v_cache.iter())
        {
            total += buf.len() as u64;
        }
        let step_bufs: [&Buffer; 14] = [
            &self.token_ids,
            &self.valid_enc_lens,
            &self.dec_h,
            &self.dec_norm,
            &self.q_buf,
            &self.k_tmp,
            &self.v_tmp,
            &self.attn_out,
            &self.proj_out,
            &self.ffn_gate_up,
            &self.ffn_act,
            &self.last_h,
            &self.last_norm,
            &self.logits,
        ];
        total
            + step_bufs.iter().map(|b| b.len() as u64).sum::<u64>()
            + self.linear_scratch.allocated_bytes()
    }

    /// Grow cross-KV caches and linear scratch when a batch exceeds `cap_enc_rows`.
    pub fn ensure_cross_capacity(
        &mut self,
        device: &Device,
        cfg: &CohereAsrV2Config,
        enc_rows: usize,
    ) -> Result<(), GpuError> {
        if enc_rows <= self.cap_enc_rows {
            return Ok(());
        }
        let dec_cfg = &cfg.decoder_config;
        let dec_d = dec_cfg.hidden_size;
        let dec_i = dec_cfg.intermediate_size;
        let dec_kv = dec_cfg.num_key_value_heads * dec_cfg.head_dim;
        let cross_bytes = (enc_rows * dec_d * size_of::<f32>()).max(64);
        let cross_kv_tmp_bytes = (enc_rows * 2 * dec_d * size_of::<f32>()).max(64);
        self.bridged = device.buffer(cross_bytes)?;
        self.cross_kv_tmp = device.buffer(cross_kv_tmp_bytes)?;
        for buf in &mut self.cross_k_cache {
            *buf = device.buffer(cross_bytes)?;
        }
        for buf in &mut self.cross_v_cache {
            *buf = device.buffer(cross_bytes)?;
        }
        let max_lin_in = cfg.encoder_config.hidden_size.max(dec_d).max(dec_i);
        let max_lin_out = cfg
            .vocab_size
            .max(2 * dec_i)
            .max(2 * dec_d)
            .max(dec_d + 2 * dec_kv);
        self.linear_scratch.ensure_capacity(
            device,
            enc_rows.max(self.cap_batch * PROMPT_TOKEN_LEN),
            max_lin_out,
            max_lin_in,
        )?;
        self.cap_enc_rows = enc_rows;
        Ok(())
    }

    /// Grow self-KV caches and step buffers when batched decoding exceeds `cap_batch`.
    pub fn ensure_batch_capacity(
        &mut self,
        device: &Device,
        cfg: &CohereAsrV2Config,
        batch_size: usize,
    ) -> Result<(), GpuError> {
        if batch_size <= self.cap_batch {
            return Ok(());
        }
        let dec_cfg = &cfg.decoder_config;
        let dec_d = dec_cfg.hidden_size;
        let dec_i = dec_cfg.intermediate_size;
        let dec_kv = dec_cfg.num_key_value_heads * dec_cfg.head_dim;
        let vocab = cfg.vocab_size;

        let f32_bytes = |elems: usize| (elems * size_of::<f32>()).max(64);
        let self_kv_bytes = f32_bytes(batch_size * self.max_length * dec_kv);
        for buf in &mut self.self_k_cache {
            *buf = device.buffer(self_kv_bytes)?;
        }
        for buf in &mut self.self_v_cache {
            *buf = device.buffer(self_kv_bytes)?;
        }

        let step_rows = batch_size * PROMPT_TOKEN_LEN;
        let gate_up_width = (2 * dec_i).max(dec_d + 2 * dec_kv);
        self.token_ids = device.buffer((step_rows * size_of::<u32>()).max(64))?;
        self.valid_enc_lens = device.buffer((batch_size * size_of::<u32>()).max(64))?;
        self.dec_h = device.buffer(f32_bytes(step_rows * dec_d))?;
        self.dec_norm = device.buffer(f32_bytes(step_rows * dec_d))?;
        self.q_buf = device.buffer(f32_bytes(step_rows * dec_d))?;
        self.k_tmp = device.buffer(f32_bytes(step_rows * dec_kv))?;
        self.v_tmp = device.buffer(f32_bytes(step_rows * dec_kv))?;
        self.attn_out = device.buffer(f32_bytes(step_rows * dec_d))?;
        self.proj_out = device.buffer(f32_bytes(step_rows * dec_d))?;
        self.ffn_gate_up = device.buffer(f32_bytes(step_rows * gate_up_width))?;
        self.ffn_act = device.buffer(f32_bytes(step_rows * dec_i))?;
        self.last_h = device.buffer(f32_bytes(batch_size * dec_d))?;
        self.last_norm = device.buffer(f32_bytes(batch_size * dec_d))?;
        self.logits = device.buffer(f32_bytes(batch_size * vocab))?;

        let max_lin_in = cfg.encoder_config.hidden_size.max(dec_d).max(dec_i);
        let max_lin_out = vocab.max(2 * dec_i).max(2 * dec_d).max(dec_d + 2 * dec_kv);
        self.linear_scratch.ensure_capacity(
            device,
            self.cap_enc_rows.max(step_rows),
            max_lin_out,
            max_lin_in,
        )?;
        self.cap_batch = batch_size;
        Ok(())
    }
}

/// Project `enc_final` (`[B * enc_seq_len, D_enc]`) through `encoder_bridge` and populate
/// the static per-layer cross-attention K (with per-head `k_norm`, NO RoPE) and V caches.
#[allow(clippy::too_many_arguments)]
pub fn encode_prepare_cross_kv(
    encoder: &Encoder<'_>,
    cfg: &CohereAsrV2Config,
    weights: &CohereAsrV2GpuWeights,
    enc_final: &Buffer,
    ws: &DecoderWorkspace,
    batch_size: usize,
    enc_seq_len: usize,
    allow_bf16_tensor_act: bool,
) -> Result<(), GpuError> {
    let dec_cfg = &cfg.decoder_config;
    let num_heads = dec_cfg.num_attention_heads;
    let head_dim = dec_cfg.head_dim;
    let eps = dec_cfg.rms_norm_eps as f32;
    let rope_theta = dec_cfg.rope_parameters.rope_theta as f32;
    let total_rows = batch_size * enc_seq_len;
    let scratch = ws.linear_scratch.as_linear_scratch();

    encode_cohere_linear(
        encoder,
        total_rows,
        enc_final,
        &weights.encoder_bridge,
        &ws.bridged,
        scratch,
        allow_bf16_tensor_act,
    )?;

    for (l, layer) in weights.decoder_layers.iter().enumerate() {
        match &layer.cross_kv {
            StackedCohereLinear::Stacked {
                linear,
                combined_bias_f32,
                ..
            } => {
                encode_cohere_linear(
                    encoder,
                    total_rows,
                    &ws.bridged,
                    linear,
                    &ws.cross_kv_tmp,
                    scratch,
                    allow_bf16_tensor_act,
                )?;
                encode_qkv_split_qk_rmsnorm_rope_f32(
                    encoder,
                    &QkvSplitQkRmsNormRopeLaunch {
                        batch_size,
                        seq_len: enc_seq_len,
                        num_q_heads: 0,
                        num_kv_heads: num_heads,
                        head_dim,
                        rotary_dim: 0,
                        pos_offset: 0,
                        eps,
                        rope_theta,
                        bias_dtype: ParamDtype::F32,
                        qkv: &ws.cross_kv_tmp,
                        qkv_bias: combined_bias_f32.as_ref(),
                        q_norm_weight: None,
                        k_norm_weight: &layer.cross_k_norm,
                        valid_lens: None,
                        q_out: None,
                        k_out: &ws.cross_k_cache[l],
                        v_out: &ws.cross_v_cache[l],
                    },
                )?;
            }
            StackedCohereLinear::Separate(parts) => {
                encode_cohere_linear(
                    encoder,
                    total_rows,
                    &ws.bridged,
                    &parts[0],
                    &ws.cross_k_cache[l],
                    scratch,
                    allow_bf16_tensor_act,
                )?;
                encode_qk_rmsnorm_rope_f32(
                    encoder,
                    &QkRmsNormRopeLaunch {
                        batch_size,
                        seq_len: enc_seq_len,
                        num_heads,
                        head_dim,
                        rotary_dim: 0,
                        pos_offset: 0,
                        eps,
                        rope_theta,
                        input_dtype: ParamDtype::F32,
                        weight_dtype: ParamDtype::F32,
                        x: &ws.cross_k_cache[l],
                        weight: &layer.cross_k_norm,
                        valid_lens: None,
                        cu_seqlens: None,
                        pos_offsets: None,
                        out: &ws.cross_k_cache[l],
                    },
                )?;
                encode_cohere_linear(
                    encoder,
                    total_rows,
                    &ws.bridged,
                    &parts[1],
                    &ws.cross_v_cache[l],
                    scratch,
                    allow_bf16_tensor_act,
                )?;
            }
        }
    }
    Ok(())
}

/// Outcome of autoregressive decoding for one audio chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeChunkOutcome {
    /// Completed normally (reached `eos_token_id` or `max_length`).
    Completed(Vec<u32>),
    /// Aborted early via `is_cancelled`.
    Cancelled,
}

/// Outcome of batched autoregressive decoding for `B` audio chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeBatchOutcome {
    /// Completed normally for every chunk in `0..B`.
    Completed(Vec<Vec<u32>>),
    /// Aborted early via `is_cancelled`.
    Cancelled,
}

/// Run autoregressive decoding for chunk `chunk_idx` inside a batched cross-KV cache.
///
/// Uses the 1-pass register-resident GQA causal attention and batched cross-attention kernels
/// at `B = 1` (supports arbitrary temperature and seed).
#[allow(clippy::too_many_arguments)]
pub fn decode_chunk(
    device: &Device,
    cfg: &CohereAsrV2Config,
    weights: &CohereAsrV2GpuWeights,
    ws: &mut DecoderWorkspace,
    chunk_idx: usize,
    enc_seq_len: usize,
    valid_enc_frames: usize,
    prompt_ids: [u32; PROMPT_TOKEN_LEN],
    max_length: usize,
    temperature: f64,
    seed: u64,
    allow_bf16_tensor_act: bool,
    is_cancelled: &mut dyn FnMut() -> bool,
) -> Result<DecodeChunkOutcome, GpuError> {
    if is_cancelled() {
        return Ok(DecodeChunkOutcome::Cancelled);
    }

    let eff_max_length = max_length
        .min(ws.max_length)
        .min(cfg.decoder_config.max_position_embeddings);
    if eff_max_length <= PROMPT_TOKEN_LEN {
        return Ok(DecodeChunkOutcome::Completed(Vec::new()));
    }

    ws.ensure_batch_capacity(device, cfg, 1)?;
    ws.valid_enc_lens
        .write_range(0, &(valid_enc_frames as u32).to_le_bytes())?;

    let sampling_params = SamplingParams {
        temperature: temperature as f32,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        suffix_repetition_length: 0,
    };
    let banned = BTreeSet::new();
    ws.sampler.reset(sampling_params, &banned, seed)?;

    let eos_id = cfg.eos_token_id;
    let dec_d = cfg.decoder_config.hidden_size;
    let cross_kv_offset_bytes = chunk_idx * enc_seq_len * dec_d * size_of::<f32>();

    let mut next_token = run_decoder_step_batched(
        device,
        cfg,
        weights,
        ws,
        1,
        PROMPT_TOKEN_LEN,
        &prompt_ids,
        0,
        enc_seq_len,
        cross_kv_offset_bytes,
        &[0],
        allow_bf16_tensor_act,
    )?[0];

    let mut generated = Vec::with_capacity(eff_max_length.saturating_sub(PROMPT_TOKEN_LEN));
    let mut pos = PROMPT_TOKEN_LEN;
    let mut rng_step = 1u64;

    while next_token != eos_id {
        generated.push(next_token);
        if PROMPT_TOKEN_LEN + generated.len() >= eff_max_length {
            break;
        }
        if is_cancelled() {
            return Ok(DecodeChunkOutcome::Cancelled);
        }
        next_token = run_decoder_step_batched(
            device,
            cfg,
            weights,
            ws,
            1,
            1,
            &[next_token],
            pos,
            enc_seq_len,
            cross_kv_offset_bytes,
            &[rng_step],
            allow_bf16_tensor_act,
        )?[0];
        pos += 1;
        rng_step += 1;
    }

    Ok(DecodeChunkOutcome::Completed(generated))
}

/// Run batched `M = B` greedy autoregressive decoding across `B` chunks (`0..B`)
/// simultaneously, reading decoder and `lm_head` weights ONCE per token step
/// (`RowRegime::Skinny` for `B in 2..=8`) and amortizing `encoder.finish()` by `B×`.
#[allow(clippy::too_many_arguments)]
pub fn decode_chunks_batched_greedy(
    device: &Device,
    cfg: &CohereAsrV2Config,
    weights: &CohereAsrV2GpuWeights,
    ws: &mut DecoderWorkspace,
    enc_seq_len: usize,
    valid_enc_frames: &[usize],
    prompts: &[[u32; PROMPT_TOKEN_LEN]],
    max_length: usize,
    allow_bf16_tensor_act: bool,
    is_cancelled: &mut dyn FnMut() -> bool,
) -> Result<DecodeBatchOutcome, GpuError> {
    let b = prompts.len();
    debug_assert_eq!(b, valid_enc_frames.len());
    if b == 0 {
        return Ok(DecodeBatchOutcome::Completed(Vec::new()));
    }
    if is_cancelled() {
        return Ok(DecodeBatchOutcome::Cancelled);
    }

    let eff_max_length = max_length
        .min(ws.max_length)
        .min(cfg.decoder_config.max_position_embeddings);
    if eff_max_length <= PROMPT_TOKEN_LEN {
        return Ok(DecodeBatchOutcome::Completed(vec![Vec::new(); b]));
    }

    ws.ensure_batch_capacity(device, cfg, b)?;
    let mut vl_bytes = Vec::with_capacity(b * size_of::<u32>());
    for &vf in valid_enc_frames {
        vl_bytes.extend_from_slice(&(vf as u32).to_le_bytes());
    }
    ws.valid_enc_lens.write_range(0, &vl_bytes)?;

    let sampling_params = SamplingParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        suffix_repetition_length: 0,
    };
    let banned = BTreeSet::new();
    ws.sampler.reset(sampling_params, &banned, 0)?;

    let eos_id = cfg.eos_token_id;
    let mut flat_prompts = Vec::with_capacity(b * PROMPT_TOKEN_LEN);
    for p in prompts {
        flat_prompts.extend_from_slice(p);
    }
    let steps_zero = vec![0u64; b];
    let mut next_tokens = run_decoder_step_batched(
        device,
        cfg,
        weights,
        ws,
        b,
        PROMPT_TOKEN_LEN,
        &flat_prompts,
        0,
        enc_seq_len,
        0,
        &steps_zero,
        allow_bf16_tensor_act,
    )?;

    let max_gen = eff_max_length.saturating_sub(PROMPT_TOKEN_LEN);
    let mut generated: Vec<Vec<u32>> = (0..b).map(|_| Vec::with_capacity(max_gen)).collect();
    let mut finished = vec![false; b];
    let mut active_remaining = 0usize;
    for i in 0..b {
        if next_tokens[i] == eos_id {
            finished[i] = true;
        } else {
            generated[i].push(next_tokens[i]);
            if generated[i].len() >= max_gen {
                finished[i] = true;
            } else {
                active_remaining += 1;
            }
        }
    }

    let mut pos = PROMPT_TOKEN_LEN;
    let mut rng_step = 1u64;

    while active_remaining > 0 {
        if is_cancelled() {
            return Ok(DecodeBatchOutcome::Cancelled);
        }
        let steps = vec![rng_step; b];
        let drawn = run_decoder_step_batched(
            device,
            cfg,
            weights,
            ws,
            b,
            1,
            &next_tokens,
            pos,
            enc_seq_len,
            0,
            &steps,
            allow_bf16_tensor_act,
        )?;
        active_remaining = 0;
        for i in 0..b {
            if finished[i] {
                next_tokens[i] = eos_id;
                continue;
            }
            let tok = drawn[i];
            if tok == eos_id {
                finished[i] = true;
                next_tokens[i] = eos_id;
            } else {
                generated[i].push(tok);
                next_tokens[i] = tok;
                if generated[i].len() >= max_gen {
                    finished[i] = true;
                } else {
                    active_remaining += 1;
                }
            }
        }
        pos += 1;
        rng_step += 1;
    }

    Ok(DecodeBatchOutcome::Completed(generated))
}

#[allow(clippy::too_many_arguments)]
fn run_decoder_step_batched(
    device: &Device,
    cfg: &CohereAsrV2Config,
    weights: &CohereAsrV2GpuWeights,
    ws: &mut DecoderWorkspace,
    batch_size: usize,
    q_len: usize,
    tokens: &[u32],
    pos: usize,
    enc_seq_len: usize,
    cross_kv_offset_bytes: usize,
    rng_steps: &[u64],
    allow_bf16_tensor_act: bool,
) -> Result<Vec<u32>, GpuError> {
    let total_rows = batch_size * q_len;
    debug_assert_eq!(tokens.len(), total_rows);
    debug_assert_eq!(rng_steps.len(), batch_size);

    let dec_cfg = &cfg.decoder_config;
    let dec_d = dec_cfg.hidden_size;
    let num_heads = dec_cfg.num_attention_heads;
    let num_kv_heads = dec_cfg.num_key_value_heads;
    let head_dim = dec_cfg.head_dim;
    let eps = dec_cfg.rms_norm_eps as f32;
    let rope_theta = dec_cfg.rope_parameters.rope_theta as f32;
    let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
    let vocab = cfg.vocab_size;

    let mut tok_bytes = Vec::with_capacity(std::mem::size_of_val(tokens));
    for &t in tokens {
        tok_bytes.extend_from_slice(&t.to_le_bytes());
    }
    ws.token_ids.write_range(0, &tok_bytes)?;

    let encoder = device.encode()?;
    let scratch = ws.linear_scratch.as_linear_scratch();

    // 1. Token embedding gather (row-major tied table).
    encode_embed_gather(
        &encoder,
        total_rows,
        vocab,
        dec_d,
        weights.token_embedding.as_embed_weight(),
        &ws.token_ids,
        &ws.dec_h,
    )?;

    // 2. Decoder layers `0..num_decoder_layers`.
    for (l, layer) in weights.decoder_layers.iter().enumerate() {
        // 2a. Causal GQA self-attention (`8:4`, per-head QK-RMSNorm + NeoX RoPE).
        encode_rmsnorm(
            &encoder,
            &ws.dec_h,
            &layer.self_norm,
            &ws.dec_norm,
            dec_d,
            total_rows,
            eps,
        )?;
        match &layer.self_qkv {
            StackedCohereLinear::Stacked { linear, .. } => {
                encode_cohere_linear(
                    &encoder,
                    total_rows,
                    &ws.dec_norm,
                    linear,
                    &ws.ffn_gate_up,
                    scratch,
                    allow_bf16_tensor_act,
                )?;
                encode_decoder_self_qkv_prep_f32(
                    &encoder,
                    &DecoderSelfQkvPrepLaunch {
                        batch_size,
                        q_len,
                        num_q_heads: num_heads,
                        num_kv_heads,
                        head_dim,
                        pos,
                        max_seq: ws.max_length,
                        eps,
                        rope_theta,
                        qkv: &ws.ffn_gate_up,
                        q_norm_weight: &layer.self_q_norm,
                        k_norm_weight: &layer.self_k_norm,
                        q_out: &ws.q_buf,
                        k_cache: &ws.self_k_cache[l],
                        v_cache: &ws.self_v_cache[l],
                    },
                )?;
            }
            StackedCohereLinear::Separate(parts) => {
                encode_cohere_linear(
                    &encoder,
                    total_rows,
                    &ws.dec_norm,
                    &parts[0],
                    &ws.q_buf,
                    scratch,
                    allow_bf16_tensor_act,
                )?;
                encode_cohere_linear(
                    &encoder,
                    total_rows,
                    &ws.dec_norm,
                    &parts[1],
                    &ws.k_tmp,
                    scratch,
                    allow_bf16_tensor_act,
                )?;
                encode_cohere_linear(
                    &encoder,
                    total_rows,
                    &ws.dec_norm,
                    &parts[2],
                    &ws.v_tmp,
                    scratch,
                    allow_bf16_tensor_act,
                )?;
                encode_qk_rmsnorm_rope_f32(
                    &encoder,
                    &QkRmsNormRopeLaunch {
                        batch_size,
                        seq_len: q_len,
                        num_heads,
                        head_dim,
                        rotary_dim: head_dim,
                        pos_offset: pos,
                        eps,
                        rope_theta,
                        input_dtype: ParamDtype::F32,
                        weight_dtype: ParamDtype::F32,
                        x: &ws.q_buf,
                        weight: &layer.self_q_norm,
                        valid_lens: None,
                        cu_seqlens: None,
                        pos_offsets: None,
                        out: &ws.q_buf,
                    },
                )?;
                encode_self_kv_cache_write_f32(
                    &encoder,
                    &SelfKvCacheWriteLaunch {
                        batch_size,
                        q_len,
                        num_kv_heads,
                        head_dim,
                        pos,
                        max_seq: ws.max_length,
                        eps,
                        rope_theta,
                        k_in: &ws.k_tmp,
                        v_in: &ws.v_tmp,
                        k_norm_weight: &layer.self_k_norm,
                        k_cache: &ws.self_k_cache[l],
                        v_cache: &ws.self_v_cache[l],
                    },
                )?;
            }
        }
        encode_decode_causal_attn_online_f32(
            &encoder,
            &DecodeCausalAttnLaunch {
                batch_size,
                q_len,
                num_q_heads: num_heads,
                num_kv_heads,
                head_dim,
                pos,
                max_seq: ws.max_length,
                scale: attn_scale,
                q: &ws.q_buf,
                k_cache: &ws.self_k_cache[l],
                v_cache: &ws.self_v_cache[l],
                out: &ws.attn_out,
            },
        )?;
        encode_cohere_linear(
            &encoder,
            total_rows,
            &ws.attn_out,
            &layer.self_o,
            &ws.proj_out,
            scratch,
            allow_bf16_tensor_act,
        )?;
        encode_bias_add_scale_residual_f32(
            &encoder,
            &BiasResidualLaunch {
                batch_size,
                seq_len: q_len,
                cols: dec_d,
                bias_dtype: ParamDtype::F32,
                scale: 1.0,
                x: &ws.proj_out,
                bias: None,
                residual: Some(&ws.dec_h),
                valid_lens: None,
                out: &ws.dec_h,
            },
        )?;

        // 2b. Cross-attention (`8:8`, per-head QK-RMSNorm, NO RoPE, cached static K/V).
        encode_rmsnorm(
            &encoder,
            &ws.dec_h,
            &layer.cross_norm,
            &ws.dec_norm,
            dec_d,
            total_rows,
            eps,
        )?;
        encode_cohere_linear(
            &encoder,
            total_rows,
            &ws.dec_norm,
            &layer.cross_q,
            &ws.q_buf,
            scratch,
            allow_bf16_tensor_act,
        )?;
        encode_qk_rmsnorm_rope_f32(
            &encoder,
            &QkRmsNormRopeLaunch {
                batch_size,
                seq_len: q_len,
                num_heads,
                head_dim,
                rotary_dim: 0,
                pos_offset: 0,
                eps,
                rope_theta,
                input_dtype: ParamDtype::F32,
                weight_dtype: ParamDtype::F32,
                x: &ws.q_buf,
                weight: &layer.cross_q_norm,
                valid_lens: None,
                cu_seqlens: None,
                pos_offsets: None,
                out: &ws.q_buf,
            },
        )?;
        let cross_k_view;
        let cross_v_view;
        let (cross_k_buf, cross_v_buf) = if cross_kv_offset_bytes == 0 {
            (&ws.cross_k_cache[l], &ws.cross_v_cache[l])
        } else {
            let chunk_elems = batch_size * enc_seq_len * dec_d;
            let start_row = cross_kv_offset_bytes / (dec_d * size_of::<f32>());
            cross_k_view = ws.cross_k_cache[l].f32_rows(start_row, chunk_elems / dec_d, dec_d)?;
            cross_v_view = ws.cross_v_cache[l].f32_rows(start_row, chunk_elems / dec_d, dec_d)?;
            (&cross_k_view, &cross_v_view)
        };
        encode_decode_cross_attn_batched_f32(
            &encoder,
            &DecodeCrossAttnLaunch {
                batch_size,
                q_len,
                enc_seq_len,
                num_heads,
                head_dim,
                scale: attn_scale,
                q: &ws.q_buf,
                k_cache: cross_k_buf,
                v_cache: cross_v_buf,
                valid_kv_lens: &ws.valid_enc_lens,
                out: &ws.attn_out,
            },
        )?;
        encode_cohere_linear(
            &encoder,
            total_rows,
            &ws.attn_out,
            &layer.cross_o,
            &ws.proj_out,
            scratch,
            allow_bf16_tensor_act,
        )?;
        encode_bias_add_scale_residual_f32(
            &encoder,
            &BiasResidualLaunch {
                batch_size,
                seq_len: q_len,
                cols: dec_d,
                bias_dtype: ParamDtype::F32,
                scale: 1.0,
                x: &ws.proj_out,
                bias: None,
                residual: Some(&ws.dec_h),
                valid_lens: None,
                out: &ws.dec_h,
            },
        )?;

        // 2c. SwiGLU FFN (`mlp_bias = false`, `scale = 1.0`).
        encode_rmsnorm(
            &encoder,
            &ws.dec_h,
            &layer.ffn_norm,
            &ws.dec_norm,
            dec_d,
            total_rows,
            eps,
        )?;
        encode_cohere_swiglu_down(
            &encoder,
            total_rows,
            dec_cfg.intermediate_size,
            &ws.dec_norm,
            &layer.ffn_gate_up,
            &layer.ffn_down,
            &ws.ffn_gate_up,
            &ws.ffn_act,
            &ws.proj_out,
            &ws.linear_scratch,
            allow_bf16_tensor_act,
        )?;
        encode_bias_add_scale_residual_f32(
            &encoder,
            &BiasResidualLaunch {
                batch_size,
                seq_len: q_len,
                cols: dec_d,
                bias_dtype: ParamDtype::F32,
                scale: 1.0,
                x: &ws.proj_out,
                bias: None,
                residual: Some(&ws.dec_h),
                valid_lens: None,
                out: &ws.dec_h,
            },
        )?;
    }

    // 3. Final RMSNorm on last token row per sequence (`q_len - 1`) + tied `lm_head` (`M = B`).
    let norm_in = if q_len == 1 {
        &ws.dec_h
    } else {
        encode_gather_strided_rows_f32(
            &encoder,
            batch_size,
            q_len,
            q_len - 1,
            dec_d,
            &ws.dec_h,
            &ws.last_h,
        )?;
        &ws.last_h
    };
    encode_rmsnorm(
        &encoder,
        norm_in,
        &weights.decoder_final_norm,
        &ws.last_norm,
        dec_d,
        batch_size,
        eps,
    )?;
    encode_cohere_linear(
        &encoder,
        batch_size,
        &ws.last_norm,
        &weights.token_embedding,
        &ws.logits,
        scratch,
        allow_bf16_tensor_act,
    )?;

    // 4. GPU token draw (`B = 1` uses standard single-row slot; `B > 1` uses batched row draw).
    if batch_size == 1 {
        ws.sampler.encode(&encoder, &ws.logits, rng_steps[0])?;
        encoder.finish()?;
        Ok(vec![ws.sampler.chosen()?])
    } else {
        ws.sampler
            .encode_draw_rows_with_steps(&encoder, &ws.logits, 0, rng_steps)?;
        encoder.finish()?;
        let outcomes = ws.sampler.read_draw_rows_outcomes(batch_size)?;
        let mut drawn = Vec::with_capacity(batch_size);
        for outcome in outcomes {
            drawn.push(outcome?);
        }
        Ok(drawn)
    }
}
