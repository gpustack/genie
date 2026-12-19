#![forbid(unsafe_code)]

//! `encoder_bridge`, once-per-chunk static cross-attention K/V projection, and
//! single-encoder autoregressive GQA Transformer decoder (`transf_decoder._decoder`).

use std::collections::BTreeSet;
use std::mem::size_of;

use metal::nn::{
    encode_attention, encode_bias_add_scale_residual_f32, encode_cross_attn_f32,
    encode_embed_gather, encode_qk_rmsnorm_rope_f32, encode_rmsnorm, encode_swiglu_bias_f32,
    AttentionShape, BiasResidualLaunch, Buffer, CrossAttnArgs, Device, Encoder, GpuError,
    ParamDtype, QkRmsNormRopeLaunch, SwigluBiasLaunch,
};
use sampling::{Params as SamplingParams, Sampler};

use crate::config::CohereAsrV2Config;
use crate::encoder::{encode_cohere_linear, linear_scratch_bytes, LinearScratchPool};
use crate::weights::CohereAsrV2GpuWeights;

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
    let self_kv_bytes = f32_bytes(max_len.saturating_mul(dec_kv));

    let max_lin_in = cfg.encoder_config.hidden_size.max(dec_d).max(dec_i);
    let max_lin_out = vocab.max(dec_i).max(dec_d);
    let scratch_bytes =
        linear_scratch_bytes(enc_rows.max(PROMPT_TOKEN_LEN), max_lin_out, max_lin_in) as u64;

    let mut total = 0u64;
    // `bridged` + `2 * num_layers` cross-KV caches + `2 * num_layers` self-KV caches.
    total = total.saturating_add(cross_bytes);
    total = total.saturating_add(2u64.saturating_mul(num_layers).saturating_mul(cross_bytes));
    total = total.saturating_add(
        2u64.saturating_mul(num_layers)
            .saturating_mul(self_kv_bytes),
    );
    // Step buffers: `token_ids`, 5 × `[PROMPT_TOKEN_LEN, dec_d]`, `k_tmp`, 3 × `[PROMPT_TOKEN_LEN, dec_i]`, `last_norm`, `logits`.
    total = total.saturating_add((PROMPT_TOKEN_LEN * size_of::<u32>()).max(64) as u64);
    total = total
        .saturating_add(5u64.saturating_mul(f32_bytes(PROMPT_TOKEN_LEN.saturating_mul(dec_d))));
    total = total.saturating_add(f32_bytes(PROMPT_TOKEN_LEN.saturating_mul(dec_kv)));
    total = total
        .saturating_add(3u64.saturating_mul(f32_bytes(PROMPT_TOKEN_LEN.saturating_mul(dec_i))));
    total = total.saturating_add(f32_bytes(dec_d));
    total = total.saturating_add(f32_bytes(vocab));
    total = total.saturating_add(scratch_bytes);
    total
}

/// Reusable GPU workspace for `encoder_bridge`, static cross-KV caches, and
/// autoregressive decoding.
pub struct DecoderWorkspace {
    pub bridged: Buffer,
    pub cross_k_cache: Vec<Buffer>,
    pub cross_v_cache: Vec<Buffer>,
    pub self_k_cache: Vec<Buffer>,
    pub self_v_cache: Vec<Buffer>,
    pub token_ids: Buffer,
    pub dec_h: Buffer,
    pub dec_norm: Buffer,
    pub q_buf: Buffer,
    pub k_tmp: Buffer,
    pub attn_out: Buffer,
    pub proj_out: Buffer,
    pub ffn_gate: Buffer,
    pub ffn_up: Buffer,
    pub ffn_act: Buffer,
    pub last_norm: Buffer,
    pub logits: Buffer,
    pub sampler: Sampler,
    pub linear_scratch: LinearScratchPool,
    cap_enc_rows: usize,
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
        let dec_cfg = &cfg.decoder_config;
        let dec_d = dec_cfg.hidden_size;
        let dec_i = dec_cfg.intermediate_size;
        let dec_kv = dec_cfg.num_key_value_heads * dec_cfg.head_dim;
        let num_layers = dec_cfg.num_hidden_layers;
        let vocab = cfg.vocab_size;

        let f32_bytes = |elems: usize| (elems * size_of::<f32>()).max(64);
        let cross_bytes = f32_bytes(enc_rows * dec_d);
        let self_kv_bytes = f32_bytes(max_len * dec_kv);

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
        let max_lin_out = vocab.max(dec_i).max(dec_d);
        linear_scratch.ensure_capacity(
            device,
            enc_rows.max(PROMPT_TOKEN_LEN),
            max_lin_out,
            max_lin_in,
        )?;

        Ok(Self {
            bridged: device.buffer(cross_bytes)?,
            cross_k_cache,
            cross_v_cache,
            self_k_cache,
            self_v_cache,
            token_ids: device.buffer((PROMPT_TOKEN_LEN * size_of::<u32>()).max(64))?,
            dec_h: device.buffer(f32_bytes(PROMPT_TOKEN_LEN * dec_d))?,
            dec_norm: device.buffer(f32_bytes(PROMPT_TOKEN_LEN * dec_d))?,
            q_buf: device.buffer(f32_bytes(PROMPT_TOKEN_LEN * dec_d))?,
            k_tmp: device.buffer(f32_bytes(PROMPT_TOKEN_LEN * dec_kv))?,
            attn_out: device.buffer(f32_bytes(PROMPT_TOKEN_LEN * dec_d))?,
            proj_out: device.buffer(f32_bytes(PROMPT_TOKEN_LEN * dec_d))?,
            ffn_gate: device.buffer(f32_bytes(PROMPT_TOKEN_LEN * dec_i))?,
            ffn_up: device.buffer(f32_bytes(PROMPT_TOKEN_LEN * dec_i))?,
            ffn_act: device.buffer(f32_bytes(PROMPT_TOKEN_LEN * dec_i))?,
            last_norm: device.buffer(f32_bytes(dec_d))?,
            logits: device.buffer(f32_bytes(vocab))?,
            sampler: Sampler::new(device, vocab)?,
            linear_scratch,
            cap_enc_rows: enc_rows,
            max_length: max_len,
        })
    }

    /// Total GPU bytes currently owned by this decoder workspace (excluding `Sampler`).
    pub fn allocated_bytes(&self) -> u64 {
        let mut total = self.bridged.len() as u64;
        for buf in self
            .cross_k_cache
            .iter()
            .chain(self.cross_v_cache.iter())
            .chain(self.self_k_cache.iter())
            .chain(self.self_v_cache.iter())
        {
            total += buf.len() as u64;
        }
        let step_bufs: [&Buffer; 12] = [
            &self.token_ids,
            &self.dec_h,
            &self.dec_norm,
            &self.q_buf,
            &self.k_tmp,
            &self.attn_out,
            &self.proj_out,
            &self.ffn_gate,
            &self.ffn_up,
            &self.ffn_act,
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
        let cross_bytes = (enc_rows * dec_d * size_of::<f32>()).max(64);
        self.bridged = device.buffer(cross_bytes)?;
        for buf in &mut self.cross_k_cache {
            *buf = device.buffer(cross_bytes)?;
        }
        for buf in &mut self.cross_v_cache {
            *buf = device.buffer(cross_bytes)?;
        }
        let max_lin_in = cfg.encoder_config.hidden_size.max(dec_d).max(dec_i);
        let max_lin_out = cfg.vocab_size.max(dec_i).max(dec_d);
        self.linear_scratch.ensure_capacity(
            device,
            enc_rows.max(PROMPT_TOKEN_LEN),
            max_lin_out,
            max_lin_in,
        )?;
        self.cap_enc_rows = enc_rows;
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
        encode_cohere_linear(
            encoder,
            total_rows,
            &ws.bridged,
            &layer.cross_k,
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
                rotary_dim: 0, // Cross-attention applies per-head QK-RMSNorm only (NO RoPE).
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
            &layer.cross_v,
            &ws.cross_v_cache[l],
            scratch,
            allow_bf16_tensor_act,
        )?;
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

/// Run autoregressive decoding for chunk `chunk_idx` inside a batched cross-KV cache.
///
/// - Prefills the 6-token prompt at `pos = 0..6` in one command buffer.
/// - Decodes 1 token per command buffer (including `lm_head` + GPU `Sampler`) until
///   `eos_token_id` or `PROMPT_TOKEN_LEN + generated.len() >= max_length`.
/// - Checks `is_cancelled()` before prefill and before every autoregressive token step.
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

    // Step 0: Prefill 6 prompt tokens at `pos = 0`.
    let mut next_token = run_decoder_step(
        device,
        cfg,
        weights,
        ws,
        &prompt_ids,
        0,
        valid_enc_frames,
        cross_kv_offset_bytes,
        0,
        allow_bf16_tensor_act,
    )?;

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
        next_token = run_decoder_step(
            device,
            cfg,
            weights,
            ws,
            &[next_token],
            pos,
            valid_enc_frames,
            cross_kv_offset_bytes,
            rng_step,
            allow_bf16_tensor_act,
        )?;
        pos += 1;
        rng_step += 1;
    }

    Ok(DecodeChunkOutcome::Completed(generated))
}

#[allow(clippy::too_many_arguments)]
fn run_decoder_step(
    device: &Device,
    cfg: &CohereAsrV2Config,
    weights: &CohereAsrV2GpuWeights,
    ws: &mut DecoderWorkspace,
    tokens: &[u32],
    pos: usize,
    valid_enc_frames: usize,
    cross_kv_offset_bytes: usize,
    rng_step: u64,
    allow_bf16_tensor_act: bool,
) -> Result<u32, GpuError> {
    let token_count = tokens.len();
    let dec_cfg = &cfg.decoder_config;
    let dec_d = dec_cfg.hidden_size;
    let num_heads = dec_cfg.num_attention_heads;
    let num_kv_heads = dec_cfg.num_key_value_heads;
    let head_dim = dec_cfg.head_dim;
    let dec_kv = num_kv_heads * head_dim;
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
        token_count,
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
            token_count,
            eps,
        )?;
        encode_cohere_linear(
            &encoder,
            token_count,
            &ws.dec_norm,
            &layer.self_q,
            &ws.q_buf,
            scratch,
            allow_bf16_tensor_act,
        )?;
        let k_dst = ws.self_k_cache[l].f32_rows(pos, token_count, dec_kv)?;
        let v_dst = ws.self_v_cache[l].f32_rows(pos, token_count, dec_kv)?;
        encode_cohere_linear(
            &encoder,
            token_count,
            &ws.dec_norm,
            &layer.self_k,
            &ws.k_tmp,
            scratch,
            allow_bf16_tensor_act,
        )?;
        encode_cohere_linear(
            &encoder,
            token_count,
            &ws.dec_norm,
            &layer.self_v,
            &v_dst,
            scratch,
            allow_bf16_tensor_act,
        )?;
        encode_qk_rmsnorm_rope_f32(
            &encoder,
            &QkRmsNormRopeLaunch {
                batch_size: 1,
                seq_len: token_count,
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
        encode_qk_rmsnorm_rope_f32(
            &encoder,
            &QkRmsNormRopeLaunch {
                batch_size: 1,
                seq_len: token_count,
                num_heads: num_kv_heads,
                head_dim,
                rotary_dim: head_dim,
                pos_offset: pos,
                eps,
                rope_theta,
                input_dtype: ParamDtype::F32,
                weight_dtype: ParamDtype::F32,
                x: &ws.k_tmp,
                weight: &layer.self_k_norm,
                valid_lens: None,
                cu_seqlens: None,
                pos_offsets: None,
                out: &k_dst,
            },
        )?;
        let attn_shape = AttentionShape::new(
            token_count,
            num_heads,
            head_dim,
            num_kv_heads,
            pos,
            ws.max_length,
            attn_scale,
        )?;
        encode_attention(
            &encoder,
            attn_shape,
            &ws.q_buf,
            &ws.self_k_cache[l],
            &ws.self_v_cache[l],
            &ws.attn_out,
        )?;
        encode_cohere_linear(
            &encoder,
            token_count,
            &ws.attn_out,
            &layer.self_o,
            &ws.proj_out,
            scratch,
            allow_bf16_tensor_act,
        )?;
        encode_bias_add_scale_residual_f32(
            &encoder,
            &BiasResidualLaunch {
                batch_size: 1,
                seq_len: token_count,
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
            token_count,
            eps,
        )?;
        encode_cohere_linear(
            &encoder,
            token_count,
            &ws.dec_norm,
            &layer.cross_q,
            &ws.q_buf,
            scratch,
            allow_bf16_tensor_act,
        )?;
        encode_qk_rmsnorm_rope_f32(
            &encoder,
            &QkRmsNormRopeLaunch {
                batch_size: 1,
                seq_len: token_count,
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
        let cross_args = CrossAttnArgs::new(token_count, valid_enc_frames, num_heads, head_dim)?
            .with_offsets(0, cross_kv_offset_bytes, cross_kv_offset_bytes, 0);
        encode_cross_attn_f32(
            &encoder,
            cross_args,
            &ws.q_buf,
            &ws.cross_k_cache[l],
            &ws.cross_v_cache[l],
            &ws.attn_out,
        )?;
        encode_cohere_linear(
            &encoder,
            token_count,
            &ws.attn_out,
            &layer.cross_o,
            &ws.proj_out,
            scratch,
            allow_bf16_tensor_act,
        )?;
        encode_bias_add_scale_residual_f32(
            &encoder,
            &BiasResidualLaunch {
                batch_size: 1,
                seq_len: token_count,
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
            token_count,
            eps,
        )?;
        encode_cohere_linear(
            &encoder,
            token_count,
            &ws.dec_norm,
            &layer.ffn_gate,
            &ws.ffn_gate,
            scratch,
            allow_bf16_tensor_act,
        )?;
        encode_cohere_linear(
            &encoder,
            token_count,
            &ws.dec_norm,
            &layer.ffn_up,
            &ws.ffn_up,
            scratch,
            allow_bf16_tensor_act,
        )?;
        encode_swiglu_bias_f32(
            &encoder,
            &SwigluBiasLaunch {
                rows: token_count,
                cols: dec_cfg.intermediate_size,
                gate_bias_dtype: ParamDtype::F32,
                up_bias_dtype: ParamDtype::F32,
                gate: &ws.ffn_gate,
                up: &ws.ffn_up,
                gate_bias: None,
                up_bias: None,
                out: &ws.ffn_act,
            },
        )?;
        encode_cohere_linear(
            &encoder,
            token_count,
            &ws.ffn_act,
            &layer.ffn_down,
            &ws.proj_out,
            scratch,
            allow_bf16_tensor_act,
        )?;
        encode_bias_add_scale_residual_f32(
            &encoder,
            &BiasResidualLaunch {
                batch_size: 1,
                seq_len: token_count,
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

    // 3. Final RMSNorm on last token row (`token_count - 1`) + tied `lm_head` (`M = 1`, no scaling).
    let last_h = ws.dec_h.f32_rows(token_count - 1, 1, dec_d)?;
    encode_rmsnorm(
        &encoder,
        &last_h,
        &weights.decoder_final_norm,
        &ws.last_norm,
        dec_d,
        1,
        eps,
    )?;
    encode_cohere_linear(
        &encoder,
        1,
        &ws.last_norm,
        &weights.token_embedding,
        &ws.logits,
        scratch,
        allow_bf16_tensor_act,
    )?;

    // 4. GPU token draw (greedy argmax when `temperature == 0.0`, else temperature sampling).
    ws.sampler.encode(&encoder, &ws.logits, rng_step)?;
    encoder.finish()?;
    ws.sampler.chosen()
}
