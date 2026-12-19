#![forbid(unsafe_code)]

//! High-level `CohereAsrV2Model` runtime, kernel collection, batched multi-chunk
//! transcription, and standalone encoder-only forced alignment.

use std::mem::size_of;
use std::path::Path;

use audio::{
    decode_audio_with_options, join_chunk_texts, split_audio_chunks_with_config, AudioChunk,
    AudioError, ChunkConfig, CohereAsrFeatureExtractor, DecodeOptions, LogMelConfig,
    LogMelFeatures,
};
use metal::nn::{
    required_conformer_kernels, required_cross_attn_kernels, required_embed_kernels,
    required_linear_kernels, BidirAttnSchedule, Device, EmbedWeightFormat, GpuError, HardwareTier,
    WeightFormat, ATTENTION_KERNEL, RMSNORM_KERNEL,
};
use thiserror::Error;

use crate::alignment::{
    align_chunk, align_text_across_chunks, build_segments, round_2dp, SegmentTimestamp,
    WordTimestamp,
};
use crate::config::{
    CohereAsrV2Config, CohereAsrV2GenerationConfig, CohereAsrV2ProcessorConfig, CohereConfigError,
    TimestampResolution, TranscriptMode,
};
use crate::decoder::{decode_chunk, encode_prepare_cross_kv, DecodeChunkOutcome, DecoderWorkspace};
use crate::encoder::{
    encode_fastconformer_batch, prepare_mel_batch, EncoderBatchOutput, EncoderRunMode,
    EncoderWorkspace,
};
use crate::tokenizer::{CohereAsrV2AlignmentTokenizer, CohereAsrV2Tokenizer, CohereTokenizerError};
use crate::weights::{
    CohereAsrV2GpuWeights, CohereAsrV2Weights, CohereWeightsError, ShardAlignmentSummary,
};

/// Default maximum number of audio chunks encoded together in one GPU pass (`4 × 35 s = 140 s`).
pub const DEFAULT_MAX_BATCH_CHUNKS: usize = 4;

/// Errors returned by [`CohereAsrV2Model`] operations.
#[derive(Debug, Error)]
pub enum CohereModelError {
    #[error(transparent)]
    Config(#[from] CohereConfigError),
    #[error(transparent)]
    Tokenizer(#[from] CohereTokenizerError),
    #[error(transparent)]
    Weights(#[from] CohereWeightsError),
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error("Metal GPU error: {0}")]
    Gpu(#[from] GpuError),
    #[error("invalid argument: {reason}")]
    InvalidArgument { reason: String },
    #[error("request cancelled")]
    Cancelled,
}

/// Runtime options passed to [`CohereAsrV2Model::open_with_options`].
#[derive(Debug, Clone)]
pub struct CohereRuntimeOptions {
    /// Maximum number of audio chunks batched per FastConformer encoder pass.
    pub max_batch_chunks: usize,
    /// Bidirectional attention schedule. Defaults to [`BidirAttnSchedule::ExactOnline`]
    /// for 100.0% FP32 parity against `transformers` SDPA.
    pub bidir_schedule: BidirAttnSchedule,
    /// Allow BF16 activation casting into Apple10 `Bf16Tensor` linear kernels.
    /// Defaults to `false` (routes `BF16` weights through `Bf16Mma` preserving full
    /// FP32 activations, matching `dtype=torch.float32` 100.0% on both Nano and 2.0).
    pub allow_bf16_tensor_act: bool,
}

impl Default for CohereRuntimeOptions {
    fn default() -> Self {
        Self {
            max_batch_chunks: DEFAULT_MAX_BATCH_CHUNKS,
            bidir_schedule: BidirAttnSchedule::ExactOnline,
            allow_bf16_tensor_act: false,
        }
    }
}

/// Options for one transcription call.
#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    /// Optional ISO-639-1 language (`"en"`, `"zh"`, ...); `None` uses `<|unklang|>`.
    pub language: Option<String>,
    pub transcript_mode: TranscriptMode,
    /// `0.0` for deterministic greedy argmax; `(0.0, 1.0]` for temperature sampling.
    pub temperature: f64,
    pub seed: u64,
    /// Compute word timestamps (`aux_ctc`) during the encoder pass.
    pub include_timestamps: bool,
    /// Build sentence/clause [`SegmentTimestamp`] cues when `true`.
    pub include_segments: bool,
    pub timestamp_resolution: TimestampResolution,
    /// Feature-extractor dither (`0.0` deterministic default; `1e-5` to match upstream noisy default).
    pub dither: f32,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            transcript_mode: TranscriptMode::Verbatim,
            temperature: 0.0,
            seed: 0,
            include_timestamps: false,
            include_segments: false,
            timestamp_resolution: TimestampResolution::Ms10,
            dither: 0.0,
        }
    }
}

/// Options for standalone encoder-only forced alignment.
#[derive(Debug, Clone)]
pub struct AlignOptions {
    pub language: Option<String>,
    pub timestamp_resolution: TimestampResolution,
    pub dither: f32,
}

impl Default for AlignOptions {
    fn default() -> Self {
        Self {
            language: None,
            timestamp_resolution: TimestampResolution::Ms10,
            dither: 0.0,
        }
    }
}

/// Complete transcription output from [`CohereAsrV2Model`].
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionResult {
    pub text: String,
    pub language: Option<String>,
    pub duration_secs: f64,
    pub words: Vec<WordTimestamp>,
    pub segments: Vec<SegmentTimestamp>,
    pub alignment_error: Option<String>,
}

/// Complete forced-alignment output from [`CohereAsrV2Model`].
#[derive(Debug, Clone, PartialEq)]
pub struct AlignmentResult {
    pub words: Vec<WordTimestamp>,
    pub unaligned_words: Vec<String>,
    pub alignment_error: Option<String>,
    pub duration_secs: f64,
}

/// Collect the deduplicated list of Metal kernels required to run [`CohereAsrV2Model`].
pub fn required_cohere_asr_v2_kernels(
    formats: &[WeightFormat],
    embed_format: EmbedWeightFormat,
    tier: HardwareTier,
    include_sampling: bool,
) -> Vec<&'static str> {
    let mut out = Vec::with_capacity(192);
    let mut push = |k: &'static str| {
        if !out.contains(&k) {
            out.push(k);
        }
    };

    for k in required_conformer_kernels() {
        push(k);
    }
    for &k in required_cross_attn_kernels() {
        push(k);
    }
    for k in required_linear_kernels(formats, tier, false) {
        push(k);
    }
    if tier == HardwareTier::TensorOps {
        for fallback in [HardwareTier::HalfMma, HardwareTier::BaselineMma] {
            for k in required_linear_kernels(formats, fallback, false) {
                push(k);
            }
        }
    }
    for k in required_embed_kernels(&[embed_format]) {
        push(k);
    }
    push(RMSNORM_KERNEL);
    push(ATTENTION_KERNEL);
    push(metal::nn::loop_ops::BF16_MATMUL_F32_MMA_KERNEL);
    push("bf16_matmul_row_f32");
    for &k in sampling::ARGMAX_KERNELS {
        push(k);
    }
    if include_sampling {
        for &k in sampling::KERNELS {
            push(k);
        }
    }
    out
}

/// Resident `cohere_asr_v2` FastConformer encoder-decoder + dual alignment runtime.
pub struct CohereAsrV2Model {
    device: Device,
    config: CohereAsrV2Config,
    generation_config: CohereAsrV2GenerationConfig,
    processor_config: CohereAsrV2ProcessorConfig,
    tokenizer: CohereAsrV2Tokenizer,
    alignment_tokenizer: CohereAsrV2AlignmentTokenizer,
    weights: CohereAsrV2GpuWeights,
    shard_alignments: Vec<ShardAlignmentSummary>,
    warnings: Vec<String>,
    enc_ws: EncoderWorkspace,
    dec_ws: DecoderWorkspace,
    options: CohereRuntimeOptions,
}

impl CohereAsrV2Model {
    /// Open a `cohere_asr_v2` checkpoint with default runtime options.
    pub fn open(dir: &Path) -> Result<Self, CohereModelError> {
        Self::open_with_options(dir, CohereRuntimeOptions::default())
    }

    /// Open a `cohere_asr_v2` checkpoint with explicit runtime options.
    pub fn open_with_options(
        dir: &Path,
        options: CohereRuntimeOptions,
    ) -> Result<Self, CohereModelError> {
        let inspected = CohereAsrV2Weights::open(dir)?;
        let tokenizer = CohereAsrV2Tokenizer::from_dir(dir)?;
        let alignment_tokenizer = CohereAsrV2AlignmentTokenizer::from_dir(dir)?;

        if tokenizer.word_start_id() != inspected.config.decoder_start_token_id {
            return Err(CohereModelError::InvalidArgument {
                reason: format!(
                    "tokenizer '▁' id ({}) != config.decoder_start_token_id ({})",
                    tokenizer.word_start_id(),
                    inspected.config.decoder_start_token_id
                ),
            });
        }
        if let Some(max_tok_id) = tokenizer.max_token_id() {
            if (max_tok_id as usize) >= inspected.config.vocab_size {
                return Err(CohereModelError::InvalidArgument {
                    reason: format!(
                        "tokenizer contains token id {max_tok_id} >= config.vocab_size ({})",
                        inspected.config.vocab_size
                    ),
                });
            }
        }
        let aln_vocab = inspected.config.alignment_head_config.vocab_size;
        if (alignment_tokenizer.blank_id() as usize) >= aln_vocab {
            return Err(CohereModelError::InvalidArgument {
                reason: format!(
                    "alignment_tokenizer blank_id ({}) >= alignment_head_config.vocab_size ({aln_vocab})",
                    alignment_tokenizer.blank_id()
                ),
            });
        }
        if let Some(max_aln_id) = alignment_tokenizer.max_token_id() {
            if (max_aln_id as usize) >= aln_vocab {
                return Err(CohereModelError::InvalidArgument {
                    reason: format!(
                        "alignment_tokenizer contains token id {max_aln_id} >= alignment_head_config.vocab_size ({aln_vocab})"
                    ),
                });
            }
        }

        let formats = inspected.active_weight_formats()?;
        let embed_format = inspected.embed_weight_format()?;
        // Probe hardware tier via a minimal 1-kernel device open, then open full kernel set.
        let probe = Device::open(&[RMSNORM_KERNEL])?;
        let tier = HardwareTier::from_device(&probe);
        drop(probe);

        let kernels = required_cohere_asr_v2_kernels(&formats, embed_format, tier, true);
        let device = Device::open(&kernels)?;
        let gpu_weights = inspected.upload(&device)?;

        let shard_alignments = inspected.shard_alignments().to_vec();
        let warnings = gpu_weights.upload_warnings.clone();
        let max_batch = options.max_batch_chunks.max(1);
        // Start with modest initial workspace (grows lazily on demand for longer/wider batches).
        let enc_ws = EncoderWorkspace::allocate(
            &device,
            &inspected.config,
            max_batch.min(2),
            1024,
            false,
            false,
        )?;
        let dec_ws = DecoderWorkspace::allocate(
            &device,
            &inspected.config,
            max_batch.min(2) * 128,
            inspected.generation_config.max_length,
        )?;

        Ok(Self {
            device,
            config: inspected.config,
            generation_config: inspected.generation_config,
            processor_config: inspected.processor_config,
            tokenizer,
            alignment_tokenizer,
            weights: gpu_weights,
            shard_alignments,
            warnings,
            enc_ws,
            dec_ws,
            options: CohereRuntimeOptions {
                max_batch_chunks: max_batch,
                ..options
            },
        })
    }

    pub fn config(&self) -> &CohereAsrV2Config {
        &self.config
    }

    pub fn generation_config(&self) -> &CohereAsrV2GenerationConfig {
        &self.generation_config
    }

    pub fn processor_config(&self) -> &CohereAsrV2ProcessorConfig {
        &self.processor_config
    }

    pub fn tokenizer(&self) -> &CohereAsrV2Tokenizer {
        &self.tokenizer
    }

    pub fn alignment_tokenizer(&self) -> &CohereAsrV2AlignmentTokenizer {
        &self.alignment_tokenizer
    }

    pub fn shard_alignments(&self) -> &[ShardAlignmentSummary] {
        &self.shard_alignments
    }

    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    fn chunk_config(&self) -> ChunkConfig {
        let fe = &self.processor_config.feature_extractor;
        ChunkConfig {
            sample_rate_hz: fe.sampling_rate,
            hop_length: fe.hop_length,
            max_audio_clip_secs: fe.max_audio_clip_s,
            overlap_chunk_secs: fe.overlap_chunk_second,
            min_energy_window_samples: audio::DEFAULT_MIN_ENERGY_WINDOW_SAMPLES,
        }
    }

    fn feature_extractor(
        &self,
        dither: f32,
    ) -> Result<CohereAsrFeatureExtractor, CohereModelError> {
        let fe = &self.processor_config.feature_extractor;
        let cfg = LogMelConfig {
            sample_rate_hz: fe.sampling_rate,
            n_fft: fe.n_fft,
            win_length: fe.win_length,
            hop_length: fe.hop_length,
            num_mels: fe.feature_size,
            fmin_hz: audio::DEFAULT_FMIN_HZ,
            fmax_hz: f64::from(fe.sampling_rate) * 0.5,
            preemphasis: fe.preemphasis,
            dither,
        };
        Ok(CohereAsrFeatureExtractor::new(cfg)?)
    }

    /// Decode encoded audio bytes and transcribe.
    pub fn transcribe_bytes(
        &mut self,
        audio_bytes: &[u8],
        filename_hint: Option<&str>,
        decode_opts: &DecodeOptions,
        opts: &TranscribeOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<TranscriptionResult, CohereModelError> {
        if is_cancelled() {
            return Err(CohereModelError::Cancelled);
        }
        let decoded = decode_audio_with_options(audio_bytes, filename_hint, *decode_opts)?;
        self.transcribe_pcm(&decoded.samples, opts, is_cancelled)
    }

    /// Chunk `16 kHz` mono PCM and transcribe.
    pub fn transcribe_pcm(
        &mut self,
        pcm_16khz_mono: &[f32],
        opts: &TranscribeOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<TranscriptionResult, CohereModelError> {
        if is_cancelled() {
            return Err(CohereModelError::Cancelled);
        }
        let chunks = split_audio_chunks_with_config(pcm_16khz_mono, self.chunk_config())?;
        self.transcribe_chunks(&chunks, opts, is_cancelled)
    }

    /// Transcribe pre-split [`AudioChunk`] slices, batching up to `max_batch_chunks`
    /// through one FastConformer encoder pass.
    pub fn transcribe_chunks(
        &mut self,
        chunks: &[AudioChunk<'_>],
        opts: &TranscribeOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<TranscriptionResult, CohereModelError> {
        validate_temperature(opts.temperature)?;
        let prompt_ids =
            self.tokenizer
                .prompt_ids(opts.language.as_deref(), opts.transcript_mode, true)?;
        let sample_rate = f64::from(self.processor_config.feature_extractor.sampling_rate);
        let total_samples: usize = chunks.iter().map(|c| c.samples.len()).sum();
        let duration_secs = (total_samples as f64) / sample_rate;
        let normalized_lang = normalize_language_opt(opts.language.as_deref());

        if chunks.is_empty() {
            return Ok(TranscriptionResult {
                text: String::new(),
                language: normalized_lang,
                duration_secs,
                words: Vec::new(),
                segments: Vec::new(),
                alignment_error: None,
            });
        }

        let need_alignment = opts.include_timestamps || opts.include_segments;
        let enc_mode = if need_alignment {
            EncoderRunMode::TranscribeWithTimestamps(opts.timestamp_resolution)
        } else {
            EncoderRunMode::TranscribeOnly
        };

        let extractor = self.feature_extractor(opts.dither)?;
        let mut features = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            if is_cancelled() {
                return Err(CohereModelError::Cancelled);
            }
            features.push(extractor.extract_log_mel(chunk.samples)?);
        }

        let mut chunk_texts: Vec<String> = Vec::with_capacity(chunks.len());
        let mut all_words: Vec<WordTimestamp> = Vec::new();
        let mut first_alignment_error: Option<String> = None;

        let max_batch = self.options.max_batch_chunks.max(1);
        let ctc_vocab = self.config.alignment_head_config.vocab_size;

        for batch_start in (0..chunks.len()).step_by(max_batch) {
            if is_cancelled() {
                return Err(CohereModelError::Cancelled);
            }
            let batch_end = (batch_start + max_batch).min(chunks.len());
            let batch_feats = &features[batch_start..batch_end];
            let batch_chunks = &chunks[batch_start..batch_end];

            let enc_out = self.run_encoder_and_cross_kv(batch_feats, enc_mode, true)?;
            let ctc_host = if enc_out.has_ctc_logits {
                Some(self.read_ctc_logits(&enc_out, ctc_vocab)?)
            } else {
                None
            };
            let bnd_host = if enc_out.has_boundary_logits {
                Some(self.read_boundary_logits(&enc_out)?)
            } else {
                None
            };

            for (local_idx, chunk) in batch_chunks.iter().enumerate() {
                let outcome = decode_chunk(
                    &self.device,
                    &self.config,
                    &self.weights,
                    &mut self.dec_ws,
                    local_idx,
                    enc_out.enc_seq_len,
                    enc_out.valid_enc_frames[local_idx],
                    prompt_ids,
                    self.generation_config.max_length,
                    opts.temperature,
                    opts.seed,
                    self.options.allow_bf16_tensor_act,
                    is_cancelled,
                )?;
                let DecodeChunkOutcome::Completed(gen_ids) = outcome else {
                    return Err(CohereModelError::Cancelled);
                };
                let chunk_text = self.tokenizer.decode_transcript(&gen_ids)?;

                if need_alignment && !chunk_text.is_empty() {
                    let ctc_slice = ctc_host
                        .as_ref()
                        .map(|all| all[local_idx].as_slice())
                        .unwrap_or(&[]);
                    let bnd_slice = bnd_host.as_ref().map(|all| all[local_idx].as_slice());
                    let aln = align_chunk(
                        &self.tokenizer,
                        &self.alignment_tokenizer,
                        &self.processor_config,
                        &chunk_text,
                        opts.language.as_deref(),
                        ctc_slice,
                        ctc_vocab,
                        enc_out.valid_mel_frames[local_idx],
                        bnd_slice,
                    )?;
                    if first_alignment_error.is_none() {
                        first_alignment_error = aln.alignment_error;
                    }
                    let offset = chunk.timestamp_offset_secs;
                    for mut w in aln.words {
                        w.start = round_2dp(offset + w.start);
                        w.end = round_2dp(offset + w.end);
                        all_words.push(w);
                    }
                }
                chunk_texts.push(chunk_text);
            }
        }

        let refs: Vec<&str> = chunk_texts.iter().map(String::as_str).collect();
        let full_text = join_chunk_texts(&refs, opts.language.as_deref());
        let segments = if opts.include_segments {
            build_segments(
                &all_words,
                &full_text,
                opts.language.as_deref(),
                duration_secs,
            )
        } else {
            Vec::new()
        };
        let words = if opts.include_timestamps {
            all_words
        } else {
            Vec::new()
        };

        Ok(TranscriptionResult {
            text: full_text,
            language: normalized_lang,
            duration_secs,
            words,
            segments,
            alignment_error: first_alignment_error,
        })
    }

    /// Batch multiple concurrent PCM transcription requests together so their audio chunks
    /// share batched GPU FastConformer encoder passes.
    pub fn transcribe_batch_pcm(
        &mut self,
        batch: &[(&[f32], &TranscribeOptions)],
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<TranscriptionResult>, CohereModelError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        if batch.len() == 1 {
            return Ok(vec![self.transcribe_pcm(
                batch[0].0,
                batch[0].1,
                is_cancelled,
            )?]);
        }

        // Validate all request options and split all PCM inputs into chunks upfront.
        struct FlatChunk {
            req_idx: usize,
            timestamp_offset_secs: f64,
            features: LogMelFeatures,
        }

        let sample_rate = f64::from(self.processor_config.feature_extractor.sampling_rate);
        let chunk_cfg = self.chunk_config();
        let mut prompts = Vec::with_capacity(batch.len());
        let mut durations = Vec::with_capacity(batch.len());
        let mut chunk_counts = Vec::with_capacity(batch.len());
        let mut flat_chunks: Vec<FlatChunk> = Vec::new();

        let mut any_ctc = false;
        let mut any_boundary = false;

        for (req_idx, &(pcm, opts)) in batch.iter().enumerate() {
            if is_cancelled() {
                return Err(CohereModelError::Cancelled);
            }
            validate_temperature(opts.temperature)?;
            let prompt =
                self.tokenizer
                    .prompt_ids(opts.language.as_deref(), opts.transcript_mode, true)?;
            prompts.push(prompt);
            durations.push((pcm.len() as f64) / sample_rate);

            if opts.include_timestamps || opts.include_segments {
                any_ctc = true;
                if opts.timestamp_resolution == TimestampResolution::Ms10 {
                    any_boundary = true;
                }
            }

            let chunks = split_audio_chunks_with_config(pcm, chunk_cfg)?;
            chunk_counts.push(chunks.len());
            let extractor = self.feature_extractor(opts.dither)?;
            for ch in chunks {
                if is_cancelled() {
                    return Err(CohereModelError::Cancelled);
                }
                flat_chunks.push(FlatChunk {
                    req_idx,
                    timestamp_offset_secs: ch.timestamp_offset_secs,
                    features: extractor.extract_log_mel(ch.samples)?,
                });
            }
        }

        let enc_mode = if any_boundary {
            EncoderRunMode::TranscribeWithTimestamps(TimestampResolution::Ms10)
        } else if any_ctc {
            EncoderRunMode::TranscribeWithTimestamps(TimestampResolution::Ms80)
        } else {
            EncoderRunMode::TranscribeOnly
        };

        let mut per_req_texts: Vec<Vec<String>> = chunk_counts
            .iter()
            .map(|&n| Vec::with_capacity(n))
            .collect();
        let mut per_req_words: Vec<Vec<WordTimestamp>> = vec![Vec::new(); batch.len()];
        let mut per_req_err: Vec<Option<String>> = vec![None; batch.len()];

        let max_batch = self.options.max_batch_chunks.max(1);
        let ctc_vocab = self.config.alignment_head_config.vocab_size;

        for start in (0..flat_chunks.len()).step_by(max_batch) {
            if is_cancelled() {
                return Err(CohereModelError::Cancelled);
            }
            let end = (start + max_batch).min(flat_chunks.len());
            let feats: Vec<LogMelFeatures> = flat_chunks[start..end]
                .iter()
                .map(|c| c.features.clone())
                .collect();

            let enc_out = self.run_encoder_and_cross_kv(&feats, enc_mode, true)?;
            let ctc_host = if enc_out.has_ctc_logits {
                Some(self.read_ctc_logits(&enc_out, ctc_vocab)?)
            } else {
                None
            };
            let bnd_host = if enc_out.has_boundary_logits {
                Some(self.read_boundary_logits(&enc_out)?)
            } else {
                None
            };

            for (local_idx, fc) in flat_chunks[start..end].iter().enumerate() {
                let req_idx = fc.req_idx;
                let opts = batch[req_idx].1;
                let outcome = decode_chunk(
                    &self.device,
                    &self.config,
                    &self.weights,
                    &mut self.dec_ws,
                    local_idx,
                    enc_out.enc_seq_len,
                    enc_out.valid_enc_frames[local_idx],
                    prompts[req_idx],
                    self.generation_config.max_length,
                    opts.temperature,
                    opts.seed,
                    self.options.allow_bf16_tensor_act,
                    is_cancelled,
                )?;
                let DecodeChunkOutcome::Completed(gen_ids) = outcome else {
                    return Err(CohereModelError::Cancelled);
                };
                let chunk_text = self.tokenizer.decode_transcript(&gen_ids)?;

                let need_aln = opts.include_timestamps || opts.include_segments;
                if need_aln && !chunk_text.is_empty() {
                    let ctc_slice = ctc_host
                        .as_ref()
                        .map(|all| all[local_idx].as_slice())
                        .unwrap_or(&[]);
                    let bnd_slice = if opts.timestamp_resolution == TimestampResolution::Ms10 {
                        bnd_host.as_ref().map(|all| all[local_idx].as_slice())
                    } else {
                        None
                    };
                    let aln = align_chunk(
                        &self.tokenizer,
                        &self.alignment_tokenizer,
                        &self.processor_config,
                        &chunk_text,
                        opts.language.as_deref(),
                        ctc_slice,
                        ctc_vocab,
                        enc_out.valid_mel_frames[local_idx],
                        bnd_slice,
                    )?;
                    if per_req_err[req_idx].is_none() {
                        per_req_err[req_idx] = aln.alignment_error;
                    }
                    let offset = fc.timestamp_offset_secs;
                    for mut w in aln.words {
                        w.start = round_2dp(offset + w.start);
                        w.end = round_2dp(offset + w.end);
                        per_req_words[req_idx].push(w);
                    }
                }
                per_req_texts[req_idx].push(chunk_text);
            }
        }

        let mut results = Vec::with_capacity(batch.len());
        for (req_idx, &(_, opts)) in batch.iter().enumerate() {
            let refs: Vec<&str> = per_req_texts[req_idx].iter().map(String::as_str).collect();
            let text = join_chunk_texts(&refs, opts.language.as_deref());
            let duration_secs = durations[req_idx];
            let segments = if opts.include_segments {
                build_segments(
                    &per_req_words[req_idx],
                    &text,
                    opts.language.as_deref(),
                    duration_secs,
                )
            } else {
                Vec::new()
            };
            let words = if opts.include_timestamps {
                std::mem::take(&mut per_req_words[req_idx])
            } else {
                Vec::new()
            };
            results.push(TranscriptionResult {
                text,
                language: normalize_language_opt(opts.language.as_deref()),
                duration_secs,
                words,
                segments,
                alignment_error: per_req_err[req_idx].take(),
            });
        }
        Ok(results)
    }

    /// Decode encoded audio bytes and run standalone encoder-only forced alignment
    /// (early-exiting at layer `8` for `Ms80` or `18`/`24` for `Ms10`, skipping the decoder).
    pub fn align_bytes(
        &mut self,
        audio_bytes: &[u8],
        filename_hint: Option<&str>,
        decode_opts: &DecodeOptions,
        text: &str,
        opts: &AlignOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<AlignmentResult, CohereModelError> {
        if is_cancelled() {
            return Err(CohereModelError::Cancelled);
        }
        let decoded = decode_audio_with_options(audio_bytes, filename_hint, *decode_opts)?;
        self.align_pcm(&decoded.samples, text, opts, is_cancelled)
    }

    /// Chunk `16 kHz` mono PCM and run standalone encoder-only forced alignment.
    pub fn align_pcm(
        &mut self,
        pcm_16khz_mono: &[f32],
        text: &str,
        opts: &AlignOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<AlignmentResult, CohereModelError> {
        if is_cancelled() {
            return Err(CohereModelError::Cancelled);
        }
        let chunks = split_audio_chunks_with_config(pcm_16khz_mono, self.chunk_config())?;
        self.align_chunks(&chunks, text, opts, is_cancelled)
    }

    /// Run standalone encoder-only forced alignment over pre-split [`AudioChunk`] slices.
    pub fn align_chunks(
        &mut self,
        chunks: &[AudioChunk<'_>],
        text: &str,
        opts: &AlignOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<AlignmentResult, CohereModelError> {
        let sample_rate = f64::from(self.processor_config.feature_extractor.sampling_rate);
        let total_samples: usize = chunks.iter().map(|c| c.samples.len()).sum();
        let duration_secs = (total_samples as f64) / sample_rate;
        if chunks.is_empty() || text.trim().is_empty() {
            return Ok(AlignmentResult {
                words: Vec::new(),
                unaligned_words: Vec::new(),
                alignment_error: None,
                duration_secs,
            });
        }

        // Validate language if provided.
        let _ = self.tokenizer.language_token_id(opts.language.as_deref())?;

        let extractor = self.feature_extractor(opts.dither)?;
        let mut features = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            if is_cancelled() {
                return Err(CohereModelError::Cancelled);
            }
            features.push(extractor.extract_log_mel(chunk.samples)?);
        }

        let enc_mode = EncoderRunMode::AlignOnly(opts.timestamp_resolution);
        let max_batch = self.options.max_batch_chunks.max(1);
        let ctc_vocab = self.config.alignment_head_config.vocab_size;

        let mut all_ctc: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
        let mut all_bnd: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
        let mut all_valid_mel: Vec<usize> = Vec::with_capacity(chunks.len());

        for start in (0..chunks.len()).step_by(max_batch) {
            if is_cancelled() {
                return Err(CohereModelError::Cancelled);
            }
            let end = (start + max_batch).min(chunks.len());
            let enc_out = self.run_encoder_and_cross_kv(&features[start..end], enc_mode, false)?;
            all_valid_mel.extend_from_slice(&enc_out.valid_mel_frames);
            all_ctc.extend(self.read_ctc_logits(&enc_out, ctc_vocab)?);
            if enc_out.has_boundary_logits {
                all_bnd.extend(self.read_boundary_logits(&enc_out)?);
            }
        }

        let outcome = if chunks.len() == 1 {
            align_chunk(
                &self.tokenizer,
                &self.alignment_tokenizer,
                &self.processor_config,
                text,
                opts.language.as_deref(),
                &all_ctc[0],
                ctc_vocab,
                all_valid_mel[0],
                all_bnd.first().map(Vec::as_slice),
            )?
        } else {
            let ctc_refs: Vec<&[f32]> = all_ctc.iter().map(Vec::as_slice).collect();
            let bnd_refs_vec: Option<Vec<&[f32]>> = if !all_bnd.is_empty() {
                Some(all_bnd.iter().map(Vec::as_slice).collect())
            } else {
                None
            };
            align_text_across_chunks(
                &self.tokenizer,
                &self.alignment_tokenizer,
                &self.processor_config,
                text,
                opts.language.as_deref(),
                &ctc_refs,
                ctc_vocab,
                &all_valid_mel,
                bnd_refs_vec.as_deref(),
            )?
        };

        Ok(AlignmentResult {
            words: outcome.words,
            unaligned_words: outcome.unaligned_words,
            alignment_error: outcome.alignment_error,
            duration_secs,
        })
    }

    /// Low-level encoder inspection helper returning per-chunk final encoder hidden states
    /// (`[valid_enc_frames[b], enc_hidden_size]`) and `layers_executed` for parity /
    /// mask-bleed / early-exit testing.
    pub fn encode_pcm_batch_for_test(
        &mut self,
        pcms: &[&[f32]],
        mode: EncoderRunMode,
        dither: f32,
    ) -> Result<(Vec<Vec<f32>>, usize), CohereModelError> {
        let extractor = self.feature_extractor(dither)?;
        let mut features = Vec::with_capacity(pcms.len());
        for &pcm in pcms {
            features.push(extractor.extract_log_mel(pcm)?);
        }
        let enc_out = self.run_encoder_and_cross_kv(&features, mode, false)?;
        let enc_d = self.config.encoder_config.hidden_size;
        let src_buf = match mode {
            EncoderRunMode::AlignOnly(_) => &self.enc_ws.enc_hidden,
            _ => &self.enc_ws.enc_final,
        };
        let mut out = Vec::with_capacity(pcms.len());
        for (b, &valid_t) in enc_out.valid_enc_frames.iter().enumerate() {
            let byte_off = b * enc_out.enc_seq_len * enc_d * size_of::<f32>();
            let row_slice = src_buf.read_range_f32(byte_off, valid_t * enc_d)?;
            out.push(row_slice);
        }
        Ok((out, enc_out.layers_executed))
    }

    fn run_encoder_and_cross_kv(
        &mut self,
        features: &[LogMelFeatures],
        mode: EncoderRunMode,
        prepare_cross_kv: bool,
    ) -> Result<EncoderBatchOutput, CohereModelError> {
        let b = features.len();
        let raw_max_mel_t = features.iter().map(|f| f.total_frames).max().unwrap_or(0);
        let padded_mel_t = raw_max_mel_t.max(8).div_ceil(8) * 8;
        let need_ctc = !matches!(mode, EncoderRunMode::TranscribeOnly);
        let need_boundary = matches!(
            mode,
            EncoderRunMode::TranscribeWithTimestamps(TimestampResolution::Ms10)
                | EncoderRunMode::AlignOnly(TimestampResolution::Ms10)
        );

        self.enc_ws.ensure_capacity(
            &self.device,
            &self.config,
            b,
            padded_mel_t,
            need_ctc,
            need_boundary,
        )?;
        let (padded_mel_t, enc_seq_len, valid_mel_frames, valid_enc_frames) = prepare_mel_batch(
            features,
            self.config.encoder_config.num_mel_bins,
            &mut self.enc_ws,
        )?;

        if prepare_cross_kv {
            self.dec_ws
                .ensure_cross_capacity(&self.device, &self.config, b * enc_seq_len)?;
        }

        let encoder = self.device.encode()?;
        let enc_out = encode_fastconformer_batch(
            &encoder,
            &self.config,
            &self.weights,
            &self.enc_ws,
            b,
            padded_mel_t,
            valid_mel_frames,
            valid_enc_frames,
            mode,
            self.options.bidir_schedule,
            self.options.allow_bf16_tensor_act,
        )?;
        if prepare_cross_kv {
            encode_prepare_cross_kv(
                &encoder,
                &self.config,
                &self.weights,
                &self.enc_ws.enc_final,
                &self.dec_ws,
                b,
                enc_seq_len,
                self.options.allow_bf16_tensor_act,
            )?;
        }
        encoder.finish()?;
        Ok(enc_out)
    }

    fn read_ctc_logits(
        &self,
        enc_out: &EncoderBatchOutput,
        ctc_vocab: usize,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let mut out = Vec::with_capacity(enc_out.batch_size);
        for (b, &valid_t) in enc_out.valid_enc_frames.iter().enumerate() {
            let byte_off = b * enc_out.enc_seq_len * ctc_vocab * size_of::<f32>();
            out.push(
                self.enc_ws
                    .ctc_logits
                    .read_range_f32(byte_off, valid_t * ctc_vocab)?,
            );
        }
        Ok(out)
    }

    fn read_boundary_logits(
        &self,
        enc_out: &EncoderBatchOutput,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let mut out = Vec::with_capacity(enc_out.batch_size);
        for (b, &valid_mel) in enc_out.valid_mel_frames.iter().enumerate() {
            let byte_off = b * enc_out.padded_mel_t * 2 * size_of::<f32>();
            out.push(
                self.enc_ws
                    .boundary_logits
                    .read_range_f32(byte_off, valid_mel * 2)?,
            );
        }
        Ok(out)
    }
}

fn validate_temperature(temperature: f64) -> Result<(), CohereModelError> {
    if !temperature.is_finite() || !(0.0..=1.0).contains(&temperature) {
        return Err(CohereModelError::InvalidArgument {
            reason: format!("temperature must be finite in [0.0, 1.0], got {temperature}"),
        });
    }
    Ok(())
}

fn normalize_language_opt(language: Option<&str>) -> Option<String> {
    let raw = language?.trim().to_ascii_lowercase();
    if raw.is_empty() || raw == "auto" {
        None
    } else {
        Some(raw)
    }
}
