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
    encode_log_softmax_gather_cols_f32, required_conformer_kernels, required_cross_attn_kernels,
    required_embed_kernels, required_linear_kernels, BidirAttnSchedule, Buffer, Device,
    EmbedWeightFormat, GpuError, HardwareTier, LogSoftmaxGatherLaunch, WeightFormat,
    ATTENTION_KERNEL, BF16_F16A_TENSOR_KERNEL, BF16_F16A_TENSOR_M64_KERNEL,
    BF16_F16A_TENSOR_SK4_M16_KERNEL, BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
    BF16_F16A_TENSOR_SK4_N32_R32_KERNEL, BF16_F16A_TENSOR_SK4_R8_KERNEL,
    BF16_F16A_TENSOR_SK8_N32_M16_KERNEL, BF16_F16A_TENSOR_SK8_N32_R32_KERNEL,
    BF16_F16A_TENSOR_SK8_R8_KERNEL, BF16_F32A_TENSOR_S16_KERNEL, F32_TO_F16_KERNEL, RMSNORM_KERNEL,
};
use thiserror::Error;

use crate::alignment::{
    align_chunk_mapped_gathered, align_text_across_chunks_mapped_gathered,
    build_segments_from_chunks, collect_unique_ctc_classes, round_2dp, ChunkSegmentInput,
    SegmentTimestamp, WordTimestamp,
};
use crate::config::{
    CohereAsrV2Config, CohereAsrV2GenerationConfig, CohereAsrV2ProcessorConfig, CohereConfigError,
    TimestampResolution, TranscriptMode,
};
use crate::decoder::{
    decode_chunk, decode_chunks_batched_greedy, encode_prepare_cross_kv, DecodeBatchOutcome,
    DecodeChunkOutcome, DecoderWorkspace,
};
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
    /// Bidirectional attention schedule. Defaults to [`BidirAttnSchedule::Auto`],
    /// which selects 10-bit `half`-staged Metal 4 `TensorOps` (`bidir_attn_tensor_f32`)
    /// on Apple10 and `HalfMma` on Apple8/9 while preserving 56/56 greedy and timestamp parity.
    pub bidir_schedule: BidirAttnSchedule,
    /// Allow 7-bit BF16 activation casting into Apple10 `Bf16Tensor` linear kernels.
    /// Defaults to `false`, routing bounded `BF16` projections (`rows >= 2`, `K % 32 == 0`)
    /// through 10-bit `half`-activation `bf16_f16a_matmul_tensor*` on Apple10 (while keeping
    /// `rows == 1` and native `BF16` SwiGLU `down_proj` on FP32-activation `bf16_matmul_f32_mma`
    /// to preserve 56/56 parity across 48 Macaron layers).
    pub allow_bf16_tensor_act: bool,
}

impl Default for CohereRuntimeOptions {
    fn default() -> Self {
        Self {
            max_batch_chunks: DEFAULT_MAX_BATCH_CHUNKS,
            bidir_schedule: BidirAttnSchedule::Auto,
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
        // Native BF16 10-bit FP16-activation Metal 4 TensorOps (`bf16_f16a_matmul_tensor*`).
        for k in [
            F32_TO_F16_KERNEL,
            BF16_F16A_TENSOR_KERNEL,
            BF16_F16A_TENSOR_M64_KERNEL,
            BF16_F16A_TENSOR_SK4_M16_KERNEL,
            BF16_F16A_TENSOR_SK4_R8_KERNEL,
            BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
            BF16_F16A_TENSOR_SK4_N32_R32_KERNEL,
            BF16_F16A_TENSOR_SK8_R8_KERNEL,
            BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
            BF16_F16A_TENSOR_SK8_N32_R32_KERNEL,
            BF16_F32A_TENSOR_S16_KERNEL,
        ] {
            push(k);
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

/// One pre-chunked, pre-extracted log-Mel audio chunk ready for batched GPU execution.
///
/// Built on caller `spawn_blocking` threads in [`crate::model::prepare_audio_chunks_with_extractor`]
/// so CPU STFT + Mel extraction overlaps with Metal GPU inference on concurrent requests.
#[derive(Debug, Clone)]
pub struct PreparedAudioChunk {
    /// Extracted FP32 log-Mel features (`[total_frames, num_mel_bins]`).
    pub features: LogMelFeatures,
    /// Original 16 kHz mono sample count in this chunk (for exact total duration accounting).
    pub sample_count: usize,
    /// Cumulative start offset of this chunk in seconds (`(prior_samples / hop) * 0.01`).
    pub timestamp_offset_secs: f64,
}

/// Derive [`ChunkConfig`] from a loaded [`CohereAsrV2ProcessorConfig`].
pub fn chunk_config_from_processor(processor_config: &CohereAsrV2ProcessorConfig) -> ChunkConfig {
    let fe = &processor_config.feature_extractor;
    ChunkConfig {
        sample_rate_hz: fe.sampling_rate,
        hop_length: fe.hop_length,
        max_audio_clip_secs: fe.max_audio_clip_s,
        overlap_chunk_secs: fe.overlap_chunk_second,
        min_energy_window_samples: audio::DEFAULT_MIN_ENERGY_WINDOW_SAMPLES,
    }
}

/// Derive base deterministic [`LogMelConfig`] (`dither = 0.0`) from a loaded
/// [`CohereAsrV2ProcessorConfig`].
pub fn log_mel_config_from_processor(
    processor_config: &CohereAsrV2ProcessorConfig,
) -> LogMelConfig {
    let fe = &processor_config.feature_extractor;
    LogMelConfig {
        sample_rate_hz: fe.sampling_rate,
        n_fft: fe.n_fft,
        win_length: fe.win_length,
        hop_length: fe.hop_length,
        num_mels: fe.feature_size,
        fmin_hz: audio::DEFAULT_FMIN_HZ,
        fmax_hz: f64::from(fe.sampling_rate) * 0.5,
        preemphasis: fe.preemphasis,
        dither: 0.0,
    }
}

/// Split 16 kHz mono PCM into disjoint quiet-point chunks and extract exact FP32 log-Mel
/// features using a reusable [`CohereAsrFeatureExtractor`].
pub fn prepare_audio_chunks_with_extractor(
    pcm_16khz_mono: &[f32],
    chunk_cfg: ChunkConfig,
    extractor: &CohereAsrFeatureExtractor,
    dither: f32,
    is_cancelled: &mut dyn FnMut() -> bool,
) -> Result<Vec<PreparedAudioChunk>, CohereModelError> {
    if is_cancelled() {
        return Err(CohereModelError::Cancelled);
    }
    let chunks = split_audio_chunks_with_config(pcm_16khz_mono, chunk_cfg)?;
    let mut prepared = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        if is_cancelled() {
            return Err(CohereModelError::Cancelled);
        }
        let features = extractor.extract_log_mel_with_dither(chunk.samples, dither)?;
        prepared.push(PreparedAudioChunk {
            features,
            sample_count: chunk.samples.len(),
            timestamp_offset_secs: chunk.timestamp_offset_secs,
        });
    }
    Ok(prepared)
}

/// Resident `cohere_asr_v2` FastConformer encoder-decoder + dual alignment runtime.
pub struct CohereAsrV2Model {
    device: Device,
    config: CohereAsrV2Config,
    generation_config: CohereAsrV2GenerationConfig,
    processor_config: CohereAsrV2ProcessorConfig,
    base_extractor: CohereAsrFeatureExtractor,
    tokenizer: CohereAsrV2Tokenizer,
    alignment_tokenizer: CohereAsrV2AlignmentTokenizer,
    weights: CohereAsrV2GpuWeights,
    shard_alignments: Vec<ShardAlignmentSummary>,
    warnings: Vec<String>,
    enc_ws: EncoderWorkspace,
    dec_ws: DecoderWorkspace,
    ctc_col_ids_buf: Option<Buffer>,
    ctc_gathered_buf: Option<Buffer>,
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

        let base_extractor = CohereAsrFeatureExtractor::new(log_mel_config_from_processor(
            &inspected.processor_config,
        ))?;

        Ok(Self {
            device,
            config: inspected.config,
            generation_config: inspected.generation_config,
            processor_config: inspected.processor_config,
            base_extractor,
            tokenizer,
            alignment_tokenizer,
            weights: gpu_weights,
            shard_alignments,
            warnings,
            enc_ws,
            dec_ws,
            ctc_col_ids_buf: None,
            ctc_gathered_buf: None,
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

    pub fn chunk_config(&self) -> ChunkConfig {
        chunk_config_from_processor(&self.processor_config)
    }

    pub fn log_mel_config(&self) -> LogMelConfig {
        log_mel_config_from_processor(&self.processor_config)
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
        let mut prepared = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            if is_cancelled() {
                return Err(CohereModelError::Cancelled);
            }
            let features = self
                .base_extractor
                .extract_log_mel_with_dither(chunk.samples, opts.dither)?;
            prepared.push(PreparedAudioChunk {
                features,
                sample_count: chunk.samples.len(),
                timestamp_offset_secs: chunk.timestamp_offset_secs,
            });
        }
        self.transcribe_prepared_chunks(&prepared, opts, is_cancelled)
    }

    /// Transcribe pre-extracted [`PreparedAudioChunk`] slices (log-Mel features already
    /// computed on caller threads), batching up to `max_batch_chunks` per GPU pass.
    pub fn transcribe_prepared_chunks(
        &mut self,
        chunks: &[PreparedAudioChunk],
        opts: &TranscribeOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<TranscriptionResult, CohereModelError> {
        validate_temperature(opts.temperature)?;
        let prompt_ids =
            self.tokenizer
                .prompt_ids(opts.language.as_deref(), opts.transcript_mode, true)?;
        let sample_rate = f64::from(self.processor_config.feature_extractor.sampling_rate);
        let total_samples: usize = chunks.iter().map(|c| c.sample_count).sum();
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

        let mut chunk_texts: Vec<String> = Vec::with_capacity(chunks.len());
        let mut chunk_word_ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(chunks.len());
        let mut all_words: Vec<WordTimestamp> = Vec::new();
        let mut first_alignment_error: Option<String> = None;

        let max_batch = self.options.max_batch_chunks.max(1);
        let ctc_vocab = self.config.alignment_head_config.vocab_size;

        for batch_start in (0..chunks.len()).step_by(max_batch) {
            if is_cancelled() {
                return Err(CohereModelError::Cancelled);
            }
            let batch_end = (batch_start + max_batch).min(chunks.len());
            let batch_chunks = &chunks[batch_start..batch_end];
            let batch_feats: Vec<LogMelFeatures> =
                batch_chunks.iter().map(|c| c.features.clone()).collect();

            let enc_out = self.run_encoder_and_cross_kv(&batch_feats, enc_mode, true, None)?;
            let bnd_host = if enc_out.has_boundary_logits {
                Some(self.read_boundary_logits(&enc_out)?)
            } else {
                None
            };

            let mut decoded_texts: Vec<String> = Vec::with_capacity(batch_chunks.len());
            if batch_chunks.len() > 1 && opts.temperature == 0.0 {
                let prompts_batch = vec![prompt_ids; batch_chunks.len()];
                let outcome = decode_chunks_batched_greedy(
                    &self.device,
                    &self.config,
                    &self.weights,
                    &mut self.dec_ws,
                    enc_out.enc_seq_len,
                    &enc_out.valid_enc_frames,
                    &prompts_batch,
                    self.generation_config.max_length,
                    self.options.allow_bf16_tensor_act,
                    is_cancelled,
                )?;
                let DecodeBatchOutcome::Completed(batch_gen_ids) = outcome else {
                    return Err(CohereModelError::Cancelled);
                };
                for gen_ids in batch_gen_ids {
                    decoded_texts.push(self.tokenizer.decode_transcript(&gen_ids)?);
                }
            } else {
                for local_idx in 0..batch_chunks.len() {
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
                    decoded_texts.push(self.tokenizer.decode_transcript(&gen_ids)?);
                }
            }

            if need_alignment && enc_out.has_ctc_logits {
                let blank_id = self.alignment_tokenizer.blank_id();
                let mut mapped_items: Vec<Option<crate::tokenizer::MappedCtcLabels>> =
                    Vec::with_capacity(batch_chunks.len());
                let mut union_classes: std::collections::BTreeSet<u32> =
                    std::collections::BTreeSet::new();
                for text in &decoded_texts {
                    if text.is_empty() {
                        mapped_items.push(None);
                    } else {
                        let mapped = self.alignment_tokenizer.map_to_ctc_labels(
                            &self.tokenizer,
                            text,
                            opts.language.as_deref(),
                        )?;
                        if !mapped.labels.is_empty() {
                            union_classes.insert(blank_id);
                            for &lbl in &mapped.labels {
                                union_classes.insert(lbl);
                            }
                        }
                        mapped_items.push(Some(mapped));
                    }
                }
                let classes: Vec<u32> = union_classes.into_iter().collect();
                let gathered_per_chunk = if !classes.is_empty() {
                    Some(self.gather_ctc_log_probs_gpu(&enc_out, ctc_vocab, &classes)?)
                } else {
                    None
                };

                for (local_idx, (chunk, mapped_opt)) in
                    batch_chunks.iter().zip(mapped_items).enumerate()
                {
                    let word_start = all_words.len();
                    if let Some(mapped) = mapped_opt {
                        let bnd_slice = bnd_host.as_ref().map(|all| all[local_idx].as_slice());
                        let lp_slice = gathered_per_chunk
                            .as_ref()
                            .map(|all| all[local_idx].as_slice())
                            .unwrap_or(&[]);
                        let aln = align_chunk_mapped_gathered(
                            &mapped,
                            blank_id,
                            &self.processor_config,
                            &classes,
                            lp_slice,
                            enc_out.valid_mel_frames[local_idx],
                            bnd_slice,
                        );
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
                    chunk_word_ranges.push(word_start..all_words.len());
                }
            } else {
                let word_pos = all_words.len();
                chunk_word_ranges.resize_with(chunk_word_ranges.len() + batch_chunks.len(), || {
                    word_pos..word_pos
                });
            }
            chunk_texts.extend(decoded_texts);
        }

        let refs: Vec<&str> = chunk_texts.iter().map(String::as_str).collect();
        let full_text = join_chunk_texts(&refs, opts.language.as_deref());
        let segments = if opts.include_segments {
            let seg_inputs: Vec<ChunkSegmentInput<'_>> = chunks
                .iter()
                .zip(chunk_texts.iter())
                .zip(chunk_word_ranges.iter())
                .map(|((chunk, text), range)| ChunkSegmentInput {
                    text: text.as_str(),
                    start_secs: chunk.timestamp_offset_secs,
                    end_secs: chunk.timestamp_offset_secs
                        + (chunk.sample_count as f64) / sample_rate,
                    words: &all_words[range.clone()],
                })
                .collect();
            build_segments_from_chunks(
                &seg_inputs,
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

        let chunk_cfg = self.chunk_config();
        let mut prepared_reqs: Vec<Vec<PreparedAudioChunk>> = Vec::with_capacity(batch.len());
        for &(pcm, opts) in batch {
            let chunks = prepare_audio_chunks_with_extractor(
                pcm,
                chunk_cfg,
                &self.base_extractor,
                opts.dither,
                is_cancelled,
            )?;
            prepared_reqs.push(chunks);
        }
        let batch_slices: Vec<(&[PreparedAudioChunk], &TranscribeOptions)> = prepared_reqs
            .iter()
            .zip(batch.iter())
            .map(|(p, &(_, opts))| (p.as_slice(), opts))
            .collect();
        self.transcribe_batch_prepared(&batch_slices, is_cancelled)
    }

    /// Batch multiple concurrent pre-extracted transcription requests so their audio chunks
    /// share batched GPU FastConformer encoder passes and GPU CTC log-softmax gathers.
    pub fn transcribe_batch_prepared(
        &mut self,
        batch: &[(&[PreparedAudioChunk], &TranscribeOptions)],
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<TranscriptionResult>, CohereModelError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        if batch.len() == 1 {
            return Ok(vec![self.transcribe_prepared_chunks(
                batch[0].0,
                batch[0].1,
                is_cancelled,
            )?]);
        }

        struct FlatChunkRef<'a> {
            req_idx: usize,
            chunk: &'a PreparedAudioChunk,
        }

        let sample_rate = f64::from(self.processor_config.feature_extractor.sampling_rate);
        let mut prompts = Vec::with_capacity(batch.len());
        let mut durations = Vec::with_capacity(batch.len());
        let mut chunk_counts = Vec::with_capacity(batch.len());
        let mut flat_chunks: Vec<FlatChunkRef<'_>> = Vec::new();

        let mut any_ctc = false;
        let mut any_boundary = false;

        for (req_idx, &(chunks, opts)) in batch.iter().enumerate() {
            if is_cancelled() {
                return Err(CohereModelError::Cancelled);
            }
            validate_temperature(opts.temperature)?;
            let prompt =
                self.tokenizer
                    .prompt_ids(opts.language.as_deref(), opts.transcript_mode, true)?;
            prompts.push(prompt);
            let total_samples: usize = chunks.iter().map(|c| c.sample_count).sum();
            durations.push((total_samples as f64) / sample_rate);
            chunk_counts.push(chunks.len());

            if opts.include_timestamps || opts.include_segments {
                any_ctc = true;
                if opts.timestamp_resolution == TimestampResolution::Ms10 {
                    any_boundary = true;
                }
            }

            for chunk in chunks {
                flat_chunks.push(FlatChunkRef { req_idx, chunk });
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
        let mut per_req_chunk_word_ranges: Vec<Vec<std::ops::Range<usize>>> = chunk_counts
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
            let slice = &flat_chunks[start..end];
            let feats: Vec<LogMelFeatures> =
                slice.iter().map(|c| c.chunk.features.clone()).collect();

            let enc_out = self.run_encoder_and_cross_kv(&feats, enc_mode, true, None)?;
            let bnd_host = if enc_out.has_boundary_logits {
                Some(self.read_boundary_logits(&enc_out)?)
            } else {
                None
            };

            let mut decoded_texts: Vec<String> = Vec::with_capacity(slice.len());
            let all_greedy = slice
                .iter()
                .all(|fc| batch[fc.req_idx].1.temperature == 0.0);
            if slice.len() > 1 && all_greedy {
                let prompts_batch: Vec<[u32; crate::decoder::PROMPT_TOKEN_LEN]> =
                    slice.iter().map(|fc| prompts[fc.req_idx]).collect();
                let outcome = decode_chunks_batched_greedy(
                    &self.device,
                    &self.config,
                    &self.weights,
                    &mut self.dec_ws,
                    enc_out.enc_seq_len,
                    &enc_out.valid_enc_frames,
                    &prompts_batch,
                    self.generation_config.max_length,
                    self.options.allow_bf16_tensor_act,
                    is_cancelled,
                )?;
                let DecodeBatchOutcome::Completed(batch_gen_ids) = outcome else {
                    return Err(CohereModelError::Cancelled);
                };
                for gen_ids in batch_gen_ids {
                    decoded_texts.push(self.tokenizer.decode_transcript(&gen_ids)?);
                }
            } else {
                for (local_idx, fc) in slice.iter().enumerate() {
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
                    decoded_texts.push(self.tokenizer.decode_transcript(&gen_ids)?);
                }
            }

            if enc_out.has_ctc_logits {
                let blank_id = self.alignment_tokenizer.blank_id();
                let mut mapped_items: Vec<Option<crate::tokenizer::MappedCtcLabels>> =
                    Vec::with_capacity(slice.len());
                let mut union_classes: std::collections::BTreeSet<u32> =
                    std::collections::BTreeSet::new();
                for (fc, text) in slice.iter().zip(decoded_texts.iter()) {
                    let opts = batch[fc.req_idx].1;
                    let need_aln = opts.include_timestamps || opts.include_segments;
                    if !need_aln || text.is_empty() {
                        mapped_items.push(None);
                    } else {
                        let mapped = self.alignment_tokenizer.map_to_ctc_labels(
                            &self.tokenizer,
                            text,
                            opts.language.as_deref(),
                        )?;
                        if !mapped.labels.is_empty() {
                            union_classes.insert(blank_id);
                            for &lbl in &mapped.labels {
                                union_classes.insert(lbl);
                            }
                        }
                        mapped_items.push(Some(mapped));
                    }
                }

                let classes: Vec<u32> = union_classes.into_iter().collect();
                let gathered_per_chunk = if !classes.is_empty() {
                    Some(self.gather_ctc_log_probs_gpu(&enc_out, ctc_vocab, &classes)?)
                } else {
                    None
                };

                for (local_idx, (fc, mapped_opt)) in slice.iter().zip(mapped_items).enumerate() {
                    let req_idx = fc.req_idx;
                    let opts = batch[req_idx].1;
                    let word_start = per_req_words[req_idx].len();
                    if let Some(mapped) = mapped_opt {
                        let bnd_slice = if opts.timestamp_resolution == TimestampResolution::Ms10 {
                            bnd_host.as_ref().map(|all| all[local_idx].as_slice())
                        } else {
                            None
                        };
                        let lp_slice = gathered_per_chunk
                            .as_ref()
                            .map(|all| all[local_idx].as_slice())
                            .unwrap_or(&[]);
                        let aln = align_chunk_mapped_gathered(
                            &mapped,
                            blank_id,
                            &self.processor_config,
                            &classes,
                            lp_slice,
                            enc_out.valid_mel_frames[local_idx],
                            bnd_slice,
                        );
                        if per_req_err[req_idx].is_none() {
                            per_req_err[req_idx] = aln.alignment_error;
                        }
                        let offset = fc.chunk.timestamp_offset_secs;
                        for mut w in aln.words {
                            w.start = round_2dp(offset + w.start);
                            w.end = round_2dp(offset + w.end);
                            per_req_words[req_idx].push(w);
                        }
                    }
                    let word_end = per_req_words[req_idx].len();
                    per_req_chunk_word_ranges[req_idx].push(word_start..word_end);
                }
            } else {
                for fc in slice {
                    let word_pos = per_req_words[fc.req_idx].len();
                    per_req_chunk_word_ranges[fc.req_idx].push(word_pos..word_pos);
                }
            }

            for (fc, text) in slice.iter().zip(decoded_texts) {
                per_req_texts[fc.req_idx].push(text);
            }
        }

        let mut results = Vec::with_capacity(batch.len());
        for (req_idx, &(req_chunks, opts)) in batch.iter().enumerate() {
            let refs: Vec<&str> = per_req_texts[req_idx].iter().map(String::as_str).collect();
            let text = join_chunk_texts(&refs, opts.language.as_deref());
            let duration_secs = durations[req_idx];
            let segments = if opts.include_segments {
                let seg_inputs: Vec<ChunkSegmentInput<'_>> = req_chunks
                    .iter()
                    .zip(per_req_texts[req_idx].iter())
                    .zip(per_req_chunk_word_ranges[req_idx].iter())
                    .map(|((chunk, chunk_text), range)| ChunkSegmentInput {
                        text: chunk_text.as_str(),
                        start_secs: chunk.timestamp_offset_secs,
                        end_secs: chunk.timestamp_offset_secs
                            + (chunk.sample_count as f64) / sample_rate,
                        words: &per_req_words[req_idx][range.clone()],
                    })
                    .collect();
                build_segments_from_chunks(
                    &seg_inputs,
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
        let mut prepared = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            if is_cancelled() {
                return Err(CohereModelError::Cancelled);
            }
            let features = self
                .base_extractor
                .extract_log_mel_with_dither(chunk.samples, opts.dither)?;
            prepared.push(PreparedAudioChunk {
                features,
                sample_count: chunk.samples.len(),
                timestamp_offset_secs: chunk.timestamp_offset_secs,
            });
        }
        self.align_prepared_chunks(&prepared, text, opts, is_cancelled)
    }

    /// Run standalone encoder-only forced alignment over pre-extracted [`PreparedAudioChunk`]
    /// slices, fusing GPU `log_softmax_gather_cols_f32` directly into the encoder command buffer.
    pub fn align_prepared_chunks(
        &mut self,
        chunks: &[PreparedAudioChunk],
        text: &str,
        opts: &AlignOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<AlignmentResult, CohereModelError> {
        let sample_rate = f64::from(self.processor_config.feature_extractor.sampling_rate);
        let total_samples: usize = chunks.iter().map(|c| c.sample_count).sum();
        let duration_secs = (total_samples as f64) / sample_rate;
        if chunks.is_empty() || text.trim().is_empty() {
            return Ok(AlignmentResult {
                words: Vec::new(),
                unaligned_words: Vec::new(),
                alignment_error: None,
                duration_secs,
            });
        }

        // Validate language if provided and map target labels upfront so GPU gathers
        // only the unique target columns in the exact same encoder command buffer.
        let _ = self.tokenizer.language_token_id(opts.language.as_deref())?;
        let mapped = self.alignment_tokenizer.map_to_ctc_labels(
            &self.tokenizer,
            text,
            opts.language.as_deref(),
        )?;
        if mapped.labels.is_empty() {
            return Ok(AlignmentResult {
                words: Vec::new(),
                unaligned_words: Vec::new(),
                alignment_error: None,
                duration_secs,
            });
        }

        let blank_id = self.alignment_tokenizer.blank_id();
        let ctc_vocab = self.config.alignment_head_config.vocab_size;
        let (classes, _, _) =
            collect_unique_ctc_classes(&mapped, blank_id, ctc_vocab).map_err(|err| {
                CohereModelError::InvalidArgument {
                    reason: err.to_string(),
                }
            })?;

        let enc_mode = EncoderRunMode::AlignOnly(opts.timestamp_resolution);
        let max_batch = self.options.max_batch_chunks.max(1);

        let mut all_ctc_lp: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
        let mut all_bnd: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
        let mut all_valid_mel: Vec<usize> = Vec::with_capacity(chunks.len());

        for start in (0..chunks.len()).step_by(max_batch) {
            if is_cancelled() {
                return Err(CohereModelError::Cancelled);
            }
            let end = (start + max_batch).min(chunks.len());
            let feats: Vec<LogMelFeatures> = chunks[start..end]
                .iter()
                .map(|c| c.features.clone())
                .collect();
            let enc_out = self.run_encoder_and_cross_kv(&feats, enc_mode, false, Some(&classes))?;
            all_valid_mel.extend_from_slice(&enc_out.valid_mel_frames);
            all_ctc_lp.extend(self.read_gathered_ctc_log_probs(&enc_out, classes.len())?);
            if enc_out.has_boundary_logits {
                all_bnd.extend(self.read_boundary_logits(&enc_out)?);
            }
        }

        let outcome = if chunks.len() == 1 {
            align_chunk_mapped_gathered(
                &mapped,
                blank_id,
                &self.processor_config,
                &classes,
                &all_ctc_lp[0],
                all_valid_mel[0],
                all_bnd.first().map(Vec::as_slice),
            )
        } else {
            let lp_refs: Vec<&[f32]> = all_ctc_lp.iter().map(Vec::as_slice).collect();
            let bnd_refs_vec: Option<Vec<&[f32]>> = if !all_bnd.is_empty() {
                Some(all_bnd.iter().map(Vec::as_slice).collect())
            } else {
                None
            };
            align_text_across_chunks_mapped_gathered(
                &mapped,
                blank_id,
                &self.processor_config,
                &classes,
                &lp_refs,
                &all_valid_mel,
                bnd_refs_vec.as_deref(),
            )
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
        let mut features = Vec::with_capacity(pcms.len());
        for &pcm in pcms {
            features.push(
                self.base_extractor
                    .extract_log_mel_with_dither(pcm, dither)?,
            );
        }
        let enc_out = self.run_encoder_and_cross_kv(&features, mode, false, None)?;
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

    fn ensure_ctc_gather_buffers(
        &mut self,
        num_cols: usize,
        total_rows: usize,
    ) -> Result<(), GpuError> {
        let col_bytes = num_cols.max(1) * size_of::<u32>();
        if self
            .ctc_col_ids_buf
            .as_ref()
            .is_none_or(|b| b.len() < col_bytes)
        {
            self.ctc_col_ids_buf = Some(self.device.buffer(col_bytes.max(1024))?);
        }
        let out_bytes = total_rows.max(1) * num_cols.max(1) * size_of::<f32>();
        if self
            .ctc_gathered_buf
            .as_ref()
            .is_none_or(|b| b.len() < out_bytes)
        {
            self.ctc_gathered_buf = Some(self.device.buffer(out_bytes.max(64 * 1024))?);
        }
        Ok(())
    }

    fn write_ctc_col_ids(&mut self, classes: &[u32]) -> Result<(), GpuError> {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(classes));
        for &c in classes {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        self.ctc_col_ids_buf
            .as_mut()
            .expect("ctc_col_ids_buf allocated")
            .write_bytes(&bytes)
    }

    fn gather_ctc_log_probs_gpu(
        &mut self,
        enc_out: &EncoderBatchOutput,
        ctc_vocab: usize,
        classes: &[u32],
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let num_cols = classes.len();
        let total_valid_rows: usize = enc_out.valid_enc_frames.iter().sum();
        self.ensure_ctc_gather_buffers(num_cols, total_valid_rows)?;
        self.write_ctc_col_ids(classes)?;

        let col_buf = self
            .ctc_col_ids_buf
            .as_ref()
            .expect("ctc_col_ids_buf allocated");
        let out_buf = self
            .ctc_gathered_buf
            .as_ref()
            .expect("ctc_gathered_buf allocated");

        let encoder = self.device.encode()?;
        let mut out_row_cursor = 0usize;
        for (b, &valid_t) in enc_out.valid_enc_frames.iter().enumerate() {
            if valid_t == 0 {
                continue;
            }
            let logits_offset_bytes = b * enc_out.enc_seq_len * ctc_vocab * size_of::<f32>();
            let out_offset_bytes = out_row_cursor * num_cols * size_of::<f32>();
            encode_log_softmax_gather_cols_f32(
                &encoder,
                &LogSoftmaxGatherLaunch {
                    rows: valid_t,
                    vocab_size: ctc_vocab,
                    num_cols,
                    logits: &self.enc_ws.ctc_logits,
                    logits_offset_bytes,
                    col_ids: col_buf,
                    out: out_buf,
                    out_offset_bytes,
                },
            )?;
            out_row_cursor += valid_t;
        }
        encoder.finish()?;
        self.read_gathered_ctc_log_probs(enc_out, num_cols)
    }

    fn read_gathered_ctc_log_probs(
        &self,
        enc_out: &EncoderBatchOutput,
        num_cols: usize,
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let out_buf = self
            .ctc_gathered_buf
            .as_ref()
            .expect("ctc_gathered_buf allocated");
        let mut out = Vec::with_capacity(enc_out.batch_size);
        let mut row_cursor = 0usize;
        for &valid_t in &enc_out.valid_enc_frames {
            if valid_t == 0 {
                out.push(Vec::new());
                continue;
            }
            let byte_off = row_cursor * num_cols * size_of::<f32>();
            out.push(out_buf.read_range_f32(byte_off, valid_t * num_cols)?);
            row_cursor += valid_t;
        }
        Ok(out)
    }

    fn run_encoder_and_cross_kv(
        &mut self,
        features: &[LogMelFeatures],
        mode: EncoderRunMode,
        prepare_cross_kv: bool,
        gather_ctc_classes: Option<&[u32]>,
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

        if let Some(classes) = gather_ctc_classes.filter(|c| !c.is_empty() && need_ctc) {
            let total_valid_rows: usize = valid_enc_frames.iter().sum();
            self.ensure_ctc_gather_buffers(classes.len(), total_valid_rows)?;
            self.write_ctc_col_ids(classes)?;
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
        if let Some(classes) =
            gather_ctc_classes.filter(|c| !c.is_empty() && enc_out.has_ctc_logits)
        {
            let ctc_vocab = self.config.alignment_head_config.vocab_size;
            let num_cols = classes.len();
            let col_buf = self
                .ctc_col_ids_buf
                .as_ref()
                .expect("ctc_col_ids_buf allocated");
            let out_buf = self
                .ctc_gathered_buf
                .as_ref()
                .expect("ctc_gathered_buf allocated");
            let mut out_row_cursor = 0usize;
            for (bi, &valid_t) in enc_out.valid_enc_frames.iter().enumerate() {
                if valid_t == 0 {
                    continue;
                }
                let logits_offset_bytes = bi * enc_out.enc_seq_len * ctc_vocab * size_of::<f32>();
                let out_offset_bytes = out_row_cursor * num_cols * size_of::<f32>();
                encode_log_softmax_gather_cols_f32(
                    &encoder,
                    &LogSoftmaxGatherLaunch {
                        rows: valid_t,
                        vocab_size: ctc_vocab,
                        num_cols,
                        logits: &self.enc_ws.ctc_logits,
                        logits_offset_bytes,
                        col_ids: col_buf,
                        out: out_buf,
                        out_offset_bytes,
                    },
                )?;
                out_row_cursor += valid_t;
            }
        }
        encoder.finish()?;
        Ok(enc_out)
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
