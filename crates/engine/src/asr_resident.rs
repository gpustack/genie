#![forbid(unsafe_code)]

//! Resident speech-to-text and forced-alignment engine for `cohere_asr_v2`.
//!
//! Owns one [`cohere_asr_v2::CohereAsrV2Model`] on a dedicated Metal execution
//! thread (`"genie-asr"`), matching [`crate::Engine`] and [`crate::ClefEngine`]'s
//! single-device ownership model while keeping audio decoding and resampling on
//! caller blocking threads so concurrent HTTP uploads never stall the GPU queue.
//!
//! Multi-chunk recordings and concurrent queued transcription requests share
//! batched FastConformer encoder passes up to a UMA-geometry-derived chunk
//! capacity (`compute_max_batch_chunks`). Cancellation is honored before audio
//! decode, after audio decode, while waiting in the queue, between audio chunks,
//! and on every autoregressive decoder token step.
//!
//! In a coalesced multi-request batch:
//! - Cancelling a single member does **not** abort healthy sibling requests;
//!   the cancelled caller receives [`AsrError::Cancelled`] once the batch
//!   finishes, and GPU execution aborts mid-batch only once every member
//!   cancels or the engine closes.
//! - Pre-GPU / device batch errors are all-or-nothing across the batch, so all
//!   per-request input validation (`dither`, `temperature`, `language`) and
//!   audio decoding / log-Mel extraction run upfront on caller threads before
//!   batch admission.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use audio::{
    decode_audio_owned_with_hint, split_audio_chunks_with_config, AudioError, ChunkConfig,
    CohereAsrFeatureExtractor, DecodeOptions,
};
use cohere_asr_v2::{
    prepare_audio_chunks_with_extractor, AlignOptions, AlignmentResult, CohereAsrV2Model,
    CohereAsrV2PlanningBytes, CohereModelError, CohereRuntimeOptions, PreparedAudioChunk,
    TimestampResolution, TranscribeOptions, TranscriptMode, TranscriptionResult,
    DEFAULT_MAX_BATCH_CHUNKS, SUPPORTED_LANGUAGES,
};

use crate::error::EngineError;
use crate::startup_log::{
    detect_weight_format, DeviceSummary, ModelSummary, ModelTopology, PrecisionSummary,
    PrefillAccelerationSummary, PrefixCacheSummary, SpeculativeSummary, StartupEntryLog,
};

const GIB: u64 = 1024 * 1024 * 1024;
/// Upper bound on how long the GPU worker waits for sibling `Transcribe`
/// requests that are already inside fast log-Mel extraction (`~1-3 ms` per
/// `<= 35 s` chunk) to join a coalesced batch. Ensures an unexpected CPU stall
/// can never hold up an idle GPU.
const MAX_MEL_COALESCE_TIMEOUT: Duration = Duration::from_millis(8);

/// Return `true` when `directory` contains a `cohere_asr_v2` checkpoint.
pub fn is_cohere_asr_v2_directory(directory: &Path) -> bool {
    cohere_asr_v2::is_cohere_asr_v2_directory(directory)
}

/// Startup configuration for [`AsrEngine`].
#[derive(Debug, Clone)]
pub struct AsrEngineConfig {
    /// Maximum number of waiting requests admitted into the serialized GPU queue.
    pub queue_capacity: usize,
    /// Target maximum concurrent requests / chunk batch cap (`>= 1`).
    pub max_concurrency: usize,
    /// Audio decoding limits (streaming PCM duration cap and minimum length).
    pub decode_options: DecodeOptions,
}

impl Default for AsrEngineConfig {
    fn default() -> Self {
        Self {
            queue_capacity: 16,
            max_concurrency: DEFAULT_MAX_BATCH_CHUNKS,
            decode_options: DecodeOptions::default(),
        }
    }
}

/// One transcription request submitted to [`AsrEngine::transcribe`].
#[derive(Debug, Clone)]
pub struct AsrTranscribeRequest {
    /// Raw encoded audio file bytes (WAV, FLAC, MP3, M4A, OGG/Vorbis, OGG/Opus).
    pub audio: Vec<u8>,
    /// Optional filename or extension hint for container probing.
    pub filename: Option<String>,
    /// Optional ISO-639-1 language code (`None` requests `<|unklang|>` auto-detection).
    pub language: Option<String>,
    /// Transcript formatting style (`Verbatim` or `Clean`).
    pub transcript_mode: TranscriptMode,
    /// Sampling temperature in `[0.0, 1.0]` (`0.0` = deterministic greedy argmax).
    pub temperature: f64,
    /// Deterministic RNG seed used when `temperature > 0.0`.
    pub seed: u64,
    /// Compute word timestamps (`aux_ctc`) during the encoder pass.
    pub include_timestamps: bool,
    /// Build sentence/clause segment cues.
    pub include_segments: bool,
    /// Word timestamp alignment resolution (`10ms` or `80ms`).
    pub timestamp_resolution: TimestampResolution,
    /// Feature-extractor dither (`0.0` deterministic default).
    pub dither: f32,
}

/// One standalone forced-alignment request submitted to [`AsrEngine::align`].
#[derive(Debug, Clone)]
pub struct AsrAlignRequest {
    /// Raw encoded audio file bytes (WAV, FLAC, MP3, M4A, OGG/Vorbis, OGG/Opus).
    pub audio: Vec<u8>,
    /// Optional filename or extension hint for container probing.
    pub filename: Option<String>,
    /// Transcript text to force-align against the audio.
    pub text: String,
    /// Optional ISO-639-1 language code (`None` for auto).
    pub language: Option<String>,
    /// Word timestamp alignment resolution (`10ms` early-exits at boundary layer, `80ms` at layer 8).
    pub timestamp_resolution: TimestampResolution,
    /// Feature-extractor dither (`0.0` deterministic default).
    pub dither: f32,
}

/// Error returned by [`AsrEngine::transcribe`] or [`AsrEngine::align`],
/// preserving typed audio, engine-overload, validation, cancellation, and
/// device/tokenizer failure distinctions.
#[derive(Debug)]
pub enum AsrError {
    /// Engine-level refusal (`QueueFull`, `Overloaded`, `WorkerGone`).
    Engine(EngineError),
    /// Audio decoding, format, duration, or Mel-extraction error.
    Audio(AudioError),
    /// Caller-supplied parameter failed validation (mapped to HTTP `400`).
    InvalidRequest(String),
    /// Tokenizer error while encoding prompts or alignment targets.
    Tokenizer(String),
    /// Metal GPU execution failure.
    Device(String),
    /// Request was cancelled via its cancel token.
    Cancelled,
}

impl std::fmt::Display for AsrError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Engine(error) => std::fmt::Display::fmt(error, formatter),
            Self::Audio(error) => std::fmt::Display::fmt(error, formatter),
            Self::InvalidRequest(reason) => formatter.write_str(reason),
            Self::Tokenizer(reason) => write!(formatter, "tokenizer: {reason}"),
            Self::Device(reason) => write!(formatter, "device: {reason}"),
            Self::Cancelled => formatter.write_str("the audio request was cancelled"),
        }
    }
}

impl std::error::Error for AsrError {}

/// Static metadata about a loaded [`AsrEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsrEngineInfo {
    /// Maximum decoder token sequence length (`generation_config.max_length`).
    pub max_length: usize,
    /// Maximum audio chunks batched per FastConformer encoder pass (UMA-bounded).
    pub max_batch_chunks: usize,
    /// Configured maximum request concurrency.
    pub max_concurrency: usize,
    /// Maximum audio clip length per chunk in samples (`35 s * 16 kHz = 560_000`).
    pub max_chunk_samples: usize,
}

/// Derive the maximum number of 35 s audio chunks to batch in a single
/// FastConformer encoder pass directly from post-OS-reserve UMA budget and
/// exact per-chunk workspace byte geometry (zero magic constants).
///
/// Leaves half of remaining post-weight headroom unallocated for transient
/// buffers, then divides by `planning.per_chunk_workspace_bytes` and clamps to
/// `1..=max_concurrency.max(DEFAULT_MAX_BATCH_CHUNKS)`.
pub fn compute_max_batch_chunks(
    post_os_uma_budget_bytes: u64,
    planning: CohereAsrV2PlanningBytes,
    max_concurrency: usize,
) -> usize {
    let target_cap = max_concurrency.max(DEFAULT_MAX_BATCH_CHUNKS).max(1);
    let fixed_bytes = planning
        .weight_bytes
        .saturating_add(planning.per_stream_decoder_bytes);
    if post_os_uma_budget_bytes <= fixed_bytes || planning.per_chunk_workspace_bytes == 0 {
        return 1;
    }
    let available = post_os_uma_budget_bytes - fixed_bytes;
    // Budget at most half of remaining post-weight headroom to encoder batch scratch.
    let chunk_budget = available / 2;
    let fit = (chunk_budget / planning.per_chunk_workspace_bytes) as usize;
    fit.clamp(1, target_cap)
}

/// Physical host UMA budget after subtracting macOS's OS reserve
/// (`max(10% total UMA, 2 GiB)`), matching `planner::HostProfile`.
///
/// Intentionally computes `usable.saturating_sub(os_reserve)` so runtime
/// `compute_max_batch_chunks` matches `crates/genie/src/planner.rs`
/// (`safe_budget_bytes() + SCRATCH_RESERVE_BYTES`) on 8 GiB Macs
/// (`usable = 6 GiB`, `os_reserve = 2 GiB`, `post_os = 4 GiB`).
fn host_post_os_uma_budget_bytes() -> u64 {
    let total = metal::os::total_memory_bytes().unwrap_or(0);
    let three_quarters = ((u128::from(total) * 3) / 4) as u64;
    let ws = metal::nn::Device::open(&[])
        .ok()
        .map(|dev| dev.recommended_max_working_set_bytes())
        .unwrap_or(0);
    let usable = match (three_quarters, ws) {
        (0, w) => w,
        (t, 0) => t,
        (t, w) => t.min(w),
    };
    if total == 0 || usable == 0 {
        metal::log_warn!(
            metal::log::LogDomain::Engine,
            "asr_resident: unable to query host UMA budget (total={total}, usable={usable}); falling back to conservative single-chunk batching"
        );
    }
    let os_reserve = (total / 10).max(2 * GIB);
    usable.saturating_sub(os_reserve)
}

fn extension_hint_from_filename(filename: Option<&str>) -> Option<&str> {
    let name = filename?.trim();
    if name.is_empty() {
        return None;
    }
    Path::new(name)
        .extension()
        .and_then(|ext| ext.to_str())
        .filter(|ext| !ext.is_empty())
}

fn validate_language_opt(language: Option<&str>) -> Result<Option<String>, AsrError> {
    let Some(raw) = language else {
        return Ok(None);
    };
    let normalized = raw.trim().to_ascii_lowercase();
    if normalized.is_empty() || normalized == "auto" {
        return Ok(None);
    }
    if SUPPORTED_LANGUAGES.contains(&normalized.as_str()) {
        Ok(Some(normalized))
    } else {
        Err(AsrError::InvalidRequest(format!(
            "unsupported language '{raw}'; expected one of: {} or 'auto'",
            SUPPORTED_LANGUAGES.join(", ")
        )))
    }
}

fn validate_temperature(temperature: f64) -> Result<(), AsrError> {
    if !temperature.is_finite() || !(0.0..=1.0).contains(&temperature) {
        return Err(AsrError::InvalidRequest(format!(
            "temperature must be finite in [0.0, 1.0], got {temperature}"
        )));
    }
    Ok(())
}

fn validate_dither(dither: f32) -> Result<(), AsrError> {
    if !dither.is_finite() || dither < 0.0 {
        return Err(AsrError::Audio(AudioError::InvalidConfig {
            reason: format!("dither must be finite and >= 0.0, got {dither}"),
        }));
    }
    Ok(())
}

fn map_model_error(error: CohereModelError) -> AsrError {
    match error {
        CohereModelError::Cancelled => AsrError::Cancelled,
        CohereModelError::Audio(err) => AsrError::Audio(err),
        CohereModelError::InvalidArgument { reason } => AsrError::InvalidRequest(reason),
        CohereModelError::Tokenizer(err) => AsrError::Tokenizer(err.to_string()),
        CohereModelError::Gpu(err) => AsrError::Device(err.to_string()),
        CohereModelError::Config(err) => AsrError::Device(err.to_string()),
        CohereModelError::Weights(err) => AsrError::Device(err.to_string()),
    }
}

/// Clone a per-model [`AsrError`] for fan-out across a failed concurrent batch
/// without collapsing typed [`AudioError`] or validation kinds into `Device`.
fn clone_batch_error(error: &AsrError) -> AsrError {
    match error {
        AsrError::Audio(err) => AsrError::Audio(err.clone()),
        AsrError::InvalidRequest(msg) => AsrError::InvalidRequest(msg.clone()),
        AsrError::Tokenizer(msg) => AsrError::Tokenizer(msg.clone()),
        AsrError::Device(msg) => AsrError::Device(msg.clone()),
        AsrError::Cancelled => AsrError::Cancelled,
        AsrError::Engine(EngineError::QueueFull { capacity }) => {
            AsrError::Engine(EngineError::QueueFull {
                capacity: *capacity,
            })
        }
        AsrError::Engine(EngineError::Overloaded(msg)) => {
            AsrError::Engine(EngineError::Overloaded(msg.clone()))
        }
        AsrError::Engine(EngineError::WorkerGone) => AsrError::Engine(EngineError::WorkerGone),
        AsrError::Engine(other) => AsrError::Device(other.to_string()),
    }
}

/// Resolve an abort returned by the model into either caller [`AsrError::Cancelled`]
/// or worker shutdown [`EngineError::WorkerGone`] (HTTP 503).
fn map_model_error_for_caller(
    error: CohereModelError,
    caller_cancel: &AtomicBool,
    worker_closed: &AtomicBool,
) -> AsrError {
    if matches!(error, CohereModelError::Cancelled)
        && !caller_cancel.load(Ordering::SeqCst)
        && worker_closed.load(Ordering::SeqCst)
    {
        return AsrError::Engine(EngineError::WorkerGone);
    }
    map_model_error(error)
}

struct TranscribeWork {
    pcm: Vec<f32>,
    prepared: Option<Vec<PreparedAudioChunk>>,
    estimated_chunks: usize,
    options: TranscribeOptions,
    cancel: Arc<AtomicBool>,
    reply: SyncSender<Result<TranscriptionResult, AsrError>>,
}

struct AlignWork {
    pcm: Vec<f32>,
    prepared: Option<Vec<PreparedAudioChunk>>,
    text: String,
    options: AlignOptions,
    cancel: Arc<AtomicBool>,
    reply: SyncSender<Result<AlignmentResult, AsrError>>,
}

enum AsrWorkItem {
    Transcribe(TranscribeWork),
    Align(AlignWork),
}

impl AsrWorkItem {
    fn is_cancelled(&self) -> bool {
        match self {
            Self::Transcribe(work) => work.cancel.load(Ordering::SeqCst),
            Self::Align(work) => work.cancel.load(Ordering::SeqCst),
        }
    }

    fn finish_cancelled(self) {
        match self {
            Self::Transcribe(work) => {
                let _ = work.reply.send(Err(AsrError::Cancelled));
            }
            Self::Align(work) => {
                let _ = work.reply.send(Err(AsrError::Cancelled));
            }
        }
    }

    fn finish_worker_gone(self) {
        match self {
            Self::Transcribe(work) => {
                let _ = work
                    .reply
                    .send(Err(AsrError::Engine(EngineError::WorkerGone)));
            }
            Self::Align(work) => {
                let _ = work
                    .reply
                    .send(Err(AsrError::Engine(EngineError::WorkerGone)));
            }
        }
    }
}

struct AsrQueue {
    entries: VecDeque<AsrWorkItem>,
    capacity: usize,
    closed: bool,
}

struct AsrEngineInner {
    info: AsrEngineInfo,
    default_dither: f32,
    decode_options: DecodeOptions,
    chunk_config: ChunkConfig,
    extractor: Option<Arc<CohereAsrFeatureExtractor>>,
    preparing_count: Arc<AtomicUsize>,
    intake: Arc<(Mutex<AsrQueue>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
    closed: Arc<AtomicBool>,
}

/// RAII guard tracking concurrent caller threads actively decoding audio and
/// extracting log-Mel features so the GPU worker can coalesce in-flight bursts
/// without any idle sleep or magic timer.
struct PreparingGuard<'a> {
    counter: &'a AtomicUsize,
    intake: &'a (Mutex<AsrQueue>, Condvar),
    active: bool,
}

impl<'a> PreparingGuard<'a> {
    fn enter(counter: &'a AtomicUsize, intake: &'a (Mutex<AsrQueue>, Condvar)) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self {
            counter,
            intake,
            active: true,
        }
    }

    fn finish_under_lock(mut self, cvar: &Condvar) {
        if self.active {
            self.active = false;
            if self.counter.fetch_sub(1, Ordering::AcqRel) == 1 {
                cvar.notify_one();
            }
        }
    }
}

impl Drop for PreparingGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let (lock, cvar) = self.intake;
            let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if self.counter.fetch_sub(1, Ordering::AcqRel) == 1 {
                cvar.notify_one();
            }
        }
    }
}

/// Cloneable, thread-safe handle to a resident `cohere_asr_v2` speech engine.
///
/// Requests may be submitted concurrently from Tokio `spawn_blocking` threads;
/// pure-Rust audio decoding runs concurrently on the caller thread while GPU
/// FastConformer encoding, autoregressive decoding, and forced alignment run on
/// the engine's dedicated Metal execution thread with multi-chunk and
/// cross-request encoder batching.
#[derive(Clone)]
pub struct AsrEngine {
    inner: Arc<AsrEngineInner>,
}

impl std::fmt::Debug for AsrEngine {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AsrEngine")
            .field("info", &self.inner.info)
            .field("closed", &self.inner.closed.load(Ordering::Relaxed))
            .finish()
    }
}

impl AsrEngine {
    /// Open a `cohere_asr_v2` checkpoint directory on its dedicated Metal
    /// execution thread using the given [`AsrEngineConfig`].
    pub fn open(directory: &Path, config: AsrEngineConfig) -> Result<Self, EngineError> {
        if config.queue_capacity == 0 {
            return Err(EngineError::InvalidConfig(
                "queue_capacity must be at least 1".to_string(),
            ));
        }
        if config.max_concurrency == 0 {
            return Err(EngineError::InvalidConfig(
                "max_concurrency must be at least 1".to_string(),
            ));
        }
        if !cohere_asr_v2::is_cohere_asr_v2_directory(directory) {
            return Err(EngineError::Model(format!(
                "'{}' is not a cohere_asr_v2 checkpoint directory",
                directory.display()
            )));
        }

        let planning = cohere_asr_v2::planning_bytes(directory)
            .map_err(|err| EngineError::Model(err.to_string()))?;
        let post_os_uma = host_post_os_uma_budget_bytes();
        let max_batch_chunks =
            compute_max_batch_chunks(post_os_uma, planning, config.max_concurrency);

        let dir_owned = directory.to_path_buf();
        let queue_capacity = config.queue_capacity;
        let max_concurrency = config.max_concurrency;
        let decode_options = config.decode_options;

        let intake = Arc::new((
            Mutex::new(AsrQueue {
                entries: VecDeque::with_capacity(queue_capacity),
                capacity: queue_capacity,
                closed: false,
            }),
            Condvar::new(),
        ));
        let intake_for_worker = Arc::clone(&intake);
        let closed = Arc::new(AtomicBool::new(false));
        let closed_for_worker = Arc::clone(&closed);
        let preparing_count = Arc::new(AtomicUsize::new(0));
        let preparing_for_worker = Arc::clone(&preparing_count);

        type ReadyPayload = (
            AsrEngineInfo,
            f32,
            ChunkConfig,
            Arc<CohereAsrFeatureExtractor>,
        );
        let (ready_tx, ready_rx) = sync_channel::<Result<ReadyPayload, EngineError>>(1);

        let worker = std::thread::Builder::new()
            .name("genie-asr".to_string())
            .spawn(move || {
                metal::os::set_current_thread_user_interactive_qos();
                let runtime_opts = CohereRuntimeOptions {
                    max_batch_chunks,
                    ..CohereRuntimeOptions::default()
                };
                let model = match CohereAsrV2Model::open_with_options(&dir_owned, runtime_opts) {
                    Ok(model) => model,
                    Err(CohereModelError::Gpu(err)) => {
                        let _ = ready_tx.send(Err(EngineError::Device(err.to_string())));
                        return;
                    }
                    Err(other) => {
                        let _ = ready_tx.send(Err(EngineError::Model(other.to_string())));
                        return;
                    }
                };

                for warning in model.warnings() {
                    metal::log_warn!(metal::log::LogDomain::Engine, "{warning}");
                }

                let fe = &model.processor_config().feature_extractor;
                let default_dither = if fe.dither.is_finite() && fe.dither >= 0.0 {
                    fe.dither
                } else {
                    0.0
                };
                let chunk_config = model.chunk_config();
                let extractor = match CohereAsrFeatureExtractor::new(model.log_mel_config()) {
                    Ok(ext) => Arc::new(ext),
                    Err(err) => {
                        let _ = ready_tx.send(Err(EngineError::Model(err.to_string())));
                        return;
                    }
                };
                let max_chunk_samples = ((fe.max_audio_clip_s * f64::from(fe.sampling_rate))
                    .round()
                    .max(1.0)) as usize;
                let max_length = model.generation_config().max_length;
                let info = AsrEngineInfo {
                    max_length,
                    max_batch_chunks,
                    max_concurrency,
                    max_chunk_samples,
                };

                StartupEntryLog {
                    device: DeviceSummary::from_device(model.device()),
                    model: ModelSummary {
                        model_type: cohere_asr_v2::MODEL_TYPE.to_string(),
                        topology: ModelTopology::EncoderDecoder,
                        context: max_length,
                        concurrency: max_concurrency,
                    },
                    precision: PrecisionSummary {
                        weight_format: detect_weight_format(&dir_owned),
                        kv_format: "fp32".to_string(),
                        activation_format: "fp32".to_string(),
                    },
                    prefill_acceleration: PrefillAccelerationSummary::gpu_reason(
                        "encoder-decoder ASR",
                    ),
                    experts: None,
                    ple: None,
                    speculative: SpeculativeSummary::Off {
                        reason: "encoder-decoder ASR".to_string(),
                    },
                    prefix_cache: PrefixCacheSummary::Off,
                }
                .emit();

                if ready_tx
                    .send(Ok((info, default_dither, chunk_config, extractor)))
                    .is_err()
                {
                    return;
                }

                serve_asr(
                    model,
                    max_batch_chunks,
                    intake_for_worker,
                    &preparing_for_worker,
                    &closed_for_worker,
                );
            })
            .map_err(|error| {
                EngineError::Device(format!("cannot start the ASR execution thread: {error}"))
            })?;

        let (info, default_dither, chunk_config, extractor) = match ready_rx.recv() {
            Ok(Ok(ready)) => ready,
            Ok(Err(error)) => {
                let _ = worker.join();
                return Err(error);
            }
            Err(_) => {
                let _ = worker.join();
                return Err(EngineError::WorkerGone);
            }
        };

        Ok(Self {
            inner: Arc::new(AsrEngineInner {
                info,
                default_dither,
                decode_options,
                chunk_config,
                extractor: Some(extractor),
                preparing_count,
                intake,
                worker: Mutex::new(Some(worker)),
                closed,
            }),
        })
    }

    /// Static runtime metadata for this engine.
    pub fn info(&self) -> &AsrEngineInfo {
        &self.inner.info
    }

    /// Default feature-extractor dither read from `processor_config.json`
    /// (`1e-5` on Cohere Transcribe 2.0 / Nano).
    pub fn default_dither(&self) -> f32 {
        self.inner.default_dither
    }

    /// Decode encoded audio bytes and extract log-Mel features on the caller
    /// thread, enqueue onto the serialized Metal worker, and return the
    /// completed transcription.
    pub fn transcribe(
        &self,
        request: AsrTranscribeRequest,
        cancel: Arc<AtomicBool>,
    ) -> Result<TranscriptionResult, AsrError> {
        if cancel.load(Ordering::SeqCst) {
            return Err(AsrError::Cancelled);
        }
        validate_temperature(request.temperature)?;
        validate_dither(request.dither)?;
        let language = validate_language_opt(request.language.as_deref())?;
        let ext_hint = extension_hint_from_filename(request.filename.as_deref());

        // Decode audio and split into quiet-point chunks BEFORE entering
        // `PreparingGuard`, so a slow multi-second MP3/M4A decode or a long
        // multi-chunk recording never signals `preparing_count` to the GPU
        // worker or stalls a ready short request.
        let decoded =
            decode_audio_owned_with_hint(request.audio, ext_hint, &self.inner.decode_options)
                .map_err(AsrError::Audio)?;
        if cancel.load(Ordering::SeqCst) {
            return Err(AsrError::Cancelled);
        }

        let (pcm, prepared, estimated_chunks, prep_guard) = if let Some(extractor) =
            &self.inner.extractor
        {
            let audio_chunks =
                split_audio_chunks_with_config(&decoded.samples, self.inner.chunk_config)
                    .map_err(AsrError::Audio)?;
            let chunk_count = audio_chunks.len();
            let prep_guard = if chunk_count > 0 && chunk_count < self.inner.info.max_batch_chunks {
                Some(PreparingGuard::enter(
                    &self.inner.preparing_count,
                    &self.inner.intake,
                ))
            } else {
                None
            };
            let mut prepared_chunks = Vec::with_capacity(chunk_count);
            for chunk in audio_chunks {
                if cancel.load(Ordering::SeqCst) {
                    return Err(AsrError::Cancelled);
                }
                let features = extractor
                    .extract_log_mel_with_dither(chunk.samples, request.dither)
                    .map_err(AsrError::Audio)?;
                prepared_chunks.push(PreparedAudioChunk {
                    features,
                    sample_count: chunk.samples.len(),
                    timestamp_offset_secs: chunk.timestamp_offset_secs,
                });
            }
            let count = prepared_chunks.len().max(1);
            (Vec::new(), Some(prepared_chunks), count, prep_guard)
        } else {
            let count = decoded
                .samples
                .len()
                .div_ceil(self.inner.info.max_chunk_samples.max(1))
                .max(1);
            (decoded.samples, None, count, None)
        };

        let (reply_tx, reply_rx) = sync_channel(1);
        let work = AsrWorkItem::Transcribe(TranscribeWork {
            pcm,
            prepared,
            estimated_chunks,
            options: TranscribeOptions {
                language,
                transcript_mode: request.transcript_mode,
                temperature: request.temperature,
                seed: request.seed,
                include_timestamps: request.include_timestamps,
                include_segments: request.include_segments,
                timestamp_resolution: request.timestamp_resolution,
                dither: request.dither,
            },
            cancel,
            reply: reply_tx,
        });
        self.enqueue_with_prep(work, prep_guard)?;
        reply_rx
            .recv()
            .unwrap_or(Err(AsrError::Engine(EngineError::WorkerGone)))
    }

    /// Decode encoded audio bytes and extract log-Mel features on the caller
    /// thread, enqueue onto the serialized Metal worker, and run standalone
    /// encoder-only forced alignment (early-exiting at layer `8` for `80ms` or
    /// layer `18`/`24` for `10ms`).
    pub fn align(
        &self,
        request: AsrAlignRequest,
        cancel: Arc<AtomicBool>,
    ) -> Result<AlignmentResult, AsrError> {
        if cancel.load(Ordering::SeqCst) {
            return Err(AsrError::Cancelled);
        }
        if request.text.trim().is_empty() {
            return Err(AsrError::InvalidRequest(
                "alignment text must not be empty".to_string(),
            ));
        }
        validate_dither(request.dither)?;
        let language = validate_language_opt(request.language.as_deref())?;
        let ext_hint = extension_hint_from_filename(request.filename.as_deref());

        // `Align` items are never coalesced into `Transcribe` batches, so do
        // not touch `preparing_count` while preparing an alignment request.
        let decoded =
            decode_audio_owned_with_hint(request.audio, ext_hint, &self.inner.decode_options)
                .map_err(AsrError::Audio)?;
        if cancel.load(Ordering::SeqCst) {
            return Err(AsrError::Cancelled);
        }

        let (pcm, prepared) = if let Some(extractor) = &self.inner.extractor {
            let mut is_cancelled = || cancel.load(Ordering::SeqCst);
            let chunks = prepare_audio_chunks_with_extractor(
                &decoded.samples,
                self.inner.chunk_config,
                extractor,
                request.dither,
                &mut is_cancelled,
            )
            .map_err(map_model_error)?;
            (Vec::new(), Some(chunks))
        } else {
            (decoded.samples, None)
        };

        let (reply_tx, reply_rx) = sync_channel(1);
        let work = AsrWorkItem::Align(AlignWork {
            pcm,
            prepared,
            text: request.text,
            options: AlignOptions {
                language,
                timestamp_resolution: request.timestamp_resolution,
                dither: request.dither,
            },
            cancel,
            reply: reply_tx,
        });
        self.enqueue_with_prep(work, None)?;
        reply_rx
            .recv()
            .unwrap_or(Err(AsrError::Engine(EngineError::WorkerGone)))
    }

    fn enqueue_with_prep(
        &self,
        item: AsrWorkItem,
        prep_guard: Option<PreparingGuard<'_>>,
    ) -> Result<(), AsrError> {
        let (lock, cvar) = &*self.inner.intake;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prep_guard) = prep_guard {
            prep_guard.finish_under_lock(cvar);
        }
        if guard.closed || self.inner.closed.load(Ordering::SeqCst) {
            return Err(AsrError::Engine(EngineError::WorkerGone));
        }
        if guard.entries.len() >= guard.capacity {
            return Err(AsrError::Engine(EngineError::QueueFull {
                capacity: guard.capacity,
            }));
        }
        guard.entries.push_back(item);
        cvar.notify_one();
        Ok(())
    }

    /// Stop the execution thread, reject waiting requests with
    /// [`EngineError::WorkerGone`], and join the thread so all Metal buffers
    /// are released synchronously.
    pub fn shutdown(&self) {
        self.inner.closed.store(true, Ordering::SeqCst);
        {
            let (lock, cvar) = &*self.inner.intake;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.closed = true;
            while let Some(item) = guard.entries.pop_front() {
                item.finish_worker_gone();
            }
            cvar.notify_all();
        }
        let handle = self
            .inner
            .worker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

impl Drop for AsrEngineInner {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        {
            let (lock, cvar) = &*self.intake;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.closed = true;
            while let Some(item) = guard.entries.pop_front() {
                item.finish_worker_gone();
            }
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

trait AsrExecutor {
    fn transcribe_single(
        &mut self,
        pcm: &[f32],
        opts: &TranscribeOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<TranscriptionResult, CohereModelError>;

    fn transcribe_batch(
        &mut self,
        batch: &[(&[f32], &TranscribeOptions)],
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<TranscriptionResult>, CohereModelError>;

    fn align_single(
        &mut self,
        pcm: &[f32],
        text: &str,
        opts: &AlignOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<AlignmentResult, CohereModelError>;

    fn transcribe_prepared_single(
        &mut self,
        chunks: &[PreparedAudioChunk],
        opts: &TranscribeOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<TranscriptionResult, CohereModelError> {
        let _ = (chunks, opts, is_cancelled);
        Err(CohereModelError::InvalidArgument {
            reason: "prepared transcription unsupported by executor".to_string(),
        })
    }

    fn transcribe_prepared_batch(
        &mut self,
        batch: &[(&[PreparedAudioChunk], &TranscribeOptions)],
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<TranscriptionResult>, CohereModelError> {
        let _ = (batch, is_cancelled);
        Err(CohereModelError::InvalidArgument {
            reason: "prepared batch transcription unsupported by executor".to_string(),
        })
    }

    fn align_prepared_single(
        &mut self,
        chunks: &[PreparedAudioChunk],
        text: &str,
        opts: &AlignOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<AlignmentResult, CohereModelError> {
        let _ = (chunks, text, opts, is_cancelled);
        Err(CohereModelError::InvalidArgument {
            reason: "prepared alignment unsupported by executor".to_string(),
        })
    }
}

impl AsrExecutor for CohereAsrV2Model {
    fn transcribe_single(
        &mut self,
        pcm: &[f32],
        opts: &TranscribeOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<TranscriptionResult, CohereModelError> {
        self.transcribe_pcm(pcm, opts, is_cancelled)
    }

    fn transcribe_batch(
        &mut self,
        batch: &[(&[f32], &TranscribeOptions)],
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<TranscriptionResult>, CohereModelError> {
        self.transcribe_batch_pcm(batch, is_cancelled)
    }

    fn align_single(
        &mut self,
        pcm: &[f32],
        text: &str,
        opts: &AlignOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<AlignmentResult, CohereModelError> {
        self.align_pcm(pcm, text, opts, is_cancelled)
    }

    fn transcribe_prepared_single(
        &mut self,
        chunks: &[PreparedAudioChunk],
        opts: &TranscribeOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<TranscriptionResult, CohereModelError> {
        self.transcribe_prepared_chunks(chunks, opts, is_cancelled)
    }

    fn transcribe_prepared_batch(
        &mut self,
        batch: &[(&[PreparedAudioChunk], &TranscribeOptions)],
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<TranscriptionResult>, CohereModelError> {
        self.transcribe_batch_prepared(batch, is_cancelled)
    }

    fn align_prepared_single(
        &mut self,
        chunks: &[PreparedAudioChunk],
        text: &str,
        opts: &AlignOptions,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<AlignmentResult, CohereModelError> {
        self.align_prepared_chunks(chunks, text, opts, is_cancelled)
    }
}

fn serve_asr(
    model: CohereAsrV2Model,
    max_batch_chunks: usize,
    intake: Arc<(Mutex<AsrQueue>, Condvar)>,
    preparing_count: &AtomicUsize,
    closed: &AtomicBool,
) {
    serve_asr_with_executor(model, max_batch_chunks, intake, preparing_count, closed);
}

fn serve_asr_with_executor<E: AsrExecutor>(
    mut executor: E,
    max_batch_chunks: usize,
    intake: Arc<(Mutex<AsrQueue>, Condvar)>,
    preparing_count: &AtomicUsize,
    closed: &AtomicBool,
) {
    struct CloseOnDrop<'a> {
        intake: &'a (Mutex<AsrQueue>, Condvar),
        closed: &'a AtomicBool,
    }
    impl Drop for CloseOnDrop<'_> {
        fn drop(&mut self) {
            self.closed.store(true, Ordering::SeqCst);
            let (lock, cvar) = self.intake;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.closed = true;
            while let Some(item) = guard.entries.pop_front() {
                item.finish_worker_gone();
            }
            cvar.notify_all();
        }
    }

    let _close_guard = CloseOnDrop {
        intake: intake.as_ref(),
        closed,
    };

    let (lock, cvar) = &*intake;
    loop {
        let first = {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            while guard.entries.is_empty() && !guard.closed && !closed.load(Ordering::SeqCst) {
                guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            if guard.entries.is_empty() {
                break;
            }
            guard.entries.pop_front()
        };

        let Some(first) = first else {
            continue;
        };
        if first.is_cancelled() {
            first.finish_cancelled();
            continue;
        }

        match first {
            AsrWorkItem::Align(work) => {
                let mut is_cancelled =
                    || work.cancel.load(Ordering::SeqCst) || closed.load(Ordering::SeqCst);
                let result = if let Some(prepared) = work.prepared.as_deref() {
                    executor.align_prepared_single(
                        prepared,
                        &work.text,
                        &work.options,
                        &mut is_cancelled,
                    )
                } else {
                    executor.align_single(&work.pcm, &work.text, &work.options, &mut is_cancelled)
                }
                .map_err(|err| map_model_error_for_caller(err, &work.cancel, closed));
                let _ = work.reply.send(result);
            }
            AsrWorkItem::Transcribe(first_work) => {
                // Coalesce already-queued transcription requests — and when sibling
                // caller threads are actively finishing fast Mel extraction
                // (`preparing_count > 0` for `< max_batch_chunks` requests), wait
                // on the condvar up to `MAX_MEL_COALESCE_TIMEOUT` (zero idle sleep
                // when `preparing_count == 0`) so concurrent bursts enter one
                // batched GPU pass without ever risking head-of-line GPU stalls.
                let mut batch = vec![first_work];
                let mut batch_chunks = batch[0].estimated_chunks;
                {
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    let mut coalesce_deadline: Option<Instant> = None;
                    loop {
                        while batch_chunks < max_batch_chunks {
                            let Some(front) = guard.entries.front() else {
                                break;
                            };
                            if front.is_cancelled() {
                                if let Some(cancelled) = guard.entries.pop_front() {
                                    cancelled.finish_cancelled();
                                }
                                continue;
                            }
                            match front {
                                AsrWorkItem::Transcribe(next_work)
                                    if batch_chunks.saturating_add(next_work.estimated_chunks)
                                        <= max_batch_chunks =>
                                {
                                    if let Some(AsrWorkItem::Transcribe(work)) =
                                        guard.entries.pop_front()
                                    {
                                        batch_chunks =
                                            batch_chunks.saturating_add(work.estimated_chunks);
                                        batch.push(work);
                                    }
                                }
                                _ => {
                                    // Non-transcribe or oversized item at head: stop coalescing.
                                    batch_chunks = max_batch_chunks;
                                    break;
                                }
                            }
                        }
                        if batch_chunks >= max_batch_chunks
                            || preparing_count.load(Ordering::Acquire) == 0
                            || guard.closed
                            || closed.load(Ordering::SeqCst)
                        {
                            break;
                        }
                        let deadline = *coalesce_deadline
                            .get_or_insert_with(|| Instant::now() + MAX_MEL_COALESCE_TIMEOUT);
                        let Some(remaining) = deadline.checked_duration_since(Instant::now())
                        else {
                            break;
                        };
                        if remaining.is_zero() {
                            break;
                        }
                        let (next_guard, _) = cvar
                            .wait_timeout(guard, remaining)
                            .unwrap_or_else(|e| e.into_inner());
                        guard = next_guard;
                    }
                }

                execute_transcribe_batch(&mut executor, batch, closed);
            }
        }
    }
}

fn execute_transcribe_batch<E: AsrExecutor>(
    executor: &mut E,
    batch: Vec<TranscribeWork>,
    closed: &AtomicBool,
) {
    // Partition prepared vs raw-PCM work so mixed batches never pass an empty
    // `w.pcm` buffer from a prepared item into `transcribe_batch`.
    let (prepared_batch, raw_batch): (Vec<TranscribeWork>, Vec<TranscribeWork>) =
        batch.into_iter().partition(|w| w.prepared.is_some());

    if !prepared_batch.is_empty() {
        execute_prepared_group(executor, prepared_batch, closed);
    }
    if !raw_batch.is_empty() {
        execute_raw_group(executor, raw_batch, closed);
    }
}

fn execute_prepared_group<E: AsrExecutor>(
    executor: &mut E,
    mut batch: Vec<TranscribeWork>,
    closed: &AtomicBool,
) {
    if batch.len() == 1 {
        let work = batch.pop().expect("single prepared work item");
        let mut is_cancelled =
            || work.cancel.load(Ordering::SeqCst) || closed.load(Ordering::SeqCst);
        let prepared = work
            .prepared
            .as_deref()
            .expect("prepared_batch items always carry prepared chunks");
        let result = executor
            .transcribe_prepared_single(prepared, &work.options, &mut is_cancelled)
            .map_err(|err| map_model_error_for_caller(err, &work.cancel, closed));
        let _ = work.reply.send(result);
        return;
    }

    // Single-member cancellation in a multi-request batch does not abort healthy
    // sibling requests: GPU execution aborts only once every member cancels or the
    // engine closes; individual cancelled callers still receive `AsrError::Cancelled`.
    let cancels: Vec<Arc<AtomicBool>> = batch.iter().map(|w| Arc::clone(&w.cancel)).collect();
    let mut is_cancelled =
        || closed.load(Ordering::SeqCst) || cancels.iter().all(|c| c.load(Ordering::SeqCst));
    let prep_refs: Vec<(&[PreparedAudioChunk], &TranscribeOptions)> = batch
        .iter()
        .map(|w| {
            (
                w.prepared
                    .as_deref()
                    .expect("prepared_batch items always carry prepared chunks"),
                &w.options,
            )
        })
        .collect();
    let batch_outcome = executor.transcribe_prepared_batch(&prep_refs, &mut is_cancelled);
    deliver_batch_outcome(batch, batch_outcome, closed);
}

fn execute_raw_group<E: AsrExecutor>(
    executor: &mut E,
    mut batch: Vec<TranscribeWork>,
    closed: &AtomicBool,
) {
    if batch.len() == 1 {
        let work = batch.pop().expect("single raw work item");
        let mut is_cancelled =
            || work.cancel.load(Ordering::SeqCst) || closed.load(Ordering::SeqCst);
        let result = executor
            .transcribe_single(&work.pcm, &work.options, &mut is_cancelled)
            .map_err(|err| map_model_error_for_caller(err, &work.cancel, closed));
        let _ = work.reply.send(result);
        return;
    }

    // Single-member cancellation in a multi-request batch does not abort healthy
    // sibling requests: GPU execution aborts only once every member cancels or the
    // engine closes; individual cancelled callers still receive `AsrError::Cancelled`.
    let cancels: Vec<Arc<AtomicBool>> = batch.iter().map(|w| Arc::clone(&w.cancel)).collect();
    let mut is_cancelled =
        || closed.load(Ordering::SeqCst) || cancels.iter().all(|c| c.load(Ordering::SeqCst));
    let batch_refs: Vec<(&[f32], &TranscribeOptions)> = batch
        .iter()
        .map(|w| (w.pcm.as_slice(), &w.options))
        .collect();
    let batch_outcome = executor.transcribe_batch(&batch_refs, &mut is_cancelled);
    deliver_batch_outcome(batch, batch_outcome, closed);
}

fn deliver_batch_outcome(
    batch: Vec<TranscribeWork>,
    batch_outcome: Result<Vec<TranscriptionResult>, CohereModelError>,
    closed: &AtomicBool,
) {
    match batch_outcome {
        Ok(results) => {
            let batch_len = batch.len();
            let result_count = results.len();
            if result_count != batch_len {
                // Reject both under-count and over-count symmetrically so a misaligned
                // executor can neither hang trailing callers nor silently shift outputs
                // across concurrent requests.
                for work in batch {
                    let outcome = if work.cancel.load(Ordering::SeqCst) {
                        Err(AsrError::Cancelled)
                    } else {
                        Err(AsrError::Engine(EngineError::Model(format!(
                            "ASR batch executor returned {result_count} results for {batch_len} requests"
                        ))))
                    };
                    let _ = work.reply.send(outcome);
                }
                return;
            }
            for (work, res) in batch.into_iter().zip(results) {
                if work.cancel.load(Ordering::SeqCst) {
                    let _ = work.reply.send(Err(AsrError::Cancelled));
                } else {
                    let _ = work.reply.send(Ok(res));
                }
            }
        }
        Err(err) => {
            // Batch execution errors (device/OOM/cancel) are all-or-nothing across
            // the group; per-request validation (`dither`, `temperature`, `language`)
            // and audio decoding/Mel extraction are already validated upfront on
            // caller threads prior to batch admission.
            let is_model_cancel = matches!(err, CohereModelError::Cancelled);
            let mapped = map_model_error(err);
            for work in batch {
                let reply_err = if work.cancel.load(Ordering::SeqCst) {
                    AsrError::Cancelled
                } else if is_model_cancel && closed.load(Ordering::SeqCst) {
                    AsrError::Engine(EngineError::WorkerGone)
                } else {
                    clone_batch_error(&mapped)
                };
                let _ = work.reply.send(Err(reply_err));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    /// Build a minimal valid 16 kHz mono 16-bit PCM WAV byte vector with `num_samples`
    /// samples (`>= 320` satisfies `MIN_AUDIO_SAMPLES`).
    fn synthetic_wav(num_samples: usize) -> Vec<u8> {
        let data_bytes = (num_samples * 2) as u32;
        let riff_size = 36u32 + data_bytes;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&16_000u32.to_le_bytes());
        out.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
        out.extend_from_slice(&2u16.to_le_bytes()); // block align
        out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..num_samples {
            let sample = ((i as f32 * 0.05).sin() * 4000.0) as i16;
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    }

    fn sample_transcribe_req() -> AsrTranscribeRequest {
        AsrTranscribeRequest {
            audio: synthetic_wav(1600),
            filename: Some("clip.wav".to_string()),
            language: Some("en".to_string()),
            transcript_mode: TranscriptMode::Verbatim,
            temperature: 0.0,
            seed: 0,
            include_timestamps: false,
            include_segments: false,
            timestamp_resolution: TimestampResolution::Ms10,
            dither: 0.0,
        }
    }

    fn spawn_test_engine<E: AsrExecutor + Send + 'static>(
        executor: E,
        queue_capacity: usize,
        max_batch_chunks: usize,
    ) -> AsrEngine {
        let intake = Arc::new((
            Mutex::new(AsrQueue {
                entries: VecDeque::with_capacity(queue_capacity),
                capacity: queue_capacity,
                closed: false,
            }),
            Condvar::new(),
        ));
        let closed = Arc::new(AtomicBool::new(false));
        let preparing_count = Arc::new(AtomicUsize::new(0));
        let intake_worker = Arc::clone(&intake);
        let preparing_worker = Arc::clone(&preparing_count);
        let closed_worker = Arc::clone(&closed);
        let worker = std::thread::spawn(move || {
            serve_asr_with_executor(
                executor,
                max_batch_chunks,
                intake_worker,
                &preparing_worker,
                &closed_worker,
            );
        });
        AsrEngine {
            inner: Arc::new(AsrEngineInner {
                info: AsrEngineInfo {
                    max_length: 512,
                    max_batch_chunks,
                    max_concurrency: max_batch_chunks,
                    max_chunk_samples: 560_000,
                },
                default_dither: 0.0,
                decode_options: DecodeOptions::default(),
                chunk_config: ChunkConfig::default(),
                extractor: None,
                preparing_count,
                intake,
                worker: Mutex::new(Some(worker)),
                closed,
            }),
        }
    }

    #[test]
    fn compute_max_batch_chunks_scales_from_uma_and_workspace_geometry() {
        let planning = CohereAsrV2PlanningBytes {
            weight_bytes: 1024 * 1024 * 1024,             // 1 GiB
            per_chunk_workspace_bytes: 128 * 1024 * 1024, // 128 MiB / chunk
            per_stream_decoder_bytes: 64 * 1024 * 1024,   // 64 MiB
        };

        // Abundant UMA (48 GiB): capped cleanly by `max_concurrency.max(DEFAULT_MAX_BATCH_CHUNKS)`.
        assert_eq!(
            compute_max_batch_chunks(48 * 1024 * 1024 * 1024, planning, 8),
            8
        );
        assert_eq!(
            compute_max_batch_chunks(48 * 1024 * 1024 * 1024, planning, 1),
            DEFAULT_MAX_BATCH_CHUNKS
        );

        // Tight UMA: fixed = 1088 MiB, usable = 1600 MiB -> available = 512 MiB -> chunk_budget = 256 MiB -> 2 chunks.
        let tight_uma = (1024 + 64 + 512) * 1024 * 1024;
        assert_eq!(compute_max_batch_chunks(tight_uma, planning, 8), 2);

        // Very tight UMA (below fixed bytes): gracefully clamps to 1 chunk.
        assert_eq!(compute_max_batch_chunks(512 * 1024 * 1024, planning, 8), 1);
    }

    #[test]
    fn extension_hint_extracts_clean_extension() {
        assert_eq!(extension_hint_from_filename(Some("clip.wav")), Some("wav"));
        assert_eq!(
            extension_hint_from_filename(Some("/tmp/a.b/speech.m4a")),
            Some("m4a")
        );
        assert_eq!(extension_hint_from_filename(Some("no_ext")), None);
        assert_eq!(extension_hint_from_filename(Some("   ")), None);
        assert_eq!(extension_hint_from_filename(None), None);
    }

    #[test]
    fn validate_language_temperature_and_dither_enforce_contract() {
        assert_eq!(validate_language_opt(None).unwrap(), None);
        assert_eq!(validate_language_opt(Some("")).unwrap(), None);
        assert_eq!(validate_language_opt(Some("AUTO")).unwrap(), None);
        assert_eq!(
            validate_language_opt(Some("EN")).unwrap(),
            Some("en".to_string())
        );
        assert!(matches!(
            validate_language_opt(Some("xx")),
            Err(AsrError::InvalidRequest(_))
        ));

        validate_temperature(0.0).unwrap();
        validate_temperature(0.5).unwrap();
        validate_temperature(1.0).unwrap();
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                validate_temperature(bad),
                Err(AsrError::InvalidRequest(_))
            ));
        }

        validate_dither(0.0).unwrap();
        validate_dither(1e-5).unwrap();
        for bad in [-1e-5_f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                validate_dither(bad),
                Err(AsrError::Audio(AudioError::InvalidConfig { .. }))
            ));
        }
    }

    #[test]
    fn open_rejects_invalid_config_and_non_asr_directory() {
        let dir = std::env::temp_dir().join(format!("genie-asr-open-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let err = AsrEngine::open(
            &dir,
            AsrEngineConfig {
                queue_capacity: 0,
                ..AsrEngineConfig::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, EngineError::InvalidConfig(_)));

        let err = AsrEngine::open(
            &dir,
            AsrEngineConfig {
                max_concurrency: 0,
                ..AsrEngineConfig::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, EngineError::InvalidConfig(_)));

        let err = AsrEngine::open(&dir, AsrEngineConfig::default()).unwrap_err();
        assert!(matches!(err, EngineError::Model(_)));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn map_model_error_preserves_audio_and_cancelled_variants() {
        let too_long = map_model_error(CohereModelError::Audio(AudioError::TooLong {
            max_duration_secs: 7200,
            max_samples: 7200 * 16_000,
            sample_rate_hz: 16_000,
        }));
        assert!(matches!(
            too_long,
            AsrError::Audio(AudioError::TooLong { .. })
        ));

        let unsupported = map_model_error(CohereModelError::Audio(AudioError::UnsupportedFormat {
            reason: "bad codec".to_string(),
        }));
        assert!(matches!(
            unsupported,
            AsrError::Audio(AudioError::UnsupportedFormat { .. })
        ));

        let cancelled = map_model_error(CohereModelError::Cancelled);
        assert!(matches!(cancelled, AsrError::Cancelled));

        // Worker shutdown abort without caller cancel maps to WorkerGone (HTTP 503), not Cancelled.
        let caller_cancel = AtomicBool::new(false);
        let worker_closed = AtomicBool::new(true);
        let shutdown_abort =
            map_model_error_for_caller(CohereModelError::Cancelled, &caller_cancel, &worker_closed);
        assert!(matches!(
            shutdown_abort,
            AsrError::Engine(EngineError::WorkerGone)
        ));
    }

    #[test]
    fn queue_full_pre_decode_cancel_queued_cancel_and_shutdown_worker_gone() {
        struct GatedExecutor {
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
        }
        impl AsrExecutor for GatedExecutor {
            fn transcribe_single(
                &mut self,
                _pcm: &[f32],
                _opts: &TranscribeOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<TranscriptionResult, CohereModelError> {
                self.entered.wait();
                self.release.wait();
                Ok(TranscriptionResult {
                    text: "ok".to_string(),
                    language: Some("en".to_string()),
                    duration_secs: 0.1,
                    words: Vec::new(),
                    segments: Vec::new(),
                    alignment_error: None,
                })
            }
            fn transcribe_batch(
                &mut self,
                batch: &[(&[f32], &TranscribeOptions)],
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<Vec<TranscriptionResult>, CohereModelError> {
                Ok(batch
                    .iter()
                    .map(|_| TranscriptionResult {
                        text: "batch-ok".to_string(),
                        language: Some("en".to_string()),
                        duration_secs: 0.1,
                        words: Vec::new(),
                        segments: Vec::new(),
                        alignment_error: None,
                    })
                    .collect())
            }
            fn align_single(
                &mut self,
                _pcm: &[f32],
                _text: &str,
                _opts: &AlignOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<AlignmentResult, CohereModelError> {
                Ok(AlignmentResult {
                    words: Vec::new(),
                    unaligned_words: Vec::new(),
                    alignment_error: None,
                    duration_secs: 0.1,
                })
            }
        }

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let engine = spawn_test_engine(
            GatedExecutor {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
            },
            1, // queue_capacity = 1
            4,
        );

        // 1. Pre-decode cancellation returns Cancelled without touching the queue.
        let already_cancelled = Arc::new(AtomicBool::new(true));
        let pre_err = engine
            .transcribe(sample_transcribe_req(), already_cancelled)
            .unwrap_err();
        assert!(matches!(pre_err, AsrError::Cancelled));

        // 2. Invalid dither fails upfront before enqueueing.
        let mut bad_dither = sample_transcribe_req();
        bad_dither.dither = -0.1;
        let dither_err = engine
            .transcribe(bad_dither, Arc::new(AtomicBool::new(false)))
            .unwrap_err();
        assert!(matches!(
            dither_err,
            AsrError::Audio(AudioError::InvalidConfig { .. })
        ));

        // 3. Occupy active worker slot.
        let eng_active = engine.clone();
        let active_handle = std::thread::spawn(move || {
            eng_active.transcribe(sample_transcribe_req(), Arc::new(AtomicBool::new(false)))
        });
        entered.wait();

        // 4. Fill the 1-slot queue with a request we will cancel while queued.
        let queued_cancel = Arc::new(AtomicBool::new(false));
        let queued_cancel_worker = Arc::clone(&queued_cancel);
        let eng_queued = engine.clone();
        let queued_handle = std::thread::spawn(move || {
            eng_queued.transcribe(sample_transcribe_req(), queued_cancel_worker)
        });

        // Wait until the queued entry sits inside `intake`.
        loop {
            let len = engine.inner.intake.0.lock().unwrap().entries.len();
            if len == 1 {
                break;
            }
            std::thread::yield_now();
        }

        // 5. Third submission sees `QueueFull { capacity: 1 }`.
        let full_err = engine
            .transcribe(sample_transcribe_req(), Arc::new(AtomicBool::new(false)))
            .unwrap_err();
        assert!(matches!(
            full_err,
            AsrError::Engine(EngineError::QueueFull { capacity: 1 })
        ));

        // 6. Cancel the queued request while it is still waiting, then release the active job.
        queued_cancel.store(true, Ordering::SeqCst);
        release.wait();

        assert_eq!(active_handle.join().unwrap().unwrap().text, "ok");
        let queued_res = queued_handle.join().unwrap();
        assert!(matches!(queued_res, Err(AsrError::Cancelled)));

        // 7. Shutdown refuses subsequent work with WorkerGone.
        engine.shutdown();
        let after_shutdown = engine
            .transcribe(sample_transcribe_req(), Arc::new(AtomicBool::new(false)))
            .unwrap_err();
        assert!(matches!(
            after_shutdown,
            AsrError::Engine(EngineError::WorkerGone)
        ));
    }

    #[test]
    fn close_on_drop_wakes_queued_callers_with_worker_gone_on_worker_panic() {
        struct PanicExecutor {
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
        }
        impl AsrExecutor for PanicExecutor {
            fn transcribe_single(
                &mut self,
                _pcm: &[f32],
                _opts: &TranscribeOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<TranscriptionResult, CohereModelError> {
                self.entered.wait();
                self.release.wait();
                panic!("simulated GPU worker panic");
            }
            fn transcribe_batch(
                &mut self,
                _batch: &[(&[f32], &TranscribeOptions)],
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<Vec<TranscriptionResult>, CohereModelError> {
                panic!("unexpected batch")
            }
            fn align_single(
                &mut self,
                _pcm: &[f32],
                _text: &str,
                _opts: &AlignOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<AlignmentResult, CohereModelError> {
                panic!("unexpected align")
            }
        }

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let engine = spawn_test_engine(
            PanicExecutor {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
            },
            4,
            4,
        );

        let eng_active = engine.clone();
        let active_handle = std::thread::spawn(move || {
            eng_active.transcribe(sample_transcribe_req(), Arc::new(AtomicBool::new(false)))
        });
        entered.wait();

        let eng_queued = engine.clone();
        let queued_handle = std::thread::spawn(move || {
            eng_queued.transcribe(sample_transcribe_req(), Arc::new(AtomicBool::new(false)))
        });
        loop {
            if engine.inner.intake.0.lock().unwrap().entries.len() == 1 {
                break;
            }
            std::thread::yield_now();
        }

        // Release the active request so the worker thread panics while `queued_handle` is waiting.
        release.wait();

        // Both active and queued callers MUST wake with WorkerGone (zero permanent deadlock).
        let active_res = active_handle.join().unwrap();
        let queued_res = queued_handle.join().unwrap();
        assert!(matches!(
            active_res,
            Err(AsrError::Engine(EngineError::WorkerGone))
        ));
        assert!(matches!(
            queued_res,
            Err(AsrError::Engine(EngineError::WorkerGone))
        ));

        // Subsequent submissions also see WorkerGone immediately.
        let post_panic = engine
            .transcribe(sample_transcribe_req(), Arc::new(AtomicBool::new(false)))
            .unwrap_err();
        assert!(matches!(
            post_panic,
            AsrError::Engine(EngineError::WorkerGone)
        ));
    }

    #[test]
    fn batched_errors_preserve_typed_audio_error_without_collapsing_to_device() {
        struct BatchErrorExecutor {
            entered: Arc<Barrier>,
            release: Arc<Barrier>,
        }
        impl AsrExecutor for BatchErrorExecutor {
            fn transcribe_single(
                &mut self,
                _pcm: &[f32],
                _opts: &TranscribeOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<TranscriptionResult, CohereModelError> {
                self.entered.wait();
                self.release.wait();
                Ok(TranscriptionResult {
                    text: "first".to_string(),
                    language: Some("en".to_string()),
                    duration_secs: 0.1,
                    words: Vec::new(),
                    segments: Vec::new(),
                    alignment_error: None,
                })
            }
            fn transcribe_batch(
                &mut self,
                _batch: &[(&[f32], &TranscribeOptions)],
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<Vec<TranscriptionResult>, CohereModelError> {
                Err(CohereModelError::Audio(AudioError::TooLong {
                    max_duration_secs: 7200,
                    max_samples: 7200 * 16_000,
                    sample_rate_hz: 16_000,
                }))
            }
            fn align_single(
                &mut self,
                _pcm: &[f32],
                _text: &str,
                _opts: &AlignOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<AlignmentResult, CohereModelError> {
                unreachable!()
            }
        }

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let engine = spawn_test_engine(
            BatchErrorExecutor {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
            },
            4,
            4,
        );

        let eng_first = engine.clone();
        let first_handle = std::thread::spawn(move || {
            eng_first.transcribe(sample_transcribe_req(), Arc::new(AtomicBool::new(false)))
        });
        entered.wait();

        // Queue two concurrent requests behind the active job so they run as one batch.
        let eng_b1 = engine.clone();
        let b1 = std::thread::spawn(move || {
            eng_b1.transcribe(sample_transcribe_req(), Arc::new(AtomicBool::new(false)))
        });
        let eng_b2 = engine.clone();
        let b2 = std::thread::spawn(move || {
            eng_b2.transcribe(sample_transcribe_req(), Arc::new(AtomicBool::new(false)))
        });
        loop {
            if engine.inner.intake.0.lock().unwrap().entries.len() == 2 {
                break;
            }
            std::thread::yield_now();
        }
        release.wait();

        assert_eq!(first_handle.join().unwrap().unwrap().text, "first");
        assert!(matches!(
            b1.join().unwrap(),
            Err(AsrError::Audio(AudioError::TooLong { .. }))
        ));
        assert!(matches!(
            b2.join().unwrap(),
            Err(AsrError::Audio(AudioError::TooLong { .. }))
        ));

        engine.shutdown();
    }

    #[test]
    fn slow_prep_and_align_do_not_stall_ready_transcribe() {
        struct ImmediateExecutor;
        impl AsrExecutor for ImmediateExecutor {
            fn transcribe_single(
                &mut self,
                _pcm: &[f32],
                _opts: &TranscribeOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<TranscriptionResult, CohereModelError> {
                Ok(TranscriptionResult {
                    text: "ready".to_string(),
                    language: Some("en".to_string()),
                    duration_secs: 0.1,
                    words: Vec::new(),
                    segments: Vec::new(),
                    alignment_error: None,
                })
            }
            fn transcribe_batch(
                &mut self,
                batch: &[(&[f32], &TranscribeOptions)],
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<Vec<TranscriptionResult>, CohereModelError> {
                Ok(batch
                    .iter()
                    .map(|_| TranscriptionResult {
                        text: "batch".to_string(),
                        language: Some("en".to_string()),
                        duration_secs: 0.1,
                        words: Vec::new(),
                        segments: Vec::new(),
                        alignment_error: None,
                    })
                    .collect())
            }
            fn align_single(
                &mut self,
                _pcm: &[f32],
                _text: &str,
                _opts: &AlignOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<AlignmentResult, CohereModelError> {
                Ok(AlignmentResult {
                    words: Vec::new(),
                    unaligned_words: Vec::new(),
                    alignment_error: None,
                    duration_secs: 0.1,
                })
            }
            fn transcribe_prepared_single(
                &mut self,
                _chunks: &[PreparedAudioChunk],
                _opts: &TranscribeOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<TranscriptionResult, CohereModelError> {
                Ok(TranscriptionResult {
                    text: "prepared-ready".to_string(),
                    language: Some("en".to_string()),
                    duration_secs: 0.1,
                    words: Vec::new(),
                    segments: Vec::new(),
                    alignment_error: None,
                })
            }
            fn align_prepared_single(
                &mut self,
                _chunks: &[PreparedAudioChunk],
                _text: &str,
                _opts: &AlignOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<AlignmentResult, CohereModelError> {
                Ok(AlignmentResult {
                    words: Vec::new(),
                    unaligned_words: Vec::new(),
                    alignment_error: None,
                    duration_secs: 0.1,
                })
            }
        }

        let engine = spawn_test_engine(ImmediateExecutor, 4, 4);

        // 1. Even if a sibling holds `preparing_count > 0` indefinitely (e.g. a
        //    stalled CPU thread), `serve_asr_with_executor` MUST bound the wait
        //    by `MAX_MEL_COALESCE_TIMEOUT` and run a ready short transcription.
        engine.inner.preparing_count.store(1, Ordering::Release);
        let start = Instant::now();
        let res = engine
            .transcribe(sample_transcribe_req(), Arc::new(AtomicBool::new(false)))
            .unwrap();
        let elapsed = start.elapsed();
        assert_eq!(res.text, "ready");
        assert!(
            elapsed < Duration::from_millis(250),
            "ready transcribe stalled behind preparing_count for {elapsed:?}"
        );
        engine.inner.preparing_count.store(0, Ordering::Release);

        // 2. Align requests never touch `preparing_count`, and multi-chunk
        //    transcribe requests (`chunks.len() >= max_batch_chunks`) do not
        //    enter `PreparingGuard` either.
        let extractor = Arc::new(
            CohereAsrFeatureExtractor::new(audio::LogMelConfig::default())
                .expect("default log-mel config"),
        );
        let intake = Arc::new((
            Mutex::new(AsrQueue {
                entries: VecDeque::with_capacity(4),
                capacity: 4,
                closed: false,
            }),
            Condvar::new(),
        ));
        let closed = Arc::new(AtomicBool::new(false));
        let preparing_count = Arc::new(AtomicUsize::new(0));
        let intake_worker = Arc::clone(&intake);
        let preparing_worker = Arc::clone(&preparing_count);
        let closed_worker = Arc::clone(&closed);
        let worker = std::thread::spawn(move || {
            serve_asr_with_executor(
                ImmediateExecutor,
                2, // max_batch_chunks = 2
                intake_worker,
                &preparing_worker,
                &closed_worker,
            );
        });
        let ext_engine = AsrEngine {
            inner: Arc::new(AsrEngineInner {
                info: AsrEngineInfo {
                    max_length: 512,
                    max_batch_chunks: 2,
                    max_concurrency: 2,
                    max_chunk_samples: 1_600,
                },
                default_dither: 0.0,
                decode_options: DecodeOptions::default(),
                chunk_config: ChunkConfig {
                    max_audio_clip_secs: 0.1, // 1600 samples per chunk
                    overlap_chunk_secs: 0.02,
                    ..ChunkConfig::default()
                },
                extractor: Some(extractor),
                preparing_count: Arc::clone(&preparing_count),
                intake,
                worker: Mutex::new(Some(worker)),
                closed,
            }),
        };

        // Run align and a 3-chunk transcribe (`3 >= max_batch_chunks = 2`) and
        // verify `preparing_count` remains 0 after both complete cleanly.
        let align_res = ext_engine
            .align(
                AsrAlignRequest {
                    audio: synthetic_wav(4800),
                    filename: Some("clip.wav".to_string()),
                    text: "hello world".to_string(),
                    language: Some("en".to_string()),
                    timestamp_resolution: TimestampResolution::Ms10,
                    dither: 0.0,
                },
                Arc::new(AtomicBool::new(false)),
            )
            .unwrap();
        assert!(align_res.alignment_error.is_none());
        assert_eq!(preparing_count.load(Ordering::Acquire), 0);

        let mut multi_chunk_req = sample_transcribe_req();
        multi_chunk_req.audio = synthetic_wav(4800); // 3 chunks at 0.1s/chunk >= max_batch_chunks(2)
        let multi_res = ext_engine
            .transcribe(multi_chunk_req, Arc::new(AtomicBool::new(false)))
            .unwrap();
        assert_eq!(multi_res.text, "prepared-ready");
        assert_eq!(preparing_count.load(Ordering::Acquire), 0);

        ext_engine.shutdown();
        engine.shutdown();
    }

    #[test]
    fn mixed_prepared_and_raw_batch_dispatches_each_item_safely() {
        struct StrictMixedExecutor;
        impl AsrExecutor for StrictMixedExecutor {
            fn transcribe_single(
                &mut self,
                pcm: &[f32],
                _options: &TranscribeOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<TranscriptionResult, CohereModelError> {
                assert!(
                    !pcm.is_empty(),
                    "raw transcribe_single must never receive empty PCM from a prepared item"
                );
                Ok(TranscriptionResult {
                    text: format!("raw:{}", pcm.len()),
                    language: Some("en".to_string()),
                    duration_secs: 0.1,
                    words: Vec::new(),
                    segments: Vec::new(),
                    alignment_error: None,
                })
            }

            fn transcribe_prepared_single(
                &mut self,
                chunks: &[PreparedAudioChunk],
                _options: &TranscribeOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<TranscriptionResult, CohereModelError> {
                Ok(TranscriptionResult {
                    text: format!("prepared:{}", chunks.len()),
                    language: Some("en".to_string()),
                    duration_secs: 0.1,
                    words: Vec::new(),
                    segments: Vec::new(),
                    alignment_error: None,
                })
            }

            fn transcribe_batch(
                &mut self,
                items: &[(&[f32], &TranscribeOptions)],
                is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<Vec<TranscriptionResult>, CohereModelError> {
                items
                    .iter()
                    .map(|(pcm, opts)| self.transcribe_single(pcm, opts, is_cancelled))
                    .collect()
            }

            fn align_single(
                &mut self,
                _pcm: &[f32],
                _text: &str,
                _options: &AlignOptions,
                _is_cancelled: &mut dyn FnMut() -> bool,
            ) -> Result<AlignmentResult, CohereModelError> {
                unreachable!()
            }
        }

        let extractor =
            CohereAsrFeatureExtractor::new(audio::LogMelConfig::deterministic()).unwrap();
        let pcm_samples = vec![0.1_f32; 1_600];
        let feats = extractor.extract_log_mel(&pcm_samples).unwrap();

        let (tx_prep, rx_prep) = sync_channel(1);
        let (tx_raw, rx_raw) = sync_channel(1);
        let batch = vec![
            TranscribeWork {
                pcm: Vec::new(), // Empty PCM, as produced by prepared path
                prepared: Some(vec![PreparedAudioChunk {
                    features: feats,
                    sample_count: pcm_samples.len(),
                    timestamp_offset_secs: 0.0,
                }]),
                estimated_chunks: 1,
                options: TranscribeOptions::default(),
                cancel: Arc::new(AtomicBool::new(false)),
                reply: tx_prep,
            },
            TranscribeWork {
                pcm: pcm_samples,
                prepared: None,
                estimated_chunks: 1,
                options: TranscribeOptions::default(),
                cancel: Arc::new(AtomicBool::new(false)),
                reply: tx_raw,
            },
        ];

        let closed = AtomicBool::new(false);
        let mut executor = StrictMixedExecutor;
        execute_transcribe_batch(&mut executor, batch, &closed);

        assert_eq!(rx_prep.recv().unwrap().unwrap().text, "prepared:1");
        assert_eq!(rx_raw.recv().unwrap().unwrap().text, "raw:1600");
    }

    #[test]
    fn deliver_batch_outcome_rejects_mismatched_result_counts() {
        let make_result = |text: &str| TranscriptionResult {
            text: text.to_string(),
            language: Some("en".to_string()),
            duration_secs: 0.02,
            words: Vec::new(),
            segments: Vec::new(),
            alignment_error: None,
        };
        let make_work = || {
            let (tx, rx) = sync_channel(1);
            let work = TranscribeWork {
                pcm: vec![0.0_f32; 320],
                prepared: None,
                estimated_chunks: 1,
                options: TranscribeOptions::default(),
                cancel: Arc::new(AtomicBool::new(false)),
                reply: tx,
            };
            (work, rx)
        };

        let closed = AtomicBool::new(false);

        // Under-count: 1 result for 2 requests -> both callers get typed EngineError::Model.
        let (w1, rx1) = make_work();
        let (w2, rx2) = make_work();
        deliver_batch_outcome(vec![w1, w2], Ok(vec![make_result("only-one")]), &closed);
        for rx in [rx1, rx2] {
            let err = rx
                .recv()
                .expect("caller must receive a reply instead of hanging")
                .expect_err("under-count must map to an engine error");
            assert!(
                matches!(err, AsrError::Engine(EngineError::Model(_))),
                "expected EngineError::Model, got {err:?}"
            );
        }

        // Over-count: 3 results for 2 requests -> both callers get typed EngineError::Model.
        let (w3, rx3) = make_work();
        let (w4, rx4) = make_work();
        deliver_batch_outcome(
            vec![w3, w4],
            Ok(vec![
                make_result("one"),
                make_result("two"),
                make_result("extra"),
            ]),
            &closed,
        );
        for rx in [rx3, rx4] {
            let err = rx
                .recv()
                .expect("caller must receive a reply")
                .expect_err("over-count must map to an engine error");
            assert!(
                matches!(err, AsrError::Engine(EngineError::Model(_))),
                "expected EngineError::Model, got {err:?}"
            );
        }
    }
}
