//! The thin adapter from the real engine to the server's engine seam.
//!
//! The server codes against [`server::engine::Engine`]; this module maps it
//! onto the real `engine::Engine` and nothing else. The server never sees an
//! engine type, the adapter never renders or parses: prompt rendering and
//! the native tool-call markup stay with the engine and the server's
//! parsers, respectively.
//!
//! Cancellation crosses the boundary through a small bridge thread: the
//! server holds an `Arc<AtomicBool>` and the engine holds its own `Cancel`,
//! so the bridge mirrors either side into the other and exits as soon as
//! the request ends. The engine checks the flag at every token boundary.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use server::engine::{
    AudioAlignmentRequest, AudioAlignmentResponse, AudioEngine, AudioSegment,
    AudioTranscriptionRequest, AudioTranscriptionResponse, AudioWord, CancelToken, DecisionEngine,
    Engine, EngineError, EngineErrorKind, FinishReason, GenerateParams, Job, Overloaded,
    Role as ServerRole, SamplingDefaults, StreamEvent, SystemOneAnswer, SystemOneImageInput,
    SystemOneQuestion, SystemOneRequest, SystemOneResponse, SystemOneUsage, TimestampGranularity,
    TimestampResolution as ServerTimestampResolution, ToolChoiceDirective,
    TranscriptMode as ServerTranscriptMode, Usage,
};

/// Detect the structured output parser format for a local model directory or GGUF shard.
pub fn detect_output_format(path: &std::path::Path) -> server::parsers::OutputFormat {
    if mistral_large5::is_mistral_large5_gguf_path(path) {
        return server::parsers::OutputFormat::MistralLarge5;
    }
    if muse_glimmer::is_muse_glimmer_gguf_path(path) {
        return server::parsers::OutputFormat::MuseGlimmer;
    }
    if crate::is_hy4_flash_gguf_model(path) {
        return server::parsers::OutputFormat::Hy4Opensource;
    }
    match engine::detect_model_family(path) {
        engine::ModelFamily::DeepSeekV4Flash => server::parsers::OutputFormat::DeepSeekV4,
        engine::ModelFamily::Hy4Flash => server::parsers::OutputFormat::Hy4Opensource,
        engine::ModelFamily::MiniCpm5 => server::parsers::OutputFormat::MiniCpm5Xml,
        engine::ModelFamily::Qwen4 => server::parsers::OutputFormat::Qwen4,
        engine::ModelFamily::MuseGlimmer => server::parsers::OutputFormat::MuseGlimmer,
        engine::ModelFamily::MistralLarge5 => server::parsers::OutputFormat::MistralLarge5,
        engine::ModelFamily::Clover | engine::ModelFamily::Qwen3_5 => {
            server::parsers::OutputFormat::QwenXml
        }
    }
}

/// A resident engine handle behind the server seam.
#[derive(Debug, Clone)]
pub struct ResidentEngine {
    inner: engine::Engine,
    output_format: server::parsers::OutputFormat,
}

impl ResidentEngine {
    /// Open the model directory with the resolved startup configuration.
    ///
    /// `Engine::open` loads the resident weights on its own execution
    /// thread. An unusable directory comes back as the engine's own error,
    /// so the failure names the file that was missing.
    #[allow(dead_code)]
    pub fn open(
        directory: &std::path::Path,
        config: engine::EngineConfig,
        mlp: engine::DecodeMlp,
    ) -> Result<Self, String> {
        Self::open_with_options(directory, config, mlp, engine::EngineOpenOptions::default())
    }

    /// Open the model directory with explicit [`engine::EngineOpenOptions`].
    pub fn open_with_options(
        directory: &std::path::Path,
        config: engine::EngineConfig,
        mlp: engine::DecodeMlp,
        options: engine::EngineOpenOptions,
    ) -> Result<Self, String> {
        let output_format = detect_output_format(directory);
        let inner = engine::Engine::open_with_options(directory, config, mlp, options)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            inner,
            output_format,
        })
    }

    /// Actual post-open planned GPU UMA footprint in bytes, when reported by the resident engine.
    pub fn planned_uma_bytes(&self) -> Option<u64> {
        self.inner.planned_uma_bytes()
    }

    /// Shut down the underlying [`engine::Engine`] and join its execution thread.
    pub fn shutdown(&self) {
        self.inner.shutdown();
    }
}

/// A resident speech-to-text and forced-alignment ASR engine behind the server seam.
#[derive(Debug, Clone)]
pub struct ResidentAsrEngine {
    inner: engine::AsrEngine,
}

impl ResidentAsrEngine {
    /// Open a `cohere_asr_v2` ASR checkpoint directory with the given [`engine::AsrEngineConfig`].
    pub fn open(
        directory: &std::path::Path,
        config: engine::AsrEngineConfig,
    ) -> Result<Self, String> {
        let inner =
            engine::AsrEngine::open(directory, config).map_err(|error| error.to_string())?;
        Ok(Self { inner })
    }

    /// Shut down the underlying [`engine::AsrEngine`] and join its execution thread.
    pub fn shutdown(&self) {
        self.inner.shutdown();
    }
}

impl AudioEngine for ResidentAsrEngine {
    fn transcribe(
        &self,
        request: AudioTranscriptionRequest,
        cancel: CancelToken,
    ) -> Result<AudioTranscriptionResponse, EngineError> {
        let include_timestamps = request
            .timestamp_granularities
            .contains(&TimestampGranularity::Word);
        let include_segments = request
            .timestamp_granularities
            .contains(&TimestampGranularity::Segment);
        let asr_request = engine::AsrTranscribeRequest {
            audio: request.audio,
            filename: request.filename,
            language: request.language,
            transcript_mode: map_transcript_mode(request.transcript_mode),
            temperature: request.temperature,
            seed: 0,
            include_timestamps,
            include_segments,
            timestamp_resolution: map_timestamp_resolution(request.timestamp_resolution),
            dither: self.inner.default_dither(),
        };
        let result = self
            .inner
            .transcribe(asr_request, cancel)
            .map_err(asr_error_to_engine_error)?;
        Ok(map_transcription_result(result))
    }

    fn align(
        &self,
        request: AudioAlignmentRequest,
        cancel: CancelToken,
    ) -> Result<AudioAlignmentResponse, EngineError> {
        let asr_request = engine::AsrAlignRequest {
            audio: request.audio,
            filename: request.filename,
            text: request.text,
            language: request.language,
            timestamp_resolution: map_timestamp_resolution(request.timestamp_resolution),
            dither: self.inner.default_dither(),
        };
        let result = self
            .inner
            .align(asr_request, cancel)
            .map_err(asr_error_to_engine_error)?;
        Ok(map_alignment_result(result))
    }
}

#[derive(Debug)]
pub struct ResidentTinyAsrEngine {
    config: tinyasr::TinyAsrConfig,
    tokenizer: tinyasr::TinyAsrTokenizer,
    weights: tinyasr::TinyAsrWeights,
    extractor: tinyasr::TinyAsrFeatureExtractor,
}

impl ResidentTinyAsrEngine {
    pub fn open(directory: &std::path::Path) -> Result<Self, String> {
        let config = tinyasr::TinyAsrConfig::from_dir(directory).map_err(|err| err.to_string())?;
        let tokenizer = tinyasr::TinyAsrTokenizer::from_dir(directory, &config)
            .map_err(|err| err.to_string())?;
        let weights = tinyasr::TinyAsrWeights::open(directory).map_err(|err| err.to_string())?;
        Ok(Self {
            config,
            tokenizer,
            weights,
            extractor: tinyasr::TinyAsrFeatureExtractor::new(),
        })
    }

    pub fn shutdown(&self) {}

    fn transcribe_request(
        &self,
        request: AudioTranscriptionRequest,
        cancel: CancelToken,
    ) -> Result<AudioTranscriptionResponse, EngineError> {
        if cancel.load(Ordering::SeqCst) {
            return Err(EngineError::cancelled());
        }
        if !request.timestamp_granularities.is_empty()
            || request.transcript_mode != ServerTranscriptMode::Verbatim
        {
            return Err(EngineError {
                kind: EngineErrorKind::Unsupported,
                message:
                    "TinyASR currently supports only verbatim transcription without timestamps"
                        .to_owned(),
            });
        }
        let language = tiny_asr_language(&self.config, request.language.as_deref())?;
        let decoded = audio::decode_audio_owned_with_hint(
            request.audio,
            request.filename.as_deref(),
            &audio::DecodeOptions::default(),
        )
        .map_err(|err| EngineError {
            kind: EngineErrorKind::InvalidRequest,
            message: err.to_string(),
        })?;
        let features = self
            .extractor
            .extract(&decoded.samples)
            .map_err(|err| EngineError {
                kind: EngineErrorKind::InvalidRequest,
                message: err.to_string(),
            })?;
        let text = tinyasr::transcribe_pcm(
            &decoded.samples,
            &features,
            &self.extractor,
            &self.weights,
            &self.config,
            language,
            self.tokenizer.pieces(),
        )
        .map_err(|err| EngineError {
            kind: EngineErrorKind::Device,
            message: err.to_string(),
        })?;
        if cancel.load(Ordering::SeqCst) {
            return Err(EngineError::cancelled());
        }
        let language = self
            .config
            .text_config
            .get(&format!("lang.{language}"))
            .cloned();
        Ok(AudioTranscriptionResponse {
            text,
            language,
            duration: decoded.duration_secs,
            words: Vec::new(),
            segments: Vec::new(),
        })
    }
}

fn tiny_asr_language(
    config: &tinyasr::TinyAsrConfig,
    requested: Option<&str>,
) -> Result<usize, EngineError> {
    let count = config.language_count().map_err(|err| EngineError {
        kind: EngineErrorKind::InvalidRequest,
        message: err.to_string(),
    })?;
    if let Some(requested) = requested {
        for index in 0..count {
            if config
                .text_config
                .get(&format!("lang.{index}"))
                .map(String::as_str)
                == Some(requested)
            {
                return Ok(index);
            }
        }
        return Err(EngineError {
            kind: EngineErrorKind::InvalidRequest,
            message: format!("language '{requested}' is not available in this TinyASR pack"),
        });
    }
    for index in 0..count {
        if config
            .text_config
            .get(&format!("lang.{index}"))
            .map(String::as_str)
            == Some("en")
        {
            return Ok(index);
        }
    }
    Ok(0)
}

pub enum ResidentAudioEngine {
    Cohere(ResidentAsrEngine),
    Tiny(ResidentTinyAsrEngine),
}

impl ResidentAudioEngine {
    pub fn open(
        directory: &std::path::Path,
        config: engine::AsrEngineConfig,
    ) -> Result<Self, String> {
        if tinyasr::is_tinyasr_directory(directory) {
            Ok(Self::Tiny(ResidentTinyAsrEngine::open(directory)?))
        } else {
            Ok(Self::Cohere(ResidentAsrEngine::open(directory, config)?))
        }
    }

    pub fn shutdown(&self) {
        match self {
            Self::Cohere(engine) => engine.shutdown(),
            Self::Tiny(engine) => engine.shutdown(),
        }
    }
}

impl AudioEngine for ResidentAudioEngine {
    fn transcribe(
        &self,
        request: AudioTranscriptionRequest,
        cancel: CancelToken,
    ) -> Result<AudioTranscriptionResponse, EngineError> {
        match self {
            Self::Cohere(engine) => engine.transcribe(request, cancel),
            Self::Tiny(engine) => engine.transcribe_request(request, cancel),
        }
    }

    fn align(
        &self,
        request: AudioAlignmentRequest,
        cancel: CancelToken,
    ) -> Result<AudioAlignmentResponse, EngineError> {
        match self {
            Self::Cohere(engine) => engine.align(request, cancel),
            Self::Tiny(_) => Err(EngineError {
                kind: EngineErrorKind::Unsupported,
                message: "TinyASR does not support forced alignment".to_owned(),
            }),
        }
    }
}

pub(crate) fn map_transcript_mode(mode: ServerTranscriptMode) -> engine::TranscriptMode {
    match mode {
        ServerTranscriptMode::Verbatim => engine::TranscriptMode::Verbatim,
        ServerTranscriptMode::Clean => engine::TranscriptMode::Clean,
    }
}

pub(crate) fn map_timestamp_resolution(
    res: ServerTimestampResolution,
) -> engine::TimestampResolution {
    match res {
        ServerTimestampResolution::Ms10 => engine::TimestampResolution::Ms10,
        ServerTimestampResolution::Ms80 => engine::TimestampResolution::Ms80,
    }
}

pub(crate) fn map_transcription_result(
    result: engine::TranscriptionResult,
) -> AudioTranscriptionResponse {
    AudioTranscriptionResponse {
        text: result.text,
        language: result.language,
        duration: result.duration_secs,
        words: result
            .words
            .into_iter()
            .map(|w| AudioWord {
                word: w.word,
                start: w.start,
                end: w.end,
            })
            .collect(),
        segments: result
            .segments
            .into_iter()
            .map(|s| AudioSegment {
                id: s.id,
                start: s.start,
                end: s.end,
                text: s.text,
            })
            .collect(),
    }
}

pub(crate) fn map_alignment_result(result: engine::AlignmentResult) -> AudioAlignmentResponse {
    AudioAlignmentResponse {
        words: result
            .words
            .into_iter()
            .map(|w| AudioWord {
                word: w.word,
                start: w.start,
                end: w.end,
            })
            .collect(),
        unaligned_words: result.unaligned_words,
        alignment_error: result.alignment_error,
        duration: result.duration_secs,
    }
}

fn asr_error_to_engine_error(error: engine::AsrError) -> EngineError {
    match error {
        engine::AsrError::Engine(engine::EngineError::QueueFull { capacity }) => {
            EngineError::overloaded(format!(
                "the audio engine queue holds {capacity} waiting requests and is full"
            ))
        }
        engine::AsrError::Engine(engine::EngineError::Overloaded(reason)) => {
            EngineError::overloaded(reason)
        }
        engine::AsrError::Engine(engine::EngineError::WorkerGone) => {
            EngineError::overloaded("the audio engine execution thread has stopped")
        }
        engine::AsrError::Engine(other) => EngineError {
            kind: EngineErrorKind::Device,
            message: other.to_string(),
        },
        engine::AsrError::Audio(err) => match err {
            engine::AudioError::TooLong { .. } => EngineError {
                kind: EngineErrorKind::PayloadTooLarge,
                message: err.to_string(),
            },
            engine::AudioError::UnsupportedFormat { .. } => EngineError {
                kind: EngineErrorKind::UnsupportedMediaType,
                message: err.to_string(),
            },
            engine::AudioError::EmptyInput
            | engine::AudioError::CorruptStream { .. }
            | engine::AudioError::TooShort { .. }
            | engine::AudioError::InvalidConfig { .. } => EngineError {
                kind: EngineErrorKind::InvalidRequest,
                message: err.to_string(),
            },
        },
        engine::AsrError::InvalidRequest(message) => EngineError {
            kind: EngineErrorKind::InvalidRequest,
            message,
        },
        engine::AsrError::Tokenizer(message) => EngineError {
            kind: EngineErrorKind::Tokenizer,
            message,
        },
        engine::AsrError::Device(message) => EngineError {
            kind: EngineErrorKind::Device,
            message,
        },
        engine::AsrError::Cancelled => EngineError::cancelled(),
    }
}

/// A resident non-autoregressive Clef decision engine behind the server seam.
#[derive(Debug, Clone)]
pub struct ResidentDecisionEngine {
    inner: engine::ClefEngine,
}

impl ResidentDecisionEngine {
    /// Open a Clef decision checkpoint directory with explicit [`engine::EngineOpenOptions`].
    pub fn open_with_options(
        directory: &std::path::Path,
        config: engine::EngineConfig,
        options: engine::EngineOpenOptions,
    ) -> Result<Self, String> {
        let inner = engine::ClefEngine::open_with_options(directory, config, options)
            .map_err(|error| error.to_string())?;
        Ok(Self { inner })
    }

    /// Actual post-open planned GPU UMA footprint in bytes, when reported by the resident engine.
    pub fn planned_uma_bytes(&self) -> Option<u64> {
        self.inner.planned_uma_bytes()
    }

    /// Shut down the underlying [`engine::ClefEngine`] and join its execution thread.
    pub fn shutdown(&self) {
        self.inner.shutdown();
    }
}

impl DecisionEngine for ResidentDecisionEngine {
    fn decide(
        &self,
        request: SystemOneRequest,
        cancel: CancelToken,
    ) -> Result<SystemOneResponse, EngineError> {
        let decision_request = build_decision_request(request)?;
        let response =
            self.inner
                .decide(decision_request, cancel)
                .map_err(|failure| match failure {
                    engine::DecisionFailure::Engine(engine::EngineError::QueueFull {
                        capacity,
                    }) => EngineError::overloaded(format!(
                        "the decision engine queue holds {capacity} waiting requests and is full"
                    )),
                    engine::DecisionFailure::Engine(engine::EngineError::Overloaded(reason)) => {
                        EngineError::overloaded(reason)
                    }
                    engine::DecisionFailure::Engine(engine::EngineError::WorkerGone) => {
                        EngineError::overloaded("the decision engine execution thread has stopped")
                    }
                    engine::DecisionFailure::Engine(other) => EngineError {
                        kind: EngineErrorKind::Device,
                        message: other.to_string(),
                    },
                    engine::DecisionFailure::Request(err) => engine_failure(err),
                })?;
        Ok(map_decision_response(response))
    }

    fn context_size(&self) -> usize {
        self.inner.info().context
    }
}

fn extract_inline_image_bytes(
    input: SystemOneImageInput,
    context: &str,
) -> Result<Vec<u8>, EngineError> {
    match input {
        SystemOneImageInput::Inline { data, .. } => Ok(data),
        SystemOneImageInput::Url(url) => Err(EngineError {
            kind: EngineErrorKind::InvalidRequest,
            message: format!("unresolved remote image URL '{url}' in {context}"),
        }),
    }
}

fn build_decision_request(
    request: SystemOneRequest,
) -> Result<engine::DecisionRequest, EngineError> {
    let questions = request
        .questions
        .into_iter()
        .map(|(id, q)| {
            let mapped = match q {
                SystemOneQuestion::Noul {
                    instructions,
                    criteria,
                } => engine::QuestionSpec::Noul {
                    instructions,
                    criteria: criteria.map(|c| engine::NoulCriteria {
                        when_true: c.when_true,
                        when_false: c.when_false,
                    }),
                },
                SystemOneQuestion::Choice {
                    instructions,
                    criteria,
                } => engine::QuestionSpec::Choice {
                    instructions,
                    criteria,
                },
                SystemOneQuestion::Score {
                    instructions,
                    criteria,
                } => engine::QuestionSpec::Score {
                    instructions,
                    criteria,
                },
            };
            (id, mapped)
        })
        .collect();

    let mut assets = Vec::with_capacity(request.assets.len());
    for asset in request.assets {
        let image_bytes =
            extract_inline_image_bytes(asset.image, &format!("asset '{}'", asset.key))?;
        assets.push(engine::DecisionAsset {
            key: asset.key,
            image_bytes,
        });
    }

    let mut images = Vec::with_capacity(request.images.len());
    for (idx, image) in request.images.into_iter().enumerate() {
        images.push(extract_inline_image_bytes(
            image,
            &format!("images[{idx}]"),
        )?);
    }

    Ok(engine::DecisionRequest {
        model: request.model,
        state: request.state,
        questions,
        assets,
        images,
        max_length: request.max_length,
        max_state_tokens: request.max_state_tokens,
    })
}

fn map_decision_response(response: engine::DecisionResponse) -> SystemOneResponse {
    let answers = response
        .answers
        .into_iter()
        .map(|(id, answer)| {
            let mapped = match answer {
                engine::DecisionAnswer::Noul { noul } => SystemOneAnswer::Noul { noul },
                engine::DecisionAnswer::Choice {
                    choice,
                    confidence,
                    probabilities,
                } => SystemOneAnswer::Choice {
                    choice,
                    confidence,
                    probabilities,
                },
                engine::DecisionAnswer::Score {
                    score,
                    confidence,
                    legend,
                    probabilities,
                } => SystemOneAnswer::Score {
                    score,
                    confidence,
                    legend,
                    probabilities,
                },
            };
            (id, mapped)
        })
        .collect();
    SystemOneResponse {
        model: response.model,
        answers,
        usage: SystemOneUsage::new(response.input_tokens),
    }
}

impl Engine for ResidentEngine {
    fn submit(
        &self,
        params: GenerateParams,
        cancel: CancelToken,
    ) -> Result<Box<dyn Job + Send>, Overloaded> {
        let request = build_request(params);
        let stream = match self.inner.submit(request) {
            Ok(stream) => stream,
            // QueueFull and Overloaded are overload refusals. WorkerGone means shutdown
            // has started; the server reports that as not-ready too.
            Err(engine::EngineError::QueueFull { .. })
            | Err(engine::EngineError::Overloaded(_))
            | Err(engine::EngineError::WorkerGone) => return Err(Overloaded),
            Err(other) => {
                metal::log_error!(
                    metal::log::LogDomain::Engine,
                    "unexpected engine submission error: {other}"
                );
                return Err(Overloaded);
            }
        };
        let done = Arc::new(AtomicBool::new(false));
        spawn_cancel_bridge(stream.cancel_handle(), cancel, Arc::clone(&done));
        Ok(Box::new(ResidentJob {
            stream,
            admitted_emitted: false,
            done,
        }))
    }

    fn sampling_defaults(&self) -> SamplingDefaults {
        let sampling = self.inner.info().sampling;
        SamplingDefaults {
            temperature: f64::from(sampling.temperature),
            // The engine stores top_k as i32 and uses zero for disabled; a
            // negative value means the same thing, so clamp before the widening.
            top_k: u32::try_from(sampling.top_k.max(0)).unwrap_or(0),
            top_p: f64::from(sampling.top_p),
            min_p: f64::from(sampling.min_p),
            repetition_penalty: f64::from(sampling.repetition_penalty),
            presence_penalty: f64::from(sampling.presence_penalty),
            frequency_penalty: f64::from(sampling.frequency_penalty),
            suffix_repetition_length: sampling.suffix_repetition_length,
        }
    }

    fn context_size(&self) -> usize {
        self.inner.info().context
    }

    fn output_format(&self) -> server::parsers::OutputFormat {
        self.output_format
    }
}

/// One running generation over the engine's stream.
struct ResidentJob {
    stream: engine::Stream,
    admitted_emitted: bool,
    /// Set on drop so the cancel bridge stops polling.
    done: Arc<AtomicBool>,
}

impl Drop for ResidentJob {
    fn drop(&mut self) {
        self.done.store(true, Ordering::SeqCst);
    }
}

impl Job for ResidentJob {
    fn next_event(&mut self) -> Result<Option<StreamEvent>, EngineError> {
        if !self.admitted_emitted {
            self.admitted_emitted = true;
            return match self.stream.wait_admitted() {
                Ok(()) => Ok(Some(StreamEvent::Admitted)),
                Err(error) => Err(engine_failure(error)),
            };
        }
        match self.stream.next_event() {
            Some(engine::StreamEvent::Chunk { text }) => Ok(Some(StreamEvent::Delta(text))),
            Some(engine::StreamEvent::Done(outcome)) => match outcome.finish_reason {
                // A cancelled request surfaces as shutdown here, which the
                // server distinguishes from a real failure through the cancel
                // token the bridge keeps in sync.
                engine::FinishReason::Cancelled => {
                    Err(engine_failure(engine::GenerationError::Cancelled))
                }
                reason => Ok(Some(StreamEvent::Finished {
                    reason: map_reason(reason),
                    usage: Usage {
                        prompt_tokens: outcome.prompt_tokens,
                        completion_tokens: outcome.generated_tokens,
                        cached_tokens: outcome.cached_tokens,
                        cache_creation_tokens: outcome.cache_creation_tokens,
                    },
                })),
            },
            Some(engine::StreamEvent::Failed(error)) => Err(engine_failure(error)),
            None => Ok(None),
        }
    }
}

/// The mechanical reason, as the server's seam reports it.
///
/// `ToolCalls` stays mechanical on purpose: the server's own parser decides
/// whether a finished stream actually produced tool calls. `Cancelled`
/// cannot reach here; the caller maps it to a failure first.
fn map_reason(reason: engine::FinishReason) -> FinishReason {
    match reason {
        engine::FinishReason::Eos
        | engine::FinishReason::StopString
        | engine::FinishReason::ToolCalls => FinishReason::Stop,
        engine::FinishReason::MaxTokens | engine::FinishReason::ContextFull => FinishReason::Length,
        engine::FinishReason::Cancelled => FinishReason::Stop,
    }
}

/// Convert an `engine::GenerationError` into the server's
/// `EngineError`, preserving the variant.
///
/// A local function rather than `From` keeps the policy of which fields
/// cross the seam visible here. The seven variants mirror one-to-one; a
/// future addition to `GenerationError` must be reflected here.
fn engine_failure(error: engine::GenerationError) -> EngineError {
    use server::engine::EngineErrorKind;
    let (kind, message) = match error {
        engine::GenerationError::InvalidRequest(message) => {
            (EngineErrorKind::InvalidRequest, message)
        }
        engine::GenerationError::Unsupported(message) => (
            EngineErrorKind::Unsupported,
            format!("unsupported: {message}"),
        ),
        engine::GenerationError::PromptTooLong {
            prompt_tokens,
            context,
        } => (
            EngineErrorKind::PromptTooLong,
            format!("the prompt needs {prompt_tokens} tokens but the context admits {context}"),
        ),
        engine::GenerationError::NoCandidates => (
            EngineErrorKind::NoCandidates,
            "every candidate token was masked out by bans and filters".to_string(),
        ),
        engine::GenerationError::Device(message) => {
            (EngineErrorKind::Device, format!("device: {message}"))
        }
        engine::GenerationError::Tokenizer(message) => {
            (EngineErrorKind::Tokenizer, format!("tokenizer: {message}"))
        }
        engine::GenerationError::Cancelled => (EngineErrorKind::Cancelled, String::new()),
    };
    EngineError { kind, message }
}

/// Mirror the server's cancel token into the engine's flag, and back.
///
/// Exits within one poll of the request ending, so no thread outlives its
/// request by more than the poll interval.
fn spawn_cancel_bridge(
    engine_cancel: engine::Cancel,
    cancel: CancelToken,
    bridge_done: Arc<AtomicBool>,
) {
    let bridge = {
        let engine_cancel = engine_cancel.clone();
        std::thread::Builder::new()
            .name("genie-cancel-bridge".to_string())
            .spawn(move || loop {
                if cancel.load(Ordering::SeqCst) {
                    engine_cancel.cancel();
                    return;
                }
                if bridge_done.load(Ordering::SeqCst) {
                    return;
                }
                if engine_cancel.is_cancelled() {
                    cancel.store(true, Ordering::SeqCst);
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            })
    };
    if bridge.is_err() {
        // Without the bridge a server-side cancel cannot reach the engine,
        // so the request must not keep running.
        metal::log_error!(
            metal::log::LogDomain::Engine,
            "cannot start cancel bridge; cancelling request"
        );
        engine_cancel.cancel();
    }
}

/// Carry the server's ordered content across to the engine's.
///
/// Every part crosses whole and in order: text stays text, and a visual keeps
/// its kind, its frames, each frame's own source and each frame's own real
/// timestamp. This is an explicit field-for-field mapping rather than a
/// conversion into a string, because a string would drop every visual part and
/// leave a request that carried an image looking like a text-only one.
///
/// The two seams hold separate neutral types on purpose: the server must not
/// name an engine or a model type, so the mapping happens here.
fn map_content(content: &server::engine::Content) -> engine::Content {
    engine::Content::from_parts(
        content
            .parts()
            .iter()
            .map(|part| match part {
                server::engine::ContentPart::Text(text) => {
                    engine::ContentPart::Text(engine::TextPart::from(text.as_str().to_string()))
                }
                server::engine::ContentPart::Visual(visual) => {
                    engine::ContentPart::Visual(engine::VisualPart {
                        kind: match visual.kind {
                            server::engine::VisualKind::Image => engine::VisualKind::Image,
                            server::engine::VisualKind::FrameSequence => {
                                engine::VisualKind::FrameSequence
                            }
                        },
                        frames: visual
                            .frames
                            .iter()
                            .map(|frame| engine::RawFrame {
                                seconds: frame.seconds,
                                source: match &frame.source {
                                    server::engine::VisualSource::Inline(bytes) => {
                                        engine::VisualSource::Inline(bytes.clone())
                                    }
                                    server::engine::VisualSource::Reference(name) => {
                                        engine::VisualSource::Reference(name.clone())
                                    }
                                },
                            })
                            .collect(),
                    })
                }
            })
            .collect(),
    )
}

/// Translate a validated request into an engine order.
fn build_request(params: GenerateParams) -> engine::GenerationRequest {
    let mut request = engine::GenerationRequest {
        messages: Vec::with_capacity(params.messages.len()),
        prompt: None,
        max_tokens: Some(u32::try_from(params.max_tokens).unwrap_or(u32::MAX)),
        stop: (!params.stop.is_empty()).then_some(params.stop.clone()),
        seed: params.seed,
        sampling: engine::SamplingOverrides {
            temperature: params.sampling.temperature.map(|value| value as f32),
            top_k: params
                .sampling
                .top_k
                .map(|value| i32::try_from(value).unwrap_or(i32::MAX)),
            top_p: params.sampling.top_p.map(|value| value as f32),
            min_p: params.sampling.min_p.map(|value| value as f32),
            repetition_penalty: params.sampling.repetition_penalty.map(|value| value as f32),
            presence_penalty: params.sampling.presence_penalty.map(|value| value as f32),
            frequency_penalty: params.sampling.frequency_penalty.map(|value| value as f32),
            banned_tokens: params.sampling.banned_tokens.clone(),
            suffix_repetition_length: params.sampling.suffix_repetition_length,
            do_sample: None,
        },
        tools: params
            .tools
            .iter()
            .map(|tool| engine::Tool {
                name: tool.name.clone(),
                description: tool.description.clone(),
                parameters: tool.parameters.clone(),
            })
            .collect(),
        tool_choice: Some(match params.tool_choice {
            ToolChoiceDirective::Auto => engine::ToolChoice::Auto,
            ToolChoiceDirective::None => engine::ToolChoice::None,
            ToolChoiceDirective::Required => engine::ToolChoice::Required,
            ToolChoiceDirective::Named(name) => engine::ToolChoice::Named(name),
        }),
        enable_thinking: params.enable_thinking,
        reasoning_effort: params.reasoning_effort.clone(),
        thinking_budget: params.thinking_budget,
        ignore_eos: params.ignore_eos,
    };
    for message in &params.messages {
        let content = map_content(&message.content);
        let mut built = match message.role {
            ServerRole::Tool => engine::Message::tool_result_with_content(
                message
                    .tool_call_id
                    .clone()
                    .expect("the protocol requires a tool_call_id on tool messages"),
                content,
            ),
            role => engine::Message::with_content(
                match role {
                    ServerRole::System => engine::Role::System,
                    ServerRole::User => engine::Role::User,
                    ServerRole::Assistant => engine::Role::Assistant,
                    ServerRole::Tool => unreachable!("handled above"),
                },
                content,
            ),
        };
        built.reasoning_content = message.reasoning_content.clone();
        built.tool_calls = message
            .tool_calls
            .iter()
            .map(|call| {
                // The protocol layer validated the arguments as a JSON
                // object; the engine re-parses from the wire text form.
                let arguments = call.arguments.to_string();
                engine::ToolCall::from_json_arguments(
                    call.id.clone(),
                    call.name.clone(),
                    &arguments,
                )
                .expect("protocol validated tool-call arguments as a JSON object")
            })
            .collect();
        request.messages.push(built);
    }
    request
}

#[cfg(test)]
mod tests {
    use super::*;
    use server::engine::{
        ContentPart as ServerPart, RawFrame as ServerFrame, TextPart as ServerText,
        VisualKind as ServerKind, VisualPart as ServerVisual, VisualSource as ServerSource,
    };

    #[test]
    fn a_prose_message_maps_to_one_text_part_and_loses_nothing() {
        let content = map_content(&server::engine::Content::text("hello"));
        assert_eq!(content.parts().len(), 1);
        match &content.parts()[0] {
            engine::ContentPart::Text(text) => assert_eq!(text.as_str(), "hello"),
            engine::ContentPart::Visual(_) => panic!("prose must not become a visual"),
        }
    }

    #[test]
    fn a_blank_message_stays_one_empty_text_part() {
        // The legacy string form's empty case is the one every text-only
        // template has always received, so it must not turn into an empty list.
        let content = map_content(&server::engine::Content::default());
        assert_eq!(content.parts().len(), 1);
        match &content.parts()[0] {
            engine::ContentPart::Text(text) => assert_eq!(text.as_str(), ""),
            engine::ContentPart::Visual(_) => panic!("a blank message is not a visual"),
        }
    }

    #[test]
    fn part_order_survives_and_every_frame_keeps_its_source_and_time() {
        let content = server::engine::Content::from_parts(vec![
            ServerPart::Text(ServerText::from("a")),
            ServerPart::Visual(ServerVisual {
                kind: ServerKind::FrameSequence,
                frames: vec![
                    ServerFrame {
                        seconds: 0.0,
                        source: ServerSource::Inline(vec![7]),
                    },
                    // A repeated timestamp and an unsampled frame both survive.
                    ServerFrame {
                        seconds: 0.5,
                        source: ServerSource::Reference("/tmp/a.png".to_string()),
                    },
                    ServerFrame {
                        seconds: 0.5,
                        source: ServerSource::Inline(vec![9]),
                    },
                ],
            }),
            ServerPart::Text(ServerText::from("b")),
            ServerPart::Visual(ServerVisual {
                kind: ServerKind::Image,
                frames: vec![ServerFrame {
                    seconds: 0.0,
                    source: ServerSource::Inline(vec![1]),
                }],
            }),
        ]);

        let mapped = map_content(&content);
        assert_eq!(mapped.parts().len(), 4);
        assert_eq!(mapped.visuals().count(), 2);

        match &mapped.parts()[1] {
            engine::ContentPart::Visual(visual) => {
                assert_eq!(visual.kind, engine::VisualKind::FrameSequence);
                assert_eq!(visual.frames.len(), 3, "no frame is dropped");
                assert_eq!(
                    visual.frames[0].source,
                    engine::VisualSource::Inline(vec![7])
                );
                assert_eq!(
                    visual.frames[1].source,
                    engine::VisualSource::Reference("/tmp/a.png".to_string())
                );
                assert_eq!(visual.frames[2].seconds, 0.5, "the duplicate time stays");
            }
            engine::ContentPart::Text(_) => panic!("the visual must stay a visual"),
        }
        assert!(
            matches!(&mapped.parts()[3], engine::ContentPart::Visual(_)),
            "the last part is the second visual"
        );
    }

    #[test]
    fn engine_failure_preserves_invalid_request_kind_and_message() {
        use server::engine::EngineErrorKind;
        let failure = engine_failure(engine::GenerationError::InvalidRequest("x".to_string()));
        assert_eq!(failure.kind, EngineErrorKind::InvalidRequest);
        assert_eq!(failure.message, "x");
    }

    #[test]
    fn engine_failure_preserves_cancelled_kind() {
        use server::engine::EngineErrorKind;
        let failure = engine_failure(engine::GenerationError::Cancelled);
        assert_eq!(failure.kind, EngineErrorKind::Cancelled);
    }

    #[test]
    fn engine_failure_preserves_prompt_too_long_message() {
        use server::engine::EngineErrorKind;
        let failure = engine_failure(engine::GenerationError::PromptTooLong {
            prompt_tokens: 99,
            context: 64,
        });
        assert_eq!(failure.kind, EngineErrorKind::PromptTooLong);
        assert!(failure.message.contains("99"));
        assert!(failure.message.contains("64"));
    }

    #[test]
    fn build_request_forwards_ignore_eos_flag() {
        let base_params = GenerateParams {
            messages: vec![server::engine::Message {
                role: ServerRole::User,
                content: server::engine::Content::text("hi"),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            }],
            sampling: server::engine::SamplingOverrides::default(),
            max_tokens: 16,
            stop: Vec::new(),
            seed: None,
            tools: Vec::new(),
            tool_choice: ToolChoiceDirective::Auto,
            enable_thinking: None,
            reasoning_effort: None,
            thinking_budget: None,
            ignore_eos: false,
        };
        assert!(!build_request(base_params.clone()).ignore_eos);

        let mut ignored = base_params;
        ignored.ignore_eos = true;
        assert!(build_request(ignored).ignore_eos);
    }

    #[test]
    fn clover_directory_selects_qwen_xml_output_format() {
        let dir =
            std::env::temp_dir().join(format!("genie-adapter-clover-fmt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"clover_moe","architectures":["CloverMoeModelLM"]}"#,
        )
        .expect("write clover config");
        assert!(engine::is_clover_directory(&dir));
        assert_eq!(
            detect_output_format(&dir),
            server::parsers::OutputFormat::QwenXml
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn muse_glimmer_directory_selects_muse_glimmer_output_format() {
        let dir = std::env::temp_dir().join(format!(
            "genie-adapter-muse-glimmer-fmt-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"],"text_config":{"model_type":"muse_glimmer_text"}}"#,
        )
        .expect("write muse_glimmer config");
        assert!(engine::is_muse_glimmer_directory(&dir));
        assert_eq!(
            detect_output_format(&dir),
            server::parsers::OutputFormat::MuseGlimmer
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v4_flash_gguf_file_and_dir_select_deepseek_v4_output_format() {
        let dir = std::env::temp_dir().join(format!(
            "genie-adapter-deepseek41-fmt-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let shard = dir.join("DeepSeek-V4.1-IQ1_M.gguf");
        crate::planner::tests::gguf_test_fixtures::write_single_backbone(
            &shard,
            crate::planner::tests::gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        assert!(engine::is_deepseek_v4_flash_path(&shard));
        assert!(engine::is_deepseek_v4_flash_path(&dir));
        assert_eq!(
            detect_output_format(&shard),
            server::parsers::OutputFormat::DeepSeekV4
        );
        assert_eq!(
            detect_output_format(&dir),
            server::parsers::OutputFormat::DeepSeekV4
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mistral_large5_directory_selects_mistral_large5_output_format() {
        let dir = std::env::temp_dir().join(format!(
            "genie-adapter-mistral-large5-fmt-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"mistral_large5","architectures":["MistralLarge5ForConditionalGeneration"],"text_config":{"model_type":"mistral_large5"}}"#,
        )
        .expect("write mistral_large5 config");
        assert!(engine::is_mistral_large5_directory(&dir));
        assert_eq!(
            detect_output_format(&dir),
            server::parsers::OutputFormat::MistralLarge5
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detect_output_format_routes_qwen4exp_gguf_shard_and_dir_to_qwen4() {
        use crate::planner::tests::gguf_test_fixtures;

        let dir = std::env::temp_dir().join(format!(
            "genie-adapter-qwen4exp-gguf-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (shard1, _shard2, _bb, _ple) = gguf_test_fixtures::write_qwen4exp_split_ple_backbone(
            &dir,
            "Qwen3.8-Flash-Next-IQ1_M",
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
            gguf_test_fixtures::GGML_TYPE_IQ4_NL,
        );

        assert_eq!(
            detect_output_format(&shard1),
            server::parsers::OutputFormat::Qwen4
        );
        assert_eq!(
            detect_output_format(&dir),
            server::parsers::OutputFormat::Qwen4
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn asr_error_maps_audio_and_engine_errors_to_exact_server_kinds() {
        let too_long =
            asr_error_to_engine_error(engine::AsrError::Audio(engine::AudioError::TooLong {
                max_duration_secs: 7200,
                max_samples: 7200 * 16_000,
                sample_rate_hz: 16_000,
            }));
        assert_eq!(too_long.kind, EngineErrorKind::PayloadTooLarge);

        let unsupported = asr_error_to_engine_error(engine::AsrError::Audio(
            engine::AudioError::UnsupportedFormat {
                reason: "bad container".to_string(),
            },
        ));
        assert_eq!(unsupported.kind, EngineErrorKind::UnsupportedMediaType);

        for audio_err in [
            engine::AudioError::EmptyInput,
            engine::AudioError::CorruptStream {
                reason: "truncated".to_string(),
            },
            engine::AudioError::TooShort {
                actual_samples: 100,
                min_samples: 320,
                sample_rate_hz: 16_000,
            },
            engine::AudioError::InvalidConfig {
                reason: "bad".to_string(),
            },
        ] {
            let mapped = asr_error_to_engine_error(engine::AsrError::Audio(audio_err));
            assert_eq!(mapped.kind, EngineErrorKind::InvalidRequest);
        }

        let cancelled = asr_error_to_engine_error(engine::AsrError::Cancelled);
        assert_eq!(cancelled.kind, EngineErrorKind::Cancelled);

        let queue_full =
            asr_error_to_engine_error(engine::AsrError::Engine(engine::EngineError::QueueFull {
                capacity: 16,
            }));
        assert_eq!(queue_full.kind, EngineErrorKind::Overloaded);
    }
}
