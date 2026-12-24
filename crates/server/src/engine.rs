//! The server-side view of the inference engine.
//!
//! The HTTP layer never touches model or device types: it submits a
//! generation and pulls one event at a time, with a cancel token checked at
//! every token boundary. The real engine supplies an adapter for this
//! trait; tests supply a fake. The adapter must not block the async runtime
//! on anything but `Job::next_event`, which callers move onto a blocking
//! thread.
//!
//! Tool support shape: the engine receives the tool definitions already
//! filtered by `tool_choice`, the thinking controls, and the message list
//! including assistant `tool_calls` and `tool` results; it renders them
//! through the real chat template. The engine's text output stays raw —
//! native tool-call fragments included — because parsing model output into
//! OpenAI tool calls is this crate's job, and tool markers must not be
//! hard-coded into the engine.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Set by the server when the client goes away or the process stops; the
/// engine stops the generation at the next token boundary.
pub type CancelToken = Arc<AtomicBool>;

/// The roles a chat message can carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// One function call inside an assistant message.
///
/// `arguments` is a JSON object: the OpenAI wire format carries a JSON
/// string, and the template iterates the arguments as a mapping, so the
/// conversion happens before the engine sees the message.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// One tool definition as given by the client, schema preserved.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: Option<String>,
    /// The JSON Schema object for the parameters, verbatim.
    pub parameters: Option<Value>,
}

/// One chat message.
#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub role: Role,
    /// The turn's content, in order.
    ///
    /// A list of parts rather than one string beside a side channel, so
    /// `text, image, text, video, image` keeps that shape and the repeated image
    /// stays two parts. A prose-only turn is one text part, which is what the
    /// legacy string form becomes.
    pub content: Content,
    /// Assistant messages only: the calls the assistant made.
    pub tool_calls: Vec<ToolCall>,
    /// `tool` messages only: which assistant call this result answers.
    pub tool_call_id: Option<String>,
    /// Assistant messages only: prior reasoning, for history round-trip.
    pub reasoning_content: Option<String>,
}

/// One part of a message's content.
#[derive(Debug, Clone, PartialEq)]
pub enum ContentPart {
    /// Prose.
    Text(TextPart),
    /// A visual, with every original frame still attached.
    Visual(VisualPart),
}

/// A message's content, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct Content {
    parts: Vec<ContentPart>,
}

impl Default for Content {
    /// One empty text part, which is what a blank message is.
    fn default() -> Self {
        Self::text("")
    }
}

impl Content {
    /// A single text part. This is what the legacy string form becomes.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            parts: vec![ContentPart::Text(TextPart(text.into()))],
        }
    }

    /// An ordered sequence of parts.
    pub fn from_parts(parts: Vec<ContentPart>) -> Self {
        Self { parts }
    }

    /// The parts, in order.
    pub fn parts(&self) -> &[ContentPart] {
        &self.parts
    }

    /// Mutable access to the parts, in order (used by the HTTP layer when
    /// resolving remote visual URL references into inline bytes).
    pub fn parts_mut(&mut self) -> &mut [ContentPart] {
        &mut self.parts
    }

    /// The visual parts, in order.
    pub fn visuals(&self) -> impl Iterator<Item = &VisualPart> {
        self.parts.iter().filter_map(|part| match part {
            ContentPart::Visual(visual) => Some(visual),
            ContentPart::Text(_) => None,
        })
    }
}

/// Prose, as one ordered part.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TextPart(String);

impl TextPart {
    /// The text as written.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for TextPart {
    fn from(text: &str) -> Self {
        Self(text.to_string())
    }
}

impl From<String> for TextPart {
    fn from(text: String) -> Self {
        Self(text)
    }
}

/// Which codec a visual is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualKind {
    /// One image.
    Image,
    /// An ordered frame sequence.
    FrameSequence,
}

/// One original frame, with everything the request carried for it.
///
/// Per frame rather than per visual, because the input is a frame sequence the
/// caller already holds. A frame that will not be sampled stays listed here.
#[derive(Debug, Clone, PartialEq)]
pub struct RawFrame {
    /// When this frame sits, as the caller reported it.
    pub seconds: f64,
    /// The frame itself.
    pub source: VisualSource,
}

/// Where a visual's pixels are.
///
/// A reference is carried, never opened. This seam carries no filesystem and no
/// socket, so resolving one is the HTTP layer's policy decision and stays there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisualSource {
    /// The bytes themselves.
    Inline(Vec<u8>),
    /// Something that names them.
    Reference(String),
}

/// A visual part: every original frame, in order, and which codec it is.
#[derive(Debug, Clone, PartialEq)]
pub struct VisualPart {
    /// Which codec these frames are.
    pub kind: VisualKind,
    /// The original frames, unsorted and undeduplicated.
    pub frames: Vec<RawFrame>,
}

/// Per-request sampling overrides.
///
/// `None` means "not set in this request"; the engine resolves the effective
/// value with the approved merge order. `banned_tokens` carries token
/// identifiers, because deciding identifiers from text is the tokenizer's
/// job and it lives engine-side.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingOverrides {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub banned_tokens: Option<Vec<u32>>,
    pub suffix_repetition_length: Option<usize>,
}

/// How a request wants tools used, after protocol validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoiceDirective {
    /// The model decides; every offered tool is available.
    Auto,
    /// The model must not call a tool.
    None,
    /// The model must call some tool; verified after generation.
    Required,
    /// The model must call this one function; verified after generation.
    Named(String),
}

/// One generation order for the engine.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateParams {
    pub messages: Vec<Message>,
    pub sampling: SamplingOverrides,
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub seed: Option<u64>,
    /// Tool definitions already filtered per `tool_choice`.
    pub tools: Vec<ToolSpec>,
    /// The validated `tool_choice`, carried so the engine renders the same
    /// prompt it would have rendered for a direct request.
    pub tool_choice: ToolChoiceDirective,
    /// Thinking switch for the template; `None` keeps the template default.
    pub enable_thinking: Option<bool>,
    /// Reasoning effort for the template; `None` keeps the template default.
    pub reasoning_effort: Option<String>,
    /// Optional token budget for the thinking region; `None` leaves thinking unbounded.
    pub thinking_budget: Option<usize>,
    /// Suppress stopping on end-of-sequence tokens when `true`.
    pub ignore_eos: bool,
}

/// Why a generation ended, as the mechanics saw it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// An end-of-sequence token or a stop string matched.
    Stop,
    /// The token or context bound was reached.
    Length,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

/// Token accounting for one finished generation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub cache_creation_tokens: usize,
}

impl Usage {
    /// Token usage with zero prefix-cache reuse or creation.
    pub fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            cached_tokens: 0,
            cache_creation_tokens: 0,
        }
    }

    /// Attach prefix-cache reuse and creation token counts.
    pub fn with_cache(mut self, cached_tokens: usize, cache_creation_tokens: usize) -> Self {
        self.cached_tokens = cached_tokens;
        self.cache_creation_tokens = cache_creation_tokens;
        self
    }
}

/// One increment of a running generation.
///
/// Deltas carry raw model text: reasoning regions, prose, and native
/// tool-call fragments in the template's format, in emission order. The
/// server splits them into reasoning, content, and OpenAI tool calls; the
/// engine never parses tool syntax. UTF-8 is reassembled and stop rules are
/// applied by the engine before this point.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// Request validation, template rendering, tokenization, context-bound
    /// check, and visual planning succeeded; prefill is about to run.
    Admitted,
    Delta(String),
    Finished {
        reason: FinishReason,
        usage: Usage,
    },
}

/// The engine failed and the request cannot continue.
///
/// `kind` recovers the `engine::GenerationError` variant the bridge at
/// `crates/genie/src/adapter.rs` would otherwise collapse into a string
/// by `Display`. The server uses it to split "fix your request" failures
/// (which become 400) from internal ones (which stay 500). The mapping
/// policy lives in `api.rs`, not here, because it is an HTTP concern and
/// the seam deliberately does not know what an HTTP status code is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError {
    pub kind: EngineErrorKind,
    pub message: String,
}

/// Categorized engine failure kind returned across generation, decision, and
/// audio seams.
///
/// The core generation variants mirror `engine::GenerationError` so adapters
/// can convert structurally without string inspection, and the trailing
/// variants cover admission overload and audio payload/media-type limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineErrorKind {
    /// A field is outside the range the engine accepts. Server maps to 400.
    InvalidRequest,
    /// The model directory cannot serve this request. Server maps to 400.
    Unsupported,
    /// The prompt does not fit and leaves no room for a generated token.
    /// Server maps to 400 with the prompt/context counts in the message.
    PromptTooLong,
    /// Every candidate token was masked out by bans plus the filters.
    /// Server keeps the current 500 "internal_error" path.
    NoCandidates,
    /// A device operation failed while the request ran. Server 500.
    Device,
    /// The tokenizer could not encode or decode. Server 500.
    Tokenizer,
    /// The request was cancelled before it finished. Server respects the
    /// cancel token and stays in the existing cancel/shutdown path.
    Cancelled,
    /// The engine queue is full and cannot admit this request right now.
    /// Server maps to 503.
    Overloaded,
    /// An audio payload exceeded a server or decoder limit (e.g. decoded PCM cap).
    /// Server maps to 413.
    PayloadTooLarge,
    /// An audio container or codec is unsupported. Server maps to 415.
    UnsupportedMediaType,
}

impl EngineError {
    /// Build a failure with no body. Useful in tests and in the
    /// `cancelled` arm where the existing code path renders the message.
    pub fn cancelled() -> Self {
        Self {
            kind: EngineErrorKind::Cancelled,
            message: String::new(),
        }
    }

    /// Build an overloaded error mapped to HTTP 503.
    pub fn overloaded(message: impl Into<String>) -> Self {
        Self {
            kind: EngineErrorKind::Overloaded,
            message: message.into(),
        }
    }
}

/// The engine has no free execution slot; the request is rejected, not queued.
#[derive(Debug, Clone, Copy)]
pub struct Overloaded;

/// The effective sampling defaults after launch overrides, for `/v1/models`.
#[derive(Debug, Clone)]
pub struct SamplingDefaults {
    pub temperature: f64,
    pub top_k: u32,
    pub top_p: f64,
    pub min_p: f64,
    pub repetition_penalty: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub suffix_repetition_length: usize,
}

/// One accepted, running generation.
pub trait Job: Send {
    /// Pull the next event, blocking until it exists.
    ///
    /// Returns `Ok(None)` only if the stream ended before the finish event,
    /// which is an engine contract violation. Implementations must honor the
    /// cancel token at every token boundary, and may surface an orderly
    /// cancel as an error; the server checks the token before reporting one.
    fn next_event(&mut self) -> Result<Option<StreamEvent>, EngineError>;
}

/// A resident model that runs one generation at a time.
pub trait Engine: Send + Sync {
    /// Start a generation. Returns [`Overloaded`] instead of waiting when
    /// the single execution slot is busy.
    fn submit(
        &self,
        params: GenerateParams,
        cancel: CancelToken,
    ) -> Result<Box<dyn Job + Send>, Overloaded>;

    /// The effective sampling defaults after launch overrides.
    fn sampling_defaults(&self) -> SamplingDefaults;

    /// The context capacity in tokens, as configured at startup.
    fn context_size(&self) -> usize;

    /// Native assistant output format emitted by this engine's chat template.
    fn output_format(&self) -> crate::parsers::OutputFormat {
        crate::parsers::OutputFormat::QwenXml
    }
}

/// High-level execution class of an attached model.
///
/// Advertised on `/v1/models` and `/v1/models/{model_id}` and enforced before
/// waking a sleeping model so endpoint/kind mismatches fail fast with HTTP 400.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    /// Autoregressive text/multimodal generation (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`).
    #[default]
    Generation,
    /// Non-autoregressive structured decision scoring (`/v1/systemone`).
    Decision,
    /// Speech-to-text transcription and forced alignment (`/v1/audio/transcriptions`, `/v1/audio/alignments`).
    Transcription,
}

impl ModelKind {
    /// Stable wire identifier (`"generation"`, `"decision"`, or `"transcription"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Generation => "generation",
            Self::Decision => "decision",
            Self::Transcription => "transcription",
        }
    }

    /// API surface capabilities advertised for this model kind.
    pub const fn capabilities(self) -> &'static [&'static str] {
        match self {
            Self::Generation => &["chat", "responses", "messages"],
            Self::Decision => &["systemone"],
            Self::Transcription => &["audio_transcriptions", "audio_alignments"],
        }
    }
}

impl std::fmt::Display for ModelKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Optional per-outcome criteria overrides for a `noul` question.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SystemOneNoulCriteria {
    #[serde(rename = "true", default, skip_serializing_if = "Option::is_none")]
    pub when_true: Option<Value>,
    #[serde(rename = "false", default, skip_serializing_if = "Option::is_none")]
    pub when_false: Option<Value>,
}

/// One typed decision question in a `POST /v1/systemone` request.
///
/// Preserves original JSON [`Value`] descriptions so `JointSchemaHead` can
/// render structured rubric objects and arrays verbatim.
#[derive(Debug, Clone, PartialEq)]
pub enum SystemOneQuestion {
    /// Yes/no probability question (`type: "noul"`).
    Noul {
        instructions: Option<Value>,
        criteria: Option<SystemOneNoulCriteria>,
    },
    /// Discrete multi-option selection (`type: "choice"`, `1..=255` options).
    Choice {
        instructions: Option<Value>,
        /// Ordered `(option_key, description)` pairs preserving request order.
        criteria: Vec<(String, Value)>,
    },
    /// Ordered rubric score (`type: "score"`, `2..=10` levels).
    Score {
        instructions: Option<Value>,
        /// Ordered rubric level descriptions (`"0"`..`"N-1"`).
        criteria: Vec<Value>,
    },
}

/// One image supplied via `assets` or `images` in a `POST /v1/systemone` request.
///
/// Inline payloads have already passed base64 decoding and header-only image
/// magic-byte preflight (PNG, JPEG, or WebP) at the HTTP boundary. Remote
/// `http(s)://` URLs are resolved into [`SystemOneImageInput::Inline`] by the
/// HTTP handler before invoking [`DecisionEngine::decide`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SystemOneImageInput {
    /// Decoded image bytes with detected or declared MIME media type.
    Inline {
        data: Vec<u8>,
        media_type: Option<String>,
    },
    /// Remote `http://` or `https://` URL awaiting HTTP-layer fetch.
    Url(String),
}

/// One named placeholder asset from `POST /v1/systemone` (`assets` object).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemOneAsset {
    pub key: String,
    pub image: SystemOneImageInput,
}

/// Validated `POST /v1/systemone` request passed to [`DecisionEngine::decide`].
#[derive(Debug, Clone, PartialEq)]
pub struct SystemOneRequest {
    pub model: String,
    pub state: Value,
    /// Named questions preserving JSON request insertion order.
    pub questions: Vec<(String, SystemOneQuestion)>,
    /// Named Jev placeholder assets preserving JSON request insertion order.
    pub assets: Vec<SystemOneAsset>,
    /// Positional Clef image inputs in request order.
    pub images: Vec<SystemOneImageInput>,
    /// Optional per-request maximum total sequence length in tokens.
    pub max_length: Option<usize>,
    /// Optional per-request maximum state token budget.
    pub max_state_tokens: Option<usize>,
}

/// Token accounting for one `POST /v1/systemone` evaluation.
///
/// Decision models perform a single forward pass with no generated tokens, so
/// `output_tokens` is always `0`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemOneUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
}

impl SystemOneUsage {
    /// Construct usage with `output_tokens = 0`.
    pub const fn new(input_tokens: usize) -> Self {
        Self {
            input_tokens,
            output_tokens: 0,
        }
    }
}

/// One typed answer returned by [`DecisionEngine::decide`].
#[derive(Debug, Clone, PartialEq)]
pub enum SystemOneAnswer {
    /// Probability of yes/true in `[0.0, 1.0]`.
    Noul { noul: f64 },
    /// Selected option, confidence, and per-option probabilities.
    Choice {
        choice: String,
        confidence: f64,
        probabilities: Vec<(String, f64)>,
    },
    /// Expected score, confidence, ordered level legend (`"0"`..`"N-1"`), and per-level probabilities.
    Score {
        score: f64,
        confidence: f64,
        legend: Vec<(String, Value)>,
        probabilities: Vec<(String, f64)>,
    },
}

/// Complete response returned by [`DecisionEngine::decide`] for `POST /v1/systemone`.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemOneResponse {
    pub model: String,
    /// Named answers keyed by question ID, preserving request question order.
    pub answers: Vec<(String, SystemOneAnswer)>,
    pub usage: SystemOneUsage,
}

/// A resident non-autoregressive decision model serving `POST /v1/systemone`.
///
/// Follows [`Engine`]'s synchronous blocking-thread seam: HTTP handlers run
/// [`DecisionEngine::decide`] inside `tokio::task::spawn_blocking` and propagate
/// client disconnect or server shutdown via [`CancelToken`].
pub trait DecisionEngine: Send + Sync {
    /// Score all questions in `request` in a single forward pass.
    fn decide(
        &self,
        request: SystemOneRequest,
        cancel: CancelToken,
    ) -> Result<SystemOneResponse, EngineError>;

    /// The context capacity in tokens, as configured at startup.
    fn context_size(&self) -> usize;
}

/// Transcript formatting style for speech transcription.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptMode {
    /// Preserve exact spoken form including fillers and disfluencies.
    #[default]
    Verbatim,
    /// Clean normalized transcript text.
    Clean,
}

impl TranscriptMode {
    /// Stable wire identifier (`"verbatim"` or `"clean"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verbatim => "verbatim",
            Self::Clean => "clean",
        }
    }
}

/// Requested alignment timestamp resolution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TimestampResolution {
    /// Fine 10 ms boundary resolution.
    #[default]
    #[serde(rename = "10ms")]
    Ms10,
    /// Coarse 80 ms encoder-frame resolution.
    #[serde(rename = "80ms")]
    Ms80,
}

impl TimestampResolution {
    /// Stable wire identifier (`"10ms"` or `"80ms"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ms10 => "10ms",
            Self::Ms80 => "80ms",
        }
    }
}

/// Granularity of timestamps requested on `POST /v1/audio/transcriptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimestampGranularity {
    Word,
    Segment,
}

impl TimestampGranularity {
    /// Stable wire identifier (`"word"` or `"segment"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Word => "word",
            Self::Segment => "segment",
        }
    }
}

/// One timed word returned by transcription or forced alignment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// One timed transcript segment returned by transcription.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioSegment {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Validated `POST /v1/audio/transcriptions` request passed to [`AudioEngine::transcribe`].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioTranscriptionRequest {
    pub model: String,
    pub audio: Vec<u8>,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    /// Optional ISO-639-1 language code; `None` requests automatic detection.
    pub language: Option<String>,
    pub transcript_mode: TranscriptMode,
    pub temperature: f64,
    pub timestamp_granularities: Vec<TimestampGranularity>,
    pub timestamp_resolution: TimestampResolution,
}

/// Complete response returned by [`AudioEngine::transcribe`].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioTranscriptionResponse {
    pub text: String,
    /// Detected or requested ISO-639-1 language code; `None` renders as `"unknown"`.
    pub language: Option<String>,
    pub duration: f64,
    pub words: Vec<AudioWord>,
    pub segments: Vec<AudioSegment>,
}

/// Validated `POST /v1/audio/alignments` request passed to [`AudioEngine::align`].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioAlignmentRequest {
    pub model: String,
    pub audio: Vec<u8>,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub text: String,
    /// Optional ISO-639-1 language code; `None` requests automatic detection.
    pub language: Option<String>,
    pub timestamp_resolution: TimestampResolution,
}

/// Complete response returned by [`AudioEngine::align`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioAlignmentResponse {
    pub words: Vec<AudioWord>,
    pub unaligned_words: Vec<String>,
    pub alignment_error: Option<String>,
    pub duration: f64,
}

/// A resident speech-to-text and forced-alignment model serving `/v1/audio/*`.
///
/// Follows [`DecisionEngine`]'s synchronous blocking-thread seam: HTTP handlers
/// run [`AudioEngine::transcribe`] and [`AudioEngine::align`] inside
/// `tokio::task::spawn_blocking` and propagate client disconnect or server
/// shutdown via [`CancelToken`].
pub trait AudioEngine: Send + Sync {
    /// Transcribe audio bytes in `request`.
    fn transcribe(
        &self,
        request: AudioTranscriptionRequest,
        cancel: CancelToken,
    ) -> Result<AudioTranscriptionResponse, EngineError>;

    /// Force-align `request.text` against audio bytes without running the decoder.
    fn align(
        &self,
        request: AudioAlignmentRequest,
        cancel: CancelToken,
    ) -> Result<AudioAlignmentResponse, EngineError>;
}

/// Typed runtime handle for a resolved, awake model.
#[derive(Clone)]
pub enum ModelRuntime {
    /// Autoregressive generation runtime (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`).
    Generation(Arc<dyn Engine>),
    /// Non-autoregressive decision runtime (`/v1/systemone`).
    Decision(Arc<dyn DecisionEngine>),
    /// Speech transcription and forced-alignment runtime (`/v1/audio/transcriptions`, `/v1/audio/alignments`).
    Transcription(Arc<dyn AudioEngine>),
}

impl ModelRuntime {
    /// The execution class of this runtime handle.
    pub const fn kind(&self) -> ModelKind {
        match self {
            Self::Generation(_) => ModelKind::Generation,
            Self::Decision(_) => ModelKind::Decision,
            Self::Transcription(_) => ModelKind::Transcription,
        }
    }

    /// Borrow the generative [`Engine`] when this handle is [`ModelRuntime::Generation`].
    pub fn as_generation(&self) -> Option<&Arc<dyn Engine>> {
        match self {
            Self::Generation(engine) => Some(engine),
            Self::Decision(_) | Self::Transcription(_) => None,
        }
    }

    /// Borrow the [`DecisionEngine`] when this handle is [`ModelRuntime::Decision`].
    pub fn as_decision(&self) -> Option<&Arc<dyn DecisionEngine>> {
        match self {
            Self::Decision(engine) => Some(engine),
            Self::Generation(_) | Self::Transcription(_) => None,
        }
    }

    /// Borrow the [`AudioEngine`] when this handle is [`ModelRuntime::Transcription`].
    pub fn as_transcription(&self) -> Option<&Arc<dyn AudioEngine>> {
        match self {
            Self::Transcription(engine) => Some(engine),
            Self::Generation(_) | Self::Decision(_) => None,
        }
    }

    /// Extract the generative [`Engine`] when this handle is [`ModelRuntime::Generation`].
    pub fn into_generation(self) -> Result<Arc<dyn Engine>, Self> {
        match self {
            Self::Generation(engine) => Ok(engine),
            other => Err(other),
        }
    }

    /// Extract the [`DecisionEngine`] when this handle is [`ModelRuntime::Decision`].
    pub fn into_decision(self) -> Result<Arc<dyn DecisionEngine>, Self> {
        match self {
            Self::Decision(engine) => Ok(engine),
            other => Err(other),
        }
    }

    /// Extract the [`AudioEngine`] when this handle is [`ModelRuntime::Transcription`].
    pub fn into_transcription(self) -> Result<Arc<dyn AudioEngine>, Self> {
        match self {
            Self::Transcription(engine) => Ok(engine),
            other => Err(other),
        }
    }
}

/// Metadata for one registered model exposed by `/v1/models` and `/v1/models/{model_id}`.
#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub id: String,
    pub created: u64,
    pub kind: ModelKind,
    /// `true` once `kind` has been confirmed from a local checkpoint, cached HF
    /// snapshot, or live load; `false` for freshly attached uncached `hf:` specs
    /// so the pre-wake endpoint gate allows first wake to discover the true kind.
    pub kind_verified: bool,
    pub limits: crate::Limits,
    pub output_format: crate::parsers::OutputFormat,
}

impl ModelEntry {
    /// Construct metadata for a generative model.
    pub fn generation(
        id: impl Into<String>,
        created: u64,
        limits: crate::Limits,
        output_format: crate::parsers::OutputFormat,
    ) -> Self {
        Self {
            id: id.into(),
            created,
            kind: ModelKind::Generation,
            kind_verified: true,
            limits,
            output_format,
        }
    }

    /// Construct metadata for a decision model (`/v1/systemone`).
    pub fn decision(id: impl Into<String>, created: u64, limits: crate::Limits) -> Self {
        Self {
            id: id.into(),
            created,
            kind: ModelKind::Decision,
            kind_verified: true,
            limits,
            output_format: crate::parsers::OutputFormat::QwenXml,
        }
    }

    /// Construct metadata for a transcription/alignment model (`/v1/audio/*`).
    pub fn transcription(id: impl Into<String>, created: u64, limits: crate::Limits) -> Self {
        Self {
            id: id.into(),
            created,
            kind: ModelKind::Transcription,
            kind_verified: true,
            limits,
            output_format: crate::parsers::OutputFormat::QwenXml,
        }
    }

    /// Mark whether `kind` has been verified against checkpoint files or a live load.
    pub const fn with_kind_verified(mut self, verified: bool) -> Self {
        self.kind_verified = verified;
        self
    }

    /// API capabilities advertised for this model's [`ModelKind`].
    pub const fn capabilities(&self) -> &'static [&'static str] {
        self.kind.capabilities()
    }
}

/// One resolved, awake model plus an RAII lease held for the duration of a request.
///
/// Dropping `lease` informs the underlying model manager that one active request
/// has ended and refreshes the model's `last_active_at` timestamp.
pub struct ResolvedModel {
    pub id: String,
    pub created: u64,
    pub runtime: ModelRuntime,
    pub limits: crate::Limits,
    pub output_format: crate::parsers::OutputFormat,
    pub lease: Option<Box<dyn Send + Sync>>,
}

impl ResolvedModel {
    /// Construct a resolved generative model handle.
    pub fn generation(
        id: impl Into<String>,
        created: u64,
        engine: Arc<dyn Engine>,
        limits: crate::Limits,
        output_format: crate::parsers::OutputFormat,
        lease: Option<Box<dyn Send + Sync>>,
    ) -> Self {
        Self {
            id: id.into(),
            created,
            runtime: ModelRuntime::Generation(engine),
            limits,
            output_format,
            lease,
        }
    }

    /// Construct a resolved decision model handle.
    pub fn decision(
        id: impl Into<String>,
        created: u64,
        engine: Arc<dyn DecisionEngine>,
        limits: crate::Limits,
        lease: Option<Box<dyn Send + Sync>>,
    ) -> Self {
        Self {
            id: id.into(),
            created,
            runtime: ModelRuntime::Decision(engine),
            limits,
            output_format: crate::parsers::OutputFormat::QwenXml,
            lease,
        }
    }

    /// Construct a resolved transcription/alignment model handle.
    pub fn transcription(
        id: impl Into<String>,
        created: u64,
        engine: Arc<dyn AudioEngine>,
        limits: crate::Limits,
        lease: Option<Box<dyn Send + Sync>>,
    ) -> Self {
        Self {
            id: id.into(),
            created,
            runtime: ModelRuntime::Transcription(engine),
            limits,
            output_format: crate::parsers::OutputFormat::QwenXml,
            lease,
        }
    }

    /// The execution class of this resolved model.
    pub const fn kind(&self) -> ModelKind {
        self.runtime.kind()
    }
}

/// Lightweight pre-parse request size hints for multi-model queue scheduling.
///
/// Estimated from raw HTTP payload bytes and optional `max_tokens` fields
/// without allocating a JSON DOM or loading a sleeping model's tokenizer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestTokenEstimate {
    /// Estimated prompt (prefill) tokens.
    pub prefill_tokens: usize,
    /// Estimated output (decode) tokens.
    pub decode_tokens: usize,
}

/// Failure returned by [`ModelRouter::acquire_model`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolveModelError {
    /// Requested model name is not currently attached.
    NotFound(String),
    /// Requested model has a different [`ModelKind`] than the target endpoint requires.
    KindMismatch {
        model: String,
        actual: ModelKind,
        expected: ModelKind,
    },
    /// Requested model could not be woken right now (e.g. UMA headroom busy).
    Overloaded(String),
    /// Server shutdown has started.
    ShuttingDown,
    /// Loading or waking the model failed with an internal error.
    Internal(String),
}

/// Dynamic model catalog and on-demand wake router behind the HTTP layer.
///
/// Implementations may hold zero, one, or many registered models and wake
/// sleeping models lazily on [`ModelRouter::acquire_model`].
pub trait ModelRouter: Send + Sync {
    /// List every currently attached model (may be empty on empty-boot).
    fn list_models(&self) -> Vec<ModelEntry>;

    /// Look up metadata for one attached model without waking it.
    fn lookup_model(&self, model_id: &str) -> Option<ModelEntry>;

    /// Look up a model's [`ModelKind`] without waking it.
    fn lookup_kind(&self, model_id: &str) -> Option<ModelKind> {
        self.lookup_model(model_id).map(|entry| entry.kind)
    }

    /// Fast non-blocking path for already-loaded, uncontended models (avoids
    /// `spawn_blocking` overhead on the hot single-model and warm-model path).
    ///
    /// Returns `Some(Ok(resolved))` when the model is immediately resident and
    /// ready, `Some(Err(err))` on immediate failure, or `None` when the caller
    /// must take the blocking [`ModelRouter::acquire_model`] wake/queue path.
    fn try_acquire_loaded(
        &self,
        _model_id: &str,
    ) -> Option<Result<ResolvedModel, ResolveModelError>> {
        None
    }

    /// Resolve and (if sleeping) wake `model_id`, returning an active lease.
    ///
    /// Called on a blocking thread by the HTTP handlers so weight download,
    /// wake queueing, or Metal engine load never stalls the async runtime.
    /// `estimate` provides lightweight prefill/decode token hints for per-model
    /// queue scheduling and Smart Drain piggybacking.
    /// `cancel` is set if the waiting HTTP client disconnects or shutdown begins.
    fn acquire_model(
        &self,
        model_id: &str,
        estimate: RequestTokenEstimate,
        cancel: CancelToken,
    ) -> Result<ResolvedModel, ResolveModelError>;
}

/// Static single-model [`ModelRouter`] wrapping a [`ModelRuntime::Generation`],
/// [`ModelRuntime::Decision`], or [`ModelRuntime::Transcription`] runtime.
pub struct SingleModelRouter {
    entry: ModelEntry,
    runtime: ModelRuntime,
}

impl SingleModelRouter {
    /// Create a static router for one generative [`Engine`].
    pub fn new(
        engine: Arc<dyn Engine>,
        model_id: String,
        created: u64,
        limits: crate::Limits,
        output_format: crate::parsers::OutputFormat,
    ) -> Self {
        Self {
            entry: ModelEntry::generation(model_id, created, limits, output_format),
            runtime: ModelRuntime::Generation(engine),
        }
    }

    /// Create a static router for one [`DecisionEngine`].
    pub fn new_decision(
        engine: Arc<dyn DecisionEngine>,
        model_id: String,
        created: u64,
        limits: crate::Limits,
    ) -> Self {
        Self {
            entry: ModelEntry::decision(model_id, created, limits),
            runtime: ModelRuntime::Decision(engine),
        }
    }

    /// Create a static router for one [`AudioEngine`].
    pub fn new_audio(
        engine: Arc<dyn AudioEngine>,
        model_id: String,
        created: u64,
        limits: crate::Limits,
    ) -> Self {
        Self {
            entry: ModelEntry::transcription(model_id, created, limits),
            runtime: ModelRuntime::Transcription(engine),
        }
    }
}

impl ModelRouter for SingleModelRouter {
    fn list_models(&self) -> Vec<ModelEntry> {
        vec![self.entry.clone()]
    }

    fn lookup_model(&self, model_id: &str) -> Option<ModelEntry> {
        (model_id == self.entry.id).then(|| self.entry.clone())
    }

    fn try_acquire_loaded(
        &self,
        model_id: &str,
    ) -> Option<Result<ResolvedModel, ResolveModelError>> {
        Some(self.acquire_model(
            model_id,
            RequestTokenEstimate::default(),
            Arc::new(AtomicBool::new(false)),
        ))
    }

    fn acquire_model(
        &self,
        model_id: &str,
        _estimate: RequestTokenEstimate,
        _cancel: CancelToken,
    ) -> Result<ResolvedModel, ResolveModelError> {
        if model_id != self.entry.id {
            return Err(ResolveModelError::NotFound(model_id.to_string()));
        }
        Ok(ResolvedModel {
            id: self.entry.id.clone(),
            created: self.entry.created,
            runtime: self.runtime.clone(),
            limits: self.entry.limits,
            output_format: self.entry.output_format,
            lease: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blank_message_is_one_empty_text_part() {
        // The seam's own default, and what the legacy string form becomes.
        assert_eq!(
            Content::default().parts(),
            &[ContentPart::Text(TextPart::default())]
        );
    }

    #[test]
    fn part_order_and_a_repeated_image_are_kept_as_parts() {
        let image = || VisualPart {
            kind: VisualKind::Image,
            frames: vec![RawFrame {
                seconds: 0.0,
                source: VisualSource::Inline(vec![1]),
            }],
        };
        let content = Content::from_parts(vec![
            ContentPart::Text(TextPart::from("a")),
            ContentPart::Visual(image()),
            ContentPart::Text(TextPart::from("b")),
            ContentPart::Visual(image()),
        ]);
        assert_eq!(content.parts().len(), 4);
        // The same image twice is two parts, not one part and a count.
        assert_eq!(content.visuals().count(), 2);
    }

    #[test]
    fn every_frame_keeps_its_own_source_and_time() {
        let content = Content::from_parts(vec![ContentPart::Visual(VisualPart {
            kind: VisualKind::FrameSequence,
            frames: vec![
                RawFrame {
                    seconds: 0.0,
                    source: VisualSource::Inline(vec![1, 2]),
                },
                RawFrame {
                    seconds: 0.5,
                    source: VisualSource::Reference("b".to_string()),
                },
            ],
        })]);
        let visual = content.visuals().next().expect("one visual");
        assert_eq!(visual.frames.len(), 2);
        assert_ne!(visual.frames[0].source, visual.frames[1].source);
    }
}
