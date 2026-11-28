//! The two error enums a caller renders straight into a response body.
//!
//! `EngineError` reports a failure to *run* an engine: the weights, the device,
//! or the bounded queue. `GenerationError` reports a failure of one *request*
//! and travels to the caller inside `StreamEvent::Failed`. Keeping the two
//! apart is what lets a server answer "retry later" for a full queue and
//! "fix your request" for a bad field without a second mapping layer.

use std::error::Error;
use std::fmt;

/// A failure of the engine itself.
#[derive(Debug)]
pub enum EngineError {
    /// The weight directory could not be used.
    Model(String),
    /// The device could not be opened or a kernel could not be compiled.
    Device(String),
    /// The startup configuration is outside the range the engine accepts. The
    /// message names the field.
    InvalidConfig(String),
    /// The bounded queue is at capacity; the request was not accepted.
    QueueFull {
        /// How many requests may wait for the execution thread.
        capacity: usize,
    },
    /// The engine is temporarily overloaded (e.g. critical memory pressure).
    Overloaded(String),
    /// The execution thread stopped. No request is in flight.
    WorkerGone,
}

impl fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(message) => write!(formatter, "model: {message}"),
            Self::Device(message) => write!(formatter, "device: {message}"),
            Self::InvalidConfig(message) => write!(formatter, "invalid configuration: {message}"),
            Self::QueueFull { capacity } => write!(
                formatter,
                "the engine queue holds {capacity} waiting requests and is full"
            ),
            Self::Overloaded(reason) => write!(formatter, "overloaded: {reason}"),
            Self::WorkerGone => formatter.write_str("the engine execution thread has stopped"),
        }
    }
}

impl Error for EngineError {}

/// A failure of one request. The worker reports it as the last event of a
/// stream, so a caller that only reads events never has to unwrap a `Result`.
#[derive(Debug)]
pub enum GenerationError {
    /// A field is outside the range the engine accepts. The message names it.
    InvalidRequest(String),
    /// The model directory cannot serve this request. The message names the
    /// missing file or the unsupported feature.
    Unsupported(String),
    /// The prompt does not fit and leaves no room for a generated token.
    PromptTooLong {
        /// How many tokens the rendered prompt needs.
        prompt_tokens: usize,
        /// How many tokens this engine admits.
        context: usize,
    },
    /// Every candidate token was masked out by bans plus the filters.
    NoCandidates,
    /// A device operation failed while the request ran.
    Device(String),
    /// The tokenizer could not encode or decode.
    Tokenizer(String),
    /// The request was cancelled before it finished.
    Cancelled,
}

impl fmt::Display for GenerationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(message) => formatter.write_str(message),
            Self::Unsupported(message) => write!(formatter, "unsupported: {message}"),
            Self::PromptTooLong {
                prompt_tokens,
                context,
            } => write!(
                formatter,
                "the prompt needs {prompt_tokens} tokens but the context admits {context}"
            ),
            Self::NoCandidates => {
                formatter.write_str("every candidate token was masked out by bans and filters")
            }
            Self::Device(message) => write!(formatter, "device: {message}"),
            Self::Tokenizer(message) => write!(formatter, "tokenizer: {message}"),
            Self::Cancelled => formatter.write_str("the request was cancelled"),
        }
    }
}

impl Error for GenerationError {}

/// Build an `InvalidRequest` whose message names the field that is wrong.
pub(crate) fn invalid(message: impl fmt::Display) -> GenerationError {
    GenerationError::InvalidRequest(message.to_string())
}
