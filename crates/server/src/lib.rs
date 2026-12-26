//! The HTTP text serving layer (OpenAI Chat Completions, Anthropic Messages,
//! and stateless OpenAI Responses).
//!
//! Scope: one resident model, the `/v1/models`, `/v1/models/{model_id}`,
//! `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`, and
//! `/v1/responses` endpoints, streaming (with SSE keep-alive) and non-streaming generation over HTTP, and
//! a bounded, cancellable shutdown. The engine sits behind the
//! [`engine::Engine`] trait; the real engine supplies an adapter, and this
//! crate never sees model or device types.
//!
//! The runtime is tokio with axum. The engine runs on blocking threads; the
//! bridge is a bounded channel that pauses the producer for a slow client
//! and reports a disconnect as a failed send.

pub mod anthropic;
pub mod api;
pub mod audio;
pub mod control;
pub mod engine;
pub mod error;
pub mod log;
pub mod parsers;
pub mod protocol;
pub mod responses;
pub mod serve;
pub mod systemone;
pub mod thinking;
pub mod timing;
pub(crate) mod video_ingress;

pub use audio::DEFAULT_AUDIO_MAX_BODY_BYTES;
pub use video_ingress::{
    VideoDecodeFn, DEFAULT_IMAGE_MAX_BODY_BYTES, DEFAULT_VIDEO_MAX_BODY_BYTES,
};

/// Default maximum number of images accepted per request.
pub const DEFAULT_MAX_IMAGES: usize = 16;

/// Capacity bounds resolved at startup and applied everywhere.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// The context size in tokens; bounds `max_tokens` and the models
    /// metadata.
    pub context: usize,
    /// The largest accepted request body in bytes.
    pub max_body_bytes: usize,
    /// The largest accepted multipart audio upload body in bytes.
    pub max_audio_body_bytes: usize,
    /// How many stop strings one request may carry.
    pub max_stop_strings: usize,
    /// How many generations the engine runs at once.
    ///
    /// The engine serves a burst of requests as one group, and the group
    /// shares one device step, so this is the number of requests that make
    /// progress together. The models metadata reports it, so a caller reads
    /// the engine's real concurrency instead of guessing it.
    pub max_concurrency: usize,
    /// How many images one request may carry.
    pub max_images: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            context: 512,
            max_body_bytes: 1024 * 1024,
            max_audio_body_bytes: DEFAULT_AUDIO_MAX_BODY_BYTES,
            max_stop_strings: 4,
            max_concurrency: 1,
            max_images: DEFAULT_MAX_IMAGES,
        }
    }
}
