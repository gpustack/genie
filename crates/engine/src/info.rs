//! What an open engine reports about itself.
//!
//! Every value here is resolved rather than guessed: a server renders this
//! straight into `/v1/models` and never has to infer a context length or a
//! default temperature from anything else. No field exposes a device, a
//! buffer or a handle, so an HTTP runtime can hold one for its lifetime.

use crate::sampling::SamplingParams;

/// The resident model's shape and limits.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineInfo {
    /// Model width in features.
    pub hidden_size: usize,
    /// How many transformer layers the model has.
    pub num_hidden_layers: usize,
    /// How many of those layers use full attention rather than the gated
    /// delta form.
    pub full_attention_layers: usize,
    /// How many token identifiers the tokenizer produces.
    pub vocab_size: usize,
    /// How many tokens this engine admits, prompt plus generated. The value
    /// the engine was opened with, not the model's native window.
    pub context: usize,
    /// The model's own native window. `context` may be smaller; a request is
    /// refused against `context`, never against this.
    pub max_context: usize,
    /// How many requests may wait for the execution thread. A submission past
    /// this is refused with `EngineError::QueueFull`.
    pub queue_capacity: usize,
    /// Maximum number of active and prefilling requests executed concurrently.
    pub max_concurrency: usize,
    /// The sampling a request gets when it overrides nothing: startup
    /// overrides over the model's generation config over the neutral default.
    /// Banned tokens are reported separately on the stream, because a union
    /// is not a single default.
    pub sampling: SamplingParams,
    /// The union of the real stop identifiers the directory records.
    pub eos_token_ids: Vec<u32>,
    /// The device the model runs on, by name.
    pub device_name: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::NEUTRAL;

    #[test]
    fn info_carries_no_device_handle() {
        // Compile-time guard: the whole point is that a server can hold this
        // for its lifetime. If a device type ever appears here, the crate
        // stops building on a machine without that device.
        let info = EngineInfo {
            hidden_size: 2048,
            num_hidden_layers: 24,
            full_attention_layers: 4,
            vocab_size: 151_936,
            context: 4096,
            max_context: 262_144,
            queue_capacity: 8,
            max_concurrency: 8,
            sampling: NEUTRAL,
            eos_token_ids: vec![151_643, 151_645],
            device_name: "test".to_string(),
        };
        assert_eq!(info.context, 4096);
        assert_eq!(info.max_context, 262_144);
        assert_eq!(info.queue_capacity, 8);
        assert_eq!(info.max_concurrency, 8);
        assert_eq!(info.sampling, NEUTRAL);
    }

    #[test]
    fn info_is_cloneable_because_a_server_holds_it_past_open() {
        let info = EngineInfo {
            hidden_size: 1,
            num_hidden_layers: 1,
            full_attention_layers: 1,
            vocab_size: 1,
            context: 1,
            max_context: 1,
            queue_capacity: 1,
            max_concurrency: 1,
            sampling: NEUTRAL,
            eos_token_ids: Vec::new(),
            device_name: "test".to_string(),
        };
        let copied = info.clone();
        assert_eq!(copied, info);
    }
}
