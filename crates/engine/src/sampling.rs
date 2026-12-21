//! Sampling values in two shapes.
//!
//! [`SamplingOverrides`] is optional everywhere, so one type serves a request,
//! a server override, a model default and the neutral default.
//! [`SamplingParams`] is the resolved value: every field is present.
//!
//! [`SamplingResolution::resolve`] is the only place the precedence is
//! decided: request, then startup, then model, then neutral, field by field.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{invalid, GenerationError};

/// The `suffix_repetition_length` that counts every prompt token of the
/// request plus every token it generates.
///
/// The resolved field is a plain count, so the unbounded default is spelled as
/// a value no real suffix can reach. `0` means no history counts as a repeat
/// source and `n > 0` means only the last `n` tokens do.
pub const SUFFIX_REPETITION_ALL: usize = usize::MAX;

/// Optional sampling values, as any one layer states them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingOverrides {
    /// Sampling temperature. Higher is more random.
    pub temperature: Option<f32>,
    /// Keep only this many highest-scoring candidates. `0` means no limit.
    pub top_k: Option<i32>,
    /// Keep the smallest candidate set reaching this cumulative probability.
    pub top_p: Option<f32>,
    /// Keep candidates reaching this share of the most likely one.
    pub min_p: Option<f32>,
    /// Penalise tokens already present in the counted history.
    pub repetition_penalty: Option<f32>,
    /// Penalise tokens already present, once each.
    pub presence_penalty: Option<f32>,
    /// Penalise tokens already present, by how often they occur.
    pub frequency_penalty: Option<f32>,
    /// Token indices to mask outright. Unioned across layers rather than
    /// overridden, so a lower layer cannot un-ban what a higher one banned.
    pub banned_tokens: Option<Vec<u32>>,
    /// How much history counts as a repeat source. See
    /// [`SUFFIX_REPETITION_ALL`].
    pub suffix_repetition_length: Option<usize>,
    /// `false` asks for greedy decoding, which this layer contributes as
    /// `temperature = 0.0`.
    pub do_sample: Option<bool>,
}

impl SamplingOverrides {
    /// Reject banned token indices the resident vocabulary cannot hold.
    ///
    /// `vocab_size` is the resident's real vocabulary. An index at or beyond
    /// it would be dropped by the device mask rather than applied, so it is
    /// refused here instead, before any device work starts. `layer` names
    /// the source so a bad start-up setting is distinguishable from a bad
    /// request.
    pub fn validate_banned(&self, layer: &str, vocab_size: usize) -> Result<(), GenerationError> {
        let Some(tokens) = &self.banned_tokens else {
            return Ok(());
        };
        for token in tokens {
            if (*token as usize) >= vocab_size {
                return Err(invalid(format!(
                    "{layer}.banned_tokens contains {token}, which is outside \
                     the vocabulary of {vocab_size}"
                )));
            }
        }
        Ok(())
    }

    /// Reject values outside the range the sampler accepts. `layer` names the
    /// source in the message so a server can tell a bad request from a bad
    /// startup configuration.
    pub fn validate(&self, layer: &str) -> Result<(), GenerationError> {
        if let Some(temperature) = self.temperature {
            if !temperature.is_finite() || temperature < 0.0 {
                return Err(invalid(format!(
                    "{layer}.temperature must be finite and at least 0, got {temperature}"
                )));
            }
        }
        if let Some(top_k) = self.top_k {
            if top_k < 0 {
                return Err(invalid(format!(
                    "{layer}.top_k must be at least 0, got {top_k}"
                )));
            }
        }
        if let Some(top_p) = self.top_p {
            if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
                return Err(invalid(format!(
                    "{layer}.top_p must be between 0 and 1, got {top_p}"
                )));
            }
        }
        if let Some(min_p) = self.min_p {
            if !min_p.is_finite() || min_p < 0.0 {
                return Err(invalid(format!(
                    "{layer}.min_p must be finite and at least 0, got {min_p}"
                )));
            }
        }
        if let Some(repetition_penalty) = self.repetition_penalty {
            if !repetition_penalty.is_finite() || repetition_penalty <= 0.0 {
                return Err(invalid(format!(
                    "{layer}.repetition_penalty must be finite and above 0, got {repetition_penalty}"
                )));
            }
        }
        if let Some(presence_penalty) = self.presence_penalty {
            if !presence_penalty.is_finite() {
                return Err(invalid(format!(
                    "{layer}.presence_penalty must be finite, got {presence_penalty}"
                )));
            }
        }
        if let Some(frequency_penalty) = self.frequency_penalty {
            if !frequency_penalty.is_finite() {
                return Err(invalid(format!(
                    "{layer}.frequency_penalty must be finite, got {frequency_penalty}"
                )));
            }
        }
        Ok(())
    }
}

/// Sampling values with every field present, as the sampler consumes them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Sampling temperature. `0.0` is greedy.
    pub temperature: f32,
    /// How many highest-scoring candidates survive. `0` means no limit.
    pub top_k: i32,
    /// Cumulative probability the candidate set is narrowed to.
    pub top_p: f32,
    /// Share of the most likely candidate a candidate must reach.
    pub min_p: f32,
    /// Penalty applied to tokens already in the counted history.
    pub repetition_penalty: f32,
    /// Penalty applied once to any token already in the counted history.
    pub presence_penalty: f32,
    /// Penalty applied per prior occurrence of a token.
    pub frequency_penalty: f32,
    /// How much history counts as a repeat source. Zero counts nothing,
    /// [`SUFFIX_REPETITION_ALL`] counts every token of the request, and `n`
    /// counts the most recent `n`.
    pub suffix_repetition_length: usize,
}

/// The neutral default: what stands when no layer states anything and the
/// model's own generation config is not read.
pub const NEUTRAL: SamplingParams = SamplingParams {
    temperature: 1.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
    repetition_penalty: 1.0,
    presence_penalty: 0.0,
    frequency_penalty: 0.0,
    suffix_repetition_length: SUFFIX_REPETITION_ALL,
};

/// A resolved sampling decision: the values plus the banned-token union.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingResolution {
    /// Every field filled in.
    pub params: SamplingParams,
    /// The union of the three layers by token index, sorted and deduplicated.
    /// This is a union rather than an override, so a lower layer cannot be
    /// used to un-ban a token a higher layer banned.
    pub banned_tokens: Vec<u32>,
}

impl SamplingResolution {
    /// Resolve the three layers in one step.
    ///
    /// `request` beats `startup`, `startup` beats `model`, and `model` beats
    /// the neutral default. The model layer is empty when the directory
    /// records no generation config or when the engine was told to ignore it.
    pub fn resolve(
        request: &SamplingOverrides,
        startup: &SamplingOverrides,
        model: &SamplingOverrides,
    ) -> Self {
        Self {
            params: SamplingParams {
                temperature: pick(
                    temperature_of(request, false),
                    temperature_of(startup, false),
                    temperature_of(model, true),
                )
                .unwrap_or(NEUTRAL.temperature),
                top_k: pick(request.top_k, startup.top_k, model.top_k).unwrap_or(NEUTRAL.top_k),
                top_p: pick(request.top_p, startup.top_p, model.top_p).unwrap_or(NEUTRAL.top_p),
                min_p: pick(request.min_p, startup.min_p, model.min_p).unwrap_or(NEUTRAL.min_p),
                repetition_penalty: pick(
                    request.repetition_penalty,
                    startup.repetition_penalty,
                    model.repetition_penalty,
                )
                .unwrap_or(NEUTRAL.repetition_penalty),
                presence_penalty: pick(
                    request.presence_penalty,
                    startup.presence_penalty,
                    model.presence_penalty,
                )
                .unwrap_or(NEUTRAL.presence_penalty),
                frequency_penalty: pick(
                    request.frequency_penalty,
                    startup.frequency_penalty,
                    model.frequency_penalty,
                )
                .unwrap_or(NEUTRAL.frequency_penalty),
                suffix_repetition_length: pick(
                    request.suffix_repetition_length,
                    startup.suffix_repetition_length,
                    model.suffix_repetition_length,
                )
                .unwrap_or(NEUTRAL.suffix_repetition_length),
            },
            banned_tokens: banned_tokens(request, startup),
        }
    }
}

/// The temperature a layer contributes.
///
/// `do_sample = false` is a request for greedy decoding. A layer that asks for
/// it contributes `temperature = 0.0`, and a layer that states a temperature
/// of its own keeps it, so a request temperature still overrides the model's
/// greedy mapping.
///
/// The model layer is the one exception, and deliberately so. The owning
/// spec applies `do_sample = false` at the model layer *before* the merge: it
/// sets the model's own temperature to zero even when
/// `generation_config.json` also stored a nonzero one, because a directory
/// that says "do not sample" has overridden its own recorded temperature.
/// A request still wins, because a request overrides a field and this only
/// decides what that field holds in the layer underneath.
fn temperature_of(layer: &SamplingOverrides, model_layer: bool) -> Option<f32> {
    if layer.do_sample == Some(false) {
        return Some(if model_layer {
            0.0
        } else {
            layer.temperature.unwrap_or(0.0)
        });
    }
    layer.temperature
}

/// First stated value wins, in layer order.
fn pick<T>(request: Option<T>, startup: Option<T>, model: Option<T>) -> Option<T> {
    request.or(startup).or(model)
}

/// The union of the banned-token layers.
///
/// The request and start-up layers only, because those are the only layers
/// that can state one. `generation_config.json` carries no banned list in
/// this build, so including a third layer would document a union that
/// cannot currently grow. A lower layer cannot un-ban what a higher one
/// banned: this is a union, not an override.
fn banned_tokens(request: &SamplingOverrides, startup: &SamplingOverrides) -> Vec<u32> {
    let mut union: Vec<u32> = Vec::new();
    for layer in [request, startup] {
        if let Some(tokens) = &layer.banned_tokens {
            union.extend_from_slice(tokens);
        }
    }
    union.sort_unstable();
    union.dedup();
    union
}

/// Resolve the per-request RNG seed for stochastic sampling.
///
/// An explicit `Some(seed)` is returned unchanged so seeded requests reproduce
/// identically. When `seed` is `None`, draws fresh OS-backed entropy mixed with
/// a monotonic counter so sequential requests never replay the same Gumbel
/// noise stream.
pub fn resolve_sampling_seed(seed: Option<u64>) -> u64 {
    if let Some(explicit) = seed {
        return explicit;
    }
    static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    // SplitMix64 finalizer for full-bit avalanche across adjacent counters.
    let mut z = RandomState::new()
        .hash_one(seq)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_defaults_match_the_contract() {
        assert_eq!(NEUTRAL.temperature, 1.0);
        assert_eq!(NEUTRAL.top_k, 0);
        assert_eq!(NEUTRAL.top_p, 1.0);
        assert_eq!(NEUTRAL.min_p, 0.0);
        assert_eq!(NEUTRAL.repetition_penalty, 1.0);
        assert_eq!(NEUTRAL.presence_penalty, 0.0);
        assert_eq!(NEUTRAL.frequency_penalty, 0.0);
    }

    #[test]
    fn empty_layers_resolve_to_the_neutral_default() {
        let empty = SamplingOverrides::default();
        let resolved = SamplingResolution::resolve(&empty, &empty, &empty);
        assert_eq!(resolved.params, NEUTRAL);
        assert!(resolved.banned_tokens.is_empty());
    }

    #[test]
    fn every_field_precedence_is_request_then_startup_then_model() {
        let model = SamplingOverrides {
            temperature: Some(0.1),
            top_k: Some(1),
            top_p: Some(0.11),
            min_p: Some(0.12),
            repetition_penalty: Some(1.3),
            presence_penalty: Some(0.4),
            frequency_penalty: Some(0.5),
            suffix_repetition_length: Some(3),
            ..Default::default()
        };
        let startup = SamplingOverrides {
            temperature: Some(0.2),
            top_k: Some(2),
            top_p: Some(0.22),
            min_p: Some(0.23),
            repetition_penalty: Some(1.4),
            presence_penalty: Some(0.6),
            frequency_penalty: Some(0.7),
            suffix_repetition_length: Some(8),
            ..Default::default()
        };
        let request = SamplingOverrides {
            temperature: Some(0.3),
            top_k: Some(3),
            top_p: Some(0.33),
            min_p: Some(0.34),
            repetition_penalty: Some(1.5),
            presence_penalty: Some(0.8),
            frequency_penalty: Some(0.9),
            suffix_repetition_length: Some(13),
            ..Default::default()
        };

        let all = SamplingResolution::resolve(&request, &startup, &model);
        assert_eq!(all.params.temperature, 0.3);
        assert_eq!(all.params.top_k, 3);
        assert_eq!(all.params.top_p, 0.33);
        assert_eq!(all.params.min_p, 0.34);
        assert_eq!(all.params.repetition_penalty, 1.5);
        assert_eq!(all.params.presence_penalty, 0.8);
        assert_eq!(all.params.frequency_penalty, 0.9);
        assert_eq!(all.params.suffix_repetition_length, 13);

        let two_layers =
            SamplingResolution::resolve(&SamplingOverrides::default(), &startup, &model);
        assert_eq!(two_layers.params.temperature, 0.2);
        assert_eq!(two_layers.params.top_k, 2);
        assert_eq!(two_layers.params.suffix_repetition_length, 8);

        let one_layer = SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &SamplingOverrides::default(),
            &model,
        );
        assert_eq!(one_layer.params.temperature, 0.1);
        assert_eq!(one_layer.params.top_k, 1);
        assert_eq!(one_layer.params.suffix_repetition_length, 3);
    }

    #[test]
    fn a_single_field_does_not_drag_the_other_layers_with_it() {
        let request = SamplingOverrides {
            temperature: Some(0.9),
            ..Default::default()
        };
        let startup = SamplingOverrides {
            top_k: Some(40),
            ..Default::default()
        };
        let model = SamplingOverrides {
            top_p: Some(0.8),
            ..Default::default()
        };
        let resolved = SamplingResolution::resolve(&request, &startup, &model);
        assert_eq!(resolved.params.temperature, 0.9);
        assert_eq!(resolved.params.top_k, 40);
        assert_eq!(resolved.params.top_p, 0.8);
        assert_eq!(resolved.params.min_p, NEUTRAL.min_p);
    }

    #[test]
    fn model_do_sample_false_beats_the_models_own_stored_temperature() {
        // The spec applies do_sample = false at the model layer before the
        // merge. A directory that says "do not sample" has overridden its own
        // recorded temperature, so the stored value does not survive.
        let model = SamplingOverrides {
            do_sample: Some(false),
            temperature: Some(0.9),
            ..Default::default()
        };
        let resolved = SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &SamplingOverrides::default(),
            &model,
        );
        assert_eq!(resolved.params.temperature, 0.0);
    }

    #[test]
    fn a_request_temperature_still_wins_over_the_model_greedy_mapping() {
        // A request overrides a field. Forcing the model layer to zero decides
        // what that field holds underneath, not what the request may say.
        let model = SamplingOverrides {
            do_sample: Some(false),
            temperature: Some(0.9),
            ..Default::default()
        };
        let request = SamplingOverrides {
            temperature: Some(0.7),
            ..Default::default()
        };
        let resolved = SamplingResolution::resolve(&request, &SamplingOverrides::default(), &model);
        assert_eq!(resolved.params.temperature, 0.7);
    }

    #[test]
    fn a_startup_temperature_overrides_the_model_greedy_mapping_too() {
        let model = SamplingOverrides {
            do_sample: Some(false),
            temperature: Some(0.9),
            ..Default::default()
        };
        let startup = SamplingOverrides {
            temperature: Some(0.3),
            ..Default::default()
        };
        let resolved = SamplingResolution::resolve(&SamplingOverrides::default(), &startup, &model);
        assert_eq!(resolved.params.temperature, 0.3);
    }

    #[test]
    fn model_do_sample_true_keeps_its_stored_temperature() {
        let model = SamplingOverrides {
            do_sample: Some(true),
            temperature: Some(0.6),
            ..Default::default()
        };
        let resolved = SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &SamplingOverrides::default(),
            &model,
        );
        assert_eq!(resolved.params.temperature, 0.6);
    }

    #[test]
    fn a_banned_index_outside_the_vocabulary_is_refused() {
        let overrides = SamplingOverrides {
            banned_tokens: Some(vec![1, 999_999]),
            ..Default::default()
        };
        let error = overrides
            .validate_banned("GenerationRequest.sampling", 151_936)
            .expect_err("an out of range index must be refused");
        let message = error.to_string();
        assert!(message.contains("999999"), "got {message:?}");
        assert!(
            message.contains("151936"),
            "the vocabulary is named: {message:?}"
        );
    }

    #[test]
    fn the_last_valid_index_is_still_accepted() {
        // Off by one either way is the bug this guards.
        let overrides = SamplingOverrides {
            banned_tokens: Some(vec![0, 151_935]),
            ..Default::default()
        };
        assert!(overrides
            .validate_banned("GenerationRequest.sampling", 151_936)
            .is_ok());

        let past_the_end = SamplingOverrides {
            banned_tokens: Some(vec![151_936]),
            ..Default::default()
        };
        assert!(past_the_end
            .validate_banned("GenerationRequest.sampling", 151_936)
            .is_err());
    }

    #[test]
    fn a_layer_that_bans_nothing_needs_no_vocabulary() {
        assert!(SamplingOverrides::default()
            .validate_banned("EngineConfig.overrides", 0)
            .is_ok());
    }

    #[test]
    fn model_do_sample_false_becomes_zero_temperature() {
        let model = SamplingOverrides {
            do_sample: Some(false),
            ..Default::default()
        };
        let resolved = SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &SamplingOverrides::default(),
            &model,
        );
        assert_eq!(resolved.params.temperature, 0.0);
    }

    #[test]
    fn request_temperature_overrides_the_model_greedy_mapping() {
        let model = SamplingOverrides {
            do_sample: Some(false),
            ..Default::default()
        };
        let request = SamplingOverrides {
            temperature: Some(0.7),
            ..Default::default()
        };
        let resolved = SamplingResolution::resolve(&request, &SamplingOverrides::default(), &model);
        assert_eq!(resolved.params.temperature, 0.7);
    }

    #[test]
    fn a_layers_own_temperature_beats_its_own_do_sample_false() {
        let request = SamplingOverrides {
            do_sample: Some(false),
            temperature: Some(0.5),
            ..Default::default()
        };
        let resolved = SamplingResolution::resolve(
            &request,
            &SamplingOverrides::default(),
            &SamplingOverrides::default(),
        );
        assert_eq!(resolved.params.temperature, 0.5);
    }

    #[test]
    fn banned_tokens_are_the_union_of_the_request_and_startup_layers() {
        let request = SamplingOverrides {
            banned_tokens: Some(vec![7, 9]),
            ..Default::default()
        };
        let startup = SamplingOverrides {
            banned_tokens: Some(vec![3, 9]),
            ..Default::default()
        };
        // The model layer is a third argument and contributes nothing: a
        // generation config states no banned list in this build.
        let model = SamplingOverrides {
            banned_tokens: Some(vec![1]),
            ..Default::default()
        };
        let resolved = SamplingResolution::resolve(&request, &startup, &model);
        assert_eq!(resolved.banned_tokens, vec![3, 7, 9]);
    }

    #[test]
    fn a_layer_that_states_nothing_bans_nothing() {
        let resolved = SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &SamplingOverrides::default(),
            &SamplingOverrides::default(),
        );
        assert!(resolved.banned_tokens.is_empty());
    }

    #[test]
    fn the_suffix_default_counts_the_whole_history() {
        let resolved = SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &SamplingOverrides::default(),
            &SamplingOverrides::default(),
        );
        assert_eq!(
            resolved.params.suffix_repetition_length,
            SUFFIX_REPETITION_ALL
        );
    }

    #[test]
    fn an_explicit_suffix_length_survives_resolution() {
        for stated in [0usize, 1, 64] {
            let request = SamplingOverrides {
                suffix_repetition_length: Some(stated),
                ..Default::default()
            };
            let resolved = SamplingResolution::resolve(
                &request,
                &SamplingOverrides::default(),
                &SamplingOverrides::default(),
            );
            assert_eq!(resolved.params.suffix_repetition_length, stated);
        }
    }

    #[test]
    fn out_of_range_values_are_rejected_with_the_field_named() {
        let bad = [
            SamplingOverrides {
                temperature: Some(-0.1),
                ..Default::default()
            },
            SamplingOverrides {
                temperature: Some(f32::NAN),
                ..Default::default()
            },
            SamplingOverrides {
                top_k: Some(-1),
                ..Default::default()
            },
            SamplingOverrides {
                top_p: Some(1.5),
                ..Default::default()
            },
            SamplingOverrides {
                min_p: Some(-0.5),
                ..Default::default()
            },
            SamplingOverrides {
                repetition_penalty: Some(0.0),
                ..Default::default()
            },
            SamplingOverrides {
                presence_penalty: Some(f32::INFINITY),
                ..Default::default()
            },
            SamplingOverrides {
                frequency_penalty: Some(f32::NEG_INFINITY),
                ..Default::default()
            },
        ];
        for overrides in bad {
            let error = overrides
                .validate("GenerationRequest.sampling")
                .expect_err("an out of range value must be rejected");
            let message = error.to_string();
            assert!(
                message.starts_with("GenerationRequest.sampling."),
                "the message must name the layer and field, got {message:?}"
            );
        }
    }

    #[test]
    fn in_range_values_are_accepted() {
        let fine = SamplingOverrides {
            temperature: Some(0.0),
            top_k: Some(0),
            top_p: Some(0.0),
            min_p: Some(0.0),
            repetition_penalty: Some(1.0),
            presence_penalty: Some(-2.0),
            frequency_penalty: Some(2.0),
            ..Default::default()
        };
        assert!(fine.validate("EngineConfig.overrides").is_ok());
    }

    #[test]
    fn overrides_round_trip_through_json() {
        let overrides = SamplingOverrides {
            temperature: Some(0.7),
            top_k: Some(40),
            banned_tokens: Some(vec![1, 2]),
            do_sample: Some(false),
            ..Default::default()
        };
        let text = serde_json::to_string(&overrides).expect("serialise");
        let parsed: SamplingOverrides = serde_json::from_str(&text).expect("deserialise");
        assert_eq!(parsed, overrides);
    }

    #[test]
    fn an_empty_json_object_decodes_to_no_overrides() {
        let parsed: SamplingOverrides = serde_json::from_str("{}").expect("deserialise");
        assert_eq!(parsed, SamplingOverrides::default());
    }

    #[test]
    fn resolve_sampling_seed_preserves_explicit_and_varies_absent() {
        assert_eq!(resolve_sampling_seed(Some(0)), 0);
        assert_eq!(resolve_sampling_seed(Some(42)), 42);
        assert_eq!(resolve_sampling_seed(Some(u64::MAX)), u64::MAX);

        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..64 {
            seen.insert(resolve_sampling_seed(None));
        }
        assert_eq!(
            seen.len(),
            64,
            "absent request seeds must not collapse to a constant"
        );
    }
}
