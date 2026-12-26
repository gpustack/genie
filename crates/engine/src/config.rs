//! Startup configuration.
//!
//! There is deliberately no `Default`: a caller states `context` and
//! `queue_capacity` on purpose, because both change what the engine admits
//! and a quiet default would hide that choice from `/v1/models`.

use crate::error::{EngineError, GenerationError};
use crate::prefix_cache::PrefixCacheConfig;
use crate::sampling::SamplingOverrides;
pub use inkling2::ExpertResidencyPolicy;
use metal::kv_pool::KvFormat;
pub use qwen3_5::CachedStateFormat;

/// Default maximum number of images admitted per request (`16`), matching
/// [`vision::limits::MAX_IMAGES`].
pub const DEFAULT_MAX_IMAGES: usize = vision::limits::MAX_IMAGES as usize;

/// Acceptance policy for Clover (`clover_moe`) self-speculative verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloverAcceptanceMode {
    /// Entropy-gated acceptance (`p(d) >= min(0.9, 0.6 * exp(-H))`, Clover default).
    Entropy,
    /// Lossless exact acceptance (`d == argmax p` for greedy, rejection sampling for `T > 0`).
    Exact,
}

impl CloverAcceptanceMode {
    /// Canonical lowercase label for logs and configuration.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Entropy => "entropy",
            Self::Exact => "exact",
        }
    }
}

/// Additional startup options passed to [`Engine::open_with_options`](crate::Engine::open_with_options)
/// without modifying existing [`EngineConfig`] struct literals.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct EngineOpenOptions {
    /// Storage format for cached prefix Gated DeltaNet recurrent states
    /// (`exact` default, or `int8` compressed snapshots).
    pub cached_state_format: CachedStateFormat,
    /// Disable all automatic speculative decoding (including embedded `mtp.*`
    /// and Clover self-speculation) when `--no-speculative` was passed.
    pub disable_speculative: bool,
    /// Routed MoE expert UMA residency policy (`Auto` default, `ForceResident`,
    /// or `CappedBytes`).
    pub expert_residency: ExpertResidencyPolicy,
    /// Optional byte ceiling for [`ExpertResidencyPolicy::Auto`] expert pool
    /// expansion (used for multi-model co-residency caps; ignored under
    /// `ForceResident` and `CappedBytes`).
    pub auto_expert_pool_cap_bytes: Option<usize>,
    /// When `true`, a failure to open `prefix_cache.cold_dir` (for example,
    /// because another running instance already holds the default directory
    /// lock or the directory is unwritable) logs a warning and falls back to
    /// hot-only prefix caching instead of aborting startup.
    pub cold_dir_optional: bool,
    /// Disable asynchronous CPU/GPU/ANE pipeline scheduling (`--no-async-schedule` /
    /// `GENIE_NO_ASYNC_SCHEDULE=1`) and fall back to strict synchronous
    /// step-by-step execution (disabling 1-step GPU lookahead and background
    /// checkpoint overlap).
    pub disable_async_schedule: bool,
    /// When `true`, requests that explicitly set `ignore_eos = true` mask model
    /// EOS token logits to `-inf` coherently across target sampling, speculative
    /// draft selection, and suffix lookup (`--mask-eos-on-ignore-eos` /
    /// `GENIE_MASK_EOS_ON_IGNORE_EOS=1`), matching Splash
    /// `SamplingPolicy::excludesStopTokens`. Requests with `ignore_eos = false`
    /// are unaffected.
    pub mask_eos_on_ignore_eos: bool,
    /// Optional upper bound on draft proposals verified per self-speculative
    /// or native MTP/lookup round (`--speculative-max-proposals <N>`).
    pub speculative_max_proposals: Option<usize>,
    /// Optional suffix-lookup window (`--speculative-lookup-window <N>`, or
    /// `Some(0)` for `--no-speculative-lookup`) when running native lookup-only
    /// speculation without an external drafter checkpoint.
    pub speculative_lookup_window: Option<usize>,
    /// Optional override for Clover self-speculative acceptance mode
    /// (beats `GENIE_CLOVER_ACCEPTANCE`).
    pub clover_acceptance: Option<CloverAcceptanceMode>,
    /// Optional override for Clover verifier routed experts per token
    /// (beats `GENIE_CLOVER_VERIFY_EXPERTS`).
    pub clover_verify_experts: Option<usize>,
    /// Optional override enabling/disabling Clover response-only penalties and
    /// linear ramps (beats `GENIE_CLOVER_PENALTIES`).
    pub clover_penalties: Option<bool>,
}

impl EngineOpenOptions {
    /// Return a copy configured with `format`.
    pub fn with_cached_state_format(mut self, format: CachedStateFormat) -> Self {
        self.cached_state_format = format;
        self
    }

    /// Return a copy configured with `disable_speculative`.
    pub fn with_disable_speculative(mut self, disable: bool) -> Self {
        self.disable_speculative = disable;
        self
    }

    /// Return a copy configured with `policy`.
    pub fn with_expert_residency(mut self, policy: ExpertResidencyPolicy) -> Self {
        self.expert_residency = policy;
        self
    }

    /// Return a copy configured with `cap_bytes` as the upper bound for
    /// [`ExpertResidencyPolicy::Auto`] expert pool expansion.
    pub fn with_auto_expert_pool_cap_bytes(mut self, cap_bytes: Option<usize>) -> Self {
        self.auto_expert_pool_cap_bytes = cap_bytes;
        self
    }

    /// Return a copy configured with `optional` cold-tier fallback.
    pub fn with_cold_dir_optional(mut self, optional: bool) -> Self {
        self.cold_dir_optional = optional;
        self
    }

    /// Return a copy configured with `disable_async_schedule`.
    pub fn with_disable_async_schedule(mut self, disable: bool) -> Self {
        self.disable_async_schedule = disable;
        self
    }

    /// Return a copy configured with `mask_eos_on_ignore_eos`.
    pub fn with_mask_eos_on_ignore_eos(mut self, mask: bool) -> Self {
        self.mask_eos_on_ignore_eos = mask;
        self
    }

    /// Return a copy configured with `speculative_max_proposals`.
    pub fn with_speculative_max_proposals(mut self, max_proposals: Option<usize>) -> Self {
        self.speculative_max_proposals = max_proposals;
        self
    }

    /// Return a copy configured with `speculative_lookup_window`.
    pub fn with_speculative_lookup_window(mut self, lookup_window: Option<usize>) -> Self {
        self.speculative_lookup_window = lookup_window;
        self
    }

    /// Return a copy configured with `clover_acceptance`.
    pub fn with_clover_acceptance(mut self, mode: CloverAcceptanceMode) -> Self {
        self.clover_acceptance = Some(mode);
        self
    }

    /// Return a copy configured with `clover_verify_experts`.
    pub fn with_clover_verify_experts(mut self, experts: usize) -> Self {
        self.clover_verify_experts = Some(experts);
        self
    }

    /// Return a copy configured with `clover_penalties`.
    pub fn with_clover_penalties(mut self, enabled: bool) -> Self {
        self.clover_penalties = Some(enabled);
        self
    }
}

/// Requested MLP for ordinary target-only text decoding.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum DecodeMlp {
    /// Use the existing projection and activation kernels.
    Standard,
    /// Request the two-dispatch suffix on eligible Apple8 targets.
    #[default]
    Apple8,
}

impl DecodeMlp {
    /// Whether the Apple8 fused single-token decode MLP should be prepared for
    /// this target model.
    ///
    /// Safe even when a drafter is configured: `apple8_mlp` only runs inside
    /// single-row `Model::forward_text_decode` when hidden-state capture is
    /// unarmed (`self.capture.is_none()`), leaving all speculative verify blocks
    /// (`rows > 1`), captured single-row steps, and batched forwards untouched.
    pub(crate) fn for_target(self, _drafter_configured: bool) -> bool {
        self == Self::Apple8
    }
}

/// How one engine is opened.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// How many tokens the key-value and gated-delta caches hold.
    pub context: usize,
    /// How many requests may wait for the execution thread. A submission
    /// past this is refused with [`EngineError::QueueFull`], not queued.
    pub queue_capacity: usize,
    /// Maximum number of active and prefilling requests executed concurrently
    /// (`>= 1`, factory default [`GROUP_LIMIT`](crate::engine::GROUP_LIMIT) = 8).
    pub max_concurrency: usize,
    /// When true the model's `generation_config.json` is not read at all and
    /// the neutral defaults stand.
    pub ignore_model_generation_config: bool,
    /// Server-level values. A request beats these; these beat the model.
    pub overrides: SamplingOverrides,
    /// The hot prefix cache's own settings, or `None` to run without one.
    ///
    /// There is no default. `None` means the engine behaves exactly as it did
    /// before the cache existed and never enters the cache crate at all; `Some`
    /// means a caller has stated every number the cache runs on.
    pub prefix_cache: Option<PrefixCacheConfig>,
    /// Speculative decoding's settings, or `None` to run without it.
    ///
    /// `None` is the feature's own default and is the common path: no drafter
    /// checkpoint is opened, no drafter weight is uploaded, no drafter memory is
    /// allocated and no drafter kernel is dispatched. `Some` means a caller has
    /// stated every number the loop runs on, including which mode it wants.
    pub speculative: Option<SpeculativeConfig>,
    /// Disable the startup-selected Neural Engine prefill lane (`--no-ane-accelerate`).
    ///
    /// By default (`false`), startup hardware routing freezes prefill
    /// acceleration once from the GPU family: `Apple9` (M3/M4) enables the ANE
    /// lane (retiring to pure GPU on any build, verify, or runtime failure),
    /// while `Apple7`/`Apple8` and `Apple10+` stay on pure GPU.
    pub disable_ane_accelerate: bool,
    /// Full-attention KV cache storage precision (`bf16` default, `int8`, or `fp32`).
    ///
    /// Gated DeltaNet recurrent and convolution states remain in `fp32`
    /// regardless of this setting.
    pub kv_format: KvFormat,
    /// Intermediate prefill activation precision (`bf16` default, `int8`, `auto`, or `fp32`).
    ///
    /// Residual stream (`x`), RMSNorm reductions, and Gated DeltaNet states
    /// always remain in `fp32`.
    pub activation_format: metal::nn::ActivationFormat,
    /// Explicit byte ceiling for the unified Metal KV physical page pool, or
    /// `None` to auto-size the pool for active concurrency and the hot prefix
    /// cache budget.
    pub kv_pool_bytes: Option<u64>,
    /// Keep large resident GPU allocations wired across idle gaps between
    /// requests via a 250 ms 1-thread Metal heartbeat.
    ///
    /// Enabled by default in `genie serve` (disabled via `--no-gpu-keepalive`
    /// or `GENIE_NO_GPU_KEEPALIVE=1`); `false` for one-shot CLI runs and tests.
    pub gpu_keepalive: bool,
    /// Maximum number of images admitted in one request (`>= 1`, default
    /// [`DEFAULT_MAX_IMAGES`] = 16). Synchronized with [`vision::RequestLimits`]
    /// and `server::Limits::max_images`.
    pub max_images: usize,
    /// Optional additional GGUF shard paths passed alongside the primary model
    /// path (for example, an explicit `--ple` / `--gguf-shard` Engram file).
    ///
    /// Placed additively on [`EngineConfig`] rather than [`EngineOpenOptions`]
    /// so [`EngineOpenOptions`] stays strictly `Copy`.
    pub extra_gguf_shards: Vec<std::path::PathBuf>,
    /// Optional explicit local `mmproj` GGUF path (`--mmproj <path>` /
    /// `GENIE_MMPROJ`) for vision-capable GGUF models.
    ///
    /// Placed additively on [`EngineConfig`] rather than [`EngineOpenOptions`]
    /// so [`EngineOpenOptions`] stays strictly `Copy`.
    pub mmproj_path: Option<std::path::PathBuf>,
    /// Disable vision auto-discovery and encoder loading (`--no-vision` /
    /// `GENIE_NO_VISION`), preserving zero vision UMA allocation.
    pub disable_vision: bool,
}

/// How one engine's speculative decoding is configured.
///
/// This is a startup value rather than a request one: the drafter's weights are
/// loaded once for the engine's life and every request that speculates shares
/// them. A per-request switch would be a request value; this is not one.
#[derive(Debug, Clone)]
pub struct SpeculativeConfig {
    /// The drafter checkpoint's directory.
    pub drafter: std::path::PathBuf,
    /// Whether to speculate, and who decides.
    pub enablement: spec::Enablement,
    /// The prompt-lookup fallback's window.
    pub lookup: spec::LookupWindow,
    /// Trailing token window indexed by the online Suffix Automaton (`LookupIndex`)
    /// for variable-length suffix lookup alongside the neural drafter.
    ///
    /// Defaults to [`spec::DEFAULT_LOOKUP_WINDOW_TOKENS`] (`131_072` / `128K` tokens).
    /// Setting `0` completely disables suffix lookup with zero SAM allocation.
    pub suffix_lookup_window: usize,
    /// How many proposals a walk must yield before its block is kept at all.
    pub min_proposals: usize,
    /// Optional upper bound on proposals verified per speculative round.
    ///
    /// Clamped to the drafter's `block_size - 1` when larger than the
    /// checkpoint's trained block size; `None` uses the full `block_size - 1`.
    pub max_proposals: Option<usize>,
    /// The confidence below which a gated walk stops early.
    pub confidence_threshold: Option<f32>,
    /// The memory the drafter has to fit in, in bytes, or `None` for no bound.
    ///
    /// This is checked against the ledger's own per-tensor payload bytes rather
    /// than an estimate from a parameter count, because a parameter count says
    /// nothing about how many bytes a checkpoint occupies once quantized the way
    /// it is stored.
    pub memory_budget_bytes: Option<usize>,
    /// When `true` (auto-discovered `<model>/speculator/`), any open/validation
    /// error logs a warning and falls back to baseline decode instead of
    /// failing server startup. Explicit `--speculative <dir>` leaves this
    /// `false` so typos fail fast.
    pub fail_open: bool,
}

impl SpeculativeConfig {
    /// A configuration that runs the drafter with the given knobs.
    pub fn new(drafter: impl Into<std::path::PathBuf>) -> Self {
        Self {
            drafter: drafter.into(),
            enablement: spec::Enablement::Disabled,
            lookup: spec::LookupWindow::default(),
            suffix_lookup_window: spec::DEFAULT_LOOKUP_WINDOW_TOKENS,
            min_proposals: 1,
            max_proposals: None,
            confidence_threshold: None,
            memory_budget_bytes: None,
            fail_open: false,
        }
    }

    /// Whether the engine may load the drafter's weights at startup.
    ///
    /// A policy that has not decided yet does not: loading a 1.4 GB checkpoint
    /// for a policy that may never enable itself is the cost the disabled path
    /// exists to avoid.
    ///
    /// **This only opens the door.** `Forced` opens the weights; `Automatic`
    /// returns `false` here, so the resident builds the enabler and lets the
    /// policy load on the round that first satisfies it. See
    /// [`SpeculativeConfig::loads_drafter_on_decision`].
    pub fn loads_drafter(&self) -> bool {
        self.enablement == spec::Enablement::Forced
    }

    /// The lookup window's back-search depth, in tokens.
    pub fn lookup_window(&self) -> usize {
        self.lookup.window
    }

    /// The online Suffix Automaton's trailing token window (`0` disables suffix lookup).
    pub fn suffix_lookup_window(&self) -> usize {
        self.suffix_lookup_window
    }

    /// The memory budget, as a plain option the policy can be built from.
    pub fn memory_budget_bytes(&self) -> Option<usize> {
        self.memory_budget_bytes
    }

    /// Whether the policy may still turn the drafter on inside this session.
    ///
    /// `Automatic` is the only enablement that can: `Forced` already loaded the
    /// weights through [`Self::loads_drafter`], and `Disabled` is off.
    pub fn loads_drafter_on_decision(&self) -> bool {
        self.enablement == spec::Enablement::Automatic
    }
}

impl EngineConfig {
    /// Return a copy configured with additional GGUF shard paths (such as an
    /// explicit external PLE/Engram shard).
    pub fn with_extra_gguf_shards(mut self, shards: Vec<std::path::PathBuf>) -> Self {
        self.extra_gguf_shards = shards;
        self
    }

    /// Return a copy configured with an explicit local `mmproj` GGUF path.
    pub fn with_mmproj_path(mut self, path: Option<std::path::PathBuf>) -> Self {
        self.mmproj_path = path;
        self
    }

    /// Return a copy configured with `disable_vision`.
    pub fn with_disable_vision(mut self, disable: bool) -> Self {
        self.disable_vision = disable;
        self
    }

    /// Reject a configuration the engine cannot honour. Reported at open
    /// time, because a bad startup value is a server fault rather than a bad
    /// request.
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.context == 0 {
            return Err(EngineError::InvalidConfig(
                "EngineConfig.context must be at least 1".to_string(),
            ));
        }
        if self.queue_capacity == 0 {
            return Err(EngineError::InvalidConfig(
                "EngineConfig.queue_capacity must be at least 1".to_string(),
            ));
        }
        if self.max_concurrency == 0 {
            return Err(EngineError::InvalidConfig(
                "EngineConfig.max_concurrency must be at least 1".to_string(),
            ));
        }
        if let Some(prefix) = &self.prefix_cache {
            if prefix.salt.is_empty() {
                return Err(EngineError::InvalidConfig(
                    "EngineConfig.prefix_cache.salt must not be empty".to_string(),
                ));
            }
            if prefix.page_size == 0 {
                return Err(EngineError::InvalidConfig(
                    "EngineConfig.prefix_cache.page_size must be at least 1".to_string(),
                ));
            }
            if prefix.admission_total_bytes == 0 || prefix.admission_session_bytes == 0 {
                return Err(EngineError::InvalidConfig(
                    "EngineConfig.prefix_cache admission budgets must be at least 1".to_string(),
                ));
            }
        }
        if let Some(speculative) = &self.speculative {
            if speculative.min_proposals == 0 {
                return Err(EngineError::InvalidConfig(
                    "EngineConfig.speculative.min_proposals must be at least 1".to_string(),
                ));
            }
            if let Some(maximum) = speculative.max_proposals {
                if maximum == 0 {
                    return Err(EngineError::InvalidConfig(
                        "EngineConfig.speculative.max_proposals must be at least 1".to_string(),
                    ));
                }
                if maximum < speculative.min_proposals {
                    return Err(EngineError::InvalidConfig(
                        "EngineConfig.speculative.max_proposals must be at least min_proposals"
                            .to_string(),
                    ));
                }
            }
        }
        if self.kv_pool_bytes == Some(0) {
            return Err(EngineError::InvalidConfig(
                "EngineConfig.kv_pool_bytes must be at least 1".to_string(),
            ));
        }
        if self.max_images == 0 {
            return Err(EngineError::InvalidConfig(
                "EngineConfig.max_images must be at least 1".to_string(),
            ));
        }
        for (index, shard) in self.extra_gguf_shards.iter().enumerate() {
            if shard.as_os_str().is_empty() {
                return Err(EngineError::InvalidConfig(format!(
                    "EngineConfig.extra_gguf_shards[{index}] must not be empty"
                )));
            }
        }
        self.validate_vision_config()?;
        self.overrides
            .validate("EngineConfig.overrides")
            .map_err(|error: GenerationError| EngineError::InvalidConfig(error.to_string()))
    }

    /// Validate `--mmproj` / `--no-vision` mutual exclusion and non-empty path.
    pub(crate) fn validate_vision_config(&self) -> Result<(), EngineError> {
        if self.disable_vision && self.mmproj_path.is_some() {
            return Err(EngineError::InvalidConfig(
                "cannot specify both --mmproj and --no-vision".to_string(),
            ));
        }
        if let Some(mmproj) = &self.mmproj_path {
            if mmproj.as_os_str().is_empty() {
                return Err(EngineError::InvalidConfig(
                    "EngineConfig.mmproj_path must not be empty".to_string(),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> EngineConfig {
        EngineConfig {
            context: 4096,
            queue_capacity: 8,
            max_concurrency: crate::engine::GROUP_LIMIT,
            ignore_model_generation_config: false,
            overrides: SamplingOverrides::default(),
            prefix_cache: None,
            speculative: None,
            disable_ane_accelerate: false,
            kv_format: KvFormat::Bf16,
            activation_format: metal::nn::ActivationFormat::default(),
            kv_pool_bytes: None,
            gpu_keepalive: false,
            max_images: DEFAULT_MAX_IMAGES,
            extra_gguf_shards: Vec::new(),
            mmproj_path: None,
            disable_vision: false,
        }
    }

    #[test]
    fn mmproj_path_and_disable_vision_validation_rejects_conflicts_and_empty_path() {
        let valid_mmproj =
            config().with_mmproj_path(Some(std::path::PathBuf::from("mmproj-bf16.gguf")));
        assert!(valid_mmproj.validate().is_ok());

        let valid_disabled = config().with_disable_vision(true);
        assert!(valid_disabled.validate().is_ok());

        let conflict = config()
            .with_mmproj_path(Some(std::path::PathBuf::from("mmproj-bf16.gguf")))
            .with_disable_vision(true);
        let err = conflict
            .validate()
            .expect_err("mmproj_path + disable_vision must fail validation");
        assert!(
            err.to_string().contains("--mmproj") && err.to_string().contains("--no-vision"),
            "got {err}"
        );

        let empty_mmproj = config().with_mmproj_path(Some(std::path::PathBuf::new()));
        let err = empty_mmproj
            .validate()
            .expect_err("empty mmproj_path must fail validation");
        assert!(
            err.to_string().contains("EngineConfig.mmproj_path"),
            "got {err}"
        );
    }

    #[test]
    fn engine_open_options_remains_copy_and_extra_gguf_shards_validates() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<EngineOpenOptions>();

        let cfg = config().with_extra_gguf_shards(vec![std::path::PathBuf::from("engram.gguf")]);
        assert!(cfg.validate().is_ok());
        assert_eq!(
            cfg.extra_gguf_shards,
            vec![std::path::PathBuf::from("engram.gguf")]
        );

        let empty_shard = config().with_extra_gguf_shards(vec![std::path::PathBuf::new()]);
        let err = empty_shard
            .validate()
            .expect_err("empty extra_gguf_shards path must fail validation");
        assert!(
            err.to_string().contains("EngineConfig.extra_gguf_shards"),
            "got {err}"
        );
    }

    #[test]
    fn zero_max_images_is_rejected_and_raised_value_validates() {
        let zero = EngineConfig {
            max_images: 0,
            ..config()
        }
        .validate()
        .expect_err("zero max_images");
        assert!(
            zero.to_string().contains("EngineConfig.max_images"),
            "got {zero:?}"
        );
        assert!(EngineConfig {
            max_images: 32,
            ..config()
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn a_sane_configuration_validates() {
        assert!(config().validate().is_ok());
        assert!(EngineConfig {
            max_concurrency: 1,
            ..config()
        }
        .validate()
        .is_ok());
    }

    #[test]
    fn out_of_range_max_concurrency_is_rejected_with_the_field_named() {
        let zero = EngineConfig {
            max_concurrency: 0,
            ..config()
        }
        .validate()
        .expect_err("zero max_concurrency");
        assert!(
            zero.to_string().contains("EngineConfig.max_concurrency"),
            "got {zero:?}"
        );
        assert!(zero.to_string().contains("at least 1"), "got {zero:?}");

        // High explicit concurrency (32, 64, ...) is accepted without an artificial cap.
        for high in [32, 64] {
            assert!(
                EngineConfig {
                    max_concurrency: high,
                    ..config()
                }
                .validate()
                .is_ok(),
                "max_concurrency={high} must validate"
            );
        }
    }

    #[test]
    fn a_zero_context_is_rejected_with_the_field_named() {
        let error = EngineConfig {
            context: 0,
            ..config()
        }
        .validate()
        .expect_err("zero context");
        let message = error.to_string();
        assert!(message.contains("EngineConfig.context"), "got {message:?}");
    }

    #[test]
    fn a_zero_queue_capacity_is_rejected_with_the_field_named() {
        let error = EngineConfig {
            queue_capacity: 0,
            ..config()
        }
        .validate()
        .expect_err("zero capacity");
        let message = error.to_string();
        assert!(
            message.contains("EngineConfig.queue_capacity"),
            "got {message:?}"
        );
    }

    /// The engine with no cache configured validates, and that is the whole
    /// point of `None`: an engine that never asked for the cache must not be
    /// able to fail because of it.
    #[test]
    fn an_engine_without_the_cache_validates() {
        let config = config();
        assert!(config.prefix_cache.is_none());
        assert!(config.validate().is_ok());
    }

    /// A cache that is switched on has to be switched on properly. Every number
    /// it runs on is stated by the caller, and a zero or empty one is refused at
    /// open time rather than at the first request.
    #[test]
    fn a_configured_cache_refuses_a_zero_page_size_or_empty_salt() {
        let cache = crate::prefix_cache::PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 1 << 30,
            ttl_ms: 300_000,
            admission_total_bytes: 1 << 31,
            admission_session_bytes: 1 << 31,
            salt: "genie".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };

        let zero_page = EngineConfig {
            prefix_cache: Some(crate::prefix_cache::PrefixCacheConfig {
                page_size: 0,
                ..cache.clone()
            }),
            ..config()
        };
        assert!(
            zero_page.validate().is_err(),
            "a zero page size must be refused at open"
        );

        let empty_salt = EngineConfig {
            prefix_cache: Some(crate::prefix_cache::PrefixCacheConfig {
                salt: String::new(),
                ..cache.clone()
            }),
            ..config()
        };
        assert!(
            empty_salt.validate().is_err(),
            "an empty salt must be refused at open"
        );

        let zero_budget = EngineConfig {
            prefix_cache: Some(crate::prefix_cache::PrefixCacheConfig {
                admission_total_bytes: 0,
                ..cache
            }),
            ..config()
        };
        assert!(
            zero_budget.validate().is_err(),
            "a zero admission budget must be refused at open"
        );
    }

    #[test]
    fn bad_startup_sampling_names_the_override_layer() {
        let error = EngineConfig {
            overrides: SamplingOverrides {
                temperature: Some(-1.0),
                ..Default::default()
            },
            ..config()
        }
        .validate()
        .expect_err("bad sampling");
        let message = error.to_string();
        assert!(
            message.contains("EngineConfig.overrides.temperature"),
            "got {message:?}"
        );
    }
}

#[cfg(test)]
mod mlp_tests {
    use super::DecodeMlp;

    #[test]
    fn apple8_mlp_enabled_by_default_for_target_including_speculative_configs() {
        assert!(DecodeMlp::default().for_target(false));
        assert!(DecodeMlp::default().for_target(true));
        assert!(!DecodeMlp::Standard.for_target(false));
        assert!(!DecodeMlp::Standard.for_target(true));
        assert!(DecodeMlp::Apple8.for_target(false));
        assert!(DecodeMlp::Apple8.for_target(true));
    }

    #[test]
    fn open_options_defaults_and_builder_preserve_expert_residency_policy() {
        use super::{EngineOpenOptions, ExpertResidencyPolicy};

        let defaults = EngineOpenOptions::default();
        assert_eq!(defaults.expert_residency, ExpertResidencyPolicy::Auto);
        assert_eq!(defaults.auto_expert_pool_cap_bytes, None);

        let forced = defaults.with_expert_residency(ExpertResidencyPolicy::ForceResident);
        assert_eq!(
            forced.expert_residency,
            ExpertResidencyPolicy::ForceResident
        );

        let capped = defaults
            .with_expert_residency(ExpertResidencyPolicy::CappedBytes(4096))
            .with_auto_expert_pool_cap_bytes(Some(1 << 30));
        assert_eq!(
            capped.expert_residency,
            ExpertResidencyPolicy::CappedBytes(4096)
        );
        assert_eq!(capped.auto_expert_pool_cap_bytes, Some(1 << 30));
        assert_eq!(
            capped
                .with_auto_expert_pool_cap_bytes(None)
                .auto_expert_pool_cap_bytes,
            None
        );
    }
}
