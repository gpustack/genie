//! Resident execution thread implementation for `clover_moe`
//! (`CloverMoeModelLM`).
//!
//! Owns the uploaded [`CloverModel`], multi-lane continuous batching scheduler
//! (`c = 1..=8`, short-prompt batched prefill, bounded-overtake SRPT +
//! time-debt prefill/decode interleaving, self-speculative `width = 2..=16`
//! multi-lane draft/verify/rollback, and `AR` `width = 1` fallback),
//! per-request isolated [`CloverPenaltyState`], shared zero-copy
//! [`cache::PrefixCache`] + `NamespaceDigest`-scoped SSD
//! [`cache::cold::ColdTier`] with two-track GDN checkpoints, tokenizer,
//! Jinja chat template, thinking boundary, and macOS VM memory-pressure guard.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cache::cold::{
    ColdConfig, ColdEvent, ColdRestore, ColdTier, NamespaceDigest, RestorePoint,
    DEFAULT_QUEUE_BYTES,
};
use cache::page::{Page, PageBacking, PageRef};
use cache::restore::{GatedDelta as CacheGatedDelta, Snapshot as CacheSnapshot};
use cache::{CacheConfig, Namespace, PrefixCache as RadixPrefixCache};
use clover::{
    attach_physical_pages, capture_gdn_state, capture_physical_page, restore_gdn_state,
    CloverArLane, CloverCachedStateFormat, CloverGdnSnapshot, CloverGenerationConfig,
    CloverLayerType, CloverLoadOptions, CloverLogitMode, CloverModel, CloverModelGeometry,
    CloverMoeConfig, CloverPenaltyParams, CloverPenaltyState, CloverPrefillLane,
    CloverRuntimeOptions, CloverSession, CloverSpecConfig, CloverSpecLane, CloverStateLayout,
    CloverVerifySampling, CloverWeights, MAX_BATCH_LANES, MAX_SPEC_WIDTH,
};
use metal::kv_pool::{KvPagePool, KvPoolLayout, PhysicalPage, DEFAULT_KV_PAGE_SIZE};
use metal::nn::linear_dispatch::HardwareTier;
use metal::nn::response_verify::{
    VerifyAcceptMode, DEFAULT_VERIFY_ENTROPY_DELTA, DEFAULT_VERIFY_ENTROPY_RATIO,
};
use qwen3_5::chat::{
    RenderOptions, Role as TemplateRole, Template, ToolCall as TemplateToolCall,
    ToolChoice as TemplateToolChoice, ToolDefinition, Turn,
};
use qwen3_5::tokenizer::Tokenizer as Qwen35Tokenizer;
use qwen4::chat::Qwen4Tokenizer;

use crate::config::{
    CachedStateFormat, CloverAcceptanceMode, EngineConfig, EngineOpenOptions, ExpertResidencyPolicy,
};
use crate::engine::{ContinuousIntake, Job, PrefixAffinity, Resident};
use crate::error::{invalid, EngineError, GenerationError};
use crate::expert_hotset::{
    init_hotset_tracker_and_prewarm, load_startup_hotset_profile, maybe_save_hotset,
    ExpertHotsetTracker,
};
use crate::info::EngineInfo;
use crate::memory_guard::{
    MemoryGuard, MemoryPressureSource, ShedAction, WARN_DEFICIT_SHED_FRACTION, WARN_MAX_SHED_BYTES,
};
use crate::prefix_cache::{
    cold_record_namespace, cold_refusal_is_ordinary, cold_unix_ms, ColdCacheConfig,
    ColdCheckpointFingerprint, PrefixCacheConfig, COLD_ADOPT_POLL_INTERVAL,
};
use crate::request::{ContentPart, GenerationRequest, Role, ToolChoice};
use crate::sampling::{
    resolve_sampling_seed, SamplingOverrides, SamplingParams, SamplingResolution,
};
use crate::scheduler_policy::{
    plan_contended_prefill_chunk_rows, spec_stats_enabled, PrefillLatencyTracker,
    TimeDebtController, DEFAULT_DECODE_SHARE, LONG_KV_CONTENDED_DECODE_GAP_MS,
};
use crate::startup_log::{
    detect_weight_format, DeviceSummary, ExpertResidencySummary, ModelSummary, ModelTopology,
    PrecisionSummary, PrefillAccelerationSummary, PrefixCacheSummary, SpeculativeSummary,
    StartupEntryLog,
};
use crate::stream::{FinishReason, Outcome};
use crate::thinking::{ThinkingBoundary, ThinkingBudgetState, ThinkingStepOutcome};

/// Environment variable selecting Clover self-speculative acceptance mode (`"entropy"` or `"exact"`).
pub const CLOVER_ACCEPTANCE_ENV: &str = "GENIE_CLOVER_ACCEPTANCE";

/// Environment variable overriding Clover verifier routed experts per token (`1..=num_experts`).
pub const CLOVER_VERIFY_EXPERTS_ENV: &str = "GENIE_CLOVER_VERIFY_EXPERTS";

/// Environment variable enabling/disabling Clover response-only penalties (`"on"` or `"off"`).
pub const CLOVER_PENALTIES_ENV: &str = "GENIE_CLOVER_PENALTIES";

/// Uncontended prefill chunk size (rows) for Clover sparse MoE.
const CLOVER_PREFILL_COLD_CHUNK_ROWS: usize = 2_048;

/// Maximum per-request remaining rows eligible for multi-lane short batched prefill.
const CLOVER_SHORT_BATCH_PREFILL_MAX_ROWS: usize = 128;

/// Short-context contended decode-gap target (ms) for 256-expert sparse MoE amortization.
const CLOVER_CONTENDED_DECODE_GAP_MS: f64 = 500.0;

/// Minimum contended prefill chunk rows at short KV (`< 16K` tokens).
const CLOVER_MIN_CONTENDED_CHUNK_ROWS: usize = 512;

/// Minimum contended prefill chunk rows at long KV (`>= 16K` tokens, `4 x BM=64`).
const CLOVER_LONG_KV_MIN_CONTENDED_CHUNK_ROWS: usize = 256;

/// Long-KV contended decode-gap floor (ms), scaled dynamically to `3.0x ewma_decode_round_ms`.
const CLOVER_LONG_KV_CONTENDED_DECODE_GAP_MS: f64 = LONG_KV_CONTENDED_DECODE_GAP_MS;

/// Maximum number of times a shorter prefill may overtake an older waiting
/// prefill before anti-starvation forces FIFO service.
const MAX_PREFILL_OVERTAKES: u32 = 4;

/// Stride (in tokens) between periodic intermediate checkpoints on long prefills.
const COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS: usize = 4_096;

/// Maximum number of intermediate checkpoints planned per prefill.
const MAX_INTERMEDIATE_CHECKPOINTS: usize = 6;

/// Maximum divergent tail length for sibling conversation lineage protection.
const MAX_SIBLING_TAIL_DIVERGENCE_TOKENS: usize = 2_048;

/// Bounded wait when flushing pending `ColdTier` writes during clean shutdown.
const COLD_SHUTDOWN_FLUSH_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum cached `(prompt_fingerprint, tokens)` entries shared between LPM probe and admission.
const PROMPT_TOKEN_CACHE_CAP: usize = 32;

/// Maximum queued deferred cold-tier prefix persist keys before dropping the oldest entry.
const DEFERRED_PERSIST_CAP: usize = 256;

/// Detect whether `directory/config.json` declares a `clover_moe` checkpoint.
pub fn is_clover_directory(directory: &Path) -> bool {
    clover::is_clover_directory(directory)
}

/// Resolved Clover self-speculative and penalty serving policy.
#[derive(Debug, Clone, PartialEq)]
pub struct CloverEngineConfig {
    /// `None` when `--no-speculative` is set (runs causal AR, `width = 1`);
    /// `Some(spec)` when self-speculative decoding is enabled (`width = 2..=16`).
    pub spec: Option<CloverSpecConfig>,
    /// Whether `--speculative-max-proposals` explicitly pinned the proposal width.
    pub spec_width_pinned: bool,
    /// Whether `generation_config.json` Clover response-only penalties and linear
    /// ramps (`dllm_length_penalty`, `dllm_think_end_bias`) are enabled by default.
    pub penalties_enabled: bool,
}

impl CloverEngineConfig {
    /// Validate `GENIE_CLOVER_*` environment variable syntax without needing a
    /// loaded model config (for early CLI fail-fast before downloads).
    pub fn validate_env_syntax(env: &impl Fn(&str) -> Option<String>) -> Result<(), EngineError> {
        let _ = parse_acceptance_env(env)?;
        let _ = parse_verify_experts_env(env, None)?;
        let _ = parse_penalties_env(env)?;
        Ok(())
    }

    /// Resolve and validate Clover serving configuration from process environment
    /// and [`EngineOpenOptions`].
    pub fn resolve_from_env(
        model_cfg: &CloverMoeConfig,
        options: &EngineOpenOptions,
    ) -> Result<Self, EngineError> {
        Self::resolve_with_env(model_cfg, options, &|key| std::env::var(key).ok())
    }

    /// Resolve and validate Clover serving configuration using an injected
    /// environment reader (unit-testable without global env mutation).
    pub fn resolve_with_env(
        model_cfg: &CloverMoeConfig,
        options: &EngineOpenOptions,
        env: &impl Fn(&str) -> Option<String>,
    ) -> Result<Self, EngineError> {
        // Always parse and validate env vars up front so typos fail fast even
        // when `--no-speculative` or explicit option overrides are set.
        let env_accept = parse_acceptance_env(env)?;
        let env_verify_experts = parse_verify_experts_env(env, Some(model_cfg.num_experts))?;
        let env_penalties = parse_penalties_env(env)?;

        let penalties_enabled = options.clover_penalties.or(env_penalties).unwrap_or(true);

        if let Some(0) = options.speculative_max_proposals {
            return Err(EngineError::InvalidConfig(
                "--speculative-max-proposals must be at least 1".to_string(),
            ));
        }

        if let Some(explicit_experts) = options.clover_verify_experts {
            if explicit_experts == 0 || explicit_experts > model_cfg.num_experts {
                return Err(EngineError::InvalidConfig(format!(
                    "{CLOVER_VERIFY_EXPERTS_ENV}: value {explicit_experts} must be in 1..={}",
                    model_cfg.num_experts
                )));
            }
        }

        let spec_width_pinned = options.speculative_max_proposals.is_some();

        if options.disable_speculative {
            return Ok(Self {
                spec: None,
                spec_width_pinned,
                penalties_enabled,
            });
        }

        let max_width = MAX_SPEC_WIDTH.min(model_cfg.block_size);
        if max_width < 2 {
            return Ok(Self {
                spec: None,
                spec_width_pinned,
                penalties_enabled,
            });
        }

        let width = match options.speculative_max_proposals {
            Some(proposals) => {
                let max_proposals = max_width - 1;
                if proposals > max_proposals {
                    metal::log_warn!(
                        metal::log::LogDomain::Speculative,
                        model = clover::MODEL_TYPE,
                        "clamping --speculative-max-proposals from {proposals} to {max_proposals} (width={max_width})"
                    );
                }
                proposals.saturating_add(1).clamp(2, max_width)
            }
            None => max_width,
        };

        let accept_mode = match options.clover_acceptance.or(env_accept) {
            Some(CloverAcceptanceMode::Exact) => VerifyAcceptMode::Exact,
            Some(CloverAcceptanceMode::Entropy) | None => VerifyAcceptMode::Entropy,
        };

        let verify_top_k = options
            .clover_verify_experts
            .or(env_verify_experts)
            .unwrap_or(model_cfg.num_experts_per_tok);

        let spec = CloverSpecConfig {
            width,
            accept_mode,
            entropy_ratio: DEFAULT_VERIFY_ENTROPY_RATIO,
            entropy_delta: DEFAULT_VERIFY_ENTROPY_DELTA,
            verify_top_k,
            coreset_enabled: model_cfg.moe_block_coreset_enabled,
            coreset_top_p: model_cfg.moe_block_coreset_top_p,
        };
        spec.validate(model_cfg)
            .map_err(|err| EngineError::InvalidConfig(err.to_string()))?;

        Ok(Self {
            spec: Some(spec),
            spec_width_pinned,
            penalties_enabled,
        })
    }
}

/// Hardware tile candidate widths for Roofline concurrency selection (`AR = 1`,
/// single small-tile `_r8 = 8`, full block `_m16 = 16`).
const SPEC_CANDIDATE_WIDTHS: [usize; 2] = [8, MAX_SPEC_WIDTH];

fn expected_distinct_experts(num_experts: usize, active_per_step: f64, steps: usize) -> f64 {
    if num_experts == 0 || steps == 0 || active_per_step <= 0.0 {
        return 0.0;
    }
    let e = num_experts as f64;
    let p_miss = (1.0 - (active_per_step / e).clamp(0.0, 1.0)).powi(steps as i32);
    e * (1.0 - p_miss)
}

fn admissible_max_spec_rows(geom: &CloverModelGeometry) -> usize {
    match geom.hardware_tier {
        HardwareTier::TensorOps => {
            if geom.planar_trunk_resident {
                63
            } else {
                32
            }
        }
        HardwareTier::HalfMma | HardwareTier::BaselineMma => 32,
    }
}

fn neutral_cold_start_tau_16(width_cap: usize) -> f64 {
    0.5 * (1.0 + (width_cap.max(1) as f64))
}

fn scale_tau_from_16(tau_16: f64, width: usize) -> f64 {
    if width <= 1 {
        return 1.0;
    }
    let tau_16_clamped = tau_16.clamp(1.0, MAX_SPEC_WIDTH as f64);
    let denom = (MAX_SPEC_WIDTH - 1).max(1) as f64;
    let scaled = 1.0 + ((width - 1) as f64 / denom) * (tau_16_clamped - 1.0);
    scaled.clamp(1.0, width as f64)
}

fn estimate_bytes_per_committed_token(
    geom: &CloverModelGeometry,
    spec: &CloverSpecConfig,
    concurrency: usize,
    width: usize,
    tau_16: f64,
) -> f64 {
    let c = concurrency.max(1);
    let e = geom.num_experts.max(1);
    let b_dense = geom.dense_bytes_per_forward as f64;
    let b_exp = geom.expert_bytes_per_layer_sum as f64;
    let k_root = geom.verifier_top_k.min(e) as f64;
    if width <= 1 {
        let e_ar = expected_distinct_experts(e, k_root, c);
        return (b_dense + b_exp * e_ar) / (c as f64);
    }
    let k_ver = spec.verify_top_k.min(e) as f64;
    let p_top = if spec.coreset_enabled {
        (spec.coreset_top_p as f64).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let e_block = p_top * expected_distinct_experts(e, k_root, width - 1);
    let e_drf = expected_distinct_experts(e, e_block, c);
    let e_ver = expected_distinct_experts(e, k_ver, c * width);
    let b_round = 2.0 * b_dense + b_exp * (e_drf + e_ver);
    let tau_w = scale_tau_from_16(tau_16, width);
    b_round / ((c as f64) * tau_w)
}

/// Choose the Roofline-optimal decode width `W*(c)` in `{1, 8, 16}` (`1` = batched AR)
/// purely from model byte geometry, architectural tile ceilings, and online EWMA telemetry.
fn select_optimal_spec_width(
    geom: &CloverModelGeometry,
    concurrency: usize,
    ewma_tau_16: Option<f64>,
    spec: &CloverSpecConfig,
    width_pinned: bool,
) -> usize {
    if concurrency <= 1 || width_pinned || spec.width <= 1 {
        return spec.width.max(1);
    }
    let max_rows = admissible_max_spec_rows(geom);
    let tau_16 = ewma_tau_16.unwrap_or_else(|| neutral_cold_start_tau_16(spec.width));
    let mut best_w = 1usize;
    let mut best_cost = estimate_bytes_per_committed_token(geom, spec, concurrency, 1, tau_16);
    for &w in SPEC_CANDIDATE_WIDTHS
        .iter()
        .chain(std::iter::once(&spec.width))
    {
        if w < 2 || w > spec.width || concurrency.saturating_mul(w) > max_rows {
            continue;
        }
        let cost = estimate_bytes_per_committed_token(geom, spec, concurrency, w, tau_16);
        if cost < best_cost {
            best_cost = cost;
            best_w = w;
        }
    }
    best_w
}

fn parse_acceptance_env(
    env: &impl Fn(&str) -> Option<String>,
) -> Result<Option<CloverAcceptanceMode>, EngineError> {
    let Some(raw) = env(CLOVER_ACCEPTANCE_ENV) else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "entropy" => Ok(Some(CloverAcceptanceMode::Entropy)),
        "exact" => Ok(Some(CloverAcceptanceMode::Exact)),
        _ => Err(EngineError::InvalidConfig(format!(
            "{CLOVER_ACCEPTANCE_ENV}: unsupported value '{trimmed}' (expected 'entropy' or 'exact')"
        ))),
    }
}

fn parse_verify_experts_env(
    env: &impl Fn(&str) -> Option<String>,
    num_experts: Option<usize>,
) -> Result<Option<usize>, EngineError> {
    let Some(raw) = env(CLOVER_VERIFY_EXPERTS_ENV) else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let parsed = trimmed.parse::<usize>().map_err(|_| {
        EngineError::InvalidConfig(format!(
            "{CLOVER_VERIFY_EXPERTS_ENV}: invalid integer '{trimmed}'"
        ))
    })?;
    if parsed == 0 {
        return Err(EngineError::InvalidConfig(format!(
            "{CLOVER_VERIFY_EXPERTS_ENV}: value must be at least 1, got 0"
        )));
    }
    if let Some(max_e) = num_experts {
        if parsed > max_e {
            return Err(EngineError::InvalidConfig(format!(
                "{CLOVER_VERIFY_EXPERTS_ENV}: value {parsed} exceeds model num_experts ({max_e})"
            )));
        }
    }
    Ok(Some(parsed))
}

fn parse_penalties_env(env: &impl Fn(&str) -> Option<String>) -> Result<Option<bool>, EngineError> {
    let Some(raw) = env(CLOVER_PENALTIES_ENV) else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "on" => Ok(Some(true)),
        "off" => Ok(Some(false)),
        _ => Err(EngineError::InvalidConfig(format!(
            "{CLOVER_PENALTIES_ENV}: unsupported value '{trimmed}' (expected 'on' or 'off')"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Tokenizer wrapper (`qwen3_5::tokenizer::Tokenizer` with `Qwen4Tokenizer` fallback)
// ---------------------------------------------------------------------------

enum CloverTokenizer {
    Qwen35(Qwen35Tokenizer),
    Qwen4(Qwen4Tokenizer),
}

impl CloverTokenizer {
    fn open_dir(directory: &Path) -> Result<Self, EngineError> {
        let tok_path = directory.join("tokenizer.json");
        if tok_path.is_file() {
            let doc = std::fs::read_to_string(&tok_path).map_err(|err| {
                EngineError::Model(format!("cannot read '{}': {err}", tok_path.display()))
            })?;
            match Qwen35Tokenizer::from_json(&doc) {
                Ok(tok) => return Ok(Self::Qwen35(tok)),
                Err(primary_err) => {
                    if let Ok(tok) = Qwen4Tokenizer::open_dir(directory) {
                        return Ok(Self::Qwen4(tok));
                    }
                    return Err(EngineError::Model(format!(
                        "cannot parse '{}': {primary_err}",
                        tok_path.display()
                    )));
                }
            }
        }
        Qwen4Tokenizer::open_dir(directory)
            .map(Self::Qwen4)
            .map_err(|err| {
                EngineError::Model(format!(
                    "cannot open tokenizer in '{}': {err}",
                    directory.display()
                ))
            })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, GenerationError> {
        match self {
            Self::Qwen35(tok) => tok
                .encode(text)
                .map_err(|err| GenerationError::Tokenizer(err.to_string())),
            Self::Qwen4(tok) => tok
                .encode(text)
                .map_err(|err| GenerationError::Tokenizer(err.to_string())),
        }
    }

    fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, GenerationError> {
        match self {
            Self::Qwen35(tok) => tok
                .decode_bytes(tokens)
                .map_err(|err| GenerationError::Tokenizer(err.to_string())),
            Self::Qwen4(tok) => tok
                .decode_bytes(tokens)
                .map_err(|err| GenerationError::Tokenizer(err.to_string())),
        }
    }

    fn id_of(&self, token: &str) -> Option<u32> {
        match self {
            Self::Qwen35(tok) => tok.id_of(token),
            Self::Qwen4(tok) => tok.id_of(token),
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-copy Radix PrefixCache + two-track GDN Snapshot + SSD ColdTier
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct CloverPageBacking {
    page: Arc<PhysicalPage>,
}

impl CloverPageBacking {
    fn new(page: Arc<PhysicalPage>) -> Self {
        Self { page }
    }

    fn physical(&self) -> Arc<PhysicalPage> {
        Arc::clone(&self.page)
    }
}

impl PageBacking for CloverPageBacking {
    fn len(&self) -> usize {
        self.page.len()
    }

    fn as_bytes(&self) -> &[u8] {
        self.page.as_bytes()
    }

    fn slot_id(&self) -> Option<u32> {
        Some(self.page.slot_id())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CloverPrefixEntryKind {
    Ordinary,
    Checkpoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColdPersistMode {
    Skip,
    Defer,
}

#[derive(Clone, Debug)]
struct TrackedCloverPrefix {
    key_tokens: Vec<u32>,
    kind: CloverPrefixEntryKind,
    last_access_ms: u64,
    recency_seq: u64,
}

struct CloverCheckpoint {
    pages: Vec<Arc<PhysicalPage>>,
    gdn: CloverGdnSnapshot,
    token_count: usize,
    from_cold: bool,
}

#[derive(Debug, Default, Clone, Copy)]
struct CloverPrefixCacheStats {
    hot_hits: u64,
    hot_hit_tokens: u64,
    cold_hits: u64,
    cold_hit_tokens: u64,
    cold_corrupt_fallbacks: u64,
    deferred_persist_drops: u64,
    stores: u64,
    evictions: u64,
}

struct CloverColdState {
    tier: ColdTier,
    outstanding: Option<u64>,
    ready: Option<ColdRestore>,
    in_flight_writes: HashMap<u64, ColdCheckpointFingerprint>,
    persisted: HashSet<ColdCheckpointFingerprint>,
    deferred_persists: VecDeque<Vec<u32>>,
    had_preexisting_records: bool,
}

enum AsyncColdAdoptPoll {
    Pending,
    Restored(CloverCheckpoint),
    Fallback,
}

struct CloverPrefixCache {
    enabled: bool,
    layout: CloverStateLayout,
    hot_bytes: u64,
    salt: String,
    model_key: String,
    weights_key: String,
    epoch: Instant,
    next_page_id: u64,
    inner: RadixPrefixCache,
    cold: Option<CloverColdState>,
    tracked_entries: Vec<TrackedCloverPrefix>,
    next_recency_seq: u64,
    max_protected_branches: usize,
    stats: CloverPrefixCacheStats,
}

impl CloverPrefixCache {
    fn disabled(layout: CloverStateLayout) -> Self {
        let page_size = layout.page_size().max(1);
        let cache_cfg =
            CacheConfig::new(page_size, page_size, 1, 1).expect("page_size >= 1 is valid");
        Self {
            enabled: false,
            layout,
            hot_bytes: 0,
            salt: String::new(),
            model_key: clover::MODEL_TYPE.to_string(),
            weights_key: "disabled".to_string(),
            epoch: Instant::now(),
            next_page_id: 1,
            inner: RadixPrefixCache::new(cache_cfg).expect("valid CacheConfig"),
            cold: None,
            tracked_entries: Vec::new(),
            next_recency_seq: 0,
            max_protected_branches: 1,
            stats: CloverPrefixCacheStats::default(),
        }
    }

    fn new(
        cfg: &PrefixCacheConfig,
        layout: CloverStateLayout,
        weights_key: String,
        max_protected_branches: usize,
    ) -> Result<Self, EngineError> {
        let page_size = layout.page_size().max(1);
        let hot_bytes = cfg.hot_bytes.max(1);
        let cache_cfg = CacheConfig::new(page_size, page_size, hot_bytes, cfg.ttl_ms.max(1))
            .map_err(|err| EngineError::Model(format!("invalid prefix cache config: {err}")))?;
        let inner = RadixPrefixCache::new(cache_cfg)
            .map_err(|err| EngineError::Model(format!("cannot create radix cache: {err}")))?;
        Ok(Self {
            enabled: true,
            layout,
            hot_bytes,
            salt: cfg.salt.clone(),
            model_key: clover::MODEL_TYPE.to_string(),
            weights_key,
            epoch: Instant::now(),
            next_page_id: 1,
            inner,
            cold: None,
            tracked_entries: Vec::new(),
            next_recency_seq: 0,
            max_protected_branches: max_protected_branches.max(1),
            stats: CloverPrefixCacheStats::default(),
        })
    }

    fn open_cold(
        &mut self,
        cfg: &PrefixCacheConfig,
        explicit_cold: Option<&ColdCacheConfig>,
        cold_dir_optional: bool,
    ) -> Result<(), EngineError> {
        if !self.enabled {
            self.cold = None;
            return Ok(());
        }
        let (base_root, disk_quota, optional) = if let Some(c) = explicit_cold {
            if c.root.as_os_str().is_empty() {
                return Err(EngineError::Model(
                    "the cold tier directory is refused: path must not be empty".into(),
                ));
            }
            if c.disk_quota == 0 {
                return Err(EngineError::Model(
                    "the cold tier disk quota is refused: must be at least 1 byte".into(),
                ));
            }
            (c.root.clone(), c.disk_quota, false)
        } else {
            if cfg.cold_disk_quota == Some(0) {
                return Err(EngineError::Model(
                    "the cold tier disk quota is refused: must be at least 1 byte".into(),
                ));
            }
            if cfg.cold_dir.is_none() && cfg.cold_disk_quota.is_some() {
                return Err(EngineError::Model(
                    "the cold tier disk quota is refused: cold_disk_quota requires cold_dir".into(),
                ));
            }
            let Some(root) = &cfg.cold_dir else {
                self.cold = None;
                return Ok(());
            };
            if root.as_os_str().is_empty() {
                return Err(EngineError::Model(
                    "the cold tier directory is refused: path must not be empty".into(),
                ));
            }
            let quota = cfg
                .cold_disk_quota
                .unwrap_or(PrefixCacheConfig::DEFAULT_COLD_DISK_QUOTA);
            (root.clone(), quota, cold_dir_optional)
        };

        let ns_digest_hex = hex_lower(&self.layout.namespace_digest(
            &self.model_key,
            &self.weights_key,
            &self.salt,
        ));
        let scoped_root = base_root.join(ns_digest_hex);
        let queue_bytes = disk_quota.max(DEFAULT_QUEUE_BYTES);
        let had_preexisting_records = std::fs::read_dir(&scoped_root)
            .ok()
            .is_some_and(|mut it| it.next().is_some());
        let page_size = self.layout.page_size();
        let cold_cfg = ColdConfig::builder()
            .persistent_restore()
            .root(scoped_root)
            .disk_quota(disk_quota)
            .queue_bytes(queue_bytes)
            .write_delay_ms(0)
            .page_size(page_size)
            .grid(page_size)
            .file_prepare(metal::io::configure_cold_file_nocache)
            .build()
            .map_err(|err| {
                EngineError::Model(format!("the cold tier configuration is refused: {err}"))
            })?;

        match ColdTier::open(cold_cfg) {
            Ok(tier) => {
                crate::prefix_cache::write_cold_scope_metadata(
                    tier.config().root(),
                    &self.model_key,
                );
                self.cold = Some(CloverColdState {
                    tier,
                    outstanding: None,
                    ready: None,
                    in_flight_writes: HashMap::new(),
                    persisted: HashSet::new(),
                    deferred_persists: VecDeque::new(),
                    had_preexisting_records,
                });
                Ok(())
            }
            Err(err) if optional => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = self.model_key,
                    "default cold prefix cache '{}' unavailable ({err}); continuing with hot tier only",
                    base_root.display()
                );
                self.cold = None;
                Ok(())
            }
            Err(err) => Err(EngineError::Model(format!(
                "the cold tier refused an operation: {err}"
            ))),
        }
    }

    const fn is_enabled(&self) -> bool {
        self.enabled
    }

    const fn page_size(&self) -> usize {
        self.layout.page_size()
    }

    fn cold_root(&self) -> Option<&Path> {
        self.cold.as_ref().and_then(|s| s.tier.root())
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn namespace(&self) -> Namespace {
        Namespace::new(&self.model_key, &self.weights_key, self.layout.identity())
            .with_salt(&self.salt)
    }

    fn cold_namespace(&self, key_tokens: &[u32]) -> Namespace {
        let hot_ns = self.namespace();
        cold_record_namespace(&hot_ns, key_tokens, cache::cold::MIN_RESTORE_TOKENS)
    }

    fn next_seq(&mut self) -> u64 {
        self.next_recency_seq = self.next_recency_seq.saturating_add(1);
        self.next_recency_seq
    }

    fn prune_dead_tracked_entries(&mut self) {
        let ns = self.namespace();
        let inner = &self.inner;
        self.tracked_entries.retain(|entry| {
            !entry.key_tokens.is_empty()
                && inner.match_depth_hint(&ns, &entry.key_tokens) >= entry.key_tokens.len()
        });
    }

    fn record_tracked_entry(
        &mut self,
        stored_tokens: &[u32],
        now_ms: u64,
        kind: CloverPrefixEntryKind,
    ) {
        if stored_tokens.is_empty() {
            return;
        }
        self.prune_dead_tracked_entries();
        let seq = self.next_seq();
        if let Some(existing) = self
            .tracked_entries
            .iter_mut()
            .find(|e| e.key_tokens.as_slice() == stored_tokens)
        {
            existing.last_access_ms = now_ms;
            existing.recency_seq = seq;
            if kind == CloverPrefixEntryKind::Ordinary {
                existing.kind = CloverPrefixEntryKind::Ordinary;
            }
            return;
        }
        self.tracked_entries.push(TrackedCloverPrefix {
            key_tokens: stored_tokens.to_vec(),
            kind,
            last_access_ms: now_ms,
            recency_seq: seq,
        });
    }

    fn touch_tracked_prefix(&mut self, matched_tokens: &[u32], now_ms: u64) {
        if matched_tokens.is_empty() {
            return;
        }
        let seq = self.next_seq();
        for entry in &mut self.tracked_entries {
            if entry.key_tokens.as_slice() == matched_tokens {
                entry.last_access_ms = now_ms;
                entry.recency_seq = seq;
            }
        }
    }

    fn live_leaf_indices(&self) -> Vec<usize> {
        let mut leaves = Vec::new();
        for (i, entry) in self.tracked_entries.iter().enumerate() {
            let has_descendant = self.tracked_entries.iter().enumerate().any(|(j, other)| {
                i != j
                    && other.key_tokens.len() > entry.key_tokens.len()
                    && other.key_tokens.starts_with(&entry.key_tokens)
            });
            if !has_descendant {
                leaves.push(i);
            }
        }
        leaves
    }

    fn same_conversation_branch(&self, a: usize, b: usize) -> bool {
        let ea = &self.tracked_entries[a];
        let eb = &self.tracked_entries[b];
        let min_len = ea.key_tokens.len().min(eb.key_tokens.len());
        if min_len < self.page_size() {
            return false;
        }
        let common = ea
            .key_tokens
            .iter()
            .zip(eb.key_tokens.iter())
            .take_while(|(x, y)| x == y)
            .count();
        common.saturating_mul(4) >= min_len.saturating_mul(3)
            && min_len.saturating_sub(common) <= MAX_SIBLING_TAIL_DIVERGENCE_TOKENS
    }

    fn is_superseded_sibling_leaf(&self, victim: usize) -> bool {
        let Some(v) = self.tracked_entries.get(victim) else {
            return false;
        };
        self.tracked_entries.iter().enumerate().any(|(j, other)| {
            j != victim
                && other.kind == CloverPrefixEntryKind::Ordinary
                && !v.key_tokens.starts_with(&other.key_tokens)
                && self.same_conversation_branch(victim, j)
                && (other.recency_seq > v.recency_seq
                    || other.key_tokens.len() > v.key_tokens.len())
        })
    }

    fn select_resume_point_indices(&self, leaves: &[usize]) -> Vec<usize> {
        let limit = self.max_protected_branches.max(1);
        let mut ordinary: Vec<usize> = leaves
            .iter()
            .copied()
            .filter(|&i| self.tracked_entries[i].kind == CloverPrefixEntryKind::Ordinary)
            .collect();
        ordinary.sort_by(|&a, &b| {
            let ea = &self.tracked_entries[a];
            let eb = &self.tracked_entries[b];
            (eb.recency_seq, eb.key_tokens.len()).cmp(&(ea.recency_seq, ea.key_tokens.len()))
        });
        let mut selected = Vec::with_capacity(limit);
        let mut secondary = Vec::new();
        for idx in ordinary {
            if selected.len() >= limit {
                break;
            }
            if selected
                .iter()
                .any(|&s| self.same_conversation_branch(idx, s))
            {
                secondary.push(idx);
            } else {
                selected.push(idx);
            }
        }
        for idx in secondary {
            if selected.len() >= limit {
                break;
            }
            selected.push(idx);
        }
        if selected.len() >= limit {
            return selected;
        }
        let mut checkpoints: Vec<usize> = leaves
            .iter()
            .copied()
            .filter(|&i| self.tracked_entries[i].kind != CloverPrefixEntryKind::Ordinary)
            .collect();
        checkpoints.sort_by(|&a, &b| {
            let ea = &self.tracked_entries[a];
            let eb = &self.tracked_entries[b];
            (eb.recency_seq, eb.key_tokens.len()).cmp(&(ea.recency_seq, ea.key_tokens.len()))
        });
        let need = limit.saturating_sub(selected.len());
        selected.extend(checkpoints.into_iter().take(need));
        selected
    }

    fn lock_entries_temporarily(&mut self, indices: &[usize]) -> Vec<cache::PrefixLease> {
        let ns = self.namespace();
        let mut leases = Vec::with_capacity(indices.len());
        for &idx in indices {
            if let Some(entry) = self.tracked_entries.get(idx) {
                let matched = self
                    .inner
                    .match_prefix(&ns, &entry.key_tokens, entry.last_access_ms);
                if matched.matched_tokens() > 0 {
                    leases.push(self.inner.lock(&matched));
                }
            }
        }
        leases
    }

    fn release_temporary_leases(&mut self, leases: Vec<cache::PrefixLease>) {
        for lease in leases {
            let _ = self.inner.release(lease);
        }
    }

    fn entry_has_freeable_payload(&mut self, idx: usize) -> bool {
        let baseline = self.inner.stats().retained_bytes;
        if baseline == 0 {
            return true;
        }
        let tokens = self.tracked_entries[idx].key_tokens.clone();
        let access_ms = self.tracked_entries[idx].last_access_ms;
        let ns = self.namespace();
        let probe = self.inner.match_prefix(&ns, &tokens, access_ms);
        let after = self.inner.stats().retained_bytes;
        drop(probe);
        after > baseline
    }

    fn estimated_exclusive_entry_bytes(&mut self, target_idx: usize) -> u64 {
        let page_size = self.page_size().max(1);
        let tokens = self.tracked_entries[target_idx].key_tokens.clone();
        let access_ms = self.tracked_entries[target_idx].last_access_ms;
        let mut shared_depth = 0usize;
        for (j, other) in self.tracked_entries.iter().enumerate() {
            if j == target_idx {
                continue;
            }
            let common = tokens
                .iter()
                .zip(other.key_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            shared_depth = shared_depth.max((common / page_size) * page_size);
        }
        let shared_pages = shared_depth / page_size;
        let ns = self.namespace();
        let matched = self.inner.match_prefix(&ns, &tokens, access_ms);
        let page_bytes: u64 = matched
            .pages()
            .iter()
            .skip(shared_pages)
            .map(|p| p.bytes() as u64)
            .sum();
        let snap_bytes = matched.snapshot().map_or(0u64, |s| {
            (s.state().convolution.len() + s.state().recurrent.len()) as u64
        });
        page_bytes.saturating_add(snap_bytes)
    }

    fn is_preserved_for_tokens(entry: &TrackedCloverPrefix, preserve_tokens: &[u32]) -> bool {
        if preserve_tokens.is_empty() {
            return false;
        }
        preserve_tokens.starts_with(&entry.key_tokens)
            || entry.key_tokens.starts_with(preserve_tokens)
    }

    fn persist_tracked_entry_to_cold(&mut self, idx: usize, hot_resident: bool) {
        if self.cold.is_none() {
            return;
        }
        let Some(entry) = self.tracked_entries.get(idx).cloned() else {
            return;
        };
        let depth = entry.key_tokens.len();
        if depth == 0 {
            return;
        }
        let hot_ns = self.namespace();
        let matched = self
            .inner
            .match_prefix(&hot_ns, &entry.key_tokens, entry.last_access_ms);
        if matched.matched_tokens() != depth {
            return;
        }
        let Some(snapshot) = matched.snapshot().cloned() else {
            return;
        };
        if snapshot.depth() != depth {
            return;
        }
        let pages: Vec<PageRef> = matched.pages().to_vec();
        drop(matched);
        let cold_ns = self.cold_namespace(&entry.key_tokens);
        self.persist_pages_and_snapshot_to_cold(
            &cold_ns,
            &entry.key_tokens,
            &pages,
            snapshot,
            hot_resident,
            cold_unix_ms(),
        );
    }

    fn evict_one_tracked_leaf(
        &mut self,
        victim: usize,
        persist_cold: bool,
        preserve_prefixes: &[&[u32]],
    ) -> cache::evict::GcReport {
        if victim >= self.tracked_entries.len() {
            return cache::evict::GcReport::default();
        }
        if persist_cold {
            self.persist_tracked_entry_to_cold(victim, false);
        }
        let lock_indices: Vec<usize> = (0..self.tracked_entries.len())
            .filter(|&j| j != victim)
            .collect();
        let mut leases = self.lock_entries_temporarily(&lock_indices);
        let ns = self.namespace();
        let now_ms = self.now_ms();
        for &preserve_tokens in preserve_prefixes {
            if !preserve_tokens.is_empty() {
                let preserve_match = self.inner.match_prefix(&ns, preserve_tokens, now_ms);
                if preserve_match.matched_tokens() > 0 {
                    leases.push(self.inner.lock(&preserve_match));
                }
            }
        }
        let rep = self.inner.evict_fraction(1.0).unwrap_or_default();
        self.release_temporary_leases(leases);
        if rep.evicted > 0 {
            self.tracked_entries.remove(victim);
            self.stats.evictions = self.stats.evictions.saturating_add(rep.evicted as u64);
        }
        rep
    }

    fn reclaim_hot_headroom(&mut self, now_ms: u64, incoming: u64, preserve_tokens: &[u32]) {
        if !self.enabled {
            return;
        }
        let hot_limit = self.hot_bytes;
        let has_headroom = |inner: &RadixPrefixCache| -> bool {
            inner.stats().live_bytes.saturating_add(incoming) <= hot_limit
        };
        if has_headroom(&self.inner) {
            return;
        }

        let preserve_slice: [&[u32]; 1] = [preserve_tokens];
        let mut leaves: Vec<usize> = Vec::new();
        let mut protected: Vec<usize> = Vec::new();
        let mut graph_dirty = true;
        for checkpoint_only in [true, false] {
            loop {
                if has_headroom(&self.inner) {
                    return;
                }
                if graph_dirty {
                    self.prune_dead_tracked_entries();
                    leaves = self.live_leaf_indices();
                    protected = self.select_resume_point_indices(&leaves);
                    graph_dirty = false;
                }
                let mut candidates: Vec<usize> = leaves
                    .iter()
                    .copied()
                    .filter(|&i| {
                        !protected.contains(&i)
                            && !Self::is_preserved_for_tokens(
                                &self.tracked_entries[i],
                                preserve_tokens,
                            )
                            && (!checkpoint_only
                                || self.tracked_entries[i].kind
                                    == CloverPrefixEntryKind::Checkpoint)
                    })
                    .collect();
                candidates.sort_by_key(|&i| {
                    let e = &self.tracked_entries[i];
                    (e.last_access_ms, e.recency_seq)
                });
                let Some(victim) = candidates
                    .into_iter()
                    .find(|&cand| self.entry_has_freeable_payload(cand))
                else {
                    break;
                };
                let persist_cold = !checkpoint_only && !self.is_superseded_sibling_leaf(victim);
                let rep = self.evict_one_tracked_leaf(victim, persist_cold, &preserve_slice);
                if rep.evicted == 0 {
                    break;
                }
                graph_dirty = true;
            }
        }

        // Last resort: spill and evict oldest protected non-preserved leaf.
        loop {
            if has_headroom(&self.inner) {
                return;
            }
            if graph_dirty {
                self.prune_dead_tracked_entries();
                leaves = self.live_leaf_indices();
            }
            let mut candidates: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| {
                    !Self::is_preserved_for_tokens(&self.tracked_entries[i], preserve_tokens)
                })
                .collect();
            candidates.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let Some(victim) = candidates
                .into_iter()
                .find(|&cand| self.entry_has_freeable_payload(cand))
            else {
                break;
            };
            let persist_cold = !self.is_superseded_sibling_leaf(victim);
            let rep = self.evict_one_tracked_leaf(victim, persist_cold, &preserve_slice);
            if rep.evicted == 0 {
                break;
            }
            graph_dirty = true;
        }

        if !has_headroom(&self.inner) {
            let ns = self.namespace();
            let _ = self
                .inner
                .gc_with_headroom_preserving(now_ms, incoming, &ns, preserve_tokens);
            self.prune_dead_tracked_entries();
        }
    }

    fn reclaim_for_pool_headroom(
        &mut self,
        pool: &Arc<KvPagePool>,
        needed_pages: usize,
        preserve_tokens: &[u32],
    ) {
        if !self.enabled || pool.free_pages() >= needed_pages {
            return;
        }
        let now_ms = self.now_ms();
        self.poll_cold(cold_unix_ms());
        self.drain_deferred_cold_persists();
        let _ = self.inner.gc(now_ms);
        let _ = self.inner.evict_fraction(0.0);
        if pool.free_pages() >= needed_pages {
            return;
        }

        let preserve_slice: [&[u32]; 1] = [preserve_tokens];
        let mut leaves: Vec<usize> = Vec::new();
        let mut protected: Vec<usize> = Vec::new();
        let mut graph_dirty = true;
        for checkpoint_only in [true, false] {
            loop {
                if pool.free_pages() >= needed_pages {
                    return;
                }
                if graph_dirty {
                    self.prune_dead_tracked_entries();
                    leaves = self.live_leaf_indices();
                    protected = self.select_resume_point_indices(&leaves);
                    graph_dirty = false;
                }
                let mut candidates: Vec<usize> = leaves
                    .iter()
                    .copied()
                    .filter(|&i| {
                        !protected.contains(&i)
                            && !Self::is_preserved_for_tokens(
                                &self.tracked_entries[i],
                                preserve_tokens,
                            )
                            && (!checkpoint_only
                                || self.tracked_entries[i].kind
                                    == CloverPrefixEntryKind::Checkpoint)
                    })
                    .collect();
                candidates.sort_by_key(|&i| {
                    let e = &self.tracked_entries[i];
                    (e.last_access_ms, e.recency_seq)
                });
                let Some(victim) = candidates
                    .into_iter()
                    .find(|&cand| self.entry_has_freeable_payload(cand))
                else {
                    break;
                };
                let persist_cold = !checkpoint_only && !self.is_superseded_sibling_leaf(victim);
                let rep = self.evict_one_tracked_leaf(victim, persist_cold, &preserve_slice);
                if rep.evicted == 0 {
                    break;
                }
                graph_dirty = true;
            }
        }

        loop {
            if pool.free_pages() >= needed_pages {
                return;
            }
            if graph_dirty {
                self.prune_dead_tracked_entries();
                leaves = self.live_leaf_indices();
            }
            let mut candidates: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| {
                    !Self::is_preserved_for_tokens(&self.tracked_entries[i], preserve_tokens)
                })
                .collect();
            candidates.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let Some(victim) = candidates
                .into_iter()
                .find(|&cand| self.entry_has_freeable_payload(cand))
            else {
                break;
            };
            let persist_cold = !self.is_superseded_sibling_leaf(victim);
            let rep = self.evict_one_tracked_leaf(victim, persist_cold, &preserve_slice);
            if rep.evicted == 0 {
                break;
            }
            graph_dirty = true;
        }

        if pool.free_pages() < needed_pages
            && self
                .cold
                .as_ref()
                .is_some_and(|c| !c.in_flight_writes.is_empty())
        {
            let deadline = Instant::now() + cache::cold::MIN_ADOPT_TIMEOUT;
            while pool.free_pages() < needed_pages && Instant::now() < deadline {
                self.poll_cold(cold_unix_ms());
                if self
                    .cold
                    .as_ref()
                    .is_none_or(|c| c.in_flight_writes.is_empty())
                {
                    break;
                }
                std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
            }
        }
    }

    fn evict_warn_bytes(
        &mut self,
        max_shed_bytes: u64,
        preserve_prefixes: &[&[u32]],
    ) -> cache::evict::GcReport {
        if !self.enabled {
            return cache::evict::GcReport::default();
        }
        let initial = self.inner.evict_fraction(0.0).unwrap_or_default();
        self.prune_dead_tracked_entries();
        let stats = self.inner.stats();
        let freeable = stats.live_bytes.saturating_sub(stats.retained_bytes);
        let cap_bytes = if freeable == 0 || max_shed_bytes == 0 {
            0
        } else {
            ((freeable as f64 * WARN_DEFICIT_SHED_FRACTION).floor() as u64).clamp(1, max_shed_bytes)
        };
        if cap_bytes == 0 {
            return cache::evict::GcReport {
                live_bytes: self.inner.stats().live_bytes,
                ..initial
            };
        }

        let mut total_evicted = 0usize;
        let mut total_evicted_bytes = 0u64;
        let mut total_freed_bytes = initial.freed_bytes;
        let mut shed_bytes = 0u64;

        let mut leaves = self.live_leaf_indices();
        let mut protected = self.select_resume_point_indices(&leaves);
        let mut graph_dirty = false;
        for checkpoint_only in [true, false] {
            loop {
                if shed_bytes >= cap_bytes {
                    break;
                }
                if graph_dirty {
                    self.prune_dead_tracked_entries();
                    leaves = self.live_leaf_indices();
                    protected = self.select_resume_point_indices(&leaves);
                    graph_dirty = false;
                }
                let mut candidates: Vec<usize> = leaves
                    .iter()
                    .copied()
                    .filter(|&i| {
                        !protected.contains(&i)
                            && !preserve_prefixes
                                .iter()
                                .any(|p| Self::is_preserved_for_tokens(&self.tracked_entries[i], p))
                            && (!checkpoint_only
                                || self.tracked_entries[i].kind
                                    == CloverPrefixEntryKind::Checkpoint)
                    })
                    .collect();
                candidates.sort_by_key(|&i| {
                    let e = &self.tracked_entries[i];
                    (e.last_access_ms, e.recency_seq)
                });
                let Some(victim) = candidates
                    .into_iter()
                    .find(|&cand| self.entry_has_freeable_payload(cand))
                else {
                    break;
                };
                let est = self.estimated_exclusive_entry_bytes(victim);
                if est > max_shed_bytes.saturating_sub(shed_bytes) {
                    break;
                }
                if shed_bytes > 0 && shed_bytes.saturating_add(est) > cap_bytes {
                    break;
                }
                let persist_cold = !checkpoint_only && !self.is_superseded_sibling_leaf(victim);
                let rep = self.evict_one_tracked_leaf(victim, persist_cold, preserve_prefixes);
                if rep.evicted == 0 {
                    break;
                }
                graph_dirty = true;
                shed_bytes = shed_bytes.saturating_add(rep.evicted_bytes);
                total_evicted += rep.evicted;
                total_evicted_bytes = total_evicted_bytes.saturating_add(rep.evicted_bytes);
                total_freed_bytes = total_freed_bytes.saturating_add(rep.freed_bytes);
            }
        }

        if graph_dirty {
            self.prune_dead_tracked_entries();
        }
        cache::evict::GcReport {
            evicted: total_evicted,
            evicted_bytes: total_evicted_bytes,
            freed_bytes: total_freed_bytes,
            retained_bytes: self.inner.stats().retained_bytes,
            live_bytes: self.inner.stats().live_bytes,
            skipped: 0,
        }
    }

    fn clear_critical(&mut self) {
        if !self.enabled {
            return;
        }
        self.prune_dead_tracked_entries();
        let leaves = self.live_leaf_indices();
        for leaf_idx in leaves {
            if self.tracked_entries[leaf_idx].kind == CloverPrefixEntryKind::Ordinary
                && !self.is_superseded_sibling_leaf(leaf_idx)
            {
                self.persist_tracked_entry_to_cold(leaf_idx, false);
            }
        }
        let _ = self.inner.evict_fraction(1.0);
        self.prune_dead_tracked_entries();
    }

    fn poll_cold(&mut self, now_ms: u64) {
        let Some(state) = self.cold.as_mut() else {
            return;
        };
        let model_key = self.model_key.clone();
        let mut corrupt_count = 0u64;
        for event in state.tier.tick(now_ms) {
            match event {
                ColdEvent::Persisted { request, .. } => {
                    if let Some(fp) = state.in_flight_writes.remove(&request) {
                        state.persisted.retain(|existing| {
                            !(existing.digest == fp.digest && existing.depth == fp.depth)
                        });
                        state.persisted.insert(fp);
                    }
                }
                ColdEvent::WriteFailed { request, .. } => {
                    state.in_flight_writes.remove(&request);
                }
                ColdEvent::Adopted {
                    request, restore, ..
                } => {
                    if restore.invalidated() > 0 {
                        corrupt_count = corrupt_count.saturating_add(restore.invalidated() as u64);
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = model_key,
                            "cold prefix cache invalidated {} corrupt/unreadable record(s); failing open cleanly",
                            restore.invalidated()
                        );
                        let digest = NamespaceDigest::of(restore.namespace());
                        state.persisted.retain(|fp| fp.digest != digest);
                    }
                    if state.outstanding == Some(request) {
                        state.outstanding = None;
                        if restore.depth() > 0 {
                            state.ready = Some(*restore);
                        }
                    }
                }
                ColdEvent::Collected { .. } => {
                    state.persisted.clear();
                }
                ColdEvent::CollectFailed { .. } | ColdEvent::WriteRatePaused { .. } => {}
            }
        }
        self.stats.cold_corrupt_fallbacks = self
            .stats
            .cold_corrupt_fallbacks
            .saturating_add(corrupt_count);
    }

    fn drain_deferred_cold_persists(&mut self) {
        let pending: Vec<Vec<u32>> = match self.cold.as_mut() {
            Some(state) if !state.deferred_persists.is_empty() => {
                state.deferred_persists.drain(..).collect()
            }
            _ => return,
        };
        let hot_now_ms = self.now_ms();
        let cold_now_ms = cold_unix_ms();
        let hot_ns = self.namespace();
        for key_tokens in pending {
            let depth = key_tokens.len();
            let matched = self.inner.match_prefix(&hot_ns, &key_tokens, hot_now_ms);
            if matched.matched_tokens() != depth {
                continue;
            }
            let Some(snapshot) = matched.snapshot().cloned() else {
                continue;
            };
            if snapshot.depth() != depth {
                continue;
            }
            let pages: Vec<PageRef> = matched.pages().to_vec();
            drop(matched);
            let cold_ns = self.cold_namespace(&key_tokens);
            self.persist_pages_and_snapshot_to_cold(
                &cold_ns,
                &key_tokens,
                &pages,
                snapshot,
                true,
                cold_now_ms,
            );
        }
    }

    fn persist_pages_and_snapshot_to_cold(
        &mut self,
        cold_ns: &Namespace,
        tokens: &[u32],
        pages: &[PageRef],
        snapshot: CacheSnapshot,
        hot_resident: bool,
        now_ms: u64,
    ) {
        self.poll_cold(now_ms);
        let Some(state) = self.cold.as_mut() else {
            return;
        };
        let depth = tokens.len();
        let page_size = self.layout.page_size();
        if depth < state.tier.config().min_tokens() || !depth.is_multiple_of(page_size) {
            return;
        }
        let num_pages = depth / page_size;
        if pages.len() < num_pages || snapshot.depth() != depth {
            return;
        }
        let fingerprint = ColdCheckpointFingerprint::of(cold_ns, tokens);
        if state.in_flight_writes.values().any(|fp| fp == &fingerprint) {
            return;
        }
        if state.persisted.contains(&fingerprint) {
            if state.tier.contains_record(cold_ns, depth) {
                return;
            }
            state.persisted.remove(&fingerprint);
        }
        if state.tier.has_record_at_or_deeper(cold_ns, depth) {
            return;
        }

        let refresh_floor = depth.saturating_sub(COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS);
        if hot_resident
            && (state
                .in_flight_writes
                .values()
                .any(|fp| fp.digest == fingerprint.digest && fp.depth >= refresh_floor)
                || state
                    .tier
                    .adopt_candidate_bytes_deeper(cold_ns, refresh_floor, usize::MAX)
                    .is_some())
        {
            return;
        }

        let cold_pages: Vec<PageRef> = pages[..num_pages]
            .iter()
            .enumerate()
            .map(|(p_idx, page_ref)| {
                if let Some(phys) = page_ref
                    .backing()
                    .and_then(|b| b.as_any().downcast_ref::<CloverPageBacking>())
                    .map(CloverPageBacking::physical)
                {
                    Page::from_backing(p_idx as u64, Arc::new(CloverPageBacking::new(phys)))
                } else {
                    Page::new(p_idx as u64, page_ref.as_bytes().to_vec())
                }
            })
            .collect();
        let demand = RestorePoint::disk_demand_of(cold_ns, depth, &cold_pages, Some(&snapshot));
        let reservation = match state.tier.reserve(demand) {
            Ok(res) => res,
            Err(cache::cold::ColdError::QuotaExceeded { .. })
                if hot_resident
                    && (state
                        .tier
                        .adopt_candidate_bytes_deeper(cold_ns, refresh_floor, usize::MAX)
                        .is_some()
                        || (depth >= 2 * COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS
                            && state
                                .tier
                                .adopt_candidate_bytes_deeper(cold_ns, depth / 2, usize::MAX)
                                .is_some())) =>
            {
                return;
            }
            Err(cache::cold::ColdError::QuotaExceeded { .. }) => {
                match state.tier.reserve_evicting_for(demand, Some(cold_ns)) {
                    Ok(res) => res,
                    Err(err) => {
                        if !cold_refusal_is_ordinary(&err) {
                            metal::log_warn!(
                                metal::log::LogDomain::Cache,
                                model = self.model_key,
                                "cold tier declined reservation: {err}"
                            );
                        }
                        return;
                    }
                }
            }
            Err(err) => {
                if !cold_refusal_is_ordinary(&err) {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = self.model_key,
                        "cold tier declined reservation: {err}"
                    );
                }
                return;
            }
        };

        let point = match RestorePoint::new(
            cold_ns,
            tokens,
            &cold_pages,
            Some(snapshot),
            page_size,
            page_size,
        ) {
            Ok(pt) => pt,
            Err(err) => {
                if !cold_refusal_is_ordinary(&err) {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = self.model_key,
                        "cold tier declined restore point: {err}"
                    );
                }
                return;
            }
        };
        match state.tier.submit(point, reservation, now_ms) {
            Ok(request) => {
                state.in_flight_writes.insert(request, fingerprint);
                self.poll_cold(now_ms);
            }
            Err(err) => {
                if !cold_refusal_is_ordinary(&err) {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = self.model_key,
                        "cold tier declined submission: {err}"
                    );
                }
            }
        }
    }

    fn spill_hot_leaves_to_cold_for_shutdown(&mut self) {
        let Some(state) = self.cold.as_mut() else {
            return;
        };
        state.deferred_persists.clear();
        self.prune_dead_tracked_entries();
        let mut leaves = self.live_leaf_indices();
        leaves.sort_by(|&a, &b| {
            let ea = &self.tracked_entries[a];
            let eb = &self.tracked_entries[b];
            (eb.last_access_ms, eb.recency_seq).cmp(&(ea.last_access_ms, ea.recency_seq))
        });
        for idx in leaves {
            if self.tracked_entries[idx].kind == CloverPrefixEntryKind::Ordinary
                && !self.is_superseded_sibling_leaf(idx)
            {
                self.persist_tracked_entry_to_cold(idx, false);
            }
        }
    }

    fn shutdown_cold(&mut self) {
        if self.enabled {
            metal::log_debug!(
                metal::log::LogDomain::Cache,
                model = self.model_key,
                "clover prefix cache summary: hot_hits={} ({} tok), cold_hits={} ({} tok), stores={}, evictions={}, corrupt_fallbacks={}, deferred_persist_drops={}",
                self.stats.hot_hits,
                self.stats.hot_hit_tokens,
                self.stats.cold_hits,
                self.stats.cold_hit_tokens,
                self.stats.stores,
                self.stats.evictions,
                self.stats.cold_corrupt_fallbacks,
                self.stats.deferred_persist_drops
            );
        }
        if self.cold.is_some() {
            self.spill_hot_leaves_to_cold_for_shutdown();
        }
        let Some(mut state) = self.cold.take() else {
            return;
        };
        if state.tier.pending_entries() > 0 {
            let flush_ms = cold_unix_ms()
                .saturating_add(state.tier.config().write_delay_ms())
                .saturating_add(1);
            let deadline = Instant::now() + COLD_SHUTDOWN_FLUSH_TIMEOUT;
            while state.tier.pending_entries() > 0 && Instant::now() < deadline {
                let _ = state.tier.tick(flush_ms);
                if state.tier.pending_entries() == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        state.tier.shutdown();
    }

    fn probe_match_len(&self, prompt: &[u32]) -> usize {
        if !self.enabled || prompt.len() <= 1 {
            return 0;
        }
        let page_size = self.page_size();
        let query_len = ((prompt.len() - 1) / page_size) * page_size;
        if query_len == 0 {
            return 0;
        }
        let ns = self.namespace();
        self.inner.match_depth_hint(&ns, &prompt[..query_len])
    }

    fn extract_hot_checkpoint(&self, matched: &cache::Restore) -> Option<CloverCheckpoint> {
        let snap = matched.snapshot()?;
        let depth = snap.depth();
        let page_size = self.page_size();
        if depth == 0 || depth > matched.matched_tokens() || !depth.is_multiple_of(page_size) {
            return None;
        }
        if snap.state().convolution.len() != self.layout.total_conv_bytes()
            || snap.state().recurrent.len() != self.layout.total_ssm_bytes()
        {
            return None;
        }
        let num_pages = depth / page_size;
        if matched.pages().len() < num_pages {
            return None;
        }
        let mut pages = Vec::with_capacity(num_pages);
        for page_ref in &matched.pages()[..num_pages] {
            let backing = page_ref
                .backing()?
                .as_any()
                .downcast_ref::<CloverPageBacking>()?;
            pages.push(backing.physical());
        }
        Some(CloverCheckpoint {
            pages,
            gdn: CloverGdnSnapshot {
                format: self.layout.cached_state_format(),
                conv_states: snap.state().convolution.clone(),
                ssm_states: snap.state().recurrent.clone(),
            },
            token_count: depth,
            from_cold: false,
        })
    }

    fn materialize_and_promote_cold(
        &mut self,
        query_tokens: &[u32],
        restore: &ColdRestore,
        pool: &Arc<KvPagePool>,
        now_ms: u64,
    ) -> Option<CloverCheckpoint> {
        let depth = restore.depth();
        let page_size = self.page_size();
        if depth == 0
            || depth > query_tokens.len()
            || !depth.is_multiple_of(page_size)
            || !query_tokens.starts_with(restore.tokens())
        {
            self.stats.cold_corrupt_fallbacks = self.stats.cold_corrupt_fallbacks.saturating_add(1);
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = self.model_key,
                "cold restore failed depth/token validation (depth={depth}); failing open cleanly"
            );
            return None;
        }
        let Some(snap) = restore.snapshot() else {
            self.stats.cold_corrupt_fallbacks = self.stats.cold_corrupt_fallbacks.saturating_add(1);
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = self.model_key,
                "cold restore missing GDN snapshot at depth={depth}; failing open cleanly"
            );
            return None;
        };
        if snap.depth() != depth
            || snap.state().convolution.len() != self.layout.total_conv_bytes()
            || snap.state().recurrent.len() != self.layout.total_ssm_bytes()
        {
            self.stats.cold_corrupt_fallbacks = self.stats.cold_corrupt_fallbacks.saturating_add(1);
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = self.model_key,
                "cold restore GDN snapshot shape mismatch (snap_depth={}, conv={}, ssm={}); failing open cleanly",
                snap.depth(),
                snap.state().convolution.len(),
                snap.state().recurrent.len()
            );
            return None;
        }
        let num_pages = depth / page_size;
        if restore.pages().len() < num_pages {
            self.stats.cold_corrupt_fallbacks = self.stats.cold_corrupt_fallbacks.saturating_add(1);
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = self.model_key,
                "cold restore missing KV pages ({} < {num_pages}); failing open cleanly",
                restore.pages().len()
            );
            return None;
        }
        let page_bytes = self.layout.page_bytes();
        for page_ref in &restore.pages()[..num_pages] {
            if page_ref.as_bytes().len() != page_bytes {
                self.stats.cold_corrupt_fallbacks =
                    self.stats.cold_corrupt_fallbacks.saturating_add(1);
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = self.model_key,
                    "cold restore KV page byte length mismatch ({} != {page_bytes}); failing open cleanly",
                    page_ref.as_bytes().len()
                );
                return None;
            }
        }

        let hot_ns = self.namespace();
        let count_reusable = |inner: &mut RadixPrefixCache| -> usize {
            let existing = inner.match_prefix(&hot_ns, &query_tokens[..depth], now_ms);
            existing
                .pages()
                .iter()
                .take(num_pages)
                .take_while(|p| {
                    p.backing()
                        .and_then(|b| b.as_any().downcast_ref::<CloverPageBacking>())
                        .is_some()
                })
                .count()
        };

        let mut reuse_count = count_reusable(&mut self.inner);
        let mut needed_pages = num_pages - reuse_count;
        if pool.free_pages() < needed_pages {
            self.reclaim_for_pool_headroom(pool, needed_pages, &query_tokens[..depth]);
            reuse_count = count_reusable(&mut self.inner);
            needed_pages = num_pages - reuse_count;
            if pool.free_pages() < needed_pages {
                return None;
            }
        }

        let existing_pages: Vec<PageRef> = {
            let existing = self
                .inner
                .match_prefix(&hot_ns, &query_tokens[..depth], now_ms);
            existing.pages()[..reuse_count].to_vec()
        };
        let mut phys_pages = Vec::with_capacity(num_pages);
        let mut tree_pages = Vec::with_capacity(num_pages);
        for page_ref in existing_pages {
            let phys = page_ref
                .backing()?
                .as_any()
                .downcast_ref::<CloverPageBacking>()?
                .physical();
            phys_pages.push(phys);
            tree_pages.push(page_ref);
        }
        for page_ref in &restore.pages()[reuse_count..num_pages] {
            let phys = Arc::new(pool.allocate().ok()?);
            phys.write_bytes(page_ref.as_bytes()).ok()?;
            let pid = self.next_page_id;
            self.next_page_id += 1;
            tree_pages.push(Page::from_backing(
                pid,
                Arc::new(CloverPageBacking::new(Arc::clone(&phys))),
            ));
            phys_pages.push(phys);
        }

        let page_incoming: u64 = tree_pages
            .iter()
            .skip(reuse_count)
            .map(|p| p.bytes() as u64)
            .sum();
        let snap_incoming = (snap.state().convolution.len() + snap.state().recurrent.len()) as u64;
        let incoming_bytes = page_incoming.saturating_add(snap_incoming);

        let stats = self.inner.stats();
        if stats.live_bytes.saturating_add(incoming_bytes) > self.hot_bytes
            && stats.retained_bytes.saturating_add(incoming_bytes) <= self.hot_bytes
        {
            self.reclaim_hot_headroom(now_ms, incoming_bytes, &query_tokens[..depth]);
        }
        if self.inner.stats().live_bytes.saturating_add(incoming_bytes) <= self.hot_bytes
            && self
                .inner
                .insert(
                    &hot_ns,
                    &query_tokens[..depth],
                    &tree_pages,
                    Some(snap.clone()),
                )
                .is_ok()
        {
            drop(
                self.inner
                    .match_prefix(&hot_ns, &query_tokens[..depth], now_ms),
            );
            self.record_tracked_entry(
                &query_tokens[..depth],
                now_ms,
                CloverPrefixEntryKind::Ordinary,
            );
        }

        self.stats.cold_hits = self.stats.cold_hits.saturating_add(1);
        self.stats.cold_hit_tokens = self.stats.cold_hit_tokens.saturating_add(depth as u64);

        Some(CloverCheckpoint {
            pages: phys_pages,
            gdn: CloverGdnSnapshot {
                format: self.layout.cached_state_format(),
                conv_states: snap.state().convolution.clone(),
                ssm_states: snap.state().recurrent.clone(),
            },
            token_count: depth,
            from_cold: true,
        })
    }

    fn match_hot(&mut self, prompt: &[u32]) -> Option<CloverCheckpoint> {
        if !self.enabled || prompt.len() < 2 {
            return None;
        }
        let page_size = self.page_size();
        let query_len = ((prompt.len() - 1) / page_size) * page_size;
        if query_len == 0 {
            return None;
        }
        let now_ms = self.now_ms();
        self.poll_cold(cold_unix_ms());
        self.drain_deferred_cold_persists();
        let _ = self.inner.gc(now_ms);
        let ns = self.namespace();
        let matched = self.inner.match_prefix(&ns, &prompt[..query_len], now_ms);
        let hit = self.extract_hot_checkpoint(&matched);
        drop(matched);
        if let Some(ref ckpt) = hit {
            self.touch_tracked_prefix(&prompt[..ckpt.token_count], now_ms);
            self.stats.hot_hits = self.stats.hot_hits.saturating_add(1);
            self.stats.hot_hit_tokens = self
                .stats
                .hot_hit_tokens
                .saturating_add(ckpt.token_count as u64);
        }
        hit
    }

    fn cold_deeper_timeout(&mut self, prompt: &[u32], ram_depth: usize) -> Option<Duration> {
        if !self.enabled || prompt.len() < 2 {
            return None;
        }
        let page_size = self.page_size();
        let query_len = ((prompt.len() - 1) / page_size) * page_size;
        if query_len == 0 || ram_depth >= query_len {
            return None;
        }
        self.poll_cold(cold_unix_ms());
        let query_tokens = &prompt[..query_len];
        let cold_ns = self.cold_namespace(query_tokens);
        let cold_digest = NamespaceDigest::of(&cold_ns);
        let state = self.cold.as_ref()?;
        if query_len < state.tier.config().min_tokens() {
            return None;
        }
        if state.ready.as_ref().is_some_and(|r| {
            r.namespace() == &cold_ns
                && r.depth() > ram_depth
                && r.depth() <= query_len
                && query_tokens.starts_with(r.tokens())
        }) {
            return Some(cache::cold::MIN_ADOPT_TIMEOUT);
        }

        let mut has_matching_in_flight = false;
        let mut has_diverging_in_flight = false;
        for fp in state.in_flight_writes.values() {
            if fp.digest == cold_digest && fp.depth > ram_depth && fp.depth <= query_len {
                if ColdCheckpointFingerprint::of(&cold_ns, &query_tokens[..fp.depth]) == *fp {
                    has_matching_in_flight = true;
                } else {
                    has_diverging_in_flight = true;
                }
            }
        }
        if has_matching_in_flight {
            return Some(
                state
                    .tier
                    .suggested_adopt_timeout_deeper(&cold_ns, ram_depth, query_len)
                    .unwrap_or(cache::cold::MIN_ADOPT_TIMEOUT),
            );
        }

        let mut has_matching_persisted = false;
        let mut has_diverging_persisted = false;
        for fp in &state.persisted {
            if fp.digest == cold_digest && fp.depth > ram_depth && fp.depth <= query_len {
                if ColdCheckpointFingerprint::of(&cold_ns, &query_tokens[..fp.depth]) == *fp {
                    has_matching_persisted = true;
                } else {
                    has_diverging_persisted = true;
                }
            }
        }
        if has_matching_persisted {
            return state
                .tier
                .suggested_adopt_timeout_deeper(&cold_ns, ram_depth, query_len);
        }

        if (has_diverging_in_flight || has_diverging_persisted)
            && (ram_depth > 0 || !state.had_preexisting_records)
        {
            return None;
        }

        state
            .tier
            .suggested_adopt_timeout_deeper(&cold_ns, ram_depth, query_len)
    }

    fn poll_async_cold_adopt(
        &mut self,
        prompt: &[u32],
        ram_depth: usize,
        deadline: Instant,
        issued: &mut bool,
        pool: &Arc<KvPagePool>,
    ) -> AsyncColdAdoptPoll {
        let page_size = self.page_size();
        let query_len = (prompt.len().saturating_sub(1) / page_size) * page_size;
        if query_len == 0 || ram_depth >= query_len {
            return AsyncColdAdoptPoll::Fallback;
        }
        let query_tokens = &prompt[..query_len];
        let cold_ns = self.cold_namespace(query_tokens);
        let cold_digest = NamespaceDigest::of(&cold_ns);
        self.poll_cold(cold_unix_ms());

        let matches_req = |r: &ColdRestore| -> bool {
            r.namespace() == &cold_ns
                && r.depth() > ram_depth
                && r.depth() <= query_len
                && query_tokens.starts_with(r.tokens())
        };

        if let Some(restore) = self.cold.as_mut().and_then(|s| {
            let ready = s.ready.take()?;
            if matches_req(&ready) {
                Some(ready)
            } else {
                s.ready = Some(ready);
                None
            }
        }) {
            let now_ms = self.now_ms();
            return match self.materialize_and_promote_cold(query_tokens, &restore, pool, now_ms) {
                Some(ckpt) => AsyncColdAdoptPoll::Restored(ckpt),
                None => AsyncColdAdoptPoll::Fallback,
            };
        }

        if Instant::now() >= deadline {
            return AsyncColdAdoptPoll::Fallback;
        }

        let Some(state) = self.cold.as_mut() else {
            return AsyncColdAdoptPoll::Fallback;
        };

        let has_in_flight = state.in_flight_writes.values().any(|fp| {
            fp.digest == cold_digest
                && fp.depth > ram_depth
                && fp.depth <= query_len
                && ColdCheckpointFingerprint::of(&cold_ns, &query_tokens[..fp.depth]) == *fp
        });
        if has_in_flight {
            return AsyncColdAdoptPoll::Pending;
        }

        if state.outstanding.is_some() {
            return AsyncColdAdoptPoll::Pending;
        }

        if !*issued {
            if state
                .tier
                .suggested_adopt_timeout_deeper(&cold_ns, ram_depth, query_len)
                .is_none()
            {
                return AsyncColdAdoptPoll::Fallback;
            }
            match self
                .inner
                .adopt_cold(&mut state.tier, &cold_ns, query_tokens, cold_unix_ms())
            {
                Ok(req_id) => {
                    state.outstanding = Some(req_id);
                    *issued = true;
                    return AsyncColdAdoptPoll::Pending;
                }
                Err(err) => {
                    if !cold_refusal_is_ordinary(&err) {
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = self.model_key,
                            "cold tier refused adoption: {err}"
                        );
                    }
                    return AsyncColdAdoptPoll::Fallback;
                }
            }
        }

        AsyncColdAdoptPoll::Fallback
    }

    /// Capture committed KV pages + flushed GDN snapshot from `session` at
    /// `session.committed_len()` and store into hot `RadixPrefixCache` (+ optional `ColdTier`).
    fn capture_and_store(
        &mut self,
        model: &CloverModel,
        session: &mut CloverSession,
        tokens: &[u32],
        kind: CloverPrefixEntryKind,
        cold_mode: ColdPersistMode,
    ) -> usize {
        if !self.enabled {
            return 0;
        }
        let depth = session.committed_len();
        let page_size = self.page_size();
        if depth == 0 || !depth.is_multiple_of(page_size) || tokens.len() < depth {
            return 0;
        }
        let num_pages = depth / page_size;
        let mut phys_pages = Vec::with_capacity(num_pages);
        for p in 0..num_pages {
            match capture_physical_page(session, &self.layout, p) {
                Ok(page) => phys_pages.push(page),
                Err(err) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = self.model_key,
                        "skipping Clover KV page capture at page {p}: {err}"
                    );
                    return 0;
                }
            }
        }
        let gdn = match capture_gdn_state(model, session, &self.layout) {
            Ok(gdn) => gdn,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = self.model_key,
                    "skipping Clover GDN state capture at depth {depth}: {err}"
                );
                return 0;
            }
        };
        let Ok(gated) = CacheGatedDelta::new(gdn.conv_states, gdn.ssm_states) else {
            return 0;
        };
        let snapshot = CacheSnapshot::complete(depth, gated);

        let key_tokens = &tokens[..depth];
        let now_ms = self.now_ms();
        let hot_ns = self.namespace();

        let existing_pages: Vec<PageRef> = {
            let existing = self.inner.match_prefix(&hot_ns, key_tokens, now_ms);
            let existing_depth = (existing.matched_tokens() / page_size) * page_size;
            existing.pages()[..(existing_depth / page_size).min(num_pages)].to_vec()
        };
        let reuse_count = existing_pages.len();
        let mut tree_pages = Vec::with_capacity(num_pages);
        tree_pages.extend(existing_pages);
        for phys in &phys_pages[reuse_count..num_pages] {
            let pid = self.next_page_id;
            self.next_page_id += 1;
            tree_pages.push(Page::from_backing(
                pid,
                Arc::new(CloverPageBacking::new(Arc::clone(phys))),
            ));
        }

        let page_incoming: u64 = tree_pages
            .iter()
            .skip(reuse_count)
            .map(|p| p.bytes() as u64)
            .sum();
        let snap_incoming =
            (snapshot.state().convolution.len() + snapshot.state().recurrent.len()) as u64;
        let incoming_bytes = page_incoming.saturating_add(snap_incoming);

        let stats = self.inner.stats();
        if incoming_bytes > 0
            && stats.live_bytes.saturating_add(incoming_bytes) > self.hot_bytes
            && stats.retained_bytes.saturating_add(incoming_bytes) <= self.hot_bytes
        {
            self.reclaim_hot_headroom(now_ms, incoming_bytes, key_tokens);
        }

        let inserted_hot = self.inner.stats().live_bytes.saturating_add(incoming_bytes)
            <= self.hot_bytes
            && self
                .inner
                .insert(&hot_ns, key_tokens, &tree_pages, Some(snapshot.clone()))
                .is_ok();
        if inserted_hot {
            drop(self.inner.match_prefix(&hot_ns, key_tokens, now_ms));
            self.record_tracked_entry(key_tokens, now_ms, kind);
            self.stats.stores = self.stats.stores.saturating_add(1);
        }

        match cold_mode {
            ColdPersistMode::Skip => {}
            ColdPersistMode::Defer => {
                if inserted_hot {
                    if let Some(state) = self.cold.as_mut() {
                        if !state
                            .deferred_persists
                            .iter()
                            .any(|t| t.as_slice() == key_tokens)
                        {
                            if state.deferred_persists.len() >= DEFERRED_PERSIST_CAP {
                                state.deferred_persists.pop_front();
                                self.stats.deferred_persist_drops =
                                    self.stats.deferred_persist_drops.saturating_add(1);
                            }
                            state.deferred_persists.push_back(key_tokens.to_vec());
                        }
                    }
                } else {
                    let cold_ns = self.cold_namespace(key_tokens);
                    self.persist_pages_and_snapshot_to_cold(
                        &cold_ns,
                        key_tokens,
                        &tree_pages,
                        snapshot,
                        false,
                        cold_unix_ms(),
                    );
                }
            }
        }
        depth
    }
}

// ---------------------------------------------------------------------------
// Text streaming with UTF-8 assembly and StopString holdback
// ---------------------------------------------------------------------------

enum StreamPushResult {
    Continue,
    StopMatched { matched_stop: String },
    Cancelled,
}

struct CloverTextStreamer {
    pending_utf8: Vec<u8>,
    emitted_text: String,
    emitted_len: usize,
    stops: Vec<String>,
    max_stop_len: usize,
}

impl CloverTextStreamer {
    fn new(stops: Vec<String>) -> Self {
        let max_stop_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            pending_utf8: Vec::new(),
            emitted_text: String::new(),
            emitted_len: 0,
            stops,
            max_stop_len,
        }
    }

    fn push_bytes(&mut self, bytes: &[u8], job: &Job) -> StreamPushResult {
        self.pending_utf8.extend_from_slice(bytes);
        let valid_prefix = valid_utf8_prefix_len(&self.pending_utf8);
        if valid_prefix > 0 {
            let s = String::from_utf8_lossy(&self.pending_utf8[..valid_prefix]).into_owned();
            self.pending_utf8.drain(..valid_prefix);
            self.emitted_text.push_str(&s);
        }

        if !self.stops.is_empty() {
            if let Some((stop_idx, stop_str)) = find_earliest_stop(&self.emitted_text, &self.stops)
            {
                if stop_idx > self.emitted_len {
                    let _ =
                        job.send_chunk(self.emitted_text[self.emitted_len..stop_idx].to_string());
                    self.emitted_len = stop_idx;
                }
                return StreamPushResult::StopMatched {
                    matched_stop: stop_str,
                };
            }
            let safe_end = self
                .emitted_text
                .len()
                .saturating_sub(self.max_stop_len.saturating_sub(1));
            let safe_end = floor_char_boundary(&self.emitted_text, safe_end);
            if safe_end > self.emitted_len {
                if !job.send_chunk(self.emitted_text[self.emitted_len..safe_end].to_string()) {
                    return StreamPushResult::Cancelled;
                }
                self.emitted_len = safe_end;
            }
        } else if self.emitted_text.len() > self.emitted_len {
            if !job.send_chunk(self.emitted_text[self.emitted_len..].to_string()) {
                return StreamPushResult::Cancelled;
            }
            self.emitted_len = self.emitted_text.len();
        }
        StreamPushResult::Continue
    }

    fn flush(&mut self, job: &Job, reason: FinishReason) {
        if matches!(reason, FinishReason::StopString | FinishReason::Cancelled) {
            return;
        }
        if !self.pending_utf8.is_empty() {
            let tail = String::from_utf8_lossy(&self.pending_utf8).into_owned();
            self.pending_utf8.clear();
            self.emitted_text.push_str(&tail);
        }
        if self.emitted_text.len() > self.emitted_len {
            let _ = job.send_chunk(self.emitted_text[self.emitted_len..].to_string());
            self.emitted_len = self.emitted_text.len();
        }
    }
}

fn valid_utf8_prefix_len(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(err) => {
            if err.error_len().is_some() {
                // Invalid UTF-8 byte sequence: advance past the invalid bytes so
                // `from_utf8_lossy` replaces them cleanly rather than stalling.
                err.valid_up_to() + err.error_len().unwrap_or(1)
            } else {
                // Incomplete multi-byte sequence at tail: hold back for next token.
                err.valid_up_to()
            }
        }
    }
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut pos = idx.min(s.len());
    while pos > 0 && !s.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<(usize, String)> {
    let mut best: Option<(usize, &str)> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(stop.as_str()) {
            match best {
                None => best = Some((pos, stop.as_str())),
                Some((best_pos, _)) if pos < best_pos => best = Some((pos, stop.as_str())),
                _ => {}
            }
        }
    }
    best.map(|(pos, s)| (pos, s.to_string()))
}

// ---------------------------------------------------------------------------
// Per-request self-speculative telemetry & continuous batching lane state
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone, Copy)]
struct CloverSpecMetrics {
    rounds: usize,
    draft_tokens: usize,
    accepted_tokens: usize,
    emitted_tokens: usize,
}

impl CloverSpecMetrics {
    fn emit_summary(&self, spec: &CloverSpecConfig, prompt_tokens: usize, out_tokens: usize) {
        if self.rounds == 0 {
            return;
        }
        let accept_rate = if self.draft_tokens > 0 {
            self.accepted_tokens as f64 / self.draft_tokens as f64
        } else {
            0.0
        };
        let mean_toks = self.emitted_tokens as f64 / self.rounds as f64;
        let mode = match spec.accept_mode {
            VerifyAcceptMode::Entropy => "entropy",
            VerifyAcceptMode::Exact => "exact",
        };
        metal::log_info!(
            metal::log::LogDomain::Speculative,
            model = clover::MODEL_TYPE,
            "clover self-spec summary: mode={mode} e={} w={} rounds={} accept_rate={:.1}% mean_toks/round={:.2} (accepted={}/{}, prompt={}, out={})",
            spec.verify_top_k,
            spec.width,
            self.rounds,
            accept_rate * 100.0,
            mean_toks,
            self.accepted_tokens,
            self.draft_tokens,
            prompt_tokens,
            out_tokens
        );
    }
}

struct PendingColdClover {
    job: Job,
    prompt_tokens: Vec<u32>,
    ram_hit: Option<CloverCheckpoint>,
    resolution: SamplingResolution,
    effective_banned: BTreeSet<u32>,
    has_custom_bans_or_min_p: bool,
    penalty: CloverPenaltyState,
    max_new_tokens: usize,
    exhausted_reason: FinishReason,
    seed: u64,
    thinking_state: Option<ThinkingBudgetState>,
    streamer: CloverTextStreamer,
    deadline: Instant,
    adopt_issued: bool,
}

struct PrefillClover {
    job: Job,
    session: CloverSession,
    prompt_tokens: Vec<u32>,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    cursor: usize,
    store_depth: usize,
    planned_checkpoints: VecDeque<usize>,
    resolution: SamplingResolution,
    effective_banned: BTreeSet<u32>,
    has_custom_bans_or_min_p: bool,
    penalty: CloverPenaltyState,
    max_new_tokens: usize,
    exhausted_reason: FinishReason,
    seed: u64,
    thinking_state: Option<ThinkingBudgetState>,
    streamer: CloverTextStreamer,
    overtaken: u32,
}

enum PrefillSlot {
    PendingColdAdopt(PendingColdClover),
    Running(PrefillClover),
}

struct ActiveCloverLane {
    job: Job,
    session: CloverSession,
    prompt_tokens_len: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    pending_token: u32,
    pending_think_close: bool,
    params: SamplingParams,
    effective_banned: BTreeSet<u32>,
    has_custom_bans_or_min_p: bool,
    penalty: CloverPenaltyState,
    max_new_tokens: usize,
    exhausted_reason: FinishReason,
    generated_tokens: usize,
    #[cfg(feature = "acceptance")]
    generated_ids: Vec<u32>,
    seed: u64,
    sample_step: u64,
    spec_round_idx: u64,
    thinking_state: Option<ThinkingBudgetState>,
    streamer: CloverTextStreamer,
    spec_metrics: CloverSpecMetrics,
    finished: bool,
}

impl ActiveCloverLane {
    fn thinking_budget_close_within(&self, width: usize) -> bool {
        let Some(ref state) = self.thinking_state else {
            return false;
        };
        if state.has_pending_close() || state.needs_immediate_close() {
            return true;
        }
        if !state.is_in_thinking() {
            return false;
        }
        let remaining_budget = state
            .budget()
            .saturating_sub(state.thinking_tokens_emitted());
        remaining_budget <= width
    }
}

// ---------------------------------------------------------------------------
// CloverResident
// ---------------------------------------------------------------------------

struct CloverResident {
    model: CloverModel,
    layout: CloverStateLayout,
    engine_cfg: CloverEngineConfig,
    info: EngineInfo,
    tokenizer: CloverTokenizer,
    chat_template: Template,
    startup_overrides: SamplingOverrides,
    model_defaults: SamplingOverrides,
    ignore_model_generation_config: bool,
    eos_set: BTreeSet<u32>,
    eos_vec: Vec<u32>,
    im_end_token_id: Option<u32>,
    mask_eos_on_ignore_eos: bool,
    thinking_boundary: Option<ThinkingBoundary>,
    think_end_token_id: Option<u32>,
    prefix_cache: CloverPrefixCache,
    expert_hotset: Option<ExpertHotsetTracker>,
    planned_uma_bytes: u64,
    prompt_token_cache: Mutex<VecDeque<(u64, Vec<u32>)>>,
    memory_guard: MemoryGuard,
    prefill_latency: PrefillLatencyTracker,
    spec_tau_16_ewma: Option<f64>,
    spec_tau_rounds: usize,
    session_pool: Vec<CloverSession>,
    #[cfg(test)]
    decode_forward_count: usize,
}

impl Drop for CloverResident {
    fn drop(&mut self) {
        self.maybe_save_expert_hotset(true);
        self.prefix_cache.shutdown_cold();
    }
}

/// Load a `clover_moe` checkpoint on the execution thread and build a [`CloverResident`].
pub(crate) fn load_clover_with_pressure_and_options(
    directory: &Path,
    config: &EngineConfig,
    explicit_cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<Box<dyn Resident>, EngineError> {
    config.validate()?;

    let model_cfg =
        CloverMoeConfig::from_dir(directory).map_err(|err| EngineError::Model(err.to_string()))?;
    let gen_cfg = CloverGenerationConfig::from_dir(directory)
        .map_err(|err| EngineError::Model(err.to_string()))?;
    if let Some(ref gc) = gen_cfg {
        gc.validate(model_cfg.vocab_size)
            .map_err(|err| EngineError::Model(err.to_string()))?;
    }

    // Resolve and validate Clover self-speculative & penalty controls BEFORE allocating GPU memory.
    let engine_cfg = CloverEngineConfig::resolve_from_env(&model_cfg, &options)?;

    // Validate startup banned tokens against the model vocabulary before opening weights.
    config
        .overrides
        .validate_banned("EngineConfig.overrides", model_cfg.vocab_size)
        .map_err(|err| EngineError::InvalidConfig(err.to_string()))?;

    let tokenizer = CloverTokenizer::open_dir(directory)?;
    let chat_template = Template::open_directory(directory).map_err(EngineError::Model)?;

    let context = config.context.min(model_cfg.max_position_embeddings);
    let max_lanes = config.max_concurrency.clamp(1, MAX_BATCH_LANES);
    let page_size = config
        .prefix_cache
        .as_ref()
        .map_or(DEFAULT_KV_PAGE_SIZE, |pc| pc.page_size.max(1));

    let attn_layers = model_cfg
        .layer_types
        .iter()
        .filter(|&&lt| lt == CloverLayerType::FullAttention)
        .count();

    let kv_layout = KvPoolLayout::new(
        config.kv_format,
        attn_layers,
        page_size,
        model_cfg.num_key_value_heads,
        model_cfg.head_dim,
    )
    .map_err(|err| EngineError::Device(err.to_string()))?;
    let slot_bytes = kv_layout.slot_bytes().max(1);

    let pool_pages = if let Some(bytes) = config.kv_pool_bytes {
        Some(((bytes as usize) / slot_bytes).max(1))
    } else {
        let active_pages_per_lane = context.div_ceil(page_size).saturating_add(2);
        let active_pages = active_pages_per_lane.saturating_mul(max_lanes.max(2));
        let hot_pages = config
            .prefix_cache
            .as_ref()
            .map_or(0, |pc| (pc.hot_bytes as usize) / slot_bytes);
        Some(active_pages.saturating_add(hot_pages).max(4))
    };

    let cached_state_fmt = match options.cached_state_format {
        CachedStateFormat::Exact => CloverCachedStateFormat::ExactF32,
        CachedStateFormat::Int8 => CloverCachedStateFormat::Int8B32,
    };
    let layout = CloverStateLayout::new(
        &model_cfg,
        context,
        page_size,
        config.kv_format,
        cached_state_fmt,
    )
    .map_err(|err| EngineError::Model(err.to_string()))?;

    let streaming_hint = !matches!(
        options.expert_residency,
        ExpertResidencyPolicy::ForceResident
    );
    let weights = CloverWeights::open_with_options(
        directory,
        CloverLoadOptions {
            streaming_experts: streaming_hint,
        },
    )
    .map_err(|err| EngineError::Model(err.to_string()))?;
    let weights_key = weights.weight_identity().to_string();

    let cold_dir = explicit_cold
        .as_ref()
        .map(|c| c.root.as_path())
        .or_else(|| {
            config
                .prefix_cache
                .as_ref()
                .and_then(|pc| pc.cold_dir.as_deref())
        });
    let startup_hotset = if let Some(base_root) = cold_dir {
        if streaming_hint {
            let salt = config
                .prefix_cache
                .as_ref()
                .map_or("clover", |pc| pc.salt.as_str());
            let ns_digest_hex =
                hex_lower(&layout.namespace_digest(clover::MODEL_TYPE, &weights_key, salt));
            let scoped_root = base_root.join(ns_digest_hex);
            load_startup_hotset_profile(
                options.expert_residency,
                Some(base_root),
                std::slice::from_ref(&scoped_root),
                &weights_key,
                model_cfg.num_hidden_layers,
                model_cfg.num_experts,
                model_cfg.num_experts_per_tok,
            )
        } else {
            None
        }
    } else {
        None
    };

    let runtime_opts = CloverRuntimeOptions {
        kv_format: config.kv_format,
        page_size,
        max_context: context,
        pool_pages,
        activation_format: config.activation_format,
        expert_residency: options.expert_residency,
        disable_private_weights: false,
        extra_kernels: &[],
    };
    let mut model = CloverModel::from_weights_with_residency(
        &weights,
        runtime_opts,
        options.auto_expert_pool_cap_bytes,
        startup_hotset.as_ref(),
    )
    .map_err(|err| EngineError::Device(err.to_string()))?;
    drop(weights);

    if config.gpu_keepalive {
        model
            .device()
            .start_gpu_keepalive()
            .map_err(|err| EngineError::Device(err.to_string()))?;
    }

    // Resolve EOS union: config.json ∪ generation_config.json ∪ tokenizer special tokens.
    let mut eos_set = BTreeSet::new();
    for &id in &model_cfg.eos_token_ids {
        if (id as usize) < model_cfg.vocab_size {
            eos_set.insert(id);
        }
    }
    if let Some(ref gc) = gen_cfg {
        for &id in &gc.eos_token_ids {
            if (id as usize) < model_cfg.vocab_size {
                eos_set.insert(id);
            }
        }
    }
    let im_end_token_id = tokenizer
        .id_of("<|im_end|>")
        .filter(|&id| (id as usize) < model_cfg.vocab_size);
    if let Some(id) = im_end_token_id {
        eos_set.insert(id);
    }
    if let Some(id) = tokenizer
        .id_of("<|endoftext|>")
        .filter(|&id| (id as usize) < model_cfg.vocab_size)
    {
        eos_set.insert(id);
    }
    let eos_vec: Vec<u32> = eos_set.iter().copied().collect();

    // Resolve ThinkingBoundary (`<think>` / `</think>`).
    let think_open_id = tokenizer
        .id_of("<think>")
        .filter(|&id| (id as usize) < model_cfg.vocab_size);
    let think_end_token_id = tokenizer
        .id_of("</think>")
        .or_else(|| gen_cfg.as_ref().and_then(|gc| gc.dllm_think_end_token_id))
        .filter(|&id| (id as usize) < model_cfg.vocab_size);
    let thinking_boundary = think_end_token_id.map(|close_id| {
        let close_inject = tokenizer
            .encode("\n</think>\n\n")
            .ok()
            .filter(|ids| !ids.is_empty() && ids.contains(&close_id))
            .unwrap_or_else(|| vec![close_id]);
        ThinkingBoundary::from_qwen3_5(think_open_id, close_id, close_inject)
    });

    // Build model-level SamplingOverrides from generation_config.json (respecting
    // `ignore_model_generation_config` and `GENIE_CLOVER_PENALTIES=off`).
    let model_defaults = build_model_sampling_defaults(
        gen_cfg.as_ref(),
        config.ignore_model_generation_config,
        engine_cfg.penalties_enabled,
    );
    let startup_sampling = SamplingResolution::resolve(
        &SamplingOverrides::default(),
        &config.overrides,
        &model_defaults,
    )
    .params;

    let mut prefix_cache = if let Some(ref pc_cfg) = config.prefix_cache {
        let mut cache =
            CloverPrefixCache::new(pc_cfg, layout.clone(), weights_key.clone(), max_lanes)?;
        cache.open_cold(pc_cfg, explicit_cold.as_ref(), options.cold_dir_optional)?;
        cache
    } else {
        CloverPrefixCache::disabled(layout.clone())
    };

    let expert_hotset = init_hotset_tracker_and_prewarm(
        clover::MODEL_TYPE,
        model.is_moe_streamed(),
        options.expert_residency,
        prefix_cache.cold_root(),
        &weights_key,
        Some((
            model_cfg.num_hidden_layers,
            model_cfg.num_experts,
            model_cfg.num_experts_per_tok,
        )),
        startup_hotset.as_ref(),
        |profile| match model.prewarm_expert_hotset(profile) {
            Ok(count) => count,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Metal,
                    model = clover::MODEL_TYPE,
                    "expert-hotset prewarm failed ({err}); continuing cold"
                );
                0
            }
        },
    );
    let rb = model.resident_bytes();
    let prefix_hot_budget = config.prefix_cache.as_ref().map_or(0u64, |pc| pc.hot_bytes);
    let planned_uma_bytes = rb
        .gpu_weight_bytes
        .saturating_add(rb.moe_pool_bytes)
        .saturating_add(rb.kv_pool_bytes)
        .saturating_add(rb.scratch_bytes)
        .saturating_add(prefix_hot_budget);

    // Emit unified structured startup banner.
    let speculative_summary = match &engine_cfg.spec {
        Some(spec) => SpeculativeSummary::SelfSpec {
            accept_mode: match spec.accept_mode {
                VerifyAcceptMode::Entropy => "entropy".to_string(),
                VerifyAcceptMode::Exact => "exact".to_string(),
            },
            width: spec.width,
            verify_top_k: spec.verify_top_k,
            coreset_top_p: spec
                .coreset_enabled
                .then(|| format!("{:.2}", spec.coreset_top_p)),
            penalties: if engine_cfg.penalties_enabled {
                "on".to_string()
            } else {
                "off".to_string()
            },
        },
        None => SpeculativeSummary::Off {
            reason: if options.disable_speculative {
                "disabled (--no-speculative)".to_string()
            } else {
                "block_size < 2".to_string()
            },
        },
    };
    let prefix_cache_summary = if let Some(ref pc_cfg) = config.prefix_cache {
        PrefixCacheSummary::On {
            page_size: layout.page_size(),
            hot_budget_bytes: pc_cfg.hot_bytes,
            cold_tier: prefix_cache.cold_root().map(|p| p.display().to_string()),
        }
    } else {
        PrefixCacheSummary::Off
    };

    StartupEntryLog {
        device: DeviceSummary::from_device(model.device()),
        model: ModelSummary {
            model_type: clover::MODEL_TYPE.to_string(),
            topology: ModelTopology::SparseMoe,
            context,
            concurrency: config.max_concurrency,
        },
        precision: PrecisionSummary {
            weight_format: detect_weight_format(directory),
            kv_format: config.kv_format.as_str().to_string(),
            activation_format: config.activation_format.to_string(),
        },
        prefill_acceleration: PrefillAccelerationSummary::gpu_non_dense(),
        experts: Some(ExpertResidencySummary::from_residency_plan(
            model.residency_plan(),
        )),
        ple: None,
        speculative: speculative_summary,
        prefix_cache: prefix_cache_summary,
    }
    .emit();

    let info = EngineInfo {
        hidden_size: model_cfg.hidden_size,
        num_hidden_layers: model_cfg.num_hidden_layers,
        full_attention_layers: attn_layers,
        vocab_size: model_cfg.vocab_size,
        context,
        max_context: model_cfg.max_position_embeddings,
        queue_capacity: config.queue_capacity,
        max_concurrency: config.max_concurrency,
        sampling: startup_sampling,
        eos_token_ids: eos_vec.clone(),
        device_name: model.device().name(),
    };

    let prefill_latency = PrefillLatencyTracker::new(CLOVER_CONTENDED_DECODE_GAP_MS)
        .with_min_contended_rows(CLOVER_MIN_CONTENDED_CHUNK_ROWS)
        .with_long_kv_decode_gap_target_ms(CLOVER_LONG_KV_CONTENDED_DECODE_GAP_MS)
        .with_long_kv_min_contended_rows(CLOVER_LONG_KV_MIN_CONTENDED_CHUNK_ROWS);

    // Ensure any pre-existing cold state is primed cleanly.
    prefix_cache.poll_cold(cold_unix_ms());

    Ok(Box::new(CloverResident {
        model,
        layout,
        engine_cfg,
        info,
        tokenizer,
        chat_template,
        startup_overrides: config.overrides.clone(),
        model_defaults,
        ignore_model_generation_config: config.ignore_model_generation_config,
        eos_set,
        eos_vec,
        im_end_token_id,
        mask_eos_on_ignore_eos: options.mask_eos_on_ignore_eos,
        thinking_boundary,
        think_end_token_id,
        prefix_cache,
        expert_hotset,
        planned_uma_bytes,
        prompt_token_cache: Mutex::new(VecDeque::with_capacity(PROMPT_TOKEN_CACHE_CAP)),
        memory_guard: MemoryGuard::new(pressure),
        prefill_latency,
        spec_tau_16_ewma: None,
        spec_tau_rounds: 0,
        session_pool: Vec::new(),
        #[cfg(test)]
        decode_forward_count: 0,
    }))
}

fn build_model_sampling_defaults(
    gen_cfg: Option<&CloverGenerationConfig>,
    ignore_generation_config: bool,
    penalties_enabled: bool,
) -> SamplingOverrides {
    if ignore_generation_config {
        return SamplingOverrides::default();
    }
    let Some(gc) = gen_cfg else {
        return SamplingOverrides::default();
    };
    SamplingOverrides {
        temperature: Some(gc.temperature),
        top_k: gc.top_k.map(|k| i32::try_from(k).unwrap_or(i32::MAX)),
        top_p: Some(gc.top_p),
        min_p: None,
        repetition_penalty: penalties_enabled.then_some(gc.repetition_penalty),
        presence_penalty: penalties_enabled.then_some(gc.presence_penalty),
        frequency_penalty: penalties_enabled.then_some(gc.frequency_penalty),
        banned_tokens: None,
        suffix_repetition_length: None,
        do_sample: Some(gc.do_sample),
    }
}

impl CloverResident {
    fn checkout_session(&mut self) -> Result<CloverSession, GenerationError> {
        if let Some(mut sess) = self.session_pool.pop() {
            sess.reset();
            return Ok(sess);
        }
        self.model
            .create_session(self.info.context)
            .map_err(|err| GenerationError::Device(err.to_string()))
    }

    fn recycle_session(&mut self, mut session: CloverSession) {
        session.reset();
        let cap = self.info.max_concurrency.clamp(1, MAX_BATCH_LANES);
        if self.session_pool.len() < cap {
            self.session_pool.push(session);
        }
    }

    fn render_request(&self, request: &GenerationRequest) -> Result<String, GenerationError> {
        if let Some(ref prompt) = request.prompt {
            return Ok(prompt.clone());
        }
        if request.messages.is_empty() {
            return Err(invalid("request must supply either prompt or messages"));
        }

        let mut turns = Vec::with_capacity(request.messages.len());
        for message in &request.messages {
            if message
                .content
                .parts()
                .iter()
                .any(|part| matches!(part, ContentPart::Visual(_)))
            {
                return Err(GenerationError::Unsupported(
                    "clover_moe is text-only and does not accept image or frame inputs".to_string(),
                ));
            }
            let role = match message.role {
                Role::System => TemplateRole::System,
                Role::User => TemplateRole::User,
                Role::Assistant => TemplateRole::Assistant,
                Role::Tool => TemplateRole::Tool,
            };
            let calls: Vec<TemplateToolCall> = message
                .tool_calls
                .iter()
                .map(|call| {
                    TemplateToolCall::new(
                        call.id.clone(),
                        call.name.clone(),
                        call.arguments.clone(),
                    )
                })
                .collect();
            let content = if message.content.says_nothing() && !calls.is_empty() {
                None
            } else {
                Some(message.content.to_render()?)
            };
            turns.push(Turn {
                role,
                content,
                reasoning_content: message.reasoning_content.clone(),
                tool_calls: calls,
                tool_call_id: message.tool_call_id.clone(),
            });
        }

        let options = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: request.enable_thinking,
            reasoning_effort: request.reasoning_effort.clone(),
            tools: request
                .tools
                .iter()
                .map(|tool| ToolDefinition::new(tool.to_wire_json()))
                .collect(),
            vision: None,
            tool_choice: match request.tool_choice {
                None if request.tools.is_empty() => TemplateToolChoice::None,
                None => TemplateToolChoice::Auto,
                Some(ToolChoice::None) => TemplateToolChoice::None,
                Some(ToolChoice::Auto) => TemplateToolChoice::Auto,
                Some(ToolChoice::Required) => TemplateToolChoice::Required,
                Some(ToolChoice::Named(ref name)) => TemplateToolChoice::Named(name.clone()),
            },
        };

        self.chat_template
            .render(&turns, &options)
            .map_err(|err| GenerationError::InvalidRequest(err.to_string()))
    }

    fn build_penalty_state(
        &self,
        request: &GenerationRequest,
        resolved: &SamplingResolution,
        prompt_tokens: &[u32],
    ) -> Result<CloverPenaltyState, GenerationError> {
        let base = if self.engine_cfg.penalties_enabled && !self.ignore_model_generation_config {
            self.model.generation_config().cloned().unwrap_or_default()
        } else {
            CloverGenerationConfig::default()
        };
        let is_chat = request.prompt.is_none();
        let thinking_enabled = self.thinking_boundary.as_ref().is_some_and(|b| {
            b.starts_in_thinking_for_prompt(is_chat, request.enable_thinking, prompt_tokens)
        });
        let dllm_length_penalty = if self.engine_cfg.penalties_enabled && !request.ignore_eos {
            base.dllm_length_penalty
        } else {
            0.0
        };
        let dllm_think_end_token_id = base.dllm_think_end_token_id.or(self.think_end_token_id);
        let dllm_think_end_bias =
            if self.engine_cfg.penalties_enabled && dllm_think_end_token_id.is_some() {
                base.dllm_think_end_bias
            } else {
                0.0
            };
        let stop_token_ids = if request.ignore_eos {
            Vec::new()
        } else {
            self.eos_vec.clone()
        };

        let params = CloverPenaltyParams {
            presence_penalty: resolved.params.presence_penalty,
            frequency_penalty: resolved.params.frequency_penalty,
            repetition_penalty: resolved.params.repetition_penalty,
            dllm_length_penalty,
            dllm_length_penalty_start: base.dllm_length_penalty_start,
            dllm_length_penalty_window: base.dllm_length_penalty_window,
            dllm_think_end_bias,
            dllm_think_end_start: base.dllm_think_end_start,
            dllm_think_end_window: base.dllm_think_end_window,
            dllm_think_end_token_id,
            thinking_enabled,
            stop_token_ids,
        };
        CloverPenaltyState::new(params, self.info.vocab_size)
            .map_err(|err| GenerationError::InvalidRequest(err.to_string()))
    }

    fn plan_checkpoints(
        &self,
        prompt_tokens: &[u32],
        restored_depth: usize,
        store_depth: usize,
    ) -> VecDeque<usize> {
        if !self.prefix_cache.is_enabled() || store_depth <= restored_depth {
            return VecDeque::new();
        }
        let page_size = self.prefix_cache.page_size();
        let mut depths: BTreeSet<usize> = BTreeSet::new();

        // Turn boundaries (`<|im_end|>`) aligned to page_size.
        if let Some(im_end) = self.im_end_token_id {
            for (idx, &tok) in prompt_tokens[..store_depth].iter().enumerate() {
                if tok == im_end {
                    let aligned = ((idx + 1) / page_size) * page_size;
                    if aligned > restored_depth && aligned < store_depth {
                        depths.insert(aligned);
                    }
                }
            }
        }

        // Periodic 4096-token checkpoints for long prefills.
        let mut periodic = ((restored_depth / COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS) + 1)
            * COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS;
        while periodic < store_depth {
            let aligned = (periodic / page_size) * page_size;
            if aligned > restored_depth && aligned < store_depth {
                depths.insert(aligned);
            }
            periodic = periodic.saturating_add(COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS);
        }

        // Keep at most MAX_INTERMEDIATE_CHECKPOINTS evenly spaced intermediates.
        let mut intermediates: Vec<usize> = depths.into_iter().collect();
        if intermediates.len() > MAX_INTERMEDIATE_CHECKPOINTS {
            let step = intermediates.len() as f64 / MAX_INTERMEDIATE_CHECKPOINTS as f64;
            let mut pruned = Vec::with_capacity(MAX_INTERMEDIATE_CHECKPOINTS);
            for i in 0..MAX_INTERMEDIATE_CHECKPOINTS {
                let pick = ((i as f64 + 0.5) * step).floor() as usize;
                let val = intermediates[pick.min(intermediates.len() - 1)];
                if pruned.last() != Some(&val) {
                    pruned.push(val);
                }
            }
            intermediates = pruned;
        }

        let mut queue: VecDeque<usize> = intermediates.into_iter().collect();
        queue.push_back(store_depth);
        queue
    }

    fn admit_job(&mut self, job: Job, has_active_decode: bool) -> Option<PrefillSlot> {
        job.mark_started();
        if let Err(err) = job.request.validate() {
            job.fail(err);
            return None;
        }
        if let Err(err) = job
            .request
            .sampling
            .validate_banned("GenerationRequest.sampling", self.info.vocab_size)
        {
            job.fail(err);
            return None;
        }
        if job.request.messages.iter().any(|m| {
            m.content
                .parts()
                .iter()
                .any(|p| matches!(p, ContentPart::Visual(_)))
        }) {
            job.fail(GenerationError::Unsupported(
                "clover_moe is text-only and does not accept image or frame inputs".to_string(),
            ));
            return None;
        }
        if job.is_cancelled() {
            job.finish(Outcome::new(FinishReason::Cancelled, 0, 0, None));
            return None;
        }

        let prompt_fp = fingerprint_request_prompt(&job.request);
        let cached_prompt_tokens = {
            let mut guard = self
                .prompt_token_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard
                .iter()
                .position(|(fp, _)| *fp == prompt_fp)
                .and_then(|idx| guard.remove(idx).map(|(_, toks)| toks))
        };
        let prompt_tokens = match cached_prompt_tokens {
            Some(ids) => ids,
            None => {
                let rendered = match self.render_request(&job.request) {
                    Ok(s) => s,
                    Err(err) => {
                        job.fail(err);
                        return None;
                    }
                };
                match self.tokenizer.encode(&rendered) {
                    Ok(ids) => ids,
                    Err(err) => {
                        job.fail(err);
                        return None;
                    }
                }
            }
        };

        if prompt_tokens.is_empty() {
            job.fail(invalid("rendered prompt produced zero tokens"));
            return None;
        }
        if prompt_tokens.len() >= self.info.context {
            job.fail(GenerationError::PromptTooLong {
                prompt_tokens: prompt_tokens.len(),
                context: self.info.context,
            });
            return None;
        }

        let resolution = SamplingResolution::resolve(
            &job.request.sampling,
            &self.startup_overrides,
            &self.model_defaults,
        );
        let mask_id = self.model.config().mask_token_id;
        let has_caller_bans = !resolution.banned_tokens.is_empty();
        let mask_eos = self.mask_eos_on_ignore_eos && job.request.ignore_eos;
        let has_custom_bans_or_min_p = has_caller_bans || resolution.params.min_p > 0.0 || mask_eos;

        let mut effective_banned: BTreeSet<u32> =
            resolution.banned_tokens.iter().copied().collect();
        effective_banned.insert(mask_id);
        if mask_eos {
            for &eos_id in &self.eos_set {
                effective_banned.insert(eos_id);
            }
        }

        let penalty = match self.build_penalty_state(&job.request, &resolution, &prompt_tokens) {
            Ok(p) => p,
            Err(err) => {
                job.fail(err);
                return None;
            }
        };
        job.mark_admitted();

        let remaining_ctx = self.info.context.saturating_sub(prompt_tokens.len());
        let requested_max = job.request.max_tokens.map(|m| m as usize);
        let max_new_tokens = requested_max.unwrap_or(remaining_ctx).min(remaining_ctx);
        let exhausted_reason = if requested_max.is_some_and(|m| m <= remaining_ctx) {
            FinishReason::MaxTokens
        } else {
            FinishReason::ContextFull
        };
        let seed = resolve_sampling_seed(job.request.seed);
        let stops = job.request.stop.clone().unwrap_or_default();
        let streamer = CloverTextStreamer::new(stops);

        let is_chat = job.request.prompt.is_none();
        let thinking_state = self.thinking_boundary.as_ref().and_then(|boundary| {
            boundary.build_budget_state(
                is_chat,
                job.request.enable_thinking,
                job.request.thinking_budget,
                &prompt_tokens,
            )
        });

        let ram_hit = self.prefix_cache.match_hot(&prompt_tokens);
        let ram_depth = ram_hit.as_ref().map_or(0, |c| c.token_count);

        if let Some(timeout) = self
            .prefix_cache
            .cold_deeper_timeout(&prompt_tokens, ram_depth)
        {
            if has_active_decode {
                return Some(PrefillSlot::PendingColdAdopt(PendingColdClover {
                    job,
                    prompt_tokens,
                    ram_hit,
                    resolution,
                    effective_banned,
                    has_custom_bans_or_min_p,
                    penalty,
                    max_new_tokens,
                    exhausted_reason,
                    seed,
                    thinking_state,
                    streamer,
                    deadline: Instant::now() + timeout,
                    adopt_issued: false,
                }));
            }
            let deadline = Instant::now() + timeout;
            let mut issued = false;
            let pool = Arc::clone(self.model.kv_pool());
            let cold_hit = loop {
                if job.is_cancelled() {
                    job.finish(Outcome::new(FinishReason::Cancelled, 0, 0, None));
                    return None;
                }
                match self.prefix_cache.poll_async_cold_adopt(
                    &prompt_tokens,
                    ram_depth,
                    deadline,
                    &mut issued,
                    &pool,
                ) {
                    AsyncColdAdoptPoll::Restored(ckpt) => break Some(ckpt),
                    AsyncColdAdoptPoll::Fallback => break None,
                    AsyncColdAdoptPoll::Pending => {
                        std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
                    }
                }
            };
            let chosen = cold_hit.or(ram_hit);
            return self.build_running_prefill(
                job,
                prompt_tokens,
                chosen,
                resolution,
                effective_banned,
                has_custom_bans_or_min_p,
                penalty,
                max_new_tokens,
                exhausted_reason,
                seed,
                thinking_state,
                streamer,
            );
        }

        self.build_running_prefill(
            job,
            prompt_tokens,
            ram_hit,
            resolution,
            effective_banned,
            has_custom_bans_or_min_p,
            penalty,
            max_new_tokens,
            exhausted_reason,
            seed,
            thinking_state,
            streamer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_running_prefill(
        &mut self,
        job: Job,
        prompt_tokens: Vec<u32>,
        hit: Option<CloverCheckpoint>,
        resolution: SamplingResolution,
        effective_banned: BTreeSet<u32>,
        has_custom_bans_or_min_p: bool,
        penalty: CloverPenaltyState,
        max_new_tokens: usize,
        exhausted_reason: FinishReason,
        seed: u64,
        thinking_state: Option<ThinkingBudgetState>,
        streamer: CloverTextStreamer,
    ) -> Option<PrefillSlot> {
        let mut session = match self.checkout_session() {
            Ok(s) => s,
            Err(err) => {
                job.fail(err);
                return None;
            }
        };
        let mut cached_tokens = 0usize;
        if let Some(ckpt) = hit {
            let attach_ok =
                attach_physical_pages(&mut session, &self.layout, &ckpt.pages, ckpt.token_count)
                    .and_then(|()| restore_gdn_state(&mut session, &self.layout, &ckpt.gdn));
            match attach_ok {
                Ok(()) => {
                    cached_tokens = ckpt.token_count;
                    if ckpt.from_cold {
                        metal::log_debug!(
                            metal::log::LogDomain::Cache,
                            model = clover::MODEL_TYPE,
                            "restored Clover prefix ({cached_tokens} tokens) from SSD cold tier"
                        );
                    }
                }
                Err(err) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = clover::MODEL_TYPE,
                        "failed restoring Clover prefix checkpoint ({err}); falling back to cold prefill"
                    );
                    session.reset();
                }
            }
        }
        let page_size = self.prefix_cache.page_size();
        let store_depth = if self.prefix_cache.is_enabled() {
            ((prompt_tokens.len().saturating_sub(1)) / page_size) * page_size
        } else {
            0
        };
        let planned_checkpoints = self.plan_checkpoints(&prompt_tokens, cached_tokens, store_depth);
        Some(PrefillSlot::Running(PrefillClover {
            job,
            session,
            prompt_tokens,
            cached_tokens,
            cache_creation_tokens: 0,
            cursor: cached_tokens,
            store_depth,
            planned_checkpoints,
            resolution,
            effective_banned,
            has_custom_bans_or_min_p,
            penalty,
            max_new_tokens,
            exhausted_reason,
            seed,
            thinking_state,
            streamer,
            overtaken: 0,
        }))
    }

    fn poll_pending_cold_slots(
        &mut self,
        prefilling: &mut VecDeque<PrefillSlot>,
        intake: &mut ContinuousIntake<'_>,
    ) {
        let pool = Arc::clone(self.model.kv_pool());
        let mut idx = 0usize;
        while idx < prefilling.len() {
            let cancelled = matches!(
                &prefilling[idx],
                PrefillSlot::PendingColdAdopt(p) if p.job.is_cancelled()
            );
            if cancelled {
                if let Some(PrefillSlot::PendingColdAdopt(p)) = prefilling.remove(idx) {
                    let events = Arc::clone(&p.job.events);
                    p.job
                        .finish(Outcome::new(FinishReason::Cancelled, 0, 0, None));
                    intake.forget_job(&events);
                }
                continue;
            }
            let transition = if let PrefillSlot::PendingColdAdopt(ref mut p) = prefilling[idx] {
                let ram_depth = p.ram_hit.as_ref().map_or(0, |c| c.token_count);
                match self.prefix_cache.poll_async_cold_adopt(
                    &p.prompt_tokens,
                    ram_depth,
                    p.deadline,
                    &mut p.adopt_issued,
                    &pool,
                ) {
                    AsyncColdAdoptPoll::Pending => None,
                    AsyncColdAdoptPoll::Restored(ckpt) => Some(Some(ckpt)),
                    AsyncColdAdoptPoll::Fallback => Some(None),
                }
            } else {
                None
            };
            if let Some(cold_opt) = transition {
                if let Some(PrefillSlot::PendingColdAdopt(p)) = prefilling.remove(idx) {
                    let events = Arc::clone(&p.job.events);
                    let chosen = cold_opt.or(p.ram_hit);
                    if let Some(running) = self.build_running_prefill(
                        p.job,
                        p.prompt_tokens,
                        chosen,
                        p.resolution,
                        p.effective_banned,
                        p.has_custom_bans_or_min_p,
                        p.penalty,
                        p.max_new_tokens,
                        p.exhausted_reason,
                        p.seed,
                        p.thinking_state,
                        p.streamer,
                    ) {
                        prefilling.insert(idx, running);
                        idx += 1;
                    } else {
                        intake.forget_job(&events);
                    }
                    continue;
                }
            }
            idx += 1;
        }
    }

    fn try_step_prefill_batch(
        &mut self,
        prefilling: &mut VecDeque<PrefillSlot>,
        active: &mut Vec<ActiveCloverLane>,
        intake: &mut ContinuousIntake<'_>,
        time_debt: &mut TimeDebtController,
    ) -> bool {
        let mut eligible_indices = Vec::new();
        let mut total_rows = 0usize;
        for (i, slot) in prefilling.iter().enumerate() {
            let PrefillSlot::Running(pre) = slot else {
                continue;
            };
            if !pre.planned_checkpoints.is_empty() {
                continue;
            }
            let rem = pre.prompt_tokens.len().saturating_sub(pre.cursor);
            if (1..=CLOVER_SHORT_BATCH_PREFILL_MAX_ROWS).contains(&rem)
                && total_rows + rem <= CLOVER_PREFILL_COLD_CHUNK_ROWS
                && eligible_indices.len() < MAX_BATCH_LANES
            {
                eligible_indices.push(i);
                total_rows += rem;
            }
        }
        if eligible_indices.len() < 2 {
            return false;
        }

        // Remove eligible slots in descending index order so indices stay valid.
        let mut batch: Vec<PrefillClover> = Vec::with_capacity(eligible_indices.len());
        for &idx in eligible_indices.iter().rev() {
            if let Some(PrefillSlot::Running(pre)) = prefilling.remove(idx) {
                batch.push(pre);
            }
        }
        batch.reverse();

        // Proactively reclaim KV pages for the batch.
        let page_size = self.prefix_cache.page_size();
        let needed_pages: usize = batch
            .iter()
            .map(|p| {
                p.prompt_tokens
                    .len()
                    .div_ceil(page_size)
                    .saturating_sub(p.session.allocated_pages())
            })
            .sum();
        if needed_pages > 0 {
            let pool = Arc::clone(self.model.kv_pool());
            self.prefix_cache
                .reclaim_for_pool_headroom(&pool, needed_pages, &[]);
        }

        let start = Instant::now();
        let result = {
            let mut lanes: Vec<CloverPrefillLane<'_>> = batch
                .iter_mut()
                .map(|p| CloverPrefillLane {
                    session: &mut p.session,
                    tokens: &p.prompt_tokens[p.cursor..],
                })
                .collect();
            self.model
                .forward_prefill_lanes(&mut lanes, CloverLogitMode::LastRowPerLane)
        };
        let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
        if !active.is_empty() {
            time_debt.record_contended_prefill(elapsed_ms);
        }
        self.prefill_latency
            .observe_at_kv(total_rows, 0, elapsed_ms);

        let vocab = self.info.vocab_size;
        match result {
            Ok(all_logits) => {
                for (lane_idx, mut pre) in batch.into_iter().enumerate() {
                    pre.cursor = pre.prompt_tokens.len();
                    let row = all_logits[lane_idx * vocab..(lane_idx + 1) * vocab].to_vec();
                    self.finalize_completed_prefill(pre, row, active, intake);
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for pre in batch {
                    let events = Arc::clone(&pre.job.events);
                    pre.job.fail(GenerationError::Device(msg.clone()));
                    self.recycle_session(pre.session);
                    intake.forget_job(&events);
                }
            }
        }
        true
    }

    fn select_running_prefill_index(&self, prefilling: &VecDeque<PrefillSlot>) -> Option<usize> {
        let mut best: Option<(usize, usize, bool)> = None;
        for (idx, slot) in prefilling.iter().enumerate() {
            let PrefillSlot::Running(pre) = slot else {
                continue;
            };
            let rem = pre.prompt_tokens.len().saturating_sub(pre.cursor);
            let forced_fifo = pre.overtaken >= MAX_PREFILL_OVERTAKES;
            match best {
                None => best = Some((idx, rem, forced_fifo)),
                Some((_, best_rem, best_forced)) => {
                    if (forced_fifo && !best_forced)
                        || (forced_fifo == best_forced && rem < best_rem)
                    {
                        best = Some((idx, rem, forced_fifo));
                    }
                }
            }
        }
        best.map(|(idx, _, _)| idx)
    }

    fn step_one_prefill(
        &mut self,
        prefilling: &mut VecDeque<PrefillSlot>,
        active: &mut Vec<ActiveCloverLane>,
        intake: &mut ContinuousIntake<'_>,
        time_debt: &mut TimeDebtController,
    ) -> bool {
        let Some(chosen_idx) = self.select_running_prefill_index(prefilling) else {
            return false;
        };

        // Increment overtake counter on older skipped running slots for anti-starvation.
        for (idx, slot) in prefilling.iter_mut().enumerate() {
            if idx < chosen_idx {
                if let PrefillSlot::Running(pre) = slot {
                    pre.overtaken = pre.overtaken.saturating_add(1);
                }
            }
        }

        let Some(PrefillSlot::Running(mut pre)) = prefilling.remove(chosen_idx) else {
            return false;
        };

        if pre.job.is_cancelled() {
            let events = Arc::clone(&pre.job.events);
            let outcome = Outcome::new(FinishReason::Cancelled, pre.prompt_tokens.len(), 0, None)
                .with_cache_usage(pre.cached_tokens, pre.cache_creation_tokens);
            pre.job.finish(outcome);
            self.recycle_session(pre.session);
            intake.forget_job(&events);
            return true;
        }

        let prompt_len = pre.prompt_tokens.len();
        let remaining = prompt_len.saturating_sub(pre.cursor);
        let contended = !active.is_empty();
        let mut chunk_rows = plan_contended_prefill_chunk_rows(
            &self.prefill_latency,
            pre.cursor,
            prompt_len,
            None,
            None,
            CLOVER_MIN_CONTENDED_CHUNK_ROWS,
            CLOVER_PREFILL_COLD_CHUNK_ROWS,
            contended,
        );
        if let Some(next_ckpt) = pre.planned_checkpoints.front().copied() {
            if next_ckpt > pre.cursor {
                chunk_rows = chunk_rows.min(next_ckpt - pre.cursor);
            }
        }
        chunk_rows = chunk_rows.clamp(1, remaining);

        let next_cursor = pre.cursor + chunk_rows;
        let is_final = next_cursor == prompt_len;
        let logit_mode = if is_final {
            CloverLogitMode::LastRowPerLane
        } else {
            CloverLogitMode::None
        };

        let page_size = self.prefix_cache.page_size();
        let needed_pages = next_cursor
            .div_ceil(page_size)
            .saturating_sub(pre.session.allocated_pages());
        if needed_pages > 0 {
            let pool = Arc::clone(self.model.kv_pool());
            self.prefix_cache.reclaim_for_pool_headroom(
                &pool,
                needed_pages,
                &pre.prompt_tokens[..next_cursor],
            );
        }

        let start = Instant::now();
        let res = self.model.forward_prefill(
            &mut pre.session,
            &pre.prompt_tokens[pre.cursor..next_cursor],
            logit_mode,
        );
        let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
        self.prefill_latency
            .observe_at_kv(chunk_rows, pre.cursor, elapsed_ms);
        if contended {
            time_debt.record_contended_prefill(elapsed_ms);
        }

        match res {
            Ok(logits) => {
                pre.cursor = next_cursor;
                // Capture planned checkpoint if reached.
                while pre
                    .planned_checkpoints
                    .front()
                    .is_some_and(|&d| d <= pre.cursor)
                {
                    let ckpt_depth = pre.planned_checkpoints.pop_front().unwrap();
                    if ckpt_depth == pre.cursor {
                        let is_prompt_boundary = ckpt_depth == pre.store_depth;
                        let kind = if is_prompt_boundary {
                            CloverPrefixEntryKind::Ordinary
                        } else {
                            CloverPrefixEntryKind::Checkpoint
                        };
                        let cold_mode = if is_prompt_boundary {
                            ColdPersistMode::Defer
                        } else {
                            ColdPersistMode::Skip
                        };
                        let stored = self.prefix_cache.capture_and_store(
                            &self.model,
                            &mut pre.session,
                            &pre.prompt_tokens,
                            kind,
                            cold_mode,
                        );
                        if stored > pre.cached_tokens {
                            pre.cache_creation_tokens = pre
                                .cache_creation_tokens
                                .max(stored.saturating_sub(pre.cached_tokens));
                        }
                    }
                }

                if is_final {
                    self.finalize_completed_prefill(pre, logits, active, intake);
                } else {
                    prefilling.insert(chosen_idx.min(prefilling.len()), PrefillSlot::Running(pre));
                }
            }
            Err(err) => {
                let events = Arc::clone(&pre.job.events);
                pre.job.fail(GenerationError::Device(err.to_string()));
                self.recycle_session(pre.session);
                intake.forget_job(&events);
            }
        }
        true
    }

    fn sample_ar_token(
        logits: &mut [f32],
        penalty: &CloverPenaltyState,
        params: SamplingParams,
        effective_banned: &BTreeSet<u32>,
        seed: u64,
        sample_step: &mut u64,
    ) -> Result<u32, GenerationError> {
        penalty
            .apply_to_logits(logits)
            .map_err(|err| GenerationError::Device(err.to_string()))?;
        for &ban_id in effective_banned {
            if let Some(slot) = logits.get_mut(ban_id as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
        if params.temperature == 0.0 {
            let best =
                CloverPenaltyState::greedy_argmax(logits).ok_or(GenerationError::NoCandidates)?;
            if !logits.get(best as usize).is_some_and(|v| v.is_finite()) {
                return Err(GenerationError::NoCandidates);
            }
            return Ok(best);
        }
        let step = *sample_step;
        *sample_step = sample_step.saturating_add(1);
        let input = sampling::reference::Input {
            logits,
            counts: &[],
            banned: effective_banned,
            params: sampling::Params {
                temperature: params.temperature,
                top_k: params.top_k,
                top_p: params.top_p,
                min_p: params.min_p,
                // CloverPenaltyState already applied Clover's response-only penalties.
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                suffix_repetition_length: 0,
            },
            seed,
            step,
        };
        sampling::reference::sample(&input).map_err(|_| GenerationError::NoCandidates)
    }

    fn finalize_completed_prefill(
        &mut self,
        pre: PrefillClover,
        mut logits: Vec<f32>,
        active: &mut Vec<ActiveCloverLane>,
        intake: &mut ContinuousIntake<'_>,
    ) {
        let events = Arc::clone(&pre.job.events);
        if pre.max_new_tokens == 0 {
            let outcome = Outcome::new(pre.exhausted_reason, pre.prompt_tokens.len(), 0, None)
                .with_cache_usage(pre.cached_tokens, pre.cache_creation_tokens);
            #[cfg(feature = "acceptance")]
            let outcome = outcome.with_token_ids(Vec::new());
            pre.job.finish(outcome);
            self.recycle_session(pre.session);
            intake.forget_job(&events);
            return;
        }
        if pre.job.is_cancelled() {
            let outcome = Outcome::new(FinishReason::Cancelled, pre.prompt_tokens.len(), 0, None)
                .with_cache_usage(pre.cached_tokens, pre.cache_creation_tokens);
            pre.job.finish(outcome);
            self.recycle_session(pre.session);
            intake.forget_job(&events);
            return;
        }

        let mut sample_step = 0u64;
        let tok_0 = match Self::sample_ar_token(
            &mut logits,
            &pre.penalty,
            pre.resolution.params,
            &pre.effective_banned,
            pre.seed,
            &mut sample_step,
        ) {
            Ok(tok) => tok,
            Err(err) => {
                pre.job.fail(err);
                self.recycle_session(pre.session);
                intake.forget_job(&events);
                return;
            }
        };

        let mut lane = ActiveCloverLane {
            job: pre.job,
            session: pre.session,
            prompt_tokens_len: pre.prompt_tokens.len(),
            cached_tokens: pre.cached_tokens,
            cache_creation_tokens: pre.cache_creation_tokens,
            pending_token: tok_0,
            pending_think_close: false,
            params: pre.resolution.params,
            effective_banned: pre.effective_banned,
            has_custom_bans_or_min_p: pre.has_custom_bans_or_min_p,
            penalty: pre.penalty,
            max_new_tokens: pre.max_new_tokens,
            exhausted_reason: pre.exhausted_reason,
            generated_tokens: 0,
            #[cfg(feature = "acceptance")]
            generated_ids: Vec::new(),
            seed: pre.seed,
            sample_step,
            spec_round_idx: 0,
            thinking_state: pre.thinking_state,
            streamer: pre.streamer,
            spec_metrics: CloverSpecMetrics::default(),
            finished: false,
        };

        if let Some(terminal) = self.emit_generated_token(&mut lane, tok_0, false) {
            self.finish_lane(lane, terminal, intake);
        } else {
            active.push(lane);
        }
    }

    fn emit_generated_token(
        &self,
        lane: &mut ActiveCloverLane,
        tok: u32,
        already_recorded_penalty: bool,
    ) -> Option<(FinishReason, Option<String>)> {
        // 1. Check EOS first: NEVER decode/emit EOS text.
        if !lane.job.request.ignore_eos && self.eos_set.contains(&tok) {
            return Some((FinishReason::Eos, None));
        }

        // 2. Record committed response token in per-request penalty state.
        if !already_recorded_penalty {
            lane.penalty.record_committed(tok);
        }

        // 3. Decode bytes, assemble UTF-8, and apply StopMatcher holdback.
        let bytes = self.tokenizer.decode_bytes(&[tok]).unwrap_or_default();
        match lane.streamer.push_bytes(&bytes, &lane.job) {
            StreamPushResult::Continue => {}
            StreamPushResult::StopMatched { matched_stop } => {
                lane.generated_tokens = lane.generated_tokens.saturating_add(1);
                #[cfg(feature = "acceptance")]
                lane.generated_ids.push(tok);
                return Some((FinishReason::StopString, Some(matched_stop)));
            }
            StreamPushResult::Cancelled => {
                return Some((FinishReason::Cancelled, None));
            }
        }

        // 4. Count emitted token.
        lane.generated_tokens = lane.generated_tokens.saturating_add(1);
        #[cfg(feature = "acceptance")]
        lane.generated_ids.push(tok);

        // 5. Update thinking budget tracker.
        if let Some(ref mut state) = lane.thinking_state {
            if matches!(state.observe_token(tok), ThinkingStepOutcome::TriggerClose) {
                lane.pending_think_close = true;
            }
        }

        // 6. Check max_tokens / context window exhaustion.
        if lane.generated_tokens >= lane.max_new_tokens {
            return Some((lane.exhausted_reason, None));
        }
        if lane.prompt_tokens_len + lane.generated_tokens >= self.info.context {
            return Some((FinishReason::ContextFull, None));
        }
        None
    }

    fn finish_lane(
        &mut self,
        mut lane: ActiveCloverLane,
        (reason, matched_stop): (FinishReason, Option<String>),
        intake: &mut ContinuousIntake<'_>,
    ) {
        lane.finished = true;
        lane.streamer.flush(&lane.job, reason);
        let events = Arc::clone(&lane.job.events);
        let outcome = Outcome::new(
            reason,
            lane.prompt_tokens_len,
            lane.generated_tokens,
            matched_stop,
        )
        .with_cache_usage(lane.cached_tokens, lane.cache_creation_tokens);
        #[cfg(feature = "acceptance")]
        let outcome = outcome.with_token_ids(lane.generated_ids);
        lane.job.finish(outcome);

        if spec_stats_enabled() {
            if let Some(ref spec) = self.engine_cfg.spec {
                lane.spec_metrics
                    .emit_summary(spec, lane.prompt_tokens_len, lane.generated_tokens);
            }
        }

        self.recycle_session(lane.session);
        intake.forget_job(&events);
        self.maybe_save_expert_hotset(false);
    }

    fn maybe_save_expert_hotset(&mut self, force_shutdown: bool) {
        let routed_tokens = self.model.streamed_routed_tokens();
        let model = &self.model;
        maybe_save_hotset(
            &mut self.expert_hotset,
            clover::MODEL_TYPE,
            routed_tokens,
            force_shutdown,
            |digest, min_tokens| model.export_expert_hotset(digest, min_tokens),
        );
    }

    fn observe_spec_round(&mut self, width: usize, emitted_tokens: usize) {
        if width <= 1 {
            return;
        }
        let emitted = (emitted_tokens as f64).clamp(1.0, width as f64);
        let eff_tau_16 = if width == MAX_SPEC_WIDTH {
            emitted
        } else {
            let denom = (width - 1).max(1) as f64;
            let num = (MAX_SPEC_WIDTH - 1) as f64;
            (1.0 + (emitted - 1.0) * (num / denom)).clamp(1.0, MAX_SPEC_WIDTH as f64)
        };
        self.spec_tau_rounds = self.spec_tau_rounds.saturating_add(1);
        let alpha = 1.0 / (self.spec_tau_rounds.min(MAX_SPEC_WIDTH) as f64);
        self.spec_tau_16_ewma = Some(match self.spec_tau_16_ewma {
            None => eff_tau_16,
            Some(prev) => prev * (1.0 - alpha) + eff_tau_16 * alpha,
        });
    }

    fn step_decode_lanes(
        &mut self,
        active: &mut Vec<ActiveCloverLane>,
        intake: &mut ContinuousIntake<'_>,
        time_debt: &mut TimeDebtController,
    ) {
        // 1. Cancel check before touching the GPU.
        let mut idx = 0usize;
        while idx < active.len() {
            if active[idx].job.is_cancelled() {
                let lane = active.remove(idx);
                self.finish_lane(lane, (FinishReason::Cancelled, None), intake);
            } else {
                idx += 1;
            }
        }
        if active.is_empty() {
            return;
        }

        // 2. Handle any lane with pending forced thinking-budget closure.
        let mut idx = 0usize;
        while idx < active.len() {
            if !active[idx].pending_think_close {
                idx += 1;
                continue;
            }
            let mut lane = active.remove(idx);
            lane.pending_think_close = false;
            let inject_tokens = lane
                .thinking_state
                .as_mut()
                .map(ThinkingBudgetState::take_pending_close)
                .filter(|v| !v.is_empty())
                .or_else(|| {
                    self.thinking_boundary
                        .as_ref()
                        .map(|b| b.close_inject_tokens.clone())
                })
                .unwrap_or_default();
            if inject_tokens.is_empty() {
                active.insert(idx, lane);
                idx += 1;
                continue;
            }
            // Feed `[pending_token, inject_tokens...]` into the session so state
            // advances past the pending token AND the injected close sequence.
            let mut feed = Vec::with_capacity(1 + inject_tokens.len());
            feed.push(lane.pending_token);
            let mut terminal: Option<(FinishReason, Option<String>)> = None;
            for &tok in &inject_tokens {
                feed.push(tok);
                if let Some(term) = self.emit_generated_token(&mut lane, tok, false) {
                    terminal = Some(term);
                    break;
                }
            }
            if let Some(term) = terminal {
                self.finish_lane(lane, term, intake);
                continue;
            }
            let room = self
                .info
                .context
                .saturating_sub(lane.session.committed_len());
            if feed.len() > room {
                self.finish_lane(lane, (FinishReason::ContextFull, None), intake);
                continue;
            }
            let page_size = self.prefix_cache.page_size();
            let needed = (lane.session.committed_len() + feed.len())
                .div_ceil(page_size)
                .saturating_sub(lane.session.allocated_pages());
            if needed > 0 {
                let pool = Arc::clone(self.model.kv_pool());
                self.prefix_cache
                    .reclaim_for_pool_headroom(&pool, needed, &[]);
            }
            match self.model.forward_prefill(
                &mut lane.session,
                &feed,
                CloverLogitMode::LastRowPerLane,
            ) {
                Ok(mut logits) => {
                    match Self::sample_ar_token(
                        &mut logits,
                        &lane.penalty,
                        lane.params,
                        &lane.effective_banned,
                        lane.seed,
                        &mut lane.sample_step,
                    ) {
                        Ok(next_tok) => {
                            if let Some(term) =
                                self.emit_generated_token(&mut lane, next_tok, false)
                            {
                                self.finish_lane(lane, term, intake);
                            } else {
                                lane.pending_token = next_tok;
                                active.insert(idx, lane);
                                idx += 1;
                            }
                        }
                        Err(err) => {
                            let events = Arc::clone(&lane.job.events);
                            lane.job.fail(err);
                            self.recycle_session(lane.session);
                            intake.forget_job(&events);
                        }
                    }
                }
                Err(err) => {
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(GenerationError::Device(err.to_string()));
                    self.recycle_session(lane.session);
                    intake.forget_job(&events);
                }
            }
        }
        if active.is_empty() {
            return;
        }

        // 3. Partition up to MAX_BATCH_LANES active lanes into self-spec groups (by width) vs AR.
        let step_count = active.len().min(MAX_BATCH_LANES);
        let step_lanes: Vec<ActiveCloverLane> = active.drain(..step_count).collect();
        let target_width = self.engine_cfg.spec.map_or(1, |base_spec| {
            select_optimal_spec_width(
                &self.model.geometry(),
                step_count,
                self.spec_tau_16_ewma,
                &base_spec,
                self.engine_cfg.spec_width_pinned,
            )
        });
        let mut spec_groups: BTreeMap<usize, Vec<ActiveCloverLane>> = BTreeMap::new();
        let mut ar_lanes: Vec<ActiveCloverLane> = Vec::new();

        for lane in step_lanes {
            let eligible_width = (target_width >= 2)
                .then_some(self.engine_cfg.spec)
                .flatten()
                .and_then(|_base_spec| {
                    if lane.has_custom_bans_or_min_p
                        || lane.thinking_budget_close_within(target_width)
                    {
                        return None;
                    }
                    let context_room = self
                        .info
                        .context
                        .saturating_sub(lane.session.committed_len());
                    let remaining_max = lane.max_new_tokens.saturating_sub(lane.generated_tokens);
                    let w = target_width.min(context_room).min(remaining_max);
                    (w >= 2).then_some(w)
                });
            if let Some(w) = eligible_width {
                spec_groups.entry(w).or_default().push(lane);
            } else {
                ar_lanes.push(lane);
            }
        }

        let mut survivors: Vec<ActiveCloverLane> = Vec::with_capacity(step_count);

        // 4. Execute grouped `self_spec_round_batch` calls.
        if let Some(base_spec) = self.engine_cfg.spec {
            let page_size = self.prefix_cache.page_size();
            for (width, mut group) in spec_groups {
                let needed_pages: usize = group
                    .iter()
                    .map(|l| {
                        (l.session.committed_len() + width)
                            .div_ceil(page_size)
                            .saturating_sub(l.session.allocated_pages())
                    })
                    .sum();
                if needed_pages > 0 {
                    let pool = Arc::clone(self.model.kv_pool());
                    self.prefix_cache
                        .reclaim_for_pool_headroom(&pool, needed_pages, &[]);
                }

                let round_spec = CloverSpecConfig { width, ..base_spec };
                let start = Instant::now();
                let batch_res = {
                    let mut spec_inputs: Vec<CloverSpecLane<'_>> = group
                        .iter_mut()
                        .map(|lane| {
                            let sampling = if lane.params.temperature == 0.0 {
                                CloverVerifySampling::Greedy
                            } else {
                                let rng_seed = splitmix64(lane.seed ^ lane.spec_round_idx);
                                lane.spec_round_idx = lane.spec_round_idx.saturating_add(1);
                                CloverVerifySampling::Stochastic {
                                    temperature: lane.params.temperature,
                                    top_k: lane.params.top_k.max(0) as usize,
                                    top_p: lane.params.top_p,
                                    rng_seed,
                                }
                            };
                            CloverSpecLane {
                                session: &mut lane.session,
                                pending_token: lane.pending_token,
                                penalty: &mut lane.penalty,
                                sampling,
                            }
                        })
                        .collect();
                    self.model
                        .self_spec_round_batch(&mut spec_inputs, &round_spec)
                };
                let round_ms = start.elapsed().as_secs_f64() * 1_000.0;
                self.prefill_latency.observe_decode_round_ms(round_ms);
                time_debt.record_decode_round(round_ms);
                #[cfg(test)]
                {
                    self.decode_forward_count += 1;
                }

                match batch_res {
                    Ok(outcomes) => {
                        for (mut lane, outcome) in group.into_iter().zip(outcomes) {
                            self.observe_spec_round(width, outcome.emitted_tokens.len());
                            lane.spec_metrics.rounds += 1;
                            lane.spec_metrics.draft_tokens += width.saturating_sub(1);
                            lane.spec_metrics.accepted_tokens += outcome.accepted_count;
                            lane.spec_metrics.emitted_tokens += outcome.emitted_tokens.len();

                            let mut terminal = None;
                            for &tok in &outcome.emitted_tokens {
                                if let Some(term) = self.emit_generated_token(&mut lane, tok, true)
                                {
                                    terminal = Some(term);
                                    break;
                                }
                            }
                            if let Some(term) = terminal {
                                self.finish_lane(lane, term, intake);
                            } else {
                                lane.pending_token = outcome.next_pending_token;
                                survivors.push(lane);
                            }
                        }
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        for lane in group {
                            let events = Arc::clone(&lane.job.events);
                            lane.job.fail(GenerationError::Device(msg.clone()));
                            self.recycle_session(lane.session);
                            intake.forget_job(&events);
                        }
                    }
                }
            }
        }

        // 5. Execute `forward_ar_batch` (`width = 1`) for AR / fallback lanes.
        if !ar_lanes.is_empty() {
            let page_size = self.prefix_cache.page_size();
            let needed_pages: usize = ar_lanes
                .iter()
                .map(|l| {
                    (l.session.committed_len() + 1)
                        .div_ceil(page_size)
                        .saturating_sub(l.session.allocated_pages())
                })
                .sum();
            if needed_pages > 0 {
                let pool = Arc::clone(self.model.kv_pool());
                self.prefix_cache
                    .reclaim_for_pool_headroom(&pool, needed_pages, &[]);
            }

            let start = Instant::now();
            let batch_res = {
                let mut ar_inputs: Vec<CloverArLane<'_>> = ar_lanes
                    .iter_mut()
                    .map(|lane| CloverArLane {
                        session: &mut lane.session,
                        token: lane.pending_token,
                    })
                    .collect();
                self.model.forward_ar_batch(&mut ar_inputs)
            };
            let round_ms = start.elapsed().as_secs_f64() * 1_000.0;
            self.prefill_latency.observe_decode_round_ms(round_ms);
            time_debt.record_decode_round(round_ms);
            #[cfg(test)]
            {
                self.decode_forward_count += 1;
            }

            let vocab = self.info.vocab_size;
            match batch_res {
                Ok(mut all_logits) => {
                    for (i, mut lane) in ar_lanes.into_iter().enumerate() {
                        let start = i.saturating_mul(vocab);
                        let end = start.saturating_add(vocab);
                        let Some(row) = all_logits.get_mut(start..end) else {
                            let events = Arc::clone(&lane.job.events);
                            lane.job.fail(GenerationError::Device(format!(
                                "AR batch logits slice {start}..{end} out of bounds (len={})",
                                all_logits.len()
                            )));
                            self.recycle_session(lane.session);
                            intake.forget_job(&events);
                            continue;
                        };
                        match Self::sample_ar_token(
                            row,
                            &lane.penalty,
                            lane.params,
                            &lane.effective_banned,
                            lane.seed,
                            &mut lane.sample_step,
                        ) {
                            Ok(tok) => {
                                if let Some(term) = self.emit_generated_token(&mut lane, tok, false)
                                {
                                    self.finish_lane(lane, term, intake);
                                } else {
                                    lane.pending_token = tok;
                                    survivors.push(lane);
                                }
                            }
                            Err(err) => {
                                let events = Arc::clone(&lane.job.events);
                                lane.job.fail(err);
                                self.recycle_session(lane.session);
                                intake.forget_job(&events);
                            }
                        }
                    }
                }
                Err(err) => {
                    let msg = err.to_string();
                    for lane in ar_lanes {
                        let events = Arc::clone(&lane.job.events);
                        lane.job.fail(GenerationError::Device(msg.clone()));
                        self.recycle_session(lane.session);
                        intake.forget_job(&events);
                    }
                }
            }
        }

        // Preserve round-robin fairness when > MAX_BATCH_LANES are active.
        active.extend(survivors);
    }

    fn apply_memory_pressure(&mut self, preserve_prefixes: &[&[u32]]) {
        let Some(action) = self.memory_guard.enforce(None) else {
            return;
        };
        match action {
            ShedAction::TrimWarn(_) => {
                let _ = self
                    .prefix_cache
                    .evict_warn_bytes(WARN_MAX_SHED_BYTES, preserve_prefixes);
            }
            ShedAction::ClearCritical(_) => {
                self.prefix_cache.clear_critical();
            }
        }
    }
}

impl Resident for CloverResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn planned_uma_bytes(&self) -> Option<u64> {
        Some(self.planned_uma_bytes)
    }

    fn run(&mut self, job: Job) {
        let mut empty = ContinuousIntake::empty();
        self.run_continuous(vec![job], &mut empty);
    }

    fn run_group(&mut self, jobs: Vec<Job>) {
        let mut empty = ContinuousIntake::empty();
        self.run_continuous(jobs, &mut empty);
    }

    fn is_lpm_enabled(&self) -> bool {
        self.prefix_cache.is_enabled()
    }

    fn prefix_affinity(&self, request: &GenerationRequest) -> PrefixAffinity {
        if !self.prefix_cache.is_enabled() {
            return PrefixAffinity::default();
        }
        let Ok(rendered) = self.render_request(request) else {
            return PrefixAffinity::default();
        };
        let Ok(tokens) = self.tokenizer.encode(&rendered) else {
            return PrefixAffinity::default();
        };
        let matched_tokens = self.prefix_cache.probe_match_len(&tokens);
        let page_size = self.prefix_cache.page_size();
        let prefix_hash = if tokens.len() >= page_size {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            tokens[..page_size].hash(&mut hasher);
            hasher.finish()
        } else {
            0
        };
        let fp = fingerprint_request_prompt(request);
        let mut cache = self
            .prompt_token_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if cache.len() >= PROMPT_TOKEN_CACHE_CAP {
            cache.pop_front();
        }
        cache.push_back((fp, tokens));
        PrefixAffinity {
            matched_tokens,
            prefix_hash,
        }
    }

    fn on_memory_pressure(&mut self) {
        self.apply_memory_pressure(&[]);
    }

    fn run_continuous(&mut self, first_batch: Vec<Job>, intake: &mut ContinuousIntake<'_>) {
        let max_slots = self.info.max_concurrency.max(1);
        let mut prefilling: VecDeque<PrefillSlot> = VecDeque::new();
        let mut active: Vec<ActiveCloverLane> = Vec::new();
        let mut time_debt = TimeDebtController::new(DEFAULT_DECODE_SHARE);

        for job in first_batch {
            let events = Arc::clone(&job.events);
            if let Some(slot) = self.admit_job(job, !active.is_empty()) {
                prefilling.push_back(slot);
            } else {
                intake.forget_job(&events);
            }
        }

        while !prefilling.is_empty() || !active.is_empty() {
            let preserve_prefixes: Vec<&[u32]> = prefilling
                .iter()
                .map(|slot| match slot {
                    PrefillSlot::PendingColdAdopt(p) => p.prompt_tokens.as_slice(),
                    PrefillSlot::Running(p) => p.prompt_tokens.as_slice(),
                })
                .collect();
            self.apply_memory_pressure(&preserve_prefixes);
            self.prefix_cache.poll_cold(cold_unix_ms());

            // Admit waiting jobs up to `max_slots` capacity.
            let in_flight = prefilling.len() + active.len();
            if in_flight < max_slots {
                let incoming = intake.try_admit(self, max_slots - in_flight);
                for job in incoming {
                    let events = Arc::clone(&job.events);
                    if let Some(slot) = self.admit_job(job, !active.is_empty()) {
                        prefilling.push_back(slot);
                    } else {
                        intake.forget_job(&events);
                    }
                }
            }

            // Advance any pending async ColdTier adoptions without stalling decode.
            if prefilling
                .iter()
                .any(|s| matches!(s, PrefillSlot::PendingColdAdopt(_)))
            {
                self.poll_pending_cold_slots(&mut prefilling, intake);
            }

            time_debt.drop_if_uncontended(!active.is_empty());

            let has_running_prefill = prefilling
                .iter()
                .any(|s| matches!(s, PrefillSlot::Running(_)));

            if !active.is_empty() && (!has_running_prefill || time_debt.owes_decode()) {
                self.step_decode_lanes(&mut active, intake, &mut time_debt);
                continue;
            }

            if has_running_prefill {
                if !self.try_step_prefill_batch(
                    &mut prefilling,
                    &mut active,
                    intake,
                    &mut time_debt,
                ) {
                    self.step_one_prefill(&mut prefilling, &mut active, intake, &mut time_debt);
                }
                if !active.is_empty() {
                    self.step_decode_lanes(&mut active, intake, &mut time_debt);
                }
                continue;
            }

            if !active.is_empty() {
                self.step_decode_lanes(&mut active, intake, &mut time_debt);
                continue;
            }

            // Only PendingColdAdopt slots remain; sleep briefly before re-polling SSD.
            std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
        }

        self.prefix_cache.poll_cold(cold_unix_ms());
        self.prefix_cache.drain_deferred_cold_persists();
    }

    #[cfg(test)]
    fn decode_forwards(&self) -> usize {
        self.decode_forward_count
    }

    #[cfg(test)]
    fn kv_used_pages(&self) -> usize {
        self.model
            .kv_pool()
            .capacity_pages()
            .saturating_sub(self.model.kv_pool().free_pages())
    }
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fingerprint_request_prompt(request: &GenerationRequest) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    request.prompt.hash(&mut hasher);
    request.enable_thinking.hash(&mut hasher);
    request.reasoning_effort.hash(&mut hasher);
    request.messages.len().hash(&mut hasher);
    for m in &request.messages {
        std::mem::discriminant(&m.role).hash(&mut hasher);
        m.reasoning_content.hash(&mut hasher);
        m.tool_call_id.hash(&mut hasher);
        for part in m.content.parts() {
            if let ContentPart::Text(t) = part {
                t.as_str().hash(&mut hasher);
            }
        }
        m.tool_calls.len().hash(&mut hasher);
        for tc in &m.tool_calls {
            tc.id.hash(&mut hasher);
            tc.name.hash(&mut hasher);
            tc.arguments.to_string().hash(&mut hasher);
        }
    }
    request.tools.len().hash(&mut hasher);
    for t in &request.tools {
        t.name.hash(&mut hasher);
        t.description.hash(&mut hasher);
        t.parameters
            .as_ref()
            .map(ToString::to_string)
            .hash(&mut hasher);
    }
    match &request.tool_choice {
        None => 0u8.hash(&mut hasher),
        Some(ToolChoice::Auto) => 1u8.hash(&mut hasher),
        Some(ToolChoice::None) => 2u8.hash(&mut hasher),
        Some(ToolChoice::Required) => 3u8.hash(&mut hasher),
        Some(ToolChoice::Named(name)) => {
            4u8.hash(&mut hasher);
            name.hash(&mut hasher);
        }
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_spec() -> CloverSpecConfig {
        CloverSpecConfig {
            width: 16,
            accept_mode: VerifyAcceptMode::Entropy,
            entropy_ratio: DEFAULT_VERIFY_ENTROPY_RATIO,
            entropy_delta: DEFAULT_VERIFY_ENTROPY_DELTA,
            verify_top_k: 8,
            coreset_enabled: true,
            coreset_top_p: 0.9,
        }
    }

    fn sample_apple10_geometry(planar_trunk_resident: bool) -> CloverModelGeometry {
        CloverModelGeometry {
            dense_bytes_per_forward: 1_760_000_000,
            expert_bytes_per_layer_sum: 70_780_000,
            num_experts: 256,
            verifier_top_k: 8,
            hardware_tier: HardwareTier::TensorOps,
            planar_trunk_resident,
            is_moe_streamed: false,
        }
    }

    fn sample_apple8_geometry() -> CloverModelGeometry {
        CloverModelGeometry {
            dense_bytes_per_forward: 2_100_000_000,
            expert_bytes_per_layer_sum: 86_510_000,
            num_experts: 256,
            verifier_top_k: 8,
            hardware_tier: HardwareTier::HalfMma,
            planar_trunk_resident: false,
            is_moe_streamed: false,
        }
    }

    #[test]
    fn roofline_selector_c1_always_preserves_width16_and_pins() {
        let apple10 = sample_apple10_geometry(true);
        let apple8 = sample_apple8_geometry();
        let spec = sample_spec();

        for geom in [&apple10, &apple8] {
            // c = 1 never alters the default width=16 even with low observed EWMA.
            assert_eq!(select_optimal_spec_width(geom, 1, None, &spec, false), 16);
            assert_eq!(
                select_optimal_spec_width(geom, 1, Some(1.5), &spec, false),
                16
            );
            // Explicit `--speculative-max-proposals` pins the configured width across any concurrency.
            for c in [1usize, 2, 4, 8] {
                assert_eq!(
                    select_optimal_spec_width(geom, c, Some(2.0), &spec, true),
                    16
                );
            }
        }
    }

    #[test]
    fn roofline_selector_apple10_and_apple8_concurrency_schedule() {
        let apple10 = sample_apple10_geometry(true);
        let apple10_no_planar = sample_apple10_geometry(false);
        let apple8 = sample_apple8_geometry();
        let spec = sample_spec();

        // Coding regime (tau_16 ≈ 4.8): c=1 uses W=16; c=2,4,8 drop to batched AR (W=1).
        assert_eq!(
            select_optimal_spec_width(&apple10, 1, Some(4.8), &spec, false),
            16
        );
        assert_eq!(
            select_optimal_spec_width(&apple10, 2, Some(4.8), &spec, false),
            1
        );
        assert_eq!(
            select_optimal_spec_width(&apple10, 4, Some(4.8), &spec, false),
            1
        );
        assert_eq!(
            select_optimal_spec_width(&apple10, 8, Some(4.8), &spec, false),
            1
        );

        // Long-context high acceptance (tau_16 = 10.0): c=2 keeps W=16 (`M=32 <= 32/63`),
        // while c=4 and c=8 still converge to batched AR (`W=1`).
        assert_eq!(
            select_optimal_spec_width(&apple10, 2, Some(10.0), &spec, false),
            16
        );
        assert_eq!(
            select_optimal_spec_width(&apple10, 4, Some(10.0), &spec, false),
            1
        );
        assert_eq!(
            select_optimal_spec_width(&apple10, 8, Some(10.0), &spec, false),
            1
        );

        // Without planar Q6/Q8 resident on TensorOps, `admissible_max_spec_rows == 32`.
        assert_eq!(admissible_max_spec_rows(&apple10), 63);
        assert_eq!(admissible_max_spec_rows(&apple10_no_planar), 32);
        assert_eq!(
            select_optimal_spec_width(&apple10_no_planar, 2, Some(10.0), &spec, false),
            16
        );
        assert_eq!(
            select_optimal_spec_width(&apple10_no_planar, 4, Some(10.0), &spec, false),
            1
        );

        // Apple8 HalfMma geometry (`admissible_max_spec_rows == 32`): same physical law.
        assert_eq!(admissible_max_spec_rows(&apple8), 32);
        assert_eq!(
            select_optimal_spec_width(&apple8, 1, Some(4.8), &spec, false),
            16
        );
        assert_eq!(
            select_optimal_spec_width(&apple8, 2, Some(4.8), &spec, false),
            1
        );
        assert_eq!(
            select_optimal_spec_width(&apple8, 2, Some(10.0), &spec, false),
            16
        );
        assert_eq!(
            select_optimal_spec_width(&apple8, 4, Some(10.0), &spec, false),
            1
        );
        assert_eq!(
            select_optimal_spec_width(&apple8, 8, Some(10.0), &spec, false),
            1
        );
    }

    #[test]
    fn scale_tau_monotonic_and_clamped() {
        assert!((scale_tau_from_16(1.0, 8) - 1.0).abs() < 1e-9);
        assert!((scale_tau_from_16(16.0, 8) - 8.0).abs() < 1e-9);
        assert!((scale_tau_from_16(8.5, 8) - 4.5).abs() < 1e-9);
        assert!((scale_tau_from_16(4.8, 16) - 4.8).abs() < 1e-9);
        assert!((scale_tau_from_16(4.8, 1) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn fingerprint_distinguishes_tool_arguments_parameters_and_tool_choice() {
        use crate::request::{Message, Tool, ToolCall};
        use serde_json::json;

        let mut base = GenerationRequest::from_user("call a tool");
        base.tools = vec![Tool {
            name: "lookup".to_string(),
            description: Some("find record".to_string()),
            parameters: Some(json!({"type": "object", "properties": {"id": {"type": "string"}}})),
        }];
        base.tool_choice = Some(ToolChoice::Auto);

        let mut diff_params = base.clone();
        diff_params.tools[0].parameters =
            Some(json!({"type": "object", "properties": {"key": {"type": "integer"}}}));
        assert_ne!(
            fingerprint_request_prompt(&base),
            fingerprint_request_prompt(&diff_params),
            "different tool JSON schema parameters must not share a prompt fingerprint"
        );

        let mut diff_choice_req = base.clone();
        diff_choice_req.tool_choice = Some(ToolChoice::Required);
        let mut diff_choice_named_a = base.clone();
        diff_choice_named_a.tool_choice = Some(ToolChoice::Named("lookup".to_string()));
        let mut diff_choice_named_b = base.clone();
        diff_choice_named_b.tool_choice = Some(ToolChoice::Named("other".to_string()));
        assert_ne!(
            fingerprint_request_prompt(&base),
            fingerprint_request_prompt(&diff_choice_req)
        );
        assert_ne!(
            fingerprint_request_prompt(&diff_choice_named_a),
            fingerprint_request_prompt(&diff_choice_named_b)
        );

        let mut call_a = base.clone();
        let mut msg_a = Message::new(Role::Assistant, "");
        msg_a.tool_calls.push(ToolCall {
            id: "c1".to_string(),
            name: "lookup".to_string(),
            arguments: json!({"id": "alpha"}),
        });
        call_a.messages.push(msg_a);
        let mut call_b = base;
        let mut msg_b = Message::new(Role::Assistant, "");
        msg_b.tool_calls.push(ToolCall {
            id: "c1".to_string(),
            name: "lookup".to_string(),
            arguments: json!({"id": "beta"}),
        });
        call_b.messages.push(msg_b);
        assert_ne!(
            fingerprint_request_prompt(&call_a),
            fingerprint_request_prompt(&call_b),
            "different tool call arguments must not share a prompt fingerprint"
        );
    }
}
