//! Dynamic multi-model registry, two-level token-aware scheduler, and UMA-aware lifecycle manager.
//!
//! Backs both [`server::engine::ModelRouter`] (OpenAI / Anthropic inference routing)
//! and [`server::control::ControlHandler`] (local Unix Domain Socket management).
//!
//! Core invariants:
//! - **Empty-boot ready**: Genie can start with zero models attached or with
//!   persisted specs in `sleeping` state (0 GPU memory until requested).
//! - **Zero-overhead single-model fast path**: When the requested model is
//!   already `Loaded`, not draining, and no cold model queue is waiting,
//!   [`ModelManager::try_acquire_loaded`] completes inline in O(1) without
//!   `spawn_blocking` or queueing overhead.
//! - **Serialized Metal transitions**: At most one model executes Metal
//!   `Unloading` or `Loading` at any instant (`transition_in_flight`), and
//!   residency limits count `Loaded | Loading | Unloading` atomically so two
//!   heavy models can never race into UMA concurrently.
//! - **Post-active idle grace & amortized epochs**: When a resident model's
//!   active requests drop to zero before its epoch is amortized, a short
//!   post-active idle grace window (`DEFAULT_IDLE_SWITCH_GRACE = 5s`) keeps the
//!   model warm across multi-turn agent tool-execution gaps instead of thrashing
//!   SSD weights. Once idle past the grace window — or immediately (`0 ms`)
//!   after Smart Drain completes an amortized/fairness-bounded epoch — waiting
//!   cold models switch in without extra delay.
//! - **Round-trip amortization, Smart Drain & token-aware batch scheduling**: Under
//!   concurrent multi-model traffic, requests queue per model. Resident models
//!   amortize their measured unload+load switch cost (`T_switch`, including
//!   round-trip switch cost against waiting cold models) before entering
//!   Smart Drain (SGLang `LoRADrainer`-style anchor check admitting only short
//!   piggybacks that fit inside remaining in-flight time). At each switch point,
//!   the next cold model is chosen by starvation guard + dimensionless
//!   prefill/decode amortization + batch-fill + aging score, and up to
//!   `max_concurrency` queued requests are cohort-admitted together into Genie's
//!   L2 continuous-batching engine.
//! - **Idle sleep**: Idle-timeout reaping sleeps any idle loaded model once its
//!   `idle_timeout` (default `10m`, or `off`) elapses with zero active or queued
//!   requests, releasing Metal memory (and spilling live prefix leaves to SSD
//!   cold tier) until the next matching request wakes it on demand.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use server::control::{
    AttachProgressCallback, AttachProgressUpdate, AttachRequest, AttachResponse, ControlError,
    ControlHandler, ControlStatusResponse, DetachRequest, DetachResponse, ManagedModelInfo,
    ModelAgentMetadata,
};
use server::engine::{
    CancelToken, ModelEntry, ModelKind, ModelRouter, ModelRuntime, RequestTokenEstimate,
    ResolveModelError, ResolvedModel,
};
use server::parsers::OutputFormat;
use server::Limits;

use crate::models::resolve_genie_cache_root;

/// Environment variable overriding the local UDS control socket path.
pub const CONTROL_SOCKET_ENV: &str = "GENIE_CONTROL_SOCKET";

/// Environment variable overriding the persistent attached-model registry JSON path.
pub const MODEL_REGISTRY_ENV: &str = "GENIE_REGISTRY";

/// Environment variable setting the default idle sleep timeout (e.g. `10m`, `off`).
pub const IDLE_TIMEOUT_ENV: &str = "GENIE_IDLE_TIMEOUT";

/// Environment variable limiting how many models may reside in Metal memory simultaneously
/// (`1` by default, or `auto` for UMA-budgeted co-residency).
pub const MAX_LOADED_MODELS_ENV: &str = "GENIE_MAX_LOADED_MODELS";

/// Default idle sleep timeout for loaded models with no active or queued requests.
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(10 * 60);

/// Hard fairness ceiling on a single busy resident epoch before draining for waiting cold queues.
pub const DEFAULT_MAX_EPOCH_WINDOW: Duration = Duration::from_secs(60);

/// Post-active idle grace window before an un-drained resident model yields to a
/// waiting cold model, bridging multi-turn agent tool-execution gaps without
/// delaying switches for models that are already idle or have finished draining.
pub const DEFAULT_IDLE_SWITCH_GRACE: Duration = Duration::from_secs(5);

/// Target productive-to-switch amortization ratio while a resident model has continuous work
/// (`epoch_quantum = 2 * T_switch` yields >= 67% GPU duty cycle under heavy mixed contention).
const AMORTIZE_SWITCH_MULTIPLIER: f64 = 2.0;

/// Starvation-guard ceiling: if a waiting cold model is skipped this many switches in a row,
/// it enters the strict FIFO starvation-guard tier.
const MAX_SKIPPED_EPOCHS: usize = 3;

/// Initial switch-cost prior (ms) used only before the first real load measurement.
const INITIAL_SWITCH_MS_PRIOR: f64 = 2_000.0;

/// Numerical floor (ms) for switch-cost normalization so zero-delay mocks never divide by zero.
const MIN_MEASURED_SWITCH_MS: f64 = 1.0;

/// Compute-bound prefill cost weight (ms/token) for dimensionless work-vs-switch scoring.
const PREFILL_MS_PER_TOKEN: f64 = 0.5;

/// UMA memory-bandwidth-bound decode cost weight (ms/token) amortized across concurrent lanes.
const DECODE_MS_PER_TOKEN: f64 = 12.0;

/// Default single-request duration prior (ms) before the first request completes.
const INITIAL_REQUEST_MS_PRIOR: f64 = 100.0;

/// Poll interval while waiting in per-model queues so client disconnects and
/// amortization/fairness deadlines are observed promptly.
const WAKE_QUEUE_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Maximum number of models allowed to reside in Metal memory at the same time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaxLoadedModels {
    /// Strict cap on simultaneously resident models (default: `1`).
    Fixed(usize),
    /// Allow co-residency whenever combined physical UMA footprints fit in budget.
    Auto,
}

impl Default for MaxLoadedModels {
    fn default() -> Self {
        Self::Fixed(1)
    }
}

/// Parse `--max-loaded-models` / `GENIE_MAX_LOADED_MODELS` (`auto` or positive integer).
pub fn parse_max_loaded_models(raw: &str) -> Result<MaxLoadedModels, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return Err("--max-loaded-models must not be empty".to_string());
    }
    if trimmed == "auto" {
        return Ok(MaxLoadedModels::Auto);
    }
    let count: usize = trimmed.parse().map_err(|_| {
        format!("invalid --max-loaded-models '{raw}'; expected a positive integer (e.g. 1, 2) or 'auto'")
    })?;
    if count == 0 {
        return Err("--max-loaded-models must be at least 1 (or 'auto')".to_string());
    }
    Ok(MaxLoadedModels::Fixed(count))
}

/// Resolve the default control socket path (`$GENIE_CONTROL_SOCKET` or `~/.cache/genie/control.sock`).
pub fn default_control_socket_path() -> PathBuf {
    if let Ok(explicit) = std::env::var(CONTROL_SOCKET_ENV) {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    resolve_genie_cache_root()
        .unwrap_or_else(|| PathBuf::from(".cache/genie"))
        .join("control.sock")
}

/// Resolve the default persistent attached-model registry path
/// (`$GENIE_REGISTRY` or `~/.cache/genie/attached-models.json`).
pub fn default_registry_path() -> PathBuf {
    if let Ok(explicit) = std::env::var(MODEL_REGISTRY_ENV) {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    resolve_genie_cache_root()
        .unwrap_or_else(|| PathBuf::from(".cache/genie"))
        .join("attached-models.json")
}

/// Parse an idle timeout string (`10m`, `300s`, `1h`, `off`, `none`, `0`).
///
/// Returns `Ok(None)` when idle eviction is explicitly disabled (`off`/`none`/`0`).
pub fn parse_idle_timeout(raw: &str) -> Result<Option<Duration>, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return Err("idle timeout must not be empty".to_string());
    }
    if matches!(trimmed.as_str(), "off" | "none" | "never" | "0" | "0s") {
        return Ok(None);
    }
    if let Some(hours) = trimmed.strip_suffix('h') {
        let value: u64 = hours
            .trim()
            .parse()
            .map_err(|_| format!("invalid idle timeout '{raw}'"))?;
        return Ok((value > 0).then(|| Duration::from_secs(value.saturating_mul(3600))));
    }
    if let Some(mins) = trimmed.strip_suffix('m') {
        let value: u64 = mins
            .trim()
            .parse()
            .map_err(|_| format!("invalid idle timeout '{raw}'"))?;
        return Ok((value > 0).then(|| Duration::from_secs(value.saturating_mul(60))));
    }
    if let Some(secs) = trimmed.strip_suffix('s') {
        let value: u64 = secs
            .trim()
            .parse()
            .map_err(|_| format!("invalid idle timeout '{raw}'"))?;
        return Ok((value > 0).then(|| Duration::from_secs(value)));
    }
    let value: u64 = trimmed
        .parse()
        .map_err(|_| format!("invalid idle timeout '{raw}'; expected e.g. 10m, 300s, or off"))?;
    Ok((value > 0).then(|| Duration::from_secs(value)))
}

/// Persisted specification for one attached model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistedModelSpec {
    pub served_model_name: String,
    pub arguments: Vec<String>,
    pub created: u64,
    pub kind: ModelKind,
    /// `true` when `kind` was confirmed from local/cached files or a live wake;
    /// `false` for a freshly attached uncached `hf:` spec awaiting first wake.
    pub kind_verified: bool,
}

/// Metadata extracted cheaply during validation (without opening a Metal engine).
#[derive(Debug, Clone)]
pub struct ValidatedModelSpec {
    pub source_label: String,
    /// `Some(kind)` when inspected from a local directory or cached Hugging Face
    /// snapshot; `None` when the remote snapshot is not cached locally yet so a
    /// previously persisted kind can be retained until first wake.
    pub kind: Option<ModelKind>,
    pub default_context: Option<usize>,
    pub max_concurrency: usize,
    pub max_images: usize,
    pub output_format: OutputFormat,
    /// `Some(Some(d))` = explicit per-model idle timeout; `Some(None)` = explicitly disabled;
    /// `None` = inherit server default.
    pub idle_timeout_override: Option<Option<Duration>>,
    /// Additive capability and sampling metadata derived during validation.
    pub agent_metadata: ModelAgentMetadata,
}

/// Prepared on-disk model ready to open on Metal after UMA headroom check.
pub struct PreparedModel {
    pub kind: ModelKind,
    pub estimated_uma_bytes: u64,
    pub context: usize,
    pub max_concurrency: usize,
    pub max_images: usize,
    pub output_format: OutputFormat,
    pub agent_metadata: ModelAgentMetadata,
    pub opener: Box<dyn FnOnce() -> Result<LoadedModelHandle, String> + Send>,
}

/// Live loaded runtime handle plus teardown hook.
pub struct LoadedModelHandle {
    pub runtime: ModelRuntime,
    pub shutdown: Box<dyn FnOnce() + Send>,
    pub context: usize,
    pub max_concurrency: usize,
    pub max_images: usize,
    pub output_format: OutputFormat,
    pub estimated_uma_bytes: u64,
    pub agent_metadata: ModelAgentMetadata,
}

/// Model validation, preparation/download, and Metal loading seam.
///
/// Production code implements this using `hub::download_hf_specs_cancelable` and
/// `adapter::ResidentEngine::open_with_options`; unit tests plug in a fast
/// deterministic mock loader.
pub trait ModelLoader: Send + Sync {
    /// Validate per-model arguments without downloading weights or opening GPU.
    fn validate(
        &self,
        served_model_name: &str,
        arguments: &[String],
    ) -> Result<ValidatedModelSpec, String>;

    /// Like [`ModelLoader::validate`], additionally supplying the scheduler's
    /// tracked UMA footprint of currently loaded evictable models so sleeping
    /// registration can credit only genuinely reclaimable Genie bytes.
    fn validate_with_evictable_bytes(
        &self,
        served_model_name: &str,
        arguments: &[String],
        _evictable_uma_bytes: u64,
    ) -> Result<ValidatedModelSpec, String> {
        self.validate(served_model_name, arguments)
    }

    /// Ensure model weights are locally available (downloading HF repos if needed)
    /// and compute its physical UMA residency estimate prior to opening Metal.
    ///
    /// Implementations abort an in-flight download and return an error once
    /// `cancel` is set.
    fn prepare(
        &self,
        served_model_name: &str,
        arguments: &[String],
        cancel: &AtomicBool,
    ) -> Result<PreparedModel, String>;

    /// Like [`ModelLoader::prepare`], additionally forwarding live download/preparation
    /// status updates to `on_progress` when present (used by `genie attach --preload`).
    fn prepare_with_progress(
        &self,
        served_model_name: &str,
        arguments: &[String],
        cancel: &AtomicBool,
        _on_progress: Option<AttachProgressCallback>,
    ) -> Result<PreparedModel, String> {
        self.prepare(served_model_name, arguments, cancel)
    }

    /// Like [`ModelLoader::prepare_with_progress`], additionally supplying the
    /// tracked UMA footprint of other evictable resident models in this daemon
    /// for pre-eviction planning.
    fn prepare_with_progress_and_evictable_bytes(
        &self,
        served_model_name: &str,
        arguments: &[String],
        cancel: &AtomicBool,
        on_progress: Option<AttachProgressCallback>,
        _evictable_uma_bytes: u64,
    ) -> Result<PreparedModel, String> {
        self.prepare_with_progress(served_model_name, arguments, cancel, on_progress)
    }
}

/// Load persisted attached-model specs from `path` (missing file returns empty vec).
pub fn load_persisted_registry(path: &Path) -> Result<Vec<PersistedModelSpec>, String> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(path)
        .map_err(|err| format!("failed to read model registry '{}': {err}", path.display()))?;
    let value: Value = serde_json::from_str(&raw)
        .map_err(|err| format!("invalid JSON in model registry '{}': {err}", path.display()))?;
    let Some(models) = value.get("models").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(models.len());
    for item in models {
        let Some(name) = item.get("served_model_name").and_then(Value::as_str) else {
            continue;
        };
        let args: Vec<String> = item
            .get("arguments")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let created = item
            .get("created")
            .and_then(Value::as_u64)
            .unwrap_or_else(unix_now_secs);
        let kind: ModelKind = item
            .get("kind")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let kind_verified = item
            .get("kind_verified")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        out.push(PersistedModelSpec {
            served_model_name: name.to_string(),
            arguments: args,
            created,
            kind,
            kind_verified,
        });
    }
    Ok(out)
}

/// Atomically write persisted attached-model specs to `path`.
pub fn save_persisted_registry(path: &Path, specs: &[PersistedModelSpec]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|err| {
                format!(
                    "failed to create registry directory '{}': {err}",
                    parent.display()
                )
            })?;
        }
    }
    let items: Vec<Value> = specs
        .iter()
        .map(|spec| {
            json!({
                "served_model_name": spec.served_model_name,
                "arguments": spec.arguments,
                "created": spec.created,
                "kind": spec.kind,
                "kind_verified": spec.kind_verified,
            })
        })
        .collect();
    let payload = serde_json::to_string_pretty(&json!({
        "version": 1,
        "models": items,
    }))
    .map_err(|err| format!("failed to serialize model registry: {err}"))?;

    let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
    fs::write(&tmp_path, payload).map_err(|err| {
        format!(
            "failed to write temporary model registry '{}': {err}",
            tmp_path.display()
        )
    })?;
    fs::rename(&tmp_path, path).map_err(|err| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "failed to persist model registry '{}': {err}",
            path.display()
        )
    })
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResidencyPhase {
    Sleeping,
    Preparing,
    Loading,
    Loaded,
    Unloading,
}

impl ResidencyPhase {
    fn as_str(self) -> &'static str {
        match self {
            Self::Sleeping => "sleeping",
            Self::Preparing => "downloading",
            Self::Loading => "loading",
            Self::Loaded => "loaded",
            Self::Unloading => "unloading",
        }
    }
}

struct QueuedRequestEntry {
    ticket_id: u64,
    estimate: RequestTokenEstimate,
    enqueued_at: Instant,
    /// Marked `true` when the scheduler explicitly admits this ticket in a batch
    /// cohort so its waiting thread can claim a lease immediately on wakeup.
    admitted: bool,
}

struct ActiveLeaseMeta {
    lease_id: u64,
    started_at: Instant,
    est_duration_ms: f64,
}

struct ManagedModelSlot {
    spec: PersistedModelSpec,
    source_label: String,
    kind: ModelKind,
    kind_verified: bool,
    phase: ResidencyPhase,
    generation: u64,
    /// Set while `detach_model` or `attach_model(--replace)` is draining active
    /// leases prior to unloading so no new leases or wakes enter this slot.
    pending_removal: bool,
    /// Set by removal to abort the in-flight `prepare()` download of this slot.
    prepare_cancel: CancelToken,
    active_leases: Vec<ActiveLeaseMeta>,
    waiting: VecDeque<QueuedRequestEntry>,
    runtime: Option<ModelRuntime>,
    shutdown: Option<Box<dyn FnOnce() + Send>>,
    context: Option<usize>,
    max_concurrency: usize,
    max_images: usize,
    output_format: OutputFormat,
    agent_metadata: ModelAgentMetadata,
    /// Current resident UMA footprint (`0` when sleeping so `genie ps` shows `-`).
    estimated_uma_bytes: u64,
    /// Last measured UMA footprint remembered across sleep/wake cycles for scheduling.
    last_known_uma_bytes: u64,
    idle_timeout: Option<Duration>,
    last_active_at: Option<Instant>,
    epoch_started_at: Option<Instant>,
    ewma_switch_ms: f64,
    has_measured_switch: bool,
    ewma_request_ms: f64,
    has_measured_request: bool,
    skipped_epochs: usize,
    last_error: Option<String>,
}

impl ManagedModelSlot {
    fn new_sleeping(
        mut spec: PersistedModelSpec,
        valid: ValidatedModelSpec,
        generation: u64,
        idle_timeout: Option<Duration>,
    ) -> Self {
        let max_concurrency = valid.max_concurrency.max(1);
        let kind_verified = valid.kind.is_some() || spec.kind_verified;
        let kind = valid.kind.unwrap_or(spec.kind);
        spec.kind = kind;
        spec.kind_verified = kind_verified;
        let mut agent_metadata = valid.agent_metadata;
        agent_metadata.kind_verified = kind_verified;
        Self {
            spec,
            source_label: valid.source_label,
            kind,
            kind_verified,
            phase: ResidencyPhase::Sleeping,
            generation,
            pending_removal: false,
            prepare_cancel: CancelToken::default(),
            active_leases: Vec::with_capacity(max_concurrency),
            waiting: VecDeque::new(),
            runtime: None,
            shutdown: None,
            context: valid.default_context,
            max_concurrency,
            max_images: valid.max_images.max(1),
            output_format: valid.output_format,
            agent_metadata,
            estimated_uma_bytes: 0,
            last_known_uma_bytes: 0,
            idle_timeout,
            last_active_at: None,
            epoch_started_at: None,
            ewma_switch_ms: INITIAL_SWITCH_MS_PRIOR,
            has_measured_switch: false,
            ewma_request_ms: INITIAL_REQUEST_MS_PRIOR,
            has_measured_request: false,
            skipped_epochs: 0,
            last_error: None,
        }
    }

    fn active_requests(&self) -> usize {
        self.active_leases.len()
    }

    fn clear_admitted_flags(&mut self) {
        for entry in &mut self.waiting {
            entry.admitted = false;
        }
    }

    fn effective_switch_ms(&self) -> f64 {
        self.ewma_switch_ms.max(MIN_MEASURED_SWITCH_MS)
    }

    fn record_switch_ms(&mut self, measured_ms: f64) {
        let clamped = measured_ms.max(MIN_MEASURED_SWITCH_MS);
        if self.has_measured_switch {
            self.ewma_switch_ms = 0.7 * self.ewma_switch_ms + 0.3 * clamped;
        } else {
            self.ewma_switch_ms = clamped;
            self.has_measured_switch = true;
        }
    }

    fn record_request_ms(&mut self, actual_ms: f64) {
        let clamped = actual_ms.max(0.1);
        if self.has_measured_request {
            self.ewma_request_ms = 0.7 * self.ewma_request_ms + 0.3 * clamped;
        } else {
            self.ewma_request_ms = clamped;
            self.has_measured_request = true;
        }
    }

    fn estimate_request_ms(&self, est: RequestTokenEstimate) -> f64 {
        if est.prefill_tokens == 0 && est.decode_tokens == 0 {
            return if self.has_measured_request {
                self.ewma_request_ms
            } else {
                INITIAL_REQUEST_MS_PRIOR
            };
        }
        (est.prefill_tokens as f64) * PREFILL_MS_PER_TOKEN
            + (est.decode_tokens as f64) * DECODE_MS_PER_TOKEN
    }

    fn anchor_remaining_ms(&self, now: Instant) -> f64 {
        self.active_leases
            .iter()
            .map(|lease| {
                let elapsed = now
                    .saturating_duration_since(lease.started_at)
                    .as_secs_f64()
                    * 1000.0;
                (lease.est_duration_ms - elapsed).max(0.0)
            })
            .fold(0.0_f64, f64::max)
    }

    fn queued_batch_work_ms(&self) -> f64 {
        let mut count = 0usize;
        let mut total_prefill = 0usize;
        let mut total_decode = 0usize;
        let mut untokenized_count = 0usize;
        for entry in &self.waiting {
            if !entry.admitted {
                count += 1;
                if entry.estimate.prefill_tokens == 0 && entry.estimate.decode_tokens == 0 {
                    untokenized_count += 1;
                } else {
                    total_prefill = total_prefill.saturating_add(entry.estimate.prefill_tokens);
                    total_decode = total_decode.saturating_add(entry.estimate.decode_tokens);
                }
            }
        }
        if count == 0 {
            return 0.0;
        }
        let eff_lanes = count.min(self.max_concurrency.max(1)) as f64;
        let prefill_ms = (total_prefill as f64) * PREFILL_MS_PER_TOKEN;
        let decode_ms = ((total_decode as f64) / eff_lanes) * DECODE_MS_PER_TOKEN;
        let per_untokenized_ms = if self.has_measured_request {
            self.ewma_request_ms
        } else {
            INITIAL_REQUEST_MS_PRIOR
        };
        let untokenized_ms = ((untokenized_count as f64) / eff_lanes) * per_untokenized_ms;
        prefill_ms + decode_ms + untokenized_ms
    }

    fn amortize_quantum(&self, max_waiting_switch_ms: f64, max_epoch: Duration) -> Duration {
        let self_ms = self.effective_switch_ms();
        let round_trip_ms = self_ms + max_waiting_switch_ms;
        let quantum_ms = (AMORTIZE_SWITCH_MULTIPLIER * self_ms).max(round_trip_ms);
        Duration::from_secs_f64((quantum_ms / 1000.0).min(max_epoch.as_secs_f64()).max(0.0))
    }

    fn is_idle_and_empty(&self) -> bool {
        self.active_requests() == 0 && self.waiting.is_empty()
    }

    fn to_model_entry(&self) -> ModelEntry {
        let limits = Limits {
            context: self.context.unwrap_or(Limits::default().context),
            max_concurrency: self.max_concurrency.max(1),
            max_images: self.max_images.max(1),
            ..Limits::default()
        };
        let entry = match self.kind {
            ModelKind::Generation => ModelEntry::generation(
                self.spec.served_model_name.clone(),
                self.spec.created,
                limits,
                self.output_format,
            ),
            ModelKind::Decision => ModelEntry::decision(
                self.spec.served_model_name.clone(),
                self.spec.created,
                limits,
            ),
            ModelKind::Transcription => ModelEntry::transcription(
                self.spec.served_model_name.clone(),
                self.spec.created,
                limits,
            ),
        };
        entry.with_kind_verified(self.kind_verified)
    }

    fn to_info(&self, now: Instant) -> ManagedModelInfo {
        ManagedModelInfo {
            served_model_name: self.spec.served_model_name.clone(),
            source: self.source_label.clone(),
            kind: self.kind,
            state: self.phase.as_str().to_string(),
            active_requests: self.active_requests(),
            estimated_uma_bytes: self.estimated_uma_bytes,
            context: self.context,
            max_concurrency: self.max_concurrency,
            idle_timeout_secs: self.idle_timeout.map(|d| d.as_secs()),
            last_active_secs_ago: self
                .last_active_at
                .map(|ts| now.saturating_duration_since(ts).as_secs()),
            last_error: self.last_error.clone(),
            arguments: self.spec.arguments.clone(),
            agent_metadata: self.agent_metadata.clone(),
        }
    }
}

struct ManagerState {
    slots: BTreeMap<String, ManagedModelSlot>,
    /// Global serialized Metal transition gate: at most one model may load or
    /// unload Metal GPU memory at any instant so two heavy models can never race
    /// into UMA concurrently and stall macOS.
    transition_in_flight: Option<String>,
    /// Cold model currently elected to prepare and wake next. Deferred until a
    /// residency slot is free or a resident victim is evictable so the scorer
    /// sees complete token and batch counts across all waiting queues.
    scheduled_wake: Option<String>,
    /// Loaded models currently in Smart Drain to yield residency to waiting cold queues.
    draining_models: HashSet<String>,
    /// Cached sum of waiting requests across models that do NOT yet own a
    /// residency slot (`Sleeping | Preparing | Unloading`) so the single-model
    /// hot path (`try_acquire_loaded`) checks unmet cold demand in O(1).
    cold_waiting_requests: usize,
    next_generation: u64,
    next_ticket_id: u64,
    next_lease_id: u64,
    shutting_down: bool,
}

impl ManagerState {
    fn recompute_cold_waiting(&mut self) {
        self.cold_waiting_requests = self
            .slots
            .values()
            .filter(|s| {
                !s.pending_removal
                    && matches!(
                        s.phase,
                        ResidencyPhase::Sleeping
                            | ResidencyPhase::Preparing
                            | ResidencyPhase::Unloading
                    )
            })
            .map(|s| s.waiting.len())
            .sum();
    }

    fn mark_draining(&mut self, model_id: &str) {
        self.draining_models.insert(model_id.to_string());
        if let Some(slot) = self.slots.get_mut(model_id) {
            slot.clear_admitted_flags();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WakeEligibility {
    None,
    /// Only sleeping models that fit inside free capacity (without evicting
    /// any resident model) may be elected.
    FreeCapacityOnly,
    /// Either a slot is completely empty or an idle/drained resident victim is
    /// immediately evictable, so any waiting sleeping model may be elected.
    Any,
}

/// Configuration for [`ModelManager`].
pub struct ModelManagerConfig {
    pub endpoint: String,
    pub registry_path: Option<PathBuf>,
    pub uma_total_bytes: Option<u64>,
    pub uma_budget_bytes: Option<u64>,
    pub max_loaded_models: MaxLoadedModels,
    pub default_idle_timeout: Option<Duration>,
    /// Hard fairness ceiling on a single busy resident epoch before draining
    /// to serve waiting cold queues.
    pub max_epoch_duration: Duration,
    /// Post-active idle grace window before an un-drained resident model yields
    /// to a waiting cold model. Bypassed (0 ms) when already idle past the grace
    /// window or after Smart Drain finishes an amortized epoch.
    pub idle_switch_grace: Duration,
}

/// Multi-model lifecycle manager backing inference routing and the UDS control plane.
pub struct ModelManager {
    loader: Arc<dyn ModelLoader>,
    config: ModelManagerConfig,
    started_at: Instant,
    state: Mutex<ManagerState>,
    /// Serializes disk writes to `attached-models.json` outside `self.state`
    /// so filesystem I/O never stalls the O(1) `try_acquire_loaded` fast path.
    persist_lock: Mutex<()>,
    cv: Condvar,
}

struct TransitionGuard {
    manager: Arc<ModelManager>,
    owner: String,
    armed: bool,
}

impl TransitionGuard {
    fn new(manager: Arc<ModelManager>, owner: String) -> Self {
        Self {
            manager,
            owner,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TransitionGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut guard = self.manager.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.transition_in_flight.as_deref() == Some(self.owner.as_str()) {
            guard.transition_in_flight = None;
        }
        self.manager.cv.notify_all();
    }
}

/// Panic-safe RAII guard that resets a slot stuck in `Preparing | Loading | Unloading`
/// back to `Sleeping` if `prepare()`, `opener()`, or `shutdown()` unwinds unexpectedly.
struct PhaseResetGuard {
    manager: Arc<ModelManager>,
    model_id: String,
    generation: u64,
    armed: bool,
}

impl PhaseResetGuard {
    fn new(manager: Arc<ModelManager>, model_id: String, generation: u64) -> Self {
        Self {
            manager,
            model_id,
            generation,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PhaseResetGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut guard = self.manager.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = guard.slots.get_mut(&self.model_id) {
            if slot.generation == self.generation
                && matches!(
                    slot.phase,
                    ResidencyPhase::Preparing | ResidencyPhase::Loading | ResidencyPhase::Unloading
                )
            {
                slot.phase = ResidencyPhase::Sleeping;
                slot.estimated_uma_bytes = 0;
                slot.epoch_started_at = None;
                slot.clear_admitted_flags();
            }
        }
        guard.draining_models.remove(&self.model_id);
        guard.recompute_cold_waiting();
        self.manager.cv.notify_all();
    }
}

struct ScheduledWakeGuard {
    manager: Arc<ModelManager>,
    model_id: String,
    armed: bool,
}

impl ScheduledWakeGuard {
    fn new(manager: Arc<ModelManager>, model_id: String) -> Self {
        Self {
            manager,
            model_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ScheduledWakeGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut guard = self.manager.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.scheduled_wake.as_deref() == Some(self.model_id.as_str()) {
            guard.scheduled_wake = None;
        }
        self.manager.cv.notify_all();
    }
}

struct QueueTicketGuard {
    manager: Arc<ModelManager>,
    model_id: String,
    generation: u64,
    ticket_id: u64,
    armed: bool,
}

impl QueueTicketGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for QueueTicketGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut guard = self.manager.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let mut emptied_sleeping_scheduled = false;
        let mut should_admit_next = false;
        if let Some(slot) = guard.slots.get_mut(&self.model_id) {
            if slot.generation == self.generation {
                slot.waiting.retain(|w| w.ticket_id != self.ticket_id);
                if slot.phase == ResidencyPhase::Sleeping && slot.waiting.is_empty() {
                    emptied_sleeping_scheduled = true;
                }
                if slot.phase == ResidencyPhase::Loaded && !slot.waiting.is_empty() {
                    should_admit_next = true;
                }
            }
        }
        if emptied_sleeping_scheduled
            && guard.scheduled_wake.as_deref() == Some(self.model_id.as_str())
        {
            guard.scheduled_wake = None;
        }
        guard.recompute_cold_waiting();
        self.manager.evaluate_drain_locked(&mut guard, now);
        if should_admit_next && !guard.draining_models.contains(&self.model_id) {
            if let Some(slot) = guard.slots.get_mut(&self.model_id) {
                Self::admit_cohort_on_slot(slot);
            }
        }
        self.manager.cv.notify_all();
    }
}

impl QueueTicketGuard {
    fn admit_cohort_on_slot(slot: &mut ManagedModelSlot) {
        if slot.pending_removal {
            return;
        }
        let admitted_pending = slot.waiting.iter().filter(|w| w.admitted).count();
        let available = slot
            .max_concurrency
            .saturating_sub(slot.active_requests().saturating_add(admitted_pending));
        if available == 0 {
            return;
        }
        let mut granted = 0usize;
        for entry in &mut slot.waiting {
            if !entry.admitted {
                entry.admitted = true;
                granted += 1;
                if granted >= available {
                    break;
                }
            }
        }
    }
}

struct ActiveLease {
    manager: Arc<ModelManager>,
    model_id: String,
    generation: u64,
    lease_id: u64,
    record_timing: bool,
}

impl Drop for ActiveLease {
    fn drop(&mut self) {
        let mut guard = self.manager.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let mut can_admit_waiting = false;
        if let Some(slot) = guard.slots.get_mut(&self.model_id) {
            if slot.generation == self.generation {
                if let Some(pos) = slot
                    .active_leases
                    .iter()
                    .position(|l| l.lease_id == self.lease_id)
                {
                    let meta = slot.active_leases.swap_remove(pos);
                    if self.record_timing {
                        let actual_ms =
                            now.saturating_duration_since(meta.started_at).as_secs_f64() * 1000.0;
                        slot.record_request_ms(actual_ms);
                    }
                }
                slot.last_active_at = Some(now);
                can_admit_waiting = slot.phase == ResidencyPhase::Loaded
                    && !slot.pending_removal
                    && !slot.waiting.is_empty();
            }
        }
        self.manager.evaluate_drain_locked(&mut guard, now);
        if can_admit_waiting && !guard.draining_models.contains(&self.model_id) {
            if let Some(slot) = guard.slots.get_mut(&self.model_id) {
                QueueTicketGuard::admit_cohort_on_slot(slot);
            }
        }
        self.manager.cv.notify_all();
    }
}

impl ModelManager {
    /// Construct a new [`ModelManager`], loading any persisted sleeping models
    /// from `config.registry_path` when present.
    pub fn new(
        loader: Arc<dyn ModelLoader>,
        config: ModelManagerConfig,
    ) -> Result<Arc<Self>, String> {
        let mut slots = BTreeMap::new();
        let mut next_generation = 1u64;

        if let Some(ref reg_path) = config.registry_path {
            let persisted = load_persisted_registry(reg_path)?;
            for spec in persisted {
                match loader.validate(&spec.served_model_name, &spec.arguments) {
                    Ok(valid) => {
                        let idle_timeout = valid
                            .idle_timeout_override
                            .unwrap_or(config.default_idle_timeout);
                        let gen_id = next_generation;
                        next_generation += 1;
                        let name = spec.served_model_name.clone();
                        slots.insert(
                            name,
                            ManagedModelSlot::new_sleeping(spec, valid, gen_id, idle_timeout),
                        );
                    }
                    Err(err) => {
                        metal::log_warn!(
                            metal::log::LogDomain::Scheduler,
                            model = spec.served_model_name,
                            "skipping invalid persisted model: {err}"
                        );
                    }
                }
            }
        }

        Ok(Arc::new(Self {
            loader,
            config,
            started_at: Instant::now(),
            state: Mutex::new(ManagerState {
                slots,
                transition_in_flight: None,
                scheduled_wake: None,
                draining_models: HashSet::new(),
                cold_waiting_requests: 0,
                next_generation,
                next_ticket_id: 1,
                next_lease_id: 1,
                shutting_down: false,
            }),
            persist_lock: Mutex::new(()),
            cv: Condvar::new(),
        }))
    }

    fn persist_specs(&self, specs: &[PersistedModelSpec]) -> Result<(), String> {
        let Some(ref path) = self.config.registry_path else {
            return Ok(());
        };
        let _io_guard = self.persist_lock.lock().unwrap_or_else(|e| e.into_inner());
        save_persisted_registry(path, specs)
    }

    /// Wait for any in-flight transitions and active leases on `name` to drain,
    /// then serialize-unload its Metal engine under `transition_in_flight`
    /// outside `self.state` so `detach` and `attach --replace` never tear down
    /// an active engine or overlap Metal teardown with another model's load.
    fn drain_and_unload_for_removal(
        self: &Arc<Self>,
        name: &str,
        allow_missing: bool,
    ) -> Result<bool, ControlError> {
        let unload_job = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if guard.shutting_down {
                    return Err(ControlError::overloaded("server is shutting down"));
                }
                let Some(slot) = guard.slots.get_mut(name) else {
                    if allow_missing {
                        return Ok(false);
                    }
                    return Err(ControlError::not_found(format!(
                        "model '{name}' is not attached"
                    )));
                };
                if !slot.pending_removal {
                    slot.pending_removal = true;
                    slot.prepare_cancel.store(true, Ordering::SeqCst);
                    slot.clear_admitted_flags();
                    guard.recompute_cold_waiting();
                    self.cv.notify_all();
                }
                let slot = guard.slots.get(name).expect("slot exists");
                let busy_phase = matches!(
                    slot.phase,
                    ResidencyPhase::Preparing | ResidencyPhase::Loading | ResidencyPhase::Unloading
                );
                let busy_leases = slot.active_requests() > 0;
                let busy_gate =
                    slot.phase == ResidencyPhase::Loaded && guard.transition_in_flight.is_some();
                if busy_phase || busy_leases || busy_gate {
                    guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                if slot.phase != ResidencyPhase::Loaded {
                    return Ok(false);
                }
                guard.transition_in_flight = Some(name.to_string());
                guard.draining_models.remove(name);
                let slot = guard.slots.get_mut(name).expect("slot exists");
                slot.phase = ResidencyPhase::Unloading;
                let gen_id = slot.generation;
                let runtime = slot.runtime.take();
                let shutdown = slot.shutdown.take();
                self.cv.notify_all();
                break (gen_id, runtime, shutdown);
            }
        };

        let (gen_id, runtime, shutdown) = unload_job;
        let mut transition_guard = TransitionGuard::new(Arc::clone(self), name.to_string());
        let mut phase_guard = PhaseResetGuard::new(Arc::clone(self), name.to_string(), gen_id);
        drop(runtime);
        if let Some(f) = shutdown {
            f();
        }
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = guard.slots.get_mut(name) {
                if slot.generation == gen_id {
                    slot.phase = ResidencyPhase::Sleeping;
                    slot.estimated_uma_bytes = 0;
                    slot.epoch_started_at = None;
                }
            }
            if guard.transition_in_flight.as_deref() == Some(name) {
                guard.transition_in_flight = None;
            }
            guard.recompute_cold_waiting();
            self.cv.notify_all();
        }
        phase_guard.disarm();
        transition_guard.disarm();
        Ok(true)
    }

    /// Attach or replace a model spec and optionally preload it into Metal memory.
    pub fn attach_model(
        self: &Arc<Self>,
        request: AttachRequest,
    ) -> Result<AttachResponse, ControlError> {
        self.attach_model_with_progress(request, None)
    }

    /// Attach or replace a model spec and optionally preload it into Metal memory,
    /// streaming incremental download and loading progress to `on_progress`.
    pub fn attach_model_with_progress(
        self: &Arc<Self>,
        request: AttachRequest,
        on_progress: Option<AttachProgressCallback>,
    ) -> Result<AttachResponse, ControlError> {
        let name = request.served_model_name.trim().to_string();
        if name.is_empty() {
            return Err(ControlError::bad_request(
                "--served-model-name must not be empty",
            ));
        }

        // Fast conflict check before validation/draining; drop the lock before I/O.
        let evictable_uma_bytes = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.shutting_down {
                return Err(ControlError::overloaded("server is shutting down"));
            }
            if guard.slots.contains_key(&name) && !request.replace {
                return Err(ControlError::conflict(format!(
                    "model '{name}' is already attached (pass --replace to overwrite)"
                )));
            }
            Self::occupied_residency_locked(&guard, None).1
        };

        let valid = self
            .loader
            .validate_with_evictable_bytes(&name, &request.arguments, evictable_uma_bytes)
            .map_err(ControlError::bad_request)?;
        let idle_timeout = valid
            .idle_timeout_override
            .unwrap_or(self.config.default_idle_timeout);

        if request.replace {
            let _ = self.drain_and_unload_for_removal(&name, true)?;
        }

        let (replaced, specs_snapshot) = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.shutting_down {
                return Err(ControlError::overloaded("server is shutting down"));
            }
            if guard.slots.contains_key(&name) && !request.replace {
                return Err(ControlError::conflict(format!(
                    "model '{name}' is already attached (pass --replace to overwrite)"
                )));
            }
            let prev = guard.slots.remove(&name);
            let replaced = prev.is_some();
            if guard.scheduled_wake.as_deref() == Some(name.as_str()) {
                guard.scheduled_wake = None;
            }
            guard.draining_models.remove(&name);

            let gen_id = guard.next_generation;
            guard.next_generation += 1;
            let spec = PersistedModelSpec {
                served_model_name: name.clone(),
                arguments: request.arguments,
                created: unix_now_secs(),
                kind: valid.kind.unwrap_or(ModelKind::Generation),
                kind_verified: valid.kind.is_some(),
            };
            guard.slots.insert(
                name.clone(),
                ManagedModelSlot::new_sleeping(spec, valid, gen_id, idle_timeout),
            );
            guard.recompute_cold_waiting();
            let specs_snapshot: Vec<PersistedModelSpec> =
                guard.slots.values().map(|s| s.spec.clone()).collect();
            self.cv.notify_all();
            (replaced, specs_snapshot)
        };

        if let Err(err) = self.persist_specs(&specs_snapshot) {
            return Err(ControlError::internal(err));
        }

        if request.preload {
            // Wake immediately and drop the temporary lease without poisoning
            // `ewma_request_ms` so the model stays resident and warm.
            let cancel = Arc::new(AtomicBool::new(false));
            match self.acquire_model_internal(
                &name,
                RequestTokenEstimate::default(),
                cancel,
                false,
                on_progress.as_ref(),
            ) {
                Ok(_resolved) => {}
                Err(ResolveModelError::Overloaded(msg)) => {
                    return Err(ControlError::overloaded(msg));
                }
                Err(ResolveModelError::ShuttingDown) => {
                    return Err(ControlError::overloaded("server is shutting down"));
                }
                Err(ResolveModelError::NotFound(m)) => {
                    return Err(ControlError::not_found(format!(
                        "model '{m}' was detached while loading"
                    )));
                }
                Err(ResolveModelError::KindMismatch {
                    model,
                    actual,
                    expected,
                }) => {
                    return Err(ControlError::bad_request(format!(
                        "model '{model}' has kind '{actual}' (expected '{expected}')"
                    )));
                }
                Err(ResolveModelError::Internal(msg)) => {
                    return Err(ControlError::internal(msg));
                }
            }
        }

        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let info = guard
            .slots
            .get(&name)
            .map(|slot| slot.to_info(now))
            .ok_or_else(|| ControlError::not_found(format!("model '{name}' was detached")))?;
        Ok(AttachResponse {
            model: info,
            replaced,
        })
    }

    /// Detach a model by name, draining active requests and serializing Metal
    /// teardown before removing it from the registry.
    pub fn detach_model(self: &Arc<Self>, name: &str) -> Result<DetachResponse, ControlError> {
        let name = name.trim();
        if name.is_empty() {
            return Err(ControlError::bad_request(
                "--served-model-name must not be empty",
            ));
        }

        let was_loaded = self.drain_and_unload_for_removal(name, false)?;

        let specs_snapshot = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.shutting_down {
                return Err(ControlError::overloaded("server is shutting down"));
            }
            let _removed = guard.slots.remove(name).ok_or_else(|| {
                ControlError::not_found(format!("model '{name}' is not attached"))
            })?;
            if guard.scheduled_wake.as_deref() == Some(name) {
                guard.scheduled_wake = None;
            }
            guard.draining_models.remove(name);
            guard.recompute_cold_waiting();
            let specs: Vec<PersistedModelSpec> =
                guard.slots.values().map(|s| s.spec.clone()).collect();
            self.cv.notify_all();
            specs
        };

        if let Err(err) = self.persist_specs(&specs_snapshot) {
            return Err(ControlError::internal(err));
        }

        metal::log_info!(
            metal::log::LogDomain::Scheduler,
            model = name,
            "detached (was_loaded={was_loaded})"
        );
        Ok(DetachResponse {
            served_model_name: name.to_string(),
            was_loaded,
        })
    }

    /// Evict any idle loaded models whose `idle_timeout` has elapsed.
    ///
    /// Models with in-flight leases, queued waiters, or `idle_timeout == None`
    /// (`--idle-timeout off`) are never evicted. All other loaded models sleep
    /// in oldest-idle-first order once their `idle_timeout` elapses, freeing
    /// Metal memory until the next request wakes them on demand.
    pub fn reap_idle_models(self: &Arc<Self>, now: Instant) -> usize {
        let mut evicted_count = 0usize;
        loop {
            let victim = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if guard.shutting_down || guard.transition_in_flight.is_some() {
                    break;
                }

                let candidate_name = guard
                    .slots
                    .iter()
                    .filter(|(_, s)| {
                        s.phase == ResidencyPhase::Loaded
                            && !s.pending_removal
                            && s.is_idle_and_empty()
                            && s.idle_timeout.is_some_and(|timeout| {
                                s.last_active_at
                                    .is_some_and(|ts| now.saturating_duration_since(ts) >= timeout)
                            })
                    })
                    .min_by_key(|(_, s)| s.last_active_at)
                    .map(|(name, _)| name.clone());

                let Some(vname) = candidate_name else {
                    break;
                };
                guard.transition_in_flight = Some(vname.clone());
                guard.draining_models.remove(&vname);
                let slot = guard.slots.get_mut(&vname).expect("victim exists");
                slot.phase = ResidencyPhase::Unloading;
                slot.clear_admitted_flags();
                let runtime = slot.runtime.take();
                let shutdown = slot.shutdown.take();
                let gen_id = slot.generation;
                (vname, gen_id, runtime, shutdown)
            };

            let (vname, gen_id, runtime, shutdown) = victim;
            let mut transition_guard = TransitionGuard::new(Arc::clone(self), vname.clone());
            let mut phase_guard = PhaseResetGuard::new(Arc::clone(self), vname.clone(), gen_id);
            drop(runtime);
            if let Some(f) = shutdown {
                f();
            }
            {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if guard.transition_in_flight.as_deref() == Some(vname.as_str()) {
                    guard.transition_in_flight = None;
                }
                if let Some(slot) = guard.slots.get_mut(&vname) {
                    if slot.generation == gen_id {
                        slot.phase = ResidencyPhase::Sleeping;
                        slot.estimated_uma_bytes = 0;
                        slot.epoch_started_at = None;
                    }
                }
                guard.recompute_cold_waiting();
                self.cv.notify_all();
            }
            phase_guard.disarm();
            transition_guard.disarm();
            metal::log_info!(
                metal::log::LogDomain::Scheduler,
                model = vname,
                "put idle model to sleep"
            );
            evicted_count += 1;
        }
        evicted_count
    }

    fn mint_lease_locked(
        self: &Arc<Self>,
        guard: &mut ManagerState,
        model_id: &str,
        estimate: RequestTokenEstimate,
        now: Instant,
        record_timing: bool,
    ) -> ResolvedModel {
        let lease_id = guard.next_lease_id;
        guard.next_lease_id += 1;
        let slot = guard
            .slots
            .get_mut(model_id)
            .expect("mint_lease_locked requires existing loaded slot");
        let runtime = slot
            .runtime
            .as_ref()
            .expect("loaded slot must carry runtime")
            .clone();
        let est_duration_ms = slot.estimate_request_ms(estimate);
        slot.active_leases.push(ActiveLeaseMeta {
            lease_id,
            started_at: now,
            est_duration_ms,
        });
        slot.last_active_at = Some(now);
        let gen_id = slot.generation;
        let entry = slot.to_model_entry();
        let lease: Box<dyn Send + Sync> = Box::new(ActiveLease {
            manager: Arc::clone(self),
            model_id: model_id.to_string(),
            generation: gen_id,
            lease_id,
            record_timing,
        });
        ResolvedModel {
            id: entry.id,
            created: entry.created,
            runtime,
            limits: entry.limits,
            output_format: entry.output_format,
            lease: Some(lease),
        }
    }

    /// Fast non-blocking path for already-loaded, uncontended models.
    ///
    /// When `cold_waiting_requests == 0`, the requested model is `Loaded`, not
    /// draining or pending removal, and has no pending queue, this runs inline
    /// in O(1) without `tokio::task::spawn_blocking` so single-model throughput
    /// and TTFT have zero measurable overhead.
    pub fn try_acquire_loaded(
        self: &Arc<Self>,
        model_id: &str,
    ) -> Option<Result<ResolvedModel, ResolveModelError>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.shutting_down {
            return Some(Err(ResolveModelError::ShuttingDown));
        }
        if guard.cold_waiting_requests > 0 || guard.draining_models.contains(model_id) {
            return None;
        }
        let Some(slot) = guard.slots.get(model_id) else {
            return Some(Err(ResolveModelError::NotFound(model_id.to_string())));
        };
        if slot.phase != ResidencyPhase::Loaded || slot.pending_removal || !slot.waiting.is_empty()
        {
            return None;
        }
        let now = Instant::now();
        Some(Ok(self.mint_lease_locked(
            &mut guard,
            model_id,
            RequestTokenEstimate::default(),
            now,
            true,
        )))
    }

    fn occupied_residency_locked(guard: &ManagerState, exclude: Option<&str>) -> (usize, u64) {
        let mut occupied_count = 0usize;
        let mut occupied_bytes = 0u64;
        for (name, slot) in &guard.slots {
            if exclude.is_some_and(|ex| ex == name.as_str()) {
                continue;
            }
            if matches!(
                slot.phase,
                ResidencyPhase::Loaded | ResidencyPhase::Loading | ResidencyPhase::Unloading
            ) {
                occupied_count += 1;
                occupied_bytes = occupied_bytes.saturating_add(slot.estimated_uma_bytes);
            }
        }
        (occupied_count, occupied_bytes)
    }

    fn exceeds_capacity(&self, occupied_count: usize, occupied_bytes: u64, needed: u64) -> bool {
        let exceeds_count = match self.config.max_loaded_models {
            MaxLoadedModels::Fixed(limit) => occupied_count >= limit.max(1),
            MaxLoadedModels::Auto => false,
        };
        let exceeds_uma = self
            .config
            .uma_budget_bytes
            .filter(|&b| b > 0)
            .is_some_and(|budget| {
                occupied_bytes > 0 && needed > 0 && occupied_bytes.saturating_add(needed) > budget
            });
        exceeds_count || exceeds_uma
    }

    /// Returns `true` when `slot` may be evicted right now to make room for a
    /// waiting cold model:
    /// - Already in `draining_models` with `active_requests == 0` -> `0 ms` yield.
    /// - Otherwise, queue is empty AND `now - last_active_at >= idle_switch_grace`
    ///   so short multi-turn agent tool-execution gaps stay warm while genuinely
    ///   idle models switch without extra delay.
    fn is_evictable_for_switch(
        &self,
        name: &str,
        slot: &ManagedModelSlot,
        guard: &ManagerState,
        now: Instant,
    ) -> bool {
        if slot.phase != ResidencyPhase::Loaded
            || slot.pending_removal
            || slot.active_requests() != 0
        {
            return false;
        }
        if guard.draining_models.contains(name) {
            return true;
        }
        if !slot.waiting.is_empty() {
            return false;
        }
        match slot.last_active_at {
            Some(last) => now.saturating_duration_since(last) >= self.config.idle_switch_grace,
            None => true,
        }
    }

    /// Evaluate whether any resident `Loaded` model must enter Smart Drain to
    /// yield residency to waiting cold model queues.
    fn evaluate_drain_locked(&self, guard: &mut ManagerState, now: Instant) {
        if guard.cold_waiting_requests == 0 {
            guard.draining_models.clear();
            return;
        }

        let (occupied_count, occupied_bytes) = Self::occupied_residency_locked(guard, None);

        // If `scheduled_wake` is already actively preparing a model whose UMA
        // footprint exceeds free capacity, we MUST drain a resident victim rather
        // than short-circuiting on another smaller cold model.
        let scheduled_needs_eviction = guard
            .scheduled_wake
            .as_deref()
            .and_then(|name| guard.slots.get(name))
            .is_some_and(|slot| {
                slot.phase == ResidencyPhase::Preparing
                    && self.exceeds_capacity(
                        occupied_count,
                        occupied_bytes,
                        slot.last_known_uma_bytes,
                    )
            });

        // If no scheduled model needs eviction and at least one sleeping cold
        // model fits right now without evicting any resident model, keep resident
        // models running undisturbed.
        if !scheduled_needs_eviction {
            let any_cold_fits_free = guard.slots.values().any(|slot| {
                slot.phase == ResidencyPhase::Sleeping
                    && !slot.pending_removal
                    && !slot.waiting.is_empty()
                    && !self.exceeds_capacity(
                        occupied_count,
                        occupied_bytes,
                        slot.last_known_uma_bytes,
                    )
            });
            if any_cold_fits_free {
                return;
            }
        }

        // If a resident model is already idle past the grace window (or drained)
        // and immediately evictable, no need to drain another resident model.
        let has_immediately_evictable = guard
            .slots
            .iter()
            .any(|(name, slot)| self.is_evictable_for_switch(name, slot, guard, now));
        if has_immediately_evictable {
            return;
        }

        // If a model is already draining, let it finish before marking another.
        if !guard.draining_models.is_empty() {
            return;
        }

        let mut oldest_cold_enqueued: Option<Instant> = None;
        let mut max_waiting_switch_ms = 0.0_f64;
        for s in guard.slots.values() {
            if s.pending_removal
                || !matches!(
                    s.phase,
                    ResidencyPhase::Sleeping
                        | ResidencyPhase::Preparing
                        | ResidencyPhase::Unloading
                )
            {
                continue;
            }
            if let Some(first) = s.waiting.front() {
                oldest_cold_enqueued = Some(match oldest_cold_enqueued {
                    Some(prev) => prev.min(first.enqueued_at),
                    None => first.enqueued_at,
                });
                if s.has_measured_switch {
                    max_waiting_switch_ms = max_waiting_switch_ms.max(s.effective_switch_ms());
                }
            }
        }
        let oldest_cold_wait = oldest_cold_enqueued
            .map(|ts| now.saturating_duration_since(ts))
            .unwrap_or(Duration::ZERO);

        // Pick the LRU resident model whose round-trip epoch amortization quantum
        // (`max(2 * T_resident, T_resident + max_waiting_T_switch)`, capped by
        // `max_epoch_duration`) or fairness ceiling has elapsed.
        let drain_candidate = guard
            .slots
            .iter()
            .filter(|(_, s)| s.phase == ResidencyPhase::Loaded && !s.pending_removal)
            .filter(|(_, s)| {
                let epoch_elapsed = s
                    .epoch_started_at
                    .map(|ts| now.saturating_duration_since(ts))
                    .unwrap_or(Duration::MAX);
                let quantum =
                    s.amortize_quantum(max_waiting_switch_ms, self.config.max_epoch_duration);
                epoch_elapsed >= quantum || oldest_cold_wait >= self.config.max_epoch_duration
            })
            .min_by_key(|(_, s)| s.last_active_at)
            .map(|(name, _)| name.clone());

        if let Some(victim) = drain_candidate {
            guard.mark_draining(&victim);
        }
    }

    /// Determine whether the scheduler may elect and wake a sleeping model now:
    /// - `Any` when an idle/drained resident victim is immediately evictable (or zero loaded).
    /// - `FreeCapacityOnly` when no victim is evictable yet, so only sleeping models
    ///   fitting inside free capacity may be elected (preventing a large model from
    ///   starving a small co-resident model).
    fn wake_eligibility_locked(&self, guard: &ManagerState, now: Instant) -> WakeEligibility {
        if guard.transition_in_flight.is_some() || guard.scheduled_wake.is_some() {
            return WakeEligibility::None;
        }
        let (occupied_count, occupied_bytes) = Self::occupied_residency_locked(guard, None);
        if occupied_count == 0 {
            return WakeEligibility::Any;
        }
        let has_evictable = guard
            .slots
            .iter()
            .any(|(name, s)| self.is_evictable_for_switch(name, s, guard, now));
        if has_evictable {
            return WakeEligibility::Any;
        }
        let any_fits_free = guard.slots.values().any(|s| {
            s.phase == ResidencyPhase::Sleeping
                && !s.pending_removal
                && !s.waiting.is_empty()
                && !self.exceeds_capacity(occupied_count, occupied_bytes, s.last_known_uma_bytes)
        });
        if any_fits_free {
            WakeEligibility::FreeCapacityOnly
        } else {
            WakeEligibility::None
        }
    }

    /// Elect the highest-priority sleeping model queue at the exact switch point
    /// using:
    /// 1. Hard starvation guard (`skipped_epochs >= MAX_SKIPPED_EPOCHS` or wait >= `max_epoch_duration` -> FIFO).
    /// 2. Dimensionless token-aware amortization + continuous-batching fill + HRRN aging score:
    ///    `score(q) = wait_ms / T_switch + work_ms / (work_ms + T_switch) + 0.5 * batch_fill`.
    fn elect_next_cold_model_locked(
        &self,
        guard: &mut ManagerState,
        now: Instant,
        only_fitting_free: bool,
    ) -> Option<String> {
        let (occupied_count, occupied_bytes) = Self::occupied_residency_locked(guard, None);
        let mut candidates: Vec<(String, Instant, usize, f64)> = Vec::new();
        for (name, slot) in &guard.slots {
            if slot.phase != ResidencyPhase::Sleeping || slot.pending_removal {
                continue;
            }
            if only_fitting_free
                && self.exceeds_capacity(occupied_count, occupied_bytes, slot.last_known_uma_bytes)
            {
                continue;
            }
            let Some(oldest) = slot.waiting.front().map(|w| w.enqueued_at) else {
                continue;
            };
            let switch_ms = slot.effective_switch_ms();
            let work_ms = slot.queued_batch_work_ms();
            let wait_ms = now.saturating_duration_since(oldest).as_secs_f64() * 1000.0;
            let batch_fill = (slot.waiting.len().min(slot.max_concurrency.max(1)) as f64)
                / (slot.max_concurrency.max(1) as f64);
            let amortization = work_ms / (work_ms + switch_ms);
            let aging = wait_ms / switch_ms;
            let score = aging + amortization + 0.5 * batch_fill;
            candidates.push((name.clone(), oldest, slot.skipped_epochs, score));
        }
        if candidates.is_empty() {
            return None;
        }

        // Tier 1: Starvation guard (FIFO among starved queues).
        let starved_winner = candidates
            .iter()
            .filter(|(_, oldest, skips, _)| {
                *skips >= MAX_SKIPPED_EPOCHS
                    || now.saturating_duration_since(*oldest) >= self.config.max_epoch_duration
            })
            .min_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
            .map(|(name, _, _, _)| name.clone());

        // Tier 2: Maximize dimensionless score (tie-break by earliest arrival, then name).
        let winner = starved_winner.unwrap_or_else(|| {
            candidates
                .iter()
                .max_by(|a, b| {
                    a.3.total_cmp(&b.3)
                        .then_with(|| b.1.cmp(&a.1))
                        .then_with(|| b.0.cmp(&a.0))
                })
                .map(|(name, _, _, _)| name.clone())
                .expect("candidates is non-empty")
        });

        for (name, _, _, _) in &candidates {
            if let Some(slot) = guard.slots.get_mut(name) {
                if name == &winner {
                    slot.skipped_epochs = 0;
                } else {
                    slot.skipped_epochs = slot.skipped_epochs.saturating_add(1);
                }
            }
        }
        guard.scheduled_wake = Some(winner.clone());
        Some(winner)
    }

    /// Atomically acquire the global Metal transition gate, evict any LRU idle
    /// or drained resident models required by `--max-loaded-models` or the
    /// physical UMA budget (waiting cleanly for `shutdown()` to finish before
    /// any new `open()` begins), and reserve `waking_model` in `Loading` inside
    /// one mutex critical section.
    ///
    /// Returns `(TransitionGuard, unload_elapsed_ms)` so the caller can feed
    /// the complete `unload_ms + load_ms` measurement into `ewma_switch_ms`.
    fn reserve_loading_slot(
        self: &Arc<Self>,
        waking_model: &str,
        gen_id: u64,
        prepared: &PreparedModel,
        cancel: &CancelToken,
    ) -> Result<(TransitionGuard, f64), ResolveModelError> {
        let needed_bytes = prepared.estimated_uma_bytes;
        let mut total_unload_ms = 0.0_f64;

        loop {
            let victim = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if guard.shutting_down {
                    return Err(ResolveModelError::ShuttingDown);
                }
                if cancel.load(Ordering::SeqCst) {
                    return Err(ResolveModelError::Overloaded(format!(
                        "wake request for '{waking_model}' was cancelled while waiting for UMA headroom"
                    )));
                }
                let Some(slot) = guard.slots.get_mut(waking_model) else {
                    return Err(ResolveModelError::NotFound(waking_model.to_string()));
                };
                if slot.generation != gen_id || slot.pending_removal {
                    return Err(ResolveModelError::NotFound(waking_model.to_string()));
                }
                slot.last_known_uma_bytes = needed_bytes;

                // Wait if another model is currently loading or unloading Metal memory.
                if guard
                    .transition_in_flight
                    .as_deref()
                    .is_some_and(|active| active != waking_model)
                {
                    let (_guard, _) = self
                        .cv
                        .wait_timeout(guard, WAKE_QUEUE_POLL_INTERVAL)
                        .unwrap_or_else(|e| e.into_inner());
                    continue;
                }

                let (occupied_count, occupied_bytes) =
                    Self::occupied_residency_locked(&guard, Some(waking_model));

                if !self.exceeds_capacity(occupied_count, occupied_bytes, needed_bytes) {
                    // Atomically hold the transition gate and mark Loading in ONE lock scope.
                    guard.transition_in_flight = Some(waking_model.to_string());
                    let slot = guard
                        .slots
                        .get_mut(waking_model)
                        .expect("validated waking slot exists");
                    slot.phase = ResidencyPhase::Loading;
                    slot.kind = prepared.kind;
                    slot.spec.kind = prepared.kind;
                    slot.estimated_uma_bytes = prepared.estimated_uma_bytes;
                    slot.last_known_uma_bytes = prepared.estimated_uma_bytes;
                    slot.context = Some(prepared.context);
                    slot.max_concurrency = prepared.max_concurrency.max(1);
                    slot.max_images = prepared.max_images.max(1);
                    slot.output_format = prepared.output_format;
                    slot.agent_metadata = prepared.agent_metadata.clone();
                    slot.agent_metadata.kind_verified = true;
                    guard.recompute_cold_waiting();
                    self.cv.notify_all();
                    return Ok((
                        TransitionGuard::new(Arc::clone(self), waking_model.to_string()),
                        total_unload_ms,
                    ));
                }

                let now = Instant::now();
                self.evaluate_drain_locked(&mut guard, now);

                // Pick an evictable LRU victim: either drained (`0 ms`) or idle
                // past `idle_switch_grace`.
                let idle_candidate = guard
                    .slots
                    .iter()
                    .filter(|(name, s)| {
                        name.as_str() != waking_model
                            && self.is_evictable_for_switch(name, s, &guard, now)
                    })
                    .min_by_key(|(_, s)| s.last_active_at)
                    .map(|(name, _)| name.clone());

                let Some(vname) = idle_candidate else {
                    let (_guard, _) = self
                        .cv
                        .wait_timeout(guard, WAKE_QUEUE_POLL_INTERVAL)
                        .unwrap_or_else(|e| e.into_inner());
                    continue;
                };

                // Claim transition gate while shutting down victim so no other model
                // can begin loading until victim's Metal buffers are fully freed.
                guard.transition_in_flight = Some(waking_model.to_string());
                let slot = guard.slots.get_mut(&vname).expect("victim exists");
                slot.phase = ResidencyPhase::Unloading;
                slot.clear_admitted_flags();
                let runtime = slot.runtime.take();
                let shutdown = slot.shutdown.take();
                let victim_gen = slot.generation;
                guard.draining_models.remove(&vname);
                (vname, victim_gen, runtime, shutdown)
            };

            let (vname, victim_gen, runtime, shutdown) = victim;
            let mut unload_guard = TransitionGuard::new(Arc::clone(self), waking_model.to_string());
            let mut victim_phase_guard =
                PhaseResetGuard::new(Arc::clone(self), vname.clone(), victim_gen);
            metal::log_info!(
                metal::log::LogDomain::Scheduler,
                model = vname,
                "unloading LRU idle model to free residency for '{waking_model}'"
            );
            let unload_start = Instant::now();
            drop(runtime);
            if let Some(f) = shutdown {
                f();
            }
            total_unload_ms += unload_start.elapsed().as_secs_f64() * 1000.0;
            {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if guard.transition_in_flight.as_deref() == Some(waking_model) {
                    guard.transition_in_flight = None;
                }
                if let Some(slot) = guard.slots.get_mut(&vname) {
                    if slot.generation == victim_gen {
                        slot.phase = ResidencyPhase::Sleeping;
                        slot.estimated_uma_bytes = 0;
                        slot.epoch_started_at = None;
                    }
                }
                guard.recompute_cold_waiting();
                self.cv.notify_all();
            }
            victim_phase_guard.disarm();
            unload_guard.disarm();
        }
    }

    /// Shut down every loaded engine cleanly on daemon termination and wait for
    /// any in-flight Metal transition to finish flushing cold caches before returning.
    pub fn shutdown_all(&self) {
        struct PendingShutdown {
            name: String,
            runtime: Option<ModelRuntime>,
            shutdown: Box<dyn FnOnce() + Send>,
        }
        let shutdowns: Vec<PendingShutdown> = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutting_down = true;
            guard.scheduled_wake = None;
            guard.draining_models.clear();
            let mut out = Vec::new();
            for (name, slot) in &mut guard.slots {
                slot.prepare_cancel.store(true, Ordering::SeqCst);
                slot.clear_admitted_flags();
                let runtime = slot.runtime.take();
                if let Some(f) = slot.shutdown.take() {
                    out.push(PendingShutdown {
                        name: name.clone(),
                        runtime,
                        shutdown: f,
                    });
                }
                slot.phase = ResidencyPhase::Sleeping;
                slot.estimated_uma_bytes = 0;
                slot.epoch_started_at = None;
            }
            guard.recompute_cold_waiting();
            self.cv.notify_all();
            out
        };

        for item in shutdowns {
            metal::log_info!(
                metal::log::LogDomain::Scheduler,
                model = item.name,
                "shutting down resident model"
            );
            drop(item.runtime);
            (item.shutdown)();
        }

        // Wait (bounded) for any concurrent unload/opener transition to finish
        // flushing prefix caches or releasing Metal resources before process exit.
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.transition_in_flight.is_some() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let (next_guard, _) = self
                .cv
                .wait_timeout(guard, remaining.min(WAKE_QUEUE_POLL_INTERVAL))
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
        }
    }

    /// Two-level scheduled acquisition: per-model queueing, Smart Drain piggybacking,
    /// token-aware queue election, serialized Metal switching, and cohort batch admission.
    pub fn acquire_model(
        self: &Arc<Self>,
        model_id: &str,
        estimate: RequestTokenEstimate,
        cancel: CancelToken,
    ) -> Result<ResolvedModel, ResolveModelError> {
        self.acquire_model_internal(model_id, estimate, cancel, true, None)
    }

    fn acquire_model_internal(
        self: &Arc<Self>,
        model_id: &str,
        estimate: RequestTokenEstimate,
        cancel: CancelToken,
        record_timing: bool,
        on_progress: Option<&AttachProgressCallback>,
    ) -> Result<ResolvedModel, ResolveModelError> {
        // Step 1: Fast admission check or enqueue a per-model queue ticket.
        let (my_gen, ticket_id) = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.shutting_down {
                return Err(ResolveModelError::ShuttingDown);
            }
            if cancel.load(Ordering::SeqCst) {
                return Err(ResolveModelError::Overloaded(format!(
                    "request for '{model_id}' was cancelled before model acquisition"
                )));
            }
            let now = Instant::now();
            self.evaluate_drain_locked(&mut guard, now);

            let is_draining = guard.draining_models.contains(model_id);
            let has_cold_contention = guard.cold_waiting_requests > 0;
            let Some(slot) = guard.slots.get(model_id) else {
                return Err(ResolveModelError::NotFound(model_id.to_string()));
            };
            if slot.pending_removal {
                return Err(ResolveModelError::NotFound(model_id.to_string()));
            }

            if slot.phase == ResidencyPhase::Loaded && slot.waiting.is_empty() {
                if !is_draining {
                    // Under single-model (zero cold contention), never gate concurrency
                    // here so L2 engine LPM queueing stays untouched. Under multi-model
                    // contention, keep at most `max_concurrency` in-flight inside L2 so
                    // Smart Drain completes in one batch cycle.
                    if !has_cold_contention || slot.active_requests() < slot.max_concurrency {
                        return Ok(self.mint_lease_locked(
                            &mut guard,
                            model_id,
                            estimate,
                            now,
                            record_timing,
                        ));
                    }
                } else if slot.active_requests() > 0
                    && slot.active_requests() < slot.max_concurrency
                {
                    // SGLang LoRADrainer-style Smart Drain piggyback: admit short
                    // requests that finish within the longest remaining in-flight
                    // anchor request without extending victim drain time.
                    let req_ms = slot.estimate_request_ms(estimate);
                    let anchor_rem = slot.anchor_remaining_ms(now);
                    if req_ms > 0.0 && req_ms <= anchor_rem {
                        return Ok(self.mint_lease_locked(
                            &mut guard,
                            model_id,
                            estimate,
                            now,
                            record_timing,
                        ));
                    }
                }
            }

            let ticket_id = guard.next_ticket_id;
            guard.next_ticket_id += 1;
            let slot = guard
                .slots
                .get_mut(model_id)
                .expect("validated slot exists");
            let my_gen = slot.generation;
            slot.waiting.push_back(QueuedRequestEntry {
                ticket_id,
                estimate,
                enqueued_at: now,
                admitted: false,
            });
            guard.recompute_cold_waiting();
            self.evaluate_drain_locked(&mut guard, now);
            self.cv.notify_all();
            (my_gen, ticket_id)
        };

        let mut ticket_guard = QueueTicketGuard {
            manager: Arc::clone(self),
            model_id: model_id.to_string(),
            generation: my_gen,
            ticket_id,
            armed: true,
        };

        // Step 2: Wait in our model's queue until either cohort-admitted or elected as
        // the wake leader for this sleeping model.
        loop {
            let (wake_job, prepare_cancel, evictable_uma_bytes) = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if guard.shutting_down {
                    return Err(ResolveModelError::ShuttingDown);
                }
                if cancel.load(Ordering::SeqCst) {
                    return Err(ResolveModelError::Overloaded(format!(
                        "request for '{model_id}' was cancelled while queued"
                    )));
                }
                let now = Instant::now();
                self.evaluate_drain_locked(&mut guard, now);

                let Some(slot) = guard.slots.get(model_id) else {
                    return Err(ResolveModelError::NotFound(model_id.to_string()));
                };
                if slot.generation != my_gen || slot.pending_removal {
                    return Err(ResolveModelError::NotFound(model_id.to_string()));
                }

                let my_pos = slot.waiting.iter().position(|w| w.ticket_id == ticket_id);
                let is_admitted = my_pos.is_some_and(|p| slot.waiting[p].admitted);
                let is_front = my_pos == Some(0);
                let is_draining = guard.draining_models.contains(model_id);
                let phase = slot.phase;
                let active_requests = slot.active_requests();
                let max_concurrency = slot.max_concurrency;

                // Path A: Explicitly cohort-admitted (while not draining) OR front of a
                // loaded non-draining queue with an available concurrency lane.
                if phase == ResidencyPhase::Loaded
                    && !is_draining
                    && (is_admitted
                        || (is_front
                            && (guard.cold_waiting_requests == 0
                                || active_requests < max_concurrency)))
                {
                    let slot = guard
                        .slots
                        .get_mut(model_id)
                        .expect("validated slot exists");
                    if let Some(pos) = slot.waiting.iter().position(|w| w.ticket_id == ticket_id) {
                        slot.waiting.remove(pos);
                    }
                    ticket_guard.disarm();
                    let resolved =
                        self.mint_lease_locked(&mut guard, model_id, estimate, now, record_timing);
                    if let Some(slot) = guard.slots.get_mut(model_id) {
                        QueueTicketGuard::admit_cohort_on_slot(slot);
                    }
                    guard.recompute_cold_waiting();
                    self.cv.notify_all();
                    return Ok(resolved);
                }

                // Path B: Sleeping model election (deferred until capacity is free or a
                // resident model is immediately evictable).
                if phase == ResidencyPhase::Sleeping && guard.scheduled_wake.is_none() {
                    let eligibility = self.wake_eligibility_locked(&guard, now);
                    if eligibility != WakeEligibility::None {
                        let only_free = eligibility == WakeEligibility::FreeCapacityOnly;
                        if let Some(winner) =
                            self.elect_next_cold_model_locked(&mut guard, now, only_free)
                        {
                            self.cv.notify_all();
                            if winner != model_id {
                                let (_guard, _) = self
                                    .cv
                                    .wait_timeout(guard, WAKE_QUEUE_POLL_INTERVAL)
                                    .unwrap_or_else(|e| e.into_inner());
                                continue;
                            }
                        }
                    }
                }

                // Path C: Our model is the elected `scheduled_wake` and we are its front
                // waiter -> become wake leader and prepare/load the model.
                if phase == ResidencyPhase::Sleeping
                    && is_front
                    && guard.scheduled_wake.as_deref() == Some(model_id)
                {
                    let (_, evictable_uma_bytes) =
                        Self::occupied_residency_locked(&guard, Some(model_id));
                    let slot = guard
                        .slots
                        .get_mut(model_id)
                        .expect("validated slot exists");
                    slot.phase = ResidencyPhase::Preparing;
                    slot.last_error = None;
                    slot.prepare_cancel = CancelToken::default();
                    let args = slot.spec.arguments.clone();
                    let prepare_cancel = Arc::clone(&slot.prepare_cancel);
                    guard.recompute_cold_waiting();
                    self.cv.notify_all();
                    (args, prepare_cancel, evictable_uma_bytes)
                } else {
                    let (_guard, _) = self
                        .cv
                        .wait_timeout(guard, WAKE_QUEUE_POLL_INTERVAL)
                        .unwrap_or_else(|e| e.into_inner());
                    continue;
                }
            };

            // Panic-safe RAII guards ensure `scheduled_wake` and `phase` can never
            // wedge even if `prepare()` or `opener()` unwinds unexpectedly.
            let mut scheduled_guard =
                ScheduledWakeGuard::new(Arc::clone(self), model_id.to_string());
            let mut phase_guard =
                PhaseResetGuard::new(Arc::clone(self), model_id.to_string(), my_gen);
            metal::log_info!(
                metal::log::LogDomain::Scheduler,
                model = model_id,
                "waking on demand"
            );

            // Step 3: Prepare / download weights and estimate physical UMA footprint.
            let prepared = match self.loader.prepare_with_progress_and_evictable_bytes(
                model_id,
                &wake_job,
                &prepare_cancel,
                on_progress.cloned(),
                evictable_uma_bytes,
            ) {
                Ok(p) => p,
                Err(err) => {
                    let canceled = prepare_cancel.load(Ordering::SeqCst);
                    let shutting_down = self
                        .state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .shutting_down;
                    self.mark_wake_failed(model_id, my_gen, &err);
                    phase_guard.disarm();
                    return Err(if shutting_down {
                        ResolveModelError::ShuttingDown
                    } else if canceled {
                        ResolveModelError::NotFound(model_id.to_string())
                    } else {
                        ResolveModelError::Internal(err)
                    });
                }
            };

            // Step 4: Atomically acquire the global Metal transition gate, evict any
            // LRU idle/drained victim (waiting for shutdown to finish), and mark Loading.
            let (mut transition_guard, unload_ms) = match self
                .reserve_loading_slot(model_id, my_gen, &prepared, &cancel)
            {
                Ok(pair) => pair,
                Err(err) => {
                    let msg = match &err {
                        ResolveModelError::Overloaded(m) | ResolveModelError::Internal(m) => {
                            m.clone()
                        }
                        ResolveModelError::ShuttingDown => "server is shutting down".to_string(),
                        ResolveModelError::NotFound(m) => format!("model '{m}' not found"),
                        ResolveModelError::KindMismatch {
                            model,
                            actual,
                            expected,
                        } => format!("model '{model}' has kind '{actual}' (expected '{expected}')"),
                    };
                    self.mark_wake_failed(model_id, my_gen, &msg);
                    phase_guard.disarm();
                    return Err(err);
                }
            };

            // Step 5: Open Metal engine outside the state mutex while holding `transition_guard`.
            if let Some(cb) = on_progress {
                cb(AttachProgressUpdate {
                    line: format!("loading model '{model_id}' into Metal memory..."),
                    in_place: false,
                });
            }
            let load_start = Instant::now();
            let loaded = match (prepared.opener)() {
                Ok(handle) => handle,
                Err(err) => {
                    self.mark_wake_failed(model_id, my_gen, &err);
                    phase_guard.disarm();
                    return Err(ResolveModelError::Internal(err));
                }
            };
            let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
            let total_switch_ms = unload_ms + load_ms;

            // Step 6: Install loaded engine, record measured T_switch, grant our lease,
            // and cohort-admit up to `max_concurrency - 1` waiting siblings together!
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let still_valid = !guard.shutting_down
                && guard
                    .slots
                    .get(model_id)
                    .is_some_and(|s| s.generation == my_gen && !s.pending_removal);
            if !still_valid {
                let shutting_down = guard.shutting_down;
                drop(guard);
                drop(loaded.runtime);
                (loaded.shutdown)();
                return if shutting_down {
                    Err(ResolveModelError::ShuttingDown)
                } else {
                    Err(ResolveModelError::NotFound(model_id.to_string()))
                };
            }

            let now = Instant::now();
            guard.draining_models.remove(model_id);
            let slot = guard.slots.get_mut(model_id).expect("slot exists");
            let loaded_kind = loaded.runtime.kind();
            let kind_changed = slot.kind != loaded_kind
                || slot.spec.kind != loaded_kind
                || !slot.kind_verified
                || !slot.spec.kind_verified;
            slot.phase = ResidencyPhase::Loaded;
            slot.kind = loaded_kind;
            slot.kind_verified = true;
            slot.spec.kind = loaded_kind;
            slot.spec.kind_verified = true;
            slot.runtime = Some(loaded.runtime.clone());
            slot.shutdown = Some(loaded.shutdown);
            slot.context = Some(loaded.context);
            slot.max_concurrency = loaded.max_concurrency.max(1);
            slot.max_images = loaded.max_images.max(1);
            slot.output_format = loaded.output_format;
            slot.agent_metadata = loaded.agent_metadata;
            slot.agent_metadata.kind_verified = true;
            slot.estimated_uma_bytes = loaded.estimated_uma_bytes;
            slot.last_known_uma_bytes = loaded.estimated_uma_bytes;
            slot.epoch_started_at = Some(now);
            slot.skipped_epochs = 0;
            slot.record_switch_ms(total_switch_ms);
            slot.last_error = None;
            if let Some(pos) = slot.waiting.iter().position(|w| w.ticket_id == ticket_id) {
                slot.waiting.remove(pos);
            }
            ticket_guard.disarm();

            let resolved =
                self.mint_lease_locked(&mut guard, model_id, estimate, now, record_timing);

            // Cohort batch admission: wake up to `max_concurrency - 1` queued siblings
            // simultaneously so Genie's L2 engine receives a full continuous-batching
            // cohort from step 1!
            if let Some(slot) = guard.slots.get_mut(model_id) {
                QueueTicketGuard::admit_cohort_on_slot(slot);
            }

            if guard.transition_in_flight.as_deref() == Some(model_id) {
                guard.transition_in_flight = None;
            }
            if guard.scheduled_wake.as_deref() == Some(model_id) {
                guard.scheduled_wake = None;
            }
            let updated_specs = kind_changed.then(|| {
                guard
                    .slots
                    .values()
                    .map(|s| s.spec.clone())
                    .collect::<Vec<_>>()
            });
            transition_guard.disarm();
            phase_guard.disarm();
            scheduled_guard.disarm();
            guard.recompute_cold_waiting();
            self.cv.notify_all();
            drop(guard);

            if let Some(specs) = updated_specs {
                if let Err(err) = self.persist_specs(&specs) {
                    metal::log_warn!(
                        metal::log::LogDomain::Scheduler,
                        model = model_id,
                        "failed to persist updated model kind: {err}"
                    );
                }
            }

            metal::log_info!(
                metal::log::LogDomain::Scheduler,
                model = model_id,
                "awake (context={}, switch={:.0}ms)",
                loaded.context,
                total_switch_ms
            );
            return Ok(resolved);
        }
    }

    fn mark_wake_failed(&self, model_id: &str, gen_id: u64, err: &str) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = guard.slots.get_mut(model_id) {
            if slot.generation == gen_id {
                slot.phase = ResidencyPhase::Sleeping;
                slot.estimated_uma_bytes = 0;
                slot.epoch_started_at = None;
                slot.clear_admitted_flags();
                slot.last_error = Some(err.to_string());
            }
        }
        guard.draining_models.remove(model_id);
        if guard.scheduled_wake.as_deref() == Some(model_id) {
            guard.scheduled_wake = None;
        }
        guard.recompute_cold_waiting();
        self.cv.notify_all();
    }
}

/// Wrapper implementing [`ModelRouter`] + [`ControlHandler`] around `Arc<ModelManager>`.
#[derive(Clone)]
pub struct SharedModelManager(pub Arc<ModelManager>);

impl ModelRouter for SharedModelManager {
    fn list_models(&self) -> Vec<ModelEntry> {
        let guard = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .slots
            .values()
            .map(ManagedModelSlot::to_model_entry)
            .collect()
    }

    fn lookup_model(&self, model_id: &str) -> Option<ModelEntry> {
        let guard = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .slots
            .get(model_id)
            .map(ManagedModelSlot::to_model_entry)
    }

    fn try_acquire_loaded(
        &self,
        model_id: &str,
    ) -> Option<Result<ResolvedModel, ResolveModelError>> {
        self.0.try_acquire_loaded(model_id)
    }

    fn acquire_model(
        &self,
        model_id: &str,
        estimate: RequestTokenEstimate,
        cancel: CancelToken,
    ) -> Result<ResolvedModel, ResolveModelError> {
        self.0.acquire_model(model_id, estimate, cancel)
    }
}

impl ControlHandler for SharedModelManager {
    fn status(&self) -> ControlStatusResponse {
        let guard = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let models = guard.slots.values().map(|s| s.to_info(now)).collect();
        ControlStatusResponse {
            pid: std::process::id(),
            endpoint: self.0.config.endpoint.clone(),
            uptime_secs: now.saturating_duration_since(self.0.started_at).as_secs(),
            uma_total_bytes: self.0.config.uma_total_bytes,
            uma_budget_bytes: self.0.config.uma_budget_bytes,
            models,
        }
    }

    fn attach(&self, request: AttachRequest) -> Result<AttachResponse, ControlError> {
        self.0.attach_model(request)
    }

    fn attach_with_progress(
        &self,
        request: AttachRequest,
        on_progress: AttachProgressCallback,
    ) -> Result<AttachResponse, ControlError> {
        self.0
            .attach_model_with_progress(request, Some(on_progress))
    }

    fn detach(&self, request: DetachRequest) -> Result<DetachResponse, ControlError> {
        self.0.detach_model(&request.served_model_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use server::engine::{
        AudioAlignmentRequest, AudioAlignmentResponse, AudioEngine, AudioTranscriptionRequest,
        AudioTranscriptionResponse, CancelToken, DecisionEngine, Engine, EngineError,
        GenerateParams, Job, Overloaded, SamplingDefaults, SystemOneRequest, SystemOneResponse,
        SystemOneUsage,
    };

    struct DummyAudioEngine;
    impl AudioEngine for DummyAudioEngine {
        fn transcribe(
            &self,
            request: AudioTranscriptionRequest,
            _cancel: CancelToken,
        ) -> Result<AudioTranscriptionResponse, EngineError> {
            Ok(AudioTranscriptionResponse {
                text: "ok".to_string(),
                language: request.language,
                duration: 1.0,
                words: Vec::new(),
                segments: Vec::new(),
            })
        }
        fn align(
            &self,
            _request: AudioAlignmentRequest,
            _cancel: CancelToken,
        ) -> Result<AudioAlignmentResponse, EngineError> {
            Ok(AudioAlignmentResponse {
                words: Vec::new(),
                unaligned_words: Vec::new(),
                alignment_error: None,
                duration: 1.0,
            })
        }
    }

    struct DummyDecisionEngine;
    impl DecisionEngine for DummyDecisionEngine {
        fn decide(
            &self,
            request: SystemOneRequest,
            _cancel: CancelToken,
        ) -> Result<SystemOneResponse, EngineError> {
            Ok(SystemOneResponse {
                model: request.model,
                answers: Vec::new(),
                usage: SystemOneUsage::new(1),
            })
        }
        fn context_size(&self) -> usize {
            4096
        }
    }

    struct DummyEngine;
    impl Engine for DummyEngine {
        fn submit(
            &self,
            _params: GenerateParams,
            _cancel: CancelToken,
        ) -> Result<Box<dyn Job + Send>, Overloaded> {
            Err(Overloaded)
        }
        fn sampling_defaults(&self) -> SamplingDefaults {
            SamplingDefaults {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.8,
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                suffix_repetition_length: 0,
            }
        }
        fn context_size(&self) -> usize {
            4096
        }
    }

    struct MockLoader {
        uma_by_name: Mutex<BTreeMap<String, u64>>,
        kind_by_name: Mutex<BTreeMap<String, ModelKind>>,
        validated_kind_by_name: Mutex<BTreeMap<String, Option<ModelKind>>>,
        load_delay: Duration,
        shutdown_delay: Duration,
        max_concurrency: usize,
        loads: Arc<AtomicUsize>,
        shutdowns: Arc<AtomicUsize>,
        live_engines: Arc<AtomicUsize>,
        peak_live_engines: Arc<AtomicUsize>,
        load_order: Arc<Mutex<Vec<String>>>,
    }

    impl MockLoader {
        fn new(load_delay: Duration) -> Self {
            Self {
                uma_by_name: Mutex::new(BTreeMap::new()),
                kind_by_name: Mutex::new(BTreeMap::new()),
                validated_kind_by_name: Mutex::new(BTreeMap::new()),
                load_delay,
                shutdown_delay: Duration::ZERO,
                max_concurrency: 4,
                loads: Arc::new(AtomicUsize::new(0)),
                shutdowns: Arc::new(AtomicUsize::new(0)),
                live_engines: Arc::new(AtomicUsize::new(0)),
                peak_live_engines: Arc::new(AtomicUsize::new(0)),
                load_order: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn with_shutdown_delay(mut self, shutdown_delay: Duration) -> Self {
            self.shutdown_delay = shutdown_delay;
            self
        }

        fn with_max_concurrency(mut self, max_concurrency: usize) -> Self {
            self.max_concurrency = max_concurrency.max(1);
            self
        }

        fn set_uma(&self, name: &str, bytes: u64) {
            self.uma_by_name
                .lock()
                .unwrap()
                .insert(name.to_string(), bytes);
        }

        fn set_kind(&self, name: &str, kind: ModelKind) {
            self.kind_by_name
                .lock()
                .unwrap()
                .insert(name.to_string(), kind);
        }

        fn set_validated_kind(&self, name: &str, kind: Option<ModelKind>) {
            self.validated_kind_by_name
                .lock()
                .unwrap()
                .insert(name.to_string(), kind);
        }
    }

    impl ModelLoader for MockLoader {
        fn validate(
            &self,
            served_model_name: &str,
            arguments: &[String],
        ) -> Result<ValidatedModelSpec, String> {
            if arguments.is_empty() {
                return Err("missing model arguments".to_string());
            }
            let kind = match self
                .validated_kind_by_name
                .lock()
                .unwrap()
                .get(served_model_name)
                .copied()
            {
                Some(explicit) => explicit,
                None => Some(
                    self.kind_by_name
                        .lock()
                        .unwrap()
                        .get(served_model_name)
                        .copied()
                        .unwrap_or(ModelKind::Generation),
                ),
            };
            Ok(ValidatedModelSpec {
                source_label: arguments.join(" "),
                kind,
                default_context: Some(4096),
                max_concurrency: self.max_concurrency,
                max_images: server::DEFAULT_MAX_IMAGES,
                output_format: OutputFormat::QwenXml,
                idle_timeout_override: None,
                agent_metadata: ModelAgentMetadata {
                    kind_verified: kind.is_some(),
                    ..Default::default()
                },
            })
        }

        fn prepare(
            &self,
            served_model_name: &str,
            _arguments: &[String],
            _cancel: &AtomicBool,
        ) -> Result<PreparedModel, String> {
            let bytes = self
                .uma_by_name
                .lock()
                .unwrap()
                .get(served_model_name)
                .copied()
                .unwrap_or(10 * 1024 * 1024 * 1024);
            let kind = self
                .kind_by_name
                .lock()
                .unwrap()
                .get(served_model_name)
                .copied()
                .unwrap_or(ModelKind::Generation);
            let delay = self.load_delay;
            let shutdown_delay = self.shutdown_delay;
            let max_concurrency = self.max_concurrency;
            let loads = Arc::clone(&self.loads);
            let shutdowns = Arc::clone(&self.shutdowns);
            let live = Arc::clone(&self.live_engines);
            let peak = Arc::clone(&self.peak_live_engines);
            let load_order = Arc::clone(&self.load_order);
            let model_name = served_model_name.to_string();
            Ok(PreparedModel {
                kind,
                estimated_uma_bytes: bytes,
                context: 4096,
                max_concurrency,
                max_images: server::DEFAULT_MAX_IMAGES,
                output_format: OutputFormat::QwenXml,
                agent_metadata: ModelAgentMetadata {
                    kind_verified: true,
                    ..Default::default()
                },
                opener: Box::new(move || {
                    let current = live.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(current, Ordering::SeqCst);
                    if !delay.is_zero() {
                        std::thread::sleep(delay);
                    }
                    loads.fetch_add(1, Ordering::SeqCst);
                    load_order.lock().unwrap().push(model_name);
                    let shutdowns_inner = Arc::clone(&shutdowns);
                    let live_inner = Arc::clone(&live);
                    let runtime = match kind {
                        ModelKind::Generation => ModelRuntime::Generation(Arc::new(DummyEngine)),
                        ModelKind::Decision => {
                            ModelRuntime::Decision(Arc::new(DummyDecisionEngine))
                        }
                        ModelKind::Transcription => {
                            ModelRuntime::Transcription(Arc::new(DummyAudioEngine))
                        }
                    };
                    Ok(LoadedModelHandle {
                        runtime,
                        shutdown: Box::new(move || {
                            if !shutdown_delay.is_zero() {
                                std::thread::sleep(shutdown_delay);
                            }
                            live_inner.fetch_sub(1, Ordering::SeqCst);
                            shutdowns_inner.fetch_add(1, Ordering::SeqCst);
                        }),
                        context: 4096,
                        max_concurrency,
                        max_images: server::DEFAULT_MAX_IMAGES,
                        output_format: OutputFormat::QwenXml,
                        estimated_uma_bytes: bytes,
                        agent_metadata: ModelAgentMetadata {
                            kind_verified: true,
                            ..Default::default()
                        },
                    })
                }),
            })
        }
    }

    fn temp_registry_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "genie-registry-test-{tag}-{}-{}.json",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    fn no_cancel() -> CancelToken {
        Arc::new(AtomicBool::new(false))
    }

    fn est(prefill_tokens: usize, decode_tokens: usize) -> RequestTokenEstimate {
        RequestTokenEstimate {
            prefill_tokens,
            decode_tokens,
        }
    }

    #[test]
    fn lazy_wake_coalesces_concurrent_requests_and_persists_across_restarts() {
        let reg_path = temp_registry_path("coalesce");
        let loader = Arc::new(MockLoader::new(Duration::from_millis(60)));
        loader.set_uma("alpha", 10);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: Some(reg_path.clone()),
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: DEFAULT_MAX_EPOCH_WINDOW,
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();

        let attach_resp = mgr
            .attach_model(AttachRequest {
                served_model_name: "alpha".to_string(),
                arguments: vec!["--model".to_string(), "/tmp/a".to_string()],
                preload: false,
                replace: false,
            })
            .unwrap();
        assert_eq!(attach_resp.model.state, "sleeping");
        assert_eq!(loader.loads.load(Ordering::SeqCst), 0);

        // 4 concurrent requests wake "alpha" exactly ONCE.
        let mut threads = Vec::new();
        for _ in 0..4 {
            let m = Arc::clone(&mgr);
            threads.push(std::thread::spawn(move || {
                let resolved = m
                    .acquire_model("alpha", est(256, 64), no_cancel())
                    .expect("wake succeeds");
                assert_eq!(resolved.id, "alpha");
            }));
        }
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(loader.loads.load(Ordering::SeqCst), 1);

        // Fast non-blocking path hits immediately once loaded with zero cold queues.
        let fast = mgr
            .try_acquire_loaded("alpha")
            .expect("fast path hits")
            .expect("loaded ok");
        assert_eq!(fast.id, "alpha");
        drop(fast);

        // Restarting a fresh ModelManager reloads "alpha" in sleeping state.
        let mgr2 = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: Some(reg_path.clone()),
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: DEFAULT_MAX_EPOCH_WINDOW,
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();
        let status = SharedModelManager(mgr2).status();
        assert_eq!(status.models.len(), 1);
        assert_eq!(status.models[0].served_model_name, "alpha");
        assert_eq!(status.models[0].state, "sleeping");

        mgr.shutdown_all();
        assert_eq!(loader.shutdowns.load(Ordering::SeqCst), 1);
        let _ = fs::remove_file(&reg_path);
    }

    #[test]
    fn serialized_transition_prevents_concurrent_double_load() {
        // Two heavy models waking at the exact same millisecond under slow load
        // and slow shutdown MUST strictly serialize: peak live Metal engines == 1!
        let loader = Arc::new(
            MockLoader::new(Duration::from_millis(80))
                .with_shutdown_delay(Duration::from_millis(60)),
        );
        loader.set_uma("qwen4", 35);
        loader.set_uma("inkling2", 35);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Auto,
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(30),
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();

        for name in ["qwen4", "inkling2"] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), format!("/tmp/{name}")],
                preload: false,
                replace: false,
            })
            .unwrap();
        }

        let m1 = Arc::clone(&mgr);
        let m2 = Arc::clone(&mgr);
        let t1 = std::thread::spawn(move || {
            let lease = m1
                .acquire_model("qwen4", est(512, 128), no_cancel())
                .expect("wake qwen4");
            std::thread::sleep(Duration::from_millis(30));
            drop(lease);
        });
        let t2 = std::thread::spawn(move || {
            let lease = m2
                .acquire_model("inkling2", est(512, 128), no_cancel())
                .expect("wake inkling2");
            std::thread::sleep(Duration::from_millis(30));
            drop(lease);
        });
        t1.join().unwrap();
        t2.join().unwrap();

        assert_eq!(
            loader.peak_live_engines.load(Ordering::SeqCst),
            1,
            "two oversized models must NEVER reside in Metal memory concurrently"
        );
        assert_eq!(loader.loads.load(Ordering::SeqCst), 2);
        assert_eq!(loader.shutdowns.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn work_conserving_idle_switch_has_zero_artificial_delay() {
        // When the resident model is completely idle (active == 0, queue empty),
        // switching to another model happens immediately with zero cooldown wait.
        let loader = Arc::new(MockLoader::new(Duration::from_millis(10)));
        loader.set_uma("m1", 30);
        loader.set_uma("m2", 30);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: DEFAULT_MAX_EPOCH_WINDOW,
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();

        for name in ["m1", "m2"] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), format!("/tmp/{name}")],
                preload: false,
                replace: false,
            })
            .unwrap();
        }

        // Load m1 and finish immediately so m1 is idle with empty queue.
        drop(
            mgr.acquire_model("m1", est(128, 32), no_cancel())
                .expect("wake m1"),
        );

        let t0 = Instant::now();
        let lease_m2 = mgr
            .acquire_model("m2", est(128, 32), no_cancel())
            .expect("immediate idle switch to m2");
        let elapsed = t0.elapsed();
        drop(lease_m2);

        assert!(
            elapsed < Duration::from_millis(120),
            "work-conserving idle switch stalled unexpectedly: {elapsed:?}"
        );
        assert_eq!(loader.shutdowns.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn smart_drain_piggybacks_short_request_and_holds_long_request() {
        // SGLang LoRADrainer-style Smart Drain:
        // While m1 is draining with an in-flight anchor (~2400ms estimated remaining),
        // a tiny m1 request (~128ms) piggybacks immediately without extending drain,
        // whereas a huge m1 request (~6000ms) queues for m1's next epoch so m2 wakes
        // as soon as the anchor completes.
        let loader = Arc::new(MockLoader::new(Duration::from_millis(5)).with_max_concurrency(4));
        loader.set_uma("m1", 30);
        loader.set_uma("m2", 30);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(30),
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();

        for name in ["m1", "m2"] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), format!("/tmp/{name}")],
                preload: false,
                replace: false,
            })
            .unwrap();
        }

        // Start a long anchor request on m1 (200 decode tokens ~= 2400ms estimate).
        let anchor_lease = mgr
            .acquire_model("m1", est(64, 200), no_cancel())
            .expect("wake m1 anchor");

        // Wait past m1's short amortize quantum (2 * ~5ms = ~10ms), then enqueue m2
        // so m1 enters Smart Drain.
        std::thread::sleep(Duration::from_millis(30));
        let mgr_m2 = Arc::clone(&mgr);
        let m2_thread =
            std::thread::spawn(move || mgr_m2.acquire_model("m2", est(256, 64), no_cancel()));
        std::thread::sleep(Duration::from_millis(30));

        {
            let guard = mgr.state.lock().unwrap();
            assert!(
                guard.draining_models.contains("m1"),
                "m1 must enter Smart Drain once amortize quantum elapses with m2 waiting"
            );
        }

        // Short piggyback request (16 prefill + 10 decode ~= 128ms << 2400ms anchor)
        // MUST be admitted immediately without blocking!
        let t_short = Instant::now();
        let short_lease = mgr
            .acquire_model("m1", est(16, 10), no_cancel())
            .expect("short piggyback admitted immediately");
        assert!(
            t_short.elapsed() < Duration::from_millis(40),
            "short piggyback should not block during Smart Drain"
        );
        drop(short_lease);

        // Long request (500 decode ~= 6000ms >> anchor) MUST NOT piggyback; it must
        // queue behind m2's switch so m2 runs as soon as anchor_lease drops!
        let mgr_long = Arc::clone(&mgr);
        let long_done = Arc::new(AtomicBool::new(false));
        let long_done_flag = Arc::clone(&long_done);
        let long_thread = std::thread::spawn(move || {
            let lease = mgr_long
                .acquire_model("m1", est(128, 500), no_cancel())
                .expect("long m1 runs after m2");
            long_done_flag.store(true, Ordering::SeqCst);
            drop(lease);
        });
        std::thread::sleep(Duration::from_millis(35));
        assert!(
            !long_done.load(Ordering::SeqCst),
            "long m1 request must be held in m1.waiting instead of extending Smart Drain"
        );

        // Drop anchor_lease: m2 wakes FIRST, then after m2 drops, m1 wakes for the held long request.
        drop(anchor_lease);
        let m2_lease = m2_thread.join().unwrap().expect("m2 wakes cleanly");
        assert!(
            !long_done.load(Ordering::SeqCst),
            "m2 must execute before m1's next epoch serves the held long request"
        );
        drop(m2_lease);
        long_thread.join().unwrap();
        assert!(long_done.load(Ordering::SeqCst));

        let order = loader.load_order.lock().unwrap().clone();
        assert_eq!(order, vec!["m1", "m2", "m1"]);
    }

    #[test]
    fn token_aware_queue_election_prefers_higher_batch_work_and_enforces_starvation_guard() {
        let loader = Arc::new(MockLoader::new(Duration::ZERO).with_max_concurrency(4));
        loader.set_uma("small", 30);
        loader.set_uma("batch", 30);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(60),
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();

        for name in ["small", "batch"] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), format!("/tmp/{name}")],
                preload: false,
                replace: false,
            })
            .unwrap();
        }

        // Populate both sleeping queues at the same timestamp:
        // - "small": 1 tiny request (16 prefill, 8 decode)
        // - "batch": 4 large requests filling max_concurrency=4 (2048 prefill, 256 decode each)
        let now = Instant::now();
        {
            let mut guard = mgr.state.lock().unwrap();
            guard
                .slots
                .get_mut("small")
                .unwrap()
                .waiting
                .push_back(QueuedRequestEntry {
                    ticket_id: 1,
                    estimate: est(16, 8),
                    enqueued_at: now,
                    admitted: false,
                });
            for i in 0..4 {
                guard
                    .slots
                    .get_mut("batch")
                    .unwrap()
                    .waiting
                    .push_back(QueuedRequestEntry {
                        ticket_id: 10 + i,
                        estimate: est(2048, 256),
                        enqueued_at: now,
                        admitted: false,
                    });
            }

            // Round 1..MAX_SKIPPED_EPOCHS: "batch" wins on higher token work + batch fill,
            // incrementing "small".skipped_epochs each time.
            for expected_skips in 1..=MAX_SKIPPED_EPOCHS {
                guard.scheduled_wake = None;
                let winner = mgr
                    .elect_next_cold_model_locked(&mut guard, now, false)
                    .expect("winner selected");
                assert_eq!(winner, "batch");
                assert_eq!(guard.slots["small"].skipped_epochs, expected_skips);
            }

            // Next election: "small" hits MAX_SKIPPED_EPOCHS starvation guard -> MUST win!
            guard.scheduled_wake = None;
            let forced_winner = mgr
                .elect_next_cold_model_locked(&mut guard, now, false)
                .expect("starved queue wins");
            assert_eq!(
                forced_winner, "small",
                "starvation guard must promote skipped small queue after MAX_SKIPPED_EPOCHS"
            );
            assert_eq!(guard.slots["small"].skipped_epochs, 0);
        }
    }

    #[test]
    fn cohort_batch_admission_wakes_max_concurrency_siblings_together() {
        // 6 requests queue for sleeping m2 (max_concurrency = 4) while m1 is busy.
        // Once m1 drops and m2 wakes, 4 requests are admitted simultaneously into L2
        // continuous batching while 2 remain queued in m2.waiting until slots free up.
        let loader = Arc::new(MockLoader::new(Duration::from_millis(20)).with_max_concurrency(4));
        loader.set_uma("m1", 30);
        loader.set_uma("m2", 30);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(30),
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();

        for name in ["m1", "m2"] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), format!("/tmp/{name}")],
                preload: false,
                replace: false,
            })
            .unwrap();
        }

        // Hold m1 so all 6 m2 requests accumulate in m2.waiting before m2 wakes.
        let m1_lease = mgr
            .acquire_model("m1", est(128, 32), no_cancel())
            .expect("wake m1");

        let active_m2 = Arc::new(AtomicUsize::new(0));
        let peak_m2 = Arc::new(AtomicUsize::new(0));
        let mut threads = Vec::new();
        for _ in 0..6 {
            let m = Arc::clone(&mgr);
            let active = Arc::clone(&active_m2);
            let peak = Arc::clone(&peak_m2);
            threads.push(std::thread::spawn(move || {
                let lease = m
                    .acquire_model("m2", est(256, 64), no_cancel())
                    .expect("m2 request admitted");
                let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(cur, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(60));
                active.fetch_sub(1, Ordering::SeqCst);
                drop(lease);
            }));
        }

        std::thread::sleep(Duration::from_millis(35));
        drop(m1_lease);
        for t in threads {
            t.join().unwrap();
        }

        assert_eq!(loader.loads.load(Ordering::SeqCst), 2);
        assert!(
            peak_m2.load(Ordering::SeqCst) >= 4,
            "cohort batch admission should run up to max_concurrency=4 siblings concurrently (got peak={})",
            peak_m2.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn hot_model_reuse_queues_cold_wake_until_idle_and_honors_cancel() {
        let loader = Arc::new(MockLoader::new(Duration::from_millis(40)).with_max_concurrency(4));
        loader.set_uma("m1", 30);
        loader.set_uma("m2", 30);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(30),
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();

        for name in ["m1", "m2"] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), format!("/tmp/{name}")],
                preload: false,
                replace: false,
            })
            .unwrap();
        }

        // 1. Hold active lease on m1: a cancelled wake for m2 drops out cleanly
        //    without evicting m1.
        let lease_m1 = mgr
            .acquire_model("m1", est(128, 64), no_cancel())
            .expect("wake m1");
        let cancel_m2 = Arc::new(AtomicBool::new(false));
        let cancel_trigger = Arc::clone(&cancel_m2);
        let mgr_c = Arc::clone(&mgr);
        let cancelled_waiter =
            std::thread::spawn(move || mgr_c.acquire_model("m2", est(128, 64), cancel_m2));
        std::thread::sleep(Duration::from_millis(20));
        // While m2 is waiting and m1 is inside its amortize quantum (~80ms),
        // another request for online m1 reuses m1 immediately!
        let reuse_m1 = mgr
            .acquire_model("m1", est(64, 32), no_cancel())
            .expect("online m1 reused immediately");
        drop(reuse_m1);
        cancel_trigger.store(true, Ordering::SeqCst);
        let err = cancelled_waiter
            .join()
            .unwrap()
            .err()
            .expect("cancelled waiter returns error");
        assert!(matches!(err, ResolveModelError::Overloaded(_)));
        assert_eq!(loader.shutdowns.load(Ordering::SeqCst), 0);

        // 2. Now enqueue a real wake for m2 while m1 is busy, then drop m1's lease:
        //    m2 waits cleanly and switches in once m1 finishes (no spurious 503!).
        let mgr_w = Arc::clone(&mgr);
        let waiter =
            std::thread::spawn(move || mgr_w.acquire_model("m2", est(128, 64), no_cancel()));
        std::thread::sleep(Duration::from_millis(30));
        drop(lease_m1);
        let lease_m2 = waiter.join().unwrap().expect("m2 wakes once m1 is idle");
        drop(lease_m2);

        let status = SharedModelManager(Arc::clone(&mgr)).status();
        let m1 = status
            .models
            .iter()
            .find(|m| m.served_model_name == "m1")
            .unwrap();
        let m2 = status
            .models
            .iter()
            .find(|m| m.served_model_name == "m2")
            .unwrap();
        assert_eq!(m1.state, "sleeping");
        assert_eq!(m2.state, "loaded");
        assert_eq!(loader.shutdowns.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn idle_timeout_sleeps_all_idle_models_and_protects_active_or_disabled() {
        let loader = Arc::new(MockLoader::new(Duration::ZERO));
        loader.set_uma("m1", 10);
        loader.set_uma("m2", 10);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Auto,
                default_idle_timeout: Some(Duration::from_secs(5)),
                max_epoch_duration: DEFAULT_MAX_EPOCH_WINDOW,
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();

        for name in ["m1", "m2"] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), format!("/tmp/{name}")],
                preload: false,
                replace: false,
            })
            .unwrap();
        }

        // Wake m1 (idle) and m2 (hold an active lease).
        drop(mgr.acquire_model("m1", est(64, 32), no_cancel()).unwrap());
        std::thread::sleep(Duration::from_millis(5));
        let active_m2 = mgr.acquire_model("m2", est(64, 32), no_cancel()).unwrap();

        // Advance past idle_timeout: idle m1 sleeps, while actively leased m2 stays loaded.
        let evicted = mgr.reap_idle_models(Instant::now() + Duration::from_secs(60));
        assert_eq!(evicted, 1);
        let status = SharedModelManager(Arc::clone(&mgr)).status();
        assert_eq!(
            status
                .models
                .iter()
                .find(|m| m.served_model_name == "m1")
                .unwrap()
                .state,
            "sleeping"
        );
        assert_eq!(
            status
                .models
                .iter()
                .find(|m| m.served_model_name == "m2")
                .unwrap()
                .state,
            "loaded"
        );

        // Once m2's lease finishes and idle_timeout elapses, even the sole remaining model sleeps.
        drop(active_m2);
        let evicted_last = mgr.reap_idle_models(Instant::now() + Duration::from_secs(60));
        assert_eq!(evicted_last, 1);
        let status = SharedModelManager(Arc::clone(&mgr)).status();
        assert!(
            status.models.iter().all(|m| m.state == "sleeping"),
            "all idle models should sleep once idle_timeout elapses"
        );
        assert!(
            status.models.iter().all(|m| m.estimated_uma_bytes == 0),
            "sleeping models must release estimated UMA footprint"
        );

        // Reaping again while all models are sleeping is a no-op.
        assert_eq!(
            mgr.reap_idle_models(Instant::now() + Duration::from_secs(3600)),
            0
        );

        // A slept model wakes cleanly on demand when the next request arrives.
        drop(mgr.acquire_model("m2", est(64, 32), no_cancel()).unwrap());
        let status = SharedModelManager(Arc::clone(&mgr)).status();
        assert_eq!(
            status
                .models
                .iter()
                .find(|m| m.served_model_name == "m2")
                .unwrap()
                .state,
            "loaded"
        );

        // `--idle-timeout off` (`None`) keeps a model resident indefinitely.
        {
            let mut guard = mgr.state.lock().unwrap();
            guard.slots.get_mut("m2").unwrap().idle_timeout = None;
        }
        assert_eq!(
            mgr.reap_idle_models(Instant::now() + Duration::from_secs(3600)),
            0
        );
    }

    #[test]
    fn parse_idle_timeout_and_residency_knobs() {
        assert_eq!(
            parse_idle_timeout("10m").unwrap(),
            Some(Duration::from_secs(600))
        );
        assert_eq!(
            parse_idle_timeout("30s").unwrap(),
            Some(Duration::from_secs(30))
        );
        assert_eq!(
            parse_idle_timeout("2h").unwrap(),
            Some(Duration::from_secs(7200))
        );
        assert_eq!(parse_idle_timeout("off").unwrap(), None);
        assert_eq!(parse_idle_timeout("none").unwrap(), None);
        assert_eq!(parse_idle_timeout("0").unwrap(), None);
        assert!(parse_idle_timeout("bogus").is_err());

        assert_eq!(
            parse_max_loaded_models("1").unwrap(),
            MaxLoadedModels::Fixed(1)
        );
        assert_eq!(
            parse_max_loaded_models("2").unwrap(),
            MaxLoadedModels::Fixed(2)
        );
        assert_eq!(
            parse_max_loaded_models("auto").unwrap(),
            MaxLoadedModels::Auto
        );
        assert!(parse_max_loaded_models("0").is_err());
        assert!(parse_max_loaded_models("bogus").is_err());
    }

    #[test]
    fn detach_waits_for_active_leases_and_serializes_metal_teardown() {
        let loader = Arc::new(
            MockLoader::new(Duration::from_millis(30))
                .with_shutdown_delay(Duration::from_millis(60)),
        );
        loader.set_uma("m1", 35);
        loader.set_uma("m2", 35);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: DEFAULT_MAX_EPOCH_WINDOW,
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();

        for name in ["m1", "m2"] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), format!("/tmp/{name}")],
                preload: false,
                replace: false,
            })
            .unwrap();
        }

        let lease_m1 = mgr
            .acquire_model("m1", est(128, 64), no_cancel())
            .expect("wake m1");

        // Start detaching m1 while lease_m1 is active: detach must wait for lease_m1!
        let mgr_d = Arc::clone(&mgr);
        let detach_thread = std::thread::spawn(move || mgr_d.detach_model("m1"));
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(
            loader.shutdowns.load(Ordering::SeqCst),
            0,
            "detach must not shut down a model while active leases are held"
        );

        // Concurrently wake m2 while m1 is detaching: m2 must serialize behind m1's shutdown!
        let mgr_m2 = Arc::clone(&mgr);
        let m2_thread =
            std::thread::spawn(move || mgr_m2.acquire_model("m2", est(128, 64), no_cancel()));

        drop(lease_m1);
        let detach_resp = detach_thread.join().unwrap().expect("detach succeeds");
        assert!(detach_resp.was_loaded);
        let lease_m2 = m2_thread.join().unwrap().expect("m2 wakes after detach");
        drop(lease_m2);

        assert_eq!(
            loader.peak_live_engines.load(Ordering::SeqCst),
            1,
            "detach teardown and next wake must strictly serialize on Metal"
        );
    }

    struct DownloadingLoader {
        inner: MockLoader,
        prepares_started: Arc<AtomicUsize>,
        cancel_observed: Arc<AtomicBool>,
    }

    impl ModelLoader for DownloadingLoader {
        fn validate(
            &self,
            served_model_name: &str,
            arguments: &[String],
        ) -> Result<ValidatedModelSpec, String> {
            self.inner.validate(served_model_name, arguments)
        }

        fn prepare(
            &self,
            served_model_name: &str,
            arguments: &[String],
            cancel: &AtomicBool,
        ) -> Result<PreparedModel, String> {
            if self.prepares_started.fetch_add(1, Ordering::SeqCst) > 0 {
                return self.inner.prepare(served_model_name, arguments, cancel);
            }
            let deadline = Instant::now() + Duration::from_secs(30);
            while !cancel.load(Ordering::SeqCst) {
                if Instant::now() >= deadline {
                    return Err("download was never canceled".to_string());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            self.cancel_observed.store(true, Ordering::SeqCst);
            Err("download canceled".to_string())
        }
    }

    struct DownloadHarness {
        mgr: Arc<ModelManager>,
        prepares_started: Arc<AtomicUsize>,
        cancel_observed: Arc<AtomicBool>,
    }

    fn downloading_manager() -> DownloadHarness {
        let prepares_started = Arc::new(AtomicUsize::new(0));
        let cancel_observed = Arc::new(AtomicBool::new(false));
        let loader = Arc::new(DownloadingLoader {
            inner: MockLoader::new(Duration::from_millis(10)),
            prepares_started: Arc::clone(&prepares_started),
            cancel_observed: Arc::clone(&cancel_observed),
        });
        let mgr = ModelManager::new(
            loader as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: DEFAULT_MAX_EPOCH_WINDOW,
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();
        mgr.attach_model(AttachRequest {
            served_model_name: "dl".to_string(),
            arguments: vec!["--model".to_string(), "/tmp/dl".to_string()],
            preload: false,
            replace: false,
        })
        .unwrap();
        DownloadHarness {
            mgr,
            prepares_started,
            cancel_observed,
        }
    }

    fn wake_during_download(
        harness: &DownloadHarness,
    ) -> std::thread::JoinHandle<Result<ResolvedModel, ResolveModelError>> {
        let mgr = Arc::clone(&harness.mgr);
        let wake_thread =
            std::thread::spawn(move || mgr.acquire_model("dl", est(128, 64), no_cancel()));
        let deadline = Instant::now() + Duration::from_secs(5);
        while harness.prepares_started.load(Ordering::SeqCst) == 0 {
            assert!(Instant::now() < deadline, "prepare never started");
            std::thread::sleep(Duration::from_millis(5));
        }
        wake_thread
    }

    #[test]
    fn detach_cancels_in_flight_download_instead_of_waiting() {
        let harness = downloading_manager();
        let wake_thread = wake_during_download(&harness);

        let detach_resp = harness.mgr.detach_model("dl").expect("detach succeeds");
        assert!(!detach_resp.was_loaded);
        assert!(
            harness.cancel_observed.load(Ordering::SeqCst),
            "detach must cancel the download instead of waiting for it"
        );
        assert!(matches!(
            wake_thread.join().unwrap(),
            Err(ResolveModelError::NotFound(_))
        ));
    }

    #[test]
    fn attach_replace_cancels_in_flight_download_and_replacement_wakes() {
        let harness = downloading_manager();
        let wake_thread = wake_during_download(&harness);

        harness
            .mgr
            .attach_model(AttachRequest {
                served_model_name: "dl".to_string(),
                arguments: vec!["--model".to_string(), "/tmp/dl2".to_string()],
                preload: false,
                replace: true,
            })
            .expect("replace succeeds");
        assert!(
            harness.cancel_observed.load(Ordering::SeqCst),
            "replace must cancel the download instead of waiting for it"
        );
        assert!(matches!(
            wake_thread.join().unwrap(),
            Err(ResolveModelError::NotFound(_))
        ));

        let lease = harness
            .mgr
            .acquire_model("dl", est(128, 64), no_cancel())
            .expect("replacement slot wakes cleanly");
        drop(lease);
    }

    #[test]
    fn shutdown_all_cancels_in_flight_download() {
        let harness = downloading_manager();
        let wake_thread = wake_during_download(&harness);

        harness.mgr.shutdown_all();
        assert!(matches!(
            wake_thread.join().unwrap(),
            Err(ResolveModelError::ShuttingDown)
        ));
        assert!(
            harness.cancel_observed.load(Ordering::SeqCst),
            "shutdown must cancel the download instead of waiting for it"
        );
    }

    #[test]
    fn free_capacity_election_does_not_deadlock_with_oversized_cold_model() {
        // Under Auto (48G budget): m_busy (30G) is loaded and active;
        // m_small (10G) fits free alongside m_busy, while m_big (35G) needs eviction.
        // Free-capacity election MUST elect m_small instead of letting m_big wedge.
        let loader = Arc::new(MockLoader::new(Duration::from_millis(10)));
        loader.set_uma("m_busy", 30);
        loader.set_uma("m_small", 10);
        loader.set_uma("m_big", 35);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Auto,
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(30),
                idle_switch_grace: Duration::ZERO,
            },
        )
        .unwrap();

        for name in ["m_busy", "m_small", "m_big"] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), format!("/tmp/{name}")],
                preload: false,
                replace: false,
            })
            .unwrap();
        }
        // Seed last_known_uma_bytes so scheduler knows m_small=10 and m_big=35.
        {
            let mut guard = mgr.state.lock().unwrap();
            guard.slots.get_mut("m_small").unwrap().last_known_uma_bytes = 10;
            guard.slots.get_mut("m_big").unwrap().last_known_uma_bytes = 35;
        }

        let busy_lease = mgr
            .acquire_model("m_busy", est(512, 256), no_cancel())
            .expect("wake m_busy");

        // Enqueue a huge batch on m_big AND 1 small request on m_small while m_busy is held.
        let mgr_big = Arc::clone(&mgr);
        let big_thread =
            std::thread::spawn(move || mgr_big.acquire_model("m_big", est(4096, 512), no_cancel()));
        std::thread::sleep(Duration::from_millis(20));

        // m_small fits free (30 + 10 <= 48) -> MUST wake immediately while m_busy is still held!
        let small_lease = mgr
            .acquire_model("m_small", est(32, 16), no_cancel())
            .expect("m_small wakes alongside m_busy");
        assert_eq!(loader.live_engines.load(Ordering::SeqCst), 2);
        drop(small_lease);
        drop(busy_lease);

        let big_lease = big_thread
            .join()
            .unwrap()
            .expect("m_big wakes once m_busy and m_small finish");
        drop(big_lease);
    }

    #[test]
    fn idle_switch_grace_bridges_multi_turn_gap_and_yields_immediately_after_drain() {
        let loader = Arc::new(MockLoader::new(Duration::from_millis(5)));
        loader.set_uma("alpha", 10);
        loader.set_uma("beta", 10);
        let grace = Duration::from_millis(200);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(60),
                idle_switch_grace: grace,
            },
        )
        .unwrap();

        for name in ["alpha", "beta"] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), format!("/tmp/{name}")],
                preload: false,
                replace: false,
            })
            .unwrap();
        }

        // Seed long switch costs so busy amortization does not expire during the test.
        let lease_a1 = mgr
            .acquire_model("alpha", est(64, 32), no_cancel())
            .expect("wake alpha");
        {
            let mut guard = mgr.state.lock().unwrap();
            let a = guard.slots.get_mut("alpha").unwrap();
            a.ewma_switch_ms = 10_000.0;
            a.has_measured_switch = true;
            let b = guard.slots.get_mut("beta").unwrap();
            b.ewma_switch_ms = 10_000.0;
            b.has_measured_switch = true;
        }
        // Turn 1 on alpha finishes -> enters post-active idle grace window.
        drop(lease_a1);

        // Beta arrives immediately during alpha's tool-execution gap.
        let beta_started = Instant::now();
        let mgr_b = Arc::clone(&mgr);
        let beta_thread =
            std::thread::spawn(move || mgr_b.acquire_model("beta", est(64, 32), no_cancel()));

        // 50ms later (< 200ms grace), alpha's Turn 2 arrives -> MUST stay hot on alpha without unloading!
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(
            loader.shutdowns.load(Ordering::SeqCst),
            0,
            "alpha must stay warm inside idle_switch_grace"
        );
        let lease_a2 = mgr
            .acquire_model("alpha", est(64, 32), no_cancel())
            .expect("alpha turn 2 stays warm");
        assert_eq!(loader.loads.load(Ordering::SeqCst), 1);
        drop(lease_a2);

        // Now alpha truly goes idle -> after `grace`, beta wakes cleanly.
        let lease_b = beta_thread.join().unwrap().expect("beta wakes after grace");
        assert!(
            beta_started.elapsed() >= grace,
            "beta must wait until alpha's post-active idle grace elapses"
        );
        assert_eq!(loader.shutdowns.load(Ordering::SeqCst), 1);

        // Once beta has been idle past `grace`, switching back to alpha is immediate (0 ms grace wait).
        drop(lease_b);
        {
            let mut guard = mgr.state.lock().unwrap();
            guard.slots.get_mut("beta").unwrap().last_active_at =
                Some(Instant::now() - grace - Duration::from_millis(50));
        }
        let back_started = Instant::now();
        let lease_a3 = mgr
            .acquire_model("alpha", est(64, 32), no_cancel())
            .expect("immediate switch once idle past grace");
        assert!(
            back_started.elapsed() < Duration::from_millis(120),
            "already-idle model must yield immediately without waiting an extra grace window"
        );
        drop(lease_a3);
    }

    #[test]
    fn round_trip_amortization_protects_fast_resident_against_heavy_cold_model() {
        let loader = Arc::new(MockLoader::new(Duration::from_millis(5)));
        loader.set_uma("fast", 10);
        loader.set_uma("heavy", 10);
        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: None,
                uma_total_bytes: Some(64),
                uma_budget_bytes: Some(48),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(60),
                idle_switch_grace: Duration::from_secs(5),
            },
        )
        .unwrap();

        for name in ["fast", "heavy"] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), format!("/tmp/{name}")],
                preload: false,
                replace: false,
            })
            .unwrap();
        }

        let lease_fast = mgr
            .acquire_model("fast", est(64, 32), no_cancel())
            .expect("wake fast");

        // Simulate qwen4 (5s load) resident for 15s while inkling2 (31s load) is waiting.
        // Old 2 * T_resident = 10s would prematurely drain `fast`, whereas round-trip
        // T_resident + T_waiting = 36s protects `fast` until 36s elapse.
        let now = Instant::now();
        {
            let mut guard = mgr.state.lock().unwrap();
            let fast = guard.slots.get_mut("fast").unwrap();
            fast.ewma_switch_ms = 5_000.0;
            fast.has_measured_switch = true;
            fast.epoch_started_at = Some(now - Duration::from_secs(15));

            let heavy = guard.slots.get_mut("heavy").unwrap();
            heavy.ewma_switch_ms = 31_000.0;
            heavy.has_measured_switch = true;
            heavy.waiting.push_back(QueuedRequestEntry {
                ticket_id: 999,
                estimate: est(128, 64),
                enqueued_at: now - Duration::from_secs(1),
                admitted: false,
            });
            guard.recompute_cold_waiting();
            mgr.evaluate_drain_locked(&mut guard, now);
            assert!(
                !guard.draining_models.contains("fast"),
                "fast resident (15s elapsed) must not drain early for heavy 31s cold model (round-trip 36s)"
            );

            // Once 37s have elapsed (>= 5s + 31s), Smart Drain engages cleanly.
            guard.slots.get_mut("fast").unwrap().epoch_started_at =
                Some(now - Duration::from_secs(37));
            mgr.evaluate_drain_locked(&mut guard, now);
            assert!(
                guard.draining_models.contains("fast"),
                "fast resident must enter Smart Drain once round-trip quantum (36s) elapses"
            );
            guard.slots.get_mut("heavy").unwrap().waiting.clear();
            guard.recompute_cold_waiting();
        }
        drop(lease_fast);
    }

    #[test]
    fn decision_model_kind_persists_across_restart_sleep_and_wake() {
        let reg_path = temp_registry_path("decision-persist");
        let loader = Arc::new(MockLoader::new(Duration::from_millis(5)));
        loader.set_kind("clef-flash", ModelKind::Decision);
        loader.set_uma("clef-flash", 6 * 1024 * 1024 * 1024);

        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: Some(reg_path.clone()),
                uma_total_bytes: Some(64 * 1024 * 1024 * 1024),
                uma_budget_bytes: Some(48 * 1024 * 1024 * 1024),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(60),
                idle_switch_grace: Duration::from_secs(5),
            },
        )
        .unwrap();

        let attach_resp = mgr
            .attach_model(AttachRequest {
                served_model_name: "clef-flash".to_string(),
                arguments: vec!["--model".to_string(), "/tmp/clef-flash".to_string()],
                preload: false,
                replace: false,
            })
            .unwrap();
        assert_eq!(attach_resp.model.kind, ModelKind::Decision);
        assert_eq!(attach_resp.model.state, "sleeping");
        assert_eq!(loader.loads.load(Ordering::SeqCst), 0);

        // Verify persisted JSON carries `"kind": "decision"`.
        let persisted = load_persisted_registry(&reg_path).unwrap();
        assert_eq!(persisted.len(), 1);
        assert_eq!(persisted[0].kind, ModelKind::Decision);

        // Restart into a fresh manager: sleeping model retains `ModelKind::Decision`.
        let shared = SharedModelManager(Arc::clone(&mgr));
        let entry = shared.lookup_model("clef-flash").expect("entry exists");
        assert_eq!(entry.kind, ModelKind::Decision);
        assert_eq!(entry.capabilities(), &["systemone"]);

        let restarted_loader = Arc::new(MockLoader::new(Duration::from_millis(5)));
        restarted_loader.set_kind("clef-flash", ModelKind::Decision);
        let restarted = ModelManager::new(
            Arc::clone(&restarted_loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: Some(reg_path.clone()),
                uma_total_bytes: Some(64 * 1024 * 1024 * 1024),
                uma_budget_bytes: Some(48 * 1024 * 1024 * 1024),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(1)),
                max_epoch_duration: Duration::from_secs(60),
                idle_switch_grace: Duration::from_secs(5),
            },
        )
        .unwrap();
        let shared_restarted = SharedModelManager(Arc::clone(&restarted));
        assert_eq!(
            shared_restarted.lookup_kind("clef-flash"),
            Some(ModelKind::Decision)
        );
        assert_eq!(restarted_loader.loads.load(Ordering::SeqCst), 0);

        // Wake on demand returns `ModelRuntime::Decision`.
        let resolved = restarted
            .acquire_model("clef-flash", RequestTokenEstimate::default(), no_cancel())
            .expect("wake decision model");
        assert_eq!(resolved.kind(), ModelKind::Decision);
        assert!(resolved.runtime.as_decision().is_some());
        assert!(resolved.runtime.as_generation().is_none());
        drop(resolved);

        // Idle reaper puts Decision model back to sleep while retaining `kind = Decision`.
        let evicted = restarted.reap_idle_models(Instant::now() + Duration::from_secs(5));
        assert_eq!(evicted, 1);
        let status = shared_restarted.status();
        assert_eq!(status.models[0].state, "sleeping");
        assert_eq!(status.models[0].kind, ModelKind::Decision);

        // Uncached HF restart (`validated_kind = None`) preserves persisted Decision kind,
        // whereas fresh cached inspection (`validated_kind = Some(Generation)`) overrides
        // a stale persisted Decision kind even for `hf:` specs.
        let uncached_loader = Arc::new(MockLoader::new(Duration::from_millis(5)));
        uncached_loader.set_validated_kind("clef-flash", None);
        let uncached_mgr = ModelManager::new(
            Arc::clone(&uncached_loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: Some(reg_path.clone()),
                uma_total_bytes: Some(64 * 1024 * 1024 * 1024),
                uma_budget_bytes: Some(48 * 1024 * 1024 * 1024),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(1)),
                max_epoch_duration: Duration::from_secs(60),
                idle_switch_grace: Duration::from_secs(5),
            },
        )
        .unwrap();
        assert_eq!(
            SharedModelManager(Arc::clone(&uncached_mgr)).lookup_kind("clef-flash"),
            Some(ModelKind::Decision)
        );

        let refreshed_loader = Arc::new(MockLoader::new(Duration::from_millis(5)));
        refreshed_loader.set_validated_kind("clef-flash", Some(ModelKind::Generation));
        let refreshed_mgr = ModelManager::new(
            Arc::clone(&refreshed_loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: Some(reg_path.clone()),
                uma_total_bytes: Some(64 * 1024 * 1024 * 1024),
                uma_budget_bytes: Some(48 * 1024 * 1024 * 1024),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(1)),
                max_epoch_duration: Duration::from_secs(60),
                idle_switch_grace: Duration::from_secs(5),
            },
        )
        .unwrap();
        assert_eq!(
            SharedModelManager(Arc::clone(&refreshed_mgr)).lookup_kind("clef-flash"),
            Some(ModelKind::Generation)
        );

        // Fresh attach of an uncached `hf:` Decision model (`validated_kind = None`,
        // `preload = false`) starts with `kind_verified = false` so `/v1/systemone`
        // is not deadlocked pre-wake; first wake discovers `ModelKind::Decision`,
        // marks `kind_verified = true`, and persists both.
        let uncached_hf_loader = Arc::new(MockLoader::new(Duration::from_millis(5)));
        uncached_hf_loader.set_kind("clef-hf", ModelKind::Decision);
        uncached_hf_loader.set_validated_kind("clef-hf", None);
        let hf_reg_path = std::env::temp_dir().join(format!(
            "genie-registry-uncached-hf-{}.json",
            std::process::id()
        ));
        let _ = fs::remove_file(&hf_reg_path);
        let hf_mgr = ModelManager::new(
            Arc::clone(&uncached_hf_loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: Some(hf_reg_path.clone()),
                uma_total_bytes: Some(64 * 1024 * 1024 * 1024),
                uma_budget_bytes: Some(48 * 1024 * 1024 * 1024),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(60),
                idle_switch_grace: Duration::from_secs(5),
            },
        )
        .unwrap();
        hf_mgr
            .attach_model(AttachRequest {
                served_model_name: "clef-hf".to_string(),
                arguments: vec!["--model-hf".to_string(), "org/clef-flash".to_string()],
                preload: false,
                replace: false,
            })
            .unwrap();
        let hf_shared = SharedModelManager(Arc::clone(&hf_mgr));
        let pre_wake = hf_shared.lookup_model("clef-hf").expect("entry exists");
        assert!(!pre_wake.kind_verified);

        let woken = hf_mgr
            .acquire_model("clef-hf", RequestTokenEstimate::default(), no_cancel())
            .expect("uncached hf decision model wakes");
        assert_eq!(woken.kind(), ModelKind::Decision);
        drop(woken);

        let post_wake = hf_shared.lookup_model("clef-hf").expect("entry exists");
        assert!(post_wake.kind_verified);
        assert_eq!(post_wake.kind, ModelKind::Decision);
        let persisted_hf = load_persisted_registry(&hf_reg_path).unwrap();
        assert_eq!(persisted_hf[0].kind, ModelKind::Decision);
        assert!(persisted_hf[0].kind_verified);

        // Legacy persisted registry lacking `kind_verified` defaults to `false`
        // so upgraded uncached `hf:` Decision entries reconcile on first wake.
        fs::write(
            &hf_reg_path,
            r#"{"version":1,"models":[{"served_model_name":"clef-hf","arguments":["--model-hf","org/clef-flash"],"created":1729555200,"kind":"generation"}]}"#,
        )
        .unwrap();
        let legacy = load_persisted_registry(&hf_reg_path).unwrap();
        assert_eq!(legacy.len(), 1);
        assert!(!legacy[0].kind_verified);
        let _ = fs::remove_file(&hf_reg_path);

        let _ = fs::remove_file(&reg_path);
    }

    #[test]
    fn decision_model_propagates_max_images_across_sleep_and_wake() {
        struct MaxImagesLoader {
            max_images: usize,
        }
        impl ModelLoader for MaxImagesLoader {
            fn validate(
                &self,
                _served_model_name: &str,
                arguments: &[String],
            ) -> Result<ValidatedModelSpec, String> {
                Ok(ValidatedModelSpec {
                    source_label: arguments.join(" "),
                    kind: Some(ModelKind::Decision),
                    default_context: Some(65_536),
                    max_concurrency: 4,
                    max_images: self.max_images,
                    output_format: OutputFormat::Qwen4,
                    idle_timeout_override: None,
                    agent_metadata: ModelAgentMetadata {
                        kind_verified: true,
                        ..Default::default()
                    },
                })
            }

            fn prepare(
                &self,
                _served_model_name: &str,
                _arguments: &[String],
                _cancel: &AtomicBool,
            ) -> Result<PreparedModel, String> {
                let max_images = self.max_images;
                Ok(PreparedModel {
                    kind: ModelKind::Decision,
                    estimated_uma_bytes: 16 * 1024 * 1024 * 1024,
                    context: 65_536,
                    max_concurrency: 4,
                    max_images,
                    output_format: OutputFormat::Qwen4,
                    agent_metadata: ModelAgentMetadata {
                        kind_verified: true,
                        ..Default::default()
                    },
                    opener: Box::new(move || {
                        Ok(LoadedModelHandle {
                            runtime: ModelRuntime::Decision(Arc::new(DummyDecisionEngine)),
                            shutdown: Box::new(|| {}),
                            context: 65_536,
                            max_concurrency: 4,
                            max_images,
                            output_format: OutputFormat::Qwen4,
                            estimated_uma_bytes: 16 * 1024 * 1024 * 1024,
                            agent_metadata: ModelAgentMetadata {
                                kind_verified: true,
                                ..Default::default()
                            },
                        })
                    }),
                })
            }
        }

        let reg_path = temp_registry_path("max-images-prop");
        let _ = fs::remove_file(&reg_path);
        let mgr = ModelManager::new(
            Arc::new(MaxImagesLoader { max_images: 32 }),
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: Some(reg_path.clone()),
                uma_total_bytes: Some(64 * 1024 * 1024 * 1024),
                uma_budget_bytes: Some(48 * 1024 * 1024 * 1024),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(60),
                idle_switch_grace: Duration::from_secs(5),
            },
        )
        .unwrap();

        mgr.attach_model(AttachRequest {
            served_model_name: "clef-2".to_string(),
            arguments: vec![
                "--model".to_string(),
                "/tmp/clef-2".to_string(),
                "--max-images".to_string(),
                "32".to_string(),
            ],
            preload: false,
            replace: false,
        })
        .unwrap();

        let shared = SharedModelManager(Arc::clone(&mgr));
        // Sleeping pre-wake ModelEntry advertises Decision + max_images=32.
        let sleeping = shared.lookup_model("clef-2").expect("sleeping entry");
        assert_eq!(sleeping.kind, ModelKind::Decision);
        assert_eq!(sleeping.limits.max_images, 32);

        // Waking preserves Decision + max_images=32.
        let lease = mgr
            .acquire_model("clef-2", RequestTokenEstimate::default(), no_cancel())
            .expect("wake clef-2");
        assert_eq!(lease.kind(), ModelKind::Decision);
        drop(lease);
        let loaded = shared.lookup_model("clef-2").expect("loaded entry");
        assert_eq!(loaded.kind, ModelKind::Decision);
        assert_eq!(loaded.limits.max_images, 32);

        let _ = fs::remove_file(&reg_path);
    }

    #[test]
    fn transcription_model_persists_sleeps_wakes_and_enforces_six_way_pre_wake_http_400() {
        use std::io::{Read, Write};
        use std::net::TcpStream;

        let reg_path = temp_registry_path("three-way-sleep-wake-400");
        let _ = fs::remove_file(&reg_path);

        let loader = Arc::new(MockLoader::new(Duration::ZERO));
        loader.set_kind("gen-model", ModelKind::Generation);
        loader.set_kind("dec-model", ModelKind::Decision);
        loader.set_kind("asr-model", ModelKind::Transcription);

        let mgr = ModelManager::new(
            Arc::clone(&loader) as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:0".to_string(),
                registry_path: Some(reg_path.clone()),
                uma_total_bytes: Some(64 * 1024 * 1024 * 1024),
                uma_budget_bytes: Some(48 * 1024 * 1024 * 1024),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: Some(Duration::from_secs(60)),
                max_epoch_duration: Duration::from_secs(60),
                idle_switch_grace: Duration::from_secs(5),
            },
        )
        .unwrap();

        for (name, path) in [
            ("gen-model", "/tmp/gen-model"),
            ("dec-model", "/tmp/dec-model"),
            ("asr-model", "/tmp/asr-model"),
        ] {
            mgr.attach_model(AttachRequest {
                served_model_name: name.to_string(),
                arguments: vec!["--model".to_string(), path.to_string()],
                preload: false,
                replace: false,
            })
            .unwrap();
        }

        // Persisted registry preserves all three ModelKind variants across restart.
        let persisted = load_persisted_registry(&reg_path).unwrap();
        assert_eq!(persisted.len(), 3);
        let persisted_asr = persisted
            .iter()
            .find(|s| s.served_model_name == "asr-model")
            .expect("asr-model persisted");
        assert_eq!(persisted_asr.kind, ModelKind::Transcription);
        assert!(persisted_asr.kind_verified);

        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();

        let shared_router = Arc::new(SharedModelManager(Arc::clone(&mgr)));
        let (addr, shutdown, server_handle) = rt.block_on(async {
            let bound = server::serve::bind_router(
                shared_router as Arc<dyn server::engine::ModelRouter>,
                &server::serve::RouterServeConfig {
                    host: "127.0.0.1".to_string(),
                    port: 0,
                    max_body_bytes: server::Limits::default().max_body_bytes,
                    max_audio_body_bytes: server::Limits::default().max_audio_body_bytes,
                    block_private_image_urls: false,
                },
            )
            .await
            .expect("bind router");
            let addr = bound.addr;
            let token = tokio_util::sync::CancellationToken::new();
            let handle = tokio::spawn(server::serve::run(bound, token.clone()));
            (addr, token, handle)
        });

        let send_http = |path: &str, content_type: &str, body: &[u8]| -> (u16, String) {
            let mut stream = TcpStream::connect(addr).expect("connect test server");
            let head = format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(head.as_bytes()).unwrap();
            stream.write_all(body).unwrap();
            let mut raw = Vec::new();
            stream.read_to_end(&mut raw).unwrap();
            let text = String::from_utf8_lossy(&raw).into_owned();
            let status = text
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(0);
            (status, text)
        };

        let chat_body = |model: &str| {
            format!(r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}]}}"#)
                .into_bytes()
        };
        let sys1_body = |model: &str| {
            format!(
                r#"{{"model":"{model}","state":"hello","questions":{{"q1":{{"type":"noul"}}}}}}"#
            )
            .into_bytes()
        };
        let audio_multipart = |model: &str, extra_text: Option<&str>| {
            let b = "genie-boundary";
            let mut out = Vec::new();
            out.extend_from_slice(
                format!(
                    "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFFfake\r\n\
                     --{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n"
                )
                .as_bytes(),
            );
            if let Some(txt) = extra_text {
                out.extend_from_slice(
                    format!(
                        "--{b}\r\nContent-Disposition: form-data; name=\"text\"\r\n\r\n{txt}\r\n"
                    )
                    .as_bytes(),
                );
            }
            out.extend_from_slice(format!("--{b}--\r\n").as_bytes());
            out
        };

        // All 6 cross-endpoint mismatches MUST fail fast with HTTP 400 without waking any model.
        let cases: Vec<(&str, &str, Vec<u8>)> = vec![
            (
                "/v1/chat/completions",
                "application/json",
                chat_body("dec-model"),
            ),
            (
                "/v1/chat/completions",
                "application/json",
                chat_body("asr-model"),
            ),
            ("/v1/systemone", "application/json", sys1_body("gen-model")),
            ("/v1/systemone", "application/json", sys1_body("asr-model")),
            (
                "/v1/audio/transcriptions",
                "multipart/form-data; boundary=genie-boundary",
                audio_multipart("gen-model", None),
            ),
            (
                "/v1/audio/transcriptions",
                "multipart/form-data; boundary=genie-boundary",
                audio_multipart("dec-model", None),
            ),
            (
                "/v1/audio/alignments",
                "multipart/form-data; boundary=genie-boundary",
                audio_multipart("gen-model", Some("hello")),
            ),
            (
                "/v1/audio/alignments",
                "multipart/form-data; boundary=genie-boundary",
                audio_multipart("dec-model", Some("hello")),
            ),
        ];
        for (path, ct, body) in cases {
            let (status, resp) = send_http(path, ct, &body);
            assert_eq!(status, 400, "path={path} expected 400, got {resp}");
        }
        assert_eq!(
            loader.loads.load(Ordering::SeqCst),
            0,
            "pre-wake 400 guards must never wake sleeping models"
        );

        // Wake `asr-model` via POST /v1/audio/transcriptions and POST /v1/audio/alignments.
        let (st_tr, body_tr) = send_http(
            "/v1/audio/transcriptions",
            "multipart/form-data; boundary=genie-boundary",
            &audio_multipart("asr-model", None),
        );
        assert_eq!(st_tr, 200, "transcriptions failed: {body_tr}");
        let (st_al, body_al) = send_http(
            "/v1/audio/alignments",
            "multipart/form-data; boundary=genie-boundary",
            &audio_multipart("asr-model", Some("ok")),
        );
        assert_eq!(st_al, 200, "alignments failed: {body_al}");
        assert_eq!(loader.loads.load(Ordering::SeqCst), 1);

        // Wake `dec-model` under `--max-loaded-models 1`: evicts `asr-model` cleanly.
        let (st_dec, body_dec) =
            send_http("/v1/systemone", "application/json", &sys1_body("dec-model"));
        assert_eq!(st_dec, 200, "systemone failed: {body_dec}");
        assert_eq!(loader.peak_live_engines.load(Ordering::SeqCst), 1);
        assert_eq!(loader.shutdowns.load(Ordering::SeqCst), 1);

        // Re-wake `asr-model` after eviction.
        let (st_tr2, body_tr2) = send_http(
            "/v1/audio/transcriptions",
            "multipart/form-data; boundary=genie-boundary",
            &audio_multipart("asr-model", None),
        );
        assert_eq!(st_tr2, 200, "re-wake transcriptions failed: {body_tr2}");
        assert_eq!(loader.peak_live_engines.load(Ordering::SeqCst), 1);

        shutdown.cancel();
        rt.block_on(async {
            let _ = server_handle.await;
        });
        mgr.shutdown_all();
        let _ = fs::remove_file(&reg_path);
    }

    #[test]
    fn multi_model_moe_co_residency_caps_keep_two_models_resident_without_eviction_cascade() {
        use crate::planner::{
            plan_runtime, HostProfile, ModelArchitecture, ModelProfile, PlannerConstraints,
        };
        use metal::nn::moe_pool::MoeSlotPrecision;

        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * 1024 * 1024;

        let host_64g = HostProfile {
            chip_name: "Mock Apple 64G".to_string(),
            gpu_family_label: "apple10, metal4".to_string(),
            supports_tensor_ops: true,
            total_uma_bytes: 64 * GIB,
            working_set_bytes: 48 * GIB,
        };
        let qwen4_bpe = MoeSlotPrecision::from_affine_geometry(4, 2048, 512)
            .unwrap()
            .bytes_per_expert()
            .unwrap();
        let routed_16_88g = (40usize * 256usize * qwen4_bpe) as u64;
        let specs = vec![
            blocks::LayerExpertSpec {
                num_experts: 256,
                top_k: 8,
                bytes_per_expert: qwen4_bpe,
                visit_weight: 1,
            };
            40
        ];

        let qwen4_profile = ModelProfile {
            source_label: "mock:qwen4".to_string(),
            is_remote: false,
            kind: ModelKind::Generation,
            architecture: ModelArchitecture::Qwen4Moe,
            supports_vision: true,
            supports_video: false,
            quant_label: "Q4G64".to_string(),
            max_position_embeddings: 262_144,
            full_attention_layers: 10,
            kv_heads: 2,
            head_dim: 256,
            fixed_kv_bytes_per_token: None,
            extra_kv_bytes_per_token: 0,
            lazy_vision_weight_bytes: 0,
            gdn_layers: 30,
            gdn_conv_bytes_per_layer: 0,
            gdn_state_bytes_per_layer_bf16: 13 * MIB,
            gdn_state_bytes_per_layer_int8: 13 * MIB,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: 3584 * MIB + routed_16_88g,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 11 * GIB,
            disk_backed_label: Some("PLE (mmap)"),
            non_expert_weight_bytes: Some(3584 * MIB),
            routed_expert_weight_bytes: Some(routed_16_88g),
            moe_layer_specs: specs.clone(),
            moe_shared_staging_bytes: 0,
            bundled_speculator_bytes: 750 * MIB,
            bundled_speculator_label: Some("speculator/".to_string()),
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes: 31 * GIB,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
            is_zero_copy_gguf: false,
        };
        let clef2_profile = ModelProfile {
            source_label: "mock:clef2".to_string(),
            kind: ModelKind::Decision,
            resident_weight_bytes: 3584 * MIB + 218 * MIB + routed_16_88g,
            joint_head_weight_bytes: 218 * MIB,
            non_expert_weight_bytes: Some(3584 * MIB + 218 * MIB),
            bundled_speculator_bytes: 0,
            bundled_speculator_label: None,
            ..qwen4_profile.clone()
        };

        struct SeenPrepareRecord {
            name: String,
            cap: Option<usize>,
            peak_uma_bytes: u64,
        }

        struct CoResidentMoeLoader {
            host: HostProfile,
            qwen4: ModelProfile,
            clef2: ModelProfile,
            seen_validate_plans: Mutex<Vec<(String, usize, usize)>>,
            seen_prepares: Mutex<Vec<SeenPrepareRecord>>,
            shutdowns: Arc<AtomicUsize>,
        }

        impl ModelLoader for CoResidentMoeLoader {
            fn validate(
                &self,
                served_model_name: &str,
                _arguments: &[String],
            ) -> Result<ValidatedModelSpec, String> {
                let profile = if served_model_name == "clef2" {
                    &self.clef2
                } else {
                    &self.qwen4
                };
                // Default PlannerConstraints (`context: None, concurrency: None`) matching
                // real zero-config `genie serve --max-loaded-models 2|auto` + `genie attach`.
                let constraints = PlannerConstraints::default();
                let plan = plan_runtime(&self.host, profile, &constraints);
                self.seen_validate_plans.lock().unwrap().push((
                    served_model_name.to_string(),
                    plan.context,
                    plan.concurrency,
                ));
                Ok(ValidatedModelSpec {
                    source_label: format!("mock:{served_model_name}"),
                    kind: Some(profile.kind),
                    default_context: Some(plan.context),
                    max_concurrency: plan.concurrency,
                    max_images: 16,
                    output_format: OutputFormat::Qwen4,
                    idle_timeout_override: None,
                    agent_metadata: ModelAgentMetadata {
                        supports_vision: profile.supports_vision,
                        supports_video: profile.supports_video,
                        kind_verified: true,
                        ..Default::default()
                    },
                })
            }

            fn prepare(
                &self,
                served_model_name: &str,
                _arguments: &[String],
                _cancel: &AtomicBool,
            ) -> Result<PreparedModel, String> {
                let profile = if served_model_name == "clef2" {
                    &self.clef2
                } else {
                    &self.qwen4
                };
                // Default PlannerConstraints (`context: None, concurrency: None`): zero overrides.
                let constraints = PlannerConstraints::default();
                let plan = plan_runtime(&self.host, profile, &constraints);
                self.seen_prepares.lock().unwrap().push(SeenPrepareRecord {
                    name: served_model_name.to_string(),
                    cap: plan.auto_expert_pool_cap_bytes,
                    peak_uma_bytes: plan.estimated_peak_uma_bytes,
                });
                let kind = profile.kind;
                let agent_metadata = ModelAgentMetadata {
                    supports_vision: profile.supports_vision,
                    supports_video: profile.supports_video,
                    kind_verified: true,
                    ..Default::default()
                };
                let shutdowns = Arc::clone(&self.shutdowns);
                Ok(PreparedModel {
                    kind,
                    estimated_uma_bytes: plan.estimated_peak_uma_bytes,
                    context: plan.context,
                    max_concurrency: plan.concurrency,
                    max_images: 16,
                    output_format: OutputFormat::Qwen4,
                    agent_metadata: agent_metadata.clone(),
                    opener: Box::new(move || {
                        let runtime = match kind {
                            ModelKind::Decision => {
                                ModelRuntime::Decision(Arc::new(DummyDecisionEngine))
                            }
                            _ => ModelRuntime::Generation(Arc::new(DummyEngine)),
                        };
                        Ok(LoadedModelHandle {
                            runtime,
                            shutdown: Box::new(move || {
                                shutdowns.fetch_add(1, Ordering::SeqCst);
                            }),
                            context: plan.context,
                            max_concurrency: plan.concurrency,
                            max_images: 16,
                            output_format: OutputFormat::Qwen4,
                            estimated_uma_bytes: plan.estimated_peak_uma_bytes,
                            agent_metadata,
                        })
                    }),
                })
            }
        }

        for mode in [MaxLoadedModels::Fixed(2), MaxLoadedModels::Auto] {
            let shutdowns = Arc::new(AtomicUsize::new(0));
            let loader = Arc::new(CoResidentMoeLoader {
                host: host_64g.clone(),
                qwen4: qwen4_profile.clone(),
                clef2: clef2_profile.clone(),
                seen_validate_plans: Mutex::new(Vec::new()),
                seen_prepares: Mutex::new(Vec::new()),
                shutdowns: Arc::clone(&shutdowns),
            });
            let mgr = ModelManager::new(
                Arc::clone(&loader) as Arc<dyn ModelLoader>,
                ModelManagerConfig {
                    endpoint: "http://127.0.0.1:0".to_string(),
                    registry_path: None,
                    uma_total_bytes: Some(host_64g.total_uma_bytes),
                    uma_budget_bytes: Some(host_64g.safe_budget_bytes()),
                    max_loaded_models: mode,
                    default_idle_timeout: None,
                    max_epoch_duration: Duration::from_secs(60),
                    idle_switch_grace: Duration::from_secs(5),
                },
            )
            .expect("create co-resident ModelManager");

            // Attach both models sleeping first so attached_model_count == 2 for Auto too.
            for name in ["qwen4", "clef2"] {
                mgr.attach_model(AttachRequest {
                    served_model_name: name.to_string(),
                    arguments: vec!["--model".to_string(), format!("/mock/{name}")],
                    preload: false,
                    replace: false,
                })
                .expect("attach sleeping model");
            }

            // Confirm `validate` planned both attached models.
            {
                let v_plans = loader.seen_validate_plans.lock().unwrap();
                assert_eq!(v_plans.len(), 2);
            }

            // Wake qwen4, then wake clef2 while qwen4 is resident.
            let lease_qwen4 = mgr
                .acquire_model(
                    "qwen4",
                    RequestTokenEstimate::default(),
                    CancelToken::default(),
                )
                .expect("wake qwen4");
            drop(lease_qwen4);

            let lease_clef2 = mgr
                .acquire_model(
                    "clef2",
                    RequestTokenEstimate::default(),
                    CancelToken::default(),
                )
                .expect("wake clef2");
            drop(lease_clef2);

            // Default Auto planning keeps full single-model context and Identity-Slot
            // capacity without static 1/N halving: when waking clef2 after qwen4 would
            // exceed 64 GiB safe_budget, ModelManager cleanly evicts idle qwen4 and wakes
            // clef2 at full capacity without OOM.
            assert_eq!(
                shutdowns.load(Ordering::SeqCst),
                1,
                "mode={mode:?}: waking a second full-capacity 35B MoE exceeding safe_budget must cleanly evict idle model"
            );
            let shared = SharedModelManager(Arc::clone(&mgr));
            let status = shared.status();
            assert_eq!(status.models.len(), 2);
            let loaded: Vec<_> = status
                .models
                .iter()
                .filter(|m| m.state == "loaded")
                .collect();
            assert_eq!(loaded.len(), 1);
            assert_eq!(loaded[0].served_model_name, "clef2");
            assert!(
                loaded[0].estimated_uma_bytes <= host_64g.safe_budget_bytes(),
                "mode={mode:?}: active model estimated_uma_bytes ({}) must fit inside safe_budget_bytes ({})",
                loaded[0].estimated_uma_bytes,
                host_64g.safe_budget_bytes()
            );

            // Confirm both models planned full single-model Identity-Slot capacity.
            let seen = loader.seen_prepares.lock().unwrap();
            assert_eq!(seen.len(), 2);
            for rec in seen.iter() {
                assert!(rec.peak_uma_bytes <= host_64g.safe_budget_bytes());
                let cap_bytes = rec
                    .cap
                    .expect("Auto MoE model must receive auto_expert_pool_cap_bytes")
                    as u64;
                assert_eq!(
                    cap_bytes, routed_16_88g,
                    "mode={mode:?} model={}: default auto plan should keep full Identity-Slot capacity ({routed_16_88g})",
                    rec.name
                );
            }
            // Confirm sleeping `validate` metadata for the 2nd attached model (`clef2`) matches
            // its post-wake `prepare` `(context, concurrency)` identically.
            {
                let v_plans = loader.seen_validate_plans.lock().unwrap();
                let clef2_status = status
                    .models
                    .iter()
                    .find(|m| m.served_model_name == "clef2")
                    .unwrap();
                assert_eq!(v_plans[1].1, clef2_status.context.unwrap());
                assert_eq!(v_plans[1].2, clef2_status.max_concurrency);
            }

            mgr.shutdown_all();
        }
    }

    #[test]
    fn attach_model_with_progress_streams_prepare_and_load_updates() {
        struct ReportingLoader {
            inner: MockLoader,
        }

        impl ModelLoader for ReportingLoader {
            fn validate(
                &self,
                served_model_name: &str,
                arguments: &[String],
            ) -> Result<ValidatedModelSpec, String> {
                self.inner.validate(served_model_name, arguments)
            }

            fn prepare(
                &self,
                served_model_name: &str,
                arguments: &[String],
                cancel: &AtomicBool,
            ) -> Result<PreparedModel, String> {
                self.inner.prepare(served_model_name, arguments, cancel)
            }

            fn prepare_with_progress(
                &self,
                served_model_name: &str,
                arguments: &[String],
                cancel: &AtomicBool,
                on_progress: Option<AttachProgressCallback>,
            ) -> Result<PreparedModel, String> {
                if let Some(cb) = &on_progress {
                    cb(AttachProgressUpdate {
                        line: format!("resolving {served_model_name}..."),
                        in_place: false,
                    });
                    cb(AttachProgressUpdate {
                        line: "downloading owner/repo (1/1 files): 100% |████| 1.0 GiB/1.0 GiB"
                            .to_string(),
                        in_place: true,
                    });
                }
                self.inner.prepare(served_model_name, arguments, cancel)
            }
        }

        let reg_path = temp_registry_path("attach-progress");
        let loader = Arc::new(ReportingLoader {
            inner: MockLoader::new(Duration::from_millis(0)),
        });
        let mgr = ModelManager::new(
            loader as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                registry_path: Some(reg_path.clone()),
                endpoint: "http://127.0.0.1:8000".to_string(),
                default_idle_timeout: None,
                max_loaded_models: MaxLoadedModels::Fixed(1),
                uma_total_bytes: None,
                uma_budget_bytes: None,
                idle_switch_grace: Duration::from_secs(0),
                max_epoch_duration: DEFAULT_MAX_EPOCH_WINDOW,
            },
        )
        .unwrap();

        let seen: Arc<Mutex<Vec<AttachProgressUpdate>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_cb = Arc::clone(&seen);
        let resp = mgr
            .attach_model_with_progress(
                AttachRequest {
                    served_model_name: "qwen4".to_string(),
                    arguments: vec!["--model-hf".to_string(), "owner/repo".to_string()],
                    preload: true,
                    replace: false,
                },
                Some(Arc::new(move |update| {
                    seen_cb.lock().unwrap().push(update);
                })),
            )
            .expect("attach preload succeeds");

        assert_eq!(resp.model.state, "loaded");
        let updates = seen.lock().unwrap();
        assert_eq!(updates.len(), 3);
        assert_eq!(updates[0].line, "resolving qwen4...");
        assert!(!updates[0].in_place);
        assert!(updates[1].in_place);
        assert!(updates[1].line.contains("downloading owner/repo"));
        assert_eq!(
            updates[2].line,
            "loading model 'qwen4' into Metal memory..."
        );
        assert!(!updates[2].in_place);

        mgr.shutdown_all();
        let _ = fs::remove_file(&reg_path);
    }

    #[test]
    fn evictable_bytes_forwarded_and_opener_runs_after_victim_eviction() {
        const GIB: u64 = 1024 * 1024 * 1024;

        struct RecordingLoader {
            seen_open_shutdowns: Arc<Mutex<Vec<(String, usize)>>>,
            seen_validate_evictable: Arc<Mutex<Vec<(String, u64)>>>,
            seen_prepare_evictable: Arc<Mutex<Vec<(String, u64)>>>,
            shutdowns: Arc<AtomicUsize>,
        }

        impl ModelLoader for RecordingLoader {
            fn validate(
                &self,
                served_model_name: &str,
                _arguments: &[String],
            ) -> Result<ValidatedModelSpec, String> {
                Ok(ValidatedModelSpec {
                    source_label: format!("mock://{served_model_name}"),
                    kind: Some(ModelKind::Generation),
                    default_context: Some(262_144),
                    max_concurrency: 2,
                    max_images: 1,
                    output_format: OutputFormat::Qwen4,
                    idle_timeout_override: None,
                    agent_metadata: ModelAgentMetadata {
                        kind_verified: true,
                        ..Default::default()
                    },
                })
            }

            fn validate_with_evictable_bytes(
                &self,
                served_model_name: &str,
                arguments: &[String],
                evictable_uma_bytes: u64,
            ) -> Result<ValidatedModelSpec, String> {
                self.seen_validate_evictable
                    .lock()
                    .unwrap()
                    .push((served_model_name.to_string(), evictable_uma_bytes));
                self.validate(served_model_name, arguments)
            }

            fn prepare(
                &self,
                served_model_name: &str,
                _arguments: &[String],
                _cancel: &AtomicBool,
            ) -> Result<PreparedModel, String> {
                let uma_bytes = match served_model_name {
                    "small" => 2 * GIB,
                    _ => 30 * GIB,
                };
                let name = served_model_name.to_string();
                let seen_open_shutdowns = Arc::clone(&self.seen_open_shutdowns);
                let shutdowns = Arc::clone(&self.shutdowns);
                Ok(PreparedModel {
                    kind: ModelKind::Generation,
                    estimated_uma_bytes: uma_bytes,
                    context: 262_144,
                    max_concurrency: 2,
                    max_images: 1,
                    output_format: OutputFormat::Qwen4,
                    agent_metadata: ModelAgentMetadata {
                        kind_verified: true,
                        ..Default::default()
                    },
                    opener: Box::new(move || {
                        let observed_shutdowns = shutdowns.load(Ordering::SeqCst);
                        seen_open_shutdowns
                            .lock()
                            .unwrap()
                            .push((name, observed_shutdowns));
                        Ok(LoadedModelHandle {
                            runtime: ModelRuntime::Generation(Arc::new(DummyEngine)),
                            shutdown: Box::new(move || {
                                shutdowns.fetch_add(1, Ordering::SeqCst);
                            }),
                            context: 262_144,
                            max_concurrency: 2,
                            max_images: 1,
                            output_format: OutputFormat::Qwen4,
                            estimated_uma_bytes: uma_bytes,
                            agent_metadata: ModelAgentMetadata {
                                kind_verified: true,
                                ..Default::default()
                            },
                        })
                    }),
                })
            }

            fn prepare_with_progress_and_evictable_bytes(
                &self,
                served_model_name: &str,
                arguments: &[String],
                cancel: &AtomicBool,
                on_progress: Option<AttachProgressCallback>,
                evictable_uma_bytes: u64,
            ) -> Result<PreparedModel, String> {
                self.seen_prepare_evictable
                    .lock()
                    .unwrap()
                    .push((served_model_name.to_string(), evictable_uma_bytes));
                self.prepare_with_progress(served_model_name, arguments, cancel, on_progress)
            }
        }

        let seen_open_shutdowns = Arc::new(Mutex::new(Vec::new()));
        let seen_validate_evictable = Arc::new(Mutex::new(Vec::new()));
        let seen_prepare_evictable = Arc::new(Mutex::new(Vec::new()));
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let loader = Arc::new(RecordingLoader {
            seen_open_shutdowns: Arc::clone(&seen_open_shutdowns),
            seen_validate_evictable: Arc::clone(&seen_validate_evictable),
            seen_prepare_evictable: Arc::clone(&seen_prepare_evictable),
            shutdowns: Arc::clone(&shutdowns),
        });
        let reg_path = temp_registry_path("evictable-bytes-opener-order");
        let mgr = ModelManager::new(
            loader as Arc<dyn ModelLoader>,
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: Some(reg_path.clone()),
                default_idle_timeout: None,
                max_loaded_models: MaxLoadedModels::Auto,
                uma_total_bytes: Some(64 * GIB),
                uma_budget_bytes: Some(40 * GIB),
                idle_switch_grace: Duration::from_secs(0),
                max_epoch_duration: DEFAULT_MAX_EPOCH_WINDOW,
            },
        )
        .unwrap();

        // 1. Load large model `cyber` (30 GiB) first -> zero prior evictions or resident models.
        let r1 = mgr
            .attach_model(AttachRequest {
                served_model_name: "cyber".to_string(),
                arguments: vec!["--model".to_string(), "/tmp/cyber".to_string()],
                preload: true,
                replace: false,
            })
            .expect("preload cyber");
        assert_eq!(r1.model.context, Some(262_144));

        // 2. Wake large model `qwen4` (30 GiB): exceeds 40 GiB budget alongside `cyber`, so
        // `cyber` must be shut down before `qwen4`'s opener runs.
        let r2 = mgr
            .attach_model(AttachRequest {
                served_model_name: "qwen4".to_string(),
                arguments: vec!["--model".to_string(), "/tmp/qwen4".to_string()],
                preload: true,
                replace: false,
            })
            .expect("preload qwen4");
        assert_eq!(shutdowns.load(Ordering::SeqCst), 1, "cyber must be evicted");
        assert_eq!(r2.model.context, Some(262_144));

        // 3. Load small model `small` (2 GiB): fits alongside `qwen4` (30 + 2 <= 40 GiB),
        // so `qwen4` stays co-resident and no additional shutdown occurs.
        let r3 = mgr
            .attach_model(AttachRequest {
                served_model_name: "small".to_string(),
                arguments: vec!["--model".to_string(), "/tmp/small".to_string()],
                preload: true,
                replace: false,
            })
            .expect("preload small");
        assert_eq!(
            shutdowns.load(Ordering::SeqCst),
            1,
            "qwen4 must stay co-resident with small"
        );
        assert_eq!(r3.model.context, Some(262_144));

        // Opener runs strictly after victim shutdown completes on eviction and without
        // evicting co-resident models when both fit inside the UMA budget.
        assert_eq!(
            *seen_open_shutdowns.lock().unwrap(),
            vec![
                ("cyber".to_string(), 0),
                ("qwen4".to_string(), 1),
                ("small".to_string(), 1),
            ]
        );

        assert_eq!(
            *seen_validate_evictable.lock().unwrap(),
            vec![
                ("cyber".to_string(), 0),
                ("qwen4".to_string(), 30 * GIB),
                ("small".to_string(), 30 * GIB),
            ]
        );
        assert_eq!(
            *seen_prepare_evictable.lock().unwrap(),
            vec![
                ("cyber".to_string(), 0),
                ("qwen4".to_string(), 30 * GIB),
                ("small".to_string(), 30 * GIB),
            ]
        );

        mgr.shutdown_all();
        let _ = fs::remove_file(&reg_path);
    }

    #[test]
    fn agent_metadata_propagates_across_sleep_preload_and_replace() {
        struct MetadataLoader;

        impl ModelLoader for MetadataLoader {
            fn validate(
                &self,
                _served_model_name: &str,
                arguments: &[String],
            ) -> Result<ValidatedModelSpec, String> {
                let is_uncached = arguments.iter().any(|a| a == "org/uncached-muse");
                let is_clef = arguments.iter().any(|a| a == "/tmp/clef-2");
                if is_uncached {
                    Ok(ValidatedModelSpec {
                        source_label: "hf:org/uncached-muse".to_string(),
                        kind: None,
                        default_context: Some(262_144),
                        max_concurrency: 2,
                        max_images: 16,
                        output_format: OutputFormat::QwenXml,
                        idle_timeout_override: None,
                        agent_metadata: ModelAgentMetadata {
                            supports_vision: false,
                            supports_video: false,
                            kind_verified: false,
                            default_temperature: Some(serde_json::from_str("0.7").unwrap()),
                            default_top_p: None,
                        },
                    })
                } else if is_clef {
                    Ok(ValidatedModelSpec {
                        source_label: "/tmp/clef-2".to_string(),
                        kind: Some(ModelKind::Decision),
                        default_context: Some(65_536),
                        max_concurrency: 4,
                        max_images: 16,
                        output_format: OutputFormat::Qwen4,
                        idle_timeout_override: None,
                        agent_metadata: ModelAgentMetadata {
                            supports_vision: true,
                            supports_video: false,
                            kind_verified: true,
                            default_temperature: None,
                            default_top_p: None,
                        },
                    })
                } else {
                    Ok(ValidatedModelSpec {
                        source_label: "/tmp/qwen4".to_string(),
                        kind: Some(ModelKind::Generation),
                        default_context: Some(131_072),
                        max_concurrency: 2,
                        max_images: 16,
                        output_format: OutputFormat::Qwen4,
                        idle_timeout_override: None,
                        agent_metadata: ModelAgentMetadata {
                            supports_vision: true,
                            supports_video: false,
                            kind_verified: true,
                            default_temperature: Some(serde_json::from_str("0.6").unwrap()),
                            default_top_p: Some(serde_json::from_str("0.95").unwrap()),
                        },
                    })
                }
            }

            fn prepare(
                &self,
                _served_model_name: &str,
                arguments: &[String],
                _cancel: &AtomicBool,
            ) -> Result<PreparedModel, String> {
                let is_clef = arguments.iter().any(|a| a == "/tmp/clef-2");
                if is_clef {
                    let meta = ModelAgentMetadata {
                        supports_vision: true,
                        supports_video: false,
                        kind_verified: true,
                        default_temperature: None,
                        default_top_p: None,
                    };
                    Ok(PreparedModel {
                        kind: ModelKind::Decision,
                        estimated_uma_bytes: 8 * 1024 * 1024 * 1024,
                        context: 65_536,
                        max_concurrency: 4,
                        max_images: 16,
                        output_format: OutputFormat::Qwen4,
                        agent_metadata: meta.clone(),
                        opener: Box::new(move || {
                            Ok(LoadedModelHandle {
                                runtime: ModelRuntime::Decision(Arc::new(DummyDecisionEngine)),
                                shutdown: Box::new(|| {}),
                                context: 65_536,
                                max_concurrency: 4,
                                max_images: 16,
                                output_format: OutputFormat::Qwen4,
                                estimated_uma_bytes: 8 * 1024 * 1024 * 1024,
                                agent_metadata: meta,
                            })
                        }),
                    })
                } else {
                    let meta = ModelAgentMetadata {
                        supports_vision: true,
                        supports_video: true,
                        kind_verified: true,
                        default_temperature: Some(serde_json::from_str("0.6").unwrap()),
                        default_top_p: Some(serde_json::from_str("0.95").unwrap()),
                    };
                    Ok(PreparedModel {
                        kind: ModelKind::Generation,
                        estimated_uma_bytes: 12 * 1024 * 1024 * 1024,
                        context: 131_072,
                        max_concurrency: 2,
                        max_images: 16,
                        output_format: OutputFormat::Qwen4,
                        agent_metadata: meta.clone(),
                        opener: Box::new(move || {
                            Ok(LoadedModelHandle {
                                runtime: ModelRuntime::Generation(Arc::new(DummyEngine)),
                                shutdown: Box::new(|| {}),
                                context: 131_072,
                                max_concurrency: 2,
                                max_images: 16,
                                output_format: OutputFormat::Qwen4,
                                estimated_uma_bytes: 12 * 1024 * 1024 * 1024,
                                agent_metadata: meta,
                            })
                        }),
                    })
                }
            }
        }

        let reg_path = temp_registry_path("agent-metadata-prop");
        let _ = fs::remove_file(&reg_path);
        let mgr = ModelManager::new(
            Arc::new(MetadataLoader),
            ModelManagerConfig {
                endpoint: "http://127.0.0.1:8000".to_string(),
                registry_path: Some(reg_path.clone()),
                uma_total_bytes: Some(64 * 1024 * 1024 * 1024),
                uma_budget_bytes: Some(48 * 1024 * 1024 * 1024),
                max_loaded_models: MaxLoadedModels::Fixed(1),
                default_idle_timeout: None,
                max_epoch_duration: DEFAULT_MAX_EPOCH_WINDOW,
                idle_switch_grace: Duration::from_secs(0),
            },
        )
        .unwrap();

        // 1. Sleeping attach of uncached remote repo preserves unverified metadata.
        let sleeping = mgr
            .attach_model(AttachRequest {
                served_model_name: "muse".to_string(),
                arguments: vec!["--model-hf".to_string(), "org/uncached-muse".to_string()],
                preload: false,
                replace: false,
            })
            .expect("sleeping attach");
        assert_eq!(sleeping.model.state, "sleeping");
        assert!(!sleeping.model.agent_metadata.kind_verified);
        assert!(!sleeping.model.agent_metadata.supports_vision);
        assert!(!sleeping.model.agent_metadata.supports_video);
        assert_eq!(
            sleeping
                .model
                .agent_metadata
                .default_temperature
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("0.7")
        );
        assert_eq!(sleeping.model.agent_metadata.default_top_p, None);

        // 2. `--replace --preload` wakes and refreshes metadata from LoadedModelHandle.
        let preloaded = mgr
            .attach_model(AttachRequest {
                served_model_name: "muse".to_string(),
                arguments: vec!["--model-hf".to_string(), "org/uncached-muse".to_string()],
                preload: true,
                replace: true,
            })
            .expect("preload replace");
        assert!(preloaded.replaced);
        assert_eq!(preloaded.model.state, "loaded");
        assert!(preloaded.model.agent_metadata.kind_verified);
        assert!(preloaded.model.agent_metadata.supports_vision);
        assert!(preloaded.model.agent_metadata.supports_video);
        assert_eq!(
            preloaded
                .model
                .agent_metadata
                .default_temperature
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("0.6")
        );
        assert_eq!(
            preloaded
                .model
                .agent_metadata
                .default_top_p
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("0.95")
        );

        let shared = SharedModelManager(Arc::clone(&mgr));
        let status = shared.status();
        assert_eq!(status.models.len(), 1);
        assert_eq!(
            status.models[0].agent_metadata,
            preloaded.model.agent_metadata
        );

        // 3. `--replace` onto a Decision VLM replaces metadata cleanly (no stale video/sampling).
        let replaced_clef = mgr
            .attach_model(AttachRequest {
                served_model_name: "muse".to_string(),
                arguments: vec!["--model".to_string(), "/tmp/clef-2".to_string()],
                preload: false,
                replace: true,
            })
            .expect("replace with decision vlm");
        assert!(replaced_clef.replaced);
        assert_eq!(replaced_clef.model.kind, ModelKind::Decision);
        assert!(replaced_clef.model.agent_metadata.kind_verified);
        assert!(replaced_clef.model.agent_metadata.supports_vision);
        assert!(!replaced_clef.model.agent_metadata.supports_video);
        assert_eq!(replaced_clef.model.agent_metadata.default_temperature, None);
        assert_eq!(replaced_clef.model.agent_metadata.default_top_p, None);

        mgr.shutdown_all();
        let _ = fs::remove_file(&reg_path);
    }
}
