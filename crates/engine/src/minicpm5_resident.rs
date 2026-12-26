//! Resident execution thread implementation for `minicpm5_moe`
//! (`MiniCPM5MoEForCausalLM`).
//!
//! Owns the uploaded [`MiniCpm5Model`], multi-lane continuous batching
//! scheduler (`c = 2..=max_concurrency`, short-prompt batched prefill,
//! bounded-overtake SRPT + time-debt prefill/decode interleaving, and batched
//! decode), shared [`cache::PrefixCache`] + SSD [`cache::cold::ColdTier`]
//! paged KV cache with zero-copy `Arc<PhysicalPage>` sharing, tokenizer,
//! Jinja chat template, thinking boundary, and macOS VM memory-pressure guard.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cache::cold::{
    ColdConfig, ColdEvent, ColdRestore, ColdTier, NamespaceDigest, RestorePoint,
    DEFAULT_QUEUE_BYTES,
};
use cache::page::{Page, PageBacking, PageRef};
use cache::{CacheConfig, Namespace, PrefixCache as RadixPrefixCache};
use inkling2::ExpertResidencyMode;
use metal::kv_pool::{KvFormat, KvPagePool, PhysicalPage, DEFAULT_KV_PAGE_SIZE};
use metal::nn::GpuError;
use minicpm5::{
    MiniCpm5ChatMessage, MiniCpm5ChatRenderOptions, MiniCpm5ChatTemplate, MiniCpm5Checkpoint,
    MiniCpm5Config, MiniCpm5GenerationConfig, MiniCpm5KvConfig, MiniCpm5LogitMode, MiniCpm5Model,
    MiniCpm5OpenOptions, MiniCpm5ResidencyOptions, MiniCpm5Session, MiniCpm5Tokenizer,
    MiniCpm5Weights, TOK_THINK_END, TOK_THINK_START,
};
use sampling::{Sampler, SpecDraftStep, SpecRowOutcome};
use serde_json::{json, Value as JsonValue};
use spec::LookupIndex;

use crate::config::{EngineConfig, EngineOpenOptions, ExpertResidencyPolicy};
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
use crate::qwen3_5_resident::AsyncDecodeMode;
use crate::request::{ContentPart, GenerationRequest, Message, Role, ToolChoice};
use crate::sampling::{
    resolve_sampling_seed, SamplingOverrides, SamplingParams, SamplingResolution,
    SUFFIX_REPETITION_ALL,
};
use crate::scheduler_policy::{
    plan_contended_prefill_chunk_rows, AsyncLookupIndex, PrefillLatencyTracker, TimeDebtController,
};
use crate::startup_log::{
    DeviceSummary, ExpertResidencySummary, ModelSummary, ModelTopology, PrecisionSummary,
    PrefillAccelerationSummary, PrefixCacheSummary, SpeculativeSummary, StartupEntryLog,
};
use crate::stream::{FinishReason, Outcome};
use crate::thinking::{ThinkingBoundary, ThinkingBudgetState, ThinkingStepOutcome};

const CONFIG_FILE: &str = "config.json";

/// Maximum per-request remaining rows eligible for multi-lane short batched
/// prefill (`forward_prefill_batch`), matching `resident.rs`.
const SHORT_BATCH_PREFILL_MAX_ROWS: usize = 128;

/// Generated token window protecting a newly-TTFT'd streaming lane from
/// mid-stream contended prefill preemption so short responses finish cleanly.
const SHORT_TAIL_DECODE_PROTECT_TOKENS: usize = 32;

/// Maximum consecutive decode rounds a newly-TTFT'd single active lane may
/// hold a single contending prefill, matching `resident.rs`.
const SHORT_TAIL_DECODE_MAX_ROUNDS: usize = 10;

/// Maximum number of times a shorter prefill may overtake an older waiting
/// prefill before anti-starvation forces FIFO service.
const MAX_PREFILL_OVERTAKES: u32 = 4;

/// Stride (in tokens) between periodic intermediate checkpoints on long prefills
/// and coalesced hot-resident `ColdTier` refreshes.
const COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS: usize = 4_096;

/// Maximum divergent tail length (in tokens) for two prefixes sharing `>= 75%`
/// of the shorter prefix to be treated as the same conversation lineage.
/// Distinct concurrent sessions branching from a large shared repository trunk
/// beyond this cap keep independent hot resume-point protection.
const MAX_SIBLING_TAIL_DIVERGENCE_TOKENS: usize = 2_048;

/// Bounded wait when flushing pending `ColdTier` writes during clean shutdown.
const COLD_SHUTDOWN_FLUSH_TIMEOUT: Duration = Duration::from_secs(5);

/// Minimum contended prefill chunk rows for MiniCPM5 sparse MoE (`160` experts,
/// `top_k = 16`) so fixed expert-loading overhead stays well-amortized.
const MINICPM5_MIN_CONTENDED_CHUNK_ROWS: usize = 128;

/// Minimum suffix match length (in tokens) required before standalone suffix-lookup
/// speculation proposes continuation tokens.
const LOOKUP_MIN_MATCH_TOKENS: usize = 4;

/// Maximum continuation tokens proposed per lookup hit (`1..=3` proposals ->
/// `W = 2..=4` total verify rows including the anchor token; at 16:1 GQA,
/// `W = 4` fills one exact `BQ = 64` tile with 0% extra KV bandwidth).
const LOOKUP_MAX_PROPOSALS: usize = 3;

/// Detect whether `directory/config.json` declares a `minicpm5_moe` checkpoint.
pub fn is_minicpm5_directory(directory: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(directory.join(CONFIG_FILE)) else {
        return false;
    };
    let Ok(doc) = serde_json::from_str::<JsonValue>(&raw) else {
        return false;
    };
    MiniCpm5Config::is_minicpm5_json(&doc)
}

// ---------------------------------------------------------------------------
// Zero-copy Radix PrefixCache + SSD ColdTier for MiniCPM5 paged KV
// ---------------------------------------------------------------------------

/// Zero-copy [`PageBacking`] storing a Metal [`PhysicalPage`] inside the shared
/// [`cache::PrefixCache`] radix tree (and a synthetic byte buffer in unit tests).
#[derive(Debug)]
enum MiniCpm5PageBacking {
    Physical(Arc<PhysicalPage>),
    #[cfg(test)]
    Synthetic(Arc<Vec<u8>>),
}

impl MiniCpm5PageBacking {
    fn physical(&self) -> Option<Arc<PhysicalPage>> {
        match self {
            Self::Physical(page) => Some(Arc::clone(page)),
            #[cfg(test)]
            Self::Synthetic(_) => None,
        }
    }
}

impl PageBacking for MiniCpm5PageBacking {
    fn len(&self) -> usize {
        match self {
            Self::Physical(page) => page.len(),
            #[cfg(test)]
            Self::Synthetic(bytes) => bytes.len(),
        }
    }

    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Physical(page) => page.as_bytes(),
            #[cfg(test)]
            Self::Synthetic(bytes) => bytes.as_slice(),
        }
    }

    fn slot_id(&self) -> Option<u32> {
        match self {
            Self::Physical(page) => Some(page.slot_id()),
            #[cfg(test)]
            Self::Synthetic(_) => None,
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MiniCpm5PrefixEntryKind {
    Ordinary,
    Checkpoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColdPersistMode {
    Skip,
    Immediate,
    Defer,
}

#[derive(Clone, Debug)]
struct TrackedMiniCpm5Prefix {
    key_tokens: Vec<u32>,
    kind: MiniCpm5PrefixEntryKind,
    last_access_ms: u64,
    recency_seq: u64,
}

struct MiniCpm5ColdState {
    tier: ColdTier,
    outstanding: Option<u64>,
    ready: Option<ColdRestore>,
    in_flight_writes: HashMap<u64, ColdCheckpointFingerprint>,
    persisted: HashSet<ColdCheckpointFingerprint>,
    deferred_persists: VecDeque<Vec<u32>>,
    /// Whether the scoped cold directory already held persisted records when
    /// opened (so restart recovery still probes `ColdTier` before this process
    /// populates `persisted`).
    had_preexisting_records: bool,
}

/// Result of a non-blocking `ColdTier` adoption poll.
enum AsyncColdAdoptPoll {
    /// Still waiting on in-flight write or async SSD restore.
    Pending,
    /// Restored a deeper checkpoint from SSD (already promoted into hot cache).
    Restored(MiniCpm5Checkpoint),
    /// Timed out, missed, or failed validation — proceed with RAM hit (if any).
    Fallback,
}

/// Zero-copy Radix prefix cache backed by [`cache::PrefixCache`] + GPU
/// [`KvPagePool`] physical pages and optional SSD [`ColdTier`] spillover and
/// restart recovery.
struct MiniCpm5PrefixCache {
    enabled: bool,
    page_size: usize,
    hot_bytes: u64,
    kv_format: KvFormat,
    salt: String,
    model_key: String,
    weights_key: String,
    epoch: Instant,
    next_page_id: u64,
    inner: RadixPrefixCache,
    cold: Option<MiniCpm5ColdState>,
    tracked_entries: Vec<TrackedMiniCpm5Prefix>,
    next_recency_seq: u64,
    max_protected_branches: usize,
}

impl MiniCpm5PrefixCache {
    fn disabled(page_size: usize) -> Self {
        let page_size = page_size.max(1);
        let cache_cfg = CacheConfig::new(page_size, page_size, 1, 1)
            .expect("page_size >= 1 produces valid CacheConfig");
        Self {
            enabled: false,
            page_size,
            hot_bytes: 0,
            kv_format: KvFormat::Bf16,
            salt: String::new(),
            model_key: "minicpm5_moe".to_string(),
            weights_key: "disabled".to_string(),
            epoch: Instant::now(),
            next_page_id: 1,
            inner: RadixPrefixCache::new(cache_cfg).expect("valid CacheConfig"),
            cold: None,
            tracked_entries: Vec::new(),
            next_recency_seq: 0,
            max_protected_branches: 1,
        }
    }

    fn new(
        cfg: &PrefixCacheConfig,
        kv_format: KvFormat,
        model_key: String,
        weights_key: String,
        max_protected_branches: usize,
    ) -> Result<Self, EngineError> {
        let page_size = cfg.page_size.max(1);
        let hot_bytes = cfg.hot_bytes.max(1);
        let cache_cfg = CacheConfig::new(page_size, page_size, hot_bytes, cfg.ttl_ms.max(1))
            .map_err(|err| EngineError::Model(format!("invalid prefix cache config: {err}")))?;
        let inner = RadixPrefixCache::new(cache_cfg)
            .map_err(|err| EngineError::Model(format!("cannot create radix cache: {err}")))?;
        Ok(Self {
            enabled: true,
            page_size,
            hot_bytes,
            kv_format,
            salt: cfg.salt.clone(),
            model_key,
            weights_key,
            epoch: Instant::now(),
            next_page_id: 1,
            inner,
            cold: None,
            tracked_entries: Vec::new(),
            next_recency_seq: 0,
            max_protected_branches: max_protected_branches.max(1),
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

        let instance_ns = self.namespace();
        let scoped_root = base_root.join(NamespaceDigest::of(&instance_ns).as_hex());
        let queue_bytes = disk_quota.max(DEFAULT_QUEUE_BYTES);
        let had_preexisting_records = std::fs::read_dir(&scoped_root)
            .ok()
            .is_some_and(|mut it| it.next().is_some());
        let cold_cfg = ColdConfig::builder()
            .persistent_restore()
            .root(scoped_root)
            .disk_quota(disk_quota)
            .queue_bytes(queue_bytes)
            .write_delay_ms(0)
            .page_size(self.page_size)
            .grid(self.page_size)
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
                self.cold = Some(MiniCpm5ColdState {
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

    fn cold_root(&self) -> Option<&Path> {
        self.cold.as_ref().and_then(|s| s.tier.root())
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn layout_tag(&self) -> String {
        format!("paged-{}-p{}", self.kv_format.as_str(), self.page_size)
    }

    fn namespace(&self) -> Namespace {
        let layout_tag = self.layout_tag();
        Namespace::new(&self.model_key, &self.weights_key, &layout_tag).with_salt(&self.salt)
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
        kind: MiniCpm5PrefixEntryKind,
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
            if kind == MiniCpm5PrefixEntryKind::Ordinary {
                existing.kind = MiniCpm5PrefixEntryKind::Ordinary;
            }
            return;
        }
        self.tracked_entries.push(TrackedMiniCpm5Prefix {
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

    /// Whether two tracked entries belong to the same conversation lineage:
    /// sharing `>= 75%` of the shorter prefix AND diverging by at most
    /// [`MAX_SIBLING_TAIL_DIVERGENCE_TOKENS`] (`2,048`) tokens so concurrent
    /// sessions branching from a large shared repository trunk keep independent
    /// hot resume-point protection and cold spillover.
    fn same_conversation_branch(&self, a: usize, b: usize) -> bool {
        let ea = &self.tracked_entries[a];
        let eb = &self.tracked_entries[b];
        let min_len = ea.key_tokens.len().min(eb.key_tokens.len());
        if min_len < self.page_size {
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
                && other.kind == MiniCpm5PrefixEntryKind::Ordinary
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
            .filter(|&i| self.tracked_entries[i].kind == MiniCpm5PrefixEntryKind::Ordinary)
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
            .filter(|&i| self.tracked_entries[i].kind != MiniCpm5PrefixEntryKind::Ordinary)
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
        let page_size = self.page_size.max(1);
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
        matched
            .pages()
            .iter()
            .skip(shared_pages)
            .map(|p| p.bytes() as u64)
            .sum()
    }

    fn is_preserved_for_tokens(entry: &TrackedMiniCpm5Prefix, preserve_tokens: &[u32]) -> bool {
        if preserve_tokens.is_empty() {
            return false;
        }
        // Protect BOTH ancestors of `preserve_tokens` AND deeper leaves
        // extending `preserve_tokens` so reverse-order intermediate checkpoint
        // attachments never evict the deeper active leaf.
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
        let pages: Vec<PageRef> = matched.pages().to_vec();
        drop(matched);
        let cold_ns = self.cold_namespace(&entry.key_tokens);
        self.persist_pages_to_cold(
            &cold_ns,
            &entry.key_tokens,
            &pages,
            hot_resident,
            cold_unix_ms(),
        );
    }

    fn evict_one_tracked_leaf(
        &mut self,
        victim: usize,
        persist_cold: bool,
        preserve_tokens: &[u32],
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
        if !preserve_tokens.is_empty() {
            let ns = self.namespace();
            let now_ms = self.now_ms();
            let preserve_match = self.inner.match_prefix(&ns, preserve_tokens, now_ms);
            if preserve_match.matched_tokens() > 0 {
                leases.push(self.inner.lock(&preserve_match));
            }
        }
        let rep = self.inner.evict_fraction(1.0).unwrap_or_default();
        self.release_temporary_leases(leases);
        if rep.evicted > 0 {
            self.tracked_entries.remove(victim);
        }
        rep
    }

    /// Staged hot-budget reclamation safe under reverse-order checkpoint
    /// attachments:
    /// 1. Evict unprotected disposable `Checkpoint` leaves (excluding preserved
    ///    ancestors and leaves extending `preserve_tokens`).
    /// 2. Evict unprotected `Ordinary` leaves oldest-first, spilling unbacked
    ///    distinct conversations to `ColdTier` (`hot_resident = false`) first.
    /// 3. Last resort: spill and evict oldest protected non-preserved leaf.
    /// 4. Fallback `gc_with_headroom_preserving` for any untracked nodes.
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

        // Stage 1: Unprotected standalone `Checkpoint` leaves.
        // Stage 2: Unprotected `Ordinary` leaves (spilled to ColdTier first).
        for checkpoint_only in [true, false] {
            loop {
                if has_headroom(&self.inner) {
                    return;
                }
                self.prune_dead_tracked_entries();
                let leaves = self.live_leaf_indices();
                let protected = self.select_resume_point_indices(&leaves);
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
                                    == MiniCpm5PrefixEntryKind::Checkpoint)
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
                let rep = self.evict_one_tracked_leaf(victim, persist_cold, preserve_tokens);
                if rep.evicted == 0 {
                    break;
                }
            }
        }

        // Stage 3: Last resort — spill and evict oldest protected non-preserved leaf.
        loop {
            if has_headroom(&self.inner) {
                return;
            }
            self.prune_dead_tracked_entries();
            let mut leaves: Vec<usize> = self
                .live_leaf_indices()
                .into_iter()
                .filter(|&i| {
                    !Self::is_preserved_for_tokens(&self.tracked_entries[i], preserve_tokens)
                })
                .collect();
            leaves.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let Some(victim) = leaves
                .into_iter()
                .find(|&cand| self.entry_has_freeable_payload(cand))
            else {
                break;
            };
            let persist_cold = !self.is_superseded_sibling_leaf(victim);
            let rep = self.evict_one_tracked_leaf(victim, persist_cold, preserve_tokens);
            if rep.evicted == 0 {
                break;
            }
        }

        // Stage 4: Fallback for any untracked nodes.
        if !has_headroom(&self.inner) {
            let ns = self.namespace();
            let _ = self
                .inner
                .gc_with_headroom_preserving(now_ms, incoming, &ns, preserve_tokens);
            self.prune_dead_tracked_entries();
        }
    }

    /// Reclaim GPU KV pool pages in staged order so active decode/prefill lanes
    /// never OOM on 131K multi-turn workloads while preserving hot conversation
    /// branches and spilling evicted branches to `ColdTier`.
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

        for checkpoint_only in [true, false] {
            loop {
                if pool.free_pages() >= needed_pages {
                    return;
                }
                self.prune_dead_tracked_entries();
                let leaves = self.live_leaf_indices();
                let protected = self.select_resume_point_indices(&leaves);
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
                                    == MiniCpm5PrefixEntryKind::Checkpoint)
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
                let rep = self.evict_one_tracked_leaf(victim, persist_cold, preserve_tokens);
                if rep.evicted == 0 {
                    break;
                }
            }
        }

        // Last resort: spill and evict oldest protected non-preserved leaf.
        loop {
            if pool.free_pages() >= needed_pages {
                return;
            }
            self.prune_dead_tracked_entries();
            let mut leaves: Vec<usize> = self
                .live_leaf_indices()
                .into_iter()
                .filter(|&i| {
                    !Self::is_preserved_for_tokens(&self.tracked_entries[i], preserve_tokens)
                })
                .collect();
            leaves.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let Some(victim) = leaves
                .into_iter()
                .find(|&cand| self.entry_has_freeable_payload(cand))
            else {
                break;
            };
            let persist_cold = !self.is_superseded_sibling_leaf(victim);
            let rep = self.evict_one_tracked_leaf(victim, persist_cold, preserve_tokens);
            if rep.evicted == 0 {
                break;
            }
        }
        // If in-flight zero-copy ColdTier writes are holding recently evicted
        // physical slots, wait boundedly for the SSD writer to drop them.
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

    fn evict_warn_bytes(&mut self, max_shed_bytes: u64) -> cache::evict::GcReport {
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

        for checkpoint_only in [true, false] {
            loop {
                if shed_bytes >= cap_bytes {
                    break;
                }
                self.prune_dead_tracked_entries();
                let leaves = self.live_leaf_indices();
                let protected = self.select_resume_point_indices(&leaves);
                let mut candidates: Vec<usize> = leaves
                    .iter()
                    .copied()
                    .filter(|&i| {
                        !protected.contains(&i)
                            && (!checkpoint_only
                                || self.tracked_entries[i].kind
                                    == MiniCpm5PrefixEntryKind::Checkpoint)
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
                let rep = self.evict_one_tracked_leaf(victim, persist_cold, &[]);
                if rep.evicted == 0 {
                    break;
                }
                shed_bytes = shed_bytes.saturating_add(rep.evicted_bytes);
                total_evicted += rep.evicted;
                total_evicted_bytes = total_evicted_bytes.saturating_add(rep.evicted_bytes);
                total_freed_bytes = total_freed_bytes.saturating_add(rep.freed_bytes);
            }
        }

        self.prune_dead_tracked_entries();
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
        // Spill distinct unbacked ordinary leaves to ColdTier before clearing hot RAM.
        let leaves = self.live_leaf_indices();
        for leaf_idx in leaves {
            if self.tracked_entries[leaf_idx].kind == MiniCpm5PrefixEntryKind::Ordinary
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
            let pages: Vec<PageRef> = matched.pages().to_vec();
            drop(matched);
            let cold_ns = self.cold_namespace(&key_tokens);
            self.persist_pages_to_cold(&cold_ns, &key_tokens, &pages, true, cold_now_ms);
        }
    }

    fn persist_pages_to_cold(
        &mut self,
        cold_ns: &Namespace,
        tokens: &[u32],
        pages: &[PageRef],
        hot_resident: bool,
        now_ms: u64,
    ) {
        self.poll_cold(now_ms);
        let Some(state) = self.cold.as_mut() else {
            return;
        };
        let depth = tokens.len();
        if depth < state.tier.config().min_tokens() || !depth.is_multiple_of(self.page_size) {
            return;
        }
        let num_pages = depth / self.page_size;
        if pages.len() < num_pages {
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

        // Wrap pages in detached `Page` handles so `ColdTier`'s async writer
        // never pins `RadixPrefixCache`'s weak page registry (allowing hot
        // eviction to release `live_bytes` immediately). Physical GPU pages
        // stay zero-copy by cloning the underlying `Arc<PhysicalPage>`.
        let cold_pages: Vec<PageRef> = pages[..num_pages]
            .iter()
            .enumerate()
            .map(|(p_idx, page_ref)| {
                if let Some(phys) = page_ref
                    .backing()
                    .and_then(|b| b.as_any().downcast_ref::<MiniCpm5PageBacking>())
                    .and_then(MiniCpm5PageBacking::physical)
                {
                    Page::from_backing(p_idx as u64, Arc::new(MiniCpm5PageBacking::Physical(phys)))
                } else {
                    Page::new(p_idx as u64, page_ref.as_bytes().to_vec())
                }
            })
            .collect();
        let demand = RestorePoint::disk_demand_of(cold_ns, depth, &cold_pages, None);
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
            None,
            self.page_size,
            self.page_size,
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
            if self.tracked_entries[idx].kind == MiniCpm5PrefixEntryKind::Ordinary
                && !self.is_superseded_sibling_leaf(idx)
            {
                self.persist_tracked_entry_to_cold(idx, false);
            }
        }
    }

    fn shutdown_cold(&mut self) {
        if self.cold.is_some() {
            // RAM hot cache is about to be destroyed (e.g. model unload/swap);
            // spill distinct live leaves with `hot_resident = false` so turns
            // within the incremental refresh stride are preserved on SSD.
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

    /// Read-only longest match length for LPM queue ordering.
    fn probe_match_len(&self, prompt: &[u32]) -> usize {
        if !self.enabled || prompt.len() <= 1 {
            return 0;
        }
        let reusable = prompt.len() - 1;
        let query_len = (reusable / self.page_size) * self.page_size;
        if query_len == 0 {
            return 0;
        }
        let ns = self.namespace();
        self.inner.match_depth_hint(&ns, &prompt[..query_len])
    }

    fn extract_hot_checkpoint(&self, matched: &cache::Restore) -> Option<MiniCpm5Checkpoint> {
        let depth = (matched.matched_tokens() / self.page_size) * self.page_size;
        if depth == 0 {
            return None;
        }
        let num_pages = depth / self.page_size;
        if matched.pages().len() < num_pages {
            return None;
        }
        let mut pages = Vec::with_capacity(num_pages);
        for page_ref in &matched.pages()[..num_pages] {
            let backing = page_ref
                .backing()?
                .as_any()
                .downcast_ref::<MiniCpm5PageBacking>()?;
            pages.push(backing.physical()?);
        }
        Some(MiniCpm5Checkpoint {
            pages,
            token_count: depth,
        })
    }

    fn materialize_and_promote_cold(
        &mut self,
        query_tokens: &[u32],
        restore: &ColdRestore,
        pool: &Arc<KvPagePool>,
        now_ms: u64,
    ) -> Option<MiniCpm5Checkpoint> {
        let depth = restore.depth();
        if depth == 0
            || depth > query_tokens.len()
            || !depth.is_multiple_of(self.page_size)
            || !query_tokens.starts_with(restore.tokens())
        {
            return None;
        }
        let num_pages = depth / self.page_size;
        if restore.pages().len() < num_pages {
            return None;
        }
        let slot_bytes = pool.layout().slot_bytes();
        // Validate every page byte length before evicting hot entries or allocating GPU slots.
        for page_ref in &restore.pages()[..num_pages] {
            if page_ref.as_bytes().len() != slot_bytes {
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
                        .and_then(|b| b.as_any().downcast_ref::<MiniCpm5PageBacking>())
                        .and_then(MiniCpm5PageBacking::physical)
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
                .downcast_ref::<MiniCpm5PageBacking>()?
                .physical()?;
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
                Arc::new(MiniCpm5PageBacking::Physical(Arc::clone(&phys))),
            ));
            phys_pages.push(phys);
        }

        let incoming_bytes: u64 = tree_pages
            .iter()
            .skip(reuse_count)
            .map(|p| p.bytes() as u64)
            .sum();
        let stats = self.inner.stats();
        if stats.live_bytes.saturating_add(incoming_bytes) > self.hot_bytes
            && stats.retained_bytes.saturating_add(incoming_bytes) <= self.hot_bytes
        {
            self.reclaim_hot_headroom(now_ms, incoming_bytes, &query_tokens[..depth]);
        }
        if self.inner.stats().live_bytes.saturating_add(incoming_bytes) <= self.hot_bytes
            && self
                .inner
                .insert(&hot_ns, &query_tokens[..depth], &tree_pages, None)
                .is_ok()
        {
            drop(
                self.inner
                    .match_prefix(&hot_ns, &query_tokens[..depth], now_ms),
            );
            self.record_tracked_entry(
                &query_tokens[..depth],
                now_ms,
                MiniCpm5PrefixEntryKind::Ordinary,
            );
        }

        Some(MiniCpm5Checkpoint {
            pages: phys_pages,
            token_count: depth,
        })
    }

    /// Match the longest reusable prefix in hot RAM (strictly shorter than
    /// `prompt.len()`).
    fn match_hot(&mut self, prompt: &[u32]) -> Option<MiniCpm5Checkpoint> {
        if !self.enabled || prompt.len() < 2 {
            return None;
        }
        let reusable = prompt.len() - 1;
        let query_len = (reusable / self.page_size) * self.page_size;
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
        }
        hit
    }

    /// Check whether `ColdTier` has an in-flight write or persisted record
    /// strictly deeper than `ram_depth`, returning an adoption timeout if so.
    fn cold_deeper_timeout(&mut self, prompt: &[u32], ram_depth: usize) -> Option<Duration> {
        if !self.enabled || prompt.len() < 2 {
            return None;
        }
        let reusable = prompt.len() - 1;
        let query_len = (reusable / self.page_size) * self.page_size;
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

        // Verify actual token-prefix agreement against tracked in-flight and
        // persisted writes for this cold bucket so a diverging turn that
        // already hit hot RAM at `ram_depth` never stalls waiting on a sibling
        // turn's 2.5+ GB SSD write only to discard it on prefix mismatch.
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

        // Skip blocking cold wait when the only deeper bucket entries we know
        // about diverge from `query_tokens` (either hot RAM already matched
        // this conversation up to `ram_depth`, or no pre-existing restart
        // records existed on disk when this cache opened).
        if (has_diverging_in_flight || has_diverging_persisted)
            && (ram_depth > 0 || !state.had_preexisting_records)
        {
            return None;
        }

        state
            .tier
            .suggested_adopt_timeout_deeper(&cold_ns, ram_depth, query_len)
    }

    /// Poll or advance a non-blocking `ColdTier` adoption for `query_tokens`.
    fn poll_async_cold_adopt(
        &mut self,
        prompt: &[u32],
        ram_depth: usize,
        deadline: Instant,
        issued: &mut bool,
        pool: &Arc<KvPagePool>,
    ) -> AsyncColdAdoptPoll {
        let reusable = prompt.len().saturating_sub(1);
        let query_len = (reusable / self.page_size) * self.page_size;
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

        // Wait only for an in-flight write whose actual prefix matches
        // `query_tokens[..fp.depth]`; never stall on a diverging sibling turn.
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

        // Adoption already issued and cleared without producing a matching restore.
        AsyncColdAdoptPoll::Fallback
    }

    /// Store a full-page KV checkpoint into the radix tree (and optionally
    /// offer it to `ColdTier`).
    fn store_checkpoint(
        &mut self,
        tokens: &[u32],
        checkpoint: &MiniCpm5Checkpoint,
        kind: MiniCpm5PrefixEntryKind,
        cold_mode: ColdPersistMode,
    ) {
        if !self.enabled || checkpoint.token_count == 0 {
            return;
        }
        let depth = (checkpoint.token_count / self.page_size) * self.page_size;
        if depth == 0 || tokens.len() < depth {
            return;
        }
        let num_pages = depth / self.page_size;
        if checkpoint.pages.len() < num_pages {
            return;
        }
        let key_tokens = &tokens[..depth];
        let now_ms = self.now_ms();
        let hot_ns = self.namespace();

        // Reuse existing radix pages for the already-stored prefix so shared pages
        // keep their stable Page IDs and incur zero duplicate accounting.
        let existing_pages: Vec<PageRef> = {
            let existing = self.inner.match_prefix(&hot_ns, key_tokens, now_ms);
            let existing_depth = (existing.matched_tokens() / self.page_size) * self.page_size;
            existing.pages()[..(existing_depth / self.page_size).min(num_pages)].to_vec()
        };
        let reuse_count = existing_pages.len();
        let mut tree_pages = Vec::with_capacity(num_pages);
        tree_pages.extend(existing_pages);
        for phys in &checkpoint.pages[reuse_count..num_pages] {
            let pid = self.next_page_id;
            self.next_page_id += 1;
            tree_pages.push(Page::from_backing(
                pid,
                Arc::new(MiniCpm5PageBacking::Physical(Arc::clone(phys))),
            ));
        }

        let incoming_bytes: u64 = tree_pages
            .iter()
            .skip(reuse_count)
            .map(|p| p.bytes() as u64)
            .sum();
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
                .insert(&hot_ns, key_tokens, &tree_pages, None)
                .is_ok();
        if inserted_hot {
            drop(self.inner.match_prefix(&hot_ns, key_tokens, now_ms));
            self.record_tracked_entry(key_tokens, now_ms, kind);
        }

        match cold_mode {
            ColdPersistMode::Skip => {}
            ColdPersistMode::Immediate => {
                let cold_ns = self.cold_namespace(key_tokens);
                self.persist_pages_to_cold(
                    &cold_ns,
                    key_tokens,
                    &tree_pages,
                    inserted_hot,
                    cold_unix_ms(),
                );
            }
            ColdPersistMode::Defer => {
                if inserted_hot {
                    if let Some(state) = self.cold.as_mut() {
                        if !state
                            .deferred_persists
                            .iter()
                            .any(|t| t.as_slice() == key_tokens)
                        {
                            state.deferred_persists.push_back(key_tokens.to_vec());
                        }
                    }
                } else {
                    let cold_ns = self.cold_namespace(key_tokens);
                    self.persist_pages_to_cold(
                        &cold_ns,
                        key_tokens,
                        &tree_pages,
                        false,
                        cold_unix_ms(),
                    );
                }
            }
        }
    }

    /// Test-only synthetic byte-page store exercising the exact same radix tree,
    /// `reclaim_hot_headroom`, reverse-attached checkpoint protection, sibling
    /// branch protection, and `ColdTier` spill/reload paths without requiring GPU.
    #[cfg(test)]
    fn store_synthetic_pages(
        &mut self,
        tokens: &[u32],
        page_bytes: &[Vec<u8>],
        kind: MiniCpm5PrefixEntryKind,
        cold_mode: ColdPersistMode,
    ) {
        let depth = page_bytes.len() * self.page_size;
        assert_eq!(tokens.len(), depth);
        let now_ms = self.now_ms();
        let hot_ns = self.namespace();
        let existing_pages: Vec<PageRef> = {
            let existing = self.inner.match_prefix(&hot_ns, tokens, now_ms);
            let existing_depth = (existing.matched_tokens() / self.page_size) * self.page_size;
            existing.pages()[..(existing_depth / self.page_size).min(page_bytes.len())].to_vec()
        };
        let reuse_count = existing_pages.len();
        let mut tree_pages = Vec::with_capacity(page_bytes.len());
        tree_pages.extend(existing_pages);
        for raw in &page_bytes[reuse_count..] {
            let pid = self.next_page_id;
            self.next_page_id += 1;
            tree_pages.push(Page::from_backing(
                pid,
                Arc::new(MiniCpm5PageBacking::Synthetic(Arc::new(raw.clone()))),
            ));
        }
        let incoming_bytes: u64 = tree_pages
            .iter()
            .skip(reuse_count)
            .map(|p| p.bytes() as u64)
            .sum();
        let stats = self.inner.stats();
        if incoming_bytes > 0
            && stats.live_bytes.saturating_add(incoming_bytes) > self.hot_bytes
            && stats.retained_bytes.saturating_add(incoming_bytes) <= self.hot_bytes
        {
            self.reclaim_hot_headroom(now_ms, incoming_bytes, tokens);
        }
        let inserted_hot = self.inner.stats().live_bytes.saturating_add(incoming_bytes)
            <= self.hot_bytes
            && self
                .inner
                .insert(&hot_ns, tokens, &tree_pages, None)
                .is_ok();
        if inserted_hot {
            drop(self.inner.match_prefix(&hot_ns, tokens, now_ms));
            self.record_tracked_entry(tokens, now_ms, kind);
        }
        if cold_mode == ColdPersistMode::Immediate {
            let cold_ns = self.cold_namespace(tokens);
            self.persist_pages_to_cold(&cold_ns, tokens, &tree_pages, inserted_hot, cold_unix_ms());
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming UTF-8 + Stop-String Buffer
// ---------------------------------------------------------------------------

enum StreamPushResult {
    Continue,
    StopMatched { matched_stop: String },
    Cancelled,
}

struct MiniCpm5TextStreamer {
    pending_utf8: Vec<u8>,
    emitted_text: String,
    emitted_len: usize,
    stops: Vec<String>,
    max_stop_len: usize,
}

impl MiniCpm5TextStreamer {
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

    fn flush(&mut self, job: &Job, finish_reason: FinishReason) {
        if finish_reason == FinishReason::StopString || finish_reason == FinishReason::Cancelled {
            return;
        }
        if !self.pending_utf8.is_empty() {
            self.emitted_text
                .push_str(&String::from_utf8_lossy(&self.pending_utf8));
            self.pending_utf8.clear();
        }
        if self.emitted_text.len() > self.emitted_len {
            let _ = job.send_chunk(self.emitted_text[self.emitted_len..].to_string());
            self.emitted_len = self.emitted_text.len();
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-Lane Continuous Batching State Machines
// ---------------------------------------------------------------------------

struct PendingColdMiniCpm5 {
    job: Job,
    prompt_tokens: Vec<u32>,
    ram_hit: Option<MiniCpm5Checkpoint>,
    resolution: SamplingResolution,
    max_new_tokens: usize,
    exhausted_reason: FinishReason,
    rng_state: u64,
    thinking_state: Option<ThinkingBudgetState>,
    streamer: MiniCpm5TextStreamer,
    run_id: u64,
    deadline: Instant,
    adopt_issued: bool,
}

struct PrefillMiniCpm5 {
    job: Job,
    session: MiniCpm5Session,
    prompt_tokens: Vec<u32>,
    cached_tokens: usize,
    cursor: usize,
    next_checkpoint_depth: usize,
    resolution: SamplingResolution,
    max_new_tokens: usize,
    exhausted_reason: FinishReason,
    rng_state: u64,
    thinking_state: Option<ThinkingBudgetState>,
    streamer: MiniCpm5TextStreamer,
    run_id: u64,
    overtaken: u32,
}

impl PrefillMiniCpm5 {
    fn remaining_rows(&self) -> usize {
        self.prompt_tokens.len().saturating_sub(self.cursor)
    }
}

enum PrefillSlot {
    PendingColdAdopt(PendingColdMiniCpm5),
    Running(PrefillMiniCpm5),
}

struct ActiveMiniCpm5Lane {
    job: Job,
    session: MiniCpm5Session,
    sampler: Sampler,
    prompt_tokens: Vec<u32>,
    history: Vec<u32>,
    generated_ids: Vec<u32>,
    next_input_token: u32,
    pending_feed_tokens: VecDeque<u32>,
    max_new_tokens: usize,
    exhausted_reason: FinishReason,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    resolution: SamplingResolution,
    rng_state: u64,
    thinking_state: Option<ThinkingBudgetState>,
    streamer: MiniCpm5TextStreamer,
    short_tail_decode_rounds: usize,
    lookup_index: AsyncLookupIndex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SrptPrefillEntry {
    slot_index: usize,
    remaining_rows: usize,
    submit_order: u64,
    overtaken: u32,
}

fn prefill_entry_leads_before(
    a: &SrptPrefillEntry,
    b: &SrptPrefillEntry,
    max_overtakes: u32,
) -> std::cmp::Ordering {
    let a_overdue = a.overtaken >= max_overtakes;
    let b_overdue = b.overtaken >= max_overtakes;
    if a_overdue != b_overdue {
        return b_overdue.cmp(&a_overdue);
    }
    if a_overdue {
        return a
            .submit_order
            .cmp(&b.submit_order)
            .then_with(|| a.slot_index.cmp(&b.slot_index));
    }
    a.remaining_rows
        .cmp(&b.remaining_rows)
        .then_with(|| a.submit_order.cmp(&b.submit_order))
        .then_with(|| a.slot_index.cmp(&b.slot_index))
}

fn select_srpt_prefill_slot(entries: &[SrptPrefillEntry], max_overtakes: u32) -> Option<usize> {
    entries
        .iter()
        .min_by(|a, b| prefill_entry_leads_before(a, b, max_overtakes))
        .map(|entry| entry.slot_index)
}

fn record_prefill_overtakes(
    prefilling: &mut VecDeque<PrefillSlot>,
    served_order: u64,
    max_overtakes: u32,
) {
    for slot in prefilling.iter_mut() {
        if let PrefillSlot::Running(other) = slot {
            if other.run_id < served_order && other.overtaken < max_overtakes {
                other.overtaken += 1;
            }
        }
    }
}

fn is_short_tail_protected_lane(generated_tokens: usize, short_tail_decode_rounds: usize) -> bool {
    if generated_tokens == 1 {
        return true;
    }
    generated_tokens > 0
        && generated_tokens < SHORT_TAIL_DECODE_PROTECT_TOKENS
        && short_tail_decode_rounds < SHORT_TAIL_DECODE_MAX_ROUNDS
}

fn should_hold_prefill_for_short_tail(
    active: &[ActiveMiniCpm5Lane],
    prefilling: &VecDeque<PrefillSlot>,
) -> bool {
    let allow_extended_window = active.len() == 1 && prefilling.len() <= 1;
    active.iter().any(|lane| {
        let generated_tokens = lane.generated_ids.len();
        if generated_tokens == 1 && lane.short_tail_decode_rounds == 0 {
            return true;
        }
        allow_extended_window
            && is_short_tail_protected_lane(generated_tokens, lane.short_tail_decode_rounds)
    })
}

fn should_hold_prefill_for_decode(
    active: &[ActiveMiniCpm5Lane],
    prefilling: &VecDeque<PrefillSlot>,
    time_debt: &TimeDebtController,
) -> bool {
    !active.is_empty()
        && (should_hold_prefill_for_short_tail(active, prefilling) || time_debt.owes_decode())
}

// ---------------------------------------------------------------------------
// Resident State & Loader
// ---------------------------------------------------------------------------

/// Maximum number of pre-tokenized prompts retained between `prefix_affinity()`
/// probing and `admit_job()` admission so 120K-token prompts are never Jinja-rendered
/// and BPE-encoded twice.
const PROMPT_TOKEN_CACHE_CAPACITY: usize = 16;

/// 128-bit + structural fingerprint of every [`GenerationRequest`] field read by
/// [`MiniCpm5Resident::render_request`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RequestPromptFingerprint {
    sip_hash: u64,
    fnv_hash: u64,
    total_bytes: usize,
    messages_len: usize,
    tools_len: usize,
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn fingerprint_request_prompt(request: &GenerationRequest) -> RequestPromptFingerprint {
    let mut sip = std::collections::hash_map::DefaultHasher::new();
    let mut fnv: u64 = 0xCBF2_9CE4_8422_2325;
    let mut total_bytes = 0usize;

    let mut feed_bytes = |tag: u8, bytes: &[u8]| {
        tag.hash(&mut sip);
        bytes.len().hash(&mut sip);
        bytes.hash(&mut sip);
        fnv = fnv1a_update(fnv, &[tag]);
        fnv = fnv1a_update(fnv, &(bytes.len() as u64).to_le_bytes());
        fnv = fnv1a_update(fnv, bytes);
        total_bytes = total_bytes.saturating_add(bytes.len());
    };

    if let Some(ref prompt) = request.prompt {
        feed_bytes(1, prompt.as_bytes());
    } else {
        feed_bytes(0, &[]);
        for msg in &request.messages {
            let role_tag: u8 = match msg.role {
                Role::System => 1,
                Role::User => 2,
                Role::Assistant => 3,
                Role::Tool => 4,
            };
            feed_bytes(10 + role_tag, &[]);
            for part in msg.content.parts() {
                match part {
                    ContentPart::Text(t) => feed_bytes(20, t.as_str().as_bytes()),
                    ContentPart::Visual(_) => feed_bytes(21, b"visual"),
                }
            }
            if let Some(ref rc) = msg.reasoning_content {
                feed_bytes(22, rc.as_bytes());
            }
            for tc in &msg.tool_calls {
                feed_bytes(23, tc.id.as_bytes());
                feed_bytes(24, tc.name.as_bytes());
                let args = tc.arguments.to_string();
                feed_bytes(25, args.as_bytes());
            }
        }
        let tool_choice_none = matches!(request.tool_choice, Some(ToolChoice::None));
        feed_bytes(30, &[u8::from(tool_choice_none)]);
        if !tool_choice_none {
            for t in &request.tools {
                feed_bytes(31, t.name.as_bytes());
                if let Some(ref desc) = t.description {
                    feed_bytes(32, desc.as_bytes());
                }
                if let Some(ref params) = t.parameters {
                    let s = params.to_string();
                    feed_bytes(33, s.as_bytes());
                }
            }
        }
        let think_flag: u8 = match request.enable_thinking {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        };
        feed_bytes(40, &[think_flag]);
    }

    RequestPromptFingerprint {
        sip_hash: sip.finish(),
        fnv_hash: fnv,
        total_bytes,
        messages_len: request.messages.len(),
        tools_len: request.tools.len(),
    }
}

/// Resident execution state for a loaded `minicpm5_moe` model.
struct MiniCpm5Resident {
    model: MiniCpm5Model,
    tokenizer: MiniCpm5Tokenizer,
    chat_template: MiniCpm5ChatTemplate,
    info: EngineInfo,
    startup_overrides: SamplingOverrides,
    model_defaults: SamplingOverrides,
    eos_set: BTreeSet<u32>,
    mask_eos_on_ignore_eos: bool,
    thinking_boundary: Option<ThinkingBoundary>,
    prefix_cache: MiniCpm5PrefixCache,
    expert_hotset: Option<ExpertHotsetTracker>,
    planned_uma_bytes: u64,
    prompt_token_cache: Mutex<VecDeque<(RequestPromptFingerprint, Vec<u32>)>>,
    memory_guard: MemoryGuard,
    prefill_latency: PrefillLatencyTracker,
    async_decode: AsyncDecodeMode,
    lookup_speculative_enabled: bool,
    free_samplers: Vec<Sampler>,
    next_run_id: u64,
    #[cfg(test)]
    decode_forward_count: usize,
}

impl Drop for MiniCpm5Resident {
    fn drop(&mut self) {
        self.maybe_save_expert_hotset(true);
        self.prefix_cache.shutdown_cold();
    }
}

fn format_digest_hex(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Open and load a `minicpm5_moe` directory onto the execution thread.
pub(crate) fn load_minicpm5_with_pressure_and_options(
    directory: &Path,
    config: &EngineConfig,
    explicit_cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<Box<dyn Resident>, EngineError> {
    config.validate()?;

    let model_cfg =
        MiniCpm5Config::load(directory).map_err(|error| EngineError::Model(error.to_string()))?;
    let gen_cfg = MiniCpm5GenerationConfig::load_optional(directory)
        .map_err(|error| EngineError::Model(error.to_string()))?;

    let tokenizer = MiniCpm5Tokenizer::load(directory)
        .map_err(|error| EngineError::Model(error.to_string()))?;
    let chat_template = MiniCpm5ChatTemplate::load_from_dir(directory)
        .map_err(|error| EngineError::Model(error.to_string()))?;

    let context = config.context.min(model_cfg.max_position_embeddings);
    let max_lanes = config.max_concurrency.clamp(1, 8);
    let page_size = config
        .prefix_cache
        .as_ref()
        .map_or(DEFAULT_KV_PAGE_SIZE, |pc| pc.page_size.max(1));

    // Size the physical KV page pool to cover BOTH active lanes and the hot
    // prefix cache budget (when configured) so prefix caching + ColdTier
    // reload have dedicated page capacity without immediate thrashing.
    let kv_layout = metal::kv_pool::KvPoolLayout::new(
        config.kv_format,
        model_cfg.num_hidden_layers,
        page_size,
        model_cfg.num_key_value_heads,
        model_cfg.head_dim,
    )
    .map_err(|error| EngineError::Device(error.to_string()))?;
    let slot_bytes = kv_layout.slot_bytes().max(1);
    let pool_pages_from_bytes = config
        .kv_pool_bytes
        .map(|bytes| (bytes as usize) / slot_bytes)
        .filter(|&p| p > 0);
    let pool_pages_from_prefix = config.prefix_cache.as_ref().map(|pc| {
        let hot_pages = (pc.hot_bytes as usize) / slot_bytes;
        let active_pages = context.div_ceil(page_size).saturating_mul(max_lanes);
        hot_pages.saturating_add(active_pages).max(4)
    });
    let capacity_pages = match (pool_pages_from_bytes, pool_pages_from_prefix) {
        (Some(explicit), _) => Some(explicit),
        (None, Some(derived)) => Some(derived),
        (None, None) => None,
    };

    let model_key = format!(
        "minicpm5_moe/{}L-{}q-{}kv-{}d",
        model_cfg.num_hidden_layers,
        model_cfg.num_attention_heads,
        model_cfg.num_key_value_heads,
        model_cfg.head_dim
    );
    let weights = MiniCpm5Weights::open(directory, model_cfg.clone())
        .map_err(|error| EngineError::Model(error.to_string()))?;
    let weights_key = format_digest_hex(&weights.header_digest());

    let moe_layers = model_cfg
        .num_hidden_layers
        .saturating_sub(model_cfg.first_k_dense_replace);
    let moe_geometry = (moe_layers > 0 && model_cfg.n_routed_experts > 0).then_some((
        moe_layers,
        model_cfg.n_routed_experts,
        model_cfg.num_experts_per_tok,
    ));
    let cold_dir = explicit_cold
        .as_ref()
        .map(|c| c.root.as_path())
        .or_else(|| {
            config
                .prefix_cache
                .as_ref()
                .and_then(|pc| pc.cold_dir.as_deref())
        });
    let startup_hotset = if let (Some(base_root), Some((num_layers, num_experts, top_k))) =
        (cold_dir, moe_geometry)
    {
        if !matches!(
            options.expert_residency,
            ExpertResidencyPolicy::ForceResident
        ) {
            let layout_tag = format!("paged-{}-p{}", config.kv_format.as_str(), page_size);
            let salt = config
                .prefix_cache
                .as_ref()
                .map_or("minicpm5", |pc| pc.salt.as_str());
            let instance_ns = Namespace::new(&model_key, &weights_key, &layout_tag).with_salt(salt);
            let scoped_root = base_root.join(NamespaceDigest::of(&instance_ns).as_hex());
            load_startup_hotset_profile(
                options.expert_residency,
                Some(base_root),
                std::slice::from_ref(&scoped_root),
                &weights_key,
                num_layers,
                num_experts,
                top_k,
            )
        } else {
            None
        }
    } else {
        None
    };

    let open_opts = MiniCpm5OpenOptions {
        max_context_tokens: context,
        max_batch_tokens: 2048.min(context.max(max_lanes)),
        max_lanes,
        kv: MiniCpm5KvConfig {
            format: config.kv_format,
            page_size,
            capacity_pages,
        },
        activation_format: config.activation_format,
    };
    let residency_opts = MiniCpm5ResidencyOptions::default()
        .with_expert_residency(options.expert_residency)
        .with_auto_expert_pool_cap_bytes(options.auto_expert_pool_cap_bytes)
        .with_hotset_profile(startup_hotset.clone());
    let mut extra_kernels: Vec<&'static str> = sampling::KERNELS
        .iter()
        .copied()
        .chain(sampling::ARGMAX_KERNELS.iter().copied())
        .collect();
    extra_kernels.sort_unstable();
    extra_kernels.dedup();
    let mut model = MiniCpm5Model::from_weights_with_residency(
        &weights,
        open_opts,
        residency_opts,
        &extra_kernels,
    )
    .map_err(|error| EngineError::Device(error.to_string()))?;
    drop(weights);
    if config.gpu_keepalive {
        model
            .device()
            .start_gpu_keepalive()
            .map_err(|error| EngineError::Device(error.to_string()))?;
    }

    let mut eos_set = BTreeSet::new();
    for &id in &model_cfg.stops.eos_token_ids {
        eos_set.insert(id);
    }
    if let Some(ref gc) = gen_cfg {
        if let Ok(ids) = gc.eos_token_ids() {
            for id in ids {
                eos_set.insert(id);
            }
        }
    }
    let eos_token_ids: Vec<u32> = eos_set.iter().copied().collect();

    let model_defaults = if config.ignore_model_generation_config {
        SamplingOverrides::default()
    } else if let Some(ref gc) = gen_cfg {
        SamplingOverrides {
            temperature: gc.temperature,
            top_k: gc.top_k,
            top_p: gc.top_p,
            repetition_penalty: gc.repetition_penalty,
            ..SamplingOverrides::default()
        }
    } else {
        SamplingOverrides::default()
    };

    let resolved_sampling = SamplingResolution::resolve(
        &SamplingOverrides::default(),
        &config.overrides,
        &model_defaults,
    );

    let think_open = tokenizer.token_id(TOK_THINK_START);
    let think_close = tokenizer.token_id(TOK_THINK_END);
    let close_inject = tokenizer
        .encode("\n</think>\n\n")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| think_close.into_iter().collect());
    let thinking_boundary = ThinkingBoundary::from_minicpm5(think_open, think_close, close_inject);

    let mut prefix_cache = if let Some(ref pc_cfg) = config.prefix_cache {
        let mut cache = MiniCpm5PrefixCache::new(
            pc_cfg,
            config.kv_format,
            model_key,
            weights_key.clone(),
            max_lanes.max(2),
        )?;
        cache.open_cold(pc_cfg, explicit_cold.as_ref(), options.cold_dir_optional)?;
        cache
    } else {
        MiniCpm5PrefixCache::disabled(page_size)
    };
    prefix_cache.poll_cold(cold_unix_ms());

    let is_streamed = model
        .residency_plan()
        .is_some_and(|plan| matches!(plan.mode, ExpertResidencyMode::Streamed { .. }));
    let expert_hotset = init_hotset_tracker_and_prewarm(
        "minicpm5_moe",
        is_streamed,
        options.expert_residency,
        prefix_cache.cold_root(),
        &weights_key,
        moe_geometry,
        startup_hotset.as_ref(),
        |profile| match model.prewarm_expert_hotset(profile) {
            Ok(count) => count,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Metal,
                    model = "minicpm5_moe",
                    "expert-hotset prewarm failed ({err}); continuing cold"
                );
                0
            }
        },
    );
    let planned_uma_bytes = model
        .resident_weight_bytes()
        .saturating_add(model.kv_pool().total_bytes());

    let info = EngineInfo {
        hidden_size: model_cfg.hidden_size,
        num_hidden_layers: model_cfg.num_hidden_layers,
        full_attention_layers: model_cfg.num_hidden_layers,
        vocab_size: model_cfg.vocab_size,
        context,
        max_context: model_cfg.max_position_embeddings,
        queue_capacity: config.queue_capacity,
        max_concurrency: max_lanes,
        sampling: resolved_sampling.params,
        eos_token_ids,
        device_name: model.device_name(),
    };

    let prefix_summary = if prefix_cache.enabled {
        PrefixCacheSummary::On {
            page_size: prefix_cache.page_size,
            hot_budget_bytes: prefix_cache.hot_bytes,
            cold_tier: prefix_cache.cold_root().map(|p| p.display().to_string()),
        }
    } else {
        PrefixCacheSummary::Off
    };

    let lookup_speculative_enabled = !options.disable_speculative;
    let speculative_summary = if lookup_speculative_enabled {
        SpeculativeSummary::Off {
            reason: "standalone suffix lookup (W=2..4)".to_string(),
        }
    } else {
        SpeculativeSummary::Off {
            reason: "disabled (--no-speculative)".to_string(),
        }
    };

    StartupEntryLog {
        device: DeviceSummary::from_device(model.device()),
        model: ModelSummary {
            model_type: "minicpm5_moe".to_string(),
            topology: ModelTopology::SparseMoe,
            context,
            concurrency: max_lanes,
        },
        precision: PrecisionSummary {
            weight_format: model.weight_format_label().to_string(),
            kv_format: model.kv_format().to_string(),
            activation_format: model.activation_format().to_string(),
        },
        prefill_acceleration: if config.disable_ane_accelerate {
            PrefillAccelerationSummary::gpu_disabled_flag()
        } else {
            PrefillAccelerationSummary::gpu_non_dense()
        },
        speculative: speculative_summary,
        prefix_cache: prefix_summary,
        experts: Some(model.residency_plan().map_or(
            ExpertResidencySummary::Resident,
            ExpertResidencySummary::from_residency_plan,
        )),
        ple: None,
    }
    .emit();

    Ok(Box::new(MiniCpm5Resident {
        model,
        tokenizer,
        chat_template,
        info,
        startup_overrides: config.overrides.clone(),
        model_defaults,
        eos_set,
        mask_eos_on_ignore_eos: options.mask_eos_on_ignore_eos,
        thinking_boundary,
        prefix_cache,
        expert_hotset,
        planned_uma_bytes,
        prompt_token_cache: Mutex::new(VecDeque::with_capacity(PROMPT_TOKEN_CACHE_CAPACITY)),
        memory_guard: MemoryGuard::new(pressure),
        prefill_latency: PrefillLatencyTracker::default()
            .with_min_contended_rows(MINICPM5_MIN_CONTENDED_CHUNK_ROWS),
        async_decode: AsyncDecodeMode::from_disable_flag(options.disable_async_schedule),
        lookup_speculative_enabled,
        free_samplers: Vec::with_capacity(max_lanes),
        next_run_id: 0,
        #[cfg(test)]
        decode_forward_count: 0,
    }))
}

fn to_minicpm5_sampler_params(p: SamplingParams) -> sampling::Params {
    let has_penalty =
        p.repetition_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0;
    let suffix_repetition_length = if !cfg!(feature = "acceptance") && !has_penalty {
        0
    } else if p.suffix_repetition_length == SUFFIX_REPETITION_ALL {
        sampling::WHOLE_REQUEST
    } else {
        p.suffix_repetition_length
    };
    sampling::Params {
        temperature: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        min_p: p.min_p,
        repetition_penalty: p.repetition_penalty,
        presence_penalty: p.presence_penalty,
        frequency_penalty: p.frequency_penalty,
        suffix_repetition_length,
    }
}

fn map_minicpm5_gpu_error(err: GpuError) -> GenerationError {
    match err {
        GpuError::NoCandidates => GenerationError::NoCandidates,
        other => GenerationError::Device(other.to_string()),
    }
}

fn attribution_active() -> bool {
    metal::attribution::default_setting().is_some()
}

impl MiniCpm5Resident {
    fn render_request(&self, request: &GenerationRequest) -> Result<String, GenerationError> {
        if let Some(ref prompt) = request.prompt {
            return Ok(prompt.clone());
        }
        if request.messages.is_empty() {
            return Err(invalid("request must supply either prompt or messages"));
        }
        let mut lowered = Vec::with_capacity(request.messages.len());
        for msg in &request.messages {
            lowered.push(lower_message(msg)?);
        }
        let tools = match request.tool_choice {
            Some(ToolChoice::None) => Vec::new(),
            _ => request
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                    })
                })
                .collect(),
        };
        let enable_thinking = request.enable_thinking.unwrap_or(true);
        self.chat_template
            .render(
                &lowered,
                &MiniCpm5ChatRenderOptions {
                    add_generation_prompt: true,
                    enable_thinking,
                    tools,
                },
            )
            .map_err(|error| GenerationError::InvalidRequest(error.to_string()))
    }

    fn alloc_run_id(&mut self) -> u64 {
        self.next_run_id = self.next_run_id.saturating_add(1);
        self.next_run_id
    }

    fn admit_job(&mut self, job: Job, has_active_decode: bool) -> Option<PrefillSlot> {
        job.mark_started();
        if let Err(error) = job.request.validate() {
            job.fail(error);
            return None;
        }
        if let Err(error) = job
            .request
            .sampling
            .validate_banned("GenerationRequest.sampling", self.info.vocab_size)
        {
            job.fail(error);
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
                .unwrap_or_else(|poison| poison.into_inner());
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
                        job.fail(GenerationError::Tokenizer(err.to_string()));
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
        job.mark_admitted();

        let mut resolution = SamplingResolution::resolve(
            &job.request.sampling,
            &self.startup_overrides,
            &self.model_defaults,
        );
        if self.mask_eos_on_ignore_eos && job.request.ignore_eos {
            for &eos_id in &self.eos_set {
                if !resolution.banned_tokens.contains(&eos_id) {
                    resolution.banned_tokens.push(eos_id);
                }
            }
        }
        let remaining_ctx = self.info.context - prompt_tokens.len();
        let requested_max = job.request.max_tokens.map(|m| m as usize);
        let max_new_tokens = requested_max.unwrap_or(remaining_ctx).min(remaining_ctx);
        let exhausted_reason = if requested_max.is_some_and(|m| m <= remaining_ctx) {
            FinishReason::MaxTokens
        } else {
            FinishReason::ContextFull
        };
        let rng_state = resolve_sampling_seed(job.request.seed);
        let stops = job.request.stop.clone().unwrap_or_default();
        let streamer = MiniCpm5TextStreamer::new(stops);

        let starts_in_thinking =
            job.request.enable_thinking.unwrap_or(true) && job.request.prompt.is_none();
        let thinking_state = self.thinking_boundary.as_ref().and_then(|boundary| {
            let budget = job.request.thinking_budget?;
            Some(ThinkingBudgetState::new(
                boundary.clone(),
                budget,
                starts_in_thinking,
            ))
        });

        let run_id = self.alloc_run_id();
        let ram_hit = self.prefix_cache.match_hot(&prompt_tokens);
        let ram_depth = ram_hit.as_ref().map_or(0, |c| c.token_count);

        if let Some(timeout) = self
            .prefix_cache
            .cold_deeper_timeout(&prompt_tokens, ram_depth)
        {
            if has_active_decode {
                return Some(PrefillSlot::PendingColdAdopt(PendingColdMiniCpm5 {
                    job,
                    prompt_tokens,
                    ram_hit,
                    resolution,
                    max_new_tokens,
                    exhausted_reason,
                    rng_state,
                    thinking_state,
                    streamer,
                    run_id,
                    deadline: Instant::now() + timeout,
                    adopt_issued: false,
                }));
            }
            // No active decode lanes to stall: poll boundedly for ColdTier restore.
            let deadline = Instant::now() + timeout;
            let mut issued = false;
            let pool = Arc::clone(self.model.kv_pool());
            let cold_hit = loop {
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
            return Some(self.build_running_prefill(
                job,
                prompt_tokens,
                chosen,
                resolution,
                max_new_tokens,
                exhausted_reason,
                rng_state,
                thinking_state,
                streamer,
                run_id,
            ));
        }

        Some(self.build_running_prefill(
            job,
            prompt_tokens,
            ram_hit,
            resolution,
            max_new_tokens,
            exhausted_reason,
            rng_state,
            thinking_state,
            streamer,
            run_id,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_running_prefill(
        &self,
        job: Job,
        prompt_tokens: Vec<u32>,
        hit: Option<MiniCpm5Checkpoint>,
        resolution: SamplingResolution,
        max_new_tokens: usize,
        exhausted_reason: FinishReason,
        rng_state: u64,
        thinking_state: Option<ThinkingBudgetState>,
        streamer: MiniCpm5TextStreamer,
        run_id: u64,
    ) -> PrefillSlot {
        let mut session = self.model.new_session();
        let cached_tokens = if let Some(ckpt) = hit {
            let n = ckpt.token_count;
            session.restore_from_checkpoint(&ckpt);
            n
        } else {
            0
        };
        let next_checkpoint_depth =
            cached_tokens.saturating_add(COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS);
        PrefillSlot::Running(PrefillMiniCpm5 {
            job,
            session,
            prompt_tokens,
            cached_tokens,
            cursor: cached_tokens,
            next_checkpoint_depth,
            resolution,
            max_new_tokens,
            exhausted_reason,
            rng_state,
            thinking_state,
            streamer,
            run_id,
            overtaken: 0,
        })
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
                    let chosen = cold_opt.or(p.ram_hit);
                    let running = self.build_running_prefill(
                        p.job,
                        p.prompt_tokens,
                        chosen,
                        p.resolution,
                        p.max_new_tokens,
                        p.exhausted_reason,
                        p.rng_state,
                        p.thinking_state,
                        p.streamer,
                        p.run_id,
                    );
                    prefilling.insert(idx, running);
                }
            }
            idx += 1;
        }
    }

    /// Promote a completed prefill into an active decode lane (or finish
    /// immediately on EOS / stop string / `max_new_tokens == 0`).
    fn finalize_completed_prefill(
        &mut self,
        mut pre: PrefillMiniCpm5,
        mut logits: Vec<f32>,
        active: &mut Vec<ActiveMiniCpm5Lane>,
        intake: &mut ContinuousIntake<'_>,
    ) {
        let events = Arc::clone(&pre.job.events);
        let captured = pre.session.capture_full_pages();
        let cache_creation_tokens = captured.token_count.saturating_sub(pre.cached_tokens);
        if captured.token_count > pre.cached_tokens {
            self.prefix_cache.store_checkpoint(
                &pre.prompt_tokens,
                &captured,
                MiniCpm5PrefixEntryKind::Ordinary,
                ColdPersistMode::Defer,
            );
        }

        if pre.max_new_tokens == 0 {
            let outcome = Outcome::new(pre.exhausted_reason, pre.prompt_tokens.len(), 0, None)
                .with_cache_usage(pre.cached_tokens, cache_creation_tokens);
            #[cfg(feature = "acceptance")]
            let outcome = outcome.with_token_ids(Vec::new());
            pre.job.finish(outcome);
            intake.forget_job(&events);
            return;
        }

        if pre.job.is_cancelled() {
            let outcome = Outcome::new(FinishReason::Cancelled, pre.prompt_tokens.len(), 0, None)
                .with_cache_usage(pre.cached_tokens, cache_creation_tokens);
            pre.job.finish(outcome);
            intake.forget_job(&events);
            return;
        }

        let first_tok = match sample_next_token(
            &mut logits,
            pre.resolution.params,
            &pre.resolution.banned_tokens,
            &pre.prompt_tokens,
            &mut pre.rng_state,
        ) {
            Ok(tok) => tok,
            Err(err) => {
                pre.job.fail(err);
                intake.forget_job(&events);
                return;
            }
        };

        if !pre.job.request.ignore_eos && self.eos_set.contains(&first_tok) {
            let outcome = Outcome::new(FinishReason::Eos, pre.prompt_tokens.len(), 0, None)
                .with_cache_usage(pre.cached_tokens, cache_creation_tokens);
            #[cfg(feature = "acceptance")]
            let outcome = outcome.with_token_ids(Vec::new());
            pre.job.finish(outcome);
            intake.forget_job(&events);
            return;
        }

        let close_inject_tokens = self
            .thinking_boundary
            .as_ref()
            .map(|b| b.close_inject_tokens.clone())
            .unwrap_or_default();
        let mut step_tokens = vec![first_tok];
        if let Some(ref mut state) = pre.thinking_state {
            if matches!(
                state.observe_token(first_tok),
                ThinkingStepOutcome::TriggerClose
            ) {
                step_tokens.extend_from_slice(&close_inject_tokens);
            }
        }

        let mut history = pre.prompt_tokens.clone();
        let mut generated_ids = Vec::new();
        let mut pending_feed_tokens = VecDeque::new();
        let mut terminal: Option<(FinishReason, Option<String>)> = None;

        for (step_idx, &tok) in step_tokens.iter().enumerate() {
            if generated_ids.len() >= pre.max_new_tokens {
                terminal = Some((pre.exhausted_reason, None));
                break;
            }
            generated_ids.push(tok);
            history.push(tok);
            if step_idx > 0 {
                pending_feed_tokens.push_back(tok);
            }
            let bytes = self.tokenizer.decode_token_bytes(tok, true);
            match pre.streamer.push_bytes(&bytes, &pre.job) {
                StreamPushResult::Continue => {}
                StreamPushResult::StopMatched { matched_stop } => {
                    terminal = Some((FinishReason::StopString, Some(matched_stop)));
                    break;
                }
                StreamPushResult::Cancelled => {
                    terminal = Some((FinishReason::Cancelled, None));
                    break;
                }
            }
            if generated_ids.len() >= pre.max_new_tokens {
                terminal = Some((pre.exhausted_reason, None));
                break;
            }
        }

        if let Some((reason, matched_stop)) = terminal {
            pre.streamer.flush(&pre.job, reason);
            let outcome = Outcome::new(
                reason,
                pre.prompt_tokens.len(),
                generated_ids.len(),
                matched_stop,
            )
            .with_cache_usage(pre.cached_tokens, cache_creation_tokens);
            #[cfg(feature = "acceptance")]
            let outcome = outcome.with_token_ids(generated_ids);
            pre.job.finish(outcome);
            intake.forget_job(&events);
            self.maybe_save_expert_hotset(false);
            return;
        }

        let mut sampler = match self.checkout_sampler() {
            Ok(s) => s,
            Err(err) => {
                pre.job.fail(err);
                intake.forget_job(&events);
                return;
            }
        };
        let sp = to_minicpm5_sampler_params(pre.resolution.params);
        let banned: BTreeSet<u32> = pre.resolution.banned_tokens.iter().copied().collect();
        if let Err(err) = sampler.reset(sp, &banned, pre.rng_state) {
            self.recycle_sampler(sampler);
            pre.job.fail(map_minicpm5_gpu_error(err));
            intake.forget_job(&events);
            return;
        }
        if !sampler.can_batch_rows() {
            for &tok in &history {
                sampler.push_history(tok);
            }
        }

        let lookup_window = if self.lookup_speculative_enabled {
            spec::DEFAULT_LOOKUP_WINDOW_TOKENS
        } else {
            0
        };
        let mut lookup_index =
            AsyncLookupIndex::new(&pre.prompt_tokens, Some(pre.max_new_tokens), lookup_window);
        for &tok in &generated_ids {
            lookup_index.push_token(tok);
        }

        active.push(ActiveMiniCpm5Lane {
            job: pre.job,
            session: pre.session,
            sampler,
            prompt_tokens: pre.prompt_tokens,
            history,
            generated_ids,
            next_input_token: first_tok,
            pending_feed_tokens,
            max_new_tokens: pre.max_new_tokens,
            exhausted_reason: pre.exhausted_reason,
            cached_tokens: pre.cached_tokens,
            cache_creation_tokens,
            resolution: pre.resolution,
            rng_state: pre.rng_state,
            thinking_state: pre.thinking_state,
            streamer: pre.streamer,
            short_tail_decode_rounds: 0,
            lookup_index,
        });
    }

    fn checkout_sampler(&mut self) -> Result<Sampler, GenerationError> {
        if let Some(sampler) = self.free_samplers.pop() {
            return Ok(sampler);
        }
        Sampler::new(self.model.device(), self.info.vocab_size).map_err(map_minicpm5_gpu_error)
    }

    fn recycle_sampler(&mut self, sampler: Sampler) {
        let cap = self.info.max_concurrency.max(1);
        if self.free_samplers.len() < cap {
            self.free_samplers.push(sampler);
        }
    }

    /// Batch `2..=max_lanes` simultaneous short running prefills (`1..=128`
    /// remaining tokens each) in one shared `forward_prefill_batch` call.
    fn try_step_prefill_batch(
        &mut self,
        prefilling: &mut VecDeque<PrefillSlot>,
        active: &mut Vec<ActiveMiniCpm5Lane>,
        time_debt: &mut TimeDebtController,
        intake: &mut ContinuousIntake<'_>,
    ) -> bool {
        let max_lanes = self.info.max_concurrency.min(self.model.max_lanes());
        let max_batch_tokens = self.model.max_batch_tokens();
        let mut selected_indices = Vec::with_capacity(max_lanes);
        let mut combined_rows = 0usize;

        for (idx, slot) in prefilling.iter().enumerate() {
            if selected_indices.len() >= max_lanes {
                break;
            }
            if let PrefillSlot::Running(p) = slot {
                if p.job.is_cancelled() {
                    continue;
                }
                let rem = p.remaining_rows();
                if (1..=SHORT_BATCH_PREFILL_MAX_ROWS).contains(&rem)
                    && combined_rows + rem <= max_batch_tokens
                {
                    selected_indices.push(idx);
                    combined_rows += rem;
                }
            }
        }
        if selected_indices.len() < 2 {
            return false;
        }

        // Remove selected slots from back to front to preserve indices, then reverse.
        let mut selected: Vec<PrefillMiniCpm5> = Vec::with_capacity(selected_indices.len());
        for &idx in selected_indices.iter().rev() {
            if let Some(PrefillSlot::Running(p)) = prefilling.remove(idx) {
                selected.push(p);
            }
        }
        selected.reverse();

        // Proactively reclaim KV pool pages across the whole batch before GPU forward.
        let needed_pages: usize = selected
            .iter()
            .map(|p| p.session.additional_pages_needed(p.remaining_rows()))
            .sum();
        if needed_pages > 0 {
            let pool = Arc::clone(self.model.kv_pool());
            self.prefix_cache
                .reclaim_for_pool_headroom(&pool, needed_pages, &[]);
        }

        let had_active_decode = !active.is_empty();
        let avg_kv = selected.iter().map(|p| p.session.seq_len()).sum::<usize>() / selected.len();

        let t0 = Instant::now();
        let batch_res = {
            let mut lane_specs: Vec<(&mut MiniCpm5Session, &[u32], bool)> = selected
                .iter_mut()
                .map(|p| {
                    let slice = &p.prompt_tokens[p.cursor..];
                    (&mut p.session, slice, true)
                })
                .collect();
            self.model.forward_prefill_batch(&mut lane_specs)
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        self.prefill_latency
            .observe_at_kv(combined_rows, avg_kv, elapsed_ms);
        if had_active_decode {
            time_debt.record_contended_prefill(elapsed_ms);
        }

        match batch_res {
            Ok(logits_list) => {
                for (mut p, maybe_logits) in selected.into_iter().zip(logits_list) {
                    p.cursor = p.prompt_tokens.len();
                    let logits = maybe_logits.unwrap_or_default();
                    self.finalize_completed_prefill(p, logits, active, intake);
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for p in selected {
                    let events = Arc::clone(&p.job.events);
                    p.job.fail(GenerationError::Device(msg.clone()));
                    intake.forget_job(&events);
                }
            }
        }
        true
    }

    /// Advance one chunk of the highest-priority runnable prefill slot (selected
    /// via bounded-overtake SRPT) with contended time-debt chunk sizing.
    fn step_one_prefill(
        &mut self,
        prefilling: &mut VecDeque<PrefillSlot>,
        active: &mut Vec<ActiveMiniCpm5Lane>,
        time_debt: &mut TimeDebtController,
        intake: &mut ContinuousIntake<'_>,
    ) {
        let mut candidates = Vec::new();
        for (slot_index, slot) in prefilling.iter().enumerate() {
            if let PrefillSlot::Running(p) = slot {
                candidates.push(SrptPrefillEntry {
                    slot_index,
                    remaining_rows: p.remaining_rows(),
                    submit_order: p.run_id,
                    overtaken: p.overtaken,
                });
            }
        }
        let Some(chosen_idx) = select_srpt_prefill_slot(&candidates, MAX_PREFILL_OVERTAKES) else {
            return;
        };
        let Some(PrefillSlot::Running(mut pre)) = prefilling.remove(chosen_idx) else {
            return;
        };
        if pre.job.is_cancelled() {
            let events = Arc::clone(&pre.job.events);
            pre.job.finish(Outcome::new(
                FinishReason::Cancelled,
                pre.prompt_tokens.len(),
                0,
                None,
            ));
            intake.forget_job(&events);
            return;
        }
        record_prefill_overtakes(prefilling, pre.run_id, MAX_PREFILL_OVERTAKES);

        let has_active_decode = !active.is_empty();
        let last = pre.prompt_tokens.len();
        let chunk_rows = plan_contended_prefill_chunk_rows(
            &self.prefill_latency,
            pre.cursor,
            last,
            None,
            None,
            MINICPM5_MIN_CONTENDED_CHUNK_ROWS,
            self.model.max_batch_tokens(),
            has_active_decode,
        )
        .min(last.saturating_sub(pre.cursor))
        .max(1);
        let chunk_end = pre.cursor + chunk_rows;
        let is_final_chunk = chunk_end == last;

        let needed_pages = pre.session.additional_pages_needed(chunk_rows);
        if needed_pages > 0 {
            let pool = Arc::clone(self.model.kv_pool());
            let preserve = &pre.prompt_tokens[..pre.cursor];
            self.prefix_cache
                .reclaim_for_pool_headroom(&pool, needed_pages, preserve);
        }

        let kv_before = pre.session.seq_len();
        let t0 = Instant::now();
        let chunk_res = if is_final_chunk {
            self.model.forward(
                &mut pre.session,
                &pre.prompt_tokens[pre.cursor..chunk_end],
                MiniCpm5LogitMode::LastRow,
            )
        } else {
            self.model
                .forward_prefill_batch(&mut [(
                    &mut pre.session,
                    &pre.prompt_tokens[pre.cursor..chunk_end],
                    false,
                )])
                .map(|_| Vec::new())
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        self.prefill_latency
            .observe_at_kv(chunk_rows, kv_before, elapsed_ms);
        if has_active_decode {
            time_debt.record_contended_prefill(elapsed_ms);
        }

        match chunk_res {
            Ok(logits) => {
                pre.cursor = chunk_end;
                if is_final_chunk {
                    self.finalize_completed_prefill(pre, logits, active, intake);
                } else {
                    // Periodically record intermediate checkpoints on long prefills so
                    // cancelled/interrupted long turns retain reusable KV pages.
                    if pre.cursor >= pre.next_checkpoint_depth {
                        let ckpt = pre.session.capture_full_pages();
                        if ckpt.token_count > pre.cached_tokens {
                            self.prefix_cache.store_checkpoint(
                                &pre.prompt_tokens,
                                &ckpt,
                                MiniCpm5PrefixEntryKind::Checkpoint,
                                ColdPersistMode::Skip,
                            );
                        }
                        pre.next_checkpoint_depth = pre
                            .cursor
                            .saturating_add(COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS);
                    }
                    prefilling.push_front(PrefillSlot::Running(pre));
                }
            }
            Err(err) => {
                let events = Arc::clone(&pre.job.events);
                pre.job.fail(GenerationError::Device(err.to_string()));
                intake.forget_job(&events);
            }
        }
    }

    /// Whether 1-step async GPU lookahead decode is eligible for the current
    /// active lanes (`AsyncDecodeMode::Full`, no attribution recording active,
    /// no queued prefill or injected thinking-closure tokens, and GPU-batchable
    /// samplers on every lane).
    fn can_run_lookahead_decode(
        &self,
        active: &[ActiveMiniCpm5Lane],
        prefilling: &VecDeque<PrefillSlot>,
    ) -> bool {
        if active.is_empty()
            || !prefilling.is_empty()
            || self.lookup_speculative_enabled
            || !self.async_decode.is_full()
            || attribution_active()
            || !self.model.supports_lookahead_decode()
        {
            return false;
        }
        let context_limit = self.info.context;
        active.iter().all(|lane| {
            lane.sampler.can_batch_rows()
                && lane.pending_feed_tokens.is_empty()
                && !lane.job.is_cancelled()
                && lane.generated_ids.len() < lane.max_new_tokens
                && lane.session.seq_len() < context_limit
                && lane
                    .thinking_state
                    .as_ref()
                    .is_none_or(|tb| !tb.has_pending_close())
        })
    }

    /// Process one newly sampled token `next_tok` for `lane`.
    /// Returns `Some((reason, matched_stop))` if the lane reached a terminal state.
    fn apply_sampled_token(
        &self,
        lane: &mut ActiveMiniCpm5Lane,
        next_tok: u32,
        close_inject_tokens: &[u32],
    ) -> Option<(FinishReason, Option<String>)> {
        if !lane.job.request.ignore_eos && self.eos_set.contains(&next_tok) {
            return Some((FinishReason::Eos, None));
        }

        let mut step_tokens = vec![next_tok];
        if let Some(ref mut state) = lane.thinking_state {
            if matches!(
                state.observe_token(next_tok),
                ThinkingStepOutcome::TriggerClose
            ) {
                step_tokens.extend_from_slice(close_inject_tokens);
            }
        }

        for (step_idx, &tok) in step_tokens.iter().enumerate() {
            if lane.generated_ids.len() >= lane.max_new_tokens {
                return Some((lane.exhausted_reason, None));
            }
            lane.generated_ids.push(tok);
            lane.history.push(tok);
            lane.sampler.push_history(tok);
            lane.lookup_index.push_token(tok);
            if step_idx == 0 {
                lane.next_input_token = tok;
            } else {
                lane.pending_feed_tokens.push_back(tok);
            }
            let bytes = self.tokenizer.decode_token_bytes(tok, true);
            match lane.streamer.push_bytes(&bytes, &lane.job) {
                StreamPushResult::Continue => {}
                StreamPushResult::StopMatched { matched_stop } => {
                    return Some((FinishReason::StopString, Some(matched_stop)));
                }
                StreamPushResult::Cancelled => {
                    return Some((FinishReason::Cancelled, None));
                }
            }
            if lane.generated_ids.len() >= lane.max_new_tokens {
                return Some((lane.exhausted_reason, None));
            }
        }
        None
    }

    /// Execute 1-step async GPU lookahead decode across `active` lanes (`c=1..=max_lanes`),
    /// overlapping step `t+1` GPU execution with step `t` host wait, detokenization,
    /// and SSE streaming using double-buffered GPU token and KV page-table slots.
    fn run_lookahead_decode_lanes(
        &mut self,
        active: &mut Vec<ActiveMiniCpm5Lane>,
        prefilling: &mut VecDeque<PrefillSlot>,
        time_debt: &mut TimeDebtController,
        intake: &mut ContinuousIntake<'_>,
        max_concurrency: usize,
    ) {
        let num_lanes = active.len();
        let needed_pages: usize = active
            .iter()
            .map(|l| l.session.additional_pages_needed(2))
            .sum();
        if needed_pages > 0 {
            let pool = Arc::clone(self.model.kv_pool());
            self.prefix_cache
                .reclaim_for_pool_headroom(&pool, needed_pages, &[]);
        }

        let mut cur_slot = 0usize;
        let steps0: Vec<u64> = active
            .iter()
            .map(|l| l.generated_ids.len() as u64)
            .collect();
        let mut step_started = Instant::now();
        let init_res = {
            let mut inputs: Vec<(&mut MiniCpm5Session, u32)> = Vec::with_capacity(num_lanes);
            let mut samplers: Vec<&mut Sampler> = Vec::with_capacity(num_lanes);
            for lane in active.iter_mut() {
                inputs.push((&mut lane.session, lane.next_input_token));
                samplers.push(&mut lane.sampler);
            }
            self.model
                .forward_lanes_slot_deferred(&mut inputs, cur_slot, |enc, logits| {
                    for (row, sampler) in samplers.iter_mut().enumerate() {
                        sampler.encode_row_to_slot(enc, logits, row, steps0[row], cur_slot)?;
                    }
                    Ok(())
                })
        };
        let mut pending_cur = match init_res {
            Ok(d) => {
                #[cfg(test)]
                {
                    self.decode_forward_count += 1;
                }
                d
            }
            Err(err) => {
                let msg = err.to_string();
                for lane in active.drain(..) {
                    let events = Arc::clone(&lane.job.events);
                    self.recycle_sampler(lane.sampler);
                    lane.job.fail(GenerationError::Device(msg.clone()));
                    intake.forget_job(&events);
                }
                return;
            }
        };

        let close_inject_tokens = self
            .thinking_boundary
            .as_ref()
            .map(|b| b.close_inject_tokens.clone())
            .unwrap_or_default();
        let context_limit = self.info.context;

        loop {
            // Check for newly arrived concurrent requests without stalling GPU.
            let occupied = prefilling.len() + active.len();
            if occupied < max_concurrency {
                let newly_admitted = intake.try_admit(self, max_concurrency - occupied);
                for job in newly_admitted {
                    let events = Arc::clone(&job.events);
                    match self.admit_job(job, true) {
                        Some(slot) => prefilling.push_back(slot),
                        None => intake.forget_job(&events),
                    }
                }
            }

            let can_lookahead = prefilling.is_empty()
                && active.iter().all(|lane| {
                    !lane.job.is_cancelled()
                        && lane.generated_ids.len().saturating_add(1) < lane.max_new_tokens
                        && lane.session.seq_len().saturating_add(2) <= context_limit
                        && lane.thinking_state.as_ref().is_none_or(|tb| {
                            tb.is_closed()
                                || tb.thinking_tokens_emitted().saturating_add(1) < tb.budget()
                        })
                });

            let next_slot = 1 - cur_slot;
            let pending_next = if can_lookahead {
                let need_pages: usize = active
                    .iter()
                    .map(|l| l.session.additional_pages_needed(2))
                    .sum();
                if need_pages > 0 {
                    let pool = Arc::clone(self.model.kv_pool());
                    self.prefix_cache
                        .reclaim_for_pool_headroom(&pool, need_pages, &[]);
                }
                let token_bufs: Vec<metal::nn::Buffer> = active
                    .iter()
                    .map(|l| l.sampler.chosen_buffer(cur_slot).clone())
                    .collect();
                let next_steps: Vec<u64> = active
                    .iter()
                    .map(|l| (l.generated_ids.len() + 1) as u64)
                    .collect();
                let next_res = {
                    let mut sessions: Vec<&mut MiniCpm5Session> = Vec::with_capacity(num_lanes);
                    let mut samplers: Vec<&mut Sampler> = Vec::with_capacity(num_lanes);
                    for lane in active.iter_mut() {
                        sessions.push(&mut lane.session);
                        samplers.push(&mut lane.sampler);
                    }
                    self.model.forward_lanes_from_token_bufs_deferred(
                        &mut sessions,
                        &token_bufs,
                        1,
                        next_slot,
                        |enc, logits| {
                            for (row, sampler) in samplers.iter_mut().enumerate() {
                                sampler.encode_row_to_slot(
                                    enc,
                                    logits,
                                    row,
                                    next_steps[row],
                                    next_slot,
                                )?;
                            }
                            Ok(())
                        },
                    )
                };
                match next_res {
                    Ok(d) => {
                        #[cfg(test)]
                        {
                            self.decode_forward_count += 1;
                        }
                        Some(d)
                    }
                    Err(err) => {
                        let _ = self.model.finish_deferred_lanes(pending_cur, &mut []);
                        let msg = err.to_string();
                        for lane in active.drain(..) {
                            let events = Arc::clone(&lane.job.events);
                            self.recycle_sampler(lane.sampler);
                            lane.job.fail(GenerationError::Device(msg.clone()));
                            intake.forget_job(&events);
                        }
                        return;
                    }
                }
            } else {
                None
            };

            // Wait ONLY for step `t`; step `t+1` runs concurrently on GPU.
            let wait_cur = {
                let mut sessions: Vec<&mut MiniCpm5Session> =
                    active.iter_mut().map(|l| &mut l.session).collect();
                self.model.finish_deferred_lanes(pending_cur, &mut sessions)
            };
            let elapsed_ms = step_started.elapsed().as_secs_f64() * 1_000.0;
            step_started = Instant::now();
            time_debt.record_decode_round(elapsed_ms);

            if let Err(err) = wait_cur {
                if let Some(pn) = pending_next {
                    let _ = self.model.finish_deferred_lanes(pn, &mut []);
                }
                let msg = err.to_string();
                for lane in active.drain(..) {
                    let events = Arc::clone(&lane.job.events);
                    self.recycle_sampler(lane.sampler);
                    lane.job.fail(GenerationError::Device(msg.clone()));
                    intake.forget_job(&events);
                }
                return;
            }

            enum LaneStepOutcome {
                Live,
                Finish(FinishReason, Option<String>),
                Fail(GenerationError),
            }

            let mut outcomes = Vec::with_capacity(num_lanes);
            for lane in active.iter_mut() {
                lane.short_tail_decode_rounds = lane.short_tail_decode_rounds.saturating_add(1);
                let out = if lane.job.is_cancelled() {
                    LaneStepOutcome::Finish(FinishReason::Cancelled, None)
                } else {
                    match lane.sampler.chosen_at(cur_slot) {
                        Err(err) => LaneStepOutcome::Fail(map_minicpm5_gpu_error(err)),
                        Ok(tok) => {
                            if let Some((reason, matched_stop)) =
                                self.apply_sampled_token(lane, tok, &close_inject_tokens)
                            {
                                LaneStepOutcome::Finish(reason, matched_stop)
                            } else if !lane.pending_feed_tokens.is_empty()
                                || lane.session.seq_len() >= context_limit
                            {
                                if lane.session.seq_len() >= context_limit {
                                    LaneStepOutcome::Finish(FinishReason::ContextFull, None)
                                } else {
                                    // Thinking closure queued injected tokens; exit lookahead.
                                    LaneStepOutcome::Live
                                }
                            } else {
                                LaneStepOutcome::Live
                            }
                        }
                    }
                };
                outcomes.push(out);
            }

            let all_live_and_clean = prefilling.is_empty()
                && outcomes.iter().all(|o| matches!(o, LaneStepOutcome::Live))
                && active.iter().all(|l| l.pending_feed_tokens.is_empty());

            if all_live_and_clean {
                if let Some(pn) = pending_next {
                    self.on_memory_pressure();
                    pending_cur = pn;
                    cur_slot = next_slot;
                    continue;
                }
            }

            // Exit lookahead cleanly: wait for any in-flight speculative step `t+1`
            // without advancing `seq_len` so all live/finished sessions stay exact.
            if let Some(pn) = pending_next {
                let _ = self.model.finish_deferred_lanes(pn, &mut []);
            }

            for (idx, out) in outcomes.into_iter().enumerate().rev() {
                match out {
                    LaneStepOutcome::Live => {}
                    LaneStepOutcome::Finish(reason, matched_stop) => {
                        let lane = active.remove(idx);
                        self.finish_active_lane(lane, reason, matched_stop, intake);
                    }
                    LaneStepOutcome::Fail(err) => {
                        let lane = active.remove(idx);
                        let events = Arc::clone(&lane.job.events);
                        self.recycle_sampler(lane.sampler);
                        lane.job.fail(err);
                        intake.forget_job(&events);
                    }
                }
            }
            return;
        }
    }

    /// Attempt one batched standalone suffix-lookup speculative verification
    /// step (`W = 2..=4`) across all active lanes, supporting mixed `W = 1`
    /// (miss) and `W = 2..=4` (hit) lanes in one GPU forward.
    ///
    /// Returns `true` if a speculative verify step was executed, or `false` if
    /// no lane had a suffix match (so the caller runs normal `W = 1` decode
    /// with zero overhead).
    fn try_step_lookup_verify_lanes(
        &mut self,
        active: &mut Vec<ActiveMiniCpm5Lane>,
        time_debt: &mut TimeDebtController,
        intake: &mut ContinuousIntake<'_>,
    ) -> bool {
        if !self.lookup_speculative_enabled || attribution_active() || active.is_empty() {
            return false;
        }
        if !active.iter().all(|l| {
            l.pending_feed_tokens.is_empty() && l.sampler.can_batch_rows() && !l.job.is_cancelled()
        }) {
            return false;
        }

        let context_limit = self.info.context;
        let max_batch_tokens = self.model.max_batch_tokens();
        let mut lane_proposals: Vec<Vec<u32>> = Vec::with_capacity(active.len());
        let mut lane_tokens: Vec<Vec<u32>> = Vec::with_capacity(active.len());
        let mut any_hit = false;
        let mut total_rows = 0usize;

        for lane in active.iter_mut() {
            let rem_gen = lane.max_new_tokens.saturating_sub(lane.generated_ids.len());
            let rem_ctx = context_limit.saturating_sub(lane.session.seq_len());
            let max_w = rem_gen.min(rem_ctx).min(LOOKUP_MAX_PROPOSALS + 1);
            let thinking_blocked = lane
                .thinking_state
                .as_ref()
                .is_some_and(|tb| tb.has_pending_close());
            let max_prop = if thinking_blocked {
                0
            } else {
                max_w.saturating_sub(1)
            };
            let mut proposals = propose_lookup_tokens(
                lane.lookup_index.poll_ready(),
                lane.next_input_token,
                max_prop,
                true,
            );
            if self.mask_eos_on_ignore_eos
                && lane.job.request.ignore_eos
                && !self.eos_set.is_empty()
            {
                if let Some(pos) = proposals.iter().position(|tok| self.eos_set.contains(tok)) {
                    proposals.truncate(pos);
                }
            }
            if !proposals.is_empty() {
                any_hit = true;
            }
            let mut toks = Vec::with_capacity(1 + proposals.len());
            toks.push(lane.next_input_token);
            toks.extend_from_slice(&proposals);
            total_rows += toks.len();
            lane_proposals.push(proposals);
            lane_tokens.push(toks);
        }

        if !any_hit || total_rows > max_batch_tokens {
            return false;
        }

        // Proactively reclaim KV pool headroom for every verify row across all lanes.
        let needed_pages: usize = active
            .iter()
            .zip(lane_tokens.iter())
            .map(|(l, toks)| l.session.additional_pages_needed(toks.len()))
            .sum();
        if needed_pages > 0 {
            let pool = Arc::clone(self.model.kv_pool());
            self.prefix_cache
                .reclaim_for_pool_headroom(&pool, needed_pages, &[]);
        }

        let old_seq_lens: Vec<usize> = active.iter().map(|l| l.session.seq_len()).collect();
        let steps: Vec<u64> = active
            .iter()
            .map(|l| l.generated_ids.len() as u64)
            .collect();
        let lane_spec_steps: Vec<Vec<SpecDraftStep>> = active
            .iter()
            .zip(lane_proposals.iter())
            .map(|(l, props)| {
                if !l.sampler.params().is_greedy() && !props.is_empty() {
                    lookup_spec_draft_steps(props)
                } else {
                    Vec::new()
                }
            })
            .collect();

        let t0 = Instant::now();
        let forward_res = {
            let mut inputs: Vec<(&mut MiniCpm5Session, &[u32])> = Vec::with_capacity(active.len());
            let mut samplers: Vec<&mut Sampler> = Vec::with_capacity(active.len());
            for (lane, toks) in active.iter_mut().zip(lane_tokens.iter()) {
                inputs.push((&mut lane.session, toks.as_slice()));
                samplers.push(&mut lane.sampler);
            }
            self.model
                .forward_verify_lanes_with(&mut inputs, |enc, logits, row_offsets| {
                    for (idx, sampler) in samplers.iter_mut().enumerate() {
                        let w = lane_tokens[idx].len();
                        if sampler.params().is_greedy() || w == 1 {
                            sampler.encode_draw_rows(
                                enc,
                                logits,
                                row_offsets[idx],
                                w,
                                steps[idx],
                            )?;
                        } else {
                            sampler.encode_spec_reject_rows(
                                enc,
                                logits,
                                row_offsets[idx],
                                &lane_spec_steps[idx],
                                steps[idx],
                            )?;
                        }
                    }
                    Ok(())
                })
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        time_debt.record_decode_round(elapsed_ms);
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
        }

        if let Err(err) = forward_res {
            let msg = err.to_string();
            for lane in active.drain(..) {
                let events = Arc::clone(&lane.job.events);
                self.recycle_sampler(lane.sampler);
                lane.job.fail(GenerationError::Device(msg.clone()));
                intake.forget_job(&events);
            }
            return true;
        }

        let close_inject_tokens = self
            .thinking_boundary
            .as_ref()
            .map(|b| b.close_inject_tokens.clone())
            .unwrap_or_default();

        let mut survivors = Vec::with_capacity(active.len());
        for (idx, mut lane) in active.drain(..).enumerate() {
            lane.short_tail_decode_rounds = lane.short_tail_decode_rounds.saturating_add(1);
            let w = lane_tokens[idx].len();
            let old_len = old_seq_lens[idx];
            let resolved: Result<(Vec<u32>, usize), GenerationError> =
                if lane.sampler.params().is_greedy() || w == 1 {
                    match lane.sampler.read_draw_rows_outcomes(w) {
                        Err(err) => Err(map_minicpm5_gpu_error(err)),
                        Ok(outcomes) => {
                            let mut drawn = Vec::with_capacity(w);
                            let mut err_opt = None;
                            for res in outcomes {
                                match res {
                                    Ok(tok) => drawn.push(tok),
                                    Err(err) => {
                                        err_opt = Some(map_minicpm5_gpu_error(err));
                                        break;
                                    }
                                }
                            }
                            if let Some(err) = err_opt {
                                Err(err)
                            } else if w == 1 {
                                Ok((drawn, 1))
                            } else {
                                Ok(resolve_greedy_verify(&lane_proposals[idx], &drawn))
                            }
                        }
                    }
                } else {
                    match lane
                        .sampler
                        .read_spec_reject_outcomes(&lane_spec_steps[idx])
                    {
                        Err(err) => Err(map_minicpm5_gpu_error(err)),
                        Ok((outcomes, bonus)) => resolve_stochastic_verify(&outcomes, bonus),
                    }
                };

            let (emitted, surviving_rows) = match resolved {
                Ok(pair) => pair,
                Err(err) => {
                    lane.session.truncate(old_len);
                    let events = Arc::clone(&lane.job.events);
                    self.recycle_sampler(lane.sampler);
                    lane.job.fail(err);
                    intake.forget_job(&events);
                    continue;
                }
            };

            let mut finished: Option<(FinishReason, Option<String>)> = None;
            let mut keep_rows = surviving_rows;
            for (emit_idx, &tok) in emitted.iter().enumerate() {
                if let Some((reason, matched_stop)) =
                    self.apply_sampled_token(&mut lane, tok, &close_inject_tokens)
                {
                    keep_rows = (emit_idx + 1).min(surviving_rows);
                    finished = Some((reason, matched_stop));
                    break;
                }
                if !lane.pending_feed_tokens.is_empty() {
                    // Thinking-budget closure queued injected tokens; roll back
                    // any speculative rows after this trigger token.
                    keep_rows = (emit_idx + 1).min(surviving_rows);
                    break;
                }
            }

            lane.session.truncate(old_len + keep_rows);

            if let Some((reason, matched_stop)) = finished {
                self.finish_active_lane(lane, reason, matched_stop, intake);
            } else if lane.session.seq_len() >= context_limit {
                self.finish_active_lane(lane, FinishReason::ContextFull, None, intake);
            } else {
                survivors.push(lane);
            }
        }
        *active = survivors;
        true
    }

    /// Advance all active decoding lanes in ONE batched GPU forward
    /// (`forward_decode_batch` or GPU-sampled single step), sharing all weights
    /// across concurrent lanes.
    fn step_decode_lanes(
        &mut self,
        active: &mut Vec<ActiveMiniCpm5Lane>,
        time_debt: &mut TimeDebtController,
        intake: &mut ContinuousIntake<'_>,
    ) {
        // Drop any cancelled lanes before launching GPU work.
        let mut keep = Vec::with_capacity(active.len());
        for lane in active.drain(..) {
            if lane.job.is_cancelled() {
                self.finish_active_lane(lane, FinishReason::Cancelled, None, intake);
            } else {
                keep.push(lane);
            }
        }
        *active = keep;
        if active.is_empty() {
            return;
        }

        // Proactively reclaim KV pool headroom for 1 new token per active lane.
        let needed_pages: usize = active
            .iter()
            .map(|l| l.session.additional_pages_needed(1))
            .sum();
        if needed_pages > 0 {
            let pool = Arc::clone(self.model.kv_pool());
            self.prefix_cache
                .reclaim_for_pool_headroom(&pool, needed_pages, &[]);
        }

        let use_gpu_sampler = !attribution_active()
            && self.model.is_fully_promoted_resident()
            && active
                .iter()
                .all(|l| l.pending_feed_tokens.is_empty() && l.sampler.can_batch_rows());

        let t0 = Instant::now();
        let sampled_gpu: Option<Result<Vec<u32>, GenerationError>> = if use_gpu_sampler {
            let num_lanes = active.len();
            let steps: Vec<u64> = active
                .iter()
                .map(|l| l.generated_ids.len() as u64)
                .collect();
            let res = {
                let mut inputs: Vec<(&mut MiniCpm5Session, u32)> = Vec::with_capacity(num_lanes);
                let mut samplers: Vec<&mut Sampler> = Vec::with_capacity(num_lanes);
                for lane in active.iter_mut() {
                    inputs.push((&mut lane.session, lane.next_input_token));
                    samplers.push(&mut lane.sampler);
                }
                self.model
                    .forward_lanes_slot_deferred(&mut inputs, 0, |enc, logits| {
                        for (row, sampler) in samplers.iter_mut().enumerate() {
                            sampler.encode_row_to_slot(enc, logits, row, steps[row], 0)?;
                        }
                        Ok(())
                    })
                    .and_then(|deferred| {
                        let mut sessions: Vec<&mut MiniCpm5Session> =
                            active.iter_mut().map(|l| &mut l.session).collect();
                        self.model.finish_deferred_lanes(deferred, &mut sessions)
                    })
            };
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            time_debt.record_decode_round(elapsed_ms);
            #[cfg(test)]
            {
                self.decode_forward_count += 1;
            }
            Some(match res {
                Ok(()) => active
                    .iter()
                    .map(|l| l.sampler.chosen_at(0).map_err(map_minicpm5_gpu_error))
                    .collect(),
                Err(err) => Err(GenerationError::Device(err.to_string())),
            })
        } else {
            None
        };

        let close_inject_tokens = self
            .thinking_boundary
            .as_ref()
            .map(|b| b.close_inject_tokens.clone())
            .unwrap_or_default();

        if let Some(gpu_res) = sampled_gpu {
            let tokens = match gpu_res {
                Ok(v) => v,
                Err(err) => {
                    let msg = err.to_string();
                    for lane in active.drain(..) {
                        let events = Arc::clone(&lane.job.events);
                        self.recycle_sampler(lane.sampler);
                        lane.job.fail(GenerationError::Device(msg.clone()));
                        intake.forget_job(&events);
                    }
                    return;
                }
            };
            let mut survivors = Vec::with_capacity(active.len());
            for (mut lane, next_tok) in active.drain(..).zip(tokens) {
                lane.short_tail_decode_rounds = lane.short_tail_decode_rounds.saturating_add(1);
                if let Some((reason, matched_stop)) =
                    self.apply_sampled_token(&mut lane, next_tok, &close_inject_tokens)
                {
                    self.finish_active_lane(lane, reason, matched_stop, intake);
                } else {
                    survivors.push(lane);
                }
            }
            *active = survivors;
            return;
        }

        let batch_res = {
            let mut inputs: Vec<(&mut MiniCpm5Session, u32)> = active
                .iter_mut()
                .map(|l| (&mut l.session, l.next_input_token))
                .collect();
            self.model.forward_decode_batch(&mut inputs)
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        time_debt.record_decode_round(elapsed_ms);
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
        }

        let flat_logits = match batch_res {
            Ok(v) => v,
            Err(err) => {
                let msg = err.to_string();
                for lane in active.drain(..) {
                    let events = Arc::clone(&lane.job.events);
                    self.recycle_sampler(lane.sampler);
                    lane.job.fail(GenerationError::Device(msg.clone()));
                    intake.forget_job(&events);
                }
                return;
            }
        };

        let vocab = self.info.vocab_size;
        let mut survivors = Vec::with_capacity(active.len());
        for (idx, mut lane) in active.drain(..).enumerate() {
            lane.short_tail_decode_rounds = lane.short_tail_decode_rounds.saturating_add(1);

            // If this lane still has queued injected tokens (e.g. from thinking
            // budget closure), advance through them before sampling fresh logits.
            if let Some(next_injected) = lane.pending_feed_tokens.pop_front() {
                lane.next_input_token = next_injected;
                survivors.push(lane);
                continue;
            }

            let mut row_logits = flat_logits[idx * vocab..(idx + 1) * vocab].to_vec();
            let next_tok = match sample_next_token(
                &mut row_logits,
                lane.resolution.params,
                &lane.resolution.banned_tokens,
                &lane.history,
                &mut lane.rng_state,
            ) {
                Ok(tok) => tok,
                Err(err) => {
                    let events = Arc::clone(&lane.job.events);
                    self.recycle_sampler(lane.sampler);
                    lane.job.fail(err);
                    intake.forget_job(&events);
                    continue;
                }
            };

            if let Some((reason, matched_stop)) =
                self.apply_sampled_token(&mut lane, next_tok, &close_inject_tokens)
            {
                self.finish_active_lane(lane, reason, matched_stop, intake);
            } else {
                survivors.push(lane);
            }
        }
        *active = survivors;
    }

    fn finish_active_lane(
        &mut self,
        mut lane: ActiveMiniCpm5Lane,
        finish_reason: FinishReason,
        matched_stop: Option<String>,
        intake: &mut ContinuousIntake<'_>,
    ) {
        let events = Arc::clone(&lane.job.events);
        lane.streamer.flush(&lane.job, finish_reason);

        // Cache full KV pages accumulated over prompt + generated response so
        // subsequent multi-turn requests reuse the entire completed turn!
        let captured = lane.session.capture_full_pages();
        if captured.token_count > lane.cached_tokens && lane.history.len() >= captured.token_count {
            self.prefix_cache.store_checkpoint(
                &lane.history,
                &captured,
                MiniCpm5PrefixEntryKind::Ordinary,
                ColdPersistMode::Immediate,
            );
        }
        lane.session.reset();
        self.recycle_sampler(lane.sampler);

        let outcome = Outcome::new(
            finish_reason,
            lane.prompt_tokens.len(),
            lane.generated_ids.len(),
            matched_stop,
        )
        .with_cache_usage(lane.cached_tokens, lane.cache_creation_tokens);
        #[cfg(feature = "acceptance")]
        let outcome = outcome.with_token_ids(lane.generated_ids);
        lane.job.finish(outcome);
        intake.forget_job(&events);
        self.maybe_save_expert_hotset(false);
    }

    fn maybe_save_expert_hotset(&mut self, force_shutdown: bool) {
        let routed_tokens = self.model.expert_hotset_routed_tokens();
        let model = &self.model;
        maybe_save_hotset(
            &mut self.expert_hotset,
            "minicpm5_moe",
            routed_tokens,
            force_shutdown,
            |digest, min_tokens| model.export_expert_hotset(digest, min_tokens),
        );
    }
}

fn lower_message(msg: &Message) -> Result<MiniCpm5ChatMessage, GenerationError> {
    let mut text = String::new();
    for part in msg.content.parts() {
        match part {
            ContentPart::Text(t) => text.push_str(t.as_str()),
            ContentPart::Visual(_) => {
                return Err(GenerationError::Unsupported(
                    "minicpm5_moe is a text-only model and does not support visual inputs".into(),
                ));
            }
        }
    }
    let role = match msg.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let tool_calls = if msg.tool_calls.is_empty() {
        None
    } else {
        let mut list = Vec::with_capacity(msg.tool_calls.len());
        for tc in &msg.tool_calls {
            list.push(json!({
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": tc.arguments,
                }
            }));
        }
        Some(list)
    };
    Ok(MiniCpm5ChatMessage {
        role: role.to_string(),
        content: text,
        reasoning_content: msg.reasoning_content.clone(),
        tool_calls,
    })
}

impl Resident for MiniCpm5Resident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn planned_uma_bytes(&self) -> Option<u64> {
        Some(self.planned_uma_bytes)
    }

    fn is_lpm_enabled(&self) -> bool {
        self.prefix_cache.enabled
    }

    fn prefix_affinity(&self, request: &GenerationRequest) -> PrefixAffinity {
        if !self.prefix_cache.enabled {
            return PrefixAffinity::default();
        }
        let fp = fingerprint_request_prompt(request);
        let compute_affinity = |tokens: &[u32]| -> PrefixAffinity {
            let matched = self.prefix_cache.probe_match_len(tokens);
            let page_size = self.model.kv_layout().page_size;
            let prefix_hash = if tokens.len() >= page_size {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                tokens[..page_size].hash(&mut hasher);
                hasher.finish()
            } else {
                0
            };
            PrefixAffinity {
                matched_tokens: matched,
                prefix_hash,
            }
        };
        {
            let guard = self
                .prompt_token_cache
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if let Some((_, cached)) = guard.iter().find(|(k, _)| *k == fp) {
                return compute_affinity(cached);
            }
        }
        let Ok(rendered) = self.render_request(request) else {
            return PrefixAffinity::default();
        };
        let Ok(tokens) = self.tokenizer.encode(&rendered) else {
            return PrefixAffinity::default();
        };
        let affinity = compute_affinity(&tokens);
        let mut guard = self
            .prompt_token_cache
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !guard.iter().any(|(k, _)| *k == fp) {
            if guard.len() >= PROMPT_TOKEN_CACHE_CAPACITY {
                guard.pop_front();
            }
            guard.push_back((fp, tokens));
        }
        affinity
    }

    fn on_memory_pressure(&mut self) {
        self.prefix_cache.poll_cold(cold_unix_ms());
        self.prefix_cache.drain_deferred_cold_persists();
        let Some(action) = self.memory_guard.enforce(None) else {
            return;
        };
        match action {
            ShedAction::TrimWarn(_) => {
                let _ = self.prefix_cache.evict_warn_bytes(WARN_MAX_SHED_BYTES);
            }
            ShedAction::ClearCritical(_) => {
                self.prefix_cache.clear_critical();
            }
        }
    }

    fn run(&mut self, job: Job) {
        let mut intake = ContinuousIntake::empty();
        self.run_continuous(vec![job], &mut intake);
    }

    fn run_group(&mut self, jobs: Vec<Job>) {
        let mut intake = ContinuousIntake::empty();
        self.run_continuous(jobs, &mut intake);
    }

    fn run_continuous(&mut self, first_batch: Vec<Job>, intake: &mut ContinuousIntake<'_>) {
        let max_concurrency = self
            .info
            .max_concurrency
            .clamp(1, self.model.max_lanes().max(1));
        let mut prefilling: VecDeque<PrefillSlot> = VecDeque::new();
        let mut active: Vec<ActiveMiniCpm5Lane> = Vec::with_capacity(max_concurrency);
        let mut time_debt = TimeDebtController::default();

        for job in first_batch {
            let events = Arc::clone(&job.events);
            match self.admit_job(job, false) {
                Some(slot) => prefilling.push_back(slot),
                None => intake.forget_job(&events),
            }
        }

        while !prefilling.is_empty() || !active.is_empty() {
            self.on_memory_pressure();
            self.poll_pending_cold_slots(&mut prefilling, intake);

            let occupied = prefilling.len() + active.len();
            if occupied < max_concurrency {
                let newly_admitted = intake.try_admit(self, max_concurrency - occupied);
                let has_active = !active.is_empty();
                for job in newly_admitted {
                    let events = Arc::clone(&job.events);
                    match self.admit_job(job, has_active) {
                        Some(slot) => prefilling.push_back(slot),
                        None => intake.forget_job(&events),
                    }
                }
            }

            time_debt.drop_if_uncontended(!active.is_empty());

            let has_running_prefill = prefilling
                .iter()
                .any(|s| matches!(s, PrefillSlot::Running(_)));

            if has_running_prefill
                && !should_hold_prefill_for_decode(&active, &prefilling, &time_debt)
                && !self.try_step_prefill_batch(
                    &mut prefilling,
                    &mut active,
                    &mut time_debt,
                    intake,
                )
            {
                self.step_one_prefill(&mut prefilling, &mut active, &mut time_debt, intake);
            }

            if !active.is_empty() {
                if self.try_step_lookup_verify_lanes(&mut active, &mut time_debt, intake) {
                    // Verified W=2..4 suffix-lookup proposals in one batched GPU forward.
                } else if self.can_run_lookahead_decode(&active, &prefilling) {
                    self.run_lookahead_decode_lanes(
                        &mut active,
                        &mut prefilling,
                        &mut time_debt,
                        intake,
                        max_concurrency,
                    );
                } else {
                    self.step_decode_lanes(&mut active, &mut time_debt, intake);
                }
            } else if !has_running_prefill && !prefilling.is_empty() {
                // Only async ColdTier adoptions are pending: yield briefly before re-polling.
                std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
            }
        }

        self.prefix_cache.drain_deferred_cold_persists();
        self.prefix_cache.poll_cold(cold_unix_ms());
    }

    #[cfg(test)]
    fn decode_forwards(&self) -> usize {
        self.decode_forward_count
    }

    #[cfg(test)]
    fn kv_used_pages(&self) -> usize {
        self.model.kv_pool().used_pages()
    }
}

/// Query `index` for `1..=max_proposals` suffix-matched continuation tokens
/// gated on `match_tokens >= LOOKUP_MIN_MATCH_TOKENS` (`4`).
fn propose_lookup_tokens(
    index: &LookupIndex,
    anchor: u32,
    max_proposals: usize,
    enabled: bool,
) -> Vec<u32> {
    if !enabled || max_proposals == 0 || index.len() < LOOKUP_MIN_MATCH_TOKENS {
        return Vec::new();
    }
    let matched = if index.tokens().last() == Some(&anchor) {
        index.longest_suffix_match(max_proposals)
    } else {
        index.longest_suffix_match_with_anchor(anchor, max_proposals)
    };
    match matched {
        Some(m) if m.match_tokens >= LOOKUP_MIN_MATCH_TOKENS => m.proposals,
        _ => Vec::new(),
    }
}

/// Convert deterministic lookup proposals into point-mass [`SpecDraftStep`]s
/// (`q(x_i) = 1` at `draft_token`, `0` elsewhere) for 100% lossless Leviathan
/// GPU rejection sampling (`u < p(x_i)` accept, residual `p(x)/(1 - p(x_i))`
/// for `x != x_i` on reject).
fn lookup_spec_draft_steps(proposals: &[u32]) -> Vec<SpecDraftStep> {
    proposals
        .iter()
        .map(|&tok| SpecDraftStep {
            draft_token: tok,
            draft_prob: 1.0,
            cand_ids: vec![tok],
            cand_probs: vec![1.0],
        })
        .collect()
}

/// Resolve greedy verification over `proposals` (len `k`) and target argmax
/// draws `drawn` (len `k + 1`), returning `(emitted_tokens, surviving_kv_rows)`.
fn resolve_greedy_verify(proposals: &[u32], drawn: &[u32]) -> (Vec<u32>, usize) {
    debug_assert_eq!(drawn.len(), proposals.len() + 1);
    let mut emitted = Vec::with_capacity(drawn.len());
    for (idx, &prop) in proposals.iter().enumerate() {
        let target_tok = drawn[idx];
        emitted.push(target_tok);
        if target_tok != prop {
            return (emitted, idx + 1);
        }
    }
    emitted.push(drawn[proposals.len()]);
    (emitted, proposals.len() + 1)
}

/// Resolve lossless stochastic verification outcomes from
/// [`Sampler::read_spec_reject_outcomes`], returning
/// `(emitted_tokens, surviving_kv_rows)`.
fn resolve_stochastic_verify(
    outcomes: &[SpecRowOutcome],
    bonus: Result<u32, GpuError>,
) -> Result<(Vec<u32>, usize), GenerationError> {
    let mut emitted = Vec::with_capacity(outcomes.len() + 1);
    for (idx, &outcome) in outcomes.iter().enumerate() {
        match outcome {
            SpecRowOutcome::Accepted(tok) => emitted.push(tok),
            SpecRowOutcome::Rejected(res_tok) => {
                emitted.push(res_tok);
                return Ok((emitted, idx + 1));
            }
            SpecRowOutcome::NoCandidates => return Err(GenerationError::NoCandidates),
        }
    }
    let bonus_tok = bonus.map_err(map_minicpm5_gpu_error)?;
    emitted.push(bonus_tok);
    Ok((emitted, outcomes.len() + 1))
}

fn valid_utf8_prefix_len(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(err) => err.valid_up_to(),
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<(usize, String)> {
    let mut best: Option<(usize, String)> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(stop.as_str()) {
            let replace = match &best {
                None => true,
                Some((best_pos, _)) => pos < *best_pos,
            };
            if replace {
                best = Some((pos, stop.clone()));
            }
        }
    }
    best
}

fn next_f32_unit(state: &mut u64) -> f32 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let u = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as u32;
    (u as f32) / ((1u32 << 24) as f32)
}

fn sample_next_token(
    logits: &mut [f32],
    params: SamplingParams,
    banned: &[u32],
    history: &[u32],
    rng_state: &mut u64,
) -> Result<u32, GenerationError> {
    for &tok in banned {
        if let Some(slot) = logits.get_mut(tok as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }

    if (params.repetition_penalty - 1.0).abs() > 1e-6
        || params.presence_penalty.abs() > 1e-6
        || params.frequency_penalty.abs() > 1e-6
    {
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &tok in history {
            *counts.entry(tok).or_insert(0) += 1;
        }
        for (tok, count) in counts {
            if let Some(slot) = logits.get_mut(tok as usize) {
                if slot.is_finite() {
                    if (params.repetition_penalty - 1.0).abs() > 1e-6 {
                        if *slot > 0.0 {
                            *slot /= params.repetition_penalty;
                        } else {
                            *slot *= params.repetition_penalty;
                        }
                    }
                    *slot -= params.presence_penalty;
                    *slot -= params.frequency_penalty * (count as f32);
                }
            }
        }
    }

    // Greedy fast path (`temperature <= 0`).
    if params.temperature <= 0.0 {
        let mut best_idx = None;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if val.is_finite() && val > best_val {
                best_val = val;
                best_idx = Some(idx as u32);
            }
        }
        return best_idx.ok_or(GenerationError::NoCandidates);
    }

    let inv_temp = 1.0 / params.temperature;
    let mut candidates: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.is_finite().then_some((i as u32, v * inv_temp)))
        .collect();
    if candidates.is_empty() {
        return Err(GenerationError::NoCandidates);
    }

    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if params.top_k > 0 && (params.top_k as usize) < candidates.len() {
        candidates.truncate(params.top_k as usize);
    }

    let max_logit = candidates[0].1;
    let mut probs: Vec<(u32, f32)> = candidates
        .into_iter()
        .map(|(id, l)| (id, (l - max_logit).exp()))
        .collect();
    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    if total <= 0.0 || !total.is_finite() {
        return Ok(probs[0].0);
    }
    for (_, p) in &mut probs {
        *p /= total;
    }

    if params.min_p > 0.0 {
        let threshold = probs[0].1 * params.min_p;
        probs.retain(|(_, p)| *p >= threshold);
        if probs.is_empty() {
            return Err(GenerationError::NoCandidates);
        }
    }

    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cumulative = 0.0f32;
        let mut keep = 0usize;
        for (_, p) in &probs {
            cumulative += *p;
            keep += 1;
            if cumulative >= params.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }

    let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let mut r = next_f32_unit(rng_state) * renorm;
    for &(id, p) in &probs {
        if r <= p {
            return Ok(id);
        }
        r -= p;
    }
    Ok(probs.last().expect("non-empty candidates").0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn test_prefix_cfg(hot_bytes: u64, cold_dir: Option<PathBuf>) -> PrefixCacheConfig {
        PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            admission_total_bytes: hot_bytes * 4,
            admission_session_bytes: hot_bytes * 4,
            salt: "minicpm5-test".to_string(),
            cold_dir,
            cold_disk_quota: None,
        }
    }

    fn wait_for_cold_persist(cache: &mut MiniCpm5PrefixCache) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            cache.poll_cold(cold_unix_ms());
            let done = cache
                .cold
                .as_ref()
                .is_some_and(|c| c.in_flight_writes.is_empty() && c.tier.counters().persisted > 0);
            if done {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for MiniCPM5 ColdTier persist");
    }

    #[test]
    fn detects_minicpm5_config_directory() {
        let dir =
            std::env::temp_dir().join(format!("genie-minicpm5-detect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!is_minicpm5_directory(&dir));

        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"minicpm5_moe","architectures":["MiniCPM5MoEForCausalLM"]}"#,
        )
        .unwrap();
        assert!(is_minicpm5_directory(&dir));

        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen3_5","architectures":["Qwen3_5ForCausalLM"]}"#,
        )
        .unwrap();
        assert!(!is_minicpm5_directory(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn minicpm5_thinking_boundary_tracks_budget_and_force_closes() {
        let boundary =
            ThinkingBoundary::from_minicpm5(Some(8), Some(9), vec![100, 9, 100]).unwrap();
        let mut state = ThinkingBudgetState::new(boundary, 2, true);
        assert_eq!(state.observe_token(42), ThinkingStepOutcome::Continue);
        assert_eq!(state.observe_token(43), ThinkingStepOutcome::TriggerClose);
    }

    #[test]
    fn srpt_and_short_tail_hold_policies_match_spec() {
        // Bounded-overtake SRPT prefers shorter remaining prefill unless an older
        // slot hit MAX_PREFILL_OVERTAKES.
        let entries = [
            SrptPrefillEntry {
                slot_index: 0,
                remaining_rows: 2048,
                submit_order: 1,
                overtaken: 0,
            },
            SrptPrefillEntry {
                slot_index: 1,
                remaining_rows: 128,
                submit_order: 2,
                overtaken: 0,
            },
        ];
        assert_eq!(
            select_srpt_prefill_slot(&entries, MAX_PREFILL_OVERTAKES),
            Some(1)
        );
        let overdue = [
            SrptPrefillEntry {
                slot_index: 0,
                remaining_rows: 2048,
                submit_order: 1,
                overtaken: MAX_PREFILL_OVERTAKES,
            },
            SrptPrefillEntry {
                slot_index: 1,
                remaining_rows: 128,
                submit_order: 2,
                overtaken: 0,
            },
        ];
        assert_eq!(
            select_srpt_prefill_slot(&overdue, MAX_PREFILL_OVERTAKES),
            Some(0)
        );

        // Short-tail decode protection expires at SHORT_TAIL_DECODE_MAX_ROUNDS.
        assert!(is_short_tail_protected_lane(1, 0));
        assert!(is_short_tail_protected_lane(
            12,
            SHORT_TAIL_DECODE_MAX_ROUNDS - 1
        ));
        assert!(!is_short_tail_protected_lane(
            12,
            SHORT_TAIL_DECODE_MAX_ROUNDS
        ));
    }

    #[test]
    fn prefix_cache_preserves_reverse_attached_checkpoints_and_spills_cold() {
        let cold_dir = std::env::temp_dir().join(format!(
            "genie-minicpm5-cold-unit-{}-{}",
            std::process::id(),
            cold_unix_ms()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);

        let page_bytes = 256usize;
        // Depth must reach ColdTier MIN_RESTORE_TOKENS (2048 = 64 pages * 32).
        let depth_a = 2048usize;
        let pages_a_cnt = depth_a / 32;
        let session_bytes = (pages_a_cnt * page_bytes) as u64;
        // Budget fits ~1.25 sessions so storing Session B must spill Session A (2048 tokens)
        // to ColdTier and evict both its leaf and its 1024-token intermediate checkpoint from RAM.
        let hot_bytes = session_bytes + session_bytes / 4;

        let mut cfg = test_prefix_cfg(hot_bytes, Some(cold_dir.clone()));
        cfg.cold_disk_quota = Some(16 * 1024 * 1024);

        let mut cache = MiniCpm5PrefixCache::new(
            &cfg,
            KvFormat::Bf16,
            "minicpm5_moe/2L".into(),
            "weights-a".into(),
            1,
        )
        .unwrap();
        cache.open_cold(&cfg, None, false).unwrap();

        // 1. Store Session A (2048 tokens) with distinct per-page byte signatures.
        let tokens_a: Vec<u32> = (0..depth_a as u32).map(|i| i + 10).collect();
        let pages_a: Vec<Vec<u8>> = (0..pages_a_cnt)
            .map(|p| vec![((p * 7 + 1) & 0xFF) as u8; page_bytes])
            .collect();
        cache.store_synthetic_pages(
            &tokens_a,
            &pages_a,
            MiniCpm5PrefixEntryKind::Ordinary,
            ColdPersistMode::Skip,
        );
        assert_eq!(
            cache.probe_match_len(&[&tokens_a[..], &[9999]].concat()),
            depth_a
        );

        // 2. Reverse-attach a shallower intermediate checkpoint on Session A (depth 1024)
        //    under tight headroom: `reclaim_hot_headroom` MUST preserve the deeper 2048 leaf!
        cache.store_synthetic_pages(
            &tokens_a[..1024],
            &pages_a[..32],
            MiniCpm5PrefixEntryKind::Checkpoint,
            ColdPersistMode::Skip,
        );
        assert_eq!(
            cache.probe_match_len(&[&tokens_a[..], &[9999]].concat()),
            depth_a,
            "reverse-attached checkpoint must not evict deeper active leaf"
        );

        // 3. Store unrelated Session B (2048 tokens) exceeding hot_bytes -> must spill
        //    Session A to ColdTier BEFORE evicting it from hot RAM!
        let tokens_b: Vec<u32> = (0..depth_a as u32).map(|i| i + 50_000).collect();
        let pages_b: Vec<Vec<u8>> = (0..pages_a_cnt)
            .map(|p| vec![((p * 11 + 3) & 0xFF) as u8; page_bytes])
            .collect();
        cache.store_synthetic_pages(
            &tokens_b,
            &pages_b,
            MiniCpm5PrefixEntryKind::Ordinary,
            ColdPersistMode::Immediate,
        );
        wait_for_cold_persist(&mut cache);
        assert_eq!(
            cache.probe_match_len(&[&tokens_a[..], &[9999]].concat()),
            0,
            "Session A should be evicted from hot RAM after spilling to ColdTier"
        );
        assert_eq!(
            cache.probe_match_len(&[&tokens_b[..], &[9999]].concat()),
            depth_a,
            "Session B should stay hot in RAM"
        );
        // 3b. Storing an entry larger than `hot_bytes` must NOT destructively
        //     evict hot Session B, while still persisting the oversized entry to ColdTier.
        let depth_big = depth_a * 2;
        let tokens_big: Vec<u32> = (0..depth_big as u32).map(|i| i + 90_000).collect();
        let pages_big: Vec<Vec<u8>> = (0..pages_a_cnt * 2)
            .map(|p| vec![((p * 13 + 5) & 0xFF) as u8; page_bytes])
            .collect();
        cache.store_synthetic_pages(
            &tokens_big,
            &pages_big,
            MiniCpm5PrefixEntryKind::Ordinary,
            ColdPersistMode::Immediate,
        );
        assert_eq!(
            cache.probe_match_len(&[&tokens_b[..], &[9999]].concat()),
            depth_a,
            "oversized entry exceeding hot_bytes must not destructively evict hot Session B"
        );
        wait_for_cold_persist(&mut cache);
        cache.shutdown_cold();
        drop(cache);

        // 4. Reopen a brand-new cache with empty RAM against the same ColdTier dir and
        //    verify Session A is discoverable and restores exact page bytes from SSD!
        let mut reopened = MiniCpm5PrefixCache::new(
            &cfg,
            KvFormat::Bf16,
            "minicpm5_moe/2L".into(),
            "weights-a".into(),
            2,
        )
        .unwrap();
        reopened.open_cold(&cfg, None, false).unwrap();
        let query_a: Vec<u32> = [&tokens_a[..], &[9999]].concat();
        assert_eq!(reopened.probe_match_len(&query_a), 0);
        assert!(
            reopened.cold_deeper_timeout(&query_a, 0).is_some(),
            "reopened ColdTier must report spilled Session A record"
        );

        let cold_ns_a = reopened.cold_namespace(&tokens_a);
        let req_id = {
            let state = reopened.cold.as_mut().unwrap();
            reopened
                .inner
                .adopt_cold(&mut state.tier, &cold_ns_a, &tokens_a, cold_unix_ms())
                .expect("issue cold adopt")
        };
        reopened.cold.as_mut().unwrap().outstanding = Some(req_id);
        let deadline = Instant::now() + Duration::from_secs(5);
        let restored = loop {
            reopened.poll_cold(cold_unix_ms());
            if let Some(r) = reopened.cold.as_mut().unwrap().ready.take() {
                break r;
            }
            assert!(Instant::now() < deadline, "timed out adopting Session A");
            std::thread::sleep(Duration::from_millis(2));
        };
        assert_eq!(restored.depth(), depth_a);
        assert_eq!(restored.pages().len(), pages_a_cnt);
        for (idx, (got, exp)) in restored.pages().iter().zip(pages_a.iter()).enumerate() {
            assert_eq!(
                got.as_bytes(),
                exp.as_slice(),
                "ColdTier page {idx} byte mismatch"
            );
        }

        reopened.shutdown_cold();
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn shared_trunk_sessions_diverging_beyond_cap_keep_independent_protection() {
        let page_bytes = 64usize;
        let trunk_len = 16_384usize; // 512 pages
        let tail_len = 3_072usize; // 96 pages (> 2048 divergence cap)
        let primer_len = 16_384usize; // 512 pages
        let grow_len = 2_048usize; // 64 pages
                                   // Budget holds primer (512) + trunk (512) + s1_tail (96) + s2_tail (96) = 1216 pages,
                                   // NOT + grow (1280 pages), so adding grow must evict the older unrelated primer,
                                   // NOT Session 2!
        let hot_bytes = (1240 * page_bytes) as u64;
        let cfg = test_prefix_cfg(hot_bytes, None);
        let mut cache = MiniCpm5PrefixCache::new(
            &cfg,
            KvFormat::Bf16,
            "minicpm5_moe/2L".into(),
            "weights-branch".into(),
            2,
        )
        .unwrap();

        let make_pages = |n: usize, fill: u8| vec![vec![fill; page_bytes]; n];
        let primer: Vec<u32> = (0..primer_len as u32).map(|i| 100_000 + i).collect();
        cache.store_synthetic_pages(
            &primer,
            &make_pages(primer_len / 32, 1),
            MiniCpm5PrefixEntryKind::Ordinary,
            ColdPersistMode::Skip,
        );

        let trunk: Vec<u32> = (0..trunk_len as u32).map(|i| 200_000 + i).collect();
        let mut s1 = trunk.clone();
        s1.extend((0..tail_len as u32).map(|i| 300_000 + i));
        cache.store_synthetic_pages(
            &s1,
            &make_pages(s1.len() / 32, 2),
            MiniCpm5PrefixEntryKind::Ordinary,
            ColdPersistMode::Skip,
        );

        let mut s2 = trunk.clone();
        s2.extend((0..tail_len as u32).map(|i| 400_000 + i));
        cache.store_synthetic_pages(
            &s2,
            &make_pages(s2.len() / 32, 3),
            MiniCpm5PrefixEntryKind::Ordinary,
            ColdPersistMode::Skip,
        );

        // Grow Session 1 past hot_bytes -> must evict primer while keeping BOTH s1_grow and s2!
        let mut s1_grow = s1.clone();
        s1_grow.extend((0..grow_len as u32).map(|i| 500_000 + i));
        cache.store_synthetic_pages(
            &s1_grow,
            &make_pages(s1_grow.len() / 32, 4),
            MiniCpm5PrefixEntryKind::Ordinary,
            ColdPersistMode::Skip,
        );

        assert_eq!(
            cache.probe_match_len(&[&primer[..], &[1]].concat()),
            0,
            "older unrelated primer must be evicted first"
        );
        assert_eq!(
            cache.probe_match_len(&[&s2[..], &[1]].concat()),
            s2.len(),
            "Session 2 diverging >2048 tokens from shared trunk must stay protected"
        );
        assert_eq!(
            cache.probe_match_len(&[&s1_grow[..], &[1]].concat()),
            s1_grow.len(),
            "grown Session 1 must stay hot"
        );
    }

    #[test]
    fn diverging_turn_skips_cold_self_stall_while_extending_turn_adopts() {
        let cold_dir = std::env::temp_dir().join(format!(
            "genie-minicpm5-cold-self-stall-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);
        let page_bytes = 64usize;
        let cfg = test_prefix_cfg(1024 * 1024, Some(cold_dir.clone()));
        let mut cache = MiniCpm5PrefixCache::new(
            &cfg,
            KvFormat::Bf16,
            "minicpm5_moe/2L".into(),
            "weights-self-stall".into(),
            2,
        )
        .unwrap();
        cache.open_cold(&cfg, None, false).unwrap();

        // Turn N: 4096 tokens (128 pages of 32 tokens) persisted to ColdTier.
        let shared_len = 2560usize;
        let turn_n_len = 4096usize;
        let mut turn_n: Vec<u32> = (0..shared_len as u32).map(|i| 10_000 + i).collect();
        turn_n.extend((0..(turn_n_len - shared_len) as u32).map(|i| 20_000 + i));
        let pages_n = vec![vec![7u8; page_bytes]; turn_n_len / 32];
        cache.store_synthetic_pages(
            &turn_n,
            &pages_n,
            MiniCpm5PrefixEntryKind::Ordinary,
            ColdPersistMode::Immediate,
        );

        // Diverging Turn N+1 shares the first 2560 tokens (same cold bucket as
        // Turn N since bucket_tokens = 2048), diverges at token 2560, and has
        // total prompt length 4608 (> turn_n_len).
        let mut diverging = turn_n[..shared_len].to_vec();
        diverging.extend((0..2048u32).map(|i| 90_000 + i));
        assert!(
            cache.cold_deeper_timeout(&diverging, shared_len).is_none(),
            "diverging turn must never stall waiting on a sibling turn's cold write"
        );

        // Extending Turn N+1 matches all 4096 tokens of Turn N; with a shallower
        // hot hit (e.g. 2560), it must still see the deeper cold candidate.
        let mut extending = turn_n.clone();
        extending.extend((0..512u32).map(|i| 50_000 + i));
        assert!(
            cache.cold_deeper_timeout(&extending, shared_len).is_some(),
            "genuinely extending turn must still adopt deeper cold checkpoint"
        );

        // Wait for the async cold write to finish persisting and re-verify both!
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            cache.poll_cold(cold_unix_ms());
            if cache
                .cold
                .as_ref()
                .is_some_and(|c| c.in_flight_writes.is_empty() && !c.persisted.is_empty())
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            cache.cold_deeper_timeout(&diverging, shared_len).is_none(),
            "diverging turn must also skip persisted sibling record in ColdTier"
        );
        assert!(
            cache.cold_deeper_timeout(&extending, shared_len).is_some(),
            "extending turn must still adopt persisted deeper cold checkpoint"
        );

        cache.shutdown_cold();
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn lookup_speculation_gating_respects_min_match_len_and_disable_flag() {
        // 3-token match (< LOOKUP_MIN_MATCH_TOKENS = 4) must NOT trigger.
        let short_idx = LookupIndex::from_tokens(&[10, 20, 30, 99, 100, 101, 10, 20, 30]);
        assert!(
            propose_lookup_tokens(&short_idx, 30, LOOKUP_MAX_PROPOSALS, true).is_empty(),
            "3-token suffix match must not trigger speculation"
        );

        // 4-token match (>= 4) proposes up to 3 continuation tokens (W = 4).
        let hit_idx =
            LookupIndex::from_tokens(&[10, 20, 30, 40, 100, 101, 102, 103, 10, 20, 30, 40]);
        let props = propose_lookup_tokens(&hit_idx, 40, LOOKUP_MAX_PROPOSALS, true);
        assert_eq!(props, vec![100, 101, 102]);

        // `--no-speculative` (`enabled = false`) disables proposals cleanly.
        assert!(
            propose_lookup_tokens(&hit_idx, 40, LOOKUP_MAX_PROPOSALS, false).is_empty(),
            "disabled lookup speculation must emit zero proposals"
        );

        // External anchor (anchor not yet pushed into index) also works cleanly.
        let ext_idx = LookupIndex::from_tokens(&[10, 20, 30, 40, 200, 201, 10, 20, 30]);
        assert_eq!(
            propose_lookup_tokens(&ext_idx, 40, LOOKUP_MAX_PROPOSALS, true),
            vec![200, 201, 10]
        );
    }

    #[test]
    fn lookup_greedy_verify_accept_partial_reject_and_page_rollback_math() {
        let proposals = [100u32, 101, 102];
        let page_size = 32usize;
        let old_len = 31usize; // 1 page; adding 4 rows allocates a 2nd page (35 tokens).

        // 1. Accept all 3 proposals + bonus token 103 -> 4 emitted, 4 surviving rows (2 pages).
        let (emitted, surviving) = resolve_greedy_verify(&proposals, &[100, 101, 102, 103]);
        assert_eq!(emitted, vec![100, 101, 102, 103]);
        assert_eq!(surviving, 4);
        assert_eq!((old_len + surviving).div_ceil(page_size), 2);

        // 2. Partial accept (proposal 0 matches, proposal 1 mismatches -> 555) -> 2 emitted, 2 surviving rows.
        let (emitted, surviving) = resolve_greedy_verify(&proposals, &[100, 555, 102, 103]);
        assert_eq!(emitted, vec![100, 555]);
        assert_eq!(surviving, 2);
        assert_eq!((old_len + surviving).div_ceil(page_size), 2);

        // 3. Reject first proposal (0 mismatches -> 777) -> 1 emitted, 1 surviving row ->
        //    truncating back to old_len + 1 = 32 releases the extra trailing page!
        let (emitted, surviving) = resolve_greedy_verify(&proposals, &[777, 101, 102, 103]);
        assert_eq!(emitted, vec![777]);
        assert_eq!(surviving, 1);
        assert_eq!((old_len + surviving).div_ceil(page_size), 1);
    }

    #[test]
    fn lookup_stochastic_verify_outcomes_and_exact_target_distribution_preservation() {
        // 1. Verify point-mass SpecDraftStep construction and resolve_stochastic_verify cases.
        let steps = lookup_spec_draft_steps(&[42, 43, 44]);
        assert_eq!(steps.len(), 3);
        for (step, &tok) in steps.iter().zip(&[42u32, 43, 44]) {
            assert_eq!(step.draft_token, tok);
            assert_eq!(step.draft_prob, 1.0);
            assert_eq!(step.cand_ids, vec![tok]);
            assert_eq!(step.cand_probs, vec![1.0]);
        }

        // Accept all + bonus
        let (emitted, surviving) = resolve_stochastic_verify(
            &[
                SpecRowOutcome::Accepted(42),
                SpecRowOutcome::Accepted(43),
                SpecRowOutcome::Accepted(44),
            ],
            Ok(45),
        )
        .unwrap();
        assert_eq!(emitted, vec![42, 43, 44, 45]);
        assert_eq!(surviving, 4);

        // Partial accept then reject
        let (emitted, surviving) = resolve_stochastic_verify(
            &[
                SpecRowOutcome::Accepted(42),
                SpecRowOutcome::Rejected(99),
                SpecRowOutcome::Accepted(44),
            ],
            Ok(45),
        )
        .unwrap();
        assert_eq!(emitted, vec![42, 99]);
        assert_eq!(surviving, 2);

        // Reject first
        let (emitted, surviving) = resolve_stochastic_verify(
            &[SpecRowOutcome::Rejected(77), SpecRowOutcome::Accepted(43)],
            Ok(45),
        )
        .unwrap();
        assert_eq!(emitted, vec![77]);
        assert_eq!(surviving, 1);

        // 2. Exact mathematical losslessness proof for point-mass lookup proposal q(x) = 1_{x == d}:
        //    Accept if u < p(d); on reject sample from residual norm(max(0, p - q)), which is
        //    p(x) / (1 - p(d)) for x != d and 0 for x == d.
        //    Verify across every possible draft token d in a non-uniform distribution that the
        //    analytical marginal output distribution equals target p identically (<= 1e-6).
        let target_p = [0.05f64, 0.12, 0.38, 0.25, 0.20];
        for draft_d in 0..target_p.len() {
            let p_d = target_p[draft_d];
            let reject_prob = 1.0 - p_d;
            let mut marginal = [0.0f64; 5];
            // Accept branch contributes p_d to draft_d.
            marginal[draft_d] += p_d;
            // Residual branch normalizes max(0, p(x) - 1_{x == d}).
            let mut residual_sum = 0.0f64;
            let mut residual = [0.0f64; 5];
            for x in 0..target_p.len() {
                let q_x = if x == draft_d { 1.0 } else { 0.0 };
                residual[x] = (target_p[x] - q_x).max(0.0);
                residual_sum += residual[x];
            }
            for x in 0..target_p.len() {
                if residual_sum > 0.0 {
                    marginal[x] += reject_prob * (residual[x] / residual_sum);
                }
            }
            for x in 0..target_p.len() {
                assert!(
                    (marginal[x] - target_p[x]).abs() < 1e-12,
                    "point-mass rejection marginal mismatch for draft={draft_d}, x={x}: got {}, want {}",
                    marginal[x],
                    target_p[x]
                );
            }
        }
    }

    #[cfg(feature = "device-tests")]
    mod gpu_resident_tests {
        use super::*;
        use crate::{ActivationFormat, Engine, EngineConfig, StreamEvent};
        use minicpm5::{f32_to_bf16, quantize_affine_matrix, QuantBits};

        fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
            let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                let u =
                    ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
                out.push((u * 2.0 - 1.0) * scale);
            }
            out
        }

        fn f32s_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            out
        }

        fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }

        fn add_linear(
            tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
            base: &str,
            out_f: usize,
            in_f: usize,
            seed: u64,
            quant: Option<QuantBits>,
        ) {
            let vals = det_vec(out_f * in_f, seed, 0.2);
            match quant {
                Some(bits) => {
                    let (p, s, b) = quantize_affine_matrix(bits, out_f, in_f, &vals);
                    let groups = in_f / 64;
                    tensors.push((
                        format!("{base}.weight"),
                        "U32".into(),
                        vec![out_f, groups * bits.packed_u32_per_group()],
                        p,
                    ));
                    tensors.push((
                        format!("{base}.scales"),
                        "BF16".into(),
                        vec![out_f, groups],
                        s,
                    ));
                    tensors.push((
                        format!("{base}.biases"),
                        "BF16".into(),
                        vec![out_f, groups],
                        b,
                    ));
                }
                None => {
                    tensors.push((
                        format!("{base}.weight"),
                        "BF16".into(),
                        vec![out_f, in_f],
                        f32s_to_bf16_bytes(&vals),
                    ));
                }
            }
        }

        fn write_synthetic_minicpm5_dir(dir: &Path) {
            std::fs::create_dir_all(dir).unwrap();
            let hidden = 128usize;
            let inter = 256usize;
            let moe_inter = 128usize;
            let num_layers = 2usize;
            let num_q = 16usize;
            let num_kv = 1usize;
            let head_dim = 128usize;
            let vocab = 128usize;
            let n_experts = 8usize;
            let top_k = 4usize;

            let cfg_doc = json!({
                "architectures": ["MiniCPM5MoEForCausalLM"],
                "model_type": "minicpm5_moe",
                "bos_token_id": 0,
                "eos_token_id": [1, 127],
                "pad_token_id": 1,
                "hidden_act": "silu",
                "hidden_size": hidden,
                "intermediate_size": inter,
                "moe_intermediate_size": moe_inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": num_q,
                "num_key_value_heads": num_kv,
                "head_dim": head_dim,
                "max_position_embeddings": 4096,
                "vocab_size": vocab,
                "n_routed_experts": n_experts,
                "n_shared_experts": 1,
                "num_experts_per_tok": top_k,
                "first_k_dense_replace": 1,
                "routed_scaling_factor": 3.66,
                "rms_norm_eps": 1e-6,
                "rope_theta": 5000000.0,
                "use_gated_attention": true,
                "tie_word_embeddings": false,
                "norm_topk_prob": true,
                "quantization": {
                    "bits": 4,
                    "group_size": 64,
                    "mode": "affine",
                    "model.embed_tokens": false,
                    "lm_head": false
                }
            });
            std::fs::write(
                dir.join("config.json"),
                serde_json::to_vec_pretty(&cfg_doc).unwrap(),
            )
            .unwrap();

            // Minimal byte-level BPE tokenizer covering all printable ASCII chars + special tokens.
            let mut vocab_map = serde_json::Map::new();
            vocab_map.insert("<s>".into(), json!(0));
            vocab_map.insert("</s>".into(), json!(1));
            for (offset, byte) in (32u8..=126u8).enumerate() {
                let id = 2 + offset;
                let ch = char::from(byte);
                let key = if ch == ' ' {
                    "\u{0120}".to_string()
                } else {
                    ch.to_string()
                };
                vocab_map.entry(key).or_insert(json!(id));
            }
            for id in 97..126usize {
                vocab_map.insert(format!("tok_{id}"), json!(id));
            }
            vocab_map.insert("<|im_start|>".into(), json!(126));
            vocab_map.insert("<|im_end|>".into(), json!(127));
            let tok_doc = json!({
                "pre_tokenizer": {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "use_regex": false
                },
                "model": { "type": "BPE", "vocab": vocab_map, "merges": [] },
                "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "</s>", "special": true},
                    {"id": 126, "content": "<|im_start|>", "special": true},
                    {"id": 127, "content": "<|im_end|>", "special": true}
                ]
            });
            std::fs::write(
                dir.join("tokenizer.json"),
                serde_json::to_vec_pretty(&tok_doc).unwrap(),
            )
            .unwrap();

            let mut tensors: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
            let mut seed = 700u64;
            let mut next_seed = || {
                seed += 23;
                seed
            };

            add_linear(
                &mut tensors,
                "model.embed_tokens",
                vocab,
                hidden,
                next_seed(),
                None,
            );
            tensors.push((
                "model.norm.weight".into(),
                "BF16".into(),
                vec![hidden],
                f32s_to_bf16_bytes(&vec![1.0; hidden]),
            ));
            add_linear(&mut tensors, "lm_head", vocab, hidden, next_seed(), None);

            for l in 0..num_layers {
                let lp = format!("model.layers.{l}");
                tensors.push((
                    format!("{lp}.input_layernorm.weight"),
                    "BF16".into(),
                    vec![hidden],
                    f32s_to_bf16_bytes(&vec![1.0; hidden]),
                ));
                tensors.push((
                    format!("{lp}.post_attention_layernorm.weight"),
                    "BF16".into(),
                    vec![hidden],
                    f32s_to_bf16_bytes(&vec![1.0; hidden]),
                ));
                add_linear(
                    &mut tensors,
                    &format!("{lp}.self_attn.q_proj"),
                    num_q * head_dim * 2,
                    hidden,
                    next_seed(),
                    Some(QuantBits::Q4),
                );
                add_linear(
                    &mut tensors,
                    &format!("{lp}.self_attn.k_proj"),
                    num_kv * head_dim,
                    hidden,
                    next_seed(),
                    Some(QuantBits::Q4),
                );
                add_linear(
                    &mut tensors,
                    &format!("{lp}.self_attn.v_proj"),
                    num_kv * head_dim,
                    hidden,
                    next_seed(),
                    Some(QuantBits::Q4),
                );
                add_linear(
                    &mut tensors,
                    &format!("{lp}.self_attn.o_proj"),
                    hidden,
                    num_q * head_dim,
                    next_seed(),
                    Some(QuantBits::Q4),
                );
                if l == 0 {
                    add_linear(
                        &mut tensors,
                        &format!("{lp}.mlp.gate_proj"),
                        inter,
                        hidden,
                        next_seed(),
                        Some(QuantBits::Q4),
                    );
                    add_linear(
                        &mut tensors,
                        &format!("{lp}.mlp.up_proj"),
                        inter,
                        hidden,
                        next_seed(),
                        Some(QuantBits::Q4),
                    );
                    add_linear(
                        &mut tensors,
                        &format!("{lp}.mlp.down_proj"),
                        hidden,
                        inter,
                        next_seed(),
                        Some(QuantBits::Q4),
                    );
                } else {
                    add_linear(
                        &mut tensors,
                        &format!("{lp}.mlp.gate"),
                        n_experts,
                        hidden,
                        next_seed(),
                        None,
                    );
                    tensors.push((
                        format!("{lp}.mlp.gate.e_score_correction_bias"),
                        "F32".into(),
                        vec![n_experts],
                        f32s_to_bytes(&vec![0.0; n_experts]),
                    ));
                    add_linear(
                        &mut tensors,
                        &format!("{lp}.mlp.shared_experts.gate_proj"),
                        moe_inter,
                        hidden,
                        next_seed(),
                        Some(QuantBits::Q4),
                    );
                    add_linear(
                        &mut tensors,
                        &format!("{lp}.mlp.shared_experts.up_proj"),
                        moe_inter,
                        hidden,
                        next_seed(),
                        Some(QuantBits::Q4),
                    );
                    add_linear(
                        &mut tensors,
                        &format!("{lp}.mlp.shared_experts.down_proj"),
                        hidden,
                        moe_inter,
                        next_seed(),
                        Some(QuantBits::Q4),
                    );
                    for (proj, out_f, in_f) in [
                        ("gate_proj", moe_inter, hidden),
                        ("up_proj", moe_inter, hidden),
                        ("down_proj", hidden, moe_inter),
                    ] {
                        let vals = det_vec(n_experts * out_f * in_f, next_seed(), 0.2);
                        let (p, s, b) =
                            quantize_affine_matrix(QuantBits::Q4, n_experts * out_f, in_f, &vals);
                        let groups = in_f / 64;
                        let base = format!("{lp}.mlp.switch_mlp.{proj}");
                        tensors.push((
                            format!("{base}.weight"),
                            "U32".into(),
                            vec![
                                n_experts,
                                out_f,
                                groups * QuantBits::Q4.packed_u32_per_group(),
                            ],
                            p,
                        ));
                        tensors.push((
                            format!("{base}.scales"),
                            "BF16".into(),
                            vec![n_experts, out_f, groups],
                            s,
                        ));
                        tensors.push((
                            format!("{base}.biases"),
                            "BF16".into(),
                            vec![n_experts, out_f, groups],
                            b,
                        ));
                    }
                }
            }

            let mut header = serde_json::Map::new();
            let mut body = Vec::new();
            for (name, dtype, shape, data) in tensors {
                let pad = (64 - (body.len() % 64)) % 64;
                body.resize(body.len() + pad, 0);
                let start = body.len();
                body.extend_from_slice(&data);
                let end = body.len();
                header.insert(
                    name,
                    json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
                );
            }
            let mut header_bytes = serde_json::to_vec(&JsonValue::Object(header)).unwrap();
            while !(8 + header_bytes.len()).is_multiple_of(64) {
                header_bytes.push(b' ');
            }
            let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + body.len());
            file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
            file_bytes.extend_from_slice(&header_bytes);
            file_bytes.extend_from_slice(&body);
            std::fs::write(dir.join("model.safetensors"), file_bytes).unwrap();
        }

        fn collect_generation(stream: crate::Stream) -> (String, Outcome) {
            let mut text = String::new();
            let mut outcome = None;
            while let Some(ev) = stream.next_event() {
                match ev {
                    StreamEvent::Chunk { text: t } => text.push_str(&t),
                    StreamEvent::Done(o) => outcome = Some(o),
                    StreamEvent::Failed(e) => panic!("generation failed: {e}"),
                }
            }
            (text, outcome.expect("Done event"))
        }

        #[test]
        fn resident_serves_concurrent_c2_c4_batched_decode_prefix_cache_and_int8_w4a8() {
            let dir = std::env::temp_dir().join(format!(
                "genie-minicpm5-e2e-{}-{}",
                std::process::id(),
                cold_unix_ms()
            ));
            let cold_dir = dir.join("cold");
            let _ = std::fs::remove_dir_all(&dir);
            write_synthetic_minicpm5_dir(&dir);

            let pc = PrefixCacheConfig {
                page_size: 32,
                gdn_chunk: 1,
                hot_bytes: 16 * 1024 * 1024,
                ttl_ms: 60_000,
                admission_total_bytes: 64 * 1024 * 1024,
                admission_session_bytes: 64 * 1024 * 1024,
                salt: "minicpm5-e2e".into(),
                cold_dir: Some(cold_dir.clone()),
                cold_disk_quota: Some(32 * 1024 * 1024),
            };
            let cfg = EngineConfig {
                context: 512,
                queue_capacity: 16,
                max_concurrency: 4,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache: Some(pc),
                speculative: None,
                disable_ane_accelerate: true,
                kv_format: KvFormat::Int8,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Auto,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            };

            let engine = Engine::open(&dir, cfg).expect("open minicpm5 engine");

            // 1. Submit 4 concurrent requests sharing a >=32-token prefix and verify all 4
            //    complete deterministically via continuous batching.
            let shared_prefix =
                "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu ";
            let prompts = [
                format!("{shared_prefix}one"),
                format!("{shared_prefix}two"),
                format!("{shared_prefix}three"),
                format!("{shared_prefix}four"),
            ];
            let mut streams = Vec::new();
            for p in &prompts {
                let mut req = GenerationRequest::from_prompt(p);
                req.max_tokens = Some(6);
                streams.push(engine.submit(req).expect("submit"));
            }
            let first_pass: Vec<(String, Outcome)> =
                streams.into_iter().map(collect_generation).collect();
            for (i, (_, out)) in first_pass.iter().enumerate() {
                assert!(
                    out.generated_tokens > 0 && out.generated_tokens <= 6,
                    "lane {i} generated {} tokens",
                    out.generated_tokens
                );
            }

            // 2. Replay the same shared prefix: must get a hot prefix-cache hit (`cached_tokens >= 32`)
            //    and produce the exact same greedy text as first pass!
            let mut replay_req = GenerationRequest::from_prompt(&prompts[0]);
            replay_req.max_tokens = Some(6);
            let (replay_text, replay_out) =
                collect_generation(engine.submit(replay_req).expect("submit replay"));
            assert!(
                replay_out.cached_tokens >= 32,
                "expected prefix cache hit >= 32 tokens, got {}",
                replay_out.cached_tokens
            );
            assert_eq!(replay_text, first_pass[0].0);

            engine.shutdown();
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn resident_cold_tier_roundtrips_real_gpu_kv_pages_across_restart_and_batches_decode() {
            let dir = std::env::temp_dir().join(format!(
                "genie-minicpm5-cold-gpu-{}-{}",
                std::process::id(),
                cold_unix_ms()
            ));
            let cold_dir = dir.join("cold");
            let _ = std::fs::remove_dir_all(&dir);
            write_synthetic_minicpm5_dir(&dir);

            let make_cfg = |max_conc: usize, ctx: usize| EngineConfig {
                context: ctx,
                queue_capacity: 16,
                max_concurrency: max_conc,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache: Some(PrefixCacheConfig {
                    page_size: 32,
                    gdn_chunk: 1,
                    hot_bytes: 32 * 1024 * 1024,
                    ttl_ms: 60_000,
                    admission_total_bytes: 128 * 1024 * 1024,
                    admission_session_bytes: 128 * 1024 * 1024,
                    salt: "minicpm5-cold-gpu".into(),
                    cold_dir: Some(cold_dir.clone()),
                    cold_disk_quota: Some(64 * 1024 * 1024),
                }),
                speculative: None,
                disable_ane_accelerate: true,
                kv_format: KvFormat::Bf16,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Bf16,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            };

            // 1. Run a >= 2048-token prompt so full pages reach ColdTier MIN_RESTORE_TOKENS (2048).
            let long_prompt = "abcd efgh ".repeat(210); // 2100 chars -> 2100 BPE tokens
            let engine1 = Engine::open(&dir, make_cfg(2, 2560)).expect("open engine1");
            let mut req1 = GenerationRequest::from_prompt(&long_prompt);
            req1.max_tokens = Some(4);
            let (text1, out1) = collect_generation(engine1.submit(req1).expect("submit1"));
            assert!(out1.prompt_tokens >= 2048);
            assert_eq!(out1.cached_tokens, 0);
            engine1.shutdown(); // Flushes pending ColdTier writes cleanly.

            // 2. Reopen brand-new engine with empty RAM against the same ColdTier directory:
            //    replaying `long_prompt` MUST restore >= 2048 tokens from SSD ColdTier and
            //    produce identical greedy text!
            let engine2 = Engine::open(&dir, make_cfg(2, 2560)).expect("open engine2");
            let mut req2 = GenerationRequest::from_prompt(&long_prompt);
            req2.max_tokens = Some(4);
            let (text2, out2) = collect_generation(engine2.submit(req2).expect("submit2"));
            assert!(
                out2.cached_tokens >= 2048,
                "expected ColdTier SSD restore >= 2048 tokens across restart, got {}",
                out2.cached_tokens
            );
            assert_eq!(
                text2, text1,
                "ColdTier SSD restored output drifted from cold run"
            );
            engine2.shutdown();

            // 3. Prove `run_group` batches 4 concurrent decode lanes into 1 GPU forward per round
            //    (<= 5 decode forwards for 6 max_tokens across 4 lanes, vs 20 if serial).
            let cfg_group = make_cfg(4, 512);
            let mut resident = load_minicpm5_with_pressure_and_options(
                &dir,
                &cfg_group,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                EngineOpenOptions::default(),
            )
            .expect("load resident");
            let mut jobs = Vec::new();
            let mut streams = Vec::new();
            for i in 0..4usize {
                let mut req = GenerationRequest::from_prompt(format!(
                    "shared prompt prefix for batching test lane {i} with extra words"
                ));
                req.max_tokens = Some(6);
                let cancel = crate::stream::Cancel::new();
                let events = Arc::new(crate::stream::EventQueue::new(
                    crate::engine::EVENT_QUEUE_CAPACITY,
                    cancel.clone(),
                ));
                let stream = crate::stream::Stream::new(Arc::clone(&events), cancel.clone());
                let job = Job {
                    request: req,
                    events,
                    cancel,
                };
                jobs.push(job);
                streams.push(stream);
            }
            resident.run_group(jobs);
            let total_generated: usize = streams
                .into_iter()
                .map(|s| collect_generation(s).1.generated_tokens)
                .sum();
            let decode_forwards = resident.decode_forwards();
            assert!(
                total_generated >= 4,
                "expected generated tokens across 4 lanes, got {total_generated}"
            );
            assert!(
                decode_forwards <= 6,
                "expected <= 6 batched decode forwards across 4 lanes (max_tokens=6), got {decode_forwards}"
            );

            drop(resident);
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn minicpm5_streamed_cap_hotset_v2_and_dynamic_promoted_lookahead_parity() {
            use crate::expert_hotset::{
                ExpertHotsetProfile, LayerHotset, EXPERT_HOTSET_FILENAME, EXPERT_HOTSET_VERSION,
            };

            let dir = std::env::temp_dir().join(format!(
                "genie-minicpm5-streamed-hotset-{}-{}",
                std::process::id(),
                cold_unix_ms()
            ));
            let cold_dir = dir.join("cold");
            let _ = std::fs::remove_dir_all(&dir);
            write_synthetic_minicpm5_dir(&dir);

            let cfg_model = MiniCpm5Config::load(&dir).expect("load synthetic minicpm5 config");
            let weights =
                MiniCpm5Weights::open(&dir, cfg_model.clone()).expect("open synthetic weights");
            let weights_digest = format_digest_hex(&weights.header_digest());
            let total_routed = weights.routed_expert_weight_bytes as usize;
            let moe_layers = cfg_model
                .num_hidden_layers
                .saturating_sub(cfg_model.first_k_dense_replace);
            let num_experts = cfg_model.n_routed_experts;
            let top_k = cfg_model.num_experts_per_tok;
            let tight_cap = (total_routed / 2).max(1);
            drop(weights);

            let make_cfg = |cold: Option<std::path::PathBuf>, salt: &str| EngineConfig {
                context: 512,
                queue_capacity: 8,
                max_concurrency: 2,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache: Some(PrefixCacheConfig {
                    page_size: 32,
                    gdn_chunk: 1,
                    hot_bytes: 16 * 1024 * 1024,
                    ttl_ms: 60_000,
                    admission_total_bytes: 64 * 1024 * 1024,
                    admission_session_bytes: 64 * 1024 * 1024,
                    salt: salt.to_string(),
                    cold_disk_quota: cold.as_ref().map(|_| 32 * 1024 * 1024),
                    cold_dir: cold,
                }),
                speculative: None,
                disable_ane_accelerate: true,
                kv_format: KvFormat::Bf16,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Bf16,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            };

            let run_one =
                |resident: &mut dyn Resident, prompt: &str, max_tokens: u32| -> (String, Outcome) {
                    let mut req = GenerationRequest::from_prompt(prompt);
                    req.max_tokens = Some(max_tokens);
                    let cancel = crate::stream::Cancel::new();
                    let events = Arc::new(crate::stream::EventQueue::new(
                        crate::engine::EVENT_QUEUE_CAPACITY,
                        cancel.clone(),
                    ));
                    let stream = crate::stream::Stream::new(Arc::clone(&events), cancel.clone());
                    resident.run(Job {
                        request: req,
                        events,
                        cancel,
                    });
                    collect_generation(stream)
                };

            let prompt = "alpha beta gamma delta epsilon zeta eta theta";

            // 1. ForceResident + cold_dir=Some(...) disables hotset persistence and supports lookahead.
            let force_cfg = make_cfg(Some(cold_dir.clone()), "m5-force");
            let (force_text, force_uma) = {
                let mut res = load_minicpm5_with_pressure_and_options(
                    &dir,
                    &force_cfg,
                    None,
                    Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                    EngineOpenOptions::default()
                        .with_expert_residency(ExpertResidencyPolicy::ForceResident)
                        .with_disable_speculative(true),
                )
                .expect("load ForceResident minicpm5");
                let uma = res.planned_uma_bytes().expect("planned UMA");
                let (text, _) = run_one(res.as_mut(), prompt, 8);
                (text, uma)
            };
            // ForceResident must never create any expert-hotset.json under cold_dir.
            let any_hotset_under_cold = std::fs::read_dir(&cold_dir)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .any(|e| e.path().join(EXPERT_HOTSET_FILENAME).exists());
            assert!(
                !any_hotset_under_cold && !cold_dir.join(EXPERT_HOTSET_FILENAME).exists(),
                "ForceResident must never create expert-hotset.json"
            );

            // 2. Auto + auto_expert_pool_cap_bytes + cold_dir=None:
            //    Unpromoted streamed model must safely bypass deferred GPU lookahead and match ForceResident 100.0%.
            let no_cold_cfg = make_cfg(None, "m5-nocold");
            {
                let mut res = load_minicpm5_with_pressure_and_options(
                    &dir,
                    &no_cold_cfg,
                    None,
                    Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                    EngineOpenOptions::default()
                        .with_expert_residency(ExpertResidencyPolicy::Auto)
                        .with_auto_expert_pool_cap_bytes(Some(tight_cap))
                        .with_disable_speculative(true),
                )
                .expect("load Auto-capped minicpm5");
                let capped_uma = res.planned_uma_bytes().expect("planned UMA");
                assert!(
                    capped_uma > 0 && force_uma > 0,
                    "planned UMA must be reported for both ForceResident ({force_uma}) and Auto-capped ({capped_uma})"
                );
                let (text, _) = run_one(res.as_mut(), prompt, 8);
                assert_eq!(
                    text, force_text,
                    "unpromoted streamed MiniCPM5 decode must match ForceResident 100.0%"
                );
            }

            // 3. Auto + auto_expert_pool_cap_bytes + cold_dir=Some(...) with seeded v2 hotset:
            //    Loads v2 profile at startup, prewarms, matches ForceResident 100.0%, and saves v2 on Drop.
            let cold_v2_dir = dir.join("cold_v2");
            let v2_cfg = make_cfg(Some(cold_v2_dir.clone()), "m5-v2");
            let seeded = ExpertHotsetProfile {
                version: EXPERT_HOTSET_VERSION,
                weights_digest: weights_digest.clone(),
                num_layers: moe_layers,
                num_experts,
                layers: (0..moe_layers)
                    .map(|l| LayerHotset {
                        layer: l,
                        hot_experts: (0..num_experts as u32).take(top_k).collect(),
                        sorted_mass: vec![(top_k as f32) / (num_experts as f32); num_experts],
                    })
                    .collect(),
            };
            seeded
                .save_atomic(&cold_v2_dir.join(EXPERT_HOTSET_FILENAME))
                .expect("seed v2 hotset");

            {
                let mut res = load_minicpm5_with_pressure_and_options(
                    &dir,
                    &v2_cfg,
                    None,
                    Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                    EngineOpenOptions::default()
                        .with_expert_residency(ExpertResidencyPolicy::Auto)
                        .with_auto_expert_pool_cap_bytes(Some(tight_cap))
                        .with_disable_speculative(true),
                )
                .expect("load seeded v2 minicpm5");
                let (text, out0) = run_one(res.as_mut(), prompt, 8);
                assert_eq!(
                    text, force_text,
                    "prewarmed streamed MiniCPM5 must match ForceResident 100.0%"
                );
                // Process >= MIN_EXPERT_HOTSET_TOKENS (4096) uncached routed tokens so
                // Drop persists v2 expert-hotset.json atomically.
                let mut routed = out0
                    .prompt_tokens
                    .saturating_sub(out0.cached_tokens)
                    .saturating_add(out0.generated_tokens);
                let mut batch_idx = 0usize;
                while routed < 4_200 {
                    let unique_prompt = format!(
                        "m5_hotset_batch_{batch_idx}_ {}",
                        "alpha beta gamma delta ".repeat(15)
                    );
                    let (_, out) = run_one(res.as_mut(), &unique_prompt, 1);
                    routed = routed.saturating_add(
                        out.prompt_tokens
                            .saturating_sub(out.cached_tokens)
                            .saturating_add(out.generated_tokens),
                    );
                    batch_idx += 1;
                }
            }

            let persisted_path = std::fs::read_dir(&cold_v2_dir)
                .expect("read cold_v2_dir")
                .flatten()
                .map(|e| e.path().join(EXPERT_HOTSET_FILENAME))
                .find(|p| p.is_file())
                .expect("Drop must persist scoped expert-hotset.json");
            let reloaded = ExpertHotsetProfile::load_validated_with_top_k(
                &persisted_path,
                &weights_digest,
                moe_layers,
                num_experts,
                top_k,
            )
            .expect("persisted v2 hotset must reload cleanly");
            assert_eq!(reloaded.version, EXPERT_HOTSET_VERSION);
            assert!(
                reloaded
                    .layers
                    .iter()
                    .all(|l| l.sorted_mass.len() == num_experts),
                "persisted v2 hotset must include full sorted_mass"
            );

            // 4. Unconstrained Auto (Identity-Slot) with seeded full hotset promotes in-place
            //    and dynamically re-enables 1-step async GPU lookahead decode with 100.0% parity!
            let promo_cold_dir = dir.join("cold_promo");
            let promo_cfg = make_cfg(Some(promo_cold_dir.clone()), "m5-promo");
            let full_seed = ExpertHotsetProfile {
                version: EXPERT_HOTSET_VERSION,
                weights_digest,
                num_layers: moe_layers,
                num_experts,
                layers: (0..moe_layers)
                    .map(|l| LayerHotset {
                        layer: l,
                        hot_experts: (0..num_experts as u32).collect(),
                        sorted_mass: vec![(top_k as f32) / (num_experts as f32); num_experts],
                    })
                    .collect(),
            };
            full_seed
                .save_atomic(&promo_cold_dir.join(EXPERT_HOTSET_FILENAME))
                .expect("seed full promotion hotset");
            {
                let mut res = load_minicpm5_with_pressure_and_options(
                    &dir,
                    &promo_cfg,
                    None,
                    Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                    EngineOpenOptions::default()
                        .with_expert_residency(ExpertResidencyPolicy::Auto)
                        .with_disable_speculative(true),
                )
                .expect("load promoted Auto minicpm5");
                let (text, _) = run_one(res.as_mut(), prompt, 8);
                assert_eq!(
                    text, force_text,
                    "promoted Identity-Slot MiniCPM5 lookahead decode must match ForceResident 100.0%"
                );
            }

            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
