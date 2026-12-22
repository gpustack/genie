//! Resident non-autoregressive Clef / SystemOne decision model (`Qwen3.5` and
//! `Qwen4-MoE` backbones + [`joint_schema::JointSchemaHead`]).
//!
//! Runs a single chunked post-norm / post-HC forward pass without `lm_head`
//! matmuls or MXU `lm_head` repacking, projects prefix chunks strictly below
//! `schema_offset` immediately into canonical BF16 `memory [T, width]`, pairs
//! Genie's prefix cache (`KV` + `GDN` for `qwen3_5`, or `QSA KV+Indexer` +
//! `GDN` + `PLE` for `qwen4_moe`, plus optional SSD `ColdTier`) with a bounded
//! page-aligned BF16 [`MemoryPageStore`] for coherent multi-track prefix
//! caching, dispatches idle `c = 1` requests with zero `GROUP_WINDOW` delay,
//! and orders concurrent bursts by Longest Prefix Match (LPM) over
//! `input_ids[..schema_offset]`.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use cache::cold::NamespaceDigest;
use cache::Namespace;
use joint_schema::{
    collect_option_token_ids, detect_joint_head, encode_record, logits_to_probabilities,
    pool_lexical_option_embeddings_into, required_joint_schema_kernels, AssetPlaceholder,
    EncodedQuestion, EncodedRecord, JointHeadArena, JointHeadConfig, JointHeadDetection,
    JointSchemaError, JointSchemaHead, QuestionSpec, QuestionType, RecordInput, VisualPlaceholder,
    VisualSpan,
};
use metal::attribution::{ForwardKind, Instrument, Setting};
use metal::kv_pool::KvPagePool;
use metal::nn::{Buffer, Device, HardwareTier};
use qwen3_5::config::Config as QwenConfig;
use qwen3_5::model::{Model, OpenOptions, BLOCK_ROWS_LIMIT};
use qwen3_5::tokenizer::Tokenizer;
use qwen4::{
    compute_chunk_prefix_ids, GpuVisionSpan, QsaKvChunk, Qwen4ChunkedSnapshot, Qwen4Config,
    Qwen4GpuStateCapture, Qwen4InLoopCheckpoint, Qwen4LayerType, Qwen4Model, Qwen4ModelError,
    Qwen4RuntimeOptions, Qwen4Session, Qwen4Tokenizer, Qwen4VisionInput, Qwen4VisionScratchArena,
    Qwen4Weights, VisionGrid as Qwen4VisionGrid, DEFAULT_PLE_CACHE_ROWS, QWEN4_KV_CHUNK_TOKENS,
    QWEN4_PREFILL_CHUNK_TOKENS,
};
use serde_json::Value;
use vision::decode::decode_to_rgb;
use vision::geometry::PatchGeometry;
use vision::positions::{
    build_position_table_with_max_tokens, PlaceholderKind, PositionTable, RowToken, VisionGrid,
    VisionSpan,
};
use vision::resample::{PROCESSOR_MEAN, PROCESSOR_STD};
use vision::{RequestLimits, VisualPlan};

use crate::config::{CachedStateFormat, EngineConfig, EngineOpenOptions, ExpertResidencyPolicy};
use crate::engine::LPM_STARVATION_ROUNDS;
use crate::error::{EngineError, GenerationError};
use crate::expert_hotset::{
    init_hotset_tracker_and_prewarm, load_startup_hotset_profile, maybe_save_hotset,
    ExpertHotsetTracker,
};
use crate::info::EngineInfo;
use crate::memory_guard::{
    MacOsMemoryPressure, MemoryGuard, MemoryPressureLevel, MemoryPressureSource, ShedAction,
    WARN_DEFICIT_SHED_FRACTION, WARN_MAX_SHED_BYTES,
};
use crate::prefix_cache::{
    cold_refusal_is_ordinary, cold_unix_ms, ColdCacheConfig, NamespaceFacts, PrefixCache,
    PrefixCacheConfig, ReuseTelemetry,
};
use crate::qwen3_5_resident::{
    checkpoint_rotary_offset_at, load_tower_weights, produce_visual_features_with_arena,
    text_run_rotary_offset, tower_device_kernels, upload_tower_weights, visual_cache_key,
    visual_surface_facts, DecodedRgb, TowerWeights, UploadedWeights, VisionScratchArena,
    VisualSurfaceFacts,
};
use crate::qwen4_resident::{
    qwen4_full_context_checkpoint_bytes, Qwen4CachedCheckpoint, Qwen4PrefixCache,
    Qwen4PrefixOpenError,
};
use crate::sampling::NEUTRAL;
use crate::startup_log::{
    detect_weight_format, DeviceSummary, ExpertResidencySummary, ModelSummary, ModelTopology,
    PrecisionSummary, PrefillAccelerationSummary, PrefixCacheSummary, SpeculativeSummary,
    StartupEntryLog,
};
use crate::visual_cache::{
    MetalVisualFeatureBuffer, MetalVisualFeatureStorage, VisualCacheConfig, VisualEngineCache,
};

const CONFIG_FILE: &str = "config.json";
const TOKENIZER_FILE: &str = "tokenizer.json";

/// Minimum RAM budget (`4 MiB`) reserved for BF16 projected `memory` pages
/// whenever prefix caching is enabled.
const MIN_MEMORY_CACHE_BYTES: u64 = 4 * 1024 * 1024;

/// Maximum RAM share (`1 / 4` of `prefix_cache.hot_bytes`) assigned to the
/// BF16 projected `memory` page store.
const MEMORY_CACHE_BUDGET_DIVISOR: u64 = 4;

/// Default page alignment (`64` tokens = `16 * indexer_compress_ratio`,
/// matching `genie serve`'s `DEFAULT_KV_PAGE_SIZE = 64` and GDN WY block size)
/// used to align Qwen4 Clef prefix vs schema-tail boundaries.
const DEFAULT_QWEN4_CLEF_PAGE_SIZE: usize = 64;

/// Physical GDN WY block width and `use_bf16_pipeline` (`RawBf16Act`) row
/// crossover (`64` tokens): interior partial-prefix checkpoints align to
/// multiples of this boundary to keep partial-prefix replay within `<= 1e-4`.
const QWEN4_GDN_WY_CHUNK_ROWS: usize = 64;
const QWEN4_MOE_W4A8_MIN_ROWS: usize = 128;

/// Minimum post-weight + KV UMA headroom (`2 GiB`) required to keep
/// [`DEFAULT_PLE_CACHE_ROWS`] (`2,097,152`) resident in `PleGpuSlab`.
const PLE_FULL_CACHE_MIN_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Graceful reduced `PleGpuSlab` row capacity (`262,144`) used when post-weight
/// + KV UMA headroom is below `2 GiB`.
const TIGHT_UMA_PLE_CACHE_ROWS: usize = 262_144;

/// Fallback auto host-RAM hot cache floor (`512 MiB`) for Qwen4 Clef prefix
/// caching before clamping to post-weight UMA headroom (`uma_remaining / 4`).
const MIN_QWEN4_CLEF_AUTO_HOT_CACHE_BYTES: usize = 512 * 1024 * 1024;

/// Return `true` when `directory` contains a valid Clef / SystemOne decision
/// head (`joint_head_config.json` and `joint_head.safetensors`).
///
/// For fail-fast handling of partial/corrupt directories (where only one of the
/// two files exists), call [`detect_clef_directory`] instead.
pub fn is_clef_directory(directory: &Path) -> bool {
    matches!(
        detect_joint_head(directory),
        Ok(JointHeadDetection::Present(_))
    )
}

/// Inspect `directory` for a Clef / SystemOne decision head, surfacing
/// [`JointHeadDetection::Incomplete`] or malformed headers rather than silently
/// falling back to a generative model.
pub fn detect_clef_directory(directory: &Path) -> Result<JointHeadDetection, EngineError> {
    detect_joint_head(directory).map_err(|error| EngineError::Model(error.to_string()))
}

/// One named placeholder image asset supplied with a [`DecisionRequest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionAsset {
    /// Non-empty asset key matched against rendered `state` text (longest-key-first).
    pub key: String,
    /// Raw encoded image bytes (PNG, JPEG, or WebP).
    pub image_bytes: Vec<u8>,
}

/// Structured single-pass decision request executed by [`ClefEngine`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionRequest {
    /// Requested model identifier echoed back in [`DecisionResponse::model`].
    pub model: String,
    /// Arbitrary JSON state value rendered identically to upstream `joint_schema_model.py`.
    pub state: Value,
    /// Ordered `(question_id, QuestionSpec)` pairs preserving request insertion order.
    pub questions: Vec<(String, QuestionSpec)>,
    /// Optional named Jev placeholder assets.
    pub assets: Vec<DecisionAsset>,
    /// Optional positional Clef image byte payloads.
    pub images: Vec<Vec<u8>>,
    /// Optional caller-requested total token ceiling, clamped to the server's
    /// configured `--context`.
    pub max_length: Option<usize>,
    /// Optional caller-requested token ceiling for rendered `state` tokens
    /// (forwarded verbatim to [`joint_schema::encode_record`]).
    pub max_state_tokens: Option<usize>,
}

/// One typed answer produced by [`ClefEngine::decide`].
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionAnswer {
    /// Probability of `"true"` in `[0.0, 1.0]`.
    Noul {
        /// Calibrated FP64 probability of the `"true"` outcome.
        noul: f64,
    },
    /// Discrete multi-option selection.
    Choice {
        /// Lexicographically deterministic argmax option identifier.
        choice: String,
        /// Maximum option probability in `[0.0, 1.0]`.
        confidence: f64,
        /// Full-precision FP64 `(option_id, probability)` pairs in sorted option order.
        probabilities: Vec<(String, f64)>,
    },
    /// Ordered rubric score (`"0"`..`"N-1"`).
    Score {
        /// Expected score `sum(i * p_i)`.
        score: f64,
        /// Maximum level probability in `[0.0, 1.0]`.
        confidence: f64,
        /// Ordered `(level_id, original_criteria_value)` legend preserving structured values.
        legend: Vec<(String, Value)>,
        /// Full-precision FP64 `(level_id, probability)` pairs.
        probabilities: Vec<(String, f64)>,
    },
}

/// Complete decision response returned by [`ClefEngine::decide`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionResponse {
    /// Model identifier echoed from the request.
    pub model: String,
    /// Named answers preserving request question order.
    pub answers: Vec<(String, DecisionAnswer)>,
    /// Total encoded prompt token count (`record.input_ids.len()`).
    pub input_tokens: usize,
    /// Output token count (always `0` for non-autoregressive decision models).
    pub output_tokens: usize,
    /// Raw FP32 head logits per question (aligned with `answers`), exposed for
    /// parity verification and diagnostics.
    pub logits: Vec<Vec<f32>>,
    /// 3-track prefix-cache reuse telemetry observed for this request.
    pub reuse: ReuseTelemetry,
    /// Token offset where the schema tail begins (`record.schema_offset`).
    pub schema_offset: usize,
}

/// Failure returned by [`ClefEngine::decide`], separating engine-level overload
/// (`HTTP 503`) from per-request failures (`HTTP 400` / `500` / cancellation).
#[derive(Debug)]
pub enum DecisionFailure {
    /// Engine-level refusal (`QueueFull`, `Overloaded`, `WorkerGone`).
    Engine(EngineError),
    /// Per-request validation, context-length, cancellation, or execution failure.
    Request(GenerationError),
}

impl std::fmt::Display for DecisionFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Engine(error) => std::fmt::Display::fmt(error, formatter),
            Self::Request(error) => std::fmt::Display::fmt(error, formatter),
        }
    }
}

impl std::error::Error for DecisionFailure {}

/// Compute the deterministic visual prefix-cache namespace salt strictly from
/// `visual_spans` whose `span.end <= schema_offset`.
///
/// Visual spans occurring after `schema_offset` are excluded so suffix/criteria
/// images never invalidate cached shared-`state` prefixes. Returns `base_salt`
/// unchanged when no visual span falls inside `0..=schema_offset`.
pub fn compute_visual_prefix_salt(
    base_salt: &str,
    visual_spans: &[VisualSpan],
    schema_offset: usize,
    images: &[(VisualPlan, u32, u32, &[u8])],
    positions: &[[u32; 3]],
) -> String {
    let prefix_spans: Vec<&VisualSpan> = visual_spans
        .iter()
        .filter(|span| span.end <= schema_offset)
        .collect();
    if prefix_spans.is_empty() {
        return base_salt.to_string();
    }

    // Two independent deterministic 64-bit hashes (FNV-1a + CRC32C-mixed) so the
    // visual salt is stable across process restarts and ColdTier SSD reuse.
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let mut crc_lo = cache::cold::Crc32c::new();
    let mut crc_hi = cache::cold::Crc32c::new();
    crc_hi.update(b"clef-vis-prefix-v1:");

    let mut feed = |bytes: &[u8]| {
        crc_lo.update(bytes);
        crc_hi.update(bytes);
        for &b in bytes {
            h1 ^= u64::from(b);
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
            h2 = h2.rotate_left(11);
        }
    };

    feed(base_salt.as_bytes());
    feed(&(prefix_spans.len() as u64).to_le_bytes());

    for span in prefix_spans {
        feed(&(span.start as u64).to_le_bytes());
        feed(&(span.end as u64).to_le_bytes());
        let pos_end = span.end.min(positions.len());
        if span.start < pos_end {
            for pos in &positions[span.start..pos_end] {
                feed(&pos[0].to_le_bytes());
                feed(&pos[1].to_le_bytes());
                feed(&pos[2].to_le_bytes());
            }
        }
        if let Some((plan, width, height, rgb)) = images.get(span.image_index) {
            let grid = plan.grid();
            feed(&grid.t.to_le_bytes());
            feed(&grid.h.to_le_bytes());
            feed(&grid.w.to_le_bytes());
            feed(&width.to_le_bytes());
            feed(&height.to_le_bytes());
            feed(&(rgb.len() as u64).to_le_bytes());
            feed(rgb);
        }
    }

    let c1 = crc_lo.finish();
    let c2 = crc_hi.finish();
    format!("{base_salt}:v:{h1:016x}{h2:016x}{c1:08x}{c2:08x}")
}

/// Deterministic 64-bit token-slice fingerprint for LPM cohort grouping.
fn prefix_cohort_hash(namespace_salt: &str, tokens: &[u32]) -> u64 {
    if tokens.is_empty() {
        return 0;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in namespace_salt.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= 0xff;
    for &tok in tokens {
        for b in tok.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    if h == 0 {
        1
    } else {
        h
    }
}

// ---------------------------------------------------------------------------
// Bounded page-aligned BF16 `memory` store (3rd track beside KV and GDN)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct MemoryPageKey {
    parent_id: u64,
    page_tokens: Vec<u32>,
}

#[derive(Debug)]
struct MemoryPageEntry {
    id: u64,
    key: MemoryPageKey,
    memory_bf16: Arc<[u8]>,
    last_access_seq: u64,
    child_count: usize,
}

/// Bounded, collision-free token-page trie caching canonical BF16 projected
/// `memory [page_size, width]` slices (`2 KiB/token` at `width = 1024`).
///
/// Keyed by `(Namespace, exact page token chain)` with leaf-first LRU eviction
/// so ancestor pages are never orphaned while descendants remain resident.
struct MemoryPageStore {
    page_size: usize,
    row_bytes: usize,
    max_bytes: u64,
    live_bytes: u64,
    next_id: u64,
    next_seq: u64,
    roots: HashMap<Namespace, u64>,
    key_to_id: HashMap<MemoryPageKey, u64>,
    entries: HashMap<u64, MemoryPageEntry>,
    /// Ordered index of current leaf pages `(last_access_seq, id)` for `O(log n)` LRU eviction.
    leaves: BTreeSet<(u64, u64)>,
    budget_warned: bool,
}

impl MemoryPageStore {
    fn new(page_size: usize, row_bytes: usize, max_bytes: u64) -> Self {
        Self {
            page_size: page_size.max(1),
            row_bytes: row_bytes.max(1),
            max_bytes,
            live_bytes: 0,
            next_id: 1,
            next_seq: 1,
            roots: HashMap::new(),
            key_to_id: HashMap::new(),
            entries: HashMap::new(),
            leaves: BTreeSet::new(),
            budget_warned: false,
        }
    }

    fn page_bytes(&self) -> usize {
        self.page_size.saturating_mul(self.row_bytes)
    }

    fn next_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        seq
    }

    /// Read-only probe returning how many leading tokens are cached in BF16 memory.
    fn match_depth_hint(&self, namespace: &Namespace, tokens: &[u32]) -> usize {
        let Some(&root_id) = self.roots.get(namespace) else {
            return 0;
        };
        let mut parent_id = root_id;
        let mut matched_pages = 0usize;
        for chunk in tokens.chunks_exact(self.page_size) {
            let key = MemoryPageKey {
                parent_id,
                page_tokens: chunk.to_vec(),
            };
            let Some(&id) = self.key_to_id.get(&key) else {
                break;
            };
            parent_id = id;
            matched_pages += 1;
        }
        matched_pages * self.page_size
    }

    /// Match the longest contiguous page-aligned prefix of `tokens` under `namespace`,
    /// returning cloned `Arc<[u8]>` BF16 memory slices and updating LRU recency.
    fn match_prefix(&mut self, namespace: &Namespace, tokens: &[u32]) -> Vec<Arc<[u8]>> {
        let Some(&root_id) = self.roots.get(namespace) else {
            return Vec::new();
        };
        let seq = self.next_seq();
        let mut parent_id = root_id;
        let mut matched = Vec::new();
        for chunk in tokens.chunks_exact(self.page_size) {
            let key = MemoryPageKey {
                parent_id,
                page_tokens: chunk.to_vec(),
            };
            let Some(&id) = self.key_to_id.get(&key) else {
                break;
            };
            if let Some(entry) = self.entries.get_mut(&id) {
                if entry.child_count == 0 {
                    self.leaves.remove(&(entry.last_access_seq, id));
                    self.leaves.insert((seq, id));
                }
                entry.last_access_seq = seq;
                matched.push(Arc::clone(&entry.memory_bf16));
                parent_id = id;
            } else {
                break;
            }
        }
        matched
    }

    /// Store `tokens.len() / page_size` page-aligned BF16 slices from `memory_bytes`.
    fn store_pages(&mut self, namespace: &Namespace, tokens: &[u32], memory_bytes: &[u8]) {
        let page_bytes = self.page_bytes();
        let page_count = tokens.len() / self.page_size;
        if (page_bytes as u64) > self.max_bytes {
            if !self.budget_warned {
                self.budget_warned = true;
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = "clef",
                    "Clef BF16 memory prefix cache disabled: single page ({page_bytes} B) exceeds configured budget ({} B)",
                    self.max_bytes
                );
            }
            return;
        }
        if page_count == 0
            || page_bytes == 0
            || memory_bytes.len() < page_count.saturating_mul(page_bytes)
        {
            return;
        }

        let root_id = match self.roots.get(namespace).copied() {
            Some(id) => id,
            None => {
                let id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1);
                self.roots.insert(namespace.clone(), id);
                id
            }
        };

        let seq = self.next_seq();
        let mut parent_id = root_id;
        let mut protected: HashSet<u64> = HashSet::with_capacity(page_count);
        for page_idx in 0..page_count {
            let tok_slice = &tokens[page_idx * self.page_size..(page_idx + 1) * self.page_size];
            let key = MemoryPageKey {
                parent_id,
                page_tokens: tok_slice.to_vec(),
            };
            if let Some(&existing_id) = self.key_to_id.get(&key) {
                if let Some(entry) = self.entries.get_mut(&existing_id) {
                    if entry.child_count == 0 {
                        self.leaves.remove(&(entry.last_access_seq, existing_id));
                        self.leaves.insert((seq, existing_id));
                    }
                    entry.last_access_seq = seq;
                }
                protected.insert(existing_id);
                parent_id = existing_id;
                continue;
            }

            let incoming = page_bytes as u64;
            while self.live_bytes.saturating_add(incoming) > self.max_bytes {
                if !self.evict_one_leaf(&protected) {
                    return;
                }
            }

            let byte_start = page_idx * page_bytes;
            let payload: Arc<[u8]> = Arc::from(&memory_bytes[byte_start..byte_start + page_bytes]);
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            if let Some(parent_entry) = self.entries.get_mut(&parent_id) {
                if parent_entry.child_count == 0 {
                    self.leaves
                        .remove(&(parent_entry.last_access_seq, parent_id));
                }
                parent_entry.child_count = parent_entry.child_count.saturating_add(1);
            }
            self.key_to_id.insert(key.clone(), id);
            self.entries.insert(
                id,
                MemoryPageEntry {
                    id,
                    key,
                    memory_bf16: payload,
                    last_access_seq: seq,
                    child_count: 0,
                },
            );
            self.leaves.insert((seq, id));
            self.live_bytes = self.live_bytes.saturating_add(incoming);
            protected.insert(id);
            parent_id = id;
        }
    }

    fn evict_one_leaf(&mut self, protected: &HashSet<u64>) -> bool {
        let victim = self
            .leaves
            .iter()
            .copied()
            .find(|&(_, id)| !protected.contains(&id));
        let Some((victim_seq, victim_id)) = victim else {
            return false;
        };
        self.leaves.remove(&(victim_seq, victim_id));
        if let Some(removed) = self.entries.remove(&victim_id) {
            self.key_to_id.remove(&removed.key);
            self.live_bytes = self
                .live_bytes
                .saturating_sub(removed.memory_bf16.len() as u64);
            if let Some(parent) = self.entries.get_mut(&removed.key.parent_id) {
                parent.child_count = parent.child_count.saturating_sub(1);
                if parent.child_count == 0 {
                    self.leaves.insert((parent.last_access_seq, parent.id));
                }
            }
            return true;
        }
        false
    }

    fn evict_fraction(&mut self, fraction: f32) {
        if self.live_bytes == 0 || fraction <= 0.0 {
            return;
        }
        if fraction >= 1.0 {
            self.evict_all();
            return;
        }
        let target_reclaim = ((self.live_bytes as f64) * f64::from(fraction)).ceil() as u64;
        let target_live = self.live_bytes.saturating_sub(target_reclaim.max(1));
        let empty = HashSet::new();
        while self.live_bytes > target_live {
            if !self.evict_one_leaf(&empty) {
                break;
            }
        }
    }

    fn evict_all(&mut self) {
        self.roots.clear();
        self.key_to_id.clear();
        self.entries.clear();
        self.leaves.clear();
        self.live_bytes = 0;
    }
}

// ---------------------------------------------------------------------------
// Pre-encoded decision job (decoded & tokenized on the caller thread)
// ---------------------------------------------------------------------------

struct PreparedImage {
    plan: VisualPlan,
    rgb: DecodedRgb,
}

struct PreparedDecision {
    model_name: String,
    record: EncodedRecord,
    score_legends: Vec<Option<Vec<(String, Value)>>>,
    images: Vec<PreparedImage>,
    position_table: Option<PositionTable>,
    /// `(pad_start, pad_end, image_index)` spans for `<|image_pad|>` tokens.
    visual_pad_spans: Vec<(usize, usize, usize)>,
    /// Visual-scoped namespace salt computed strictly over spans with `span.end <= schema_offset`.
    namespace_salt: String,
    /// Cohort hash over `input_ids[..schema_offset]` for LPM burst ordering.
    cohort_hash: u64,
}

#[derive(Debug, Clone, Copy)]
enum ClefSegment {
    Text {
        start: usize,
        end: usize,
    },
    Visual {
        start: usize,
        end: usize,
        image_index: usize,
    },
}

fn build_segments(
    total_len: usize,
    visual_pad_spans: &[(usize, usize, usize)],
) -> Vec<ClefSegment> {
    let mut segments = Vec::with_capacity(visual_pad_spans.len() * 2 + 1);
    let mut cursor = 0usize;
    for &(vis_start, vis_end, image_index) in visual_pad_spans {
        if vis_start > cursor {
            segments.push(ClefSegment::Text {
                start: cursor,
                end: vis_start,
            });
        }
        if vis_end > vis_start {
            segments.push(ClefSegment::Visual {
                start: vis_start,
                end: vis_end,
                image_index,
            });
        }
        cursor = vis_end;
    }
    if cursor < total_len {
        segments.push(ClefSegment::Text {
            start: cursor,
            end: total_len,
        });
    }
    segments
}

fn map_joint_schema_error(error: JointSchemaError) -> GenerationError {
    match error {
        JointSchemaError::InvalidRequest(msg) => GenerationError::InvalidRequest(msg),
        JointSchemaError::PromptTooLong {
            fixed_tokens,
            max_length,
        } => GenerationError::PromptTooLong {
            prompt_tokens: fixed_tokens,
            context: max_length,
        },
        other => GenerationError::Device(other.to_string()),
    }
}

enum ClefTokenizer {
    Qwen3_5(Tokenizer),
    Qwen4(Qwen4Tokenizer),
}

impl ClefTokenizer {
    /// Encode a prompt fragment for `joint_schema::encode_record`, matching
    /// Hugging Face `tokenizer(text, add_special_tokens=False)` (recognizing
    /// added/special control tokens such as `<|im_start|>`, `<|im_end|>`,
    /// `<think>`, and `</think>` without injecting BOS/EOS).
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        match self {
            Self::Qwen3_5(tok) => tok.encode(text).map_err(|err| err.to_string()),
            Self::Qwen4(tok) => tok.encode(text).map_err(|err| err.to_string()),
        }
    }
}

fn prepare_decision_request(
    request: DecisionRequest,
    tokenizer: &ClefTokenizer,
    visual_facts: &Result<VisualSurfaceFacts, String>,
    context: usize,
    max_images: usize,
    base_salt: &str,
) -> Result<PreparedDecision, GenerationError> {
    if request.questions.is_empty() {
        return Err(GenerationError::InvalidRequest(
            "questions must contain at least one entry".to_string(),
        ));
    }

    let effective_max_length = match request.max_length {
        Some(0) => {
            return Err(GenerationError::InvalidRequest(
                "max_length must be greater than zero".to_string(),
            ));
        }
        Some(requested) => requested.min(context),
        None => context,
    };

    let score_legends: Vec<Option<Vec<(String, Value)>>> = request
        .questions
        .iter()
        .map(|(_, spec)| match spec {
            QuestionSpec::Score { criteria, .. } => Some(
                criteria
                    .iter()
                    .enumerate()
                    .map(|(idx, val)| (idx.to_string(), val.clone()))
                    .collect(),
            ),
            _ => None,
        })
        .collect();

    let mut prepared_images = Vec::new();
    let mut image_placeholders = Vec::with_capacity(request.images.len());
    let mut asset_placeholders = Vec::with_capacity(request.assets.len());
    let mut request_limits = RequestLimits::default();

    if !request.images.is_empty() || !request.assets.is_empty() {
        let facts = visual_facts.as_ref().map_err(|reason| {
            GenerationError::Unsupported(format!(
                "this decision checkpoint does not support image inputs: {reason}"
            ))
        })?;
        let geometry = PatchGeometry::new(
            facts.patch_size,
            facts.temporal_patch_size,
            facts.spatial_merge_size,
        )
        .map_err(|error| {
            GenerationError::Device(format!("invalid visual patch geometry: {error}"))
        })?;
        request_limits =
            RequestLimits::for_geometry(max_images as u64, effective_max_length as u64, geometry);

        let mut decode_one = |bytes: &[u8]| -> Result<(usize, Vec<u32>), GenerationError> {
            let (width, height, rgb) = decode_to_rgb(bytes).map_err(|error| {
                GenerationError::InvalidRequest(format!("invalid image payload: {error}"))
            })?;
            let plan = VisualPlan::image(geometry, width, height).map_err(|error| {
                GenerationError::InvalidRequest(format!("image exceeds visual bounds: {error}"))
            })?;
            let merged_tokens = plan.merged_tokens().ok_or_else(|| {
                GenerationError::InvalidRequest("image produced zero visual tokens".to_string())
            })? as usize;
            let image_index = prepared_images.len();
            prepared_images.push(PreparedImage {
                plan,
                rgb: DecodedRgb { width, height, rgb },
            });
            let mut tokens = Vec::with_capacity(merged_tokens + 2);
            tokens.push(facts.vision_start_token_id);
            tokens.resize(merged_tokens + 1, facts.image_token_id);
            tokens.push(facts.vision_end_token_id);
            Ok((image_index, tokens))
        };

        for img_bytes in &request.images {
            let (image_index, tokens) = decode_one(img_bytes)?;
            image_placeholders.push(VisualPlaceholder {
                image_index,
                tokens,
            });
        }
        for asset in &request.assets {
            let (image_index, tokens) = decode_one(&asset.image_bytes)?;
            asset_placeholders.push(AssetPlaceholder {
                key: asset.key.clone(),
                placeholder: VisualPlaceholder {
                    image_index,
                    tokens,
                },
            });
        }

        let plans: Vec<VisualPlan> = prepared_images.iter().map(|img| img.plan.clone()).collect();
        vision::plan_request_with_limits(&plans, request_limits).map_err(|error| {
            GenerationError::InvalidRequest(format!("visual request exceeds limits: {error}"))
        })?;
    }

    let record = encode_record(
        &RecordInput {
            state: &request.state,
            questions: &request.questions,
            assets: &asset_placeholders,
            images: &image_placeholders,
            max_length: effective_max_length,
            max_state_tokens: request.max_state_tokens,
        },
        |text| tokenizer.encode(text),
    )
    .map_err(map_joint_schema_error)?;

    let (position_table, visual_pad_spans, namespace_salt) = if record.visual_spans.is_empty() {
        (None, Vec::new(), base_salt.to_string())
    } else {
        let facts = visual_facts.as_ref().map_err(|reason| {
            GenerationError::Unsupported(format!(
                "visual spans present without visual tower: {reason}"
            ))
        })?;
        let mut row_tokens = vec![RowToken::Text; record.input_ids.len()];
        let mut pos_spans = Vec::with_capacity(record.visual_spans.len());
        let mut pad_spans = Vec::with_capacity(record.visual_spans.len());
        for span in &record.visual_spans {
            if span.end < span.start + 3 || span.end > record.input_ids.len() {
                return Err(GenerationError::Device(format!(
                    "malformed visual span [{}..{}) for input length {}",
                    span.start,
                    span.end,
                    record.input_ids.len()
                )));
            }
            let pad_start = span.start + 1;
            let pad_end = span.end - 1;
            for slot in &mut row_tokens[pad_start..pad_end] {
                *slot = RowToken::Placeholder(PlaceholderKind::Image);
            }
            let img = prepared_images.get(span.image_index).ok_or_else(|| {
                GenerationError::Device(format!(
                    "visual span references missing image_index {}",
                    span.image_index
                ))
            })?;
            let g = img.plan.grid();
            pos_spans.push(VisionSpan {
                kind: PlaceholderKind::Image,
                grid: VisionGrid {
                    t: g.t,
                    h: g.h,
                    w: g.w,
                },
            });
            pad_spans.push((pad_start, pad_end, span.image_index));
        }

        let table = build_position_table_with_max_tokens(
            &row_tokens,
            &pos_spans,
            facts.spatial_merge_size,
            request_limits.max_merged_tokens,
        )
        .map_err(|error| {
            GenerationError::InvalidRequest(format!("cannot build visual position table: {error}"))
        })?;

        let salt_inputs: Vec<(VisualPlan, u32, u32, &[u8])> = prepared_images
            .iter()
            .map(|img| {
                (
                    img.plan.clone(),
                    img.rgb.width,
                    img.rgb.height,
                    img.rgb.rgb.as_slice(),
                )
            })
            .collect();
        let salt = compute_visual_prefix_salt(
            base_salt,
            &record.visual_spans,
            record.schema_offset,
            &salt_inputs,
            table.positions(),
        );
        (Some(table), pad_spans, salt)
    };

    let prefix_slice = &record.input_ids[..record.schema_offset.min(record.input_ids.len())];
    let cohort_hash = prefix_cohort_hash(&namespace_salt, prefix_slice);

    Ok(PreparedDecision {
        model_name: request.model,
        record,
        score_legends,
        images: prepared_images,
        position_table,
        visual_pad_spans,
        namespace_salt,
        cohort_hash,
    })
}

// ---------------------------------------------------------------------------
// Resident GPU state on the `"genie-clef"` execution thread
// ---------------------------------------------------------------------------

fn attributed_forward<R, E>(
    instrument: Option<&Arc<Instrument>>,
    kind: ForwardKind,
    rows: usize,
    body: impl FnOnce() -> Result<R, E>,
) -> Result<R, E> {
    let Some(instrument) = instrument else {
        return body();
    };
    let split = metal::attribution::split_mode();
    instrument.begin_forward(split);
    instrument.label(kind, rows);
    let setting = Setting {
        instrument: instrument.clone(),
        split,
        wait_each: split.is_split(),
    };
    let result = metal::attribution::with_setting(setting, body);
    if result.is_err() {
        instrument.abandon_forward();
    }
    result
}

struct Qwen3_5ClefResident {
    model: Model,
    head: JointSchemaHead,
    /// Grow-only buffer arena reused across prefix projection and `JointSchemaHead` forward.
    head_arena: JointHeadArena,
    prefix: Option<PrefixCache>,
    memory_cache: Option<MemoryPageStore>,
    cached_state_format: CachedStateFormat,
    visual_facts: Result<VisualSurfaceFacts, String>,
    tower_weights: Option<Arc<TowerWeights>>,
    uploaded_tower_weights: Option<Arc<UploadedWeights>>,
    visual_engine_cache: Option<VisualEngineCache>,
    vision_scratch: VisionScratchArena,
    /// Grow-only FP32 scratch for prefix chunks (`<= BLOCK_ROWS_LIMIT * hidden_size * 4`).
    chunk_hidden_f32: Option<Buffer>,
    /// Grow-only FP32 buffer for the schema tail (`[tail_rows, hidden_size]`).
    tail_hidden_f32: Option<Buffer>,
    /// Grow-only canonical BF16 `memory [T, width]` buffer (`2 KiB/token` at `width=1024`).
    memory_bf16: Option<Buffer>,
    /// Grow-only token-ID upload buffer for batched lexical `lm_head` gather.
    option_tokens_u32: Option<Buffer>,
    /// Grow-only FP32 gathered lexical embeddings `[total_option_tokens, hidden_size]`.
    gathered_options_f32: Option<Buffer>,
    memory_guard: MemoryGuard,
    attribution: Option<Arc<Instrument>>,
}

impl Qwen3_5ClefResident {
    fn ensure_buffer<'a>(
        slot: &'a mut Option<Buffer>,
        device: &Device,
        bytes: usize,
        label: &str,
    ) -> Result<&'a mut Buffer, GenerationError> {
        let bytes = bytes.max(16);
        let needs_alloc = slot.as_ref().is_none_or(|b| b.len() < bytes);
        if needs_alloc {
            *slot = Some(device.buffer(bytes).map_err(|error| {
                GenerationError::Device(format!("cannot allocate {label} ({bytes} B): {error}"))
            })?);
        }
        Ok(slot.as_mut().expect("buffer ensured"))
    }

    fn on_memory_pressure(&mut self) {
        if let Some(action) = self.memory_guard.enforce(self.prefix.as_mut()) {
            match action {
                ShedAction::TrimWarn(_) => {
                    if let Some(mem) = self.memory_cache.as_mut() {
                        mem.evict_fraction(0.25);
                    }
                }
                ShedAction::ClearCritical(_) => {
                    if let Some(mem) = self.memory_cache.as_mut() {
                        mem.evict_all();
                    }
                }
            }
        }
    }

    fn clear_memory_cache(&mut self) {
        if let Some(mem) = self.memory_cache.as_mut() {
            mem.evict_all();
        }
    }

    /// Cheap read-only 3-track prefix affinity probe for LPM burst ordering.
    fn prefix_matched_tokens_hint(&self, job: &PreparedDecision) -> usize {
        let (Some(prefix), Some(memory)) = (&self.prefix, &self.memory_cache) else {
            return 0;
        };
        let grid = prefix.config().grid();
        let max_depth = (job.record.schema_offset / grid) * grid;
        if max_depth == 0 {
            return 0;
        }
        let ns = prefix.derive_namespace(&job.namespace_salt);
        let slice = &job.record.input_ids[..max_depth];
        let kv_hint = prefix.match_depth_hint(&ns, slice);
        if kv_hint == 0 {
            return 0;
        }
        let mem_hint = memory.match_depth_hint(&ns, slice);
        kv_hint.min(mem_hint)
    }

    fn encode_or_cached_visual_features(
        &mut self,
        image: &PreparedImage,
    ) -> Result<Buffer, GenerationError> {
        // Check visual feature cache first.
        if let Some(engine_cache) = self.visual_engine_cache.as_mut() {
            let now_ms = cold_unix_ms();
            let key = visual_cache_key(engine_cache, &image.plan, &image.rgb);
            if let Some(lease) = engine_cache.lookup(&key, now_ms) {
                let cloned = engine_cache
                    .acquire_buffer(&lease)
                    .and_then(|buffer| buffer.as_metal_buffer().cloned());
                engine_cache.release(&lease);
                if let Some(buffer) = cloned {
                    return Ok(buffer);
                }
            }
        }

        let (Some(tower), Some(uploaded)) = (&self.tower_weights, &self.uploaded_tower_weights)
        else {
            return Err(GenerationError::Unsupported(
                "visual tower weights are not loaded on this resident".to_string(),
            ));
        };
        let produced = produce_visual_features_with_arena(
            self.model.device(),
            tower,
            uploaded,
            &image.plan,
            &image.rgb,
            None,
            Some(&mut self.vision_scratch),
        )?;
        let features = produced.features.ok_or_else(|| {
            GenerationError::Device("visual tower produced no feature buffer".to_string())
        })?;

        if let Some(engine_cache) = self.visual_engine_cache.as_mut() {
            let out_hidden = self
                .visual_facts
                .as_ref()
                .map_or(tower.out_hidden_size, |f| f.out_hidden_size);
            let bytes_in = (produced.merged_rows as u64)
                .saturating_mul(out_hidden as u64)
                .saturating_mul(4);
            let key = visual_cache_key(engine_cache, &image.plan, &image.rgb);
            let buf_arc: Arc<dyn crate::visual_cache::VisualFeatureBuffer> =
                Arc::new(MetalVisualFeatureBuffer::new(
                    bytes_in,
                    key.identity.clone(),
                    Arc::new(features.clone()),
                ));
            let _ = engine_cache.try_publish(key, buf_arc, bytes_in, cold_unix_ms());
        }

        Ok(features)
    }

    fn execute(
        &mut self,
        prepared: PreparedDecision,
        cancel: &AtomicBool,
    ) -> Result<DecisionResponse, GenerationError> {
        if cancel.load(Ordering::Acquire) {
            return Err(GenerationError::Cancelled);
        }

        // Guarantee model KV pages are always released back to KvPagePool on
        // success, error, or mid-chunk cancellation.
        let result = self.execute_inner(&prepared, cancel);
        self.model.reset();
        result
    }

    fn execute_inner(
        &mut self,
        prepared: &PreparedDecision,
        cancel: &AtomicBool,
    ) -> Result<DecisionResponse, GenerationError> {
        let record = &prepared.record;
        let total_seq_len = record.input_ids.len();
        let hidden_size = self.model.config().hidden_size;
        let head_width = self.head.config().width;
        let mem_row_bytes = self.head.memory_row_bytes();

        if total_seq_len == 0 {
            return Err(GenerationError::InvalidRequest(
                "encoded decision record is empty".to_string(),
            ));
        }

        self.model.reset();

        // 1. Determine cacheable boundaries strictly <= floor_to_page(schema_offset).
        let (max_cacheable_depth, system_prompt_depth, page_size, grid) =
            if let Some(prefix) = &self.prefix {
                let ps = prefix.config().page_size();
                let g = prefix.config().grid();
                let cap = record.schema_offset.min(total_seq_len.saturating_sub(1));
                let max_d = (cap / g) * g;
                let sys_d = (record.prefix_len / g) * g;
                (max_d, sys_d, ps, g)
            } else {
                (0, 0, 0, 0)
            };

        let kv_page_size = self.model.kv_page_size().max(1);
        let tail_start_row = if self.prefix.is_some() {
            max_cacheable_depth.min(record.schema_offset)
        } else {
            (record.schema_offset / kv_page_size) * kv_page_size
        };
        let tail_rows = total_seq_len - tail_start_row;

        // 2. Allocate / reuse canonical BF16 memory and FP32 tail + chunk scratch buffers.
        let memory_bytes_needed = total_seq_len
            .checked_mul(mem_row_bytes)
            .ok_or_else(|| GenerationError::Device("memory_bf16 byte size overflow".to_string()))?;
        let tail_bytes_needed = tail_rows
            .checked_mul(hidden_size)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                GenerationError::Device("tail_hidden_f32 byte size overflow".to_string())
            })?;
        let chunk_rows_cap = tail_start_row.clamp(1, BLOCK_ROWS_LIMIT);
        let chunk_bytes_needed = chunk_rows_cap
            .checked_mul(hidden_size)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                GenerationError::Device("chunk_hidden_f32 byte size overflow".to_string())
            })?;

        {
            let device = self.model.device();
            Self::ensure_buffer(
                &mut self.memory_bf16,
                device,
                memory_bytes_needed,
                "memory_bf16",
            )?;
            Self::ensure_buffer(
                &mut self.tail_hidden_f32,
                device,
                tail_bytes_needed,
                "tail_hidden_f32",
            )?;
            Self::ensure_buffer(
                &mut self.chunk_hidden_f32,
                device,
                chunk_bytes_needed,
                "chunk_hidden_f32",
            )?;
        }

        // 3. Coherent 3-track (KV, GDN, memory) lookup & restore.
        let now_ms = cold_unix_ms();
        let mut reuse = ReuseTelemetry::default();
        let mut applied_depth = 0usize;
        let namespace = self
            .prefix
            .as_ref()
            .map(|p| p.derive_namespace(&prepared.namespace_salt));

        if let (Some(ns), Some(prefix), Some(memory_store)) = (
            namespace.as_ref(),
            self.prefix.as_mut(),
            self.memory_cache.as_mut(),
        ) {
            if max_cacheable_depth > 0 {
                let cache_slice = &record.input_ids[..max_cacheable_depth];
                let mem_pages = memory_store.match_prefix(ns, cache_slice);
                let mem_depth = mem_pages.len() * page_size;

                let prefix_match = prefix.match_with_cold(ns, cache_slice, now_ms);
                let gdn_depth = prefix_match.snapshot_depth().unwrap_or(0);

                // Clamp restore depth strictly to where ALL THREE tracks (KV, GDN, memory) exist.
                let restored_result: Option<(ReuseTelemetry, usize)> = if gdn_depth > 0
                    && mem_depth >= gdn_depth
                {
                    let mut guard = prefix.begin(ns, &prefix_match);
                    match prefix.restore(&mut self.model, &prefix_match) {
                        Ok(tel) => {
                            let _ = guard.settle(prefix);
                            Some((tel, tel.restored))
                        }
                        Err(_) => {
                            let _ = guard.abort(prefix);
                            self.model.reset();
                            None
                        }
                    }
                } else if gdn_depth > 0 && mem_depth > 0 {
                    // Memory track was partially evicted below `gdn_depth`: re-match
                    // `PrefixCache` strictly at `<= mem_depth` to find the deepest
                    // coherent 3-track boundary.
                    let clamped = (mem_depth / grid) * grid;
                    if clamped > 0 {
                        let sub_match = prefix.match_prefix(ns, &cache_slice[..clamped], now_ms);
                        let sub_gdn = sub_match.snapshot_depth().unwrap_or(0);
                        if sub_gdn > 0 && sub_gdn <= mem_depth {
                            let mut guard = prefix.begin(ns, &sub_match);
                            match prefix.restore(&mut self.model, &sub_match) {
                                Ok(tel) => {
                                    let _ = guard.settle(prefix);
                                    Some((tel, tel.restored))
                                }
                                Err(_) => {
                                    let _ = guard.abort(prefix);
                                    self.model.reset();
                                    None
                                }
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some((tel, depth)) = restored_result {
                    if depth > 0 {
                        // Copy cached canonical BF16 memory pages `[0..depth]` into `memory_bf16`.
                        let mem_buf = self.memory_bf16.as_mut().expect("memory_bf16 allocated");
                        let page_bytes = page_size * mem_row_bytes;
                        let pages_needed = depth / page_size;
                        for (page_idx, page_bytes_arc) in
                            mem_pages.iter().take(pages_needed).enumerate()
                        {
                            mem_buf
                                .write_range(page_idx * page_bytes, page_bytes_arc)
                                .map_err(|error| {
                                    GenerationError::Device(format!(
                                        "cannot copy cached BF16 memory page {page_idx}: {error}"
                                    ))
                                })?;
                        }
                        if let Some(table) = prepared.position_table.as_ref() {
                            let rotary = checkpoint_rotary_offset_at(
                                Some(table),
                                &prepared.visual_pad_spans,
                                depth,
                            );
                            self.model.set_rotary_offset(rotary);
                        }
                        applied_depth = depth;
                        reuse = tel;
                    }
                }
            }
        }

        // 4. Run chunked post-final_norm prefill from `applied_depth..total_seq_len`,
        //    immediately projecting prefix chunks into BF16 `memory_bf16` and keeping
        //    FP32 post-norm states ONLY for `[tail_start_row..total_seq_len)`.
        let segments = build_segments(total_seq_len, &prepared.visual_pad_spans);

        // Captured intermediate GDN checkpoints (e.g. shared system prompt) and the
        // final `max_cacheable_depth` snapshot + zero-copy physical KV pages.
        let mut captured_system_gdn: Option<(usize, qwen3_5::prefix::GatedDelta)> = None;
        let mut captured_full: Option<(
            usize,
            Vec<cache::page::PageRef>,
            qwen3_5::prefix::GatedDelta,
        )> = None;

        let want_system_ckpt = self.prefix.is_some()
            && system_prompt_depth > applied_depth
            && system_prompt_depth < max_cacheable_depth;
        let want_full_ckpt = self.prefix.is_some() && max_cacheable_depth > applied_depth;

        let mut cached_visual_buffers: HashMap<usize, Buffer> = HashMap::new();

        for segment in segments {
            match segment {
                ClefSegment::Text { start, end } => {
                    let mut cursor = start.max(applied_depth);
                    while cursor < end {
                        if cancel.load(Ordering::Acquire) {
                            return Err(GenerationError::Cancelled);
                        }

                        // Stop cleanly at `tail_start_row` (which equals `max_cacheable_depth`
                        // when prefix cache is enabled) so prefix chunks write into
                        // `chunk_hidden_f32` and tail chunks write into `tail_hidden_f32`.
                        let seg_cap = if cursor < tail_start_row {
                            end.min(tail_start_row)
                        } else {
                            end
                        };
                        let rows = (seg_cap - cursor).min(BLOCK_ROWS_LIMIT);
                        let chunk_end = cursor + rows;

                        if let Some(table) = prepared.position_table.as_ref() {
                            let rotary = text_run_rotary_offset(table, cursor);
                            self.model.set_rotary_offset(rotary);
                        }

                        let tokens = &record.input_ids[cursor..chunk_end];
                        let mut ckpt_rows = Vec::new();
                        if want_system_ckpt
                            && captured_system_gdn.is_none()
                            && system_prompt_depth > cursor
                            && system_prompt_depth <= chunk_end
                        {
                            ckpt_rows.push(system_prompt_depth - cursor);
                        }

                        let is_tail = cursor >= tail_start_row;
                        let dst_row_offset = if is_tail { cursor - tail_start_row } else { 0 };
                        let head_width = self.head.config().width;
                        let fuse_prefix_projection = !is_tail
                            && ckpt_rows.is_empty()
                            && ((cursor * head_width) & 1) == 0
                            && ((rows * head_width) & 1) == 0;

                        let instrument = self.attribution.as_ref();
                        let fmt = self.cached_state_format;
                        if fuse_prefix_projection {
                            let dst_buf = self.chunk_hidden_f32.as_ref().expect("chunk_hidden_f32");
                            let mem_buf = self.memory_bf16.as_ref().expect("memory_bf16");
                            let head = &self.head;
                            let head_arena = &mut self.head_arena;
                            let model = &mut self.model;
                            let mut tail_err: Option<JointSchemaError> = None;
                            let res = attributed_forward(
                                instrument,
                                ForwardKind::PrefillBlock,
                                rows,
                                || {
                                    model.forward_block_post_norm_with_tail(
                                        tokens,
                                        dst_buf,
                                        0,
                                        |enc, dst_view| {
                                            head.encode_project_hidden_slice_to_memory(
                                                enc, head_arena, dst_view, 0, rows, mem_buf, cursor,
                                            )
                                            .map_err(
                                                |err| {
                                                    let msg = err.to_string();
                                                    tail_err = Some(err);
                                                    metal::nn::GpuError::Encode(msg)
                                                },
                                            )
                                        },
                                    )
                                },
                            );
                            if let Some(err) = tail_err {
                                return Err(map_joint_schema_error(err));
                            }
                            res.map_err(|error| GenerationError::Device(error.to_string()))?;
                        } else {
                            let dst_buf = if is_tail {
                                self.tail_hidden_f32.as_ref().expect("tail_hidden_f32")
                            } else {
                                self.chunk_hidden_f32.as_ref().expect("chunk_hidden_f32")
                            };
                            attributed_forward(instrument, ForwardKind::PrefillBlock, rows, || {
                                if ckpt_rows.is_empty() {
                                    self.model.forward_block_post_norm(
                                        tokens,
                                        dst_buf,
                                        dst_row_offset,
                                    )
                                } else {
                                    self.model.forward_block_post_norm_with_checkpoints(
                                        tokens,
                                        dst_buf,
                                        dst_row_offset,
                                        fmt,
                                        &ckpt_rows,
                                    )
                                }
                            })
                            .map_err(|error| GenerationError::Device(error.to_string()))?;

                            if !ckpt_rows.is_empty() {
                                if let Some(delta) = self.model.read_text_gdn_checkpoint(0) {
                                    captured_system_gdn = Some((system_prompt_depth, delta));
                                }
                            }

                            // Project unfused prefix chunks (e.g. GDN checkpoint chunks or
                            // odd-width edge cases) into canonical BF16 memory; tail chunks
                            // are deferred to the coalesced post-prefill setup encoder.
                            if !is_tail {
                                let mem_buf = self.memory_bf16.as_ref().expect("memory_bf16");
                                let device = self.model.device();
                                self.head
                                    .project_hidden_slice_to_memory_into(
                                        device,
                                        &mut self.head_arena,
                                        self.chunk_hidden_f32.as_ref().expect("chunk_hidden_f32"),
                                        0,
                                        rows,
                                        mem_buf,
                                        cursor,
                                    )
                                    .map_err(map_joint_schema_error)?;
                            }
                        }

                        cursor = chunk_end;

                        // Capture full prefix checkpoint right when we reach `max_cacheable_depth`.
                        if want_full_ckpt
                            && captured_full.is_none()
                            && cursor == max_cacheable_depth
                        {
                            if let Some(prefix) = &self.prefix {
                                let page_count = max_cacheable_depth / page_size;
                                let mut pages = Vec::with_capacity(page_count);
                                let mut ok = true;
                                for p in 0..page_count {
                                    match prefix.capture_page(&self.model, p) {
                                        Ok(page) => pages.push(page),
                                        Err(_) => {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if ok {
                                    if let Ok(delta) = qwen3_5::prefix::capture_gated_delta(
                                        &self.model,
                                        prefix.layout(),
                                    ) {
                                        captured_full = Some((max_cacheable_depth, pages, delta));
                                    }
                                }
                            }
                        }
                    }
                }
                ClefSegment::Visual {
                    start,
                    end,
                    image_index,
                } => {
                    let mut cursor = start.max(applied_depth);
                    if cursor >= end {
                        continue;
                    }
                    if cancel.load(Ordering::Acquire) {
                        return Err(GenerationError::Cancelled);
                    }
                    let table = prepared.position_table.as_ref().ok_or_else(|| {
                        GenerationError::Device(
                            "missing visual PositionTable for visual segment".to_string(),
                        )
                    })?;
                    let vis_buf = if let Some(existing) = cached_visual_buffers.get(&image_index) {
                        existing.clone()
                    } else {
                        let image = prepared.images.get(image_index).ok_or_else(|| {
                            GenerationError::Device(format!(
                                "missing PreparedImage for image_index {image_index}"
                            ))
                        })?;
                        let buf = self.encode_or_cached_visual_features(image)?;
                        cached_visual_buffers.insert(image_index, buf.clone());
                        buf
                    };

                    while cursor < end {
                        if cancel.load(Ordering::Acquire) {
                            return Err(GenerationError::Cancelled);
                        }
                        let mut seg_cap = if cursor < tail_start_row {
                            end.min(tail_start_row)
                        } else {
                            end
                        };
                        if want_system_ckpt
                            && captured_system_gdn.is_none()
                            && system_prompt_depth > cursor
                            && system_prompt_depth < seg_cap
                        {
                            seg_cap = system_prompt_depth;
                        }
                        let rows = (seg_cap - cursor).min(BLOCK_ROWS_LIMIT);
                        let chunk_end = cursor + rows;
                        let span_rotary = checkpoint_rotary_offset_at(
                            Some(table),
                            &prepared.visual_pad_spans,
                            cursor,
                        );
                        self.model.set_rotary_offset(span_rotary);

                        let tokens = &record.input_ids[cursor..chunk_end];
                        let feature_row_offset = cursor - start;
                        let is_tail = cursor >= tail_start_row;
                        let dst_row_offset = if is_tail { cursor - tail_start_row } else { 0 };
                        let dst_buf = if is_tail {
                            self.tail_hidden_f32.as_ref().expect("tail_hidden_f32")
                        } else {
                            self.chunk_hidden_f32.as_ref().expect("chunk_hidden_f32")
                        };

                        let instrument = self.attribution.as_ref();
                        attributed_forward(instrument, ForwardKind::PrefillBlock, rows, || {
                            self.model.forward_visual_block_post_norm_slice(
                                tokens,
                                table.positions(),
                                &vis_buf,
                                feature_row_offset,
                                dst_buf,
                                dst_row_offset,
                            )
                        })
                        .map_err(|error| GenerationError::Device(error.to_string()))?;

                        if !is_tail {
                            let mem_buf = self.memory_bf16.as_ref().expect("memory_bf16");
                            let device = self.model.device();
                            self.head
                                .project_hidden_slice_to_memory_into(
                                    device,
                                    &mut self.head_arena,
                                    self.chunk_hidden_f32.as_ref().expect("chunk_hidden_f32"),
                                    0,
                                    rows,
                                    mem_buf,
                                    cursor,
                                )
                                .map_err(map_joint_schema_error)?;
                        }

                        cursor = chunk_end;

                        if want_system_ckpt
                            && captured_system_gdn.is_none()
                            && cursor == system_prompt_depth
                        {
                            if let Some(prefix) = &self.prefix {
                                if let Ok(delta) = qwen3_5::prefix::capture_gated_delta(
                                    &self.model,
                                    prefix.layout(),
                                ) {
                                    captured_system_gdn = Some((system_prompt_depth, delta));
                                }
                            }
                        }
                        if want_full_ckpt
                            && captured_full.is_none()
                            && cursor == max_cacheable_depth
                        {
                            if let Some(prefix) = &self.prefix {
                                let page_count = max_cacheable_depth / page_size;
                                let mut pages = Vec::with_capacity(page_count);
                                let mut ok = true;
                                for p in 0..page_count {
                                    match prefix.capture_page(&self.model, p) {
                                        Ok(page) => pages.push(page),
                                        Err(_) => {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if ok {
                                    if let Ok(delta) = qwen3_5::prefix::capture_gated_delta(
                                        &self.model,
                                        prefix.layout(),
                                    ) {
                                        captured_full = Some((max_cacheable_depth, pages, delta));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if cancel.load(Ordering::Acquire) {
            return Err(GenerationError::Cancelled);
        }

        // 5. Store captured prefix tracks coherently into (PrefixCache, MemoryPageStore).
        if let (Some(ns), Some(prefix), Some(memory_store)) = (
            namespace.as_ref(),
            self.prefix.as_mut(),
            self.memory_cache.as_mut(),
        ) {
            let store_now = cold_unix_ms();
            if let Some((depth, pages, delta)) = captured_full {
                let prefix_tokens = &record.input_ids[..depth];
                if let Ok(snapshot) = prefix.pack_snapshot(depth, delta) {
                    if prefix
                        .store(ns, prefix_tokens, &pages, Some(snapshot), store_now)
                        .is_ok()
                    {
                        reuse.stored = depth;
                        if let Some((sys_depth, sys_delta)) = captured_system_gdn {
                            if let Ok(sys_snap) = prefix.pack_snapshot(sys_depth, sys_delta) {
                                let _ = prefix.attach_checkpoint(
                                    ns,
                                    prefix_tokens,
                                    sys_snap,
                                    store_now,
                                );
                            }
                        }
                        if prefix.has_cold() {
                            if let Err(err) = prefix.persist_to_cold(ns, prefix_tokens, store_now) {
                                if !cold_refusal_is_ordinary(&err) {
                                    metal::log_warn!(
                                        metal::log::LogDomain::Cache,
                                        model = "clef",
                                        "cold persist failed: {err}"
                                    );
                                }
                            }
                        }
                    }
                }
                // Always populate the BF16 memory track up to `depth`.
                let mem_bytes = self.memory_bf16.as_ref().expect("memory_bf16").as_bytes();
                let slice_len = depth * mem_row_bytes;
                if mem_bytes.len() >= slice_len {
                    memory_store.store_pages(ns, prefix_tokens, &mem_bytes[..slice_len]);
                }
            } else if max_cacheable_depth > 0 {
                // Even if `(KV, GDN)` was already resident, ensure `memory_store` holds
                // all pages up to `max_cacheable_depth` (e.g. after partial eviction).
                let mem_bytes = self.memory_bf16.as_ref().expect("memory_bf16").as_bytes();
                let slice_len = max_cacheable_depth * mem_row_bytes;
                if mem_bytes.len() >= slice_len {
                    memory_store.store_pages(
                        ns,
                        &record.input_ids[..max_cacheable_depth],
                        &mem_bytes[..slice_len],
                    );
                }
            }
        }

        // 6. Coalesce post-prefill setup into ONE GPU command buffer:
        //    tail `hidden_norm` + tail `memory_projection` + `memory` BF16->F32 decode
        //    + batched `lm_head` lexical gather (ZERO per-request MTLBuffer allocs after warmup).
        let (option_token_ids, option_token_counts) =
            collect_option_token_ids(&record.input_ids, &record.questions)
                .map_err(map_joint_schema_error)?;
        let gather_rows = option_token_ids.len();
        let opt_tok_bytes = gather_rows
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| GenerationError::Device("option_tokens byte overflow".to_string()))?;
        let gathered_bytes = gather_rows
            .checked_mul(hidden_size)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| GenerationError::Device("gathered_options byte overflow".to_string()))?;

        {
            let device = self.model.device();
            let opt_tok_buf = Self::ensure_buffer(
                &mut self.option_tokens_u32,
                device,
                opt_tok_bytes,
                "option_tokens_u32",
            )?;
            opt_tok_buf.write_u32(&option_token_ids).map_err(|error| {
                GenerationError::Device(format!("write option tokens: {error}"))
            })?;
            Self::ensure_buffer(
                &mut self.gathered_options_f32,
                device,
                gathered_bytes,
                "gathered_options_f32",
            )?;
        }

        let device = self.model.device();
        let instrument = self.attribution.as_ref();
        let (gpu_encoded, gpu_decoded) = attributed_forward(
            instrument,
            ForwardKind::PrefillBlock,
            tail_rows,
            || -> Result<(bool, bool), GenerationError> {
                let encoder = device
                    .encode()
                    .map_err(|error| GenerationError::Device(format!("encode setup: {error}")))?;
                let mem_buf = self.memory_bf16.as_ref().expect("memory_bf16");
                let tail_buf = self.tail_hidden_f32.as_ref().expect("tail_hidden_f32");
                let (gpu_encoded, gpu_decoded) = self
                    .head
                    .encode_tail_setup(
                        &encoder,
                        &mut self.head_arena,
                        tail_buf,
                        tail_start_row,
                        tail_rows,
                        mem_buf,
                        total_seq_len,
                    )
                    .map_err(map_joint_schema_error)?;

                let opt_tok_ref = self.option_tokens_u32.as_ref().expect("option_tokens_u32");
                let gathered_ref = self
                    .gathered_options_f32
                    .as_ref()
                    .expect("gathered_options_f32");
                self.model
                    .encode_lm_head_gather(&encoder, opt_tok_ref, gathered_ref, gather_rows)
                    .map_err(|error| GenerationError::Device(format!("lm_head gather: {error}")))?;
                encoder
                    .finish()
                    .map_err(|error| GenerationError::Device(format!("finish setup: {error}")))?;
                Ok((gpu_encoded, gpu_decoded))
            },
        )?;

        if !gpu_encoded {
            let mem_buf = self.memory_bf16.as_mut().expect("memory_bf16");
            self.head
                .finish_tail_memory_bf16_cpu(
                    device,
                    &self.head_arena,
                    tail_rows,
                    mem_buf,
                    tail_start_row,
                )
                .map_err(map_joint_schema_error)?;
        }

        pool_lexical_option_embeddings_into(
            &mut self.head_arena,
            device,
            self.gathered_options_f32
                .as_ref()
                .expect("gathered_options_f32"),
            &option_token_counts,
            hidden_size,
        )
        .map_err(map_joint_schema_error)?;

        // 7. Run JointSchemaHead forward reusing `head_arena` and precomputed `norm_tail` / `memory_f32`.
        let lexical_buf = self
            .head_arena
            .lexical_options_buf()
            .expect("lexical_options_buf")
            .clone();
        let norm_tail_buf = self.head_arena.norm_tail().expect("norm_tail").clone();
        let precomputed_memory_f32 =
            gpu_decoded.then(|| self.head_arena.memory_f32().expect("memory_f32").clone());
        let logits = attributed_forward(instrument, ForwardKind::PrefillBlock, head_width, || {
            self.head.forward_with_memory_into(
                device,
                &mut self.head_arena,
                self.memory_bf16.as_ref().expect("memory_bf16"),
                total_seq_len,
                self.tail_hidden_f32.as_ref().expect("tail_hidden_f32"),
                tail_start_row,
                tail_rows,
                &lexical_buf,
                &record.questions,
                Some(&norm_tail_buf),
                precomputed_memory_f32.as_ref(),
            )
        })
        .map_err(map_joint_schema_error)?;

        // 8. Convert raw logits -> full-precision FP64 probabilities -> typed answers.
        let answers = build_decision_answers(&record.questions, &logits, &prepared.score_legends)?;

        Ok(DecisionResponse {
            model: prepared.model_name.clone(),
            answers,
            input_tokens: total_seq_len,
            output_tokens: 0,
            logits,
            reuse,
            schema_offset: record.schema_offset,
        })
    }
}

// ---------------------------------------------------------------------------
// Qwen4-MoE Clef Resident (`qwen4_moe` + `JointSchemaHead` + 4-track cache)
// ---------------------------------------------------------------------------

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn lcm_usize(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        return 0;
    }
    (a / gcd_usize(a, b)).saturating_mul(b)
}

fn qwen4_visual_surface_facts(cfg: &Qwen4Config) -> Result<VisualSurfaceFacts, String> {
    let vc = cfg
        .vision
        .as_ref()
        .ok_or_else(|| "Qwen4 checkpoint has no vision_config".to_string())?;
    let to_u32 = |name: &str, value: usize| {
        u32::try_from(value).map_err(|_| format!("vision_config.{name} ({value}) exceeds u32"))
    };
    Ok(VisualSurfaceFacts {
        patch_size: to_u32("patch_size", vc.patch_size)?,
        temporal_patch_size: to_u32("temporal_patch_size", vc.temporal_patch_size)?,
        spatial_merge_size: to_u32("spatial_merge_size", vc.spatial_merge_size)?,
        image_token_id: cfg.image_token_id,
        video_token_id: cfg.video_token_id,
        vision_start_token_id: cfg.vision_start_token_id,
        vision_end_token_id: cfg.vision_end_token_id,
        out_hidden_size: vc.out_hidden_size,
    })
}

fn qwen4_visual_cache_key(
    engine_cache: &VisualEngineCache,
    facts: &VisualSurfaceFacts,
    plan: &VisualPlan,
    rgb: &DecodedRgb,
) -> cache::visual::VisualCacheKey {
    let grid = plan.grid();
    let geometry = cache::visual::VisualGeometrySummary {
        rgb_width: rgb.width,
        rgb_height: rgb.height,
        grid_t: grid.t,
        grid_h: grid.h,
        grid_w: grid.w,
    };
    let preprocessing = cache::visual::VisualPreprocessing {
        patch_size: facts.patch_size,
        temporal_patch_size: facts.temporal_patch_size,
        spatial_merge_size: facts.spatial_merge_size,
        image_token_id: facts.image_token_id,
        video_token_id: facts.video_token_id,
        vision_start_token_id: facts.vision_start_token_id,
        vision_end_token_id: facts.vision_end_token_id,
    };
    engine_cache.make_key(qwen4::MODEL_TYPE, &preprocessing, geometry, &rgb.rgb)
}

fn resolve_qwen4_clef_ple_cache_rows(
    directory: &Path,
    cfg: &Qwen4Config,
    context: usize,
    kv_format: metal::kv_pool::KvFormat,
) -> usize {
    let working_set = Device::open(&[])
        .ok()
        .map(|d| d.recommended_max_working_set_bytes())
        .unwrap_or(0);
    if working_set == 0 {
        return TIGHT_UMA_PLE_CACHE_ROWS;
    }
    let gpu_weights = Qwen4Weights::open(directory)
        .map(|w| w.gpu_weight_bytes())
        .unwrap_or(0);
    let joint_head_bytes = joint_schema::joint_head_weights_size_bytes(directory).unwrap_or(0);
    let qsa_layers = cfg
        .text
        .layer_types
        .iter()
        .filter(|&&t| t == Qwen4LayerType::QwenSparseAttention)
        .count() as u64;
    let kv_dim = (cfg.text.num_key_value_heads as u64).saturating_mul(cfg.text.head_dim as u64);
    let kv_bytes_per_tok = qsa_layers
        .saturating_mul(2)
        .saturating_mul(kv_dim)
        .saturating_mul(kv_format.element_bytes() as u64);
    let kv_bytes = kv_bytes_per_tok.saturating_mul(context as u64);
    let committed = gpu_weights
        .saturating_add(joint_head_bytes)
        .saturating_add(kv_bytes);
    let headroom = working_set.saturating_sub(committed);
    if headroom >= PLE_FULL_CACHE_MIN_HEADROOM_BYTES {
        DEFAULT_PLE_CACHE_ROWS
    } else {
        TIGHT_UMA_PLE_CACHE_ROWS
    }
}

fn map_qwen4_model_error(error: Qwen4ModelError) -> GenerationError {
    match error {
        Qwen4ModelError::InvalidShape { context, detail } => {
            GenerationError::InvalidRequest(format!("{context}: {detail}"))
        }
        other => GenerationError::Device(other.to_string()),
    }
}

fn collect_chunk_gpu_vision_spans<'a>(
    cursor: usize,
    chunk_end: usize,
    visual_pad_spans: &[(usize, usize, usize)],
    resolved_visual_buffers: &'a HashMap<usize, Buffer>,
) -> Result<Vec<GpuVisionSpan<'a>>, GenerationError> {
    let mut spans = Vec::new();
    for &(pad_start, pad_end, image_index) in visual_pad_spans {
        let ov_start = pad_start.max(cursor);
        let ov_end = pad_end.min(chunk_end);
        if ov_start >= ov_end {
            continue;
        }
        let features = resolved_visual_buffers.get(&image_index).ok_or_else(|| {
            GenerationError::Device(format!(
                "missing GPU visual feature buffer for image_index {image_index}"
            ))
        })?;
        spans.push(GpuVisionSpan {
            features,
            feature_row_offset: ov_start - pad_start,
            dst_token_offset: ov_start - cursor,
            rows: ov_end - ov_start,
        });
    }
    Ok(spans)
}

type QsaFullChunkEntry = ([u64; 2], Arc<QsaKvChunk>);
type ArmedQwen4Capture = (Vec<[u64; 2]>, Vec<QsaFullChunkEntry>);

fn resolve_qwen4_existing_full_chunks(
    prefix: &Qwen4PrefixCache<Qwen4CachedCheckpoint>,
    restored_full_chunks: &[QsaFullChunkEntry],
    chunk_ids: &[[u64; 2]],
    kv_format: metal::kv_pool::KvFormat,
    indexer_format: qwen4::QsaIndexerFormat,
    depth: usize,
) -> (Vec<QsaFullChunkEntry>, usize) {
    let full_count = depth / QWEN4_KV_CHUNK_TOKENS;
    if full_count == 0 {
        return (Vec::new(), 0);
    }
    let mut existing_full = Vec::with_capacity(full_count);
    let mut matched_full = 0usize;
    while matched_full < full_count {
        if let Some((ex_id, ex_arc)) = restored_full_chunks.get(matched_full) {
            if *ex_id == chunk_ids[matched_full]
                && ex_arc.token_count == QWEN4_KV_CHUNK_TOKENS
                && ex_arc.kv_format == kv_format
                && ex_arc.indexer_format == indexer_format
            {
                existing_full.push((*ex_id, Arc::clone(ex_arc)));
                matched_full += 1;
                continue;
            }
        }
        break;
    }
    if matched_full < full_count {
        let hot_map = prefix.find_hot_chunks(&chunk_ids[matched_full..full_count]);
        while matched_full < full_count {
            let cid = chunk_ids[matched_full];
            if let Some(hot_arc) = hot_map.get(&cid) {
                if hot_arc.token_count == QWEN4_KV_CHUNK_TOKENS
                    && hot_arc.kv_format == kv_format
                    && hot_arc.indexer_format == indexer_format
                {
                    existing_full.push((cid, Arc::clone(hot_arc)));
                    matched_full += 1;
                    continue;
                }
            }
            break;
        }
    }
    (existing_full, matched_full * QWEN4_KV_CHUNK_TOKENS)
}

struct Qwen4ClefResident {
    model: Qwen4Model,
    session: Qwen4Session,
    qsa_committed_pages: Arc<AtomicUsize>,
    head: JointSchemaHead,
    head_arena: JointHeadArena,
    prefix: Option<Qwen4PrefixCache<Qwen4CachedCheckpoint>>,
    memory_cache: Option<MemoryPageStore>,
    expert_hotset: Option<ExpertHotsetTracker>,
    /// Exact FP32 GDN + PLE + QSA capture slot for terminal `max_cacheable_depth`.
    full_state_capture: Option<Qwen4GpuStateCapture>,
    /// Lazily allocated exact FP32 capture slot for aligned interior `system_prompt_depth`.
    interior_state_capture: Option<Qwen4GpuStateCapture>,
    visual_facts: Result<VisualSurfaceFacts, String>,
    visual_engine_cache: Option<VisualEngineCache>,
    vision_scratch: Qwen4VisionScratchArena,
    vision_batch_patches: Vec<f32>,
    chunk_hidden_f32: Option<Buffer>,
    tail_hidden_f32: Option<Buffer>,
    memory_bf16: Option<Buffer>,
    option_tokens_u32: Option<Buffer>,
    gathered_options_f32: Option<Buffer>,
    memory_guard: MemoryGuard,
    max_concurrency: usize,
    attribution: Option<Arc<Instrument>>,
}

impl Qwen4ClefResident {
    fn on_memory_pressure(&mut self) {
        let stats = self
            .prefix
            .as_ref()
            .map(|cache| crate::memory_guard::HotCacheStats {
                live_bytes: cache.live_bytes() as u64,
                hot_bytes: cache.hot_budget_bytes() as u64,
            });
        let Some(level) = self.memory_guard.should_shed(stats) else {
            return;
        };
        let is_critical = level == MemoryPressureLevel::Critical;
        if let Some(cache) = self.prefix.as_mut() {
            let evicted = if is_critical {
                cache.evict_all_for_critical()
            } else {
                let live = cache.live_bytes() as u64;
                let target_bytes = if live == 0 {
                    0
                } else {
                    ((live as f64 * WARN_DEFICIT_SHED_FRACTION).floor() as u64)
                        .clamp(1, WARN_MAX_SHED_BYTES) as usize
                };
                cache.evict_warn_bytes(target_bytes, self.max_concurrency.max(1) + 1)
            };
            drop(evicted);
        }
        if let Some(mem) = self.memory_cache.as_mut() {
            if is_critical {
                mem.evict_all();
            } else {
                mem.evict_fraction(0.25);
            }
        }
    }

    fn clear_memory_cache(&mut self) {
        if let Some(mem) = self.memory_cache.as_mut() {
            mem.evict_all();
        }
    }

    fn maybe_save_expert_hotset(&mut self, force_shutdown: bool) {
        let routed_tokens = self.model.expert_hotset_routed_tokens();
        let model = &self.model;
        maybe_save_hotset(
            &mut self.expert_hotset,
            "clef",
            routed_tokens,
            force_shutdown,
            |digest, min_tokens| model.export_expert_hotset(digest, min_tokens),
        );
    }

    fn shutdown_cold(&mut self) {
        self.maybe_save_expert_hotset(true);
        if let Some(prefix) = self.prefix.as_mut() {
            prefix.shutdown_cold();
        }
    }

    /// Physical hardware prefix/tail alignment for Qwen4 Clef:
    /// - Apple10 TensorOps (`supports_w4a8_mxu`): `lcm(page_size, 128)` aligning
    ///   to cooperative `matmul_tensor` `BM = 128` tail-split boundaries, `64`-row
    ///   GDN `c64` WY blocks, `8`-row `_r8` QSA tiles, and `4`-token indexer blocks.
    /// - Non-TensorOps (`Apple8` HalfMma): `lcm(page_size, 64)` aligning to
    ///   `Q4_WIDE_GEMM_MIN_ROWS = 64` and `64`-row GDN WY blocks.
    ///
    /// Keeping `--no-prefix-cache` and cached `genie serve` (`page_size = 32` or `64`)
    /// on the identical hardware-aligned boundary guarantees 100% coalescing eligibility
    /// and `<= 1e-4` cold-vs-warm parity.
    fn tail_align(&self, page_size: usize) -> usize {
        let hw_tile = if self.model.device().supports_w4a8_mxu() {
            QWEN4_MOE_W4A8_MIN_ROWS
        } else {
            QWEN4_GDN_WY_CHUNK_ROWS
        };
        lcm_usize(page_size, hw_tile)
    }

    fn prefix_matched_tokens_hint(&self, job: &PreparedDecision) -> usize {
        let (Some(prefix), Some(memory)) = (&self.prefix, &self.memory_cache) else {
            return 0;
        };
        let align = self.tail_align(prefix.page_size());
        let cap = job
            .record
            .schema_offset
            .min(job.record.input_ids.len().saturating_sub(1));
        let max_depth = (cap / align) * align;
        if max_depth == 0 {
            return 0;
        }
        let (ns, ns_hash) = prefix.derive_namespace(&job.namespace_salt);
        let slice = &job.record.input_ids[..max_depth];
        let mem_hint = memory.match_depth_hint(&ns, slice);
        if mem_hint == 0 {
            return 0;
        }
        let q4_hint = prefix.match_depth_hint_in(ns_hash, &slice[..mem_hint]);
        q4_hint.min(mem_hint)
    }

    fn resolve_visual_buffers_batched(
        &mut self,
        prepared: &PreparedDecision,
        applied_depth: usize,
        cancel: &AtomicBool,
    ) -> Result<HashMap<usize, Buffer>, GenerationError> {
        let mut unique_image_indices: Vec<usize> = Vec::new();
        let mut seen: HashSet<usize> = HashSet::new();
        for &(_pad_start, pad_end, image_index) in &prepared.visual_pad_spans {
            if pad_end <= applied_depth || !seen.insert(image_index) {
                continue;
            }
            unique_image_indices.push(image_index);
        }
        if unique_image_indices.is_empty() {
            return Ok(HashMap::new());
        }

        let facts = self.visual_facts.clone().map_err(|reason| {
            GenerationError::Unsupported(format!(
                "visual tower is unavailable on this Qwen4 decision resident: {reason}"
            ))
        })?;
        let in_channels = self
            .model
            .config()
            .vision
            .as_ref()
            .map_or(3, |vc| vc.in_channels);
        let merge_size = facts.spatial_merge_size as usize;
        let out_row_bytes = facts
            .out_hidden_size
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| GenerationError::Device("visual out_row_bytes overflow".to_string()))?;
        let patch_area = (facts.patch_size as usize)
            .saturating_mul(facts.patch_size as usize)
            .max(1);
        let max_batch_patch_rows =
            ((vision::limits::MAX_PLANNED_AREA as usize) / patch_area).max(1);

        struct PendingVisualImage {
            image_index: usize,
            patch_data: Vec<f32>,
            grid: Qwen4VisionGrid,
            merged_rows: usize,
        }

        let mut resolved: HashMap<usize, Buffer> =
            HashMap::with_capacity(unique_image_indices.len());
        let mut pending: Vec<PendingVisualImage> = Vec::new();

        for image_index in unique_image_indices {
            if cancel.load(Ordering::Acquire) {
                return Err(GenerationError::Cancelled);
            }
            let image = prepared.images.get(image_index).ok_or_else(|| {
                GenerationError::Device(format!(
                    "missing PreparedImage for image_index {image_index}"
                ))
            })?;

            if let Some(engine_cache) = self.visual_engine_cache.as_mut() {
                let now_ms = cold_unix_ms();
                let key = qwen4_visual_cache_key(engine_cache, &facts, &image.plan, &image.rgb);
                if let Some(lease) = engine_cache.lookup(&key, now_ms) {
                    let cloned = engine_cache
                        .acquire_buffer(&lease)
                        .and_then(|buffer| buffer.as_metal_buffer().cloned());
                    engine_cache.release(&lease);
                    if let Some(buffer) = cloned {
                        resolved.insert(image_index, buffer);
                        continue;
                    }
                }
            }

            let patch_tensor = vision::compose(
                &image.rgb.rgb,
                image.rgb.width,
                image.rgb.height,
                in_channels,
                &image.plan,
                &PROCESSOR_MEAN,
                &PROCESSOR_STD,
            )
            .map_err(|err| {
                GenerationError::InvalidRequest(format!("cannot compose patches: {err}"))
            })?;
            let grid = Qwen4VisionGrid::new(
                patch_tensor.grid_t as usize,
                patch_tensor.grid_h as usize,
                patch_tensor.grid_w as usize,
                merge_size,
            )
            .map_err(|err| GenerationError::InvalidRequest(format!("invalid Qwen4 grid: {err}")))?;
            let merged_rows = grid.merged_rows(merge_size);
            pending.push(PendingVisualImage {
                image_index,
                patch_data: patch_tensor.data,
                grid,
                merged_rows,
            });
        }

        let mut batch_start = 0usize;
        while batch_start < pending.len() {
            if cancel.load(Ordering::Acquire) {
                return Err(GenerationError::Cancelled);
            }
            let mut batch_end = batch_start;
            let mut batch_patch_rows = 0usize;
            let mut batch_merged_rows = 0usize;
            let mut batch_patch_elems = 0usize;
            while batch_end < pending.len() {
                let rows = pending[batch_end].grid.patch_rows();
                if batch_end > batch_start
                    && batch_patch_rows.saturating_add(rows) > max_batch_patch_rows
                {
                    break;
                }
                batch_patch_rows += rows;
                batch_merged_rows += pending[batch_end].merged_rows;
                batch_patch_elems += pending[batch_end].patch_data.len();
                batch_end += 1;
            }
            let batch = &pending[batch_start..batch_end];

            if batch.len() == 1 {
                let item = &batch[0];
                let model = &self.model;
                let vision_scratch = &mut self.vision_scratch;
                let instrument = self.attribution.as_ref();
                let (features, merged_rows) =
                    attributed_forward(instrument, ForwardKind::Other, batch_patch_rows, || {
                        model.encode_vision_patches_to_buffer_with_arena(
                            vision_scratch,
                            &item.patch_data,
                            &[item.grid],
                        )
                    })
                    .map_err(map_qwen4_model_error)?;

                if let Some(engine_cache) = self.visual_engine_cache.as_mut() {
                    let image = &prepared.images[item.image_index];
                    let bytes_in = (merged_rows as u64).saturating_mul(out_row_bytes as u64);
                    let key = qwen4_visual_cache_key(engine_cache, &facts, &image.plan, &image.rgb);
                    let buf_arc: Arc<dyn crate::visual_cache::VisualFeatureBuffer> =
                        Arc::new(MetalVisualFeatureBuffer::new(
                            bytes_in,
                            key.identity.clone(),
                            Arc::new(features.clone()),
                        ));
                    let _ = engine_cache.try_publish(key, buf_arc, bytes_in, cold_unix_ms());
                }
                resolved.insert(item.image_index, features);
            } else {
                self.vision_batch_patches.clear();
                self.vision_batch_patches.reserve(batch_patch_elems);
                let mut batch_grids = Vec::with_capacity(batch.len());
                for item in batch {
                    self.vision_batch_patches
                        .extend_from_slice(&item.patch_data);
                    batch_grids.push(item.grid);
                }

                let batch_out_bytes =
                    batch_merged_rows
                        .checked_mul(out_row_bytes)
                        .ok_or_else(|| {
                            GenerationError::Device("visual batch_out byte overflow".to_string())
                        })?;
                let batch_out = self.model.device().buffer(batch_out_bytes).map_err(|err| {
                    GenerationError::Device(format!("allocate visual batch_out: {err}"))
                })?;

                let model = &self.model;
                let vision_scratch = &mut self.vision_scratch;
                let batch_patches = self.vision_batch_patches.as_slice();
                let instrument = self.attribution.as_ref();
                let encoded_merged_rows =
                    attributed_forward(instrument, ForwardKind::Other, batch_patch_rows, || {
                        model.encode_vision_patches_into_with_arena(
                            vision_scratch,
                            batch_patches,
                            &batch_grids,
                            &batch_out,
                            0,
                        )
                    })
                    .map_err(map_qwen4_model_error)?;
                if encoded_merged_rows != batch_merged_rows {
                    return Err(GenerationError::Device(format!(
                        "batched vision encode returned {encoded_merged_rows} merged rows, expected {batch_merged_rows}"
                    )));
                }

                let mut merged_row_offset = 0usize;
                for item in batch {
                    let view_bytes = item.merged_rows * out_row_bytes;
                    let view = self
                        .model
                        .device()
                        .buffer_view(&batch_out, merged_row_offset * out_row_bytes, view_bytes)
                        .map_err(|err| {
                            GenerationError::Device(format!(
                                "slice visual batch_out view for image {}: {err}",
                                item.image_index
                            ))
                        })?;
                    if let Some(engine_cache) = self.visual_engine_cache.as_mut() {
                        let image = &prepared.images[item.image_index];
                        let bytes_in = view_bytes as u64;
                        let key =
                            qwen4_visual_cache_key(engine_cache, &facts, &image.plan, &image.rgb);
                        let buf_arc: Arc<dyn crate::visual_cache::VisualFeatureBuffer> =
                            Arc::new(MetalVisualFeatureBuffer::new(
                                bytes_in,
                                key.identity.clone(),
                                Arc::new(view.clone()),
                            ));
                        let _ = engine_cache.try_publish(key, buf_arc, bytes_in, cold_unix_ms());
                    }
                    resolved.insert(item.image_index, view);
                    merged_row_offset += item.merged_rows;
                }
            }
            batch_start = batch_end;
        }

        Ok(resolved)
    }

    fn execute(
        &mut self,
        prepared: PreparedDecision,
        cancel: &AtomicBool,
    ) -> Result<DecisionResponse, GenerationError> {
        if cancel.load(Ordering::Acquire) {
            return Err(GenerationError::Cancelled);
        }

        // Unconditional cleanup guard: always cancel PLE read-ahead and release
        // all QSA KV pages back to `PagedArenaPool` on completion, error, or
        // mid-chunk cancellation so zero QSA KV pages or PLE tickets leak.
        let result = self.execute_inner(&prepared, cancel);
        self.model.cancel_ple_chunk_readahead();
        self.session.reset();
        self.qsa_committed_pages
            .store(self.model.qsa_kv_pool_stats().used_pages, Ordering::Release);
        result
    }

    fn execute_inner(
        &mut self,
        prepared: &PreparedDecision,
        cancel: &AtomicBool,
    ) -> Result<DecisionResponse, GenerationError> {
        let record = &prepared.record;
        let total_seq_len = record.input_ids.len();
        let hidden_size = self.model.config().text.hidden_size;
        let head_width = self.head.config().width;
        let mem_row_bytes = self.head.memory_row_bytes();

        if total_seq_len == 0 {
            return Err(GenerationError::InvalidRequest(
                "encoded decision record is empty".to_string(),
            ));
        }

        self.model.cancel_ple_chunk_readahead();
        self.session.reset();

        // 1. Determine cacheable boundaries strictly <= floor_to_align(schema_offset),
        //    splitting cold and cached paths at the exact same hardware-aligned `tail_start_row`.
        let page_size = self
            .prefix
            .as_ref()
            .map_or(DEFAULT_QWEN4_CLEF_PAGE_SIZE, Qwen4PrefixCache::page_size);
        let tail_align = self.tail_align(page_size);
        let cap = record.schema_offset.min(total_seq_len.saturating_sub(1));
        let tail_start_row = (cap / tail_align) * tail_align;
        let max_cacheable_depth = if self.prefix.is_some() {
            tail_start_row
        } else {
            0
        };
        let tail_rows = total_seq_len - tail_start_row;

        // 2. Allocate / reuse canonical BF16 memory and FP32 tail + chunk scratch buffers.
        let memory_bytes_needed = total_seq_len
            .checked_mul(mem_row_bytes)
            .ok_or_else(|| GenerationError::Device("memory_bf16 byte size overflow".to_string()))?;
        let tail_bytes_needed = tail_rows
            .checked_mul(hidden_size)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                GenerationError::Device("tail_hidden_f32 byte size overflow".to_string())
            })?;
        let chunk_rows_cap = total_seq_len.clamp(1, QWEN4_PREFILL_CHUNK_TOKENS);
        let chunk_bytes_needed = chunk_rows_cap
            .checked_mul(hidden_size)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                GenerationError::Device("chunk_hidden_f32 byte size overflow".to_string())
            })?;

        {
            let device = self.model.device();
            Qwen3_5ClefResident::ensure_buffer(
                &mut self.memory_bf16,
                device,
                memory_bytes_needed,
                "memory_bf16",
            )?;
            Qwen3_5ClefResident::ensure_buffer(
                &mut self.tail_hidden_f32,
                device,
                tail_bytes_needed,
                "tail_hidden_f32",
            )?;
            Qwen3_5ClefResident::ensure_buffer(
                &mut self.chunk_hidden_f32,
                device,
                chunk_bytes_needed,
                "chunk_hidden_f32",
            )?;
        }

        // 3. Coherent 4-track (`QSA KV+Indexer`, `GDN`, `PLE`, `BF16 memory`) lookup & restore.
        let mut reuse = ReuseTelemetry::default();
        let mut applied_depth = 0usize;
        let mut restored_full_chunks: Vec<([u64; 2], Arc<QsaKvChunk>)> = Vec::new();
        let ns_pair = self
            .prefix
            .as_ref()
            .map(|p| p.derive_namespace(&prepared.namespace_salt));

        if let (Some((ns, ns_hash)), Some(prefix), Some(memory_store)) = (
            ns_pair.as_ref(),
            self.prefix.as_mut(),
            self.memory_cache.as_mut(),
        ) {
            if max_cacheable_depth > 0 {
                let cache_slice = &record.input_ids[..max_cacheable_depth];
                // Always query Track 4 (`MemoryPageStore`) first!
                // If `mem_depth == 0`, do NOT restore `Qwen4Session` even if
                // `Qwen4PrefixCache` or SSD `ColdTier` holds a snapshot.
                let mem_pages = memory_store.match_prefix(ns, cache_slice);
                let mem_depth = mem_pages.len() * page_size;

                if mem_depth > 0 {
                    if let Some((depth, ckpt, _from_cold)) =
                        prefix.match_at_or_below_in(ns, *ns_hash, &cache_slice[..mem_depth])
                    {
                        // Guard partial-prefix replay against `M <= 64` vs `M > 64`
                        // `RawBf16Act` / GDN WY phase flips and the `>= 128` MoE W4A8 cutoff.
                        let cold_first_chunk = tail_start_row.min(QWEN4_PREFILL_CHUNK_TOKENS);
                        let rem_first_chunk =
                            (tail_start_row - depth).min(QWEN4_PREFILL_CHUNK_TOKENS);
                        let w4a8_moe_safe = !self.model.activation_format().uses_w4a8_prefill()
                            || (rem_first_chunk >= QWEN4_MOE_W4A8_MIN_ROWS)
                                == (cold_first_chunk >= QWEN4_MOE_W4A8_MIN_ROWS);
                        let regime_safe = depth == tail_start_row
                            || (depth.is_multiple_of(QWEN4_GDN_WY_CHUNK_ROWS)
                                && (rem_first_chunk > QWEN4_GDN_WY_CHUNK_ROWS)
                                    == (cold_first_chunk > QWEN4_GDN_WY_CHUNK_ROWS)
                                && w4a8_moe_safe);

                        if depth > 0 && depth <= mem_depth && regime_safe {
                            let restore_ok = self
                                .session
                                .restore_chunked(&ckpt.base, None)
                                .map_err(|err| {
                                    metal::log_warn!(
                                        metal::log::LogDomain::Cache,
                                        model = "clef",
                                        "qwen4 prefix-cache restore failed at depth {depth}, falling back to cold prefill: {err}"
                                    );
                                })
                                .is_ok();
                            if restore_ok {
                                let mem_buf =
                                    self.memory_bf16.as_mut().expect("memory_bf16 allocated");
                                let page_bytes = page_size * mem_row_bytes;
                                let pages_needed = depth / page_size;
                                for (page_idx, page_bytes_arc) in
                                    mem_pages.iter().take(pages_needed).enumerate()
                                {
                                    mem_buf
                                        .write_range(page_idx * page_bytes, page_bytes_arc)
                                        .map_err(|error| {
                                            GenerationError::Device(format!(
                                                "cannot copy cached BF16 memory page {page_idx}: {error}"
                                            ))
                                        })?;
                                }
                                applied_depth = depth;
                                reuse.hit = true;
                                reuse.matched = depth;
                                reuse.restored = depth;
                                restored_full_chunks = ckpt.base.full_chunks.clone();
                            } else {
                                self.session.reset();
                            }
                        }
                    }
                }
            }
        }

        // 4. Encode any visual spans overlapping `[applied_depth..total_seq_len)` on GPU
        //    via `VisualEngineCache` + geometry-derived multi-image ViT batching.
        let resolved_visual_buffers =
            self.resolve_visual_buffers_batched(prepared, applied_depth, cancel)?;

        let positions_i32: Option<Vec<[i32; 3]>> = prepared.position_table.as_ref().map(|table| {
            table
                .positions()
                .iter()
                .map(|&[t, h, w]| [t as i32, h as i32, w as i32])
                .collect()
        });

        // 5. Phase A: Prefix chunks `[applied_depth .. tail_start_row)` (chunks <= 2048)
        //    with fused `hyper_connection_mixer` -> `Qwen4GpuStateCapture` -> BF16 `memory`.
        let interior_align = lcm_usize(page_size, QWEN4_GDN_WY_CHUNK_ROWS);
        let system_prompt_depth = record
            .prefix_len
            .checked_div(interior_align)
            .map_or(0, |q| q * interior_align);
        let want_system_ckpt = self.prefix.is_some()
            && system_prompt_depth > applied_depth
            && system_prompt_depth < max_cacheable_depth
            && max_cacheable_depth.saturating_sub(system_prompt_depth) > QWEN4_GDN_WY_CHUNK_ROWS;
        let want_full_ckpt = self.prefix.is_some() && max_cacheable_depth > applied_depth;

        let mut captured_system: Option<(usize, Qwen4ChunkedSnapshot)> = None;
        let mut captured_full: Option<(usize, Qwen4ChunkedSnapshot)> = None;

        if want_system_ckpt && self.interior_state_capture.is_none() {
            match self.model.allocate_gpu_state_capture() {
                Ok(cap) => self.interior_state_capture = Some(cap),
                Err(err) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = "clef",
                        "qwen4 interior state capture allocation failed: {err}"
                    );
                }
            }
        }

        let text_cfg = &self.model.config().text;
        let has_qsa = text_cfg
            .layer_types
            .contains(&Qwen4LayerType::QwenSparseAttention);
        let apple10_r8_single_split_min_rows =
            metal::nn::gated_hc::block_sparse_r8_single_split_min_rows(
                text_cfg.num_attention_heads,
                text_cfg.num_key_value_heads,
            );
        let mut coalesced_tail_prefix_rows: Option<usize> = None;

        let mut cursor = applied_depth;
        while cursor < tail_start_row {
            if cancel.load(Ordering::Acquire) {
                return Err(GenerationError::Cancelled);
            }
            let rem_total = total_seq_len - cursor;
            let prefix_rem = tail_start_row - cursor;
            // Hardware boundaries for cold-vs-warm regime invariance:
            // 1. `prefix_rem >= 64 && prefix_rem % 64 == 0`: aligns `tail_start_row`
            //    to GDN `c64` WY blocks, 64-row Planar/BF16 tiles, 8-row `_r8` QSA
            //    tiles, and 4-token QSA indexer blocks.
            // 2. `tail_rows > 64`: keeps both unsplit cold and warm tail in
            //    `RawBf16Act` (`total_rows > 64`), GDN `wy_bf16_out` (`>= 64`),
            //    and above Apple8 `Q4_WIDE_GEMM_MIN_ROWS` (`64`).
            // 3. `w4a8_moe_safe`: on Apple10, requires W4A8 MoE (`uses_w4a8_prefill`
            //    with `(tail_rows >= 128) == (rem_total >= 128)`) because W4A8
            //    `m16/m32/m64/m128` is 0-ULP invariant across buckets whereas W4A16
            //    (`--activation-format bf16`) switches between `COOP` and `SG` kernels.
            // 4. `affine_tail_split_safe`: on Apple10, `encode_affine_g64_matmul_tensor_f16_fast`
            //    splits `1..=32` trailing rows mod `128` onto `sg_tensor_sk4` (`out >= 4096`,
            //    e.g., PLE `key_proj`); matching `prefix_rem % 128 == 0` (or both outside
            //    `1..=32 mod 128`) keeps cooperative vs `sk4` dispatch identical.
            // 5. `qsa_splits_safe`: on Apple10 `_r8` sparse GQA, matches
            //    single-split (`base_tgs >= WAVE_TGS`) vs multi-split reduction.
            let is_apple10_mxu = self.model.device().supports_w4a8_mxu();
            let w4a8_moe_safe = !is_apple10_mxu
                || (self.model.activation_format().uses_w4a8_prefill()
                    && (tail_rows >= QWEN4_MOE_W4A8_MIN_ROWS)
                        == (rem_total >= QWEN4_MOE_W4A8_MIN_ROWS));
            let rem_tail_split = rem_total > QWEN4_MOE_W4A8_MIN_ROWS
                && (1..=32).contains(&(rem_total % QWEN4_MOE_W4A8_MIN_ROWS));
            let warm_tail_split = tail_rows > QWEN4_MOE_W4A8_MIN_ROWS
                && (1..=32).contains(&(tail_rows % QWEN4_MOE_W4A8_MIN_ROWS));
            let affine_tail_split_safe = !is_apple10_mxu
                || prefix_rem.is_multiple_of(QWEN4_MOE_W4A8_MIN_ROWS)
                || (!rem_tail_split && !warm_tail_split);
            let qsa_splits_safe = !has_qsa
                || !self.model.device().supports_block_sparse_tensor()
                || (tail_rows >= apple10_r8_single_split_min_rows)
                    == (rem_total >= apple10_r8_single_split_min_rows);
            let coalesce_tail = rem_total <= QWEN4_PREFILL_CHUNK_TOKENS
                && prefix_rem >= QWEN4_GDN_WY_CHUNK_ROWS
                && prefix_rem.is_multiple_of(QWEN4_GDN_WY_CHUNK_ROWS)
                && tail_rows > QWEN4_GDN_WY_CHUNK_ROWS
                && w4a8_moe_safe
                && affine_tail_split_safe
                && qsa_splits_safe;

            let rows = if coalesce_tail {
                rem_total
            } else {
                prefix_rem.min(QWEN4_PREFILL_CHUNK_TOKENS)
            };
            let chunk_end = cursor + rows;
            let prefix_rows = if coalesce_tail { prefix_rem } else { rows };
            let prefix_end = cursor + prefix_rows;

            // Overlap next chunk's PLE NVMe read-ahead with Layers 2..39 of this chunk.
            if chunk_end < total_seq_len {
                let next_cap = if chunk_end < tail_start_row {
                    tail_start_row
                } else {
                    total_seq_len
                };
                let next_end = (chunk_end + QWEN4_PREFILL_CHUNK_TOKENS).min(next_cap);
                self.model
                    .schedule_next_chunk_ple_readahead(&record.input_ids[chunk_end..next_end]);
            } else {
                self.model.cancel_ple_chunk_readahead();
            }

            let tokens = &record.input_ids[cursor..chunk_end];
            let pos_slice = positions_i32.as_deref().map(|p| &p[cursor..chunk_end]);
            let chunk_spans = collect_chunk_gpu_vision_spans(
                cursor,
                chunk_end,
                &prepared.visual_pad_spans,
                &resolved_visual_buffers,
            )?;
            let vision_input =
                (!chunk_spans.is_empty()).then_some(Qwen4VisionInput::GpuSpans(&chunk_spans));

            // Arm in-loop / terminal exact-FP32 GPU state captures if reached in this chunk.
            let mut sys_armed: Option<ArmedQwen4Capture> = None;
            let mut full_armed: Option<ArmedQwen4Capture> = None;

            if let (Some((_, ns_hash)), Some(prefix)) = (ns_pair.as_ref(), self.prefix.as_ref()) {
                let device = self.model.device();
                let kv_fmt = self.session.kv_format();
                let idx_fmt = self.session.indexer_format();

                if want_system_ckpt
                    && captured_system.is_none()
                    && system_prompt_depth > cursor
                    && system_prompt_depth <= prefix_end
                    && (!coalesce_tail
                        || (system_prompt_depth - cursor >= QWEN4_GDN_WY_CHUNK_ROWS
                            && prefix_end - system_prompt_depth >= QWEN4_GDN_WY_CHUNK_ROWS))
                {
                    if let Some(cap_slot) = self.interior_state_capture.as_mut() {
                        let chunk_ids = compute_chunk_prefix_ids(
                            *ns_hash,
                            &record.input_ids[..system_prompt_depth],
                        );
                        let (existing_full, qsa_start_tok) = resolve_qwen4_existing_full_chunks(
                            prefix,
                            &restored_full_chunks,
                            &chunk_ids,
                            kv_fmt,
                            idx_fmt,
                            system_prompt_depth,
                        );
                        match cap_slot.prepare_qsa_capture(
                            device,
                            &self.session,
                            qsa_start_tok,
                            system_prompt_depth,
                        ) {
                            Ok(()) => sys_armed = Some((chunk_ids, existing_full)),
                            Err(err) => {
                                metal::log_warn!(
                                    metal::log::LogDomain::Cache,
                                    model = "clef",
                                    "qwen4 interior QSA capture prepare failed at depth {system_prompt_depth}: {err}"
                                );
                            }
                        }
                    }
                }

                if want_full_ckpt && captured_full.is_none() && prefix_end == max_cacheable_depth {
                    if let Some(cap_slot) = self.full_state_capture.as_mut() {
                        let chunk_ids = compute_chunk_prefix_ids(
                            *ns_hash,
                            &record.input_ids[..max_cacheable_depth],
                        );
                        let (existing_full, qsa_start_tok) = resolve_qwen4_existing_full_chunks(
                            prefix,
                            &restored_full_chunks,
                            &chunk_ids,
                            kv_fmt,
                            idx_fmt,
                            max_cacheable_depth,
                        );
                        match cap_slot.prepare_qsa_capture(
                            device,
                            &self.session,
                            qsa_start_tok,
                            max_cacheable_depth,
                        ) {
                            Ok(()) => full_armed = Some((chunk_ids, existing_full)),
                            Err(err) => {
                                metal::log_warn!(
                                    metal::log::LogDomain::Cache,
                                    model = "clef",
                                    "qwen4 full QSA capture prepare failed at depth {max_cacheable_depth}: {err}"
                                );
                            }
                        }
                    }
                }
            }

            let fuse_prefix_projection =
                ((cursor * head_width) & 1) == 0 && ((prefix_rows * head_width) & 1) == 0;
            let dst_buf = self.chunk_hidden_f32.as_ref().expect("chunk_hidden_f32");
            let mem_buf = self.memory_bf16.as_ref().expect("memory_bf16");
            let head = &self.head;
            let head_arena = &mut self.head_arena;
            let model = &mut self.model;
            let session = &mut self.session;
            let instrument = self.attribution.as_ref();

            let mut in_loop_ckpts = Vec::with_capacity(2);
            if sys_armed.is_some() {
                if let Some(cap_slot) = self.interior_state_capture.as_ref() {
                    in_loop_ckpts.push(Qwen4InLoopCheckpoint {
                        row_end: system_prompt_depth - cursor,
                        capture: cap_slot,
                    });
                }
            }
            if full_armed.is_some() {
                if let Some(cap_slot) = self.full_state_capture.as_ref() {
                    in_loop_ckpts.push(Qwen4InLoopCheckpoint {
                        row_end: prefix_rows,
                        capture: cap_slot,
                    });
                }
            }

            let mut tail_err: Option<JointSchemaError> = None;
            let res = attributed_forward(instrument, ForwardKind::PrefillBlock, rows, || {
                model.forward_prefill_post_hc_with_checkpoints_and_tail(
                    session,
                    tokens,
                    pos_slice,
                    vision_input,
                    dst_buf,
                    0,
                    &in_loop_ckpts,
                    |enc, dst_view| {
                        if fuse_prefix_projection {
                            head.encode_project_hidden_slice_to_memory(
                                enc,
                                head_arena,
                                dst_view,
                                0,
                                prefix_rows,
                                mem_buf,
                                cursor,
                            )
                            .map_err(|err| {
                                let msg = err.to_string();
                                tail_err = Some(err);
                                metal::nn::GpuError::Encode(msg)
                            })
                        } else {
                            Ok(())
                        }
                    },
                )
            });
            if let Some(err) = tail_err {
                return Err(map_joint_schema_error(err));
            }
            res.map_err(map_qwen4_model_error)?;

            if !fuse_prefix_projection {
                let device = self.model.device();
                self.head
                    .project_hidden_slice_to_memory_into(
                        device,
                        &mut self.head_arena,
                        self.chunk_hidden_f32.as_ref().expect("chunk_hidden_f32"),
                        0,
                        prefix_rows,
                        self.memory_bf16.as_ref().expect("memory_bf16"),
                        cursor,
                    )
                    .map_err(map_joint_schema_error)?;
            }

            if let Some((chunk_ids, existing_full)) = sys_armed {
                if let Some(cap_slot) = self.interior_state_capture.as_ref() {
                    match self.session.capture_gpu_host_meta_at(
                        system_prompt_depth,
                        &record.input_ids[..system_prompt_depth],
                        chunk_ids,
                        existing_full,
                    ) {
                        Ok(meta) => match cap_slot.materialize_chunked(&meta) {
                            Ok((snap, _)) => {
                                if snap.full_chunks.len() > restored_full_chunks.len() {
                                    restored_full_chunks = snap.full_chunks.clone();
                                }
                                captured_system = Some((system_prompt_depth, snap));
                            }
                            Err(err) => {
                                metal::log_warn!(
                                    metal::log::LogDomain::Cache,
                                    model = "clef",
                                    "qwen4 interior checkpoint materialize failed at depth {system_prompt_depth}: {err}"
                                );
                            }
                        },
                        Err(err) => {
                            metal::log_warn!(
                                metal::log::LogDomain::Cache,
                                model = "clef",
                                "qwen4 interior checkpoint host-meta capture failed at depth {system_prompt_depth}: {err}"
                            );
                        }
                    }
                }
            }
            if let Some((chunk_ids, existing_full)) = full_armed {
                if let Some(cap_slot) = self.full_state_capture.as_ref() {
                    match self.session.capture_gpu_host_meta_at(
                        max_cacheable_depth,
                        &record.input_ids[..max_cacheable_depth],
                        chunk_ids,
                        existing_full,
                    ) {
                        Ok(meta) => match cap_slot.materialize_chunked(&meta) {
                            Ok((snap, _)) => {
                                if snap.full_chunks.len() > restored_full_chunks.len() {
                                    restored_full_chunks = snap.full_chunks.clone();
                                }
                                captured_full = Some((max_cacheable_depth, snap));
                            }
                            Err(err) => {
                                metal::log_warn!(
                                    metal::log::LogDomain::Cache,
                                    model = "clef",
                                    "qwen4 full checkpoint materialize failed at depth {max_cacheable_depth}: {err}"
                                );
                            }
                        },
                        Err(err) => {
                            metal::log_warn!(
                                metal::log::LogDomain::Cache,
                                model = "clef",
                                "qwen4 full checkpoint host-meta capture failed at depth {max_cacheable_depth}: {err}"
                            );
                        }
                    }
                }
            }

            if coalesce_tail {
                coalesced_tail_prefix_rows = Some(prefix_rows);
            }
            cursor = chunk_end;
        }

        // 6. Store captured 4-track checkpoints coherently into `(Qwen4PrefixCache, MemoryPageStore)`.
        if let (Some((ns, ns_hash)), Some(prefix), Some(memory_store)) = (
            ns_pair.as_ref(),
            self.prefix.as_mut(),
            self.memory_cache.as_mut(),
        ) {
            if let Some((sys_depth, sys_snap)) = captured_system {
                let sys_ckpt = Arc::new(Qwen4CachedCheckpoint::from_parts(
                    sys_snap,
                    CachedStateFormat::Exact,
                    None,
                ));
                if prefix.insert_in(
                    ns,
                    *ns_hash,
                    record.input_ids[..sys_depth].to_vec(),
                    sys_ckpt,
                ) {
                    reuse.stored = reuse.stored.max(sys_depth);
                }
            }
            let mem_depth_to_store = if let Some((depth, snap)) = captured_full {
                let prefix_tokens = &record.input_ids[..depth];
                let ckpt = Arc::new(Qwen4CachedCheckpoint::from_parts(
                    snap,
                    CachedStateFormat::Exact,
                    None,
                ));
                if prefix.insert_in(ns, *ns_hash, prefix_tokens.to_vec(), ckpt) {
                    reuse.stored = reuse.stored.max(depth);
                }
                depth
            } else {
                // Re-populate `memory_store` after forced memory eviction or when only the
                // interior system-prompt checkpoint landed while Tracks 1-3 were hot/partial.
                max_cacheable_depth
            };
            if mem_depth_to_store > 0 {
                let mem_bytes = self.memory_bf16.as_ref().expect("memory_bf16").as_bytes();
                let slice_len = mem_depth_to_store * mem_row_bytes;
                if mem_bytes.len() >= slice_len {
                    memory_store.store_pages(
                        ns,
                        &record.input_ids[..mem_depth_to_store],
                        &mem_bytes[..slice_len],
                    );
                }
            }
            prefix.poll_cold(cold_unix_ms());
        }

        // 7. Phase B: Schema tail `[tail_start_row .. total_seq_len)` (chunks <= 2048),
        //    writing `[tail_rows, hidden_size]` FP32 directly into `tail_hidden_f32`.
        //    Skipped completely when Phase A coalesced the final prefix + schema tail.
        let mut tail_cursor = if coalesced_tail_prefix_rows.is_some() {
            total_seq_len
        } else {
            tail_start_row
        };
        while tail_cursor < total_seq_len {
            if cancel.load(Ordering::Acquire) {
                return Err(GenerationError::Cancelled);
            }
            let rows = (total_seq_len - tail_cursor).min(QWEN4_PREFILL_CHUNK_TOKENS);
            let chunk_end = tail_cursor + rows;

            if chunk_end < total_seq_len {
                let next_end = (chunk_end + QWEN4_PREFILL_CHUNK_TOKENS).min(total_seq_len);
                self.model
                    .schedule_next_chunk_ple_readahead(&record.input_ids[chunk_end..next_end]);
            } else {
                self.model.cancel_ple_chunk_readahead();
            }

            let tokens = &record.input_ids[tail_cursor..chunk_end];
            let pos_slice = positions_i32.as_deref().map(|p| &p[tail_cursor..chunk_end]);
            let chunk_spans = collect_chunk_gpu_vision_spans(
                tail_cursor,
                chunk_end,
                &prepared.visual_pad_spans,
                &resolved_visual_buffers,
            )?;
            let vision_input =
                (!chunk_spans.is_empty()).then_some(Qwen4VisionInput::GpuSpans(&chunk_spans));

            let dst_row_offset = tail_cursor - tail_start_row;
            let dst_buf = self.tail_hidden_f32.as_ref().expect("tail_hidden_f32");
            let model = &mut self.model;
            let session = &mut self.session;
            let instrument = self.attribution.as_ref();

            attributed_forward(instrument, ForwardKind::PrefillBlock, rows, || {
                model.forward_prefill_post_hc_with_tail(
                    session,
                    tokens,
                    pos_slice,
                    vision_input,
                    dst_buf,
                    dst_row_offset,
                    None,
                    |_enc, _dst_view| Ok(()),
                )
            })
            .map_err(map_qwen4_model_error)?;

            tail_cursor = chunk_end;
        }

        if cancel.load(Ordering::Acquire) {
            return Err(GenerationError::Cancelled);
        }

        // 8. Coalesced post-prefill setup CB:
        //    tail `hidden_norm` + tail `memory_projection` + `memory` BF16->F32 decode
        //    + batched `lm_head` lexical gather (`Qwen4Model::encode_lm_head_gather`).
        let (option_token_ids, option_token_counts) =
            collect_option_token_ids(&record.input_ids, &record.questions)
                .map_err(map_joint_schema_error)?;
        let gather_rows = option_token_ids.len();
        let opt_tok_bytes = gather_rows
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| GenerationError::Device("option_tokens byte overflow".to_string()))?;
        let gathered_bytes = gather_rows
            .checked_mul(hidden_size)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| GenerationError::Device("gathered_options byte overflow".to_string()))?;

        {
            let device = self.model.device();
            let opt_tok_buf = Qwen3_5ClefResident::ensure_buffer(
                &mut self.option_tokens_u32,
                device,
                opt_tok_bytes,
                "option_tokens_u32",
            )?;
            opt_tok_buf.write_u32(&option_token_ids).map_err(|error| {
                GenerationError::Device(format!("write option tokens: {error}"))
            })?;
            Qwen3_5ClefResident::ensure_buffer(
                &mut self.gathered_options_f32,
                device,
                gathered_bytes,
                "gathered_options_f32",
            )?;
        }

        let device = self.model.device();
        let coalesced_tail_view: Option<Buffer> =
            if let Some(prefix_rows) = coalesced_tail_prefix_rows {
                let row_bytes = hidden_size * std::mem::size_of::<f32>();
                Some(
                    device
                        .buffer_view(
                            self.chunk_hidden_f32.as_ref().expect("chunk_hidden_f32"),
                            prefix_rows * row_bytes,
                            tail_rows * row_bytes,
                        )
                        .map_err(|error| {
                            GenerationError::Device(format!("coalesced tail view: {error}"))
                        })?,
                )
            } else {
                None
            };
        let tail_buf_ref = coalesced_tail_view
            .as_ref()
            .unwrap_or_else(|| self.tail_hidden_f32.as_ref().expect("tail_hidden_f32"));
        let instrument = self.attribution.as_ref();
        let (gpu_encoded, gpu_decoded) = attributed_forward(
            instrument,
            ForwardKind::PrefillBlock,
            tail_rows,
            || -> Result<(bool, bool), GenerationError> {
                let encoder = device
                    .encode()
                    .map_err(|error| GenerationError::Device(format!("encode setup: {error}")))?;
                let mem_buf = self.memory_bf16.as_ref().expect("memory_bf16");
                let (gpu_encoded, gpu_decoded) = self
                    .head
                    .encode_tail_setup(
                        &encoder,
                        &mut self.head_arena,
                        tail_buf_ref,
                        tail_start_row,
                        tail_rows,
                        mem_buf,
                        total_seq_len,
                    )
                    .map_err(map_joint_schema_error)?;

                let opt_tok_ref = self.option_tokens_u32.as_ref().expect("option_tokens_u32");
                let gathered_ref = self
                    .gathered_options_f32
                    .as_ref()
                    .expect("gathered_options_f32");
                self.model
                    .encode_lm_head_gather(&encoder, opt_tok_ref, gathered_ref, gather_rows)
                    .map_err(|error| GenerationError::Device(format!("lm_head gather: {error}")))?;
                encoder
                    .finish()
                    .map_err(|error| GenerationError::Device(format!("finish setup: {error}")))?;
                Ok((gpu_encoded, gpu_decoded))
            },
        )?;

        if !gpu_encoded {
            let mem_buf = self.memory_bf16.as_mut().expect("memory_bf16");
            self.head
                .finish_tail_memory_bf16_cpu(
                    device,
                    &self.head_arena,
                    tail_rows,
                    mem_buf,
                    tail_start_row,
                )
                .map_err(map_joint_schema_error)?;
        }

        pool_lexical_option_embeddings_into(
            &mut self.head_arena,
            device,
            self.gathered_options_f32
                .as_ref()
                .expect("gathered_options_f32"),
            &option_token_counts,
            hidden_size,
        )
        .map_err(map_joint_schema_error)?;

        // 9. Run JointSchemaHead forward reusing `head_arena` and precomputed `norm_tail` / `memory_f32`.
        let lexical_buf = self
            .head_arena
            .lexical_options_buf()
            .expect("lexical_options_buf")
            .clone();
        let norm_tail_buf = self.head_arena.norm_tail().expect("norm_tail").clone();
        let precomputed_memory_f32 =
            gpu_decoded.then(|| self.head_arena.memory_f32().expect("memory_f32").clone());
        let logits = attributed_forward(instrument, ForwardKind::PrefillBlock, head_width, || {
            self.head.forward_with_memory_into(
                device,
                &mut self.head_arena,
                self.memory_bf16.as_ref().expect("memory_bf16"),
                total_seq_len,
                tail_buf_ref,
                tail_start_row,
                tail_rows,
                &lexical_buf,
                &record.questions,
                Some(&norm_tail_buf),
                precomputed_memory_f32.as_ref(),
            )
        })
        .map_err(map_joint_schema_error)?;

        // 10. Convert raw logits -> full-precision FP64 probabilities -> typed answers.
        let answers = build_decision_answers(&record.questions, &logits, &prepared.score_legends)?;

        Ok(DecisionResponse {
            model: prepared.model_name.clone(),
            answers,
            input_tokens: total_seq_len,
            output_tokens: 0,
            logits,
            reuse,
            schema_offset: record.schema_offset,
        })
    }
}

enum ClefResident {
    Qwen3_5(Box<Qwen3_5ClefResident>),
    Qwen4(Box<Qwen4ClefResident>),
}

impl ClefResident {
    fn on_memory_pressure(&mut self) {
        match self {
            Self::Qwen3_5(r) => r.on_memory_pressure(),
            Self::Qwen4(r) => r.on_memory_pressure(),
        }
    }

    fn clear_memory_cache(&mut self) {
        match self {
            Self::Qwen3_5(r) => r.clear_memory_cache(),
            Self::Qwen4(r) => r.clear_memory_cache(),
        }
    }

    fn prefix_matched_tokens_hint(&self, job: &PreparedDecision) -> usize {
        match self {
            Self::Qwen3_5(r) => r.prefix_matched_tokens_hint(job),
            Self::Qwen4(r) => r.prefix_matched_tokens_hint(job),
        }
    }

    fn execute(
        &mut self,
        prepared: PreparedDecision,
        cancel: &AtomicBool,
    ) -> Result<DecisionResponse, GenerationError> {
        match self {
            Self::Qwen3_5(r) => r.execute(prepared, cancel),
            Self::Qwen4(r) => {
                let outcome = r.execute(prepared, cancel);
                r.maybe_save_expert_hotset(false);
                outcome
            }
        }
    }

    fn shutdown_cold(&mut self) {
        match self {
            Self::Qwen3_5(r) => {
                if let Some(prefix) = r.prefix.as_mut() {
                    prefix.shutdown_cold();
                }
            }
            Self::Qwen4(r) => r.shutdown_cold(),
        }
    }
}

fn build_decision_answers(
    questions: &[EncodedQuestion],
    logits: &[Vec<f32>],
    score_legends: &[Option<Vec<(String, Value)>>],
) -> Result<Vec<(String, DecisionAnswer)>, GenerationError> {
    if questions.len() != logits.len() {
        return Err(GenerationError::Device(format!(
            "joint head returned {} logit vectors for {} questions",
            logits.len(),
            questions.len()
        )));
    }
    let mut out = Vec::with_capacity(questions.len());
    for (idx, (question, q_logits)) in questions.iter().zip(logits.iter()).enumerate() {
        if q_logits.len() != question.option_ids.len() {
            return Err(GenerationError::Device(format!(
                "question '{}' returned {} logits for {} options",
                question.question_id,
                q_logits.len(),
                question.option_ids.len()
            )));
        }
        let probs = logits_to_probabilities(q_logits);
        if probs.iter().any(|p| !p.is_finite()) {
            return Err(GenerationError::Device(format!(
                "non-finite probabilities for question '{}'",
                question.question_id
            )));
        }
        let answer = match question.question_type {
            QuestionType::Noul => {
                // `option_ids` is always `["true", "false"]`.
                let p_true = probs.first().copied().unwrap_or(0.0);
                DecisionAnswer::Noul { noul: p_true }
            }
            QuestionType::Choice => {
                let mut best_idx = 0usize;
                let mut best_p = probs[0];
                for (i, &p) in probs.iter().enumerate().skip(1) {
                    if p > best_p {
                        best_p = p;
                        best_idx = i;
                    }
                }
                let probabilities = question.option_ids.iter().cloned().zip(probs).collect();
                DecisionAnswer::Choice {
                    choice: question.option_ids[best_idx].clone(),
                    confidence: best_p,
                    probabilities,
                }
            }
            QuestionType::Score => {
                let mut expected_score = 0.0_f64;
                let mut max_p = 0.0_f64;
                for (i, &p) in probs.iter().enumerate() {
                    expected_score += (i as f64) * p;
                    if p > max_p {
                        max_p = p;
                    }
                }
                let legend = score_legends
                    .get(idx)
                    .and_then(|opt| opt.clone())
                    .unwrap_or_else(|| {
                        question
                            .option_ids
                            .iter()
                            .map(|id| (id.clone(), Value::Null))
                            .collect()
                    });
                let probabilities = question.option_ids.iter().cloned().zip(probs).collect();
                DecisionAnswer::Score {
                    score: expected_score,
                    confidence: max_p,
                    legend,
                    probabilities,
                }
            }
        };
        out.push((question.question_id.clone(), answer));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Thread-safe ClefEngine handle + zero-GROUP_WINDOW LPM worker loop
// ---------------------------------------------------------------------------

struct QueuedDecision {
    prepared: PreparedDecision,
    cancel: Arc<AtomicBool>,
    reply: std::sync::mpsc::SyncSender<Result<DecisionResponse, DecisionFailure>>,
    skipped_rounds: usize,
}

enum ControlOp {
    ClearMemoryCache(std::sync::mpsc::SyncSender<()>),
}

struct DecisionQueue {
    entries: VecDeque<QueuedDecision>,
    control: VecDeque<ControlOp>,
    capacity: usize,
    closed: bool,
}

enum ClefKvPagesProbe {
    Qwen3_5(Arc<KvPagePool>),
    Qwen4(Arc<AtomicUsize>),
}

impl ClefKvPagesProbe {
    fn used_pages(&self) -> usize {
        match self {
            Self::Qwen3_5(pool) => pool.used_pages(),
            Self::Qwen4(pages) => pages.load(Ordering::Acquire),
        }
    }
}

struct ClefEngineInner {
    info: EngineInfo,
    planned_uma_bytes: Option<u64>,
    head_config: JointHeadConfig,
    tokenizer: Arc<ClefTokenizer>,
    visual_facts: Result<VisualSurfaceFacts, String>,
    max_images: usize,
    base_salt: String,
    kv_pages: ClefKvPagesProbe,
    intake: Arc<(Mutex<DecisionQueue>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
    closed: Arc<AtomicBool>,
    shutting_down: AtomicBool,
    pressure: Arc<dyn MemoryPressureSource>,
    clear_mem_generation: AtomicU64,
}

/// Cloneable, thread-safe handle to a resident Clef / SystemOne decision model.
///
/// Follows [`crate::Engine`]'s single-execution-thread ownership model while
/// omitting `GROUP_WINDOW` wait on idle `c = 1` requests and LPM-ordering
/// queued concurrent bursts over `input_ids[..schema_offset]`.
#[derive(Clone)]
pub struct ClefEngine {
    inner: Arc<ClefEngineInner>,
}

impl std::fmt::Debug for ClefEngine {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ClefEngine")
            .field("info", &self.inner.info)
            .field("head_config", &self.inner.head_config)
            .field("closed", &self.inner.closed.load(Ordering::Relaxed))
            .finish()
    }
}

struct LoadOutput {
    resident: ClefResident,
    info: EngineInfo,
    planned_uma_bytes: Option<u64>,
    head_config: JointHeadConfig,
    tokenizer: Arc<ClefTokenizer>,
    visual_facts: Result<VisualSurfaceFacts, String>,
    base_salt: String,
    kv_pages: ClefKvPagesProbe,
}

fn load_clef_resident(
    directory: &Path,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<LoadOutput, EngineError> {
    let head_cfg = match detect_joint_head(directory)
        .map_err(|error| EngineError::Model(error.to_string()))?
    {
        JointHeadDetection::Present(cfg) => cfg,
        JointHeadDetection::Absent => {
            return Err(EngineError::Model(format!(
                "no Clef JointSchemaHead found in '{}'",
                directory.display()
            )));
        }
        JointHeadDetection::Incomplete(reason) => {
            return Err(EngineError::Model(format!(
                "incomplete Clef decision checkpoint: {reason}"
            )));
        }
    };

    if qwen4::is_qwen4_directory(directory) {
        load_clef_qwen4_resident(directory, head_cfg, config, cold, pressure, options)
    } else {
        load_clef_qwen3_5_resident(directory, head_cfg, config, cold, pressure, options)
    }
}

fn load_clef_qwen4_resident(
    directory: &Path,
    head_cfg: JointHeadConfig,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<LoadOutput, EngineError> {
    let qwen4_cfg = Qwen4Config::from_dir(directory)
        .map_err(|error| EngineError::Model(format!("{CONFIG_FILE}: {error}")))?;
    head_cfg
        .validate_hidden_size(qwen4_cfg.text.hidden_size)
        .map_err(|error| EngineError::Model(error.to_string()))?;

    let compress_ratio = qwen4_cfg.text.indexer_compress_ratio.max(1);
    let min_page_size = compress_ratio.max(4);
    if let Some(pcfg) = config.prefix_cache.as_ref() {
        if pcfg.page_size < min_page_size || !pcfg.page_size.is_multiple_of(compress_ratio) {
            return Err(EngineError::InvalidConfig(format!(
                "EngineConfig.prefix_cache.page_size ({}) must be >= {min_page_size} and a multiple of indexer_compress_ratio ({compress_ratio}) for qwen4_moe",
                pcfg.page_size
            )));
        }
    }

    let visual_facts = qwen4_visual_surface_facts(&qwen4_cfg);
    let tokenizer = Arc::new(ClefTokenizer::Qwen4(
        Qwen4Tokenizer::open_dir(directory)
            .map_err(|error| EngineError::Model(format!("cannot open Qwen4 tokenizer: {error}")))?,
    ));

    let effective_prefix_cfg: Option<PrefixCacheConfig> = match (&config.prefix_cache, cold) {
        (Some(pcfg), Some(cold_cfg)) => {
            let mut merged = pcfg.clone();
            if merged.cold_dir.is_none() {
                merged.cold_dir = Some(cold_cfg.root);
                merged.cold_disk_quota = Some(cold_cfg.disk_quota);
            }
            Some(merged)
        }
        (Some(pcfg), None) => Some(pcfg.clone()),
        (None, Some(cold_cfg)) => Some(PrefixCacheConfig {
            page_size: DEFAULT_QWEN4_CLEF_PAGE_SIZE,
            gdn_chunk: 1,
            hot_bytes: 0,
            ttl_ms: 300_000,
            admission_total_bytes: 1 << 31,
            admission_session_bytes: 1 << 30,
            salt: "clef-qwen4".to_string(),
            cold_dir: Some(cold_cfg.root),
            cold_disk_quota: Some(cold_cfg.disk_quota),
        }),
        (None, None) => None,
    };

    let model_key = format!(
        "clef_qwen4/{}/w{}",
        qwen4_cfg.text.num_hidden_layers, head_cfg.width
    );
    let weights =
        Qwen4Weights::open(directory).map_err(|err| EngineError::Model(err.to_string()))?;
    let weights_key = weights.weight_identity().to_string();

    let startup_hotset = if !matches!(
        options.expert_residency,
        ExpertResidencyPolicy::ForceResident
    ) {
        effective_prefix_cfg.as_ref().and_then(|pcfg| {
            let base_root = pcfg.cold_dir.as_deref()?;
            let layout_key = format!(
                "kv-{}-idx-bf16-gdn-exact-p{}",
                config.kv_format, pcfg.page_size
            );
            let ns = Namespace::new(&model_key, &weights_key, &layout_key).with_salt(&pcfg.salt);
            let scoped_root = base_root.join(NamespaceDigest::of(&ns).as_hex());
            load_startup_hotset_profile(
                options.expert_residency,
                Some(base_root),
                std::slice::from_ref(&scoped_root),
                &weights_key,
                qwen4_cfg.text.num_hidden_layers,
                qwen4_cfg.text.num_experts,
                qwen4_cfg.text.num_experts_per_tok,
            )
        })
    } else {
        None
    };

    let ple_cache_rows =
        resolve_qwen4_clef_ple_cache_rows(directory, &qwen4_cfg, config.context, config.kv_format);
    let extra_kernels = required_joint_schema_kernels(HardwareTier::TensorOps);
    let runtime_options = Qwen4RuntimeOptions::default()
        .with_kv_format(config.kv_format)
        .with_activation_format(config.activation_format)
        .with_disable_async_schedule(options.disable_async_schedule)
        .with_expert_residency(options.expert_residency)
        .with_auto_expert_pool_cap_bytes(options.auto_expert_pool_cap_bytes)
        .with_skip_lm_head_repack(true)
        .with_ple_cache_rows(ple_cache_rows);

    let mut model = Qwen4Model::from_weights_with_kernels_and_hotset(
        &weights,
        runtime_options,
        &extra_kernels,
        startup_hotset.as_ref(),
    )
    .map_err(|err| match err {
        Qwen4ModelError::Gpu(g) => EngineError::Device(g.to_string()),
        other => EngineError::Model(other.to_string()),
    })?;
    drop(weights);
    let session = model
        .create_session(config.context)
        .map_err(|err| EngineError::Device(err.to_string()))?;
    let head = JointSchemaHead::open(model.device(), directory)
        .map_err(|error| EngineError::Model(format!("cannot open JointSchemaHead: {error}")))?;

    let resident_stats = model.resident_bytes();
    let (prefix, memory_cache, caller_salt, full_state_capture, prefix_hot_budget) =
        match effective_prefix_cfg {
            Some(prefix_config) => {
                let working_set =
                    usize::try_from(model.device().recommended_max_working_set_bytes())
                        .unwrap_or(usize::MAX);
                // Exclude offloaded `ple_disk_bytes` from GPU UMA prefix-cache budgeting.
                let gpu_resident =
                    usize::try_from(resident_stats.gpu_total()).unwrap_or(usize::MAX);
                let uma_remaining = working_set.saturating_sub(gpu_resident);
                let single_ckpt_bytes = qwen4_full_context_checkpoint_bytes(
                    &qwen4_cfg,
                    config.context,
                    config.kv_format,
                    CachedStateFormat::Exact,
                    None,
                );
                let geometry_target = single_ckpt_bytes
                    .saturating_mul(config.max_concurrency.max(1).saturating_add(1))
                    .max(MIN_QWEN4_CLEF_AUTO_HOT_CACHE_BYTES);
                let uma_safe_cap = Some((uma_remaining / 4).min(geometry_target).max(16 << 20));

                let layout_key = format!(
                    "kv-{}-idx-bf16-gdn-exact-p{}",
                    config.kv_format, prefix_config.page_size
                );

                let q4_cache = match Qwen4PrefixCache::<Qwen4CachedCheckpoint>::open(
                    &prefix_config,
                    &model_key,
                    &weights_key,
                    &layout_key,
                    uma_safe_cap,
                ) {
                    Ok(cache) => cache,
                    Err(Qwen4PrefixOpenError::Cold(error)) if options.cold_dir_optional => {
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = "clef",
                            "default cold prefix cache directory unavailable ({error}); continuing with hot cache only"
                        );
                        let mut fallback = prefix_config.clone();
                        fallback.cold_dir = None;
                        fallback.cold_disk_quota = None;
                        Qwen4PrefixCache::<Qwen4CachedCheckpoint>::open(
                            &fallback,
                            &model_key,
                            &weights_key,
                            &layout_key,
                            uma_safe_cap,
                        )
                        .map_err(|err| EngineError::Model(err.to_string()))?
                    }
                    Err(error) => return Err(EngineError::Model(error.to_string())),
                };

                let mem_budget = (prefix_config.hot_bytes / MEMORY_CACHE_BUDGET_DIVISOR)
                    .max(MIN_MEMORY_CACHE_BYTES);
                let hot_budget = (q4_cache.hot_budget_bytes() as u64).saturating_add(mem_budget);
                let mem_store =
                    MemoryPageStore::new(q4_cache.page_size(), head.memory_row_bytes(), mem_budget);
                // Exact FP32 GDN + PLE capture (`quantize_gdn_i8 = false`) for <= 1e-4 parity.
                let capture = model
                    .allocate_gpu_state_capture()
                    .map_err(|err| EngineError::Device(err.to_string()))?;
                (
                    Some(q4_cache),
                    Some(mem_store),
                    prefix_config.salt.clone(),
                    Some(capture),
                    hot_budget,
                )
            }
            None => (None, None, String::new(), None, 0),
        };

    let cold_root = prefix
        .as_ref()
        .and_then(|cache| cache.cold_root().map(Path::to_path_buf));
    let expert_hotset = init_hotset_tracker_and_prewarm(
        "clef",
        model.is_expert_streamed(),
        options.expert_residency,
        cold_root.as_deref(),
        &weights_key,
        Some((
            qwen4_cfg.text.num_hidden_layers,
            qwen4_cfg.text.num_experts,
            qwen4_cfg.text.num_experts_per_tok,
        )),
        startup_hotset.as_ref(),
        |profile| model.prewarm_expert_hotset(profile),
    );

    let ple_summary = if resident_stats.ple_disk_bytes > 0 {
        let mib = resident_stats.ple_disk_bytes as f64 / (1024.0 * 1024.0);
        if mib >= 1024.0 {
            format!("mmap ({:.1} GiB on disk)", mib / 1024.0)
        } else {
            format!("mmap ({mib:.1} MiB on disk)")
        }
    } else {
        "mmap".to_string()
    };
    let prefix_cache_summary = match prefix.as_ref() {
        Some(cache) => PrefixCacheSummary::On {
            page_size: cache.page_size(),
            hot_budget_bytes: cache.hot_budget_bytes() as u64,
            cold_tier: cold_root.as_ref().map(|p| p.display().to_string()),
        },
        None => PrefixCacheSummary::Off,
    };
    StartupEntryLog {
        device: DeviceSummary::from_device(model.device()),
        model: ModelSummary {
            model_type: "clef_qwen4".to_string(),
            topology: ModelTopology::SparseMoe,
            context: config.context,
            concurrency: config.max_concurrency,
        },
        precision: PrecisionSummary {
            weight_format: detect_weight_format(directory),
            kv_format: config.kv_format.to_string(),
            activation_format: config.activation_format.to_string(),
        },
        prefill_acceleration: PrefillAccelerationSummary::gpu_non_dense(),
        experts: Some(ExpertResidencySummary::from_residency_plan(
            model.residency_plan(),
        )),
        ple: Some(ple_summary),
        speculative: SpeculativeSummary::Off {
            reason: "decision model".to_string(),
        },
        prefix_cache: prefix_cache_summary,
    }
    .emit();

    let planned_uma_bytes = Some(resident_stats.gpu_total().saturating_add(prefix_hot_budget));

    let visual_engine_cache = if let Ok(ref facts) = visual_facts {
        let out_hidden_u32 = u32::try_from(facts.out_hidden_size).map_err(|_| {
            EngineError::Model(format!(
                "visual out_hidden_size {} does not fit u32",
                facts.out_hidden_size
            ))
        })?;
        let vcfg = VisualCacheConfig {
            max_bytes: 512 << 20,
            out_hidden_size: out_hidden_u32,
        };
        let admission = cache::admission::Admission::new(1 << 30, 1 << 30)
            .map_err(|error| EngineError::Model(format!("visual admission: {error}")))?;
        Some(VisualEngineCache::new(
            vcfg,
            Box::new(MetalVisualFeatureStorage::new()),
            admission,
            cache::admission::SessionId(1),
        ))
    } else {
        None
    };

    if config.gpu_keepalive {
        let _ = model.device().start_gpu_keepalive();
    }

    let qsa_layers = qwen4_cfg
        .text
        .layer_types
        .iter()
        .filter(|&&t| t == Qwen4LayerType::QwenSparseAttention)
        .count();
    let info = EngineInfo {
        hidden_size: qwen4_cfg.text.hidden_size,
        num_hidden_layers: qwen4_cfg.text.num_hidden_layers,
        full_attention_layers: qsa_layers,
        vocab_size: qwen4_cfg.text.vocab_size,
        context: config.context,
        max_context: qwen4_cfg.text.max_position_embeddings,
        queue_capacity: config.queue_capacity,
        max_concurrency: config.max_concurrency,
        sampling: NEUTRAL,
        eos_token_ids: Vec::new(),
        device_name: model.device().name(),
    };
    let head_config = *head.config();
    let qsa_committed_pages = Arc::new(AtomicUsize::new(model.qsa_kv_pool_stats().used_pages));
    let attribution = metal::attribution::instrument();

    let resident = ClefResident::Qwen4(Box::new(Qwen4ClefResident {
        model,
        session,
        qsa_committed_pages: Arc::clone(&qsa_committed_pages),
        head,
        head_arena: JointHeadArena::default(),
        prefix,
        memory_cache,
        expert_hotset,
        full_state_capture,
        interior_state_capture: None,
        visual_facts: visual_facts.clone(),
        visual_engine_cache,
        vision_scratch: Qwen4VisionScratchArena::new(),
        vision_batch_patches: Vec::new(),
        chunk_hidden_f32: None,
        tail_hidden_f32: None,
        memory_bf16: None,
        option_tokens_u32: None,
        gathered_options_f32: None,
        memory_guard: MemoryGuard::new(pressure),
        max_concurrency: config.max_concurrency,
        attribution,
    }));

    Ok(LoadOutput {
        resident,
        info,
        planned_uma_bytes,
        head_config,
        tokenizer,
        visual_facts,
        base_salt: caller_salt,
        kv_pages: ClefKvPagesProbe::Qwen4(qsa_committed_pages),
    })
}

fn load_clef_qwen3_5_resident(
    directory: &Path,
    head_cfg: JointHeadConfig,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<LoadOutput, EngineError> {
    let config_document = std::fs::read_to_string(directory.join(CONFIG_FILE))
        .map_err(|error| EngineError::Model(format!("cannot read {CONFIG_FILE}: {error}")))?;
    let qwen_config = QwenConfig::from_json(&config_document)
        .map_err(|error| EngineError::Model(format!("{CONFIG_FILE}: {error}")))?;
    head_cfg
        .validate_hidden_size(qwen_config.text.hidden_size)
        .map_err(|error| EngineError::Model(error.to_string()))?;

    let visual_facts = visual_surface_facts(&qwen_config);

    let tokenizer_document = std::fs::read_to_string(directory.join(TOKENIZER_FILE))
        .map_err(|error| EngineError::Model(format!("cannot read {TOKENIZER_FILE}: {error}")))?;
    let tokenizer = Arc::new(ClefTokenizer::Qwen3_5(
        Tokenizer::from_json(&tokenizer_document)
            .map_err(|error| EngineError::Model(format!("{TOKENIZER_FILE}: {error}")))?,
    ));

    let page_size = config
        .prefix_cache
        .as_ref()
        .map_or(metal::kv_pool::DEFAULT_KV_PAGE_SIZE, |prefix| {
            prefix.page_size
        });
    let base_pages = config.context.div_ceil(page_size).max(1);
    let slot_bytes = metal::kv_pool::KvPoolLayout::new(
        config.kv_format,
        qwen_config.text.full_attention_count(),
        page_size,
        qwen_config.text.num_key_value_heads,
        qwen_config.text.head_dim,
    )
    .map_err(|error| EngineError::Device(error.to_string()))?
    .slot_bytes();
    let pool_pages = if let Some(pool_bytes) = config.kv_pool_bytes {
        (pool_bytes as usize)
            .checked_div(slot_bytes)
            .unwrap_or(base_pages)
            .max(base_pages)
    } else {
        let prefix_pages = config.prefix_cache.as_ref().map_or(0, |prefix| {
            (prefix.hot_bytes as usize)
                .checked_div(slot_bytes)
                .unwrap_or(0)
        });
        // Decision models execute one request on GPU at a time (no multi-lane
        // decode), so active request pages + retained hot prefix pages suffice.
        base_pages
            .saturating_add(prefix_pages)
            .max(base_pages.saturating_mul(2))
    };

    let disable_ane_prefill = config.disable_ane_accelerate || options.disable_async_schedule;
    let startup_prefill_plan = metal::nn::system_prefill_acceleration(disable_ane_prefill);
    let mut extra_kernels = required_joint_schema_kernels(HardwareTier::TensorOps);
    if visual_facts.is_ok() {
        for kernel in tower_device_kernels() {
            if !extra_kernels.contains(&kernel) {
                extra_kernels.push(kernel);
            }
        }
    }
    if startup_prefill_plan == metal::routing::PrefillAccelerationPlan::Ane {
        for &kernel in metal::ane_ffn::KERNELS {
            if !extra_kernels.contains(&kernel) {
                extra_kernels.push(kernel);
            }
        }
    }

    let open_opts = OpenOptions::new(config.context)
        .with_extra_kernels(&extra_kernels)
        .with_identify(config.prefix_cache.is_some())
        .with_kv_format(config.kv_format)
        .with_page_size(page_size)
        .with_pool_pages(Some(pool_pages))
        .with_skip_lm_head_repack(true);

    let mut model = Model::open_with_options(directory, open_opts)
        .map_err(|error| EngineError::Device(error.to_string()))?;
    model.set_activation_format(config.activation_format);

    // Optional ANE prefill lane installation matching `qwen3_5_resident.rs`.
    if !config.disable_ane_accelerate
        && !options.disable_async_schedule
        && !qwen3_5::Weights::is_uzu_directory(directory)
        && model.device().prefill_acceleration(false)
            == metal::routing::PrefillAccelerationPlan::Ane
    {
        let _ = ane::prefill::AnePrefillLane::install_auto(&mut model, Default::default());
    }

    let head = JointSchemaHead::open(model.device(), directory)
        .map_err(|error| EngineError::Model(format!("cannot open JointSchemaHead: {error}")))?;

    // Prefix cache (KV + GDN + optional SSD ColdTier) paired with BF16 memory store.
    let (prefix, memory_cache, caller_salt) = match config.prefix_cache.as_ref() {
        Some(prefix_config) => {
            let weights_id = model
                .weight_identity()
                .ok_or_else(|| {
                    EngineError::Model(
                        "weight identity unavailable while prefix cache is enabled".to_string(),
                    )
                })?
                .to_string();
            let facts = NamespaceFacts {
                model: format!(
                    "clef_qwen3_5/{}/{}/w{}",
                    model.config().num_hidden_layers,
                    model.config().full_attention_interval,
                    head.config().width,
                ),
                weights: weights_id,
            };
            let effective_cold = cold.or_else(|| {
                prefix_config.cold_dir.as_ref().map(|root| ColdCacheConfig {
                    root: root.clone(),
                    disk_quota: prefix_config
                        .cold_disk_quota
                        .unwrap_or(crate::prefix_cache::PrefixCacheConfig::DEFAULT_COLD_DISK_QUOTA),
                })
            });
            let prefix_cache = match PrefixCache::new_with_cold_and_formats(
                prefix_config,
                &facts,
                model.config(),
                model.context(),
                effective_cold.as_ref(),
                model.kv_format(),
                options.cached_state_format,
            ) {
                Ok(cache) => cache,
                Err(crate::prefix_cache::PrefixCacheError::Cold(error))
                    if options.cold_dir_optional =>
                {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = "clef",
                        "default cold prefix cache directory unavailable ({error}); continuing with hot cache only"
                    );
                    let mut fallback = prefix_config.clone();
                    fallback.cold_dir = None;
                    fallback.cold_disk_quota = None;
                    PrefixCache::new_with_cold_and_formats(
                        &fallback,
                        &facts,
                        model.config(),
                        model.context(),
                        None,
                        model.kv_format(),
                        options.cached_state_format,
                    )
                    .map_err(|err| EngineError::Model(err.to_string()))?
                }
                Err(error) => return Err(EngineError::Model(error.to_string())),
            };

            let mem_budget =
                (prefix_config.hot_bytes / MEMORY_CACHE_BUDGET_DIVISOR).max(MIN_MEMORY_CACHE_BYTES);
            let mem_store = MemoryPageStore::new(
                prefix_cache.config().page_size(),
                head.memory_row_bytes(),
                mem_budget,
            );
            (
                Some(prefix_cache),
                Some(mem_store),
                prefix_config.salt.clone(),
            )
        }
        None => (None, None, String::new()),
    };

    // Optional visual tower (supports both 4096-wide 9B/Clef-Flash and 5120-wide 27B).
    let (tower_weights, uploaded_tower_weights, visual_engine_cache) =
        if let Ok(ref facts) = visual_facts {
            let weights = qwen3_5::weights::Weights::open(directory)
                .map_err(|error| EngineError::Model(format!("weights open for tower: {error}")))?;
            let folded = load_tower_weights(&weights, facts.out_hidden_size)
                .map_err(|error| EngineError::Model(format!("visual tower load: {error}")))?;
            let uploaded = upload_tower_weights(model.device(), &folded).map_err(|error| {
                EngineError::Device(format!("visual tower upload at open: {error}"))
            })?;
            let out_hidden_u32 = u32::try_from(facts.out_hidden_size).map_err(|_| {
                EngineError::Model(format!(
                    "visual out_hidden_size {} does not fit u32",
                    facts.out_hidden_size
                ))
            })?;
            let vcfg = VisualCacheConfig {
                max_bytes: 512 << 20,
                out_hidden_size: out_hidden_u32,
            };
            let admission = cache::admission::Admission::new(1 << 30, 1 << 30)
                .map_err(|error| EngineError::Model(format!("visual admission: {error}")))?;
            let vcache = VisualEngineCache::new(
                vcfg,
                Box::new(MetalVisualFeatureStorage::new()),
                admission,
                cache::admission::SessionId(1),
            );
            (
                Some(Arc::new(folded)),
                Some(Arc::new(uploaded)),
                Some(vcache),
            )
        } else {
            (None, None, None)
        };

    if config.gpu_keepalive {
        let _ = model.device().start_gpu_keepalive();
    }

    let info = EngineInfo {
        hidden_size: model.config().hidden_size,
        num_hidden_layers: model.config().num_hidden_layers,
        full_attention_layers: model.config().full_attention_count(),
        vocab_size: model.config().vocab_size,
        context: model.context(),
        max_context: model.config().max_position_embeddings,
        queue_capacity: config.queue_capacity,
        max_concurrency: config.max_concurrency,
        sampling: NEUTRAL,
        eos_token_ids: Vec::new(),
        device_name: model.device().name(),
    };
    let kv_pool = Arc::clone(model.kv_pool());
    let head_config = *head.config();
    let attribution = metal::attribution::instrument();

    let resident = ClefResident::Qwen3_5(Box::new(Qwen3_5ClefResident {
        model,
        head,
        head_arena: JointHeadArena::default(),
        prefix,
        memory_cache,
        cached_state_format: options.cached_state_format,
        visual_facts: visual_facts.clone(),
        tower_weights,
        uploaded_tower_weights,
        visual_engine_cache,
        vision_scratch: VisionScratchArena::default(),
        chunk_hidden_f32: None,
        tail_hidden_f32: None,
        memory_bf16: None,
        option_tokens_u32: None,
        gathered_options_f32: None,
        memory_guard: MemoryGuard::new(pressure),
        attribution,
    }));

    Ok(LoadOutput {
        resident,
        info,
        planned_uma_bytes: None,
        head_config,
        tokenizer,
        visual_facts,
        base_salt: caller_salt,
        kv_pages: ClefKvPagesProbe::Qwen3_5(kv_pool),
    })
}

/// Select the next decision job from `pending` using Longest Prefix Match (LPM)
/// over `input_ids[..schema_offset]` with starvation protection.
fn select_next_lpm_decision(
    resident: &ClefResident,
    pending: &mut VecDeque<QueuedDecision>,
) -> Option<QueuedDecision> {
    let n = pending.len();
    if n == 0 {
        return None;
    }
    if n == 1 {
        return pending.pop_front();
    }

    // Phase 1: Starvation guard — promote the oldest job bypassed >= LPM_STARVATION_ROUNDS.
    if let Some(pos) = pending
        .iter()
        .position(|entry| entry.skipped_rounds >= LPM_STARVATION_ROUNDS)
    {
        let chosen = pending.remove(pos);
        for entry in pending.iter_mut() {
            entry.skipped_rounds = entry.skipped_rounds.saturating_add(1);
        }
        return chosen;
    }

    // Phase 2: Pick highest `(matched_tokens DESC, shared_cohort_size DESC, FIFO)`.
    let matched: Vec<usize> = pending
        .iter()
        .map(|entry| resident.prefix_matched_tokens_hint(&entry.prepared))
        .collect();
    let mut cohort_counts: HashMap<u64, usize> = HashMap::new();
    for entry in pending.iter() {
        let h = entry.prepared.cohort_hash;
        if h != 0 {
            *cohort_counts.entry(h).or_insert(0) += 1;
        }
    }

    let best_idx = (0..n)
        .min_by(|&a, &b| {
            let ca = cohort_counts
                .get(&pending[a].prepared.cohort_hash)
                .copied()
                .unwrap_or(0);
            let cb = cohort_counts
                .get(&pending[b].prepared.cohort_hash)
                .copied()
                .unwrap_or(0);
            matched[b]
                .cmp(&matched[a])
                .then_with(|| cb.cmp(&ca))
                .then_with(|| a.cmp(&b))
        })
        .unwrap_or(0);

    let chosen = pending.remove(best_idx);
    for entry in pending.iter_mut() {
        entry.skipped_rounds = entry.skipped_rounds.saturating_add(1);
    }
    chosen
}

fn serve_clef(
    mut resident: ClefResident,
    intake: Arc<(Mutex<DecisionQueue>, Condvar)>,
    closed: &AtomicBool,
) {
    struct CloseOnDrop<'a> {
        intake: &'a (Mutex<DecisionQueue>, Condvar),
        closed: &'a AtomicBool,
    }
    impl Drop for CloseOnDrop<'_> {
        fn drop(&mut self) {
            self.closed.store(true, Ordering::Release);
            let (lock, cvar) = self.intake;
            let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
            queue.closed = true;
            while let Some(job) = queue.entries.pop_front() {
                let _ = job
                    .reply
                    .send(Err(DecisionFailure::Engine(EngineError::WorkerGone)));
            }
            while let Some(op) = queue.control.pop_front() {
                match op {
                    ControlOp::ClearMemoryCache(tx) => {
                        let _ = tx.send(());
                    }
                }
            }
            cvar.notify_all();
        }
    }

    let _guard = CloseOnDrop {
        intake: intake.as_ref(),
        closed,
    };

    let (lock, cvar) = &*intake;
    loop {
        resident.on_memory_pressure();
        let next_job = {
            let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
            while queue.entries.is_empty() && queue.control.is_empty() && !queue.closed {
                let (next_q, timeout) = cvar
                    .wait_timeout(queue, Duration::from_millis(250))
                    .unwrap_or_else(|e| e.into_inner());
                queue = next_q;
                if timeout.timed_out()
                    && queue.entries.is_empty()
                    && queue.control.is_empty()
                    && !queue.closed
                {
                    drop(queue);
                    resident.on_memory_pressure();
                    queue = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            }

            // Drain any pending synchronous control operations before serving.
            let controls: Vec<ControlOp> = queue.control.drain(..).collect();
            if !controls.is_empty() {
                drop(queue);
                for op in controls {
                    match op {
                        ControlOp::ClearMemoryCache(tx) => {
                            resident.clear_memory_cache();
                            let _ = tx.send(());
                        }
                    }
                }
                continue;
            }

            if queue.entries.is_empty() && queue.closed {
                break;
            }

            // Prune cancelled entries immediately without touching the GPU.
            let mut live = VecDeque::with_capacity(queue.entries.len());
            while let Some(entry) = queue.entries.pop_front() {
                if entry.cancel.load(Ordering::Acquire) {
                    let _ = entry
                        .reply
                        .send(Err(DecisionFailure::Request(GenerationError::Cancelled)));
                } else {
                    live.push_back(entry);
                }
            }
            queue.entries = live;
            if queue.entries.is_empty() {
                continue;
            }

            // Zero `GROUP_WINDOW`: dispatch immediately! When multiple requests
            // are already queued, order by LPM over `input_ids[..schema_offset]`.
            select_next_lpm_decision(&resident, &mut queue.entries)
        };

        let Some(job) = next_job else {
            continue;
        };

        let outcome = resident
            .execute(job.prepared, &job.cancel)
            .map_err(DecisionFailure::Request);
        let _ = job.reply.send(outcome);
    }

    resident.shutdown_cold();
}

impl ClefEngine {
    /// Open a Clef decision checkpoint on its own execution thread with default
    /// [`EngineOpenOptions`].
    pub fn open(directory: &Path, config: EngineConfig) -> Result<Self, EngineError> {
        Self::open_with_cold(directory, config, None, EngineOpenOptions::default())
    }

    /// Open a Clef decision checkpoint with explicit [`EngineOpenOptions`].
    pub fn open_with_options(
        directory: &Path,
        config: EngineConfig,
        options: EngineOpenOptions,
    ) -> Result<Self, EngineError> {
        Self::open_with_cold(directory, config, None, options)
    }

    /// Open a Clef decision checkpoint with optional SSD cold tier and explicit
    /// [`EngineOpenOptions`].
    pub fn open_with_cold(
        directory: &Path,
        config: EngineConfig,
        cold: Option<ColdCacheConfig>,
        options: EngineOpenOptions,
    ) -> Result<Self, EngineError> {
        Self::open_with_pressure(
            directory,
            config,
            cold,
            options,
            Arc::new(MacOsMemoryPressure::default()),
        )
    }

    /// Open a Clef decision checkpoint with an explicit [`MemoryPressureSource`].
    pub fn open_with_pressure(
        directory: &Path,
        config: EngineConfig,
        cold: Option<ColdCacheConfig>,
        options: EngineOpenOptions,
        pressure: Arc<dyn MemoryPressureSource>,
    ) -> Result<Self, EngineError> {
        config.validate()?;

        let dir_owned = directory.to_path_buf();
        let queue_capacity = config.queue_capacity;
        let max_images = config.max_images;
        let pressure_for_worker = Arc::clone(&pressure);
        let intake = Arc::new((
            Mutex::new(DecisionQueue {
                entries: VecDeque::with_capacity(queue_capacity),
                control: VecDeque::new(),
                capacity: queue_capacity,
                closed: false,
            }),
            Condvar::new(),
        ));
        let intake_for_worker = Arc::clone(&intake);
        let closed = Arc::new(AtomicBool::new(false));
        let closed_for_worker = Arc::clone(&closed);

        type ReadyPayload = (
            EngineInfo,
            Option<u64>,
            JointHeadConfig,
            Arc<ClefTokenizer>,
            Result<VisualSurfaceFacts, String>,
            String,
            ClefKvPagesProbe,
        );
        let (ready_tx, ready_rx) = sync_channel::<Result<ReadyPayload, EngineError>>(1);

        let worker = std::thread::Builder::new()
            .name("genie-clef".to_string())
            .spawn(move || {
                metal::os::set_current_thread_user_interactive_qos();
                let loaded = match load_clef_resident(
                    &dir_owned,
                    &config,
                    cold,
                    pressure_for_worker,
                    options,
                ) {
                    Ok(out) => out,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                if ready_tx
                    .send(Ok((
                        loaded.info,
                        loaded.planned_uma_bytes,
                        loaded.head_config,
                        loaded.tokenizer,
                        loaded.visual_facts,
                        loaded.base_salt,
                        loaded.kv_pages,
                    )))
                    .is_err()
                {
                    return;
                }
                serve_clef(loaded.resident, intake_for_worker, &closed_for_worker);
            })
            .map_err(|error| {
                EngineError::Device(format!("cannot start the clef execution thread: {error}"))
            })?;

        let (info, planned_uma_bytes, head_config, tokenizer, visual_facts, base_salt, kv_pages) =
            match ready_rx.recv() {
                Ok(Ok(payload)) => payload,
                Ok(Err(error)) => {
                    let _ = worker.join();
                    return Err(error);
                }
                Err(_) => {
                    let _ = worker.join();
                    return Err(EngineError::WorkerGone);
                }
            };

        Ok(Self {
            inner: Arc::new(ClefEngineInner {
                info,
                planned_uma_bytes,
                head_config,
                tokenizer,
                visual_facts,
                max_images,
                base_salt,
                kv_pages,
                intake,
                worker: Mutex::new(Some(worker)),
                closed,
                shutting_down: AtomicBool::new(false),
                pressure,
                clear_mem_generation: AtomicU64::new(0),
            }),
        })
    }

    /// Static description of the resident backbone and runtime limits.
    pub fn info(&self) -> EngineInfo {
        self.inner.info.clone()
    }

    /// Actual post-open planned GPU UMA footprint in bytes (weights + active
    /// MoE expert slot pool + workspace + prefix/memory budgets, excluding
    /// offloaded mmap/NVMe tables), or `None` when unreported.
    pub fn planned_uma_bytes(&self) -> Option<u64> {
        self.inner.planned_uma_bytes
    }

    /// Validated [`JointHeadConfig`] loaded from `joint_head_config.json`.
    pub fn head_config(&self) -> JointHeadConfig {
        self.inner.head_config
    }

    /// Number of physical KV pages currently held in use (active requests plus
    /// retained hot prefix-cache pages).
    pub fn kv_used_pages(&self) -> usize {
        self.inner.kv_pages.used_pages()
    }

    /// Synchronously evict all BF16 `memory` pages while leaving `(KV, GDN)`
    /// prefix-cache state intact (used for memory-pressure shedding and
    /// 3-track fault-injection verification).
    pub fn clear_memory_prefix_cache(&self) {
        if self.inner.closed.load(Ordering::Acquire) {
            return;
        }
        let (tx, rx) = sync_channel::<()>(1);
        {
            let (lock, cvar) = &*self.inner.intake;
            let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
            if queue.closed {
                return;
            }
            queue.control.push_back(ControlOp::ClearMemoryCache(tx));
            self.inner
                .clear_mem_generation
                .fetch_add(1, Ordering::Relaxed);
            cvar.notify_one();
        }
        if let Err(error) = rx.recv_timeout(Duration::from_secs(30)) {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = "clef",
                "clear_memory_prefix_cache timed out or worker gone ({error}); memory pages may still be resident"
            );
        }
    }

    /// Score all questions in `request` synchronously in a single forward pass,
    /// observing `cancel` before and between prefill chunks.
    pub fn decide(
        &self,
        request: DecisionRequest,
        cancel: Arc<AtomicBool>,
    ) -> Result<DecisionResponse, DecisionFailure> {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(DecisionFailure::Engine(EngineError::WorkerGone));
        }
        if cancel.load(Ordering::Acquire) {
            return Err(DecisionFailure::Request(GenerationError::Cancelled));
        }
        if self.inner.pressure.level() == MemoryPressureLevel::Critical {
            let (_lock, cvar) = &*self.inner.intake;
            cvar.notify_one();
            return Err(DecisionFailure::Engine(EngineError::Overloaded(
                "macOS memory pressure is critical".to_string(),
            )));
        }

        // Decode images and run exact `encode_record` on the calling thread in
        // parallel across concurrent callers before entering the GPU queue.
        let prepared = prepare_decision_request(
            request,
            &self.inner.tokenizer,
            &self.inner.visual_facts,
            self.inner.info.context,
            self.inner.max_images,
            &self.inner.base_salt,
        )
        .map_err(DecisionFailure::Request)?;

        if cancel.load(Ordering::Acquire) {
            return Err(DecisionFailure::Request(GenerationError::Cancelled));
        }

        let (reply_tx, reply_rx) = sync_channel(1);
        {
            let (lock, cvar) = &*self.inner.intake;
            let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
            if queue.closed {
                return Err(DecisionFailure::Engine(EngineError::WorkerGone));
            }
            if queue.entries.len() >= queue.capacity {
                return Err(DecisionFailure::Engine(EngineError::QueueFull {
                    capacity: self.inner.info.queue_capacity,
                }));
            }
            queue.entries.push_back(QueuedDecision {
                prepared,
                cancel,
                reply: reply_tx,
                skipped_rounds: 0,
            });
            cvar.notify_one();
        }

        match reply_rx.recv() {
            Ok(result) => result,
            Err(_) => Err(DecisionFailure::Engine(EngineError::WorkerGone)),
        }
    }

    /// Stop the `"genie-clef"` execution thread, flush any pending ColdTier
    /// writes, and join cleanly. Safe to call more than once.
    pub fn shutdown(&self) {
        if self.inner.shutting_down.swap(true, Ordering::AcqRel) {
            return;
        }
        self.inner.closed.store(true, Ordering::Release);
        {
            let (lock, cvar) = &*self.inner.intake;
            let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
            queue.closed = true;
            cvar.notify_all();
        }
        let mut slot = self.inner.worker.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(worker) = slot.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for ClefEngineInner {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.intake;
        let mut queue = lock.lock().unwrap_or_else(|e| e.into_inner());
        queue.closed = true;
        cvar.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_page_store_evicts_lru_leaves_and_never_orphans_children() {
        let ns = Namespace::new("clef", "w", "l").with_salt("s");
        let mut store = MemoryPageStore::new(4, 2, 16); // 8 bytes per page -> max 2 pages

        // Branch A: 2 pages ([1..5], [5..9]) -> fills 16 bytes
        store.store_pages(&ns, &[1, 2, 3, 4, 5, 6, 7, 8], &[1u8; 16]);
        assert_eq!(store.live_bytes, 16);
        assert_eq!(store.match_prefix(&ns, &[1, 2, 3, 4, 5, 6, 7, 8]).len(), 2);

        // Branch B shares page 0 ([1..5]) and adds sibling page 1 ([9..13]):
        // must evict leaf [5..9] (not root [1..5]!) so both [1..5] and [9..13] stay resident.
        store.store_pages(&ns, &[1, 2, 3, 4, 9, 10, 11, 12], &[2u8; 16]);
        assert_eq!(store.live_bytes, 16);
        assert_eq!(
            store.match_prefix(&ns, &[1, 2, 3, 4, 9, 10, 11, 12]).len(),
            2
        );
        assert_eq!(store.match_prefix(&ns, &[1, 2, 3, 4, 5, 6, 7, 8]).len(), 1);
        assert_eq!(store.leaves.len(), 1);

        // Evicting a chain cascades cleanly: once leaf [9..13] is evicted,
        // its parent [1..5] becomes a leaf and is eligible for subsequent eviction.
        store.evict_fraction(0.5);
        assert_eq!(store.live_bytes, 8);
        assert_eq!(store.leaves.len(), 1);
        assert_eq!(
            store.match_prefix(&ns, &[1, 2, 3, 4, 9, 10, 11, 12]).len(),
            1
        );
        store.evict_fraction(0.5);
        assert_eq!(store.live_bytes, 0);
        assert!(store.leaves.is_empty());

        // Single-page budget overflow sets the one-shot warning guard and stores nothing.
        let mut tiny_store = MemoryPageStore::new(4, 2, 4);
        assert!(!tiny_store.budget_warned);
        tiny_store.store_pages(&ns, &[1, 2, 3, 4], &[1u8; 8]);
        assert!(tiny_store.budget_warned);
        assert_eq!(tiny_store.live_bytes, 0);
    }

    #[test]
    fn visual_prefix_salt_ignores_suffix_spans_outside_schema_offset() {
        let geom = PatchGeometry::new(16, 2, 2).expect("geom");
        let plan_a = VisualPlan::image(geom, 64, 64).expect("plan a");
        let plan_b = VisualPlan::image(geom, 64, 64).expect("plan b");
        let rgb_a = vec![10u8; 64 * 64 * 3];
        let rgb_b = vec![200u8; 64 * 64 * 3];
        let positions: Vec<[u32; 3]> = (0..128).map(|i| [i, 0, 0]).collect();

        let prefix_only = vec![VisualSpan {
            start: 10,
            end: 20,
            image_index: 0,
        }];
        let with_suffix = vec![
            VisualSpan {
                start: 10,
                end: 20,
                image_index: 0,
            },
            VisualSpan {
                start: 70,
                end: 90,
                image_index: 1,
            },
        ];

        let imgs_one = [(plan_a.clone(), 64, 64, rgb_a.as_slice())];
        let imgs_two = [
            (plan_a, 64, 64, rgb_a.as_slice()),
            (plan_b, 64, 64, rgb_b.as_slice()),
        ];

        let salt_a = compute_visual_prefix_salt("base", &prefix_only, 64, &imgs_one, &positions);
        let salt_b = compute_visual_prefix_salt("base", &with_suffix, 64, &imgs_two, &positions);
        assert_eq!(
            salt_a, salt_b,
            "suffix visual span past schema_offset must not change prefix visual salt"
        );

        // Changing pixel bytes of the prefix image MUST change the salt.
        let rgb_a_diff = vec![11u8; 64 * 64 * 3];
        let imgs_diff = [(
            VisualPlan::image(geom, 64, 64).expect("plan"),
            64,
            64,
            rgb_a_diff.as_slice(),
        )];
        let salt_diff =
            compute_visual_prefix_salt("base", &prefix_only, 64, &imgs_diff, &positions);
        assert_ne!(salt_a, salt_diff);
    }

    #[test]
    fn repeated_asset_placeholder_over_max_merged_tokens_returns_invalid_request() {
        fn make_solid_png(width: u32, height: u32) -> Vec<u8> {
            fn crc32(data: &[u8]) -> u32 {
                let mut crc = 0xffff_ffffu32;
                for &b in data {
                    crc ^= u32::from(b);
                    for _ in 0..8 {
                        let mask = (crc & 1).wrapping_neg();
                        crc = (crc >> 1) ^ (0xedb8_8320 & mask);
                    }
                }
                !crc
            }
            fn adler32(data: &[u8]) -> u32 {
                let (mut s1, mut s2) = (1u32, 0u32);
                for &b in data {
                    s1 = (s1 + u32::from(b)) % 65_521;
                    s2 = (s2 + s1) % 65_521;
                }
                (s2 << 16) | s1
            }
            fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
                out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
                let start = out.len();
                out.extend_from_slice(tag);
                out.extend_from_slice(payload);
                out.extend_from_slice(&crc32(&out[start..]).to_be_bytes());
            }
            let row_len = 1 + (width as usize) * 3;
            let mut raw = vec![128u8; (height as usize) * row_len];
            for y in 0..height as usize {
                raw[y * row_len] = 0; // filter None
            }
            let mut zlib = vec![0x78, 0x01];
            let mut pos = 0;
            while pos < raw.len() {
                let take = (raw.len() - pos).min(65_535);
                zlib.push(u8::from(pos + take == raw.len()));
                let len = take as u16;
                zlib.extend_from_slice(&len.to_le_bytes());
                zlib.extend_from_slice(&(!len).to_le_bytes());
                zlib.extend_from_slice(&raw[pos..pos + take]);
                pos += take;
            }
            zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
            let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
            let mut ihdr = Vec::with_capacity(13);
            ihdr.extend_from_slice(&width.to_be_bytes());
            ihdr.extend_from_slice(&height.to_be_bytes());
            ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
            chunk(&mut out, b"IHDR", &ihdr);
            chunk(&mut out, b"IDAT", &zlib);
            chunk(&mut out, b"IEND", &[]);
            out
        }
        let png_bytes = make_solid_png(1024, 1024);

        let mut vocab = serde_json::Map::new();
        for b in 0x20u8..=0x7eu8 {
            vocab.insert((b as char).to_string(), serde_json::json!(u32::from(b)));
        }
        vocab.insert("Ċ".to_owned(), serde_json::json!(200));
        vocab.insert("Ġ".to_owned(), serde_json::json!(201));
        vocab.insert("ĉ".to_owned(), serde_json::json!(202));
        let tok_json = serde_json::json!({
            "added_tokens": [
                {"id": 250, "content": "<|im_start|>", "special": true},
                {"id": 251, "content": "<|im_end|>", "special": true},
                {"id": 252, "content": "<|vision_start|>", "special": true},
                {"id": 253, "content": "<|vision_end|>", "special": true},
                {"id": 254, "content": "<|image_pad|>", "special": true},
                {"id": 255, "content": "<think>", "special": true},
                {"id": 256, "content": "</think>", "special": true},
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Split", "pattern": {"Regex": ".|\\n"}},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        let tokenizer = ClefTokenizer::Qwen3_5(
            Tokenizer::from_json(&tok_json.to_string()).expect("synthetic tokenizer"),
        );
        let facts = Ok(VisualSurfaceFacts {
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            image_token_id: 254,
            video_token_id: 254,
            vision_start_token_id: 252,
            vision_end_token_id: 253,
            out_hidden_size: 2048,
        });
        let req = DecisionRequest {
            model: "clef-test".to_owned(),
            state: serde_json::json!({
                "refs": ["IMG", "IMG", "IMG", "IMG", "IMG", "IMG", "IMG", "IMG", "IMG"]
            }),
            questions: vec![(
                "q0".to_owned(),
                QuestionSpec::Noul {
                    instructions: Some(serde_json::Value::String("ok".to_owned())),
                    criteria: None,
                },
            )],
            assets: vec![DecisionAsset {
                key: "IMG".to_owned(),
                image_bytes: png_bytes,
            }],
            images: Vec::new(),
            max_length: None,
            max_state_tokens: None,
        };
        let err = prepare_decision_request(
            req,
            &tokenizer,
            &facts,
            65_536,
            crate::DEFAULT_MAX_IMAGES,
            "clef-test",
        )
        .err()
        .expect("9x repeated 1024-token asset exceeds default 8192 merged token limit");
        match err {
            GenerationError::InvalidRequest(msg) => {
                assert!(
                    msg.contains("cannot build visual position table"),
                    "unexpected invalid request message: {msg}"
                );
            }
            other => panic!("expected GenerationError::InvalidRequest (HTTP 400), got {other:?}"),
        }

        // Also verify `request.max_length` (below server `context`) bounds visual limits.
        let req_capped = DecisionRequest {
            model: "clef-test".to_owned(),
            state: serde_json::json!({"ok": true}),
            questions: vec![(
                "q0".to_owned(),
                QuestionSpec::Noul {
                    instructions: Some(serde_json::Value::String("ok".to_owned())),
                    criteria: None,
                },
            )],
            assets: Vec::new(),
            images: vec![make_solid_png(1024, 1024); 2],
            max_length: Some(1_024),
            max_state_tokens: None,
        };
        let err_capped = prepare_decision_request(
            req_capped,
            &tokenizer,
            &facts,
            65_536,
            crate::DEFAULT_MAX_IMAGES,
            "clef-test",
        )
        .err()
        .expect("2x 1024-token images exceed caller max_length=1024 visual token budget");
        match err_capped {
            GenerationError::InvalidRequest(msg) => {
                assert!(
                    msg.contains("visual request exceeds limits"),
                    "expected visual request limit refusal under max_length=1024, got: {msg}"
                );
            }
            other => panic!("expected GenerationError::InvalidRequest (HTTP 400), got {other:?}"),
        }
    }
}
