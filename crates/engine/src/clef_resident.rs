//! Resident non-autoregressive Clef / SystemOne decision model (`Qwen3.5` backbone
//! + [`joint_schema::JointSchemaHead`]).
//!
//! Runs a single chunked post-`final_norm` forward pass without `lm_head` matmuls
//! or MXU `lm_head` repacking, projects prefix chunks strictly below `schema_offset`
//! immediately into canonical BF16 `memory [T, width]`, pairs Genie's [`PrefixCache`]
//! (`KV` + `GDN` + optional SSD `ColdTier`) with a bounded page-aligned BF16
//! [`MemoryPageStore`] for coherent 3-track prefix caching, dispatches idle `c = 1`
//! requests with zero `GROUP_WINDOW` delay, and orders concurrent bursts by Longest
//! Prefix Match (LPM) over `input_ids[..schema_offset]`.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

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
use serde_json::Value;
use vision::decode::decode_to_rgb;
use vision::geometry::PatchGeometry;
use vision::positions::{
    build_position_table, PlaceholderKind, PositionTable, RowToken, VisionGrid, VisionSpan,
};
use vision::VisualPlan;

use crate::config::{CachedStateFormat, EngineConfig, EngineOpenOptions};
use crate::engine::LPM_STARVATION_ROUNDS;
use crate::error::{EngineError, GenerationError};
use crate::info::EngineInfo;
use crate::memory_guard::{
    MacOsMemoryPressure, MemoryGuard, MemoryPressureLevel, MemoryPressureSource, ShedAction,
};
use crate::prefix_cache::{
    cold_refusal_is_ordinary, cold_unix_ms, ColdCacheConfig, NamespaceFacts, PrefixCache,
    ReuseTelemetry,
};
use crate::qwen3_5_resident::{
    checkpoint_rotary_offset_at, load_tower_weights, produce_visual_features_with_arena,
    text_run_rotary_offset, tower_device_kernels, upload_tower_weights, visual_cache_key,
    visual_surface_facts, DecodedRgb, TowerWeights, UploadedWeights, VisionScratchArena,
    VisualSurfaceFacts,
};
use crate::sampling::NEUTRAL;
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

fn prepare_decision_request(
    request: DecisionRequest,
    tokenizer: &Tokenizer,
    visual_facts: &Result<VisualSurfaceFacts, String>,
    context: usize,
    base_salt: &str,
) -> Result<PreparedDecision, GenerationError> {
    if request.questions.is_empty() {
        return Err(GenerationError::InvalidRequest(
            "questions must contain at least one entry".to_string(),
        ));
    }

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
        vision::plan_request(&plans).map_err(|error| {
            GenerationError::InvalidRequest(format!("visual request exceeds limits: {error}"))
        })?;
    }

    let record = encode_record(
        &RecordInput {
            state: &request.state,
            questions: &request.questions,
            assets: &asset_placeholders,
            images: &image_placeholders,
            max_length: context,
            max_state_tokens: None,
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

        let table = build_position_table(&row_tokens, &pos_spans, facts.spatial_merge_size)
            .map_err(|error| {
                GenerationError::Device(format!("cannot build visual position table: {error}"))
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

struct ClefResident {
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

impl ClefResident {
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

struct ClefEngineInner {
    info: EngineInfo,
    head_config: JointHeadConfig,
    tokenizer: Arc<Tokenizer>,
    visual_facts: Result<VisualSurfaceFacts, String>,
    base_salt: String,
    kv_pool: Arc<KvPagePool>,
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
    head_config: JointHeadConfig,
    tokenizer: Arc<Tokenizer>,
    visual_facts: Result<VisualSurfaceFacts, String>,
    base_salt: String,
    kv_pool: Arc<KvPagePool>,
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
    let tokenizer = Arc::new(
        Tokenizer::from_json(&tokenizer_document)
            .map_err(|error| EngineError::Model(format!("{TOKENIZER_FILE}: {error}")))?,
    );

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

    let resident = ClefResident {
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
    };

    Ok(LoadOutput {
        resident,
        info,
        head_config,
        tokenizer,
        visual_facts,
        base_salt: caller_salt,
        kv_pool,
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

    if let Some(prefix) = resident.prefix.as_mut() {
        prefix.shutdown_cold();
    }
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
            JointHeadConfig,
            Arc<Tokenizer>,
            Result<VisualSurfaceFacts, String>,
            String,
            Arc<KvPagePool>,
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
                        loaded.head_config,
                        loaded.tokenizer,
                        loaded.visual_facts,
                        loaded.base_salt,
                        loaded.kv_pool,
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

        let (info, head_config, tokenizer, visual_facts, base_salt, kv_pool) = match ready_rx.recv()
        {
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
                head_config,
                tokenizer,
                visual_facts,
                base_salt,
                kv_pool,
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

    /// Validated [`JointHeadConfig`] loaded from `joint_head_config.json`.
    pub fn head_config(&self) -> JointHeadConfig {
        self.inner.head_config
    }

    /// Number of physical KV pages currently held in use (active requests plus
    /// retained hot prefix-cache pages).
    pub fn kv_used_pages(&self) -> usize {
        self.inner.kv_pool.used_pages()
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
}
