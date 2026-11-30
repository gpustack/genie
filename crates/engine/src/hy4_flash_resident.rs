//! Resident execution thread implementation for `Hy4-flash` (`hy_v4_flash`).
//!
//! Owns the uploaded [`Hy4FlashModel`], GPU [`Sampler`] pool, bounded LRU
//! [`Hy4Checkpoint`] prefix cache, [`Hy4Tokenizer`], [`Hy4ChatTemplate`], and
//! macOS VM memory-pressure guard on the engine's dedicated execution thread.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hy4_flash::{
    build_hy4_mrope_positions, discover_dfly2_dir, expand_image_placeholders,
    prepare_encoded_image, Dfly2Discovery, Dfly2DraftOptions, Dfly2DraftTree, Dfly2Drafter,
    Hy4ChatMessage, Hy4ChatRenderOptions, Hy4ChatTemplate, Hy4Checkpoint, Hy4Config, Hy4FlashModel,
    Hy4GenerationConfig, Hy4ImageGrid, Hy4ImagePlaceholderGrid, Hy4ModelError, Hy4MropePositions,
    Hy4MultimodalInput, Hy4OpenOptions, Hy4Session, Hy4Tokenizer, Hy4VerifyCommit, Hy4VerifyLane,
    Hy4VisionConfig, Hy4VisionSpecialTokens, PreparedHy4Image, DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS, MODEL_TYPE, TOK_HY_END, TOK_HY_PAD, TOK_THINK_BEGIN, TOK_THINK_END,
};
use metal::nn::mla::MAX_MLA_TREE_NODES;
use metal::nn::{Buffer, GpuError};
use sampling::Sampler;
use serde_json::{json, Value as JsonValue};
use spec::gate::{DeviceReport, GateBytes, MemoryGate, SPEC_FORCE_ENV};
use spec::verify_budget::{LaneVerifyInput, VerifyBudget, VerifyBudgetConfig, VerifyCostRegime};

use crate::config::{EngineConfig, EngineOpenOptions};
use crate::engine::{ContinuousIntake, Job, PrefixAffinity, Resident};
use crate::error::{invalid, EngineError, GenerationError};
use crate::info::EngineInfo;
use crate::memory_guard::{MemoryGuard, MemoryPressureSource};
use crate::prefix_cache::PrefixCacheConfig;
use crate::request::{
    ContentPart, GenerationRequest, Message, Role, ToolChoice, VisualKind, VisualSource,
    REASONING_EFFORTS,
};
use crate::sampling::{
    SamplingOverrides, SamplingParams, SamplingResolution, SUFFIX_REPETITION_ALL,
};
use crate::stream::{FinishReason, Outcome};
use crate::thinking::{ThinkingBoundary, ThinkingBudgetState, ThinkingStepOutcome};

const CONFIG_FILE: &str = "config.json";
const TOKENIZER_FILE: &str = "tokenizer.json";
const GENERATION_CONFIG_FILE: &str = "generation_config.json";

/// Optional diagnostic env var (`GENIE_SPEC_STATS=1`) that prints per-request `DFly2`
/// acceptance (`tau`), draft latency, and verify latency to stderr.
const SPEC_STATS_ENV: &str = "GENIE_SPEC_STATS";

/// Interleaved prefill chunk size when decode lanes are actively running,
/// bounding streaming inter-token latency (ITL).
const PREFILL_BLOCK_ROWS: usize = 512;

/// Cold prefill chunk size when no decode lanes are active (`2048` rows keeps
/// `4`-token DSA IndexPool alignment and saturates MoE prefill tiles).
const PREFILL_COLD_BLOCK_ROWS: usize = 2048;

/// Fallback host-RAM prefix checkpoint budget retained by [`Hy4PrefixCache`]
/// when no explicit budget is configured.
const MAX_HY4_PREFIX_CACHE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Upper safety cap (`16 GiB`) for an explicitly configured [`Hy4PrefixCache`]
/// host-RAM budget.
const MAX_CONFIGURED_HY4_PREFIX_CACHE_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// Choose the prefill chunk row ceiling for the active residency mode.
///
/// Full-resident runs interleave `512`-row prefill chunks while another lane is
/// decoding so streaming ITL stays bounded. Streamed-MoE runs keep `2048`-row
/// chunks even under active decode to avoid redundant NVMe expert scans across
/// small chunks.
fn hy4_prefill_chunk_rows(has_active_decode: bool, is_streamed_moe: bool) -> usize {
    if has_active_decode && !is_streamed_moe {
        PREFILL_BLOCK_ROWS
    } else {
        PREFILL_COLD_BLOCK_ROWS
    }
}

/// Maximum intermediate checkpoints captured along a single prompt prefill.
const MAX_INTERMEDIATE_CHECKPOINTS: usize = 16;

/// Periodic checkpoint stride (tokens) for long single-turn branching prompts.
const FALLBACK_CHECKPOINT_STRIDE_TOKENS: usize = 512;

/// Minimum token gap around chat message boundaries before capturing a checkpoint.
const MIN_TURN_CHECKPOINT_GAP_TOKENS: usize = 128;

const HY4_NATIVE_EFFORTS: [&str; 5] = ["max", "high", "no_think", "none", "minimal"];

/// Detect whether `directory/config.json` declares a `Hy4-flash` (`hy_v4_flash`) checkpoint.
pub fn is_hy4_flash_directory(directory: &Path) -> bool {
    let Ok(doc) = std::fs::read_to_string(directory.join(CONFIG_FILE)) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<JsonValue>(&doc) else {
        return false;
    };
    if val.get("model_type").and_then(JsonValue::as_str) == Some(MODEL_TYPE) {
        return true;
    }
    val.get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(JsonValue::as_str)
        == Some(MODEL_TYPE)
}

fn hy4_device_kernels() -> Vec<&'static str> {
    let mut kernels = Vec::with_capacity(sampling::KERNELS.len() + sampling::ARGMAX_KERNELS.len());
    for &name in sampling::KERNELS
        .iter()
        .chain(sampling::ARGMAX_KERNELS.iter())
    {
        if !kernels.contains(&name) {
            kernels.push(name);
        }
    }
    kernels
}

fn decode_batch_enabled() -> bool {
    !metal::routing::KernelOverrides::from_env().disable_decode_batch
}

fn to_sampler_params(p: SamplingParams) -> sampling::Params {
    sampling::Params {
        temperature: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        min_p: p.min_p,
        repetition_penalty: p.repetition_penalty,
        presence_penalty: p.presence_penalty,
        frequency_penalty: p.frequency_penalty,
        suffix_repetition_length: if p.suffix_repetition_length == SUFFIX_REPETITION_ALL {
            sampling::WHOLE_REQUEST
        } else {
            p.suffix_repetition_length
        },
    }
}

fn map_gpu_error_ref(err: &GpuError) -> GenerationError {
    match err {
        GpuError::NoCandidates => GenerationError::NoCandidates,
        other => GenerationError::Device(other.to_string()),
    }
}

fn map_gpu_error(err: GpuError) -> GenerationError {
    map_gpu_error_ref(&err)
}

fn map_hy4_error_ref(err: &Hy4ModelError) -> GenerationError {
    match err {
        Hy4ModelError::Gpu(g) => map_gpu_error_ref(g),
        Hy4ModelError::TokenOutOfVocabulary { token, vocab_size } => invalid(format!(
            "token {token} out of vocabulary range 0..{vocab_size}"
        )),
        other => GenerationError::Device(other.to_string()),
    }
}

fn map_hy4_error(err: Hy4ModelError) -> GenerationError {
    map_hy4_error_ref(&err)
}

fn stable_hash64(salt: &str, model_key: &str, weights_key: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    salt.hash(&mut hasher);
    model_key.hash(&mut hasher);
    weights_key.hash(&mut hasher);
    hasher.finish()
}

fn hash_token_page(namespace_hash: u64, tokens: &[u32]) -> u64 {
    if tokens.is_empty() {
        return 0;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    namespace_hash.hash(&mut hasher);
    tokens.hash(&mut hasher);
    let h = hasher.finish();
    if h == 0 {
        1
    } else {
        h
    }
}

trait PrefixCheckpointBytes {
    fn byte_len(&self) -> usize;
}

impl PrefixCheckpointBytes for Hy4Checkpoint {
    fn byte_len(&self) -> usize {
        Hy4Checkpoint::byte_len(self)
    }
}

fn resolve_hy4_prefix_budget_bytes(
    cfg: &PrefixCacheConfig,
    uma_safe_cap_bytes: Option<usize>,
) -> usize {
    let configured = usize::try_from(cfg.hot_bytes).unwrap_or(usize::MAX);
    let admission_cap = usize::try_from(cfg.admission_total_bytes).unwrap_or(usize::MAX);
    if configured == 0 {
        MAX_HY4_PREFIX_CACHE_BYTES.min(admission_cap)
    } else {
        let safe_cap = uma_safe_cap_bytes.unwrap_or(MAX_CONFIGURED_HY4_PREFIX_CACHE_BYTES);
        configured.min(admission_cap).min(safe_cap)
    }
}

struct CachedHy4PrefixEntry<C = Hy4Checkpoint> {
    namespace_hash: u64,
    tokens: Vec<u32>,
    checkpoint: Arc<C>,
    last_used_at: Instant,
}

/// Bounded LRU host-RAM [`Hy4Checkpoint`] prefix cache with TTL expiry and
/// macOS VM memory-pressure shedding.
struct Hy4PrefixCache<C = Hy4Checkpoint> {
    page_size: usize,
    hot_budget_bytes: usize,
    session_admission_bytes: usize,
    ttl: Duration,
    namespace_hash: u64,
    live_bytes: usize,
    entries: VecDeque<CachedHy4PrefixEntry<C>>,
}

impl<C: PrefixCheckpointBytes> Hy4PrefixCache<C> {
    #[cfg(test)]
    fn new(cfg: &PrefixCacheConfig, model_key: &str, weights_key: &str) -> Self {
        Self::new_with_cap(cfg, model_key, weights_key, None)
    }

    fn new_with_cap(
        cfg: &PrefixCacheConfig,
        model_key: &str,
        weights_key: &str,
        uma_safe_cap_bytes: Option<usize>,
    ) -> Self {
        let page_size = cfg.page_size.max(1);
        let hot_budget_bytes = resolve_hy4_prefix_budget_bytes(cfg, uma_safe_cap_bytes);
        let session_admission_bytes =
            usize::try_from(cfg.admission_session_bytes).unwrap_or(usize::MAX);
        Self {
            page_size,
            hot_budget_bytes,
            session_admission_bytes,
            ttl: Duration::from_millis(cfg.ttl_ms.max(1)),
            namespace_hash: stable_hash64(&cfg.salt, model_key, weights_key),
            live_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    fn purge_expired(&mut self, now: Instant) {
        let ttl = self.ttl;
        let mut live_bytes = 0usize;
        self.entries.retain(|entry| {
            let keep = now.saturating_duration_since(entry.last_used_at) <= ttl;
            if keep {
                live_bytes = live_bytes.saturating_add(entry.checkpoint.byte_len());
            }
            keep
        });
        self.live_bytes = live_bytes;
    }

    /// Match the longest valid cached prefix strictly shorter than `prompt_tokens.len()`.
    fn match_longest(&mut self, prompt_tokens: &[u32]) -> Option<(usize, Arc<C>)> {
        if prompt_tokens.len() < 2 {
            return None;
        }
        let now = Instant::now();
        self.purge_expired(now);
        let max_reusable = prompt_tokens.len() - 1;
        let ns = self.namespace_hash;

        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (idx, entry) in self.entries.iter().enumerate() {
            let depth = entry.tokens.len();
            if entry.namespace_hash == ns
                && depth > best_len
                && depth <= max_reusable
                && prompt_tokens[..depth] == entry.tokens[..]
            {
                best_len = depth;
                best_idx = Some(idx);
            }
        }

        let idx = best_idx?;
        let mut hit = self.entries.remove(idx)?;
        hit.last_used_at = now;
        let ckpt = Arc::clone(&hit.checkpoint);
        self.entries.push_back(hit);
        Some((best_len, ckpt))
    }

    /// Read-only longest-prefix probe for LPM burst grouping (`&self` via `Mutex`).
    fn probe_affinity(&self, prompt_tokens: &[u32]) -> PrefixAffinity {
        if prompt_tokens.len() < 2 {
            return PrefixAffinity::default();
        }
        let now = Instant::now();
        let max_reusable = prompt_tokens.len() - 1;
        let ns = self.namespace_hash;
        let mut matched_tokens = 0usize;
        for entry in &self.entries {
            if now.saturating_duration_since(entry.last_used_at) > self.ttl {
                continue;
            }
            let depth = entry.tokens.len();
            if entry.namespace_hash == ns
                && depth > matched_tokens
                && depth <= max_reusable
                && prompt_tokens[..depth] == entry.tokens[..]
            {
                matched_tokens = depth;
            }
        }
        let hash_span = prompt_tokens.len().min(self.page_size);
        let prefix_hash = if hash_span >= self.page_size {
            hash_token_page(ns, &prompt_tokens[..hash_span])
        } else {
            0
        };
        PrefixAffinity {
            matched_tokens,
            prefix_hash,
        }
    }

    fn insert(&mut self, prefix_tokens: Vec<u32>, checkpoint: Arc<C>) -> bool {
        let bytes = checkpoint.byte_len();
        if prefix_tokens.is_empty()
            || bytes == 0
            || bytes > self.hot_budget_bytes
            || bytes > self.session_admission_bytes
        {
            return false;
        }
        let now = Instant::now();
        self.purge_expired(now);
        let ns = self.namespace_hash;

        // Supersede exact duplicates and any strict-prefix ancestors along this
        // continuation chain before applying byte-cap LRU eviction, so multi-turn
        // conversations retain only their latest checkpoint instead of filling
        // the budget with stale intermediate turns.
        let mut live_bytes = 0usize;
        self.entries.retain(|entry| {
            let superseded = entry.namespace_hash == ns
                && (entry.tokens == prefix_tokens
                    || (entry.tokens.len() < prefix_tokens.len()
                        && prefix_tokens.starts_with(&entry.tokens)));
            if !superseded {
                live_bytes = live_bytes.saturating_add(entry.checkpoint.byte_len());
            }
            !superseded
        });
        self.live_bytes = live_bytes;

        while self.live_bytes.saturating_add(bytes) > self.hot_budget_bytes {
            let Some(evicted) = self.entries.pop_front() else {
                break;
            };
            self.live_bytes = self
                .live_bytes
                .saturating_sub(evicted.checkpoint.byte_len());
        }

        self.live_bytes = self.live_bytes.saturating_add(bytes);
        self.entries.push_back(CachedHy4PrefixEntry {
            namespace_hash: ns,
            tokens: prefix_tokens,
            checkpoint,
            last_used_at: now,
        });
        true
    }

    fn evict_fraction(&mut self, fraction: f64) {
        if self.entries.is_empty() || fraction <= 0.0 {
            return;
        }
        if fraction >= 1.0 {
            self.entries.clear();
            self.live_bytes = 0;
            return;
        }
        let remove = ((self.entries.len() as f64) * fraction).ceil() as usize;
        for _ in 0..remove.min(self.entries.len()) {
            if let Some(evicted) = self.entries.pop_front() {
                self.live_bytes = self
                    .live_bytes
                    .saturating_sub(evicted.checkpoint.byte_len());
            }
        }
    }
}

/// Plan ordered, page-aligned prefix checkpoint depths strictly after `restored`.
fn plan_hy4_checkpoint_depths(
    prompt_tokens: &[u32],
    turn_end_id: Option<u32>,
    restored: usize,
    page_size: usize,
) -> Vec<usize> {
    if prompt_tokens.len() < 2 {
        return Vec::new();
    }
    let page = page_size.max(1);
    let reusable = prompt_tokens.len() - 1;
    let final_depth = (reusable / page) * page;
    if final_depth <= restored {
        return Vec::new();
    }

    let min_gap = MIN_TURN_CHECKPOINT_GAP_TOKENS.max(page);
    let mut candidates = Vec::new();
    if let Some(end_tok) = turn_end_id {
        for (idx, &tok) in prompt_tokens[..reusable].iter().enumerate() {
            if tok == end_tok {
                let aligned = ((idx + 1) / page) * page;
                let prev = candidates.last().copied().unwrap_or(restored);
                if aligned > restored
                    && aligned < final_depth
                    && aligned.saturating_sub(prev) >= min_gap
                    && final_depth.saturating_sub(aligned) >= min_gap
                {
                    candidates.push(aligned);
                }
            }
        }
    }

    let aligned_stride = (FALLBACK_CHECKPOINT_STRIDE_TOKENS / page)
        .max(1)
        .saturating_mul(page);
    let last_boundary = candidates.last().copied().unwrap_or(restored);
    if final_depth.saturating_sub(last_boundary) > aligned_stride {
        let mut depth = ((last_boundary / aligned_stride) + 1).saturating_mul(aligned_stride);
        while depth < final_depth && final_depth.saturating_sub(depth) >= min_gap {
            if depth > last_boundary && candidates.last() != Some(&depth) {
                candidates.push(depth);
            }
            match depth.checked_add(aligned_stride) {
                Some(next) => depth = next,
                None => break,
            }
        }
    }

    let mut depths = if candidates.len() <= MAX_INTERMEDIATE_CHECKPOINTS {
        candidates
    } else {
        let mut selected = Vec::with_capacity(MAX_INTERMEDIATE_CHECKPOINTS);
        selected.push(candidates[0]);
        let tail_start = candidates.len() - (MAX_INTERMEDIATE_CHECKPOINTS - 1);
        selected.extend_from_slice(&candidates[tail_start..]);
        selected
    };
    depths.push(final_depth);
    depths.sort_unstable();
    depths.dedup();
    depths
}

fn utf8_valid_prefix_len(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(err) => {
            if err.error_len().is_none() {
                // Incomplete multi-byte UTF-8 sequence at the end: hold it for the next token.
                err.valid_up_to()
            } else {
                // Invalid byte sequence: lossy-decode through the bad byte so progress never stalls.
                bytes.len()
            }
        }
    }
}

fn longest_stop_prefix_hold(text: &str, stops: &[String]) -> usize {
    if stops.is_empty() || text.is_empty() {
        return 0;
    }
    let bytes = text.as_bytes();
    let max_hold = stops
        .iter()
        .map(|s| s.len().saturating_sub(1))
        .max()
        .unwrap_or(0)
        .min(bytes.len());
    for len in (1..=max_hold).rev() {
        let start = bytes.len() - len;
        if !text.is_char_boundary(start) {
            continue;
        }
        let suffix = &text[start..];
        if stops.iter().any(|s| len < s.len() && s.starts_with(suffix)) {
            return len;
        }
    }
    0
}

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<(usize, String)> {
    let mut best: Option<(usize, &str)> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(s.as_str()) {
            match best {
                None => best = Some((pos, s.as_str())),
                Some((cur_pos, cur_s))
                    if pos < cur_pos || (pos == cur_pos && s.len() > cur_s.len()) =>
                {
                    best = Some((pos, s.as_str()));
                }
                _ => {}
            }
        }
    }
    best.map(|(pos, s)| (pos, s.to_string()))
}

enum StreamPushOutcome {
    Continue,
    StopMatched {
        emit_before_stop: String,
        matched_stop: String,
    },
}

/// Incremental byte-level UTF-8 + cross-token `stop`-string stream assembler.
struct Hy4TextStreamer {
    raw_bytes: Vec<u8>,
    decoded_cursor: usize,
    pending_text: String,
    stops: Vec<String>,
}

impl Hy4TextStreamer {
    fn new(stops: Vec<String>) -> Self {
        Self {
            raw_bytes: Vec::new(),
            decoded_cursor: 0,
            pending_text: String::new(),
            stops,
        }
    }

    fn push_bytes(&mut self, piece_bytes: &[u8]) -> (Option<String>, StreamPushOutcome) {
        self.raw_bytes.extend_from_slice(piece_bytes);
        let tail = &self.raw_bytes[self.decoded_cursor..];
        let valid_len = utf8_valid_prefix_len(tail);
        if valid_len > 0 {
            let chunk = String::from_utf8_lossy(&tail[..valid_len]);
            self.pending_text.push_str(&chunk);
            self.decoded_cursor += valid_len;
        }

        if let Some((pos, matched)) = find_earliest_stop(&self.pending_text, &self.stops) {
            let before = self.pending_text[..pos].to_string();
            self.pending_text.clear();
            return (
                None,
                StreamPushOutcome::StopMatched {
                    emit_before_stop: before,
                    matched_stop: matched,
                },
            );
        }

        let hold = longest_stop_prefix_hold(&self.pending_text, &self.stops);
        let cut = self.pending_text.len().saturating_sub(hold);
        if cut > 0 {
            let emit = self.pending_text[..cut].to_string();
            self.pending_text.drain(..cut);
            (Some(emit), StreamPushOutcome::Continue)
        } else {
            (None, StreamPushOutcome::Continue)
        }
    }

    fn flush_remaining(&mut self) -> Option<String> {
        if self.decoded_cursor < self.raw_bytes.len() {
            let rest = String::from_utf8_lossy(&self.raw_bytes[self.decoded_cursor..]);
            self.pending_text.push_str(&rest);
            self.decoded_cursor = self.raw_bytes.len();
        }
        if self.pending_text.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut self.pending_text))
        }
    }
}

fn validate_hy4_request(request: &GenerationRequest) -> Result<(), GenerationError> {
    if let Some(effort) = &request.reasoning_effort {
        if HY4_NATIVE_EFFORTS.contains(&effort.as_str())
            && !REASONING_EFFORTS.contains(&effort.as_str())
        {
            let mut copy = request.clone();
            copy.reasoning_effort = None;
            return copy.validate();
        }
    }
    request.validate()
}

fn resolve_hy4_reasoning_effort(request: &GenerationRequest) -> Option<String> {
    if request.enable_thinking == Some(false) {
        return Some("no_think".to_string());
    }
    match request.reasoning_effort.as_deref() {
        Some("xhigh" | "max") => Some("max".to_string()),
        Some("medium" | "high" | "low" | "minimal") => Some("high".to_string()),
        Some("no_think" | "none") => Some("no_think".to_string()),
        Some(other) => Some(other.to_string()),
        None => None,
    }
}

struct RenderedHy4Prompt {
    tokens: Vec<u32>,
    is_chat: bool,
    prepared_images: Vec<PreparedHy4Image>,
    mrope: Option<Hy4MropePositions>,
}

fn request_has_visuals(request: &GenerationRequest) -> bool {
    request
        .messages
        .iter()
        .any(|m| m.content.visuals().next().is_some())
}

fn lower_hy4_message(
    message: &Message,
    vision_config: Option<&Hy4VisionConfig>,
    prepared_images: &mut Vec<PreparedHy4Image>,
) -> Result<Hy4ChatMessage, GenerationError> {
    let has_visuals = message.content.visuals().next().is_some();
    let content = if !has_visuals {
        let mut text = String::new();
        for part in message.content.parts() {
            if let ContentPart::Text(t) = part {
                text.push_str(t.as_str());
            }
        }
        JsonValue::String(text)
    } else {
        let vc = vision_config.ok_or_else(|| {
            GenerationError::Unsupported(
                "Hy4-flash checkpoint does not include a vision tower".to_string(),
            )
        })?;
        let mut items = Vec::with_capacity(message.content.parts().len());
        for part in message.content.parts() {
            match part {
                ContentPart::Text(t) => {
                    if !t.as_str().is_empty() {
                        items.push(json!({"type": "text", "text": t.as_str()}));
                    }
                }
                ContentPart::Visual(visual) => {
                    if visual.kind != VisualKind::Image {
                        return Err(GenerationError::Unsupported(
                            "Hy4-flash currently supports image inputs only (video frame sequences are not supported)"
                                .to_string(),
                        ));
                    }
                    if visual.frames.len() != 1 {
                        return Err(invalid(format!(
                            "image visual part must contain exactly 1 frame, got {}",
                            visual.frames.len()
                        )));
                    }
                    let bytes = match &visual.frames[0].source {
                        VisualSource::Inline(bytes) => bytes.as_slice(),
                        VisualSource::Reference(name) => {
                            return Err(GenerationError::Unsupported(format!(
                                "unresolved external image reference '{name}' cannot be fetched by the engine"
                            )));
                        }
                    };
                    let prepared =
                        prepare_encoded_image(vc, bytes, DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS)
                            .map_err(|err| {
                                invalid(format!("cannot decode/preprocess image: {err}"))
                            })?;
                    prepared_images.push(prepared);
                    items.push(json!({"type": "image"}));
                }
            }
        }
        JsonValue::Array(items)
    };

    let tool_calls = if message.tool_calls.is_empty() {
        None
    } else {
        Some(
            message
                .tool_calls
                .iter()
                .map(|call| {
                    json!({
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments,
                        }
                    })
                })
                .collect(),
        )
    };

    Ok(Hy4ChatMessage {
        role: Role::as_str(message.role).to_string(),
        content,
        reasoning_content: message.reasoning_content.clone(),
        tool_calls,
        tool_call_id: message.tool_call_id.clone(),
    })
}

fn render_hy4_prompt_tokens(
    tokenizer: &Hy4Tokenizer,
    template: Option<&Hy4ChatTemplate>,
    vision_config: Option<&Hy4VisionConfig>,
    vision_special: &Hy4VisionSpecialTokens,
    request: &GenerationRequest,
) -> Result<RenderedHy4Prompt, GenerationError> {
    if let Some(raw_prompt) = &request.prompt {
        let ids = tokenizer
            .encode(raw_prompt)
            .map_err(|err| invalid(format!("cannot tokenize prompt: {err}")))?;
        if ids.is_empty() {
            return Err(invalid("tokenized prompt is empty"));
        }
        return Ok(RenderedHy4Prompt {
            tokens: ids,
            is_chat: false,
            prepared_images: Vec::new(),
            mrope: None,
        });
    }

    let tpl = template.ok_or_else(|| {
        GenerationError::Unsupported(
            "chat messages requested, but chat_template.jinja is absent from checkpoint"
                .to_string(),
        )
    })?;

    let mut prepared_images = Vec::new();
    let mut lowered = Vec::with_capacity(request.messages.len());
    for msg in &request.messages {
        lowered.push(lower_hy4_message(msg, vision_config, &mut prepared_images)?);
    }

    let tools = if matches!(request.tool_choice, Some(ToolChoice::None)) {
        Vec::new()
    } else {
        request.tools.iter().map(|t| t.to_wire_json()).collect()
    };

    let render_opts = Hy4ChatRenderOptions {
        tools,
        add_generation_prompt: true,
        reasoning_effort: resolve_hy4_reasoning_effort(request),
        preserved_thinking: None,
        add_vision_id: None,
    };
    let rendered = tpl
        .render(&lowered, &render_opts)
        .map_err(|err| invalid(format!("chat template error: {err}")))?;

    let expanded = if prepared_images.is_empty() {
        rendered
    } else {
        let placeholder_grids: Vec<Hy4ImagePlaceholderGrid> = prepared_images
            .iter()
            .map(|img| Hy4ImagePlaceholderGrid {
                merged_height: img.grid.merged_h,
                merged_width: img.grid.merged_w,
                include_newline: vision_special.image_newline.is_some(),
            })
            .collect();
        expand_image_placeholders(&rendered, &placeholder_grids)
            .map_err(|err| invalid(format!("cannot expand image placeholders: {err}")))?
    };

    let ids = tokenizer
        .encode(&expanded)
        .map_err(|err| invalid(format!("cannot tokenize rendered chat prompt: {err}")))?;
    if ids.is_empty() {
        return Err(invalid("rendered chat prompt produced zero tokens"));
    }

    let mrope = if prepared_images.is_empty() {
        None
    } else {
        let grids: Vec<Hy4ImageGrid> = prepared_images.iter().map(|img| img.grid).collect();
        let image_token_id = vision_special
            .image_pad
            .unwrap_or(hy4_flash::DEFAULT_IMAGE_TOKEN_ID);
        let pos =
            build_hy4_mrope_positions(&ids, image_token_id, vision_special.image_newline, &grids)
                .map_err(|err| invalid(format!("cannot build 3D MRoPE positions: {err}")))?;
        Some(pos)
    };

    Ok(RenderedHy4Prompt {
        tokens: ids,
        is_chat: true,
        prepared_images,
        mrope,
    })
}

struct PrefillingHy4Multimodal {
    mrope: Hy4MropePositions,
    visual_embeddings: Buffer,
}

#[derive(Default)]
struct LaneSpecStats {
    steps: usize,
    branched_steps: usize,
    drafted_tokens: usize,
    accepted_draft_tokens: usize,
    emitted_tokens: usize,
    draft_ms: f64,
    verify_ms: f64,
}

struct PrefillingHy4Job {
    job: Job,
    session: Hy4Session,
    sampler: Sampler,
    prompt_tokens: Vec<u32>,
    multimodal: Option<PrefillingHy4Multimodal>,
    cursor: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    checkpoint_depths: Vec<usize>,
    checkpoint_idx: usize,
    max_new_tokens: Option<usize>,
    ignore_eos: bool,
    streamer: Hy4TextStreamer,
    thinking_budget: Option<ThinkingBudgetState>,
}

struct ActiveHy4Lane {
    job: Job,
    session: Hy4Session,
    sampler: Sampler,
    next_token: Option<u32>,
    step: u64,
    prompt_tokens_len: usize,
    generated_tokens: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    max_new_tokens: Option<usize>,
    ignore_eos: bool,
    streamer: Hy4TextStreamer,
    thinking_budget: Option<ThinkingBudgetState>,
    spec_stats: LaneSpecStats,
    #[cfg(feature = "acceptance")]
    emitted_ids: Vec<u32>,
}

struct Hy4SpecRuntime {
    drafter: Dfly2Drafter,
    budget: VerifyBudget,
    enable_tree: bool,
    shortlist_size: usize,
    early_cut: f32,
    min_proposals: usize,
    max_proposals_cap: usize,
    log_stats: bool,
}

pub(crate) struct Hy4FlashResident {
    tokenizer: Hy4Tokenizer,
    template: Option<Hy4ChatTemplate>,
    model: Hy4FlashModel,
    vision_config: Option<Hy4VisionConfig>,
    vision_special: Hy4VisionSpecialTokens,
    spec_rt: Option<Hy4SpecRuntime>,
    free_sessions: Vec<Hy4Session>,
    free_samplers: Vec<Sampler>,
    prefix_cache: Option<Mutex<Hy4PrefixCache>>,
    memory_guard: MemoryGuard,
    eos: BTreeSet<u32>,
    turn_end_id: Option<u32>,
    thinking_boundary: Option<ThinkingBoundary>,
    startup_overrides: SamplingOverrides,
    model_sampling: SamplingOverrides,
    info: EngineInfo,
    #[cfg(test)]
    decode_forward_count: usize,
}

pub(crate) fn load_hy4_flash_with_pressure_and_options(
    directory: &Path,
    config: &EngineConfig,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<Box<dyn Resident>, EngineError> {
    let resident = load_hy4_flash_resident(directory, config, pressure, options)?;
    Ok(Box::new(resident))
}

pub(crate) fn load_hy4_flash_resident(
    directory: &Path,
    config: &EngineConfig,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<Hy4FlashResident, EngineError> {
    let hy4_cfg = Hy4Config::from_file(&directory.join(CONFIG_FILE))
        .map_err(|err| EngineError::Model(format!("{CONFIG_FILE}: {err}")))?;
    let vocab_size = hy4_cfg.text.vocab_size;

    config
        .overrides
        .validate_banned("EngineConfig.overrides", vocab_size)
        .map_err(|err| EngineError::InvalidConfig(err.to_string()))?;

    let tokenizer = Hy4Tokenizer::from_file(&directory.join(TOKENIZER_FILE))
        .map_err(|err| EngineError::Model(format!("{TOKENIZER_FILE}: {err}")))?;
    let template = Hy4ChatTemplate::open_directory(directory).ok();

    let gen_path = directory.join(GENERATION_CONFIG_FILE);
    let gen_cfg = if gen_path.is_file() {
        Some(
            Hy4GenerationConfig::from_file(&gen_path)
                .map_err(|err| EngineError::Model(format!("{GENERATION_CONFIG_FILE}: {err}")))?,
        )
    } else {
        None
    };

    let mut eos = hy4_cfg
        .text
        .eos_token_id
        .as_ref()
        .map_or_else(BTreeSet::new, |s| s.to_set());
    if let Some(ref top_eos) = hy4_cfg.eos_token_id {
        eos.extend(top_eos.to_set());
    }
    if let Some(ref g) = gen_cfg {
        eos.extend(g.eos_token_id.to_set());
    }
    let turn_end_id = tokenizer.id_of(TOK_HY_END);
    if let Some(id) = turn_end_id {
        eos.insert(id);
    }
    if let Some(id) = tokenizer.id_of(TOK_HY_PAD) {
        eos.insert(id);
    }

    let model_sampling = match (&gen_cfg, config.ignore_model_generation_config) {
        (Some(g), false) => SamplingOverrides {
            temperature: Some(g.temperature),
            top_k: Some(g.top_k),
            top_p: Some(g.top_p),
            min_p: g.min_p,
            repetition_penalty: g.repetition_penalty,
            presence_penalty: None,
            frequency_penalty: None,
            banned_tokens: None,
            suffix_repetition_length: None,
            do_sample: Some(g.do_sample),
        },
        _ => SamplingOverrides::default(),
    };

    let open_id = tokenizer.id_of(TOK_THINK_BEGIN);
    let close_id = tokenizer.id_of(TOK_THINK_END);
    let close_inject = tokenizer
        .encode(&format!("\n{TOK_THINK_END}\n"))
        .unwrap_or_default();
    let thinking_boundary = ThinkingBoundary::from_hy4_flash(open_id, close_id, close_inject);

    let max_lanes = config
        .max_concurrency
        .clamp(1, metal::nn::loop_ops::MAX_MOE_INDIRECT_GEMV_TOKENS);
    let extra_kernels = hy4_device_kernels();
    // `Hy4PrefixCache` is strictly process-local and owned 1:1 by this resident
    // model instance; skipping a second 85 GiB full-shard SHA-256 pass avoids
    // ~100s of redundant I/O and prevents polluting UMA page cache at startup.
    let (model, weight_identity) = Hy4FlashModel::open_with_options(
        directory,
        Hy4OpenOptions::new()
            .with_max_context_tokens(config.context)
            .with_max_batch_tokens(PREFILL_COLD_BLOCK_ROWS.min(config.context.max(16)))
            .with_max_lanes(max_lanes)
            .with_extra_kernels(&extra_kernels)
            .with_compute_identity(false)
            .with_residency_policy(options.expert_residency),
    )
    .map_err(|err| match err {
        Hy4ModelError::Gpu(g) => EngineError::Device(g.to_string()),
        other => EngineError::Model(other.to_string()),
    })?;

    let mut initial_session = model
        .new_session()
        .map_err(|err| EngineError::Device(err.to_string()))?;
    let initial_sampler = Sampler::new(model.device(), vocab_size)
        .map_err(|err| EngineError::Device(err.to_string()))?;

    // Fail-open `DFly2` speculative drafter discovery + UMA memory gate.
    let (spec_rt, speculative_summary) = init_hy4_dfly2_runtime(
        directory,
        config,
        options,
        &hy4_cfg,
        &model,
        &initial_session,
        max_lanes,
    )?;
    if let Some(ref rt) = spec_rt {
        initial_session
            .enable_dfly_capture(
                model.device(),
                rt.drafter.target_index_layers(),
                hy4_cfg.text.indexer_topk(),
            )
            .map_err(|err| EngineError::Device(err.to_string()))?;
    }

    if config.gpu_keepalive {
        model
            .device()
            .start_gpu_keepalive()
            .map_err(|err| EngineError::Device(err.to_string()))?;
    }

    let model_key = format!("hy4_flash/{}", hy4_cfg.text.num_hidden_layers);
    let weights_key = weight_identity.unwrap_or_else(|| "default".to_string());
    let working_set =
        usize::try_from(model.device().recommended_max_working_set_bytes()).unwrap_or(usize::MAX);
    let resident_bytes = model
        .resident_weight_bytes()
        .saturating_add(initial_session.resident_bytes().saturating_mul(max_lanes));
    let uma_remaining = working_set.saturating_sub(resident_bytes);
    let uma_safe_cap = (uma_remaining / 2).clamp(
        MAX_HY4_PREFIX_CACHE_BYTES,
        MAX_CONFIGURED_HY4_PREFIX_CACHE_BYTES,
    );
    let prefix_cache = config.prefix_cache.as_ref().map(|pcfg| {
        Mutex::new(Hy4PrefixCache::new_with_cap(
            pcfg,
            &model_key,
            &weights_key,
            Some(uma_safe_cap),
        ))
    });

    let full_attention_layers = (0..hy4_cfg.text.num_hidden_layers)
        .filter(|&l| !hy4_cfg.text.is_swa_layer(l))
        .count();

    let info = EngineInfo {
        hidden_size: hy4_cfg.text.hidden_size,
        num_hidden_layers: hy4_cfg.text.num_hidden_layers,
        full_attention_layers,
        vocab_size,
        context: config.context,
        max_context: hy4_cfg.text.max_position_embeddings,
        queue_capacity: config.queue_capacity,
        max_concurrency: config.max_concurrency,
        sampling: SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &config.overrides,
            &model_sampling,
        )
        .params,
        eos_token_ids: eos.iter().copied().collect(),
        device_name: model.device().name().to_string(),
    };

    let prefix_cache_summary = match &config.prefix_cache {
        Some(pcfg) => crate::startup_log::PrefixCacheSummary::On {
            page_size: pcfg.page_size,
            hot_budget_bytes: resolve_hy4_prefix_budget_bytes(pcfg, Some(uma_safe_cap)) as u64,
            cold_tier: None,
        },
        None => crate::startup_log::PrefixCacheSummary::Off,
    };
    crate::startup_log::StartupEntryLog {
        device: crate::startup_log::DeviceSummary::from_device(model.device()),
        model: crate::startup_log::ModelSummary {
            model_type: MODEL_TYPE.to_string(),
            topology: crate::startup_log::ModelTopology::SparseMoe,
            context: config.context,
            concurrency: config.max_concurrency,
        },
        precision: crate::startup_log::PrecisionSummary {
            weight_format: crate::startup_log::detect_weight_format(directory),
            kv_format: "fp16-mla".to_string(),
            activation_format: config.activation_format.to_string(),
        },
        prefill_acceleration: crate::startup_log::PrefillAccelerationSummary::gpu_non_dense(),
        experts: Some(
            crate::startup_log::ExpertResidencySummary::from_residency_plan(model.residency_plan()),
        ),
        speculative: speculative_summary,
        prefix_cache: prefix_cache_summary,
    }
    .emit();

    let vision_special = Hy4VisionSpecialTokens::from_config(&hy4_cfg);
    let vision_config = hy4_cfg.vision.clone();

    Ok(Hy4FlashResident {
        tokenizer,
        template,
        model,
        vision_config,
        vision_special,
        spec_rt,
        free_sessions: vec![initial_session],
        free_samplers: vec![initial_sampler],
        prefix_cache,
        memory_guard: MemoryGuard::new(pressure),
        eos,
        turn_end_id,
        thinking_boundary,
        startup_overrides: config.overrides.clone(),
        model_sampling,
        info,
        #[cfg(test)]
        decode_forward_count: 0,
    })
}

#[allow(clippy::too_many_arguments)]
fn init_hy4_dfly2_runtime(
    directory: &Path,
    config: &EngineConfig,
    options: EngineOpenOptions,
    hy4_cfg: &Hy4Config,
    model: &Hy4FlashModel,
    initial_session: &Hy4Session,
    max_lanes: usize,
) -> Result<
    (
        Option<Hy4SpecRuntime>,
        crate::startup_log::SpeculativeSummary,
    ),
    EngineError,
> {
    if options.disable_speculative {
        return Ok((
            None,
            crate::startup_log::SpeculativeSummary::Off {
                reason: "disabled (--no-speculative)".to_string(),
            },
        ));
    }

    let (probe_root, fail_open, min_proposals, max_proposals_override, confidence_override) =
        match &config.speculative {
            Some(scfg) => {
                if scfg.enablement == spec::Enablement::Disabled {
                    return Ok((
                        None,
                        crate::startup_log::SpeculativeSummary::Off {
                            reason: "disabled".to_string(),
                        },
                    ));
                }
                (
                    scfg.drafter.as_path(),
                    scfg.fail_open,
                    scfg.min_proposals.max(1),
                    scfg.max_proposals,
                    scfg.confidence_threshold,
                )
            }
            None => (directory, true, 1, None, None),
        };

    let (dfly_dir, estimated_weight_bytes) = match discover_dfly2_dir(probe_root) {
        Dfly2Discovery::Found {
            dir,
            estimated_weight_bytes,
            ..
        } => (dir, estimated_weight_bytes),
        Dfly2Discovery::Absent => {
            if !fail_open {
                return Err(EngineError::InvalidConfig(format!(
                    "speculative drafter {} is not a valid Hy4-flash DFly2 directory (use <model>/dfly/ or --no-speculative)",
                    probe_root.display()
                )));
            }
            return Ok((
                None,
                crate::startup_log::SpeculativeSummary::Off {
                    reason: "no drafter".to_string(),
                },
            ));
        }
        Dfly2Discovery::Invalid { dir, reason } => {
            if !fail_open {
                return Err(EngineError::InvalidConfig(format!(
                    "invalid Hy4-flash DFly2 drafter {}: {reason}",
                    dir.display()
                )));
            }
            eprintln!(
                "genie: warning: ignoring invalid DFly2 drafter ({reason}); continuing without speculative decoding"
            );
            return Ok((
                None,
                crate::startup_log::SpeculativeSummary::Off {
                    reason: format!("fail-open ({reason})"),
                },
            ));
        }
    };

    // Enforce UMA memory gate (headroom >= 2 GiB unless `GENIE_SPEC_FORCE=1`).
    let forced = std::env::var(SPEC_FORCE_ENV).is_ok_and(|v| v == "1");
    let device_report = DeviceReport {
        max_working_set_bytes: model.device().recommended_max_working_set_bytes(),
    };
    let gate_bytes = GateBytes {
        drafter: (estimated_weight_bytes as u64).saturating_add(64 * 1024 * 1024),
        target: model.resident_weight_bytes() as u64,
        kv_cache: (initial_session.resident_bytes() as u64).saturating_mul(max_lanes as u64),
    };
    let decision = MemoryGate::new().evaluate(&gate_bytes, &device_report, forced);
    if !decision.admitted {
        let req_gib = decision.required as f64 / (1024.0 * 1024.0 * 1024.0);
        let avail_gib = decision.available as f64 / (1024.0 * 1024.0 * 1024.0);
        let reason = format!(
            "memory gate ({req_gib:.1} GiB > {avail_gib:.1} GiB; set {SPEC_FORCE_ENV}=1 to override)"
        );
        if !fail_open {
            return Err(EngineError::InvalidConfig(format!(
                "DFly2 drafter refused by memory gate: {reason}"
            )));
        }
        return Ok((None, crate::startup_log::SpeculativeSummary::Off { reason }));
    }

    let drafter = match Dfly2Drafter::open(model.device(), &dfly_dir, hy4_cfg) {
        Ok(d) => d,
        Err(err) => {
            if !fail_open {
                return Err(EngineError::Model(format!(
                    "failed to load DFly2 drafter: {err}"
                )));
            }
            eprintln!(
                "genie: warning: failed to load DFly2 drafter ({err}); continuing without speculative decoding"
            );
            return Ok((
                None,
                crate::startup_log::SpeculativeSummary::Off {
                    reason: format!("fail-open ({err})"),
                },
            ));
        }
    };

    let regime = if model.device().supports_moe_tensor_gemm() {
        VerifyCostRegime::sparse_moe_512_top16_tensor(false)
    } else {
        VerifyCostRegime::sparse_moe_512_top16(false)
    };
    let max_proposals_cap = max_proposals_override
        .unwrap_or(MAX_MLA_TREE_NODES - 1)
        .clamp(1, MAX_MLA_TREE_NODES - 1);
    let budget = VerifyBudget::new(VerifyBudgetConfig {
        max_lanes,
        max_lane_proposals: max_proposals_cap,
        max_total_rows: model
            .max_batch_tokens()
            .min(max_lanes * (max_proposals_cap + 1)),
        draft_overhead_ratio: 0.14,
        min_node_probability: 0.08,
        regime,
    });
    let log_stats = std::env::var(SPEC_STATS_ENV).is_ok_and(|v| v == "1");
    let enable_tree = true;
    let early_cut = confidence_override
        .unwrap_or(hy4_flash::DEFAULT_DFLY2_EARLY_CUT)
        .clamp(0.0, 0.99);
    let label = if decision.forced {
        "dfly2 (forced)".to_string()
    } else {
        "dfly2".to_string()
    };

    Ok((
        Some(Hy4SpecRuntime {
            drafter,
            budget,
            enable_tree,
            shortlist_size: hy4_flash::DEFAULT_DFLY2_SHORTLIST_SIZE,
            early_cut,
            min_proposals,
            max_proposals_cap,
            log_stats,
        }),
        crate::startup_log::SpeculativeSummary::Dfly2 {
            drafter: label,
            spec_max_lanes: max_lanes,
        },
    ))
}

impl Hy4FlashResident {
    fn acquire_session(&mut self) -> Result<Hy4Session, GenerationError> {
        if let Some(mut sess) = self.free_sessions.pop() {
            sess.reset();
            return Ok(sess);
        }
        let mut sess = self.model.new_session().map_err(map_hy4_error)?;
        if let Some(ref rt) = self.spec_rt {
            sess.enable_dfly_capture(
                self.model.device(),
                rt.drafter.target_index_layers(),
                self.model.config().text.indexer_topk(),
            )
            .map_err(map_hy4_error)?;
        }
        Ok(sess)
    }

    fn acquire_sampler(&mut self) -> Result<Sampler, GenerationError> {
        if let Some(sampler) = self.free_samplers.pop() {
            return Ok(sampler);
        }
        Sampler::new(self.model.device(), self.info.vocab_size).map_err(map_gpu_error)
    }

    fn recycle(&mut self, mut session: Hy4Session, sampler: Sampler) {
        session.reset();
        self.free_sessions.push(session);
        self.free_samplers.push(sampler);
    }

    fn admit_job(&mut self, job: Job) -> Option<PrefillingHy4Job> {
        job.mark_started();
        if job.is_cancelled() {
            job.finish(Outcome::new(FinishReason::Cancelled, 0, 0, None));
            return None;
        }
        if let Err(err) = validate_hy4_request(&job.request) {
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

        let rendered = match render_hy4_prompt_tokens(
            &self.tokenizer,
            self.template.as_ref(),
            self.vision_config.as_ref(),
            &self.vision_special,
            &job.request,
        ) {
            Ok(r) => r,
            Err(err) => {
                job.fail(err);
                return None;
            }
        };
        let prompt_tokens = rendered.tokens;
        let is_chat = rendered.is_chat;

        if prompt_tokens.len() >= self.info.context {
            job.fail(GenerationError::PromptTooLong {
                prompt_tokens: prompt_tokens.len(),
                context: self.info.context,
            });
            return None;
        }

        let multimodal = if let Some(mrope) = rendered.mrope {
            let visual_embeddings = match self.model.encode_images(&rendered.prepared_images) {
                Ok(buf) => buf,
                Err(err) => {
                    job.fail(map_hy4_error(err));
                    return None;
                }
            };
            Some(PrefillingHy4Multimodal {
                mrope,
                visual_embeddings,
            })
        } else {
            None
        };

        let resolved = SamplingResolution::resolve(
            &job.request.sampling,
            &self.startup_overrides,
            &self.model_sampling,
        );
        let sampler_params = to_sampler_params(resolved.params);
        let seed = job.request.seed.unwrap_or(0);

        let mut session = match self.acquire_session() {
            Ok(s) => s,
            Err(err) => {
                job.fail(err);
                return None;
            }
        };
        let mut sampler = match self.acquire_sampler() {
            Ok(s) => s,
            Err(err) => {
                self.free_sessions.push(session);
                job.fail(err);
                return None;
            }
        };
        let banned_set: BTreeSet<u32> = resolved.banned_tokens.into_iter().collect();
        if let Err(err) = sampler.reset(sampler_params, &banned_set, seed) {
            self.recycle(session, sampler);
            job.fail(map_gpu_error(err));
            return None;
        }
        for &tok in &prompt_tokens {
            sampler.push_history(tok);
        }

        let mut cached_tokens = 0usize;
        let mut checkpoint_depths = Vec::new();
        if multimodal.is_none() {
            if let Some(cache_mtx) = &self.prefix_cache {
                let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                let page_size = cache.page_size;
                if let Some((depth, ckpt)) = cache.match_longest(&prompt_tokens) {
                    if session.restore_checkpoint(&ckpt).is_ok() {
                        cached_tokens = depth;
                    } else {
                        session.reset();
                    }
                }
                checkpoint_depths = plan_hy4_checkpoint_depths(
                    &prompt_tokens,
                    self.turn_end_id,
                    cached_tokens,
                    page_size,
                );
            }
        }

        let thinking_budget = self.thinking_boundary.as_ref().and_then(|b| {
            b.build_budget_state(
                is_chat,
                job.request.enable_thinking,
                job.request.thinking_budget,
                &prompt_tokens,
            )
        });

        let stops = job.request.stop.clone().unwrap_or_default();
        Some(PrefillingHy4Job {
            max_new_tokens: job.request.max_tokens.map(|m| m as usize),
            ignore_eos: job.request.ignore_eos,
            streamer: Hy4TextStreamer::new(stops),
            job,
            session,
            sampler,
            cursor: cached_tokens,
            prompt_tokens,
            multimodal,
            cached_tokens,
            cache_creation_tokens: 0,
            checkpoint_depths,
            checkpoint_idx: 0,
            thinking_budget,
        })
    }

    /// Execute one interleaved prefill chunk for the front `PrefillingHy4Job`.
    /// Promotes the job to `ActiveHy4Lane` once `cursor == prompt_tokens.len()`.
    fn step_prefill_front(
        &mut self,
        mut pre: PrefillingHy4Job,
        has_active_decode: bool,
        intake: &ContinuousIntake<'_>,
    ) -> Option<Result<ActiveHy4Lane, PrefillingHy4Job>> {
        let prompt_len = pre.prompt_tokens.len();
        if pre.job.is_cancelled() {
            let events = Arc::clone(&pre.job.events);
            pre.job
                .finish(Outcome::new(FinishReason::Cancelled, prompt_len, 0, None));
            intake.forget_job(&events);
            self.recycle(pre.session, pre.sampler);
            return None;
        }

        let is_streamed_moe = self.model.residency_plan().is_streamed();
        let max_chunk = hy4_prefill_chunk_rows(has_active_decode, is_streamed_moe)
            .min(self.model.max_batch_tokens());

        let target_end = prompt_len.min(pre.cursor + max_chunk);
        let is_final_chunk = target_end == prompt_len;
        let slice = &pre.prompt_tokens[pre.cursor..target_end];

        let record_reached_checkpoints =
            |resident_cache: &Option<Mutex<Hy4PrefixCache>>,
             sess: &Hy4Session,
             prompt_tokens: &[u32],
             cached_tokens: usize,
             checkpoint_depths: &[usize],
             checkpoint_idx: &mut usize,
             cache_creation_tokens: &mut usize| {
                let Some(cache_mtx) = resident_cache else {
                    return;
                };
                while let Some(&depth) = checkpoint_depths.get(*checkpoint_idx) {
                    if depth > sess.pos() {
                        break;
                    }
                    *checkpoint_idx += 1;
                    if let Some(ckpt) = sess.snapshot_checkpoint_at(depth) {
                        let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                        if cache.insert(prompt_tokens[..depth].to_vec(), Arc::new(ckpt)) {
                            *cache_creation_tokens = depth.saturating_sub(cached_tokens);
                        }
                    }
                }
            };

        if !is_final_chunk {
            let step_res = if let Some(mm) = &pre.multimodal {
                self.model.forward_multimodal_prefill_no_logits(
                    &mut pre.session,
                    slice,
                    Hy4MultimodalInput {
                        mrope: &mm.mrope,
                        visual_embeddings: &mm.visual_embeddings,
                    },
                )
            } else {
                self.model
                    .forward_prefill_no_logits(&mut pre.session, slice)
            };
            if let Err(err) = step_res {
                let events = Arc::clone(&pre.job.events);
                pre.job.fail(map_hy4_error(err));
                intake.forget_job(&events);
                self.recycle(pre.session, pre.sampler);
                return None;
            }
            pre.cursor = target_end;
            record_reached_checkpoints(
                &self.prefix_cache,
                &pre.session,
                &pre.prompt_tokens,
                pre.cached_tokens,
                &pre.checkpoint_depths,
                &mut pre.checkpoint_idx,
                &mut pre.cache_creation_tokens,
            );
            return Some(Err(pre));
        }

        // Final prefill chunk: check if immediate budget==0 thinking closure applies first!
        let immediate_inject = pre
            .thinking_budget
            .as_mut()
            .filter(|b| b.has_pending_close())
            .map(ThinkingBudgetState::take_pending_close)
            .unwrap_or_default();

        if !immediate_inject.is_empty() {
            if pre.cursor + slice.len() + immediate_inject.len() > self.info.context {
                let events = Arc::clone(&pre.job.events);
                pre.job.finish(
                    Outcome::new(FinishReason::ContextFull, prompt_len, 0, None)
                        .with_cache_usage(pre.cached_tokens, pre.cache_creation_tokens),
                );
                intake.forget_job(&events);
                self.recycle(pre.session, pre.sampler);
                return None;
            }
            for &tok in &immediate_inject {
                pre.sampler.push_history(tok);
            }
            let step_res = if let Some(mm) = &pre.multimodal {
                // Prefill final multimodal prompt chunk first so `session.rope_delta` is active
                // when feeding the post-prompt injected closure tokens.
                self.model
                    .forward_multimodal_prefill_no_logits(
                        &mut pre.session,
                        slice,
                        Hy4MultimodalInput {
                            mrope: &mm.mrope,
                            visual_embeddings: &mm.visual_embeddings,
                        },
                    )
                    .and_then(|()| {
                        let sampler_ref = &mut pre.sampler;
                        self.model.forward_last_gpu(
                            &mut pre.session,
                            &immediate_inject,
                            |enc, logits_buf| sampler_ref.encode(enc, logits_buf, 0),
                        )
                    })
            } else {
                let mut combined = Vec::with_capacity(slice.len() + immediate_inject.len());
                combined.extend_from_slice(slice);
                combined.extend_from_slice(&immediate_inject);
                let sampler_ref = &mut pre.sampler;
                self.model
                    .forward_last_gpu(&mut pre.session, &combined, |enc, logits_buf| {
                        sampler_ref.encode(enc, logits_buf, 0)
                    })
            };
            if let Err(err) = step_res {
                let events = Arc::clone(&pre.job.events);
                pre.job.fail(map_hy4_error(err));
                intake.forget_job(&events);
                self.recycle(pre.session, pre.sampler);
                return None;
            }
        } else {
            let sampler_ref = &mut pre.sampler;
            let step_res = if let Some(mm) = &pre.multimodal {
                self.model.forward_multimodal_last_gpu(
                    &mut pre.session,
                    slice,
                    Hy4MultimodalInput {
                        mrope: &mm.mrope,
                        visual_embeddings: &mm.visual_embeddings,
                    },
                    |enc, logits_buf| sampler_ref.encode(enc, logits_buf, 0),
                )
            } else {
                self.model
                    .forward_last_gpu(&mut pre.session, slice, |enc, logits_buf| {
                        sampler_ref.encode(enc, logits_buf, 0)
                    })
            };
            if let Err(err) = step_res {
                let events = Arc::clone(&pre.job.events);
                pre.job.fail(map_hy4_error(err));
                intake.forget_job(&events);
                self.recycle(pre.session, pre.sampler);
                return None;
            }
        }
        record_reached_checkpoints(
            &self.prefix_cache,
            &pre.session,
            &pre.prompt_tokens,
            pre.cached_tokens,
            &pre.checkpoint_depths,
            &mut pre.checkpoint_idx,
            &mut pre.cache_creation_tokens,
        );

        let first_tok = match pre.sampler.chosen() {
            Ok(tok) => tok,
            Err(err) => {
                let events = Arc::clone(&pre.job.events);
                pre.job.fail(map_gpu_error(err));
                intake.forget_job(&events);
                self.recycle(pre.session, pre.sampler);
                return None;
            }
        };

        let mut lane = ActiveHy4Lane {
            job: pre.job,
            session: pre.session,
            sampler: pre.sampler,
            next_token: None,
            step: 1,
            prompt_tokens_len: prompt_len,
            generated_tokens: 0,
            cached_tokens: pre.cached_tokens,
            cache_creation_tokens: pre.cache_creation_tokens,
            max_new_tokens: pre.max_new_tokens,
            ignore_eos: pre.ignore_eos,
            streamer: pre.streamer,
            thinking_budget: pre.thinking_budget,
            spec_stats: LaneSpecStats::default(),
            #[cfg(feature = "acceptance")]
            emitted_ids: Vec::new(),
        };

        // Stream any injected `</think:opensource>` closure tokens first:
        for &inj_tok in &immediate_inject {
            if let Some(done_reason) = self.emit_generated_token(&mut lane, inj_tok, false, true) {
                self.finish_lane(lane, done_reason, intake);
                return None;
            }
        }

        if let Some(done_reason) = self.emit_generated_token(&mut lane, first_tok, true, true) {
            self.finish_lane(lane, done_reason, intake);
            return None;
        }
        Some(Ok(lane))
    }

    /// Process one sampled or budget-injected token on `lane`.
    /// Returns `Some((FinishReason, Option<String>))` when the request reaches a terminal condition.
    fn emit_generated_token(
        &mut self,
        lane: &mut ActiveHy4Lane,
        tok: u32,
        observe_budget: bool,
        check_context_full: bool,
    ) -> Option<(FinishReason, Option<String>)> {
        if lane.job.is_cancelled() {
            return Some((FinishReason::Cancelled, None));
        }
        if !lane.ignore_eos && self.eos.contains(&tok) {
            return Some((FinishReason::Eos, None));
        }

        lane.generated_tokens += 1;
        lane.sampler.push_history(tok);
        #[cfg(feature = "acceptance")]
        lane.emitted_ids.push(tok);

        let piece_bytes = self.tokenizer.decode_bytes(&[tok]).unwrap_or_default();
        let (emit_opt, status) = lane.streamer.push_bytes(&piece_bytes);
        match status {
            StreamPushOutcome::StopMatched {
                emit_before_stop,
                matched_stop,
            } => {
                if !emit_before_stop.is_empty() && !lane.job.send_chunk(emit_before_stop) {
                    return Some((FinishReason::Cancelled, None));
                }
                return Some((FinishReason::StopString, Some(matched_stop)));
            }
            StreamPushOutcome::Continue => {
                if let Some(chunk) = emit_opt {
                    if !chunk.is_empty() && !lane.job.send_chunk(chunk) {
                        return Some((FinishReason::Cancelled, None));
                    }
                }
            }
        }

        if let Some(max_new) = lane.max_new_tokens {
            if lane.generated_tokens >= max_new {
                return Some((FinishReason::MaxTokens, None));
            }
        }
        if check_context_full && lane.session.pos() + 1 >= self.info.context {
            return Some((FinishReason::ContextFull, None));
        }

        if observe_budget {
            let triggered = lane
                .thinking_budget
                .as_mut()
                .is_some_and(|b| b.observe_token(tok) == ThinkingStepOutcome::TriggerClose);
            if triggered {
                let inject = lane
                    .thinking_budget
                    .as_mut()
                    .map(ThinkingBudgetState::take_pending_close)
                    .unwrap_or_default();
                if !inject.is_empty() {
                    return self.inject_thinking_closure(lane, tok, &inject);
                }
            }
        }

        lane.next_token = Some(tok);
        None
    }

    fn inject_thinking_closure(
        &mut self,
        lane: &mut ActiveHy4Lane,
        prev_tok: u32,
        inject: &[u32],
    ) -> Option<(FinishReason, Option<String>)> {
        let mut feed = Vec::with_capacity(1 + inject.len());
        feed.push(prev_tok);
        let max_fit = self.info.context.saturating_sub(lane.session.pos() + 1);
        if max_fit == 0 {
            return Some((FinishReason::ContextFull, None));
        }
        let take_inj = inject.len().min(max_fit);
        feed.extend_from_slice(&inject[..take_inj]);

        for &itok in &inject[..take_inj] {
            if let Some(done) = self.emit_generated_token(lane, itok, false, true) {
                return Some(done);
            }
        }

        let step = lane.step;
        lane.step += 1;
        let sampler_ref = &mut lane.sampler;
        if let Err(err) =
            self.model
                .forward_last_gpu(&mut lane.session, &feed, |enc, logits_buf| {
                    sampler_ref.encode(enc, logits_buf, step)
                })
        {
            lane.job.fail(map_hy4_error(err));
            return Some((FinishReason::Cancelled, None));
        }
        match lane.sampler.chosen() {
            Ok(next_tok) => self.emit_generated_token(lane, next_tok, false, true),
            Err(err) => {
                lane.job.fail(map_gpu_error(err));
                Some((FinishReason::Cancelled, None))
            }
        }
    }

    fn finish_lane(
        &mut self,
        mut lane: ActiveHy4Lane,
        reason_and_stop: (FinishReason, Option<String>),
        intake: &ContinuousIntake<'_>,
    ) {
        if self.spec_rt.as_ref().is_some_and(|rt| rt.log_stats) && lane.spec_stats.steps > 0 {
            let st = &lane.spec_stats;
            let tau = st.emitted_tokens as f64 / st.steps as f64;
            let accept_pct = if st.drafted_tokens > 0 {
                100.0 * st.accepted_draft_tokens as f64 / st.drafted_tokens as f64
            } else {
                0.0
            };
            let avg_draft = st.draft_ms / st.steps as f64;
            let avg_verify = st.verify_ms / st.steps as f64;
            eprintln!(
                "genie: dfly2 stats steps={} branched={} emitted={} drafted={} accepted={} ({:.1}%) tau={:.2} avg_draft_ms={:.2} avg_verify_ms={:.2}",
                st.steps,
                st.branched_steps,
                st.emitted_tokens,
                st.drafted_tokens,
                st.accepted_draft_tokens,
                accept_pct,
                tau,
                avg_draft,
                avg_verify,
            );
        }
        let (reason, stop_string) = reason_and_stop;
        if reason != FinishReason::Cancelled && reason != FinishReason::StopString {
            if let Some(tail) = lane.streamer.flush_remaining() {
                if !tail.is_empty() {
                    let _ = lane.job.send_chunk(tail);
                }
            }
        }
        let events = Arc::clone(&lane.job.events);
        #[allow(unused_mut)]
        let mut outcome = Outcome::new(
            reason,
            lane.prompt_tokens_len,
            lane.generated_tokens,
            stop_string,
        )
        .with_cache_usage(lane.cached_tokens, lane.cache_creation_tokens);
        #[cfg(feature = "acceptance")]
        {
            outcome.token_ids = Some(lane.emitted_ids);
        }
        lane.job.finish(outcome);
        intake.forget_job(&events);
        self.recycle(lane.session, lane.sampler);
    }

    fn lane_max_spec_proposals(&self, lane: &ActiveHy4Lane, cap: usize) -> usize {
        if !lane.sampler.is_greedy() || !lane.sampler.can_batch_rows() {
            return 0;
        }
        if lane
            .thinking_budget
            .as_ref()
            .is_some_and(ThinkingBudgetState::has_pending_close)
        {
            return 0;
        }
        let ctx_room = self.info.context.saturating_sub(lane.session.pos() + 2);
        let gen_room = lane.max_new_tokens.map_or(cap, |m| {
            m.saturating_sub(lane.generated_tokens).saturating_sub(1)
        });
        cap.min(ctx_room).min(gen_room)
    }

    fn step_speculative_single(
        &mut self,
        active_lanes: &mut Vec<ActiveHy4Lane>,
        intake: &ContinuousIntake<'_>,
    ) -> bool {
        let (max_prop_cap, min_proposals) = match self.spec_rt.as_ref() {
            Some(rt) => (
                rt.max_proposals_cap
                    .min(rt.budget.max_candidate_proposals_per_lane(1)),
                rt.min_proposals,
            ),
            None => return false,
        };
        let max_prop = self.lane_max_spec_proposals(&active_lanes[0], max_prop_cap);
        let Some(spec_rt) = self.spec_rt.as_mut() else {
            return false;
        };
        let lane = &active_lanes[0];
        if max_prop < min_proposals || !spec_rt.drafter.can_draft(&lane.session, max_prop + 1) {
            return false;
        }

        let anchor = lane.next_token.expect("checked Some above");
        let opts = Dfly2DraftOptions {
            max_verify_nodes: (max_prop + 1).clamp(2, MAX_MLA_TREE_NODES),
            enable_tree: spec_rt.enable_tree,
            shortlist_size: spec_rt.shortlist_size,
            early_cut: spec_rt.early_cut,
        };
        let mut tree = match spec_rt
            .drafter
            .draft_tree(&self.model, &lane.session, anchor, opts)
        {
            Ok(t) => t,
            Err(_) => return false,
        };
        let remaining_tokens = lane
            .max_new_tokens
            .map(|m| m.saturating_sub(lane.generated_tokens));
        let plan = spec_rt.budget.allocate(&[LaneVerifyInput {
            estimates: &tree.node_reach[1..],
            max_proposals: max_prop.min(tree.draft_token_count()),
            remaining_tokens,
        }]);
        let keep_props = plan.proposals_per_lane[0].min(tree.draft_token_count());
        if keep_props < min_proposals {
            return false;
        }
        truncate_draft_tree(&mut tree, 1 + keep_props);

        let verify_rows = tree.len();
        let t_verify = Instant::now();
        let verify_res = {
            let lane_mut = &mut active_lanes[0];
            let step = lane_mut.step;
            let sampler_ref = &mut lane_mut.sampler;
            self.model.forward_tree_verify_gpu(
                &mut lane_mut.session,
                &tree.tokens,
                &tree.parents,
                |enc, logits_buf| {
                    sampler_ref.encode_draw_rows(enc, logits_buf, 0, verify_rows, step)
                },
            )
        };
        let verify_elapsed_ms = t_verify.elapsed().as_secs_f64() * 1e3;
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
        }

        if let Err(err) = verify_res {
            let lane = active_lanes.remove(0);
            let events = Arc::clone(&lane.job.events);
            lane.job.fail(map_hy4_error(err));
            intake.forget_job(&events);
            self.recycle(lane.session, lane.sampler);
            return true;
        }

        if let Some(rt) = self.spec_rt.as_mut() {
            rt.budget
                .observe_step(1, verify_rows, verify_elapsed_ms * 1e3);
        }

        let outcomes = match active_lanes[0].sampler.read_draw_rows_outcomes(verify_rows) {
            Ok(v) => v,
            Err(err) => {
                let lane = active_lanes.remove(0);
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_gpu_error(err));
                intake.forget_job(&events);
                self.recycle(lane.session, lane.sampler);
                return true;
            }
        };
        let mut argmax_tokens = Vec::with_capacity(verify_rows);
        for res in outcomes {
            match res {
                Ok(tok) => argmax_tokens.push(tok),
                Err(err) => {
                    let lane = active_lanes.remove(0);
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(map_gpu_error(err));
                    intake.forget_job(&events);
                    self.recycle(lane.session, lane.sampler);
                    return true;
                }
            }
        }

        let eos_ref = &self.eos;
        let ignore_eos = active_lanes[0].ignore_eos;
        let (mut accepted_nodes, mut emitted) =
            tree.verify_greedy(&argmax_tokens, |t| !ignore_eos && eos_ref.contains(&t));
        if let Some(tb) = &active_lanes[0].thinking_budget {
            let keep = tb.preview_keep_len(&emitted).max(1);
            emitted.truncate(keep);
            accepted_nodes.truncate(keep);
        }
        if let Err(err) = self.model.commit_tree_path(
            &mut active_lanes[0].session,
            &tree.tokens,
            &accepted_nodes,
            tree.is_branched,
        ) {
            let lane = active_lanes.remove(0);
            let events = Arc::clone(&lane.job.events);
            lane.job.fail(map_hy4_error(err));
            intake.forget_job(&events);
            self.recycle(lane.session, lane.sampler);
            return true;
        }

        {
            let lane_mut = &mut active_lanes[0];
            lane_mut.step += accepted_nodes.len() as u64;
            lane_mut.spec_stats.steps += 1;
            if tree.is_branched {
                lane_mut.spec_stats.branched_steps += 1;
            }
            lane_mut.spec_stats.drafted_tokens += tree.draft_token_count();
            lane_mut.spec_stats.accepted_draft_tokens += accepted_nodes.len().saturating_sub(1);
            lane_mut.spec_stats.emitted_tokens += emitted.len();
            lane_mut.spec_stats.draft_ms += tree.draft_elapsed_ms;
            lane_mut.spec_stats.verify_ms += verify_elapsed_ms;
        }

        for (ei, &tok) in emitted.iter().enumerate() {
            let is_last = ei + 1 == emitted.len();
            if let Some(done_reason) =
                self.emit_generated_token(&mut active_lanes[0], tok, true, is_last)
            {
                let lane = active_lanes.remove(0);
                self.finish_lane(lane, done_reason, intake);
                break;
            }
        }
        true
    }

    fn step_speculative_multi(
        &mut self,
        active_lanes: &mut Vec<ActiveHy4Lane>,
        num_lanes: usize,
        intake: &ContinuousIntake<'_>,
    ) -> bool {
        if active_lanes[..num_lanes]
            .iter()
            .any(|l| !l.sampler.can_batch_rows())
        {
            return false;
        }
        let max_prop_cap = match self.spec_rt.as_ref() {
            Some(rt) => rt
                .max_proposals_cap
                .min(rt.budget.max_candidate_proposals_per_lane(num_lanes)),
            None => return false,
        };
        if max_prop_cap == 0 {
            return false;
        }

        let mut lane_caps = Vec::with_capacity(num_lanes);
        let mut any_eligible = false;
        for lane in &active_lanes[..num_lanes] {
            let cap = self.lane_max_spec_proposals(lane, max_prop_cap);
            if cap > 0 {
                any_eligible = true;
            }
            lane_caps.push(cap);
        }
        if !any_eligible {
            return false;
        }

        let Some(spec_rt) = self.spec_rt.as_mut() else {
            return false;
        };

        let mut trees: Vec<Dfly2DraftTree> = Vec::with_capacity(num_lanes);
        for (li, lane) in active_lanes[..num_lanes].iter().enumerate() {
            let anchor = lane.next_token.expect("checked Some above");
            let cap = lane_caps[li];
            if cap > 0 && spec_rt.drafter.can_draft(&lane.session, cap + 1) {
                let opts = Dfly2DraftOptions {
                    max_verify_nodes: (cap + 1).clamp(2, MAX_MLA_TREE_NODES),
                    enable_tree: spec_rt.enable_tree,
                    shortlist_size: spec_rt.shortlist_size,
                    early_cut: spec_rt.early_cut,
                };
                match spec_rt
                    .drafter
                    .draft_tree(&self.model, &lane.session, anchor, opts)
                {
                    Ok(t) => trees.push(t),
                    Err(_) => trees.push(anchor_only_tree(anchor)),
                }
            } else {
                trees.push(anchor_only_tree(anchor));
            }
        }

        let budget_inputs: Vec<LaneVerifyInput<'_>> = (0..num_lanes)
            .map(|li| LaneVerifyInput {
                estimates: &trees[li].node_reach[1..],
                max_proposals: lane_caps[li].min(trees[li].draft_token_count()),
                remaining_tokens: active_lanes[li]
                    .max_new_tokens
                    .map(|m| m.saturating_sub(active_lanes[li].generated_tokens)),
            })
            .collect();
        let plan = spec_rt.budget.allocate(&budget_inputs);
        let total_proposals: usize = plan.proposals_per_lane.iter().sum();
        if total_proposals == 0 {
            return false;
        }

        let mut row_offsets = Vec::with_capacity(num_lanes);
        let mut total_rows = 0usize;
        for (li, tree) in trees.iter_mut().enumerate() {
            let keep_props = plan.proposals_per_lane[li].min(tree.draft_token_count());
            truncate_draft_tree(tree, 1 + keep_props);
            row_offsets.push(total_rows);
            total_rows += tree.len();
        }

        let t_verify = Instant::now();
        let verify_res = {
            let slice = &mut active_lanes[..num_lanes];
            let mut verify_lanes: Vec<Hy4VerifyLane<'_>> = Vec::with_capacity(num_lanes);
            let mut samplers_and_spans: Vec<(&mut Sampler, usize, usize, u64)> =
                Vec::with_capacity(num_lanes);
            for (li, lane) in slice.iter_mut().enumerate() {
                verify_lanes.push(Hy4VerifyLane {
                    session: &mut lane.session,
                    tokens: &trees[li].tokens,
                    parents: &trees[li].parents,
                });
                samplers_and_spans.push((
                    &mut lane.sampler,
                    row_offsets[li],
                    trees[li].len(),
                    lane.step,
                ));
            }
            self.model
                .forward_multi_lane_verify_gpu(&mut verify_lanes, |enc, logits_buf| {
                    for (sampler, row_off, n, step) in samplers_and_spans.iter_mut() {
                        sampler.encode_draw_rows(enc, logits_buf, *row_off, *n, *step)?;
                    }
                    Ok(())
                })
        };
        let verify_elapsed_ms = t_verify.elapsed().as_secs_f64() * 1e3;
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
        }

        if let Err(err) = verify_res {
            for _ in 0..num_lanes {
                let lane = active_lanes.remove(0);
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_hy4_error_ref(&err));
                intake.forget_job(&events);
                self.recycle(lane.session, lane.sampler);
            }
            return true;
        }

        if let Some(rt) = self.spec_rt.as_mut() {
            rt.budget
                .observe_step(num_lanes, total_rows, verify_elapsed_ms * 1e3);
        }

        let mut lane_accepted: Vec<Vec<u8>> = Vec::with_capacity(num_lanes);
        let mut lane_emitted: Vec<Result<Vec<u32>, GenerationError>> =
            Vec::with_capacity(num_lanes);
        for (li, lane) in active_lanes[..num_lanes].iter().enumerate() {
            let n = trees[li].len();
            match lane.sampler.read_draw_rows_outcomes(n) {
                Ok(outcomes) => {
                    let mut argmax_tokens = Vec::with_capacity(n);
                    let mut bad = None;
                    for r in outcomes {
                        match r {
                            Ok(tok) => argmax_tokens.push(tok),
                            Err(err) => {
                                bad = Some(map_gpu_error(err));
                                break;
                            }
                        }
                    }
                    if let Some(err) = bad {
                        lane_accepted.push(vec![0u8]);
                        lane_emitted.push(Err(err));
                    } else {
                        let eos_ref = &self.eos;
                        let ignore_eos = lane.ignore_eos;
                        let (mut acc, mut emit) = trees[li]
                            .verify_greedy(&argmax_tokens, |t| !ignore_eos && eos_ref.contains(&t));
                        if let Some(tb) = &lane.thinking_budget {
                            let keep = tb.preview_keep_len(&emit).max(1);
                            emit.truncate(keep);
                            acc.truncate(keep);
                        }
                        lane_accepted.push(acc);
                        lane_emitted.push(Ok(emit));
                    }
                }
                Err(err) => {
                    lane_accepted.push(vec![0u8]);
                    lane_emitted.push(Err(map_gpu_error(err)));
                }
            }
        }

        let commit_res = {
            let slice = &mut active_lanes[..num_lanes];
            let mut commits: Vec<Hy4VerifyCommit<'_>> = Vec::with_capacity(num_lanes);
            for (li, lane) in slice.iter_mut().enumerate() {
                commits.push(Hy4VerifyCommit {
                    session: &mut lane.session,
                    tree_tokens: &trees[li].tokens,
                    accepted_nodes: &lane_accepted[li],
                    row_offset: row_offsets[li],
                    is_branched: trees[li].is_branched,
                });
            }
            self.model.commit_multi_lane_tree_paths(&mut commits)
        };
        if let Err(err) = commit_res {
            for _ in 0..num_lanes {
                let lane = active_lanes.remove(0);
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_hy4_error_ref(&err));
                intake.forget_job(&events);
                self.recycle(lane.session, lane.sampler);
            }
            return true;
        }

        for li in (0..num_lanes).rev() {
            match std::mem::replace(&mut lane_emitted[li], Ok(Vec::new())) {
                Ok(emitted) => {
                    {
                        let lane_mut = &mut active_lanes[li];
                        lane_mut.step += lane_accepted[li].len() as u64;
                        lane_mut.spec_stats.steps += 1;
                        if trees[li].is_branched {
                            lane_mut.spec_stats.branched_steps += 1;
                        }
                        lane_mut.spec_stats.drafted_tokens += trees[li].draft_token_count();
                        lane_mut.spec_stats.accepted_draft_tokens +=
                            lane_accepted[li].len().saturating_sub(1);
                        lane_mut.spec_stats.emitted_tokens += emitted.len();
                        lane_mut.spec_stats.draft_ms += trees[li].draft_elapsed_ms;
                        lane_mut.spec_stats.verify_ms += verify_elapsed_ms;
                    }
                    for (ei, &tok) in emitted.iter().enumerate() {
                        let is_last = ei + 1 == emitted.len();
                        if let Some(done_reason) =
                            self.emit_generated_token(&mut active_lanes[li], tok, true, is_last)
                        {
                            let lane = active_lanes.remove(li);
                            self.finish_lane(lane, done_reason, intake);
                            break;
                        }
                    }
                }
                Err(err) => {
                    let lane = active_lanes.remove(li);
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(err);
                    intake.forget_job(&events);
                    self.recycle(lane.session, lane.sampler);
                }
            }
        }
        true
    }

    fn step_decode_lanes(
        &mut self,
        active_lanes: &mut Vec<ActiveHy4Lane>,
        intake: &ContinuousIntake<'_>,
    ) {
        // Retire any lane cancelled since the previous tick before running GPU work:
        let mut idx = 0usize;
        while idx < active_lanes.len() {
            if active_lanes[idx].job.is_cancelled() || active_lanes[idx].next_token.is_none() {
                let lane = active_lanes.swap_remove(idx);
                self.finish_lane(lane, (FinishReason::Cancelled, None), intake);
            } else {
                idx += 1;
            }
        }
        if active_lanes.is_empty() {
            return;
        }

        let batch_cap = if decode_batch_enabled() {
            self.model.max_lanes().max(1)
        } else {
            1
        };

        if active_lanes.len() == 1
            && self.spec_rt.is_some()
            && self.step_speculative_single(active_lanes, intake)
        {
            return;
        }

        if active_lanes.len() == 1 || batch_cap == 1 {
            let mut completed_indices = Vec::new();
            for (i, lane) in active_lanes.iter_mut().enumerate() {
                let tok = lane.next_token.expect("checked Some above");
                let step = lane.step;
                lane.step += 1;
                let sampler_ref = &mut lane.sampler;
                let res =
                    self.model
                        .forward_last_gpu(&mut lane.session, &[tok], |enc, logits_buf| {
                            sampler_ref.encode(enc, logits_buf, step)
                        });
                #[cfg(test)]
                {
                    self.decode_forward_count += 1;
                }
                if let Err(err) = res {
                    completed_indices.push((i, Err(map_hy4_error(err))));
                    continue;
                }
                match lane.sampler.chosen() {
                    Ok(drawn) => completed_indices.push((i, Ok(drawn))),
                    Err(err) => completed_indices.push((i, Err(map_gpu_error(err)))),
                }
            }
            self.apply_drawn_tokens(active_lanes, completed_indices, intake);
            return;
        }

        // Multi-lane batched decode (`2..=max_lanes`), with DFly2 Tree-8 speculative verify when active.
        let num_lanes = active_lanes.len().min(batch_cap);
        if self.spec_rt.is_some() && self.step_speculative_multi(active_lanes, num_lanes, intake) {
            return;
        }
        let vocab_row_bytes = self.info.vocab_size * 4;
        let res = {
            let slice = &mut active_lanes[..num_lanes];
            // Disjointly borrow each lane's `session` and `sampler` via `split_at_mut` iterator:
            let mut sess_and_tok: Vec<(&mut Hy4Session, u32)> = Vec::with_capacity(num_lanes);
            let mut samplers_and_steps: Vec<(&mut Sampler, u64)> = Vec::with_capacity(num_lanes);
            for lane in slice.iter_mut() {
                let tok = lane.next_token.expect("checked Some above");
                let step = lane.step;
                lane.step += 1;
                sess_and_tok.push((&mut lane.session, tok));
                samplers_and_steps.push((&mut lane.sampler, step));
            }
            self.model
                .forward_decode_lanes_gpu(&mut sess_and_tok, |enc, logits_buf| {
                    for (b, (sampler, step)) in samplers_and_steps.iter_mut().enumerate() {
                        let row_buf =
                            logits_buf.byte_slice(b * vocab_row_bytes, vocab_row_bytes)?;
                        sampler.encode(enc, &row_buf, *step)?;
                    }
                    Ok(())
                })
        };
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
        }

        if let Err(err) = res {
            for _ in 0..num_lanes {
                let lane = active_lanes.remove(0);
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_hy4_error_ref(&err));
                intake.forget_job(&events);
                self.recycle(lane.session, lane.sampler);
            }
            return;
        }

        let mut drawn_results = Vec::with_capacity(num_lanes);
        for (i, lane) in active_lanes[..num_lanes].iter().enumerate() {
            match lane.sampler.chosen() {
                Ok(drawn) => drawn_results.push((i, Ok(drawn))),
                Err(err) => drawn_results.push((i, Err(map_gpu_error(err)))),
            }
        }
        self.apply_drawn_tokens(active_lanes, drawn_results, intake);
    }

    fn apply_drawn_tokens(
        &mut self,
        active_lanes: &mut Vec<ActiveHy4Lane>,
        mut results: Vec<(usize, Result<u32, GenerationError>)>,
        intake: &ContinuousIntake<'_>,
    ) {
        // Process in reverse index order so `remove(i)` preserves earlier indices!
        results.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (idx, drawn_res) in results {
            match drawn_res {
                Ok(tok) => {
                    let maybe_done =
                        self.emit_generated_token(&mut active_lanes[idx], tok, true, true);
                    if let Some(done_reason) = maybe_done {
                        let lane = active_lanes.remove(idx);
                        self.finish_lane(lane, done_reason, intake);
                    }
                }
                Err(err) => {
                    let lane = active_lanes.remove(idx);
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(err);
                    intake.forget_job(&events);
                    self.recycle(lane.session, lane.sampler);
                }
            }
        }
    }
}

fn anchor_only_tree(anchor: u32) -> Dfly2DraftTree {
    Dfly2DraftTree {
        tokens: vec![anchor],
        parents: vec![-1],
        depths: vec![0],
        node_conf: vec![1.0],
        node_reach: vec![1.0],
        is_branched: false,
        draft_elapsed_ms: 0.0,
    }
}

fn truncate_draft_tree(tree: &mut Dfly2DraftTree, new_len: usize) {
    let n = new_len.clamp(1, tree.tokens.len());
    tree.tokens.truncate(n);
    tree.parents.truncate(n);
    tree.depths.truncate(n);
    tree.node_conf.truncate(n);
    tree.node_reach.truncate(n);
    tree.is_branched = tree
        .parents
        .iter()
        .enumerate()
        .skip(1)
        .any(|(i, &p)| p != (i - 1) as i8);
}

impl Resident for Hy4FlashResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn is_lpm_enabled(&self) -> bool {
        self.prefix_cache.is_some()
    }

    fn prefix_affinity(&self, request: &GenerationRequest) -> PrefixAffinity {
        let Some(cache_mtx) = &self.prefix_cache else {
            return PrefixAffinity::default();
        };
        if request_has_visuals(request) {
            return PrefixAffinity::default();
        }
        let Ok(rendered) = render_hy4_prompt_tokens(
            &self.tokenizer,
            self.template.as_ref(),
            self.vision_config.as_ref(),
            &self.vision_special,
            request,
        ) else {
            return PrefixAffinity::default();
        };
        let cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
        cache.probe_affinity(&rendered.tokens)
    }

    fn on_memory_pressure(&mut self) {
        let Some(action) = self.memory_guard.enforce(None) else {
            return;
        };
        let (fraction, is_critical) = match action {
            crate::memory_guard::ShedAction::TrimWarn(_) => (0.5, false),
            crate::memory_guard::ShedAction::ClearCritical(_) => (1.0, true),
        };
        if let Some(cache_mtx) = &self.prefix_cache {
            let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            cache.evict_fraction(fraction);
        }
        if is_critical {
            self.free_sessions.truncate(1);
            self.free_samplers.truncate(1);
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
        let mut prefill_queue: VecDeque<PrefillingHy4Job> = VecDeque::new();
        let mut active_lanes: Vec<ActiveHy4Lane> = Vec::with_capacity(max_concurrency);

        for job in first_batch {
            let events = Arc::clone(&job.events);
            match self.admit_job(job) {
                Some(pre) => prefill_queue.push_back(pre),
                None => intake.forget_job(&events),
            }
        }

        while !prefill_queue.is_empty() || !active_lanes.is_empty() {
            self.on_memory_pressure();

            let occupied = prefill_queue.len() + active_lanes.len();
            if occupied < max_concurrency {
                let newly_admitted = intake.try_admit(self, max_concurrency - occupied);
                for job in newly_admitted {
                    let events = Arc::clone(&job.events);
                    match self.admit_job(job) {
                        Some(pre) => prefill_queue.push_back(pre),
                        None => intake.forget_job(&events),
                    }
                }
            }

            if let Some(pre) = prefill_queue.pop_front() {
                let has_decode = !active_lanes.is_empty();
                match self.step_prefill_front(pre, has_decode, intake) {
                    Some(Ok(lane)) => active_lanes.push(lane),
                    Some(Err(still_prefilling)) => prefill_queue.push_front(still_prefilling),
                    None => {}
                }
            }

            if !active_lanes.is_empty() {
                self.step_decode_lanes(&mut active_lanes, intake);
            }
        }
    }

    #[cfg(test)]
    fn decode_forwards(&self) -> usize {
        self.decode_forward_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamer_holds_partial_utf8_and_cross_token_stops() {
        let mut st = Hy4TextStreamer::new(vec!["</stop>".to_string()]);
        // Split 3-byte UTF-8 '中' (`E4 B8 AD`) across 2 tokens:
        let (c1, o1) = st.push_bytes(&[b'A', 0xE4, 0xB8]);
        assert!(matches!(o1, StreamPushOutcome::Continue));
        assert_eq!(c1.as_deref(), Some("A"));

        let (c2, o2) = st.push_bytes(&[0xAD, b'<', b'/']);
        assert!(matches!(o2, StreamPushOutcome::Continue));
        assert_eq!(c2.as_deref(), Some("中"));

        let (c3, o3) = st.push_bytes(b"stop>trailing");
        assert!(c3.is_none());
        match o3 {
            StreamPushOutcome::StopMatched {
                emit_before_stop,
                matched_stop,
            } => {
                assert_eq!(emit_before_stop, "");
                assert_eq!(matched_stop, "</stop>");
            }
            StreamPushOutcome::Continue => panic!("expected stop match"),
        }
    }

    #[test]
    fn detects_hy4_flash_config_directory() {
        let dir = std::env::temp_dir().join(format!("genie-hy4-detect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type": "hy_v4_flash", "text_config": {"model_type": "hy_v4_flash"}}"#,
        )
        .unwrap();
        assert!(is_hy4_flash_directory(&dir));

        std::fs::write(dir.join("config.json"), r#"{"model_type": "qwen3_5"}"#).unwrap();
        assert!(!is_hy4_flash_directory(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn maps_openai_and_native_hy4_reasoning_efforts() {
        let mut req = GenerationRequest::from_user("hi");
        req.reasoning_effort = Some("xhigh".to_string());
        validate_hy4_request(&req).unwrap();
        assert_eq!(resolve_hy4_reasoning_effort(&req).as_deref(), Some("max"));

        req.reasoning_effort = Some("no_think".to_string());
        validate_hy4_request(&req).unwrap();
        assert_eq!(
            resolve_hy4_reasoning_effort(&req).as_deref(),
            Some("no_think")
        );

        req.reasoning_effort = Some("bogus".to_string());
        assert!(validate_hy4_request(&req).is_err());
    }

    #[test]
    fn truncate_draft_tree_preserves_valid_prefix_and_branch_flag() {
        let mut tree = Dfly2DraftTree {
            tokens: vec![10, 20, 25, 30],
            parents: vec![-1, 0, 0, 1],
            depths: vec![0, 1, 1, 2],
            node_conf: vec![1.0, 0.7, 0.25, 0.8],
            node_reach: vec![1.0, 0.7, 0.25, 0.56],
            is_branched: true,
            draft_elapsed_ms: 1.0,
        };
        truncate_draft_tree(&mut tree, 3);
        assert_eq!(tree.tokens, vec![10, 20, 25]);
        assert!(tree.is_branched);

        truncate_draft_tree(&mut tree, 2);
        assert_eq!(tree.tokens, vec![10, 20]);
        assert!(!tree.is_branched);
    }

    #[test]
    fn lower_hy4_message_rejects_frame_sequence_and_missing_vision_config() {
        use crate::request::{Content, RawFrame, VisualPart};

        let img_msg = Message::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(VisualPart {
                kind: VisualKind::Image,
                frames: vec![RawFrame {
                    seconds: 0.0,
                    source: VisualSource::Inline(vec![1, 2, 3]),
                }],
            })]),
        );
        let mut prepared = Vec::new();
        assert!(matches!(
            lower_hy4_message(&img_msg, None, &mut prepared),
            Err(GenerationError::Unsupported(_))
        ));

        let seq_msg = Message::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(VisualPart {
                kind: VisualKind::FrameSequence,
                frames: vec![RawFrame {
                    seconds: 0.0,
                    source: VisualSource::Inline(vec![1, 2, 3]),
                }],
            })]),
        );
        let dummy_vc: Hy4VisionConfig = serde_json::from_str(
            r#"{
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "patch_size": 14,
                "spatial_merge_size": 2,
                "out_hidden_size": 3072,
                "interpolate_mode": "bilinear",
                "rope_2d_theta": 10000.0,
                "perceive_pre_norm": true,
                "min_image_size": 28,
                "max_image_size": 4096
            }"#,
        )
        .unwrap();
        assert!(matches!(
            lower_hy4_message(&seq_msg, Some(&dummy_vc), &mut prepared),
            Err(GenerationError::Unsupported(_))
        ));
    }

    #[derive(Debug)]
    struct FakeHy4Checkpoint(usize);

    impl PrefixCheckpointBytes for FakeHy4Checkpoint {
        fn byte_len(&self) -> usize {
            self.0
        }
    }

    fn test_prefix_cache_config(hot_bytes: u64, admission_total_bytes: u64) -> PrefixCacheConfig {
        PrefixCacheConfig {
            page_size: 4,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            admission_total_bytes,
            admission_session_bytes: admission_total_bytes,
            salt: "test-salt".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        }
    }

    #[test]
    fn prefill_chunk_rows_respects_decode_and_streamed_moe() {
        assert_eq!(
            hy4_prefill_chunk_rows(false, false),
            PREFILL_COLD_BLOCK_ROWS
        );
        assert_eq!(hy4_prefill_chunk_rows(false, true), PREFILL_COLD_BLOCK_ROWS);
        assert_eq!(hy4_prefill_chunk_rows(true, false), PREFILL_BLOCK_ROWS);
        assert_eq!(hy4_prefill_chunk_rows(true, true), PREFILL_COLD_BLOCK_ROWS);
    }

    #[test]
    fn hy4_prefix_cache_supersedes_strict_ancestors_along_single_chain() {
        let cfg = test_prefix_cache_config(1024, 2048);
        let mut cache: Hy4PrefixCache<FakeHy4Checkpoint> =
            Hy4PrefixCache::new(&cfg, "hy4_flash/40", "weights");

        assert!(cache.insert(vec![1, 2, 3], Arc::new(FakeHy4Checkpoint(100))));
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.live_bytes, 100);

        assert!(cache.insert(vec![1, 2, 3, 4, 5], Arc::new(FakeHy4Checkpoint(150))));
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.live_bytes, 150);

        assert!(cache.insert(vec![1, 2, 3, 4, 5, 6, 7], Arc::new(FakeHy4Checkpoint(220))));
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.live_bytes, 220);

        let (matched_len, ckpt) = cache
            .match_longest(&[1, 2, 3, 4, 5, 6, 7, 8])
            .expect("latest ancestor must hit");
        assert_eq!(matched_len, 7);
        assert_eq!(ckpt.byte_len(), 220);
    }

    #[test]
    fn hy4_prefix_cache_keeps_divergent_sessions_coexisting() {
        let cfg = test_prefix_cache_config(1024, 2048);
        let mut cache: Hy4PrefixCache<FakeHy4Checkpoint> =
            Hy4PrefixCache::new(&cfg, "hy4_flash/40", "weights");

        assert!(cache.insert(vec![1, 2, 3, 4], Arc::new(FakeHy4Checkpoint(300))));
        assert!(cache.insert(vec![1, 2, 9, 10], Arc::new(FakeHy4Checkpoint(320))));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.live_bytes, 620);

        let (len_a, _) = cache
            .match_longest(&[1, 2, 3, 4, 5])
            .expect("session A must hit");
        assert_eq!(len_a, 4);

        let (len_b, _) = cache
            .match_longest(&[1, 2, 9, 10, 11])
            .expect("session B must hit");
        assert_eq!(len_b, 4);

        // Inserting a strict prefix after a longer child must not evict the child.
        assert!(cache.insert(vec![1, 2], Arc::new(FakeHy4Checkpoint(80))));
        assert_eq!(cache.entries.len(), 3);
        assert_eq!(cache.live_bytes, 700);
    }

    #[test]
    fn hy4_prefix_cache_respects_configured_and_fallback_budgets() {
        let unconfigured = test_prefix_cache_config(0, u64::MAX);
        assert_eq!(
            resolve_hy4_prefix_budget_bytes(&unconfigured, None),
            MAX_HY4_PREFIX_CACHE_BYTES
        );

        let six_gib = 6usize * 1024 * 1024 * 1024;
        let twelve_gib = 12usize * 1024 * 1024 * 1024;
        let configured = test_prefix_cache_config(six_gib as u64, twelve_gib as u64);
        assert_eq!(
            resolve_hy4_prefix_budget_bytes(&configured, Some(twelve_gib)),
            six_gib
        );
        assert_eq!(
            resolve_hy4_prefix_budget_bytes(&configured, Some(MAX_HY4_PREFIX_CACHE_BYTES)),
            MAX_HY4_PREFIX_CACHE_BYTES
        );
    }
}
