//! Resident execution thread implementation for Mistral 5 (`mistral_large5`).
//!
//! Owns the uploaded [`MistralLarge5Model`], continuous-batching lanes (`1..=8`),
//! EWMA chunked prefill, lazy 30-layer Pixtral vision (`0 B` UMA for text-only
//! traffic), chunked UMA + content-addressed SSD [`ColdTier`] prefix cache
//! (strictly `< ColdTier::DEFAULT_QUEUE_BYTES` per record even at 128K–1M
//! context), `ExpertHotsetTracker` v2 over the 28 trunk MoE layers, and unified
//! dual-speculator decoding (DFlash2 `block_readout` + Native 3-token MoE-MTP +
//! `LookupIndex` fallback).

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use blocks::gguf_tokenizer::EncodeOptions as GgufEncodeOptions;
use cache::cold::{
    crc32c, ColdConfig, ColdError, ColdEvent, ColdRestore, ColdTier, EvictionPolicy,
    NamespaceDigest, RestorePoint, DEFAULT_QUEUE_BYTES,
};
use cache::page::{Page, PageRef};
use cache::Namespace;
use dflash2::config::DflashTapMode;
use dflash2::{
    required_dflash2_kernels, Drafter, DrafterContext, DrafterContextSnapshot, DrafterGeometry,
    DrafterScratch, MetalVocabHead, MetalVocabularyRef, TargetVocabulary,
    STANDALONE_DRAFTER_KERNELS,
};
use metal::dflash::WalkGate;
use metal::kv_pool::{KvFormat, KvPagePool, KvPoolLayout, DEFAULT_KV_PAGE_SIZE};
use metal::nn::gdp::MAX_GDP_TREE_NODES;
use metal::nn::{Buffer, Device, EmbedWeight, GpuError, HardwareTier, LinearScratch};
use mistral_large5::chat::{
    normalize_reasoning_effort, ChatContent, ChatMessage, ChatRole, ChatToolCall,
    ContentPart as MistralContentPart, MistralLarge5ChatTemplate, ReasoningEffort, RenderOptions,
};
use mistral_large5::config::{
    is_mistral_large5_dir, is_mistral_large5_gguf_path, MistralLarge5Config, MODEL_TYPE,
    NEMOCHONK_GGUF_ARCHITECTURE,
};
use mistral_large5::model::{
    compute_cold_prefill_chunk_tokens, compute_conserved_uma_reserves,
    compute_contended_prefill_min_rows, BatchedLogitMode, LogitMode, MistralDecodeLaneSlice,
    MistralLarge5GgmlVocabWeight, MistralLarge5GpuTapTarget, MistralLarge5Model,
    MistralLarge5ModelError, MistralLarge5RuntimeOptions, MistralLarge5SessionSnapshot,
    MistralLarge5SessionState, VisionInjection, MAX_PREFIX_GDP_CHECKPOINTS_RESERVE,
};
use mistral_large5::vision::{
    pixtral_merged_token_layout, PixtralImageInput, PixtralPreparedImage,
};
use mistral_large5::weights::{
    ggml_type_to_weight_format, MistralLarge5GgufTokenizer, MistralLarge5GgufWeights,
};
use qwen3_5::tokenizer::Tokenizer;
use serde_json::Value as JsonValue;
use spec::gate::{DeviceReport, GateBytes, MemoryGate, SPEC_FORCE_ENV};
use spec::lookup::LookupIndex;
use vision::decode::decode_to_rgb;

use crate::config::{EngineConfig, EngineOpenOptions, SpeculativeConfig};
use crate::engine::{ContinuousIntake, Job, PrefixAffinity, Resident};
use crate::error::{invalid, EngineError, GenerationError};
use crate::expert_hotset::{
    init_hotset_tracker_and_prewarm, load_startup_hotset_profile, maybe_save_hotset,
    ExpertHotsetTracker,
};
use crate::info::EngineInfo;
use crate::memory_guard::{MemoryGuard, MemoryPressureSource};
use crate::prefix_cache::{
    cold_record_namespace, cold_refusal_is_ordinary, cold_unix_ms, ColdCacheConfig,
    ColdCheckpointFingerprint, PrefixCacheConfig, COLD_ADOPT_POLL_INTERVAL,
};
use crate::request::{
    ContentPart, GenerationRequest, Message, Role, ToolChoice, VisualKind, VisualSource,
    REASONING_EFFORTS,
};
use crate::sampling::{
    resolve_sampling_seed, SamplingOverrides, SamplingParams, SamplingResolution,
    SUFFIX_REPETITION_ALL,
};
use crate::scheduler_policy::{plan_contended_prefill_chunk_rows, PrefillLatencyTracker};
use crate::speculative::{spec_max_lanes_with_default, DEFAULT_SPEC_MAX_LANES};
use crate::startup_log::{
    detect_weight_format, drafter_label, DeviceSummary, ExpertResidencySummary, ModelSummary,
    ModelTopology, PrecisionSummary, PrefillAccelerationSummary, PrefixCacheSummary,
    SpeculativeSummary, StartupEntryLog,
};
use crate::stream::{FinishReason, Outcome};
use crate::thinking::{ThinkingBoundary, ThinkingBudgetState};

const TOKENIZER_FILE: &str = "tokenizer.json";
const TOK_THINK_OPEN: &str = "[THINK]";
const TOK_THINK_CLOSE: &str = "[/THINK]";
const TOK_INST_CLOSE: &str = "[/INST]";
const TOK_EOS: &str = "</s>";

/// Mistral 5 native `reasoning_effort` tokens admitted alongside [`REASONING_EFFORTS`].
const MISTRAL_EXTRA_EFFORTS: &[&str] = &["none", "minimal", "low", "high", "max"];

/// Maximum time to drain pending SSD Cold Tier writes during clean shutdown.
const COLD_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum bytes stored inside a single content-addressed `.ml5c` blob chunk (`4 MiB`),
/// keeping every disk chunk (KV, DSA, GDP+meta, MTP, drafter) and every `ColdTier`
/// manifest record strictly well below `ColdTier::DEFAULT_QUEUE_BYTES` (`64 MiB`) even
/// on 119B 32-layer GDP states (`~96 MiB`) and 128K–1M contexts.
const MAX_COLD_BLOB_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Upper bound on consecutive pages coalesced into one `.ml5c` superchunk (`<= 4 MiB`),
/// reducing 128K-token checkpoints from thousands of small files to ~128–256 files.
const COLD_MAX_PAGES_PER_SUPERCHUNK: usize = 32;

/// Bounded queue depth for the background cold-chunk writer thread.
const COLD_WRITE_QUEUE_CAP: usize = 4;

/// Minimum auto hot prefix cache budget (`64 MiB`) before clamping to `uma_remaining / 4`.
const MIN_MISTRAL_AUTO_HOT_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Upper safety cap (`16 GiB`) for configured hot prefix cache budget.
const MAX_MISTRAL_HOT_CACHE_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// Fraction of post-weight UMA headroom dedicated to hot prefix caching (`uma_remaining / 4`).
const MISTRAL_UMA_HOT_CACHE_DIVISOR: usize = 4;

/// Maximum intermediate checkpoints planned during one prefill pass.
const MAX_INTERMEDIATE_CHECKPOINTS: usize = 8;

/// Periodic checkpoint stride (tokens) for long single-turn branching prompts.
const PERIODIC_CHECKPOINT_STRIDE_TOKENS: usize = 512;

/// Minimum token gap between planned intermediate checkpoints.
const MIN_CHECKPOINT_GAP_TOKENS: usize = 64;

/// Target contended prefill chunk latency (ms) when decode lanes are active at long KV.
const MISTRAL_CONTENDED_DECODE_GAP_MS: f64 = 120.0;

/// Short-KV contended prefill chunk latency target (ms).
const MISTRAL_CONTENDED_SHORT_GAP_MS: f64 = 240.0;

/// Maximum contended prefill chunk rows when decode lanes are active.
const MISTRAL_CONTENDED_MAX_CHUNK_ROWS: usize = 512;

/// EWMA decay factor (`0.85`) for [`NativeMtpDepthController`] acceptance and timing tracking.
const MTP_EWMA_DECAY: f64 = 0.85;

/// Baseline (`d = 0`) cooldown rounds triggered after a streamed-MoE abort so
/// `MoeLayerCache` re-pins the shifted working set before resuming speculation.
const MTP_ABORT_COOLDOWN_ROUNDS: u8 = 2;

/// Default maximum lookup-only proposals per verification step.
const DEFAULT_LOOKUP_MAX_PROPOSALS: usize = 4;

/// Manifest binary magic and version stored inside `ColdTier` `RestorePoint` pages.
const ML5_COLD_MANIFEST_MAGIC: &[u8; 4] = b"ML5C";
const ML5_COLD_MANIFEST_VERSION: u32 = 1;

/// Detect whether `directory` declares a `mistral_large5` SafeTensors or
/// `nemochonk` GGUF v3 checkpoint.
pub fn is_mistral_large5_directory(directory: &Path) -> bool {
    is_mistral_large5_dir(directory) || is_mistral_large5_gguf_path(directory)
}

enum MistralResidentTokenizer {
    Hf(Box<Tokenizer>),
    Gguf(Box<MistralLarge5GgufTokenizer>),
}

impl MistralResidentTokenizer {
    fn id_of(&self, content: &str) -> Option<u32> {
        match self {
            Self::Hf(tok) => tok.id_of(content),
            Self::Gguf(tok) => tok.token_id(content),
        }
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        match self {
            Self::Hf(tok) => tok.encode(text).map_err(|e| e.to_string()),
            Self::Gguf(tok) => tok
                .encode_with_options(
                    text,
                    GgufEncodeOptions {
                        add_bos: false,
                        add_eos: false,
                        parse_special: true,
                    },
                )
                .map_err(|e| e.to_string()),
        }
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        match self {
            Self::Hf(tok) => tok.decode(tokens).map_err(|e| e.to_string()),
            Self::Gguf(tok) => tok.decode(tokens).map_err(|e| e.to_string()),
        }
    }

    fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, String> {
        match self {
            Self::Hf(tok) => tok.decode_bytes(tokens).map_err(|e| e.to_string()),
            Self::Gguf(tok) => tok
                .inner()
                .decode_bytes(tokens, true)
                .map_err(|e| e.to_string()),
        }
    }
}

fn map_mistral_error(err: MistralLarge5ModelError) -> GenerationError {
    match err {
        MistralLarge5ModelError::Gpu(GpuError::NoCandidates) => GenerationError::NoCandidates,
        MistralLarge5ModelError::Gpu(g) => GenerationError::Device(g.to_string()),
        MistralLarge5ModelError::InvalidInput(msg) => GenerationError::InvalidRequest(msg),
        other => GenerationError::Device(other.to_string()),
    }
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

// ---------------------------------------------------------------------------
// Per-lane CPU sampler state
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CpuSamplerState {
    vocab_size: usize,
    params: sampling::Params,
    banned: BTreeSet<u32>,
    seed: u64,
    step: u64,
    counts: Vec<u32>,
    window: VecDeque<u32>,
}

impl CpuSamplerState {
    fn new(vocab_size: usize, params: SamplingParams, banned: BTreeSet<u32>, seed: u64) -> Self {
        Self {
            vocab_size,
            params: to_sampler_params(params),
            banned,
            seed,
            step: 0,
            counts: vec![0u32; vocab_size],
            window: VecDeque::new(),
        }
    }

    fn is_pure_greedy(&self) -> bool {
        self.params.temperature <= 0.0
            && self.banned.is_empty()
            && (self.params.repetition_penalty - 1.0).abs() < 1e-6
            && self.params.presence_penalty.abs() < 1e-6
            && self.params.frequency_penalty.abs() < 1e-6
    }

    fn push_history(&mut self, token: u32) {
        let limit = self.params.suffix_repetition_length;
        if limit == 0 || token as usize >= self.vocab_size {
            return;
        }
        self.counts[token as usize] = self.counts[token as usize].saturating_add(1);
        self.window.push_back(token);
        if limit != sampling::WHOLE_REQUEST {
            while self.window.len() > limit {
                if let Some(evicted) = self.window.pop_front() {
                    let slot = &mut self.counts[evicted as usize];
                    *slot = slot.saturating_sub(1);
                }
            }
        }
    }

    fn peek_sample(&self, logits: &[f32]) -> Result<u32, GenerationError> {
        let input = sampling::reference::Input {
            logits,
            counts: &self.counts,
            banned: &self.banned,
            params: self.params,
            seed: self.seed,
            step: self.step,
        };
        sampling::reference::sample(&input).map_err(
            |sampling::reference::ReferenceError::NoCandidates| GenerationError::NoCandidates,
        )
    }

    fn sample(&mut self, logits: &[f32]) -> Result<u32, GenerationError> {
        let token = self.peek_sample(logits)?;
        self.step = self.step.saturating_add(1);
        self.push_history(token);
        Ok(token)
    }

    fn advance_accepted_greedy(&mut self, token: u32) {
        self.step = self.step.saturating_add(1);
        self.push_history(token);
    }

    /// Coupled lossless speculative verification for stochastic or penalized lanes.
    ///
    /// Draws from the exact target distribution using the same `(seed, step, history)`
    /// state as non-speculative baseline decode: accepts draft `d_i` iff the exact
    /// target draw equals `d_i`, stopping at the first mismatch (emitting the exact
    /// correction draw) or emitting the bonus draw after all drafts accept. Produces
    /// 100% bit-identical token sequences to non-speculative sampling for the same seed.
    fn sample_coupled_verify(
        &mut self,
        all_logits: &[f32],
        vocab: usize,
        drafts: &[u32],
        max_emit: usize,
        thinking_budget: Option<&ThinkingBudgetState>,
    ) -> Result<Vec<u32>, GenerationError> {
        let limit = max_emit.min(drafts.len() + 1).max(1);
        let mut emitted = Vec::with_capacity(limit);
        for i in 0..limit {
            let row = &all_logits[i * vocab..(i + 1) * vocab];
            let tok = self.peek_sample(row)?;
            emitted.push(tok);
            if let Some(tb) = thinking_budget {
                if tb.preview_keep_len(&emitted).max(1) < emitted.len() {
                    emitted.pop();
                    break;
                }
            }
            self.step = self.step.saturating_add(1);
            self.push_history(tok);
            if i < drafts.len() && tok != drafts[i] {
                break;
            }
        }
        Ok(emitted)
    }
}

// ---------------------------------------------------------------------------
// Incremental UTF-8 + Stop-String Text Streamer
// ---------------------------------------------------------------------------

fn utf8_valid_prefix_len(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(err) => {
            if err.error_len().is_none() {
                err.valid_up_to()
            } else {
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

struct MistralTextStreamer {
    raw_bytes: Vec<u8>,
    decoded_cursor: usize,
    pending_text: String,
    stops: Vec<String>,
}

impl MistralTextStreamer {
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

// ---------------------------------------------------------------------------
// Geometry & Budget Helpers
// ---------------------------------------------------------------------------

/// Exact byte size of one full-context `mistral_large5` prefix checkpoint
/// (`8` MQA KV layers + `8` DSA FP16 indexer caches + `32` GDP recurrent/conv
/// states + optional native MTP 9th MQA/DSA layer + optional DFlash2 drafter KV).
pub(crate) fn drafter_checkpoint_kv_bytes(g: &DrafterGeometry, max_context: usize) -> usize {
    let row_bytes = g.attention.kv_dim.saturating_mul(size_of::<u16>());
    let mut total = 0usize;
    for layer_idx in 0..g.layers {
        let rows = if g.layer_is_full_attention(layer_idx) {
            max_context.max(g.sliding_window)
        } else {
            g.sliding_window.min(max_context.max(1))
        };
        total = total.saturating_add(2usize.saturating_mul(rows).saturating_mul(row_bytes));
    }
    total
}

fn mistral_large5_full_context_checkpoint_bytes(
    cfg: &MistralLarge5Config,
    max_context: usize,
    kv_format: KvFormat,
    include_mtp: bool,
    drafter_geo: Option<&DrafterGeometry>,
) -> usize {
    let tc = &cfg.text_config;
    let full_layers = tc.full_attention_layer_count();
    let per_head = kv_format.bytes_per_token_per_head(tc.head_dim);
    let mqa_kv_per_tok = full_layers
        .saturating_mul(tc.num_key_value_heads)
        .saturating_mul(per_head);
    let dsa_per_tok = tc.dsa_indexer_bytes_per_token();
    let trunk_kv_and_dsa = max_context.saturating_mul(mqa_kv_per_tok.saturating_add(dsa_per_tok));
    let gdp_bytes = tc.total_gdp_state_bytes();

    let mtp_bytes = if include_mtp {
        let mtp_kv_per_tok = tc.num_key_value_heads.saturating_mul(per_head);
        let mtp_dsa_per_tok = tc.index_head_dim.saturating_mul(size_of::<u16>());
        max_context.saturating_mul(mtp_kv_per_tok.saturating_add(mtp_dsa_per_tok))
    } else {
        0
    };

    let drafter_bytes = drafter_geo.map_or(0, |g| drafter_checkpoint_kv_bytes(g, max_context));

    trunk_kv_and_dsa
        .saturating_add(gdp_bytes)
        .saturating_add(mtp_bytes)
        .saturating_add(drafter_bytes)
}

fn mistral_large5_auto_hot_budget_bytes(
    single_ckpt_bytes: usize,
    max_concurrency: usize,
    uma_remaining: usize,
) -> usize {
    let geo_target = single_ckpt_bytes
        .saturating_mul(max_concurrency.max(1).saturating_add(1))
        .clamp(
            MIN_MISTRAL_AUTO_HOT_CACHE_BYTES,
            MAX_MISTRAL_HOT_CACHE_BYTES,
        );
    let uma_cap = (uma_remaining / MISTRAL_UMA_HOT_CACHE_DIVISOR).min(MAX_MISTRAL_HOT_CACHE_BYTES);
    if uma_cap == 0 {
        MIN_MISTRAL_AUTO_HOT_CACHE_BYTES
    } else {
        geo_target.min(uma_cap)
    }
}

fn stable_hash64(salt: &str, model_key: &str, weights_key: &str, layout_key: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    salt.hash(&mut hasher);
    model_key.hash(&mut hasher);
    weights_key.hash(&mut hasher);
    layout_key.hash(&mut hasher);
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

/// Content-addressed 128-bit chunk identifier (two independent keyed CRC32C/FNV-1a hashes).
fn content_chunk_id(kind_tag: u8, bytes: &[u8]) -> [u64; 2] {
    let crc = u64::from(crc32c(bytes));
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325 ^ u64::from(kind_tag);
    let mut h1: u64 =
        0x1000_0000_01b3_u64.wrapping_mul(u64::from(kind_tag) + 1) ^ (bytes.len() as u64);
    for (idx, chunk) in bytes.chunks(8).enumerate() {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let v = u64::from_le_bytes(word);
        h0 = (h0 ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        h1 = h1.rotate_left(13) ^ v.wrapping_mul(0x9e37_79b9_7f4a_7c15 ^ (idx as u64));
    }
    [h0 ^ (crc << 32), h1 ^ crc]
}

fn mistral_layout_tag(
    cfg: &MistralLarge5Config,
    kv_format: KvFormat,
    page_size: usize,
    has_mtp: bool,
    drafter_tag: &str,
    is_gguf: bool,
    vision_enabled: bool,
) -> String {
    let tc = &cfg.text_config;
    let base = format!(
        "kv={kv_format}/ckpt=ml5c1/layers={}/lin={}/full={}/kvh={}/hd={}/idxhd={}/mtp={}/draft={drafter_tag}/page={}",
        tc.num_hidden_layers,
        tc.linear_layer_count(),
        tc.full_attention_layer_count(),
        tc.num_key_value_heads,
        tc.head_dim,
        tc.index_head_dim,
        u8::from(has_mtp),
        page_size.max(1),
    );
    if is_gguf {
        format!(
            "{base}/fmt=gguf/mmproj={}",
            if vision_enabled { "on" } else { "off" }
        )
    } else {
        base
    }
}

// ---------------------------------------------------------------------------
// Content-Addressed SSD Page-Chunk Store (guarantees every record << 64 MiB)
// ---------------------------------------------------------------------------

struct ChunkStoreState {
    used_bytes: u64,
    access_seq: u64,
    entries: HashMap<[u64; 2], (u64, u64)>,
}

/// Content-addressed SSD store for per-page KV, DSA, MTP, and drafter chunks.
///
/// Every chunk file carries a 4-byte LE CRC32C header followed by raw chunk bytes,
/// is written atomically via `.tmp` + `rename` with `F_NOCACHE`, and is verified
/// on read (failing open cleanly on truncation or CRC32C mismatch).
struct MistralLarge5ColdChunkStore {
    dir: PathBuf,
    quota_bytes: u64,
    state: Mutex<ChunkStoreState>,
    tmp_seq: AtomicU64,
    dirty_dir: AtomicBool,
}

impl MistralLarge5ColdChunkStore {
    fn open(dir: PathBuf, quota_bytes: u64) -> Result<Self, String> {
        fs::create_dir_all(&dir)
            .map_err(|err| format!("create cold chunk dir {}: {err}", dir.display()))?;
        let mut entries = HashMap::new();
        let mut used_bytes = 0u64;
        let mut access_seq = 0u64;
        if let Ok(read_dir) = fs::read_dir(&dir) {
            for entry in read_dir.flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if let Some(id) = Self::parse_filename(name) {
                    if let Ok(meta) = entry.metadata() {
                        if meta.is_file() {
                            let len = meta.len();
                            access_seq = access_seq.saturating_add(1);
                            used_bytes = used_bytes.saturating_add(len);
                            entries.insert(id, (len, access_seq));
                        }
                    }
                } else if name.contains(".tmp.") {
                    let _ = fs::remove_file(&path);
                }
            }
        }
        Ok(Self {
            dir,
            quota_bytes,
            state: Mutex::new(ChunkStoreState {
                used_bytes,
                access_seq,
                entries,
            }),
            tmp_seq: AtomicU64::new(1),
            dirty_dir: AtomicBool::new(false),
        })
    }

    fn filename(id: [u64; 2]) -> String {
        format!("{:016x}{:016x}.ml5c", id[0], id[1])
    }

    fn parse_filename(name: &str) -> Option<[u64; 2]> {
        let hex = name.strip_suffix(".ml5c")?;
        if hex.len() != 32 {
            return None;
        }
        let h0 = u64::from_str_radix(&hex[0..16], 16).ok()?;
        let h1 = u64::from_str_radix(&hex[16..32], 16).ok()?;
        Some([h0, h1])
    }

    fn chunk_path(&self, id: [u64; 2]) -> PathBuf {
        self.dir.join(Self::filename(id))
    }

    fn sync_dir(&self) {
        self.dirty_dir.store(false, Ordering::Release);
        if let Ok(dir) = File::open(&self.dir) {
            let _ = dir.sync_data();
        }
    }

    fn flush_pending_dir_sync(&self) {
        if self.dirty_dir.load(Ordering::Acquire) {
            self.sync_dir();
        }
    }

    fn ensure_persisted(
        &self,
        id: [u64; 2],
        payload: &[u8],
        protected: &HashSet<[u64; 2]>,
    ) -> Result<(), String> {
        let path = self.chunk_path(id);
        {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let next_seq = guard.access_seq.saturating_add(1);
            if let Some(entry) = guard.entries.get_mut(&id) {
                if path.exists() {
                    entry.1 = next_seq;
                    guard.access_seq = next_seq;
                    return Ok(());
                }
                let old_bytes = entry.0;
                guard.entries.remove(&id);
                guard.used_bytes = guard.used_bytes.saturating_sub(old_bytes);
            }
        }

        let checksum = crc32c(payload);
        let file_bytes = (4 + payload.len()) as u64;
        if file_bytes > self.quota_bytes {
            return Err(format!(
                "single chunk ({file_bytes} B) exceeds cold chunk quota ({} B)",
                self.quota_bytes
            ));
        }

        let victims: Vec<[u64; 2]> = {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let mut to_remove = Vec::new();
            if guard.used_bytes.saturating_add(file_bytes) > self.quota_bytes {
                let mut cands: Vec<([u64; 2], u64, u64)> = guard
                    .entries
                    .iter()
                    .filter(|(cid, _)| !protected.contains(*cid))
                    .map(|(&cid, &(sz, seq))| (cid, sz, seq))
                    .collect();
                cands.sort_unstable_by_key(|&(_, _, seq)| seq);
                for (cid, sz, _) in cands {
                    if guard.used_bytes.saturating_add(file_bytes) <= self.quota_bytes {
                        break;
                    }
                    guard.entries.remove(&cid);
                    guard.used_bytes = guard.used_bytes.saturating_sub(sz);
                    to_remove.push(cid);
                }
                if guard.used_bytes.saturating_add(file_bytes) > self.quota_bytes {
                    return Err("cold chunk store quota exhausted by protected chunks".to_string());
                }
            }
            to_remove
        };
        for cid in victims {
            let _ = fs::remove_file(self.chunk_path(cid));
        }

        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.dir.join(format!(
            "{:016x}{:016x}.ml5c.tmp.{}.{seq}",
            id[0],
            id[1],
            std::process::id()
        ));
        let write_res = (|| -> Result<(), String> {
            let mut f = File::create(&tmp_path)
                .map_err(|err| format!("create temp chunk {}: {err}", tmp_path.display()))?;
            metal::io::configure_cold_file_nocache(&f);
            f.write_all(&checksum.to_le_bytes())
                .map_err(|err| format!("write chunk crc: {err}"))?;
            f.write_all(payload)
                .map_err(|err| format!("write chunk payload: {err}"))?;
            drop(f);
            fs::rename(&tmp_path, &path)
                .map_err(|err| format!("publish chunk {}: {err}", path.display()))?;
            self.dirty_dir.store(true, Ordering::Release);
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let next_seq = guard.access_seq.saturating_add(1);
        guard.access_seq = next_seq;
        if let Some((old_sz, _)) = guard.entries.insert(id, (file_bytes, next_seq)) {
            guard.used_bytes = guard.used_bytes.saturating_sub(old_sz);
        }
        guard.used_bytes = guard.used_bytes.saturating_add(file_bytes);
        Ok(())
    }

    fn load_chunk(&self, id: [u64; 2]) -> Result<Vec<u8>, String> {
        let path = self.chunk_path(id);
        let raw = fs::read(&path)
            .map_err(|err| format!("missing/unreadable chunk {}: {err}", path.display()))?;
        if raw.len() < 4 {
            return Err(format!("truncated chunk {}", path.display()));
        }
        let stored_crc = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let payload = &raw[4..];
        let actual_crc = crc32c(payload);
        if stored_crc != actual_crc {
            return Err(format!(
                "CRC32C mismatch in chunk {} (stored={stored_crc:#010x}, actual={actual_crc:#010x})",
                path.display()
            ));
        }
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let next_seq = guard.access_seq.saturating_add(1);
        guard.access_seq = next_seq;
        if let Some(entry) = guard.entries.get_mut(&id) {
            entry.1 = next_seq;
        }
        Ok(payload.to_vec())
    }
}

impl Drop for MistralLarge5ColdChunkStore {
    fn drop(&mut self) {
        self.flush_pending_dir_sync();
    }
}

// ---------------------------------------------------------------------------
// Chunked UMA + SSD Cold Tier Prefix Cache
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct MistralLarge5CachedEntry {
    namespace_hash: u64,
    tokens: Vec<u32>,
    position: usize,
    meta_and_gdp: Arc<Vec<u8>>,
    kv_pages: Vec<Arc<Vec<u8>>>,
    dsa_chunks: Vec<Arc<Vec<u8>>>,
    mtp_kv_pages: Vec<Arc<Vec<u8>>>,
    mtp_dsa_chunks: Vec<Arc<Vec<u8>>>,
    drafter_bytes: Option<Arc<Vec<u8>>>,
    byte_len: usize,
    is_turn_boundary: bool,
    last_used_at: Instant,
}

impl MistralLarge5CachedEntry {
    #[allow(clippy::too_many_arguments)]
    fn from_snapshot(
        namespace_hash: u64,
        tokens: Vec<u32>,
        snap: &MistralLarge5SessionSnapshot,
        drafter_snap: Option<&DrafterContextSnapshot>,
        base: Option<&MistralLarge5CachedEntry>,
        page_size: usize,
        index_head_dim: usize,
        is_turn_boundary: bool,
        now: Instant,
    ) -> Result<Self, MistralLarge5ModelError> {
        let usable_base = base.filter(|b| {
            b.namespace_hash == namespace_hash
                && tokens.len() >= b.tokens.len()
                && tokens[..b.tokens.len()] == b.tokens[..]
        });
        let meta_and_gdp = Arc::new(snap.meta_and_gdp_to_bytes());
        let needed_pages = snap.position.div_ceil(page_size);
        let shared_trunk_pages = usable_base.map_or(0, |b| {
            (b.position / page_size)
                .min(needed_pages)
                .min(b.kv_pages.len())
                .min(b.dsa_chunks.len())
        });
        let mut kv_pages = Vec::with_capacity(needed_pages);
        let mut dsa_chunks = Vec::with_capacity(needed_pages);
        if let Some(b) = usable_base {
            for p in 0..shared_trunk_pages {
                kv_pages.push(Arc::clone(&b.kv_pages[p]));
                dsa_chunks.push(Arc::clone(&b.dsa_chunks[p]));
            }
        }
        for p in shared_trunk_pages..needed_pages {
            let page = snap.kv_pages.get(p).ok_or_else(|| {
                MistralLarge5ModelError::InvalidInput(format!(
                    "snapshot missing trunk KV page {p}/{needed_pages}"
                ))
            })?;
            kv_pages.push(Arc::new(page.as_bytes().to_vec()));
            dsa_chunks.push(Arc::new(snap.dsa_page_chunk_bytes(
                p,
                page_size,
                index_head_dim,
            )?));
        }

        let mut mtp_kv_pages = Vec::new();
        let mut mtp_dsa_chunks = Vec::new();
        if let Some(ms) = &snap.mtp {
            let m_pages = ms.committed_pos.div_ceil(page_size);
            // Share strictly completed MTP pages (`< len - 1`) because the tail
            // MTP page of `base` can be partially populated and extended later.
            let shared_mtp_kv =
                usable_base.map_or(0, |b| b.mtp_kv_pages.len().saturating_sub(1).min(m_pages));
            mtp_kv_pages.reserve(m_pages);
            if let Some(b) = usable_base {
                for page in b.mtp_kv_pages.iter().take(shared_mtp_kv) {
                    mtp_kv_pages.push(Arc::clone(page));
                }
            }
            for p in shared_mtp_kv..m_pages {
                if let Some(page) = ms.kv_pages.get(p) {
                    mtp_kv_pages.push(Arc::new(page.as_bytes().to_vec()));
                }
            }
            if !ms.dsa_k_cache_bytes.is_empty() {
                let shared_mtp_dsa = usable_base
                    .map_or(0, |b| b.mtp_dsa_chunks.len().saturating_sub(1).min(m_pages));
                mtp_dsa_chunks.reserve(m_pages);
                if let Some(b) = usable_base {
                    for chunk in b.mtp_dsa_chunks.iter().take(shared_mtp_dsa) {
                        mtp_dsa_chunks.push(Arc::clone(chunk));
                    }
                }
                for p in shared_mtp_dsa..m_pages {
                    mtp_dsa_chunks.push(Arc::new(snap.mtp_dsa_page_chunk_bytes(
                        p,
                        page_size,
                        index_head_dim,
                    )?));
                }
            }
        }

        let drafter_bytes = drafter_snap.map(|d| Arc::new(d.to_bytes()));
        let byte_len = meta_and_gdp.len()
            + kv_pages.iter().map(|v| v.len()).sum::<usize>()
            + dsa_chunks.iter().map(|v| v.len()).sum::<usize>()
            + mtp_kv_pages.iter().map(|v| v.len()).sum::<usize>()
            + mtp_dsa_chunks.iter().map(|v| v.len()).sum::<usize>()
            + drafter_bytes.as_ref().map_or(0, |v| v.len());

        Ok(Self {
            namespace_hash,
            tokens,
            position: snap.position,
            meta_and_gdp,
            kv_pages,
            dsa_chunks,
            mtp_kv_pages,
            mtp_dsa_chunks,
            drafter_bytes,
            byte_len,
            is_turn_boundary,
            last_used_at: now,
        })
    }

    fn non_shared_byte_len(&self) -> usize {
        self.meta_and_gdp
            .len()
            .saturating_add(self.drafter_bytes.as_ref().map_or(0, |v| v.len()))
    }

    fn shared_chunks(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.kv_pages
            .iter()
            .chain(self.dsa_chunks.iter())
            .chain(self.mtp_kv_pages.iter())
            .chain(self.mtp_dsa_chunks.iter())
            .map(|chunk| (Arc::as_ptr(chunk) as usize, chunk.len()))
    }

    fn reconstruct_snapshot(
        &self,
        kv_pool: &Arc<KvPagePool>,
        mtp_staging_pool: Option<&Arc<KvPagePool>>,
        page_size: usize,
        index_head_dim: usize,
    ) -> Result<(MistralLarge5SessionSnapshot, Option<DrafterContextSnapshot>), String> {
        let mut kv_pages = Vec::with_capacity(self.kv_pages.len());
        for raw in &self.kv_pages {
            let page = Arc::new(kv_pool.allocate().map_err(|e| e.to_string())?);
            page.write_bytes(raw).map_err(|e| e.to_string())?;
            kv_pages.push(page);
        }
        let mut mtp_kv_pages = Vec::with_capacity(self.mtp_kv_pages.len());
        if !self.mtp_kv_pages.is_empty() {
            let pool = mtp_staging_pool.ok_or_else(|| {
                "cached entry carries MTP KV pages but MTP staging pool is absent".to_string()
            })?;
            for raw in &self.mtp_kv_pages {
                let page = Arc::new(pool.allocate().map_err(|e| e.to_string())?);
                page.write_bytes(raw).map_err(|e| e.to_string())?;
                mtp_kv_pages.push(page);
            }
        }
        let dsa_vecs: Vec<Vec<u8>> = self.dsa_chunks.iter().map(|a| (**a).clone()).collect();
        let mtp_dsa_vecs: Vec<Vec<u8>> =
            self.mtp_dsa_chunks.iter().map(|a| (**a).clone()).collect();
        let snap = MistralLarge5SessionSnapshot::from_meta_and_page_chunks(
            &self.meta_and_gdp,
            kv_pages,
            &dsa_vecs,
            mtp_kv_pages,
            &mtp_dsa_vecs,
            page_size,
            index_head_dim,
        )
        .map_err(|e| e.to_string())?;

        let drafter = match &self.drafter_bytes {
            None => None,
            Some(bytes) => Some(
                DrafterContextSnapshot::from_bytes(bytes)
                    .map_err(|e| format!("corrupt cached drafter snapshot: {e}"))?,
            ),
        };
        Ok((snap, drafter))
    }
}

struct ColdManifestPayload {
    position: usize,
    kv_page_bytes: u32,
    kv_page_count: u32,
    dsa_page_bytes: u32,
    dsa_page_count: u32,
    mtp_kv_page_bytes: u32,
    mtp_kv_page_count: u32,
    mtp_dsa_page_bytes: u32,
    mtp_dsa_page_count: u32,
    meta_chunk_ids: Vec<[u64; 2]>,
    kv_chunk_ids: Vec<[u64; 2]>,
    dsa_chunk_ids: Vec<[u64; 2]>,
    mtp_kv_chunk_ids: Vec<[u64; 2]>,
    mtp_dsa_chunk_ids: Vec<[u64; 2]>,
    drafter_chunk_ids: Vec<[u64; 2]>,
}

impl ColdManifestPayload {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            96 + 16
                * (self.meta_chunk_ids.len()
                    + self.kv_chunk_ids.len()
                    + self.dsa_chunk_ids.len()
                    + self.mtp_kv_chunk_ids.len()
                    + self.mtp_dsa_chunk_ids.len()
                    + self.drafter_chunk_ids.len()),
        );
        out.extend_from_slice(ML5_COLD_MANIFEST_MAGIC);
        out.extend_from_slice(&ML5_COLD_MANIFEST_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.position as u64).to_le_bytes());
        out.extend_from_slice(&self.kv_page_bytes.to_le_bytes());
        out.extend_from_slice(&self.kv_page_count.to_le_bytes());
        out.extend_from_slice(&self.dsa_page_bytes.to_le_bytes());
        out.extend_from_slice(&self.dsa_page_count.to_le_bytes());
        out.extend_from_slice(&self.mtp_kv_page_bytes.to_le_bytes());
        out.extend_from_slice(&self.mtp_kv_page_count.to_le_bytes());
        out.extend_from_slice(&self.mtp_dsa_page_bytes.to_le_bytes());
        out.extend_from_slice(&self.mtp_dsa_page_count.to_le_bytes());

        let write_ids = |dst: &mut Vec<u8>, ids: &[[u64; 2]]| {
            dst.extend_from_slice(&(ids.len() as u32).to_le_bytes());
            for id in ids {
                dst.extend_from_slice(&id[0].to_le_bytes());
                dst.extend_from_slice(&id[1].to_le_bytes());
            }
        };
        write_ids(&mut out, &self.meta_chunk_ids);
        write_ids(&mut out, &self.kv_chunk_ids);
        write_ids(&mut out, &self.dsa_chunk_ids);
        write_ids(&mut out, &self.mtp_kv_chunk_ids);
        write_ids(&mut out, &self.mtp_dsa_chunk_ids);
        write_ids(&mut out, &self.drafter_chunk_ids);
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut cursor = 0usize;
        let take = |c: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = c
                .checked_add(n)
                .ok_or_else(|| "manifest overflow".to_string())?;
            if end > bytes.len() {
                return Err(format!("truncated ML5C manifest at offset {c}"));
            }
            let s = &bytes[*c..end];
            *c = end;
            Ok(s)
        };
        if take(&mut cursor, 4)? != ML5_COLD_MANIFEST_MAGIC {
            return Err("invalid ML5C manifest magic".to_string());
        }
        let ver = u32::from_le_bytes(take(&mut cursor, 4)?.try_into().unwrap());
        if ver != ML5_COLD_MANIFEST_VERSION {
            return Err(format!("unsupported ML5C manifest version {ver}"));
        }
        let position = usize::try_from(u64::from_le_bytes(
            take(&mut cursor, 8)?.try_into().unwrap(),
        ))
        .map_err(|_| "manifest position overflow".to_string())?;
        let read_u32 = |c: &mut usize| -> Result<u32, String> {
            Ok(u32::from_le_bytes(take(c, 4)?.try_into().unwrap()))
        };
        let kv_page_bytes = read_u32(&mut cursor)?;
        let kv_page_count = read_u32(&mut cursor)?;
        let dsa_page_bytes = read_u32(&mut cursor)?;
        let dsa_page_count = read_u32(&mut cursor)?;
        let mtp_kv_page_bytes = read_u32(&mut cursor)?;
        let mtp_kv_page_count = read_u32(&mut cursor)?;
        let mtp_dsa_page_bytes = read_u32(&mut cursor)?;
        let mtp_dsa_page_count = read_u32(&mut cursor)?;

        let read_ids = |c: &mut usize| -> Result<Vec<[u64; 2]>, String> {
            let count = read_u32(c)? as usize;
            let mut ids = Vec::with_capacity(count.min(65_536));
            for _ in 0..count {
                let h0 = u64::from_le_bytes(take(c, 8)?.try_into().unwrap());
                let h1 = u64::from_le_bytes(take(c, 8)?.try_into().unwrap());
                ids.push([h0, h1]);
            }
            Ok(ids)
        };
        let meta_chunk_ids = read_ids(&mut cursor)?;
        let kv_chunk_ids = read_ids(&mut cursor)?;
        let dsa_chunk_ids = read_ids(&mut cursor)?;
        let mtp_kv_chunk_ids = read_ids(&mut cursor)?;
        let mtp_dsa_chunk_ids = read_ids(&mut cursor)?;
        let drafter_chunk_ids = read_ids(&mut cursor)?;

        if cursor != bytes.len() {
            return Err(format!(
                "trailing {} unparsed bytes in ML5C manifest",
                bytes.len() - cursor
            ));
        }

        Ok(Self {
            position,
            kv_page_bytes,
            kv_page_count,
            dsa_page_bytes,
            dsa_page_count,
            mtp_kv_page_bytes,
            mtp_kv_page_count,
            mtp_dsa_page_bytes,
            mtp_dsa_page_count,
            meta_chunk_ids,
            kv_chunk_ids,
            dsa_chunk_ids,
            mtp_kv_chunk_ids,
            mtp_dsa_chunk_ids,
            drafter_chunk_ids,
        })
    }
}

fn persist_coalesced_pages(
    store: &MistralLarge5ColdChunkStore,
    kind: u8,
    items: &[Arc<Vec<u8>>],
    protected: &mut HashSet<[u64; 2]>,
) -> Result<(u32, u32, Vec<[u64; 2]>), String> {
    if items.is_empty() {
        return Ok((0, 0, Vec::new()));
    }
    let page_bytes = items[0].len();
    let pages_per_chunk =
        (MAX_COLD_BLOB_CHUNK_BYTES / page_bytes.max(1)).clamp(1, COLD_MAX_PAGES_PER_SUPERCHUNK);
    let mut ids = Vec::with_capacity(items.len().div_ceil(pages_per_chunk));
    let mut buf = Vec::with_capacity(page_bytes.saturating_mul(pages_per_chunk));
    for group in items.chunks(pages_per_chunk) {
        buf.clear();
        for item in group {
            buf.extend_from_slice(item);
        }
        let id = content_chunk_id(kind, &buf);
        protected.insert(id);
        store.ensure_persisted(id, &buf, protected)?;
        ids.push(id);
    }
    Ok((
        u32::try_from(page_bytes).unwrap_or(u32::MAX),
        u32::try_from(items.len()).unwrap_or(u32::MAX),
        ids,
    ))
}

fn load_coalesced_pages(
    store: &MistralLarge5ColdChunkStore,
    ids: &[[u64; 2]],
    item_bytes: u32,
    expected_count: u32,
) -> Result<Vec<Arc<Vec<u8>>>, String> {
    let expected = expected_count as usize;
    if expected == 0 && ids.is_empty() {
        return Ok(Vec::new());
    }
    let step = item_bytes as usize;
    if step == 0 {
        return Err("zero item_bytes in non-empty ML5C manifest section".to_string());
    }
    let mut out = Vec::with_capacity(expected.min(65_536));
    for &id in ids {
        let raw = store.load_chunk(id)?;
        for slice in raw.chunks(step) {
            out.push(Arc::new(slice.to_vec()));
        }
    }
    if out.len() != expected {
        return Err(format!(
            "coalesced chunk item count mismatch (expected {expected}, got {})",
            out.len()
        ));
    }
    Ok(out)
}

fn encode_and_persist_cold_job(
    store: &MistralLarge5ColdChunkStore,
    job: ColdWriteJob,
) -> Option<ColdWriteReady> {
    let entry = &job.entry;
    let mut protected = HashSet::new();
    let mut meta_chunk_ids = Vec::new();
    let mut drafter_chunk_ids = Vec::new();

    let persist_slice = |kind: u8,
                         slice: &[u8],
                         ids: &mut Vec<[u64; 2]>,
                         prot: &mut HashSet<[u64; 2]>|
     -> Result<(), String> {
        let id = content_chunk_id(kind, slice);
        prot.insert(id);
        store.ensure_persisted(id, slice, prot)?;
        ids.push(id);
        Ok(())
    };

    let chunk_res = (|| -> Result<ColdManifestPayload, String> {
        for part in entry.meta_and_gdp.chunks(MAX_COLD_BLOB_CHUNK_BYTES) {
            persist_slice(6, part, &mut meta_chunk_ids, &mut protected)?;
        }
        let (kv_page_bytes, kv_page_count, kv_chunk_ids) =
            persist_coalesced_pages(store, 1, &entry.kv_pages, &mut protected)?;
        let (dsa_page_bytes, dsa_page_count, dsa_chunk_ids) =
            persist_coalesced_pages(store, 2, &entry.dsa_chunks, &mut protected)?;
        let (mtp_kv_page_bytes, mtp_kv_page_count, mtp_kv_chunk_ids) =
            persist_coalesced_pages(store, 3, &entry.mtp_kv_pages, &mut protected)?;
        let (mtp_dsa_page_bytes, mtp_dsa_page_count, mtp_dsa_chunk_ids) =
            persist_coalesced_pages(store, 4, &entry.mtp_dsa_chunks, &mut protected)?;
        if let Some(db) = &entry.drafter_bytes {
            for part in db.chunks(MAX_COLD_BLOB_CHUNK_BYTES) {
                persist_slice(5, part, &mut drafter_chunk_ids, &mut protected)?;
            }
        }
        Ok(ColdManifestPayload {
            position: entry.position,
            kv_page_bytes,
            kv_page_count,
            dsa_page_bytes,
            dsa_page_count,
            mtp_kv_page_bytes,
            mtp_kv_page_count,
            mtp_dsa_page_bytes,
            mtp_dsa_page_count,
            meta_chunk_ids,
            kv_chunk_ids,
            dsa_chunk_ids,
            mtp_kv_chunk_ids,
            mtp_dsa_chunk_ids,
            drafter_chunk_ids,
        })
    })();

    let manifest = match chunk_res {
        Ok(m) => m,
        Err(err) => {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = MODEL_TYPE,
                "cold chunk store declined prefix at depth {}: {err}",
                entry.tokens.len()
            );
            return None;
        }
    };
    store.flush_pending_dir_sync();

    let encoded_manifest = manifest.encode();
    debug_assert!(
        (encoded_manifest.len() as u64) < DEFAULT_QUEUE_BYTES,
        "chunked ML5C manifest ({} bytes) must stay below DEFAULT_QUEUE_BYTES ({DEFAULT_QUEUE_BYTES})",
        encoded_manifest.len()
    );
    let page_count = entry.tokens.len() / job.page_size.max(1);
    let pages = chunk_manifest_into_pages(encoded_manifest, page_count);
    Some(ColdWriteReady {
        record_ns: job.record_ns,
        fingerprint: job.fingerprint,
        tokens: entry.tokens.clone(),
        pages,
    })
}

fn chunk_manifest_into_pages(bytes: Vec<u8>, page_count: usize) -> Vec<PageRef> {
    let count = page_count.max(1);
    if count == 1 {
        return vec![Page::new(0, bytes)];
    }
    let base = bytes.len() / count;
    let rem = bytes.len() % count;
    let mut offset = 0usize;
    let mut pages = Vec::with_capacity(count);
    for idx in 0..count {
        let len = base + usize::from(idx < rem);
        pages.push(Page::new(idx as u64, bytes[offset..offset + len].to_vec()));
        offset += len;
    }
    pages
}

struct ColdWriteJob {
    record_ns: Namespace,
    fingerprint: ColdCheckpointFingerprint,
    page_size: usize,
    entry: Arc<MistralLarge5CachedEntry>,
}

struct ColdWriteReady {
    record_ns: Namespace,
    fingerprint: ColdCheckpointFingerprint,
    tokens: Vec<u32>,
    pages: Vec<PageRef>,
}

struct OutstandingColdAdopt {
    request_id: u64,
    tokens: Vec<u32>,
}

struct MistralColdState {
    tier: ColdTier,
    chunks: Arc<MistralLarge5ColdChunkStore>,
    write_tx: Option<mpsc::SyncSender<ColdWriteJob>>,
    ready_rx: mpsc::Receiver<ColdWriteReady>,
    writer_thread: Option<std::thread::JoinHandle<()>>,
    bg_in_flight: HashSet<ColdCheckpointFingerprint>,
    outstanding_adopt: Option<OutstandingColdAdopt>,
    ready_restore: Option<ColdRestore>,
    in_flight_writes: HashMap<u64, ColdCheckpointFingerprint>,
    persisted: HashSet<ColdCheckpointFingerprint>,
}

/// Bounded LRU UMA hot prefix cache backed by content-addressed chunked SSD [`ColdTier`].
struct MistralLarge5PrefixCache {
    enabled: bool,
    page_size: usize,
    hot_budget_bytes: usize,
    session_admission_bytes: usize,
    ttl: Duration,
    namespace: Namespace,
    namespace_hash: u64,
    live_bytes: usize,
    chunk_refcounts: HashMap<usize, (usize, usize)>,
    entries: VecDeque<Arc<MistralLarge5CachedEntry>>,
    cold: Option<MistralColdState>,
}

impl MistralLarge5PrefixCache {
    fn disabled(page_size: usize) -> Self {
        Self {
            enabled: false,
            page_size: page_size.max(1),
            hot_budget_bytes: 0,
            session_admission_bytes: 0,
            ttl: Duration::from_secs(1),
            namespace: Namespace::new(MODEL_TYPE, "disabled", "disabled"),
            namespace_hash: 0,
            live_bytes: 0,
            chunk_refcounts: HashMap::new(),
            entries: VecDeque::new(),
            cold: None,
        }
    }

    fn account_insert(&mut self, entry: &MistralLarge5CachedEntry) {
        self.live_bytes = self.live_bytes.saturating_add(entry.non_shared_byte_len());
        for (cid, cbytes) in entry.shared_chunks() {
            let slot = self.chunk_refcounts.entry(cid).or_insert((0, cbytes));
            if slot.0 == 0 {
                self.live_bytes = self.live_bytes.saturating_add(cbytes);
            }
            slot.0 += 1;
        }
    }

    fn account_remove(&mut self, entry: &MistralLarge5CachedEntry) {
        self.live_bytes = self.live_bytes.saturating_sub(entry.non_shared_byte_len());
        for (cid, cbytes) in entry.shared_chunks() {
            if let Some((cnt, stored_bytes)) = self.chunk_refcounts.get_mut(&cid) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    let sub = *stored_bytes;
                    self.chunk_refcounts.remove(&cid);
                    self.live_bytes = self.live_bytes.saturating_sub(sub.max(cbytes));
                }
            }
        }
    }

    fn incremental_bytes_for(&self, entry: &MistralLarge5CachedEntry) -> usize {
        let mut inc = entry.non_shared_byte_len();
        let mut seen = HashSet::new();
        for (cid, cbytes) in entry.shared_chunks() {
            if !self.chunk_refcounts.contains_key(&cid) && seen.insert(cid) {
                inc = inc.saturating_add(cbytes);
            }
        }
        inc
    }

    fn deduplicate_prefix_pages(&self, entry: &mut MistralLarge5CachedEntry) {
        let ns = entry.namespace_hash;
        let mut best_idx: Option<usize> = None;
        let mut best_lcp = 0usize;
        for (idx, existing) in self.entries.iter().enumerate() {
            if existing.namespace_hash != ns {
                continue;
            }
            let lcp = existing
                .tokens
                .iter()
                .zip(entry.tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if lcp > best_lcp {
                best_lcp = lcp;
                best_idx = Some(idx);
            }
        }
        let Some(idx) = best_idx else {
            return;
        };
        let existing = &self.entries[idx];
        let full_pages = best_lcp / self.page_size.max(1);
        for p in 0..full_pages
            .min(existing.kv_pages.len())
            .min(entry.kv_pages.len())
        {
            if !Arc::ptr_eq(&existing.kv_pages[p], &entry.kv_pages[p])
                && existing.kv_pages[p].as_slice() == entry.kv_pages[p].as_slice()
            {
                entry.kv_pages[p] = Arc::clone(&existing.kv_pages[p]);
            }
        }
        for p in 0..full_pages
            .min(existing.dsa_chunks.len())
            .min(entry.dsa_chunks.len())
        {
            if !Arc::ptr_eq(&existing.dsa_chunks[p], &entry.dsa_chunks[p])
                && existing.dsa_chunks[p].as_slice() == entry.dsa_chunks[p].as_slice()
            {
                entry.dsa_chunks[p] = Arc::clone(&existing.dsa_chunks[p]);
            }
        }
        for p in 0..full_pages
            .min(existing.mtp_kv_pages.len())
            .min(entry.mtp_kv_pages.len())
        {
            if !Arc::ptr_eq(&existing.mtp_kv_pages[p], &entry.mtp_kv_pages[p])
                && existing.mtp_kv_pages[p].as_slice() == entry.mtp_kv_pages[p].as_slice()
            {
                entry.mtp_kv_pages[p] = Arc::clone(&existing.mtp_kv_pages[p]);
            }
        }
        for p in 0..full_pages
            .min(existing.mtp_dsa_chunks.len())
            .min(entry.mtp_dsa_chunks.len())
        {
            if !Arc::ptr_eq(&existing.mtp_dsa_chunks[p], &entry.mtp_dsa_chunks[p])
                && existing.mtp_dsa_chunks[p].as_slice() == entry.mtp_dsa_chunks[p].as_slice()
            {
                entry.mtp_dsa_chunks[p] = Arc::clone(&existing.mtp_dsa_chunks[p]);
            }
        }
    }

    fn select_eviction_victim(&self, incoming: Option<&MistralLarge5CachedEntry>) -> Option<usize> {
        let is_protected = |e: &MistralLarge5CachedEntry| -> bool {
            incoming.is_some_and(|inc| {
                e.namespace_hash == inc.namespace_hash
                    && e.tokens.len() > inc.tokens.len()
                    && e.tokens.starts_with(&inc.tokens)
            })
        };

        // 1. Prefer oldest non-turn-boundary (intermediate prefill) checkpoint.
        if let Some(idx) = self
            .entries
            .iter()
            .position(|e| !e.is_turn_boundary && !is_protected(e))
        {
            return Some(idx);
        }

        // 2a. First evict oldest superseded ancestor of the *incoming* lineage
        //     itself so one chatty conversation always reclaims its own obsolete
        //     turns before touching any other active conversation's ancestors.
        if let Some(inc) = incoming {
            if let Some(idx) = self.entries.iter().position(|e| {
                !is_protected(e)
                    && inc.namespace_hash == e.namespace_hash
                    && inc.tokens.len() > e.tokens.len()
                    && inc.tokens.starts_with(&e.tokens)
            }) {
                return Some(idx);
            }
        }

        // 2b. Next evict oldest superseded linear ancestor of any other lineage
        //     so no active conversation's leaf is evicted while stale ancestors
        //     still occupy hot RAM.
        if let Some(idx) = self.entries.iter().enumerate().position(|(i, e)| {
            if is_protected(e) {
                return false;
            }
            self.entries.iter().enumerate().any(|(j, other)| {
                j != i
                    && other.namespace_hash == e.namespace_hash
                    && other.tokens.len() > e.tokens.len()
                    && other.tokens.starts_with(&e.tokens)
            })
        }) {
            return Some(idx);
        }

        // 3. Last resort: oldest unprotected leaf (LRU).
        self.entries.iter().position(|e| !is_protected(e))
    }

    #[allow(clippy::too_many_arguments)]
    fn open(
        cfg: &PrefixCacheConfig,
        cold_override: Option<ColdCacheConfig>,
        cold_dir_optional: bool,
        model_key: &str,
        weights_key: &str,
        layout_key: &str,
        auto_hot_budget_bytes: usize,
    ) -> Result<Self, EngineError> {
        if cfg.salt.is_empty() {
            return Err(EngineError::Model(
                "the namespace salt must not be empty".to_string(),
            ));
        }
        let page_size = cfg.page_size.max(1);
        let configured_hot = usize::try_from(cfg.hot_bytes).unwrap_or(usize::MAX);
        let admission_cap = usize::try_from(cfg.admission_total_bytes).unwrap_or(usize::MAX);
        let hot_budget_bytes = if configured_hot == 0 {
            auto_hot_budget_bytes
                .min(admission_cap)
                .min(MAX_MISTRAL_HOT_CACHE_BYTES)
        } else {
            configured_hot
                .min(admission_cap)
                .min(MAX_MISTRAL_HOT_CACHE_BYTES)
        };
        let session_admission_bytes =
            usize::try_from(cfg.admission_session_bytes).unwrap_or(usize::MAX);
        let namespace = Namespace::new(model_key, weights_key, layout_key).with_salt(&cfg.salt);
        let namespace_hash = stable_hash64(&cfg.salt, model_key, weights_key, layout_key);

        let cold = Self::open_cold(
            cfg,
            cold_override,
            cold_dir_optional,
            model_key,
            &namespace,
            page_size,
        )?;

        Ok(Self {
            enabled: true,
            page_size,
            hot_budget_bytes,
            session_admission_bytes,
            ttl: Duration::from_millis(cfg.ttl_ms.max(1)),
            namespace,
            namespace_hash,
            live_bytes: 0,
            chunk_refcounts: HashMap::new(),
            entries: VecDeque::new(),
            cold,
        })
    }

    fn open_cold(
        cfg: &PrefixCacheConfig,
        cold_override: Option<ColdCacheConfig>,
        cold_dir_optional: bool,
        model_key: &str,
        namespace: &Namespace,
        page_size: usize,
    ) -> Result<Option<MistralColdState>, EngineError> {
        let (base_root, disk_quota, optional) = if let Some(c) = cold_override {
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
            (c.root, c.disk_quota, false)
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
                return Ok(None);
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

        let scoped_root = base_root.join(NamespaceDigest::of(namespace).as_hex());
        // Partition `disk_quota` strictly into `(manifest_quota, chunk_quota)` so
        // combined manifests + coalesced `.ml5c` chunks never exceed `disk_quota`
        // (matching `qwen4_resident.rs`), while keeping `queue_bytes = DEFAULT_QUEUE_BYTES`.
        let (manifest_quota, chunk_quota) = if disk_quota >= 2 * 1024 * 1024 {
            let mq = (disk_quota / 8)
                .clamp(1024 * 1024, 1024 * 1024 * 1024)
                .min(disk_quota.saturating_sub(1024 * 1024));
            let cq = disk_quota.saturating_sub(mq).max(1);
            (mq, cq)
        } else {
            let mq = (disk_quota / 2).max(1);
            let cq = disk_quota.saturating_sub(mq).max(1);
            (mq, cq)
        };
        let cold_cfg = ColdConfig::builder()
            .persistent_restore()
            .root(scoped_root.clone())
            .disk_quota(manifest_quota)
            .queue_bytes(DEFAULT_QUEUE_BYTES)
            .page_size(page_size)
            .grid(page_size)
            .write_delay_ms(0)
            .file_prepare(metal::io::configure_cold_file_nocache)
            .build()
            .map_err(|err| {
                EngineError::Model(format!("the cold tier configuration is refused: {err}"))
            })?;

        match ColdTier::open(cold_cfg) {
            Ok(tier) => {
                let chunks = match MistralLarge5ColdChunkStore::open(
                    scoped_root.join("chunks"),
                    chunk_quota,
                ) {
                    Ok(c) => Arc::new(c),
                    Err(err) if optional => {
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = MODEL_TYPE,
                            "default cold prefix chunk store unavailable ({err}); continuing hot-only"
                        );
                        tier.shutdown();
                        return Ok(None);
                    }
                    Err(err) => {
                        tier.shutdown();
                        return Err(EngineError::Model(format!(
                            "the cold tier chunk store refused an operation: {err}"
                        )));
                    }
                };
                crate::prefix_cache::write_cold_scope_metadata(tier.config().root(), model_key);

                let (write_tx, write_rx) = mpsc::sync_channel::<ColdWriteJob>(COLD_WRITE_QUEUE_CAP);
                let (ready_tx, ready_rx) = mpsc::channel::<ColdWriteReady>();
                let worker_chunks = Arc::clone(&chunks);
                let writer_thread = std::thread::Builder::new()
                    .name("genie-ml5-cold-wr".to_string())
                    .spawn(move || {
                        while let Ok(job) = write_rx.recv() {
                            if let Some(ready) = encode_and_persist_cold_job(&worker_chunks, job) {
                                if ready_tx.send(ready).is_err() {
                                    break;
                                }
                            }
                        }
                        worker_chunks.flush_pending_dir_sync();
                    })
                    .ok();

                Ok(Some(MistralColdState {
                    tier,
                    chunks,
                    write_tx: if writer_thread.is_some() {
                        Some(write_tx)
                    } else {
                        None
                    },
                    ready_rx,
                    writer_thread,
                    bg_in_flight: HashSet::new(),
                    outstanding_adopt: None,
                    ready_restore: None,
                    in_flight_writes: HashMap::new(),
                    persisted: HashSet::new(),
                }))
            }
            Err(err) if optional => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = MODEL_TYPE,
                    "default cold prefix cache '{}' unavailable ({err}); continuing with hot tier only",
                    base_root.display()
                );
                Ok(None)
            }
            Err(err) => Err(EngineError::Model(format!(
                "the cold tier refused an operation: {err}"
            ))),
        }
    }

    fn cold_root(&self) -> Option<&Path> {
        self.cold.as_ref().and_then(|s| s.tier.root())
    }

    fn purge_expired(&mut self, now: Instant) {
        let ttl = self.ttl;
        let mut idx = 0usize;
        while idx < self.entries.len() {
            let expired = now.saturating_duration_since(self.entries[idx].last_used_at) > ttl;
            if expired {
                if let Some(evicted) = self.entries.remove(idx) {
                    self.account_remove(&evicted);
                }
            } else {
                idx += 1;
            }
        }
    }

    fn submit_ready_manifest(&mut self, ready: ColdWriteReady, now_ms: u64) {
        let min_tokens = match self.cold.as_ref() {
            Some(s) => s.tier.config().min_tokens(),
            None => return,
        };
        let demand =
            RestorePoint::disk_demand_of(&ready.record_ns, ready.tokens.len(), &ready.pages, None);
        let mut hot_depths: HashMap<NamespaceDigest, usize> = HashMap::new();
        for hot_entry in &self.entries {
            if hot_entry.tokens.len() < min_tokens {
                continue;
            }
            let entry_ns = cold_record_namespace(&self.namespace, &hot_entry.tokens, min_tokens);
            let digest = NamespaceDigest::of(&entry_ns);
            hot_depths
                .entry(digest)
                .and_modify(|max_d| *max_d = (*max_d).max(hot_entry.tokens.len()))
                .or_insert(hot_entry.tokens.len());
        }
        let submit_res = (|| -> Result<(), ColdError> {
            let state = self.cold.as_mut().ok_or(ColdError::Disabled)?;
            let reservation = state.tier.reserve_evicting_with_policy(
                demand,
                EvictionPolicy {
                    prefer_namespace: Some(&ready.record_ns),
                    hot_depths: Some(&hot_depths),
                    allow_cold_only_eviction: false,
                },
            )?;
            let point = RestorePoint::new(
                &ready.record_ns,
                &ready.tokens,
                &ready.pages,
                None,
                self.page_size,
                self.page_size,
            )?;
            let request = state.tier.submit(point, reservation, now_ms)?;
            state.in_flight_writes.insert(request, ready.fingerprint);
            Ok(())
        })();
        if let Err(err) = submit_res {
            if !cold_refusal_is_ordinary(&err) {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = MODEL_TYPE,
                    "cold tier declined prefix: {err}"
                );
            }
        }
    }

    fn drain_ready_cold_writes(&mut self, now_ms: u64) {
        let mut ready_batch = Vec::new();
        if let Some(state) = self.cold.as_mut() {
            while let Ok(ready) = state.ready_rx.try_recv() {
                state.bg_in_flight.remove(&ready.fingerprint);
                ready_batch.push(ready);
            }
        }
        for ready in ready_batch {
            self.submit_ready_manifest(ready, now_ms);
        }
    }

    fn poll_cold(&mut self, now_ms: u64) {
        self.drain_ready_cold_writes(now_ms);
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
                    if state
                        .outstanding_adopt
                        .as_ref()
                        .is_some_and(|p| p.request_id == request)
                    {
                        state.outstanding_adopt = None;
                        state.ready_restore = Some(*restore);
                    }
                }
                ColdEvent::Collected { .. } => {
                    state.persisted.clear();
                }
                ColdEvent::CollectFailed { .. } | ColdEvent::WriteRatePaused { .. } => {}
            }
        }
    }

    fn shutdown_cold(&mut self) {
        // 1. Close background writer channel and wait for all queued chunk writes to finish.
        if let Some(state) = self.cold.as_mut() {
            let _ = state.write_tx.take();
            if let Some(handle) = state.writer_thread.take() {
                let _ = handle.join();
            }
        }
        // 2. Drain any completed manifests produced by the writer thread into `ColdTier`.
        let flush_ms = cold_unix_ms().saturating_add(1);
        self.drain_ready_cold_writes(flush_ms);

        let Some(mut state) = self.cold.take() else {
            return;
        };
        state.chunks.flush_pending_dir_sync();
        let flush_ms = cold_unix_ms()
            .saturating_add(state.tier.config().write_delay_ms())
            .saturating_add(1);
        let deadline = Instant::now() + COLD_SHUTDOWN_TIMEOUT;
        while state.tier.pending_entries() > 0 && Instant::now() < deadline {
            let _ = state.tier.tick(flush_ms);
            if state.tier.pending_entries() == 0 {
                break;
            }
            std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
        }
        let _ = state.tier.tick(flush_ms);
        state.tier.shutdown();
    }

    fn decode_and_promote_cold(
        &mut self,
        ready: ColdRestore,
        expected_record_ns: &Namespace,
        query_tokens: &[u32],
        min_useful_depth: usize,
        now: Instant,
    ) -> Option<(usize, Arc<MistralLarge5CachedEntry>)> {
        if !ready.is_hit() || !ready.is_verified() {
            return None;
        }
        let matched_depth = ready.depth();
        if matched_depth <= min_useful_depth
            || ready.namespace() != expected_record_ns
            || !query_tokens.starts_with(ready.tokens())
        {
            return None;
        }
        let total_bytes: usize = ready.pages().iter().map(|p| p.bytes()).sum();
        let mut raw = Vec::with_capacity(total_bytes);
        for page in ready.pages() {
            raw.extend_from_slice(page.as_bytes());
        }
        let manifest = match ColdManifestPayload::decode(&raw) {
            Ok(m) => m,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = MODEL_TYPE,
                    "ignoring corrupt cold ML5C manifest at depth {matched_depth}: {err}"
                );
                return None;
            }
        };
        if manifest.position != matched_depth {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = MODEL_TYPE,
                "ignoring cold ML5C manifest whose position ({}) disagrees with depth ({matched_depth})",
                manifest.position
            );
            return None;
        }

        let chunks = self.cold.as_ref()?.chunks.as_ref();

        let mut meta_merged = Vec::new();
        for &id in &manifest.meta_chunk_ids {
            match chunks.load_chunk(id) {
                Ok(part) => meta_merged.extend_from_slice(&part),
                Err(err) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = MODEL_TYPE,
                        "failing open on cold meta/GDP chunk at depth {matched_depth}: {err}"
                    );
                    return None;
                }
            }
        }
        if meta_merged.is_empty() {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = MODEL_TYPE,
                "failing open on empty cold meta/GDP chunks at depth {matched_depth}"
            );
            return None;
        }

        let kv_pages = match load_coalesced_pages(
            chunks,
            &manifest.kv_chunk_ids,
            manifest.kv_page_bytes,
            manifest.kv_page_count,
        ) {
            Ok(v) => v,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = MODEL_TYPE,
                    "failing open on cold KV chunk at depth {matched_depth}: {err}"
                );
                return None;
            }
        };
        let dsa_chunks = match load_coalesced_pages(
            chunks,
            &manifest.dsa_chunk_ids,
            manifest.dsa_page_bytes,
            manifest.dsa_page_count,
        ) {
            Ok(v) => v,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = MODEL_TYPE,
                    "failing open on cold DSA chunk at depth {matched_depth}: {err}"
                );
                return None;
            }
        };
        let mtp_kv_pages = match load_coalesced_pages(
            chunks,
            &manifest.mtp_kv_chunk_ids,
            manifest.mtp_kv_page_bytes,
            manifest.mtp_kv_page_count,
        ) {
            Ok(v) => v,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = MODEL_TYPE,
                    "failing open on cold MTP KV chunk at depth {matched_depth}: {err}"
                );
                return None;
            }
        };
        let mtp_dsa_chunks = match load_coalesced_pages(
            chunks,
            &manifest.mtp_dsa_chunk_ids,
            manifest.mtp_dsa_page_bytes,
            manifest.mtp_dsa_page_count,
        ) {
            Ok(v) => v,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = MODEL_TYPE,
                    "failing open on cold MTP DSA chunk at depth {matched_depth}: {err}"
                );
                return None;
            }
        };
        let drafter_bytes = if manifest.drafter_chunk_ids.is_empty() {
            None
        } else {
            let mut merged = Vec::new();
            for &id in &manifest.drafter_chunk_ids {
                match chunks.load_chunk(id) {
                    Ok(part) => merged.extend_from_slice(&part),
                    Err(err) => {
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = MODEL_TYPE,
                            "failing open on cold drafter chunk at depth {matched_depth}: {err}"
                        );
                        return None;
                    }
                }
            }
            if let Err(err) = DrafterContextSnapshot::from_bytes(&merged) {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = MODEL_TYPE,
                    "failing open on corrupt cold drafter snapshot at depth {matched_depth}: {err}"
                );
                return None;
            }
            Some(Arc::new(merged))
        };

        let meta_and_gdp = Arc::new(meta_merged);
        let byte_len = meta_and_gdp.len()
            + kv_pages.iter().map(|v| v.len()).sum::<usize>()
            + dsa_chunks.iter().map(|v| v.len()).sum::<usize>()
            + mtp_kv_pages.iter().map(|v| v.len()).sum::<usize>()
            + mtp_dsa_chunks.iter().map(|v| v.len()).sum::<usize>()
            + drafter_bytes.as_ref().map_or(0, |v| v.len());

        let mut raw_entry = MistralLarge5CachedEntry {
            namespace_hash: self.namespace_hash,
            tokens: ready.tokens().to_vec(),
            position: manifest.position,
            meta_and_gdp,
            kv_pages,
            dsa_chunks,
            mtp_kv_pages,
            mtp_dsa_chunks,
            drafter_bytes,
            byte_len,
            is_turn_boundary: true,
            last_used_at: now,
        };
        self.deduplicate_prefix_pages(&mut raw_entry);
        let entry = Arc::new(raw_entry);
        let _ = self.insert_hot_only(Arc::clone(&entry), now);
        Some((matched_depth, entry))
    }

    fn adopt_from_cold(
        &mut self,
        query_tokens: &[u32],
        min_useful_depth: usize,
        now: Instant,
    ) -> Option<(usize, Arc<MistralLarge5CachedEntry>)> {
        let min_tokens = self.cold.as_ref()?.tier.config().min_tokens();
        let cold_ns = cold_record_namespace(&self.namespace, query_tokens, min_tokens);
        let cold_digest = NamespaceDigest::of(&cold_ns);
        let query_len = (query_tokens.len() / self.page_size) * self.page_size;

        // If a background write for this namespace is still in flight on the writer thread
        // or ColdTier queue, wait briefly so an immediate evict -> cold-restore sees it cleanly.
        let has_matching_bg_or_pending = |s: &MistralColdState| -> bool {
            s.bg_in_flight.iter().any(|fp| fp.digest == cold_digest)
                || s.in_flight_writes
                    .values()
                    .any(|fp| fp.digest == cold_digest)
        };
        if self.cold.as_ref().is_some_and(has_matching_bg_or_pending) {
            let drain_deadline = Instant::now() + cache::cold::MIN_ADOPT_TIMEOUT;
            while Instant::now() < drain_deadline
                && self.cold.as_ref().is_some_and(has_matching_bg_or_pending)
            {
                self.poll_cold(cold_unix_ms());
                if !self.cold.as_ref().is_some_and(has_matching_bg_or_pending) {
                    break;
                }
                std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
            }
        }

        let (suggested, has_ready, has_outstanding) = self.cold.as_ref().map(|state| {
            (
                state
                    .tier
                    .suggested_adopt_timeout_deeper(&cold_ns, min_useful_depth, query_len),
                state.ready_restore.is_some(),
                state.outstanding_adopt.is_some(),
            )
        })?;
        if suggested.is_none() && !has_ready && !has_outstanding {
            return None;
        }

        if let Some(ready) = self.cold.as_mut().and_then(|s| s.ready_restore.take()) {
            if let Some(hit) =
                self.decode_and_promote_cold(ready, &cold_ns, query_tokens, min_useful_depth, now)
            {
                return Some(hit);
            }
        }

        if suggested.is_none()
            && self
                .cold
                .as_ref()
                .is_none_or(|s| s.outstanding_adopt.is_none())
        {
            return None;
        }

        let timeout = suggested.unwrap_or(cache::cold::MIN_ADOPT_TIMEOUT);
        let deadline = Instant::now() + timeout;
        let mut issued_for_current = self
            .cold
            .as_ref()
            .and_then(|s| s.outstanding_adopt.as_ref())
            .is_some_and(|p| p.tokens == query_tokens);

        let enqueue = |this: &mut Self| -> bool {
            let now_ms = cold_unix_ms();
            let Some(state) = this.cold.as_mut() else {
                return false;
            };
            if state.outstanding_adopt.is_some() {
                return true;
            }
            match state.tier.adopt(&cold_ns, query_tokens, now_ms) {
                Ok(request_id) => {
                    state.outstanding_adopt = Some(OutstandingColdAdopt {
                        request_id,
                        tokens: query_tokens.to_vec(),
                    });
                    true
                }
                Err(err) => {
                    if !cold_refusal_is_ordinary(&err) {
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = MODEL_TYPE,
                            "cold tier refused adoption: {err}"
                        );
                    }
                    false
                }
            }
        };

        if self
            .cold
            .as_ref()
            .is_some_and(|s| s.outstanding_adopt.is_none())
        {
            if suggested.is_none() || !enqueue(self) {
                return None;
            }
            issued_for_current = true;
        }

        loop {
            self.poll_cold(cold_unix_ms());
            if let Some(ready) = self.cold.as_mut().and_then(|s| s.ready_restore.take()) {
                if let Some(hit) = self.decode_and_promote_cold(
                    ready,
                    &cold_ns,
                    query_tokens,
                    min_useful_depth,
                    now,
                ) {
                    return Some(hit);
                }
                if issued_for_current || suggested.is_none() {
                    return None;
                }
                if Instant::now() >= deadline || !enqueue(self) {
                    return None;
                }
                issued_for_current = true;
            }
            let still_waiting = self
                .cold
                .as_ref()
                .is_some_and(|s| s.outstanding_adopt.is_some());
            if !still_waiting {
                return None;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            std::thread::sleep(COLD_ADOPT_POLL_INTERVAL.min(remaining));
        }
    }

    fn match_longest(
        &mut self,
        prompt_tokens: &[u32],
    ) -> Option<(usize, Arc<MistralLarge5CachedEntry>)> {
        if !self.enabled || prompt_tokens.len() < 2 {
            return None;
        }
        self.poll_cold(cold_unix_ms());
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

        if let Some(min_cold_tokens) = self.cold.as_ref().map(|s| s.tier.config().min_tokens()) {
            let max_cold_depth = (max_reusable / self.page_size) * self.page_size;
            if max_cold_depth >= min_cold_tokens && best_len < max_cold_depth {
                if let Some(cold_hit) =
                    self.adopt_from_cold(&prompt_tokens[..max_reusable], best_len, now)
                {
                    return Some(cold_hit);
                }
            }
        }

        let idx = best_idx?;
        let hit = self.entries.remove(idx)?;
        let mut updated = (*hit).clone();
        updated.last_used_at = now;
        let hit_arc = Arc::new(updated);
        self.entries.push_back(Arc::clone(&hit_arc));
        Some((best_len, hit_arc))
    }

    fn probe_affinity(&self, prompt_tokens: &[u32]) -> PrefixAffinity {
        if !self.enabled || prompt_tokens.len() < 2 {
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

    fn insert_hot_only(&mut self, entry: Arc<MistralLarge5CachedEntry>, now: Instant) -> bool {
        if !self.enabled {
            return false;
        }
        if entry.tokens.is_empty() || entry.byte_len == 0 {
            return false;
        }
        self.purge_expired(now);

        let inc_bytes = self.incremental_bytes_for(&entry);
        if inc_bytes > self.hot_budget_bytes || inc_bytes > self.session_admission_bytes {
            return false;
        }

        let ns = self.namespace_hash;
        let mut idx = 0usize;
        while idx < self.entries.len() {
            let same =
                self.entries[idx].namespace_hash == ns && self.entries[idx].tokens == entry.tokens;
            if same {
                if let Some(old) = self.entries.remove(idx) {
                    self.account_remove(&old);
                }
            } else {
                idx += 1;
            }
        }

        while self
            .live_bytes
            .saturating_add(self.incremental_bytes_for(&entry))
            > self.hot_budget_bytes
        {
            let Some(victim_idx) = self.select_eviction_victim(Some(&entry)) else {
                // Only deeper continuations of `entry` remain; decline non-destructively.
                return false;
            };
            let Some(evicted) = self.entries.remove(victim_idx) else {
                break;
            };
            self.account_remove(&evicted);
        }

        self.account_insert(&entry);
        self.entries.push_back(entry);
        true
    }

    fn persist_to_cold_async(&mut self, entry: &Arc<MistralLarge5CachedEntry>) {
        if !self.enabled || self.cold.is_none() {
            return;
        }
        let now_ms = cold_unix_ms();
        self.poll_cold(now_ms);
        let min_tokens = match self.cold.as_ref() {
            Some(s) => s.tier.config().min_tokens(),
            None => return,
        };
        let prefix_tokens = &entry.tokens;
        if prefix_tokens.len() < min_tokens || !prefix_tokens.len().is_multiple_of(self.page_size) {
            return;
        }
        let record_ns = cold_record_namespace(&self.namespace, prefix_tokens, min_tokens);
        let fingerprint = ColdCheckpointFingerprint::of(&record_ns, prefix_tokens);
        let sync_fallback = {
            let Some(state) = self.cold.as_mut() else {
                return;
            };
            if state.bg_in_flight.contains(&fingerprint)
                || state
                    .in_flight_writes
                    .values()
                    .any(|in_flight| *in_flight == fingerprint)
            {
                return;
            }
            if state.persisted.contains(&fingerprint) {
                if state.tier.contains_record(&record_ns, prefix_tokens.len()) {
                    return;
                }
                state.persisted.remove(&fingerprint);
            }
            let job = ColdWriteJob {
                record_ns: record_ns.clone(),
                fingerprint,
                page_size: self.page_size,
                entry: Arc::clone(entry),
            };
            if let Some(tx) = state.write_tx.as_ref() {
                match tx.try_send(job) {
                    Ok(()) => {
                        state.bg_in_flight.insert(fingerprint);
                        return;
                    }
                    Err(mpsc::TrySendError::Full(_)) => {
                        // Drop silently when background writer is saturated to keep
                        // the foreground decode/prefill loop non-blocking.
                        return;
                    }
                    Err(mpsc::TrySendError::Disconnected(job)) => Some(job),
                }
            } else {
                Some(job)
            }
        };

        // Fallback only if background writer thread could not be spawned.
        if let Some(job) = sync_fallback {
            let chunks = match self.cold.as_ref() {
                Some(s) => Arc::clone(&s.chunks),
                None => return,
            };
            if let Some(ready) = encode_and_persist_cold_job(&chunks, job) {
                self.submit_ready_manifest(ready, now_ms);
                self.poll_cold(now_ms);
            }
        }
    }

    fn insert(&mut self, entry: Arc<MistralLarge5CachedEntry>) -> bool {
        let now = Instant::now();
        // Always persist eligible page-aligned checkpoints to SSD Cold Tier even if
        // the hot budget is deliberately tiny (e.g. testing hot eviction -> cold restore).
        let hot_ok = self.insert_hot_only(Arc::clone(&entry), now);
        self.persist_to_cold_async(&entry);
        hot_ok
    }

    fn evict_fraction(&mut self, fraction: f64) {
        if !self.enabled || self.entries.is_empty() || fraction <= 0.0 {
            return;
        }
        if fraction >= 1.0 {
            self.entries.clear();
            self.chunk_refcounts.clear();
            self.live_bytes = 0;
            return;
        }
        let remove = ((self.entries.len() as f64) * fraction).ceil() as usize;
        for _ in 0..remove.min(self.entries.len()) {
            let Some(victim_idx) = self.select_eviction_victim(None) else {
                break;
            };
            if let Some(evicted) = self.entries.remove(victim_idx) {
                self.account_remove(&evicted);
            }
        }
    }
}

impl Drop for MistralLarge5PrefixCache {
    fn drop(&mut self) {
        self.shutdown_cold();
    }
}

/// Plan ordered, page-aligned prefix checkpoint depths strictly after `restored`.
fn plan_mistral_checkpoint_depths(
    prompt_tokens: &[u32],
    turn_end_id: Option<u32>,
    restored: usize,
    page_size: usize,
    min_stride_tokens: usize,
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

    let stride_floor = min_stride_tokens.max(PERIODIC_CHECKPOINT_STRIDE_TOKENS);
    let min_gap = if min_stride_tokens > PERIODIC_CHECKPOINT_STRIDE_TOKENS {
        stride_floor.max(page)
    } else {
        MIN_CHECKPOINT_GAP_TOKENS.max(page)
    };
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

    let aligned_stride = (stride_floor / page).max(1).saturating_mul(page);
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

// ---------------------------------------------------------------------------
// Unified Dual-Speculator Runtime (DFlash2 + Native 3-token MTP + LookupIndex)
// ---------------------------------------------------------------------------

/// Optional environment variable overriding the online Dinkelbach cumulative
/// survival walk-gate threshold for DFlash2 (`0`/`off` disables gating; float in
/// `(0.0, 1.0]` sets `WalkGate::stopping_at(v)`).
const DFLASH_WALK_GATE_ENV: &str = "GENIE_DFLASH_WALK_GATE";

/// EWMA smoothing factor (`alpha = 1/8 = 0.125`) for online Dinkelbach
/// throughput and marginal verify-slope tracking.
const DFLASH_DINKELBACH_ALPHA: f64 = 0.125;

/// Physical bounds on the Dinkelbach cumulative survival stopping threshold.
const DFLASH_WALK_GATE_MIN: f64 = 0.05;
const DFLASH_WALK_GATE_MAX: f64 = 0.95;

/// Nominal Apple Silicon UMA bandwidth (`500 GB/s = 5e8 B/ms`) used solely to
/// seed the pre-round-1 analytic time scale before measured wall-clock rounds
/// take over.
const DFLASH_NOMINAL_UMA_BYTES_PER_MS: f64 = 500.0e6;

fn parse_dflash_walk_gate_env(env_override: Option<&str>) -> Option<WalkGate> {
    let raw = env_override.map(str::trim).filter(|s| !s.is_empty())?;
    if raw.eq_ignore_ascii_case("off") || raw.eq_ignore_ascii_case("none") || raw == "0" {
        return Some(WalkGate::OFF);
    }
    if let Ok(parsed) = raw.parse::<f32>() {
        if parsed.is_finite() && parsed <= 0.0 {
            return Some(WalkGate::OFF);
        }
        if parsed.is_finite() && parsed <= 1.0 {
            return Some(WalkGate::stopping_at(parsed));
        }
    }
    None
}

/// Decide whether external `DFlash2` should take precedence over built-in `NativeMtp`.
///
/// - Disabled (`--no-speculative`): `false`.
/// - Explicit `--speculative` / `--speculative-hf` (`fail_open == false`): `true`.
/// - Checkpoint without built-in `mtp.*` weights: `true` (auto-discovered `speculator/`).
/// - Dual checkpoint carrying BOTH `mtp.*` and auto-discovered `speculator/`
///   (`fail_open == true`): select `DFlash2` iff `dflash2_fits_full_resident` is `true`
///   (all MoE routed experts fit 100% `FullResident` alongside `DFlash2` under static
///   physical host UMA); otherwise fall back to built-in `NativeMtp` so streamed MoE
///   expert slots are not starved.
fn should_prefer_dflash2(
    disable_speculative: bool,
    has_mtp_weights: bool,
    speculative: Option<&SpeculativeConfig>,
    dflash2_fits_full_resident: bool,
) -> bool {
    !disable_speculative
        && speculative
            .is_some_and(|sc| !sc.fail_open || !has_mtp_weights || dflash2_fits_full_resident)
}

/// Online EWMA Dinkelbach optimal-stopping walk gate for Sparse-MoE DFlash2.
///
/// Maximizes realized throughput `R = E[emitted] / T_round` via Dinkelbach's
/// fractional-programming condition: adding draft position `j` improves `R`
/// iff its cumulative survival probability `S_j >= R * delta_t_verify_ms`.
///
/// Tracks EWMA (`alpha = 0.125`) of realized throughput `R_ewma = emitted / round_ms`
/// and marginal verify slope `delta_t_verify_ms`, initialized from physical active
/// trunk bytes (excluding inactive `embed_tokens`) and draft step bytes (including
/// `lm_head_gpu_bytes`) and updated after every verified round.
#[derive(Debug, Clone)]
struct DflashThroughputGate {
    active_trunk_bytes: f64,
    moe_layer_count: usize,
    num_experts: usize,
    top_k: usize,
    bytes_per_expert: usize,
    emitted_ewma: f64,
    round_ms_ewma: f64,
    delta_t_verify_ms: f64,
    last_verify_obs: Option<(usize, f64)>,
    observations: u64,
    env_override: Option<WalkGate>,
    current_gate: WalkGate,
}

impl DflashThroughputGate {
    #[allow(clippy::too_many_arguments)]
    fn new(
        active_trunk_bytes: usize,
        draft_step_bytes: usize,
        moe_layer_count: usize,
        num_experts: usize,
        top_k: usize,
        bytes_per_expert: usize,
        all_moe_promoted: bool,
        resident_expert_bytes: usize,
        total_trunk_expert_bytes: usize,
        env_override: Option<&str>,
    ) -> Self {
        let parsed_override = parse_dflash_walk_gate_env(env_override);
        if moe_layer_count == 0 || num_experts == 0 || top_k == 0 || bytes_per_expert == 0 {
            let gate = parsed_override.unwrap_or(WalkGate::OFF);
            return Self {
                active_trunk_bytes: active_trunk_bytes as f64,
                moe_layer_count,
                num_experts,
                top_k,
                bytes_per_expert,
                emitted_ewma: 1.0,
                round_ms_ewma: 1.0,
                delta_t_verify_ms: 0.0,
                last_verify_obs: None,
                observations: 0,
                env_override: parsed_override,
                current_gate: gate,
            };
        }

        let mut gate_state = Self {
            active_trunk_bytes: active_trunk_bytes as f64,
            moe_layer_count,
            num_experts,
            top_k: top_k.min(num_experts),
            bytes_per_expert,
            emitted_ewma: 1.0,
            round_ms_ewma: 1.0,
            delta_t_verify_ms: 0.0,
            last_verify_obs: None,
            observations: 0,
            env_override: parsed_override,
            current_gate: WalkGate::OFF,
        };

        // Analytic prior before the first measured round:
        // Estimate a 1-draft round (`M = 2`, expected `1.5` emitted tokens at 50%
        // step-1 acceptance) with round time `T_draft + T_verify(1) + delta_T_verify`,
        // where `delta_T_verify` scales upward for cold-cache miss overhead when streamed.
        let b1 = gate_state.verify_dram_bytes(1);
        let db1 = gate_state.marginal_verify_bytes(1);
        let t_verify_1_ms = (b1 / DFLASH_NOMINAL_UMA_BYTES_PER_MS).max(1e-3);
        let t_draft_ms = (draft_step_bytes as f64) / DFLASH_NOMINAL_UMA_BYTES_PER_MS;
        let base_slope_ms = db1 / DFLASH_NOMINAL_UMA_BYTES_PER_MS;
        let resident_frac = if all_moe_promoted || total_trunk_expert_bytes == 0 {
            1.0
        } else {
            (resident_expert_bytes as f64 / total_trunk_expert_bytes as f64).clamp(0.0, 1.0)
        };
        let p_cold = 1.0 - resident_frac;
        let init_slope_ms = base_slope_ms * (1.0 + 2.0 * p_cold);

        gate_state.emitted_ewma = 1.5;
        gate_state.round_ms_ewma = (t_draft_ms + t_verify_1_ms + init_slope_ms).max(1e-3);
        gate_state.delta_t_verify_ms = init_slope_ms;
        gate_state.recompute_gate();
        gate_state
    }

    fn effective_unique_experts(&self, batch_m: usize) -> f64 {
        let e_f = self.num_experts as f64;
        let k_f = self.top_k as f64;
        if e_f <= 0.0 || k_f <= 0.0 || batch_m == 0 {
            return 0.0;
        }
        e_f * (1.0 - (1.0 - k_f / e_f).powf(batch_m as f64))
    }

    fn verify_dram_bytes(&self, batch_m: usize) -> f64 {
        let moe_bytes = (self.moe_layer_count as f64)
            * self.effective_unique_experts(batch_m)
            * (self.bytes_per_expert as f64);
        self.active_trunk_bytes + moe_bytes
    }

    fn marginal_verify_bytes(&self, batch_m: usize) -> f64 {
        let m = batch_m.max(1);
        let delta_experts =
            (self.effective_unique_experts(m + 1) - self.effective_unique_experts(m)).max(0.0);
        (self.moe_layer_count as f64) * delta_experts * (self.bytes_per_expert as f64)
    }

    fn recompute_gate(&mut self) {
        if let Some(override_gate) = self.env_override {
            self.current_gate = override_gate;
            return;
        }
        if self.moe_layer_count == 0 || self.round_ms_ewma <= 0.0 || self.delta_t_verify_ms <= 0.0 {
            self.current_gate = WalkGate::OFF;
            return;
        }
        let r_ewma = self.emitted_ewma / self.round_ms_ewma;
        let threshold =
            (r_ewma * self.delta_t_verify_ms).clamp(DFLASH_WALK_GATE_MIN, DFLASH_WALK_GATE_MAX);
        self.current_gate = WalkGate::stopping_at(threshold as f32);
    }

    /// Update the online Dinkelbach EWMA from one completed speculative round
    /// (`chain_len = 1 + draft_count`, `emitted_tokens = accepted_drafts + 1`).
    fn observe_round(
        &mut self,
        chain_len: usize,
        emitted_tokens: usize,
        round_ms: f64,
        verify_ms: f64,
    ) {
        if self.moe_layer_count == 0
            || chain_len == 0
            || emitted_tokens == 0
            || !round_ms.is_finite()
            || round_ms <= 0.0
            || !verify_ms.is_finite()
            || verify_ms <= 0.0
        {
            return;
        }
        let total_b = self.verify_dram_bytes(chain_len).max(1.0);
        let marg_b = self.marginal_verify_bytes(chain_len);
        let phys_slope_ms = verify_ms * (marg_b / total_b);

        let obs_slope_ms = match self.last_verify_obs {
            Some((prev_len, prev_verify_ms)) if prev_len != chain_len => {
                let empirical = (verify_ms - prev_verify_ms) / (chain_len as f64 - prev_len as f64);
                if empirical.is_finite() && empirical > 0.0 {
                    empirical.clamp(0.25 * phys_slope_ms, 4.0 * phys_slope_ms)
                } else {
                    phys_slope_ms
                }
            }
            _ => phys_slope_ms,
        };
        self.last_verify_obs = Some((chain_len, verify_ms));

        if self.observations == 0 {
            self.emitted_ewma = emitted_tokens as f64;
            self.round_ms_ewma = round_ms;
            self.delta_t_verify_ms = obs_slope_ms;
        } else {
            let a = DFLASH_DINKELBACH_ALPHA;
            self.emitted_ewma = (1.0 - a) * self.emitted_ewma + a * (emitted_tokens as f64);
            self.round_ms_ewma = (1.0 - a) * self.round_ms_ewma + a * round_ms;
            self.delta_t_verify_ms = (1.0 - a) * self.delta_t_verify_ms + a * obs_slope_ms;
        }
        self.observations = self.observations.saturating_add(1);
        self.recompute_gate();
    }

    const fn current_gate(&self) -> WalkGate {
        self.current_gate
    }
}

#[derive(Debug, Clone, Copy)]
struct PendingDflashCommit {
    accepted_len: usize,
    pre_position: usize,
}

struct MistralDflash2Speculator {
    drafter: Drafter,
    scratch: DrafterScratch,
    tap_buffers: Vec<Buffer>,
    tap_max_rows: usize,
    vocab_act_scratch: Buffer,
    aux_gpu_bytes: usize,
    target_layer_ids: Vec<usize>,
    mask_token_id: u32,
    max_proposals: usize,
    walk_gate: DflashThroughputGate,
    drafter_tag: String,
    spec_max_lanes: usize,
}

impl MistralDflash2Speculator {
    #[allow(clippy::too_many_arguments)]
    fn open_and_upload(
        model: &MistralLarge5Model,
        sc: &SpeculativeConfig,
        context: usize,
        max_batch_tokens: usize,
        max_concurrency: usize,
        resident_expert_bytes: usize,
        per_lane_gdp_and_dsa_bytes: usize,
        drafter_opt: Option<Drafter>,
    ) -> Result<Option<Self>, EngineError> {
        let tc = &model.config().text_config;
        let mut drafter = match drafter_opt {
            Some(d) => d,
            None => match Drafter::open(&sc.drafter) {
                Ok(d) => d,
                Err(err) if sc.fail_open => {
                    metal::log_warn!(
                        metal::log::LogDomain::Speculative,
                        model = MODEL_TYPE,
                        "auto-discovered speculator '{}' failed to open ({err}); continuing without it",
                        sc.drafter.display()
                    );
                    return Ok(None);
                }
                Err(err) => {
                    return Err(EngineError::Model(format!(
                        "cannot open DFlash2 drafter '{}': {err}",
                        sc.drafter.display()
                    )));
                }
            },
        };

        if drafter.tap_mode() != DflashTapMode::BlockReadout
            && drafter.tap_mode() != DflashTapMode::Default
        {
            let msg = format!(
                "unsupported DFlash2 tap_mode {:?} for mistral_large5",
                drafter.tap_mode()
            );
            if sc.fail_open {
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = MODEL_TYPE,
                    "{msg}; continuing without it"
                );
                return Ok(None);
            }
            return Err(EngineError::Model(msg));
        }

        if let Err(err) =
            drafter.validate_against_target(tc.num_hidden_layers, tc.hidden_size, tc.vocab_size)
        {
            let msg = format!("incompatible DFlash2 drafter for mistral_large5: {err}");
            if sc.fail_open {
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = MODEL_TYPE,
                    "{msg}; continuing without it"
                );
                return Ok(None);
            }
            return Err(EngineError::Model(msg));
        }

        let target_layer_ids = drafter.target_layer_ids().to_vec();
        let geom = drafter.geometry();

        // Pre-compute FP32 tap buffers and vocab activation scratch sizes so
        // `MemoryGate` accounts for every GPU allocation (target non-expert +
        // resident MoE experts, KV pool + per-lane 32-layer GDP & DSA caches,
        // and drafter weights + active Layer-4 KV + tap/vocab scratch).
        let tap_max_rows = max_batch_tokens
            .max(geom.block_size)
            .max(MAX_GDP_TREE_NODES);
        let tap_bytes = tap_max_rows
            .saturating_mul(tc.hidden_size)
            .saturating_mul(size_of::<f32>());
        let total_tap_bytes = tap_bytes.saturating_mul(target_layer_ids.len());
        let padded_rows = geom.block_size.max(16).div_ceil(64) * 64;
        let vocab_act_bytes = padded_rows
            .saturating_mul(tc.hidden_size)
            .saturating_mul(size_of::<u16>())
            .max(64);
        let aux_gpu_bytes = total_tap_bytes.saturating_add(vocab_act_bytes);

        // Check UMA headroom via MemoryGate using active-context-aware Layer 4 full-attention pricing.
        let planned_bytes = drafter
            .planned_resident_bytes_with_max_context(context)
            .map_err(|e| EngineError::Model(format!("drafter budget sizing failed: {e}")))?;
        let drafter_total_bytes = planned_bytes.saturating_add(aux_gpu_bytes);
        let target_total_bytes = model
            .non_expert_gpu_bytes()
            .saturating_add(resident_expert_bytes);
        let kv_and_state_bytes = model
            .kv_pool()
            .total_bytes()
            .saturating_add(per_lane_gdp_and_dsa_bytes as u64);
        let force_open = std::env::var(SPEC_FORCE_ENV)
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
        let gate = MemoryGate::default();
        let gate_bytes = GateBytes {
            drafter: drafter_total_bytes as u64,
            target: target_total_bytes as u64,
            kv_cache: kv_and_state_bytes,
        };
        let report = DeviceReport {
            max_working_set_bytes: model.device().recommended_max_working_set_bytes(),
        };
        let decision = gate.evaluate(&gate_bytes, &report, force_open);
        if !decision.admitted {
            let msg = format!(
                "DFlash2 drafter needs {} bytes total at context={context} (drafter={} B) but device working set is {} bytes",
                decision.required, drafter_total_bytes, decision.available
            );
            if sc.fail_open {
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = MODEL_TYPE,
                    "{msg}; continuing without it"
                );
                return Ok(None);
            }
            return Err(EngineError::Model(msg));
        }

        if let Err(err) = drafter.upload(model.device()) {
            if sc.fail_open {
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = MODEL_TYPE,
                    "DFlash2 drafter upload failed ({err}); continuing without it"
                );
                return Ok(None);
            }
            return Err(EngineError::Model(format!("DFlash2 upload failed: {err}")));
        }

        let scratch = drafter
            .new_scratch(model.device())
            .map_err(|e| EngineError::Device(format!("DFlash2 scratch failed: {e}")))?;
        let mut tap_buffers = Vec::with_capacity(target_layer_ids.len());
        for _ in 0..target_layer_ids.len() {
            tap_buffers.push(
                model
                    .device()
                    .buffer(tap_bytes)
                    .map_err(|e| EngineError::Device(format!("tap buffer alloc failed: {e}")))?,
            );
        }

        let vocab_act_scratch = model
            .device()
            .buffer(vocab_act_bytes)
            .map_err(|e| EngineError::Device(format!("vocab scratch alloc failed: {e}")))?;

        // Hardware-tile-aligned default verify width:
        // - On non-TensorOps GPUs (`HalfMma` / Apple8), skinny quantized linear
        //   (`Q4_SKINNY_MAX_ROWS = 8`) and `moe_gemv_*_r8` step up to 64x64 MMA tiles
        //   above 8 rows, so cap default proposals to `7` (`M = 8`).
        // - When MoE is streamed (`!model.all_moe_layers_promoted()`), also cap
        //   default proposals to `7` (`M = 8`) so unaccepted tail draft tokens do not
        //   fan out `~137` experts/layer (`12.86 GiB`) into a bounded slot cache.
        // - On Apple10+ TensorOps GPUs (`m16`) with `FullResident` MoE, allow the full
        //   `block_size - 1` bounded dynamically by the cumulative survival walk gate.
        let hw_default_proposals =
            if model.device().supports_tensor_matmul() && model.all_moe_layers_promoted() {
                geom.block_size.saturating_sub(1).max(1)
            } else {
                geom.block_size
                    .saturating_sub(1)
                    .min(metal::nn::Q4_SKINNY_MAX_ROWS.saturating_sub(1))
                    .max(1)
            };
        let max_proposals = sc
            .max_proposals
            .unwrap_or(hw_default_proposals)
            .min(geom.block_size.saturating_sub(1).max(1))
            .min(MAX_GDP_TREE_NODES.saturating_sub(1));

        let env_gate = std::env::var(DFLASH_WALK_GATE_ENV).ok();
        // Exclude inactive `embed_tokens` from active trunk DRAM bytes and include
        // `lm_head_gpu_bytes` in `draft_step_bytes` for accurate Dinkelbach sizing.
        let active_trunk_bytes = model
            .non_expert_gpu_bytes()
            .saturating_sub(model.embed_tokens_gpu_bytes());
        let draft_step_bytes = planned_bytes.saturating_add(model.lm_head_gpu_bytes());
        let trunk_bytes_per_expert = model.expert_disk_index().moe_layers.first().map_or_else(
            || tc.mxfp4_bytes_per_expert(),
            |(_, b)| b.bytes_per_expert(),
        );
        let walk_gate = DflashThroughputGate::new(
            active_trunk_bytes,
            draft_step_bytes,
            tc.moe_layer_count(),
            tc.n_routed_experts,
            tc.num_experts_per_tok,
            trunk_bytes_per_expert,
            model.all_moe_layers_promoted(),
            resident_expert_bytes,
            model.expert_disk_index().total_trunk_expert_bytes(),
            env_gate.as_deref(),
        );

        let label = drafter_label(&sc.drafter);
        let spec_max_lanes =
            spec_max_lanes_with_default(DEFAULT_SPEC_MAX_LANES).min(max_concurrency.max(1));

        Ok(Some(Self {
            drafter,
            scratch,
            tap_buffers,
            tap_max_rows,
            vocab_act_scratch,
            aux_gpu_bytes,
            target_layer_ids,
            mask_token_id: geom.mask_token_id,
            max_proposals,
            walk_gate,
            drafter_tag: label,
            spec_max_lanes,
        }))
    }

    fn tap_refs(&self) -> Vec<&Buffer> {
        self.tap_buffers.iter().collect()
    }

    fn commit_taps(
        &mut self,
        device: &Device,
        drafter_ctx: &mut DrafterContext,
        rows: usize,
        rotary_base: u64,
    ) -> Result<(), GenerationError> {
        if rows == 0 {
            return Ok(());
        }
        if rows <= self.drafter.geometry().block_size {
            let encoder = device.encode().map_err(|e| {
                GenerationError::Device(format!("DFlash2 commit encode failed: {e}"))
            })?;
            let outcome = self.drafter.encode_commit_captured_slots_small(
                &encoder,
                &mut self.scratch,
                drafter_ctx,
                &self.target_layer_ids,
                self.drafter.geometry().hidden,
                self.tap_max_rows,
                &self.tap_buffers,
                0,
                rows,
                rotary_base,
            );
            let closed = encoder.finish();
            outcome
                .map_err(|e| GenerationError::Device(format!("DFlash2 commit taps failed: {e}")))?;
            closed.map_err(|e| {
                GenerationError::Device(format!("DFlash2 commit finish failed: {e}"))
            })?;
            return Ok(());
        }
        self.drafter
            .commit_captured_slots_batched(
                device,
                drafter_ctx,
                &self.target_layer_ids,
                self.drafter.geometry().hidden,
                self.tap_max_rows,
                &self.tap_buffers,
                0,
                rows,
                rotary_base,
            )
            .map_err(|e| GenerationError::Device(format!("DFlash2 commit taps failed: {e}")))
    }

    /// Draft an active-width linear chain `[anchor, d1, ..., dk]` directly via the GPU
    /// lattice walk (`forward(active_rows)` + `select_positions_with_gate` +
    /// `read_selected_tokens_bounded`), optionally fusing the previous round's deferred
    /// GDP + drafter tap commit into the start of the same command buffer (`4 -> 2` CBs,
    /// zero per-round `MTLBuffer` allocations).
    #[allow(clippy::too_many_arguments)]
    fn propose_chain(
        &mut self,
        model: &MistralLarge5Model,
        session: &MistralLarge5SessionState,
        drafter_ctx: &mut DrafterContext,
        pending_commit: Option<PendingDflashCommit>,
        anchor: u32,
        rotary_pos: u64,
        max_drafts: usize,
    ) -> Result<Vec<u32>, GenerationError> {
        let cap = max_drafts.min(MAX_GDP_TREE_NODES.saturating_sub(1));
        let active_rows = (1 + cap).clamp(2, self.drafter.geometry().block_size);
        let active_positions = active_rows - 1;

        let mut block_tokens = vec![self.mask_token_id; active_rows];
        block_tokens[0] = anchor;
        let tc = &model.config().text_config;
        let ggml_desc = model.is_gguf().then(|| model.ggml_vocabulary_descriptor());
        let st_vocab_parts = (!model.is_gguf()).then(|| model.vocab_parts());
        let (embed, head) = if let Some(desc) = &ggml_desc {
            let embed = match desc.token_embd {
                MistralLarge5GgmlVocabWeight::Ggml {
                    format,
                    buffer,
                    byte_offset,
                    ..
                } => EmbedWeight::Ggml {
                    format,
                    table: buffer,
                    table_offset_bytes: byte_offset,
                },
                MistralLarge5GgmlVocabWeight::Dense(w) => w.as_embed_weight().map_err(|e| {
                    GenerationError::Device(format!("DFlash2 embed bridge failed: {e}"))
                })?,
            };
            let head = match desc.output {
                MistralLarge5GgmlVocabWeight::Ggml {
                    format,
                    buffer,
                    byte_offset,
                    ..
                } => MetalVocabHead::Ggml {
                    format,
                    weight: buffer,
                    weight_offset_bytes: byte_offset,
                },
                MistralLarge5GgmlVocabWeight::Dense(w) => {
                    MetalVocabHead::Linear(w.as_linear_weight())
                }
            };
            (embed, head)
        } else {
            let vocab_parts = st_vocab_parts
                .as_ref()
                .expect("non-GGUF mistral_large5 provides vocab_parts");
            let embed = vocab_parts.embed_tokens.as_embed_weight().map_err(|e| {
                GenerationError::Device(format!("DFlash2 embed bridge failed: {e}"))
            })?;
            let head = MetalVocabHead::Linear(vocab_parts.lm_head.as_linear_weight());
            (embed, head)
        };
        let vocab = TargetVocabulary::from_metal(MetalVocabularyRef {
            device: model.device(),
            vocab_size: tc.vocab_size,
            head_vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
            embed,
            head,
            linear_scratch: LinearScratch::new().with_activation(Some(&self.vocab_act_scratch)),
        });
        self.scratch
            .write_validated_tokens(&block_tokens, tc.vocab_size)
            .map_err(|e| GenerationError::Device(format!("DFlash2 write tokens failed: {e}")))?;
        let encoder = model
            .device()
            .encode()
            .map_err(|e| GenerationError::Device(format!("DFlash2 encode failed: {e}")))?;
        let deferred_res = if let Some(pending) = pending_commit {
            model
                .encode_commit_tree_gdp_into(&encoder, session, pending.accepted_len)
                .map_err(map_mistral_error)
                .and_then(|()| {
                    self.drafter
                        .encode_commit_captured_slots_small(
                            &encoder,
                            &mut self.scratch,
                            drafter_ctx,
                            &self.target_layer_ids,
                            self.drafter.geometry().hidden,
                            self.tap_max_rows,
                            &self.tap_buffers,
                            0,
                            pending.accepted_len,
                            pending.pre_position as u64,
                        )
                        .map_err(|e| {
                            GenerationError::Device(format!("DFlash2 deferred commit failed: {e}"))
                        })
                })
        } else {
            Ok(())
        };
        let outcome = deferred_res.and_then(|()| {
            self.drafter
                .forward(
                    &encoder,
                    &mut self.scratch,
                    drafter_ctx,
                    &vocab,
                    rotary_pos,
                    active_rows,
                )
                .and_then(|()| {
                    self.drafter.select_positions_with_gate(
                        &encoder,
                        &self.scratch,
                        active_positions,
                        self.walk_gate.current_gate(),
                        true,
                    )
                })
                .map_err(|e| GenerationError::Device(format!("DFlash2 linear select failed: {e}")))
        });
        let closed = encoder.finish();
        outcome?;
        closed
            .map_err(|e| GenerationError::Device(format!("DFlash2 encoder finish failed: {e}")))?;
        let selected = self
            .drafter
            .read_selected_tokens_bounded(&self.scratch, active_positions)
            .map_err(|e| GenerationError::Device(format!("DFlash2 read tokens failed: {e}")))?;

        let mut chain = Vec::with_capacity(1 + selected.len().min(cap));
        chain.push(anchor);
        chain.extend(selected.into_iter().take(cap));
        Ok(chain)
    }
}

enum MistralSpeculatorMode {
    Dflash2(Box<MistralDflash2Speculator>),
    NativeMtp { depth: usize, max_proposals: usize },
    LookupOnly { window: usize, max_proposals: usize },
    Off { reason: String },
}

impl MistralSpeculatorMode {
    fn tag(&self) -> String {
        match self {
            Self::Dflash2(d) => format!("dflash2:{}", d.drafter_tag),
            Self::NativeMtp { depth, .. } => format!("mtp:d{depth}"),
            Self::LookupOnly { .. } => "lookup".to_string(),
            Self::Off { .. } => "off".to_string(),
        }
    }

    fn summary(&self) -> SpeculativeSummary {
        match self {
            Self::Dflash2(d) => SpeculativeSummary::Dflash2 {
                drafter: d.drafter_tag.clone(),
                spec_max_lanes: d.spec_max_lanes,
            },
            Self::NativeMtp { depth, .. } => SpeculativeSummary::Mtp {
                draft_tokens: *depth,
            },
            Self::LookupOnly { .. } => SpeculativeSummary::Off {
                reason: "lookup-only".to_string(),
            },
            Self::Off { reason } => SpeculativeSummary::Off {
                reason: reason.clone(),
            },
        }
    }

    fn is_native_mtp(&self) -> bool {
        matches!(self, Self::NativeMtp { .. })
    }

    fn dflash2_geometry(&self) -> Option<DrafterGeometry> {
        match self {
            Self::Dflash2(d) => Some(d.drafter.geometry()),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Request Lowering, Multimodal Pixtral Expansion, & Per-Lane State
// ---------------------------------------------------------------------------

fn validate_mistral_request(request: &GenerationRequest) -> Result<(), GenerationError> {
    if let Some(effort) = &request.reasoning_effort {
        if MISTRAL_EXTRA_EFFORTS.contains(&effort.as_str())
            && !REASONING_EFFORTS.contains(&effort.as_str())
        {
            let mut copy = request.clone();
            copy.reasoning_effort = None;
            return copy.validate();
        }
    }
    request.validate()
}

fn resolve_mistral_reasoning_effort(
    request: &GenerationRequest,
) -> Result<ReasoningEffort, GenerationError> {
    if request.enable_thinking == Some(false) {
        return Ok(ReasoningEffort::Low);
    }
    match request.reasoning_effort.as_deref() {
        Some("medium") => Ok(ReasoningEffort::High),
        Some("xhigh") => Ok(ReasoningEffort::Max),
        other => normalize_reasoning_effort(other).map_err(|e| invalid(e.to_string())),
    }
}

struct OwnedVisionInjection {
    token_offset: usize,
    embeddings: Vec<f32>,
}

struct RenderedMistralPrompt {
    tokens: Vec<u32>,
    is_chat: bool,
    effort: ReasoningEffort,
    vision_injections: Vec<OwnedVisionInjection>,
}

fn lower_mistral_message(
    message: &Message,
    raw_images: &mut Vec<PixtralImageInput>,
    max_images: usize,
) -> Result<ChatMessage, GenerationError> {
    let role = match message.role {
        Role::System => ChatRole::System,
        Role::User => ChatRole::User,
        Role::Assistant => ChatRole::Assistant,
        Role::Tool => ChatRole::Tool,
    };
    let has_visuals = message.content.visuals().next().is_some();
    let content = if !has_visuals {
        let mut text = String::new();
        for part in message.content.parts() {
            if let ContentPart::Text(t) = part {
                text.push_str(t.as_str());
            }
        }
        ChatContent::Text(text)
    } else {
        let mut parts = Vec::with_capacity(message.content.parts().len());
        for part in message.content.parts() {
            match part {
                ContentPart::Text(t) => {
                    if !t.as_str().is_empty() {
                        parts.push(MistralContentPart::Text {
                            text: t.as_str().to_string(),
                        });
                    }
                }
                ContentPart::Visual(visual) => {
                    if visual.kind != VisualKind::Image {
                        return Err(GenerationError::Unsupported(
                            "mistral_large5 supports image inputs only (video/frame sequences are unsupported)"
                                .to_string(),
                        ));
                    }
                    for frame in &visual.frames {
                        if raw_images.len() >= max_images {
                            return Err(invalid(format!(
                                "request exceeds max_images limit ({max_images})"
                            )));
                        }
                        let bytes = match &frame.source {
                            VisualSource::Inline(b) => b.as_slice(),
                            VisualSource::Reference(path) => {
                                return Err(invalid(format!(
                                    "unresolved visual reference '{path}' reached mistral_large5 engine"
                                )));
                            }
                        };
                        let (width, height, rgb) = decode_to_rgb(bytes).map_err(|e| {
                            invalid(format!("cannot decode image for Pixtral vision: {e}"))
                        })?;
                        raw_images.push(PixtralImageInput { rgb, width, height });
                        parts.push(MistralContentPart::Image);
                    }
                }
            }
        }
        ChatContent::Parts(parts)
    };

    let tool_calls = if message.tool_calls.is_empty() {
        None
    } else {
        let mut calls = Vec::with_capacity(message.tool_calls.len());
        for tc in &message.tool_calls {
            calls.push(ChatToolCall {
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            });
        }
        Some(calls)
    };

    Ok(ChatMessage {
        role,
        content,
        reasoning_content: message.reasoning_content.clone(),
        tool_calls,
    })
}

/// Expand each `[IMG]` placeholder token in `raw_tokens` into `[IMG]*merged_cols +
/// [IMG_BREAK] ... + [IMG_END]` and construct exact row-wise [`OwnedVisionInjection`]
/// spans covering only `[IMG]` positions.
fn expand_pixtral_images(
    raw_tokens: &[u32],
    encoded_images: &[(PixtralPreparedImage, Vec<f32>)],
    cfg: &MistralLarge5Config,
) -> Result<(Vec<u32>, Vec<OwnedVisionInjection>), GenerationError> {
    if encoded_images.is_empty() {
        return Ok((raw_tokens.to_vec(), Vec::new()));
    }
    let img_tok = cfg.image_token_index;
    let img_ids = cfg.image_token_ids();
    let hidden = cfg.text_config.hidden_size;

    let placeholder_count = raw_tokens.iter().filter(|&&t| t == img_tok).count();
    if placeholder_count != encoded_images.len() {
        return Err(invalid(format!(
            "prompt contains {placeholder_count} [IMG] placeholder(s) but {} image(s) were supplied",
            encoded_images.len()
        )));
    }

    let mut expanded = Vec::with_capacity(raw_tokens.len() + encoded_images.len() * 64);
    let mut injections = Vec::new();
    let mut img_cursor = 0usize;

    for &tok in raw_tokens {
        if tok == img_tok {
            let (prepared, embeddings) = &encoded_images[img_cursor];
            img_cursor += 1;
            let start_offset = expanded.len();
            let layout_tokens = pixtral_merged_token_layout(prepared, img_ids);
            let merged_rows = prepared.merged_rows;
            let merged_cols = prepared.merged_cols;
            let expected_elems = merged_rows * merged_cols * hidden;
            if embeddings.len() != expected_elems {
                return Err(GenerationError::Device(format!(
                    "Pixtral encoder returned {} floats, expected {expected_elems}",
                    embeddings.len()
                )));
            }
            expanded.extend_from_slice(&layout_tokens);
            // Each row has `merged_cols` `[IMG]` tokens followed by 1 `[IMG_BREAK]` or `[IMG_END]`.
            for r in 0..merged_rows {
                let row_tok_offset = start_offset + r * (merged_cols + 1);
                let row_start = r * merged_cols * hidden;
                let row_end = (r + 1) * merged_cols * hidden;
                injections.push(OwnedVisionInjection {
                    token_offset: row_tok_offset,
                    embeddings: embeddings[row_start..row_end].to_vec(),
                });
            }
        } else {
            expanded.push(tok);
        }
    }

    Ok((expanded, injections))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaneStage {
    Prefilling,
    Decoding,
}

#[derive(Debug, Clone, Copy)]
struct MtpLaneDepthState {
    alpha_hat: f64,
    cooldown_remaining: u8,
    ramp_cap: usize,
}

const MTP_ALPHA_PRIOR: f64 = 0.70;

impl MtpLaneDepthState {
    fn new(d_max: usize) -> Self {
        Self {
            alpha_hat: MTP_ALPHA_PRIOR,
            cooldown_remaining: 0,
            ramp_cap: d_max,
        }
    }
}

/// Lossless adaptive depth controller for native 3-token MoE-MTP:
/// - Optimizes the Dinkelbach net throughput objective
///   `sum_{k=0..d} alpha_hat^k / (t_verify_eff(M(d)) + d * t_prop_eff)`,
/// - Tracks an EWMA `p_warm_1cb` of optimistic 1-CB hits and a coupon-collector
///   streaming cost model `t_stream(M) = t_gpu(M) + c_io * E_eff(M)` where
///   `E_eff(M) = E * (1 - (1 - k/E)^M)`, so cold NVMe expert misses smoothly
///   reduce depth instead of stalling below baseline and smoothly recover to `d_max`
///   as the expert pool warms up,
/// - Applies streamed-MoE abort cooldown (`d -> 0` for 2 rounds, then ramps
///   `0 -> 1 -> 2 -> 3` across consecutive hit rounds),
/// - Enforces hardware indirect-GEMV tile cap `sum(1 + d_i) <= M_gemv_max`
///   across active batched lanes by decrementing the lowest-`alpha_hat` lane first.
#[derive(Debug, Clone)]
struct NativeMtpDepthController {
    d_max: usize,
    max_gemv_tokens: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    t_prop_step_ms: f64,
    ewma_verify_ms_by_m: [Option<f64>; 9],
    t_verify_base_ms: f64,
    t_verify_marginal_ms: f64,
    has_warm_base: bool,
    p_warm_1cb: f64,
    t_stream_m1_ms: Option<f64>,
    t_stream_ms_per_unique_expert: f64,
    lanes: HashMap<u64, MtpLaneDepthState>,
}

impl NativeMtpDepthController {
    fn new(d_max: usize, max_gemv_tokens: usize, has_q2_head: bool) -> Self {
        Self {
            d_max,
            max_gemv_tokens: max_gemv_tokens.max(1),
            n_routed_experts: 512,
            num_experts_per_tok: 10,
            t_prop_step_ms: if has_q2_head { 1.1 } else { 3.0 },
            ewma_verify_ms_by_m: [None; 9],
            t_verify_base_ms: 14.5,
            t_verify_marginal_ms: 2.5,
            has_warm_base: false,
            p_warm_1cb: 1.0,
            t_stream_m1_ms: None,
            t_stream_ms_per_unique_expert: 0.0,
            lanes: HashMap::new(),
        }
    }

    fn with_moe_geometry(mut self, n_routed_experts: usize, num_experts_per_tok: usize) -> Self {
        self.n_routed_experts = n_routed_experts;
        self.num_experts_per_tok = num_experts_per_tok;
        self
    }

    fn lane_state(&self, lane_id: u64) -> MtpLaneDepthState {
        self.lanes
            .get(&lane_id)
            .copied()
            .unwrap_or_else(|| MtpLaneDepthState::new(self.d_max))
    }

    fn expected_unique_experts(&self, m: usize) -> f64 {
        let e = self.n_routed_experts as f64;
        let k = self.num_experts_per_tok as f64;
        if e <= 0.0 || k <= 0.0 {
            return m as f64;
        }
        let p_not_chosen = (1.0 - (k / e).min(1.0)).max(0.0);
        e * (1.0 - p_not_chosen.powi(m.min(i32::MAX as usize) as i32))
    }

    fn estimated_warm_verify_ms(&self, m: usize) -> f64 {
        if m <= 8 {
            if let Some(measured) = self.ewma_verify_ms_by_m[m] {
                return measured;
            }
        }
        self.t_verify_base_ms + (m.saturating_sub(1) as f64) * self.t_verify_marginal_ms
    }

    fn estimated_stream_verify_ms(&self, m: usize) -> f64 {
        let base_m1 = self
            .t_stream_m1_ms
            .unwrap_or_else(|| self.estimated_warm_verify_ms(1));
        if m <= 1 {
            return base_m1;
        }
        let extra_experts =
            (self.expected_unique_experts(m) - self.expected_unique_experts(1)).max(0.0);
        base_m1
            + (m.saturating_sub(1) as f64) * self.t_verify_marginal_ms
            + self.t_stream_ms_per_unique_expert * extra_experts
    }

    fn estimated_verify_ms(&self, m: usize) -> f64 {
        let warm = self.estimated_warm_verify_ms(m);
        if self.p_warm_1cb >= 0.999
            || (self.t_stream_ms_per_unique_expert <= 0.0 && self.t_stream_m1_ms.is_none())
        {
            return warm;
        }
        let stream = self.estimated_stream_verify_ms(m);
        self.p_warm_1cb * warm + (1.0 - self.p_warm_1cb) * stream
    }

    fn objective_for(&self, alpha: f64, d: usize, active_lanes: usize) -> f64 {
        let mut gain = 0.0f64;
        let mut term = 1.0f64;
        for _ in 0..=d {
            gain += term;
            term *= alpha;
        }
        let lanes = active_lanes.max(1);
        let m = lanes * (1 + d);
        let cost = (self.estimated_verify_ms(m) + (d as f64) * self.t_prop_step_ms).max(1e-3);
        gain / cost
    }

    fn choose_depth_for_lane(&self, lane_id: u64, d_cap_lane: usize, active_lanes: usize) -> usize {
        let st = self.lane_state(lane_id);
        if st.cooldown_remaining > 0 {
            return 0;
        }
        let lanes = active_lanes.max(1);
        let per_lane_tile_cap = (self.max_gemv_tokens / lanes).saturating_sub(1);
        let cap = self
            .d_max
            .min(d_cap_lane)
            .min(st.ramp_cap)
            .min(per_lane_tile_cap);
        if cap == 0 {
            return 0;
        }
        let mut best_d = 0usize;
        let mut best_rate = self.objective_for(st.alpha_hat, 0, lanes);
        for d in 1..=cap {
            let rate = self.objective_for(st.alpha_hat, d, lanes);
            if rate > best_rate {
                best_rate = rate;
                best_d = d;
            }
        }
        best_d
    }

    fn choose_depths_for_lanes(&self, lane_specs: &[(u64, usize)]) -> Vec<usize> {
        let l = lane_specs.len();
        if l == 0 {
            return Vec::new();
        }
        if l > self.max_gemv_tokens {
            return vec![0; l];
        }
        let mut depths: Vec<usize> = lane_specs
            .iter()
            .map(|&(lane_id, d_cap)| self.choose_depth_for_lane(lane_id, d_cap, l))
            .collect();
        let mut total_m: usize = depths.iter().map(|&d| 1 + d).sum();
        while total_m > self.max_gemv_tokens {
            let Some((drop_idx, _)) =
                depths
                    .iter()
                    .enumerate()
                    .filter(|&(_, &d)| d > 0)
                    .min_by(|&(i, _), &(j, _)| {
                        let ai = self.lane_state(lane_specs[i].0).alpha_hat;
                        let aj = self.lane_state(lane_specs[j].0).alpha_hat;
                        ai.total_cmp(&aj)
                    })
            else {
                break;
            };
            depths[drop_idx] -= 1;
            total_m -= 1;
        }
        depths
    }

    /// Record step timing for both warm GPU 1-CB hits and NVMe-streamed fallback steps:
    /// pure warm-GPU timing updates `t_prop_step_ms` and `ewma_verify_ms_by_m` without
    /// cold I/O contamination, while streamed fallback steps update `p_warm_1cb` and
    /// `t_stream_ms_per_unique_expert` normalized by coupon-collector `E_eff(M)`.
    fn observe_step_timing(
        &mut self,
        drafts: usize,
        m_verify: usize,
        propose_ms: f64,
        verify_ms: f64,
        warm_1cb: bool,
        aborted: bool,
    ) {
        let is_warm_step = warm_1cb && !aborted;
        let warm_sample = if is_warm_step { 1.0 } else { 0.0 };
        self.p_warm_1cb = (MTP_EWMA_DECAY * self.p_warm_1cb + (1.0 - MTP_EWMA_DECAY) * warm_sample)
            .clamp(0.0, 1.0);

        if is_warm_step {
            if drafts > 0 && propose_ms.is_finite() && propose_ms > 0.0 {
                let per_step = propose_ms / (drafts as f64);
                if per_step <= 4.0 * self.t_prop_step_ms.max(4.0) {
                    self.t_prop_step_ms =
                        MTP_EWMA_DECAY * self.t_prop_step_ms + (1.0 - MTP_EWMA_DECAY) * per_step;
                }
            }
            self.observe_verify_timing(m_verify, verify_ms);
        } else if verify_ms.is_finite() && verify_ms > 0.0 && m_verify > 0 {
            if m_verify == 1 {
                self.t_stream_m1_ms = Some(match self.t_stream_m1_ms {
                    None => verify_ms,
                    Some(prev) => MTP_EWMA_DECAY * prev + (1.0 - MTP_EWMA_DECAY) * verify_ms,
                });
                let warm_est_1 = self.estimated_warm_verify_ms(1);
                let excess_ms = (verify_ms - warm_est_1).max(0.0);
                let e1 = self.expected_unique_experts(1).max(1.0);
                let sample_per_expert = excess_ms / e1;
                self.t_stream_ms_per_unique_expert = MTP_EWMA_DECAY
                    * self.t_stream_ms_per_unique_expert
                    + (1.0 - MTP_EWMA_DECAY) * sample_per_expert;
            } else {
                let warm_est = self.estimated_warm_verify_ms(m_verify);
                let excess_ms = (verify_ms - warm_est).max(0.0);
                let extra_e = (self.expected_unique_experts(m_verify)
                    - self.expected_unique_experts(1))
                .max(1.0);
                let sample_per_expert = excess_ms / extra_e;
                self.t_stream_ms_per_unique_expert = MTP_EWMA_DECAY
                    * self.t_stream_ms_per_unique_expert
                    + (1.0 - MTP_EWMA_DECAY) * sample_per_expert;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_round(
        &mut self,
        lane_id: u64,
        drafts: usize,
        accepted: usize,
        m_verify: usize,
        propose_ms: f64,
        verify_ms: f64,
        warm_1cb: bool,
        aborted: bool,
        record_timing: bool,
    ) {
        if record_timing {
            self.observe_step_timing(drafts, m_verify, propose_ms, verify_ms, warm_1cb, aborted);
        }

        let st = self
            .lanes
            .entry(lane_id)
            .or_insert_with(|| MtpLaneDepthState::new(self.d_max));
        if drafts > 0 {
            let trials = if accepted < drafts {
                accepted + 1
            } else {
                drafts
            };
            let sample_alpha = (accepted as f64) / (trials.max(1) as f64);
            st.alpha_hat = (MTP_EWMA_DECAY * st.alpha_hat + (1.0 - MTP_EWMA_DECAY) * sample_alpha)
                .clamp(0.0, 1.0);
        }
        if aborted {
            st.cooldown_remaining = MTP_ABORT_COOLDOWN_ROUNDS;
            st.ramp_cap = 0;
        } else if st.cooldown_remaining > 0 {
            st.cooldown_remaining -= 1;
            if st.cooldown_remaining == 0 {
                st.ramp_cap = 1.min(self.d_max);
            }
        } else {
            st.ramp_cap = (st.ramp_cap + 1).min(self.d_max);
        }
    }

    fn observe_baseline_round(
        &mut self,
        lane_id: u64,
        m_verify: usize,
        verify_ms: f64,
        warm_1cb: bool,
        aborted: bool,
        record_timing: bool,
    ) {
        if record_timing {
            self.observe_step_timing(0, m_verify, 0.0, verify_ms, warm_1cb, aborted);
        }
        let st = self
            .lanes
            .entry(lane_id)
            .or_insert_with(|| MtpLaneDepthState::new(self.d_max));
        if aborted {
            st.cooldown_remaining = MTP_ABORT_COOLDOWN_ROUNDS;
            st.ramp_cap = 0;
        } else if st.cooldown_remaining > 0 {
            st.cooldown_remaining -= 1;
            if st.cooldown_remaining == 0 {
                st.ramp_cap = 1.min(self.d_max);
            }
        } else {
            st.ramp_cap = (st.ramp_cap + 1).min(self.d_max);
            // Relax stale low-acceptance estimates toward `MTP_ALPHA_PRIOR` over unobserved
            // baseline tokens using the same EWMA forgetting rate so a transient
            // high-entropy burst never permanently latches the lane at `d = 0`.
            if st.alpha_hat < MTP_ALPHA_PRIOR {
                st.alpha_hat =
                    MTP_EWMA_DECAY * st.alpha_hat + (1.0 - MTP_EWMA_DECAY) * MTP_ALPHA_PRIOR;
            }
        }
    }

    fn observe_verify_timing(&mut self, m_verify: usize, verify_ms: f64) {
        if !verify_ms.is_finite() || verify_ms <= 0.0 || m_verify == 0 {
            return;
        }
        // Reject transient OS/scheduler spikes (> 4x warm baseline) so one glitch never
        // starves speculation permanently.
        if self.has_warm_base && verify_ms > 4.0 * self.t_verify_base_ms.max(10.0) {
            return;
        }
        if m_verify <= 8 {
            self.ewma_verify_ms_by_m[m_verify] = Some(match self.ewma_verify_ms_by_m[m_verify] {
                None => verify_ms,
                Some(prev) => MTP_EWMA_DECAY * prev + (1.0 - MTP_EWMA_DECAY) * verify_ms,
            });
        }
        if m_verify == 1 {
            self.t_verify_base_ms = if self.has_warm_base {
                MTP_EWMA_DECAY * self.t_verify_base_ms + (1.0 - MTP_EWMA_DECAY) * verify_ms
            } else {
                self.has_warm_base = true;
                verify_ms
            };
        } else {
            let marginal = ((verify_ms - self.t_verify_base_ms) / ((m_verify - 1) as f64))
                .clamp(0.1, self.t_verify_base_ms);
            self.t_verify_marginal_ms =
                MTP_EWMA_DECAY * self.t_verify_marginal_ms + (1.0 - MTP_EWMA_DECAY) * marginal;
        }
    }

    fn forget_lane(&mut self, lane_id: u64) {
        self.lanes.remove(&lane_id);
    }
}

struct ActiveMistralLane {
    lane_id: u64,
    job: Job,
    session: MistralLarge5SessionState,
    drafter_ctx: Option<DrafterContext>,
    lookup_index: Option<LookupIndex>,
    prompt_tokens: Vec<u32>,
    vision_injections: Vec<OwnedVisionInjection>,
    prefill_cursor: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    restored_prefix_entry: Option<Arc<MistralLarge5CachedEntry>>,
    planned_checkpoints: Vec<usize>,
    checkpoint_idx: usize,
    stage: LaneStage,
    pending_token: Option<u32>,
    pending_dflash_commit: Option<PendingDflashCommit>,
    max_tokens: usize,
    generated_tokens: usize,
    ignore_eos: bool,
    sampler: CpuSamplerState,
    gpu_sampler: sampling::Sampler,
    streamer: MistralTextStreamer,
    thinking_budget: Option<ThinkingBudgetState>,
    has_visuals: bool,
    mtp_rounds: usize,
    mtp_drafts: usize,
    mtp_accepted: usize,
    mtp_propose_us: u64,
    mtp_verify_us: u64,
    mtp_start_opt_aborts: u64,
    mtp_start_mtp_aborts: u64,
}

impl ActiveMistralLane {
    fn finish_and_forget(
        mut self,
        reason: FinishReason,
        stop_string: Option<String>,
        intake: &ContinuousIntake<'_>,
    ) -> sampling::Sampler {
        if let Some(tail) = self.streamer.flush_remaining() {
            if !tail.is_empty() && reason != FinishReason::StopString {
                let _ = self.job.send_chunk(tail);
            }
        }
        let events = Arc::clone(&self.job.events);
        let outcome = Outcome::new(
            reason,
            self.prompt_tokens.len(),
            self.generated_tokens,
            stop_string,
        )
        .with_cache_usage(self.cached_tokens, self.cache_creation_tokens);
        self.job.finish(outcome);
        intake.forget_job(&events);
        self.gpu_sampler
    }

    fn fail_and_forget(self, error: GenerationError, intake: &ContinuousIntake<'_>) {
        let events = Arc::clone(&self.job.events);
        self.job.fail(error);
        intake.forget_job(&events);
    }
}

// ---------------------------------------------------------------------------
// Resident Engine Implementation
// ---------------------------------------------------------------------------

pub(crate) struct MistralLarge5Resident {
    model: MistralLarge5Model,
    tokenizer: MistralResidentTokenizer,
    chat_template: MistralLarge5ChatTemplate,
    disable_vision: bool,
    info: EngineInfo,
    planned_uma_bytes: u64,
    eos_ids: BTreeSet<u32>,
    bos_token_str: String,
    eos_token_str: String,
    turn_end_token_id: Option<u32>,
    thinking_boundary: Option<ThinkingBoundary>,
    model_sampling_defaults: SamplingOverrides,
    server_sampling_overrides: SamplingOverrides,
    max_concurrency: usize,
    max_images: usize,
    max_batch_tokens: usize,
    min_contended_chunk_rows: usize,
    page_size: usize,
    mask_eos_on_ignore_eos: bool,
    prefix_cache: Mutex<MistralLarge5PrefixCache>,
    speculator: MistralSpeculatorMode,
    mtp_depth_ctrl: NativeMtpDepthController,
    next_lane_id: u64,
    hotset_tracker: Option<ExpertHotsetTracker>,
    memory_guard: MemoryGuard,
    prefill_tracker: PrefillLatencyTracker,
    free_gpu_samplers: Vec<sampling::Sampler>,
    decode_forwards_count: usize,
}

impl Drop for MistralLarge5Resident {
    fn drop(&mut self) {
        let routed = self.model.routed_tokens_total();
        let model_ref = &self.model;
        maybe_save_hotset(
            &mut self.hotset_tracker,
            MODEL_TYPE,
            routed,
            true,
            |_, _| Some(model_ref.export_hotset_profile()),
        );
    }
}

fn read_mistral_generation_overrides(cfg: &MistralLarge5Config) -> SamplingOverrides {
    let g = &cfg.generation_config;
    SamplingOverrides {
        temperature: g.temperature,
        top_k: None,
        top_p: g.top_p,
        min_p: g.min_p,
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        banned_tokens: None,
        suffix_repetition_length: None,
        do_sample: g.do_sample,
    }
}

/// Load a `mistral_large5` checkpoint on the execution thread and build a [`MistralLarge5Resident`].
pub(crate) fn load_mistral_large5_with_pressure_and_options(
    directory: &Path,
    config: &EngineConfig,
    cold_override: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<Box<dyn Resident>, EngineError> {
    if config.context == 0 {
        return Err(EngineError::Model("context must be at least 1".to_string()));
    }
    if config.max_concurrency == 0 {
        return Err(EngineError::Model(
            "max_concurrency must be at least 1".to_string(),
        ));
    }

    let is_gguf = !is_mistral_large5_dir(directory) && is_mistral_large5_gguf_path(directory);

    let (
        ml5_cfg,
        tokenizer,
        chat_template,
        safetensors_probe,
        gguf_probe,
        weights_digest,
        has_mtp_weights,
        gguf_vocab_formats,
        vision_enabled_for_ns,
    ) = if is_gguf {
        let explicit_mmproj = if config.disable_vision {
            None
        } else {
            config.mmproj_path.as_deref()
        };
        let probe = MistralLarge5GgufWeights::open_with_mmproj(directory, explicit_mmproj)
            .map_err(|e| EngineError::Model(format!("cannot open nemochonk GGUF weights: {e}")))?;
        let cfg = probe.config().clone();
        config
            .overrides
            .validate_banned("EngineConfig.overrides", cfg.text_config.vocab_size)
            .map_err(|e| EngineError::InvalidConfig(e.to_string()))?;
        let tok = probe.tokenizer().map_err(|e| {
            EngineError::Model(format!("cannot parse nemochonk GGUF tokenizer: {e}"))
        })?;
        let chat_template = MistralLarge5ChatTemplate::from_gguf_shard_set(probe.shards())
            .or_else(|_| {
                MistralLarge5ChatTemplate::from_source(
                    mistral_large5::DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE.to_string(),
                )
            })
            .map_err(|e| EngineError::Model(format!("cannot load nemochonk chat template: {e}")))?;
        let digest = probe.weight_identity().to_string();
        let embed_fmt = probe.embed_ggml_format;
        let head_fmt = ggml_type_to_weight_format(probe.vocabulary_descriptor().output.ggml_type);
        let vision_active = !config.disable_vision && probe.mmproj_path.is_some();
        (
            cfg,
            MistralResidentTokenizer::Gguf(Box::new(tok)),
            chat_template,
            None,
            Some(probe),
            digest,
            false,
            Some((embed_fmt, head_fmt)),
            vision_active,
        )
    } else {
        let cfg = MistralLarge5Config::from_dir(directory)
            .map_err(|e| EngineError::Model(format!("cannot load mistral_large5 config: {e}")))?;
        config
            .overrides
            .validate_banned("EngineConfig.overrides", cfg.text_config.vocab_size)
            .map_err(|e| EngineError::InvalidConfig(e.to_string()))?;

        let tok_path = directory.join(TOKENIZER_FILE);
        let tok_raw = fs::read_to_string(&tok_path)
            .map_err(|e| EngineError::Model(format!("cannot read {}: {e}", tok_path.display())))?;
        let tok = Tokenizer::from_json(&tok_raw)
            .map_err(|e| EngineError::Model(format!("cannot parse tokenizer.json: {e}")))?;
        let chat_template = MistralLarge5ChatTemplate::from_dir_or_default(directory)
            .map_err(|e| EngineError::Model(format!("cannot load chat template: {e}")))?;

        // Inspect weights metadata cheaply before opening Metal so we can load any
        // persisted `ExpertHotsetProfile` v2 cleanly; `MistralLarge5Model::open`
        // plans per-layer MoE slots via Context-First live wireable UMA conservation.
        let probe = mistral_large5::MistralLarge5Weights::open_dir(directory)
            .map_err(|e| EngineError::Model(format!("cannot open mistral_large5 weights: {e}")))?;
        let digest = probe.weight_identity().to_string();
        let has_mtp = cfg.has_mtp() && probe.has_mtp_weights();
        let vision_active = !config.disable_vision && cfg.has_vision();
        (
            cfg,
            MistralResidentTokenizer::Hf(Box::new(tok)),
            chat_template,
            Some(probe),
            None,
            digest,
            has_mtp,
            None,
            vision_active,
        )
    };
    let tc = &ml5_cfg.text_config;
    let context = config.context.min(tc.max_position_embeddings);
    let max_concurrency = config.max_concurrency.clamp(1, crate::engine::GROUP_LIMIT);
    let max_images = config.max_images.max(1);
    let total_uma = metal::os::total_memory_bytes().unwrap_or(0);
    let managed_uma = metal::os::managed_memory_bytes().unwrap_or(total_uma);
    let max_batch_tokens =
        compute_cold_prefill_chunk_tokens(tc.n_routed_experts, tc.num_experts_per_tok, managed_uma)
            .min(context.max(16))
            .max(16);
    let min_contended_chunk_rows =
        compute_contended_prefill_min_rows(tc.n_routed_experts, tc.num_experts_per_tok);

    let page_size = config
        .prefix_cache
        .as_ref()
        .map_or(DEFAULT_KV_PAGE_SIZE, |pc| pc.page_size.max(1));
    let base_pages = context.div_ceil(page_size).max(2);
    // Align auto KV pool sizing with `planner.rs`'s `pool_factor` (`1` for single-lane
    // generate without prefix cache, `2` for multi-lane serve without prefix cache, `3`
    // when prefix cache is enabled), and honor explicit `--kv-pool-bytes` directly
    // clamped only to `base_pages` (matching `qwen3_5_resident.rs` / `muse_glimmer_resident.rs`).
    let pool_factor: usize = if config.prefix_cache.is_some() {
        3
    } else if max_concurrency > 1 {
        2
    } else {
        1
    };
    let full_layers = tc.full_attention_layer_count().max(1);
    let kv_layout = KvPoolLayout::new(
        config.kv_format,
        full_layers,
        page_size,
        tc.num_key_value_heads,
        tc.head_dim,
    )
    .map_err(|e| EngineError::Device(e.to_string()))?;
    let kv_pool_pages_resolved = match config.kv_pool_bytes {
        Some(bytes) => (bytes as usize)
            .checked_div(kv_layout.slot_bytes())
            .unwrap_or(base_pages)
            .max(base_pages),
        None => base_pages.saturating_mul(pool_factor),
    };
    let kv_pool_pages = Some(kv_pool_pages_resolved);
    let t_pool_tokens = kv_pool_pages_resolved.saturating_mul(page_size);
    let kv_pool_bytes = kv_layout
        .slot_bytes()
        .saturating_mul(kv_pool_pages_resolved);
    let prefix_cache_reserve_bytes = config
        .prefix_cache
        .as_ref()
        .map_or(0usize, |pc| usize::try_from(pc.hot_bytes).unwrap_or(0));

    // Probe optional DFlash2 drafter BEFORE `Device::open` so `STANDALONE_DRAFTER_KERNELS`
    // are compiled into the target's Metal device cleanly and its exact GPU footprint is
    // budgeted upfront before MoE slot pool sizing.
    //
    // Dual-speculator auto selection (`has_mtp_weights && sc.fail_open`):
    // Evaluate static physical host UMA (`static_full_resident_moe_fits`, never volatile
    // `vm_stat` desktop headroom so SSD prefix-cache namespaces stay deterministic).
    // - If all routed MoE experts fit 100% `FullResident` alongside DFlash2 -> select DFlash2.
    // - Otherwise (streamed MoE) -> fall back to built-in `NativeMtp` and skip DFlash2 GPU
    //   upload so `~2.7 GiB` UMA stays available for MoE expert slots.
    let mut preopened_drafter: Option<Drafter> = None;
    let mut extra_kernels: Vec<&'static str> = sampling::KERNELS.to_vec();
    let mut planned_speculator_bytes = 0usize;
    let mut preallocate_gdp_snap_slots = 0usize;
    let mut prefer_dflash2 = false;
    if !options.disable_speculative {
        if let Some(sc) = &config.speculative {
            match Drafter::open(&sc.drafter) {
                Ok(d) => {
                    if let Err(err) = d.validate_against_target(
                        tc.num_hidden_layers,
                        tc.hidden_size,
                        tc.vocab_size,
                    ) {
                        let msg = format!(
                            "incompatible DFlash2 drafter '{}': {err}",
                            sc.drafter.display()
                        );
                        if sc.fail_open {
                            metal::log_warn!(
                                metal::log::LogDomain::Speculative,
                                model = MODEL_TYPE,
                                "{msg}; continuing without it"
                            );
                        } else {
                            return Err(EngineError::Model(msg));
                        }
                    } else {
                        let geom = d.geometry();
                        let tap_max_rows = max_batch_tokens
                            .max(geom.block_size)
                            .max(MAX_GDP_TREE_NODES);
                        let tap_bytes = tap_max_rows
                            .saturating_mul(tc.hidden_size)
                            .saturating_mul(size_of::<f32>());
                        let total_tap_bytes = tap_bytes.saturating_mul(d.target_layer_ids().len());
                        let padded_rows = geom.block_size.max(16).div_ceil(64) * 64;
                        let vocab_act_bytes = padded_rows
                            .saturating_mul(tc.hidden_size)
                            .saturating_mul(size_of::<u16>())
                            .max(64);
                        let aux_bytes = total_tap_bytes.saturating_add(vocab_act_bytes);
                        let d_planned = d
                            .planned_resident_bytes_with_max_context(context)
                            .unwrap_or(0);
                        let candidate_speculator_bytes = d_planned.saturating_add(aux_bytes);
                        let d_max_p = sc
                            .max_proposals
                            .unwrap_or(geom.block_size.saturating_sub(1).clamp(1, 7))
                            .min(MAX_GDP_TREE_NODES.saturating_sub(1));
                        let candidate_gdp_snap_slots =
                            d_max_p.saturating_add(2).min(MAX_GDP_TREE_NODES);

                        let dflash2_fits_full_resident = if sc.fail_open && has_mtp_weights {
                            let total_uma_bytes = metal::os::total_memory_bytes().unwrap_or(0);
                            let fallback_ws = ((u128::from(total_uma_bytes) * 3) / 4) as u64;
                            let working_set_bytes = Device::open(&[])
                                .map(|dev| dev.recommended_max_working_set_bytes().max(1))
                                .unwrap_or(fallback_ws);
                            let scratch_bytes = MistralLarge5Model::estimate_scratch_arena_bytes(
                                &ml5_cfg,
                                context,
                                max_batch_tokens,
                                metal::nn::dsa::DEFAULT_DSA_TOK_MICRO_BATCH,
                                true,
                            );
                            let extra_scratch_bytes = scratch_bytes.saturating_sub(
                                mistral_large5::DEFAULT_PLANNER_SCRATCH_RESERVE_BYTES as usize,
                            );
                            let (non_expert_bytes, routed_expert_bytes) =
                                if let Some(weights_probe) = safetensors_probe.as_ref() {
                                    let non_exp = weights_probe
                                        .estimate_non_expert_trunk_bytes()
                                        .saturating_add(extra_scratch_bytes);
                                    let routed = weights_probe
                                        .build_expert_disk_index(&ml5_cfg)
                                        .map(|idx| idx.total_trunk_expert_bytes())
                                        .unwrap_or_else(|_| {
                                            tc.moe_layer_count()
                                                .saturating_mul(tc.n_routed_experts)
                                                .saturating_mul(
                                                    ml5_cfg.estimated_trunk_bytes_per_expert(),
                                                )
                                        });
                                    (non_exp, routed)
                                } else if let Some(gp) = gguf_probe.as_ref() {
                                    (
                                        gp.non_expert_trunk_bytes
                                            .saturating_add(extra_scratch_bytes),
                                        gp.total_expert_bytes,
                                    )
                                } else {
                                    (extra_scratch_bytes, 0)
                                };
                            let dflash2_conserved = compute_conserved_uma_reserves(
                                tc,
                                context,
                                max_concurrency,
                                t_pool_tokens,
                                pool_factor,
                                false,
                                prefix_cache_reserve_bytes,
                            );
                            let fixed_non_expert_bytes = non_expert_bytes
                                .saturating_add(kv_pool_bytes)
                                .saturating_add(
                                    max_concurrency.saturating_mul(tc.total_gdp_state_bytes()),
                                )
                                .saturating_add(dflash2_conserved.total_trunk_dsa_bytes)
                                .saturating_add(
                                    candidate_gdp_snap_slots
                                        .saturating_mul(tc.total_gdp_state_bytes()),
                                );
                            mistral_large5::static_full_resident_moe_fits(
                                working_set_bytes,
                                total_uma_bytes,
                                options.expert_residency,
                                fixed_non_expert_bytes as u64,
                                routed_expert_bytes as u64,
                                candidate_speculator_bytes as u64,
                            )
                        } else {
                            false
                        };

                        if should_prefer_dflash2(
                            options.disable_speculative,
                            has_mtp_weights,
                            config.speculative.as_ref(),
                            dflash2_fits_full_resident,
                        ) {
                            if let Some((embed_fmt, head_fmt)) = gguf_vocab_formats {
                                let probe_tier = Device::open(&[])
                                    .map(|dev| HardwareTier::from_device(&dev))
                                    .unwrap_or(HardwareTier::TensorOps);
                                for &k in
                                    required_dflash2_kernels(embed_fmt, head_fmt, probe_tier).iter()
                                {
                                    if !extra_kernels.contains(&k) {
                                        extra_kernels.push(k);
                                    }
                                }
                            } else {
                                for &k in STANDALONE_DRAFTER_KERNELS {
                                    if !extra_kernels.contains(&k) {
                                        extra_kernels.push(k);
                                    }
                                }
                            }
                            planned_speculator_bytes = candidate_speculator_bytes;
                            preallocate_gdp_snap_slots = candidate_gdp_snap_slots;
                            preopened_drafter = Some(d);
                            prefer_dflash2 = true;
                        } else {
                            metal::log_info!(
                                metal::log::LogDomain::Speculative,
                                model = MODEL_TYPE,
                                "dual-speculator checkpoint exceeds static full-resident UMA with bundled DFlash2 '{}' ({} bytes); auto-selecting built-in native MTP (skipping DFlash2 GPU upload)",
                                sc.drafter.display(),
                                candidate_speculator_bytes
                            );
                        }
                    }
                }
                Err(err) if sc.fail_open => {
                    metal::log_warn!(
                        metal::log::LogDomain::Speculative,
                        model = MODEL_TYPE,
                        "auto-discovered speculator '{}' failed to open ({err}); continuing without it",
                        sc.drafter.display()
                    );
                }
                Err(err) => {
                    return Err(EngineError::Model(format!(
                        "cannot open DFlash2 drafter '{}': {err}",
                        sc.drafter.display()
                    )));
                }
            }
        }
    }
    let reserve_native_mtp =
        !options.disable_speculative && preopened_drafter.is_none() && has_mtp_weights;
    if reserve_native_mtp {
        preallocate_gdp_snap_slots = ml5_cfg.mtp_depth().max(1).saturating_add(2);
    }

    let conserved = compute_conserved_uma_reserves(
        tc,
        context,
        max_concurrency,
        t_pool_tokens,
        pool_factor,
        reserve_native_mtp,
        prefix_cache_reserve_bytes,
    );
    // Shared MTP `KvPagePool` holds `Arc<PhysicalPage>` handles for both active lanes
    // and live hot-prefix snapshots (same occupancy model as trunk `KvPagePool`), so it
    // sizes to `pool_factor` (`3` when prefix cache is on, `2` for `c>1`, `1` for `c==1`),
    // while active session DSA buffers stay bounded by `conserved.mtp_factor = min(c, pool_factor)`.
    let mtp_kv_pool_pages = match config.kv_pool_bytes {
        Some(_) => kv_pool_pages,
        None => Some(base_pages.saturating_mul(pool_factor)),
    };
    let planned_extra_uma_bytes = conserved
        .extra_lanes_uma_bytes
        .saturating_add(conserved.mtp_extra_dsa_bytes);

    let runtime_opts = MistralLarge5RuntimeOptions {
        max_context: context,
        max_batch_tokens,
        kv_format: config.kv_format,
        page_size,
        kv_pool_pages,
        mtp_kv_pool_pages,
        expert_residency: options.expert_residency,
        auto_expert_pool_cap_bytes: options.auto_expert_pool_cap_bytes,
        streamed_slots_per_layer: None,
        include_vision_kernels: !config.disable_vision && ml5_cfg.has_vision(),
        extra_kernels,
        planned_speculator_bytes,
        planned_extra_uma_bytes,
        planned_prefix_cache_bytes: conserved.planned_out_of_pool_prefix_bytes,
        reserve_native_mtp,
        preallocate_gdp_snap_slots,
        ..MistralLarge5RuntimeOptions::default()
    };

    let mut model = if let Some(gp) = gguf_probe {
        MistralLarge5Model::from_gguf_weights(gp, runtime_opts)
            .map_err(|e| EngineError::Model(format!("cannot open nemochonk GGUF model: {e}")))?
    } else {
        MistralLarge5Model::open(directory, runtime_opts)
            .map_err(|e| EngineError::Model(format!("cannot open mistral_large5 model: {e}")))?
    };
    let weights_digest = if model.weight_identity().is_empty() {
        weights_digest
    } else {
        model.weight_identity().to_string()
    };
    if config.gpu_keepalive {
        let _ = model.device().start_gpu_keepalive();
    }

    // Compute exact resident trunk expert bytes, scratch bytes, and token-conserving
    // per-lane GDP + DSA state bytes before evaluating `spec::MemoryGate` and `planned_uma_bytes`.
    let is_streamed = !model.all_moe_layers_promoted();
    let moe_layers = tc.moe_layer_count();
    let resident_expert_bytes = model.total_moe_pool_bytes();
    let per_lane_gdp_and_dsa_bytes = max_concurrency
        .saturating_mul(tc.total_gdp_state_bytes())
        .saturating_add(conserved.total_trunk_dsa_bytes);

    // Resolve unified dual-speculator mode:
    // 1. Explicit DFlash2 drafter (`--speculative` / `--speculative-hf`, `fail_open == false`),
    //    or auto-discovered DFlash2 when checkpoint lacks native MTP weights,
    // 2. Built-in native 3-token MoE-MTP (`mtp.layers.0`, taking default precedence over
    //    auto-discovered bundled `dflash2/`),
    // 3. `LookupIndex` fallback if lookup window > 0 without a neural drafter,
    // 4. `Off`.
    let native_lookup_fallback = |window_opt: Option<usize>, max_p_opt: Option<usize>| {
        let window = window_opt.unwrap_or(0);
        if window > 0 {
            MistralSpeculatorMode::LookupOnly {
                window,
                max_proposals: max_p_opt
                    .unwrap_or(DEFAULT_LOOKUP_MAX_PROPOSALS)
                    .clamp(1, MAX_GDP_TREE_NODES.saturating_sub(1)),
            }
        } else {
            MistralSpeculatorMode::Off {
                reason: "no drafter".to_string(),
            }
        }
    };
    let speculator = if options.disable_speculative {
        MistralSpeculatorMode::Off {
            reason: "disabled (--no-speculative)".to_string(),
        }
    } else if prefer_dflash2 {
        let sc = config
            .speculative
            .as_ref()
            .expect("prefer_dflash2 requires config.speculative");
        if let Some(dflash) = MistralDflash2Speculator::open_and_upload(
            &model,
            sc,
            context,
            max_batch_tokens,
            max_concurrency,
            resident_expert_bytes,
            per_lane_gdp_and_dsa_bytes,
            preopened_drafter,
        )? {
            MistralSpeculatorMode::Dflash2(Box::new(dflash))
        } else if has_mtp_weights {
            model
                .ensure_mtp()
                .map_err(|e| EngineError::Model(format!("cannot load native MTP: {e}")))?;
            let depth = ml5_cfg.mtp_depth().max(1);
            let max_p = options
                .speculative_max_proposals
                .or(sc.max_proposals)
                .unwrap_or(depth)
                .clamp(1, depth);
            MistralSpeculatorMode::NativeMtp {
                depth,
                max_proposals: max_p,
            }
        } else {
            let win = options
                .speculative_lookup_window
                .unwrap_or_else(|| sc.suffix_lookup_window());
            if win > 0 {
                MistralSpeculatorMode::LookupOnly {
                    window: win,
                    max_proposals: options
                        .speculative_max_proposals
                        .or(sc.max_proposals)
                        .unwrap_or(DEFAULT_LOOKUP_MAX_PROPOSALS)
                        .clamp(1, MAX_GDP_TREE_NODES.saturating_sub(1)),
                }
            } else {
                MistralSpeculatorMode::Off {
                    reason: "drafter skipped".to_string(),
                }
            }
        }
    } else if has_mtp_weights {
        model
            .ensure_mtp()
            .map_err(|e| EngineError::Model(format!("cannot load native MTP: {e}")))?;
        let depth = ml5_cfg.mtp_depth().max(1);
        let max_p = options
            .speculative_max_proposals
            .or_else(|| config.speculative.as_ref().and_then(|sc| sc.max_proposals))
            .unwrap_or(depth)
            .clamp(1, depth);
        MistralSpeculatorMode::NativeMtp {
            depth,
            max_proposals: max_p,
        }
    } else {
        let win = match options.speculative_lookup_window {
            Some(w) => Some(w),
            None if options.speculative_max_proposals.is_some() => {
                Some(spec::DEFAULT_LOOKUP_WINDOW_TOKENS)
            }
            None => config
                .speculative
                .as_ref()
                .map(|sc| sc.suffix_lookup_window())
                .filter(|&w| w > 0),
        };
        native_lookup_fallback(
            win,
            options
                .speculative_max_proposals
                .or_else(|| config.speculative.as_ref().and_then(|sc| sc.max_proposals)),
        )
    };

    // Geometry-derived prefix cache sizing bounded by `uma_remaining / 4`.
    let working_set = model.device().recommended_max_working_set_bytes() as usize;
    let drafter_resident_bytes = match &speculator {
        MistralSpeculatorMode::Dflash2(d) => d
            .drafter
            .planned_resident_bytes_with_max_context(context)
            .unwrap_or(0)
            .saturating_add(d.aux_gpu_bytes),
        _ => 0,
    };
    let mtp_kv_and_dsa_bytes = if speculator.is_native_mtp() {
        let mtp_kv = model.mtp_kv_pool().map_or(0, |p| {
            usize::try_from(p.total_bytes()).unwrap_or(usize::MAX)
        });
        let mtp_dsa = conserved.mtp_total_dsa_bytes;
        mtp_kv.saturating_add(mtp_dsa)
    } else {
        0
    };
    let allocated = model
        .non_expert_gpu_bytes()
        .saturating_add(model.scratch_gpu_bytes())
        .saturating_add(resident_expert_bytes)
        .saturating_add(usize::try_from(model.kv_pool().total_bytes()).unwrap_or(usize::MAX))
        .saturating_add(per_lane_gdp_and_dsa_bytes)
        .saturating_add(model.mtp_gpu_bytes())
        .saturating_add(mtp_kv_and_dsa_bytes)
        .saturating_add(drafter_resident_bytes);
    let uma_remaining = working_set.saturating_sub(allocated);
    let drafter_geom = speculator.dflash2_geometry();
    let single_ckpt_bytes = mistral_large5_full_context_checkpoint_bytes(
        &ml5_cfg,
        context,
        config.kv_format,
        speculator.is_native_mtp(),
        drafter_geom.as_ref(),
    );
    let auto_hot_budget =
        mistral_large5_auto_hot_budget_bytes(single_ckpt_bytes, max_concurrency, uma_remaining);

    let model_key = format!(
        "{}/{}",
        if is_gguf {
            NEMOCHONK_GGUF_ARCHITECTURE
        } else {
            MODEL_TYPE
        },
        tc.num_hidden_layers
    );
    let layout_key = mistral_layout_tag(
        &ml5_cfg,
        config.kv_format,
        page_size,
        speculator.is_native_mtp(),
        &speculator.tag(),
        is_gguf,
        vision_enabled_for_ns,
    );

    let prefix_cache = match &config.prefix_cache {
        Some(pc_cfg) => {
            let mut effective_pc_cfg = pc_cfg.clone();
            if effective_pc_cfg.hot_bytes > 0 {
                let in_pool_kv_bytes = usize::try_from(model.kv_pool().total_bytes())
                    .unwrap_or(usize::MAX)
                    .saturating_add(model.mtp_kv_pool().map_or(0, |p| {
                        usize::try_from(p.total_bytes()).unwrap_or(usize::MAX)
                    }));
                // Each DFlash2 checkpoint carries an un-paged drafter KV snapshot alongside
                // `meta_and_gdp`; budget its out-of-pool hot cache share symmetrically with
                // `MAX_PREFIX_GDP_CHECKPOINTS_RESERVE`, bounded by remaining UMA headroom.
                let drafter_prefix_cap = drafter_geom.as_ref().map_or(0, |g| {
                    MAX_PREFIX_GDP_CHECKPOINTS_RESERVE
                        .saturating_mul(drafter_checkpoint_kv_bytes(g, context))
                        .min(uma_remaining / MISTRAL_UMA_HOT_CACHE_DIVISOR)
                });
                let logical_elastic_cap = in_pool_kv_bytes
                    .saturating_add(model.reserved_prefix_cache_bytes())
                    .saturating_add(drafter_prefix_cap)
                    .max(MIN_MISTRAL_AUTO_HOT_CACHE_BYTES)
                    as u64;
                effective_pc_cfg.hot_bytes = effective_pc_cfg.hot_bytes.min(logical_elastic_cap);
            }
            MistralLarge5PrefixCache::open(
                &effective_pc_cfg,
                cold_override,
                options.cold_dir_optional,
                &model_key,
                &weights_digest,
                &layout_key,
                auto_hot_budget,
            )?
        }
        None => MistralLarge5PrefixCache::disabled(page_size),
    };

    // Startup `ExpertHotsetTracker` v2 prewarming across the 28 trunk MoE layers.
    let cold_dir_for_hotset = prefix_cache.cold_root().map(Path::to_path_buf);
    let startup_hotset = load_startup_hotset_profile(
        options.expert_residency,
        cold_dir_for_hotset.as_deref(),
        cold_dir_for_hotset.as_slice(),
        &weights_digest,
        moe_layers,
        tc.n_routed_experts,
        tc.num_experts_per_tok,
    );
    let hotset_tracker = init_hotset_tracker_and_prewarm(
        MODEL_TYPE,
        is_streamed,
        options.expert_residency,
        cold_dir_for_hotset.as_deref(),
        &weights_digest,
        Some((moe_layers, tc.n_routed_experts, tc.num_experts_per_tok)),
        startup_hotset.as_ref(),
        |profile| model.prewarm_expert_hotset(profile).unwrap_or(0),
    );

    // Build EOS stop set and Mistral `[THINK]` / `[/THINK]` thinking boundary.
    let mut eos_ids: BTreeSet<u32> = ml5_cfg
        .generation_config
        .eos_token_ids
        .iter()
        .copied()
        .collect();
    eos_ids.insert(tc.eos_token_id);
    if let Some(id) = tokenizer.id_of(TOK_EOS) {
        eos_ids.insert(id);
    }

    let bos_token_str = tokenizer
        .decode(&[tc.bos_token_id])
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "<s>".to_string());
    let eos_token_str = tokenizer
        .decode(&[tc.eos_token_id])
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| TOK_EOS.to_string());
    let turn_end_token_id = tokenizer.id_of(TOK_INST_CLOSE).or(Some(tc.eos_token_id));

    let think_open_id = tokenizer.id_of(TOK_THINK_OPEN);
    let think_close_id = tokenizer.id_of(TOK_THINK_CLOSE);
    let thinking_boundary = ThinkingBoundary::from_mistral_large5(
        think_open_id,
        think_close_id,
        think_close_id.into_iter().collect(),
    );

    let model_sampling_defaults = if config.ignore_model_generation_config {
        SamplingOverrides::default()
    } else {
        read_mistral_generation_overrides(&ml5_cfg)
    };
    let resolved_defaults = SamplingResolution::resolve(
        &SamplingOverrides::default(),
        &config.overrides,
        &model_sampling_defaults,
    );

    let prefix_cache_summary = if prefix_cache.enabled {
        PrefixCacheSummary::On {
            page_size: prefix_cache.page_size,
            hot_budget_bytes: prefix_cache.hot_budget_bytes as u64,
            cold_tier: prefix_cache.cold_root().map(|p| p.display().to_string()),
        }
    } else {
        PrefixCacheSummary::Off
    };

    let experts_summary = if is_streamed {
        let total_expert_bytes = model.expert_disk_index().total_trunk_expert_bytes() as u64;
        let total_experts = moe_layers.saturating_mul(tc.n_routed_experts);
        let resident_slots = model.total_moe_slot_count();
        let resident_bytes = resident_expert_bytes as u64;
        Some(ExpertResidencySummary::Streamed {
            resident_bytes,
            total_expert_bytes,
            resident_slots,
            total_experts,
        })
    } else {
        Some(ExpertResidencySummary::Resident)
    };

    let startup_log = StartupEntryLog {
        device: DeviceSummary::from_device(model.device()),
        model: ModelSummary {
            model_type: if is_gguf {
                NEMOCHONK_GGUF_ARCHITECTURE.to_string()
            } else {
                MODEL_TYPE.to_string()
            },
            topology: ModelTopology::SparseMoe,
            context,
            concurrency: max_concurrency,
        },
        precision: PrecisionSummary {
            weight_format: detect_weight_format(directory),
            kv_format: config.kv_format.to_string(),
            activation_format: config.activation_format.to_string(),
        },
        prefill_acceleration: PrefillAccelerationSummary::gpu_non_dense(),
        experts: experts_summary,
        ple: None,
        speculative: speculator.summary(),
        prefix_cache: prefix_cache_summary,
    };
    startup_log.emit();

    let planned_uma_bytes = allocated.saturating_add(if prefix_cache.enabled {
        model.reserved_prefix_cache_bytes()
    } else {
        0
    }) as u64;
    let info = EngineInfo {
        hidden_size: tc.hidden_size,
        num_hidden_layers: tc.num_hidden_layers,
        full_attention_layers: tc.full_attention_layer_count(),
        vocab_size: tc.vocab_size,
        context,
        max_context: tc.max_position_embeddings,
        queue_capacity: config.queue_capacity,
        max_concurrency,
        sampling: resolved_defaults.params,
        eos_token_ids: eos_ids.iter().copied().collect(),
        device_name: model.device().name(),
    };
    let mtp_d_max = match &speculator {
        MistralSpeculatorMode::NativeMtp { max_proposals, .. } => *max_proposals,
        _ => 0,
    };
    let mtp_gemv_cap = 8;
    let has_q2_head = model.q2_draft_lm_head_bytes() > 0;
    let n_routed_experts = tc.n_routed_experts;
    let num_experts_per_tok = tc.num_experts_per_tok;

    let initial_gpu_sampler = sampling::Sampler::new(model.device(), tc.vocab_size)
        .map_err(|e| EngineError::Device(format!("cannot initialize GPU sampler: {e}")))?;

    Ok(Box::new(MistralLarge5Resident {
        model,
        tokenizer,
        chat_template,
        disable_vision: config.disable_vision,
        info,
        planned_uma_bytes,
        eos_ids,
        bos_token_str,
        eos_token_str,
        turn_end_token_id,
        thinking_boundary,
        model_sampling_defaults,
        server_sampling_overrides: config.overrides.clone(),
        max_concurrency,
        max_images,
        max_batch_tokens,
        min_contended_chunk_rows,
        page_size,
        mask_eos_on_ignore_eos: options.mask_eos_on_ignore_eos,
        prefix_cache: Mutex::new(prefix_cache),
        speculator,
        mtp_depth_ctrl: NativeMtpDepthController::new(mtp_d_max, mtp_gemv_cap, has_q2_head)
            .with_moe_geometry(n_routed_experts, num_experts_per_tok),
        next_lane_id: 1,
        hotset_tracker,
        memory_guard: MemoryGuard::new(pressure),
        prefill_tracker: PrefillLatencyTracker::new(MISTRAL_CONTENDED_SHORT_GAP_MS)
            .with_min_contended_rows(min_contended_chunk_rows)
            .with_long_kv_decode_gap_target_ms(MISTRAL_CONTENDED_DECODE_GAP_MS)
            .with_long_kv_min_contended_rows(min_contended_chunk_rows),
        free_gpu_samplers: vec![initial_gpu_sampler],
        decode_forwards_count: 0,
    }))
}

impl MistralLarge5Resident {
    fn render_prompt(
        &mut self,
        request: &GenerationRequest,
    ) -> Result<RenderedMistralPrompt, GenerationError> {
        let effort = resolve_mistral_reasoning_effort(request)?;
        if let Some(prompt) = &request.prompt {
            let tokens = self
                .tokenizer
                .encode(prompt)
                .map_err(|e| GenerationError::Tokenizer(e.to_string()))?;
            if tokens.is_empty() {
                return Err(invalid("the prompt produced no tokens"));
            }
            return Ok(RenderedMistralPrompt {
                tokens,
                is_chat: false,
                effort,
                vision_injections: Vec::new(),
            });
        }

        let mut raw_images = Vec::new();
        let mut lowered = Vec::with_capacity(request.messages.len());
        for msg in &request.messages {
            lowered.push(lower_mistral_message(
                msg,
                &mut raw_images,
                self.max_images,
            )?);
        }

        let tools_json: Vec<JsonValue> = if request.tool_choice == Some(ToolChoice::None) {
            Vec::new()
        } else {
            request.tools.iter().map(|t| t.to_wire_json()).collect()
        };

        let rendered = self
            .chat_template
            .render(
                &lowered,
                &RenderOptions {
                    tools: &tools_json,
                    reasoning_effort: effort,
                    add_generation_prompt: true,
                    bos_token: &self.bos_token_str,
                    eos_token: &self.eos_token_str,
                },
            )
            .map_err(|e| GenerationError::Tokenizer(e.to_string()))?;

        let raw_tokens = self
            .tokenizer
            .encode(&rendered)
            .map_err(|e| GenerationError::Tokenizer(e.to_string()))?;
        if raw_tokens.is_empty() {
            return Err(invalid("the rendered conversation produced no tokens"));
        }

        if raw_images.is_empty() {
            return Ok(RenderedMistralPrompt {
                tokens: raw_tokens,
                is_chat: true,
                effort,
                vision_injections: Vec::new(),
            });
        }

        // Lazily load Pixtral 30-layer vision encoder ONLY on first multimodal request!
        if self.disable_vision {
            return Err(GenerationError::Unsupported(
                "vision disabled (--no-vision)".to_string(),
            ));
        }
        if !self.model.config().has_vision()
            || !self.model.weights().has_vision_weights(self.model.config())
        {
            return Err(GenerationError::Unsupported(
                "mistral_large5 checkpoint does not include a Pixtral vision encoder".to_string(),
            ));
        }
        self.model
            .ensure_vision_encoder()
            .map_err(map_mistral_error)?;
        let mut encoded = Vec::with_capacity(raw_images.len());
        for img in &raw_images {
            let pair = self.model.encode_image(img).map_err(map_mistral_error)?;
            encoded.push(pair);
        }
        let cfg = self.model.config().clone();
        let (tokens, vision_injections) = expand_pixtral_images(&raw_tokens, &encoded, &cfg)?;
        Ok(RenderedMistralPrompt {
            tokens,
            is_chat: true,
            effort,
            vision_injections,
        })
    }

    fn admit_job(&mut self, job: Job, intake: &ContinuousIntake<'_>) -> Option<ActiveMistralLane> {
        job.mark_started();
        if let Err(err) = validate_mistral_request(&job.request) {
            let events = Arc::clone(&job.events);
            job.fail(err);
            intake.forget_job(&events);
            return None;
        }
        if job.is_cancelled() {
            let events = Arc::clone(&job.events);
            job.finish(Outcome::new(FinishReason::Cancelled, 0, 0, None));
            intake.forget_job(&events);
            return None;
        }

        let rendered = match self.render_prompt(&job.request) {
            Ok(r) => r,
            Err(err) => {
                let events = Arc::clone(&job.events);
                job.fail(err);
                intake.forget_job(&events);
                return None;
            }
        };

        let prompt_len = rendered.tokens.len();
        if prompt_len >= self.info.context {
            let events = Arc::clone(&job.events);
            job.fail(GenerationError::PromptTooLong {
                prompt_tokens: prompt_len,
                context: self.info.context,
            });
            intake.forget_job(&events);
            return None;
        }

        let vocab_size = self.model.config().text_config.vocab_size;
        if let Err(err) = job
            .request
            .sampling
            .validate_banned("GenerationRequest.sampling", vocab_size)
        {
            let events = Arc::clone(&job.events);
            job.fail(err);
            intake.forget_job(&events);
            return None;
        }
        let resolved = SamplingResolution::resolve(
            &job.request.sampling,
            &self.server_sampling_overrides,
            &self.model_sampling_defaults,
        );

        let seed = resolve_sampling_seed(job.request.seed);
        let mut banned: BTreeSet<u32> = resolved.banned_tokens.into_iter().collect();
        if job.request.ignore_eos && self.mask_eos_on_ignore_eos {
            banned.extend(self.eos_ids.iter().copied());
        }
        let mut gpu_sampler = match self.free_gpu_samplers.pop() {
            Some(s) => s,
            None => match sampling::Sampler::new(self.model.device(), vocab_size) {
                Ok(s) => s,
                Err(err) => {
                    let events = Arc::clone(&job.events);
                    job.fail(GenerationError::Device(format!(
                        "GPU sampler alloc failed: {err}"
                    )));
                    intake.forget_job(&events);
                    return None;
                }
            },
        };
        if let Err(err) = gpu_sampler.reset(to_sampler_params(resolved.params), &banned, seed) {
            self.free_gpu_samplers.push(gpu_sampler);
            let events = Arc::clone(&job.events);
            job.fail(GenerationError::Device(format!(
                "GPU sampler reset failed: {err}"
            )));
            intake.forget_job(&events);
            return None;
        }
        let mut sampler = CpuSamplerState::new(vocab_size, resolved.params, banned, seed);
        for &t in &rendered.tokens {
            sampler.push_history(t);
        }

        let mut session = match self.model.new_session() {
            Ok(s) => s,
            Err(err) => {
                let events = Arc::clone(&job.events);
                job.fail(map_mistral_error(err));
                intake.forget_job(&events);
                return None;
            }
        };

        if self.speculator.is_native_mtp() {
            if let Err(err) = self.model.enable_session_mtp(&mut session) {
                let events = Arc::clone(&job.events);
                job.fail(map_mistral_error(err));
                intake.forget_job(&events);
                return None;
            }
        }

        let mut drafter_ctx = match &self.speculator {
            MistralSpeculatorMode::Dflash2(d) => match d
                .drafter
                .new_context_with_max_context(self.model.device(), Some(self.info.context))
            {
                Ok(ctx) => Some(ctx),
                Err(err) => {
                    let events = Arc::clone(&job.events);
                    job.fail(GenerationError::Device(format!(
                        "DFlash2 context alloc failed: {err}"
                    )));
                    intake.forget_job(&events);
                    return None;
                }
            },
            _ => None,
        };

        let has_visuals = !rendered.vision_injections.is_empty();
        let mut prefill_cursor = 0usize;
        let mut cached_tokens = 0usize;
        let mut restored_prefix_entry: Option<Arc<MistralLarge5CachedEntry>> = None;

        // Prefix cache lookup & restore (skipped for multimodal image requests because
        // visual embeddings depend on image pixel content beyond raw `[IMG]` token IDs).
        if !has_visuals {
            let hit = {
                let mut cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
                cache.match_longest(&rendered.tokens)
            };
            if let Some((matched_depth, entry)) = hit {
                let index_head_dim = self.model.config().text_config.index_head_dim;
                let reconstruct = entry.reconstruct_snapshot(
                    self.model.kv_pool(),
                    self.model.mtp_kv_pool(),
                    self.page_size,
                    index_head_dim,
                );
                match reconstruct {
                    Ok((snap, drafter_snap_opt)) => {
                        let mut restore_ok =
                            self.model.restore_session(&mut session, &snap).is_ok();
                        if restore_ok {
                            if let (MistralSpeculatorMode::Dflash2(d), Some(d_ctx)) =
                                (&self.speculator, drafter_ctx.as_mut())
                            {
                                if let Some(d_snap) = &drafter_snap_opt {
                                    if let Err(err) = d_ctx.restore_with_device(
                                        self.model.device(),
                                        d_snap,
                                        &d.drafter.geometry(),
                                    ) {
                                        metal::log_warn!(
                                            metal::log::LogDomain::Cache,
                                            model = MODEL_TYPE,
                                            "drafter snapshot restore failed ({err}); falling back to cold prefill"
                                        );
                                        restore_ok = false;
                                    }
                                } else {
                                    // Cached entry lacks drafter KV; cannot skip drafter prefill.
                                    restore_ok = false;
                                }
                            }
                        }
                        if restore_ok {
                            prefill_cursor = matched_depth;
                            cached_tokens = matched_depth;
                            restored_prefix_entry = Some(Arc::clone(&entry));
                        } else {
                            // Fail open cleanly with a fresh session.
                            if let Ok(fresh) = self.model.new_session() {
                                session = fresh;
                                if self.speculator.is_native_mtp() {
                                    let _ = self.model.enable_session_mtp(&mut session);
                                }
                            }
                            if let (MistralSpeculatorMode::Dflash2(d), Some(d_ctx)) =
                                (&self.speculator, drafter_ctx.as_mut())
                            {
                                if let Ok(fresh_ctx) = d.drafter.new_context_with_max_context(
                                    self.model.device(),
                                    Some(self.info.context),
                                ) {
                                    *d_ctx = fresh_ctx;
                                }
                            }
                        }
                    }
                    Err(err) => {
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = MODEL_TYPE,
                            "prefix snapshot reconstruct failed ({err}); failing open to cold prefill"
                        );
                    }
                }
            }
        }

        let cache_enabled = self
            .prefix_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .enabled;
        let planned_checkpoints = if cache_enabled && !has_visuals {
            let min_stride = if self.model.all_moe_layers_promoted() {
                PERIODIC_CHECKPOINT_STRIDE_TOKENS
            } else {
                self.max_batch_tokens
            };
            plan_mistral_checkpoint_depths(
                &rendered.tokens,
                self.turn_end_token_id,
                prefill_cursor,
                self.page_size,
                min_stride,
            )
        } else {
            Vec::new()
        };

        let lookup_index = match &self.speculator {
            MistralSpeculatorMode::LookupOnly { window, .. } if *window > 0 => {
                let mut idx = LookupIndex::with_window(*window);
                idx.extend(&rendered.tokens);
                Some(idx)
            }
            _ => None,
        };

        let thinking_budget = self.thinking_boundary.as_ref().and_then(|b| {
            b.build_mistral_budget_state(
                rendered.is_chat,
                job.request.enable_thinking,
                Some(rendered.effort.as_str()),
                job.request.thinking_budget,
                &rendered.tokens,
            )
        });

        let max_tokens = job
            .request
            .max_tokens
            .map(|n| n as usize)
            .unwrap_or(self.info.context.saturating_sub(prompt_len))
            .min(self.info.context.saturating_sub(prompt_len));
        let stops = job.request.stop.clone().unwrap_or_default();
        let ignore_eos = job.request.ignore_eos;

        let lane_id = self.next_lane_id;
        self.next_lane_id = self.next_lane_id.saturating_add(1);

        job.mark_admitted();

        Some(ActiveMistralLane {
            lane_id,
            job,
            session,
            drafter_ctx,
            lookup_index,
            prompt_tokens: rendered.tokens,
            vision_injections: rendered.vision_injections,
            prefill_cursor,
            cached_tokens,
            cache_creation_tokens: 0,
            restored_prefix_entry,
            planned_checkpoints,
            checkpoint_idx: 0,
            stage: LaneStage::Prefilling,
            pending_token: None,
            pending_dflash_commit: None,
            max_tokens,
            generated_tokens: 0,
            ignore_eos,
            sampler,
            gpu_sampler,
            streamer: MistralTextStreamer::new(stops),
            thinking_budget,
            has_visuals,
            mtp_rounds: 0,
            mtp_drafts: 0,
            mtp_accepted: 0,
            mtp_propose_us: 0,
            mtp_verify_us: 0,
            mtp_start_opt_aborts: self.model.optimistic_aborts(),
            mtp_start_mtp_aborts: self.model.mtp_aborts(),
        })
    }

    fn flush_pending_dflash_commit(
        &mut self,
        lane: &mut ActiveMistralLane,
    ) -> Result<(), GenerationError> {
        let Some(pending) = lane.pending_dflash_commit.take() else {
            return Ok(());
        };
        let encoder = self.model.device().encode().map_err(|e| {
            GenerationError::Device(format!("DFlash2 flush commit encode failed: {e}"))
        })?;
        let res = self
            .model
            .encode_commit_tree_gdp_into(&encoder, &lane.session, pending.accepted_len)
            .map_err(map_mistral_error)
            .and_then(|()| {
                if let (MistralSpeculatorMode::Dflash2(d), Some(d_ctx)) =
                    (&mut self.speculator, lane.drafter_ctx.as_mut())
                {
                    d.drafter
                        .encode_commit_captured_slots_small(
                            &encoder,
                            &mut d.scratch,
                            d_ctx,
                            &d.target_layer_ids,
                            d.drafter.geometry().hidden,
                            d.tap_max_rows,
                            &d.tap_buffers,
                            0,
                            pending.accepted_len,
                            pending.pre_position as u64,
                        )
                        .map_err(|e| {
                            GenerationError::Device(format!(
                                "DFlash2 flush commit taps failed: {e}"
                            ))
                        })
                } else {
                    Ok(())
                }
            });
        let closed = encoder.finish();
        res?;
        closed.map_err(|e| {
            GenerationError::Device(format!("DFlash2 flush commit finish failed: {e}"))
        })?;
        Ok(())
    }

    fn capture_prefix_checkpoint(
        &mut self,
        lane: &mut ActiveMistralLane,
        depth: usize,
        is_turn_boundary: bool,
    ) {
        if lane.has_visuals || depth == 0 || depth > lane.prompt_tokens.len() {
            return;
        }
        if let Err(err) = self.flush_pending_dflash_commit(lane) {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = MODEL_TYPE,
                "DFlash2 deferred commit flush before prefix snapshot failed at depth {depth}: {err}"
            );
            return;
        }
        // Flush accumulated native MTP target `(token, hidden)` pairs into
        // `mtp.kv_pages` + `mtp.dsa_k_cache` before snapshotting so MTP pages are
        // materialized for hot/cold reuse with zero `pending_hiddens` bloat.
        if self.speculator.is_native_mtp() {
            if let Err(err) = self.model.flush_mtp_pending(&mut lane.session) {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = MODEL_TYPE,
                    "MTP flush before prefix snapshot failed at depth {depth}: {err}"
                );
                return;
            }
        }
        let snap = match self.model.snapshot_session(&lane.session) {
            Ok(s) => s,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = MODEL_TYPE,
                    "prefix snapshot failed at depth {depth}: {err}"
                );
                return;
            }
        };
        let drafter_snap = match (&self.speculator, &lane.drafter_ctx) {
            (MistralSpeculatorMode::Dflash2(d), Some(ctx)) => {
                match ctx.snapshot(&d.drafter.geometry()) {
                    Ok(ds) => Some(ds),
                    Err(err) => {
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = MODEL_TYPE,
                            "drafter snapshot failed at depth {depth}: {err}"
                        );
                        return;
                    }
                }
            }
            _ => None,
        };
        let index_head_dim = self.model.config().text_config.index_head_dim;
        let mut cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
        let ns_hash = cache.namespace_hash;
        match MistralLarge5CachedEntry::from_snapshot(
            ns_hash,
            lane.prompt_tokens[..depth].to_vec(),
            &snap,
            drafter_snap.as_ref(),
            lane.restored_prefix_entry.as_deref(),
            self.page_size,
            index_head_dim,
            is_turn_boundary,
            Instant::now(),
        ) {
            Ok(mut entry) => {
                if lane.restored_prefix_entry.is_none() {
                    cache.deduplicate_prefix_pages(&mut entry);
                }
                let entry_arc = Arc::new(entry);
                let _ = cache.insert(Arc::clone(&entry_arc));
                lane.restored_prefix_entry = Some(entry_arc);
                lane.cache_creation_tokens = lane
                    .cache_creation_tokens
                    .max(depth.saturating_sub(lane.cached_tokens));
            }
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = MODEL_TYPE,
                    "prefix entry encode failed at depth {depth}: {err}"
                );
            }
        }
    }

    /// Advance one prefilling lane by one EWMA-bounded chunk (stopping at planned
    /// checkpoint depths when present). Returns `Ok(true)` if the lane completed
    /// prefill and emitted/queued its first token, or `Ok(false)` if more prefill
    /// chunks remain.
    fn step_prefill_chunk(
        &mut self,
        lane: &mut ActiveMistralLane,
        has_active_decode: bool,
    ) -> Result<bool, GenerationError> {
        let total_prompt = lane.prompt_tokens.len();
        let remaining = total_prompt.saturating_sub(lane.prefill_cursor);
        if remaining == 0 {
            lane.stage = LaneStage::Decoding;
            return Ok(true);
        }

        while lane.checkpoint_idx < lane.planned_checkpoints.len()
            && lane.planned_checkpoints[lane.checkpoint_idx] <= lane.prefill_cursor
        {
            lane.checkpoint_idx += 1;
        }
        let next_ckpt = lane.planned_checkpoints.get(lane.checkpoint_idx).copied();

        let is_streamed_moe = !self.model.all_moe_layers_promoted();
        let target_rows = if is_streamed_moe {
            // In streamed MoE mode, every chunk >= 256 tokens sweeps ~99%+ of all
            // routed experts from storage; subdividing a turn below `max_batch_tokens`
            // multiplies NVMe sweeps 4x-8x without reducing per-chunk pause duration.
            remaining.min(self.max_batch_tokens).max(1)
        } else {
            let cold_block_limit = if has_active_decode {
                self.max_batch_tokens.min(MISTRAL_CONTENDED_MAX_CHUNK_ROWS)
            } else {
                self.max_batch_tokens
            };
            plan_contended_prefill_chunk_rows(
                &self.prefill_tracker,
                lane.prefill_cursor,
                total_prompt,
                next_ckpt,
                None,
                self.min_contended_chunk_rows,
                cold_block_limit,
                has_active_decode,
            )
            .max(1)
        };

        let mut chunk_end = (lane.prefill_cursor + target_rows).min(total_prompt);
        let mut hit_checkpoint_depth = None;
        if let Some(ckpt_depth) = next_ckpt {
            if ckpt_depth <= chunk_end {
                chunk_end = ckpt_depth;
                hit_checkpoint_depth = Some(ckpt_depth);
                lane.checkpoint_idx += 1;
            }
        }

        let chunk_start = lane.prefill_cursor;
        let chunk_tokens = &lane.prompt_tokens[chunk_start..chunk_end];
        let is_final_chunk = chunk_end == total_prompt;
        let greedy_final = is_final_chunk && lane.sampler.is_pure_greedy();
        let logit_mode = if greedy_final {
            LogitMode::GreedyLastRow
        } else if is_final_chunk {
            LogitMode::LastRow
        } else {
            LogitMode::None
        };

        // Slice any Pixtral vision injections overlapping `[chunk_start..chunk_end]`.
        let mut chunk_injections = Vec::new();
        let hidden = self.model.config().text_config.hidden_size;
        for inj in &lane.vision_injections {
            let inj_tokens = inj.embeddings.len() / hidden;
            let inj_start = inj.token_offset;
            let inj_end = inj_start + inj_tokens;
            let ov_start = inj_start.max(chunk_start);
            let ov_end = inj_end.min(chunk_end);
            if ov_start < ov_end {
                let local_offset = ov_start - chunk_start;
                let emb_lo = (ov_start - inj_start) * hidden;
                let emb_hi = (ov_end - inj_start) * hidden;
                chunk_injections.push(VisionInjection {
                    token_offset: local_offset,
                    embeddings: &inj.embeddings[emb_lo..emb_hi],
                });
            }
        }

        let t0 = Instant::now();
        let out = match (&mut self.speculator, lane.drafter_ctx.as_mut()) {
            (MistralSpeculatorMode::Dflash2(d), Some(d_ctx)) => {
                let tap_refs = d.tap_refs();
                let gpu_taps = MistralLarge5GpuTapTarget {
                    target_layer_ids: &d.target_layer_ids,
                    dst_buffers: &tap_refs,
                };
                let pre_pos = lane.session.position();
                let out = self
                    .model
                    .forward_tokens_gpu_taps(
                        &mut lane.session,
                        chunk_tokens,
                        logit_mode,
                        &chunk_injections,
                        gpu_taps,
                        false,
                    )
                    .map_err(map_mistral_error)?;
                d.commit_taps(
                    self.model.device(),
                    d_ctx,
                    chunk_tokens.len(),
                    pre_pos as u64,
                )?;
                out
            }
            _ => self
                .model
                .forward_tokens(
                    &mut lane.session,
                    chunk_tokens,
                    logit_mode,
                    &chunk_injections,
                    None,
                    false,
                )
                .map_err(map_mistral_error)?,
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.prefill_tracker
            .observe_at_kv(chunk_tokens.len(), lane.session.position(), elapsed_ms);

        lane.prefill_cursor = chunk_end;

        // Keep native MTP host pending pairs bounded to `O(max_batch)` during long
        // prefills by flushing them into `mtp.kv_pages` / `mtp.dsa_k_cache`.
        if self.speculator.is_native_mtp() && !is_final_chunk && hit_checkpoint_depth.is_none() {
            self.model
                .flush_mtp_pending(&mut lane.session)
                .map_err(map_mistral_error)?;
        }

        if let Some(depth) = hit_checkpoint_depth {
            let is_final_ckpt = lane.checkpoint_idx >= lane.planned_checkpoints.len();
            self.capture_prefix_checkpoint(lane, depth, is_final_ckpt);
        }

        if is_final_chunk {
            lane.stage = LaneStage::Decoding;
            if lane.max_tokens == 0 {
                return Ok(true);
            }
            // Handle immediate budget=0 thinking closure before emitting token 0.
            if let Some(tb) = lane.thinking_budget.as_mut() {
                if tb.needs_immediate_close() {
                    let inject = tb.take_pending_close();
                    self.force_inject_tokens(lane, &inject)?;
                    return Ok(true);
                }
            }
            let first_tok = if greedy_final {
                let tok = out.greedy_tokens[0];
                lane.sampler.advance_accepted_greedy(tok);
                tok
            } else {
                lane.sampler.sample(&out.logits)?
            };
            lane.pending_token = Some(first_tok);
            return Ok(true);
        }

        Ok(false)
    }

    /// Force-feed `inject_tokens` (e.g. `[/THINK]` on thinking-budget expiry)
    /// into model state, drafter context, and stream output, then sample the
    /// next token cleanly.
    fn force_inject_tokens(
        &mut self,
        lane: &mut ActiveMistralLane,
        inject_tokens: &[u32],
    ) -> Result<Option<(FinishReason, Option<String>)>, GenerationError> {
        if inject_tokens.is_empty() {
            return Ok(None);
        }
        self.flush_pending_dflash_commit(lane)?;
        let room = self.info.context.saturating_sub(lane.session.position());
        let take = inject_tokens.len().min(room);
        if take == 0 {
            return Ok(Some((FinishReason::ContextFull, None)));
        }
        let slice = &inject_tokens[..take];

        // Emit injected tokens to the user stream first.
        for &tok in slice {
            if let Some(done) = self.emit_token_to_lane(lane, tok, false)? {
                return Ok(Some(done));
            }
            if lane.generated_tokens >= lane.max_tokens {
                return Ok(Some((FinishReason::MaxTokens, None)));
            }
        }

        // Advance model state + drafter state over the injected tokens.
        let pure_greedy = lane.sampler.is_pure_greedy();
        let logit_mode = if pure_greedy {
            LogitMode::GreedyLastRow
        } else {
            LogitMode::LastRow
        };
        let out = match (&mut self.speculator, lane.drafter_ctx.as_mut()) {
            (MistralSpeculatorMode::Dflash2(d), Some(d_ctx)) => {
                let tap_refs = d.tap_refs();
                let gpu_taps = MistralLarge5GpuTapTarget {
                    target_layer_ids: &d.target_layer_ids,
                    dst_buffers: &tap_refs,
                };
                let pre_pos = lane.session.position();
                let out = self
                    .model
                    .forward_tokens_gpu_taps(
                        &mut lane.session,
                        slice,
                        logit_mode,
                        &[],
                        gpu_taps,
                        false,
                    )
                    .map_err(map_mistral_error)?;
                d.commit_taps(self.model.device(), d_ctx, slice.len(), pre_pos as u64)?;
                out
            }
            _ => self
                .model
                .forward_tokens(&mut lane.session, slice, logit_mode, &[], None, false)
                .map_err(map_mistral_error)?,
        };
        if let Some(idx) = lane.lookup_index.as_mut() {
            idx.extend(slice);
        }
        let next_tok = if pure_greedy {
            let tok = out.greedy_tokens[0];
            lane.sampler.advance_accepted_greedy(tok);
            tok
        } else {
            lane.sampler.sample(&out.logits)?
        };
        lane.pending_token = Some(next_tok);
        Ok(None)
    }

    /// Deliver one newly generated token to `lane`'s stream, checking EOS, stop strings,
    /// `max_tokens`, and optional `thinking_budget`.
    fn emit_token_to_lane(
        &mut self,
        lane: &mut ActiveMistralLane,
        tok: u32,
        observe_thinking: bool,
    ) -> Result<Option<(FinishReason, Option<String>)>, GenerationError> {
        if !lane.ignore_eos && self.eos_ids.contains(&tok) {
            return Ok(Some((FinishReason::Eos, None)));
        }

        lane.generated_tokens += 1;
        if let Some(idx) = lane.lookup_index.as_mut() {
            idx.push_token(tok);
        }

        let piece_bytes = self
            .tokenizer
            .decode_bytes(&[tok])
            .map_err(|e| GenerationError::Tokenizer(e.to_string()))?;
        let (maybe_chunk, push_outcome) = lane.streamer.push_bytes(&piece_bytes);
        if let Some(chunk) = maybe_chunk {
            if !chunk.is_empty() && !lane.job.send_chunk(chunk) {
                return Ok(Some((FinishReason::Cancelled, None)));
            }
        }
        if let StreamPushOutcome::StopMatched {
            emit_before_stop,
            matched_stop,
        } = push_outcome
        {
            if !emit_before_stop.is_empty() {
                let _ = lane.job.send_chunk(emit_before_stop);
            }
            return Ok(Some((FinishReason::StopString, Some(matched_stop))));
        }

        if observe_thinking {
            if let Some(tb) = lane.thinking_budget.as_mut() {
                let _ = tb.observe_token(tok);
            }
        }

        if lane.generated_tokens >= lane.max_tokens {
            return Ok(Some((FinishReason::MaxTokens, None)));
        }
        Ok(None)
    }

    /// Execute one decode step (baseline, Native 3-token MTP, DFlash2, or LookupIndex)
    /// for `lane`. Returns `Ok(Some((reason, stop)))` when the lane finishes.
    fn step_decode_lane(
        &mut self,
        lane: &mut ActiveMistralLane,
        active_decoding_lanes: usize,
    ) -> Result<Option<(FinishReason, Option<String>)>, GenerationError> {
        if lane.job.is_cancelled() {
            return Ok(Some((FinishReason::Cancelled, None)));
        }
        if lane.generated_tokens >= lane.max_tokens {
            return Ok(Some((FinishReason::MaxTokens, None)));
        }

        // First emit the pending token sampled from prefill (token 0) if this is the
        // first decode turn after prefill, keeping `anchor` for the forward step below.
        let anchor = match lane.pending_token.take() {
            Some(tok) => {
                if let Some(done) = self.emit_token_to_lane(lane, tok, true)? {
                    return Ok(Some(done));
                }
                if let Some(tb) = lane.thinking_budget.as_mut() {
                    if tb.has_pending_close() {
                        let inject = tb.take_pending_close();
                        // Advance the model over `tok` first so `inject` follows `tok`.
                        self.advance_single_token_state_only(lane, tok)?;
                        return self.force_inject_tokens(lane, &inject);
                    }
                }
                tok
            }
            None => return Ok(Some((FinishReason::MaxTokens, None))),
        };

        if lane.session.position() >= self.info.context {
            return Ok(Some((FinishReason::ContextFull, None)));
        }

        let rem_tokens = lane.max_tokens.saturating_sub(lane.generated_tokens);
        let rem_ctx = self.info.context.saturating_sub(lane.session.position());
        if rem_tokens == 0 {
            return Ok(Some((FinishReason::MaxTokens, None)));
        }
        if rem_ctx == 0 {
            return Ok(Some((FinishReason::ContextFull, None)));
        }

        let thinking_cap_drafts = lane.thinking_budget.as_ref().map_or(usize::MAX, |tb| {
            if tb.is_in_thinking() {
                let rem_think = tb.budget().saturating_sub(tb.thinking_tokens_emitted());
                rem_think.saturating_sub(1)
            } else {
                usize::MAX
            }
        });

        // Dispatch into the active speculative mode or baseline 1-token decode.
        let use_dflash2 = matches!(
            &self.speculator,
            MistralSpeculatorMode::Dflash2(d) if active_decoding_lanes <= d.spec_max_lanes
        ) && lane.drafter_ctx.is_some()
            && lane.sampler.is_pure_greedy()
            && rem_tokens > 1
            && rem_ctx > 1
            && thinking_cap_drafts > 0;

        let use_native_mtp = matches!(self.speculator, MistralSpeculatorMode::NativeMtp { .. })
            && rem_tokens > 1
            && rem_ctx > 1
            && thinking_cap_drafts > 0;

        let use_lookup = matches!(self.speculator, MistralSpeculatorMode::LookupOnly { .. })
            && lane.lookup_index.is_some()
            && lane.sampler.is_pure_greedy()
            && rem_tokens > 1
            && rem_ctx > 1
            && thinking_cap_drafts > 0;

        if use_dflash2 {
            return self.step_decode_dflash2(
                lane,
                anchor,
                rem_tokens,
                rem_ctx,
                thinking_cap_drafts,
                active_decoding_lanes,
            );
        }
        // Flush any deferred DFlash2 commit before switching out of DFlash2 mode.
        self.flush_pending_dflash_commit(lane)?;
        if use_native_mtp {
            return self.step_decode_native_mtp(
                lane,
                anchor,
                rem_tokens,
                rem_ctx,
                thinking_cap_drafts,
            );
        }
        if use_lookup {
            return self.step_decode_lookup(lane, anchor, rem_tokens, rem_ctx, thinking_cap_drafts);
        }

        self.step_decode_baseline(lane, anchor)
    }

    fn advance_single_token_state_only(
        &mut self,
        lane: &mut ActiveMistralLane,
        tok: u32,
    ) -> Result<(), GenerationError> {
        self.flush_pending_dflash_commit(lane)?;
        match (&mut self.speculator, lane.drafter_ctx.as_mut()) {
            (MistralSpeculatorMode::Dflash2(d), Some(d_ctx)) => {
                let tap_refs = d.tap_refs();
                let gpu_taps = MistralLarge5GpuTapTarget {
                    target_layer_ids: &d.target_layer_ids,
                    dst_buffers: &tap_refs,
                };
                let pre_pos = lane.session.position();
                let _ = self
                    .model
                    .forward_tokens_gpu_taps(
                        &mut lane.session,
                        &[tok],
                        LogitMode::None,
                        &[],
                        gpu_taps,
                        false,
                    )
                    .map_err(map_mistral_error)?;
                d.commit_taps(self.model.device(), d_ctx, 1, pre_pos as u64)?;
            }
            _ => {
                let _ = self
                    .model
                    .forward_tokens(&mut lane.session, &[tok], LogitMode::None, &[], None, false)
                    .map_err(map_mistral_error)?;
            }
        }
        Ok(())
    }

    fn step_decode_baseline(
        &mut self,
        lane: &mut ActiveMistralLane,
        anchor: u32,
    ) -> Result<Option<(FinishReason, Option<String>)>, GenerationError> {
        self.flush_pending_dflash_commit(lane)?;
        self.decode_forwards_count += 1;
        let pure_greedy = lane.sampler.is_pure_greedy();
        if !pure_greedy
            && lane.gpu_sampler.can_batch_rows()
            && !matches!(self.speculator, MistralSpeculatorMode::Dflash2(_))
        {
            let step = lane.sampler.step;
            let gpu_sampler = &mut lane.gpu_sampler;
            let mut slices = [MistralDecodeLaneSlice {
                session: &mut lane.session,
                tokens: std::slice::from_ref(&anchor),
                capture_gdp_tree_snaps: false,
                capture_mtp_h_gpu: false,
            }];
            self.model
                .forward_lanes_batched_with_tail(
                    &mut slices,
                    BatchedLogitMode::GpuOnlyLastRowPerLane,
                    |enc, logits_buf, offs| {
                        gpu_sampler.encode_draw_rows(enc, logits_buf, offs[0], 1, step)
                    },
                )
                .map_err(map_mistral_error)?;
            let drawn = lane
                .gpu_sampler
                .read_draw_rows_outcomes(1)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            let next_tok = match drawn.into_iter().next() {
                Some(Ok(tok)) => tok,
                Some(Err(metal::nn::GpuError::NoCandidates)) | None => {
                    return Err(GenerationError::NoCandidates);
                }
                Some(Err(err)) => return Err(GenerationError::Device(err.to_string())),
            };
            lane.sampler.advance_accepted_greedy(next_tok);
            lane.pending_token = Some(next_tok);
            return Ok(None);
        }
        let logit_mode = if pure_greedy {
            LogitMode::GreedyLastRow
        } else {
            LogitMode::LastRow
        };
        let out = match (&mut self.speculator, lane.drafter_ctx.as_mut()) {
            (MistralSpeculatorMode::Dflash2(d), Some(d_ctx)) => {
                let tap_refs = d.tap_refs();
                let gpu_taps = MistralLarge5GpuTapTarget {
                    target_layer_ids: &d.target_layer_ids,
                    dst_buffers: &tap_refs,
                };
                let pre_pos = lane.session.position();
                let out = self
                    .model
                    .forward_tokens_gpu_taps(
                        &mut lane.session,
                        &[anchor],
                        logit_mode,
                        &[],
                        gpu_taps,
                        false,
                    )
                    .map_err(map_mistral_error)?;
                d.commit_taps(self.model.device(), d_ctx, 1, pre_pos as u64)?;
                out
            }
            _ => self
                .model
                .forward_tokens(&mut lane.session, &[anchor], logit_mode, &[], None, false)
                .map_err(map_mistral_error)?,
        };
        let next_tok = if pure_greedy {
            let tok = out.greedy_tokens[0];
            lane.sampler.advance_accepted_greedy(tok);
            tok
        } else {
            lane.sampler.sample(&out.logits)?
        };
        lane.pending_token = Some(next_tok);
        Ok(None)
    }

    fn step_decode_native_mtp(
        &mut self,
        lane: &mut ActiveMistralLane,
        anchor: u32,
        rem_tokens: usize,
        rem_ctx: usize,
        thinking_cap_drafts: usize,
    ) -> Result<Option<(FinishReason, Option<String>)>, GenerationError> {
        let max_p = match self.speculator {
            MistralSpeculatorMode::NativeMtp { max_proposals, .. } => max_proposals,
            _ => unreachable!(),
        };
        let d_cap = max_p
            .min(rem_tokens.saturating_sub(1))
            .min(rem_ctx.saturating_sub(1))
            .min(thinking_cap_drafts)
            .min(self.max_batch_tokens.saturating_sub(1));
        let max_drafts = self
            .mtp_depth_ctrl
            .choose_depth_for_lane(lane.lane_id, d_cap, 1);
        if max_drafts == 0 {
            let t_base = Instant::now();
            let opt_before = self.model.optimistic_aborts();
            let res = self.step_decode_baseline(lane, anchor);
            let aborted =
                self.model.optimistic_aborts() > opt_before && self.model.warm_hit_streak() == 0;
            let warm_1cb = self.model.last_step_used_optimistic_1cb();
            self.mtp_depth_ctrl.observe_baseline_round(
                lane.lane_id,
                1,
                t_base.elapsed().as_secs_f64() * 1000.0,
                warm_1cb,
                aborted,
                true,
            );
            return res;
        }

        let t_prop = Instant::now();
        let opt_before = self.model.optimistic_aborts();
        let mtp_before = self.model.mtp_aborts();
        let draft = self
            .model
            .propose_mtp(&mut lane.session, anchor, max_drafts)
            .map_err(map_mistral_error)?;
        let propose_ms = t_prop.elapsed().as_secs_f64() * 1000.0;
        lane.mtp_propose_us = lane
            .mtp_propose_us
            .saturating_add(t_prop.elapsed().as_micros() as u64);
        if draft.draft_tokens.is_empty() {
            return self.step_decode_baseline(lane, anchor);
        }

        let mut verify_tokens = Vec::with_capacity(1 + draft.draft_tokens.len());
        verify_tokens.push(anchor);
        verify_tokens.extend_from_slice(&draft.draft_tokens);

        self.decode_forwards_count += 1;
        let t_ver = Instant::now();
        let pure_greedy = lane.sampler.is_pure_greedy();
        let (emitted, accepted_drafts) = if pure_greedy {
            let thinking_budget_ref = lane.thinking_budget.as_ref();
            let verified = self
                .model
                .verify_mtp_with_keep_hook(&mut lane.session, &verify_tokens, |emitted| {
                    let cap = emitted.len().min(rem_tokens);
                    thinking_budget_ref
                        .map_or(cap, |tb| tb.preview_keep_len(&emitted[..cap]).max(1))
                })
                .map_err(map_mistral_error)?;
            (verified.emitted_tokens, verified.accepted_drafts)
        } else if lane.gpu_sampler.can_batch_rows() {
            let pre_pos = lane.session.position();
            let step_base = lane.sampler.step;
            let width = verify_tokens.len();
            let gpu_sampler = &mut lane.gpu_sampler;
            {
                let mut slices = [MistralDecodeLaneSlice {
                    session: &mut lane.session,
                    tokens: &verify_tokens,
                    capture_gdp_tree_snaps: true,
                    capture_mtp_h_gpu: true,
                }];
                self.model
                    .forward_lanes_batched_with_tail(
                        &mut slices,
                        BatchedLogitMode::GpuOnlyAllRows,
                        |enc, logits_buf, offs| {
                            gpu_sampler.encode_draw_rows(enc, logits_buf, offs[0], width, step_base)
                        },
                    )
                    .map_err(map_mistral_error)?;
            }
            let drawn = lane
                .gpu_sampler
                .read_draw_rows_outcomes(width)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            let max_emit = rem_tokens.min(width).max(1);
            let mut emitted = Vec::with_capacity(max_emit);
            for (i, res) in drawn.into_iter().take(max_emit).enumerate() {
                let tok = match res {
                    Ok(t) => t,
                    Err(metal::nn::GpuError::NoCandidates) => {
                        return Err(GenerationError::NoCandidates);
                    }
                    Err(err) => return Err(GenerationError::Device(err.to_string())),
                };
                emitted.push(tok);
                if let Some(tb) = lane.thinking_budget.as_ref() {
                    if tb.preview_keep_len(&emitted).max(1) < emitted.len() {
                        emitted.pop();
                        break;
                    }
                }
                lane.sampler.advance_accepted_greedy(tok);
                if i < draft.draft_tokens.len() && tok != draft.draft_tokens[i] {
                    break;
                }
            }
            let keep = emitted.len();
            self.model
                .finalize_batched_mtp_verify_lane(&mut lane.session, pre_pos, &verify_tokens, keep)
                .map_err(map_mistral_error)?;
            (emitted, keep.saturating_sub(1))
        } else {
            let pre_pos = lane.session.position();
            let out = {
                let mut slices = [MistralDecodeLaneSlice {
                    session: &mut lane.session,
                    tokens: &verify_tokens,
                    capture_gdp_tree_snaps: true,
                    capture_mtp_h_gpu: true,
                }];
                self.model
                    .forward_lanes_batched(&mut slices, BatchedLogitMode::AllRows)
                    .map_err(map_mistral_error)?
            };
            let vocab = self.model.config().text_config.vocab_size;
            let emitted = lane.sampler.sample_coupled_verify(
                &out.lane_logits[0],
                vocab,
                &draft.draft_tokens,
                rem_tokens,
                lane.thinking_budget.as_ref(),
            )?;
            let keep = emitted.len();
            self.model
                .finalize_batched_mtp_verify_lane(&mut lane.session, pre_pos, &verify_tokens, keep)
                .map_err(map_mistral_error)?;
            (emitted, keep.saturating_sub(1))
        };
        let verify_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
        let warm_1cb = self.model.last_step_used_optimistic_1cb();
        let aborted = (self.model.optimistic_aborts() > opt_before
            && self.model.warm_hit_streak() == 0)
            || self.model.mtp_aborts() > mtp_before;
        self.mtp_depth_ctrl.observe_round(
            lane.lane_id,
            draft.draft_tokens.len(),
            accepted_drafts,
            verify_tokens.len(),
            propose_ms,
            verify_ms,
            warm_1cb,
            aborted,
            true,
        );
        lane.mtp_verify_us = lane
            .mtp_verify_us
            .saturating_add(t_ver.elapsed().as_micros() as u64);
        lane.mtp_rounds += 1;
        lane.mtp_drafts += draft.draft_tokens.len();
        lane.mtp_accepted += accepted_drafts;

        // `emitted` has length `keep = accepted_drafts + 1` (already truncated by
        // `ThinkingBudgetState::preview_keep_len` and `rem_tokens` with O(1) GDP/KV
        // rollback before returning). The first `accepted_drafts` tokens are committed;
        // the final token (`bonus`) becomes the next step's `pending_token`.
        let bonus_idx = emitted.len().saturating_sub(1);
        for (i, &tok) in emitted.iter().enumerate() {
            if pure_greedy {
                lane.sampler.advance_accepted_greedy(tok);
            }
            if i < bonus_idx {
                if let Some(done) = self.emit_token_to_lane(lane, tok, true)? {
                    return Ok(Some(done));
                }
                if let Some(tb) = lane.thinking_budget.as_mut() {
                    if tb.has_pending_close() {
                        let inject = tb.take_pending_close();
                        return self.force_inject_tokens(lane, &inject);
                    }
                }
            } else {
                lane.pending_token = Some(tok);
            }
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_decode_dflash2(
        &mut self,
        lane: &mut ActiveMistralLane,
        anchor: u32,
        rem_tokens: usize,
        rem_ctx: usize,
        thinking_cap_drafts: usize,
        active_decoding_lanes: usize,
    ) -> Result<Option<(FinishReason, Option<String>)>, GenerationError> {
        let pre_pos = lane.session.position();
        let round_start = Instant::now();
        let chain = {
            let MistralSpeculatorMode::Dflash2(d) = &mut self.speculator else {
                unreachable!();
            };
            let d_ctx = lane.drafter_ctx.as_mut().expect("drafter ctx present");
            let max_drafts = d
                .max_proposals
                .min(rem_tokens.saturating_sub(1))
                .min(rem_ctx.saturating_sub(1))
                .min(thinking_cap_drafts)
                .min(self.max_batch_tokens.saturating_sub(1))
                .min(MAX_GDP_TREE_NODES.saturating_sub(1));
            if max_drafts == 0 {
                Vec::new()
            } else {
                let pending = lane.pending_dflash_commit.take();
                d.propose_chain(
                    &self.model,
                    &lane.session,
                    d_ctx,
                    pending,
                    anchor,
                    pre_pos as u64,
                    max_drafts,
                )?
            }
        };

        if chain.len() < 2 {
            return self.step_decode_baseline(lane, anchor);
        }

        let parents: Vec<i32> = (0..chain.len()).map(|i| (i as i32) - 1).collect();
        self.decode_forwards_count += 1;
        let verify_start = Instant::now();
        let verify_out = {
            let MistralSpeculatorMode::Dflash2(d) = &self.speculator else {
                unreachable!();
            };
            let tap_refs = d.tap_refs();
            let gpu_taps = MistralLarge5GpuTapTarget {
                target_layer_ids: &d.target_layer_ids,
                dst_buffers: &tap_refs,
            };
            self.model
                .verify_tree_tokens(&mut lane.session, &chain, &parents, Some(gpu_taps))
                .map_err(map_mistral_error)?
        };
        let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
        let round_ms = round_start.elapsed().as_secs_f64() * 1000.0;

        let greedy = &verify_out.greedy_tokens;
        let accepted = greedy
            .iter()
            .zip(chain[1..].iter())
            .take_while(|(a, b)| a == b)
            .count();
        let raw_keep = accepted + 1;
        if let MistralSpeculatorMode::Dflash2(d) = &mut self.speculator {
            d.walk_gate
                .observe_round(chain.len(), raw_keep, round_ms, verify_ms);
        }
        let emitted = &greedy[..raw_keep];

        let mut commit_len = raw_keep.min(rem_tokens);
        if let Some(tb) = lane.thinking_budget.as_ref() {
            commit_len = tb.preview_keep_len(&emitted[..commit_len]).max(1);
        }

        // Advance host KV page metadata immediately (< 1 us) and defer the GPU GDP +
        // drafter tap commit to the start of the next round's `propose_chain` encoder
        // (`4 -> 2` CBs/round, zero per-round `MTLBuffer` allocations). When multiple
        // decoding lanes share `tap_buffers`, materialize immediately so another lane
        // cannot overwrite this lane's captured taps.
        self.model
            .advance_committed_tree_kv_metadata(
                &mut lane.session,
                verify_out.pre_position,
                commit_len,
            )
            .map_err(map_mistral_error)?;
        lane.pending_dflash_commit = Some(PendingDflashCommit {
            accepted_len: commit_len,
            pre_position: pre_pos,
        });
        if active_decoding_lanes > 1 {
            self.flush_pending_dflash_commit(lane)?;
        }

        let bonus_idx = commit_len - 1;
        for (i, &tok) in emitted[..commit_len].iter().enumerate() {
            lane.sampler.advance_accepted_greedy(tok);
            if i < bonus_idx {
                if let Some(done) = self.emit_token_to_lane(lane, tok, true)? {
                    self.flush_pending_dflash_commit(lane)?;
                    return Ok(Some(done));
                }
            } else {
                lane.pending_token = Some(tok);
            }
        }
        Ok(None)
    }

    fn step_decode_lookup(
        &mut self,
        lane: &mut ActiveMistralLane,
        anchor: u32,
        rem_tokens: usize,
        rem_ctx: usize,
        thinking_cap_drafts: usize,
    ) -> Result<Option<(FinishReason, Option<String>)>, GenerationError> {
        let max_p = match self.speculator {
            MistralSpeculatorMode::LookupOnly { max_proposals, .. } => max_proposals,
            _ => unreachable!(),
        };
        let max_drafts = max_p
            .min(rem_tokens.saturating_sub(1))
            .min(rem_ctx.saturating_sub(1))
            .min(thinking_cap_drafts)
            .min(self.max_batch_tokens.saturating_sub(1))
            .min(MAX_GDP_TREE_NODES.saturating_sub(1));
        if max_drafts == 0 {
            return self.step_decode_baseline(lane, anchor);
        }
        let drafts = lane
            .lookup_index
            .as_ref()
            .and_then(|idx| idx.longest_suffix_match(max_drafts))
            .map(|m| m.proposals)
            .unwrap_or_default();
        if drafts.is_empty() {
            return self.step_decode_baseline(lane, anchor);
        }

        let mut chain = Vec::with_capacity(1 + drafts.len());
        chain.push(anchor);
        chain.extend_from_slice(&drafts);
        let parents: Vec<i32> = (0..chain.len()).map(|i| (i as i32) - 1).collect();

        self.decode_forwards_count += 1;
        let verify_out = self
            .model
            .verify_tree_tokens(&mut lane.session, &chain, &parents, None)
            .map_err(map_mistral_error)?;

        let greedy = &verify_out.greedy_tokens;
        let accepted = greedy
            .iter()
            .zip(chain[1..].iter())
            .take_while(|(a, b)| a == b)
            .count();
        let raw_keep = accepted + 1;
        let emitted = &greedy[..raw_keep];

        let mut commit_len = raw_keep.min(rem_tokens);
        if let Some(tb) = lane.thinking_budget.as_ref() {
            commit_len = tb.preview_keep_len(&emitted[..commit_len]).max(1);
        }

        self.model
            .commit_tree_state(&mut lane.session, &verify_out, commit_len)
            .map_err(map_mistral_error)?;

        let bonus_idx = commit_len - 1;
        for (i, &tok) in emitted[..commit_len].iter().enumerate() {
            lane.sampler.advance_accepted_greedy(tok);
            if i < bonus_idx {
                if let Some(done) = self.emit_token_to_lane(lane, tok, true)? {
                    return Ok(Some(done));
                }
            } else {
                lane.pending_token = Some(tok);
            }
        }
        Ok(None)
    }

    fn finish_decoding_lane(
        &mut self,
        mut lane: ActiveMistralLane,
        reason: FinishReason,
        stop: Option<String>,
        intake: &ContinuousIntake<'_>,
    ) {
        if lane.mtp_rounds > 0 {
            let accept_pct = if lane.mtp_drafts > 0 {
                100.0 * lane.mtp_accepted as f64 / lane.mtp_drafts as f64
            } else {
                0.0
            };
            let mean_toks = (lane.mtp_accepted + lane.mtp_rounds) as f64 / lane.mtp_rounds as f64;
            let opt_aborts = self
                .model
                .optimistic_aborts()
                .saturating_sub(lane.mtp_start_opt_aborts);
            let mtp_aborts = self
                .model
                .mtp_aborts()
                .saturating_sub(lane.mtp_start_mtp_aborts);
            metal::log_debug!(
                metal::log::LogDomain::Speculative,
                "mistral_large5 native_mtp summary: rounds={} accept_rate={:.1}% mean_toks/round={:.2} accepted={}/{} propose_ms={:.1} ({:.2}ms/r) verify_ms={:.1} ({:.2}ms/r) opt_aborts={} mtp_aborts={}",
                lane.mtp_rounds,
                accept_pct,
                mean_toks,
                lane.mtp_accepted,
                lane.mtp_drafts,
                lane.mtp_propose_us as f64 / 1000.0,
                lane.mtp_propose_us as f64 / (1000.0 * lane.mtp_rounds as f64),
                lane.mtp_verify_us as f64 / 1000.0,
                lane.mtp_verify_us as f64 / (1000.0 * lane.mtp_rounds as f64),
                opt_aborts,
                mtp_aborts,
            );
        }
        let _ = self.flush_pending_dflash_commit(&mut lane);
        self.mtp_depth_ctrl.forget_lane(lane.lane_id);
        let gpu_sampler = lane.finish_and_forget(reason, stop, intake);
        if self.free_gpu_samplers.len() < self.max_concurrency.max(2) {
            self.free_gpu_samplers.push(gpu_sampler);
        }
    }

    fn step_decoding_lanes_round(
        &mut self,
        lanes: &mut Vec<ActiveMistralLane>,
        intake: &ContinuousIntake<'_>,
    ) {
        let active_decoding_lanes = lanes
            .iter()
            .filter(|l| l.stage == LaneStage::Decoding)
            .count();
        if active_decoding_lanes == 0 {
            return;
        }
        let use_dflash2_per_lane = matches!(
            &self.speculator,
            MistralSpeculatorMode::Dflash2(d) if active_decoding_lanes <= d.spec_max_lanes
        );
        let use_lookup_per_lane =
            matches!(self.speculator, MistralSpeculatorMode::LookupOnly { .. });
        if active_decoding_lanes == 1 || use_dflash2_per_lane || use_lookup_per_lane {
            let mut idx = 0usize;
            while idx < lanes.len() {
                if lanes[idx].stage != LaneStage::Decoding {
                    idx += 1;
                    continue;
                }
                let mut lane = lanes.remove(idx);
                match self.step_decode_lane(&mut lane, active_decoding_lanes) {
                    Ok(Some((reason, stop))) => {
                        self.finish_decoding_lane(lane, reason, stop, intake);
                    }
                    Ok(None) => {
                        lanes.insert(idx, lane);
                        idx += 1;
                    }
                    Err(err) => {
                        self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                        lane.fail_and_forget(err, intake);
                    }
                }
            }
            return;
        }

        // Pass 1: emit each decoding lane's pending token and collect ready anchors for
        // cross-lane batched decode / batched MTP verify (`c = 2..N`).
        struct ReadyDecodeAnchor {
            lane_id: u64,
            anchor: u32,
            rem_tokens: usize,
            rem_ctx: usize,
            thinking_cap_drafts: usize,
            pure_greedy: bool,
            can_gpu_batch: bool,
        }

        let mut ready: Vec<ReadyDecodeAnchor> = Vec::with_capacity(active_decoding_lanes);
        let mut idx = 0usize;
        while idx < lanes.len() {
            if lanes[idx].stage != LaneStage::Decoding {
                idx += 1;
                continue;
            }
            enum AnchorPrepOutcome {
                Ready(ReadyDecodeAnchor),
                Skip,
                Finish(FinishReason, Option<String>),
                Fail(GenerationError),
            }
            let mut lane = lanes.remove(idx);
            let pre_res = (|| -> AnchorPrepOutcome {
                if lane.job.is_cancelled() {
                    return AnchorPrepOutcome::Finish(FinishReason::Cancelled, None);
                }
                if lane.generated_tokens >= lane.max_tokens {
                    return AnchorPrepOutcome::Finish(FinishReason::MaxTokens, None);
                }
                let tok = match lane.pending_token.take() {
                    Some(t) => t,
                    None => return AnchorPrepOutcome::Finish(FinishReason::MaxTokens, None),
                };
                match self.emit_token_to_lane(&mut lane, tok, true) {
                    Ok(Some((reason, stop))) => return AnchorPrepOutcome::Finish(reason, stop),
                    Ok(None) => {}
                    Err(e) => return AnchorPrepOutcome::Fail(e),
                }
                if let Some(tb) = lane.thinking_budget.as_mut() {
                    if tb.has_pending_close() {
                        let inject = tb.take_pending_close();
                        if let Err(e) = self.advance_single_token_state_only(&mut lane, tok) {
                            return AnchorPrepOutcome::Fail(e);
                        }
                        match self.force_inject_tokens(&mut lane, &inject) {
                            Ok(Some((reason, stop))) => {
                                return AnchorPrepOutcome::Finish(reason, stop);
                            }
                            Ok(None) => return AnchorPrepOutcome::Skip,
                            Err(e) => return AnchorPrepOutcome::Fail(e),
                        }
                    }
                }
                if lane.session.position() >= self.info.context {
                    return AnchorPrepOutcome::Finish(FinishReason::ContextFull, None);
                }
                let rem_tokens = lane.max_tokens.saturating_sub(lane.generated_tokens);
                let rem_ctx = self.info.context.saturating_sub(lane.session.position());
                if rem_tokens == 0 {
                    return AnchorPrepOutcome::Finish(FinishReason::MaxTokens, None);
                }
                if rem_ctx == 0 {
                    return AnchorPrepOutcome::Finish(FinishReason::ContextFull, None);
                }
                let thinking_cap_drafts = lane.thinking_budget.as_ref().map_or(usize::MAX, |tb| {
                    if tb.is_in_thinking() {
                        let rem_think = tb.budget().saturating_sub(tb.thinking_tokens_emitted());
                        rem_think.saturating_sub(1)
                    } else {
                        usize::MAX
                    }
                });
                let pure_greedy = lane.sampler.is_pure_greedy();
                let can_gpu_batch = lane.gpu_sampler.can_batch_rows();
                AnchorPrepOutcome::Ready(ReadyDecodeAnchor {
                    lane_id: lane.lane_id,
                    anchor: tok,
                    rem_tokens,
                    rem_ctx,
                    thinking_cap_drafts,
                    pure_greedy,
                    can_gpu_batch,
                })
            })();

            match pre_res {
                AnchorPrepOutcome::Ready(r) => {
                    lanes.insert(idx, lane);
                    idx += 1;
                    ready.push(r);
                }
                AnchorPrepOutcome::Skip => {
                    lanes.insert(idx, lane);
                    idx += 1;
                }
                AnchorPrepOutcome::Finish(reason, stop) => {
                    self.finish_decoding_lane(lane, reason, stop, intake);
                }
                AnchorPrepOutcome::Fail(err) => {
                    self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                    lane.fail_and_forget(err, intake);
                }
            }
        }

        if ready.is_empty() {
            return;
        }

        let is_native_mtp = matches!(self.speculator, MistralSpeculatorMode::NativeMtp { .. });
        let batch_cap = if is_native_mtp || self.model.device().supports_moe_tensor_gemm() {
            8usize
        } else {
            16usize
        }
        .min(self.max_batch_tokens.max(1));

        for chunk in ready.chunks(batch_cap) {
            if chunk.len() == 1 {
                let r = &chunk[0];
                let Some(pos) = lanes.iter().position(|l| l.lane_id == r.lane_id) else {
                    continue;
                };
                let mut lane = lanes.remove(pos);
                let step_res = if is_native_mtp
                    && r.rem_tokens > 1
                    && r.rem_ctx > 1
                    && r.thinking_cap_drafts > 0
                {
                    self.step_decode_native_mtp(
                        &mut lane,
                        r.anchor,
                        r.rem_tokens,
                        r.rem_ctx,
                        r.thinking_cap_drafts,
                    )
                } else {
                    self.step_decode_baseline(&mut lane, r.anchor)
                };
                match step_res {
                    Ok(Some((reason, stop))) => {
                        self.finish_decoding_lane(lane, reason, stop, intake);
                    }
                    Ok(None) => {
                        lanes.insert(pos, lane);
                    }
                    Err(err) => {
                        self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                        lane.fail_and_forget(err, intake);
                    }
                }
                continue;
            }

            // Flush any deferred DFlash2 commit before running batched trunk forward.
            for r in chunk {
                if let Some(pos) = lanes.iter().position(|l| l.lane_id == r.lane_id) {
                    if lanes[pos].pending_dflash_commit.is_some() {
                        let mut lane = lanes.remove(pos);
                        if let Err(err) = self.flush_pending_dflash_commit(&mut lane) {
                            self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                            lane.fail_and_forget(err, intake);
                        } else {
                            lanes.insert(pos, lane);
                        }
                    }
                }
            }

            let max_p = match self.speculator {
                MistralSpeculatorMode::NativeMtp { max_proposals, .. } => max_proposals,
                _ => 0,
            };
            let depths: Vec<usize> = if is_native_mtp {
                let specs: Vec<(u64, usize)> = chunk
                    .iter()
                    .map(|r| {
                        let cap = if r.rem_tokens > 1 && r.rem_ctx > 1 && r.thinking_cap_drafts > 0
                        {
                            max_p
                                .min(r.rem_tokens.saturating_sub(1))
                                .min(r.rem_ctx.saturating_sub(1))
                                .min(r.thinking_cap_drafts)
                                .min(self.max_batch_tokens.saturating_sub(1))
                        } else {
                            0
                        };
                        (r.lane_id, cap)
                    })
                    .collect();
                self.mtp_depth_ctrl.choose_depths_for_lanes(&specs)
            } else {
                vec![0; chunk.len()]
            };

            let any_drafts = depths.iter().any(|&d| d > 0);
            let mut verify_windows: Vec<Vec<u32>> = chunk.iter().map(|r| vec![r.anchor]).collect();
            let mut propose_ms = 0.0f64;
            let mut propose_us = 0u64;
            let opt_before = self.model.optimistic_aborts();
            let mtp_before = self.model.mtp_aborts();

            if any_drafts {
                let t_prop = Instant::now();
                let mut propose_failed: Option<(u64, GenerationError)> = None;
                let mut unique_depths: Vec<usize> =
                    depths.iter().copied().filter(|&d| d > 0).collect();
                unique_depths.sort_unstable();
                unique_depths.dedup();

                for d in unique_depths {
                    let mut batch_pairs: Vec<(usize, &mut ActiveMistralLane)> = lanes
                        .iter_mut()
                        .filter_map(|l| {
                            chunk
                                .iter()
                                .position(|r| r.lane_id == l.lane_id)
                                .filter(|&k| depths[k] == d)
                                .map(|k| (k, l))
                        })
                        .collect();
                    batch_pairs.sort_by_key(|&(k, _)| k);
                    for sub in batch_pairs.chunks_mut(8) {
                        if sub.len() >= 2 {
                            let mut reqs: Vec<(&mut MistralLarge5SessionState, u32)> =
                                Vec::with_capacity(sub.len());
                            for (k, lane) in sub.iter_mut() {
                                reqs.push((&mut lane.session, chunk[*k].anchor));
                            }
                            match self.model.propose_mtp_batched_1cb(&mut reqs, d) {
                                Ok(outs) => {
                                    for ((k, _), out) in sub.iter().zip(outs) {
                                        verify_windows[*k].extend_from_slice(&out.draft_tokens);
                                    }
                                }
                                Err(err) => {
                                    propose_failed =
                                        Some((chunk[sub[0].0].lane_id, map_mistral_error(err)));
                                    break;
                                }
                            }
                        } else if let Some((k, lane)) = sub.first_mut() {
                            match self
                                .model
                                .propose_mtp(&mut lane.session, chunk[*k].anchor, d)
                            {
                                Ok(out) => {
                                    verify_windows[*k].extend_from_slice(&out.draft_tokens);
                                }
                                Err(err) => {
                                    propose_failed =
                                        Some((chunk[*k].lane_id, map_mistral_error(err)));
                                    break;
                                }
                            }
                        }
                    }
                    if propose_failed.is_some() {
                        break;
                    }
                }
                propose_us = t_prop.elapsed().as_micros() as u64;
                propose_ms = t_prop.elapsed().as_secs_f64() * 1000.0;
                if let Some((bad_id, err)) = propose_failed {
                    if let Some(pos) = lanes.iter().position(|l| l.lane_id == bad_id) {
                        let lane = lanes.remove(pos);
                        self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                        lane.fail_and_forget(err, intake);
                    }
                    // Fail only `bad_id`; advance every healthy sibling lane in `chunk`
                    // via baseline 1-token decode so its already-consumed `pending_token`
                    // is never dropped.
                    for r in chunk.iter().filter(|r| r.lane_id != bad_id) {
                        if let Some(pos) = lanes.iter().position(|l| l.lane_id == r.lane_id) {
                            let mut lane = lanes.remove(pos);
                            match self.step_decode_baseline(&mut lane, r.anchor) {
                                Ok(Some((reason, stop))) => {
                                    self.finish_decoding_lane(lane, reason, stop, intake);
                                }
                                Ok(None) => lanes.insert(pos, lane),
                                Err(e) => {
                                    self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                                    lane.fail_and_forget(e, intake);
                                }
                            }
                        }
                    }
                    continue;
                }
            }

            let all_pure_greedy = chunk.iter().all(|r| r.pure_greedy);
            let use_gpu_sample = !all_pure_greedy && chunk.iter().all(|r| r.can_gpu_batch);
            let logit_mode = if any_drafts && all_pure_greedy {
                BatchedLogitMode::GreedyAllRows
            } else if any_drafts && use_gpu_sample {
                BatchedLogitMode::GpuOnlyAllRows
            } else if any_drafts {
                BatchedLogitMode::AllRows
            } else if all_pure_greedy {
                BatchedLogitMode::GreedyLastRowPerLane
            } else if use_gpu_sample {
                BatchedLogitMode::GpuOnlyLastRowPerLane
            } else {
                BatchedLogitMode::LastRowPerLane
            };

            let mut batch_lanes: Vec<(usize, &mut ActiveMistralLane)> = lanes
                .iter_mut()
                .filter_map(|l| {
                    chunk
                        .iter()
                        .position(|r| r.lane_id == l.lane_id)
                        .map(|k| (k, l))
                })
                .collect();
            batch_lanes.sort_by_key(|&(k, _)| k);
            if batch_lanes.len() != chunk.len() {
                continue;
            }
            let pre_positions: Vec<usize> = batch_lanes
                .iter()
                .map(|(_, l)| l.session.position())
                .collect();

            self.decode_forwards_count += 1;
            let t_ver = Instant::now();
            let batched_res = {
                let mut slices: Vec<MistralDecodeLaneSlice<'_>> =
                    Vec::with_capacity(batch_lanes.len());
                let mut gpu_samplers: Vec<&mut sampling::Sampler> =
                    Vec::with_capacity(batch_lanes.len());
                let mut step_bases: Vec<u64> = Vec::with_capacity(batch_lanes.len());
                let mut widths: Vec<usize> = Vec::with_capacity(batch_lanes.len());
                for (k, (_, l)) in batch_lanes.iter_mut().enumerate() {
                    slices.push(MistralDecodeLaneSlice {
                        session: &mut l.session,
                        tokens: &verify_windows[k],
                        capture_gdp_tree_snaps: verify_windows[k].len() > 1,
                        capture_mtp_h_gpu: verify_windows[k].len() > 1 && is_native_mtp,
                    });
                    gpu_samplers.push(&mut l.gpu_sampler);
                    step_bases.push(l.sampler.step);
                    widths.push(if any_drafts {
                        verify_windows[k].len()
                    } else {
                        1
                    });
                }
                self.model.forward_lanes_batched_with_tail(
                    &mut slices,
                    logit_mode,
                    |enc, logits_buf, eff_offsets| {
                        if use_gpu_sample {
                            for k in 0..gpu_samplers.len() {
                                gpu_samplers[k].encode_draw_rows(
                                    enc,
                                    logits_buf,
                                    eff_offsets[k],
                                    widths[k],
                                    step_bases[k],
                                )?;
                            }
                        }
                        Ok(())
                    },
                )
            };
            let verify_us = t_ver.elapsed().as_micros() as u64;
            let verify_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
            let warm_1cb = self.model.last_step_used_optimistic_1cb();
            let aborted = (self.model.optimistic_aborts() > opt_before
                && self.model.warm_hit_streak() == 0)
                || self.model.mtp_aborts() > mtp_before;

            let out = match batched_res {
                Ok(o) => o,
                Err(err) => {
                    let msg = map_mistral_error(err);
                    for r in chunk {
                        if let Some(pos) = lanes.iter().position(|l| l.lane_id == r.lane_id) {
                            let lane = lanes.remove(pos);
                            self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                            lane.fail_and_forget(GenerationError::Device(msg.to_string()), intake);
                        }
                    }
                    continue;
                }
            };

            let m_verify: usize = verify_windows.iter().map(Vec::len).sum();
            for (k, r) in chunk.iter().enumerate() {
                let Some(pos) = lanes.iter().position(|l| l.lane_id == r.lane_id) else {
                    continue;
                };
                let mut lane = lanes.remove(pos);
                let drafts_len = verify_windows[k].len().saturating_sub(1);
                if drafts_len == 0 {
                    let tok_res = if all_pure_greedy {
                        let tok = out.lane_greedy_tokens[k][0];
                        lane.sampler.advance_accepted_greedy(tok);
                        Ok(tok)
                    } else if use_gpu_sample {
                        match lane.gpu_sampler.read_draw_rows_outcomes(1) {
                            Ok(rows) => match rows.into_iter().next() {
                                Some(Ok(tok)) => {
                                    lane.sampler.advance_accepted_greedy(tok);
                                    Ok(tok)
                                }
                                Some(Err(metal::nn::GpuError::NoCandidates)) | None => {
                                    Err(GenerationError::NoCandidates)
                                }
                                Some(Err(err)) => Err(GenerationError::Device(err.to_string())),
                            },
                            Err(err) => Err(GenerationError::Device(err.to_string())),
                        }
                    } else {
                        lane.sampler.sample(&out.lane_logits[k])
                    };
                    if is_native_mtp {
                        self.mtp_depth_ctrl.observe_baseline_round(
                            lane.lane_id,
                            m_verify,
                            verify_ms,
                            warm_1cb,
                            aborted,
                            k == 0,
                        );
                    }
                    match tok_res {
                        Ok(tok) => {
                            lane.pending_token = Some(tok);
                            lanes.insert(pos, lane);
                        }
                        Err(err) => {
                            self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                            lane.fail_and_forget(err, intake);
                        }
                    }
                    continue;
                }

                let vocab = self.model.config().text_config.vocab_size;
                let (emitted, sampler_already_advanced): (Vec<u32>, bool) = if all_pure_greedy {
                    let greedy = &out.lane_greedy_tokens[k];
                    let raw_accepted = greedy
                        .iter()
                        .zip(verify_windows[k][1..].iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    let raw_keep = raw_accepted + 1;
                    let cap = raw_keep.min(r.rem_tokens);
                    let keep = lane
                        .thinking_budget
                        .as_ref()
                        .map_or(cap, |tb| tb.preview_keep_len(&greedy[..cap]).max(1));
                    (greedy[..keep].to_vec(), false)
                } else if use_gpu_sample {
                    let width = verify_windows[k].len();
                    match lane.gpu_sampler.read_draw_rows_outcomes(width) {
                        Ok(rows) => {
                            let max_emit = r.rem_tokens.min(width).max(1);
                            let mut em = Vec::with_capacity(max_emit);
                            let mut draw_err: Option<GenerationError> = None;
                            for (i, res) in rows.into_iter().take(max_emit).enumerate() {
                                let tok = match res {
                                    Ok(t) => t,
                                    Err(metal::nn::GpuError::NoCandidates) => {
                                        draw_err = Some(GenerationError::NoCandidates);
                                        break;
                                    }
                                    Err(err) => {
                                        draw_err = Some(GenerationError::Device(err.to_string()));
                                        break;
                                    }
                                };
                                em.push(tok);
                                if let Some(tb) = lane.thinking_budget.as_ref() {
                                    if tb.preview_keep_len(&em).max(1) < em.len() {
                                        em.pop();
                                        break;
                                    }
                                }
                                lane.sampler.advance_accepted_greedy(tok);
                                if i < drafts_len && tok != verify_windows[k][1 + i] {
                                    break;
                                }
                            }
                            if let Some(err) = draw_err {
                                self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                                lane.fail_and_forget(err, intake);
                                continue;
                            }
                            (em, true)
                        }
                        Err(err) => {
                            self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                            lane.fail_and_forget(GenerationError::Device(err.to_string()), intake);
                            continue;
                        }
                    }
                } else {
                    match lane.sampler.sample_coupled_verify(
                        &out.lane_logits[k],
                        vocab,
                        &verify_windows[k][1..],
                        r.rem_tokens,
                        lane.thinking_budget.as_ref(),
                    ) {
                        Ok(em) => (em, true),
                        Err(err) => {
                            self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                            lane.fail_and_forget(err, intake);
                            continue;
                        }
                    }
                };
                let keep = emitted.len();
                let accepted_drafts = keep.saturating_sub(1);

                if let Err(err) = self
                    .model
                    .finalize_batched_mtp_verify_lane(
                        &mut lane.session,
                        pre_positions[k],
                        &verify_windows[k],
                        keep,
                    )
                    .map_err(map_mistral_error)
                {
                    self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                    lane.fail_and_forget(err, intake);
                    continue;
                }

                self.mtp_depth_ctrl.observe_round(
                    lane.lane_id,
                    drafts_len,
                    accepted_drafts,
                    m_verify,
                    propose_ms,
                    verify_ms,
                    warm_1cb,
                    aborted,
                    k == 0,
                );
                lane.mtp_rounds += 1;
                lane.mtp_drafts += drafts_len;
                lane.mtp_accepted += accepted_drafts;
                lane.mtp_propose_us = lane.mtp_propose_us.saturating_add(propose_us);
                lane.mtp_verify_us = lane.mtp_verify_us.saturating_add(verify_us);

                let bonus_idx = emitted.len().saturating_sub(1);
                let mut lane_done: Option<Result<(FinishReason, Option<String>), GenerationError>> =
                    None;
                for (i, &tok) in emitted.iter().enumerate() {
                    if !sampler_already_advanced {
                        lane.sampler.advance_accepted_greedy(tok);
                    }
                    if i < bonus_idx {
                        match self.emit_token_to_lane(&mut lane, tok, true) {
                            Ok(Some(done)) => {
                                lane_done = Some(Ok(done));
                                break;
                            }
                            Ok(None) => {}
                            Err(e) => {
                                lane_done = Some(Err(e));
                                break;
                            }
                        }
                        if let Some(tb) = lane.thinking_budget.as_mut() {
                            if tb.has_pending_close() {
                                let inject = tb.take_pending_close();
                                match self.force_inject_tokens(&mut lane, &inject) {
                                    Ok(Some(done)) => {
                                        lane_done = Some(Ok(done));
                                        break;
                                    }
                                    Ok(None) => {}
                                    Err(e) => {
                                        lane_done = Some(Err(e));
                                        break;
                                    }
                                }
                            }
                        }
                    } else {
                        lane.pending_token = Some(tok);
                    }
                }
                match lane_done {
                    Some(Ok((reason, stop))) => {
                        self.finish_decoding_lane(lane, reason, stop, intake);
                    }
                    Some(Err(err)) => {
                        self.mtp_depth_ctrl.forget_lane(lane.lane_id);
                        lane.fail_and_forget(err, intake);
                    }
                    None => {
                        lanes.insert(pos, lane);
                    }
                }
            }
        }
    }
    fn flush_hotset_if_due(&mut self) {
        let routed = self.model.routed_tokens_total();
        let model_ref = &self.model;
        maybe_save_hotset(
            &mut self.hotset_tracker,
            MODEL_TYPE,
            routed,
            false,
            |_, _| Some(model_ref.export_hotset_profile()),
        );
    }
}

impl Resident for MistralLarge5Resident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn planned_uma_bytes(&self) -> Option<u64> {
        Some(self.planned_uma_bytes)
    }

    fn is_lpm_enabled(&self) -> bool {
        self.prefix_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .enabled
    }

    fn prefix_affinity(&self, request: &GenerationRequest) -> PrefixAffinity {
        let cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
        if !cache.enabled {
            return PrefixAffinity::default();
        }
        let tokens = if let Some(prompt) = &request.prompt {
            let Ok(toks) = self.tokenizer.encode(prompt) else {
                return PrefixAffinity::default();
            };
            toks
        } else {
            // Fast text-only chat probe for LPM grouping (skip visual requests,
            // matching `muse_glimmer_resident.rs` / `qwen3_5_resident.rs`).
            if request
                .messages
                .iter()
                .any(|m| m.content.visuals().next().is_some())
            {
                return PrefixAffinity::default();
            }
            let Ok(effort) = resolve_mistral_reasoning_effort(request) else {
                return PrefixAffinity::default();
            };
            let mut dummy_images = Vec::new();
            let mut lowered = Vec::with_capacity(request.messages.len());
            for msg in &request.messages {
                let Ok(lm) = lower_mistral_message(msg, &mut dummy_images, self.max_images) else {
                    return PrefixAffinity::default();
                };
                lowered.push(lm);
            }
            let tools_json: Vec<JsonValue> = if request.tool_choice == Some(ToolChoice::None) {
                Vec::new()
            } else {
                request.tools.iter().map(|t| t.to_wire_json()).collect()
            };
            let Ok(rendered) = self.chat_template.render(
                &lowered,
                &RenderOptions {
                    tools: &tools_json,
                    reasoning_effort: effort,
                    add_generation_prompt: true,
                    bos_token: &self.bos_token_str,
                    eos_token: &self.eos_token_str,
                },
            ) else {
                return PrefixAffinity::default();
            };
            let Ok(toks) = self.tokenizer.encode(&rendered) else {
                return PrefixAffinity::default();
            };
            toks
        };
        cache.probe_affinity(&tokens)
    }

    fn on_memory_pressure(&mut self) {
        let Some(action) = self.memory_guard.enforce(None) else {
            return;
        };
        let fraction = match action {
            crate::memory_guard::ShedAction::TrimWarn(_) => 0.5,
            crate::memory_guard::ShedAction::ClearCritical(_) => 1.0,
        };
        let mut cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
        cache.evict_fraction(fraction);
    }

    fn run(&mut self, job: Job) {
        let mut empty = ContinuousIntake::empty();
        self.run_continuous(vec![job], &mut empty);
    }

    fn run_group(&mut self, jobs: Vec<Job>) {
        let mut empty = ContinuousIntake::empty();
        self.run_continuous(jobs, &mut empty);
    }

    fn run_continuous(&mut self, first_batch: Vec<Job>, intake: &mut ContinuousIntake<'_>) {
        let mut lanes: Vec<ActiveMistralLane> = Vec::with_capacity(self.max_concurrency);
        for job in first_batch {
            if let Some(lane) = self.admit_job(job, intake) {
                lanes.push(lane);
            }
        }

        let mut decode_debt_ms: f64 = 0.0;

        while !lanes.is_empty() {
            self.on_memory_pressure();

            // Continuously admit waiting requests up to `max_concurrency`.
            if lanes.len() < self.max_concurrency {
                let free_slots = self.max_concurrency - lanes.len();
                let new_jobs = intake.try_admit(self, free_slots);
                for job in new_jobs {
                    if let Some(lane) = self.admit_job(job, intake) {
                        lanes.push(lane);
                    }
                }
            }

            // 1. Advance at most one prefill chunk per round (interleaved with decode).
            let has_decoding = lanes.iter().any(|l| l.stage == LaneStage::Decoding);
            if !has_decoding || decode_debt_ms <= 0.0 {
                if let Some(pf_idx) = lanes.iter().position(|l| l.stage == LaneStage::Prefilling) {
                    if lanes[pf_idx].job.is_cancelled() {
                        let lane = lanes.remove(pf_idx);
                        lane.finish_and_forget(FinishReason::Cancelled, None, intake);
                        continue;
                    }
                    // Flush any decoding lane's deferred DFlash2 commit before prefill
                    // overwrites shared `tap_buffers`.
                    for dec_lane in lanes.iter_mut() {
                        if dec_lane.pending_dflash_commit.is_some() {
                            let _ = self.flush_pending_dflash_commit(dec_lane);
                        }
                    }
                    let t0 = Instant::now();
                    let mut lane = lanes.remove(pf_idx);
                    match self.step_prefill_chunk(&mut lane, has_decoding) {
                        Ok(finished_prefill) => {
                            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
                            if has_decoding {
                                decode_debt_ms += elapsed;
                            }
                            if finished_prefill && lane.max_tokens == 0 {
                                lane.finish_and_forget(FinishReason::MaxTokens, None, intake);
                            } else {
                                lanes.insert(pf_idx, lane);
                            }
                        }
                        Err(err) => {
                            lane.fail_and_forget(err, intake);
                        }
                    }
                }
            }

            // 2. Advance all active decoding lanes (batched across `c = 2..N` when eligible).
            let t_dec = Instant::now();
            self.step_decoding_lanes_round(&mut lanes, intake);
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            decode_debt_ms = (decode_debt_ms - dec_ms).max(0.0);

            // Poll Cold Tier events and persist hotset tracker periodically.
            self.prefix_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .poll_cold(cold_unix_ms());
            self.flush_hotset_if_due();
        }
    }

    #[cfg(test)]
    fn decode_forwards(&self) -> usize {
        self.decode_forwards_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_chunk_id_is_deterministic_and_distinct() {
        let a = content_chunk_id(1, b"hello world");
        let b = content_chunk_id(1, b"hello world");
        let c = content_chunk_id(2, b"hello world");
        let d = content_chunk_id(1, b"hello worle");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }

    #[test]
    fn manifest_round_trip_and_corruption_rejected() {
        let manifest = ColdManifestPayload {
            position: 4096,
            kv_page_bytes: 32_768,
            kv_page_count: 128,
            dsa_page_bytes: 8_192,
            dsa_page_count: 128,
            mtp_kv_page_bytes: 32_768,
            mtp_kv_page_count: 128,
            mtp_dsa_page_bytes: 8_192,
            mtp_dsa_page_count: 128,
            meta_chunk_ids: vec![[1, 2], [3, 4]],
            kv_chunk_ids: vec![[10, 20], [30, 40]],
            dsa_chunk_ids: vec![[50, 60], [70, 80]],
            mtp_kv_chunk_ids: vec![[90, 100]],
            mtp_dsa_chunk_ids: vec![[110, 120]],
            drafter_chunk_ids: vec![[130, 140]],
        };
        let encoded = manifest.encode();
        assert!((encoded.len() as u64) < DEFAULT_QUEUE_BYTES);
        let decoded = ColdManifestPayload::decode(&encoded).expect("decode valid manifest");
        assert_eq!(decoded.position, 4096);
        assert_eq!(decoded.kv_page_bytes, 32_768);
        assert_eq!(decoded.kv_page_count, 128);
        assert_eq!(decoded.mtp_kv_page_count, 128);
        assert_eq!(decoded.meta_chunk_ids, vec![[1, 2], [3, 4]]);
        assert_eq!(decoded.kv_chunk_ids, vec![[10, 20], [30, 40]]);
        assert_eq!(decoded.mtp_kv_chunk_ids, vec![[90, 100]]);
        assert_eq!(decoded.drafter_chunk_ids, vec![[130, 140]]);

        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xFF;
        assert!(ColdManifestPayload::decode(&bad_magic).is_err());

        assert!(ColdManifestPayload::decode(&encoded[..encoded.len() - 1]).is_err());

        let mut trailing = encoded;
        trailing.push(0xAA);
        assert!(ColdManifestPayload::decode(&trailing).is_err());
    }

    #[test]
    fn chunk_store_detects_crc_corruption_and_truncation() {
        let dir = std::env::temp_dir().join(format!(
            "genie-ml5-chunkstore-test-{}-{}",
            std::process::id(),
            cold_unix_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        let store = MistralLarge5ColdChunkStore::open(dir.clone(), 16 * 1024 * 1024).unwrap();
        let payload = vec![0x5Au8; 4096];
        let id = content_chunk_id(1, &payload);
        let prot = HashSet::from([id]);
        store.ensure_persisted(id, &payload, &prot).unwrap();
        assert_eq!(store.load_chunk(id).unwrap(), payload);

        // Corrupt a byte in payload -> CRC32C must fail cleanly.
        let path = store.chunk_path(id);
        let mut raw = fs::read(&path).unwrap();
        raw[100] ^= 0x01;
        fs::write(&path, &raw).unwrap();
        assert!(store.load_chunk(id).is_err());

        // Truncate -> must fail cleanly.
        fs::write(&path, &raw[..2]).unwrap();
        assert!(store.load_chunk(id).is_err());

        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dflash_dinkelbach_walk_gate_converges_and_honors_env() {
        const GIB: usize = 1024 * 1024 * 1024;
        // Canonical Mistral-Large-5 4bit-dynamic geometry:
        // active trunk = 4.63 GB (excluding inactive 0.87 GB embed_tokens),
        // draft step = 1.45 GB (0.58 GB drafter + 0.87 GB lm_head).
        let b_active_trunk = 4_629_000_000usize;
        let b_draft_step = 1_450_000_000usize;
        let moe_layers = 28usize;
        let num_experts = 512usize;
        let top_k = 10usize;
        let b_exp = 3_342_336usize;
        let total_routed = moe_layers * num_experts * b_exp;

        // 1. FullResident M2 Ultra: initial prior excludes embed_tokens (~0.165 vs old buggy 0.110),
        //    and online Dinkelbach updates converge right into the optimal M=4..5 stopping region
        //    (threshold ~0.19..0.28 for p=0.60, cutting off low-yield M=7..8 tail drafts).
        let mut full_gate = DflashThroughputGate::new(
            b_active_trunk,
            b_draft_step,
            moe_layers,
            num_experts,
            top_k,
            b_exp,
            true,
            total_routed,
            total_routed,
            None,
        );
        let init_t = f32::from_bits(full_gate.current_gate().threshold_bits());
        assert!(
            init_t > 0.14 && init_t < 0.20,
            "expected FullResident initial Dinkelbach gate in (0.14, 0.20), got {init_t}"
        );

        // Simulate M2 Ultra rounds with p = 0.60 geometric survival (S_k = 0.60^k),
        // T_draft = 4.5 ms, T_verify(M) = 13.0 + 2.2 * (M - 1) ms.
        let p = 0.60f64;
        for _ in 0..40 {
            let tau = f32::from_bits(full_gate.current_gate().threshold_bits()) as f64;
            let mut drafts = 0usize;
            while drafts < 7 && p.powi((drafts + 1) as i32) >= tau {
                drafts += 1;
            }
            let chain_len = 1 + drafts;
            let verify_ms = 13.0 + 2.2 * (drafts as f64);
            let round_ms = 4.5 + verify_ms;
            let expected_emitted = (0..=drafts).map(|k| p.powi(k as i32)).sum::<f64>();
            full_gate.observe_round(
                chain_len,
                expected_emitted.round() as usize,
                round_ms,
                verify_ms,
            );
        }
        let converged_t = f32::from_bits(full_gate.current_gate().threshold_bits());
        let mut converged_drafts = 0usize;
        while converged_drafts < 7
            && p.powi((converged_drafts + 1) as i32) >= f64::from(converged_t)
        {
            converged_drafts += 1;
        }
        let converged_m = 1 + converged_drafts;
        assert!(
            (4..=5).contains(&converged_m),
            "expected online Dinkelbach gate to converge M2 Ultra to M in 4..=5 (vs old 0.110 M=7..8 over-drafting), got M={converged_m} (tau={converged_t:.3})"
        );

        // 2. Streamed (~45% pool): higher initial gate than FullResident to protect bounded slot cache.
        let streamed_gate = DflashThroughputGate::new(
            b_active_trunk,
            b_draft_step,
            moe_layers,
            num_experts,
            top_k,
            b_exp,
            false,
            20 * GIB,
            total_routed,
            None,
        );
        let streamed_t = f32::from_bits(streamed_gate.current_gate().threshold_bits());
        assert!(
            streamed_t > init_t && streamed_t <= 0.45,
            "expected Streamed initial gate > FullResident ({init_t}) and <= 0.45, got {streamed_t}"
        );

        // 3. Env overrides ("off"/"0" -> WalkGate::OFF, float -> exact pinned threshold even after observations).
        let mut off_gate = DflashThroughputGate::new(
            b_active_trunk,
            b_draft_step,
            moe_layers,
            num_experts,
            top_k,
            b_exp,
            true,
            total_routed,
            total_routed,
            Some("off"),
        );
        assert_eq!(off_gate.current_gate(), WalkGate::OFF);
        off_gate.observe_round(4, 2, 24.0, 19.5);
        assert_eq!(off_gate.current_gate(), WalkGate::OFF);

        let mut explicit = DflashThroughputGate::new(
            b_active_trunk,
            b_draft_step,
            moe_layers,
            num_experts,
            top_k,
            b_exp,
            true,
            total_routed,
            total_routed,
            Some("0.2"),
        );
        assert!((f32::from_bits(explicit.current_gate().threshold_bits()) - 0.2).abs() < 1e-6);
        explicit.observe_round(4, 3, 22.0, 18.0);
        assert!((f32::from_bits(explicit.current_gate().threshold_bits()) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn dual_speculator_auto_selection_tracks_static_full_resident_uma() {
        let mut auto_sc = SpeculativeConfig::new(std::path::PathBuf::from("/model/speculator"));
        auto_sc.fail_open = true;
        let mut explicit_sc = SpeculativeConfig::new(std::path::PathBuf::from("/explicit/dflash2"));
        explicit_sc.fail_open = false;

        // Dual checkpoint (mtp.* + auto-discovered speculator/):
        // - Streamed host (`dflash2_fits_full_resident == false`) -> falls back to built-in NativeMtp.
        assert!(!should_prefer_dflash2(false, true, Some(&auto_sc), false));
        // - FullResident host (`dflash2_fits_full_resident == true`) -> auto-selects bundled DFlash2.
        assert!(should_prefer_dflash2(false, true, Some(&auto_sc), true));
        // Explicit --speculative always overrides NativeMtp regardless of full-resident fit.
        assert!(should_prefer_dflash2(
            false,
            true,
            Some(&explicit_sc),
            false
        ));
        assert!(should_prefer_dflash2(false, true, Some(&explicit_sc), true));
        // Without MTP weights, auto-discovered bundled speculator is always selected.
        assert!(should_prefer_dflash2(false, false, Some(&auto_sc), false));
        // --no-speculative disables both.
        assert!(!should_prefer_dflash2(true, true, Some(&explicit_sc), true));
        assert!(!should_prefer_dflash2(true, true, Some(&auto_sc), true));
        assert!(!should_prefer_dflash2(true, false, Some(&auto_sc), false));
    }

    #[test]
    fn native_mtp_depth_controller_dinkelbach_cooldown_and_tile_cap() {
        let mut ctrl = NativeMtpDepthController::new(3, 8, true);

        // A cold NVMe-streamed round (750 ms, `warm_1cb = false`) must NEVER poison the GPU
        // cost model or starve subsequent speculation rounds.
        ctrl.observe_round(99, 3, 2, 4, 20.0, 750.0, false, false, true);
        assert!(
            ctrl.choose_depth_for_lane(99, 3, 1) > 0,
            "cold NVMe fallback timing must not disable MTP"
        );

        // High acceptance converges to d = 3 once ramp unlocks.
        for _ in 0..8 {
            ctrl.observe_round(1, 3, 3, 4, 3.0, 22.0, true, false, true);
        }
        assert!(ctrl.lane_state(1).alpha_hat > 0.85);
        assert_eq!(ctrl.choose_depth_for_lane(1, 3, 1), 3);

        // Low acceptance drops depth to 0 via Dinkelbach gain/cost objective.
        for _ in 0..16 {
            ctrl.observe_round(2, 3, 0, 4, 3.0, 24.0, true, false, true);
        }
        assert!(ctrl.lane_state(2).alpha_hat < 0.20);
        assert_eq!(ctrl.choose_depth_for_lane(2, 3, 1), 0);

        // Unobserved baseline tokens relax stale low `alpha_hat` back toward the prior so
        // a transient high-entropy burst never permanently latches the lane at `d = 0`.
        let mut recovered_d = 0;
        for _ in 0..16 {
            ctrl.observe_baseline_round(2, 1, 14.5, true, false, true);
            recovered_d = ctrl.choose_depth_for_lane(2, 3, 1);
            if recovered_d > 0 {
                break;
            }
        }
        assert!(
            recovered_d > 0,
            "lane must re-probe speculation after transient low-alpha burst"
        );

        // Medium acceptance selects an intermediate depth or positive depth > 0 while below d_max.
        for _ in 0..24 {
            ctrl.observe_round(3, 2, 1, 3, 2.0, 19.5, true, false, true);
        }
        let d_med = ctrl.choose_depth_for_lane(3, 3, 1);
        assert!(
            d_med <= 2,
            "medium acceptance should not over-speculate: d_med={d_med}"
        );

        // Streamed-MoE abort imposes 2-round cooldown, followed by 0 -> 1 -> 2 -> 3 recovery.
        ctrl.observe_round(1, 3, 3, 4, 3.0, 24.0, false, true, true);
        assert_eq!(ctrl.lane_state(1).cooldown_remaining, 2);
        assert_eq!(ctrl.choose_depth_for_lane(1, 3, 1), 0);

        ctrl.observe_baseline_round(1, 1, 14.5, true, false, true);
        assert_eq!(ctrl.lane_state(1).cooldown_remaining, 1);
        assert_eq!(ctrl.choose_depth_for_lane(1, 3, 1), 0);

        ctrl.observe_baseline_round(1, 1, 14.5, true, false, true);
        assert_eq!(ctrl.lane_state(1).cooldown_remaining, 0);
        assert_eq!(ctrl.choose_depth_for_lane(1, 3, 1), 1);

        ctrl.observe_round(1, 1, 1, 2, 1.1, 17.0, true, false, true);
        assert_eq!(ctrl.choose_depth_for_lane(1, 3, 1), 2);
        ctrl.observe_round(1, 2, 2, 3, 2.2, 19.5, true, false, true);
        assert_eq!(ctrl.choose_depth_for_lane(1, 3, 1), 3);

        // Multi-lane indirect-GEMV tile cap: 3 high-alpha lanes requesting d=3 each would need 12 tokens,
        // so controller caps total sum(1 + d_i) <= 8 and drops lowest-alpha lane(s) first.
        for _ in 0..8 {
            ctrl.observe_round(10, 3, 3, 4, 3.0, 22.0, true, false, true);
            ctrl.observe_round(11, 3, 2, 4, 3.0, 22.0, true, false, false);
            ctrl.observe_round(12, 3, 1, 4, 3.0, 22.0, true, false, false);
        }
        let depths = ctrl.choose_depths_for_lanes(&[(10, 3), (11, 3), (12, 3)]);
        let total_m: usize = depths.iter().map(|&d| 1 + d).sum();
        assert!(total_m <= 8, "exceeded M_gemv_max=8: depths={depths:?}");
        assert!(
            depths[0] >= depths[2],
            "lowest alpha_hat lane must drop first: {depths:?}"
        );
    }

    #[test]
    fn native_mtp_depth_controller_streaming_physics_and_high_concurrency_caps() {
        let mut ctrl = NativeMtpDepthController::new(3, 8, true).with_moe_geometry(512, 10);

        // Coupon-collector check: M=4 touches ~38.84 unique experts vs 10.0 at M=1 (~3.88x).
        let e1 = ctrl.expected_unique_experts(1);
        let e4 = ctrl.expected_unique_experts(4);
        assert!((e1 - 10.0).abs() < 1e-6);
        assert!(e4 > 38.0 && e4 < 39.5, "unexpected E_eff(4)={e4}");

        // Warm / full-resident (`p_warm = 1.0`) selects full d_max = 3 at c = 1 and c = 2.
        for _ in 0..8 {
            ctrl.observe_round(1, 3, 3, 4, 3.0, 22.0, true, false, true);
            ctrl.observe_round(2, 3, 3, 4, 3.0, 22.0, true, false, false);
        }
        assert_eq!(ctrl.choose_depths_for_lanes(&[(1, 3)]), vec![3]);
        assert_eq!(ctrl.choose_depths_for_lanes(&[(1, 3), (2, 3)]), vec![3, 3]);

        // High concurrency caps:
        // - c = 4 (`max_gemv_tokens = 8`): sum(1 + d_i) <= 8 -> d_i <= 1
        // - c = 8: d_i = 0 for all lanes (zero TensorOps BM=16 padding waste)
        let c4_depths = ctrl.choose_depths_for_lanes(&[(1, 3), (2, 3), (3, 3), (4, 3)]);
        assert_eq!(c4_depths, vec![1, 1, 1, 1]);
        assert_eq!(c4_depths.iter().map(|&d| 1 + d).sum::<usize>(), 8);

        let c8_specs: Vec<(u64, usize)> = (1..=8).map(|id| (id, 3)).collect();
        assert_eq!(ctrl.choose_depths_for_lanes(&c8_specs), vec![0; 8]);

        // Moderate streamed misses (`warm_1cb = false`, 45 ms verify at M=4) smoothly step
        // depth down below d_max = 3; heavier NVMe streaming stalls (`80 ms` at M=4) drop
        // depth to 0 so MTP never degrades below baseline.
        for r in 0..16 {
            let acc = if r % 2 == 0 { 3 } else { 2 };
            ctrl.observe_round(1, 3, acc, 4, 3.3, 45.0, false, false, true);
        }
        assert!(ctrl.p_warm_1cb < 0.10);
        let d_mod_miss = ctrl.choose_depth_for_lane(1, 3, 1);
        assert!(
            d_mod_miss < 3,
            "moderate cold streaming stalls must reduce MTP depth below 3, got {d_mod_miss}"
        );

        for r in 0..24 {
            let acc = if r % 2 == 0 { 3 } else { 2 };
            ctrl.observe_round(1, 3, acc, 4, 3.3, 80.0, false, false, true);
        }
        assert_eq!(
            ctrl.choose_depth_for_lane(1, 3, 1),
            0,
            "sustained heavy cold streaming stalls must drop MTP depth to 0"
        );

        // Once the expert pool warms up (`warm_1cb = true` on M=1 baseline rounds),
        // `p_warm_1cb -> 1.0` and depth smoothly recovers back to full `d_max = 3`.
        for _ in 0..48 {
            ctrl.observe_baseline_round(1, 1, 14.5, true, false, true);
        }
        assert!(ctrl.p_warm_1cb > 0.99);
        assert_eq!(
            ctrl.choose_depth_for_lane(1, 3, 1),
            3,
            "MTP depth must recover to d_max=3 once warm 1-CB hits resume"
        );
    }

    #[test]
    fn coupled_stochastic_verify_matches_sequential_sampling_bit_exact() {
        let vocab = 64usize;
        let params = SamplingParams {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            ..crate::sampling::NEUTRAL
        };
        let mut ref_sampler = CpuSamplerState::new(vocab, params, BTreeSet::new(), 42);
        let mut spec_sampler = CpuSamplerState::new(vocab, params, BTreeSet::new(), 42);

        // Build 4 deterministic logit rows with mild peaks so T=0.6 samples non-trivial tokens.
        let mut all_logits = vec![0.0f32; 4 * vocab];
        for r in 0..4 {
            for v in 0..vocab {
                all_logits[r * vocab + v] = (((r * 17 + v * 13) % 29) as f32 - 14.0) * 0.25;
            }
            all_logits[r * vocab + (r * 7 + 3) % vocab] = 3.5;
        }

        // Compute exact non-speculative sequential draws for reference.
        let mut ref_seq = Vec::new();
        for r in 0..4 {
            ref_seq.push(
                ref_sampler
                    .sample(&all_logits[r * vocab..(r + 1) * vocab])
                    .expect("ref sample"),
            );
        }

        // Case 1: Full-accept (drafts match exact target draws) -> emits all 4 tokens identically.
        let emitted_full = spec_sampler
            .sample_coupled_verify(&all_logits, vocab, &ref_seq[..3], 16, None)
            .expect("full accept");
        assert_eq!(emitted_full, ref_seq);
        assert_eq!(spec_sampler.step, ref_sampler.step);
        assert_eq!(spec_sampler.counts, ref_sampler.counts);

        // Case 2: Mid-reject at draft index 1 -> emits ref_seq[0..2] identically and preserves
        // exact sampler state for subsequent steps.
        let mut ref_mid = CpuSamplerState::new(vocab, params, BTreeSet::new(), 42);
        let mut spec_mid = CpuSamplerState::new(vocab, params, BTreeSet::new(), 42);
        let bad_draft_1 = (ref_seq[1] + 1) % (vocab as u32);
        let emitted_mid = spec_mid
            .sample_coupled_verify(
                &all_logits,
                vocab,
                &[ref_seq[0], bad_draft_1, ref_seq[2]],
                16,
                None,
            )
            .expect("mid reject");
        assert_eq!(emitted_mid, &ref_seq[..2]);
        for r in 0..2 {
            assert_eq!(
                ref_mid
                    .sample(&all_logits[r * vocab..(r + 1) * vocab])
                    .expect("ref mid"),
                emitted_mid[r]
            );
        }
        // Subsequent step continues bit-identically.
        assert_eq!(
            spec_mid.sample(&all_logits[2 * vocab..3 * vocab]).unwrap(),
            ref_mid.sample(&all_logits[2 * vocab..3 * vocab]).unwrap()
        );
    }

    #[test]
    fn prefix_cache_arc_sharing_and_lineage_eviction_preserves_concurrent_conversations() {
        let now = Instant::now();
        let page_size = 4usize;
        let ns_hash = 42u64;
        // Case 1 (budget = 3,200 B, fits Conv B turn 3 + turn 4 + Conv A tip):
        // Conv A runs 6 sequential turns while Conv B sleeps; Priority 2a reclaims
        // Conv A's own obsolete ancestors so BOTH Conv B's turn-3 branch point AND
        // turn-4 tip survive untouched in RAM.
        let mut cache = MistralLarge5PrefixCache {
            enabled: true,
            page_size,
            hot_budget_bytes: 3_200,
            session_admission_bytes: 3_200,
            ttl: Duration::from_secs(600),
            namespace: Namespace::new(MODEL_TYPE, "test", "test"),
            namespace_hash: ns_hash,
            live_bytes: 0,
            chunk_refcounts: HashMap::new(),
            entries: VecDeque::new(),
            cold: None,
        };

        let make_entry =
            |tokens: Vec<u32>, base: Option<&MistralLarge5CachedEntry>, is_turn_boundary: bool| {
                let pages = tokens.len().div_ceil(page_size);
                let shared = base.map_or(0, |b| (b.position / page_size).min(pages));
                let mut kv_pages = Vec::with_capacity(pages);
                let mut dsa_chunks = Vec::with_capacity(pages);
                for p in 0..pages {
                    if let Some(b) = base.filter(|_| p < shared) {
                        kv_pages.push(Arc::clone(&b.kv_pages[p]));
                        dsa_chunks.push(Arc::clone(&b.dsa_chunks[p]));
                    } else {
                        kv_pages.push(Arc::new(vec![(p as u8).wrapping_add(1); 200]));
                        dsa_chunks.push(Arc::new(vec![(p as u8).wrapping_add(9); 40]));
                    }
                }
                let meta_and_gdp = Arc::new(vec![7u8; 100]);
                let byte_len = meta_and_gdp.len()
                    + kv_pages.iter().map(|v| v.len()).sum::<usize>()
                    + dsa_chunks.iter().map(|v| v.len()).sum::<usize>();
                Arc::new(MistralLarge5CachedEntry {
                    namespace_hash: ns_hash,
                    tokens: tokens.clone(),
                    position: tokens.len(),
                    meta_and_gdp,
                    kv_pages,
                    dsa_chunks,
                    mtp_kv_pages: Vec::new(),
                    mtp_dsa_chunks: Vec::new(),
                    drafter_bytes: None,
                    byte_len,
                    is_turn_boundary,
                    last_used_at: now,
                })
            };

        // Conv B: turn 3 (16 tok = 4 pages = 1060 B) + turn 4 (20 tok = 5 pages, +340 B inc).
        let b_t3_toks: Vec<u32> = (100..116).collect();
        let b_t3 = make_entry(b_t3_toks.clone(), None, true);
        assert!(cache.insert_hot_only(Arc::clone(&b_t3), now));
        assert_eq!(cache.live_bytes, 1_060);

        let b_t4_toks: Vec<u32> = (100..120).collect();
        let b_t4 = make_entry(b_t4_toks.clone(), Some(&b_t3), true);
        assert!(cache.insert_hot_only(Arc::clone(&b_t4), now));
        // Only 1 new page (240 B) + new GDP meta (100 B) added — 4 pages shared via Arc.
        assert_eq!(cache.live_bytes, 1_400);

        // Conv A runs 6 consecutive turns while Conv B sleeps.
        // Without Arc sharing + Priority 2a own-lineage eviction, Conv A would blow
        // 3,200 B in 3 turns and evict all of Conv B via FIFO.
        let mut prev_a: Option<Arc<MistralLarge5CachedEntry>> = None;
        for step in 0..6usize {
            let len = 12 + step * 2;
            let a_toks: Vec<u32> = (1..=(len as u32)).collect();
            let entry_a = make_entry(a_toks, prev_a.as_deref(), true);
            assert!(cache.insert_hot_only(Arc::clone(&entry_a), now));
            prev_a = Some(entry_a);
            assert!(cache.live_bytes <= cache.hot_budget_bytes);
        }

        // BOTH Conv B's turn-3 branch point AND turn-4 leaf MUST still be hot in RAM!
        let mut b_branch = b_t3_toks.clone();
        b_branch.extend([999, 1000]);
        let hit_b_branch = cache.match_longest(&b_branch);
        assert_eq!(
            hit_b_branch.map(|(d, _)| d),
            Some(b_t3_toks.len()),
            "Conv B turn-3 branch point must survive Conv A's sequential turns"
        );
        let mut b_cont = b_t4_toks.clone();
        b_cont.push(1001);
        let hit_b_leaf = cache.match_longest(&b_cont);
        assert_eq!(
            hit_b_leaf.map(|(d, _)| d),
            Some(b_t4_toks.len()),
            "Conv B turn-4 active leaf must survive Conv A's sequential turns"
        );

        // Case 2 (tight budget = 2,600 B, fits exactly 2 leaves of 1,300 B each):
        // Conv B's stale ancestor b_t3 is reclaimed first while Conv B's active leaf
        // b_t4 survives alongside Conv A's active leaf.
        let mut tight = MistralLarge5PrefixCache {
            enabled: true,
            page_size,
            hot_budget_bytes: 2_600,
            session_admission_bytes: 2_600,
            ttl: Duration::from_secs(600),
            namespace: Namespace::new(MODEL_TYPE, "test", "test"),
            namespace_hash: ns_hash,
            live_bytes: 0,
            chunk_refcounts: HashMap::new(),
            entries: VecDeque::new(),
            cold: None,
        };
        assert!(tight.insert_hot_only(Arc::clone(&b_t3), now));
        assert!(tight.insert_hot_only(Arc::clone(&b_t4), now));
        let mut prev_a2: Option<Arc<MistralLarge5CachedEntry>> = None;
        for step in 0..4usize {
            let len = 12 + step * 2;
            let a_toks: Vec<u32> = (1..=(len as u32)).collect();
            let entry_a = make_entry(a_toks, prev_a2.as_deref(), true);
            assert!(tight.insert_hot_only(Arc::clone(&entry_a), now));
            prev_a2 = Some(entry_a);
            assert!(tight.live_bytes <= tight.hot_budget_bytes);
        }
        assert_eq!(
            tight.match_longest(&b_cont).map(|(d, _)| d),
            Some(b_t4_toks.len()),
            "under tight 2-leaf budget, Conv B's active leaf must still survive"
        );

        // Full eviction must drain live_bytes and chunk_refcounts cleanly to 0.
        cache.evict_fraction(1.0);
        assert_eq!(cache.live_bytes, 0);
        assert!(cache.chunk_refcounts.is_empty());
        tight.evict_fraction(1.0);
        assert_eq!(tight.live_bytes, 0);
        assert!(tight.chunk_refcounts.is_empty());
    }
}
