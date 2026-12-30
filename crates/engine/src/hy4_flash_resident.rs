//! Resident execution thread implementation for `Hy4-flash` (`hy_v4_flash`).
//!
//! Owns the uploaded [`Hy4FlashModel`], GPU [`Sampler`] pool, bounded LRU
//! [`Hy4Checkpoint`] prefix cache, [`Hy4Tokenizer`], [`Hy4ChatTemplate`], and
//! macOS VM memory-pressure guard on the engine's dedicated execution thread.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use blocks::gguf::{is_dfly_filename_hint, GgufFile};
use blocks::gguf_tokenizer::{EncodeOptions as GgufEncodeOptions, GgufTokenizer};
use cache::cold::{
    ColdConfig, ColdError, ColdEvent, ColdRestore, ColdTier, Crc32c, EvictionPolicy,
    NamespaceDigest, RestorePoint, DEFAULT_QUEUE_BYTES,
};
use cache::page::{Page, PageRef};
use cache::Namespace;
use hy4_flash::{
    build_hy4_mrope_positions, discover_dfly2_dir, discover_dfly2_gguf, expand_image_placeholders,
    prepare_encoded_image, Dfly2Discovery, Dfly2DraftOptions, Dfly2DraftTree, Dfly2Drafter,
    Dfly2GgufDiscovery, Hy4ChatMessage, Hy4ChatRenderOptions, Hy4ChatTemplate, Hy4Checkpoint,
    Hy4Config, Hy4FlashModel, Hy4GenerationConfig, Hy4GgufWeights, Hy4ImageGrid,
    Hy4ImagePlaceholderGrid, Hy4ModelError, Hy4MropePositions, Hy4MultimodalInput, Hy4OpenOptions,
    Hy4Session, Hy4Tokenizer, Hy4VerifyCommit, Hy4VerifyLane, Hy4VisionConfig,
    Hy4VisionSpecialTokens, PreparedHy4Image, DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS,
    HY4_GGUF_ARCHITECTURE, MODEL_TYPE, TOK_HY_END, TOK_HY_PAD, TOK_THINK_BEGIN, TOK_THINK_END,
};
use metal::nn::mla::MAX_MLA_TREE_NODES;
use metal::nn::{Buffer, GpuError};
use sampling::Sampler;
use serde_json::{json, Value as JsonValue};
use spec::gate::{DeviceReport, GateBytes, MemoryGate, SPEC_FORCE_ENV};
use spec::verify_budget::{LaneVerifyInput, VerifyBudget, VerifyBudgetConfig, VerifyCostRegime};

use crate::config::{EngineConfig, EngineOpenOptions, ExpertResidencyPolicy};
use crate::engine::{ContinuousIntake, Job, PrefixAffinity, Resident};
use crate::error::{invalid, EngineError, GenerationError};
use crate::expert_hotset::{
    init_hotset_tracker_and_prewarm, load_startup_hotset_profile, maybe_save_hotset,
    ExpertHotsetTracker,
};
use crate::info::EngineInfo;
use crate::memory_guard::{MemoryGuard, MemoryPressureSource};
use crate::prefix_cache::{cold_refusal_is_ordinary, ColdCacheConfig, PrefixCacheConfig};
use crate::request::{
    ContentPart, GenerationRequest, Message, Role, ToolChoice, VisualKind, VisualSource,
    REASONING_EFFORTS,
};
use crate::sampling::{
    resolve_sampling_seed, SamplingOverrides, SamplingParams, SamplingResolution,
    SUFFIX_REPETITION_ALL,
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

fn is_hy4_flash_safetensors_dir(directory: &Path) -> bool {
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

fn is_gguf_file_path(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

fn is_hy4_flash_gguf_backbone_file(path: &Path) -> bool {
    if !is_gguf_file_path(path) {
        return false;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    if is_dfly_filename_hint(file_name) {
        return false;
    }
    let Ok(file) = GgufFile::open(path) else {
        return false;
    };
    !file.is_mmproj()
        && !file.is_ple_only()
        && !file.is_speculator_draft()
        && file.metadata_str("general.architecture") == Some(HY4_GGUF_ARCHITECTURE)
}

pub(crate) fn is_hy4_flash_gguf_path(path: &Path) -> bool {
    if is_gguf_file_path(path) {
        return is_hy4_flash_gguf_backbone_file(path);
    }
    if path.is_dir() {
        return std::fs::read_dir(path).ok().is_some_and(|entries| {
            entries
                .flatten()
                .any(|entry| is_hy4_flash_gguf_backbone_file(&entry.path()))
        });
    }
    false
}

/// Detect whether `directory` declares a `Hy4-flash` (`hy_v4_flash`) SafeTensors
/// or GGUF v3 checkpoint.
pub fn is_hy4_flash_directory(directory: &Path) -> bool {
    is_hy4_flash_safetensors_dir(directory) || is_hy4_flash_gguf_path(directory)
}

/// Detect whether `path` (with optional auxiliary GGUF shards) is a `Hy4-flash`
/// SafeTensors or GGUF checkpoint.
pub(crate) fn is_hy4_flash_path_with_auxiliary(path: &Path, _auxiliary_shards: &[PathBuf]) -> bool {
    is_hy4_flash_directory(path)
}

enum Hy4ResidentTokenizer {
    Hf(Box<Hy4Tokenizer>),
    Gguf(Box<GgufTokenizer>),
}

impl Hy4ResidentTokenizer {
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

    fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, String> {
        match self {
            Self::Hf(tok) => tok.decode_bytes(tokens).map_err(|e| e.to_string()),
            Self::Gguf(tok) => tok.decode_bytes(tokens, true).map_err(|e| e.to_string()),
        }
    }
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

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use crate::prefix_cache::{
    cold_record_namespace, cold_unix_ms, ColdCheckpointFingerprint, COLD_ADOPT_POLL_INTERVAL,
};

/// Maximum time to drain queued Cold Tier writes during clean resident shutdown.
const COLD_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum safetensors header bytes folded into the fast checkpoint fingerprint.
const MAX_SAFETENSORS_HEADER_BYTES: usize = 1024 * 1024;

/// Leading tensor payload sample bytes folded into the fast checkpoint fingerprint.
const MAX_SHARD_SAMPLE_BYTES: usize = 4096;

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

fn hy4_layout_tag(
    hy4_cfg: &Hy4Config,
    page_size: usize,
    is_gguf: bool,
    vision_enabled: bool,
) -> String {
    let tc = &hy4_cfg.text;
    let swa_layers = (0..tc.num_hidden_layers)
        .filter(|&l| tc.is_swa_layer(l))
        .count();
    let dsa_layers = tc.num_hidden_layers.saturating_sub(swa_layers);
    let base = format!(
        "kv=fp16-mla/ckpt=v1/layers={}/swa={}/dsa={}/win={}/kvlora={}/qkrope={}/idx={}/page={}",
        tc.num_hidden_layers,
        swa_layers,
        dsa_layers,
        tc.sliding_window,
        tc.kv_lora_rank,
        tc.qk_rope_head_dim,
        u8::from(tc.use_dsa && tc.use_compressed_indexer),
        page_size.max(1),
    );
    if is_gguf {
        format!(
            "{base}/fmt=gguf/vision={}",
            if vision_enabled { "on" } else { "off" }
        )
    } else {
        base
    }
}

/// Derive a deterministic weight identity without scanning multi-gigabyte shards.
fn derive_hy4_weights_key(directory: &Path, weight_identity: Option<String>) -> String {
    if let Some(id) = weight_identity.filter(|s| !s.is_empty()) {
        return id;
    }
    let mut states = [Crc32c::new(), Crc32c::new(), Crc32c::new(), Crc32c::new()];
    for (idx, state) in states.iter_mut().enumerate() {
        state.update(&[b'h', b'y', b'4', b'w', idx as u8]);
    }
    let feed = |states: &mut [Crc32c; 4], bytes: &[u8]| {
        let len_le = (bytes.len() as u64).to_le_bytes();
        for state in states.iter_mut() {
            state.update(&len_le);
            state.update(bytes);
        }
    };

    if let Ok(cfg_bytes) = std::fs::read(directory.join(CONFIG_FILE)) {
        feed(&mut states, &cfg_bytes);
    }
    if let Ok(eng_bytes) = std::fs::read(directory.join("engram-store.json")) {
        feed(&mut states, &eng_bytes);
    }
    if let Ok(entries) = std::fs::read_dir(directory) {
        let mut shard_names: Vec<String> = entries
            .flatten()
            .filter_map(|e| {
                let path = e.path();
                if path.extension().and_then(|x| x.to_str()) == Some("safetensors") {
                    e.file_name().to_str().map(str::to_owned)
                } else {
                    None
                }
            })
            .collect();
        shard_names.sort();
        for (shard_idx, name) in shard_names.iter().enumerate() {
            feed(&mut states, name.as_bytes());
            let path = directory.join(name);
            if let Ok(mut file) = File::open(&path) {
                let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
                feed(&mut states, &file_len.to_le_bytes());
                let mut len_buf = [0u8; 8];
                if file.read_exact(&mut len_buf).is_ok() {
                    feed(&mut states, &len_buf);
                    let header_len = usize::try_from(u64::from_le_bytes(len_buf))
                        .unwrap_or(MAX_SAFETENSORS_HEADER_BYTES)
                        .min(MAX_SAFETENSORS_HEADER_BYTES);
                    let mut header = vec![0u8; header_len];
                    let n = file.read(&mut header).unwrap_or(0);
                    feed(&mut states, &header[..n]);
                    if shard_idx == 0 {
                        let mut sample = [0u8; MAX_SHARD_SAMPLE_BYTES];
                        let sn = file.read(&mut sample).unwrap_or(0);
                        feed(&mut states, &sample[..sn]);
                    }
                }
            }
        }
    }

    let mut hex = String::with_capacity(40);
    hex.push_str("hy4fast-");
    for state in states {
        for byte in state.finish().to_le_bytes() {
            let _ = write!(hex, "{byte:02x}");
        }
    }
    hex
}

trait PrefixCheckpointBytes: Sized {
    fn byte_len(&self) -> usize;

    fn checkpoint_pos(&self) -> Option<usize> {
        None
    }

    fn matches_tokens(&self, _tokens: &[u32]) -> bool {
        true
    }

    fn to_cold_bytes(&self) -> Option<Vec<u8>> {
        None
    }

    fn from_cold_bytes(_bytes: &[u8]) -> Result<Self, String> {
        Err("checkpoint binary codec is not implemented for this type".to_string())
    }
}

impl PrefixCheckpointBytes for Hy4Checkpoint {
    fn byte_len(&self) -> usize {
        Hy4Checkpoint::byte_len(self)
    }

    fn checkpoint_pos(&self) -> Option<usize> {
        Some(Hy4Checkpoint::pos(self))
    }

    fn matches_tokens(&self, tokens: &[u32]) -> bool {
        self.token_history().len() == tokens.len()
            && self
                .token_history()
                .iter()
                .zip(tokens.iter())
                .all(|(&saved, &tok)| saved == tok as i32)
    }

    fn to_cold_bytes(&self) -> Option<Vec<u8>> {
        Some(self.to_bytes())
    }

    fn from_cold_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::from_bytes(bytes).map_err(|err| err.to_string())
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

#[derive(Debug)]
enum Hy4PrefixOpenError {
    InvalidConfig(String),
    Cold(ColdError),
}

impl fmt::Display for Hy4PrefixOpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(reason) => f.write_str(reason),
            Self::Cold(err) => write!(f, "the cold tier refused an operation: {err}"),
        }
    }
}

impl std::error::Error for Hy4PrefixOpenError {}

struct OutstandingColdAdopt {
    request_id: u64,
    tokens: Vec<u32>,
}

struct Hy4ColdState {
    tier: ColdTier,
    outstanding_adopt: Option<OutstandingColdAdopt>,
    ready_restore: Option<ColdRestore>,
    in_flight_writes: HashMap<u64, ColdCheckpointFingerprint>,
    persisted: HashSet<ColdCheckpointFingerprint>,
}

fn chunk_checkpoint_into_pages(bytes: Vec<u8>, page_count: usize) -> Vec<PageRef> {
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

struct CachedHy4PrefixEntry<C = Hy4Checkpoint> {
    namespace_hash: u64,
    tokens: Vec<u32>,
    checkpoint: Arc<C>,
    last_used_at: Instant,
}

/// Bounded LRU host-RAM [`Hy4Checkpoint`] prefix cache with TTL expiry,
/// macOS VM memory-pressure shedding, and optional `ColdTier` SSD backing.
struct Hy4PrefixCache<C = Hy4Checkpoint> {
    page_size: usize,
    hot_budget_bytes: usize,
    session_admission_bytes: usize,
    ttl: Duration,
    namespace: Namespace,
    namespace_hash: u64,
    live_bytes: usize,
    entries: VecDeque<CachedHy4PrefixEntry<C>>,
    cold: Option<Hy4ColdState>,
}

impl<C> Hy4PrefixCache<C> {
    fn cold_root(&self) -> Option<&Path> {
        self.cold.as_ref().and_then(|state| state.tier.root())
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
                    if state
                        .outstanding_adopt
                        .as_ref()
                        .is_some_and(|pending| pending.request_id == request)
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
        let Some(mut state) = self.cold.take() else {
            return;
        };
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
}

impl<C> Drop for Hy4PrefixCache<C> {
    fn drop(&mut self) {
        self.shutdown_cold();
    }
}

impl<C: PrefixCheckpointBytes> Hy4PrefixCache<C> {
    #[cfg(test)]
    fn new(cfg: &PrefixCacheConfig, model_key: &str, weights_key: &str) -> Self {
        Self::open(
            cfg,
            model_key,
            weights_key,
            "kv=fp16-mla/ckpt=v1/layers=40",
            None,
        )
        .expect("valid test prefix cache config")
    }

    fn open(
        cfg: &PrefixCacheConfig,
        model_key: &str,
        weights_key: &str,
        layout_key: &str,
        uma_safe_cap_bytes: Option<usize>,
    ) -> Result<Self, Hy4PrefixOpenError> {
        if cfg.salt.is_empty() {
            return Err(Hy4PrefixOpenError::InvalidConfig(
                "the namespace salt must not be empty".to_string(),
            ));
        }
        if let Some(dir) = &cfg.cold_dir {
            if dir.as_os_str().is_empty() {
                return Err(Hy4PrefixOpenError::InvalidConfig(
                    "the cold tier directory must not be empty".to_string(),
                ));
            }
        }
        if cfg.cold_disk_quota == Some(0) {
            return Err(Hy4PrefixOpenError::InvalidConfig(
                "the cold tier disk quota must be at least 1 byte".to_string(),
            ));
        }
        if cfg.cold_dir.is_none() && cfg.cold_disk_quota.is_some() {
            return Err(Hy4PrefixOpenError::InvalidConfig(
                "cold_disk_quota requires cold_dir to be set".to_string(),
            ));
        }

        let page_size = cfg.page_size.max(1);
        let hot_budget_bytes = resolve_hy4_prefix_budget_bytes(cfg, uma_safe_cap_bytes);
        let session_admission_bytes =
            usize::try_from(cfg.admission_session_bytes).unwrap_or(usize::MAX);
        let namespace = Namespace::new(model_key, weights_key, layout_key).with_salt(&cfg.salt);
        let namespace_hash = stable_hash64(&cfg.salt, model_key, weights_key, layout_key);

        let cold = match &cfg.cold_dir {
            None => None,
            Some(base_root) => {
                let scoped_root = base_root.join(NamespaceDigest::of(&namespace).as_hex());
                let disk_quota = cfg
                    .cold_disk_quota
                    .unwrap_or(PrefixCacheConfig::DEFAULT_COLD_DISK_QUOTA);
                let cold_cfg = ColdConfig::builder()
                    .persistent_restore()
                    .root(scoped_root)
                    .disk_quota(disk_quota)
                    .queue_bytes(disk_quota.max(DEFAULT_QUEUE_BYTES))
                    .page_size(page_size)
                    .grid(page_size)
                    .write_delay_ms(0)
                    .file_prepare(metal::io::configure_cold_file_nocache)
                    .build()
                    .map_err(|err| Hy4PrefixOpenError::InvalidConfig(err.to_string()))?;
                let tier = ColdTier::open(cold_cfg).map_err(Hy4PrefixOpenError::Cold)?;
                crate::prefix_cache::write_cold_scope_metadata(tier.config().root(), model_key);
                Some(Hy4ColdState {
                    tier,
                    outstanding_adopt: None,
                    ready_restore: None,
                    in_flight_writes: HashMap::new(),
                    persisted: HashSet::new(),
                })
            }
        };

        Ok(Self {
            page_size,
            hot_budget_bytes,
            session_admission_bytes,
            ttl: Duration::from_millis(cfg.ttl_ms.max(1)),
            namespace,
            namespace_hash,
            live_bytes: 0,
            entries: VecDeque::new(),
            cold,
        })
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

    fn decode_and_promote_cold(
        &mut self,
        ready: ColdRestore,
        expected_record_ns: &Namespace,
        query_tokens: &[u32],
        min_useful_depth: usize,
        now: Instant,
    ) -> Option<(usize, Arc<C>)> {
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
        let decoded = match C::from_cold_bytes(&raw) {
            Ok(ckpt) => ckpt,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = hy4_flash::MODEL_TYPE,
                    "ignoring corrupt cold checkpoint at depth {matched_depth}: {err}"
                );
                return None;
            }
        };
        if let Some(ckpt_pos) = decoded.checkpoint_pos() {
            if ckpt_pos != matched_depth {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = hy4_flash::MODEL_TYPE,
                    "ignoring cold checkpoint whose pos ({ckpt_pos}) disagrees with matched depth ({matched_depth})"
                );
                return None;
            }
        }
        if !decoded.matches_tokens(ready.tokens()) {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = hy4_flash::MODEL_TYPE,
                "ignoring cold checkpoint whose token_history disagrees with matched prefix at depth {matched_depth}"
            );
            return None;
        }
        let ckpt_arc = Arc::new(decoded);
        let _ = self.insert_hot_only(ready.tokens().to_vec(), Arc::clone(&ckpt_arc), now);
        Some((matched_depth, ckpt_arc))
    }

    fn adopt_from_cold(
        &mut self,
        query_tokens: &[u32],
        min_useful_depth: usize,
        now: Instant,
    ) -> Option<(usize, Arc<C>)> {
        let cold_ns = cold_record_namespace(
            &self.namespace,
            query_tokens,
            cache::cold::MIN_RESTORE_TOKENS,
        );
        let query_len = (query_tokens.len() / self.page_size) * self.page_size;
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

        if let Some(ready) = self
            .cold
            .as_mut()
            .and_then(|state| state.ready_restore.take())
        {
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
                .is_none_or(|state| state.outstanding_adopt.is_none())
        {
            return None;
        }

        let timeout = suggested.unwrap_or(cache::cold::MIN_ADOPT_TIMEOUT);
        let deadline = Instant::now() + timeout;

        let mut issued_for_current = self
            .cold
            .as_ref()
            .and_then(|s| s.outstanding_adopt.as_ref())
            .is_some_and(|pending| pending.tokens == query_tokens);

        let enqueue_for_query = |this: &mut Self| -> bool {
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
                            model = hy4_flash::MODEL_TYPE,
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
            if suggested.is_none() || !enqueue_for_query(self) {
                return None;
            }
            issued_for_current = true;
        }

        loop {
            self.poll_cold(cold_unix_ms());
            if let Some(ready) = self
                .cold
                .as_mut()
                .and_then(|state| state.ready_restore.take())
            {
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
                if Instant::now() >= deadline || !enqueue_for_query(self) {
                    return None;
                }
                issued_for_current = true;
            }

            let still_waiting = self
                .cold
                .as_ref()
                .is_some_and(|state| state.outstanding_adopt.is_some());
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

    /// Match the longest valid cached prefix strictly shorter than `prompt_tokens.len()`.
    fn match_longest(&mut self, prompt_tokens: &[u32]) -> Option<(usize, Arc<C>)> {
        self.poll_cold(cold_unix_ms());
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

        if let Some(min_cold_tokens) = self
            .cold
            .as_ref()
            .map(|state| state.tier.config().min_tokens())
        {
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

    fn insert_hot_only(
        &mut self,
        prefix_tokens: Vec<u32>,
        checkpoint: Arc<C>,
        now: Instant,
    ) -> bool {
        let bytes = checkpoint.byte_len();
        if prefix_tokens.is_empty()
            || bytes == 0
            || bytes > self.hot_budget_bytes
            || bytes > self.session_admission_bytes
        {
            return false;
        }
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

    fn persist_to_cold_async(&mut self, prefix_tokens: &[u32], checkpoint: &C) {
        if self.cold.is_none() {
            return;
        }
        let now_ms = cold_unix_ms();
        self.poll_cold(now_ms);
        let min_tokens = match self.cold.as_ref() {
            Some(state) => state.tier.config().min_tokens(),
            None => return,
        };
        if prefix_tokens.len() < min_tokens || !prefix_tokens.len().is_multiple_of(self.page_size) {
            return;
        }
        let record_ns = cold_record_namespace(
            &self.namespace,
            prefix_tokens,
            cache::cold::MIN_RESTORE_TOKENS,
        );
        let fingerprint = ColdCheckpointFingerprint::of(&record_ns, prefix_tokens);
        if let Some(state) = self.cold.as_mut() {
            if state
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
            if prefix_tokens
                .len()
                .checked_add(1)
                .is_some_and(|min_depth| state.tier.has_record_at_or_deeper(&record_ns, min_depth))
            {
                return;
            }
        }
        let Some(encoded) = checkpoint.to_cold_bytes() else {
            return;
        };
        let page_count = prefix_tokens.len() / self.page_size;
        let pages = chunk_checkpoint_into_pages(encoded, page_count);
        let demand = RestorePoint::disk_demand_of(&record_ns, prefix_tokens.len(), &pages, None);

        let mut hot_depths: HashMap<NamespaceDigest, usize> = HashMap::new();
        for entry in &self.entries {
            if entry.tokens.len() < min_tokens {
                continue;
            }
            let entry_ns = cold_record_namespace(
                &self.namespace,
                &entry.tokens,
                cache::cold::MIN_RESTORE_TOKENS,
            );
            let digest = NamespaceDigest::of(&entry_ns);
            hot_depths
                .entry(digest)
                .and_modify(|max_depth| *max_depth = (*max_depth).max(entry.tokens.len()))
                .or_insert(entry.tokens.len());
        }

        let submit_res = (|| -> Result<(), ColdError> {
            let state = self.cold.as_mut().ok_or(ColdError::Disabled)?;
            let reservation = state.tier.reserve_evicting_with_policy(
                demand,
                EvictionPolicy {
                    prefer_namespace: Some(&record_ns),
                    hot_depths: Some(&hot_depths),
                    allow_cold_only_eviction: false,
                },
            )?;
            let point = RestorePoint::new(
                &record_ns,
                prefix_tokens,
                &pages,
                None,
                self.page_size,
                self.page_size,
            )?;
            let request = state.tier.submit(point, reservation, now_ms)?;
            state.in_flight_writes.insert(request, fingerprint);
            Ok(())
        })();

        if let Err(err) = submit_res {
            if !cold_refusal_is_ordinary(&err) {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = hy4_flash::MODEL_TYPE,
                    "cold tier declined prefix: {err}"
                );
            }
            return;
        }
        self.poll_cold(now_ms);
    }

    fn insert(&mut self, prefix_tokens: Vec<u32>, checkpoint: Arc<C>) -> bool {
        let now = Instant::now();
        if !self.insert_hot_only(prefix_tokens.clone(), Arc::clone(&checkpoint), now) {
            return false;
        }
        self.persist_to_cold_async(&prefix_tokens, &checkpoint);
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

#[cfg(test)]
mod hy4_prefix_cache_cold_dedup_tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct ColdCodecFakeCkpt {
        tokens: Vec<u32>,
        tag: u8,
    }

    impl PrefixCheckpointBytes for ColdCodecFakeCkpt {
        fn byte_len(&self) -> usize {
            16 + self.tokens.len() * 4
        }

        fn checkpoint_pos(&self) -> Option<usize> {
            Some(self.tokens.len())
        }

        fn matches_tokens(&self, tokens: &[u32]) -> bool {
            self.tokens == tokens
        }

        fn to_cold_bytes(&self) -> Option<Vec<u8>> {
            let mut out = Vec::with_capacity(5 + self.tokens.len() * 4);
            out.push(self.tag);
            out.extend_from_slice(&(self.tokens.len() as u32).to_le_bytes());
            for &tok in &self.tokens {
                out.extend_from_slice(&tok.to_le_bytes());
            }
            Some(out)
        }

        fn from_cold_bytes(bytes: &[u8]) -> Result<Self, String> {
            if bytes.len() < 5 {
                return Err("short".to_string());
            }
            let tag = bytes[0];
            let len = u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as usize;
            if bytes.len() != 5 + len * 4 {
                return Err("len mismatch".to_string());
            }
            let mut tokens = Vec::with_capacity(len);
            for &chunk in bytes[5..].as_chunks::<4>().0 {
                tokens.push(u32::from_le_bytes(chunk));
            }
            Ok(Self { tokens, tag })
        }
    }

    #[test]
    fn hy4_prefix_cache_persist_dedupes_and_heals_across_events() {
        let dir = std::env::temp_dir().join(format!(
            "genie-hy4-cold-dedup-{}-{}",
            std::process::id(),
            cold_unix_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 4 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 8 * 1024 * 1024,
            admission_session_bytes: 8 * 1024 * 1024,
            salt: "hy4-dedup".to_string(),
            cold_dir: Some(dir.clone()),
            cold_disk_quota: Some(16 * 1024 * 1024),
        };
        let mut cache: Hy4PrefixCache<ColdCodecFakeCkpt> =
            Hy4PrefixCache::open(&cfg, "hy4_flash/2", "w1", "layout", None).expect("open");

        let tokens_a: Vec<u32> = (0..2048).collect();
        let ckpt_a = Arc::new(ColdCodecFakeCkpt {
            tokens: tokens_a.clone(),
            tag: 1,
        });

        // Back-to-back inserts of identical prefix must persist once.
        assert!(cache.insert(tokens_a.clone(), Arc::clone(&ckpt_a)));
        assert!(cache.insert(tokens_a.clone(), Arc::clone(&ckpt_a)));
        for _ in 0..400 {
            cache.poll_cold(cold_unix_ms());
            if cache
                .cold
                .as_ref()
                .is_some_and(|s| s.tier.counters().persisted > 0 && s.tier.pending_entries() == 0)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            cache.cold.as_ref().unwrap().tier.counters().persisted,
            1,
            "in-flight and persisted fingerprints must deduplicate identical writes"
        );
        assert!(cache.insert(tokens_a.clone(), Arc::clone(&ckpt_a)));
        for _ in 0..20 {
            cache.poll_cold(cold_unix_ms());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(cache.cold.as_ref().unwrap().tier.counters().persisted, 1);

        // Sibling branch sharing first 2048 tokens at depth 2064 (and another sibling
        // at the same depth 2064) must NOT be suppressed.
        let branch_1: Vec<u32> = (0..2064).collect();
        let mut branch_2 = branch_1.clone();
        branch_2[2050] = 99_999;
        assert!(cache.insert(
            branch_1.clone(),
            Arc::new(ColdCodecFakeCkpt {
                tokens: branch_1,
                tag: 2
            })
        ));
        assert!(cache.insert(
            branch_2.clone(),
            Arc::new(ColdCodecFakeCkpt {
                tokens: branch_2,
                tag: 3
            })
        ));
        for _ in 0..400 {
            cache.poll_cold(cold_unix_ms());
            if cache
                .cold
                .as_ref()
                .is_some_and(|s| s.tier.counters().persisted >= 3 && s.tier.pending_entries() == 0)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold.as_ref().unwrap().tier.counters().persisted, 3);

        // Advancing past cold expiry clears `persisted` so `tokens_a` can persist again.
        let future_ms = cold_unix_ms() + cache::cold::NAMESPACE_EXPIRY_MS + 10_000;
        for _ in 0..400 {
            cache.poll_cold(future_ms);
            if cache
                .cold
                .as_ref()
                .is_some_and(|s| s.tier.counters().expired >= 2)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(cache.insert(tokens_a, ckpt_a));
        for _ in 0..400 {
            cache.poll_cold(future_ms + 1);
            if cache
                .cold
                .as_ref()
                .is_some_and(|s| s.tier.counters().persisted >= 4)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold.as_ref().unwrap().tier.counters().persisted, 4);
        drop(cache);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hy4_prefix_cache_hot_insert_protects_cold_only_record_and_depth_monotonicity() {
        let dir = std::env::temp_dir().join(format!(
            "genie-hy4-cold-protect-{}-{}",
            std::process::id(),
            cold_unix_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let tokens_b: Vec<u32> = (50_000..52_048).collect();
        let tokens_a: Vec<u32> = (10_000..12_048).collect();
        let ckpt_b = Arc::new(ColdCodecFakeCkpt {
            tokens: tokens_b.clone(),
            tag: 1,
        });
        let ckpt_a = Arc::new(ColdCodecFakeCkpt {
            tokens: tokens_a.clone(),
            tag: 2,
        });

        // Compute exact disk demand for one checkpoint and size SSD quota for
        // one full record (not two), and hot RAM for one checkpoint (not two).
        let base_ns = Namespace::new("hy4_flash/2", "w1", "layout").with_salt("hy4-protect");
        let ns_b = cold_record_namespace(&base_ns, &tokens_b, cache::cold::MIN_RESTORE_TOKENS);
        let encoded_b = ckpt_b.to_cold_bytes().expect("encode b");
        let pages_b = chunk_checkpoint_into_pages(encoded_b, tokens_b.len() / 16);
        let one_demand = RestorePoint::disk_demand_of(&ns_b, tokens_b.len(), &pages_b, None);
        let one_hot = ckpt_b.byte_len() as u64;

        let cfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: one_hot,
            ttl_ms: 60_000,
            admission_total_bytes: one_hot * 4,
            admission_session_bytes: one_hot * 4,
            salt: "hy4-protect".to_string(),
            cold_dir: Some(dir.clone()),
            cold_disk_quota: Some(one_demand + one_demand / 2),
        };
        let mut cache: Hy4PrefixCache<ColdCodecFakeCkpt> =
            Hy4PrefixCache::open(&cfg, "hy4_flash/2", "w1", "layout", None).expect("open");

        // 1. Insert Session B -> resident in RAM and persisted to SSD.
        assert!(cache.insert(tokens_b.clone(), Arc::clone(&ckpt_b)));
        for _ in 0..400 {
            cache.poll_cold(cold_unix_ms());
            if cache
                .cold
                .as_ref()
                .is_some_and(|s| s.tier.counters().persisted >= 1 && s.tier.pending_entries() == 0)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold.as_ref().unwrap().tier.counters().persisted, 1);

        // 2. Insert Session A -> evicts Session B from hot RAM (so B is now cold-only!),
        //    then calls `persist_to_cold_async` while A is hot-resident -> MUST NOT evict
        //    cold-only Session B from SSD!
        assert!(cache.insert(tokens_a, Arc::clone(&ckpt_a)));
        for _ in 0..20 {
            cache.poll_cold(cold_unix_ms());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            cache.cold.as_ref().unwrap().tier.counters().evicted,
            0,
            "hot-resident Session A must not evict cold-only Session B from SSD"
        );
        assert!(
            cache
                .cold
                .as_ref()
                .unwrap()
                .tier
                .contains_record(&ns_b, 2048),
            "cold-only Session B must remain intact on SSD"
        );

        drop(cache);
        let _ = std::fs::remove_dir_all(&dir);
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
    tokenizer: &Hy4ResidentTokenizer,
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
    tokenizer: Hy4ResidentTokenizer,
    template: Option<Hy4ChatTemplate>,
    model: Hy4FlashModel,
    vision_config: Option<Hy4VisionConfig>,
    vision_special: Hy4VisionSpecialTokens,
    spec_rt: Option<Hy4SpecRuntime>,
    free_sessions: Vec<Hy4Session>,
    free_samplers: Vec<Sampler>,
    prefix_cache: Option<Mutex<Hy4PrefixCache>>,
    expert_hotset: Option<ExpertHotsetTracker>,
    planned_uma_bytes: u64,
    memory_guard: MemoryGuard,
    eos: BTreeSet<u32>,
    mask_eos_on_ignore_eos: bool,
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
    cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<Box<dyn Resident>, EngineError> {
    let resident = load_hy4_flash_resident(directory, config, cold, pressure, options)?;
    Ok(Box::new(resident))
}

pub(crate) fn load_hy4_flash_resident(
    directory: &Path,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<Hy4FlashResident, EngineError> {
    let is_gguf = !is_hy4_flash_safetensors_dir(directory) && is_hy4_flash_gguf_path(directory);

    let mut aux_paths = config.extra_gguf_shards.clone();
    if is_gguf && !config.disable_vision {
        if let Some(mmproj) = &config.mmproj_path {
            if !aux_paths.iter().any(|p| p == mmproj) {
                aux_paths.push(mmproj.clone());
            }
        }
    }

    let (hy4_cfg, tokenizer, template, gen_cfg, gguf_weights_identity, vision_enabled_for_ns) =
        if is_gguf {
            let weights_probe = Hy4GgufWeights::open_with_auxiliary(directory, &aux_paths)
                .map_err(|err| EngineError::Model(format!("hy4_flash gguf weights: {err}")))?;
            let cfg = weights_probe.config().clone();
            let vocab_size = cfg.text.vocab_size;

            config
                .overrides
                .validate_banned("EngineConfig.overrides", vocab_size)
                .map_err(|err| EngineError::InvalidConfig(err.to_string()))?;

            let tok = GgufTokenizer::from_shard_set(weights_probe.shards())
                .map_err(|err| EngineError::Model(format!("hy4_flash gguf tokenizer: {err}")))?;
            let tpl = weights_probe
                .shards()
                .primary()
                .metadata_str("tokenizer.chat_template")
                .and_then(|src| Hy4ChatTemplate::from_jinja(src).ok())
                .or_else(|| {
                    directory
                        .is_dir()
                        .then(|| Hy4ChatTemplate::open_directory(directory).ok())
                        .flatten()
                });
            let id = weights_probe.weight_identity().to_string();
            let vision_active =
                !config.disable_vision && weights_probe.mmproj_gguf_path().is_some();
            (
                cfg,
                Hy4ResidentTokenizer::Gguf(Box::new(tok)),
                tpl,
                None,
                Some(id),
                vision_active,
            )
        } else {
            let cfg = Hy4Config::from_file(&directory.join(CONFIG_FILE))
                .map_err(|err| EngineError::Model(format!("{CONFIG_FILE}: {err}")))?;
            let vocab_size = cfg.text.vocab_size;

            config
                .overrides
                .validate_banned("EngineConfig.overrides", vocab_size)
                .map_err(|err| EngineError::InvalidConfig(err.to_string()))?;

            let tok = Hy4Tokenizer::from_file(&directory.join(TOKENIZER_FILE))
                .map_err(|err| EngineError::Model(format!("{TOKENIZER_FILE}: {err}")))?;
            let tpl = Hy4ChatTemplate::open_directory(directory).ok();

            let gen_path = directory.join(GENERATION_CONFIG_FILE);
            let gen_cfg = if gen_path.is_file() {
                Some(Hy4GenerationConfig::from_file(&gen_path).map_err(|err| {
                    EngineError::Model(format!("{GENERATION_CONFIG_FILE}: {err}"))
                })?)
            } else {
                None
            };
            let vision_active = !config.disable_vision && cfg.vision.is_some();
            (
                cfg,
                Hy4ResidentTokenizer::Hf(Box::new(tok)),
                tpl,
                gen_cfg,
                None,
                vision_active,
            )
        };
    let vocab_size = hy4_cfg.text.vocab_size;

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
            presence_penalty: g.presence_penalty,
            frequency_penalty: g.frequency_penalty,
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
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 0,
            ttl_ms: 300_000,
            admission_total_bytes: (MAX_HY4_PREFIX_CACHE_BYTES as u64) * 2,
            admission_session_bytes: MAX_HY4_PREFIX_CACHE_BYTES as u64,
            salt: "hy4_flash".to_string(),
            cold_dir: Some(cold_cfg.root),
            cold_disk_quota: Some(cold_cfg.disk_quota),
        }),
        (None, None) => None,
    };

    let model_key = format!("hy4_flash/{}", hy4_cfg.text.num_hidden_layers);
    let weights_key = if let Some(id) = gguf_weights_identity {
        id
    } else {
        derive_hy4_weights_key(directory, None)
    };
    let moe_layer_count = hy4_cfg
        .text
        .mlp_layer_types
        .iter()
        .filter(|t| t.as_str() == "sparse")
        .count();
    let startup_hotset = if !matches!(
        options.expert_residency,
        ExpertResidencyPolicy::ForceResident
    ) {
        effective_prefix_cfg.as_ref().and_then(|pcfg| {
            let base_root = pcfg.cold_dir.as_deref()?;
            let layout_tag =
                hy4_layout_tag(&hy4_cfg, pcfg.page_size, is_gguf, vision_enabled_for_ns);
            let ns = Namespace::new(&model_key, &weights_key, &layout_tag).with_salt(&pcfg.salt);
            let scoped_root = base_root.join(NamespaceDigest::of(&ns).as_hex());
            load_startup_hotset_profile(
                options.expert_residency,
                Some(base_root),
                std::slice::from_ref(&scoped_root),
                &weights_key,
                moe_layer_count,
                hy4_cfg.text.n_routed_experts,
                hy4_cfg.text.num_experts_per_tok,
            )
        })
    } else {
        None
    };

    let max_lanes = config
        .max_concurrency
        .clamp(1, metal::nn::loop_ops::MAX_MOE_INDIRECT_GEMV_TOKENS);
    let extra_kernels = hy4_device_kernels();
    let open_opts = Hy4OpenOptions::new()
        .with_max_context_tokens(config.context)
        .with_max_batch_tokens(PREFILL_COLD_BLOCK_ROWS.min(config.context.max(16)))
        .with_max_lanes(max_lanes)
        .with_extra_kernels(&extra_kernels)
        .with_compute_identity(false)
        .with_residency_policy(options.expert_residency)
        .with_auto_expert_pool_cap_bytes(options.auto_expert_pool_cap_bytes)
        .with_hotset_profile(startup_hotset.as_ref())
        .with_disable_async_schedule(options.disable_async_schedule);

    let (mut model, weight_identity) = if is_gguf {
        let model =
            Hy4FlashModel::load_gguf(directory, &aux_paths, open_opts).map_err(
                |err| match err {
                    Hy4ModelError::Gpu(g) => EngineError::Device(g.to_string()),
                    other => EngineError::Model(other.to_string()),
                },
            )?;
        let id = model.weight_identity().map(str::to_owned);
        (model, id)
    } else {
        // `Hy4PrefixCache` is strictly process-local and owned 1:1 by this resident
        // model instance; skipping a second 85 GiB full-shard SHA-256 pass avoids
        // ~100s of redundant I/O and prevents polluting UMA page cache at startup.
        Hy4FlashModel::open_with_options(directory, open_opts).map_err(|err| match err {
            Hy4ModelError::Gpu(g) => EngineError::Device(g.to_string()),
            other => EngineError::Model(other.to_string()),
        })?
    };

    let mut initial_session = model
        .new_session()
        .map_err(|err| EngineError::Device(err.to_string()))?;
    let initial_sampler = Sampler::new(model.device(), vocab_size)
        .map_err(|err| EngineError::Device(err.to_string()))?;

    // Speculative drafter discovery + UMA memory gate (`DFly2` SafeTensors or `DFly2.1` GGUF).
    let (spec_rt, speculative_summary) = init_hy4_dfly2_runtime(
        directory,
        is_gguf,
        &aux_paths,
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

    let weights_key = if let Some(id) = weight_identity.filter(|s| !s.is_empty()) {
        id
    } else {
        weights_key
    };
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
    let prefix_cache = match &effective_prefix_cfg {
        Some(pcfg) => {
            let layout_tag =
                hy4_layout_tag(&hy4_cfg, pcfg.page_size, is_gguf, vision_enabled_for_ns);
            let cache = match Hy4PrefixCache::open(
                pcfg,
                &model_key,
                &weights_key,
                &layout_tag,
                Some(uma_safe_cap),
            ) {
                Ok(cache) => cache,
                Err(Hy4PrefixOpenError::Cold(cold_err))
                    if options.cold_dir_optional && pcfg.cold_dir.is_some() =>
                {
                    if let Some(dir) = &pcfg.cold_dir {
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = hy4_flash::MODEL_TYPE,
                            "default cold prefix cache '{}' unavailable ({cold_err}); continuing with hot tier only",
                            dir.display()
                        );
                    }
                    let mut fallback = pcfg.clone();
                    fallback.cold_dir = None;
                    fallback.cold_disk_quota = None;
                    Hy4PrefixCache::open(
                        &fallback,
                        &model_key,
                        &weights_key,
                        &layout_tag,
                        Some(uma_safe_cap),
                    )
                    .map_err(|err| EngineError::InvalidConfig(err.to_string()))?
                }
                Err(Hy4PrefixOpenError::Cold(cold_err)) => {
                    return Err(EngineError::Model(format!(
                        "the cold tier refused an operation: {cold_err}"
                    )));
                }
                Err(Hy4PrefixOpenError::InvalidConfig(msg)) => {
                    return Err(EngineError::InvalidConfig(msg));
                }
            };
            Some(Mutex::new(cache))
        }
        None => None,
    };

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

    let cold_root = prefix_cache.as_ref().and_then(|mtx| {
        mtx.lock()
            .unwrap_or_else(|p| p.into_inner())
            .cold_root()
            .map(Path::to_path_buf)
    });
    let expert_hotset = init_hotset_tracker_and_prewarm(
        hy4_flash::MODEL_TYPE,
        model.is_expert_streamed(),
        options.expert_residency,
        cold_root.as_deref(),
        &weights_key,
        model
            .expert_hotset_geometry()
            .map(|(l, e)| (l, e, hy4_cfg.text.num_experts_per_tok)),
        startup_hotset.as_ref(),
        |profile| model.prewarm_expert_hotset(profile),
    );
    let dfly_bytes = spec_rt
        .as_ref()
        .map_or(0u64, |rt| rt.drafter.resident_weight_bytes() as u64);
    let hot_prefix_budget = effective_prefix_cfg.as_ref().map_or(0u64, |pcfg| {
        resolve_hy4_prefix_budget_bytes(pcfg, Some(uma_safe_cap)) as u64
    });
    let planned_uma_bytes = (resident_bytes as u64)
        .saturating_add(dfly_bytes)
        .saturating_add(hot_prefix_budget);

    let cold_tier_summary = cold_root.as_ref().map(|p| p.display().to_string());
    let prefix_cache_summary = match &effective_prefix_cfg {
        Some(pcfg) => crate::startup_log::PrefixCacheSummary::On {
            page_size: pcfg.page_size,
            hot_budget_bytes: resolve_hy4_prefix_budget_bytes(pcfg, Some(uma_safe_cap)) as u64,
            cold_tier: cold_tier_summary,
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
        ple: None,
        speculative: speculative_summary,
        prefix_cache: prefix_cache_summary,
    }
    .emit();

    let vision_special = Hy4VisionSpecialTokens::from_config(&hy4_cfg);
    let vision_config = if config.disable_vision {
        None
    } else {
        hy4_cfg.vision.clone()
    };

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
        expert_hotset,
        planned_uma_bytes,
        memory_guard: MemoryGuard::new(pressure),
        eos,
        mask_eos_on_ignore_eos: options.mask_eos_on_ignore_eos,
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
    is_gguf: bool,
    auxiliary_paths: &[PathBuf],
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

    let (explicit_drafter, fail_open, min_proposals, max_proposals_override, confidence_override) =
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
                    Some(scfg.drafter.as_path()),
                    scfg.fail_open,
                    scfg.min_proposals.max(1),
                    scfg.max_proposals,
                    scfg.confidence_threshold,
                )
            }
            None => (None, true, 1, None, None),
        };

    enum ResolvedDflySource {
        SafeTensorsDir {
            dir: PathBuf,
            estimated_bytes: usize,
        },
        GgufFile {
            path: PathBuf,
            estimated_bytes: usize,
        },
    }

    let resolved_source = if is_gguf {
        let discovery = match explicit_drafter {
            Some(path) if path.is_file() => {
                // Validate an explicit GGUF drafter file directly via `discover_dfly2_gguf`
                // passing it as the sole auxiliary candidate, or reject non-dfly files fail-closed.
                let is_gguf_ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
                if !is_gguf_ext {
                    Dfly2GgufDiscovery::Invalid {
                        path: path.to_path_buf(),
                        reason: "expected a DFly2.1 GGUF file for hy_v4_flash GGUF target"
                            .to_string(),
                    }
                } else {
                    match blocks::gguf::inspect_dfly_gguf(path) {
                        Ok(meta) => match blocks::gguf::GgufFile::open(path) {
                            Ok(file) => {
                                match hy4_flash::Dfly2Config::from_dfly_metadata(&meta, &file)
                                    .and_then(|cfg| {
                                        cfg.validate_against_target(hy4_cfg).map(|()| cfg)
                                    }) {
                                    Ok(cfg) => Dfly2GgufDiscovery::Found {
                                        path: path.to_path_buf(),
                                        meta,
                                        config: Box::new(cfg),
                                    },
                                    Err(err) => Dfly2GgufDiscovery::Invalid {
                                        path: path.to_path_buf(),
                                        reason: err.to_string(),
                                    },
                                }
                            }
                            Err(err) => Dfly2GgufDiscovery::Invalid {
                                path: path.to_path_buf(),
                                reason: err.to_string(),
                            },
                        },
                        Err(err) => Dfly2GgufDiscovery::Invalid {
                            path: path.to_path_buf(),
                            reason: err.to_string(),
                        },
                    }
                }
            }
            Some(dir) => discover_dfly2_gguf(dir, &[], hy4_cfg),
            None => discover_dfly2_gguf(directory, auxiliary_paths, hy4_cfg),
        };
        match discovery {
            Dfly2GgufDiscovery::Found { path, .. } => {
                let estimated_bytes = std::fs::metadata(&path)
                    .map(|m| usize::try_from(m.len()).unwrap_or(usize::MAX))
                    .unwrap_or(0);
                ResolvedDflySource::GgufFile {
                    path,
                    estimated_bytes,
                }
            }
            Dfly2GgufDiscovery::Absent => {
                if !fail_open {
                    let display = explicit_drafter.unwrap_or(directory).display();
                    return Err(EngineError::InvalidConfig(format!(
                        "speculative drafter {display} is not a valid Hy4-flash DFly2.1 GGUF checkpoint (pass dfly-Hy4.1-flash-*.gguf or --no-speculative)"
                    )));
                }
                return Ok((
                    None,
                    crate::startup_log::SpeculativeSummary::Off {
                        reason: "no drafter".to_string(),
                    },
                ));
            }
            Dfly2GgufDiscovery::Invalid { path, reason } => {
                if !fail_open {
                    return Err(EngineError::Model(format!(
                        "invalid Hy4-flash DFly2.1 GGUF drafter {}: {reason}",
                        path.display()
                    )));
                }
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = hy4_flash::MODEL_TYPE,
                    "ignoring invalid DFly2.1 GGUF drafter '{}' ({reason}); continuing without speculative decoding",
                    path.display()
                );
                return Ok((
                    None,
                    crate::startup_log::SpeculativeSummary::Off {
                        reason: format!("fail-open ({reason})"),
                    },
                ));
            }
        }
    } else {
        let probe_root = explicit_drafter.unwrap_or(directory);
        match discover_dfly2_dir(probe_root) {
            Dfly2Discovery::Found {
                dir,
                estimated_weight_bytes,
                ..
            } => ResolvedDflySource::SafeTensorsDir {
                dir,
                estimated_bytes: estimated_weight_bytes,
            },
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
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = hy4_flash::MODEL_TYPE,
                    "ignoring invalid DFly2 drafter ({reason}); continuing without speculative decoding"
                );
                return Ok((
                    None,
                    crate::startup_log::SpeculativeSummary::Off {
                        reason: format!("fail-open ({reason})"),
                    },
                ));
            }
        }
    };

    let estimated_weight_bytes = match &resolved_source {
        ResolvedDflySource::SafeTensorsDir {
            estimated_bytes, ..
        }
        | ResolvedDflySource::GgufFile {
            estimated_bytes, ..
        } => *estimated_bytes,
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
        metal::log_warn!(
            metal::log::LogDomain::Speculative,
            model = hy4_flash::MODEL_TYPE,
            "DFly2 drafter skipped: {reason}"
        );
        return Ok((None, crate::startup_log::SpeculativeSummary::Off { reason }));
    }

    let drafter_res = match &resolved_source {
        ResolvedDflySource::SafeTensorsDir { dir, .. } => {
            Dfly2Drafter::open(model.device(), dir, hy4_cfg)
        }
        ResolvedDflySource::GgufFile { path, .. } => {
            Dfly2Drafter::open_gguf(model.device(), path, model)
        }
    };
    let drafter = match drafter_res {
        Ok(d) => d,
        Err(err) => {
            if !fail_open {
                return Err(EngineError::Model(format!(
                    "failed to load DFly2 drafter: {err}"
                )));
            }
            metal::log_warn!(
                metal::log::LogDomain::Speculative,
                model = hy4_flash::MODEL_TYPE,
                "failed to load DFly2 drafter ({err}); continuing without speculative decoding"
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
    let base_label = match resolved_source {
        ResolvedDflySource::SafeTensorsDir { .. } => "dfly2",
        ResolvedDflySource::GgufFile { .. } => "dfly2.1-gguf",
    };
    let label = if decision.forced {
        format!("{base_label} (forced)")
    } else {
        base_label.to_string()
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
        job.mark_admitted();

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
        let seed = resolve_sampling_seed(job.request.seed);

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
        let mut banned_set: BTreeSet<u32> = resolved.banned_tokens.into_iter().collect();
        if self.mask_eos_on_ignore_eos && job.request.ignore_eos {
            banned_set.extend(self.eos.iter().copied());
        }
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
            metal::log_debug!(
                metal::log::LogDomain::Speculative,
                model = hy4_flash::MODEL_TYPE,
                "dfly2 stats steps={} branched={} emitted={} drafted={} accepted={} ({:.1}%) tau={:.2} avg_draft_ms={:.2} avg_verify_ms={:.2}",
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
        self.maybe_save_expert_hotset(false);
    }

    fn maybe_save_expert_hotset(&mut self, force_shutdown: bool) {
        let routed_tokens = self.model.expert_hotset_routed_tokens();
        let model = &self.model;
        maybe_save_hotset(
            &mut self.expert_hotset,
            hy4_flash::MODEL_TYPE,
            routed_tokens,
            force_shutdown,
            |digest, min_tokens| model.export_expert_hotset(digest, min_tokens),
        );
    }

    fn lane_max_spec_proposals(&self, lane: &ActiveHy4Lane, cap: usize) -> usize {
        if !lane.sampler.can_batch_rows() {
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
        let mut eos_mask_ids = [0u32; 8];
        let mut eos_mask_len = 0usize;
        if self.mask_eos_on_ignore_eos && lane.ignore_eos {
            for &id in self.eos.iter().take(eos_mask_ids.len()) {
                eos_mask_ids[eos_mask_len] = id;
                eos_mask_len += 1;
            }
        }
        let opts = Dfly2DraftOptions {
            max_verify_nodes: (max_prop + 1).clamp(2, MAX_MLA_TREE_NODES),
            enable_tree: spec_rt.enable_tree,
            shortlist_size: spec_rt.shortlist_size,
            early_cut: spec_rt.early_cut,
            eos_mask_ids,
            eos_mask_len,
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
            let tree_steps: Vec<u64> = tree.depths.iter().map(|&d| step + d as u64).collect();
            let sampler_ref = &mut lane_mut.sampler;
            self.model.forward_tree_verify_gpu(
                &mut lane_mut.session,
                &tree.tokens,
                &tree.parents,
                |enc, logits_buf| {
                    sampler_ref.encode_draw_rows_with_steps(enc, logits_buf, 0, &tree_steps)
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
                let mut eos_mask_ids = [0u32; 8];
                let mut eos_mask_len = 0usize;
                if self.mask_eos_on_ignore_eos && lane.ignore_eos {
                    for &id in self.eos.iter().take(eos_mask_ids.len()) {
                        eos_mask_ids[eos_mask_len] = id;
                        eos_mask_len += 1;
                    }
                }
                let opts = Dfly2DraftOptions {
                    max_verify_nodes: (cap + 1).clamp(2, MAX_MLA_TREE_NODES),
                    enable_tree: spec_rt.enable_tree,
                    shortlist_size: spec_rt.shortlist_size,
                    early_cut: spec_rt.early_cut,
                    eos_mask_ids,
                    eos_mask_len,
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
            let mut samplers_and_spans: Vec<(&mut Sampler, usize, Vec<u64>)> =
                Vec::with_capacity(num_lanes);
            for (li, lane) in slice.iter_mut().enumerate() {
                verify_lanes.push(Hy4VerifyLane {
                    session: &mut lane.session,
                    tokens: &trees[li].tokens,
                    parents: &trees[li].parents,
                });
                let tree_steps: Vec<u64> = trees[li]
                    .depths
                    .iter()
                    .map(|&d| lane.step + d as u64)
                    .collect();
                samplers_and_spans.push((&mut lane.sampler, row_offsets[li], tree_steps));
            }
            self.model
                .forward_multi_lane_verify_gpu(&mut verify_lanes, |enc, logits_buf| {
                    for (sampler, row_off, steps) in samplers_and_spans.iter_mut() {
                        sampler.encode_draw_rows_with_steps(enc, logits_buf, *row_off, steps)?;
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

impl Drop for Hy4FlashResident {
    fn drop(&mut self) {
        self.maybe_save_expert_hotset(true);
    }
}

impl Resident for Hy4FlashResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn planned_uma_bytes(&self) -> Option<u64> {
        Some(self.planned_uma_bytes)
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
        if let Some(cache_mtx) = &self.prefix_cache {
            let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            cache.poll_cold(cold_unix_ms());
        }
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
        self.maybe_save_expert_hotset(false);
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

    struct TempColdDir {
        path: std::path::PathBuf,
    }

    impl TempColdDir {
        fn new(tag: &str) -> Self {
            static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "genie-hy4-unit-cold-{tag}-{}-{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            Self { path }
        }
    }

    impl Drop for TempColdDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn build_synthetic_hy4_checkpoint(tokens: &[u32], seed: u8) -> Hy4Checkpoint {
        let pos = tokens.len();
        let row_bytes = 16usize; // kv_row_dim = 8 f16s
        let window_size = 8usize;
        let keep = pos.min(window_size);
        let start_pos = pos - keep;
        let swa_bytes: Vec<u8> = (0..(keep * row_bytes))
            .map(|i| seed.wrapping_add((i % 251) as u8))
            .collect();
        let dsa_kv: Vec<u8> = (0..(pos * row_bytes))
            .map(|i| seed.wrapping_mul(3).wrapping_add((i % 239) as u8))
            .collect();
        let byte_len = pos * 4 + pos * 12 + swa_bytes.len() + dsa_kv.len();

        let mut wire = Vec::new();
        wire.extend_from_slice(b"HY4CKPT\0");
        wire.extend_from_slice(&1u16.to_le_bytes());
        wire.extend_from_slice(&(byte_len as u64).to_le_bytes());
        wire.extend_from_slice(&(pos as u64).to_le_bytes());
        wire.extend_from_slice(&0i32.to_le_bytes());
        wire.extend_from_slice(&(pos as u64).to_le_bytes());
        for i in 0..pos as i32 {
            wire.extend_from_slice(&i.to_le_bytes());
            wire.extend_from_slice(&i.to_le_bytes());
            wire.extend_from_slice(&i.to_le_bytes());
        }
        wire.extend_from_slice(&(pos as u64).to_le_bytes());
        for &tok in tokens {
            wire.extend_from_slice(&(tok as i32).to_le_bytes());
        }
        wire.extend_from_slice(&2u32.to_le_bytes());
        // Layer 0: SWA
        wire.push(0u8);
        wire.extend_from_slice(&(start_pos as u64).to_le_bytes());
        wire.extend_from_slice(&(swa_bytes.len() as u64).to_le_bytes());
        wire.extend_from_slice(&swa_bytes);
        // Layer 1: DSA (without compressed indexer)
        wire.push(1u8);
        wire.extend_from_slice(&(dsa_kv.len() as u64).to_le_bytes());
        wire.extend_from_slice(&dsa_kv);
        wire.extend_from_slice(&0u64.to_le_bytes());
        wire.extend_from_slice(&0u64.to_le_bytes());

        Hy4Checkpoint::from_bytes(&wire).expect("synthetic Hy4Checkpoint must be valid")
    }

    fn wait_until_cold_persisted<C>(cache: &mut Hy4PrefixCache<C>) {
        for _ in 0..500 {
            cache.poll_cold(cold_unix_ms());
            let done = cache
                .cold
                .as_ref()
                .is_some_and(|s| s.tier.counters().persisted > 0 && s.tier.pending_entries() == 0);
            if done {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("timed out waiting for ColdTier persistence");
    }

    #[test]
    fn hy4_prefix_cache_cold_off_creates_zero_disk_state_and_validates_config() {
        let unused_dir = TempColdDir::new("cold-off");
        assert!(!unused_dir.path.exists());

        let cfg_off = test_prefix_cache_config(1024 * 1024, 2 * 1024 * 1024);
        let cache_off: Hy4PrefixCache<Hy4Checkpoint> = Hy4PrefixCache::open(
            &cfg_off,
            "hy4_flash/3",
            "weights-a",
            "kv=fp16-mla/ckpt=v1/layers=3",
            None,
        )
        .expect("cold-off open must succeed");
        assert!(cache_off.cold_root().is_none());
        assert!(!unused_dir.path.exists(), "cold-off must not touch disk");
        drop(cache_off);

        // Invalid cold configurations are rejected cleanly.
        let mut bad_quota = cfg_off.clone();
        bad_quota.cold_disk_quota = Some(1024);
        assert!(Hy4PrefixCache::<Hy4Checkpoint>::open(
            &bad_quota,
            "hy4_flash/3",
            "weights-a",
            "kv=fp16-mla/ckpt=v1/layers=3",
            None,
        )
        .is_err());

        let active_dir = TempColdDir::new("scoping");
        let mut cfg_on = cfg_off;
        cfg_on.cold_dir = Some(active_dir.path.clone());
        cfg_on.cold_disk_quota = Some(16 * 1024 * 1024);

        let expected_ns =
            Namespace::new("hy4_flash/3", "weights-a", "kv=fp16-mla/ckpt=v1/layers=3")
                .with_salt(&cfg_on.salt);
        let expected_root = active_dir
            .path
            .join(NamespaceDigest::of(&expected_ns).as_hex());

        let cache_a: Hy4PrefixCache<Hy4Checkpoint> = Hy4PrefixCache::open(
            &cfg_on,
            "hy4_flash/3",
            "weights-a",
            "kv=fp16-mla/ckpt=v1/layers=3",
            None,
        )
        .expect("open cold-on cache A");
        assert_eq!(cache_a.cold_root(), Some(expected_root.as_path()));

        let cache_b: Hy4PrefixCache<Hy4Checkpoint> = Hy4PrefixCache::open(
            &cfg_on,
            "hy4_flash/3",
            "weights-b",
            "kv=fp16-mla/ckpt=v1/layers=3",
            None,
        )
        .expect("open cold-on cache B");
        assert_ne!(cache_a.cold_root(), cache_b.cold_root());
    }

    #[test]
    fn hy4_prefix_cache_eviction_cold_restore_deeper_match_and_restart() {
        let cold_dir = TempColdDir::new("evict-restart");
        let tokens_a: Vec<u32> = (0..2050).map(|i| 10 + (i % 50) as u32).collect();
        let tokens_b: Vec<u32> = (0..2050).map(|i| 100 + (i % 50) as u32).collect();
        let ckpt_a = build_synthetic_hy4_checkpoint(&tokens_a[..2048], 0x11);
        let ckpt_b = build_synthetic_hy4_checkpoint(&tokens_b[..2048], 0x22);
        let ckpt_a_short = build_synthetic_hy4_checkpoint(&tokens_a[..512], 0x33);

        // Hot budget holds strictly 1 full 2048-token checkpoint (plus room for a 512-token one).
        let hot_bytes = (ckpt_a.byte_len() + ckpt_a_short.byte_len() + 64) as u64;
        let cfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms: 60_000,
            admission_total_bytes: hot_bytes * 4,
            admission_session_bytes: hot_bytes * 4,
            salt: "unit-cold-salt".to_string(),
            cold_dir: Some(cold_dir.path.clone()),
            cold_disk_quota: Some(32 * 1024 * 1024),
        };
        let layout = "kv=fp16-mla/ckpt=v1/layers=2/page=16";

        {
            let mut cache: Hy4PrefixCache<Hy4Checkpoint> =
                Hy4PrefixCache::open(&cfg, "hy4_flash/2", "w1", layout, None).expect("open cache");
            assert!(cache.insert(tokens_a[..2048].to_vec(), Arc::new(ckpt_a.clone())));
            wait_until_cold_persisted(&mut cache);

            // Insert conversation B -> evicts conversation A from hot RAM!
            assert!(cache.insert(tokens_b[..2048].to_vec(), Arc::new(ckpt_b.clone())));
            assert_eq!(cache.entries.len(), 1);
            assert_eq!(cache.entries[0].tokens, &tokens_b[..2048]);

            // Query conversation A -> restores 2048 tokens from ColdTier on first call and promotes to RAM.
            let (depth_a, restored_a) = cache
                .match_longest(&tokens_a)
                .expect("cold-evicted conversation A must restore on first request");
            assert_eq!(depth_a, 2048);
            assert_eq!(*restored_a, ckpt_a);
            assert_eq!(cache.entries.len(), 1);
            assert_eq!(cache.entries[0].tokens, &tokens_a[..2048]);

            // Evict A again via B, then place a strictly shorter 512-token ancestor of A in RAM:
            // `match_longest` must consult ColdTier for the deeper 2048-token checkpoint and supersede 512!
            assert!(cache.insert(tokens_b[..2048].to_vec(), Arc::new(ckpt_b.clone())));
            assert!(cache.insert(tokens_a[..512].to_vec(), Arc::new(ckpt_a_short)));
            assert_eq!(cache.entries.len(), 2);
            let (deeper_len, deeper_ckpt) = cache
                .match_longest(&tokens_a)
                .expect("deeper SSD checkpoint must win over shorter RAM match");
            assert_eq!(deeper_len, 2048);
            assert_eq!(*deeper_ckpt, ckpt_a);

            // Drop `cache` directly (without manual shutdown_cold) to verify `Drop` flushes & clears TRIAL!
        }

        // Reopen fresh cache on the same `cold_dir`: RAM starts empty, both A and B survive on SSD!
        let mut reopened: Hy4PrefixCache<Hy4Checkpoint> =
            Hy4PrefixCache::open(&cfg, "hy4_flash/2", "w1", layout, None).expect("reopen cache");
        assert!(reopened.entries.is_empty());

        let (rec_b_len, rec_b) = reopened
            .match_longest(&tokens_b)
            .expect("conversation B must recover across process restart");
        assert_eq!(rec_b_len, 2048);
        assert_eq!(*rec_b, ckpt_b);

        let (rec_a_len, rec_a) = reopened
            .match_longest(&tokens_a)
            .expect("conversation A must recover across process restart");
        assert_eq!(rec_a_len, 2048);
        assert_eq!(*rec_a, ckpt_a);
    }

    fn find_largest_pay_file(root: &Path) -> Option<std::path::PathBuf> {
        let mut best: Option<(u64, std::path::PathBuf)> = None;
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().and_then(|x| x.to_str()) == Some("pay") {
                    if let Ok(meta) = entry.metadata() {
                        if best.as_ref().is_none_or(|(len, _)| meta.len() > *len) {
                            best = Some((meta.len(), path));
                        }
                    }
                }
            }
        }
        best.map(|(_, p)| p)
    }

    #[test]
    fn hy4_prefix_cache_corrupt_cold_payload_and_corrupt_checkpoint_fail_open() {
        // 1. Corrupt `.pay` file failing outer CRC32C -> clean miss.
        let crc_dir = TempColdDir::new("corrupt-crc");
        let tokens: Vec<u32> = (0..2050).map(|i| 5 + (i % 40) as u32).collect();
        let ckpt = build_synthetic_hy4_checkpoint(&tokens[..2048], 0x44);
        let cfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: (ckpt.byte_len() * 2) as u64,
            ttl_ms: 60_000,
            admission_total_bytes: (ckpt.byte_len() * 8) as u64,
            admission_session_bytes: (ckpt.byte_len() * 8) as u64,
            salt: "corrupt-test".to_string(),
            cold_dir: Some(crc_dir.path.clone()),
            cold_disk_quota: Some(32 * 1024 * 1024),
        };
        let layout = "kv=fp16-mla/ckpt=v1/layers=2/page=16";
        {
            let mut cache: Hy4PrefixCache<Hy4Checkpoint> =
                Hy4PrefixCache::open(&cfg, "hy4_flash/2", "w1", layout, None).unwrap();
            assert!(cache.insert(tokens[..2048].to_vec(), Arc::new(ckpt.clone())));
            wait_until_cold_persisted(&mut cache);
        }

        let pay = find_largest_pay_file(&crc_dir.path).expect("persisted .pay file");
        let mut raw = std::fs::read(&pay).unwrap();
        let mid = raw.len() / 2;
        raw[mid] ^= 0xff;
        std::fs::write(&pay, &raw).unwrap();

        {
            let mut reopened: Hy4PrefixCache<Hy4Checkpoint> =
                Hy4PrefixCache::open(&cfg, "hy4_flash/2", "w1", layout, None).unwrap();
            assert!(
                reopened.match_longest(&tokens).is_none(),
                "CRC-corrupted cold record must fail open as a clean miss"
            );
        }

        // 2. Valid outer ColdTier CRC32C carrying corrupted inner `Hy4Checkpoint` bytes -> clean miss.
        let inner_dir = TempColdDir::new("corrupt-inner");
        let mut inner_cfg = cfg;
        inner_cfg.cold_dir = Some(inner_dir.path.clone());
        let ns = Namespace::new("hy4_flash/2", "w1", layout).with_salt(&inner_cfg.salt);
        let scoped_root = inner_dir.path.join(NamespaceDigest::of(&ns).as_hex());
        let record_ns = cold_record_namespace(&ns, &tokens[..2048], 2048);
        {
            let cold_cfg = ColdConfig::builder()
                .persistent_restore()
                .root(scoped_root)
                .disk_quota(32 * 1024 * 1024)
                .page_size(16)
                .grid(16)
                .write_delay_ms(0)
                .file_prepare(metal::io::configure_cold_file_nocache)
                .build()
                .unwrap();
            let mut tier = ColdTier::open(cold_cfg).unwrap();
            let bogus_pages = chunk_checkpoint_into_pages(vec![0xba; 4096], 2048 / 16);
            let demand = RestorePoint::disk_demand_of(&record_ns, 2048, &bogus_pages, None);
            let res = tier.reserve(demand).unwrap();
            let pt =
                RestorePoint::new(&record_ns, &tokens[..2048], &bogus_pages, None, 16, 16).unwrap();
            let now_ms = cold_unix_ms();
            tier.submit(pt, res, now_ms).unwrap();
            for _ in 0..200 {
                let _ = tier.tick(now_ms);
                if tier.counters().persisted > 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(tier.counters().persisted > 0);
            tier.shutdown();
        }

        let mut cache_bad_inner: Hy4PrefixCache<Hy4Checkpoint> =
            Hy4PrefixCache::open(&inner_cfg, "hy4_flash/2", "w1", layout, None).unwrap();
        assert!(
            cache_bad_inner.match_longest(&tokens).is_none(),
            "corrupt inner Hy4Checkpoint payload must fail open as a clean miss"
        );
    }
}
