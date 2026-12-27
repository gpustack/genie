//! Resident execution thread implementation for `DeepSeek-V4.1-Flash` (`deepseek41`).
//!
//! Owns the uploaded [`DeepSeekV4FlashModel`], pooled demand-paged
//! [`DeepSeekV4FlashState`] arenas, per-lane deterministic samplers, RAM radix
//! prefix cache with immutable chunked [`cache::cold::ColdTier`] persistence
//! and foreground I/O yield, EWMA chunked prefill scheduler, and unified UMA +
//! host `IQ4_NL` Engram Clock-LRU memory-pressure shedding on the engine's
//! dedicated execution thread.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::{self, Write as _};
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use cache::cold::{
    crc32c, ColdConfig, ColdError, ColdEvent, ColdRestore, ColdTier, Crc32c, EvictionPolicy,
    NamespaceDigest, RestorePoint, DEFAULT_QUEUE_BYTES, MIN_RESTORE_TOKENS,
};
use cache::page::{Page, PageRef};
use cache::Namespace;
use deepseek_v4_flash::{
    discover_compatible_dspark, discover_compatible_mmproj, encode_case_json, encode_chat_prompt,
    inspect_dspark_gguf, inspect_mmproj_gguf, is_dspark_sidecar_gguf, plan_moe_residency,
    preprocess_encoded_image, required_deepseek_v4_vision_kernels, required_dspark_kernels,
    ChatMessage, ChatRole, ChatToolCall, ChatToolFunction, DeepSeekV4FlashConfig,
    DeepSeekV4FlashModel, DeepSeekV4FlashState, DeepSeekV4FlashWeights, DeepSeekV4InputSegment,
    DeepSeekV4LogitMode, DeepSeekV4ModelError, DeepSeekV4OpenOptions, DeepSeekV4PrefixSnapshot,
    DeepSeekV4VisionConfig, DeepSeekV4VisionEncoder, DeepSeekV4VisionError,
    DeepSeekV4VisionPreprocessConfig, DsparkConfig, DsparkDiscovery, DsparkDraftRequest,
    DsparkDraftState, DsparkDrafter, DsparkInjectLane, EncodePromptOptions, EngramPrefetchTicket,
    ExpertResidencyMode, ExpertResidencyPolicy, MmprojDiscovery, MmprojPrecision,
    PreprocessedDeepSeekV4Image, ReasoningEffort, ToolDefinition, UmaResidencyInputs, ARCHITECTURE,
    ASSISTANT_TOKEN, DEFAULT_ENGRAM_CACHE_BYTES, DEFAULT_ENGRAM_PREAD_THREADS,
    DEFAULT_SWA_CHUNK_HEADROOM, ENGRAM_DEAD_TOKEN, EOS_TOKEN, IMAGE_PLACEHOLDER, THINK_END_TOKEN,
    THINK_START_TOKEN, VISION_PROJECTOR_TYPE,
};
use sampling::verify_match::{verify_match, RowDraw, StopIds};
use serde_json::Value as JsonValue;

use crate::config::{EngineConfig, EngineOpenOptions};
use crate::engine::{ContinuousIntake, Job, PrefixAffinity, Resident, GROUP_LIMIT};
use crate::error::{invalid, EngineError, GenerationError};
use crate::expert_hotset::{
    init_hotset_tracker_and_prewarm, load_startup_hotset_profile, maybe_save_hotset,
    ExpertHotsetTracker,
};
use crate::info::EngineInfo;
use crate::memory_guard::{HotCacheStats, MemoryGuard, MemoryPressureLevel, MemoryPressureSource};
use crate::prefix_cache::{
    cold_record_namespace, cold_refusal_is_ordinary, cold_unix_ms, write_cold_scope_metadata,
    ColdCacheConfig, ColdCheckpointFingerprint, PrefixCacheConfig, COLD_ADOPT_POLL_INTERVAL,
};
use crate::request::{
    ContentPart, GenerationRequest, Message, Role, ToolChoice, VisualKind, VisualSource,
};
use crate::sampling::{
    resolve_sampling_seed, SamplingOverrides, SamplingParams, SamplingResolution,
    SUFFIX_REPETITION_ALL,
};
use crate::scheduler_policy::{
    plan_contended_prefill_chunk_rows, select_next_prefill_slot, PrefillCandidate,
    PrefillLatencyTracker, TimeDebtController, DEFAULT_DECODE_SHARE,
};
use crate::startup_log::{
    detect_weight_format, format_gguf_engram_summary, DeviceSummary, ExpertResidencySummary,
    ModelSummary, ModelTopology, PrecisionSummary, PrefillAccelerationSummary, PrefixCacheSummary,
    SpeculativeSummary, StartupEntryLog, VisionSummary,
};
use crate::stream::{FinishReason, Outcome};
use crate::thinking::{ThinkingBoundary, ThinkingBudgetState, ThinkingStepOutcome};

/// Brief yield between consecutive background `.dsv4c` cold-chunk writes while
/// foreground GPU inference or NVMe Engram `pread` is active so background SSD
/// writes never starve foreground `IQ4_NL` Engram lookups.
const COLD_CHUNK_FOREGROUND_YIELD: Duration = Duration::from_millis(2);

/// Maximum time to drain queued Cold Tier writes during clean resident shutdown.
const COLD_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Immutable cold-chunk payload size (`256 KiB`), balancing fine-grained
/// foreground I/O yield against minimal file-handle overhead.
const COLD_CHUNK_PAYLOAD_BYTES: usize = 256 * 1024;

/// Maximum pending `.dsv4c` background encoding/persistence jobs queued per
/// resident before new cold-persist requests are skipped so the resident loop
/// remains strictly non-blocking and host memory stays bounded.
const MAX_COLD_WRITE_QUEUE_ENTRIES: usize = 16;

/// Magic header for `DeepSeek-V4.1-Flash` chunked cold-tier manifest payloads.
const DSV4_MANIFEST_MAGIC: &[u8; 8] = b"DSV4MNF1";
const DSV4_MANIFEST_VERSION: u32 = 1;

/// Maximum GGUF header bytes folded into the fast shard fingerprint.
const MAX_GGUF_HEADER_FINGERPRINT_BYTES: usize = 1024 * 1024;

/// Leading data sample bytes folded into the fast shard fingerprint.
const MAX_GGUF_SAMPLE_BYTES: usize = 4096;

/// Contended prefill decode-gap target (ms) for sparse-MoE `DeepSeek-V4.1-Flash`.
const DSV4_CONTENDED_DECODE_GAP_MS: f64 = 200.0;

/// Minimum contended prefill chunk rows.
const DSV4_MIN_CONTENDED_CHUNK_ROWS: usize = 64;

/// Maximum uncontended prefill chunk rows (bounded by session SWA headroom).
const DSV4_MAX_PREFILL_CHUNK_ROWS: usize = 512;

/// Maximum intermediate prefix checkpoints captured along a single prompt prefill.
const MAX_INTERMEDIATE_CHECKPOINTS: usize = 12;

/// Periodic checkpoint stride (tokens) for long prompts.
const FALLBACK_CHECKPOINT_STRIDE_TOKENS: usize = 512;

/// Minimum token gap between consecutive intermediate prefix checkpoints.
const MIN_TURN_CHECKPOINT_GAP_TOKENS: usize = 64;

/// Upper safety cap (`16 GiB`) for hot host-RAM prefix snapshots.
const MAX_HOT_PREFIX_CACHE_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// Minimum auto-sized hot prefix cache budget (`32 MiB`) when UMA allows.
const MIN_AUTO_HOT_PREFIX_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// Minimum host `IQ4_NL` Engram Clock-LRU cache budget (`4 MiB`) when an
/// external NVMe Engram table is present and UMA allows.
const MIN_AUTO_ENGRAM_CACHE_BYTES: usize = 4 * 1024 * 1024;

/// High-bit tag reserving `[0x8000_0000, u32::MAX]` exclusively for
/// content-addressed visual prefix keys so real text token IDs (`< vocab_size`)
/// and image token positions never collide in RAM or ColdTier prefix caches.
const VISUAL_PREFIX_KEY_TAG: u32 = 0x8000_0000;

/// Domain separation tag mixed into synthetic visual prefix keys.
const VISUAL_PREFIX_KEY_DOMAIN: &[u8] = b"genie.dsv41.viskey.v1";

/// Derive a deterministic synthetic prefix-cache key outside valid vocabulary
/// token IDs for position `position` inside an image with `content_digest`.
fn synthetic_visual_prefix_key(content_digest: &[u8; 32], position: usize) -> u32 {
    let mut crc = Crc32c::new();
    crc.update(VISUAL_PREFIX_KEY_DOMAIN);
    crc.update(content_digest);
    crc.update(&(position as u64).to_le_bytes());
    VISUAL_PREFIX_KEY_TAG | (crc.finish() & 0x7FFF_FFFF)
}

/// Derive a fast deterministic fingerprint for a loaded `mmproj` GGUF file so
/// ColdTier prefix checkpoints from `BF16` vs `Q8_0` (or different `mmproj`
/// weights) never collide in the same namespace.
fn derive_mmproj_fingerprint(
    mmproj_path: &Path,
    precision: MmprojPrecision,
) -> Result<String, std::io::Error> {
    let mut states = [Crc32c::new(), Crc32c::new(), Crc32c::new(), Crc32c::new()];
    for (idx, state) in states.iter_mut().enumerate() {
        state.update(&[b'm', b'm', b'p', b'r', idx as u8]);
        state.update(precision.name().as_bytes());
    }
    let feed = |states: &mut [Crc32c; 4], bytes: &[u8]| {
        let len_le = (bytes.len() as u64).to_le_bytes();
        for state in states.iter_mut() {
            state.update(&len_le);
            state.update(bytes);
        }
    };
    if let Some(name) = mmproj_path.file_name().and_then(|n| n.to_str()) {
        feed(&mut states, name.as_bytes());
    }
    let mut file = File::open(mmproj_path)?;
    let file_len = file.metadata()?.len();
    feed(&mut states, &file_len.to_le_bytes());
    let header_cap = usize::try_from(file_len)
        .unwrap_or(MAX_GGUF_HEADER_FINGERPRINT_BYTES)
        .min(MAX_GGUF_HEADER_FINGERPRINT_BYTES);
    let mut header = vec![0u8; header_cap];
    let n = file.read(&mut header)?;
    feed(&mut states, &header[..n]);
    let mut sample = [0u8; MAX_GGUF_SAMPLE_BYTES];
    let sn = file.read(&mut sample)?;
    feed(&mut states, &sample[..sn]);
    let mut hex = String::with_capacity(40);
    hex.push_str("mmproj-");
    for state in states {
        for byte in state.finish().to_le_bytes() {
            let _ = write!(hex, "{byte:02x}");
        }
    }
    Ok(hex)
}

// ---------------------------------------------------------------------------
// Architecture Detection (File or Directory, No `config.json` Required)
// ---------------------------------------------------------------------------

fn is_gguf_file_path(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

fn dir_contains_gguf(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries
        .flatten()
        .any(|entry| is_gguf_file_path(&entry.path()))
}

/// Detect whether `path` (either a `.gguf` shard file OR a directory containing
/// `.gguf` shard(s), without requiring `config.json`) is a `DeepSeek-V4.1-Flash`
/// (`general.architecture == "deepseek41"`) checkpoint.
pub fn is_deepseek_v4_flash_path(path: &Path) -> bool {
    if !is_gguf_file_path(path) && !(path.is_dir() && dir_contains_gguf(path)) {
        return false;
    }
    let Ok(shards) = DeepSeekV4FlashWeights::open_shard_set(path, &[]) else {
        return false;
    };
    DeepSeekV4FlashConfig::from_shard_set(&shards).is_ok()
}

/// Directory/path detector alias matching [`is_hy4_flash_directory`](crate::is_hy4_flash_directory)
/// and [`is_qwen4_directory`](crate::is_qwen4_directory).
pub fn is_deepseek_v4_flash_directory(path: &Path) -> bool {
    is_deepseek_v4_flash_path(path)
}

// ---------------------------------------------------------------------------
// Unified UMA Budget Partitioning (Hot Prefix Cache + IQ4_NL Engram LRU)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UnifiedUmaBudgets {
    uma_remaining_bytes: usize,
    engram_cache_bytes: usize,
    hot_prefix_bytes: usize,
}

/// Derive physical, geometry-backed budgets for the host `IQ4_NL` Engram
/// Clock-LRU and the hot RAM prefix cache from post-weight UMA headroom.
fn compute_unified_uma_budgets(
    working_set_bytes: u64,
    backbone_weight_bytes: u64,
    session_state_bytes: u64,
    max_concurrency: usize,
    engram_nvme_bytes: u64,
    prefix_cfg: Option<&PrefixCacheConfig>,
) -> UnifiedUmaBudgets {
    let active_sessions = session_state_bytes.saturating_mul(max_concurrency.max(1) as u64);
    let uma_remaining_u64 = working_set_bytes
        .saturating_sub(backbone_weight_bytes)
        .saturating_sub(active_sessions);
    let uma_remaining_bytes = usize::try_from(uma_remaining_u64).unwrap_or(usize::MAX);

    // Engram Clock-LRU gets up to `uma_remaining / 8`, capped by both the
    // default 256 MiB ceiling and the physical NVMe table size itself.
    let engram_cache_bytes = if engram_nvme_bytes == 0 {
        0
    } else {
        let nvme_usize = usize::try_from(engram_nvme_bytes).unwrap_or(usize::MAX);
        let uma_share = uma_remaining_bytes / 8;
        let capped = DEFAULT_ENGRAM_CACHE_BYTES.min(nvme_usize);
        if uma_share >= MIN_AUTO_ENGRAM_CACHE_BYTES {
            capped.min(uma_share)
        } else {
            capped.min(uma_remaining_bytes / 4)
        }
    };

    // Remaining UMA headroom available for hot RAM prefix snapshots (`<= uma_remaining / 4`
    // and never exceeding half of post-Engram headroom).
    let post_engram_uma = uma_remaining_bytes.saturating_sub(engram_cache_bytes);
    let uma_prefix_cap = (post_engram_uma / 4).min(MAX_HOT_PREFIX_CACHE_BYTES);
    let geometry_target =
        usize::try_from(session_state_bytes.saturating_mul((max_concurrency.max(1) + 1) as u64))
            .unwrap_or(MAX_HOT_PREFIX_CACHE_BYTES)
            .max(MIN_AUTO_HOT_PREFIX_CACHE_BYTES.min(uma_prefix_cap));

    let hot_prefix_bytes = match prefix_cfg {
        None => 0,
        Some(cfg) => {
            let configured = usize::try_from(cfg.hot_bytes).unwrap_or(usize::MAX);
            let admission = usize::try_from(cfg.admission_total_bytes).unwrap_or(usize::MAX);
            if configured == 0 {
                geometry_target.min(uma_prefix_cap).min(admission)
            } else {
                configured
                    .min(admission)
                    .min(uma_prefix_cap.max(configured.min(post_engram_uma)))
            }
        }
    };

    UnifiedUmaBudgets {
        uma_remaining_bytes,
        engram_cache_bytes,
        hot_prefix_bytes,
    }
}

// ---------------------------------------------------------------------------
// Fast GGUF Shard Fingerprint & Layout Tag for `NamespaceDigest`
// ---------------------------------------------------------------------------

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

fn hash_chunk_id_128(bytes: &[u8]) -> [u64; 2] {
    let seeds: [u32; 4] = [0x9e37_79b9, 0x85eb_ca6b, 0xc2b2_ae35, 0x27d4_eb2f];
    let mut words = [0u32; 4];
    for (slot, seed) in words.iter_mut().zip(seeds) {
        let mut crc = Crc32c::new();
        crc.update(&seed.to_le_bytes());
        crc.update(&(bytes.len() as u64).to_le_bytes());
        crc.update(bytes);
        *slot = crc.finish();
    }
    let lo = u64::from(words[0]) | (u64::from(words[1]) << 32);
    let hi = u64::from(words[2]) | (u64::from(words[3]) << 32);
    [lo, hi]
}

fn deepseek_v4_layout_tag(cfg: &DeepSeekV4FlashConfig) -> String {
    let ratios: String = cfg
        .compress_ratios
        .iter()
        .map(|r| r.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let engram_layers = cfg.engram.as_ref().map_or(0, |e| e.layers.len());
    format!(
        "dsv4snap=v1/L={}/H={}/hd={}/swa={}/idx={}x{}x{}/ratios={ratios}/ple={engram_layers}",
        cfg.num_layers,
        cfg.hidden_size,
        cfg.head_dim,
        cfg.sliding_window,
        cfg.indexer.num_heads,
        cfg.indexer.key_length,
        cfg.indexer.top_k,
    )
}

fn deepseek_v4_layout_tag_with_vision(
    cfg: &DeepSeekV4FlashConfig,
    vision: Option<(&DeepSeekV4VisionConfig, &str)>,
) -> String {
    let base = deepseek_v4_layout_tag(cfg);
    match vision {
        None => base,
        Some((vcfg, mmproj_fp)) => format!(
            "{base}/mmproj={}/{mmproj_fp}/vd={}x{}x{}",
            vcfg.precision.name(),
            vcfg.embedding_length,
            vcfg.block_count,
            vcfg.projection_dim,
        ),
    }
}

/// Derive a deterministic shard fingerprint from GGUF file names, sizes,
/// headers, and leading payload samples without scanning multi-GiB shards.
fn derive_deepseek_v4_weights_key(model_path: &Path, extra_gguf_shards: &[PathBuf]) -> String {
    let mut states = [Crc32c::new(), Crc32c::new(), Crc32c::new(), Crc32c::new()];
    for (idx, state) in states.iter_mut().enumerate() {
        state.update(&[b'd', b's', b'v', b'4', idx as u8]);
    }
    let feed = |states: &mut [Crc32c; 4], bytes: &[u8]| {
        let len_le = (bytes.len() as u64).to_le_bytes();
        for state in states.iter_mut() {
            state.update(&len_le);
            state.update(bytes);
        }
    };

    let mut shard_paths: Vec<PathBuf> = Vec::new();
    if is_gguf_file_path(model_path) {
        if let Some(parent) = model_path.parent() {
            if let Ok(entries) = fs::read_dir(parent) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if is_gguf_file_path(&p) && !is_dspark_sidecar_gguf(&p) {
                        shard_paths.push(p);
                    }
                }
            }
        }
        if shard_paths.is_empty() {
            shard_paths.push(model_path.to_path_buf());
        }
    } else if model_path.is_dir() {
        if let Ok(entries) = fs::read_dir(model_path) {
            for entry in entries.flatten() {
                let p = entry.path();
                if is_gguf_file_path(&p) && !is_dspark_sidecar_gguf(&p) {
                    shard_paths.push(p);
                }
            }
        }
    }
    for extra in extra_gguf_shards {
        if !is_dspark_sidecar_gguf(extra) {
            shard_paths.push(extra.clone());
        }
    }
    shard_paths.sort();
    shard_paths.dedup();

    for (shard_idx, path) in shard_paths.iter().enumerate() {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            feed(&mut states, name.as_bytes());
        }
        if let Ok(mut file) = File::open(path) {
            let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
            feed(&mut states, &file_len.to_le_bytes());
            let header_cap = usize::try_from(file_len)
                .unwrap_or(MAX_GGUF_HEADER_FINGERPRINT_BYTES)
                .min(MAX_GGUF_HEADER_FINGERPRINT_BYTES);
            let mut header = vec![0u8; header_cap];
            let n = file.read(&mut header).unwrap_or(0);
            feed(&mut states, &header[..n]);
            if shard_idx == 0 {
                let mut sample = [0u8; MAX_GGUF_SAMPLE_BYTES];
                let sn = file.read(&mut sample).unwrap_or(0);
                feed(&mut states, &sample[..sn]);
            }
        }
    }

    let mut hex = String::with_capacity(40);
    hex.push_str("dsv4gguf-");
    for state in states {
        for byte in state.finish().to_le_bytes() {
            let _ = write!(hex, "{byte:02x}");
        }
    }
    hex
}

// ---------------------------------------------------------------------------
// Immutable Content-Addressed Cold Chunk Store + Foreground I/O Yield
// ---------------------------------------------------------------------------

struct ColdForegroundIoGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ColdForegroundIoGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

struct ColdChunkStoreState {
    entries: HashMap<[u64; 2], (u64, u64)>, // id -> (file_bytes, access_seq)
    used_bytes: u64,
    access_seq: u64,
}

/// Content-addressed immutable `.dsv4c` chunk store paired with `ColdTier`.
///
/// Each chunk file is written with `F_NOCACHE`, an embedded 4-byte CRC32C
/// header, and atomic `.tmp` rename. Between consecutive chunk writes, if
/// foreground GPU/Engram NVMe I/O is active (`foreground_io_active > 0`), the
/// writer yields for [`COLD_CHUNK_FOREGROUND_YIELD`] so NVMe Engram `pread`s
/// are never starved.
struct DeepSeekV4ColdChunkStore {
    dir: PathBuf,
    quota_bytes: u64,
    state: Mutex<ColdChunkStoreState>,
    tmp_seq: AtomicU64,
    dirty_dir: AtomicBool,
    foreground_io_active: Arc<AtomicUsize>,
    foreground_yield_count: AtomicU64,
}

impl DeepSeekV4ColdChunkStore {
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
                if name.contains(".dsv4c.tmp.") {
                    let _ = fs::remove_file(&path);
                    continue;
                }
                if let Some(id) = Self::parse_chunk_filename(name) {
                    if let Ok(meta) = entry.metadata() {
                        access_seq = access_seq.saturating_add(1);
                        used_bytes = used_bytes.saturating_add(meta.len());
                        entries.insert(id, (meta.len(), access_seq));
                    }
                }
            }
        }
        Ok(Self {
            dir,
            quota_bytes,
            state: Mutex::new(ColdChunkStoreState {
                entries,
                used_bytes,
                access_seq,
            }),
            tmp_seq: AtomicU64::new(0),
            dirty_dir: AtomicBool::new(false),
            foreground_io_active: Arc::new(AtomicUsize::new(0)),
            foreground_yield_count: AtomicU64::new(0),
        })
    }

    fn begin_foreground_io(&self) -> ColdForegroundIoGuard {
        self.foreground_io_active.fetch_add(1, Ordering::AcqRel);
        ColdForegroundIoGuard {
            counter: Arc::clone(&self.foreground_io_active),
        }
    }

    fn is_foreground_io_active(&self) -> bool {
        self.foreground_io_active.load(Ordering::Acquire) > 0
    }

    fn record_foreground_yield(&self) {
        self.foreground_yield_count.fetch_add(1, Ordering::AcqRel);
    }

    #[cfg(test)]
    fn foreground_yield_count(&self) -> u64 {
        self.foreground_yield_count.load(Ordering::Acquire)
    }

    fn chunk_filename(id: [u64; 2]) -> String {
        format!("{:016x}{:016x}.dsv4c", id[0], id[1])
    }

    fn parse_chunk_filename(name: &str) -> Option<[u64; 2]> {
        let hex = name.strip_suffix(".dsv4c")?;
        if hex.len() != 32 {
            return None;
        }
        let lo = u64::from_str_radix(&hex[0..16], 16).ok()?;
        let hi = u64::from_str_radix(&hex[16..32], 16).ok()?;
        Some([lo, hi])
    }

    fn chunk_path(&self, id: [u64; 2]) -> PathBuf {
        self.dir.join(Self::chunk_filename(id))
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

    fn invalidate_chunk(&self, id: [u64; 2]) {
        let _ = fs::remove_file(self.chunk_path(id));
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((old_sz, _)) = guard.entries.remove(&id) {
            guard.used_bytes = guard.used_bytes.saturating_sub(old_sz);
        }
    }

    fn ensure_persisted(
        &self,
        id: [u64; 2],
        body: &[u8],
        protected: &HashSet<[u64; 2]>,
    ) -> Result<bool, String> {
        let path = self.chunk_path(id);
        {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let next_seq = guard.access_seq.saturating_add(1);
            if let Some(entry) = guard.entries.get_mut(&id) {
                if path.exists() {
                    entry.1 = next_seq;
                    guard.access_seq = next_seq;
                    return Ok(false);
                }
                let old_bytes = entry.0;
                guard.entries.remove(&id);
                guard.used_bytes = guard.used_bytes.saturating_sub(old_bytes);
            }
        }

        let checksum = crc32c(body);
        let file_bytes = (4 + body.len()) as u64;
        if file_bytes > self.quota_bytes {
            return Err(format!(
                "single cold chunk ({file_bytes} B) exceeds chunk store quota ({} B)",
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
            "{:016x}{:016x}.dsv4c.tmp.{}.{seq}",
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
            f.write_all(body)
                .map_err(|err| format!("write chunk body: {err}"))?;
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
        guard.access_seq = guard.access_seq.saturating_add(1);
        let access_seq = guard.access_seq;
        if let Some((old_sz, _)) = guard.entries.insert(id, (file_bytes, access_seq)) {
            guard.used_bytes = guard.used_bytes.saturating_sub(old_sz);
        }
        guard.used_bytes = guard.used_bytes.saturating_add(file_bytes);
        Ok(true)
    }

    fn load_chunk(&self, id: [u64; 2], expected_len: usize) -> Result<Vec<u8>, String> {
        let path = self.chunk_path(id);
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(err) => {
                self.invalidate_chunk(id);
                return Err(format!(
                    "missing cold chunk {:016x}{:016x}: {err}",
                    id[0], id[1]
                ));
            }
        };
        metal::io::configure_cold_file_nocache(&file);
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        let mut crc_buf = [0u8; 4];
        if let Err(err) = reader.read_exact(&mut crc_buf) {
            self.invalidate_chunk(id);
            return Err(format!("truncated cold chunk crc: {err}"));
        }
        let expected_crc = u32::from_le_bytes(crc_buf);
        let mut body = Vec::with_capacity(expected_len);
        if let Err(err) = reader.read_to_end(&mut body) {
            self.invalidate_chunk(id);
            return Err(format!("read cold chunk body: {err}"));
        }
        if body.len() != expected_len {
            self.invalidate_chunk(id);
            return Err(format!(
                "cold chunk length mismatch: expected {expected_len}, got {}",
                body.len()
            ));
        }
        let actual_crc = crc32c(&body);
        if actual_crc != expected_crc {
            self.invalidate_chunk(id);
            return Err(format!(
                "cold chunk CRC32C mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            ));
        }
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.access_seq = guard.access_seq.saturating_add(1);
        let seq = guard.access_seq;
        if let Some(entry) = guard.entries.get_mut(&id) {
            entry.1 = seq;
        }
        Ok(body)
    }
}

impl Drop for DeepSeekV4ColdChunkStore {
    fn drop(&mut self) {
        self.flush_pending_dir_sync();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ColdChunkRef {
    id: [u64; 2],
    len: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ColdSnapshotManifest {
    seq_len: usize,
    total_bytes: usize,
    chunks: Vec<ColdChunkRef>,
}

impl ColdSnapshotManifest {
    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + 4 + 8 + 8 + 4 + self.chunks.len() * 20);
        out.extend_from_slice(DSV4_MANIFEST_MAGIC);
        out.extend_from_slice(&DSV4_MANIFEST_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.seq_len as u64).to_le_bytes());
        out.extend_from_slice(&(self.total_bytes as u64).to_le_bytes());
        out.extend_from_slice(&(self.chunks.len() as u32).to_le_bytes());
        for c in &self.chunks {
            out.extend_from_slice(&c.id[0].to_le_bytes());
            out.extend_from_slice(&c.id[1].to_le_bytes());
            out.extend_from_slice(&c.len.to_le_bytes());
        }
        out
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 32 {
            return Err("truncated deepseek41 cold manifest".to_string());
        }
        if &bytes[0..8] != DSV4_MANIFEST_MAGIC {
            return Err("invalid deepseek41 cold manifest magic".to_string());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != DSV4_MANIFEST_VERSION {
            return Err(format!(
                "unsupported deepseek41 cold manifest version {version}"
            ));
        }
        let seq_len = usize::try_from(u64::from_le_bytes(bytes[12..20].try_into().unwrap()))
            .map_err(|_| "manifest seq_len overflow".to_string())?;
        let total_bytes = usize::try_from(u64::from_le_bytes(bytes[20..28].try_into().unwrap()))
            .map_err(|_| "manifest total_bytes overflow".to_string())?;
        let chunk_count = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
        let expected_len = 32usize
            .checked_add(
                chunk_count
                    .checked_mul(20)
                    .ok_or("manifest chunk count overflow")?,
            )
            .ok_or("manifest byte length overflow")?;
        if bytes.len() != expected_len {
            return Err(format!(
                "manifest byte length mismatch: expected {expected_len}, got {}",
                bytes.len()
            ));
        }
        let mut chunks = Vec::with_capacity(chunk_count);
        let mut offset = 32usize;
        let mut summed = 0usize;
        for _ in 0..chunk_count {
            let lo = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
            let hi = u64::from_le_bytes(bytes[offset + 8..offset + 16].try_into().unwrap());
            let len = u32::from_le_bytes(bytes[offset + 16..offset + 20].try_into().unwrap());
            offset += 20;
            summed = summed
                .checked_add(len as usize)
                .ok_or("manifest total chunk size overflow")?;
            chunks.push(ColdChunkRef { id: [lo, hi], len });
        }
        if summed != total_bytes {
            return Err(format!(
                "manifest chunk sum ({summed}) != total_bytes ({total_bytes})"
            ));
        }
        Ok(Self {
            seq_len,
            total_bytes,
            chunks,
        })
    }
}

// ---------------------------------------------------------------------------
// RAM Radix Prefix Cache + Immutable Chunked `ColdTier`
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum DeepSeekV4PrefixOpenError {
    InvalidConfig(String),
    Cold(ColdError),
}

impl fmt::Display for DeepSeekV4PrefixOpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(reason) => f.write_str(reason),
            Self::Cold(err) => write!(f, "the cold tier refused an operation: {err}"),
        }
    }
}

impl std::error::Error for DeepSeekV4PrefixOpenError {}

struct OutstandingColdAdopt {
    request_id: u64,
    tokens: Vec<u32>,
}

struct ColdWriteJob {
    record_ns: Namespace,
    prefix_tokens: Vec<u32>,
    fingerprint: ColdCheckpointFingerprint,
    snapshot: Arc<DeepSeekV4PrefixSnapshot>,
    hot_depths: HashMap<NamespaceDigest, usize>,
    submitted_ms: u64,
}

struct ColdWriteReady {
    record_ns: Namespace,
    prefix_tokens: Vec<u32>,
    fingerprint: ColdCheckpointFingerprint,
    manifest: ColdSnapshotManifest,
    hot_depths: HashMap<NamespaceDigest, usize>,
    submitted_ms: u64,
}

enum ColdWriteOutcome {
    Ready(Box<ColdWriteReady>),
    Failed(ColdCheckpointFingerprint),
}

struct BackgroundWriterState {
    queue: VecDeque<ColdWriteJob>,
    outcomes: VecDeque<ColdWriteOutcome>,
    closed: bool,
}

/// Bounded background `.dsv4c` chunk encoder and writer thread.
///
/// Offloads `DeepSeekV4PrefixSnapshot::to_bytes()`, content-addressed `.dsv4c`
/// writes (with [`COLD_CHUNK_FOREGROUND_YIELD`] whenever foreground GPU/Engram
/// NVMe I/O is active), and directory fsync off the resident loop thread.
struct ColdBackgroundWriter {
    shared: Arc<(Mutex<BackgroundWriterState>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ColdBackgroundWriter {
    fn spawn(chunk_store: Arc<DeepSeekV4ColdChunkStore>) -> Result<Self, String> {
        let shared = Arc::new((
            Mutex::new(BackgroundWriterState {
                queue: VecDeque::new(),
                outcomes: VecDeque::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let thread_shared = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("dsv4-cold-writer".to_string())
            .spawn(move || loop {
                let job = {
                    let (lock, cv) = &*thread_shared;
                    let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
                    loop {
                        if let Some(job) = state.queue.pop_front() {
                            break Some(job);
                        }
                        if state.closed {
                            break None;
                        }
                        state = cv.wait(state).unwrap_or_else(|p| p.into_inner());
                    }
                };
                let Some(job) = job else {
                    break;
                };
                let outcome = persist_snapshot_chunks_background(&chunk_store, job);
                let (lock, cv) = &*thread_shared;
                let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
                state.outcomes.push_back(outcome);
                cv.notify_all();
            })
            .map_err(|err| format!("spawn deepseek41 cold writer thread: {err}"))?;
        Ok(Self {
            shared,
            thread: Some(handle),
        })
    }

    fn try_enqueue(&self, job: ColdWriteJob) -> bool {
        let (lock, cv) = &*self.shared;
        let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
        if state.closed || state.queue.len() >= MAX_COLD_WRITE_QUEUE_ENTRIES {
            return false;
        }
        state.queue.push_back(job);
        cv.notify_one();
        true
    }

    fn drain_outcomes(&self) -> Vec<ColdWriteOutcome> {
        let (lock, _) = &*self.shared;
        let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
        state.outcomes.drain(..).collect()
    }

    fn shutdown_and_drain(&mut self) -> Vec<ColdWriteOutcome> {
        {
            let (lock, cv) = &*self.shared;
            let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
            state.closed = true;
            cv.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        self.drain_outcomes()
    }
}

impl Drop for ColdBackgroundWriter {
    fn drop(&mut self) {
        let _ = self.shutdown_and_drain();
    }
}

fn persist_snapshot_chunks_background(
    chunk_store: &DeepSeekV4ColdChunkStore,
    job: ColdWriteJob,
) -> ColdWriteOutcome {
    // Split immutable snapshot payload into content-addressed `.dsv4c`
    // chunks, yielding `COLD_CHUNK_FOREGROUND_YIELD` whenever foreground
    // GPU/Engram NVMe I/O is active so background writes never starve
    // foreground `IQ4_NL` Engram reads.
    let encoded = job.snapshot.to_bytes();
    let total_bytes = encoded.len();
    let mut chunk_refs = Vec::with_capacity(total_bytes.div_ceil(COLD_CHUNK_PAYLOAD_BYTES));
    let mut chunk_slices: Vec<([u64; 2], &[u8])> = Vec::with_capacity(chunk_refs.capacity());
    let mut protected = HashSet::new();
    for slice in encoded.chunks(COLD_CHUNK_PAYLOAD_BYTES) {
        let id = hash_chunk_id_128(slice);
        protected.insert(id);
        chunk_refs.push(ColdChunkRef {
            id,
            len: slice.len() as u32,
        });
        chunk_slices.push((id, slice));
    }

    let mut wrote_any = false;
    for (id, slice) in chunk_slices {
        match chunk_store.ensure_persisted(id, slice, &protected) {
            Ok(true) => {
                wrote_any = true;
                if chunk_store.is_foreground_io_active() {
                    chunk_store.record_foreground_yield();
                    std::thread::sleep(COLD_CHUNK_FOREGROUND_YIELD);
                }
            }
            Ok(false) => {}
            Err(err) => {
                if wrote_any {
                    chunk_store.flush_pending_dir_sync();
                }
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = ARCHITECTURE,
                    "cold chunk store declined prefix chunk: {err}"
                );
                return ColdWriteOutcome::Failed(job.fingerprint);
            }
        }
    }
    if wrote_any {
        chunk_store.sync_dir();
    }

    let manifest = ColdSnapshotManifest {
        seq_len: job.snapshot.seq_len,
        total_bytes,
        chunks: chunk_refs,
    };
    ColdWriteOutcome::Ready(Box::new(ColdWriteReady {
        record_ns: job.record_ns,
        prefix_tokens: job.prefix_tokens,
        fingerprint: job.fingerprint,
        manifest,
        hot_depths: job.hot_depths,
        submitted_ms: job.submitted_ms,
    }))
}

fn submit_ready_cold_write(state: &mut DeepSeekV4ColdState, ready: ColdWriteReady) {
    state.in_flight_bg_writes.remove(&ready.fingerprint);
    if state
        .in_flight_writes
        .values()
        .any(|in_flight| *in_flight == ready.fingerprint)
    {
        return;
    }
    if state.persisted.contains(&ready.fingerprint)
        && state
            .tier
            .contains_record(&ready.record_ns, ready.prefix_tokens.len())
    {
        return;
    }

    let manifest_page: PageRef = Page::new(0, ready.manifest.to_bytes());
    // Deduplicated by `PageRef` pointer identity inside `RestorePoint::new`:
    // writes the manifest bytes ONCE on disk while matching arbitrary depth `N`.
    let pages: Vec<PageRef> = vec![manifest_page; ready.prefix_tokens.len()];
    let demand =
        RestorePoint::disk_demand_of(&ready.record_ns, ready.prefix_tokens.len(), &pages, None);

    let submit_res = (|| -> Result<(), ColdError> {
        let reservation = state.tier.reserve_evicting_with_policy(
            demand,
            EvictionPolicy {
                prefer_namespace: Some(&ready.record_ns),
                hot_depths: Some(&ready.hot_depths),
                allow_cold_only_eviction: false,
            },
        )?;
        let point = RestorePoint::new(&ready.record_ns, &ready.prefix_tokens, &pages, None, 1, 1)?;
        let request = state.tier.submit(point, reservation, ready.submitted_ms)?;
        state.in_flight_writes.insert(request, ready.fingerprint);
        Ok(())
    })();

    if let Err(err) = submit_res {
        if !cold_refusal_is_ordinary(&err) {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = ARCHITECTURE,
                "cold tier declined prefix: {err}"
            );
        }
    }
}

struct DeepSeekV4ColdState {
    tier: ColdTier,
    chunk_store: Arc<DeepSeekV4ColdChunkStore>,
    bg_writer: ColdBackgroundWriter,
    min_tokens: usize,
    outstanding_adopt: Option<OutstandingColdAdopt>,
    ready_restore: Option<ColdRestore>,
    in_flight_bg_writes: HashSet<ColdCheckpointFingerprint>,
    in_flight_writes: HashMap<u64, ColdCheckpointFingerprint>,
    persisted: HashSet<ColdCheckpointFingerprint>,
}

struct CachedPrefixEntry {
    namespace_hash: u64,
    tokens: Vec<u32>,
    snapshot: Arc<DeepSeekV4PrefixSnapshot>,
    last_used_at: Instant,
}

/// Bounded LRU host-RAM radix prefix cache for [`DeepSeekV4PrefixSnapshot`]
/// paired with immutable chunked [`ColdTier`] SSD persistence and foreground
/// I/O yield (`COLD_CHUNK_FOREGROUND_YIELD`).
struct DeepSeekV4PrefixCache {
    page_size: usize,
    hot_budget_bytes: usize,
    session_admission_bytes: usize,
    ttl: Duration,
    namespace: Namespace,
    namespace_hash: u64,
    live_bytes: usize,
    entries: VecDeque<CachedPrefixEntry>,
    cold: Option<DeepSeekV4ColdState>,
}

impl DeepSeekV4PrefixCache {
    #[allow(clippy::too_many_arguments)]
    fn open(
        cfg: &PrefixCacheConfig,
        cold_override: Option<&ColdCacheConfig>,
        model_key: &str,
        weights_key: &str,
        layout_key: &str,
        hot_budget_bytes: usize,
        context_tokens: usize,
    ) -> Result<Self, DeepSeekV4PrefixOpenError> {
        if cfg.salt.is_empty() {
            return Err(DeepSeekV4PrefixOpenError::InvalidConfig(
                "the namespace salt must not be empty".to_string(),
            ));
        }

        let effective_cold_dir = cold_override
            .map(|c| c.root.clone())
            .or_else(|| cfg.cold_dir.clone());
        let effective_cold_quota = cold_override.map(|c| c.disk_quota).or(cfg.cold_disk_quota);

        if let Some(dir) = &effective_cold_dir {
            if dir.as_os_str().is_empty() {
                return Err(DeepSeekV4PrefixOpenError::InvalidConfig(
                    "the cold tier directory must not be empty".to_string(),
                ));
            }
        }
        if effective_cold_quota == Some(0) {
            return Err(DeepSeekV4PrefixOpenError::InvalidConfig(
                "the cold tier disk quota must be at least 1 byte".to_string(),
            ));
        }
        if effective_cold_dir.is_none() && effective_cold_quota.is_some() {
            return Err(DeepSeekV4PrefixOpenError::InvalidConfig(
                "cold_disk_quota requires cold_dir to be set".to_string(),
            ));
        }

        let page_size = cfg.page_size.max(1);
        let session_admission_bytes =
            usize::try_from(cfg.admission_session_bytes).unwrap_or(usize::MAX);
        let namespace = Namespace::new(model_key, weights_key, layout_key).with_salt(&cfg.salt);
        let namespace_hash = stable_hash64(&cfg.salt, model_key, weights_key, layout_key);

        // Production contexts (`>= 4096`) keep the standard `MIN_RESTORE_TOKENS`
        // (`2048`) threshold; small-context models/fixtures whose entire window
        // cannot hold 2048 tokens scale the threshold down so cold persistence
        // remains physically reachable.
        let cold_min_tokens = if context_tokens >= MIN_RESTORE_TOKENS * 2 {
            MIN_RESTORE_TOKENS
        } else {
            (context_tokens / 64)
                .max(8)
                .min(context_tokens.saturating_sub(1).max(1))
        };

        let cold = match effective_cold_dir {
            None => None,
            Some(base_root) => {
                let scoped_root = base_root.join(NamespaceDigest::of(&namespace).as_hex());
                let disk_quota =
                    effective_cold_quota.unwrap_or(PrefixCacheConfig::DEFAULT_COLD_DISK_QUOTA);
                let chunk_dir = scoped_root.join("chunks");
                let chunk_store = Arc::new(
                    DeepSeekV4ColdChunkStore::open(chunk_dir, disk_quota)
                        .map_err(DeepSeekV4PrefixOpenError::InvalidConfig)?,
                );
                // `page_size(1).grid(1)` lets `ColdTier` persist exact arbitrary
                // depths (including odd `pos % 2 == 1` compressor carry and
                // partial `pos % 8 == 3` L20 candidate blocks) with 1 deduplicated
                // manifest `PageRef` per restore point.
                let cold_cfg = ColdConfig::builder()
                    .persistent_restore()
                    .root(scoped_root)
                    .disk_quota(disk_quota)
                    .queue_bytes(disk_quota.max(DEFAULT_QUEUE_BYTES))
                    .page_size(1)
                    .grid(1)
                    .min_tokens(cold_min_tokens)
                    .write_delay_ms(0)
                    .file_prepare(metal::io::configure_cold_file_nocache)
                    .build()
                    .map_err(|err| DeepSeekV4PrefixOpenError::InvalidConfig(err.to_string()))?;
                let tier = ColdTier::open(cold_cfg).map_err(DeepSeekV4PrefixOpenError::Cold)?;
                write_cold_scope_metadata(tier.config().root(), model_key);
                let bg_writer = ColdBackgroundWriter::spawn(Arc::clone(&chunk_store))
                    .map_err(DeepSeekV4PrefixOpenError::InvalidConfig)?;
                Some(DeepSeekV4ColdState {
                    tier,
                    chunk_store,
                    bg_writer,
                    min_tokens: cold_min_tokens,
                    outstanding_adopt: None,
                    ready_restore: None,
                    in_flight_bg_writes: HashSet::new(),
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

    fn cold_root(&self) -> Option<&Path> {
        self.cold.as_ref().and_then(|s| s.tier.root())
    }

    fn chunk_store(&self) -> Option<Arc<DeepSeekV4ColdChunkStore>> {
        self.cold.as_ref().map(|s| Arc::clone(&s.chunk_store))
    }

    fn live_bytes(&self) -> usize {
        self.live_bytes
    }

    fn hot_budget_bytes(&self) -> usize {
        self.hot_budget_bytes
    }

    fn poll_cold(&mut self, now_ms: u64) {
        let Some(state) = self.cold.as_mut() else {
            return;
        };
        for outcome in state.bg_writer.drain_outcomes() {
            match outcome {
                ColdWriteOutcome::Ready(ready) => submit_ready_cold_write(state, *ready),
                ColdWriteOutcome::Failed(fp) => {
                    state.in_flight_bg_writes.remove(&fp);
                }
            }
        }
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
        for outcome in state.bg_writer.shutdown_and_drain() {
            match outcome {
                ColdWriteOutcome::Ready(ready) => submit_ready_cold_write(&mut state, *ready),
                ColdWriteOutcome::Failed(fp) => {
                    state.in_flight_bg_writes.remove(&fp);
                }
            }
        }
        state.chunk_store.flush_pending_dir_sync();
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

    fn purge_expired(&mut self, now: Instant) {
        let ttl = self.ttl;
        let mut live_bytes = 0usize;
        self.entries.retain(|entry| {
            let keep = now.saturating_duration_since(entry.last_used_at) <= ttl;
            if keep {
                live_bytes = live_bytes.saturating_add(entry.snapshot.payload_bytes());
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
        allow_orphan_promote: bool,
    ) -> Option<(usize, Arc<DeepSeekV4PrefixSnapshot>)> {
        if !ready.is_hit() || !ready.is_verified() {
            return None;
        }
        let matched_depth = ready.depth();
        let serves_current = matched_depth > min_useful_depth
            && ready.namespace() == expected_record_ns
            && query_tokens.starts_with(ready.tokens());
        if !serves_current {
            if !allow_orphan_promote {
                // Active decode lanes are running: never run synchronous chunk SSD reads
                // or deserialization for a non-matching orphan on the inference thread.
                // Preserve the verified restore for the next matching or idle admission.
                if let Some(state) = self.cold.as_mut() {
                    if state.ready_restore.is_none() {
                        state.ready_restore = Some(ready);
                    }
                }
                return None;
            }
            // Idle admission: promote a valid, same-namespace orphaned restore into hot
            // RAM so subsequent prompts reuse it without repeating cold SSD reads, unless
            // it is already resident in RAM or exceeds the hot cache budget.
            let min_tokens = self.cold.as_ref()?.min_tokens;
            if ready.tokens().len() < min_tokens
                || self.hot_budget_bytes == 0
                || self.session_admission_bytes == 0
            {
                return None;
            }
            let own_ns = cold_record_namespace(&self.namespace, ready.tokens(), min_tokens);
            if ready.namespace() != &own_ns
                || self.entries.iter().any(|entry| {
                    entry.namespace_hash == self.namespace_hash && entry.tokens == ready.tokens()
                })
            {
                return None;
            }
        }
        let first_page = ready.pages().first()?;
        let manifest = match ColdSnapshotManifest::from_bytes(first_page.as_bytes()) {
            Ok(m) => m,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = ARCHITECTURE,
                    "ignoring corrupt cold manifest at depth {matched_depth}: {err}"
                );
                return None;
            }
        };
        if manifest.seq_len != matched_depth {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = ARCHITECTURE,
                "ignoring cold manifest seq_len ({}) != matched depth ({matched_depth})",
                manifest.seq_len
            );
            return None;
        }
        if !serves_current {
            // Skip chunk SSD reads when the serialized snapshot clearly exceeds the hot
            // cache / session admission budget (allowing small codec header overhead).
            const MANIFEST_HEADER_SLACK_BYTES: usize = 4096;
            let max_admissible = self
                .hot_budget_bytes
                .min(self.session_admission_bytes)
                .saturating_add(MANIFEST_HEADER_SLACK_BYTES);
            if manifest.total_bytes > max_admissible {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = ARCHITECTURE,
                    "skipping orphaned cold restore at depth {matched_depth}: {} B exceeds hot budget ({} B)",
                    manifest.total_bytes,
                    self.hot_budget_bytes.min(self.session_admission_bytes)
                );
                return None;
            }
        }
        let chunk_store = self.chunk_store()?;
        let mut assembled = Vec::with_capacity(manifest.total_bytes);
        for cref in &manifest.chunks {
            match chunk_store.load_chunk(cref.id, cref.len as usize) {
                Ok(chunk_bytes) => assembled.extend_from_slice(&chunk_bytes),
                Err(err) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = ARCHITECTURE,
                        "failing open on corrupt/missing cold chunk at depth {matched_depth}: {err}"
                    );
                    return None;
                }
            }
        }
        let snapshot = match DeepSeekV4PrefixSnapshot::from_bytes(&assembled) {
            Ok(s) => s,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = ARCHITECTURE,
                    "ignoring corrupt decoded cold snapshot at depth {matched_depth}: {err}"
                );
                return None;
            }
        };
        if snapshot.seq_len != matched_depth {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = ARCHITECTURE,
                "ignoring cold snapshot seq_len ({}) != matched depth ({matched_depth})",
                snapshot.seq_len
            );
            return None;
        }
        let snap_arc = Arc::new(snapshot);
        let promoted = self.insert_hot_only(ready.tokens().to_vec(), Arc::clone(&snap_arc), now);
        if !promoted && !serves_current {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = ARCHITECTURE,
                "dropping orphaned cold restore at depth {matched_depth}: hot insertion rejected ({} B vs hot_budget={} B, session_limit={} B)",
                snap_arc.payload_bytes(),
                self.hot_budget_bytes,
                self.session_admission_bytes
            );
        }
        if serves_current {
            Some((matched_depth, snap_arc))
        } else {
            None
        }
    }

    fn adopt_from_cold(
        &mut self,
        query_tokens: &[u32],
        min_useful_depth: usize,
        now: Instant,
        allow_blocking_wait: bool,
    ) -> Option<(usize, Arc<DeepSeekV4PrefixSnapshot>)> {
        let min_tokens = self.cold.as_ref()?.min_tokens;
        if query_tokens.len() < min_tokens {
            return None;
        }
        let cold_ns = cold_record_namespace(&self.namespace, query_tokens, min_tokens);
        let query_len = query_tokens.len();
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
            if let Some(hit) = self.decode_and_promote_cold(
                ready,
                &cold_ns,
                query_tokens,
                min_useful_depth,
                now,
                allow_blocking_wait,
            ) {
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
                            model = ARCHITECTURE,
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

        if !allow_blocking_wait {
            // Active decode lanes are running: never stall the continuous loop with
            // `std::thread::sleep` or orphan chunk SSD reads. The async restore (if
            // enqueued above) completes in the background and is picked up on a
            // subsequent poll/admission.
            self.poll_cold(cold_unix_ms());
            if let Some(ready) = self
                .cold
                .as_mut()
                .and_then(|state| state.ready_restore.take())
            {
                return self.decode_and_promote_cold(
                    ready,
                    &cold_ns,
                    query_tokens,
                    min_useful_depth,
                    now,
                    false,
                );
            }
            return None;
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
                    true,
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
    #[cfg(test)]
    fn match_longest(
        &mut self,
        prompt_tokens: &[u32],
    ) -> Option<(usize, Arc<DeepSeekV4PrefixSnapshot>)> {
        self.match_longest_with_cold_wait(prompt_tokens, true)
    }

    /// Match the longest valid cached prefix strictly shorter than `prompt_tokens.len()`.
    ///
    /// When `allow_blocking_cold_wait` is `false` (for example while active decode lanes
    /// are streaming in `run_continuous`), cold-tier restores are polled/enqueued
    /// asynchronously without sleeping on the inference thread.
    fn match_longest_with_cold_wait(
        &mut self,
        prompt_tokens: &[u32],
        allow_blocking_cold_wait: bool,
    ) -> Option<(usize, Arc<DeepSeekV4PrefixSnapshot>)> {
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

        if let Some(min_cold_tokens) = self.cold.as_ref().map(|s| s.min_tokens) {
            if max_reusable >= min_cold_tokens && best_len < max_reusable {
                if let Some(cold_hit) = self.adopt_from_cold(
                    &prompt_tokens[..max_reusable],
                    best_len,
                    now,
                    allow_blocking_cold_wait,
                ) {
                    return Some(cold_hit);
                }
            }
        }

        let idx = best_idx?;
        let mut hit = self.entries.remove(idx)?;
        hit.last_used_at = now;
        let snap = Arc::clone(&hit.snapshot);
        self.entries.push_back(hit);
        Some((best_len, snap))
    }

    /// Read-only longest-prefix probe for LPM burst grouping.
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
        snapshot: Arc<DeepSeekV4PrefixSnapshot>,
        now: Instant,
    ) -> bool {
        let bytes = snapshot.payload_bytes();
        if prefix_tokens.is_empty()
            || bytes == 0
            || bytes > self.hot_budget_bytes
            || bytes > self.session_admission_bytes
        {
            return false;
        }
        self.purge_expired(now);
        let ns = self.namespace_hash;

        // Replace only exact duplicate prefixes within the same namespace so
        // intermediate turn/stride checkpoints stay hot in RAM for diverging
        // sibling branches (bounded by `hot_budget_bytes` LRU eviction below).
        let mut live_bytes = 0usize;
        self.entries.retain(|entry| {
            let superseded = entry.namespace_hash == ns && entry.tokens == prefix_tokens;
            if !superseded {
                live_bytes = live_bytes.saturating_add(entry.snapshot.payload_bytes());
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
                .saturating_sub(evicted.snapshot.payload_bytes());
        }

        self.live_bytes = self.live_bytes.saturating_add(bytes);
        self.entries.push_back(CachedPrefixEntry {
            namespace_hash: ns,
            tokens: prefix_tokens,
            snapshot,
            last_used_at: now,
        });
        true
    }

    fn persist_to_cold_async(
        &mut self,
        prefix_tokens: &[u32],
        snapshot: &Arc<DeepSeekV4PrefixSnapshot>,
    ) {
        if self.cold.is_none() {
            return;
        }
        let now_ms = cold_unix_ms();
        self.poll_cold(now_ms);
        let min_tokens = match self.cold.as_ref() {
            Some(state) => state.min_tokens,
            None => return,
        };
        if prefix_tokens.len() < min_tokens {
            return;
        }
        let record_ns = cold_record_namespace(&self.namespace, prefix_tokens, min_tokens);
        let fingerprint = ColdCheckpointFingerprint::of(&record_ns, prefix_tokens);
        if let Some(state) = self.cold.as_mut() {
            if state.in_flight_bg_writes.contains(&fingerprint) {
                return;
            }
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

        let mut hot_depths: HashMap<NamespaceDigest, usize> = HashMap::new();
        for entry in &self.entries {
            if entry.tokens.len() < min_tokens {
                continue;
            }
            let entry_ns = cold_record_namespace(&self.namespace, &entry.tokens, min_tokens);
            let digest = NamespaceDigest::of(&entry_ns);
            hot_depths
                .entry(digest)
                .and_modify(|max_depth| *max_depth = (*max_depth).max(entry.tokens.len()))
                .or_insert(entry.tokens.len());
        }

        let job = ColdWriteJob {
            record_ns,
            prefix_tokens: prefix_tokens.to_vec(),
            fingerprint,
            snapshot: Arc::clone(snapshot),
            hot_depths,
            submitted_ms: now_ms,
        };
        if let Some(state) = self.cold.as_mut() {
            if state.bg_writer.try_enqueue(job) {
                state.in_flight_bg_writes.insert(fingerprint);
            }
        }
    }

    fn insert(&mut self, prefix_tokens: Vec<u32>, snapshot: Arc<DeepSeekV4PrefixSnapshot>) -> bool {
        let now = Instant::now();
        let inserted = self.insert_hot_only(prefix_tokens.clone(), Arc::clone(&snapshot), now);
        if inserted {
            self.persist_to_cold_async(&prefix_tokens, &snapshot);
        }
        inserted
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
                    .saturating_sub(evicted.snapshot.payload_bytes());
            }
        }
    }
}

impl Drop for DeepSeekV4PrefixCache {
    fn drop(&mut self) {
        self.shutdown_cold();
    }
}

/// Plan ordered prefix checkpoint depths strictly after `restored`.
///
/// Captures intermediate page-aligned checkpoints on long prompts PLUS the
/// exact final reusable depth (`prompt_tokens.len() - 1`) — including odd
/// `pos % 2 == 1` (`ratio = 2` compressor carry) and `pos % 8 == 3` (partial
/// `L20` candidate block) depths — so multi-turn continuations reuse 100% of
/// the prompt without rounding loss.
fn plan_deepseek_v4_checkpoint_depths(
    prompt_tokens: &[u32],
    turn_end_id: Option<u32>,
    assistant_turn_id: Option<u32>,
    restored: usize,
    page_size: usize,
) -> Vec<usize> {
    if prompt_tokens.len() < 2 {
        return Vec::new();
    }
    let page = page_size.max(1);
    let final_depth = prompt_tokens.len() - 1;
    if final_depth <= restored {
        return Vec::new();
    }

    let min_gap = MIN_TURN_CHECKPOINT_GAP_TOKENS.max(page);

    // Locate a trailing `<｜Assistant｜>` generation header closing the user
    // turn. Capturing `assistant_idx - 1` (1-token BPE-merge margin) ensures
    // single-turn tail-appended prompts (`prompt + "\nFollow-up..."`) reuse
    // ~100% of the prompt instead of falling back to the prior 512-token stride.
    let tail_window_start = prompt_tokens.len().saturating_sub(16);
    let stable_tail = assistant_turn_id.and_then(|asst_tok| {
        prompt_tokens[tail_window_start..]
            .iter()
            .rposition(|&tok| tok == asst_tok)
            .map(|rel| (tail_window_start + rel).saturating_sub(1))
            .filter(|&d| d >= min_gap && d > restored && d < final_depth)
    });

    let scan_limit = stable_tail.unwrap_or(final_depth);
    let mut candidates = Vec::new();
    if let Some(end_tok) = turn_end_id {
        for (idx, &tok) in prompt_tokens[..scan_limit].iter().enumerate() {
            if tok == end_tok {
                let depth = idx + 1;
                let prev = candidates.last().copied().unwrap_or(restored);
                if depth > restored
                    && depth < scan_limit
                    && depth.saturating_sub(prev) >= min_gap
                    && scan_limit.saturating_sub(depth) >= min_gap
                {
                    candidates.push(depth);
                }
            }
        }
    }

    let aligned_stride = (FALLBACK_CHECKPOINT_STRIDE_TOKENS / page)
        .max(1)
        .saturating_mul(page);
    let last_boundary = candidates.last().copied().unwrap_or(restored);
    if scan_limit.saturating_sub(last_boundary) > aligned_stride {
        let mut depth = ((last_boundary / aligned_stride) + 1).saturating_mul(aligned_stride);
        while depth < scan_limit && scan_limit.saturating_sub(depth) >= min_gap {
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
    if let Some(tail) = stable_tail {
        depths.push(tail);
    }
    depths.push(final_depth);
    depths.sort_unstable();
    depths.dedup();
    depths
}

// ---------------------------------------------------------------------------
// Deterministic CPU Sampler (Matching `sampling::reference` Contract)
// ---------------------------------------------------------------------------

struct DeepSeekV4Sampler {
    params: sampling::Params,
    banned: BTreeSet<u32>,
    seed: u64,
    vocab_size: usize,
    counts: Vec<u32>,
    window: VecDeque<u32>,
}

impl DeepSeekV4Sampler {
    fn new(vocab_size: usize) -> Self {
        Self {
            params: to_sampler_params(crate::sampling::NEUTRAL),
            banned: BTreeSet::new(),
            seed: 0,
            vocab_size,
            counts: vec![0u32; vocab_size],
            window: VecDeque::new(),
        }
    }

    fn reset(&mut self, params: sampling::Params, banned: BTreeSet<u32>, seed: u64) {
        self.params = params;
        self.banned = banned;
        self.seed = seed;
        self.counts.fill(0);
        self.window.clear();
    }

    fn push_history(&mut self, token: u32) {
        let limit = self.params.suffix_repetition_length;
        if limit == 0 {
            return;
        }
        let idx = token as usize;
        if idx < self.vocab_size {
            self.counts[idx] = self.counts[idx].saturating_add(1);
        }
        if limit != sampling::WHOLE_REQUEST {
            self.window.push_back(token);
            while self.window.len() > limit {
                if let Some(old) = self.window.pop_front() {
                    let old_idx = old as usize;
                    if old_idx < self.vocab_size {
                        self.counts[old_idx] = self.counts[old_idx].saturating_sub(1);
                    }
                }
            }
        }
    }

    fn sample(&self, logits: &[f32], step: u64) -> Result<u32, GenerationError> {
        let input = sampling::reference::Input {
            logits,
            counts: &self.counts,
            banned: &self.banned,
            params: self.params,
            seed: self.seed,
            step,
        };
        sampling::reference::sample(&input).map_err(|err| match err {
            sampling::reference::ReferenceError::NoCandidates => GenerationError::NoCandidates,
        })
    }

    fn is_greedy(&self) -> bool {
        self.params.temperature <= 0.0
    }

    fn banned_tokens_vec(&self) -> Vec<u32> {
        self.banned.iter().copied().collect()
    }

    /// Temporarily push `token` into the repetition-penalty history for
    /// speculative verification of subsequent rows, returning the evicted
    /// window token (if any) so [`Self::pop_speculative_history`] can restore
    /// the exact pre-verify state.
    fn push_speculative_history(&mut self, token: u32) -> Option<u32> {
        let limit = self.params.suffix_repetition_length;
        if limit == 0 {
            return None;
        }
        let idx = token as usize;
        if idx < self.vocab_size {
            self.counts[idx] = self.counts[idx].saturating_add(1);
        }
        if limit != sampling::WHOLE_REQUEST {
            self.window.push_back(token);
            if self.window.len() > limit {
                if let Some(old) = self.window.pop_front() {
                    let old_idx = old as usize;
                    if old_idx < self.vocab_size {
                        self.counts[old_idx] = self.counts[old_idx].saturating_sub(1);
                    }
                    return Some(old);
                }
            }
        }
        None
    }

    /// Undo a speculative history entry pushed by [`Self::push_speculative_history`].
    fn pop_speculative_history(&mut self, pushed: u32, evicted: Option<u32>) {
        let limit = self.params.suffix_repetition_length;
        if limit == 0 {
            return;
        }
        let idx = pushed as usize;
        if idx < self.vocab_size {
            self.counts[idx] = self.counts[idx].saturating_sub(1);
        }
        if limit != sampling::WHOLE_REQUEST {
            let _ = self.window.pop_back();
            if let Some(old) = evicted {
                self.window.push_front(old);
                let old_idx = old as usize;
                if old_idx < self.vocab_size {
                    self.counts[old_idx] = self.counts[old_idx].saturating_add(1);
                }
            }
        }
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
// Incremental UTF-8 + Stop-String Stream Assembler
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

struct DeepSeekV4TextStreamer {
    raw_bytes: Vec<u8>,
    decoded_cursor: usize,
    pending_text: String,
    stops: Vec<String>,
}

impl DeepSeekV4TextStreamer {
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
// Prompt Encoding (`encoding.py` + `GgufTokenizer`)
// ---------------------------------------------------------------------------

enum OwnedPromptSegment {
    Text(Vec<u32>),
    Image {
        preprocessed: PreprocessedDeepSeekV4Image,
        /// Populated lazily via [`DeepSeekV4VisionEncoder::encode_preprocessed`]
        /// only when this image is not fully covered by a restored prefix cache hit.
        embeddings_f32: Option<Vec<f32>>,
    },
}

impl OwnedPromptSegment {
    fn token_count(&self) -> usize {
        match self {
            Self::Text(tokens) => tokens.len(),
            Self::Image { preprocessed, .. } => preprocessed.grid.token_count,
        }
    }

    fn is_image(&self) -> bool {
        matches!(self, Self::Image { .. })
    }
}

struct PreparedDeepSeekV4Prompt {
    segments: Vec<OwnedPromptSegment>,
    prefix_keys: Vec<u32>,
    is_chat: bool,
    reasoning_effort: ReasoningEffort,
    request_starts_in_thinking: bool,
    has_visuals: bool,
}

fn request_has_visuals(request: &GenerationRequest) -> bool {
    request.messages.iter().any(|msg| {
        msg.content
            .parts()
            .iter()
            .any(|part| matches!(part, ContentPart::Visual(_)))
    })
}

fn lower_chat_message(msg: &Message) -> Result<ChatMessage, GenerationError> {
    let mut text = String::new();
    for part in msg.content.parts() {
        match part {
            ContentPart::Text(t) => text.push_str(t.as_str()),
            ContentPart::Visual(_) => {
                return Err(invalid(
                    "DeepSeek-V4.1-Flash vision is unavailable: no compatible deepseek41v mmproj loaded (or --no-vision is set)",
                ));
            }
        }
    }
    let role = match msg.role {
        Role::System => ChatRole::System,
        Role::User => ChatRole::User,
        Role::Assistant => ChatRole::Assistant,
        Role::Tool => ChatRole::Tool,
    };
    let tool_calls: Vec<ChatToolCall> = msg
        .tool_calls
        .iter()
        .map(|tc| ChatToolCall {
            id: tc.id.clone(),
            namespace: None,
            function: ChatToolFunction {
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            },
        })
        .collect();
    Ok(ChatMessage {
        role,
        content: text,
        reasoning_content: msg.reasoning_content.clone(),
        tool_calls,
        tool_call_id: msg.tool_call_id.clone(),
    })
}

fn validate_and_count_request_visuals(
    messages: &[Message],
    vision_available: bool,
    max_images: usize,
) -> Result<usize, GenerationError> {
    let mut image_count = 0usize;
    for (msg_idx, msg) in messages.iter().enumerate() {
        for (part_idx, part) in msg.content.parts().iter().enumerate() {
            let ContentPart::Visual(visual) = part else {
                continue;
            };
            if !vision_available {
                return Err(invalid(
                    "DeepSeek-V4.1-Flash vision is unavailable: no compatible deepseek41v mmproj loaded (or --no-vision is set)",
                ));
            }
            if visual.kind == VisualKind::FrameSequence {
                return Err(invalid(
                    "DeepSeek-V4.1-Flash vision supports static images only; video/frame sequences are unsupported",
                ));
            }
            if !matches!(msg.role, Role::User | Role::Tool) {
                return Err(invalid(format!(
                    "GenerationRequest.messages[{msg_idx}].content[{part_idx}]: DeepSeek-V4.1-Flash vision supports images in user and tool messages only"
                )));
            }
            if visual.frames.len() != 1 {
                return Err(invalid(format!(
                    "GenerationRequest.messages[{msg_idx}].content[{part_idx}] image must hold exactly 1 frame, got {}",
                    visual.frames.len()
                )));
            }
            match &visual.frames[0].source {
                VisualSource::Inline(bytes) if !bytes.is_empty() => {}
                VisualSource::Inline(_) => {
                    return Err(invalid(format!(
                        "GenerationRequest.messages[{msg_idx}].content[{part_idx}] carries empty image bytes"
                    )));
                }
                VisualSource::Reference(reference) => {
                    return Err(invalid(format!(
                        "GenerationRequest.messages[{msg_idx}].content[{part_idx}] carries unresolved visual reference '{reference}'; inline image bytes are required"
                    )));
                }
            }
            image_count += 1;
            if image_count > max_images {
                return Err(invalid(format!(
                    "too many images in request ({image_count}); at most {max_images} allowed"
                )));
            }
        }
    }
    Ok(image_count)
}

fn json_contains_placeholder(val: &JsonValue) -> bool {
    match val {
        JsonValue::String(s) => s.contains(IMAGE_PLACEHOLDER),
        JsonValue::Array(items) => items.iter().any(json_contains_placeholder),
        JsonValue::Object(map) => map
            .iter()
            .any(|(k, v)| k.contains(IMAGE_PLACEHOLDER) || json_contains_placeholder(v)),
        _ => false,
    }
}

fn json_contains_str(val: &JsonValue, needle: &str) -> bool {
    match val {
        JsonValue::String(s) => s.contains(needle),
        JsonValue::Array(items) => items.iter().any(|v| json_contains_str(v, needle)),
        JsonValue::Object(map) => map
            .iter()
            .any(|(k, v)| k.contains(needle) || json_contains_str(v, needle)),
        _ => false,
    }
}

fn escape_json_placeholder(val: &mut JsonValue, escape: &str) {
    match val {
        JsonValue::String(s) => {
            if s.contains(IMAGE_PLACEHOLDER) {
                *s = s.replace(IMAGE_PLACEHOLDER, escape);
            }
        }
        JsonValue::Array(items) => {
            for item in items {
                escape_json_placeholder(item, escape);
            }
        }
        JsonValue::Object(map) => {
            let has_placeholder_key = map.keys().any(|k| k.contains(IMAGE_PLACEHOLDER));
            if has_placeholder_key {
                let entries: Vec<(String, JsonValue)> = std::mem::take(map)
                    .into_iter()
                    .map(|(k, mut v)| {
                        let new_k = if k.contains(IMAGE_PLACEHOLDER) {
                            k.replace(IMAGE_PLACEHOLDER, escape)
                        } else {
                            k
                        };
                        escape_json_placeholder(&mut v, escape);
                        (new_k, v)
                    })
                    .collect();
                for (k, v) in entries {
                    map.insert(k, v);
                }
            } else {
                for v in map.values_mut() {
                    escape_json_placeholder(v, escape);
                }
            }
        }
        _ => {}
    }
}

fn message_contains_str(msg: &Message, needle: &str) -> bool {
    msg.content.parts().iter().any(|part| match part {
        ContentPart::Text(t) => t.as_str().contains(needle),
        ContentPart::Visual(_) => false,
    }) || msg
        .reasoning_content
        .as_deref()
        .is_some_and(|rc| rc.contains(needle))
        || msg
            .tool_calls
            .iter()
            .any(|tc| tc.name.contains(needle) || json_contains_str(&tc.arguments, needle))
}

fn choose_placeholder_escape(messages: &[&Message], tools_json: &[JsonValue]) -> Option<String> {
    let has_literal = messages
        .iter()
        .any(|m| message_contains_str(m, IMAGE_PLACEHOLDER))
        || tools_json.iter().any(json_contains_placeholder);
    if !has_literal {
        return None;
    }
    let mut counter = 0u64;
    loop {
        let candidate = format!("\u{E000}GENIE_IMG_LITERAL_{counter}\u{E000}");
        let collides = messages.iter().any(|m| message_contains_str(m, &candidate))
            || tools_json.iter().any(|t| json_contains_str(t, &candidate));
        if !collides {
            return Some(candidate);
        }
        counter += 1;
    }
}

fn escape_literal_placeholder(text: &str, escape: Option<&str>) -> String {
    match escape {
        Some(esc) if text.contains(IMAGE_PLACEHOLDER) => text.replace(IMAGE_PLACEHOLDER, esc),
        _ => text.to_string(),
    }
}

fn message_to_case_json<'a>(
    msg: &'a Message,
    placeholder_escape: Option<&str>,
) -> Result<(JsonValue, Vec<&'a [u8]>), GenerationError> {
    let mut obj = serde_json::Map::new();
    obj.insert(
        "role".to_string(),
        JsonValue::String(msg.role.as_str().to_string()),
    );

    let has_visual = msg
        .content
        .parts()
        .iter()
        .any(|part| matches!(part, ContentPart::Visual(_)));
    let mut images: Vec<&'a [u8]> = Vec::new();

    if has_visual {
        let mut blocks = Vec::with_capacity(msg.content.parts().len());
        for part in msg.content.parts() {
            match part {
                ContentPart::Text(t) => {
                    if !t.as_str().is_empty() {
                        let mut text_block = serde_json::Map::new();
                        text_block
                            .insert("type".to_string(), JsonValue::String("text".to_string()));
                        text_block.insert(
                            "text".to_string(),
                            JsonValue::String(escape_literal_placeholder(
                                t.as_str(),
                                placeholder_escape,
                            )),
                        );
                        blocks.push(JsonValue::Object(text_block));
                    }
                }
                ContentPart::Visual(visual) => {
                    let VisualSource::Inline(bytes) = &visual.frames[0].source else {
                        return Err(invalid(
                            "unresolved visual reference reached multimodal lowering",
                        ));
                    };
                    images.push(bytes.as_slice());
                    let mut img_block = serde_json::Map::new();
                    img_block.insert("type".to_string(), JsonValue::String("image".to_string()));
                    img_block.insert(
                        "source".to_string(),
                        JsonValue::String("inline".to_string()),
                    );
                    blocks.push(JsonValue::Object(img_block));
                }
            }
        }
        obj.insert("content".to_string(), JsonValue::Array(blocks));
    } else {
        let mut text = String::new();
        for part in msg.content.parts() {
            if let ContentPart::Text(t) = part {
                text.push_str(t.as_str());
            }
        }
        obj.insert(
            "content".to_string(),
            JsonValue::String(escape_literal_placeholder(&text, placeholder_escape)),
        );
    }

    if let Some(rc) = &msg.reasoning_content {
        obj.insert(
            "reasoning_content".to_string(),
            JsonValue::String(escape_literal_placeholder(rc, placeholder_escape)),
        );
    }
    if !msg.tool_calls.is_empty() {
        let calls: Vec<JsonValue> = msg
            .tool_calls
            .iter()
            .map(|tc| {
                let mut args = tc.arguments.clone();
                if let Some(esc) = placeholder_escape {
                    escape_json_placeholder(&mut args, esc);
                }
                let mut func = serde_json::Map::new();
                func.insert(
                    "name".to_string(),
                    JsonValue::String(escape_literal_placeholder(&tc.name, placeholder_escape)),
                );
                func.insert("arguments".to_string(), args);
                let mut call = serde_json::Map::new();
                call.insert("id".to_string(), JsonValue::String(tc.id.clone()));
                call.insert("function".to_string(), JsonValue::Object(func));
                JsonValue::Object(call)
            })
            .collect();
        obj.insert("tool_calls".to_string(), JsonValue::Array(calls));
    }
    if let Some(tool_call_id) = &msg.tool_call_id {
        obj.insert(
            "tool_call_id".to_string(),
            JsonValue::String(tool_call_id.clone()),
        );
    }

    Ok((JsonValue::Object(obj), images))
}

fn prepare_deepseek_v4_prompt(
    model: &DeepSeekV4FlashModel,
    vision_preprocess_cfg: Option<&DeepSeekV4VisionPreprocessConfig>,
    max_images: usize,
    request: &GenerationRequest,
    reasoning_effort: ReasoningEffort,
) -> Result<PreparedDeepSeekV4Prompt, GenerationError> {
    if let Some(raw_prompt) = &request.prompt {
        if request.messages.iter().any(|msg| {
            msg.content
                .parts()
                .iter()
                .any(|part| matches!(part, ContentPart::Visual(_)))
        }) {
            return Err(invalid(
                "raw prompt requests cannot also carry visual message parts",
            ));
        }
        let tokens = model
            .tokenizer()
            .encode(raw_prompt, true)
            .map_err(|err| GenerationError::Tokenizer(err.to_string()))?;
        if tokens.is_empty() {
            return Err(invalid("tokenized prompt is empty"));
        }
        return Ok(PreparedDeepSeekV4Prompt {
            prefix_keys: tokens.clone(),
            segments: vec![OwnedPromptSegment::Text(tokens)],
            is_chat: false,
            reasoning_effort,
            request_starts_in_thinking: false,
            has_visuals: false,
        });
    }

    let image_count = validate_and_count_request_visuals(
        &request.messages,
        vision_preprocess_cfg.is_some(),
        max_images,
    )?;

    if image_count == 0 {
        let mut lowered = Vec::with_capacity(request.messages.len());
        for msg in &request.messages {
            lowered.push(lower_chat_message(msg)?);
        }

        let tools: Vec<ToolDefinition> = if matches!(request.tool_choice, Some(ToolChoice::None)) {
            Vec::new()
        } else {
            request
                .tools
                .iter()
                .map(|t| {
                    let wire = t.to_wire_json();
                    let function = wire
                        .get("function")
                        .cloned()
                        .unwrap_or_else(|| JsonValue::Object(serde_json::Map::new()));
                    ToolDefinition {
                        tool_type: "function".to_string(),
                        function,
                    }
                })
                .collect()
        };

        let encode_opts = EncodePromptOptions {
            reasoning_effort,
            add_generation_prompt: true,
            add_bos: true,
            drop_thinking: true,
            tools,
            response_format: None,
        };
        let encoded = encode_chat_prompt(&lowered, &encode_opts)
            .map_err(|err| invalid(format!("DeepSeek-V4.1 prompt encoding failed: {err}")))?;
        let tokens = model
            .tokenizer()
            .encode(&encoded.prompt, false)
            .map_err(|err| GenerationError::Tokenizer(err.to_string()))?;
        if tokens.is_empty() {
            return Err(invalid("rendered chat prompt produced zero tokens"));
        }

        return Ok(PreparedDeepSeekV4Prompt {
            prefix_keys: tokens.clone(),
            segments: vec![OwnedPromptSegment::Text(tokens)],
            is_chat: true,
            reasoning_effort: encoded.reasoning_effort,
            request_starts_in_thinking: encoded.request_starts_in_thinking,
            has_visuals: false,
        });
    }

    if model.config().vocab_size >= VISUAL_PREFIX_KEY_TAG as usize {
        return Err(invalid(format!(
            "vocab_size ({}) overlaps synthetic visual prefix key tag",
            model.config().vocab_size
        )));
    }

    let preprocess_cfg = vision_preprocess_cfg.ok_or_else(|| {
        invalid(
            "DeepSeek-V4.1-Flash vision is unavailable: no compatible deepseek41v mmproj loaded",
        )
    })?;

    // Build message list in exact `encoding.py` order, mirroring `sort_wire_tool_results`
    // on consecutive `Role::Tool` messages so images inside reordered tool results
    // remain 1:1 aligned with their `<｜deepseek_image｜>` placeholders.
    let mut ordered_msgs: Vec<&Message> = Vec::with_capacity(request.messages.len());
    let mut last_tool_call_order: HashMap<&str, usize> = HashMap::new();
    let mut idx = 0usize;
    while idx < request.messages.len() {
        let msg = &request.messages[idx];
        if msg.role == Role::Assistant && !msg.tool_calls.is_empty() {
            last_tool_call_order.clear();
            for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
                if !tc.id.is_empty() {
                    last_tool_call_order.insert(tc.id.as_str(), tc_idx);
                }
            }
            ordered_msgs.push(msg);
            idx += 1;
        } else if msg.role == Role::Tool {
            let run_start = idx;
            while idx < request.messages.len() && request.messages[idx].role == Role::Tool {
                idx += 1;
            }
            let mut tool_run: Vec<&Message> = request.messages[run_start..idx].iter().collect();
            if tool_run.len() > 1 && !last_tool_call_order.is_empty() {
                tool_run.sort_by_key(|m| {
                    m.tool_call_id
                        .as_deref()
                        .and_then(|id| last_tool_call_order.get(id).copied())
                        .unwrap_or(0)
                });
            }
            ordered_msgs.extend(tool_run);
        } else {
            ordered_msgs.push(msg);
            idx += 1;
        }
    }

    let mut tools_json: Vec<JsonValue> = if matches!(request.tool_choice, Some(ToolChoice::None)) {
        Vec::new()
    } else {
        request
            .tools
            .iter()
            .map(crate::request::Tool::to_wire_json)
            .collect()
    };

    let placeholder_escape = choose_placeholder_escape(&ordered_msgs, &tools_json);
    if let Some(esc) = placeholder_escape.as_deref() {
        for tool in &mut tools_json {
            escape_json_placeholder(tool, esc);
        }
    }

    let mut json_messages =
        Vec::with_capacity(ordered_msgs.len() + usize::from(!tools_json.is_empty()));
    if !tools_json.is_empty() && ordered_msgs.first().is_none_or(|m| m.role != Role::System) {
        let mut sys = serde_json::Map::new();
        sys.insert("role".to_string(), JsonValue::String("system".to_string()));
        sys.insert("content".to_string(), JsonValue::String(String::new()));
        json_messages.push(JsonValue::Object(sys));
    }

    let mut raw_images: Vec<&[u8]> = Vec::with_capacity(image_count);
    for msg in ordered_msgs {
        let (json_msg, msg_images) = message_to_case_json(msg, placeholder_escape.as_deref())?;
        json_messages.push(json_msg);
        raw_images.extend(msg_images);
    }

    let mut case_obj = serde_json::Map::new();
    case_obj.insert("messages".to_string(), JsonValue::Array(json_messages));
    match reasoning_effort {
        ReasoningEffort::Disabled => {
            case_obj.insert(
                "thinking_mode".to_string(),
                JsonValue::String("chat".to_string()),
            );
        }
        ReasoningEffort::Numeric(level) => {
            case_obj.insert(
                "thinking_mode".to_string(),
                JsonValue::String("thinking".to_string()),
            );
            case_obj.insert(
                "reasoning_effort".to_string(),
                JsonValue::Number(level.into()),
            );
        }
    }
    if !tools_json.is_empty() {
        case_obj.insert("tools".to_string(), JsonValue::Array(tools_json));
    }

    let encoded = encode_case_json(&JsonValue::Object(case_obj), true).map_err(|err| {
        invalid(format!(
            "DeepSeek-V4.1 multimodal prompt encoding failed: {err}"
        ))
    })?;

    let text_chunks: Vec<&str> = encoded.prompt.split(IMAGE_PLACEHOLDER).collect();
    if text_chunks.len() != raw_images.len() + 1 {
        return Err(invalid(format!(
            "multimodal placeholder mismatch: prompt contained {} placeholders for {} images",
            text_chunks.len().saturating_sub(1),
            raw_images.len()
        )));
    }

    // Preprocess all images on CPU (validating headers, pixel limits, and exact
    // token counts + SHA-256 content digests) before running Metal ViT encoding.
    let max_decoded_bytes =
        usize::try_from(vision::decode::MAX_DECODED_BYTES).unwrap_or(usize::MAX);
    let mut preprocessed_images = Vec::with_capacity(raw_images.len());
    for (img_idx, raw_bytes) in raw_images.iter().enumerate() {
        let prepared = preprocess_encoded_image(raw_bytes, max_decoded_bytes, preprocess_cfg)
            .map_err(|err| {
                invalid(format!(
                    "image {img_idx} failed deepseek41v preprocessing: {err}"
                ))
            })?;
        preprocessed_images.push(prepared);
    }

    let mut segments = Vec::with_capacity(text_chunks.len() + preprocessed_images.len());
    let mut prefix_keys = Vec::new();
    let esc_opt = placeholder_escape.as_deref();
    for (chunk_text, prepared_img) in text_chunks.iter().zip(preprocessed_images) {
        if !chunk_text.is_empty() {
            let restored = match esc_opt {
                Some(esc) if chunk_text.contains(esc) => {
                    std::borrow::Cow::Owned(chunk_text.replace(esc, IMAGE_PLACEHOLDER))
                }
                _ => std::borrow::Cow::Borrowed(*chunk_text),
            };
            let toks = model
                .tokenizer()
                .encode(restored.as_ref(), false)
                .map_err(|err| GenerationError::Tokenizer(err.to_string()))?;
            if !toks.is_empty() {
                prefix_keys.extend_from_slice(&toks);
                segments.push(OwnedPromptSegment::Text(toks));
            }
        }
        let img_tokens = prepared_img.grid.token_count;
        for pos in 0..img_tokens {
            prefix_keys.push(synthetic_visual_prefix_key(
                &prepared_img.content_digest,
                pos,
            ));
        }
        segments.push(OwnedPromptSegment::Image {
            preprocessed: prepared_img,
            embeddings_f32: None,
        });
    }
    if let Some(&trailing) = text_chunks.last() {
        if !trailing.is_empty() {
            let restored = match esc_opt {
                Some(esc) if trailing.contains(esc) => {
                    std::borrow::Cow::Owned(trailing.replace(esc, IMAGE_PLACEHOLDER))
                }
                _ => std::borrow::Cow::Borrowed(trailing),
            };
            let toks = model
                .tokenizer()
                .encode(restored.as_ref(), false)
                .map_err(|err| GenerationError::Tokenizer(err.to_string()))?;
            if !toks.is_empty() {
                prefix_keys.extend_from_slice(&toks);
                segments.push(OwnedPromptSegment::Text(toks));
            }
        }
    }

    if prefix_keys.is_empty() {
        return Err(invalid("rendered multimodal prompt produced zero tokens"));
    }

    Ok(PreparedDeepSeekV4Prompt {
        segments,
        prefix_keys,
        is_chat: true,
        reasoning_effort: encoded.reasoning_effort,
        request_starts_in_thinking: encoded.request_starts_in_thinking,
        has_visuals: true,
    })
}

fn add_visual_checkpoint_depths(
    depths: &mut Vec<usize>,
    segments: &[OwnedPromptSegment],
    restored: usize,
    final_depth: usize,
) {
    let mut image_spans: Vec<(usize, usize)> = Vec::new();
    let mut cursor = 0usize;
    for seg in segments {
        let seg_end = cursor + seg.token_count();
        if seg.is_image() {
            image_spans.push((cursor, seg_end));
        }
        cursor = seg_end;
    }
    if image_spans.is_empty() {
        return;
    }
    // Drop any fallback/turn checkpoint that falls strictly inside an image
    // segment so every visual prefix-cache entry spans all `img_tokens >= 4`
    // independent 31-bit synthetic keys (>= 124 bits of collision resistance).
    depths.retain(|&depth| {
        !image_spans
            .iter()
            .any(|&(seg_start, seg_end)| depth > seg_start && depth < seg_end)
    });
    let mut added = false;
    for &(_, seg_end) in &image_spans {
        if seg_end > restored && seg_end < final_depth {
            depths.push(seg_end);
            added = true;
        }
    }
    if added {
        depths.sort_unstable();
        depths.dedup();
    }
}

fn slice_prompt_segment(
    segments: &[OwnedPromptSegment],
    hidden_size: usize,
    cursor: usize,
    max_end: usize,
) -> Result<(usize, DeepSeekV4InputSegment<'_>), GenerationError> {
    let mut seg_start = 0usize;
    for seg in segments {
        let seg_len = seg.token_count();
        let seg_end = seg_start + seg_len;
        if cursor < seg_end {
            let chunk_end = max_end.min(seg_end);
            let rel_start = cursor - seg_start;
            let rel_end = chunk_end - seg_start;
            return match seg {
                OwnedPromptSegment::Text(tokens) => Ok((
                    chunk_end,
                    DeepSeekV4InputSegment::Text(&tokens[rel_start..rel_end]),
                )),
                OwnedPromptSegment::Image {
                    embeddings_f32: Some(emb),
                    ..
                } => Ok((
                    chunk_end,
                    DeepSeekV4InputSegment::ImageEmbeddings {
                        embeddings_f32: &emb[rel_start * hidden_size..rel_end * hidden_size],
                        token_count: rel_end - rel_start,
                    },
                )),
                OwnedPromptSegment::Image {
                    embeddings_f32: None,
                    ..
                } => Err(GenerationError::Device(
                    "missing encoded vision embeddings for uncached image segment".to_string(),
                )),
            };
        }
        seg_start = seg_end;
    }
    Err(GenerationError::Device(format!(
        "prefill cursor {cursor} out of bounds for prompt segments"
    )))
}

fn next_text_prefetch_slice(
    segments: &[OwnedPromptSegment],
    cursor: usize,
    max_chunk: usize,
) -> Option<&[u32]> {
    let mut seg_start = 0usize;
    for seg in segments {
        let seg_end = seg_start + seg.token_count();
        if cursor < seg_end {
            return match seg {
                OwnedPromptSegment::Text(tokens) => {
                    let rel_start = cursor - seg_start;
                    let rel_end = tokens.len().min(rel_start + max_chunk);
                    Some(&tokens[rel_start..rel_end])
                }
                OwnedPromptSegment::Image { .. } => None,
            };
        }
        seg_start = seg_end;
    }
    None
}

fn build_next_engram_history_for_segment(
    state_history: &[i32],
    seg: DeepSeekV4InputSegment<'_>,
) -> Vec<i32> {
    const CAP: usize = 3;
    let mut next_hist = Vec::with_capacity(CAP);
    match seg {
        DeepSeekV4InputSegment::Text(tokens) => {
            if tokens.len() < CAP {
                let need = (CAP - tokens.len()).min(state_history.len());
                next_hist.extend_from_slice(&state_history[state_history.len() - need..]);
            }
            let start = tokens.len().saturating_sub(CAP);
            for &tk in &tokens[start..] {
                next_hist.push(i32::try_from(tk).unwrap_or(ENGRAM_DEAD_TOKEN));
            }
        }
        DeepSeekV4InputSegment::ImageEmbeddings { token_count, .. } => {
            let push_dead = token_count.min(CAP);
            if push_dead < CAP {
                let need = (CAP - push_dead).min(state_history.len());
                next_hist.extend_from_slice(&state_history[state_history.len() - need..]);
            }
            next_hist.extend(std::iter::repeat_n(ENGRAM_DEAD_TOKEN, push_dead));
        }
    }
    next_hist
}

fn map_vision_error(err: DeepSeekV4VisionError) -> GenerationError {
    match err {
        DeepSeekV4VisionError::Preprocess(e) => invalid(e.to_string()),
        DeepSeekV4VisionError::InvalidInput(msg) => invalid(msg),
        other => GenerationError::Device(other.to_string()),
    }
}

fn map_model_error_ref(err: &DeepSeekV4ModelError) -> GenerationError {
    match err {
        DeepSeekV4ModelError::InvalidInput(msg) => invalid(msg),
        DeepSeekV4ModelError::Tokenizer(err) => GenerationError::Tokenizer(err.to_string()),
        other => GenerationError::Device(other.to_string()),
    }
}

fn map_model_error(err: DeepSeekV4ModelError) -> GenerationError {
    map_model_error_ref(&err)
}

// ---------------------------------------------------------------------------
// Resident State & Continuous Batching Scheduler
// ---------------------------------------------------------------------------

/// Physical multi-lane verify batch cap (`Σ(k_i + 1) <= 16`) keeping target
/// MoE inside `ggml_moe_gemv_*_r16`'s FP32 GEMV tile width and bounding
/// speculative NVMe Engram read amplification.
const MAX_DSPARK_VERIFY_BATCH_TOKENS: usize = 16;

/// Environment variable overriding the physical UMA auto-admission gate for
/// speculative drafters (`GENIE_SPEC_FORCE=1`).
const SPEC_FORCE_ENV: &str = "GENIE_SPEC_FORCE";

fn spec_force_enabled() -> bool {
    std::env::var(SPEC_FORCE_ENV).is_ok_and(|raw| {
        let t = raw.trim();
        t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("yes")
    })
}

/// Fairly distribute the remaining verify-batch draft token budget across
/// concurrent lanes while keeping `Σ(k_i + 1) <= total_verify_budget` (`16`).
fn distribute_dspark_draft_budget(lane_caps: &[usize], total_verify_budget: usize) -> Vec<usize> {
    let c = lane_caps.len();
    let mut budgets = vec![0usize; c];
    let mut rem = total_verify_budget.saturating_sub(c);
    while rem > 0 {
        let mut progressed = false;
        for (idx, &cap) in lane_caps.iter().enumerate() {
            if rem == 0 {
                break;
            }
            if budgets[idx] < cap {
                budgets[idx] += 1;
                rem -= 1;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    budgets
}

struct DsparkRuntime {
    drafter: DsparkDrafter,
    free_draft_states: Vec<DsparkDraftState>,
    max_proposals: usize,
    min_proposals: usize,
    conf_threshold: f32,
}

impl DsparkRuntime {
    fn acquire_state(&mut self) -> Result<DsparkDraftState, GenerationError> {
        if let Some(mut st) = self.free_draft_states.pop() {
            st.reset();
            return Ok(st);
        }
        self.drafter
            .new_state()
            .map_err(|err| GenerationError::Device(err.to_string()))
    }

    fn recycle_state(&mut self, mut st: DsparkDraftState) {
        st.reset();
        self.free_draft_states.push(st);
    }

    const fn max_verify_tokens(&self) -> usize {
        self.max_proposals + 1
    }
}

struct PrefillingJob {
    job: Job,
    state: DeepSeekV4FlashState,
    draft_state: Option<DsparkDraftState>,
    sampler: DeepSeekV4Sampler,
    segments: Vec<OwnedPromptSegment>,
    prefix_keys: Vec<u32>,
    cursor: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    checkpoint_depths: Vec<usize>,
    checkpoint_idx: usize,
    max_new_tokens: Option<usize>,
    ignore_eos: bool,
    streamer: DeepSeekV4TextStreamer,
    thinking_budget: Option<ThinkingBudgetState>,
    pending_prefetch: Option<EngramPrefetchTicket>,
    enqueue_seq: u64,
    overtaken_completions: usize,
}

struct ActiveLane {
    job: Job,
    state: DeepSeekV4FlashState,
    draft_state: Option<DsparkDraftState>,
    pending_draft: Vec<u32>,
    sampler: DeepSeekV4Sampler,
    next_token: Option<u32>,
    pending_prefetch: Option<EngramPrefetchTicket>,
    step: u64,
    prompt_tokens_len: usize,
    generated_tokens: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    max_new_tokens: Option<usize>,
    ignore_eos: bool,
    streamer: DeepSeekV4TextStreamer,
    thinking_budget: Option<ThinkingBudgetState>,
    #[cfg(feature = "acceptance")]
    emitted_ids: Vec<u32>,
}

pub(crate) struct DeepSeekV4FlashResident {
    model: DeepSeekV4FlashModel,
    dspark: Option<DsparkRuntime>,
    vision_encoder: Option<DeepSeekV4VisionEncoder>,
    max_images: usize,
    swa_chunk_headroom: usize,
    free_states: Vec<DeepSeekV4FlashState>,
    free_samplers: Vec<DeepSeekV4Sampler>,
    prefix_cache: Option<Mutex<DeepSeekV4PrefixCache>>,
    hotset_tracker: Option<ExpertHotsetTracker>,
    planned_uma_bytes: u64,
    engram_budget_bytes: usize,
    memory_guard: MemoryGuard,
    latency_tracker: PrefillLatencyTracker,
    time_debt: TimeDebtController,
    next_enqueue_seq: u64,
    eos: BTreeSet<u32>,
    mask_eos_on_ignore_eos: bool,
    turn_end_id: Option<u32>,
    assistant_turn_id: Option<u32>,
    thinking_boundary: Option<ThinkingBoundary>,
    startup_overrides: SamplingOverrides,
    info: EngineInfo,
    #[cfg(test)]
    decode_forward_count: usize,
    #[cfg(test)]
    vision_encode_count: usize,
    #[cfg(test)]
    speculative_rounds: usize,
    #[cfg(test)]
    speculative_accepted_tokens: usize,
}

pub(crate) fn load_deepseek_v4_flash_with_pressure_and_options(
    path: &Path,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<Box<dyn Resident>, EngineError> {
    let resident = load_deepseek_v4_flash_resident(path, config, cold, pressure, options)?;
    Ok(Box::new(resident))
}

pub(crate) fn load_deepseek_v4_flash_resident(
    path: &Path,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<DeepSeekV4FlashResident, EngineError> {
    config.validate_vision_config()?;

    // Inspect GGUF metadata + exact UMA/NVMe sizes before allocating GPU resources.
    let shards = DeepSeekV4FlashWeights::open_shard_set(path, &config.extra_gguf_shards)
        .map_err(|err| EngineError::Model(err.to_string()))?;
    let ds_cfg = DeepSeekV4FlashConfig::from_shard_set(&shards)
        .map_err(|err| EngineError::Model(err.to_string()))?;
    let vocab_size = ds_cfg.vocab_size;

    config
        .overrides
        .validate_banned("EngineConfig.overrides", vocab_size)
        .map_err(|err| EngineError::InvalidConfig(err.to_string()))?;

    // Resolve optional `deepseek41v` `mmproj` before opening Metal so invalid
    // explicit `--mmproj` paths fail fast, vision kernels are precompiled only
    // when needed, and text-only mode pays zero vision UMA overhead.
    enum ResolvedMmproj {
        Disabled(&'static str),
        Selected { path: PathBuf },
    }

    let resolved_mmproj = if config.disable_vision {
        ResolvedMmproj::Disabled("disabled (--no-vision)")
    } else if let Some(explicit) = &config.mmproj_path {
        let meta = inspect_mmproj_gguf(explicit).map_err(|err| {
            EngineError::Model(format!("invalid --mmproj '{}': {err}", explicit.display()))
        })?;
        DeepSeekV4VisionConfig::from_mmproj_metadata(&meta, ds_cfg.hidden_size).map_err(|err| {
            EngineError::Model(format!(
                "incompatible --mmproj '{}': {err}",
                explicit.display()
            ))
        })?;
        metal::log_info!(
            metal::log::LogDomain::Engine,
            model = ARCHITECTURE,
            "loading explicit deepseek41v mmproj '{}' (precision={})",
            explicit.display(),
            meta.precision
        );
        ResolvedMmproj::Selected {
            path: explicit.clone(),
        }
    } else {
        match discover_compatible_mmproj(path, VISION_PROJECTOR_TYPE, ds_cfg.hidden_size)
            .map_err(|err| EngineError::Model(format!("mmproj auto-discovery failed: {err}")))?
        {
            MmprojDiscovery::Disabled => ResolvedMmproj::Disabled("no compatible mmproj"),
            MmprojDiscovery::Selected {
                path: discovered_path,
                precision,
                auto_selected_from,
            } => {
                if auto_selected_from > 1 {
                    metal::log_info!(
                        metal::log::LogDomain::Engine,
                        model = ARCHITECTURE,
                        "auto-selected deepseek41v mmproj '{}' (precision={}, from {} compatible candidates; override with --mmproj <path>)",
                        discovered_path.display(),
                        precision,
                        auto_selected_from
                    );
                } else {
                    metal::log_info!(
                        metal::log::LogDomain::Engine,
                        model = ARCHITECTURE,
                        "discovered deepseek41v mmproj '{}' (precision={})",
                        discovered_path.display(),
                        precision
                    );
                }
                ResolvedMmproj::Selected {
                    path: discovered_path,
                }
            }
        }
    };

    // Resolve optional DSpark GGUF drafter before opening Metal so explicit
    // invalid `--speculative <path.gguf>` fails fast, auto-discovered sidecars
    // obey ambiguity refusal + the physical UMA gate, and `dspark_weight_bytes`
    // is reserved out of UMA before planning `MoeSlotPool` residency.
    struct ResolvedDsparkCandidate {
        path: PathBuf,
        cfg: DsparkConfig,
        fail_open: bool,
        min_proposals: usize,
        max_proposals: usize,
        conf_threshold: f32,
    }

    let mut dspark_off_reason = "no drafter".to_string();
    let dspark_candidate: Option<ResolvedDsparkCandidate> = if options.disable_speculative {
        dspark_off_reason = "disabled (--no-speculative)".to_string();
        None
    } else if let Some(spec_cfg) = &config.speculative {
        let drafter_path = &spec_cfg.drafter;
        let parsed = if is_gguf_file_path(drafter_path) {
            validate_dspark_file_for_target(drafter_path, &ds_cfg)
        } else {
            Err(format!(
                "DeepSeek-V4.1-Flash speculative decoding requires a DSpark .gguf file, got '{}'",
                drafter_path.display()
            ))
        };
        match parsed {
            Ok(dspark_cfg) => {
                let max_p = spec_cfg
                    .max_proposals
                    .or(options.speculative_max_proposals)
                    .unwrap_or(dspark_cfg.block_size)
                    .clamp(1, dspark_cfg.block_size);
                let min_p = spec_cfg.min_proposals.clamp(1, max_p);
                let conf_t = spec_cfg.confidence_threshold.unwrap_or(0.0).max(0.0);
                Some(ResolvedDsparkCandidate {
                    path: drafter_path.clone(),
                    cfg: dspark_cfg,
                    fail_open: spec_cfg.fail_open,
                    min_proposals: min_p,
                    max_proposals: max_p,
                    conf_threshold: conf_t,
                })
            }
            Err(reason) => {
                if spec_cfg.fail_open {
                    metal::log_warn!(
                        metal::log::LogDomain::Speculative,
                        model = ARCHITECTURE,
                        "skipping auto-discovered DSpark drafter '{}': {reason}",
                        drafter_path.display()
                    );
                    dspark_off_reason = reason;
                    None
                } else {
                    return Err(EngineError::Model(reason));
                }
            }
        }
    } else {
        match discover_compatible_dspark(path, ds_cfg.hidden_size, ds_cfg.num_layers) {
            Ok(DsparkDiscovery::None) => None,
            Ok(DsparkDiscovery::Ambiguous { candidates, .. }) => {
                let names: Vec<String> =
                    candidates.iter().map(|p| p.display().to_string()).collect();
                metal::log_info!(
                    metal::log::LogDomain::Speculative,
                    model = ARCHITECTURE,
                    "multiple compatible DSpark GGUF candidates found ({}); skipping auto-load — pass --speculative <path.gguf> explicitly",
                    names.join(", ")
                );
                dspark_off_reason =
                    "ambiguous dspark sidecars (pass --speculative <path.gguf>)".to_string();
                None
            }
            Ok(DsparkDiscovery::Selected {
                path: discovered_path,
                ..
            }) => match validate_dspark_file_for_target(&discovered_path, &ds_cfg) {
                Ok(dspark_cfg) => {
                    let max_p = options
                        .speculative_max_proposals
                        .unwrap_or(dspark_cfg.block_size)
                        .clamp(1, dspark_cfg.block_size);
                    metal::log_info!(
                        metal::log::LogDomain::Speculative,
                        model = ARCHITECTURE,
                        "discovered compatible DSpark drafter '{}' (block_size={}, resident={} MiB)",
                        discovered_path.display(),
                        dspark_cfg.block_size,
                        dspark_cfg.mapped_file_bytes / (1024 * 1024)
                    );
                    Some(ResolvedDsparkCandidate {
                        path: discovered_path,
                        cfg: dspark_cfg,
                        fail_open: true,
                        min_proposals: 1,
                        max_proposals: max_p,
                        conf_threshold: 0.0,
                    })
                }
                Err(reason) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Speculative,
                        model = ARCHITECTURE,
                        "skipping incompatible DSpark sidecar '{}': {reason}",
                        discovered_path.display()
                    );
                    dspark_off_reason = reason;
                    None
                }
            },
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = ARCHITECTURE,
                    "DSpark auto-discovery failed ({err}); continuing without speculative decoding"
                );
                dspark_off_reason = format!("discovery failed: {err}");
                None
            }
        }
    };

    let max_lanes = config.max_concurrency.clamp(1, GROUP_LIMIT);
    let effective_context = config.context.min(ds_cfg.max_context_length).max(1);
    let swa_chunk_headroom = if effective_context >= 1024 {
        DSV4_MAX_PREFILL_CHUNK_ROWS
    } else {
        DEFAULT_SWA_CHUNK_HEADROOM.min(effective_context.max(1))
    };

    let backbone_weight_bytes = DeepSeekV4FlashConfig::backbone_weight_bytes(&shards);
    let engram_nvme_bytes = DeepSeekV4FlashConfig::engram_nvme_bytes(&shards);
    let session_bytes = ds_cfg.session_state_bytes(effective_context, swa_chunk_headroom);
    let active_sessions_bytes =
        usize::try_from(session_bytes.saturating_mul(max_lanes as u64)).unwrap_or(usize::MAX);

    // Open device once with all DeepSeek-V4.1-Flash Metal kernels (plus vision
    // and DSpark kernels when selected) so we can read exact
    // `recommended_max_working_set_bytes` before sizing the Engram LRU & MoeSlotPool.
    let mut kernels = deepseek_v4_flash::required_deepseek_v4_flash_kernels();
    {
        let mut seen: HashSet<&'static str> = kernels.iter().copied().collect();
        if matches!(resolved_mmproj, ResolvedMmproj::Selected { .. }) {
            for k in required_deepseek_v4_vision_kernels() {
                if seen.insert(k) {
                    kernels.push(k);
                }
            }
        }
        if dspark_candidate.is_some() {
            for k in required_dspark_kernels() {
                if seen.insert(k) {
                    kernels.push(k);
                }
            }
        }
    }
    let device = Arc::new(
        metal::nn::Device::open(&kernels).map_err(|err| EngineError::Device(err.to_string()))?,
    );
    let working_set_bytes = device.recommended_max_working_set_bytes();

    // Open the optional `deepseek41v` vision encoder before planning MoE slot pool
    // residency so its exact resident bytes are reserved out of UMA headroom.
    let (vision_encoder, mmproj_weight_bytes, vision_fingerprint, vision_summary) =
        match resolved_mmproj {
            ResolvedMmproj::Disabled(reason) => (
                None,
                0u64,
                None,
                VisionSummary::Off {
                    reason: reason.to_string(),
                },
            ),
            ResolvedMmproj::Selected { path: mmproj_path } => {
                if vocab_size >= VISUAL_PREFIX_KEY_TAG as usize {
                    return Err(EngineError::InvalidConfig(format!(
                        "vocab_size ({vocab_size}) overlaps synthetic visual prefix key tag"
                    )));
                }
                let encoder =
                    DeepSeekV4VisionEncoder::open(&device, &mmproj_path, ds_cfg.hidden_size)
                        .map_err(|err| match err {
                            DeepSeekV4VisionError::Gpu(g) => EngineError::Device(g.to_string()),
                            other => EngineError::Model(format!(
                                "failed to open deepseek41v mmproj '{}': {other}",
                                mmproj_path.display()
                            )),
                        })?;
                let bytes = encoder.resident_weight_bytes();
                let fp = derive_mmproj_fingerprint(&mmproj_path, encoder.precision()).map_err(
                    |err| {
                        EngineError::Model(format!(
                            "failed fingerprinting deepseek41v mmproj '{}': {err}",
                            mmproj_path.display()
                        ))
                    },
                )?;
                let summary = VisionSummary::Active {
                    precision: encoder.precision().name().to_string(),
                    resident_bytes: bytes,
                };
                (Some(encoder), bytes, Some(fp), summary)
            }
        };
    let mmproj_reserve_bytes = usize::try_from(mmproj_weight_bytes).unwrap_or(usize::MAX);

    // Physical UMA auto-admission gate for DSpark: admit iff reserving
    // `dspark_weight_bytes` keeps the backbone either FullResident (for ForceResident)
    // or eligible under `blocks::plan_moe_residency` (`GENIE_SPEC_FORCE=1` bypasses).
    let admitted_dspark: Option<ResolvedDsparkCandidate> = match dspark_candidate {
        None => None,
        Some(cand) => {
            let dspark_bytes = cand.cfg.mapped_file_bytes;
            let force_spec = spec_force_enabled();
            if force_spec || !cand.fail_open {
                if force_spec {
                    metal::log_info!(
                        metal::log::LogDomain::Speculative,
                        model = ARCHITECTURE,
                        "DSpark UMA admission gate bypassed via {SPEC_FORCE_ENV}=1 ({} MiB)",
                        dspark_bytes / (1024 * 1024),
                    );
                }
                Some(cand)
            } else {
                let non_expert_bytes =
                    usize::try_from(DeepSeekV4FlashConfig::non_expert_backbone_bytes(&shards))
                        .unwrap_or(usize::MAX);
                let dspark_bytes_usize = usize::try_from(dspark_bytes).unwrap_or(usize::MAX);
                let fixed_with_dspark = non_expert_bytes
                    .saturating_add(active_sessions_bytes)
                    .saturating_add(mmproj_reserve_bytes)
                    .saturating_add(dspark_bytes_usize);
                let layer_specs = ds_cfg.moe_layer_specs(&shards).unwrap_or_default();
                let recommended_max_working_set_bytes = device.recommended_max_working_set_bytes();
                let working_set_usize =
                    usize::try_from(recommended_max_working_set_bytes).unwrap_or(usize::MAX);
                let total_uma_bytes = metal::os::total_memory_bytes()
                    .unwrap_or_else(|| recommended_max_working_set_bytes.saturating_mul(4) / 3);
                let routed_expert_bytes: usize = layer_specs
                    .iter()
                    .map(|s| s.num_experts.saturating_mul(s.bytes_per_expert))
                    .fold(0usize, usize::saturating_add);

                let gate_err: Option<String> = match options.expert_residency {
                    ExpertResidencyPolicy::ForceResident => {
                        let required = fixed_with_dspark.saturating_add(routed_expert_bytes);
                        if required <= working_set_usize {
                            None
                        } else {
                            Some(format!(
                                "UMA gate: DSpark ({} MiB) + ForceResident backbone ({} MiB) exceeds budget ({} MiB); set {SPEC_FORCE_ENV}=1 to force",
                                dspark_bytes / (1024 * 1024),
                                (required.saturating_sub(dspark_bytes_usize)) / (1024 * 1024),
                                recommended_max_working_set_bytes / (1024 * 1024),
                            ))
                        }
                    }
                    policy => {
                        if layer_specs.is_empty() {
                            if fixed_with_dspark <= working_set_usize {
                                None
                            } else {
                                Some(format!(
                                    "UMA gate: DSpark ({} MiB) + backbone ({} MiB) exceeds budget ({} MiB); set {SPEC_FORCE_ENV}=1 to force",
                                    dspark_bytes / (1024 * 1024),
                                    (fixed_with_dspark.saturating_sub(dspark_bytes_usize))
                                        / (1024 * 1024),
                                    recommended_max_working_set_bytes / (1024 * 1024),
                                ))
                            }
                        } else {
                            match plan_moe_residency(&UmaResidencyInputs {
                                recommended_max_working_set_bytes,
                                total_uma_bytes,
                                fixed_non_expert_bytes: fixed_with_dspark,
                                shared_staging_bytes: 0,
                                layer_specs,
                                policy,
                            }) {
                                Ok(_) => None,
                                Err(err) => Some(format!(
                                    "UMA gate: DSpark ({} MiB) incompatible with MoE residency ({err}); set {SPEC_FORCE_ENV}=1 to force",
                                    dspark_bytes / (1024 * 1024),
                                )),
                            }
                        }
                    }
                };

                if let Some(reason) = gate_err {
                    metal::log_warn!(
                        metal::log::LogDomain::Speculative,
                        model = ARCHITECTURE,
                        "auto-DSpark skipped: {reason}"
                    );
                    dspark_off_reason = reason;
                    None
                } else {
                    Some(cand)
                }
            }
        }
    };
    let dspark_weight_bytes = admitted_dspark
        .as_ref()
        .map_or(0u64, |c| c.cfg.mapped_file_bytes);
    let dspark_reserve_bytes = usize::try_from(dspark_weight_bytes).unwrap_or(usize::MAX);
    let dspark_tap_layers = admitted_dspark
        .as_ref()
        .map_or_else(Vec::new, |c| c.cfg.target_layers.clone());

    let weights_key = derive_deepseek_v4_weights_key(path, &config.extra_gguf_shards);
    let cold_dir_path = cold.as_ref().map(|c| c.root.as_path()).or_else(|| {
        config
            .prefix_cache
            .as_ref()
            .and_then(|p| p.cold_dir.as_deref())
    });
    let startup_hotset = load_startup_hotset_profile(
        options.expert_residency,
        cold_dir_path,
        &[],
        &weights_key,
        ds_cfg.num_layers,
        ds_cfg.moe.num_experts,
        ds_cfg.moe.num_experts_used,
    );

    let initial_weight_estimate = match options.expert_residency {
        ExpertResidencyPolicy::CappedBytes(cap) => {
            DeepSeekV4FlashConfig::non_expert_backbone_bytes(&shards)
                .saturating_add(cap as u64)
                .min(backbone_weight_bytes)
        }
        _ => backbone_weight_bytes.min(working_set_bytes.saturating_mul(3) / 4),
    }
    .saturating_add(mmproj_weight_bytes)
    .saturating_add(dspark_weight_bytes);
    let pre_open_budgets = compute_unified_uma_budgets(
        working_set_bytes,
        initial_weight_estimate,
        session_bytes,
        max_lanes,
        engram_nvme_bytes,
        config.prefix_cache.as_ref(),
    );

    let open_opts = DeepSeekV4OpenOptions {
        extra_gguf_shards: config.extra_gguf_shards.clone(),
        engram_cache_bytes: pre_open_budgets.engram_cache_bytes,
        engram_pread_threads: DEFAULT_ENGRAM_PREAD_THREADS,
        tap_layers: dspark_tap_layers,
        max_batch_tokens: swa_chunk_headroom.max(max_lanes.max(MAX_DSPARK_VERIFY_BATCH_TOKENS)),
        expert_residency: options.expert_residency,
        fixed_non_expert_reserve_bytes: active_sessions_bytes
            .saturating_add(mmproj_reserve_bytes)
            .saturating_add(dspark_reserve_bytes),
        hotset_profile: startup_hotset.clone(),
        ..DeepSeekV4OpenOptions::default()
    };

    let model =
        DeepSeekV4FlashModel::open_with_device(device, path, open_opts).map_err(
            |err| match err {
                DeepSeekV4ModelError::Gpu(g) => EngineError::Device(g.to_string()),
                other => EngineError::Model(other.to_string()),
            },
        )?;

    // Open admitted DSpark drafter zero-copy onto the shared Metal device and target model.
    let (dspark_runtime, actual_dspark_bytes, speculative_summary) = match admitted_dspark {
        None => (
            None,
            0u64,
            SpeculativeSummary::Off {
                reason: dspark_off_reason,
            },
        ),
        Some(cand) => match DsparkDrafter::open(&cand.path, &model) {
            Ok(drafter) => {
                let bytes = drafter.config().mapped_file_bytes;
                let label = cand
                    .path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("dspark.gguf")
                    .to_string();
                let summary = SpeculativeSummary::Dspark {
                    drafter: label,
                    block_size: cand.max_proposals,
                    resident_bytes: bytes,
                };
                let initial_draft_state = drafter
                    .new_state()
                    .map_err(|err| EngineError::Device(err.to_string()))?;
                (
                    Some(DsparkRuntime {
                        drafter,
                        free_draft_states: vec![initial_draft_state],
                        max_proposals: cand.max_proposals,
                        min_proposals: cand.min_proposals,
                        conf_threshold: cand.conf_threshold,
                    }),
                    bytes,
                    summary,
                )
            }
            Err(err) => {
                if cand.fail_open {
                    let _ = model.set_hidden_state_tap_layers(&[]);
                    let reason = format!("failed to open auto-discovered DSpark drafter: {err}");
                    metal::log_warn!(
                        metal::log::LogDomain::Speculative,
                        model = ARCHITECTURE,
                        "{reason}"
                    );
                    (None, 0u64, SpeculativeSummary::Off { reason })
                } else {
                    return Err(EngineError::Model(format!(
                        "failed to open explicit DSpark drafter '{}': {err}",
                        cand.path.display()
                    )));
                }
            }
        },
    };

    // Recompute final budgets against actual GPU-resident weights (dense trunk +
    // `MoeSlotPool` when streamed, or full zero-copy backbone when resident, plus
    // resident `mmproj` and `DSpark` weight bytes when loaded).
    let total_resident_weight_bytes = model
        .resident_weight_bytes()
        .saturating_add(mmproj_weight_bytes)
        .saturating_add(actual_dspark_bytes);
    let budgets = compute_unified_uma_budgets(
        working_set_bytes,
        total_resident_weight_bytes,
        session_bytes,
        max_lanes,
        engram_nvme_bytes,
        config.prefix_cache.as_ref(),
    );
    if budgets.engram_cache_bytes < pre_open_budgets.engram_cache_bytes {
        let _ = model.shrink_engram_cache_to_bytes(budgets.engram_cache_bytes);
    }

    if config.gpu_keepalive {
        model
            .device()
            .start_gpu_keepalive()
            .map_err(|err| EngineError::Device(err.to_string()))?;
    }

    let initial_state = model
        .new_state_with_headroom(effective_context, swa_chunk_headroom)
        .map_err(|err| EngineError::Device(err.to_string()))?;
    let initial_sampler = DeepSeekV4Sampler::new(vocab_size);

    // Collect stop / EOS token IDs from GGUF tokenizer metadata.
    let tok = model.tokenizer();
    let mut eos = BTreeSet::new();
    if let Some(id) = tok.eos_token_id() {
        eos.insert(id);
    }
    if let Some(id) = tok.eot_token_id() {
        eos.insert(id);
    }
    let turn_end_id = tok.token_id(EOS_TOKEN).or_else(|| tok.eos_token_id());
    if let Some(id) = turn_end_id {
        eos.insert(id);
    }
    let assistant_turn_id = tok.token_id(ASSISTANT_TOKEN);

    let open_think_id = tok.token_id(THINK_START_TOKEN);
    let close_think_id = tok.token_id(THINK_END_TOKEN);
    let close_inject = tok
        .encode(&format!("\n{THINK_END_TOKEN}\n"), false)
        .unwrap_or_default();
    let thinking_boundary =
        ThinkingBoundary::from_deepseek_v4_flash(open_think_id, close_think_id, close_inject);

    let model_key = format!("{ARCHITECTURE}/{}", ds_cfg.num_layers);
    let layout_key = deepseek_v4_layout_tag_with_vision(
        &ds_cfg,
        vision_encoder
            .as_ref()
            .zip(vision_fingerprint.as_deref())
            .map(|(enc, fp)| (enc.config(), fp)),
    );

    let prefix_cache = match &config.prefix_cache {
        Some(pcfg) => {
            let cache = match DeepSeekV4PrefixCache::open(
                pcfg,
                cold.as_ref(),
                &model_key,
                &weights_key,
                &layout_key,
                budgets.hot_prefix_bytes,
                effective_context,
            ) {
                Ok(cache) => cache,
                Err(DeepSeekV4PrefixOpenError::Cold(cold_err))
                    if options.cold_dir_optional && (cold.is_some() || pcfg.cold_dir.is_some()) =>
                {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = ARCHITECTURE,
                        "default cold prefix cache unavailable ({cold_err}); continuing with hot tier only"
                    );
                    let mut fallback = pcfg.clone();
                    fallback.cold_dir = None;
                    fallback.cold_disk_quota = None;
                    DeepSeekV4PrefixCache::open(
                        &fallback,
                        None,
                        &model_key,
                        &weights_key,
                        &layout_key,
                        budgets.hot_prefix_bytes,
                        effective_context,
                    )
                    .map_err(|err| EngineError::InvalidConfig(err.to_string()))?
                }
                Err(DeepSeekV4PrefixOpenError::Cold(cold_err)) => {
                    return Err(EngineError::Model(format!(
                        "the cold tier refused an operation: {cold_err}"
                    )));
                }
                Err(DeepSeekV4PrefixOpenError::InvalidConfig(msg)) => {
                    return Err(EngineError::InvalidConfig(msg));
                }
            };
            Some(Mutex::new(cache))
        }
        None => None,
    };

    let cold_tier_summary = prefix_cache.as_ref().and_then(|mtx| {
        mtx.lock()
            .unwrap_or_else(|p| p.into_inner())
            .cold_root()
            .map(|p| p.display().to_string())
    });

    let full_attention_layers = ds_cfg.compress_ratios.iter().filter(|&&r| r != 0).count();
    let info = EngineInfo {
        hidden_size: ds_cfg.hidden_size,
        num_hidden_layers: ds_cfg.num_layers,
        full_attention_layers,
        vocab_size,
        context: effective_context,
        max_context: ds_cfg.max_context_length,
        queue_capacity: config.queue_capacity,
        max_concurrency: max_lanes,
        sampling: SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &config.overrides,
            &SamplingOverrides::default(),
        )
        .params,
        eos_token_ids: eos.iter().copied().collect(),
        device_name: model.device().name(),
    };

    let planned_uma_bytes = total_resident_weight_bytes
        .saturating_add(session_bytes.saturating_mul(max_lanes as u64))
        .saturating_add(budgets.engram_cache_bytes as u64)
        .saturating_add(budgets.hot_prefix_bytes as u64);

    let hotset_root = prefix_cache
        .as_ref()
        .and_then(|mtx| {
            mtx.lock()
                .unwrap_or_else(|p| p.into_inner())
                .cold_root()
                .map(Path::to_path_buf)
        })
        .or_else(|| cold_dir_path.map(Path::to_path_buf));
    let hotset_tracker = init_hotset_tracker_and_prewarm(
        ARCHITECTURE,
        model.is_moe_streamed(),
        options.expert_residency,
        hotset_root.as_deref(),
        &weights_key,
        Some((
            ds_cfg.num_layers,
            ds_cfg.moe.num_experts,
            ds_cfg.moe.num_experts_used,
        )),
        startup_hotset.as_ref(),
        |profile| {
            if startup_hotset.is_some() {
                0
            } else {
                model.prewarm_hotset_profile(profile)
            }
        },
    );

    let experts_summary = match model.residency_plan().mode {
        ExpertResidencyMode::FullResident => ExpertResidencySummary::Resident,
        ExpertResidencyMode::Streamed {
            resident_bytes,
            total_expert_bytes,
            slot_count,
        } => ExpertResidencySummary::Streamed {
            resident_bytes: resident_bytes as u64,
            total_expert_bytes: total_expert_bytes as u64,
            resident_slots: slot_count,
            total_experts: model.residency_plan().total_experts,
        },
    };

    let prefix_cache_summary = match &config.prefix_cache {
        Some(pcfg) => PrefixCacheSummary::On {
            page_size: pcfg.page_size,
            hot_budget_bytes: budgets.hot_prefix_bytes as u64,
            cold_tier: cold_tier_summary,
        },
        None => PrefixCacheSummary::Off,
    };

    StartupEntryLog {
        device: DeviceSummary::from_device(model.device()),
        model: ModelSummary {
            model_type: ARCHITECTURE.to_string(),
            topology: ModelTopology::SparseMoe,
            context: effective_context,
            concurrency: max_lanes,
        },
        precision: PrecisionSummary {
            weight_format: detect_weight_format(path),
            kv_format: "fp16-dsa".to_string(),
            activation_format: "f32".to_string(),
        },
        prefill_acceleration: PrefillAccelerationSummary::gpu_non_dense(),
        experts: Some(experts_summary),
        ple: Some(format_gguf_engram_summary(
            model.resident_weight_bytes(),
            model.weights().engram_nvme_bytes,
            budgets.engram_cache_bytes,
        )),
        speculative: speculative_summary,
        prefix_cache: prefix_cache_summary,
    }
    .emit_with_vision(Some(&vision_summary));

    let latency_tracker = PrefillLatencyTracker::new(DSV4_CONTENDED_DECODE_GAP_MS)
        .with_min_contended_rows(DSV4_MIN_CONTENDED_CHUNK_ROWS);

    Ok(DeepSeekV4FlashResident {
        model,
        dspark: dspark_runtime,
        vision_encoder,
        max_images: config.max_images,
        swa_chunk_headroom,
        free_states: vec![initial_state],
        free_samplers: vec![initial_sampler],
        prefix_cache,
        hotset_tracker,
        planned_uma_bytes,
        engram_budget_bytes: budgets.engram_cache_bytes,
        memory_guard: MemoryGuard::new(pressure),
        latency_tracker,
        time_debt: TimeDebtController::new(DEFAULT_DECODE_SHARE),
        next_enqueue_seq: 0,
        eos,
        mask_eos_on_ignore_eos: options.mask_eos_on_ignore_eos,
        turn_end_id,
        assistant_turn_id,
        thinking_boundary,
        startup_overrides: config.overrides.clone(),
        info,
        #[cfg(test)]
        decode_forward_count: 0,
        #[cfg(test)]
        vision_encode_count: 0,
        #[cfg(test)]
        speculative_rounds: 0,
        #[cfg(test)]
        speculative_accepted_tokens: 0,
    })
}

fn validate_dspark_file_for_target(
    dspark_path: &Path,
    target_cfg: &DeepSeekV4FlashConfig,
) -> Result<DsparkConfig, String> {
    // `inspect_dspark_gguf` validates GGUF header + architecture + basic invariants,
    // then `DsparkConfig::from_gguf` + `validate_against_target` checks exact
    // tensor dimensions (`markov_w1`, `target_layers`, `hidden_size`, `vocab_size`).
    let _ = inspect_dspark_gguf(dspark_path)
        .map_err(|err| format!("invalid DSpark GGUF '{}': {err}", dspark_path.display()))?;
    let file = deepseek_v4_flash::dspark::open_dspark_config(dspark_path)
        .map_err(|err| format!("invalid DSpark GGUF '{}': {err}", dspark_path.display()))?;
    file.validate_against_target(target_cfg).map_err(|err| {
        format!(
            "incompatible DSpark GGUF '{}': {err}",
            dspark_path.display()
        )
    })?;
    Ok(file)
}

impl DeepSeekV4FlashResident {
    fn begin_foreground_io(&self) -> Option<ColdForegroundIoGuard> {
        let cache_mtx = self.prefix_cache.as_ref()?;
        let store = cache_mtx
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .chunk_store()?;
        Some(store.begin_foreground_io())
    }

    fn acquire_state(&mut self) -> Result<DeepSeekV4FlashState, GenerationError> {
        if let Some(mut state) = self.free_states.pop() {
            state.reset();
            return Ok(state);
        }
        self.model
            .new_state_with_headroom(self.info.context, self.swa_chunk_headroom)
            .map_err(map_model_error)
    }

    fn acquire_sampler(&mut self) -> DeepSeekV4Sampler {
        self.free_samplers
            .pop()
            .unwrap_or_else(|| DeepSeekV4Sampler::new(self.info.vocab_size))
    }

    fn recycle(
        &mut self,
        mut state: DeepSeekV4FlashState,
        sampler: DeepSeekV4Sampler,
        draft_state: Option<DsparkDraftState>,
    ) {
        state.disarm_verify_rollback();
        state.reset();
        self.free_states.push(state);
        self.free_samplers.push(sampler);
        if let (Some(dspark), Some(ds)) = (self.dspark.as_mut(), draft_state) {
            dspark.recycle_state(ds);
        }
    }

    fn acquire_draft_state(&mut self) -> Result<Option<DsparkDraftState>, GenerationError> {
        match self.dspark.as_mut() {
            Some(dspark) => dspark.acquire_state().map(Some),
            None => Ok(None),
        }
    }

    fn inject_gpu_taps_single_lane(
        &self,
        draft_state: &mut DsparkDraftState,
        tok_offset: usize,
        token_count: usize,
        start_pos: usize,
    ) -> Result<(), GenerationError> {
        if token_count == 0 {
            return Ok(());
        }
        let Some(dspark) = &self.dspark else {
            return Ok(());
        };
        let enc = self
            .model
            .device()
            .encode()
            .map_err(|err| GenerationError::Device(err.to_string()))?;
        let inj_res = self.model.with_gpu_tap_buffers(|taps, _| {
            let mut lanes = [DsparkInjectLane {
                draft_state,
                tok_offset,
                token_count,
                start_pos,
            }];
            dspark
                .drafter
                .encode_inject_target_features_gpu(&enc, taps, &mut lanes)
        });
        inj_res.map_err(|err| GenerationError::Device(err.to_string()))?;
        enc.finish()
            .map_err(|err| GenerationError::Device(err.to_string()))?;
        Ok(())
    }

    /// Compute the maximum number of draft tokens `lane` may legally propose for
    /// its next verify round, clamped by `dspark.max_proposals`,
    /// `spec::block_loop::check_context_fit`, and `lane.max_new_tokens`.
    fn lane_max_draft_len(&self, lane: &ActiveLane) -> usize {
        let Some(dspark) = &self.dspark else {
            return 0;
        };
        let mut cap = dspark.max_proposals;
        let seq_pos = lane.state.seq_len();
        // Ensure `[anchor, draft_0..draft_{cap-1}]` (cap + 1 rows) fits within context
        // leaving room for at least the verify batch via `spec::block_loop::check_context_fit`.
        while cap > 0
            && spec::block_loop::check_context_fit(seq_pos as u64, cap + 1, self.info.context)
                .is_err()
        {
            cap -= 1;
        }
        if let Some(max_new) = lane.max_new_tokens {
            let rem = max_new.saturating_sub(lane.generated_tokens);
            // At most `rem - 1` draft tokens so `a + 1 <= rem` (when `rem <= 1`, baseline 0 drafts).
            cap = cap.min(rem.saturating_sub(1));
        }
        cap
    }

    /// Draft an initial block for one continuing lane right after prefill or
    /// thinking-budget closure injection.
    fn draft_single_lane_initial(&self, lane: &mut ActiveLane) -> Result<(), GenerationError> {
        lane.pending_draft.clear();
        let Some(dspark) = &self.dspark else {
            return Ok(());
        };
        let Some(anchor) = lane.next_token else {
            return Ok(());
        };
        let Some(draft_state) = lane.draft_state.as_ref() else {
            return Ok(());
        };
        let draft_len = self.lane_max_draft_len(lane);
        if draft_len < dspark.min_proposals {
            return Ok(());
        }
        let banned = lane.sampler.banned_tokens_vec();
        let req = DsparkDraftRequest {
            draft_state,
            anchor_token_id: anchor,
            draft_len,
            seq_pos: lane.state.seq_len(),
            conf_threshold: dspark.conf_threshold,
            banned_token_ids: &banned,
        };
        let mut outs = dspark
            .drafter
            .draft_block_batched(&self.model, &[req])
            .map_err(|err| GenerationError::Device(err.to_string()))?;
        if let Some(out) = outs.pop() {
            if out.tokens.len() >= dspark.min_proposals {
                lane.pending_draft = out.tokens;
            }
        }
        Ok(())
    }

    fn admit_job(&mut self, job: Job, allow_blocking_cold_wait: bool) -> Option<PrefillingJob> {
        job.mark_started();
        if job.is_cancelled() {
            job.finish(Outcome::new(FinishReason::Cancelled, 0, 0, None));
            return None;
        }
        let reasoning_effort = match job.request.validate_for_deepseek_v4_flash() {
            Ok(effort) => effort,
            Err(err) => {
                job.fail(err);
                return None;
            }
        };
        if let Err(err) = job
            .request
            .sampling
            .validate_banned("GenerationRequest.sampling", self.info.vocab_size)
        {
            job.fail(err);
            return None;
        }

        let vision_preprocess_cfg = self
            .vision_encoder
            .as_ref()
            .map(DeepSeekV4VisionEncoder::preprocess_config);
        let mut prepared = match prepare_deepseek_v4_prompt(
            &self.model,
            vision_preprocess_cfg.as_ref(),
            self.max_images,
            &job.request,
            reasoning_effort,
        ) {
            Ok(p) => p,
            Err(err) => {
                job.fail(err);
                return None;
            }
        };
        let prompt_len = prepared.prefix_keys.len();
        if prompt_len >= self.info.context {
            job.fail(GenerationError::PromptTooLong {
                prompt_tokens: prompt_len,
                context: self.info.context,
            });
            return None;
        }
        job.mark_admitted();

        let resolved = SamplingResolution::resolve(
            &job.request.sampling,
            &self.startup_overrides,
            &SamplingOverrides::default(),
        );
        let sampler_params = to_sampler_params(resolved.params);
        let seed = resolve_sampling_seed(job.request.seed);

        let mut state = match self.acquire_state() {
            Ok(s) => s,
            Err(err) => {
                job.fail(err);
                return None;
            }
        };
        let mut draft_state = match self.acquire_draft_state() {
            Ok(ds) => ds,
            Err(err) => {
                job.fail(err);
                self.free_states.push(state);
                return None;
            }
        };
        let mut sampler = self.acquire_sampler();
        let mut banned_set: BTreeSet<u32> = resolved.banned_tokens.into_iter().collect();
        if self.mask_eos_on_ignore_eos && job.request.ignore_eos {
            banned_set.extend(self.eos.iter().copied());
        }
        sampler.reset(sampler_params, banned_set, seed);
        for seg in &prepared.segments {
            if let OwnedPromptSegment::Text(toks) = seg {
                for &tok in toks {
                    sampler.push_history(tok);
                }
            }
        }

        let mut cached_tokens = 0usize;
        let mut checkpoint_depths = Vec::new();
        if let Some(cache_mtx) = &self.prefix_cache {
            let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            let page_size = cache.page_size;
            if let Some((depth, snap)) =
                cache.match_longest_with_cold_wait(&prepared.prefix_keys, allow_blocking_cold_wait)
            {
                if self
                    .model
                    .restore_prefix_snapshot(&mut state, &snap)
                    .is_ok()
                {
                    cached_tokens = depth;
                    if let (Some(dspark), Some(ds)) = (self.dspark.as_ref(), draft_state.as_mut()) {
                        match &snap.dspark_swa {
                            Some(ds_snap) => {
                                let _ = ds.restore_swa_snapshot(
                                    depth,
                                    ds_snap,
                                    &dspark.drafter.fingerprint(),
                                );
                            }
                            None => ds.reset_at_pos(depth),
                        }
                    }
                } else {
                    state.reset();
                    if let Some(ds) = draft_state.as_mut() {
                        ds.reset();
                    }
                }
            }
            checkpoint_depths = plan_deepseek_v4_checkpoint_depths(
                &prepared.prefix_keys,
                self.turn_end_id,
                self.assistant_turn_id,
                cached_tokens,
                page_size,
            );
            if prepared.has_visuals && prompt_len >= 2 {
                add_visual_checkpoint_depths(
                    &mut checkpoint_depths,
                    &prepared.segments,
                    cached_tokens,
                    prompt_len - 1,
                );
            }
        }

        // Encode only images that are NOT fully covered by the restored prefix
        // cache snapshot, skipping Metal ViT execution completely on cache hits.
        if prepared.has_visuals {
            let mut seg_start = 0usize;
            for seg in &mut prepared.segments {
                let seg_end = seg_start + seg.token_count();
                if let OwnedPromptSegment::Image {
                    preprocessed,
                    embeddings_f32,
                } = seg
                {
                    if seg_end > cached_tokens {
                        let encoder = match &self.vision_encoder {
                            Some(enc) => enc,
                            None => {
                                job.fail(invalid(
                                    "DeepSeek-V4.1-Flash vision is unavailable: no compatible deepseek41v mmproj loaded",
                                ));
                                self.recycle(state, sampler, draft_state);
                                return None;
                            }
                        };
                        let fg_guard = self.begin_foreground_io();
                        let encoded =
                            encoder.encode_preprocessed(self.model.device(), preprocessed);
                        drop(fg_guard);
                        match encoded {
                            Ok(emb) => {
                                *embeddings_f32 = Some(emb);
                                #[cfg(test)]
                                {
                                    self.vision_encode_count += 1;
                                }
                            }
                            Err(err) => {
                                job.fail(map_vision_error(err));
                                self.recycle(state, sampler, draft_state);
                                return None;
                            }
                        }
                    }
                }
                seg_start = seg_end;
            }
        }

        // Launch non-blocking Engram prefetch ONLY when the first uncached chunk is text.
        let pending_prefetch = next_text_prefetch_slice(
            &prepared.segments,
            cached_tokens,
            state.swa_max_chunk_tokens(),
        )
        .and_then(|slice| {
            self.model
                .prefetch_engram_tokens(slice, state.engram_history())
        });

        let thinking_budget = self.thinking_boundary.as_ref().and_then(|boundary| {
            let effective_enable = match prepared.reasoning_effort {
                ReasoningEffort::Disabled => Some(false),
                ReasoningEffort::Numeric(_) => job.request.enable_thinking,
            };
            if let Some(budget) = job.request.thinking_budget {
                Some(ThinkingBudgetState::new(
                    boundary.clone(),
                    budget,
                    prepared.request_starts_in_thinking,
                ))
            } else {
                boundary.build_budget_state(
                    prepared.is_chat,
                    effective_enable,
                    None,
                    &prepared.prefix_keys,
                )
            }
        });

        let stops = job.request.stop.clone().unwrap_or_default();
        Some(PrefillingJob {
            max_new_tokens: job.request.max_tokens.map(|m| m as usize),
            ignore_eos: job.request.ignore_eos,
            streamer: DeepSeekV4TextStreamer::new(stops),
            job,
            state,
            draft_state,
            sampler,
            segments: prepared.segments,
            prefix_keys: prepared.prefix_keys,
            cursor: cached_tokens,
            cached_tokens,
            cache_creation_tokens: 0,
            checkpoint_depths,
            checkpoint_idx: 0,
            thinking_budget,
            pending_prefetch,
            enqueue_seq: {
                let seq = self.next_enqueue_seq;
                self.next_enqueue_seq = self.next_enqueue_seq.saturating_add(1);
                seq
            },
            overtaken_completions: 0,
        })
    }

    /// Execute one chunked prefill step for `pre` using EWMA chunk sizing and
    /// cross-chunk Engram prefetch overlap. Promotes to `ActiveLane` when done.
    fn step_prefill(
        &mut self,
        mut pre: PrefillingJob,
        has_active_decode: bool,
        intake: &ContinuousIntake<'_>,
    ) -> Option<Result<ActiveLane, PrefillingJob>> {
        let prompt_len = pre.prefix_keys.len();
        if pre.job.is_cancelled() {
            if let Some(ticket) = pre.pending_prefetch.take() {
                let _ = ticket.wait();
            }
            let events = Arc::clone(&pre.job.events);
            pre.job
                .finish(Outcome::new(FinishReason::Cancelled, prompt_len, 0, None));
            intake.forget_job(&events);
            self.recycle(pre.state, pre.sampler, pre.draft_state);
            return None;
        }

        let swa_cap = pre.state.swa_max_chunk_tokens().max(1);
        let next_ckpt = pre
            .checkpoint_depths
            .get(pre.checkpoint_idx)
            .copied()
            .filter(|&d| d > pre.cursor && d < prompt_len);
        let chunk_rows = plan_contended_prefill_chunk_rows(
            &self.latency_tracker,
            pre.cursor,
            prompt_len,
            next_ckpt,
            None,
            DSV4_MIN_CONTENDED_CHUNK_ROWS.min(swa_cap),
            swa_cap,
            has_active_decode,
        )
        .max(1);

        // Honor any intermediate checkpoint boundary that falls inside this chunk
        // so snapshots capture exact state at planned depths (including `pos % 2 == 1`
        // and `pos % 8 == 3`).
        let mut target_end = prompt_len.min(pre.cursor + chunk_rows);
        if let Some(next_ckpt_depth) = next_ckpt {
            if next_ckpt_depth < target_end {
                target_end = next_ckpt_depth;
            }
        }

        // Await any in-flight Engram prefetch for THIS chunk before slicing/launching next.
        if let Some(ticket) = pre.pending_prefetch.take() {
            let _ = ticket.wait();
        }

        let hidden_size = self.info.hidden_size;
        let (seg_chunk_end, seg_slice) =
            match slice_prompt_segment(&pre.segments, hidden_size, pre.cursor, target_end) {
                Ok(v) => v,
                Err(err) => {
                    let events = Arc::clone(&pre.job.events);
                    pre.job.fail(err);
                    intake.forget_job(&events);
                    self.recycle(pre.state, pre.sampler, pre.draft_state);
                    return None;
                }
            };
        let slice_len = seg_slice.token_count();
        let is_final_chunk = seg_chunk_end == prompt_len;

        // Overlap non-blocking Engram prefetch for the NEXT chunk while GPU runs
        // this chunk, strictly skipping image segments and propagating `ENGRAM_DEAD_TOKEN`
        // across image boundaries.
        if !is_final_chunk {
            if let Some(next_slice) =
                next_text_prefetch_slice(&pre.segments, seg_chunk_end, swa_cap)
            {
                let next_hist =
                    build_next_engram_history_for_segment(pre.state.engram_history(), seg_slice);
                pre.pending_prefetch = self.model.prefetch_engram_tokens(next_slice, &next_hist);
            }
        }

        let kv_start = pre.state.seq_len();
        let t0 = Instant::now();
        let fg_guard = self.begin_foreground_io();

        let step_res = if !is_final_chunk {
            let mut lanes = [(&mut pre.state, seg_slice)];
            let res =
                self.model
                    .forward_batch_with_options(&mut lanes, DeepSeekV4LogitMode::None, false);
            if res.is_ok() {
                if let Some(ds) = pre.draft_state.as_mut() {
                    if let Err(err) = self.inject_gpu_taps_single_lane(ds, 0, slice_len, kv_start) {
                        drop(fg_guard);
                        if let Some(ticket) = pre.pending_prefetch.take() {
                            let _ = ticket.wait();
                        }
                        let events = Arc::clone(&pre.job.events);
                        pre.job.fail(err);
                        intake.forget_job(&events);
                        self.recycle(pre.state, pre.sampler, pre.draft_state);
                        return None;
                    }
                }
            }
            res
        } else {
            // Final prefill chunk: check immediate budget==0 closure injection.
            let immediate_inject = pre
                .thinking_budget
                .as_mut()
                .filter(|b| b.has_pending_close())
                .map(ThinkingBudgetState::take_pending_close)
                .unwrap_or_default();

            if !immediate_inject.is_empty() {
                if pre.cursor + slice_len + immediate_inject.len() > self.info.context {
                    drop(fg_guard);
                    let events = Arc::clone(&pre.job.events);
                    pre.job.finish(
                        Outcome::new(FinishReason::ContextFull, prompt_len, 0, None)
                            .with_cache_usage(pre.cached_tokens, pre.cache_creation_tokens),
                    );
                    intake.forget_job(&events);
                    self.recycle(pre.state, pre.sampler, pre.draft_state);
                    return None;
                }
                // Run prompt slice first, then feed injected close tokens.
                // `immediate_inject` tokens are pushed to sampler history once inside
                // `finalize_prefill_to_lane` via `emit_generated_token` before sampling
                // `first_out.logits`.
                let mut lanes = [(&mut pre.state, seg_slice)];
                let r1 = self.model.forward_batch_with_options(
                    &mut lanes,
                    DeepSeekV4LogitMode::None,
                    false,
                );
                match r1 {
                    Ok(_) => {
                        if let Some(ds) = pre.draft_state.as_mut() {
                            if let Err(err) =
                                self.inject_gpu_taps_single_lane(ds, 0, slice_len, kv_start)
                            {
                                drop(fg_guard);
                                let events = Arc::clone(&pre.job.events);
                                pre.job.fail(err);
                                intake.forget_job(&events);
                                self.recycle(pre.state, pre.sampler, pre.draft_state);
                                return None;
                            }
                        }
                        let inj_pos = kv_start + slice_len;
                        let mut inject_lanes = [(
                            &mut pre.state,
                            DeepSeekV4InputSegment::Text(immediate_inject.as_slice()),
                        )];
                        let r2 = self.model.forward_batch_with_options(
                            &mut inject_lanes,
                            DeepSeekV4LogitMode::LastTokenPerLane,
                            false,
                        );
                        if r2.is_ok() {
                            if let Some(ds) = pre.draft_state.as_mut() {
                                if let Err(err) = self.inject_gpu_taps_single_lane(
                                    ds,
                                    0,
                                    immediate_inject.len(),
                                    inj_pos,
                                ) {
                                    drop(fg_guard);
                                    let events = Arc::clone(&pre.job.events);
                                    pre.job.fail(err);
                                    intake.forget_job(&events);
                                    self.recycle(pre.state, pre.sampler, pre.draft_state);
                                    return None;
                                }
                            }
                        }
                        drop(fg_guard);
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
                        self.latency_tracker.observe_at_kv(
                            slice_len + immediate_inject.len(),
                            kv_start,
                            elapsed_ms,
                        );
                        if has_active_decode {
                            self.time_debt.record_contended_prefill(elapsed_ms);
                        }
                        return self.finalize_prefill_to_lane(pre, r2, immediate_inject, intake);
                    }
                    Err(err) => Err(err),
                }
            } else {
                let mut lanes = [(&mut pre.state, seg_slice)];
                let res = self.model.forward_batch_with_options(
                    &mut lanes,
                    DeepSeekV4LogitMode::LastTokenPerLane,
                    false,
                );
                if res.is_ok() {
                    if let Some(ds) = pre.draft_state.as_mut() {
                        if let Err(err) =
                            self.inject_gpu_taps_single_lane(ds, 0, slice_len, kv_start)
                        {
                            drop(fg_guard);
                            let events = Arc::clone(&pre.job.events);
                            pre.job.fail(err);
                            intake.forget_job(&events);
                            self.recycle(pre.state, pre.sampler, pre.draft_state);
                            return None;
                        }
                    }
                }
                res
            }
        };
        drop(fg_guard);

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.latency_tracker
            .observe_at_kv(slice_len, kv_start, elapsed_ms);
        if has_active_decode {
            self.time_debt.record_contended_prefill(elapsed_ms);
        }

        if !is_final_chunk {
            if let Err(err) = step_res {
                if let Some(ticket) = pre.pending_prefetch.take() {
                    let _ = ticket.wait();
                }
                let events = Arc::clone(&pre.job.events);
                pre.job.fail(map_model_error(err));
                intake.forget_job(&events);
                self.recycle(pre.state, pre.sampler, pre.draft_state);
                return None;
            }
            pre.cursor = seg_chunk_end;
            self.capture_reached_checkpoints(&mut pre);
            // If only the final 1 token remains after capturing `final_depth = prompt_len - 1`,
            // complete it immediately rather than returning to `prefill_queue` where `time_debt`
            // could starve a 99.9%-complete prompt behind 15+ decode rounds.
            if pre.cursor + 1 == prompt_len {
                return self.step_prefill(pre, has_active_decode, intake);
            }
            return Some(Err(pre));
        }

        self.finalize_prefill_to_lane(pre, step_res, Vec::new(), intake)
    }

    fn capture_reached_checkpoints(&self, pre: &mut PrefillingJob) {
        let Some(cache_mtx) = &self.prefix_cache else {
            return;
        };
        while let Some(&depth) = pre.checkpoint_depths.get(pre.checkpoint_idx) {
            if depth > pre.state.seq_len() {
                break;
            }
            pre.checkpoint_idx += 1;
            if depth != pre.state.seq_len() {
                continue;
            }
            if let Ok(mut snap) = self.model.capture_prefix_snapshot(&pre.state) {
                if let (Some(dspark), Some(ds)) = (self.dspark.as_ref(), pre.draft_state.as_ref()) {
                    if let Ok(ds_snap) = ds.capture_swa_snapshot(dspark.drafter.fingerprint()) {
                        snap = snap.with_dspark_swa(Some(ds_snap));
                    }
                }
                let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                if cache.insert(pre.prefix_keys[..depth].to_vec(), Arc::new(snap)) {
                    pre.cache_creation_tokens = depth.saturating_sub(pre.cached_tokens);
                }
            }
        }
    }

    fn finalize_prefill_to_lane(
        &mut self,
        mut pre: PrefillingJob,
        step_res: Result<Vec<deepseek_v4_flash::DeepSeekV4ForwardOutput>, DeepSeekV4ModelError>,
        immediate_inject: Vec<u32>,
        intake: &ContinuousIntake<'_>,
    ) -> Option<Result<ActiveLane, PrefillingJob>> {
        let mut outputs = match step_res {
            Ok(v) => v,
            Err(err) => {
                if let Some(ticket) = pre.pending_prefetch.take() {
                    let _ = ticket.wait();
                }
                let events = Arc::clone(&pre.job.events);
                pre.job.fail(map_model_error(err));
                intake.forget_job(&events);
                self.recycle(pre.state, pre.sampler, pre.draft_state);
                return None;
            }
        };
        let first_out = outputs.remove(0);

        let mut lane = ActiveLane {
            job: pre.job,
            state: pre.state,
            draft_state: pre.draft_state,
            pending_draft: Vec::new(),
            sampler: pre.sampler,
            next_token: None,
            pending_prefetch: None,
            step: 1,
            prompt_tokens_len: pre.prefix_keys.len(),
            generated_tokens: 0,
            cached_tokens: pre.cached_tokens,
            cache_creation_tokens: pre.cache_creation_tokens,
            max_new_tokens: pre.max_new_tokens,
            ignore_eos: pre.ignore_eos,
            streamer: pre.streamer,
            thinking_budget: pre.thinking_budget,
            #[cfg(feature = "acceptance")]
            emitted_ids: Vec::new(),
        };

        for &inj_tok in &immediate_inject {
            if let Some(done) = self.emit_generated_token(&mut lane, inj_tok, false, true) {
                self.finish_lane(lane, done, intake);
                return None;
            }
        }

        let first_tok = match lane.sampler.sample(&first_out.logits, 0) {
            Ok(tok) => tok,
            Err(err) => {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(err);
                intake.forget_job(&events);
                self.recycle(lane.state, lane.sampler, lane.draft_state);
                return None;
            }
        };

        if let Some(done) = self.emit_generated_token(&mut lane, first_tok, true, true) {
            self.finish_lane(lane, done, intake);
            return None;
        }

        if let Some(dspark) = &self.dspark {
            let max_verify = dspark.max_verify_tokens();
            if let Err(err) = lane
                .state
                .arm_verify_rollback(self.model.device(), max_verify)
            {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(GenerationError::Device(err.to_string()));
                intake.forget_job(&events);
                self.recycle(lane.state, lane.sampler, lane.draft_state);
                return None;
            }
            if let Err(err) = self.draft_single_lane_initial(&mut lane) {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(err);
                intake.forget_job(&events);
                self.recycle(lane.state, lane.sampler, lane.draft_state);
                return None;
            }
        }

        if let Some(next_tok) = lane.next_token {
            if lane.pending_draft.is_empty() {
                lane.pending_prefetch = self
                    .model
                    .prefetch_engram_tokens(&[next_tok], lane.state.engram_history());
            } else {
                let mut seq = Vec::with_capacity(1 + lane.pending_draft.len());
                seq.push(next_tok);
                seq.extend_from_slice(&lane.pending_draft);
                lane.pending_prefetch = self
                    .model
                    .prefetch_engram_tokens(&seq, lane.state.engram_history());
            }
        }
        Some(Ok(lane))
    }

    fn emit_generated_token(
        &mut self,
        lane: &mut ActiveLane,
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

        let piece_bytes = self
            .model
            .tokenizer()
            .decode_bytes(&[tok], true)
            .unwrap_or_default();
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
        if check_context_full && lane.state.seq_len() + 1 >= self.info.context {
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
                    return self.inject_thinking_closure(lane, Some(tok), &inject);
                }
            }
        }

        lane.next_token = Some(tok);
        None
    }

    fn inject_thinking_closure(
        &mut self,
        lane: &mut ActiveLane,
        prev_tok: Option<u32>,
        inject: &[u32],
    ) -> Option<(FinishReason, Option<String>)> {
        let extra = usize::from(prev_tok.is_some());
        let max_fit = self
            .info
            .context
            .saturating_sub(lane.state.seq_len() + extra);
        if max_fit == 0 {
            return Some((FinishReason::ContextFull, None));
        }
        let take_inj = inject.len().min(max_fit);
        let mut feed = Vec::with_capacity(extra + take_inj);
        if let Some(pt) = prev_tok {
            feed.push(pt);
        }
        feed.extend_from_slice(&inject[..take_inj]);

        for &itok in &inject[..take_inj] {
            if let Some(done) = self.emit_generated_token(lane, itok, false, true) {
                return Some(done);
            }
        }

        let was_armed = lane.state.is_verify_rollback_armed();
        if was_armed {
            lane.state.disarm_verify_rollback();
        }
        let step = lane.step;
        lane.step += 1;
        let feed_start_pos = lane.state.seq_len();
        let fg_guard = self.begin_foreground_io();
        let mut lanes = [(
            &mut lane.state,
            DeepSeekV4InputSegment::Text(feed.as_slice()),
        )];
        let res = self.model.forward_batch_with_options(
            &mut lanes,
            DeepSeekV4LogitMode::LastTokenPerLane,
            false,
        );
        if res.is_ok() {
            if let Some(ds) = lane.draft_state.as_mut() {
                if let Err(err) =
                    self.inject_gpu_taps_single_lane(ds, 0, feed.len(), feed_start_pos)
                {
                    drop(fg_guard);
                    lane.job.fail(err);
                    return Some((FinishReason::Cancelled, None));
                }
            }
        }
        drop(fg_guard);
        if was_armed {
            if let Some(dspark) = &self.dspark {
                if let Err(err) = lane
                    .state
                    .arm_verify_rollback(self.model.device(), dspark.max_verify_tokens())
                {
                    lane.job.fail(GenerationError::Device(err.to_string()));
                    return Some((FinishReason::Cancelled, None));
                }
            }
        }
        match res {
            Ok(mut out) => {
                let row = out.remove(0);
                match lane.sampler.sample(&row.logits, step) {
                    Ok(next_tok) => self.emit_generated_token(lane, next_tok, false, true),
                    Err(err) => {
                        lane.job.fail(err);
                        Some((FinishReason::Cancelled, None))
                    }
                }
            }
            Err(err) => {
                lane.job.fail(map_model_error(err));
                Some((FinishReason::Cancelled, None))
            }
        }
    }

    fn finish_lane(
        &mut self,
        mut lane: ActiveLane,
        reason_and_stop: (FinishReason, Option<String>),
        intake: &ContinuousIntake<'_>,
    ) {
        if let Some(ticket) = lane.pending_prefetch.take() {
            let _ = ticket.wait();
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
        self.recycle(lane.state, lane.sampler, lane.draft_state);
    }

    /// Advance all active decode lanes (`c = 1..=8`) in a single batched GPU
    /// forward step with non-blocking cross-step Engram prefetch overlap.
    fn step_decode_lanes(
        &mut self,
        active_lanes: &mut Vec<ActiveLane>,
        intake: &ContinuousIntake<'_>,
    ) {
        // Retire cancelled lanes before launching a GPU step.
        let mut i = active_lanes.len();
        while i > 0 {
            i -= 1;
            if active_lanes[i].job.is_cancelled() || active_lanes[i].next_token.is_none() {
                let lane = active_lanes.remove(i);
                self.finish_lane(lane, (FinishReason::Cancelled, None), intake);
            }
        }
        if active_lanes.is_empty() {
            return;
        }
        if self.dspark.is_some() {
            self.step_decode_lanes_dspark(active_lanes, intake);
            return;
        }

        let num_lanes = active_lanes.len().min(GROUP_LIMIT);
        let mut tok_slices: Vec<[u32; 1]> = Vec::with_capacity(num_lanes);
        let mut steps: Vec<u64> = Vec::with_capacity(num_lanes);
        for lane in active_lanes[..num_lanes].iter_mut() {
            if let Some(ticket) = lane.pending_prefetch.take() {
                let _ = ticket.wait();
            }
            let tok = lane.next_token.expect("checked Some above");
            tok_slices.push([tok]);
            steps.push(lane.step);
            lane.step += 1;
        }

        let t0 = Instant::now();
        let fg_guard = self.begin_foreground_io();
        let batch_res = {
            let mut batch: Vec<(&mut DeepSeekV4FlashState, &[u32])> = Vec::with_capacity(num_lanes);
            for (lane, tok_arr) in active_lanes[..num_lanes].iter_mut().zip(tok_slices.iter()) {
                batch.push((&mut lane.state, &tok_arr[..]));
            }
            self.model
                .forward_batch(&mut batch, DeepSeekV4LogitMode::LastTokenPerLane)
        };
        drop(fg_guard);

        let round_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.latency_tracker.observe_decode_round_ms(round_ms);
        self.time_debt.record_decode_round(round_ms);
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
        }

        let outputs = match batch_res {
            Ok(v) => v,
            Err(err) => {
                for _ in 0..num_lanes {
                    let lane = active_lanes.remove(0);
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(map_model_error_ref(&err));
                    intake.forget_job(&events);
                    self.recycle(lane.state, lane.sampler, lane.draft_state);
                }
                return;
            }
        };

        let mut drawn: Vec<(usize, Result<u32, GenerationError>)> = Vec::with_capacity(num_lanes);
        for (idx, (out, step)) in outputs.iter().zip(steps.iter()).enumerate() {
            let res = active_lanes[idx].sampler.sample(&out.logits, *step);
            drawn.push((idx, res));
        }

        // Process in reverse index order so `remove(idx)` preserves earlier indices.
        for (idx, res) in drawn.into_iter().rev() {
            match res {
                Ok(tok) => {
                    let maybe_done =
                        self.emit_generated_token(&mut active_lanes[idx], tok, true, true);
                    if let Some(done_reason) = maybe_done {
                        let lane = active_lanes.remove(idx);
                        self.finish_lane(lane, done_reason, intake);
                    } else if let Some(next_tok) = active_lanes[idx].next_token {
                        active_lanes[idx].pending_prefetch = self.model.prefetch_engram_tokens(
                            &[next_tok],
                            active_lanes[idx].state.engram_history(),
                        );
                    }
                }
                Err(err) => {
                    let lane = active_lanes.remove(idx);
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(err);
                    intake.forget_job(&events);
                    self.recycle(lane.state, lane.sampler, lane.draft_state);
                }
            }
        }
    }

    /// 2-submit batched DSpark speculative decode step (`c = 1..=8`):
    ///
    /// 1. **Submit 1 (Target Verify)**: run one batched target forward over
    ///    `[anchor, draft_0..draft_{k-1}]` for all active lanes (`Σ(k_i + 1) <= 16`)
    ///    with per-layer `ratio = 2` verify carry capture armed and zero host tap
    ///    readback.
    /// 2. **Host Verification (`sampling::verify_match`)**: lossless draw-and-match
    ///    at `(seed, base_step + i)` across both `temp == 0` and `temp > 0` with
    ///    exact penalty overlays, `mask_eos_on_ignore_eos`, and intra-block early
    ///    termination (`EOS`, stop strings, `max_tokens`, context limit, and
    ///    `ThinkingStepOutcome::TriggerClose`).
    /// 3. **Submit 2 (Rollback + GPU Tap Inject + Next-Round Batched Draft)**:
    ///    single command buffer rolling back target states to exact `committed_count`,
    ///    injecting committed target taps from GPU scratch into every continuing
    ///    lane's DSpark SWA ring (including baseline-fallback lanes), and drafting
    ///    the next speculative block across all eligible continuing lanes.
    fn step_decode_lanes_dspark(
        &mut self,
        active_lanes: &mut Vec<ActiveLane>,
        intake: &ContinuousIntake<'_>,
    ) {
        let mut num_lanes = active_lanes.len().min(GROUP_LIMIT);
        let (max_verify_tokens, min_proposals, conf_threshold) = {
            let dspark = self.dspark.as_ref().expect("dspark checked Some");
            (
                dspark.max_verify_tokens(),
                dspark.min_proposals,
                dspark.conf_threshold,
            )
        };

        // Clamp ready draft tokens across concurrent lanes to physical `Σ(k_i + 1) <= 16`
        // and `spec::block_loop::check_context_fit`.
        let lane_ready_caps: Vec<usize> = active_lanes[..num_lanes]
            .iter()
            .map(|lane| {
                let cap = self.lane_max_draft_len(lane).min(lane.pending_draft.len());
                if cap < min_proposals {
                    0
                } else {
                    cap
                }
            })
            .collect();
        let mut verify_draft_lens =
            distribute_dspark_draft_budget(&lane_ready_caps, MAX_DSPARK_VERIFY_BATCH_TOKENS);

        let mut verify_seqs: Vec<Vec<u32>> = Vec::with_capacity(num_lanes);
        let mut start_positions: Vec<usize> = Vec::with_capacity(num_lanes);
        let mut tok_offsets: Vec<usize> = Vec::with_capacity(num_lanes);
        // Pre-arm per-lane verify rollback before consuming any lane's pending
        // draft or Engram prefetch so an allocation failure on one lane never
        // drops already-drafted tokens for healthy sibling lanes.
        let mut armed_draft_lens: Vec<usize> = Vec::with_capacity(num_lanes);
        let mut idx = 0usize;
        while idx < num_lanes {
            let k = verify_draft_lens[idx];
            if let Err(err) = active_lanes[idx]
                .state
                .arm_verify_rollback(self.model.device(), max_verify_tokens.max(1 + k))
            {
                let lane = active_lanes.remove(idx);
                verify_draft_lens.remove(idx);
                num_lanes -= 1;
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(GenerationError::Device(err.to_string()));
                intake.forget_job(&events);
                self.recycle(lane.state, lane.sampler, lane.draft_state);
                continue;
            }
            armed_draft_lens.push(k);
            idx += 1;
        }
        if num_lanes == 0 {
            return;
        }

        let mut total_verify_tokens = 0usize;
        for idx in 0..num_lanes {
            let lane = &mut active_lanes[idx];
            if let Some(ticket) = lane.pending_prefetch.take() {
                let _ = ticket.wait();
            }
            let anchor = lane.next_token.expect("checked Some above");
            let k = armed_draft_lens[idx];
            let mut seq = Vec::with_capacity(1 + k);
            seq.push(anchor);
            seq.extend_from_slice(&lane.pending_draft[..k]);
            lane.pending_draft.clear();
            start_positions.push(lane.state.seq_len());
            tok_offsets.push(total_verify_tokens);
            total_verify_tokens += seq.len();
            verify_seqs.push(seq);
        }

        // Submit 1: Batched Target Verify (`readback_taps_to_host = false`).
        let t0 = Instant::now();
        let fg_guard = self.begin_foreground_io();
        let batch_res = {
            let mut batch: Vec<(&mut DeepSeekV4FlashState, DeepSeekV4InputSegment<'_>)> =
                Vec::with_capacity(num_lanes);
            for (lane, seq) in active_lanes[..num_lanes].iter_mut().zip(verify_seqs.iter()) {
                batch.push((
                    &mut lane.state,
                    DeepSeekV4InputSegment::Text(seq.as_slice()),
                ));
            }
            self.model
                .forward_batch_with_options(&mut batch, DeepSeekV4LogitMode::AllTokens, false)
        };
        drop(fg_guard);

        let outputs = match batch_res {
            Ok(v) => v,
            Err(err) => {
                for _ in 0..num_lanes {
                    let lane = active_lanes.remove(0);
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(map_model_error_ref(&err));
                    intake.forget_job(&events);
                    self.recycle(lane.state, lane.sampler, lane.draft_state);
                }
                return;
            }
        };

        // Host Verification (`sampling::verify_match`) + intra-block early termination.
        let vocab = self.info.vocab_size;
        let empty_stops = BTreeSet::new();
        struct LaneRoundOutcome {
            committed_count: usize,
            done_reason: Option<(FinishReason, Option<String>)>,
            failed_err: Option<GenerationError>,
            pending_close: Option<(Option<u32>, Vec<u32>)>,
        }
        let mut outcomes: Vec<LaneRoundOutcome> = Vec::with_capacity(num_lanes);

        for idx in 0..num_lanes {
            let proposals = &verify_seqs[idx][1..];
            let k = proposals.len();
            let logits_all = &outputs[idx].logits;
            let base_step = active_lanes[idx].step;
            let ignore_eos = active_lanes[idx].ignore_eos;
            let stop_set = if ignore_eos { &empty_stops } else { &self.eos };

            // Draw rows lazily with exact accepted-prefix penalty overlay.
            let mut draws: Vec<RowDraw> = Vec::with_capacity(k + 1);
            let mut undo_log: Vec<(u32, Option<u32>)> = Vec::with_capacity(k);
            let mut sample_err: Option<GenerationError> = None;
            let is_greedy = active_lanes[idx].sampler.is_greedy();

            for row in 0..=k {
                let row_logits = &logits_all[row * vocab..(row + 1) * vocab];
                match active_lanes[idx]
                    .sampler
                    .sample(row_logits, base_step + row as u64)
                {
                    Ok(tok) => {
                        draws.push(if is_greedy {
                            RowDraw::argmax(tok)
                        } else {
                            RowDraw::sampled(tok)
                        });
                        if row < k && tok == proposals[row] && !stop_set.contains(&tok) {
                            let evicted = active_lanes[idx].sampler.push_speculative_history(tok);
                            undo_log.push((tok, evicted));
                        } else {
                            break;
                        }
                    }
                    Err(err) => {
                        sample_err = Some(err);
                        break;
                    }
                }
            }
            for (pushed, evicted) in undo_log.into_iter().rev() {
                active_lanes[idx]
                    .sampler
                    .pop_speculative_history(pushed, evicted);
            }

            if let Some(err) = sample_err {
                outcomes.push(LaneRoundOutcome {
                    committed_count: 0,
                    done_reason: None,
                    failed_err: Some(err),
                    pending_close: None,
                });
                continue;
            }

            let (emitted_tokens, accepted_count) = if k == 0 {
                (vec![draws[0].token], 0usize)
            } else {
                let ver = verify_match(proposals, &draws, StopIds::new(stop_set));
                #[cfg(test)]
                {
                    self.speculative_rounds += 1;
                    self.speculative_accepted_tokens += ver.accepted;
                }
                (ver.emitted, ver.accepted)
            };

            // Walk emitted tokens in order, applying EOS / stop string / max_tokens /
            // context limit / ThinkingStepOutcome::TriggerClose and computing the exact
            // `committed_count` of `verify_seqs[idx]` rows to retain in target KV.
            let mut committed_count = 1usize; // row 0 (`anchor`) is always committed
            let mut consumed_draws = 0usize;
            let mut done_reason: Option<(FinishReason, Option<String>)> = None;
            let mut pending_close: Option<(Option<u32>, Vec<u32>)> = None;
            let mut last_continuing_tok: Option<u32> = None;

            for (j, &tok) in emitted_tokens.iter().enumerate() {
                consumed_draws += 1;
                let is_accepted_draft = j < accepted_count;
                let lane = &mut active_lanes[idx];
                if lane.job.is_cancelled() {
                    done_reason = Some((FinishReason::Cancelled, None));
                    break;
                }
                if !lane.ignore_eos && self.eos.contains(&tok) {
                    done_reason = Some((FinishReason::Eos, None));
                    break;
                }

                lane.generated_tokens += 1;
                lane.sampler.push_history(tok);
                #[cfg(feature = "acceptance")]
                lane.emitted_ids.push(tok);

                let piece_bytes = self
                    .model
                    .tokenizer()
                    .decode_bytes(&[tok], true)
                    .unwrap_or_default();
                let (emit_opt, status) = lane.streamer.push_bytes(&piece_bytes);
                match status {
                    StreamPushOutcome::StopMatched {
                        emit_before_stop,
                        matched_stop,
                    } => {
                        if !emit_before_stop.is_empty() && !lane.job.send_chunk(emit_before_stop) {
                            done_reason = Some((FinishReason::Cancelled, None));
                        } else {
                            done_reason = Some((FinishReason::StopString, Some(matched_stop)));
                        }
                        break;
                    }
                    StreamPushOutcome::Continue => {
                        if let Some(chunk) = emit_opt {
                            if !chunk.is_empty() && !lane.job.send_chunk(chunk) {
                                done_reason = Some((FinishReason::Cancelled, None));
                                break;
                            }
                        }
                    }
                }

                if let Some(max_new) = lane.max_new_tokens {
                    if lane.generated_tokens >= max_new {
                        done_reason = Some((FinishReason::MaxTokens, None));
                        break;
                    }
                }

                if is_accepted_draft {
                    // Accepted draft `tok == verify_seqs[idx][j + 1]` is already in target KV.
                    committed_count = j + 2;
                }

                let seq_after_commit = start_positions[idx] + committed_count;
                let pending_tokens_after = if is_accepted_draft { 0 } else { 1 };
                if seq_after_commit + pending_tokens_after >= self.info.context {
                    done_reason = Some((FinishReason::ContextFull, None));
                    break;
                }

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
                        // If `tok` was an accepted draft, it is ALREADY committed at row `j + 1`;
                        // if `tok` was the bonus/correction token, feed `[tok] + inject` after rollback.
                        let extra_prev = if is_accepted_draft { None } else { Some(tok) };
                        pending_close = Some((extra_prev, inject));
                        last_continuing_tok = None;
                        break;
                    }
                }

                last_continuing_tok = Some(tok);
            }

            active_lanes[idx].step = base_step + consumed_draws as u64;
            active_lanes[idx].next_token = last_continuing_tok;

            outcomes.push(LaneRoundOutcome {
                committed_count,
                done_reason,
                failed_err: None,
                pending_close,
            });
        }

        // Submit 2: Single GPU command buffer fusing:
        //   (a) per-lane `encode_rollback_verify_to(committed_count)`,
        //   (b) zero-copy GPU tap injection into every continuing lane's DSpark SWA ring,
        //   (c) batched next-round DSpark drafting across all continuing eligible lanes.
        let continuing_indices: Vec<usize> = (0..num_lanes)
            .filter(|&idx| {
                outcomes[idx].done_reason.is_none() && outcomes[idx].failed_err.is_none()
            })
            .collect();

        if !continuing_indices.is_empty() {
            let fg_guard = self.begin_foreground_io();
            let submit2_res: Result<(), GenerationError> = (|| {
                let enc = self
                    .model
                    .device()
                    .encode()
                    .map_err(|err| GenerationError::Device(err.to_string()))?;

                // (a) Roll back every continuing / pending-close lane to its exact committed count.
                for &idx in &continuing_indices {
                    let cc = outcomes[idx].committed_count;
                    active_lanes[idx]
                        .state
                        .encode_rollback_verify_to(&enc, cc, &verify_seqs[idx][..cc])
                        .map_err(|err| GenerationError::Device(err.to_string()))?;
                }

                // (b) Inject committed GPU target taps into every continuing lane (including k == 0).
                let dspark = self.dspark.as_ref().expect("dspark checked Some");
                self.model
                    .with_gpu_tap_buffers(|taps, _| {
                        // Collect disjoint `&mut DsparkDraftState` borrows safely via index slice iteration.
                        let mut inj_lanes: Vec<DsparkInjectLane<'_>> =
                            Vec::with_capacity(continuing_indices.len());
                        for (idx, lane) in active_lanes[..num_lanes].iter_mut().enumerate() {
                            if outcomes[idx].done_reason.is_none()
                                && outcomes[idx].failed_err.is_none()
                            {
                                if let Some(ds) = lane.draft_state.as_mut() {
                                    inj_lanes.push(DsparkInjectLane {
                                        draft_state: ds,
                                        tok_offset: tok_offsets[idx],
                                        token_count: outcomes[idx].committed_count,
                                        start_pos: start_positions[idx],
                                    });
                                }
                            }
                        }
                        dspark
                            .drafter
                            .encode_inject_target_features_gpu(&enc, taps, &mut inj_lanes)
                    })
                    .map_err(|err| GenerationError::Device(err.to_string()))?;

                // (c) Plan & encode batched next-round draft for continuing non-close lanes.
                let draft_eligible: Vec<usize> = continuing_indices
                    .iter()
                    .copied()
                    .filter(|&idx| {
                        outcomes[idx].pending_close.is_none()
                            && active_lanes[idx].next_token.is_some()
                            && active_lanes[idx].draft_state.is_some()
                    })
                    .collect();

                let next_caps: Vec<usize> = draft_eligible
                    .iter()
                    .map(|&idx| self.lane_max_draft_len(&active_lanes[idx]))
                    .collect();
                let next_budgets =
                    distribute_dspark_draft_budget(&next_caps, MAX_DSPARK_VERIFY_BATCH_TOKENS);

                let mut active_draft_indices = Vec::new();
                let mut banned_storage: Vec<Vec<u32>> = Vec::new();
                for (&idx, &budget) in draft_eligible.iter().zip(next_budgets.iter()) {
                    if budget >= min_proposals {
                        active_draft_indices.push((idx, budget));
                        banned_storage.push(active_lanes[idx].sampler.banned_tokens_vec());
                    }
                }

                let encoded_plan = if !active_draft_indices.is_empty() {
                    let mut reqs: Vec<DsparkDraftRequest<'_>> =
                        Vec::with_capacity(active_draft_indices.len());
                    for ((idx, draft_len), banned) in
                        active_draft_indices.iter().zip(banned_storage.iter())
                    {
                        let lane = &active_lanes[*idx];
                        reqs.push(DsparkDraftRequest {
                            draft_state: lane.draft_state.as_ref().expect("checked Some"),
                            anchor_token_id: lane.next_token.expect("checked Some"),
                            draft_len: *draft_len,
                            seq_pos: lane.state.seq_len(),
                            conf_threshold,
                            banned_token_ids: banned.as_slice(),
                        });
                    }
                    Some(
                        dspark
                            .drafter
                            .encode_draft_block_batched(&enc, &self.model, &reqs, false)
                            .map_err(|err| GenerationError::Device(err.to_string()))?,
                    )
                } else {
                    None
                };

                enc.finish()
                    .map_err(|err| GenerationError::Device(err.to_string()))?;

                if let Some(plan) = encoded_plan {
                    let draft_outs = dspark
                        .drafter
                        .read_draft_block_outputs(&plan)
                        .map_err(|err| GenerationError::Device(err.to_string()))?;
                    for ((idx, _), out) in active_draft_indices.into_iter().zip(draft_outs) {
                        if out.tokens.len() >= min_proposals {
                            active_lanes[idx].pending_draft = out.tokens;
                        }
                    }
                }
                Ok(())
            })();
            drop(fg_guard);

            if let Err(err) = submit2_res {
                for &idx in &continuing_indices {
                    outcomes[idx].failed_err = Some(GenerationError::Device(err.to_string()));
                }
            }
        }

        let round_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.latency_tracker.observe_decode_round_ms(round_ms);
        self.time_debt.record_decode_round(round_ms);
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
        }

        // Process pending thinking-budget closures (after rollback + tap injection),
        // launch async Engram prefetch for continuing lanes, and retire finished lanes
        // in reverse index order.
        for idx in (0..num_lanes).rev() {
            if let Some(err) = outcomes[idx].failed_err.take() {
                let lane = active_lanes.remove(idx);
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(err);
                intake.forget_job(&events);
                self.recycle(lane.state, lane.sampler, lane.draft_state);
                continue;
            }
            if let Some(done_reason) = outcomes[idx].done_reason.take() {
                let lane = active_lanes.remove(idx);
                self.finish_lane(lane, done_reason, intake);
                continue;
            }
            if let Some((extra_prev, inject_toks)) = outcomes[idx].pending_close.take() {
                let maybe_done =
                    self.inject_thinking_closure(&mut active_lanes[idx], extra_prev, &inject_toks);
                if let Some(done_reason) = maybe_done {
                    let lane = active_lanes.remove(idx);
                    self.finish_lane(lane, done_reason, intake);
                    continue;
                }
                if let Err(err) = self.draft_single_lane_initial(&mut active_lanes[idx]) {
                    let lane = active_lanes.remove(idx);
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(err);
                    intake.forget_job(&events);
                    self.recycle(lane.state, lane.sampler, lane.draft_state);
                    continue;
                }
            }
            if let Some(next_tok) = active_lanes[idx].next_token {
                let lane = &mut active_lanes[idx];
                if lane.pending_draft.is_empty() {
                    lane.pending_prefetch = self
                        .model
                        .prefetch_engram_tokens(&[next_tok], lane.state.engram_history());
                } else {
                    let mut seq = Vec::with_capacity(1 + lane.pending_draft.len());
                    seq.push(next_tok);
                    seq.extend_from_slice(&lane.pending_draft);
                    lane.pending_prefetch = self
                        .model
                        .prefetch_engram_tokens(&seq, lane.state.engram_history());
                }
            }
        }
    }

    fn current_engram_resident_bytes(&self) -> usize {
        let Some(store) = self.model.engram_store() else {
            return 0;
        };
        let row_bytes = store.tensor().row_bytes;
        self.model
            .engram_cache_stats()
            .map_or(0, |st| st.len.saturating_mul(row_bytes))
    }

    fn shed_under_pressure(&mut self, level: MemoryPressureLevel) {
        let (prefix_fraction, is_critical) = match level {
            MemoryPressureLevel::Normal => return,
            MemoryPressureLevel::Warn => (0.5, false),
            MemoryPressureLevel::Critical => (1.0, true),
        };
        if let Some(cache_mtx) = &self.prefix_cache {
            let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            cache.evict_fraction(prefix_fraction);
        }
        if is_critical {
            self.model.clear_engram_cache();
            self.free_states.truncate(1);
            self.free_samplers.truncate(1);
            if let Some(dspark) = self.dspark.as_mut() {
                dspark.free_draft_states.truncate(1);
            }
        } else {
            let current_engram = self.current_engram_resident_bytes();
            let target_evict = current_engram / 2;
            if target_evict > 0 {
                let _ = self.model.evict_engram_cache_bytes(target_evict);
            }
        }
    }
}

impl Drop for DeepSeekV4FlashResident {
    fn drop(&mut self) {
        let routed = self.model.streamed_routed_tokens();
        let model = &self.model;
        maybe_save_hotset(
            &mut self.hotset_tracker,
            ARCHITECTURE,
            routed,
            true,
            |digest, _tokens| model.export_hotset_profile(digest),
        );
    }
}

impl Resident for DeepSeekV4FlashResident {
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
        let Ok(effort) = request.resolve_deepseek_v4_reasoning_effort() else {
            return PrefixAffinity::default();
        };
        let Ok(prepared) =
            prepare_deepseek_v4_prompt(&self.model, None, self.max_images, request, effort)
        else {
            return PrefixAffinity::default();
        };
        let cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
        cache.probe_affinity(&prepared.prefix_keys)
    }

    fn on_memory_pressure(&mut self) {
        let (prefix_live, prefix_budget) = if let Some(cache_mtx) = &self.prefix_cache {
            let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            cache.poll_cold(cold_unix_ms());
            (cache.live_bytes() as u64, cache.hot_budget_bytes() as u64)
        } else {
            (0, 0)
        };
        let engram_live = self.current_engram_resident_bytes() as u64;
        let engram_budget = self.engram_budget_bytes as u64;
        let combined_budget = prefix_budget.saturating_add(engram_budget);
        let hot_stats = if combined_budget > 0 {
            Some(HotCacheStats {
                live_bytes: prefix_live.saturating_add(engram_live),
                hot_bytes: combined_budget,
            })
        } else {
            None
        };
        if let Some(level) = self.memory_guard.should_shed(hot_stats) {
            self.shed_under_pressure(level);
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
        let max_concurrency = self.info.max_concurrency.clamp(1, GROUP_LIMIT);
        let mut prefill_queue: Vec<PrefillingJob> = Vec::new();
        let mut active_lanes: Vec<ActiveLane> = Vec::with_capacity(max_concurrency);

        for job in first_batch {
            let events = Arc::clone(&job.events);
            match self.admit_job(job, true) {
                Some(pre) => prefill_queue.push(pre),
                None => intake.forget_job(&events),
            }
        }

        while !prefill_queue.is_empty() || !active_lanes.is_empty() {
            self.on_memory_pressure();

            let occupied = prefill_queue.len() + active_lanes.len();
            if occupied < max_concurrency {
                let newly_admitted = intake.try_admit(self, max_concurrency - occupied);
                let allow_blocking_cold = active_lanes.is_empty();
                for job in newly_admitted {
                    let events = Arc::clone(&job.events);
                    match self.admit_job(job, allow_blocking_cold) {
                        Some(pre) => prefill_queue.push(pre),
                        None => intake.forget_job(&events),
                    }
                }
            }

            self.time_debt.drop_if_uncontended(!active_lanes.is_empty());
            let can_prefill = !prefill_queue.is_empty()
                && (active_lanes.is_empty() || !self.time_debt.owes_decode());
            if can_prefill {
                let candidates: Vec<PrefillCandidate> = prefill_queue
                    .iter()
                    .enumerate()
                    .map(|(slot_index, p)| PrefillCandidate {
                        slot_index,
                        remaining_rows: p.prefix_keys.len().saturating_sub(p.cursor),
                        enqueue_seq: p.enqueue_seq,
                        overtaken_count: p.overtaken_completions,
                        is_visual_leader: false,
                    })
                    .collect();
                if let Some(chosen_idx) = select_next_prefill_slot(&candidates, 2) {
                    let pre = prefill_queue.remove(chosen_idx);
                    let has_decode = !active_lanes.is_empty();
                    match self.step_prefill(pre, has_decode, intake) {
                        Some(Ok(lane)) => {
                            for waiting in &mut prefill_queue {
                                waiting.overtaken_completions =
                                    waiting.overtaken_completions.saturating_add(1);
                            }
                            active_lanes.push(lane);
                        }
                        Some(Err(still_prefilling)) => {
                            prefill_queue
                                .insert(chosen_idx.min(prefill_queue.len()), still_prefilling);
                        }
                        None => {}
                    }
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
    #[cfg(feature = "device-tests")]
    use crate::engine::Engine;
    use crate::engine::{detect_model_family, ModelFamily};
    #[cfg(feature = "device-tests")]
    use crate::memory_guard::MemoryPressureLevel;
    #[cfg(feature = "device-tests")]
    use crate::stream::{Stream, StreamEvent};
    #[cfg(feature = "device-tests")]
    use std::sync::atomic::AtomicU8;

    // -----------------------------------------------------------------------
    // Unit Tests (Device-Free)
    // -----------------------------------------------------------------------

    #[test]
    fn streamer_holds_partial_utf8_and_cross_token_stops() {
        let mut st = DeepSeekV4TextStreamer::new(vec!["</stop>".to_string()]);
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
    fn unified_uma_budget_partitions_engram_and_prefix_cache_within_headroom() {
        let gib = 1024u64 * 1024 * 1024;
        let pcfg = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 0,
            ttl_ms: 60_000,
            admission_total_bytes: 16 * gib,
            admission_session_bytes: 8 * gib,
            salt: "test".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let b = compute_unified_uma_budgets(
            64 * gib,          // working set
            40 * gib,          // backbone weights in UMA
            256 * 1024 * 1024, // per-session state
            8,                 // max concurrency (2 GiB active sessions)
            18 * gib,          // external NVMe Engram (NOT subtracted from UMA!)
            Some(&pcfg),
        );
        assert_eq!(b.uma_remaining_bytes as u64, 22 * gib);
        assert_eq!(b.engram_cache_bytes, DEFAULT_ENGRAM_CACHE_BYTES);
        assert!(b.hot_prefix_bytes > 0);
        assert!(b.engram_cache_bytes + b.hot_prefix_bytes <= b.uma_remaining_bytes);

        // No external Engram -> zero Engram cache budget.
        let b_no_engram =
            compute_unified_uma_budgets(64 * gib, 40 * gib, 256 * 1024 * 1024, 4, 0, Some(&pcfg));
        assert_eq!(b_no_engram.engram_cache_bytes, 0);

        // Accounting for resident `mmproj` weight bytes (~927 MiB BF16 / ~494 MiB Q8_0)
        // reduces remaining UMA headroom cleanly, while `0` bytes leaves text-only budgets identical.
        let bf16_mmproj_bytes = 927 * 1024 * 1024;
        let q8_mmproj_bytes = 494 * 1024 * 1024;
        let b_text_only = compute_unified_uma_budgets(
            64 * gib,
            40 * gib,
            256 * 1024 * 1024,
            8,
            18 * gib,
            Some(&pcfg),
        );
        let zero_mmproj_bytes = 0u64;
        let b_zero_mmproj = compute_unified_uma_budgets(
            64 * gib,
            40 * gib + zero_mmproj_bytes,
            256 * 1024 * 1024,
            8,
            18 * gib,
            Some(&pcfg),
        );
        assert_eq!(b_text_only, b_zero_mmproj);

        let b_bf16 = compute_unified_uma_budgets(
            64 * gib,
            40 * gib + bf16_mmproj_bytes,
            256 * 1024 * 1024,
            8,
            18 * gib,
            Some(&pcfg),
        );
        let b_q8 = compute_unified_uma_budgets(
            64 * gib,
            40 * gib + q8_mmproj_bytes,
            256 * 1024 * 1024,
            8,
            18 * gib,
            Some(&pcfg),
        );
        assert_eq!(
            b_text_only.uma_remaining_bytes - b_bf16.uma_remaining_bytes,
            bf16_mmproj_bytes as usize
        );
        assert_eq!(
            b_text_only.uma_remaining_bytes - b_q8.uma_remaining_bytes,
            q8_mmproj_bytes as usize
        );
        assert!(b_q8.uma_remaining_bytes > b_bf16.uma_remaining_bytes);
    }

    #[test]
    fn synthetic_visual_prefix_keys_are_disjoint_from_vocab_and_content_addressed() {
        let digest_a = [0x11u8; 32];
        let digest_b = [0x22u8; 32];
        for pos in 0..16 {
            let ka = synthetic_visual_prefix_key(&digest_a, pos);
            let kb = synthetic_visual_prefix_key(&digest_b, pos);
            assert!(
                ka >= VISUAL_PREFIX_KEY_TAG,
                "visual key {ka:#x} must have high tag bit set"
            );
            assert!(
                kb >= VISUAL_PREFIX_KEY_TAG,
                "visual key {kb:#x} must have high tag bit set"
            );
            assert_eq!(ka, synthetic_visual_prefix_key(&digest_a, pos));
            assert_ne!(ka, kb, "distinct image digests must produce distinct keys");
            if pos > 0 {
                assert_ne!(
                    ka,
                    synthetic_visual_prefix_key(&digest_a, pos - 1),
                    "adjacent image positions must produce distinct keys"
                );
            }
        }
    }

    #[test]
    fn validate_and_count_request_visuals_enforces_availability_kind_role_and_max_images() {
        use crate::request::{Content, RawFrame, VisualPart};

        let make_img_part = || {
            ContentPart::Visual(VisualPart {
                kind: VisualKind::Image,
                frames: vec![RawFrame {
                    seconds: 0.0,
                    source: VisualSource::Inline(vec![1, 2, 3]),
                }],
            })
        };
        let msg_one = vec![Message::with_content(
            Role::User,
            Content::from_parts(vec![make_img_part()]),
        )];

        // Vision unavailable -> InvalidRequest.
        let err = validate_and_count_request_visuals(&msg_one, false, 16)
            .expect_err("must reject image when vision unavailable");
        assert!(matches!(err, GenerationError::InvalidRequest(_)));

        // Vision available -> admitted.
        assert_eq!(
            validate_and_count_request_visuals(&msg_one, true, 16).unwrap(),
            1
        );

        // Video FrameSequence -> InvalidRequest.
        let msg_video = vec![Message::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(VisualPart {
                kind: VisualKind::FrameSequence,
                frames: vec![RawFrame {
                    seconds: 0.0,
                    source: VisualSource::Inline(vec![1, 2, 3]),
                }],
            })]),
        )];
        let err = validate_and_count_request_visuals(&msg_video, true, 16)
            .expect_err("must reject video frame sequence");
        assert!(matches!(err, GenerationError::InvalidRequest(_)));
        assert!(err.to_string().contains("static images only"), "got {err}");

        // Exceeds max_images -> InvalidRequest.
        let msg_three = vec![Message::with_content(
            Role::User,
            Content::from_parts(vec![make_img_part(), make_img_part(), make_img_part()]),
        )];
        let err = validate_and_count_request_visuals(&msg_three, true, 2)
            .expect_err("must reject > max_images");
        assert!(matches!(err, GenerationError::InvalidRequest(_)));
        assert!(err.to_string().contains("too many images"), "got {err}");

        // System message with image -> InvalidRequest.
        let msg_sys = vec![Message::with_content(
            Role::System,
            Content::from_parts(vec![make_img_part()]),
        )];
        assert!(matches!(
            validate_and_count_request_visuals(&msg_sys, true, 16),
            Err(GenerationError::InvalidRequest(_))
        ));

        // Unresolved reference -> InvalidRequest.
        let msg_ref = vec![Message::with_content(
            Role::User,
            Content::from_parts(vec![ContentPart::Visual(VisualPart {
                kind: VisualKind::Image,
                frames: vec![RawFrame {
                    seconds: 0.0,
                    source: VisualSource::Reference("https://example.com/a.png".to_string()),
                }],
            })]),
        )];
        assert!(matches!(
            validate_and_count_request_visuals(&msg_ref, true, 16),
            Err(GenerationError::InvalidRequest(_))
        ));
    }

    #[test]
    fn manifest_codec_roundtrip_and_corrupt_rejection() {
        let manifest = ColdSnapshotManifest {
            seq_len: 131,
            total_bytes: 300_000,
            chunks: vec![
                ColdChunkRef {
                    id: [0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00],
                    len: 262_144,
                },
                ColdChunkRef {
                    id: [0x0102_0304_0506_0708, 0x090a_0b0c_0d0e_0f10],
                    len: 37_856,
                },
            ],
        };
        let bytes = manifest.to_bytes();
        let decoded = ColdSnapshotManifest::from_bytes(&bytes).expect("valid manifest");
        assert_eq!(decoded, manifest);

        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 0xff;
        assert!(ColdSnapshotManifest::from_bytes(&bad_magic).is_err());

        assert!(ColdSnapshotManifest::from_bytes(&bytes[..12]).is_err());
    }

    #[test]
    fn cold_chunk_store_foreground_guard_and_crc_invalidation() {
        let dir = TempDir::new("chunk-store");
        let store = DeepSeekV4ColdChunkStore::open(dir.path.clone(), 4 * 1024 * 1024).unwrap();
        assert!(!store.is_foreground_io_active());
        {
            let _guard = store.begin_foreground_io();
            assert!(store.is_foreground_io_active());
        }
        assert!(!store.is_foreground_io_active());

        let payload = vec![0x5a; 4096];
        let id = hash_chunk_id_128(&payload);
        let protected = HashSet::from([id]);
        assert!(store.ensure_persisted(id, &payload, &protected).unwrap());
        assert!(!store.ensure_persisted(id, &payload, &protected).unwrap());
        assert_eq!(store.load_chunk(id, payload.len()).unwrap(), payload);

        // Corrupt a byte in the `.dsv4c` file -> CRC32C check fails & invalidates file.
        let chunk_file = store.chunk_path(id);
        let mut raw = fs::read(&chunk_file).unwrap();
        raw[64] ^= 0xff;
        fs::write(&chunk_file, &raw).unwrap();
        assert!(store.load_chunk(id, payload.len()).is_err());
        assert!(!chunk_file.exists(), "corrupt chunk must be invalidated");
    }

    fn make_dummy_prefix_snapshot(
        seq_len: usize,
        payload_len: usize,
        fill: u8,
    ) -> Arc<DeepSeekV4PrefixSnapshot> {
        let payload: Vec<u8> = (0..payload_len)
            .map(|i| {
                fill.wrapping_add((i % 251) as u8)
                    .wrapping_add((i / COLD_CHUNK_PAYLOAD_BYTES) as u8)
            })
            .collect();
        Arc::new(DeepSeekV4PrefixSnapshot {
            seq_len,
            num_layers: 1,
            head_dim: 64,
            idx_key_len: 32,
            sliding_window: 128,
            swa_ring_capacity: 128,
            swa_kv_bytes: vec![payload],
            comp_sources: Vec::new(),
            engram_history: vec![1, 2, 3],
            dspark_swa: None,
        })
    }

    #[test]
    fn prefix_cache_insert_hot_only_preserves_intermediate_branch_checkpoints() {
        let pcfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 4 * 1024 * 1024,
            admission_session_bytes: 1024 * 1024,
            salt: "branch-checkpoints".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut cache = DeepSeekV4PrefixCache::open(
            &pcfg,
            None,
            "deepseek41/6",
            "weights-key",
            "layout-key",
            1024 * 1024,
            512,
        )
        .unwrap();

        let d1 = 16usize;
        let d2 = 48usize;
        let base_chain: Vec<u32> = (1..=64u32).collect();
        let snap_d1 = make_dummy_prefix_snapshot(d1, 4096, 0x11);
        let snap_d2 = make_dummy_prefix_snapshot(d2, 4096, 0x22);
        let now = Instant::now();

        assert!(cache.insert_hot_only(base_chain[..d1].to_vec(), Arc::clone(&snap_d1), now));
        assert!(cache.insert_hot_only(base_chain[..d2].to_vec(), Arc::clone(&snap_d2), now));
        assert_eq!(
            cache.entries.len(),
            2,
            "inserting deeper checkpoint d2 must keep intermediate ancestor checkpoint d1 hot"
        );

        // Diverging sibling branch sharing `tokens[..d1]` hits `d1` in both probe and match.
        let mut sibling_branch = base_chain[..d1].to_vec();
        sibling_branch.extend(1000..1032u32);
        assert_eq!(cache.probe_affinity(&sibling_branch).matched_tokens, d1);
        let (matched_depth, matched_snap) = cache
            .match_longest(&sibling_branch)
            .expect("diverging sibling branch must hit intermediate checkpoint d1");
        assert_eq!(matched_depth, d1);
        assert_eq!(matched_snap.seq_len, d1);

        // Continuation along `base_chain` still hits the deeper checkpoint `d2`.
        assert_eq!(cache.probe_affinity(&base_chain).matched_tokens, d2);
        let (deep_depth, _) = cache
            .match_longest(&base_chain)
            .expect("continuation must hit deeper checkpoint d2");
        assert_eq!(deep_depth, d2);

        // Re-inserting exact duplicate `d1` replaces only that entry (no duplicate growth).
        let snap_d1_dup = make_dummy_prefix_snapshot(d1, 4096, 0x33);
        assert!(cache.insert_hot_only(base_chain[..d1].to_vec(), snap_d1_dup, now));
        assert_eq!(cache.entries.len(), 2);
    }

    #[test]
    fn plan_deepseek_v4_checkpoint_depths_emits_stable_tail_before_assistant_header() {
        let eos_id = 1u32;
        let asst_id = 2u32;
        let think_id = 3u32;

        // Long single-turn prompt ending with `<｜Assistant｜><think>`:
        // stable tail must land at `assistant_idx - 1` so tail-appended
        // user follow-ups reuse ~100% of the prompt instead of falling back
        // to the prior 512-token stride.
        let mut long_prompt: Vec<u32> = (100..3098u32).collect();
        let asst_idx = long_prompt.len();
        long_prompt.push(asst_id);
        long_prompt.push(think_id);
        let depths =
            plan_deepseek_v4_checkpoint_depths(&long_prompt, Some(eos_id), Some(asst_id), 0, 32);
        assert!(
            depths.contains(&(asst_idx - 1)),
            "expected stable_tail {} before assistant header, got {depths:?}",
            asst_idx - 1
        );
        assert_eq!(depths.last(), Some(&(long_prompt.len() - 1)));

        // Short prompt (< 64 tokens): skips stable_tail so single-chunk decode keeps only final_depth.
        let mut short_prompt: Vec<u32> = (100..130u32).collect();
        short_prompt.push(asst_id);
        short_prompt.push(think_id);
        let short_depths =
            plan_deepseek_v4_checkpoint_depths(&short_prompt, Some(eos_id), Some(asst_id), 0, 32);
        assert_eq!(short_depths, vec![short_prompt.len() - 1]);
    }

    #[test]
    fn cold_background_writer_is_non_blocking_yields_to_foreground_io_and_flushes_on_drop() {
        let cold_dir = TempDir::new("bg-writer-yield");
        let pcfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 8 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 32 * 1024 * 1024,
            admission_session_bytes: 8 * 1024 * 1024,
            salt: "bg-writer-test".to_string(),
            cold_dir: Some(cold_dir.path.clone()),
            cold_disk_quota: Some(64 * 1024 * 1024),
        };
        let depth = 16usize;
        let tokens: Vec<u32> = (10..26u32).collect();
        let query_tokens: Vec<u32> = (10..28u32).collect();
        // Multi-chunk snapshot (> 3 * 256 KiB) so the background writer performs
        // multiple `.dsv4c` chunk writes while foreground I/O is held.
        let payload_len = COLD_CHUNK_PAYLOAD_BYTES * 3 + 4096;
        let snap = make_dummy_prefix_snapshot(depth, payload_len, 0x5c);

        {
            let mut cache = DeepSeekV4PrefixCache::open(
                &pcfg,
                None,
                "deepseek41/6",
                "bg-weights",
                "bg-layout",
                8 * 1024 * 1024,
                512,
            )
            .unwrap();
            let store = cache.chunk_store().expect("cold chunk store");

            // Hold foreground I/O on the resident thread while queueing cold persist.
            let fg_guard = store.begin_foreground_io();
            assert!(store.is_foreground_io_active());

            let t0 = Instant::now();
            cache.persist_to_cold_async(&tokens, &snap);
            let enqueue_elapsed = t0.elapsed();
            assert!(
                enqueue_elapsed < COLD_CHUNK_FOREGROUND_YIELD * 3,
                "persist_to_cold_async must return immediately without inline multi-chunk sleep ({enqueue_elapsed:?})"
            );

            // Wait while STILL holding `fg_guard` until the background writer
            // genuinely observes `is_foreground_io_active() == true` and persists to ColdTier.
            let mut persisted = false;
            for _ in 0..500 {
                cache.poll_cold(cold_unix_ms());
                if cache.cold.as_ref().is_some_and(|s| {
                    s.tier.counters().persisted >= 1 && s.tier.pending_entries() == 0
                }) {
                    persisted = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            let yields = store.foreground_yield_count();
            drop(fg_guard);

            assert!(
                persisted,
                "background writer must complete ColdTier persist"
            );
            assert!(
                yields >= 4,
                "background writer must observe is_foreground_io_active() == true for every written chunk (got {yields})"
            );

            // Queue a second distinct prefix right before `Drop` without polling so
            // `Drop::shutdown_cold` must drain the background writer and flush ColdTier cleanly.
            let tokens2: Vec<u32> = (100..116u32).collect();
            let snap2 = make_dummy_prefix_snapshot(depth, 4096, 0x7e);
            cache.persist_to_cold_async(&tokens2, &snap2);
        }

        // Reopen fresh cache and verify BOTH persisted entries survived clean `Drop` flush.
        let mut reopened = DeepSeekV4PrefixCache::open(
            &pcfg,
            None,
            "deepseek41/6",
            "bg-weights",
            "bg-layout",
            8 * 1024 * 1024,
            512,
        )
        .unwrap();
        let (d1, restored1) = reopened
            .match_longest(&query_tokens)
            .expect("first background-persisted prefix must restore after restart");
        assert_eq!(d1, depth);
        assert_eq!(*restored1, *snap);

        let query_tokens2: Vec<u32> = (100..118u32).collect();
        let (d2, restored2) = reopened
            .match_longest(&query_tokens2)
            .expect("second prefix queued immediately before Drop must be drained and persisted");
        assert_eq!(d2, depth);
        assert_eq!(restored2.swa_kv_bytes[0].len(), 4096);
    }

    // -----------------------------------------------------------------------
    // Deterministic Synthetic 6-Layer Multi-Shard GGUF Fixture Builder
    // -----------------------------------------------------------------------

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "genie-engine-dsv41-{tag}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed | 1)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }

        fn next_f32(&mut self, scale: f32) -> f32 {
            let unit = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        }
    }

    fn f32_to_f16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let abs = bits & 0x7FFF_FFFF;
        if abs > 0x7F80_0000 {
            return sign | 0x7E00;
        }
        if abs >= 0x477F_F000 {
            return sign | 0x7C00;
        }
        if abs < 0x3880_0000 {
            return sign;
        }
        let exp16 = (((abs >> 23) as i32) - 112) as u32;
        let mant23 = abs & 0x007F_FFFF;
        let rem = mant23 & 0x1FFF;
        let mut out = (exp16 << 10) | (mant23 >> 13);
        if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
            out += 1;
        }
        sign | (out as u16)
    }

    enum KvVal {
        U16(u16),
        U32(u32),
        I32(i32),
        F32(f32),
        Bool(bool),
        Str(String),
        ArrU32(Vec<u32>),
        ArrI32(Vec<i32>),
        ArrU64(Vec<u64>),
        #[cfg(feature = "device-tests")]
        ArrF32(Vec<f32>),
        ArrStr(Vec<String>),
    }

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_kv(buf: &mut Vec<u8>, key: &str, val: &KvVal) {
        write_gguf_str(buf, key);
        match val {
            KvVal::U16(v) => {
                buf.extend_from_slice(&2u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            KvVal::U32(v) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            KvVal::I32(v) => {
                buf.extend_from_slice(&5u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            KvVal::F32(v) => {
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            KvVal::Bool(v) => {
                buf.extend_from_slice(&7u32.to_le_bytes());
                buf.push(u8::from(*v));
            }
            KvVal::Str(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                write_gguf_str(buf, s);
            }
            KvVal::ArrU32(v) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            KvVal::ArrI32(v) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&5u32.to_le_bytes());
                buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            KvVal::ArrU64(v) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&10u32.to_le_bytes());
                buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            #[cfg(feature = "device-tests")]
            KvVal::ArrF32(v) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            KvVal::ArrStr(v) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&8u32.to_le_bytes());
                buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for s in v {
                    write_gguf_str(buf, s);
                }
            }
        }
    }

    const GGML_TYPE_F32: u32 = 0;
    const GGML_TYPE_Q8_0: u32 = 8;
    const GGML_TYPE_Q5_K: u32 = 13;
    const GGML_TYPE_IQ2_XXS: u32 = 16;
    const GGML_TYPE_IQ4_NL: u32 = 20;
    const GGML_TYPE_IQ1_M: u32 = 29;
    #[cfg(feature = "device-tests")]
    const GGML_TYPE_BF16: u32 = 30;
    const PLE_TENSOR_NAME: &str = "per_layer_token_embd.weight";

    struct TensorEntry {
        name: String,
        dims: Vec<u64>,
        ggml_type: u32,
        data: Vec<u8>,
    }

    fn write_gguf_file(path: &Path, kvs: &[(&str, KvVal)], tensors: &[TensorEntry]) {
        let alignment: usize = 32;
        let mut header = Vec::new();
        header.extend_from_slice(b"GGUF");
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            write_kv(&mut header, k, v);
        }

        let mut rel_offset = 0usize;
        let mut offsets = Vec::with_capacity(tensors.len());
        for t in tensors {
            let aligned = rel_offset.div_ceil(alignment) * alignment;
            offsets.push(aligned);
            rel_offset = aligned + t.data.len();
        }

        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            write_gguf_str(&mut header, &t.name);
            header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&t.ggml_type.to_le_bytes());
            header.extend_from_slice(&(off as u64).to_le_bytes());
        }

        let data_start = header.len().div_ceil(alignment) * alignment;
        header.resize(data_start, 0);

        let mut file = File::create(path).expect("create synthetic GGUF");
        file.write_all(&header).expect("write GGUF header");
        let mut cursor = 0usize;
        for (t, &off) in tensors.iter().zip(offsets.iter()) {
            if off > cursor {
                file.write_all(&vec![0u8; off - cursor]).unwrap();
                cursor = off;
            }
            file.write_all(&t.data).unwrap();
            cursor += t.data.len();
        }
    }

    fn gen_f32(rng: &mut Rng, count: usize, scale: f32, bias: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for _ in 0..count {
            out.extend_from_slice(&(rng.next_f32(scale) + bias).to_le_bytes());
        }
        out
    }

    fn gen_q8_0(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 32);
        let mut out = Vec::with_capacity(nblk * 34);
        let d_bits = f32_to_f16_bits(scale / 64.0).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d_bits);
            for _ in 0..32 {
                let q = ((rng.next_u64() & 0x7F) as i8).wrapping_sub(64);
                out.push(q as u8);
            }
        }
        out
    }

    fn gen_q5_k(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 256);
        let mut out = Vec::with_capacity(nblk * 176);
        let d_bits = f32_to_f16_bits(scale / 32.0).to_le_bytes();
        let dmin_bits = f32_to_f16_bits(scale / 64.0).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d_bits);
            out.extend_from_slice(&dmin_bits);
            for _ in 0..12 {
                out.push(((rng.next_u64() & 0x07) + 1) as u8);
            }
            for _ in 0..160 {
                out.push((rng.next_u64() & 0xFF) as u8);
            }
        }
        out
    }

    fn gen_iq1_m(rng: &mut Rng, experts: usize, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = experts * rows * (cols / 256);
        let mut out = Vec::with_capacity(nblk * 56);
        let d_bits = f32_to_f16_bits(scale);
        let sc0 = ((d_bits & 0x000F) << 12) | 0x0249;
        let sc1 = ((d_bits & 0x00F0) << 8) | 0x0249;
        let sc2 = ((d_bits & 0x0F00) << 4) | 0x0249;
        let sc3 = (d_bits & 0xF000) | 0x0249;
        for _ in 0..nblk {
            for _ in 0..48 {
                out.push((rng.next_u64() & 0xFF) as u8);
            }
            out.extend_from_slice(&sc0.to_le_bytes());
            out.extend_from_slice(&sc1.to_le_bytes());
            out.extend_from_slice(&sc2.to_le_bytes());
            out.extend_from_slice(&sc3.to_le_bytes());
        }
        out
    }

    fn gen_iq2_xxs(rng: &mut Rng, experts: usize, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = experts * rows * (cols / 256);
        let mut out = Vec::with_capacity(nblk * 66);
        let d_bits = f32_to_f16_bits(scale).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d_bits);
            for _ in 0..64 {
                out.push((rng.next_u64() & 0xFF) as u8);
            }
        }
        out
    }

    fn gen_iq4_nl(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
        let nblk = rows * (cols / 32);
        let mut out = Vec::with_capacity(nblk * 18);
        let d_bits = f32_to_f16_bits(scale / 64.0).to_le_bytes();
        for _ in 0..nblk {
            out.extend_from_slice(&d_bits);
            for _ in 0..16 {
                out.push((rng.next_u64() & 0xFF) as u8);
            }
        }
        out
    }

    struct SynthFixturePaths {
        shard1_path: PathBuf,
        #[cfg(feature = "device-tests")]
        ple_path: PathBuf,
    }

    /// Build a deterministic 6-layer multi-shard DeepSeek-V4.1-Flash GGUF
    /// fixture (2 backbone shards + 1 standalone `IQ4_NL` PLE shard) with full
    /// byte-fallback + DeepSeek-V4.1 control tokens.
    ///
    /// If `ple_out_dir` is `Some(other)`, the PLE shard is written to `other`
    /// under a custom filename so sibling auto-discovery cannot find it and
    /// `EngineConfig.extra_gguf_shards` must supply it explicitly.
    fn build_synthetic_6l_fixture(dir: &Path, ple_out_dir: Option<&Path>) -> SynthFixturePaths {
        build_synthetic_6l_fixture_with_context(dir, ple_out_dir, 512)
    }

    fn build_synthetic_6l_fixture_with_context(
        dir: &Path,
        ple_out_dir: Option<&Path>,
        context_length: u32,
    ) -> SynthFixturePaths {
        let mut rng = Rng::new(0xD504_8888);

        // 6 special control tokens + 256 byte-fallback tokens = 262 vocab tokens
        let mut vocab_tokens = Vec::with_capacity(262);
        let mut token_types = Vec::with_capacity(262);
        for special in [
            deepseek_v4_flash::BOS_TOKEN,
            deepseek_v4_flash::EOS_TOKEN,
            deepseek_v4_flash::USER_TOKEN,
            deepseek_v4_flash::ASSISTANT_TOKEN,
            deepseek_v4_flash::THINK_START_TOKEN,
            deepseek_v4_flash::THINK_END_TOKEN,
        ] {
            vocab_tokens.push(special.to_owned());
            token_types.push(3i32); // CONTROL
        }
        for b in 0u8..=255u8 {
            vocab_tokens.push(format!("<0x{b:02X}>"));
            token_types.push(6i32); // BYTE
        }
        let vocab = vocab_tokens.len();

        let hidden = 256usize;
        let num_layers = 6usize;
        let n_head = 8usize;
        let head_dim = 64usize;
        let rotary_dim = 32usize;
        let q_rank = 256usize;
        let swa = 128usize;
        let o_groups = 4usize;
        let o_rank = 64usize;
        let group_in = (n_head * head_dim) / o_groups;
        let idx_nh = 4usize;
        let idx_hd = 32usize;
        let idx_top_k = 16usize;
        let cand_src = 4i32;
        let cand_topk_blocks = 8usize;
        let cand_bs = 8usize;
        let hc_mult = 4usize;
        let hc_dim = hc_mult * hidden;
        let hc_mix_dim = 24usize;
        let n_exp = 8usize;
        let n_exp_used = 2usize;
        let exp_ff = 256usize;
        let ple_layers: Vec<u32> = vec![1, 4];
        let ple_ngram = 4usize;
        let ple_heads_per_ngram = 8usize;
        let ple_n_heads = (ple_ngram - 1) * ple_heads_per_ngram;
        let ple_head_dim = 256usize;

        let small_primes: [u64; 24] = [
            17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103,
            107, 109, 113,
        ];
        let mut head_offsets = Vec::with_capacity(48);
        let mut head_vocab_sizes = Vec::with_capacity(48);
        let mut total_ple_rows = 0u64;
        for _ in 0..2 {
            for &p in &small_primes {
                head_offsets.push(total_ple_rows);
                head_vocab_sizes.push(p);
                total_ple_rows += p;
            }
        }
        let layer_multipliers: Vec<u64> = vec![101, 211, 307, 401, 503, 601, 701, 809];
        let token_map: Vec<i32> = (0..vocab as i32).collect();

        let mut shard1_tensors = Vec::new();
        let mut shard2_tensors = Vec::new();

        shard1_tensors.push(TensorEntry {
            name: "token_embd.weight".to_owned(),
            dims: vec![hidden as u64, vocab as u64],
            ggml_type: GGML_TYPE_Q8_0,
            data: gen_q8_0(&mut rng, vocab, hidden, 0.25),
        });
        shard1_tensors.push(TensorEntry {
            name: "output_norm.weight".to_owned(),
            dims: vec![hidden as u64],
            ggml_type: GGML_TYPE_F32,
            data: gen_f32(&mut rng, hidden, 0.05, 1.0),
        });
        shard1_tensors.push(TensorEntry {
            name: "output.weight".to_owned(),
            dims: vec![hidden as u64, vocab as u64],
            ggml_type: GGML_TYPE_Q5_K,
            data: gen_q5_k(&mut rng, vocab, hidden, 0.15),
        });

        let compress_ratios: [u32; 6] = [0, 0, 2, 2, 1, 1];
        let kv_sources: [u32; 2] = [2, 4];
        let idx_sources: [u32; 3] = [2, 4, 5];

        for (i, &ratio) in compress_ratios.iter().enumerate() {
            let dst = if i < 3 {
                &mut shard1_tensors
            } else {
                &mut shard2_tensors
            };

            dst.push(TensorEntry {
                name: format!("blk.{i}.hc_attn_fn.weight"),
                dims: vec![hc_dim as u64, hc_mix_dim as u64],
                ggml_type: GGML_TYPE_Q8_0,
                data: gen_q8_0(&mut rng, hc_mix_dim, hc_dim, 0.08),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.hc_attn_base.weight"),
                dims: vec![hc_mix_dim as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, hc_mix_dim, 0.1, 0.0),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.hc_attn_scale.weight"),
                dims: vec![3],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, 3, 0.05, 0.1),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.hc_ffn_fn.weight"),
                dims: vec![hc_dim as u64, hc_mix_dim as u64],
                ggml_type: GGML_TYPE_Q8_0,
                data: gen_q8_0(&mut rng, hc_mix_dim, hc_dim, 0.08),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.hc_ffn_base.weight"),
                dims: vec![hc_mix_dim as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, hc_mix_dim, 0.1, 0.0),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.hc_ffn_scale.weight"),
                dims: vec![3],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, 3, 0.05, 0.1),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.attn_norm.weight"),
                dims: vec![hidden as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, hidden, 0.05, 1.0),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.attn_sinks.weight"),
                dims: vec![n_head as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, n_head, 0.2, 0.0),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.attn_q_a.weight"),
                dims: vec![hidden as u64, q_rank as u64],
                ggml_type: GGML_TYPE_Q5_K,
                data: gen_q5_k(&mut rng, q_rank, hidden, 0.12),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.attn_q_a_norm.weight"),
                dims: vec![q_rank as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, q_rank, 0.05, 1.0),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.attn_q_b.weight"),
                dims: vec![q_rank as u64, (n_head * head_dim) as u64],
                ggml_type: GGML_TYPE_Q8_0,
                data: gen_q8_0(&mut rng, n_head * head_dim, q_rank, 0.12),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.attn_kv.weight"),
                dims: vec![hidden as u64, head_dim as u64],
                ggml_type: GGML_TYPE_Q8_0,
                data: gen_q8_0(&mut rng, head_dim, hidden, 0.12),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.attn_kv_a_norm.weight"),
                dims: vec![head_dim as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, head_dim, 0.05, 1.0),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.attn_output_a.weight"),
                dims: vec![group_in as u64, (o_groups * o_rank) as u64],
                ggml_type: GGML_TYPE_Q8_0,
                data: gen_q8_0(&mut rng, o_groups * o_rank, group_in, 0.12),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.attn_output_b.weight"),
                dims: vec![(o_groups * o_rank) as u64, hidden as u64],
                ggml_type: GGML_TYPE_Q5_K,
                data: gen_q5_k(&mut rng, hidden, o_groups * o_rank, 0.12),
            });

            if kv_sources.contains(&(i as u32)) {
                dst.push(TensorEntry {
                    name: format!("blk.{i}.attn_compressor_kv.weight"),
                    dims: vec![hidden as u64, head_dim as u64],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: gen_q8_0(&mut rng, head_dim, hidden, 0.12),
                });
                dst.push(TensorEntry {
                    name: format!("blk.{i}.attn_compressor_norm.weight"),
                    dims: vec![head_dim as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, head_dim, 0.05, 1.0),
                });
                if ratio > 1 {
                    dst.push(TensorEntry {
                        name: format!("blk.{i}.attn_compressor_gate.weight"),
                        dims: vec![hidden as u64, head_dim as u64],
                        ggml_type: GGML_TYPE_Q8_0,
                        data: gen_q8_0(&mut rng, head_dim, hidden, 0.12),
                    });
                }
                dst.push(TensorEntry {
                    name: format!("blk.{i}.indexer.attn_k.weight"),
                    dims: vec![head_dim as u64, idx_hd as u64],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: gen_q8_0(&mut rng, idx_hd, head_dim, 0.12),
                });
                dst.push(TensorEntry {
                    name: format!("blk.{i}.indexer.k_norm.weight"),
                    dims: vec![idx_hd as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, idx_hd, 0.05, 1.0),
                });
            }

            if idx_sources.contains(&(i as u32)) {
                dst.push(TensorEntry {
                    name: format!("blk.{i}.indexer.attn_q_b.weight"),
                    dims: vec![q_rank as u64, (idx_nh * idx_hd) as u64],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: gen_q8_0(&mut rng, idx_nh * idx_hd, q_rank, 0.12),
                });
                dst.push(TensorEntry {
                    name: format!("blk.{i}.indexer.proj.weight"),
                    dims: vec![hidden as u64, idx_nh as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, idx_nh * hidden, 0.15, 0.0),
                });
            }

            if ple_layers.contains(&(i as u32)) {
                let concat_w = ple_n_heads * ple_head_dim;
                dst.push(TensorEntry {
                    name: format!("blk.{i}.engram_kv.weight"),
                    dims: vec![concat_w as u64, ((hc_mult + 1) * hidden) as u64],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: gen_q8_0(&mut rng, (hc_mult + 1) * hidden, concat_w, 0.04),
                });
                dst.push(TensorEntry {
                    name: format!("blk.{i}.engram_gate.weight"),
                    dims: vec![hidden as u64, hc_mult as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, hc_mult * hidden, 0.1, 1.0),
                });
            }

            dst.push(TensorEntry {
                name: format!("blk.{i}.ffn_norm.weight"),
                dims: vec![hidden as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, hidden, 0.05, 1.0),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.ffn_gate_inp.weight"),
                dims: vec![hidden as u64, n_exp as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, n_exp * hidden, 0.15, 0.0),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.exp_probs_b.bias"),
                dims: vec![n_exp as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, n_exp, 0.05, 0.0),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.exp_probs_b_vl.bias"),
                dims: vec![n_exp as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, n_exp, 0.15, 0.02),
            });

            if i % 2 == 0 {
                dst.push(TensorEntry {
                    name: format!("blk.{i}.ffn_gate_exps.weight"),
                    dims: vec![hidden as u64, exp_ff as u64, n_exp as u64],
                    ggml_type: GGML_TYPE_IQ1_M,
                    data: gen_iq1_m(&mut rng, n_exp, exp_ff, hidden, 0.02),
                });
                dst.push(TensorEntry {
                    name: format!("blk.{i}.ffn_up_exps.weight"),
                    dims: vec![hidden as u64, exp_ff as u64, n_exp as u64],
                    ggml_type: GGML_TYPE_IQ1_M,
                    data: gen_iq1_m(&mut rng, n_exp, exp_ff, hidden, 0.02),
                });
                dst.push(TensorEntry {
                    name: format!("blk.{i}.ffn_down_exps.weight"),
                    dims: vec![exp_ff as u64, hidden as u64, n_exp as u64],
                    ggml_type: GGML_TYPE_IQ1_M,
                    data: gen_iq1_m(&mut rng, n_exp, hidden, exp_ff, 0.02),
                });
            } else {
                dst.push(TensorEntry {
                    name: format!("blk.{i}.ffn_gate_exps.weight"),
                    dims: vec![hidden as u64, exp_ff as u64, n_exp as u64],
                    ggml_type: GGML_TYPE_IQ2_XXS,
                    data: gen_iq2_xxs(&mut rng, n_exp, exp_ff, hidden, 0.02),
                });
                dst.push(TensorEntry {
                    name: format!("blk.{i}.ffn_up_exps.weight"),
                    dims: vec![hidden as u64, exp_ff as u64, n_exp as u64],
                    ggml_type: GGML_TYPE_IQ2_XXS,
                    data: gen_iq2_xxs(&mut rng, n_exp, exp_ff, hidden, 0.02),
                });
                dst.push(TensorEntry {
                    name: format!("blk.{i}.ffn_down_exps.weight"),
                    dims: vec![exp_ff as u64, hidden as u64, n_exp as u64],
                    ggml_type: GGML_TYPE_IQ2_XXS,
                    data: gen_iq2_xxs(&mut rng, n_exp, hidden, exp_ff, 0.02),
                });
            }

            dst.push(TensorEntry {
                name: format!("blk.{i}.ffn_gate_shexp.weight"),
                dims: vec![hidden as u64, exp_ff as u64],
                ggml_type: GGML_TYPE_Q8_0,
                data: gen_q8_0(&mut rng, exp_ff, hidden, 0.1),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.ffn_up_shexp.weight"),
                dims: vec![hidden as u64, exp_ff as u64],
                ggml_type: GGML_TYPE_Q8_0,
                data: gen_q8_0(&mut rng, exp_ff, hidden, 0.1),
            });
            dst.push(TensorEntry {
                name: format!("blk.{i}.ffn_down_shexp.weight"),
                dims: vec![exp_ff as u64, hidden as u64],
                ggml_type: GGML_TYPE_Q5_K,
                data: gen_q5_k(&mut rng, hidden, exp_ff, 0.1),
            });
        }

        let total_backbone_tensors = (shard1_tensors.len() + shard2_tensors.len()) as i32;
        let shard1_kvs = vec![
            ("general.architecture", KvVal::Str("deepseek41".to_owned())),
            ("general.alignment", KvVal::U32(32)),
            ("split.no", KvVal::U16(0)),
            ("split.count", KvVal::U16(2)),
            ("split.tensors.count", KvVal::I32(total_backbone_tensors)),
            ("deepseek41.context_length", KvVal::U32(context_length)),
            ("deepseek41.embedding_length", KvVal::U32(hidden as u32)),
            ("deepseek41.block_count", KvVal::U32(num_layers as u32)),
            ("deepseek41.feed_forward_length", KvVal::U32(0)),
            ("deepseek41.attention.head_count", KvVal::U32(n_head as u32)),
            ("deepseek41.attention.head_count_kv", KvVal::U32(1)),
            (
                "deepseek41.attention.key_length",
                KvVal::U32(head_dim as u32),
            ),
            (
                "deepseek41.attention.value_length",
                KvVal::U32(head_dim as u32),
            ),
            (
                "deepseek41.attention.layer_norm_rms_epsilon",
                KvVal::F32(1e-20),
            ),
            (
                "deepseek41.attention.q_lora_rank",
                KvVal::U32(q_rank as u32),
            ),
            (
                "deepseek41.attention.sliding_window",
                KvVal::U32(swa as u32),
            ),
            (
                "deepseek41.attention.output_group_count",
                KvVal::U32(o_groups as u32),
            ),
            (
                "deepseek41.attention.output_lora_rank",
                KvVal::U32(o_rank as u32),
            ),
            (
                "deepseek41.attention.compress_ratios",
                KvVal::ArrU32(compress_ratios.to_vec()),
            ),
            (
                "deepseek41.attention.compress_rope_freq_base",
                KvVal::F32(100_000.0),
            ),
            (
                "deepseek41.attention.kv_source_layers",
                KvVal::ArrU32(kv_sources.to_vec()),
            ),
            (
                "deepseek41.attention.indexer.head_count",
                KvVal::U32(idx_nh as u32),
            ),
            (
                "deepseek41.attention.indexer.key_length",
                KvVal::U32(idx_hd as u32),
            ),
            (
                "deepseek41.attention.indexer.top_k",
                KvVal::U32(idx_top_k as u32),
            ),
            (
                "deepseek41.attention.indexer.source_layers",
                KvVal::ArrU32(idx_sources.to_vec()),
            ),
            (
                "deepseek41.attention.indexer.candidate_source_layer",
                KvVal::I32(cand_src),
            ),
            (
                "deepseek41.attention.indexer.candidate_top_k_blocks",
                KvVal::U32(cand_topk_blocks as u32),
            ),
            (
                "deepseek41.attention.indexer.candidate_block_size",
                KvVal::U32(cand_bs as u32),
            ),
            (
                "deepseek41.hyper_connection.count",
                KvVal::U32(hc_mult as u32),
            ),
            (
                "deepseek41.hyper_connection.sinkhorn_iterations",
                KvVal::U32(20),
            ),
            ("deepseek41.hyper_connection.epsilon", KvVal::F32(1e-6)),
            ("deepseek41.hash_layer_count", KvVal::U32(0)),
            ("deepseek41.expert_count", KvVal::U32(n_exp as u32)),
            (
                "deepseek41.expert_used_count",
                KvVal::U32(n_exp_used as u32),
            ),
            (
                "deepseek41.expert_feed_forward_length",
                KvVal::U32(exp_ff as u32),
            ),
            ("deepseek41.expert_shared_count", KvVal::U32(1)),
            ("deepseek41.expert_gating_func", KvVal::U32(4)),
            ("deepseek41.expert_weights_norm", KvVal::Bool(true)),
            ("deepseek41.expert_weights_scale", KvVal::F32(1.5)),
            ("deepseek41.expert_group_count", KvVal::U32(2)),
            ("deepseek41.expert_group_used_count", KvVal::U32(1)),
            ("deepseek41.swiglu_clamp_exp", KvVal::F32(10.0)),
            ("deepseek41.swiglu_clamp_shexp", KvVal::F32(10.0)),
            (
                "deepseek41.rope.dimension_count",
                KvVal::U32(rotary_dim as u32),
            ),
            ("deepseek41.rope.freq_base", KvVal::F32(10_000.0)),
            (
                "deepseek41.rope.scaling.type",
                KvVal::Str("yarn".to_owned()),
            ),
            ("deepseek41.rope.scaling.factor", KvVal::F32(4.0)),
            (
                "deepseek41.rope.scaling.original_context_length",
                KvVal::U32(128),
            ),
            ("deepseek41.rope.scaling.finetuned", KvVal::Bool(true)),
            ("deepseek41.rope.scaling.yarn_ext_factor", KvVal::F32(1.0)),
            ("deepseek41.rope.scaling.yarn_attn_factor", KvVal::F32(1.0)),
            ("deepseek41.rope.scaling.yarn_beta_fast", KvVal::F32(32.0)),
            ("deepseek41.rope.scaling.yarn_beta_slow", KvVal::F32(1.0)),
            ("deepseek41.ple.layers", KvVal::ArrU32(ple_layers)),
            ("deepseek41.ple.ngram_size", KvVal::U32(ple_ngram as u32)),
            (
                "deepseek41.ple.heads_per_ngram",
                KvVal::U32(ple_heads_per_ngram as u32),
            ),
            (
                "deepseek41.embedding_length_per_layer_input",
                KvVal::U32(ple_head_dim as u32),
            ),
            (
                "deepseek41.ple.layer_multipliers",
                KvVal::ArrU64(layer_multipliers),
            ),
            ("deepseek41.ple.head_offsets", KvVal::ArrU64(head_offsets)),
            (
                "deepseek41.ple.head_vocab_sizes",
                KvVal::ArrU64(head_vocab_sizes),
            ),
            ("deepseek41.engram.pad_token_id", KvVal::U32(0)),
            ("deepseek41.engram.token_map", KvVal::ArrI32(token_map)),
            ("tokenizer.ggml.model", KvVal::Str("gpt2".to_owned())),
            ("tokenizer.ggml.pre", KvVal::Str("deepseek-v3".to_owned())),
            ("tokenizer.ggml.tokens", KvVal::ArrStr(vocab_tokens)),
            ("tokenizer.ggml.merges", KvVal::ArrStr(Vec::new())),
            ("tokenizer.ggml.token_type", KvVal::ArrI32(token_types)),
            ("tokenizer.ggml.bos_token_id", KvVal::U32(0)),
            ("tokenizer.ggml.eos_token_id", KvVal::U32(1)),
            ("tokenizer.ggml.add_bos_token", KvVal::Bool(true)),
            ("tokenizer.ggml.add_eos_token", KvVal::Bool(false)),
        ];
        let shard2_kvs = vec![
            ("general.alignment", KvVal::U32(32)),
            ("split.no", KvVal::U16(1)),
            ("split.count", KvVal::U16(2)),
            ("split.tensors.count", KvVal::I32(total_backbone_tensors)),
        ];

        let shard1_path = dir.join("dsv41-synth-00001-of-00002.gguf");
        let shard2_path = dir.join("dsv41-synth-00002-of-00002.gguf");
        write_gguf_file(&shard1_path, &shard1_kvs, &shard1_tensors);
        write_gguf_file(&shard2_path, &shard2_kvs, &shard2_tensors);

        let ple_path = match ple_out_dir {
            Some(other) => other.join("custom-ple-table.gguf"),
            None => dir.join("Engram-IQ4_NL.gguf"),
        };
        let ple_tensor = TensorEntry {
            name: PLE_TENSOR_NAME.to_owned(),
            dims: vec![ple_head_dim as u64, total_ple_rows],
            ggml_type: GGML_TYPE_IQ4_NL,
            data: gen_iq4_nl(&mut rng, total_ple_rows as usize, ple_head_dim, 0.2),
        };
        write_gguf_file(
            &ple_path,
            &[("general.alignment", KvVal::U32(32))],
            &[ple_tensor],
        );

        SynthFixturePaths {
            shard1_path,
            #[cfg(feature = "device-tests")]
            ple_path,
        }
    }

    #[cfg(feature = "device-tests")]
    fn base_greedy_config(
        max_concurrency: usize,
        prefix_cache: Option<PrefixCacheConfig>,
        extra_gguf_shards: Vec<PathBuf>,
    ) -> EngineConfig {
        EngineConfig {
            context: 512,
            queue_capacity: 16,
            max_concurrency,
            ignore_model_generation_config: true,
            overrides: SamplingOverrides {
                temperature: Some(0.0),
                ..Default::default()
            },
            prefix_cache,
            speculative: None,
            disable_ane_accelerate: true,
            kv_format: metal::kv_pool::KvFormat::Bf16,
            activation_format: metal::nn::ActivationFormat::Bf16,
            kv_pool_bytes: None,
            gpu_keepalive: false,
            max_images: crate::config::DEFAULT_MAX_IMAGES,
            extra_gguf_shards,
            mmproj_path: None,
            disable_vision: false,
        }
    }

    #[cfg(feature = "device-tests")]
    fn collect_stream(stream: Stream) -> Result<(String, Outcome), GenerationError> {
        let mut text = String::new();
        while let Some(ev) = stream.next_event() {
            match ev {
                StreamEvent::Chunk { text: chunk } => text.push_str(&chunk),
                StreamEvent::Done(outcome) => return Ok((text, outcome)),
                StreamEvent::Failed(err) => return Err(err),
            }
        }
        panic!("stream ended without terminal event");
    }

    #[cfg(feature = "device-tests")]
    struct MockPressureSource {
        level: AtomicU8,
    }

    #[cfg(feature = "device-tests")]
    impl MockPressureSource {
        fn new(initial: MemoryPressureLevel) -> Self {
            let v = match initial {
                MemoryPressureLevel::Normal => 1,
                MemoryPressureLevel::Warn => 2,
                MemoryPressureLevel::Critical => 4,
            };
            Self {
                level: AtomicU8::new(v),
            }
        }

        fn set(&self, lvl: MemoryPressureLevel) {
            let v = match lvl {
                MemoryPressureLevel::Normal => 1,
                MemoryPressureLevel::Warn => 2,
                MemoryPressureLevel::Critical => 4,
            };
            self.level.store(v, Ordering::Release);
        }
    }

    #[cfg(feature = "device-tests")]
    impl MemoryPressureSource for MockPressureSource {
        fn level(&self) -> MemoryPressureLevel {
            MemoryPressureLevel::from_macos_raw(u32::from(self.level.load(Ordering::Acquire)))
        }
    }

    #[cfg(feature = "device-tests")]
    fn find_files_with_ext(root: &Path, ext: &str) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().and_then(|e| e.to_str()) == Some(ext) {
                    out.push(p);
                }
            }
        }
        out
    }

    #[cfg(feature = "device-tests")]
    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (f64::from(x), f64::from(y));
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    #[cfg(feature = "device-tests")]
    fn argmax(logits: &[f32]) -> usize {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    }

    #[test]
    fn detects_deepseek_v4_flash_gguf_file_and_dir_without_config_json() {
        let dir = TempDir::new("detect");
        let paths = build_synthetic_6l_fixture(&dir.path, None);

        assert!(!dir.path.join("config.json").exists());
        assert!(is_deepseek_v4_flash_path(&dir.path));
        assert!(is_deepseek_v4_flash_directory(&dir.path));
        assert!(is_deepseek_v4_flash_path(&paths.shard1_path));
        assert_eq!(detect_model_family(&dir.path), ModelFamily::DeepSeekV4Flash);
        assert_eq!(
            detect_model_family(&paths.shard1_path),
            ModelFamily::DeepSeekV4Flash
        );

        let empty = TempDir::new("empty");
        assert!(!is_deepseek_v4_flash_path(&empty.path));
        assert_eq!(detect_model_family(&empty.path), ModelFamily::Qwen3_5);
    }

    // -----------------------------------------------------------------------
    // Synthetic 6-Layer Mini-GGUF GPU Integration Tests (Device Required)
    // -----------------------------------------------------------------------

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_engine_open_extra_shards_streaming_and_reasoning_effort() {
        let model_dir = TempDir::new("open-extra");
        let ple_dir = TempDir::new("ple-separate");
        let paths = build_synthetic_6l_fixture(&model_dir.path, Some(&ple_dir.path));

        // 1. Open via shard-1 `.gguf` file + explicit `EngineConfig.extra_gguf_shards`!
        let cfg = base_greedy_config(2, None, vec![paths.ple_path.clone()]);
        let engine = Engine::open(&paths.shard1_path, cfg)
            .expect("Engine::open must load GGUF file + extra_gguf_shards");
        let info = engine.info();
        assert_eq!(info.num_hidden_layers, 6);
        assert_eq!(info.hidden_size, 256);
        assert_eq!(info.vocab_size, 262);
        assert!(engine.planned_uma_bytes().is_some_and(|b| b > 0));

        // 2. Chat requests with numeric reasoning_effort (`1..=100`, aliases, `0`/`off`, default 75).
        for effort in [
            None,
            Some("75"),
            Some("42"),
            Some("low"),
            Some("xhigh"),
            Some("0"),
            Some("off"),
        ] {
            let mut req = GenerationRequest::from_user("hello world");
            req.reasoning_effort = effort.map(str::to_string);
            req.max_tokens = Some(4);
            req.ignore_eos = true;
            let (text, outcome) = collect_stream(engine.submit(req).unwrap())
                .unwrap_or_else(|e| panic!("effort={effort:?} failed: {e}"));
            assert_eq!(outcome.finish_reason, FinishReason::MaxTokens);
            assert_eq!(outcome.generated_tokens, 4);
            assert!(!text.is_empty(), "effort={effort:?} must stream text");
        }

        // Default `None` must equal explicit `"75"` (and alias `"high"`).
        let run_chat = |effort: Option<&str>| {
            let mut req = GenerationRequest::from_user("deterministic effort check");
            req.reasoning_effort = effort.map(str::to_string);
            req.max_tokens = Some(5);
            req.ignore_eos = true;
            collect_stream(engine.submit(req).unwrap()).unwrap()
        };
        let (txt_default, out_default) = run_chat(None);
        let (txt_75, out_75) = run_chat(Some("75"));
        let (txt_high, out_high) = run_chat(Some("high"));
        assert_eq!(txt_default, txt_75);
        assert_eq!(txt_default, txt_high);
        assert_eq!(out_default.prompt_tokens, out_75.prompt_tokens);
        assert_eq!(out_default.prompt_tokens, out_high.prompt_tokens);

        // 3. Invalid reasoning_effort and conflicting enable_thinking must fail with InvalidRequest.
        for bad in ["101", "50.0", "-1", "bogus"] {
            let mut req = GenerationRequest::from_user("hi");
            req.reasoning_effort = Some(bad.to_string());
            let err = collect_stream(engine.submit(req).unwrap()).expect_err("must reject");
            assert!(
                matches!(err, GenerationError::InvalidRequest(_)),
                "bad={bad}: got {err:?}"
            );
        }
        let mut conflict = GenerationRequest::from_user("hi");
        conflict.enable_thinking = Some(false);
        conflict.reasoning_effort = Some("50".to_string());
        let err = collect_stream(engine.submit(conflict).unwrap()).expect_err("must reject");
        assert!(matches!(err, GenerationError::InvalidRequest(_)));

        engine.shutdown();

        // 4. Auto-discovered sibling PLE shard via directory path (no `extra_gguf_shards`).
        let auto_dir = TempDir::new("open-auto-ple");
        let _auto_paths = build_synthetic_6l_fixture(&auto_dir.path, None);
        let auto_engine = Engine::open(&auto_dir.path, base_greedy_config(2, None, Vec::new()))
            .expect("Engine::open must auto-discover sibling Engram-IQ4_NL.gguf");
        let mut req = GenerationRequest::from_user("auto ple");
        req.max_tokens = Some(3);
        req.ignore_eos = true;
        let (_, out) = collect_stream(auto_engine.submit(req).unwrap()).unwrap();
        assert_eq!(out.generated_tokens, 3);
        auto_engine.shutdown();
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_continuous_batching_c4_greedy_parity_vs_c1() {
        let dir = TempDir::new("batch-c4");
        let _paths = build_synthetic_6l_fixture(&dir.path, None);

        let prompts = [
            "alpha beta gamma delta",
            "the quick brown fox jumps",
            "0123456789 rust metal gpu",
            "deepseek v4 flash batch parity",
        ];

        // Baseline `c = 1` sequential outputs.
        let eng_c1 = Engine::open(&dir.path, base_greedy_config(1, None, Vec::new()))
            .expect("open c=1 engine");
        let mut baseline = Vec::new();
        for p in prompts {
            let mut req = GenerationRequest::from_prompt(p);
            req.max_tokens = Some(6);
            req.ignore_eos = true;
            let (text, out) = collect_stream(eng_c1.submit(req).unwrap()).unwrap();
            assert_eq!(out.generated_tokens, 6);
            baseline.push(text);
        }
        eng_c1.shutdown();

        // Concurrent `c = 4` batched outputs.
        let eng_c4 = Engine::open(&dir.path, base_greedy_config(4, None, Vec::new()))
            .expect("open c=4 engine");
        let streams: Vec<Stream> = prompts
            .iter()
            .map(|p| {
                let mut req = GenerationRequest::from_prompt(*p);
                req.max_tokens = Some(6);
                req.ignore_eos = true;
                eng_c4.submit(req).unwrap()
            })
            .collect();
        for (idx, stream) in streams.into_iter().enumerate() {
            let (text, out) = collect_stream(stream).unwrap();
            assert_eq!(out.generated_tokens, 6);
            assert_eq!(
                text, baseline[idx],
                "c=4 batched output must match c=1 greedy baseline for prompt {idx}"
            );
        }
        eng_c4.shutdown();
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_prefix_cache_cold_tier_restart_and_odd_partial_block_parity() {
        let model_dir = TempDir::new("prefix-parity");
        let cold_dir = TempDir::new("prefix-cold");
        let paths = build_synthetic_6l_fixture(&model_dir.path, None);

        // Prompt A has length 132 bytes -> with BOS = 133 tokens, OR let's verify
        // exact token counts directly with the GGUF tokenizer!
        // With 1-token-per-byte fallback + 1 BOS token:
        // - 131 ASCII bytes => 1 + 131 = 132 tokens => cached prefix depth = 131!
        //   Notice: `131 % 2 == 1` (odd `ratio = 2` compressor carry) AND
        //           `131 % 8 == 3` (partial `L20` candidate block) AND `131 > 128` (SWA boundary)!
        // - 11 ASCII bytes  => 1 + 11  = 12  tokens => cached prefix depth = 11!
        //   Notice: `11 % 2 == 1` AND `11 % 8 == 3`!
        let prompt_131: String = (0..131).map(|i| (b'a' + (i % 26) as u8) as char).collect();
        let prompt_11: String = "abcdefghijk".to_string();
        let rival_131: String = (0..131).map(|i| (b'A' + (i % 26) as u8) as char).collect();

        // Part A: Direct token + logit parity across cold prefill, RAM replay,
        // hot-evicted ColdTier restore, and simulated process restart at BOTH
        // `pos = 131` (`131 % 2 == 1`, `131 % 8 == 3`) AND `pos = 11` (`11 % 2 == 1`, `11 % 8 == 3`)!
        {
            let model =
                DeepSeekV4FlashModel::open(&paths.shard1_path, DeepSeekV4OpenOptions::default())
                    .expect("open model");
            let toks_132 = model.tokenizer().encode(&prompt_131, true).unwrap();
            assert_eq!(toks_132.len(), 132);
            let toks_12 = model.tokenizer().encode(&prompt_11, true).unwrap();
            assert_eq!(toks_12.len(), 12);
            let rival_132 = model.tokenizer().encode(&rival_131, true).unwrap();
            assert_eq!(rival_132.len(), 132);

            for (label, full_toks) in [("pos131", &toks_132), ("pos11", &toks_12)] {
                let split = full_toks.len() - 1;
                assert_eq!(split % 2, 1, "{label}: must test pos % 2 == 1");
                assert_eq!(split % 8, 3, "{label}: must test pos % 8 == 3");

                // (a) Cold prefill baseline: prefill prefix + decode final token + 4 more greedy tokens.
                let mut cold_state = model.new_state(512).unwrap();
                let cold_out = model
                    .prefill(
                        &mut cold_state,
                        full_toks,
                        32,
                        DeepSeekV4LogitMode::LastTokenPerLane,
                    )
                    .unwrap();
                let cold_first_logits = cold_out.logits.clone();
                let mut cold_gen = vec![argmax(&cold_first_logits) as u32];
                for _ in 0..4 {
                    let next = model
                        .decode_step(&mut cold_state, *cold_gen.last().unwrap())
                        .unwrap();
                    cold_gen.push(argmax(&next.logits) as u32);
                }

                // Build snapshot at exact `split` (`pos % 2 == 1` and `pos % 8 == 3`).
                let mut snap_state = model.new_state(512).unwrap();
                let _ = model
                    .prefill(
                        &mut snap_state,
                        &full_toks[..split],
                        32,
                        DeepSeekV4LogitMode::LastTokenPerLane,
                    )
                    .unwrap();
                assert_eq!(snap_state.seq_len(), split);
                assert_eq!(snap_state.partial_candidate_block_fill(), 3);
                let snap = Arc::new(model.capture_prefix_snapshot(&snap_state).unwrap());

                // Build rival snapshot to force hot RAM eviction of `snap`!
                let mut rival_state = model.new_state(512).unwrap();
                let _ = model
                    .prefill(
                        &mut rival_state,
                        &rival_132[..131],
                        32,
                        DeepSeekV4LogitMode::LastTokenPerLane,
                    )
                    .unwrap();
                let rival_snap = Arc::new(model.capture_prefix_snapshot(&rival_state).unwrap());

                let case_cold_dir = TempDir::new(&format!("cold-{label}"));
                // Hot budget fits ONE snapshot (not both!) so inserting rival evicts `snap` from RAM!
                let hot_budget = snap.payload_bytes().max(rival_snap.payload_bytes()) + 1024;
                let pcfg = PrefixCacheConfig {
                    page_size: 16,
                    gdn_chunk: 1,
                    hot_bytes: hot_budget as u64,
                    ttl_ms: 60_000,
                    admission_total_bytes: (hot_budget * 8) as u64,
                    admission_session_bytes: (hot_budget * 4) as u64,
                    salt: format!("parity-{label}"),
                    cold_dir: Some(case_cold_dir.path.clone()),
                    cold_disk_quota: Some(64 * 1024 * 1024),
                };
                let layout = deepseek_v4_layout_tag(model.config());
                let weights_key = derive_deepseek_v4_weights_key(&paths.shard1_path, &[]);

                let verify_restored = |stage: &str, restored_snap: &DeepSeekV4PrefixSnapshot| {
                    let mut st = model.new_state(512).unwrap();
                    model
                        .restore_prefix_snapshot(&mut st, restored_snap)
                        .unwrap();
                    assert_eq!(st.seq_len(), split);
                    assert_eq!(st.partial_candidate_block_fill(), 3);
                    let out = model.decode_step(&mut st, full_toks[split]).unwrap();
                    let cos = cosine_similarity(&cold_first_logits, &out.logits);
                    assert!(
                        cos >= 0.99999,
                        "{label} {stage}: logit cosine similarity {cos} < 0.99999"
                    );
                    let mut gen = vec![argmax(&out.logits) as u32];
                    for _ in 0..4 {
                        let next = model.decode_step(&mut st, *gen.last().unwrap()).unwrap();
                        gen.push(argmax(&next.logits) as u32);
                    }
                    assert_eq!(
                        gen, cold_gen,
                        "{label} {stage}: 100% greedy token parity failed"
                    );
                };

                {
                    let mut cache = DeepSeekV4PrefixCache::open(
                        &pcfg,
                        None,
                        "deepseek41/6",
                        &weights_key,
                        &layout,
                        hot_budget,
                        512,
                    )
                    .unwrap();
                    assert!(cache.insert(full_toks[..split].to_vec(), Arc::clone(&snap)));
                    // Wait for ColdTier persistence.
                    for _ in 0..500 {
                        cache.poll_cold(cold_unix_ms());
                        if cache.cold.as_ref().is_some_and(|s| {
                            s.tier.counters().persisted >= 1 && s.tier.pending_entries() == 0
                        }) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    assert!(
                        cache.cold.as_ref().unwrap().tier.counters().persisted >= 1,
                        "{label}: snapshot must persist to ColdTier"
                    );

                    // (b) RAM radix prefix replay.
                    let (ram_depth, ram_snap) = cache.match_longest(full_toks).expect("RAM hit");
                    assert_eq!(ram_depth, split);
                    verify_restored("RAM replay", &ram_snap);

                    // Evict `snap` from hot RAM by inserting rival!
                    assert!(cache.insert(rival_132[..131].to_vec(), Arc::clone(&rival_snap)));
                    assert_eq!(cache.entries.len(), 1);
                    assert_eq!(cache.entries[0].tokens, &rival_132[..131]);

                    // (c) Hot-evicted NVMe ColdTier restore!
                    let (cold_depth, cold_snap) = cache
                        .match_longest(full_toks)
                        .expect("hot-evicted ColdTier restore must hit");
                    assert_eq!(cold_depth, split);
                    verify_restored("ColdTier restore", &cold_snap);
                    // Drop `cache` to test clean `Drop` flush!
                }

                // (d) Simulated process restart recovery: fresh cache on same `cold_dir`.
                let mut reopened = DeepSeekV4PrefixCache::open(
                    &pcfg,
                    None,
                    "deepseek41/6",
                    &weights_key,
                    &layout,
                    hot_budget,
                    512,
                )
                .unwrap();
                assert!(reopened.entries.is_empty());
                // Non-blocking mode (`allow_blocking_cold_wait = false`) must recover the
                // snapshot purely via async enqueue + non-blocking polls without ever
                // falling back to the blocking wait path.
                let mut nb_hit = None;
                let mut attempts = 0usize;
                for _ in 0..200 {
                    attempts += 1;
                    nb_hit = reopened.match_longest_with_cold_wait(full_toks, false);
                    if nb_hit.is_some() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                let (restart_depth, restart_snap) = nb_hit.unwrap_or_else(|| {
                    panic!(
                        "non-blocking cold match must recover from ColdTier after {attempts} polls"
                    )
                });
                assert_eq!(restart_depth, split);
                verify_restored("process restart", &restart_snap);
            }
        }

        // Part B: End-to-end `Engine::open` parity across cold -> RAM hit -> restart ColdTier hit.
        let pcfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 16 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 64 * 1024 * 1024,
            admission_session_bytes: 32 * 1024 * 1024,
            salt: "e2e-restart".to_string(),
            cold_dir: Some(cold_dir.path.clone()),
            cold_disk_quota: Some(64 * 1024 * 1024),
        };
        let run_prompt = |eng: &Engine, prompt: &str| {
            let mut req = GenerationRequest::from_prompt(prompt);
            req.max_tokens = Some(5);
            req.ignore_eos = true;
            collect_stream(eng.submit(req).unwrap()).unwrap()
        };

        let (cold_text, cold_out) = {
            let eng = Engine::open(
                &model_dir.path,
                base_greedy_config(2, Some(pcfg.clone()), Vec::new()),
            )
            .expect("open engine with cold tier");
            let (t1, o1) = run_prompt(&eng, &prompt_131);
            assert_eq!(o1.cached_tokens, 0);
            assert_eq!(o1.cache_creation_tokens, 131);

            let (t2, o2) = run_prompt(&eng, &prompt_131);
            assert_eq!(o2.cached_tokens, 131);
            assert_eq!(t2, t1, "RAM prefix replay must match cold prefill 100%");
            eng.shutdown();
            (t1, o1)
        };
        assert_eq!(cold_out.generated_tokens, 5);

        // Restart fresh Engine against same `cold_dir`: must hit ColdTier at depth 131!
        let eng2 = Engine::open(
            &model_dir.path,
            base_greedy_config(2, Some(pcfg), Vec::new()),
        )
        .expect("reopen engine after simulated restart");
        let (restart_text, restart_out) = run_prompt(&eng2, &prompt_131);
        assert_eq!(
            restart_out.cached_tokens, 131,
            "restarted Engine must adopt depth=131 (pos%2==1, pos%8==3) from ColdTier"
        );
        assert_eq!(
            restart_text, cold_text,
            "restarted Engine ColdTier restore must match cold prefill 100%"
        );
        eng2.shutdown();
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_corrupt_crc_and_mismatched_namespace_fail_open() {
        let model_dir = TempDir::new("failopen-model");
        let cold_dir = TempDir::new("failopen-cold");
        let _paths = build_synthetic_6l_fixture(&model_dir.path, None);
        let prompt: String = (0..131).map(|i| (b'a' + (i % 26) as u8) as char).collect();

        let make_pcfg = |salt: &str| PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 16 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 64 * 1024 * 1024,
            admission_session_bytes: 32 * 1024 * 1024,
            salt: salt.to_string(),
            cold_dir: Some(cold_dir.path.clone()),
            cold_disk_quota: Some(64 * 1024 * 1024),
        };
        let run_prompt = |eng: &Engine| {
            let mut req = GenerationRequest::from_prompt(prompt.as_str());
            req.max_tokens = Some(4);
            req.ignore_eos = true;
            collect_stream(eng.submit(req).unwrap()).unwrap()
        };

        // 1. Seed ColdTier cleanly.
        let baseline_text = {
            let eng = Engine::open(
                &model_dir.path,
                base_greedy_config(1, Some(make_pcfg("ns-v1")), Vec::new()),
            )
            .unwrap();
            let (text, out) = run_prompt(&eng);
            assert_eq!(out.cache_creation_tokens, 131);
            eng.shutdown();
            text
        };

        // 2. Mismatched `NamespaceDigest` (different salt) -> clean miss & exact cold prefill!
        {
            let eng = Engine::open(
                &model_dir.path,
                base_greedy_config(1, Some(make_pcfg("ns-v2-different")), Vec::new()),
            )
            .unwrap();
            let (text, out) = run_prompt(&eng);
            assert_eq!(
                out.cached_tokens, 0,
                "mismatched NamespaceDigest must never adopt another namespace's state"
            );
            assert_eq!(text, baseline_text);
            eng.shutdown();
        }

        // 3. Corrupt `.dsv4c` immutable chunk CRC32C -> fails open cleanly to cold prefill!
        let chunks = find_files_with_ext(&cold_dir.path, "dsv4c");
        assert!(!chunks.is_empty(), "expected persisted .dsv4c chunk files");
        for chunk in &chunks {
            let mut raw = fs::read(chunk).unwrap();
            let mid = raw.len() / 2;
            raw[mid] ^= 0xff;
            fs::write(chunk, &raw).unwrap();
        }
        {
            let eng = Engine::open(
                &model_dir.path,
                base_greedy_config(1, Some(make_pcfg("ns-v1")), Vec::new()),
            )
            .unwrap();
            let (text, out) = run_prompt(&eng);
            assert_eq!(
                out.cached_tokens, 0,
                "corrupt .dsv4c chunk CRC32C must fail open as a clean miss"
            );
            assert_eq!(text, baseline_text);
            eng.shutdown();
        }

        // 4. Corrupt `.pay` outer ColdTier CRC32C -> fails open cleanly to cold prefill!
        let pays = find_files_with_ext(&cold_dir.path, "pay");
        assert!(!pays.is_empty(), "expected persisted ColdTier .pay files");
        for pay in &pays {
            let mut raw = fs::read(pay).unwrap();
            let mid = raw.len() / 2;
            raw[mid] ^= 0xff;
            fs::write(pay, &raw).unwrap();
        }
        {
            let eng = Engine::open(
                &model_dir.path,
                base_greedy_config(1, Some(make_pcfg("ns-v1")), Vec::new()),
            )
            .unwrap();
            let (text, out) = run_prompt(&eng);
            assert_eq!(
                out.cached_tokens, 0,
                "corrupt ColdTier .pay CRC32C must fail open as a clean miss"
            );
            assert_eq!(text, baseline_text);
            eng.shutdown();
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_unified_uma_and_engram_clock_lru_pressure_shedding() {
        let model_dir = TempDir::new("pressure");
        let _paths = build_synthetic_6l_fixture(&model_dir.path, None);
        let pressure = Arc::new(MockPressureSource::new(MemoryPressureLevel::Normal));

        let pcfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 8 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 16 * 1024 * 1024,
            admission_session_bytes: 8 * 1024 * 1024,
            salt: "pressure-test".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cfg = base_greedy_config(2, Some(pcfg), Vec::new());

        let mut resident = load_deepseek_v4_flash_resident(
            &model_dir.path,
            &cfg,
            None,
            Arc::clone(&pressure) as Arc<dyn MemoryPressureSource>,
            EngineOpenOptions::default(),
        )
        .expect("load resident with mock pressure");
        // Lower rearm cooldown for deterministic test transitions.
        resident.memory_guard =
            MemoryGuard::new(Arc::clone(&pressure) as Arc<dyn MemoryPressureSource>)
                .with_rearm_interval(Duration::from_millis(1))
                .with_warn_rearm_interval(Duration::from_millis(1));

        // Populate BOTH hot RAM prefix cache (2 divergent prompts) AND host `IQ4_NL` Engram Clock-LRU!
        let run_resident_job = |res: &mut DeepSeekV4FlashResident, prompt: &str| {
            let mut req = GenerationRequest::from_prompt(prompt);
            req.max_tokens = Some(2);
            req.ignore_eos = true;
            let cancel = crate::stream::Cancel::new();
            let events = Arc::new(crate::stream::EventQueue::new(64, cancel.clone()));
            let stream = Stream::new(Arc::clone(&events), cancel.clone());
            res.run(Job {
                request: req,
                events,
                cancel,
            });
            collect_stream(stream).expect("resident job must succeed")
        };

        let p1: String = (0..64).map(|i| (b'a' + (i % 26) as u8) as char).collect();
        let p2: String = (0..64).map(|i| (b'A' + (i % 26) as u8) as char).collect();
        let _ = run_resident_job(&mut resident, &p1);
        let _ = run_resident_job(&mut resident, &p2);

        let prefix_before = resident
            .prefix_cache
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .live_bytes();
        let engram_before = resident.current_engram_resident_bytes();
        assert!(prefix_before > 0, "hot prefix cache must be populated");
        assert!(
            engram_before > 0,
            "IQ4_NL Engram Clock-LRU must be populated"
        );

        // Force `Warn` shed directly via `shed_under_pressure` / `on_memory_pressure`:
        // Note `hot_bytes` is much larger than our tiny 6L snapshot, so tighten
        // `hot_budget_bytes` to match actual populated bytes so `warn_floor_held`
        // does not skip the Warn edge!
        {
            let mut cache = resident.prefix_cache.as_ref().unwrap().lock().unwrap();
            cache.hot_budget_bytes = prefix_before;
        }
        resident.engram_budget_bytes = engram_before;

        pressure.set(MemoryPressureLevel::Warn);
        resident.on_memory_pressure();

        let prefix_after_warn = resident
            .prefix_cache
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .live_bytes();
        let engram_after_warn = resident.current_engram_resident_bytes();
        assert!(
            prefix_after_warn < prefix_before,
            "Warn must trim hot prefix cache ({prefix_after_warn} < {prefix_before})"
        );
        assert!(
            engram_after_warn < engram_before,
            "Warn must shrink IQ4_NL Engram Clock-LRU ({engram_after_warn} < {engram_before})"
        );

        // Escalate to `Critical`: BOTH caches must shed completely to 0, while
        // preserving `IQ4_NL` Engram Clock-LRU capacity for future refill!
        pressure.set(MemoryPressureLevel::Critical);
        resident.on_memory_pressure();

        let prefix_after_crit = resident
            .prefix_cache
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .live_bytes();
        let engram_after_crit = resident.current_engram_resident_bytes();
        let engram_stats_after_crit = resident
            .model
            .engram_cache_stats()
            .expect("engram stats after Critical");
        assert_eq!(prefix_after_crit, 0, "Critical must clear hot prefix cache");
        assert_eq!(
            engram_after_crit, 0,
            "Critical must clear IQ4_NL Engram Clock-LRU"
        );
        assert_eq!(engram_stats_after_crit.len, 0);
        assert!(
            engram_stats_after_crit.capacity > 0,
            "Critical shed must preserve IQ4_NL Engram Clock-LRU capacity for recovery"
        );
        let hits_at_crit = engram_stats_after_crit.hits;

        // Return to `Normal` and issue new tokens: the Engram Clock-LRU must
        // refill cleanly and record fresh cache hits (`len > 0`, `hits > 0`).
        pressure.set(MemoryPressureLevel::Normal);
        resident.on_memory_pressure();
        let _ = run_resident_job(&mut resident, &p1);
        let p1_followup = format!("{p1}xyz");
        let _ = run_resident_job(&mut resident, &p1_followup);

        let engram_stats_refilled = resident
            .model
            .engram_cache_stats()
            .expect("engram stats after recovery");
        assert!(
            engram_stats_refilled.len > 0,
            "Engram Clock-LRU must refill after returning from Critical to Normal"
        );
        assert!(
            engram_stats_refilled.hits > hits_at_crit && engram_stats_refilled.hits > 0,
            "Engram Clock-LRU must record new cache hits after recovery (before={hits_at_crit}, after={})",
            engram_stats_refilled.hits
        );

        // Also verify `Engine::open_with_pressure_source` refuses submissions under Critical.
        let pressure2 = Arc::new(MockPressureSource::new(MemoryPressureLevel::Normal));
        let eng = Engine::open_with_pressure_source(
            &model_dir.path,
            base_greedy_config(1, None, Vec::new()),
            Arc::clone(&pressure2) as Arc<dyn MemoryPressureSource>,
        )
        .unwrap();
        pressure2.set(MemoryPressureLevel::Critical);
        assert!(matches!(
            eng.submit(GenerationRequest::from_user("blocked")),
            Err(EngineError::Overloaded(_))
        ));
        eng.shutdown();
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn thinking_budget_zero_immediate_inject_pushes_sampler_history_once() {
        let model_dir = TempDir::new("thinking-budget-zero-history");
        let _paths = build_synthetic_6l_fixture(&model_dir.path, None);
        let cfg = base_greedy_config(1, None, Vec::new());
        let pressure = Arc::new(MockPressureSource::new(MemoryPressureLevel::Normal));
        let mut resident = load_deepseek_v4_flash_resident(
            &model_dir.path,
            &cfg,
            None,
            pressure as Arc<dyn MemoryPressureSource>,
            EngineOpenOptions::default(),
        )
        .expect("open synthetic DeepSeekV4FlashResident");
        let boundary = resident
            .thinking_boundary
            .as_ref()
            .expect("synthetic fixture must have thinking boundary");
        let close_toks = ThinkingBudgetState::new(boundary.clone(), 0, true).take_pending_close();
        assert!(!close_toks.is_empty());

        let mut req = GenerationRequest::from_user("hello");
        req.thinking_budget = Some(0);
        req.max_tokens = Some(close_toks.len() as u32);
        req.ignore_eos = true;
        req.sampling.suffix_repetition_length = Some(SUFFIX_REPETITION_ALL);
        let rendered_prompt = prepare_deepseek_v4_prompt(
            &resident.model,
            None,
            resident.max_images,
            &req,
            req.validate_for_deepseek_v4_flash().unwrap(),
        )
        .unwrap();
        let cancel = crate::stream::Cancel::new();
        let events = Arc::new(crate::stream::EventQueue::new(64, cancel.clone()));
        let stream = Stream::new(Arc::clone(&events), cancel.clone());
        resident.run(Job {
            request: req,
            events,
            cancel,
        });
        let (_text, outcome) = collect_stream(stream).expect("thinking_budget=0 job must succeed");
        assert_eq!(outcome.generated_tokens, close_toks.len());

        let sampler = resident
            .free_samplers
            .last()
            .expect("recycled sampler must remain in pool");
        for &tok in &close_toks {
            let prompt_hits = rendered_prompt
                .prefix_keys
                .iter()
                .filter(|&&t| t == tok)
                .count() as u32;
            let inject_hits = close_toks.iter().filter(|&&t| t == tok).count() as u32;
            let expected = prompt_hits + inject_hits;
            let count = sampler.counts[tok as usize];
            assert_eq!(
                count, expected,
                "immediate_inject close token {tok} must be pushed to sampler history once per occurrence (expected {expected}, got {count})"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Synthetic `deepseek41v` `mmproj` Builder, Pure-Rust PNG Generator &
    // Multimodal Engine Integration Tests (`--features device-tests`)
    // -----------------------------------------------------------------------

    #[cfg(feature = "device-tests")]
    fn gen_bf16(rng: &mut Rng, count: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for _ in 0..count {
            let v = deepseek_v4_flash::round_f32_to_bf16_rne(rng.next_f32(scale));
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    #[cfg(feature = "device-tests")]
    fn write_synthetic_mmproj_gguf(
        path: &Path,
        precision: MmprojPrecision,
        projector_type: &str,
        projection_dim: usize,
        seed: u64,
    ) {
        let mut rng = Rng::new(seed);
        let d = 128usize;
        let block_count = 2usize;
        let num_heads = 2usize; // head_dim = 64
        let ff = 256usize;
        let p = 14usize;
        let scale_factor = 3usize;
        let aligner_in = d * scale_factor * scale_factor; // 1152 (multiple of 32)
        let proj = projection_dim;

        let make_mat = |rng: &mut Rng, rows: usize, cols: usize, scale: f32| -> (u32, Vec<u8>) {
            match precision {
                MmprojPrecision::Bf16 => (GGML_TYPE_BF16, gen_bf16(rng, rows * cols, scale)),
                MmprojPrecision::Q8_0 => (GGML_TYPE_Q8_0, gen_q8_0(rng, rows, cols, scale)),
            }
        };

        let mut tensors = Vec::new();
        tensors.push(TensorEntry {
            name: "v.patch_embd.weight".to_owned(),
            dims: vec![p as u64, p as u64, 3, d as u64],
            ggml_type: GGML_TYPE_F32,
            data: gen_f32(&mut rng, d * 3 * p * p, 0.08, 0.0),
        });
        tensors.push(TensorEntry {
            name: "v.patch_embd.bias".to_owned(),
            dims: vec![d as u64],
            ggml_type: GGML_TYPE_F32,
            data: gen_f32(&mut rng, d, 0.05, 0.0),
        });

        for blk in 0..block_count {
            tensors.push(TensorEntry {
                name: format!("v.blk.{blk}.ln1.weight"),
                dims: vec![d as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, d, 0.05, 1.0),
            });
            let (ty, data) = make_mat(&mut rng, 3 * d, d, 0.12);
            tensors.push(TensorEntry {
                name: format!("v.blk.{blk}.attn_qkv.weight"),
                dims: vec![d as u64, (3 * d) as u64],
                ggml_type: ty,
                data,
            });
            tensors.push(TensorEntry {
                name: format!("v.blk.{blk}.attn_qkv.bias"),
                dims: vec![(3 * d) as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, 3 * d, 0.05, 0.0),
            });
            let (ty, data) = make_mat(&mut rng, d, d, 0.12);
            tensors.push(TensorEntry {
                name: format!("v.blk.{blk}.attn_out.weight"),
                dims: vec![d as u64, d as u64],
                ggml_type: ty,
                data,
            });
            tensors.push(TensorEntry {
                name: format!("v.blk.{blk}.attn_out.bias"),
                dims: vec![d as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, d, 0.05, 0.0),
            });
            tensors.push(TensorEntry {
                name: format!("v.blk.{blk}.ln2.weight"),
                dims: vec![d as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, d, 0.05, 1.0),
            });
            let (ty, data) = make_mat(&mut rng, ff, d, 0.12);
            tensors.push(TensorEntry {
                name: format!("v.blk.{blk}.ffn_gate.weight"),
                dims: vec![d as u64, ff as u64],
                ggml_type: ty,
                data,
            });
            let (ty, data) = make_mat(&mut rng, ff, d, 0.12);
            tensors.push(TensorEntry {
                name: format!("v.blk.{blk}.ffn_up.weight"),
                dims: vec![d as u64, ff as u64],
                ggml_type: ty,
                data,
            });
            let (ty, data) = make_mat(&mut rng, d, ff, 0.12);
            tensors.push(TensorEntry {
                name: format!("v.blk.{blk}.ffn_down.weight"),
                dims: vec![ff as u64, d as u64],
                ggml_type: ty,
                data,
            });
        }

        tensors.push(TensorEntry {
            name: "v.post_ln.weight".to_owned(),
            dims: vec![d as u64],
            ggml_type: GGML_TYPE_F32,
            data: gen_f32(&mut rng, d, 0.05, 1.0),
        });
        let (ty, data) = make_mat(&mut rng, proj, aligner_in, 0.08);
        tensors.push(TensorEntry {
            name: "mm.1.weight".to_owned(),
            dims: vec![aligner_in as u64, proj as u64],
            ggml_type: ty,
            data,
        });
        tensors.push(TensorEntry {
            name: "mm.1.bias".to_owned(),
            dims: vec![proj as u64],
            ggml_type: GGML_TYPE_F32,
            data: gen_f32(&mut rng, proj, 0.05, 0.0),
        });
        let (ty, data) = make_mat(&mut rng, proj, proj, 0.08);
        tensors.push(TensorEntry {
            name: "mm.2.weight".to_owned(),
            dims: vec![proj as u64, proj as u64],
            ggml_type: ty,
            data,
        });
        tensors.push(TensorEntry {
            name: "mm.2.bias".to_owned(),
            dims: vec![proj as u64],
            ggml_type: GGML_TYPE_F32,
            data: gen_f32(&mut rng, proj, 0.05, 0.0),
        });
        tensors.push(TensorEntry {
            name: "v.token_embd.img_start".to_owned(),
            dims: vec![proj as u64],
            ggml_type: GGML_TYPE_F32,
            data: gen_f32(&mut rng, proj, 0.25, 0.0),
        });
        tensors.push(TensorEntry {
            name: "v.token_embd.img_end".to_owned(),
            dims: vec![proj as u64],
            ggml_type: GGML_TYPE_F32,
            data: gen_f32(&mut rng, proj, 0.25, 0.0),
        });
        tensors.push(TensorEntry {
            name: "v.image_newline".to_owned(),
            dims: vec![proj as u64],
            ggml_type: GGML_TYPE_F32,
            data: gen_f32(&mut rng, proj, 0.25, 0.0),
        });

        let kvs = vec![
            ("general.architecture", KvVal::Str("clip".to_owned())),
            ("general.type", KvVal::Str("mmproj".to_owned())),
            ("general.alignment", KvVal::U32(32)),
            ("clip.projector_type", KvVal::Str(projector_type.to_owned())),
            ("clip.has_vision_encoder", KvVal::Bool(true)),
            ("clip.vision.embedding_length", KvVal::U32(d as u32)),
            ("clip.vision.block_count", KvVal::U32(block_count as u32)),
            (
                "clip.vision.attention.head_count",
                KvVal::U32(num_heads as u32),
            ),
            ("clip.vision.feed_forward_length", KvVal::U32(ff as u32)),
            ("clip.vision.patch_size", KvVal::U32(p as u32)),
            ("clip.vision.image_size", KvVal::U32(28)),
            // `0` disables upscaling to 295,936 px so synthetic 28x28..56x56 test
            // images stay compact (`4..8` visual tokens) inside our 512-token fixture.
            ("clip.vision.image_min_pixels", KvVal::U32(0)),
            ("clip.vision.image_mean", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
            ("clip.vision.image_std", KvVal::ArrF32(vec![0.5, 0.5, 0.5])),
            ("clip.vision.attention.layer_norm_epsilon", KvVal::F32(1e-6)),
            (
                "clip.vision.projector.scale_factor",
                KvVal::U32(scale_factor as u32),
            ),
            ("clip.vision.projection_dim", KvVal::U32(proj as u32)),
            ("clip.use_silu", KvVal::Bool(false)),
        ];
        write_gguf_file(path, &kvs, &tensors);
    }

    #[cfg(feature = "device-tests")]
    fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in chunk_type.iter().chain(data.iter()) {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    #[cfg(feature = "device-tests")]
    fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(data);
        out.extend_from_slice(&png_crc32(chunk_type, data).to_be_bytes());
    }

    /// Encode a deterministic uncompressed RGB PNG of exact dimensions `(width, height)`.
    #[cfg(feature = "device-tests")]
    fn encode_test_rgb_png(
        width: u32,
        height: u32,
        pixel_fn: impl Fn(u32, u32) -> [u8; 3],
    ) -> Vec<u8> {
        let row_bytes = 1 + (width as usize) * 3;
        let mut raw = Vec::with_capacity(row_bytes * (height as usize));
        for y in 0..height {
            raw.push(0u8); // filter type 0 (None)
            for x in 0..width {
                let [r, g, b] = pixel_fn(x, y);
                raw.push(r);
                raw.push(g);
                raw.push(b);
            }
        }
        assert!(raw.len() <= u16::MAX as usize);

        // RFC 1950 zlib stream wrapping a single RFC 1951 uncompressed stored block.
        let mut zlib = Vec::with_capacity(2 + 5 + raw.len() + 4);
        zlib.push(0x78);
        zlib.push(0x01);
        zlib.push(0x01); // BFINAL=1, BTYPE=00 (stored)
        let len_u16 = raw.len() as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw);

        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in &raw {
            s1 = (s1 + u32::from(b)) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        let adler = (s2 << 16) | s1;
        zlib.extend_from_slice(&adler.to_be_bytes());

        let mut png = Vec::new();
        png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(8); // bit depth
        ihdr.push(2); // RGB color type
        ihdr.push(0); // compression
        ihdr.push(0); // filter
        ihdr.push(0); // interlace
        push_png_chunk(&mut png, b"IHDR", &ihdr);
        push_png_chunk(&mut png, b"IDAT", &zlib);
        push_png_chunk(&mut png, b"IEND", &[]);
        png
    }

    #[cfg(feature = "device-tests")]
    fn image_part(png: Vec<u8>) -> ContentPart {
        use crate::request::{RawFrame, VisualPart};
        ContentPart::Visual(VisualPart {
            kind: VisualKind::Image,
            frames: vec![RawFrame {
                seconds: 0.0,
                source: VisualSource::Inline(png),
            }],
        })
    }

    #[cfg(feature = "device-tests")]
    fn request_from_messages(messages: Vec<Message>) -> GenerationRequest {
        let mut req = GenerationRequest::from_user("");
        req.messages = messages;
        req
    }

    #[cfg(feature = "device-tests")]
    fn multimodal_user_request(parts: Vec<ContentPart>, max_tokens: u32) -> GenerationRequest {
        use crate::request::Content;
        let mut req = request_from_messages(vec![Message::with_content(
            Role::User,
            Content::from_parts(parts),
        )]);
        req.max_tokens = Some(max_tokens);
        req.ignore_eos = true;
        req
    }

    #[cfg(feature = "device-tests")]
    fn run_resident_req(
        resident: &mut DeepSeekV4FlashResident,
        req: GenerationRequest,
    ) -> Result<(String, Outcome), GenerationError> {
        let cancel = crate::stream::Cancel::new();
        let events = Arc::new(crate::stream::EventQueue::new(64, cancel.clone()));
        let stream = Stream::new(Arc::clone(&events), cancel.clone());
        resident.run(Job {
            request: req,
            events,
            cancel,
        });
        collect_stream(stream)
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_text_only_and_no_vision_incur_zero_uma_and_reject_images() {
        let dir = TempDir::new("vision-disabled");
        let _paths = build_synthetic_6l_fixture(&dir.path, None);
        let png = encode_test_rgb_png(28, 28, |_, _| [220, 40, 30]);

        // 1. No mmproj present -> text-only boot, zero vision UMA, images fail fast.
        let pressure = Arc::new(MockPressureSource::new(MemoryPressureLevel::Normal));
        let mut res_no_mmproj = load_deepseek_v4_flash_resident(
            &dir.path,
            &base_greedy_config(2, None, Vec::new()),
            None,
            Arc::clone(&pressure) as Arc<dyn MemoryPressureSource>,
            EngineOpenOptions::default(),
        )
        .expect("text-only resident must open cleanly without mmproj");
        assert!(res_no_mmproj.vision_encoder.is_none());
        let text_only_uma = res_no_mmproj.planned_uma_bytes;

        let mut text_req = GenerationRequest::from_user("plain text turn");
        text_req.max_tokens = Some(3);
        text_req.ignore_eos = true;
        let (_, text_out) = run_resident_req(&mut res_no_mmproj, text_req).unwrap();
        assert_eq!(text_out.generated_tokens, 3);

        let img_req = multimodal_user_request(
            vec![
                ContentPart::Text("describe: ".into()),
                image_part(png.clone()),
            ],
            3,
        );
        let err = run_resident_req(&mut res_no_mmproj, img_req)
            .expect_err("image request must fail when no mmproj loaded");
        assert!(
            matches!(err, GenerationError::InvalidRequest(_)),
            "expected InvalidRequest, got {err:?}"
        );
        drop(res_no_mmproj);

        // 2. Place a compatible BF16 mmproj adjacent, but pass `disable_vision: true` (`--no-vision`):
        // must NOT load vision encoder, must keep exact text-only UMA, and must reject images.
        let mmproj_path = dir.path.join("mmproj-DeepSeek-V4.1-Flash-BF16.gguf");
        write_synthetic_mmproj_gguf(
            &mmproj_path,
            MmprojPrecision::Bf16,
            VISION_PROJECTOR_TYPE,
            256,
            0xB001,
        );
        let cfg_disabled = base_greedy_config(2, None, Vec::new()).with_disable_vision(true);
        let mut res_disabled = load_deepseek_v4_flash_resident(
            &dir.path,
            &cfg_disabled,
            None,
            pressure as Arc<dyn MemoryPressureSource>,
            EngineOpenOptions::default(),
        )
        .expect("--no-vision resident must open cleanly even when mmproj exists");
        assert!(res_disabled.vision_encoder.is_none());
        assert_eq!(
            res_disabled.planned_uma_bytes, text_only_uma,
            "--no-vision must incur exact 0 B vision UMA overhead"
        );
        let img_req = multimodal_user_request(vec![image_part(png)], 3);
        let err = run_resident_req(&mut res_disabled, img_req)
            .expect_err("image request must fail under --no-vision");
        assert!(matches!(err, GenerationError::InvalidRequest(_)));
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_explicit_invalid_mmproj_fails_fast_at_open() {
        let dir = TempDir::new("invalid-mmproj");
        let _paths = build_synthetic_6l_fixture(&dir.path, None);

        // 1. Missing file.
        let missing = dir.path.join("does-not-exist-mmproj.gguf");
        let Err(err) = Engine::open(
            &dir.path,
            base_greedy_config(1, None, Vec::new()).with_mmproj_path(Some(missing)),
        ) else {
            panic!("missing explicit --mmproj must fail fast");
        };
        assert!(matches!(err, EngineError::Model(_)), "got {err:?}");

        // 2. Wrong clip.projector_type.
        let wrong_proj = dir.path.join("other-projector.gguf");
        write_synthetic_mmproj_gguf(&wrong_proj, MmprojPrecision::Bf16, "qwen3vl", 256, 0xB002);
        let Err(err) = Engine::open(
            &dir.path,
            base_greedy_config(1, None, Vec::new()).with_mmproj_path(Some(wrong_proj)),
        ) else {
            panic!("wrong projector_type must fail fast");
        };
        assert!(matches!(err, EngineError::Model(_)), "got {err:?}");
        assert!(
            err.to_string().contains("projector_type"),
            "error must explain projector_type mismatch: {err}"
        );

        // 3. Wrong clip.vision.projection_dim (512 != 256).
        let wrong_dim = dir.path.join("wrong-dim.gguf");
        write_synthetic_mmproj_gguf(
            &wrong_dim,
            MmprojPrecision::Bf16,
            VISION_PROJECTOR_TYPE,
            512,
            0xB003,
        );
        let Err(err) = Engine::open(
            &dir.path,
            base_greedy_config(1, None, Vec::new()).with_mmproj_path(Some(wrong_dim)),
        ) else {
            panic!("wrong projection_dim must fail fast");
        };
        assert!(matches!(err, EngineError::Model(_)), "got {err:?}");
        assert!(
            err.to_string().contains("projection_dim"),
            "error must explain projection_dim mismatch: {err}"
        );

        // 4. Corrupt bytes.
        let corrupt = dir.path.join("corrupt-mmproj.gguf");
        fs::write(&corrupt, b"NOT_A_GGUF_FILE").unwrap();
        let Err(err) = Engine::open(
            &dir.path,
            base_greedy_config(1, None, Vec::new()).with_mmproj_path(Some(corrupt)),
        ) else {
            panic!("corrupt explicit --mmproj must fail fast");
        };
        assert!(matches!(err, EngineError::Model(_)), "got {err:?}");
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_auto_discovers_bf16_over_q8_and_honors_explicit_override_and_uma() {
        let dir = TempDir::new("autodiscover-mmproj");
        let _paths = build_synthetic_6l_fixture(&dir.path, None);

        let bf16_path = dir.path.join("mmproj-DeepSeek-V4.1-Flash-BF16.gguf");
        let q8_path = dir.path.join("mmproj-DeepSeek-V4.1-Flash-Q8_0.gguf");
        write_synthetic_mmproj_gguf(
            &bf16_path,
            MmprojPrecision::Bf16,
            VISION_PROJECTOR_TYPE,
            256,
            0xC001,
        );
        write_synthetic_mmproj_gguf(
            &q8_path,
            MmprojPrecision::Q8_0,
            VISION_PROJECTOR_TYPE,
            256,
            0xC002,
        );

        let pressure = Arc::new(MockPressureSource::new(MemoryPressureLevel::Normal));

        // Text-only baseline UMA (`disable_vision: true`).
        let res_off = load_deepseek_v4_flash_resident(
            &dir.path,
            &base_greedy_config(2, None, Vec::new()).with_disable_vision(true),
            None,
            Arc::clone(&pressure) as Arc<dyn MemoryPressureSource>,
            EngineOpenOptions::default(),
        )
        .unwrap();
        let off_uma = res_off.planned_uma_bytes;
        drop(res_off);

        // Default config auto-discovers BF16 over Q8_0.
        let mut res_auto = load_deepseek_v4_flash_resident(
            &dir.path,
            &base_greedy_config(2, None, Vec::new()),
            None,
            Arc::clone(&pressure) as Arc<dyn MemoryPressureSource>,
            EngineOpenOptions::default(),
        )
        .expect("auto-discovery must open BF16 mmproj");
        let enc_auto = res_auto
            .vision_encoder
            .as_ref()
            .expect("vision encoder must be loaded");
        assert_eq!(enc_auto.precision(), MmprojPrecision::Bf16);
        let bf16_bytes = enc_auto.resident_weight_bytes();
        assert!(bf16_bytes > 0);
        assert!(
            res_auto.planned_uma_bytes >= off_uma.saturating_add(bf16_bytes / 2),
            "planned UMA must account for resident BF16 mmproj bytes (off={off_uma}, auto={}, bf16={bf16_bytes})",
            res_auto.planned_uma_bytes
        );

        // Explicit `--mmproj <q8_0>` overrides BF16 auto-discovery and runs end-to-end.
        let mut res_q8 = load_deepseek_v4_flash_resident(
            &dir.path,
            &base_greedy_config(2, None, Vec::new()).with_mmproj_path(Some(q8_path)),
            None,
            pressure as Arc<dyn MemoryPressureSource>,
            EngineOpenOptions::default(),
        )
        .expect("explicit Q8_0 mmproj must override auto-discovery");
        let enc_q8 = res_q8
            .vision_encoder
            .as_ref()
            .expect("Q8_0 vision encoder must be loaded");
        assert_eq!(enc_q8.precision(), MmprojPrecision::Q8_0);
        assert!(enc_q8.resident_weight_bytes() < bf16_bytes);

        let png = encode_test_rgb_png(28, 28, |x, y| {
            [(x * 9) as u8, (y * 9) as u8, ((x + y) * 4) as u8]
        });
        let req = multimodal_user_request(
            vec![
                ContentPart::Text("describe image: ".into()),
                image_part(png),
            ],
            4,
        );
        let (text_bf16, out_bf16) = run_resident_req(&mut res_auto, req.clone()).unwrap();
        let (text_q8, out_q8) = run_resident_req(&mut res_q8, req).unwrap();
        assert_eq!(out_bf16.generated_tokens, 4);
        assert_eq!(out_q8.generated_tokens, 4);
        assert_eq!(out_bf16.prompt_tokens, out_q8.prompt_tokens);
        assert!(!text_bf16.is_empty());
        assert!(!text_q8.is_empty());
        assert_eq!(res_auto.vision_encode_count, 1);
        assert_eq!(res_q8.vision_encode_count, 1);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_admission_guards_reject_video_max_images_and_literal_placeholder_before_vit(
    ) {
        use crate::request::{RawFrame, VisualPart};

        let dir = TempDir::new("admission-guards");
        let _paths = build_synthetic_6l_fixture(&dir.path, None);
        let mmproj_path = dir.path.join("mmproj-DeepSeek-V4.1-Flash-BF16.gguf");
        write_synthetic_mmproj_gguf(
            &mmproj_path,
            MmprojPrecision::Bf16,
            VISION_PROJECTOR_TYPE,
            256,
            0xD001,
        );

        let mut cfg = base_greedy_config(2, None, Vec::new());
        cfg.max_images = 2;
        let pressure = Arc::new(MockPressureSource::new(MemoryPressureLevel::Normal));
        let mut resident = load_deepseek_v4_flash_resident(
            &dir.path,
            &cfg,
            None,
            pressure as Arc<dyn MemoryPressureSource>,
            EngineOpenOptions::default(),
        )
        .unwrap();

        let png = encode_test_rgb_png(28, 28, |_, _| [10, 200, 30]);

        // 1. Video FrameSequence rejected before ViT.
        let video_req = multimodal_user_request(
            vec![ContentPart::Visual(VisualPart {
                kind: VisualKind::FrameSequence,
                frames: vec![
                    RawFrame {
                        seconds: 0.0,
                        source: VisualSource::Inline(png.clone()),
                    },
                    RawFrame {
                        seconds: 1.0,
                        source: VisualSource::Inline(png.clone()),
                    },
                ],
            })],
            3,
        );
        let err = run_resident_req(&mut resident, video_req)
            .expect_err("video FrameSequence must be rejected");
        assert!(matches!(err, GenerationError::InvalidRequest(_)));
        assert_eq!(resident.vision_encode_count, 0);

        // 2. Exceeding max_images (3 > 2) rejected before ViT decoding/encoding.
        let too_many_req = multimodal_user_request(
            vec![
                image_part(png.clone()),
                image_part(png.clone()),
                image_part(png.clone()),
            ],
            3,
        );
        let err = run_resident_req(&mut resident, too_many_req)
            .expect_err("requests exceeding max_images must fail fast");
        assert!(matches!(err, GenerationError::InvalidRequest(_)));
        assert_eq!(resident.vision_encode_count, 0);

        // 3. Literal `<｜deepseek_image｜>` typed in user text alongside a real image
        // must be preserved as literal text and NEVER mistaken for a second image.
        let literal_req = multimodal_user_request(
            vec![
                ContentPart::Text(format!("explain {IMAGE_PLACEHOLDER} token").into()),
                image_part(png),
            ],
            3,
        );
        let prepared = prepare_deepseek_v4_prompt(
            &resident.model,
            resident
                .vision_encoder
                .as_ref()
                .map(|enc| enc.preprocess_config())
                .as_ref(),
            resident.max_images,
            &literal_req,
            ReasoningEffort::Disabled,
        )
        .expect("literal IMAGE_PLACEHOLDER in user prose must lower cleanly");
        let image_segments = prepared
            .segments
            .iter()
            .filter(|seg| seg.is_image())
            .count();
        assert_eq!(
            image_segments, 1,
            "literal placeholder in user prose must not create an extra image segment"
        );
        let out = run_resident_req(&mut resident, literal_req)
            .expect("multimodal prompt with literal placeholder in prose must succeed");
        let (_text, outcome) = out;
        assert!(outcome.generated_tokens > 0);
        assert_eq!(resident.vision_encode_count, 1);

        // 4. JSON object keys and nested values containing literal IMAGE_PLACEHOLDER
        // are both escaped cleanly so tool schemas/arguments never trigger mismatch.
        let mut schema = serde_json::json!({
            format!("key_{IMAGE_PLACEHOLDER}"): {
                "nested": format!("val_{IMAGE_PLACEHOLDER}")
            }
        });
        assert!(json_contains_placeholder(&schema));
        escape_json_placeholder(&mut schema, "__ESC__");
        assert!(!json_contains_placeholder(&schema));
        assert!(schema.get("key___ESC__").is_some());
        assert_eq!(schema["key___ESC__"]["nested"], "val___ESC__");
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_multimodal_c4_mixed_batching_greedy_parity_vs_c1() {
        let dir = TempDir::new("mm-batch-c4");
        let _paths = build_synthetic_6l_fixture(&dir.path, None);
        let mmproj_path = dir.path.join("mmproj-DeepSeek-V4.1-Flash-BF16.gguf");
        write_synthetic_mmproj_gguf(
            &mmproj_path,
            MmprojPrecision::Bf16,
            VISION_PROJECTOR_TYPE,
            256,
            0xE001,
        );

        let img_red = encode_test_rgb_png(28, 28, |_, _| [240, 20, 20]);
        let img_green = encode_test_rgb_png(42, 28, |x, _| [(x * 5) as u8, 220, 40]);
        let img_blue = encode_test_rgb_png(28, 42, |_, y| [30, (y * 5) as u8, 235]);

        let requests = vec![
            // Lane 0: single-image multimodal chat request.
            multimodal_user_request(
                vec![
                    ContentPart::Text("first image: ".into()),
                    image_part(img_red),
                    ContentPart::Text(" what color?".into()),
                ],
                6,
            ),
            // Lane 1: text-only chat request.
            {
                let mut r = GenerationRequest::from_user("alpha beta gamma delta");
                r.max_tokens = Some(6);
                r.ignore_eos = true;
                r
            },
            // Lane 2: multi-image (2 images) multimodal chat request.
            multimodal_user_request(
                vec![
                    ContentPart::Text("compare ".into()),
                    image_part(img_green),
                    ContentPart::Text(" with ".into()),
                    image_part(img_blue),
                    ContentPart::Text(" carefully.".into()),
                ],
                6,
            ),
            // Lane 3: text-only raw prompt request.
            {
                let mut r = GenerationRequest::from_prompt("deepseek v4 flash mixed batch");
                r.max_tokens = Some(6);
                r.ignore_eos = true;
                r
            },
        ];

        // Baseline: sequential uncached `c = 1`.
        let eng_c1 = Engine::open(&dir.path, base_greedy_config(1, None, Vec::new()))
            .expect("open c=1 multimodal engine");
        let mut baseline = Vec::with_capacity(requests.len());
        for req in &requests {
            let (text, out) = collect_stream(eng_c1.submit(req.clone()).unwrap()).unwrap();
            assert_eq!(out.generated_tokens, 6);
            baseline.push((text, out.prompt_tokens));
        }
        eng_c1.shutdown();

        // Concurrent `c = 4` mixed (2 multimodal + 2 text-only) batch.
        let eng_c4 = Engine::open(&dir.path, base_greedy_config(4, None, Vec::new()))
            .expect("open c=4 multimodal engine");
        let streams: Vec<Stream> = requests
            .iter()
            .map(|r| eng_c4.submit(r.clone()).unwrap())
            .collect();
        for (idx, stream) in streams.into_iter().enumerate() {
            let (text, out) = collect_stream(stream).unwrap();
            assert_eq!(out.generated_tokens, 6);
            assert_eq!(out.prompt_tokens, baseline[idx].1);
            assert_eq!(
                text, baseline[idx].0,
                "c=4 mixed text+image batch lane {idx} must match uncached c=1 greedy baseline 100%"
            );
        }
        eng_c4.shutdown();
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_visual_prefix_cache_ram_cold_tier_skip_vit_and_negative_control() {
        use crate::request::Content;

        let model_dir = TempDir::new("vis-cache-model");
        let cold_dir = TempDir::new("vis-cache-cold");
        let _paths = build_synthetic_6l_fixture(&model_dir.path, None);
        let bf16_mmproj = model_dir.path.join("mmproj-DeepSeek-V4.1-Flash-BF16.gguf");
        let q8_mmproj = model_dir.path.join("mmproj-DeepSeek-V4.1-Flash-Q8_0.gguf");
        write_synthetic_mmproj_gguf(
            &bf16_mmproj,
            MmprojPrecision::Bf16,
            VISION_PROJECTOR_TYPE,
            256,
            0xF001,
        );
        write_synthetic_mmproj_gguf(
            &q8_mmproj,
            MmprojPrecision::Q8_0,
            VISION_PROJECTOR_TYPE,
            256,
            0xF002,
        );

        // Two DIFFERENT images with IDENTICAL pixel dimensions (56x56 -> 8 visual tokens).
        let img_a = encode_test_rgb_png(56, 56, |x, y| {
            [(240u32.saturating_sub(x * 2)) as u8, 20, (y * 3) as u8]
        });
        let img_b = encode_test_rgb_png(56, 56, |x, y| {
            [
                15,
                (230u32.saturating_sub(y * 2)) as u8,
                (200 - x * 2) as u8,
            ]
        });
        assert_eq!(img_a.len(), img_b.len());

        let turn1_a = multimodal_user_request(
            vec![
                ContentPart::Text("Inspect this diagram carefully: ".into()),
                image_part(img_a.clone()),
                ContentPart::Text(" Summarize its main feature.".into()),
            ],
            5,
        );
        let turn1_b = multimodal_user_request(
            vec![
                ContentPart::Text("Inspect this diagram carefully: ".into()),
                image_part(img_b.clone()),
                ContentPart::Text(" Summarize its main feature.".into()),
            ],
            5,
        );
        let alt_q_a = multimodal_user_request(
            vec![
                ContentPart::Text("Inspect this diagram carefully: ".into()),
                image_part(img_a.clone()),
                ContentPart::Text(" What is in the top corner?".into()),
            ],
            5,
        );

        // Uncached baselines for turn1_a, alt_q_a, turn1_b, and a multi-turn continuation.
        let pressure = Arc::new(MockPressureSource::new(MemoryPressureLevel::Normal));
        let (base_a_text, base_a_out, base_alt_a_text, base_b_text, base_mt_text, mt_req) = {
            let mut uncached = load_deepseek_v4_flash_resident(
                &model_dir.path,
                &base_greedy_config(1, None, Vec::new()),
                None,
                Arc::clone(&pressure) as Arc<dyn MemoryPressureSource>,
                EngineOpenOptions::default(),
            )
            .unwrap();
            let (ta, oa) = run_resident_req(&mut uncached, turn1_a.clone()).unwrap();
            let (t_alt, _) = run_resident_req(&mut uncached, alt_q_a.clone()).unwrap();
            let (tb, ob) = run_resident_req(&mut uncached, turn1_b.clone()).unwrap();
            assert_eq!(
                oa.prompt_tokens, ob.prompt_tokens,
                "same-dimension images must produce identical prompt token count"
            );

            let mut mt = request_from_messages(vec![
                Message::with_content(
                    Role::User,
                    Content::from_parts(vec![
                        ContentPart::Text("Inspect this diagram carefully: ".into()),
                        image_part(img_a.clone()),
                        ContentPart::Text(" Summarize its main feature.".into()),
                    ]),
                ),
                Message::new(Role::Assistant, "It shows a structured pattern."),
                Message::new(Role::User, "Follow-up question about the same image."),
            ]);
            mt.max_tokens = Some(5);
            mt.ignore_eos = true;
            let (t_mt, _) = run_resident_req(&mut uncached, mt.clone()).unwrap();
            (ta, oa, t_alt, tb, t_mt, mt)
        };

        let pcfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 16 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 64 * 1024 * 1024,
            admission_session_bytes: 32 * 1024 * 1024,
            salt: "vis-prefix-test".to_string(),
            cold_dir: Some(cold_dir.path.clone()),
            cold_disk_quota: Some(64 * 1024 * 1024),
        };

        // Session 1: Populate RAM + ColdTier with Image A, test RAM hits + negative control.
        {
            let mut cached = load_deepseek_v4_flash_resident(
                &model_dir.path,
                &base_greedy_config(2, Some(pcfg.clone()), Vec::new()),
                None,
                Arc::clone(&pressure) as Arc<dyn MemoryPressureSource>,
                EngineOpenOptions::default(),
            )
            .unwrap();
            assert_eq!(
                cached.vision_encoder.as_ref().unwrap().precision(),
                MmprojPrecision::Bf16
            );

            // 1. Cold miss on turn1_a -> encodes Image A once and caches post-image + final depth.
            let (t1, o1) = run_resident_req(&mut cached, turn1_a.clone()).unwrap();
            assert_eq!(o1.cached_tokens, 0);
            assert_eq!(o1.cache_creation_tokens, base_a_out.prompt_tokens - 1);
            assert_eq!(t1, base_a_text);
            assert_eq!(cached.vision_encode_count, 1);

            // 2. Same prompt hits RAM at `prompt_tokens - 1`, skips ViT completely, 100% parity.
            let (t2, o2) = run_resident_req(&mut cached, turn1_a.clone()).unwrap();
            assert_eq!(o2.cached_tokens, base_a_out.prompt_tokens - 1);
            assert_eq!(t2, base_a_text);
            assert_eq!(
                cached.vision_encode_count, 1,
                "RAM prefix hit covering image must skip ViT re-encode"
            );

            // 3. Different follow-up question on the SAME Image A hits post-image checkpoint
            // and STILL skips ViT re-encode!
            let (t_alt, o_alt) = run_resident_req(&mut cached, alt_q_a).unwrap();
            assert!(
                o_alt.cached_tokens > 0,
                "follow-up question sharing Image A must hit post-image checkpoint"
            );
            assert_eq!(t_alt, base_alt_a_text);
            assert_eq!(
                cached.vision_encode_count, 1,
                "post-image checkpoint hit must skip ViT re-encode for Image A"
            );

            // 4. Multi-turn continuation reusing Image A hits RAM prefix cache and skips ViT!
            let (t_mt, o_mt) = run_resident_req(&mut cached, mt_req).unwrap();
            assert!(o_mt.cached_tokens > 0);
            assert_eq!(t_mt, base_mt_text);
            assert_eq!(
                cached.vision_encode_count, 1,
                "multi-turn continuation reusing Image A must skip ViT re-encode"
            );

            // 5. NEGATIVE CONTROL: Image B has IDENTICAL dimensions (56x56) and identical
            // surrounding text, so its synthetic visual keys MUST diverge at image token 0 ->
            // zero false hit on Image A's image span, ViT encodes Image B, and 100% parity with
            // uncached Image B baseline!
            let prep_a = prepare_deepseek_v4_prompt(
                &cached.model,
                Some(&cached.vision_encoder.as_ref().unwrap().preprocess_config()),
                cached.max_images,
                &turn1_a,
                ReasoningEffort::default_enabled(),
            )
            .unwrap();
            let prep_b = prepare_deepseek_v4_prompt(
                &cached.model,
                Some(&cached.vision_encoder.as_ref().unwrap().preprocess_config()),
                cached.max_images,
                &turn1_b,
                ReasoningEffort::default_enabled(),
            )
            .unwrap();
            assert_eq!(prep_a.prefix_keys.len(), prep_b.prefix_keys.len());
            assert_ne!(
                prep_a.prefix_keys, prep_b.prefix_keys,
                "different same-size images MUST produce distinct prefix cache keys"
            );

            let (tb, ob) = run_resident_req(&mut cached, turn1_b).unwrap();
            assert_eq!(
                ob.cached_tokens, 0,
                "different same-size image must NOT false-hit Image A's cached prefix"
            );
            assert_eq!(
                cached.vision_encode_count, 2,
                "Image B must run ViT encoder instead of reusing Image A's KV state"
            );
            assert_eq!(tb, base_b_text);
            // Clean Drop flushes ColdTier.
        }

        // Session 2 (simulated restart with empty RAM cache, same BF16 mmproj):
        // Must adopt turn1_a from ColdTier with ZERO ViT encodes and 100% greedy parity!
        {
            let mut reopened = load_deepseek_v4_flash_resident(
                &model_dir.path,
                &base_greedy_config(2, Some(pcfg.clone()), Vec::new()),
                None,
                Arc::clone(&pressure) as Arc<dyn MemoryPressureSource>,
                EngineOpenOptions::default(),
            )
            .unwrap();
            let (t_cold, o_cold) = run_resident_req(&mut reopened, turn1_a.clone()).unwrap();
            assert_eq!(
                o_cold.cached_tokens,
                base_a_out.prompt_tokens - 1,
                "restarted engine must adopt visual prefix from ColdTier"
            );
            assert_eq!(
                reopened.vision_encode_count, 0,
                "ColdTier visual prefix hit must skip ViT re-encode completely"
            );
            assert_eq!(
                t_cold, base_a_text,
                "ColdTier visual restore must match uncached greedy baseline 100%"
            );
        }

        // Session 3 (same cold_dir, but switched to Q8_0 mmproj):
        // Namespace isolation MUST prevent adopting BF16 ColdTier checkpoints under Q8_0!
        {
            let mut reopened_q8 = load_deepseek_v4_flash_resident(
                &model_dir.path,
                &base_greedy_config(2, Some(pcfg), Vec::new()).with_mmproj_path(Some(q8_mmproj)),
                None,
                pressure as Arc<dyn MemoryPressureSource>,
                EngineOpenOptions::default(),
            )
            .unwrap();
            let (_, o_q8) = run_resident_req(&mut reopened_q8, turn1_a).unwrap();
            assert_eq!(
                o_q8.cached_tokens, 0,
                "BF16 and Q8_0 mmproj ColdTier namespaces must never collide"
            );
            assert_eq!(reopened_q8.vision_encode_count, 1);
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn deepseek_v4_flash_multimodal_reasoning_effort_thinking_budget_and_dsml_tools() {
        use crate::request::{Content, Tool, ToolCall};

        let dir = TempDir::new("mm-effort-dsml");
        // Byte-fallback synthetic tokenizer uses 1 token per byte, so DSML
        // `TOOLS_HEADER` + schemas + parallel calls needs `context >= 2048`.
        let _paths = build_synthetic_6l_fixture_with_context(&dir.path, None, 2048);
        let mmproj_path = dir.path.join("mmproj-DeepSeek-V4.1-Flash-BF16.gguf");
        write_synthetic_mmproj_gguf(
            &mmproj_path,
            MmprojPrecision::Bf16,
            VISION_PROJECTOR_TYPE,
            256,
            0xA001,
        );

        let mut cfg = base_greedy_config(2, None, Vec::new());
        cfg.context = 2048;
        let eng = Engine::open(&dir.path, cfg).unwrap();
        let img1 = encode_test_rgb_png(28, 28, |_, _| [200, 100, 50]);
        let img2 = encode_test_rgb_png(28, 28, |_, _| [40, 180, 220]);

        // 1. reasoning_effort numeric vs off on a multimodal turn.
        let mut req_num = multimodal_user_request(
            vec![
                ContentPart::Text("analyze ".into()),
                image_part(img1.clone()),
            ],
            4,
        );
        req_num.reasoning_effort = Some("42".to_string());
        let (t_num, o_num) = collect_stream(eng.submit(req_num).unwrap()).unwrap();
        assert_eq!(o_num.generated_tokens, 4);
        assert!(!t_num.is_empty());

        let mut req_off = multimodal_user_request(
            vec![
                ContentPart::Text("analyze ".into()),
                image_part(img1.clone()),
            ],
            4,
        );
        req_off.reasoning_effort = Some("off".to_string());
        let (t_off, o_off) = collect_stream(eng.submit(req_off).unwrap()).unwrap();
        assert_eq!(o_off.generated_tokens, 4);
        assert!(!t_off.is_empty());
        // `reasoning_effort=42` includes the Reasoning Effort system directive, so prompt is longer.
        assert!(o_num.prompt_tokens > o_off.prompt_tokens);

        // 2. thinking_budget = 0 (immediate `</think>` closure injection) on a multimodal turn.
        let mut req_budget = multimodal_user_request(
            vec![ContentPart::Text("brief ".into()), image_part(img1.clone())],
            6,
        );
        req_budget.thinking_budget = Some(0);
        let (t_budget, o_budget) = collect_stream(eng.submit(req_budget).unwrap()).unwrap();
        assert_eq!(o_budget.generated_tokens, 6);
        assert!(
            t_budget.contains(THINK_END_TOKEN),
            "thinking_budget=0 on multimodal turn must inject </think>: got {t_budget:?}"
        );

        // 3. DSML parallel tool calls + reordered multimodal tool results (image inside tool_result).
        let mut assistant_calls = Message::new(Role::Assistant, "");
        assistant_calls.reasoning_content = Some("Fetching two visual tool outputs.".to_string());
        assistant_calls.tool_calls = vec![
            ToolCall::from_json_arguments("call_1", "capture_view", "{\"slot\": 1}").unwrap(),
            ToolCall::from_json_arguments("call_2", "capture_view", "{\"slot\": 2}").unwrap(),
        ];

        // Deliberately deliver call_2 before call_1 with distinct images in tool results.
        let mut req_dsml = request_from_messages(vec![
            Message::with_content(
                Role::User,
                Content::from_parts(vec![
                    ContentPart::Text("inspect ".into()),
                    image_part(img1.clone()),
                ]),
            ),
            assistant_calls,
            Message::tool_result_with_content(
                "call_2",
                Content::from_parts(vec![ContentPart::Text("slot 2: ".into()), image_part(img2)]),
            ),
            Message::tool_result_with_content(
                "call_1",
                Content::from_parts(vec![
                    ContentPart::Text("slot 1: ".into()),
                    image_part(img1.clone()),
                ]),
            ),
        ]);
        req_dsml.tools = vec![Tool {
            name: "capture_view".to_string(),
            description: Some("Capture a visual slot".to_string()),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": { "slot": { "type": "integer" } }
            })),
        }];
        req_dsml.max_tokens = Some(5);
        req_dsml.ignore_eos = true;

        let (t_dsml_1, o_dsml_1) = collect_stream(eng.submit(req_dsml.clone()).unwrap()).unwrap();
        let (t_dsml_2, o_dsml_2) = collect_stream(eng.submit(req_dsml).unwrap()).unwrap();
        assert_eq!(o_dsml_1.generated_tokens, 5);
        assert_eq!(t_dsml_1, t_dsml_2);
        assert_eq!(o_dsml_1.prompt_tokens, o_dsml_2.prompt_tokens);

        // 4. Raw `prompt` request carrying visual message parts is rejected instead of dropping images.
        let mut req_raw_with_visual = GenerationRequest::from_prompt("raw text");
        req_raw_with_visual.messages.push(Message::with_content(
            Role::User,
            Content::from_parts(vec![image_part(img1)]),
        ));
        let raw_err = collect_stream(eng.submit(req_raw_with_visual).unwrap())
            .expect_err("raw prompt with visual message parts must be rejected");
        assert!(
            matches!(raw_err, GenerationError::InvalidRequest(_)),
            "expected InvalidRequest, got {raw_err:?}"
        );

        eng.shutdown();
    }

    #[test]
    fn add_visual_checkpoint_depths_strips_mid_image_depths_and_marks_image_ends() {
        let pre_cfg = deepseek_v4_flash::DeepSeekV4VisionPreprocessConfig::default();
        let preprocessed = deepseek_v4_flash::preprocess_rgb(
            &[128u8; 28 * 28 * 3],
            28,
            28,
            b"synthetic-test-img",
            &pre_cfg,
        )
        .expect("preprocess synthetic image");
        let img_tokens = preprocessed.grid.token_count;
        assert!(img_tokens >= 4);
        let segments = vec![
            OwnedPromptSegment::Text(vec![1, 2, 3, 4]),
            OwnedPromptSegment::Image {
                preprocessed,
                embeddings_f32: None,
            },
            OwnedPromptSegment::Text(vec![5, 6, 7, 8]),
        ];
        // Text occupies [0..4), image occupies [4..4+img_tokens), trailing text [4+img_tokens..8+img_tokens).
        let img_start = 4;
        let img_end = 4 + img_tokens;
        let mut depths = vec![2, img_start, img_start + 1, img_end - 1, img_end + 2];
        add_visual_checkpoint_depths(&mut depths, &segments, 0, img_end + 4);
        assert!(
            !depths.contains(&(img_start + 1)) && !depths.contains(&(img_end - 1)),
            "mid-image depths must be removed: {depths:?}"
        );
        assert!(depths.contains(&img_start));
        assert!(depths.contains(&img_end));
        assert!(depths.contains(&(img_end + 2)));
    }

    #[test]
    fn dspark_draft_budget_distribution_respects_16_token_verify_cap() {
        assert_eq!(distribute_dspark_draft_budget(&[5], 16), vec![5]);
        assert_eq!(distribute_dspark_draft_budget(&[5, 5], 16), vec![5, 5]);
        assert_eq!(
            distribute_dspark_draft_budget(&[5, 5, 5], 16),
            vec![5, 4, 4]
        );
        assert_eq!(
            distribute_dspark_draft_budget(&[5, 5, 5, 5], 16),
            vec![3, 3, 3, 3]
        );
        assert_eq!(
            distribute_dspark_draft_budget(&[5, 1, 5, 5], 16),
            vec![4, 1, 4, 3]
        );
        let c8 = distribute_dspark_draft_budget(&[5; 8], 16);
        assert_eq!(c8, vec![1; 8]);
        for caps in [
            vec![5],
            vec![5, 5],
            vec![5, 5, 5],
            vec![5, 5, 5, 5],
            vec![5; 6],
            vec![5; 8],
        ] {
            let budgets = distribute_dspark_draft_budget(&caps, MAX_DSPARK_VERIFY_BATCH_TOKENS);
            let verify_total: usize = budgets.iter().map(|&k| k + 1).sum();
            assert!(verify_total <= MAX_DSPARK_VERIFY_BATCH_TOKENS);
        }
    }

    fn write_synthetic_dspark_gguf(path: &Path, vocab: usize, seed: u64) {
        let mut rng = Rng::new(seed);
        let hidden = 256usize;
        let num_layers = 3usize;
        let n_head = 8usize;
        let head_dim = 64usize;
        let rotary_dim = 32usize;
        let q_rank = 128usize;
        let swa = 128usize;
        let o_groups = 4usize;
        let o_rank = 64usize;
        let group_in = (n_head * head_dim) / o_groups;
        let hc_mult = 4usize;
        let hc_dim = hc_mult * hidden;
        let hc_mix_dim = (2 + hc_mult) * hc_mult;
        let n_exp = 8usize;
        let n_exp_used = 3usize;
        let exp_ff = 128usize;
        let markov_rank = 32usize;
        let block_size = 5usize;
        let target_layers: Vec<u32> = vec![4, 5];
        let mask_token_id = (vocab - 1) as u32;

        let gen_bf16 = |rng: &mut Rng, count: usize, scale: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(count * 2);
            for _ in 0..count {
                let v = rng.next_f32(scale);
                let bits = (v.to_bits() >> 16) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        };
        let gen_mxfp4 = |rng: &mut Rng, experts: usize, rows: usize, cols: usize| -> Vec<u8> {
            let nblk = experts * rows * (cols / 32);
            let mut out = Vec::with_capacity(nblk * 17);
            for _ in 0..nblk {
                let mut blk = [0u8; 17];
                blk[0] = 122u8;
                for byte in &mut blk[1..] {
                    *byte = ((rng.next_u64() >> 40) & 0xFF) as u8;
                }
                out.extend_from_slice(&blk);
            }
            out
        };

        let kvs = vec![
            ("general.architecture", KvVal::Str("dflash".to_owned())),
            ("dflash.block_count", KvVal::U32(num_layers as u32)),
            ("dflash.embedding_length", KvVal::U32(hidden as u32)),
            ("dflash.feed_forward_length", KvVal::U32(exp_ff as u32)),
            ("dflash.attention.head_count", KvVal::U32(n_head as u32)),
            ("dflash.attention.head_count_kv", KvVal::U32(1)),
            ("dflash.attention.key_length", KvVal::U32(head_dim as u32)),
            ("dflash.attention.value_length", KvVal::U32(head_dim as u32)),
            ("dflash.rope.dimension_count", KvVal::U32(rotary_dim as u32)),
            ("dflash.rope.freq_base", KvVal::F32(10_000.0)),
            ("dflash.attention.layer_norm_rms_epsilon", KvVal::F32(1e-20)),
            ("dflash.attention.q_lora_rank", KvVal::U32(q_rank as u32)),
            (
                "dflash.attention.output_group_count",
                KvVal::U32(o_groups as u32),
            ),
            (
                "dflash.attention.output_lora_rank",
                KvVal::U32(o_rank as u32),
            ),
            ("dflash.attention.sliding_window", KvVal::U32(swa as u32)),
            (
                "dflash.attention.compress_ratios",
                KvVal::ArrU32(vec![0; num_layers]),
            ),
            ("dflash.expert_count", KvVal::U32(n_exp as u32)),
            ("dflash.expert_used_count", KvVal::U32(n_exp_used as u32)),
            (
                "dflash.expert_feed_forward_length",
                KvVal::U32(exp_ff as u32),
            ),
            ("dflash.expert_shared_count", KvVal::U32(1)),
            ("dflash.expert_weights_scale", KvVal::F32(1.5)),
            ("dflash.expert_weights_norm", KvVal::Bool(true)),
            ("dflash.expert_gating_func", KvVal::U32(4)),
            ("dflash.swiglu_clamp_exp", KvVal::F32(10.0)),
            ("dflash.swiglu_clamp_shexp", KvVal::F32(10.0)),
            ("dflash.hyper_connection.count", KvVal::U32(hc_mult as u32)),
            (
                "dflash.hyper_connection.sinkhorn_iterations",
                KvVal::U32(20),
            ),
            ("dflash.hyper_connection.epsilon", KvVal::F32(1e-6)),
            ("dflash.hyper_connection.single_pass", KvVal::Bool(true)),
            ("dflash.block_size", KvVal::U32(block_size as u32)),
            ("dflash.target_layers", KvVal::ArrU32(target_layers.clone())),
            ("dflash.sample_from_anchor", KvVal::Bool(true)),
            ("dflash.has_confidence_head", KvVal::Bool(true)),
            ("tokenizer.ggml.mask_token_id", KvVal::U32(mask_token_id)),
        ];

        // GGML type 30 = BF16, 39 = MXFP4, 0 = F32.
        let mut tensors = vec![
            TensorEntry {
                name: "fc.weight".to_owned(),
                dims: vec![(hidden * target_layers.len()) as u64, hidden as u64],
                ggml_type: 30,
                data: gen_bf16(&mut rng, hidden * hidden * target_layers.len(), 0.08),
            },
            TensorEntry {
                name: "enc.output_norm.weight".to_owned(),
                dims: vec![hidden as u64],
                ggml_type: 0,
                data: gen_f32(&mut rng, hidden, 0.1, 1.0),
            },
            TensorEntry {
                name: "output_norm.weight".to_owned(),
                dims: vec![hidden as u64],
                ggml_type: 0,
                data: gen_f32(&mut rng, hidden, 0.1, 1.0),
            },
            TensorEntry {
                name: "markov_w1.weight".to_owned(),
                dims: vec![markov_rank as u64, vocab as u64],
                ggml_type: 30,
                data: gen_bf16(&mut rng, vocab * markov_rank, 0.2),
            },
            TensorEntry {
                name: "markov_w2.weight".to_owned(),
                dims: vec![markov_rank as u64, vocab as u64],
                ggml_type: 30,
                data: gen_bf16(&mut rng, vocab * markov_rank, 0.2),
            },
            TensorEntry {
                name: "conf_proj.weight".to_owned(),
                dims: vec![(hidden + markov_rank) as u64, 1],
                ggml_type: 0,
                data: gen_f32(&mut rng, hidden + markov_rank, 0.1, 0.0),
            },
        ];

        for i in 0..num_layers {
            let mut add = |suffix: &str, dims: Vec<u64>, ggml_type: u32, data: Vec<u8>| {
                tensors.push(TensorEntry {
                    name: format!("blk.{i}.{suffix}"),
                    dims,
                    ggml_type,
                    data,
                });
            };
            add(
                "hc_attn_fn.weight",
                vec![hc_dim as u64, hc_mix_dim as u64],
                0,
                gen_f32(&mut rng, hc_mix_dim * hc_dim, 0.04, 0.0),
            );
            add(
                "hc_attn_base.weight",
                vec![hc_mix_dim as u64],
                0,
                gen_f32(&mut rng, hc_mix_dim, 0.05, 0.0),
            );
            add(
                "hc_attn_scale.weight",
                vec![3],
                0,
                gen_f32(&mut rng, 3, 0.05, 0.1),
            );
            add(
                "hc_ffn_fn.weight",
                vec![hc_dim as u64, hc_mix_dim as u64],
                0,
                gen_f32(&mut rng, hc_mix_dim * hc_dim, 0.04, 0.0),
            );
            add(
                "hc_ffn_base.weight",
                vec![hc_mix_dim as u64],
                0,
                gen_f32(&mut rng, hc_mix_dim, 0.05, 0.0),
            );
            add(
                "hc_ffn_scale.weight",
                vec![3],
                0,
                gen_f32(&mut rng, 3, 0.05, 0.1),
            );
            add(
                "attn_norm.weight",
                vec![hidden as u64],
                0,
                gen_f32(&mut rng, hidden, 0.1, 1.0),
            );
            add(
                "attn_sinks.weight",
                vec![n_head as u64],
                0,
                gen_f32(&mut rng, n_head, 0.3, -0.5),
            );
            add(
                "attn_q_a.weight",
                vec![hidden as u64, q_rank as u64],
                30,
                gen_bf16(&mut rng, q_rank * hidden, 0.08),
            );
            add(
                "attn_q_a_norm.weight",
                vec![q_rank as u64],
                0,
                gen_f32(&mut rng, q_rank, 0.1, 1.0),
            );
            add(
                "attn_q_b.weight",
                vec![q_rank as u64, (n_head * head_dim) as u64],
                30,
                gen_bf16(&mut rng, n_head * head_dim * q_rank, 0.08),
            );
            add(
                "attn_kv.weight",
                vec![hidden as u64, head_dim as u64],
                30,
                gen_bf16(&mut rng, head_dim * hidden, 0.08),
            );
            add(
                "attn_kv_a_norm.weight",
                vec![head_dim as u64],
                0,
                gen_f32(&mut rng, head_dim, 0.1, 1.0),
            );
            add(
                "attn_output_a.weight",
                vec![group_in as u64, (o_groups * o_rank) as u64],
                30,
                gen_bf16(&mut rng, o_groups * o_rank * group_in, 0.08),
            );
            add(
                "attn_output_b.weight",
                vec![(o_groups * o_rank) as u64, hidden as u64],
                30,
                gen_bf16(&mut rng, hidden * o_groups * o_rank, 0.08),
            );
            add(
                "ffn_norm.weight",
                vec![hidden as u64],
                0,
                gen_f32(&mut rng, hidden, 0.1, 1.0),
            );
            add(
                "ffn_gate_inp.weight",
                vec![hidden as u64, n_exp as u64],
                0,
                gen_f32(&mut rng, n_exp * hidden, 0.15, 0.0),
            );
            add(
                "exp_probs_b.bias",
                vec![n_exp as u64],
                0,
                gen_f32(&mut rng, n_exp, 0.1, 0.0),
            );
            add(
                "ffn_gate_exps.weight",
                vec![hidden as u64, exp_ff as u64, n_exp as u64],
                39,
                gen_mxfp4(&mut rng, n_exp, exp_ff, hidden),
            );
            add(
                "ffn_up_exps.weight",
                vec![hidden as u64, exp_ff as u64, n_exp as u64],
                39,
                gen_mxfp4(&mut rng, n_exp, exp_ff, hidden),
            );
            add(
                "ffn_down_exps.weight",
                vec![exp_ff as u64, hidden as u64, n_exp as u64],
                39,
                gen_mxfp4(&mut rng, n_exp, hidden, exp_ff),
            );
            add(
                "ffn_gate_shexp.weight",
                vec![hidden as u64, exp_ff as u64],
                30,
                gen_bf16(&mut rng, exp_ff * hidden, 0.08),
            );
            add(
                "ffn_up_shexp.weight",
                vec![hidden as u64, exp_ff as u64],
                30,
                gen_bf16(&mut rng, exp_ff * hidden, 0.08),
            );
            add(
                "ffn_down_shexp.weight",
                vec![exp_ff as u64, hidden as u64],
                30,
                gen_bf16(&mut rng, hidden * exp_ff, 0.08),
            );
        }
        write_gguf_file(path, &kvs, &tensors);
    }

    #[test]
    fn derive_deepseek_v4_weights_key_is_invariant_to_dspark_sidecar() {
        let dir = TempDir::new("weights-key-dspark");
        let paths = build_synthetic_6l_fixture(&dir.path, None);
        let key_before = derive_deepseek_v4_weights_key(&paths.shard1_path, &[]);
        let key_dir_before = derive_deepseek_v4_weights_key(&dir.path, &[]);

        let dspark_path = dir.path.join("dspark-DeepSeek-V4.1-Flash-MXFP4.gguf");
        write_synthetic_dspark_gguf(&dspark_path, 262, 0xD599_0001);

        let key_after = derive_deepseek_v4_weights_key(&paths.shard1_path, &[]);
        let key_dir_after = derive_deepseek_v4_weights_key(&dir.path, &[]);
        assert_eq!(key_before, key_after);
        assert_eq!(key_dir_before, key_dir_after);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn device_dspark_greedy_parity_concurrent_stop_and_thinking_budget() {
        let dir = TempDir::new("dspark-greedy-parity");
        let _paths = build_synthetic_6l_fixture_with_context(&dir.path, None, 512);
        let dspark_path = dir.path.join("dspark-DeepSeek-V4.1-Flash-MXFP4.gguf");
        write_synthetic_dspark_gguf(&dspark_path, 262, 0xD599_0002);

        // Baseline engine with --no-speculative.
        let mut base_cfg = base_greedy_config(3, None, Vec::new());
        base_cfg.context = 512;
        let base_eng = Engine::open_with_options(
            &dir.path,
            base_cfg.clone(),
            crate::DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(true)
                .with_mask_eos_on_ignore_eos(true),
        )
        .expect("open baseline engine");

        // Auto-discovered DSpark engine.
        let dspark_eng = Engine::open_with_options(
            &dir.path,
            base_cfg.clone(),
            crate::DecodeMlp::default(),
            EngineOpenOptions::default().with_mask_eos_on_ignore_eos(true),
        )
        .expect("open auto-DSpark engine");

        // 1. Single-stream greedy parity (`max_tokens = 12`, `ignore_eos = true`).
        let mut req1 = GenerationRequest::from_prompt("Explain speculative decoding briefly.");
        req1.max_tokens = Some(12);
        req1.ignore_eos = true;
        let (base_text, base_out) = collect_stream(base_eng.submit(req1.clone()).unwrap()).unwrap();
        let (spec_text, spec_out) =
            collect_stream(dspark_eng.submit(req1.clone()).unwrap()).unwrap();
        assert_eq!(base_out.generated_tokens, 12);
        assert_eq!(spec_out.generated_tokens, 12);
        assert_eq!(
            spec_text, base_text,
            "greedy DSpark output must match baseline 100.0%"
        );

        // 2. Concurrent c=3 greedy parity across heterogeneous prompt lengths and max_tokens.
        let mut reqs = [
            GenerationRequest::from_prompt("Alpha prompt one."),
            GenerationRequest::from_prompt("Beta prompt two with a bit more text here."),
            GenerationRequest::from_prompt("Gamma."),
        ];
        reqs[0].max_tokens = Some(10);
        reqs[1].max_tokens = Some(7);
        reqs[2].max_tokens = Some(4);
        for r in &mut reqs {
            r.ignore_eos = true;
        }
        let base_streams: Vec<_> = reqs
            .iter()
            .map(|r| base_eng.submit(r.clone()).unwrap())
            .collect();
        let spec_streams: Vec<_> = reqs
            .iter()
            .map(|r| dspark_eng.submit(r.clone()).unwrap())
            .collect();
        for (idx, (bs, ss)) in base_streams.into_iter().zip(spec_streams).enumerate() {
            let (bt, bo) = collect_stream(bs).unwrap();
            let (st, so) = collect_stream(ss).unwrap();
            assert_eq!(so.generated_tokens, bo.generated_tokens, "lane {idx} len");
            assert_eq!(st, bt, "concurrent lane {idx} greedy parity mismatch");
        }

        // 3. Intra-block stop-string termination matches baseline.
        let stop_prefix: String = base_text.chars().take(3).collect();
        if !stop_prefix.is_empty() {
            let mut req_stop = req1.clone();
            req_stop.stop = Some(vec![stop_prefix]);
            let (bt_stop, bo_stop) =
                collect_stream(base_eng.submit(req_stop.clone()).unwrap()).unwrap();
            let (st_stop, so_stop) = collect_stream(dspark_eng.submit(req_stop).unwrap()).unwrap();
            assert_eq!(so_stop.finish_reason, bo_stop.finish_reason);
            assert_eq!(st_stop, bt_stop);
        }

        // 4. Thinking budget TriggerClose (`thinking_budget = 2`) matches baseline.
        let mut req_think = request_from_messages(vec![Message::new(Role::User, "hi")]);
        req_think.max_tokens = Some(8);
        req_think.thinking_budget = Some(2);
        req_think.ignore_eos = true;
        let (bt_t, bo_t) = collect_stream(base_eng.submit(req_think.clone()).unwrap()).unwrap();
        let (st_t, so_t) = collect_stream(dspark_eng.submit(req_think).unwrap()).unwrap();
        assert_eq!(so_t.generated_tokens, bo_t.generated_tokens);
        assert_eq!(st_t, bt_t, "thinking_budget TriggerClose parity mismatch");
        assert!(st_t.contains(THINK_END_TOKEN));

        // 5. Explicit --speculative pointing to a bad file fails fast.
        let bad_path = dir.path.join("nonexistent-dspark.gguf");
        let mut bad_cfg = base_cfg.clone();
        bad_cfg.speculative = Some(crate::SpeculativeConfig::new(bad_path));
        assert!(
            Engine::open(&dir.path, bad_cfg).is_err(),
            "explicit invalid --speculative path must fail fast"
        );

        base_eng.shutdown();
        dspark_eng.shutdown();
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn device_dspark_stochastic_same_seed_parity_penalties_and_prefix_cache_v1_v2() {
        let dir = TempDir::new("dspark-stochastic-cache");
        let _paths = build_synthetic_6l_fixture_with_context(&dir.path, None, 512);
        let dspark_path = dir.path.join("dspark-DeepSeek-V4.1-Flash-MXFP4.gguf");
        write_synthetic_dspark_gguf(&dspark_path, 262, 0xD599_0003);

        let cold_dir = dir.path.join("cold-cache");
        let pcfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 1,
            hot_bytes: 32 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 32 * 1024 * 1024,
            admission_session_bytes: 16 * 1024 * 1024,
            salt: "dspark-v1-v2".to_string(),
            cold_dir: Some(cold_dir.clone()),
            cold_disk_quota: Some(64 * 1024 * 1024),
        };

        // Phase 1: Baseline engine (no DSpark) populates ColdTier with DSV4SNAP v1
        // and records golden stochastic output (temp > 0, top_k, top_p, min_p, penalties).
        let mut base_cfg = base_greedy_config(2, Some(pcfg.clone()), Vec::new());
        base_cfg.context = 512;
        let base_eng = Engine::open_with_options(
            &dir.path,
            base_cfg.clone(),
            crate::DecodeMlp::default(),
            EngineOpenOptions::default()
                .with_disable_speculative(true)
                .with_mask_eos_on_ignore_eos(true),
        )
        .expect("open baseline with cold tier");

        let mut stoch_req = GenerationRequest::from_prompt(
            "This shared prompt is long enough to cross a sixteen token page boundary for cold cache.",
        );
        stoch_req.max_tokens = Some(10);
        stoch_req.ignore_eos = true;
        stoch_req.seed = Some(4242);
        stoch_req.sampling.temperature = Some(0.8);
        stoch_req.sampling.top_k = Some(16);
        stoch_req.sampling.top_p = Some(0.9);
        stoch_req.sampling.min_p = Some(0.05);
        stoch_req.sampling.repetition_penalty = Some(1.15);
        stoch_req.sampling.frequency_penalty = Some(0.1);
        stoch_req.sampling.presence_penalty = Some(0.1);

        let (base_stoch_text, base_stoch_out) =
            collect_stream(base_eng.submit(stoch_req.clone()).unwrap()).unwrap();
        assert_eq!(base_stoch_out.generated_tokens, 10);
        base_eng.shutdown();

        // Phase 2: Open DSpark engine against the SAME ColdTier directory!
        // First request hits DSV4SNAP v1 (empty DSpark ring warm-up) and must match
        // same-seed baseline 100.0% via sampling::verify_match!
        let mut spec_cfg = base_cfg.clone();
        let mut sc = crate::SpeculativeConfig::new(dspark_path.clone());
        sc.max_proposals = Some(5);
        spec_cfg.speculative = Some(sc);

        let spec_eng = Engine::open_with_options(
            &dir.path,
            spec_cfg,
            crate::DecodeMlp::default(),
            EngineOpenOptions::default().with_mask_eos_on_ignore_eos(true),
        )
        .expect("open DSpark engine on v1 cold tier");

        let (spec_stoch_text_1, spec_stoch_out_1) =
            collect_stream(spec_eng.submit(stoch_req.clone()).unwrap()).unwrap();
        assert_eq!(spec_stoch_out_1.generated_tokens, 10);
        assert!(
            spec_stoch_out_1.cached_tokens > 0,
            "DSpark engine must hit existing DSV4SNAP v1 ColdTier entry"
        );
        assert_eq!(
            spec_stoch_text_1, base_stoch_text,
            "stochastic draw-and-match with penalties must match same-seed baseline 100.0%"
        );

        // Turn 2 with extended prefix writes & reuses DSV4SNAP v2 (carrying DsparkSwaSnapshot).
        let mut turn2 = stoch_req.clone();
        turn2.prompt = Some(
            "This shared prompt is long enough to cross a sixteen token page boundary for cold cache. Follow up question here."
                .to_string(),
        );
        let (t2_a, o2_a) = collect_stream(spec_eng.submit(turn2.clone()).unwrap()).unwrap();
        let (t2_b, o2_b) = collect_stream(spec_eng.submit(turn2).unwrap()).unwrap();
        assert_eq!(o2_a.generated_tokens, 10);
        assert_eq!(o2_b.generated_tokens, 10);
        assert!(o2_b.cached_tokens >= o2_a.cached_tokens);
        assert_eq!(
            t2_a, t2_b,
            "DSV4SNAP v2 cached replay must be deterministic"
        );

        spec_eng.shutdown();
    }
}
