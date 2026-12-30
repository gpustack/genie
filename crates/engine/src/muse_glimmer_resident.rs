//! Resident execution thread implementation for `muse_glimmer`
//! (`Muse-Glimmer-1.5-30B`).
//!
//! Owns the uploaded [`MuseGlimmerModel`], continuous-batching scheduler
//! (`1..=8` active lanes with EWMA chunked prefill), split-KV [`cache::PrefixCache`]
//! and versioned SSD [`cache::cold::ColdTier`] persisting the 13 global NoPE paged
//! KV layers alongside periodic / turn-boundary 39-layer SWA-2048 ring
//! snapshots, optional DFlash-2 speculative decoding (`TargetVocabulary::from_metal`
//! with `MemoryGate` headroom enforcement and `max_tokens == 1` warmup capture
//! persistence), Apple9+ ANE FFN co-prefill, optional `thinking_budget`
//! closure (`<|eom|><|start|>assistant to=user<|message|>`), full ViT-G/14
//! multimodal (`VisualKind::Image` + `VisualKind::FrameSequence`) execution,
//! and macOS VM memory-pressure shedding.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use blocks::gguf::GgufFile;
use cache::cold::{
    crc32c, ColdConfig, ColdError, ColdEvent, ColdRestore, ColdTier, Crc32c, EvictionPolicy,
    NamespaceDigest, RestorePoint, DEFAULT_QUEUE_BYTES,
};
use cache::page::{Page, PageRef};
use cache::Namespace;
use dflash2::model::{BatchDraftLane, DrafterBatchScratch, PendingCommitSpec};
use dflash2::selector::LookupAcceptance;
use dflash2::{
    best_first_scored_tree_with_lookup, required_dflash2_kernels, AcceptanceCalibration,
    CalibrationTracker, CaptureSlotsRef, DraftAheadLaneInput, DraftAheadState,
    DraftAheadTailConfig, DraftSampleConfig, DraftTree, Drafter, DrafterContext,
    DrafterContextSnapshot, DrafterScratch, LookupChain, MetalVocabHead, MetalVocabularyRef,
    SampledDraftTree, ScoredDraftTree, TargetVocabulary, STANDALONE_DRAFTER_KERNELS,
};
use metal::dflash::{
    DRAFT_AHEAD_MAX_EOS_IDS, DRAFT_AHEAD_MAX_LANES, DRAFT_AHEAD_MAX_WIDTH,
    DRAFT_AHEAD_PREPARE_KERNEL, DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL,
    DRAFT_ATTENTION_SPLIT_REDUCE_HD128_KERNEL,
};
use metal::kv_pool::{KvFormat, KvPagePool, DEFAULT_KV_PAGE_SIZE};
use metal::nn::swa_attn::SwaRingDtype;
use metal::nn::{
    ActivationFormat, Buffer, Device, EmbedWeight, GpuError, HardwareTier, LinearWeight,
    DRAFT_SELECT_MAX_WIDTH, DRAFT_SELECT_TREE_KERNELS,
};
use muse_glimmer::chat::{
    expand_media_placeholders, ChatContent, ChatMessage, ChatRole, ChatToolCall,
    ContentPart as ChatContentPart, MuseGlimmerChatTemplate, MuseGlimmerTokenizer, ReasoningEffort,
    RenderOptions, VideoPlaceholderSpec, EOM_TOKEN, MESSAGE_TOKEN, START_TOKEN,
};
use muse_glimmer::config::{MuseGlimmerConfig, EOM_TOKEN_ID, GGUF_ARCHITECTURE, MODEL_TYPE};
use muse_glimmer::model::{
    is_identity_prefix, LogitMode, MuseGlimmerCapturePlan, MuseGlimmerGgmlVocabWeight,
    MuseGlimmerModel, MuseGlimmerModelError, MuseGlimmerRuntimeOptions, MuseGlimmerSession,
    MuseGlimmerSessionSnapshot, MuseGlimmerVerifyLane, VisionInjection, DEFAULT_MAX_BATCH_TOKENS,
};
use muse_glimmer::vision::{patchify_image, patchify_video, VisionGrid};
use muse_glimmer::weights::{MuseGlimmerGgufVocabDtype, MuseGlimmerGgufWeights};
use sampling::reference::{sample as sample_cpu, Input as SampleCpuInput, ReferenceError};
use sampling::{SpecTreeChild, SpecTreeNode, SpecTreeNodeOutcome};
use serde_json::{json, Value as JsonValue};
use spec::gate::{DeviceReport, GateBytes, MemoryGate};
use spec::verify_budget::{LaneVerifyInput, VerifyBudget, VerifyBudgetConfig, VerifyCostRegime};
use vision::decode::decode_to_rgb;
use vision::resample::resample_bicubic;
use vision::{plan_request_with_config, VisualPlan};

use crate::config::{EngineConfig, EngineOpenOptions, SpeculativeConfig};
use crate::engine::{ContinuousIntake, Job, PrefixAffinity, Resident};
use crate::error::{invalid, EngineError, GenerationError};
use crate::info::EngineInfo;
use crate::memory_guard::{MemoryGuard, MemoryPressureSource, ShedAction};
use crate::prefix_cache::{
    cold_record_namespace, cold_refusal_is_ordinary, cold_unix_ms, ColdCacheConfig,
    ColdCheckpointFingerprint, PrefixCacheConfig, COLD_ADOPT_POLL_INTERVAL,
};
use crate::request::{ContentPart, GenerationRequest, Message, Role, VisualKind, VisualSource};
use crate::sampling::{
    resolve_sampling_seed, SamplingOverrides, SamplingParams, SamplingResolution,
    SUFFIX_REPETITION_ALL,
};
use crate::scheduler_policy::{
    plan_contended_prefill_chunk_rows, AsyncLookupIndex, PrefillLatencyTracker, TimeDebtController,
};
use crate::startup_log::{
    DeviceSummary, ModelSummary, ModelTopology, PrecisionSummary, PrefillAccelerationSummary,
    PrefixCacheSummary, SpeculativeSummary, StartupEntryLog,
};
use crate::stream::{FinishReason, Outcome};
use crate::thinking::{ThinkingBoundary, ThinkingBudgetState};

const CONFIG_FILE: &str = "config.json";

/// Maximum time to drain queued ColdTier writes during clean shutdown.
const COLD_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum safetensors header bytes folded into the fast checkpoint fingerprint.
const MAX_SAFETENSORS_HEADER_BYTES: usize = 1024 * 1024;

/// Leading tensor payload sample bytes folded into the fast checkpoint fingerprint.
const MAX_SHARD_SAMPLE_BYTES: usize = 4096;

/// Versioned binary codec magic & version for Muse Glimmer split-KV ColdTier records.
const COLD_RECORD_MAGIC: &[u8; 8] = b"MGLMRC01";
const COLD_RECORD_VERSION: u32 = 1;

/// Minimum contended prefill chunk size so dense 30B prefill tiles remain well-utilized
/// while bounding streaming decode ITL.
const MUSE_GLIMMER_MIN_CONTENDED_CHUNK_ROWS: usize = 64;

/// Maximum intermediate periodic SWA snapshots retained per long prefill.
const MAX_PERIODIC_SWA_SNAPSHOTS: usize = 16;

/// Default target decode gap (ms) for EWMA contended prefill chunk sizing.
const DECODE_GAP_TARGET_MS: f64 = 45.0;

/// Default decode wall-time share for time-debt interleaving.
const DECODE_TIME_SHARE: f64 = 0.50;

fn is_gguf_file_path(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

fn is_muse_glimmer_gguf_backbone_file(path: &Path) -> bool {
    if !is_gguf_file_path(path) {
        return false;
    }
    let lower_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if lower_name.starts_with("dflash-") || lower_name.contains("-dflash-") {
        return false;
    }
    let Ok(file) = GgufFile::open(path) else {
        return false;
    };
    !file.is_mmproj()
        && !file.is_ple_only()
        && !file.is_speculator_draft()
        && file.metadata_str("general.architecture") == Some(GGUF_ARCHITECTURE)
}

fn is_muse_glimmer_gguf_path_or_dir(path: &Path) -> bool {
    if is_gguf_file_path(path) {
        return is_muse_glimmer_gguf_backbone_file(path);
    }
    if path.is_dir() {
        return std::fs::read_dir(path).ok().is_some_and(|entries| {
            entries
                .flatten()
                .any(|entry| is_muse_glimmer_gguf_backbone_file(&entry.path()))
        });
    }
    false
}

/// Detect whether `directory` declares a `muse_glimmer` SafeTensors or
/// `muse-glimmer` GGUF v3 checkpoint.
pub fn is_muse_glimmer_directory(directory: &Path) -> bool {
    muse_glimmer::is_muse_glimmer_directory(directory)
        || is_muse_glimmer_gguf_path_or_dir(directory)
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

fn map_gpu_error(err: &GpuError) -> GenerationError {
    match err {
        GpuError::NoCandidates => GenerationError::NoCandidates,
        other => GenerationError::Device(other.to_string()),
    }
}

fn map_model_error(err: MuseGlimmerModelError) -> GenerationError {
    match err {
        MuseGlimmerModelError::Gpu(g) => map_gpu_error(&g),
        MuseGlimmerModelError::InvalidInput(msg) => invalid(msg),
        other => GenerationError::Device(other.to_string()),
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

fn derive_muse_glimmer_weights_key(directory: &Path, weight_identity: Option<String>) -> String {
    if let Some(id) = weight_identity.filter(|s| !s.is_empty()) {
        return id;
    }
    let mut states = [Crc32c::new(), Crc32c::new(), Crc32c::new(), Crc32c::new()];
    for (idx, state) in states.iter_mut().enumerate() {
        state.update(&[b'm', b'g', b'l', b'm', idx as u8]);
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
    hex.push_str("mglmfast-");
    for state in states {
        for byte in state.finish().to_le_bytes() {
            let _ = write!(hex, "{byte:02x}");
        }
    }
    hex
}

fn muse_glimmer_layout_tag(
    cfg: &MuseGlimmerConfig,
    kv_format: KvFormat,
    swa_dtype: SwaRingDtype,
    page_size: usize,
    swa_ring_capacity: usize,
    drafter_tag: Option<&str>,
    gguf_vision_enabled: Option<bool>,
) -> String {
    let tc = &cfg.text_config;
    let base = format!(
        "mglm/v{COLD_RECORD_VERSION}/L{}/G{}/S{}/kv={}/swa={}/w={}/rc={}/h={}/d={}/p={}/dflash={}",
        tc.num_hidden_layers,
        tc.global_layer_count(),
        tc.local_layer_count(),
        kv_format.cache_namespace_tag(),
        swa_dtype_tag(swa_dtype),
        tc.sliding_window,
        swa_ring_capacity,
        tc.num_key_value_heads,
        tc.head_dim,
        page_size.max(1),
        drafter_tag.unwrap_or("none"),
    );
    match gguf_vision_enabled {
        Some(vision_enabled) => format!(
            "{base}/fmt=gguf/mmproj={}",
            if vision_enabled { "on" } else { "off" }
        ),
        None => base,
    }
}

fn swa_dtype_tag(dtype: SwaRingDtype) -> &'static str {
    match dtype {
        SwaRingDtype::Bf16 => "bf16",
        SwaRingDtype::F32 => "f32",
    }
}

fn swa_dtype_to_u8(dtype: SwaRingDtype) -> u8 {
    match dtype {
        SwaRingDtype::Bf16 => 1,
        SwaRingDtype::F32 => 2,
    }
}

fn swa_dtype_from_u8(raw: u8) -> Result<SwaRingDtype, String> {
    match raw {
        1 => Ok(SwaRingDtype::Bf16),
        2 => Ok(SwaRingDtype::F32),
        other => Err(format!("unknown swa_dtype code {other}")),
    }
}

fn kv_format_to_u8(fmt: KvFormat) -> u8 {
    match fmt {
        KvFormat::Fp32 => 1,
        KvFormat::Bf16 => 2,
        KvFormat::Int8 => 3,
        KvFormat::HqK4V3 => 4,
    }
}

fn kv_format_from_u8(raw: u8) -> Result<KvFormat, String> {
    match raw {
        1 => Ok(KvFormat::Fp32),
        2 => Ok(KvFormat::Bf16),
        3 => Ok(KvFormat::Int8),
        4 => Ok(KvFormat::HqK4V3),
        other => Err(format!("unknown kv_format code {other}")),
    }
}

// ---------------------------------------------------------------------------
// Split-KV Prefix Cache + Versioned SSD ColdTier with SWA-2048 Ring Snapshots
// ---------------------------------------------------------------------------

/// Geometry descriptor verified during versioned ColdTier deserialization.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SplitKvGeometry {
    global_layers: usize,
    local_layers: usize,
    page_size: usize,
    kv_format: KvFormat,
    swa_dtype: SwaRingDtype,
    swa_ring_capacity: usize,
    kv_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    drafter_tag: Option<String>,
}

impl SplitKvGeometry {
    /// Exact byte size of one physical global-KV page slot in `KvPagePool`.
    fn global_slot_bytes(&self) -> Result<usize, EngineError> {
        if self.global_layers == 0 {
            return Ok(0);
        }
        metal::kv_pool::KvPoolLayout::new(
            self.kv_format,
            self.global_layers,
            self.page_size.max(1),
            self.kv_heads,
            self.head_dim,
        )
        .map(|layout| layout.slot_bytes())
        .map_err(|err| {
            EngineError::Model(format!(
                "invalid MuseGlimmer prefix-cache global KV geometry: {err}"
            ))
        })
    }
}

/// In-memory checkpoint holding zero-copy global `PhysicalPage` handles,
/// 39-layer local SWA-2048 ring bytes, and an optional DFlash-2 drafter
/// context snapshot.
#[derive(Clone)]
struct MuseGlimmerCachedCheckpoint {
    tokens: Vec<u32>,
    session: MuseGlimmerSessionSnapshot,
    drafter: Option<DrafterContextSnapshot>,
    drafter_tag: Option<String>,
}

impl MuseGlimmerCachedCheckpoint {
    /// GPU global-page footprint referenced by this checkpoint (before cross-entry deduplication).
    fn gpu_bytes(&self) -> usize {
        self.session.global_pages.iter().map(|p| p.len()).sum()
    }

    /// Unshared CPU heap bytes owned exclusively by this checkpoint (SWA rings + drafter snapshot).
    fn cpu_snapshot_bytes(&self) -> usize {
        let swa_bytes: usize = self
            .session
            .swa_k_bytes
            .iter()
            .chain(self.session.swa_v_bytes.iter())
            .map(Vec::len)
            .sum();
        let drafter_bytes: usize = self.drafter.as_ref().map_or(0, |d| {
            d.keys
                .iter()
                .chain(d.values.iter())
                .map(Vec::len)
                .sum::<usize>()
        });
        swa_bytes.saturating_add(drafter_bytes)
    }

    /// Total RAM/UMA footprint of this checkpoint (global pages + SWA ring bytes + drafter snapshot).
    fn byte_len(&self) -> usize {
        self.gpu_bytes().saturating_add(self.cpu_snapshot_bytes())
    }

    /// Encode this split-KV + SWA-ring + optional drafter checkpoint into a
    /// versioned, CRC32C-checked binary payload for SSD [`ColdTier`] persistence.
    fn to_cold_bytes(&self, geom: &SplitKvGeometry) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len().saturating_add(256));
        out.extend_from_slice(COLD_RECORD_MAGIC);
        out.extend_from_slice(&COLD_RECORD_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.session.seq_len as u64).to_le_bytes());
        out.extend_from_slice(&(geom.global_layers as u32).to_le_bytes());
        out.extend_from_slice(&(geom.local_layers as u32).to_le_bytes());
        out.extend_from_slice(&(geom.page_size as u32).to_le_bytes());
        out.push(kv_format_to_u8(geom.kv_format));
        out.push(swa_dtype_to_u8(self.session.swa_dtype));
        out.extend_from_slice(&(self.session.swa_ring_capacity as u32).to_le_bytes());
        out.extend_from_slice(&(geom.kv_heads as u32).to_le_bytes());
        out.extend_from_slice(&(geom.head_dim as u32).to_le_bytes());
        out.extend_from_slice(&(geom.sliding_window as u32).to_le_bytes());

        // Exact token history for fail-closed prefix verification.
        out.extend_from_slice(&(self.tokens.len() as u64).to_le_bytes());
        for &tok in &self.tokens {
            out.extend_from_slice(&tok.to_le_bytes());
        }

        // 13 global NoPE paged KV layer pages.
        out.extend_from_slice(&(self.session.global_pages.len() as u32).to_le_bytes());
        for page in &self.session.global_pages {
            let raw = page.as_bytes();
            out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            out.extend_from_slice(raw);
        }

        // 39 local SWA-2048 ring buffers.
        out.extend_from_slice(&(self.session.swa_k_bytes.len() as u32).to_le_bytes());
        for (k, v) in self
            .session
            .swa_k_bytes
            .iter()
            .zip(self.session.swa_v_bytes.iter())
        {
            out.extend_from_slice(&(k.len() as u32).to_le_bytes());
            out.extend_from_slice(k);
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            out.extend_from_slice(v);
        }

        // Optional DFlash-2 drafter context snapshot.
        if let Some(dr) = &self.drafter {
            out.push(1u8);
            out.extend_from_slice(&dr.committed.to_le_bytes());
            out.extend_from_slice(&(dr.active_rows as u32).to_le_bytes());
            let tag = self.drafter_tag.as_deref().unwrap_or("");
            out.extend_from_slice(&(tag.len() as u32).to_le_bytes());
            out.extend_from_slice(tag.as_bytes());
            out.extend_from_slice(&(dr.keys.len() as u32).to_le_bytes());
            for (k, v) in dr.keys.iter().zip(dr.values.iter()) {
                out.extend_from_slice(&(k.len() as u32).to_le_bytes());
                out.extend_from_slice(k);
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                out.extend_from_slice(v);
            }
        } else {
            out.push(0u8);
        }

        let checksum = crc32c(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Decode and validate a versioned SSD [`ColdTier`] payload, allocating fresh
    /// global pages from `kv_pool`.
    fn from_cold_bytes(
        raw: &[u8],
        geom: &SplitKvGeometry,
        kv_pool: &Arc<KvPagePool>,
    ) -> Result<Self, String> {
        if raw.len() < COLD_RECORD_MAGIC.len() + 8 {
            return Err("cold record truncated before header/checksum".to_string());
        }
        let body_len = raw.len() - 4;
        let expected_crc = u32::from_le_bytes(
            raw[body_len..]
                .try_into()
                .map_err(|_| "corrupt trailing checksum".to_string())?,
        );
        let actual_crc = crc32c(&raw[..body_len]);
        if actual_crc != expected_crc {
            return Err(format!(
                "cold record CRC32C mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            ));
        }

        let mut cur = ByteCursor::new(&raw[..body_len]);
        let magic = cur.read_bytes(COLD_RECORD_MAGIC.len())?;
        if magic != COLD_RECORD_MAGIC {
            return Err("cold record magic mismatch".to_string());
        }
        let version = cur.read_u32()?;
        if version != COLD_RECORD_VERSION {
            return Err(format!("unsupported cold record version {version}"));
        }

        let seq_len = usize::try_from(cur.read_u64()?).map_err(|_| "seq_len overflow")?;
        let global_layers = cur.read_u32()? as usize;
        let local_layers = cur.read_u32()? as usize;
        let page_size = cur.read_u32()? as usize;
        let kv_format = kv_format_from_u8(cur.read_u8()?)?;
        let swa_dtype = swa_dtype_from_u8(cur.read_u8()?)?;
        let swa_ring_capacity = cur.read_u32()? as usize;
        let kv_heads = cur.read_u32()? as usize;
        let head_dim = cur.read_u32()? as usize;
        let sliding_window = cur.read_u32()? as usize;

        if global_layers != geom.global_layers
            || local_layers != geom.local_layers
            || page_size != geom.page_size
            || kv_format != geom.kv_format
            || swa_dtype != geom.swa_dtype
            || swa_ring_capacity != geom.swa_ring_capacity
            || kv_heads != geom.kv_heads
            || head_dim != geom.head_dim
            || sliding_window != geom.sliding_window
        {
            return Err("cold record geometry disagrees with active model".to_string());
        }

        let token_len = usize::try_from(cur.read_u64()?).map_err(|_| "token_len overflow")?;
        if token_len != seq_len {
            return Err(format!(
                "cold record token_len ({token_len}) != seq_len ({seq_len})"
            ));
        }
        let mut tokens = Vec::with_capacity(token_len);
        for _ in 0..token_len {
            tokens.push(cur.read_u32()?);
        }

        let page_count = cur.read_u32()? as usize;
        let expected_pages = if global_layers == 0 || seq_len == 0 {
            0
        } else {
            seq_len.div_ceil(page_size)
        };
        if page_count != expected_pages {
            return Err(format!(
                "cold record global page count ({page_count}) != expected ({expected_pages})"
            ));
        }
        let slot_bytes = kv_pool.layout().slot_bytes();
        let mut global_pages = Vec::with_capacity(page_count);
        for _ in 0..page_count {
            let len = cur.read_u32()? as usize;
            if len != slot_bytes {
                return Err(format!(
                    "cold record global page bytes ({len}) != pool slot_bytes ({slot_bytes})"
                ));
            }
            let bytes = cur.read_bytes(len)?;
            let page = kv_pool.allocate().map_err(|err| {
                format!("failed allocating global KV page for cold restore: {err}")
            })?;
            page.write_bytes(bytes)
                .map_err(|err| format!("failed writing global KV page for cold restore: {err}"))?;
            global_pages.push(Arc::new(page));
        }

        let swa_layers = cur.read_u32()? as usize;
        if swa_layers != local_layers {
            return Err(format!(
                "cold record swa_layers ({swa_layers}) != expected ({local_layers})"
            ));
        }
        let expected_ring_bytes = swa_ring_capacity
            .saturating_mul(kv_heads)
            .saturating_mul(head_dim)
            .saturating_mul(swa_dtype.elem_bytes());
        let mut swa_k_bytes = Vec::with_capacity(swa_layers);
        let mut swa_v_bytes = Vec::with_capacity(swa_layers);
        for _ in 0..swa_layers {
            let k_len = cur.read_u32()? as usize;
            if k_len != expected_ring_bytes {
                return Err(format!(
                    "cold record swa k_len ({k_len}) != expected ({expected_ring_bytes})"
                ));
            }
            swa_k_bytes.push(cur.read_bytes(k_len)?.to_vec());
            let v_len = cur.read_u32()? as usize;
            if v_len != expected_ring_bytes {
                return Err(format!(
                    "cold record swa v_len ({v_len}) != expected ({expected_ring_bytes})"
                ));
            }
            swa_v_bytes.push(cur.read_bytes(v_len)?.to_vec());
        }

        let has_drafter = cur.read_u8()?;
        let (drafter, drafter_tag) = match has_drafter {
            0 => (None, None),
            1 => {
                let committed = cur.read_u64()?;
                let active_rows = cur.read_u32()? as usize;
                let tag_len = cur.read_u32()? as usize;
                let tag_bytes = cur.read_bytes(tag_len)?;
                let tag = String::from_utf8(tag_bytes.to_vec())
                    .map_err(|_| "invalid UTF-8 in cold drafter_tag".to_string())?;
                let d_layers = cur.read_u32()? as usize;
                let mut keys = Vec::with_capacity(d_layers);
                let mut values = Vec::with_capacity(d_layers);
                for _ in 0..d_layers {
                    let k_len = cur.read_u32()? as usize;
                    keys.push(cur.read_bytes(k_len)?.to_vec());
                    let v_len = cur.read_u32()? as usize;
                    values.push(cur.read_bytes(v_len)?.to_vec());
                }
                let tag_matches = geom.drafter_tag.as_deref() == Some(tag.as_str());
                if tag_matches {
                    (
                        Some(DrafterContextSnapshot {
                            committed,
                            active_rows,
                            keys,
                            values,
                        }),
                        Some(tag),
                    )
                } else {
                    (None, None)
                }
            }
            other => return Err(format!("invalid has_drafter flag {other}")),
        };

        if cur.remaining() != 0 {
            return Err(format!(
                "trailing {} unparsed bytes in cold record",
                cur.remaining()
            ));
        }

        Ok(Self {
            tokens,
            session: MuseGlimmerSessionSnapshot {
                seq_len,
                global_pages,
                swa_ring_capacity,
                swa_dtype,
                swa_k_bytes,
                swa_v_bytes,
            },
            drafter,
            drafter_tag,
        })
    }
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "byte cursor overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "unexpected EOF reading {n} bytes (only {} remaining)",
                self.remaining()
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

/// Split an encoded checkpoint blob into `page_count` synthetic [`PageRef`]s for
/// `ColdTier`'s `RestorePoint` contract (`pages.len() * page_size == tokens.len()`).
fn chunk_blob_into_pages(blob: Vec<u8>, page_count: usize) -> Vec<PageRef> {
    let count = page_count.max(1);
    if count == 1 {
        return vec![Page::new(0, blob)];
    }
    let base = blob.len() / count;
    let rem = blob.len() % count;
    let mut offset = 0usize;
    let mut pages = Vec::with_capacity(count);
    for idx in 0..count {
        let len = base + usize::from(idx < rem);
        pages.push(Page::new(idx as u64, blob[offset..offset + len].to_vec()));
        offset += len;
    }
    pages
}

struct CachedMuseGlimmerEntry {
    namespace_hash: u64,
    tokens: Vec<u32>,
    checkpoint: Arc<MuseGlimmerCachedCheckpoint>,
    last_used_at: Instant,
    is_turn_boundary: bool,
}

struct OutstandingColdAdopt {
    request_id: u64,
    tokens: Vec<u32>,
}

struct MuseGlimmerColdState {
    tier: ColdTier,
    outstanding_adopt: Option<OutstandingColdAdopt>,
    ready_restore: Option<ColdRestore>,
    in_flight_writes: HashMap<u64, ColdCheckpointFingerprint>,
    persisted: HashSet<ColdCheckpointFingerprint>,
}

/// Divisor bounding unshared CPU SWA/drafter snapshot heap within the hot prefix budget
/// (matching `qwen3_5_resident::LONG_HORIZON_SNAPSHOT_BUDGET_DIVISOR`).
const MUSE_GLIMMER_SNAPSHOT_BUDGET_DIVISOR: usize = 6;

/// Split-KV prefix cache combining bounded LRU hot-tier checkpoints (sole owner
/// of cached global NoPE `Arc<PhysicalPage>` handles and 39-layer SWA-2048 ring
/// snapshots) with versioned SSD [`ColdTier`] persistence.
struct MuseGlimmerPrefixCache {
    enabled: bool,
    page_size: usize,
    hot_budget_bytes: usize,
    session_admission_bytes: usize,
    ttl: Duration,
    namespace: Namespace,
    namespace_hash: u64,
    geometry: SplitKvGeometry,
    page_refs: HashMap<u32, usize>,
    slot_bytes: usize,
    live_gpu_bytes: usize,
    live_cpu_bytes: usize,
    cpu_snapshot_budget_bytes: usize,
    entries: VecDeque<CachedMuseGlimmerEntry>,
    cold: Option<MuseGlimmerColdState>,
}

impl MuseGlimmerPrefixCache {
    fn disabled(geometry: SplitKvGeometry) -> Self {
        let page_size = geometry.page_size.max(1);
        let slot_bytes = match geometry.global_slot_bytes() {
            Ok(bytes) => bytes,
            Err(err) => {
                debug_assert!(
                    false,
                    "disabled prefix cache received invalid geometry: {err}"
                );
                0
            }
        };
        let ns = Namespace::new(MODEL_TYPE, "disabled", "disabled");
        Self {
            enabled: false,
            page_size,
            hot_budget_bytes: 0,
            session_admission_bytes: 0,
            ttl: Duration::from_secs(1),
            namespace: ns,
            namespace_hash: 0,
            geometry,
            page_refs: HashMap::new(),
            slot_bytes,
            live_gpu_bytes: 0,
            live_cpu_bytes: 0,
            cpu_snapshot_budget_bytes: 0,
            entries: VecDeque::new(),
            cold: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn open(
        cfg: &PrefixCacheConfig,
        explicit_cold: Option<&ColdCacheConfig>,
        cold_dir_optional: bool,
        model_key: &str,
        weights_key: &str,
        layout_key: &str,
        geometry: SplitKvGeometry,
        max_concurrency: usize,
        single_cpu_snapshot_bytes: usize,
    ) -> Result<Self, EngineError> {
        let page_size = cfg.page_size.max(1);
        let hot_bytes = cfg.hot_bytes.max(1);
        let hot_budget_bytes = usize::try_from(hot_bytes).unwrap_or(usize::MAX);
        let session_admission_bytes =
            usize::try_from(cfg.admission_session_bytes).unwrap_or(usize::MAX);
        let slot_bytes = geometry.global_slot_bytes()?;
        let cpu_snapshot_budget_bytes = muse_glimmer_cpu_snapshot_budget_bytes(
            hot_budget_bytes,
            max_concurrency,
            single_cpu_snapshot_bytes,
        );

        let namespace = Namespace::new(model_key, weights_key, layout_key).with_salt(&cfg.salt);
        let namespace_hash = stable_hash64(&cfg.salt, model_key, weights_key, layout_key);

        let cold = Self::open_cold_state(
            cfg,
            explicit_cold,
            cold_dir_optional,
            &namespace,
            model_key,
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
            geometry,
            page_refs: HashMap::new(),
            slot_bytes,
            live_gpu_bytes: 0,
            live_cpu_bytes: 0,
            cpu_snapshot_budget_bytes,
            entries: VecDeque::new(),
            cold,
        })
    }

    fn live_bytes(&self) -> usize {
        self.live_gpu_bytes.saturating_add(self.live_cpu_bytes)
    }

    fn add_entry_accounting(&mut self, ckpt: &MuseGlimmerCachedCheckpoint) {
        for page in &ckpt.session.global_pages {
            *self.page_refs.entry(page.slot_id()).or_insert(0) += 1;
        }
        self.live_gpu_bytes = self.page_refs.len().saturating_mul(self.slot_bytes);
        self.live_cpu_bytes = self
            .live_cpu_bytes
            .saturating_add(ckpt.cpu_snapshot_bytes());
    }

    fn remove_entry_accounting(&mut self, ckpt: &MuseGlimmerCachedCheckpoint) {
        let _ = self.remove_entry_accounting_tracking(ckpt, None);
    }

    /// Decrement GPU page refcounts and CPU snapshot bytes for `ckpt`.
    /// When `tracked_slots` is provided, returns how many unique slot IDs in
    /// `tracked_slots` dropped from refcount `1 -> 0` (removed from `page_refs`).
    fn remove_entry_accounting_tracking(
        &mut self,
        ckpt: &MuseGlimmerCachedCheckpoint,
        tracked_slots: Option<&HashSet<u32>>,
    ) -> usize {
        let mut freed_tracked = 0usize;
        for page in &ckpt.session.global_pages {
            let sid = page.slot_id();
            if let std::collections::hash_map::Entry::Occupied(mut e) = self.page_refs.entry(sid) {
                let next = e.get().saturating_sub(1);
                if next == 0 {
                    e.remove();
                    if tracked_slots.is_some_and(|set| set.contains(&sid)) {
                        freed_tracked += 1;
                    }
                } else {
                    *e.get_mut() = next;
                }
            }
        }
        self.live_gpu_bytes = self.page_refs.len().saturating_mul(self.slot_bytes);
        self.live_cpu_bytes = self
            .live_cpu_bytes
            .saturating_sub(ckpt.cpu_snapshot_bytes());
        freed_tracked
    }

    fn open_cold_state(
        cfg: &PrefixCacheConfig,
        explicit_cold: Option<&ColdCacheConfig>,
        cold_dir_optional: bool,
        namespace: &Namespace,
        model_key: &str,
        page_size: usize,
    ) -> Result<Option<MuseGlimmerColdState>, EngineError> {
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
            .map_err(|err| {
                EngineError::Model(format!("the cold tier configuration is refused: {err}"))
            })?;

        match ColdTier::open(cold_cfg) {
            Ok(tier) => {
                crate::prefix_cache::write_cold_scope_metadata(tier.config().root(), model_key);
                Ok(Some(MuseGlimmerColdState {
                    tier,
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
        let old_entries = std::mem::take(&mut self.entries);
        let mut kept = VecDeque::with_capacity(old_entries.len());
        for entry in old_entries {
            if now.saturating_duration_since(entry.last_used_at) > ttl {
                self.remove_entry_accounting(&entry.checkpoint);
            } else {
                kept.push_back(entry);
            }
        }
        self.entries = kept;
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
                    let is_current = state
                        .outstanding_adopt
                        .as_ref()
                        .is_some_and(|p| p.request_id == request);
                    if is_current {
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

    fn decode_and_promote_cold(
        &mut self,
        ready: ColdRestore,
        expected_record_ns: &Namespace,
        query_tokens: &[u32],
        min_useful_depth: usize,
        kv_pool: &Arc<KvPagePool>,
        now: Instant,
    ) -> Option<(usize, Arc<MuseGlimmerCachedCheckpoint>)> {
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
        let decoded =
            match MuseGlimmerCachedCheckpoint::from_cold_bytes(&raw, &self.geometry, kv_pool) {
                Ok(ckpt) => ckpt,
                Err(err) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = MODEL_TYPE,
                        "ignoring corrupt cold checkpoint at depth {matched_depth}: {err}"
                    );
                    return None;
                }
            };
        if decoded.session.seq_len != matched_depth || decoded.tokens.as_slice() != ready.tokens() {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = MODEL_TYPE,
                "ignoring cold checkpoint whose seq_len/tokens disagree with matched depth {matched_depth}"
            );
            return None;
        }
        let ckpt_arc = Arc::new(decoded);
        let _ = self.insert_hot_only(ready.tokens().to_vec(), Arc::clone(&ckpt_arc), true, now);
        Some((matched_depth, ckpt_arc))
    }

    fn adopt_from_cold(
        &mut self,
        query_tokens: &[u32],
        min_useful_depth: usize,
        kv_pool: &Arc<KvPagePool>,
        now: Instant,
    ) -> Option<(usize, Arc<MuseGlimmerCachedCheckpoint>)> {
        let min_tokens = self.cold.as_ref()?.tier.config().min_tokens();
        let cold_ns = cold_record_namespace(&self.namespace, query_tokens, min_tokens);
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

        if let Some(ready) = self.cold.as_mut().and_then(|s| s.ready_restore.take()) {
            if let Some(hit) = self.decode_and_promote_cold(
                ready,
                &cold_ns,
                query_tokens,
                min_useful_depth,
                kv_pool,
                now,
            ) {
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
            .is_some_and(|pending| pending.tokens == query_tokens);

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
                    kv_pool,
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

    /// Match the longest valid split-KV + SWA snapshot strictly shorter than
    /// `prompt_tokens.len()`, consulting both hot RAM and SSD `ColdTier`.
    ///
    /// Because periodic and turn-boundary SWA-2048 snapshots are retained, an
    /// arbitrary branch point older than 2048 tokens cleanly matches the deepest
    /// snapshot at `depth <= branch_point` (never restoring an overwritten SWA
    /// ring) so replaying `prompt_tokens[depth..]` guarantees 100.0% parity.
    fn match_longest(
        &mut self,
        prompt_tokens: &[u32],
        kv_pool: &Arc<KvPagePool>,
    ) -> Option<(usize, Arc<MuseGlimmerCachedCheckpoint>)> {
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
                    self.adopt_from_cold(&prompt_tokens[..max_reusable], best_len, kv_pool, now)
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

    /// Insert a checkpoint into the bounded LRU hot table (sole hot-tier owner
    /// of cached global `Arc<PhysicalPage>` handles and SWA snapshots), keeping
    /// distinct periodic and turn-boundary ancestors intact so arbitrary branch
    /// points older than the SWA window remain restorable.
    fn insert_hot_only(
        &mut self,
        prefix_tokens: Vec<u32>,
        checkpoint: Arc<MuseGlimmerCachedCheckpoint>,
        is_turn_boundary: bool,
        now: Instant,
    ) -> bool {
        if !self.enabled {
            return false;
        }
        let bytes = checkpoint.byte_len();
        let new_cpu_bytes = checkpoint.cpu_snapshot_bytes();
        if prefix_tokens.is_empty()
            || bytes == 0
            || bytes > self.hot_budget_bytes
            || bytes > self.session_admission_bytes
            || new_cpu_bytes > self.cpu_snapshot_budget_bytes
        {
            return false;
        }
        self.purge_expired(now);

        // Replace only exact token-sequence duplicates; keep earlier periodic /
        // turn-boundary ancestors so branching older than 2048 tokens hits them!
        let ns = self.namespace_hash;
        let old_entries = std::mem::take(&mut self.entries);
        let mut kept = VecDeque::with_capacity(old_entries.len());
        for entry in old_entries {
            if entry.namespace_hash == ns && entry.tokens == prefix_tokens {
                self.remove_entry_accounting(&entry.checkpoint);
            } else {
                kept.push_back(entry);
            }
        }
        self.entries = kept;

        let new_slots: HashSet<u32> = checkpoint
            .session
            .global_pages
            .iter()
            .map(|p| p.slot_id())
            .collect();
        let mut delta_gpu_bytes = new_slots
            .iter()
            .filter(|sid| !self.page_refs.contains_key(sid))
            .count()
            .saturating_mul(self.slot_bytes);
        while !self.entries.is_empty()
            && (self
                .live_bytes()
                .saturating_add(delta_gpu_bytes)
                .saturating_add(new_cpu_bytes)
                > self.hot_budget_bytes
                || self.live_cpu_bytes.saturating_add(new_cpu_bytes)
                    > self.cpu_snapshot_budget_bytes)
        {
            // Prefer evicting non-turn-boundary entries first, then oldest LRU.
            let victim_idx = self
                .entries
                .iter()
                .position(|e| !e.is_turn_boundary)
                .unwrap_or(0);
            let Some(evicted) = self.entries.remove(victim_idx) else {
                break;
            };
            let freed_shared =
                self.remove_entry_accounting_tracking(&evicted.checkpoint, Some(&new_slots));
            delta_gpu_bytes =
                delta_gpu_bytes.saturating_add(freed_shared.saturating_mul(self.slot_bytes));
        }

        self.add_entry_accounting(&checkpoint);
        self.entries.push_back(CachedMuseGlimmerEntry {
            namespace_hash: ns,
            tokens: prefix_tokens,
            checkpoint,
            last_used_at: now,
            is_turn_boundary,
        });
        true
    }

    fn persist_to_cold_async(
        &mut self,
        prefix_tokens: &[u32],
        checkpoint: &MuseGlimmerCachedCheckpoint,
    ) {
        if !self.enabled || self.cold.is_none() {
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
        let record_ns = cold_record_namespace(&self.namespace, prefix_tokens, min_tokens);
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
        }

        let encoded = checkpoint.to_cold_bytes(&self.geometry);
        let page_count = prefix_tokens.len() / self.page_size;
        let pages = chunk_blob_into_pages(encoded, page_count);
        let demand = RestorePoint::disk_demand_of(&record_ns, prefix_tokens.len(), &pages, None);

        let mut hot_depths: HashMap<NamespaceDigest, usize> = HashMap::new();
        for entry in &self.entries {
            if entry.tokens.len() < min_tokens {
                continue;
            }
            let entry_ns = cold_record_namespace(&self.namespace, &entry.tokens, min_tokens);
            let digest = NamespaceDigest::of(&entry_ns);
            hot_depths
                .entry(digest)
                .and_modify(|max_d| *max_d = (*max_d).max(entry.tokens.len()))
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
                    model = MODEL_TYPE,
                    "cold tier declined prefix: {err}"
                );
            }
            return;
        }
        self.poll_cold(now_ms);
    }

    fn insert(
        &mut self,
        prefix_tokens: Vec<u32>,
        checkpoint: Arc<MuseGlimmerCachedCheckpoint>,
        is_turn_boundary: bool,
    ) -> bool {
        let now = Instant::now();
        if !self.insert_hot_only(
            prefix_tokens.clone(),
            Arc::clone(&checkpoint),
            is_turn_boundary,
            now,
        ) {
            return false;
        }
        self.persist_to_cold_async(&prefix_tokens, &checkpoint);
        true
    }

    fn evict_fraction(&mut self, fraction: f64) {
        if !self.enabled || self.entries.is_empty() || fraction <= 0.0 {
            return;
        }
        if fraction >= 1.0 {
            self.entries.clear();
            self.page_refs.clear();
            self.live_gpu_bytes = 0;
            self.live_cpu_bytes = 0;
            return;
        }
        let remove = ((self.entries.len() as f64) * fraction).ceil() as usize;
        for _ in 0..remove.min(self.entries.len()) {
            if let Some(evicted) = self.entries.pop_front() {
                self.remove_entry_accounting(&evicted.checkpoint);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// DFlash-2 Speculator Runtime for Muse Glimmer (Candidate Tree + Lookup + CB2)
// ---------------------------------------------------------------------------

const DISABLE_DRAFT_AHEAD_ENV: &str = "GENIE_DISABLE_DRAFT_AHEAD";
const DEFAULT_SUFFIX_LOOKUP_WINDOW: usize = 8_192;
const MIN_AUTO_HOT_PREFIX_BYTES: u64 = 512 * 1024 * 1024;

fn parse_disable_draft_ahead_env(raw: Option<&str>) -> bool {
    let Some(val) = raw else {
        return false;
    };
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn draft_ahead_enabled() -> bool {
    !parse_disable_draft_ahead_env(std::env::var(DISABLE_DRAFT_AHEAD_ENV).ok().as_deref())
}

/// Compute the CPU snapshot heap budget for `MuseGlimmerPrefixCache`, keeping
/// `kv_pool_pages` sizing and `MuseGlimmerPrefixCache::open` strictly in sync.
fn muse_glimmer_cpu_snapshot_budget_bytes(
    hot_bytes: usize,
    max_concurrency: usize,
    single_cpu_snapshot_bytes: usize,
) -> usize {
    (hot_bytes / MUSE_GLIMMER_SNAPSHOT_BUDGET_DIVISOR)
        .max(
            max_concurrency
                .max(1)
                .saturating_mul(single_cpu_snapshot_bytes),
        )
        .min(hot_bytes)
}

/// Compute unshared CPU snapshot bytes (SWA rings + optional drafter context) for one checkpoint.
fn muse_glimmer_single_cpu_snapshot_bytes(
    cfg: &MuseGlimmerConfig,
    swa_dtype: SwaRingDtype,
    swa_ring_capacity: usize,
    drafter_geom: Option<&dflash2::DrafterGeometry>,
) -> u64 {
    let tc = &cfg.text_config;
    let swa_bytes = (tc.local_layer_count() as u64)
        .saturating_mul(swa_ring_capacity as u64)
        .saturating_mul(tc.kv_dim() as u64)
        .saturating_mul(2)
        .saturating_mul(swa_dtype.elem_bytes() as u64);
    let drafter_bytes = drafter_geom.map_or(0u64, |g| {
        (g.layers as u64)
            .saturating_mul(g.sliding_window as u64)
            .saturating_mul(g.attention.kv_heads as u64)
            .saturating_mul(g.attention.head_dim as u64)
            .saturating_mul(4)
    });
    swa_bytes.saturating_add(drafter_bytes)
}

/// Compute exact byte footprint of one full-context split-KV + SWA-ring + drafter checkpoint.
fn muse_glimmer_full_context_checkpoint_bytes(
    cfg: &MuseGlimmerConfig,
    context: usize,
    kv_format: KvFormat,
    swa_dtype: SwaRingDtype,
    swa_ring_capacity: usize,
    page_size: usize,
    drafter_geom: Option<&dflash2::DrafterGeometry>,
) -> u64 {
    let tc = &cfg.text_config;
    let global_pages = context.div_ceil(page_size.max(1)) as u64;
    let global_per_tok = (tc.global_layer_count() as u64)
        .saturating_mul(tc.num_key_value_heads as u64)
        .saturating_mul(kv_format.bytes_per_token_per_head(tc.head_dim) as u64);
    let global_bytes = global_pages
        .saturating_mul(page_size.max(1) as u64)
        .saturating_mul(global_per_tok);
    global_bytes.saturating_add(muse_glimmer_single_cpu_snapshot_bytes(
        cfg,
        swa_dtype,
        swa_ring_capacity,
        drafter_geom,
    ))
}

/// Geometry-derived hot prefix-cache cap so `c = 2` 128K AgentX turns + SWA
/// snapshots do not self-evict active conversations, clamped to `uma_remaining / 4`.
fn muse_glimmer_auto_hot_budget_bytes(
    single_ckpt_bytes: u64,
    max_concurrency: usize,
    uma_remaining: u64,
) -> u64 {
    let target = single_ckpt_bytes.saturating_mul((max_concurrency.max(1) + 1) as u64);
    let ceiling = (uma_remaining / 4).max(MIN_AUTO_HOT_PREFIX_BYTES);
    target.clamp(MIN_AUTO_HOT_PREFIX_BYTES, ceiling)
}

struct PendingDraftAhead {
    state: DraftAheadState,
    host_kept_counts: Vec<usize>,
    host_next_anchors: Vec<u32>,
}

struct MuseGlimmerSpeculator {
    drafter: Drafter,
    scratch: DrafterScratch,
    batch_scratch: Option<DrafterBatchScratch>,
    batch_max_lanes: usize,
    capture: MuseGlimmerCapturePlan,
    max_proposals: usize,
    explicit_max_proposals: Option<usize>,
    drafter_tag: String,
    mask_token_id: u32,
    spec_max_lanes: usize,
    calibration_tracker: CalibrationTracker,
    sampled_calibration: AcceptanceCalibration,
    lookup_acceptance: LookupAcceptance,
    verify_budget: VerifyBudget,
    draft_ahead: Option<PendingDraftAhead>,
    da_verify_tokens: Buffer,
    da_verify_parent: Buffer,
    da_verify_width: Buffer,
}

impl Drop for MuseGlimmerSpeculator {
    fn drop(&mut self) {
        if let Some(mut pending) = self.draft_ahead.take() {
            let _ = pending.state.wait_idle();
        }
    }
}

/// Borrow raw un-normed token embeddings and un-softcapped `lm_head` from either
/// SafeTensors (`try_vocab_parts`) or GGUF (`ggml_vocabulary_descriptor`, preserving
/// `draftEmbeddingNorm = false`, `draftSoftcap = false`).
fn borrow_muse_glimmer_vocabulary(
    model: &MuseGlimmerModel,
) -> Result<TargetVocabulary<'_>, EngineError> {
    if let Some(parts) = model.try_vocab_parts() {
        return Ok(TargetVocabulary::from_metal(MetalVocabularyRef {
            device: parts.device,
            vocab_size: parts.vocab_size,
            head_vocab_size: parts.head_vocab_size,
            hidden_size: parts.hidden_size,
            embed: parts.embed,
            head: MetalVocabHead::Linear(parts.head),
            linear_scratch: parts.linear_scratch,
        }));
    }
    let desc = model.ggml_vocabulary_descriptor().ok_or_else(|| {
        EngineError::Model(
            "muse-glimmer model exposes neither SafeTensors vocab parts nor GGML vocabulary descriptor"
                .to_string(),
        )
    })?;
    let embed = match desc.embed {
        MuseGlimmerGgmlVocabWeight::Ggml {
            format,
            weight,
            weight_offset_bytes,
            ..
        } => EmbedWeight::Ggml {
            format,
            table: weight,
            table_offset_bytes: weight_offset_bytes,
        },
        MuseGlimmerGgmlVocabWeight::Bf16 { weight, .. } => EmbedWeight::Bf16 { table: weight },
        MuseGlimmerGgmlVocabWeight::F32 { weight, .. } => EmbedWeight::F32 { table: weight },
    };
    let head = match desc.head {
        MuseGlimmerGgmlVocabWeight::Ggml {
            format,
            weight,
            weight_offset_bytes,
            ..
        } => MetalVocabHead::Ggml {
            format,
            weight,
            weight_offset_bytes,
        },
        MuseGlimmerGgmlVocabWeight::Bf16 { weight, .. } => {
            MetalVocabHead::Linear(LinearWeight::Bf16 { weight })
        }
        MuseGlimmerGgmlVocabWeight::F32 { weight, .. } => {
            MetalVocabHead::Linear(LinearWeight::F32 { weight })
        }
    };
    Ok(TargetVocabulary::from_metal(MetalVocabularyRef {
        device: desc.device,
        vocab_size: desc.vocab_size,
        head_vocab_size: desc.head_vocab_size,
        hidden_size: desc.hidden_size,
        embed,
        head,
        linear_scratch: desc.linear_scratch,
    }))
}

impl MuseGlimmerSpeculator {
    fn borrow_vocabulary<'a>(
        &self,
        model: &'a MuseGlimmerModel,
    ) -> Result<TargetVocabulary<'a>, EngineError> {
        borrow_muse_glimmer_vocabulary(model)
    }

    /// Build a zero-copy `CaptureSlotsRef` view over a `MuseGlimmerCapturePlan`.
    fn capture_slots_ref(capture: &MuseGlimmerCapturePlan) -> CaptureSlotsRef<'_> {
        CaptureSlotsRef {
            layer_count: capture.target_layer_ids().len(),
            hidden_size: capture.hidden_size(),
            max_rows: capture.max_rows(),
            slots: capture.slots(),
        }
    }

    fn invalidate_draft_ahead(&mut self) -> Result<(), GenerationError> {
        if let Some(mut pending) = self.draft_ahead.take() {
            pending
                .state
                .wait_idle()
                .map_err(|e| GenerationError::Device(format!("draft_ahead settle failed: {e}")))?;
        }
        Ok(())
    }

    fn ensure_batch_scratch(
        &mut self,
        device: &metal::nn::Device,
        lanes: usize,
    ) -> Result<&mut DrafterBatchScratch, GenerationError> {
        let need = lanes.max(1);
        if self.batch_scratch.is_none() || self.batch_max_lanes < need {
            self.invalidate_draft_ahead()?;
            let mut bs = self.drafter.new_batch_scratch(device, need).map_err(|e| {
                GenerationError::Device(format!("dflash2 batch scratch failed: {e}"))
            })?;
            let geom = self.drafter.geometry();
            let sel = self.drafter.selector_geometry();
            bs.ensure_draft_ahead_capacity(device, &geom, sel, need, DRAFT_AHEAD_MAX_WIDTH)
                .map_err(|e| {
                    GenerationError::Device(format!("dflash2 draft_ahead cap failed: {e}"))
                })?;
            self.batch_scratch = Some(bs);
            self.batch_max_lanes = need;
        }
        Ok(self.batch_scratch.as_mut().expect("allocated above"))
    }

    /// Commit `rows` captured rows from `self.capture` into `drafter_ctx` at `rotary_base`.
    fn commit_captured(
        &self,
        model: &MuseGlimmerModel,
        drafter_ctx: &mut DrafterContext,
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
    ) -> Result<(), GenerationError> {
        if rows == 0 {
            return Ok(());
        }
        self.drafter
            .commit_captured_slots_batched(
                model.device(),
                drafter_ctx,
                self.capture.target_layer_ids(),
                self.capture.hidden_size(),
                self.capture.max_rows(),
                self.capture.slots(),
                slot_row_offset,
                rows,
                rotary_base,
            )
            .map_err(|err| GenerationError::Device(format!("dflash2 capture commit failed: {err}")))
    }

    /// Measure startup target step latencies at tile boundaries (`M in {2, 8, 16}`)
    /// to anchor [`VerifyBudget`]'s [`spec::verify_budget::MeasuredStepCurve`] with
    /// real hardware timings rather than uncalibrated priors.
    fn seed_startup_step_curve(&mut self, model: &MuseGlimmerModel) {
        let Ok(mut probe_session) = model.new_session() else {
            return;
        };
        let vocab = model.config().text_config.vocab_size;
        let anchor = (1usize % vocab.max(1)) as u32;
        if model
            .forward_chunk(&mut probe_session, &[anchor], None, LogitMode::None, None)
            .is_err()
        {
            return;
        }
        let max_w = (self.max_proposals + 1).min(16);
        let probe_widths: Vec<usize> = [2usize, 8, 16]
            .into_iter()
            .filter(|&w| w <= max_w)
            .collect();
        if probe_widths.len() < 2 {
            return;
        }
        let mut samples = Vec::with_capacity(probe_widths.len());
        for w in probe_widths {
            let toks: Vec<u32> = (0..w).map(|i| ((i + 1) % vocab.max(1)) as u32).collect();
            let depths: Vec<u32> = (0..w as u32).collect();
            let masks: Vec<u32> = (0..w as u32).map(|i| (1u32 << (i + 1)) - 1).collect();
            let _ = probe_session.truncate_to(1);
            let t0 = Instant::now();
            if model
                .forward_tree_with(
                    &mut probe_session,
                    &toks,
                    &depths,
                    &masks,
                    Some(&self.capture),
                    |_enc, _logits| Ok(()),
                )
                .is_ok()
            {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                if ms.is_finite() && ms > 0.0 {
                    samples.push((w, ms));
                }
            }
        }
        if samples.len() >= 2 {
            self.verify_budget.seed_hardware_step_costs(1, &samples);
        }
    }
}

/// Prune any drafted node whose token is in `banned` (along with its descendants)
/// from a [`DraftTree`], preserving root `0` and canonical topological indices.
fn prune_banned_draft_tree(tree: &DraftTree, banned: &BTreeSet<u32>) -> (DraftTree, Vec<usize>) {
    if banned.is_empty() || tree.width() <= 1 {
        return (tree.clone(), (0..tree.width()).collect());
    }
    let w = tree.width();
    let mut alive = vec![false; w];
    alive[0] = true;
    for r in 1..w {
        let p = tree.parent[r] as usize;
        if alive[p] && !banned.contains(&tree.tokens[r]) {
            alive[r] = true;
        }
    }
    if alive.iter().all(|&a| a) {
        return (tree.clone(), (0..w).collect());
    }
    let mut old_to_new = vec![usize::MAX; w];
    let mut new_to_old = Vec::new();
    let mut tokens = Vec::new();
    let mut parent = Vec::new();
    let mut depths = Vec::new();
    for r in 0..w {
        if !alive[r] {
            continue;
        }
        let new_idx = tokens.len();
        old_to_new[r] = new_idx;
        new_to_old.push(r);
        tokens.push(tree.tokens[r]);
        if r == 0 {
            parent.push(-1);
            depths.push(0);
        } else {
            let np = old_to_new[tree.parent[r] as usize];
            parent.push(np as i32);
            depths.push(depths[np] + 1);
        }
    }
    let mut children = vec![Vec::new(); tokens.len()];
    for (r, &p) in parent.iter().enumerate().skip(1) {
        children[p as usize].push(r);
    }
    (
        DraftTree {
            tokens,
            parent,
            depths,
            children,
        },
        new_to_old,
    )
}

/// Prune any drafted node whose token is in `banned` (along with its descendants)
/// from a [`SampledDraftTree`], preserving exact `cand_ids`/`cand_probs` for surviving
/// sibling children so lossless SpecInfer rejection stays exact.
fn prune_banned_sampled_tree(
    sampled: &SampledDraftTree,
    banned: &BTreeSet<u32>,
) -> SampledDraftTree {
    if banned.is_empty() || sampled.width() <= 1 {
        return sampled.clone();
    }
    let w = sampled.width();
    let mut alive = vec![false; w];
    alive[0] = true;
    for r in 1..w {
        let p = sampled.tree.parent[r] as usize;
        if alive[p] && !banned.contains(&sampled.tree.tokens[r]) {
            alive[r] = true;
        }
    }
    if alive.iter().all(|&a| a) {
        return sampled.clone();
    }
    let mut old_to_new = vec![usize::MAX; w];
    let mut tokens = Vec::new();
    let mut parent = Vec::new();
    let mut depths = Vec::new();
    for r in 0..w {
        if !alive[r] {
            continue;
        }
        let new_idx = tokens.len();
        old_to_new[r] = new_idx;
        tokens.push(sampled.tree.tokens[r]);
        if r == 0 {
            parent.push(-1);
            depths.push(0);
        } else {
            let np = old_to_new[sampled.tree.parent[r] as usize];
            parent.push(np as i32);
            depths.push(depths[np] + 1);
        }
    }
    let new_w = tokens.len();
    let mut children = vec![Vec::new(); new_w];
    for (r, &p) in parent.iter().enumerate().skip(1) {
        children[p as usize].push(r);
    }
    let mut nodes = Vec::with_capacity(new_w);
    for (old_r, &new_r) in old_to_new.iter().enumerate() {
        if new_r == usize::MAX {
            continue;
        }
        let orig = &sampled.nodes[old_r];
        let kept_children: Vec<dflash2::SampledTreeChild> = orig
            .children
            .iter()
            .filter_map(|c| {
                let mapped = old_to_new[c.child_row];
                (mapped != usize::MAX).then(|| dflash2::SampledTreeChild {
                    child_row: mapped,
                    cand_slot: c.cand_slot,
                    cand_probs: c.cand_probs.clone(),
                })
            })
            .collect();
        if kept_children.is_empty() {
            nodes.push(dflash2::SampledTreeNode::default());
        } else {
            nodes.push(dflash2::SampledTreeNode {
                cand_ids: orig.cand_ids.clone(),
                children: kept_children,
            });
        }
    }
    SampledDraftTree {
        tree: DraftTree {
            tokens,
            parent,
            depths,
            children,
        },
        nodes,
        lookup_feedback: sampled.lookup_feedback.clone(),
    }
}

/// Convert a [`SampledDraftTree`] into `sampling::SpecTreeNode` + per-row RNG steps
/// (`step_base + depth[r]`) for GPU lossless SpecInfer rejection.
fn sampled_tree_to_spec_nodes(
    sampled: &SampledDraftTree,
    step_base: u64,
) -> (Vec<SpecTreeNode>, Vec<u64>) {
    let w = sampled.width();
    let mut nodes = Vec::with_capacity(w);
    let mut steps = Vec::with_capacity(w);
    for r in 0..w {
        let sn = &sampled.nodes[r];
        let children = sn
            .children
            .iter()
            .map(|c| SpecTreeChild {
                child_row: c.child_row,
                cand_slot: c.cand_slot,
                cand_probs: c.cand_probs.clone(),
            })
            .collect();
        nodes.push(SpecTreeNode {
            cand_ids: sn.cand_ids.clone(),
            children,
        });
        steps.push(step_base + u64::from(sampled.tree.depths[r]));
    }
    (nodes, steps)
}

/// Walk greedy GPU argmax draws along `tree`, returning `(accepted_rows, emitted_tokens)`.
///
/// `accepted_rows` starts at `0` (`anchor`) and records every verified tree row whose
/// KV/capture entry is retained (`accepted_rows.len() == emitted_tokens.len()`, because
/// the final bonus token stays pending for the next round!).
fn walk_greedy_tree(
    tree: &DraftTree,
    drawn: &[u32],
    eos_ids: &[u32],
    ignore_eos: bool,
) -> (Vec<u32>, Vec<u32>) {
    let mut accepted_rows = vec![0u32];
    let mut emitted = Vec::new();
    let mut cur = 0usize;
    while cur < drawn.len() {
        let target_tok = drawn[cur];
        emitted.push(target_tok);
        if !ignore_eos && eos_ids.contains(&target_tok) {
            break;
        }
        if let Some(&child_row) = tree.children[cur]
            .iter()
            .find(|&&c| tree.tokens[c] == target_tok)
        {
            accepted_rows.push(child_row as u32);
            cur = child_row;
        } else {
            break;
        }
    }
    // `emitted` has `1 + accepted_drafts` tokens; `accepted_rows` has `1 + accepted_drafts` rows.
    (accepted_rows, emitted)
}

/// Walk stochastic GPU SpecInfer rejection outcomes along `sampled.tree`,
/// returning `(accepted_rows, emitted_tokens)`.
fn walk_stochastic_tree(
    sampled: &SampledDraftTree,
    outcomes: &[SpecTreeNodeOutcome],
    eos_ids: &[u32],
    ignore_eos: bool,
) -> Result<(Vec<u32>, Vec<u32>), GenerationError> {
    let mut accepted_rows = vec![0u32];
    let mut emitted = Vec::new();
    let mut cur = 0usize;
    loop {
        let outcome = outcomes.get(cur).ok_or_else(|| {
            GenerationError::Device("missing GPU spec tree reject outcome".to_string())
        })?;
        match *outcome {
            SpecTreeNodeOutcome::AcceptedChild(child_row) => {
                let tok = sampled.tree.tokens[child_row];
                emitted.push(tok);
                if !ignore_eos && eos_ids.contains(&tok) {
                    break;
                }
                accepted_rows.push(child_row as u32);
                cur = child_row;
            }
            SpecTreeNodeOutcome::RejectedBonus(tok) => {
                emitted.push(tok);
                break;
            }
            SpecTreeNodeOutcome::NoCandidates => {
                return Err(GenerationError::NoCandidates);
            }
        }
    }
    Ok((accepted_rows, emitted))
}

/// Attempt to load and admit a DFlash-2 drafter beside `model`.
///
/// Enforces [`MemoryGate`] (`target + 13G paged KV + 39L SWA rings + drafter +
/// 2 GiB headroom`, overridable by `GENIE_SPEC_FORCE=1`), opts into
/// `Drafter::drop_row_major_q4_for_mxu()` on Apple10 (`-1.26 GiB` UMA), and
/// probes hardware `spec_max_lanes` via `Device::probe_spec_roofline()`.
fn try_open_muse_glimmer_speculator(
    model: &MuseGlimmerModel,
    spec_cfg: &SpeculativeConfig,
    max_concurrency: usize,
    max_proposals_override: Option<usize>,
    preopened_drafter: Option<Drafter>,
) -> Result<(Option<MuseGlimmerSpeculator>, SpeculativeSummary), EngineError> {
    let mut drafter = match preopened_drafter {
        Some(d) => d,
        None => match Drafter::open(&spec_cfg.drafter) {
            Ok(d) => d,
            Err(err) if spec_cfg.fail_open => {
                let reason = format!(
                    "fail-open (cannot open DFlash-2 drafter '{}': {err})",
                    spec_cfg.drafter.display()
                );
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = MODEL_TYPE,
                    "drafter skipped: {reason}"
                );
                return Ok((None, SpeculativeSummary::Off { reason }));
            }
            Err(err) => {
                return Err(EngineError::Model(format!(
                    "cannot open DFlash-2 drafter '{}': {err}",
                    spec_cfg.drafter.display()
                )));
            }
        },
    };
    let dcfg = drafter.config().clone();
    let tc = &model.config().text_config;

    if let Err(err) =
        drafter.validate_against_target(tc.num_hidden_layers, tc.hidden_size, tc.vocab_size)
    {
        let reason = format!("incompatible DFlash-2 drafter for muse_glimmer: {err}");
        if spec_cfg.fail_open {
            metal::log_warn!(
                metal::log::LogDomain::Speculative,
                model = MODEL_TYPE,
                "drafter skipped: {reason}"
            );
            return Ok((None, SpeculativeSummary::Off { reason }));
        }
        return Err(EngineError::Model(reason));
    }

    let planned_drafter = drafter
        .planned_resident_bytes()
        .map_err(|err| EngineError::Model(err.to_string()))?;
    if let Some(budget) = spec_cfg.memory_budget_bytes {
        if planned_drafter > budget {
            let reason =
                format!("drafter needs {planned_drafter} bytes > configured budget {budget} bytes");
            if spec_cfg.fail_open {
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = MODEL_TYPE,
                    "disabling DFlash-2 speculative drafter ({reason})"
                );
                return Ok((None, SpeculativeSummary::Off { reason }));
            }
            return Err(EngineError::Model(format!(
                "DFlash-2 drafter exceeds configured budget: {reason}"
            )));
        }
    }

    let capture_rows = model
        .options()
        .max_batch_tokens
        .max(dcfg.verify_rows())
        .max(64);
    let capture_bytes = (dcfg.target_layer_ids.len() as u64)
        .saturating_mul(capture_rows as u64)
        .saturating_mul(tc.hidden_size as u64)
        .saturating_mul(std::mem::size_of::<f32>() as u64);

    let target_bytes = (model.text_weight_bytes() as u64).saturating_add(
        model
            .vision_tower()
            .map_or(0u64, |tower| tower.gpu_bytes() as u64),
    );
    let global_kv_bytes = model.kv_pool().total_bytes();
    let swa_ring_cap = tc.sliding_window + model.options().max_batch_tokens;
    let swa_bytes_all_lanes = (tc.local_layer_count() as u64)
        .saturating_mul(swa_ring_cap as u64)
        .saturating_mul(tc.kv_dim() as u64)
        .saturating_mul(2)
        .saturating_mul(model.options().swa_dtype.elem_bytes() as u64)
        .saturating_mul(max_concurrency.max(1) as u64);

    let gate_bytes = GateBytes {
        drafter: (planned_drafter as u64).saturating_add(capture_bytes),
        target: target_bytes,
        kv_cache: global_kv_bytes.saturating_add(swa_bytes_all_lanes),
    };
    let dev_report = DeviceReport {
        max_working_set_bytes: model.device().recommended_max_working_set_bytes(),
    };
    let forced = spec::gate::forced_by_environment();
    let decision = MemoryGate::new().evaluate(&gate_bytes, &dev_report, forced);
    if !decision.admitted {
        let reason = format!(
            "insufficient UMA headroom ({:.2} GiB required incl. {:.2} GiB headroom > {:.2} GiB working set; set GENIE_SPEC_FORCE=1 to override)",
            decision.required as f64 / (1024.0 * 1024.0 * 1024.0),
            decision.headroom_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            decision.available as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        if !spec_cfg.fail_open {
            return Err(EngineError::Device(format!(
                "DFlash-2 speculative drafter refused by memory gate: {reason}"
            )));
        }
        eprintln!(
            "genie: warning: muse_glimmer: disabling DFlash-2 speculative drafter — {reason}"
        );
        metal::log_warn!(
            metal::log::LogDomain::Engine,
            model = MODEL_TYPE,
            "disabling DFlash-2 speculative drafter: {reason}"
        );
        return Ok((None, SpeculativeSummary::Off { reason }));
    }

    if let Err(err) = drafter.upload(model.device()) {
        if spec_cfg.fail_open {
            let reason = format!("DFlash-2 upload failed ({err})");
            metal::log_warn!(
                metal::log::LogDomain::Speculative,
                model = MODEL_TYPE,
                "drafter skipped: {reason}"
            );
            return Ok((None, SpeculativeSummary::Off { reason }));
        }
        return Err(EngineError::Device(format!(
            "DFlash-2 upload failed: {err}"
        )));
    }
    if model.device().supports_w4a8_mxu() {
        let _freed = drafter.drop_row_major_q4_for_mxu();
    }

    let probed_default = match model.device().probe_spec_roofline() {
        Ok(profile) => profile.recommended_spec_max_lanes,
        Err(_) => {
            if model.device().supports_w4a8_mxu() {
                8
            } else {
                2
            }
        }
    };
    let spec_max_lanes = crate::speculative::spec_max_lanes_with_default(probed_default);

    let scratch = drafter
        .new_scratch(model.device())
        .map_err(|err| EngineError::Device(format!("DFlash-2 scratch alloc failed: {err}")))?;
    let capture = model
        .new_capture_plan(&dcfg.target_layer_ids, capture_rows)
        .map_err(|err| EngineError::Device(format!("DFlash-2 capture alloc failed: {err}")))?;

    let max_prop_cap = dcfg.max_proposals().clamp(1, 15);
    let explicit_max_proposals = max_proposals_override.or(spec_cfg.max_proposals);
    let max_proposals = explicit_max_proposals.map_or(max_prop_cap, |m| m.clamp(1, max_prop_cap));

    let per_row_slope = if model.device().supports_w4a8_mxu() {
        0.008
    } else {
        0.025
    };
    let verify_budget = VerifyBudget::new(VerifyBudgetConfig {
        max_lanes: spec_max_lanes.clamp(1, crate::GROUP_LIMIT),
        max_lane_proposals: max_proposals,
        max_total_rows: 64,
        draft_overhead_ratio: 0.14,
        min_node_probability: 0.06,
        regime: VerifyCostRegime::Dense { per_row_slope },
    });

    let max_da_lanes = spec_max_lanes.clamp(1, DRAFT_AHEAD_MAX_LANES);
    let da_verify_tokens = model
        .device()
        .buffer(max_da_lanes * DRAFT_SELECT_MAX_WIDTH * std::mem::size_of::<u32>())
        .map_err(|e| EngineError::Device(e.to_string()))?;
    let da_verify_parent = model
        .device()
        .buffer(max_da_lanes * DRAFT_SELECT_MAX_WIDTH * std::mem::size_of::<u32>())
        .map_err(|e| EngineError::Device(e.to_string()))?;
    let da_verify_width = model
        .device()
        .buffer(max_da_lanes * std::mem::size_of::<u32>())
        .map_err(|e| EngineError::Device(e.to_string()))?;

    let ids_str = dcfg
        .target_layer_ids
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let drafter_label = if dcfg.quant.is_unquantized() {
        "dflash2-bf16"
    } else {
        "dflash2-fp8"
    };
    let drafter_tag = format!(
        "{drafter_label}:L{}:B{}:W{}:T[{ids_str}]",
        dcfg.num_hidden_layers, dcfg.block_size, dcfg.sliding_window
    );

    let summary = SpeculativeSummary::Dflash2 {
        drafter: drafter_label.to_string(),
        spec_max_lanes,
    };

    let mut speculator = MuseGlimmerSpeculator {
        drafter,
        scratch,
        batch_scratch: None,
        batch_max_lanes: 0,
        capture,
        max_proposals,
        explicit_max_proposals,
        drafter_tag,
        mask_token_id: dcfg.mask_token_id,
        spec_max_lanes,
        calibration_tracker: CalibrationTracker::new(),
        sampled_calibration: AcceptanceCalibration::default(),
        lookup_acceptance: LookupAcceptance::new(),
        verify_budget,
        draft_ahead: None,
        da_verify_tokens,
        da_verify_parent,
        da_verify_width,
    };
    speculator.seed_startup_step_curve(model);

    Ok((Some(speculator), summary))
}

// ---------------------------------------------------------------------------
// Prompt Rendering, Multimodal Preprocessing & Streaming UTF-8 / Stop Filter
// ---------------------------------------------------------------------------

struct RenderedPrompt {
    tokens: Vec<u32>,
    is_chat: bool,
    vision_positions: Vec<usize>,
    vision_embeddings: Vec<f32>,
    turn_boundaries: Vec<usize>,
}

fn convert_engine_tools_to_json(tools: &[crate::request::Tool]) -> Vec<JsonValue> {
    tools
        .iter()
        .map(|tool| {
            let mut fn_obj = serde_json::Map::new();
            fn_obj.insert("name".to_string(), JsonValue::String(tool.name.clone()));
            if let Some(desc) = &tool.description {
                fn_obj.insert("description".to_string(), JsonValue::String(desc.clone()));
            }
            if let Some(params) = &tool.parameters {
                fn_obj.insert("parameters".to_string(), params.clone());
            }
            json!({
                "type": "function",
                "function": JsonValue::Object(fn_obj),
            })
        })
        .collect()
}

fn convert_role(role: Role) -> ChatRole {
    match role {
        Role::System => ChatRole::System,
        Role::User => ChatRole::User,
        Role::Assistant => ChatRole::Assistant,
        Role::Tool => ChatRole::Tool,
    }
}

fn normalize_rgb_to_chw(
    rgb: &[u8],
    width: usize,
    height: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let hw = width * height;
    let mut chw = vec![0.0f32; 3 * hw];
    for i in 0..hw {
        let base = i * 3;
        chw[i] = (f32::from(rgb[base]) / 255.0 - mean[0]) / std[0];
        chw[hw + i] = (f32::from(rgb[base + 1]) / 255.0 - mean[1]) / std[1];
        chw[2 * hw + i] = (f32::from(rgb[base + 2]) / 255.0 - mean[2]) / std[2];
    }
    chw
}

/// Collect turn-boundary token offsets (`<|eot|>` positions) inside a tokenized
/// chat prompt so the split-KV prefix cache snapshots SWA rings at exact turn
/// boundaries in addition to periodic strides.
fn find_turn_boundaries(tokens: &[u32], eot_id: Option<u32>, page_size: usize) -> Vec<usize> {
    let Some(eot) = eot_id else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, &tok) in tokens.iter().enumerate() {
        if tok == eot {
            let boundary = idx + 1;
            if boundary >= page_size && boundary < tokens.len() {
                out.push(boundary);
            }
        }
    }
    out
}

/// Compute checkpoint positions (turn boundaries + periodic SWA strides +
/// deepest page-aligned ColdTier boundary) along a prompt so prefix hits at
/// arbitrary branch points (including > 2048 tokens older than the prompt end)
/// can restore the closest SWA snapshot cleanly.
fn plan_snapshot_checkpoints(
    prompt_len: usize,
    cached_prefix_len: usize,
    sliding_window: usize,
    page_size: usize,
    turn_boundaries: &[usize],
) -> Vec<(usize, bool)> {
    if prompt_len < 2 {
        return Vec::new();
    }
    let page = page_size.max(1);
    let max_pos = prompt_len - 1;
    let mut points: Vec<(usize, bool)> = Vec::new();

    // 1. Exact turn boundaries (kept for hot RAM multi-turn reuse).
    for &b in turn_boundaries {
        if b > cached_prefix_len && b <= max_pos {
            points.push((b, true));
        }
    }

    // 2. Periodic SWA-window strides (page_size-aligned for both hot RadixCache
    //    and SSD ColdTier), automatically widening stride only when the prompt
    //    exceeds MAX_PERIODIC_SWA_SNAPSHOTS windows so snapshots span the entire prompt.
    let base_stride = sliding_window.max(page).div_ceil(page) * page;
    let span = max_pos.saturating_sub(cached_prefix_len);
    let stride = if span / base_stride > MAX_PERIODIC_SWA_SNAPSHOTS {
        span.div_ceil(MAX_PERIODIC_SWA_SNAPSHOTS).div_ceil(page) * page
    } else {
        base_stride
    };
    let mut pos = (cached_prefix_len / stride + 1) * stride;
    while pos <= max_pos {
        if !points.iter().any(|(p, _)| *p == pos) {
            points.push((pos, false));
        }
        pos = pos.saturating_add(stride);
    }

    // 3. Always include the deepest page-aligned boundary <= max_pos so
    //    ColdTier receives the longest eligible prefix even when prompt_len
    //    is not a multiple of page_size.
    let deepest_page_aligned = (max_pos / page) * page;
    if deepest_page_aligned > cached_prefix_len
        && !points.iter().any(|(p, _)| *p == deepest_page_aligned)
    {
        points.push((deepest_page_aligned, false));
    }

    points.sort_by_key(|(p, _)| *p);
    points
}

struct StreamingTextEmitter {
    pending_utf8: Vec<u8>,
    holdback_text: String,
    stop_strings: Vec<String>,
    max_stop_bytes: usize,
}

impl StreamingTextEmitter {
    fn new(stop_strings: Vec<String>) -> Self {
        let max_stop_bytes = stop_strings.iter().map(String::len).max().unwrap_or(0);
        Self {
            pending_utf8: Vec::new(),
            holdback_text: String::new(),
            stop_strings,
            max_stop_bytes,
        }
    }

    /// Push newly decoded token bytes, returning `(safe_text_to_emit, hit_stop)`.
    fn push_bytes(&mut self, bytes: &[u8]) -> (String, Option<String>) {
        self.pending_utf8.extend_from_slice(bytes);
        let decoded = drain_complete_utf8(&mut self.pending_utf8);
        if decoded.is_empty() {
            return (String::new(), None);
        }
        if self.stop_strings.is_empty() {
            return (decoded, None);
        }
        self.holdback_text.push_str(&decoded);

        // Check earliest complete stop match.
        let mut earliest: Option<(usize, String)> = None;
        for stop in &self.stop_strings {
            if stop.is_empty() {
                continue;
            }
            if let Some(pos) = self.holdback_text.find(stop.as_str()) {
                match &earliest {
                    None => earliest = Some((pos, stop.clone())),
                    Some((prev_pos, _)) if pos < *prev_pos => {
                        earliest = Some((pos, stop.clone()));
                    }
                    _ => {}
                }
            }
        }
        if let Some((pos, matched)) = earliest {
            let emit = self.holdback_text[..pos].to_string();
            self.holdback_text.clear();
            return (emit, Some(matched));
        }

        // Hold back at most `max_stop_bytes - 1` bytes on a valid UTF-8 boundary.
        let keep_bytes = self.max_stop_bytes.saturating_sub(1);
        if self.holdback_text.len() > keep_bytes {
            let mut cut = self.holdback_text.len() - keep_bytes;
            while cut > 0 && !self.holdback_text.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut > 0 {
                let emit = self.holdback_text[..cut].to_string();
                self.holdback_text.drain(..cut);
                return (emit, None);
            }
        }
        (String::new(), None)
    }

    fn flush_remaining(&mut self) -> String {
        let mut out = std::mem::take(&mut self.holdback_text);
        if !self.pending_utf8.is_empty() {
            let tail = std::mem::take(&mut self.pending_utf8);
            out.push_str(&String::from_utf8_lossy(&tail));
        }
        out
    }
}

fn drain_complete_utf8(pending: &mut Vec<u8>) -> String {
    match std::str::from_utf8(pending) {
        Ok(text) => {
            let out = text.to_string();
            pending.clear();
            out
        }
        Err(err) => {
            let valid = err.valid_up_to();
            let mut out = String::new();
            if valid > 0 {
                out.push_str(
                    std::str::from_utf8(&pending[..valid])
                        .expect("valid_up_to guarantees UTF-8 prefix"),
                );
                pending.drain(..valid);
            }
            if err.error_len().is_some() {
                let rest = std::mem::take(pending);
                out.push_str(&String::from_utf8_lossy(&rest));
            }
            out
        }
    }
}

// ---------------------------------------------------------------------------
// Active Prefill & Decode Lane State
// ---------------------------------------------------------------------------

struct PrefillLane {
    job: Job,
    session: Option<MuseGlimmerSession>,
    drafter_ctx: Option<DrafterContext>,
    prompt_tokens: Vec<u32>,
    vision_positions: Vec<usize>,
    vision_embeddings: Vec<f32>,
    cursor: usize,
    cached_prefix_len: usize,
    snapshot_plan: Vec<(usize, bool)>,
    next_snapshot_idx: usize,
    sampling: SamplingParams,
    banned: BTreeSet<u32>,
    seed: u64,
    max_tokens: usize,
    ignore_eos: bool,
    stop_strings: Vec<String>,
    thinking_budget: Option<ThinkingBudgetState>,
    can_cache_prefix: bool,
}

struct DecodeLane {
    lane_id: u64,
    job: Job,
    session: MuseGlimmerSession,
    drafter_ctx: Option<DrafterContext>,
    pending_commit: Option<PendingCommitSpec>,
    prompt_tokens: Vec<u32>,
    generated_tokens: Vec<u32>,
    cached_prefix_len: usize,
    pending_token: u32,
    counts: Vec<u32>,
    history_ring: VecDeque<u32>,
    gpu_sampler: sampling::Sampler,
    lookup_index: AsyncLookupIndex,
    sampling: SamplingParams,
    banned: BTreeSet<u32>,
    seed: u64,
    step: u64,
    max_tokens: usize,
    ignore_eos: bool,
    emitter: StreamingTextEmitter,
    thinking_budget: Option<ThinkingBudgetState>,
}

fn outcome_with_cached(
    finish_reason: FinishReason,
    prompt_tokens: usize,
    generated_tokens: usize,
    stop_string: Option<String>,
    cached_tokens: usize,
) -> Outcome {
    let mut out = Outcome::new(finish_reason, prompt_tokens, generated_tokens, stop_string);
    out.cached_tokens = cached_tokens;
    out
}

impl DecodeLane {
    fn record_history_token(&mut self, token: u32) {
        self.gpu_sampler.push_history(token);
        self.lookup_index.push_token(token);
        let limit = self.sampling.suffix_repetition_length;
        if limit == 0 {
            return;
        }
        let idx = token as usize;
        if idx < self.counts.len() {
            self.counts[idx] = self.counts[idx].saturating_add(1);
        }
        if limit != SUFFIX_REPETITION_ALL {
            self.history_ring.push_back(token);
            while self.history_ring.len() > limit {
                if let Some(evicted) = self.history_ring.pop_front() {
                    let eidx = evicted as usize;
                    if eidx < self.counts.len() {
                        self.counts[eidx] = self.counts[eidx].saturating_sub(1);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MuseGlimmerResident
// ---------------------------------------------------------------------------

pub(crate) struct MuseGlimmerResident {
    model: MuseGlimmerModel,
    tokenizer: MuseGlimmerTokenizer,
    chat_template: MuseGlimmerChatTemplate,
    info: EngineInfo,
    startup_overrides: SamplingOverrides,
    model_defaults: SamplingOverrides,
    eos_token_ids: Vec<u32>,
    mask_eos_on_ignore_eos: bool,
    max_images: usize,
    max_concurrency: usize,
    next_lane_id: u64,
    thinking_boundary: Option<ThinkingBoundary>,
    prefix_cache: Mutex<MuseGlimmerPrefixCache>,
    speculator: Option<MuseGlimmerSpeculator>,
    memory_guard: MemoryGuard,
    prefill_tracker: PrefillLatencyTracker,
    time_debt: TimeDebtController,
    #[cfg(test)]
    decode_forwards_count: usize,
}

impl Drop for MuseGlimmerResident {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.prefix_cache.lock() {
            guard.shutdown_cold();
        }
    }
}

pub(crate) fn load_muse_glimmer_with_pressure_and_options(
    directory: &Path,
    config: &EngineConfig,
    explicit_cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    open_options: EngineOpenOptions,
) -> Result<Box<dyn Resident>, EngineError> {
    let resident =
        MuseGlimmerResident::open(directory, config, explicit_cold, pressure, open_options)?;
    Ok(Box::new(resident))
}

impl MuseGlimmerResident {
    fn open(
        directory: &Path,
        engine_config: &EngineConfig,
        explicit_cold: Option<ColdCacheConfig>,
        pressure: Arc<dyn MemoryPressureSource>,
        open_options: EngineOpenOptions,
    ) -> Result<Self, EngineError> {
        let is_gguf = !muse_glimmer::is_muse_glimmer_directory(directory)
            && is_muse_glimmer_gguf_path_or_dir(directory);

        let (mut cfg, tokenizer_auto_path, gguf_vocab_formats) = if is_gguf {
            let gguf_weights = MuseGlimmerGgufWeights::open(directory)
                .map_err(|err| EngineError::Model(err.to_string()))?;
            let cfg = gguf_weights.config().clone();
            let auto_path = gguf_weights
                .shards()
                .primary()
                .path
                .clone()
                .unwrap_or_else(|| directory.to_path_buf());
            let vdesc = gguf_weights.vocabulary_descriptor();
            let embed_fmt = match vdesc.embed_tokens.dtype {
                MuseGlimmerGgufVocabDtype::Ggml(fmt) => Some(fmt),
                MuseGlimmerGgufVocabDtype::F32
                | MuseGlimmerGgufVocabDtype::F16
                | MuseGlimmerGgufVocabDtype::Bf16 => None,
            };
            let head_desc = vdesc.lm_head.as_ref().unwrap_or(&vdesc.embed_tokens);
            let head_fmt = match head_desc.dtype {
                MuseGlimmerGgufVocabDtype::Ggml(fmt) => Some(fmt),
                MuseGlimmerGgufVocabDtype::F32
                | MuseGlimmerGgufVocabDtype::F16
                | MuseGlimmerGgufVocabDtype::Bf16 => None,
            };
            (cfg, auto_path, Some((embed_fmt, head_fmt)))
        } else {
            let cfg = MuseGlimmerConfig::from_dir(directory)
                .map_err(|err| EngineError::Model(err.to_string()))?;
            (cfg, directory.to_path_buf(), None)
        };
        let tc = &cfg.text_config;

        // Union EOS ids from text_config + generation_config (never `<|eom|>` 200007).
        let mut eos_token_ids = tc.eos_token_ids.clone();
        eos_token_ids.extend(cfg.generation_config.resolved_eos_token_ids());
        eos_token_ids.sort_unstable();
        eos_token_ids.dedup();
        eos_token_ids.retain(|&id| id != EOM_TOKEN_ID);
        if eos_token_ids.is_empty() {
            eos_token_ids = muse_glimmer::DEFAULT_EOS_TOKEN_IDS.to_vec();
        }

        let tokenizer = MuseGlimmerTokenizer::from_auto_path(&tokenizer_auto_path)
            .and_then(|tok| tok.with_eos_token_ids(eos_token_ids.clone()))
            .map_err(|err| EngineError::Model(err.to_string()))?;
        let chat_template = MuseGlimmerChatTemplate::from_auto_path(&tokenizer_auto_path)
            .map_err(|err| EngineError::Model(err.to_string()))?;

        // Build extra kernels list: sampling kernels + DFlash-2 kernels (when speculative enabled).
        let mut spec_cfg = if open_options.disable_speculative {
            None
        } else {
            engine_config.speculative.as_ref()
        };
        let mut extra_kernels: Vec<&'static str> = Vec::new();
        for &k in sampling::KERNELS
            .iter()
            .chain(sampling::ARGMAX_KERNELS.iter())
        {
            if !extra_kernels.contains(&k) {
                extra_kernels.push(k);
            }
        }

        let mut preopened_drafter: Option<Drafter> = None;
        let mut precheck_spec_off_reason: Option<String> = None;
        if let Some(sc) = spec_cfg {
            let checked = Drafter::open(&sc.drafter)
                .map_err(|err| {
                    format!(
                        "cannot open DFlash-2 drafter '{}': {err}",
                        sc.drafter.display()
                    )
                })
                .and_then(|d| {
                    d.validate_against_target(tc.num_hidden_layers, tc.hidden_size, tc.vocab_size)
                        .map(|()| d)
                        .map_err(|err| {
                            format!("incompatible DFlash-2 drafter for muse_glimmer: {err}")
                        })
                });
            match checked {
                Ok(d) => {
                    if let Some((embed_fmt, head_fmt)) = gguf_vocab_formats {
                        let probe_tier = Device::open(&[])
                            .map(|dev| HardwareTier::from_device(&dev))
                            .unwrap_or(HardwareTier::TensorOps);
                        for &k in required_dflash2_kernels(embed_fmt, head_fmt, probe_tier)
                            .iter()
                            .chain(DRAFT_SELECT_TREE_KERNELS.iter())
                            .chain(
                                [
                                    DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL,
                                    DRAFT_ATTENTION_SPLIT_REDUCE_HD128_KERNEL,
                                ]
                                .iter(),
                            )
                        {
                            if !extra_kernels.contains(&k) {
                                extra_kernels.push(k);
                            }
                        }
                    } else {
                        for &k in STANDALONE_DRAFTER_KERNELS
                            .iter()
                            .chain(DRAFT_SELECT_TREE_KERNELS.iter())
                            .chain(
                                [
                                    DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL,
                                    DRAFT_ATTENTION_SPLIT_REDUCE_HD128_KERNEL,
                                ]
                                .iter(),
                            )
                        {
                            if !extra_kernels.contains(&k) {
                                extra_kernels.push(k);
                            }
                        }
                    }
                    preopened_drafter = Some(d);
                }
                Err(reason) if sc.fail_open => {
                    metal::log_warn!(
                        metal::log::LogDomain::Speculative,
                        model = MODEL_TYPE,
                        "drafter skipped: {reason}"
                    );
                    precheck_spec_off_reason = Some(format!("fail-open ({reason})"));
                    spec_cfg = None;
                }
                Err(reason) => return Err(EngineError::Model(reason)),
            }
        }

        let context = engine_config.context.min(tc.max_position_embeddings).max(1);
        let max_batch_tokens = DEFAULT_MAX_BATCH_TOKENS.min(context).max(16);
        let page_size = engine_config
            .prefix_cache
            .as_ref()
            .map_or(DEFAULT_KV_PAGE_SIZE, |p| p.page_size.max(1));

        // Size global KvPagePool for concurrent active lanes + hot prefix-cache pages
        // (honoring explicit `--kv-pool-bytes` when configured; clamped to UMA headroom in model).
        let max_concurrency = engine_config.max_concurrency.clamp(1, crate::GROUP_LIMIT);
        let swa_dtype = SwaRingDtype::Bf16;
        let swa_ring_capacity = tc.sliding_window + max_batch_tokens;
        let preopened_drafter_geom = preopened_drafter.as_ref().map(Drafter::geometry);
        let global_layout = metal::kv_pool::KvPoolLayout::new(
            engine_config.kv_format,
            tc.global_layer_count(),
            page_size,
            tc.num_key_value_heads,
            tc.head_dim,
        )
        .map_err(|err| EngineError::Model(err.to_string()))?;
        let slot_bytes = global_layout.slot_bytes().max(1);
        let kv_pool_pages = if let Some(pool_bytes) = engine_config.kv_pool_bytes {
            Some(usize::try_from(pool_bytes).unwrap_or(usize::MAX) / slot_bytes)
        } else {
            let active_pages = context.saturating_mul(max_concurrency).div_ceil(page_size);
            let single_cpu_snapshot_bytes =
                usize::try_from(muse_glimmer_single_cpu_snapshot_bytes(
                    &cfg,
                    swa_dtype,
                    swa_ring_capacity,
                    preopened_drafter_geom.as_ref(),
                ))
                .unwrap_or(usize::MAX);
            let cache_pages = engine_config.prefix_cache.as_ref().map_or(0, |pc| {
                let hot_bytes = usize::try_from(pc.hot_bytes).unwrap_or(usize::MAX);
                let configured = hot_bytes / slot_bytes;
                let cpu_budget = muse_glimmer_cpu_snapshot_budget_bytes(
                    hot_bytes,
                    max_concurrency,
                    single_cpu_snapshot_bytes,
                );
                let max_distinct_chains = (cpu_budget / single_cpu_snapshot_bytes.max(1)).max(4);
                let chain_cap_pages =
                    max_distinct_chains.saturating_mul(context.div_ceil(page_size));
                configured
                    .min(chain_cap_pages)
                    .max(context.saturating_mul(4).div_ceil(page_size))
            });
            Some(active_pages.saturating_add(cache_pages).saturating_add(32))
        };

        let runtime_opts = MuseGlimmerRuntimeOptions {
            max_context: context,
            max_batch_tokens,
            kv_format: engine_config.kv_format,
            activation_format: engine_config.activation_format,
            swa_dtype,
            page_size,
            kv_pool_pages,
            round_qk_bf16: true,
            load_vision: !engine_config.disable_vision,
            extra_kernels,
        };

        let mut model = if is_gguf {
            let explicit_mmproj = if engine_config.disable_vision {
                None
            } else {
                engine_config.mmproj_path.as_deref()
            };
            MuseGlimmerModel::open_gguf_with_mmproj(directory, explicit_mmproj, runtime_opts)
                .map_err(|err| EngineError::Model(err.to_string()))?
        } else {
            MuseGlimmerModel::open(directory, runtime_opts)
                .map_err(|err| EngineError::Model(err.to_string()))?
        };
        cfg = model.config().clone();
        let tc = &cfg.text_config;

        if let Some(warn) = model.centering_warning() {
            eprintln!("{warn}");
        }
        if let Some(warn) = model.vision_fallback_warning() {
            eprintln!("{warn}");
        }

        // Apple10 `MxuOnlyQ4` uses W4A8/W4A16 MXU directly (skips ANE probe); Apple9 uses ANE FFN co-prefill.
        let prefill_summary = if engine_config.disable_ane_accelerate {
            PrefillAccelerationSummary::gpu_disabled_flag()
        } else if open_options.disable_async_schedule {
            PrefillAccelerationSummary::gpu_reason("disabled (--no-async-schedule)")
        } else if model.is_mxu_only_q4() {
            let reason = match engine_config.activation_format {
                ActivationFormat::Bf16 => "apple10 w4a16 mxu",
                _ => "apple10 w4a8 mxu",
            };
            PrefillAccelerationSummary::gpu_reason(reason)
        } else if model.device().prefill_acceleration(false)
            != metal::routing::PrefillAccelerationPlan::Ane
        {
            PrefillAccelerationSummary::gpu_unsupported_family(model.device().architecture())
        } else {
            let outcome =
                ane::prefill::AnePrefillLane::install_auto(&mut model, Default::default());
            PrefillAccelerationSummary::from_ane_outcome(&outcome)
        };

        // Optional DFlash-2 speculative drafter with UMA MemoryGate check.
        let (speculator, spec_summary) = match spec_cfg {
            Some(sc) => try_open_muse_glimmer_speculator(
                &model,
                sc,
                max_concurrency,
                open_options.speculative_max_proposals,
                preopened_drafter,
            )?,
            None => (
                None,
                SpeculativeSummary::Off {
                    reason: if let Some(reason) = precheck_spec_off_reason {
                        reason
                    } else if open_options.disable_speculative {
                        "disabled (--no-speculative)".to_string()
                    } else {
                        "no drafter".to_string()
                    },
                },
            ),
        };

        // Sampling defaults from generation_config.json (`temperature=1.0, top_p=0.95, top_k=64`).
        let model_defaults = if engine_config.ignore_model_generation_config {
            SamplingOverrides::default()
        } else {
            SamplingOverrides {
                temperature: Some(cfg.generation_config.temperature),
                top_p: Some(cfg.generation_config.top_p),
                top_k: Some(i32::try_from(cfg.generation_config.top_k).unwrap_or(64)),
                do_sample: cfg.generation_config.do_sample,
                ..Default::default()
            }
        };
        engine_config
            .overrides
            .validate("startup")
            .and_then(|()| {
                engine_config
                    .overrides
                    .validate_banned("startup", tc.vocab_size)
            })
            .map_err(|err| EngineError::Model(err.to_string()))?;
        let resolved_sampling = SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &engine_config.overrides,
            &model_defaults,
        );

        // Build thinking boundary for optional `thinking_budget` closure inside `to=self`.
        let thinking_boundary = Self::build_thinking_boundary(&tokenizer);

        // Split-KV RadixCache + versioned SSD ColdTier.
        let swa_ring_capacity = tc.sliding_window + max_batch_tokens;
        let drafter_tag = speculator.as_ref().map(|s| s.drafter_tag.clone());
        let geometry = SplitKvGeometry {
            global_layers: tc.global_layer_count(),
            local_layers: tc.local_layer_count(),
            page_size,
            kv_format: engine_config.kv_format,
            swa_dtype: model.options().swa_dtype,
            swa_ring_capacity,
            kv_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            sliding_window: tc.sliding_window,
            drafter_tag: drafter_tag.clone(),
        };
        let (prefix_cache, cache_summary) = if let Some(pcfg) = &engine_config.prefix_cache {
            let mut effective_pcfg = pcfg.clone();
            let default_hot: u64 = 1 << 30;
            if effective_pcfg.hot_bytes == default_hot {
                let single_ckpt_bytes = muse_glimmer_full_context_checkpoint_bytes(
                    &cfg,
                    context,
                    engine_config.kv_format,
                    model.options().swa_dtype,
                    swa_ring_capacity,
                    page_size,
                    speculator.as_ref().map(|s| s.drafter.geometry()).as_ref(),
                );
                let working_set = model.device().recommended_max_working_set_bytes();
                let gpu_resident = (model.text_weight_bytes() as u64)
                    .saturating_add(model.vision_tower().map_or(0u64, |v| v.gpu_bytes() as u64));
                let uma_remaining = working_set.saturating_sub(gpu_resident);
                let auto_hot = muse_glimmer_auto_hot_budget_bytes(
                    single_ckpt_bytes,
                    max_concurrency,
                    uma_remaining,
                );
                if auto_hot > effective_pcfg.hot_bytes {
                    effective_pcfg.hot_bytes = auto_hot;
                    effective_pcfg.admission_session_bytes =
                        effective_pcfg.admission_session_bytes.max(auto_hot);
                    effective_pcfg.admission_total_bytes = effective_pcfg
                        .admission_total_bytes
                        .max(auto_hot.saturating_mul(2));
                }
            }
            let weights_key = derive_muse_glimmer_weights_key(
                directory,
                model.weight_identity().map(str::to_owned),
            );
            let layout_key = muse_glimmer_layout_tag(
                &cfg,
                engine_config.kv_format,
                model.options().swa_dtype,
                page_size,
                swa_ring_capacity,
                drafter_tag.as_deref(),
                is_gguf.then(|| model.vision_tower().is_some()),
            );
            let single_cpu_snapshot_bytes =
                usize::try_from(muse_glimmer_single_cpu_snapshot_bytes(
                    &cfg,
                    model.options().swa_dtype,
                    swa_ring_capacity,
                    speculator.as_ref().map(|s| s.drafter.geometry()).as_ref(),
                ))
                .unwrap_or(usize::MAX);
            let cache = MuseGlimmerPrefixCache::open(
                &effective_pcfg,
                explicit_cold.as_ref(),
                open_options.cold_dir_optional,
                if is_gguf {
                    GGUF_ARCHITECTURE
                } else {
                    MODEL_TYPE
                },
                &weights_key,
                &layout_key,
                geometry,
                max_concurrency,
                single_cpu_snapshot_bytes,
            )?;
            let summary = PrefixCacheSummary::On {
                page_size,
                hot_budget_bytes: effective_pcfg.hot_bytes,
                cold_tier: cache.cold_root().map(|p| p.display().to_string()),
            };
            (cache, summary)
        } else {
            (
                MuseGlimmerPrefixCache::disabled(geometry),
                PrefixCacheSummary::Off,
            )
        };

        StartupEntryLog {
            device: DeviceSummary::from_device(model.device()),
            model: ModelSummary {
                model_type: if is_gguf {
                    GGUF_ARCHITECTURE.to_string()
                } else {
                    MODEL_TYPE.to_string()
                },
                topology: ModelTopology::Dense,
                context,
                concurrency: max_concurrency,
            },
            precision: PrecisionSummary {
                weight_format: crate::startup_log::detect_weight_format(directory),
                kv_format: engine_config.kv_format.to_string(),
                activation_format: engine_config.activation_format.to_string(),
            },
            prefill_acceleration: prefill_summary,
            experts: None,
            ple: None,
            speculative: spec_summary,
            prefix_cache: cache_summary,
        }
        .emit();

        let info = EngineInfo {
            hidden_size: tc.hidden_size,
            num_hidden_layers: tc.num_hidden_layers,
            full_attention_layers: tc.global_layer_count(),
            vocab_size: tc.vocab_size,
            context,
            max_context: tc.max_position_embeddings,
            queue_capacity: engine_config.queue_capacity,
            max_concurrency,
            sampling: resolved_sampling.params,
            eos_token_ids: eos_token_ids.clone(),
            device_name: model.device().name(),
        };

        Ok(Self {
            model,
            tokenizer,
            chat_template,
            info,
            startup_overrides: engine_config.overrides.clone(),
            model_defaults,
            eos_token_ids,
            mask_eos_on_ignore_eos: open_options.mask_eos_on_ignore_eos,
            max_images: engine_config.max_images,
            max_concurrency,
            next_lane_id: 1,
            thinking_boundary,
            prefix_cache: Mutex::new(prefix_cache),
            speculator,
            memory_guard: MemoryGuard::new(pressure),
            prefill_tracker: PrefillLatencyTracker::new(DECODE_GAP_TARGET_MS)
                .with_min_contended_rows(MUSE_GLIMMER_MIN_CONTENDED_CHUNK_ROWS),
            time_debt: TimeDebtController::new(DECODE_TIME_SHARE),
            #[cfg(test)]
            decode_forwards_count: 0,
        })
    }

    fn build_thinking_boundary(tokenizer: &MuseGlimmerTokenizer) -> Option<ThinkingBoundary> {
        let eom_id = tokenizer
            .special_token_id(EOM_TOKEN)
            .unwrap_or(EOM_TOKEN_ID);
        let open_tokens = tokenizer
            .encode(&format!(" to=self{MESSAGE_TOKEN}"))
            .ok()
            .filter(|v| !v.is_empty())?;
        let close_inject = tokenizer
            .encode(&format!(
                "{EOM_TOKEN}{START_TOKEN}assistant to=user{MESSAGE_TOKEN}"
            ))
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![eom_id]);
        ThinkingBoundary::from_muse_glimmer(open_tokens, eom_id, close_inject)
    }

    fn render_and_prepare_prompt(
        &self,
        request: &GenerationRequest,
    ) -> Result<RenderedPrompt, GenerationError> {
        if let Some(raw_prompt) = &request.prompt {
            let tokens = self
                .tokenizer
                .encode(raw_prompt)
                .map_err(|err| invalid(format!("cannot tokenize prompt: {err}")))?;
            if tokens.is_empty() {
                return Err(invalid("the prompt produced no tokens".to_string()));
            }
            let turn_boundaries = find_turn_boundaries(
                &tokens,
                self.tokenizer.special_token_id(muse_glimmer::EOT_TOKEN),
                self.model.options().page_size,
            );
            return Ok(RenderedPrompt {
                tokens,
                is_chat: false,
                vision_positions: Vec::new(),
                vision_embeddings: Vec::new(),
                turn_boundaries,
            });
        }

        let effort = match &request.reasoning_effort {
            Some(raw) => ReasoningEffort::parse(raw).map_err(|err| invalid(err.to_string()))?,
            None => ReasoningEffort::Xhigh,
        };

        // Collect & validate multimodal parts if present.
        let mut image_token_counts: Vec<usize> = Vec::new();
        let mut image_embeddings_queue: VecDeque<Vec<f32>> = VecDeque::new();
        let mut video_specs: Vec<VideoPlaceholderSpec> = Vec::new();
        let mut video_embeddings_queue: VecDeque<Vec<f32>> = VecDeque::new();
        let mut visual_plans: Vec<VisualPlan> = Vec::new();

        let has_visuals = request
            .messages
            .iter()
            .any(|m| m.content.visuals().next().is_some());

        let mut chat_messages = Vec::with_capacity(request.messages.len());
        if has_visuals {
            let tower = self.model.vision_tower().ok_or_else(|| {
                GenerationError::Unsupported(
                    "this muse_glimmer checkpoint does not include a vision tower".to_string(),
                )
            })?;
            let vc = tower.config();
            let proc_cfg = vc
                .processor_config()
                .with_max_images(self.max_images as u64)
                .with_max_merged_tokens(self.info.context as u64);

            for msg in &request.messages {
                let mut parts = Vec::with_capacity(msg.content.parts().len());
                for part in msg.content.parts() {
                    match part {
                        ContentPart::Text(t) => {
                            parts.push(ChatContentPart::Text(t.as_str().to_string()));
                        }
                        ContentPart::Visual(vis) => match vis.kind {
                            VisualKind::Image => {
                                if vis.frames.len() != 1 {
                                    return Err(invalid(format!(
                                        "image visual requires 1 frame, got {}",
                                        vis.frames.len()
                                    )));
                                }
                                let bytes = match &vis.frames[0].source {
                                    VisualSource::Inline(b) => b.as_slice(),
                                    VisualSource::Reference(r) => {
                                        return Err(invalid(format!(
                                            "unresolved image reference '{r}'"
                                        )));
                                    }
                                };
                                let (w, h, rgb) = decode_to_rgb(bytes).map_err(|err| {
                                    invalid(format!("failed decoding image bytes: {err}"))
                                })?;
                                let plan = VisualPlan::image_with_config(&proc_cfg, w, h).map_err(
                                    |e| invalid(format!("image rejected by vision limits: {e}")),
                                )?;
                                let rw = plan.resized().width;
                                let rh = plan.resized().height;
                                let resized =
                                    resample_bicubic(&rgb, w, h, 3, rw, rh).map_err(|err| {
                                        invalid(format!("failed resizing image: {err}"))
                                    })?;
                                let chw = normalize_rgb_to_chw(
                                    &resized,
                                    rw as usize,
                                    rh as usize,
                                    proc_cfg.mean,
                                    proc_cfg.std,
                                );
                                let (patches, grid) = patchify_image(
                                    &chw,
                                    rh as usize,
                                    rw as usize,
                                    vc.patch_size,
                                    vc.patch_temporal,
                                )
                                .map_err(|err| {
                                    GenerationError::Device(format!("image patchify failed: {err}"))
                                })?;
                                let emb = tower
                                    .forward(self.model.device(), &patches, &[grid], false)
                                    .map_err(|err| {
                                        GenerationError::Device(format!(
                                            "vision tower image forward failed: {err}"
                                        ))
                                    })?;
                                let hidden = self.model.config().text_config.hidden_size;
                                let n_tok = emb.len() / hidden;
                                image_token_counts.push(n_tok);
                                image_embeddings_queue.push_back(emb);
                                visual_plans.push(plan);
                                parts.push(ChatContentPart::Image);
                            }
                            VisualKind::FrameSequence => {
                                if vis.frames.is_empty() {
                                    return Err(invalid(
                                        "frame_sequence visual has no frames".to_string(),
                                    ));
                                }
                                let timestamps: Vec<f64> =
                                    vis.frames.iter().map(|f| f.seconds).collect();
                                let first_bytes = match &vis.frames[0].source {
                                    VisualSource::Inline(b) => b.as_slice(),
                                    VisualSource::Reference(r) => {
                                        return Err(invalid(format!(
                                            "unresolved video frame reference '{r}'"
                                        )));
                                    }
                                };
                                let (w0, h0, _) = decode_to_rgb(first_bytes).map_err(|err| {
                                    invalid(format!("failed decoding video frame 0: {err}"))
                                })?;
                                let plan = VisualPlan::frame_sequence_with_config(
                                    &proc_cfg,
                                    w0,
                                    h0,
                                    &timestamps,
                                )
                                .map_err(|e| {
                                    invalid(format!(
                                        "frame_sequence rejected by vision limits: {e}"
                                    ))
                                })?;
                                let rw = plan.resized().width;
                                let rh = plan.resized().height;
                                let mut chw_frames: Vec<Vec<f32>> =
                                    Vec::with_capacity(plan.sampled().len());
                                let mut sampled_ts: Vec<f64> =
                                    Vec::with_capacity(plan.sampled().len());
                                for &frame_idx in plan.sampled() {
                                    let f = &vis.frames[frame_idx as usize];
                                    let bytes = match &f.source {
                                        VisualSource::Inline(b) => b.as_slice(),
                                        VisualSource::Reference(r) => {
                                            return Err(invalid(format!(
                                                "unresolved video frame reference '{r}'"
                                            )));
                                        }
                                    };
                                    let (fw, fh, rgb) = decode_to_rgb(bytes).map_err(|err| {
                                        invalid(format!(
                                            "failed decoding video frame {frame_idx}: {err}"
                                        ))
                                    })?;
                                    let resized = resample_bicubic(&rgb, fw, fh, 3, rw, rh)
                                        .map_err(|err| {
                                            invalid(format!("failed resizing video frame: {err}"))
                                        })?;
                                    chw_frames.push(normalize_rgb_to_chw(
                                        &resized,
                                        rw as usize,
                                        rh as usize,
                                        proc_cfg.mean,
                                        proc_cfg.std,
                                    ));
                                    sampled_ts.push(f.seconds);
                                }
                                let frame_refs: Vec<&[f32]> =
                                    chw_frames.iter().map(Vec::as_slice).collect();
                                let (patches, grid): (Vec<f32>, VisionGrid) = patchify_video(
                                    &frame_refs,
                                    rh as usize,
                                    rw as usize,
                                    vc.patch_size,
                                    vc.patch_temporal,
                                    vc.merge_size,
                                    vc.video_compression_side(),
                                )
                                .map_err(|err| {
                                    GenerationError::Device(format!("video patchify failed: {err}"))
                                })?;
                                let emb = tower
                                    .forward(self.model.device(), &patches, &[grid], true)
                                    .map_err(|err| {
                                        GenerationError::Device(format!(
                                            "vision tower video forward failed: {err}"
                                        ))
                                    })?;
                                let hidden = self.model.config().text_config.hidden_size;
                                let total_tok = emb.len() / hidden;
                                let tokens_per_group = total_tok / grid.t.max(1);
                                let mut group_timestamps_secs = Vec::with_capacity(grid.t);
                                for g in 0..grid.t {
                                    let ts_idx = (g * vc.patch_temporal)
                                        .min(sampled_ts.len().saturating_sub(1));
                                    group_timestamps_secs
                                        .push(sampled_ts.get(ts_idx).copied().unwrap_or(0.0));
                                }
                                video_specs.push(VideoPlaceholderSpec {
                                    tokens_per_group,
                                    group_timestamps_secs,
                                });
                                video_embeddings_queue.push_back(emb);
                                visual_plans.push(plan);
                                parts.push(ChatContentPart::Video);
                            }
                        },
                    }
                }
                chat_messages.push(convert_message_with_content(msg, ChatContent::Parts(parts)));
            }
            plan_request_with_config(&visual_plans, &proc_cfg).map_err(|err| {
                invalid(format!("multimodal request exceeds vision limits: {err}"))
            })?;
        } else {
            for msg in &request.messages {
                let text: String = msg
                    .content
                    .parts()
                    .iter()
                    .filter_map(|p| match p {
                        ContentPart::Text(t) => Some(t.as_str()),
                        ContentPart::Visual(_) => None,
                    })
                    .collect();
                chat_messages.push(convert_message_with_content(msg, ChatContent::Text(text)));
            }
        }

        let options = RenderOptions {
            add_generation_prompt: true,
            reasoning_effort: effort,
            tools: convert_engine_tools_to_json(&request.tools),
            ..Default::default()
        };
        let rendered = self
            .chat_template
            .render(&chat_messages, &options)
            .map_err(|err| invalid(format!("chat template render failed: {err}")))?;
        let expanded = expand_media_placeholders(&rendered, &image_token_counts, &video_specs)
            .map_err(|err| invalid(format!("media placeholder expansion failed: {err}")))?;
        let tokens = self
            .tokenizer
            .encode(&expanded)
            .map_err(|err| invalid(format!("cannot tokenize rendered prompt: {err}")))?;
        if tokens.is_empty() {
            return Err(invalid(
                "the rendered prompt produced no tokens".to_string(),
            ));
        }

        // Map `<|patch|>` (`image_token_id`) and `<|video|>` (`video_token_id`) positions
        // to their corresponding raw `vision_projection` rows.
        let mut vision_positions = Vec::new();
        let mut vision_embeddings = Vec::new();
        if has_visuals {
            let cfg = self.model.config();
            let hidden = cfg.text_config.hidden_size;
            let img_id = self
                .tokenizer
                .special_token_id(muse_glimmer::IMAGE_PLACEHOLDER_TOKEN)
                .unwrap_or(cfg.image_token_id);
            let vid_id = self
                .tokenizer
                .special_token_id(muse_glimmer::VIDEO_PLACEHOLDER_TOKEN)
                .unwrap_or(cfg.video_token_id);

            let mut flat_img: Vec<f32> = Vec::new();
            for v in image_embeddings_queue {
                flat_img.extend_from_slice(&v);
            }
            let mut flat_vid: Vec<f32> = Vec::new();
            for v in video_embeddings_queue {
                flat_vid.extend_from_slice(&v);
            }
            let mut img_row = 0usize;
            let mut vid_row = 0usize;
            for (pos, &tok) in tokens.iter().enumerate() {
                if tok == img_id && (img_row + 1) * hidden <= flat_img.len() {
                    vision_positions.push(pos);
                    vision_embeddings
                        .extend_from_slice(&flat_img[img_row * hidden..(img_row + 1) * hidden]);
                    img_row += 1;
                } else if tok == vid_id && (vid_row + 1) * hidden <= flat_vid.len() {
                    vision_positions.push(pos);
                    vision_embeddings
                        .extend_from_slice(&flat_vid[vid_row * hidden..(vid_row + 1) * hidden]);
                    vid_row += 1;
                }
            }
        }

        let turn_boundaries = find_turn_boundaries(
            &tokens,
            self.tokenizer.special_token_id(muse_glimmer::EOT_TOKEN),
            self.model.options().page_size,
        );

        Ok(RenderedPrompt {
            tokens,
            is_chat: true,
            vision_positions,
            vision_embeddings,
            turn_boundaries,
        })
    }

    fn prepare_prefill_lane(&mut self, job: Job) -> Option<PrefillLane> {
        job.mark_started();
        if let Err(err) = job.request.validate() {
            job.fail(err);
            return None;
        }
        if job.is_cancelled() {
            job.finish(Outcome::new(FinishReason::Cancelled, 0, 0, None));
            return None;
        }
        if let Err(err) = job
            .request
            .sampling
            .validate_banned("request", self.info.vocab_size)
        {
            job.fail(err);
            return None;
        }

        let rendered = match self.render_and_prepare_prompt(&job.request) {
            Ok(r) => r,
            Err(err) => {
                job.fail(err);
                return None;
            }
        };

        let prompt_len = rendered.tokens.len();
        if prompt_len > self.info.context {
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
            &self.model_defaults,
        );
        let mut banned: BTreeSet<u32> = resolved.banned_tokens.into_iter().collect();
        if job.request.ignore_eos && self.mask_eos_on_ignore_eos {
            banned.extend(self.eos_token_ids.iter().copied());
        }

        let mut session = match self.model.new_session() {
            Ok(s) => s,
            Err(err) => {
                job.fail(map_model_error(err));
                return None;
            }
        };
        let mut drafter_ctx = match &self.speculator {
            Some(spec) => match spec.drafter.new_context(self.model.device()) {
                Ok(ctx) => Some(ctx),
                Err(err) => {
                    job.fail(GenerationError::Device(format!(
                        "cannot allocate drafter context: {err}"
                    )));
                    return None;
                }
            },
            None => None,
        };

        // Multimodal prompts inject visual embeddings into `<|patch|>` / `<|video|>` slots,
        // so bypass token-only prefix cache to avoid cross-image collisions.
        let can_cache_prefix = rendered.vision_positions.is_empty();
        let mut cached_prefix_len = 0usize;

        if can_cache_prefix {
            let hit =
                self.prefix_cache.lock().ok().and_then(|mut cache| {
                    cache.match_longest(&rendered.tokens, self.model.kv_pool())
                });
            if let Some((hit_len, ckpt)) = hit {
                if session.restore(self.model.device(), &ckpt.session).is_ok() {
                    let mut drafter_ok = true;
                    if let (Some(spec), Some(ctx)) = (&self.speculator, drafter_ctx.as_mut()) {
                        match &ckpt.drafter {
                            Some(dsnap)
                                if dsnap.committed == hit_len as u64
                                    && ctx.restore(dsnap, &spec.drafter.geometry()).is_ok() => {}
                            _ => {
                                // Drafter snapshot absent or mismatched for this non-empty KV
                                // prefix hit: keep the target KV hit and disable speculative
                                // drafting for the lifetime of this lane to preserve split-KV
                                // prefix hit parity without re-prefilling from token 0.
                                drafter_ok = false;
                            }
                        }
                    }
                    if !drafter_ok {
                        // Drop drafter on this lane only if drafter snapshot was unavailable,
                        // preserving exact split-KV prefix hit parity!
                        drafter_ctx = None;
                    }
                    cached_prefix_len = hit_len;
                }
            }
        }

        let max_tokens = job
            .request
            .max_tokens
            .map_or(self.info.context.saturating_sub(prompt_len), |m| m as usize);
        let seed = resolve_sampling_seed(job.request.seed);
        let ignore_eos = job.request.ignore_eos;
        let stop_strings = job.request.stop.clone().unwrap_or_default();
        let thinking_budget = self.thinking_boundary.as_ref().and_then(|boundary| {
            boundary.build_budget_state(
                rendered.is_chat,
                job.request.enable_thinking,
                job.request.thinking_budget,
                &rendered.tokens,
            )
        });
        let snapshot_plan = if can_cache_prefix {
            plan_snapshot_checkpoints(
                prompt_len,
                cached_prefix_len,
                self.model.config().text_config.sliding_window,
                self.model.options().page_size,
                &rendered.turn_boundaries,
            )
        } else {
            Vec::new()
        };

        Some(PrefillLane {
            job,
            session: Some(session),
            drafter_ctx,
            prompt_tokens: rendered.tokens,
            vision_positions: rendered.vision_positions,
            vision_embeddings: rendered.vision_embeddings,
            cursor: cached_prefix_len,
            cached_prefix_len,
            snapshot_plan,
            next_snapshot_idx: 0,
            sampling: resolved.params,
            banned,
            seed,
            max_tokens,
            ignore_eos,
            stop_strings,
            thinking_budget,
            can_cache_prefix,
        })
    }

    fn save_prefix_checkpoint(
        &self,
        tokens: &[u32],
        session: &MuseGlimmerSession,
        drafter_ctx: Option<&DrafterContext>,
        is_turn_boundary: bool,
    ) {
        if tokens.is_empty() || session.seq_len() != tokens.len() {
            return;
        }
        let enabled = self
            .prefix_cache
            .lock()
            .ok()
            .is_some_and(|cache| cache.enabled);
        if !enabled {
            return;
        }
        let Ok(session_snap) = session.snapshot() else {
            return;
        };
        let (drafter_snap, drafter_tag) = match (&self.speculator, drafter_ctx) {
            (Some(spec), Some(ctx)) if ctx.committed == tokens.len() as u64 => (
                ctx.snapshot(&spec.drafter.geometry()).ok(),
                Some(spec.drafter_tag.clone()),
            ),
            _ => (None, None),
        };
        let ckpt = Arc::new(MuseGlimmerCachedCheckpoint {
            tokens: tokens.to_vec(),
            session: session_snap,
            drafter: drafter_snap,
            drafter_tag,
        });
        if let Ok(mut cache) = self.prefix_cache.lock() {
            cache.insert(tokens.to_vec(), ckpt, is_turn_boundary);
        }
    }

    fn slice_vision_for_chunk(
        positions: &[usize],
        embeddings: &[f32],
        hidden_size: usize,
        chunk_start: usize,
        chunk_end: usize,
    ) -> (Vec<usize>, Vec<f32>) {
        let mut rel_pos = Vec::new();
        let mut slice_emb = Vec::new();
        for (idx, &p) in positions.iter().enumerate() {
            if p >= chunk_start && p < chunk_end {
                rel_pos.push(p - chunk_start);
                slice_emb
                    .extend_from_slice(&embeddings[idx * hidden_size..(idx + 1) * hidden_size]);
            }
        }
        (rel_pos, slice_emb)
    }

    fn fail_missing_prefill_session(lane: &mut PrefillLane, intake: &ContinuousIntake<'_>) {
        metal::log_error!(
            metal::log::LogDomain::Engine,
            model = MODEL_TYPE,
            "prefill lane lost its session before decode transition"
        );
        let events = Arc::clone(&lane.job.events);
        lane.job.fail(GenerationError::Device(
            "internal: prefill lane lost its session".to_owned(),
        ));
        intake.forget_job(&events);
        lane.cursor = lane.prompt_tokens.len();
    }

    /// Execute one prefill chunk for `lane`, returning `Some(DecodeLane)` once
    /// prefill completes and the first token is sampled, or `None` if more
    /// chunks remain (or the request finished on token 1 / failed / cancelled).
    fn step_prefill_chunk(
        &mut self,
        lane: &mut PrefillLane,
        chunk_limit: usize,
        contended: bool,
        intake: &ContinuousIntake<'_>,
    ) -> Option<DecodeLane> {
        if lane.job.is_cancelled() {
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(Outcome::new(
                FinishReason::Cancelled,
                lane.prompt_tokens.len(),
                0,
                None,
            ));
            intake.forget_job(&events);
            return None;
        }

        let prompt_len = lane.prompt_tokens.len();
        let remaining = prompt_len - lane.cursor;
        let max_batch = self.model.options().max_batch_tokens;

        // Stop at the next planned periodic / turn-boundary snapshot point if inside this chunk.
        let mut step_rows = remaining.min(chunk_limit.min(max_batch)).max(1);
        let mut hit_checkpoint: Option<bool> = None;
        if let Some(&(snap_pos, is_turn)) = lane.snapshot_plan.get(lane.next_snapshot_idx) {
            if snap_pos > lane.cursor && snap_pos <= lane.cursor + step_rows {
                step_rows = snap_pos - lane.cursor;
                hit_checkpoint = Some(is_turn);
            }
        }

        let chunk_start = lane.cursor;
        let chunk_end = chunk_start + step_rows;
        let page_size = self.model.kv_pool().layout().page_size.max(1);
        self.reclaim_kv_pages_if_needed(step_rows.div_ceil(page_size).saturating_add(2));
        let is_final_chunk = chunk_end == prompt_len;
        let logit_mode = if is_final_chunk {
            LogitMode::LastToken
        } else {
            LogitMode::None
        };

        let hidden_size = self.model.config().text_config.hidden_size;
        let (vis_pos, vis_emb) = if !lane.vision_positions.is_empty() {
            Self::slice_vision_for_chunk(
                &lane.vision_positions,
                &lane.vision_embeddings,
                hidden_size,
                chunk_start,
                chunk_end,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let vision_inj = if !vis_pos.is_empty() {
            Some(VisionInjection {
                token_positions: &vis_pos,
                embeddings: &vis_emb,
            })
        } else {
            None
        };

        // Always capture DFlash-2 hidden states when a drafter is loaded (even
        // for `max_tokens == 1` warmup prompts so the cached drafter context is
        // complete for follow-up turns!).
        let capture_opt = if lane.drafter_ctx.is_some() {
            self.speculator.as_ref().map(|s| &s.capture)
        } else {
            None
        };

        let Some(session) = lane.session.as_mut() else {
            Self::fail_missing_prefill_session(lane, intake);
            return None;
        };
        let t0 = Instant::now();
        let logits = match self.model.forward_chunk(
            session,
            &lane.prompt_tokens[chunk_start..chunk_end],
            vision_inj,
            logit_mode,
            capture_opt,
        ) {
            Ok(l) => l,
            Err(err) => {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_model_error(err));
                intake.forget_job(&events);
                lane.cursor = prompt_len;
                return None;
            }
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.prefill_tracker
            .observe_at_kv(step_rows, chunk_start, elapsed_ms);
        if contended {
            self.time_debt.record_contended_prefill(elapsed_ms);
        }

        if let (Some(spec), Some(ctx)) = (&self.speculator, lane.drafter_ctx.as_mut()) {
            if let Err(err) =
                spec.commit_captured(&self.model, ctx, 0, step_rows, chunk_start as u64)
            {
                // Non-fatal: disable drafter on this lane and continue cleanly.
                metal::log_warn!(
                    metal::log::LogDomain::Engine,
                    model = MODEL_TYPE,
                    "disabling DFlash-2 on lane after prefill commit error: {err}"
                );
                lane.drafter_ctx = None;
            }
        }

        lane.cursor = chunk_end;

        // Save intermediate periodic or turn-boundary SWA snapshot if reached.
        if let Some(is_turn) = hit_checkpoint {
            lane.next_snapshot_idx += 1;
            if lane.can_cache_prefix {
                if let Some(session) = lane.session.as_ref() {
                    self.save_prefix_checkpoint(
                        &lane.prompt_tokens[..chunk_end],
                        session,
                        lane.drafter_ctx.as_ref(),
                        is_turn,
                    );
                }
            }
        }

        if !is_final_chunk {
            return None;
        }

        // End of prompt prefill: cache full prompt checkpoint (including ColdTier-eligible
        // page-aligned prefix if prompt_len isn't page-aligned, AND exact prompt_len in hot RAM!).
        if lane.can_cache_prefix {
            if let Some(session) = lane.session.as_ref() {
                self.save_prefix_checkpoint(
                    &lane.prompt_tokens,
                    session,
                    lane.drafter_ctx.as_ref(),
                    true,
                );
            }
        }

        // Handle immediate `thinking_budget == 0` when a raw prompt ends inside ` to=self<|message|>`.
        let mut emitter = StreamingTextEmitter::new(std::mem::take(&mut lane.stop_strings));
        let mut generated_tokens = Vec::new();
        let mut thinking_budget = lane.thinking_budget.take();
        let mut logits = logits;

        if thinking_budget
            .as_ref()
            .is_some_and(ThinkingBudgetState::needs_immediate_close)
        {
            if let Some(tb) = thinking_budget.as_mut() {
                let inject = tb.take_pending_close();
                if !inject.is_empty() {
                    let Some(session) = lane.session.as_mut() else {
                        Self::fail_missing_prefill_session(lane, intake);
                        return None;
                    };
                    let room = self.info.context.saturating_sub(session.seq_len());
                    if inject.len() > room {
                        let events = Arc::clone(&lane.job.events);
                        lane.job.finish(outcome_with_cached(
                            FinishReason::ContextFull,
                            prompt_len,
                            0,
                            None,
                            lane.cached_prefix_len,
                        ));
                        intake.forget_job(&events);
                        return None;
                    }
                    let inject_start = session.seq_len();
                    let cap_opt = if lane.drafter_ctx.is_some() {
                        self.speculator.as_ref().map(|s| &s.capture)
                    } else {
                        None
                    };
                    logits = match self.model.forward_chunk(
                        session,
                        &inject,
                        None,
                        LogitMode::LastToken,
                        cap_opt,
                    ) {
                        Ok(l) => l,
                        Err(err) => {
                            let events = Arc::clone(&lane.job.events);
                            lane.job.fail(map_model_error(err));
                            intake.forget_job(&events);
                            return None;
                        }
                    };
                    if let (Some(spec), Some(ctx)) = (&self.speculator, lane.drafter_ctx.as_mut()) {
                        if spec
                            .commit_captured(&self.model, ctx, 0, inject.len(), inject_start as u64)
                            .is_err()
                        {
                            lane.drafter_ctx = None;
                        }
                    }
                    for &tok in &inject {
                        generated_tokens.push(tok);
                        let piece = self.tokenizer.decode_bytes(&[tok]);
                        let (to_send, hit_stop) = emitter.push_bytes(&piece);
                        if !to_send.is_empty() && !lane.job.send_chunk(to_send) {
                            let events = Arc::clone(&lane.job.events);
                            lane.job.finish(outcome_with_cached(
                                FinishReason::Cancelled,
                                prompt_len,
                                generated_tokens.len(),
                                None,
                                lane.cached_prefix_len,
                            ));
                            intake.forget_job(&events);
                            return None;
                        }
                        if let Some(matched) = hit_stop {
                            let events = Arc::clone(&lane.job.events);
                            lane.job.finish(outcome_with_cached(
                                FinishReason::StopString,
                                prompt_len,
                                generated_tokens.len(),
                                Some(matched),
                                lane.cached_prefix_len,
                            ));
                            intake.forget_job(&events);
                            return None;
                        }
                        if generated_tokens.len() >= lane.max_tokens {
                            let tail = emitter.flush_remaining();
                            if !tail.is_empty() {
                                let _ = lane.job.send_chunk(tail);
                            }
                            let events = Arc::clone(&lane.job.events);
                            lane.job.finish(outcome_with_cached(
                                FinishReason::MaxTokens,
                                prompt_len,
                                generated_tokens.len(),
                                None,
                                lane.cached_prefix_len,
                            ));
                            intake.forget_job(&events);
                            return None;
                        }
                    }
                }
            }
        }

        let vocab_size = self.info.vocab_size;
        let mut counts = vec![0u32; vocab_size];
        let mut history_ring = VecDeque::new();
        {
            let limit = lane.sampling.suffix_repetition_length;
            if limit > 0 {
                let mut all_hist =
                    Vec::with_capacity(lane.prompt_tokens.len() + generated_tokens.len());
                all_hist.extend_from_slice(&lane.prompt_tokens);
                all_hist.extend_from_slice(&generated_tokens);
                let start = if limit == SUFFIX_REPETITION_ALL {
                    0
                } else {
                    all_hist.len().saturating_sub(limit)
                };
                for &tok in &all_hist[start..] {
                    let idx = tok as usize;
                    if idx < counts.len() {
                        counts[idx] = counts[idx].saturating_add(1);
                    }
                    if limit != SUFFIX_REPETITION_ALL {
                        history_ring.push_back(tok);
                    }
                }
            }
        }

        // Sample first generated token from the final prompt (or closure) logits.
        let first_tok = match sample_cpu(&SampleCpuInput {
            logits: &logits,
            counts: &counts,
            banned: &lane.banned,
            params: to_sampler_params(lane.sampling),
            seed: lane.seed,
            step: 0,
        }) {
            Ok(tok) => tok,
            Err(ReferenceError::NoCandidates) => {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(GenerationError::NoCandidates);
                intake.forget_job(&events);
                return None;
            }
        };

        // Check EOS on first generated token.
        if !lane.ignore_eos && self.eos_token_ids.contains(&first_tok) {
            let tail = emitter.flush_remaining();
            if !tail.is_empty() {
                let _ = lane.job.send_chunk(tail);
            }
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(outcome_with_cached(
                FinishReason::Eos,
                prompt_len,
                0,
                None,
                lane.cached_prefix_len,
            ));
            intake.forget_job(&events);
            return None;
        }

        // Emit first token.
        generated_tokens.push(first_tok);
        let piece = self.tokenizer.decode_bytes(&[first_tok]);
        let (to_send, hit_stop) = emitter.push_bytes(&piece);
        if !to_send.is_empty() && !lane.job.send_chunk(to_send) {
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(outcome_with_cached(
                FinishReason::Cancelled,
                prompt_len,
                generated_tokens.len(),
                None,
                lane.cached_prefix_len,
            ));
            intake.forget_job(&events);
            return None;
        }
        if let Some(matched) = hit_stop {
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(outcome_with_cached(
                FinishReason::StopString,
                prompt_len,
                generated_tokens.len(),
                Some(matched),
                lane.cached_prefix_len,
            ));
            intake.forget_job(&events);
            return None;
        }

        if let Some(tb) = thinking_budget.as_mut() {
            let _ = tb.observe_token(first_tok);
        }

        let Some(seq_len) = lane.session.as_ref().map(|s| s.seq_len()) else {
            Self::fail_missing_prefill_session(lane, intake);
            return None;
        };
        // Check `max_tokens == 1` or context full.
        if generated_tokens.len() >= lane.max_tokens || seq_len + 1 >= self.info.context {
            let tail = emitter.flush_remaining();
            if !tail.is_empty() {
                let _ = lane.job.send_chunk(tail);
            }
            let reason = if generated_tokens.len() >= lane.max_tokens {
                FinishReason::MaxTokens
            } else {
                FinishReason::ContextFull
            };
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(outcome_with_cached(
                reason,
                prompt_len,
                generated_tokens.len(),
                None,
                lane.cached_prefix_len,
            ));
            intake.forget_job(&events);
            return None;
        }

        let gpu_sampler = match sampling::Sampler::new(self.model.device(), vocab_size) {
            Ok(mut s) => {
                if let Err(err) = s.reset(to_sampler_params(lane.sampling), &lane.banned, lane.seed)
                {
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(map_gpu_error(&err));
                    intake.forget_job(&events);
                    return None;
                }
                for &tok in &lane.prompt_tokens {
                    s.push_history(tok);
                }
                for &tok in &generated_tokens {
                    s.push_history(tok);
                }
                s
            }
            Err(err) => {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_gpu_error(&err));
                intake.forget_job(&events);
                return None;
            }
        };
        let mut lookup_index = AsyncLookupIndex::new(
            &lane.prompt_tokens,
            Some(lane.max_tokens),
            DEFAULT_SUFFIX_LOOKUP_WINDOW,
        );
        for &tok in &generated_tokens {
            lookup_index.push_token(tok);
        }
        let lane_id = self.next_lane_id;
        self.next_lane_id = self.next_lane_id.wrapping_add(1).max(1);

        let Some(session) = lane.session.take() else {
            Self::fail_missing_prefill_session(lane, intake);
            return None;
        };
        // Transition into active decode lane (`pending_token = first_tok`).
        let mut decode = DecodeLane {
            lane_id,
            job: Job {
                request: GenerationRequest::from_prompt(""),
                events: Arc::clone(&lane.job.events),
                cancel: lane.job.cancel.clone(),
            },
            session,
            drafter_ctx: lane.drafter_ctx.take(),
            pending_commit: None,
            prompt_tokens: std::mem::take(&mut lane.prompt_tokens),
            generated_tokens,
            cached_prefix_len: lane.cached_prefix_len,
            pending_token: first_tok,
            counts,
            history_ring,
            gpu_sampler,
            lookup_index,
            sampling: lane.sampling,
            banned: std::mem::take(&mut lane.banned),
            seed: lane.seed,
            step: 1,
            max_tokens: lane.max_tokens,
            ignore_eos: lane.ignore_eos,
            emitter,
            thinking_budget,
        };
        // `first_tok` was already pushed into `gpu_sampler` and `lookup_index`; update CPU counts.
        let limit = decode.sampling.suffix_repetition_length;
        if limit > 0 {
            let idx = first_tok as usize;
            if idx < decode.counts.len() {
                decode.counts[idx] = decode.counts[idx].saturating_add(1);
            }
            if limit != SUFFIX_REPETITION_ALL {
                decode.history_ring.push_back(first_tok);
                while decode.history_ring.len() > limit {
                    if let Some(ev) = decode.history_ring.pop_front() {
                        let eidx = ev as usize;
                        if eidx < decode.counts.len() {
                            decode.counts[eidx] = decode.counts[eidx].saturating_sub(1);
                        }
                    }
                }
            }
        }
        Some(decode)
    }

    /// Inject forced thinking-budget closure tokens (`<|eom|><|start|>assistant to=user<|message|>`)
    /// into `lane`'s split-KV session, drafter context, and output stream, then
    /// sample the next token after the closure.
    ///
    /// Returns `true` if the lane stays alive, `false` if it finished/failed.
    fn inject_thinking_closure(
        &mut self,
        lane: &mut DecodeLane,
        intake: &ContinuousIntake<'_>,
    ) -> bool {
        let Some(tb) = lane.thinking_budget.as_mut() else {
            return true;
        };
        if !tb.has_pending_close() {
            return true;
        }
        let inject_tokens = tb.take_pending_close();
        if inject_tokens.is_empty() {
            return true;
        }

        // First feed `[pending_token, inject_tokens...]` into the model in one chunk.
        let mut feed = Vec::with_capacity(1 + inject_tokens.len());
        feed.push(lane.pending_token);
        feed.extend_from_slice(&inject_tokens);

        let room = self.info.context.saturating_sub(lane.session.seq_len());
        if feed.len() > room {
            let tail = lane.emitter.flush_remaining();
            if !tail.is_empty() {
                let _ = lane.job.send_chunk(tail);
            }
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(outcome_with_cached(
                FinishReason::ContextFull,
                lane.prompt_tokens.len(),
                lane.generated_tokens.len(),
                None,
                lane.cached_prefix_len,
            ));
            intake.forget_job(&events);
            return false;
        }

        let start_pos = lane.session.seq_len();
        let capture_opt = if lane.drafter_ctx.is_some() {
            self.speculator.as_ref().map(|s| &s.capture)
        } else {
            None
        };
        let logits = match self.model.forward_chunk(
            &mut lane.session,
            &feed,
            None,
            LogitMode::LastToken,
            capture_opt,
        ) {
            Ok(l) => l,
            Err(err) => {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_model_error(err));
                intake.forget_job(&events);
                return false;
            }
        };
        if let (Some(spec), Some(ctx)) = (&self.speculator, lane.drafter_ctx.as_mut()) {
            if spec
                .commit_captured(&self.model, ctx, 0, feed.len(), start_pos as u64)
                .is_err()
            {
                lane.drafter_ctx = None;
            }
        }

        // Emit injected closure tokens to the stream & history.
        for &tok in &inject_tokens {
            lane.generated_tokens.push(tok);
            lane.record_history_token(tok);
            let piece = self.tokenizer.decode_bytes(&[tok]);
            let (to_send, hit_stop) = lane.emitter.push_bytes(&piece);
            if !to_send.is_empty() && !lane.job.send_chunk(to_send) {
                let events = Arc::clone(&lane.job.events);
                lane.job.finish(outcome_with_cached(
                    FinishReason::Cancelled,
                    lane.prompt_tokens.len(),
                    lane.generated_tokens.len(),
                    None,
                    lane.cached_prefix_len,
                ));
                intake.forget_job(&events);
                return false;
            }
            if let Some(matched) = hit_stop {
                let events = Arc::clone(&lane.job.events);
                lane.job.finish(outcome_with_cached(
                    FinishReason::StopString,
                    lane.prompt_tokens.len(),
                    lane.generated_tokens.len(),
                    Some(matched),
                    lane.cached_prefix_len,
                ));
                intake.forget_job(&events);
                return false;
            }
            if lane.generated_tokens.len() >= lane.max_tokens {
                let tail = lane.emitter.flush_remaining();
                if !tail.is_empty() {
                    let _ = lane.job.send_chunk(tail);
                }
                let events = Arc::clone(&lane.job.events);
                lane.job.finish(outcome_with_cached(
                    FinishReason::MaxTokens,
                    lane.prompt_tokens.len(),
                    lane.generated_tokens.len(),
                    None,
                    lane.cached_prefix_len,
                ));
                intake.forget_job(&events);
                return false;
            }
        }

        // Sample the first user-channel token after the closure.
        let next_tok = match sample_cpu(&SampleCpuInput {
            logits: &logits,
            counts: &lane.counts,
            banned: &lane.banned,
            params: to_sampler_params(lane.sampling),
            seed: lane.seed,
            step: lane.step,
        }) {
            Ok(tok) => tok,
            Err(ReferenceError::NoCandidates) => {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(GenerationError::NoCandidates);
                intake.forget_job(&events);
                return false;
            }
        };
        lane.step += 1;

        self.emit_decoded_token(lane, next_tok, intake)
    }

    /// Emit one newly sampled token onto `lane` and check EOS / stop / length /
    /// cancel. Returns `true` if `lane` should continue decoding.
    fn emit_decoded_token(
        &mut self,
        lane: &mut DecodeLane,
        tok: u32,
        intake: &ContinuousIntake<'_>,
    ) -> bool {
        if !lane.ignore_eos && self.eos_token_ids.contains(&tok) {
            let tail = lane.emitter.flush_remaining();
            if !tail.is_empty() {
                let _ = lane.job.send_chunk(tail);
            }
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(outcome_with_cached(
                FinishReason::Eos,
                lane.prompt_tokens.len(),
                lane.generated_tokens.len(),
                None,
                lane.cached_prefix_len,
            ));
            intake.forget_job(&events);
            return false;
        }

        lane.generated_tokens.push(tok);
        lane.record_history_token(tok);
        lane.pending_token = tok;

        let piece = self.tokenizer.decode_bytes(&[tok]);
        let (to_send, hit_stop) = lane.emitter.push_bytes(&piece);
        if !to_send.is_empty() && !lane.job.send_chunk(to_send) {
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(outcome_with_cached(
                FinishReason::Cancelled,
                lane.prompt_tokens.len(),
                lane.generated_tokens.len(),
                None,
                lane.cached_prefix_len,
            ));
            intake.forget_job(&events);
            return false;
        }
        if let Some(matched) = hit_stop {
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(outcome_with_cached(
                FinishReason::StopString,
                lane.prompt_tokens.len(),
                lane.generated_tokens.len(),
                Some(matched),
                lane.cached_prefix_len,
            ));
            intake.forget_job(&events);
            return false;
        }

        if let Some(tb) = lane.thinking_budget.as_mut() {
            let _ = tb.observe_token(tok);
        }

        if lane.generated_tokens.len() >= lane.max_tokens
            || lane.session.seq_len() + 1 >= self.info.context
        {
            let tail = lane.emitter.flush_remaining();
            if !tail.is_empty() {
                let _ = lane.job.send_chunk(tail);
            }
            let reason = if lane.generated_tokens.len() >= lane.max_tokens {
                FinishReason::MaxTokens
            } else {
                FinishReason::ContextFull
            };
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(outcome_with_cached(
                reason,
                lane.prompt_tokens.len(),
                lane.generated_tokens.len(),
                None,
                lane.cached_prefix_len,
            ));
            intake.forget_job(&events);
            return false;
        }

        true
    }

    /// Flush any deferred capture commit on `lane` into `lane.drafter_ctx`.
    fn flush_lane_pending_commit(&mut self, lane: &mut DecodeLane) {
        let Some(pc) = lane.pending_commit.take() else {
            return;
        };
        if pc.rows == 0 {
            return;
        }
        if let (Some(spec), Some(ctx)) = (&self.speculator, lane.drafter_ctx.as_mut()) {
            if spec
                .commit_captured(
                    &self.model,
                    ctx,
                    pc.slot_row_offset,
                    pc.rows,
                    pc.rotary_base,
                )
                .is_err()
            {
                lane.drafter_ctx = None;
            }
        }
    }

    /// Reclaim idle hot prefix-cache pages if `KvPagePool` free slots drop below `needed_pages`.
    fn reclaim_kv_pages_if_needed(&self, needed_pages: usize) {
        if self.model.kv_pool().free_pages() >= needed_pages {
            return;
        }
        if let Ok(mut cache) = self.prefix_cache.lock() {
            if !cache.enabled {
                return;
            }
            for frac in [0.25, 0.5, 1.0] {
                if self.model.kv_pool().free_pages() >= needed_pages {
                    break;
                }
                cache.evict_fraction(frac);
            }
        }
    }

    /// Advance one batched decode round across `lanes` (`1..=8`):
    /// - Handles cancellations and pending `thinking_budget` closures cleanly.
    /// - Routes eligible lanes (`<= spec_max_lanes`) through ONE batched DFlash-2
    ///   candidate-selector tree verify pass (`forward_verify_lanes_with_tail` +
    ///   `GpuSampler` + `AsyncLookupIndex` + `CB2` `draft_ahead` + Invariants A/B/C).
    /// - Routes non-speculative or `> spec_max_lanes` lanes through ONE batched
    ///   `forward_decode_batch_with` pass (`GpuSampler` 64 B readback).
    fn step_decode_round(
        &mut self,
        lanes: Vec<DecodeLane>,
        intake: &ContinuousIntake<'_>,
    ) -> Vec<DecodeLane> {
        self.reclaim_kv_pages_if_needed(lanes.len().saturating_mul(2).saturating_add(2));
        let mut active = Vec::with_capacity(lanes.len());
        let mut closures_ran = false;

        for mut lane in lanes {
            if lane.job.is_cancelled() {
                if let Some(spec) = self.speculator.as_mut() {
                    let _ = spec.invalidate_draft_ahead();
                }
                let events = Arc::clone(&lane.job.events);
                lane.job.finish(outcome_with_cached(
                    FinishReason::Cancelled,
                    lane.prompt_tokens.len(),
                    lane.generated_tokens.len(),
                    None,
                    lane.cached_prefix_len,
                ));
                intake.forget_job(&events);
                continue;
            }
            if lane
                .thinking_budget
                .as_ref()
                .is_some_and(ThinkingBudgetState::has_pending_close)
            {
                if let Some(spec) = self.speculator.as_mut() {
                    let _ = spec.invalidate_draft_ahead();
                }
                self.flush_lane_pending_commit(&mut lane);
                closures_ran = true;
                if self.inject_thinking_closure(&mut lane, intake) {
                    active.push(lane);
                }
                continue;
            }
            active.push(lane);
        }

        if active.is_empty() || closures_ran {
            return active;
        }

        let spec_max_lanes = self.speculator.as_ref().map_or(0, |s| s.spec_max_lanes);
        let can_speculate_batch = self.speculator.is_some()
            && active.len() <= spec_max_lanes
            && active.iter().all(|l| {
                l.drafter_ctx.is_some()
                    && l.gpu_sampler.can_batch_rows()
                    && l.max_tokens.saturating_sub(l.generated_tokens.len()) >= 2
                    && self.info.context.saturating_sub(l.session.seq_len()) >= 3
            });

        if can_speculate_batch {
            self.step_decode_lanes_speculative(active, intake)
        } else {
            self.step_decode_lanes_batched(active, intake)
        }
    }

    /// Batched `1`-token-per-lane decode (`1..=8` lanes in ONE shared forward pass)
    /// using `GpuSampler` (`64 B` readback) whenever dynamic penalties are inactive.
    fn step_decode_lanes_batched(
        &mut self,
        mut lanes: Vec<DecodeLane>,
        intake: &ContinuousIntake<'_>,
    ) -> Vec<DecodeLane> {
        if let Some(spec) = self.speculator.as_mut() {
            let _ = spec.invalidate_draft_ahead();
        }
        for lane in &mut lanes {
            self.flush_lane_pending_commit(lane);
        }
        #[cfg(test)]
        {
            self.decode_forwards_count += 1;
        }

        let lane_count = lanes.len();
        let all_gpu_sample = lanes.iter().all(|l| l.gpu_sampler.can_batch_rows());
        let any_drafter = lanes.iter().any(|l| l.drafter_ctx.is_some());
        let start_positions: Vec<usize> = lanes.iter().map(|l| l.session.seq_len()).collect();
        let pending_tokens: Vec<u32> = lanes.iter().map(|l| l.pending_token).collect();
        let steps: Vec<u64> = lanes.iter().map(|l| l.step).collect();

        let sampled_tokens: Result<Vec<u32>, GenerationError> = if all_gpu_sample {
            let capture_ref = if any_drafter {
                self.speculator.as_ref().map(|s| &s.capture)
            } else {
                None
            };
            let mut sess_ptrs: Vec<(&mut MuseGlimmerSession, u32)> = Vec::with_capacity(lane_count);
            let mut samp_refs: Vec<&mut sampling::Sampler> = Vec::with_capacity(lane_count);
            for (l, &tok) in lanes.iter_mut().zip(&pending_tokens) {
                sess_ptrs.push((&mut l.session, tok));
                samp_refs.push(&mut l.gpu_sampler);
            }
            let fwd_res = self.model.forward_decode_batch_with(
                &mut sess_ptrs,
                capture_ref,
                |enc, logits_buf| {
                    for (i, sampler) in samp_refs.iter_mut().enumerate() {
                        sampler.encode_draw_rows(enc, logits_buf, i, 1, steps[i])?;
                    }
                    Ok(())
                },
            );
            match fwd_res {
                Ok(()) => {
                    let mut out = Vec::with_capacity(lane_count);
                    let mut err_opt = None;
                    for lane in &lanes {
                        match lane.gpu_sampler.read_draw_rows_outcomes(1) {
                            Ok(rows) => match rows.into_iter().next() {
                                Some(Ok(tok)) => out.push(tok),
                                Some(Err(e)) => {
                                    err_opt = Some(map_gpu_error(&e));
                                    break;
                                }
                                None => {
                                    err_opt = Some(GenerationError::NoCandidates);
                                    break;
                                }
                            },
                            Err(e) => {
                                err_opt = Some(map_gpu_error(&e));
                                break;
                            }
                        }
                    }
                    match err_opt {
                        Some(err) => Err(err),
                        None => Ok(out),
                    }
                }
                Err(err) => Err(map_model_error(err)),
            }
        } else {
            let capture_ref = if any_drafter {
                self.speculator.as_ref().map(|s| &s.capture)
            } else {
                None
            };
            let mut batch_sessions: Vec<(&mut MuseGlimmerSession, u32)> = lanes
                .iter_mut()
                .zip(pending_tokens.iter().copied())
                .map(|(l, tok)| (&mut l.session, tok))
                .collect();
            match self
                .model
                .forward_decode_batch(&mut batch_sessions, capture_ref)
            {
                Ok(logits) => {
                    let vocab = self.info.vocab_size;
                    let mut out = Vec::with_capacity(lane_count);
                    let mut err_opt = None;
                    for (i, lane) in lanes.iter().enumerate() {
                        let row = &logits[i * vocab..(i + 1) * vocab];
                        match sample_cpu(&SampleCpuInput {
                            logits: row,
                            counts: &lane.counts,
                            banned: &lane.banned,
                            params: to_sampler_params(lane.sampling),
                            seed: lane.seed,
                            step: lane.step,
                        }) {
                            Ok(tok) => out.push(tok),
                            Err(ReferenceError::NoCandidates) => {
                                err_opt = Some(GenerationError::NoCandidates);
                                break;
                            }
                        }
                    }
                    match err_opt {
                        Some(err) => Err(err),
                        None => Ok(out),
                    }
                }
                Err(err) => Err(map_model_error(err)),
            }
        };

        let tokens = match sampled_tokens {
            Ok(t) => t,
            Err(err) => {
                let msg = err.to_string();
                let is_no_cand = matches!(err, GenerationError::NoCandidates);
                for lane in lanes {
                    let events = Arc::clone(&lane.job.events);
                    let lane_err = if is_no_cand {
                        GenerationError::NoCandidates
                    } else {
                        GenerationError::Device(msg.clone())
                    };
                    lane.job.fail(lane_err);
                    intake.forget_job(&events);
                }
                return Vec::new();
            }
        };

        // Commit 1 captured row per lane when drafter is active.
        if any_drafter {
            for (i, lane) in lanes.iter_mut().enumerate() {
                if let (Some(spec), Some(ctx)) = (&self.speculator, lane.drafter_ctx.as_mut()) {
                    if spec
                        .commit_captured(&self.model, ctx, i, 1, start_positions[i] as u64)
                        .is_err()
                    {
                        lane.drafter_ctx = None;
                    }
                }
            }
        }

        let mut surviving = Vec::with_capacity(lane_count);
        for (mut lane, tok) in lanes.into_iter().zip(tokens) {
            lane.step += 1;
            if self.emit_decoded_token(&mut lane, tok, intake) {
                surviving.push(lane);
            }
        }
        surviving
    }

    /// Batched multi-lane DFlash-2 candidate-selector tree verification
    /// (`1..=spec_max_lanes` lanes in ONE shared forward pass) with:
    /// - Per-lane `AsyncLookupIndex` suffix-lookup grafting (banned-token coherent)
    /// - `VerifyBudget` + `MeasuredStepCurve` cross-lane row allocation
    /// - `CB2` `draft_ahead` tail overlap (`GENIE_DISABLE_DRAFT_AHEAD=1` opt-out)
    /// - `GpuSampler` (`64 B` readback for both greedy & lossless SpecInfer stochastic)
    /// - Invariants A, B, C + identity-prefix compaction elision + `thinking_budget` truncation.
    fn step_decode_lanes_speculative(
        &mut self,
        mut lanes: Vec<DecodeLane>,
        intake: &ContinuousIntake<'_>,
    ) -> Vec<DecodeLane> {
        #[cfg(test)]
        {
            self.decode_forwards_count += 1;
        }

        let lane_count = lanes.len();
        let snap_positions: Vec<usize> = lanes.iter().map(|l| l.session.seq_len()).collect();
        let next_lane_ids: Vec<u64> = lanes.iter().map(|l| l.lane_id).collect();
        let next_anchors: Vec<u32> = lanes.iter().map(|l| l.pending_token).collect();
        let lane_is_greedy: Vec<bool> = lanes
            .iter()
            .map(|l| l.sampling.temperature <= 0.0)
            .collect();
        let remaining_vec: Vec<usize> = lanes
            .iter()
            .map(|l| l.max_tokens.saturating_sub(l.generated_tokens.len()))
            .collect();
        let max_draft_caps: Vec<usize> = lanes
            .iter()
            .zip(&remaining_vec)
            .map(|(l, &rem)| {
                let room = self.info.context.saturating_sub(l.session.seq_len());
                rem.saturating_sub(1).min(room.saturating_sub(2)).min(15)
            })
            .collect();
        let any_pending_commit = lanes.iter().any(|l| l.pending_commit.is_some());

        // 1. Query each lane's `AsyncLookupIndex`, coherently masking `lane.banned` (incl. masked EOS).
        let suffix_matches: Vec<Option<spec::lookup::SuffixMatch>> = lanes
            .iter_mut()
            .enumerate()
            .map(|(i, lane)| {
                let cap = max_draft_caps[i];
                if cap == 0 {
                    return None;
                }
                let idx = lane.lookup_index.poll_ready();
                let mut m = idx.longest_suffix_match_with_anchor(lane.pending_token, cap)?;
                if !lane.banned.is_empty() {
                    if let Some(pos) = m.proposals.iter().position(|t| lane.banned.contains(t)) {
                        if pos == 0 {
                            return None;
                        }
                        m.proposals.truncate(pos);
                    }
                }
                Some(m)
            })
            .collect();

        // 2. Draft calibrated `ScoredDraftTree`s (consuming in-flight `CB2` `draft_ahead` when valid).
        let scored_trees_res: Result<Vec<ScoredDraftTree>, GenerationError> = (|| {
            let spec = self.speculator.as_mut().expect("checked above");
            let block_size = spec.drafter.geometry().block_size;
            let sel = spec.drafter.selector_geometry();
            let active_slots = max_draft_caps
                .iter()
                .copied()
                .max()
                .unwrap_or(1)
                .clamp(1, sel.positions.min(block_size.saturating_sub(1).max(1)));
            let greedy_calib = spec.calibration_tracker.calibration();
            let sampled_calib = spec.sampled_calibration;
            // Check whether an in-flight `CB2` `draft_ahead` matches this cycle cleanly.
            let mut continued_da: Option<DraftAheadState> = None;
            if let Some(mut pending) = spec.draft_ahead.take() {
                let zero_aborts = vec![false; lane_count];
                let bs_ready = spec.batch_max_lanes >= lane_count && spec.batch_scratch.is_some();
                let mut matches = draft_ahead_enabled()
                    && !any_pending_commit
                    && bs_ready
                    && pending.state.active_slots() == active_slots
                    && pending.host_next_anchors == next_anchors
                    && pending
                        .state
                        .matches_next_cycle_host(&next_lane_ids, &zero_aborts);
                if matches && pending.state.is_completed() {
                    matches = pending
                        .state
                        .matches_next_cycle(
                            &next_lane_ids,
                            &pending.host_kept_counts,
                            &pending.host_next_anchors,
                            &zero_aborts,
                        )
                        .map_err(|e| GenerationError::Device(e.to_string()))?;
                }
                if matches {
                    continued_da = Some(pending.state);
                } else {
                    pending
                        .state
                        .wait_idle()
                        .map_err(|e| GenerationError::Device(e.to_string()))?;
                }
            }

            if continued_da.is_none() && lane_count > 1 {
                let _ = spec.ensure_batch_scratch(self.model.device(), lane_count)?;
            }

            let lookup_chains: Vec<Option<LookupChain<'_>>> = suffix_matches
                .iter()
                .map(|opt| {
                    opt.as_ref().map(|m| {
                        LookupChain::with_acceptance(
                            m.match_tokens,
                            m.proposals.as_slice(),
                            &spec.lookup_acceptance,
                        )
                    })
                })
                .collect();

            let vocab = spec
                .borrow_vocabulary(&self.model)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            if let Some(da_state) = continued_da {
                // Stage 2 of `draft_ahead`: skip KV commit + all 5 drafter layers!
                let bs = spec.batch_scratch.as_ref().expect("checked bs_ready");
                let enc = self
                    .model
                    .device()
                    .encode()
                    .map_err(|e| map_gpu_error(&e))?;
                let prepared = spec
                    .drafter
                    .encode_continue_draft_ahead_head_and_select(&enc, bs, &da_state, &vocab, None)
                    .map_err(|e| {
                        GenerationError::Device(format!("draft_ahead continue failed: {e}"))
                    })?;
                enc.finish().map_err(|e| map_gpu_error(&e))?;
                let per_lane = spec
                    .drafter
                    .read_batch_tree_scores(bs, &prepared)
                    .map_err(|e| {
                        GenerationError::Device(format!("draft_ahead readback failed: {e}"))
                    })?;
                let top_k = sel.candidates;
                return Ok(per_lane
                    .into_iter()
                    .enumerate()
                    .map(|(l, (ids, scores))| {
                        let lk = lookup_chains[l];
                        let cap_limit =
                            (active_slots * top_k).max(lk.map_or(0, |c| c.proposals.len()));
                        let max_nodes = max_draft_caps[l].min(spec.max_proposals).min(cap_limit);
                        best_first_scored_tree_with_lookup(
                            next_anchors[l],
                            &ids,
                            &scores,
                            active_slots,
                            top_k,
                            max_nodes,
                            greedy_calib,
                            lk,
                        )
                        .with_sampled_calibration(sampled_calib)
                    })
                    .collect());
            }

            if lane_count == 1 {
                let pending_rows = lanes[0].pending_commit.take().map_or(0, |c| c.rows);
                let mut block = vec![spec.mask_token_id; block_size];
                block[0] = next_anchors[0];
                spec.scratch
                    .write_validated_tokens(&block, spec.drafter.geometry().vocab_size)
                    .map_err(|e| {
                        GenerationError::Device(format!("dflash2 token write failed: {e}"))
                    })?;
                let cap_ref = MuseGlimmerSpeculator::capture_slots_ref(&spec.capture);
                let enc = self
                    .model
                    .device()
                    .encode()
                    .map_err(|e| map_gpu_error(&e))?;
                let ctx = lanes[0].drafter_ctx.as_mut().expect("checked above");
                spec.drafter
                    .encode_commit_and_draft_tree_scores_from_slots(
                        &enc,
                        &mut spec.scratch,
                        ctx,
                        (pending_rows > 0).then_some(cap_ref),
                        pending_rows,
                        &vocab,
                        snap_positions[0] as u64,
                        block_size,
                    )
                    .map_err(|e| GenerationError::Device(format!("dflash2 draft failed: {e}")))?;
                enc.finish().map_err(|e| map_gpu_error(&e))?;
                let max_nodes = max_draft_caps[0].min(spec.max_proposals);
                let scored = spec
                    .drafter
                    .read_scored_draft_tree(
                        &spec.scratch,
                        next_anchors[0],
                        max_nodes,
                        greedy_calib,
                        lookup_chains[0],
                    )
                    .map_err(|e| GenerationError::Device(format!("dflash2 readback failed: {e}")))?
                    .with_sampled_calibration(sampled_calib);
                Ok(vec![scored])
            } else {
                let draft_blocks: Vec<Vec<u32>> = next_anchors
                    .iter()
                    .map(|&a| {
                        let mut blk = vec![spec.mask_token_id; block_size];
                        blk[0] = a;
                        blk
                    })
                    .collect();
                let max_nodes_per_lane: Vec<usize> = max_draft_caps
                    .iter()
                    .map(|&c| c.min(spec.max_proposals))
                    .collect();
                let cap_ref = MuseGlimmerSpeculator::capture_slots_ref(&spec.capture);
                let bs = spec.batch_scratch.as_mut().expect("allocated above");
                let mut batch_lanes: Vec<BatchDraftLane<'_>> = lanes
                    .iter_mut()
                    .enumerate()
                    .map(|(i, l)| BatchDraftLane {
                        context: l.drafter_ctx.as_mut().expect("checked above"),
                        pending_commit: l.pending_commit.take().filter(|c| c.rows > 0),
                        tokens: &draft_blocks[i],
                        rotary_position: snap_positions[i] as u64,
                        allow_vocab_subset: false,
                    })
                    .collect();
                let trees = spec
                    .drafter
                    .commit_and_draft_scored_trees_batch_with_lookup_from_slots(
                        bs,
                        Some(cap_ref),
                        &mut [],
                        &mut batch_lanes,
                        &vocab,
                        &max_nodes_per_lane,
                        greedy_calib,
                        &lookup_chains,
                    )
                    .map_err(|e| {
                        GenerationError::Device(format!("dflash2 batch draft failed: {e}"))
                    })?;
                Ok(trees
                    .into_iter()
                    .map(|t| t.with_sampled_calibration(sampled_calib))
                    .collect())
            }
        })();

        let scored_trees = match scored_trees_res {
            Ok(t) => t,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Engine,
                    model = MODEL_TYPE,
                    "falling back to batched decode after DFlash-2 draft error: {err}"
                );
                for l in &mut lanes {
                    l.drafter_ctx = None;
                    l.pending_commit = None;
                }
                return self.step_decode_lanes_batched(lanes, intake);
            }
        };

        // 3. Allocate cross-lane verify budgets via `VerifyBudget` (`MeasuredStepCurve`).
        let sample_cfgs: Vec<Option<DraftSampleConfig>> = lanes
            .iter()
            .enumerate()
            .map(|(i, l)| {
                (!lane_is_greedy[i]).then_some(DraftSampleConfig {
                    temperature: l.sampling.temperature,
                    top_k: l.sampling.top_k,
                    top_p: l.sampling.top_p,
                    min_p: l.sampling.min_p,
                    seed: l.seed,
                    step_base: l.step,
                })
            })
            .collect();
        let est_vecs: Vec<Vec<f32>> = scored_trees
            .iter()
            .enumerate()
            .map(|(i, st)| {
                let cap = max_draft_caps[i].min(st.max_drafted());
                match sample_cfgs[i] {
                    Some(cfg) => st.stochastic_node_estimates(cfg, cap),
                    None => {
                        let e = st.node_estimates();
                        e[..e.len().min(cap)].to_vec()
                    }
                }
            })
            .collect();
        let allocated_proposals: Vec<usize> = {
            let spec = self.speculator.as_mut().expect("checked above");
            if let Some(explicit) = spec.explicit_max_proposals {
                let per_lane_cap = (64 / lane_count).saturating_sub(1).min(15);
                max_draft_caps
                    .iter()
                    .enumerate()
                    .map(|(i, &cap)| {
                        explicit
                            .min(cap)
                            .min(per_lane_cap)
                            .min(scored_trees[i].max_drafted())
                    })
                    .collect()
            } else {
                let inputs: Vec<LaneVerifyInput<'_>> = est_vecs
                    .iter()
                    .enumerate()
                    .map(|(i, est)| LaneVerifyInput {
                        estimates: est.as_slice(),
                        max_proposals: max_draft_caps[i].min(spec.max_proposals),
                        remaining_tokens: Some(remaining_vec[i]),
                    })
                    .collect();
                let plan =
                    spec.verify_budget
                        .allocate_with_contexts(&inputs, lane_count, &snap_positions);
                plan.proposals_per_lane
            }
        };

        // 4. Materialize per-lane candidate trees (pruning any `lane.banned` nodes coherently!).
        enum LaneTreePlan {
            Greedy {
                tree: DraftTree,
                anc_masks: Vec<u32>,
                new_to_raw: Vec<usize>,
            },
            Stochastic {
                sampled: SampledDraftTree,
                anc_masks: Vec<u32>,
                spec_nodes: Vec<SpecTreeNode>,
                steps: Vec<u64>,
            },
        }

        let mut plans: Vec<LaneTreePlan> = Vec::with_capacity(lane_count);
        for (i, lane) in lanes.iter().enumerate() {
            let keep = allocated_proposals[i];
            if lane_is_greedy[i] {
                let (raw_tree, raw_to_orig) = scored_trees[i].to_tree_with_labels(keep);
                let (tree, pruned_to_raw) = prune_banned_draft_tree(&raw_tree, &lane.banned);
                let new_to_raw: Vec<usize> = pruned_to_raw
                    .into_iter()
                    .map(|old_idx| raw_to_orig[old_idx])
                    .collect();
                let anc_masks = tree.ancestor_masks();
                plans.push(LaneTreePlan::Greedy {
                    tree,
                    anc_masks,
                    new_to_raw,
                });
            } else {
                let cfg = sample_cfgs[i].expect("stochastic lane has cfg");
                let raw_sampled = scored_trees[i].to_stochastic_tree(keep, cfg);
                let sampled = prune_banned_sampled_tree(&raw_sampled, &lane.banned);
                let anc_masks = sampled.tree.ancestor_masks();
                let (spec_nodes, steps) = sampled_tree_to_spec_nodes(&sampled, lane.step);
                plans.push(LaneTreePlan::Stochastic {
                    sampled,
                    anc_masks,
                    spec_nodes,
                    steps,
                });
            }
        }

        let mut row_offsets = Vec::with_capacity(lane_count);
        let mut widths = Vec::with_capacity(lane_count);
        let mut total_rows = 0usize;
        for plan in &plans {
            let w = match plan {
                LaneTreePlan::Greedy { tree, .. } => tree.width(),
                LaneTreePlan::Stochastic { sampled, .. } => sampled.width(),
            };
            row_offsets.push(total_rows);
            widths.push(w);
            total_rows += w;
        }
        let max_w = widths.iter().copied().max().unwrap_or(1);

        // 5. Prepare optional `CB2` `draft_ahead` tail overlap (skips KV commit + 5 drafter layers on next round!).
        let sampler_bufs: Vec<(Buffer, Buffer, Option<Buffer>)> = lanes
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let chosen = l.gpu_sampler.batch_draw_output_buffer().clone();
                let valid = l.gpu_sampler.batch_draw_valid_buffer().clone();
                let accepted = (!lane_is_greedy[i])
                    .then(|| l.gpu_sampler.spec_tree_output_buffers().0.clone());
                (chosen, valid, accepted)
            })
            .collect();
        let sampler_bufs_fit = sampler_bufs.iter().enumerate().all(|(i, (c, v, a))| {
            let need = widths[i].saturating_mul(256);
            c.len() >= need && v.len() >= need && a.as_ref().is_none_or(|buf| buf.len() >= need)
        });
        let round_uses_tree = plans.iter().any(|p| match p {
            LaneTreePlan::Greedy { tree, .. } => !tree.is_chain(),
            LaneTreePlan::Stochastic { sampled, .. } => !sampled.is_chain(),
        });
        let launch_draft_ahead = {
            let spec = self.speculator.as_ref().expect("checked above");
            let block_size = spec.drafter.geometry().block_size;
            draft_ahead_enabled()
                && spec.drafter.weights().is_some()
                && block_size > 1
                && (1..=DRAFT_AHEAD_MAX_LANES).contains(&lane_count)
                && (1..=DRAFT_AHEAD_MAX_WIDTH).contains(&max_w)
                && self.eos_token_ids.len() <= DRAFT_AHEAD_MAX_EOS_IDS
                && sampler_bufs_fit
                && lanes
                    .iter()
                    .enumerate()
                    .all(|(i, l)| l.thinking_budget.is_none() && remaining_vec[i] > widths[i])
                && self
                    .model
                    .device()
                    .max_threads_per_threadgroup(DRAFT_AHEAD_PREPARE_KERNEL)
                    .is_some()
        };

        if launch_draft_ahead {
            let spec = self.speculator.as_mut().expect("checked above");
            let _ = spec.ensure_batch_scratch(self.model.device(), lane_count);
            let mut tok_host = vec![0u32; lane_count * DRAFT_SELECT_MAX_WIDTH];
            let mut par_host = vec![0u32; lane_count * DRAFT_SELECT_MAX_WIDTH];
            let mut wid_host = vec![0u32; lane_count];
            for (i, plan) in plans.iter().enumerate() {
                let (toks, pars) = match plan {
                    LaneTreePlan::Greedy { tree, .. } => (&tree.tokens, &tree.parent),
                    LaneTreePlan::Stochastic { sampled, .. } => {
                        (&sampled.tree.tokens, &sampled.tree.parent)
                    }
                };
                wid_host[i] = toks.len() as u32;
                let base = i * DRAFT_SELECT_MAX_WIDTH;
                for (r, (&t, &p)) in toks.iter().zip(pars.iter()).enumerate() {
                    tok_host[base + r] = t;
                    par_host[base + r] = p as u32;
                }
            }
            let tok_bytes: Vec<u8> = tok_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let par_bytes: Vec<u8> = par_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let wid_bytes: Vec<u8> = wid_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let _ = spec.da_verify_tokens.clone().write_range(0, &tok_bytes);
            let _ = spec.da_verify_parent.clone().write_range(0, &par_bytes);
            let _ = spec.da_verify_width.clone().write_range(0, &wid_bytes);
        }

        // 6. Execute ONE shared target verify pass (`CB1`) + `GpuSampler` + optional overlapping `CB2` `draft_ahead`!
        let verify_t0 = Instant::now();
        let eos_ids_vec = self.eos_token_ids.clone();
        let ignore_eos_vec: Vec<bool> = lanes.iter().map(|l| l.ignore_eos).collect();
        let step_bases: Vec<u64> = lanes.iter().map(|l| l.step).collect();
        let max_retained_vec: Vec<usize> = remaining_vec.clone();
        let batch_active_slots = {
            let spec = self.speculator.as_ref().expect("checked above");
            let block_size = spec.drafter.geometry().block_size;
            let sel = spec.drafter.selector_geometry();
            max_draft_caps
                .iter()
                .copied()
                .max()
                .unwrap_or(1)
                .clamp(1, sel.positions.min(block_size.saturating_sub(1).max(1)))
        };

        let mut verify_lanes: Vec<MuseGlimmerVerifyLane<'_>> = Vec::with_capacity(lane_count);
        let mut samp_refs: Vec<&mut sampling::Sampler> = Vec::with_capacity(lane_count);
        let mut drafter_ctx_refs: Vec<&DrafterContext> = Vec::with_capacity(lane_count);
        for (lane, plan) in lanes.iter_mut().zip(plans.iter()) {
            let (token_ids, depths, anc_masks) = match plan {
                LaneTreePlan::Greedy {
                    tree, anc_masks, ..
                } => (
                    tree.tokens.as_slice(),
                    tree.depths.as_slice(),
                    anc_masks.as_slice(),
                ),
                LaneTreePlan::Stochastic {
                    sampled, anc_masks, ..
                } => (
                    sampled.tree.tokens.as_slice(),
                    sampled.tree.depths.as_slice(),
                    anc_masks.as_slice(),
                ),
            };
            verify_lanes.push(MuseGlimmerVerifyLane {
                session: &mut lane.session,
                token_ids,
                depths,
                anc_masks,
            });
            samp_refs.push(&mut lane.gpu_sampler);
            drafter_ctx_refs.push(lane.drafter_ctx.as_ref().expect("checked above"));
        }

        let MuseGlimmerSpeculator {
            drafter,
            capture,
            batch_scratch,
            da_verify_tokens,
            da_verify_parent,
            da_verify_width,
            ..
        } = self.speculator.as_mut().expect("checked above");
        let cap_slots = MuseGlimmerSpeculator::capture_slots_ref(capture);
        let verify_res = self.model.forward_verify_lanes_with_tail(
            &mut verify_lanes,
            Some(capture),
            |_enc| Ok(()),
            |enc, logits_buf| {
                for i in 0..lane_count {
                    match &plans[i] {
                        LaneTreePlan::Greedy { .. } => {
                            samp_refs[i].encode_draw_rows(
                                enc,
                                logits_buf,
                                row_offsets[i],
                                widths[i],
                                step_bases[i],
                            )?;
                        }
                        LaneTreePlan::Stochastic {
                            spec_nodes, steps, ..
                        } => {
                            samp_refs[i].encode_spec_tree_reject_rows(
                                enc,
                                logits_buf,
                                row_offsets[i],
                                spec_nodes,
                                steps,
                            )?;
                        }
                    }
                }
                Ok(())
            },
            |model| {
                if !launch_draft_ahead {
                    return Ok(None);
                }
                let vocab = borrow_muse_glimmer_vocabulary(model)
                    .map_err(|e| GpuError::Encode(e.to_string()))?;
                let bs = batch_scratch.as_mut().expect("allocated before CB1");
                let da_lanes: Vec<DraftAheadLaneInput<'_>> = (0..lane_count)
                    .map(|i| DraftAheadLaneInput {
                        lane_id: next_lane_ids[i],
                        context: drafter_ctx_refs[i],
                        snap_pos: snap_positions[i],
                        verify_row_offset: row_offsets[i],
                        verify_token_offset: i * DRAFT_SELECT_MAX_WIDTH,
                        fixed_width: widths[i],
                        max_retained: max_retained_vec[i],
                        is_stochastic: !lane_is_greedy[i],
                        is_tree: round_uses_tree,
                        ignore_eos: ignore_eos_vec[i],
                        sampler_chosen: &sampler_bufs[i].0,
                        sampler_valid: &sampler_bufs[i].1,
                        sampler_accepted: sampler_bufs[i].2.as_ref(),
                    })
                    .collect();
                let da_cfg = DraftAheadTailConfig {
                    verify_tokens: da_verify_tokens,
                    verify_parent: round_uses_tree.then_some(da_verify_parent),
                    verify_width: da_verify_width,
                    eos_ids: &eos_ids_vec,
                    max_commit_rows: max_w,
                    active_slots: batch_active_slots,
                };
                let state = drafter
                    .encode_draft_ahead_layers_tail_from_slots(
                        bs, cap_slots, &da_lanes, &da_cfg, &vocab,
                    )
                    .map_err(|e| GpuError::Encode(e.to_string()))?;
                Ok(Some(state))
            },
        );
        let verify_us = verify_t0.elapsed().as_secs_f64() * 1_000_000.0;
        drop(verify_lanes);
        drop(samp_refs);
        drop(drafter_ctx_refs);

        let new_draft_ahead = match verify_res {
            Ok(da) => da,
            Err(err) => {
                let msg = map_model_error(err).to_string();
                for lane in lanes {
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(GenerationError::Device(msg.clone()));
                    intake.forget_job(&events);
                }
                return Vec::new();
            }
        };

        // 7. Read back 64-byte `GpuSampler` outcomes, walk accepted tree paths,
        //    and apply `thinking_budget` truncation before committing KV/SWA/drafter!
        let mut lane_kept_indices: Vec<Vec<u32>> = Vec::with_capacity(lane_count);
        let mut lane_emitted: Vec<Vec<u32>> = Vec::with_capacity(lane_count);
        let mut lane_failed: Vec<Option<GenerationError>> = (0..lane_count).map(|_| None).collect();
        let mut host_kept_counts = Vec::with_capacity(lane_count);
        let mut host_next_anchors = Vec::with_capacity(lane_count);

        type TreeWalkResult = Result<(Vec<u32>, Vec<u32>, Vec<u32>), GenerationError>;
        for i in 0..lane_count {
            let walk_res: TreeWalkResult = match &plans[i] {
                LaneTreePlan::Greedy { tree, .. } => {
                    match lanes[i].gpu_sampler.read_draw_rows_outcomes(widths[i]) {
                        Ok(rows) => {
                            let mut drawn = Vec::with_capacity(rows.len());
                            let mut err = None;
                            for res in rows {
                                match res {
                                    Ok(tok) => drawn.push(tok),
                                    Err(e) => {
                                        err = Some(map_gpu_error(&e));
                                        break;
                                    }
                                }
                            }
                            if let Some(e) = err {
                                Err(e)
                            } else {
                                let (acc, emit) = walk_greedy_tree(
                                    tree,
                                    &drawn,
                                    &self.eos_token_ids,
                                    lanes[i].ignore_eos,
                                );
                                Ok((acc, emit, drawn))
                            }
                        }
                        Err(e) => Err(map_gpu_error(&e)),
                    }
                }
                LaneTreePlan::Stochastic {
                    sampled,
                    spec_nodes,
                    ..
                } => match lanes[i]
                    .gpu_sampler
                    .read_spec_tree_reject_outcomes(spec_nodes)
                {
                    Ok(outcomes) => {
                        match walk_stochastic_tree(
                            sampled,
                            &outcomes,
                            &self.eos_token_ids,
                            lanes[i].ignore_eos,
                        ) {
                            Ok((acc, emit)) => {
                                let target_next: Vec<u32> = outcomes
                                    .iter()
                                    .map(|o| match *o {
                                        SpecTreeNodeOutcome::AcceptedChild(c) => {
                                            sampled.tree.tokens[c]
                                        }
                                        SpecTreeNodeOutcome::RejectedBonus(t) => t,
                                        SpecTreeNodeOutcome::NoCandidates => 0,
                                    })
                                    .collect();
                                Ok((acc, emit, target_next))
                            }
                            Err(e) => Err(e),
                        }
                    }
                    Err(e) => Err(map_gpu_error(&e)),
                },
            };

            match walk_res {
                Ok((mut kept_idx, mut emitted, target_next)) => {
                    // Feed online acceptance calibration & suffix-lookup feedback.
                    if let Some(spec) = self.speculator.as_mut() {
                        let acc_usize: Vec<usize> = kept_idx.iter().map(|&r| r as usize).collect();
                        match &plans[i] {
                            LaneTreePlan::Greedy {
                                tree, new_to_raw, ..
                            } => {
                                let labels = scored_trees[i].collect_labels(
                                    tree,
                                    new_to_raw,
                                    &acc_usize,
                                    &target_next,
                                );
                                spec.calibration_tracker.observe_cycle(&labels);
                            }
                            LaneTreePlan::Stochastic { sampled, .. } => {
                                for obs in sampled.collect_lookup_observations(&emitted) {
                                    spec.lookup_acceptance.observe(obs);
                                }
                            }
                        }
                    }

                    // Truncate at `thinking_budget` boundary BEFORE KV/SWA/drafter commit!
                    let budget_keep = lanes[i]
                        .thinking_budget
                        .as_ref()
                        .map_or(emitted.len(), |tb| tb.preview_keep_len(&emitted));
                    let max_emit = remaining_vec[i].min(budget_keep.max(1));
                    emitted.truncate(max_emit.max(1));
                    let kept_len = emitted.len().min(kept_idx.len()).max(1);
                    kept_idx.truncate(kept_len);

                    host_kept_counts.push(kept_idx.len());
                    host_next_anchors.push(*emitted.last().unwrap_or(&lanes[i].pending_token));
                    lane_kept_indices.push(kept_idx);
                    lane_emitted.push(emitted);
                }
                Err(err) => {
                    host_kept_counts.push(1);
                    host_next_anchors.push(lanes[i].pending_token);
                    lane_kept_indices.push(vec![0]);
                    lane_emitted.push(Vec::new());
                    lane_failed[i] = Some(err);
                }
            }
        }

        // Feed target verify latency back to `VerifyBudget`.
        if let Some(spec) = self.speculator.as_mut() {
            let lane_rows_vec: Vec<usize> = widths.clone();
            spec.verify_budget.observe_step_with_contexts(
                &lane_rows_vec,
                &snap_positions,
                verify_us,
            );
        }

        // 8. Invariant B: SWA + Global KV compaction with identity-prefix elision (`0` dispatches, `0` CBs!).
        let any_non_prefix = lane_kept_indices
            .iter()
            .enumerate()
            .any(|(i, k)| lane_failed[i].is_none() && !is_identity_prefix(k));
        if any_non_prefix {
            match self.model.device().encode() {
                Ok(enc) => {
                    for i in 0..lane_count {
                        if lane_failed[i].is_some() {
                            continue;
                        }
                        if let Err(err) = lanes[i].session.encode_compact_tree(
                            &enc,
                            snap_positions[i],
                            &lane_kept_indices[i],
                        ) {
                            lane_failed[i] = Some(map_model_error(err));
                        }
                    }
                    if let Err(err) = enc.finish() {
                        for slot in &mut lane_failed {
                            if slot.is_none() {
                                *slot = Some(map_gpu_error(&err));
                            }
                        }
                    }
                }
                Err(err) => {
                    for slot in &mut lane_failed {
                        if slot.is_none() {
                            *slot = Some(map_gpu_error(&err));
                        }
                    }
                }
            }
        } else {
            // Identity prefix on every lane: 0 GPU dispatches, 0 CBs — just `truncate_to`!
            for i in 0..lane_count {
                if lane_failed[i].is_none() {
                    let target_len = snap_positions[i] + lane_kept_indices[i].len();
                    if let Err(err) = lanes[i].session.truncate_to(target_len) {
                        lane_failed[i] = Some(map_model_error(err));
                    }
                }
            }
        }

        // 9. Emit tokens across all lanes and determine whether `CB2` `draft_ahead` stays clean.
        let mut surviving: Vec<(usize, DecodeLane)> = Vec::with_capacity(lane_count);
        let mut lane_early_stopped = vec![false; lane_count];
        for (i, mut lane) in lanes.into_iter().enumerate() {
            if let Some(err) = lane_failed[i].take() {
                lane_early_stopped[i] = true;
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(err);
                intake.forget_job(&events);
                continue;
            }
            let emitted = std::mem::take(&mut lane_emitted[i]);
            let emitted_len = emitted.len();
            let mut alive = true;
            let mut emitted_count = 0usize;
            for tok in emitted {
                lane.step += 1;
                emitted_count += 1;
                if !self.emit_decoded_token(&mut lane, tok, intake) {
                    alive = false;
                    break;
                }
                if lane
                    .thinking_budget
                    .as_ref()
                    .is_some_and(ThinkingBudgetState::has_pending_close)
                {
                    lane_early_stopped[i] = true;
                    break;
                }
            }
            if !alive || emitted_count < emitted_len {
                lane_early_stopped[i] = true;
            }
            if alive {
                surviving.push((i, lane));
            }
        }

        // 10. Reconcile `CB2` `draft_ahead` OR compact capture slots (Invariant C) + stage `pending_commit`.
        let all_clean = surviving.len() == lane_count && lane_early_stopped.iter().all(|&b| !b);
        if let Some(mut da_state) = new_draft_ahead {
            if all_clean {
                // Happy path: `CB2` already committed `[snap_pos..snap_pos+host_kept]` and ran all 5 layers!
                for (orig_idx, lane) in &mut surviving {
                    if let Some(ctx) = lane.drafter_ctx.as_mut() {
                        ctx.committed =
                            (snap_positions[*orig_idx] + host_kept_counts[*orig_idx]) as u64;
                    }
                    lane.pending_commit = None;
                }
                if let Some(spec) = self.speculator.as_mut() {
                    spec.draft_ahead = Some(PendingDraftAhead {
                        state: da_state,
                        host_kept_counts,
                        host_next_anchors,
                    });
                }
            } else {
                // Rollback / lane exit / stop-string / thinking_close: settle `CB2` and reconcile `committed`.
                let _ = da_state.wait_idle();
                let sliding_window = self
                    .speculator
                    .as_ref()
                    .map_or(usize::MAX, |s| s.drafter.geometry().sliding_window);
                for (orig_idx, lane) in &mut surviving {
                    let snap = snap_positions[*orig_idx];
                    let host_kept = host_kept_counts[*orig_idx];
                    match da_state.read_lane_meta(*orig_idx) {
                        Ok(meta) => {
                            let gpu_kept = meta.kept_count;
                            if host_kept < gpu_kept
                                && snap.saturating_add(gpu_kept) > sliding_window
                            {
                                lane.drafter_ctx = None;
                            } else if let Some(ctx) = lane.drafter_ctx.as_mut() {
                                ctx.committed = (snap + host_kept.min(gpu_kept)) as u64;
                                if host_kept > gpu_kept {
                                    // Rare edge: host kept more than GPU predicted; disable drafter on this lane.
                                    lane.drafter_ctx = None;
                                }
                            }
                        }
                        Err(_) => {
                            lane.drafter_ctx = None;
                        }
                    }
                    lane.pending_commit = None;
                }
            }
        } else {
            // No `CB2`: compact non-prefix capture rows (Invariant C, elided on identity prefix)
            // and stage `pending_commit` so next round's draft CB fuses the commit!
            let non_prefix_caps: Vec<(usize, &[u32])> = surviving
                .iter()
                .filter_map(|(orig_idx, lane)| {
                    if lane.drafter_ctx.is_some()
                        && lane_kept_indices[*orig_idx].len() > 1
                        && !is_identity_prefix(&lane_kept_indices[*orig_idx])
                    {
                        Some((
                            row_offsets[*orig_idx],
                            lane_kept_indices[*orig_idx].as_slice(),
                        ))
                    } else {
                        None
                    }
                })
                .collect();
            if !non_prefix_caps.is_empty() {
                if let Some(spec) = self.speculator.as_ref() {
                    if let Ok(enc) = self.model.device().encode() {
                        let _ = spec
                            .capture
                            .encode_compact_tree_rows_batched(&enc, &non_prefix_caps);
                        let _ = enc.finish();
                    }
                }
            }
            for (orig_idx, lane) in &mut surviving {
                if lane.drafter_ctx.is_some() {
                    lane.pending_commit = Some(PendingCommitSpec {
                        slot_row_offset: row_offsets[*orig_idx],
                        rows: lane_kept_indices[*orig_idx].len(),
                        rotary_base: snap_positions[*orig_idx] as u64,
                    });
                }
            }
        }

        surviving.into_iter().map(|(_, l)| l).collect()
    }
}

fn convert_message_with_content(msg: &Message, content: ChatContent) -> ChatMessage {
    let tool_calls: Vec<ChatToolCall> = msg
        .tool_calls
        .iter()
        .map(|tc| ChatToolCall {
            id: Some(tc.id.clone()),
            name: tc.name.clone(),
            arguments: tc.arguments.clone(),
        })
        .collect();
    ChatMessage {
        role: convert_role(msg.role),
        content: Some(content),
        reasoning_content: msg.reasoning_content.clone(),
        tool_calls,
        name: msg.name.clone(),
        tool_call_id: msg.tool_call_id.clone(),
        recipient: None,
        end_turn: None,
    }
}

impl Resident for MuseGlimmerResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn is_lpm_enabled(&self) -> bool {
        self.prefix_cache
            .lock()
            .ok()
            .is_some_and(|cache| cache.enabled)
    }

    fn prefix_affinity(&self, request: &GenerationRequest) -> PrefixAffinity {
        let Ok(cache) = self.prefix_cache.lock() else {
            return PrefixAffinity::default();
        };
        if !cache.enabled {
            return PrefixAffinity::default();
        }
        let tokens = if let Some(raw) = &request.prompt {
            self.tokenizer.encode(raw).unwrap_or_default()
        } else {
            // Fast text-only probe for LPM grouping.
            let has_visuals = request
                .messages
                .iter()
                .any(|m| m.content.visuals().next().is_some());
            if has_visuals {
                return PrefixAffinity::default();
            }
            let effort = request
                .reasoning_effort
                .as_deref()
                .and_then(|s| ReasoningEffort::parse(s).ok())
                .unwrap_or(ReasoningEffort::Xhigh);
            let chat_msgs: Vec<ChatMessage> = request
                .messages
                .iter()
                .map(|m| {
                    let text: String = m
                        .content
                        .parts()
                        .iter()
                        .filter_map(|p| match p {
                            ContentPart::Text(t) => Some(t.as_str()),
                            ContentPart::Visual(_) => None,
                        })
                        .collect();
                    convert_message_with_content(m, ChatContent::Text(text))
                })
                .collect();
            let opts = RenderOptions {
                add_generation_prompt: true,
                reasoning_effort: effort,
                tools: convert_engine_tools_to_json(&request.tools),
                ..Default::default()
            };
            self.chat_template
                .render(&chat_msgs, &opts)
                .ok()
                .and_then(|s| self.tokenizer.encode(&s).ok())
                .unwrap_or_default()
        };
        cache.probe_affinity(&tokens)
    }

    fn on_memory_pressure(&mut self) {
        if let Ok(mut cache) = self.prefix_cache.lock() {
            cache.poll_cold(cold_unix_ms());
        }
        let Some(action) = self.memory_guard.enforce(None) else {
            return;
        };
        let fraction = match action {
            ShedAction::TrimWarn(_) => 0.5,
            ShedAction::ClearCritical(_) => 1.0,
        };
        if let Ok(mut cache) = self.prefix_cache.lock() {
            cache.evict_fraction(fraction);
        }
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
        let mut prefilling: VecDeque<PrefillLane> = VecDeque::new();
        let mut decoding: Vec<DecodeLane> = Vec::new();

        for job in first_batch {
            let events = Arc::clone(&job.events);
            if let Some(lane) = self.prepare_prefill_lane(job) {
                prefilling.push_back(lane);
            } else {
                intake.forget_job(&events);
            }
        }

        while !prefilling.is_empty() || !decoding.is_empty() {
            self.on_memory_pressure();

            // Admit newly arrived requests up to `max_concurrency`.
            let active_total = prefilling.len() + decoding.len();
            let free_slots = self.max_concurrency.saturating_sub(active_total);
            if free_slots > 0 {
                for job in intake.try_admit(self, free_slots) {
                    let events = Arc::clone(&job.events);
                    if let Some(lane) = self.prepare_prefill_lane(job) {
                        prefilling.push_back(lane);
                    } else {
                        intake.forget_job(&events);
                    }
                }
            }

            let has_decode = !decoding.is_empty();
            self.time_debt.drop_if_uncontended(has_decode);

            // Interleave EWMA-chunked prefill with active decode lanes using time debt.
            if !prefilling.is_empty() && (!has_decode || !self.time_debt.owes_decode()) {
                if let Some(mut lane) = prefilling.pop_front() {
                    let max_batch = self.model.options().max_batch_tokens;
                    let chunk_limit = if has_decode {
                        plan_contended_prefill_chunk_rows(
                            &self.prefill_tracker,
                            lane.cursor,
                            lane.prompt_tokens.len(),
                            None,
                            None,
                            MUSE_GLIMMER_MIN_CONTENDED_CHUNK_ROWS,
                            max_batch,
                            true,
                        )
                    } else {
                        max_batch
                    };

                    if let Some(decode_lane) =
                        self.step_prefill_chunk(&mut lane, chunk_limit, has_decode, intake)
                    {
                        decoding.push(decode_lane);
                    } else if lane.cursor < lane.prompt_tokens.len() && !lane.job.is_cancelled() {
                        prefilling.push_back(lane);
                    }
                }
                continue;
            }

            // Advance one batched decode round across all active decode lanes (`1..=8`).
            if !decoding.is_empty() {
                let t0 = Instant::now();
                decoding = self.step_decode_round(decoding, intake);
                let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.prefill_tracker.observe_decode_round_ms(decode_ms);
                self.time_debt.record_decode_round(decode_ms);
            }
        }
    }

    #[cfg(test)]
    fn decode_forwards(&self) -> usize {
        self.decode_forwards_count
    }

    #[cfg(test)]
    fn kv_used_pages(&self) -> usize {
        self.model.kv_pool().used_pages()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "genie-mglm-resident-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_mini_tokenizer(dir: &Path, vocab_size: usize) {
        assert!(vocab_size >= 256);
        let mut vocab = serde_json::Map::new();
        // Map ASCII printable characters + byte fallback so arbitrary English prompts encode cleanly.
        for (next_id, b) in (0u8..=255u8).enumerate() {
            if next_id >= vocab_size.saturating_sub(16) {
                break;
            }
            let ch = byte_to_gpt2_char(b);
            vocab.insert(ch.to_string(), json!(next_id as u32));
        }
        // Special tokens placed at the top of the mini vocab.
        let base_special = (vocab_size - 16) as u32;
        let specials = [
            ("<|begin_of_text|>", base_special),
            ("<|end_of_text|>", base_special + 1),
            ("<|start|>", base_special + 2),
            ("<|message|>", base_special + 3),
            ("<|eom|>", base_special + 4),
            ("<|eot|>", base_special + 5),
            ("<|patch|>", base_special + 6),
            ("<|image_start|>", base_special + 7),
            ("<|image_end|>", base_special + 8),
            ("<|video|>", base_special + 9),
            ("<|vid_start|>", base_special + 10),
            ("<|vid_end|>", base_special + 11),
            ("<|vid_frame_separator|>", base_special + 12),
            ("<|MASK|>", base_special + 13),
            ("<|pad|>", base_special + 14),
        ];
        let mut added = Vec::new();
        for (content, id) in specials {
            added.push(json!({ "id": id, "content": content, "special": true }));
        }
        let doc = json!({
            "version": "1.0",
            "normalizer": { "type": "NFC" },
            "pre_tokenizer": {
                "type": "Split",
                "pattern": { "Regex": muse_glimmer::chat::DEFAULT_SPLIT_PATTERN },
                "behavior": "Isolated"
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            },
            "added_tokens": added
        });
        std::fs::write(dir.join("tokenizer.json"), doc.to_string()).expect("write tokenizer.json");
    }

    fn byte_to_gpt2_char(b: u8) -> char {
        // Matches GPT-2 byte_to_unicode mapping used by MuseGlimmerTokenizer.
        let printable =
            (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        if printable {
            char::from(b)
        } else {
            let mut offset = 0u32;
            for x in 0u8..b {
                let p = (b'!'..=b'~').contains(&x)
                    || (0xA1..=0xAC).contains(&x)
                    || (0xAE..=0xFF).contains(&x);
                if !p {
                    offset += 1;
                }
            }
            char::from_u32(256 + offset).unwrap()
        }
    }

    #[test]
    fn detects_muse_glimmer_directory_and_rejects_other_models() {
        let dir = unique_temp_dir("detect");
        assert!(!is_muse_glimmer_directory(&dir));
        std::fs::write(
            dir.join("config.json"),
            json!({ "model_type": "qwen3_5" }).to_string(),
        )
        .unwrap();
        assert!(!is_muse_glimmer_directory(&dir));
        std::fs::write(
            dir.join("config.json"),
            json!({
                "model_type": "muse_glimmer",
                "text_config": { "model_type": "muse_glimmer_text" }
            })
            .to_string(),
        )
        .unwrap();
        assert!(is_muse_glimmer_directory(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn thinking_boundary_for_muse_glimmer_closes_to_self_into_to_user() {
        let dir = unique_temp_dir("thinking");
        write_mini_tokenizer(&dir, 300);
        let tok = MuseGlimmerTokenizer::open_dir(&dir).expect("open mini tokenizer");
        let boundary =
            MuseGlimmerResident::build_thinking_boundary(&tok).expect("build thinking boundary");
        assert!(!boundary.starts_in_thinking_by_default);

        // Prompt ends at `<|start|>assistant` (outside thinking), then model emits ` to=self<|message|>`.
        let mut state = ThinkingBudgetState::new(boundary.clone(), 2, false);
        assert!(!state.is_in_thinking());
        for &t in &boundary.open_tokens {
            let outcome = state.observe_token(t);
            assert_eq!(outcome, crate::thinking::ThinkingStepOutcome::Continue);
        }
        assert!(state.is_in_thinking());
        // Emit 2 thinking tokens -> hits budget on token 2!
        let sample_tok = tok.encode("a").unwrap()[0];
        assert_eq!(
            state.observe_token(sample_tok),
            crate::thinking::ThinkingStepOutcome::Continue
        );
        assert_eq!(
            state.observe_token(sample_tok),
            crate::thinking::ThinkingStepOutcome::TriggerClose
        );
        assert!(state.has_pending_close());
        let injected = state.take_pending_close();
        let decoded = tok.decode(&injected);
        assert_eq!(decoded, "<|eom|><|start|>assistant to=user<|message|>");
        assert!(state.is_closed());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_snapshot_checkpoints_covers_turn_boundaries_swa_strides_and_cold_page_boundary() {
        // Prompt of 5000 tokens with sliding_window = 2048, page_size = 32, and a turn at 600.
        let plan = plan_snapshot_checkpoints(5000, 0, 2048, 32, &[600, 3100]);
        let positions: Vec<usize> = plan.iter().map(|&(p, _)| p).collect();
        assert!(positions.contains(&600), "must retain turn boundary at 600");
        assert!(
            positions.contains(&2048),
            "must include periodic SWA checkpoint at 2048"
        );
        assert!(
            positions.contains(&4096),
            "must include periodic SWA checkpoint at 4096"
        );
        assert!(
            positions.contains(&4992),
            "must include deepest page-aligned ColdTier boundary (4992)"
        );
        // Must remain strictly sorted and < prompt_len.
        assert!(positions.windows(2).all(|w| w[0] < w[1]));
        assert!(positions.iter().all(|&p| p < 5000));
    }

    #[test]
    fn streaming_text_emitter_holds_back_split_stop_strings() {
        let mut em = StreamingTextEmitter::new(vec!["STOP".to_string()]);
        let (a, hit_a) = em.push_bytes(b"hello ST");
        assert_eq!(a, "hello");
        assert!(hit_a.is_none());
        let (b, hit_b) = em.push_bytes(b"OP world");
        assert_eq!(b, " ");
        assert_eq!(hit_b.as_deref(), Some("STOP"));
    }

    #[cfg(feature = "device-tests")]
    mod gpu_tests {
        use super::*;
        use crate::stream::{Stream, StreamEvent};
        use crate::{Engine, EngineConfig, GenerationRequest, PrefixCacheConfig};
        use muse_glimmer::weights::f32_to_bf16_rne;

        fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
            let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bits = ((state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
                out.push((bits * 2.0 - 1.0) * scale);
            }
            out
        }

        fn to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            out
        }

        fn write_safetensors(path: &Path, tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)]) {
            let mut header = serde_json::Map::new();
            let mut cursor = 0usize;
            let mut body = Vec::new();
            for (name, dtype, shape, data) in tensors {
                let start = cursor;
                let end = start + data.len();
                header.insert(
                    name.clone(),
                    json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, end],
                    }),
                );
                body.extend_from_slice(data);
                cursor = end;
            }
            let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
            while !(8 + hdr_bytes.len()).is_multiple_of(16) {
                hdr_bytes.push(b' ');
            }
            let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + body.len());
            file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
            file_bytes.extend_from_slice(&hdr_bytes);
            file_bytes.extend_from_slice(&body);
            std::fs::write(path, file_bytes).unwrap();
        }

        struct MiniBuildOpts {
            sliding_window: usize,
            vocab_size: usize,
            include_vision: bool,
        }

        impl Default for MiniBuildOpts {
            fn default() -> Self {
                Self {
                    sliding_window: 64,
                    vocab_size: 300,
                    include_vision: false,
                }
            }
        }

        fn build_mini_muse_glimmer_dir(tag: &str, opts: MiniBuildOpts) -> PathBuf {
            let dir = unique_temp_dir(tag);
            let h = 128usize;
            let inter = 256usize;
            let num_layers = 4usize; // 3 local sliding + 1 global full
            let q_heads = 4usize;
            let kv_heads = 2usize;
            let head_dim = 128usize;
            let q_dim = q_heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let v = opts.vocab_size;

            let base_special = (v - 16) as u32;
            let bos_id = base_special;
            let eotext_id = base_special + 1;
            let eot_id = base_special + 5;
            let img_id = base_special + 6;
            let vid_id = base_special + 9;
            let pad_id = base_special + 14;

            let v_hidden = 64usize;
            let v_inter = 128usize;
            let v_heads = 4usize;
            let v_layers = 2usize;
            let v_pos_side = 4usize;
            let v_merge = 2usize;
            let v_proj_hidden = 64usize;
            let v_out_hidden = v_hidden * v_merge * v_merge;

            let mut cfg = json!({
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "model_type": "muse_glimmer",
                "image_token_id": img_id,
                "video_token_id": vid_id,
                "out_hidden_size": v_out_hidden,
                "projector_hidden_size": v_proj_hidden,
                "projector_hidden_act": "gelu",
                "text_config": {
                    "model_type": "muse_glimmer_text",
                    "hidden_size": h,
                    "intermediate_size": inter,
                    "num_hidden_layers": num_layers,
                    "num_attention_heads": q_heads,
                    "num_key_value_heads": kv_heads,
                    "head_dim": head_dim,
                    "vocab_size": v,
                    "max_position_embeddings": 8192,
                    "sliding_window": opts.sliding_window,
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
                    "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.19611613513818404,
                    "final_logit_softcapping": 20.0,
                    "hidden_activation": "silu",
                    "attention_bias": false,
                    "tie_word_embeddings": false,
                    "bos_token_id": bos_id,
                    "eos_token_id": eotext_id,
                    "pad_token_id": pad_id
                }
            });
            if opts.include_vision {
                cfg["vision_config"] = json!({
                    "model_type": "muse_glimmer_vision",
                    "hidden_size": v_hidden,
                    "intermediate_size": v_inter,
                    "num_hidden_layers": v_layers,
                    "num_attention_heads": v_heads,
                    "patch_size": 14,
                    "patch_temporal": 2,
                    "merge_size": v_merge,
                    "pos_emb_height": v_pos_side,
                    "pos_emb_width": v_pos_side,
                    "max_position_embeddings": v_pos_side * v_pos_side,
                    "layer_norm_eps": 1e-5,
                    "hidden_act": "gelu",
                    "use_ij_pos_encoding": true,
                    "video_compression_ratio": 4,
                    "rope_parameters": { "rope_theta": 10000.0, "rope_type": "default" },
                    "layer_types": ["window_attention", "full_attention"]
                });
            }
            std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
            std::fs::write(
                dir.join("generation_config.json"),
                json!({
                    "bos_token_id": bos_id,
                    "eos_token_id": [eotext_id, eot_id],
                    "pad_token_id": pad_id,
                    "do_sample": true,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 64
                })
                .to_string(),
            )
            .unwrap();
            write_mini_tokenizer(&dir, v);

            let mut tensors = Vec::new();
            let mut push = |name: String, shape: Vec<usize>, vals: Vec<f32>| {
                tensors.push((name, "BF16", shape, to_bf16_bytes(&vals)));
            };
            push(
                "model.language_model.embed_tokens.weight".to_string(),
                vec![v, h],
                det_vec(v * h, 10, 0.2),
            );
            push(
                "lm_head.weight".to_string(),
                vec![v, h],
                det_vec(v * h, 20, 0.2),
            );
            // Final norm is unshifted (centered around 1.0).
            push(
                "model.language_model.norm.weight".to_string(),
                vec![h],
                vec![1.0f32; h],
            );

            for l in 0..num_layers {
                let p = format!("model.language_model.layers.{l}.");
                let s = 100 + l as u64 * 40;
                // Zero-centered per-layer norms (around 0.0 -> shifted +1.0 on load).
                push(
                    format!("{p}input_layernorm.weight"),
                    vec![h],
                    vec![0.0f32; h],
                );
                push(
                    format!("{p}post_attention_layernorm.weight"),
                    vec![h],
                    vec![0.0f32; h],
                );
                push(
                    format!("{p}pre_feedforward_layernorm.weight"),
                    vec![h],
                    vec![0.0f32; h],
                );
                push(
                    format!("{p}post_feedforward_layernorm.weight"),
                    vec![h],
                    vec![0.0f32; h],
                );
                push(
                    format!("{p}self_attn.q_proj.weight"),
                    vec![q_dim, h],
                    det_vec(q_dim * h, s + 1, 0.05),
                );
                push(
                    format!("{p}self_attn.k_proj.weight"),
                    vec![kv_dim, h],
                    det_vec(kv_dim * h, s + 2, 0.05),
                );
                push(
                    format!("{p}self_attn.v_proj.weight"),
                    vec![kv_dim, h],
                    det_vec(kv_dim * h, s + 3, 0.05),
                );
                push(
                    format!("{p}self_attn.gate_proj.weight"),
                    vec![q_dim, h],
                    det_vec(q_dim * h, s + 4, 0.05),
                );
                push(
                    format!("{p}self_attn.o_proj.weight"),
                    vec![h, q_dim],
                    det_vec(h * q_dim, s + 5, 0.05),
                );
                push(
                    format!("{p}mlp.gate_proj.weight"),
                    vec![inter, h],
                    det_vec(inter * h, s + 6, 0.05),
                );
                push(
                    format!("{p}mlp.up_proj.weight"),
                    vec![inter, h],
                    det_vec(inter * h, s + 7, 0.05),
                );
                push(
                    format!("{p}mlp.down_proj.weight"),
                    vec![h, inter],
                    det_vec(h * inter, s + 8, 0.05),
                );
            }

            if opts.include_vision {
                let patch_in = 2 * 3 * 14 * 14;
                push(
                    "model.vision_tower.patch_embedder.patch_embedding.weight".to_string(),
                    vec![v_hidden, patch_in],
                    det_vec(v_hidden * patch_in, 800, 0.04),
                );
                push(
                    "model.vision_tower.patch_embedder.position_embedding_table.weight".to_string(),
                    vec![v_pos_side * v_pos_side, v_hidden],
                    det_vec(v_pos_side * v_pos_side * v_hidden, 801, 0.04),
                );
                push(
                    "model.vision_tower.ln_pre.weight".to_string(),
                    vec![v_hidden],
                    vec![1.0f32; v_hidden],
                );
                push(
                    "model.vision_tower.ln_pre.bias".to_string(),
                    vec![v_hidden],
                    vec![0.0f32; v_hidden],
                );
                push(
                    "model.vision_tower.ln_post.weight".to_string(),
                    vec![v_hidden],
                    vec![1.0f32; v_hidden],
                );
                push(
                    "model.vision_tower.ln_post.bias".to_string(),
                    vec![v_hidden],
                    vec![0.0f32; v_hidden],
                );
                for l in 0..v_layers {
                    let p = format!("model.vision_tower.layers.{l}.");
                    let s = 900 + l as u64 * 30;
                    push(
                        format!("{p}norm1.weight"),
                        vec![v_hidden],
                        vec![1.0; v_hidden],
                    );
                    push(
                        format!("{p}norm1.bias"),
                        vec![v_hidden],
                        vec![0.0; v_hidden],
                    );
                    push(
                        format!("{p}attn.q_proj.weight"),
                        vec![v_hidden, v_hidden],
                        det_vec(v_hidden * v_hidden, s + 1, 0.05),
                    );
                    push(
                        format!("{p}attn.q_proj.bias"),
                        vec![v_hidden],
                        vec![0.0; v_hidden],
                    );
                    push(
                        format!("{p}attn.k_proj.weight"),
                        vec![v_hidden, v_hidden],
                        det_vec(v_hidden * v_hidden, s + 2, 0.05),
                    );
                    push(
                        format!("{p}attn.k_proj.bias"),
                        vec![v_hidden],
                        vec![0.0; v_hidden],
                    );
                    push(
                        format!("{p}attn.v_proj.weight"),
                        vec![v_hidden, v_hidden],
                        det_vec(v_hidden * v_hidden, s + 3, 0.05),
                    );
                    push(
                        format!("{p}attn.v_proj.bias"),
                        vec![v_hidden],
                        vec![0.0; v_hidden],
                    );
                    push(
                        format!("{p}attn.proj.weight"),
                        vec![v_hidden, v_hidden],
                        det_vec(v_hidden * v_hidden, s + 4, 0.05),
                    );
                    push(
                        format!("{p}attn.proj.bias"),
                        vec![v_hidden],
                        vec![0.0; v_hidden],
                    );
                    push(
                        format!("{p}norm2.weight"),
                        vec![v_hidden],
                        vec![1.0; v_hidden],
                    );
                    push(
                        format!("{p}norm2.bias"),
                        vec![v_hidden],
                        vec![0.0; v_hidden],
                    );
                    push(
                        format!("{p}mlp.fc1.weight"),
                        vec![v_inter, v_hidden],
                        det_vec(v_inter * v_hidden, s + 5, 0.05),
                    );
                    push(
                        format!("{p}mlp.fc1.bias"),
                        vec![v_inter],
                        vec![0.0; v_inter],
                    );
                    push(
                        format!("{p}mlp.fc2.weight"),
                        vec![v_hidden, v_inter],
                        det_vec(v_hidden * v_inter, s + 6, 0.05),
                    );
                    push(
                        format!("{p}mlp.fc2.bias"),
                        vec![v_hidden],
                        vec![0.0; v_hidden],
                    );
                }
                push(
                    "model.vision_adapter.fc1.weight".to_string(),
                    vec![v_proj_hidden, v_out_hidden],
                    det_vec(v_proj_hidden * v_out_hidden, 980, 0.05),
                );
                push(
                    "model.vision_adapter.fc2.weight".to_string(),
                    vec![v_proj_hidden, v_proj_hidden],
                    det_vec(v_proj_hidden * v_proj_hidden, 981, 0.05),
                );
                push(
                    "model.vision_projection.weight".to_string(),
                    vec![h, v_proj_hidden],
                    det_vec(h * v_proj_hidden, 982, 0.05),
                );
            }

            write_safetensors(&dir.join("model.safetensors"), &tensors);
            dir
        }

        fn write_mini_dflash2_drafter(dir: &Path, vocab: usize, target_layer_ids: &[usize]) {
            std::fs::create_dir_all(dir).unwrap();
            let h = 128usize;
            let inter = 256usize;
            let num_layers = 2usize;
            let q_heads = 4usize;
            let kv_heads = 2usize;
            let head_dim = 128usize;
            let q_dim = q_heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let conv_kernel_size = 2usize;
            let conv_group_size = 16usize;
            let conv_proj_out = 2 * conv_kernel_size * (h / conv_group_size);
            let selector_rank = 64usize;
            let selector_top_k = 8usize;
            let fc_in = target_layer_ids.len() * h;
            let mask_id = (vocab - 16 + 13) as u32;

            let cfg = json!({
                "architectures": ["DFlash2DraftModel"],
                "model_type": "qwen3",
                "torch_dtype": "bfloat16",
                "dtype": "bfloat16",
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_target_layers": 4,
                "vocab_size": vocab,
                "draft_vocab_size": vocab,
                "num_attention_heads": q_heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "sliding_window": 64,
                "is_causal": true,
                "has_embed_tokens": false,
                "rms_norm_eps": 1e-6,
                "rope_theta": 500000.0,
                "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
                "dflash_config": {
                    "block_size": 8,
                    "target_layer_ids": target_layer_ids,
                    "num_target_layers": 4,
                    "mask_token_id": mask_id,
                    "mask_token": "<|MASK|>",
                    "attention_mode": "gqa",
                    "conv_kernel_size": conv_kernel_size,
                    "conv_group_size": conv_group_size,
                    "selector_rank": selector_rank,
                    "selector_top_k": selector_top_k,
                    "output_multiplier": 1.0,
                    "attention_sink_bias": false
                }
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

            let mut tensors = Vec::new();
            let mut push = |name: String, shape: Vec<usize>, vals: Vec<f32>| {
                tensors.push((name, "BF16", shape, to_bf16_bytes(&vals)));
            };
            push(
                "fc.weight".into(),
                vec![h, fc_in],
                det_vec(h * fc_in, 1201, 0.04),
            );
            push("hidden_norm.weight".into(), vec![h], vec![1.0; h]);
            push("norm.weight".into(), vec![h], vec![1.0; h]);
            push(
                "candidate_selector.hidden_projection.weight".into(),
                vec![selector_rank, h],
                det_vec(selector_rank * h, 1202, 0.04),
            );
            push(
                "candidate_selector.predecessor_codebook".into(),
                vec![vocab, selector_rank],
                det_vec(vocab * selector_rank, 1203, 0.04),
            );
            push(
                "candidate_selector.successor_codebook".into(),
                vec![vocab, selector_rank],
                det_vec(vocab * selector_rank, 1204, 0.04),
            );
            for l in 0..num_layers {
                let lp = format!("layers.{l}");
                let s = 1300 + l as u64 * 40;
                push(
                    format!("{lp}.input_layernorm.weight"),
                    vec![h],
                    vec![1.0; h],
                );
                push(
                    format!("{lp}.post_attention_layernorm.weight"),
                    vec![h],
                    vec![1.0; h],
                );
                for (cname, cs) in [("attention_conv", s + 1), ("mlp_conv", s + 5)] {
                    push(
                        format!("{lp}.{cname}.base_kernel"),
                        vec![2, conv_kernel_size, h],
                        det_vec(2 * conv_kernel_size * h, cs, 0.03),
                    );
                    push(
                        format!("{lp}.{cname}.kernel_projection.weight"),
                        vec![conv_proj_out, h],
                        det_vec(conv_proj_out * h, cs + 1, 0.03),
                    );
                }
                push(
                    format!("{lp}.self_attn.q_proj.weight"),
                    vec![q_dim, h],
                    det_vec(q_dim * h, s + 10, 0.04),
                );
                push(
                    format!("{lp}.self_attn.k_proj.weight"),
                    vec![kv_dim, h],
                    det_vec(kv_dim * h, s + 11, 0.04),
                );
                push(
                    format!("{lp}.self_attn.v_proj.weight"),
                    vec![kv_dim, h],
                    det_vec(kv_dim * h, s + 12, 0.04),
                );
                push(
                    format!("{lp}.self_attn.o_proj.weight"),
                    vec![h, q_dim],
                    det_vec(h * q_dim, s + 13, 0.04),
                );
                push(
                    format!("{lp}.self_attn.q_norm.weight"),
                    vec![head_dim],
                    vec![1.0; head_dim],
                );
                push(
                    format!("{lp}.self_attn.k_norm.weight"),
                    vec![head_dim],
                    vec![1.0; head_dim],
                );
                push(
                    format!("{lp}.mlp.gate_proj.weight"),
                    vec![inter, h],
                    det_vec(inter * h, s + 14, 0.04),
                );
                push(
                    format!("{lp}.mlp.up_proj.weight"),
                    vec![inter, h],
                    det_vec(inter * h, s + 15, 0.04),
                );
                push(
                    format!("{lp}.mlp.down_proj.weight"),
                    vec![h, inter],
                    det_vec(h * inter, s + 16, 0.04),
                );
            }
            write_safetensors(&dir.join("model.safetensors"), &tensors);
        }

        fn test_prefix_cache_config(
            page_size: usize,
            salt: &str,
            cold_dir: Option<&Path>,
        ) -> PrefixCacheConfig {
            let budget = 64 * 1024 * 1024;
            PrefixCacheConfig {
                page_size,
                gdn_chunk: page_size,
                hot_bytes: budget,
                ttl_ms: 60_000,
                admission_total_bytes: budget,
                admission_session_bytes: budget,
                salt: salt.to_string(),
                cold_dir: cold_dir.map(Path::to_path_buf),
                cold_disk_quota: cold_dir.map(|_| 512 * 1024 * 1024),
            }
        }

        fn greedy_config(
            context: usize,
            max_concurrency: usize,
            prefix_cache: Option<PrefixCacheConfig>,
            speculative: Option<SpeculativeConfig>,
        ) -> EngineConfig {
            EngineConfig {
                context,
                queue_capacity: 8,
                max_concurrency,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache,
                speculative,
                disable_ane_accelerate: true,
                kv_format: KvFormat::Bf16,
                kv_pool_bytes: None,
                activation_format: crate::ActivationFormat::Bf16,
                gpu_keepalive: false,
                max_images: crate::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            }
        }

        fn collect_stream(stream: Stream) -> (String, Outcome) {
            let mut text = String::new();
            while let Some(ev) = stream.next_event() {
                match ev {
                    StreamEvent::Chunk { text: t } => text.push_str(&t),
                    StreamEvent::Done(outcome) => return (text, outcome),
                    StreamEvent::Failed(err) => panic!("unexpected stream failure: {err}"),
                }
            }
            panic!("stream ended without terminal event");
        }

        /// Minimal valid uncompressed RGB PNG generator (pure safe Rust, zero extra crates).
        fn encode_minimal_rgb_png(width: u32, height: u32, fill: [u8; 3]) -> Vec<u8> {
            fn crc32_ieee(data: &[u8]) -> u32 {
                let mut crc = 0xFFFF_FFFFu32;
                for &b in data {
                    crc ^= u32::from(b);
                    for _ in 0..8 {
                        crc = if crc & 1 != 0 {
                            (crc >> 1) ^ 0xEDB8_8320
                        } else {
                            crc >> 1
                        };
                    }
                }
                !crc
            }
            fn adler32(data: &[u8]) -> u32 {
                let mut s1 = 1u32;
                let mut s2 = 0u32;
                for &b in data {
                    s1 = (s1 + u32::from(b)) % 65521;
                    s2 = (s2 + s1) % 65521;
                }
                (s2 << 16) | s1
            }
            fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
                out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
                let start = out.len();
                out.extend_from_slice(kind);
                out.extend_from_slice(payload);
                let crc = crc32_ieee(&out[start..]);
                out.extend_from_slice(&crc.to_be_bytes());
            }

            let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
            let mut ihdr = Vec::with_capacity(13);
            ihdr.extend_from_slice(&width.to_be_bytes());
            ihdr.extend_from_slice(&height.to_be_bytes());
            ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
            push_chunk(&mut out, b"IHDR", &ihdr);

            let row_len = 1 + (width as usize) * 3;
            let mut raw = Vec::with_capacity(row_len * height as usize);
            for y in 0..height {
                raw.push(0); // filter type None
                for x in 0..width {
                    raw.push(fill[0].wrapping_add((x & 0x1F) as u8));
                    raw.push(fill[1].wrapping_add((y & 0x1F) as u8));
                    raw.push(fill[2]);
                }
            }
            // Zlib stored block(s).
            let mut zlib = vec![0x78, 0x01];
            let mut offset = 0usize;
            while offset < raw.len() {
                let chunk_len = (raw.len() - offset).min(65535);
                let is_last = offset + chunk_len == raw.len();
                zlib.push(u8::from(is_last));
                let len16 = chunk_len as u16;
                zlib.extend_from_slice(&len16.to_le_bytes());
                zlib.extend_from_slice(&(!len16).to_le_bytes());
                zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
                offset += chunk_len;
            }
            zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
            push_chunk(&mut out, b"IDAT", &zlib);
            push_chunk(&mut out, b"IEND", &[]);
            out
        }

        #[test]
        fn muse_glimmer_cold_prefill_hot_radix_hit_and_old_branch_point_parity() {
            let dir = build_mini_muse_glimmer_dir(
                "prefix_branch",
                MiniBuildOpts {
                    sliding_window: 64,
                    ..Default::default()
                },
            );
            // Long shared prompt > 3x sliding_window (240 chars => 240 single-byte tokens).
            let long_prefix: String = (0..220).map(|i| (b'a' + (i % 26) as u8) as char).collect();
            let prompt_full = format!("{long_prefix}TAIL_A");
            let prompt_hot_ext = format!("{prompt_full}_NEXT");
            // Branch point at token ~80 is > sliding_window (64) older than prompt_full (226)!
            let prompt_old_branch = format!("{}BRANCH_B", &long_prefix[..80]);

            // Cold baseline (no prefix cache) for all 3 prompts.
            let cold_eng =
                Engine::open(&dir, greedy_config(512, 1, None, None)).expect("open cold engine");
            let mut req_full = GenerationRequest::from_prompt(&prompt_full);
            req_full.max_tokens = Some(8);
            let (base_full, _) = collect_stream(cold_eng.submit(req_full).unwrap());

            let mut req_ext = GenerationRequest::from_prompt(&prompt_hot_ext);
            req_ext.max_tokens = Some(8);
            let (base_ext, _) = collect_stream(cold_eng.submit(req_ext).unwrap());

            let mut req_branch = GenerationRequest::from_prompt(&prompt_old_branch);
            req_branch.max_tokens = Some(8);
            let (base_branch, _) = collect_stream(cold_eng.submit(req_branch).unwrap());
            cold_eng.shutdown();

            // Hot RadixCache engine.
            let pcfg = test_prefix_cache_config(32, "mglm-test", None);
            let hot_eng = Engine::open(&dir, greedy_config(512, 1, Some(pcfg), None))
                .expect("open cached engine");

            // 1. Prime cache with `prompt_full` (creates periodic SWA snapshots at 64, 128, 192, 224, 226).
            let mut r1 = GenerationRequest::from_prompt(&prompt_full);
            r1.max_tokens = Some(8);
            let (out1, o1) = collect_stream(hot_eng.submit(r1).unwrap());
            assert_eq!(out1, base_full);
            assert_eq!(o1.cached_tokens, 0);

            // 2. Extend `prompt_full` -> hot hit on full prompt!
            let mut r2 = GenerationRequest::from_prompt(&prompt_hot_ext);
            r2.max_tokens = Some(8);
            let (out2, o2) = collect_stream(hot_eng.submit(r2).unwrap());
            assert!(
                o2.cached_tokens >= 200,
                "expected hot prefix hit >= 200 tokens, got {}",
                o2.cached_tokens
            );
            assert_eq!(out2, base_ext, "hot prefix hit must match cold greedy 100%");

            // 3. Branch at token 80 (146 tokens older than 226 > sliding_window 64!)
            //    Must restore periodic SWA snapshot at 64 and replay 64..88 cleanly with 100% parity!
            let mut r3 = GenerationRequest::from_prompt(&prompt_old_branch);
            r3.max_tokens = Some(8);
            let (out3, o3) = collect_stream(hot_eng.submit(r3).unwrap());
            assert_eq!(
                o3.cached_tokens, 64,
                "expected old branch point to restore closest periodic SWA snapshot at 64"
            );
            assert_eq!(
                out3, base_branch,
                "old branch point (> sliding_window) must match cold greedy 100%"
            );

            hot_eng.shutdown();
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn muse_glimmer_cold_tier_save_restore_cross_restart_and_crc_negative_control() {
            let dir = build_mini_muse_glimmer_dir(
                "cold_tier",
                MiniBuildOpts {
                    sliding_window: 64,
                    ..Default::default()
                },
            );
            let cold_dir = unique_temp_dir("cold_tier_ssd");
            // >= 2048 tokens so ColdTier MIN_RESTORE_TOKENS (2048) is reached!
            let base_text: String = (0..2060).map(|i| (b'a' + (i % 26) as u8) as char).collect();
            let prompt1 = format!("{base_text}END1");
            let prompt2 = format!("{base_text}END2");

            let pcfg1 = test_prefix_cache_config(32, "mglm-cold", Some(&cold_dir));
            let eng1 = Engine::open(&dir, greedy_config(2560, 1, Some(pcfg1), None))
                .expect("open eng1 with ColdTier");
            let mut r1 = GenerationRequest::from_prompt(&prompt1);
            r1.max_tokens = Some(6);
            let (out1, _) = collect_stream(eng1.submit(r1).unwrap());
            // Also compute expected output for `prompt2` on eng1 (or fresh cold engine).
            eng1.shutdown(); // Flushes ColdTier writes to SSD!

            // Compute cold baseline for `prompt2` with no cache.
            let base_eng =
                Engine::open(&dir, greedy_config(2560, 1, None, None)).expect("open baseline");
            let mut rb = GenerationRequest::from_prompt(&prompt2);
            rb.max_tokens = Some(6);
            let (base_out2, _) = collect_stream(base_eng.submit(rb).unwrap());
            base_eng.shutdown();

            // Reopen brand-new engine with empty RAM pointing at the same SSD ColdTier dir!
            let pcfg2 = test_prefix_cache_config(32, "mglm-cold", Some(&cold_dir));
            let eng2 = Engine::open(&dir, greedy_config(2560, 1, Some(pcfg2), None))
                .expect("reopen eng2 with ColdTier");

            // Replay prompt1: must restore >= 2048 tokens from SSD ColdTier and match `out1` 100%!
            let mut r1_re = GenerationRequest::from_prompt(&prompt1);
            r1_re.max_tokens = Some(6);
            let (out1_re, o1_re) = collect_stream(eng2.submit(r1_re).unwrap());
            assert!(
                o1_re.cached_tokens >= 2048,
                "expected SSD ColdTier restore >= 2048 tokens, got {}",
                o1_re.cached_tokens
            );
            assert_eq!(out1_re, out1, "ColdTier SSD restore drifted on prompt1");

            // Also verify branching prompt2 hits the restored prefix cleanly with 100% parity!
            let mut r2_re = GenerationRequest::from_prompt(&prompt2);
            r2_re.max_tokens = Some(6);
            let (out2_re, o2_re) = collect_stream(eng2.submit(r2_re).unwrap());
            assert!(o2_re.cached_tokens >= 2048);
            assert_eq!(
                out2_re, base_out2,
                "ColdTier SSD restore drifted on prompt2"
            );
            eng2.shutdown();

            // Negative control: versioned ColdTier binary codec MUST reject bit-flipped payload!
            let model = MuseGlimmerModel::open(
                &dir,
                MuseGlimmerRuntimeOptions {
                    max_context: 128,
                    max_batch_tokens: 64,
                    load_vision: false,
                    ..Default::default()
                },
            )
            .expect("open model for codec check");
            let mut sess = model.new_session().unwrap();
            let _ = model
                .forward_chunk(&mut sess, &[1, 2, 3, 4], None, LogitMode::None, None)
                .unwrap();
            let snap = sess.snapshot().unwrap();
            let tc = &model.config().text_config;
            let geom = SplitKvGeometry {
                global_layers: tc.global_layer_count(),
                local_layers: tc.local_layer_count(),
                page_size: model.options().page_size,
                kv_format: model.options().kv_format,
                swa_dtype: model.options().swa_dtype,
                swa_ring_capacity: sess.swa_ring_capacity(),
                kv_heads: tc.num_key_value_heads,
                head_dim: tc.head_dim,
                sliding_window: tc.sliding_window,
                drafter_tag: None,
            };
            let ckpt = MuseGlimmerCachedCheckpoint {
                tokens: vec![1, 2, 3, 4],
                session: snap,
                drafter: None,
                drafter_tag: None,
            };
            let mut encoded = ckpt.to_cold_bytes(&geom);
            assert!(
                MuseGlimmerCachedCheckpoint::from_cold_bytes(&encoded, &geom, model.kv_pool())
                    .is_ok()
            );
            encoded[20] ^= 0xFF;
            let err =
                MuseGlimmerCachedCheckpoint::from_cold_bytes(&encoded, &geom, model.kv_pool())
                    .err()
                    .expect("bit-flipped ColdTier payload must fail CRC32C check");
            assert!(err.contains("CRC32C"), "unexpected error: {err}");

            let _ = std::fs::remove_dir_all(&cold_dir);
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn muse_glimmer_continuous_batch_1_vs_concurrent_parity() {
            let dir = build_mini_muse_glimmer_dir("batch_parity", MiniBuildOpts::default());
            let p1 = "alpha beta gamma delta";
            let p2 = "one two three four five six";

            let eng1 = Engine::open(&dir, greedy_config(256, 1, None, None)).unwrap();
            let mut r1 = GenerationRequest::from_prompt(p1);
            r1.max_tokens = Some(10);
            let (b1, _) = collect_stream(eng1.submit(r1).unwrap());
            let mut r2 = GenerationRequest::from_prompt(p2);
            r2.max_tokens = Some(10);
            let (b2, _) = collect_stream(eng1.submit(r2).unwrap());
            eng1.shutdown();

            let eng4 = Engine::open(&dir, greedy_config(256, 4, None, None)).unwrap();
            let mut c1 = GenerationRequest::from_prompt(p1);
            c1.max_tokens = Some(10);
            let mut c2 = GenerationRequest::from_prompt(p2);
            c2.max_tokens = Some(10);
            let s1 = eng4.submit(c1).unwrap();
            let s2 = eng4.submit(c2).unwrap();
            let (o1, _) = collect_stream(s1);
            let (o2, _) = collect_stream(s2);
            eng4.shutdown();

            assert_eq!(o1, b1, "concurrent lane 1 drifted from c=1 baseline");
            assert_eq!(o2, b2, "concurrent lane 2 drifted from c=1 baseline");
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn muse_glimmer_thinking_budget_closure_emits_to_user_transition() {
            let dir = build_mini_muse_glimmer_dir("think_budget", MiniBuildOpts::default());
            let eng = Engine::open(&dir, greedy_config(256, 1, None, None)).unwrap();

            // Prompt already inside ` to=self<|message|>` with thinking_budget = Some(0):
            // must immediately inject `<|eom|><|start|>assistant to=user<|message|>`.
            let mut req0 = GenerationRequest::from_prompt("<|start|>assistant to=self<|message|>");
            req0.max_tokens = Some(30);
            req0.thinking_budget = Some(0);
            let (out0, _) = collect_stream(eng.submit(req0).unwrap());
            assert!(
                out0.starts_with("<|eom|><|start|>assistant to=user<|message|>"),
                "expected immediate thinking_budget=0 closure, got {out0:?}"
            );

            // Prompt inside ` to=self<|message|>` with thinking_budget = Some(2):
            // must emit 2 thinking tokens and then inject `<|eom|><|start|>assistant to=user<|message|>`.
            let mut req2 = GenerationRequest::from_prompt("<|start|>assistant to=self<|message|>");
            req2.max_tokens = Some(32);
            req2.thinking_budget = Some(2);
            let (out2, _) = collect_stream(eng.submit(req2).unwrap());
            assert!(
                out2.contains("<|eom|><|start|>assistant to=user<|message|>"),
                "expected thinking_budget=2 closure in output, got {out2:?}"
            );

            eng.shutdown();
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn muse_glimmer_dflash2_speculative_parity_swa_rollback_and_warmup_capture() {
            let dir = build_mini_muse_glimmer_dir("dflash2", MiniBuildOpts::default());
            let draft_dir = unique_temp_dir("dflash2_draft");
            write_mini_dflash2_drafter(&draft_dir, 300, &[1, 3]);

            let prompt_warmup = "The quick brown fox jumps over the lazy dog and keeps running.";
            let prompt_followup = format!("{prompt_warmup} Then it rests.");

            // 1. Baseline decode (no drafter).
            let base_eng = Engine::open(&dir, greedy_config(512, 1, None, None)).unwrap();
            let mut rb1 = GenerationRequest::from_prompt(prompt_warmup);
            rb1.max_tokens = Some(12);
            let (base_out1, _) = collect_stream(base_eng.submit(rb1).unwrap());
            let mut rb2 = GenerationRequest::from_prompt(&prompt_followup);
            rb2.max_tokens = Some(12);
            let (base_out2, _) = collect_stream(base_eng.submit(rb2).unwrap());
            base_eng.shutdown();

            // 2. Speculative DFlash-2 decode WITH prefix cache enabled.
            let pcfg = test_prefix_cache_config(32, "mglm-spec", None);
            let spec_cfg = SpeculativeConfig::new(&draft_dir);
            let spec_eng = Engine::open(&dir, greedy_config(512, 2, Some(pcfg), Some(spec_cfg)))
                .expect("open speculative engine");

            // 2a. `max_tokens == 1` warmup prompt MUST preserve drafter hidden-state capture!
            let mut rw = GenerationRequest::from_prompt(prompt_warmup);
            rw.max_tokens = Some(1);
            let (_, ow) = collect_stream(spec_eng.submit(rw).unwrap());
            assert_eq!(ow.generated_tokens, 1);

            // 2b. Follow-up extending warmup prompt hits cached KV + cached drafter context
            //     and produces 100.0% greedy parity vs baseline!
            let mut rf = GenerationRequest::from_prompt(&prompt_followup);
            rf.max_tokens = Some(12);
            let (spec_out2, of) = collect_stream(spec_eng.submit(rf).unwrap());
            assert!(
                of.cached_tokens > 0,
                "follow-up after max_tokens=1 warmup should hit prefix cache"
            );
            assert_eq!(
                spec_out2, base_out2,
                "DFlash-2 speculative output after warmup capture drifted from baseline"
            );

            // 2c. Full speculative decode on `prompt_warmup` (exercises draft verification + SWA ring rollback).
            let mut rs = GenerationRequest::from_prompt(prompt_warmup);
            rs.max_tokens = Some(12);
            let (spec_out1, _) = collect_stream(spec_eng.submit(rs).unwrap());
            assert_eq!(
                spec_out1, base_out1,
                "DFlash-2 speculative decode drifted from greedy baseline"
            );

            spec_eng.shutdown();
            let _ = std::fs::remove_dir_all(&draft_dir);
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn muse_glimmer_multimodal_image_and_frame_sequence_execution() {
            // 1. Text-only checkpoint refuses visual requests cleanly with Unsupported.
            let text_only_dir =
                build_mini_muse_glimmer_dir("mm_text_only", MiniBuildOpts::default());
            let eng_text = Engine::open(&text_only_dir, greedy_config(512, 1, None, None)).unwrap();
            let png = encode_minimal_rgb_png(28, 28, [120, 80, 40]);
            let mut req_fail = GenerationRequest::from_user("");
            req_fail.messages = vec![Message::with_content(
                Role::User,
                crate::Content::from_parts(vec![
                    ContentPart::Visual(crate::VisualPart {
                        kind: VisualKind::Image,
                        frames: vec![crate::RawFrame {
                            seconds: 0.0,
                            source: VisualSource::Inline(png.clone()),
                        }],
                    }),
                    ContentPart::Text(crate::TextPart::from("Describe.")),
                ]),
            )];
            req_fail.max_tokens = Some(4);
            let stream_fail = eng_text.submit(req_fail).unwrap();
            let mut got_unsupported = false;
            while let Some(ev) = stream_fail.next_event() {
                if let StreamEvent::Failed(GenerationError::Unsupported(_)) = ev {
                    got_unsupported = true;
                    break;
                }
            }
            assert!(
                got_unsupported,
                "text-only checkpoint must fail visual request with Unsupported"
            );
            eng_text.shutdown();
            let _ = std::fs::remove_dir_all(&text_only_dir);

            // 2. Multimodal checkpoint executes both VisualKind::Image and VisualKind::FrameSequence!
            let mm_dir = build_mini_muse_glimmer_dir(
                "mm_full",
                MiniBuildOpts {
                    include_vision: true,
                    ..Default::default()
                },
            );
            let eng_mm = Engine::open(&mm_dir, greedy_config(1024, 1, None, None)).unwrap();

            // 2a. Single image (28x28 => 2x2 patches => 1 merged `<|patch|>` token).
            let mut req_img = GenerationRequest::from_user("");
            req_img.messages = vec![Message::with_content(
                Role::User,
                crate::Content::from_parts(vec![
                    ContentPart::Visual(crate::VisualPart {
                        kind: VisualKind::Image,
                        frames: vec![crate::RawFrame {
                            seconds: 0.0,
                            source: VisualSource::Inline(png),
                        }],
                    }),
                    ContentPart::Text(crate::TextPart::from("What is this?")),
                ]),
            )];
            req_img.max_tokens = Some(4);
            let (_, out_img) = collect_stream(eng_mm.submit(req_img).unwrap());
            assert!(out_img.generated_tokens >= 1);

            // 2b. 2-frame sequence (56x56 => 4x4 patches => 2x2 after video_compression_ratio=4 => 1 merged `<|video|>` token).
            let frame0 = encode_minimal_rgb_png(56, 56, [30, 60, 90]);
            let frame1 = encode_minimal_rgb_png(56, 56, [90, 60, 30]);
            let mut req_vid = GenerationRequest::from_user("");
            req_vid.messages = vec![Message::with_content(
                Role::User,
                crate::Content::from_parts(vec![
                    ContentPart::Visual(crate::VisualPart {
                        kind: VisualKind::FrameSequence,
                        frames: vec![
                            crate::RawFrame {
                                seconds: 0.0,
                                source: VisualSource::Inline(frame0),
                            },
                            crate::RawFrame {
                                seconds: 0.5,
                                source: VisualSource::Inline(frame1),
                            },
                        ],
                    }),
                    ContentPart::Text(crate::TextPart::from("Summarize clip.")),
                ]),
            )];
            req_vid.max_tokens = Some(4);
            let (_, out_vid) = collect_stream(eng_mm.submit(req_vid).unwrap());
            assert!(out_vid.generated_tokens >= 1);

            eng_mm.shutdown();
            let _ = std::fs::remove_dir_all(&mm_dir);
        }

        #[test]
        fn muse_glimmer_multilane_batched_decode_and_speculative_c1_c2_c4_parity() {
            let dir = build_mini_muse_glimmer_dir(
                "multilane_c124",
                MiniBuildOpts {
                    sliding_window: 64,
                    ..Default::default()
                },
            );
            let draft_dir = unique_temp_dir("multilane_c124_draft");
            write_mini_dflash2_drafter(&draft_dir, 300, &[1, 3]);
            let cold_dir = unique_temp_dir("multilane_c124_cold");

            // 4 staggered prompts spanning sliding_window = 64 wraparound + thinking_budget mid-batch closure.
            let p0 = "Short alpha prompt.";
            let p1 =
                "Medium prompt that repeats words: alpha beta gamma delta epsilon zeta eta theta.";
            let p2: String = (0..96)
                .map(|i| (b'a' + (i % 26) as u8) as char)
                .collect::<String>()
                + " TAIL_WRAP";
            let p3_think = "<|start|>assistant to=self<|message|>";

            // 1. Compute c = 1 ground-truth baseline (no drafter, no cache) for all 4 requests.
            let base_eng = Engine::open(&dir, greedy_config(512, 1, None, None)).unwrap();
            let make_reqs = || -> [GenerationRequest; 4] {
                let mut r0 = GenerationRequest::from_prompt(p0);
                r0.max_tokens = Some(10);
                let mut r1 = GenerationRequest::from_prompt(p1);
                r1.max_tokens = Some(10);
                let mut r2 = GenerationRequest::from_prompt(&p2);
                r2.max_tokens = Some(10);
                let mut r3 = GenerationRequest::from_prompt(p3_think);
                r3.max_tokens = Some(28);
                r3.thinking_budget = Some(2);
                [r0, r1, r2, r3]
            };
            let base_reqs = make_reqs();
            let base_outs: Vec<String> = base_reqs
                .into_iter()
                .map(|req| collect_stream(base_eng.submit(req).unwrap()).0)
                .collect();
            assert!(
                base_outs[3].contains("<|eom|><|start|>assistant to=user<|message|>"),
                "c=1 thinking_budget=2 baseline must emit closure"
            );
            base_eng.shutdown();

            // 2. Test BOTH batched decode (`spec = None`) AND batched speculative verify
            //    (`spec = Some(DFlash-2)`) across `c = 2` and `c = 4` (with prefix cache +
            //    ColdTier + mid-batch lane cancellation)!
            for (label, with_spec) in [("batched_decode", false), ("batched_speculative", true)] {
                let spec_opt = || with_spec.then(|| SpeculativeConfig::new(&draft_dir));

                // 2a. `c = 2` concurrent lanes (staggered lengths + SWA wraparound).
                let pcfg2 = test_prefix_cache_config(32, &format!("mglm-{label}-c2"), None);
                let eng2 =
                    Engine::open(&dir, greedy_config(512, 2, Some(pcfg2), spec_opt())).unwrap();
                let reqs2 = make_reqs();
                let s0 = eng2.submit(reqs2[0].clone()).unwrap();
                let s2 = eng2.submit(reqs2[2].clone()).unwrap();
                let (o0, _) = collect_stream(s0);
                let (o2, _) = collect_stream(s2);
                assert_eq!(o0, base_outs[0], "{label} c=2 lane 0 drifted from c=1");
                assert_eq!(o2, base_outs[2], "{label} c=2 lane 2 drifted from c=1");
                eng2.shutdown();

                // 2b. `c = 4` concurrent lanes: staggered lengths + SWA wraparound + mid-batch
                //     `thinking_budget=2` closure + hot/ColdTier prefix cache + a 5th cancelled lane!
                let pcfg4 =
                    test_prefix_cache_config(32, &format!("mglm-{label}-c4"), Some(&cold_dir));
                let eng4 =
                    Engine::open(&dir, greedy_config(512, 4, Some(pcfg4), spec_opt())).unwrap();
                // Prime hot prefix cache on `p2` prefix so lane 2 exercises prefix hit concurrently!
                let mut prime = GenerationRequest::from_prompt(&p2[..70]);
                prime.max_tokens = Some(1);
                let _ = collect_stream(eng4.submit(prime).unwrap());

                let reqs4 = make_reqs();
                let mut cancel_req = GenerationRequest::from_prompt("Cancel me mid-flight.");
                cancel_req.max_tokens = Some(20);
                let s_cancel = eng4.submit(cancel_req).unwrap();
                let st0 = eng4.submit(reqs4[0].clone()).unwrap();
                let st1 = eng4.submit(reqs4[1].clone()).unwrap();
                let st2 = eng4.submit(reqs4[2].clone()).unwrap();
                let st3 = eng4.submit(reqs4[3].clone()).unwrap();
                // Cancel the extra lane immediately by dropping its stream receiver!
                drop(s_cancel);

                let (out0, _) = collect_stream(st0);
                let (out1, _) = collect_stream(st1);
                let (out2, outcome2) = collect_stream(st2);
                let (out3, _) = collect_stream(st3);
                assert!(
                    outcome2.cached_tokens > 0,
                    "{label} c=4 lane 2 should hit primed prefix cache"
                );
                assert_eq!(out0, base_outs[0], "{label} c=4 lane 0 drifted from c=1");
                assert_eq!(out1, base_outs[1], "{label} c=4 lane 1 drifted from c=1");
                assert_eq!(out2, base_outs[2], "{label} c=4 lane 2 drifted from c=1");
                assert_eq!(
                    out3, base_outs[3],
                    "{label} c=4 lane 3 (thinking_budget) drifted from c=1"
                );
                eng4.shutdown();
            }

            let _ = std::fs::remove_dir_all(&cold_dir);
            let _ = std::fs::remove_dir_all(&draft_dir);
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn muse_glimmer_splash_profile_int8_auto_and_mask_eos_coherence() {
            let dir = build_mini_muse_glimmer_dir("splash_profile", MiniBuildOpts::default());
            let draft_dir = unique_temp_dir("splash_profile_draft");
            write_mini_dflash2_drafter(&draft_dir, 300, &[1, 3]);

            let prompt =
                "Profile splash verifies int8 KV, auto W4A8 activation, and coherent EOS masking.";

            let splash_cfg = |spec: Option<SpeculativeConfig>| -> EngineConfig {
                let mut cfg = greedy_config(512, 2, None, spec);
                cfg.kv_format = KvFormat::Int8;
                cfg.activation_format = ActivationFormat::Auto;
                cfg
            };
            let open_opts = EngineOpenOptions::default().with_mask_eos_on_ignore_eos(true);

            // 1. `--profile splash` baseline (no speculative).
            let base_eng = Engine::open_with_options(
                &dir,
                splash_cfg(None),
                crate::DecodeMlp::default(),
                open_opts,
            )
            .unwrap();
            let mut rb = GenerationRequest::from_prompt(prompt);
            rb.max_tokens = Some(14);
            rb.ignore_eos = true;
            let (base_out, base_o) = collect_stream(base_eng.submit(rb).unwrap());
            assert_eq!(base_o.generated_tokens, 14);
            assert!(
                !base_out.contains("<|endoftext|>") && !base_out.contains("<|eot|>"),
                "mask_eos_on_ignore_eos baseline must never emit EOS tokens: {base_out:?}"
            );
            base_eng.shutdown();

            // 2. `--profile splash` + DFlash-2 speculative tree decode + coherent EOS masking.
            let spec_eng = Engine::open_with_options(
                &dir,
                splash_cfg(Some(SpeculativeConfig::new(&draft_dir))),
                crate::DecodeMlp::default(),
                open_opts,
            )
            .unwrap();
            let mut rs = GenerationRequest::from_prompt(prompt);
            rs.max_tokens = Some(14);
            rs.ignore_eos = true;
            let (spec_out, spec_o) = collect_stream(spec_eng.submit(rs).unwrap());
            assert_eq!(spec_o.generated_tokens, 14);
            assert_eq!(
                spec_out, base_out,
                "splash profile (+dflash2, int8 KV, auto act, mask_eos_on_ignore_eos) drifted from baseline"
            );
            spec_eng.shutdown();

            let _ = std::fs::remove_dir_all(&draft_dir);
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn muse_glimmer_prefix_cache_releases_physical_pages_on_ttl_budget_and_evict() {
            use metal::kv_pool::KvPoolLayout;
            use metal::nn::Device;

            let device = Device::open(&[]).expect("Metal GPU device");
            let page_size = 32usize;
            let capacity_pages = 8usize;
            let layout = KvPoolLayout::new(KvFormat::Bf16, 2, page_size, 2, 128)
                .expect("valid KvPoolLayout");
            let kv_pool =
                KvPagePool::new(&device, layout, capacity_pages).expect("allocate KvPagePool");
            assert_eq!(kv_pool.free_pages(), capacity_pages);

            let geometry = SplitKvGeometry {
                global_layers: 2,
                local_layers: 2,
                page_size,
                kv_format: KvFormat::Bf16,
                swa_dtype: SwaRingDtype::Bf16,
                swa_ring_capacity: 64,
                kv_heads: 2,
                head_dim: 128,
                sliding_window: 64,
                drafter_tag: None,
            };

            let make_ckpt = |tokens: &[u32], pages: usize, swa_pad: usize| {
                let mut global_pages = Vec::with_capacity(pages);
                for _ in 0..pages {
                    global_pages.push(Arc::new(kv_pool.allocate().expect("allocate page")));
                }
                Arc::new(MuseGlimmerCachedCheckpoint {
                    tokens: tokens.to_vec(),
                    session: MuseGlimmerSessionSnapshot {
                        seq_len: tokens.len(),
                        global_pages,
                        swa_ring_capacity: 64,
                        swa_dtype: SwaRingDtype::Bf16,
                        swa_k_bytes: vec![vec![0u8; swa_pad]; 2],
                        swa_v_bytes: vec![vec![0u8; swa_pad]; 2],
                    },
                    drafter: None,
                    drafter_tag: None,
                })
            };

            // 1. TTL expiry releases every cached PhysicalPage back to KvPagePool immediately.
            let page_bytes = layout.slot_bytes() as u64;
            let mut pcfg = test_prefix_cache_config(page_size, "page-release-ttl", None);
            pcfg.ttl_ms = 50;
            pcfg.hot_bytes = page_bytes * 6;
            pcfg.admission_session_bytes = page_bytes * 6;

            let single_swa_bytes = geometry.local_layers
                * geometry.swa_ring_capacity
                * geometry.kv_heads
                * geometry.head_dim
                * 2
                * geometry.swa_dtype.elem_bytes();
            let mut cache = MuseGlimmerPrefixCache::open(
                &pcfg,
                None,
                true,
                "muse_glimmer",
                "w",
                "l",
                geometry.clone(),
                1,
                single_swa_bytes,
            )
            .expect("open prefix cache");

            let t0 = Instant::now();
            let toks_a: Vec<u32> = (1..=64).collect();
            let ckpt_a = make_ckpt(&toks_a, 2, 1024);
            assert!(cache.insert_hot_only(toks_a, ckpt_a, true, t0));
            assert_eq!(kv_pool.free_pages(), capacity_pages - 2);

            cache.purge_expired(t0 + Duration::from_millis(100));
            assert_eq!(
                kv_pool.free_pages(),
                capacity_pages,
                "TTL expiry must release all PhysicalPage handles back to KvPagePool"
            );
            assert_eq!(cache.live_bytes(), 0);
            assert!(cache.page_refs.is_empty());
            assert_eq!(cache.live_gpu_bytes, 0);
            assert_eq!(cache.live_cpu_bytes, 0);

            // 2. Hot-budget eviction inside insert_hot_only releases displaced PhysicalPages
            //    immediately even when SWA bytes push live_bytes over hot_budget_bytes.
            let ckpt_b = make_ckpt(&(100..164).collect::<Vec<_>>(), 2, 2048);
            let ckpt_b_bytes = ckpt_b.byte_len() as u64;
            let mut budget_cfg = test_prefix_cache_config(page_size, "page-release-budget", None);
            budget_cfg.ttl_ms = 60_000;
            // Tight enough to hold exactly one checkpoint, never two.
            budget_cfg.hot_bytes = ckpt_b_bytes + 128;
            budget_cfg.admission_session_bytes = ckpt_b_bytes + 128;

            let mut budget_cache = MuseGlimmerPrefixCache::open(
                &budget_cfg,
                None,
                true,
                "muse_glimmer",
                "w",
                "l",
                geometry.clone(),
                1,
                single_swa_bytes,
            )
            .expect("open budget prefix cache");

            assert!(budget_cache.insert_hot_only((100..164).collect(), ckpt_b, false, t0,));
            assert_eq!(kv_pool.free_pages(), capacity_pages - 2);

            let ckpt_c = make_ckpt(&(200..264).collect::<Vec<_>>(), 2, 2048);
            assert!(budget_cache.insert_hot_only(
                (200..264).collect(),
                ckpt_c,
                true,
                t0 + Duration::from_millis(10),
            ));
            assert_eq!(
                kv_pool.free_pages(),
                capacity_pages - 2,
                "evicting older entry during insert_hot_only must return its PhysicalPages immediately"
            );

            // 3. evict_fraction(1.0) returns all remaining pages to full pool capacity.
            budget_cache.evict_fraction(1.0);
            assert_eq!(
                kv_pool.free_pages(),
                capacity_pages,
                "evict_fraction(1.0) must return KvPagePool to full capacity"
            );
            assert_eq!(budget_cache.live_bytes(), 0);
            assert!(budget_cache.page_refs.is_empty());
            assert_eq!(budget_cache.live_gpu_bytes, 0);
            assert_eq!(budget_cache.live_cpu_bytes, 0);
        }

        #[test]
        fn muse_glimmer_prefix_cache_deduplicates_shared_ancestor_physical_pages() {
            use metal::kv_pool::KvPoolLayout;
            use metal::nn::Device;

            let device = Device::open(&[]).expect("Metal GPU device");
            let page_size = 32usize;
            let num_pages = 16usize;
            let layout = KvPoolLayout::new(KvFormat::HqK4V3, 2, page_size, 2, 128)
                .expect("valid HqK4V3 KvPoolLayout");
            let slot_bytes = layout.slot_bytes();
            let kv_pool =
                KvPagePool::new(&device, layout, num_pages + 4).expect("allocate KvPagePool");

            let geometry = SplitKvGeometry {
                global_layers: 2,
                local_layers: 2,
                page_size,
                kv_format: KvFormat::HqK4V3,
                swa_dtype: SwaRingDtype::Bf16,
                swa_ring_capacity: 64,
                kv_heads: 2,
                head_dim: 128,
                sliding_window: 64,
                drafter_tag: None,
            };

            let shared_pages: Vec<Arc<metal::kv_pool::PhysicalPage>> = (0..num_pages)
                .map(|_| Arc::new(kv_pool.allocate().expect("allocate shared page")))
                .collect();
            let swa_pad = 1024usize;
            let per_ckpt_cpu = 4 * swa_pad;

            let mut pcfg = test_prefix_cache_config(page_size, "shared-page-dedup", None);
            pcfg.ttl_ms = 60_000;
            // Budget large enough for 16 unique pages + 16 CPU snapshots,
            // but far smaller than 136 * slot_bytes (naive non-deduped sum).
            let hot_bytes = (num_pages * slot_bytes + num_pages * per_ckpt_cpu * 6) as u64;
            pcfg.hot_bytes = hot_bytes;
            pcfg.admission_session_bytes = hot_bytes;

            let mut cache = MuseGlimmerPrefixCache::open(
                &pcfg,
                None,
                true,
                "muse_glimmer",
                "w",
                "l",
                geometry,
                1,
                per_ckpt_cpu,
            )
            .expect("open shared-page prefix cache");

            let t0 = Instant::now();
            for depth_pages in 1..=num_pages {
                let tokens: Vec<u32> = (0..(depth_pages * page_size) as u32).collect();
                let ckpt = Arc::new(MuseGlimmerCachedCheckpoint {
                    tokens: tokens.clone(),
                    session: MuseGlimmerSessionSnapshot {
                        seq_len: tokens.len(),
                        global_pages: shared_pages[..depth_pages].to_vec(),
                        swa_ring_capacity: 64,
                        swa_dtype: SwaRingDtype::Bf16,
                        swa_k_bytes: vec![vec![0u8; swa_pad]; 2],
                        swa_v_bytes: vec![vec![0u8; swa_pad]; 2],
                    },
                    drafter: None,
                    drafter_tag: None,
                });
                assert!(
                    cache.insert_hot_only(
                        tokens,
                        ckpt,
                        depth_pages == num_pages,
                        t0 + Duration::from_millis(depth_pages as u64),
                    ),
                    "ancestor checkpoint at depth_pages={depth_pages} must be admitted"
                );
            }

            assert_eq!(cache.entries.len(), num_pages);
            assert_eq!(cache.page_refs.len(), num_pages);
            assert_eq!(
                cache.live_gpu_bytes,
                num_pages * slot_bytes,
                "shared ancestor PhysicalPages must be counted once (16 * slot_bytes, not 136 * slot_bytes)"
            );
            assert_eq!(cache.live_cpu_bytes, num_pages * per_ckpt_cpu);
            assert_eq!(
                cache.live_bytes(),
                num_pages * slot_bytes + num_pages * per_ckpt_cpu
            );

            cache.evict_fraction(1.0);
            assert!(cache.page_refs.is_empty());
            assert_eq!(cache.live_gpu_bytes, 0);
            assert_eq!(cache.live_cpu_bytes, 0);
            assert_eq!(cache.live_bytes(), 0);
        }

        #[test]
        fn muse_glimmer_prefix_cache_bounds_cpu_snapshots_and_preserves_turn_boundaries() {
            use metal::kv_pool::KvPoolLayout;
            use metal::nn::Device;

            let device = Device::open(&[]).expect("Metal GPU device");
            let page_size = 32usize;
            let capacity_pages = 32usize;
            let layout = KvPoolLayout::new(KvFormat::HqK4V3, 2, page_size, 2, 128)
                .expect("valid HqK4V3 KvPoolLayout");
            let kv_pool =
                KvPagePool::new(&device, layout, capacity_pages).expect("allocate KvPagePool");

            let geometry = SplitKvGeometry {
                global_layers: 2,
                local_layers: 2,
                page_size,
                kv_format: KvFormat::HqK4V3,
                swa_dtype: SwaRingDtype::Bf16,
                swa_ring_capacity: 64,
                kv_heads: 2,
                head_dim: 128,
                sliding_window: 64,
                drafter_tag: None,
            };

            let swa_pad = 32 * 1024usize;
            let single_cpu_bytes = 4 * swa_pad; // 128 KiB per checkpoint
            let mut pcfg = test_prefix_cache_config(page_size, "cpu-snapshot-cap", None);
            pcfg.ttl_ms = 60_000;
            // hot_budget = 24 * single_cpu_bytes -> cpu_snapshot_budget = hot / 6 = 4 * single_cpu_bytes.
            // GPU pages are tiny (~28 KiB per checkpoint), so hot_budget is never the binding cap.
            let hot_bytes = (24 * single_cpu_bytes) as u64;
            pcfg.hot_bytes = hot_bytes;
            pcfg.admission_session_bytes = hot_bytes;

            let mut cache = MuseGlimmerPrefixCache::open(
                &pcfg,
                None,
                true,
                "muse_glimmer",
                "w",
                "l",
                geometry,
                1,
                single_cpu_bytes,
            )
            .expect("open cpu-bounded prefix cache");
            assert_eq!(cache.cpu_snapshot_budget_bytes, 4 * single_cpu_bytes);

            let t0 = Instant::now();
            // Insert 3 turn-boundary checkpoints interleaved with 6 periodic checkpoints (9 total).
            let schedule: [(u32, bool); 9] = [
                (100, true),
                (200, false),
                (300, false),
                (400, true),
                (500, false),
                (600, false),
                (700, true),
                (800, false),
                (900, false),
            ];
            for (step, &(base_tok, is_turn)) in schedule.iter().enumerate() {
                let tokens: Vec<u32> = (base_tok..base_tok + 64).collect();
                let global_pages = vec![
                    Arc::new(kv_pool.allocate().expect("alloc page 0")),
                    Arc::new(kv_pool.allocate().expect("alloc page 1")),
                ];
                let ckpt = Arc::new(MuseGlimmerCachedCheckpoint {
                    tokens: tokens.clone(),
                    session: MuseGlimmerSessionSnapshot {
                        seq_len: tokens.len(),
                        global_pages,
                        swa_ring_capacity: 64,
                        swa_dtype: SwaRingDtype::Bf16,
                        swa_k_bytes: vec![vec![0u8; swa_pad]; 2],
                        swa_v_bytes: vec![vec![0u8; swa_pad]; 2],
                    },
                    drafter: None,
                    drafter_tag: None,
                });
                assert!(cache.insert_hot_only(
                    tokens,
                    ckpt,
                    is_turn,
                    t0 + Duration::from_millis(step as u64),
                ));
                assert!(
                    cache.live_cpu_bytes <= cache.cpu_snapshot_budget_bytes,
                    "step {step}: live_cpu_bytes {} exceeded cpu_snapshot_budget_bytes {}",
                    cache.live_cpu_bytes,
                    cache.cpu_snapshot_budget_bytes
                );
            }

            // All 3 turn-boundary checkpoints must remain hot; older periodic checkpoints were evicted first.
            let retained_first_tokens: Vec<u32> =
                cache.entries.iter().map(|e| e.tokens[0]).collect();
            assert_eq!(cache.entries.len(), 4);
            assert!(retained_first_tokens.contains(&100));
            assert!(retained_first_tokens.contains(&400));
            assert!(retained_first_tokens.contains(&700));
            assert!(retained_first_tokens.contains(&900));
            // Displaced PhysicalPages (5 evicted entries * 2 pages = 10 pages) returned immediately.
            assert_eq!(cache.page_refs.len(), 8);
            assert_eq!(kv_pool.free_pages(), capacity_pages - 8);
        }

        #[test]
        fn muse_glimmer_prefix_cache_rejects_oversized_cpu_snapshot_without_evicting_existing() {
            use metal::kv_pool::KvPoolLayout;
            use metal::nn::Device;

            let device = Device::open(&[]).expect("Metal GPU device");
            let page_size = 32usize;
            let layout = KvPoolLayout::new(KvFormat::HqK4V3, 2, page_size, 2, 128)
                .expect("valid HqK4V3 KvPoolLayout");
            let kv_pool = KvPagePool::new(&device, layout, 8).expect("allocate KvPagePool");

            let geometry = SplitKvGeometry {
                global_layers: 2,
                local_layers: 2,
                page_size,
                kv_format: KvFormat::HqK4V3,
                swa_dtype: SwaRingDtype::Bf16,
                swa_ring_capacity: 64,
                kv_heads: 2,
                head_dim: 128,
                sliding_window: 64,
                drafter_tag: None,
            };

            let single_cpu = 16 * 1024usize;
            // hot_bytes = 24 * single_cpu -> cpu_snapshot_budget = 4 * single_cpu = 64 KiB.
            let hot_bytes = (24 * single_cpu) as u64;
            let mut pcfg = test_prefix_cache_config(page_size, "oversized-cpu-reject", None);
            pcfg.ttl_ms = 60_000;
            pcfg.hot_bytes = hot_bytes;
            pcfg.admission_session_bytes = hot_bytes;

            let mut cache = MuseGlimmerPrefixCache::open(
                &pcfg,
                None,
                true,
                "muse_glimmer",
                "w",
                "l",
                geometry,
                1,
                single_cpu,
            )
            .expect("open prefix cache");
            assert_eq!(cache.cpu_snapshot_budget_bytes, 4 * single_cpu);

            let t0 = Instant::now();
            let existing_tokens: Vec<u32> = (10..74).collect();
            let existing_ckpt = Arc::new(MuseGlimmerCachedCheckpoint {
                tokens: existing_tokens.clone(),
                session: MuseGlimmerSessionSnapshot {
                    seq_len: existing_tokens.len(),
                    global_pages: vec![Arc::new(kv_pool.allocate().expect("alloc existing page"))],
                    swa_ring_capacity: 64,
                    swa_dtype: SwaRingDtype::Bf16,
                    swa_k_bytes: vec![vec![0u8; single_cpu / 4]; 2],
                    swa_v_bytes: vec![vec![0u8; single_cpu / 4]; 2],
                },
                drafter: None,
                drafter_tag: None,
            });
            assert!(cache.insert_hot_only(existing_tokens.clone(), existing_ckpt, true, t0));
            assert_eq!(cache.entries.len(), 1);
            assert_eq!(cache.live_cpu_bytes, single_cpu);

            // Oversized CPU snapshot: 5 * single_cpu > cpu_snapshot_budget (4 * single_cpu),
            // yet well within hot_budget_bytes (24 * single_cpu) and session_admission_bytes.
            let oversized_pad = (5 * single_cpu) / 4;
            let oversized_tokens: Vec<u32> = (100..164).collect();
            let oversized_ckpt = Arc::new(MuseGlimmerCachedCheckpoint {
                tokens: oversized_tokens.clone(),
                session: MuseGlimmerSessionSnapshot {
                    seq_len: oversized_tokens.len(),
                    global_pages: vec![Arc::new(kv_pool.allocate().expect("alloc oversized page"))],
                    swa_ring_capacity: 64,
                    swa_dtype: SwaRingDtype::Bf16,
                    swa_k_bytes: vec![vec![0u8; oversized_pad]; 2],
                    swa_v_bytes: vec![vec![0u8; oversized_pad]; 2],
                },
                drafter: None,
                drafter_tag: None,
            });
            assert!(oversized_ckpt.byte_len() <= cache.hot_budget_bytes);
            assert!(oversized_ckpt.cpu_snapshot_bytes() > cache.cpu_snapshot_budget_bytes);
            assert!(
                !cache.insert_hot_only(
                    oversized_tokens,
                    oversized_ckpt,
                    false,
                    t0 + Duration::from_millis(1),
                ),
                "checkpoint exceeding cpu_snapshot_budget_bytes must be rejected upfront"
            );

            // Existing turn-boundary entry must remain completely intact and accounting invariant held.
            assert_eq!(cache.entries.len(), 1);
            assert_eq!(cache.entries[0].tokens, existing_tokens);
            assert_eq!(cache.page_refs.len(), 1);
            assert_eq!(cache.live_cpu_bytes, single_cpu);
            assert!(cache.live_cpu_bytes <= cache.cpu_snapshot_budget_bytes);
        }

        #[test]
        fn muse_glimmer_prefix_cache_incremental_delta_gpu_accounting_with_shared_victim() {
            use metal::kv_pool::KvPoolLayout;
            use metal::nn::Device;

            let device = Device::open(&[]).expect("Metal GPU device");
            let page_size = 32usize;
            let layout = KvPoolLayout::new(KvFormat::HqK4V3, 2, page_size, 2, 128)
                .expect("valid HqK4V3 KvPoolLayout");
            let slot_bytes = layout.slot_bytes();
            let kv_pool = KvPagePool::new(&device, layout, 8).expect("allocate KvPagePool");

            let geometry = SplitKvGeometry {
                global_layers: 2,
                local_layers: 2,
                page_size,
                kv_format: KvFormat::HqK4V3,
                swa_dtype: SwaRingDtype::Bf16,
                swa_ring_capacity: 64,
                kv_heads: 2,
                head_dim: 128,
                sliding_window: 64,
                drafter_tag: None,
            };

            let p0 = Arc::new(kv_pool.allocate().expect("p0"));
            let p1 = Arc::new(kv_pool.allocate().expect("p1"));
            let p2 = Arc::new(kv_pool.allocate().expect("p2"));
            let p3 = Arc::new(kv_pool.allocate().expect("p3"));
            let swa_pad = 64usize;
            let cpu_per_ckpt = 4 * swa_pad;

            let make_ckpt = |toks: Vec<u32>, pages: Vec<Arc<metal::kv_pool::PhysicalPage>>| {
                Arc::new(MuseGlimmerCachedCheckpoint {
                    tokens: toks.clone(),
                    session: MuseGlimmerSessionSnapshot {
                        seq_len: toks.len(),
                        global_pages: pages,
                        swa_ring_capacity: 64,
                        swa_dtype: SwaRingDtype::Bf16,
                        swa_k_bytes: vec![vec![0u8; swa_pad]; 2],
                        swa_v_bytes: vec![vec![0u8; swa_pad]; 2],
                    },
                    drafter: None,
                    drafter_tag: None,
                })
            };

            // Capacity for 3 unique GPU pages + 3 tiny CPU snapshots (cannot fit 4 unique GPU pages).
            let hot_bytes = (3 * slot_bytes + 3 * cpu_per_ckpt) as u64;
            let mut pcfg = test_prefix_cache_config(page_size, "shared-victim-delta", None);
            pcfg.ttl_ms = 60_000;
            pcfg.hot_bytes = hot_bytes;
            pcfg.admission_session_bytes = hot_bytes;

            let mut cache = MuseGlimmerPrefixCache::open(
                &pcfg,
                None,
                true,
                "muse_glimmer",
                "w",
                "l",
                geometry,
                1,
                cpu_per_ckpt,
            )
            .expect("open shared-victim cache");

            let t0 = Instant::now();
            // Victim V holds [P0, P1]; victim W holds [P0, P2] -> 3 unique pages {P0, P1, P2}.
            let v_toks: Vec<u32> = (1..=64).collect();
            let w_toks: Vec<u32> = (101..=164).collect();
            assert!(cache.insert_hot_only(
                v_toks,
                make_ckpt((1..=64).collect(), vec![Arc::clone(&p0), Arc::clone(&p1)]),
                false,
                t0,
            ));
            assert!(cache.insert_hot_only(
                w_toks,
                make_ckpt(
                    (101..=164).collect(),
                    vec![Arc::clone(&p0), Arc::clone(&p2)]
                ),
                false,
                t0 + Duration::from_millis(1),
            ));
            assert_eq!(cache.page_refs.len(), 3);
            assert_eq!(cache.live_gpu_bytes, 3 * slot_bytes);

            // New checkpoint C holds [P0, P1, P3]: evicting V drops P1 from refcount 1 -> 0,
            // which increases delta_gpu_bytes by slot_bytes (net live + delta still 4 * slot_bytes),
            // so W must also be evicted to free P2 and keep live_bytes <= hot_budget_bytes!
            let c_toks: Vec<u32> = (201..=296).collect();
            assert!(cache.insert_hot_only(
                c_toks.clone(),
                make_ckpt(
                    c_toks,
                    vec![Arc::clone(&p0), Arc::clone(&p1), Arc::clone(&p3)]
                ),
                true,
                t0 + Duration::from_millis(2),
            ));
            assert_eq!(cache.entries.len(), 1);
            assert_eq!(cache.page_refs.len(), 3);
            assert_eq!(cache.live_gpu_bytes, 3 * slot_bytes);
            assert!(cache.page_refs.contains_key(&p0.slot_id()));
            assert!(cache.page_refs.contains_key(&p1.slot_id()));
            assert!(cache.page_refs.contains_key(&p3.slot_id()));
            assert!(!cache.page_refs.contains_key(&p2.slot_id()));
            assert!(cache.live_bytes() <= cache.hot_budget_bytes);
        }

        #[test]
        fn muse_glimmer_prefix_cache_open_rejects_invalid_global_geometry() {
            let invalid_geometry = SplitKvGeometry {
                global_layers: 2,
                local_layers: 2,
                page_size: 32,
                kv_format: KvFormat::HqK4V3,
                swa_dtype: SwaRingDtype::Bf16,
                swa_ring_capacity: 64,
                kv_heads: 0,
                head_dim: 128,
                sliding_window: 64,
                drafter_tag: None,
            };
            let pcfg = test_prefix_cache_config(32, "invalid-geom", None);
            let res = MuseGlimmerPrefixCache::open(
                &pcfg,
                None,
                true,
                "muse_glimmer",
                "w",
                "l",
                invalid_geometry,
                1,
                1024,
            );
            assert!(
                res.is_err(),
                "invalid global KV geometry must fail MuseGlimmerPrefixCache::open instead of zeroing slot_bytes"
            );
        }

        #[test]
        fn muse_glimmer_cpu_snapshot_budget_bytes_respects_divisor_floor_and_hot_cap() {
            // Divisor regime: hot / 6 > max_concurrency * single
            assert_eq!(
                muse_glimmer_cpu_snapshot_budget_bytes(600_000, 2, 10_000),
                100_000
            );
            // Concurrency floor regime: max_concurrency * single > hot / 6, below hot
            assert_eq!(
                muse_glimmer_cpu_snapshot_budget_bytes(600_000, 4, 50_000),
                200_000
            );
            // Hot-budget ceiling regime: max_concurrency * single > hot -> clamped to hot
            assert_eq!(
                muse_glimmer_cpu_snapshot_budget_bytes(100_000, 4, 50_000),
                100_000
            );
            // Zero concurrency treated as 1
            assert_eq!(
                muse_glimmer_cpu_snapshot_budget_bytes(600_000, 0, 150_000),
                150_000
            );
        }

        #[test]
        fn prune_banned_draft_tree_returns_exact_new_to_old_row_mapping() {
            // Tree: root(0)->1(tok=10, banned)->2(tok=11), root(0)->3(tok=20)->4(tok=21).
            let tree = DraftTree {
                tokens: vec![1, 10, 11, 20, 21],
                parent: vec![-1, 0, 1, 0, 3],
                depths: vec![0, 1, 2, 1, 2],
                children: vec![vec![1, 3], vec![2], vec![], vec![4], vec![]],
            };
            let banned = BTreeSet::from([10u32]);
            let (pruned, new_to_old) = prune_banned_draft_tree(&tree, &banned);
            assert_eq!(pruned.tokens, vec![1, 20, 21]);
            assert_eq!(pruned.parent, vec![-1, 0, 1]);
            assert_eq!(new_to_old, vec![0, 3, 4]);
            // Composing against an upstream `raw_to_orig` preserves exact raw indices.
            let raw_to_orig = [100usize, 101, 102, 103, 104];
            let composed: Vec<usize> = new_to_old.iter().map(|&old| raw_to_orig[old]).collect();
            assert_eq!(composed, vec![100, 103, 104]);
        }
    }
}
