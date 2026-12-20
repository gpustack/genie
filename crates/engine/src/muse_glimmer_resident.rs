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

use std::any::Any;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cache::cold::{
    crc32c, ColdConfig, ColdError, ColdEvent, ColdRestore, ColdTier, Crc32c, EvictionPolicy,
    NamespaceDigest, RestorePoint, DEFAULT_QUEUE_BYTES,
};
use cache::page::{Page, PageBacking, PageRef};
use cache::{CacheConfig, Namespace, PrefixCache as RadixPrefixCache};
use dflash2::{
    DraftSampleConfig, Drafter, DrafterContext, DrafterContextSnapshot, DrafterScratch,
    MetalVocabHead, MetalVocabularyRef, TargetVocabulary, STANDALONE_DRAFTER_KERNELS,
};
use metal::dflash::WalkGate;
use metal::kv_pool::{KvFormat, KvPagePool, PhysicalPage, DEFAULT_KV_PAGE_SIZE};
use metal::nn::swa_attn::SwaRingDtype;
use metal::nn::GpuError;
use muse_glimmer::chat::{
    expand_media_placeholders, ChatContent, ChatMessage, ChatRole, ChatToolCall,
    ContentPart as ChatContentPart, MuseGlimmerChatTemplate, MuseGlimmerTokenizer, ReasoningEffort,
    RenderOptions, VideoPlaceholderSpec, EOM_TOKEN, MESSAGE_TOKEN, START_TOKEN,
};
use muse_glimmer::config::{MuseGlimmerConfig, EOM_TOKEN_ID, MODEL_TYPE};
use muse_glimmer::model::{
    LogitMode, MuseGlimmerCapturePlan, MuseGlimmerModel, MuseGlimmerModelError,
    MuseGlimmerRuntimeOptions, MuseGlimmerSession, MuseGlimmerSessionSnapshot, VisionInjection,
    DEFAULT_MAX_BATCH_TOKENS,
};
use muse_glimmer::vision::{patchify_image, patchify_video, VisionGrid};
use sampling::reference::{
    sample as sample_cpu, sample_tree_reject_node, Input as SampleCpuInput, ReferenceError,
    TreeChildInput, TreeNodeOutcome,
};
use serde_json::{json, Value as JsonValue};
use spec::gate::{DeviceReport, GateBytes, MemoryGate};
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
    SamplingOverrides, SamplingParams, SamplingResolution, SUFFIX_REPETITION_ALL,
};
use crate::scheduler_policy::{
    plan_contended_prefill_chunk_rows, PrefillLatencyTracker, TimeDebtController,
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

/// Detect whether `directory/config.json` declares a `muse_glimmer` checkpoint.
pub fn is_muse_glimmer_directory(directory: &Path) -> bool {
    muse_glimmer::is_muse_glimmer_directory(directory)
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
) -> String {
    let tc = &cfg.text_config;
    format!(
        "mglm/v{COLD_RECORD_VERSION}/L{}/G{}/S{}/kv={}/swa={}/w={}/rc={}/h={}/d={}/p={}/dflash={}",
        tc.num_hidden_layers,
        tc.global_layer_count(),
        tc.local_layer_count(),
        kv_format.as_str(),
        swa_dtype_tag(swa_dtype),
        tc.sliding_window,
        swa_ring_capacity,
        tc.num_key_value_heads,
        tc.head_dim,
        page_size.max(1),
        drafter_tag.unwrap_or("none"),
    )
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
    }
}

fn kv_format_from_u8(raw: u8) -> Result<KvFormat, String> {
    match raw {
        1 => Ok(KvFormat::Fp32),
        2 => Ok(KvFormat::Bf16),
        3 => Ok(KvFormat::Int8),
        other => Err(format!("unknown kv_format code {other}")),
    }
}

// ---------------------------------------------------------------------------
// Split-KV RadixCache + Versioned SSD ColdTier with SWA-2048 Ring Snapshots
// ---------------------------------------------------------------------------

/// Zero-copy [`PageBacking`] storing a Metal [`PhysicalPage`] (13 global NoPE
/// layers) inside the shared [`cache::PrefixCache`] radix tree.
#[derive(Debug)]
struct MuseGlimmerPageBacking {
    page: Arc<PhysicalPage>,
}

impl PageBacking for MuseGlimmerPageBacking {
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
    /// Total RAM/UMA footprint of this checkpoint (global pages + SWA ring bytes + drafter snapshot).
    fn byte_len(&self) -> usize {
        let global_bytes: usize = self.session.global_pages.iter().map(|p| p.len()).sum();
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
        global_bytes
            .saturating_add(swa_bytes)
            .saturating_add(drafter_bytes)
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

/// Split-KV prefix cache combining `cache::PrefixCache` (`RadixPrefixCache` for
/// the 13 global NoPE paged KV layers), bounded LRU periodic & turn-boundary
/// 39-layer SWA-2048 ring snapshots, and versioned SSD [`ColdTier`] persistence.
struct MuseGlimmerPrefixCache {
    enabled: bool,
    page_size: usize,
    hot_budget_bytes: usize,
    session_admission_bytes: usize,
    ttl: Duration,
    namespace: Namespace,
    namespace_hash: u64,
    geometry: SplitKvGeometry,
    epoch: Instant,
    next_page_id: u64,
    radix: RadixPrefixCache,
    live_bytes: usize,
    entries: VecDeque<CachedMuseGlimmerEntry>,
    cold: Option<MuseGlimmerColdState>,
}

impl MuseGlimmerPrefixCache {
    fn disabled(geometry: SplitKvGeometry) -> Self {
        let page_size = geometry.page_size.max(1);
        let cfg = CacheConfig::new(page_size, page_size, 1, 1).expect("valid CacheConfig");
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
            epoch: Instant::now(),
            next_page_id: 1,
            radix: RadixPrefixCache::new(cfg).expect("valid RadixPrefixCache"),
            live_bytes: 0,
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
    ) -> Result<Self, EngineError> {
        let page_size = cfg.page_size.max(1);
        let hot_bytes = cfg.hot_bytes.max(1);
        let hot_budget_bytes = usize::try_from(hot_bytes).unwrap_or(usize::MAX);
        let session_admission_bytes =
            usize::try_from(cfg.admission_session_bytes).unwrap_or(usize::MAX);
        let cache_cfg = CacheConfig::new(page_size, page_size, hot_bytes, cfg.ttl_ms.max(1))
            .map_err(|err| EngineError::Model(format!("invalid prefix cache config: {err}")))?;
        let radix = RadixPrefixCache::new(cache_cfg)
            .map_err(|err| EngineError::Model(format!("cannot create radix cache: {err}")))?;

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
            epoch: Instant::now(),
            next_page_id: 1,
            radix,
            live_bytes: 0,
            entries: VecDeque::new(),
            cold,
        })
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

    fn now_ms(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn cold_root(&self) -> Option<&Path> {
        self.cold.as_ref().and_then(|s| s.tier.root())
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

    /// Insert a checkpoint into both `RadixPrefixCache` (for full global KV pages)
    /// and the bounded LRU SWA snapshot table, keeping distinct periodic and
    /// turn-boundary ancestors intact so arbitrary branch points older than the
    /// SWA window remain restorable.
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
        if prefix_tokens.is_empty()
            || bytes == 0
            || bytes > self.hot_budget_bytes
            || bytes > self.session_admission_bytes
        {
            return false;
        }
        self.purge_expired(now);

        // Register full global pages in `RadixPrefixCache` (zero-copy `Arc<PhysicalPage>`).
        let full_pages = prefix_tokens.len() / self.page_size;
        if full_pages > 0 && checkpoint.session.global_pages.len() >= full_pages {
            let mut page_refs = Vec::with_capacity(full_pages);
            for phys in &checkpoint.session.global_pages[..full_pages] {
                let pid = self.next_page_id;
                self.next_page_id = self.next_page_id.saturating_add(1);
                let backing = Arc::new(MuseGlimmerPageBacking {
                    page: Arc::clone(phys),
                });
                page_refs.push(Page::from_backing(pid, backing));
            }
            let _ = self.radix.insert(
                &self.namespace,
                &prefix_tokens[..full_pages * self.page_size],
                &page_refs,
                None,
            );
            drop(self.radix.match_prefix(
                &self.namespace,
                &prefix_tokens[..full_pages * self.page_size],
                self.now_ms(),
            ));
        }

        // Replace only exact token-sequence duplicates; keep earlier periodic /
        // turn-boundary ancestors so branching older than 2048 tokens hits them!
        let ns = self.namespace_hash;
        let mut live_bytes = 0usize;
        self.entries.retain(|entry| {
            let same = entry.namespace_hash == ns && entry.tokens == prefix_tokens;
            if !same {
                live_bytes = live_bytes.saturating_add(entry.checkpoint.byte_len());
            }
            !same
        });
        self.live_bytes = live_bytes;

        while self.live_bytes.saturating_add(bytes) > self.hot_budget_bytes {
            // Prefer evicting non-turn-boundary entries first, then oldest LRU.
            let victim_idx = self
                .entries
                .iter()
                .position(|e| !e.is_turn_boundary)
                .unwrap_or(0);
            let Some(evicted) = self.entries.remove(victim_idx) else {
                break;
            };
            self.live_bytes = self
                .live_bytes
                .saturating_sub(evicted.checkpoint.byte_len());
        }

        self.live_bytes = self.live_bytes.saturating_add(bytes);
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
            self.live_bytes = 0;
            let _ = self.radix.evict_fraction(1.0);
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
        let _ = self.radix.evict_fraction(fraction as f32);
    }
}

// ---------------------------------------------------------------------------
// DFlash-2 Speculator Runtime for Muse Glimmer
// ---------------------------------------------------------------------------

struct MuseGlimmerSpeculator {
    drafter: Drafter,
    scratch: DrafterScratch,
    capture: MuseGlimmerCapturePlan,
    max_proposals: usize,
    min_proposals: usize,
    confidence_gate: WalkGate,
    drafter_tag: String,
    mask_token_id: u32,
}

impl MuseGlimmerSpeculator {
    fn borrow_vocabulary<'a>(&self, model: &'a MuseGlimmerModel) -> TargetVocabulary<'a> {
        let parts = model.vocab_parts();
        TargetVocabulary::from_metal(MetalVocabularyRef {
            device: parts.device,
            vocab_size: parts.vocab_size,
            head_vocab_size: parts.head_vocab_size,
            hidden_size: parts.hidden_size,
            embed: parts.embed,
            head: MetalVocabHead::Linear(parts.head),
            linear_scratch: parts.linear_scratch,
        })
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

    /// Propose a greedy draft chain `[d_1, ..., d_k]` (`k <= max_steps`).
    fn draft_greedy_chain(
        &mut self,
        model: &MuseGlimmerModel,
        drafter_ctx: &DrafterContext,
        anchor: u32,
        rotary_position: u64,
        max_steps: usize,
    ) -> Result<Vec<u32>, GenerationError> {
        let block_size = self.drafter.geometry().block_size;
        let mut block = vec![self.mask_token_id; block_size];
        block[0] = anchor;
        let vocab = self.borrow_vocabulary(model);
        self.scratch
            .write_validated_tokens(&block, self.drafter.geometry().vocab_size)
            .map_err(|err| GenerationError::Device(format!("dflash2 token write failed: {err}")))?;
        let enc = model.device().encode().map_err(|err| map_gpu_error(&err))?;
        self.drafter
            .forward(
                &enc,
                &mut self.scratch,
                drafter_ctx,
                &vocab,
                rotary_position,
                block_size,
            )
            .and_then(|()| {
                self.drafter
                    .select_with_gate(&enc, &self.scratch, self.confidence_gate, false)
            })
            .map_err(|err| {
                GenerationError::Device(format!("dflash2 draft forward failed: {err}"))
            })?;
        enc.finish().map_err(|err| map_gpu_error(&err))?;
        let mut proposed = self
            .drafter
            .read_selected_tokens(&self.scratch)
            .map_err(|err| GenerationError::Device(format!("dflash2 readback failed: {err}")))?;
        let cap = max_steps.min(self.max_proposals);
        proposed.truncate(cap);
        if proposed.len() < self.min_proposals && cap >= self.min_proposals {
            // Respect confidence gate cutoff; returning fewer proposals is valid.
        }
        Ok(proposed)
    }

    /// Propose a stochastic draft chain with normalized per-step candidate
    /// distributions for lossless SpecInfer rejection sampling.
    fn draft_stochastic_chain(
        &mut self,
        model: &MuseGlimmerModel,
        drafter_ctx: &DrafterContext,
        anchor: u32,
        rotary_position: u64,
        max_steps: usize,
        cfg: DraftSampleConfig,
    ) -> Result<dflash2::SampledDraftChain, GenerationError> {
        let block_size = self.drafter.geometry().block_size;
        let mut block = vec![self.mask_token_id; block_size];
        block[0] = anchor;
        let vocab = self.borrow_vocabulary(model);
        self.scratch
            .write_validated_tokens(&block, self.drafter.geometry().vocab_size)
            .map_err(|err| GenerationError::Device(format!("dflash2 token write failed: {err}")))?;
        let enc = model.device().encode().map_err(|err| map_gpu_error(&err))?;
        self.drafter
            .forward(
                &enc,
                &mut self.scratch,
                drafter_ctx,
                &vocab,
                rotary_position,
                block_size,
            )
            .and_then(|()| self.drafter.select_tree_scores(&enc, &self.scratch))
            .map_err(|err| {
                GenerationError::Device(format!("dflash2 draft forward failed: {err}"))
            })?;
        enc.finish().map_err(|err| map_gpu_error(&err))?;
        self.drafter
            .read_sampled_draft_chain(
                &self.scratch,
                anchor,
                max_steps.min(self.max_proposals),
                cfg,
            )
            .map_err(|err| GenerationError::Device(format!("dflash2 chain readback failed: {err}")))
    }
}

/// Attempt to load and admit a DFlash-2 drafter beside `model`.
///
/// Enforces [`MemoryGate`] (`target + 13G paged KV + 39L SWA rings + drafter +
/// 2 GiB headroom`, overridable by `GENIE_SPEC_FORCE=1`). When UMA headroom is
/// insufficient (e.g. 36 GB Macs), logs a clear warning and disables the
/// drafter gracefully instead of failing model open.
fn try_open_muse_glimmer_speculator(
    model: &MuseGlimmerModel,
    spec_cfg: &SpeculativeConfig,
    max_concurrency: usize,
    max_proposals_override: Option<usize>,
) -> Result<(Option<MuseGlimmerSpeculator>, SpeculativeSummary), EngineError> {
    let mut drafter = match Drafter::open(&spec_cfg.drafter) {
        Ok(d) => d,
        Err(err) => {
            return Err(EngineError::Model(format!(
                "cannot open DFlash-2 drafter '{}': {err}",
                spec_cfg.drafter.display()
            )));
        }
    };
    let dcfg = drafter.config().clone();
    let tc = &model.config().text_config;

    if dcfg.hidden_size != tc.hidden_size || dcfg.vocab_size != tc.vocab_size {
        return Err(EngineError::Model(format!(
            "DFlash-2 drafter geometry (hidden={}, vocab={}) disagrees with muse_glimmer target (hidden={}, vocab={})",
            dcfg.hidden_size, dcfg.vocab_size, tc.hidden_size, tc.vocab_size
        )));
    }
    if dcfg.target_layer_ids.is_empty()
        || dcfg
            .target_layer_ids
            .iter()
            .any(|&id| id >= tc.num_hidden_layers)
    {
        return Err(EngineError::Model(format!(
            "DFlash-2 target_layer_ids {:?} incompatible with {} target layers",
            dcfg.target_layer_ids, tc.num_hidden_layers
        )));
    }

    let planned_drafter = drafter
        .planned_resident_bytes()
        .map_err(|err| EngineError::Model(err.to_string()))?;
    if let Some(budget) = spec_cfg.memory_budget_bytes {
        if planned_drafter > budget {
            let reason =
                format!("drafter needs {planned_drafter} bytes > configured budget {budget} bytes");
            eprintln!(
                "genie: warning: muse_glimmer: disabling DFlash-2 speculative drafter ({reason})"
            );
            return Ok((None, SpeculativeSummary::Off { reason }));
        }
    }

    let capture_rows = model
        .options()
        .max_batch_tokens
        .max(dcfg.verify_rows())
        .max(16);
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

    drafter
        .upload(model.device())
        .map_err(|err| EngineError::Device(format!("DFlash-2 upload failed: {err}")))?;
    let scratch = drafter
        .new_scratch(model.device())
        .map_err(|err| EngineError::Device(format!("DFlash-2 scratch alloc failed: {err}")))?;
    let capture = model
        .new_capture_plan(&dcfg.target_layer_ids, capture_rows)
        .map_err(|err| EngineError::Device(format!("DFlash-2 capture alloc failed: {err}")))?;

    let max_prop_cap = dcfg.max_proposals().clamp(1, 15);
    let max_proposals = max_proposals_override
        .or(spec_cfg.max_proposals)
        .map_or(max_prop_cap, |m| m.clamp(1, max_prop_cap));
    let min_proposals = spec_cfg.min_proposals.clamp(1, max_proposals);
    let confidence_gate = spec_cfg
        .confidence_threshold
        .map_or(WalkGate::OFF, |t| WalkGate::stopping_at(t.clamp(0.0, 1.0)));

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
        spec_max_lanes: max_concurrency.max(1),
    };

    Ok((
        Some(MuseGlimmerSpeculator {
            drafter,
            scratch,
            capture,
            max_proposals,
            min_proposals,
            confidence_gate,
            drafter_tag,
            mask_token_id: dcfg.mask_token_id,
        }),
        summary,
    ))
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
    session: MuseGlimmerSession,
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
    job: Job,
    session: MuseGlimmerSession,
    drafter_ctx: Option<DrafterContext>,
    prompt_tokens: Vec<u32>,
    generated_tokens: Vec<u32>,
    cached_prefix_len: usize,
    pending_token: u32,
    counts: Vec<u32>,
    history_ring: VecDeque<u32>,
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
        let cfg = MuseGlimmerConfig::from_dir(directory)
            .map_err(|err| EngineError::Model(err.to_string()))?;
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

        let tokenizer = MuseGlimmerTokenizer::open_dir(directory)
            .and_then(|tok| tok.with_eos_token_ids(eos_token_ids.clone()))
            .map_err(|err| EngineError::Model(err.to_string()))?;
        let chat_template = MuseGlimmerChatTemplate::open_dir(directory)
            .map_err(|err| EngineError::Model(err.to_string()))?;

        // Build extra kernels list: sampling kernels + DFlash-2 kernels (when speculative enabled).
        let spec_cfg = if open_options.disable_speculative {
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
        if spec_cfg.is_some() {
            for &k in STANDALONE_DRAFTER_KERNELS {
                if !extra_kernels.contains(&k) {
                    extra_kernels.push(k);
                }
            }
        }

        let context = engine_config.context.min(tc.max_position_embeddings).max(1);
        let max_batch_tokens = DEFAULT_MAX_BATCH_TOKENS.min(context).max(16);
        let page_size = engine_config
            .prefix_cache
            .as_ref()
            .map_or(DEFAULT_KV_PAGE_SIZE, |p| p.page_size.max(1));

        let runtime_opts = MuseGlimmerRuntimeOptions {
            max_context: context,
            max_batch_tokens,
            kv_format: engine_config.kv_format,
            swa_dtype: SwaRingDtype::Bf16,
            page_size,
            round_qk_bf16: true,
            load_vision: true,
            extra_kernels,
        };

        let mut model = MuseGlimmerModel::open(directory, runtime_opts)
            .map_err(|err| EngineError::Model(err.to_string()))?;

        if let Some(warn) = model.centering_warning() {
            eprintln!("{warn}");
        }
        if let Some(warn) = model.vision_fallback_warning() {
            eprintln!("{warn}");
        }

        // Apple9+ ANE FFN co-prefill (idempotent SWA-ring-safe retry handled in `MuseGlimmerModel`).
        let prefill_summary = if engine_config.disable_ane_accelerate {
            PrefillAccelerationSummary::gpu_disabled_flag()
        } else if open_options.disable_async_schedule {
            PrefillAccelerationSummary::gpu_reason("disabled (--no-async-schedule)")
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
        let max_concurrency = engine_config.max_concurrency.clamp(1, crate::GROUP_LIMIT);
        let (speculator, spec_summary) = match spec_cfg {
            Some(sc) => try_open_muse_glimmer_speculator(
                &model,
                sc,
                max_concurrency,
                open_options.speculative_max_proposals,
            )?,
            None => (
                None,
                SpeculativeSummary::Off {
                    reason: if open_options.disable_speculative {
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
            let weights_key = derive_muse_glimmer_weights_key(directory, None);
            let layout_key = muse_glimmer_layout_tag(
                &cfg,
                engine_config.kv_format,
                model.options().swa_dtype,
                page_size,
                swa_ring_capacity,
                drafter_tag.as_deref(),
            );
            let cache = MuseGlimmerPrefixCache::open(
                pcfg,
                explicit_cold.as_ref(),
                open_options.cold_dir_optional,
                MODEL_TYPE,
                &weights_key,
                &layout_key,
                geometry,
            )?;
            let summary = PrefixCacheSummary::On {
                page_size,
                hot_budget_bytes: pcfg.hot_bytes,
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
                model_type: MODEL_TYPE.to_string(),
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
                                // Drafter snapshot absent or mismatched: safely drop to non-restored
                                // or keep target KV and disable drafter for this lane?
                                // Re-running from 0 when drafter is active would waste KV hit;
                                // instead disable drafter ONLY on this lane if snapshot missing,
                                // EXCEPT when hit_len == 0.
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
        let seed = job.request.seed.unwrap_or(0);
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
            session,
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

        let t0 = Instant::now();
        let logits = match self.model.forward_chunk(
            &mut lane.session,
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
                self.save_prefix_checkpoint(
                    &lane.prompt_tokens[..chunk_end],
                    &lane.session,
                    lane.drafter_ctx.as_ref(),
                    is_turn,
                );
            }
        }

        if !is_final_chunk {
            return None;
        }

        // End of prompt prefill: cache full prompt checkpoint (including ColdTier-eligible
        // page-aligned prefix if prompt_len isn't page-aligned, AND exact prompt_len in hot RAM!).
        if lane.can_cache_prefix {
            self.save_prefix_checkpoint(
                &lane.prompt_tokens,
                &lane.session,
                lane.drafter_ctx.as_ref(),
                true,
            );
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
                    let room = self.info.context.saturating_sub(lane.session.seq_len());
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
                    let inject_start = lane.session.seq_len();
                    let cap_opt = if lane.drafter_ctx.is_some() {
                        self.speculator.as_ref().map(|s| &s.capture)
                    } else {
                        None
                    };
                    logits = match self.model.forward_chunk(
                        &mut lane.session,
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

        // Check `max_tokens == 1` or context full.
        if generated_tokens.len() >= lane.max_tokens
            || lane.session.seq_len() + 1 >= self.info.context
        {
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

        // Transition into active decode lane (`pending_token = first_tok`).
        // Replace placeholder session/job in PrefillLane cleanly by taking ownership
        // via a dummy swap? We own `PrefillLane` only by `&mut`; better to return
        // a transition enum! Let's let the caller move `PrefillLane` directly.
        let mut decode = DecodeLane {
            job: Job {
                request: GenerationRequest::from_prompt(""),
                events: Arc::clone(&lane.job.events),
                cancel: lane.job.cancel.clone(),
            },
            session: std::mem::replace(
                &mut lane.session,
                self.model
                    .new_session()
                    .expect("placeholder session allocation"),
            ),
            drafter_ctx: lane.drafter_ctx.take(),
            prompt_tokens: std::mem::take(&mut lane.prompt_tokens),
            generated_tokens,
            cached_prefix_len: lane.cached_prefix_len,
            pending_token: first_tok,
            counts,
            history_ring,
            sampling: lane.sampling,
            banned: std::mem::take(&mut lane.banned),
            seed: lane.seed,
            step: 1,
            max_tokens: lane.max_tokens,
            ignore_eos: lane.ignore_eos,
            emitter,
            thinking_budget,
        };
        decode.record_history_token(first_tok);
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

    /// Execute one decode step (either DFlash-2 speculative verification with
    /// SWA-ring + global-KV rollback, or baseline 1-token step) for `lane`.
    fn step_decode_lane(&mut self, lane: &mut DecodeLane, intake: &ContinuousIntake<'_>) -> bool {
        if lane.job.is_cancelled() {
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

        // Inject forced thinking-budget closure if triggered on the previous token.
        if lane
            .thinking_budget
            .as_ref()
            .is_some_and(ThinkingBudgetState::has_pending_close)
        {
            return self.inject_thinking_closure(lane, intake);
        }

        #[cfg(test)]
        {
            self.decode_forwards_count += 1;
        }

        let remaining_tokens = lane.max_tokens.saturating_sub(lane.generated_tokens.len());
        let room = self.info.context.saturating_sub(lane.session.seq_len());
        let can_speculate = self.speculator.is_some()
            && lane.drafter_ctx.is_some()
            && remaining_tokens >= 2
            && room >= 3;

        if can_speculate {
            return self.step_decode_lane_speculative(lane, intake, remaining_tokens, room);
        }

        let start_pos = lane.session.seq_len();
        let capture_opt = if lane.drafter_ctx.is_some() {
            self.speculator.as_ref().map(|s| &s.capture)
        } else {
            None
        };
        let logits = match self.model.forward_chunk(
            &mut lane.session,
            &[lane.pending_token],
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
                .commit_captured(&self.model, ctx, 0, 1, start_pos as u64)
                .is_err()
            {
                lane.drafter_ctx = None;
            }
        }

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

    /// Run one DFlash-2 speculative verification step on `lane` with exact
    /// greedy / lossless stochastic verification, `thinking_budget` tail
    /// truncation, clean SWA-ring (`compact_swa_tree`) + global KV rollback,
    /// and lockstep drafter hidden-state commit.
    fn step_decode_lane_speculative(
        &mut self,
        lane: &mut DecodeLane,
        intake: &ContinuousIntake<'_>,
        remaining_tokens: usize,
        room: usize,
    ) -> bool {
        let base_len = lane.session.seq_len();
        let max_draft = (remaining_tokens - 1).min(room.saturating_sub(2)).min(15);
        let is_greedy = lane.sampling.temperature <= 0.0;

        // 1. Draft candidate chain on the target's Metal device.
        let (verify_tokens, stochastic_chain) = {
            let Some(spec) = self.speculator.as_mut() else {
                return true;
            };
            let Some(ctx) = lane.drafter_ctx.as_ref() else {
                return true;
            };
            if is_greedy {
                let mut proposed = spec
                    .draft_greedy_chain(
                        &self.model,
                        ctx,
                        lane.pending_token,
                        base_len as u64,
                        max_draft,
                    )
                    .unwrap_or_default();
                // Filter out banned tokens (e.g. masked EOS on ignore_eos).
                if let Some(bad) = proposed.iter().position(|t| lane.banned.contains(t)) {
                    proposed.truncate(bad);
                }
                let mut vt = Vec::with_capacity(1 + proposed.len());
                vt.push(lane.pending_token);
                vt.extend_from_slice(&proposed);
                (vt, None)
            } else {
                let cfg = DraftSampleConfig {
                    temperature: lane.sampling.temperature,
                    top_k: lane.sampling.top_k,
                    top_p: lane.sampling.top_p,
                    min_p: lane.sampling.min_p,
                    seed: lane.seed,
                    step_base: lane.step,
                };
                match spec.draft_stochastic_chain(
                    &self.model,
                    ctx,
                    lane.pending_token,
                    base_len as u64,
                    max_draft,
                    cfg,
                ) {
                    Ok(chain) => {
                        let vt = chain.tokens();
                        (vt, Some(chain))
                    }
                    Err(_) => (vec![lane.pending_token], None),
                }
            }
        };

        let w = verify_tokens.len();
        let depths: Vec<u32> = (0..w as u32).collect();
        let anc_masks: Vec<u32> = (0..w as u32).map(|i| (1u32 << (i + 1)) - 1).collect();

        // 2. Verify entire block `[anchor, d_1, ..., d_k]` in one target forward_tree.
        let capture_ref = self.speculator.as_ref().map(|s| &s.capture);
        let logits = match self.model.forward_tree(
            &mut lane.session,
            &verify_tokens,
            &depths,
            &anc_masks,
            capture_ref,
        ) {
            Ok(l) => l,
            Err(err) => {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_model_error(err));
                intake.forget_job(&events);
                return false;
            }
        };

        // 3. Exact target verification walking row 0..w against baseline distribution.
        let vocab = self.info.vocab_size;
        let sampler_params = to_sampler_params(lane.sampling);
        let mut sim_counts = lane.counts.clone();
        let mut sim_ring = lane.history_ring.clone();
        let mut sim_step = lane.step;
        let mut accepted_drafts = 0usize;
        let mut bonus_token: Option<u32> = None;

        let record_sim = |tok: u32, counts: &mut [u32], ring: &mut VecDeque<u32>, limit: usize| {
            if limit == 0 {
                return;
            }
            let idx = tok as usize;
            if idx < counts.len() {
                counts[idx] = counts[idx].saturating_add(1);
            }
            if limit != SUFFIX_REPETITION_ALL {
                ring.push_back(tok);
                while ring.len() > limit {
                    if let Some(ev) = ring.pop_front() {
                        let eidx = ev as usize;
                        if eidx < counts.len() {
                            counts[eidx] = counts[eidx].saturating_sub(1);
                        }
                    }
                }
            }
        };

        for r in 0..w {
            let row_logits = &logits[r * vocab..(r + 1) * vocab];
            let input = SampleCpuInput {
                logits: row_logits,
                counts: &sim_counts,
                banned: &lane.banned,
                params: sampler_params,
                seed: lane.seed,
                step: sim_step,
            };
            sim_step += 1;

            if r + 1 < w {
                let draft_tok = verify_tokens[r + 1];
                if is_greedy {
                    let target_tok = match sample_cpu(&input) {
                        Ok(t) => t,
                        Err(ReferenceError::NoCandidates) => {
                            let events = Arc::clone(&lane.job.events);
                            lane.job.fail(GenerationError::NoCandidates);
                            intake.forget_job(&events);
                            return false;
                        }
                    };
                    if target_tok == draft_tok {
                        accepted_drafts += 1;
                        record_sim(
                            draft_tok,
                            &mut sim_counts,
                            &mut sim_ring,
                            lane.sampling.suffix_repetition_length,
                        );
                    } else {
                        bonus_token = Some(target_tok);
                        break;
                    }
                } else if let Some(chain) = &stochastic_chain {
                    let step_info = &chain.steps[r];
                    let cand_slot = step_info.cand_ids.iter().position(|&id| id == draft_tok);
                    let outcome = if let Some(slot) = cand_slot {
                        let child = TreeChildInput {
                            child_row: r + 1,
                            cand_slot: slot,
                            cand_probs: &step_info.cand_probs,
                        };
                        sample_tree_reject_node(&input, &step_info.cand_ids, &[child])
                    } else {
                        sample_cpu(&input).map(TreeNodeOutcome::RejectedBonus)
                    };
                    match outcome {
                        Ok(TreeNodeOutcome::AcceptedChild(_)) => {
                            accepted_drafts += 1;
                            record_sim(
                                draft_tok,
                                &mut sim_counts,
                                &mut sim_ring,
                                lane.sampling.suffix_repetition_length,
                            );
                        }
                        Ok(TreeNodeOutcome::RejectedBonus(tok)) => {
                            bonus_token = Some(tok);
                            break;
                        }
                        Err(ReferenceError::NoCandidates) => {
                            let events = Arc::clone(&lane.job.events);
                            lane.job.fail(GenerationError::NoCandidates);
                            intake.forget_job(&events);
                            return false;
                        }
                    }
                }
            } else {
                // Final bonus token from last verified row `w - 1`.
                match sample_cpu(&input) {
                    Ok(t) => bonus_token = Some(t),
                    Err(ReferenceError::NoCandidates) => {
                        let events = Arc::clone(&lane.job.events);
                        lane.job.fail(GenerationError::NoCandidates);
                        intake.forget_job(&events);
                        return false;
                    }
                }
            }
        }

        // Emitted sequence from this round: `[d_1, ..., d_{accepted_drafts}, bonus_token]`.
        let mut emitted = Vec::with_capacity(accepted_drafts + 1);
        for i in 0..accepted_drafts {
            emitted.push(verify_tokens[i + 1]);
        }
        if let Some(bt) = bonus_token {
            emitted.push(bt);
        }

        // Truncate accepted tail at `thinking_budget` boundary before committing KV/SWA/drafter!
        let budget_keep = lane
            .thinking_budget
            .as_ref()
            .map_or(emitted.len(), |tb| tb.preview_keep_len(&emitted));
        emitted.truncate(budget_keep.max(1));

        // Determine how many rows of `verify_tokens = [anchor, d_1, ..., d_k]` stay in KV/SWA.
        // If `emitted.len() <= accepted_drafts`, the last emitted token is `d_{emitted.len()}`,
        // which stays pending (so `kept_rows = emitted.len()`, keeping `anchor` + `d_1..d_{len-1}`).
        // If `emitted.len() == accepted_drafts + 1`, `bonus_token` stays pending and
        // `kept_rows = 1 + accepted_drafts` (`anchor` + `d_1..d_{accepted_drafts}`).
        let kept_rows = emitted.len().min(1 + accepted_drafts).max(1);

        // 4. Clean SWA ring compaction + global paged KV rollback on any rejected/truncated tail.
        if kept_rows < w {
            let kept_indices: Vec<u32> = (0..kept_rows as u32).collect();
            if let Err(err) =
                lane.session
                    .compact_swa_tree(self.model.device(), base_len, &kept_indices)
            {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_model_error(err));
                intake.forget_job(&events);
                return false;
            }
        }

        // 5. Commit ONLY surviving `kept_rows` hidden states into `drafter_ctx`.
        if let (Some(spec), Some(ctx)) = (&self.speculator, lane.drafter_ctx.as_mut()) {
            if spec
                .commit_captured(&self.model, ctx, 0, kept_rows, base_len as u64)
                .is_err()
            {
                lane.drafter_ctx = None;
            }
        }

        // 6. Emit accepted + bonus tokens in exact order, stopping cleanly on EOS/stop/length.
        for tok in emitted {
            lane.step += 1;
            if !self.emit_decoded_token(lane, tok, intake) {
                return false;
            }
            if lane
                .thinking_budget
                .as_ref()
                .is_some_and(ThinkingBudgetState::has_pending_close)
            {
                break;
            }
        }
        true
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

            // Advance one decode round across all active decode lanes (`1..=8`).
            if !decoding.is_empty() {
                let t0 = Instant::now();
                let mut next_decoding = Vec::with_capacity(decoding.len());
                for mut lane in decoding {
                    if self.step_decode_lane(&mut lane, intake) {
                        next_decoding.push(lane);
                    }
                }
                decoding = next_decoding;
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
            let pcfg = test_prefix_cache_config(16, "mglm-spec", None);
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
    }
}
