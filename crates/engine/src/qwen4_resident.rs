//! Resident execution thread implementation for `Qwen4-35B-A3B` (`qwen4_moe`).
//!
//! Owns the uploaded [`Qwen4Model`], pooled [`Qwen4Session`] instances, bounded
//! LRU [`Qwen4SessionSnapshot`] prefix cache with optional SSD [`ColdTier`]
//! backing, [`Qwen4Tokenizer`], [`Qwen4ChatTemplate`], and macOS VM
//! memory-pressure guard on the engine's dedicated execution thread.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::{self, Write as _};
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cache::cold::{
    crc32c, ColdConfig, ColdError, ColdEvent, ColdRestore, ColdTier, Crc32c, EvictionPolicy,
    NamespaceDigest, RestorePoint, DEFAULT_QUEUE_BYTES,
};
use cache::page::{Page, PageRef};
use cache::Namespace;
use dflash2::model::{
    encode_bf16_strided, encode_fp8_strided, BatchContextCommit, BatchDraftLane,
    DrafterBatchScratch, DrafterWeight, PendingCommitSpec,
};
use dflash2::selector::{DraftTree, LookupAcceptance, LookupAgreement, LookupObservation};
use dflash2::{
    merge_qwen_draft_vocab_leading, qwen_draft_vocab_leading_for_window, required_dflash2_kernels,
    CalibrationLabel, CalibrationTracker, DraftAheadLaneInput, DraftAheadState,
    DraftAheadTailConfig, Drafter, DrafterContext, DrafterContextSnapshot, DrafterGpuStateCapture,
    DrafterScratch, MetalVocabHead, MetalVocabularyRef, TargetVocabulary,
    STANDALONE_DRAFTER_KERNELS,
};
use metal::dflash::{
    encode_capture_gather_at, encode_capture_stage_bf16_ring, encode_draft_context_kv_ring_bf16,
    encode_rmsnorm as encode_dflash_rmsnorm, DraftAheadLaneMeta, DraftAttentionShape, WalkGate,
};
use qwen3_5::state_codec::{dequantize_i8_b32_layer, quantize_i8_b32_layer, CachedStateFormat};
use qwen3_5::{CaptureGeometry as QwenCaptureGeometry, CapturePlan as QwenCapturePlan};
use qwen4::chat::{
    resolve_reasoning_effort, ChatContent, ChatMessage, ChatRole, ChatToolCall,
    ContentPart as Qwen4ContentPart, Qwen4ChatTemplate, Qwen4Tokenizer, ReasoningEffort,
    RenderOptions,
};
use qwen4::config::{
    is_qwen4_gguf_backbone_header, Qwen4Config, Qwen4LayerType, Qwen4VisionConfig,
    GGUF_ARCHITECTURE, MODEL_TYPE, QWEN3VL_MERGER_PROJECTOR_TYPE,
};
use qwen4::model::{
    compute_chunk_prefix_ids, GdnInt8RestoreSlice, GdnInt8SnapshotEntry, GdnSnapshotEntry,
    QsaIndexerFormat, QsaKvChunk, Qwen4ChunkedSnapshot, Qwen4GgmlVocabWeight,
    Qwen4GpuCaptureHostMeta, Qwen4GpuStateCapture, Qwen4GpuTreeBuffers, Qwen4InLoopCheckpoint,
    Qwen4Model, Qwen4ModelError, Qwen4RuntimeOptions, Qwen4Session, Qwen4SessionSnapshot,
    Qwen4Spec1SyncLane, Qwen4SpecLaneInput, VisionInjection, QWEN4_KV_CHUNK_TOKENS,
};
use qwen4::ple::{GgufPleFormat, DEFAULT_GGUF_PLE_CACHE_BYTES};
use qwen4::vision::VisionGrid;
use qwen4::weights::{Qwen4GgufFormatSummary, Qwen4GgufVocabDtype, Qwen4GgufWeights, Qwen4Weights};
use qwen4::{
    discover_compatible_mmproj, inspect_mmproj_gguf, MmprojDiscovery, MmprojHeaderMetadata,
    MmprojPrecision,
};
use sampling::verify_match::StopIds;
use serde_json::{json, Value as JsonValue};
use spec::gate::{DeviceReport, GateBytes, MemoryGate};
use spec::lookup::{degrade, Degraded, LookupIndex, LookupWindow};
use spec::{LaneVerifyInput, VerifyBudget, VerifyBudgetConfig, VerifyCostRegime};
use vision::decode::decode_to_rgb;
use vision::geometry::PatchGeometry;
use vision::positions::{
    build_position_table_with_max_tokens, PlaceholderKind, RowToken,
    VisionGrid as PositionVisionGrid, VisionSpan,
};
use vision::resample::{PROCESSOR_MEAN, PROCESSOR_STD};
use vision::{plan_request_with_limits, RequestLimits, VisualPlan};

use crate::config::{EngineConfig, EngineOpenOptions, ExpertResidencyPolicy, SpeculativeConfig};
use crate::engine::{ContinuousIntake, Job, PrefixAffinity, Resident};
use crate::error::{invalid, EngineError, GenerationError};
use crate::expert_hotset::{
    init_hotset_tracker_and_prewarm, load_startup_hotset_profile, maybe_save_hotset,
    ExpertHotsetTracker,
};
use crate::info::EngineInfo;
use crate::memory_guard::{
    HotCacheStats, MemoryGuard, MemoryPressureLevel, MemoryPressureSource,
    WARN_DEFICIT_SHED_FRACTION, WARN_MAX_SHED_BYTES,
};
use crate::prefix_cache::{
    cold_record_namespace, cold_refusal_is_ordinary, cold_unix_ms, ColdCacheConfig,
    ColdCheckpointFingerprint, PrefixCacheConfig,
};
use crate::request::{
    ContentPart, GenerationRequest, Message, Role, VisualKind, VisualSource, REASONING_EFFORTS,
};
use crate::sampling::{
    resolve_sampling_seed, SamplingOverrides, SamplingParams, SamplingResolution,
    SUFFIX_REPETITION_ALL,
};
use crate::scheduler_policy::{
    plan_contended_prefill_chunk_rows, select_next_prefill_slot, AsyncLookupIndex,
    PrefillCandidate, PrefillLatencyTracker, SpecRunStats, TimeDebtController,
    DEFAULT_DECODE_SHARE, LONG_KV_CONTENDED_DECODE_GAP_MS, MIN_CONTENDED_CHUNK_ROWS,
    SHORT_KV_MAX_TOKENS,
};
use crate::speculative::{
    resolve_spec_tree_walk, spec_max_lanes_with_default, DEFAULT_SPEC_MAX_LANES,
};
use crate::startup_log::{format_gguf_ple_summary_with_format, VisionSummary};
use crate::stream::{FinishReason, Outcome};
use crate::thinking::{ThinkingBoundary, ThinkingBudgetState, ThinkingStepOutcome};

const GENERATION_CONFIG_FILE: &str = "generation_config.json";
const TOK_IM_END: &str = "<|im_end|>";
const TOK_ENDOFTEXT: &str = "<|endoftext|>";
const TOK_THINK_OPEN: &str = "<think>";
const TOK_THINK_CLOSE: &str = "</think>";

/// Cold (uncontended) prefill chunk size.
const PREFILL_COLD_CHUNK_ROWS: usize = 2048;

/// Maximum number of intermediate (turn-boundary + periodic stride) prefix
/// checkpoints planned during a single Qwen4 prefill so host-RAM snapshot
/// overhead remains strictly bounded on long prompts.
const MAX_QWEN4_INTERMEDIATE_CHECKPOINTS: usize = 6;

/// Minimum prefix depth (in multiples of `page_size`) before planning or
/// capturing a Qwen4 prefix checkpoint (`4 * 32 = 128` tokens).
///
/// Every `Qwen4SessionSnapshot` copies ~64 MiB of FP32 GDN recurrent/conv
/// state across 30 layers, so splitting short prompts (`<= 128` tokens) costs
/// multiple full-model weight passes plus synchronous GPU->CPU state readbacks
/// that exceed full uncached prefill latency.
const MIN_QWEN4_CHECKPOINT_PAGES: usize = 4;

/// Fraction of post-weight UMA headroom (`1/4` = 25%) dedicated to
/// chunk-shared host-RAM [`Qwen4ChunkedSnapshot`] caching, clamped to
/// `[MIN_QWEN4_PREFIX_CACHE_BYTES, MAX_CONFIGURED_QWEN4_PREFIX_CACHE_BYTES]`.
/// Holds concurrent 128K conversations hot via shared immutable QSA chunks while
/// keeping Peak RSS well below 28–30 GiB on 64 GiB Apple Silicon (with GPU
/// weights resident in `StorageModePrivate`).
const QWEN4_UMA_HOT_CACHE_DIVISOR: usize = 4;

/// Cold-tier page-aligned checkpoint cadence (`16,384` tokens) on resumed
/// multi-turn continuations so normal turns run as a single prefill forward
/// (`depth = prompt_len`) while still refreshing SSD cold state every 16K tokens.
const QWEN4_COLD_CONTINUATION_STRIDE: usize = 16 * 1024;

/// Recent branch-anchor bucket width (`4,096` tokens) within the trailing
/// [`QWEN4_COLD_CONTINUATION_STRIDE`] (`16,384`-token) window. Retaining the
/// deepest page-aligned ancestor per 4K bucket preserves prior turn heads and
/// recent intermediate checkpoints for shorter retry/compaction branches while
/// sharing 100% of completed `Arc<QsaKvChunk>`s.
const QWEN4_RECENT_BRANCH_STRIDE: usize = 4 * 1024;

/// Target contended prefill chunk duration (in ms) for Qwen4's 40-layer,
/// 256-expert sparse MoE. On Apple Silicon UMA, once a chunk reaches `>= 128`
/// rows virtually all 256 routed experts activate (`~55 ms` fixed weight-read
/// floor per chunk). Sizing the contended gap target to `500 ms` amortizes the
/// fixed expert weight read to `>= 80%` Roofline efficiency (`1024–2048` rows
/// on M5 Max, scaling down proportionally on slower chips) while `TimeDebtController`
/// pays back `decode_share = 0.5` as uninterrupted speculative decode bursts.
const QWEN4_CONTENDED_DECODE_GAP_MS: f64 = 500.0;

/// Minimum contended prefill chunk rows for 256-expert sparse MoE at short KV
/// (`< SHORT_KV_MAX_TOKENS`) so fixed expert-weight reads (`~55 ms`) stay amortized.
const QWEN4_MIN_CONTENDED_CHUNK_ROWS: usize = 512;

/// Minimum contended prefill chunk rows at long KV (`>= SHORT_KV_MAX_TOKENS`):
/// `256` rows = `4 x BM=64` dense TensorOps tiles (`8.0` tokens/expert average),
/// keeping long-KV contended decode pauses bounded around `~65 ms`.
const QWEN4_LONG_KV_MIN_CONTENDED_CHUNK_ROWS: usize = 256;

const fn qwen4_min_contended_chunk_rows(kv_tokens: usize) -> usize {
    if kv_tokens >= SHORT_KV_MAX_TOKENS {
        QWEN4_LONG_KV_MIN_CONTENDED_CHUNK_ROWS
    } else {
        QWEN4_MIN_CONTENDED_CHUNK_ROWS
    }
}

/// Parallel `F_NOCACHE` cold-chunk restore queue depth (`QD = 8`) saturating
/// Apple Silicon NVMe read throughput and multi-core CRC32C verification.
const COLD_CHUNK_LOAD_QD: usize = 8;

/// Brief yield between consecutive background `.q4c` chunk writes while
/// foreground GPU inference or cold-tier restore is active so NVMe writes do
/// not starve 4 KiB `ple-rows.bin` random `pread`s.
const COLD_CHUNK_FOREGROUND_YIELD: Duration = Duration::from_millis(2);

/// Upper bound on retained `qsa_staging_buf` bytes per pooled [`Qwen4CaptureSlot`]
/// (`256 MiB`, ~12 full 1,024-token `bf16` QSA chunks). Slots that grew larger
/// during a cold multi-chunk warmup are dropped on return instead of staying
/// permanently wired across subsequent turns.
const MAX_RETAINED_QSA_STAGING_BYTES: usize = 256 * 1024 * 1024;

/// Minimum page-aligned gain (`4 * page_size = 128` tokens) past the best hot
/// match required before planting a Radix-LCP miss anchor checkpoint.
const LCP_ANCHOR_MIN_GAIN_PAGES: usize = 4;

/// Fallback host-RAM prefix checkpoint budget retained by [`Qwen4PrefixCache`]
/// when no explicit budget is configured (`7 GiB` holds both 128K `Bf16`
/// conversations' unique shared chunks hot in RAM simultaneously on 64–128 GiB
/// Apple Silicon).
const MAX_QWEN4_PREFIX_CACHE_BYTES: usize = 7 * 1024 * 1024 * 1024;

/// Minimum context-geometry-derived auto host-RAM hot cache budget (`512 MiB`)
/// before clamping to post-weight UMA headroom (`uma_remaining / 4`).
const MIN_QWEN4_AUTO_HOT_CACHE_BYTES: usize = 512 * 1024 * 1024;

/// Exact byte size of one full-context (`max_context` tokens) chunk-shared Qwen4
/// prefix checkpoint (`QSA` KV + `QSA` pooled/tail indexer keys + `GDN` cached
/// state + optional DFlash2 drafter KV ring) used to size the auto hot RAM budget
/// from real tensor geometry rather than a fixed magic byte count.
pub(crate) fn qwen4_full_context_checkpoint_bytes(
    cfg: &Qwen4Config,
    max_context: usize,
    kv_format: metal::kv_pool::KvFormat,
    cached_state_format: CachedStateFormat,
    drafter_geo: Option<&dflash2::DrafterGeometry>,
) -> usize {
    let text = &cfg.text;
    let qsa_layers = text
        .layer_types
        .iter()
        .filter(|&&t| t == qwen4::Qwen4LayerType::QwenSparseAttention)
        .count();
    let gdn_layers = text.num_hidden_layers.saturating_sub(qsa_layers);
    let kv_dim = text.num_key_value_heads.saturating_mul(text.head_dim);
    let qsa_kv_bytes = match kv_format {
        metal::kv_pool::KvFormat::Fp32 => qsa_layers
            .saturating_mul(2)
            .saturating_mul(max_context)
            .saturating_mul(kv_dim.saturating_mul(size_of::<f32>())),
        metal::kv_pool::KvFormat::Bf16 => qsa_layers
            .saturating_mul(2)
            .saturating_mul(max_context)
            .saturating_mul(kv_dim.saturating_mul(size_of::<u16>())),
        metal::kv_pool::KvFormat::Int8 => qsa_layers
            .saturating_mul(2)
            .saturating_mul(max_context)
            .saturating_mul(metal::nn::state_codec::state_codec_i8_b32_layer_bytes(
                kv_dim,
            )),
        metal::kv_pool::KvFormat::HqK4V3 => qsa_layers
            .saturating_mul(max_context)
            .saturating_mul(text.num_key_value_heads)
            .saturating_mul(kv_format.bytes_per_token_per_head(text.head_dim)),
    };
    let compress = text.indexer_compress_ratio.max(1);
    let idx_tail_raw_bytes = qsa_layers
        .saturating_mul(compress.saturating_sub(1))
        .saturating_mul(text.indexer_head_dim)
        .saturating_mul(size_of::<f32>());
    let idx_pooled_bytes = qsa_layers
        .saturating_mul(max_context.div_ceil(compress))
        .saturating_mul(text.indexer_head_dim)
        .saturating_mul(size_of::<u16>());
    let gdn_elems = text
        .linear_num_value_heads
        .saturating_mul(text.linear_key_head_dim)
        .saturating_mul(text.linear_value_head_dim);
    let gdn_layer_bytes = match cached_state_format {
        CachedStateFormat::Int8 => {
            metal::nn::state_codec::state_codec_i8_b32_layer_bytes(gdn_elems)
        }
        CachedStateFormat::Exact => gdn_elems.saturating_mul(size_of::<u16>()),
    };
    let gdn_bytes = gdn_layers.saturating_mul(gdn_layer_bytes);
    let drafter_bytes = drafter_geo.map_or(0, |g| {
        let rows = if g.sliding_window > 0 {
            g.sliding_window.min(max_context)
        } else {
            max_context
        };
        let row_bytes = g.attention.kv_dim.saturating_mul(size_of::<u16>());
        g.layers
            .saturating_mul(2)
            .saturating_mul(rows)
            .saturating_mul(row_bytes)
    });
    qsa_kv_bytes
        .saturating_add(idx_tail_raw_bytes)
        .saturating_add(idx_pooled_bytes)
        .saturating_add(gdn_bytes)
        .saturating_add(drafter_bytes)
}

/// Derive the default host-RAM prefix-cache hot budget from exact checkpoint
/// geometry (`single_ckpt_bytes * (max_concurrency + 1)`) for both hot-only and
/// cold-tier configurations, bounded by `[512 MiB, uma_remaining / 4]`.
fn qwen4_auto_hot_budget_bytes(
    single_ckpt_bytes: usize,
    max_concurrency: usize,
    uma_remaining: usize,
) -> usize {
    let geo_cap = single_ckpt_bytes
        .saturating_mul(max_concurrency.max(1).saturating_add(1))
        .clamp(
            MIN_QWEN4_AUTO_HOT_CACHE_BYTES,
            MAX_CONFIGURED_QWEN4_PREFIX_CACHE_BYTES,
        );
    let uma_cap =
        (uma_remaining / QWEN4_UMA_HOT_CACHE_DIVISOR).min(MAX_CONFIGURED_QWEN4_PREFIX_CACHE_BYTES);
    if uma_cap == 0 {
        MIN_QWEN4_AUTO_HOT_CACHE_BYTES
    } else {
        geo_cap.min(uma_cap)
    }
}

/// Upper safety cap (`16 GiB`) for an explicitly configured host-RAM budget.
const MAX_CONFIGURED_QWEN4_PREFIX_CACHE_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// Upper bound (`3 GiB`) on in-flight serialized cold-tier SSD write queue bytes
/// matching the exact byte size of one full 128K `Bf16` + exact-state Qwen4
/// checkpoint (`~2.9 GiB`) so deep `Bf16` checkpoints are never dropped.
const MAX_QWEN4_COLD_QUEUE_BYTES: u64 = 3 * 1024 * 1024 * 1024;

/// Maximum prompt-only [`LookupIndex`] snapshots retained across turns so
/// multi-turn continuations incrementally extend only the new delta tokens in
/// `< 1 ms` instead of rebuilding a 100K suffix automaton from scratch.
const MAX_CACHED_PROMPT_LOOKUP_INDICES: usize = 4;

/// Bounded background cold-encoder channel depth (`1` pending checkpoint).
const COLD_ENCODE_CHANNEL_CAP: usize = 1;

/// Polling cadence while awaiting a cold-tier SSD adopt completion.
const COLD_ADOPT_POLL_INTERVAL: Duration = Duration::from_millis(2);

/// Maximum wait while flushing pending cold-tier SSD writes on shutdown.
const COLD_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum number of strictly later-arriving requests that may complete prefill
/// ahead of a waiting older prefill before that older prefill runs unconditionally
/// (request-completion bounded-overtake SRPT).
const MAX_SRPT_OVERTAKES: usize = 4;

/// Active decode lanes with at most this many remaining generated tokens are
/// protected from contending prefill chunks for a bounded number of rounds.
const SHORT_TAIL_DECODE_TOKENS: usize = 16;

/// Upper bound on consecutive decode rounds held for short-tail protection.
const SHORT_TAIL_DECODE_HOLD_MAX_ROUNDS: usize = 4;

/// Native Qwen4 + OpenAI-compatible wire `reasoning_effort` tokens admitted
/// alongside [`REASONING_EFFORTS`].
const QWEN4_EXTRA_EFFORTS: &[&str] = &["off", "none", "no_think", "minimal", "high", "max"];

/// Minimum host `IQ4_NL` PLE Clock-LRU cache budget (`4 MiB`) when an
/// external NVMe PLE shard is present and UMA allows.
const MIN_AUTO_GGUF_PLE_CACHE_BYTES: usize = 4 * 1024 * 1024;

/// Fraction divisor (`1/8`) of post-weight, post-active-session UMA headroom
/// allotted to the GGUF host `IQ4_NL` PLE Clock-LRU cache.
const GGUF_PLE_UMA_DIVISOR: usize = 8;

/// Maximum GGUF header bytes folded into a fast `mmproj` fingerprint.
const MAX_MMPROJ_HEADER_FINGERPRINT_BYTES: usize = 1024 * 1024;

/// Strided payload window bytes (`64 KiB`) sampled at head/midpoint/tail when
/// fingerprinting GGUF `mmproj` and backbone shards for Cold Tier isolation.
const GGUF_PAYLOAD_SAMPLE_BYTES: usize = 64 * 1024;

/// Unified post-weight, post-active-session UMA budget partition for GGUF
/// `qwen4exp` checkpoints (host `IQ4_NL` PLE Clock-LRU + hot RAM prefix cache).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Qwen4UnifiedUmaBudgets {
    uma_remaining_bytes: usize,
    ple_host_cache_bytes: usize,
    hot_prefix_bytes: usize,
}

/// Partition host `IQ4_NL` PLE Clock-LRU and hot RAM prefix cache budgets from
/// one unified post-weight, post-active-session `uma_remaining` budget so the
/// two host caches never oversubscribe UMA.
fn compute_qwen4_gguf_uma_budgets(
    working_set_bytes: u64,
    gpu_resident_bytes: u64,
    single_ckpt_bytes: usize,
    max_concurrency: usize,
    ple_nvme_bytes: u64,
    prefix_cfg: Option<&PrefixCacheConfig>,
) -> Qwen4UnifiedUmaBudgets {
    let active_sessions = (single_ckpt_bytes as u64).saturating_mul(max_concurrency.max(1) as u64);
    let uma_remaining_u64 = working_set_bytes
        .saturating_sub(gpu_resident_bytes)
        .saturating_sub(active_sessions);
    let uma_remaining_bytes = usize::try_from(uma_remaining_u64).unwrap_or(usize::MAX);

    let ple_host_cache_bytes = if ple_nvme_bytes == 0 || uma_remaining_bytes == 0 {
        0
    } else {
        // Reserve enough host RAM for the NVMe PLE table (compressed ~90 B/row
        // payload plus Clock-LRU slot metadata and hash-table slack) up to
        // `DEFAULT_GGUF_PLE_CACHE_BYTES`, strictly bounded by post-weight UMA.
        const PLE_HOST_CACHE_OVERHEAD_FACTOR: usize = 4;
        let nvme_with_overhead = usize::try_from(ple_nvme_bytes)
            .unwrap_or(usize::MAX)
            .saturating_mul(PLE_HOST_CACHE_OVERHEAD_FACTOR)
            .max(4096);
        let capped = DEFAULT_GGUF_PLE_CACHE_BYTES.min(nvme_with_overhead);
        let uma_share = uma_remaining_bytes / GGUF_PLE_UMA_DIVISOR;
        if uma_share >= MIN_AUTO_GGUF_PLE_CACHE_BYTES {
            capped.min(uma_share)
        } else {
            capped.min(uma_remaining_bytes / QWEN4_UMA_HOT_CACHE_DIVISOR)
        }
    };

    let post_ple_uma = uma_remaining_bytes.saturating_sub(ple_host_cache_bytes);
    let uma_prefix_cap =
        (post_ple_uma / QWEN4_UMA_HOT_CACHE_DIVISOR).min(MAX_CONFIGURED_QWEN4_PREFIX_CACHE_BYTES);
    let geometry_target = single_ckpt_bytes
        .saturating_mul(max_concurrency.max(1).saturating_add(1))
        .clamp(
            MIN_QWEN4_AUTO_HOT_CACHE_BYTES.min(uma_prefix_cap),
            MAX_CONFIGURED_QWEN4_PREFIX_CACHE_BYTES,
        );

    let hot_prefix_bytes = match prefix_cfg {
        None => 0,
        Some(cfg) => {
            let configured = usize::try_from(cfg.hot_bytes).unwrap_or(usize::MAX);
            let admission = usize::try_from(cfg.admission_total_bytes).unwrap_or(usize::MAX);
            if configured == 0 {
                geometry_target.min(uma_prefix_cap).min(admission)
            } else {
                configured.min(admission).min(post_ple_uma)
            }
        }
    };

    debug_assert!(ple_host_cache_bytes.saturating_add(hot_prefix_bytes) <= uma_remaining_bytes);

    Qwen4UnifiedUmaBudgets {
        uma_remaining_bytes,
        ple_host_cache_bytes,
        hot_prefix_bytes,
    }
}

/// Estimate pre-open GPU resident weight bytes for a `qwen4exp` GGUF model
/// before `Qwen4Model::from_gguf_weights_with_kernels_and_hotset` runs
/// `plan_moe_residency_context_first`, so streamed MoE modes do not zero out
/// the `IQ4_NL` PLE host Clock-LRU cache budget up front.
fn estimate_pre_open_qwen4_gguf_gpu_bytes(
    expert_residency: ExpertResidencyPolicy,
    weights_gpu_bytes: u64,
    non_expert_bytes: u64,
    mmproj_file_bytes: u64,
    probe_working_set: u64,
) -> u64 {
    let estimated_backbone = match expert_residency {
        ExpertResidencyPolicy::ForceResident => weights_gpu_bytes,
        ExpertResidencyPolicy::CappedBytes(cap) => non_expert_bytes
            .saturating_add(cap as u64)
            .min(weights_gpu_bytes),
        ExpertResidencyPolicy::Auto => {
            weights_gpu_bytes.min(probe_working_set.saturating_mul(3) / 4)
        }
    };
    estimated_backbone.saturating_add(mmproj_file_bytes)
}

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

/// Detect whether `path` (file or directory, with optional auxiliary shards such
/// as `--ple`) is a `qwen4exp` GGUF checkpoint.
pub(crate) fn is_qwen4_gguf_path(path: &Path, auxiliary_shards: &[PathBuf]) -> bool {
    if !is_gguf_file_path(path) && !(path.is_dir() && dir_contains_gguf(path)) {
        return false;
    }
    // Cheap header probe first so non-`qwen4exp` GGUF files/directories never
    // pay a full multi-shard open on routing hot paths.
    let header_matches = if is_gguf_file_path(path) {
        is_qwen4_gguf_backbone_header(path)
    } else {
        fs::read_dir(path).ok().is_some_and(|entries| {
            entries.flatten().any(|entry| {
                is_gguf_file_path(&entry.path()) && is_qwen4_gguf_backbone_header(entry.path())
            })
        })
    };
    if header_matches {
        return true;
    }
    Qwen4GgufWeights::open_with_auxiliary(path, auxiliary_shards).is_ok()
}

/// Detect whether `directory` declares a `qwen4_moe`/`qwen4_moe_text`
/// SafeTensors checkpoint or a `qwen4exp` GGUF file/directory.
pub fn is_qwen4_directory(directory: &Path) -> bool {
    qwen4::config::is_qwen4_directory(directory) || is_qwen4_gguf_path(directory, &[])
}

/// Detect whether `path` (with optional explicit auxiliary GGUF shards such as
/// `--ple`) routes to `Qwen4Resident`.
pub(crate) fn is_qwen4_path_with_auxiliary(path: &Path, auxiliary_shards: &[PathBuf]) -> bool {
    qwen4::config::is_qwen4_directory(path) || is_qwen4_gguf_path(path, auxiliary_shards)
}

fn map_qwen4_error(err: Qwen4ModelError) -> GenerationError {
    match err {
        Qwen4ModelError::Gpu(g) => GenerationError::Device(g.to_string()),
        Qwen4ModelError::InvalidShape { detail, .. } | Qwen4ModelError::InvalidSession(detail) => {
            GenerationError::InvalidRequest(detail)
        }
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
// Per-lane CPU sampler state (uses `sampling::reference::sample`)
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

    fn sample(&mut self, logits: &[f32]) -> Result<u32, GenerationError> {
        let step = self.step;
        self.step = self.step.saturating_add(1);
        let input = sampling::reference::Input {
            logits,
            counts: &self.counts,
            banned: &self.banned,
            params: self.params,
            seed: self.seed,
            step,
        };
        let token = sampling::reference::sample(&input).map_err(|_| {
            GenerationError::InvalidRequest(
                "sampling failed: every candidate token was masked or non-finite".to_string(),
            )
        })?;
        self.push_history(token);
        Ok(token)
    }
}

// ---------------------------------------------------------------------------
// Generation config defaults loader
// ---------------------------------------------------------------------------

fn read_generation_sampling_overrides(directory: &Path) -> SamplingOverrides {
    let path = directory.join(GENERATION_CONFIG_FILE);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return SamplingOverrides::default();
    };
    let Ok(val) = serde_json::from_str::<JsonValue>(&raw) else {
        return SamplingOverrides::default();
    };
    let f32_field = |key: &str| val.get(key).and_then(JsonValue::as_f64).map(|v| v as f32);
    let i32_field = |key: &str| {
        val.get(key)
            .and_then(JsonValue::as_i64)
            .and_then(|v| i32::try_from(v).ok())
    };
    let bool_field = |key: &str| val.get(key).and_then(JsonValue::as_bool);

    SamplingOverrides {
        temperature: f32_field("temperature"),
        top_k: i32_field("top_k"),
        top_p: f32_field("top_p"),
        min_p: f32_field("min_p"),
        repetition_penalty: f32_field("repetition_penalty"),
        presence_penalty: f32_field("presence_penalty"),
        frequency_penalty: f32_field("frequency_penalty"),
        banned_tokens: None,
        suffix_repetition_length: None,
        do_sample: bool_field("do_sample"),
    }
}

// ---------------------------------------------------------------------------
// Prefix cache + SSD ColdTier (`Qwen4SessionSnapshot`)
// ---------------------------------------------------------------------------

pub(crate) fn stable_hash64(
    salt: &str,
    model_key: &str,
    weights_key: &str,
    layout_key: &str,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    salt.hash(&mut hasher);
    model_key.hash(&mut hasher);
    weights_key.hash(&mut hasher);
    layout_key.hash(&mut hasher);
    hasher.finish()
}

fn hash_token_page(namespace_hash: u64, tokens: &[u32]) -> u64 {
    let mut h = namespace_hash ^ 0x9e37_79b9_7f4a_7c15;
    for &t in tokens {
        h ^= u64::from(t).wrapping_mul(0x517c_c1b7_2722_0a95);
        h = h.rotate_left(27).wrapping_mul(0x2545_f491_4f6c_dd1d);
    }
    h
}

/// GGUF-specific Cold Tier namespace identity separating `qwen4exp` GGUF
/// checkpoints (primary shard, quantization histogram, PLE format/source, and
/// `mmproj` active vs `--no-vision`) from SafeTensors and across modes.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Qwen4GgufNamespaceContext {
    primary_shard_name: String,
    quant_summary: String,
    ple_tag: String,
    mmproj_tag: String,
}

fn format_gguf_ple_namespace_tag(ple_format: Option<GgufPleFormat>, is_auxiliary: bool) -> String {
    match ple_format {
        None => "none".to_string(),
        Some(fmt) => {
            let fmt_str = match fmt {
                GgufPleFormat::Bf16 => "bf16",
                GgufPleFormat::Q8_0 => "q8_0",
                GgufPleFormat::Iq4Nl => "iq4_nl",
            };
            if is_auxiliary {
                format!("{fmt_str}-aux")
            } else {
                fmt_str.to_string()
            }
        }
    }
}

fn format_gguf_quant_summary(summary: &Qwen4GgufFormatSummary) -> String {
    let mut moe: Vec<String> = summary
        .moe_formats
        .iter()
        .map(|f| format!("{f:?}").to_ascii_lowercase())
        .collect();
    moe.sort_unstable();
    moe.dedup();
    let mut lin: Vec<String> = summary
        .linear_formats
        .iter()
        .map(|f| format!("{f:?}").to_ascii_lowercase())
        .collect();
    lin.sort_unstable();
    lin.dedup();
    let mut emb: Vec<String> = summary
        .embed_formats
        .iter()
        .map(|f| format!("{f:?}").to_ascii_lowercase())
        .collect();
    emb.sort_unstable();
    emb.dedup();
    format!(
        "moe={};lin={};emb={}",
        moe.join(","),
        lin.join(","),
        emb.join(",")
    )
}

/// Read up to `buf.len()` bytes starting at `offset`, looping across short
/// `File::read` returns until `buf` is filled or EOF is reached.
fn read_window_at(file: &mut File, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
    file.seek(SeekFrom::Start(offset))?;
    let mut total = 0usize;
    while total < buf.len() {
        match file.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(total)
}

/// Deterministic non-linear fingerprint accumulator combining CRC32C with two
/// independent 64-bit SplitMix/FNV-style word lanes so equal-length inputs do
/// not suffer from pure GF(2) CRC linearity.
struct GgufFingerprintHasher {
    crc: Crc32c,
    h1: u64,
    h2: u64,
}

impl GgufFingerprintHasher {
    fn new(domain: &[u8]) -> Self {
        let mut this = Self {
            crc: Crc32c::new(),
            h1: 0xcbf2_9ce4_8422_2325,
            h2: 0x9e37_79b9_7f4a_7c15,
        };
        this.feed(domain);
        this
    }

    fn mix_word(&mut self, word: u64) {
        self.h1 = (self.h1 ^ word).wrapping_mul(0x0000_0100_0000_01b3);
        self.h2 = self
            .h2
            .wrapping_add(word.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .rotate_left(13)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }

    fn feed(&mut self, bytes: &[u8]) {
        let len_le = (bytes.len() as u64).to_le_bytes();
        self.crc.update(&len_le);
        self.crc.update(bytes);
        self.mix_word(bytes.len() as u64);
        let (chunks, rem) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.mix_word(u64::from_le_bytes(*chunk));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix_word(u64::from_le_bytes(tail));
        }
    }

    /// Sample head (GGUF header + leading payload window), midpoint
    /// (`file_len / 2`), and tail (`file_len.saturating_sub(window_bytes)`).
    fn feed_file_samples(
        &mut self,
        path: &Path,
        head_bytes: usize,
        window_bytes: usize,
    ) -> std::io::Result<()> {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            self.feed(name.as_bytes());
        }
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        self.feed(&file_len.to_le_bytes());

        let head_len = usize::try_from(file_len)
            .unwrap_or(head_bytes)
            .min(head_bytes);
        let mut head_buf = vec![0u8; head_len];
        let hn = read_window_at(&mut file, 0, &mut head_buf)?;
        self.feed(b"head");
        self.feed(&0u64.to_le_bytes());
        self.feed(&head_buf[..hn]);

        let mut win_buf = vec![0u8; window_bytes];
        let mid_offset = file_len / 2;
        let mn = read_window_at(&mut file, mid_offset, &mut win_buf)?;
        self.feed(b"mid");
        self.feed(&mid_offset.to_le_bytes());
        self.feed(&win_buf[..mn]);

        let tail_offset = file_len.saturating_sub(window_bytes as u64);
        let tn = read_window_at(&mut file, tail_offset, &mut win_buf)?;
        self.feed(b"tail");
        self.feed(&tail_offset.to_le_bytes());
        self.feed(&win_buf[..tn]);
        Ok(())
    }

    fn finish_hex(self, prefix: &str) -> String {
        let mut hex = String::with_capacity(prefix.len() + 40);
        hex.push_str(prefix);
        for byte in self.crc.finish().to_le_bytes() {
            let _ = write!(hex, "{byte:02x}");
        }
        for byte in self.h1.to_le_bytes() {
            let _ = write!(hex, "{byte:02x}");
        }
        for byte in self.h2.to_le_bytes() {
            let _ = write!(hex, "{byte:02x}");
        }
        hex
    }
}

/// Derive a fast deterministic fingerprint for a loaded `qwen3vl_merger`
/// `mmproj` GGUF file so Cold Tier namespaces strictly isolate active `mmproj`
/// weights from `--no-vision` and from different `mmproj` checkpoints.
fn derive_mmproj_fingerprint(
    mmproj_path: &Path,
    precision: MmprojPrecision,
) -> Result<String, std::io::Error> {
    let mut hasher = GgufFingerprintHasher::new(b"q4mm");
    hasher.feed(precision.name().as_bytes());
    hasher.feed_file_samples(
        mmproj_path,
        MAX_MMPROJ_HEADER_FINGERPRINT_BYTES,
        GGUF_PAYLOAD_SAMPLE_BYTES,
    )?;
    Ok(hasher.finish_hex("mmproj-"))
}

/// Derive a Cold Tier `weights_key` for `qwen4exp` GGUF checkpoints combining
/// the header/tensor `weight_identity()` with deterministic head, midpoint, and
/// tail payload samples across all backbone (and PLE) shards so in-place
/// recalibrations with identical tensor shapes never replay stale KV/GDN state.
pub fn derive_qwen4_gguf_weights_key(weights: &Qwen4GgufWeights) -> String {
    let mut hasher = GgufFingerprintHasher::new(b"q4gw");
    hasher.feed(weights.weight_identity().as_bytes());
    let mut shard_paths: Vec<PathBuf> = weights.backbone_shard_paths().to_vec();
    if let Some(ple) = weights.ple_tensor() {
        if !shard_paths.iter().any(|p| p == &ple.path) {
            shard_paths.push(ple.path.clone());
        }
    }
    shard_paths.sort();
    for path in &shard_paths {
        if let Err(err) =
            hasher.feed_file_samples(path, GGUF_PAYLOAD_SAMPLE_BYTES, GGUF_PAYLOAD_SAMPLE_BYTES)
        {
            // Mix a tagged I/O error sentinel into the fingerprint so an unreadable
            // or truncated shard never collides with a healthy ColdTier namespace.
            hasher.feed(b"io-err:");
            hasher.feed(path.to_string_lossy().as_bytes());
            hasher.feed(err.to_string().as_bytes());
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = GGUF_ARCHITECTURE,
                "GGUF payload fingerprint sample failed for '{}': {err}",
                path.display()
            );
        }
    }
    format!("{}-{}", weights.weight_identity(), hasher.finish_hex("p"))
}

enum ResolvedQwen4Mmproj {
    Selected {
        path: PathBuf,
        metadata: Box<MmprojHeaderMetadata>,
        fingerprint: String,
    },
    Disabled(&'static str),
}

fn resolve_qwen4_gguf_mmproj(
    source_path: &Path,
    hidden_size: usize,
    config: &EngineConfig,
) -> Result<ResolvedQwen4Mmproj, EngineError> {
    if config.disable_vision {
        return Ok(ResolvedQwen4Mmproj::Disabled("disabled (--no-vision)"));
    }
    if let Some(explicit) = &config.mmproj_path {
        let metadata = inspect_mmproj_gguf(explicit).map_err(|err| {
            EngineError::Model(format!("invalid --mmproj '{}': {err}", explicit.display()))
        })?;
        if metadata.projector_type != QWEN3VL_MERGER_PROJECTOR_TYPE {
            return Err(EngineError::Model(format!(
                "incompatible --mmproj '{}': expected clip.projector_type '{QWEN3VL_MERGER_PROJECTOR_TYPE}', got '{}'",
                explicit.display(),
                metadata.projector_type
            )));
        }
        if metadata.projection_dim != hidden_size {
            return Err(EngineError::Model(format!(
                "incompatible --mmproj '{}': projection_dim ({}) != backbone hidden_size ({hidden_size})",
                explicit.display(),
                metadata.projection_dim
            )));
        }
        let fingerprint =
            derive_mmproj_fingerprint(explicit, metadata.precision).map_err(|err| {
                EngineError::Model(format!(
                    "failed fingerprinting qwen4exp mmproj '{}': {err}",
                    explicit.display()
                ))
            })?;
        metal::log_info!(
            metal::log::LogDomain::Engine,
            model = GGUF_ARCHITECTURE,
            "loading explicit qwen3vl_merger mmproj '{}' (precision={})",
            explicit.display(),
            metadata.precision.name()
        );
        return Ok(ResolvedQwen4Mmproj::Selected {
            path: explicit.clone(),
            metadata: Box::new(metadata),
            fingerprint,
        });
    }

    match discover_compatible_mmproj(source_path, QWEN3VL_MERGER_PROJECTOR_TYPE, hidden_size) {
        Ok(MmprojDiscovery::Disabled) => Ok(ResolvedQwen4Mmproj::Disabled("no compatible mmproj")),
        Ok(MmprojDiscovery::Selected {
            path,
            precision,
            auto_selected_from,
        }) => {
            let metadata = inspect_mmproj_gguf(&path).map_err(|err| {
                EngineError::Model(format!(
                    "invalid auto-discovered mmproj '{}': {err}",
                    path.display()
                ))
            })?;
            let fingerprint = derive_mmproj_fingerprint(&path, precision).map_err(|err| {
                EngineError::Model(format!(
                    "failed fingerprinting qwen4exp mmproj '{}': {err}",
                    path.display()
                ))
            })?;
            if auto_selected_from > 1 {
                metal::log_info!(
                    metal::log::LogDomain::Engine,
                    model = GGUF_ARCHITECTURE,
                    "auto-selected qwen3vl_merger mmproj '{}' (precision={}, from {auto_selected_from} compatible candidates; override with --mmproj <path>)",
                    path.display(),
                    precision.name()
                );
            } else {
                metal::log_info!(
                    metal::log::LogDomain::Engine,
                    model = GGUF_ARCHITECTURE,
                    "discovered qwen3vl_merger mmproj '{}' (precision={})",
                    path.display(),
                    precision.name()
                );
            }
            Ok(ResolvedQwen4Mmproj::Selected {
                path,
                metadata: Box::new(metadata),
                fingerprint,
            })
        }
        Err(err) => {
            metal::log_warn!(
                metal::log::LogDomain::Engine,
                model = GGUF_ARCHITECTURE,
                "mmproj auto-discovery skipped for '{}': {err}",
                source_path.display()
            );
            Ok(ResolvedQwen4Mmproj::Disabled("no compatible mmproj"))
        }
    }
}

fn qwen4_layout_tag(
    cfg: &Qwen4Config,
    kv_format: metal::kv_pool::KvFormat,
    indexer_format: QsaIndexerFormat,
    cached_state_format: CachedStateFormat,
    drafter_tag: &str,
    page_size: usize,
    gguf_ns: Option<&Qwen4GgufNamespaceContext>,
) -> String {
    let base = format!(
        "kv={}/idx={}/state={}/draft={}/ckpt=q4pc1/layers={}/hidden={}/qsa_kvh={}/hd={}/comp={}/page={}",
        kv_format,
        indexer_format,
        cached_state_format.layout_token(),
        drafter_tag,
        cfg.text.num_hidden_layers,
        cfg.text.hidden_size,
        cfg.text.num_key_value_heads,
        cfg.text.head_dim,
        cfg.text.indexer_compress_ratio,
        page_size
    );
    match gguf_ns {
        None => base,
        Some(g) => format!(
            "{base}/fmt=gguf/shard={}/ple={}/q={}/{}",
            g.primary_shard_name, g.ple_tag, g.quant_summary, g.mmproj_tag,
        ),
    }
}

const QWEN4_PC_MAGIC: [u8; 4] = *b"Q4PC";
const QWEN4_PC_VERSION: u32 = 2;

#[derive(Debug, Clone)]
enum StoredGdnRecurrent {
    Fp32(Vec<f32>),
    Int8B32 { elems: usize, encoded: Vec<u8> },
}

#[derive(Debug, Clone)]
struct StoredGdnEntry {
    layer_idx: usize,
    conv_state: Vec<f32>,
    recurrent: StoredGdnRecurrent,
}

#[derive(Debug, Clone)]
pub(crate) struct Qwen4CachedCheckpoint {
    pub(crate) base: Qwen4ChunkedSnapshot,
    int8_gdn: Option<Vec<StoredGdnEntry>>,
    drafter: Option<DrafterContextSnapshot>,
}

impl Qwen4CachedCheckpoint {
    pub(crate) fn from_parts(
        mut snap: Qwen4ChunkedSnapshot,
        format: CachedStateFormat,
        drafter: Option<DrafterContextSnapshot>,
    ) -> Self {
        let int8_gdn = if format == CachedStateFormat::Int8 {
            let mut entries = Vec::with_capacity(snap.gdn_layers.len());
            for g in std::mem::take(&mut snap.gdn_layers) {
                let recurrent = match quantize_i8_b32_layer(&g.recurrent_state) {
                    Ok(encoded) => StoredGdnRecurrent::Int8B32 {
                        elems: g.recurrent_state.len(),
                        encoded,
                    },
                    Err(_) => StoredGdnRecurrent::Fp32(g.recurrent_state),
                };
                entries.push(StoredGdnEntry {
                    layer_idx: g.layer_idx,
                    conv_state: g.conv_state,
                    recurrent,
                });
            }
            Some(entries)
        } else {
            None
        };
        Self {
            base: snap,
            int8_gdn,
            drafter,
        }
    }

    fn from_gpu_i8_parts(
        snap: Qwen4ChunkedSnapshot,
        gdn_i8: Vec<GdnInt8SnapshotEntry>,
        drafter: Option<DrafterContextSnapshot>,
    ) -> Self {
        let entries = gdn_i8
            .into_iter()
            .map(|g| StoredGdnEntry {
                layer_idx: g.layer_idx,
                conv_state: g.conv_state,
                recurrent: StoredGdnRecurrent::Int8B32 {
                    elems: g.recurrent_elems,
                    encoded: g.recurrent_i8_b32,
                },
            })
            .collect();
        Self {
            base: snap,
            int8_gdn: Some(entries),
            drafter,
        }
    }

    /// Borrow block-32 INT8 GDN slices directly for zero-clone, in-graph Metal GPU
    /// dequantize restore (`Qwen4Session::stage_chunked_i8_gdn_restore`), avoiding
    /// both `16.7 MiB` heap `Vec<u8>` clones and standalone `enc.finish()` syncs.
    fn borrow_gpu_i8_gdn(&self) -> Option<Vec<GdnInt8RestoreSlice<'_>>> {
        let entries = self.int8_gdn.as_ref()?;
        let mut out = Vec::with_capacity(entries.len());
        for entry in entries {
            let StoredGdnRecurrent::Int8B32 { elems, encoded } = &entry.recurrent else {
                return None;
            };
            out.push(GdnInt8RestoreSlice {
                layer_idx: entry.layer_idx,
                conv_state: &entry.conv_state,
                recurrent_elems: *elems,
                recurrent_i8_b32: encoded,
            });
        }
        Some(out)
    }

    /// Dequantize INT8 GDN layers (if compressed) without cloning `self.base`.
    fn dequantize_gdn(&self) -> Result<Option<Vec<GdnSnapshotEntry>>, String> {
        let Some(entries) = &self.int8_gdn else {
            return Ok(None);
        };
        let mut gdn_layers = Vec::with_capacity(entries.len());
        for entry in entries {
            let recurrent_state = match &entry.recurrent {
                StoredGdnRecurrent::Fp32(v) => v.clone(),
                StoredGdnRecurrent::Int8B32 { elems, encoded } => {
                    dequantize_i8_b32_layer(encoded, *elems).map_err(|e| e.to_string())?
                }
            };
            gdn_layers.push(GdnSnapshotEntry {
                layer_idx: entry.layer_idx,
                conv_state: entry.conv_state.clone(),
                recurrent_state,
            });
        }
        Ok(Some(gdn_layers))
    }

    fn drafter_snapshot(&self) -> Option<&DrafterContextSnapshot> {
        self.drafter.as_ref()
    }
}

fn encode_drafter_snapshot_opt(snap: &Option<DrafterContextSnapshot>, out: &mut Vec<u8>) {
    match snap {
        None => out.push(0),
        Some(d) => {
            out.push(1);
            out.extend_from_slice(&d.committed.to_le_bytes());
            out.extend_from_slice(&(d.active_rows as u64).to_le_bytes());
            out.extend_from_slice(&(d.keys.len() as u32).to_le_bytes());
            for (k, v) in d.keys.iter().zip(d.values.iter()) {
                out.extend_from_slice(&(k.len() as u32).to_le_bytes());
                out.extend_from_slice(k);
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                out.extend_from_slice(v);
            }
        }
    }
}

fn decode_drafter_snapshot_opt(bytes: &[u8]) -> Result<Option<DrafterContextSnapshot>, String> {
    let Some(&tag) = bytes.first() else {
        return Err("truncated drafter snapshot tag".to_string());
    };
    if tag == 0 {
        return if bytes.len() == 1 {
            Ok(None)
        } else {
            Err("unexpected trailing bytes after absent drafter snapshot".to_string())
        };
    }
    if tag != 1 || bytes.len() < 21 {
        return Err("invalid drafter snapshot header".to_string());
    }
    let committed = u64::from_le_bytes(bytes[1..9].try_into().unwrap());
    let active_rows = usize::try_from(u64::from_le_bytes(bytes[9..17].try_into().unwrap()))
        .map_err(|_| "drafter active_rows overflow".to_string())?;
    let layers = u32::from_le_bytes(bytes[17..21].try_into().unwrap()) as usize;
    let mut cursor = 21usize;
    let mut keys = Vec::with_capacity(layers.min(64));
    let mut values = Vec::with_capacity(layers.min(64));
    for _ in 0..layers {
        let mut take = |buf: &[u8]| -> Result<Vec<u8>, String> {
            if cursor.saturating_add(4) > buf.len() {
                return Err("truncated drafter ring length".to_string());
            }
            let len = u32::from_le_bytes(buf[cursor..cursor + 4].try_into().unwrap()) as usize;
            cursor += 4;
            if cursor.saturating_add(len) > buf.len() {
                return Err("truncated drafter ring payload".to_string());
            }
            let v = buf[cursor..cursor + len].to_vec();
            cursor += len;
            Ok(v)
        };
        keys.push(take(bytes)?);
        values.push(take(bytes)?);
    }
    if cursor != bytes.len() {
        return Err("trailing bytes in drafter snapshot".to_string());
    }
    Ok(Some(DrafterContextSnapshot {
        committed,
        active_rows,
        keys,
        values,
    }))
}

/// Content-addressed SSD store for immutable [`QsaKvChunk`] files so multi-turn
/// continuations and shared-prefix conversations persist each 1024-token QSA KV
/// chunk once instead of rewriting multi-gigabyte monolithic checkpoints every turn.
pub(crate) struct Qwen4ColdChunkStore {
    dir: PathBuf,
    quota_bytes: u64,
    state: Mutex<ColdChunkStoreState>,
    tmp_seq: AtomicU64,
    /// Set on every published chunk rename and cleared by [`Self::sync_dir`],
    /// ensuring [`Self::flush_pending_dir_sync`] and [`Drop`] bound the
    /// unsynced directory-entry window without per-chunk `f.sync_data()`.
    dirty_dir: AtomicBool,
    /// Active foreground GPU/NVMe activity counter (prefill, decode, or cold
    /// restore). Background chunk writers yield briefly between chunks while
    /// non-zero so NVMe DMA writes never starve 4 KiB `ple-rows.bin` `pread`s.
    foreground_io_active: Arc<AtomicUsize>,
}

struct ColdForegroundIoGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ColdForegroundIoGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

struct Crc32cReader<R> {
    inner: R,
    crc: Crc32c,
}

impl<R: Read> Crc32cReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            crc: Crc32c::new(),
        }
    }

    fn finish(self) -> u32 {
        self.crc.finish()
    }
}

impl<R: Read> Read for Crc32cReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.crc.update(&buf[..n]);
        }
        Ok(n)
    }
}

/// Standalone `Q4CH` v1 chunk header layout (20 bytes):
/// - `[0..4]`: magic (`b"Q4CH"`)
/// - `[4..8]`: version (`1u32`, little-endian)
/// - `[8]`: `kv_format` tag (`0` = Fp32, `1` = Bf16, `2` = Int8)
/// - `[9]`: `indexer_format` tag (`0` = Fp32, `1` = Bf16)
/// - `[10..12]`: reserved (2 bytes)
/// - `[12..16]`: `token_count` (`u32`, little-endian)
/// - `[16..20]`: `qsa_layers` (`u32`, little-endian)
const Q4CH_CHUNK_MAGIC: &[u8; 4] = b"Q4CH";
const Q4CH_CHUNK_VERSION: u32 = 1;
const Q4CH_HEADER_BYTES: usize = 20;

/// Stream-deserialize a standalone `Q4CH` v1 [`QsaKvChunk`] directly into its
/// destination layer `Vec<u8>`s while computing its payload CRC32C, avoiding
/// an extra ~20 MiB full-file `Vec<u8>` allocation per cold chunk read.
fn read_qsa_kv_chunk_from_reader<R: Read>(
    reader: R,
    max_payload_bytes: u64,
) -> Result<(QsaKvChunk, u32), String> {
    let mut crc_reader = Crc32cReader::new(reader);
    let read_u64 = |r: &mut Crc32cReader<R>| -> Result<u64, String> {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)
            .map_err(|err| format!("truncated cold chunk u64: {err}"))?;
        Ok(u64::from_le_bytes(buf))
    };

    let mut header = [0u8; Q4CH_HEADER_BYTES];
    crc_reader
        .read_exact(&mut header)
        .map_err(|err| format!("truncated cold chunk header: {err}"))?;
    if &header[0..4] != Q4CH_CHUNK_MAGIC {
        return Err("invalid QSA chunk magic".to_string());
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if version != Q4CH_CHUNK_VERSION {
        return Err(format!("unsupported QSA chunk version {version}"));
    }
    let kv_format = match header[8] {
        0 => metal::kv_pool::KvFormat::Fp32,
        1 => metal::kv_pool::KvFormat::Bf16,
        2 => metal::kv_pool::KvFormat::Int8,
        other => return Err(format!("unknown kv_format tag {other}")),
    };
    let indexer_format = match header[9] {
        0 => QsaIndexerFormat::Fp32,
        1 => QsaIndexerFormat::Bf16,
        other => return Err(format!("unknown indexer_format tag {other}")),
    };
    let token_count = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    let qsa_layers = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
    if qsa_layers > 1024 {
        return Err(format!("implausible QSA chunk layer count {qsa_layers}"));
    }

    let mut remaining_budget = max_payload_bytes.saturating_sub(Q4CH_HEADER_BYTES as u64);
    let mut k_layers = Vec::with_capacity(qsa_layers);
    let mut v_layers = Vec::with_capacity(qsa_layers);
    let mut pooled_layers = Vec::with_capacity(qsa_layers);
    for _ in 0..qsa_layers {
        let k_len_u64 = read_u64(&mut crc_reader)?;
        let v_len_u64 = read_u64(&mut crc_reader)?;
        let p_len_u64 = read_u64(&mut crc_reader)?;
        let layer_total = 24u64
            .checked_add(k_len_u64)
            .and_then(|n| n.checked_add(v_len_u64))
            .and_then(|n| n.checked_add(p_len_u64))
            .ok_or_else(|| "chunk layer length overflow".to_string())?;
        if layer_total > remaining_budget {
            return Err("chunk layer length exceeds file size".to_string());
        }
        remaining_budget -= layer_total;

        let k_len = usize::try_from(k_len_u64).map_err(|_| "chunk k_len overflow".to_string())?;
        let v_len = usize::try_from(v_len_u64).map_err(|_| "chunk v_len overflow".to_string())?;
        let p_len =
            usize::try_from(p_len_u64).map_err(|_| "chunk pooled_len overflow".to_string())?;

        let mut k = vec![0u8; k_len];
        crc_reader
            .read_exact(&mut k)
            .map_err(|err| format!("truncated chunk k layer: {err}"))?;
        let mut v = vec![0u8; v_len];
        crc_reader
            .read_exact(&mut v)
            .map_err(|err| format!("truncated chunk v layer: {err}"))?;
        let mut p = vec![0u8; p_len];
        crc_reader
            .read_exact(&mut p)
            .map_err(|err| format!("truncated chunk pooled layer: {err}"))?;
        k_layers.push(k);
        v_layers.push(v);
        pooled_layers.push(p);
    }

    let mut trailing = [0u8; 1];
    match crc_reader.read(&mut trailing) {
        Ok(0) => {}
        Ok(_) => return Err("trailing bytes in QSA chunk payload".to_string()),
        Err(err) => return Err(format!("read trailing check failed: {err}")),
    }

    let actual_crc = crc_reader.finish();
    Ok((
        QsaKvChunk {
            token_count,
            kv_format,
            indexer_format,
            k_layers,
            v_layers,
            pooled_layers,
        },
        actual_crc,
    ))
}

/// `Q4CK` v2 external-chunk manifest header layout (41 bytes, matching
/// [`Qwen4ChunkedSnapshot::from_manifest_bytes`]):
/// - `[0..4]`: magic (`b"Q4CK"`)
/// - `[4..8]`: version (`2u32` LE = external chunk-referenced manifest)
/// - `[8]`: `kv_format` tag (`u8`)
/// - `[9]`: `indexer_format` tag (`u8`)
/// - `[10..12]`: reserved (2 bytes)
/// - `[12..16]`: `seq_len` (`u32` LE)
/// - `[16..20]`: `num_layers` (`u32` LE)
/// - `[20..24]`: `compress_ratio` (`u32` LE)
/// - `[24..28]`: `gdn_count` (`u32` LE)
/// - `[28..32]`: `ple_count` (`u32` LE)
/// - `[32..36]`: `full_chunk_count` (`u32` LE)
/// - `[36]`: `has_tail` (`u8`)
/// - `[37..41]`: `qsa_tail_count` (`u32` LE)
///
/// Followed by:
/// - `positions`: `seq_len * 12` bytes (`[i32; 3]` LE)
/// - `gdn_layers`: `gdn_count` records of 12-byte header (`layer_idx: u32`,
///   `conv_len: u32`, `rec_len: u32`) + `(conv_len + rec_len) * 4` f32 bytes
/// - `ple_layers`: `ple_count` records of 12-byte header (`layer_idx: u32`,
///   `ple_len: u64`) + `ple_len` payload bytes
/// - `full_chunks`: `full_chunk_count` external chunk IDs (`[u64; 2]` LE, 16 bytes each)
const Q4CK_MANIFEST_MAGIC: &[u8; 4] = b"Q4CK";
const Q4CK_MANIFEST_VERSION_REF: u32 = 2;
const Q4CK_HEADER_BYTES: usize = 41;
const Q4CK_VERSION_OFFSET: usize = 4;
const Q4CK_SEQ_LEN_OFFSET: usize = 12;
const Q4CK_GDN_COUNT_OFFSET: usize = 24;
const Q4CK_PLE_COUNT_OFFSET: usize = 28;
const Q4CK_FULL_CHUNK_COUNT_OFFSET: usize = 32;
const Q4CK_POSITION_STRIDE_BYTES: usize = 12;
const Q4CK_GDN_ENTRY_HEADER_BYTES: usize = 12;
const Q4CK_GDN_CONV_LEN_OFFSET: usize = 4;
const Q4CK_GDN_REC_LEN_OFFSET: usize = 8;
const Q4CK_F32_BYTES: usize = 4;
const Q4CK_PLE_ENTRY_HEADER_BYTES: usize = 12;
const Q4CK_PLE_LEN_OFFSET: usize = 4;
const Q4CK_CHUNK_ID_BYTES: usize = 16;

/// Extract external `[u64; 2]` chunk IDs from a `Q4CK` v2 manifest slice
/// without materializing chunks, enabling parallel `QD = 8` pre-loading before
/// calling [`Qwen4ChunkedSnapshot::from_manifest_bytes`].
fn scan_manifest_external_chunk_ids(bytes: &[u8]) -> Option<Vec<[u64; 2]>> {
    if bytes.len() < Q4CK_HEADER_BYTES || &bytes[0..4] != Q4CK_MANIFEST_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(
        bytes[Q4CK_VERSION_OFFSET..Q4CK_VERSION_OFFSET + 4]
            .try_into()
            .ok()?,
    );
    if version != Q4CK_MANIFEST_VERSION_REF {
        return None;
    }
    let seq_len = u32::from_le_bytes(
        bytes[Q4CK_SEQ_LEN_OFFSET..Q4CK_SEQ_LEN_OFFSET + 4]
            .try_into()
            .ok()?,
    ) as usize;
    let gdn_count = u32::from_le_bytes(
        bytes[Q4CK_GDN_COUNT_OFFSET..Q4CK_GDN_COUNT_OFFSET + 4]
            .try_into()
            .ok()?,
    ) as usize;
    let ple_count = u32::from_le_bytes(
        bytes[Q4CK_PLE_COUNT_OFFSET..Q4CK_PLE_COUNT_OFFSET + 4]
            .try_into()
            .ok()?,
    ) as usize;
    let full_chunk_count = u32::from_le_bytes(
        bytes[Q4CK_FULL_CHUNK_COUNT_OFFSET..Q4CK_FULL_CHUNK_COUNT_OFFSET + 4]
            .try_into()
            .ok()?,
    ) as usize;

    let mut cur =
        Q4CK_HEADER_BYTES.checked_add(seq_len.checked_mul(Q4CK_POSITION_STRIDE_BYTES)?)?;
    if cur > bytes.len() {
        return None;
    }
    for _ in 0..gdn_count {
        if cur.checked_add(Q4CK_GDN_ENTRY_HEADER_BYTES)? > bytes.len() {
            return None;
        }
        let conv_len = u32::from_le_bytes(
            bytes[cur + Q4CK_GDN_CONV_LEN_OFFSET..cur + Q4CK_GDN_CONV_LEN_OFFSET + 4]
                .try_into()
                .ok()?,
        ) as usize;
        let rec_len = u32::from_le_bytes(
            bytes[cur + Q4CK_GDN_REC_LEN_OFFSET..cur + Q4CK_GDN_REC_LEN_OFFSET + 4]
                .try_into()
                .ok()?,
        ) as usize;
        let payload = conv_len.checked_add(rec_len)?.checked_mul(Q4CK_F32_BYTES)?;
        cur = cur
            .checked_add(Q4CK_GDN_ENTRY_HEADER_BYTES)?
            .checked_add(payload)?;
        if cur > bytes.len() {
            return None;
        }
    }
    for _ in 0..ple_count {
        if cur.checked_add(Q4CK_PLE_ENTRY_HEADER_BYTES)? > bytes.len() {
            return None;
        }
        let ple_len = usize::try_from(u64::from_le_bytes(
            bytes[cur + Q4CK_PLE_LEN_OFFSET..cur + Q4CK_PLE_LEN_OFFSET + 8]
                .try_into()
                .ok()?,
        ))
        .ok()?;
        cur = cur
            .checked_add(Q4CK_PLE_ENTRY_HEADER_BYTES)?
            .checked_add(ple_len)?;
        if cur > bytes.len() {
            return None;
        }
    }
    let id_bytes = full_chunk_count.checked_mul(Q4CK_CHUNK_ID_BYTES)?;
    if cur.checked_add(id_bytes)? > bytes.len() {
        return None;
    }
    let mut ids = Vec::with_capacity(full_chunk_count);
    for _ in 0..full_chunk_count {
        let id0 = u64::from_le_bytes(bytes[cur..cur + 8].try_into().ok()?);
        let id1 = u64::from_le_bytes(bytes[cur + 8..cur + 16].try_into().ok()?);
        ids.push([id0, id1]);
        cur += Q4CK_CHUNK_ID_BYTES;
    }
    Some(ids)
}

type ParallelChunkLoadOutcome = (HashMap<[u64; 2], Arc<QsaKvChunk>>, Vec<([u64; 2], String)>);

struct ColdChunkStoreState {
    used_bytes: u64,
    access_seq: u64,
    /// `chunk_id -> (file_bytes, last_access_seq)`
    entries: HashMap<[u64; 2], (u64, u64)>,
}

impl Qwen4ColdChunkStore {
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
                if let Some(id) = Self::parse_chunk_filename(name) {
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
            state: Mutex::new(ColdChunkStoreState {
                used_bytes,
                access_seq,
                entries,
            }),
            tmp_seq: AtomicU64::new(1),
            dirty_dir: AtomicBool::new(false),
            foreground_io_active: Arc::new(AtomicUsize::new(0)),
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

    fn sync_dir(&self) {
        // Clear `dirty_dir` before `sync_data()` so any concurrent chunk rename
        // racing with this flush re-arms the flag for the subsequent sync.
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

    fn chunk_filename(id: [u64; 2]) -> String {
        format!("{:016x}{:016x}.q4c", id[0], id[1])
    }

    fn parse_chunk_filename(name: &str) -> Option<[u64; 2]> {
        let hex = name.strip_suffix(".q4c")?;
        if hex.len() != 32 {
            return None;
        }
        let h0 = u64::from_str_radix(&hex[0..16], 16).ok()?;
        let h1 = u64::from_str_radix(&hex[16..32], 16).ok()?;
        Some([h0, h1])
    }

    fn chunk_path(&self, id: [u64; 2]) -> PathBuf {
        self.dir.join(Self::chunk_filename(id))
    }

    /// Persist `chunk` under `id` if absent, returning `Ok(true)` when newly
    /// written to disk or `Ok(false)` when already present.
    ///
    /// Uses atomic `.tmp` + `F_NOCACHE` + embedded CRC32C header + `rename`
    /// without per-chunk `f.sync_data()` NVMe flush barriers; callers invoke
    /// [`Self::sync_dir`] once after a batch completes, and torn files self-
    /// invalidate cleanly on CRC32C check during [`Self::load_chunk`].
    fn ensure_persisted(
        &self,
        id: [u64; 2],
        chunk: &QsaKvChunk,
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

        let body = chunk.to_bytes();
        let checksum = crc32c(&body);
        let file_bytes = (4 + body.len()) as u64;
        if file_bytes > self.quota_bytes {
            return Err(format!(
                "single QSA chunk ({file_bytes} bytes) exceeds chunk store quota ({})",
                self.quota_bytes
            ));
        }

        // Evict oldest unprotected chunks if needed to stay strictly inside quota.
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
            "{:016x}{:016x}.q4c.tmp.{}.{seq}",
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
            f.write_all(&body)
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

    fn load_chunk(&self, id: [u64; 2]) -> Result<Arc<QsaKvChunk>, String> {
        let path = self.chunk_path(id);
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(err) => {
                let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
                if let Some((old_sz, _)) = guard.entries.remove(&id) {
                    guard.used_bytes = guard.used_bytes.saturating_sub(old_sz);
                }
                return Err(format!(
                    "missing cold chunk {:016x}{:016x}: {err}",
                    id[0], id[1]
                ));
            }
        };
        metal::io::configure_cold_file_nocache(&file);
        let file_len = match file.metadata() {
            Ok(meta) => meta.len(),
            Err(err) => {
                self.invalidate_chunk(id);
                return Err(format!(
                    "stat cold chunk {:016x}{:016x}: {err}",
                    id[0], id[1]
                ));
            }
        };
        if file_len < 4 {
            self.invalidate_chunk(id);
            return Err("truncated cold chunk file".to_string());
        }
        let mut reader = BufReader::with_capacity(256 * 1024, file);
        let mut crc_bytes = [0u8; 4];
        if let Err(err) = reader.read_exact(&mut crc_bytes) {
            self.invalidate_chunk(id);
            return Err(format!("truncated cold chunk crc: {err}"));
        }
        let expected_crc = u32::from_le_bytes(crc_bytes);
        let (chunk, actual_crc) = match read_qsa_kv_chunk_from_reader(reader, file_len - 4) {
            Ok(pair) => pair,
            Err(err) => {
                self.invalidate_chunk(id);
                return Err(format!("invalid cold chunk payload: {err}"));
            }
        };
        if actual_crc != expected_crc {
            self.invalidate_chunk(id);
            return Err(format!(
                "corrupt cold chunk {:016x}{:016x}: crc mismatch",
                id[0], id[1]
            ));
        }
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.access_seq = guard.access_seq.saturating_add(1);
        let access_seq = guard.access_seq;
        if let Some(entry) = guard.entries.get_mut(&id) {
            entry.1 = access_seq;
        } else {
            guard.entries.insert(id, (file_len, access_seq));
            guard.used_bytes = guard.used_bytes.saturating_add(file_len);
        }
        Ok(Arc::new(chunk))
    }

    /// Load `ids` concurrently with up to [`COLD_CHUNK_LOAD_QD`] (`8`) parallel
    /// `F_NOCACHE` reader threads + parallel CRC32C verification.
    ///
    /// Returns `(loaded, failed)` so intact chunks are preserved even when one
    /// `.q4c` file is corrupt or missing; callers can inspect or salvage intact
    /// entries and log or fail cleanly on `failed`.
    fn load_chunks_parallel(&self, ids: &[[u64; 2]]) -> ParallelChunkLoadOutcome {
        if ids.is_empty() {
            return (HashMap::new(), Vec::new());
        }
        let _fg_guard = self.begin_foreground_io();
        if ids.len() == 1 {
            return match self.load_chunk(ids[0]) {
                Ok(chunk) => {
                    let mut out = HashMap::with_capacity(1);
                    out.insert(ids[0], chunk);
                    (out, Vec::new())
                }
                Err(err) => (HashMap::new(), vec![(ids[0], err)]),
            };
        }
        type ChunkLoadSlot = Mutex<Option<Result<Arc<QsaKvChunk>, String>>>;
        let worker_count = ids.len().min(COLD_CHUNK_LOAD_QD);
        let next_idx = AtomicUsize::new(0);
        let slots: Vec<ChunkLoadSlot> = (0..ids.len()).map(|_| Mutex::new(None)).collect();

        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    metal::os::set_current_thread_user_initiated_qos();
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= ids.len() {
                            break;
                        }
                        let res = self.load_chunk(ids[idx]);
                        *slots[idx].lock().unwrap_or_else(|p| p.into_inner()) = Some(res);
                    }
                });
            }
        });

        let mut loaded = HashMap::with_capacity(ids.len());
        let mut failed = Vec::new();
        for (idx, slot) in slots.into_iter().enumerate() {
            match slot.into_inner().unwrap_or_else(|p| p.into_inner()) {
                Some(Ok(chunk)) => {
                    loaded.insert(ids[idx], chunk);
                }
                Some(Err(err)) => {
                    failed.push((ids[idx], err));
                }
                None => {
                    failed.push((
                        ids[idx],
                        "parallel cold chunk worker dropped result".to_string(),
                    ));
                }
            }
        }
        (loaded, failed)
    }

    /// Refresh LRU recency in memory (zero disk I/O) for chunks hit in hot RAM
    /// so active conversations' persisted cold chunks are never evicted ahead of
    /// truly dormant conversations.
    fn touch_chunks(&self, chunk_ids: impl IntoIterator<Item = [u64; 2]>) {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let mut seq = guard.access_seq;
        for id in chunk_ids {
            if let Some(entry) = guard.entries.get_mut(&id) {
                seq = seq.saturating_add(1);
                entry.1 = seq;
            }
        }
        guard.access_seq = seq;
    }

    fn invalidate_chunk(&self, id: [u64; 2]) {
        let _ = fs::remove_file(self.chunk_path(id));
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((old_sz, _)) = guard.entries.remove(&id) {
            guard.used_bytes = guard.used_bytes.saturating_sub(old_sz);
        }
    }

    #[cfg(test)]
    fn used_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .used_bytes
    }

    #[cfg(test)]
    fn chunk_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .len()
    }

    #[cfg(test)]
    fn is_dir_dirty(&self) -> bool {
        self.dirty_dir.load(Ordering::Acquire)
    }
}

impl Drop for Qwen4ColdChunkStore {
    fn drop(&mut self) {
        self.flush_pending_dir_sync();
    }
}

pub(crate) trait Qwen4CheckpointCodec: Sized + Send + Sync + 'static {
    fn byte_len(&self) -> usize;
    fn non_shared_byte_len(&self) -> usize {
        self.byte_len()
    }
    fn shared_chunks(&self) -> Vec<([u64; 2], usize)> {
        Vec::new()
    }
    fn collect_hot_chunks(&self, _out: &mut HashMap<[u64; 2], Arc<QsaKvChunk>>) {}
    fn supports_external_chunks() -> bool {
        false
    }
    fn seq_len(&self) -> usize;
    fn cold_encoded_byte_len(&self) -> usize {
        self.byte_len()
    }
    fn cold_manifest_byte_len(&self) -> usize {
        self.cold_encoded_byte_len()
    }
    fn to_cold_bytes(&self) -> Vec<u8>;
    fn write_cold_pages(
        &self,
        page_count: usize,
        _chunk_store: Option<&Qwen4ColdChunkStore>,
    ) -> Result<Vec<PageRef>, String> {
        Ok(chunk_checkpoint_into_pages(
            self.to_cold_bytes(),
            page_count,
        ))
    }
    fn from_cold_bytes(bytes: &[u8]) -> Result<Self, String>;
    fn from_cold_bytes_with_chunks(
        bytes: &[u8],
        _chunk_store: Option<&Qwen4ColdChunkStore>,
        _hot_chunks: &HashMap<[u64; 2], Arc<QsaKvChunk>>,
    ) -> Result<Self, String> {
        Self::from_cold_bytes(bytes)
    }
}

impl Qwen4CheckpointCodec for Qwen4SessionSnapshot {
    fn byte_len(&self) -> usize {
        self.byte_size()
    }

    fn seq_len(&self) -> usize {
        self.seq_len
    }

    fn to_cold_bytes(&self) -> Vec<u8> {
        self.to_bytes()
    }

    fn from_cold_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::from_bytes(bytes).map_err(|err| err.to_string())
    }
}

impl Qwen4CachedCheckpoint {
    fn encode_gdn_and_drafter_sections(&self) -> (Vec<u8>, Vec<u8>) {
        let mut gdn_buf = Vec::new();
        if let Some(entries) = &self.int8_gdn {
            gdn_buf.push(1u8);
            gdn_buf.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for e in entries {
                gdn_buf.extend_from_slice(&(e.layer_idx as u32).to_le_bytes());
                gdn_buf.extend_from_slice(&(e.conv_state.len() as u32).to_le_bytes());
                for &v in &e.conv_state {
                    gdn_buf.extend_from_slice(&v.to_le_bytes());
                }
                match &e.recurrent {
                    StoredGdnRecurrent::Fp32(vals) => {
                        gdn_buf.push(0u8);
                        gdn_buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
                        for &v in vals {
                            gdn_buf.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    StoredGdnRecurrent::Int8B32 { elems, encoded } => {
                        gdn_buf.push(1u8);
                        gdn_buf.extend_from_slice(&(*elems as u32).to_le_bytes());
                        gdn_buf.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
                        gdn_buf.extend_from_slice(encoded);
                    }
                }
            }
        } else {
            gdn_buf.push(0u8);
        }

        let mut draft_buf = Vec::new();
        encode_drafter_snapshot_opt(&self.drafter, &mut draft_buf);
        (gdn_buf, draft_buf)
    }

    fn gdn_and_drafter_encoded_lens(&self) -> (usize, usize) {
        let gdn_len = match &self.int8_gdn {
            None => 1usize,
            Some(entries) => {
                let mut n = 5usize;
                for e in entries {
                    n += 8 + e.conv_state.len() * 4 + 1;
                    n += match &e.recurrent {
                        StoredGdnRecurrent::Fp32(vals) => 4 + vals.len() * 4,
                        StoredGdnRecurrent::Int8B32 { encoded, .. } => 8 + encoded.len(),
                    };
                }
                n
            }
        };
        let draft_len = match &self.drafter {
            None => 1usize,
            Some(d) => {
                let mut n = 1 + 8 + 8 + 4;
                for (k, v) in d.keys.iter().zip(d.values.iter()) {
                    n += 4 + k.len() + 4 + v.len();
                }
                n
            }
        };
        (gdn_len, draft_len)
    }
}

impl Qwen4CheckpointCodec for Qwen4CachedCheckpoint {
    fn byte_len(&self) -> usize {
        let mut total = self.base.total_byte_size();
        if let Some(entries) = &self.int8_gdn {
            for e in entries {
                total += e.conv_state.len() * 4;
                total += match &e.recurrent {
                    StoredGdnRecurrent::Fp32(v) => v.len() * 4,
                    StoredGdnRecurrent::Int8B32 { encoded, .. } => encoded.len(),
                };
            }
        }
        if let Some(d) = &self.drafter {
            for (k, v) in d.keys.iter().zip(d.values.iter()) {
                total += k.len() + v.len();
            }
        }
        total
    }

    fn non_shared_byte_len(&self) -> usize {
        let mut total = self.base.non_shared_byte_size();
        if let Some(entries) = &self.int8_gdn {
            for e in entries {
                total += e.conv_state.len() * 4;
                total += match &e.recurrent {
                    StoredGdnRecurrent::Fp32(v) => v.len() * 4,
                    StoredGdnRecurrent::Int8B32 { encoded, .. } => encoded.len(),
                };
            }
        }
        if let Some(d) = &self.drafter {
            for (k, v) in d.keys.iter().zip(d.values.iter()) {
                total += k.len() + v.len();
            }
        }
        total
    }

    fn shared_chunks(&self) -> Vec<([u64; 2], usize)> {
        self.base
            .full_chunks
            .iter()
            .map(|(id, chunk)| (*id, chunk.byte_size()))
            .collect()
    }

    fn collect_hot_chunks(&self, out: &mut HashMap<[u64; 2], Arc<QsaKvChunk>>) {
        for (id, chunk) in &self.base.full_chunks {
            out.entry(*id).or_insert_with(|| Arc::clone(chunk));
        }
    }

    fn supports_external_chunks() -> bool {
        true
    }

    fn seq_len(&self) -> usize {
        self.base.seq_len
    }

    fn cold_encoded_byte_len(&self) -> usize {
        let base_len = self.base.encoded_byte_len();
        let (gdn_len, draft_len) = self.gdn_and_drafter_encoded_lens();
        32 + base_len + gdn_len + draft_len
    }

    fn cold_manifest_byte_len(&self) -> usize {
        let base_len = self.base.manifest_encoded_byte_len();
        let (gdn_len, draft_len) = self.gdn_and_drafter_encoded_lens();
        32 + base_len + gdn_len + draft_len
    }

    fn to_cold_bytes(&self) -> Vec<u8> {
        let base_len = self.base.encoded_byte_len();
        let (gdn_buf, draft_buf) = self.encode_gdn_and_drafter_sections();
        let mut out = Vec::with_capacity(32 + base_len + gdn_buf.len() + draft_buf.len());
        out.extend_from_slice(&QWEN4_PC_MAGIC);
        out.extend_from_slice(&QWEN4_PC_VERSION.to_le_bytes());
        out.extend_from_slice(&(base_len as u64).to_le_bytes());
        out.extend_from_slice(&(gdn_buf.len() as u64).to_le_bytes());
        out.extend_from_slice(&(draft_buf.len() as u64).to_le_bytes());
        self.base
            .write_to(&mut |slice| out.extend_from_slice(slice));
        out.extend_from_slice(&gdn_buf);
        out.extend_from_slice(&draft_buf);
        out
    }

    fn write_cold_pages(
        &self,
        page_count: usize,
        chunk_store: Option<&Qwen4ColdChunkStore>,
    ) -> Result<Vec<PageRef>, String> {
        let use_external = if let Some(store) = chunk_store {
            if !self.base.full_chunks.is_empty() {
                let protected: HashSet<[u64; 2]> =
                    self.base.full_chunks.iter().map(|(id, _)| *id).collect();
                let mut wrote_any = false;
                for (id, chunk) in &self.base.full_chunks {
                    match store.ensure_persisted(*id, chunk, &protected) {
                        Ok(true) => {
                            wrote_any = true;
                            if store.is_foreground_io_active() {
                                std::thread::sleep(COLD_CHUNK_FOREGROUND_YIELD);
                            }
                        }
                        Ok(false) => {}
                        Err(err) => {
                            if wrote_any {
                                store.flush_pending_dir_sync();
                            }
                            return Err(err);
                        }
                    }
                }
                if wrote_any {
                    store.sync_dir();
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        let base_len = if use_external {
            self.base.manifest_encoded_byte_len()
        } else {
            self.base.encoded_byte_len()
        };
        let (gdn_buf, draft_buf) = self.encode_gdn_and_drafter_sections();
        let total_len = 32 + base_len + gdn_buf.len() + draft_buf.len();
        let mut writer = PagedByteWriter::new(total_len, page_count);
        writer.write(&QWEN4_PC_MAGIC);
        writer.write(&QWEN4_PC_VERSION.to_le_bytes());
        writer.write(&(base_len as u64).to_le_bytes());
        writer.write(&(gdn_buf.len() as u64).to_le_bytes());
        writer.write(&(draft_buf.len() as u64).to_le_bytes());
        if use_external {
            self.base
                .write_manifest_to(&mut |slice| writer.write(slice));
        } else {
            self.base.write_to(&mut |slice| writer.write(slice));
        }
        writer.write(&gdn_buf);
        writer.write(&draft_buf);
        Ok(writer.finish())
    }

    fn from_cold_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::from_cold_bytes_with_chunks(bytes, None, &HashMap::new())
    }

    fn from_cold_bytes_with_chunks(
        bytes: &[u8],
        chunk_store: Option<&Qwen4ColdChunkStore>,
        hot_chunks: &HashMap<[u64; 2], Arc<QsaKvChunk>>,
    ) -> Result<Self, String> {
        if bytes.len() < 32 {
            return Err("truncated Qwen4CachedCheckpoint header".to_string());
        }
        if bytes[0..4] != QWEN4_PC_MAGIC {
            return Err("invalid Qwen4CachedCheckpoint magic".to_string());
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if ver != QWEN4_PC_VERSION {
            return Err(format!("unsupported Qwen4CachedCheckpoint version {ver}"));
        }
        let base_len = usize::try_from(u64::from_le_bytes(bytes[8..16].try_into().unwrap()))
            .map_err(|_| "base_len overflow".to_string())?;
        let gdn_len = usize::try_from(u64::from_le_bytes(bytes[16..24].try_into().unwrap()))
            .map_err(|_| "gdn_len overflow".to_string())?;
        let draft_len = usize::try_from(u64::from_le_bytes(bytes[24..32].try_into().unwrap()))
            .map_err(|_| "draft_len overflow".to_string())?;
        let end_base = 32usize
            .checked_add(base_len)
            .ok_or_else(|| "base range overflow".to_string())?;
        let end_gdn = end_base
            .checked_add(gdn_len)
            .ok_or_else(|| "gdn range overflow".to_string())?;
        let end_draft = end_gdn
            .checked_add(draft_len)
            .ok_or_else(|| "draft range overflow".to_string())?;
        if end_draft != bytes.len() {
            return Err("Qwen4CachedCheckpoint payload length mismatch".to_string());
        }
        let base_slice = &bytes[32..end_base];
        let preloaded_chunks: HashMap<[u64; 2], Arc<QsaKvChunk>> = if let Some(store) = chunk_store
        {
            if let Some(all_ids) = scan_manifest_external_chunk_ids(base_slice) {
                let mut missing = Vec::new();
                let mut seen = HashSet::new();
                for id in all_ids {
                    if !hot_chunks.contains_key(&id) && seen.insert(id) {
                        missing.push(id);
                    }
                }
                if !missing.is_empty() {
                    let (loaded, failed) = store.load_chunks_parallel(&missing);
                    if !failed.is_empty() {
                        for (bad_id, err) in &failed {
                            metal::log_warn!(
                                metal::log::LogDomain::Cache,
                                model = qwen4::MODEL_TYPE,
                                "cold chunk {:016x}{:016x} parallel preload failed: {err}",
                                bad_id[0],
                                bad_id[1]
                            );
                        }
                        let (first_id, first_err) = &failed[0];
                        return Err(format!(
                            "failed to load {}/{} cold chunks (loaded {} intact; first {:016x}{:016x}: {first_err})",
                            failed.len(),
                            missing.len(),
                            loaded.len(),
                            first_id[0],
                            first_id[1],
                        ));
                    }
                    loaded
                } else {
                    HashMap::new()
                }
            } else {
                HashMap::new()
            }
        } else {
            HashMap::new()
        };
        let base = Qwen4ChunkedSnapshot::from_manifest_bytes(base_slice, |id| {
            if let Some(hot) = hot_chunks.get(&id) {
                return Ok(Arc::clone(hot));
            }
            if let Some(loaded) = preloaded_chunks.get(&id) {
                return Ok(Arc::clone(loaded));
            }
            let store = chunk_store.ok_or_else(|| {
                Qwen4ModelError::InvalidSnapshot(
                    "chunk-referenced manifest requires cold chunk store".to_owned(),
                )
            })?;
            store
                .load_chunk(id)
                .map_err(Qwen4ModelError::InvalidSnapshot)
        })
        .map_err(|e| e.to_string())?;
        let gdn_slice = &bytes[end_base..end_gdn];
        let Some(&gtag) = gdn_slice.first() else {
            return Err("missing GDN section tag".to_string());
        };
        let int8_gdn = match gtag {
            0 => {
                if gdn_slice.len() != 1 {
                    return Err("unexpected bytes in empty GDN section".to_string());
                }
                None
            }
            1 => {
                if gdn_slice.len() < 5 {
                    return Err("truncated GDN section count".to_string());
                }
                let count = u32::from_le_bytes(gdn_slice[1..5].try_into().unwrap()) as usize;
                let mut cur = 5usize;
                let mut entries = Vec::with_capacity(count.min(256));
                let read_u32 = |buf: &[u8], c: &mut usize| -> Result<u32, String> {
                    if c.saturating_add(4) > buf.len() {
                        return Err("truncated GDN u32".to_string());
                    }
                    let v = u32::from_le_bytes(buf[*c..*c + 4].try_into().unwrap());
                    *c += 4;
                    Ok(v)
                };
                for _ in 0..count {
                    let layer_idx = read_u32(gdn_slice, &mut cur)? as usize;
                    let conv_len = read_u32(gdn_slice, &mut cur)? as usize;
                    let conv_bytes = conv_len
                        .checked_mul(4)
                        .ok_or_else(|| "conv_state overflow".to_string())?;
                    if cur.saturating_add(conv_bytes) > gdn_slice.len() {
                        return Err("truncated conv_state".to_string());
                    }
                    let mut conv_state = Vec::with_capacity(conv_len);
                    for chunk in gdn_slice[cur..cur + conv_bytes].as_chunks::<4>().0 {
                        conv_state.push(f32::from_le_bytes(*chunk));
                    }
                    cur += conv_bytes;
                    if cur >= gdn_slice.len() {
                        return Err("truncated recurrent mode tag".to_string());
                    }
                    let rmode = gdn_slice[cur];
                    cur += 1;
                    let recurrent = match rmode {
                        0 => {
                            let rlen = read_u32(gdn_slice, &mut cur)? as usize;
                            let rbytes = rlen
                                .checked_mul(4)
                                .ok_or_else(|| "recurrent_state overflow".to_string())?;
                            if cur.saturating_add(rbytes) > gdn_slice.len() {
                                return Err("truncated f32 recurrent_state".to_string());
                            }
                            let mut vals = Vec::with_capacity(rlen);
                            for chunk in gdn_slice[cur..cur + rbytes].as_chunks::<4>().0 {
                                vals.push(f32::from_le_bytes(*chunk));
                            }
                            cur += rbytes;
                            StoredGdnRecurrent::Fp32(vals)
                        }
                        1 => {
                            let elems = read_u32(gdn_slice, &mut cur)? as usize;
                            let enc_len = read_u32(gdn_slice, &mut cur)? as usize;
                            if cur.saturating_add(enc_len) > gdn_slice.len() {
                                return Err("truncated int8 recurrent_state".to_string());
                            }
                            let encoded = gdn_slice[cur..cur + enc_len].to_vec();
                            cur += enc_len;
                            StoredGdnRecurrent::Int8B32 { elems, encoded }
                        }
                        other => return Err(format!("unknown recurrent mode {other}")),
                    };
                    entries.push(StoredGdnEntry {
                        layer_idx,
                        conv_state,
                        recurrent,
                    });
                }
                if cur != gdn_slice.len() {
                    return Err("trailing bytes in GDN section".to_string());
                }
                Some(entries)
            }
            other => return Err(format!("unknown GDN section tag {other}")),
        };
        let drafter = decode_drafter_snapshot_opt(&bytes[end_gdn..end_draft])?;
        Ok(Self {
            base,
            int8_gdn,
            drafter,
        })
    }
}

fn resolve_qwen4_prefix_budget_bytes(
    cfg: &PrefixCacheConfig,
    uma_safe_cap_bytes: Option<usize>,
) -> usize {
    let configured = usize::try_from(cfg.hot_bytes).unwrap_or(MAX_QWEN4_PREFIX_CACHE_BYTES);
    let upper = uma_safe_cap_bytes
        .unwrap_or(MAX_CONFIGURED_QWEN4_PREFIX_CACHE_BYTES)
        .min(MAX_CONFIGURED_QWEN4_PREFIX_CACHE_BYTES);
    if configured == 0 {
        upper.max(1)
    } else {
        configured.min(upper.max(1))
    }
}

#[derive(Debug)]
pub(crate) enum Qwen4PrefixOpenError {
    InvalidConfig(String),
    Cold(ColdError),
}

impl fmt::Display for Qwen4PrefixOpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => f.write_str(msg),
            Self::Cold(err) => write!(f, "cold tier error: {err}"),
        }
    }
}

impl std::error::Error for Qwen4PrefixOpenError {}

struct OutstandingColdAdopt {
    request_id: u64,
    tokens: Vec<u32>,
}

struct ColdEncodeJob<C> {
    record_ns: Namespace,
    prefix_tokens: Vec<u32>,
    fingerprint: ColdCheckpointFingerprint,
    page_count: usize,
    hot_resident: bool,
    checkpoint: Arc<C>,
}

struct ColdEncodedPayload {
    record_ns: Namespace,
    prefix_tokens: Vec<u32>,
    fingerprint: ColdCheckpointFingerprint,
    hot_resident: bool,
    pages: Option<Vec<PageRef>>,
}

struct Qwen4ColdState<C> {
    tier: ColdTier,
    chunk_store: Option<Arc<Qwen4ColdChunkStore>>,
    outstanding_adopt: Option<OutstandingColdAdopt>,
    ready_restore: Option<ColdRestore>,
    in_flight_writes: HashMap<u64, ColdCheckpointFingerprint>,
    queued_encode: HashSet<ColdCheckpointFingerprint>,
    persisted: HashSet<ColdCheckpointFingerprint>,
    /// Latest coalesced checkpoint awaiting an idle encode/write slot so final
    /// deeper checkpoints and hot-eviction spills are never dropped silently.
    pending_encode: Option<ColdEncodeJob<C>>,
    encode_tx: Option<SyncSender<ColdEncodeJob<C>>>,
    encoded_rx: Receiver<ColdEncodedPayload>,
    encode_worker: Option<JoinHandle<()>>,
}

/// Streaming page splitter that writes serialized checkpoint slices directly
/// into `page_count` [`PageRef`] buffers without allocating a contiguous
/// multi-GiB intermediate `Vec<u8>`.
struct PagedByteWriter {
    pages: Vec<PageRef>,
    current: Vec<u8>,
    page_idx: usize,
    page_count: usize,
    base_len: usize,
    rem: usize,
    current_target: usize,
}

impl PagedByteWriter {
    fn new(total_len: usize, page_count: usize) -> Self {
        let count = page_count.max(1);
        let base_len = total_len / count;
        let rem = total_len % count;
        let first_target = base_len + usize::from(0 < rem);
        Self {
            pages: Vec::with_capacity(count),
            current: Vec::with_capacity(first_target),
            page_idx: 0,
            page_count: count,
            base_len,
            rem,
            current_target: first_target,
        }
    }

    fn flush_current(&mut self) {
        let buf = std::mem::take(&mut self.current);
        self.pages.push(Page::new(self.page_idx as u64, buf));
        self.page_idx += 1;
        if self.page_idx < self.page_count {
            self.current_target = self.base_len + usize::from(self.page_idx < self.rem);
            self.current = Vec::with_capacity(self.current_target);
        } else {
            self.current_target = 0;
        }
    }

    fn write(&mut self, mut slice: &[u8]) {
        while !slice.is_empty() && self.page_idx < self.page_count {
            if self.current_target == 0 {
                self.flush_current();
                continue;
            }
            let need = self.current_target.saturating_sub(self.current.len());
            let take = slice.len().min(need);
            self.current.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.current.len() == self.current_target {
                self.flush_current();
            }
        }
    }

    fn finish(mut self) -> Vec<PageRef> {
        while self.page_idx < self.page_count {
            self.flush_current();
        }
        self.pages
    }
}

fn chunk_checkpoint_into_pages(mut bytes: Vec<u8>, page_count: usize) -> Vec<PageRef> {
    let count = page_count.max(1);
    if count == 1 {
        return vec![Page::new(0, bytes)];
    }
    let total_len = bytes.len();
    let base = total_len / count;
    let rem = total_len % count;
    let mut rev_pages = Vec::with_capacity(count);
    let mut shrink_countdown = 128usize * 1024 * 1024;
    let mut end = total_len;
    for idx in (1..count).rev() {
        let len = base + usize::from(idx < rem);
        let start = end - len;
        let chunk = bytes.split_off(start);
        rev_pages.push(Page::new(idx as u64, chunk));
        end = start;
        if shrink_countdown <= len {
            // Release trimmed tail pages back to the OS periodically so chunking a
            // 2 GiB 100K checkpoint never doubles transient host RSS.
            bytes.shrink_to_fit();
            shrink_countdown = 128 * 1024 * 1024;
        } else {
            shrink_countdown -= len;
        }
    }
    bytes.shrink_to_fit();
    rev_pages.push(Page::new(0, bytes));
    rev_pages.reverse();
    rev_pages
}

struct CachedQwen4PrefixEntry<C = Qwen4SessionSnapshot> {
    namespace: Namespace,
    namespace_hash: u64,
    tokens: Vec<u32>,
    checkpoint: Arc<C>,
    last_used_at: Instant,
}

type EvictedQwen4PrefixEntry<C> = (Vec<u32>, Arc<C>);
type EvictedQwen4PrefixWithNs<C> = (Namespace, Vec<u32>, Arc<C>);

/// Bounded LRU host-RAM chunk-shared prefix cache with TTL expiry,
/// reverse-attached checkpoint preservation, non-destructive oversized-entry
/// hot-budget guard, macOS VM memory-pressure shedding, and async SSD
/// [`ColdTier`] backing.
pub(crate) struct Qwen4PrefixCache<C = Qwen4SessionSnapshot> {
    page_size: usize,
    hot_budget_bytes: usize,
    session_admission_bytes: usize,
    ttl: Duration,
    model_key: String,
    weights_key: String,
    layout_key: String,
    namespace: Namespace,
    namespace_hash: u64,
    live_bytes: usize,
    /// Shared-chunk refcounts: `chunk_id -> (refcount, byte_size)`.
    chunk_refcounts: HashMap<[u64; 2], (usize, usize)>,
    entries: VecDeque<CachedQwen4PrefixEntry<C>>,
    cold: Option<Qwen4ColdState<C>>,
}

impl<C> Qwen4PrefixCache<C> {
    pub(crate) fn page_size(&self) -> usize {
        self.page_size
    }

    pub(crate) fn live_bytes(&self) -> usize {
        self.live_bytes
    }

    pub(crate) fn hot_budget_bytes(&self) -> usize {
        self.hot_budget_bytes
    }

    pub(crate) fn derive_namespace(&self, salt: &str) -> (Namespace, u64) {
        let ns =
            Namespace::new(&self.model_key, &self.weights_key, &self.layout_key).with_salt(salt);
        let ns_hash = stable_hash64(salt, &self.model_key, &self.weights_key, &self.layout_key);
        (ns, ns_hash)
    }

    pub(crate) fn cold_root(&self) -> Option<&Path> {
        self.cold.as_ref().and_then(|state| state.tier.root())
    }

    pub(crate) fn has_cold_tier(&self) -> bool {
        self.cold.is_some()
    }

    fn chunk_store(&self) -> Option<Arc<Qwen4ColdChunkStore>> {
        self.cold
            .as_ref()
            .and_then(|state| state.chunk_store.clone())
    }

    fn drain_cold_events(&mut self, now_ms: u64) {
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

    fn submit_encoded_cold_payloads(&mut self, now_ms: u64) {
        let mut ready_payloads = Vec::new();
        if let Some(state) = self.cold.as_mut() {
            while let Ok(payload) = state.encoded_rx.try_recv() {
                state.queued_encode.remove(&payload.fingerprint);
                ready_payloads.push(payload);
            }
        }
        if ready_payloads.is_empty() {
            return;
        }
        let min_tokens = match self.cold.as_ref() {
            Some(state) => state.tier.config().min_tokens(),
            None => return,
        };
        let mut hot_depths: HashMap<NamespaceDigest, usize> = HashMap::new();
        for entry in &self.entries {
            if entry.tokens.len() < min_tokens {
                continue;
            }
            let entry_ns = cold_record_namespace(
                &entry.namespace,
                &entry.tokens,
                cache::cold::MIN_RESTORE_TOKENS,
            );
            let digest = NamespaceDigest::of(&entry_ns);
            hot_depths
                .entry(digest)
                .and_modify(|max_depth| *max_depth = (*max_depth).max(entry.tokens.len()))
                .or_insert(entry.tokens.len());
        }
        for payload in ready_payloads {
            let Some(pages) = payload.pages else {
                continue;
            };
            let demand = RestorePoint::disk_demand_of(
                &payload.record_ns,
                payload.prefix_tokens.len(),
                &pages,
                None,
            );
            let submit_res = (|| -> Result<(), ColdError> {
                let state = self.cold.as_mut().ok_or(ColdError::Disabled)?;
                let reservation = state.tier.reserve_evicting_with_policy(
                    demand,
                    EvictionPolicy {
                        prefer_namespace: Some(&payload.record_ns),
                        hot_depths: Some(&hot_depths),
                        allow_cold_only_eviction: !payload.hot_resident,
                    },
                )?;
                let point = RestorePoint::new(
                    &payload.record_ns,
                    &payload.prefix_tokens,
                    &pages,
                    None,
                    self.page_size,
                    self.page_size,
                )?;
                let request = state.tier.submit(point, reservation, now_ms)?;
                state.in_flight_writes.insert(request, payload.fingerprint);
                Ok(())
            })();
            if let Err(err) = submit_res {
                if !cold_refusal_is_ordinary(&err) {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = qwen4::MODEL_TYPE,
                        "cold tier declined prefix: {err}"
                    );
                }
            }
        }
    }

    fn dispatch_pending_cold_encode(&mut self) {
        let Some(state) = self.cold.as_mut() else {
            return;
        };
        if !state.queued_encode.is_empty() || !state.in_flight_writes.is_empty() {
            return;
        }
        let Some(job) = state.pending_encode.take() else {
            return;
        };
        let Some(tx) = &state.encode_tx else {
            return;
        };
        let fp = job.fingerprint;
        match tx.try_send(job) {
            Ok(()) => {
                state.queued_encode.insert(fp);
            }
            Err(TrySendError::Full(returned)) => {
                state.pending_encode = Some(returned);
            }
            Err(TrySendError::Disconnected(_)) => {
                state.encode_tx = None;
            }
        }
    }

    pub(crate) fn poll_cold(&mut self, now_ms: u64) {
        self.submit_encoded_cold_payloads(now_ms);
        self.drain_cold_events(now_ms);
        self.dispatch_pending_cold_encode();
    }

    pub(crate) fn shutdown_cold(&mut self) {
        // Flush any coalesced pending encode, close the channel, and wait for
        // the encoder worker so restart/persistence tests observe all queued
        // checkpoints cleanly.
        if let Some(state) = self.cold.as_mut() {
            if let (Some(tx), Some(job)) = (&state.encode_tx, state.pending_encode.take()) {
                let fp = job.fingerprint;
                if tx.send(job).is_ok() {
                    state.queued_encode.insert(fp);
                }
            }
            state.encode_tx.take();
            if let Some(handle) = state.encode_worker.take() {
                let _ = handle.join();
            }
        }
        let now_ms = cold_unix_ms();
        self.submit_encoded_cold_payloads(now_ms);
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
        if let Some(store) = &state.chunk_store {
            store.flush_pending_dir_sync();
        }
        state.tier.shutdown();
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[derive(Debug, Clone)]
struct ColdAdoptWaitState {
    cold_ns: Namespace,
    min_useful_depth: usize,
    deadline: Instant,
    issued_for_current: bool,
    has_suggested: bool,
}

struct ReadyColdDecode {
    ready: ColdRestore,
    expected_record_ns: Namespace,
    min_useful_depth: usize,
    hot_chunks: HashMap<[u64; 2], Arc<QsaKvChunk>>,
    chunk_store: Option<Arc<Qwen4ColdChunkStore>>,
}

enum ColdAdoptStep {
    DecodeReady(Box<ReadyColdDecode>),
    Pending(ColdAdoptWaitState),
    Miss,
}

struct Qwen4PrefixMatchResult<C> {
    page_size: usize,
    hit: Option<(usize, Arc<C>)>,
    lcp_anchor: Option<usize>,
}

enum HotOrColdMatchStart<C> {
    Hot {
        hit: Option<(usize, Arc<C>)>,
        lcp_anchor: Option<usize>,
    },
    DecodeReady {
        job: Box<ReadyColdDecode>,
        wait: Option<ColdAdoptWaitState>,
    },
    Pending(ColdAdoptWaitState),
}

fn decode_ready_cold<C: Qwen4CheckpointCodec>(
    job: &ReadyColdDecode,
    query_tokens: &[u32],
) -> Option<(usize, Arc<C>)> {
    if !job.ready.is_hit() || !job.ready.is_verified() {
        return None;
    }
    let matched_depth = job.ready.depth();
    if matched_depth <= job.min_useful_depth
        || job.ready.namespace() != &job.expected_record_ns
        || !query_tokens.starts_with(job.ready.tokens())
    {
        return None;
    }
    let total_bytes: usize = job.ready.pages().iter().map(|p| p.bytes()).sum();
    let mut raw = Vec::with_capacity(total_bytes);
    for page in job.ready.pages() {
        raw.extend_from_slice(page.as_bytes());
    }
    let decoded =
        match C::from_cold_bytes_with_chunks(&raw, job.chunk_store.as_deref(), &job.hot_chunks) {
            Ok(ckpt) => ckpt,
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = qwen4::MODEL_TYPE,
                    "ignoring corrupt cold checkpoint at depth {matched_depth}: {err}"
                );
                return None;
            }
        };
    if decoded.seq_len() != matched_depth {
        metal::log_warn!(
            metal::log::LogDomain::Cache,
            model = qwen4::MODEL_TYPE,
            "ignoring cold checkpoint whose seq_len ({}) disagrees with matched depth ({matched_depth})",
            decoded.seq_len()
        );
        return None;
    }
    Some((matched_depth, Arc::new(decoded)))
}

/// Match the longest cached prefix in `cache_mtx` without holding the mutex
/// across cold-tier SSD adopt polling sleeps or parallel `QD = 8` `F_NOCACHE`
/// `.q4c` chunk reads and CRC32C verification.
fn match_longest_unlocked<C: Qwen4CheckpointCodec>(
    cache_mtx: &Mutex<Qwen4PrefixCache<C>>,
    prompt_tokens: &[u32],
) -> Qwen4PrefixMatchResult<C> {
    let query_tokens = &prompt_tokens[..prompt_tokens.len().saturating_sub(1)];
    let (page_size, start) = {
        let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
        let ps = cache.page_size;
        let start = cache.match_longest_hot_or_begin_cold(prompt_tokens);
        (ps, start)
    };
    let mut wait = match start {
        HotOrColdMatchStart::Hot { hit, lcp_anchor } => {
            return Qwen4PrefixMatchResult {
                page_size,
                hit,
                lcp_anchor,
            };
        }
        HotOrColdMatchStart::DecodeReady { job, wait } => {
            if let Some((depth, ckpt)) = decode_ready_cold::<C>(&job, query_tokens) {
                let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                cache.promote_decoded_cold(
                    job.ready.tokens().to_vec(),
                    Arc::clone(&ckpt),
                    Instant::now(),
                );
                let lcp_anchor = cache.find_lcp_anchor(prompt_tokens, depth);
                return Qwen4PrefixMatchResult {
                    page_size,
                    hit: Some((depth, ckpt)),
                    lcp_anchor,
                };
            }
            match wait {
                Some(w) => w,
                None => {
                    let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                    let fallback_hot = cache.match_longest_hot_only(prompt_tokens);
                    let best_len = fallback_hot.as_ref().map_or(0, |(d, _)| *d);
                    let lcp_anchor = cache.find_lcp_anchor(prompt_tokens, best_len);
                    return Qwen4PrefixMatchResult {
                        page_size,
                        hit: fallback_hot,
                        lcp_anchor,
                    };
                }
            }
        }
        HotOrColdMatchStart::Pending(w) => w,
    };

    loop {
        let remaining = wait.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        std::thread::sleep(COLD_ADOPT_POLL_INTERVAL.min(remaining));
        let step = {
            let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            cache.poll_cold_adopt_once(query_tokens, &mut wait)
        };
        match step {
            ColdAdoptStep::DecodeReady(job) => {
                if let Some((depth, ckpt)) = decode_ready_cold::<C>(&job, query_tokens) {
                    let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                    cache.promote_decoded_cold(
                        job.ready.tokens().to_vec(),
                        Arc::clone(&ckpt),
                        Instant::now(),
                    );
                    let lcp_anchor = cache.find_lcp_anchor(prompt_tokens, depth);
                    return Qwen4PrefixMatchResult {
                        page_size,
                        hit: Some((depth, ckpt)),
                        lcp_anchor,
                    };
                }
                let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                if !cache.retry_cold_adopt_after_decode_miss(query_tokens, &mut wait) {
                    break;
                }
            }
            ColdAdoptStep::Miss => break,
            ColdAdoptStep::Pending(next_wait) => wait = next_wait,
        }
    }
    let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
    let fallback_hot = cache.match_longest_hot_only(prompt_tokens);
    let best_len = fallback_hot.as_ref().map_or(0, |(d, _)| *d);
    let lcp_anchor = cache.find_lcp_anchor(prompt_tokens, best_len);
    Qwen4PrefixMatchResult {
        page_size,
        hit: fallback_hot,
        lcp_anchor,
    }
}

impl<C> Drop for Qwen4PrefixCache<C> {
    fn drop(&mut self) {
        self.shutdown_cold();
    }
}

impl<C: Qwen4CheckpointCodec> Qwen4PrefixCache<C> {
    fn account_insert(&mut self, checkpoint: &C) {
        self.live_bytes = self
            .live_bytes
            .saturating_add(checkpoint.non_shared_byte_len());
        for (cid, cbytes) in checkpoint.shared_chunks() {
            let entry = self.chunk_refcounts.entry(cid).or_insert((0, cbytes));
            if entry.0 == 0 {
                self.live_bytes = self.live_bytes.saturating_add(cbytes);
            }
            entry.0 += 1;
        }
    }

    fn account_remove(&mut self, checkpoint: &C) {
        self.live_bytes = self
            .live_bytes
            .saturating_sub(checkpoint.non_shared_byte_len());
        for (cid, cbytes) in checkpoint.shared_chunks() {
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

    fn incremental_bytes_for(&self, checkpoint: &C) -> usize {
        let mut inc = checkpoint.non_shared_byte_len();
        let mut seen = HashSet::new();
        for (cid, cbytes) in checkpoint.shared_chunks() {
            if !self.chunk_refcounts.contains_key(&cid) && seen.insert(cid) {
                inc = inc.saturating_add(cbytes);
            }
        }
        inc
    }

    pub(crate) fn open(
        cfg: &PrefixCacheConfig,
        model_key: &str,
        weights_key: &str,
        layout_key: &str,
        uma_safe_cap_bytes: Option<usize>,
    ) -> Result<Self, Qwen4PrefixOpenError> {
        if cfg.salt.is_empty() {
            return Err(Qwen4PrefixOpenError::InvalidConfig(
                "the namespace salt must not be empty".to_string(),
            ));
        }
        if let Some(dir) = &cfg.cold_dir {
            if dir.as_os_str().is_empty() {
                return Err(Qwen4PrefixOpenError::InvalidConfig(
                    "the cold tier directory must not be empty".to_string(),
                ));
            }
        }
        if cfg.cold_disk_quota == Some(0) {
            return Err(Qwen4PrefixOpenError::InvalidConfig(
                "the cold tier disk quota must be at least 1 byte".to_string(),
            ));
        }
        if cfg.cold_dir.is_none() && cfg.cold_disk_quota.is_some() {
            return Err(Qwen4PrefixOpenError::InvalidConfig(
                "cold_disk_quota requires cold_dir to be set".to_string(),
            ));
        }

        let page_size = cfg.page_size.max(1);
        let hot_budget_bytes = resolve_qwen4_prefix_budget_bytes(cfg, uma_safe_cap_bytes);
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
                // Compact Q4CK v2 manifests hold only GDN + drafter + chunk IDs
                // (~65 MiB in bf16, ~20 MiB in int8) while deduplicated QsaKvChunks
                // carry ~90% of cold SSD bytes. Reserve 1/8 (capped at 1 GiB) for
                // manifests (~15+ 120K bf16 checkpoints) and give the remaining 7/8
                // to the deduplicated chunk pool.
                let (manifest_quota, chunk_store) = if C::supports_external_chunks()
                    && disk_quota >= 2 * 1024 * 1024
                {
                    let mq = (disk_quota / 8)
                        .clamp(1024 * 1024, 1024 * 1024 * 1024)
                        .min(disk_quota);
                    let cq = disk_quota.saturating_sub(mq);
                    match Qwen4ColdChunkStore::open(scoped_root.join("chunks"), cq) {
                        Ok(store) => (mq, Some(Arc::new(store))),
                        Err(err) => {
                            metal::log_warn!(
                                metal::log::LogDomain::Cache,
                                model = qwen4::MODEL_TYPE,
                                "cold chunk store unavailable ({err}); falling back to inline manifests"
                            );
                            (disk_quota, None)
                        }
                    }
                } else {
                    (disk_quota, None)
                };
                let queue_bytes =
                    manifest_quota.clamp(DEFAULT_QUEUE_BYTES, MAX_QWEN4_COLD_QUEUE_BYTES);
                let cold_cfg = ColdConfig::builder()
                    .persistent_restore()
                    .root(scoped_root)
                    .disk_quota(manifest_quota)
                    .queue_bytes(queue_bytes)
                    .page_size(page_size)
                    .grid(page_size)
                    .write_delay_ms(0)
                    .file_prepare(metal::io::configure_cold_file_nocache)
                    .build()
                    .map_err(|err| Qwen4PrefixOpenError::InvalidConfig(err.to_string()))?;
                let tier = ColdTier::open(cold_cfg).map_err(Qwen4PrefixOpenError::Cold)?;
                crate::prefix_cache::write_cold_scope_metadata(tier.config().root(), model_key);
                let (encode_tx, encode_rx) =
                    mpsc::sync_channel::<ColdEncodeJob<C>>(COLD_ENCODE_CHANNEL_CAP);
                let (encoded_tx, encoded_rx) = mpsc::channel::<ColdEncodedPayload>();
                let worker_store = chunk_store.clone();
                let encode_worker = std::thread::Builder::new()
                    .name("genie-q4-cold-enc".to_string())
                    .spawn(move || {
                        while let Ok(job) = encode_rx.recv() {
                            let pages = match job
                                .checkpoint
                                .write_cold_pages(job.page_count, worker_store.as_deref())
                            {
                                Ok(p) => Some(p),
                                Err(err) => {
                                    metal::log_warn!(
                                        metal::log::LogDomain::Cache,
                                        model = qwen4::MODEL_TYPE,
                                        "cold chunk encode skipped: {err}"
                                    );
                                    None
                                }
                            };
                            if encoded_tx
                                .send(ColdEncodedPayload {
                                    record_ns: job.record_ns,
                                    prefix_tokens: job.prefix_tokens,
                                    fingerprint: job.fingerprint,
                                    hot_resident: job.hot_resident,
                                    pages,
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                        if let Some(store) = &worker_store {
                            store.flush_pending_dir_sync();
                        }
                    })
                    .ok();
                Some(Qwen4ColdState {
                    tier,
                    chunk_store,
                    outstanding_adopt: None,
                    ready_restore: None,
                    in_flight_writes: HashMap::new(),
                    queued_encode: HashSet::new(),
                    persisted: HashSet::new(),
                    pending_encode: None,
                    encode_tx: encode_worker.as_ref().map(|_| encode_tx),
                    encoded_rx,
                    encode_worker,
                })
            }
        };

        Ok(Self {
            page_size,
            hot_budget_bytes,
            session_admission_bytes,
            ttl: Duration::from_millis(cfg.ttl_ms.max(1)),
            model_key: model_key.to_string(),
            weights_key: weights_key.to_string(),
            layout_key: layout_key.to_string(),
            namespace,
            namespace_hash,
            live_bytes: 0,
            chunk_refcounts: HashMap::new(),
            entries: VecDeque::new(),
            cold,
        })
    }

    fn purge_expired(&mut self, now: Instant) {
        let ttl = self.ttl;
        let mut idx = 0usize;
        while idx < self.entries.len() {
            if now.saturating_duration_since(self.entries[idx].last_used_at) > ttl {
                if let Some(evicted) = self.entries.remove(idx) {
                    self.account_remove(&evicted.checkpoint);
                }
            } else {
                idx += 1;
            }
        }
    }

    fn prepare_cold_decode(
        &self,
        ready: ColdRestore,
        expected_record_ns: &Namespace,
        min_useful_depth: usize,
    ) -> ReadyColdDecode {
        let mut hot_chunks: HashMap<[u64; 2], Arc<QsaKvChunk>> = HashMap::new();
        for entry in &self.entries {
            entry.checkpoint.collect_hot_chunks(&mut hot_chunks);
        }
        let chunk_store = self
            .cold
            .as_ref()
            .and_then(|state| state.chunk_store.clone());
        ReadyColdDecode {
            ready,
            expected_record_ns: expected_record_ns.clone(),
            min_useful_depth,
            hot_chunks,
            chunk_store,
        }
    }

    fn promote_decoded_cold(&mut self, tokens: Vec<u32>, ckpt_arc: Arc<C>, now: Instant) {
        let ns = self.namespace.clone();
        let ns_hash = self.namespace_hash;
        self.promote_decoded_cold_in(&ns, ns_hash, tokens, ckpt_arc, now);
    }

    fn promote_decoded_cold_in(
        &mut self,
        ns: &Namespace,
        ns_hash: u64,
        tokens: Vec<u32>,
        ckpt_arc: Arc<C>,
        now: Instant,
    ) {
        let (_, evicted) = self.insert_hot_only_in(ns, ns_hash, tokens, ckpt_arc, now);
        for (evicted_ns, evicted_tokens, evicted_ckpt) in evicted {
            self.persist_to_cold_async_in(&evicted_ns, &evicted_tokens, &evicted_ckpt, false);
        }
    }

    pub(crate) fn find_hot_chunks(&self, ids: &[[u64; 2]]) -> HashMap<[u64; 2], Arc<QsaKvChunk>> {
        if ids.is_empty() {
            return HashMap::new();
        }
        let mut all_hot: HashMap<[u64; 2], Arc<QsaKvChunk>> = HashMap::new();
        for entry in &self.entries {
            entry.checkpoint.collect_hot_chunks(&mut all_hot);
        }
        let mut matched = HashMap::new();
        for &id in ids {
            if let Some(chunk) = all_hot.get(&id) {
                matched.insert(id, Arc::clone(chunk));
            }
        }
        matched
    }

    /// Return whether an unexpired hot checkpoint already covers the exact
    /// prefix `tokens` and satisfies `predicate`, refreshing its LRU timestamp
    /// when found so repeated identical prompts skip redundant re-capture.
    fn contains_exact_hot_matching<F>(&mut self, tokens: &[u32], predicate: F) -> bool
    where
        F: Fn(&C) -> bool,
    {
        let now = Instant::now();
        let ttl = self.ttl;
        let ns = self.namespace_hash;
        if let Some(entry) = self.entries.iter_mut().find(|e| {
            e.namespace_hash == ns
                && e.tokens.len() == tokens.len()
                && now.saturating_duration_since(e.last_used_at) <= ttl
                && e.tokens.as_slice() == tokens
                && predicate(&e.checkpoint)
        }) {
            entry.last_used_at = now;
            return true;
        }
        false
    }

    /// Deepest page-aligned common prefix across live entries in this namespace
    /// that extends at least `LCP_ANCHOR_MIN_GAIN_PAGES * page_size` (`128`)
    /// tokens strictly deeper than `best_len` (without equaling `prompt_tokens.len()`).
    fn find_lcp_anchor(&self, prompt_tokens: &[u32], best_len: usize) -> Option<usize> {
        let max_reusable = prompt_tokens.len().saturating_sub(1);
        let step = self.page_size.max(1);
        let min_anchor = best_len.saturating_add(step.saturating_mul(LCP_ANCHOR_MIN_GAIN_PAGES));
        if max_reusable < min_anchor {
            return None;
        }
        let query = &prompt_tokens[..max_reusable];
        let ns = self.namespace_hash;
        let mut best_lcp = 0usize;
        for entry in &self.entries {
            if entry.namespace_hash != ns || entry.tokens.len() < min_anchor {
                continue;
            }
            let lcp = common_prefix_len(&entry.tokens, query);
            let aligned_lcp = (lcp / step) * step;
            if aligned_lcp >= min_anchor && aligned_lcp > best_lcp {
                best_lcp = aligned_lcp;
            }
        }
        (best_lcp >= min_anchor).then_some(best_lcp)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_and_promote_cold_in(
        &mut self,
        ns: &Namespace,
        ns_hash: u64,
        ready: ColdRestore,
        expected_record_ns: &Namespace,
        query_tokens: &[u32],
        min_useful_depth: usize,
        now: Instant,
    ) -> Option<(usize, Arc<C>)> {
        let job = self.prepare_cold_decode(ready, expected_record_ns, min_useful_depth);
        let (matched_depth, ckpt_arc) = decode_ready_cold::<C>(&job, query_tokens)?;
        self.promote_decoded_cold_in(
            ns,
            ns_hash,
            job.ready.tokens().to_vec(),
            Arc::clone(&ckpt_arc),
            now,
        );
        Some((matched_depth, ckpt_arc))
    }

    fn adopt_from_cold_in(
        &mut self,
        ns: &Namespace,
        ns_hash: u64,
        query_tokens: &[u32],
        min_useful_depth: usize,
        now: Instant,
    ) -> Option<(usize, Arc<C>)> {
        let cold_ns = cold_record_namespace(ns, query_tokens, cache::cold::MIN_RESTORE_TOKENS);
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
            if let Some(hit) = self.decode_and_promote_cold_in(
                ns,
                ns_hash,
                ready,
                &cold_ns,
                query_tokens,
                min_useful_depth,
                now,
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
                            model = qwen4::MODEL_TYPE,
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
                if let Some(hit) = self.decode_and_promote_cold_in(
                    ns,
                    ns_hash,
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

    /// Read-only LPM probe matching entries up to `tokens.len()` inclusive in `ns_hash`.
    pub(crate) fn match_depth_hint_in(&self, ns_hash: u64, tokens: &[u32]) -> usize {
        if tokens.is_empty() {
            return 0;
        }
        let now = Instant::now();
        let mut best_len = 0usize;
        for entry in &self.entries {
            if now.saturating_duration_since(entry.last_used_at) > self.ttl {
                continue;
            }
            let depth = entry.tokens.len();
            if entry.namespace_hash == ns_hash
                && depth > best_len
                && depth <= tokens.len()
                && tokens[..depth] == entry.tokens[..]
            {
                best_len = depth;
            }
        }
        best_len
    }

    /// Match the longest valid cached prefix at or below `max_tokens.len()` (inclusive)
    /// under `(ns, ns_hash)`, consulting both hot RAM and SSD [`ColdTier`].
    ///
    /// Returns `(matched_depth, checkpoint, restored_from_cold)`.
    pub(crate) fn match_at_or_below_in(
        &mut self,
        ns: &Namespace,
        ns_hash: u64,
        max_tokens: &[u32],
    ) -> Option<(usize, Arc<C>, bool)> {
        self.poll_cold(cold_unix_ms());
        if max_tokens.is_empty() {
            return None;
        }
        let now = Instant::now();
        self.purge_expired(now);

        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (idx, entry) in self.entries.iter().enumerate() {
            let depth = entry.tokens.len();
            if entry.namespace_hash == ns_hash
                && depth > best_len
                && depth <= max_tokens.len()
                && max_tokens[..depth] == entry.tokens[..]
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
            let max_cold_depth = (max_tokens.len() / self.page_size) * self.page_size;
            if max_cold_depth >= min_cold_tokens && best_len < max_cold_depth {
                if let Some((cold_depth, cold_ckpt)) =
                    self.adopt_from_cold_in(ns, ns_hash, max_tokens, best_len, now)
                {
                    return Some((cold_depth, cold_ckpt, true));
                }
            }
        }

        let idx = best_idx?;
        let mut hit = self.entries.remove(idx)?;
        hit.last_used_at = now;
        let ckpt = Arc::clone(&hit.checkpoint);
        if let Some(store) = self.cold.as_ref().and_then(|s| s.chunk_store.as_ref()) {
            store.touch_chunks(ckpt.shared_chunks().into_iter().map(|(id, _)| id));
        }
        self.entries.push_back(hit);
        Some((best_len, ckpt, false))
    }

    /// Match the longest valid cached prefix strictly shorter than `prompt_tokens.len()`.
    #[cfg(test)]
    fn match_longest(&mut self, prompt_tokens: &[u32]) -> Option<(usize, Arc<C>)> {
        if prompt_tokens.len() < 2 {
            self.poll_cold(cold_unix_ms());
            return None;
        }
        let ns = self.namespace.clone();
        let ns_hash = self.namespace_hash;
        self.match_at_or_below_in(&ns, ns_hash, &prompt_tokens[..prompt_tokens.len() - 1])
            .map(|(depth, ckpt, _)| (depth, ckpt))
    }

    /// Non-blocking prefix match that returns any hot RAM hit (plus any
    /// page-aligned Radix-LCP anchor deeper than the best hot match) immediately,
    /// and when a deeper cold-tier SSD record may exist, returns either a
    /// [`ReadyColdDecode`] (to decode outside the `prefix_cache` lock) or a
    /// [`ColdAdoptWaitState`] so the caller sleeps *outside* the mutex.
    fn match_longest_hot_or_begin_cold(&mut self, prompt_tokens: &[u32]) -> HotOrColdMatchStart<C> {
        self.poll_cold(cold_unix_ms());
        if prompt_tokens.len() < 2 {
            return HotOrColdMatchStart::Hot {
                hit: None,
                lcp_anchor: None,
            };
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
                match self.begin_cold_adopt_nonblocking(&prompt_tokens[..max_reusable], best_len) {
                    HotOrColdMatchStart::DecodeReady { job, wait } => {
                        return HotOrColdMatchStart::DecodeReady { job, wait };
                    }
                    HotOrColdMatchStart::Pending(wait) => {
                        return HotOrColdMatchStart::Pending(wait);
                    }
                    HotOrColdMatchStart::Hot { .. } => {}
                }
            }
        }

        let hot_hit = best_idx.and_then(|idx| {
            let mut hit = self.entries.remove(idx)?;
            hit.last_used_at = now;
            let ckpt = Arc::clone(&hit.checkpoint);
            if let Some(store) = self.cold.as_ref().and_then(|s| s.chunk_store.as_ref()) {
                store.touch_chunks(ckpt.shared_chunks().into_iter().map(|(id, _)| id));
            }
            self.entries.push_back(hit);
            Some((best_len, ckpt))
        });
        let lcp_anchor = self.find_lcp_anchor(prompt_tokens, best_len);
        HotOrColdMatchStart::Hot {
            hit: hot_hit,
            lcp_anchor,
        }
    }

    fn match_longest_hot_only(&mut self, prompt_tokens: &[u32]) -> Option<(usize, Arc<C>)> {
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
        if let Some(store) = self.cold.as_ref().and_then(|s| s.chunk_store.as_ref()) {
            store.touch_chunks(ckpt.shared_chunks().into_iter().map(|(id, _)| id));
        }
        self.entries.push_back(hit);
        Some((best_len, ckpt))
    }

    fn begin_cold_adopt_nonblocking(
        &mut self,
        query_tokens: &[u32],
        min_useful_depth: usize,
    ) -> HotOrColdMatchStart<C> {
        let cold_ns = cold_record_namespace(
            &self.namespace,
            query_tokens,
            cache::cold::MIN_RESTORE_TOKENS,
        );
        let query_len = (query_tokens.len() / self.page_size) * self.page_size;
        let Some((suggested, has_ready, has_outstanding)) = self.cold.as_ref().map(|state| {
            (
                state
                    .tier
                    .suggested_adopt_timeout_deeper(&cold_ns, min_useful_depth, query_len),
                state.ready_restore.is_some(),
                state.outstanding_adopt.is_some(),
            )
        }) else {
            return HotOrColdMatchStart::Hot {
                hit: None,
                lcp_anchor: None,
            };
        };
        if suggested.is_none() && !has_ready && !has_outstanding {
            return HotOrColdMatchStart::Hot {
                hit: None,
                lcp_anchor: None,
            };
        }
        let timeout = suggested.unwrap_or(cache::cold::MIN_ADOPT_TIMEOUT);
        let deadline = Instant::now() + timeout;
        let mut issued_for_current = self
            .cold
            .as_ref()
            .and_then(|s| s.outstanding_adopt.as_ref())
            .is_some_and(|pending| pending.tokens == query_tokens);

        if let Some(ready) = self
            .cold
            .as_mut()
            .and_then(|state| state.ready_restore.take())
        {
            let job = self.prepare_cold_decode(ready, &cold_ns, min_useful_depth);
            let fallback_wait = if suggested.is_some()
                && self
                    .cold
                    .as_ref()
                    .is_some_and(|s| s.outstanding_adopt.is_none())
            {
                let enqueued = self.enqueue_cold_adopt_query(&cold_ns, query_tokens);
                if enqueued {
                    Some(ColdAdoptWaitState {
                        cold_ns,
                        min_useful_depth,
                        deadline,
                        issued_for_current: true,
                        has_suggested: true,
                    })
                } else {
                    None
                }
            } else if self
                .cold
                .as_ref()
                .is_some_and(|s| s.outstanding_adopt.is_some())
            {
                Some(ColdAdoptWaitState {
                    cold_ns,
                    min_useful_depth,
                    deadline,
                    issued_for_current,
                    has_suggested: suggested.is_some(),
                })
            } else {
                None
            };
            return HotOrColdMatchStart::DecodeReady {
                job: Box::new(job),
                wait: fallback_wait,
            };
        }

        if suggested.is_none()
            && self
                .cold
                .as_ref()
                .is_none_or(|state| state.outstanding_adopt.is_none())
        {
            return HotOrColdMatchStart::Hot {
                hit: None,
                lcp_anchor: None,
            };
        }
        if self
            .cold
            .as_ref()
            .is_some_and(|s| s.outstanding_adopt.is_none())
        {
            if suggested.is_none() || !self.enqueue_cold_adopt_query(&cold_ns, query_tokens) {
                return HotOrColdMatchStart::Hot {
                    hit: None,
                    lcp_anchor: None,
                };
            }
            issued_for_current = true;
        }
        let mut wait = ColdAdoptWaitState {
            cold_ns,
            min_useful_depth,
            deadline,
            issued_for_current,
            has_suggested: suggested.is_some(),
        };
        match self.poll_cold_adopt_once(query_tokens, &mut wait) {
            ColdAdoptStep::DecodeReady(job) => HotOrColdMatchStart::DecodeReady {
                job,
                wait: Some(wait),
            },
            ColdAdoptStep::Miss => HotOrColdMatchStart::Hot {
                hit: None,
                lcp_anchor: None,
            },
            ColdAdoptStep::Pending(_) => HotOrColdMatchStart::Pending(wait),
        }
    }

    fn enqueue_cold_adopt_query(&mut self, cold_ns: &Namespace, query_tokens: &[u32]) -> bool {
        let now_ms = cold_unix_ms();
        let Some(state) = self.cold.as_mut() else {
            return false;
        };
        if state.outstanding_adopt.is_some() {
            return true;
        }
        match state.tier.adopt(cold_ns, query_tokens, now_ms) {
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
                        model = qwen4::MODEL_TYPE,
                        "cold tier refused adoption: {err}"
                    );
                }
                false
            }
        }
    }

    fn poll_cold_adopt_once(
        &mut self,
        _query_tokens: &[u32],
        wait: &mut ColdAdoptWaitState,
    ) -> ColdAdoptStep {
        self.poll_cold(cold_unix_ms());
        if let Some(ready) = self
            .cold
            .as_mut()
            .and_then(|state| state.ready_restore.take())
        {
            let job = self.prepare_cold_decode(ready, &wait.cold_ns, wait.min_useful_depth);
            return ColdAdoptStep::DecodeReady(Box::new(job));
        }
        let still_waiting = self
            .cold
            .as_ref()
            .is_some_and(|state| state.outstanding_adopt.is_some());
        if !still_waiting || Instant::now() >= wait.deadline {
            return ColdAdoptStep::Miss;
        }
        ColdAdoptStep::Pending(wait.clone())
    }

    fn retry_cold_adopt_after_decode_miss(
        &mut self,
        query_tokens: &[u32],
        wait: &mut ColdAdoptWaitState,
    ) -> bool {
        if wait.issued_for_current || !wait.has_suggested || Instant::now() >= wait.deadline {
            return false;
        }
        if !self.enqueue_cold_adopt_query(&wait.cold_ns, query_tokens) {
            return false;
        }
        wait.issued_for_current = true;
        true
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

    /// Insert into hot RAM with:
    /// 1. Non-destructive oversized-entry hot-budget guard (an entry larger
    ///    than `hot_budget_bytes` or `session_admission_bytes` is rejected
    ///    before touching any existing cached entry).
    /// 2. Safe reverse-attached checkpoint preservation (a shallower checkpoint
    ///    attached after a deeper continuation along the same token chain never
    ///    evicts or strips the deeper checkpoint).
    #[cfg(test)]
    fn insert_hot_only(
        &mut self,
        prefix_tokens: Vec<u32>,
        checkpoint: Arc<C>,
        now: Instant,
    ) -> (bool, Vec<EvictedQwen4PrefixEntry<C>>) {
        let ns = self.namespace.clone();
        let ns_hash = self.namespace_hash;
        let (inserted, evicted) =
            self.insert_hot_only_in(&ns, ns_hash, prefix_tokens, checkpoint, now);
        (
            inserted,
            evicted
                .into_iter()
                .map(|(_, tokens, ckpt)| (tokens, ckpt))
                .collect(),
        )
    }

    fn insert_hot_only_in(
        &mut self,
        entry_namespace: &Namespace,
        ns: u64,
        prefix_tokens: Vec<u32>,
        checkpoint: Arc<C>,
        now: Instant,
    ) -> (bool, Vec<EvictedQwen4PrefixWithNs<C>>) {
        let total_bytes = checkpoint.byte_len();
        if prefix_tokens.is_empty() || total_bytes == 0 {
            return (false, Vec::new());
        }
        self.purge_expired(now);
        let inc_bytes = self.incremental_bytes_for(&checkpoint);
        if inc_bytes > self.hot_budget_bytes || inc_bytes > self.session_admission_bytes {
            return (false, Vec::new());
        }

        // Replace exact duplicate entries in the same namespace.
        let mut idx = 0usize;
        while idx < self.entries.len() {
            let duplicate =
                self.entries[idx].namespace_hash == ns && self.entries[idx].tokens == prefix_tokens;
            if duplicate {
                if let Some(old) = self.entries.remove(idx) {
                    self.account_remove(&old.checkpoint);
                }
            } else {
                idx += 1;
            }
        }

        // Retire superseded unbranched ancestors along the same linear chain
        // (unless a strictly deeper continuation already extends `prefix_tokens`,
        // i.e. reverse-attachment). Because `checkpoint` shares all completed
        // `QsaKvChunk`s via `Arc`, retiring dead prior-turn entries immediately
        // reclaims ~85 MiB/turn of unshared FP32 GDN + Drafter + tail buffers.
        let has_deeper_continuation = self.entries.iter().any(|entry| {
            entry.namespace_hash == ns
                && entry.tokens.len() > prefix_tokens.len()
                && entry.tokens.starts_with(&prefix_tokens)
        });
        if !has_deeper_continuation {
            let new_len = prefix_tokens.len();
            let step = self.page_size.max(1);
            // Collect ancestors of `prefix_tokens` and the maximum LCP of any
            // diverging branch in the same namespace in one O(n * L) pass.
            // Because every ancestor `a` is a prefix of `prefix_tokens`, another
            // entry `other` diverges from `a` iff `other` diverges from
            // `prefix_tokens` (`lcp < other.len() && lcp < new_len`) with
            // `lcp >= a.len()`, turning the per-ancestor check into O(1).
            let mut ancestors: Vec<(usize, usize)> = Vec::new();
            let mut max_branch_lcp: Option<usize> = None;
            for (idx, entry) in self.entries.iter().enumerate() {
                if entry.namespace_hash != ns {
                    continue;
                }
                let lcp = common_prefix_len(&entry.tokens, &prefix_tokens);
                let old_len = entry.tokens.len();
                if lcp == old_len && old_len < new_len {
                    ancestors.push((idx, old_len));
                } else if lcp < old_len && lcp < new_len {
                    max_branch_lcp = Some(max_branch_lcp.map_or(lcp, |cur| cur.max(lcp)));
                }
            }
            ancestors.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
            let mut kept_recent_buckets: HashSet<usize> = HashSet::new();
            let mut kept_stride_buckets: HashSet<usize> = HashSet::new();
            let mut kept_tail_anchor = false;
            let mut retire_indices = Vec::new();
            for (idx, old_len) in ancestors {
                // Protect any ancestor that another distinct branch diverges from.
                if max_branch_lcp.is_some_and(|lcp| lcp >= old_len) {
                    continue;
                }
                // Non-page-aligned prior turn heads cannot persist to cold tier
                // and are unconditionally superseded once the conversation moves on.
                if !old_len.is_multiple_of(step) {
                    retire_indices.push(idx);
                    continue;
                }
                // Preserve the single immediate page-aligned tail anchor of an
                // unaligned turn head (`<= 2 * page_size`, e.g. `3296 -> 3311`
                // or `2016 -> 2056`) for tail-appended hits and cold spillover.
                if !new_len.is_multiple_of(step)
                    && new_len.saturating_sub(old_len) <= step.saturating_mul(2)
                    && !kept_tail_anchor
                {
                    kept_tail_anchor = true;
                    continue;
                }
                // Preserve `PREFILL_COLD_CHUNK_ROWS` (`2048`) periodic anchors on
                // short prompts (`< 16K`) so concurrent 50%/80% multi-turn forks
                // retain their intermediate base checkpoint.
                if new_len < QWEN4_COLD_CONTINUATION_STRIDE
                    && old_len.is_multiple_of(PREFILL_COLD_CHUNK_ROWS)
                {
                    continue;
                }
                let gap = new_len.saturating_sub(old_len);
                if gap < QWEN4_COLD_CONTINUATION_STRIDE {
                    // Within the trailing 16K window: retain the deepest
                    // page-aligned ancestor in each `QWEN4_RECENT_BRANCH_STRIDE`
                    // (`4,096`-token) bucket. Because we iterate deepest-first
                    // and do not consume a bucket for `kept_tail_anchor`, this
                    // also guarantees the most recent prior turn head survives
                    // for 1-turn retry/compaction branches while bounding hot
                    // retention to at most 4–5 Arc-shared recent anchors.
                    let recent_bucket = old_len / QWEN4_RECENT_BRANCH_STRIDE;
                    if !kept_recent_buckets.insert(recent_bucket) {
                        retire_indices.push(idx);
                    }
                    continue;
                }
                // Beyond one 16K stride: keep at most 1 unpersisted page-aligned
                // anchor per `QWEN4_COLD_CONTINUATION_STRIDE` bucket.
                let bucket = old_len / QWEN4_COLD_CONTINUATION_STRIDE;
                let already_cold = self.cold.as_ref().is_some_and(|state| {
                    let record_ns = cold_record_namespace(
                        &self.entries[idx].namespace,
                        &self.entries[idx].tokens,
                        cache::cold::MIN_RESTORE_TOKENS,
                    );
                    let fp = ColdCheckpointFingerprint::of(&record_ns, &self.entries[idx].tokens);
                    state.persisted.contains(&fp)
                });
                if already_cold || !kept_stride_buckets.insert(bucket) {
                    retire_indices.push(idx);
                }
            }
            retire_indices.sort_unstable_by(|a, b| b.cmp(a));
            for idx in retire_indices {
                if let Some(old) = self.entries.remove(idx) {
                    self.account_remove(&old.checkpoint);
                }
            }
        }

        // Reclaim LRU headroom from unrelated entries only; protect any entry
        // that strictly extends `prefix_tokens` (reverse-attached continuation).
        let mut evicted_entries = Vec::new();
        let mut cursor = 0usize;
        while self
            .live_bytes
            .saturating_add(self.incremental_bytes_for(&checkpoint))
            > self.hot_budget_bytes
            && cursor < self.entries.len()
        {
            let protects_deeper = {
                let entry = &self.entries[cursor];
                entry.namespace_hash == ns
                    && entry.tokens.len() > prefix_tokens.len()
                    && entry.tokens.starts_with(&prefix_tokens)
            };
            if protects_deeper {
                cursor += 1;
                continue;
            }
            if let Some(evicted) = self.entries.remove(cursor) {
                self.account_remove(&evicted.checkpoint);
                evicted_entries.push((evicted.namespace, evicted.tokens, evicted.checkpoint));
            }
        }

        // If protected deeper continuations alone occupy the hot budget so this
        // shallower checkpoint cannot fit alongside them, decline non-destructively.
        if self
            .live_bytes
            .saturating_add(self.incremental_bytes_for(&checkpoint))
            > self.hot_budget_bytes
        {
            return (false, evicted_entries);
        }

        self.account_insert(&checkpoint);
        self.entries.push_back(CachedQwen4PrefixEntry {
            namespace: entry_namespace.clone(),
            namespace_hash: ns,
            tokens: prefix_tokens,
            checkpoint,
            last_used_at: now,
        });
        (true, evicted_entries)
    }

    fn persist_to_cold_async_in(
        &mut self,
        entry_namespace: &Namespace,
        prefix_tokens: &[u32],
        checkpoint: &Arc<C>,
        hot_resident: bool,
    ) {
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
            entry_namespace,
            prefix_tokens,
            cache::cold::MIN_RESTORE_TOKENS,
        );
        let fingerprint = ColdCheckpointFingerprint::of(&record_ns, prefix_tokens);
        if let Some(state) = self.cold.as_mut() {
            // Check manifest byte length against ColdTier's queue cap (compact
            // chunk-ref manifest when chunk store is active, full payload otherwise).
            let manifest_bytes = if state.chunk_store.is_some() {
                checkpoint.cold_manifest_byte_len()
            } else {
                checkpoint.cold_encoded_byte_len()
            };
            if manifest_bytes as u64 > state.tier.config().queue_bytes() {
                return;
            }
            if state.queued_encode.contains(&fingerprint)
                || state.in_flight_writes.values().any(|fp| *fp == fingerprint)
            {
                return;
            }
            if state.persisted.contains(&fingerprint) {
                if state.tier.contains_record(&record_ns, prefix_tokens.len()) {
                    return;
                }
                state.persisted.remove(&fingerprint);
            }
            let page_count = prefix_tokens.len() / self.page_size;
            let job = ColdEncodeJob {
                record_ns: record_ns.clone(),
                prefix_tokens: prefix_tokens.to_vec(),
                fingerprint,
                page_count,
                hot_resident,
                checkpoint: Arc::clone(checkpoint),
            };
            if !state.queued_encode.is_empty() || !state.in_flight_writes.is_empty() {
                // Coalesce into the single pending slot so final deeper checkpoints
                // and hot-eviction spills are never silently dropped while an earlier
                // write is still in flight. Never let a hot-resident write overwrite
                // a pending hot-eviction spill.
                let replace = match &state.pending_encode {
                    None => true,
                    Some(existing) => !hot_resident || existing.hot_resident,
                };
                if replace {
                    state.pending_encode = Some(job);
                }
                return;
            }
            if let Some(tx) = &state.encode_tx {
                match tx.try_send(job) {
                    Ok(()) => {
                        state.queued_encode.insert(fingerprint);
                        return;
                    }
                    Err(TrySendError::Full(returned)) => {
                        state.pending_encode = Some(returned);
                        return;
                    }
                    Err(TrySendError::Disconnected(_)) => {
                        state.encode_tx = None;
                    }
                }
            }
        }
        // Fallback if background worker thread failed to spawn: synchronous encode.
        let page_count = prefix_tokens.len() / self.page_size;
        let chunk_store = self
            .cold
            .as_ref()
            .and_then(|state| state.chunk_store.clone());
        let Ok(pages) = checkpoint.write_cold_pages(page_count, chunk_store.as_deref()) else {
            return;
        };
        let demand = RestorePoint::disk_demand_of(&record_ns, prefix_tokens.len(), &pages, None);

        let mut hot_depths: HashMap<NamespaceDigest, usize> = HashMap::new();
        for entry in &self.entries {
            if entry.tokens.len() < min_tokens {
                continue;
            }
            let entry_ns = cold_record_namespace(
                &entry.namespace,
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
                    allow_cold_only_eviction: !hot_resident,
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
                    model = qwen4::MODEL_TYPE,
                    "cold tier declined prefix: {err}"
                );
            }
            return;
        }
        self.poll_cold(now_ms);
    }

    fn insert(&mut self, prefix_tokens: Vec<u32>, checkpoint: Arc<C>) -> bool {
        let ns = self.namespace.clone();
        let ns_hash = self.namespace_hash;
        self.insert_in(&ns, ns_hash, prefix_tokens, checkpoint)
    }

    pub(crate) fn insert_in(
        &mut self,
        ns: &Namespace,
        ns_hash: u64,
        prefix_tokens: Vec<u32>,
        checkpoint: Arc<C>,
    ) -> bool {
        let now = Instant::now();
        let (inserted, evicted) = self.insert_hot_only_in(
            ns,
            ns_hash,
            prefix_tokens.clone(),
            Arc::clone(&checkpoint),
            now,
        );
        // Spill any evicted page-aligned entries to cold SSD before persisting
        // the newly inserted hot entry so dormant conversations survive hot eviction.
        for (evicted_ns, evicted_tokens, evicted_ckpt) in evicted {
            self.persist_to_cold_async_in(&evicted_ns, &evicted_tokens, &evicted_ckpt, false);
        }
        // Even if hot RAM declined due to a deeper continuation or tight RAM cap,
        // still allow eligible page-aligned checkpoints to persist to cold SSD.
        self.persist_to_cold_async_in(ns, &prefix_tokens, &checkpoint, inserted);
        inserted
    }

    /// Incrementally evict up to `target_bytes` under `MemoryPressureLevel::Warn`:
    /// 1. Protect up to `max_protected_branches` newest branch heads (leaves with
    ///    no strictly deeper extension in the same namespace).
    /// 2. Evict oldest superseded non-leaf intermediates first, then oldest
    ///    unprotected branch heads until `freed_bytes >= target_bytes`.
    /// 3. Spill every evicted page-aligned entry to Cold Tier via
    ///    `persist_to_cold_async` and return the evicted entries so the caller
    ///    can drop their `Arc` allocations off the main decode thread.
    pub(crate) fn evict_warn_bytes(
        &mut self,
        target_bytes: usize,
        max_protected_branches: usize,
    ) -> Vec<EvictedQwen4PrefixEntry<C>> {
        if self.entries.is_empty() || target_bytes == 0 {
            return Vec::new();
        }
        let len = self.entries.len();
        // Sort indices lexicographically by `(namespace_hash, tokens)`. In
        // sorted order, any strict extension of `entry_i` in the same namespace
        // forces the immediately following distinct entry to also start with
        // `entry_i`, reducing leaf detection from O(n^2 * L) to O(n log n).
        let mut order: Vec<usize> = (0..len).collect();
        order.sort_unstable_by(|&a, &b| {
            self.entries[a]
                .namespace_hash
                .cmp(&self.entries[b].namespace_hash)
                .then_with(|| self.entries[a].tokens.cmp(&self.entries[b].tokens))
        });
        let mut is_leaf = vec![true; len];
        for pos in (0..len.saturating_sub(1)).rev() {
            let i = order[pos];
            let next = order[pos + 1];
            let entry_i = &self.entries[i];
            let entry_next = &self.entries[next];
            if entry_next.namespace_hash != entry_i.namespace_hash {
                continue;
            }
            let cur_len = entry_i.tokens.len();
            let next_len = entry_next.tokens.len();
            if next_len == cur_len && entry_next.tokens == entry_i.tokens {
                is_leaf[i] = is_leaf[next];
            } else if next_len > cur_len
                && (cur_len == 0
                    || (entry_next.tokens[0] == entry_i.tokens[0]
                        && entry_next.tokens[cur_len / 2] == entry_i.tokens[cur_len / 2]
                        && entry_next.tokens[cur_len - 1] == entry_i.tokens[cur_len - 1]))
                && entry_next.tokens.starts_with(&entry_i.tokens)
            {
                is_leaf[i] = false;
            }
        }
        let mut protected = vec![false; len];
        let mut protected_count = 0usize;
        for i in (0..len).rev() {
            if is_leaf[i] && protected_count < max_protected_branches {
                protected[i] = true;
                protected_count += 1;
            }
        }

        // Order eviction candidates: Pass 1 = oldest non-leaf intermediates,
        // Pass 2 = oldest unprotected branch leaves.
        let mut candidate_order: Vec<usize> = Vec::with_capacity(len);
        for (i, &leaf) in is_leaf.iter().enumerate() {
            if !leaf && !protected[i] {
                candidate_order.push(i);
            }
        }
        for (i, &leaf) in is_leaf.iter().enumerate() {
            if leaf && !protected[i] {
                candidate_order.push(i);
            }
        }

        let mut remove_mask = vec![false; len];
        let mut freed_bytes = 0usize;
        for idx in candidate_order {
            if freed_bytes >= target_bytes {
                break;
            }
            let before_live = self.live_bytes;
            let ckpt_clone = Arc::clone(&self.entries[idx].checkpoint);
            self.account_remove(&ckpt_clone);
            freed_bytes = freed_bytes.saturating_add(before_live.saturating_sub(self.live_bytes));
            remove_mask[idx] = true;
        }
        if !remove_mask.iter().any(|&r| r) {
            return Vec::new();
        }
        let mut retained = VecDeque::with_capacity(len);
        let mut evicted_with_ns: Vec<EvictedQwen4PrefixWithNs<C>> = Vec::new();
        for (entry, should_remove) in self.entries.drain(..).zip(remove_mask) {
            if should_remove {
                evicted_with_ns.push((entry.namespace, entry.tokens, entry.checkpoint));
            } else {
                retained.push_back(entry);
            }
        }
        self.entries = retained;
        for (evicted_ns, evicted_tokens, evicted_ckpt) in &evicted_with_ns {
            self.persist_to_cold_async_in(evicted_ns, evicted_tokens, evicted_ckpt, false);
        }
        evicted_with_ns
            .into_iter()
            .map(|(_, tokens, ckpt)| (tokens, ckpt))
            .collect()
    }

    /// Evict 100% of hot entries under `MemoryPressureLevel::Critical`, spilling
    /// page-aligned checkpoints to Cold Tier and returning evicted entries for
    /// off-thread drop.
    pub(crate) fn evict_all_for_critical(&mut self) -> Vec<EvictedQwen4PrefixEntry<C>> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let evicted_with_ns: Vec<EvictedQwen4PrefixWithNs<C>> = self
            .entries
            .drain(..)
            .map(|e| (e.namespace, e.tokens, e.checkpoint))
            .collect();
        self.chunk_refcounts.clear();
        self.live_bytes = 0;
        for (evicted_ns, evicted_tokens, evicted_ckpt) in &evicted_with_ns {
            self.persist_to_cold_async_in(evicted_ns, evicted_tokens, evicted_ckpt, false);
        }
        evicted_with_ns
            .into_iter()
            .map(|(_, tokens, ckpt)| (tokens, ckpt))
            .collect()
    }
}

/// Build a chunk-local `vision_positions` mask for `start..end` from global
/// multimodal visual token indices. Returns `None` when no visual token falls
/// inside `start..end` so pure-text chunks avoid allocating a mask.
fn build_chunk_vision_mask(token_indices: &[usize], start: usize, end: usize) -> Option<Vec<bool>> {
    if end <= start || token_indices.is_empty() {
        return None;
    }
    let mut mask: Option<Vec<bool>> = None;
    for &idx in token_indices {
        if idx >= start && idx < end {
            mask.get_or_insert_with(|| vec![false; end - start])[idx - start] = true;
        }
    }
    mask
}

fn plan_qwen4_checkpoint_depths(
    prompt_tokens: &[u32],
    turn_end_tokens: &[u32],
    cached_tokens: usize,
    page_size: usize,
    cold_tier_enabled: bool,
    lcp_anchor: Option<usize>,
) -> Vec<usize> {
    let prompt_len = prompt_tokens.len();
    if prompt_len < 2 {
        return Vec::new();
    }
    let max_depth = prompt_len - 1;
    if max_depth <= cached_tokens {
        return Vec::new();
    }
    let step = page_size.max(1);
    let min_checkpoint_depth = step.saturating_mul(MIN_QWEN4_CHECKPOINT_PAGES);
    if max_depth < min_checkpoint_depth {
        return Vec::new();
    }
    let aligned = (max_depth / step) * step;
    let base_stride = (PREFILL_COLD_CHUNK_ROWS / step).max(1).saturating_mul(step);
    let valid_lcp_anchor = lcp_anchor.filter(|&a| {
        a > cached_tokens && a < prompt_len && a >= min_checkpoint_depth && a.is_multiple_of(step)
    });

    // Unified resumed multi-turn continuation path (`cached_tokens > 0`):
    // - When `cold_tier_enabled` and `!prompt_len.is_multiple_of(step)`, emit
    //   `aligned` whenever `aligned > cached_tokens && aligned >= min_checkpoint_depth`
    //   so 100% of multi-turn heads are cold-spillable without losing 2,000+
    //   tokens on cold spill. When `prompt_len - aligned <= step`, use `aligned`
    //   as the primary turn-head checkpoint (avoiding a redundant second GPU
    //   capture on the 1..31-token tail pass before S7a zero-split lands).
    // - When cold tier is disabled, emit `aligned` only on 16K stride crossings
    //   so short/medium multi-turn suffixes stay strictly single-pass.
    if cached_tokens > 0 {
        let mut depths = Vec::with_capacity(3);
        let unc = prompt_len.saturating_sub(cached_tokens);
        if unc > QWEN4_COLD_CONTINUATION_STRIDE {
            let min_tail_gap = step.saturating_mul(4).min(base_stride / 2).max(step);
            let mut depth = ((cached_tokens / QWEN4_COLD_CONTINUATION_STRIDE) + 1)
                .saturating_mul(QWEN4_COLD_CONTINUATION_STRIDE);
            while depth < aligned && prompt_len.saturating_sub(depth) >= min_tail_gap {
                if depth >= min_checkpoint_depth && depth > cached_tokens {
                    depths.push(depth);
                }
                match depth.checked_add(QWEN4_COLD_CONTINUATION_STRIDE) {
                    Some(next) => depth = next,
                    None => break,
                }
            }
            if depths.len() > MAX_QWEN4_INTERMEDIATE_CHECKPOINTS {
                let mut capped = Vec::with_capacity(MAX_QWEN4_INTERMEDIATE_CHECKPOINTS);
                capped.push(depths[0]);
                if MAX_QWEN4_INTERMEDIATE_CHECKPOINTS > 1 {
                    let tail_start = depths.len() - (MAX_QWEN4_INTERMEDIATE_CHECKPOINTS - 1);
                    capped.extend_from_slice(&depths[tail_start..]);
                }
                depths = capped;
            }
        }
        if let Some(anchor) = valid_lcp_anchor {
            depths.push(anchor);
        }
        let aligned_eligible = !prompt_len.is_multiple_of(step)
            && aligned > cached_tokens
            && aligned >= min_checkpoint_depth;
        if cold_tier_enabled && aligned_eligible {
            depths.push(aligned);
            if prompt_len.saturating_sub(aligned) > step {
                depths.push(prompt_len);
            }
        } else {
            if aligned_eligible
                && (aligned / QWEN4_COLD_CONTINUATION_STRIDE)
                    > (cached_tokens / QWEN4_COLD_CONTINUATION_STRIDE)
            {
                depths.push(aligned);
            }
            depths.push(prompt_len);
        }
        depths.sort_unstable();
        depths.dedup();
        return depths;
    }

    // Locate a trailing chat turn-end delimiter (`<|im_end|>`) closing the user
    // message before the assistant generation header. Taking the page-aligned
    // depth strictly before `end_idx` (with >= 1 token BPE-merge margin) ensures
    // single-turn tail-appended prompts reuse the cached prefix instead of
    // missing against the assistant header suffix.
    let tail_window_start = max_depth.saturating_sub(step.saturating_mul(2));
    let stable_tail = if !turn_end_tokens.is_empty() && tail_window_start < max_depth {
        prompt_tokens[tail_window_start..max_depth]
            .iter()
            .rposition(|tok| turn_end_tokens.contains(tok))
            .map(|rel| tail_window_start + rel)
            .map(|end_idx| (end_idx.saturating_sub(1) / step) * step)
            .filter(|&d| d >= min_checkpoint_depth && d > cached_tokens && d < aligned)
    } else {
        None
    };

    let tail_floor = stable_tail.unwrap_or(aligned);
    let min_turn_gap = (PREFILL_COLD_CHUNK_ROWS / 2).max(step);
    let min_tail_gap = step.saturating_mul(4).min(base_stride / 2).max(step);

    // Collect earlier turn boundaries and periodic stride checkpoints strictly
    // inside `(cached_tokens, tail_floor)`. Skip synthetic stride checkpoints on
    // short resumed continuations (`<= base_stride`) so multi-turn / AgentX
    // suffixes stay single-pass without extra snapshots.
    let mut intermediates = Vec::new();
    if !turn_end_tokens.is_empty() && tail_floor > cached_tokens {
        let scan_end = tail_floor.min(prompt_len);
        for (idx, tok) in prompt_tokens[..scan_end]
            .iter()
            .enumerate()
            .skip(cached_tokens)
        {
            if turn_end_tokens.contains(tok) {
                let depth = ((idx + 1) / step) * step;
                let prev = intermediates.last().copied().unwrap_or(cached_tokens);
                if depth >= min_checkpoint_depth
                    && depth > cached_tokens
                    && depth < tail_floor
                    && depth.saturating_sub(prev) >= min_turn_gap
                    && tail_floor.saturating_sub(depth) >= min_tail_gap
                {
                    intermediates.push(depth);
                }
            }
        }
    }

    if tail_floor.saturating_sub(cached_tokens) > base_stride {
        let last_boundary = intermediates.last().copied().unwrap_or(cached_tokens);
        let remaining_span = tail_floor.saturating_sub(last_boundary);
        if remaining_span > base_stride {
            let slots_left = MAX_QWEN4_INTERMEDIATE_CHECKPOINTS
                .saturating_sub(intermediates.len())
                .max(1);
            let stride_mult = remaining_span
                .div_ceil(base_stride.saturating_mul(slots_left + 1))
                .max(1);
            let stride = base_stride.saturating_mul(stride_mult);
            let mut depth = ((last_boundary / stride) + 1).saturating_mul(stride);
            while depth < tail_floor && tail_floor.saturating_sub(depth) >= min_tail_gap {
                if depth >= min_checkpoint_depth
                    && depth > last_boundary
                    && intermediates.last() != Some(&depth)
                {
                    intermediates.push(depth);
                }
                match depth.checked_add(stride) {
                    Some(next) => depth = next,
                    None => break,
                }
            }
        }
    }

    let mut depths = if intermediates.len() <= MAX_QWEN4_INTERMEDIATE_CHECKPOINTS {
        intermediates
    } else {
        // Keep the deepest representative per `QWEN4_RECENT_BRANCH_STRIDE` (4K)
        // bucket inside the trailing `QWEN4_COLD_CONTINUATION_STRIDE` (16K)
        // window so shorter retry/compaction branches retain nearby anchors
        // without wasting slots on same-bucket duplicates, while spreading the
        // remaining slots evenly across earlier coarse anchors.
        let recent_start = tail_floor.saturating_sub(QWEN4_COLD_CONTINUATION_STRIDE);
        let mut earlier = Vec::new();
        let mut recent_candidates = Vec::new();
        for &d in &intermediates {
            if d > recent_start {
                recent_candidates.push(d);
            } else {
                earlier.push(d);
            }
        }
        let max_recent = if earlier.is_empty() {
            MAX_QWEN4_INTERMEDIATE_CHECKPOINTS
        } else {
            MAX_QWEN4_INTERMEDIATE_CHECKPOINTS.saturating_sub(1)
        };
        let mut recent_buckets: HashSet<usize> = HashSet::new();
        let mut capped = Vec::with_capacity(MAX_QWEN4_INTERMEDIATE_CHECKPOINTS);
        for &d in recent_candidates.iter().rev() {
            if capped.len() >= max_recent {
                break;
            }
            if recent_buckets.insert(d / QWEN4_RECENT_BRANCH_STRIDE) {
                capped.push(d);
            }
        }
        let coarse_slots = MAX_QWEN4_INTERMEDIATE_CHECKPOINTS
            .saturating_sub(capped.len())
            .min(earlier.len());
        for k in 0..coarse_slots {
            let idx = (k + 1) * earlier.len() / (coarse_slots + 1);
            capped.push(earlier[idx]);
        }
        if capped.len() < MAX_QWEN4_INTERMEDIATE_CHECKPOINTS {
            for &d in intermediates.iter().rev() {
                if capped.len() >= MAX_QWEN4_INTERMEDIATE_CHECKPOINTS {
                    break;
                }
                if !capped.contains(&d) {
                    capped.push(d);
                }
            }
        }
        capped
    };

    if let Some(anchor) = valid_lcp_anchor {
        depths.push(anchor);
    }
    if let Some(stable) = stable_tail {
        // `stable` is already page-aligned (for SSD cold-tier persistence and
        // single-turn tail-append hits), while `prompt_len` covers multi-turn
        // continuations cleanly without a redundant 1-token tail split.
        depths.push(stable);
    } else if aligned > cached_tokens && aligned >= min_checkpoint_depth {
        depths.push(aligned);
    }
    depths.push(prompt_len);
    depths.sort_unstable();
    depths.dedup();
    depths
}

// ---------------------------------------------------------------------------
// Incremental UTF-8 text streamer & stop-string matcher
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
    let mut best = 0usize;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        let max_len = (stop.len() - 1).min(text.len());
        for len in (1..=max_len).rev() {
            if len <= best {
                break;
            }
            if text.is_char_boundary(text.len() - len)
                && stop.is_char_boundary(len)
                && text.ends_with(&stop[..len])
            {
                best = len;
                break;
            }
        }
    }
    best
}

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<(usize, String)> {
    let mut earliest: Option<(usize, String)> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(stop.as_str()) {
            let replace = match &earliest {
                None => true,
                Some((best_pos, _)) => pos < *best_pos,
            };
            if replace {
                earliest = Some((pos, stop.clone()));
            }
        }
    }
    earliest
}

enum StreamPushOutcome {
    Continue(Option<String>),
    Stopped {
        emit: Option<String>,
        matched: String,
    },
}

struct Qwen4TextStreamer {
    pending_bytes: Vec<u8>,
    pending_text: String,
    stops: Vec<String>,
}

impl Qwen4TextStreamer {
    fn new(stops: Vec<String>) -> Self {
        Self {
            pending_bytes: Vec::new(),
            pending_text: String::new(),
            stops,
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) -> StreamPushOutcome {
        if !bytes.is_empty() {
            self.pending_bytes.extend_from_slice(bytes);
            let valid = utf8_valid_prefix_len(&self.pending_bytes);
            if valid > 0 {
                let piece = String::from_utf8_lossy(&self.pending_bytes[..valid]).into_owned();
                self.pending_bytes.drain(..valid);
                self.pending_text.push_str(&piece);
            }
        }
        if let Some((pos, matched)) = find_earliest_stop(&self.pending_text, &self.stops) {
            let emit = if pos > 0 {
                Some(self.pending_text[..pos].to_string())
            } else {
                None
            };
            self.pending_text.clear();
            self.pending_bytes.clear();
            return StreamPushOutcome::Stopped { emit, matched };
        }
        let hold = longest_stop_prefix_hold(&self.pending_text, &self.stops);
        let emit_len = self.pending_text.len().saturating_sub(hold);
        if emit_len > 0 {
            let emit = self.pending_text[..emit_len].to_string();
            self.pending_text.drain(..emit_len);
            StreamPushOutcome::Continue(Some(emit))
        } else {
            StreamPushOutcome::Continue(None)
        }
    }

    fn finish(mut self) -> Option<String> {
        if !self.pending_bytes.is_empty() {
            let tail = String::from_utf8_lossy(&self.pending_bytes).into_owned();
            self.pending_text.push_str(&tail);
        }
        if self.pending_text.is_empty() {
            None
        } else {
            Some(self.pending_text)
        }
    }
}

// ---------------------------------------------------------------------------
// Request validation, reasoning_effort resolution, prompt & visual rendering
// ---------------------------------------------------------------------------

fn validate_qwen4_request(request: &GenerationRequest) -> Result<(), GenerationError> {
    if let Some(effort) = &request.reasoning_effort {
        let lower = effort.trim().to_ascii_lowercase();
        if (QWEN4_EXTRA_EFFORTS.contains(&lower.as_str())
            || REASONING_EFFORTS.contains(&lower.as_str()))
            && !REASONING_EFFORTS.contains(&effort.as_str())
        {
            let mut copy = request.clone();
            copy.reasoning_effort = None;
            copy.validate()?;
            // Validate thinking/effort conflicts immediately.
            let _ = resolve_qwen4_reasoning_effort(request)?;
            return Ok(());
        }
    }
    request.validate()?;
    let _ = resolve_qwen4_reasoning_effort(request)?;
    Ok(())
}

fn parse_wire_qwen4_effort(raw: &str) -> Result<ReasoningEffort, GenerationError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "no_think" => Ok(ReasoningEffort::Off),
        "minimal" | "low" => Ok(ReasoningEffort::Low),
        "medium" => Ok(ReasoningEffort::Medium),
        "high" => Ok(ReasoningEffort::High),
        "xhigh" | "max" => Ok(ReasoningEffort::Xhigh),
        other => Err(invalid(format!(
            "unsupported Qwen4 reasoning_effort '{other}' (expected off, low, medium, high, or xhigh)"
        ))),
    }
}

fn resolve_qwen4_reasoning_effort(
    request: &GenerationRequest,
) -> Result<ReasoningEffort, GenerationError> {
    let parsed_effort = match request.reasoning_effort.as_deref() {
        Some(raw) => Some(parse_wire_qwen4_effort(raw)?),
        None => None,
    };
    resolve_reasoning_effort(request.enable_thinking, parsed_effort)
        .map_err(|err| invalid(err.to_string()))
}

fn request_has_visuals(request: &GenerationRequest) -> bool {
    request
        .messages
        .iter()
        .any(|m| m.content.visuals().next().is_some())
}

struct PreparedQwen4Visual {
    kind: PlaceholderKind,
    plan: VisualPlan,
    patches: Vec<f32>,
    grid: VisionGrid,
    merged_tokens: usize,
}

struct RenderedQwen4Multimodal {
    /// Prompt token indices where visual embeddings replace gathered text embeddings.
    token_indices: Vec<usize>,
    /// Flattened `[token_indices.len() * hidden_size]` FP32 visual embeddings.
    embeddings: Vec<f32>,
    /// 3D `(t, h, w)` MRoPE coordinates for every prompt token.
    positions: Vec<[i32; 3]>,
    /// Scalar delta (`next_decode_pos = seq_len + rope_delta`) from `PositionTable::offset()`.
    rope_delta: i32,
}

struct RenderedQwen4Prompt {
    tokens: Vec<u32>,
    is_chat: bool,
    effort: ReasoningEffort,
    multimodal: Option<RenderedQwen4Multimodal>,
}

/// Zero-allocation 128-bit + length streaming fingerprint over the prompt-rendering
/// fields of a text-only [`GenerationRequest`], used to avoid re-tokenizing 100K
/// prompts twice between [`Qwen4Resident::prefix_affinity`] and `admit_job`.
fn text_prompt_fingerprint(request: &GenerationRequest) -> Option<[u64; 3]> {
    if request_has_visuals(request) {
        return None;
    }
    struct DualHashWriter {
        sip: std::collections::hash_map::DefaultHasher,
        fnv: u64,
        len: u64,
    }
    impl std::io::Write for DualHashWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            use std::hash::Hasher;
            self.sip.write(buf);
            let mut h = self.fnv;
            for &b in buf {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
            self.fnv = h;
            self.len = self.len.wrapping_add(buf.len() as u64);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut w = DualHashWriter {
        sip: std::collections::hash_map::DefaultHasher::new(),
        fnv: 0xCBF2_9CE4_8422_2325,
        len: 0,
    };
    serde_json::to_writer(
        &mut w,
        &(
            &request.prompt,
            request.enable_thinking,
            &request.reasoning_effort,
            &request.messages,
            &request.tools,
        ),
    )
    .ok()?;
    use std::hash::Hasher;
    Some([w.sip.finish(), w.fnv, w.len])
}

fn patch_geometry_for_qwen4(vc: &Qwen4VisionConfig) -> Result<PatchGeometry, GenerationError> {
    let to_u32 = |name: &str, value: usize| -> Result<u32, GenerationError> {
        u32::try_from(value).map_err(|_| invalid(format!("vision {name} ({value}) overflows u32")))
    };
    PatchGeometry::new(
        to_u32("patch_size", vc.patch_size)?,
        to_u32("temporal_patch_size", vc.temporal_patch_size)?,
        to_u32("spatial_merge_size", vc.spatial_merge_size)?,
    )
    .map_err(|err| invalid(format!("invalid Qwen4 patch geometry: {err}")))
}

fn prepare_visual_part(
    vc: &Qwen4VisionConfig,
    geometry: PatchGeometry,
    visual: &crate::request::VisualPart,
) -> Result<PreparedQwen4Visual, GenerationError> {
    if visual.frames.is_empty() {
        return Err(invalid("visual part must contain at least one frame"));
    }
    let mut decoded_frames: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(visual.frames.len());
    for frame in &visual.frames {
        let bytes = match &frame.source {
            VisualSource::Inline(bytes) => bytes.as_slice(),
            VisualSource::Reference(name) => {
                return Err(GenerationError::Unsupported(format!(
                    "unresolved external visual reference '{name}' cannot be fetched by the engine"
                )));
            }
        };
        let decoded =
            decode_to_rgb(bytes).map_err(|err| invalid(format!("cannot decode visual: {err}")))?;
        decoded_frames.push(decoded);
    }

    let (width, height) = (decoded_frames[0].0, decoded_frames[0].1);
    for (idx, (fw, fh, _)) in decoded_frames.iter().enumerate().skip(1) {
        if *fw != width || *fh != height {
            return Err(invalid(format!(
                "frame {idx} dimensions ({fw}x{fh}) disagree with frame 0 ({width}x{height})"
            )));
        }
    }

    let (kind, plan, packed_rgb) = match visual.kind {
        VisualKind::Image => {
            if decoded_frames.len() != 1 {
                return Err(invalid(format!(
                    "image visual part must contain exactly 1 frame, got {}",
                    decoded_frames.len()
                )));
            }
            let plan = VisualPlan::image(geometry, width, height)
                .map_err(|err| invalid(format!("image rejected by vision limits: {err}")))?;
            (PlaceholderKind::Image, plan, decoded_frames.remove(0).2)
        }
        VisualKind::FrameSequence => {
            let timestamps: Vec<f64> = visual.frames.iter().map(|f| f.seconds).collect();
            let plan = VisualPlan::frame_sequence(geometry, width, height, &timestamps)
                .map_err(|err| invalid(format!("video rejected by vision limits: {err}")))?;
            let sampled = plan.sampled();
            let frame_bytes = decoded_frames[0].2.len();
            let mut packed = Vec::with_capacity(frame_bytes.saturating_mul(sampled.len().max(1)));
            for &idx in sampled {
                let frame_idx = (idx as usize).min(decoded_frames.len() - 1);
                packed.extend_from_slice(&decoded_frames[frame_idx].2);
            }
            (PlaceholderKind::Video, plan, packed)
        }
    };

    let patch_tensor = vision::compose(
        &packed_rgb,
        width,
        height,
        vc.in_channels,
        &plan,
        &PROCESSOR_MEAN,
        &PROCESSOR_STD,
    )
    .map_err(|err| invalid(format!("cannot compose visual patches: {err}")))?;

    let grid = VisionGrid::new(
        patch_tensor.grid_t as usize,
        patch_tensor.grid_h as usize,
        patch_tensor.grid_w as usize,
        vc.spatial_merge_size,
    )
    .map_err(|err| invalid(format!("invalid Qwen4 vision grid: {err}")))?;
    let merged_tokens = grid.merged_rows(vc.spatial_merge_size);

    Ok(PreparedQwen4Visual {
        kind,
        plan,
        patches: patch_tensor.data,
        grid,
        merged_tokens,
    })
}

fn lower_qwen4_message(
    message: &Message,
    vision_config: Option<&Qwen4VisionConfig>,
    geometry: Option<PatchGeometry>,
    prepared_visuals: &mut Vec<PreparedQwen4Visual>,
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
        let vc = vision_config.ok_or_else(|| {
            GenerationError::Unsupported(
                "Qwen4 checkpoint does not include a vision tower".to_string(),
            )
        })?;
        let geom = geometry.ok_or_else(|| {
            GenerationError::Unsupported(
                "Qwen4 checkpoint does not include a vision patch geometry".to_string(),
            )
        })?;
        let mut parts = Vec::with_capacity(message.content.parts().len());
        for part in message.content.parts() {
            match part {
                ContentPart::Text(t) => {
                    if !t.as_str().is_empty() {
                        parts.push(Qwen4ContentPart::Text {
                            text: t.as_str().to_string(),
                        });
                    }
                }
                ContentPart::Visual(visual) => {
                    let prepared = prepare_visual_part(vc, geom, visual)?;
                    let placeholder = match prepared.kind {
                        PlaceholderKind::Image => Qwen4ContentPart::Image,
                        PlaceholderKind::Video => Qwen4ContentPart::Video,
                    };
                    prepared_visuals.push(prepared);
                    parts.push(placeholder);
                }
            }
        }
        ChatContent::Parts(parts)
    };

    let tool_calls: Vec<ChatToolCall> = message
        .tool_calls
        .iter()
        .map(|call| ChatToolCall {
            id: Some(call.id.clone()),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
        })
        .collect();

    Ok(ChatMessage {
        role,
        content,
        reasoning_content: message.reasoning_content.clone(),
        tool_calls,
        tool_call_id: message.tool_call_id.clone(),
    })
}

struct ExpandedVisualPrompt {
    tokens: Vec<u32>,
    token_indices: Vec<usize>,
    row_tokens: Vec<RowToken>,
}

fn expand_visual_placeholders(
    tokens: &[u32],
    image_token_id: u32,
    video_token_id: u32,
    prepared: &[PreparedQwen4Visual],
) -> Result<ExpandedVisualPrompt, GenerationError> {
    let mut expanded =
        Vec::with_capacity(tokens.len() + prepared.iter().map(|v| v.merged_tokens).sum::<usize>());
    let mut indices = Vec::new();
    let mut row_tokens = Vec::with_capacity(expanded.capacity());
    let mut visual_cursor = 0usize;

    for &tok in tokens {
        if tok == image_token_id || tok == video_token_id {
            let expected_kind = if tok == image_token_id {
                PlaceholderKind::Image
            } else {
                PlaceholderKind::Video
            };
            let item = prepared.get(visual_cursor).ok_or_else(|| {
                invalid("rendered prompt has more visual placeholders than attached visuals")
            })?;
            if item.kind != expected_kind {
                return Err(invalid(format!(
                    "visual placeholder {visual_cursor} kind mismatch: prompt had {:?}, request had {:?}",
                    expected_kind, item.kind
                )));
            }
            for _ in 0..item.merged_tokens {
                indices.push(expanded.len());
                expanded.push(tok);
                row_tokens.push(RowToken::Placeholder(expected_kind));
            }
            visual_cursor += 1;
        } else {
            expanded.push(tok);
            row_tokens.push(RowToken::Text);
        }
    }

    if visual_cursor != prepared.len() {
        return Err(invalid(format!(
            "rendered prompt consumed only {visual_cursor} of {} attached visuals",
            prepared.len()
        )));
    }

    Ok(ExpandedVisualPrompt {
        tokens: expanded,
        token_indices: indices,
        row_tokens,
    })
}

/// Bounded LRU cache of rendered prompt strings + tokenizations split at
/// `<|im_end|>` special-token boundaries so multi-turn continuations reuse the
/// immutable prefix token slice in O(prefix_bytes) memcpy and only run BPE
/// tokenization on the newly appended turn suffix.
struct CachedQwen4RenderedTokens {
    rendered: String,
    tokens: Vec<u32>,
    im_end_boundaries: Vec<(usize, usize)>,
}

struct Qwen4RenderedPromptTokenCache {
    entries: VecDeque<CachedQwen4RenderedTokens>,
    capacity: usize,
}

fn common_byte_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let min_len = a.len().min(b.len());
    let words = min_len / 8;
    let mut i = 0usize;
    while i < words * 8 {
        if a[i..i + 8] != b[i..i + 8] {
            break;
        }
        i += 8;
    }
    while i < min_len && a[i] == b[i] {
        i += 1;
    }
    i
}

fn collect_im_end_boundaries(
    rendered: &str,
    tokens: &[u32],
    im_end_id: Option<u32>,
) -> Option<Vec<(usize, usize)>> {
    let end_id = im_end_id?;
    let byte_ends: Vec<usize> = rendered
        .match_indices(TOK_IM_END)
        .map(|(pos, _)| pos + TOK_IM_END.len())
        .collect();
    let tok_ends: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter_map(|(idx, &tok)| (tok == end_id).then_some(idx + 1))
        .collect();
    if byte_ends.len() != tok_ends.len() {
        return None;
    }
    Some(byte_ends.into_iter().zip(tok_ends).collect())
}

impl Qwen4RenderedPromptTokenCache {
    fn new(capacity: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    fn insert_front(&mut self, item: CachedQwen4RenderedTokens) {
        if self.capacity == 0 || item.tokens.is_empty() {
            return;
        }
        if self.entries.len() >= self.capacity {
            self.entries.pop_back();
        }
        self.entries.push_front(item);
    }

    fn encode_rendered(
        &mut self,
        tokenizer: &Qwen4Tokenizer,
        im_end_id: Option<u32>,
        rendered: &str,
    ) -> Result<Vec<u32>, GenerationError> {
        let mut exact_hit: Option<usize> = None;
        let mut best_prefix: Option<(usize, usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let common_bytes =
                common_byte_prefix_len(entry.rendered.as_bytes(), rendered.as_bytes());
            if common_bytes == rendered.len() && entry.rendered.len() == rendered.len() {
                exact_hit = Some(idx);
                break;
            }
            let pos = entry
                .im_end_boundaries
                .partition_point(|&(b, _)| b <= common_bytes);
            if pos > 0 {
                let (byte_end, tok_end) = entry.im_end_boundaries[pos - 1];
                if byte_end > 0 && best_prefix.is_none_or(|(_, best_b, _)| byte_end > best_b) {
                    best_prefix = Some((idx, byte_end, tok_end));
                }
            }
        }

        if let Some(idx) = exact_hit {
            if idx > 0 {
                if let Some(hit) = self.entries.remove(idx) {
                    self.entries.push_front(hit);
                }
            }
            return Ok(self.entries[0].tokens.clone());
        }

        if let Some((idx, byte_end, tok_end)) = best_prefix {
            let suffix_str = &rendered[byte_end..];
            let suffix_tokens = if suffix_str.is_empty() {
                Vec::new()
            } else {
                tokenizer
                    .encode(suffix_str)
                    .map_err(|err| invalid(format!("cannot tokenize rendered suffix: {err}")))?
            };
            if let Some(rel_bounds) =
                collect_im_end_boundaries(suffix_str, &suffix_tokens, im_end_id)
            {
                let mut tokens = Vec::with_capacity(tok_end + suffix_tokens.len());
                tokens.extend_from_slice(&self.entries[idx].tokens[..tok_end]);
                tokens.extend_from_slice(&suffix_tokens);
                let keep_count = self.entries[idx]
                    .im_end_boundaries
                    .partition_point(|&(b, _)| b <= byte_end);
                let mut boundaries = Vec::with_capacity(keep_count + rel_bounds.len());
                boundaries.extend_from_slice(&self.entries[idx].im_end_boundaries[..keep_count]);
                for (rb, rt) in rel_bounds {
                    boundaries.push((byte_end + rb, tok_end + rt));
                }
                self.insert_front(CachedQwen4RenderedTokens {
                    rendered: rendered.to_owned(),
                    tokens: tokens.clone(),
                    im_end_boundaries: boundaries,
                });
                return Ok(tokens);
            }
        }

        let tokens = tokenizer
            .encode(rendered)
            .map_err(|err| invalid(format!("cannot tokenize rendered prompt: {err}")))?;
        let im_end_boundaries =
            collect_im_end_boundaries(rendered, &tokens, im_end_id).unwrap_or_default();
        self.insert_front(CachedQwen4RenderedTokens {
            rendered: rendered.to_owned(),
            tokens: tokens.clone(),
            im_end_boundaries,
        });
        Ok(tokens)
    }
}

fn qwen4_render_options(
    request: &GenerationRequest,
    effort: ReasoningEffort,
    tools: Vec<JsonValue>,
) -> RenderOptions {
    RenderOptions {
        add_generation_prompt: true,
        enable_thinking: request.enable_thinking,
        reasoning_effort: Some(effort),
        // Server endpoints already prune `reasoning_content` uniformly before
        // scheduling when callers opt into `preserve_thinking: false` (or
        // Anthropic `clear_thinking_20251015`). Keep template preservation on
        // so multi-turn chats match the model's `preserve_thinking=true`
        // default and avoid injecting empty `<think></think>` history turns.
        preserve_thinking: true,
        tools,
    }
}

#[allow(clippy::too_many_arguments)]
fn render_qwen4_prompt(
    tokenizer: &Qwen4Tokenizer,
    template: &Qwen4ChatTemplate,
    model: Option<&Qwen4Model>,
    config: &Qwen4Config,
    request: &GenerationRequest,
    token_cache: Option<&Mutex<Qwen4RenderedPromptTokenCache>>,
    max_images: usize,
    context: usize,
) -> Result<RenderedQwen4Prompt, GenerationError> {
    let effort = resolve_qwen4_reasoning_effort(request)?;

    if let Some(raw_prompt) = &request.prompt {
        let tokens = if let Some(cache_mtx) = token_cache {
            let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            cache.encode_rendered(tokenizer, tokenizer.id_of(TOK_IM_END), raw_prompt)?
        } else {
            tokenizer
                .encode(raw_prompt)
                .map_err(|err| invalid(format!("cannot tokenize prompt: {err}")))?
        };
        return Ok(RenderedQwen4Prompt {
            tokens,
            is_chat: false,
            effort,
            multimodal: None,
        });
    }

    let vision_cfg = config.vision.as_ref();
    let geometry = match vision_cfg {
        Some(vc) if request_has_visuals(request) => Some(patch_geometry_for_qwen4(vc)?),
        _ => None,
    };
    let mut prepared_visuals = Vec::new();
    let mut lowered = Vec::with_capacity(request.messages.len());
    for message in &request.messages {
        lowered.push(lower_qwen4_message(
            message,
            vision_cfg,
            geometry,
            &mut prepared_visuals,
        )?);
    }

    let tools_json: Vec<JsonValue> = request
        .tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description.clone().unwrap_or_default(),
                    "parameters": tool.parameters.clone().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                }
            })
        })
        .collect();

    let render_opts = qwen4_render_options(request, effort, tools_json);

    let rendered_text = template
        .render(&lowered, &render_opts)
        .map_err(|err| invalid(format!("cannot render Qwen4 chat template: {err}")))?;
    let base_tokens = if let Some(cache_mtx) = token_cache {
        let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
        cache.encode_rendered(tokenizer, tokenizer.id_of(TOK_IM_END), &rendered_text)?
    } else {
        tokenizer
            .encode(&rendered_text)
            .map_err(|err| invalid(format!("cannot tokenize rendered prompt: {err}")))?
    };

    if prepared_visuals.is_empty() {
        return Ok(RenderedQwen4Prompt {
            tokens: base_tokens,
            is_chat: true,
            effort,
            multimodal: None,
        });
    }

    // Enforce request-wide visual limits before invoking the ViT tower.
    let plans: Vec<VisualPlan> = prepared_visuals.iter().map(|v| v.plan.clone()).collect();
    let limits = geometry.map_or_else(RequestLimits::default, |geom| {
        RequestLimits::for_geometry(max_images as u64, context as u64, geom)
    });
    plan_request_with_limits(&plans, limits)
        .map_err(|err| invalid(format!("request visuals refused: {err}")))?;

    let ExpandedVisualPrompt {
        tokens,
        token_indices,
        row_tokens,
    } = expand_visual_placeholders(
        &base_tokens,
        config.image_token_id,
        config.video_token_id,
        &prepared_visuals,
    )?;

    let vc = vision_cfg.ok_or_else(|| {
        GenerationError::Unsupported("Qwen4 checkpoint has no vision_config".to_string())
    })?;
    let spans: Vec<VisionSpan> = prepared_visuals
        .iter()
        .map(|v| VisionSpan {
            kind: v.kind,
            grid: PositionVisionGrid {
                t: v.grid.t as u32,
                h: v.grid.h as u32,
                w: v.grid.w as u32,
            },
        })
        .collect();
    let pos_table = build_position_table_with_max_tokens(
        &row_tokens,
        &spans,
        vc.spatial_merge_size as u32,
        limits.max_merged_tokens,
    )
    .map_err(|err| invalid(format!("cannot build 3D MRoPE position table: {err}")))?;
    let positions: Vec<[i32; 3]> = pos_table
        .positions()
        .iter()
        .map(|&[t, h, w]| [t as i32, h as i32, w as i32])
        .collect();
    let rope_delta = i32::try_from(pos_table.offset())
        .map_err(|_| invalid("MRoPE position offset overflows i32"))?;

    let embeddings = if let Some(m) = model {
        let mut all_patches = Vec::new();
        let mut grids = Vec::with_capacity(prepared_visuals.len());
        for v in &prepared_visuals {
            all_patches.extend_from_slice(&v.patches);
            grids.push(v.grid);
        }
        m.encode_vision_patches(&all_patches, &grids)
            .map_err(map_qwen4_error)?
    } else {
        Vec::new()
    };

    Ok(RenderedQwen4Prompt {
        tokens,
        is_chat: true,
        effort,
        multimodal: Some(RenderedQwen4Multimodal {
            token_indices,
            embeddings,
            positions,
            rope_delta,
        }),
    })
}

// ---------------------------------------------------------------------------
// Qwen4 DFlash2 Speculator
// ---------------------------------------------------------------------------

fn borrow_qwen4_vocabulary(model: &Qwen4Model) -> TargetVocabulary<'_> {
    if model.is_gguf() {
        if let Some(desc) = model.ggml_vocabulary_descriptor() {
            let embed = match desc.embed {
                Qwen4GgmlVocabWeight::Ggml {
                    format,
                    weight,
                    weight_offset_bytes,
                    ..
                } => metal::nn::EmbedWeight::Ggml {
                    format,
                    table: weight,
                    table_offset_bytes: weight_offset_bytes,
                },
                Qwen4GgmlVocabWeight::Bf16 { weight, .. } => {
                    metal::nn::EmbedWeight::Bf16 { table: weight }
                }
                Qwen4GgmlVocabWeight::F32 { weight, .. } => {
                    metal::nn::EmbedWeight::F32 { table: weight }
                }
            };
            let head = match desc.head {
                Qwen4GgmlVocabWeight::Ggml {
                    format,
                    weight,
                    weight_offset_bytes,
                    ..
                } => MetalVocabHead::Ggml {
                    format,
                    weight,
                    weight_offset_bytes,
                },
                Qwen4GgmlVocabWeight::Bf16 { weight, .. } => {
                    MetalVocabHead::Linear(metal::nn::LinearWeight::Bf16 { weight })
                }
                Qwen4GgmlVocabWeight::F32 { weight, .. } => {
                    MetalVocabHead::Linear(metal::nn::LinearWeight::F32 { weight })
                }
            };
            return TargetVocabulary::from_metal(MetalVocabularyRef {
                device: desc.device,
                vocab_size: desc.vocab_size,
                head_vocab_size: desc.head_vocab_size,
                hidden_size: desc.hidden_size,
                embed,
                head,
                linear_scratch: desc.linear_scratch,
            });
        }
    }
    let parts = model.vocabulary_parts();
    let head = match parts.head {
        qwen4::Qwen4VocabHead::Linear(w) => MetalVocabHead::Linear(w),
        qwen4::Qwen4VocabHead::MxuQ4(m) => MetalVocabHead::MxuQ4(m),
    };
    TargetVocabulary::from_metal(MetalVocabularyRef {
        device: parts.device,
        vocab_size: parts.vocab_size,
        head_vocab_size: parts.head_vocab_size,
        hidden_size: parts.hidden_size,
        embed: parts.embed,
        head,
        linear_scratch: parts.linear_scratch,
    })
    .with_direct_q4_slice(parts.is_direct_q4_head)
}

#[derive(Debug, Clone, Copy)]
struct PendingQwen4Commit {
    slot_row_offset: usize,
    rows: usize,
    rotary_base: u64,
}

struct Qwen4SpecLane {
    context: DrafterContext,
    pending_commit: Option<PendingQwen4Commit>,
}

impl Qwen4SpecLane {
    fn synced_len(&self) -> usize {
        (self.context.committed as usize)
            .saturating_add(self.pending_commit.as_ref().map_or(0, |c| c.rows))
    }

    fn reset(&mut self) {
        self.context.committed = 0;
        self.context.has_target_anchor = false;
        self.context.clear_staged();
        self.pending_commit = None;
    }

    fn defer_commit(&mut self, slot_row_offset: usize, rows: usize, rotary_base: u64) {
        if rows == 0 {
            return;
        }
        debug_assert!(
            self.pending_commit.is_none(),
            "Qwen4SpecLane pending_commit must be flushed before deferring another"
        );
        self.pending_commit = Some(PendingQwen4Commit {
            slot_row_offset,
            rows,
            rotary_base,
        });
    }
}

struct PrefillCommitScratch {
    chunk_cap: usize,
    rope_cap_rows: usize,
    capture_buf: metal::nn::Buffer,
    committed_buf: metal::nn::Buffer,
    hidden_buf: metal::nn::Buffer,
    qkv_buf: metal::nn::Buffer,
    x_half_buf: metal::nn::Buffer,
    cos_buf: metal::nn::Buffer,
    sin_buf: metal::nn::Buffer,
}

/// Environment variable that disables speculative `draft_ahead` command-buffer
/// tail continuation (`S6`) when set to `1`/`true`/`yes`/`on`. Enabled by default.
const DISABLE_DRAFT_AHEAD_ENV: &str = "GENIE_DISABLE_DRAFT_AHEAD";

/// Return `true` when `GENIE_DISABLE_DRAFT_AHEAD` is set to a truthy value
/// (`1`/`true`/`yes`/`on`), disabling speculative `draft_ahead`.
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

struct PendingDraftAhead {
    state: DraftAheadState,
    host_kept_counts: Vec<usize>,
    host_next_anchors: Vec<u32>,
}

struct Qwen4Speculator {
    drafter: Drafter,
    scratch: DrafterScratch,
    prefill_commit_scratch: Option<PrefillCommitScratch>,
    batch_scratch: Option<DrafterBatchScratch>,
    batch_max_lanes: usize,
    draft_select_ws: metal::nn::DraftSelectTreeWorkspace,
    qwen_capture: QwenCapturePlan,
    lookup: LookupWindow,
    suffix_lookup_window: usize,
    lookup_acceptance: LookupAcceptance,
    min_proposals: usize,
    max_proposals: usize,
    explicit_max_proposals: Option<usize>,
    confidence_threshold: Option<f32>,
    mask_token_id: u32,
    drafter_label: String,
    drafter_tag: String,
    spec_max_lanes: usize,
    calibration_tracker: CalibrationTracker,
    verify_budget_pair: VerifyBudget,
    verify_budget_wide: VerifyBudget,
    use_calibrated_budget: bool,
    /// Non-blocking `DeferredCommit` for a small single-lane drafter context commit
    /// submitted on the shared serial command queue so CPU encoding of the next
    /// target forward overlaps without a standalone host-sync commit barrier.
    pending_commit_fence: Option<metal::nn::DeferredCommit>,
    /// In-flight `CB2` speculative `draft_ahead` tail continuation (`S6`) carrying
    /// the next cycle's indirect KV commit and 5-layer DFlash2 forward outputs.
    draft_ahead: Option<PendingDraftAhead>,
    #[cfg(test)]
    draft_ahead_override: Option<bool>,
    #[cfg(test)]
    draft_ahead_launch_count: usize,
    #[cfg(test)]
    draft_ahead_continue_count: usize,
    #[cfg(test)]
    draft_ahead_rollback_count: usize,
    #[cfg(test)]
    deferred_commit_count: usize,
    #[cfg(test)]
    single_graph_prefill_commit_count: usize,
}

impl Drop for Qwen4Speculator {
    fn drop(&mut self) {
        if let Some(mut pending) = self.draft_ahead.take() {
            let _ = pending.state.wait_idle();
        }
        if let Some(fence) = self.pending_commit_fence.take() {
            let _ = fence.wait();
        }
    }
}

/// Generate deterministic, vocabulary-spread token IDs for startup verify
/// calibration so MoE routers exercise realistic multi-expert diversity rather
/// than collapsing every row onto one token's expert subset.
fn warmup_diverse_tokens<const N: usize>(vocab_size: usize, seed: usize) -> [u32; N] {
    if vocab_size <= 1 {
        return [0u32; N];
    }
    let usable = vocab_size - 1;
    let stride = (usable / (N.saturating_mul(4).max(1))).max(1);
    let mut out = [1u32; N];
    for (idx, slot) in out.iter_mut().enumerate() {
        let pos = seed
            .saturating_mul(17)
            .saturating_add(idx.saturating_mul(stride).saturating_add(idx));
        *slot = (1 + (pos % usable)) as u32;
    }
    out
}

/// Return `true` when any lane's verify width was clipped below the drafter's
/// full single-block width (`1 + max_draft_proposals`) by its remaining
/// `max_tokens` budget. Terminal budget-clipped rounds (e.g. `W = 2/3` on the
/// final cycle) must not feed `VerifyBudget`'s online `CostLine` EWMA, because
/// a lone clipped tail width injects a transient `var_rows` spike that toggles
/// empirical slope blending on and off across otherwise identical requests.
fn has_budget_clipped_verify_width(
    lane_widths: &[usize],
    remaining_tokens: &[Option<usize>],
    max_draft_proposals: usize,
) -> bool {
    let full_width = 1usize.saturating_add(max_draft_proposals);
    lane_widths
        .iter()
        .zip(remaining_tokens.iter())
        .any(|(&width, &rem)| rem.is_some_and(|r| r < full_width && r <= width))
}

/// Kaplan-Meier conditional survival prior `P(accepted_drafts > pos | accepted_drafts >= pos)`
/// for `1-sync` neural width planning. Tracking conditional hazard (only updating positions
/// actually reached, `pos < probed && accepted_drafts >= pos`) eliminates right-censoring
/// starvation when a lane contracts to a narrow width during a hard stretch and then enters
/// a high-acceptance stretch.
const DEFAULT_SPEC_POS_COND_PRIOR: [f32; 15] = [
    0.76, 0.78, 0.80, 0.81, 0.82, 0.83, 0.84, 0.82, 0.82, 0.82, 0.82, 0.82, 0.82, 0.82, 0.82,
];
const SPEC_POS_PRIOR_WEIGHT: f32 = 2.0;

fn default_spec_pos_accepts() -> [f32; 15] {
    [0.0; 15]
}

fn default_spec_pos_trials() -> [f32; 15] {
    [0.0; 15]
}

fn kaplan_meier_survival(ema_accepts: &[f32; 15], ema_trials: &[f32; 15]) -> [f32; 15] {
    let mut surv = [0.0f32; 15];
    let mut s = 1.0f32;
    for pos in 0..15 {
        let h = ((ema_accepts[pos] + SPEC_POS_PRIOR_WEIGHT * DEFAULT_SPEC_POS_COND_PRIOR[pos])
            / (ema_trials[pos] + SPEC_POS_PRIOR_WEIGHT))
            .clamp(0.05, 0.96);
        s *= h;
        surv[pos] = s;
    }
    surv
}

fn observe_kaplan_meier_round(
    ema_accepts: &mut [f32; 15],
    ema_trials: &mut [f32; 15],
    probed: usize,
    accepted_drafts: usize,
) {
    let probed = probed.min(15);
    let reached = (accepted_drafts.saturating_add(1)).min(probed);
    for pos in 0..reached {
        ema_accepts[pos] = 0.88 * ema_accepts[pos] + if accepted_drafts > pos { 1.0 } else { 0.0 };
        ema_trials[pos] = 0.88 * ema_trials[pos] + 1.0;
    }
    for pos in reached..15 {
        ema_accepts[pos] *= 0.96;
        ema_trials[pos] *= 0.96;
    }
}

impl Qwen4Speculator {
    fn open(
        model: &mut Qwen4Model,
        qwen4_cfg: &Qwen4Config,
        spec_cfg: &SpeculativeConfig,
        context_limit: usize,
        max_concurrency: usize,
    ) -> Result<Self, EngineError> {
        let mut drafter =
            Drafter::open(&spec_cfg.drafter).map_err(|e| EngineError::Model(e.to_string()))?;
        let dcfg = drafter.config().clone();
        let tcfg = &qwen4_cfg.text;
        drafter
            .validate_against_target(tcfg.num_hidden_layers, tcfg.hidden_size, tcfg.vocab_size)
            .map_err(|e| EngineError::Model(e.to_string()))?;

        let planned_drafter = drafter
            .planned_resident_bytes()
            .map_err(|e| EngineError::Model(e.to_string()))?;
        if let Some(budget) = spec_cfg.memory_budget_bytes {
            if planned_drafter > budget {
                return Err(EngineError::Model(format!(
                    "drafter needs {planned_drafter} resident bytes, exceeding configured memory_budget_bytes {budget}"
                )));
            }
        }

        let verify_cap = dcfg
            .verify_rows()
            .saturating_mul(max_concurrency.clamp(1, spec::MAX_VERIFY_LANES));
        let capture_rows = (PREFILL_COLD_CHUNK_ROWS + 2 * crate::engine::GROUP_LIMIT)
            .max(verify_cap)
            .max(128);
        let capture_bytes = (dcfg.target_layer_ids.len() as u64)
            .saturating_mul(capture_rows as u64)
            .saturating_mul(tcfg.hidden_size as u64)
            .saturating_mul(4);

        let qsa_layers = tcfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, Qwen4LayerType::QwenSparseAttention))
            .count() as u64;
        let gdn_layers = tcfg
            .layer_types
            .iter()
            .filter(|t| matches!(t, Qwen4LayerType::LinearAttention))
            .count() as u64;
        let kv_dim = (tcfg.num_key_value_heads * tcfg.head_dim) as u64;
        let kv_row_per_tok = if model.kv_format() == metal::kv_pool::KvFormat::Int8 {
            kv_dim * 2 + 2 * (kv_dim / 32) * 2
        } else {
            (tcfg.num_key_value_heads as u64)
                .saturating_mul(model.kv_format().bytes_per_token_per_head(tcfg.head_dim) as u64)
        };
        let qsa_kv_bytes = qsa_layers
            .saturating_mul(context_limit as u64)
            .saturating_mul(kv_row_per_tok);
        let rec_elems = (tcfg.linear_num_value_heads
            * tcfg.linear_key_head_dim
            * tcfg.linear_value_head_dim) as u64;
        let conv_elems =
            (tcfg.gdn_conv_dim() * tcfg.linear_conv_kernel_dim.saturating_sub(1)) as u64;
        let gdn_state_bytes = gdn_layers.saturating_mul((rec_elems + conv_elems) * 4);
        let gate_bytes = GateBytes {
            drafter: (planned_drafter as u64).saturating_add(capture_bytes),
            // Strictly exclude offloaded mmap PLE tables (`ple_disk_bytes`) from GPU gate,
            // while using live streamed pool + workspace + scratch GPU bytes (`gpu_total()`).
            target: model.resident_bytes().gpu_total(),
            kv_cache: qsa_kv_bytes.saturating_add(gdn_state_bytes),
        };
        let dev_report = DeviceReport {
            max_working_set_bytes: model.device().recommended_max_working_set_bytes(),
        };
        let forced = spec::gate::forced_by_environment();
        let decision = MemoryGate::new().evaluate(&gate_bytes, &dev_report, forced);
        if !decision.admitted {
            return Err(EngineError::Device(format!(
                "speculative drafter needs {} bytes (including {} bytes headroom) vs {} bytes recommended working set",
                decision.required, decision.headroom_bytes, decision.available
            )));
        }

        let qwen_geom = QwenCaptureGeometry::checked(
            &dcfg.target_layer_ids,
            capture_rows,
            tcfg.hidden_size,
            tcfg.num_hidden_layers,
        )
        .map_err(|e| EngineError::Model(e.to_string()))?;
        let qwen_capture = QwenCapturePlan::allocate(model.device(), qwen_geom)
            .map_err(|e| EngineError::Device(e.to_string()))?;
        let mut shared_slots = Vec::with_capacity(qwen_capture.slots().len());
        for slot in qwen_capture.slots() {
            shared_slots.push(
                model
                    .device()
                    .buffer_view(slot, 0, slot.len())
                    .map_err(|e| EngineError::Device(e.to_string()))?,
            );
        }
        model
            .configure_external_capture_slots(&dcfg.target_layer_ids, capture_rows, shared_slots)
            .map_err(|e| EngineError::Device(e.to_string()))?;

        drafter
            .upload(model.device())
            .map_err(|e| EngineError::Device(e.to_string()))?;
        let scratch = drafter
            .new_scratch(model.device())
            .map_err(|e| EngineError::Device(e.to_string()))?;

        let max_prop_cap = dcfg.max_proposals().max(1);
        let max_proposals = spec_cfg
            .max_proposals
            .map_or(max_prop_cap, |m| m.min(max_prop_cap));
        let min_proposals = if max_proposals == 0 {
            1
        } else {
            spec_cfg.min_proposals.clamp(1, max_proposals)
        };
        let lookup = LookupWindow::new(spec_cfg.lookup.window, max_proposals.max(1));
        let drafter_label = if dcfg.quant.is_unquantized() {
            "dflash2-bf16".to_string()
        } else {
            "dflash2-fp8".to_string()
        };
        let ids_str = dcfg
            .target_layer_ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let drafter_tag = format!(
            "{drafter_label}:L{}:B{}:W{}:C{}:T[{ids_str}]",
            dcfg.num_hidden_layers,
            dcfg.block_size,
            dcfg.sliding_window,
            u8::from(dcfg.is_causal),
        );
        let spec_max_lanes = spec_max_lanes_with_default(DEFAULT_SPEC_MAX_LANES);
        let use_calibrated_budget = tcfg.num_experts >= 128
            && spec_cfg.max_proposals.is_none()
            && spec_cfg.confidence_threshold.is_none();
        let w4a8_prefill = model.activation_format().uses_w4a8_prefill();
        let has_tensor = model.device().supports_tensor_matmul();
        let regime_pair = if tcfg.num_experts >= 256 {
            if has_tensor {
                VerifyCostRegime::moe_256_top8_tensor(w4a8_prefill)
            } else {
                VerifyCostRegime::moe_256_top8(w4a8_prefill)
            }
        } else if tcfg.num_experts >= 128 {
            VerifyCostRegime::looped_moe_128_top8_tensor(w4a8_prefill)
        } else {
            VerifyCostRegime::default()
        };
        let regime_wide = if tcfg.num_experts >= 256 {
            if has_tensor {
                VerifyCostRegime::moe_256_top8_tensor(w4a8_prefill)
            } else {
                VerifyCostRegime::moe_256_top8(w4a8_prefill)
            }
        } else if tcfg.num_experts >= 128 {
            VerifyCostRegime::SparseMoe {
                num_experts: tcfg.num_experts,
                top_k: tcfg.num_experts_per_tok,
                moe_weight_share: 0.36,
                register_gemv_cap: 1,
                indirect_gemv_cap: 1,
                w4a8_cutoff: if w4a8_prefill { Some(128) } else { None },
            }
        } else {
            VerifyCostRegime::default()
        };
        let max_lanes_clamped = max_concurrency.clamp(1, spec::MAX_VERIFY_LANES);
        let verify_budget_pair = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: max_lanes_clamped,
            max_lane_proposals: max_proposals.max(metal::nn::DRAFT_SELECT_MAX_NODES),
            max_total_rows: 63,
            draft_overhead_ratio: 0.12,
            min_node_probability: 0.03,
            regime: regime_pair,
        });
        let verify_budget_wide = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: max_lanes_clamped,
            max_lane_proposals: max_proposals.max(metal::nn::DRAFT_SELECT_MAX_NODES),
            max_total_rows: 63,
            draft_overhead_ratio: 0.19,
            min_node_probability: 0.05,
            regime: regime_wide,
        });

        let batch_max_lanes = max_lanes_clamped.max(2);
        let batch_scratch = Some(
            drafter
                .new_batch_scratch(model.device(), batch_max_lanes)
                .map_err(|e| EngineError::Device(e.to_string()))?,
        );
        let draft_select_ws =
            metal::nn::DraftSelectTreeWorkspace::new(model.device(), max_lanes_clamped.max(1))
                .map_err(|e| EngineError::Device(e.to_string()))?;

        Ok(Self {
            drafter,
            scratch,
            prefill_commit_scratch: None,
            batch_scratch,
            batch_max_lanes,
            draft_select_ws,
            qwen_capture,
            lookup,
            suffix_lookup_window: spec_cfg.suffix_lookup_window(),
            lookup_acceptance: LookupAcceptance::new(),
            min_proposals,
            max_proposals,
            explicit_max_proposals: spec_cfg.max_proposals,
            confidence_threshold: spec_cfg.confidence_threshold,
            mask_token_id: dcfg.mask_token_id,
            drafter_label,
            drafter_tag,
            spec_max_lanes,
            calibration_tracker: CalibrationTracker::new(),
            verify_budget_pair,
            verify_budget_wide,
            use_calibrated_budget,
            pending_commit_fence: None,
            draft_ahead: None,
            #[cfg(test)]
            draft_ahead_override: None,
            #[cfg(test)]
            draft_ahead_launch_count: 0,
            #[cfg(test)]
            draft_ahead_continue_count: 0,
            #[cfg(test)]
            draft_ahead_rollback_count: 0,
            #[cfg(test)]
            deferred_commit_count: 0,
            #[cfg(test)]
            single_graph_prefill_commit_count: 0,
        })
    }

    /// Maximum total drafted tokens allowed when suffix lookup extends a linear
    /// chain (`W = 1 + cap <= 16` matches `Qwen4Model` Fast Path S deferred GDN).
    fn lane_lookup_cap(&self, active_lanes: usize, num_experts: usize) -> usize {
        if let Some(explicit) = self.explicit_max_proposals {
            return explicit.min(15);
        }
        if active_lanes <= 2 && num_experts >= 128 {
            15
        } else {
            self.lane_proposal_cap(active_lanes, num_experts)
        }
    }

    fn query_lookup_index(
        lookup_index: &LookupIndex,
        anchor: u32,
        cap: usize,
    ) -> Option<spec::lookup::SuffixMatch> {
        if cap == 0 || lookup_index.len() < spec::MIN_SUFFIX_MATCH_TOKENS {
            return None;
        }
        let anchor_is_last = lookup_index.tokens().last() == Some(&anchor);
        let mut m = if anchor_is_last {
            lookup_index.longest_suffix_match(cap)?
        } else {
            lookup_index.longest_suffix_match_with_anchor(anchor, cap)?
        };
        // Periodic continuation: when the match is self-overlapping (`from + period == total`)
        // and at least 3 full periods have been observed (`match_tokens >= 2 * period`, or
        // `match_tokens >= 4` for `period <= 2`), extend the proven periodic cycle up to `cap`
        // so short-period loops unlock `W <= 16` without misfiring on 2-repeat tables/lists.
        let total = if anchor_is_last {
            lookup_index.len()
        } else {
            lookup_index.len().saturating_add(1)
        };
        let period = total.saturating_sub(m.source_end.saturating_add(1));
        let proven_periodic =
            m.match_tokens >= period.saturating_mul(2) || (period <= 2 && m.match_tokens >= 4);
        if period > 0 && period == m.proposals.len() && m.proposals.len() < cap && proven_periodic {
            let mut ext = Vec::with_capacity(cap);
            for k in 0..cap {
                ext.push(m.proposals[k % period]);
            }
            m.proposals = ext;
        }
        Some(m)
    }

    /// Refine a greedy draft proposal chain with a verified suffix-lookup match,
    /// extending past DFlash2's `block_size - 1` up to `lookup_cap` (`<= 15`) on
    /// strong repeats while returning lookup metadata for post-verify feedback.
    fn apply_greedy_suffix_lookup(
        &self,
        mut props: Vec<u32>,
        mut step_logits: Vec<Option<f32>>,
        suffix: Option<&spec::lookup::SuffixMatch>,
        lookup_cap: usize,
    ) -> (Vec<u32>, Vec<Option<f32>>, Option<Qwen4LookupFeedback>) {
        let Some(m) = suffix else {
            return (props, step_logits, None);
        };
        if m.proposals.is_empty() || !self.lookup_acceptance.allows_lookup(false, m.match_tokens) {
            return (props, step_logits, None);
        }
        let max_len = m.proposals.len().min(lookup_cap);
        if max_len == 0 {
            return (props, step_logits, None);
        }
        let pos0_matches = props.first().copied() == Some(m.proposals[0]);
        let strong_override = m.match_tokens >= 6
            && self
                .lookup_acceptance
                .allows_wide_extension(false, m.match_tokens);
        if !pos0_matches && !strong_override {
            return (props, step_logits, None);
        }
        let mut agreements = Vec::with_capacity(max_len);
        for (i, &ltok) in m.proposals[..max_len].iter().enumerate() {
            let agr = if i < props.len() {
                if props[i] == ltok {
                    LookupAgreement::Top
                } else {
                    LookupAgreement::Absent
                }
            } else {
                LookupAgreement::Unknown
            };
            agreements.push(agr);
        }
        let can_extend_wide = m.match_tokens >= 4
            && self
                .lookup_acceptance
                .allows_wide_extension(false, m.match_tokens);
        let use_len = if can_extend_wide {
            max_len
        } else {
            max_len.min(props.len().max(self.max_proposals))
        };
        if pos0_matches || strong_override {
            // Keep lookup prefix where it agrees (or overrides on strong >=6-token match).
            let mut merged = Vec::with_capacity(use_len);
            let mut merged_logits = Vec::with_capacity(use_len);
            for (i, &ltok) in m.proposals[..use_len].iter().enumerate() {
                if i < props.len() && props[i] == ltok {
                    merged.push(ltok);
                    merged_logits.push(step_logits.get(i).copied().flatten());
                } else if strong_override || (i >= props.len() && can_extend_wide) {
                    merged.push(ltok);
                    merged_logits.push(None);
                } else {
                    // Diverged inside DFlash2 window on a medium match: keep remaining DFlash2 tokens.
                    for (j, &prop) in props.iter().enumerate().skip(i) {
                        merged.push(prop);
                        merged_logits.push(step_logits.get(j).copied().flatten());
                    }
                    break;
                }
            }
            props = merged;
            step_logits = merged_logits;
        }
        let fb = Qwen4LookupFeedback {
            is_stochastic: false,
            match_tokens: m.match_tokens,
            proposals: m.proposals[..max_len].to_vec(),
            agreements,
        };
        (props, step_logits, Some(fb))
    }

    /// Refine a stochastically sampled draft chain (`T > 0`) with:
    /// 1. Lossless suffix-lookup point-mass proposals (`q = delta(ltok)`) where
    ///    corroborated by DFlash2 or strong `>= 6`-token repeats, extending up to
    ///    `lookup_cap` (`<= 15`, `W <= 16`) on high-confidence verbatim matches.
    /// 2. Full single-block `k = 7` (`W = 8`, still 1 M16 tile at `c <= 2`) when
    ///    no suffix extension applies so `T = 0.6` never leaves acceptance on the table.
    fn apply_sampled_suffix_lookup_and_budget(
        &self,
        mut chain: dflash2::SampledDraftChain,
        suffix: Option<&spec::lookup::SuffixMatch>,
        lookup_cap: usize,
        active_lanes: usize,
        remaining_tokens: Option<usize>,
    ) -> (dflash2::SampledDraftChain, Option<Qwen4LookupFeedback>) {
        let rem_cap = remaining_tokens.map_or(lookup_cap, |r| r.saturating_sub(1).min(lookup_cap));
        let eff_cap = lookup_cap.min(rem_cap);
        if eff_cap == 0 {
            chain.steps.clear();
            return (chain, None);
        }

        let mut lookup_fb = None;
        let mut used_lookup_chain = false;

        if let Some(m) = suffix {
            let max_len = m.proposals.len().min(eff_cap);
            if max_len > 0 && self.lookup_acceptance.allows_lookup(true, m.match_tokens) {
                let dflash_len = chain.steps.len();
                let mut agreements = Vec::with_capacity(max_len);
                let mut dflash_probs = Vec::with_capacity(max_len);
                for (i, &ltok) in m.proposals[..max_len].iter().enumerate() {
                    if i < dflash_len {
                        let st = &chain.steps[i];
                        let pos = st.cand_ids.iter().position(|&t| t == ltok);
                        let p = pos
                            .and_then(|idx| st.cand_probs.get(idx).copied())
                            .unwrap_or(0.0);
                        let agr = if st.token == ltok {
                            LookupAgreement::Top
                        } else if pos.is_some() {
                            LookupAgreement::Candidate
                        } else {
                            LookupAgreement::Absent
                        };
                        agreements.push(agr);
                        dflash_probs.push(p);
                    } else {
                        agreements.push(LookupAgreement::Unknown);
                        dflash_probs.push(0.0);
                    }
                }

                let can_wide = m.match_tokens >= 4
                    && self
                        .lookup_acceptance
                        .allows_wide_extension(true, m.match_tokens);
                // On strong `>= 4`-token verbatim repeats corroborated by DFlash2 at
                // step 0 (`q_dflash[0] >= 0.25` for 4-5 token matches, `>= 0.18` for
                // >= 6 token matches, or `>= 0.08` for >= 10 token matches), extend
                // the exact lossless point-mass chain up to `eff_cap` (`W <= 16`).
                // Always require DFlash2 corroboration so stale suffix hits never push
                // `total_rows > 16` into the `m32` cliff.
                let step0_prob = dflash_probs.first().copied().unwrap_or(0.0);
                let wide_step0_ok = can_wide
                    && ((m.match_tokens >= 10 && step0_prob >= 0.08)
                        || (m.match_tokens >= 6 && step0_prob >= 0.18)
                        || step0_prob >= 0.25);
                let short_step0_ok = !can_wide && step0_prob >= 0.25;

                if wide_step0_ok {
                    let new_steps: Vec<dflash2::SampledDraftStep> = m.proposals[..max_len]
                        .iter()
                        .map(|&ltok| dflash2::SampledDraftStep {
                            token: ltok,
                            draft_prob: 1.0,
                            cand_ids: vec![ltok],
                            cand_probs: vec![1.0],
                        })
                        .collect();
                    if !new_steps.is_empty() {
                        chain.steps = new_steps;
                        used_lookup_chain = true;
                    }
                } else if short_step0_ok {
                    let short_cap = max_len.min(dflash_len).min(eff_cap);
                    let mut new_steps = Vec::with_capacity(dflash_len.min(eff_cap));
                    for (i, &ltok) in m.proposals[..short_cap].iter().enumerate() {
                        if dflash_probs[i] >= 0.15 {
                            new_steps.push(dflash2::SampledDraftStep {
                                token: ltok,
                                draft_prob: 1.0,
                                cand_ids: vec![ltok],
                                cand_probs: vec![1.0],
                            });
                        } else {
                            new_steps.extend(chain.steps.drain(i..));
                            break;
                        }
                    }
                    if !new_steps.is_empty() {
                        new_steps.truncate(eff_cap);
                        chain.steps = new_steps;
                        used_lookup_chain = true;
                    }
                }

                lookup_fb = Some(Qwen4LookupFeedback {
                    is_stochastic: true,
                    match_tokens: m.match_tokens,
                    proposals: m.proposals[..max_len].to_vec(),
                    agreements,
                });
            }
        }

        if !used_lookup_chain {
            // Dynamic pre-draw cost-aware chain length for 256-expert top-8 sparse MoE:
            // at `c >= 2`, allow uncertain rounds to contract to `k = 3` (`W = 4`, keeping
            // active MoE expert count low like Splash `--verify-rows auto`), while extending
            // smoothly to `k = 4..=7` (`W = 5..=8`) whenever the pre-draw `top1` product
            // stays above the marginal MoE row cost threshold (`0.10` at `c = 1`, `0.20` at
            // `c >= 2`). Depends strictly on pre-draw `cand_probs` (never the realized draw),
            // preserving 100% exact lossless stochastic rejection sampling.
            let max_k = chain.steps.len().min(eff_cap);
            let floor_k = if active_lanes <= 1 { 4usize } else { 3usize };
            let single_wave_k = floor_k.min(max_k).max(self.min_proposals.min(max_k));
            let cutoff = if active_lanes <= 1 { 0.10 } else { 0.20 };
            let mut keep = single_wave_k;
            let mut cum = 1.0f32;
            for (idx, st) in chain.steps.iter().enumerate().take(max_k) {
                let top1 = st
                    .cand_probs
                    .first()
                    .copied()
                    .unwrap_or(st.draft_prob)
                    .clamp(0.0, 1.0);
                cum *= top1;
                if idx >= single_wave_k {
                    if cum < cutoff {
                        break;
                    }
                    keep = idx + 1;
                }
            }
            chain.steps.truncate(keep);
        }

        (chain, lookup_fb)
    }

    /// Per-lane proposal cap calibrated for sparse 256-expert MoE verify fan-out:
    /// bounds `active_lanes * (1 + cap) <= 63` so `c = 1..=8` multi-lane verify
    /// stays on `only_m16` (`SK4_M16` + indexed `x_pre_half`, zero gather) TensorOps
    /// GEMM (`c = 1..=7` -> `7`, `c = 8` -> `6`).
    fn lane_proposal_cap(&self, active_lanes: usize, num_experts: usize) -> usize {
        if self.explicit_max_proposals.is_some() || num_experts < 128 || active_lanes <= 1 {
            self.max_proposals
        } else if active_lanes <= 8 {
            let max_rows_per_lane = (63 / active_lanes).max(2);
            self.max_proposals.min(max_rows_per_lane - 1)
        } else {
            0
        }
    }

    fn ensure_capture_rows(
        &mut self,
        model: &mut Qwen4Model,
        min_rows: usize,
    ) -> Result<(), GenerationError> {
        let cur_rows = self.qwen_capture.rows();
        if min_rows <= cur_rows {
            return Ok(());
        }
        let next_rows = min_rows.max(cur_rows + 1).div_ceil(128) * 128;
        let geom = QwenCaptureGeometry::checked(
            self.qwen_capture.layers(),
            next_rows,
            self.qwen_capture.width(),
            model.text_config().num_hidden_layers,
        )
        .map_err(|e| GenerationError::Device(e.to_string()))?;
        let new_plan = QwenCapturePlan::allocate(model.device(), geom)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        let mut shared_slots = Vec::with_capacity(new_plan.slots().len());
        for slot in new_plan.slots() {
            shared_slots.push(
                model
                    .device()
                    .buffer_view(slot, 0, slot.len())
                    .map_err(|e| GenerationError::Device(e.to_string()))?,
            );
        }
        model
            .configure_external_capture_slots(new_plan.layers(), next_rows, shared_slots)
            .map_err(map_qwen4_error)?;
        self.qwen_capture = new_plan;
        Ok(())
    }

    fn new_lane(&self, device: &metal::nn::Device) -> Result<Qwen4SpecLane, GenerationError> {
        let context = self
            .drafter
            .new_context(device)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        Ok(Qwen4SpecLane {
            context,
            pending_commit: None,
        })
    }

    fn ensure_batch_scratch(
        &mut self,
        device: &metal::nn::Device,
        needed_lanes: usize,
    ) -> Result<&mut DrafterBatchScratch, GenerationError> {
        let needed = needed_lanes.max(2);
        if let Some(bs) = &mut self.batch_scratch {
            bs.ensure_lanes(
                device,
                &self.drafter.geometry(),
                self.drafter.selector_geometry(),
                needed,
            )
            .map_err(|e| GenerationError::Device(e.to_string()))?;
            self.batch_max_lanes = self.batch_max_lanes.max(needed);
        } else {
            let bs = self
                .drafter
                .new_batch_scratch(device, needed)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            self.batch_scratch = Some(bs);
            self.batch_max_lanes = needed;
        }
        Ok(self.batch_scratch.as_mut().expect("allocated above"))
    }

    fn ensure_draft_select_ws(
        &mut self,
        device: &metal::nn::Device,
        needed_lanes: usize,
    ) -> Result<&mut metal::nn::DraftSelectTreeWorkspace, GenerationError> {
        let needed = needed_lanes.max(1);
        if self.draft_select_ws.max_lanes < needed {
            self.draft_select_ws = metal::nn::DraftSelectTreeWorkspace::new(device, needed)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
        }
        Ok(&mut self.draft_select_ws)
    }

    /// Plan pre-draft verification widths (`W_i = 1 + k_i`, `2..=16`) for a
    /// `1-sync` round using `VerifyBudget` (`VerifyCostRegime::moe_256_top8_tensor`)
    /// with active per-lane KV lengths (`lane_kv_tokens`) across greedy and
    /// stochastic lanes.
    ///
    /// When `use_tree && lane_count <= 2`, unlocks `W = 9..=16` branched neural
    /// trees inside the hardware `M16`/`M32` tiles (except greedy `c = 1` on
    /// `num_experts >= 256` sparse MoE, which stays capped at `base_k` (`W <= 8`)
    /// unless a corroborated suffix lookup unlocks `depth > base_k`) and returns
    /// both the planned CB1 slot widths and the full un-pruned GPU selector
    /// horizons (`draft_max_nodes`).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn plan_1sync_widths(
        &mut self,
        lane_caps: &[usize],
        lane_lookup_caps: &[usize],
        neural_survivals: &[[f32; 15]],
        lane_tree_estimates: &[Option<[f32; 15]>],
        use_tree: bool,
        num_experts: usize,
        is_stochastic: &[bool],
        remaining_tokens: &[Option<usize>],
        lane_kv_tokens: &[usize],
        suffix_matches: &[Option<spec::lookup::SuffixMatch>],
        lane_lookup_acceptances: &[&LookupAcceptance],
    ) -> Option<(Vec<usize>, Vec<bool>, Vec<bool>, Vec<usize>)> {
        let lane_count = lane_caps.len();
        let block_size = self.drafter.config().block_size;
        let max_draft_k = block_size
            .saturating_sub(1)
            .min(metal::nn::DRAFT_SELECT_MAX_NODES);
        if lane_count == 0 || max_draft_k == 0 {
            return None;
        }
        let allow_branched_tree16 =
            use_tree && lane_count <= 2 && self.explicit_max_proposals.is_none();

        let mut base_caps = Vec::with_capacity(lane_count);
        let mut max_ks = Vec::with_capacity(lane_count);
        let mut can_wides = Vec::with_capacity(lane_count);
        let mut offers = Vec::with_capacity(lane_count);
        let mut ests_per_lane: Vec<Vec<f32>> = Vec::with_capacity(lane_count);

        for i in 0..lane_count {
            let base_k = lane_caps[i].min(self.max_proposals).min(max_draft_k);
            // On 256+ expert sparse MoE at `c = 1` greedy, expanding `W = 8 -> 9..=16`
            // crosses the `_r8 -> _m16` tile boundary and roughly doubles unique routed
            // experts without extending neural depth past `block_size - 1`. Cap neural
            // width to `base_k` (`W <= 8`) unless corroborated suffix lookup (`wide_ok`,
            // `lookup_len > base_k`) unlocks deeper verification.
            let lane_allow_branched_tree16 = allow_branched_tree16
                && !(lane_count == 1 && !is_stochastic[i] && num_experts >= 256);
            let neural_max_k = if lane_allow_branched_tree16 {
                lane_lookup_caps[i]
                    .min(metal::nn::DRAFT_SELECT_MAX_NODES)
                    .max(base_k)
            } else {
                base_k
            };
            let mut can_wide = false;
            let mut max_k = neural_max_k;
            let mut offer = false;
            let mut lookup_len = 0usize;
            let mut lookup_match_tokens = 0usize;
            let lane_acc = lane_lookup_acceptances[i];
            if let Some(m) = suffix_matches[i].as_ref() {
                if m.match_tokens >= spec::MIN_SUFFIX_MATCH_TOKENS
                    && !m.proposals.is_empty()
                    && lane_acc.allows_lookup(is_stochastic[i], m.match_tokens)
                {
                    offer = true;
                    lookup_len = m.proposals.len();
                    lookup_match_tokens = m.match_tokens;
                    let wide_ok = (m.match_tokens >= 8
                        || (m.match_tokens >= 6
                            && lane_acc.allows_wide_extension(is_stochastic[i], m.match_tokens)))
                        && lane_lookup_caps[i] > base_k
                        && lookup_len > base_k;
                    if wide_ok {
                        can_wide = true;
                        max_k = lane_lookup_caps[i]
                            .min(lookup_len)
                            .min(metal::nn::DRAFT_SELECT_MAX_NODES)
                            .max(neural_max_k);
                    }
                }
            }
            if max_k == 0 {
                return None;
            }
            base_caps.push(base_k);
            max_ks.push(max_k);
            can_wides.push(can_wide);
            offers.push(offer);

            // Calibrated per-node acceptance estimates:
            // - For branched neural trees (`use_tree && lane_count <= 2`), prefer the
            //   lane's full un-pruned 15-node calibrated tree estimates emitted by the
            //   GPU selector on the previous cycle (zero right-censoring), falling back
            //   to Kaplan-Meier chain survival on cycle 0.
            // - Blend with corroborated suffix-lookup survival when a repeat match exists.
            let r_lookup = if lookup_match_tokens >= 10 {
                0.96f32
            } else if lookup_match_tokens >= 6 {
                0.92f32
            } else {
                0.85f32
            };
            let lookup_prior_weight = if lookup_match_tokens >= 10 {
                0.94f32
            } else if lookup_match_tokens >= 6 {
                0.85f32
            } else {
                0.72f32
            };
            let mut ests = Vec::with_capacity(max_k);
            let mut p_lookup = lookup_prior_weight;
            for step in 0..max_k {
                let neural_est = if use_tree && step < neural_max_k {
                    if let Some(tree_est) = lane_tree_estimates[i] {
                        tree_est.get(step).copied().unwrap_or(0.0)
                    } else if step < base_k {
                        neural_survivals[i].get(step).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    }
                } else if step < base_k {
                    neural_survivals[i].get(step).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                let lookup_est = if offer && step < lookup_len {
                    p_lookup *= r_lookup;
                    p_lookup
                } else {
                    0.0
                };
                ests.push(neural_est.max(lookup_est));
            }
            ests_per_lane.push(ests);
        }

        if !self.use_calibrated_budget {
            let widths = max_ks.iter().map(|&k| 1 + k).collect();
            return Some((widths, can_wides, offers, max_ks));
        }

        let inputs: Vec<LaneVerifyInput<'_>> = (0..lane_count)
            .map(|i| LaneVerifyInput {
                estimates: &ests_per_lane[i],
                max_proposals: max_ks[i],
                remaining_tokens: remaining_tokens[i],
            })
            .collect();
        let plan = if lane_count <= 4 {
            self.verify_budget_pair
                .allocate_with_contexts(&inputs, lane_count, lane_kv_tokens)
        } else {
            self.verify_budget_wide
                .allocate_with_contexts(&inputs, lane_count, lane_kv_tokens)
        };

        let mut widths = Vec::with_capacity(lane_count);
        let mut allow_wide_flags = Vec::with_capacity(lane_count);
        for i in 0..lane_count {
            let floor_k = self.min_proposals.min(base_caps[i]).max(1);
            let planned_k = plan
                .proposals_per_lane
                .get(i)
                .copied()
                .unwrap_or(floor_k)
                .clamp(floor_k, max_ks[i]);
            widths.push(1 + planned_k);
            allow_wide_flags.push(can_wides[i] && planned_k > base_caps[i]);
        }
        Some((widths, allow_wide_flags, offers, max_ks))
    }

    /// Extract online greedy (`T = 0`) tree [`CalibrationLabel`]s directly from
    /// UMA-resident selector buffers (`select_ids`, `select_unary`, `select_pairs`)
    /// along the accepted path with zero extra GPU syncs.
    #[allow(clippy::too_many_arguments)]
    fn collect_1sync_greedy_calibration_labels(
        tree: &DraftTree,
        accepted_rows: &[usize],
        emitted: &[u32],
        ids_raw: &[u8],
        unary_raw: &[u8],
        pairs_raw: &[u8],
        ids_lane_byte_off: usize,
        unary_lane_byte_off: usize,
        pairs_lane_byte_off: usize,
        slots: usize,
        top_k: usize,
        softcap: Option<f32>,
        softcap_mode: dflash2::SelectorSoftcapMode,
        cal: dflash2::AcceptanceCalibration,
        eos_mask: Option<&BTreeSet<u32>>,
        lookup_proposals: Option<&[u32]>,
        lookup_rates: Option<
            [[f32; metal::nn::DRAFT_SELECT_LOOKUP_AGREEMENTS];
                metal::nn::DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS],
        >,
        out: &mut Vec<CalibrationLabel>,
    ) {
        if slots == 0
            || top_k == 0
            || tree.width() <= 1
            || accepted_rows.is_empty()
            || emitted.is_empty()
        {
            return;
        }
        let ids_needed = ids_lane_byte_off.saturating_add(slots * top_k * 4);
        let unary_needed = unary_lane_byte_off.saturating_add(slots * top_k * 4);
        let pairs_needed = pairs_lane_byte_off.saturating_add(slots * top_k * top_k * 4);
        if ids_raw.len() < ids_needed
            || unary_raw.len() < unary_needed
            || pairs_raw.len() < pairs_needed
        {
            return;
        }

        let read_id = |slot: usize, k: usize| -> u32 {
            let o = ids_lane_byte_off + (slot * top_k + k) * 4;
            u32::from_le_bytes([ids_raw[o], ids_raw[o + 1], ids_raw[o + 2], ids_raw[o + 3]])
        };
        let read_unary = |slot: usize, k: usize| -> f32 {
            let o = unary_lane_byte_off + (slot * top_k + k) * 4;
            f32::from_le_bytes([
                unary_raw[o],
                unary_raw[o + 1],
                unary_raw[o + 2],
                unary_raw[o + 3],
            ])
        };
        let read_pair = |slot: usize, pc: usize, k: usize| -> f32 {
            let o = pairs_lane_byte_off + ((slot * top_k + pc) * top_k + k) * 4;
            f32::from_le_bytes([
                pairs_raw[o],
                pairs_raw[o + 1],
                pairs_raw[o + 2],
                pairs_raw[o + 3],
            ])
        };

        let mut parent_cand: Option<usize> = Some(0);
        let mut parent_on_lookup = lookup_proposals.is_some();
        let mut scores = vec![f32::NEG_INFINITY; top_k];
        let mut probs = vec![0.0f32; top_k];
        let mut neural_children: Vec<(usize, u32, f32, f32, bool)> = Vec::with_capacity(4);

        for (step_idx, (&parent_row, &selected)) in
            accepted_rows.iter().zip(emitted.iter()).enumerate()
        {
            if parent_row >= tree.width() {
                break;
            }
            let slot = tree.depths[parent_row] as usize;
            if slot >= slots || slot >= dflash2::CALIBRATION_POSITIONS {
                break;
            }
            let lookup_tok_at_slot = if parent_on_lookup {
                lookup_proposals.and_then(|p| p.get(slot).copied())
            } else {
                None
            };

            let next_accepted_row = accepted_rows.get(step_idx + 1).copied();
            let mut next_parent_cand: Option<usize> = None;
            let mut next_on_lookup = false;
            if let Some(next_r) = next_accepted_row {
                if next_r < tree.width() {
                    let next_tok = tree.tokens[next_r];
                    next_on_lookup = lookup_tok_at_slot == Some(next_tok);
                    for k in 0..top_k {
                        let tok = read_id(slot, k);
                        if tok == next_tok && !eos_mask.is_some_and(|eos| eos.contains(&tok)) {
                            next_parent_cand = Some(k);
                            break;
                        }
                    }
                }
            }

            let children = &tree.children[parent_row];
            if !children.is_empty() {
                if let Some(pc) = parent_cand {
                    let mut max_score = f32::NEG_INFINITY;
                    let mut best_k: Option<usize> = None;
                    for (k, score_slot) in scores.iter_mut().enumerate().take(top_k) {
                        let tok = read_id(slot, k);
                        if eos_mask.is_some_and(|eos| eos.contains(&tok)) {
                            *score_slot = f32::NEG_INFINITY;
                            continue;
                        }
                        let u = read_unary(slot, k);
                        let p = read_pair(slot, pc, k);
                        let s = match softcap {
                            None => u + p,
                            Some(cap) => match softcap_mode {
                                dflash2::SelectorSoftcapMode::BeforeCorrection => {
                                    cap * (u / cap).tanh() + p
                                }
                                dflash2::SelectorSoftcapMode::AfterCorrection => {
                                    let raw = u + p;
                                    cap * (raw / cap).tanh()
                                }
                            },
                        };
                        *score_slot = s;
                        if s.is_finite() && (best_k.is_none() || s > max_score) {
                            max_score = s;
                            best_k = Some(k);
                        }
                    }
                    if max_score.is_finite() {
                        let mut sum_exp = 0.0f64;
                        for &s in &scores {
                            if s.is_finite() {
                                sum_exp += ((s - max_score) as f64).exp();
                            }
                        }
                        if sum_exp > 0.0 {
                            let inv = 1.0 / sum_exp;
                            for (k, &s) in scores.iter().enumerate() {
                                probs[k] = if s.is_finite() {
                                    (((s - max_score) as f64).exp() * inv) as f32
                                } else {
                                    0.0
                                };
                            }
                        } else {
                            probs.fill(0.0);
                        }
                    } else {
                        probs.fill(0.0);
                    }

                    let r_lookup = match (lookup_tok_at_slot, lookup_rates) {
                        (Some(ltok), Some(rates)) => {
                            let top_tok = best_k.map(|k| read_id(slot, k));
                            let in_slice = (0..top_k).any(|k| {
                                let tok = read_id(slot, k);
                                tok == ltok && !eos_mask.is_some_and(|eos| eos.contains(&tok))
                            });
                            let agr = if top_tok == Some(ltok) {
                                0
                            } else if in_slice {
                                1
                            } else {
                                2
                            };
                            let bucket = match slot {
                                0 => 0,
                                1 => 1,
                                2 => 2,
                                3 | 4 => 3,
                                5 | 6 => 4,
                                _ => 5,
                            };
                            rates[bucket][agr].clamp(0.0, 1.0)
                        }
                        _ => 0.0,
                    };

                    neural_children.clear();
                    let mut has_pure_lookup_child = false;
                    for &child_row in children {
                        if child_row >= tree.width() {
                            continue;
                        }
                        let ctok = tree.tokens[child_row];
                        let is_lookup_tok = lookup_tok_at_slot == Some(ctok);
                        let mut best_match: Option<(f32, f32)> = None;
                        for k in 0..top_k {
                            if read_id(slot, k) == ctok
                                && scores[k].is_finite()
                                && probs[k] > 0.0
                                && best_match.is_none_or(|(bs, _)| scores[k] > bs)
                            {
                                best_match = Some((scores[k], probs[k]));
                            }
                        }
                        if let Some((sc, q)) = best_match {
                            neural_children.push((child_row, ctok, sc, q, is_lookup_tok));
                        } else if is_lookup_tok {
                            has_pure_lookup_child = true;
                        }
                    }

                    neural_children.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
                    if let Some(pos) = neural_children.iter().position(|c| c.4) {
                        if pos > 0 {
                            let eff = cal.estimate(neural_children[pos].3, slot).max(r_lookup);
                            let top_rate = cal.estimate(neural_children[0].3, slot);
                            if eff > top_rate {
                                let item = neural_children.remove(pos);
                                neural_children.insert(0, item);
                            }
                        }
                    }

                    let mut left = if has_pure_lookup_child {
                        (1.0 - r_lookup).max(0.0)
                    } else {
                        1.0f32
                    };
                    for &(_child_row, ctok, _sc, q, is_lookup_tok) in &neural_children {
                        let cap = left;
                        let draft_rate = cal.estimate(q, slot);
                        let own = if is_lookup_tok {
                            draft_rate.max(r_lookup).clamp(0.0, cap)
                        } else {
                            draft_rate.clamp(0.0, cap)
                        };
                        left = (left - own).max(0.0);
                        // Label both pure draft candidates and lookup-joined draft candidates
                        // (which have real draft probability `q`), excluding only pure lookup
                        // rows that did not appear in the drafter's candidate slice.
                        if q > 0.0 && q <= 1.0 && (0.0..=1.0).contains(&cap) {
                            let qc = q.clamp(1.0e-6, 1.0 - 1.0e-6);
                            let logit_q = (qc / (1.0 - qc)).ln();
                            let accepted = ctok == selected;
                            out.push(CalibrationLabel {
                                position: slot,
                                logit_q,
                                accepted,
                                cap,
                            });
                        }
                    }
                }
            }

            parent_cand = next_parent_cand;
            parent_on_lookup = next_on_lookup;
        }
    }

    /// Extract online stochastic [`CalibrationLabel`]s directly from UMA-resident
    /// `SpecTreeRejectMeta` (`cand_probs` + `edge_meta`) with zero extra GPU syncs.
    #[allow(dead_code)]
    fn collect_1sync_stochastic_calibration_labels(
        spec_meta_bytes: &[u8],
        lane_idx: usize,
        actual_drafted: usize,
        accepted_drafted: usize,
        used_lookup: bool,
        out: &mut Vec<CalibrationLabel>,
    ) {
        if used_lookup || actual_drafted == 0 {
            return;
        }
        let lane_off = metal::nn::SpecTreeRejectMeta::lane_byte_offset(lane_idx);
        let lane_end = lane_off + metal::nn::SPEC_TREE_REJECT_META_BYTES;
        if spec_meta_bytes.len() < lane_end {
            return;
        }
        let lane_slice = &spec_meta_bytes[lane_off..lane_end];
        let probs_base = metal::nn::SPEC_TREE_REJECT_META_CAND_PROBS_OFFSET;
        let edge_base = metal::nn::SPEC_TREE_REJECT_META_EDGE_META_OFFSET;
        let max_cands = metal::nn::DRAFT_SELECT_MAX_SPEC_CANDS;

        // Every accepted draft step `0..accepted_drafted` yields a positive label,
        // and the first rejected draft step `accepted_drafted` (when `< actual_drafted`)
        // yields one negative label (prefix-causal truncation).
        let observe_steps = (accepted_drafted + 1).min(actual_drafted);
        for step in 0..observe_steps {
            let e_off = edge_base + step * 8;
            let cand_slot = u32::from_le_bytes([
                lane_slice[e_off + 4],
                lane_slice[e_off + 5],
                lane_slice[e_off + 6],
                lane_slice[e_off + 7],
            ]) as usize;
            if cand_slot >= max_cands {
                continue;
            }
            let p_off = probs_base + (step * max_cands + cand_slot) * 4;
            let prob = f32::from_le_bytes([
                lane_slice[p_off],
                lane_slice[p_off + 1],
                lane_slice[p_off + 2],
                lane_slice[p_off + 3],
            ]);
            if prob.is_finite() && prob > 0.0 && prob < 1.0 {
                let clamped = prob.clamp(1e-4, 1.0 - 1e-4);
                let logit_q = (clamped / (1.0 - clamped)).ln();
                out.push(CalibrationLabel {
                    position: step,
                    logit_q,
                    accepted: step < accepted_drafted,
                    cap: 1.0,
                });
            }
        }
    }

    fn commit_captured_for_lane(
        &self,
        model: &Qwen4Model,
        lane: &mut Qwen4SpecLane,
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
                &mut lane.context,
                self.qwen_capture.layers(),
                self.qwen_capture.width(),
                self.qwen_capture.rows(),
                self.qwen_capture.slots(),
                slot_row_offset,
                rows,
                rotary_base,
            )
            .map_err(|e| GenerationError::Device(e.to_string()))
    }

    /// Prepare reusable scratch and RoPE tables so DFlash2 prefill context
    /// commits can be encoded directly inside the target prefill command graph
    /// (`forward_prefill_with_graph`) with zero mid-prefill host stalls.
    ///
    /// Returns `Ok(true)` when the commit will execute inside the enclosing
    /// target prefill encoder, or `Ok(false)` if the caller should use the
    /// standalone fallback [`Self::commit_captured_for_lane`].
    fn prepare_prefill_commit_in_graph(
        &mut self,
        device: &metal::nn::Device,
        lane: &mut Qwen4SpecLane,
        rows: usize,
        rotary_base: u64,
    ) -> Result<bool, GenerationError> {
        self.prepare_prefill_commit_in_graph_with_rope(device, lane, rows, rotary_base, false)
    }

    fn prepare_prefill_commit_in_graph_with_rope(
        &mut self,
        device: &metal::nn::Device,
        lane: &mut Qwen4SpecLane,
        rows: usize,
        rotary_base: u64,
        force_rope_table: bool,
    ) -> Result<bool, GenerationError> {
        if rows == 0 {
            return Ok(false);
        }
        self.invalidate_draft_ahead()?;
        self.drain_pending_commit_fence()?;
        let geometry = self.drafter.geometry();
        let block_size = geometry.block_size.max(1);

        if self.drafter.is_uzu_speculator() {
            let has_staged = self.drafter.has_staged_capture(&lane.context);
            if rows <= block_size && !has_staged {
                return Ok(true);
            }
            if rows > 128 || has_staged {
                let window = geometry.sliding_window.max(1);
                let keep_rows = rows.min(window);
                let skip_rows = rows - keep_rows;
                let write_ring_base = lane.context.committed.saturating_add(skip_rows as u64);
                let write_rotary_base = rotary_base.saturating_add(skip_rows as u64);
                let guard = lane
                    .context
                    .staged_uzu
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let Some(st) = guard.as_ref() else {
                    return Ok(false);
                };
                if st.rows > 0
                    && keep_rows < window
                    && (write_ring_base != st.ring_start.saturating_add(st.rows as u64)
                        || write_rotary_base != st.rotary_start.saturating_add(st.rows as u64))
                {
                    return Ok(false);
                }
                return Ok(st.ring_bf16.len() >= window * geometry.hidden * 2);
            }
            return Ok(false);
        }

        if self.drafter.weights().is_none() {
            return Ok(false);
        }
        if rows <= block_size && !force_rope_table {
            return Ok(true);
        }

        let attention = &geometry.attention;
        let capture_width = geometry.capture_layers * geometry.hidden;
        let qkv_stride = attention.qkv_width();
        let pairs = attention.head_dim / 2;
        let supports_tensor = device.supports_tensor_matmul();
        let supports_wide_mma =
            !supports_tensor && device.supports_half_mma() && device.supports_wide_gemm();
        let window_cap = geometry.sliding_window.max(1);
        let chunk_max = if supports_tensor {
            rows.next_power_of_two()
                .clamp(128, PREFILL_COLD_CHUNK_ROWS)
                .min(window_cap)
                .max(block_size.min(window_cap))
        } else if supports_wide_mma {
            64usize.min(window_cap).max(block_size.min(window_cap))
        } else {
            block_size
        };

        let need_alloc = self
            .prefill_commit_scratch
            .as_ref()
            .is_none_or(|s| s.chunk_cap < chunk_max || s.rope_cap_rows < rows);
        if need_alloc {
            let rope_cap = rows
                .next_power_of_two()
                .max(PREFILL_COLD_CHUNK_ROWS)
                .max(rows);
            let x_half_padded =
                metal::nn::q4_tensor_padded_rows(chunk_max).max(chunk_max.div_ceil(64) * 64);
            let x_half_width = capture_width.max(geometry.hidden);
            let alloc_err = |e: metal::nn::GpuError| GenerationError::Device(e.to_string());
            self.prefill_commit_scratch = Some(PrefillCommitScratch {
                chunk_cap: chunk_max,
                rope_cap_rows: rope_cap,
                capture_buf: device
                    .buffer((chunk_max * capture_width * 4).max(64))
                    .map_err(alloc_err)?,
                committed_buf: device
                    .buffer((chunk_max * geometry.hidden * 4).max(64))
                    .map_err(alloc_err)?,
                hidden_buf: device
                    .buffer((chunk_max * geometry.hidden * 4).max(64))
                    .map_err(alloc_err)?,
                qkv_buf: device
                    .buffer((chunk_max * qkv_stride * 4).max(64))
                    .map_err(alloc_err)?,
                x_half_buf: device
                    .buffer((x_half_padded * x_half_width * 2).max(64))
                    .map_err(alloc_err)?,
                cos_buf: device
                    .buffer((rope_cap * pairs * 4).max(64))
                    .map_err(alloc_err)?,
                sin_buf: device
                    .buffer((rope_cap * pairs * 4).max(64))
                    .map_err(alloc_err)?,
            });
        }

        let (cos_all, sin_all) = self.drafter.rope_tables(rotary_base, rows);
        let cos_bytes: Vec<u8> = cos_all.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sin_bytes: Vec<u8> = sin_all.iter().flat_map(|v| v.to_le_bytes()).collect();
        let scratch = self
            .prefill_commit_scratch
            .as_mut()
            .expect("allocated above");
        scratch
            .cos_buf
            .write_range(0, &cos_bytes)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        scratch
            .sin_buf
            .write_range(0, &sin_bytes)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        Ok(true)
    }

    /// Route `chunk in 2..=16` `DrafterWeight::Bf16` commit projections through
    /// Apple10 `bf16_f16a_matmul_tensor_sk8_*` (`Drafter::encode_bf16_commit_projection_fast`
    /// for `9..=16` and `encode_bf16_f16a_matmul_tensor_f16` for `2..=8`) before
    /// falling back to scalar `encode_bf16_strided`.
    fn encode_bf16_commit_projection_small(
        encoder: &metal::nn::Encoder<'_>,
        weight: &DrafterWeight,
        rows: usize,
        input: &metal::nn::Buffer,
        x_half_buf: &metal::nn::Buffer,
        out: &metal::nn::Buffer,
        out_features: usize,
    ) -> Result<(), metal::nn::GpuError> {
        if Drafter::encode_bf16_commit_projection_fast(
            encoder, weight, rows, input, x_half_buf, out,
        )
        .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?
        {
            return Ok(());
        }
        if (2..=8).contains(&rows) {
            if let DrafterWeight::Bf16 {
                bits,
                out_features: weight_out,
                in_features,
            } = weight
            {
                let device = encoder.device();
                if device.supports_bf16_f16a_tensor_matmul()
                    && in_features.is_multiple_of(16)
                    && device
                        .max_threads_per_threadgroup(metal::nn::F32_TO_F16_KERNEL)
                        .is_some()
                {
                    let padded_rows = metal::nn::q4_tensor_padded_rows(rows);
                    let needed_half = padded_rows * (*in_features) * std::mem::size_of::<u16>();
                    if x_half_buf.len() >= needed_half {
                        let x_half = device.buffer_view(x_half_buf, 0, needed_half)?;
                        let f16_act = metal::nn::encode_f32_to_f16_into(
                            encoder,
                            input,
                            &x_half,
                            rows,
                            *in_features,
                        )?;
                        metal::nn::encode_bf16_f16a_matmul_tensor_f16(
                            encoder,
                            rows,
                            *weight_out,
                            *in_features,
                            f16_act.buf(),
                            bits,
                            out,
                        )?;
                        return Ok(());
                    }
                }
            }
        }
        encode_bf16_strided(encoder, weight, rows, input, out, 0, out_features)
            .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))
    }

    /// Encode DFlash2 prefill context commits directly inside the active target
    /// prefill Metal [`metal::nn::Encoder`] so target prefill, GPU state capture,
    /// and DFlash2 context commit execute in one command graph with zero
    /// mid-prefill host sync stalls.
    #[allow(clippy::too_many_arguments)]
    fn encode_prefill_commit_in_graph(
        &mut self,
        encoder: &metal::nn::Encoder<'_>,
        lane: &mut Qwen4SpecLane,
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
    ) -> Result<(), metal::nn::GpuError> {
        self.encode_prefill_commit_in_graph_at(
            encoder,
            lane,
            slot_row_offset,
            rows,
            rotary_base,
            0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_prefill_commit_in_graph_at(
        &mut self,
        encoder: &metal::nn::Encoder<'_>,
        lane: &mut Qwen4SpecLane,
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
        rope_row_offset: usize,
        use_prefill_rope_table: bool,
    ) -> Result<(), metal::nn::GpuError> {
        if rows == 0 {
            return Ok(());
        }
        let geometry = self.drafter.geometry();
        let block_size = geometry.block_size.max(1);
        let layers = self.qwen_capture.layers();
        let width = self.qwen_capture.width();
        let slot_rows = self.qwen_capture.rows();
        let slots = self.qwen_capture.slots();

        if self.drafter.is_uzu_speculator() {
            let has_staged = self.drafter.has_staged_capture(&lane.context);
            if rows <= block_size && !has_staged {
                self.drafter
                    .encode_commit_captured_slots_small(
                        encoder,
                        &mut self.scratch,
                        &mut lane.context,
                        layers,
                        width,
                        slot_rows,
                        slots,
                        slot_row_offset,
                        rows,
                        rotary_base,
                    )
                    .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                #[cfg(test)]
                {
                    self.single_graph_prefill_commit_count += 1;
                }
                return Ok(());
            }

            let window = geometry.sliding_window.max(1);
            let keep_rows = rows.min(window);
            let skip_rows = rows - keep_rows;
            let write_ring_base = lane.context.committed.saturating_add(skip_rows as u64);
            let write_rotary_base = rotary_base.saturating_add(skip_rows as u64);

            let (ring_bf16, draft_capture_layers) = {
                let mut st_guard = lane
                    .context
                    .staged_uzu
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let st = st_guard.as_mut().ok_or_else(|| {
                    metal::nn::GpuError::Encode("missing staged_uzu ring buffer".to_owned())
                })?;
                let bytes_per_layer = window * geometry.hidden * 2;
                let draft_capture_layers = st
                    .ring_bf16
                    .len()
                    .checked_div(bytes_per_layer)
                    .map_or(0, |n| n.min(slots.len()));
                if keep_rows >= window || st.rows == 0 {
                    st.ring_start = write_ring_base;
                    st.rotary_start = write_rotary_base;
                    st.rows = keep_rows;
                } else {
                    let combined = st.rows + keep_rows;
                    if combined > window {
                        let overflow = combined - window;
                        st.ring_start = st.ring_start.saturating_add(overflow as u64);
                        st.rotary_start = st.rotary_start.saturating_add(overflow as u64);
                        st.rows = window;
                    } else {
                        st.rows = combined;
                    }
                }
                (st.ring_bf16.clone(), draft_capture_layers)
            };

            for (idx, slot) in slots.iter().enumerate().take(draft_capture_layers) {
                encode_capture_stage_bf16_ring(
                    encoder,
                    slot_row_offset + skip_rows,
                    keep_rows,
                    geometry.hidden,
                    idx * geometry.hidden,
                    draft_capture_layers,
                    window,
                    write_ring_base,
                    slot,
                    &ring_bf16,
                )
                .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
            }
            if geometry.has_weaver_anchor {
                let final_target_layer = self.drafter.config().num_target_layers.saturating_sub(1);
                if let (Some(anchor_slot), Some(anchor_dst)) = (
                    geometry
                        .target_layer_ids
                        .iter()
                        .position(|&id| id == final_target_layer),
                    lane.context.target_anchor_hidden.as_ref(),
                ) {
                    encode_capture_gather_at(
                        encoder,
                        slot_row_offset + rows - 1,
                        1,
                        geometry.hidden,
                        0,
                        1,
                        &slots[anchor_slot],
                        anchor_dst,
                    )
                    .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                    lane.context.has_target_anchor = true;
                }
            }
            lane.context.committed = lane.context.committed.saturating_add(rows as u64);
            #[cfg(test)]
            {
                self.single_graph_prefill_commit_count += 1;
            }
            return Ok(());
        }

        if rows <= block_size && !use_prefill_rope_table {
            self.drafter
                .encode_commit_captured_slots_small(
                    encoder,
                    &mut self.scratch,
                    &mut lane.context,
                    layers,
                    width,
                    slot_rows,
                    slots,
                    slot_row_offset,
                    rows,
                    rotary_base,
                )
                .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
            #[cfg(test)]
            {
                self.single_graph_prefill_commit_count += 1;
            }
            return Ok(());
        }

        let weights = self.drafter.weights().ok_or_else(|| {
            metal::nn::GpuError::Encode("drafter weights not uploaded".to_owned())
        })?;
        let prefill_scratch = self.prefill_commit_scratch.as_ref().ok_or_else(|| {
            metal::nn::GpuError::Encode("prefill_commit_scratch not prepared".to_owned())
        })?;
        let device = encoder.device();
        let attention = &geometry.attention;
        let qkv_stride = attention.qkv_width();
        let kv_offset = attention.query_dim;
        let pairs = attention.head_dim / 2;
        let supports_tensor = device.supports_tensor_matmul();
        let supports_wide_mma =
            !supports_tensor && device.supports_half_mma() && device.supports_wide_gemm();
        let chunk_cap = prefill_scratch.chunk_cap.min(rows);

        let all_kv_q4 = weights.layers.iter().all(|l| {
            matches!(
                l.kv_fused,
                Some(DrafterWeight::Q4Affine { in_features, .. })
                    if in_features.is_multiple_of(metal::nn::Q4_GROUP)
            )
        });
        let all_kv_bf16 = !all_kv_q4
            && weights.layers.iter().all(|l| {
                matches!(l.kv_fused, Some(DrafterWeight::Bf16 { .. }))
                    || (matches!(l.k_proj, DrafterWeight::Bf16 { .. })
                        && matches!(l.v_proj, DrafterWeight::Bf16 { .. }))
            });

        let mut done = 0usize;
        while done < rows {
            let chunk = (rows - done).min(chunk_cap);
            let cos_view =
                prefill_scratch
                    .cos_buf
                    .f32_rows(rope_row_offset + done, chunk, pairs)?;
            let sin_view =
                prefill_scratch
                    .sin_buf
                    .f32_rows(rope_row_offset + done, chunk, pairs)?;
            let ring_slot_base = lane.context.committed;
            let context_rows = (lane.context.committed as usize).min(geometry.sliding_window);
            let shape = DraftAttentionShape::new(
                chunk,
                attention.query_heads,
                attention.kv_heads,
                attention.head_dim,
                geometry.sliding_window,
                context_rows,
            )
            .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;

            // Small tail chunks (`chunk <= block_size`) reuse Drafter's exact
            // small-block path so all Q4/BF16/FP8 weight formats work seamlessly.
            if chunk <= block_size {
                self.drafter
                    .gather_capture_slots_at(
                        encoder,
                        &self.scratch,
                        layers,
                        width,
                        slot_rows,
                        slots,
                        slot_row_offset + done,
                        chunk,
                    )
                    .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                self.drafter
                    .commit_context_with_rope(
                        encoder,
                        &self.scratch,
                        &mut lane.context,
                        shape,
                        &cos_view,
                        &sin_view,
                        ring_slot_base,
                        chunk,
                    )
                    .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                done += chunk;
                continue;
            }

            let capture_buf = &prefill_scratch.capture_buf;
            let committed_buf = &prefill_scratch.committed_buf;
            let hidden_buf = &prefill_scratch.hidden_buf;
            let qkv_buf = &prefill_scratch.qkv_buf;
            let x_half_buf = &prefill_scratch.x_half_buf;

            for (slot_idx, slot) in slots.iter().enumerate() {
                encode_capture_gather_at(
                    encoder,
                    slot_row_offset + done,
                    chunk,
                    geometry.hidden,
                    slot_idx * geometry.hidden,
                    geometry.capture_layers,
                    slot,
                    capture_buf,
                )
                .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
            }

            match &weights.capture_projection {
                DrafterWeight::Q4Affine {
                    packed,
                    scales,
                    biases,
                    out_features,
                    in_features,
                    ..
                } if supports_tensor && in_features.is_multiple_of(metal::nn::Q4_GROUP) => {
                    if chunk > 16 {
                        let mshape =
                            metal::nn::TensorMatmulShape::new(chunk, *out_features, *in_features)?;
                        metal::nn::encode_q4_matmul_tensor(
                            encoder,
                            mshape,
                            capture_buf,
                            x_half_buf,
                            packed,
                            scales,
                            biases,
                            committed_buf,
                        )?;
                    } else {
                        let f16_act = metal::nn::encode_f32_to_f16_into(
                            encoder,
                            capture_buf,
                            x_half_buf,
                            chunk,
                            *in_features,
                        )?;
                        metal::nn::moe::encode_q4_matmul_tensor_f16_fast_typed(
                            encoder,
                            *out_features,
                            &f16_act,
                            packed,
                            scales,
                            biases,
                            committed_buf,
                        )?;
                    }
                }
                DrafterWeight::Q4Affine {
                    packed,
                    scales,
                    biases,
                    out_features,
                    in_features,
                    ..
                } if chunk > 16 && in_features.is_multiple_of(metal::nn::Q4_GROUP) => {
                    if supports_wide_mma {
                        let mshape =
                            metal::nn::HalfMmaMatmulShape::new(chunk, *out_features, *in_features)?;
                        metal::nn::encode_q4_matmul_mma_half_wide(
                            encoder,
                            mshape,
                            capture_buf,
                            x_half_buf,
                            packed,
                            scales,
                            biases,
                            committed_buf,
                        )?;
                    } else {
                        let mshape =
                            metal::nn::MmaMatmulShape::new(chunk, *out_features, *in_features)?;
                        metal::nn::encode_q4_matmul_mma(
                            encoder,
                            mshape,
                            capture_buf,
                            packed,
                            scales,
                            biases,
                            committed_buf,
                        )?;
                    }
                }
                DrafterWeight::Bf16 {
                    bits,
                    out_features,
                    in_features,
                } if chunk > 16 && supports_tensor => {
                    let bf16_act = metal::nn::encode_f32_to_bf16_into(
                        encoder,
                        capture_buf,
                        x_half_buf,
                        chunk,
                        *in_features,
                    )?;
                    let x_bf16 = bf16_act.require_zero_padded_rows(chunk.div_ceil(64) * 64)?;
                    metal::nn::encode_bf16_matmul_tensor_strided(
                        encoder,
                        chunk,
                        *out_features,
                        *in_features,
                        x_bf16,
                        bits,
                        committed_buf,
                        0,
                        *out_features,
                    )?;
                }
                DrafterWeight::Bf16 { out_features, .. } => {
                    Self::encode_bf16_commit_projection_small(
                        encoder,
                        &weights.capture_projection,
                        chunk,
                        capture_buf,
                        x_half_buf,
                        committed_buf,
                        *out_features,
                    )?;
                }
                DrafterWeight::Fp8Blockwise { out_features, .. } => {
                    encode_fp8_strided(
                        encoder,
                        &weights.capture_projection,
                        chunk,
                        capture_buf,
                        committed_buf,
                        0,
                        *out_features,
                    )
                    .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                }
                DrafterWeight::Q4Affine {
                    packed,
                    scales,
                    biases,
                    out_features,
                    in_features,
                    ..
                } => {
                    let mshape =
                        metal::nn::MmaMatmulShape::new(chunk, *out_features, *in_features)?;
                    metal::nn::encode_q4_matmul_mma(
                        encoder,
                        mshape,
                        capture_buf,
                        packed,
                        scales,
                        biases,
                        committed_buf,
                    )?;
                }
                DrafterWeight::Q4Mxu { .. }
                | DrafterWeight::Norm { .. }
                | DrafterWeight::ConvKernel { .. }
                | DrafterWeight::Projection { .. } => {
                    return Err(metal::nn::GpuError::Encode(
                        "unexpected non-linear or MXU-only DrafterWeight for capture_projection"
                            .to_owned(),
                    ));
                }
            }

            encode_dflash_rmsnorm(
                encoder,
                weights
                    .hidden_norm
                    .norm_buffer()
                    .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?,
                committed_buf,
                hidden_buf,
                geometry.hidden,
                chunk,
            )
            .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;

            let kv_tensor_q4 = all_kv_q4 && supports_tensor;
            let kv_wide_q4 = chunk > 16 && all_kv_q4 && supports_wide_mma;
            let kv_tensor_bf16 = chunk > 16 && all_kv_bf16 && supports_tensor;
            let kv_tensor_f16_act = if kv_tensor_q4 {
                Some(metal::nn::encode_f32_to_f16_into(
                    encoder,
                    hidden_buf,
                    x_half_buf,
                    chunk,
                    geometry.hidden,
                )?)
            } else {
                None
            };
            let kv_wide_f16_act = if !kv_tensor_q4 && kv_wide_q4 {
                metal::nn::encode_mma_f32_to_f16(
                    encoder,
                    chunk,
                    geometry.hidden,
                    hidden_buf,
                    x_half_buf,
                )?;
                Some(metal::nn::RawF16Act::unpadded(
                    x_half_buf.clone(),
                    chunk,
                    geometry.hidden,
                )?)
            } else {
                None
            };
            let kv_tensor_bf16_act = if !kv_tensor_q4 && !kv_wide_q4 && kv_tensor_bf16 {
                Some(metal::nn::encode_f32_to_bf16_into(
                    encoder,
                    hidden_buf,
                    x_half_buf,
                    chunk,
                    geometry.hidden,
                )?)
            } else {
                None
            };

            for (index, layer) in weights.layers.iter().enumerate() {
                let (k_off, v_off, stride) = if let Some(ref f16_act) = kv_tensor_f16_act {
                    let Some(DrafterWeight::Q4Affine {
                        packed,
                        scales,
                        biases,
                        out_features,
                        in_features,
                        ..
                    }) = layer.kv_fused.as_ref()
                    else {
                        unreachable!("checked all_kv_q4");
                    };
                    if chunk <= 16 {
                        metal::nn::moe::encode_q4_matmul_tensor_f16_fast_typed(
                            encoder,
                            *out_features,
                            f16_act,
                            packed,
                            scales,
                            biases,
                            qkv_buf,
                        )?;
                    } else {
                        let mshape =
                            metal::nn::TensorMatmulShape::new(chunk, *out_features, *in_features)?;
                        let x_f16 = f16_act
                            .require_zero_padded_rows(metal::nn::q4_tensor_padded_rows(chunk))?;
                        metal::nn::encode_q4_matmul_tensor_f16(
                            encoder, mshape, x_f16, packed, scales, biases, qkv_buf,
                        )?;
                    }
                    (0, attention.kv_dim, 2 * attention.kv_dim)
                } else if let Some(ref wide_act) = kv_wide_f16_act {
                    let Some(DrafterWeight::Q4Affine {
                        packed,
                        scales,
                        biases,
                        out_features,
                        in_features,
                        ..
                    }) = layer.kv_fused.as_ref()
                    else {
                        unreachable!("checked all_kv_q4");
                    };
                    let mshape =
                        metal::nn::HalfMmaMatmulShape::new(chunk, *out_features, *in_features)?;
                    metal::nn::encode_q4_matmul_mma_half_wide_f16(
                        encoder,
                        mshape,
                        wide_act.buf(),
                        packed,
                        scales,
                        biases,
                        qkv_buf,
                    )?;
                    (0, attention.kv_dim, 2 * attention.kv_dim)
                } else if let Some(ref bf16_act) = kv_tensor_bf16_act {
                    let x_bf16 = bf16_act.require_zero_padded_rows(chunk.div_ceil(64) * 64)?;
                    if let Some(DrafterWeight::Bf16 {
                        bits,
                        out_features,
                        in_features,
                    }) = layer.kv_fused.as_ref()
                    {
                        metal::nn::encode_bf16_matmul_tensor_strided(
                            encoder,
                            chunk,
                            *out_features,
                            *in_features,
                            x_bf16,
                            bits,
                            qkv_buf,
                            0,
                            *out_features,
                        )?;
                        (0, attention.kv_dim, 2 * attention.kv_dim)
                    } else {
                        let DrafterWeight::Bf16 {
                            bits: k_bits,
                            out_features: k_out,
                            in_features: k_in,
                        } = &layer.k_proj
                        else {
                            unreachable!("checked all_kv_bf16");
                        };
                        let DrafterWeight::Bf16 {
                            bits: v_bits,
                            out_features: v_out,
                            in_features: v_in,
                        } = &layer.v_proj
                        else {
                            unreachable!("checked all_kv_bf16");
                        };
                        metal::nn::encode_bf16_matmul_tensor_strided(
                            encoder, chunk, *k_out, *k_in, x_bf16, k_bits, qkv_buf, kv_offset,
                            qkv_stride,
                        )?;
                        metal::nn::encode_bf16_matmul_tensor_strided(
                            encoder,
                            chunk,
                            *v_out,
                            *v_in,
                            x_bf16,
                            v_bits,
                            qkv_buf,
                            kv_offset + attention.kv_dim,
                            qkv_stride,
                        )?;
                        (kv_offset, kv_offset + attention.kv_dim, qkv_stride)
                    }
                } else if let Some(kv) = layer.kv_fused.as_ref() {
                    match kv {
                        DrafterWeight::Bf16 { out_features, .. } => {
                            Self::encode_bf16_commit_projection_small(
                                encoder,
                                kv,
                                chunk,
                                hidden_buf,
                                x_half_buf,
                                qkv_buf,
                                *out_features,
                            )?;
                        }
                        DrafterWeight::Fp8Blockwise { out_features, .. } => {
                            encode_fp8_strided(
                                encoder,
                                kv,
                                chunk,
                                hidden_buf,
                                qkv_buf,
                                0,
                                *out_features,
                            )
                            .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                        }
                        DrafterWeight::Q4Affine {
                            packed,
                            scales,
                            biases,
                            out_features,
                            in_features,
                            ..
                        } => {
                            let mshape =
                                metal::nn::MmaMatmulShape::new(chunk, *out_features, *in_features)?;
                            metal::nn::encode_q4_matmul_mma(
                                encoder, mshape, hidden_buf, packed, scales, biases, qkv_buf,
                            )?;
                        }
                        DrafterWeight::Q4Mxu { .. }
                        | DrafterWeight::Norm { .. }
                        | DrafterWeight::ConvKernel { .. }
                        | DrafterWeight::Projection { .. } => {
                            return Err(metal::nn::GpuError::Encode(
                                "unexpected non-linear or MXU-only DrafterWeight for kv_fused"
                                    .to_owned(),
                            ));
                        }
                    }
                    (0, attention.kv_dim, 2 * attention.kv_dim)
                } else {
                    match &layer.k_proj {
                        DrafterWeight::Bf16 { .. } => {
                            encode_bf16_strided(
                                encoder,
                                &layer.k_proj,
                                chunk,
                                hidden_buf,
                                qkv_buf,
                                kv_offset,
                                qkv_stride,
                            )
                            .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                        }
                        DrafterWeight::Fp8Blockwise { .. } => {
                            encode_fp8_strided(
                                encoder,
                                &layer.k_proj,
                                chunk,
                                hidden_buf,
                                qkv_buf,
                                kv_offset,
                                qkv_stride,
                            )
                            .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                        }
                        DrafterWeight::Q4Affine { .. }
                        | DrafterWeight::Q4Mxu { .. }
                        | DrafterWeight::Norm { .. }
                        | DrafterWeight::ConvKernel { .. }
                        | DrafterWeight::Projection { .. } => {
                            return Err(metal::nn::GpuError::Encode(
                                "unsupported DrafterWeight variant for unfused k_proj".to_owned(),
                            ));
                        }
                    }
                    match &layer.v_proj {
                        DrafterWeight::Bf16 { .. } => {
                            encode_bf16_strided(
                                encoder,
                                &layer.v_proj,
                                chunk,
                                hidden_buf,
                                qkv_buf,
                                kv_offset + attention.kv_dim,
                                qkv_stride,
                            )
                            .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                        }
                        DrafterWeight::Fp8Blockwise { .. } => {
                            encode_fp8_strided(
                                encoder,
                                &layer.v_proj,
                                chunk,
                                hidden_buf,
                                qkv_buf,
                                kv_offset + attention.kv_dim,
                                qkv_stride,
                            )
                            .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                        }
                        DrafterWeight::Q4Affine { .. }
                        | DrafterWeight::Q4Mxu { .. }
                        | DrafterWeight::Norm { .. }
                        | DrafterWeight::ConvKernel { .. }
                        | DrafterWeight::Projection { .. } => {
                            return Err(metal::nn::GpuError::Encode(
                                "unsupported DrafterWeight variant for unfused v_proj".to_owned(),
                            ));
                        }
                    }
                    (kv_offset, kv_offset + attention.kv_dim, qkv_stride)
                };

                encode_draft_context_kv_ring_bf16(
                    encoder,
                    shape,
                    layer
                        .k_norm
                        .norm_buffer()
                        .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?,
                    &cos_view,
                    &sin_view,
                    qkv_buf,
                    &lane.context.keys[index],
                    &lane.context.values[index],
                    k_off,
                    v_off,
                    stride,
                    ring_slot_base,
                )
                .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
            }
            lane.context.committed = lane.context.committed.saturating_add(chunk as u64);
            done += chunk;
        }
        #[cfg(test)]
        {
            self.single_graph_prefill_commit_count += 1;
        }
        Ok(())
    }

    fn is_draft_ahead_enabled(&self) -> bool {
        #[cfg(test)]
        if let Some(override_enabled) = self.draft_ahead_override {
            return override_enabled;
        }
        draft_ahead_enabled()
    }

    fn invalidate_draft_ahead(&mut self) -> Result<(), GenerationError> {
        if let Some(mut pending) = self.draft_ahead.take() {
            pending
                .state
                .wait_idle()
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            #[cfg(test)]
            {
                self.draft_ahead_rollback_count += 1;
            }
        }
        Ok(())
    }

    fn drain_pending_commit_fence(&mut self) -> Result<(), GenerationError> {
        if let Some(fence) = self.pending_commit_fence.take() {
            fence
                .wait()
                .map_err(|e| GenerationError::Device(e.to_string()))?;
        }
        Ok(())
    }

    fn flush_pending_lanes(
        &mut self,
        model: &Qwen4Model,
        lanes: &mut [&mut Qwen4SpecLane],
    ) -> Result<(), GenerationError> {
        self.invalidate_draft_ahead()?;
        self.drain_pending_commit_fence()?;
        let block_size = self.drafter.config().block_size.max(1);
        let mut pending: Vec<(usize, PendingQwen4Commit)> = Vec::new();
        for (idx, lane) in lanes.iter_mut().enumerate() {
            if let Some(c) = lane.pending_commit.take() {
                if c.rows > 0 {
                    pending.push((idx, c));
                }
            }
        }
        if pending.is_empty() {
            return Ok(());
        }
        if pending.len() == 1 {
            let (idx, c) = pending[0];
            if c.rows > block_size {
                return self.commit_captured_for_lane(
                    model,
                    lanes[idx],
                    c.slot_row_offset,
                    c.rows,
                    c.rotary_base,
                );
            }
            let enc = model
                .device()
                .encode()
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            let res = self.drafter.encode_commit_captured_slots_small(
                &enc,
                &mut self.scratch,
                &mut lanes[idx].context,
                self.qwen_capture.layers(),
                self.qwen_capture.width(),
                self.qwen_capture.rows(),
                self.qwen_capture.slots(),
                c.slot_row_offset,
                c.rows,
                c.rotary_base,
            );
            res.map_err(|e| GenerationError::Device(e.to_string()))?;
            // Commit asynchronously onto the shared serial Metal queue so the next
            // target forward executes strictly after this drafter commit without a
            // standalone host-sync stall between them.
            let deferred = enc
                .finish_deferred()
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            self.pending_commit_fence = Some(deferred);
            #[cfg(test)]
            {
                self.deferred_commit_count += 1;
            }
            return Ok(());
        }

        // Multi-lane flush: any lane whose pending commit exceeds `bs_max_rows`
        // (e.g., 849-row Multi-Turn suffix batching) runs in one `chunk_max = 2048`
        // TensorOps pass via `encode_prefill_commit_in_graph`, while small short-prompt
        // commits (`<= bs_max_rows`) share unified `flush_commits_batch` waves.
        let needed_lanes = pending.len().clamp(2, 8);
        let _ = self.ensure_batch_scratch(model.device(), needed_lanes)?;
        let bs_max_rows = self.batch_max_lanes.max(needed_lanes) * block_size;
        let window = self.drafter.geometry().sliding_window.max(1);
        let mut rem: Vec<Option<PendingQwen4Commit>> = vec![None; lanes.len()];
        for (idx, mut c) in pending {
            if c.rows > window {
                let skip = c.rows - window;
                c.slot_row_offset += skip;
                c.rows = window;
                c.rotary_base = c.rotary_base.saturating_add(skip as u64);
                lanes[idx].context.committed =
                    lanes[idx].context.committed.saturating_add(skip as u64);
                lanes[idx].context.clear_staged();
            }
            if c.rows > bs_max_rows {
                if self.prepare_prefill_commit_in_graph(
                    model.device(),
                    lanes[idx],
                    c.rows,
                    c.rotary_base,
                )? {
                    let enc = model
                        .device()
                        .encode()
                        .map_err(|e| GenerationError::Device(e.to_string()))?;
                    self.encode_prefill_commit_in_graph(
                        &enc,
                        lanes[idx],
                        c.slot_row_offset,
                        c.rows,
                        c.rotary_base,
                    )
                    .map_err(|e| GenerationError::Device(e.to_string()))?;
                    enc.finish()
                        .map_err(|e| GenerationError::Device(e.to_string()))?;
                } else {
                    self.commit_captured_for_lane(
                        model,
                        lanes[idx],
                        c.slot_row_offset,
                        c.rows,
                        c.rotary_base,
                    )?;
                }
            } else {
                rem[idx] = Some(c);
            }
        }
        loop {
            let mut wave_rows = 0usize;
            let mut wave_specs: Vec<Option<PendingCommitSpec>> = vec![None; lanes.len()];
            for (idx, r_opt) in rem.iter_mut().enumerate() {
                if wave_rows >= bs_max_rows {
                    break;
                }
                if let Some(c) = r_opt.as_mut() {
                    let take = c.rows.min(bs_max_rows - wave_rows);
                    if take > 0 {
                        wave_specs[idx] = Some(PendingCommitSpec {
                            slot_row_offset: c.slot_row_offset,
                            rows: take,
                            rotary_base: c.rotary_base,
                        });
                        c.slot_row_offset += take;
                        c.rows -= take;
                        c.rotary_base += take as u64;
                        wave_rows += take;
                        if c.rows == 0 {
                            *r_opt = None;
                        }
                    }
                }
            }
            if wave_rows == 0 {
                break;
            }
            let bs = self.batch_scratch.as_mut().expect("allocated above");
            let mut batch_commits = Vec::new();
            for (lane, spec_opt) in lanes.iter_mut().zip(wave_specs) {
                if let Some(commit) = spec_opt {
                    batch_commits.push(BatchContextCommit {
                        context: &mut lane.context,
                        commit,
                    });
                }
            }
            self.drafter
                .flush_commits_batch(model.device(), bs, &self.qwen_capture, &mut batch_commits)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
        }
        Ok(())
    }

    fn fallback_or_truncate(
        &self,
        mut proposals: Vec<u32>,
        history: &[u32],
        cap: usize,
    ) -> Vec<u32> {
        if cap == 0 {
            return Vec::new();
        }
        if proposals.len() > cap {
            proposals.truncate(cap);
        }
        if proposals.len() >= self.min_proposals {
            return proposals;
        }
        match degrade(&self.lookup, history, history.len(), false) {
            Degraded::Verify(mut lookup) => {
                if lookup.tokens.len() > cap {
                    lookup.tokens.truncate(cap);
                }
                lookup.tokens
            }
            Degraded::SingleRow => Vec::new(),
        }
    }

    fn build_calibrated_candidates(
        &self,
        mut tokens: Vec<u32>,
        confs: &[f32],
        cap: usize,
    ) -> (Vec<u32>, Vec<f32>, Vec<Option<f32>>) {
        if cap == 0 {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        if tokens.len() > cap {
            tokens.truncate(cap);
        }
        let mut cal = self.calibration_tracker.calibration();
        let prior = dflash2::AcceptanceCalibration::default();
        cal.slope = cal.slope.clamp(prior.slope, prior.slope + 0.15);
        for (c, &p) in cal.intercepts.iter_mut().zip(prior.intercepts.iter()) {
            *c = c.clamp(p, p + 0.20);
        }
        let n_conf = tokens.len().min(confs.len());
        let mut cum = 1.0f32;
        let mut estimates = Vec::with_capacity(tokens.len());
        let mut step_logits = Vec::with_capacity(tokens.len());
        for (pos, &q) in confs[..n_conf].iter().enumerate() {
            let qc = if q.is_finite() {
                q.clamp(1.0e-6, 1.0 - 1.0e-6)
            } else {
                1.0e-6
            };
            let lq = (qc / (1.0 - qc)).ln();
            let p_step = cal.estimate(qc, pos).clamp(0.0, 1.0);
            cum *= p_step;
            estimates.push(cum);
            step_logits.push(Some(lq));
        }
        while estimates.len() < tokens.len() {
            cum *= 0.5;
            estimates.push(cum);
            step_logits.push(None);
        }
        (tokens, estimates, step_logits)
    }

    fn collect_calibration_labels(
        step_logits: &[Option<f32>],
        proposed_len: usize,
        accepted: usize,
        out: &mut Vec<CalibrationLabel>,
    ) {
        if proposed_len == 0 || step_logits.is_empty() {
            return;
        }
        let end = accepted
            .saturating_add(1)
            .min(proposed_len)
            .min(step_logits.len())
            .min(dflash2::selector::CALIBRATION_POSITIONS);
        for (pos, lq_opt) in step_logits.iter().enumerate().take(end) {
            if let Some(logit_q) = *lq_opt {
                out.push(CalibrationLabel {
                    position: pos,
                    logit_q,
                    accepted: pos < accepted,
                    cap: 1.0,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_single_greedy(
        &mut self,
        model: &Qwen4Model,
        lane: &mut Qwen4SpecLane,
        anchor: u32,
        rotary_pos: u64,
        history: &[u32],
        max_allowed: usize,
        remaining_tokens: Option<usize>,
    ) -> Result<(Vec<u32>, Vec<Option<f32>>), GenerationError> {
        let cap = self.max_proposals.min(max_allowed);
        let block_size = self.drafter.config().block_size;
        if cap == 0 || block_size <= 1 {
            let mut slice = [lane];
            self.flush_pending_lanes(model, &mut slice)?;
            return Ok((Vec::new(), Vec::new()));
        }
        self.invalidate_draft_ahead()?;
        self.drain_pending_commit_fence()?;
        let vocab_size = self.drafter.geometry().vocab_size;
        let mut block_tokens = vec![self.mask_token_id; block_size];
        block_tokens[0] = anchor;
        self.scratch
            .write_validated_tokens(&block_tokens, vocab_size)
            .map_err(|e| GenerationError::Device(e.to_string()))?;

        let pending = lane.pending_commit.take();
        if let Some(c) = pending {
            if c.rows > block_size {
                self.commit_captured_for_lane(
                    model,
                    lane,
                    c.slot_row_offset,
                    c.rows,
                    c.rotary_base,
                )?;
            }
        }

        self.drafter
            .set_vocab_subset_leading(qwen_draft_vocab_leading_for_window(anchor, history, &[]));
        let vocab = borrow_qwen4_vocabulary(model);
        let gate = match self.confidence_threshold {
            Some(t) => WalkGate::stopping_at(t),
            None => WalkGate::OFF,
        };
        let enc = model
            .device()
            .encode()
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        let commit_res = if let Some(c) = pending.filter(|c| c.rows <= block_size) {
            self.drafter.encode_commit_captured_slots_small(
                &enc,
                &mut self.scratch,
                &mut lane.context,
                self.qwen_capture.layers(),
                self.qwen_capture.width(),
                self.qwen_capture.rows(),
                self.qwen_capture.slots(),
                c.slot_row_offset,
                c.rows,
                c.rotary_base,
            )
        } else {
            Ok(())
        };
        let fwd = commit_res
            .and_then(|()| {
                self.drafter.forward(
                    &enc,
                    &mut self.scratch,
                    &lane.context,
                    &vocab,
                    rotary_pos,
                    block_size,
                )
            })
            .and_then(|()| {
                self.drafter
                    .select_with_gate(&enc, &self.scratch, gate, false)
            });
        let fin = enc.finish();
        fwd.map_err(|e| GenerationError::Device(e.to_string()))?;
        fin.map_err(|e| GenerationError::Device(e.to_string()))?;

        let tokens = self
            .drafter
            .read_selected_tokens(&self.scratch)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        if !self.use_calibrated_budget {
            return Ok((self.fallback_or_truncate(tokens, history, cap), Vec::new()));
        }
        let conf_bytes = if tokens.is_empty() {
            Vec::new()
        } else {
            self.scratch
                .select_confidence
                .read_range(0, tokens.len() * 4)
                .map_err(|e| GenerationError::Device(e.to_string()))?
        };
        let confs: Vec<f32> = conf_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let (mut toks, ests, mut step_logits) =
            self.build_calibrated_candidates(tokens, &confs, cap);
        if toks.is_empty() {
            return Ok((self.fallback_or_truncate(toks, history, cap), Vec::new()));
        }
        let max_k = remaining_tokens
            .map_or(cap, |rem| rem.max(1).min(cap))
            .min(toks.len());
        // For a single active lane on 256-expert top-8 MoE (`moe_inter = 512`), `w <= 6` (`k <= 5`)
        // executes inside one `m16` dense tile and one 40-core wave of `SK4_M16` MoE (`~38` active
        // experts), whereas `k = 6..=7` spills into a partial second MoE wave and extra GDN steps.
        // Because block-diffusion (`DFlash2`) predicts all mask positions in parallel over a 262k
        // vocabulary, raw softmax `q` at positions 3..=4 understates greedy argmax agreement; keep
        // the full single-wave prefix `k <= 5` and extend to `k = 6..=7` only on high confidence.
        let single_wave_k = 5usize.min(max_k).max(self.min_proposals.min(max_k));
        let mut keep = single_wave_k;
        for (idx, &p) in ests.iter().enumerate().take(max_k).skip(single_wave_k) {
            if p < 0.35 {
                break;
            }
            keep = idx + 1;
        }
        toks.truncate(keep);
        step_logits.truncate(keep);
        Ok((toks, step_logits))
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_single_sampled(
        &mut self,
        model: &Qwen4Model,
        lane: &mut Qwen4SpecLane,
        anchor: u32,
        rotary_pos: u64,
        history: &[u32],
        max_allowed: usize,
        cfg: dflash2::DraftSampleConfig,
    ) -> Result<Option<dflash2::SampledDraftChain>, GenerationError> {
        let block_size = self.drafter.config().block_size;
        let cap = self
            .max_proposals
            .min(max_allowed)
            .min(block_size.saturating_sub(1));
        if cap == 0 || block_size <= 1 {
            let mut slice = [lane];
            self.flush_pending_lanes(model, &mut slice)?;
            return Ok(None);
        }
        self.invalidate_draft_ahead()?;
        self.drain_pending_commit_fence()?;
        let vocab_size = self.drafter.geometry().vocab_size;
        let mut block_tokens = vec![self.mask_token_id; block_size];
        block_tokens[0] = anchor;
        self.scratch
            .write_validated_tokens(&block_tokens, vocab_size)
            .map_err(|e| GenerationError::Device(e.to_string()))?;

        let pending = lane.pending_commit.take();
        if let Some(c) = pending {
            if c.rows > block_size {
                self.commit_captured_for_lane(
                    model,
                    lane,
                    c.slot_row_offset,
                    c.rows,
                    c.rotary_base,
                )?;
            }
        }

        self.drafter
            .set_vocab_subset_leading(qwen_draft_vocab_leading_for_window(anchor, history, &[]));
        let vocab = borrow_qwen4_vocabulary(model);
        let enc = model
            .device()
            .encode()
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        let commit_res = if let Some(c) = pending.filter(|c| c.rows <= block_size) {
            self.drafter.encode_commit_captured_slots_small(
                &enc,
                &mut self.scratch,
                &mut lane.context,
                self.qwen_capture.layers(),
                self.qwen_capture.width(),
                self.qwen_capture.rows(),
                self.qwen_capture.slots(),
                c.slot_row_offset,
                c.rows,
                c.rotary_base,
            )
        } else {
            Ok(())
        };
        let fwd = commit_res
            .and_then(|()| {
                self.drafter.forward(
                    &enc,
                    &mut self.scratch,
                    &lane.context,
                    &vocab,
                    rotary_pos,
                    block_size,
                )
            })
            .and_then(|()| self.drafter.select_tree_scores(&enc, &self.scratch));
        let fin = enc.finish();
        fwd.map_err(|e| GenerationError::Device(e.to_string()))?;
        fin.map_err(|e| GenerationError::Device(e.to_string()))?;

        let chain = self
            .drafter
            .read_sampled_draft_chain(&self.scratch, anchor, cap, cfg)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        if chain.drafted() == 0 {
            return Ok(None);
        }
        Ok(Some(chain))
    }

    #[allow(clippy::type_complexity)]
    fn draft_batch_greedy(
        &mut self,
        model: &Qwen4Model,
        total_active_lanes: usize,
        extra_commits: &mut [BatchContextCommit<'_>],
        requests: &mut [(
            usize,
            &mut Qwen4SpecLane,
            u32,
            u64,
            &[u32],
            usize,
            Option<usize>,
        )],
        all_remaining: &[Option<usize>],
    ) -> Result<Vec<(Vec<u32>, Vec<Option<f32>>)>, GenerationError> {
        let block_size = self.drafter.config().block_size;
        if requests.is_empty() || block_size <= 1 {
            return Ok(vec![(Vec::new(), Vec::new()); requests.len()]);
        }
        self.invalidate_draft_ahead()?;
        self.drain_pending_commit_fence()?;
        let _ = self.ensure_batch_scratch(model.device(), requests.len())?;
        let mask_id = self.mask_token_id;
        let lane_tokens: Vec<Vec<u32>> = requests
            .iter()
            .map(|&(_, _, anchor, _, _, _, _)| {
                let mut v = vec![mask_id; block_size];
                v[0] = anchor;
                v
            })
            .collect();
        let gate = match self.confidence_threshold {
            Some(t) => WalkGate::stopping_at(t),
            None => WalkGate::OFF,
        };
        let vocab = borrow_qwen4_vocabulary(model);
        let positions = self.drafter.selector_geometry().positions;
        let conf_stride = (positions * 4).div_ceil(16) * 16;
        let (raw_chains, conf_bytes) = {
            let bs = self.batch_scratch.as_mut().expect("allocated above");
            let mut lane_subsets = Vec::with_capacity(requests.len());
            let mut batch_lanes: Vec<BatchDraftLane<'_>> = requests
                .iter_mut()
                .zip(lane_tokens.iter())
                .map(|((_, lane, anchor, rpos, history, _, _), toks)| {
                    let pending_commit = lane.pending_commit.take().map(|c| PendingCommitSpec {
                        slot_row_offset: c.slot_row_offset,
                        rows: c.rows,
                        rotary_base: c.rotary_base,
                    });
                    let leading = qwen_draft_vocab_leading_for_window(*anchor, history, &[]);
                    lane_subsets.push(leading);
                    BatchDraftLane {
                        context: &mut lane.context,
                        pending_commit,
                        tokens: toks,
                        rotary_position: *rpos,
                        allow_vocab_subset: leading.is_some(),
                    }
                })
                .collect();
            self.drafter
                .set_next_batch_vocab_subset_leading(merge_qwen_draft_vocab_leading(lane_subsets));
            let chains = self
                .drafter
                .commit_and_draft_chains_batch_configured(
                    bs,
                    Some(&self.qwen_capture),
                    extra_commits,
                    &mut batch_lanes,
                    &vocab,
                    gate,
                    false,
                )
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            let cb = if self.use_calibrated_budget {
                bs.select_confidence
                    .read_range(0, requests.len() * conf_stride)
                    .map_err(|e| GenerationError::Device(e.to_string()))?
            } else {
                Vec::new()
            };
            (chains, cb)
        };
        if !self.use_calibrated_budget {
            let mut out = Vec::with_capacity(requests.len());
            for (raw, &(_, _, _, _, history, max_allowed, _)) in
                raw_chains.into_iter().zip(requests.iter())
            {
                let cap = self.max_proposals.min(max_allowed);
                out.push((self.fallback_or_truncate(raw, history, cap), Vec::new()));
            }
            return Ok(out);
        }

        let mut cands_by_active: Vec<Option<(Vec<u32>, Vec<f32>, Vec<Option<f32>>, usize)>> =
            vec![None; total_active_lanes];
        let mut req_active_indices = Vec::with_capacity(requests.len());
        for (req_idx, (raw, &(act_idx, _, _, _, history, max_allowed, _))) in
            raw_chains.into_iter().zip(requests.iter()).enumerate()
        {
            req_active_indices.push((act_idx, history, max_allowed));
            let cap = self.max_proposals.min(max_allowed);
            let n_conf = raw.len().min(positions);
            let c_slice = &conf_bytes[req_idx * conf_stride..][..n_conf * 4];
            let confs: Vec<f32> = c_slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let (toks, ests, logits) = self.build_calibrated_candidates(raw, &confs, cap);
            cands_by_active[act_idx] = Some((toks, ests, logits, cap));
        }

        let budget_inputs: Vec<LaneVerifyInput<'_>> = (0..total_active_lanes)
            .map(|i| match &cands_by_active[i] {
                Some((_, ests, _, cap)) => LaneVerifyInput {
                    estimates: ests,
                    max_proposals: *cap,
                    remaining_tokens: all_remaining[i],
                },
                None => LaneVerifyInput {
                    estimates: &[],
                    max_proposals: 0,
                    remaining_tokens: all_remaining[i],
                },
            })
            .collect();
        let plan = if total_active_lanes <= 4 {
            self.verify_budget_pair.allocate(&budget_inputs)
        } else {
            self.verify_budget_wide.allocate(&budget_inputs)
        };

        let mut out = Vec::with_capacity(requests.len());
        for (act_idx, history, max_allowed) in req_active_indices {
            let cap = self.max_proposals.min(max_allowed);
            let keep = plan.proposals_per_lane.get(act_idx).copied().unwrap_or(0);
            match cands_by_active[act_idx].take() {
                Some((mut toks, _, mut logits, _)) if !toks.is_empty() => {
                    let k = keep.max(self.min_proposals).min(toks.len());
                    toks.truncate(k);
                    logits.truncate(k);
                    out.push((toks, logits));
                }
                _ => out.push((
                    self.fallback_or_truncate(Vec::new(), history, cap),
                    Vec::new(),
                )),
            }
        }
        Ok(out)
    }

    fn draft_batch_sampled(
        &mut self,
        model: &Qwen4Model,
        total_active_lanes: usize,
        extra_commits: &mut [BatchContextCommit<'_>],
        requests: &mut [Qwen4SampledDraftReq<'_>],
    ) -> Result<Vec<Option<dflash2::SampledDraftChain>>, GenerationError> {
        let block_size = self.drafter.config().block_size;
        let mut out = vec![None; total_active_lanes];
        if requests.is_empty() || block_size <= 1 {
            return Ok(out);
        }
        self.invalidate_draft_ahead()?;
        self.drain_pending_commit_fence()?;
        let _ = self.ensure_batch_scratch(model.device(), requests.len())?;
        let mask_id = self.mask_token_id;
        let lane_tokens: Vec<Vec<u32>> = requests
            .iter()
            .map(|req| {
                let mut v = vec![mask_id; block_size];
                v[0] = req.anchor;
                v
            })
            .collect();
        let max_steps: Vec<usize> = requests
            .iter()
            .map(|req| {
                self.max_proposals
                    .min(req.max_allowed)
                    .min(block_size.saturating_sub(1))
            })
            .collect();
        let cfgs: Vec<dflash2::DraftSampleConfig> = requests.iter().map(|req| req.cfg).collect();
        let vocab = borrow_qwen4_vocabulary(model);
        let chains = {
            let bs = self.batch_scratch.as_mut().expect("allocated above");
            let mut lane_subsets = Vec::with_capacity(requests.len());
            let mut batch_lanes: Vec<BatchDraftLane<'_>> = requests
                .iter_mut()
                .zip(lane_tokens.iter())
                .map(|(req, toks)| {
                    let pending_commit =
                        req.lane.pending_commit.take().map(|c| PendingCommitSpec {
                            slot_row_offset: c.slot_row_offset,
                            rows: c.rows,
                            rotary_base: c.rotary_base,
                        });
                    let leading = qwen_draft_vocab_leading_for_window(req.anchor, req.history, &[]);
                    lane_subsets.push(leading);
                    BatchDraftLane {
                        context: &mut req.lane.context,
                        pending_commit,
                        tokens: toks,
                        rotary_position: req.rotary_pos,
                        allow_vocab_subset: leading.is_some(),
                    }
                })
                .collect();
            self.drafter
                .set_next_batch_vocab_subset_leading(merge_qwen_draft_vocab_leading(lane_subsets));
            self.drafter
                .commit_and_draft_sampled_chains_batch(
                    bs,
                    Some(&self.qwen_capture),
                    extra_commits,
                    &mut batch_lanes,
                    &vocab,
                    &max_steps,
                    &cfgs,
                )
                .map_err(|e| GenerationError::Device(e.to_string()))?
        };
        for (req, chain) in requests.iter().zip(chains) {
            if chain.drafted() > 0 {
                out[req.active_idx] = Some(chain);
            }
        }
        Ok(out)
    }
}

struct Qwen4LookupFeedback {
    is_stochastic: bool,
    match_tokens: usize,
    proposals: Vec<u32>,
    agreements: Vec<LookupAgreement>,
}

impl Qwen4LookupFeedback {
    fn collect_observations(&self, emitted_tokens: &[u32]) -> Vec<LookupObservation> {
        let mut out = Vec::new();
        for (depth, (&proposed, &agreement)) in self
            .proposals
            .iter()
            .zip(self.agreements.iter())
            .enumerate()
        {
            let Some(&emitted) = emitted_tokens.get(depth) else {
                break;
            };
            let accepted = emitted == proposed;
            out.push(LookupObservation {
                is_stochastic: self.is_stochastic,
                match_tokens: self.match_tokens,
                depth,
                agreement,
                accepted,
            });
            if !accepted {
                break;
            }
        }
        out
    }
}

/// Convert a linear [`dflash2::SampledDraftChain`] into a 1-child-per-node
/// [`sampling::SpecTreeNode`] array so [`sampling::Sampler::encode_spec_tree_reject_rows`]
/// can execute the 2-dispatch fused `top_k <= 32` lossless rejection kernel
/// instead of the per-row radix-select loop.
fn sampled_chain_to_tree_nodes(
    chain: &dflash2::SampledDraftChain,
    step_base: u64,
) -> (Vec<sampling::SpecTreeNode>, Vec<u64>) {
    let k = chain.steps.len();
    let mut nodes = Vec::with_capacity(k + 1);
    let mut steps = Vec::with_capacity(k + 1);
    for (i, st) in chain.steps.iter().enumerate() {
        let cand_slot = st.cand_ids.iter().position(|&t| t == st.token).unwrap_or(0);
        let (cand_ids, cand_probs, slot) = if st.cand_ids.get(cand_slot) == Some(&st.token)
            && st
                .cand_probs
                .get(cand_slot)
                .is_some_and(|&p| p > 0.0 && p.is_finite())
        {
            (st.cand_ids.clone(), st.cand_probs.clone(), cand_slot)
        } else {
            (vec![st.token], vec![1.0], 0)
        };
        nodes.push(sampling::SpecTreeNode {
            cand_ids,
            children: vec![sampling::SpecTreeChild {
                child_row: i + 1,
                cand_slot: slot,
                cand_probs,
            }],
        });
        steps.push(step_base + i as u64);
    }
    nodes.push(sampling::SpecTreeNode {
        cand_ids: Vec::new(),
        children: Vec::new(),
    });
    steps.push(step_base + k as u64);
    (nodes, steps)
}

/// Resolve per-row outcomes from [`sampling::Sampler::read_spec_tree_reject_outcomes`]
/// along a linear [`dflash2::SampledDraftChain`] into the exact emitted tokens.
fn resolve_spec_tree_chain(
    chain: &dflash2::SampledDraftChain,
    outcomes: &[sampling::SpecTreeNodeOutcome],
    eos: &BTreeSet<u32>,
) -> Result<Vec<u32>, GenerationError> {
    let k = chain.steps.len();
    let mut emitted = Vec::with_capacity(k + 1);
    let mut node = 0usize;
    loop {
        let outcome = outcomes.get(node).ok_or_else(|| {
            GenerationError::Device("missing spec tree reject outcome".to_string())
        })?;
        match *outcome {
            sampling::SpecTreeNodeOutcome::AcceptedChild(next) => {
                let tok = chain
                    .steps
                    .get(node)
                    .ok_or_else(|| {
                        GenerationError::Device("accepted child out of chain range".to_string())
                    })?
                    .token;
                emitted.push(tok);
                if eos.contains(&tok) {
                    break;
                }
                node = next;
            }
            sampling::SpecTreeNodeOutcome::RejectedBonus(tok) => {
                emitted.push(tok);
                break;
            }
            sampling::SpecTreeNodeOutcome::NoCandidates => {
                return Err(GenerationError::Device(
                    "GPU speculative rejection sampling produced no surviving candidates"
                        .to_string(),
                ));
            }
        }
    }
    Ok(emitted)
}

struct Qwen4SampledDraftReq<'a> {
    active_idx: usize,
    lane: &'a mut Qwen4SpecLane,
    anchor: u32,
    rotary_pos: u64,
    history: &'a [u32],
    max_allowed: usize,
    cfg: dflash2::DraftSampleConfig,
}

type PendingThinkingClose = (u32, Vec<u32>);

// ---------------------------------------------------------------------------
// Active / prefilling lane state
// ---------------------------------------------------------------------------

struct PrefillingQwen4Job {
    job: Job,
    session: Qwen4Session,
    sampler: CpuSamplerState,
    gpu_sampler: sampling::Sampler,
    spec_lane: Option<Qwen4SpecLane>,
    lookup_index: AsyncLookupIndex,
    base_full_chunks: Vec<([u64; 2], Arc<QsaKvChunk>)>,
    shared_full_chunks: SharedFullChunks,
    streamer: Qwen4TextStreamer,
    prompt_tokens: Vec<u32>,
    cursor: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    pending_cache_creation_tokens: Option<Arc<AtomicUsize>>,
    checkpoint_depths: Vec<usize>,
    checkpoint_idx: usize,
    lcp_anchor: Option<usize>,
    max_tokens: Option<usize>,
    ignore_eos: bool,
    thinking_budget: Option<ThinkingBudgetState>,
    multimodal: Option<RenderedQwen4Multimodal>,
    enqueue_seq: u64,
    overtaken_count: usize,
}

impl PrefillingQwen4Job {
    fn effective_cache_creation_tokens(&self) -> usize {
        let pending = self
            .pending_cache_creation_tokens
            .as_ref()
            .map_or(0, |slot| slot.load(Ordering::Acquire));
        self.cache_creation_tokens.max(pending)
    }
}

struct ActiveQwen4Lane {
    lane_id: u64,
    job: Job,
    session: Qwen4Session,
    sampler: CpuSamplerState,
    gpu_sampler: sampling::Sampler,
    spec_lane: Option<Qwen4SpecLane>,
    lookup_index: AsyncLookupIndex,
    lookup_acceptance: LookupAcceptance,
    ema_pos_accepts: [f32; 15],
    ema_pos_trials: [f32; 15],
    last_tree_estimates: Option<[f32; 15]>,
    spec_stats: SpecRunStats,
    token_history: Vec<u32>,
    streamer: Qwen4TextStreamer,
    prompt_tokens_len: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    pending_cache_creation_tokens: Option<Arc<AtomicUsize>>,
    pending_token: u32,
    generated_tokens: usize,
    max_tokens: Option<usize>,
    ignore_eos: bool,
    thinking_budget: Option<ThinkingBudgetState>,
    rope_delta: i32,
}

impl ActiveQwen4Lane {
    fn next_position(&self) -> [i32; 3] {
        let p = (self.session.seq_len() as i32).saturating_add(self.rope_delta);
        [p, p, p]
    }

    fn remaining_budget_tokens(&self) -> Option<usize> {
        self.max_tokens
            .map(|limit| limit.saturating_sub(self.generated_tokens))
    }

    fn effective_cache_creation_tokens(&self) -> usize {
        let pending = self
            .pending_cache_creation_tokens
            .as_ref()
            .map_or(0, |slot| slot.load(Ordering::Acquire));
        self.cache_creation_tokens.max(pending)
    }

    fn needs_host_logits(&self, vocab_size: usize) -> bool {
        self.gpu_sampler.vocab_size() != vocab_size
    }
}

enum PrefillStepOutcome {
    StillPrefilling(Box<PrefillingQwen4Job>),
    ReadyToDecode(Box<ActiveQwen4Lane>),
    CompletedImmediately,
    Aborted,
}

type RenderedPromptHandoffCache = Arc<Mutex<VecDeque<([u64; 3], RenderedQwen4Prompt)>>>;
type SharedFullChunks = Arc<Mutex<Vec<([u64; 2], Arc<QsaKvChunk>)>>>;

/// Owned reusable GPU capture slot transferred between the scheduler thread and
/// `Qwen4CkptPersistWorker` via channels so no live session or drafter buffer
/// is ever shared across threads.
struct Qwen4CaptureSlot {
    gpu_cap: Qwen4GpuStateCapture,
    drafter_cap: Option<DrafterGpuStateCapture>,
}

struct PlannedGpuCheckpoint {
    depth: usize,
    row_end: usize,
    slot: Qwen4CaptureSlot,
    chunk_ids: Vec<[u64; 2]>,
    existing_full: Vec<([u64; 2], Arc<QsaKvChunk>)>,
    drafter_captured_on_gpu: bool,
}

#[allow(clippy::large_enum_variant)]
enum PendingCkptPayload {
    HostSnapshot {
        snap: Qwen4ChunkedSnapshot,
        gdn_i8: Option<Vec<GdnInt8SnapshotEntry>>,
        drafter_snap: Option<DrafterContextSnapshot>,
    },
    GpuCapture {
        slot: Qwen4CaptureSlot,
        host_meta: Qwen4GpuCaptureHostMeta,
        drafter_captured_on_gpu: bool,
        drafter_snap_fallback: Option<DrafterContextSnapshot>,
        shared_full_chunks: Option<SharedFullChunks>,
    },
}

struct PendingCkptPersistJob {
    job_id: u64,
    prefix_tokens: Arc<Vec<u32>>,
    payload: PendingCkptPayload,
    cached_state_format: CachedStateFormat,
    cached_tokens: usize,
    cache_creation_slot: Option<Arc<AtomicUsize>>,
}

/// Prefix-scoped in-flight gate for [`Qwen4CkptPersistWorker`].
///
/// Tracks the exact token prefixes currently queued or materializing on
/// `ckpt_worker` so request admission blocks ONLY when an in-flight checkpoint
/// shares at least `page_size` tokens past any already-hot prefix match.
#[derive(Default)]
struct Qwen4CkptInFlightState {
    next_id: u64,
    active: Vec<(u64, Arc<Vec<u32>>)>,
}

struct Qwen4CkptInFlightGate {
    state: Mutex<Qwen4CkptInFlightState>,
    cvar: Condvar,
}

const CHECKPOINT_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

impl Qwen4CkptInFlightGate {
    fn new() -> Self {
        Self {
            state: Mutex::new(Qwen4CkptInFlightState::default()),
            cvar: Condvar::new(),
        }
    }

    fn register(&self, prefix_tokens: Arc<Vec<u32>>) -> u64 {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.next_id = guard.next_id.wrapping_add(1);
        let id = guard.next_id;
        guard.active.push((id, prefix_tokens));
        id
    }

    fn finish(&self, job_id: u64) {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pos) = guard.active.iter().position(|(id, _)| *id == job_id) {
            guard.active.swap_remove(pos);
        }
        self.cvar.notify_all();
    }

    #[cfg(test)]
    fn wait_idle(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        while !guard.active.is_empty() {
            guard = self.cvar.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn wait_for_matching_prefix(
        &self,
        prompt_tokens: &[u32],
        page_size: usize,
        current_hot_depth: usize,
    ) {
        if !self.wait_for_matching_prefix_with_timeout(
            prompt_tokens,
            page_size,
            current_hot_depth,
            CHECKPOINT_WAIT_TIMEOUT,
        ) {
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = qwen4::MODEL_TYPE,
                "timed out waiting {:?} for in-flight prefix checkpoint; falling back to prefill",
                CHECKPOINT_WAIT_TIMEOUT
            );
        }
    }

    fn wait_for_matching_prefix_with_timeout(
        &self,
        prompt_tokens: &[u32],
        page_size: usize,
        current_hot_depth: usize,
        timeout: Duration,
    ) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        while guard.active.iter().any(|(_, in_flight_tokens)| {
            has_matching_prefix_overlap(
                in_flight_tokens,
                prompt_tokens,
                page_size,
                current_hot_depth,
            )
        }) {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            if remaining.is_zero() {
                return false;
            }
            let (next_guard, wait_res) = self
                .cvar
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|p| p.into_inner());
            guard = next_guard;
            if wait_res.timed_out() {
                let still_active = guard.active.iter().any(|(_, in_flight_tokens)| {
                    has_matching_prefix_overlap(
                        in_flight_tokens,
                        prompt_tokens,
                        page_size,
                        current_hot_depth,
                    )
                });
                return !still_active;
            }
        }
        true
    }
}

fn has_matching_prefix_overlap(
    in_flight_tokens: &[u32],
    prompt_tokens: &[u32],
    page_size: usize,
    current_hot_depth: usize,
) -> bool {
    let max_reusable = prompt_tokens.len().saturating_sub(1);
    let min_overlap = current_hot_depth.saturating_add(page_size.max(1));
    if max_reusable < min_overlap || in_flight_tokens.len() < min_overlap {
        return false;
    }
    prompt_tokens[..min_overlap] == in_flight_tokens[..min_overlap]
}

struct Qwen4CkptPersistWorker {
    tx: Option<Sender<PendingCkptPersistJob>>,
    in_flight: Arc<Qwen4CkptInFlightGate>,
    handle: Option<JoinHandle<()>>,
}

impl Qwen4CkptPersistWorker {
    fn spawn(
        prefix_cache: Arc<Mutex<Qwen4PrefixCache<Qwen4CachedCheckpoint>>>,
        slot_return_tx: Sender<Qwen4CaptureSlot>,
    ) -> Self {
        let (tx, rx) = mpsc::channel::<PendingCkptPersistJob>();
        let in_flight = Arc::new(Qwen4CkptInFlightGate::new());
        let worker_in_flight = Arc::clone(&in_flight);
        let handle = std::thread::Builder::new()
            .name("genie-q4-ckpt-persist".to_string())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let job_id = job.job_id;
                    let run_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let depth = job.prefix_tokens.len();
                        let materialized = match job.payload {
                            PendingCkptPayload::HostSnapshot {
                                snap,
                                gdn_i8,
                                drafter_snap,
                            } => Ok((snap, gdn_i8, drafter_snap, None, None)),
                            PendingCkptPayload::GpuCapture {
                                slot,
                                host_meta,
                                drafter_captured_on_gpu,
                                drafter_snap_fallback,
                                shared_full_chunks,
                            } => {
                                struct SlotReturnGuard<'a> {
                                    slot: Option<Qwen4CaptureSlot>,
                                    tx: &'a mpsc::Sender<Qwen4CaptureSlot>,
                                }
                                impl Drop for SlotReturnGuard<'_> {
                                    fn drop(&mut self) {
                                        if let Some(slot) = self.slot.take() {
                                            let _ = self.tx.send(slot);
                                        }
                                    }
                                }
                                let mut slot_guard = SlotReturnGuard {
                                    slot: Some(slot),
                                    tx: &slot_return_tx,
                                };
                                let res = slot_guard
                                    .slot
                                    .as_ref()
                                    .expect("slot present before return")
                                    .gpu_cap
                                    .materialize_chunked(&host_meta)
                                    .and_then(|(snap, gdn_i8)| {
                                        let drafter_snap = if drafter_captured_on_gpu {
                                            let Some(dcap) = slot_guard
                                                .slot
                                                .as_ref()
                                                .and_then(|s| s.drafter_cap.as_ref())
                                            else {
                                                return Err(Qwen4ModelError::InvalidSession(
                                                    "missing drafter GPU capture slot".to_owned(),
                                                ));
                                            };
                                            let dsnap = dcap.materialize().map_err(|err| {
                                                Qwen4ModelError::InvalidSnapshot(err.to_string())
                                            })?;
                                            Some(dsnap)
                                        } else {
                                            drafter_snap_fallback
                                        };
                                        Ok((snap, gdn_i8, drafter_snap))
                                    });
                                match res {
                                    Ok((snap, gdn_i8, drafter_snap)) => Ok((
                                        snap,
                                        gdn_i8,
                                        drafter_snap,
                                        slot_guard.slot.take(),
                                        shared_full_chunks,
                                    )),
                                    Err(_) => Err(()),
                                }
                            }
                        };
                        if let Ok((snap, gdn_i8, drafter_snap, returned_slot, shared_full_chunks)) =
                            materialized
                        {
                            if let Some(shared) = shared_full_chunks {
                                let mut guard = shared.lock().unwrap_or_else(|p| p.into_inner());
                                if snap.full_chunks.len() > guard.len() {
                                    *guard = snap.full_chunks.clone();
                                }
                            }
                            if let Some(slot) = returned_slot {
                                let _ = slot_return_tx.send(slot);
                            }
                            let ckpt = match gdn_i8 {
                                Some(gdn_i8) => Qwen4CachedCheckpoint::from_gpu_i8_parts(
                                    snap,
                                    gdn_i8,
                                    drafter_snap,
                                ),
                                None => Qwen4CachedCheckpoint::from_parts(
                                    snap,
                                    job.cached_state_format,
                                    drafter_snap,
                                ),
                            };
                            let tokens_owned = Arc::unwrap_or_clone(job.prefix_tokens);
                            let inserted = {
                                let mut cache =
                                    prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
                                cache.insert(tokens_owned, Arc::new(ckpt))
                            };
                            if inserted {
                                if let Some(slot) = job.cache_creation_slot {
                                    slot.fetch_max(
                                        depth.saturating_sub(job.cached_tokens),
                                        Ordering::Release,
                                    );
                                }
                            }
                        }
                    }));
                    if let Err(payload) = run_res {
                        let panic_msg = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("non-string panic payload");
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = qwen4::MODEL_TYPE,
                            "checkpoint persist job {job_id} panicked ({panic_msg}); releasing in-flight gate"
                        );
                    }
                    worker_in_flight.finish(job_id);
                }
            })
            .ok();
        Self {
            tx: handle.as_ref().map(|_| tx),
            in_flight,
            handle,
        }
    }

    fn in_flight_gate(&self) -> Arc<Qwen4CkptInFlightGate> {
        Arc::clone(&self.in_flight)
    }

    fn submit(&self, mut job: PendingCkptPersistJob) -> Result<(), Box<PendingCkptPersistJob>> {
        let Some(tx) = &self.tx else {
            return Err(Box::new(job));
        };
        let job_id = self.in_flight.register(Arc::clone(&job.prefix_tokens));
        job.job_id = job_id;
        if let Err(err) = tx.send(job) {
            self.in_flight.finish(job_id);
            return Err(Box::new(err.0));
        }
        Ok(())
    }

    #[cfg(test)]
    fn wait_idle(&self) {
        self.in_flight.wait_idle();
    }

    fn wait_for_matching_prefix(
        &self,
        prompt_tokens: &[u32],
        page_size: usize,
        current_hot_depth: usize,
    ) {
        self.in_flight
            .wait_for_matching_prefix(prompt_tokens, page_size, current_hot_depth);
    }
}

impl Drop for Qwen4CkptPersistWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

struct AsyncAdmitInput {
    job: Job,
    enqueue_seq: u64,
}

struct PreparedQwen4Admission {
    job: Job,
    enqueue_seq: u64,
    rendered: RenderedQwen4Prompt,
    page_size: usize,
    maybe_hit: Option<(usize, Arc<Qwen4CachedCheckpoint>)>,
    lcp_anchor: Option<usize>,
    render_ms: f64,
    match_ms: f64,
}

enum AsyncAdmitOutput {
    Ready(Box<PreparedQwen4Admission>),
    FinishedOrFailed(Box<Job>),
}

enum AsyncAdmitEnqueueOutcome {
    Queued,
    AttachedSync(Box<PrefillingQwen4Job>),
    Dropped,
}

struct Qwen4AdmissionWorker {
    req_tx: Option<Sender<AsyncAdmitInput>>,
    ready_rx: Receiver<AsyncAdmitOutput>,
    handle: Option<JoinHandle<()>>,
}

impl Qwen4AdmissionWorker {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        tokenizer: Arc<Qwen4Tokenizer>,
        template: Arc<Qwen4ChatTemplate>,
        config: Arc<Qwen4Config>,
        context: usize,
        max_images: usize,
        rendered_prompt_cache: RenderedPromptHandoffCache,
        rendered_token_cache: Arc<Mutex<Qwen4RenderedPromptTokenCache>>,
        prefix_cache: Option<Arc<Mutex<Qwen4PrefixCache<Qwen4CachedCheckpoint>>>>,
        ckpt_in_flight: Option<Arc<Qwen4CkptInFlightGate>>,
    ) -> Self {
        let (req_tx, req_rx) = mpsc::channel::<AsyncAdmitInput>();
        let (ready_tx, ready_rx) = mpsc::channel::<AsyncAdmitOutput>();
        let handle = std::thread::Builder::new()
            .name("genie-q4-admit".to_string())
            .spawn(move || {
                while let Ok(input) = req_rx.recv() {
                    let job = input.job;
                    if job.is_cancelled() {
                        job.finish(Outcome::new(FinishReason::Cancelled, 0, 0, None));
                        let _ = ready_tx.send(AsyncAdmitOutput::FinishedOrFailed(Box::new(job)));
                        continue;
                    }
                    let render_t0 = Instant::now();
                    let cached_rendered = text_prompt_fingerprint(&job.request).and_then(|fp| {
                        let mut guard = rendered_prompt_cache
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        let pos = guard.iter().position(|(k, _)| *k == fp)?;
                        guard.remove(pos).map(|(_, rendered)| rendered)
                    });
                    let rendered = match cached_rendered {
                        Some(rendered) => rendered,
                        None => match render_qwen4_prompt(
                            &tokenizer,
                            &template,
                            None,
                            &config,
                            &job.request,
                            Some(&rendered_token_cache),
                            max_images,
                            context,
                        ) {
                            Ok(rendered) => rendered,
                            Err(err) => {
                                job.fail(err);
                                let _ = ready_tx
                                    .send(AsyncAdmitOutput::FinishedOrFailed(Box::new(job)));
                                continue;
                            }
                        },
                    };
                    let render_ms = render_t0.elapsed().as_secs_f64() * 1_000.0;
                    let prompt_len = rendered.tokens.len();
                    if prompt_len == 0 {
                        job.fail(invalid("rendered prompt produced zero tokens"));
                        let _ = ready_tx.send(AsyncAdmitOutput::FinishedOrFailed(Box::new(job)));
                        continue;
                    }
                    if prompt_len > context {
                        job.fail(GenerationError::PromptTooLong {
                            prompt_tokens: prompt_len,
                            context,
                        });
                        let _ = ready_tx.send(AsyncAdmitOutput::FinishedOrFailed(Box::new(job)));
                        continue;
                    }
                    if job.request.max_tokens == Some(0) {
                        job.finish(Outcome::new(FinishReason::MaxTokens, prompt_len, 0, None));
                        let _ = ready_tx.send(AsyncAdmitOutput::FinishedOrFailed(Box::new(job)));
                        continue;
                    }
                    job.mark_admitted();

                    let match_t0 = Instant::now();
                    let (page_size, maybe_hit, lcp_anchor) = if rendered.multimodal.is_none() {
                        if let Some(cache_mtx) = &prefix_cache {
                            if let Some(gate) = &ckpt_in_flight {
                                let (ps, hot_depth) = {
                                    let cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                                    (
                                        cache.page_size,
                                        cache.probe_affinity(&rendered.tokens).matched_tokens,
                                    )
                                };
                                gate.wait_for_matching_prefix(&rendered.tokens, ps, hot_depth);
                            }
                            let matched = match_longest_unlocked(cache_mtx, &rendered.tokens);
                            (matched.page_size, matched.hit, matched.lcp_anchor)
                        } else {
                            (0, None, None)
                        }
                    } else {
                        (0, None, None)
                    };
                    let match_ms = match_t0.elapsed().as_secs_f64() * 1_000.0;
                    if ready_tx
                        .send(AsyncAdmitOutput::Ready(Box::new(PreparedQwen4Admission {
                            job,
                            enqueue_seq: input.enqueue_seq,
                            rendered,
                            page_size,
                            maybe_hit,
                            lcp_anchor,
                            render_ms,
                            match_ms,
                        })))
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .ok();
        Self {
            req_tx: handle.as_ref().map(|_| req_tx),
            ready_rx,
            handle,
        }
    }

    fn submit(&self, input: AsyncAdmitInput) -> Result<(), Box<AsyncAdmitInput>> {
        let Some(tx) = &self.req_tx else {
            return Err(Box::new(input));
        };
        tx.send(input).map_err(|err| Box::new(err.0))
    }

    fn try_recv(&self) -> Result<AsyncAdmitOutput, TryRecvError> {
        self.ready_rx.try_recv()
    }

    fn recv(&self) -> Option<AsyncAdmitOutput> {
        self.ready_rx.recv().ok()
    }
}

impl Drop for Qwen4AdmissionWorker {
    fn drop(&mut self) {
        self.req_tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Qwen4Resident
// ---------------------------------------------------------------------------

pub(crate) struct Qwen4Resident {
    // Background workers are declared before `prefix_cache` so Rust drops and
    // joins them cleanly before `Qwen4PrefixCache` shuts down its cold tier.
    admit_worker: Qwen4AdmissionWorker,
    ckpt_worker: Option<Qwen4CkptPersistWorker>,
    tokenizer: Arc<Qwen4Tokenizer>,
    template: Arc<Qwen4ChatTemplate>,
    model: Qwen4Model,
    free_sessions: Vec<Qwen4Session>,
    free_spec_lanes: Vec<Qwen4SpecLane>,
    free_gpu_samplers: Vec<sampling::Sampler>,
    speculator: Option<Qwen4Speculator>,
    capture_slot_pool: Vec<Qwen4CaptureSlot>,
    capture_slot_return_rx: Option<Receiver<Qwen4CaptureSlot>>,
    capture_slots_allocated: usize,
    capture_slot_cap: usize,
    cached_state_format: CachedStateFormat,
    prefix_cache: Option<Arc<Mutex<Qwen4PrefixCache<Qwen4CachedCheckpoint>>>>,
    prefix_cache_ns_hash: Option<u64>,
    prefix_cache_has_cold_tier: bool,
    cold_chunk_store: Option<Arc<Qwen4ColdChunkStore>>,
    expert_hotset: Option<ExpertHotsetTracker>,
    planned_uma_bytes: u64,
    /// Configured host-RAM Clock-LRU byte budget for GGUF `IQ4_NL` PLE (`0` on SafeTensors).
    ple_host_cache_budget_bytes: usize,
    /// Small handoff cache (`<= 4` text-only prompts) between `prefix_affinity`
    /// and `admit_job` so 100K prompts are BPE-tokenized once instead of twice.
    rendered_prompt_cache: RenderedPromptHandoffCache,
    /// Incremental rendered-prompt token cache split at `<|im_end|>` boundaries
    /// so multi-turn continuations only tokenize the newly appended turn suffix.
    rendered_token_cache: Arc<Mutex<Qwen4RenderedPromptTokenCache>>,
    /// Bounded LRU of prompt-only [`LookupIndex`] snapshots (`<= 4`) so multi-turn
    /// continuations incrementally extend only the newly appended delta tokens in
    /// `< 1 ms` and have suffix lookup ready from Round 0.
    prompt_lookup_cache: VecDeque<LookupIndex>,
    memory_guard: MemoryGuard,
    eos: BTreeSet<u32>,
    thinking_boundary: Option<ThinkingBoundary>,
    startup_overrides: SamplingOverrides,
    model_sampling: SamplingOverrides,
    prefill_tracker: PrefillLatencyTracker,
    time_debt: TimeDebtController,
    info: EngineInfo,
    max_images: usize,
    next_prefill_enqueue_seq: u64,
    next_lane_id: u64,
    spec_total_cycles: u64,
    spec_total_emitted: u64,
    disable_async_schedule: bool,
    mask_eos_on_ignore_eos: bool,
    #[cfg(test)]
    decode_forward_count: usize,
    #[cfg(test)]
    speculative_batch_steps: usize,
    #[cfg(test)]
    spec_1sync_steps: usize,
    #[cfg(test)]
    spec_2sync_steps: usize,
    #[cfg(test)]
    spec_split_pipeline_flushes: usize,
    #[cfg(test)]
    single_graph_prefill_chunks: usize,
    #[cfg(test)]
    gpu_state_capture_checkpoints: usize,
    #[cfg(test)]
    async_gpu_ckpt_handoffs: usize,
    #[cfg(test)]
    sched_trace: Vec<&'static str>,
    #[cfg(all(test, feature = "device-tests"))]
    resolved_layout_tag: Option<String>,
    #[cfg(all(test, feature = "device-tests"))]
    compiled_dflash_kernels: bool,
}

pub(crate) fn load_qwen4_with_pressure_and_options(
    directory: &Path,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<Box<dyn Resident>, EngineError> {
    let resident = load_qwen4_resident(directory, config, cold, pressure, options)?;
    Ok(Box::new(resident))
}

pub(crate) fn load_qwen4_resident(
    directory: &Path,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<Qwen4Resident, EngineError> {
    let is_gguf = !qwen4::config::is_qwen4_directory(directory)
        && is_qwen4_gguf_path(directory, &config.extra_gguf_shards);

    let (
        mut qwen4_cfg,
        tokenizer,
        template,
        safetensors_weights,
        gguf_weights,
        resolved_mmproj,
        gguf_ns_ctx,
        model_key,
        weights_key,
    ) = if is_gguf {
        let weights = Qwen4GgufWeights::open_with_auxiliary(directory, &config.extra_gguf_shards)
            .map_err(|err| EngineError::Model(format!("qwen4 gguf weights: {err}")))?;
        let cfg = weights.config().clone();
        let vocab_size = cfg.text.vocab_size;

        config
            .overrides
            .validate_banned("EngineConfig.overrides", vocab_size)
            .map_err(|err| EngineError::InvalidConfig(err.to_string()))?;

        let tokenizer = Qwen4Tokenizer::from_gguf_shard_set(weights.shards())
            .map_err(|err| EngineError::Model(format!("qwen4 gguf tokenizer: {err}")))?;
        let template = Qwen4ChatTemplate::from_gguf_shard_set(weights.shards())
            .unwrap_or_else(|_| Qwen4ChatTemplate::default_template());
        let resolved_mmproj =
            resolve_qwen4_gguf_mmproj(weights.source_path(), cfg.text.hidden_size, config)?;
        let format_summary = weights
            .collect_ggml_formats()
            .map_err(|err| EngineError::Model(format!("qwen4 gguf formats: {err}")))?;
        let primary_shard_name = weights
            .backbone_shard_paths()
            .first()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("shard0.gguf")
            .to_string();
        let mmproj_tag = match &resolved_mmproj {
            ResolvedQwen4Mmproj::Selected {
                metadata,
                fingerprint,
                ..
            } => format!(
                "mmproj={}/{fingerprint}/vd={}x{}x{}",
                metadata.precision.name(),
                metadata.embedding_length,
                metadata.block_count,
                metadata.projection_dim,
            ),
            ResolvedQwen4Mmproj::Disabled(_) => "mmproj=off".to_string(),
        };
        let ple_tag = format_gguf_ple_namespace_tag(
            weights.ple_format(),
            weights
                .ple_tensor()
                .is_some_and(|t| !weights.backbone_shard_paths().iter().any(|p| p == &t.path)),
        );
        let gguf_ns_ctx = Qwen4GgufNamespaceContext {
            primary_shard_name,
            quant_summary: format_gguf_quant_summary(&format_summary),
            ple_tag,
            mmproj_tag,
        };
        let model_key = format!("{GGUF_ARCHITECTURE}/{}", cfg.text.num_hidden_layers);
        let weights_key = derive_qwen4_gguf_weights_key(&weights);
        (
            cfg,
            tokenizer,
            template,
            None,
            Some(weights),
            Some(resolved_mmproj),
            Some(gguf_ns_ctx),
            model_key,
            weights_key,
        )
    } else {
        let cfg = Qwen4Config::from_dir(directory)
            .map_err(|err| EngineError::Model(format!("qwen4 config: {err}")))?;
        let vocab_size = cfg.text.vocab_size;

        config
            .overrides
            .validate_banned("EngineConfig.overrides", vocab_size)
            .map_err(|err| EngineError::InvalidConfig(err.to_string()))?;

        let tokenizer = Qwen4Tokenizer::open_dir(directory)
            .map_err(|err| EngineError::Model(format!("qwen4 tokenizer: {err}")))?;
        let template = Qwen4ChatTemplate::open_dir(directory)
            .unwrap_or_else(|_| Qwen4ChatTemplate::default_template());
        let weights =
            Qwen4Weights::open(directory).map_err(|err| EngineError::Model(err.to_string()))?;
        let model_key = format!("{MODEL_TYPE}/{}", cfg.text.num_hidden_layers);
        let weights_key = weights.weight_identity().to_string();
        (
            cfg,
            tokenizer,
            template,
            Some(weights),
            None,
            None,
            None,
            model_key,
            weights_key,
        )
    };
    let vocab_size = qwen4_cfg.text.vocab_size;

    let mut eos: BTreeSet<u32> = qwen4_cfg.eos_token_ids.iter().copied().collect();
    eos.extend(qwen4_cfg.text.eos_token_ids.iter().copied());
    if let Some(id) = tokenizer.id_of(TOK_IM_END) {
        eos.insert(id);
    }
    if let Some(id) = tokenizer.id_of(TOK_ENDOFTEXT) {
        eos.insert(id);
    }

    let model_sampling = if config.ignore_model_generation_config || is_gguf {
        SamplingOverrides::default()
    } else {
        read_generation_sampling_overrides(directory)
    };

    let open_id = tokenizer.id_of(TOK_THINK_OPEN);
    let close_id = tokenizer.id_of(TOK_THINK_CLOSE);
    let close_inject = tokenizer
        .encode(&format!("\n{TOK_THINK_CLOSE}\n\n"))
        .unwrap_or_default();
    let thinking_boundary = ThinkingBoundary::from_qwen4(open_id, close_id, close_inject);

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
            admission_total_bytes: (MAX_QWEN4_PREFIX_CACHE_BYTES as u64) * 2,
            admission_session_bytes: MAX_QWEN4_PREFIX_CACHE_BYTES as u64,
            salt: "qwen4".to_string(),
            cold_dir: Some(cold_cfg.root),
            cold_disk_quota: Some(cold_cfg.disk_quota),
        }),
        (None, None) => None,
    };

    let startup_hotset = if !matches!(
        options.expert_residency,
        ExpertResidencyPolicy::ForceResident
    ) {
        effective_prefix_cfg.as_ref().and_then(|pcfg| {
            let base_root = pcfg.cold_dir.as_deref()?;
            let mut drafter_tags: Vec<String> = Vec::new();
            if !options.disable_speculative {
                if let Some(spec_cfg) = config.speculative.as_ref() {
                    if let Ok(drafter) = Drafter::open(&spec_cfg.drafter) {
                        let dcfg = drafter.config();
                        let label = if dcfg.quant.is_unquantized() {
                            "dflash2-bf16"
                        } else {
                            "dflash2-fp8"
                        };
                        let ids_str = dcfg
                            .target_layer_ids
                            .iter()
                            .map(usize::to_string)
                            .collect::<Vec<_>>()
                            .join(",");
                        drafter_tags.push(format!(
                            "{label}:L{}:B{}:W{}:C{}:T[{ids_str}]",
                            dcfg.num_hidden_layers,
                            dcfg.block_size,
                            dcfg.sliding_window,
                            u8::from(dcfg.is_causal),
                        ));
                    }
                }
            }
            drafter_tags.push("none".to_string());
            let mut scoped_roots = Vec::with_capacity(drafter_tags.len() * 2);
            for tag in &drafter_tags {
                for idx_fmt in [QsaIndexerFormat::Bf16, QsaIndexerFormat::Fp32] {
                    let layout_tag = qwen4_layout_tag(
                        &qwen4_cfg,
                        config.kv_format,
                        idx_fmt,
                        options.cached_state_format,
                        tag,
                        pcfg.page_size,
                        gguf_ns_ctx.as_ref(),
                    );
                    let ns =
                        Namespace::new(&model_key, &weights_key, &layout_tag).with_salt(&pcfg.salt);
                    scoped_roots.push(base_root.join(NamespaceDigest::of(&ns).as_hex()));
                }
            }
            load_startup_hotset_profile(
                options.expert_residency,
                Some(base_root),
                &scoped_roots,
                &weights_key,
                qwen4_cfg.text.num_hidden_layers,
                qwen4_cfg.text.num_experts,
                qwen4_cfg.text.num_experts_per_tok,
            )
        })
    } else {
        None
    };

    let mut precheck_drafter_skipped = false;
    let (mut model, compiled_dflash_kernels, pre_open_ple_budget) = if let Some(weights) =
        gguf_weights
    {
        let single_ckpt_bytes = qwen4_full_context_checkpoint_bytes(
            &qwen4_cfg,
            config.context,
            config.kv_format,
            options.cached_state_format,
            None,
        );
        let probe_device = metal::nn::Device::open(&[]).ok();
        let probe_working_set = probe_device
            .as_ref()
            .map_or(0, metal::nn::Device::recommended_max_working_set_bytes);
        let probe_tier = probe_device
            .as_ref()
            .map_or(metal::nn::HardwareTier::TensorOps, |d| {
                metal::nn::HardwareTier::from_device(d)
            });
        drop(probe_device);
        let mmproj_file_bytes = match resolved_mmproj.as_ref() {
            Some(ResolvedQwen4Mmproj::Selected { path, .. }) => {
                fs::metadata(path).map_or(0, |m| m.len())
            }
            _ => 0,
        };
        let non_expert_bytes = match options.expert_residency {
            ExpertResidencyPolicy::CappedBytes(_) => weights
                .build_expert_disk_index()
                .map(|layers| weights.non_expert_weight_bytes_from_index(&layers) as u64)
                .unwrap_or(0),
            _ => 0,
        };
        let initial_weight_estimate = estimate_pre_open_qwen4_gguf_gpu_bytes(
            options.expert_residency,
            weights.gpu_weight_bytes(),
            non_expert_bytes,
            mmproj_file_bytes,
            probe_working_set,
        );
        let pre_open_budgets = compute_qwen4_gguf_uma_budgets(
            probe_working_set,
            initial_weight_estimate,
            single_ckpt_bytes,
            config.max_concurrency,
            weights.ple_disk_bytes(),
            effective_prefix_cfg.as_ref(),
        );
        let runtime_options = Qwen4RuntimeOptions::default()
            .with_kv_format(config.kv_format)
            .with_activation_format(config.activation_format)
            .with_disable_async_schedule(options.disable_async_schedule)
            .with_expert_residency(options.expert_residency)
            .with_auto_expert_pool_cap_bytes(options.auto_expert_pool_cap_bytes)
            .with_load_vision(!config.disable_vision)
            .with_ple_host_cache_bytes(pre_open_budgets.ple_host_cache_bytes);

        let mut extra_kernels: Vec<&'static str> = sampling::KERNELS.to_vec();
        let mut want_dflash_kernels = false;
        if !options.disable_speculative {
            if let Some(spec_cfg) = config.speculative.as_ref() {
                let precheck = Drafter::open(&spec_cfg.drafter)
                    .and_then(|d| {
                        d.validate_against_target(
                            qwen4_cfg.text.num_hidden_layers,
                            qwen4_cfg.text.hidden_size,
                            qwen4_cfg.text.vocab_size,
                        )
                        .map(|()| d)
                    })
                    .map_err(|e| EngineError::Model(e.to_string()));
                match precheck {
                    Ok(_) => {
                        let vocab_desc = weights
                            .vocabulary_descriptor()
                            .map_err(|err| EngineError::Model(err.to_string()))?;
                        let embed_fmt = match vocab_desc.embed.dtype {
                            Qwen4GgufVocabDtype::Ggml(fmt) => Some(fmt),
                            Qwen4GgufVocabDtype::Bf16 | Qwen4GgufVocabDtype::F32 => None,
                        };
                        let head_fmt = match vocab_desc.head.dtype {
                            Qwen4GgufVocabDtype::Ggml(fmt) => Some(fmt),
                            Qwen4GgufVocabDtype::Bf16 | Qwen4GgufVocabDtype::F32 => None,
                        };
                        for &k in required_dflash2_kernels(embed_fmt, head_fmt, probe_tier)
                                .iter()
                                .chain(metal::nn::DRAFT_SELECT_TREE_KERNELS.iter())
                                .chain(
                                    [
                                        metal::dflash::DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL,
                                        metal::dflash::DRAFT_ATTENTION_SPLIT_REDUCE_HD128_KERNEL,
                                    ]
                                    .iter(),
                                )
                            {
                                if !extra_kernels.contains(&k) {
                                    extra_kernels.push(k);
                                }
                            }
                        want_dflash_kernels = true;
                    }
                    Err(err) if spec_cfg.fail_open => {
                        metal::log_warn!(
                            metal::log::LogDomain::Speculative,
                            model = GGUF_ARCHITECTURE,
                            "drafter skipped: {err}"
                        );
                        precheck_drafter_skipped = true;
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        let mmproj_path_arg = match resolved_mmproj.as_ref() {
            Some(ResolvedQwen4Mmproj::Selected { path, .. }) => Some(path.as_path()),
            _ => None,
        };
        let model = Qwen4Model::from_gguf_weights_with_kernels_and_hotset(
            &weights,
            mmproj_path_arg,
            runtime_options,
            &extra_kernels,
            startup_hotset.as_ref(),
        )
        .map_err(|err| match err {
            Qwen4ModelError::Gpu(g) => EngineError::Device(g.to_string()),
            other => EngineError::Model(other.to_string()),
        })?;
        drop(weights);
        qwen4_cfg = model.config().clone();
        (
            model,
            want_dflash_kernels,
            pre_open_budgets.ple_host_cache_bytes,
        )
    } else {
        let weights = safetensors_weights.expect("SafeTensors weights opened above");
        let runtime_options = Qwen4RuntimeOptions::default()
            .with_kv_format(config.kv_format)
            .with_activation_format(config.activation_format)
            .with_disable_async_schedule(options.disable_async_schedule)
            .with_expert_residency(options.expert_residency)
            .with_auto_expert_pool_cap_bytes(options.auto_expert_pool_cap_bytes);
        let mut extra_kernels = Vec::with_capacity(
            STANDALONE_DRAFTER_KERNELS.len()
                + metal::nn::DRAFT_SELECT_TREE_KERNELS.len()
                + sampling::KERNELS.len()
                + 2,
        );
        extra_kernels.extend_from_slice(STANDALONE_DRAFTER_KERNELS);
        extra_kernels.push(metal::dflash::DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL);
        extra_kernels.push(metal::dflash::DRAFT_ATTENTION_SPLIT_REDUCE_HD128_KERNEL);
        extra_kernels.extend_from_slice(metal::nn::DRAFT_SELECT_TREE_KERNELS);
        extra_kernels.extend_from_slice(sampling::KERNELS);
        let model = Qwen4Model::from_weights_with_kernels_and_hotset(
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
        (model, true, 0usize)
    };
    #[cfg(not(all(test, feature = "device-tests")))]
    let _ = compiled_dflash_kernels;

    let initial_session = model
        .create_session(config.context)
        .map_err(|err| EngineError::Device(err.to_string()))?;
    let initial_gpu_sampler = sampling::Sampler::new(model.device(), vocab_size)
        .map_err(|err| EngineError::Device(err.to_string()))?;

    let mut drafter_skipped = precheck_drafter_skipped;
    let speculator = if options.disable_speculative || precheck_drafter_skipped {
        None
    } else if let Some(spec_cfg) = &config.speculative {
        let model_label = if is_gguf {
            GGUF_ARCHITECTURE
        } else {
            qwen4::MODEL_TYPE
        };
        match Qwen4Speculator::open(
            &mut model,
            &qwen4_cfg,
            spec_cfg,
            config.context,
            config.max_concurrency,
        ) {
            Ok(spec) => {
                metal::log_debug!(
                    metal::log::LogDomain::Speculative,
                    model = model_label,
                    "drafter loaded (drafter={}, block_size={}, capture={:?}, causal={})",
                    spec.drafter_label,
                    spec.drafter.config().block_size,
                    spec.drafter.config().target_layer_ids,
                    spec.drafter.config().is_causal,
                );
                Some(spec)
            }
            Err(err) if spec_cfg.fail_open => {
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = model_label,
                    "drafter skipped: {err}"
                );
                model.set_external_capture_enabled(false);
                drafter_skipped = true;
                None
            }
            Err(err) => return Err(err),
        }
    } else {
        None
    };
    let initial_spec_lanes = match &speculator {
        Some(spec) => vec![spec
            .new_lane(model.device())
            .map_err(|e| EngineError::Device(e.to_string()))?],
        None => Vec::new(),
    };

    let resident_stats = model.resident_bytes();
    let working_set_u64 = model.device().recommended_max_working_set_bytes();
    let working_set = usize::try_from(working_set_u64).unwrap_or(usize::MAX);
    // Explicitly exclude `ple_disk_bytes` from GPU UMA prefix-cache budgeting!
    let gpu_resident = usize::try_from(resident_stats.gpu_total()).unwrap_or(usize::MAX);
    let single_ckpt_bytes = qwen4_full_context_checkpoint_bytes(
        &qwen4_cfg,
        config.context,
        config.kv_format,
        options.cached_state_format,
        speculator.as_ref().map(|s| s.drafter.geometry()).as_ref(),
    );
    let (uma_remaining, uma_safe_cap, ple_host_budget_bytes) = if is_gguf {
        let budgets = compute_qwen4_gguf_uma_budgets(
            working_set_u64,
            resident_stats.gpu_total(),
            single_ckpt_bytes,
            config.max_concurrency,
            resident_stats.ple_disk_bytes,
            effective_prefix_cfg.as_ref(),
        );
        if budgets.ple_host_cache_bytes < pre_open_ple_budget {
            let _ = model.shrink_ple_host_cache_to_bytes(budgets.ple_host_cache_bytes);
        }
        (
            budgets.uma_remaining_bytes,
            budgets.hot_prefix_bytes,
            model.ple_host_cache_budget_bytes(),
        )
    } else {
        let uma_remaining = working_set.saturating_sub(gpu_resident);
        // Size hot RAM from real full-context checkpoint geometry (`single_ckpt_bytes *
        // (max_concurrency + 1)`) for BOTH `cold_tier_active == true` and `false`,
        // clamped to `[512 MiB, uma_remaining / 4]` so 8K workloads do not bloat RSS to
        // 7.4 GiB while 128K workloads scale smoothly up to 25% of post-weight UMA headroom.
        let uma_safe_cap =
            qwen4_auto_hot_budget_bytes(single_ckpt_bytes, config.max_concurrency, uma_remaining);
        (uma_remaining, uma_safe_cap, 0usize)
    };

    let drafter_tag = speculator
        .as_ref()
        .map_or("none", |s| s.drafter_tag.as_str());
    let resolved_layout_tag = effective_prefix_cfg.as_ref().map(|pcfg| {
        qwen4_layout_tag(
            &qwen4_cfg,
            config.kv_format,
            model.indexer_format(),
            options.cached_state_format,
            drafter_tag,
            pcfg.page_size,
            gguf_ns_ctx.as_ref(),
        )
    });

    let prefix_cache = match (&effective_prefix_cfg, resolved_layout_tag.as_deref()) {
        (Some(pcfg), Some(layout_tag)) => {
            let cache = match Qwen4PrefixCache::<Qwen4CachedCheckpoint>::open(
                pcfg,
                &model_key,
                &weights_key,
                layout_tag,
                Some(uma_safe_cap),
            ) {
                Ok(cache) => cache,
                Err(Qwen4PrefixOpenError::Cold(cold_err))
                    if options.cold_dir_optional && pcfg.cold_dir.is_some() =>
                {
                    if let Some(dir) = &pcfg.cold_dir {
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = if is_gguf { GGUF_ARCHITECTURE } else { qwen4::MODEL_TYPE },
                            "default cold prefix cache '{}' unavailable ({cold_err}); continuing with hot tier only",
                            dir.display()
                        );
                    }
                    let mut fallback = pcfg.clone();
                    fallback.cold_dir = None;
                    fallback.cold_disk_quota = None;
                    Qwen4PrefixCache::<Qwen4CachedCheckpoint>::open(
                        &fallback,
                        &model_key,
                        &weights_key,
                        layout_tag,
                        Some(uma_safe_cap),
                    )
                    .map_err(|err| EngineError::InvalidConfig(err.to_string()))?
                }
                Err(Qwen4PrefixOpenError::Cold(cold_err)) => {
                    return Err(EngineError::Model(format!(
                        "the cold tier refused an operation: {cold_err}"
                    )));
                }
                Err(Qwen4PrefixOpenError::InvalidConfig(msg)) => {
                    return Err(EngineError::InvalidConfig(msg));
                }
            };
            Some(Arc::new(Mutex::new(cache)))
        }
        _ => None,
    };

    let full_attention_layers = qwen4_cfg
        .text
        .layer_types
        .iter()
        .filter(|t| matches!(t, Qwen4LayerType::QwenSparseAttention))
        .count();

    let info = EngineInfo {
        hidden_size: qwen4_cfg.text.hidden_size,
        num_hidden_layers: qwen4_cfg.text.num_hidden_layers,
        full_attention_layers,
        vocab_size,
        context: config.context,
        max_context: qwen4_cfg.text.max_position_embeddings,
        queue_capacity: config.queue_capacity,
        max_concurrency: config.max_concurrency,
        sampling: SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &config.overrides,
            &model_sampling,
        )
        .params,
        eos_token_ids: eos.iter().copied().collect(),
        device_name: model.device().name(),
    };

    let cold_root = prefix_cache.as_ref().and_then(|mtx| {
        mtx.lock()
            .unwrap_or_else(|p| p.into_inner())
            .cold_root()
            .map(Path::to_path_buf)
    });
    let expert_hotset = init_hotset_tracker_and_prewarm(
        if is_gguf {
            GGUF_ARCHITECTURE
        } else {
            qwen4::MODEL_TYPE
        },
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
    let cold_tier_summary = cold_root.as_ref().map(|p| p.display().to_string());
    let resolved_hot_budget = effective_prefix_cfg.as_ref().map_or(0u64, |pcfg| {
        resolve_qwen4_prefix_budget_bytes(pcfg, Some(uma_safe_cap)) as u64
    });
    let prefix_cache_summary = match &effective_prefix_cfg {
        Some(pcfg) => crate::startup_log::PrefixCacheSummary::On {
            page_size: pcfg.page_size,
            hot_budget_bytes: resolved_hot_budget,
            cold_tier: cold_tier_summary,
        },
        None => crate::startup_log::PrefixCacheSummary::Off,
    };
    let drafter_planned_bytes = speculator
        .as_ref()
        .and_then(|s| s.drafter.planned_resident_bytes().ok())
        .unwrap_or(0) as u64;
    let planned_uma_bytes = resident_stats
        .gpu_total()
        .saturating_add(drafter_planned_bytes)
        .saturating_add(ple_host_budget_bytes as u64)
        .saturating_add(resolved_hot_budget);

    let mmproj_gpu_bytes = model
        .vision()
        .map_or(0u64, |v| v.resident_weight_bytes() as u64);
    let backbone_shard_gpu_bytes = resident_stats
        .gpu_weight_bytes
        .saturating_sub(mmproj_gpu_bytes);
    let ple_summary = if is_gguf {
        let ple_label = match model.ple_format() {
            Some(qwen4::ple::GgufPleFormat::Bf16) => "bf16",
            Some(qwen4::ple::GgufPleFormat::Q8_0) => "q8_0",
            Some(qwen4::ple::GgufPleFormat::Iq4Nl) | None => "iq4_nl",
        };
        format_gguf_ple_summary_with_format(
            backbone_shard_gpu_bytes,
            resident_stats.ple_disk_bytes,
            ple_host_budget_bytes,
            ple_label,
        )
    } else if resident_stats.ple_disk_bytes > 0 {
        let mib = resident_stats.ple_disk_bytes as f64 / (1024.0 * 1024.0);
        if mib >= 1024.0 {
            format!("mmap ({:.1} GiB on disk)", mib / 1024.0)
        } else {
            format!("mmap ({mib:.1} MiB on disk)")
        }
    } else {
        "mmap".to_string()
    };

    let vision_summary = resolved_mmproj.as_ref().map(|resolved| match resolved {
        ResolvedQwen4Mmproj::Selected { metadata, .. } => VisionSummary::Active {
            precision: metadata.precision.name().to_string(),
            resident_bytes: mmproj_gpu_bytes,
        },
        ResolvedQwen4Mmproj::Disabled(reason) => VisionSummary::Off {
            reason: (*reason).to_string(),
        },
    });

    let speculative_summary = match &speculator {
        Some(spec) => crate::startup_log::SpeculativeSummary::Dflash2 {
            drafter: spec.drafter_label.clone(),
            spec_max_lanes: spec.spec_max_lanes,
        },
        None => crate::startup_log::SpeculativeSummary::Off {
            reason: if options.disable_speculative {
                "disabled (--no-speculative)".to_string()
            } else if drafter_skipped {
                "drafter skipped".to_string()
            } else {
                "no drafter".to_string()
            },
        },
    };

    let startup_log = crate::startup_log::StartupEntryLog {
        device: crate::startup_log::DeviceSummary::from_device(model.device()),
        model: crate::startup_log::ModelSummary {
            model_type: if is_gguf {
                GGUF_ARCHITECTURE.to_string()
            } else {
                MODEL_TYPE.to_string()
            },
            topology: crate::startup_log::ModelTopology::SparseMoe,
            context: config.context,
            concurrency: config.max_concurrency,
        },
        precision: crate::startup_log::PrecisionSummary {
            weight_format: crate::startup_log::detect_weight_format(directory),
            kv_format: config.kv_format.to_string(),
            activation_format: config.activation_format.to_string(),
        },
        prefill_acceleration: crate::startup_log::PrefillAccelerationSummary::gpu_non_dense(),
        experts: Some(
            crate::startup_log::ExpertResidencySummary::from_residency_plan(model.residency_plan()),
        ),
        ple: Some(ple_summary),
        speculative: speculative_summary,
        prefix_cache: prefix_cache_summary,
    };
    startup_log.emit_with_vision(vision_summary.as_ref());

    let mut free_sessions = vec![initial_session];
    let mut free_spec_lanes = initial_spec_lanes;
    let mut free_gpu_samplers = vec![initial_gpu_sampler];
    if config.max_concurrency >= 2 && uma_remaining >= 4 * 1024 * 1024 * 1024 {
        if let Ok(extra_sess) = model.create_session(config.context) {
            if let Ok(extra_sampler) = sampling::Sampler::new(model.device(), vocab_size) {
                let extra_spec_ok = match &speculator {
                    Some(spec) => match spec.new_lane(model.device()) {
                        Ok(sl) => {
                            free_spec_lanes.push(sl);
                            true
                        }
                        Err(_) => false,
                    },
                    None => true,
                };
                if extra_spec_ok {
                    free_sessions.push(extra_sess);
                    free_gpu_samplers.push(extra_sampler);
                }
            }
        }
    }

    if config.gpu_keepalive {
        model
            .device()
            .start_gpu_keepalive()
            .map_err(|err| EngineError::Device(err.to_string()))?;
        let _ = model
            .enable_residency_heartbeat()
            .map_err(|err| EngineError::Device(err.to_string()))?;
    }

    if qwen4_cfg.text.num_hidden_layers >= 16 {
        let target_scratch_rows = PREFILL_COLD_CHUNK_ROWS.min(config.context).max(1);
        let est_scratch_bytes = model.estimate_prefill_scratch_bytes(target_scratch_rows);
        if est_scratch_bytes > 0
            && (uma_remaining as u64).saturating_sub(est_scratch_bytes) >= 1024 * 1024 * 1024
        {
            if let Err(err) = model.preallocate_prefill_scratch(target_scratch_rows) {
                metal::log_warn!(
                    metal::log::LogDomain::Engine,
                    model = qwen4::MODEL_TYPE,
                    "startup prefill scratch preallocation skipped: {err}"
                );
            }
        }
    }

    let capture_slot_cap = if prefix_cache.is_some() {
        (config.max_concurrency.max(1) + 1).clamp(2, 4)
    } else {
        0
    };
    let mut capture_slot_pool = Vec::with_capacity(capture_slot_cap);
    let mut capture_slots_allocated = 0usize;
    if prefix_cache.is_some() {
        let use_gpu_gdn_i8 = options.cached_state_format == CachedStateFormat::Int8;
        let prealloc_slots = capture_slot_cap.min(2);
        for _ in 0..prealloc_slots {
            let gpu_cap = model
                .allocate_gpu_state_capture_with_gdn_i8(use_gpu_gdn_i8)
                .map_err(|err| EngineError::Device(err.to_string()))?;
            let drafter_cap = if let Some(spec) = speculator.as_ref() {
                let geom = spec.drafter.geometry();
                Some(
                    DrafterGpuStateCapture::new(model.device(), &geom)
                        .map_err(|err| EngineError::Device(err.to_string()))?,
                )
            } else {
                None
            };
            capture_slot_pool.push(Qwen4CaptureSlot {
                gpu_cap,
                drafter_cap,
            });
            capture_slots_allocated += 1;
        }
    }

    let (prefix_cache_ns_hash, prefix_cache_has_cold_tier, cold_chunk_store) =
        match prefix_cache.as_ref() {
            Some(mtx) => {
                let cache = mtx.lock().unwrap_or_else(|p| p.into_inner());
                (
                    Some(cache.namespace_hash),
                    cache.has_cold_tier(),
                    cache.chunk_store(),
                )
            }
            None => (None, false, None),
        };
    let (ckpt_worker, capture_slot_return_rx) = match prefix_cache.as_ref() {
        Some(cache_arc) => {
            let (slot_return_tx, slot_return_rx) = mpsc::channel::<Qwen4CaptureSlot>();
            (
                Some(Qwen4CkptPersistWorker::spawn(
                    Arc::clone(cache_arc),
                    slot_return_tx,
                )),
                Some(slot_return_rx),
            )
        }
        None => (None, None),
    };
    let tokenizer = Arc::new(tokenizer);
    let template = Arc::new(template);
    let rendered_prompt_cache = Arc::new(Mutex::new(VecDeque::with_capacity(4)));
    let rendered_token_cache = Arc::new(Mutex::new(Qwen4RenderedPromptTokenCache::new(8)));
    let admit_worker = Qwen4AdmissionWorker::spawn(
        Arc::clone(&tokenizer),
        Arc::clone(&template),
        Arc::new(qwen4_cfg.clone()),
        config.context,
        config.max_images,
        Arc::clone(&rendered_prompt_cache),
        Arc::clone(&rendered_token_cache),
        prefix_cache.as_ref().map(Arc::clone),
        ckpt_worker
            .as_ref()
            .map(Qwen4CkptPersistWorker::in_flight_gate),
    );

    let mut resident = Qwen4Resident {
        admit_worker,
        ckpt_worker,
        tokenizer,
        template,
        model,
        free_sessions,
        free_spec_lanes,
        free_gpu_samplers,
        speculator,
        capture_slot_pool,
        capture_slot_return_rx,
        capture_slots_allocated,
        capture_slot_cap,
        cached_state_format: options.cached_state_format,
        prefix_cache,
        prefix_cache_ns_hash,
        prefix_cache_has_cold_tier,
        cold_chunk_store,
        expert_hotset,
        planned_uma_bytes,
        ple_host_cache_budget_bytes: ple_host_budget_bytes,
        rendered_prompt_cache,
        rendered_token_cache,
        prompt_lookup_cache: VecDeque::with_capacity(MAX_CACHED_PROMPT_LOOKUP_INDICES),
        memory_guard: MemoryGuard::new(pressure),
        eos,
        thinking_boundary,
        startup_overrides: config.overrides.clone(),
        model_sampling,
        prefill_tracker: PrefillLatencyTracker::new(QWEN4_CONTENDED_DECODE_GAP_MS)
            .with_min_contended_rows(QWEN4_MIN_CONTENDED_CHUNK_ROWS.max(MIN_CONTENDED_CHUNK_ROWS))
            .with_long_kv_decode_gap_target_ms(LONG_KV_CONTENDED_DECODE_GAP_MS)
            .with_long_kv_min_contended_rows(QWEN4_LONG_KV_MIN_CONTENDED_CHUNK_ROWS),
        time_debt: TimeDebtController::new(DEFAULT_DECODE_SHARE),
        info,
        max_images: config.max_images,
        next_prefill_enqueue_seq: 0,
        next_lane_id: 1,
        spec_total_cycles: 0,
        spec_total_emitted: 0,
        disable_async_schedule: options.disable_async_schedule,
        mask_eos_on_ignore_eos: options.mask_eos_on_ignore_eos,
        #[cfg(test)]
        decode_forward_count: 0,
        #[cfg(test)]
        speculative_batch_steps: 0,
        #[cfg(test)]
        spec_1sync_steps: 0,
        #[cfg(test)]
        spec_2sync_steps: 0,
        #[cfg(test)]
        spec_split_pipeline_flushes: 0,
        #[cfg(test)]
        single_graph_prefill_chunks: 0,
        #[cfg(test)]
        gpu_state_capture_checkpoints: 0,
        #[cfg(test)]
        async_gpu_ckpt_handoffs: 0,
        #[cfg(test)]
        sched_trace: Vec::new(),
        #[cfg(all(test, feature = "device-tests"))]
        resolved_layout_tag,
        #[cfg(all(test, feature = "device-tests"))]
        compiled_dflash_kernels,
    };
    if qwen4_cfg.text.num_hidden_layers >= 16 {
        resident.warmup_speculative_pipelines();
    }
    Ok(resident)
}

fn map_gpu_sampler_error(err: metal::nn::GpuError) -> GenerationError {
    match err {
        metal::nn::GpuError::NoCandidates => GenerationError::NoCandidates,
        other => GenerationError::Device(other.to_string()),
    }
}

enum Qwen4LaneDraftPlan {
    SingleRow,
    Greedy(Vec<u32>),
    Sampled(dflash2::SampledDraftChain),
}

enum Qwen4EmitOutcome {
    Continue,
    Finished,
    TriggerThinkingClose { token: u32, close_tokens: Vec<u32> },
}

fn active_lanes_custom_positions(
    snap_positions: &[usize],
    verify_tokens: &[Vec<u32>],
    rope_deltas: &[i32],
) -> Vec<Option<Vec<[i32; 3]>>> {
    snap_positions
        .iter()
        .zip(verify_tokens.iter())
        .zip(rope_deltas.iter())
        .map(|((&snap_pos, toks), &delta)| {
            if delta == 0 {
                None
            } else {
                let w = toks.len();
                Some(
                    (0..w)
                        .map(|t| {
                            let p = ((snap_pos + t) as i32).saturating_add(delta);
                            [p, p, p]
                        })
                        .collect(),
                )
            }
        })
        .collect()
}

#[allow(dead_code)]
fn resolve_1sync_stochastic_linear_chain(
    verify_tokens: &[u32],
    outcomes: &[sampling::SpecTreeNodeOutcome],
    eos: &BTreeSet<u32>,
) -> Result<Vec<u32>, GenerationError> {
    let w = verify_tokens.len();
    if w == 0 || outcomes.len() < w {
        return Err(GenerationError::Device(format!(
            "1-sync stochastic chain received {} outcomes for width {w}",
            outcomes.len()
        )));
    }
    let mut emitted = Vec::with_capacity(w);
    let mut cur = 0usize;
    for _ in 0..w {
        match outcomes[cur] {
            sampling::SpecTreeNodeOutcome::NoCandidates => {
                return Err(GenerationError::NoCandidates);
            }
            sampling::SpecTreeNodeOutcome::AcceptedChild(child_row) => {
                if child_row != cur + 1 || child_row >= w {
                    return Err(GenerationError::Device(format!(
                        "1-sync linear chain accepted invalid child row {child_row} under parent {cur} (width {w})"
                    )));
                }
                let tok = verify_tokens[child_row];
                emitted.push(tok);
                if eos.contains(&tok) {
                    return Ok(emitted);
                }
                cur = child_row;
            }
            sampling::SpecTreeNodeOutcome::RejectedBonus(bonus_tok) => {
                emitted.push(bonus_tok);
                return Ok(emitted);
            }
        }
    }
    Err(GenerationError::Device(
        "1-sync linear chain walk exceeded width without terminating".to_string(),
    ))
}

impl Qwen4Resident {
    /// Pre-warm prefill (`M > 16`), sparse-QSA (`active_blocks > block_topk`),
    /// GPU state-capture/restore, and single-/multi-lane speculative Metal PSOs
    /// once at engine open, then measure real hardware `c=1` and `c=2` step
    /// costs at tile boundaries to seed [`VerifyBudget`].
    fn warmup_speculative_pipelines(&mut self) {
        if self.info.context < 32 || self.info.vocab_size < 4 {
            return;
        }
        let warmup_t0 = Instant::now();
        let Ok(mut sess0) = self.checkout_session() else {
            return;
        };

        // Step A: Warm M > 16 BF16 prefill, sparse-QSA (`active_blocks > block_topk`),
        // and GPU state-capture / INT8 state-codec restore PSOs with minimal geometry.
        self.model.set_external_capture_enabled(false);
        if self.info.context >= 64 {
            let dummy32 = [1u32; 32];
            let sparse_seed_kv = self
                .model
                .text_config()
                .indexer_budget
                .min(self.info.context.saturating_sub(dummy32.len()));
            let _ = sess0.seed_warmup_kv_len(sparse_seed_kv);
            let warmup_slot = self.acquire_capture_slot();
            let _ = self.model.forward_prefill_with_graph(
                &mut sess0,
                &dummy32,
                None,
                None,
                false,
                warmup_slot.as_ref().map(|slot| &slot.gpu_cap),
                |_| Ok(()),
            );
            if let Some(slot) = warmup_slot {
                let _ = self
                    .model
                    .warmup_state_codec_dequantize(&slot.gpu_cap, &mut sess0);
                self.release_capture_slot(slot);
            }
            sess0.reset();
        }

        if self.speculator.is_none() {
            self.recycle_session(sess0);
            return;
        }
        let initial_session_floor = self.free_sessions.len();
        let initial_sampler_floor = self.free_gpu_samplers.len();
        let Ok(Some(mut sl0)) = self.checkout_spec_lane() else {
            self.recycle_session(sess0);
            return;
        };
        let Ok(mut samp0) = self.checkout_gpu_sampler() else {
            self.recycle_spec_lane(Some(sl0));
            self.recycle_session(sess0);
            return;
        };
        let empty_banned = BTreeSet::new();
        let greedy_params = to_sampler_params(SamplingParams {
            temperature: 0.0,
            ..self.info.sampling
        });
        let _ = samp0.reset(greedy_params, &empty_banned, 0);

        let prefill_tokens = warmup_diverse_tokens::<8>(self.info.vocab_size, 4);
        let lane0_tokens = warmup_diverse_tokens::<16>(self.info.vocab_size, 0);
        let lane1_tokens = warmup_diverse_tokens::<16>(self.info.vocab_size, 1);
        let lane2_tokens = warmup_diverse_tokens::<16>(self.info.vocab_size, 2);
        let lane3_tokens = warmup_diverse_tokens::<16>(self.info.vocab_size, 3);
        let dummy8 = &prefill_tokens[..];
        let dummy6 = &lane0_tokens[..6];
        if let Some(spec) = &mut self.speculator {
            let _ = spec.ensure_capture_rows(&mut self.model, 32);
        }
        self.model.set_external_capture_enabled(true);
        if self
            .model
            .forward_prefill_last(&mut sess0, dummy8, None, None)
            .is_ok()
        {
            sl0.defer_commit(0, 8, 0);
            if let Some(spec) = &mut self.speculator {
                let _ = spec.draft_single_greedy(
                    &self.model,
                    &mut sl0,
                    lane0_tokens[0],
                    8,
                    dummy8,
                    5,
                    Some(16),
                );
            }
            let mut in1 = [Qwen4SpecLaneInput {
                session: &mut sess0,
                token_ids: dummy6,
                positions: None,
                tree: None,
            }];
            let _ = self
                .model
                .forward_speculative_lanes_with(&mut in1, |enc, logits_buf| {
                    samp0.encode_draw_rows(enc, logits_buf, 0, dummy6.len(), 0)
                });
        }
        // Warm the `c = 1` `_m16` verify tile once before timing so first-use
        // pipeline compilation never inflates the `rows = 16` calibration point.
        if dummy8.len() + 16 <= self.info.context {
            sess0.reset();
            if self
                .model
                .forward_prefill_last(&mut sess0, dummy8, None, None)
                .is_ok()
            {
                let mut in1_warm16 = [Qwen4SpecLaneInput {
                    session: &mut sess0,
                    token_ids: &lane0_tokens[..16],
                    positions: None,
                    tree: None,
                }];
                let _ = self
                    .model
                    .forward_speculative_lanes_with(&mut in1_warm16, |enc, logits_buf| {
                        samp0.encode_draw_rows(enc, logits_buf, 0, 16, 0)
                    });
            }
        }
        sess0.reset();
        sl0.reset();

        // Measure real hardware c=1 verify step latencies at tile boundaries `r in {2, 8, 16}`.
        let mut c1_samples: Vec<(usize, f64)> = Vec::with_capacity(3);
        for &rows in &[2usize, 8, 16] {
            sess0.reset();
            if self
                .model
                .forward_prefill_last(&mut sess0, dummy8, None, None)
                .is_ok()
            {
                let mut in1 = [Qwen4SpecLaneInput {
                    session: &mut sess0,
                    token_ids: &lane0_tokens[..rows],
                    positions: None,
                    tree: None,
                }];
                let t0 = Instant::now();
                if self
                    .model
                    .forward_speculative_lanes_with(&mut in1, |enc, logits_buf| {
                        samp0.encode_draw_rows(enc, logits_buf, 0, rows, 0)
                    })
                    .is_ok()
                {
                    c1_samples.push((rows, t0.elapsed().as_secs_f64() * 1_000.0));
                }
            }
        }
        sess0.reset();

        let mut c2_samples: Vec<(usize, f64)> = Vec::with_capacity(5);
        if !self.free_sessions.is_empty()
            && !self.free_spec_lanes.is_empty()
            && !self.free_gpu_samplers.is_empty()
        {
            if let (Ok(mut sess1), Ok(Some(mut sl1)), Ok(mut samp1)) = (
                self.checkout_session(),
                self.checkout_spec_lane(),
                self.checkout_gpu_sampler(),
            ) {
                let _ = samp1.reset(greedy_params, &empty_banned, 0);
                {
                    let mut in2_pf = [
                        Qwen4SpecLaneInput {
                            session: &mut sess0,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                        Qwen4SpecLaneInput {
                            session: &mut sess1,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                    ];
                    let _ = self.model.forward_prefill_lanes_last(&mut in2_pf);
                }
                sl0.defer_commit(0, 8, 0);
                sl1.defer_commit(8, 8, 0);
                if let Some(spec) = &mut self.speculator {
                    let mut refs = [&mut sl0, &mut sl1];
                    let _ = spec.flush_pending_lanes(&self.model, &mut refs);
                    sl0.defer_commit(0, 4, 8);
                    sl1.defer_commit(4, 4, 8);
                    let mut extra = Vec::new();
                    let rem = [Some(16usize), Some(16usize)];
                    let mut reqs = [
                        (
                            0usize,
                            &mut sl0,
                            lane0_tokens[0],
                            12u64,
                            dummy8,
                            6usize,
                            Some(16usize),
                        ),
                        (
                            1usize,
                            &mut sl1,
                            lane1_tokens[0],
                            12u64,
                            dummy8,
                            6usize,
                            Some(16usize),
                        ),
                    ];
                    let _ = spec.draft_batch_greedy(&self.model, 2, &mut extra, &mut reqs, &rem);
                }
                {
                    let mut in2_vf = [
                        Qwen4SpecLaneInput {
                            session: &mut sess0,
                            token_ids: dummy6,
                            positions: None,
                            tree: None,
                        },
                        Qwen4SpecLaneInput {
                            session: &mut sess1,
                            token_ids: &lane1_tokens[..6],
                            positions: None,
                            tree: None,
                        },
                    ];
                    let _ = self.model.forward_speculative_lanes_with(
                        &mut in2_vf,
                        |enc, logits_buf| {
                            samp0.encode_draw_rows(enc, logits_buf, 0, dummy6.len(), 0)?;
                            samp1.encode_draw_rows(enc, logits_buf, dummy6.len(), dummy6.len(), 0)
                        },
                    );
                }

                // Measure real hardware c=2 verify step latencies at tile boundaries
                // `r in {4, 8, 16, 24, 32}` (`2+2`, `4+4`, `8+8`, `12+12`, `16+16`)
                // after PSOs are warm so `M16 -> M32` costs are hardware-calibrated.
                for &per_lane in &[2usize, 4, 8, 12, 16] {
                    if dummy8.len() + per_lane > self.info.context {
                        continue;
                    }
                    sess0.reset();
                    sess1.reset();
                    let mut in2_pf = [
                        Qwen4SpecLaneInput {
                            session: &mut sess0,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                        Qwen4SpecLaneInput {
                            session: &mut sess1,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                    ];
                    if self.model.forward_prefill_lanes_last(&mut in2_pf).is_ok() {
                        let mut in2_vf = [
                            Qwen4SpecLaneInput {
                                session: &mut sess0,
                                token_ids: &lane0_tokens[..per_lane],
                                positions: None,
                                tree: None,
                            },
                            Qwen4SpecLaneInput {
                                session: &mut sess1,
                                token_ids: &lane1_tokens[..per_lane],
                                positions: None,
                                tree: None,
                            },
                        ];
                        let t0 = Instant::now();
                        if self
                            .model
                            .forward_speculative_lanes_with(&mut in2_vf, |enc, logits_buf| {
                                samp0.encode_draw_rows(enc, logits_buf, 0, per_lane, 0)?;
                                samp1.encode_draw_rows(enc, logits_buf, per_lane, per_lane, 0)
                            })
                            .is_ok()
                        {
                            c2_samples.push((per_lane * 2, t0.elapsed().as_secs_f64() * 1_000.0));
                        }
                    }
                }
                self.recycle_gpu_sampler(samp1);
                self.recycle_spec_lane(Some(sl1));
                self.recycle_session(sess1);
            }
        }

        // When `max_concurrency >= 4`, measure real hardware `c = 4` verify step
        // latencies across `per_lane in {2, 4, 6, 8}` (`total_rows in {8, 16, 24, 32}`)
        // and interpolate `c = 3` from `(c2, c4)` at shared row counts, immediately
        // dropping temporary sessions above the idle pool floor so idle RSS does not grow.
        let mut c4_samples: Vec<(usize, f64)> = Vec::with_capacity(4);
        let mut c3_samples: Vec<(usize, f64)> = Vec::with_capacity(4);
        if self.info.max_concurrency >= 4 {
            if let (
                Ok(mut sess1),
                Ok(mut sess2),
                Ok(mut sess3),
                Ok(mut samp1),
                Ok(mut samp2),
                Ok(mut samp3),
            ) = (
                self.checkout_session(),
                self.checkout_session(),
                self.checkout_session(),
                self.checkout_gpu_sampler(),
                self.checkout_gpu_sampler(),
                self.checkout_gpu_sampler(),
            ) {
                let _ = samp1.reset(greedy_params, &empty_banned, 0);
                let _ = samp2.reset(greedy_params, &empty_banned, 0);
                let _ = samp3.reset(greedy_params, &empty_banned, 0);
                // Warm the 4-lane batched verify path once before timing so first-use
                // multi-lane pipeline/scratch setup never spikes the `r = 8` sample.
                if dummy8.len() + 2 <= self.info.context {
                    sess0.reset();
                    sess1.reset();
                    sess2.reset();
                    sess3.reset();
                    let mut in4_pf = [
                        Qwen4SpecLaneInput {
                            session: &mut sess0,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                        Qwen4SpecLaneInput {
                            session: &mut sess1,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                        Qwen4SpecLaneInput {
                            session: &mut sess2,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                        Qwen4SpecLaneInput {
                            session: &mut sess3,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                    ];
                    if self.model.forward_prefill_lanes_last(&mut in4_pf).is_ok() {
                        let mut in4_warm = [
                            Qwen4SpecLaneInput {
                                session: &mut sess0,
                                token_ids: &lane0_tokens[..2],
                                positions: None,
                                tree: None,
                            },
                            Qwen4SpecLaneInput {
                                session: &mut sess1,
                                token_ids: &lane1_tokens[..2],
                                positions: None,
                                tree: None,
                            },
                            Qwen4SpecLaneInput {
                                session: &mut sess2,
                                token_ids: &lane2_tokens[..2],
                                positions: None,
                                tree: None,
                            },
                            Qwen4SpecLaneInput {
                                session: &mut sess3,
                                token_ids: &lane3_tokens[..2],
                                positions: None,
                                tree: None,
                            },
                        ];
                        let _ = self.model.forward_speculative_lanes_with(
                            &mut in4_warm,
                            |enc, logits_buf| {
                                samp0.encode_draw_rows(enc, logits_buf, 0, 2, 0)?;
                                samp1.encode_draw_rows(enc, logits_buf, 2, 2, 0)?;
                                samp2.encode_draw_rows(enc, logits_buf, 4, 2, 0)?;
                                samp3.encode_draw_rows(enc, logits_buf, 6, 2, 0)
                            },
                        );
                    }
                }
                for &per_lane in &[2usize, 4, 6, 8] {
                    if dummy8.len() + per_lane > self.info.context {
                        continue;
                    }
                    sess0.reset();
                    sess1.reset();
                    sess2.reset();
                    sess3.reset();
                    let mut in4_pf = [
                        Qwen4SpecLaneInput {
                            session: &mut sess0,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                        Qwen4SpecLaneInput {
                            session: &mut sess1,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                        Qwen4SpecLaneInput {
                            session: &mut sess2,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                        Qwen4SpecLaneInput {
                            session: &mut sess3,
                            token_ids: dummy8,
                            positions: None,
                            tree: None,
                        },
                    ];
                    if self.model.forward_prefill_lanes_last(&mut in4_pf).is_ok() {
                        let mut in4_vf = [
                            Qwen4SpecLaneInput {
                                session: &mut sess0,
                                token_ids: &lane0_tokens[..per_lane],
                                positions: None,
                                tree: None,
                            },
                            Qwen4SpecLaneInput {
                                session: &mut sess1,
                                token_ids: &lane1_tokens[..per_lane],
                                positions: None,
                                tree: None,
                            },
                            Qwen4SpecLaneInput {
                                session: &mut sess2,
                                token_ids: &lane2_tokens[..per_lane],
                                positions: None,
                                tree: None,
                            },
                            Qwen4SpecLaneInput {
                                session: &mut sess3,
                                token_ids: &lane3_tokens[..per_lane],
                                positions: None,
                                tree: None,
                            },
                        ];
                        let t0 = Instant::now();
                        if self
                            .model
                            .forward_speculative_lanes_with(&mut in4_vf, |enc, logits_buf| {
                                samp0.encode_draw_rows(enc, logits_buf, 0, per_lane, 0)?;
                                samp1.encode_draw_rows(enc, logits_buf, per_lane, per_lane, 0)?;
                                samp2.encode_draw_rows(
                                    enc,
                                    logits_buf,
                                    per_lane * 2,
                                    per_lane,
                                    0,
                                )?;
                                samp3.encode_draw_rows(enc, logits_buf, per_lane * 3, per_lane, 0)
                            })
                            .is_ok()
                        {
                            c4_samples.push((per_lane * 4, t0.elapsed().as_secs_f64() * 1_000.0));
                        }
                    }
                }
                if !c4_samples.is_empty() {
                    if !c2_samples.is_empty() {
                        for &(rows, ms4) in &c4_samples {
                            if let Some(&(_, ms2)) = c2_samples.iter().find(|&&(r, _)| r == rows) {
                                c3_samples.push((rows, 0.5 * (ms2 + ms4)));
                            }
                        }
                    }
                    if c3_samples.is_empty() {
                        c3_samples.extend_from_slice(&c4_samples);
                    }
                }
                sess1.reset();
                sess2.reset();
                sess3.reset();
                self.recycle_gpu_sampler(samp1);
                self.recycle_gpu_sampler(samp2);
                self.recycle_gpu_sampler(samp3);
                self.recycle_session(sess1);
                self.recycle_session(sess2);
                self.recycle_session(sess3);
            }
        }

        self.model.set_external_capture_enabled(false);
        if let Some(spec) = &mut self.speculator {
            spec.calibration_tracker = CalibrationTracker::new();
            if !c1_samples.is_empty() {
                spec.verify_budget_pair
                    .seed_hardware_step_costs(1, &c1_samples);
                spec.verify_budget_wide
                    .seed_hardware_step_costs(1, &c1_samples);
            }
            if !c2_samples.is_empty() {
                spec.verify_budget_pair
                    .seed_hardware_step_costs(2, &c2_samples);
                spec.verify_budget_wide
                    .seed_hardware_step_costs(2, &c2_samples);
            }
            if !c3_samples.is_empty() {
                spec.verify_budget_pair
                    .seed_hardware_step_costs(3, &c3_samples);
                spec.verify_budget_wide
                    .seed_hardware_step_costs(3, &c3_samples);
            }
            if !c4_samples.is_empty() {
                spec.verify_budget_pair
                    .seed_hardware_step_costs(4, &c4_samples);
                spec.verify_budget_wide
                    .seed_hardware_step_costs(4, &c4_samples);
            }
        }
        metal::log_debug!(
            metal::log::LogDomain::Engine,
            model = qwen4::MODEL_TYPE,
            "startup warmup complete in {:.1}ms (c1={c1_samples:?}, c2={c2_samples:?}, c4={c4_samples:?})",
            warmup_t0.elapsed().as_secs_f64() * 1_000.0
        );
        self.recycle_gpu_sampler(samp0);
        self.recycle_spec_lane(Some(sl0));
        self.recycle_session(sess0);
        // Release any temporary warmup sessions/samplers above the idle pool floor
        // so `c = 4` hardware calibration does not grow idle RSS.
        self.free_sessions
            .truncate(initial_session_floor.saturating_add(1));
        self.free_gpu_samplers
            .truncate(initial_sampler_floor.max(1));
    }

    fn checkout_session(&mut self) -> Result<Qwen4Session, GenerationError> {
        self.checkout_session_matching(&[])
    }

    /// Checkout the free [`Qwen4Session`] with the highest count of matching
    /// resident QSA chunks for `chunk_ids`. When `chunk_ids` is empty (cache
    /// miss), prefer the coldest free session (fewest resident chunks) so warm
    /// multi-turn sessions stay available for their next turn, and reset it.
    fn checkout_session_matching(
        &mut self,
        chunk_ids: &[[u64; 2]],
    ) -> Result<Qwen4Session, GenerationError> {
        if !self.free_sessions.is_empty() {
            let best_idx = if chunk_ids.is_empty() {
                self.free_sessions
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, s)| s.seq_len())
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            } else {
                self.free_sessions
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, s)| s.matching_resident_chunks(chunk_ids))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            };
            let mut session = self.free_sessions.swap_remove(best_idx);
            if chunk_ids.is_empty() {
                session.reset();
            }
            return Ok(session);
        }
        self.model
            .create_session(self.info.context)
            .map_err(map_qwen4_error)
    }

    fn recycle_session(&mut self, mut session: Qwen4Session) {
        if self.free_sessions.len() < self.info.max_concurrency.max(1) {
            // Preserve `resident_chunk_ids` & GPU QSA KV buffers for zero-copy
            // same-conversation delta restore; discard only uncommitted
            // speculative tail bookkeeping instead of calling `reset()`.
            if session.has_pending_speculative_state() {
                session.discard_pending_speculative_state();
            }
            // Keep pooled session IOGPU page tables warm across turns while VM
            // pressure is Normal; release unused pages via MADV_FREE_REUSABLE
            // only under Warn/Critical pressure.
            if self.memory_guard.level() != MemoryPressureLevel::Normal {
                session.release_non_resident_pages();
            }
            self.free_sessions.push(session);
        }
    }

    fn checkout_gpu_sampler(&mut self) -> Result<sampling::Sampler, GenerationError> {
        if let Some(sampler) = self.free_gpu_samplers.pop() {
            return Ok(sampler);
        }
        sampling::Sampler::new(self.model.device(), self.info.vocab_size)
            .map_err(map_gpu_sampler_error)
    }

    fn recycle_gpu_sampler(&mut self, sampler: sampling::Sampler) {
        if self.free_gpu_samplers.len() < self.info.max_concurrency.max(1) {
            self.free_gpu_samplers.push(sampler);
        }
    }

    fn checkout_spec_lane(&mut self) -> Result<Option<Qwen4SpecLane>, GenerationError> {
        let Some(spec) = &self.speculator else {
            return Ok(None);
        };
        if let Some(mut lane) = self.free_spec_lanes.pop() {
            lane.reset();
            return Ok(Some(lane));
        }
        spec.new_lane(self.model.device()).map(Some)
    }

    fn recycle_spec_lane(&mut self, spec_lane: Option<Qwen4SpecLane>) {
        if let Some(mut sl) = spec_lane {
            if let Some(spec) = &mut self.speculator {
                let _ = spec.invalidate_draft_ahead();
            }
            sl.reset();
            if self.speculator.is_some()
                && self.free_spec_lanes.len() < self.info.max_concurrency.max(1)
            {
                self.free_spec_lanes.push(sl);
            }
        }
    }

    fn recycle_prefill(&mut self, pre: PrefillingQwen4Job) {
        self.model.cancel_ple_chunk_readahead();
        self.recycle_session(pre.session);
        self.recycle_gpu_sampler(pre.gpu_sampler);
        self.recycle_spec_lane(pre.spec_lane);
    }

    fn recycle_lane(&mut self, lane: ActiveQwen4Lane) {
        self.recycle_session(lane.session);
        self.recycle_gpu_sampler(lane.gpu_sampler);
        self.recycle_spec_lane(lane.spec_lane);
        self.maybe_save_expert_hotset(false);
    }

    fn maybe_save_expert_hotset(&mut self, force_shutdown: bool) {
        let routed_tokens = self.model.expert_hotset_routed_tokens();
        let model = &self.model;
        maybe_save_hotset(
            &mut self.expert_hotset,
            qwen4::MODEL_TYPE,
            routed_tokens,
            force_shutdown,
            |digest, min_tokens| model.export_expert_hotset(digest, min_tokens),
        );
    }

    fn flush_active_spec_commits(
        &mut self,
        active_lanes: &mut [ActiveQwen4Lane],
    ) -> Result<(), GenerationError> {
        let Some(spec) = &mut self.speculator else {
            return Ok(());
        };
        spec.invalidate_draft_ahead()?;
        let has_any = active_lanes.iter().any(|l| {
            l.spec_lane
                .as_ref()
                .is_some_and(|sl| sl.pending_commit.is_some())
        });
        if !has_any {
            return Ok(());
        }
        // Batch-flush any queued tree compaction (including `external_capture` slots)
        // in one Metal command buffer before drafter commits read captured target states.
        let mut dirty_sessions: Vec<&mut Qwen4Session> = active_lanes
            .iter_mut()
            .filter(|l| l.session.has_pending_speculative_state())
            .map(|l| &mut l.session)
            .collect();
        if !dirty_sessions.is_empty() {
            self.model
                .flush_speculative_sessions(&mut dirty_sessions)
                .map_err(map_qwen4_error)?;
        }
        let mut refs: Vec<&mut Qwen4SpecLane> = active_lanes
            .iter_mut()
            .filter_map(|l| l.spec_lane.as_mut())
            .filter(|sl| sl.pending_commit.is_some())
            .collect();
        spec.flush_pending_lanes(&self.model, &mut refs)
    }

    /// Flush active decode lanes' uncommitted drafter capture rows before a
    /// contended prefill chunk that will overwrite the shared `external_capture`
    /// buffer. Unlike `flush_active_spec_commits`, this skips flushing private
    /// session deferred GDN/PLE state unless a lane holds a non-contiguous tree
    /// compaction touching `external_capture`, eliminating synchronous GPU CB
    /// stalls before every contended prefill chunk.
    fn flush_active_spec_commits_for_prefill(
        &mut self,
        active_lanes: &mut [ActiveQwen4Lane],
    ) -> Result<(), GenerationError> {
        let Some(spec) = &mut self.speculator else {
            return Ok(());
        };
        spec.invalidate_draft_ahead()?;
        let has_any = active_lanes.iter().any(|l| {
            l.spec_lane
                .as_ref()
                .is_some_and(|sl| sl.pending_commit.is_some())
        });
        if !has_any {
            return Ok(());
        }
        let mut dirty_capture_sessions: Vec<&mut Qwen4Session> = active_lanes
            .iter_mut()
            .filter(|l| {
                l.spec_lane
                    .as_ref()
                    .is_some_and(|sl| sl.pending_commit.is_some())
                    && l.session.has_pending_capture_compaction()
            })
            .map(|l| &mut l.session)
            .collect();
        if !dirty_capture_sessions.is_empty() {
            self.model
                .flush_speculative_sessions(&mut dirty_capture_sessions)
                .map_err(map_qwen4_error)?;
        }
        let mut refs: Vec<&mut Qwen4SpecLane> = active_lanes
            .iter_mut()
            .filter_map(|l| l.spec_lane.as_mut())
            .filter(|sl| sl.pending_commit.is_some())
            .collect();
        spec.flush_pending_lanes(&self.model, &mut refs)
    }

    fn alloc_prefill_enqueue_seq(&mut self) -> u64 {
        let seq = self.next_prefill_enqueue_seq;
        self.next_prefill_enqueue_seq = self.next_prefill_enqueue_seq.wrapping_add(1);
        seq
    }

    fn alloc_lane_id(&mut self) -> u64 {
        let id = self.next_lane_id;
        self.next_lane_id = self.next_lane_id.wrapping_add(1).max(1);
        id
    }

    fn validate_incoming_job(&self, job: &Job) -> bool {
        job.mark_started();
        if let Err(err) = validate_qwen4_request(&job.request) {
            job.fail(err);
            return false;
        }
        if job.is_cancelled() {
            job.finish(Outcome::new(FinishReason::Cancelled, 0, 0, None));
            return false;
        }
        let vocab_size = self.info.vocab_size;
        if let Err(err) = job
            .request
            .sampling
            .validate_banned("GenerationRequest.sampling", vocab_size)
        {
            job.fail(err);
            return false;
        }
        true
    }

    fn enqueue_async_admission(&mut self, job: Job) -> AsyncAdmitEnqueueOutcome {
        if !self.validate_incoming_job(&job) {
            return AsyncAdmitEnqueueOutcome::Dropped;
        }
        let enqueue_seq = self.alloc_prefill_enqueue_seq();
        match self
            .admit_worker
            .submit(AsyncAdmitInput { job, enqueue_seq })
        {
            Ok(()) => AsyncAdmitEnqueueOutcome::Queued,
            Err(returned) => {
                match self.admit_validated_job_sync(returned.job, returned.enqueue_seq) {
                    Some(pre) => AsyncAdmitEnqueueOutcome::AttachedSync(Box::new(pre)),
                    None => AsyncAdmitEnqueueOutcome::Dropped,
                }
            }
        }
    }

    fn admit_job(&mut self, job: Job) -> Option<PrefillingQwen4Job> {
        if !self.validate_incoming_job(&job) {
            return None;
        }
        let enqueue_seq = self.alloc_prefill_enqueue_seq();
        self.admit_validated_job_sync(job, enqueue_seq)
    }

    fn admit_validated_job_sync(
        &mut self,
        job: Job,
        enqueue_seq: u64,
    ) -> Option<PrefillingQwen4Job> {
        let admit_t0 = Instant::now();
        let cached_rendered = text_prompt_fingerprint(&job.request).and_then(|fp| {
            let mut guard = self
                .rendered_prompt_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let pos = guard.iter().position(|(k, _)| *k == fp)?;
            guard.remove(pos).map(|(_, rendered)| rendered)
        });
        let rendered = match cached_rendered {
            Some(rendered) => rendered,
            None => match render_qwen4_prompt(
                &self.tokenizer,
                &self.template,
                Some(&self.model),
                self.model.config(),
                &job.request,
                Some(&self.rendered_token_cache),
                self.max_images,
                self.info.context,
            ) {
                Ok(rendered) => rendered,
                Err(err) => {
                    job.fail(err);
                    return None;
                }
            },
        };
        let render_ms = admit_t0.elapsed().as_secs_f64() * 1_000.0;

        let prompt_len = rendered.tokens.len();
        if prompt_len == 0 {
            job.fail(invalid("rendered prompt produced zero tokens"));
            return None;
        }
        if prompt_len > self.info.context {
            job.fail(GenerationError::PromptTooLong {
                prompt_tokens: prompt_len,
                context: self.info.context,
            });
            return None;
        }

        if job.request.max_tokens == Some(0) {
            job.finish(Outcome::new(FinishReason::MaxTokens, prompt_len, 0, None));
            return None;
        }
        job.mark_admitted();

        let is_multimodal = rendered.multimodal.is_some();
        let match_t0 = Instant::now();
        let (page_size, maybe_hit, lcp_anchor) = if !is_multimodal {
            if let Some(cache_mtx) = &self.prefix_cache {
                if let Some(worker) = &self.ckpt_worker {
                    let (ps, hot_depth) = {
                        let cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                        (
                            cache.page_size,
                            cache.probe_affinity(&rendered.tokens).matched_tokens,
                        )
                    };
                    worker.wait_for_matching_prefix(&rendered.tokens, ps, hot_depth);
                }
                let matched = match_longest_unlocked(cache_mtx, &rendered.tokens);
                (matched.page_size, matched.hit, matched.lcp_anchor)
            } else {
                (0, None, None)
            }
        } else {
            (0, None, None)
        };
        let match_ms = match_t0.elapsed().as_secs_f64() * 1_000.0;

        self.attach_prepared_job(
            PreparedQwen4Admission {
                job,
                enqueue_seq,
                rendered,
                page_size,
                maybe_hit,
                lcp_anchor,
                render_ms,
                match_ms,
            },
            false,
        )
    }

    fn attach_prepared_job(
        &mut self,
        prepared: PreparedQwen4Admission,
        has_active_decode: bool,
    ) -> Option<PrefillingQwen4Job> {
        let PreparedQwen4Admission {
            job,
            enqueue_seq,
            rendered,
            page_size,
            maybe_hit,
            lcp_anchor,
            render_ms,
            match_ms,
        } = prepared;
        let attach_t0 = Instant::now();
        let trace = std::env::var("GENIE_TRACE_PROBE").is_ok();
        let vocab_size = self.info.vocab_size;
        let prompt_len = rendered.tokens.len();
        let max_tokens = job.request.max_tokens.map(|v| v as usize);
        let is_multimodal = rendered.multimodal.is_some();
        let mut cached_tokens = 0usize;
        let mut base_full_chunks: Vec<([u64; 2], Arc<QsaKvChunk>)> = Vec::new();

        let hit_chunk_ids: Vec<[u64; 2]> = maybe_hit
            .as_ref()
            .map(|(_, ckpt)| ckpt.base.full_chunks.iter().map(|(id, _)| *id).collect())
            .unwrap_or_default();
        let mut session = match self.checkout_session_matching(&hit_chunk_ids) {
            Ok(s) => s,
            Err(err) => {
                job.fail(err);
                return None;
            }
        };
        let mut gpu_sampler = match self.checkout_gpu_sampler() {
            Ok(s) => s,
            Err(err) => {
                self.recycle_session(session);
                job.fail(err);
                return None;
            }
        };
        // Keep `spec_lane` active even on `max_tokens == Some(1)` warmup prefills
        // whenever prefix caching is enabled so saved checkpoints ALWAYS include
        // `drafter_snap` and subsequent multi-turn decode turns never lose DFlash2!
        let mut spec_lane =
            if is_multimodal || (max_tokens == Some(1) && self.prefix_cache.is_none()) {
                None
            } else {
                match self.checkout_spec_lane() {
                    Ok(sl) => sl,
                    Err(err) => {
                        self.recycle_session(session);
                        self.recycle_gpu_sampler(gpu_sampler);
                        job.fail(err);
                        return None;
                    }
                }
            };

        let mut dequant_ms = 0.0f64;
        let mut restore_ms = 0.0f64;
        let mut drafter_ms = 0.0f64;
        if let Some((depth, ckpt)) = maybe_hit {
            let rs_ok = if let Some(gdn_i8) = ckpt.borrow_gpu_i8_gdn() {
                let rs_t0 = Instant::now();
                let ok = session
                    .stage_chunked_i8_gdn_restore(&ckpt.base, &gdn_i8)
                    .is_ok();
                restore_ms = rs_t0.elapsed().as_secs_f64() * 1_000.0;
                ok
            } else {
                let dq_t0 = Instant::now();
                let dq_res = ckpt.dequantize_gdn();
                dequant_ms = dq_t0.elapsed().as_secs_f64() * 1_000.0;
                if let Ok(gdn_override) = dq_res {
                    let rs_t0 = Instant::now();
                    let ok = session
                        .restore_chunked(&ckpt.base, gdn_override.as_deref())
                        .is_ok();
                    restore_ms = rs_t0.elapsed().as_secs_f64() * 1_000.0;
                    ok
                } else {
                    false
                }
            };
            if rs_ok {
                let dr_t0 = Instant::now();
                // On `max_tokens == Some(1)` prefix-cache hits, avoid copying the
                // 10 MiB DFlash2 context KV ring when no new checkpoint past `depth`
                // is eligible (or when the first new checkpoint overwrites the entire
                // drafter sliding window).
                let planned_after_hit = if max_tokens == Some(1) && !is_multimodal && page_size > 0
                {
                    Some(plan_qwen4_checkpoint_depths(
                        &rendered.tokens,
                        &self.info.eos_token_ids,
                        depth,
                        page_size,
                        self.prefix_cache_has_cold_tier,
                        lcp_anchor,
                    ))
                } else {
                    None
                };
                let drafter_ok = match (&self.speculator, &mut spec_lane, ckpt.drafter_snapshot()) {
                    (Some(spec), Some(sl), Some(dsnap)) => {
                        if let Some(ref planned) = planned_after_hit {
                            if prompt_len == depth || planned.is_empty() {
                                self.recycle_spec_lane(spec_lane.take());
                                true
                            } else if planned[0].saturating_sub(depth)
                                >= spec.drafter.geometry().sliding_window.max(1)
                            {
                                sl.pending_commit = None;
                                sl.context.clear_staged();
                                sl.context.committed = depth as u64;
                                true
                            } else {
                                sl.pending_commit = None;
                                sl.context.restore(dsnap, &spec.drafter.geometry()).is_ok()
                                    && sl.synced_len() == depth
                            }
                        } else {
                            sl.pending_commit = None;
                            sl.context.restore(dsnap, &spec.drafter.geometry()).is_ok()
                                && sl.synced_len() == depth
                        }
                    }
                    (Some(_), Some(_), None) => {
                        // Legacy checkpoint captured without drafter state; keep
                        // the target KV/GDN cache hit.
                        self.recycle_spec_lane(spec_lane.take());
                        true
                    }
                    (_, None, _) => true,
                    _ => false,
                };
                drafter_ms = dr_t0.elapsed().as_secs_f64() * 1_000.0;
                if drafter_ok {
                    cached_tokens = depth;
                    base_full_chunks = ckpt.base.full_chunks.clone();
                } else {
                    session.reset();
                    if let Some(sl) = &mut spec_lane {
                        sl.reset();
                    }
                }
            } else {
                session.reset();
            }
        }

        let active_lcp_anchor = if !is_multimodal && page_size > 0 {
            lcp_anchor
                .filter(|&a| a > cached_tokens && a < prompt_len && a.is_multiple_of(page_size))
        } else {
            None
        };
        let mut checkpoint_depths = if !is_multimodal && page_size > 0 {
            plan_qwen4_checkpoint_depths(
                &rendered.tokens,
                &self.info.eos_token_ids,
                cached_tokens,
                page_size,
                self.prefix_cache_has_cold_tier,
                active_lcp_anchor,
            )
        } else {
            Vec::new()
        };
        if !checkpoint_depths.is_empty() {
            if let Some(cache_mtx) = &self.prefix_cache {
                let need_drafter = spec_lane.is_some();
                let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                checkpoint_depths.retain(|&depth| {
                    !cache.contains_exact_hot_matching(&rendered.tokens[..depth], |ckpt| {
                        !need_drafter || ckpt.drafter_snapshot().is_some()
                    })
                });
            }
        }
        if max_tokens == Some(1) && checkpoint_depths.is_empty() && spec_lane.is_some() {
            self.recycle_spec_lane(spec_lane.take());
        }

        // Launch chunk-0 PLE read-ahead immediately once the uncached prompt
        // suffix is known so NVMe reads overlap with sampler/lookup setup (and
        // any completed rows are harvested into `PleRowCache` on context switch).
        if cached_tokens < prompt_len && !self.model.has_active_ple_readahead() {
            let chunk0_max = plan_contended_prefill_chunk_rows(
                &self.prefill_tracker,
                cached_tokens,
                prompt_len,
                None,
                None,
                qwen4_min_contended_chunk_rows(cached_tokens),
                PREFILL_COLD_CHUNK_ROWS,
                has_active_decode,
            )
            .max(1);
            let mut chunk0_end = prompt_len.min(cached_tokens + chunk0_max);
            if let Some(&first_ckpt) = checkpoint_depths.first() {
                if first_ckpt > cached_tokens && first_ckpt < chunk0_end {
                    chunk0_end = first_ckpt;
                }
            }
            let chunk0_vision_mask = rendered.multimodal.as_ref().and_then(|mm| {
                build_chunk_vision_mask(&mm.token_indices, cached_tokens, chunk0_end)
            });
            let _ = self.model.start_ple_chunk_readahead_with_vision_mask(
                &session,
                &rendered.tokens[cached_tokens..chunk0_end],
                chunk0_vision_mask.as_deref(),
            );
        }

        let resolved = SamplingResolution::resolve(
            &job.request.sampling,
            &self.startup_overrides,
            &self.model_sampling,
        );
        let seed = resolve_sampling_seed(job.request.seed);
        let ignore_eos = job.request.ignore_eos;
        let mask_eos = self.mask_eos_on_ignore_eos && ignore_eos;
        let mut banned: BTreeSet<u32> = resolved.banned_tokens.into_iter().collect();
        if mask_eos {
            banned.extend(self.eos.iter().copied());
        }
        if let Err(err) = gpu_sampler.reset(to_sampler_params(resolved.params), &banned, seed) {
            self.recycle_session(session);
            self.recycle_gpu_sampler(gpu_sampler);
            self.recycle_spec_lane(spec_lane);
            job.fail(map_gpu_sampler_error(err));
            return None;
        }
        let mut sampler = CpuSamplerState::new(vocab_size, resolved.params, banned, seed);
        let needs_penalty_history = resolved.params.repetition_penalty != 1.0
            || resolved.params.presence_penalty != 0.0
            || resolved.params.frequency_penalty != 0.0;
        if needs_penalty_history {
            for &tok in &rendered.tokens {
                sampler.push_history(tok);
                gpu_sampler.push_history(tok);
            }
        }

        let thinking_budget = match (job.request.thinking_budget, &self.thinking_boundary) {
            (Some(budget), Some(boundary)) => {
                let starts_thinking = rendered.effort.opens_thinking()
                    && boundary.starts_in_thinking_for_prompt(
                        rendered.is_chat,
                        job.request.enable_thinking,
                        &rendered.tokens,
                    );
                Some(ThinkingBudgetState::new(
                    boundary.clone(),
                    budget,
                    starts_thinking,
                ))
            }
            _ => None,
        };

        let streamer = Qwen4TextStreamer::new(job.request.stop.clone().unwrap_or_default());
        let lookup_window = self
            .speculator
            .as_ref()
            .filter(|_| !is_multimodal && spec_lane.is_some())
            .map_or(0, |spec| spec.suffix_lookup_window);
        let lookup_t0 = Instant::now();
        let lookup_index =
            self.take_or_build_lookup_index(&rendered.tokens, max_tokens, lookup_window);
        let lookup_ms = lookup_t0.elapsed().as_secs_f64() * 1_000.0;
        let attach_ms = attach_t0.elapsed().as_secs_f64() * 1_000.0;
        if has_active_decode {
            self.time_debt.record_contended_prefill(attach_ms);
        }
        if trace {
            metal::log_debug!(
                metal::log::LogDomain::Engine,
                model = qwen4::MODEL_TYPE,
                "admit prompt={prompt_len} cached={cached_tokens} attach={attach_ms:.2}ms \
                 render={render_ms:.2}ms match={match_ms:.2}ms dequant={dequant_ms:.2}ms \
                 restore={restore_ms:.2}ms drafter={drafter_ms:.2}ms lookup={lookup_ms:.2}ms"
            );
        }

        let shared_full_chunks = Arc::new(Mutex::new(base_full_chunks.clone()));
        Some(PrefillingQwen4Job {
            job,
            session,
            sampler,
            gpu_sampler,
            spec_lane,
            lookup_index,
            base_full_chunks,
            shared_full_chunks,
            streamer,
            prompt_tokens: rendered.tokens,
            cursor: cached_tokens,
            cached_tokens,
            cache_creation_tokens: 0,
            pending_cache_creation_tokens: None,
            checkpoint_depths,
            checkpoint_idx: 0,
            lcp_anchor: active_lcp_anchor,
            max_tokens,
            ignore_eos,
            thinking_budget,
            multimodal: rendered.multimodal,
            enqueue_seq,
            overtaken_count: 0,
        })
    }

    /// Reuse a cached prompt-only [`LookupIndex`] when `tokens` extends a recent
    /// conversation prefix (`>= 4096` tokens), extending only the new delta
    /// synchronously so suffix lookup is ready from decode Round 0.
    fn take_or_build_lookup_index(
        &mut self,
        tokens: &[u32],
        max_tokens: Option<usize>,
        lookup_window: usize,
    ) -> AsyncLookupIndex {
        if lookup_window == 0 || max_tokens.is_some_and(|m| m <= 1) {
            return AsyncLookupIndex::from_ready(LookupIndex::with_window(0));
        }
        let tail = if tokens.len() > lookup_window {
            &tokens[tokens.len() - lookup_window..]
        } else {
            tokens
        };
        if tail.len() >= 4_096 {
            let best_idx = self
                .prompt_lookup_cache
                .iter()
                .enumerate()
                .filter(|(_, idx)| {
                    let cached = idx.tokens();
                    cached.len() >= 4_096
                        && cached.len() <= tail.len()
                        && tail[..cached.len()] == *cached
                })
                .max_by_key(|(_, idx)| idx.len())
                .map(|(pos, _)| pos);
            if let Some(pos) = best_idx {
                if let Some(mut reused) = self.prompt_lookup_cache.remove(pos) {
                    let delta_start = reused.len();
                    if delta_start < tail.len() {
                        reused.extend(&tail[delta_start..]);
                    }
                    self.store_prompt_lookup_index(reused.clone());
                    return AsyncLookupIndex::from_ready(reused);
                }
            }
        }
        AsyncLookupIndex::new(tokens, max_tokens, lookup_window)
    }

    fn store_prompt_lookup_index(&mut self, index: LookupIndex) {
        if index.len() < 4_096 {
            return;
        }
        if let Some(pos) = self
            .prompt_lookup_cache
            .iter()
            .position(|existing| existing.tokens() == index.tokens())
        {
            self.prompt_lookup_cache.remove(pos);
        }
        self.prompt_lookup_cache.push_front(index);
        while self.prompt_lookup_cache.len() > MAX_CACHED_PROMPT_LOOKUP_INDICES {
            self.prompt_lookup_cache.pop_back();
        }
    }

    fn cache_prompt_lookup_index(&mut self, lookup: &mut AsyncLookupIndex) {
        if let Some(ready) = lookup.try_clone_ready() {
            self.store_prompt_lookup_index(ready);
        }
    }

    fn drain_returned_capture_slots(&mut self) {
        let mut returned = Vec::new();
        if let Some(rx) = &self.capture_slot_return_rx {
            while let Ok(slot) = rx.try_recv() {
                returned.push(slot);
            }
        }
        for slot in returned {
            self.release_capture_slot(slot);
        }
    }

    fn acquire_capture_slot(&mut self) -> Option<Qwen4CaptureSlot> {
        if self.prefix_cache.is_none() || self.capture_slot_cap == 0 {
            return None;
        }
        self.drain_returned_capture_slots();
        if let Some(mut slot) = self.capture_slot_pool.pop() {
            slot.gpu_cap.clear_qsa_capture();
            return Some(slot);
        }
        if self.capture_slots_allocated < self.capture_slot_cap {
            let use_gpu_gdn_i8 = self.cached_state_format == CachedStateFormat::Int8;
            if let Ok(gpu_cap) = self
                .model
                .allocate_gpu_state_capture_with_gdn_i8(use_gpu_gdn_i8)
            {
                let drafter_cap = if let Some(spec) = self.speculator.as_ref() {
                    let geom = spec.drafter.geometry();
                    match DrafterGpuStateCapture::new(self.model.device(), &geom) {
                        Ok(dcap) => Some(dcap),
                        Err(_) => return None,
                    }
                } else {
                    None
                };
                self.capture_slots_allocated += 1;
                return Some(Qwen4CaptureSlot {
                    gpu_cap,
                    drafter_cap,
                });
            }
        }
        // Pool is at capacity and all slots are currently in flight on
        // `ckpt_worker`: wait cleanly for one returned slot so memory stays
        // strictly bounded under extreme backpressure.
        let rx = self.capture_slot_return_rx.as_ref()?;
        let mut slot = rx.recv().ok()?;
        slot.gpu_cap.clear_qsa_capture();
        Some(slot)
    }

    fn release_capture_slot(&mut self, mut slot: Qwen4CaptureSlot) {
        slot.gpu_cap.clear_qsa_capture();
        // Prevent sticky `> 256 MiB` `qsa_staging_buf` bloat after cold
        // multi-chunk warmups by dropping oversized capture slots instead of
        // parking them permanently in `capture_slot_pool`.
        let base_bytes = slot
            .gpu_cap
            .total_elems()
            .saturating_mul(std::mem::size_of::<f32>());
        let max_retained_bytes = base_bytes
            .saturating_mul(if slot.gpu_cap.is_gdn_i8() { 2 } else { 1 })
            .saturating_add(MAX_RETAINED_QSA_STAGING_BYTES);
        if slot.gpu_cap.byte_len() > max_retained_bytes {
            drop(slot);
            self.capture_slots_allocated = self.capture_slots_allocated.saturating_sub(1);
            return;
        }
        self.capture_slot_pool.push(slot);
    }

    fn submit_checkpoint_job(&mut self, job: PendingCkptPersistJob) -> bool {
        let depth = job.prefix_tokens.len();
        if let Some(worker) = &self.ckpt_worker {
            match worker.submit(job) {
                Ok(()) => return true,
                Err(returned) => {
                    if let PendingCkptPayload::GpuCapture { slot, .. } = returned.payload {
                        self.release_capture_slot(slot);
                    }
                    return false;
                }
            }
        }
        if let Some(cache_mtx) = self.prefix_cache.as_ref().map(Arc::clone) {
            let materialized = match job.payload {
                PendingCkptPayload::HostSnapshot {
                    snap,
                    gdn_i8,
                    drafter_snap,
                } => Ok((snap, gdn_i8, drafter_snap, None)),
                PendingCkptPayload::GpuCapture {
                    slot,
                    host_meta,
                    drafter_captured_on_gpu,
                    drafter_snap_fallback,
                    shared_full_chunks,
                } => {
                    let res =
                        slot.gpu_cap
                            .materialize_chunked(&host_meta)
                            .and_then(|(snap, gdn_i8)| {
                                let drafter_snap = if drafter_captured_on_gpu {
                                    let Some(dcap) = slot.drafter_cap.as_ref() else {
                                        return Err(Qwen4ModelError::InvalidSession(
                                            "missing drafter GPU capture slot".to_owned(),
                                        ));
                                    };
                                    let dsnap = dcap.materialize().map_err(|err| {
                                        Qwen4ModelError::InvalidSnapshot(err.to_string())
                                    })?;
                                    Some(dsnap)
                                } else {
                                    drafter_snap_fallback
                                };
                                Ok((snap, gdn_i8, drafter_snap))
                            });
                    self.release_capture_slot(slot);
                    res.map(|(snap, gdn_i8, drafter_snap)| {
                        (snap, gdn_i8, drafter_snap, shared_full_chunks)
                    })
                }
            };
            if let Ok((snap, gdn_i8, drafter_snap, shared_full_chunks)) = materialized {
                if let Some(shared) = shared_full_chunks {
                    let mut guard = shared.lock().unwrap_or_else(|p| p.into_inner());
                    if snap.full_chunks.len() > guard.len() {
                        *guard = snap.full_chunks.clone();
                    }
                }
                let ckpt = match gdn_i8 {
                    Some(gdn_i8) => {
                        Qwen4CachedCheckpoint::from_gpu_i8_parts(snap, gdn_i8, drafter_snap)
                    }
                    None => Qwen4CachedCheckpoint::from_parts(
                        snap,
                        job.cached_state_format,
                        drafter_snap,
                    ),
                };
                let tokens_owned = Arc::unwrap_or_clone(job.prefix_tokens);
                let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                if cache.insert(tokens_owned, Arc::new(ckpt)) {
                    if let Some(slot) = job.cache_creation_slot {
                        slot.fetch_max(depth.saturating_sub(job.cached_tokens), Ordering::Release);
                    }
                    return true;
                }
            }
        } else if let PendingCkptPayload::GpuCapture { slot, .. } = job.payload {
            self.release_capture_slot(slot);
        }
        false
    }

    fn submit_checkpoint_persist(
        &mut self,
        prefix_tokens: Vec<u32>,
        snap: Qwen4ChunkedSnapshot,
        gdn_i8: Option<Vec<GdnInt8SnapshotEntry>>,
        drafter_snap: Option<DrafterContextSnapshot>,
        cached_tokens: usize,
        cache_creation_slot: Option<Arc<AtomicUsize>>,
    ) -> bool {
        let job = PendingCkptPersistJob {
            job_id: 0,
            prefix_tokens: Arc::new(prefix_tokens),
            payload: PendingCkptPayload::HostSnapshot {
                snap,
                gdn_i8,
                drafter_snap,
            },
            cached_state_format: self.cached_state_format,
            cached_tokens,
            cache_creation_slot,
        };
        self.submit_checkpoint_job(job)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_gpu_checkpoint_persist(
        &mut self,
        prefix_tokens: Vec<u32>,
        slot: Qwen4CaptureSlot,
        host_meta: Qwen4GpuCaptureHostMeta,
        drafter_captured_on_gpu: bool,
        drafter_snap_fallback: Option<DrafterContextSnapshot>,
        shared_full_chunks: Option<SharedFullChunks>,
        cached_tokens: usize,
        cache_creation_slot: Option<Arc<AtomicUsize>>,
    ) -> bool {
        let job = PendingCkptPersistJob {
            job_id: 0,
            prefix_tokens: Arc::new(prefix_tokens),
            payload: PendingCkptPayload::GpuCapture {
                slot,
                host_meta,
                drafter_captured_on_gpu,
                drafter_snap_fallback,
                shared_full_chunks,
            },
            cached_state_format: self.cached_state_format,
            cached_tokens,
            cache_creation_slot,
        };
        self.submit_checkpoint_job(job)
    }

    fn release_capture_bundles(&mut self, bundles: &mut Vec<PlannedGpuCheckpoint>) {
        for bundle in bundles.drain(..) {
            self.release_capture_slot(bundle.slot);
        }
    }

    fn plan_gpu_checkpoint_at(
        &mut self,
        pre: &PrefillingQwen4Job,
        ns_hash: u64,
        depth: usize,
        row_end: usize,
    ) -> Option<PlannedGpuCheckpoint> {
        let mut slot = self.acquire_capture_slot()?;
        let chunk_ids = compute_chunk_prefix_ids(ns_hash, &pre.prompt_tokens[..depth]);
        let mut existing_full = pre
            .shared_full_chunks
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let full_count = depth / QWEN4_KV_CHUNK_TOKENS;
        let mut matched_full = 0usize;
        while matched_full < full_count {
            if let Some((ex_id, ex_arc)) = existing_full.get(matched_full) {
                if *ex_id == chunk_ids[matched_full]
                    && ex_arc.token_count == QWEN4_KV_CHUNK_TOKENS
                    && ex_arc.kv_format == pre.session.kv_format()
                    && ex_arc.indexer_format == pre.session.indexer_format()
                {
                    matched_full += 1;
                    continue;
                }
            }
            break;
        }
        // Also reuse any contiguous full chunks already resident in
        // `prefix_cache` (non-blocking `try_lock`) so cold warmups and
        // concurrent sibling conversations avoid re-staging full-prefix
        // QSA buffers into `qsa_staging_buf`.
        if matched_full < full_count {
            if let Some(cache_mtx) = &self.prefix_cache {
                if let Ok(cache) = cache_mtx.try_lock() {
                    let hot_map = cache.find_hot_chunks(&chunk_ids[matched_full..full_count]);
                    existing_full.truncate(matched_full);
                    while matched_full < full_count {
                        let cid = chunk_ids[matched_full];
                        if let Some(hot_arc) = hot_map.get(&cid) {
                            if hot_arc.token_count == QWEN4_KV_CHUNK_TOKENS
                                && hot_arc.kv_format == pre.session.kv_format()
                                && hot_arc.indexer_format == pre.session.indexer_format()
                            {
                                existing_full.push((cid, Arc::clone(hot_arc)));
                                matched_full += 1;
                                continue;
                            }
                        }
                        break;
                    }
                }
            }
        }
        let qsa_start_tok = matched_full * QWEN4_KV_CHUNK_TOKENS;
        if slot
            .gpu_cap
            .prepare_qsa_capture(self.model.device(), &pre.session, qsa_start_tok, depth)
            .is_ok()
        {
            Some(PlannedGpuCheckpoint {
                depth,
                row_end,
                slot,
                chunk_ids,
                existing_full,
                drafter_captured_on_gpu: false,
            })
        } else {
            self.release_capture_slot(slot);
            None
        }
    }

    fn record_reached_checkpoints(
        &mut self,
        pre: &mut PrefillingQwen4Job,
        mut gpu_ckpt_bundles: Vec<PlannedGpuCheckpoint>,
    ) {
        if pre.multimodal.is_some() {
            self.release_capture_bundles(&mut gpu_ckpt_bundles);
            return;
        }
        let Some(ns_hash) = self.prefix_cache_ns_hash else {
            self.release_capture_bundles(&mut gpu_ckpt_bundles);
            return;
        };
        let cur_seq = pre.session.seq_len();
        while let Some(&depth) = pre.checkpoint_depths.get(pre.checkpoint_idx) {
            if depth > cur_seq {
                break;
            }
            pre.checkpoint_idx += 1;
            if let Some(pos) = gpu_ckpt_bundles.iter().position(|b| b.depth == depth) {
                let PlannedGpuCheckpoint {
                    slot,
                    chunk_ids,
                    existing_full,
                    drafter_captured_on_gpu,
                    ..
                } = gpu_ckpt_bundles.remove(pos);
                let drafter_snap_fallback = if pre.spec_lane.is_none() || drafter_captured_on_gpu {
                    None
                } else if depth == cur_seq {
                    let fallback = match (&self.speculator, &pre.spec_lane) {
                        (Some(spec), Some(sl))
                            if sl.synced_len() == depth && sl.pending_commit.is_none() =>
                        {
                            sl.context.snapshot(&spec.drafter.geometry()).ok()
                        }
                        _ => None,
                    };
                    if fallback.is_none() {
                        self.release_capture_slot(slot);
                        continue;
                    }
                    fallback
                } else {
                    // Interior checkpoint cannot snapshot live drafter context once
                    // `session.seq_len()` has advanced past `depth`.
                    self.release_capture_slot(slot);
                    continue;
                };
                if let Ok(host_meta) = pre.session.capture_gpu_host_meta_at(
                    depth,
                    &pre.prompt_tokens[..depth],
                    chunk_ids.clone(),
                    existing_full,
                ) {
                    #[cfg(test)]
                    {
                        self.gpu_state_capture_checkpoints += 1;
                        self.async_gpu_ckpt_handoffs += 1;
                    }
                    pre.session.record_resident_chunks(&chunk_ids);
                    let slot_atomic = Arc::clone(
                        pre.pending_cache_creation_tokens
                            .get_or_insert_with(|| Arc::new(AtomicUsize::new(0))),
                    );
                    let _ = self.submit_gpu_checkpoint_persist(
                        pre.prompt_tokens[..depth].to_vec(),
                        slot,
                        host_meta,
                        drafter_captured_on_gpu && pre.spec_lane.is_some(),
                        drafter_snap_fallback,
                        Some(Arc::clone(&pre.shared_full_chunks)),
                        pre.cached_tokens,
                        Some(slot_atomic),
                    );
                    if pre.max_tokens == Some(1)
                        && depth == pre.prompt_tokens.len()
                        && self.estimate_ckpt_admissible(depth, pre.session.kv_format())
                    {
                        pre.cache_creation_tokens = pre
                            .cache_creation_tokens
                            .max(depth.saturating_sub(pre.cached_tokens));
                    }
                    continue;
                }
                self.release_capture_slot(slot);
            }
            if depth == cur_seq {
                let drafter_snap = match (&self.speculator, &pre.spec_lane) {
                    (Some(spec), Some(sl))
                        if sl.synced_len() == depth && sl.pending_commit.is_none() =>
                    {
                        sl.context.snapshot(&spec.drafter.geometry()).ok()
                    }
                    _ => None,
                };
                if pre.spec_lane.is_some() && drafter_snap.is_none() {
                    continue;
                }
                let chunk_ids = compute_chunk_prefix_ids(ns_hash, &pre.prompt_tokens[..depth]);
                let existing_full = pre
                    .shared_full_chunks
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone();
                let captured = pre
                    .session
                    .snapshot_chunked(&chunk_ids, &existing_full)
                    .map(|snap| (snap, None));
                if let Ok((snap, gdn_i8)) = captured {
                    pre.session.record_resident_chunks(&chunk_ids);
                    pre.base_full_chunks = snap.full_chunks.clone();
                    {
                        let mut guard = pre
                            .shared_full_chunks
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        if snap.full_chunks.len() > guard.len() {
                            *guard = snap.full_chunks.clone();
                        }
                    }
                    let slot = Arc::clone(
                        pre.pending_cache_creation_tokens
                            .get_or_insert_with(|| Arc::new(AtomicUsize::new(0))),
                    );
                    let _ = self.submit_checkpoint_persist(
                        pre.prompt_tokens[..depth].to_vec(),
                        snap,
                        gdn_i8,
                        drafter_snap,
                        pre.cached_tokens,
                        Some(slot),
                    );
                    if pre.max_tokens == Some(1)
                        && depth == pre.prompt_tokens.len()
                        && self.estimate_ckpt_admissible(depth, pre.session.kv_format())
                    {
                        pre.cache_creation_tokens = pre
                            .cache_creation_tokens
                            .max(depth.saturating_sub(pre.cached_tokens));
                    }
                }
            }
        }
        self.release_capture_bundles(&mut gpu_ckpt_bundles);
    }

    fn estimate_ckpt_admissible(&self, depth: usize, kv_format: metal::kv_pool::KvFormat) -> bool {
        let Some(cache_mtx) = &self.prefix_cache else {
            return false;
        };
        let (hot_budget, session_cap) = {
            let cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            (cache.hot_budget_bytes, cache.session_admission_bytes)
        };
        let est = qwen4_full_context_checkpoint_bytes(
            self.model.config(),
            depth,
            kv_format,
            self.cached_state_format,
            self.speculator
                .as_ref()
                .map(|s| s.drafter.geometry())
                .as_ref(),
        );
        est <= hot_budget.min(session_cap)
    }

    fn can_use_in_loop_prefill_checkpoints(&self, pre: &PrefillingQwen4Job) -> bool {
        pre.multimodal.is_none()
            && self.prefix_cache.is_some()
            && self.prefix_cache_ns_hash.is_some()
            && self.capture_slot_cap > 0
            && !(pre.spec_lane.is_some()
                && self
                    .speculator
                    .as_ref()
                    .is_some_and(|s| s.drafter.is_uzu_speculator()))
    }

    fn plan_next_prefill_chunk_end(
        &self,
        pre: &PrefillingQwen4Job,
        next_cursor: usize,
        has_active_decode: bool,
    ) -> usize {
        let prompt_len = pre.prompt_tokens.len();
        if next_cursor >= prompt_len {
            return prompt_len;
        }
        let next_max_chunk = plan_contended_prefill_chunk_rows(
            &self.prefill_tracker,
            next_cursor,
            prompt_len,
            None,
            None,
            qwen4_min_contended_chunk_rows(next_cursor),
            PREFILL_COLD_CHUNK_ROWS,
            has_active_decode,
        )
        .max(1);
        let natural_end = prompt_len.min(next_cursor + next_max_chunk);
        if self.can_use_in_loop_prefill_checkpoints(pre) {
            let mut in_chunk = 0usize;
            for &depth in pre.checkpoint_depths.iter().skip(pre.checkpoint_idx) {
                if depth <= next_cursor {
                    continue;
                }
                if depth > natural_end {
                    break;
                }
                in_chunk += 1;
                if in_chunk == self.capture_slot_cap {
                    // Only snap if an additional checkpoint still falls inside `natural_end`.
                    let has_more = pre
                        .checkpoint_depths
                        .iter()
                        .skip(pre.checkpoint_idx)
                        .any(|&d| d > depth && d <= natural_end);
                    if has_more {
                        return depth;
                    }
                    break;
                }
            }
            return natural_end;
        }
        let mut next_end = natural_end;
        for &depth in pre.checkpoint_depths.iter().skip(pre.checkpoint_idx) {
            if depth > next_cursor && depth < next_end {
                next_end = depth;
                break;
            }
        }
        next_end
    }

    fn step_prefill_slot(
        &mut self,
        mut pre: PrefillingQwen4Job,
        has_active_decode: bool,
        intake: &mut ContinuousIntake<'_>,
    ) -> PrefillStepOutcome {
        if let Some(spec) = &mut self.speculator {
            let _ = spec.invalidate_draft_ahead();
        }
        let _fg_guard = self
            .cold_chunk_store
            .as_ref()
            .map(|store| store.begin_foreground_io());
        if pre.job.is_cancelled() {
            let events = Arc::clone(&pre.job.events);
            pre.job.finish(
                Outcome::new(FinishReason::Cancelled, pre.prompt_tokens.len(), 0, None)
                    .with_cache_usage(pre.cached_tokens, pre.effective_cache_creation_tokens()),
            );
            intake.forget_job(&events);
            self.recycle_prefill(pre);
            return PrefillStepOutcome::Aborted;
        }

        let prompt_len = pre.prompt_tokens.len();
        let remaining = prompt_len.saturating_sub(pre.cursor);
        if remaining == 0 {
            let events = Arc::clone(&pre.job.events);
            pre.job.fail(invalid("empty prefill tail"));
            intake.forget_job(&events);
            self.recycle_prefill(pre);
            return PrefillStepOutcome::Aborted;
        }

        let max_chunk = plan_contended_prefill_chunk_rows(
            &self.prefill_tracker,
            pre.cursor,
            prompt_len,
            None,
            None,
            qwen4_min_contended_chunk_rows(pre.cursor),
            PREFILL_COLD_CHUNK_ROWS,
            has_active_decode,
        )
        .max(1);

        // Zero-split multi-checkpoint prefill (`S7a`): keep all checkpoints inside
        // `[pre.cursor + 1 ..= natural_end]` (up to `capture_slot_cap`) in ONE
        // unsplit forward pass using `forward_prefill_with_checkpoints_graph`
        // whenever capture slots can cover them.
        let natural_end = prompt_len.min(pre.cursor + max_chunk);
        let mut in_chunk_depths: Vec<usize> = pre
            .checkpoint_depths
            .iter()
            .skip(pre.checkpoint_idx)
            .copied()
            .filter(|&d| d > pre.cursor && d <= natural_end)
            .collect();
        let can_in_loop = self.can_use_in_loop_prefill_checkpoints(&pre);
        let mut target_end = natural_end;
        let mut ckpt_bundles: Vec<PlannedGpuCheckpoint> = Vec::new();
        if !in_chunk_depths.is_empty() {
            if can_in_loop {
                if in_chunk_depths.len() > self.capture_slot_cap {
                    in_chunk_depths.truncate(self.capture_slot_cap);
                    target_end = *in_chunk_depths
                        .last()
                        .expect("capture_slot_cap > 0 checked above");
                }
                let ns_hash = self.prefix_cache_ns_hash.expect("checked can_in_loop");
                let mut acquired_all = true;
                for &depth in &in_chunk_depths {
                    if let Some(bundle) =
                        self.plan_gpu_checkpoint_at(&pre, ns_hash, depth, depth - pre.cursor)
                    {
                        ckpt_bundles.push(bundle);
                    } else {
                        acquired_all = false;
                        break;
                    }
                }
                if !acquired_all {
                    let has_interior = in_chunk_depths.iter().any(|&d| d < target_end);
                    if has_interior {
                        // Cannot capture interior checkpoints without GPU capture slots:
                        // release partial slots and fall back cleanly to splitting at the
                        // first planned checkpoint depth.
                        self.release_capture_bundles(&mut ckpt_bundles);
                        target_end = in_chunk_depths[0];
                        if let Some(bundle) = self.plan_gpu_checkpoint_at(
                            &pre,
                            ns_hash,
                            target_end,
                            target_end - pre.cursor,
                        ) {
                            ckpt_bundles.push(bundle);
                        }
                    }
                }
            } else {
                target_end = in_chunk_depths[0];
                if pre.multimodal.is_none() && self.prefix_cache.is_some() {
                    if let Some(ns_hash) = self.prefix_cache_ns_hash {
                        if let Some(bundle) = self.plan_gpu_checkpoint_at(
                            &pre,
                            ns_hash,
                            target_end,
                            target_end - pre.cursor,
                        ) {
                            ckpt_bundles.push(bundle);
                        }
                    }
                }
            }
        }

        let is_final_chunk = target_end == prompt_len;
        let slice = &pre.prompt_tokens[pre.cursor..target_end];
        let chunk_rows = slice.len();
        let kv_before = pre.session.seq_len();
        let has_interior_ckpt = ckpt_bundles.iter().any(|b| b.row_end < chunk_rows);
        let spec_active = self.speculator.is_some()
            && pre.spec_lane.is_some()
            && (pre.checkpoint_depths.get(pre.checkpoint_idx).is_some()
                || pre.max_tokens != Some(1));
        // Sliding-window-capped DFlash2 prefill commit: skip ring rows that will be
        // completely overwritten before the next checkpoint snapshot or decode step.
        let (spec_skip_rows, spec_commit_rows) = if spec_active {
            let next_needed_end = pre
                .checkpoint_depths
                .get(pre.checkpoint_idx)
                .copied()
                .unwrap_or(prompt_len)
                .min(prompt_len);
            let window = self
                .speculator
                .as_ref()
                .expect("checked spec_active")
                .drafter
                .geometry()
                .sliding_window
                .max(1);
            let needed_from = next_needed_end.saturating_sub(window);
            if needed_from >= target_end {
                (chunk_rows, 0usize)
            } else if needed_from > kv_before {
                (needed_from - kv_before, target_end - needed_from)
            } else {
                (0usize, chunk_rows)
            }
        } else {
            (0usize, 0usize)
        };
        let spec_rotary_base = kv_before.saturating_add(spec_skip_rows) as u64;
        let need_spec_capture = spec_active && spec_commit_rows > 0;
        if need_spec_capture {
            if let Some(spec) = &mut self.speculator {
                if let Err(err) = spec.ensure_capture_rows(&mut self.model, chunk_rows) {
                    self.release_capture_bundles(&mut ckpt_bundles);
                    let events = Arc::clone(&pre.job.events);
                    pre.job.fail(err);
                    intake.forget_job(&events);
                    self.recycle_prefill(pre);
                    return PrefillStepOutcome::Aborted;
                }
            }
            self.model.set_external_capture_enabled(true);
        } else {
            self.model.set_external_capture_enabled(false);
        }

        let chunk_start = Instant::now();

        let (chunk_positions, chunk_vision_indices, chunk_vision_embeds) = if let Some(mm) =
            &pre.multimodal
        {
            let pos_slice = &mm.positions[pre.cursor..target_end];
            let h = self.info.hidden_size;
            let mut local_idx = Vec::new();
            let mut local_emb = Vec::new();
            for (vis_slot, &global_tok_idx) in mm.token_indices.iter().enumerate() {
                if global_tok_idx >= pre.cursor && global_tok_idx < target_end {
                    local_idx.push(global_tok_idx - pre.cursor);
                    local_emb.extend_from_slice(&mm.embeddings[vis_slot * h..(vis_slot + 1) * h]);
                }
            }
            (Some(pos_slice), local_idx, local_emb)
        } else {
            (None, Vec::new(), Vec::new())
        };

        let vision_inj = if chunk_vision_indices.is_empty() {
            None
        } else {
            Some(VisionInjection {
                token_indices: &chunk_vision_indices,
                embeddings: &chunk_vision_embeds,
            })
        };

        // Schedule cross-chunk async PLE read-ahead for chunk `k + 1` before
        // submitting chunk `k` so NVMe reader threads overlap with chunk `k` GPU execution.
        if !is_final_chunk {
            let next_end = self.plan_next_prefill_chunk_end(&pre, target_end, has_active_decode);
            let next_vision_mask = pre
                .multimodal
                .as_ref()
                .and_then(|mm| build_chunk_vision_mask(&mm.token_indices, target_end, next_end));
            self.model
                .schedule_next_chunk_ple_readahead_with_vision_mask(
                    &pre.prompt_tokens[target_end..next_end],
                    next_vision_mask.as_deref(),
                );
        } else {
            self.model.cancel_ple_chunk_readahead();
        }

        // Fold DFlash2 prefill context commits into the single target prefill
        // command graph whenever eligible, eliminating the second CB + sync stall.
        let fold_spec_in_graph = if need_spec_capture {
            if let (Some(spec), Some(sl)) = (&mut self.speculator, &mut pre.spec_lane) {
                match spec.prepare_prefill_commit_in_graph_with_rope(
                    self.model.device(),
                    sl,
                    spec_commit_rows,
                    spec_rotary_base,
                    has_interior_ckpt,
                ) {
                    Ok(ready) => ready,
                    Err(err) => {
                        self.release_capture_bundles(&mut ckpt_bundles);
                        let events = Arc::clone(&pre.job.events);
                        pre.job.fail(err);
                        intake.forget_job(&events);
                        self.recycle_prefill(pre);
                        return PrefillStepOutcome::Aborted;
                    }
                }
            } else {
                false
            }
        } else {
            false
        };

        let mut drafter_cap_work: Vec<(usize, usize, Option<DrafterGpuStateCapture>, bool)> =
            ckpt_bundles
                .iter_mut()
                .map(|b| (b.depth, b.row_end, b.slot.drafter_cap.take(), false))
                .collect();
        let logits_opt = {
            let in_loop_ckpts: Vec<Qwen4InLoopCheckpoint<'_>> = ckpt_bundles
                .iter()
                .map(|b| Qwen4InLoopCheckpoint {
                    row_end: b.row_end,
                    capture: &b.slot.gpu_cap,
                })
                .collect();
            let model = &mut self.model;
            let speculator = self.speculator.as_mut();
            let spec_lane_opt = pre.spec_lane.as_mut();
            let drafter_caps_mut = &mut drafter_cap_work;
            model.forward_prefill_with_checkpoints_graph(
                &mut pre.session,
                slice,
                chunk_positions,
                vision_inj,
                is_final_chunk,
                &in_loop_ckpts,
                |enc| {
                    if fold_spec_in_graph {
                        if let (Some(spec), Some(sl)) = (speculator, spec_lane_opt) {
                            if spec_skip_rows > 0 {
                                sl.context.committed = spec_rotary_base;
                                sl.context.clear_staged();
                            }
                            let mut seg_row = spec_skip_rows;
                            for (depth, row_end, dcap_opt, captured) in drafter_caps_mut.iter_mut()
                            {
                                let seg_end = *row_end;
                                if seg_end > seg_row {
                                    let seg_rows = seg_end - seg_row;
                                    let rope_off = seg_row - spec_skip_rows;
                                    let seg_rotary = (kv_before + seg_row) as u64;
                                    spec.encode_prefill_commit_in_graph_at(
                                        enc,
                                        sl,
                                        seg_row,
                                        seg_rows,
                                        seg_rotary,
                                        rope_off,
                                        has_interior_ckpt,
                                    )?;
                                    seg_row = seg_end;
                                }
                                if let Some(dcap) = dcap_opt.as_mut() {
                                    if sl.synced_len() == *depth
                                        && sl.pending_commit.is_none()
                                        && !spec.drafter.has_staged_capture(&sl.context)
                                    {
                                        let geom = spec.drafter.geometry();
                                        sl.context.encode_gpu_snapshot(enc, &geom, dcap).map_err(
                                            |e| metal::nn::GpuError::Encode(e.to_string()),
                                        )?;
                                        *captured = true;
                                    }
                                }
                            }
                            if chunk_rows > seg_row {
                                let seg_rows = chunk_rows - seg_row;
                                let rope_off = seg_row - spec_skip_rows;
                                let seg_rotary = (kv_before + seg_row) as u64;
                                spec.encode_prefill_commit_in_graph_at(
                                    enc,
                                    sl,
                                    seg_row,
                                    seg_rows,
                                    seg_rotary,
                                    rope_off,
                                    has_interior_ckpt,
                                )?;
                            }
                        }
                    }
                    Ok(())
                },
            )
        };
        for (bundle, (_, _, dcap, captured)) in ckpt_bundles.iter_mut().zip(drafter_cap_work) {
            bundle.slot.drafter_cap = dcap;
            bundle.drafter_captured_on_gpu = captured;
        }
        let logits_opt = match logits_opt {
            Ok(logits_opt) => logits_opt,
            Err(err) => {
                self.release_capture_bundles(&mut ckpt_bundles);
                let events = Arc::clone(&pre.job.events);
                pre.job.fail(map_qwen4_error(err));
                intake.forget_job(&events);
                self.recycle_prefill(pre);
                return PrefillStepOutcome::Aborted;
            }
        };
        #[cfg(test)]
        {
            self.single_graph_prefill_chunks += 1;
        }
        if spec_active && spec_commit_rows == 0 {
            if let Some(sl) = &mut pre.spec_lane {
                sl.context.committed = target_end as u64;
                sl.context.clear_staged();
            }
        }

        let defer_final_housekeeping = is_final_chunk
            && pre
                .thinking_budget
                .as_ref()
                .is_none_or(|b| !b.has_pending_close());

        if need_spec_capture && !fold_spec_in_graph && !defer_final_housekeeping {
            if let (Some(spec), Some(sl)) = (&self.speculator, &mut pre.spec_lane) {
                if spec_skip_rows > 0 {
                    sl.context.committed = spec_rotary_base;
                    sl.context.clear_staged();
                }
                if let Err(err) = spec.commit_captured_for_lane(
                    &self.model,
                    sl,
                    spec_skip_rows,
                    spec_commit_rows,
                    spec_rotary_base,
                ) {
                    self.release_capture_bundles(&mut ckpt_bundles);
                    let events = Arc::clone(&pre.job.events);
                    pre.job.fail(err);
                    intake.forget_job(&events);
                    self.recycle_prefill(pre);
                    return PrefillStepOutcome::Aborted;
                }
            }
        }

        let chunk_ms = chunk_start.elapsed().as_secs_f64() * 1_000.0;
        // Only feed chunks large enough to amortize the 256-expert MoE fixed
        // weight-read cost into the latency tracker; tiny cached continuation
        // suffixes (< 256 rows) are fixed-overhead dominated and would
        // otherwise poison `ms/row`.
        let min_obs_rows = 256usize;
        if chunk_rows >= min_obs_rows {
            self.prefill_tracker
                .observe_at_kv(chunk_rows, kv_before, chunk_ms);
        }

        pre.cursor = target_end;
        if !defer_final_housekeeping {
            self.record_reached_checkpoints(&mut pre, std::mem::take(&mut ckpt_bundles));
        }

        if !is_final_chunk {
            if has_active_decode {
                let total_prefill_ms = chunk_start.elapsed().as_secs_f64() * 1_000.0;
                self.time_debt.record_contended_prefill(total_prefill_ms);
            }
            return PrefillStepOutcome::StillPrefilling(Box::new(pre));
        }

        let logits = logits_opt.expect("final prefill chunk requested last logits");

        // Final chunk reached: handle immediate thinking_budget == 0 closure if active.
        let immediate_inject = pre
            .thinking_budget
            .as_mut()
            .filter(|b| b.has_pending_close())
            .map(ThinkingBudgetState::take_pending_close)
            .unwrap_or_default();

        let rope_delta = pre.multimodal.as_ref().map_or(0, |mm| mm.rope_delta);
        let final_logits = if !immediate_inject.is_empty() {
            let inject_before = pre.session.seq_len();
            if inject_before + immediate_inject.len() > self.info.context {
                let events = Arc::clone(&pre.job.events);
                pre.job.finish(
                    Outcome::new(FinishReason::ContextFull, prompt_len, 0, None)
                        .with_cache_usage(pre.cached_tokens, pre.effective_cache_creation_tokens()),
                );
                intake.forget_job(&events);
                self.recycle_prefill(pre);
                if has_active_decode {
                    let total_prefill_ms = chunk_start.elapsed().as_secs_f64() * 1_000.0;
                    self.time_debt.record_contended_prefill(total_prefill_ms);
                }
                return PrefillStepOutcome::CompletedImmediately;
            }
            for &tok in &immediate_inject {
                pre.sampler.push_history(tok);
                pre.gpu_sampler.push_history(tok);
            }
            if need_spec_capture {
                if let Some(spec) = &mut self.speculator {
                    if let Err(err) =
                        spec.ensure_capture_rows(&mut self.model, immediate_inject.len())
                    {
                        let events = Arc::clone(&pre.job.events);
                        pre.job.fail(err);
                        intake.forget_job(&events);
                        self.recycle_prefill(pre);
                        return PrefillStepOutcome::Aborted;
                    }
                }
                self.model.set_external_capture_enabled(true);
            }
            let base_pos = inject_before as i32 + rope_delta;
            let inject_pos: Vec<[i32; 3]> = (0..immediate_inject.len())
                .map(|i| {
                    let p = base_pos + i as i32;
                    [p, p, p]
                })
                .collect();
            let pos_opt = if rope_delta != 0 {
                Some(inject_pos.as_slice())
            } else {
                None
            };
            let fold_inj_spec = if need_spec_capture {
                if let (Some(spec), Some(sl)) = (&mut self.speculator, &mut pre.spec_lane) {
                    match spec.prepare_prefill_commit_in_graph(
                        self.model.device(),
                        sl,
                        immediate_inject.len(),
                        inject_before as u64,
                    ) {
                        Ok(ready) => ready,
                        Err(err) => {
                            let events = Arc::clone(&pre.job.events);
                            pre.job.fail(err);
                            intake.forget_job(&events);
                            self.recycle_prefill(pre);
                            return PrefillStepOutcome::Aborted;
                        }
                    }
                } else {
                    false
                }
            } else {
                false
            };
            let inj_logits = {
                let model = &mut self.model;
                let speculator = self.speculator.as_mut();
                let spec_lane_opt = pre.spec_lane.as_mut();
                model.forward_prefill_with_graph(
                    &mut pre.session,
                    &immediate_inject,
                    pos_opt,
                    None,
                    true,
                    None,
                    |enc| {
                        if fold_inj_spec {
                            if let (Some(spec), Some(sl)) = (speculator, spec_lane_opt) {
                                spec.encode_prefill_commit_in_graph(
                                    enc,
                                    sl,
                                    0,
                                    immediate_inject.len(),
                                    inject_before as u64,
                                )?;
                            }
                        }
                        Ok(())
                    },
                )
            };
            let inj_logits = match inj_logits {
                Ok(Some(l)) => l,
                Ok(None) => unreachable!("immediate_inject requested last logits"),
                Err(err) => {
                    let events = Arc::clone(&pre.job.events);
                    pre.job.fail(map_qwen4_error(err));
                    intake.forget_job(&events);
                    self.recycle_prefill(pre);
                    return PrefillStepOutcome::Aborted;
                }
            };
            if need_spec_capture && !fold_inj_spec {
                if let (Some(spec), Some(sl)) = (&self.speculator, &mut pre.spec_lane) {
                    if let Err(err) = spec.commit_captured_for_lane(
                        &self.model,
                        sl,
                        0,
                        immediate_inject.len(),
                        inject_before as u64,
                    ) {
                        let events = Arc::clone(&pre.job.events);
                        pre.job.fail(err);
                        intake.forget_job(&events);
                        self.recycle_prefill(pre);
                        return PrefillStepOutcome::Aborted;
                    }
                }
            }
            inj_logits
        } else {
            logits
        };

        // Emit any forced thinking closure text before sampling token 0.
        if !immediate_inject.is_empty() {
            if let Ok(bytes) = self.tokenizer.decode_bytes(&immediate_inject) {
                match pre.streamer.push_bytes(&bytes) {
                    StreamPushOutcome::Continue(Some(text)) => {
                        if !pre.job.send_chunk(text) {
                            let events = Arc::clone(&pre.job.events);
                            pre.job.finish(
                                Outcome::new(FinishReason::Cancelled, prompt_len, 0, None)
                                    .with_cache_usage(
                                        pre.cached_tokens,
                                        pre.effective_cache_creation_tokens(),
                                    ),
                            );
                            intake.forget_job(&events);
                            self.recycle_prefill(pre);
                            return PrefillStepOutcome::Aborted;
                        }
                    }
                    StreamPushOutcome::Stopped { emit, matched } => {
                        if let Some(text) = emit {
                            let _ = pre.job.send_chunk(text);
                        }
                        let events = Arc::clone(&pre.job.events);
                        pre.job.finish(
                            Outcome::new(FinishReason::StopString, prompt_len, 0, Some(matched))
                                .with_cache_usage(
                                    pre.cached_tokens,
                                    pre.effective_cache_creation_tokens(),
                                ),
                        );
                        intake.forget_job(&events);
                        self.recycle_prefill(pre);
                        if has_active_decode {
                            let total_prefill_ms = chunk_start.elapsed().as_secs_f64() * 1_000.0;
                            self.time_debt.record_contended_prefill(total_prefill_ms);
                        }
                        return PrefillStepOutcome::CompletedImmediately;
                    }
                    StreamPushOutcome::Continue(None) => {}
                }
            }
        }

        let first_token = match pre.sampler.sample(&final_logits) {
            Ok(tok) => tok,
            Err(err) => {
                self.release_capture_bundles(&mut ckpt_bundles);
                let events = Arc::clone(&pre.job.events);
                pre.job.fail(err);
                intake.forget_job(&events);
                self.recycle_prefill(pre);
                return PrefillStepOutcome::Aborted;
            }
        };
        pre.gpu_sampler.push_history(first_token);

        let mut token_history = pre.prompt_tokens;
        if !immediate_inject.is_empty() {
            token_history.extend_from_slice(&immediate_inject);
        }

        let deferred_ckpt = if defer_final_housekeeping {
            Some((
                pre.checkpoint_depths,
                pre.checkpoint_idx,
                pre.shared_full_chunks,
                pre.multimodal.is_some(),
            ))
        } else {
            None
        };

        self.cache_prompt_lookup_index(&mut pre.lookup_index);
        let lane_id = self.alloc_lane_id();
        let mut lane = ActiveQwen4Lane {
            lane_id,
            job: pre.job,
            session: pre.session,
            sampler: pre.sampler,
            gpu_sampler: pre.gpu_sampler,
            spec_lane: pre.spec_lane,
            lookup_index: pre.lookup_index,
            lookup_acceptance: LookupAcceptance::new(),
            ema_pos_accepts: default_spec_pos_accepts(),
            ema_pos_trials: default_spec_pos_trials(),
            last_tree_estimates: None,
            spec_stats: SpecRunStats::default(),
            token_history,
            streamer: pre.streamer,
            prompt_tokens_len: prompt_len,
            cached_tokens: pre.cached_tokens,
            cache_creation_tokens: pre.cache_creation_tokens,
            pending_cache_creation_tokens: pre.pending_cache_creation_tokens,
            pending_token: first_token,
            generated_tokens: 0,
            max_tokens: pre.max_tokens,
            ignore_eos: pre.ignore_eos,
            thinking_budget: pre.thinking_budget,
            rope_delta,
        };

        // For `max_tokens == Some(1)` with deferred final checkpoint persistence,
        // populate `cache_creation_tokens` deterministically from the admissible
        // planned checkpoint depth so SSE Token 0 and `Outcome` flush immediately
        // without blocking on `ckpt_worker.wait_idle()`.
        if defer_final_housekeeping && lane.max_tokens == Some(1) {
            if let Some((ref ckpt_depths, ckpt_idx, _, is_mm)) = deferred_ckpt {
                if !is_mm
                    && self.prefix_cache_ns_hash.is_some()
                    && ckpt_depths[ckpt_idx..].contains(&prompt_len)
                    && self.estimate_ckpt_admissible(prompt_len, lane.session.kv_format())
                {
                    lane.cache_creation_tokens = lane
                        .cache_creation_tokens
                        .max(prompt_len.saturating_sub(lane.cached_tokens));
                }
            }
        }

        // Emit the first sampled token and check EOS / stop / max_tokens / context
        // BEFORE final drafter commit and prefix-checkpoint snapshot so TTFT does not
        // wait on host checkpoint persistence.
        let cur_seq = lane.session.seq_len();
        let keep_alive = match self.process_emitted_token(&mut lane, first_token, cur_seq, intake) {
            Qwen4EmitOutcome::Continue => true,
            Qwen4EmitOutcome::Finished => false,
            Qwen4EmitOutcome::TriggerThinkingClose {
                token,
                close_tokens,
            } => {
                if need_spec_capture && !fold_spec_in_graph && defer_final_housekeeping {
                    if let (Some(spec), Some(sl)) = (&self.speculator, &mut lane.spec_lane) {
                        if sl.synced_len() == kv_before {
                            if spec_skip_rows > 0 {
                                sl.context.committed = spec_rotary_base;
                                sl.context.clear_staged();
                            }
                            let _ = spec.commit_captured_for_lane(
                                &self.model,
                                sl,
                                spec_skip_rows,
                                spec_commit_rows,
                                spec_rotary_base,
                            );
                        }
                    }
                }
                self.complete_thinking_close(&mut lane, token, &close_tokens, intake)
            }
        };

        if let Some((ckpt_depths, mut ckpt_idx, shared_full_chunks, is_mm)) = deferred_ckpt {
            if need_spec_capture && lane.session.seq_len() == prompt_len {
                if let (Some(spec), Some(sl)) = (&self.speculator, &mut lane.spec_lane) {
                    if sl.synced_len() == kv_before {
                        if spec_skip_rows > 0 {
                            sl.context.committed = spec_rotary_base;
                            sl.context.clear_staged();
                        }
                        if let Err(err) = spec.commit_captured_for_lane(
                            &self.model,
                            sl,
                            spec_skip_rows,
                            spec_commit_rows,
                            spec_rotary_base,
                        ) {
                            if keep_alive {
                                self.release_capture_bundles(&mut ckpt_bundles);
                                let events = Arc::clone(&lane.job.events);
                                lane.job.fail(err);
                                intake.forget_job(&events);
                                self.recycle_lane(lane);
                                return PrefillStepOutcome::Aborted;
                            }
                        }
                    }
                }
            }
            if !is_mm && lane.session.seq_len() == prompt_len {
                if let Some(ns_hash) = self.prefix_cache_ns_hash {
                    let cur_seq = lane.session.seq_len();
                    while let Some(&depth) = ckpt_depths.get(ckpt_idx) {
                        if depth > cur_seq {
                            break;
                        }
                        ckpt_idx += 1;
                        if let Some(pos) = ckpt_bundles.iter().position(|b| b.depth == depth) {
                            let PlannedGpuCheckpoint {
                                slot,
                                chunk_ids,
                                existing_full,
                                drafter_captured_on_gpu,
                                ..
                            } = ckpt_bundles.remove(pos);
                            let drafter_snap_fallback =
                                if lane.spec_lane.is_none() || drafter_captured_on_gpu {
                                    None
                                } else if depth == cur_seq {
                                    let fallback = match (&self.speculator, &lane.spec_lane) {
                                        (Some(spec), Some(sl))
                                            if sl.synced_len() == depth
                                                && sl.pending_commit.is_none() =>
                                        {
                                            sl.context.snapshot(&spec.drafter.geometry()).ok()
                                        }
                                        _ => None,
                                    };
                                    if fallback.is_none() {
                                        self.release_capture_slot(slot);
                                        continue;
                                    }
                                    fallback
                                } else {
                                    self.release_capture_slot(slot);
                                    continue;
                                };
                            if let Ok(host_meta) = lane.session.capture_gpu_host_meta_at(
                                depth,
                                &lane.token_history[..depth],
                                chunk_ids.clone(),
                                existing_full,
                            ) {
                                #[cfg(test)]
                                {
                                    self.gpu_state_capture_checkpoints += 1;
                                    self.async_gpu_ckpt_handoffs += 1;
                                }
                                lane.session.record_resident_chunks(&chunk_ids);
                                let slot_atomic = Arc::clone(
                                    lane.pending_cache_creation_tokens
                                        .get_or_insert_with(|| Arc::new(AtomicUsize::new(0))),
                                );
                                let _ = self.submit_gpu_checkpoint_persist(
                                    lane.token_history[..depth].to_vec(),
                                    slot,
                                    host_meta,
                                    drafter_captured_on_gpu && lane.spec_lane.is_some(),
                                    drafter_snap_fallback,
                                    Some(Arc::clone(&shared_full_chunks)),
                                    lane.cached_tokens,
                                    Some(slot_atomic),
                                );
                                continue;
                            }
                            self.release_capture_slot(slot);
                        }
                        if depth == cur_seq {
                            let drafter_snap = match (&self.speculator, &lane.spec_lane) {
                                (Some(spec), Some(sl))
                                    if sl.synced_len() == depth && sl.pending_commit.is_none() =>
                                {
                                    sl.context.snapshot(&spec.drafter.geometry()).ok()
                                }
                                _ => None,
                            };
                            if lane.spec_lane.is_some() && drafter_snap.is_none() {
                                continue;
                            }
                            let chunk_ids =
                                compute_chunk_prefix_ids(ns_hash, &lane.token_history[..depth]);
                            let existing_full = shared_full_chunks
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .clone();
                            let captured = lane
                                .session
                                .snapshot_chunked(&chunk_ids, &existing_full)
                                .map(|snap| (snap, None));
                            if let Ok((snap, gdn_i8)) = captured {
                                lane.session.record_resident_chunks(&chunk_ids);
                                {
                                    let mut guard = shared_full_chunks
                                        .lock()
                                        .unwrap_or_else(|p| p.into_inner());
                                    if snap.full_chunks.len() > guard.len() {
                                        *guard = snap.full_chunks.clone();
                                    }
                                }
                                let slot = Arc::clone(
                                    lane.pending_cache_creation_tokens
                                        .get_or_insert_with(|| Arc::new(AtomicUsize::new(0))),
                                );
                                let _ = self.submit_checkpoint_persist(
                                    lane.token_history[..depth].to_vec(),
                                    snap,
                                    gdn_i8,
                                    drafter_snap,
                                    lane.cached_tokens,
                                    Some(slot),
                                );
                            }
                        }
                    }
                }
            }
        }
        self.release_capture_bundles(&mut ckpt_bundles);

        // Credit time debt whenever decode lanes were already active OR this
        // prefill just transitioned into an active decode lane (starting the
        // TTST clock), preventing a waiting prefill chunk from starving Token 2.
        if has_active_decode || keep_alive {
            let total_prefill_ms = chunk_start.elapsed().as_secs_f64() * 1_000.0;
            self.time_debt.record_contended_prefill(total_prefill_ms);
        }

        if keep_alive {
            PrefillStepOutcome::ReadyToDecode(Box::new(lane))
        } else {
            lane.spec_stats
                .emit_summary(MODEL_TYPE, lane.session.seq_len(), lane.generated_tokens);
            self.recycle_lane(lane);
            PrefillStepOutcome::CompletedImmediately
        }
    }

    /// Batch-prefill 2..=max_concurrency text-only prompts/suffixes (`sum(rem) <=
    /// PREFILL_COLD_CHUNK_ROWS`, no interior prefix checkpoints or immediate thinking
    /// closure) in a single `forward_prefill_lanes_last` submission so simultaneous
    /// short bursts and Multi-Turn `80%` suffix waves share one GPU prefill pass.
    fn step_short_prefill_batch(
        &mut self,
        mut batch: Vec<PrefillingQwen4Job>,
        has_active_decode: bool,
        intake: &mut ContinuousIntake<'_>,
    ) -> Vec<ActiveQwen4Lane> {
        if let Some(spec) = &mut self.speculator {
            let _ = spec.invalidate_draft_ahead();
        }
        batch.retain_mut(|pre| {
            if pre.job.is_cancelled() {
                let events = Arc::clone(&pre.job.events);
                pre.job.finish(
                    Outcome::new(FinishReason::Cancelled, pre.prompt_tokens.len(), 0, None)
                        .with_cache_usage(pre.cached_tokens, pre.effective_cache_creation_tokens()),
                );
                intake.forget_job(&events);
                return false;
            }
            true
        });
        if batch.is_empty() {
            return Vec::new();
        }
        if batch.len() == 1 {
            let only = batch.pop().unwrap();
            return match self.step_prefill_slot(only, has_active_decode, intake) {
                PrefillStepOutcome::ReadyToDecode(lane) => vec![*lane],
                _ => Vec::new(),
            };
        }

        let total_rows: usize = batch
            .iter()
            .map(|p| p.prompt_tokens.len().saturating_sub(p.cursor))
            .sum();
        let need_spec_capture = self.speculator.is_some()
            && batch.iter().any(|p| {
                p.spec_lane.is_some()
                    && (!p.checkpoint_depths.is_empty() || p.max_tokens != Some(1))
            });
        if need_spec_capture {
            if let Some(spec) = &mut self.speculator {
                if let Err(err) = spec.ensure_capture_rows(&mut self.model, total_rows) {
                    for pre in batch {
                        let events = Arc::clone(&pre.job.events);
                        pre.job.fail(GenerationError::Device(err.to_string()));
                        intake.forget_job(&events);
                        self.recycle_prefill(pre);
                    }
                    return Vec::new();
                }
            }
            self.model.set_external_capture_enabled(true);
        } else {
            self.model.set_external_capture_enabled(false);
        }

        let kv_befores: Vec<usize> = batch.iter().map(|p| p.session.seq_len()).collect();
        let chunk_lens: Vec<usize> = batch
            .iter()
            .map(|p| p.prompt_tokens.len().saturating_sub(p.cursor))
            .collect();
        let batch_start = Instant::now();
        let logits_res = {
            let mut inputs: Vec<Qwen4SpecLaneInput<'_>> = batch
                .iter_mut()
                .map(|pre| Qwen4SpecLaneInput {
                    session: &mut pre.session,
                    token_ids: &pre.prompt_tokens[pre.cursor..],
                    positions: None,
                    tree: None,
                })
                .collect();
            self.model.forward_prefill_lanes_last(&mut inputs)
        };
        let all_logits = match logits_res {
            Ok(l) => l,
            Err(err) => {
                let err_str = err.to_string();
                for pre in batch {
                    let events = Arc::clone(&pre.job.events);
                    pre.job.fail(GenerationError::Device(err_str.clone()));
                    intake.forget_job(&events);
                    self.recycle_prefill(pre);
                }
                return Vec::new();
            }
        };

        let elapsed_ms = batch_start.elapsed().as_secs_f64() * 1_000.0;
        self.prefill_tracker
            .observe_at_kv(total_rows, kv_befores[0], elapsed_ms);

        let any_boundary_checkpoint = batch
            .iter()
            .any(|p| p.checkpoint_depths.get(p.checkpoint_idx).is_some());
        if need_spec_capture {
            let mut row_off = 0usize;
            for (idx, pre) in batch.iter_mut().enumerate() {
                let rows = chunk_lens[idx];
                if let Some(sl) = &mut pre.spec_lane {
                    sl.defer_commit(row_off, rows, kv_befores[idx] as u64);
                }
                row_off += rows;
            }
        }

        // Emit Token 0 over SSE for all jobs in the batch BEFORE flushing drafter
        // commits or persisting boundary checkpoints so TTFT never stalls on cache I/O.
        type BatchCkptMeta = (Vec<usize>, usize, SharedFullChunks, bool);
        let vocab_size = self.info.vocab_size;
        let mut out_lanes = Vec::with_capacity(batch.len());
        let mut out_lane_ckpts: Vec<Option<BatchCkptMeta>> = Vec::with_capacity(batch.len());
        let mut finished_for_ckpt: Vec<(ActiveQwen4Lane, BatchCkptMeta)> = Vec::new();
        for (idx, mut pre) in batch.into_iter().enumerate() {
            let prompt_len = pre.prompt_tokens.len();
            pre.cursor = prompt_len;
            let has_boundary_ckpt = pre.multimodal.is_none()
                && self.prefix_cache_ns_hash.is_some()
                && pre
                    .checkpoint_depths
                    .get(pre.checkpoint_idx)
                    .is_some_and(|&d| d == prompt_len);
            if has_boundary_ckpt
                && pre.max_tokens == Some(1)
                && self.estimate_ckpt_admissible(prompt_len, pre.session.kv_format())
            {
                pre.cache_creation_tokens = pre
                    .cache_creation_tokens
                    .max(prompt_len.saturating_sub(pre.cached_tokens));
            }
            let row_logits = &all_logits[idx * vocab_size..(idx + 1) * vocab_size];
            let first_token = match pre.sampler.sample(row_logits) {
                Ok(tok) => tok,
                Err(err) => {
                    let events = Arc::clone(&pre.job.events);
                    pre.job.fail(err);
                    intake.forget_job(&events);
                    self.recycle_prefill(pre);
                    continue;
                }
            };
            pre.gpu_sampler.push_history(first_token);
            self.cache_prompt_lookup_index(&mut pre.lookup_index);
            let ckpt_meta = has_boundary_ckpt.then(|| {
                (
                    pre.checkpoint_depths,
                    pre.checkpoint_idx,
                    pre.shared_full_chunks,
                    pre.multimodal.is_some(),
                )
            });
            let lane_id = self.alloc_lane_id();
            let mut lane = ActiveQwen4Lane {
                lane_id,
                job: pre.job,
                session: pre.session,
                sampler: pre.sampler,
                gpu_sampler: pre.gpu_sampler,
                spec_lane: pre.spec_lane,
                lookup_index: pre.lookup_index,
                lookup_acceptance: LookupAcceptance::new(),
                ema_pos_accepts: default_spec_pos_accepts(),
                ema_pos_trials: default_spec_pos_trials(),
                last_tree_estimates: None,
                spec_stats: SpecRunStats::default(),
                token_history: pre.prompt_tokens,
                streamer: pre.streamer,
                prompt_tokens_len: prompt_len,
                cached_tokens: pre.cached_tokens,
                cache_creation_tokens: pre.cache_creation_tokens,
                pending_cache_creation_tokens: pre.pending_cache_creation_tokens,
                pending_token: first_token,
                generated_tokens: 0,
                max_tokens: pre.max_tokens,
                ignore_eos: pre.ignore_eos,
                thinking_budget: pre.thinking_budget,
                rope_delta: 0,
            };
            let cur_seq = lane.session.seq_len();
            let keep_alive =
                match self.process_emitted_token(&mut lane, first_token, cur_seq, intake) {
                    Qwen4EmitOutcome::Continue => true,
                    Qwen4EmitOutcome::Finished => false,
                    Qwen4EmitOutcome::TriggerThinkingClose {
                        token,
                        close_tokens,
                    } => self.complete_thinking_close(&mut lane, token, &close_tokens, intake),
                };
            if keep_alive {
                out_lanes.push(lane);
                out_lane_ckpts.push(ckpt_meta);
            } else if let Some(meta) = ckpt_meta {
                finished_for_ckpt.push((lane, meta));
            } else {
                lane.spec_stats.emit_summary(
                    MODEL_TYPE,
                    lane.session.seq_len(),
                    lane.generated_tokens,
                );
                self.recycle_lane(lane);
            }
        }

        if any_boundary_checkpoint {
            if need_spec_capture {
                if let Some(spec) = &mut self.speculator {
                    let mut refs: Vec<&mut Qwen4SpecLane> = out_lanes
                        .iter_mut()
                        .zip(out_lane_ckpts.iter())
                        .filter_map(|(lane, ckpt)| {
                            ckpt.as_ref()?;
                            lane.spec_lane
                                .as_mut()
                                .filter(|sl| sl.pending_commit.is_some())
                        })
                        .chain(finished_for_ckpt.iter_mut().filter_map(|(lane, _)| {
                            lane.spec_lane
                                .as_mut()
                                .filter(|sl| sl.pending_commit.is_some())
                        }))
                        .collect();
                    if !refs.is_empty() {
                        let _ = spec.flush_pending_lanes(&self.model, &mut refs);
                    }
                }
            }
            if let Some(ns_hash) = self.prefix_cache_ns_hash {
                let mut persist_lane_ckpt =
                    |lane: &mut ActiveQwen4Lane,
                     ckpt_depths: &[usize],
                     ckpt_idx: usize,
                     shared_full_chunks: &SharedFullChunks,
                     is_mm: bool| {
                        if is_mm || lane.session.seq_len() != lane.prompt_tokens_len {
                            return;
                        }
                        let mut idx = ckpt_idx;
                        while let Some(&depth) = ckpt_depths.get(idx) {
                            if depth > lane.session.seq_len() {
                                break;
                            }
                            idx += 1;
                            if depth != lane.session.seq_len() {
                                continue;
                            }
                            let drafter_snap = match (&self.speculator, &lane.spec_lane) {
                                (Some(spec), Some(sl))
                                    if sl.synced_len() == depth && sl.pending_commit.is_none() =>
                                {
                                    sl.context.snapshot(&spec.drafter.geometry()).ok()
                                }
                                _ => None,
                            };
                            if lane.spec_lane.is_some() && drafter_snap.is_none() {
                                continue;
                            }
                            let chunk_ids =
                                compute_chunk_prefix_ids(ns_hash, &lane.token_history[..depth]);
                            let existing_full = shared_full_chunks
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .clone();
                            if let Ok(snap) =
                                lane.session.snapshot_chunked(&chunk_ids, &existing_full)
                            {
                                lane.session.record_resident_chunks(&chunk_ids);
                                {
                                    let mut guard = shared_full_chunks
                                        .lock()
                                        .unwrap_or_else(|p| p.into_inner());
                                    if snap.full_chunks.len() > guard.len() {
                                        *guard = snap.full_chunks.clone();
                                    }
                                }
                                let slot = Arc::clone(
                                    lane.pending_cache_creation_tokens
                                        .get_or_insert_with(|| Arc::new(AtomicUsize::new(0))),
                                );
                                let _ = self.submit_checkpoint_persist(
                                    lane.token_history[..depth].to_vec(),
                                    snap,
                                    None,
                                    drafter_snap,
                                    lane.cached_tokens,
                                    Some(slot),
                                );
                            }
                        }
                    };
                for (lane, ckpt_opt) in out_lanes.iter_mut().zip(out_lane_ckpts.iter()) {
                    if let Some((depths, ckpt_idx, shared_full, is_mm)) = ckpt_opt {
                        persist_lane_ckpt(lane, depths, *ckpt_idx, shared_full, *is_mm);
                    }
                }
                for (lane, (depths, ckpt_idx, shared_full, is_mm)) in finished_for_ckpt.iter_mut() {
                    persist_lane_ckpt(lane, depths, *ckpt_idx, shared_full, *is_mm);
                }
                drop(persist_lane_ckpt);
                for (lane, _) in finished_for_ckpt {
                    lane.spec_stats.emit_summary(
                        MODEL_TYPE,
                        lane.session.seq_len(),
                        lane.generated_tokens,
                    );
                    self.recycle_lane(lane);
                }
            } else {
                for (lane, _) in finished_for_ckpt {
                    lane.spec_stats.emit_summary(
                        MODEL_TYPE,
                        lane.session.seq_len(),
                        lane.generated_tokens,
                    );
                    self.recycle_lane(lane);
                }
            }
        }

        // Flush surviving short-prompt capture rows after emitting TTFT chunks,
        // leaving up to `block_size` trailing rows per lane to fuse with round-1 draft!
        if need_spec_capture && !out_lanes.is_empty() {
            if let Some(spec) = &mut self.speculator {
                let block_size = spec.drafter.config().block_size.max(1);
                let mut refs: Vec<&mut Qwen4SpecLane> = out_lanes
                    .iter_mut()
                    .filter_map(|l| l.spec_lane.as_mut())
                    .filter(|sl| sl.pending_commit.is_some())
                    .collect();
                if !refs.is_empty() {
                    let mut saved_tails: Vec<Option<PendingQwen4Commit>> = vec![None; refs.len()];
                    if refs.len() >= 2 {
                        for (i, sl) in refs.iter_mut().enumerate() {
                            if let Some(c) = sl.pending_commit.as_mut() {
                                if c.rows > block_size {
                                    let head = c.rows - block_size;
                                    saved_tails[i] = Some(PendingQwen4Commit {
                                        slot_row_offset: c.slot_row_offset + head,
                                        rows: block_size,
                                        rotary_base: c.rotary_base + head as u64,
                                    });
                                    c.rows = head;
                                } else {
                                    saved_tails[i] = sl.pending_commit.take();
                                }
                            }
                        }
                    }
                    if let Err(err) = spec.flush_pending_lanes(&self.model, &mut refs) {
                        let err_str = err.to_string();
                        for lane in out_lanes.drain(..) {
                            let events = Arc::clone(&lane.job.events);
                            lane.job.fail(GenerationError::Device(err_str.clone()));
                            intake.forget_job(&events);
                            self.recycle_lane(lane);
                        }
                        return Vec::new();
                    }
                    for (sl, tail) in refs.into_iter().zip(saved_tails) {
                        if let Some(t) = tail {
                            sl.pending_commit = Some(t);
                        }
                    }
                }
            }
        }
        if has_active_decode || !out_lanes.is_empty() {
            let total_batch_ms = batch_start.elapsed().as_secs_f64() * 1_000.0;
            self.time_debt.record_contended_prefill(total_batch_ms);
        }
        out_lanes
    }

    /// Evaluate a single newly drawn `token` against cancellation, EOS, UTF-8
    /// streaming, stop strings, thinking-budget transition, `max_tokens`, and
    /// `expected_seq_len >= context`.
    ///
    /// Callers must have already advanced `lane.sampler` and `lane.gpu_sampler`
    /// for `token` before invoking this method.
    fn process_emitted_token(
        &self,
        lane: &mut ActiveQwen4Lane,
        token: u32,
        expected_seq_len: usize,
        intake: &mut ContinuousIntake<'_>,
    ) -> Qwen4EmitOutcome {
        if lane.job.is_cancelled() {
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(
                Outcome::new(
                    FinishReason::Cancelled,
                    lane.prompt_tokens_len,
                    lane.generated_tokens,
                    None,
                )
                .with_cache_usage(lane.cached_tokens, lane.effective_cache_creation_tokens()),
            );
            intake.forget_job(&events);
            return Qwen4EmitOutcome::Finished;
        }

        if !lane.ignore_eos && self.eos.contains(&token) {
            let tail =
                std::mem::replace(&mut lane.streamer, Qwen4TextStreamer::new(Vec::new())).finish();
            if let Some(text) = tail {
                let _ = lane.job.send_chunk(text);
            }
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(
                Outcome::new(
                    FinishReason::Eos,
                    lane.prompt_tokens_len,
                    lane.generated_tokens,
                    None,
                )
                .with_cache_usage(lane.cached_tokens, lane.effective_cache_creation_tokens()),
            );
            intake.forget_job(&events);
            return Qwen4EmitOutcome::Finished;
        }

        lane.generated_tokens += 1;
        lane.token_history.push(token);
        lane.lookup_index.push_token(token);

        let bytes = self.tokenizer.decode_bytes(&[token]).unwrap_or_default();
        match lane.streamer.push_bytes(&bytes) {
            StreamPushOutcome::Continue(Some(text)) => {
                if !lane.job.send_chunk(text) {
                    let events = Arc::clone(&lane.job.events);
                    lane.job.finish(
                        Outcome::new(
                            FinishReason::Cancelled,
                            lane.prompt_tokens_len,
                            lane.generated_tokens,
                            None,
                        )
                        .with_cache_usage(
                            lane.cached_tokens,
                            lane.effective_cache_creation_tokens(),
                        ),
                    );
                    intake.forget_job(&events);
                    return Qwen4EmitOutcome::Finished;
                }
            }
            StreamPushOutcome::Stopped { emit, matched } => {
                if let Some(text) = emit {
                    let _ = lane.job.send_chunk(text);
                }
                let events = Arc::clone(&lane.job.events);
                lane.job.finish(
                    Outcome::new(
                        FinishReason::StopString,
                        lane.prompt_tokens_len,
                        lane.generated_tokens,
                        Some(matched),
                    )
                    .with_cache_usage(lane.cached_tokens, lane.effective_cache_creation_tokens()),
                );
                intake.forget_job(&events);
                return Qwen4EmitOutcome::Finished;
            }
            StreamPushOutcome::Continue(None) => {}
        }

        if let Some(budget) = lane.thinking_budget.as_mut() {
            if matches!(
                budget.observe_token(token),
                ThinkingStepOutcome::TriggerClose
            ) {
                let close_tokens = budget.take_pending_close();
                if !close_tokens.is_empty() {
                    return Qwen4EmitOutcome::TriggerThinkingClose {
                        token,
                        close_tokens,
                    };
                }
            }
        }

        if let Some(limit) = lane.max_tokens {
            if lane.generated_tokens >= limit {
                let tail =
                    std::mem::replace(&mut lane.streamer, Qwen4TextStreamer::new(Vec::new()))
                        .finish();
                if let Some(text) = tail {
                    let _ = lane.job.send_chunk(text);
                }
                let events = Arc::clone(&lane.job.events);
                lane.job.finish(
                    Outcome::new(
                        FinishReason::MaxTokens,
                        lane.prompt_tokens_len,
                        lane.generated_tokens,
                        None,
                    )
                    .with_cache_usage(lane.cached_tokens, lane.effective_cache_creation_tokens()),
                );
                intake.forget_job(&events);
                return Qwen4EmitOutcome::Finished;
            }
        }

        if expected_seq_len >= self.info.context {
            let tail =
                std::mem::replace(&mut lane.streamer, Qwen4TextStreamer::new(Vec::new())).finish();
            if let Some(text) = tail {
                let _ = lane.job.send_chunk(text);
            }
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(
                Outcome::new(
                    FinishReason::ContextFull,
                    lane.prompt_tokens_len,
                    lane.generated_tokens,
                    None,
                )
                .with_cache_usage(lane.cached_tokens, lane.effective_cache_creation_tokens()),
            );
            intake.forget_job(&events);
            return Qwen4EmitOutcome::Finished;
        }

        lane.pending_token = token;
        Qwen4EmitOutcome::Continue
    }

    /// Execute forced thinking-budget closure (`[token, close_tokens...]`) on an
    /// already-finalized `lane.session` whose pending speculative capture commits
    /// across all active lanes have been flushed.
    fn complete_thinking_close(
        &mut self,
        lane: &mut ActiveQwen4Lane,
        token: u32,
        close_tokens: &[u32],
        intake: &mut ContinuousIntake<'_>,
    ) -> bool {
        let mut feed = Vec::with_capacity(1 + close_tokens.len());
        feed.push(token);
        feed.extend_from_slice(close_tokens);
        let kv_before = lane.session.seq_len();
        if kv_before + feed.len() > self.info.context {
            let tail =
                std::mem::replace(&mut lane.streamer, Qwen4TextStreamer::new(Vec::new())).finish();
            if let Some(text) = tail {
                let _ = lane.job.send_chunk(text);
            }
            let events = Arc::clone(&lane.job.events);
            lane.job.finish(
                Outcome::new(
                    FinishReason::ContextFull,
                    lane.prompt_tokens_len,
                    lane.generated_tokens,
                    None,
                )
                .with_cache_usage(lane.cached_tokens, lane.effective_cache_creation_tokens()),
            );
            intake.forget_job(&events);
            return false;
        }

        // Flush `lane.spec_lane`'s own pending commit if any before touching capture slots.
        if let (Some(spec), Some(sl)) = (&mut self.speculator, &mut lane.spec_lane) {
            let mut single = [sl];
            if let Err(err) = spec.flush_pending_lanes(&self.model, &mut single) {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(err);
                intake.forget_job(&events);
                return false;
            }
        }

        for &tok in close_tokens {
            lane.sampler.push_history(tok);
            lane.gpu_sampler.push_history(tok);
            lane.token_history.push(tok);
        }

        let need_capture = lane.rope_delta == 0
            && self.speculator.is_some()
            && lane
                .spec_lane
                .as_ref()
                .is_some_and(|sl| sl.synced_len() == kv_before);
        if need_capture {
            if let Some(spec) = &mut self.speculator {
                if let Err(err) = spec.ensure_capture_rows(&mut self.model, feed.len()) {
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(err);
                    intake.forget_job(&events);
                    return false;
                }
            }
            self.model.set_external_capture_enabled(true);
        } else {
            self.model.set_external_capture_enabled(false);
        }

        let base = lane.next_position()[0];
        let pos: Vec<[i32; 3]> = (0..feed.len())
            .map(|i| {
                let p = base + i as i32;
                [p, p, p]
            })
            .collect();
        let pos_opt = if lane.rope_delta != 0 {
            Some(pos.as_slice())
        } else {
            None
        };
        let logits = match self
            .model
            .forward_prefill_last(&mut lane.session, &feed, pos_opt, None)
        {
            Ok(l) => l,
            Err(err) => {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_qwen4_error(err));
                intake.forget_job(&events);
                return false;
            }
        };

        if need_capture {
            if let (Some(spec), Some(sl)) = (&self.speculator, &mut lane.spec_lane) {
                if let Err(err) =
                    spec.commit_captured_for_lane(&self.model, sl, 0, feed.len(), kv_before as u64)
                {
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(err);
                    intake.forget_job(&events);
                    return false;
                }
            }
        }

        if let Ok(close_bytes) = self.tokenizer.decode_bytes(close_tokens) {
            match lane.streamer.push_bytes(&close_bytes) {
                StreamPushOutcome::Continue(Some(text)) => {
                    if !lane.job.send_chunk(text) {
                        let events = Arc::clone(&lane.job.events);
                        lane.job.finish(
                            Outcome::new(
                                FinishReason::Cancelled,
                                lane.prompt_tokens_len,
                                lane.generated_tokens,
                                None,
                            )
                            .with_cache_usage(
                                lane.cached_tokens,
                                lane.effective_cache_creation_tokens(),
                            ),
                        );
                        intake.forget_job(&events);
                        return false;
                    }
                }
                StreamPushOutcome::Stopped { emit, matched } => {
                    if let Some(text) = emit {
                        let _ = lane.job.send_chunk(text);
                    }
                    let events = Arc::clone(&lane.job.events);
                    lane.job.finish(
                        Outcome::new(
                            FinishReason::StopString,
                            lane.prompt_tokens_len,
                            lane.generated_tokens,
                            Some(matched),
                        )
                        .with_cache_usage(
                            lane.cached_tokens,
                            lane.effective_cache_creation_tokens(),
                        ),
                    );
                    intake.forget_job(&events);
                    return false;
                }
                StreamPushOutcome::Continue(None) => {}
            }
        }

        // Also check max_tokens on the pre-close token before sampling after close!
        if let Some(limit) = lane.max_tokens {
            if lane.generated_tokens >= limit {
                let tail =
                    std::mem::replace(&mut lane.streamer, Qwen4TextStreamer::new(Vec::new()))
                        .finish();
                if let Some(text) = tail {
                    let _ = lane.job.send_chunk(text);
                }
                let events = Arc::clone(&lane.job.events);
                lane.job.finish(
                    Outcome::new(
                        FinishReason::MaxTokens,
                        lane.prompt_tokens_len,
                        lane.generated_tokens,
                        None,
                    )
                    .with_cache_usage(lane.cached_tokens, lane.effective_cache_creation_tokens()),
                );
                intake.forget_job(&events);
                return false;
            }
        }

        match lane.sampler.sample(&logits) {
            Ok(next_tok) => {
                lane.gpu_sampler.push_history(next_tok);
                lane.pending_token = next_tok;
                let cur_seq = lane.session.seq_len();
                match self.process_emitted_token(lane, next_tok, cur_seq, intake) {
                    Qwen4EmitOutcome::Continue => true,
                    Qwen4EmitOutcome::Finished => false,
                    Qwen4EmitOutcome::TriggerThinkingClose {
                        token: inner_tok,
                        close_tokens: inner_close,
                    } => self.complete_thinking_close(lane, inner_tok, &inner_close, intake),
                }
            }
            Err(err) => {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(err);
                intake.forget_job(&events);
                false
            }
        }
    }

    fn can_use_1sync_speculative(
        &self,
        active_lanes: &[ActiveQwen4Lane],
        lane_caps: &[usize],
    ) -> bool {
        if self.disable_async_schedule
            || !self.model.can_use_1sync_ple_gpu_gather()
            || metal::attribution::split_requested()
            || active_lanes.is_empty()
            || active_lanes.len() > metal::nn::MAX_QSA_BATCHED_VERIFY_LANES.min(8)
        {
            return false;
        }
        let Some(spec) = self.speculator.as_ref() else {
            return false;
        };
        if spec.confidence_threshold.is_some() || spec.drafter.config().block_size <= 1 {
            return false;
        }
        active_lanes.iter().enumerate().all(|(i, lane)| {
            lane_caps[i] >= 1
                && lane.gpu_sampler.can_batch_rows()
                && (lane.sampler.params.is_greedy()
                    || lane.gpu_sampler.can_use_gpu_meta_tree_reject())
        })
    }

    fn try_step_speculative_lanes_1sync(
        &mut self,
        active_lanes: &mut Vec<ActiveQwen4Lane>,
        lane_caps: &[usize],
        lane_lookup_caps: &[usize],
        intake: &mut ContinuousIntake<'_>,
    ) -> Result<bool, GenerationError> {
        let lane_count = active_lanes.len();
        let round_start = Instant::now();

        let mask_eos_enabled = self.mask_eos_on_ignore_eos;
        let eos_set = &self.eos;
        let suffix_matches: Vec<Option<spec::lookup::SuffixMatch>> = active_lanes
            .iter_mut()
            .enumerate()
            .map(|(i, lane)| {
                let lcap = lane_lookup_caps[i];
                if lcap == 0 {
                    return None;
                }
                let idx = lane.lookup_index.poll_ready();
                let mut m = Qwen4Speculator::query_lookup_index(idx, lane.pending_token, lcap)?;
                if mask_eos_enabled && lane.ignore_eos && !eos_set.is_empty() {
                    if let Some(pos) = m.proposals.iter().position(|tok| eos_set.contains(tok)) {
                        if pos == 0 {
                            return None;
                        }
                        m.proposals.truncate(pos);
                    }
                }
                Some(m)
            })
            .collect();

        let lane_neural_survivals: Vec<[f32; 15]> = active_lanes
            .iter()
            .map(|l| kaplan_meier_survival(&l.ema_pos_accepts, &l.ema_pos_trials))
            .collect();
        let lane_tree_estimates: Vec<Option<[f32; 15]>> =
            active_lanes.iter().map(|l| l.last_tree_estimates).collect();
        let lane_stoch_vec: Vec<bool> = active_lanes
            .iter()
            .map(|l| !l.sampler.params.is_greedy())
            .collect();
        let lane_rem_vec: Vec<Option<usize>> = active_lanes
            .iter()
            .map(ActiveQwen4Lane::remaining_budget_tokens)
            .collect();

        let snap_positions: Vec<usize> = active_lanes.iter().map(|l| l.session.seq_len()).collect();

        // Multi-lane speculative tree verification uses 8-lane batched tree GDN,
        // 8-lane concurrent Phase-0 compaction, and 8-lane TensorOps QSA tree verify
        // on Apple10+ (`lane_count <= 8`), while keeping `lane_count <= 2` on Apple8
        // where batched-8 block-sparse TensorOps kernels are unavailable.
        let supports_batched8_tree = self.model.device().supports_block_sparse_tensor()
            && self
                .model
                .device()
                .max_threads_per_threadgroup(metal::nn::GDN_STEP_TREE_WY_DEFERRED_BATCHED8_KERNEL)
                .is_some()
            && self
                .model
                .device()
                .max_threads_per_threadgroup(
                    metal::nn::BLOCK_SPARSE_GQA_TREE_BUF_TENSOR_HD256_BF16_R8_BATCHED8_KERNEL,
                )
                .is_some();
        let max_tree_lanes = if supports_batched8_tree {
            metal::nn::MAX_QSA_BATCHED_VERIFY_LANES.min(8)
        } else {
            2
        };
        let use_tree = lane_count <= max_tree_lanes
            && crate::speculative::spec_tree_enabled()
            && self
                .model
                .device()
                .max_threads_per_threadgroup(metal::nn::TREE_VERIFY_PREP_GPU_KERNEL)
                .is_some();

        let num_experts = self.model.text_config().num_experts;
        let (
            block_size,
            sel,
            mask_id,
            vocab_size,
            softcap,
            dflash2_softcap_mode,
            softcap_mode,
            cal_greedy,
            cal_sampled,
            fixed_widths,
            allow_wide_flags,
            lookup_offered,
            draft_max_nodes,
            pool_step_costs,
            pool_kv_per_pass_ms,
            pool_min_prob,
            min_proposals_cfg,
        ) = {
            let spec = self.speculator.as_mut().expect("checked above");
            let block_size = spec.drafter.config().block_size;
            let sel = spec.drafter.selector_geometry();
            let mask_id = spec.mask_token_id;
            let vocab_size = spec.drafter.geometry().vocab_size;
            let softcap = spec.drafter.config().final_logit_softcapping;
            let dflash2_softcap_mode = spec.drafter.config().selector_softcap_mode;
            let softcap_mode = match dflash2_softcap_mode {
                dflash2::SelectorSoftcapMode::BeforeCorrection => {
                    metal::nn::DraftSelectSoftcapMode::BeforeCorrection
                }
                dflash2::SelectorSoftcapMode::AfterCorrection => {
                    metal::nn::DraftSelectSoftcapMode::AfterCorrection
                }
            };
            let cal_greedy = spec.calibration_tracker.calibration_for(false);
            let cal_sampled = spec.calibration_tracker.calibration_for(true);

            let lane_lookup_acceptances: Vec<&LookupAcceptance> = active_lanes
                .iter()
                .map(|lane| &lane.lookup_acceptance)
                .collect();
            let Some((fixed_widths, allow_wide_flags, lookup_offered, draft_max_nodes)) = spec
                .plan_1sync_widths(
                    lane_caps,
                    lane_lookup_caps,
                    &lane_neural_survivals,
                    &lane_tree_estimates,
                    use_tree,
                    num_experts,
                    &lane_stoch_vec,
                    &lane_rem_vec,
                    &snap_positions,
                    &suffix_matches,
                    &lane_lookup_acceptances,
                )
            else {
                return Ok(false);
            };
            let pool_step_costs = spec
                .verify_budget_pair
                .step_cost_ms_table(lane_count, metal::nn::DRAFT_SELECT_POOL_MAX_TOTAL_ROWS);
            let pool_kv_per_pass_ms = spec.verify_budget_pair.per_pass_ms_per_1k_kv() as f32;
            let pool_min_prob = spec.verify_budget_pair.config().min_node_probability;
            let min_proposals_cfg = spec.min_proposals;
            (
                block_size,
                sel,
                mask_id,
                vocab_size,
                softcap,
                dflash2_softcap_mode,
                softcap_mode,
                cal_greedy,
                cal_sampled,
                fixed_widths,
                allow_wide_flags,
                lookup_offered,
                draft_max_nodes,
                pool_step_costs,
                pool_kv_per_pass_ms,
                pool_min_prob,
                min_proposals_cfg,
            )
        };

        let mut row_offsets = Vec::with_capacity(lane_count);
        let mut step_bases = Vec::with_capacity(lane_count);
        let mut lane_is_greedy = Vec::with_capacity(lane_count);
        let mut total_rows = 0usize;
        for (lane, &w) in active_lanes.iter().zip(fixed_widths.iter()) {
            row_offsets.push(total_rows);
            step_bases.push(lane.sampler.step);
            lane_is_greedy.push(lane.sampler.params.is_greedy());
            total_rows += w;
        }
        let any_stochastic = lane_is_greedy.iter().any(|&g| !g);

        let single_pending = if lane_count == 1 {
            active_lanes[0]
                .spec_lane
                .as_ref()
                .and_then(|sl| sl.pending_commit)
                .filter(|c| c.rows > 0)
        } else {
            None
        };
        let use_single_scratch = lane_count == 1
            && single_pending.is_none_or(|c| c.slot_row_offset == 0 && c.rows <= block_size);

        let batch_active_slots = sel.positions;

        let mut descs = Vec::with_capacity(lane_count);
        let mut draft_blocks: Vec<Vec<u32>> = Vec::with_capacity(lane_count);
        let mut draft_subsets: Vec<Option<usize>> = Vec::with_capacity(lane_count);
        let lookup_rate_tables: Vec<
            Option<
                [[f32; metal::nn::DRAFT_SELECT_LOOKUP_AGREEMENTS];
                    metal::nn::DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS],
            >,
        > = (0..lane_count)
            .map(|i| {
                if lookup_offered[i] {
                    suffix_matches[i].as_ref().map(|m| {
                        active_lanes[i]
                            .lookup_acceptance
                            .rate_table(!lane_is_greedy[i], m.match_tokens)
                    })
                } else {
                    None
                }
            })
            .collect();
        let eos_mask_vec: Vec<u32> = if self.mask_eos_on_ignore_eos {
            self.eos.iter().copied().collect()
        } else {
            Vec::new()
        };
        let mut all_wide_linear = lane_count > 0;
        // Cross-lane row pooling redistributes rows across `lane_count >= 2`
        // lanes. For `lane_count == 1`, target verify always pays for all
        // `fixed_widths[0]` rows, so we never prune below `fixed_widths[0]`,
        // but when `fixed_widths[0] < 1 + draft_max_nodes[0]` we still run
        // `draft_select_tree_gpu` over the full un-pruned `draft_max_nodes[0]`
        // horizon and compact to `fixed_widths[0]` via `draft_select_tree_pool_rows`
        // so `verify_estimates` stays 100% un-censored and `VerifyBudget` can
        // immediately recover back to full width on the next confident cycle.
        let has_pool_kernel = self
            .model
            .device()
            .max_threads_per_threadgroup(metal::nn::DRAFT_SELECT_TREE_POOL_ROWS_KERNEL)
            .is_some();
        let use_single_uncensored_pool = lane_count == 1
            && use_tree
            && has_pool_kernel
            && total_rows <= metal::nn::DRAFT_SELECT_POOL_MAX_TOTAL_ROWS
            && draft_max_nodes[0] > fixed_widths[0].saturating_sub(1);
        let use_pool_rows = (lane_count >= 2 || use_single_uncensored_pool)
            && use_tree
            && has_pool_kernel
            && total_rows <= metal::nn::DRAFT_SELECT_POOL_MAX_TOTAL_ROWS;
        for (i, lane) in active_lanes.iter().enumerate() {
            let anchor = lane.pending_token;
            let mut blk = vec![mask_id; block_size];
            blk[0] = anchor;
            draft_blocks.push(blk);
            draft_subsets.push(qwen_draft_vocab_leading_for_window(
                anchor,
                &lane.token_history,
                &[],
            ));
            let guaranteed_wide_linear = allow_wide_flags[i]
                && suffix_matches[i]
                    .as_ref()
                    .is_some_and(|m| m.match_tokens >= 10);
            if !guaranteed_wide_linear {
                all_wide_linear = false;
            }
            let max_nodes = if use_pool_rows && !guaranteed_wide_linear {
                draft_max_nodes[i]
                    .max(fixed_widths[i].saturating_sub(1))
                    .min(metal::nn::DRAFT_SELECT_MAX_NODES)
            } else {
                fixed_widths[i].saturating_sub(1)
            };
            let mut desc = if lane_is_greedy[i] {
                metal::nn::DraftSelectTreeLaneDesc::greedy(
                    anchor,
                    max_nodes,
                    batch_active_slots,
                    sel.candidates,
                    cal_greedy.slope,
                    cal_greedy.intercepts,
                )
            } else {
                let p = lane.gpu_sampler.params();
                metal::nn::DraftSelectTreeLaneDesc::stochastic(
                    anchor,
                    max_nodes,
                    batch_active_slots,
                    sel.candidates,
                    p.temperature,
                    p.top_k,
                    p.top_p,
                    p.min_p,
                    lane.gpu_sampler.seed(),
                    lane.sampler.step,
                    cal_sampled.slope,
                    cal_sampled.intercepts,
                )
            }
            .with_softcap(softcap, softcap_mode)
            .with_linear_chain(!use_tree || guaranteed_wide_linear, allow_wide_flags[i]);
            if self.mask_eos_on_ignore_eos && lane.ignore_eos && !eos_mask_vec.is_empty() {
                desc = desc.with_eos_mask(&eos_mask_vec);
            }
            if lookup_offered[i] {
                if let Some(m) = suffix_matches[i].as_ref() {
                    let rates = lookup_rate_tables[i].unwrap_or([[0.0; 4]; 6]);
                    desc = desc.with_lookup(m.match_tokens, &m.proposals, rates);
                }
            }
            descs.push(desc);
        }
        let round_uses_tree = use_tree && !all_wide_linear;
        let pool_params = if round_uses_tree && use_pool_rows {
            let mut stoch_mask = 0u32;
            let mut lane_min_widths = Vec::with_capacity(lane_count);
            for i in 0..lane_count {
                if !lane_is_greedy[i] {
                    stoch_mask |= 1u32 << i;
                }
                let min_w = if lane_count == 1 {
                    fixed_widths[i].max(1)
                } else {
                    (1 + min_proposals_cfg).min(fixed_widths[i]).max(1)
                };
                lane_min_widths.push(min_w);
            }
            let min_total = if lane_count == 1 {
                total_rows
            } else {
                lane_count
            };
            Some(
                metal::nn::DraftSelectPoolParams::new(
                    lane_count,
                    min_total,
                    total_rows,
                    &fixed_widths,
                    &lane_min_widths,
                    &snap_positions,
                    &pool_step_costs,
                    pool_kv_per_pass_ms,
                    pool_min_prob,
                    stoch_mask,
                    any_stochastic,
                    false,
                )
                .map_err(|e| GenerationError::Device(e.to_string()))?,
            )
        } else {
            None
        };

        let select_shape = metal::nn::DraftSelectTreeShape::new(
            lane_count,
            sel.positions,
            sel.candidates,
            any_stochastic,
        )
        .map_err(|e| GenerationError::Device(e.to_string()))?;

        let max_commit_rows = fixed_widths.iter().copied().max().unwrap_or(0);
        let next_lane_ids: Vec<u64> = active_lanes.iter().map(|l| l.lane_id).collect();
        let next_anchors: Vec<u32> = active_lanes.iter().map(|l| l.pending_token).collect();
        let any_pending_commit = active_lanes.iter().any(|l| {
            l.spec_lane
                .as_ref()
                .is_some_and(|sl| sl.pending_commit.is_some())
        });
        let eos_ids_vec: Vec<u32> = self.eos.iter().copied().collect();
        let ignore_eos_vec: Vec<bool> = active_lanes.iter().map(|l| l.ignore_eos).collect();
        let max_retained_vec: Vec<usize> = active_lanes
            .iter()
            .enumerate()
            .map(|(i, lane)| {
                let rem_budget = lane.remaining_budget_tokens().unwrap_or(usize::MAX);
                let ctx_rem = self.info.context.saturating_sub(snap_positions[i]);
                rem_budget.min(ctx_rem).min(u32::MAX as usize)
            })
            .collect();
        let sampler_bufs: Vec<(
            metal::nn::Buffer,
            metal::nn::Buffer,
            Option<metal::nn::Buffer>,
        )> = active_lanes
            .iter()
            .enumerate()
            .map(|(i, lane)| {
                let chosen = lane.gpu_sampler.batch_draw_output_buffer().clone();
                let valid = lane.gpu_sampler.batch_draw_valid_buffer().clone();
                let accepted = (!lane_is_greedy[i])
                    .then(|| lane.gpu_sampler.spec_tree_output_buffers().0.clone());
                (chosen, valid, accepted)
            })
            .collect();
        let sampler_bufs_fit = sampler_bufs.iter().enumerate().all(|(i, (c, v, a))| {
            let need = fixed_widths[i].saturating_mul(256);
            c.len() >= need && v.len() >= need && a.as_ref().is_none_or(|buf| buf.len() >= need)
        });
        let launch_draft_ahead = {
            let spec = self.speculator.as_ref().expect("checked above");
            self.model.is_fully_promoted_resident()
                && spec.is_draft_ahead_enabled()
                && !spec.drafter.is_uzu_speculator()
                && spec.drafter.weights().is_some()
                && block_size > 1
                && (1..=metal::dflash::DRAFT_AHEAD_MAX_LANES).contains(&lane_count)
                && (1..=metal::dflash::DRAFT_AHEAD_MAX_WIDTH).contains(&max_commit_rows)
                && eos_ids_vec.len() <= metal::dflash::DRAFT_AHEAD_MAX_EOS_IDS
                && sampler_bufs_fit
                && active_lanes
                    .iter()
                    .all(|l| l.rope_delta == 0 && l.spec_lane.is_some())
                && self
                    .model
                    .device()
                    .max_threads_per_threadgroup(metal::dflash::DRAFT_AHEAD_PREPARE_KERNEL)
                    .is_some()
        };

        let (
            verify_tokens_buf,
            verify_parent_buf,
            verify_depths_buf,
            verify_anc_masks_buf,
            verify_width_buf,
            verify_estimates_buf,
            spec_meta_buf,
            prepared_batch,
            continued_draft_ahead,
        ) = {
            let spec = self.speculator.as_mut().expect("checked above");
            spec.drain_pending_commit_fence()?;
            spec.ensure_capture_rows(&mut self.model, total_rows)?;

            // Check whether an in-flight `CB2` `draft_ahead` from cycle `t - 1`
            // matches this cycle cleanly (same lane IDs/order, matching anchors,
            // zero pending commits, compatible batch_scratch capacity).
            let mut continued_draft_ahead: Option<DraftAheadState> = None;
            if let Some(mut pending) = spec.draft_ahead.take() {
                let zero_aborts = vec![false; lane_count];
                let needed_rows = lane_count * max_commit_rows.max(block_size);
                let bs_ready = spec.batch_max_lanes >= lane_count
                    && spec.batch_scratch.as_ref().is_some_and(|bs| {
                        bs.tokens.len() >= needed_rows * std::mem::size_of::<u32>()
                    });
                let mut matches = spec.is_draft_ahead_enabled()
                    && !any_pending_commit
                    && bs_ready
                    && pending.state.active_slots() == batch_active_slots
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
                    continued_draft_ahead = Some(pending.state);
                } else {
                    pending
                        .state
                        .wait_idle()
                        .map_err(|e| GenerationError::Device(e.to_string()))?;
                    #[cfg(test)]
                    {
                        spec.draft_ahead_rollback_count += 1;
                    }
                }
            }

            // Ensure `batch_scratch` covers `DRAFT_AHEAD_MAX_WIDTH` BEFORE `CB0`
            // whenever we will launch `CB2` from a non-continued cycle, so cycle
            // `t + 1` never reallocates over live `CB2` outputs.
            if launch_draft_ahead && continued_draft_ahead.is_none() {
                let geom = spec.drafter.geometry();
                let _ = spec.ensure_batch_scratch(self.model.device(), lane_count)?;
                let bs = spec.batch_scratch.as_mut().expect("allocated above");
                bs.ensure_draft_ahead_capacity(
                    self.model.device(),
                    &geom,
                    sel,
                    lane_count,
                    metal::dflash::DRAFT_AHEAD_MAX_WIDTH,
                )
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            }

            let ws = spec.ensure_draft_select_ws(self.model.device(), lane_count)?;
            ws.write_lane_descs(&descs)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            if let Some(ref pp) = pool_params {
                ws.write_pool_params(pp)
                    .map_err(|e| GenerationError::Device(e.to_string()))?;
            }
            let verify_tokens_buf = ws.verify_tokens.clone();
            let verify_parent_buf = ws.verify_parent.clone();
            let verify_depths_buf = ws.verify_depths.clone();
            let verify_anc_masks_buf = ws.verify_anc_masks.clone();
            let verify_width_buf = ws.verify_width.clone();
            let verify_estimates_buf = ws.verify_estimates.clone();
            let spec_meta_buf = ws.spec_meta.clone();

            let prepared_batch = if continued_draft_ahead.is_some() {
                None
            } else if use_single_scratch {
                spec.scratch
                    .write_validated_tokens(&draft_blocks[0], vocab_size)
                    .map_err(|e| GenerationError::Device(e.to_string()))?;
                spec.drafter
                    .prepare_rope_tables(&mut spec.scratch, snap_positions[0] as u64, block_size)
                    .map_err(|e| GenerationError::Device(e.to_string()))?;
                if let Some(c) = single_pending {
                    spec.drafter
                        .prepare_commit_rope_tables(&mut spec.scratch, c.rotary_base, c.rows)
                        .map_err(|e| GenerationError::Device(e.to_string()))?;
                }
                None
            } else {
                let _ = spec.ensure_batch_scratch(self.model.device(), lane_count)?;
                let vocab = borrow_qwen4_vocabulary(&self.model);
                let bs = spec.batch_scratch.as_mut().expect("allocated above");
                let mut batch_lanes: Vec<BatchDraftLane<'_>> = active_lanes
                    .iter_mut()
                    .enumerate()
                    .map(|(i, lane)| {
                        let sl = lane.spec_lane.as_mut().expect("synced checked above");
                        let pending_commit =
                            sl.pending_commit
                                .filter(|c| c.rows > 0)
                                .map(|c| PendingCommitSpec {
                                    slot_row_offset: c.slot_row_offset,
                                    rows: c.rows,
                                    rotary_base: c.rotary_base,
                                });
                        BatchDraftLane {
                            context: &mut sl.context,
                            pending_commit,
                            tokens: &draft_blocks[i],
                            rotary_position: snap_positions[i] as u64,
                            allow_vocab_subset: draft_subsets[i].is_some(),
                        }
                    })
                    .collect();
                let prep = spec
                    .drafter
                    .prepare_batch_tree_scores(
                        bs,
                        &mut [],
                        &mut batch_lanes,
                        &vocab,
                        batch_active_slots,
                    )
                    .map_err(|e| GenerationError::Device(e.to_string()))?;
                Some(prep)
            };
            (
                verify_tokens_buf,
                verify_parent_buf,
                verify_depths_buf,
                verify_anc_masks_buf,
                verify_width_buf,
                verify_estimates_buf,
                spec_meta_buf,
                prepared_batch,
                continued_draft_ahead,
            )
        };
        let used_draft_ahead_continue = continued_draft_ahead.is_some();

        self.model.set_external_capture_enabled(true);
        let forward_start = Instant::now();
        let new_draft_ahead: Option<DraftAheadState> = {
            let spec = self.speculator.as_mut().expect("checked above");
            let mut sess_refs: Vec<&mut Qwen4Session> = Vec::with_capacity(lane_count);
            let mut spec_lane_refs: Vec<&mut Qwen4SpecLane> = Vec::with_capacity(lane_count);
            let mut sampler_refs: Vec<&mut sampling::Sampler> = Vec::with_capacity(lane_count);
            for lane in active_lanes.iter_mut() {
                sess_refs.push(&mut lane.session);
                spec_lane_refs.push(lane.spec_lane.as_mut().expect("synced checked above"));
                sampler_refs.push(&mut lane.gpu_sampler);
            }
            let mut sync_lanes: Vec<Qwen4Spec1SyncLane<'_>> = sess_refs
                .into_iter()
                .enumerate()
                .map(|(i, session)| Qwen4Spec1SyncLane {
                    session,
                    token_offset: i * metal::nn::DRAFT_SELECT_MAX_WIDTH,
                    width: fixed_widths[i],
                })
                .collect();

            let gpu_tree_bufs = round_uses_tree.then_some(Qwen4GpuTreeBuffers {
                parents_i32: &verify_parent_buf,
                depths_u32: &verify_depths_buf,
                anc_masks_u32: &verify_anc_masks_buf,
            });
            let spec_cell = RefCell::new((spec, spec_lane_refs));
            let forward_res = self
                .model
                .forward_speculative_lanes_1sync_tree_with_tail(
                    &mut sync_lanes,
                    &verify_tokens_buf,
                    gpu_tree_bufs,
                    |model, enc| {
                        let (spec, spec_lane_refs) = &mut *spec_cell.borrow_mut();
                        let vocab = borrow_qwen4_vocabulary(model);
                        if let Some(da_state) = continued_draft_ahead.as_ref() {
                            let bs = spec
                                .batch_scratch
                                .as_ref()
                                .expect("draft_ahead batch_scratch");
                            let subset_leading =
                                merge_qwen_draft_vocab_leading(draft_subsets.iter().copied());
                            spec.drafter
                                .encode_continue_draft_ahead_head_and_select(
                                    enc,
                                    bs,
                                    da_state,
                                    &vocab,
                                    subset_leading,
                                )
                                .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                            metal::nn::encode_draft_select_tree(
                                enc,
                                select_shape,
                                spec.draft_select_ws.buffers(
                                    &bs.select_ids,
                                    &bs.select_unary,
                                    &bs.select_pairs,
                                ),
                            )?;
                            if let Some(ref pp) = pool_params {
                                metal::nn::encode_draft_select_tree_pool_rows(
                                    enc,
                                    pp,
                                    spec.draft_select_ws.pool_buffers(),
                                )?;
                            }
                            #[cfg(test)]
                            {
                                spec.draft_ahead_continue_count += 1;
                            }
                            // Keep `tree_verify_prep_gpu` and `ngram_hash_splitmix64_u32` in the
                            // same command buffer; `host_step_beside` commits CB0 immediately via
                            // `signal_event` right after those two tiny kernels (`5 -> 4` CBs/cycle).
                            Ok(())
                        } else if use_single_scratch {
                            let pending_rows = spec_lane_refs[0]
                                .pending_commit
                                .take()
                                .map_or(0, |c| c.rows);
                            spec.drafter.set_vocab_subset_leading(draft_subsets[0]);
                            let res = spec.drafter.encode_commit_and_draft_tree_scores(
                                enc,
                                &mut spec.scratch,
                                &mut spec_lane_refs[0].context,
                                Some(&spec.qwen_capture),
                                pending_rows,
                                &vocab,
                                snap_positions[0] as u64,
                                block_size,
                            );
                            spec.drafter.set_vocab_subset_leading(None);
                            res.map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                            metal::nn::encode_draft_select_tree(
                                enc,
                                select_shape,
                                spec.draft_select_ws.buffers(
                                    &spec.scratch.select_ids,
                                    &spec.scratch.select_unary,
                                    &spec.scratch.select_pairs,
                                ),
                            )?;
                            if let Some(ref pp) = pool_params {
                                metal::nn::encode_draft_select_tree_pool_rows(
                                    enc,
                                    pp,
                                    spec.draft_select_ws.pool_buffers(),
                                )?;
                            }
                            // Keep `tree_verify_prep_gpu` and `ngram_hash_splitmix64_u32` in the
                            // same command buffer; `host_step_beside` commits CB0 immediately via
                            // `signal_event` right after those two tiny kernels (`5 -> 4` CBs/cycle).
                            Ok(())
                        } else {
                            let bs = spec.batch_scratch.as_mut().expect("allocated above");
                            let prep = prepared_batch.as_ref().expect("prepared batch");
                            let mut batch_lanes: Vec<BatchDraftLane<'_>> = spec_lane_refs
                                .iter_mut()
                                .enumerate()
                                .map(|(i, sl)| {
                                    let pending_commit =
                                        sl.pending_commit.take().filter(|c| c.rows > 0).map(|c| {
                                            PendingCommitSpec {
                                                slot_row_offset: c.slot_row_offset,
                                                rows: c.rows,
                                                rotary_base: c.rotary_base,
                                            }
                                        });
                                    BatchDraftLane {
                                        context: &mut sl.context,
                                        pending_commit,
                                        tokens: &draft_blocks[i],
                                        rotary_position: snap_positions[i] as u64,
                                        allow_vocab_subset: draft_subsets[i].is_some(),
                                    }
                                })
                                .collect();
                            spec.drafter.set_next_batch_vocab_subset_leading(
                                merge_qwen_draft_vocab_leading(draft_subsets.iter().copied()),
                            );
                            spec.drafter
                                .encode_batch_tree_scores(
                                    enc,
                                    bs,
                                    prep,
                                    Some(&spec.qwen_capture),
                                    &mut [],
                                    &mut batch_lanes,
                                    &vocab,
                                    "qwen4_1sync",
                                )
                                .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                            metal::nn::encode_draft_select_tree(
                                enc,
                                select_shape,
                                spec.draft_select_ws.buffers(
                                    &bs.select_ids,
                                    &bs.select_unary,
                                    &bs.select_pairs,
                                ),
                            )?;
                            if let Some(ref pp) = pool_params {
                                metal::nn::encode_draft_select_tree_pool_rows(
                                    enc,
                                    pp,
                                    spec.draft_select_ws.pool_buffers(),
                                )?;
                            }
                            // Keep `tree_verify_prep_gpu` and `ngram_hash_splitmix64_u32` in the
                            // same command buffer; `host_step_beside` commits CB0 immediately via
                            // `signal_event` right after those two tiny kernels (`5 -> 4` CBs/cycle).
                            Ok(())
                        }
                    },
                    |enc, logits_buf| {
                        for i in 0..lane_count {
                            if lane_is_greedy[i] {
                                sampler_refs[i].encode_draw_rows(
                                    enc,
                                    logits_buf,
                                    row_offsets[i],
                                    fixed_widths[i],
                                    step_bases[i],
                                )?;
                            } else {
                                sampler_refs[i].encode_spec_tree_reject_rows_from_gpu_meta(
                                    enc,
                                    logits_buf,
                                    row_offsets[i],
                                    &spec_meta_buf,
                                    metal::nn::SpecTreeRejectMeta::lane_byte_offset(i),
                                    fixed_widths[i],
                                    step_bases[i],
                                )?;
                            }
                        }
                        Ok(())
                    },
                    |model| {
                        if !launch_draft_ahead {
                            return Ok(None);
                        }
                        let (spec, spec_lane_refs) = &mut *spec_cell.borrow_mut();
                        let vocab = borrow_qwen4_vocabulary(model);
                        let bs = spec
                            .batch_scratch
                            .as_mut()
                            .expect("draft_ahead batch_scratch");
                        let da_lanes: Vec<DraftAheadLaneInput<'_>> = spec_lane_refs
                            .iter()
                            .enumerate()
                            .map(|(i, sl)| DraftAheadLaneInput {
                                lane_id: next_lane_ids[i],
                                context: &sl.context,
                                snap_pos: snap_positions[i],
                                verify_row_offset: row_offsets[i],
                                verify_token_offset: i * metal::nn::DRAFT_SELECT_MAX_WIDTH,
                                fixed_width: fixed_widths[i],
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
                            verify_tokens: &verify_tokens_buf,
                            verify_parent: round_uses_tree.then_some(&verify_parent_buf),
                            verify_width: &verify_width_buf,
                            eos_ids: &eos_ids_vec,
                            max_commit_rows,
                            active_slots: batch_active_slots,
                        };
                        let state = spec
                            .drafter
                            .encode_draft_ahead_layers_tail(
                                bs,
                                &spec.qwen_capture,
                                &da_lanes,
                                &da_cfg,
                                &vocab,
                            )
                            .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;
                        #[cfg(test)]
                        {
                            spec.draft_ahead_launch_count += 1;
                        }
                        Ok(Some(state))
                    },
                )
                .map_err(map_qwen4_error);
            if let Err(err) = forward_res {
                if let Some(mut da) = continued_draft_ahead {
                    let _ = da.wait_idle();
                }
                return Err(err);
            }
            forward_res.expect("checked Ok above")
        };

        let max_w = metal::nn::DRAFT_SELECT_MAX_WIDTH;
        let width_bytes = verify_width_buf
            .read_range(0, lane_count * 4)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        let tok_bytes = verify_tokens_buf
            .read_range(0, lane_count * max_w * 4)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        let par_bytes = if round_uses_tree {
            Some(
                verify_parent_buf
                    .read_range(0, lane_count * max_w * 4)
                    .map_err(|e| GenerationError::Device(e.to_string()))?,
            )
        } else {
            None
        };
        let dep_bytes = if round_uses_tree {
            Some(
                verify_depths_buf
                    .read_range(0, lane_count * max_w * 4)
                    .map_err(|e| GenerationError::Device(e.to_string()))?,
            )
        } else {
            None
        };
        let est_bytes = if round_uses_tree {
            Some(
                verify_estimates_buf
                    .read_range(0, lane_count * max_w * 4)
                    .map_err(|e| GenerationError::Device(e.to_string()))?,
            )
        } else {
            None
        };
        let read_u32 = |bytes: &[u8], idx: usize| -> u32 {
            let o = idx * 4;
            u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        };
        let read_i32 = |bytes: &[u8], idx: usize| -> i32 {
            let o = idx * 4;
            i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        };

        let empty_eos = BTreeSet::new();
        let mut trees: Vec<DraftTree> = Vec::with_capacity(lane_count);
        let mut accepted_rows_per_lane: Vec<Vec<usize>> = Vec::with_capacity(lane_count);
        let mut raw_emitted_per_lane: Vec<Vec<u32>> = Vec::with_capacity(lane_count);
        for (i, lane) in active_lanes.iter().enumerate() {
            let actual_w = (read_u32(&width_bytes, i) as usize).clamp(1, fixed_widths[i]);
            let base = i * max_w;
            let mut toks = Vec::with_capacity(actual_w);
            let mut parent = Vec::with_capacity(actual_w);
            let mut depths = Vec::with_capacity(actual_w);
            let mut children = vec![Vec::new(); actual_w];
            for r in 0..actual_w {
                toks.push(read_u32(&tok_bytes, base + r));
                let p = if r == 0 {
                    -1
                } else if let Some(ref pb) = par_bytes {
                    read_i32(pb, base + r)
                } else {
                    (r - 1) as i32
                };
                let d = if r == 0 {
                    0
                } else if let Some(ref db) = dep_bytes {
                    read_u32(db, base + r)
                } else {
                    r as u32
                };
                parent.push(p);
                depths.push(d);
                if r > 0 && p >= 0 && (p as usize) < r {
                    children[p as usize].push(r);
                }
            }
            let tree = DraftTree {
                tokens: toks,
                parent,
                depths,
                children,
            };
            let eff_eos = if lane.ignore_eos {
                &empty_eos
            } else {
                &self.eos
            };
            let (accepted_rows, emitted) = if lane_is_greedy[i] {
                let draws = lane
                    .gpu_sampler
                    .read_draw_rows_outcomes(actual_w)
                    .map_err(map_gpu_sampler_error)?;
                let mut target_next = Vec::with_capacity(actual_w);
                for res in draws {
                    target_next.push(res.map_err(map_gpu_sampler_error)?);
                }
                let out = spec::tree::verify_tree_greedy_with_stops(
                    &tree,
                    &target_next,
                    StopIds::new(eff_eos),
                );
                (out.accepted_rows, out.emitted_tokens)
            } else {
                let outcomes = lane
                    .gpu_sampler
                    .read_spec_tree_reject_outcomes_from_gpu_meta(actual_w)
                    .map_err(map_gpu_sampler_error)?;
                let walk = resolve_spec_tree_walk(&tree, &outcomes, eff_eos)?;
                (walk.accepted_rows, walk.emitted)
            };
            trees.push(tree);
            accepted_rows_per_lane.push(accepted_rows);
            raw_emitted_per_lane.push(emitted);
        }

        let forward_us = forward_start.elapsed().as_secs_f64() * 1_000_000.0;
        let round_elapsed = round_start.elapsed();
        let round_ms = round_elapsed.as_secs_f64() * 1_000.0;
        let round_us = round_elapsed.as_secs_f64() * 1_000_000.0;
        self.time_debt.record_decode_round(round_ms);
        self.prefill_tracker.observe_decode_round_ms(round_ms);

        let mut used_lookup_flags = vec![false; lane_count];
        if let Some(spec) = &mut self.speculator {
            let ids_buf = if use_single_scratch && !used_draft_ahead_continue {
                &spec.scratch.select_ids
            } else {
                &spec
                    .batch_scratch
                    .as_ref()
                    .expect("batch_scratch prepared")
                    .select_ids
            };
            let ids_raw = ids_buf.as_bytes();
            for i in 0..lane_count {
                let mut lane_lookup_obs = Vec::new();
                if lookup_offered[i] {
                    if let Some(m) = suffix_matches[i].as_ref() {
                        let is_stochastic = !lane_is_greedy[i];
                        let emitted = &raw_emitted_per_lane[i];
                        let lane_elem_base = i * sel.positions * sel.candidates;
                        let dflash_top0 = if sel.positions > 0
                            && sel.candidates > 0
                            && (lane_elem_base + 1) * 4 <= ids_raw.len()
                        {
                            let o = lane_elem_base * 4;
                            Some(u32::from_le_bytes([
                                ids_raw[o],
                                ids_raw[o + 1],
                                ids_raw[o + 2],
                                ids_raw[o + 3],
                            ]))
                        } else {
                            None
                        };
                        // Exclude a round from neural EMA only when GPU actually chose a
                        // lookup-driven chain (max tree depth > slots or non-top1 lookup override),
                        // never when a branched neural tree expands `W = 9..=16` within `depth <= slots`
                        // or when DFlash2's own top-1 coincided with the suffix token.
                        let max_tree_depth =
                            trees[i].depths.iter().copied().max().unwrap_or(0) as usize;
                        if max_tree_depth > sel.positions
                            || (trees[i].width() > 1
                                && trees[i].tokens[1] == m.proposals[0]
                                && dflash_top0 != Some(m.proposals[0]))
                        {
                            used_lookup_flags[i] = true;
                        }
                        for (depth, &prop_tok) in m.proposals.iter().enumerate() {
                            if depth >= emitted.len() {
                                break;
                            }
                            let agreement = if depth < sel.positions && sel.candidates > 0 {
                                let row_elem_base = lane_elem_base + depth * sel.candidates;
                                let byte_end = (row_elem_base + sel.candidates) * 4;
                                if byte_end <= ids_raw.len() {
                                    let read_id = |k: usize| -> u32 {
                                        let o = (row_elem_base + k) * 4;
                                        u32::from_le_bytes([
                                            ids_raw[o],
                                            ids_raw[o + 1],
                                            ids_raw[o + 2],
                                            ids_raw[o + 3],
                                        ])
                                    };
                                    if read_id(0) == prop_tok {
                                        LookupAgreement::Top
                                    } else if (1..sel.candidates).any(|k| read_id(k) == prop_tok) {
                                        LookupAgreement::Candidate
                                    } else {
                                        LookupAgreement::Absent
                                    }
                                } else {
                                    LookupAgreement::Unknown
                                }
                            } else {
                                LookupAgreement::Unknown
                            };
                            let accepted = emitted[depth] == prop_tok;
                            lane_lookup_obs.push(LookupObservation {
                                is_stochastic,
                                match_tokens: m.match_tokens,
                                depth,
                                agreement,
                                accepted,
                            });
                            if !accepted {
                                break;
                            }
                        }
                    }
                }
                if !lane_lookup_obs.is_empty() {
                    active_lanes[i]
                        .lookup_acceptance
                        .observe_batch(&lane_lookup_obs);
                }
                active_lanes[i].lookup_acceptance.tick_cycle();
            }

            if any_stochastic {
                let meta_raw = spec_meta_buf.as_bytes();
                let mut sampled_labels = Vec::new();
                for i in 0..lane_count {
                    if !lane_is_greedy[i] {
                        let meta_off = metal::nn::SpecTreeRejectMeta::lane_byte_offset(i);
                        if meta_off + metal::nn::SPEC_TREE_REJECT_META_BYTES <= meta_raw.len() {
                            if let Ok(meta) = metal::nn::SpecTreeRejectMeta::from_bytes(
                                &meta_raw
                                    [meta_off..meta_off + metal::nn::SPEC_TREE_REJECT_META_BYTES],
                            ) {
                                let w = trees[i].width();
                                for (&parent_row, &selected) in accepted_rows_per_lane[i]
                                    .iter()
                                    .zip(raw_emitted_per_lane[i].iter())
                                {
                                    if parent_row >= w
                                        || parent_row >= metal::nn::DRAFT_SELECT_MAX_WIDTH
                                    {
                                        continue;
                                    }
                                    let [num_cands, num_children, edge_offset, _depth] =
                                        meta.row_meta[parent_row];
                                    if num_children == 0 || num_cands <= 1 {
                                        continue;
                                    }
                                    let e0 = edge_offset as usize;
                                    if e0 >= metal::nn::DRAFT_SELECT_MAX_WIDTH {
                                        continue;
                                    }
                                    let base_probs = &meta.cand_probs[e0];
                                    let mut rem_cap = 1.0f32;
                                    for j in 0..(num_children as usize) {
                                        let e = e0 + j;
                                        if e >= metal::nn::DRAFT_SELECT_MAX_WIDTH {
                                            break;
                                        }
                                        let child_row = meta.edge_meta[e][0] as usize;
                                        let cand_slot = meta.edge_meta[e][1] as usize;
                                        if child_row >= w
                                            || cand_slot >= metal::nn::DRAFT_SELECT_MAX_SPEC_CANDS
                                        {
                                            continue;
                                        }
                                        let pos =
                                            (trees[i].depths[child_row] as usize).saturating_sub(1);
                                        if pos >= dflash2::CALIBRATION_POSITIONS {
                                            continue;
                                        }
                                        let q = base_probs[cand_slot];
                                        if q > 0.0 && q <= 1.0 && rem_cap > 0.0 {
                                            let qc = q.clamp(1.0e-6, 1.0 - 1.0e-6);
                                            let logit_q = (qc / (1.0 - qc)).ln();
                                            let accepted = trees[i].tokens[child_row] == selected;
                                            sampled_labels.push(CalibrationLabel {
                                                position: pos,
                                                logit_q,
                                                accepted,
                                                cap: rem_cap.clamp(0.0, 1.0),
                                            });
                                            rem_cap = (rem_cap - q).max(0.0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !sampled_labels.is_empty() {
                    spec.calibration_tracker
                        .observe_cycle_for(true, &sampled_labels);
                }
            }

            let any_greedy = lane_is_greedy.iter().any(|&g| g);
            if any_greedy {
                let ids_lane_stride = sel.positions * sel.candidates * 4;
                let pairs_lane_stride = ids_lane_stride * sel.candidates;
                let (unary_raw, pairs_raw, ids_stride, unary_stride, pairs_stride) =
                    if use_single_scratch && !used_draft_ahead_continue {
                        (
                            spec.scratch.select_unary.as_bytes(),
                            spec.scratch.select_pairs.as_bytes(),
                            0usize,
                            0usize,
                            0usize,
                        )
                    } else {
                        let bs = spec.batch_scratch.as_ref().expect("batch_scratch prepared");
                        (
                            bs.select_unary.as_bytes(),
                            bs.select_pairs.as_bytes(),
                            ids_lane_stride,
                            ids_lane_stride,
                            pairs_lane_stride,
                        )
                    };
                let mut greedy_labels = Vec::new();
                for i in 0..lane_count {
                    if !lane_is_greedy[i] {
                        continue;
                    }
                    let lane_eos_mask = if self.mask_eos_on_ignore_eos
                        && active_lanes[i].ignore_eos
                        && !self.eos.is_empty()
                    {
                        Some(&self.eos)
                    } else {
                        None
                    };
                    let lane_lookup_props = if lookup_offered[i] {
                        suffix_matches[i].as_ref().map(|m| m.proposals.as_slice())
                    } else {
                        None
                    };
                    Qwen4Speculator::collect_1sync_greedy_calibration_labels(
                        &trees[i],
                        &accepted_rows_per_lane[i],
                        &raw_emitted_per_lane[i],
                        ids_raw,
                        unary_raw,
                        pairs_raw,
                        i * ids_stride,
                        i * unary_stride,
                        i * pairs_stride,
                        sel.positions,
                        sel.candidates,
                        softcap,
                        dflash2_softcap_mode,
                        cal_greedy,
                        lane_eos_mask,
                        lane_lookup_props,
                        lookup_rate_tables[i],
                        &mut greedy_labels,
                    );
                }
                if !greedy_labels.is_empty() {
                    spec.calibration_tracker
                        .observe_cycle_for(false, &greedy_labels);
                }
            }

            if let Some(ref eb) = est_bytes {
                for i in 0..lane_count {
                    if used_lookup_flags[i] {
                        continue;
                    }
                    let observed_slots = if pool_params.is_some() {
                        draft_max_nodes[i].min(15)
                    } else {
                        fixed_widths[i].saturating_sub(1).min(15)
                    };
                    if observed_slots == 0 {
                        continue;
                    }
                    let base = i * max_w;
                    let mut cur = [0.0f32; 15];
                    for (slot_idx, dst) in cur.iter_mut().enumerate().take(observed_slots) {
                        let o = (base + 1 + slot_idx) * 4;
                        let v = f32::from_le_bytes([eb[o], eb[o + 1], eb[o + 2], eb[o + 3]]);
                        *dst = if v.is_finite() {
                            v.clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                    }
                    cur[..observed_slots].sort_by(|a, b| b.total_cmp(a));
                    active_lanes[i].last_tree_estimates = match active_lanes[i].last_tree_estimates
                    {
                        Some(prev) => {
                            let mut blended = prev;
                            for j in 0..observed_slots {
                                blended[j] = 0.5 * prev[j] + 0.5 * cur[j];
                            }
                            Some(blended)
                        }
                        None => Some(cur),
                    };
                }
            }

            if spec.use_calibrated_budget {
                let full_draft_proposals = spec
                    .max_proposals
                    .min(block_size.saturating_sub(1))
                    .min(metal::nn::DRAFT_SELECT_MAX_NODES);
                let budget_clipped = has_budget_clipped_verify_width(
                    &fixed_widths,
                    &lane_rem_vec,
                    full_draft_proposals,
                );
                let valid_obs = !budget_clipped
                    && fixed_widths
                        .iter()
                        .all(|&w| (1..=metal::nn::DRAFT_SELECT_MAX_WIDTH).contains(&w))
                    && total_rows <= lane_count * metal::nn::DRAFT_SELECT_MAX_WIDTH;
                if lane_count <= 4 {
                    if valid_obs {
                        spec.verify_budget_pair.observe_step_with_contexts(
                            &fixed_widths,
                            &snap_positions,
                            forward_us,
                        );
                    }
                } else if !budget_clipped {
                    spec.verify_budget_wide.observe_step_with_contexts(
                        &fixed_widths,
                        &snap_positions,
                        forward_us,
                    );
                }
            }
        }

        #[cfg(test)]
        {
            self.decode_forward_count += 1;
            self.spec_1sync_steps += 1;
            self.spec_split_pipeline_flushes += 1;
            if lane_count >= 2 {
                self.speculative_batch_steps += 1;
            }
        }

        let lanes = std::mem::take(active_lanes);
        let mut surviving: Vec<(usize, ActiveQwen4Lane, Option<PendingThinkingClose>)> =
            Vec::with_capacity(lane_count);
        let mut dead_lanes: Vec<ActiveQwen4Lane> = Vec::new();
        let mut host_kept_counts = vec![0usize; lane_count];
        let mut host_next_anchors = vec![0u32; lane_count];
        let mut lane_aborted_or_stopped = vec![false; lane_count];

        for (i, mut lane) in lanes.into_iter().enumerate() {
            let snap_pos = snap_positions[i];
            let lane_offset = row_offsets[i];
            let actual_w = trees[i].width();
            let raw_emitted = &raw_emitted_per_lane[i];

            let mut keep_inputs = 0usize;
            let mut lane_alive = true;
            let mut pending_close: Option<(u32, Vec<u32>)> = None;

            for (step_idx, &tok) in raw_emitted.iter().enumerate() {
                keep_inputs = step_idx + 1;
                lane.sampler.step = lane.sampler.step.saturating_add(1);
                lane.sampler.push_history(tok);
                lane.gpu_sampler.push_history(tok);

                match self.process_emitted_token(&mut lane, tok, snap_pos + keep_inputs, intake) {
                    Qwen4EmitOutcome::Continue => {}
                    Qwen4EmitOutcome::Finished => {
                        lane_alive = false;
                        break;
                    }
                    Qwen4EmitOutcome::TriggerThinkingClose {
                        token,
                        close_tokens,
                    } => {
                        pending_close = Some((token, close_tokens));
                        break;
                    }
                }
            }

            let keep_len = keep_inputs.min(accepted_rows_per_lane[i].len());
            let accepted_nodes = &accepted_rows_per_lane[i][..keep_len];
            let accepted_verify_tokens: Vec<u32> =
                accepted_nodes.iter().map(|&n| trees[i].tokens[n]).collect();
            let finish_res = if round_uses_tree {
                let accepted_depths: Vec<u32> =
                    accepted_nodes.iter().map(|&n| trees[i].depths[n]).collect();
                self.model.finish_speculative_tree_lane_with_depths(
                    &mut lane.session,
                    accepted_nodes,
                    Some(&accepted_depths),
                    &accepted_verify_tokens,
                    Some(lane_offset),
                )
            } else {
                self.model
                    .finish_speculative_lane_with_tokens(&mut lane.session, &accepted_verify_tokens)
            };
            if let Err(err) = finish_res {
                lane_aborted_or_stopped[i] = true;
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_qwen4_error(err));
                intake.forget_job(&events);
                dead_lanes.push(lane);
                continue;
            }

            if keep_inputs > 0 {
                let proposed_drafts = actual_w.saturating_sub(1);
                if proposed_drafts > 0 && !used_lookup_flags[i] {
                    let accepted_drafts = keep_inputs.saturating_sub(1).min(proposed_drafts);
                    observe_kaplan_meier_round(
                        &mut lane.ema_pos_accepts,
                        &mut lane.ema_pos_trials,
                        proposed_drafts,
                        accepted_drafts,
                    );
                }
                self.spec_total_cycles += 1;
                self.spec_total_emitted += keep_inputs as u64;
                lane.spec_stats
                    .record_round(true, true, actual_w, keep_inputs, round_us);
            }

            host_kept_counts[i] = keep_inputs;
            host_next_anchors[i] = lane.pending_token;
            if !lane_alive || pending_close.is_some() || keep_inputs < raw_emitted.len() {
                lane_aborted_or_stopped[i] = true;
            }

            if lane_alive {
                if new_draft_ahead.is_none() && lane.rope_delta == 0 {
                    if let Some(sl) = &mut lane.spec_lane {
                        if sl.synced_len() == snap_pos {
                            sl.defer_commit(lane_offset, keep_inputs, snap_pos as u64);
                        }
                    }
                }
                surviving.push((i, lane, pending_close));
            } else {
                lane.spec_stats.emit_summary(
                    MODEL_TYPE,
                    lane.session.seq_len(),
                    lane.generated_tokens,
                );
                dead_lanes.push(lane);
            }
        }

        let any_close = surviving.iter().any(|(_, _, pc)| pc.is_some());
        if let Some(mut da_state) = new_draft_ahead {
            let all_clean = !any_close
                && surviving.len() == lane_count
                && lane_aborted_or_stopped.iter().all(|&b| !b);
            if all_clean {
                // Happy path: `CB2` already commits `[snap_pos .. snap_pos + keep_inputs)`
                // into each lane's KV rings and runs all 5 DFlash2 layers asynchronously
                // on the serial queue — keep `da_state` in flight without stalling CPU!
                for (orig_idx, lane, _) in &mut surviving {
                    if let Some(sl) = &mut lane.spec_lane {
                        sl.context.committed =
                            (snap_positions[*orig_idx] + host_kept_counts[*orig_idx]) as u64;
                        sl.pending_commit = None;
                    }
                }
                if let Some(spec) = &mut self.speculator {
                    spec.draft_ahead = Some(PendingDraftAhead {
                        state: da_state,
                        host_kept_counts,
                        host_next_anchors,
                    });
                }
            } else {
                // Rollback / lane exit / stop-string truncation / thinking_close:
                // settle `CB2` completely BEFORE recycling any dead lane's
                // `DrafterContext` or running `complete_thinking_close`, and keep
                // every surviving lane's `committed = snap_pos + host_kept` exact.
                da_state
                    .wait_idle()
                    .map_err(|e| GenerationError::Device(e.to_string()))?;
                // Read every lane's GPU metadata up front before mutating any
                // lane state so a metadata read error never leaves lanes half-rolled-back.
                let mut lane_metas: Vec<DraftAheadLaneMeta> = Vec::with_capacity(surviving.len());
                for (orig_idx, _, _) in &surviving {
                    lane_metas.push(
                        da_state
                            .read_lane_meta(*orig_idx)
                            .map_err(|e| GenerationError::Device(e.to_string()))?,
                    );
                }
                let sliding_window = self
                    .speculator
                    .as_mut()
                    .map(|spec| {
                        #[cfg(test)]
                        {
                            spec.draft_ahead_rollback_count += 1;
                        }
                        spec.drafter.geometry().sliding_window
                    })
                    .unwrap_or(usize::MAX);
                let mut recycle_wrapped_spec_lanes: Vec<Qwen4SpecLane> = Vec::new();
                for ((orig_idx, lane, _), meta) in surviving.iter_mut().zip(lane_metas) {
                    let snap = snap_positions[*orig_idx];
                    let host_kept = host_kept_counts[*orig_idx];
                    let gpu_kept = meta.kept_count;
                    if lane.rope_delta == 0 {
                        if host_kept < gpu_kept && snap.saturating_add(gpu_kept) > sliding_window {
                            if let Some(old_sl) = lane.spec_lane.take() {
                                recycle_wrapped_spec_lanes.push(old_sl);
                            }
                        } else if let Some(sl) = &mut lane.spec_lane {
                            if host_kept <= gpu_kept {
                                sl.context.committed = (snap + host_kept) as u64;
                                sl.pending_commit = None;
                            } else {
                                sl.context.committed = (snap + gpu_kept) as u64;
                                sl.pending_commit = None;
                                sl.defer_commit(
                                    row_offsets[*orig_idx] + gpu_kept,
                                    host_kept - gpu_kept,
                                    (snap + gpu_kept) as u64,
                                );
                            }
                        }
                    }
                }
                drop(da_state);
                for sl in recycle_wrapped_spec_lanes {
                    self.recycle_spec_lane(Some(sl));
                }
            }
        }
        for lane in dead_lanes {
            self.recycle_lane(lane);
        }

        if any_close {
            let mut plain_lanes: Vec<ActiveQwen4Lane> = Vec::with_capacity(surviving.len());
            let mut close_specs: Vec<Option<(u32, Vec<u32>)>> = Vec::with_capacity(surviving.len());
            for (_, l, pc) in surviving {
                plain_lanes.push(l);
                close_specs.push(pc);
            }
            self.flush_active_spec_commits(&mut plain_lanes)?;
            for (mut lane, pc) in plain_lanes.into_iter().zip(close_specs) {
                if let Some((tok, close_toks)) = pc {
                    if self.complete_thinking_close(&mut lane, tok, &close_toks, intake) {
                        active_lanes.push(lane);
                    } else {
                        lane.spec_stats.emit_summary(
                            MODEL_TYPE,
                            lane.session.seq_len(),
                            lane.generated_tokens,
                        );
                        self.recycle_lane(lane);
                    }
                } else {
                    active_lanes.push(lane);
                }
            }
        } else {
            for (_, lane, _) in surviving {
                active_lanes.push(lane);
            }
        }

        Ok(true)
    }

    fn try_step_speculative_lanes(
        &mut self,
        active_lanes: &mut Vec<ActiveQwen4Lane>,
        intake: &mut ContinuousIntake<'_>,
    ) -> Result<bool, GenerationError> {
        let lane_count = active_lanes.len();
        if lane_count == 0 {
            return Ok(false);
        }
        let all_gpu_verify = active_lanes.iter().all(|l| l.gpu_sampler.can_batch_rows());
        let num_experts = self.model.text_config().num_experts;
        let (lane_caps, lane_lookup_caps): (Vec<usize>, Vec<usize>) = {
            let Some(spec) = &self.speculator else {
                return Ok(false);
            };
            if spec.spec_max_lanes == 0 || lane_count > spec.spec_max_lanes {
                return Ok(false);
            }
            let concurrency_cap = spec.lane_proposal_cap(lane_count, num_experts);
            let lookup_cap = spec.lane_lookup_cap(lane_count, num_experts);
            let mut caps = Vec::with_capacity(lane_count);
            let mut lcaps = Vec::with_capacity(lane_count);
            for lane in active_lanes.iter() {
                if lane.rope_delta != 0 {
                    caps.push(0);
                    lcaps.push(0);
                    continue;
                }
                let synced = lane
                    .spec_lane
                    .as_ref()
                    .is_some_and(|sl| sl.synced_len() == lane.session.seq_len());
                if !synced {
                    caps.push(0);
                    lcaps.push(0);
                    continue;
                }
                if !lane.sampler.params.is_greedy()
                    && (!all_gpu_verify || !lane.gpu_sampler.can_batch_rows())
                {
                    caps.push(0);
                    lcaps.push(0);
                    continue;
                }
                let ctx_room = self
                    .info
                    .context
                    .saturating_sub(lane.session.seq_len().saturating_add(1));
                let bud_room = lane
                    .remaining_budget_tokens()
                    .map_or(usize::MAX, |rem| rem.saturating_sub(1));
                caps.push(concurrency_cap.min(ctx_room).min(bud_room));
                lcaps.push(lookup_cap.min(ctx_room).min(bud_room));
            }
            (caps, lcaps)
        };

        if lane_caps.iter().all(|&c| c == 0) {
            return Ok(false);
        }

        if self.can_use_1sync_speculative(active_lanes, &lane_caps) {
            return self.try_step_speculative_lanes_1sync(
                active_lanes,
                &lane_caps,
                &lane_lookup_caps,
                intake,
            );
        }
        if let Some(spec) = &mut self.speculator {
            spec.invalidate_draft_ahead()?;
        }

        let round_start = Instant::now();
        let ple_warmup_tickets = {
            let warmup_items: Vec<(&Qwen4Session, u32)> = active_lanes
                .iter()
                .map(|l| (&l.session, l.pending_token))
                .collect();
            self.model
                .start_ple_anchor_warmup(&warmup_items)
                .map_err(map_qwen4_error)?
        };
        let mask_eos_enabled = self.mask_eos_on_ignore_eos;
        let eos_set = &self.eos;
        let suffix_matches: Vec<Option<spec::lookup::SuffixMatch>> = active_lanes
            .iter_mut()
            .enumerate()
            .map(|(i, lane)| {
                let lcap = lane_lookup_caps[i];
                if lcap == 0 {
                    return None;
                }
                let idx = lane.lookup_index.poll_ready();
                let mut m = Qwen4Speculator::query_lookup_index(idx, lane.pending_token, lcap)?;
                if mask_eos_enabled && lane.ignore_eos && !eos_set.is_empty() {
                    if let Some(pos) = m.proposals.iter().position(|tok| eos_set.contains(tok)) {
                        if pos == 0 {
                            return None;
                        }
                        m.proposals.truncate(pos);
                    }
                }
                Some(m)
            })
            .collect();
        let mut draft_plans: Vec<Qwen4LaneDraftPlan> = (0..lane_count)
            .map(|_| Qwen4LaneDraftPlan::SingleRow)
            .collect();
        let mut step_logits_per_lane: Vec<Vec<Option<f32>>> = vec![Vec::new(); lane_count];
        let mut lookup_feedback_per_lane: Vec<Option<Qwen4LookupFeedback>> =
            (0..lane_count).map(|_| None).collect();
        let all_remaining: Vec<Option<usize>> = active_lanes
            .iter()
            .map(ActiveQwen4Lane::remaining_budget_tokens)
            .collect();
        let mut any_drafted = true;

        {
            let spec = self.speculator.as_mut().expect("checked above");
            if lane_count == 1 {
                let lane = &mut active_lanes[0];
                let snap_pos = lane.session.seq_len() as u64;
                let anchor = lane.pending_token;
                let rem = all_remaining[0];
                let sl = lane.spec_lane.as_mut().expect("synced checked above");
                if lane.sampler.params.is_greedy() {
                    let (raw_props, raw_logits) = spec.draft_single_greedy(
                        &self.model,
                        sl,
                        anchor,
                        snap_pos,
                        &lane.token_history,
                        lane_caps[0],
                        rem,
                    )?;
                    let (props, logits, lfb) = spec.apply_greedy_suffix_lookup(
                        raw_props,
                        raw_logits,
                        suffix_matches[0].as_ref(),
                        lane_lookup_caps[0],
                    );
                    if props.is_empty() {
                        any_drafted = false;
                    } else {
                        draft_plans[0] = Qwen4LaneDraftPlan::Greedy(props);
                        step_logits_per_lane[0] = logits;
                        lookup_feedback_per_lane[0] = lfb;
                    }
                } else {
                    let p = lane.gpu_sampler.params();
                    let cfg = dflash2::DraftSampleConfig {
                        temperature: p.temperature,
                        top_k: p.top_k,
                        top_p: p.top_p,
                        min_p: p.min_p,
                        seed: lane.gpu_sampler.seed(),
                        step_base: lane.sampler.step,
                    };
                    if let Some(raw_chain) = spec.draft_single_sampled(
                        &self.model,
                        sl,
                        anchor,
                        snap_pos,
                        &lane.token_history,
                        lane_caps[0],
                        cfg,
                    )? {
                        let (chain, lfb) = spec.apply_sampled_suffix_lookup_and_budget(
                            raw_chain,
                            suffix_matches[0].as_ref(),
                            lane_lookup_caps[0],
                            1,
                            rem,
                        );
                        if chain.drafted() > 0 {
                            draft_plans[0] = Qwen4LaneDraftPlan::Sampled(chain);
                            lookup_feedback_per_lane[0] = lfb;
                        } else {
                            any_drafted = false;
                        }
                    } else {
                        any_drafted = false;
                    }
                }
            } else {
                let block_size = spec.drafter.config().block_size;
                for lane in active_lanes.iter_mut() {
                    if let Some(sl) = lane.spec_lane.as_mut() {
                        if let Some(c) = sl.pending_commit.filter(|c| c.rows > block_size) {
                            sl.pending_commit = None;
                            spec.commit_captured_for_lane(
                                &self.model,
                                sl,
                                c.slot_row_offset,
                                c.rows,
                                c.rotary_base,
                            )?;
                        }
                    }
                }

                let has_greedy = (0..lane_count)
                    .any(|i| lane_caps[i] >= 1 && active_lanes[i].sampler.params.is_greedy());
                let has_sampled = (0..lane_count)
                    .any(|i| lane_caps[i] >= 1 && !active_lanes[i].sampler.params.is_greedy());

                if has_greedy {
                    let mut greedy_indices = Vec::new();
                    let mut extra_commits = Vec::new();
                    let mut greedy_reqs = Vec::new();
                    for (idx, lane) in active_lanes.iter_mut().enumerate() {
                        let anchor = lane.pending_token;
                        let rpos = lane.session.seq_len() as u64;
                        let history = lane.token_history.as_slice();
                        let cap = lane_caps[idx];
                        let is_greedy = lane.sampler.params.is_greedy();
                        if cap >= 1 && is_greedy {
                            let sl = lane.spec_lane.as_mut().expect("synced checked above");
                            greedy_indices.push(idx);
                            greedy_reqs.push((
                                idx,
                                sl,
                                anchor,
                                rpos,
                                history,
                                cap,
                                all_remaining[idx],
                            ));
                        } else if cap == 0 {
                            if let Some(sl) = lane.spec_lane.as_mut() {
                                if let Some(c) = sl.pending_commit.take() {
                                    extra_commits.push(BatchContextCommit {
                                        context: &mut sl.context,
                                        commit: PendingCommitSpec {
                                            slot_row_offset: c.slot_row_offset,
                                            rows: c.rows,
                                            rotary_base: c.rotary_base,
                                        },
                                    });
                                }
                            }
                        }
                    }
                    let chains = if greedy_reqs.len() == 1 && extra_commits.is_empty() {
                        let (_, sl, anchor, rpos, history, cap, rem) = &mut greedy_reqs[0];
                        vec![spec.draft_single_greedy(
                            &self.model,
                            sl,
                            *anchor,
                            *rpos,
                            history,
                            *cap,
                            *rem,
                        )?]
                    } else {
                        spec.draft_batch_greedy(
                            &self.model,
                            lane_count,
                            &mut extra_commits,
                            &mut greedy_reqs,
                            &all_remaining,
                        )?
                    };
                    for (orig_idx, (raw_props, raw_logits)) in
                        greedy_indices.into_iter().zip(chains)
                    {
                        let (props, logits, lfb) = spec.apply_greedy_suffix_lookup(
                            raw_props,
                            raw_logits,
                            suffix_matches[orig_idx].as_ref(),
                            lane_lookup_caps[orig_idx],
                        );
                        if !props.is_empty() {
                            draft_plans[orig_idx] = Qwen4LaneDraftPlan::Greedy(props);
                            step_logits_per_lane[orig_idx] = logits;
                            lookup_feedback_per_lane[orig_idx] = lfb;
                        }
                    }
                }

                if has_sampled {
                    let mut extra_commits = Vec::new();
                    let mut sampled_reqs = Vec::new();
                    for (idx, lane) in active_lanes.iter_mut().enumerate() {
                        let anchor = lane.pending_token;
                        let rpos = lane.session.seq_len() as u64;
                        let history = lane.token_history.as_slice();
                        let cap = lane_caps[idx];
                        let is_greedy = lane.sampler.params.is_greedy();
                        if cap >= 1 && !is_greedy {
                            let p = lane.gpu_sampler.params();
                            let cfg = dflash2::DraftSampleConfig {
                                temperature: p.temperature,
                                top_k: p.top_k,
                                top_p: p.top_p,
                                min_p: p.min_p,
                                seed: lane.gpu_sampler.seed(),
                                step_base: lane.sampler.step,
                            };
                            let sl = lane.spec_lane.as_mut().expect("synced checked above");
                            sampled_reqs.push(Qwen4SampledDraftReq {
                                active_idx: idx,
                                lane: sl,
                                anchor,
                                rotary_pos: rpos,
                                history,
                                max_allowed: cap,
                                cfg,
                            });
                        } else if cap == 0 {
                            if let Some(sl) = lane.spec_lane.as_mut() {
                                if let Some(c) = sl.pending_commit.take() {
                                    extra_commits.push(BatchContextCommit {
                                        context: &mut sl.context,
                                        commit: PendingCommitSpec {
                                            slot_row_offset: c.slot_row_offset,
                                            rows: c.rows,
                                            rotary_base: c.rotary_base,
                                        },
                                    });
                                }
                            }
                        }
                    }
                    let chains = if sampled_reqs.len() == 1 && extra_commits.is_empty() {
                        let mut out = vec![None; lane_count];
                        let req = &mut sampled_reqs[0];
                        out[req.active_idx] = spec.draft_single_sampled(
                            &self.model,
                            req.lane,
                            req.anchor,
                            req.rotary_pos,
                            req.history,
                            req.max_allowed,
                            req.cfg,
                        )?;
                        out
                    } else {
                        spec.draft_batch_sampled(
                            &self.model,
                            lane_count,
                            &mut extra_commits,
                            &mut sampled_reqs,
                        )?
                    };
                    for (idx, maybe_chain) in chains.into_iter().enumerate() {
                        if let Some(raw_chain) = maybe_chain {
                            let (chain, lfb) = spec.apply_sampled_suffix_lookup_and_budget(
                                raw_chain,
                                suffix_matches[idx].as_ref(),
                                lane_lookup_caps[idx],
                                lane_count,
                                all_remaining[idx],
                            );
                            if chain.drafted() > 0 {
                                draft_plans[idx] = Qwen4LaneDraftPlan::Sampled(chain);
                                lookup_feedback_per_lane[idx] = lfb;
                            }
                        }
                    }
                }

                if draft_plans
                    .iter()
                    .all(|p| matches!(p, Qwen4LaneDraftPlan::SingleRow))
                {
                    any_drafted = false;
                }
            }
        }

        self.model
            .finish_ple_anchor_warmup(ple_warmup_tickets)
            .map_err(map_qwen4_error)?;
        if !any_drafted {
            return Ok(false);
        }

        // Build per-lane verify tokens and capture offsets.
        let mut verify_tokens: Vec<Vec<u32>> = Vec::with_capacity(lane_count);
        let mut snap_positions: Vec<usize> = Vec::with_capacity(lane_count);
        let mut row_offsets: Vec<usize> = Vec::with_capacity(lane_count);
        let mut step_bases: Vec<u64> = Vec::with_capacity(lane_count);
        let mut total_rows = 0usize;
        for (lane, plan) in active_lanes.iter().zip(draft_plans.iter()) {
            snap_positions.push(lane.session.seq_len());
            row_offsets.push(total_rows);
            step_bases.push(lane.sampler.step);
            let toks = match plan {
                Qwen4LaneDraftPlan::SingleRow => vec![lane.pending_token],
                Qwen4LaneDraftPlan::Greedy(props) => {
                    let mut v = Vec::with_capacity(1 + props.len());
                    v.push(lane.pending_token);
                    v.extend_from_slice(props);
                    v
                }
                Qwen4LaneDraftPlan::Sampled(chain) => chain.tokens(),
            };
            total_rows += toks.len();
            verify_tokens.push(toks);
        }

        if let Some(spec) = &mut self.speculator {
            spec.ensure_capture_rows(&mut self.model, total_rows)?;
        }
        self.model.set_external_capture_enabled(true);

        let rope_deltas: Vec<i32> = active_lanes.iter().map(|l| l.rope_delta).collect();
        let custom_pos =
            active_lanes_custom_positions(&snap_positions, &verify_tokens, &rope_deltas);
        let empty_eos = BTreeSet::new();
        let mut raw_emitted_per_lane: Vec<Vec<u32>> = Vec::with_capacity(lane_count);
        let verify_start = Instant::now();

        if all_gpu_verify {
            let spec_tree_per_lane: Vec<Option<(Vec<sampling::SpecTreeNode>, Vec<u64>)>> =
                draft_plans
                    .iter()
                    .enumerate()
                    .map(|(i, p)| match p {
                        Qwen4LaneDraftPlan::Sampled(chain) => {
                            Some(sampled_chain_to_tree_nodes(chain, step_bases[i]))
                        }
                        _ => None,
                    })
                    .collect();

            {
                let (mut sess_refs, mut sampler_refs): (
                    Vec<&mut Qwen4Session>,
                    Vec<&mut sampling::Sampler>,
                ) = active_lanes
                    .iter_mut()
                    .map(|l| (&mut l.session, &mut l.gpu_sampler))
                    .collect::<Vec<_>>()
                    .into_iter()
                    .unzip();
                let mut inputs: Vec<Qwen4SpecLaneInput<'_>> = sess_refs
                    .iter_mut()
                    .enumerate()
                    .map(|(i, s)| Qwen4SpecLaneInput {
                        session: s,
                        token_ids: &verify_tokens[i],
                        positions: custom_pos[i].as_deref(),
                        tree: None,
                    })
                    .collect();

                self.model
                    .forward_speculative_lanes_with(&mut inputs, |enc, logits_buf| {
                        for i in 0..lane_count {
                            let offset = row_offsets[i];
                            let w = verify_tokens[i].len();
                            if let Some((nodes, steps)) = &spec_tree_per_lane[i] {
                                sampler_refs[i].encode_spec_tree_reject_rows(
                                    enc, logits_buf, offset, nodes, steps,
                                )?;
                            } else {
                                sampler_refs[i].encode_draw_rows(
                                    enc,
                                    logits_buf,
                                    offset,
                                    w,
                                    step_bases[i],
                                )?;
                            }
                        }
                        Ok(())
                    })
                    .map_err(map_qwen4_error)?;
            }

            for i in 0..lane_count {
                let lane = &active_lanes[i];
                let w = verify_tokens[i].len();
                match (&draft_plans[i], &spec_tree_per_lane[i]) {
                    (Qwen4LaneDraftPlan::Sampled(chain), Some((nodes, _))) => {
                        let outcomes = lane
                            .gpu_sampler
                            .read_spec_tree_reject_outcomes(nodes)
                            .map_err(map_gpu_sampler_error)?;
                        let eff_eos = if lane.ignore_eos {
                            &empty_eos
                        } else {
                            &self.eos
                        };
                        let emitted = resolve_spec_tree_chain(chain, &outcomes, eff_eos)?;
                        raw_emitted_per_lane.push(emitted);
                    }
                    (Qwen4LaneDraftPlan::Greedy(props), _) => {
                        let draws = lane
                            .gpu_sampler
                            .read_draw_rows_outcomes(w)
                            .map_err(map_gpu_sampler_error)?;
                        let mut emitted = Vec::with_capacity(w);
                        for (r, res) in draws.into_iter().enumerate() {
                            let drawn = res.map_err(map_gpu_sampler_error)?;
                            emitted.push(drawn);
                            if !lane.ignore_eos && self.eos.contains(&drawn) {
                                break;
                            }
                            if r < props.len() && drawn != props[r] {
                                break;
                            }
                        }
                        raw_emitted_per_lane.push(emitted);
                    }
                    (Qwen4LaneDraftPlan::SingleRow, _) => {
                        let draws = lane
                            .gpu_sampler
                            .read_draw_rows_outcomes(1)
                            .map_err(map_gpu_sampler_error)?;
                        let drawn = draws
                            .into_iter()
                            .next()
                            .expect("1 row")
                            .map_err(map_gpu_sampler_error)?;
                        raw_emitted_per_lane.push(vec![drawn]);
                    }
                    (Qwen4LaneDraftPlan::Sampled(_), None) => {
                        unreachable!("sampled draft plan always populates spec_tree_per_lane")
                    }
                }
            }
        } else {
            // Sequential CPU verification fallback when dynamic repetition/presence/frequency
            // penalties are active on greedy lanes.
            let all_logits = {
                let mut sess_refs: Vec<&mut Qwen4Session> =
                    active_lanes.iter_mut().map(|l| &mut l.session).collect();
                let mut inputs: Vec<Qwen4SpecLaneInput<'_>> = sess_refs
                    .iter_mut()
                    .enumerate()
                    .map(|(i, s)| Qwen4SpecLaneInput {
                        session: s,
                        token_ids: &verify_tokens[i],
                        positions: custom_pos[i].as_deref(),
                        tree: None,
                    })
                    .collect();
                self.model
                    .forward_speculative_lanes(&mut inputs)
                    .map_err(map_qwen4_error)?
            };

            let vocab_size = self.info.vocab_size;
            for i in 0..lane_count {
                let lane = &active_lanes[i];
                let offset = row_offsets[i];
                let w = verify_tokens[i].len();
                let mut trial = lane.sampler.clone();
                let mut emitted = Vec::with_capacity(w);
                let props_slice: &[u32] = match &draft_plans[i] {
                    Qwen4LaneDraftPlan::Greedy(props) => props.as_slice(),
                    _ => &[],
                };
                for r in 0..w {
                    let row = &all_logits[(offset + r) * vocab_size..(offset + r + 1) * vocab_size];
                    let drawn = trial.sample(row)?;
                    emitted.push(drawn);
                    if !lane.ignore_eos && self.eos.contains(&drawn) {
                        break;
                    }
                    if r < props_slice.len() && drawn != props_slice[r] {
                        break;
                    }
                }
                raw_emitted_per_lane.push(emitted);
            }
        }

        let verify_us = verify_start.elapsed().as_secs_f64() * 1_000_000.0;
        let round_elapsed = round_start.elapsed();
        let round_ms = round_elapsed.as_secs_f64() * 1_000.0;
        let round_us = round_elapsed.as_secs_f64() * 1_000_000.0;
        self.time_debt.record_decode_round(round_ms);
        self.prefill_tracker.observe_decode_round_ms(round_ms);
        if let Some(spec) = &mut self.speculator {
            let mut lookup_obs = Vec::new();
            for i in 0..lane_count {
                if let Some(fb) = &lookup_feedback_per_lane[i] {
                    lookup_obs.extend(fb.collect_observations(&raw_emitted_per_lane[i]));
                }
            }
            if !lookup_obs.is_empty() {
                spec.lookup_acceptance.observe_batch(&lookup_obs);
            }
            spec.lookup_acceptance.tick_cycle();
            if spec.use_calibrated_budget {
                let mut cycle_labels = Vec::new();
                for i in 0..lane_count {
                    if let Qwen4LaneDraftPlan::Greedy(props) = &draft_plans[i] {
                        let accepted = raw_emitted_per_lane[i].len().saturating_sub(1);
                        Qwen4Speculator::collect_calibration_labels(
                            &step_logits_per_lane[i],
                            props.len(),
                            accepted,
                            &mut cycle_labels,
                        );
                    }
                }
                if !cycle_labels.is_empty() {
                    spec.calibration_tracker.observe_cycle(&cycle_labels);
                }
                let lane_rows: Vec<usize> = verify_tokens.iter().map(Vec::len).collect();
                let lane_rem_2sync: Vec<Option<usize>> = active_lanes
                    .iter()
                    .map(ActiveQwen4Lane::remaining_budget_tokens)
                    .collect();
                let full_draft_proposals = spec
                    .max_proposals
                    .min(spec.drafter.config().block_size.saturating_sub(1))
                    .min(metal::nn::DRAFT_SELECT_MAX_NODES);
                let budget_clipped = has_budget_clipped_verify_width(
                    &lane_rows,
                    &lane_rem_2sync,
                    full_draft_proposals,
                );
                if !budget_clipped {
                    if lane_count <= 4 {
                        spec.verify_budget_pair.observe_step_with_contexts(
                            &lane_rows,
                            &snap_positions,
                            verify_us,
                        );
                    } else {
                        spec.verify_budget_wide.observe_step_with_contexts(
                            &lane_rows,
                            &snap_positions,
                            verify_us,
                        );
                    }
                }
            }
        }

        #[cfg(test)]
        {
            self.decode_forward_count += 1;
            self.spec_2sync_steps += 1;
            if lane_count >= 2 {
                self.speculative_batch_steps += 1;
            }
        }

        let lanes = std::mem::take(active_lanes);
        let mut surviving: Vec<(ActiveQwen4Lane, Option<PendingThinkingClose>)> =
            Vec::with_capacity(lane_count);

        for (i, mut lane) in lanes.into_iter().enumerate() {
            let snap_pos = snap_positions[i];
            let lane_offset = row_offsets[i];
            let w = verify_tokens[i].len();
            let raw_emitted = &raw_emitted_per_lane[i];
            let is_spec_plan = matches!(
                draft_plans[i],
                Qwen4LaneDraftPlan::Greedy(_) | Qwen4LaneDraftPlan::Sampled(_)
            );

            let mut keep_inputs = 0usize;
            let mut lane_alive = true;
            let mut pending_close: Option<(u32, Vec<u32>)> = None;

            for (step_idx, &tok) in raw_emitted.iter().enumerate() {
                keep_inputs = step_idx + 1;
                lane.sampler.step = lane.sampler.step.saturating_add(1);
                lane.sampler.push_history(tok);
                lane.gpu_sampler.push_history(tok);

                match self.process_emitted_token(&mut lane, tok, snap_pos + keep_inputs, intake) {
                    Qwen4EmitOutcome::Continue => {}
                    Qwen4EmitOutcome::Finished => {
                        lane_alive = false;
                        break;
                    }
                    Qwen4EmitOutcome::TriggerThinkingClose {
                        token,
                        close_tokens,
                    } => {
                        pending_close = Some((token, close_tokens));
                        break;
                    }
                }
            }

            if let Err(err) = self
                .model
                .finish_speculative_lane(&mut lane.session, keep_inputs)
            {
                let events = Arc::clone(&lane.job.events);
                lane.job.fail(map_qwen4_error(err));
                intake.forget_job(&events);
                self.recycle_lane(lane);
                continue;
            }

            if is_spec_plan && keep_inputs > 0 {
                self.spec_total_cycles += 1;
                self.spec_total_emitted += keep_inputs as u64;
                lane.spec_stats
                    .record_round(false, true, w, keep_inputs, round_us);
            } else if keep_inputs > 0 {
                lane.spec_stats
                    .record_round(false, false, w, keep_inputs, round_us);
            }

            if lane_alive {
                if lane.rope_delta == 0 {
                    if let Some(sl) = &mut lane.spec_lane {
                        if sl.synced_len() == snap_pos {
                            sl.defer_commit(lane_offset, keep_inputs, snap_pos as u64);
                        }
                    }
                }
                surviving.push((lane, pending_close));
            } else {
                lane.spec_stats.emit_summary(
                    MODEL_TYPE,
                    lane.session.seq_len(),
                    lane.generated_tokens,
                );
                self.recycle_lane(lane);
            }
        }

        let any_close = surviving.iter().any(|(_, pc)| pc.is_some());
        if any_close {
            let mut plain_lanes: Vec<ActiveQwen4Lane> = Vec::with_capacity(surviving.len());
            let mut close_specs: Vec<Option<(u32, Vec<u32>)>> = Vec::with_capacity(surviving.len());
            for (l, pc) in surviving {
                plain_lanes.push(l);
                close_specs.push(pc);
            }
            self.flush_active_spec_commits(&mut plain_lanes)?;
            for (mut lane, pc) in plain_lanes.into_iter().zip(close_specs) {
                if let Some((tok, close_toks)) = pc {
                    if self.complete_thinking_close(&mut lane, tok, &close_toks, intake) {
                        active_lanes.push(lane);
                    } else {
                        lane.spec_stats.emit_summary(
                            MODEL_TYPE,
                            lane.session.seq_len(),
                            lane.generated_tokens,
                        );
                        self.recycle_lane(lane);
                    }
                } else {
                    active_lanes.push(lane);
                }
            }
        } else {
            for (lane, _) in surviving {
                active_lanes.push(lane);
            }
        }

        Ok(true)
    }

    fn step_decode_lanes(
        &mut self,
        active_lanes: &mut Vec<ActiveQwen4Lane>,
        intake: &mut ContinuousIntake<'_>,
    ) {
        if active_lanes.is_empty() {
            return;
        }

        if self
            .speculator
            .as_ref()
            .is_some_and(|s| s.spec_max_lanes > 0 && active_lanes.len() <= s.spec_max_lanes)
        {
            match self.try_step_speculative_lanes(active_lanes, intake) {
                Ok(true) => return,
                Ok(false) => {}
                Err(err) => {
                    let err_text = err.to_string();
                    for lane in active_lanes.drain(..) {
                        let events = Arc::clone(&lane.job.events);
                        lane.job.fail(GenerationError::Device(err_text.clone()));
                        intake.forget_job(&events);
                        self.recycle_lane(lane);
                    }
                    return;
                }
            }
        }

        if let Some(spec) = &mut self.speculator {
            if let Err(err) = spec.invalidate_draft_ahead() {
                let err_text = err.to_string();
                for lane in active_lanes.drain(..) {
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(GenerationError::Device(err_text.clone()));
                    intake.forget_job(&events);
                    self.recycle_lane(lane);
                }
                return;
            }
        }
        let need_capture = self.speculator.is_some()
            && active_lanes
                .iter()
                .any(|l| l.rope_delta == 0 && l.spec_lane.is_some());
        if need_capture {
            if let Err(err) = self.flush_active_spec_commits(active_lanes) {
                let err_text = err.to_string();
                for lane in active_lanes.drain(..) {
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(GenerationError::Device(err_text.clone()));
                    intake.forget_job(&events);
                    self.recycle_lane(lane);
                }
                return;
            }
            if let Some(spec) = &mut self.speculator {
                if let Err(err) = spec.ensure_capture_rows(&mut self.model, active_lanes.len()) {
                    let err_text = err.to_string();
                    for lane in active_lanes.drain(..) {
                        let events = Arc::clone(&lane.job.events);
                        lane.job.fail(GenerationError::Device(err_text.clone()));
                        intake.forget_job(&events);
                        self.recycle_lane(lane);
                    }
                    return;
                }
            }
            self.model.set_external_capture_enabled(true);
        } else {
            self.model.set_external_capture_enabled(false);
        }

        let snap_positions: Vec<usize> = active_lanes.iter().map(|l| l.session.seq_len()).collect();
        let decode_start = Instant::now();
        let vocab_size = self.info.vocab_size;
        let use_gpu_sampling = active_lanes
            .iter()
            .all(|l| !l.needs_host_logits(vocab_size));

        enum DecodeStepSamples {
            Gpu(Vec<Result<u32, GenerationError>>),
            HostLogits(Vec<f32>),
        }

        let decode_result: Result<DecodeStepSamples, Qwen4ModelError> = if use_gpu_sampling {
            let token_ids: Vec<u32> = active_lanes.iter().map(|l| l.pending_token).collect();
            let positions: Vec<[i32; 3]> = active_lanes.iter().map(|l| l.next_position()).collect();
            let any_custom_pos = active_lanes.iter().any(|l| l.rope_delta != 0);
            let steps: Vec<u64> = active_lanes.iter().map(|l| l.sampler.step).collect();
            let (mut sessions, mut samplers): (
                Vec<&mut Qwen4Session>,
                Vec<&mut sampling::Sampler>,
            ) = active_lanes
                .iter_mut()
                .map(|l| (&mut l.session, &mut l.gpu_sampler))
                .unzip();
            self.model
                .forward_decode_batch_with(
                    &mut sessions,
                    &token_ids,
                    if any_custom_pos {
                        Some(positions.as_slice())
                    } else {
                        None
                    },
                    |enc, logits_buf| {
                        for (lane_idx, sampler) in samplers.iter_mut().enumerate() {
                            sampler.encode_row(enc, logits_buf, lane_idx, steps[lane_idx])?;
                        }
                        Ok(())
                    },
                )
                .map(|()| {
                    let chosen = active_lanes
                        .iter()
                        .map(|l| l.gpu_sampler.chosen().map_err(map_gpu_sampler_error))
                        .collect();
                    DecodeStepSamples::Gpu(chosen)
                })
        } else if active_lanes.len() == 1 {
            let lane = &mut active_lanes[0];
            let pos = if lane.rope_delta != 0 {
                Some(lane.next_position())
            } else {
                None
            };
            self.model
                .forward_decode(&mut lane.session, lane.pending_token, pos)
                .map(DecodeStepSamples::HostLogits)
        } else {
            let token_ids: Vec<u32> = active_lanes.iter().map(|l| l.pending_token).collect();
            let positions: Vec<[i32; 3]> = active_lanes.iter().map(|l| l.next_position()).collect();
            let any_custom_pos = active_lanes.iter().any(|l| l.rope_delta != 0);
            let mut sessions: Vec<&mut Qwen4Session> =
                active_lanes.iter_mut().map(|l| &mut l.session).collect();
            self.model
                .forward_decode_batch(
                    &mut sessions,
                    &token_ids,
                    if any_custom_pos {
                        Some(positions.as_slice())
                    } else {
                        None
                    },
                )
                .map(DecodeStepSamples::HostLogits)
        };

        #[cfg(test)]
        {
            self.decode_forward_count += 1;
        }

        let round_elapsed = decode_start.elapsed();
        let decode_ms = round_elapsed.as_secs_f64() * 1_000.0;
        let decode_us = round_elapsed.as_secs_f64() * 1_000_000.0;
        self.time_debt.record_decode_round(decode_ms);
        self.prefill_tracker.observe_decode_round_ms(decode_ms);

        let samples = match decode_result {
            Ok(s) => s,
            Err(err) => {
                let err_text = err.to_string();
                for lane in active_lanes.drain(..) {
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(GenerationError::Device(err_text.clone()));
                    intake.forget_job(&events);
                    self.recycle_lane(lane);
                }
                return;
            }
        };

        let mut lanes = std::mem::take(active_lanes);
        let sampled_per_lane: Vec<Result<u32, GenerationError>> = match samples {
            DecodeStepSamples::Gpu(chosen) => {
                for (lane, res) in lanes.iter_mut().zip(chosen.iter()) {
                    if let Ok(tok) = *res {
                        lane.sampler.step = lane.sampler.step.saturating_add(1);
                        lane.sampler.push_history(tok);
                        lane.gpu_sampler.push_history(tok);
                    }
                }
                chosen
            }
            DecodeStepSamples::HostLogits(all_logits) => lanes
                .iter_mut()
                .enumerate()
                .map(|(lane_idx, lane)| {
                    let row = &all_logits[lane_idx * vocab_size..(lane_idx + 1) * vocab_size];
                    let tok = lane.sampler.sample(row)?;
                    lane.gpu_sampler.push_history(tok);
                    Ok(tok)
                })
                .collect(),
        };

        let mut surviving: Vec<(ActiveQwen4Lane, Option<PendingThinkingClose>)> =
            Vec::with_capacity(lanes.len());

        for (lane_idx, (mut lane, sample_res)) in
            lanes.into_iter().zip(sampled_per_lane).enumerate()
        {
            let snap_pos = snap_positions[lane_idx];
            match sample_res {
                Ok(tok) => {
                    lane.spec_stats.record_round(false, false, 1, 1, decode_us);
                    let cur_seq = lane.session.seq_len();
                    match self.process_emitted_token(&mut lane, tok, cur_seq, intake) {
                        Qwen4EmitOutcome::Continue => {
                            if need_capture && lane.rope_delta == 0 {
                                if let Some(sl) = &mut lane.spec_lane {
                                    if sl.synced_len() == snap_pos {
                                        sl.defer_commit(lane_idx, 1, snap_pos as u64);
                                    }
                                }
                            }
                            surviving.push((lane, None));
                        }
                        Qwen4EmitOutcome::Finished => {
                            lane.spec_stats.emit_summary(
                                MODEL_TYPE,
                                lane.session.seq_len(),
                                lane.generated_tokens,
                            );
                            self.recycle_lane(lane);
                        }
                        Qwen4EmitOutcome::TriggerThinkingClose {
                            token,
                            close_tokens,
                        } => {
                            if need_capture && lane.rope_delta == 0 {
                                if let Some(sl) = &mut lane.spec_lane {
                                    if sl.synced_len() == snap_pos {
                                        sl.defer_commit(lane_idx, 1, snap_pos as u64);
                                    }
                                }
                            }
                            surviving.push((lane, Some((token, close_tokens))));
                        }
                    }
                }
                Err(err) => {
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(err);
                    intake.forget_job(&events);
                    self.recycle_lane(lane);
                }
            }
        }

        let any_close = surviving.iter().any(|(_, pc)| pc.is_some());
        if any_close {
            let mut plain_lanes: Vec<ActiveQwen4Lane> = Vec::with_capacity(surviving.len());
            let mut close_specs: Vec<Option<(u32, Vec<u32>)>> = Vec::with_capacity(surviving.len());
            for (l, pc) in surviving {
                plain_lanes.push(l);
                close_specs.push(pc);
            }
            if let Err(err) = self.flush_active_spec_commits(&mut plain_lanes) {
                let err_text = err.to_string();
                for lane in plain_lanes {
                    let events = Arc::clone(&lane.job.events);
                    lane.job.fail(GenerationError::Device(err_text.clone()));
                    intake.forget_job(&events);
                    self.recycle_lane(lane);
                }
                return;
            }
            for (mut lane, pc) in plain_lanes.into_iter().zip(close_specs) {
                if let Some((tok, close_toks)) = pc {
                    if self.complete_thinking_close(&mut lane, tok, &close_toks, intake) {
                        active_lanes.push(lane);
                    } else {
                        lane.spec_stats.emit_summary(
                            MODEL_TYPE,
                            lane.session.seq_len(),
                            lane.generated_tokens,
                        );
                        self.recycle_lane(lane);
                    }
                } else {
                    active_lanes.push(lane);
                }
            }
        } else {
            for (lane, _) in surviving {
                active_lanes.push(lane);
            }
        }
    }

    fn pick_next_prefill_index(queue: &mut [PrefillingQwen4Job]) -> Option<usize> {
        if queue.is_empty() {
            return None;
        }
        let candidates: Vec<PrefillCandidate> = queue
            .iter()
            .enumerate()
            .map(|(slot_index, job)| PrefillCandidate {
                slot_index,
                remaining_rows: job.prompt_tokens.len().saturating_sub(job.cursor),
                enqueue_seq: job.enqueue_seq,
                overtaken_count: job.overtaken_count,
                is_visual_leader: false,
            })
            .collect();
        let chosen = select_next_prefill_slot(&candidates, MAX_SRPT_OVERTAKES)?;
        if queue[chosen].overtaken_count >= MAX_SRPT_OVERTAKES {
            queue[chosen].overtaken_count = 0;
        }
        Some(chosen)
    }

    /// Increment `overtaken_count` on every waiting prefill that arrived
    /// strictly earlier than a request whose prefill just completed.
    fn record_completed_prefill_overtakes(
        queue: &mut [PrefillingQwen4Job],
        completed_enqueue_seq: u64,
    ) {
        for waiting in queue.iter_mut() {
            if completed_enqueue_seq > waiting.enqueue_seq {
                waiting.overtaken_count = waiting.overtaken_count.saturating_add(1);
            }
        }
    }

    fn drain_ready_admissions(
        &mut self,
        prefill_queue: &mut Vec<PrefillingQwen4Job>,
        in_flight_admissions: &mut usize,
        has_active_decode: bool,
        intake: &mut ContinuousIntake<'_>,
    ) {
        while *in_flight_admissions > 0 {
            match self.admit_worker.try_recv() {
                Ok(AsyncAdmitOutput::Ready(prepared)) => {
                    *in_flight_admissions -= 1;
                    let events = Arc::clone(&prepared.job.events);
                    match self.attach_prepared_job(*prepared, has_active_decode) {
                        Some(pre) => prefill_queue.push(pre),
                        None => intake.forget_job(&events),
                    }
                }
                Ok(AsyncAdmitOutput::FinishedOrFailed(job)) => {
                    *in_flight_admissions -= 1;
                    let events = Arc::clone(&job.events);
                    intake.forget_job(&events);
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    *in_flight_admissions = 0;
                    break;
                }
            }
        }
    }

    /// Detect a queued group of `>= 2` requests sharing an un-materialized
    /// Radix-LCP anchor (`anchor > cursor`) and elect the shortest-remaining
    /// request as the checkpoint leader so followers can be upgraded from cache
    /// and batched together once the leader materializes `anchor`.
    fn find_lcp_checkpoint_leader(prefill_queue: &[PrefillingQwen4Job]) -> Option<(usize, usize)> {
        if prefill_queue.len() < 2 {
            return None;
        }
        let mut best: Option<(usize, usize, usize, u64)> = None;
        for (i, cand) in prefill_queue.iter().enumerate() {
            if cand.multimodal.is_some() {
                continue;
            }
            let Some(anchor) = cand.lcp_anchor else {
                continue;
            };
            if anchor <= cand.cursor || anchor >= cand.prompt_tokens.len() {
                continue;
            }
            if cand
                .checkpoint_depths
                .get(cand.checkpoint_idx..)
                .is_none_or(|remaining| !remaining.contains(&anchor))
            {
                continue;
            }
            let prefix = &cand.prompt_tokens[..anchor];
            let has_follower = prefill_queue.iter().enumerate().any(|(j, other)| {
                j != i
                    && other.multimodal.is_none()
                    && other.cursor < anchor
                    && other.prompt_tokens.len() > anchor
                    && other.prompt_tokens[..anchor] == *prefix
            });
            if !has_follower {
                continue;
            }
            let rem = cand.prompt_tokens.len().saturating_sub(cand.cursor);
            let key = (rem, cand.enqueue_seq);
            let replace = match best {
                None => true,
                Some((_, _, best_rem, best_seq)) => key < (best_rem, best_seq),
            };
            if replace {
                best = Some((i, anchor, rem, cand.enqueue_seq));
            }
        }
        best.map(|(idx, anchor, _, _)| (idx, anchor))
    }

    /// After a Radix-LCP checkpoint leader finishes a prefill pass that reached
    /// `anchor` (whether returning `StillPrefilling`, `ReadyToDecode`, or
    /// `CompletedImmediately` under S7a zero-split multi-checkpoint prefill),
    /// wait for the leader's `anchor` checkpoint to land in `prefix_cache` and
    /// upgrade all matching queued followers so they coalesce into batched
    /// suffix prefill.
    ///
    /// `anchor_probe` MUST have length `> anchor` (e.g. `prompt_tokens[..anchor + 1]`)
    /// because `wait_for_matching_prefix` checks `max_reusable = len - 1 >= anchor`.
    fn upgrade_lcp_followers_after_leader(
        &mut self,
        prefill_queue: &mut [PrefillingQwen4Job],
        anchor: usize,
        anchor_probe: &[u32],
    ) {
        if anchor == 0 || anchor_probe.len() <= anchor {
            return;
        }
        let anchor_prefix = &anchor_probe[..anchor];
        let has_waiting_follower = prefill_queue.iter().any(|follower| {
            follower.multimodal.is_none()
                && follower.cursor < anchor
                && follower.prompt_tokens.len() > anchor
                && follower.prompt_tokens[..anchor] == *anchor_prefix
        });
        if !has_waiting_follower {
            return;
        }
        if let (Some(worker), Some(cache_mtx)) = (&self.ckpt_worker, &self.prefix_cache) {
            let page_size = cache_mtx
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .page_size
                .max(1);
            worker.wait_for_matching_prefix(
                anchor_probe,
                page_size,
                anchor.saturating_sub(page_size),
            );
        }
        for follower in prefill_queue {
            if follower.multimodal.is_none()
                && follower.cursor < anchor
                && follower.prompt_tokens.len() > anchor
                && follower.prompt_tokens[..anchor] == *anchor_prefix
            {
                let _ = self.upgrade_queued_prefill_from_cache(follower);
            }
        }
    }

    /// Upgrade a waiting prefill job from a newly materialized deeper hot
    /// checkpoint in `prefix_cache` (for example after a Radix-LCP leader
    /// materializes the shared branch prefix), advancing its `cursor` and
    /// re-planning remaining checkpoints so followers become eligible for
    /// batched suffix prefill.
    fn upgrade_queued_prefill_from_cache(&mut self, pre: &mut PrefillingQwen4Job) -> bool {
        if pre.multimodal.is_some() {
            return false;
        }
        let Some(cache_mtx) = &self.prefix_cache else {
            return false;
        };
        let (page_size, maybe_hit) = {
            let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            (
                cache.page_size,
                cache.match_longest_hot_only(&pre.prompt_tokens),
            )
        };
        let Some((depth, ckpt)) = maybe_hit else {
            return false;
        };
        if depth <= pre.cursor || depth >= pre.prompt_tokens.len() {
            return false;
        }
        let rs_ok = if let Some(gdn_i8) = ckpt.borrow_gpu_i8_gdn() {
            pre.session
                .stage_chunked_i8_gdn_restore(&ckpt.base, &gdn_i8)
                .is_ok()
        } else if let Ok(gdn_override) = ckpt.dequantize_gdn() {
            pre.session
                .restore_chunked(&ckpt.base, gdn_override.as_deref())
                .is_ok()
        } else {
            false
        };
        if !rs_ok {
            return false;
        }
        let drafter_ok = match (
            &self.speculator,
            &mut pre.spec_lane,
            ckpt.drafter_snapshot(),
        ) {
            (Some(spec), Some(sl), Some(dsnap)) => {
                sl.pending_commit = None;
                sl.context.restore(dsnap, &spec.drafter.geometry()).is_ok()
                    && sl.synced_len() == depth
            }
            (Some(_), Some(_), None) => {
                self.recycle_spec_lane(pre.spec_lane.take());
                true
            }
            (_, None, _) => true,
            _ => false,
        };
        if !drafter_ok {
            pre.session.reset();
            if let Some(sl) = &mut pre.spec_lane {
                sl.reset();
            }
            pre.cursor = 0;
            pre.cached_tokens = 0;
            return false;
        }
        pre.cursor = depth;
        pre.cached_tokens = depth;
        pre.lcp_anchor = None;
        pre.base_full_chunks = ckpt.base.full_chunks.clone();
        *pre.shared_full_chunks
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = ckpt.base.full_chunks.clone();
        pre.checkpoint_depths = if page_size > 0 {
            plan_qwen4_checkpoint_depths(
                &pre.prompt_tokens,
                &self.info.eos_token_ids,
                depth,
                page_size,
                self.prefix_cache_has_cold_tier,
                None,
            )
        } else {
            Vec::new()
        };
        pre.checkpoint_idx = 0;
        if pre.max_tokens == Some(1) && pre.checkpoint_depths.is_empty() && pre.spec_lane.is_some()
        {
            self.recycle_spec_lane(pre.spec_lane.take());
        }
        true
    }

    fn combine_qwen4_hot_cache_stats(
        &self,
        prefix_live: u64,
        prefix_budget: u64,
    ) -> Option<HotCacheStats> {
        let (ple_live, ple_budget) = if self.model.is_gguf() {
            (
                self.model.ple_host_cache_resident_bytes() as u64,
                self.ple_host_cache_budget_bytes as u64,
            )
        } else {
            (0, 0)
        };
        let combined_budget = prefix_budget.saturating_add(ple_budget);
        if self.prefix_cache.is_some() || combined_budget > 0 {
            Some(HotCacheStats {
                live_bytes: prefix_live.saturating_add(ple_live),
                hot_bytes: combined_budget,
            })
        } else {
            None
        }
    }

    #[cfg(all(test, feature = "device-tests"))]
    fn hot_cache_stats(&self) -> Option<HotCacheStats> {
        let (prefix_live, prefix_budget) = if let Some(cache_mtx) = &self.prefix_cache {
            let cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            (cache.live_bytes as u64, cache.hot_budget_bytes as u64)
        } else {
            (0, 0)
        };
        self.combine_qwen4_hot_cache_stats(prefix_live, prefix_budget)
    }
}

impl Drop for Qwen4Resident {
    fn drop(&mut self) {
        self.maybe_save_expert_hotset(true);
    }
}

impl Resident for Qwen4Resident {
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
        let fp = text_prompt_fingerprint(request);
        if let Some(key) = fp {
            let guard = self
                .rendered_prompt_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some((_, existing)) = guard.iter().find(|(k, _)| *k == key) {
                let cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                return cache.probe_affinity(&existing.tokens);
            }
        }
        let Ok(rendered) = render_qwen4_prompt(
            &self.tokenizer,
            &self.template,
            None,
            self.model.config(),
            request,
            Some(&self.rendered_token_cache),
            self.max_images,
            self.info.context,
        ) else {
            return PrefixAffinity::default();
        };
        let affinity = {
            let cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            cache.probe_affinity(&rendered.tokens)
        };
        if let Some(key) = fp {
            if rendered.multimodal.is_none() {
                let mut guard = self
                    .rendered_prompt_cache
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if guard.len() >= 4 {
                    guard.pop_front();
                }
                guard.push_back((key, rendered));
            }
        }
        affinity
    }

    fn on_memory_pressure(&mut self) {
        // Never block active decode lanes on `prefix_cache` while OS pressure
        // is Normal; when pressure is elevated, supply real combined
        // `(prefix_live + ple_live, prefix_budget + ple_budget)` to
        // `MemoryGuard::should_shed` so `warn_uma_headroom_ok` and
        // `warn_floor_held` account for both host caches accurately.
        let (prefix_live, prefix_budget) = if let Some(cache_mtx) = &self.prefix_cache {
            if let Ok(mut cache) = cache_mtx.try_lock() {
                cache.poll_cold(cold_unix_ms());
                (cache.live_bytes as u64, cache.hot_budget_bytes as u64)
            } else if self.memory_guard.level() == MemoryPressureLevel::Normal {
                return;
            } else {
                let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
                cache.poll_cold(cold_unix_ms());
                (cache.live_bytes as u64, cache.hot_budget_bytes as u64)
            }
        } else {
            (0, 0)
        };
        let stats = self.combine_qwen4_hot_cache_stats(prefix_live, prefix_budget);
        let Some(level) = self.memory_guard.should_shed(stats) else {
            return;
        };
        let is_critical = level == MemoryPressureLevel::Critical;
        let max_protected_branches = self.info.max_concurrency.max(1) + 1;
        let evicted = if let Some(cache_mtx) = &self.prefix_cache {
            let mut cache = cache_mtx.lock().unwrap_or_else(|p| p.into_inner());
            if is_critical {
                cache.evict_all_for_critical()
            } else {
                let live = cache.live_bytes as u64;
                let target_bytes = if live == 0 {
                    0
                } else {
                    ((live as f64 * WARN_DEFICIT_SHED_FRACTION).floor() as u64)
                        .clamp(1, WARN_MAX_SHED_BYTES) as usize
                };
                cache.evict_warn_bytes(target_bytes, max_protected_branches)
            }
        } else {
            Vec::new()
        };
        // Shed GGUF host `IQ4_NL` PLE Clock-LRU alongside hot prefix cache so
        // macOS memory pressure reclaims PLE host RAM immediately.
        if self.model.is_gguf() {
            if is_critical {
                self.model.clear_ple_host_cache();
            } else {
                let current_ple_live = self.model.ple_host_cache_resident_bytes();
                if current_ple_live > 0 {
                    let target_ple_shed = ((current_ple_live as f64 * WARN_DEFICIT_SHED_FRACTION)
                        .ceil() as usize)
                        .clamp(1, WARN_MAX_SHED_BYTES as usize);
                    let _ = self.model.shed_ple_host_cache_bytes(target_ple_shed);
                }
            }
        }
        // Drop freed multi-hundred-MiB checkpoint `Arc`s off the main decode
        // thread so XNU VM unmap never stalls Token-1 -> Token-2 ITL.
        if !evicted.is_empty() {
            let evicted_count = evicted.len();
            if let Err(err) = std::thread::Builder::new()
                .name("genie-q4-evict-drop".to_string())
                .spawn(move || drop(evicted))
            {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = qwen4::MODEL_TYPE,
                    "failed to spawn background prefix-cache eviction drop thread for {evicted_count} entries ({err}); evicted entries dropped inline"
                );
            }
        }
        for session in &mut self.free_sessions {
            session.release_non_resident_pages();
        }
        if is_critical {
            self.free_sessions.truncate(1);
            self.free_spec_lanes.truncate(1);
            self.free_gpu_samplers.truncate(1);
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
        let max_concurrency = self.info.max_concurrency.max(1);
        let mut prefill_queue: Vec<PrefillingQwen4Job> = Vec::new();
        let mut active_lanes: Vec<ActiveQwen4Lane> = Vec::with_capacity(max_concurrency);
        let mut in_flight_admissions = 0usize;
        let mut short_tail_holds = 0usize;

        for job in first_batch {
            let events = Arc::clone(&job.events);
            match self.admit_job(job) {
                Some(pre) => prefill_queue.push(pre),
                None => intake.forget_job(&events),
            }
        }

        while !prefill_queue.is_empty() || !active_lanes.is_empty() || in_flight_admissions > 0 {
            self.on_memory_pressure();
            self.drain_ready_admissions(
                &mut prefill_queue,
                &mut in_flight_admissions,
                !active_lanes.is_empty(),
                intake,
            );

            // If no work is immediately runnable while background admission is
            // finishing tokenization/cold-restore, wait cleanly for one item.
            if prefill_queue.is_empty() && active_lanes.is_empty() && in_flight_admissions > 0 {
                match self.admit_worker.recv() {
                    Some(AsyncAdmitOutput::Ready(prepared)) => {
                        in_flight_admissions -= 1;
                        let events = Arc::clone(&prepared.job.events);
                        match self.attach_prepared_job(*prepared, false) {
                            Some(pre) => prefill_queue.push(pre),
                            None => intake.forget_job(&events),
                        }
                    }
                    Some(AsyncAdmitOutput::FinishedOrFailed(job)) => {
                        in_flight_admissions -= 1;
                        let events = Arc::clone(&job.events);
                        intake.forget_job(&events);
                    }
                    None => {
                        in_flight_admissions = 0;
                    }
                }
                continue;
            }

            let mut prefills_in_turn = 0usize;
            loop {
                self.drain_ready_admissions(
                    &mut prefill_queue,
                    &mut in_flight_admissions,
                    !active_lanes.is_empty(),
                    intake,
                );
                let occupied = prefill_queue.len() + active_lanes.len() + in_flight_admissions;
                if occupied < max_concurrency {
                    let mut newly_admitted = intake.try_admit(self, max_concurrency - occupied);
                    for job in newly_admitted.drain(..) {
                        let events = Arc::clone(&job.events);
                        if !active_lanes.is_empty() && !request_has_visuals(&job.request) {
                            // Never stall active decode lanes on tokenization,
                            // cold-tier adopt, or prefix-cache lookup.
                            match self.enqueue_async_admission(job) {
                                AsyncAdmitEnqueueOutcome::Queued => in_flight_admissions += 1,
                                AsyncAdmitEnqueueOutcome::AttachedSync(pre) => {
                                    prefill_queue.push(*pre);
                                }
                                AsyncAdmitEnqueueOutcome::Dropped => intake.forget_job(&events),
                            }
                        } else {
                            match self.admit_job(job) {
                                Some(pre) => prefill_queue.push(pre),
                                None => intake.forget_job(&events),
                            }
                        }
                    }
                    // Coalesce concurrent batchable HTTP bursts (`2x / 4x / 8x`,
                    // including Multi-Turn `80%` suffix waves with `sum(rem) <= 2048`)
                    // arriving within ~1.2 ms when idle so lanes share one prefill pass.
                    let queued_suffix_sum: usize = prefill_queue
                        .iter()
                        .map(|p| p.prompt_tokens.len().saturating_sub(p.cursor))
                        .sum();
                    if active_lanes.is_empty()
                        && in_flight_admissions == 0
                        && !prefill_queue.is_empty()
                        && prefill_queue.len() < max_concurrency
                        && queued_suffix_sum < PREFILL_COLD_CHUNK_ROWS
                        && prefill_queue.iter().all(|p| {
                            let rem = p.prompt_tokens.len().saturating_sub(p.cursor);
                            p.multimodal.is_none()
                                && rem > 0
                                && rem <= PREFILL_COLD_CHUNK_ROWS
                                && p.thinking_budget
                                    .as_ref()
                                    .is_none_or(|b| !b.has_pending_close())
                                && p.checkpoint_depths
                                    .get(p.checkpoint_idx)
                                    .is_none_or(|&d| d == p.prompt_tokens.len())
                        })
                    {
                        for step in 0..4 {
                            std::thread::sleep(Duration::from_micros(250));
                            let occ =
                                prefill_queue.len() + active_lanes.len() + in_flight_admissions;
                            if occ >= max_concurrency {
                                break;
                            }
                            let more = intake.try_admit(self, max_concurrency - occ);
                            if more.is_empty() && (prefill_queue.len() > 1 || step >= 1) {
                                break;
                            }
                            for job in more {
                                let events = Arc::clone(&job.events);
                                match self.admit_job(job) {
                                    Some(pre) => prefill_queue.push(pre),
                                    None => intake.forget_job(&events),
                                }
                            }
                        }
                    }
                }
                if prefill_queue.is_empty() {
                    break;
                }

                let has_active_decode = !active_lanes.is_empty();
                self.time_debt.drop_if_uncontended(has_active_decode);

                // Short-tail decode protection: when an active decode lane is
                // within SHORT_TAIL_DECODE_TOKENS of completion and only one
                // contending prefill waits, hold prefill briefly so short tails
                // drain cleanly without an extra prefill pause.
                let short_tail_hold = has_active_decode
                    && prefill_queue.len() == 1
                    && short_tail_holds < SHORT_TAIL_DECODE_HOLD_MAX_ROUNDS
                    && active_lanes.iter().any(|lane| {
                        lane.remaining_budget_tokens()
                            .is_some_and(|rem| rem > 0 && rem <= SHORT_TAIL_DECODE_TOKENS)
                    });

                // Synchronize concurrent short-prompt bursts (`<= 256` remaining tokens)
                // before the first multi-lane decode round (`generated_tokens <= 1`) so
                // simultaneous `2x / 4x / 8x` requests enter decode together without
                // `c - 1` staggered single/partial-lane ramp-up rounds.
                let sync_short_burst = has_active_decode
                    && prefills_in_turn < max_concurrency
                    && active_lanes.iter().all(|l| l.generated_tokens <= 1)
                    && prefill_queue
                        .iter()
                        .all(|p| p.prompt_tokens.len().saturating_sub(p.cursor) <= 256);

                let defer_prefill_for_decode = has_active_decode
                    && !sync_short_burst
                    && (self.time_debt.owes_decode() || short_tail_hold);

                if defer_prefill_for_decode {
                    if short_tail_hold {
                        short_tail_holds += 1;
                    }
                    break;
                }

                short_tail_holds = 0;
                let lcp_leader = Self::find_lcp_checkpoint_leader(&prefill_queue);
                let Some(slot_idx) = lcp_leader
                    .map(|(idx, _)| idx)
                    .or_else(|| Self::pick_next_prefill_index(&mut prefill_queue))
                else {
                    break;
                };
                let is_suffix_batch_eligible = |p: &PrefillingQwen4Job| -> bool {
                    let rem = p.prompt_tokens.len().saturating_sub(p.cursor);
                    p.multimodal.is_none()
                        && rem > 0
                        && rem <= PREFILL_COLD_CHUNK_ROWS
                        && p.thinking_budget
                            .as_ref()
                            .is_none_or(|b| !b.has_pending_close())
                        && p.checkpoint_depths
                            .get(p.checkpoint_idx)
                            .is_none_or(|&d| d == p.prompt_tokens.len())
                };
                let max_batch_lanes = max_concurrency.saturating_sub(active_lanes.len());
                let batch_row_budget = if has_active_decode {
                    plan_contended_prefill_chunk_rows(
                        &self.prefill_tracker,
                        0,
                        PREFILL_COLD_CHUNK_ROWS,
                        None,
                        None,
                        QWEN4_MIN_CONTENDED_CHUNK_ROWS,
                        PREFILL_COLD_CHUNK_ROWS,
                        true,
                    )
                    .max(256)
                } else {
                    PREFILL_COLD_CHUNK_ROWS
                };
                let mut batch_indices: Vec<usize> = Vec::new();
                if lcp_leader.is_none()
                    && prefill_queue.len() >= 2
                    && max_batch_lanes >= 2
                    && is_suffix_batch_eligible(&prefill_queue[slot_idx])
                {
                    let first_rem = prefill_queue[slot_idx]
                        .prompt_tokens
                        .len()
                        .saturating_sub(prefill_queue[slot_idx].cursor);
                    if first_rem <= batch_row_budget {
                        batch_indices.push(slot_idx);
                        let mut sum_rem = first_rem;
                        let mut candidates: Vec<(usize, usize)> = prefill_queue
                            .iter()
                            .enumerate()
                            .filter(|&(idx, p)| idx != slot_idx && is_suffix_batch_eligible(p))
                            .map(|(idx, p)| (idx, p.prompt_tokens.len().saturating_sub(p.cursor)))
                            .collect();
                        candidates.sort_by_key(|&(idx, rem)| (rem, idx));
                        for (idx, rem) in candidates {
                            if batch_indices.len() >= max_batch_lanes {
                                break;
                            }
                            if sum_rem.saturating_add(rem) <= batch_row_budget {
                                batch_indices.push(idx);
                                sum_rem += rem;
                            }
                        }
                    }
                }
                let can_batch_short = batch_indices.len() >= 2;
                let prefill_needs_spec_capture = self.speculator.is_some()
                    && if can_batch_short {
                        batch_indices.iter().any(|&idx| {
                            let p = &prefill_queue[idx];
                            p.spec_lane.is_some()
                                && (!p.checkpoint_depths.is_empty() || p.max_tokens != Some(1))
                        })
                    } else {
                        let p = &prefill_queue[slot_idx];
                        p.spec_lane.is_some()
                            && (!p.checkpoint_depths.is_empty() || p.max_tokens != Some(1))
                    };
                if has_active_decode && prefill_needs_spec_capture {
                    let flush_t0 = Instant::now();
                    if let Err(err) = self.flush_active_spec_commits_for_prefill(&mut active_lanes)
                    {
                        let err_text = err.to_string();
                        for lane in active_lanes.drain(..) {
                            let events = Arc::clone(&lane.job.events);
                            lane.job.fail(GenerationError::Device(err_text.clone()));
                            intake.forget_job(&events);
                            self.recycle_lane(lane);
                        }
                    } else {
                        let flush_ms = flush_t0.elapsed().as_secs_f64() * 1_000.0;
                        if flush_ms > 0.05 {
                            self.time_debt.record_contended_prefill(flush_ms);
                        }
                    }
                }
                if can_batch_short {
                    let take_n = batch_indices.len();
                    batch_indices.sort_unstable();
                    let mut batch: Vec<PrefillingQwen4Job> = Vec::with_capacity(take_n);
                    for &idx in batch_indices.iter().rev() {
                        batch.push(prefill_queue.remove(idx));
                    }
                    batch.reverse();
                    let batch_seqs: Vec<u64> = batch.iter().map(|p| p.enqueue_seq).collect();
                    prefills_in_turn += take_n;
                    let new_lanes = {
                        let _fg_guard = self
                            .cold_chunk_store
                            .as_ref()
                            .map(|store| store.begin_foreground_io());
                        self.step_short_prefill_batch(batch, !active_lanes.is_empty(), intake)
                    };
                    for seq in batch_seqs {
                        Self::record_completed_prefill_overtakes(&mut prefill_queue, seq);
                    }
                    let needs_first_decode = should_break_prefill_for_first_decode(
                        new_lanes.iter().map(|l| l.generated_tokens),
                    );
                    #[cfg(test)]
                    if !new_lanes.is_empty() {
                        self.sched_trace.push("prefill_batch_ready");
                    } else {
                        self.sched_trace.push("prefill_batch_completed");
                    }
                    active_lanes.extend(new_lanes);
                    if needs_first_decode
                        || prefills_in_turn >= max_concurrency
                        || prefill_queue.is_empty()
                    {
                        break;
                    }
                    continue;
                }
                let pre = prefill_queue.remove(slot_idx);
                let pre_enqueue_seq = pre.enqueue_seq;
                let leader_anchor: Option<(usize, Vec<u32>)> =
                    lcp_leader.and_then(|(_, anchor)| {
                        (pre.prompt_tokens.len() > anchor)
                            .then(|| (anchor, pre.prompt_tokens[..anchor + 1].to_vec()))
                    });
                prefills_in_turn += 1;
                match self.step_prefill_slot(pre, !active_lanes.is_empty(), intake) {
                    PrefillStepOutcome::ReadyToDecode(lane) => {
                        Self::record_completed_prefill_overtakes(
                            &mut prefill_queue,
                            pre_enqueue_seq,
                        );
                        if let Some((anchor, anchor_probe)) = leader_anchor {
                            self.upgrade_lcp_followers_after_leader(
                                &mut prefill_queue,
                                anchor,
                                &anchor_probe,
                            );
                        }
                        let needs_first_decode =
                            should_break_prefill_for_first_decode([lane.generated_tokens]);
                        #[cfg(test)]
                        self.sched_trace.push("prefill_ready");
                        active_lanes.push(*lane);
                        if needs_first_decode {
                            break;
                        }
                    }
                    PrefillStepOutcome::CompletedImmediately => {
                        Self::record_completed_prefill_overtakes(
                            &mut prefill_queue,
                            pre_enqueue_seq,
                        );
                        if let Some((anchor, anchor_probe)) = leader_anchor {
                            self.upgrade_lcp_followers_after_leader(
                                &mut prefill_queue,
                                anchor,
                                &anchor_probe,
                            );
                        }
                    }
                    PrefillStepOutcome::StillPrefilling(mut still_prefilling) => {
                        #[cfg(test)]
                        self.sched_trace.push("prefill_chunk");
                        // If a Radix-LCP leader just materialized its shared
                        // anchor checkpoint, wait briefly for that prefix to
                        // land in `prefix_cache` and upgrade all waiting
                        // followers so they batch together on the next pass.
                        if let Some((anchor, anchor_probe)) =
                            leader_anchor.filter(|(anchor, _)| still_prefilling.cursor >= *anchor)
                        {
                            still_prefilling.lcp_anchor = None;
                            self.upgrade_lcp_followers_after_leader(
                                &mut prefill_queue,
                                anchor,
                                &anchor_probe,
                            );
                        }
                        prefill_queue.insert(slot_idx.min(prefill_queue.len()), *still_prefilling);
                    }
                    PrefillStepOutcome::Aborted => {}
                }
                if prefills_in_turn >= max_concurrency {
                    break;
                }
            }

            if !active_lanes.is_empty() {
                #[cfg(test)]
                self.sched_trace.push("decode");
                let _fg_guard = self
                    .cold_chunk_store
                    .as_ref()
                    .map(|store| store.begin_foreground_io());
                self.step_decode_lanes(&mut active_lanes, intake);
            }
        }
    }

    #[cfg(test)]
    fn decode_forwards(&self) -> usize {
        self.decode_forward_count
    }
}

/// Decide whether the continuous prefill turn must break immediately to run
/// decode after one or more lanes transitioned from prefill into `active_lanes`.
///
/// Any lane that just emitted Token 1 (`generated_tokens <= 1`) has started its
/// TTST clock; scheduling another waiting prefill chunk before that lane's
/// Token 2 decode stalls TTST by the full contending prefill duration.
fn should_break_prefill_for_first_decode(
    newly_ready_generated_tokens: impl IntoIterator<Item = usize>,
) -> bool {
    newly_ready_generated_tokens
        .into_iter()
        .any(|generated| generated <= 1)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "genie_qwen4_resident_{tag}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct FakeSnapshot {
        seq_len: usize,
        payload_len: usize,
        tag: u8,
    }

    impl Qwen4CheckpointCodec for FakeSnapshot {
        fn byte_len(&self) -> usize {
            self.payload_len
        }

        fn seq_len(&self) -> usize {
            self.seq_len
        }

        fn to_cold_bytes(&self) -> Vec<u8> {
            let mut out = Vec::with_capacity(self.payload_len.max(12));
            out.extend_from_slice(b"FQ4S");
            out.extend_from_slice(&(self.seq_len as u32).to_le_bytes());
            out.push(self.tag);
            out.resize(self.payload_len.max(12), self.tag);
            out
        }

        fn from_cold_bytes(bytes: &[u8]) -> Result<Self, String> {
            if bytes.len() < 12 || &bytes[0..4] != b"FQ4S" {
                return Err("bad fake snapshot header".to_string());
            }
            let seq_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
            let tag = bytes[8];
            Ok(Self {
                seq_len,
                payload_len: bytes.len(),
                tag,
            })
        }
    }

    #[test]
    fn detects_qwen4_directories_and_rejects_other_models() {
        let dir = temp_dir("detect");
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"]}"#,
        )
        .unwrap();
        assert!(is_qwen4_directory(&dir));

        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen3_5","architectures":["Qwen3_5ForCausalLM"]}"#,
        )
        .unwrap();
        assert!(!is_qwen4_directory(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn warmup_diverse_tokens_spreads_unique_valid_ids_across_lanes() {
        let vocab = 248_320usize;
        let mut all_ids = std::collections::HashSet::new();
        for seed in 0..5 {
            let toks = warmup_diverse_tokens::<16>(vocab, seed);
            for &id in &toks {
                assert!(id >= 1 && (id as usize) < vocab);
                assert!(
                    all_ids.insert(id),
                    "expected distinct warmup tokens across lanes, saw duplicate {id}"
                );
            }
        }
        for small_vocab in [1usize, 2, 4, 16, 64] {
            for seed in 0..4 {
                let toks = warmup_diverse_tokens::<16>(small_vocab, seed);
                assert!(toks.iter().all(|&id| (id as usize) < small_vocab));
            }
        }
    }

    #[test]
    fn budget_clipped_verify_width_filters_only_tail_clipped_rounds() {
        // Normal full-width and VerifyBudget-trimmed rounds are never filtered.
        assert!(!has_budget_clipped_verify_width(&[8], &[Some(128)], 7));
        assert!(!has_budget_clipped_verify_width(&[8], &[Some(8)], 7));
        assert!(!has_budget_clipped_verify_width(&[6], &[Some(64)], 7));
        assert!(!has_budget_clipped_verify_width(&[4], &[Some(5)], 7));
        assert!(!has_budget_clipped_verify_width(&[3], &[None], 7));

        // Terminal max_tokens-clipped rounds (`rem < full_width && rem <= width`) are filtered.
        assert!(has_budget_clipped_verify_width(&[3], &[Some(3)], 7));
        assert!(has_budget_clipped_verify_width(&[2], &[Some(2)], 7));
        assert!(has_budget_clipped_verify_width(&[7], &[Some(7)], 7));
        assert!(has_budget_clipped_verify_width(
            &[8, 3],
            &[Some(64), Some(3)],
            7
        ));
    }

    #[test]
    fn resolves_qwen4_reasoning_effort_and_rejects_conflicts() {
        let mut req = GenerationRequest::from_user("hi");
        assert_eq!(
            resolve_qwen4_reasoning_effort(&req).unwrap(),
            ReasoningEffort::High
        );

        req.reasoning_effort = Some("off".to_string());
        assert!(validate_qwen4_request(&req).is_ok());
        assert_eq!(
            resolve_qwen4_reasoning_effort(&req).unwrap(),
            ReasoningEffort::Off
        );

        req.reasoning_effort = Some("xhigh".to_string());
        assert_eq!(
            resolve_qwen4_reasoning_effort(&req).unwrap(),
            ReasoningEffort::Xhigh
        );

        req.reasoning_effort = Some("low".to_string());
        assert_eq!(
            resolve_qwen4_reasoning_effort(&req).unwrap(),
            ReasoningEffort::Low
        );

        req.reasoning_effort = Some("medium".to_string());
        assert!(validate_qwen4_request(&req).is_ok());
        assert_eq!(
            resolve_qwen4_reasoning_effort(&req).unwrap(),
            ReasoningEffort::Medium
        );

        req.reasoning_effort = Some("high".to_string());
        assert!(validate_qwen4_request(&req).is_ok());
        assert_eq!(
            resolve_qwen4_reasoning_effort(&req).unwrap(),
            ReasoningEffort::High
        );

        // Conflict: enable_thinking=false + high must fail validation.
        req.enable_thinking = Some(false);
        req.reasoning_effort = Some("high".to_string());
        assert!(validate_qwen4_request(&req).is_err());

        // Conflict: enable_thinking=true + off must fail validation.
        req.enable_thinking = Some(true);
        req.reasoning_effort = Some("off".to_string());
        assert!(validate_qwen4_request(&req).is_err());

        // Invalid effort string must fail validation.
        req.enable_thinking = None;
        req.reasoning_effort = Some("ultra".to_string());
        assert!(validate_qwen4_request(&req).is_err());
    }

    #[test]
    fn qwen4_render_options_preserves_prior_reasoning_across_user_turns() {
        let mut assistant_with_reasoning = Message::new(Role::Assistant, "answer 1");
        assistant_with_reasoning.reasoning_content = Some("prior chain of thought".to_string());
        let assistant_pruned = Message::new(Role::Assistant, "answer 2");

        let mut req = GenerationRequest::from_user("follow-up");
        req.reasoning_effort = Some("xhigh".to_string());
        req.messages = vec![
            Message::new(Role::User, "first question"),
            assistant_with_reasoning,
            Message::new(Role::User, "second question"),
            assistant_pruned,
            Message::new(Role::User, "third question"),
        ];

        let effort = resolve_qwen4_reasoning_effort(&req).unwrap();
        let opts = qwen4_render_options(&req, effort, Vec::new());
        assert!(
            opts.preserve_thinking,
            "qwen4_resident must preserve reasoning_content already kept by the server layer"
        );

        let mut prepared_visuals = Vec::new();
        let lowered: Vec<ChatMessage> = req
            .messages
            .iter()
            .map(|msg| lower_qwen4_message(msg, None, None, &mut prepared_visuals).unwrap())
            .collect();
        let rendered = Qwen4ChatTemplate::default_template()
            .render(&lowered, &opts)
            .unwrap();
        assert!(
            rendered.contains("<think>prior chain of thought</think>answer 1"),
            "prior reasoning before later user turns must stay intact: {rendered}"
        );
        assert!(
            rendered.contains("<think></think>answer 2"),
            "assistant turns already pruned by server stay empty: {rendered}"
        );
    }

    #[test]
    fn prefix_cache_preserves_reverse_attached_checkpoints_and_guards_oversized_entries() {
        let cfg = PrefixCacheConfig {
            page_size: 4,
            gdn_chunk: 1,
            hot_bytes: 200,
            admission_session_bytes: 200,
            admission_total_bytes: 400,
            ttl_ms: 60_000,
            salt: "qwen4-test".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut cache = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-test",
            "layout-test",
            None,
        )
        .unwrap();

        // Insert deeper continuation (8 tokens, 120 bytes).
        let deep_tokens: Vec<u32> = (1..=8).collect();
        assert!(cache.insert(
            deep_tokens.clone(),
            Arc::new(FakeSnapshot {
                seq_len: 8,
                payload_len: 120,
                tag: 0x22,
            })
        ));

        // Non-destructive oversized-entry guard: 250 bytes > 200 byte hot budget
        // must fail WITHOUT evicting `deep_tokens`!
        let oversized_tokens: Vec<u32> = (100..108).collect();
        assert!(!cache.insert(
            oversized_tokens,
            Arc::new(FakeSnapshot {
                seq_len: 8,
                payload_len: 250,
                tag: 0xFF,
            })
        ));
        let (matched_len, hit) = cache
            .match_longest(&[1, 2, 3, 4, 5, 6, 7, 8, 9])
            .expect("oversized insert must not evict existing entries");
        assert_eq!(matched_len, 8);
        assert_eq!(hit.tag, 0x22);

        // Reverse-attached shallower prefix (4 tokens, 120 bytes): cannot fit
        // alongside the 120-byte deeper continuation under 200-byte budget, so
        // it must NOT evict the deeper continuation!
        let shallow_tokens: Vec<u32> = (1..=4).collect();
        assert!(!cache.insert(
            shallow_tokens,
            Arc::new(FakeSnapshot {
                seq_len: 4,
                payload_len: 120,
                tag: 0x11,
            })
        ));
        let (matched_len2, hit2) = cache
            .match_longest(&[1, 2, 3, 4, 5, 6, 7, 8, 9])
            .expect("reverse-attached shallow prefix must preserve deeper checkpoint");
        assert_eq!(matched_len2, 8);
        assert_eq!(hit2.tag, 0x22);
    }

    #[test]
    fn build_chunk_vision_mask_maps_chunk_local_indices_and_skips_text_only_chunks() {
        let indices = [2usize, 3, 7, 10];
        assert_eq!(build_chunk_vision_mask(&indices, 4, 7), None);
        assert_eq!(
            build_chunk_vision_mask(&indices, 1, 6),
            Some(vec![false, true, true, false, false])
        );
        assert_eq!(
            build_chunk_vision_mask(&indices, 7, 11),
            Some(vec![true, false, false, true])
        );
        assert_eq!(build_chunk_vision_mask(&indices, 5, 5), None);
    }

    #[test]
    fn plan_qwen4_checkpoint_depths_emits_periodic_and_stable_tail_checkpoints() {
        let im_end = 248_046u32;

        // Single-turn prompt where `<|im_end|>` sits before the final aligned depth:
        // must emit a stable-tail depth strictly before `<|im_end|>` plus `prompt_len`
        // (no redundant `aligned` split or 1-token `prompt_len - 1` split).
        let mut prompt = vec![42u32; 2056];
        prompt[2047] = im_end; // 9 chat-template closing tokens after user content
        let depths = plan_qwen4_checkpoint_depths(&prompt, &[im_end], 0, 32, false, None);
        assert_eq!(depths, vec![2016, 2056]);

        // When `<|im_end|>` sits after `aligned` (e.g. idx = 2051 > 2048), `aligned`
        // itself is already strictly before `<|im_end|>` so no extra tail split is added.
        let mut prompt2 = vec![42u32; 2060];
        prompt2[2051] = im_end;
        let depths2 = plan_qwen4_checkpoint_depths(&prompt2, &[im_end], 0, 32, false, None);
        assert_eq!(depths2, vec![2048, 2060]);

        // Multi-chunk prompt (> 2048 tokens) emits periodic 2048-stride checkpoints,
        // a stable-tail checkpoint strictly before `<|im_end|>`, and `prompt_len`.
        let mut prompt3 = vec![42u32; 6184];
        prompt3[6175] = im_end;
        let depths3 = plan_qwen4_checkpoint_depths(&prompt3, &[im_end], 0, 32, false, None);
        assert_eq!(depths3, vec![2048, 4096, 6144, 6184]);

        // Resumed multi-turn continuations (both `<= 2048` and `unc in (2048, 5000)`)
        // emit only `prompt_len` when cold tier is disabled and not crossing
        // `QWEN4_COLD_CONTINUATION_STRIDE`, eliminating redundant tiny splits.
        let resumed = plan_qwen4_checkpoint_depths(&prompt3, &[im_end], 4500, 32, false, None);
        assert_eq!(resumed, vec![6184]);
        let resumed_mid = plan_qwen4_checkpoint_depths(&prompt3, &[im_end], 2500, 32, false, None);
        assert_eq!(
            resumed_mid,
            vec![6184],
            "resumed turn with unc=3684 in (2048, 5000) must not emit stable_tail or prompt_len-1 splits"
        );
        let prompt_cold_stride = vec![42u32; 17_000];
        let resumed_stride =
            plan_qwen4_checkpoint_depths(&prompt_cold_stride, &[im_end], 15_800, 32, false, None);
        assert_eq!(resumed_stride, vec![16_992, 17_000]);
        let prompt_cold_aligned = vec![42u32; 16_992];
        let resumed_stride_aligned =
            plan_qwen4_checkpoint_depths(&prompt_cold_aligned, &[im_end], 13_000, 32, false, None);
        assert_eq!(
            resumed_stride_aligned,
            vec![16_992],
            "page-aligned prompt_len crossing cold stride needs no extra aligned split"
        );

        // Very long prompt widens periodic stride evenly and caps intermediate checkpoints
        // so snapshot memory stays bounded without clustering at the tail.
        let mut long_prompt = vec![7u32; 65_600];
        long_prompt[65_590] = im_end;
        let long_depths = plan_qwen4_checkpoint_depths(&long_prompt, &[im_end], 0, 32, false, None);
        assert_eq!(
            long_depths,
            vec![10_240, 20_480, 30_720, 40_960, 51_200, 61_440, 65_568, 65_600]
        );
    }

    #[test]
    fn plan_qwen4_checkpoint_depths_emits_page_aligned_cold_turn_heads_and_lcp_anchor() {
        let im_end = 248_046u32;
        let step = 32usize;

        // Cold tier enabled on multi-turn continuation (e.g. AgentX `t=30`: 119,645 tokens
        // resuming from 118,101): emits `[119_616]` as the primary cold-spillable turn head
        // without splitting a tiny 29-token second capture pass.
        let turn30 = vec![5u32; 119_645];
        assert_eq!(
            plan_qwen4_checkpoint_depths(&turn30, &[im_end], 118_101, step, true, None),
            vec![119_616]
        );
        // AgentX `04dba6fe t=4` (75,351 resuming from 72,704): emits `[75_328]`.
        let turn4 = vec![5u32; 75_351];
        assert_eq!(
            plan_qwen4_checkpoint_depths(&turn4, &[im_end], 72_704, step, true, None),
            vec![75_328]
        );
        // Already page-aligned prompt_len needs no rounding.
        let aligned_prompt = vec![5u32; 119_616];
        assert_eq!(
            plan_qwen4_checkpoint_depths(&aligned_prompt, &[im_end], 118_101, step, true, None),
            vec![119_616]
        );
        // Tiny delta within the same page (`aligned <= cached_tokens`) falls back to `prompt_len`.
        let tiny_delta = vec![5u32; 118_110];
        assert_eq!(
            plan_qwen4_checkpoint_depths(&tiny_delta, &[im_end], 118_101, step, true, None),
            vec![118_110]
        );

        // Radix-LCP miss-planted anchor (`multiturn_80_8x`: 4,113 tok, cached=2,048,
        // lcp_anchor=Some(3,264)) inserts 3,264 before 4,113.
        let mt80 = vec![9u32; 4_113];
        assert_eq!(
            plan_qwen4_checkpoint_depths(&mt80, &[im_end], 2_048, step, false, Some(3_264)),
            vec![3_264, 4_113]
        );
        // Negative control: unaligned or out-of-range lcp_anchor is ignored.
        assert_eq!(
            plan_qwen4_checkpoint_depths(&mt80, &[im_end], 2_048, step, false, Some(3_265)),
            vec![4_113]
        );
        assert_eq!(
            plan_qwen4_checkpoint_depths(&mt80, &[im_end], 2_048, step, false, Some(2_048)),
            vec![4_113]
        );
    }

    #[test]
    fn paged_byte_writer_matches_chunk_checkpoint_into_pages() {
        for (total_len, page_count) in [(0usize, 1), (17, 1), (17, 5), (1024, 32), (10_003, 19)] {
            let data: Vec<u8> = (0..total_len)
                .map(|i| ((i * 131 + 7) & 0xff) as u8)
                .collect();
            let expected = chunk_checkpoint_into_pages(data.clone(), page_count);
            let mut writer = PagedByteWriter::new(data.len(), page_count);
            let mut cur = 0usize;
            for step in [1usize, 3, 7, 13, 64, 257, 1024].iter().cycle() {
                if cur >= data.len() {
                    break;
                }
                let end = (cur + *step).min(data.len());
                writer.write(&data[cur..end]);
                cur = end;
            }
            let actual = writer.finish();
            assert_eq!(actual.len(), expected.len());
            for (a, e) in actual.iter().zip(expected.iter()) {
                assert_eq!(a.id(), e.id());
                assert_eq!(a.as_bytes(), e.as_bytes());
            }
        }
    }

    #[test]
    fn plan_qwen4_checkpoint_depths_skips_short_prompts_while_preserving_cached_suite_hits() {
        let im_end = 248_046u32;
        let page_size = 32usize;

        // 1. Short prompts (`<= 4 * page_size = 128` tokens, including 35-token c=2/c=4
        //    concurrent prompts) emit ZERO checkpoints so prefill runs in a single pass
        //    without synchronous ~64 MiB GPU->CPU snapshot stalls or hot-cache churn.
        for short_len in [1usize, 2, 32, 35, 64, 96, 128] {
            let mut short_prompt = vec![19u32; short_len];
            if short_len > 9 {
                short_prompt[short_len - 9] = im_end;
            }
            let depths =
                plan_qwen4_checkpoint_depths(&short_prompt, &[im_end], 0, page_size, false, None);
            assert!(
                depths.is_empty(),
                "short prompt len={short_len} must emit zero checkpoints, got {depths:?}"
            );
        }

        // 2. Just above the 4-page threshold (`129` tokens -> `max_depth = 128 >= 128`),
        //    checkpoint planning activates cleanly.
        let threshold_prompt = vec![19u32; 129];
        assert_eq!(
            plan_qwen4_checkpoint_depths(&threshold_prompt, &[im_end], 0, page_size, false, None),
            vec![128, 129]
        );

        // 3. Single-turn `~3,311`-token cached-suite prompt (`tools/bench/run.py --suites cached`)
        //    where `<|im_end|>` sits 9 tokens from the end (`idx = 3302`) hits the page-aligned
        //    prefix checkpoint cleanly when a follow-up suffix is appended before `<|im_end|>`.
        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 16 * 1024,
            admission_session_bytes: 4 * 1024,
            admission_total_bytes: 16 * 1024,
            ttl_ms: 60_000,
            salt: "qwen4-3311-cached".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut cache = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/40",
            "weights-3311",
            "layout-3311",
            None,
        )
        .unwrap();

        let mut prime_3311: Vec<u32> = (1..=3302).collect();
        prime_3311.push(im_end);
        prime_3311.extend_from_slice(&[9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008]);
        assert_eq!(prime_3311.len(), 3311);

        let depths_3311 =
            plan_qwen4_checkpoint_depths(&prime_3311, &[im_end], 0, page_size, false, None);
        for (idx, &d) in depths_3311.iter().enumerate() {
            assert!(cache.insert(
                prime_3311[..d].to_vec(),
                Arc::new(FakeSnapshot {
                    seq_len: d,
                    payload_len: 512,
                    tag: idx as u8,
                })
            ));
        }

        let mut followup_3311: Vec<u32> = (1..=3302).collect();
        followup_3311.extend_from_slice(&[7101, 7102, 7103, 7104, 7105, 7106, 7107, 7108]);
        followup_3311.push(im_end);
        followup_3311.extend_from_slice(&[9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008]);

        let (matched_3311, _) = cache
            .match_longest(&followup_3311)
            .expect("3311-token tail-appended prompt must hit page-aligned checkpoint");
        assert_eq!(matched_3311, 3296);
    }

    #[test]
    fn prefix_cache_tail_appended_single_turn_prompt_hits_prior_checkpoint() {
        let im_end = 248_046u32;
        let page_size = 32usize;
        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 16 * 1024,
            admission_session_bytes: 4 * 1024,
            admission_total_bytes: 16 * 1024,
            ttl_ms: 60_000,
            salt: "qwen4-tail-append".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut cache = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-tail",
            "layout-tail",
            None,
        )
        .unwrap();

        // Prime a single-turn chat prompt whose `<|im_end|>` precedes `aligned` (2048):
        // user text is `0..2047`, closing chat template suffix is `2047..2056`.
        let mut prime: Vec<u32> = (1..=2047).collect();
        prime.push(im_end);
        prime.extend_from_slice(&[9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008]);
        assert_eq!(prime.len(), 2056);

        let depths = plan_qwen4_checkpoint_depths(&prime, &[im_end], 0, page_size, false, None);
        for (idx, &d) in depths.iter().enumerate() {
            assert!(cache.insert(
                prime[..d].to_vec(),
                Arc::new(FakeSnapshot {
                    seq_len: d,
                    payload_len: 512,
                    tag: idx as u8,
                })
            ));
        }

        // Follow-up appends 10 tokens inside the user message right before `<|im_end|>`
        // (matching `tools/bench/run.py --suites cached`).
        let mut followup: Vec<u32> = (1..=2047).collect();
        followup.extend_from_slice(&[7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008, 7009, 7010]);
        followup.push(im_end);
        followup.extend_from_slice(&[9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008]);

        let (matched_len, _) = cache
            .match_longest(&followup)
            .expect("tail-appended single-turn prompt must hit stable-tail checkpoint");
        assert_eq!(matched_len, 2016);

        // Multi-turn continuation extending the full prime prompt hits `prompt_len` (2056).
        let mut multiturn = prime.clone();
        multiturn.extend_from_slice(&[8001, 8002, 8003, 8004]);
        let (mt_matched, _) = cache
            .match_longest(&multiturn)
            .expect("multi-turn continuation must hit prompt_len checkpoint");
        assert_eq!(mt_matched, 2056);
    }

    #[test]
    fn prefix_cache_cold_tier_roundtrips_and_fails_open_on_corrupt_payload() {
        let cold_dir = temp_dir("cold_unit");
        let page_size = 16usize;
        let min_tokens = cache::cold::MIN_RESTORE_TOKENS.max(page_size);
        let depth = min_tokens.div_ceil(page_size) * page_size;
        let prefix: Vec<u32> = (10..(10 + depth as u32)).collect();
        let mut query = prefix.clone();
        query.push(999);

        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 1024 * 1024,
            ttl_ms: 60_000,
            admission_session_bytes: 1024 * 1024,
            admission_total_bytes: 2 * 1024 * 1024,
            salt: "qwen4-cold-unit".to_string(),
            cold_dir: Some(cold_dir.clone()),
            cold_disk_quota: Some(16 * 1024 * 1024),
        };

        {
            let mut writer = Qwen4PrefixCache::<FakeSnapshot>::open(
                &cfg,
                "qwen4_moe/2",
                "weights-cold",
                "layout-cold",
                None,
            )
            .unwrap();
            assert!(writer.insert(
                prefix.clone(),
                Arc::new(FakeSnapshot {
                    seq_len: depth,
                    payload_len: 256,
                    tag: 0x7A,
                })
            ));
            // Drop flushes pending cold writes to SSD.
        }

        // Reopen fresh instance (empty hot RAM) and restore from SSD cold tier.
        let mut reader = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-cold",
            "layout-cold",
            None,
        )
        .unwrap();
        let (matched, snap) = reader
            .match_longest(&query)
            .expect("must adopt persisted Qwen4 snapshot from SSD cold tier");
        assert_eq!(matched, depth);
        assert_eq!(snap.tag, 0x7A);
        drop(reader);

        // Negative control: corrupt every file in cold_dir and verify fail-open (None, no panic).
        fn corrupt_files(dir: &Path) {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        corrupt_files(&path);
                    } else if let Ok(mut data) = std::fs::read(&path) {
                        for b in &mut data {
                            *b ^= 0xFF;
                        }
                        let _ = std::fs::write(&path, data);
                    }
                }
            }
        }
        corrupt_files(&cold_dir);
        let mut reader_corrupt = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-cold",
            "layout-cold",
            None,
        )
        .unwrap();
        assert!(reader_corrupt.match_longest(&query).is_none());

        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn chunk_dedup_cold_tier_preserves_shared_prefix_sibling_branches_and_fails_open_on_corrupt_chunk(
    ) {
        let cold_dir = temp_dir("cold_chunk_dedup");
        let page_size = 32usize;
        // Two sibling conversations sharing the first 2,048 tokens (exact same
        // `cold_record_namespace`) and diverging afterward:
        //   conv_a: 3,072 tokens (3 full 1024-token chunks: C0, C1, C2_a)
        //   conv_b: 2,560 tokens (2 full 1024-token chunks: C0, C1 + 512 tail)
        // Previously `has_record_at_or_deeper` suppressed conv_b completely!
        let shared: Vec<u32> = (100u32..(100 + 2048)).collect();
        let mut conv_a = shared.clone();
        conv_a.extend(10_000u32..(10_000 + 1024));
        let mut conv_b = shared.clone();
        conv_b.extend(20_000u32..(20_000 + 512));

        let make_chunk = |fill: u8, token_count: usize| QsaKvChunk {
            token_count,
            kv_format: metal::kv_pool::KvFormat::Bf16,
            indexer_format: QsaIndexerFormat::Fp32,
            k_layers: vec![vec![fill; token_count * 4]],
            v_layers: vec![vec![fill.wrapping_add(1); token_count * 4]],
            pooled_layers: vec![vec![fill.wrapping_add(2); (token_count / 4) * 4]],
        };
        let make_ckpt =
            |tokens: &[u32], ns_hash: u64, fill_last: u8| -> Arc<Qwen4CachedCheckpoint> {
                let chunk_ids = compute_chunk_prefix_ids(ns_hash, tokens);
                let mut full_chunks = Vec::with_capacity(chunk_ids.len());
                for (idx, cid) in chunk_ids.into_iter().enumerate() {
                    let fill = if idx < 2 {
                        (idx as u8).wrapping_add(1)
                    } else {
                        fill_last
                    };
                    full_chunks.push((
                        cid,
                        Arc::new(make_chunk(fill, qwen4::model::QWEN4_KV_CHUNK_TOKENS)),
                    ));
                }
                let tail_len = tokens.len() % qwen4::model::QWEN4_KV_CHUNK_TOKENS;
                let tail_chunk = if tail_len > 0 {
                    Some(make_chunk(fill_last, tail_len))
                } else {
                    None
                };
                let snap = Qwen4ChunkedSnapshot {
                    seq_len: tokens.len(),
                    kv_format: metal::kv_pool::KvFormat::Bf16,
                    indexer_format: QsaIndexerFormat::Fp32,
                    num_layers: 1,
                    compress_ratio: 4,
                    positions: (0..tokens.len()).map(|i| [i as i32; 3]).collect(),
                    gdn_layers: Vec::new(),
                    ple_layers: Vec::new(),
                    full_chunks,
                    tail_chunk,
                    qsa_tail_raw_keys: vec![Vec::new()],
                };
                Arc::new(Qwen4CachedCheckpoint::from_parts(
                    snap,
                    CachedStateFormat::Exact,
                    None,
                ))
            };

        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 64 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_session_bytes: 64 * 1024 * 1024,
            admission_total_bytes: 128 * 1024 * 1024,
            salt: "qwen4-chunk-dedup".to_string(),
            cold_dir: Some(cold_dir.clone()),
            cold_disk_quota: Some(32 * 1024 * 1024),
        };

        let unique_chunk_id_a;
        {
            let mut writer = Qwen4PrefixCache::<Qwen4CachedCheckpoint>::open(
                &cfg,
                "qwen4_moe/2",
                "weights-dedup",
                "layout-dedup",
                None,
            )
            .unwrap();
            let ns_hash = writer.namespace_hash;
            let ckpt_a = make_ckpt(&conv_a, ns_hash, 0xA1);
            let ckpt_b = make_ckpt(&conv_b, ns_hash, 0xB2);
            unique_chunk_id_a = ckpt_a.base.full_chunks[2].0;

            // Insert deeper conv_a FIRST, then shallower sibling conv_b.
            assert!(writer.insert(conv_a.clone(), ckpt_a));
            // Wait until conv_a finishes encoding/writing before checking store counts.
            for _ in 0..200 {
                writer.poll_cold(cold_unix_ms());
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(writer.insert(conv_b.clone(), ckpt_b));
            for _ in 0..200 {
                writer.poll_cold(cold_unix_ms());
                std::thread::sleep(Duration::from_millis(2));
            }

            let store = writer
                .cold
                .as_ref()
                .and_then(|s| s.chunk_store.as_ref())
                .expect("external chunk store must be active for Qwen4CachedCheckpoint");
            // Shared chunks C0, C1 persisted ONCE + unique C2_a = exactly 3 chunks on disk!
            assert_eq!(store.chunk_count(), 3);
            assert!(store.used_bytes() > 0);
        }

        // Reopen with empty hot RAM: BOTH conv_a AND conv_b must restore cleanly!
        let mut query_a = conv_a.clone();
        query_a.push(99_001);
        let mut query_b = conv_b.clone();
        query_b.push(99_002);
        let mut reader = Qwen4PrefixCache::<Qwen4CachedCheckpoint>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-dedup",
            "layout-dedup",
            None,
        )
        .unwrap();
        let (depth_b, hit_b) = reader
            .match_longest(&query_b)
            .expect("shallower shared-prefix sibling conv_b must restore from cold tier");
        assert_eq!(depth_b, conv_b.len());
        assert_eq!(hit_b.base.tail_chunk.as_ref().unwrap().k_layers[0][0], 0xB2);

        let (depth_a, hit_a) = reader
            .match_longest(&query_a)
            .expect("deeper shared-prefix sibling conv_a must restore from cold tier");
        assert_eq!(depth_a, conv_a.len());
        assert_eq!(hit_a.base.full_chunks[2].1.k_layers[0][0], 0xA1);
        drop(reader);

        // Negative control: corrupt conv_a's unique .q4c chunk file -> conv_a fails open,
        // while conv_b (which doesn't reference C2_a) still restores cleanly!
        let ns_digest = NamespaceDigest::of(
            &Namespace::new("qwen4_moe/2", "weights-dedup", "layout-dedup")
                .with_salt("qwen4-chunk-dedup"),
        );
        let chunk_file = cold_dir
            .join(ns_digest.as_hex())
            .join("chunks")
            .join(Qwen4ColdChunkStore::chunk_filename(unique_chunk_id_a));
        let mut raw_chunk = fs::read(&chunk_file).expect("chunk file must exist");
        raw_chunk[10] ^= 0xFF;
        fs::write(&chunk_file, raw_chunk).expect("corrupt chunk file");

        let mut reader2 = Qwen4PrefixCache::<Qwen4CachedCheckpoint>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-dedup",
            "layout-dedup",
            None,
        )
        .unwrap();
        // conv_a manifest fails CRC on C2_a and fails open (no panic).
        assert!(reader2.match_longest(&query_a).is_none());
        // conv_b does not depend on C2_a and still succeeds!
        let (depth_b2, _) = reader2
            .match_longest(&query_b)
            .expect("unaffected sibling conv_b must still restore");
        assert_eq!(depth_b2, conv_b.len());

        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn qwen4_contended_chunk_planner_amortizes_256_expert_moe_on_fast_and_slow_hardware() {
        let mut tracker = PrefillLatencyTracker::new(QWEN4_CONTENDED_DECODE_GAP_MS)
            .with_min_contended_rows(QWEN4_MIN_CONTENDED_CHUNK_ROWS.max(MIN_CONTENDED_CHUNK_ROWS));

        // M5 Max int8/auto long-KV throughput (~0.24 ms/row at 100K KV) -> 2048 rows (~491 ms).
        tracker.observe_at_kv(1024, 100_000, 245.0);
        let fast_rows = plan_contended_prefill_chunk_rows(
            &tracker,
            100_000,
            120_000,
            None,
            None,
            QWEN4_MIN_CONTENDED_CHUNK_ROWS,
            PREFILL_COLD_CHUNK_ROWS,
            true,
        );
        assert!(
            fast_rows >= 1920,
            "expected >= 1920 rows at 0.24 ms/row, got {fast_rows}"
        );

        // Slower chip (~0.70 ms/row) scales down proportionally (~704 rows) without exceeding 500ms.
        let mut slower = PrefillLatencyTracker::new(QWEN4_CONTENDED_DECODE_GAP_MS)
            .with_min_contended_rows(QWEN4_MIN_CONTENDED_CHUNK_ROWS.max(MIN_CONTENDED_CHUNK_ROWS));
        slower.observe_at_kv(512, 100_000, 358.4);
        let slow_rows = plan_contended_prefill_chunk_rows(
            &slower,
            100_000,
            120_000,
            None,
            None,
            QWEN4_MIN_CONTENDED_CHUNK_ROWS,
            PREFILL_COLD_CHUNK_ROWS,
            true,
        );
        assert!(
            (640..=768).contains(&slow_rows),
            "expected proportional scale-down (~704 rows), got {slow_rows}"
        );
    }

    #[test]
    fn qwen4_long_kv_contended_pacing_targets_65ms_gap_with_256_row_floor() {
        let mut tracker = PrefillLatencyTracker::new(QWEN4_CONTENDED_DECODE_GAP_MS)
            .with_min_contended_rows(QWEN4_MIN_CONTENDED_CHUNK_ROWS.max(MIN_CONTENDED_CHUNK_ROWS))
            .with_long_kv_decode_gap_target_ms(LONG_KV_CONTENDED_DECODE_GAP_MS)
            .with_long_kv_min_contended_rows(QWEN4_LONG_KV_MIN_CONTENDED_CHUNK_ROWS);

        // Long-KV (`100K` bf16 KV at `0.35 ms/row`): `65 / 0.35 = 185` -> floored to 256 rows.
        tracker.observe_at_kv(256, 100_000, 89.6);
        assert_eq!(
            plan_contended_prefill_chunk_rows(
                &tracker,
                100_000,
                120_000,
                None,
                None,
                qwen4_min_contended_chunk_rows(100_000),
                PREFILL_COLD_CHUNK_ROWS,
                true,
            ),
            256
        );
        // Short-KV (`4K` at `0.25 ms/row`): retains 500 ms target & 512 floor (`1984` rows).
        tracker.observe_at_kv(512, 4_096, 128.0);
        assert_eq!(
            plan_contended_prefill_chunk_rows(
                &tracker,
                4_096,
                8_192,
                None,
                None,
                qwen4_min_contended_chunk_rows(4_096),
                PREFILL_COLD_CHUNK_ROWS,
                true,
            ),
            1_984
        );
        // Uncontended long-KV prefill stays at full 2,048 rows.
        assert_eq!(
            plan_contended_prefill_chunk_rows(
                &tracker,
                100_000,
                120_000,
                None,
                None,
                qwen4_min_contended_chunk_rows(100_000),
                PREFILL_COLD_CHUNK_ROWS,
                false,
            ),
            2_048
        );
    }

    #[test]
    fn superseded_chain_retirement_reclaims_linear_turns_while_preserving_branches_and_shared_chunks(
    ) {
        let page_size = 32usize;
        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 256 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_session_bytes: 256 * 1024 * 1024,
            admission_total_bytes: 256 * 1024 * 1024,
            salt: "qwen4-retire-chain".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut cache = Qwen4PrefixCache::<Qwen4CachedCheckpoint>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-retire",
            "layout-retire",
            None,
        )
        .unwrap();
        let ns_hash = cache.namespace_hash;

        let shared_chunk0 = Arc::new(QsaKvChunk {
            token_count: QWEN4_KV_CHUNK_TOKENS,
            kv_format: metal::kv_pool::KvFormat::Bf16,
            indexer_format: QsaIndexerFormat::Fp32,
            k_layers: vec![vec![0x11; QWEN4_KV_CHUNK_TOKENS * 4]],
            v_layers: vec![vec![0x22; QWEN4_KV_CHUNK_TOKENS * 4]],
            pooled_layers: vec![vec![0x33; (QWEN4_KV_CHUNK_TOKENS / 4) * 4]],
        });
        let make_turn = |tokens: &[u32], gdn_fill: f32| -> Arc<Qwen4CachedCheckpoint> {
            let ids = compute_chunk_prefix_ids(ns_hash, tokens);
            let mut full_chunks = Vec::with_capacity(ids.len());
            for (idx, cid) in ids.into_iter().enumerate() {
                let arc = if idx == 0 {
                    Arc::clone(&shared_chunk0)
                } else {
                    Arc::new(QsaKvChunk {
                        token_count: QWEN4_KV_CHUNK_TOKENS,
                        kv_format: metal::kv_pool::KvFormat::Bf16,
                        indexer_format: QsaIndexerFormat::Fp32,
                        k_layers: vec![vec![
                            (idx as u8).wrapping_add(1);
                            QWEN4_KV_CHUNK_TOKENS * 4
                        ]],
                        v_layers: vec![vec![
                            (idx as u8).wrapping_add(2);
                            QWEN4_KV_CHUNK_TOKENS * 4
                        ]],
                        pooled_layers: vec![vec![
                            (idx as u8).wrapping_add(3);
                            (QWEN4_KV_CHUNK_TOKENS / 4) * 4
                        ]],
                    })
                };
                full_chunks.push((cid, arc));
            }
            let snap = Qwen4ChunkedSnapshot {
                seq_len: tokens.len(),
                kv_format: metal::kv_pool::KvFormat::Bf16,
                indexer_format: QsaIndexerFormat::Fp32,
                num_layers: 1,
                compress_ratio: 4,
                positions: (0..tokens.len()).map(|i| [i as i32; 3]).collect(),
                gdn_layers: vec![GdnSnapshotEntry {
                    layer_idx: 0,
                    conv_state: vec![gdn_fill; 16],
                    recurrent_state: vec![gdn_fill; 4096],
                }],
                ple_layers: Vec::new(),
                full_chunks,
                tail_chunk: None,
                qsa_tail_raw_keys: vec![Vec::new()],
            };
            Arc::new(Qwen4CachedCheckpoint::from_parts(
                snap,
                CachedStateFormat::Exact,
                None,
            ))
        };

        // Simulate 5 linear turns past 16K (`17_024`, `17_040`, `18_048`, `18_060`, `19_072`),
        // all inside the same 4K recent-branch bucket (`16_384..20_480`):
        // unaligned heads (`17_040`, `18_060`) and the older same-bucket duplicate (`17_024`)
        // must retire while the active head (`19_072`) and the single deepest prior
        // page-aligned turn head (`18_048`) survive with Arc-shared full chunks intact.
        let base_tokens: Vec<u32> = (1u32..=20_000).collect();
        for &(depth, tag) in &[
            (17_024usize, 1.0f32),
            (17_040, 2.0),
            (18_048, 3.0),
            (18_060, 4.0),
            (19_072, 5.0),
        ] {
            assert!(cache.insert(
                base_tokens[..depth].to_vec(),
                make_turn(&base_tokens[..depth], tag)
            ));
        }
        let mut surviving_depths: Vec<usize> =
            cache.entries.iter().map(|e| e.tokens.len()).collect();
        surviving_depths.sort_unstable();
        assert_eq!(
            surviving_depths,
            vec![18_048, 19_072],
            "same-4K-bucket linear turns must retire older/unaligned duplicates and retain only the active head plus 1 recent prior page-aligned anchor"
        );
        // `shared_chunk0` is still shared by `Arc` in the surviving turn head!
        assert!(Arc::ptr_eq(
            &cache.entries.back().unwrap().checkpoint.base.full_chunks[0].1,
            &shared_chunk0
        ));

        // Now add a diverging branch B sharing `19_072` tokens, then extend branch A to
        // `20_000`: because branch B diverges from `19_072`, `19_072` is a live branch
        // point and MUST NOT be retired!
        let mut branch_b = base_tokens[..19_072].to_vec();
        branch_b.extend(90_000u32..90_512);
        assert!(cache.insert(branch_b.clone(), make_turn(&branch_b, 6.0)));
        // `19_072` was retired on the linear extension into branch_b, so re-plant
        // the branch point and insert both siblings to test true branch protection.
        let mut branch_cache = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-branch",
            "layout-branch",
            None,
        )
        .unwrap();
        let anchor: Vec<u32> = (1..=3264).collect();
        let mut fork_a = anchor.clone();
        fork_a.extend(50_000..50_849);
        let mut fork_b = anchor.clone();
        fork_b.extend(60_000..60_849);
        assert!(branch_cache.insert(
            fork_a.clone(),
            Arc::new(FakeSnapshot {
                seq_len: fork_a.len(),
                payload_len: 1024,
                tag: 1,
            })
        ));
        // Reverse-attach branch anchor `3264`, then insert sibling `fork_b`:
        // `3264` has both `fork_a` and `fork_b` diverging from it -> protected!
        assert!(branch_cache.insert(
            anchor.clone(),
            Arc::new(FakeSnapshot {
                seq_len: anchor.len(),
                payload_len: 1024,
                tag: 2,
            })
        ));
        assert!(branch_cache.insert(
            fork_b.clone(),
            Arc::new(FakeSnapshot {
                seq_len: fork_b.len(),
                payload_len: 1024,
                tag: 3,
            })
        ));
        let mut fork_c = anchor.clone();
        fork_c.extend(70_000..70_100);
        let (matched_c, _) = branch_cache
            .match_longest(&fork_c)
            .expect("branched anchor 3264 must survive sibling inserts");
        assert_eq!(matched_c, 3264);
    }

    #[test]
    fn recent_branch_anchors_survive_65k_turn_insert_for_shorter_branch_hit() {
        let page_size = 32usize;
        let im_end = 248_046u32;
        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 256 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_session_bytes: 256 * 1024 * 1024,
            admission_total_bytes: 256 * 1024 * 1024,
            salt: "qwen4-65k-branch".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };

        // Case 1: Sparse / no earlier `<|im_end|>` (`t=4: 65,757 -> t=5: 65,693`,
        // diverging after `61,440`). `61,440` sits inside the trailing 16K window
        // and MUST survive the `65,728` and `65,757` inserts.
        let mut sparse_cache = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-65k-sparse",
            "layout-65k-sparse",
            None,
        )
        .unwrap();
        let turn4_sparse: Vec<u32> = (1u32..=65_757).collect();
        let sparse_depths =
            plan_qwen4_checkpoint_depths(&turn4_sparse, &[im_end], 0, page_size, false, None);
        assert!(
            sparse_depths.contains(&61_440),
            "65K sparse plan must include 61,440 anchor, got {sparse_depths:?}"
        );
        for (idx, &d) in sparse_depths.iter().enumerate() {
            assert!(sparse_cache.insert(
                turn4_sparse[..d].to_vec(),
                Arc::new(FakeSnapshot {
                    seq_len: d,
                    payload_len: 1024,
                    tag: idx as u8,
                })
            ));
        }
        let mut turn5_sparse = turn4_sparse[..63_500].to_vec();
        turn5_sparse.extend(900_000u32..(900_000 + (65_693 - 63_500) as u32));
        assert_eq!(turn5_sparse.len(), 65_693);
        let (matched_sparse, _) = sparse_cache
            .match_longest(&turn5_sparse)
            .expect("shorter 65,693 branch must hit surviving >= 61,440 anchor");
        assert!(
            matched_sparse >= 61_440,
            "expected hit >= 61,440 on shorter 65K branch, got {matched_sparse}"
        );

        // Case 2: Dense `<|im_end|>` every 3,072 tokens: capping must retain both
        // trailing 4K-bucket anchors (including 61,440) AND earlier coarse anchors
        // in 16K..48K, and all recent 4K-bucket anchors must survive `65,757` insert.
        let mut dense_cache = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-65k-dense",
            "layout-65k-dense",
            None,
        )
        .unwrap();
        let mut turn4_dense: Vec<u32> = (1u32..=65_757).collect();
        for pos in (3_071..65_000).step_by(3_072) {
            turn4_dense[pos] = im_end;
        }
        let dense_depths =
            plan_qwen4_checkpoint_depths(&turn4_dense, &[im_end], 0, page_size, false, None);
        assert!(
            dense_depths.iter().any(|&d| (60_000..65_728).contains(&d)),
            "65K dense plan must include a trailing 4K..8K anchor, got {dense_depths:?}"
        );
        assert!(
            dense_depths.iter().any(|&d| (16_384..49_152).contains(&d)),
            "65K dense plan must keep earlier coarse anchor(s) in 16K..48K, got {dense_depths:?}"
        );
        for (idx, &d) in dense_depths.iter().enumerate() {
            assert!(dense_cache.insert(
                turn4_dense[..d].to_vec(),
                Arc::new(FakeSnapshot {
                    seq_len: d,
                    payload_len: 1024,
                    tag: idx as u8,
                })
            ));
        }
        // Branching at 64,800 hits the deepest bucket-15 anchor (`64,512 >= 61,440`),
        // and branching at 63,500 hits bucket-14 (`58,368`) instead of 0!
        let mut turn5_dense_deep = turn4_dense[..64_800].to_vec();
        turn5_dense_deep.extend(950_000u32..(950_000 + (65_693 - 64_800) as u32));
        let (matched_dense_deep, _) = dense_cache
            .match_longest(&turn5_dense_deep)
            .expect("shorter 65,693 dense branch at 64,800 must hit >= 61,440 anchor");
        assert!(
            matched_dense_deep >= 61_440,
            "expected hit >= 61,440 on shorter 65K dense branch at 64,800, got {matched_dense_deep}"
        );
        let mut turn5_dense_mid = turn4_dense[..63_500].to_vec();
        turn5_dense_mid.extend(960_000u32..(960_000 + (65_693 - 63_500) as u32));
        let (matched_dense_mid, _) = dense_cache
            .match_longest(&turn5_dense_mid)
            .expect("shorter 65,693 dense branch at 63,500 must hit bucket-14 anchor");
        assert!(
            matched_dense_mid >= 57_344,
            "expected hit >= 57,344 on shorter 65K dense branch at 63,500, got {matched_dense_mid}"
        );
    }

    #[test]
    fn recent_turn_head_survives_for_compaction_retry_branch() {
        let page_size = 32usize;
        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 256 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_session_bytes: 256 * 1024 * 1024,
            admission_total_bytes: 256 * 1024 * 1024,
            salt: "qwen4-compaction-retry".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut cache = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-retry",
            "layout-retry",
            None,
        )
        .unwrap();

        // Reproduce `05f72f78`:
        // t=1: 44,492 (aligned tail 44,480 + unaligned head 44,492)
        // t=2: 46,166 (aligned 46,144 + unaligned head 46,166)
        // t=3: 48,032 (page-aligned head)
        // t=4: 47,525 (shorter compaction/retry branching after t=1 or t=2)
        let full_chain: Vec<u32> = (1u32..=48_032).collect();
        for &(depth, tag) in &[
            (44_480usize, 1u8),
            (44_492, 2),
            (46_144, 3),
            (46_166, 4),
            (48_032, 5),
        ] {
            assert!(cache.insert(
                full_chain[..depth].to_vec(),
                Arc::new(FakeSnapshot {
                    seq_len: depth,
                    payload_len: 1024,
                    tag,
                })
            ));
        }

        // Retry branching after t=2 (`46,144`) hits `46,144`.
        let mut retry_from_t2 = full_chain[..46_500].to_vec();
        retry_from_t2.extend(700_000u32..(700_000 + (47_525 - 46_500) as u32));
        assert_eq!(retry_from_t2.len(), 47_525);
        let (hit_t2, _) = cache
            .match_longest(&retry_from_t2)
            .expect("retry branch after t=2 must hit surviving 46,144 head");
        assert_eq!(hit_t2, 46_144);

        // Retry branching after t=1 (`44,480`, different 4K bucket 10 vs 11) hits `44,480`.
        let mut retry_from_t1 = full_chain[..45_000].to_vec();
        retry_from_t1.extend(800_000u32..(800_000 + (47_525 - 45_000) as u32));
        let (hit_t1, _) = cache
            .match_longest(&retry_from_t1)
            .expect("retry branch after t=1 must hit surviving 44,480 head");
        assert_eq!(hit_t1, 44_480);

        // Unaligned prior heads (`44,492`, `46,166`) were retired cleanly.
        assert!(cache
            .entries
            .iter()
            .all(|e| e.tokens.len().is_multiple_of(page_size)));

        // Also verify same-4K-bucket compaction retry (`45,088 -> 46,144 -> 48,032`,
        // all in bucket 11): `46,144` survives while older duplicate `45,088` retires.
        let mut same_bucket_cache = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-retry-same-bucket",
            "layout-retry-same-bucket",
            None,
        )
        .unwrap();
        for &(depth, tag) in &[(45_088usize, 1u8), (46_144, 2), (48_032, 3)] {
            assert!(same_bucket_cache.insert(
                full_chain[..depth].to_vec(),
                Arc::new(FakeSnapshot {
                    seq_len: depth,
                    payload_len: 1024,
                    tag,
                })
            ));
        }
        let mut kept: Vec<usize> = same_bucket_cache
            .entries
            .iter()
            .map(|e| e.tokens.len())
            .collect();
        kept.sort_unstable();
        assert_eq!(kept, vec![46_144, 48_032]);
        let (hit_same, _) = same_bucket_cache
            .match_longest(&retry_from_t2)
            .expect("same-bucket 1-turn retry must hit 46,144");
        assert_eq!(hit_same, 46_144);
    }

    #[test]
    fn evict_warn_bytes_protects_branch_heads_evicts_intermediates_first_and_spills_cold() {
        let cold_dir = temp_dir("warn_spill");
        let page_size = 32usize;
        let depth = cache::cold::MIN_RESTORE_TOKENS;
        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 16 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_session_bytes: 16 * 1024 * 1024,
            admission_total_bytes: 16 * 1024 * 1024,
            salt: "qwen4-warn-evict".to_string(),
            cold_dir: Some(cold_dir.clone()),
            cold_disk_quota: Some(32 * 1024 * 1024),
        };
        let mut cache = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-warn",
            "layout-warn",
            None,
        )
        .unwrap();

        // 3 distinct branches (oldest = conv0, newer = conv1, conv2) plus an intermediate
        // ancestor on conv2 (`2048` -> `2080` unaligned? use `2048` -> `2060` so tail anchor kept!).
        let conv0: Vec<u32> = (10_000..(10_000 + depth as u32)).collect();
        let conv1: Vec<u32> = (20_000..(20_000 + depth as u32)).collect();
        let conv2_base: Vec<u32> = (30_000..(30_000 + depth as u32)).collect();
        let mut conv2_head = conv2_base.clone();
        conv2_head.extend_from_slice(&[99, 100, 101, 102]);

        let now = Instant::now();
        let _ = cache.insert_hot_only(
            conv0.clone(),
            Arc::new(FakeSnapshot {
                seq_len: conv0.len(),
                payload_len: 4096,
                tag: 1,
            }),
            now,
        );
        let _ = cache.insert_hot_only(
            conv1.clone(),
            Arc::new(FakeSnapshot {
                seq_len: conv1.len(),
                payload_len: 4096,
                tag: 2,
            }),
            now,
        );
        let _ = cache.insert_hot_only(
            conv2_base.clone(),
            Arc::new(FakeSnapshot {
                seq_len: conv2_base.len(),
                payload_len: 4096,
                tag: 3,
            }),
            now,
        );
        let _ = cache.insert_hot_only(
            conv2_head.clone(),
            Arc::new(FakeSnapshot {
                seq_len: conv2_head.len(),
                payload_len: 4096,
                tag: 4,
            }),
            now,
        );
        assert_eq!(cache.entries.len(), 4);

        // Protect 2 newest branch heads (`conv1`, `conv2_head`). Target `4096` bytes:
        // Pass 1 must evict the non-leaf intermediate (`conv2_base`) BEFORE touching `conv0`!
        let evicted1 = cache.evict_warn_bytes(4096, 2);
        assert_eq!(evicted1.len(), 1);
        assert_eq!(evicted1[0].0, conv2_base);

        // Next `Warn` tick targeting 16 KiB evicts unprotected leaf `conv0`, while
        // STILL protecting `conv1` and `conv2_head` (2 protected branch heads)!
        let evicted2 = cache.evict_warn_bytes(16_384, 2);
        assert_eq!(evicted2.len(), 1);
        assert_eq!(evicted2[0].0, conv0);
        assert_eq!(cache.entries.len(), 2);

        // Flush cold tier by dropping `cache` and verify the evicted `conv0` spilled to Cold Tier!
        drop(cache);
        let mut reopened = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-warn",
            "layout-warn",
            None,
        )
        .unwrap();
        let mut query0 = conv0.clone();
        query0.push(777);
        let (matched0, hit0) = reopened
            .match_longest(&query0)
            .expect("evict_warn_bytes must spill evicted page-aligned leaf to cold tier");
        assert_eq!(matched0, conv0.len());
        assert_eq!(hit0.tag, 1);

        // Critical clears 100%, ignoring branch protection.
        let crit_evicted = reopened.evict_all_for_critical();
        assert_eq!(crit_evicted.len(), 1);
        assert_eq!(reopened.live_bytes, 0);
        assert!(reopened.entries.is_empty());

        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn parallel_qd8_cold_chunk_load_and_streaming_reader_verify_crc_and_reject_corruption() {
        let dir = temp_dir("qd8_parallel_chunks");
        let store = Qwen4ColdChunkStore::open(dir.clone(), 64 * 1024 * 1024).unwrap();
        let protected = HashSet::new();
        assert!(!store.is_dir_dirty());

        // Persist 12 distinct chunks (> QD = 8) to exercise parallel work-stealing across all 8 workers.
        let mut expected = Vec::new();
        for i in 0u64..12 {
            let id = [0xA000 + i, 0xB000 + i];
            let chunk = QsaKvChunk {
                token_count: QWEN4_KV_CHUNK_TOKENS,
                kv_format: metal::kv_pool::KvFormat::Bf16,
                indexer_format: QsaIndexerFormat::Bf16,
                k_layers: vec![vec![(i as u8).wrapping_add(1); 1024]; 2],
                v_layers: vec![vec![(i as u8).wrapping_add(17); 1024]; 2],
                pooled_layers: vec![vec![(i as u8).wrapping_add(33); 256]; 2],
            };
            assert!(store.ensure_persisted(id, &chunk, &protected).unwrap());
            assert!(
                store.is_dir_dirty(),
                "publishing a new chunk must mark directory dirty until synced"
            );
            // Re-persisting an existing chunk is a no-op (`Ok(false)`).
            assert!(!store.ensure_persisted(id, &chunk, &protected).unwrap());
            expected.push((id, chunk));
        }
        store.sync_dir();
        assert!(
            !store.is_dir_dirty(),
            "sync_dir must clear the dirty_dir flag"
        );
        // Re-persisting an already-present chunk must not re-arm dirty_dir.
        assert!(!store
            .ensure_persisted(expected[0].0, &expected[0].1, &protected)
            .unwrap());
        assert!(!store.is_dir_dirty());

        let ids: Vec<[u64; 2]> = expected.iter().map(|(id, _)| *id).collect();
        let (loaded, failed) = store.load_chunks_parallel(&ids);
        assert!(
            failed.is_empty(),
            "QD=8 parallel F_NOCACHE load must succeed: {failed:?}"
        );
        assert_eq!(loaded.len(), expected.len());
        for (id, exp_chunk) in &expected {
            let got = loaded.get(id).expect("missing chunk id");
            assert_eq!(got.as_ref(), exp_chunk);
        }

        // Negative control 1 (T03): CRC mismatch on chunk #5 must invalidate that
        // file, report only that chunk in `failed`, and STILL return all 11 intact
        // chunks without discarding successful preads.
        let bad_id = expected[5].0;
        let bad_path = store.chunk_path(bad_id);
        let mut raw = fs::read(&bad_path).unwrap();
        if let Some(last) = raw.last_mut() {
            *last ^= 0x5A;
        }
        fs::write(&bad_path, raw).unwrap();
        let (partial_loaded, partial_failed) = store.load_chunks_parallel(&ids);
        assert_eq!(partial_failed.len(), 1);
        assert_eq!(partial_failed[0].0, bad_id);
        assert_eq!(partial_loaded.len(), expected.len() - 1);
        assert!(!partial_loaded.contains_key(&bad_id));
        for (id, exp_chunk) in &expected {
            if *id == bad_id {
                continue;
            }
            let got = partial_loaded
                .get(id)
                .expect("intact chunk must be preserved in partial parallel load");
            assert_eq!(got.as_ref(), exp_chunk);
        }
        assert!(!bad_path.exists(), "corrupt chunk must be invalidated");

        // Verify `flush_pending_dir_sync` flushes newly written chunk and clears dirty flag.
        let extra_id = [0xC000, 0xD000];
        assert!(store
            .ensure_persisted(extra_id, &expected[0].1, &protected)
            .unwrap());
        assert!(store.is_dir_dirty());
        store.flush_pending_dir_sync();
        assert!(!store.is_dir_dirty());

        // Negative control 2: trailing garbage byte rejected by streaming reader.
        let mut payload = expected[0].1.to_bytes();
        payload.push(0xFF);
        assert!(read_qsa_kv_chunk_from_reader(payload.as_slice(), payload.len() as u64).is_err());

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_manifest_external_chunk_ids_matches_from_manifest_bytes() {
        let make_chunk = |seed: u8| {
            Arc::new(QsaKvChunk {
                token_count: QWEN4_KV_CHUNK_TOKENS,
                kv_format: metal::kv_pool::KvFormat::Bf16,
                indexer_format: QsaIndexerFormat::Bf16,
                k_layers: vec![vec![seed; 64]; 2],
                v_layers: vec![vec![seed.wrapping_add(1); 64]; 2],
                pooled_layers: vec![vec![seed.wrapping_add(2); 32]; 2],
            })
        };
        let chunk_ids = [
            [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64],
            [0xAAAA_BBBB_CCCC_DDDDu64, 0x0102_0304_0506_0708u64],
            [0xDEAD_BEEF_CAFE_BABEu64, 0xFEDC_BA98_7654_3210u64],
        ];
        let full_chunks: Vec<([u64; 2], Arc<QsaKvChunk>)> = chunk_ids
            .iter()
            .enumerate()
            .map(|(idx, &id)| (id, make_chunk((idx as u8) + 10)))
            .collect();
        let ple_state = qwen4::ple::PleState::new(3, 4, 8, 248_046).unwrap();
        let snap = Qwen4ChunkedSnapshot {
            seq_len: 5,
            kv_format: metal::kv_pool::KvFormat::Bf16,
            indexer_format: QsaIndexerFormat::Bf16,
            num_layers: 4,
            compress_ratio: 4,
            positions: vec![[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]],
            gdn_layers: vec![
                GdnSnapshotEntry {
                    layer_idx: 0,
                    conv_state: vec![1.0, 2.0, 3.0],
                    recurrent_state: vec![4.0, 5.0],
                },
                GdnSnapshotEntry {
                    layer_idx: 2,
                    conv_state: vec![6.0],
                    recurrent_state: vec![7.0, 8.0, 9.0, 10.0],
                },
            ],
            ple_layers: vec![qwen4::model::PleSnapshotEntry {
                layer_idx: 1,
                state: ple_state,
            }],
            full_chunks: full_chunks.clone(),
            tail_chunk: Some((*make_chunk(99)).clone()),
            qsa_tail_raw_keys: vec![vec![0.5, -0.5], vec![1.5, -1.5]],
        };

        let mut manifest_bytes = Vec::with_capacity(snap.manifest_encoded_byte_len());
        snap.write_manifest_to(&mut |slice| manifest_bytes.extend_from_slice(slice));

        let scanned = scan_manifest_external_chunk_ids(&manifest_bytes)
            .expect("Q4CK v2 manifest must scan cleanly");
        let chunk_map: HashMap<[u64; 2], Arc<QsaKvChunk>> = full_chunks.into_iter().collect();
        let mut resolved = Vec::new();
        let restored = Qwen4ChunkedSnapshot::from_manifest_bytes(&manifest_bytes, |id| {
            resolved.push(id);
            chunk_map.get(&id).cloned().ok_or_else(|| {
                Qwen4ModelError::InvalidSnapshot(format!("missing chunk {id:016x?}"))
            })
        })
        .expect("from_manifest_bytes must decode Q4CK v2 manifest");

        assert_eq!(scanned, resolved);
        assert_eq!(scanned, chunk_ids.to_vec());
        assert_eq!(restored, snap);

        // Negative controls: inline Q4CK v1 bytes and truncated manifests return None.
        let inline_v1 = snap.to_bytes();
        assert!(scan_manifest_external_chunk_ids(&inline_v1).is_none());
        assert!(
            scan_manifest_external_chunk_ids(&manifest_bytes[..Q4CK_HEADER_BYTES - 1]).is_none()
        );
    }

    #[test]
    fn insert_hot_only_and_evict_warn_bytes_preserve_branches_and_leaves() {
        let page_size = 32usize;
        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 64 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_session_bytes: 64 * 1024 * 1024,
            admission_total_bytes: 64 * 1024 * 1024,
            salt: "qwen4-t04-t05".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut cache = Qwen4PrefixCache::<FakeSnapshot>::open(
            &cfg,
            "qwen4_moe/2",
            "weights-t04-t05",
            "layout-t04-t05",
            None,
        )
        .unwrap();

        // T04: shared ancestor chain with one diverging branch at depth 320
        // (same 4K bucket as 640 and 960). Extending main chain to 1,280 must
        // keep branched ancestor 320 while retiring unbranched same-bucket
        // non-aligned intermediate 500.
        let main_chain: Vec<u32> = (1u32..=1_280).collect();
        let mut alt_branch = main_chain[..320].to_vec();
        alt_branch.extend(90_000u32..90_400);
        let now = Instant::now();
        for &(depth, tag) in &[(320usize, 1u8), (500, 2), (640, 3)] {
            cache.insert_hot_only(
                main_chain[..depth].to_vec(),
                Arc::new(FakeSnapshot {
                    seq_len: depth,
                    payload_len: 1024,
                    tag,
                }),
                now,
            );
        }
        cache.insert_hot_only(
            alt_branch.clone(),
            Arc::new(FakeSnapshot {
                seq_len: alt_branch.len(),
                payload_len: 1024,
                tag: 4,
            }),
            now,
        );
        cache.insert_hot_only(
            main_chain.clone(),
            Arc::new(FakeSnapshot {
                seq_len: main_chain.len(),
                payload_len: 1024,
                tag: 5,
            }),
            now,
        );
        assert!(
            cache.entries.iter().any(|e| e.tokens == main_chain[..320]),
            "branched ancestor at depth 320 must be protected by max_branch_lcp"
        );
        assert!(
            !cache.entries.iter().any(|e| e.tokens.len() == 500),
            "unbranched non-aligned intermediate at depth 500 must be retired"
        );

        // T05: verify sorted leaf classification evicts all non-leaf ancestors
        // (320, 640) before touching either branch leaf (`alt_branch`, `main_chain`).
        let evicted = cache.evict_warn_bytes(2048, 2);
        let evicted_lens: HashSet<usize> = evicted.iter().map(|(t, _)| t.len()).collect();
        assert!(
            evicted_lens.contains(&320) || evicted_lens.contains(&640),
            "non-leaf ancestors must be evicted before branch leaves: {evicted_lens:?}"
        );
        assert!(
            cache.entries.iter().any(|e| e.tokens == alt_branch),
            "protected branch leaf alt_branch must survive warn eviction"
        );
        assert!(
            cache.entries.iter().any(|e| e.tokens == main_chain),
            "protected branch leaf main_chain must survive warn eviction"
        );
    }

    #[test]
    fn prefix_scoped_ckpt_worker_gate_waits_only_for_matching_overlap_beyond_hot_cache() {
        let gate = Arc::new(Qwen4CkptInFlightGate::new());
        let page_size = 32usize;
        let conv_a_ckpt: Vec<u32> = (1..=256).collect();
        let job_id = gate.register(Arc::new(conv_a_ckpt.clone()));

        // 1. Unrelated conversation B must return immediately (zero blocking).
        let conv_b: Vec<u32> = (50_000..=50_300).collect();
        let t0 = Instant::now();
        gate.wait_for_matching_prefix(&conv_b, page_size, 0);
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "unrelated conversation must not block on conv_a in-flight checkpoint"
        );

        // 2. Same conversation A where hot cache already covers `256` (no `>= page_size` gain)
        //    must also return immediately without waiting.
        let mut conv_a_next = conv_a_ckpt.clone();
        conv_a_next.extend(1000..1064);
        let t1 = Instant::now();
        gate.wait_for_matching_prefix(&conv_a_next, page_size, 256);
        assert!(
            t1.elapsed() < Duration::from_millis(50),
            "shallower-or-equal in-flight checkpoint must not block admission"
        );

        // 3. Same conversation A with `current_hot_depth = 128` (`256 >= 128 + 32`) MUST block
        //    until `job_id` finishes!
        let gate_clone = Arc::clone(&gate);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(35));
            gate_clone.finish(job_id);
        });
        let t2 = Instant::now();
        gate.wait_for_matching_prefix(&conv_a_next, page_size, 128);
        assert!(
            t2.elapsed() >= Duration::from_millis(25),
            "matching in-flight checkpoint with >= page_size gain must block until complete"
        );
        releaser.join().unwrap();

        // 4. Stalled in-flight checkpoint must return after the bounded timeout
        //    instead of deadlocking callers forever.
        let stalled_id = gate.register(Arc::new(conv_a_ckpt));
        let t3 = Instant::now();
        let completed = gate.wait_for_matching_prefix_with_timeout(
            &conv_a_next,
            page_size,
            128,
            Duration::from_millis(40),
        );
        assert!(!completed, "stalled checkpoint wait must report timeout");
        assert!(
            t3.elapsed() >= Duration::from_millis(30) && t3.elapsed() < Duration::from_secs(1),
            "bounded timeout wait elapsed {:?}",
            t3.elapsed()
        );
        gate.finish(stalled_id);
    }

    #[test]
    fn radix_lcp_anchor_and_leader_follower_planning_coalesce_multiturn_80_burst() {
        let page_size = 32usize;
        let im_end = 248_046u32;
        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 16 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_session_bytes: 16 * 1024 * 1024,
            admission_total_bytes: 16 * 1024 * 1024,
            salt: "qwen4-radix-lcp".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cache_mtx = Mutex::new(
            Qwen4PrefixCache::<FakeSnapshot>::open(
                &cfg,
                "qwen4_moe/2",
                "weights-lcp",
                "layout-lcp",
                None,
            )
            .unwrap(),
        );

        // Prime `turn1` (4,113 tokens -> checkpoints `[2048, 4096, 4113]`).
        let mut turn1: Vec<u32> = (1..=4_104).collect();
        turn1.push(im_end);
        turn1.extend_from_slice(&[9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008]);
        assert_eq!(turn1.len(), 4_113);
        let depths1 = plan_qwen4_checkpoint_depths(&turn1, &[im_end], 0, page_size, false, None);
        assert_eq!(depths1, vec![2_048, 4_096, 4_113]);
        {
            let mut cache = cache_mtx.lock().unwrap();
            for &d in &depths1 {
                assert!(cache.insert(
                    turn1[..d].to_vec(),
                    Arc::new(FakeSnapshot {
                        seq_len: d,
                        payload_len: 1024,
                        tag: 1,
                    })
                ));
            }
        }

        // 8 concurrent `turn2` branches sharing 80% (`3,290` tokens) of `turn1`:
        // `match_longest_unlocked` hits `2,048` AND discovers `lcp_anchor = Some(3,264)`!
        let mut turn2_branch0 = turn1[..3_290].to_vec();
        turn2_branch0.extend(50_000u32..(50_000 + (4_113 - 3_290) as u32));
        let matched0 = match_longest_unlocked(&cache_mtx, &turn2_branch0);
        assert_eq!(matched0.hit.as_ref().map(|(d, _)| *d), Some(2_048));
        assert_eq!(matched0.lcp_anchor, Some(3_264));

        let leader_depths = plan_qwen4_checkpoint_depths(
            &turn2_branch0,
            &[im_end],
            2_048,
            page_size,
            false,
            matched0.lcp_anchor,
        );
        assert_eq!(leader_depths, vec![3_264, 4_113]);

        // Leader materializes `3,264` into `prefix_cache`.
        {
            let mut cache = cache_mtx.lock().unwrap();
            assert!(cache.insert(
                turn2_branch0[..3_264].to_vec(),
                Arc::new(FakeSnapshot {
                    seq_len: 3_264,
                    payload_len: 1024,
                    tag: 2,
                })
            ));
        }

        // Followers 1..7 now match `3,264` directly (`rem = 849`, `lcp_anchor = None`,
        // `checkpoint_depths = [4,113]`) and batch `2 x 849 = 1,698 <= 2,048` rows/pass!
        let mut turn2_branch1 = turn1[..3_290].to_vec();
        turn2_branch1.extend(60_000u32..(60_000 + (4_113 - 3_290) as u32));
        let matched1 = match_longest_unlocked(&cache_mtx, &turn2_branch1);
        assert_eq!(matched1.hit.as_ref().map(|(d, _)| *d), Some(3_264));
        assert_eq!(matched1.lcp_anchor, None);
        let follower_depths = plan_qwen4_checkpoint_depths(
            &turn2_branch1,
            &[im_end],
            3_264,
            page_size,
            false,
            matched1.lcp_anchor,
        );
        assert_eq!(follower_depths, vec![4_113]);
        assert_eq!(turn2_branch1.len() - 3_264, 849);
    }

    #[test]
    fn query_lookup_index_extends_periodic_repetitions_without_altering_non_periodic() {
        // Period-1 constant run (`7, 7, 7, ...`) extends to full cap = 15.
        let p1 = vec![7u32; 12];
        let idx1 = LookupIndex::from_tokens(&p1);
        let m1 = Qwen4Speculator::query_lookup_index(&idx1, 7, 15).expect("period-1 match");
        assert_eq!(m1.proposals, vec![7u32; 15]);

        // Period-2 alternating run (`.3.3.3...`) extends to full cap = 15, both when
        // anchor is already the tail and via `with_anchor`.
        let p2: Vec<u32> = (0..14).map(|i| if i % 2 == 0 { 11 } else { 22 }).collect();
        let idx2 = LookupIndex::from_tokens(&p2);
        let m2 = Qwen4Speculator::query_lookup_index(&idx2, 22, 15).expect("period-2 match");
        let exp2: Vec<u32> = (0..15).map(|i| if i % 2 == 0 { 11 } else { 22 }).collect();
        assert_eq!(m2.proposals, exp2);

        let idx2_anchor = LookupIndex::from_tokens(&p2[..p2.len() - 1]);
        let m2a = Qwen4Speculator::query_lookup_index(&idx2_anchor, 22, 15)
            .expect("period-2 anchor match");
        assert_eq!(m2a.proposals, exp2);

        // Non-periodic recent repeat (`match_tokens = 4 < period = 6`) must NOT wrap.
        let non_per = vec![10, 20, 30, 40, 99, 98, 10, 20, 30, 40];
        let idx_np = LookupIndex::from_tokens(&non_per);
        let m_np = Qwen4Speculator::query_lookup_index(&idx_np, 40, 15).expect("non-periodic");
        assert_eq!(m_np.match_tokens, 4);
        assert_eq!(m_np.proposals, vec![99, 98, 10, 20, 30, 40]);
    }

    #[test]
    fn text_streamer_handles_stop_strings_and_multibyte_utf8() {
        let mut streamer = Qwen4TextStreamer::new(vec!["STOP!".to_string()]);
        // Split a 3-byte UTF-8 char '中' (E4 B8 AD) + partial stop string across pushes.
        match streamer.push_bytes(&[0xE4, 0xB8]) {
            StreamPushOutcome::Continue(None) => {}
            _ => panic!("incomplete UTF-8 must be buffered"),
        }
        match streamer.push_bytes(&[0xAD, b' ', b'S', b'T']) {
            StreamPushOutcome::Continue(Some(s)) => assert_eq!(s, "中 "),
            _ => panic!("expected UTF-8 prefix while holding stop prefix"),
        }
        match streamer.push_bytes(b"OP! trailing") {
            StreamPushOutcome::Stopped { emit, matched } => {
                assert_eq!(emit, None);
                assert_eq!(matched, "STOP!");
            }
            _ => panic!("expected stop match"),
        }
    }

    #[test]
    fn qwen4_1sync_greedy_calibration_labels_respect_sibling_cap_lookup_exclusion_and_refit() {
        let slots = 2usize;
        let top_k = 4usize;
        let ids: Vec<u32> = vec![
            10, 11, 12, 13, // slot 0
            20, 21, 22, 23, // slot 1
        ];
        let unary: Vec<f32> = vec![
            2.0, 1.0, 0.0, -1.0, // slot 0
            2.2, 0.8, 0.0, -1.0, // slot 1
        ];
        let pairs = vec![0.0f32; slots * top_k * top_k];
        let ids_raw: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let unary_raw: Vec<u8> = unary.iter().flat_map(|v| v.to_le_bytes()).collect();
        let pairs_raw: Vec<u8> = pairs.iter().flat_map(|v| v.to_le_bytes()).collect();

        // Root 0 has 2 neural children (10, 11) + 1 pure lookup child (99);
        // child 1 (tok 10) has 1 neural child (20). Target accepts 10, rejects 20 (emits 21).
        let tree = DraftTree {
            tokens: vec![5, 10, 20, 11, 99],
            parent: vec![-1, 0, 1, 0, 0],
            depths: vec![0, 1, 2, 1, 1],
            children: vec![vec![1, 3, 4], vec![2], vec![], vec![], vec![]],
        };
        let accepted_rows = vec![0usize, 1];
        let emitted = vec![10u32, 21];
        let lookup_props = [99u32, 20];
        let lookup_rates = [[0.50f32; 4]; 6];
        let cal = dflash2::AcceptanceCalibration::default();

        let mut labels = Vec::new();
        Qwen4Speculator::collect_1sync_greedy_calibration_labels(
            &tree,
            &accepted_rows,
            &emitted,
            &ids_raw,
            &unary_raw,
            &pairs_raw,
            0,
            0,
            0,
            slots,
            top_k,
            None,
            dflash2::SelectorSoftcapMode::BeforeCorrection,
            cal,
            None,
            Some(&lookup_props),
            Some(lookup_rates),
            &mut labels,
        );
        // Pure lookup child 99 is excluded; slot-0 neural siblings 10 (accepted) & 11 (rejected)
        // plus slot-1 child 20 (rejected) emit 3 neural labels, with slot-0 cap reduced by 0.50.
        assert_eq!(labels.len(), 3, "expected 3 neural labels, got {labels:?}");
        assert_eq!(labels[0].position, 0);
        assert!(labels[0].accepted);
        assert!(
            (labels[0].cap - 0.50).abs() < 1e-5,
            "pure lookup child must reduce neural sibling cap to 0.50, got {}",
            labels[0].cap
        );
        assert_eq!(labels[1].position, 0);
        assert!(!labels[1].accepted);
        assert!(labels[1].cap < labels[0].cap);
        assert_eq!(labels[2].position, 1);
        assert!(!labels[2].accepted);

        // Observing repeated greedy rejections through `observe_cycle_for(false, ...)`
        // must refit the greedy lane away from the prior without mutating the sampled lane.
        let mut tracker = CalibrationTracker::new();
        let greedy_before = tracker.calibration_for(false);
        let sampled_before = tracker.calibration_for(true);
        let rejected_emitted = vec![999u32];
        let rejected_rows = vec![0usize];
        let mut rej_labels = Vec::new();
        Qwen4Speculator::collect_1sync_greedy_calibration_labels(
            &tree,
            &rejected_rows,
            &rejected_emitted,
            &ids_raw,
            &unary_raw,
            &pairs_raw,
            0,
            0,
            0,
            slots,
            top_k,
            None,
            dflash2::SelectorSoftcapMode::BeforeCorrection,
            greedy_before,
            None,
            None,
            None,
            &mut rej_labels,
        );
        assert!(!rej_labels.is_empty());
        for _ in 0..16 {
            tracker.observe_cycle_for(false, &rej_labels);
        }
        assert!(
            tracker.calibration_for(false).estimate(0.75, 0) < greedy_before.estimate(0.75, 0),
            "greedy calibration must decrease after repeated greedy rejections"
        );
        assert_eq!(
            tracker.calibration_for(true),
            sampled_before,
            "greedy observations must never mutate sampled calibration"
        );
    }

    // -----------------------------------------------------------------------
    // End-to-end Metal GPU integration tests (synthetic 2-layer Qwen4 model)
    // -----------------------------------------------------------------------
    #[cfg(feature = "device-tests")]
    mod gpu_integration {
        use super::*;
        use crate::{Engine, EngineConfig, StreamEvent};
        use metal::kv_pool::KvFormat;
        use metal::nn::ActivationFormat;
        use qwen4::weights::f32_to_bf16_rne;

        struct TensorBuilder {
            entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
        }

        impl TensorBuilder {
            fn new() -> Self {
                Self {
                    entries: Vec::new(),
                }
            }

            fn bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
                let mut bytes = Vec::with_capacity(vals.len() * 2);
                for &v in vals {
                    bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
                }
                self.entries.push((name.into(), "BF16", shape, bytes));
            }

            fn f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
                let mut bytes = Vec::with_capacity(vals.len() * 4);
                for &v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                self.entries.push((name.into(), "F32", shape, bytes));
            }

            fn q4g64(&mut self, prefix: &str, rows: usize, cols: usize, vals: &[f32]) {
                assert_eq!(cols % 64, 0);
                let groups = cols / 64;
                let words_per_row = cols / 8;
                let mut weight_bytes = Vec::with_capacity(rows * words_per_row * 4);
                let mut scale_bytes = Vec::with_capacity(rows * groups * 2);
                let mut bias_bytes = Vec::with_capacity(rows * groups * 2);
                for r in 0..rows {
                    for g in 0..groups {
                        let slice = &vals[r * cols + g * 64..r * cols + (g + 1) * 64];
                        let min_v = slice.iter().copied().fold(f32::INFINITY, f32::min);
                        let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let scale = if (max_v - min_v).abs() < 1e-12 {
                            1.0 / 15.0
                        } else {
                            (max_v - min_v) / 15.0
                        };
                        let sb = f32_to_bf16_rne(scale);
                        let bb = f32_to_bf16_rne(min_v);
                        scale_bytes.extend_from_slice(&sb.to_le_bytes());
                        bias_bytes.extend_from_slice(&bb.to_le_bytes());
                        let s_eff = f32::from_bits(u32::from(sb) << 16);
                        let b_eff = f32::from_bits(u32::from(bb) << 16);
                        for w in 0..8 {
                            let mut word = 0u32;
                            for k in 0..8 {
                                let v = slice[w * 8 + k];
                                let q = (((v - b_eff) / s_eff).round()).clamp(0.0, 15.0) as u32;
                                word |= (q & 0xF) << (k * 4);
                            }
                            weight_bytes.extend_from_slice(&word.to_le_bytes());
                        }
                    }
                }
                self.entries.push((
                    format!("{prefix}.weight"),
                    "U32",
                    vec![rows, words_per_row],
                    weight_bytes,
                ));
                self.entries.push((
                    format!("{prefix}.scales"),
                    "BF16",
                    vec![rows, groups],
                    scale_bytes,
                ));
                self.entries.push((
                    format!("{prefix}.biases"),
                    "BF16",
                    vec![rows, groups],
                    bias_bytes,
                ));
            }

            fn write(self, path: &Path) {
                let mut header = serde_json::Map::new();
                let mut payload = Vec::new();
                for (name, dtype, shape, bytes) in self.entries {
                    while !payload.len().is_multiple_of(16) {
                        payload.push(0);
                    }
                    let start = payload.len();
                    payload.extend_from_slice(&bytes);
                    let end = payload.len();
                    header.insert(
                        name,
                        json!({
                            "dtype": dtype,
                            "shape": shape,
                            "data_offsets": [start, end],
                        }),
                    );
                }
                let mut header_bytes = serde_json::to_vec(&JsonValue::Object(header)).unwrap();
                while !(8 + header_bytes.len()).is_multiple_of(64) {
                    header_bytes.push(b' ');
                }
                let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
                file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
                file_bytes.extend_from_slice(&header_bytes);
                file_bytes.extend_from_slice(&payload);
                std::fs::write(path, file_bytes).unwrap();
            }
        }

        fn det_vals(len: usize, seed: u64, scale: f32) -> Vec<f32> {
            let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
            (0..len)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let bits = ((state >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0) - 1.0;
                    bits * scale
                })
                .collect()
        }

        /// Build a tiny valid 2-layer synthetic `qwen4_moe` checkpoint
        /// (`1 GDN + 1 QSA`, Layer 1 PLE, `hidden_size = 64`, `vocab_size = 64`,
        /// `hc_count = 4`, `num_experts = 4`, `top_k = 2`) with a byte-level
        /// `tokenizer.json` carrying `<|im_start|>`, `<|im_end|>`, `<think>`,
        /// `</think>`, and `<|endoftext|>`.
        fn build_synthetic_qwen4_checkpoint(tag: &str) -> PathBuf {
            build_synthetic_qwen4_checkpoint_with_hidden(tag, 64)
        }

        fn build_synthetic_qwen4_checkpoint_with_hidden(tag: &str, h: usize) -> PathBuf {
            build_synthetic_qwen4_checkpoint_ex(tag, h, false)
        }

        fn build_synthetic_qwen4_checkpoint_ex(tag: &str, h: usize, ple_q4g64: bool) -> PathBuf {
            let dir = temp_dir(tag);
            let hc_count = 4usize;
            let hc_hidden = hc_count * h;
            let hc_lowrank = 16usize;
            let vocab = 128usize;
            let num_experts = 4usize;
            let moe_inter = (h / 2).max(32);
            let shared_inter = (h / 2).max(32);
            let ple_dim = if ple_q4g64 { 128usize } else { 16usize };
            let ple_kernel = 3usize;
            let ple_vocab = 64usize;
            let gdn_kh = 2usize;
            let gdn_vh = 2usize;
            let gdn_kd = 32usize;
            let gdn_vd = 32usize;
            let gdn_conv_k = 4usize;
            let qsa_hd = 32usize;
            let qsa_qh = (h / qsa_hd).max(2);
            let qsa_kvh = 1usize;
            let idx_heads = 2usize;
            let idx_hd = 16usize;

            let num_layers = if ple_q4g64 { 3usize } else { 2usize };
            let mut text_cfg = serde_json::Map::new();
            text_cfg.insert("model_type".into(), json!("qwen4_moe_text"));
            text_cfg.insert("hidden_size".into(), json!(h));
            text_cfg.insert("num_hidden_layers".into(), json!(num_layers));
            text_cfg.insert("num_attention_heads".into(), json!(qsa_qh));
            text_cfg.insert("num_key_value_heads".into(), json!(qsa_kvh));
            text_cfg.insert("head_dim".into(), json!(qsa_hd));
            text_cfg.insert("vocab_size".into(), json!(vocab));
            text_cfg.insert("max_position_embeddings".into(), json!(4096));
            text_cfg.insert("rms_norm_eps".into(), json!(1e-6));
            text_cfg.insert("full_attention_interval".into(), json!(num_layers));
            text_cfg.insert(
                "layer_types".into(),
                if ple_q4g64 {
                    json!(["linear_attention", "linear_attention", "full_attention"])
                } else {
                    json!(["linear_attention", "full_attention"])
                },
            );
            text_cfg.insert("linear_num_key_heads".into(), json!(gdn_kh));
            text_cfg.insert("linear_num_value_heads".into(), json!(gdn_vh));
            text_cfg.insert("linear_key_head_dim".into(), json!(gdn_kd));
            text_cfg.insert("linear_value_head_dim".into(), json!(gdn_vd));
            text_cfg.insert("linear_conv_kernel_dim".into(), json!(gdn_conv_k));
            text_cfg.insert("indexer_num_heads".into(), json!(idx_heads));
            text_cfg.insert("indexer_kv_heads".into(), json!(1));
            text_cfg.insert("indexer_head_dim".into(), json!(idx_hd));
            text_cfg.insert("indexer_budget".into(), json!(16));
            text_cfg.insert("indexer_compress_ratio".into(), json!(4));
            text_cfg.insert("num_experts".into(), json!(num_experts));
            text_cfg.insert("num_experts_per_tok".into(), json!(2));
            text_cfg.insert("moe_intermediate_size".into(), json!(moe_inter));
            text_cfg.insert(
                "shared_expert_intermediate_size".into(),
                json!(shared_inter),
            );
            text_cfg.insert("norm_topk_prob".into(), json!(true));
            text_cfg.insert("hc_count".into(), json!(hc_count));
            text_cfg.insert("hc_lowrank".into(), json!(hc_lowrank));
            text_cfg.insert(
                "ple_layer_ids".into(),
                if ple_q4g64 { json!([2]) } else { json!([1]) },
            );
            text_cfg.insert("ple_embed_dim".into(), json!(ple_dim));
            text_cfg.insert("ple_conv_kernel_size".into(), json!(ple_kernel));
            text_cfg.insert("ngram_size".into(), json!(2));
            text_cfg.insert("heads_per_ngram".into(), json!(1));
            text_cfg.insert("ngram_vocab_size_base".into(), json!(ple_vocab));
            text_cfg.insert("make_ngram_vocab_size_divisible_by".into(), json!(16));
            text_cfg.insert("split_ngram_parts".into(), json!(1));
            text_cfg.insert("seed".into(), json!(42));
            text_cfg.insert("output_gate_type".into(), json!("sigmoid"));
            text_cfg.insert("hidden_act".into(), json!("silu"));
            text_cfg.insert("tie_word_embeddings".into(), json!(false));
            text_cfg.insert("attention_bias".into(), json!(false));
            text_cfg.insert("eos_token_id".into(), json!([120, 121]));
            text_cfg.insert(
                "rope_parameters".into(),
                json!({
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [4, 2, 2],
                    "mrope_interleaved": true
                }),
            );
            let config = json!({
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "eos_token_id": [120, 121],
                "text_config": JsonValue::Object(text_cfg),
            });
            std::fs::write(
                dir.join("config.json"),
                serde_json::to_string_pretty(&config).unwrap(),
            )
            .unwrap();
            let parsed_cfg = Qwen4Config::from_dir(&dir).unwrap();
            let ple_layer_idx = if ple_q4g64 { 1 } else { 0 };
            let ple_hash_spec =
                qwen4::ple::PleHashSpec::from_config(&parsed_cfg.text, ple_layer_idx).unwrap();

            // Complete ASCII BPE tokenizer.json (all printable ASCII 0x20..=0x7E + '\n' + '\t' + specials).
            let mut vocab_map = serde_json::Map::new();
            for b in 0x20u8..=0x7Eu8 {
                let id = (b - 0x20) as usize; // 0..95
                let tok = if b == b' ' {
                    "\u{0120}".to_string()
                } else {
                    (b as char).to_string()
                };
                vocab_map.insert(tok, json!(id));
            }
            vocab_map.insert("\u{010A}".to_string(), json!(95)); // '\n'
            vocab_map.insert("\u{0109}".to_string(), json!(96)); // '\t'
            vocab_map.insert("<|endoftext|>".to_string(), json!(120));
            vocab_map.insert("<|im_end|>".to_string(), json!(121));
            vocab_map.insert("<|im_start|>".to_string(), json!(122));
            vocab_map.insert("<think>".to_string(), json!(123));
            vocab_map.insert("</think>".to_string(), json!(124));

            let tokenizer_json = json!({
                "version": "1.0",
                "added_tokens": [
                    {"id": 120, "content": "<|endoftext|>", "special": true},
                    {"id": 121, "content": "<|im_end|>", "special": true},
                    {"id": 122, "content": "<|im_start|>", "special": true},
                    {"id": 123, "content": "<think>", "special": true},
                    {"id": 124, "content": "</think>", "special": true},
                ],
                "model": {
                    "type": "BPE",
                    "vocab": vocab_map,
                    "merges": []
                }
            });
            std::fs::write(
                dir.join("tokenizer.json"),
                serde_json::to_string(&tokenizer_json).unwrap(),
            )
            .unwrap();

            let mut tb = TensorBuilder::new();
            let p = "model.language_model";
            tb.bf16(
                format!("{p}.embed_tokens.weight"),
                vec![vocab, h],
                &det_vals(vocab * h, 1, 0.05),
            );
            tb.bf16(
                "lm_head.weight",
                vec![vocab, h],
                &det_vals(vocab * h, 2, 0.05),
            );
            // Final HC mixer (MixOnly)
            tb.bf16(
                format!("{p}.hyper_connection_mixer.hc_norm.weight"),
                vec![hc_hidden],
                &vec![0.0f32; hc_hidden],
            );
            tb.bf16(
                format!("{p}.hyper_connection_mixer.input_mix_weight_down.weight"),
                vec![hc_lowrank, hc_hidden],
                &det_vals(hc_lowrank * hc_hidden, 3, 0.04),
            );
            tb.bf16(
                format!("{p}.hyper_connection_mixer.input_mix_weight_up.weight"),
                vec![hc_hidden, hc_lowrank],
                &det_vals(hc_hidden * hc_lowrank, 4, 0.04),
            );

            for layer_idx in 0..num_layers {
                let lp = format!("{p}.layers.{layer_idx}");
                // Attention HC + MLP HC
                for (slot, salt) in [
                    ("attn_hyper_connection", 10u64 + layer_idx as u64 * 100),
                    ("mlp_hyper_connection", 20u64 + layer_idx as u64 * 100),
                ] {
                    tb.bf16(
                        format!("{lp}.{slot}.hc_norm.weight"),
                        vec![hc_hidden],
                        &vec![0.0f32; hc_hidden],
                    );
                    tb.bf16(
                        format!("{lp}.{slot}.input_mix_weight_down.weight"),
                        vec![hc_lowrank, hc_hidden],
                        &det_vals(hc_lowrank * hc_hidden, salt + 1, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.{slot}.input_mix_weight_up.weight"),
                        vec![hc_hidden, hc_lowrank],
                        &det_vals(hc_hidden * hc_lowrank, salt + 2, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.{slot}.block_inject_weight.weight"),
                        vec![hc_count, hc_hidden],
                        &det_vals(hc_count * hc_hidden, salt + 3, 0.04),
                    );
                }

                tb.bf16(
                    format!("{lp}.input_layernorm.weight"),
                    vec![h],
                    &vec![0.0f32; h],
                );
                tb.bf16(
                    format!("{lp}.post_attention_layernorm.weight"),
                    vec![h],
                    &vec![0.0f32; h],
                );

                if layer_idx + 1 < num_layers {
                    // GDN linear attention
                    let qkv_dim = gdn_kh * gdn_kd * 2 + gdn_vh * gdn_vd;
                    let val_dim = gdn_vh * gdn_vd;
                    tb.bf16(
                        format!("{lp}.linear_attn.in_proj_qkv.weight"),
                        vec![qkv_dim, h],
                        &det_vals(qkv_dim * h, 100, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.linear_attn.in_proj_z.weight"),
                        vec![val_dim, h],
                        &det_vals(val_dim * h, 101, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.linear_attn.in_proj_b.weight"),
                        vec![gdn_vh, h],
                        &det_vals(gdn_vh * h, 102, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.linear_attn.in_proj_a.weight"),
                        vec![gdn_vh, h],
                        &det_vals(gdn_vh * h, 103, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.linear_attn.conv1d.weight"),
                        vec![qkv_dim, 1, gdn_conv_k],
                        &det_vals(qkv_dim * gdn_conv_k, 104, 0.04),
                    );
                    tb.f32(
                        format!("{lp}.linear_attn.A_log"),
                        vec![gdn_vh],
                        &vec![-1.0f32; gdn_vh],
                    );
                    tb.f32(
                        format!("{lp}.linear_attn.dt_bias"),
                        vec![gdn_vh],
                        &vec![0.1f32; gdn_vh],
                    );
                    tb.f32(
                        format!("{lp}.linear_attn.norm.weight"),
                        vec![gdn_vd],
                        &vec![1.0f32; gdn_vd],
                    );
                    tb.bf16(
                        format!("{lp}.linear_attn.out_proj.weight"),
                        vec![h, val_dim],
                        &det_vals(h * val_dim, 105, 0.04),
                    );
                } else {
                    // Layer 1: QSA
                    let q_dim = qsa_qh * qsa_hd;
                    let kv_dim = qsa_kvh * qsa_hd;
                    tb.bf16(
                        format!("{lp}.self_attn.q_proj.weight"),
                        vec![q_dim * 2, h],
                        &det_vals(q_dim * 2 * h, 200, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.self_attn.k_proj.weight"),
                        vec![kv_dim, h],
                        &det_vals(kv_dim * h, 201, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.self_attn.v_proj.weight"),
                        vec![kv_dim, h],
                        &det_vals(kv_dim * h, 202, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.self_attn.o_proj.weight"),
                        vec![h, q_dim],
                        &det_vals(h * q_dim, 203, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.self_attn.q_norm.weight"),
                        vec![qsa_hd],
                        &vec![0.0f32; qsa_hd],
                    );
                    tb.bf16(
                        format!("{lp}.self_attn.k_norm.weight"),
                        vec![qsa_hd],
                        &vec![0.0f32; qsa_hd],
                    );
                    // QSA Indexer
                    let idx_out = (parsed_cfg.text.indexer_num_heads
                        + parsed_cfg.text.indexer_kv_heads)
                        * parsed_cfg.text.indexer_head_dim;
                    tb.bf16(
                        format!("{lp}.self_attn.indexer.index_qk_proj.weight"),
                        vec![idx_out, h],
                        &det_vals(idx_out * h, 204, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.self_attn.indexer.q_layernorm.weight"),
                        vec![parsed_cfg.text.indexer_head_dim],
                        &vec![0.0f32; parsed_cfg.text.indexer_head_dim],
                    );
                    tb.bf16(
                        format!("{lp}.self_attn.indexer.k_layernorm.weight"),
                        vec![parsed_cfg.text.indexer_head_dim],
                        &vec![0.0f32; parsed_cfg.text.indexer_head_dim],
                    );
                }

                if layer_idx == ple_layer_idx {
                    let ple_vals = det_vals(
                        ple_hash_spec.padded_vocab_size * ple_hash_spec.ple_head_dim,
                        210,
                        0.05,
                    );
                    if ple_q4g64 {
                        tb.q4g64(
                            &format!("{lp}.ple.ple_embedding.ngram_embedding"),
                            ple_hash_spec.padded_vocab_size,
                            ple_hash_spec.ple_head_dim,
                            &ple_vals,
                        );
                    } else {
                        tb.bf16(
                            format!("{lp}.ple.ple_embedding.ngram_embedding.weight"),
                            vec![ple_hash_spec.padded_vocab_size, ple_hash_spec.ple_head_dim],
                            &ple_vals,
                        );
                    }
                    tb.bf16(
                        format!("{lp}.ple.key_proj.weight"),
                        vec![hc_hidden, ple_dim],
                        &det_vals(hc_hidden * ple_dim, 211, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.ple.value_proj.weight"),
                        vec![h, ple_dim],
                        &det_vals(h * ple_dim, 212, 0.04),
                    );
                    tb.bf16(
                        format!("{lp}.ple.norm_key.weight"),
                        vec![hc_hidden],
                        &vec![0.0f32; hc_hidden],
                    );
                    tb.bf16(
                        format!("{lp}.ple.norm_query.weight"),
                        vec![hc_hidden],
                        &vec![0.0f32; hc_hidden],
                    );
                    tb.bf16(
                        format!("{lp}.ple.norm_conv.weight"),
                        vec![hc_hidden],
                        &vec![0.0f32; hc_hidden],
                    );
                    tb.bf16(
                        format!("{lp}.ple.conv1d.weight"),
                        vec![hc_hidden, 1, ple_kernel],
                        &det_vals(hc_hidden * ple_kernel, 213, 0.04),
                    );
                }

                // MoE (SwitchMlp + shared expert + shared expert gate)
                let ms = 300u64 + layer_idx as u64 * 50;
                tb.bf16(
                    format!("{lp}.mlp.gate.weight"),
                    vec![num_experts, h],
                    &det_vals(num_experts * h, ms + 1, 0.05),
                );
                tb.bf16(
                    format!("{lp}.mlp.switch_mlp.gate_proj.weight"),
                    vec![num_experts, moe_inter, h],
                    &det_vals(num_experts * moe_inter * h, ms + 2, 0.04),
                );
                tb.bf16(
                    format!("{lp}.mlp.switch_mlp.up_proj.weight"),
                    vec![num_experts, moe_inter, h],
                    &det_vals(num_experts * moe_inter * h, ms + 3, 0.04),
                );
                tb.bf16(
                    format!("{lp}.mlp.switch_mlp.down_proj.weight"),
                    vec![num_experts, h, moe_inter],
                    &det_vals(num_experts * h * moe_inter, ms + 4, 0.04),
                );
                tb.bf16(
                    format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                    vec![shared_inter, h],
                    &det_vals(shared_inter * h, ms + 5, 0.04),
                );
                tb.bf16(
                    format!("{lp}.mlp.shared_expert.up_proj.weight"),
                    vec![shared_inter, h],
                    &det_vals(shared_inter * h, ms + 6, 0.04),
                );
                tb.bf16(
                    format!("{lp}.mlp.shared_expert.down_proj.weight"),
                    vec![h, shared_inter],
                    &det_vals(h * shared_inter, ms + 7, 0.04),
                );
                tb.bf16(
                    format!("{lp}.mlp.shared_expert_gate.weight"),
                    vec![1, h],
                    &det_vals(h, ms + 8, 0.04),
                );
            }

            tb.write(&dir.join("model.safetensors"));
            dir
        }

        fn collect_stream(stream: crate::Stream) -> (String, Outcome) {
            let mut text = String::new();
            while let Some(ev) = stream.next_event() {
                match ev {
                    StreamEvent::Chunk { text: t } => text.push_str(&t),
                    StreamEvent::Done(outcome) => return (text, outcome),
                    StreamEvent::Failed(err) => panic!("stream failed unexpectedly: {err}"),
                }
            }
            panic!("stream ended without Done");
        }

        fn base_engine_config(prefix_cache: Option<PrefixCacheConfig>) -> EngineConfig {
            EngineConfig {
                context: 256,
                queue_capacity: 8,
                max_concurrency: 4,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache,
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
            }
        }

        #[test]
        fn qwen4_resident_concurrent_c2_batched_decode_and_prefix_cache_reuse() {
            let dir = build_synthetic_qwen4_checkpoint("c2_batch");
            let pcfg = PrefixCacheConfig {
                page_size: 8,
                gdn_chunk: 1,
                hot_bytes: 32 * 1024 * 1024,
                ttl_ms: 60_000,
                admission_session_bytes: 32 * 1024 * 1024,
                admission_total_bytes: 64 * 1024 * 1024,
                salt: "qwen4-c2".to_string(),
                cold_dir: None,
                cold_disk_quota: None,
            };
            let engine = Engine::open(&dir, base_engine_config(Some(pcfg)))
                .expect("Engine opens Qwen4 synthetic checkpoint");
            assert_eq!(engine.info().num_hidden_layers, 2);
            assert_eq!(engine.info().full_attention_layers, 1);

            let shared_prefix = "abcdefghijklmnopqrstuvwxyz0123456789 ";
            let mut req_a = GenerationRequest::from_prompt(format!("{shared_prefix}alpha"));
            req_a.max_tokens = Some(6);
            req_a.ignore_eos = true;
            let mut req_b = GenerationRequest::from_prompt(format!("{shared_prefix}bravo"));
            req_b.max_tokens = Some(6);
            req_b.ignore_eos = true;

            // Submit both concurrently to exercise c=2 batched decode.
            let s_a = engine.submit(req_a.clone()).unwrap();
            let s_b = engine.submit(req_b.clone()).unwrap();
            let (out_a1, res_a1) = collect_stream(s_a);
            let (out_b1, res_b1) = collect_stream(s_b);
            assert_eq!(res_a1.generated_tokens, 6);
            assert_eq!(res_b1.generated_tokens, 6);

            // Second run with the same prompt must hit the hot prefix cache and
            // match greedy output bit-for-bit.
            let s_a2 = engine.submit(req_a).unwrap();
            let (out_a2, res_a2) = collect_stream(s_a2);
            assert!(
                res_a2.cached_tokens > 0,
                "expected prefix cache reuse on repeat prompt, got cached_tokens=0"
            );
            assert_eq!(out_a2, out_a1);
            assert!(!out_b1.is_empty());

            // Short prompt (`<= 4 * page_size = 32` tokens) skips checkpoint capture completely.
            let mut req_short = GenerationRequest::from_prompt("short c2 probe");
            req_short.max_tokens = Some(4);
            req_short.ignore_eos = true;
            let (_out_short, res_short) = collect_stream(engine.submit(req_short).unwrap());
            assert_eq!(res_short.cache_creation_tokens, 0);

            engine.shutdown();
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn qwen4_resident_cold_tier_roundtrip_across_restart() {
            let dir = build_synthetic_qwen4_checkpoint("cold_e2e");
            let cold_dir = temp_dir("cold_e2e_store");

            let page_size = 16usize;
            let min_tokens = cache::cold::MIN_RESTORE_TOKENS.max(page_size);
            let prompt_body: String = (0..(min_tokens + 20))
                .map(|i| (b'a' + (i % 26) as u8) as char)
                .collect();

            let pcfg = PrefixCacheConfig {
                page_size,
                gdn_chunk: 1,
                hot_bytes: 32 * 1024 * 1024,
                ttl_ms: 60_000,
                admission_session_bytes: 32 * 1024 * 1024,
                admission_total_bytes: 64 * 1024 * 1024,
                salt: "qwen4-cold-e2e".to_string(),
                cold_dir: None,
                cold_disk_quota: None,
            };
            let cold_cfg = ColdCacheConfig {
                root: cold_dir.clone(),
                disk_quota: 64 * 1024 * 1024,
            };

            let mut req = GenerationRequest::from_prompt(prompt_body);
            req.max_tokens = Some(4);
            req.ignore_eos = true;

            let mut cfg_1 = base_engine_config(Some(pcfg.clone()));
            cfg_1.context = 2560;
            // Instance #1 populates SSD cold tier and flushes on shutdown.
            let out_1 = {
                let eng1 = Engine::open_with_cold(&dir, cfg_1.clone(), Some(cold_cfg.clone()))
                    .expect("open Qwen4 engine #1 with cold tier");
                let stream = eng1.submit(req.clone()).unwrap();
                let (text, outcome) = collect_stream(stream);
                assert_eq!(outcome.cached_tokens, 0);
                assert_eq!(outcome.generated_tokens, 4);
                eng1.shutdown();
                text
            };

            // Instance #2 starts with empty hot RAM and restores from SSD cold tier.
            let eng2 = Engine::open_with_cold(&dir, cfg_1, Some(cold_cfg))
                .expect("open Qwen4 engine #2 with cold tier");
            let stream2 = eng2.submit(req).unwrap();
            let (out_2, outcome2) = collect_stream(stream2);
            assert!(
                outcome2.cached_tokens >= min_tokens,
                "expected SSD cold-tier restore >= {min_tokens} tokens, got {}",
                outcome2.cached_tokens
            );
            assert_eq!(out_2, out_1);
            eng2.shutdown();

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&cold_dir);
        }

        #[test]
        fn qwen4_resident_reasoning_effort_and_stop_tokens() {
            let dir = build_synthetic_qwen4_checkpoint("effort_stop");
            let engine = Engine::open(&dir, base_engine_config(None))
                .expect("open Qwen4 engine for reasoning_effort test");

            // reasoning_effort = "off" renders prompt with closed thinking block.
            let mut req_off = GenerationRequest::from_user("hello");
            req_off.reasoning_effort = Some("off".to_string());
            req_off.max_tokens = Some(4);
            req_off.ignore_eos = true;
            let (out_off, outcome_off) = collect_stream(engine.submit(req_off).unwrap());
            assert_eq!(outcome_off.generated_tokens, 4);

            // reasoning_effort = "high" renders prompt opening thinking block.
            let mut req_high = GenerationRequest::from_user("hello");
            req_high.reasoning_effort = Some("high".to_string());
            req_high.max_tokens = Some(4);
            req_high.ignore_eos = true;
            let (out_high, outcome_high) = collect_stream(engine.submit(req_high).unwrap());
            assert_eq!(outcome_high.generated_tokens, 4);

            // reasoning_effort = "xhigh" adds one extra character in the system directive
            // compared to "high", verifying effort flows through to the rendered template.
            let mut req_xhigh = GenerationRequest::from_user("hello");
            req_xhigh.reasoning_effort = Some("xhigh".to_string());
            req_xhigh.max_tokens = Some(4);
            req_xhigh.ignore_eos = true;
            let (_out_xhigh, outcome_xhigh) = collect_stream(engine.submit(req_xhigh).unwrap());
            assert_eq!(outcome_xhigh.generated_tokens, 4);
            assert_eq!(
                outcome_xhigh.prompt_tokens,
                outcome_high.prompt_tokens + 1,
                "xhigh vs high reasoning_effort must change rendered Qwen4 prompt"
            );

            // Verify exact rendered token endings for off (<think></think>) vs high (<think>).
            let tok = Qwen4Tokenizer::open_dir(&dir).unwrap();
            let tpl = Qwen4ChatTemplate::default_template();
            let cfg = Qwen4Config::from_dir(&dir).unwrap();
            let mut probe_off = GenerationRequest::from_user("hello");
            probe_off.reasoning_effort = Some("off".to_string());
            let mut probe_high = GenerationRequest::from_user("hello");
            probe_high.reasoning_effort = Some("high".to_string());
            let rendered_off = render_qwen4_prompt(
                &tok,
                &tpl,
                None,
                &cfg,
                &probe_off,
                None,
                crate::config::DEFAULT_MAX_IMAGES,
                256,
            )
            .unwrap();
            let rendered_high = render_qwen4_prompt(
                &tok,
                &tpl,
                None,
                &cfg,
                &probe_high,
                None,
                crate::config::DEFAULT_MAX_IMAGES,
                256,
            )
            .unwrap();
            let think_open_id = tok.id_of(TOK_THINK_OPEN).unwrap();
            let think_close_id = tok.id_of(TOK_THINK_CLOSE).unwrap();
            assert_eq!(
                &rendered_off.tokens[rendered_off.tokens.len() - 2..],
                &[think_open_id, think_close_id]
            );
            assert_eq!(rendered_high.tokens.last().copied(), Some(think_open_id));
            assert_ne!(rendered_off.tokens, rendered_high.tokens);
            let _ = out_high;

            // Custom stop string truncates output cleanly on match.
            if let Some(first_char) = out_off.chars().next() {
                let mut req_stop = GenerationRequest::from_user("hello");
                req_stop.reasoning_effort = Some("off".to_string());
                req_stop.max_tokens = Some(4);
                req_stop.ignore_eos = true;
                req_stop.stop = Some(vec![first_char.to_string()]);
                let (stopped_text, stopped_outcome) =
                    collect_stream(engine.submit(req_stop).unwrap());
                assert_eq!(stopped_outcome.finish_reason, FinishReason::StopString);
                assert_eq!(
                    stopped_outcome.stop_string.as_deref(),
                    Some(first_char.to_string().as_str())
                );
                assert!(stopped_text.is_empty());
            }

            // Conflicting enable_thinking=false + reasoning_effort=high fails cleanly.
            let mut req_bad = GenerationRequest::from_user("hello");
            req_bad.enable_thinking = Some(false);
            req_bad.reasoning_effort = Some("high".to_string());
            let stream_bad = engine.submit(req_bad).unwrap();
            let ev = stream_bad.next_event().unwrap();
            assert!(matches!(ev, StreamEvent::Failed(_)));

            engine.shutdown();
            let _ = std::fs::remove_dir_all(&dir);
        }

        /// Write a synthetic BF16 `DFlash2DraftModel` checkpoint matching the
        /// `RadixArk/Qwen4-35B-A3B-Dflash2` schema (`is_causal: true`,
        /// `num_target_layers: null`, `8:1` GQA with `head_dim = 128`,
        /// `block_size = 8`, `conv_kernel_size = 2`, `conv_group_size = 16`).
        fn write_synthetic_qwen4_dflash2_drafter(
            dir: &Path,
            h: usize,
            vocab: usize,
            target_layer_ids: &[usize],
            seed_bias: u64,
        ) {
            std::fs::create_dir_all(dir).unwrap();
            let num_layers = 2usize;
            let inter = 256usize;
            let q_heads = 8usize;
            let kv_heads = 1usize;
            let head_dim = 128usize;
            let q_dim = q_heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let conv_kernel_size = 2usize;
            let conv_group_size = 16usize;
            let conv_proj_out = 2 * conv_kernel_size * (h / conv_group_size);
            let selector_rank = 64usize;
            let selector_top_k = 8usize;
            let fc_in = target_layer_ids.len() * h;

            let cfg = json!({
                "architectures": ["DFlash2DraftModel"],
                "model_type": "qwen3",
                "torch_dtype": "bfloat16",
                "dtype": "bfloat16",
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_target_layers": null,
                "vocab_size": vocab,
                "draft_vocab_size": vocab,
                "num_attention_heads": q_heads,
                "num_key_value_heads": kv_heads,
                "head_dim": head_dim,
                "sliding_window": 256,
                "is_causal": true,
                "has_embed_tokens": false,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000000.0,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "rope_type": "default"
                },
                "dflash_config": {
                    "block_size": 8,
                    "target_layer_ids": target_layer_ids,
                    "num_target_layers": null,
                    "mask_token_id": 125,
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
            std::fs::write(
                dir.join("config.json"),
                serde_json::to_string_pretty(&cfg).unwrap(),
            )
            .unwrap();

            let mut tb = TensorBuilder::new();
            tb.bf16(
                "fc.weight",
                vec![h, fc_in],
                &det_vals(h * fc_in, seed_bias + 1, 0.05),
            );
            tb.bf16("hidden_norm.weight", vec![h], &vec![1.0f32; h]);
            tb.bf16("norm.weight", vec![h], &vec![1.0f32; h]);
            tb.bf16(
                "candidate_selector.hidden_projection.weight",
                vec![selector_rank, h],
                &det_vals(selector_rank * h, seed_bias + 2, 0.05),
            );
            tb.bf16(
                "candidate_selector.predecessor_codebook",
                vec![vocab, selector_rank],
                &det_vals(vocab * selector_rank, seed_bias + 3, 0.05),
            );
            tb.bf16(
                "candidate_selector.successor_codebook",
                vec![vocab, selector_rank],
                &det_vals(vocab * selector_rank, seed_bias + 4, 0.05),
            );

            for l in 0..num_layers {
                let lp = format!("layers.{l}");
                let ls = seed_bias + 50 + l as u64 * 30;
                tb.bf16(
                    format!("{lp}.input_layernorm.weight"),
                    vec![h],
                    &vec![1.0f32; h],
                );
                tb.bf16(
                    format!("{lp}.post_attention_layernorm.weight"),
                    vec![h],
                    &vec![1.0f32; h],
                );
                for (conv_name, cs) in [("attention_conv", ls + 1), ("mlp_conv", ls + 5)] {
                    tb.bf16(
                        format!("{lp}.{conv_name}.base_kernel"),
                        vec![2, conv_kernel_size, h],
                        &det_vals(2 * conv_kernel_size * h, cs, 0.03),
                    );
                    tb.bf16(
                        format!("{lp}.{conv_name}.kernel_projection.weight"),
                        vec![conv_proj_out, h],
                        &det_vals(conv_proj_out * h, cs + 1, 0.03),
                    );
                }
                tb.bf16(
                    format!("{lp}.self_attn.q_proj.weight"),
                    vec![q_dim, h],
                    &det_vals(q_dim * h, ls + 10, 0.04),
                );
                tb.bf16(
                    format!("{lp}.self_attn.k_proj.weight"),
                    vec![kv_dim, h],
                    &det_vals(kv_dim * h, ls + 11, 0.04),
                );
                tb.bf16(
                    format!("{lp}.self_attn.v_proj.weight"),
                    vec![kv_dim, h],
                    &det_vals(kv_dim * h, ls + 12, 0.04),
                );
                tb.bf16(
                    format!("{lp}.self_attn.o_proj.weight"),
                    vec![h, q_dim],
                    &det_vals(h * q_dim, ls + 13, 0.04),
                );
                tb.bf16(
                    format!("{lp}.self_attn.q_norm.weight"),
                    vec![head_dim],
                    &vec![1.0f32; head_dim],
                );
                tb.bf16(
                    format!("{lp}.self_attn.k_norm.weight"),
                    vec![head_dim],
                    &vec![1.0f32; head_dim],
                );
                tb.bf16(
                    format!("{lp}.mlp.gate_proj.weight"),
                    vec![inter, h],
                    &det_vals(inter * h, ls + 14, 0.04),
                );
                tb.bf16(
                    format!("{lp}.mlp.up_proj.weight"),
                    vec![inter, h],
                    &det_vals(inter * h, ls + 15, 0.04),
                );
                tb.bf16(
                    format!("{lp}.mlp.down_proj.weight"),
                    vec![h, inter],
                    &det_vals(h * inter, ls + 16, 0.04),
                );
            }

            tb.write(&dir.join("model.safetensors"));
        }

        fn test_job_pair(request: GenerationRequest) -> (Job, crate::Stream) {
            let cancel = crate::stream::Cancel::new();
            let events = Arc::new(crate::stream::EventQueue::new(64, cancel.clone()));
            let job = Job {
                request,
                events: Arc::clone(&events),
                cancel: cancel.clone(),
            };
            (job, crate::Stream::new(events, cancel))
        }

        #[test]
        fn qwen4_dflash2_single_lane_lossless_parity_rejection_rollback_and_bundled_discovery() {
            let dir = build_synthetic_qwen4_checkpoint_with_hidden("dflash2_1x", 128);
            let draft_dir = temp_dir("dflash2_1x_draft");
            write_synthetic_qwen4_dflash2_drafter(&draft_dir, 128, 128, &[0, 1], 900);

            let base_cfg = base_engine_config(None);
            let mut spec_cfg = base_cfg.clone();
            spec_cfg.speculative = Some(SpeculativeConfig::new(&draft_dir));

            let prompts = [
                "alpha beta gamma delta epsilon 0123456789",
                "qwen4 hybrid gdn qsa ple speculative rollback check",
                "repeat pattern token stream abcdefghijklmnop abcdefghijklmnop",
            ];

            let mut baseline_outputs = Vec::new();
            {
                let base_engine = Engine::open(&dir, base_cfg.clone()).unwrap();
                for p in prompts {
                    let mut req = GenerationRequest::from_prompt(p);
                    req.max_tokens = Some(18);
                    req.ignore_eos = true;
                    baseline_outputs.push(collect_stream(base_engine.submit(req).unwrap()));
                }
                base_engine.shutdown();
            }

            // Direct resident check: verify speculative cycles execute (exercising
            // rejection + GDN/QSA/PLE rollback) AND match baseline bit-for-bit.
            {
                let pressure = Arc::new(crate::memory_guard::MacOsMemoryPressure::default());
                let mut res = load_qwen4_resident(
                    &dir,
                    &spec_cfg,
                    None,
                    pressure,
                    EngineOpenOptions::default(),
                )
                .expect("open Qwen4Resident with explicit DFlash2 drafter");
                assert!(res.speculator.is_some());

                for (p, (want_text, want_out)) in prompts.iter().zip(baseline_outputs.iter()) {
                    let mut req = GenerationRequest::from_prompt(*p);
                    req.max_tokens = Some(18);
                    req.ignore_eos = true;
                    let (job, stream) = test_job_pair(req);
                    res.run(job);
                    let (got_text, got_out) = collect_stream(stream);
                    assert_eq!(got_out.generated_tokens, want_out.generated_tokens);
                    assert_eq!(
                        got_text, *want_text,
                        "1x DFlash2 greedy output mismatch on {p:?}"
                    );
                }
                assert!(
                    res.spec_total_cycles > 0,
                    "expected DFlash2 speculative verify cycles to execute, got 0"
                );
            }

            // Bundled `<model>/speculator/` auto-discovery + `--no-speculative` override.
            let bundled_dir = dir.join("speculator");
            write_synthetic_qwen4_dflash2_drafter(&bundled_dir, 128, 128, &[0, 1], 900);
            let mut bundled_cfg = base_cfg;
            let mut bundled_sc = SpeculativeConfig::new(&bundled_dir);
            bundled_sc.fail_open = true;
            bundled_cfg.speculative = Some(bundled_sc);
            {
                let res_on = load_qwen4_resident(
                    &dir,
                    &bundled_cfg,
                    None,
                    Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                    EngineOpenOptions::default(),
                )
                .unwrap();
                assert!(res_on.speculator.is_some(), "bundled speculator/ must load");

                let res_off = load_qwen4_resident(
                    &dir,
                    &bundled_cfg,
                    None,
                    Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                    EngineOpenOptions {
                        disable_speculative: true,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert!(
                    res_off.speculator.is_none(),
                    "disable_speculative (--no-speculative) must skip drafter"
                );
            }

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&draft_dir);
        }

        #[test]
        fn qwen4_dflash2_multilane_c2_c4_c8_mixed_budgets_and_prefix_cache_parity() {
            let dir = build_synthetic_qwen4_checkpoint_with_hidden("dflash2_c8", 128);
            let draft_dir = temp_dir("dflash2_c8_draft");
            write_synthetic_qwen4_dflash2_drafter(&draft_dir, 128, 128, &[0, 1], 1200);

            let shared_prefix =
                "shared_qwen4_dflash2_prefix_0123456789_abcdefghijklmnopqrstuvwxyz_";
            let cases: [(&str, u32); 8] = [
                ("lane0_alpha", 22),
                ("lane1_bravo", 26),
                ("lane2_charlie", 20),
                ("lane3_delta", 28),
                ("lane4_echo", 24),
                ("lane5_foxtrot", 19),
                ("lane6_golf", 25),
                ("lane7_hotel", 21),
            ];
            let requests: Vec<GenerationRequest> = cases
                .iter()
                .map(|(suffix, budget)| {
                    let mut req =
                        GenerationRequest::from_prompt(format!("{shared_prefix}{suffix}"));
                    req.max_tokens = Some(*budget);
                    req.ignore_eos = true;
                    req
                })
                .collect();

            // Ground-truth 1x non-speculative baseline.
            let mut baseline: Vec<(String, usize)> = Vec::with_capacity(requests.len());
            {
                let mut cfg_1x = base_engine_config(None);
                cfg_1x.max_concurrency = 1;
                let eng = Engine::open(&dir, cfg_1x).unwrap();
                for req in &requests {
                    let (txt, out) = collect_stream(eng.submit(req.clone()).unwrap());
                    baseline.push((txt, out.generated_tokens));
                }
                eng.shutdown();
            }

            // Test c=2, c=4, c=8 with prefix_cache OFF and ON, verifying both
            // `speculative_batch_steps > 0` and 100% bit-for-bit token parity!
            for cache_on in [false, true] {
                for concurrency in [2usize, 4, 8] {
                    let pcfg = cache_on.then(|| PrefixCacheConfig {
                        page_size: 8,
                        gdn_chunk: 1,
                        hot_bytes: 64 * 1024 * 1024,
                        ttl_ms: 60_000,
                        admission_session_bytes: 64 * 1024 * 1024,
                        admission_total_bytes: 128 * 1024 * 1024,
                        salt: format!("qwen4-dflash2-c{concurrency}"),
                        cold_dir: None,
                        cold_disk_quota: None,
                    });
                    let mut cfg = base_engine_config(pcfg);
                    cfg.max_concurrency = concurrency;
                    cfg.queue_capacity = 16;
                    cfg.speculative = Some(SpeculativeConfig::new(&draft_dir));

                    let mut res = load_qwen4_resident(
                        &dir,
                        &cfg,
                        None,
                        Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                        EngineOpenOptions::default(),
                    )
                    .unwrap();

                    // Prime `shared_prefix` when `cache_on` so every concurrent lane `0..concurrency`
                    // restores both the cached Qwen4 session prefix and `DrafterContextSnapshot`!
                    if cache_on {
                        let mut prime_req = GenerationRequest::from_prompt(shared_prefix);
                        prime_req.max_tokens = Some(2);
                        prime_req.ignore_eos = true;
                        let (prime_job, prime_stream) = test_job_pair(prime_req);
                        res.run(prime_job);
                        let _ = collect_stream(prime_stream);
                    }

                    let mut jobs = Vec::with_capacity(concurrency);
                    let mut streams = Vec::with_capacity(concurrency);
                    for req in requests.iter().take(concurrency) {
                        let (j, s) = test_job_pair(req.clone());
                        jobs.push(j);
                        streams.push(s);
                    }
                    res.run_group(jobs);
                    for (idx, stream) in streams.into_iter().enumerate() {
                        let (got_txt, got_out) = collect_stream(stream);
                        assert_eq!(got_out.generated_tokens, baseline[idx].1);
                        assert_eq!(
                            got_txt, baseline[idx].0,
                            "multi-lane DFlash2 mismatch at c={concurrency}, cache_on={cache_on}, lane={idx}"
                        );
                        if cache_on {
                            assert!(
                                got_out.cached_tokens > 0,
                                "expected prefix cache hit at c={concurrency}, lane={idx}"
                            );
                        }
                    }
                    assert!(
                        res.speculative_batch_steps > 0,
                        "expected multi-lane DFlash2 batch steps > 0 at c={concurrency} (cache_on={cache_on})"
                    );
                }
            }

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&draft_dir);
        }

        #[test]
        fn qwen4_dflash2_multiturn_prefix_cache_and_int8_formats_parity() {
            let dir = build_synthetic_qwen4_checkpoint_with_hidden("dflash2_mt_i8", 128);
            let draft_dir = temp_dir("dflash2_mt_i8_draft");
            write_synthetic_qwen4_dflash2_drafter(&draft_dir, 128, 128, &[0, 1], 1500);

            let page_size = 16usize;
            let min_tokens = cache::cold::MIN_RESTORE_TOKENS.max(page_size);
            let turn1_prompt: String = (0..(min_tokens + 24))
                .map(|i| (b'a' + (i % 26) as u8) as char)
                .collect();
            let turn2_prompt = format!("{turn1_prompt} follow_up_turn_two_query");

            let modes = [
                (
                    "bf16",
                    KvFormat::Bf16,
                    ActivationFormat::Bf16,
                    CachedStateFormat::Exact,
                ),
                (
                    "int8_auto",
                    KvFormat::Int8,
                    ActivationFormat::Auto,
                    CachedStateFormat::Int8,
                ),
            ];

            for (label, kv_fmt, act_fmt, state_fmt) in modes {
                let cold_base = temp_dir(&format!("cold_base_{label}"));
                let cold_spec = temp_dir(&format!("cold_spec_{label}"));

                let make_cfg = |spec: Option<SpeculativeConfig>, salt: &str, cold_root: &Path| {
                    let pcfg = PrefixCacheConfig {
                        page_size,
                        gdn_chunk: 1,
                        hot_bytes: 64 * 1024 * 1024,
                        ttl_ms: 60_000,
                        admission_session_bytes: 64 * 1024 * 1024,
                        admission_total_bytes: 128 * 1024 * 1024,
                        salt: salt.to_string(),
                        cold_dir: Some(cold_root.to_path_buf()),
                        cold_disk_quota: Some(64 * 1024 * 1024),
                    };
                    let mut cfg = base_engine_config(Some(pcfg));
                    cfg.context = 2560;
                    cfg.kv_format = kv_fmt;
                    cfg.activation_format = act_fmt;
                    cfg.speculative = spec;
                    cfg
                };

                let open_opts = EngineOpenOptions {
                    cached_state_format: state_fmt,
                    ..Default::default()
                };

                let mut req1 = GenerationRequest::from_prompt(turn1_prompt.clone());
                req1.max_tokens = Some(14);
                req1.ignore_eos = true;
                let mut req2 = GenerationRequest::from_prompt(turn2_prompt.clone());
                req2.max_tokens = Some(14);
                req2.ignore_eos = true;

                // Non-speculative reference under identical precision + cached_state_format.
                let (want_t1, want_t2, want_cold) = {
                    let cfg = make_cfg(None, &format!("base-{label}"), &cold_base);
                    let (t1, t2) = {
                        let eng = Engine::open_with_options(
                            &dir,
                            cfg.clone(),
                            crate::DecodeMlp::default(),
                            open_opts,
                        )
                        .unwrap();
                        let (o1, r1) = collect_stream(eng.submit(req1.clone()).unwrap());
                        assert_eq!(r1.cached_tokens, 0);
                        let (o2, r2) = collect_stream(eng.submit(req2.clone()).unwrap());
                        assert!(r2.cached_tokens >= min_tokens);
                        eng.shutdown();
                        (o1, o2)
                    };
                    let eng_reopen = Engine::open_with_options(
                        &dir,
                        cfg,
                        crate::DecodeMlp::default(),
                        open_opts,
                    )
                    .unwrap();
                    let (oc, rc) = collect_stream(eng_reopen.submit(req2.clone()).unwrap());
                    assert!(rc.cached_tokens >= min_tokens);
                    eng_reopen.shutdown();
                    (t1, t2, oc)
                };

                // Speculative DFlash2 under the exact same precision + hot/cold prefix cache.
                {
                    let cfg = make_cfg(
                        Some(SpeculativeConfig::new(&draft_dir)),
                        &format!("spec-{label}"),
                        &cold_spec,
                    );
                    {
                        let eng = Engine::open_with_options(
                            &dir,
                            cfg.clone(),
                            crate::DecodeMlp::default(),
                            open_opts,
                        )
                        .unwrap();
                        let (got_t1, r1) = collect_stream(eng.submit(req1.clone()).unwrap());
                        assert_eq!(r1.cached_tokens, 0);
                        assert_eq!(got_t1, want_t1, "Turn 1 DFlash2 parity failed ({label})");

                        let (got_t2, r2) = collect_stream(eng.submit(req2.clone()).unwrap());
                        assert!(
                            r2.cached_tokens >= min_tokens,
                            "Turn 2 must hit hot prefix cache with DrafterContextSnapshot ({label})"
                        );
                        assert_eq!(
                            got_t2, want_t2,
                            "Turn 2 cached DFlash2 parity failed ({label})"
                        );
                        eng.shutdown();
                    }

                    // Fresh reopen from SSD ColdTier restoring both Qwen4 state and DrafterContextSnapshot!
                    let eng_reopen = Engine::open_with_options(
                        &dir,
                        cfg,
                        crate::DecodeMlp::default(),
                        open_opts,
                    )
                    .unwrap();
                    let (got_cold, rc) = collect_stream(eng_reopen.submit(req2).unwrap());
                    assert!(
                        rc.cached_tokens >= min_tokens,
                        "ColdTier restart must restore Qwen4CachedCheckpoint + drafter ({label})"
                    );
                    assert_eq!(
                        got_cold, want_cold,
                        "ColdTier DFlash2 parity failed ({label})"
                    );
                    eng_reopen.shutdown();
                }

                let _ = std::fs::remove_dir_all(&cold_base);
                let _ = std::fs::remove_dir_all(&cold_spec);
            }

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&draft_dir);
        }

        #[test]
        fn qwen4_1sync_speculative_parity_gating_fallbacks_and_wide_pending_commit() {
            let dir = build_synthetic_qwen4_checkpoint_ex("dflash2_1sync_q4ple", 128, true);
            let draft_dir = temp_dir("dflash2_1sync_q4ple_draft");
            write_synthetic_qwen4_dflash2_drafter(&draft_dir, 128, 128, &[0, 1], 1900);

            let mut base_cfg = base_engine_config(None);
            base_cfg.max_concurrency = 4;
            base_cfg.queue_capacity = 8;
            let mut spec_cfg = base_cfg.clone();
            spec_cfg.speculative = Some(SpeculativeConfig::new(&draft_dir));

            // 1. Ground-truth non-speculative greedy baseline.
            let prompts = [
                "alpha beta gamma delta epsilon 0123456789 repeat repeat repeat",
                "qwen4 one sync host step speculative decode parity lane one",
            ];
            let mut baseline = Vec::new();
            {
                let eng = Engine::open(&dir, base_cfg).unwrap();
                for p in prompts {
                    let mut req = GenerationRequest::from_prompt(p);
                    req.max_tokens = Some(20);
                    req.ignore_eos = true;
                    baseline.push(collect_stream(eng.submit(req).unwrap()));
                }
                eng.shutdown();
            }

            // 2. Default (`disable_async_schedule == false`): 1-sync runs (`1sync > 0, 2sync == 0`),
            //    qwen_capture >= 128 rows, greedy matches baseline 100.0% at c=1 and c=2,
            //    and stochastic `top_k = 20` runs in 1-sync!
            let mut res_1sync = load_qwen4_resident(
                &dir,
                &spec_cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                EngineOpenOptions::default(),
            )
            .expect("open Qwen4Resident with Q4G64 PLE");
            assert!(res_1sync.model.host_step_enabled());
            assert!(res_1sync.model.can_use_1sync_ple_gpu_gather());
            assert!(
                res_1sync
                    .speculator
                    .as_ref()
                    .expect("speculator")
                    .qwen_capture
                    .rows()
                    >= 128,
                "qwen_capture must be pre-sized >= 128 rows"
            );

            // c = 1 greedy
            {
                let mut req = GenerationRequest::from_prompt(prompts[0]);
                req.max_tokens = Some(20);
                req.ignore_eos = true;
                let (job, stream) = test_job_pair(req);
                res_1sync.run(job);
                let (txt, out) = collect_stream(stream);
                assert_eq!(out.generated_tokens, baseline[0].1.generated_tokens);
                assert_eq!(txt, baseline[0].0, "c=1 1-sync greedy parity mismatch");
            }
            assert!(res_1sync.spec_1sync_steps > 0);
            assert_eq!(
                res_1sync.spec_split_pipeline_flushes,
                res_1sync.spec_1sync_steps
            );
            assert_eq!(res_1sync.spec_2sync_steps, 0);

            // c = 2 greedy
            {
                let mut jobs = Vec::new();
                let mut streams = Vec::new();
                for p in prompts {
                    let mut req = GenerationRequest::from_prompt(p);
                    req.max_tokens = Some(20);
                    req.ignore_eos = true;
                    let (j, s) = test_job_pair(req);
                    jobs.push(j);
                    streams.push(s);
                }
                res_1sync.run_group(jobs);
                for (i, s) in streams.into_iter().enumerate() {
                    let (txt, out) = collect_stream(s);
                    assert_eq!(out.generated_tokens, baseline[i].1.generated_tokens);
                    assert_eq!(txt, baseline[i].0, "c=2 1-sync greedy lane {i} mismatch");
                }
            }
            assert!(res_1sync.speculative_batch_steps > 0);
            assert_eq!(
                res_1sync.spec_split_pipeline_flushes,
                res_1sync.spec_1sync_steps
            );
            assert_eq!(res_1sync.spec_2sync_steps, 0);

            // c = 2 stochastic (`temperature = 0.6`, `top_k = 20`) stays 1-sync (`2sync == 0`).
            let before_stoch = res_1sync.spec_1sync_steps;
            {
                let mut jobs = Vec::new();
                let mut streams = Vec::new();
                for (idx, p) in prompts.iter().enumerate() {
                    let mut req = GenerationRequest::from_prompt(*p);
                    req.max_tokens = Some(16);
                    req.ignore_eos = true;
                    req.seed = Some(100 + idx as u64);
                    req.sampling.temperature = Some(0.6);
                    req.sampling.top_k = Some(20);
                    req.sampling.top_p = Some(0.95);
                    let (j, s) = test_job_pair(req);
                    jobs.push(j);
                    streams.push(s);
                }
                res_1sync.run_group(jobs);
                for s in streams {
                    let (_txt, out) = collect_stream(s);
                    assert_eq!(out.generated_tokens, 16);
                }
            }
            assert!(
                res_1sync.spec_1sync_steps > before_stoch,
                "stochastic top_k=20 must run in 1-sync"
            );
            assert_eq!(res_1sync.spec_2sync_steps, 0);

            // 3. Automatic 2-sync fallbacks: `top_k == 0`, `top_k == 50` (> 32), and non-default penalties.
            for (label, temp, top_k, rep_pen) in [
                ("top_k=0", Some(0.6), Some(0), None),
                ("top_k=50", Some(0.6), Some(50), None),
                ("rep_penalty=1.15", Some(0.0), None, Some(1.15)),
            ] {
                let s1_before = res_1sync.spec_1sync_steps;
                let s2_before = res_1sync.spec_2sync_steps;
                let mut req = GenerationRequest::from_prompt(prompts[0]);
                req.max_tokens = Some(12);
                req.ignore_eos = true;
                req.seed = Some(7);
                req.sampling.temperature = temp;
                req.sampling.top_k = top_k;
                req.sampling.repetition_penalty = rep_pen;
                let (j, s) = test_job_pair(req);
                res_1sync.run(j);
                let (_txt, out) = collect_stream(s);
                assert_eq!(out.generated_tokens, 12, "fallback {label} token count");
                assert_eq!(
                    res_1sync.spec_1sync_steps, s1_before,
                    "fallback {label} must not run 1-sync"
                );
                assert!(
                    res_1sync.spec_2sync_steps > s2_before,
                    "fallback {label} must fall back to 2-sync"
                );
            }

            // 4. `--no-async-schedule` (`disable_async_schedule: true`): zero HostStep thread,
            //    `1sync == 0, 2sync > 0`, and 100.0% greedy parity vs 1-sync.
            {
                let mut res_2sync = load_qwen4_resident(
                    &dir,
                    &spec_cfg,
                    None,
                    Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                    EngineOpenOptions {
                        disable_async_schedule: true,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert!(!res_2sync.model.host_step_enabled());
                assert!(!res_2sync.model.can_use_1sync_ple_gpu_gather());
                let mut req = GenerationRequest::from_prompt(prompts[0]);
                req.max_tokens = Some(20);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                res_2sync.run(j);
                let (txt, out) = collect_stream(s);
                assert_eq!(out.generated_tokens, baseline[0].1.generated_tokens);
                assert_eq!(txt, baseline[0].0, "--no-async-schedule greedy mismatch");
                assert_eq!(res_2sync.spec_1sync_steps, 0);
                assert!(res_2sync.spec_2sync_steps > 0);
            }

            // 4b. `--mask-eos-on-ignore-eos` (`EngineOpenOptions::with_mask_eos_on_ignore_eos(true)`)
            //     masks model EOS tokens coherently across target, DFlash2 GPU selector, and
            //     suffix lookup when `req.ignore_eos == true`, keeping `1-sync` active while
            //     leaving `req.ignore_eos == false` requests unaffected.
            {
                let mut res_ie = load_qwen4_resident(
                    &dir,
                    &spec_cfg,
                    None,
                    Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                    EngineOpenOptions::default().with_mask_eos_on_ignore_eos(true),
                )
                .unwrap();
                let mut req = GenerationRequest::from_prompt(prompts[0]);
                req.max_tokens = Some(16);
                req.ignore_eos = true;
                req.sampling.temperature = Some(0.6);
                req.sampling.top_k = Some(20);
                req.sampling.top_p = Some(0.95);
                req.seed = Some(42);
                let (j, s) = test_job_pair(req);
                res_ie.run(j);
                let (_txt, out) = collect_stream(s);
                assert_eq!(out.generated_tokens, 16);
                assert!(res_ie.spec_1sync_steps > 0);
                assert_eq!(res_ie.spec_2sync_steps, 0);
            }

            // 5. `pending_commit.rows > block_size` (`10 > 8`) in 1-sync routes cleanly through
            //    `DrafterBatchScratch` without falling back to 2-sync.
            {
                let block_size = res_1sync
                    .speculator
                    .as_ref()
                    .unwrap()
                    .drafter
                    .config()
                    .block_size;
                let wide_rows = block_size + 2;
                let mut sess = res_1sync.checkout_session().unwrap();
                let mut sl = res_1sync.checkout_spec_lane().unwrap().unwrap();
                let mut samp = res_1sync.checkout_gpu_sampler().unwrap();
                let empty_banned = BTreeSet::new();
                let greedy_p = to_sampler_params(SamplingParams {
                    temperature: 0.0,
                    ..res_1sync.info.sampling
                });
                samp.reset(greedy_p, &empty_banned, 0).unwrap();

                let wide_prompt: Vec<u32> = (0..wide_rows).map(|i| (i % 64 + 1) as u32).collect();
                res_1sync.model.set_external_capture_enabled(true);
                res_1sync
                    .model
                    .forward_prefill_last(&mut sess, &wide_prompt, None, None)
                    .unwrap();
                sl.defer_commit(0, wide_rows, 0);
                assert_eq!(sl.synced_len(), wide_rows);

                let (job, stream) = test_job_pair({
                    let mut r = GenerationRequest::from_prompt("x");
                    r.max_tokens = Some(12);
                    r.ignore_eos = true;
                    r
                });
                let lane = ActiveQwen4Lane {
                    lane_id: res_1sync.alloc_lane_id(),
                    job,
                    session: sess,
                    spec_lane: Some(sl),
                    gpu_sampler: samp,
                    sampler: CpuSamplerState::new(
                        res_1sync.info.vocab_size,
                        SamplingParams {
                            temperature: 0.0,
                            ..res_1sync.info.sampling
                        },
                        BTreeSet::new(),
                        0,
                    ),
                    streamer: Qwen4TextStreamer::new(Vec::new()),
                    lookup_index: AsyncLookupIndex::new(&wide_prompt, Some(12), 64),
                    lookup_acceptance: LookupAcceptance::new(),
                    token_history: wide_prompt.clone(),
                    pending_token: *wide_prompt.last().unwrap(),
                    rope_delta: 0,
                    prompt_tokens_len: wide_rows,
                    generated_tokens: 0,
                    max_tokens: Some(12),
                    ignore_eos: true,
                    cached_tokens: 0,
                    cache_creation_tokens: 0,
                    pending_cache_creation_tokens: None,
                    thinking_budget: None,
                    ema_pos_accepts: default_spec_pos_accepts(),
                    ema_pos_trials: default_spec_pos_trials(),
                    last_tree_estimates: None,
                    spec_stats: SpecRunStats::default(),
                };
                let s1_before = res_1sync.spec_1sync_steps;
                let s2_before = res_1sync.spec_2sync_steps;
                let mut lanes = vec![lane];
                let mut intake = ContinuousIntake::empty();
                let stepped = res_1sync
                    .try_step_speculative_lanes(&mut lanes, &mut intake)
                    .expect("1-sync with pending_commit.rows > block_size");
                assert!(stepped);
                assert_eq!(res_1sync.spec_1sync_steps, s1_before + 1);
                assert_eq!(
                    res_1sync.spec_split_pipeline_flushes,
                    res_1sync.spec_1sync_steps
                );
                assert_eq!(res_1sync.spec_2sync_steps, s2_before);

                // 5b. Verify `flush_active_spec_commits` uses non-blocking deferred commit
                //     for small pending commits and drains cleanly before the next 1-sync step.
                let deferred_before = res_1sync
                    .speculator
                    .as_ref()
                    .expect("speculator")
                    .deferred_commit_count;
                let has_pending = lanes.iter().any(|l| {
                    l.spec_lane
                        .as_ref()
                        .is_some_and(|sl| sl.pending_commit.is_some())
                });
                if has_pending {
                    res_1sync
                        .flush_active_spec_commits(&mut lanes)
                        .expect("non-blocking flush_active_spec_commits");
                    assert!(
                        res_1sync
                            .speculator
                            .as_ref()
                            .expect("speculator")
                            .deferred_commit_count
                            > deferred_before,
                        "expected small single-lane flush_active_spec_commits to use deferred commit"
                    );
                    let stepped_after = res_1sync
                        .try_step_speculative_lanes(&mut lanes, &mut intake)
                        .expect("1-sync step immediately after deferred flush_active_spec_commits");
                    assert!(stepped_after);
                    assert_eq!(res_1sync.spec_1sync_steps, s1_before + 2);
                    assert_eq!(
                        res_1sync.spec_split_pipeline_flushes,
                        res_1sync.spec_1sync_steps
                    );
                }
                for l in lanes {
                    res_1sync.recycle_lane(l);
                }
                drop(stream);
            }

            // 6. Verify `Split::Off` (`GENIE_TRACE_ATTRIBUTION=forward`) does NOT trigger split
            //    while `Split::Family`/`Split::Kernel` DO.
            assert!(!metal::attribution::Split::Off.is_split());
            assert!(metal::attribution::Split::Family.is_split());
            assert!(metal::attribution::Split::Kernel.is_split());

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&draft_dir);
        }

        #[test]
        fn qwen4_t6b_stochastic_calibration_and_256_expert_width_planner() {
            // 1. Verify UMA `SpecTreeRejectMeta` stochastic label extraction + calibration update.
            let mut meta = vec![0u8; metal::nn::SPEC_TREE_REJECT_META_BYTES * 2];
            let lane_off = metal::nn::SpecTreeRejectMeta::lane_byte_offset(1);
            let probs_base = lane_off + metal::nn::SPEC_TREE_REJECT_META_CAND_PROBS_OFFSET;
            let edge_base = lane_off + metal::nn::SPEC_TREE_REJECT_META_EDGE_META_OFFSET;
            let max_cands = metal::nn::DRAFT_SELECT_MAX_SPEC_CANDS;
            for (step, &(slot, prob)) in [(0usize, 0.80f32), (2, 0.60), (1, 0.35), (0, 0.25)]
                .iter()
                .enumerate()
            {
                let e_off = edge_base + step * 8;
                meta[e_off..e_off + 4].copy_from_slice(&((step + 1) as u32).to_le_bytes());
                meta[e_off + 4..e_off + 8].copy_from_slice(&(slot as u32).to_le_bytes());
                let p_off = probs_base + (step * max_cands + slot) * 4;
                meta[p_off..p_off + 4].copy_from_slice(&prob.to_le_bytes());
            }
            let mut labels = Vec::new();
            Qwen4Speculator::collect_1sync_stochastic_calibration_labels(
                &meta,
                1,
                4,
                2, // accepted steps 0, 1; rejected step 2; step 3 truncated
                false,
                &mut labels,
            );
            assert_eq!(labels.len(), 3);
            assert!(labels[0].accepted && labels[1].accepted && !labels[2].accepted);

            // Lookup-sourced chains must be excluded from neural calibration labels.
            let mut lookup_labels = Vec::new();
            Qwen4Speculator::collect_1sync_stochastic_calibration_labels(
                &meta,
                1,
                4,
                4,
                true,
                &mut lookup_labels,
            );
            assert!(lookup_labels.is_empty());

            // Verify `CalibrationTracker` observes stochastic labels independently of greedy.
            let mut tracker = CalibrationTracker::new();
            let before_greedy = tracker.calibration_for(false);
            for _ in 0..8 {
                tracker.observe_cycle_for(true, &labels);
            }
            assert_eq!(tracker.calibration_for(false), before_greedy);

            // 2. Verify 256-expert `VerifyCostRegime::moe_256_top8_tensor` shrinks `c = 2`
            //    uncertain rounds well below 16 total rows while keeping `c = 1` productive.
            let mut budget = VerifyBudget::new(VerifyBudgetConfig {
                max_lanes: 8,
                max_lane_proposals: 15,
                max_total_rows: 63,
                draft_overhead_ratio: 0.12,
                min_node_probability: 0.08,
                regime: VerifyCostRegime::moe_256_top8_tensor(false),
            });
            // Moderate T=0.6 acceptance (`ema = 3.0` -> r = 0.75).
            let r = 0.75f32;
            let ests: Vec<f32> = (1..=7).map(|k| r.powi(k)).collect();
            let plan_c2 = budget.allocate(&[
                LaneVerifyInput {
                    estimates: &ests,
                    max_proposals: 7,
                    remaining_tokens: Some(128),
                },
                LaneVerifyInput {
                    estimates: &ests,
                    max_proposals: 7,
                    remaining_tokens: Some(128),
                },
            ]);
            assert!(
                plan_c2.total_rows <= 16 && plan_c2.total_rows >= 8,
                "c=2 moderate 256-expert total_rows should stay inside SK4_M16 (8..=16), got {}",
                plan_c2.total_rows
            );
            let low_ests: Vec<f32> = (1..=7).map(|k| 0.50f32.powi(k)).collect();
            let plan_low = budget.allocate(&[
                LaneVerifyInput {
                    estimates: &low_ests,
                    max_proposals: 7,
                    remaining_tokens: Some(128),
                },
                LaneVerifyInput {
                    estimates: &low_ests,
                    max_proposals: 7,
                    remaining_tokens: Some(128),
                },
            ]);
            assert!(
                plan_low.total_rows < plan_c2.total_rows && plan_low.total_rows >= 6,
                "c=2 low-confidence 256-expert total_rows ({}) should contract below moderate ({})",
                plan_low.total_rows,
                plan_c2.total_rows
            );
        }

        #[test]
        fn kaplan_meier_survival_recovers_after_right_censored_contraction() {
            let mut accepts = default_spec_pos_accepts();
            let mut trials = default_spec_pos_trials();

            // 1. Hard stretch: 12 consecutive 0-accept rounds with `probed = 7` contract
            //    position 0 sharply without poisoning unreached positions `pos >= 1`.
            for _ in 0..12 {
                observe_kaplan_meier_round(&mut accepts, &mut trials, 7, 0);
            }
            let hard_surv = kaplan_meier_survival(&accepts, &trials);
            assert!(
                hard_surv[0] < 0.25 && hard_surv[3] < 0.15,
                "hard stretch should contract survival cleanly, got {:?}",
                &hard_surv[..7]
            );

            // 2. Easy stretch while right-censored at narrow width `probed = 3`:
            //    6 saturated rounds (`accepted_drafts == 3`) must immediately lift
            //    unprobed tail `pos = 3..6` above 0.25 so VerifyBudget re-expands.
            for _ in 0..6 {
                observe_kaplan_meier_round(&mut accepts, &mut trials, 3, 3);
            }
            let recovered_surv = kaplan_meier_survival(&accepts, &trials);
            assert!(
                recovered_surv[0] > 0.50 && recovered_surv[3] > 0.30 && recovered_surv[5] > 0.20,
                "right-censored saturated stretch must recover tail survival without starvation, got {:?}",
                &recovered_surv[..7]
            );
        }

        #[test]
        fn qwen4_p6_single_graph_prefill_capture_paged_kv_readahead_awake_and_residency() {
            let dir = build_synthetic_qwen4_checkpoint_ex("p6_single_graph", 128, true);
            let draft_dir = temp_dir("p6_single_graph_draft");
            write_synthetic_qwen4_dflash2_drafter(&draft_dir, 128, 128, &[0, 1], 2300);

            let pcfg = PrefixCacheConfig {
                page_size: 8,
                gdn_chunk: 1,
                hot_bytes: 32 * 1024 * 1024,
                ttl_ms: 60_000,
                admission_session_bytes: 32 * 1024 * 1024,
                admission_total_bytes: 64 * 1024 * 1024,
                salt: "qwen4-p6".to_string(),
                cold_dir: None,
                cold_disk_quota: None,
            };
            let mut base_cfg = base_engine_config(Some(pcfg));
            base_cfg.kv_format = metal::kv_pool::KvFormat::Int8;
            base_cfg.gpu_keepalive = false;

            let mut spec_cfg = base_cfg.clone();
            spec_cfg.gpu_keepalive = true;
            spec_cfg.speculative = Some(SpeculativeConfig::new(&draft_dir));

            // Long multi-chunk prompt (> 64 tokens so prefix cache plans an intermediate
            // checkpoint depth and forces chunk splitting + cross-chunk PLE read-ahead).
            let prompt =
                "p6_single_graph_prefill_prefix_0123456789_abcdefghijklmnopqrstuvwxyz_".repeat(3);

            // 1. Baseline non-speculative greedy reference (and verify residency stays
            //    dormant when `gpu_keepalive == false`).
            let mut baseline_res = load_qwen4_resident(
                &dir,
                &base_cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                EngineOpenOptions::default(),
            )
            .unwrap();
            assert!(!baseline_res.model.device().is_unattached_residency_active());
            assert!(
                matches!(
                    baseline_res.model.host_step_gpu_mode(),
                    metal::nn::host_step::HostStepGpuMode::Awake { .. }
                ),
                "Qwen4 PLE host steps must opt into HostStepGpuMode::Awake by default"
            );
            let (ref_txt, ref_out) = {
                let mut req = GenerationRequest::from_prompt(prompt.as_str());
                req.max_tokens = Some(16);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                baseline_res.run(j);
                collect_stream(s)
            };
            assert_eq!(ref_out.generated_tokens, 16);

            // 2. Speculative Qwen4 resident with `gpu_keepalive == true` (unattached
            //    MTLResidencySet heartbeat active) + prefix cache checkpoints + DFlash2.
            let mut res = load_qwen4_resident(
                &dir,
                &spec_cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                EngineOpenOptions::default(),
            )
            .unwrap();
            if res.model.device().supports_residency_sets() {
                assert!(
                    res.model.device().is_unattached_residency_active(),
                    "Qwen4 resident with gpu_keepalive must activate unattached MTLResidencySet"
                );
            }
            assert!(matches!(
                res.model.host_step_gpu_mode(),
                metal::nn::host_step::HostStepGpuMode::Awake { .. }
            ));

            // Turn 1: cold multi-chunk prefill must fold target prefill + GPU state capture +
            // DFlash2 prefill context commits into one command graph per chunk with exact parity.
            let (t1_txt, t1_out) = {
                let mut req = GenerationRequest::from_prompt(prompt.as_str());
                req.max_tokens = Some(16);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                res.run(j);
                collect_stream(s)
            };
            assert_eq!(t1_out.generated_tokens, ref_out.generated_tokens);
            assert_eq!(
                t1_txt, ref_txt,
                "single-graph prefill + DFlash2 greedy parity mismatch"
            );
            assert!(
                res.single_graph_prefill_chunks >= 1,
                "expected single-graph prefill chunks"
            );
            assert!(
                res.speculator
                    .as_ref()
                    .expect("speculator")
                    .single_graph_prefill_commit_count
                    >= 1,
                "expected DFlash2 prefill context commit folded inside single target graph"
            );
            assert!(
                res.gpu_state_capture_checkpoints >= 1,
                "expected prefix checkpoint captured via GPU state capture"
            );
            // Under Normal VM pressure (`W4-A`), pooled sessions retain warm IOGPU
            // page tables across turns; explicitly releasing non-resident pages
            // (as `on_memory_pressure` does under Warn/Critical) returns all pages
            // back to the shared paged QSA pool cleanly.
            let pool_warm_t1 = res.model.qsa_kv_pool_stats();
            assert!(
                pool_warm_t1.used_pages >= 1,
                "pooled session should retain warm pages under Normal pressure"
            );
            for sess in &mut res.free_sessions {
                sess.release_non_resident_pages();
            }
            let pool_after_t1 = res.model.qsa_kv_pool_stats();
            assert_eq!(pool_after_t1.used_pages, 0);
            assert!(pool_after_t1.free_pages >= 1);
            assert!(
                !res.model.has_active_ple_readahead(),
                "no stale cross-chunk PLE read-ahead may remain after final chunk"
            );

            // Turn 2: prefix-cache continuation restores GPU-captured checkpoint + DFlash2 context
            // and recycles pages from the shared QSA paged pool with exact greedy parity!
            let turn2_prompt = format!("{prompt} follow_up_suffix");
            let (ref2_txt, ref2_out) = {
                let mut req = GenerationRequest::from_prompt(turn2_prompt.as_str());
                req.max_tokens = Some(12);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                baseline_res.run(j);
                collect_stream(s)
            };
            let (t2_txt, t2_out) = {
                let mut req = GenerationRequest::from_prompt(turn2_prompt.as_str());
                req.max_tokens = Some(12);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                res.run(j);
                collect_stream(s)
            };
            assert_eq!(t2_out.generated_tokens, ref2_out.generated_tokens);
            assert_eq!(
                t2_txt, ref2_txt,
                "prefix-cached turn 2 after GPU state capture + single-graph DFlash2 commit mismatch"
            );
            assert!(
                t2_out.cached_tokens > 0,
                "expected prefix-cache hit from GPU-captured checkpoint on turn 2"
            );
            for sess in &mut res.free_sessions {
                sess.release_non_resident_pages();
            }
            let pool_after_t2 = res.model.qsa_kv_pool_stats();
            assert_eq!(pool_after_t2.used_pages, 0);
            assert!(
                pool_after_t2.recycled_allocations >= 1,
                "expected turn 2 to recycle freed QSA KV pages from turn 1"
            );

            // 3. Direct multi-chunk `forward_prefill_with_graph` + cross-chunk PLE read-ahead
            //    cancellation check: chunk 0 schedules chunk 1 read-ahead, chunk 1 consumes it,
            //    and explicit cancel clears any pending/active read-ahead cleanly.
            {
                let tokens = res.tokenizer.encode(prompt.as_str()).unwrap();
                let split = tokens.len() / 2;
                let mut sess_single = res.model.create_session(256).unwrap();
                let mut sess_ref = res.model.create_session(256).unwrap();

                let ref_logits = res
                    .model
                    .forward_prefill_last(&mut sess_ref, &tokens, None, None)
                    .unwrap();

                res.model
                    .schedule_next_chunk_ple_readahead(&tokens[split..]);
                let mid_logits = res
                    .model
                    .forward_prefill_with_graph(
                        &mut sess_single,
                        &tokens[..split],
                        None,
                        None,
                        false,
                        None,
                        |_| Ok(()),
                    )
                    .unwrap();
                assert!(
                    mid_logits.is_none(),
                    "intermediate chunk must skip lm_head and return None logits"
                );
                assert!(
                    res.model.has_active_ple_readahead(),
                    "chunk 0 must launch async PLE read-ahead for chunk 1"
                );
                let final_logits = res
                    .model
                    .forward_prefill_with_graph(
                        &mut sess_single,
                        &tokens[split..],
                        None,
                        None,
                        true,
                        None,
                        |_| Ok(()),
                    )
                    .unwrap()
                    .expect("final chunk must return logits");
                assert!(!res.model.has_active_ple_readahead());
                assert_eq!(final_logits.len(), ref_logits.len());
                let max_diff = final_logits
                    .iter()
                    .zip(ref_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-3,
                    "single-graph chunked prefill with PLE read-ahead diverged from reference: max_diff={max_diff}"
                );

                // Cancel check on abort path.
                res.model.schedule_next_chunk_ple_readahead(&tokens[..4]);
                res.model.cancel_ple_chunk_readahead();
                assert!(!res.model.has_active_ple_readahead());
            }

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&draft_dir);
        }

        #[test]
        fn qwen4_gpu_int8_ckpt_async_admit_and_hardware_step_calibration() {
            let dir = build_synthetic_qwen4_checkpoint_ex("gpu_int8_target", 128, true);
            let draft_dir = temp_dir("gpu_int8_draft");
            write_synthetic_qwen4_dflash2_drafter(&draft_dir, 128, 128, &[0, 1], 2400);

            let pcfg = PrefixCacheConfig {
                page_size: 8,
                gdn_chunk: 1,
                hot_bytes: 32 * 1024 * 1024,
                ttl_ms: 60_000,
                admission_session_bytes: 32 * 1024 * 1024,
                admission_total_bytes: 64 * 1024 * 1024,
                salt: "qwen4-gpu-i8-ckpt".to_string(),
                cold_dir: None,
                cold_disk_quota: None,
            };
            let mut cfg = base_engine_config(Some(pcfg));
            cfg.context = 256;
            cfg.max_concurrency = 2;
            cfg.kv_format = metal::kv_pool::KvFormat::Int8;
            cfg.speculative = Some(SpeculativeConfig::new(&draft_dir));

            let opts = EngineOpenOptions {
                cached_state_format: CachedStateFormat::Int8,
                ..EngineOpenOptions::default()
            };
            let mut res = load_qwen4_resident(
                &dir,
                &cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                opts,
            )
            .expect("load INT8-cached Qwen4Resident");

            assert!(
                res.capture_slot_pool
                    .first()
                    .is_some_and(|slot| slot.gpu_cap.is_gdn_i8() && slot.drafter_cap.is_some()),
                "CachedStateFormat::Int8 must allocate pooled GPU INT8 GDN + drafter state capture"
            );

            // 1. Run startup warmup explicitly (synthetic model has < 16 layers)
            //    and verify hardware-calibrated c=1 and c=2 step curves are seeded.
            let warmup_t0 = Instant::now();
            res.warmup_speculative_pipelines();
            let warmup_ms = warmup_t0.elapsed().as_secs_f64() * 1_000.0;
            assert!(warmup_ms.is_finite() && warmup_ms >= 0.0);
            {
                let spec = res.speculator.as_ref().expect("speculator loaded");
                let c1 = spec
                    .verify_budget_pair
                    .measured_step_curve(1)
                    .expect("startup warmup must seed c=1 hardware step curve");
                let c2 = spec
                    .verify_budget_pair
                    .measured_step_curve(2)
                    .expect("startup warmup must seed c=2 hardware step curve");
                assert!(c1.base_step_ms > 0.0 && c1.anchors.len() >= 3);
                assert!(
                    c2.base_step_ms > 0.0 && c2.anchors.len() >= 5,
                    "c=2 startup probes must cover {{4, 8, 16, 24, 32}}, got {:?}",
                    c2.anchors
                );
            }

            // 2. Turn 1 captures GPU INT8 GDN checkpoint asynchronously off the
            //    scheduler thread; Turn 2 arrives via async admission worker,
            //    drains the queued checkpoint, hits prefix cache, and restores
            //    GDN directly on GPU.
            let prompt = "gpu_int8_prefix_0123456789_abcdefghijklmnopqrstuvwxyz_".repeat(3);
            let (_t1_txt, t1_out) = {
                let mut req = GenerationRequest::from_prompt(prompt.as_str());
                req.max_tokens = Some(6);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                res.run(j);
                collect_stream(s)
            };
            assert_eq!(t1_out.generated_tokens, 6);
            assert!(
                res.gpu_state_capture_checkpoints >= 1,
                "turn 1 must capture checkpoint through GPU INT8 state capture"
            );
            assert!(
                res.async_gpu_ckpt_handoffs >= 1,
                "turn 1 must hand off GPU capture handle asynchronously to ckpt_worker"
            );

            let turn2_prompt = format!("{prompt} async_admit_tail");
            let mut req2 = GenerationRequest::from_prompt(turn2_prompt.as_str());
            req2.max_tokens = Some(6);
            req2.ignore_eos = true;
            let (j2, s2) = test_job_pair(req2);
            assert!(
                matches!(
                    res.enqueue_async_admission(j2),
                    AsyncAdmitEnqueueOutcome::Queued
                ),
                "background admission worker must accept text request"
            );
            let prepared = match res.admit_worker.recv() {
                Some(AsyncAdmitOutput::Ready(p)) => *p,
                _ => panic!("expected prepared admission from background worker"),
            };
            assert!(
                prepared.maybe_hit.is_some(),
                "async admission must observe turn-1 GPU INT8 checkpoint"
            );
            let pre2 = res
                .attach_prepared_job(prepared, false)
                .expect("attach prepared job with GPU INT8 restore");
            assert!(
                pre2.cached_tokens > 0,
                "expected GPU INT8 prefix-cache restore hit, got 0"
            );
            assert!(
                res.model.has_active_ple_readahead(),
                "admission must launch chunk-0 PLE read-ahead for uncached suffix"
            );
            let mut intake = ContinuousIntake::empty();
            let mut cur_pre = Some(pre2);
            let mut lane_opt = None;
            while let Some(pre) = cur_pre.take() {
                match res.step_prefill_slot(pre, false, &mut intake) {
                    PrefillStepOutcome::StillPrefilling(next) => cur_pre = Some(*next),
                    PrefillStepOutcome::ReadyToDecode(lane) => lane_opt = Some(*lane),
                    other => panic!(
                        "unexpected prefill outcome: {}",
                        matches!(other, PrefillStepOutcome::Aborted)
                    ),
                }
            }
            let mut active = vec![lane_opt.expect("ready to decode")];
            while !active.is_empty() {
                res.step_decode_lanes(&mut active, &mut intake);
            }
            let (_t2_txt, t2_out) = collect_stream(s2);
            assert_eq!(t2_out.generated_tokens, 6);
            assert!(t2_out.cached_tokens > 0);
            if let Some(worker) = &res.ckpt_worker {
                worker.wait_idle();
            }
            res.drain_returned_capture_slots();
            assert_eq!(
                res.capture_slot_pool.len(),
                res.capture_slots_allocated,
                "all allocated GPU capture slots must return cleanly to the free pool"
            );

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&draft_dir);
        }

        #[test]
        fn qwen4_ttst_runs_token2_decode_before_waiting_prefill_chunk() {
            assert!(should_break_prefill_for_first_decode([1]));
            assert!(should_break_prefill_for_first_decode([4, 1]));
            assert!(!should_break_prefill_for_first_decode([2, 5]));
            assert!(!should_break_prefill_for_first_decode(std::iter::empty()));

            let dir = build_synthetic_qwen4_checkpoint_with_hidden("ttst_order", 128);
            let mut cfg = base_engine_config(None);
            cfg.context = 2560;
            cfg.max_concurrency = 2;

            let mut res = load_qwen4_resident(
                &dir,
                &cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                EngineOpenOptions::default(),
            )
            .expect("load Qwen4Resident for TTST ordering test");

            // Two prompts whose sum exceeds `PREFILL_COLD_CHUNK_ROWS (2048)` so they do not
            // coalesce into `step_short_prefill_batch`. Req A is slightly shorter so SRPT
            // prefills Req A first while Req B waits.
            let prompt_a = "alpha_beta_gamma_delta_0123456789_".repeat(31);
            let prompt_b = "epsilon_zeta_eta_theta_9876543210_".repeat(34);
            let mut req_a = GenerationRequest::from_prompt(prompt_a);
            req_a.max_tokens = Some(4);
            req_a.ignore_eos = true;
            let mut req_b = GenerationRequest::from_prompt(prompt_b);
            req_b.max_tokens = Some(4);
            req_b.ignore_eos = true;

            let (job_a, stream_a) = test_job_pair(req_a);
            let (job_b, stream_b) = test_job_pair(req_b);
            let mut intake = ContinuousIntake::empty();
            res.run_continuous(vec![job_a, job_b], &mut intake);

            let (_txt_a, out_a) = collect_stream(stream_a);
            let (_txt_b, out_b) = collect_stream(stream_b);
            assert_eq!(out_a.generated_tokens, 4);
            assert_eq!(out_b.generated_tokens, 4);

            // Prove Req A transitioned to ReadyToDecode and IMMEDIATELY ran Token 2
            // decode BEFORE waiting Req B's prefill chunk executed!
            assert!(
                res.sched_trace.len() >= 3,
                "expected at least 3 scheduler trace events, got {:?}",
                res.sched_trace
            );
            assert_eq!(
                &res.sched_trace[..2],
                &["prefill_ready", "decode"],
                "scheduler must run Token 2 decode for Req A immediately after ReadyToDecode \
                 before scheduling waiting Req B's prefill; trace={:?}",
                res.sched_trace
            );

            // Also verify `time_debt` is credited when transitioning from empty
            // `active_lanes` into `ReadyToDecode` via `step_prefill_slot`.
            res.time_debt.drop_if_uncontended(false);
            assert!(!res.time_debt.owes_decode());
            let mut req_c = GenerationRequest::from_prompt("single_debt_credit_check_0123456789");
            req_c.max_tokens = Some(3);
            req_c.ignore_eos = true;
            let (job_c, stream_c) = test_job_pair(req_c);
            let pre_c = res.admit_job(job_c).expect("admit single job");
            let outcome = res.step_prefill_slot(pre_c, false, &mut intake);
            assert!(
                res.time_debt.owes_decode(),
                "transitioning into ReadyToDecode must credit time_debt even when has_active_decode was false"
            );
            let PrefillStepOutcome::ReadyToDecode(lane_c) = outcome else {
                panic!("expected ReadyToDecode for max_tokens=3 request");
            };
            let mut active = vec![*lane_c];
            while !active.is_empty() {
                res.step_decode_lanes(&mut active, &mut intake);
            }
            let (_txt_c, out_c) = collect_stream(stream_c);
            assert_eq!(out_c.generated_tokens, 3);

            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn qwen4_auto_hot_budget_caps_8k_and_scales_128k_honoring_overrides() {
            const MIB: usize = 1024 * 1024;
            const GIB: usize = 1024 * MIB;
            let uma_remaining_64g = 30 * GIB;

            // 8K ctx, c=8 Int8 (~110 MiB/ckpt) -> 9 * 110 MiB = 990 MiB (well below 7.4 GiB!).
            let cap_8k_c8 = qwen4_auto_hot_budget_bytes(110 * MIB, 8, uma_remaining_64g);
            assert_eq!(cap_8k_c8, 9 * 110 * MIB);

            // 8K ctx, c=1 (~110 MiB/ckpt) -> floors to 512 MiB.
            let cap_8k_c1 = qwen4_auto_hot_budget_bytes(110 * MIB, 1, uma_remaining_64g);
            assert_eq!(cap_8k_c1, 512 * MIB);

            // 128K ctx, c=8 (~1.5 GiB/ckpt) -> clamped to uma_remaining / 4 (7.5 GiB).
            let cap_128k_c8 = qwen4_auto_hot_budget_bytes(1536 * MIB, 8, uma_remaining_64g);
            assert_eq!(cap_128k_c8, uma_remaining_64g / QWEN4_UMA_HOT_CACHE_DIVISOR);

            // Constrained UMA headroom (`1 GiB`) -> capped by `uma_remaining / 4 = 256 MiB`.
            let cap_tight = qwen4_auto_hot_budget_bytes(110 * MIB, 8, GIB);
            assert_eq!(cap_tight, 256 * MIB);

            // Auto (`hot_bytes == 0`) uses `cap_8k_c8`; explicit smaller override (`32 MiB`) is honored.
            let auto_cfg = PrefixCacheConfig {
                page_size: 32,
                gdn_chunk: 1,
                hot_bytes: 0,
                ttl_ms: 60_000,
                admission_session_bytes: GIB as u64,
                admission_total_bytes: (2 * GIB) as u64,
                salt: "auto".to_string(),
                cold_dir: None,
                cold_disk_quota: None,
            };
            assert_eq!(
                resolve_qwen4_prefix_budget_bytes(&auto_cfg, Some(cap_8k_c8)),
                cap_8k_c8
            );
            let mut explicit_cfg = auto_cfg;
            explicit_cfg.hot_bytes = (32 * MIB) as u64;
            assert_eq!(
                resolve_qwen4_prefix_budget_bytes(&explicit_cfg, Some(cap_8k_c8)),
                32 * MIB
            );
        }

        #[test]
        fn qwen4_s1_s4_c4_calibration_2_capture_slots_early_max_tokens1_and_suffix_batching() {
            let dir = build_synthetic_qwen4_checkpoint_ex("s1_s4_target", 128, true);
            let draft_dir = temp_dir("s1_s4_draft");
            write_synthetic_qwen4_dflash2_drafter(&draft_dir, 128, 128, &[0, 1], 2400);

            let pcfg = PrefixCacheConfig {
                page_size: 8,
                gdn_chunk: 1,
                hot_bytes: 64 * 1024 * 1024,
                ttl_ms: 60_000,
                admission_session_bytes: 64 * 1024 * 1024,
                admission_total_bytes: 128 * 1024 * 1024,
                salt: "qwen4-s1-s4".to_string(),
                cold_dir: None,
                cold_disk_quota: None,
            };
            let mut cfg = base_engine_config(Some(pcfg));
            cfg.context = 1024;
            cfg.max_concurrency = 4;
            cfg.kv_format = metal::kv_pool::KvFormat::Int8;
            cfg.speculative = Some(SpeculativeConfig::new(&draft_dir));

            let opts = EngineOpenOptions {
                cached_state_format: CachedStateFormat::Int8,
                ..EngineOpenOptions::default()
            };
            let mut res = load_qwen4_resident(
                &dir,
                &cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                opts,
            )
            .expect("load Qwen4Resident for S1+S4 test");

            // 1. S4.1: Startup must pre-allocate 2 GPU capture slots when prefix cache is enabled.
            assert_eq!(
                res.capture_slots_allocated, 2,
                "startup must pre-allocate 2 capture slots for multi-checkpoint prefills"
            );
            assert_eq!(res.capture_slot_pool.len(), 2);

            // 2. S1.3: Startup warmup at max_concurrency=4 must calibrate c=1,2,3,4
            //    and release temporary sessions back to the idle pool floor.
            let idle_sessions_before = res.free_sessions.len();
            res.warmup_speculative_pipelines();
            assert!(
                res.free_sessions.len() <= idle_sessions_before.max(1),
                "c=4 warmup must release temporary sessions above idle floor ({idle_sessions_before}), got {}",
                res.free_sessions.len()
            );
            {
                let spec = res.speculator.as_ref().expect("speculator loaded");
                let c3 = spec
                    .verify_budget_pair
                    .measured_step_curve(3)
                    .expect("c=4 warmup must seed c=3 curve");
                let c4 = spec
                    .verify_budget_pair
                    .measured_step_curve(4)
                    .expect("c=4 warmup must seed c=4 curve");
                assert!(c3.base_step_ms > 0.0 && c3.anchors.len() >= 4);
                assert!(
                    c4.base_step_ms > 0.0 && c4.anchors.len() >= 4,
                    "c=4 warmup probes must cover {{8, 16, 24, 32}}, got {:?}",
                    c4.anchors
                );
            }

            // 3. S4.1 + S4.3: Prime with `max_tokens = Some(1)` (early Token-0 emit +
            //    async GPU checkpoint handoff), then verify Turn 2 hits the cached
            //    prefix via zero-clone in-graph INT8 GDN restore (`has_pending_i8_gdn_restore`).
            let shared_prefix = "s1_s4_shared_prefix_0123456789_".repeat(5);
            let (_prime_txt, prime_out) = {
                let mut req = GenerationRequest::from_prompt(shared_prefix.as_str());
                req.max_tokens = Some(1);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                res.run(j);
                collect_stream(s)
            };
            assert_eq!(prime_out.generated_tokens, 1);
            assert!(
                prime_out.cache_creation_tokens > 0,
                "max_tokens=1 early-emit prefill must report positive cache_creation_tokens"
            );

            // 4. S4.4: Two concurrent multi-turn suffixes with `rem > 256` (`~320` rows each,
            //    `sum <= 2048`) must batch into `step_short_prefill_batch` (`prefill_batch_ready`)
            //    and match sequential 1x output bit-for-bit.
            let suffix_a = format!("{shared_prefix}{}", "suffix_alpha_0123456789_".repeat(13));
            let suffix_b = format!("{shared_prefix}{}", "suffix_bravo_9876543210_".repeat(13));
            let mut req_a = GenerationRequest::from_prompt(suffix_a);
            req_a.max_tokens = Some(4);
            req_a.ignore_eos = true;
            let mut req_b = GenerationRequest::from_prompt(suffix_b);
            req_b.max_tokens = Some(4);
            req_b.ignore_eos = true;

            // Ground-truth sequential 1x reference without prefix cache.
            let (ref_a, ref_b) = {
                let mut cfg_ref = base_engine_config(None);
                cfg_ref.context = 1024;
                cfg_ref.max_concurrency = 1;
                cfg_ref.kv_format = metal::kv_pool::KvFormat::Int8;
                let eng = Engine::open(&dir, cfg_ref).unwrap();
                let (ta, oa) = collect_stream(eng.submit(req_a.clone()).unwrap());
                let (tb, ob) = collect_stream(eng.submit(req_b.clone()).unwrap());
                assert_eq!(oa.generated_tokens, 4);
                assert_eq!(ob.generated_tokens, 4);
                eng.shutdown();
                (ta, tb)
            };

            res.sched_trace.clear();
            let (ja, sa) = test_job_pair(req_a);
            let (jb, sb) = test_job_pair(req_b);
            res.run_group(vec![ja, jb]);
            let (got_a, out_a) = collect_stream(sa);
            let (got_b, out_b) = collect_stream(sb);
            assert!(
                out_a.cached_tokens > 0 && out_b.cached_tokens > 0,
                "both multi-turn suffixes must hit the max_tokens=1 primed prefix cache"
            );
            assert!(
                res.sched_trace.contains(&"prefill_batch_ready"),
                "concurrent suffixes with rem > 256 and sum(rem) <= 2048 must batch via step_short_prefill_batch; trace={:?}",
                res.sched_trace
            );
            assert_eq!(
                got_a, ref_a,
                "batched suffix A must match 1x reference bit-for-bit"
            );
            assert_eq!(
                got_b, ref_b,
                "batched suffix B must match 1x reference bit-for-bit"
            );

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&draft_dir);
        }

        #[test]
        fn parse_disable_draft_ahead_env_defaults_enabled_and_honors_opt_out() {
            assert!(!parse_disable_draft_ahead_env(None));
            assert!(!parse_disable_draft_ahead_env(Some("")));
            assert!(!parse_disable_draft_ahead_env(Some("0")));
            assert!(!parse_disable_draft_ahead_env(Some("false")));
            assert!(parse_disable_draft_ahead_env(Some("1")));
            assert!(parse_disable_draft_ahead_env(Some("true")));
            assert!(parse_disable_draft_ahead_env(Some("TRUE")));
            assert!(parse_disable_draft_ahead_env(Some("yes")));
            assert!(parse_disable_draft_ahead_env(Some("on")));
        }

        #[test]
        fn qwen4_w4_merge_s6_draft_ahead_s7a_zero_split_and_bf16_commit_parity() {
            let dir = build_synthetic_qwen4_checkpoint_ex("w4_merge_part2", 128, true);
            let draft_dir = temp_dir("w4_merge_part2_draft");
            write_synthetic_qwen4_dflash2_drafter(&draft_dir, 128, 128, &[0, 1], 2400);

            let pcfg = PrefixCacheConfig {
                page_size: 8,
                gdn_chunk: 1,
                hot_bytes: 32 * 1024 * 1024,
                ttl_ms: 60_000,
                admission_session_bytes: 32 * 1024 * 1024,
                admission_total_bytes: 64 * 1024 * 1024,
                salt: "qwen4-w4-merge-part2".to_string(),
                cold_dir: None,
                cold_disk_quota: None,
            };
            let mut base_cfg = base_engine_config(Some(pcfg));
            base_cfg.context = 512;
            base_cfg.max_concurrency = 2;
            base_cfg.kv_format = metal::kv_pool::KvFormat::Int8;

            let mut spec_cfg = base_cfg.clone();
            spec_cfg.speculative = Some(SpeculativeConfig::new(&draft_dir));

            // Prompt with non-page-aligned length so BOTH an interior page-aligned
            // `stable_tail` checkpoint and the final `prompt_len` checkpoint are
            // planned within ONE `<= 2048`-row chunk (`S7a`) and both remain hot
            // in prefix cache (`!prompt_len.is_multiple_of(page_size)`).
            let prompt = format!(
                "{}tail",
                "w4_merge_s7a_zero_split_prefix_0123456789_".repeat(4)
            );

            let mut baseline_res = load_qwen4_resident(
                &dir,
                &base_cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                EngineOpenOptions::default(),
            )
            .unwrap();
            let (ref_txt, ref_out) = {
                let mut req = GenerationRequest::from_prompt(prompt.as_str());
                req.max_tokens = Some(20);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                baseline_res.run(j);
                collect_stream(s)
            };
            assert_eq!(ref_out.generated_tokens, 20);

            // 1. S7a zero-split multi-checkpoint prefill + S6 `draft_ahead` enabled:
            //    verify 1 unsplit forward chunk captures >= 2 GPU checkpoints,
            //    launches + continues `draft_ahead` across decode cycles, and matches
            //    plain baseline 100.0% bit-for-bit.
            let mut res_da = load_qwen4_resident(
                &dir,
                &spec_cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                EngineOpenOptions::default(),
            )
            .unwrap();
            res_da
                .speculator
                .as_mut()
                .expect("speculator")
                .draft_ahead_override = Some(true);

            let chunks_before = res_da.single_graph_prefill_chunks;
            let ckpts_before = res_da.gpu_state_capture_checkpoints;
            let (da_txt, da_out) = {
                let mut req = GenerationRequest::from_prompt(prompt.as_str());
                req.max_tokens = Some(20);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                res_da.run(j);
                collect_stream(s)
            };
            assert_eq!(da_out.generated_tokens, 20);
            assert_eq!(
                da_txt, ref_txt,
                "S6 draft_ahead + S7a greedy parity mismatch"
            );
            assert_eq!(
                res_da.single_graph_prefill_chunks - chunks_before,
                1,
                "S7a zero-split must capture interior + final checkpoints in ONE forward chunk"
            );
            assert!(
                res_da.gpu_state_capture_checkpoints - ckpts_before >= 2,
                "S7a zero-split must capture both interior and final checkpoints on GPU, got {}",
                res_da.gpu_state_capture_checkpoints - ckpts_before
            );
            {
                let spec = res_da.speculator.as_ref().expect("speculator");
                assert!(
                    spec.draft_ahead_launch_count >= 2,
                    "expected S6 draft_ahead CB2 launches, got {}",
                    spec.draft_ahead_launch_count
                );
                assert!(
                    spec.draft_ahead_continue_count >= 1,
                    "expected S6 draft_ahead CB0 continuations, got {}",
                    spec.draft_ahead_continue_count
                );
                assert!(
                    spec.draft_ahead.is_none(),
                    "completed request must settle and clear pending draft_ahead"
                );
            }

            // 2. Verify interior checkpoint + `M = 9..=16` `DrafterWeight::Bf16` fast
            //    commit path: build a continuation sharing the page-aligned interior
            //    prefix plus a 12-token uncached suffix (`9..=16`).
            if let Some(worker) = &res_da.ckpt_worker {
                worker.wait_idle();
            }
            let prompt_tokens = res_da.tokenizer.encode(prompt.as_str()).unwrap();
            let planned = plan_qwen4_checkpoint_depths(&prompt_tokens, &[], 0, 8, false, None);
            assert!(
                planned.len() >= 2,
                "expected at least 2 planned checkpoints for S7a test prompt, got {planned:?}"
            );
            let interior_depth = planned[0];
            assert!(interior_depth < prompt_tokens.len());
            let interior_text = res_da
                .tokenizer
                .decode_bytes(&prompt_tokens[..interior_depth])
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .unwrap();
            let suffix_12 = format!("{interior_text} ab cd ef gh ij kl");
            let suffix_12_tokens = res_da.tokenizer.encode(&suffix_12).unwrap();
            let suffix_delta = suffix_12_tokens.len().saturating_sub(interior_depth);
            assert!(
                (9..=16).contains(&suffix_delta) || suffix_delta > 8,
                "expected uncached continuation suffix in 9..=16 range, got {suffix_delta}"
            );
            let (ref_s12_txt, ref_s12_out) = {
                let mut req = GenerationRequest::from_prompt(suffix_12.as_str());
                req.max_tokens = Some(12);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                baseline_res.run(j);
                collect_stream(s)
            };
            let (got_s12_txt, got_s12_out) = {
                let mut req = GenerationRequest::from_prompt(suffix_12.as_str());
                req.max_tokens = Some(12);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                res_da.run(j);
                collect_stream(s)
            };
            assert!(
                got_s12_out.cached_tokens >= interior_depth,
                "continuation must hit S7a in-loop interior checkpoint ({interior_depth}), got {}",
                got_s12_out.cached_tokens
            );
            assert_eq!(got_s12_out.generated_tokens, ref_s12_out.generated_tokens);
            assert_eq!(
                got_s12_txt, ref_s12_txt,
                "S7a interior checkpoint + 9..=16 Bf16 commit greedy parity mismatch"
            );

            // 3. Verify `draft_ahead` opt-out (`draft_ahead_override = Some(false)`) produces
            //    0 launches/continuations and matches `draft_ahead` ON bit-for-bit.
            let mut res_off = load_qwen4_resident(
                &dir,
                &spec_cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                EngineOpenOptions::default(),
            )
            .unwrap();
            res_off
                .speculator
                .as_mut()
                .expect("speculator")
                .draft_ahead_override = Some(false);
            let (off_txt, off_out) = {
                let mut req = GenerationRequest::from_prompt(prompt.as_str());
                req.max_tokens = Some(20);
                req.ignore_eos = true;
                let (j, s) = test_job_pair(req);
                res_off.run(j);
                collect_stream(s)
            };
            assert_eq!(off_out.generated_tokens, 20);
            assert_eq!(off_txt, da_txt, "S6 draft_ahead ON vs OFF mismatch");
            {
                let spec = res_off.speculator.as_ref().expect("speculator");
                assert_eq!(spec.draft_ahead_launch_count, 0);
                assert_eq!(spec.draft_ahead_continue_count, 0);
            }

            // 4. Verify S6 rollback safety on c=2 staggered lane exit (Lane 0 finishes
            //    early while Lane 1 continues) + stop-string truncation.
            let prompt_b = "w4_merge_c2_lane_b_prompt_9876543210_".repeat(3);
            let mut req_a = GenerationRequest::from_prompt(prompt.as_str());
            req_a.max_tokens = Some(6);
            req_a.ignore_eos = true;
            let mut req_b = GenerationRequest::from_prompt(prompt_b.as_str());
            req_b.max_tokens = Some(16);
            req_b.ignore_eos = true;
            let (ref_a_txt, _) = {
                let (j, s) = test_job_pair(req_a.clone());
                baseline_res.run(j);
                collect_stream(s)
            };
            let (ref_b_txt, _) = {
                let (j, s) = test_job_pair(req_b.clone());
                baseline_res.run(j);
                collect_stream(s)
            };
            let rollbacks_before = res_da
                .speculator
                .as_ref()
                .expect("speculator")
                .draft_ahead_rollback_count;
            let (ja, sa) = test_job_pair(req_a);
            let (jb, sb) = test_job_pair(req_b);
            res_da.run_group(vec![ja, jb]);
            let (got_a_txt, out_a) = collect_stream(sa);
            let (got_b_txt, out_b) = collect_stream(sb);
            assert_eq!(out_a.generated_tokens, 6);
            assert_eq!(out_b.generated_tokens, 16);
            assert_eq!(got_a_txt, ref_a_txt, "c=2 staggered lane A parity mismatch");
            assert_eq!(got_b_txt, ref_b_txt, "c=2 staggered lane B parity mismatch");
            assert!(
                res_da
                    .speculator
                    .as_ref()
                    .expect("speculator")
                    .draft_ahead_rollback_count
                    > rollbacks_before,
                "staggered lane exit must trigger clean draft_ahead rollback"
            );

            // Stop-string truncation rollback parity vs `draft_ahead` OFF.
            if let Some(stop_slice) = da_txt.get(..da_txt.len().min(6)).filter(|s| !s.is_empty()) {
                let mut stop_req = GenerationRequest::from_prompt(prompt.as_str());
                stop_req.max_tokens = Some(20);
                stop_req.ignore_eos = true;
                stop_req.stop = Some(vec![stop_slice.to_string()]);
                let (stop_da_txt, stop_da_out) = {
                    let (j, s) = test_job_pair(stop_req.clone());
                    res_da.run(j);
                    collect_stream(s)
                };
                let (stop_off_txt, stop_off_out) = {
                    let (j, s) = test_job_pair(stop_req);
                    res_off.run(j);
                    collect_stream(s)
                };
                assert_eq!(stop_da_out.finish_reason, stop_off_out.finish_reason);
                assert_eq!(
                    stop_da_txt, stop_off_txt,
                    "stop-string truncation with draft_ahead must match draft_ahead OFF"
                );
            }

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&draft_dir);
        }

        #[test]
        fn s7a_lcp_leader_upgrades_waiting_followers_on_completed_immediately_and_ready_to_decode()
        {
            // Verify the exact `has_matching_prefix_overlap` contract used by
            // `upgrade_lcp_followers_after_leader`: an `anchor + 1`-token probe
            // matches an in-flight `anchor`-token checkpoint, whereas an `anchor`-
            // token slice would fail (`max_reusable = anchor - 1 < anchor`).
            let page_size = 8usize;
            let probe_tokens: Vec<u32> = (1u32..=161).collect();
            assert!(has_matching_prefix_overlap(
                &probe_tokens[..160],
                &probe_tokens[..161],
                page_size,
                160 - page_size,
            ));
            assert!(!has_matching_prefix_overlap(
                &probe_tokens[..160],
                &probe_tokens[..160],
                page_size,
                160 - page_size,
            ));

            let dir = build_synthetic_qwen4_checkpoint_ex("w4_5_s7a_lcp_upgrade", 128, true);
            let pcfg = PrefixCacheConfig {
                page_size,
                gdn_chunk: 1,
                hot_bytes: 32 * 1024 * 1024,
                ttl_ms: 60_000,
                admission_session_bytes: 32 * 1024 * 1024,
                admission_total_bytes: 64 * 1024 * 1024,
                salt: "qwen4-w4-5-s7a-lcp".to_string(),
                cold_dir: None,
                cold_disk_quota: None,
            };
            let mut cfg = base_engine_config(Some(pcfg));
            cfg.context = 512;
            cfg.max_concurrency = 4;
            cfg.kv_format = metal::kv_pool::KvFormat::Int8;

            let mut res = load_qwen4_resident(
                &dir,
                &cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                EngineOpenOptions::default(),
            )
            .unwrap();

            // Build deterministic token-exact prompts:
            // - `base`: page-aligned prefix (`>= 4 * page_size = 32` tokens)
            // - `turn1`: `base + shared_mid + tail1` (`shared_mid >= 4 * page_size` so
            //   `find_lcp_anchor` discovers `lcp_anchor = aligned(base + shared_mid)`)
            // - 3 concurrent `turn2` branches sharing `base + shared_mid` with unique suffixes
            let base_prompt = "w45_base_prefix_0123456789_".repeat(5);
            let shared_mid = "w45_shared_branch_middle_9876543210_".repeat(6);
            let turn1_prompt = format!(
                "{base_prompt}{shared_mid}{}",
                "w45_turn1_tail_aaaa_".repeat(5)
            );
            let branch_a = format!(
                "{base_prompt}{shared_mid}{}",
                "w45_branch_alpha_1111_".repeat(4)
            );
            let branch_b = format!(
                "{base_prompt}{shared_mid}{}",
                "w45_branch_bravo_2222_".repeat(4)
            );
            let branch_c = format!(
                "{base_prompt}{shared_mid}{}",
                "w45_branch_charlie_3333_".repeat(4)
            );

            let base_tokens = res.tokenizer.encode(&base_prompt).unwrap();
            let turn1_tokens = res.tokenizer.encode(&turn1_prompt).unwrap();
            let branch_a_tokens = res.tokenizer.encode(&branch_a).unwrap();
            let base_aligned = ((base_tokens.len() - 1) / page_size) * page_size;
            let lcp = common_prefix_len(&turn1_tokens, &branch_a_tokens);
            let expected_anchor = (lcp / page_size) * page_size;
            assert!(
                base_aligned >= page_size * MIN_QWEN4_CHECKPOINT_PAGES
                    && expected_anchor >= base_aligned + page_size * LCP_ANCHOR_MIN_GAIN_PAGES
                    && branch_a_tokens.len() > expected_anchor,
                "invalid synthetic LCP geometry: base_aligned={base_aligned}, expected_anchor={expected_anchor}, branch_len={}",
                branch_a_tokens.len()
            );

            // Helper to prime `base` + `turn1` into a fresh resident so all 3 `turn2`
            // requests match `base` (`base_tokens.len()`) and discover `lcp_anchor = expected_anchor`.
            let prime_resident = |resident: &mut Qwen4Resident| {
                for prompt in [&base_prompt, &turn1_prompt] {
                    let mut req = GenerationRequest::from_prompt(prompt.as_str());
                    req.max_tokens = Some(1);
                    req.ignore_eos = true;
                    let (j, s) = test_job_pair(req);
                    resident.run(j);
                    let _ = collect_stream(s);
                    if let Some(worker) = &resident.ckpt_worker {
                        worker.wait_idle();
                    }
                }
            };

            // Case 1: `max_tokens = Some(1)` -> S7a leader completes in ONE pass via
            // `PrefillStepOutcome::CompletedImmediately` and MUST upgrade both waiting
            // followers from `base_tokens.len()` to `expected_anchor` and batch them!
            prime_resident(&mut res);
            res.sched_trace.clear();
            let make_req = |prompt: &str, max_tokens: u32| {
                let mut r = GenerationRequest::from_prompt(prompt);
                r.max_tokens = Some(max_tokens);
                r.ignore_eos = true;
                r
            };
            let (ja1, sa1) = test_job_pair(make_req(&branch_a, 1));
            let (jb1, sb1) = test_job_pair(make_req(&branch_b, 1));
            let (jc1, sc1) = test_job_pair(make_req(&branch_c, 1));
            res.run_group(vec![ja1, jb1, jc1]);
            let (_, out_a1) = collect_stream(sa1);
            let (_, out_b1) = collect_stream(sb1);
            let (_, out_c1) = collect_stream(sc1);
            let cached_1 = [
                out_a1.cached_tokens,
                out_b1.cached_tokens,
                out_c1.cached_tokens,
            ];
            let upgraded_1 = cached_1.iter().filter(|&&c| c >= expected_anchor).count();
            assert_eq!(
                upgraded_1, 2,
                "CompletedImmediately S7a leader must upgrade both waiting followers to >= {expected_anchor}, got cached={cached_1:?}"
            );
            assert!(
                res.sched_trace.contains(&"prefill_batch_completed"),
                "upgraded max_tokens=1 followers after CompletedImmediately leader must coalesce into step_short_prefill_batch; trace={:?}",
                res.sched_trace
            );

            // Case 2: `max_tokens = Some(4)` -> S7a leader finishes prefill in ONE pass via
            // `PrefillStepOutcome::ReadyToDecode` and MUST upgrade both waiting followers
            // to `expected_anchor`, batch them, and match 1x greedy reference bit-for-bit!
            let mut res2 = load_qwen4_resident(
                &dir,
                &cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                EngineOpenOptions::default(),
            )
            .unwrap();
            prime_resident(&mut res2);
            res2.sched_trace.clear();
            let (ja2, sa2) = test_job_pair(make_req(&branch_a, 4));
            let (jb2, sb2) = test_job_pair(make_req(&branch_b, 4));
            let (jc2, sc2) = test_job_pair(make_req(&branch_c, 4));
            res2.run_group(vec![ja2, jb2, jc2]);
            let (txt_a2, out_a2) = collect_stream(sa2);
            let (txt_b2, out_b2) = collect_stream(sb2);
            let (txt_c2, out_c2) = collect_stream(sc2);
            let cached_2 = [
                out_a2.cached_tokens,
                out_b2.cached_tokens,
                out_c2.cached_tokens,
            ];
            let upgraded_2 = cached_2.iter().filter(|&&c| c >= expected_anchor).count();
            assert_eq!(
                upgraded_2, 2,
                "ReadyToDecode S7a leader must upgrade both waiting followers to >= {expected_anchor}, got cached={cached_2:?}"
            );
            assert!(
                res2.sched_trace.contains(&"prefill_batch_ready"),
                "upgraded followers after ReadyToDecode leader must coalesce into step_short_prefill_batch; trace={:?}",
                res2.sched_trace
            );

            // Greedy 1x parity check without prefix cache.
            let mut ref_cfg = base_engine_config(None);
            ref_cfg.context = 512;
            ref_cfg.max_concurrency = 1;
            ref_cfg.kv_format = metal::kv_pool::KvFormat::Int8;
            let mut ref_res = load_qwen4_resident(
                &dir,
                &ref_cfg,
                None,
                Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                EngineOpenOptions::default(),
            )
            .unwrap();
            for (label, prompt, got_txt) in [
                ("branch_a", &branch_a, &txt_a2),
                ("branch_b", &branch_b, &txt_b2),
                ("branch_c", &branch_c, &txt_c2),
            ] {
                let (j, s) = test_job_pair(make_req(prompt, 4));
                ref_res.run(j);
                let (ref_txt, ref_out) = collect_stream(s);
                assert_eq!(ref_out.generated_tokens, 4);
                assert_eq!(
                    got_txt, &ref_txt,
                    "{label} S7a LCP-upgraded batched output must match 1x greedy reference"
                );
            }

            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn qwen4_streamed_dflash2_1sync_linear_and_tree_parity_memory_gate_startup_log_and_hotset_v2(
        ) {
            use crate::expert_hotset::{
                ExpertHotsetProfile, LayerHotset, EXPERT_HOTSET_FILENAME, EXPERT_HOTSET_VERSION,
            };
            use crate::startup_log::ExpertResidencySummary;

            let dir = build_synthetic_qwen4_checkpoint_ex("streamed_dflash2_hotset", 128, true);
            let draft_dir = temp_dir("streamed_dflash2_hotset_draft");
            let cold_dir = temp_dir("streamed_dflash2_hotset_cold");
            write_synthetic_qwen4_dflash2_drafter(&draft_dir, 128, 128, &[0, 1], 2901);

            let weights = Qwen4Weights::open(&dir).expect("open synthetic qwen4 weights");
            let weights_digest = weights.weight_identity().to_string();
            let qcfg = weights.config().clone();
            let total_routed_bytes = weights
                .routed_expert_weight_bytes()
                .expect("routed expert bytes");
            let num_layers = qcfg.text.num_hidden_layers;
            let num_experts = qcfg.text.num_experts;
            let top_k = qcfg.text.num_experts_per_tok;
            // Tight cap fitting ~50% of routed experts across all layers -> forced Streamed.
            let tight_cap = (total_routed_bytes / 2).max(1);
            drop(weights);

            let make_cfg = |cold: Option<PathBuf>, salt: &str| {
                let pcfg = PrefixCacheConfig {
                    page_size: 16,
                    gdn_chunk: 1,
                    hot_bytes: 32 * 1024 * 1024,
                    ttl_ms: 60_000,
                    admission_session_bytes: 32 * 1024 * 1024,
                    admission_total_bytes: 64 * 1024 * 1024,
                    salt: salt.to_string(),
                    cold_disk_quota: cold.as_ref().map(|_| 32 * 1024 * 1024),
                    cold_dir: cold,
                };
                let mut cfg = base_engine_config(Some(pcfg));
                cfg.context = 512;
                cfg.max_concurrency = 2;
                cfg.speculative = Some(SpeculativeConfig {
                    enablement: spec::Enablement::Forced,
                    ..SpeculativeConfig::new(&draft_dir)
                });
                cfg
            };

            let prompt =
                "qwen4 streamed dflash2 1sync linear and tree parity test prompt 0123456789";
            let make_req = || {
                let mut r = GenerationRequest::from_prompt(prompt);
                r.max_tokens = Some(12);
                r.ignore_eos = true;
                r
            };

            // 1. ForceResident + cold_dir=Some(...) baseline:
            //    - `is_expert_streamed() == false`, `expert_hotset == None`
            //    - `ExpertResidencySummary::Resident`
            //    - Never writes `expert-hotset.json` even on Drop.
            let force_cfg = make_cfg(Some(cold_dir.clone()), "q4-force");
            let (force_text, force_gpu_total, force_cold_root) = {
                let mut res = load_qwen4_resident(
                    &dir,
                    &force_cfg,
                    None,
                    Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                    EngineOpenOptions::default()
                        .with_expert_residency(ExpertResidencyPolicy::ForceResident),
                )
                .expect("open ForceResident Qwen4 + DFlash2");
                assert!(!res.model.is_expert_streamed());
                assert!(res.model.is_fully_promoted_resident());
                assert!(
                    res.expert_hotset.is_none(),
                    "ForceResident must keep expert_hotset = None"
                );
                assert_eq!(
                    ExpertResidencySummary::from_residency_plan(res.model.residency_plan()),
                    ExpertResidencySummary::Resident
                );
                assert!(res.speculator.is_some(), "DFlash2 must be admitted");
                let gpu_total = res.model.resident_bytes().gpu_total();
                let root = res
                    .prefix_cache
                    .as_ref()
                    .and_then(|m| m.lock().unwrap().cold_root().map(Path::to_path_buf))
                    .expect("cold root");
                let (j, s) = test_job_pair(make_req());
                res.run(j);
                let (txt, out) = collect_stream(s);
                assert_eq!(out.generated_tokens, 12);
                assert!(
                    res.spec_1sync_steps > 0,
                    "ForceResident must execute DFlash2 1sync steps"
                );
                (txt, gpu_total, root)
            };
            assert!(
                !force_cold_root.join(EXPERT_HOTSET_FILENAME).exists(),
                "ForceResident must never create expert-hotset.json"
            );

            // 2. Auto + auto_expert_pool_cap_bytes + cold_dir=None:
            //    - Streamed with `expert_hotset == None`
            //    - Live `gpu_total()` strictly below ForceResident -> MemoryGate admits DFlash2
            //    - `StartupEntryLog` summary reports `Streamed { .. }`
            //    - DFlash2 1sync linear/tree produces 100.0% greedy parity vs ForceResident!
            let no_cold_cfg = make_cfg(None, "q4-nocold");
            {
                let mut res = load_qwen4_resident(
                    &dir,
                    &no_cold_cfg,
                    None,
                    Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                    EngineOpenOptions::default()
                        .with_expert_residency(ExpertResidencyPolicy::Auto)
                        .with_auto_expert_pool_cap_bytes(Some(tight_cap)),
                )
                .expect("open Auto-capped Streamed Qwen4 + DFlash2");
                assert!(res.model.is_expert_streamed());
                assert!(
                    !res.model.is_fully_promoted_resident(),
                    "capped streamed model must not be promoted"
                );
                assert!(
                    res.expert_hotset.is_none(),
                    "cold_dir=None must keep expert_hotset = None"
                );
                assert!(
                    matches!(
                        ExpertResidencySummary::from_residency_plan(res.model.residency_plan()),
                        ExpertResidencySummary::Streamed { .. }
                    ),
                    "StartupEntryLog summary must report Streamed"
                );
                let streamed_gpu_total = res.model.resident_bytes().gpu_total();
                assert!(
                    streamed_gpu_total < force_gpu_total,
                    "live streamed gpu_total ({streamed_gpu_total}) must be smaller than ForceResident ({force_gpu_total})"
                );
                assert!(
                    res.speculator.is_some(),
                    "MemoryGate must admit DFlash2 using live streamed gpu_total()"
                );
                let (j, s) = test_job_pair(make_req());
                res.run(j);
                let (streamed_text, out) = collect_stream(s);
                assert_eq!(out.generated_tokens, 12);
                assert!(
                    res.spec_1sync_steps > 0,
                    "Streamed Qwen4 must execute DFlash2 1sync verify steps"
                );
                assert_eq!(
                    streamed_text, force_text,
                    "Streamed Qwen4 DFlash2 1sync must match ForceResident 100.0%"
                );
            }

            // 3. CappedBytes + cold_dir=Some(...) with seeded v2 `ExpertHotsetProfile`:
            //    - Concave `sorted_mass` skews `layer_slots` toward flatter layer (`layer 1 > layer 0`)
            //    - Prewarms probation slots on startup (`resident_count > 0`)
            //    - Produces 100.0% greedy parity and persists v2 `expert-hotset.json` on Drop!
            let cold_stream_dir = temp_dir("streamed_dflash2_hotset_v2");
            let stream_cfg = make_cfg(Some(cold_stream_dir.clone()), "q4-stream-v2");
            let mut sharp_mass = vec![0.0_f32; num_experts];
            let mut flat_mass = vec![0.0_f32; num_experts];
            sharp_mass[..top_k].fill(0.95);
            for item in &mut flat_mass {
                *item = (top_k as f32) / (num_experts as f32);
            }
            let seeded_v2 = ExpertHotsetProfile {
                version: EXPERT_HOTSET_VERSION,
                weights_digest: weights_digest.clone(),
                num_layers,
                num_experts,
                layers: (0..num_layers)
                    .map(|l| LayerHotset {
                        layer: l,
                        hot_experts: (0..num_experts as u32).take(top_k).collect(),
                        sorted_mass: if l == 0 {
                            sharp_mass.clone()
                        } else {
                            flat_mass.clone()
                        },
                    })
                    .collect(),
            };
            // Save directly under `cold_stream_dir/expert-hotset.json` so startup pre-open load picks it up.
            seeded_v2
                .save_atomic(&cold_stream_dir.join(EXPERT_HOTSET_FILENAME))
                .expect("save seeded v2 hotset");

            let saved_hotset_path = {
                let mut res = load_qwen4_resident(
                    &dir,
                    &stream_cfg,
                    None,
                    Arc::new(crate::memory_guard::MacOsMemoryPressure::default()),
                    EngineOpenOptions::default()
                        .with_expert_residency(ExpertResidencyPolicy::CappedBytes(tight_cap)),
                )
                .expect("open CappedBytes Qwen4 with seeded v2 hotset");
                assert!(res.model.is_expert_streamed());
                let tracker_path = res
                    .expert_hotset
                    .as_ref()
                    .expect("streamed + cold_dir must create ExpertHotsetTracker")
                    .path()
                    .to_path_buf();
                let slots = &res.model.residency_plan().layer_slots;
                if num_layers >= 2 && num_experts > top_k * 2 {
                    assert!(
                        slots[1] >= slots[0],
                        "concave v2 hotset must favor flatter layer 1 over sharper layer 0: {slots:?}"
                    );
                }
                let prewarmed_total: usize = res.model.expert_cache_resident_counts().iter().sum();
                assert!(
                    prewarmed_total > 0,
                    "startup prewarm must populate probation slots from v2 hotset"
                );
                let (j, s) = test_job_pair(make_req());
                res.run(j);
                let (txt, out) = collect_stream(s);
                assert_eq!(out.generated_tokens, 12);
                assert_eq!(
                    txt, force_text,
                    "prewarmed streamed Qwen4 DFlash2 must match ForceResident 100.0%"
                );
                // Run enough distinct uncached prompts (>= MIN_EXPERT_HOTSET_TOKENS = 4096
                // routed tokens) so Drop triggers real atomic v2 persistence.
                for batch_idx in 0..12usize {
                    let unique_prompt =
                        format!("hotset_q4_batch_{batch_idx}_ {}", "tok ".repeat(100));
                    let mut long_req = GenerationRequest::from_prompt(unique_prompt);
                    long_req.max_tokens = Some(1);
                    long_req.ignore_eos = true;
                    let (j2, s2) = test_job_pair(long_req);
                    res.run(j2);
                    let _ = collect_stream(s2);
                }
                assert!(
                    res.model.expert_hotset_routed_tokens() >= 4_096,
                    "expected >= 4096 routed tokens, got {}",
                    res.model.expert_hotset_routed_tokens()
                );
                tracker_path
            };
            let reloaded = ExpertHotsetProfile::load_validated_with_top_k(
                &saved_hotset_path,
                &weights_digest,
                num_layers,
                num_experts,
                top_k,
            )
            .expect("Drop must atomically persist valid v2 expert-hotset.json");
            assert_eq!(reloaded.version, EXPERT_HOTSET_VERSION);
            assert!(
                reloaded
                    .layers
                    .iter()
                    .all(|l| l.sorted_mass.len() == num_experts),
                "persisted v2 hotset must include full sorted_mass per layer"
            );

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&draft_dir);
            let _ = std::fs::remove_dir_all(&cold_dir);
            let _ = std::fs::remove_dir_all(&cold_stream_dir);
        }
    }

    #[test]
    fn gguf_unified_uma_budget_partitions_ple_and_hot_prefix_without_oversubscription() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let pcfg = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 0,
            ttl_ms: 300_000,
            admission_total_bytes: 32 * gib,
            admission_session_bytes: 16 * gib,
            salt: "qwen4".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let single_ckpt = (512 * mib) as usize;
        let ple_nvme = 28 * gib;

        // 1. 64 GiB M5 Max envelope with Coder IQ1_M (~30 GiB) vs +907 MiB mmproj.
        let b_no_mmproj = compute_qwen4_gguf_uma_budgets(
            64 * gib,
            30 * gib,
            single_ckpt,
            4,
            ple_nvme,
            Some(&pcfg),
        );
        let b_with_mmproj = compute_qwen4_gguf_uma_budgets(
            64 * gib,
            30 * gib + 907 * mib,
            single_ckpt,
            4,
            ple_nvme,
            Some(&pcfg),
        );
        assert_eq!(
            b_no_mmproj.uma_remaining_bytes - b_with_mmproj.uma_remaining_bytes,
            (907 * mib) as usize,
            "mmproj GPU bytes must deduct exact bytes from unified uma_remaining"
        );
        for b in [b_no_mmproj, b_with_mmproj] {
            assert!(b.ple_host_cache_bytes > 0);
            assert!(b.ple_host_cache_bytes <= DEFAULT_GGUF_PLE_CACHE_BYTES);
            assert!(b.hot_prefix_bytes > 0);
            assert!(
                b.ple_host_cache_bytes.saturating_add(b.hot_prefix_bytes) <= b.uma_remaining_bytes,
                "PLE + hot prefix cache must never oversubscribe uma_remaining: {b:?}"
            );
        }

        // 2. Tight UMA headroom (128 MiB remaining) still stays strictly within uma_remaining.
        let b_tight = compute_qwen4_gguf_uma_budgets(
            16 * gib,
            16 * gib - 128 * mib,
            (8 * mib) as usize,
            1,
            ple_nvme,
            Some(&pcfg),
        );
        assert!(
            b_tight
                .ple_host_cache_bytes
                .saturating_add(b_tight.hot_prefix_bytes)
                <= b_tight.uma_remaining_bytes,
            "tight UMA must never oversubscribe: {b_tight:?}"
        );

        // 3. Explicit hot_bytes larger than remaining UMA clamps cleanly to post-PLE headroom.
        let mut huge_pcfg = pcfg.clone();
        huge_pcfg.hot_bytes = 128 * gib;
        huge_pcfg.admission_total_bytes = 128 * gib;
        let b_explicit = compute_qwen4_gguf_uma_budgets(
            64 * gib,
            60 * gib,
            single_ckpt,
            1,
            ple_nvme,
            Some(&huge_pcfg),
        );
        assert!(
            b_explicit
                .ple_host_cache_bytes
                .saturating_add(b_explicit.hot_prefix_bytes)
                <= b_explicit.uma_remaining_bytes,
            "explicit hot_bytes must never oversubscribe uma_remaining: {b_explicit:?}"
        );

        // 4. Zero NVMe PLE yields zero PLE Clock-LRU allocation.
        let b_no_ple =
            compute_qwen4_gguf_uma_budgets(64 * gib, 30 * gib, single_ckpt, 4, 0, Some(&pcfg));
        assert_eq!(b_no_ple.ple_host_cache_bytes, 0);
        assert!(b_no_ple.hot_prefix_bytes > 0);
    }

    #[test]
    fn gguf_layout_tag_isolates_mmproj_vs_no_vision_and_keeps_safetensors_unchanged() {
        let cfg = Qwen4Config::from_json_str(
            r#"{
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": 256,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "vocab_size": 256,
                    "max_position_embeddings": 1024,
                    "rms_norm_eps": 1e-6,
                    "full_attention_interval": 4,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "qwen_sparse_attention"],
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 64,
                    "linear_value_head_dim": 64,
                    "linear_conv_kernel_dim": 4,
                    "indexer_num_heads": 2,
                    "indexer_head_dim": 32,
                    "indexer_budget": 16,
                    "indexer_compress_ratio": 4,
                    "num_experts": 16,
                    "num_experts_per_tok": 10,
                    "moe_intermediate_size": 640,
                    "shared_expert_intermediate_size": 256,
                    "hc_count": 4,
                    "hc_lowrank": 256,
                    "ple_layer_ids": [1],
                    "ple_embed_dim": 256,
                    "ple_conv_kernel_size": 4,
                    "ngram_size": 3,
                    "heads_per_ngram": 4,
                    "eos_token_id": 255,
                    "rope_parameters": {
                        "rope_theta": 10000000.0,
                        "partial_rotary_factor": 0.5,
                        "mrope_section": [6, 5, 5],
                        "mrope_interleaved": true
                    }
                }
            }"#,
        )
        .unwrap();

        let st_tag = qwen4_layout_tag(
            &cfg,
            metal::kv_pool::KvFormat::Bf16,
            QsaIndexerFormat::Bf16,
            CachedStateFormat::Int8,
            "none",
            32,
            None,
        );
        assert_eq!(
            st_tag,
            "kv=bf16/idx=bf16/state=int8_b32/draft=none/ckpt=q4pc1/layers=4/hidden=256/qsa_kvh=2/hd=64/comp=4/page=32"
        );

        let ctx_vision = Qwen4GgufNamespaceContext {
            primary_shard_name: "qwen4exp-00001-of-00002.gguf".to_string(),
            quant_summary: "moe=iq1_m,iq4_nl;lin=q4_k,q6_k;emb=q6_k".to_string(),
            ple_tag: "iq4_nl".to_string(),
            mmproj_tag: "mmproj=bf16/mmproj-deadbeef00112233/vd=64x2x256".to_string(),
        };
        let ctx_bf16_ple = Qwen4GgufNamespaceContext {
            ple_tag: "bf16".to_string(),
            ..ctx_vision.clone()
        };
        let ctx_q8_ple = Qwen4GgufNamespaceContext {
            ple_tag: "q8_0-aux".to_string(),
            ..ctx_vision.clone()
        };
        let ctx_no_vision = Qwen4GgufNamespaceContext {
            mmproj_tag: "mmproj=off".to_string(),
            ..ctx_vision.clone()
        };
        let ctx_other_mmproj = Qwen4GgufNamespaceContext {
            mmproj_tag: "mmproj=bf16/mmproj-cafebabe44556677/vd=64x2x256".to_string(),
            ..ctx_vision.clone()
        };

        let tag_vision = qwen4_layout_tag(
            &cfg,
            metal::kv_pool::KvFormat::Bf16,
            QsaIndexerFormat::Bf16,
            CachedStateFormat::Int8,
            "none",
            32,
            Some(&ctx_vision),
        );
        let tag_bf16_ple = qwen4_layout_tag(
            &cfg,
            metal::kv_pool::KvFormat::Bf16,
            QsaIndexerFormat::Bf16,
            CachedStateFormat::Int8,
            "none",
            32,
            Some(&ctx_bf16_ple),
        );
        let tag_q8_ple = qwen4_layout_tag(
            &cfg,
            metal::kv_pool::KvFormat::Bf16,
            QsaIndexerFormat::Bf16,
            CachedStateFormat::Int8,
            "none",
            32,
            Some(&ctx_q8_ple),
        );
        let tag_no_vision = qwen4_layout_tag(
            &cfg,
            metal::kv_pool::KvFormat::Bf16,
            QsaIndexerFormat::Bf16,
            CachedStateFormat::Int8,
            "none",
            32,
            Some(&ctx_no_vision),
        );
        let tag_other_mmproj = qwen4_layout_tag(
            &cfg,
            metal::kv_pool::KvFormat::Bf16,
            QsaIndexerFormat::Bf16,
            CachedStateFormat::Int8,
            "none",
            32,
            Some(&ctx_other_mmproj),
        );

        assert_ne!(tag_vision, st_tag);
        assert_ne!(tag_vision, tag_bf16_ple);
        assert_ne!(tag_bf16_ple, tag_q8_ple);
        assert_ne!(tag_vision, tag_no_vision);
        assert_ne!(tag_vision, tag_other_mmproj);
        assert_eq!(
            NamespaceDigest::of(&Namespace::new("qwen4exp/4", "w", &tag_vision)),
            NamespaceDigest::of(&Namespace::new("qwen4exp/4", "w", &tag_vision)),
            "namespace digest must be deterministic"
        );
        assert_ne!(
            NamespaceDigest::of(&Namespace::new("qwen4exp/4", "w", &tag_vision)),
            NamespaceDigest::of(&Namespace::new("qwen4exp/4", "w", &tag_no_vision)),
            "ColdTier namespace must isolate mmproj active vs --no-vision"
        );
    }

    #[test]
    fn gguf_pre_open_streamed_moe_budget_preserves_ple_clock_lru() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        // 64 GiB Mac (`probe_working_set ≈ 48 GiB`) loading a 55 GiB IQ3_S backbone
        // (`non_expert ≈ 6 GiB`) + 907 MiB mmproj + 28 GiB NVMe PLE.
        let probe_working_set = 48 * gib;
        let weights_gpu_bytes = 55 * gib;
        let non_expert_bytes = 6 * gib;
        let mmproj_file_bytes = 907 * mib;
        let single_ckpt = (512 * mib) as usize;
        let ple_nvme = 28 * gib;

        // Under CappedBytes(16 GiB), estimated GPU bytes = 6 + 16 + 0.9 GiB << 48 GiB -> PLE > 0.
        let est_capped = estimate_pre_open_qwen4_gguf_gpu_bytes(
            ExpertResidencyPolicy::CappedBytes((16 * gib) as usize),
            weights_gpu_bytes,
            non_expert_bytes,
            mmproj_file_bytes,
            probe_working_set,
        );
        let b_capped = compute_qwen4_gguf_uma_budgets(
            probe_working_set,
            est_capped,
            single_ckpt,
            2,
            ple_nvme,
            None,
        );
        assert!(
            b_capped.ple_host_cache_bytes > 0,
            "CappedBytes streamed MoE must preserve non-zero PLE Clock-LRU budget: {b_capped:?}"
        );

        // Under Auto with weights > probe_working_set, cap estimate at 3/4 * working_set -> PLE > 0.
        let est_auto = estimate_pre_open_qwen4_gguf_gpu_bytes(
            ExpertResidencyPolicy::Auto,
            weights_gpu_bytes,
            non_expert_bytes,
            mmproj_file_bytes,
            probe_working_set,
        );
        let b_auto = compute_qwen4_gguf_uma_budgets(
            probe_working_set,
            est_auto,
            single_ckpt,
            2,
            ple_nvme,
            None,
        );
        assert!(
            b_auto.ple_host_cache_bytes > 0,
            "Auto streamed MoE must preserve non-zero PLE Clock-LRU budget: {b_auto:?}"
        );

        // ForceResident uses full unstreamed backbone bytes.
        let est_force = estimate_pre_open_qwen4_gguf_gpu_bytes(
            ExpertResidencyPolicy::ForceResident,
            weights_gpu_bytes,
            non_expert_bytes,
            mmproj_file_bytes,
            probe_working_set,
        );
        assert_eq!(est_force, weights_gpu_bytes + mmproj_file_bytes);
    }

    #[test]
    fn gguf_payload_fingerprints_detect_midpoint_and_tail_edits() {
        let dir =
            std::env::temp_dir().join(format!("genie_q4_gguf_fp_tail_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 3 MiB files (> 1 MiB head window) with identical basename-like layout and
        // identical length, differing ONLY near midpoint or near EOF.
        let file_size = 3 * 1024 * 1024;
        let base_bytes = vec![0x5Au8; file_size];
        let mut mid_diff = base_bytes.clone();
        mid_diff[file_size / 2 + 123] ^= 0xFF;
        let mut tail_diff = base_bytes.clone();
        tail_diff[file_size - 17] ^= 0xFF;

        let dir_a = dir.join("a");
        let dir_b = dir.join("b");
        let dir_c = dir.join("c");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        fs::create_dir_all(&dir_c).unwrap();
        // Use the exact same filename across directories to prove content sampling
        // (not filename) distinguishes them.
        let path_a = dir_a.join("mmproj-bf16.gguf");
        let path_b = dir_b.join("mmproj-bf16.gguf");
        let path_c = dir_c.join("mmproj-bf16.gguf");
        fs::write(&path_a, &base_bytes).unwrap();
        fs::write(&path_b, &mid_diff).unwrap();
        fs::write(&path_c, &tail_diff).unwrap();

        let fp_a = derive_mmproj_fingerprint(&path_a, MmprojPrecision::Bf16).unwrap();
        let fp_a_repeat = derive_mmproj_fingerprint(&path_a, MmprojPrecision::Bf16).unwrap();
        let fp_b = derive_mmproj_fingerprint(&path_b, MmprojPrecision::Bf16).unwrap();
        let fp_c = derive_mmproj_fingerprint(&path_c, MmprojPrecision::Bf16).unwrap();

        assert_eq!(fp_a, fp_a_repeat, "fingerprint must be deterministic");
        assert_ne!(fp_a, fp_b, "midpoint edit must change mmproj fingerprint");
        assert_ne!(
            fp_a, fp_c,
            "tail edit near EOF must change mmproj fingerprint"
        );
        assert_ne!(
            fp_b, fp_c,
            "midpoint vs tail edits must yield distinct fingerprints"
        );

        // Verify the same head+mid+tail sampler distinguishes GGUF shards differing only at EOF.
        let sample_shard = |p: &Path| {
            let mut h = GgufFingerprintHasher::new(b"q4gw");
            h.feed_file_samples(p, GGUF_PAYLOAD_SAMPLE_BYTES, GGUF_PAYLOAD_SAMPLE_BYTES)
                .unwrap();
            h.finish_hex("p")
        };
        let s_a = sample_shard(&path_a);
        let s_b = sample_shard(&path_b);
        let s_c = sample_shard(&path_c);
        assert_ne!(s_a, s_b, "midpoint edit must change shard payload digest");
        assert_ne!(s_a, s_c, "tail edit must change shard payload digest");
        assert_ne!(s_b, s_c);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_qwen4_request_accepts_mixed_case_efforts() {
        for effort in ["Medium", "LOW", "XHIGH", " OFF ", "high", "No_Think", "Max"] {
            let mut req = GenerationRequest::from_prompt("hello");
            req.reasoning_effort = Some(effort.to_string());
            assert!(
                validate_qwen4_request(&req).is_ok(),
                "validate_qwen4_request must accept mixed-case effort '{effort}'"
            );
        }

        let mut invalid_req = GenerationRequest::from_prompt("hello");
        invalid_req.reasoning_effort = Some("bogus".to_string());
        assert!(
            validate_qwen4_request(&invalid_req).is_err(),
            "validate_qwen4_request must reject unknown effort"
        );
    }

    #[cfg(feature = "device-tests")]
    mod gguf_resident_device_tests {
        use super::*;
        use crate::memory_guard::MemoryPressureLevel;
        use crate::stream::{Cancel, EventQueue, Stream, StreamEvent};
        use std::sync::atomic::AtomicU8;

        fn make_gguf_temp_dir(tag: &str) -> PathBuf {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "genie_q4_gguf_unit_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            dir
        }

        fn make_job_pair(request: GenerationRequest) -> (Job, Stream) {
            let cancel = Cancel::new();
            let events = Arc::new(EventQueue::new(64, cancel.clone()));
            let job = Job {
                request,
                events: Arc::clone(&events),
                cancel: cancel.clone(),
            };
            (job, Stream::new(events, cancel))
        }

        fn drain_job_stream(stream: Stream) -> (String, Outcome) {
            let mut text = String::new();
            while let Some(ev) = stream.next_event() {
                match ev {
                    StreamEvent::Chunk { text: t } => text.push_str(&t),
                    StreamEvent::Done(out) => return (text, out),
                    StreamEvent::Failed(err) => panic!("unexpected stream failure: {err}"),
                }
            }
            panic!("stream ended without Outcome")
        }

        struct ControllablePressure {
            level: AtomicU8,
        }

        impl ControllablePressure {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    level: AtomicU8::new(0),
                })
            }

            fn set(&self, level: MemoryPressureLevel) {
                let raw = match level {
                    MemoryPressureLevel::Normal => 0,
                    MemoryPressureLevel::Warn => 1,
                    MemoryPressureLevel::Critical => 2,
                };
                self.level.store(raw, Ordering::SeqCst);
            }
        }

        impl MemoryPressureSource for ControllablePressure {
            fn level(&self) -> MemoryPressureLevel {
                match self.level.load(Ordering::SeqCst) {
                    1 => MemoryPressureLevel::Warn,
                    2 => MemoryPressureLevel::Critical,
                    _ => MemoryPressureLevel::Normal,
                }
            }
        }

        struct MiniRng(u64);
        impl MiniRng {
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
            fn next_u32(&mut self) -> u32 {
                (self.next_u64() >> 32) as u32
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

        fn gpt2_byte_to_char() -> [char; 256] {
            let mut map = ['\0'; 256];
            let mut extra = 0u32;
            for b in 0u32..256 {
                let keep =
                    (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
                map[b as usize] = if keep {
                    char::from_u32(b).unwrap()
                } else {
                    let ch = char::from_u32(256 + extra).unwrap();
                    extra += 1;
                    ch
                };
            }
            map
        }

        enum GgufKv {
            U16(u16),
            U32(u32),
            F32(f32),
            Bool(bool),
            Str(String),
            ArrU32(Vec<u32>),
            ArrI32(Vec<i32>),
            ArrU64(Vec<u64>),
            ArrI64(Vec<i64>),
            ArrF32(Vec<f32>),
            ArrBool(Vec<bool>),
            ArrStr(Vec<String>),
        }

        struct GgufTensorDef {
            name: String,
            dims: Vec<u64>,
            ggml_type_u32: u32,
            data: Vec<u8>,
        }

        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }

        fn write_gguf(path: &Path, kvs: &[(&str, GgufKv)], tensors: &[GgufTensorDef]) {
            let alignment = 32usize;
            let mut hdr = Vec::new();
            hdr.extend_from_slice(b"GGUF");
            hdr.extend_from_slice(&3u32.to_le_bytes());
            hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
            for (k, v) in kvs {
                push_str(&mut hdr, k);
                match v {
                    GgufKv::U16(x) => {
                        hdr.extend_from_slice(&2u32.to_le_bytes());
                        hdr.extend_from_slice(&x.to_le_bytes());
                    }
                    GgufKv::U32(x) => {
                        hdr.extend_from_slice(&4u32.to_le_bytes());
                        hdr.extend_from_slice(&x.to_le_bytes());
                    }
                    GgufKv::F32(x) => {
                        hdr.extend_from_slice(&6u32.to_le_bytes());
                        hdr.extend_from_slice(&x.to_le_bytes());
                    }
                    GgufKv::Bool(x) => {
                        hdr.extend_from_slice(&7u32.to_le_bytes());
                        hdr.push(u8::from(*x));
                    }
                    GgufKv::Str(s) => {
                        hdr.extend_from_slice(&8u32.to_le_bytes());
                        push_str(&mut hdr, s);
                    }
                    GgufKv::ArrU32(xs) => {
                        hdr.extend_from_slice(&9u32.to_le_bytes());
                        hdr.extend_from_slice(&4u32.to_le_bytes());
                        hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for x in xs {
                            hdr.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    GgufKv::ArrI32(xs) => {
                        hdr.extend_from_slice(&9u32.to_le_bytes());
                        hdr.extend_from_slice(&5u32.to_le_bytes());
                        hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for x in xs {
                            hdr.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    GgufKv::ArrU64(xs) => {
                        hdr.extend_from_slice(&9u32.to_le_bytes());
                        hdr.extend_from_slice(&10u32.to_le_bytes());
                        hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for x in xs {
                            hdr.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    GgufKv::ArrI64(xs) => {
                        hdr.extend_from_slice(&9u32.to_le_bytes());
                        hdr.extend_from_slice(&11u32.to_le_bytes());
                        hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for x in xs {
                            hdr.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    GgufKv::ArrF32(xs) => {
                        hdr.extend_from_slice(&9u32.to_le_bytes());
                        hdr.extend_from_slice(&6u32.to_le_bytes());
                        hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for x in xs {
                            hdr.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    GgufKv::ArrBool(xs) => {
                        hdr.extend_from_slice(&9u32.to_le_bytes());
                        hdr.extend_from_slice(&7u32.to_le_bytes());
                        hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for &x in xs {
                            hdr.push(u8::from(x));
                        }
                    }
                    GgufKv::ArrStr(xs) => {
                        hdr.extend_from_slice(&9u32.to_le_bytes());
                        hdr.extend_from_slice(&8u32.to_le_bytes());
                        hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for s in xs {
                            push_str(&mut hdr, s);
                        }
                    }
                }
            }
            let mut rel = 0usize;
            let mut offs = Vec::with_capacity(tensors.len());
            for t in tensors {
                let aligned = rel.div_ceil(alignment) * alignment;
                offs.push(aligned);
                rel = aligned + t.data.len();
            }
            for (t, &off) in tensors.iter().zip(offs.iter()) {
                push_str(&mut hdr, &t.name);
                hdr.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
                for &d in &t.dims {
                    hdr.extend_from_slice(&d.to_le_bytes());
                }
                hdr.extend_from_slice(&t.ggml_type_u32.to_le_bytes());
                hdr.extend_from_slice(&(off as u64).to_le_bytes());
            }
            let start = hdr.len().div_ceil(alignment) * alignment;
            hdr.resize(start, 0);
            let mut file = File::create(path).unwrap();
            file.write_all(&hdr).unwrap();
            let mut cur = 0usize;
            for (t, &off) in tensors.iter().zip(offs.iter()) {
                if off > cur {
                    file.write_all(&vec![0u8; off - cur]).unwrap();
                }
                file.write_all(&t.data).unwrap();
                cur = off + t.data.len();
            }
        }

        fn build_minimal_qwen4exp_dir(tag: &str, with_mmproj: bool) -> PathBuf {
            let dir = make_gguf_temp_dir(tag);
            let mut rng = MiniRng::new(0x51A7_E904_2026);
            let b2c = gpt2_byte_to_char();
            let mut tokens: Vec<String> =
                (0u8..=255).map(|b| b2c[b as usize].to_string()).collect();
            let mut token_types: Vec<i32> = vec![1; 256];
            for sp in [
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<think>",
                "</think>",
                "<|vision_start|>",
                "<|vision_end|>",
                "<|image_pad|>",
                "<|video_pad|>",
                "<tool_call>",
                "</tool_call>",
            ] {
                tokens.push(sp.to_owned());
                token_types.push(3);
            }
            let vocab = tokens.len(); // 267
            let eos_id = 258u32; // <|endoftext|>
            let image_id = 263u32; // <|image_pad|>

            let h = 256usize;
            let hc = 4usize;
            let hc_dim = hc * h;
            let hc_lr = 256usize;
            let moe_inter = 640usize;
            let shared_inter = 256usize;
            let num_experts = 16usize;
            let top_k = 10usize;
            let gdn_kh = 2usize;
            let gdn_vh = 4usize;
            let gdn_hd = 64usize;
            let gdn_val = gdn_vh * gdn_hd;
            let gdn_conv = 2 * gdn_kh * gdn_hd + gdn_val;
            let qsa_nq = 4usize;
            let qsa_nkv = 2usize;
            let qsa_hd = 64usize;
            let idx_nh = 2usize;
            let idx_hd = 32usize;
            let ple_head_dim = 32usize;
            let ple_head_vocab: Vec<u64> = vec![31, 37, 41, 43, 47, 53, 59, 61];
            let mut ple_offsets = Vec::new();
            let mut ple_rows = 0u64;
            for &s in &ple_head_vocab {
                ple_offsets.push(ple_rows);
                ple_rows += s;
            }
            let ple_embed_dim = ple_head_vocab.len() * ple_head_dim;

            let gen_f32 = |rng: &mut MiniRng, n: usize, scale: f32, bias: f32| -> Vec<u8> {
                let mut out = Vec::with_capacity(n * 4);
                for _ in 0..n {
                    out.extend_from_slice(&(rng.next_f32(scale) + bias).to_le_bytes());
                }
                out
            };
            let gen_f16 = |rng: &mut MiniRng, n: usize, scale: f32| -> Vec<u8> {
                let mut out = Vec::with_capacity(n * 2);
                for _ in 0..n {
                    out.extend_from_slice(&f32_to_f16_bits(rng.next_f32(scale)).to_le_bytes());
                }
                out
            };
            let gen_bf16 = |rng: &mut MiniRng, n: usize, scale: f32| -> Vec<u8> {
                let mut out = Vec::with_capacity(n * 2);
                for _ in 0..n {
                    out.extend_from_slice(
                        &qwen4::f32_to_bf16_rne(rng.next_f32(scale)).to_le_bytes(),
                    );
                }
                out
            };
            let gen_q8_0 = |rng: &mut MiniRng, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
                let nblk = rows * (cols / 32);
                let mut out = Vec::with_capacity(nblk * 34);
                let d = f32_to_f16_bits(scale / 64.0).to_le_bytes();
                for _ in 0..nblk {
                    out.extend_from_slice(&d);
                    for _ in 0..32 {
                        out.push((((rng.next_u32() & 0x7F) as i8).wrapping_sub(64)) as u8);
                    }
                }
                out
            };
            let gen_iq4_nl = |rng: &mut MiniRng, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
                let nblk = rows * (cols / 32);
                let mut out = Vec::with_capacity(nblk * 18);
                let d = f32_to_f16_bits(scale / 64.0).to_le_bytes();
                for _ in 0..nblk {
                    out.extend_from_slice(&d);
                    for _ in 0..16 {
                        out.push((rng.next_u32() & 0xFF) as u8);
                    }
                }
                out
            };
            let gen_iq1_m = |rng: &mut MiniRng, rows: usize, cols: usize, scale: f32| -> Vec<u8> {
                let nblk = rows * (cols / 256);
                let mut out = Vec::with_capacity(nblk * 56);
                let d = f32_to_f16_bits(scale);
                let sc0 = ((d & 0x000F) << 12) | 0x0249;
                let sc1 = ((d & 0x00F0) << 8) | 0x0249;
                let sc2 = ((d & 0x0F00) << 4) | 0x0249;
                let sc3 = (d & 0xF000) | 0x0249;
                for _ in 0..nblk {
                    for _ in 0..48 {
                        out.push((rng.next_u32() & 0xFF) as u8);
                    }
                    out.extend_from_slice(&sc0.to_le_bytes());
                    out.extend_from_slice(&sc1.to_le_bytes());
                    out.extend_from_slice(&sc2.to_le_bytes());
                    out.extend_from_slice(&sc3.to_le_bytes());
                }
                out
            };

            // GGML type IDs: F32=0, F16=1, Q8_0=8, IQ4_NL=20, IQ1_M=29, BF16=30
            let mut tensors = vec![
                GgufTensorDef {
                    name: "token_embd.weight".to_owned(),
                    dims: vec![h as u64, vocab as u64],
                    ggml_type_u32: 8,
                    data: gen_q8_0(&mut rng, vocab, h, 0.15),
                },
                GgufTensorDef {
                    name: "output.weight".to_owned(),
                    dims: vec![h as u64, vocab as u64],
                    ggml_type_u32: 8,
                    data: gen_q8_0(&mut rng, vocab, h, 0.10),
                },
                GgufTensorDef {
                    name: "output_hc_norm.weight".to_owned(),
                    dims: vec![h as u64, hc as u64],
                    ggml_type_u32: 0,
                    data: gen_f32(&mut rng, hc_dim, 0.05, 1.0),
                },
                GgufTensorDef {
                    name: "output_hc_down.weight".to_owned(),
                    dims: vec![hc_dim as u64, hc_lr as u64],
                    ggml_type_u32: 0,
                    data: gen_f32(&mut rng, hc_lr * hc_dim, 0.04, 0.0),
                },
                GgufTensorDef {
                    name: "output_hc_up.weight".to_owned(),
                    dims: vec![hc_lr as u64, hc_dim as u64],
                    ggml_type_u32: 1,
                    data: gen_f16(&mut rng, hc_dim * hc_lr, 0.04),
                },
            ];

            for l in 0..4usize {
                for slot in ["hc_attn", "hc_ffn"] {
                    tensors.push(GgufTensorDef {
                        name: format!("blk.{l}.{slot}_norm.weight"),
                        dims: vec![h as u64, hc as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, hc_dim, 0.05, 1.0),
                    });
                    tensors.push(GgufTensorDef {
                        name: format!("blk.{l}.{slot}_up.weight"),
                        dims: vec![hc_lr as u64, hc_dim as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, hc_dim * hc_lr, 0.03, 0.0),
                    });
                    tensors.push(GgufTensorDef {
                        name: format!("blk.{l}.{slot}_down_inject.weight"),
                        dims: vec![hc_dim as u64, (hc_lr + hc) as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, (hc_lr + hc) * hc_dim, 0.03, 0.0),
                    });
                }
                if l == 1 {
                    tensors.push(GgufTensorDef {
                        name: "blk.1.ple_key.weight".to_owned(),
                        dims: vec![ple_embed_dim as u64, hc_dim as u64],
                        ggml_type_u32: 20,
                        data: gen_iq4_nl(&mut rng, hc_dim, ple_embed_dim, 0.08),
                    });
                    tensors.push(GgufTensorDef {
                        name: "blk.1.ple_value.weight".to_owned(),
                        dims: vec![ple_embed_dim as u64, h as u64],
                        ggml_type_u32: 20,
                        data: gen_iq4_nl(&mut rng, h, ple_embed_dim, 0.08),
                    });
                    for nn in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                        tensors.push(GgufTensorDef {
                            name: format!("blk.1.{nn}.weight"),
                            dims: vec![h as u64, hc as u64],
                            ggml_type_u32: 0,
                            data: gen_f32(&mut rng, hc_dim, 0.05, 1.0),
                        });
                    }
                    tensors.push(GgufTensorDef {
                        name: "blk.1.ple_conv1d.weight".to_owned(),
                        dims: vec![4, 1, hc_dim as u64],
                        ggml_type_u32: 1,
                        data: gen_f16(&mut rng, hc_dim * 4, 0.10),
                    });
                }
                if l < 3 {
                    tensors.push(GgufTensorDef {
                        name: format!("blk.{l}.attn_qkv_gate.weight"),
                        dims: vec![h as u64, (gdn_conv + gdn_val) as u64],
                        ggml_type_u32: 8,
                        data: gen_q8_0(&mut rng, gdn_conv + gdn_val, h, 0.06),
                    });
                    tensors.push(GgufTensorDef {
                        name: format!("blk.{l}.ssm_beta_alpha.weight"),
                        dims: vec![h as u64, (2 * gdn_vh) as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, 2 * gdn_vh * h, 0.05, 0.0),
                    });
                    tensors.push(GgufTensorDef {
                        name: format!("blk.{l}.ssm_out.weight"),
                        dims: vec![gdn_val as u64, h as u64],
                        ggml_type_u32: 8,
                        data: gen_q8_0(&mut rng, h, gdn_val, 0.06),
                    });
                    tensors.push(GgufTensorDef {
                        name: format!("blk.{l}.ssm_conv1d.weight"),
                        dims: vec![4, gdn_conv as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, gdn_conv * 4, 0.1, 0.0),
                    });
                    tensors.push(GgufTensorDef {
                        name: format!("blk.{l}.ssm_dt.bias"),
                        dims: vec![gdn_vh as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, gdn_vh, 0.2, 0.0),
                    });
                    let mut ssm_a = Vec::with_capacity(gdn_vh * 4);
                    for hi in 0..gdn_vh {
                        ssm_a.extend_from_slice(&(-(0.3 + 0.2 * hi as f32)).to_le_bytes());
                    }
                    tensors.push(GgufTensorDef {
                        name: format!("blk.{l}.ssm_a"),
                        dims: vec![gdn_vh as u64],
                        ggml_type_u32: 0,
                        data: ssm_a,
                    });
                    tensors.push(GgufTensorDef {
                        name: format!("blk.{l}.ssm_norm.weight"),
                        dims: vec![gdn_hd as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, gdn_hd, 0.05, 1.0),
                    });
                } else {
                    tensors.push(GgufTensorDef {
                        name: "blk.3.attn_q.weight".to_owned(),
                        dims: vec![h as u64, (2 * qsa_nq * qsa_hd) as u64],
                        ggml_type_u32: 8,
                        data: gen_q8_0(&mut rng, 2 * qsa_nq * qsa_hd, h, 0.06),
                    });
                    tensors.push(GgufTensorDef {
                        name: "blk.3.attn_k.weight".to_owned(),
                        dims: vec![h as u64, (qsa_nkv * qsa_hd) as u64],
                        ggml_type_u32: 8,
                        data: gen_q8_0(&mut rng, qsa_nkv * qsa_hd, h, 0.06),
                    });
                    tensors.push(GgufTensorDef {
                        name: "blk.3.attn_v.weight".to_owned(),
                        dims: vec![h as u64, (qsa_nkv * qsa_hd) as u64],
                        ggml_type_u32: 8,
                        data: gen_q8_0(&mut rng, qsa_nkv * qsa_hd, h, 0.06),
                    });
                    tensors.push(GgufTensorDef {
                        name: "blk.3.attn_output.weight".to_owned(),
                        dims: vec![(qsa_nq * qsa_hd) as u64, h as u64],
                        ggml_type_u32: 8,
                        data: gen_q8_0(&mut rng, h, qsa_nq * qsa_hd, 0.06),
                    });
                    for n in ["attn_q_norm", "attn_k_norm"] {
                        tensors.push(GgufTensorDef {
                            name: format!("blk.3.{n}.weight"),
                            dims: vec![qsa_hd as u64],
                            ggml_type_u32: 0,
                            data: gen_f32(&mut rng, qsa_hd, 0.05, 1.0),
                        });
                    }
                    tensors.push(GgufTensorDef {
                        name: "blk.3.indexer.q_proj.weight".to_owned(),
                        dims: vec![h as u64, (idx_nh * idx_hd) as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, idx_nh * idx_hd * h, 0.05, 0.0),
                    });
                    tensors.push(GgufTensorDef {
                        name: "blk.3.indexer.k_proj.weight".to_owned(),
                        dims: vec![h as u64, idx_hd as u64],
                        ggml_type_u32: 1,
                        data: gen_f16(&mut rng, idx_hd * h, 0.05),
                    });
                    for n in ["indexer.q_norm", "indexer.k_norm"] {
                        tensors.push(GgufTensorDef {
                            name: format!("blk.3.{n}.weight"),
                            dims: vec![idx_hd as u64],
                            ggml_type_u32: 0,
                            data: gen_f32(&mut rng, idx_hd, 0.05, 1.0),
                        });
                    }
                }
                tensors.push(GgufTensorDef {
                    name: format!("blk.{l}.ffn_gate_inp.weight"),
                    dims: vec![h as u64, num_experts as u64],
                    ggml_type_u32: 0,
                    data: gen_f32(&mut rng, num_experts * h, 0.15, 0.0),
                });
                tensors.push(GgufTensorDef {
                    name: format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                    dims: vec![h as u64],
                    ggml_type_u32: 0,
                    data: gen_f32(&mut rng, h, 0.08, 0.0),
                });
                for (sn, rows, cols) in [
                    ("ffn_gate_shexp", shared_inter, h),
                    ("ffn_up_shexp", shared_inter, h),
                    ("ffn_down_shexp", h, shared_inter),
                ] {
                    tensors.push(GgufTensorDef {
                        name: format!("blk.{l}.{sn}.weight"),
                        dims: vec![cols as u64, rows as u64],
                        ggml_type_u32: 8,
                        data: gen_q8_0(&mut rng, rows, cols, 0.05),
                    });
                }
                tensors.push(GgufTensorDef {
                    name: format!("blk.{l}.ffn_gate_up_exps.weight"),
                    dims: vec![h as u64, (2 * moe_inter) as u64, num_experts as u64],
                    ggml_type_u32: 29,
                    data: gen_iq1_m(&mut rng, num_experts * 2 * moe_inter, h, 0.04),
                });
                tensors.push(GgufTensorDef {
                    name: format!("blk.{l}.ffn_down_exps.weight"),
                    dims: vec![moe_inter as u64, h as u64, num_experts as u64],
                    ggml_type_u32: 20,
                    data: gen_iq4_nl(&mut rng, num_experts * h, moe_inter, 0.04),
                });
            }

            let total_tensors = (tensors.len() + 1) as u32;
            let kvs: Vec<(&str, GgufKv)> = vec![
                ("general.architecture", GgufKv::Str("qwen4exp".to_owned())),
                ("split.no", GgufKv::U16(0)),
                ("split.count", GgufKv::U16(2)),
                ("split.tensors.count", GgufKv::U32(total_tensors)),
                ("qwen4exp.embedding_length", GgufKv::U32(h as u32)),
                ("qwen4exp.block_count", GgufKv::U32(4)),
                ("qwen4exp.context_length", GgufKv::U32(512)),
                ("qwen4exp.vocab_size", GgufKv::U32(vocab as u32)),
                ("qwen4exp.attention.head_count", GgufKv::U32(qsa_nq as u32)),
                (
                    "qwen4exp.attention.head_count_kv",
                    GgufKv::U32(qsa_nkv as u32),
                ),
                ("qwen4exp.attention.key_length", GgufKv::U32(qsa_hd as u32)),
                (
                    "qwen4exp.attention.layer_norm_rms_epsilon",
                    GgufKv::F32(1e-6),
                ),
                ("qwen4exp.full_attention_interval", GgufKv::U32(4)),
                (
                    "qwen4exp.attention.recurrent_layers",
                    GgufKv::ArrBool(vec![true, true, true, false]),
                ),
                (
                    "qwen4exp.attention.compress_ratios",
                    GgufKv::ArrU32(vec![0, 0, 0, 4]),
                ),
                ("qwen4exp.ssm.conv_kernel", GgufKv::U32(4)),
                ("qwen4exp.ssm.inner_size", GgufKv::U32(gdn_val as u32)),
                ("qwen4exp.ssm.state_size", GgufKv::U32(gdn_hd as u32)),
                ("qwen4exp.ssm.time_step_rank", GgufKv::U32(gdn_vh as u32)),
                ("qwen4exp.ssm.group_count", GgufKv::U32(gdn_kh as u32)),
                (
                    "qwen4exp.attention.indexer.head_count",
                    GgufKv::U32(idx_nh as u32),
                ),
                (
                    "qwen4exp.attention.indexer.key_length",
                    GgufKv::U32(idx_hd as u32),
                ),
                ("qwen4exp.attention.indexer.top_k", GgufKv::U32(16)),
                ("qwen4exp.expert_count", GgufKv::U32(num_experts as u32)),
                ("qwen4exp.expert_used_count", GgufKv::U32(top_k as u32)),
                (
                    "qwen4exp.expert_feed_forward_length",
                    GgufKv::U32(moe_inter as u32),
                ),
                (
                    "qwen4exp.expert_shared_feed_forward_length",
                    GgufKv::U32(shared_inter as u32),
                ),
                ("qwen4exp.expert_weights_norm", GgufKv::Bool(true)),
                ("qwen4exp.hyper_connection.count", GgufKv::U32(hc as u32)),
                (
                    "qwen4exp.hyper_connection.low_rank",
                    GgufKv::U32(hc_lr as u32),
                ),
                ("qwen4exp.rope.freq_base", GgufKv::F32(10_000_000.0)),
                ("qwen4exp.rope.dimension_count", GgufKv::U32(32)),
                (
                    "qwen4exp.rope.dimension_sections",
                    GgufKv::ArrU32(vec![6, 5, 5, 0]),
                ),
                ("qwen4exp.ple.layers", GgufKv::ArrU32(vec![1])),
                ("qwen4exp.ple.ngram_size", GgufKv::U32(3)),
                ("qwen4exp.ple.heads_per_ngram", GgufKv::U32(4)),
                ("qwen4exp.ple.conv_kernel", GgufKv::U32(4)),
                (
                    "qwen4exp.embedding_length_per_layer_input",
                    GgufKv::U32(ple_head_dim as u32),
                ),
                ("qwen4exp.ple.eos_token_id", GgufKv::U32(eos_id)),
                ("qwen4exp.ple.image_token_id", GgufKv::U32(image_id)),
                (
                    "qwen4exp.ple.layer_multipliers",
                    GgufKv::ArrI64(vec![111_111, 222_223, 333_335]),
                ),
                ("qwen4exp.ple.head_offsets", GgufKv::ArrU64(ple_offsets)),
                (
                    "qwen4exp.ple.head_vocab_sizes",
                    GgufKv::ArrU64(ple_head_vocab),
                ),
                ("tokenizer.ggml.model", GgufKv::Str("gpt2".to_owned())),
                ("tokenizer.ggml.pre", GgufKv::Str("qwen4".to_owned())),
                ("tokenizer.ggml.tokens", GgufKv::ArrStr(tokens)),
                ("tokenizer.ggml.token_type", GgufKv::ArrI32(token_types)),
                ("tokenizer.ggml.merges", GgufKv::ArrStr(Vec::new())),
                ("tokenizer.ggml.add_bos_token", GgufKv::Bool(false)),
                ("tokenizer.ggml.eos_token_id", GgufKv::U32(eos_id)),
                (
                    "tokenizer.chat_template",
                    GgufKv::Str(qwen4::DEFAULT_QWEN4_CHAT_TEMPLATE.to_owned()),
                ),
            ];
            write_gguf(
                &dir.join("qwen4exp-unit-00001-of-00002.gguf"),
                &kvs,
                &tensors,
            );

            let ple_data = gen_iq4_nl(&mut rng, ple_rows as usize, ple_head_dim, 0.35);
            write_gguf(
                &dir.join("qwen4exp-unit-00002-of-00002.gguf"),
                &[
                    ("general.architecture", GgufKv::Str("qwen4exp".to_owned())),
                    ("split.no", GgufKv::U16(1)),
                    ("split.count", GgufKv::U16(2)),
                    ("split.tensors.count", GgufKv::U32(total_tensors)),
                ],
                &[GgufTensorDef {
                    name: "per_layer_token_embd.weight".to_owned(),
                    dims: vec![ple_head_dim as u64, ple_rows],
                    ggml_type_u32: 20,
                    data: ple_data,
                }],
            );

            if with_mmproj {
                let vh = 64usize;
                let vinter = 128usize;
                let merge_w = 4 * vh;
                let mut vt = vec![
                    GgufTensorDef {
                        name: "v.patch_embd.weight".to_owned(),
                        dims: vec![2, 2, 3, vh as u64],
                        ggml_type_u32: 30,
                        data: gen_bf16(&mut rng, vh * 12, 0.1),
                    },
                    GgufTensorDef {
                        name: "v.patch_embd.weight.1".to_owned(),
                        dims: vec![2, 2, 3, vh as u64],
                        ggml_type_u32: 30,
                        data: gen_bf16(&mut rng, vh * 12, 0.1),
                    },
                    GgufTensorDef {
                        name: "v.patch_embd.bias".to_owned(),
                        dims: vec![vh as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, vh, 0.05, 0.0),
                    },
                    GgufTensorDef {
                        name: "v.position_embd.weight".to_owned(),
                        dims: vec![vh as u64, 16],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, 16 * vh, 0.05, 0.0),
                    },
                ];
                for i in 0..2usize {
                    let p = format!("v.blk.{i}");
                    vt.push(GgufTensorDef {
                        name: format!("{p}.ln1.weight"),
                        dims: vec![vh as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, vh, 0.05, 1.0),
                    });
                    vt.push(GgufTensorDef {
                        name: format!("{p}.ln1.bias"),
                        dims: vec![vh as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, vh, 0.02, 0.0),
                    });
                    vt.push(GgufTensorDef {
                        name: format!("{p}.attn_qkv.weight"),
                        dims: vec![vh as u64, (3 * vh) as u64],
                        ggml_type_u32: 30,
                        data: gen_bf16(&mut rng, 3 * vh * vh, 0.06),
                    });
                    vt.push(GgufTensorDef {
                        name: format!("{p}.attn_qkv.bias"),
                        dims: vec![(3 * vh) as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, 3 * vh, 0.02, 0.0),
                    });
                    vt.push(GgufTensorDef {
                        name: format!("{p}.attn_out.weight"),
                        dims: vec![vh as u64, vh as u64],
                        ggml_type_u32: 30,
                        data: gen_bf16(&mut rng, vh * vh, 0.06),
                    });
                    vt.push(GgufTensorDef {
                        name: format!("{p}.attn_out.bias"),
                        dims: vec![vh as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, vh, 0.02, 0.0),
                    });
                    vt.push(GgufTensorDef {
                        name: format!("{p}.ln2.weight"),
                        dims: vec![vh as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, vh, 0.05, 1.0),
                    });
                    vt.push(GgufTensorDef {
                        name: format!("{p}.ln2.bias"),
                        dims: vec![vh as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, vh, 0.02, 0.0),
                    });
                    vt.push(GgufTensorDef {
                        name: format!("{p}.ffn_up.weight"),
                        dims: vec![vh as u64, vinter as u64],
                        ggml_type_u32: 30,
                        data: gen_bf16(&mut rng, vinter * vh, 0.06),
                    });
                    vt.push(GgufTensorDef {
                        name: format!("{p}.ffn_up.bias"),
                        dims: vec![vinter as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, vinter, 0.02, 0.0),
                    });
                    vt.push(GgufTensorDef {
                        name: format!("{p}.ffn_down.weight"),
                        dims: vec![vinter as u64, vh as u64],
                        ggml_type_u32: 30,
                        data: gen_bf16(&mut rng, vh * vinter, 0.06),
                    });
                    vt.push(GgufTensorDef {
                        name: format!("{p}.ffn_down.bias"),
                        dims: vec![vh as u64],
                        ggml_type_u32: 0,
                        data: gen_f32(&mut rng, vh, 0.02, 0.0),
                    });
                }
                vt.push(GgufTensorDef {
                    name: "v.post_ln.weight".to_owned(),
                    dims: vec![vh as u64],
                    ggml_type_u32: 0,
                    data: gen_f32(&mut rng, vh, 0.05, 1.0),
                });
                vt.push(GgufTensorDef {
                    name: "v.post_ln.bias".to_owned(),
                    dims: vec![vh as u64],
                    ggml_type_u32: 0,
                    data: gen_f32(&mut rng, vh, 0.02, 0.0),
                });
                vt.push(GgufTensorDef {
                    name: "mm.0.weight".to_owned(),
                    dims: vec![merge_w as u64, merge_w as u64],
                    ggml_type_u32: 30,
                    data: gen_bf16(&mut rng, merge_w * merge_w, 0.05),
                });
                vt.push(GgufTensorDef {
                    name: "mm.0.bias".to_owned(),
                    dims: vec![merge_w as u64],
                    ggml_type_u32: 0,
                    data: gen_f32(&mut rng, merge_w, 0.02, 0.0),
                });
                vt.push(GgufTensorDef {
                    name: "mm.2.weight".to_owned(),
                    dims: vec![merge_w as u64, h as u64],
                    ggml_type_u32: 30,
                    data: gen_bf16(&mut rng, h * merge_w, 0.05),
                });
                vt.push(GgufTensorDef {
                    name: "mm.2.bias".to_owned(),
                    dims: vec![h as u64],
                    ggml_type_u32: 0,
                    data: gen_f32(&mut rng, h, 0.02, 0.0),
                });
                write_gguf(
                    &dir.join("mmproj-qwen4exp-unit-BF16.gguf"),
                    &[
                        ("general.architecture", GgufKv::Str("clip".to_owned())),
                        ("general.type", GgufKv::Str("mmproj".to_owned())),
                        (
                            "clip.projector_type",
                            GgufKv::Str(QWEN3VL_MERGER_PROJECTOR_TYPE.to_owned()),
                        ),
                        ("clip.has_vision_encoder", GgufKv::Bool(true)),
                        ("clip.vision.embedding_length", GgufKv::U32(vh as u32)),
                        ("clip.vision.block_count", GgufKv::U32(2)),
                        ("clip.vision.attention.head_count", GgufKv::U32(4)),
                        (
                            "clip.vision.feed_forward_length",
                            GgufKv::U32(vinter as u32),
                        ),
                        ("clip.vision.patch_size", GgufKv::U32(2)),
                        ("clip.vision.image_size", GgufKv::U32(8)),
                        (
                            "clip.vision.image_mean",
                            GgufKv::ArrF32(vec![0.5, 0.5, 0.5]),
                        ),
                        ("clip.vision.image_std", GgufKv::ArrF32(vec![0.5, 0.5, 0.5])),
                        (
                            "clip.vision.attention.layer_norm_epsilon",
                            GgufKv::F32(qwen4::VISION_NORM_EPS),
                        ),
                        ("clip.vision.spatial_merge_size", GgufKv::U32(2)),
                        ("clip.vision.projection_dim", GgufKv::U32(h as u32)),
                        (
                            "clip.vision.is_deepstack_layers",
                            GgufKv::ArrBool(vec![false, false]),
                        ),
                    ],
                    &vt,
                );
            }
            dir
        }

        #[test]
        fn qwen4exp_gguf_resident_ple_pressure_shedding_hot_stats_and_no_dflash_kernels() {
            let dir = build_minimal_qwen4exp_dir("gguf_ple_pressure", true);
            let cold_dir = make_gguf_temp_dir("gguf_ple_pressure_cold");
            let pressure = ControllablePressure::new();

            let pcfg = PrefixCacheConfig {
                page_size: 32,
                gdn_chunk: 1,
                hot_bytes: 2 * 1024 * 1024,
                ttl_ms: 300_000,
                admission_total_bytes: 512 * 1024 * 1024,
                admission_session_bytes: 256 * 1024 * 1024,
                salt: "qwen4-gguf-unit".to_string(),
                cold_dir: Some(cold_dir.clone()),
                cold_disk_quota: Some(256 * 1024 * 1024),
            };
            let cfg_vision = EngineConfig {
                context: 384,
                queue_capacity: 4,
                max_concurrency: 2,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache: Some(pcfg.clone()),
                speculative: None,
                disable_ane_accelerate: true,
                kv_format: metal::kv_pool::KvFormat::Bf16,
                kv_pool_bytes: None,
                activation_format: metal::nn::ActivationFormat::Bf16,
                gpu_keepalive: false,
                max_images: crate::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            };

            let mut res = load_qwen4_resident(
                &dir,
                &cfg_vision,
                None,
                pressure.clone(),
                EngineOpenOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::ForceResident),
            )
            .expect("open qwen4exp GGUF resident with mmproj");
            assert!(res.model.is_gguf());
            assert!(
                !res.compiled_dflash_kernels,
                "GGUF v1 without speculative decoding must skip DFlash2 kernel compilation"
            );
            assert!(res.model.vision().is_some(), "mmproj must auto-discover");
            assert!(res.ple_host_cache_budget_bytes > 0);
            let vision_layout = res.resolved_layout_tag.clone().expect("layout tag present");
            assert!(
                vision_layout.contains("/mmproj=bf16/"),
                "vision layout tag must encode active mmproj: {vision_layout}"
            );

            // Populate BOTH hot prefix cache (>= 128 tokens) AND IQ4_NL PLE Clock-LRU!
            // Submit 3 distinct prompts so prefix cache exceeds the 25% Warn floor.
            for idx in 0..3usize {
                let long_prompt = format!(
                    "prompt_{idx}_ {}",
                    "alpha beta gamma delta epsilon zeta eta theta ".repeat(4)
                );
                let mut req = GenerationRequest::from_prompt(long_prompt);
                req.max_tokens = Some(4);
                req.ignore_eos = true;
                let (j, s) = make_job_pair(req);
                res.run(j);
                let (_, out) = drain_job_stream(s);
                assert_eq!(out.generated_tokens, 4);
            }

            // Flush async checkpoint persistence so prefix cache live_bytes > 0.
            if let Some(worker) = res.ckpt_worker.take() {
                drop(worker);
            }
            let prefix_before = res
                .prefix_cache
                .as_ref()
                .map(|m| m.lock().unwrap().live_bytes)
                .unwrap_or(0);
            assert!(
                prefix_before > 0,
                "hot prefix cache must hold checkpoints after >=128-token prompts"
            );
            let ple_before = res.model.ple_host_cache_resident_bytes();
            assert!(
                ple_before > 0,
                "GGUF PLE Clock-LRU must hold cached rows after inference"
            );
            let stats_before = res
                .hot_cache_stats()
                .expect("HotCacheStats must report combined prefix + PLE host bytes");
            assert_eq!(
                stats_before.live_bytes,
                (prefix_before + ple_before) as u64,
                "HotCacheStats.live_bytes must equal prefix_live + ple_live"
            );
            assert!(
                stats_before.hot_bytes >= res.ple_host_cache_budget_bytes as u64,
                "HotCacheStats.hot_bytes must include PLE Clock-LRU budget"
            );

            // Rising-edge Warn must shed PLE Clock-LRU rows incrementally!
            pressure.set(MemoryPressureLevel::Warn);
            res.on_memory_pressure();
            let ple_after_warn = res.model.ple_host_cache_resident_bytes();
            assert!(
                ple_after_warn < ple_before,
                "Warn pressure must shed PLE Clock-LRU bytes (before={ple_before}, after={ple_after_warn}, stats_before={stats_before:?})"
            );

            // Critical pressure must clear BOTH hot prefix cache AND PLE Clock-LRU completely!
            pressure.set(MemoryPressureLevel::Critical);
            res.on_memory_pressure();
            assert_eq!(
                res.model.ple_host_cache_resident_bytes(),
                0,
                "Critical pressure must clear PLE Clock-LRU to 0 bytes"
            );
            let prefix_live_after_critical = res
                .prefix_cache
                .as_ref()
                .map(|m| m.lock().unwrap().live_bytes)
                .unwrap_or(0);
            assert_eq!(
                prefix_live_after_critical, 0,
                "Critical pressure must evict hot prefix cache to 0 bytes"
            );
            drop(res);

            // Re-open with `--no-vision` and verify ColdTier layout tag strictly differs.
            let cfg_no_vision = EngineConfig {
                disable_vision: true,
                ..cfg_vision
            };
            let res_no_vis = load_qwen4_resident(
                &dir,
                &cfg_no_vision,
                None,
                ControllablePressure::new(),
                EngineOpenOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::ForceResident),
            )
            .expect("open qwen4exp GGUF resident with --no-vision");
            assert!(res_no_vis.model.vision().is_none());
            let no_vis_layout = res_no_vis
                .resolved_layout_tag
                .clone()
                .expect("layout tag present");
            assert!(
                no_vis_layout.contains("/mmproj=off"),
                "--no-vision layout tag must encode mmproj=off: {no_vis_layout}"
            );
            assert_ne!(
                vision_layout, no_vis_layout,
                "ColdTier layout tag must isolate mmproj active vs --no-vision"
            );
            drop(res_no_vis);

            // Re-open with ExpertResidencyPolicy::CappedBytes and confirm PLE Clock-LRU
            // budget stays non-zero (not zeroed by pre-open unstreamed weight estimate).
            let res_capped = load_qwen4_resident(
                &dir,
                &cfg_no_vision,
                None,
                ControllablePressure::new(),
                EngineOpenOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::CappedBytes(8 * 1024 * 1024)),
            )
            .expect("open qwen4exp GGUF resident with CappedBytes");
            assert!(
                res_capped.ple_host_cache_budget_bytes > 0,
                "CappedBytes streamed MoE must keep PLE Clock-LRU budget > 0"
            );
            drop(res_capped);

            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&cold_dir);
        }
    }
}
