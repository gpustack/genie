#![forbid(unsafe_code)]

//! `DeepSeek-V4.1-Flash` 40-layer (generic `num_layers`) GPU runtime supporting
//! `M = 1` decode, chunked prefill (`M >= 1`), multi-sequence continuous batching
//! (`c = 1..=8`), demand-paged KV/Indexer/SWA state, prefix-cache snapshots,
//! optional hidden-state tap hooks (DSpark `[37, 38, 39]`), and NVMe `IQ4_NL`
//! Engram streaming + async prefetch.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use blocks::engram::{EngramCacheStats, IQ4_NL_BLOCK_VALUES};
use blocks::gguf_tokenizer::{GgufTokenizer, GgufTokenizerError};
use blocks::moe_cache::{
    plan_moe_residency, ExpertHotsetProfile, ExpertResidencyMode, ExpertResidencyPolicy,
    MoeCacheError, MoeLayerCache, StepPhase, UmaResidencyInputs, UmaResidencyPlan,
};
use metal::io::{AnyIoTransport, ExpertIoTransport, IoBatchOp, IoError, ShardReadSpan};
use metal::metallib::{GGML_DEQUANT_KERNELS, GGML_LINEAR_KERNELS, GGML_MOE_KERNELS};
use metal::nn::dsa::{
    encode_dsa_twolevel_block_topk, encode_dsa_twolevel_fine_topk, encode_dsa_twolevel_score,
    encode_dsa_twolevel_score_candidates, encode_dsa_twolevel_select_candidates,
    required_dsa_kernels, DsaKeyDtype, DsaTwoLevelBlockTopkShape, DsaTwoLevelFineTopkShape,
    DsaTwoLevelScoreCandShape, DsaTwoLevelScoreShape, DsaTwoLevelSelectCandShape,
    DEFAULT_DSA_CAND_PIN,
};
use metal::nn::ggml_linear::{
    encode_ggml_embed_gather, encode_ggml_f32_to_f16, encode_ggml_linear,
    encode_ggml_q5_k_grouped_gemv, GgmlLinearScratch, GgmlLinearShape, GgmlWeight,
    GgmlWeightFormat, GGML_MAX_PANEL_BYTES,
};
use metal::nn::ihc_engram::{
    encode_engram_direct_gate_apply, encode_ihc_expand_4stream, encode_iq4_nl_unpack_rows,
    encode_mhc_post_combine, encode_mhc_pre_collapse, encode_mhc_sinkhorn_mixes,
    encode_mhc_stream_mean, required_ihc_engram_kernels, EngramDirectGateShape, Iq4NlOutDtype,
    MhcSinkhornShape, DEFAULT_DIRECT_ENGRAM_GATE_FLOOR, IHC_NUM_STREAMS,
};
use metal::nn::loop_ops::{
    encode_add_f32, encode_bf16_matmul_f32, encode_copy_f32, encode_f32_matmul_row,
    encode_moe_route_topk_configured, required_loop_ops_kernels, MoeActivationKind,
    MoeGroupedWorkspace, MoeNoAuxTcConfig, MoeRouterConfig, MoeRoutingFunc,
};
use metal::nn::mla::{
    encode_grouped_linear, encode_hybrid_kv_attn, encode_kv_compress_gated_pool2,
    encode_rope_trailing_yarn_f32, encode_transpose_gtd_to_tgd_f32,
    encode_transpose_tgd_to_gtd_f32, required_mla_kernels, GroupedLinearShape,
    GroupedLinearWeightDtype, HybridKvAttnMode, HybridKvAttnShape, HybridKvDtype,
    KvCompressPool2Shape, TrailingYarnRopeShape,
};
use metal::nn::moe::{
    encode_ggml_moe, encode_ggml_moe_wave, encode_moe_combine_canonical, encode_pre_clamped_swiglu,
    required_ggml_moe_kernels, GgmlMoeRouterLaunch, GgmlMoeWeightSlice, MoeCombineEpilogue,
};
use metal::nn::moe_pool::{MoeLayerSlotPool, MoeSlotPool, MoeSlotWriteTarget, MoeStreamWorkspace};
use metal::nn::response_verify::required_response_verify_kernels;
use metal::nn::{
    encode_embed_gather_bf16, encode_rmsnorm, Buffer, Device, Encoder, GpuError,
    EMBED_GATHER_BF16_KERNEL, EMBED_GATHER_F32_KERNEL, F16_MATMUL_MMA_TILED_KERNEL,
    MMA_F32_TO_F16_KERNEL, RMSNORM_KERNEL,
};

use crate::cache::{
    DeepSeekV4CacheError, DeepSeekV4FlashState, DeepSeekV4PrefixSnapshot,
    DEFAULT_SWA_CHUNK_HEADROOM,
};
use crate::config::{DeepSeekV4ConfigError, DeepSeekV4FlashConfig, EXPERT_GATING_SQRTSOFTPLUS};
use crate::engram::{
    EngramBatchStats, EngramPrefetchTicket, EngramStoreError, NvmeIq4NlEngramStore,
    DEFAULT_ENGRAM_CACHE_BYTES, DEFAULT_ENGRAM_PREAD_THREADS, ENGRAM_DEAD_TOKEN,
};
use crate::weights::{
    DeepSeekV4FlashWeights, DeepSeekV4MoeDiskIndex, DeepSeekV4MoeLayerDiskIndex,
    DeepSeekV4WeightsError, DenseLinearWeight, GgmlMoeTensorDiskSpan, RoutedExpertWeight,
};

/// Default chunk size used when [`DeepSeekV4FlashModel::prefill`] splits long prompts.
///
/// Sized to `512` to amortize all 384 sparse-MoE routed experts across 4× more
/// tokens than `128` and to exceed `GGML_TILED_DEQUANT_MIN_ROWS` (`320`) so
/// `Q5_K`/`Q8_0` dense projections engage `f16_matmul_mma_tiled`.
pub const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 512;

/// Default maximum tokens sized into the reusable GPU forward scratch pool.
pub const DEFAULT_MAX_BATCH_TOKENS: usize = 512;

/// Default chunk size for [`DeepSeekV4FlashModel::eval_ppl`] keeping full-vocabulary
/// FP32 logit scratch bounded while amortizing MoE/dense weight bandwidth.
pub const DEFAULT_EVAL_PPL_CHUNK_TOKENS: usize = 128;

/// Teacher-forced negative log-likelihood and perplexity summary (`genie eval-ppl`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerplexityReport {
    pub total_nll: f64,
    pub token_count: usize,
    pub mean_nll: f64,
    pub perplexity: f64,
}

fn row_nll_f64(row: &[f32], target: usize) -> Result<f64, DeepSeekV4ModelError> {
    if row.is_empty() {
        return Err(DeepSeekV4ModelError::InvalidInput(
            "eval_ppl logit row must be non-empty".to_owned(),
        ));
    }
    if target >= row.len() {
        return Err(DeepSeekV4ModelError::InvalidInput(format!(
            "eval_ppl target token {target} >= vocab_size {}",
            row.len()
        )));
    }
    let mut max_logit = f64::NEG_INFINITY;
    for (idx, &val) in row.iter().enumerate() {
        if !val.is_finite() {
            return Err(DeepSeekV4ModelError::InvalidInput(format!(
                "eval_ppl encountered non-finite logit {val} at vocab index {idx}"
            )));
        }
        let v = f64::from(val);
        if v > max_logit {
            max_logit = v;
        }
    }
    let sum_exp: f64 = row
        .iter()
        .map(|&val| (f64::from(val) - max_logit).exp())
        .sum();
    let log_sum_exp = max_logit + sum_exp.ln();
    let nll = log_sum_exp - f64::from(row[target]);
    if !nll.is_finite() {
        return Err(DeepSeekV4ModelError::InvalidInput(format!(
            "eval_ppl produced non-finite NLL {nll} for target token {target}"
        )));
    }
    Ok(nll)
}

fn chunk_nll_sum_f64(
    logits: &[f32],
    targets: &[u32],
    vocab_size: usize,
) -> Result<f64, DeepSeekV4ModelError> {
    let expected = targets.len().checked_mul(vocab_size).ok_or_else(|| {
        DeepSeekV4ModelError::InvalidInput(
            "eval_ppl targets.len() * vocab_size overflow".to_owned(),
        )
    })?;
    if logits.len() != expected {
        return Err(DeepSeekV4ModelError::InvalidInput(format!(
            "eval_ppl expected {expected} logits ({} rows x {vocab_size} vocab), got {}",
            targets.len(),
            logits.len()
        )));
    }
    let mut total = 0.0f64;
    for (local_row, &target) in targets.iter().enumerate() {
        let row = &logits[local_row * vocab_size..(local_row + 1) * vocab_size];
        total += row_nll_f64(row, target as usize)?;
    }
    Ok(total)
}

fn perplexity_report_from_nll(
    total_nll: f64,
    token_count: usize,
) -> Result<PerplexityReport, DeepSeekV4ModelError> {
    if token_count == 0 {
        return Err(DeepSeekV4ModelError::InvalidInput(
            "eval_ppl token_count must be >= 1".to_owned(),
        ));
    }
    let mean_nll = total_nll / (token_count as f64);
    let perplexity = mean_nll.exp();
    if !total_nll.is_finite() || !mean_nll.is_finite() || !perplexity.is_finite() {
        return Err(DeepSeekV4ModelError::InvalidInput(format!(
            "eval_ppl produced non-finite summary: total_nll={total_nll}, mean_nll={mean_nll}, perplexity={perplexity}"
        )));
    }
    Ok(PerplexityReport {
        total_nll,
        token_count,
        mean_nll,
        perplexity,
    })
}

/// Options for opening [`DeepSeekV4FlashModel`].
#[derive(Debug, Clone)]
pub struct DeepSeekV4OpenOptions {
    /// Additional GGUF shard paths (e.g. explicit `--ple` / `--gguf-shard` override).
    pub extra_gguf_shards: Vec<PathBuf>,
    /// Host-RAM byte budget for the compressed `144 B` `IQ4_NL` Engram Clock-LRU.
    pub engram_cache_bytes: usize,
    /// Number of per-worker `F_NOCACHE` `pread` descriptors for NVMe Engram (`16`).
    pub engram_pread_threads: usize,
    /// Optional initial hidden-state tap layers (e.g. `[37, 38, 39]` for DSpark).
    pub tap_layers: Vec<usize>,
    /// Maximum tokens per forward step reserved in scratch (`>= 1`).
    pub max_batch_tokens: usize,
    /// Optional FP16 panel scratch cap in bytes for `M >= 320` `N`-paneled GGML linear.
    pub panel_scratch_bytes: usize,
    /// Routed-MoE expert residency policy (`Auto`, `ForceResident`, or `CappedBytes`).
    pub expert_residency: ExpertResidencyPolicy,
    /// Optional override for physical UMA bytes used by residency planning (`None` queries macOS).
    pub total_uma_bytes: Option<u64>,
    /// Additional fixed non-expert memory reservation (active sessions, scratch, OS reserve)
    /// subtracted from usable UMA before planning `MoeSlotPool` slot counts.
    pub fixed_non_expert_reserve_bytes: usize,
    /// Optional validated local `ExpertHotsetProfile` used to prewarm `MoeSlotPool` at open.
    pub hotset_profile: Option<ExpertHotsetProfile>,
}

impl Default for DeepSeekV4OpenOptions {
    fn default() -> Self {
        Self {
            extra_gguf_shards: Vec::new(),
            engram_cache_bytes: DEFAULT_ENGRAM_CACHE_BYTES,
            engram_pread_threads: DEFAULT_ENGRAM_PREAD_THREADS,
            tap_layers: Vec::new(),
            max_batch_tokens: DEFAULT_MAX_BATCH_TOKENS,
            panel_scratch_bytes: GGML_MAX_PANEL_BYTES,
            expert_residency: ExpertResidencyPolicy::Auto,
            total_uma_bytes: None,
            fixed_non_expert_reserve_bytes: 0,
            hotset_profile: None,
        }
    }
}

/// Controls which output rows compute the final `output_norm` + `output.weight` logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeepSeekV4LogitMode {
    /// Skip final `output_norm` + `output.weight` projection (for intermediate prefill chunks).
    None,
    /// Only the final token of each sequence (`[1, vocab_size]` per lane).
    LastTokenPerLane,
    /// Every token of each sequence (`[lane_tokens, vocab_size]` per lane).
    AllTokens,
}

/// One contiguous input span for multimodal `DeepSeek-V4.1-Flash` execution.
#[derive(Debug, Clone, Copy)]
pub enum DeepSeekV4InputSegment<'a> {
    /// Text token IDs embedded via `token_embd.weight`, hashed through Engram,
    /// and routed with `exp_probs_b`.
    Text(&'a [u32]),
    /// Pre-computed vision embeddings (`[token_count, hidden_size]` row-major FP32)
    /// injected directly into the residual stream with `engram_keep = 0.0`,
    /// [`ENGRAM_DEAD_TOKEN`] rolling history entries, and vision router bias
    /// `exp_probs_b_vl` (falling back to `exp_probs_b` when absent).
    ImageEmbeddings {
        embeddings_f32: &'a [f32],
        token_count: usize,
    },
}

impl DeepSeekV4InputSegment<'_> {
    /// Number of sequence positions contributed by this segment.
    pub const fn token_count(&self) -> usize {
        match self {
            Self::Text(tokens) => tokens.len(),
            Self::ImageEmbeddings { token_count, .. } => *token_count,
        }
    }

    /// Whether this segment contributes zero sequence positions.
    pub const fn is_empty(&self) -> bool {
        self.token_count() == 0
    }

    /// Whether this segment carries pre-computed image embeddings.
    pub const fn is_image(&self) -> bool {
        matches!(self, Self::ImageEmbeddings { .. })
    }

    fn validate(&self, hidden_size: usize) -> Result<(), DeepSeekV4ModelError> {
        if let Self::ImageEmbeddings {
            embeddings_f32,
            token_count,
        } = self
        {
            let expected = token_count.checked_mul(hidden_size).ok_or_else(|| {
                DeepSeekV4ModelError::InvalidInput(
                    "ImageEmbeddings token_count * hidden_size overflow".to_owned(),
                )
            })?;
            if embeddings_f32.len() != expected {
                return Err(DeepSeekV4ModelError::InvalidInput(format!(
                    "ImageEmbeddings length {} != token_count ({token_count}) * hidden_size ({hidden_size}) = {expected}",
                    embeddings_f32.len()
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowRun {
    start: usize,
    len: usize,
    is_image: bool,
}

fn coalesce_row_runs(spans: &[(usize, bool)]) -> Vec<RowRun> {
    let mut runs: Vec<RowRun> = Vec::new();
    let mut cursor = 0usize;
    for &(len, is_image) in spans {
        if len == 0 {
            continue;
        }
        if let Some(last) = runs.last_mut() {
            if last.is_image == is_image {
                last.len += len;
                cursor += len;
                continue;
            }
        }
        runs.push(RowRun {
            start: cursor,
            len,
            is_image,
        });
        cursor += len;
    }
    runs
}

fn f32_slice_to_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn next_history_after_text(existing: &[i32], chunk: &[u32], cap: usize) -> Vec<i32> {
    if cap == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(cap);
    if chunk.len() < cap {
        let need = (cap - chunk.len()).min(existing.len());
        out.extend_from_slice(&existing[existing.len() - need..]);
    }
    let start = chunk.len().saturating_sub(cap);
    for &tok in &chunk[start..] {
        out.push(i32::try_from(tok).unwrap_or(ENGRAM_DEAD_TOKEN));
    }
    out
}

fn next_history_after_dead(existing: &[i32], dead_count: usize, cap: usize) -> Vec<i32> {
    if cap == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(cap);
    let push_dead = dead_count.min(cap);
    if push_dead < cap {
        let need = (cap - push_dead).min(existing.len());
        out.extend_from_slice(&existing[existing.len() - need..]);
    }
    out.extend(std::iter::repeat_n(ENGRAM_DEAD_TOKEN, push_dead));
    out
}

/// Output produced for one sequence lane by a forward pass.
#[derive(Debug, Clone)]
pub struct DeepSeekV4ForwardOutput {
    /// Flattened FP32 logits (`[num_logit_rows, vocab_size]`).
    pub logits: Vec<f32>,
    /// Number of logit rows (`1` for `LastTokenPerLane`, `lane_tokens` for `AllTokens`).
    pub logit_rows: usize,
    /// Optional DSpark 4-stream mean hidden-state taps keyed by layer index (`[lane_tokens, hidden_size]`).
    pub hidden_taps: BTreeMap<usize, Vec<f32>>,
    /// Engram host-cache/NVMe statistics accumulated during this step.
    pub engram_stats: EngramBatchStats,
}

/// Errors returned by [`DeepSeekV4FlashModel`].
#[derive(Debug)]
pub enum DeepSeekV4ModelError {
    Config(DeepSeekV4ConfigError),
    Weights(DeepSeekV4WeightsError),
    Tokenizer(GgufTokenizerError),
    Engram(EngramStoreError),
    Cache(DeepSeekV4CacheError),
    MoeCache(MoeCacheError),
    Io(IoError),
    Gpu(GpuError),
    InvalidInput(String),
}

impl From<DeepSeekV4ConfigError> for DeepSeekV4ModelError {
    fn from(err: DeepSeekV4ConfigError) -> Self {
        Self::Config(err)
    }
}
impl From<DeepSeekV4WeightsError> for DeepSeekV4ModelError {
    fn from(err: DeepSeekV4WeightsError) -> Self {
        Self::Weights(err)
    }
}
impl From<GgufTokenizerError> for DeepSeekV4ModelError {
    fn from(err: GgufTokenizerError) -> Self {
        Self::Tokenizer(err)
    }
}
impl From<EngramStoreError> for DeepSeekV4ModelError {
    fn from(err: EngramStoreError) -> Self {
        Self::Engram(err)
    }
}
impl From<DeepSeekV4CacheError> for DeepSeekV4ModelError {
    fn from(err: DeepSeekV4CacheError) -> Self {
        Self::Cache(err)
    }
}
impl From<MoeCacheError> for DeepSeekV4ModelError {
    fn from(err: MoeCacheError) -> Self {
        Self::MoeCache(err)
    }
}
impl From<IoError> for DeepSeekV4ModelError {
    fn from(err: IoError) -> Self {
        Self::Io(err)
    }
}
impl From<GpuError> for DeepSeekV4ModelError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

impl fmt::Display for DeepSeekV4ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(e) => fmt::Display::fmt(e, f),
            Self::Weights(e) => fmt::Display::fmt(e, f),
            Self::Tokenizer(e) => fmt::Display::fmt(e, f),
            Self::Engram(e) => fmt::Display::fmt(e, f),
            Self::Cache(e) => fmt::Display::fmt(e, f),
            Self::MoeCache(e) => fmt::Display::fmt(e, f),
            Self::Io(e) => fmt::Display::fmt(e, f),
            Self::Gpu(e) => fmt::Display::fmt(e, f),
            Self::InvalidInput(msg) => write!(f, "invalid deepseek_v4_flash input: {msg}"),
        }
    }
}

impl std::error::Error for DeepSeekV4ModelError {}

/// Collect every Metal kernel required to execute [`DeepSeekV4FlashModel`].
pub fn required_deepseek_v4_flash_kernels() -> Vec<&'static str> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut push = |name: &'static str| {
        if seen.insert(name) {
            out.push(name);
        }
    };

    push(RMSNORM_KERNEL);
    push(MMA_F32_TO_F16_KERNEL);
    push(F16_MATMUL_MMA_TILED_KERNEL);
    push(EMBED_GATHER_BF16_KERNEL);
    push(EMBED_GATHER_F32_KERNEL);
    push("moe_f32_to_f16_sat");

    for &k in GGML_DEQUANT_KERNELS {
        push(k);
    }
    for &k in GGML_LINEAR_KERNELS {
        push(k);
    }
    for &k in GGML_MOE_KERNELS {
        push(k);
    }
    for k in required_ggml_moe_kernels() {
        push(k);
    }
    for k in required_loop_ops_kernels() {
        push(k);
    }
    for k in required_mla_kernels() {
        push(k);
    }
    for k in required_dsa_kernels() {
        push(k);
    }
    for k in required_ihc_engram_kernels() {
        push(k);
    }
    for k in required_response_verify_kernels() {
        push(k);
    }
    out
}

/// Reusable GPU scratch workspace allocated once per model and grown on demand.
struct ForwardScratch {
    max_tokens: usize,
    max_idx_score_elems: usize,
    max_blk_score_elems: usize,
    max_logit_rows: usize,

    token_ids: Buffer,
    inp_embd: Buffer,
    inp_4s: Buffer,
    flat_normed: Buffer,
    ones_4h: Buffer,

    hc_mixes: Buffer,
    attn_pre: Buffer,
    attn_post: Buffer,
    attn_comb: Buffer,
    ffn_pre: Buffer,
    ffn_post: Buffer,
    ffn_comb: Buffer,
    prev_ffn_pre: Buffer,

    cur_h: Buffer,
    normed_h: Buffer,
    qr_raw: Buffer,
    qr_normed: Buffer,
    q_buf: Buffer,
    kv_raw: Buffer,
    kv_normed: Buffer,
    kv_roped: Buffer,
    kv_f16: Buffer,

    comp_raw: Buffer,
    comp_gate_logits: Buffer,
    comp_normed: Buffer,
    comp_roped: Buffer,
    comp_pair_pos: Buffer,

    ik_raw: Buffer,
    ik_normed: Buffer,
    ik_roped: Buffer,
    iq_buf: Buffer,
    iw_buf: Buffer,

    idx_scores: Buffer,
    blk_scores: Buffer,
    cand_blocks: Buffer,
    cand_counts: Buffer,
    cand_scores: Buffer,
    cand_tok_ids: Buffer,
    sel_indices: Buffer,
    sel_counts: Buffer,

    attn_raw_out: Buffer,
    o_a_in_gtd: Buffer,
    o_a_out_gtd: Buffer,
    o_a_out: Buffer,
    attn_out: Buffer,

    router_logits: Buffer,
    moe_out: Buffer,
    moe_ws: MoeGroupedWorkspace,
    sh_gate: Buffer,
    sh_up: Buffer,
    sh_inter: Buffer,
    sh_out: Buffer,
    ffn_out: Buffer,

    engram_raw: Option<Buffer>,
    engram_keep: Option<Buffer>,
    engram_unpacked: Option<Buffer>,
    engram_kv_out: Option<Buffer>,

    x_half_shared: Buffer,
    w_tiled: Option<Buffer>,

    final_h: Buffer,
    final_normed: Buffer,
    logits: Buffer,
    tap_buffers: BTreeMap<usize, Buffer>,
    last_tap_total_tokens: usize,
}

impl ForwardScratch {
    fn allocate(
        device: &Device,
        config: &DeepSeekV4FlashConfig,
        max_tokens: usize,
        panel_scratch_bytes: usize,
        tap_layers: &[usize],
    ) -> Result<Self, GpuError> {
        let t = max_tokens.max(1);
        let h = config.hidden_size;
        let n_head = config.num_q_heads;
        let hd = config.head_dim;
        let q_rank = config.q_lora_rank;
        let o_groups = config.output_group_count;
        let o_rank = config.output_lora_rank;
        let idx_nh = config.indexer.num_heads;
        let idx_hd = config.indexer.key_length;
        let top_k = config.indexer.top_k;
        let cand_bs = config.indexer.candidate_block_size.max(1);
        let cand_topk_blk = config.indexer.candidate_top_k_blocks.max(1);
        let n_exp = config.moe.num_experts;
        let exp_ff = config.moe.expert_intermediate_size;
        let sh_ff = (exp_ff * config.moe.shared_expert_count).max(1);

        let ones_bytes: Vec<u8> = std::iter::repeat_n(1.0f32.to_le_bytes(), IHC_NUM_STREAMS * h)
            .flatten()
            .collect();
        let ones_4h = device.buffer_from_bytes(&ones_bytes)?;

        let max_in_features = [
            IHC_NUM_STREAMS * h,
            h,
            q_rank,
            n_head * hd,
            o_groups * o_rank,
            exp_ff,
            sh_ff,
            config.engram.as_ref().map_or(0, |e| e.concat_width()),
        ]
        .into_iter()
        .max()
        .unwrap_or(h);

        let initial_idx_score_elems = (t * 256).max(1024);
        let initial_blk_score_elems = (t * 64).max(256);

        let (engram_raw, engram_keep, engram_unpacked, engram_kv_out) = if let Some(ec) =
            &config.engram
        {
            let n_ple = ec.layers.len().max(1);
            let row_bytes =
                (ec.head_dim / IQ4_NL_BLOCK_VALUES) * blocks::engram::IQ4_NL_BLOCK_BYTES;
            let raw_bytes = n_ple * t * ec.heads_per_layer() * row_bytes;
            (
                Some(device.buffer(raw_bytes.max(64))?),
                Some(device.buffer((t * size_of::<f32>()).max(64))?),
                Some(device.buffer((t * ec.concat_width() * size_of::<f32>()).max(64))?),
                Some(device.buffer((t * (IHC_NUM_STREAMS + 1) * h * size_of::<f32>()).max(64))?),
            )
        } else {
            (None, None, None, None)
        };

        let w_tiled = if panel_scratch_bytes >= 64 * h * size_of::<u16>() {
            let capped = panel_scratch_bytes.min(GGML_MAX_PANEL_BYTES);
            Some(device.buffer(capped)?)
        } else {
            None
        };

        let mut tap_buffers = BTreeMap::new();
        for &l in tap_layers {
            if l < config.num_layers {
                tap_buffers.insert(l, device.buffer(t * h * size_of::<f32>())?);
            }
        }

        Ok(Self {
            max_tokens: t,
            max_idx_score_elems: initial_idx_score_elems,
            max_blk_score_elems: initial_blk_score_elems,
            max_logit_rows: t,

            token_ids: device.buffer((t * size_of::<u32>()).max(64))?,
            inp_embd: device.buffer(t * h * size_of::<f32>())?,
            inp_4s: device.buffer(t * IHC_NUM_STREAMS * h * size_of::<f32>())?,
            flat_normed: device.buffer(t * IHC_NUM_STREAMS * h * size_of::<f32>())?,
            ones_4h,

            hc_mixes: device.buffer(t * 24 * size_of::<f32>())?,
            attn_pre: device.buffer(t * IHC_NUM_STREAMS * size_of::<f32>())?,
            attn_post: device.buffer(t * IHC_NUM_STREAMS * size_of::<f32>())?,
            attn_comb: device.buffer(t * 16 * size_of::<f32>())?,
            ffn_pre: device.buffer(t * IHC_NUM_STREAMS * size_of::<f32>())?,
            ffn_post: device.buffer(t * IHC_NUM_STREAMS * size_of::<f32>())?,
            ffn_comb: device.buffer(t * 16 * size_of::<f32>())?,
            prev_ffn_pre: device.buffer(t * IHC_NUM_STREAMS * size_of::<f32>())?,

            cur_h: device.buffer(t * h * size_of::<f32>())?,
            normed_h: device.buffer(t * h * size_of::<f32>())?,
            qr_raw: device.buffer(t * q_rank * size_of::<f32>())?,
            qr_normed: device.buffer(t * q_rank * size_of::<f32>())?,
            q_buf: device.buffer(t * n_head * hd * size_of::<f32>())?,
            kv_raw: device.buffer(t * hd * size_of::<f32>())?,
            kv_normed: device.buffer(t * hd * size_of::<f32>())?,
            kv_roped: device.buffer(t * hd * size_of::<f32>())?,
            kv_f16: device.buffer((t * hd * size_of::<u16>()).max(64))?,

            comp_raw: device.buffer(t * hd * size_of::<f32>())?,
            comp_gate_logits: device.buffer(t * hd * size_of::<f32>())?,
            comp_normed: device.buffer(t * hd * size_of::<f32>())?,
            comp_roped: device.buffer(t * hd * size_of::<f32>())?,
            comp_pair_pos: device.buffer((t * size_of::<i32>()).max(64))?,

            ik_raw: device.buffer(t * idx_hd * size_of::<f32>())?,
            ik_normed: device.buffer(t * idx_hd * size_of::<f32>())?,
            ik_roped: device.buffer(t * idx_hd * size_of::<f32>())?,
            iq_buf: device.buffer(t * idx_nh * idx_hd * size_of::<f32>())?,
            iw_buf: device.buffer((t * idx_nh * size_of::<f32>()).max(64))?,

            idx_scores: device.buffer(initial_idx_score_elems * size_of::<f32>())?,
            blk_scores: device.buffer(initial_blk_score_elems * size_of::<f32>())?,
            cand_blocks: device.buffer((t * cand_topk_blk * size_of::<i32>()).max(64))?,
            cand_counts: device.buffer((t * size_of::<i32>()).max(64))?,
            cand_scores: device.buffer((t * cand_topk_blk * cand_bs * size_of::<f32>()).max(64))?,
            cand_tok_ids: device
                .buffer((t * cand_topk_blk * cand_bs * size_of::<i32>()).max(64))?,
            sel_indices: device.buffer((t * top_k * size_of::<i32>()).max(64))?,
            sel_counts: device.buffer((t * size_of::<i32>()).max(64))?,

            attn_raw_out: device.buffer(t * n_head * hd * size_of::<f32>())?,
            o_a_in_gtd: device.buffer(t * n_head * hd * size_of::<f32>())?,
            o_a_out_gtd: device.buffer(t * o_groups * o_rank * size_of::<f32>())?,
            o_a_out: device.buffer(t * o_groups * o_rank * size_of::<f32>())?,
            attn_out: device.buffer(t * h * size_of::<f32>())?,

            router_logits: device.buffer(t * n_exp * size_of::<f32>())?,
            moe_out: device.buffer(t * h * size_of::<f32>())?,
            moe_ws: MoeGroupedWorkspace::allocate(
                device,
                t,
                n_exp,
                config.moe.num_experts_used,
                h,
                exp_ff,
            )?,
            sh_gate: device.buffer(t * sh_ff * size_of::<f32>())?,
            sh_up: device.buffer(t * sh_ff * size_of::<f32>())?,
            sh_inter: device.buffer(t * sh_ff * size_of::<f32>())?,
            sh_out: device.buffer(t * h * size_of::<f32>())?,
            ffn_out: device.buffer(t * h * size_of::<f32>())?,

            engram_raw,
            engram_keep,
            engram_unpacked,
            engram_kv_out,

            x_half_shared: device.buffer((t * max_in_features * size_of::<u16>()).max(64))?,
            w_tiled,

            final_h: device.buffer(t * h * size_of::<f32>())?,
            final_normed: device.buffer(t * h * size_of::<f32>())?,
            logits: device.buffer(t * config.vocab_size * size_of::<f32>())?,
            tap_buffers,
            last_tap_total_tokens: 0,
        })
    }

    fn ensure_idx_capacity(
        &mut self,
        device: &Device,
        score_elems: usize,
        blk_elems: usize,
    ) -> Result<(), GpuError> {
        if score_elems > self.max_idx_score_elems {
            let next = score_elems.next_power_of_two();
            self.idx_scores = device.buffer(next * size_of::<f32>())?;
            self.max_idx_score_elems = next;
        }
        if blk_elems > self.max_blk_score_elems {
            let next = blk_elems.next_power_of_two();
            self.blk_scores = device.buffer(next * size_of::<f32>())?;
            self.max_blk_score_elems = next;
        }
        Ok(())
    }

    fn sync_tap_buffers(
        &mut self,
        device: &Device,
        config: &DeepSeekV4FlashConfig,
        tap_layers: &[usize],
    ) -> Result<(), GpuError> {
        self.tap_buffers.retain(|l, _| tap_layers.contains(l));
        for &l in tap_layers {
            if l < config.num_layers && !self.tap_buffers.contains_key(&l) {
                self.tap_buffers.insert(
                    l,
                    device.buffer(self.max_tokens * config.hidden_size * size_of::<f32>())?,
                );
            }
        }
        Ok(())
    }
}

/// NVMe-backed `MoeSlotPool` runtime state for streamed `IQ1`/`IQ2` routed MoE layers.
struct DeepSeekV4MoeStreamState {
    disk_index: DeepSeekV4MoeDiskIndex,
    transport: AnyIoTransport,
    is_pread: bool,
    pool: MoeSlotPool,
    caches: Vec<MoeLayerCache>,
    promoted_resident: Vec<bool>,
    stream_ws: MoeStreamWorkspace,
    topk_scratch: Vec<u32>,
}

impl DeepSeekV4MoeStreamState {
    fn try_promote_layer(&mut self, device: &Device, layer_idx: usize) {
        if self.promoted_resident[layer_idx] {
            return;
        }
        if self.caches[layer_idx].is_identity_mode() && self.caches[layer_idx].is_fully_resident() {
            if let Some(lp) = self.pool.layer(layer_idx) {
                lp.include_in_residency(device);
            }
            self.promoted_resident[layer_idx] = true;
        }
    }

    fn release_all_pins_after_drain(&mut self) {
        let done = self.pool.fence().completed_epoch();
        for cache in &mut self.caches {
            cache.advance_completed_epoch(done);
            cache.release_all_pins();
        }
    }
}

fn push_ggml_expert_span_op<'a>(
    ops: &mut Vec<IoBatchOp<'a>>,
    span: GgmlMoeTensorDiskSpan,
    eid: usize,
    target: MoeSlotWriteTarget<'a>,
) -> Result<(), DeepSeekV4ModelError> {
    let MoeSlotWriteTarget::Dense {
        weight,
        weight_offset,
        weight_bytes,
    } = target
    else {
        return Err(DeepSeekV4ModelError::InvalidInput(
            "streamed GGML MoE slot target must use MoeSlotWriteTarget::Dense".to_owned(),
        ));
    };
    if span.raw_expert_bytes > weight_bytes {
        return Err(DeepSeekV4ModelError::InvalidInput(format!(
            "streamed GGML expert byte length ({}) exceeds slot stride ({weight_bytes})",
            span.raw_expert_bytes
        )));
    }
    let file_offset = span.expert_file_offset(eid)?;
    ops.push(IoBatchOp {
        span: ShardReadSpan {
            shard_index: span.shard_index,
            file_offset,
            byte_len: span.raw_expert_bytes,
            dst_offset: weight_offset,
        },
        dst: weight,
    });
    Ok(())
}

fn build_ggml_moe_batch_ops<'a>(
    layer_meta: &DeepSeekV4MoeLayerDiskIndex,
    layer_pool: &'a MoeLayerSlotPool,
    loads: &[(u32, u32)],
) -> Result<Vec<IoBatchOp<'a>>, DeepSeekV4ModelError> {
    let mut ops = Vec::with_capacity(loads.len() * 3);
    for &(eid, dst_slot) in loads {
        let e = eid as usize;
        let slot = dst_slot as usize;
        push_ggml_expert_span_op(
            &mut ops,
            layer_meta.gate,
            e,
            layer_pool.w13_gate_slot_target(slot)?,
        )?;
        push_ggml_expert_span_op(
            &mut ops,
            layer_meta.up,
            e,
            layer_pool.w13_up_slot_target(slot)?,
        )?;
        push_ggml_expert_span_op(
            &mut ops,
            layer_meta.down,
            e,
            layer_pool.w2_slot_target(slot)?,
        )?;
    }
    Ok(ops)
}

fn submit_and_wait_ggml_moe_loads(
    st: &mut DeepSeekV4MoeStreamState,
    layer_idx: usize,
    loads: &[(u32, u32)],
    wait_epoch: u64,
) -> Result<(), DeepSeekV4ModelError> {
    if loads.is_empty() {
        return Ok(());
    }
    let mut sorted = loads.to_vec();
    {
        let layer_meta = &st.disk_index.layers[layer_idx];
        sorted.sort_by_key(|&(eid, _)| layer_meta.primary_disk_offset(eid as usize));
    }
    let res: Result<(), DeepSeekV4ModelError> = (|| {
        let wait = if !st.is_pread && wait_epoch > 0 {
            st.pool.fence().io_wait_fence(wait_epoch)
        } else {
            None
        };
        let layer_pool = st
            .pool
            .layer(layer_idx)
            .ok_or_else(|| DeepSeekV4ModelError::InvalidInput("missing MoE layer pool".into()))?;
        let ops = build_ggml_moe_batch_ops(&st.disk_index.layers[layer_idx], layer_pool, &sorted)?;
        let sub = st.transport.submit_batch(&ops, wait, None)?;
        sub.wait_until_completed()?;
        Ok(())
    })();
    if let Err(err) = res {
        st.caches[layer_idx].rollback_unverified_pairs(loads);
        return Err(err);
    }
    Ok(())
}

/// Complete `DeepSeek-V4.1-Flash` GPU runtime owning device, tokenizer,
/// backbone weights (`FullResident` zero-copy or `Streamed` dense trunk +
/// `MoeSlotPool`), optional NVMe `IQ4_NL` Engram store, and scratch.
pub struct DeepSeekV4FlashModel {
    device: Arc<Device>,
    config: DeepSeekV4FlashConfig,
    tokenizer: GgufTokenizer,
    weights: DeepSeekV4FlashWeights,
    residency_plan: UmaResidencyPlan,
    resident_weight_bytes: u64,
    moe_stream: Option<Mutex<DeepSeekV4MoeStreamState>>,
    engram_store: Option<Arc<NvmeIq4NlEngramStore>>,
    tap_layers: Mutex<Vec<usize>>,
    panel_scratch_bytes: usize,
    scratch: Mutex<ForwardScratch>,
}

impl DeepSeekV4FlashModel {
    /// Open a `DeepSeek-V4.1-Flash` GGUF checkpoint (shard-1 `.gguf` or directory)
    /// with auto-discovered or explicit PLE/Engram shards.
    pub fn open(
        model_path: impl AsRef<Path>,
        options: DeepSeekV4OpenOptions,
    ) -> Result<Self, DeepSeekV4ModelError> {
        let kernels = required_deepseek_v4_flash_kernels();
        let device = Arc::new(Device::open(&kernels)?);
        Self::open_with_device(device, model_path, options)
    }

    /// Open a `DeepSeek-V4.1-Flash` GGUF checkpoint onto an existing [`Device`].
    pub fn open_with_device(
        device: Arc<Device>,
        model_path: impl AsRef<Path>,
        options: DeepSeekV4OpenOptions,
    ) -> Result<Self, DeepSeekV4ModelError> {
        let shards = DeepSeekV4FlashWeights::open_shard_set(
            model_path.as_ref(),
            &options.extra_gguf_shards,
        )?;
        let config = DeepSeekV4FlashConfig::from_shard_set(&shards)?;
        let tokenizer = GgufTokenizer::from_shard_set(&shards)?;

        let layer_specs = config.moe_layer_specs(&shards)?;
        let non_expert_bytes =
            usize::try_from(DeepSeekV4FlashConfig::non_expert_backbone_bytes(&shards))
                .unwrap_or(usize::MAX);
        let recommended_max_working_set_bytes = device.recommended_max_working_set_bytes();
        let total_uma_bytes = options
            .total_uma_bytes
            .or_else(metal::os::total_memory_bytes)
            .unwrap_or_else(|| recommended_max_working_set_bytes.saturating_mul(4) / 3);

        let residency_plan = if layer_specs.is_empty() {
            UmaResidencyPlan {
                mode: ExpertResidencyMode::FullResident,
                layer_slots: Vec::new(),
                total_experts: 0,
                expert_budget_bytes: 0,
                shared_staging_bytes: 0,
                total_pool_bytes: 0,
            }
        } else {
            plan_moe_residency(&UmaResidencyInputs {
                recommended_max_working_set_bytes,
                total_uma_bytes,
                fixed_non_expert_bytes: non_expert_bytes
                    .saturating_add(options.fixed_non_expert_reserve_bytes),
                shared_staging_bytes: 0,
                layer_specs,
                policy: options.expert_residency,
            })?
        };

        let max_batch_tokens = options.max_batch_tokens.max(1);
        let (weights, moe_stream) = if residency_plan.is_streamed() {
            let (weights, disk_index) =
                DeepSeekV4FlashWeights::load_streamed(&device, &shards, &config)?;
            let mut pool_layers = Vec::with_capacity(disk_index.layers.len());
            let mut caches = Vec::with_capacity(disk_index.layers.len());
            for (i, layer_meta) in disk_index.layers.iter().enumerate() {
                let slots = residency_plan.layer_slots[i];
                pool_layers.push(MoeLayerSlotPool::allocate_split(
                    &device,
                    slots,
                    layer_meta.slot_precision(),
                )?);
                caches.push(MoeLayerCache::new(layer_meta.num_experts, slots)?);
            }
            let transport = AnyIoTransport::open_auto(&device, &disk_index.shard_paths)?;
            let is_pread = matches!(&transport, AnyIoTransport::Pread(_));
            let pool = MoeSlotPool::new(&device, pool_layers, None)?;
            let stream_ws = MoeStreamWorkspace::allocate(
                &device,
                max_batch_tokens,
                config.moe.num_experts_used,
                config.hidden_size,
            )?;
            let promoted_resident = vec![false; disk_index.layers.len()];
            let topk_scratch = Vec::with_capacity(max_batch_tokens * config.moe.num_experts_used);
            (
                weights,
                Some(Mutex::new(DeepSeekV4MoeStreamState {
                    disk_index,
                    transport,
                    is_pread,
                    pool,
                    caches,
                    promoted_resident,
                    stream_ws,
                    topk_scratch,
                })),
            )
        } else {
            (
                DeepSeekV4FlashWeights::load(&device, &shards, &config)?,
                None,
            )
        };

        let resident_weight_bytes =
            weights
                .resident_trunk_bytes
                .saturating_add(moe_stream.as_ref().map_or(0, |m| {
                    m.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .pool
                        .resident_bytes() as u64
                }));

        let engram_store = match (&config.engram, &weights.external_engram) {
            (Some(engram_cfg), Some(tensor)) => Some(Arc::new(NvmeIq4NlEngramStore::open(
                tensor.clone(),
                engram_cfg.clone(),
                options.engram_cache_bytes,
                options.engram_pread_threads,
            )?)),
            _ => None,
        };

        let mut tap_layers: Vec<usize> = options
            .tap_layers
            .into_iter()
            .filter(|&l| l < config.num_layers)
            .collect();
        tap_layers.sort_unstable();
        tap_layers.dedup();

        let scratch = ForwardScratch::allocate(
            &device,
            &config,
            max_batch_tokens,
            options.panel_scratch_bytes,
            &tap_layers,
        )?;

        let model = Self {
            device,
            config,
            tokenizer,
            weights,
            residency_plan,
            resident_weight_bytes,
            moe_stream,
            engram_store,
            tap_layers: Mutex::new(tap_layers),
            panel_scratch_bytes: options.panel_scratch_bytes,
            scratch: Mutex::new(scratch),
        };

        if let Some(profile) = &options.hotset_profile {
            let _ = model.prewarm_hotset_profile(profile);
        }

        Ok(model)
    }

    /// Resolved MoE expert residency plan (`FullResident` or `Streamed`).
    pub fn residency_plan(&self) -> &UmaResidencyPlan {
        &self.residency_plan
    }

    /// Whether routed MoE experts stream from NVMe through [`MoeSlotPool`].
    pub fn is_moe_streamed(&self) -> bool {
        self.moe_stream.is_some()
    }

    /// Actual GPU-resident weight bytes (dense trunk + `MoeSlotPool` when streamed,
    /// or full backbone when zero-copy resident; always excluding NVMe Engram).
    pub const fn resident_weight_bytes(&self) -> u64 {
        self.resident_weight_bytes
    }

    /// Number of streamed MoE layers that have completed full-capacity identity
    /// promotion (zero-sync resident dispatch).
    pub fn promoted_streamed_layer_count(&self) -> usize {
        self.moe_stream.as_ref().map_or(0, |m| {
            m.lock()
                .unwrap_or_else(|e| e.into_inner())
                .promoted_resident
                .iter()
                .filter(|&&p| p)
                .count()
        })
    }

    /// Export an online [`ExpertHotsetProfile`] v2 snapshot from live streamed MoE caches.
    pub fn export_hotset_profile(
        &self,
        weights_digest: impl Into<String>,
    ) -> Option<ExpertHotsetProfile> {
        let mtx = self.moe_stream.as_ref()?;
        let st = mtx.lock().unwrap_or_else(|e| e.into_inner());
        let top_ks = vec![self.config.moe.num_experts_used; st.caches.len()];
        Some(ExpertHotsetProfile::from_caches_with_top_k(
            weights_digest,
            &st.caches,
            &top_ks,
        ))
    }

    /// Cumulative routed tokens observed across streamed MoE caches (`0` when full-resident).
    pub fn streamed_routed_tokens(&self) -> u64 {
        let Some(mtx) = self.moe_stream.as_ref() else {
            return 0;
        };
        let st = mtx.lock().unwrap_or_else(|e| e.into_inner());
        st.caches
            .first()
            .map_or(0, blocks::moe_cache::MoeLayerCache::routed_tokens)
    }

    /// Prewarm free `Probation` slots in the streamed [`MoeSlotPool`] from a
    /// validated [`ExpertHotsetProfile`], returning the total experts loaded.
    pub fn prewarm_hotset_profile(&self, profile: &ExpertHotsetProfile) -> usize {
        let Some(mtx) = self.moe_stream.as_ref() else {
            return 0;
        };
        let mut st = mtx.lock().unwrap_or_else(|e| e.into_inner());
        let done = st.pool.fence().completed_epoch();
        for cache in &mut st.caches {
            cache.advance_completed_epoch(done);
        }

        let mut total_prewarmed = 0usize;
        for layer_hotset in &profile.layers {
            let layer_idx = layer_hotset.layer;
            if layer_idx >= st.caches.len() || layer_idx >= st.disk_index.layers.len() {
                continue;
            }
            let num_experts = st.caches[layer_idx].num_experts();
            let slot_count = st.caches[layer_idx].slot_count();
            let free_slots = slot_count.saturating_sub(st.caches[layer_idx].resident_count());
            if free_slots == 0 {
                continue;
            }

            let mut candidates: Vec<u32> = Vec::with_capacity(free_slots);
            for &eid in &layer_hotset.hot_experts {
                if (eid as usize) >= num_experts
                    || st.caches[layer_idx].slot_of(eid).is_some()
                    || candidates.contains(&eid)
                {
                    continue;
                }
                candidates.push(eid);
                if candidates.len() >= free_slots {
                    break;
                }
            }
            if candidates.is_empty() {
                continue;
            }

            let mut claimed: Vec<(u32, u32)> = Vec::with_capacity(candidates.len());
            for &eid in candidates.iter().rev() {
                match st.caches[layer_idx].seed_probation(eid) {
                    Ok(Some(slot)) => claimed.push((eid, slot)),
                    Ok(None) => {
                        if st.caches[layer_idx].resident_count() >= slot_count {
                            break;
                        }
                    }
                    Err(_) => continue,
                }
            }
            if claimed.is_empty() {
                continue;
            }

            if submit_and_wait_ggml_moe_loads(&mut st, layer_idx, &claimed, 0).is_ok() {
                st.try_promote_layer(&self.device, layer_idx);
                total_prewarmed += claimed.len();
            }
        }
        total_prewarmed
    }

    /// Underlying Metal device.
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// Validated `deepseek41` configuration.
    pub fn config(&self) -> &DeepSeekV4FlashConfig {
        &self.config
    }

    /// GGUF-native BPE tokenizer.
    pub fn tokenizer(&self) -> &GgufTokenizer {
        &self.tokenizer
    }

    /// Bound zero-copy backbone weights.
    pub fn weights(&self) -> &DeepSeekV4FlashWeights {
        &self.weights
    }

    /// Optional NVMe `IQ4_NL` Engram store.
    pub fn engram_store(&self) -> Option<&Arc<NvmeIq4NlEngramStore>> {
        self.engram_store.as_ref()
    }

    /// Allocate a fresh demand-paged per-sequence state (`max_context_tokens` capped to config).
    pub fn new_state(
        &self,
        max_context_tokens: usize,
    ) -> Result<DeepSeekV4FlashState, DeepSeekV4ModelError> {
        Ok(DeepSeekV4FlashState::allocate(
            &self.device,
            &self.config,
            max_context_tokens,
            DEFAULT_SWA_CHUNK_HEADROOM,
        )?)
    }

    /// Allocate a demand-paged per-sequence state with explicit SWA chunk headroom.
    pub fn new_state_with_headroom(
        &self,
        max_context_tokens: usize,
        swa_chunk_headroom: usize,
    ) -> Result<DeepSeekV4FlashState, DeepSeekV4ModelError> {
        Ok(DeepSeekV4FlashState::allocate(
            &self.device,
            &self.config,
            max_context_tokens,
            swa_chunk_headroom,
        )?)
    }

    /// Capture an immutable prefix-cache snapshot of `state` at its current `seq_len`.
    pub fn capture_prefix_snapshot(
        &self,
        state: &DeepSeekV4FlashState,
    ) -> Result<DeepSeekV4PrefixSnapshot, DeepSeekV4ModelError> {
        Ok(state.capture_prefix_snapshot()?)
    }

    /// Restore an immutable prefix-cache snapshot into `state`.
    pub fn restore_prefix_snapshot(
        &self,
        state: &mut DeepSeekV4FlashState,
        snapshot: &DeepSeekV4PrefixSnapshot,
    ) -> Result<(), DeepSeekV4ModelError> {
        Ok(state.restore_prefix_snapshot(snapshot)?)
    }

    /// Configure layer indices whose 4-stream mean (`0.25 * sum_s x`) is tapped
    /// after `build_engram` and before `hc_attn_pre` (e.g. `[37, 38, 39]` for DSpark).
    pub fn set_hidden_state_tap_layers(
        &self,
        layers: &[usize],
    ) -> Result<(), DeepSeekV4ModelError> {
        let mut clean: Vec<usize> = layers
            .iter()
            .copied()
            .filter(|&l| l < self.config.num_layers)
            .collect();
        clean.sort_unstable();
        clean.dedup();
        {
            let mut guard = self.tap_layers.lock().unwrap_or_else(|e| e.into_inner());
            *guard = clean.clone();
        }
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.sync_tap_buffers(&self.device, &self.config, &clean)?;
        Ok(())
    }

    /// Borrow the GPU hidden-state tap buffers populated by the most recent
    /// `forward_*` call, avoiding any CPU round-trip when handing target
    /// features directly to [`crate::dspark::DsparkDrafter`].
    ///
    /// The closure receives `(tap_buffers, last_total_tokens)` while holding the
    /// scratch lock so no concurrent forward can overwrite the tap buffers before
    /// the caller finishes encoding GPU copies from them.
    pub fn with_gpu_tap_buffers<R, F>(&self, f: F) -> R
    where
        F: FnOnce(&BTreeMap<usize, Buffer>, usize) -> R,
    {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        f(&scratch.tap_buffers, scratch.last_tap_total_tokens)
    }

    /// Required N-panel FP16 scratch byte size if `output.weight` is projected
    /// with `rows > 16` on Apple7–Apple9 GPUs (`0` on Apple10+ Metal 4 or non-GGML).
    pub fn output_panel_scratch_bytes(&self) -> usize {
        self.panel_scratch_bytes
    }

    /// Encode shared `token_embd.weight` lookup for `host_token_ids` into
    /// `out_f32 [rows, hidden_size]` (FP32) inside the caller's command buffer.
    ///
    /// For `Q8_0` / `Q5_K` / `BF16` embeddings this runs directly on GPU using
    /// `token_ids_u32`; for `F32` / `F16` embeddings it stages the gathered rows
    /// directly into `out_f32` before subsequent GPU passes read it.
    pub fn encode_embed_tokens_f32(
        &self,
        enc: &Encoder<'_>,
        token_ids_u32: &Buffer,
        host_token_ids: &[u32],
        out_f32: &mut Buffer,
    ) -> Result<(), DeepSeekV4ModelError> {
        let rows = host_token_ids.len();
        if rows == 0 {
            return Err(DeepSeekV4ModelError::InvalidInput(
                "encode_embed_tokens_f32 requires >= 1 token".to_owned(),
            ));
        }
        let h = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        match &self.weights.token_embd {
            DenseLinearWeight::Ggml {
                format,
                shard_index,
                byte_offset,
                ..
            } => {
                encode_ggml_embed_gather(
                    enc,
                    GgmlWeight::new(
                        *format,
                        &self.weights.shard_buffers[*shard_index],
                        *byte_offset,
                    ),
                    token_ids_u32,
                    out_f32,
                    rows,
                    h,
                    vocab,
                )?;
            }
            DenseLinearWeight::Bf16 { buffer, .. } => {
                encode_embed_gather_bf16(enc, rows, vocab, h, buffer, token_ids_u32, out_f32)?;
            }
            DenseLinearWeight::F32 {
                buffer,
                in_features,
                ..
            } => {
                let row_bytes = in_features * size_of::<f32>();
                let mut out = vec![0u8; rows * row_bytes];
                for (t_idx, &tid) in host_token_ids.iter().enumerate() {
                    if (tid as usize) < vocab {
                        let row = buffer.read_range((tid as usize) * row_bytes, row_bytes)?;
                        out[t_idx * row_bytes..(t_idx + 1) * row_bytes].copy_from_slice(&row);
                    }
                }
                out_f32.write_range(0, &out)?;
            }
            DenseLinearWeight::F16 {
                buffer,
                in_features,
                ..
            } => {
                let row_bytes_f16 = in_features * size_of::<u16>();
                let row_bytes_f32 = in_features * size_of::<f32>();
                let mut out = Vec::with_capacity(rows * row_bytes_f32);
                for &tid in host_token_ids {
                    if (tid as usize) < vocab {
                        let row =
                            buffer.read_range((tid as usize) * row_bytes_f16, row_bytes_f16)?;
                        for &c in row.as_chunks::<2>().0 {
                            let f = blocks::engram::f16_to_f32(u16::from_le_bytes(c));
                            out.extend_from_slice(&f.to_le_bytes());
                        }
                    } else {
                        out.resize(out.len() + row_bytes_f32, 0);
                    }
                }
                out_f32.write_range(0, &out)?;
            }
        }
        Ok(())
    }

    /// Encode shared `output.weight` (`lm_head`) projection for `rows` FP32
    /// hidden states `x_f32 [rows, hidden_size]` into `out_logits_f32 [rows, vocab_size]`.
    pub fn encode_lm_head_f32(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        x_f32: &Buffer,
        out_logits_f32: &Buffer,
        x_half_scratch: &Buffer,
        w_tiled_scratch: Option<&Buffer>,
    ) -> Result<(), DeepSeekV4ModelError> {
        if rows == 0 {
            return Err(DeepSeekV4ModelError::InvalidInput(
                "encode_lm_head_f32 requires >= 1 row".to_owned(),
            ));
        }
        self.encode_dense_linear(
            enc,
            rows,
            x_f32,
            &self.weights.output,
            out_logits_f32,
            x_half_scratch,
            w_tiled_scratch,
        )?;
        Ok(())
    }

    /// Dynamically shrink the host `IQ4_NL` Engram Clock-LRU cache under UMA pressure.
    pub fn shrink_engram_cache_to_bytes(&self, max_bytes: usize) -> usize {
        self.engram_store
            .as_ref()
            .map_or(0, |s| s.shrink_to_bytes(max_bytes))
    }

    /// Non-destructively evict resident rows from the host `IQ4_NL` Engram
    /// Clock-LRU cache without permanently shrinking its capacity.
    ///
    /// Returns the raw payload bytes evicted.
    pub fn evict_engram_cache_bytes(&self, target_evict_bytes: usize) -> usize {
        self.engram_store
            .as_ref()
            .map_or(0, |s| s.evict_cache_bytes(target_evict_bytes))
    }

    /// Clear all resident rows from the host `IQ4_NL` Engram Clock-LRU cache
    /// while preserving its configured capacity.
    pub fn clear_engram_cache(&self) {
        if let Some(store) = &self.engram_store {
            store.clear_cache();
        }
    }

    /// Current host `IQ4_NL` Engram Clock-LRU statistics.
    pub fn engram_cache_stats(&self) -> Option<EngramCacheStats> {
        self.engram_store.as_ref().map(|s| s.cache_stats())
    }

    /// Evaluate teacher-forced next-token negative log-likelihood and perplexity
    /// over `tokens` (`genie eval-ppl`).
    ///
    /// Allocates a fresh [`DeepSeekV4FlashState`], feeds `tokens[..tokens.len() - 1]`
    /// in chunks of at most `chunk_tokens` with [`DeepSeekV4LogitMode::AllTokens`],
    /// and scores each next token `tokens[pos + 1]` in exact FP64 log-softmax.
    pub fn eval_ppl(
        &self,
        tokens: &[u32],
        chunk_tokens: usize,
    ) -> Result<PerplexityReport, DeepSeekV4ModelError> {
        if tokens.len() < 2 {
            return Err(DeepSeekV4ModelError::InvalidInput(format!(
                "eval_ppl requires at least 2 tokens, got {}",
                tokens.len()
            )));
        }
        if chunk_tokens == 0 {
            return Err(DeepSeekV4ModelError::InvalidInput(
                "eval_ppl chunk_tokens must be >= 1".to_owned(),
            ));
        }
        let input_len = tokens.len() - 1;
        let vocab_size = self.config.vocab_size;
        if input_len > self.config.max_context_length {
            return Err(DeepSeekV4ModelError::InvalidInput(format!(
                "eval_ppl input length ({input_len}) exceeds max_context_length ({})",
                self.config.max_context_length
            )));
        }
        for (idx, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= vocab_size {
                return Err(DeepSeekV4ModelError::InvalidInput(format!(
                    "eval_ppl tokens[{idx}] = {tok} >= vocab_size {vocab_size}"
                )));
            }
        }

        let mut state = self.new_state(input_len)?;
        let step = chunk_tokens
            .min(DEFAULT_EVAL_PPL_CHUNK_TOKENS)
            .min(state.swa_max_chunk_tokens().max(1));

        let mut total_nll = 0.0f64;
        let mut cursor = 0usize;
        let mut pending_prefetch: Option<EngramPrefetchTicket> = None;

        while cursor < input_len {
            let end = (cursor + step).min(input_len);
            let chunk = &tokens[cursor..end];

            if let Some(ticket) = pending_prefetch.take() {
                let _ = ticket.wait();
            }
            if end < input_len {
                let next_end = (end + step).min(input_len);
                let next_chunk = &tokens[end..next_end];
                let start_tok = end.saturating_sub(3);
                let next_hist: Vec<i32> = tokens[start_tok..end]
                    .iter()
                    .map(|&tk| i32::try_from(tk).unwrap_or(-1))
                    .collect();
                pending_prefetch = self.prefetch_engram_tokens(next_chunk, &next_hist);
            }

            let mut lanes = [(&mut state, chunk)];
            let step_out = self.forward_batch(&mut lanes, DeepSeekV4LogitMode::AllTokens)?;
            let lane_out = step_out.into_iter().next().expect("single lane");
            total_nll +=
                chunk_nll_sum_f64(&lane_out.logits, &tokens[cursor + 1..end + 1], vocab_size)?;
            cursor = end;
        }

        if let Some(ticket) = pending_prefetch {
            let _ = ticket.wait();
        }

        perplexity_report_from_nll(total_nll, input_len)
    }

    /// Launch non-blocking Engram async prefetch for upcoming `tokens` given `history`.
    pub fn prefetch_engram_tokens(
        &self,
        tokens: &[u32],
        history: &[i32],
    ) -> Option<EngramPrefetchTicket> {
        self.engram_store
            .as_ref()
            .map(|s| s.prefetch_tokens(tokens, history))
    }

    /// Single-token (`M = 1`) decode step updating `state` and returning `[vocab_size]` FP32 logits.
    pub fn decode_step(
        &self,
        state: &mut DeepSeekV4FlashState,
        token: u32,
    ) -> Result<DeepSeekV4ForwardOutput, DeepSeekV4ModelError> {
        let tok = [token];
        let mut lanes = [(state, &tok[..])];
        let mut out = self.forward_batch(&mut lanes, DeepSeekV4LogitMode::LastTokenPerLane)?;
        Ok(out.remove(0))
    }

    /// Chunked prefill over `tokens` (splitting automatically into chunks `<= min(chunk_size, state.swa_max_chunk_tokens())`)
    /// with cross-chunk non-blocking Engram prefetch overlap.
    pub fn prefill(
        &self,
        state: &mut DeepSeekV4FlashState,
        tokens: &[u32],
        chunk_size: usize,
        logit_mode: DeepSeekV4LogitMode,
    ) -> Result<DeepSeekV4ForwardOutput, DeepSeekV4ModelError> {
        if tokens.is_empty() {
            return Err(DeepSeekV4ModelError::InvalidInput(
                "prefill requires at least one token".to_owned(),
            ));
        }
        self.forward_multimodal_segments(
            state,
            &[DeepSeekV4InputSegment::Text(tokens)],
            chunk_size,
            logit_mode,
        )
    }

    /// Execute alternating text token spans and pre-computed vision embedding spans
    /// (`[text_0, img_0, text_1, ...]`) on a single sequence state with automatic
    /// chunking (`<= min(chunk_size, state.swa_max_chunk_tokens())`), causal 1D
    /// positions, `exp_probs_b_vl` routing on image spans, `engram_keep = 0.0` +
    /// [`ENGRAM_DEAD_TOKEN`] rolling history on image spans, and cross-chunk
    /// non-blocking Engram prefetch overlap for upcoming text chunks.
    pub fn forward_multimodal_segments(
        &self,
        state: &mut DeepSeekV4FlashState,
        segments: &[DeepSeekV4InputSegment<'_>],
        chunk_size: usize,
        logit_mode: DeepSeekV4LogitMode,
    ) -> Result<DeepSeekV4ForwardOutput, DeepSeekV4ModelError> {
        let h = self.config.hidden_size;
        let mut total_tokens = 0usize;
        let mut active_segments = Vec::with_capacity(segments.len());
        for &seg in segments {
            seg.validate(h)?;
            if !seg.is_empty() {
                total_tokens = total_tokens.checked_add(seg.token_count()).ok_or_else(|| {
                    DeepSeekV4ModelError::InvalidInput(
                        "forward_multimodal_segments total token count overflow".to_owned(),
                    )
                })?;
                active_segments.push(seg);
            }
        }
        if total_tokens == 0 {
            return Err(DeepSeekV4ModelError::InvalidInput(
                "forward_multimodal_segments requires at least one token".to_owned(),
            ));
        }
        let requested_end = state.seq_len().checked_add(total_tokens).ok_or_else(|| {
            DeepSeekV4ModelError::InvalidInput(
                "forward_multimodal_segments sequence length overflow".to_owned(),
            )
        })?;
        if requested_end > state.max_context_tokens() {
            return Err(DeepSeekV4ModelError::Cache(
                DeepSeekV4CacheError::ContextExceeded {
                    requested_end,
                    max_context: state.max_context_tokens(),
                },
            ));
        }

        let eff_chunk = chunk_size.max(1).min(state.swa_max_chunk_tokens().max(1));
        let hist_cap = self
            .config
            .engram
            .as_ref()
            .map_or(0, |e| e.ngram_size.saturating_sub(1));

        let mut all_logits = Vec::new();
        let mut all_taps: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut total_engram = EngramBatchStats::default();
        let mut total_logit_rows = 0usize;
        let mut pending_prefetch: Option<EngramPrefetchTicket> = None;

        for (seg_idx, &seg) in active_segments.iter().enumerate() {
            let seg_len = seg.token_count();
            let mut offset = 0usize;
            while offset < seg_len {
                let end = (offset + eff_chunk).min(seg_len);
                let is_last_in_seg = end == seg_len;
                let is_last_overall = seg_idx + 1 == active_segments.len() && is_last_in_seg;

                if let Some(ticket) = pending_prefetch.take() {
                    let _ = ticket.wait();
                }

                // Launch non-blocking Engram prefetch ONLY when the immediately
                // following chunk is a Text span (never for image chunks).
                match seg {
                    DeepSeekV4InputSegment::Text(toks) => {
                        let chunk = &toks[offset..end];
                        if !is_last_in_seg {
                            let next_end = (end + eff_chunk).min(seg_len);
                            let next_hist =
                                next_history_after_text(state.engram_history(), chunk, hist_cap);
                            pending_prefetch =
                                self.prefetch_engram_tokens(&toks[end..next_end], &next_hist);
                        } else if let Some(DeepSeekV4InputSegment::Text(next_toks)) =
                            active_segments.get(seg_idx + 1)
                        {
                            let next_end = eff_chunk.min(next_toks.len());
                            let next_hist =
                                next_history_after_text(state.engram_history(), chunk, hist_cap);
                            pending_prefetch =
                                self.prefetch_engram_tokens(&next_toks[..next_end], &next_hist);
                        }
                    }
                    DeepSeekV4InputSegment::ImageEmbeddings { .. } => {
                        if is_last_in_seg {
                            if let Some(DeepSeekV4InputSegment::Text(next_toks)) =
                                active_segments.get(seg_idx + 1)
                            {
                                let next_end = eff_chunk.min(next_toks.len());
                                let next_hist = next_history_after_dead(
                                    state.engram_history(),
                                    end - offset,
                                    hist_cap,
                                );
                                pending_prefetch =
                                    self.prefetch_engram_tokens(&next_toks[..next_end], &next_hist);
                            }
                        }
                    }
                }

                let chunk_seg = match seg {
                    DeepSeekV4InputSegment::Text(toks) => {
                        DeepSeekV4InputSegment::Text(&toks[offset..end])
                    }
                    DeepSeekV4InputSegment::ImageEmbeddings { embeddings_f32, .. } => {
                        DeepSeekV4InputSegment::ImageEmbeddings {
                            embeddings_f32: &embeddings_f32[offset * h..end * h],
                            token_count: end - offset,
                        }
                    }
                };

                let chunk_logit_mode = match logit_mode {
                    DeepSeekV4LogitMode::None => DeepSeekV4LogitMode::None,
                    DeepSeekV4LogitMode::AllTokens => DeepSeekV4LogitMode::AllTokens,
                    DeepSeekV4LogitMode::LastTokenPerLane => {
                        if is_last_overall {
                            DeepSeekV4LogitMode::LastTokenPerLane
                        } else {
                            DeepSeekV4LogitMode::None
                        }
                    }
                };

                let mut lanes = [(state as &mut DeepSeekV4FlashState, chunk_seg)];
                let step_out = self.forward_batch_with_embeddings(&mut lanes, chunk_logit_mode)?;
                let lane_out = step_out.into_iter().next().expect("single lane");

                total_engram.lookups += lane_out.engram_stats.lookups;
                total_engram.hits += lane_out.engram_stats.hits;
                total_engram.misses += lane_out.engram_stats.misses;
                total_engram.unique_disk_reads += lane_out.engram_stats.unique_disk_reads;

                for (layer_idx, data) in lane_out.hidden_taps {
                    all_taps
                        .entry(layer_idx)
                        .or_default()
                        .extend_from_slice(&data);
                }

                match logit_mode {
                    DeepSeekV4LogitMode::None => {}
                    DeepSeekV4LogitMode::AllTokens => {
                        all_logits.extend_from_slice(&lane_out.logits);
                        total_logit_rows += lane_out.logit_rows;
                    }
                    DeepSeekV4LogitMode::LastTokenPerLane if is_last_overall => {
                        all_logits = lane_out.logits;
                        total_logit_rows = lane_out.logit_rows;
                    }
                    DeepSeekV4LogitMode::LastTokenPerLane => {}
                }

                offset = end;
            }
        }

        if let Some(ticket) = pending_prefetch {
            let _ = ticket.wait();
        }

        Ok(DeepSeekV4ForwardOutput {
            logits: all_logits,
            logit_rows: total_logit_rows,
            hidden_taps: all_taps,
            engram_stats: total_engram,
        })
    }

    /// Multi-sequence batched forward step (`c = 1..=8` concurrent lanes sharing
    /// all weight-bandwidth-bound matmuls and 384-expert MoE in ONE GPU command buffer).
    pub fn forward_batch(
        &self,
        lanes: &mut [(&mut DeepSeekV4FlashState, &[u32])],
        logit_mode: DeepSeekV4LogitMode,
    ) -> Result<Vec<DeepSeekV4ForwardOutput>, DeepSeekV4ModelError> {
        let mut seg_lanes: Vec<(&mut DeepSeekV4FlashState, DeepSeekV4InputSegment<'_>)> = lanes
            .iter_mut()
            .map(|(state, toks)| (&mut **state, DeepSeekV4InputSegment::Text(toks)))
            .collect();
        self.forward_batch_with_embeddings(&mut seg_lanes, logit_mode)
    }

    /// Multi-sequence batched forward step supporting pure-text, pure-image, and
    /// mixed text + image lanes (`c = 1..=8`) in one GPU command buffer.
    ///
    /// - Pure-text batches run the zero-overhead text path (`token_embd`, Engram, `exp_probs_b`).
    /// - Pure-image batches bypass `token_embd` and Engram completely, upload FP32
    ///   embeddings directly into `inp_embd`, route with `exp_probs_b_vl` (falling
    ///   back to `exp_probs_b`), and push [`ENGRAM_DEAD_TOKEN`] entries into history.
    /// - Mixed text + image batches run per-run `token_embd` gather on text spans,
    ///   set `engram_keep = 0.0` (with zero NVMe reads) on image spans, and apply
    ///   `exp_probs_b` vs `exp_probs_b_vl` per contiguous text/image run.
    pub fn forward_batch_with_embeddings(
        &self,
        lanes: &mut [(&mut DeepSeekV4FlashState, DeepSeekV4InputSegment<'_>)],
        logit_mode: DeepSeekV4LogitMode,
    ) -> Result<Vec<DeepSeekV4ForwardOutput>, DeepSeekV4ModelError> {
        self.forward_batch_with_options(lanes, logit_mode, true)
    }

    /// Batched forward pass across heterogeneous text/image lanes with explicit
    /// control over whether hidden-state taps are copied back to host memory.
    ///
    /// Pass `readback_taps_to_host = false` in speculative decode loops where
    /// [`crate::dspark::DsparkDrafter`] consumes GPU tap buffers directly via
    /// [`Self::with_gpu_tap_buffers`] inside the follow-up submit.
    pub fn forward_batch_with_options(
        &self,
        lanes: &mut [(&mut DeepSeekV4FlashState, DeepSeekV4InputSegment<'_>)],
        logit_mode: DeepSeekV4LogitMode,
        readback_taps_to_host: bool,
    ) -> Result<Vec<DeepSeekV4ForwardOutput>, DeepSeekV4ModelError> {
        if lanes.is_empty() {
            return Err(DeepSeekV4ModelError::InvalidInput(
                "forward_batch requires at least one lane".to_owned(),
            ));
        }

        let h = self.config.hidden_size;
        let compute_logits = logit_mode != DeepSeekV4LogitMode::None;

        struct LaneSpan {
            tok_offset: usize,
            tokens: usize,
            p0: usize,
            engram_stats: EngramBatchStats,
        }

        let mut spans = Vec::with_capacity(lanes.len());
        let mut run_inputs = Vec::with_capacity(lanes.len());
        let mut total_tokens = 0usize;
        let mut has_text = false;
        let mut has_image = false;

        for (state, seg) in lanes.iter() {
            seg.validate(h)?;
            let tok_len = seg.token_count();
            if tok_len == 0 {
                return Err(DeepSeekV4ModelError::InvalidInput(
                    "every lane in forward_batch must have >= 1 token".to_owned(),
                ));
            }
            if tok_len > state.swa_max_chunk_tokens() {
                return Err(DeepSeekV4ModelError::InvalidInput(format!(
                    "lane token count {tok_len} exceeds state swa_max_chunk_tokens ({}); split with prefill() or forward_multimodal_segments()",
                    state.swa_max_chunk_tokens()
                )));
            }
            let p0 = state.seq_len();
            let end = p0.checked_add(tok_len).ok_or_else(|| {
                DeepSeekV4ModelError::InvalidInput("lane sequence length overflow".to_owned())
            })?;
            if end > state.max_context_tokens() {
                return Err(DeepSeekV4ModelError::Cache(
                    DeepSeekV4CacheError::ContextExceeded {
                        requested_end: end,
                        max_context: state.max_context_tokens(),
                    },
                ));
            }
            let is_image = seg.is_image();
            has_image |= is_image;
            has_text |= !is_image;
            spans.push(LaneSpan {
                tok_offset: total_tokens,
                tokens: tok_len,
                p0,
                engram_stats: EngramBatchStats::default(),
            });
            run_inputs.push((tok_len, is_image));
            total_tokens = total_tokens.checked_add(tok_len).ok_or_else(|| {
                DeepSeekV4ModelError::InvalidInput("batch total token count overflow".to_owned())
            })?;
        }

        let row_runs = coalesce_row_runs(&run_inputs);

        // Arm per-lane verify rollback capture for any lane that armed rollback.
        for (lane_idx, (state, _)) in lanes.iter_mut().enumerate() {
            if let Err(err) = state.begin_verify_capture(spans[lane_idx].tokens) {
                for (prev_state, _) in lanes.iter_mut().take(lane_idx) {
                    prev_state.clear_active_verify_capture();
                }
                return Err(err.into());
            }
        }

        let tap_layers = self
            .tap_layers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if total_tokens > scratch.max_tokens {
            *scratch = ForwardScratch::allocate(
                &self.device,
                &self.config,
                total_tokens.next_power_of_two(),
                self.panel_scratch_bytes,
                &tap_layers,
            )?;
        }
        scratch.sync_tap_buffers(&self.device, &self.config, &tap_layers)?;

        // Compute max indexer score/block extents across all lanes before starting GPU encoder.
        let max_n_comp = spans
            .iter()
            .map(|s| s.p0 + s.tokens)
            .max()
            .unwrap_or(1)
            .max(1);
        let cand_bs = self.config.indexer.candidate_block_size.max(1);
        let max_blocks = max_n_comp.div_ceil(cand_bs).max(1);
        scratch.ensure_idx_capacity(
            &self.device,
            total_tokens * max_n_comp,
            total_tokens * max_blocks,
        )?;

        // Stage text token IDs for GPU embed gather (if any text lanes exist).
        let cpu_gathered_text_embd = matches!(
            self.weights.token_embd,
            DenseLinearWeight::F32 { .. } | DenseLinearWeight::F16 { .. }
        );
        if has_text && !cpu_gathered_text_embd {
            let mut token_ids_bytes = vec![0u8; total_tokens * size_of::<u32>()];
            for (lane_idx, (_, seg)) in lanes.iter().enumerate() {
                if let DeepSeekV4InputSegment::Text(toks) = seg {
                    let span = &spans[lane_idx];
                    let dst_off = span.tok_offset * size_of::<u32>();
                    for (t_idx, &tid) in toks.iter().enumerate() {
                        let off = dst_off + t_idx * size_of::<u32>();
                        token_ids_bytes[off..off + size_of::<u32>()]
                            .copy_from_slice(&tid.to_le_bytes());
                    }
                }
            }
            scratch.token_ids.write_range(0, &token_ids_bytes)?;
        }

        // Upload pre-computed image embeddings directly into `scratch.inp_embd`.
        if has_image {
            for (lane_idx, (_, seg)) in lanes.iter().enumerate() {
                if let DeepSeekV4InputSegment::ImageEmbeddings { embeddings_f32, .. } = seg {
                    let span = &spans[lane_idx];
                    let bytes = f32_slice_to_le_bytes(embeddings_f32);
                    scratch
                        .inp_embd
                        .write_range(span.tok_offset * h * size_of::<f32>(), &bytes)?;
                }
            }
        }

        // Handle F32/F16 token_embd host gather for text lanes if needed (Q8_0/Q5_K/BF16 run on GPU below).
        if has_text && cpu_gathered_text_embd {
            match &self.weights.token_embd {
                DenseLinearWeight::F32 {
                    buffer,
                    in_features,
                    ..
                } => {
                    let row_bytes = in_features * size_of::<f32>();
                    for (lane_idx, (_, seg)) in lanes.iter().enumerate() {
                        if let DeepSeekV4InputSegment::Text(toks) = seg {
                            let span = &spans[lane_idx];
                            let mut out = vec![0u8; toks.len() * row_bytes];
                            for (t_idx, &tid) in toks.iter().enumerate() {
                                if (tid as usize) < self.config.vocab_size {
                                    let row =
                                        buffer.read_range((tid as usize) * row_bytes, row_bytes)?;
                                    out[t_idx * row_bytes..(t_idx + 1) * row_bytes]
                                        .copy_from_slice(&row);
                                }
                            }
                            scratch
                                .inp_embd
                                .write_range(span.tok_offset * row_bytes, &out)?;
                        }
                    }
                }
                DenseLinearWeight::F16 {
                    buffer,
                    in_features,
                    ..
                } => {
                    let row_bytes_f16 = in_features * size_of::<u16>();
                    let row_bytes_f32 = in_features * size_of::<f32>();
                    for (lane_idx, (_, seg)) in lanes.iter().enumerate() {
                        if let DeepSeekV4InputSegment::Text(toks) = seg {
                            let span = &spans[lane_idx];
                            let mut out = Vec::with_capacity(toks.len() * row_bytes_f32);
                            for &tid in *toks {
                                if (tid as usize) < self.config.vocab_size {
                                    let row = buffer.read_range(
                                        (tid as usize) * row_bytes_f16,
                                        row_bytes_f16,
                                    )?;
                                    for &c in row.as_chunks::<2>().0 {
                                        let f = blocks::engram::f16_to_f32(u16::from_le_bytes(c));
                                        out.extend_from_slice(&f.to_le_bytes());
                                    }
                                } else {
                                    out.resize(out.len() + row_bytes_f32, 0);
                                }
                            }
                            scratch
                                .inp_embd
                                .write_range(span.tok_offset * row_bytes_f32, &out)?;
                        }
                    }
                }
                _ => {}
            }
        }

        // Pre-populate per-lane ratio=2 pair positions for all lanes into comp_pair_pos.
        let mut pair_pos_i32 = Vec::with_capacity(total_tokens);
        let mut lane_pair_pos_offsets = Vec::with_capacity(lanes.len());
        for span in &spans {
            lane_pair_pos_offsets.push(pair_pos_i32.len());
            let has_carry = span.p0 % 2 == 1;
            let num_pairs = (span.tokens + usize::from(has_carry)) / 2;
            let pos_base = span.p0 - usize::from(has_carry);
            for j in 0..num_pairs {
                pair_pos_i32.push((pos_base + 2 * j) as i32);
            }
        }
        if !pair_pos_i32.is_empty() {
            let pos_bytes: Vec<u8> = pair_pos_i32.iter().flat_map(|p| p.to_le_bytes()).collect();
            scratch.comp_pair_pos.write_range(0, &pos_bytes)?;
        }

        // Gather Engram rows across all PLE layers for text lanes before GPU submission.
        // Pure-image batches bypass Engram NVMe gather and GPU Engram kernels completely
        // (`engram_keep = 0.0` everywhere); mixed batches leave image rows zeroed with
        // `engram_keep = 0.0` and zero NVMe reads.
        let mut engram_layer_byte_stride = 0usize;
        let apply_engram = has_text && self.engram_store.is_some() && self.config.engram.is_some();
        if apply_engram {
            if let (Some(store), Some(ec)) = (&self.engram_store, &self.config.engram) {
                let n_ple = ec.layers.len();
                let heads_per_layer = ec.heads_per_layer();
                let row_bytes = store.tensor().row_bytes;
                let tok_row_bytes = heads_per_layer * row_bytes;
                engram_layer_byte_stride = total_tokens * tok_row_bytes;
                let mut host_raw = vec![0u8; n_ple * engram_layer_byte_stride];
                let mut host_keep = vec![0.0f32; total_tokens];

                for (lane_idx, (state, seg)) in lanes.iter().enumerate() {
                    let DeepSeekV4InputSegment::Text(toks) = seg else {
                        continue;
                    };
                    let span = &mut spans[lane_idx];
                    let hist = state.engram_history();
                    for ple_slot in 0..n_ple {
                        let dst_off =
                            ple_slot * engram_layer_byte_stride + span.tok_offset * tok_row_bytes;
                        let dst_slice =
                            &mut host_raw[dst_off..dst_off + span.tokens * tok_row_bytes];
                        let keep_arg = if ple_slot == 0 {
                            Some(&mut host_keep[span.tok_offset..span.tok_offset + span.tokens])
                        } else {
                            None
                        };
                        let st = store
                            .gather_raw_rows_into(ple_slot, toks, hist, dst_slice, keep_arg)?;
                        span.engram_stats.lookups += st.lookups;
                        span.engram_stats.hits += st.hits;
                        span.engram_stats.misses += st.misses;
                        span.engram_stats.unique_disk_reads += st.unique_disk_reads;
                    }
                }

                if let Some(raw_buf) = scratch.engram_raw.as_mut() {
                    raw_buf.write_range(0, &host_raw)?;
                }
                if let Some(keep_buf) = scratch.engram_keep.as_mut() {
                    let kb = f32_slice_to_le_bytes(&host_keep);
                    keep_buf.write_range(0, &kb)?;
                }
            }
        }

        let n_head = self.config.num_q_heads;
        let hd = self.config.head_dim;
        let q_rank = self.config.q_lora_rank;
        let o_groups = self.config.output_group_count;
        let o_rank = self.config.output_lora_rank;
        let group_in = (n_head * hd) / o_groups;
        let idx_nh = self.config.indexer.num_heads;
        let idx_hd = self.config.indexer.key_length;
        let top_k = self.config.indexer.top_k;
        let cand_topk_blk = self.config.indexer.candidate_top_k_blocks;
        let rms_eps = self.config.rms_eps;
        let rotary_dim = self.config.rope.rotary_dim;
        let n_exp = self.config.moe.num_experts;
        let exp_top_k = self.config.moe.num_experts_used;
        let exp_ff = self.config.moe.expert_intermediate_size;
        let sh_ff = exp_ff * self.config.moe.shared_expert_count;

        let routing_func = match self.config.moe.gating_func {
            EXPERT_GATING_SQRTSOFTPLUS => MoeRoutingFunc::SqrtSoftplus,
            2 => MoeRoutingFunc::Sigmoid,
            1 => MoeRoutingFunc::Softmax,
            _ => MoeRoutingFunc::SqrtSoftplus,
        };
        let noaux_tc = if self.config.moe.group_count > 1 {
            Some(MoeNoAuxTcConfig {
                group_count: self.config.moe.group_count,
                group_used_count: self.config.moe.group_used_count,
            })
        } else {
            None
        };
        let router_cfg = MoeRouterConfig {
            routing: routing_func,
            route_scale: self.config.moe.weights_scale,
            norm_topk_prob: self.config.moe.weights_norm && exp_top_k > 1,
            noaux_tc,
        };

        let mhc_shape = MhcSinkhornShape::new(
            total_tokens,
            self.config.mhc.sinkhorn_iterations,
            self.config.mhc.epsilon,
            2.0,
        )?;

        let mut moe_stream_guard = self
            .moe_stream
            .as_ref()
            .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));

        // SINGLE GPU COMMAND BUFFER FOR FULL-RESIDENT; MULTI-WAVE FENCED FOR STREAMED.
        let mut enc = self.device.encode()?;

        // Step 0: GPU embedding gather for text rows (for Q8_0 / Q5_K / BF16) + 4-stream expansion.
        // Image rows already contain pre-computed FP32 embeddings uploaded to `scratch.inp_embd`.
        if has_text && !cpu_gathered_text_embd {
            let embed_runs: &[RowRun] = &row_runs;
            for run in embed_runs {
                if run.is_image {
                    continue;
                }
                let tok_slice = if !has_image {
                    scratch
                        .token_ids
                        .byte_slice(0, total_tokens * size_of::<u32>())?
                } else {
                    scratch
                        .token_ids
                        .byte_slice(run.start * size_of::<u32>(), run.len * size_of::<u32>())?
                };
                let out_slice = if !has_image {
                    scratch
                        .inp_embd
                        .byte_slice(0, total_tokens * h * size_of::<f32>())?
                } else {
                    scratch.inp_embd.byte_slice(
                        run.start * h * size_of::<f32>(),
                        run.len * h * size_of::<f32>(),
                    )?
                };
                match &self.weights.token_embd {
                    DenseLinearWeight::Ggml {
                        format,
                        shard_index,
                        byte_offset,
                        ..
                    } => {
                        encode_ggml_embed_gather(
                            &enc,
                            GgmlWeight::new(
                                *format,
                                &self.weights.shard_buffers[*shard_index],
                                *byte_offset,
                            ),
                            &tok_slice,
                            &out_slice,
                            run.len,
                            h,
                            self.config.vocab_size,
                        )?;
                    }
                    DenseLinearWeight::Bf16 { buffer, .. } => {
                        encode_embed_gather_bf16(
                            &enc,
                            run.len,
                            self.config.vocab_size,
                            h,
                            buffer,
                            &tok_slice,
                            &out_slice,
                        )?;
                    }
                    _ => {}
                }
            }
        }
        encode_ihc_expand_4stream(&enc, total_tokens, h, &scratch.inp_embd, &scratch.inp_4s)?;

        // Per-layer forward loop (`0..num_layers`).
        for il in 0..self.config.num_layers {
            let layer = &self.weights.layers[il];
            let ratio = self.config.compress_ratios[il];
            let yarn_cfg = self.config.yarn_rope_config_for_layer(il);

            // Step A: Direct 24-head IQ4_NL Engram (`build_engram`, NO lookup_norm, NO Conv1d).
            // Skipped entirely on pure-image batches (`engram_keep == 0.0` for all rows).
            if apply_engram {
                if let (Some(ple_slot), Some(engram_w), Some(ec)) = (
                    self.config.engram_slot_for_layer[il],
                    &layer.engram,
                    &self.config.engram,
                ) {
                    if let (Some(raw_buf), Some(keep_buf), Some(unpacked_buf), Some(kv_out_buf)) = (
                        scratch.engram_raw.as_ref(),
                        scratch.engram_keep.as_ref(),
                        scratch.engram_unpacked.as_ref(),
                        scratch.engram_kv_out.as_ref(),
                    ) {
                        let blocks_per_head = ec.head_dim / IQ4_NL_BLOCK_VALUES;
                        let total_blocks = total_tokens * ec.heads_per_layer() * blocks_per_head;
                        encode_iq4_nl_unpack_rows(
                            &enc,
                            total_blocks,
                            Iq4NlOutDtype::F32,
                            raw_buf,
                            ple_slot * engram_layer_byte_stride,
                            unpacked_buf,
                        )?;
                        self.encode_dense_linear(
                            &enc,
                            total_tokens,
                            unpacked_buf,
                            &engram_w.engram_kv,
                            kv_out_buf,
                            &scratch.x_half_shared,
                            scratch.w_tiled.as_ref(),
                        )?;
                        let gate_shape = EngramDirectGateShape::fused_kv(
                            total_tokens,
                            h,
                            rms_eps,
                            DEFAULT_DIRECT_ENGRAM_GATE_FLOOR,
                        )?;
                        encode_engram_direct_gate_apply(
                            &enc,
                            gate_shape,
                            &scratch.inp_4s,
                            kv_out_buf,
                            kv_out_buf,
                            &engram_w.engram_gate,
                            Some(keep_buf),
                        )?;
                    }
                }
            }

            // Step B: Optional DSpark 4-stream mean hidden-state tap (AFTER build_engram, BEFORE hc_attn_pre).
            if let Some(tap_buf) = scratch.tap_buffers.get(&il) {
                encode_mhc_stream_mean(&enc, total_tokens, h, &scratch.inp_4s, tap_buf)?;
            }

            // Step C: Attention mHC mixes + lagged collapse + attn_norm.
            encode_rmsnorm(
                &enc,
                &scratch.inp_4s,
                &scratch.ones_4h,
                &scratch.flat_normed,
                IHC_NUM_STREAMS * h,
                total_tokens,
                rms_eps,
            )?;
            self.encode_dense_linear(
                &enc,
                total_tokens,
                &scratch.flat_normed,
                &layer.hc_attn_fn,
                &scratch.hc_mixes,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            encode_mhc_sinkhorn_mixes(
                &enc,
                mhc_shape,
                &scratch.hc_mixes,
                &layer.hc_attn_scale,
                &layer.hc_attn_base,
                &scratch.attn_pre,
                &scratch.attn_post,
                &scratch.attn_comb,
            )?;
            let attn_pre_in = if il == 0 {
                None
            } else {
                Some(&scratch.prev_ffn_pre)
            };
            encode_mhc_pre_collapse(
                &enc,
                total_tokens,
                h,
                &scratch.inp_4s,
                attn_pre_in,
                &scratch.cur_h,
            )?;
            encode_rmsnorm(
                &enc,
                &scratch.cur_h,
                &layer.attn_norm,
                &scratch.normed_h,
                h,
                total_tokens,
                rms_eps,
            )?;

            // Step D: Attention projections (batched across all lanes).
            self.encode_dense_linear(
                &enc,
                total_tokens,
                &scratch.normed_h,
                &layer.attn_q_a,
                &scratch.qr_raw,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            encode_rmsnorm(
                &enc,
                &scratch.qr_raw,
                &layer.attn_q_a_norm,
                &scratch.qr_normed,
                q_rank,
                total_tokens,
                rms_eps,
            )?;
            // Note: NO norm after attn_q_b (T0 finding #2)!
            self.encode_dense_linear(
                &enc,
                total_tokens,
                &scratch.qr_normed,
                &layer.attn_q_b,
                &scratch.q_buf,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            self.encode_dense_linear(
                &enc,
                total_tokens,
                &scratch.normed_h,
                &layer.attn_kv,
                &scratch.kv_raw,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            encode_rmsnorm(
                &enc,
                &scratch.kv_raw,
                &layer.attn_kv_a_norm,
                &scratch.kv_normed,
                hd,
                total_tokens,
                rms_eps,
            )?;

            // KV compressor raw projections (batched across all lanes when this layer is a kv_source).
            if let Some(kv_src_w) = &layer.kv_source {
                self.encode_dense_linear(
                    &enc,
                    total_tokens,
                    &scratch.normed_h,
                    &kv_src_w.attn_compressor_kv,
                    &scratch.comp_raw,
                    &scratch.x_half_shared,
                    scratch.w_tiled.as_ref(),
                )?;
                if let Some(gate_w) = &kv_src_w.attn_compressor_gate {
                    self.encode_dense_linear(
                        &enc,
                        total_tokens,
                        &scratch.normed_h,
                        gate_w,
                        &scratch.comp_gate_logits,
                        &scratch.x_half_shared,
                        scratch.w_tiled.as_ref(),
                    )?;
                }
            }

            // Indexer query/weight projections (batched across all lanes when this layer is a topk_source).
            if let Some(idx_w) = &layer.indexer_source {
                self.encode_dense_linear(
                    &enc,
                    total_tokens,
                    &scratch.qr_normed,
                    &idx_w.indexer_attn_q_b,
                    &scratch.iq_buf,
                    &scratch.x_half_shared,
                    scratch.w_tiled.as_ref(),
                )?;
                encode_f32_matmul_row(
                    &enc,
                    total_tokens,
                    idx_nh,
                    h,
                    &scratch.normed_h,
                    &idx_w.indexer_proj_scaled_f32,
                    &scratch.iw_buf,
                )?;
            }

            // Per-lane RoPE, SWA ring write, compressed KV + IK write, DSA two-level index, hybrid MHA, and inverse RoPE.
            let kv_src_layer = self.config.kv_src_for_layer[il];
            let is_kv_src = kv_src_layer == Some(il);
            let is_topk_src = self.config.topk_src_for_layer[il] == Some(il);
            let is_cand_src = self.config.indexer.candidate_source_layer == Some(il);
            let uses_cand_blocks = self
                .config
                .indexer
                .candidate_source_layer
                .is_some_and(|cs| il > cs && self.config.compress_ratios[cs] == ratio);

            for (lane_idx, (state, _)) in lanes.iter().enumerate() {
                let span = &spans[lane_idx];
                let lt = span.tokens;
                let p0 = span.p0;
                let toff = span.tok_offset;

                // Slice lane views from batched scratch buffers.
                let q_lane = scratch.q_buf.byte_slice(
                    toff * n_head * hd * size_of::<f32>(),
                    lt * n_head * hd * size_of::<f32>(),
                )?;
                let kv_norm_lane = scratch
                    .kv_normed
                    .byte_slice(toff * hd * size_of::<f32>(), lt * hd * size_of::<f32>())?;
                let kv_roped_lane = scratch
                    .kv_roped
                    .byte_slice(toff * hd * size_of::<f32>(), lt * hd * size_of::<f32>())?;
                let kv_f16_lane = scratch
                    .kv_f16
                    .byte_slice(toff * hd * size_of::<u16>(), lt * hd * size_of::<u16>())?;
                let attn_out_lane = scratch.attn_raw_out.byte_slice(
                    toff * n_head * hd * size_of::<f32>(),
                    lt * n_head * hd * size_of::<f32>(),
                )?;

                // Forward trailing RoPE on Q and raw KV.
                let q_rope = TrailingYarnRopeShape::contiguous(
                    lt, n_head, hd, rotary_dim, p0, false, yarn_cfg,
                )?;
                encode_rope_trailing_yarn_f32(&enc, q_rope, &q_lane, None, &q_lane)?;

                let kv_rope =
                    TrailingYarnRopeShape::contiguous(lt, 1, hd, rotary_dim, p0, false, yarn_cfg)?;
                encode_rope_trailing_yarn_f32(&enc, kv_rope, &kv_norm_lane, None, &kv_roped_lane)?;

                // Write raw KV (FP16) into lane's SWA ring (`(p0 + t) % ring_cap`).
                encode_ggml_f32_to_f16(&enc, lt, hd, &kv_roped_lane, &kv_f16_lane)?;
                let ring_cap = state.swa_ring_capacity();
                let start_slot = p0 % ring_cap;
                let first_rows = lt.min(ring_cap - start_slot);
                let second_rows = lt - first_rows;
                let row_bytes_f16 = hd * size_of::<u16>();
                {
                    let src1 = kv_f16_lane.byte_slice(0, first_rows * row_bytes_f16)?;
                    let dst1 = state.swa_kv[il]
                        .byte_slice(start_slot * row_bytes_f16, first_rows * row_bytes_f16)?;
                    encode_copy_f32(&enc, &src1, &dst1, (first_rows * hd) / 2)?;
                }
                if second_rows > 0 {
                    let src2 = kv_f16_lane
                        .byte_slice(first_rows * row_bytes_f16, second_rows * row_bytes_f16)?;
                    let dst2 = state.swa_kv[il].byte_slice(0, second_rows * row_bytes_f16)?;
                    encode_copy_f32(&enc, &src2, &dst2, (second_rows * hd) / 2)?;
                }

                // Produce compressed KV + indexer keys when `il` is a kv_source_layer.
                if is_kv_src {
                    let kv_src_w = layer.kv_source.as_ref().expect("kv_source weights");
                    let src_state = state.comp_sources[il]
                        .as_ref()
                        .expect("kv_source cache state");
                    let comp_raw_lane = scratch
                        .comp_raw
                        .byte_slice(toff * hd * size_of::<f32>(), lt * hd * size_of::<f32>())?;

                    if ratio == 2 {
                        let gate_lane = scratch
                            .comp_gate_logits
                            .byte_slice(toff * hd * size_of::<f32>(), lt * hd * size_of::<f32>())?;
                        let carry_kv = src_state.carry_kv.as_ref().expect("ratio=2 carry_kv");
                        let carry_score =
                            src_state.carry_score.as_ref().expect("ratio=2 carry_score");
                        if let Some(rb_layer) = state.verify_layer_rollback(il) {
                            if src_state.has_carry {
                                encode_copy_f32(&enc, carry_kv, &rb_layer.saved_carry_kv, hd)?;
                                encode_copy_f32(
                                    &enc,
                                    carry_score,
                                    &rb_layer.saved_carry_score,
                                    hd,
                                )?;
                            }
                            let dst_raw = rb_layer
                                .verify_comp_raw
                                .byte_slice(0, lt * hd * size_of::<f32>())?;
                            let dst_gate = rb_layer
                                .verify_comp_gate
                                .byte_slice(0, lt * hd * size_of::<f32>())?;
                            encode_copy_f32(&enc, &comp_raw_lane, &dst_raw, lt * hd)?;
                            encode_copy_f32(&enc, &gate_lane, &dst_gate, lt * hd)?;
                        }
                        let pos_base = p0 - usize::from(src_state.has_carry);
                        let pool_shape = KvCompressPool2Shape::new(
                            lt,
                            hd,
                            rotary_dim,
                            src_state.has_carry,
                            pos_base,
                            src_state.comp_len,
                            hd,
                            rms_eps,
                            yarn_cfg,
                        )?;
                        let num_pairs = pool_shape.num_pairs();
                        encode_kv_compress_gated_pool2(
                            &enc,
                            pool_shape,
                            &comp_raw_lane,
                            &gate_lane,
                            carry_kv,
                            carry_score,
                            &kv_src_w.attn_compressor_norm,
                            &scratch.comp_normed,
                            Some((src_state.comp_kv.buffer(), HybridKvDtype::F16)),
                        )?;

                        if num_pairs > 0 {
                            self.encode_dense_linear(
                                &enc,
                                num_pairs,
                                &scratch.comp_normed,
                                &kv_src_w.indexer_attn_k,
                                &scratch.ik_raw,
                                &scratch.x_half_shared,
                                scratch.w_tiled.as_ref(),
                            )?;
                            encode_rmsnorm(
                                &enc,
                                &scratch.ik_raw,
                                &kv_src_w.indexer_k_norm,
                                &scratch.ik_normed,
                                idx_hd,
                                num_pairs,
                                rms_eps,
                            )?;
                            let pair_pos_off = lane_pair_pos_offsets[lane_idx] * size_of::<i32>();
                            let pair_pos_slice = scratch
                                .comp_pair_pos
                                .byte_slice(pair_pos_off, num_pairs * size_of::<i32>())?;
                            let ik_rope = TrailingYarnRopeShape::contiguous(
                                num_pairs, 1, idx_hd, rotary_dim, 0, false, yarn_cfg,
                            )?;
                            encode_rope_trailing_yarn_f32(
                                &enc,
                                ik_rope,
                                &scratch.ik_normed,
                                Some(&pair_pos_slice),
                                &scratch.ik_roped,
                            )?;
                            let dst_ik = src_state.ik_cache.buffer().byte_slice(
                                src_state.comp_len * idx_hd * size_of::<u16>(),
                                num_pairs * idx_hd * size_of::<u16>(),
                            )?;
                            encode_ggml_f32_to_f16(
                                &enc,
                                num_pairs,
                                idx_hd,
                                &scratch.ik_roped,
                                &dst_ik,
                            )?;
                        }
                    } else {
                        // ratio == 1 (L20): no compressor_gate; direct RMSNorm -> IK + YaRN RoPE -> comp_kv & ik_cache.
                        encode_rmsnorm(
                            &enc,
                            &comp_raw_lane,
                            &kv_src_w.attn_compressor_norm,
                            &scratch.comp_normed,
                            hd,
                            lt,
                            rms_eps,
                        )?;
                        self.encode_dense_linear(
                            &enc,
                            lt,
                            &scratch.comp_normed,
                            &kv_src_w.indexer_attn_k,
                            &scratch.ik_raw,
                            &scratch.x_half_shared,
                            scratch.w_tiled.as_ref(),
                        )?;
                        encode_rmsnorm(
                            &enc,
                            &scratch.ik_raw,
                            &kv_src_w.indexer_k_norm,
                            &scratch.ik_normed,
                            idx_hd,
                            lt,
                            rms_eps,
                        )?;
                        let ik_rope = TrailingYarnRopeShape::contiguous(
                            lt, 1, idx_hd, rotary_dim, p0, false, yarn_cfg,
                        )?;
                        encode_rope_trailing_yarn_f32(
                            &enc,
                            ik_rope,
                            &scratch.ik_normed,
                            None,
                            &scratch.ik_roped,
                        )?;
                        let dst_ik = src_state.ik_cache.buffer().byte_slice(
                            p0 * idx_hd * size_of::<u16>(),
                            lt * idx_hd * size_of::<u16>(),
                        )?;
                        encode_ggml_f32_to_f16(&enc, lt, idx_hd, &scratch.ik_roped, &dst_ik)?;

                        let comp_rope = TrailingYarnRopeShape::contiguous(
                            lt, 1, hd, rotary_dim, p0, false, yarn_cfg,
                        )?;
                        encode_rope_trailing_yarn_f32(
                            &enc,
                            comp_rope,
                            &scratch.comp_normed,
                            None,
                            &scratch.comp_roped,
                        )?;
                        let dst_comp = src_state
                            .comp_kv
                            .buffer()
                            .byte_slice(p0 * hd * size_of::<u16>(), lt * hd * size_of::<u16>())?;
                        encode_ggml_f32_to_f16(&enc, lt, hd, &scratch.comp_roped, &dst_comp)?;
                    }
                }

                // Compressed KV count visible after this step for this lane.
                let n_comp_lane = (p0 + lt).checked_div(ratio).unwrap_or(0);

                // Two-level GPU DSA indexer when `il` is a topk_source and `n_comp_lane > 0`.
                let sel_idx_lane = scratch.sel_indices.byte_slice(
                    toff * top_k * size_of::<i32>(),
                    lt * top_k * size_of::<i32>(),
                )?;
                let sel_cnt_lane = scratch
                    .sel_counts
                    .byte_slice(toff * size_of::<i32>(), lt * size_of::<i32>())?;

                if is_topk_src && n_comp_lane > 0 {
                    let src_l = kv_src_layer.expect("topk_src implies kv_src");
                    let src_state = state.comp_sources[src_l]
                        .as_ref()
                        .expect("kv_source cache state");
                    let iq_lane = scratch.iq_buf.byte_slice(
                        toff * idx_nh * idx_hd * size_of::<f32>(),
                        lt * idx_nh * idx_hd * size_of::<f32>(),
                    )?;
                    let iw_lane = scratch.iw_buf.byte_slice(
                        toff * idx_nh * size_of::<f32>(),
                        lt * idx_nh * size_of::<f32>(),
                    )?;
                    let iq_rope = TrailingYarnRopeShape::contiguous(
                        lt, idx_nh, idx_hd, rotary_dim, p0, false, yarn_cfg,
                    )?;
                    encode_rope_trailing_yarn_f32(&enc, iq_rope, &iq_lane, None, &iq_lane)?;

                    if uses_cand_blocks && cand_topk_blk > 0 {
                        let cand_stride = cand_topk_blk * cand_bs;
                        let cand_blocks_lane = scratch.cand_blocks.byte_slice(
                            toff * cand_topk_blk * size_of::<i32>(),
                            lt * cand_topk_blk * size_of::<i32>(),
                        )?;
                        let cand_counts_lane = scratch
                            .cand_counts
                            .byte_slice(toff * size_of::<i32>(), lt * size_of::<i32>())?;
                        let cand_scores_lane = scratch.cand_scores.byte_slice(
                            toff * cand_stride * size_of::<f32>(),
                            lt * cand_stride * size_of::<f32>(),
                        )?;
                        let cand_tids_lane = scratch.cand_tok_ids.byte_slice(
                            toff * cand_stride * size_of::<i32>(),
                            lt * cand_stride * size_of::<i32>(),
                        )?;
                        let sc_shape = DsaTwoLevelScoreCandShape::new(
                            lt,
                            idx_nh,
                            idx_hd,
                            p0,
                            ratio,
                            n_comp_lane,
                            idx_hd,
                            0,
                            cand_bs,
                            cand_topk_blk,
                            cand_topk_blk,
                            cand_stride,
                        )?;
                        encode_dsa_twolevel_score_candidates(
                            &enc,
                            sc_shape,
                            DsaKeyDtype::F16,
                            &iq_lane,
                            &iw_lane,
                            src_state.ik_cache.buffer(),
                            &cand_blocks_lane,
                            &cand_counts_lane,
                            None,
                            &cand_scores_lane,
                            &cand_tids_lane,
                        )?;
                        let sel_shape = DsaTwoLevelSelectCandShape::new(
                            lt,
                            cand_bs,
                            cand_stride,
                            top_k,
                            top_k,
                        )?;
                        encode_dsa_twolevel_select_candidates(
                            &enc,
                            sel_shape,
                            &cand_scores_lane,
                            &cand_tids_lane,
                            &cand_counts_lane,
                            &sel_idx_lane,
                            &sel_cnt_lane,
                        )?;
                    } else {
                        let score_lane = scratch.idx_scores.byte_slice(
                            toff * max_n_comp * size_of::<f32>(),
                            lt * max_n_comp * size_of::<f32>(),
                        )?;
                        let sc_shape = DsaTwoLevelScoreShape::new(
                            lt,
                            idx_nh,
                            idx_hd,
                            p0,
                            ratio,
                            n_comp_lane,
                            idx_hd,
                            0,
                            max_n_comp,
                        )?;
                        encode_dsa_twolevel_score(
                            &enc,
                            sc_shape,
                            DsaKeyDtype::F16,
                            &iq_lane,
                            &iw_lane,
                            src_state.ik_cache.buffer(),
                            None,
                            &score_lane,
                        )?;

                        if is_cand_src && cand_topk_blk > 0 {
                            let blk_score_lane = scratch.blk_scores.byte_slice(
                                toff * max_blocks * size_of::<f32>(),
                                lt * max_blocks * size_of::<f32>(),
                            )?;
                            let cand_blocks_lane = scratch.cand_blocks.byte_slice(
                                toff * cand_topk_blk * size_of::<i32>(),
                                lt * cand_topk_blk * size_of::<i32>(),
                            )?;
                            let cand_counts_lane = scratch
                                .cand_counts
                                .byte_slice(toff * size_of::<i32>(), lt * size_of::<i32>())?;
                            let mut blk_shape = DsaTwoLevelBlockTopkShape::new(
                                lt,
                                p0,
                                ratio,
                                n_comp_lane,
                                max_n_comp,
                                cand_bs,
                                cand_topk_blk,
                                max_blocks,
                                cand_topk_blk,
                            )?;
                            blk_shape.apply_cand_pin = true;
                            blk_shape.cand_pin_value = DEFAULT_DSA_CAND_PIN;
                            encode_dsa_twolevel_block_topk(
                                &enc,
                                blk_shape,
                                &score_lane,
                                None,
                                &blk_score_lane,
                                &cand_blocks_lane,
                                &cand_counts_lane,
                            )?;
                        }

                        let fine_shape = DsaTwoLevelFineTopkShape::new(
                            lt,
                            p0,
                            ratio,
                            n_comp_lane,
                            max_n_comp,
                            top_k,
                            top_k,
                        )?;
                        encode_dsa_twolevel_fine_topk(
                            &enc,
                            fine_shape,
                            &score_lane,
                            None,
                            &sel_idx_lane,
                            &sel_cnt_lane,
                        )?;
                    }
                }

                // Simultaneous SWA + compressed KV attention (`K == V`, FP32 `attn_sinks`).
                let attn_mode = if ratio == 0 || n_comp_lane == 0 {
                    HybridKvAttnMode::SwaOnly
                } else {
                    let src_l = kv_src_layer.expect("ratio > 0 implies kv_src");
                    let src_state = state.comp_sources[src_l]
                        .as_ref()
                        .expect("kv_source cache state");
                    HybridKvAttnMode::SwaPlusSparseComp {
                        comp_kv: src_state.comp_kv.buffer(),
                        compress_ratio: ratio,
                        comp_capacity: n_comp_lane,
                        comp_row_stride: hd,
                        sel_indices: &sel_idx_lane,
                        sel_counts: &sel_cnt_lane,
                        sel_stride: top_k,
                    }
                };
                let attn_shape = HybridKvAttnShape::new(
                    lt,
                    n_head,
                    hd,
                    p0,
                    self.config.sliding_window,
                    ring_cap,
                    hd,
                    1.0 / (hd as f32).sqrt(),
                )?;
                encode_hybrid_kv_attn(
                    &enc,
                    attn_shape,
                    HybridKvDtype::F16,
                    attn_mode,
                    &q_lane,
                    &state.swa_kv[il],
                    &layer.attn_sinks,
                    None,
                    &attn_out_lane,
                )?;

                // Mandatory post-MHA inverse-RoPE (`ggml_rope_ext_back`)!
                let inv_rope = TrailingYarnRopeShape::contiguous(
                    lt, n_head, hd, rotary_dim, p0, true, yarn_cfg,
                )?;
                encode_rope_trailing_yarn_f32(
                    &enc,
                    inv_rope,
                    &attn_out_lane,
                    None,
                    &attn_out_lane,
                )?;
            }

            // Grouped `o_lora`: `attn_output_a` (`o_groups = 8`) -> `attn_output_b`.
            self.encode_grouped_o_a(
                &enc,
                total_tokens,
                o_groups,
                group_in,
                o_rank,
                &scratch.attn_raw_out,
                &layer.attn_output_a,
                &scratch.o_a_in_gtd,
                &scratch.o_a_out_gtd,
                &scratch.o_a_out,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            self.encode_dense_linear(
                &enc,
                total_tokens,
                &scratch.o_a_out,
                &layer.attn_output_b,
                &scratch.attn_out,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;

            // Attention mHC post-combine (in-place on `inp_4s`).
            encode_mhc_post_combine(
                &enc,
                total_tokens,
                h,
                &scratch.inp_4s,
                &scratch.attn_out,
                &scratch.attn_post,
                &scratch.attn_comb,
                &scratch.inp_4s,
            )?;

            // Step E: FFN mHC mixes + lagged collapse (using `attn_pre`) + ffn_norm.
            encode_rmsnorm(
                &enc,
                &scratch.inp_4s,
                &scratch.ones_4h,
                &scratch.flat_normed,
                IHC_NUM_STREAMS * h,
                total_tokens,
                rms_eps,
            )?;
            self.encode_dense_linear(
                &enc,
                total_tokens,
                &scratch.flat_normed,
                &layer.hc_ffn_fn,
                &scratch.hc_mixes,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            encode_mhc_sinkhorn_mixes(
                &enc,
                mhc_shape,
                &scratch.hc_mixes,
                &layer.hc_ffn_scale,
                &layer.hc_ffn_base,
                &scratch.ffn_pre,
                &scratch.ffn_post,
                &scratch.ffn_comb,
            )?;
            encode_mhc_pre_collapse(
                &enc,
                total_tokens,
                h,
                &scratch.inp_4s,
                Some(&scratch.attn_pre),
                &scratch.cur_h,
            )?;
            encode_rmsnorm(
                &enc,
                &scratch.cur_h,
                &layer.ffn_norm,
                &scratch.normed_h,
                h,
                total_tokens,
                rms_eps,
            )?;

            // Router logits (FP32) + 384-expert routed MoE (`PreClampedSwiGlu(10.0)`).
            self.encode_dense_linear(
                &enc,
                total_tokens,
                &scratch.normed_h,
                &layer.ffn_gate_inp,
                &scratch.router_logits,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;

            let exp_clamp = self.config.moe.swiglu_clamp_exp[il];
            let shexp_clamp = self.config.moe.swiglu_clamp_shexp[il];

            // Select MoE router bias:
            // - Pure-text (or layers lacking `exp_probs_b_vl`): uniform `exp_probs_b`.
            // - Pure-image: uniform `exp_probs_b_vl` (falling back to `exp_probs_b`).
            // - Mixed text + image with distinct `exp_probs_b_vl`: pre-route each
            //   contiguous text/image run into `moe_ws.topk_{ids,weights}` with its
            //   own bias buffer, then invoke MoE with `router = None`.
            let uniform_router_bias: Option<&Buffer> = if !has_image {
                Some(&layer.exp_probs_b)
            } else if !has_text {
                Some(layer.exp_probs_b_vl.as_ref().unwrap_or(&layer.exp_probs_b))
            } else if let Some(bias_vl) = layer.exp_probs_b_vl.as_ref() {
                for run in &row_runs {
                    let run_bias = if run.is_image {
                        bias_vl
                    } else {
                        &layer.exp_probs_b
                    };
                    let logits_slice = scratch.router_logits.byte_slice(
                        run.start * n_exp * size_of::<f32>(),
                        run.len * n_exp * size_of::<f32>(),
                    )?;
                    let topk_ids_slice = scratch.moe_ws.topk_ids.byte_slice(
                        run.start * exp_top_k * size_of::<u32>(),
                        run.len * exp_top_k * size_of::<u32>(),
                    )?;
                    let topk_weights_slice = scratch.moe_ws.topk_weights.byte_slice(
                        run.start * exp_top_k * size_of::<f32>(),
                        run.len * exp_top_k * size_of::<f32>(),
                    )?;
                    encode_moe_route_topk_configured(
                        &enc,
                        &logits_slice,
                        Some(run_bias),
                        &topk_ids_slice,
                        &topk_weights_slice,
                        run.len,
                        n_exp,
                        exp_top_k,
                        router_cfg,
                    )?;
                }
                None
            } else {
                Some(&layer.exp_probs_b)
            };

            match (
                &layer.ffn_gate_exps,
                &layer.ffn_up_exps,
                &layer.ffn_down_exps,
            ) {
                (
                    RoutedExpertWeight::GgmlIq { .. },
                    RoutedExpertWeight::GgmlIq { .. },
                    RoutedExpertWeight::GgmlIq { .. },
                ) => {
                    let g_slice = layer
                        .ffn_gate_exps
                        .as_ggml_moe(&self.weights.shard_buffers)
                        .expect("GgmlIq gate");
                    let u_slice = layer
                        .ffn_up_exps
                        .as_ggml_moe(&self.weights.shard_buffers)
                        .expect("GgmlIq up");
                    let d_slice = layer
                        .ffn_down_exps
                        .as_ggml_moe(&self.weights.shard_buffers)
                        .expect("GgmlIq down");
                    let router_launch = uniform_router_bias.map(|bias| GgmlMoeRouterLaunch {
                        logits: &scratch.router_logits,
                        bias: Some(bias),
                        config: router_cfg,
                    });
                    encode_ggml_moe(
                        &enc,
                        router_launch,
                        &scratch.normed_h,
                        g_slice,
                        u_slice,
                        d_slice,
                        &scratch.moe_ws,
                        total_tokens,
                        n_exp,
                        exp_top_k,
                        h,
                        exp_ff,
                        MoeActivationKind::PreClampedSwiGlu { limit: exp_clamp },
                        MoeCombineEpilogue::PlainOut(&scratch.moe_out),
                    )?;
                }
                (
                    RoutedExpertWeight::Streamed {
                        pool_layer_idx,
                        format: g_fmt,
                        slot_stride_bytes: g_stride,
                        row_stride_bytes: g_row,
                    },
                    RoutedExpertWeight::Streamed {
                        format: u_fmt,
                        slot_stride_bytes: u_stride,
                        row_stride_bytes: u_row,
                        ..
                    },
                    RoutedExpertWeight::Streamed {
                        format: d_fmt,
                        slot_stride_bytes: d_stride,
                        row_stride_bytes: d_row,
                        ..
                    },
                ) => {
                    let st = moe_stream_guard.as_deref_mut().ok_or_else(|| {
                        DeepSeekV4ModelError::InvalidInput(
                            "missing MoeSlotPool stream state for streamed layer".to_owned(),
                        )
                    })?;
                    let pool_layer_idx = *pool_layer_idx;
                    let step_phase = if total_tokens <= 16 {
                        StepPhase::DecodeOrVerify
                    } else if compute_logits {
                        StepPhase::FinalPrefillChunk
                    } else {
                        StepPhase::IntermediatePrefillScan
                    };
                    if let Err(err) = self.encode_streamed_ggml_moe_layer(
                        &mut enc,
                        st,
                        &scratch,
                        pool_layer_idx,
                        uniform_router_bias,
                        router_cfg,
                        *g_fmt,
                        *g_stride,
                        *g_row,
                        *u_fmt,
                        *u_stride,
                        *u_row,
                        *d_fmt,
                        *d_stride,
                        *d_row,
                        total_tokens,
                        n_exp,
                        exp_top_k,
                        h,
                        exp_ff,
                        exp_clamp,
                        step_phase,
                    ) {
                        let _ = enc.flush_and_wait();
                        st.release_all_pins_after_drain();
                        return Err(err);
                    }
                }
                _ => {
                    let _ = enc.flush_and_wait();
                    if let Some(st_mtx) = &self.moe_stream {
                        let mut st = st_mtx.lock().unwrap_or_else(|e| e.into_inner());
                        st.release_all_pins_after_drain();
                    }
                    return Err(DeepSeekV4ModelError::InvalidInput(
                        "routed MoE expert tensors must share a consistent resident or streamed IQ1/IQ2 backing"
                            .to_owned(),
                    ));
                }
            }

            // Shared expert (`PreClampedSwiGlu(10.0)`) + sum with routed MoE.
            if let (Some(sh_g), Some(sh_u), Some(sh_d)) = (
                &layer.ffn_gate_shexp,
                &layer.ffn_up_shexp,
                &layer.ffn_down_shexp,
            ) {
                self.encode_dense_linear(
                    &enc,
                    total_tokens,
                    &scratch.normed_h,
                    sh_g,
                    &scratch.sh_gate,
                    &scratch.x_half_shared,
                    scratch.w_tiled.as_ref(),
                )?;
                self.encode_dense_linear(
                    &enc,
                    total_tokens,
                    &scratch.normed_h,
                    sh_u,
                    &scratch.sh_up,
                    &scratch.x_half_shared,
                    scratch.w_tiled.as_ref(),
                )?;
                encode_pre_clamped_swiglu(
                    &enc,
                    &scratch.sh_gate,
                    &scratch.sh_up,
                    &scratch.sh_inter,
                    total_tokens * sh_ff,
                    shexp_clamp,
                )?;
                self.encode_dense_linear(
                    &enc,
                    total_tokens,
                    &scratch.sh_inter,
                    sh_d,
                    &scratch.sh_out,
                    &scratch.x_half_shared,
                    scratch.w_tiled.as_ref(),
                )?;
                encode_add_f32(
                    &enc,
                    &scratch.moe_out,
                    &scratch.sh_out,
                    &scratch.ffn_out,
                    total_tokens * h,
                )?;
            } else {
                encode_copy_f32(&enc, &scratch.moe_out, &scratch.ffn_out, total_tokens * h)?;
            }

            // FFN mHC post-combine (in-place on `inp_4s`).
            encode_mhc_post_combine(
                &enc,
                total_tokens,
                h,
                &scratch.inp_4s,
                &scratch.ffn_out,
                &scratch.ffn_post,
                &scratch.ffn_comb,
                &scratch.inp_4s,
            )?;

            // Save `ffn_pre` for next layer's attention collapse (and final readout after last layer).
            encode_copy_f32(
                &enc,
                &scratch.ffn_pre,
                &scratch.prev_ffn_pre,
                total_tokens * IHC_NUM_STREAMS,
            )?;
        }

        // Step F: Final collapse with `last_ffn_pre` -> `output_norm` -> `output.weight`.
        let mut lane_logit_rows = Vec::with_capacity(lanes.len());
        let mut total_logit_rows = 0usize;
        if compute_logits {
            encode_mhc_pre_collapse(
                &enc,
                total_tokens,
                h,
                &scratch.inp_4s,
                Some(&scratch.prev_ffn_pre),
                &scratch.final_h,
            )?;

            match logit_mode {
                DeepSeekV4LogitMode::None => {}
                DeepSeekV4LogitMode::AllTokens => {
                    total_logit_rows = total_tokens;
                    for span in &spans {
                        lane_logit_rows.push((span.tok_offset, span.tokens));
                    }
                    encode_rmsnorm(
                        &enc,
                        &scratch.final_h,
                        &self.weights.output_norm,
                        &scratch.final_normed,
                        h,
                        total_tokens,
                        rms_eps,
                    )?;
                }
                DeepSeekV4LogitMode::LastTokenPerLane => {
                    // Compact each lane's final token row into `final_normed[0..lanes.len()]`
                    // (reusing `cur_h` as compact pre-norm staging so we only project `c` rows through `output.weight`!).
                    total_logit_rows = spans.len();
                    for (lane_idx, span) in spans.iter().enumerate() {
                        lane_logit_rows.push((lane_idx, 1));
                        let last_row = span.tok_offset + span.tokens - 1;
                        let src_row = scratch
                            .final_h
                            .byte_slice(last_row * h * size_of::<f32>(), h * size_of::<f32>())?;
                        let dst_row = scratch
                            .cur_h
                            .byte_slice(lane_idx * h * size_of::<f32>(), h * size_of::<f32>())?;
                        encode_copy_f32(&enc, &src_row, &dst_row, h)?;
                    }
                    encode_rmsnorm(
                        &enc,
                        &scratch.cur_h,
                        &self.weights.output_norm,
                        &scratch.final_normed,
                        h,
                        total_logit_rows,
                        rms_eps,
                    )?;
                }
            }

            if total_logit_rows > scratch.max_logit_rows {
                scratch.logits = self
                    .device
                    .buffer(total_logit_rows * self.config.vocab_size * size_of::<f32>())?;
                scratch.max_logit_rows = total_logit_rows;
            }
            self.encode_dense_linear(
                &enc,
                total_logit_rows,
                &scratch.final_normed,
                &self.weights.output,
                &scratch.logits,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
        }

        // Single GPU submit & wait!
        if let Err(err) = enc.finish() {
            for (state, _) in lanes.iter_mut() {
                state.clear_active_verify_capture();
            }
            if let Some(st) = moe_stream_guard.as_deref_mut() {
                st.release_all_pins_after_drain();
            }
            return Err(err.into());
        }
        if let Some(st) = moe_stream_guard.as_deref_mut() {
            st.release_all_pins_after_drain();
        }
        scratch.last_tap_total_tokens = total_tokens;

        // Advance every lane's sequence counters, compressed lengths, carry flags, and Engram history.
        for (state, seg) in lanes.iter_mut() {
            match seg {
                DeepSeekV4InputSegment::Text(toks) => state.commit_tokens(toks),
                DeepSeekV4InputSegment::ImageEmbeddings { token_count, .. } => {
                    state.commit_dead_tokens(*token_count);
                }
            }
        }

        // Read back logits and optional hidden-state taps per lane.
        let vocab = self.config.vocab_size;
        let all_logits = if compute_logits && total_logit_rows > 0 {
            scratch.logits.read_range_f32(0, total_logit_rows * vocab)?
        } else {
            Vec::new()
        };

        let mut all_taps_host: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        if readback_taps_to_host {
            for (&l, buf) in &scratch.tap_buffers {
                all_taps_host.insert(l, buf.read_range_f32(0, total_tokens * h)?);
            }
        }

        let mut outputs = Vec::with_capacity(spans.len());
        for (lane_idx, span) in spans.into_iter().enumerate() {
            let (logits, logit_rows) = if compute_logits {
                let (row_start, row_cnt) = lane_logit_rows[lane_idx];
                (
                    all_logits[row_start * vocab..(row_start + row_cnt) * vocab].to_vec(),
                    row_cnt,
                )
            } else {
                (Vec::new(), 0)
            };
            let mut hidden_taps = BTreeMap::new();
            for (&l, full) in &all_taps_host {
                let slice = full[span.tok_offset * h..(span.tok_offset + span.tokens) * h].to_vec();
                hidden_taps.insert(l, slice);
            }
            outputs.push(DeepSeekV4ForwardOutput {
                logits,
                logit_rows,
                hidden_taps,
                engram_stats: span.engram_stats,
            });
        }
        Ok(outputs)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_streamed_ggml_moe_layer(
        &self,
        enc: &mut Encoder<'_>,
        st: &mut DeepSeekV4MoeStreamState,
        scratch: &ForwardScratch,
        pool_layer_idx: usize,
        uniform_router_bias: Option<&Buffer>,
        router_cfg: MoeRouterConfig,
        g_fmt: metal::nn::moe::GgmlMoeFormat,
        g_stride: u64,
        g_row: usize,
        u_fmt: metal::nn::moe::GgmlMoeFormat,
        u_stride: u64,
        u_row: usize,
        d_fmt: metal::nn::moe::GgmlMoeFormat,
        d_stride: u64,
        d_row: usize,
        total_tokens: usize,
        n_exp: usize,
        exp_top_k: usize,
        h: usize,
        exp_ff: usize,
        exp_clamp: f32,
        step_phase: StepPhase,
    ) -> Result<(), DeepSeekV4ModelError> {
        let act = MoeActivationKind::PreClampedSwiGlu { limit: exp_clamp };

        // Fast path: identity full-capacity layer already fully resident in `MoeSlotPool`.
        if st.promoted_resident[pool_layer_idx] {
            let layer_pool = st.pool.layer(pool_layer_idx).ok_or_else(|| {
                DeepSeekV4ModelError::InvalidInput("missing MoE layer pool".into())
            })?;
            let (g_buf, u_buf, d_buf) = layer_pool.raw_split_buffers()?;
            let g_slice = GgmlMoeWeightSlice {
                buffer: g_buf,
                format: g_fmt,
                base_byte_offset: 0,
                expert_stride_bytes: g_stride,
                row_stride_bytes: g_row,
            };
            let u_slice = GgmlMoeWeightSlice {
                buffer: u_buf,
                format: u_fmt,
                base_byte_offset: 0,
                expert_stride_bytes: u_stride,
                row_stride_bytes: u_row,
            };
            let d_slice = GgmlMoeWeightSlice {
                buffer: d_buf,
                format: d_fmt,
                base_byte_offset: 0,
                expert_stride_bytes: d_stride,
                row_stride_bytes: d_row,
            };
            let router_launch = uniform_router_bias.map(|bias| GgmlMoeRouterLaunch {
                logits: &scratch.router_logits,
                bias: Some(bias),
                config: router_cfg,
            });
            encode_ggml_moe(
                enc,
                router_launch,
                &scratch.normed_h,
                g_slice,
                u_slice,
                d_slice,
                &scratch.moe_ws,
                total_tokens,
                n_exp,
                exp_top_k,
                h,
                exp_ff,
                act,
                MoeCombineEpilogue::PlainOut(&scratch.moe_out),
            )?;
            return Ok(());
        }

        if total_tokens > st.stream_ws.max_tokens() {
            st.stream_ws = MoeStreamWorkspace::allocate(&self.device, total_tokens, exp_top_k, h)?;
        }

        // 1. Route top-K on GPU (unless already pre-routed per run for mixed text/image),
        //    then drain so CPU reads `topk_ids`.
        if let Some(exp_probs_b) = uniform_router_bias {
            encode_moe_route_topk_configured(
                enc,
                &scratch.router_logits,
                Some(exp_probs_b),
                &scratch.moe_ws.topk_ids,
                &scratch.moe_ws.topk_weights,
                total_tokens,
                n_exp,
                exp_top_k,
                router_cfg,
            )?;
        }
        enc.flush_and_wait()?;

        let total_assign = total_tokens * exp_top_k;
        st.topk_scratch.clear();
        st.topk_scratch.reserve(total_assign);
        let raw_bytes = scratch
            .moe_ws
            .topk_ids
            .read_range(0, total_assign * size_of::<u32>())?;
        for &chunk in raw_bytes.as_chunks::<4>().0 {
            st.topk_scratch.push(u32::from_le_bytes(chunk));
        }

        let done_epoch = st.pool.fence().completed_epoch();
        st.caches[pool_layer_idx].advance_completed_epoch(done_epoch);

        // 2. Plan execution waves & reserve monotonic GPU epochs for every wave.
        let start_epoch = st.pool.fence_mut().next_epoch();
        let waves = st.caches[pool_layer_idx].plan_step_waves_with_phase(
            &st.topk_scratch,
            total_tokens,
            exp_top_k,
            start_epoch,
            step_phase,
        )?;
        for _ in 1..waves.len() {
            let _ = st.pool.fence_mut().next_epoch();
        }
        let slot_count = st.caches[pool_layer_idx].slot_count();

        // 3. Execute waves: NVMe load misses -> wave GGML MoE -> scatter -> signal epoch.
        for (wave_idx, wave) in waves.iter().enumerate() {
            let mut required_gpu_epoch = 0u64;
            if wave.requires_fence_before_load {
                required_gpu_epoch = required_gpu_epoch.max(wave.wait_epoch);
            }
            if wave_idx >= 2 {
                required_gpu_epoch = required_gpu_epoch.max(waves[wave_idx - 2].wave_epoch);
            }
            if required_gpu_epoch > 0 && st.pool.fence().completed_epoch() < required_gpu_epoch {
                if st.is_pread || wave_idx >= 2 {
                    enc.flush_and_wait()?;
                    let done = st.pool.fence().completed_epoch().max(required_gpu_epoch);
                    st.caches[pool_layer_idx].advance_completed_epoch(done);
                } else {
                    enc.flush_command_buffer()?;
                }
            }

            if !wave.loads.is_empty() {
                let wait_ep = if !st.is_pread && wave.requires_fence_before_load {
                    wave.wait_epoch
                } else {
                    0
                };
                submit_and_wait_ggml_moe_loads(st, pool_layer_idx, &wave.loads, wait_ep)?;
            }

            let (w_slots, w_assign) = wave.remap_topk_ids(&st.topk_scratch, n_exp);
            st.stream_ws.write_wave_topk_ids(wave_idx, &w_slots)?;

            let layer_pool = st.pool.layer(pool_layer_idx).ok_or_else(|| {
                DeepSeekV4ModelError::InvalidInput("missing MoE layer pool".into())
            })?;
            let (g_buf, u_buf, d_buf) = layer_pool.raw_split_buffers()?;
            let g_slice = GgmlMoeWeightSlice {
                buffer: g_buf,
                format: g_fmt,
                base_byte_offset: 0,
                expert_stride_bytes: g_stride,
                row_stride_bytes: g_row,
            };
            let u_slice = GgmlMoeWeightSlice {
                buffer: u_buf,
                format: u_fmt,
                base_byte_offset: 0,
                expert_stride_bytes: u_stride,
                row_stride_bytes: u_row,
            };
            let d_slice = GgmlMoeWeightSlice {
                buffer: d_buf,
                format: d_fmt,
                base_byte_offset: 0,
                expert_stride_bytes: d_stride,
                row_stride_bytes: d_row,
            };

            encode_ggml_moe_wave(
                enc,
                st.stream_ws.wave_topk_buffer(wave_idx),
                &scratch.normed_h,
                g_slice,
                u_slice,
                d_slice,
                &scratch.moe_ws,
                total_tokens,
                slot_count,
                exp_top_k,
                w_assign,
                h,
                exp_ff,
                act,
            )?;
            if w_assign > 0 {
                st.stream_ws.encode_scatter_wave_y(
                    enc,
                    st.stream_ws.wave_topk_buffer(wave_idx),
                    &scratch.moe_ws.assign_to_grouped,
                    &scratch.moe_ws.expert_y,
                    total_assign,
                    h,
                    false,
                )?;
            }
            st.pool.fence().signal_gpu_epoch(enc, wave.wave_epoch)?;
        }

        // 4. Canonical FP32 top-K combine matching `FullResident` accumulation order.
        encode_moe_combine_canonical(
            enc,
            &st.stream_ws.wave_expert_y,
            &st.stream_ws.identity_assign_to_grouped,
            total_tokens,
            h,
            exp_top_k,
            false,
            MoeCombineEpilogue::PlainOut(&scratch.moe_out),
        )?;
        st.try_promote_layer(&self.device, pool_layer_idx);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dense_linear(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        x_f32: &Buffer,
        weight: &DenseLinearWeight,
        out_f32: &Buffer,
        x_half_scratch: &Buffer,
        w_tiled_scratch: Option<&Buffer>,
    ) -> Result<(), GpuError> {
        match weight {
            DenseLinearWeight::Ggml {
                format,
                shard_index,
                byte_offset,
                out_features,
                in_features,
            } => {
                let shape = GgmlLinearShape::new(*format, rows, *out_features, *in_features)?;
                let w = GgmlWeight::new(
                    *format,
                    &self.weights.shard_buffers[*shard_index],
                    *byte_offset,
                );
                let _ = encode_ggml_linear(
                    enc,
                    shape,
                    x_f32,
                    w,
                    out_f32,
                    GgmlLinearScratch {
                        x_half: (rows >= 2).then_some(x_half_scratch),
                        w_tiled: w_tiled_scratch,
                    },
                )?;
                Ok(())
            }
            DenseLinearWeight::F32 {
                buffer,
                out_features,
                in_features,
            } => encode_f32_matmul_row(
                enc,
                rows,
                *out_features,
                *in_features,
                x_f32,
                buffer,
                out_f32,
            ),
            DenseLinearWeight::Bf16 {
                buffer,
                out_features,
                in_features,
            } => encode_bf16_matmul_f32(
                enc,
                rows,
                *out_features,
                *in_features,
                x_f32,
                buffer,
                out_f32,
            ),
            DenseLinearWeight::F16 {
                buffer,
                out_features,
                in_features,
            } => encode_grouped_linear(
                enc,
                GroupedLinearShape::new(rows, 1, *in_features, *out_features)?,
                GroupedLinearWeightDtype::F16,
                x_f32,
                buffer,
                out_f32,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_grouped_o_a(
        &self,
        enc: &Encoder<'_>,
        tokens: usize,
        num_groups: usize,
        group_in: usize,
        group_out: usize,
        x_tgd: &Buffer,
        weight: &DenseLinearWeight,
        in_gtd: &Buffer,
        out_gtd: &Buffer,
        out_tgd: &Buffer,
        x_half_scratch: &Buffer,
        w_tiled_scratch: Option<&Buffer>,
    ) -> Result<(), GpuError> {
        match weight {
            DenseLinearWeight::F32 { buffer, .. } => encode_grouped_linear(
                enc,
                GroupedLinearShape::new(tokens, num_groups, group_in, group_out)?,
                GroupedLinearWeightDtype::F32,
                x_tgd,
                buffer,
                out_tgd,
            ),
            DenseLinearWeight::Bf16 { buffer, .. } => encode_grouped_linear(
                enc,
                GroupedLinearShape::new(tokens, num_groups, group_in, group_out)?,
                GroupedLinearWeightDtype::Bf16,
                x_tgd,
                buffer,
                out_tgd,
            ),
            DenseLinearWeight::F16 { buffer, .. } => encode_grouped_linear(
                enc,
                GroupedLinearShape::new(tokens, num_groups, group_in, group_out)?,
                GroupedLinearWeightDtype::F16,
                x_tgd,
                buffer,
                out_tgd,
            ),
            DenseLinearWeight::Ggml {
                format,
                shard_index,
                byte_offset,
                ..
            } => {
                // Small-batch (`1 <= tokens <= 4`) Q5_K grouped projection: launch all
                // `num_groups` along `grid.z` in 1 dispatch with zero transposes and
                // 1.0x weight reuse across concurrent decode lanes.
                if tokens <= 4 && *format == GgmlWeightFormat::Q5K {
                    let w_all = GgmlWeight::new(
                        *format,
                        &self.weights.shard_buffers[*shard_index],
                        *byte_offset,
                    );
                    return encode_ggml_q5_k_grouped_gemv(
                        enc, tokens, num_groups, group_out, group_in, x_tgd, w_all, out_tgd,
                    );
                }
                let (src_grouped, dst_grouped) = if tokens == 1 {
                    (x_tgd, out_tgd)
                } else {
                    encode_transpose_tgd_to_gtd_f32(
                        enc, tokens, num_groups, group_in, x_tgd, in_gtd,
                    )?;
                    (in_gtd, out_gtd)
                };
                let row_bytes = format.row_bytes(group_in)?;
                let group_weight_bytes = (group_out * row_bytes) as u64;
                let in_slice_bytes = tokens * group_in * size_of::<f32>();
                let out_slice_bytes = tokens * group_out * size_of::<f32>();
                let shape = GgmlLinearShape::new(*format, tokens, group_out, group_in)?;
                for g in 0..num_groups {
                    let x_g = src_grouped.byte_slice(g * in_slice_bytes, in_slice_bytes)?;
                    let out_g = dst_grouped.byte_slice(g * out_slice_bytes, out_slice_bytes)?;
                    let w_g = GgmlWeight::new(
                        *format,
                        &self.weights.shard_buffers[*shard_index],
                        byte_offset + (g as u64) * group_weight_bytes,
                    );
                    let _ = encode_ggml_linear(
                        enc,
                        shape,
                        &x_g,
                        w_g,
                        &out_g,
                        GgmlLinearScratch {
                            x_half: (tokens >= 2).then_some(x_half_scratch),
                            w_tiled: w_tiled_scratch,
                        },
                    )?;
                }
                if tokens > 1 {
                    encode_transpose_gtd_to_tgd_f32(
                        enc, tokens, num_groups, group_out, out_gtd, out_tgd,
                    )?;
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_ppl_nll_helpers_compute_exact_fp64_and_reject_invalid_inputs() {
        // Uniform logits [0, 0, 0, 0] -> NLL = ln(4), PPL = 4.0
        let uniform = [0.0f32; 4];
        let nll = row_nll_f64(&uniform, 2).expect("uniform nll");
        assert!((nll - 4.0f64.ln()).abs() < 1e-12);

        // Shift invariance: [1000, 1001, 1002] vs [0, 1, 2]
        let a = row_nll_f64(&[1000.0, 1001.0, 1002.0], 1).expect("shifted nll");
        let b = row_nll_f64(&[0.0, 1.0, 2.0], 1).expect("base nll");
        assert!((a - b).abs() < 1e-12);

        let chunk_logits = [0.0f32, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let sum = chunk_nll_sum_f64(&chunk_logits, &[0, 3], 4).expect("chunk sum");
        let report = perplexity_report_from_nll(sum, 2).expect("report");
        assert_eq!(report.token_count, 2);
        assert!((report.mean_nll - 4.0f64.ln()).abs() < 1e-12);
        assert!((report.perplexity - 4.0).abs() < 1e-12);

        assert!(row_nll_f64(&[0.0, f32::NAN], 0).is_err());
        assert!(row_nll_f64(&[0.0, f32::INFINITY], 0).is_err());
        assert!(row_nll_f64(&[0.0, 1.0], 2).is_err());
        assert!(perplexity_report_from_nll(0.0, 0).is_err());
    }

    #[test]
    fn multimodal_segment_validation_row_runs_and_history_helpers() {
        let emb = vec![0.25f32; 3 * 16];
        let valid_img = DeepSeekV4InputSegment::ImageEmbeddings {
            embeddings_f32: &emb,
            token_count: 3,
        };
        assert_eq!(valid_img.token_count(), 3);
        assert!(!valid_img.is_empty());
        assert!(valid_img.is_image());
        valid_img.validate(16).expect("valid image segment");

        // Mismatched embedding buffer length rejected without panicking.
        let bad_len = DeepSeekV4InputSegment::ImageEmbeddings {
            embeddings_f32: &emb[..30],
            token_count: 3,
        };
        assert!(bad_len.validate(16).is_err());

        // Overflowing token_count * hidden_size rejected without panicking.
        let overflow = DeepSeekV4InputSegment::ImageEmbeddings {
            embeddings_f32: &[],
            token_count: usize::MAX,
        };
        assert!(overflow.validate(16).is_err());

        // Contiguous text/image runs coalesce adjacent lanes of the same modality.
        let runs = coalesce_row_runs(&[(2, false), (3, false), (4, true), (5, true), (1, false)]);
        assert_eq!(
            runs,
            vec![
                RowRun {
                    start: 0,
                    len: 5,
                    is_image: false,
                },
                RowRun {
                    start: 5,
                    len: 9,
                    is_image: true,
                },
                RowRun {
                    start: 14,
                    len: 1,
                    is_image: false,
                },
            ]
        );

        assert_eq!(
            next_history_after_dead(&[10, 20], 1, 3),
            vec![10, 20, ENGRAM_DEAD_TOKEN]
        );
        assert_eq!(
            next_history_after_dead(&[10, 20], 4, 3),
            vec![ENGRAM_DEAD_TOKEN; 3]
        );
        assert_eq!(
            next_history_after_text(&[20, ENGRAM_DEAD_TOKEN], &[30], 3),
            vec![20, ENGRAM_DEAD_TOKEN, 30]
        );
    }
}
