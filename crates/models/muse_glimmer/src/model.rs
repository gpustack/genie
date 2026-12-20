#![forbid(unsafe_code)]

//! 52-layer `muse_glimmer` text runtime on Metal GPU with split KV storage,
//! Apple9+ `AneFfnHost` co-prefill, DFlash-2 layer-tap capture & vocabulary
//! bridge, teacher-forced perplexity evaluation, and an independent FP64 CPU
//! reference oracle.
//!
//! Architecture contract verified against upstream `modeling_muse_glimmer.py`:
//! - Weightless FP32 input token RMSNorm (`rmsnorm_unit_f32`, `eps = 1e-5`)
//!   applied ONCE before Layer 0 to both text token embeddings and injected
//!   raw `vision_projection` rows.
//! - 3:1 repeating hybrid attention: 39 local `sliding_attention` layers
//!   (`sliding_window = 2048`, NeoX RoPE `theta = 500000.0`, per-sequence ring
//!   buffers sized `sliding_window + max_batch_tokens`) + 13 global
//!   `full_attention` layers (`layer_rope_theta = 0`, NoPE, backed by
//!   `metal::kv_pool::KvPagePool`).
//! - Weightless per-head FP32 Q/K RMSNorm (`eps = 1e-5`, BF16 RNE rounding)
//!   with `qk_scale_factor = 3.87` applied to Q only (`K` uses `scale = 1.0`),
//!   standard SDPA `1 / sqrt(head_dim)` scaling, and `self_attn.gate_proj`
//!   sigmoid gating before `o_proj`.
//! - Four per-layer sandwich FP32 RMSNorms (`1e-5` pre / `1e-8` post) using
//!   `NormWeightCentering` detection, plus ALWAYS-unshifted final
//!   `model.language_model.norm.weight` (`1e-5`).
//! - Untied `lm_head` followed by `logit_scale_softcap`:
//!   `softcap * tanh((output_multiplier * logits) / softcap)`.

use std::fmt;
use std::mem::size_of;
use std::path::Path;
use std::sync::Arc;

use blocks::{rms_norm_f64, NormWeightCentering};
use metal::ane_ffn::{
    encode_ane_ffn_join_epilogue, encode_down_gpu, run_ane_block_retryable,
    swa_ring_supports_zero_copy_retry, AneFfnEpilogue, AneFfnError, AneFfnHost, AneFfnLayerWeights,
    DownParams, SharedExecutor, DEFAULT_ANE_BLOCK_ROWS_LIMIT, KERNELS as ANE_FFN_KERNELS,
};
use metal::dflash::{encode_swiglu, SWIGLU_KERNEL};
use metal::kv_pool::{
    encode_attention_paged, encode_attention_split_online_paged, encode_cache_write_v_paged,
    KvFormat, KvPagePool, KvPoolLayout, PhysicalPage, DEFAULT_KV_PAGE_SIZE, PAGED_KV_KERNELS,
};
use metal::nn::norm_qk::{
    encode_k_rmsnorm_unit_scale_rope_paged, encode_logit_scale_softcap_f32,
    encode_qk_rmsnorm_unit_scale_rope_f32, encode_rmsnorm_post_add_f32,
    encode_rmsnorm_post_add_prenorm_f32, encode_rmsnorm_unit_f32, required_norm_qk_kernels,
    PagedKUnitNormArgs,
};
use metal::nn::state_codec::{
    encode_state_codec_bf16_to_f32, encode_state_codec_f32_to_bf16, StateCodecShape,
    STATE_CODEC_DECODE_BF16_KERNEL, STATE_CODEC_ENCODE_BF16_KERNEL,
};
use metal::nn::swa_attn::{
    encode_kv_compact_tree_ring, encode_kv_rmsnorm_unit_scale_rope_ring, encode_swa_ring_attn,
    encode_swa_ring_attn_prefill_mma_hd128, encode_swa_ring_attn_tensor_hd128_bf16,
    encode_swa_ring_attn_tree, encode_swa_ring_attn_tree_tensor_hd128_bf16,
    required_swa_attn_kernels, SwaRingAttnArgs, SwaRingDtype, SwaRingKvPrepArgs,
    SwaRingTreeAttnArgs,
};
use metal::nn::{
    encode_attention_combine, encode_embed_gather, encode_linear, encode_rmsnorm,
    required_embed_kernels, required_linear_kernels, ActivationFormat, AttentionShape,
    AttentionSplitShape, Buffer, Device, EmbedWeight, EmbedWeightFormat, Encoder, GpuError,
    HardwareTier, LinearParams, LinearScratch, LinearWeight, WeightFormat,
    ATTENTION_COMBINE_KERNEL, RMSNORM_KERNEL,
};

use crate::config::{MuseGlimmerConfig, MuseGlimmerConfigError, MuseGlimmerLayerType};
use crate::vision::{required_vision_kernels, MuseGlimmerVisionError, MuseGlimmerVisionTower};
use crate::weights::{
    bytes_to_f32_vec, check_layer_norm_centering, dequantize_affine_g64_to_f32, f32_slice_to_bytes,
    round_f32_to_bf16_f32, Dtype, GpuLinearWeight, MuseGlimmerUploader, MuseGlimmerWeightError,
    MuseGlimmerWeights, QuantBits,
};

const MUL_SIGMOID_KERNEL: &str = "mul_sigmoid";

/// Default maximum tokens per prefill chunk (`1024`, matching `DEFAULT_ANE_BLOCK_ROWS_LIMIT`).
pub const DEFAULT_MAX_BATCH_TOKENS: usize = DEFAULT_ANE_BLOCK_ROWS_LIMIT;

/// Default DFlash-2 target capture layers for 52-layer `Muse-Glimmer-1.5-30B`.
pub const DEFAULT_DFLASH2_TARGET_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];

/// Runtime configuration options for opening a [`MuseGlimmerModel`].
#[derive(Debug, Clone)]
pub struct MuseGlimmerRuntimeOptions {
    /// Maximum context length (tokens) reserved in the global `KvPagePool`.
    pub max_context: usize,
    /// Maximum tokens processed per prefill chunk (also sizes SWA ring headroom `window + max_batch_tokens`).
    pub max_batch_tokens: usize,
    /// Storage format for the 13 global NoPE layers in `KvPagePool`.
    pub kv_format: KvFormat,
    /// Storage format for the 39 local SWA-2048 ring buffers (`Bf16` default; `F32` for reference precision).
    pub swa_dtype: SwaRingDtype,
    /// Tokens per physical page in `KvPagePool` (default `32`).
    pub page_size: usize,
    /// Round normalized Q/K to IEEE BF16 RNE before RoPE (matches upstream BF16 reference).
    pub round_qk_bf16: bool,
    /// Whether to attempt loading the 50-layer ViT-G/14 vision tower when present.
    pub load_vision: bool,
    /// Extra Metal kernel names to compile into the same `Device` (e.g. sampling or DFlash-2 kernels).
    pub extra_kernels: Vec<&'static str>,
}

impl Default for MuseGlimmerRuntimeOptions {
    fn default() -> Self {
        Self {
            max_context: 4096,
            max_batch_tokens: DEFAULT_MAX_BATCH_TOKENS,
            kv_format: KvFormat::Bf16,
            swa_dtype: SwaRingDtype::Bf16,
            page_size: DEFAULT_KV_PAGE_SIZE,
            round_qk_bf16: true,
            load_vision: true,
            extra_kernels: Vec::new(),
        }
    }
}

/// Errors returned by `MuseGlimmerModel` loading and execution.
#[derive(Debug)]
pub enum MuseGlimmerModelError {
    Config(MuseGlimmerConfigError),
    Weight(MuseGlimmerWeightError),
    Vision(MuseGlimmerVisionError),
    Gpu(GpuError),
    InvalidInput(String),
}

impl fmt::Display for MuseGlimmerModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(err) => write!(f, "muse_glimmer config error: {err}"),
            Self::Weight(err) => write!(f, "muse_glimmer weight error: {err}"),
            Self::Vision(err) => write!(f, "muse_glimmer vision error: {err}"),
            Self::Gpu(err) => write!(f, "muse_glimmer GPU error: {err}"),
            Self::InvalidInput(msg) => write!(f, "muse_glimmer invalid input: {msg}"),
        }
    }
}

impl std::error::Error for MuseGlimmerModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(err) => Some(err),
            Self::Weight(err) => Some(err),
            Self::Vision(err) => Some(err),
            Self::Gpu(err) => Some(err),
            Self::InvalidInput(_) => None,
        }
    }
}

impl From<MuseGlimmerConfigError> for MuseGlimmerModelError {
    fn from(err: MuseGlimmerConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<MuseGlimmerWeightError> for MuseGlimmerModelError {
    fn from(err: MuseGlimmerWeightError) -> Self {
        Self::Weight(err)
    }
}

impl From<MuseGlimmerVisionError> for MuseGlimmerModelError {
    fn from(err: MuseGlimmerVisionError) -> Self {
        Self::Vision(err)
    }
}

impl From<GpuError> for MuseGlimmerModelError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

/// Collect every Metal kernel required by `MuseGlimmerModel` (text, split KV,
/// ANE FFN, state-codec BF16 capture, optional vision, and caller extras).
pub fn required_muse_glimmer_kernels(
    linear_formats: &[WeightFormat],
    embed_format: EmbedWeightFormat,
    tier: HardwareTier,
    include_vision: bool,
    extra: &[&'static str],
) -> Vec<&'static str> {
    let mut kernels = required_linear_kernels(linear_formats, tier, true);
    let mut push_unique = |k: &'static str| {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    };

    for k in required_embed_kernels(&[embed_format]) {
        push_unique(k);
    }
    for k in required_norm_qk_kernels() {
        push_unique(k);
    }
    for k in required_swa_attn_kernels() {
        push_unique(k);
    }
    for &k in PAGED_KV_KERNELS {
        push_unique(k);
    }
    for &k in ANE_FFN_KERNELS {
        push_unique(k);
    }
    for k in [
        RMSNORM_KERNEL,
        MUL_SIGMOID_KERNEL,
        SWIGLU_KERNEL,
        ATTENTION_COMBINE_KERNEL,
        STATE_CODEC_ENCODE_BF16_KERNEL,
        STATE_CODEC_DECODE_BF16_KERNEL,
    ] {
        push_unique(k);
    }
    if include_vision {
        for k in required_vision_kernels(tier) {
            push_unique(k);
        }
    }
    for &k in extra {
        push_unique(k);
    }
    kernels
}

/// Output logit mode for [`MuseGlimmerModel::forward_chunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitMode {
    /// Compute logits for only the final token in the chunk (`[1, vocab_size]`).
    LastToken,
    /// Compute logits for every token in the chunk (`[rows, vocab_size]`, used for teacher-forced NLL & tree verify).
    AllTokens,
    /// Skip `lm_head` and final norm (intermediate prefill chunk).
    None,
}

/// Raw `vision_projection` rows to scatter into a prompt chunk BEFORE the
/// single weightless FP32 token RMSNorm (`rmsnorm_unit_f32`, `eps = 1e-5`).
#[derive(Debug, Clone, Copy)]
pub struct VisionInjection<'a> {
    /// Row indices (`0..chunk_len`) in the current chunk to replace with vision rows.
    pub token_positions: &'a [usize],
    /// Flattened `[token_positions.len(), hidden_size]` FP32 raw `vision_projection` embeddings.
    pub embeddings: &'a [f32],
}

/// Borrowed raw vocabulary descriptors for constructing `dflash2::MetalVocabularyRef`
/// (`TargetVocabInner::Metal`, `draftEmbeddingNorm = false`, `draftSoftcap = false`)
/// without creating a cyclic crate dependency on `dflash2`.
#[derive(Clone, Copy)]
pub struct MuseGlimmerVocabParts<'a> {
    pub device: &'a Device,
    pub vocab_size: usize,
    pub head_vocab_size: usize,
    pub hidden_size: usize,
    /// Raw un-normed `embed_tokens` table (`draftEmbeddingNorm = false`).
    pub embed: EmbedWeight<'a>,
    /// Raw un-softcapped `lm_head` projection (`draftSoftcap = false`).
    pub head: LinearWeight<'a>,
    pub linear_scratch: LinearScratch<'a>,
}

/// Preallocated GPU capture buffers for DFlash-2 target hidden-state taps
/// (default `target_layer_ids = [1, 13, 25, 37, 49]`, 0-indexed post-layer
/// residual stream rounded to IEEE BF16 RNE as stored).
pub struct MuseGlimmerCapturePlan {
    target_layer_ids: Vec<usize>,
    max_rows: usize,
    hidden_size: usize,
    /// One `[max_rows, hidden_size]` FP32 slot per captured layer (containing exact BF16-rounded values),
    /// directly consumable by `dflash2::Drafter::encode_commit_captured_slots_small`.
    slots: Vec<Buffer>,
    /// Reusable `[max_rows, hidden_size]` BF16 staging buffer for RNE rounding on GPU.
    bf16_staging: Buffer,
}

impl MuseGlimmerCapturePlan {
    pub fn allocate(
        device: &Device,
        target_layer_ids: &[usize],
        num_layers: usize,
        max_rows: usize,
        hidden_size: usize,
    ) -> Result<Self, MuseGlimmerModelError> {
        if target_layer_ids.is_empty() || max_rows == 0 || hidden_size == 0 {
            return Err(MuseGlimmerModelError::InvalidInput(
                "capture plan requires non-empty target_layer_ids, max_rows > 0, hidden_size > 0"
                    .into(),
            ));
        }
        for &id in target_layer_ids {
            if id >= num_layers {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "capture target_layer_id {id} >= num_layers {num_layers}"
                )));
            }
        }
        let slot_bytes = max_rows * hidden_size * size_of::<f32>();
        let mut slots = Vec::with_capacity(target_layer_ids.len());
        for _ in target_layer_ids {
            slots.push(device.buffer(slot_bytes)?);
        }
        let bf16_staging = device.buffer(max_rows * hidden_size * size_of::<u16>())?;
        Ok(Self {
            target_layer_ids: target_layer_ids.to_vec(),
            max_rows,
            hidden_size,
            slots,
            bf16_staging,
        })
    }

    pub fn target_layer_ids(&self) -> &[usize] {
        &self.target_layer_ids
    }

    pub fn slots(&self) -> &[Buffer] {
        &self.slots
    }

    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn slot_index(&self, layer: usize) -> Option<usize> {
        self.target_layer_ids.iter().position(|&id| id == layer)
    }

    /// Read the first `rows` captured hidden vectors from `slot_idx` as `Vec<f32>`.
    pub fn read_slot_f32(
        &self,
        slot_idx: usize,
        rows: usize,
    ) -> Result<Vec<f32>, MuseGlimmerModelError> {
        let buf = self.slots.get(slot_idx).ok_or_else(|| {
            MuseGlimmerModelError::InvalidInput(format!("capture slot {slot_idx} out of range"))
        })?;
        if rows > self.max_rows {
            return Err(MuseGlimmerModelError::InvalidInput(format!(
                "capture read rows {rows} > max_rows {}",
                self.max_rows
            )));
        }
        let bytes = buf.read_range(0, rows * self.hidden_size * size_of::<f32>())?;
        Ok(bytes_to_f32_vec(&bytes))
    }
}

/// Teacher-forced negative log-likelihood and perplexity summary (`genie eval-ppl`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerplexityReport {
    pub total_nll: f64,
    pub token_count: usize,
    pub mean_nll: f64,
    pub perplexity: f64,
}

/// Per-layer SWA ring KV buffers for one active sequence.
pub struct SwaLayerRing {
    pub k_ring: Buffer,
    pub v_ring: Buffer,
}

/// Serializable snapshot of one sequence's split KV state (global `KvPagePool`
/// pages + local SWA ring payloads) for prefix caching, ColdTier, and rollback.
#[derive(Clone)]
pub struct MuseGlimmerSessionSnapshot {
    pub seq_len: usize,
    pub global_pages: Vec<Arc<PhysicalPage>>,
    pub swa_ring_capacity: usize,
    pub swa_dtype: SwaRingDtype,
    pub swa_k_bytes: Vec<Vec<u8>>,
    pub swa_v_bytes: Vec<Vec<u8>>,
}

/// Per-sequence split-KV session:
/// - 13 global NoPE layers paged in shared `KvPagePool` (`page_size = 32`).
/// - 39 local SWA-2048 layers in per-sequence ring buffers (`ring_capacity = sliding_window + max_batch_tokens`).
pub struct MuseGlimmerSession {
    seq_len: usize,
    max_context: usize,
    kv_pool: Arc<KvPagePool>,
    global_pages: Vec<Arc<PhysicalPage>>,
    page_table_buf: Buffer,
    swa_dtype: SwaRingDtype,
    swa_ring_capacity: usize,
    swa_kv_heads: usize,
    swa_head_dim: usize,
    swa_rings: Vec<SwaLayerRing>,
}

impl MuseGlimmerSession {
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    pub const fn swa_ring_capacity(&self) -> usize {
        self.swa_ring_capacity
    }

    pub const fn swa_dtype(&self) -> SwaRingDtype {
        self.swa_dtype
    }

    pub fn global_page_count(&self) -> usize {
        self.global_pages.len()
    }

    pub fn local_layer_count(&self) -> usize {
        self.swa_rings.len()
    }

    pub fn global_pages(&self) -> &[Arc<PhysicalPage>] {
        &self.global_pages
    }

    pub fn swa_rings(&self) -> &[SwaLayerRing] {
        &self.swa_rings
    }

    /// Reset sequence length to `0`, releasing leased global `KvPagePool` pages.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.global_pages.clear();
    }

    /// Rewind logical position to `new_len <= self.seq_len`, releasing any trailing global pages.
    pub fn truncate_to(&mut self, new_len: usize) -> Result<(), MuseGlimmerModelError> {
        if new_len > self.seq_len {
            return Err(MuseGlimmerModelError::InvalidInput(format!(
                "truncate_to({new_len}) exceeds seq_len {}",
                self.seq_len
            )));
        }
        self.seq_len = new_len;
        let needed_pages = if new_len == 0 {
            0
        } else {
            new_len.div_ceil(self.kv_pool.layout().page_size)
        };
        self.global_pages.truncate(needed_pages);
        Ok(())
    }

    /// Capture a restorable snapshot of global `PhysicalPage` handles and local SWA ring bytes.
    pub fn snapshot(&self) -> Result<MuseGlimmerSessionSnapshot, MuseGlimmerModelError> {
        let ring_bytes = self.swa_ring_capacity
            * self.swa_kv_heads
            * self.swa_head_dim
            * self.swa_dtype.elem_bytes();
        let mut swa_k_bytes = Vec::with_capacity(self.swa_rings.len());
        let mut swa_v_bytes = Vec::with_capacity(self.swa_rings.len());
        for ring in &self.swa_rings {
            swa_k_bytes.push(ring.k_ring.read_range(0, ring_bytes)?);
            swa_v_bytes.push(ring.v_ring.read_range(0, ring_bytes)?);
        }
        Ok(MuseGlimmerSessionSnapshot {
            seq_len: self.seq_len,
            global_pages: self.global_pages.clone(),
            swa_ring_capacity: self.swa_ring_capacity,
            swa_dtype: self.swa_dtype,
            swa_k_bytes,
            swa_v_bytes,
        })
    }

    /// Restore global pages and local SWA ring payloads from `snapshot`.
    pub fn restore(
        &mut self,
        device: &Device,
        snapshot: &MuseGlimmerSessionSnapshot,
    ) -> Result<(), MuseGlimmerModelError> {
        if snapshot.swa_k_bytes.len() != self.swa_rings.len()
            || snapshot.swa_ring_capacity != self.swa_ring_capacity
            || snapshot.swa_dtype != self.swa_dtype
        {
            return Err(MuseGlimmerModelError::InvalidInput(
                "session snapshot geometry mismatch".into(),
            ));
        }
        self.seq_len = snapshot.seq_len;
        self.global_pages = snapshot.global_pages.clone();
        for (idx, ring) in self.swa_rings.iter_mut().enumerate() {
            ring.k_ring = device.buffer_from_bytes(&snapshot.swa_k_bytes[idx])?;
            ring.v_ring = device.buffer_from_bytes(&snapshot.swa_v_bytes[idx])?;
        }
        self.sync_page_table()?;
        Ok(())
    }

    /// Hazard-free in-place compaction of accepted speculative tree slots across
    /// all local SWA ring layers via `encode_kv_compact_tree_ring`.
    pub fn compact_swa_tree(
        &mut self,
        device: &Device,
        base_len: usize,
        kept_indices: &[u32],
    ) -> Result<(), MuseGlimmerModelError> {
        let enc = device.encode()?;
        for ring in &self.swa_rings {
            encode_kv_compact_tree_ring(
                &enc,
                self.swa_dtype,
                &ring.k_ring,
                &ring.v_ring,
                self.swa_kv_heads,
                self.swa_head_dim,
                base_len,
                self.swa_ring_capacity,
                kept_indices,
            )?;
        }
        enc.finish()?;
        self.seq_len = base_len + kept_indices.len();
        let needed_pages = if self.seq_len == 0 {
            0
        } else {
            self.seq_len.div_ceil(self.kv_pool.layout().page_size)
        };
        self.global_pages.truncate(needed_pages);
        Ok(())
    }

    fn ensure_global_pages(&mut self, total_tokens: usize) -> Result<(), MuseGlimmerModelError> {
        if total_tokens > self.max_context {
            return Err(MuseGlimmerModelError::InvalidInput(format!(
                "sequence length {total_tokens} exceeds max_context {}",
                self.max_context
            )));
        }
        if self.kv_pool.layout().num_attn_layers == 0 {
            return Ok(());
        }
        let page_size = self.kv_pool.layout().page_size;
        let need_pages = total_tokens.div_ceil(page_size).max(1);
        // Copy-on-write tail page if the currently written page is shared with a snapshot/prefix cache.
        if self.seq_len > 0 && !self.seq_len.is_multiple_of(page_size) {
            let tail_idx = self.seq_len / page_size;
            if let Some(page) = self.global_pages.get(tail_idx) {
                if Arc::strong_count(page) > 1 {
                    let fresh = self.kv_pool.allocate()?;
                    fresh.write_bytes(page.as_bytes())?;
                    self.global_pages[tail_idx] = Arc::new(fresh);
                }
            }
        }
        while self.global_pages.len() < need_pages {
            self.global_pages.push(Arc::new(self.kv_pool.allocate()?));
        }
        self.sync_page_table()
    }

    fn sync_page_table(&mut self) -> Result<(), MuseGlimmerModelError> {
        let mut raw = Vec::with_capacity(self.global_pages.len().max(1) * size_of::<u32>());
        for p in &self.global_pages {
            raw.extend_from_slice(&p.slot_id().to_le_bytes());
        }
        if raw.is_empty() {
            raw.extend_from_slice(&0u32.to_le_bytes());
        }
        self.page_table_buf.write_range(0, &raw)?;
        Ok(())
    }
}

struct DecoderLayerGpuWeights {
    layer_type: MuseGlimmerLayerType,
    rope_theta: f32,
    local_ordinal: Option<usize>,
    global_ordinal: Option<usize>,
    input_layernorm: Buffer,
    post_attention_layernorm: Buffer,
    pre_feedforward_layernorm: Buffer,
    post_feedforward_layernorm: Buffer,
    q_proj: GpuLinearWeight,
    k_proj: GpuLinearWeight,
    v_proj: GpuLinearWeight,
    gate_proj: GpuLinearWeight,
    o_proj: GpuLinearWeight,
    mlp_gate_proj: GpuLinearWeight,
    mlp_up_proj: GpuLinearWeight,
    mlp_down_proj: GpuLinearWeight,
}

struct MuseGlimmerScratch {
    max_rows: usize,
    tokens: Buffer,
    residual_x: Buffer,
    normed: Buffer,
    sub_out: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    gate: Buffer,
    attn_out: Buffer,
    mlp_gate: Buffer,
    mlp_up: Buffer,
    logits_raw: Buffer,
    logits_out: Buffer,
    split_partial: Buffer,
    split_meta: Buffer,
    linear_act: Buffer,
    linear_skinny_row_sums: Buffer,
    linear_w4a8_codes: Buffer,
    linear_mxu_or_w4a8_scales: Buffer,
}

impl MuseGlimmerScratch {
    fn allocate(
        device: &Device,
        cfg: &MuseGlimmerConfig,
        max_rows: usize,
    ) -> Result<Self, GpuError> {
        let tc = &cfg.text_config;
        let h = tc.hidden_size;
        let inter = tc.intermediate_size;
        let q_dim = tc.q_dim();
        let kv_dim = tc.kv_dim();
        let vocab = tc.vocab_size;
        let max_k = h.max(inter).max(q_dim);
        let padded_rows = max_rows.div_ceil(64) * 64;
        let max_groups = max_k.div_ceil(64);
        let max_splits = 16usize;

        Ok(Self {
            max_rows,
            tokens: device.buffer(max_rows * size_of::<u32>())?,
            residual_x: device.buffer(max_rows * h * size_of::<f32>())?,
            normed: device.buffer(max_rows * h * size_of::<f32>())?,
            sub_out: device.buffer(max_rows * h * size_of::<f32>())?,
            q: device.buffer(max_rows * q_dim * size_of::<f32>())?,
            k: device.buffer(max_rows * kv_dim * size_of::<f32>())?,
            v: device.buffer(max_rows * kv_dim * size_of::<f32>())?,
            gate: device.buffer(max_rows * q_dim * size_of::<f32>())?,
            attn_out: device.buffer(max_rows * q_dim * size_of::<f32>())?,
            mlp_gate: device.buffer(max_rows * inter * size_of::<f32>())?,
            mlp_up: device.buffer(max_rows * inter * size_of::<f32>())?,
            logits_raw: device.buffer(max_rows * vocab * size_of::<f32>())?,
            logits_out: device.buffer(max_rows * vocab * size_of::<f32>())?,
            split_partial: device.buffer(max_splits * q_dim * size_of::<f32>())?,
            split_meta: device
                .buffer(max_splits * tc.num_attention_heads * 2 * size_of::<f32>())?,
            linear_act: device.buffer(padded_rows * max_k * size_of::<f32>())?,
            linear_skinny_row_sums: device.buffer(max_rows * max_groups * size_of::<f32>())?,
            linear_w4a8_codes: device.buffer(padded_rows * max_k)?,
            linear_mxu_or_w4a8_scales: device
                .buffer(padded_rows * max_groups * 2 * size_of::<f32>())?,
        })
    }

    fn linear_scratch(&self) -> LinearScratch<'_> {
        LinearScratch::new()
            .with_activation(Some(&self.linear_act))
            .with_skinny_row_sums(Some(&self.linear_skinny_row_sums))
            .with_w4a8_codes(Some(&self.linear_w4a8_codes))
            .with_mxu_or_w4a8_scales(Some(&self.linear_mxu_or_w4a8_scales))
    }
}

/// GPU-resident `muse_glimmer` multimodal inference model.
pub struct MuseGlimmerModel {
    device: Device,
    config: MuseGlimmerConfig,
    options: MuseGlimmerRuntimeOptions,
    layer_norm_centering: NormWeightCentering,
    centering_warning: Option<String>,
    alignment_warnings: Vec<String>,
    embed_tokens: GpuLinearWeight,
    layers: Vec<DecoderLayerGpuWeights>,
    final_norm: Buffer,
    lm_head: GpuLinearWeight,
    vision_tower: Option<MuseGlimmerVisionTower>,
    vision_fallback_warning: Option<String>,
    kv_pool: Arc<KvPagePool>,
    ane_ffn: Option<SharedExecutor>,
    scratch: MuseGlimmerScratch,
    text_weight_bytes: usize,
    pread_loaded_tensors: usize,
}

impl MuseGlimmerModel {
    /// Open `muse_glimmer` from a local checkpoint directory with `options`.
    pub fn open(
        dir: &Path,
        options: MuseGlimmerRuntimeOptions,
    ) -> Result<Self, MuseGlimmerModelError> {
        let config = MuseGlimmerConfig::from_dir(dir)?;
        let weights = MuseGlimmerWeights::open_dir(dir)?;
        let (linear_formats, embed_format) = weights.text_weight_formats(&config)?;
        let (vision_eligible, _) = weights.check_vision_eligibility(&config);
        let load_vision = options.load_vision && vision_eligible;

        // Open a probe-free Device with all required Metal 3 + optional Apple10+ Metal 4 kernels.
        let kernels = required_muse_glimmer_kernels(
            &linear_formats,
            embed_format,
            HardwareTier::TensorOps,
            load_vision,
            &options.extra_kernels,
        );
        let device = Device::open(&kernels)?;
        Self::from_parts(device, config, &weights, options)
    }

    fn from_parts(
        device: Device,
        config: MuseGlimmerConfig,
        weights: &MuseGlimmerWeights,
        options: MuseGlimmerRuntimeOptions,
    ) -> Result<Self, MuseGlimmerModelError> {
        let tc = &config.text_config;
        let centering = config.layer_norm_weight_centering();
        let layer_shift = centering.load_shift();

        let mut uploader = MuseGlimmerUploader::new(&device, weights)?;

        let embed_stem = weights.text_key("embed_tokens");
        let embed_tokens = uploader.upload_linear(&embed_stem, tc.vocab_size, tc.hidden_size)?;

        let lm_head_stem = format!("{}lm_head", weights.prefixes.lm_head);
        let lm_head = uploader.upload_linear(&lm_head_stem, tc.vocab_size, tc.hidden_size)?;

        // Final norm is ALWAYS unshifted (`shift = 0.0`, `OneCentered`), never `+1.0`!
        let (final_norm, _) =
            uploader.upload_1d_f32(&weights.text_key("norm.weight"), tc.hidden_size, 0.0)?;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut norm_means = Vec::with_capacity(tc.num_hidden_layers * 4);
        let mut local_idx = 0usize;
        let mut global_idx = 0usize;

        for i in 0..tc.num_hidden_layers {
            let p = weights.text_key(&format!("layers.{i}."));
            let (input_layernorm, m0) = uploader.upload_1d_f32(
                &format!("{p}input_layernorm.weight"),
                tc.hidden_size,
                layer_shift,
            )?;
            let (post_attention_layernorm, m1) = uploader.upload_1d_f32(
                &format!("{p}post_attention_layernorm.weight"),
                tc.hidden_size,
                layer_shift,
            )?;
            let (pre_feedforward_layernorm, m2) = uploader.upload_1d_f32(
                &format!("{p}pre_feedforward_layernorm.weight"),
                tc.hidden_size,
                layer_shift,
            )?;
            let (post_feedforward_layernorm, m3) = uploader.upload_1d_f32(
                &format!("{p}post_feedforward_layernorm.weight"),
                tc.hidden_size,
                layer_shift,
            )?;
            norm_means.extend_from_slice(&[m0, m1, m2, m3]);

            let q_proj = uploader.upload_linear(
                &format!("{p}self_attn.q_proj"),
                tc.q_dim(),
                tc.hidden_size,
            )?;
            let k_proj = uploader.upload_linear(
                &format!("{p}self_attn.k_proj"),
                tc.kv_dim(),
                tc.hidden_size,
            )?;
            let v_proj = uploader.upload_linear(
                &format!("{p}self_attn.v_proj"),
                tc.kv_dim(),
                tc.hidden_size,
            )?;
            let gate_proj = uploader.upload_linear(
                &format!("{p}self_attn.gate_proj"),
                tc.q_dim(),
                tc.hidden_size,
            )?;
            let o_proj = uploader.upload_linear(
                &format!("{p}self_attn.o_proj"),
                tc.hidden_size,
                tc.q_dim(),
            )?;
            let mlp_gate_proj = uploader.upload_linear(
                &format!("{p}mlp.gate_proj"),
                tc.intermediate_size,
                tc.hidden_size,
            )?;
            let mlp_up_proj = uploader.upload_linear(
                &format!("{p}mlp.up_proj"),
                tc.intermediate_size,
                tc.hidden_size,
            )?;
            let mlp_down_proj = uploader.upload_linear(
                &format!("{p}mlp.down_proj"),
                tc.hidden_size,
                tc.intermediate_size,
            )?;

            let layer_type = tc.layer_types[i];
            let (local_ordinal, global_ordinal) = match layer_type {
                MuseGlimmerLayerType::SlidingAttention => {
                    let cur = local_idx;
                    local_idx += 1;
                    (Some(cur), None)
                }
                MuseGlimmerLayerType::FullAttention => {
                    let cur = global_idx;
                    global_idx += 1;
                    (None, Some(cur))
                }
            };

            layers.push(DecoderLayerGpuWeights {
                layer_type,
                rope_theta: tc.layer_rope_theta[i],
                local_ordinal,
                global_ordinal,
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                q_proj,
                k_proj,
                v_proj,
                gate_proj,
                o_proj,
                mlp_gate_proj,
                mlp_up_proj,
                mlp_down_proj,
            });
        }

        let centering_warning = check_layer_norm_centering(centering, &norm_means);
        let text_weight_bytes = uploader.uploaded_bytes();
        let pread_loaded_tensors = uploader.pread_loaded_tensors();

        // Optional 50-layer ViT-G/14 vision tower with clean text-only fallback on omission/quantized weights.
        let (vision_tower, vision_fallback_warning) = if options.load_vision {
            MuseGlimmerVisionTower::try_load(&device, &config, weights)?
        } else {
            (None, None)
        };

        // Split KV: KvPagePool holds ONLY the 13 global NoPE layers (not all 52 layers!).
        let global_layers = tc.global_layer_count();
        let kv_layout = KvPoolLayout::new(
            options.kv_format,
            global_layers,
            options.page_size,
            tc.num_key_value_heads,
            tc.head_dim,
        )?;
        // Reserve capacity for max_context plus headroom for snapshots / concurrent sessions.
        let min_pages = options.max_context.div_ceil(options.page_size).max(1) + 4;
        let kv_pool = KvPagePool::new(&device, kv_layout, min_pages)?;

        let scratch = MuseGlimmerScratch::allocate(&device, &config, options.max_batch_tokens)?;

        Ok(Self {
            device,
            config,
            options,
            layer_norm_centering: centering,
            centering_warning,
            alignment_warnings: weights.alignment_warnings().to_vec(),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            vision_tower,
            vision_fallback_warning,
            kv_pool,
            ane_ffn: None,
            scratch,
            text_weight_bytes,
            pread_loaded_tensors,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub const fn config(&self) -> &MuseGlimmerConfig {
        &self.config
    }

    pub const fn options(&self) -> &MuseGlimmerRuntimeOptions {
        &self.options
    }

    pub const fn layer_norm_centering(&self) -> NormWeightCentering {
        self.layer_norm_centering
    }

    pub fn centering_warning(&self) -> Option<&str> {
        self.centering_warning.as_deref()
    }

    pub fn alignment_warnings(&self) -> &[String] {
        &self.alignment_warnings
    }

    pub fn vision_tower(&self) -> Option<&MuseGlimmerVisionTower> {
        self.vision_tower.as_ref()
    }

    pub fn vision_fallback_warning(&self) -> Option<&str> {
        self.vision_fallback_warning.as_deref()
    }

    pub fn kv_pool(&self) -> &Arc<KvPagePool> {
        &self.kv_pool
    }

    pub const fn text_weight_bytes(&self) -> usize {
        self.text_weight_bytes
    }

    pub const fn pread_loaded_tensors(&self) -> usize {
        self.pread_loaded_tensors
    }

    /// Borrow raw un-normed token embeddings and un-softcapped `lm_head` for
    /// `dflash2::MetalVocabularyRef` (`draftEmbeddingNorm = false`, `draftSoftcap = false`).
    pub fn vocab_parts(&self) -> MuseGlimmerVocabParts<'_> {
        let tc = &self.config.text_config;
        MuseGlimmerVocabParts {
            device: &self.device,
            vocab_size: tc.vocab_size,
            head_vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
            embed: self.embed_tokens.as_embed_weight(),
            head: self.lm_head.as_linear_weight(),
            linear_scratch: self.scratch.linear_scratch(),
        }
    }

    /// Allocate a fresh per-sequence split-KV session (`KvPagePool` for global
    /// NoPE layers + ring buffers sized `sliding_window + max_batch_tokens` for
    /// local SWA layers).
    pub fn new_session(&self) -> Result<MuseGlimmerSession, MuseGlimmerModelError> {
        let tc = &self.config.text_config;
        let local_layers = tc.local_layer_count();
        let ring_capacity = tc.sliding_window + self.options.max_batch_tokens;
        let ring_bytes = ring_capacity
            * tc.num_key_value_heads
            * tc.head_dim
            * self.options.swa_dtype.elem_bytes();
        let mut swa_rings = Vec::with_capacity(local_layers);
        for _ in 0..local_layers {
            swa_rings.push(SwaLayerRing {
                k_ring: self.device.buffer(ring_bytes)?,
                v_ring: self.device.buffer(ring_bytes)?,
            });
        }
        let max_pages = self
            .options
            .max_context
            .div_ceil(self.options.page_size)
            .max(1);
        let page_table_buf = self.device.buffer(max_pages * size_of::<u32>())?;
        Ok(MuseGlimmerSession {
            seq_len: 0,
            max_context: self.options.max_context,
            kv_pool: Arc::clone(&self.kv_pool),
            global_pages: Vec::new(),
            page_table_buf,
            swa_dtype: self.options.swa_dtype,
            swa_ring_capacity: ring_capacity,
            swa_kv_heads: tc.num_key_value_heads,
            swa_head_dim: tc.head_dim,
            swa_rings,
        })
    }

    /// Allocate a [`MuseGlimmerCapturePlan`] for DFlash-2 hidden-state taps.
    pub fn new_capture_plan(
        &self,
        target_layer_ids: &[usize],
        max_rows: usize,
    ) -> Result<MuseGlimmerCapturePlan, MuseGlimmerModelError> {
        MuseGlimmerCapturePlan::allocate(
            &self.device,
            target_layer_ids,
            self.config.text_config.num_hidden_layers,
            max_rows,
            self.config.text_config.hidden_size,
        )
    }

    /// Advance `session` by `token_ids` (with optional raw `vision_projection`
    /// row injection before Layer 0's single weightless FP32 token RMSNorm),
    /// returning post-multiplier + post-softcap logits according to `logit_mode`.
    pub fn forward_chunk(
        &self,
        session: &mut MuseGlimmerSession,
        token_ids: &[u32],
        vision: Option<VisionInjection<'_>>,
        logit_mode: LogitMode,
        capture: Option<&MuseGlimmerCapturePlan>,
    ) -> Result<Vec<f32>, MuseGlimmerModelError> {
        let rows = token_ids.len();
        if rows == 0 {
            return Ok(Vec::new());
        }
        if rows > self.scratch.max_rows {
            return Err(MuseGlimmerModelError::InvalidInput(format!(
                "chunk length {rows} exceeds max_batch_tokens {}",
                self.scratch.max_rows
            )));
        }
        let tc = &self.config.text_config;
        for &tok in token_ids {
            if tok as usize >= tc.vocab_size {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "token id {tok} >= vocab_size {}",
                    tc.vocab_size
                )));
            }
        }
        if let Some(vis) = vision {
            if vis.embeddings.len() != vis.token_positions.len() * tc.hidden_size {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "vision embeddings len {} != {} * {}",
                    vis.embeddings.len(),
                    vis.token_positions.len(),
                    tc.hidden_size
                )));
            }
            for &pos in vis.token_positions {
                if pos >= rows {
                    return Err(MuseGlimmerModelError::InvalidInput(format!(
                        "vision token_position {pos} >= chunk rows {rows}"
                    )));
                }
            }
        }
        if let Some(cap) = capture {
            if rows > cap.max_rows {
                return Err(MuseGlimmerModelError::InvalidInput(format!(
                    "capture plan max_rows {} < chunk rows {rows}",
                    cap.max_rows
                )));
            }
        }

        let start_pos = session.seq_len;
        session.ensure_global_pages(start_pos + rows)?;

        // Check ANE FFN co-prefill eligibility + zero-copy SWA ring retry invariant.
        let ane_candidate = self.ane_ffn.as_ref().filter(|lane| {
            lane.splits(rows)
                && swa_ring_supports_zero_copy_retry(
                    tc.sliding_window,
                    session.swa_ring_capacity,
                    start_pos,
                    rows,
                )
        });

        let result = if let Some(executor) = ane_candidate {
            // Global pages for `start_pos + rows` are already allocated and SWA ring capacity
            // satisfies `swa_ring_supports_zero_copy_retry`, so a pure-GPU retry rewrites the
            // exact `[start_pos..start_pos + rows)` range cleanly without clobbering history.
            let session_ref: &MuseGlimmerSession = session;
            run_ane_block_retryable(
                executor,
                |lane| {
                    self.run_chunk_with_ane(
                        lane,
                        session_ref,
                        start_pos,
                        token_ids,
                        vision,
                        logit_mode,
                        capture,
                    )
                },
                || Ok(()),
                || {
                    self.run_chunk_pure_gpu(
                        session_ref,
                        start_pos,
                        token_ids,
                        vision,
                        logit_mode,
                        capture,
                    )
                },
            )?
        } else {
            self.run_chunk_pure_gpu(session, start_pos, token_ids, vision, logit_mode, capture)?
        };

        session.seq_len = start_pos + rows;
        Ok(result)
    }

    /// Speculative tree verification (`1..=16` tokens with tree `depths` and
    /// `anc_masks`), returning `[tokens, vocab_size]` post-multiplier + post-softcap logits.
    pub fn forward_tree(
        &self,
        session: &mut MuseGlimmerSession,
        token_ids: &[u32],
        depths: &[u32],
        anc_masks: &[u32],
        capture: Option<&MuseGlimmerCapturePlan>,
    ) -> Result<Vec<f32>, MuseGlimmerModelError> {
        let rows = token_ids.len();
        if rows == 0 || rows > 16 || depths.len() != rows || anc_masks.len() != rows {
            return Err(MuseGlimmerModelError::InvalidInput(
                "forward_tree requires 1..=16 tokens with matching depths and anc_masks".into(),
            ));
        }
        let tc = &self.config.text_config;
        let start_pos = session.seq_len;
        session.ensure_global_pages(start_pos + rows)?;

        let tok_bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.scratch.tokens.clone().write_range(0, &tok_bytes)?;
        let depths_bytes: Vec<u8> = depths.iter().flat_map(|d| d.to_le_bytes()).collect();
        let depths_buf = self.device.buffer_from_bytes(&depths_bytes)?;

        let enc = self.device.encode()?;
        self.encode_input_embed_and_norm(&enc, rows, None)?;
        for (i, layer) in self.layers.iter().enumerate() {
            self.encode_layer_attn_tree(
                &enc,
                layer,
                session,
                start_pos,
                rows,
                &depths_buf,
                depths,
                anc_masks,
            )?;
            self.encode_layer_mlp_pure_gpu(&enc, i, layer, rows, capture)?;
        }
        let out_rows = self.encode_final_logits(&enc, rows, LogitMode::AllTokens)?;
        enc.finish()?;

        session.seq_len = start_pos + rows;
        let bytes = self
            .scratch
            .logits_out
            .read_range(0, out_rows * tc.vocab_size * size_of::<f32>())?;
        Ok(bytes_to_f32_vec(&bytes))
    }

    /// Teacher-forced negative log-likelihood and perplexity over `token_ids`,
    /// chunked at `chunk_size` (`<= max_batch_tokens`) for `genie eval-ppl`.
    pub fn eval_nll(
        &self,
        token_ids: &[u32],
        chunk_size: usize,
    ) -> Result<PerplexityReport, MuseGlimmerModelError> {
        if token_ids.len() < 2 {
            return Err(MuseGlimmerModelError::InvalidInput(
                "eval_nll requires at least 2 tokens".into(),
            ));
        }
        let step = chunk_size.clamp(1, self.scratch.max_rows);
        let tc = &self.config.text_config;
        let vocab = tc.vocab_size;
        let mut session = self.new_session()?;

        // Feed tokens[0..N-1] in chunks and score next-token targets tokens[1..N].
        let input_len = token_ids.len() - 1;
        let mut total_nll = 0.0f64;
        let mut scored = 0usize;
        let mut cursor = 0usize;
        while cursor < input_len {
            let end = (cursor + step).min(input_len);
            let logits = self.forward_chunk(
                &mut session,
                &token_ids[cursor..end],
                None,
                LogitMode::AllTokens,
                None,
            )?;
            for (local_row, pos) in (cursor..end).enumerate() {
                let target = token_ids[pos + 1] as usize;
                let row = &logits[local_row * vocab..(local_row + 1) * vocab];
                let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum_exp: f64 = row.iter().map(|&v| (f64::from(v) - max_l).exp()).sum();
                let log_prob = f64::from(row[target]) - (max_l + sum_exp.ln());
                total_nll += -log_prob;
                scored += 1;
            }
            cursor = end;
        }
        let mean_nll = total_nll / (scored as f64);
        Ok(PerplexityReport {
            total_nll,
            token_count: scored,
            mean_nll,
            perplexity: mean_nll.exp(),
        })
    }

    /// Convenience alias returning perplexity directly.
    pub fn eval_ppl(
        &self,
        token_ids: &[u32],
        chunk_size: usize,
    ) -> Result<PerplexityReport, MuseGlimmerModelError> {
        self.eval_nll(token_ids, chunk_size)
    }

    // -----------------------------------------------------------------------
    // Internal encoder steps
    // -----------------------------------------------------------------------

    fn run_chunk_pure_gpu(
        &self,
        session: &MuseGlimmerSession,
        start_pos: usize,
        token_ids: &[u32],
        vision: Option<VisionInjection<'_>>,
        logit_mode: LogitMode,
        capture: Option<&MuseGlimmerCapturePlan>,
    ) -> Result<Vec<f32>, MuseGlimmerModelError> {
        let rows = token_ids.len();
        let tc = &self.config.text_config;
        let tok_bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.scratch.tokens.clone().write_range(0, &tok_bytes)?;

        // If vision embeddings are provided, gather raw text embeddings first, scatter vision rows,
        // then apply the single weightless FP32 token RMSNorm ONCE over all rows before Layer 0!
        let enc = if let Some(vis) = vision {
            let prep = self.device.encode()?;
            encode_embed_gather(
                &prep,
                rows,
                tc.vocab_size,
                tc.hidden_size,
                self.embed_tokens.as_embed_weight(),
                &self.scratch.tokens,
                &self.scratch.residual_x,
            )?;
            prep.finish()?;

            let row_bytes = tc.hidden_size * size_of::<f32>();
            let mut host_x = self.scratch.residual_x.read_range(0, rows * row_bytes)?;
            for (v_idx, &row_pos) in vis.token_positions.iter().enumerate() {
                let src = &vis.embeddings[v_idx * tc.hidden_size..(v_idx + 1) * tc.hidden_size];
                let dst_off = row_pos * row_bytes;
                host_x[dst_off..dst_off + row_bytes].copy_from_slice(&f32_slice_to_bytes(src));
            }
            self.scratch.residual_x.clone().write_range(0, &host_x)?;

            let enc = self.device.encode()?;
            // Single weightless FP32 token RMSNorm over BOTH text and injected vision rows!
            encode_rmsnorm_unit_f32(
                &enc,
                &self.scratch.residual_x,
                &self.scratch.residual_x,
                tc.hidden_size,
                rows,
                tc.rms_norm_eps,
                1.0,
            )?;
            encode_rmsnorm(
                &enc,
                &self.scratch.residual_x,
                &self.layers[0].input_layernorm,
                &self.scratch.normed,
                tc.hidden_size,
                rows,
                tc.rms_norm_eps,
            )?;
            enc
        } else {
            let enc = self.device.encode()?;
            self.encode_input_embed_and_norm(&enc, rows, None)?;
            enc
        };

        for (i, layer) in self.layers.iter().enumerate() {
            self.encode_layer_attn(&enc, layer, session, start_pos, rows)?;
            self.encode_layer_mlp_pure_gpu(&enc, i, layer, rows, capture)?;
        }

        let out_rows = self.encode_final_logits(&enc, rows, logit_mode)?;
        enc.finish()?;

        if out_rows == 0 {
            return Ok(Vec::new());
        }
        let bytes = self
            .scratch
            .logits_out
            .read_range(0, out_rows * tc.vocab_size * size_of::<f32>())?;
        Ok(bytes_to_f32_vec(&bytes))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk_with_ane(
        &self,
        lane: &SharedExecutor,
        session: &MuseGlimmerSession,
        start_pos: usize,
        token_ids: &[u32],
        vision: Option<VisionInjection<'_>>,
        logit_mode: LogitMode,
        capture: Option<&MuseGlimmerCapturePlan>,
    ) -> Result<Vec<f32>, AneFfnError> {
        let rows = token_ids.len();
        let tc = &self.config.text_config;
        let tok_bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.scratch
            .tokens
            .clone()
            .write_range(0, &tok_bytes)
            .map_err(|e| AneFfnError::new(e.to_string()))?;

        lane.begin_block()?;

        let enc = if let Some(vis) = vision {
            let prep = self
                .device
                .encode()
                .map_err(|e| AneFfnError::new(e.to_string()))?;
            encode_embed_gather(
                &prep,
                rows,
                tc.vocab_size,
                tc.hidden_size,
                self.embed_tokens.as_embed_weight(),
                &self.scratch.tokens,
                &self.scratch.residual_x,
            )
            .map_err(|e| AneFfnError::new(e.to_string()))?;
            prep.finish().map_err(|e| AneFfnError::new(e.to_string()))?;

            let row_bytes = tc.hidden_size * size_of::<f32>();
            let mut host_x = self
                .scratch
                .residual_x
                .read_range(0, rows * row_bytes)
                .map_err(|e| AneFfnError::new(e.to_string()))?;
            for (v_idx, &row_pos) in vis.token_positions.iter().enumerate() {
                let src = &vis.embeddings[v_idx * tc.hidden_size..(v_idx + 1) * tc.hidden_size];
                let dst_off = row_pos * row_bytes;
                host_x[dst_off..dst_off + row_bytes].copy_from_slice(&f32_slice_to_bytes(src));
            }
            self.scratch
                .residual_x
                .clone()
                .write_range(0, &host_x)
                .map_err(|e| AneFfnError::new(e.to_string()))?;

            let enc = self
                .device
                .encode()
                .map_err(|e| AneFfnError::new(e.to_string()))?;
            encode_rmsnorm_unit_f32(
                &enc,
                &self.scratch.residual_x,
                &self.scratch.residual_x,
                tc.hidden_size,
                rows,
                tc.rms_norm_eps,
                1.0,
            )
            .map_err(|e| AneFfnError::new(e.to_string()))?;
            encode_rmsnorm(
                &enc,
                &self.scratch.residual_x,
                &self.layers[0].input_layernorm,
                &self.scratch.normed,
                tc.hidden_size,
                rows,
                tc.rms_norm_eps,
            )
            .map_err(|e| AneFfnError::new(e.to_string()))?;
            enc
        } else {
            let enc = self
                .device
                .encode()
                .map_err(|e| AneFfnError::new(e.to_string()))?;
            self.encode_input_embed_and_norm(&enc, rows, None)
                .map_err(|e| AneFfnError::new(e.to_string()))?;
            enc
        };

        let gpu_channels = lane.gpu_channels();
        let linear_scratch = self.scratch.linear_scratch();

        for (i, layer) in self.layers.iter().enumerate() {
            self.encode_layer_attn(&enc, layer, session, start_pos, rows)
                .map_err(|e| AneFfnError::new(e.to_string()))?;

            if lane.supports_layer(i) {
                if let Some(down_q4) = layer.mlp_down_proj.as_ane_q4_triple() {
                    lane.encode_input(&enc, i, &self.scratch.normed, rows)?;
                    if gpu_channels > 0 {
                        let gate_params = LinearParams::f32_out(rows, gpu_channels, tc.hidden_size);
                        encode_linear(
                            &enc,
                            gate_params,
                            &self.scratch.normed,
                            layer.mlp_gate_proj.as_linear_weight(),
                            &self.scratch.mlp_gate,
                            linear_scratch,
                        )
                        .map_err(|e| AneFfnError::new(e.to_string()))?;
                        encode_linear(
                            &enc,
                            gate_params,
                            &self.scratch.normed,
                            layer.mlp_up_proj.as_linear_weight(),
                            &self.scratch.mlp_up,
                            linear_scratch,
                        )
                        .map_err(|e| AneFfnError::new(e.to_string()))?;
                        encode_swiglu(
                            &enc,
                            &self.scratch.mlp_gate,
                            &self.scratch.mlp_up,
                            &self.scratch.mlp_gate,
                            rows,
                            gpu_channels,
                        )
                        .map_err(|e| AneFfnError::new(e.to_string()))?;
                        encode_down_gpu(
                            &enc,
                            &self.scratch.mlp_gate,
                            &down_q4.packed,
                            &down_q4.scales,
                            &down_q4.biases,
                            &self.scratch.sub_out,
                            &DownParams {
                                tokens: rows as u32,
                                rows_out: tc.hidden_size as u32,
                                cols: gpu_channels as u32,
                                col_offset: 0,
                                words_per_row: (down_q4.input / 8) as u32,
                                groups_per_row: (down_q4.input / 64) as u32,
                                x_stride: gpu_channels as u32,
                                out_stride: tc.hidden_size as u32,
                            },
                        )
                        .map_err(|e| AneFfnError::new(e.to_string()))?;
                    } else {
                        // Zero `sub_out` so `encode_join` accumulates into a clean disjoint FFN buffer.
                        let zeros = vec![0u8; rows * tc.hidden_size * size_of::<f32>()];
                        self.scratch
                            .sub_out
                            .clone()
                            .write_range(0, &zeros)
                            .map_err(|e| AneFfnError::new(e.to_string()))?;
                    }
                    lane.encode_stage(&enc, i + 1)?;
                    let epilogue = if let Some(next_layer) = self.layers.get(i + 1) {
                        AneFfnEpilogue::PostNormResidualAddPrenorm {
                            ffn_out: &self.scratch.sub_out,
                            post_ffn_weight: &layer.post_feedforward_layernorm,
                            post_ffn_eps: tc.post_norm_eps,
                            next_input_weight: &next_layer.input_layernorm,
                            next_input_eps: tc.rms_norm_eps,
                            next_norm_out: &self.scratch.normed,
                        }
                    } else {
                        AneFfnEpilogue::PostNormResidualAdd {
                            ffn_out: &self.scratch.sub_out,
                            post_ffn_weight: &layer.post_feedforward_layernorm,
                            post_ffn_eps: tc.post_norm_eps,
                        }
                    };
                    encode_ane_ffn_join_epilogue(
                        lane.as_ref(),
                        &enc,
                        &self.scratch.residual_x,
                        tc.hidden_size,
                        rows,
                        epilogue,
                    )?;
                    self.encode_capture_if_requested(&enc, i, rows, capture)
                        .map_err(|e| AneFfnError::new(e.to_string()))?;
                    continue;
                }
            }
            self.encode_layer_mlp_pure_gpu(&enc, i, layer, rows, capture)
                .map_err(|e| AneFfnError::new(e.to_string()))?;
        }

        let out_rows = self
            .encode_final_logits(&enc, rows, logit_mode)
            .map_err(|e| AneFfnError::new(e.to_string()))?;
        let deferred = enc
            .finish_deferred()
            .map_err(|e| AneFfnError::new(e.to_string()))?;
        lane.enqueue()?;
        deferred
            .wait()
            .map_err(|e| AneFfnError::new(e.to_string()))?;
        lane.finish()?;

        if out_rows == 0 {
            return Ok(Vec::new());
        }
        let bytes = self
            .scratch
            .logits_out
            .read_range(0, out_rows * tc.vocab_size * size_of::<f32>())
            .map_err(|e| AneFfnError::new(e.to_string()))?;
        Ok(bytes_to_f32_vec(&bytes))
    }

    fn encode_input_embed_and_norm(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        _unused: Option<()>,
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        encode_embed_gather(
            enc,
            rows,
            tc.vocab_size,
            tc.hidden_size,
            self.embed_tokens.as_embed_weight(),
            &self.scratch.tokens,
            &self.scratch.residual_x,
        )?;
        // Weightless FP32 input token RMSNorm before Layer 0 (`eps = 1e-5`, `scale = 1.0`).
        encode_rmsnorm_unit_f32(
            enc,
            &self.scratch.residual_x,
            &self.scratch.residual_x,
            tc.hidden_size,
            rows,
            tc.rms_norm_eps,
            1.0,
        )?;
        // Layer 0 input_layernorm (`eps = 1e-5`).
        encode_rmsnorm(
            enc,
            &self.scratch.residual_x,
            &self.layers[0].input_layernorm,
            &self.scratch.normed,
            tc.hidden_size,
            rows,
            tc.rms_norm_eps,
        )
    }

    fn encode_layer_attn(
        &self,
        enc: &Encoder<'_>,
        layer: &DecoderLayerGpuWeights,
        session: &MuseGlimmerSession,
        start_pos: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        let ls = self.scratch.linear_scratch();

        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.q_dim(), tc.hidden_size),
            &self.scratch.normed,
            layer.q_proj.as_linear_weight(),
            &self.scratch.q,
            ls,
        )?;
        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.kv_dim(), tc.hidden_size),
            &self.scratch.normed,
            layer.k_proj.as_linear_weight(),
            &self.scratch.k,
            ls,
        )?;
        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.kv_dim(), tc.hidden_size),
            &self.scratch.normed,
            layer.v_proj.as_linear_weight(),
            &self.scratch.v,
            ls,
        )?;
        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.q_dim(), tc.hidden_size),
            &self.scratch.normed,
            layer.gate_proj.as_linear_weight(),
            &self.scratch.gate,
            ls,
        )?;

        let rotary_dim = match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => tc.head_dim,
            MuseGlimmerLayerType::FullAttention => 0,
        };

        // Q weightless per-head FP32 RMSNorm + Q-only `qk_scale_factor = 3.87` + NeoX RoPE / NoPE.
        encode_qk_rmsnorm_unit_scale_rope_f32(
            enc,
            &self.scratch.q,
            None,
            tc.num_attention_heads,
            tc.head_dim,
            rotary_dim,
            rows,
            tc.q_dim(),
            start_pos,
            tc.rms_norm_eps,
            tc.qk_scale_factor,
            layer.rope_theta,
            self.options.round_qk_bf16,
        )?;

        match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => {
                let local_ord = layer
                    .local_ordinal
                    .expect("sliding layer has local ordinal");
                let ring = &session.swa_rings[local_ord];
                // K uses `scale = 1.0` (qk_scale_factor applies to Q only!).
                encode_kv_rmsnorm_unit_scale_rope_ring(
                    enc,
                    &self.scratch.k,
                    &self.scratch.v,
                    &ring.k_ring,
                    &ring.v_ring,
                    None,
                    SwaRingKvPrepArgs {
                        dtype: session.swa_dtype,
                        num_kv_heads: tc.num_key_value_heads,
                        head_dim: tc.head_dim,
                        rotary_dim,
                        tokens: rows,
                        k_src_row_stride: tc.kv_dim(),
                        v_src_row_stride: tc.kv_dim(),
                        start_pos,
                        ring_capacity: session.swa_ring_capacity,
                        eps: tc.rms_norm_eps,
                        k_scale: 1.0,
                        rope_theta: layer.rope_theta,
                        round_bf16: self.options.round_qk_bf16,
                    },
                )?;
                let attn_args = SwaRingAttnArgs {
                    dtype: session.swa_dtype,
                    num_q_heads: tc.num_attention_heads,
                    num_kv_heads: tc.num_key_value_heads,
                    head_dim: tc.head_dim,
                    tokens: rows,
                    start_pos,
                    window_size: tc.sliding_window,
                    ring_capacity: session.swa_ring_capacity,
                    q_row_stride: tc.q_dim(),
                    gate_row_stride: tc.q_dim(),
                    out_row_stride: tc.q_dim(),
                    scale: tc.attn_scale(),
                };
                if rows > 1
                    && tc.head_dim == 128
                    && session.swa_dtype == SwaRingDtype::Bf16
                    && enc.supports_swa_attn_tensor()
                {
                    encode_swa_ring_attn_tensor_hd128_bf16(
                        enc,
                        &self.scratch.q,
                        &ring.k_ring,
                        &ring.v_ring,
                        Some(&self.scratch.gate),
                        &self.scratch.attn_out,
                        attn_args,
                    )?;
                } else if rows > 1 && tc.head_dim == 128 {
                    encode_swa_ring_attn_prefill_mma_hd128(
                        enc,
                        &self.scratch.q,
                        &ring.k_ring,
                        &ring.v_ring,
                        Some(&self.scratch.gate),
                        &self.scratch.attn_out,
                        attn_args,
                    )?;
                } else {
                    encode_swa_ring_attn(
                        enc,
                        &self.scratch.q,
                        &ring.k_ring,
                        &ring.v_ring,
                        Some(&self.scratch.gate),
                        &self.scratch.attn_out,
                        attn_args,
                    )?;
                }
            }
            MuseGlimmerLayerType::FullAttention => {
                let global_ord = layer.global_ordinal.expect("full layer has global ordinal");
                let layout = self.kv_pool.layout();
                // K uses `scale = 1.0`, `rotary_dim = 0` (NoPE) directly into KvPagePool.
                encode_k_rmsnorm_unit_scale_rope_paged(
                    enc,
                    layout,
                    &self.scratch.k,
                    self.kv_pool.buffer(),
                    &session.page_table_buf,
                    None,
                    PagedKUnitNormArgs {
                        attn_layer: global_ord,
                        num_kv_heads: tc.num_key_value_heads,
                        head_dim: tc.head_dim,
                        rotary_dim: 0,
                        tokens: rows,
                        src_row_stride: tc.kv_dim(),
                        start_pos,
                        eps: tc.rms_norm_eps,
                        scale: 1.0,
                        rope_theta: 0.0,
                        round_bf16: self.options.round_qk_bf16,
                    },
                )?;
                encode_cache_write_v_paged(
                    enc,
                    layout,
                    global_ord,
                    &self.scratch.v,
                    0,
                    self.kv_pool.buffer(),
                    &session.page_table_buf,
                    rows,
                    start_pos,
                )?;

                let kv_len = start_pos + rows;
                if rows == 1 && kv_len >= 512 && tc.head_dim.is_multiple_of(128) {
                    let splits = (kv_len / 256).clamp(2, 16);
                    let chunk = kv_len.div_ceil(splits);
                    let split_shape = AttentionSplitShape {
                        tokens: rows,
                        qheads: tc.num_attention_heads,
                        head_dim: tc.head_dim,
                        kv_heads: tc.num_key_value_heads,
                        offset: start_pos,
                        capacity: session.max_context,
                        scale: tc.attn_scale(),
                        splits,
                        chunk,
                    };
                    encode_attention_split_online_paged(
                        enc,
                        layout,
                        global_ord,
                        split_shape,
                        &self.scratch.q,
                        self.kv_pool.buffer(),
                        &session.page_table_buf,
                        &self.scratch.split_partial,
                        &self.scratch.split_meta,
                    )?;
                    encode_attention_combine(
                        enc,
                        split_shape,
                        &self.scratch.split_partial,
                        &self.scratch.split_meta,
                        &self.scratch.attn_out,
                    )?;
                } else {
                    let shape = AttentionShape {
                        tokens: rows,
                        qheads: tc.num_attention_heads,
                        head_dim: tc.head_dim,
                        kv_heads: tc.num_key_value_heads,
                        offset: start_pos,
                        capacity: session.max_context,
                        scale: tc.attn_scale(),
                    };
                    encode_attention_paged(
                        enc,
                        layout,
                        global_ord,
                        shape,
                        &self.scratch.q,
                        self.kv_pool.buffer(),
                        &session.page_table_buf,
                        &self.scratch.attn_out,
                    )?;
                }

                // Gated attention output: `attn_out = attn_out * sigmoid(gate)`.
                enc.bind(0, &self.scratch.attn_out);
                enc.bind(1, &self.scratch.gate);
                enc.bind(2, &self.scratch.attn_out);
                enc.dispatch(MUL_SIGMOID_KERNEL, rows * tc.q_dim(), 1, 1)?;
            }
        }

        // `o_proj` -> disjoint `sub_out`, then fused `post_attention_layernorm (1e-8) + residual + pre_feedforward_layernorm (1e-5)`.
        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.hidden_size, tc.q_dim()),
            &self.scratch.attn_out,
            layer.o_proj.as_linear_weight(),
            &self.scratch.sub_out,
            ls,
        )?;
        encode_rmsnorm_post_add_prenorm_f32(
            enc,
            &self.scratch.residual_x,
            &self.scratch.sub_out,
            &layer.post_attention_layernorm,
            &layer.pre_feedforward_layernorm,
            &self.scratch.normed,
            tc.hidden_size,
            rows,
            tc.post_norm_eps,
            tc.rms_norm_eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer_attn_tree(
        &self,
        enc: &Encoder<'_>,
        layer: &DecoderLayerGpuWeights,
        session: &MuseGlimmerSession,
        start_pos: usize,
        rows: usize,
        depths_buf: &Buffer,
        depths: &[u32],
        anc_masks: &[u32],
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        let ls = self.scratch.linear_scratch();

        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.q_dim(), tc.hidden_size),
            &self.scratch.normed,
            layer.q_proj.as_linear_weight(),
            &self.scratch.q,
            ls,
        )?;
        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.kv_dim(), tc.hidden_size),
            &self.scratch.normed,
            layer.k_proj.as_linear_weight(),
            &self.scratch.k,
            ls,
        )?;
        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.kv_dim(), tc.hidden_size),
            &self.scratch.normed,
            layer.v_proj.as_linear_weight(),
            &self.scratch.v,
            ls,
        )?;
        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.q_dim(), tc.hidden_size),
            &self.scratch.normed,
            layer.gate_proj.as_linear_weight(),
            &self.scratch.gate,
            ls,
        )?;

        let rotary_dim = match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => tc.head_dim,
            MuseGlimmerLayerType::FullAttention => 0,
        };

        encode_qk_rmsnorm_unit_scale_rope_f32(
            enc,
            &self.scratch.q,
            Some(depths_buf),
            tc.num_attention_heads,
            tc.head_dim,
            rotary_dim,
            rows,
            tc.q_dim(),
            start_pos,
            tc.rms_norm_eps,
            tc.qk_scale_factor,
            layer.rope_theta,
            self.options.round_qk_bf16,
        )?;

        match layer.layer_type {
            MuseGlimmerLayerType::SlidingAttention => {
                let local_ord = layer
                    .local_ordinal
                    .expect("sliding layer has local ordinal");
                let ring = &session.swa_rings[local_ord];
                encode_kv_rmsnorm_unit_scale_rope_ring(
                    enc,
                    &self.scratch.k,
                    &self.scratch.v,
                    &ring.k_ring,
                    &ring.v_ring,
                    Some(depths_buf),
                    SwaRingKvPrepArgs {
                        dtype: session.swa_dtype,
                        num_kv_heads: tc.num_key_value_heads,
                        head_dim: tc.head_dim,
                        rotary_dim,
                        tokens: rows,
                        k_src_row_stride: tc.kv_dim(),
                        v_src_row_stride: tc.kv_dim(),
                        start_pos,
                        ring_capacity: session.swa_ring_capacity,
                        eps: tc.rms_norm_eps,
                        k_scale: 1.0,
                        rope_theta: layer.rope_theta,
                        round_bf16: self.options.round_qk_bf16,
                    },
                )?;
                let tree_args = SwaRingTreeAttnArgs {
                    dtype: session.swa_dtype,
                    num_q_heads: tc.num_attention_heads,
                    num_kv_heads: tc.num_key_value_heads,
                    head_dim: tc.head_dim,
                    tokens: rows,
                    start_pos,
                    window_size: tc.sliding_window,
                    ring_capacity: session.swa_ring_capacity,
                    q_row_stride: tc.q_dim(),
                    gate_row_stride: tc.q_dim(),
                    out_row_stride: tc.q_dim(),
                    scale: tc.attn_scale(),
                    depths,
                    anc_masks,
                };
                if tc.head_dim == 128
                    && session.swa_dtype == SwaRingDtype::Bf16
                    && enc.supports_swa_attn_tensor()
                {
                    encode_swa_ring_attn_tree_tensor_hd128_bf16(
                        enc,
                        &self.scratch.q,
                        &ring.k_ring,
                        &ring.v_ring,
                        Some(&self.scratch.gate),
                        &self.scratch.attn_out,
                        tree_args,
                    )?;
                } else {
                    encode_swa_ring_attn_tree(
                        enc,
                        &self.scratch.q,
                        &ring.k_ring,
                        &ring.v_ring,
                        Some(&self.scratch.gate),
                        &self.scratch.attn_out,
                        tree_args,
                    )?;
                }
            }
            MuseGlimmerLayerType::FullAttention => {
                let global_ord = layer.global_ordinal.expect("full layer has global ordinal");
                let layout = self.kv_pool.layout();
                encode_k_rmsnorm_unit_scale_rope_paged(
                    enc,
                    layout,
                    &self.scratch.k,
                    self.kv_pool.buffer(),
                    &session.page_table_buf,
                    Some(depths_buf),
                    PagedKUnitNormArgs {
                        attn_layer: global_ord,
                        num_kv_heads: tc.num_key_value_heads,
                        head_dim: tc.head_dim,
                        rotary_dim: 0,
                        tokens: rows,
                        src_row_stride: tc.kv_dim(),
                        start_pos,
                        eps: tc.rms_norm_eps,
                        scale: 1.0,
                        rope_theta: 0.0,
                        round_bf16: self.options.round_qk_bf16,
                    },
                )?;
                encode_cache_write_v_paged(
                    enc,
                    layout,
                    global_ord,
                    &self.scratch.v,
                    0,
                    self.kv_pool.buffer(),
                    &session.page_table_buf,
                    rows,
                    start_pos,
                )?;
                // Note: linear-chain speculative drafts (`anc_masks[i] == (1 << (i+1)) - 1`) match causal paged attention directly.
                let shape = AttentionShape {
                    tokens: rows,
                    qheads: tc.num_attention_heads,
                    head_dim: tc.head_dim,
                    kv_heads: tc.num_key_value_heads,
                    offset: start_pos,
                    capacity: session.max_context,
                    scale: tc.attn_scale(),
                };
                encode_attention_paged(
                    enc,
                    layout,
                    global_ord,
                    shape,
                    &self.scratch.q,
                    self.kv_pool.buffer(),
                    &session.page_table_buf,
                    &self.scratch.attn_out,
                )?;
                enc.bind(0, &self.scratch.attn_out);
                enc.bind(1, &self.scratch.gate);
                enc.bind(2, &self.scratch.attn_out);
                enc.dispatch(MUL_SIGMOID_KERNEL, rows * tc.q_dim(), 1, 1)?;
            }
        }

        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.hidden_size, tc.q_dim()),
            &self.scratch.attn_out,
            layer.o_proj.as_linear_weight(),
            &self.scratch.sub_out,
            ls,
        )?;
        encode_rmsnorm_post_add_prenorm_f32(
            enc,
            &self.scratch.residual_x,
            &self.scratch.sub_out,
            &layer.post_attention_layernorm,
            &layer.pre_feedforward_layernorm,
            &self.scratch.normed,
            tc.hidden_size,
            rows,
            tc.post_norm_eps,
            tc.rms_norm_eps,
        )
    }

    fn encode_layer_mlp_pure_gpu(
        &self,
        enc: &Encoder<'_>,
        layer_idx: usize,
        layer: &DecoderLayerGpuWeights,
        rows: usize,
        capture: Option<&MuseGlimmerCapturePlan>,
    ) -> Result<(), GpuError> {
        let tc = &self.config.text_config;
        let ls = self.scratch.linear_scratch();

        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.intermediate_size, tc.hidden_size),
            &self.scratch.normed,
            layer.mlp_gate_proj.as_linear_weight(),
            &self.scratch.mlp_gate,
            ls,
        )?;
        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.intermediate_size, tc.hidden_size),
            &self.scratch.normed,
            layer.mlp_up_proj.as_linear_weight(),
            &self.scratch.mlp_up,
            ls,
        )?;
        encode_swiglu(
            enc,
            &self.scratch.mlp_gate,
            &self.scratch.mlp_up,
            &self.scratch.mlp_gate,
            rows,
            tc.intermediate_size,
        )
        .map_err(|e| GpuError::Encode(e.to_string()))?;
        encode_linear(
            enc,
            LinearParams::f32_out(rows, tc.hidden_size, tc.intermediate_size),
            &self.scratch.mlp_gate,
            layer.mlp_down_proj.as_linear_weight(),
            &self.scratch.sub_out,
            ls,
        )?;

        if let Some(next_layer) = self.layers.get(layer_idx + 1) {
            encode_rmsnorm_post_add_prenorm_f32(
                enc,
                &self.scratch.residual_x,
                &self.scratch.sub_out,
                &layer.post_feedforward_layernorm,
                &next_layer.input_layernorm,
                &self.scratch.normed,
                tc.hidden_size,
                rows,
                tc.post_norm_eps,
                tc.rms_norm_eps,
            )?;
        } else {
            encode_rmsnorm_post_add_f32(
                enc,
                &self.scratch.residual_x,
                &self.scratch.sub_out,
                &layer.post_feedforward_layernorm,
                tc.hidden_size,
                rows,
                tc.post_norm_eps,
            )?;
        }

        self.encode_capture_if_requested(enc, layer_idx, rows, capture)
    }

    fn encode_capture_if_requested(
        &self,
        enc: &Encoder<'_>,
        layer_idx: usize,
        rows: usize,
        capture: Option<&MuseGlimmerCapturePlan>,
    ) -> Result<(), GpuError> {
        let Some(cap) = capture else {
            return Ok(());
        };
        let Some(slot_idx) = cap.slot_index(layer_idx) else {
            return Ok(());
        };
        let elems = rows * cap.hidden_size;
        let shape = StateCodecShape::packed_bf16(1, elems)?;
        // Round post-layer residual hidden state to IEEE BF16 RNE as stored, writing back to FP32 slot.
        encode_state_codec_f32_to_bf16(
            enc,
            shape,
            &self.scratch.residual_x,
            0,
            &cap.bf16_staging,
            0,
        )?;
        encode_state_codec_bf16_to_f32(enc, shape, &cap.bf16_staging, 0, &cap.slots[slot_idx], 0)
    }

    fn encode_final_logits(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        logit_mode: LogitMode,
    ) -> Result<usize, GpuError> {
        let tc = &self.config.text_config;
        let (norm_src, out_rows) = match logit_mode {
            LogitMode::None => return Ok(0),
            LogitMode::AllTokens => (self.scratch.residual_x.clone(), rows),
            LogitMode::LastToken => {
                let row_bytes = tc.hidden_size * size_of::<f32>();
                let last_offset = (rows - 1) * row_bytes;
                let view =
                    self.device
                        .buffer_view(&self.scratch.residual_x, last_offset, row_bytes)?;
                (view, 1)
            }
        };

        // Final norm is ALWAYS unshifted (`model.language_model.norm.weight`, `eps = 1e-5`).
        encode_rmsnorm(
            enc,
            &norm_src,
            &self.final_norm,
            &self.scratch.normed,
            tc.hidden_size,
            out_rows,
            tc.rms_norm_eps,
        )?;
        encode_linear(
            enc,
            LinearParams::f32_out(out_rows, tc.vocab_size, tc.hidden_size),
            &self.scratch.normed,
            self.lm_head.as_linear_weight(),
            &self.scratch.logits_raw,
            self.scratch.linear_scratch(),
        )?;
        encode_logit_scale_softcap_f32(
            enc,
            &self.scratch.logits_raw,
            &self.scratch.logits_out,
            out_rows * tc.vocab_size,
            tc.output_multiplier,
            tc.final_logit_softcapping,
        )?;
        Ok(out_rows)
    }
}

impl AneFfnHost for MuseGlimmerModel {
    fn device(&self) -> &Device {
        &self.device
    }

    fn activation_format(&self) -> ActivationFormat {
        ActivationFormat::Fp32
    }

    fn ffn_dimensions(&self) -> (usize, usize) {
        (
            self.config.text_config.hidden_size,
            self.config.text_config.intermediate_size,
        )
    }

    fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn ane_ffn_layer_weights(&self) -> Vec<Option<AneFfnLayerWeights>> {
        self.layers
            .iter()
            .map(|layer| {
                Some(AneFfnLayerWeights {
                    gate: layer.mlp_gate_proj.as_ane_q4_triple()?,
                    up: layer.mlp_up_proj.as_ane_q4_triple()?,
                    down: layer.mlp_down_proj.as_ane_q4_triple()?,
                })
            })
            .collect()
    }

    fn prefill_block_rows_limit(&self) -> usize {
        self.options.max_batch_tokens
    }

    fn install_ane_ffn(&mut self, executor: SharedExecutor) {
        self.ane_ffn = Some(executor);
    }
}

// ---------------------------------------------------------------------------
// Independent FP64 CPU Reference Oracle & Negative-Control Harness
// ---------------------------------------------------------------------------

/// Optional deliberate fault injection for negative-control parity verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OracleFaultMode {
    /// Exact upstream `modeling_muse_glimmer.py` math.
    #[default]
    Exact,
    /// Negative control: omit `output_multiplier` before softcap.
    DropOutputMultiplier,
    /// Negative control: omit `final_logit_softcapping`.
    DropSoftcap,
    /// Negative control: apply softcap BEFORE `output_multiplier` (swapped order).
    SwapMultiplierSoftcap,
    /// Negative control: erroneously add `+1.0` to final `model.language_model.norm.weight`.
    ShiftFinalNorm,
    /// Negative control: erroneously multiply K by `qk_scale_factor` too.
    ScaleKeyWithQkFactor,
}

/// Numerical parity summary comparing two full-vocabulary logit distributions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitComparison {
    pub max_abs_diff: f64,
    pub kl_divergence: f64,
    pub ref_argmax: usize,
    pub cand_argmax: usize,
    pub greedy_match: bool,
}

/// Compare candidate logits against reference logits (full-vocab `max-abs`,
/// `D_KL(p_ref || p_cand)` in FP64, and greedy argmax match).
pub fn compare_logits(reference: &[f32], candidate: &[f32]) -> LogitComparison {
    assert_eq!(reference.len(), candidate.len(), "logit length mismatch");
    let mut max_abs_diff = 0.0f64;
    let mut ref_argmax = 0usize;
    let mut cand_argmax = 0usize;
    let mut ref_max = f64::NEG_INFINITY;
    let mut cand_max = f64::NEG_INFINITY;
    for (i, (&r, &c)) in reference.iter().zip(candidate.iter()).enumerate() {
        let rf = f64::from(r);
        let cf = f64::from(c);
        let d = (rf - cf).abs();
        if d > max_abs_diff {
            max_abs_diff = d;
        }
        if rf > ref_max {
            ref_max = rf;
            ref_argmax = i;
        }
        if cf > cand_max {
            cand_max = cf;
            cand_argmax = i;
        }
    }
    let ref_z: f64 = reference
        .iter()
        .map(|&r| (f64::from(r) - ref_max).exp())
        .sum();
    let cand_z: f64 = candidate
        .iter()
        .map(|&c| (f64::from(c) - cand_max).exp())
        .sum();
    let log_ref_z = ref_max + ref_z.ln();
    let log_cand_z = cand_max + cand_z.ln();
    let mut kl = 0.0f64;
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        let log_p = f64::from(r) - log_ref_z;
        let log_q = f64::from(c) - log_cand_z;
        let p = log_p.exp();
        if p > 0.0 {
            kl += p * (log_p - log_q);
        }
    }
    LogitComparison {
        max_abs_diff,
        kl_divergence: kl.max(0.0),
        ref_argmax,
        cand_argmax,
        greedy_match: ref_argmax == cand_argmax,
    }
}

struct CpuLayerWeights {
    layer_type: MuseGlimmerLayerType,
    rope_theta: f64,
    input_ln: Vec<f64>,
    post_attn_ln: Vec<f64>,
    pre_ffn_ln: Vec<f64>,
    post_ffn_ln: Vec<f64>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    gate_proj: Vec<f32>,
    o_proj: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_down: Vec<f32>,
}

/// Exact FP64 CPU reference implementation of `modeling_muse_glimmer.py`.
pub struct MuseGlimmerCpuModel {
    pub config: MuseGlimmerConfig,
    embed_tokens: Vec<f32>,
    layers: Vec<CpuLayerWeights>,
    final_norm: Vec<f64>,
    lm_head: Vec<f32>,
    pub round_qk_bf16: bool,
    pub fault_mode: OracleFaultMode,
}

/// KV cache for [`MuseGlimmerCpuModel`].
#[derive(Debug, Clone)]
pub struct MuseGlimmerCpuCache {
    pub seq_len: usize,
    k_layers: Vec<Vec<f64>>,
    v_layers: Vec<Vec<f64>>,
}

/// Per-forward output from [`MuseGlimmerCpuModel::forward`].
#[derive(Debug, Clone)]
pub struct MuseGlimmerCpuOutput {
    /// Post-multiplier + post-softcap logits (`[rows, vocab_size]`).
    pub logits: Vec<f32>,
    /// Post-layer residual hidden states (`[num_layers][rows * hidden_size]`).
    pub layer_hidden_states: Vec<Vec<f32>>,
}

impl MuseGlimmerCpuModel {
    /// Load an exact FP64 CPU reference model directly from a checkpoint directory.
    pub fn open(dir: &Path) -> Result<Self, MuseGlimmerModelError> {
        let config = MuseGlimmerConfig::from_dir(dir)?;
        let weights = MuseGlimmerWeights::open_dir(dir)?;
        let tc = &config.text_config;
        let layer_shift = f64::from(config.layer_norm_weight_centering().load_shift());

        let embed_tokens = read_linear_f32(
            &weights,
            &weights.text_key("embed_tokens"),
            tc.vocab_size,
            tc.hidden_size,
        )?;
        let lm_head = read_linear_f32(
            &weights,
            &format!("{}lm_head", weights.prefixes.lm_head),
            tc.vocab_size,
            tc.hidden_size,
        )?;
        let final_norm: Vec<f64> = weights
            .read_tensor_f32(&weights.text_key("norm.weight"))?
            .into_iter()
            .map(f64::from)
            .collect();

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let p = weights.text_key(&format!("layers.{i}."));
            let read_ln = |suffix: &str| -> Result<Vec<f64>, MuseGlimmerWeightError> {
                Ok(weights
                    .read_tensor_f32(&format!("{p}{suffix}"))?
                    .into_iter()
                    .map(|v| f64::from(v) + layer_shift)
                    .collect())
            };
            layers.push(CpuLayerWeights {
                layer_type: tc.layer_types[i],
                rope_theta: f64::from(tc.layer_rope_theta[i]),
                input_ln: read_ln("input_layernorm.weight")?,
                post_attn_ln: read_ln("post_attention_layernorm.weight")?,
                pre_ffn_ln: read_ln("pre_feedforward_layernorm.weight")?,
                post_ffn_ln: read_ln("post_feedforward_layernorm.weight")?,
                q_proj: read_linear_f32(
                    &weights,
                    &format!("{p}self_attn.q_proj"),
                    tc.q_dim(),
                    tc.hidden_size,
                )?,
                k_proj: read_linear_f32(
                    &weights,
                    &format!("{p}self_attn.k_proj"),
                    tc.kv_dim(),
                    tc.hidden_size,
                )?,
                v_proj: read_linear_f32(
                    &weights,
                    &format!("{p}self_attn.v_proj"),
                    tc.kv_dim(),
                    tc.hidden_size,
                )?,
                gate_proj: read_linear_f32(
                    &weights,
                    &format!("{p}self_attn.gate_proj"),
                    tc.q_dim(),
                    tc.hidden_size,
                )?,
                o_proj: read_linear_f32(
                    &weights,
                    &format!("{p}self_attn.o_proj"),
                    tc.hidden_size,
                    tc.q_dim(),
                )?,
                mlp_gate: read_linear_f32(
                    &weights,
                    &format!("{p}mlp.gate_proj"),
                    tc.intermediate_size,
                    tc.hidden_size,
                )?,
                mlp_up: read_linear_f32(
                    &weights,
                    &format!("{p}mlp.up_proj"),
                    tc.intermediate_size,
                    tc.hidden_size,
                )?,
                mlp_down: read_linear_f32(
                    &weights,
                    &format!("{p}mlp.down_proj"),
                    tc.hidden_size,
                    tc.intermediate_size,
                )?,
            });
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            round_qk_bf16: true,
            fault_mode: OracleFaultMode::Exact,
        })
    }

    pub fn new_cache(&self) -> MuseGlimmerCpuCache {
        let n = self.config.text_config.num_hidden_layers;
        MuseGlimmerCpuCache {
            seq_len: 0,
            k_layers: vec![Vec::new(); n],
            v_layers: vec![Vec::new(); n],
        }
    }

    /// Run exact FP64 forward pass over `token_ids` (plus optional raw `vision_projection` rows).
    pub fn forward(
        &self,
        cache: &mut MuseGlimmerCpuCache,
        token_ids: &[u32],
        vision: Option<VisionInjection<'_>>,
    ) -> MuseGlimmerCpuOutput {
        let tc = &self.config.text_config;
        let rows = token_ids.len();
        let h = tc.hidden_size;
        let start_pos = cache.seq_len;

        // 1. Raw embed lookup + optional vision scatter + single weightless token RMSNorm.
        let mut x = vec![0.0f64; rows * h];
        for (r, &tid) in token_ids.iter().enumerate() {
            let src = &self.embed_tokens[tid as usize * h..(tid as usize + 1) * h];
            for d in 0..h {
                x[r * h + d] = f64::from(src[d]);
            }
        }
        if let Some(vis) = vision {
            for (v_idx, &row_pos) in vis.token_positions.iter().enumerate() {
                let src = &vis.embeddings[v_idx * h..(v_idx + 1) * h];
                for d in 0..h {
                    x[row_pos * h + d] = f64::from(src[d]);
                }
            }
        }
        for r in 0..rows {
            let mut normed = vec![0.0f64; h];
            rms_norm_f64(
                &x[r * h..(r + 1) * h],
                None,
                f64::from(tc.rms_norm_eps),
                &mut normed,
            )
            .expect("valid rms_norm_f64");
            x[r * h..(r + 1) * h].copy_from_slice(&normed);
        }

        let mut layer_hidden_states = Vec::with_capacity(self.layers.len());
        let eps = f64::from(tc.rms_norm_eps);
        let post_eps = f64::from(tc.post_norm_eps);
        let qk_scale = f64::from(tc.qk_scale_factor);
        let k_scale = if self.fault_mode == OracleFaultMode::ScaleKeyWithQkFactor {
            qk_scale
        } else {
            1.0
        };
        let sdpa_scale = 1.0 / (tc.head_dim as f64).sqrt();

        for (li, layer) in self.layers.iter().enumerate() {
            let mut n_in = vec![0.0f64; rows * h];
            for r in 0..rows {
                rms_norm_f64(
                    &x[r * h..(r + 1) * h],
                    Some(&layer.input_ln),
                    eps,
                    &mut n_in[r * h..(r + 1) * h],
                )
                .expect("input_ln");
            }

            let mut q = cpu_matmul_nt(&n_in, &layer.q_proj, rows, tc.q_dim(), h);
            let mut k = cpu_matmul_nt(&n_in, &layer.k_proj, rows, tc.kv_dim(), h);
            let v = cpu_matmul_nt(&n_in, &layer.v_proj, rows, tc.kv_dim(), h);
            let gate = cpu_matmul_nt(&n_in, &layer.gate_proj, rows, tc.q_dim(), h);

            let use_rope = layer.layer_type == MuseGlimmerLayerType::SlidingAttention;
            // Weightless per-head QK RMSNorm + Q-only qk_scale_factor + optional BF16 RNE + NeoX RoPE.
            for r in 0..rows {
                let pos = (start_pos + r) as f64;
                for qh in 0..tc.num_attention_heads {
                    let off = r * tc.q_dim() + qh * tc.head_dim;
                    cpu_head_unit_norm_scale_rope(
                        &mut q[off..off + tc.head_dim],
                        eps,
                        qk_scale,
                        use_rope,
                        layer.rope_theta,
                        pos,
                        self.round_qk_bf16,
                    );
                }
                for kh in 0..tc.num_key_value_heads {
                    let off = r * tc.kv_dim() + kh * tc.head_dim;
                    cpu_head_unit_norm_scale_rope(
                        &mut k[off..off + tc.head_dim],
                        eps,
                        k_scale,
                        use_rope,
                        layer.rope_theta,
                        pos,
                        self.round_qk_bf16,
                    );
                }
            }

            cache.k_layers[li].extend_from_slice(&k);
            cache.v_layers[li].extend_from_slice(&v);

            let mut attn_out = vec![0.0f64; rows * tc.q_dim()];
            let gqa = tc.gqa_group_size();
            for r in 0..rows {
                let q_pos = start_pos + r;
                let k_lo = match layer.layer_type {
                    MuseGlimmerLayerType::SlidingAttention => {
                        (q_pos + 1).saturating_sub(tc.sliding_window)
                    }
                    MuseGlimmerLayerType::FullAttention => 0,
                };
                let k_hi = q_pos + 1;
                for qh in 0..tc.num_attention_heads {
                    let kh = qh / gqa;
                    let q_slice = &q[r * tc.q_dim() + qh * tc.head_dim
                        ..r * tc.q_dim() + (qh + 1) * tc.head_dim];
                    let mut scores = Vec::with_capacity(k_hi - k_lo);
                    let mut max_s = f64::NEG_INFINITY;
                    for kp in k_lo..k_hi {
                        let k_off = kp * tc.kv_dim() + kh * tc.head_dim;
                        let k_slice = &cache.k_layers[li][k_off..k_off + tc.head_dim];
                        let mut dot = 0.0f64;
                        for d in 0..tc.head_dim {
                            dot += q_slice[d] * k_slice[d];
                        }
                        let s = dot * sdpa_scale;
                        scores.push(s);
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    }
                    let o_off = r * tc.q_dim() + qh * tc.head_dim;
                    for d in 0..tc.head_dim {
                        let mut acc = 0.0f64;
                        for (idx, kp) in (k_lo..k_hi).enumerate() {
                            let v_off = kp * tc.kv_dim() + kh * tc.head_dim;
                            acc += (scores[idx] / denom) * cache.v_layers[li][v_off + d];
                        }
                        let g_sig = 1.0 / (1.0 + (-gate[o_off + d]).exp());
                        attn_out[o_off + d] = acc * g_sig;
                    }
                }
            }

            let o_proj_out = cpu_matmul_nt(&attn_out, &layer.o_proj, rows, h, tc.q_dim());
            for r in 0..rows {
                let mut post = vec![0.0f64; h];
                rms_norm_f64(
                    &o_proj_out[r * h..(r + 1) * h],
                    Some(&layer.post_attn_ln),
                    post_eps,
                    &mut post,
                )
                .expect("post_attn_ln");
                for d in 0..h {
                    x[r * h + d] += post[d];
                }
            }

            // MLP (SwiGLU) + sandwich post-FFN norm.
            let mut n_ffn = vec![0.0f64; rows * h];
            for r in 0..rows {
                rms_norm_f64(
                    &x[r * h..(r + 1) * h],
                    Some(&layer.pre_ffn_ln),
                    eps,
                    &mut n_ffn[r * h..(r + 1) * h],
                )
                .expect("pre_ffn_ln");
            }
            let mg = cpu_matmul_nt(&n_ffn, &layer.mlp_gate, rows, tc.intermediate_size, h);
            let mu = cpu_matmul_nt(&n_ffn, &layer.mlp_up, rows, tc.intermediate_size, h);
            let mut swiglu = vec![0.0f64; rows * tc.intermediate_size];
            for i in 0..swiglu.len() {
                let silu = mg[i] / (1.0 + (-mg[i]).exp());
                swiglu[i] = silu * mu[i];
            }
            let md = cpu_matmul_nt(&swiglu, &layer.mlp_down, rows, h, tc.intermediate_size);
            for r in 0..rows {
                let mut post = vec![0.0f64; h];
                rms_norm_f64(
                    &md[r * h..(r + 1) * h],
                    Some(&layer.post_ffn_ln),
                    post_eps,
                    &mut post,
                )
                .expect("post_ffn_ln");
                for d in 0..h {
                    x[r * h + d] += post[d];
                }
            }

            layer_hidden_states.push(x.iter().map(|&v| v as f32).collect());
        }

        cache.seq_len = start_pos + rows;

        // Final norm (ALWAYS unshifted unless fault_mode == ShiftFinalNorm) + lm_head + scale + softcap.
        let final_w: Vec<f64> = if self.fault_mode == OracleFaultMode::ShiftFinalNorm {
            self.final_norm.iter().map(|&w| w + 1.0).collect()
        } else {
            self.final_norm.clone()
        };
        let mut normed_final = vec![0.0f64; rows * h];
        for r in 0..rows {
            rms_norm_f64(
                &x[r * h..(r + 1) * h],
                Some(&final_w),
                eps,
                &mut normed_final[r * h..(r + 1) * h],
            )
            .expect("final_norm");
        }
        let raw_logits = cpu_matmul_nt(&normed_final, &self.lm_head, rows, tc.vocab_size, h);
        let mult = f64::from(tc.output_multiplier);
        let cap = f64::from(tc.final_logit_softcapping);
        let logits: Vec<f32> = raw_logits
            .into_iter()
            .map(|l| {
                let v = match self.fault_mode {
                    OracleFaultMode::Exact
                    | OracleFaultMode::ShiftFinalNorm
                    | OracleFaultMode::ScaleKeyWithQkFactor => cap * ((l * mult) / cap).tanh(),
                    OracleFaultMode::DropOutputMultiplier => cap * (l / cap).tanh(),
                    OracleFaultMode::DropSoftcap => l * mult,
                    OracleFaultMode::SwapMultiplierSoftcap => (cap * (l / cap).tanh()) * mult,
                };
                v as f32
            })
            .collect();

        MuseGlimmerCpuOutput {
            logits,
            layer_hidden_states,
        }
    }
}

fn read_linear_f32(
    weights: &MuseGlimmerWeights,
    stem: &str,
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>, MuseGlimmerWeightError> {
    let fmt = weights.detect_linear_format(stem, out_features, in_features)?;
    match fmt {
        WeightFormat::Bf16 | WeightFormat::F32 => {
            weights.read_tensor_f32(&format!("{stem}.weight"))
        }
        WeightFormat::Q4G64 | WeightFormat::Q5G64 | WeightFormat::Q6G64 | WeightFormat::Q8G64 => {
            let bits = match fmt {
                WeightFormat::Q4G64 => QuantBits::Q4,
                WeightFormat::Q5G64 => QuantBits::Q5,
                WeightFormat::Q6G64 => QuantBits::Q6,
                WeightFormat::Q8G64 => QuantBits::Q8,
                _ => unreachable!(),
            };
            let packed = weights.read_tensor_bytes(&format!("{stem}.weight"))?;
            let scales = weights.read_tensor_f32(&format!("{stem}.scales"))?;
            let biases = weights.read_tensor_f32(&format!("{stem}.biases"))?;
            dequantize_affine_g64_to_f32(bits, &packed, &scales, &biases, out_features, in_features)
        }
        other => Err(MuseGlimmerWeightError::UnsupportedQuantization(format!(
            "unsupported CPU oracle format {other:?} for '{stem}'"
        ))),
    }
}

fn cpu_matmul_nt(x: &[f64], w: &[f32], rows: usize, out_f: usize, in_f: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * out_f];
    for r in 0..rows {
        let xr = &x[r * in_f..(r + 1) * in_f];
        for o in 0..out_f {
            let wr = &w[o * in_f..(o + 1) * in_f];
            let mut acc = 0.0f64;
            for c in 0..in_f {
                acc += xr[c] * f64::from(wr[c]);
            }
            out[r * out_f + o] = acc;
        }
    }
    out
}

fn cpu_head_unit_norm_scale_rope(
    head: &mut [f64],
    eps: f64,
    scale: f64,
    use_rope: bool,
    theta: f64,
    pos: f64,
    round_bf16: bool,
) {
    let d = head.len();
    let mean_sq = head.iter().map(|&v| v * v).sum::<f64>() / (d as f64);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for v in head.iter_mut() {
        let mut x = *v * inv * scale;
        if round_bf16 {
            x = f64::from(round_f32_to_bf16_f32(x as f32));
        }
        *v = x;
    }
    if use_rope && theta > 0.0 {
        let half = d / 2;
        for i in 0..half {
            let inv_freq = theta.powf(-2.0 * (i as f64) / (d as f64));
            let angle = pos * inv_freq;
            let c = angle.cos();
            let s = angle.sin();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * c - x1 * s;
            head[i + half] = x1 * c + x0 * s;
        }
    }
}

/// Pure helper used in `eps = 1e-8` stability tests to demonstrate why FP16
/// variance accumulation underflows whereas FP32 stays stable.
pub fn rms_norm_fp16_accum_negative_control(x: &[f32], eps: f32) -> Vec<f32> {
    // Emulate IEEE FP16 max-subnormal/normal flush (~6.1e-5 min normal, ~5.96e-8 min subnormal):
    // quantizing `eps = 1e-8` to FP16 rounds `1e-8` to exact `0.0`!
    let eps_fp16 = if eps < 5.96e-8 { 0.0f32 } else { eps };
    let mean_sq: f32 = x
        .iter()
        .map(|&v| {
            let s = v * v;
            if s < 5.96e-8 {
                0.0
            } else {
                s
            }
        })
        .sum::<f32>()
        / (x.len() as f32);
    let inv = 1.0 / (mean_sq + eps_fp16).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

// Re-export Dtype in tests/helpers if needed.
#[allow(dead_code)]
fn _check_dtype_linked(_: Dtype) {}
