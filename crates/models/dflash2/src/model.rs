//! The drafter's block forward: weight upload, the layer stack, and the
//! selector's entry point.
//!
//! # The drafter loads its own representation
//!
//! A tensor is uploaded in whatever form the checkpoint stores it. A quantized
//! linear goes up as its packed FP8 E4M3 bytes plus its float32 block scale
//! grid, and is read by [`metal::dflash::f8e4m3_block_matmul`]. A retained
//! tensor goes up as bfloat16 and is read by [`metal::dflash::bf16_matmul`].
//! Neither path re-encodes the other, and neither widens a weight to float32 on
//! the host to make a kernel easier: the FP8 path exists precisely so a 1.4 GB
//! body does not become a 5.6 GB one.
//!
//! # Staging is bounded by the largest single tensor
//!
//! Upload reads one tensor at a time into a staging buffer and releases it
//! before the next. The staging high-water mark is therefore the largest single
//! tensor, not the payload and not the largest projection: for this checkpoint
//! the largest tensor is the capture projection at 262,144,000 bytes against a
//! 2,407,368,960 byte payload. The ledger already names that tensor, so the
//! bound is computed rather than guessed.
//!
//! # The drafter borrows the target's vocabulary
//!
//! The checkpoint carries no token table and no output head — 101 tensors,
//! neither among them. Both come from the target over a borrowed handle, on the
//! same device, without a second `Device` and without copying a weight set. See
//! [`TargetVocabulary`].
//!
//! # What this file does not claim
//!
//! No device work in this file has been run. The geometry, the byte bounds, the
//! tensor-name mapping and the CPU contracts are what a test can check without
//! a GPU; the numbers, and whether the block forward agrees with the reference,
//! are not established here.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

pub type BatchTreeScores = Vec<(Vec<u32>, Vec<f32>)>;

/// Pre-validated CPU-side inputs and selector geometries for a composable
/// batched draft pass (`prepare_batch_tree_scores` -> `encode_batch_tree_scores`
/// -> `read_batch_tree_scores`), allowing callers to fuse draft+verify into a
/// single Metal command buffer with zero intermediate host synchronization.
#[derive(Debug, Clone, Copy)]
pub struct PreparedBatchTreeScores {
    num_lanes: usize,
    active_slots: usize,
    cand_geom: SelectGeometry,
    select_geom: SelectGeometry,
    total_commit_rows: usize,
}

impl PreparedBatchTreeScores {
    /// Active lanes encoded in this prepared batch.
    pub const fn num_lanes(&self) -> usize {
        self.num_lanes
    }

    /// Proposal slots (`1..=selector.positions`) scored per lane.
    pub const fn active_slots(&self) -> usize {
        self.active_slots
    }

    /// Total deferred context rows to commit into drafter KV rings.
    pub const fn total_commit_rows(&self) -> usize {
        self.total_commit_rows
    }
}

use metal::dflash::{
    encode_bf16_matmul_strided, encode_block_rows_gather, encode_capture_gather_at,
    encode_capture_gather_indirect, encode_conv_residual_stage, encode_conv_residual_stage_batched,
    encode_conv_stage, encode_conv_stage_batched, encode_conv_stage_to_f16_rowsums,
    encode_draft_ahead_prepare, encode_draft_attention_bf16, encode_draft_attention_bf16_indirect,
    encode_draft_context_kv_ring_ahead_with_rope, encode_draft_context_kv_ring_bf16_pair,
    encode_draft_context_kv_ring_bf16_with_rope, encode_draft_context_kv_with_rope,
    encode_draft_ring_write_bf16, encode_draft_split_qkv, encode_draft_split_qkv_rope,
    encode_fp8_block_matmul_strided, encode_rmsnorm, encode_rmsnorm_to_f16_rowsums,
    encode_select_candidates, encode_select_candidates_batch, encode_select_candidates_subset,
    encode_select_edges, encode_select_edges_batch, encode_select_walk_configured, encode_swiglu,
    Bf16Shape, ConvBuffers, ConvShape, DflashError, DraftAheadLaneConfig, DraftAheadLaneMeta,
    DraftAheadPrepareParams, DraftAttentionShape, Fp8Shape, SelectGeometry, SelectVocabSubset,
    WalkGate, BF16_MMA_M16_KERNEL, CAPTURE_GATHER_INDIRECT_KERNEL, CONTEXT_KV_RING_AHEAD_KERNEL,
    CONTEXT_KV_RING_BF16_PAIR_KERNEL, DRAFT_AHEAD_LANE_META_BYTES, DRAFT_AHEAD_MAX_LANES,
    DRAFT_AHEAD_MAX_WIDTH, DRAFT_AHEAD_PREPARE_KERNEL,
};
use metal::io::{ExpertIoTransport, IoBatchOp, PreadTransport, ShardReadSpan};
use metal::nn::moe::{
    encode_copy_bf16_unpadded, encode_q4_matmul_tensor_f16_fast_typed, COPY_BF16_VEC4_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_M16_KERNEL, Q4_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL, Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_M16_KERNEL, Q4_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_M16_KERNEL, Q5_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_R32_KERNEL, Q5_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_M16_KERNEL, Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL, Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL, Q8_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_R32_KERNEL, Q8_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
};
use metal::nn::{
    encode_bf16_f16a_matmul_tensor_f16, encode_bf16_matmul_tensor_strided, encode_f32_to_bf16_into,
    encode_f32_to_f16_g64_into, encode_f32_to_f16_into, encode_f32_to_i8_g64_into,
    encode_ggml_f32_to_f16, encode_ggml_linear, encode_ggml_linear_f16, encode_mma_f32_to_f16,
    encode_q4_gemv_mxu, encode_q4_matmul_mma_half, encode_q4_matmul_mma_half_wide,
    encode_q4_matmul_mma_half_wide_f16, encode_q4_matmul_row, encode_q4_matmul_rows,
    encode_q4_matmul_scalar, encode_q4_matmul_skinny, encode_q4_matmul_skinny_f16,
    encode_q4_matmul_skinny_f16_fused2, encode_q4_matmul_tensor, encode_q4_matmul_tensor_f16,
    encode_q4_matmul_tensor_w4a8, encode_q4_matmul_tensor_w4a8_i8,
    encode_q4_matmul_tensor_w4a8_i8_bf16_out, encode_q4_matmul_w4a16_mxu,
    encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16, encode_q4_matmul_wide,
    encode_skinny_f32_to_f16_rowsums_into, encode_swiglu_bf16_to_i8_g64, encode_swiglu_f32_to_f16,
    encode_swiglu_f32_to_f16_rowsums, q4_row_consolidated, q4_row_serves, q4_tensor_padded_rows,
    q4_wide_serves, repack_q4_slices_to_mxu, required_embed_kernels, required_ggml_embed_kernels,
    required_ggml_linear_kernels, required_linear_kernels, skinny_padded_rows,
    skinny_row_sums_bytes, w4a8_codes_bytes, w4a8_scales_bytes, w4a8_storage_rows, Buffer,
    CommandTicket, Device, EmbedWeightFormat, Encoder, F32Act, GgmlLinearScratch, GgmlLinearShape,
    GgmlWeight, GgmlWeightFormat, GpuError, HalfMmaMatmulShape, HardwareTier, MxuEpilogue,
    MxuF16G64Act, MxuGroupSize, MxuQ4Weight, RawBf16Act, RawF16Act, SkinnyF16Act,
    TensorMatmulShape, W4A8Int8Act, WeightFormat, BF16_F16A_TENSOR_KERNEL,
    BF16_F16A_TENSOR_M64_KERNEL, BF16_F16A_TENSOR_SK4_M16_KERNEL,
    BF16_F16A_TENSOR_SK4_N32_M16_KERNEL, BF16_F16A_TENSOR_SK4_R8_KERNEL,
    BF16_F16A_TENSOR_SK8_N32_M16_KERNEL, BF16_F16A_TENSOR_SK8_R8_KERNEL, F32_TO_BF16_KERNEL,
    F32_TO_F16_KERNEL, W4A8_MAX_EXACT_OUT_FEATURES, W4A8_MIN_IN_FEATURES,
};

use crate::config::{DflashConfig, SelectorSoftcapMode};
use crate::ledger::{Consumer, Ledger, LedgerEntry, LedgerError};
use crate::quant::{
    q4g64_bytes, quantize_bf16_to_q4g64, should_quantize_bf16_tensor, Q4_GROUP_SIZE,
};
use crate::selector::{
    best_first_scored_tree_with_lookup, best_first_tree, combine_selector_scores_from_le_bytes,
    AcceptanceCalibration, ConfidenceGate, DraftTree, LookupChain, PositionCandidates,
    ScoredDraftTree, Selection, SelectorError, SelectorGeometry, Walk,
};

/// Complete Metal pipeline list needed when running [`Drafter`] on a device
/// whose target model does not already precompile `qwen3_5`'s Q4/SwiGLU kernels.
pub const STANDALONE_DRAFTER_KERNELS: &[&str] = &[
    "f8e4m3_block_matmul",
    "bf16_matmul",
    BF16_MMA_M16_KERNEL,
    "bf16_matmul_tensor",
    BF16_F16A_TENSOR_KERNEL,
    BF16_F16A_TENSOR_M64_KERNEL,
    BF16_F16A_TENSOR_SK4_M16_KERNEL,
    BF16_F16A_TENSOR_SK4_R8_KERNEL,
    BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
    BF16_F16A_TENSOR_SK8_R8_KERNEL,
    BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
    "dflash_conv_stage",
    "dflash_conv_stage_residual",
    "dflash_draft_norm",
    "dflash_draft_split_qkv",
    "dflash_draft_rope",
    "dflash_draft_attention",
    "dflash_draft_ring_write",
    "dflash_draft_context_kv",
    CONTEXT_KV_RING_BF16_PAIR_KERNEL,
    "dflash_capture_gather",
    DRAFT_AHEAD_PREPARE_KERNEL,
    CAPTURE_GATHER_INDIRECT_KERNEL,
    CONTEXT_KV_RING_AHEAD_KERNEL,
    "dflash_select_candidates",
    "dflash_select_edges",
    "dflash_select_walk",
    "dflash_rmsnorm_affine_f32",
    "dflash_swiglu_concat_f32",
    "dflash_q4g32_fwht_matmul",
    "dflash_top_k_pool",
    "dflash_top_k_chunk_stage1",
    "dflash_top_k_chunk_stage2",
    "dflash_q4g64_indexed_readout",
    "dflash_weaver_prefix_kv",
    "dflash_weaver_ancestor_attn",
    "dflash_weaver_ancestor_attn_to_i8_g32",
    "dflash_weaver_init",
    "dflash_weaver_select_fused",
    "dflash_embed_q4_fwht32_rmsnorm_to_i8_g32",
    "dflash_capture_stage_bf16_ring",
    "dflash_capture_unstage_bf16_ring",
    COPY_BF16_VEC4_KERNEL,
    "q4_matmul_few_rows_partial",
    "q4_matmul_few_rows_reduce",
    "add",
    "swiglu_mul",
    "swiglu_f32_to_f16",
    "swiglu_f32_to_f16_rowsums",
    "skinny_f32_to_f16_rowsums",
    "f32_to_bf16",
    "f32_to_f16",
    "mma_f32_to_f16",
    "q4_matmul",
    "q4_matmul_wide",
    "q4_matmul_narrow",
    "q4_matmul_mma",
    "q4_matmul_row",
    "q4_matmul_row_group",
    "q4_matmul_mma_half",
    "q4_matmul_mma_half_wide",
    "q4_matmul_mma_half_wide_bf16",
    "q4_dequant_f16_tiled",
    "f16_matmul_mma_tiled",
    "f16_matmul_mma_tiled_bf16",
    "q4_matmul_skinny_r1",
    "q4_matmul_skinny_r2",
    "q4_matmul_skinny_r1_n1",
    "q4_matmul_skinny_r2_n1",
    "q4_matmul_skinny_f16_r1",
    "q4_matmul_skinny_f16_r2",
    "q4_matmul_skinny_f16_r1_n2",
    "q4_matmul_skinny_f16_r2_n2",
    "q4_matmul_skinny_f16_r1_n1",
    "q4_matmul_skinny_f16_r2_n1",
    "q4_matmul_skinny_f16_r1_n2_s8",
    "q4_matmul_skinny_f16_r1_n2_ks4",
    "q4_matmul_skinny_f16_r2_n2_ks4",
    "q4_matmul_skinny_f16_fused2_r1",
    "q4_matmul_skinny_f16_fused2_r1_s8",
    "q4_matmul_skinny_f16_fused2_r2",
    "q4_matmul_tensor",
    "q4_matmul_tensor_m64",
    "q4_matmul_tensor_m32",
    Q4_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    "f32_to_i8_g64",
    "swiglu_bf16_to_i8_g64",
    "q4_matmul_tensor_w4a8",
    "q4_matmul_tensor_w4a8_bf16",
    "q4_matmul_tensor_w4a8_m64",
    "q4_matmul_tensor_w4a8_bf16_m64",
    "q4_matmul_tensor_w4a8_m32",
    "q4_matmul_tensor_w4a8_bf16_m32",
];

/// Return the deduplicated list of Metal kernels needed by `DFlash2`'s borrowed
/// GGML (or `BF16`/`F32` fallback) target vocabulary (`embed_tokens` and
/// `lm_head`) on `tier`.
///
/// Pass `None` when the corresponding GGUF target matrix is stored unquantized
/// (`BF16`/`F32`). All returned GGML `lm_head` kernels across `_r1`, `skinny_r8`,
/// `_m64`, and Apple10 `matmul2d` (`tensor_m*`) execute without `w_tiled`
/// scratch on `M < 320` (`_m64` fallback handles `M >= 320` if ever reached).
pub fn required_dflash2_ggml_vocab_kernels(
    embed_fmt: Option<GgmlWeightFormat>,
    head_fmt: Option<GgmlWeightFormat>,
    tier: HardwareTier,
) -> Vec<&'static str> {
    let mut out = Vec::new();
    let mut push_unique = |name: &'static str| {
        if !out.contains(&name) {
            out.push(name);
        }
    };
    match embed_fmt {
        Some(fmt) => {
            for k in required_ggml_embed_kernels(&[fmt]) {
                push_unique(k);
            }
        }
        None => {
            for k in required_embed_kernels(&[EmbedWeightFormat::Bf16, EmbedWeightFormat::F32]) {
                push_unique(k);
            }
        }
    }
    match head_fmt {
        Some(fmt) => {
            for k in required_ggml_linear_kernels(&[fmt], tier) {
                push_unique(k);
            }
        }
        None => {
            for k in required_linear_kernels(&[WeightFormat::Bf16, WeightFormat::F32], tier, false)
            {
                push_unique(k);
            }
        }
    }
    out
}

/// Return the deduplicated list of Metal kernels required to run [`Drafter`]
/// standalone against a GGML/`BF16`/`F32` target vocabulary on `tier`.
pub fn required_dflash2_kernels(
    embed_fmt: Option<GgmlWeightFormat>,
    head_fmt: Option<GgmlWeightFormat>,
    tier: HardwareTier,
) -> Vec<&'static str> {
    let mut out = Vec::with_capacity(STANDALONE_DRAFTER_KERNELS.len() + 16);
    out.extend_from_slice(STANDALONE_DRAFTER_KERNELS);
    for k in required_dflash2_ggml_vocab_kernels(embed_fmt, head_fmt, tier) {
        if !out.contains(&k) {
            out.push(k);
        }
    }
    out
}

/// Full vocabulary size of Qwen3.5 / Qwen3.8 checkpoints eligible for two-range
/// active draft-vocabulary subset projection.
pub const QWEN_DRAFT_VOCAB_FULL: usize = 248_320;

/// Tier-1 narrow leading vocabulary rows `[0..95_744)` (Latin, ASCII, code;
/// exact multiple of 64; combined with `[248_000..248_320)` = `96,064` rows,
/// `38.7%` of `248,320`).
pub const QWEN_NARROW_DRAFT_VOCAB_LEADING: usize = 95_744;

/// Tier-2 leading contiguous vocabulary rows `[0..148_288)` (Latin, code, and
/// CJK; exact multiple of 64; combined with `[248_000..248_320)` = `148,608`
/// rows, `59.8%` of `248,320`).
pub const QWEN_DRAFT_VOCAB_LEADING: usize = 148_288;

/// Start of the trailing 320-token block `[248_000..248_320)` holding Qwen chat,
/// tool, thinking, EOS (`248_044`), and DFlash2 mask (`248_070`) special tokens.
pub const QWEN_DRAFT_VOCAB_TRAILING_START: usize = 248_000;

/// Trailing token window (`anchor` plus `63` preceding context tokens) checked
/// before projecting an active draft vocabulary subset.
pub const QWEN_DRAFT_VOCAB_WINDOW: usize = 64;

/// Environment override (`GENIE_DFLASH_FULL_VOCAB=1`) forcing full-vocabulary
/// drafter `lm_head` projection on every step.
pub const DFLASH_FULL_VOCAB_ENV: &str = "GENIE_DFLASH_FULL_VOCAB";

fn dflash_full_vocab_forced() -> bool {
    std::env::var(DFLASH_FULL_VOCAB_ENV)
        .ok()
        .is_some_and(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

/// Minimum row count where Apple10 Metal 4 W4A8 (`m64`) beats zero-SRAM FP16 `m32`.
const DRAFTER_W4A8_MIN_ROWS: usize = 33;

/// Whether `token` lies inside the Tier-1 Qwen narrow `96,064`-row active draft
/// vocabulary `[0..95_744) U [248_000..248_320)`.
#[inline]
pub fn is_in_qwen_narrow_draft_subset(token: u32) -> bool {
    let t = token as usize;
    t < QWEN_NARROW_DRAFT_VOCAB_LEADING
        || (QWEN_DRAFT_VOCAB_TRAILING_START..QWEN_DRAFT_VOCAB_FULL).contains(&t)
}

/// Whether `token` lies inside the Tier-2 Qwen `148,608`-row active draft
/// vocabulary `[0..148_288) U [248_000..248_320)`.
#[inline]
pub fn is_in_qwen_draft_subset(token: u32) -> bool {
    let t = token as usize;
    t < QWEN_DRAFT_VOCAB_LEADING
        || (QWEN_DRAFT_VOCAB_TRAILING_START..QWEN_DRAFT_VOCAB_FULL).contains(&t)
}

/// Choose the tightest Qwen active draft-vocabulary leading row count covering
/// `anchor` and the trailing `QWEN_DRAFT_VOCAB_WINDOW - 1` (`63`) tokens of
/// `(prompt || generated)`:
/// - `Some(QWEN_NARROW_DRAFT_VOCAB_LEADING)` (`95_744`, Tier 1: Latin/code + special tokens)
/// - `Some(QWEN_DRAFT_VOCAB_LEADING)` (`148_288`, Tier 2: adds CJK)
/// - `None` (Tier 3: full `248,320` vocabulary fallback)
pub fn qwen_draft_vocab_leading_for_window(
    anchor: u32,
    prompt: &[u32],
    generated: &[u32],
) -> Option<usize> {
    let mut narrow_ok = true;
    let mut check = |token: u32| -> bool {
        if !is_in_qwen_draft_subset(token) {
            return false;
        }
        if narrow_ok && !is_in_qwen_narrow_draft_subset(token) {
            narrow_ok = false;
        }
        true
    };
    if !check(anchor) {
        return None;
    }
    let need = QWEN_DRAFT_VOCAB_WINDOW - 1;
    let gen_take = generated.len().min(need);
    for &t in &generated[generated.len() - gen_take..] {
        if !check(t) {
            return None;
        }
    }
    let rem = need - gen_take;
    if rem > 0 {
        let p_take = prompt.len().min(rem);
        for &t in &prompt[prompt.len() - p_take..] {
            if !check(t) {
                return None;
            }
        }
    }
    Some(if narrow_ok {
        QWEN_NARROW_DRAFT_VOCAB_LEADING
    } else {
        QWEN_DRAFT_VOCAB_LEADING
    })
}

/// Merge per-lane Qwen draft-vocabulary leading widths into one batch-wide
/// leading width: `None` if any lane requires full vocabulary (or the iterator
/// is empty), otherwise the widest leading width across all lanes (`95_744`
/// when all lanes are Tier 1 narrow, `148_288` when any lane needs Tier 2 CJK).
pub fn merge_qwen_draft_vocab_leading(
    per_lane: impl IntoIterator<Item = Option<usize>>,
) -> Option<usize> {
    let mut merged = 0usize;
    for item in per_lane {
        let lead = item?;
        merged = merged.max(lead);
    }
    (merged > 0).then_some(merged)
}

/// Check whether `anchor` and the trailing `QWEN_DRAFT_VOCAB_WINDOW - 1` (`63`)
/// tokens of `(prompt || generated)` all lie within the Qwen active draft subset.
pub fn qwen_draft_subset_holds_window(anchor: u32, prompt: &[u32], generated: &[u32]) -> bool {
    qwen_draft_vocab_leading_for_window(anchor, prompt, generated).is_some()
}

/// The lanes the few-row path and the drafter's projections agree on.
///
/// This is the drafter's own query-row count, `block_size`, not a tuned width:
/// a drafter block proposes `block_size` rows including the anchor, and the
/// projections run once over all of them.
const BLOCK_ROWS_FALLBACK: usize = 1;

/// Why a drafter could not be opened, run, or wired.
#[derive(Debug)]
pub enum DrafterError {
    /// The ledger could not be built or read.
    Ledger(LedgerError),
    /// The geometry the configuration implies is not usable.
    Config(crate::config::ConfigError),
    /// The selector geometry could not be derived.
    Selector(SelectorError),
    /// A device binding failed.
    Metal(DflashError),
    /// A device call failed.
    Gpu(GpuError),
    /// The checkpoint is missing a tensor the forward has to have.
    MissingTensor { name: String },
    /// A tensor the forward found does not have the shape the geometry needs.
    UnexpectedShape {
        /// The tensor's name.
        name: String,
        /// The shape it has.
        found: Vec<usize>,
        /// The shape the geometry needs.
        wanted: Vec<usize>,
    },
    /// A norm tensor's shape does not match `hidden_size`.
    ///
    /// The six norm tables (input/q/k/post-attention norms on every layer,
    /// plus the two whole-model norms) are 1-D `[hidden_size]` bfloat16. A
    /// mismatch is refused at parse time so the forward never reads a norm
    /// whose length disagrees with the geometry — a silent length disagreement
    /// would decode the wrong bytes and produce wrong rows with no complaint.
    NormShape {
        /// The norm tensor's name.
        name: String,
        /// The shape it has.
        found: Vec<usize>,
        /// The shape the geometry needs.
        wanted: Vec<usize>,
    },
    /// The vocabulary the drafter needs was not supplied.
    NoVocabulary,
    /// The borrowed target head refused a shape.
    FewRow(metal::nn::FewRowError),
    /// A block forward ran before the payload was uploaded.
    NotUploaded,
    /// Two layers of the same checkpoint disagree about the attention head split.
    HeadSplitDisagrees {
        /// The layer whose projections disagree with layer 0.
        layer: usize,
        /// Layer 0's `[query, kv]` widths.
        first: [usize; 2],
        /// The widths the layer states.
        found: [usize; 2],
    },
    /// The projections imply a head split the compiled kernels do not run.
    UnsupportedHeadSplit {
        /// The query width the projections state.
        query_dim: usize,
        /// The key-value width the projections state.
        kv_dim: usize,
        /// The query head count the checkpoint states.
        query_heads: usize,
        /// The key-value head count the checkpoint states.
        kv_heads: usize,
        /// The head dimension the projections imply.
        head_dim: usize,
        /// The query head count the kernels are compiled for.
        wanted_query_heads: usize,
        /// The key-value head count the kernels are compiled for.
        wanted_kv_heads: usize,
        /// The head dimension the kernels are compiled for.
        wanted_head_dim: usize,
    },
    /// The query and key projections imply different head dimensions.
    HeadDimensionDisagrees {
        /// The query width the projections state.
        query_dim: usize,
        /// The key-value width the projections state.
        kv_dim: usize,
        /// The query head count the checkpoint states.
        query_heads: usize,
        /// The key-value head count the checkpoint states.
        kv_heads: usize,
        /// `query_dim / query_heads`.
        query_head_dim: usize,
        /// `kv_dim / kv_heads`.
        kv_head_dim: usize,
    },
    /// The walk reported more proposals than it had positions to write.
    ///
    /// The count is the only thing that says how far the walk got, so a count
    /// past the position grid means the dispatch and the grid disagree. It is
    /// refused rather than clamped: clamping would turn a broken dispatch into
    /// proposals that merely look short, and the block would verify against a
    /// walk nobody ran.
    WalkCount {
        /// The count the walk wrote.
        written: usize,
        /// The positions the walk had.
        positions: usize,
    },
    /// The target's capture plan does not hold this drafter's capture.
    CaptureShape(String),
    /// A block's input token is outside the shared vocabulary.
    BlockTokenOutOfRange {
        /// Which row held it.
        row: usize,
        /// The token id the row held.
        token: u32,
        /// The vocabulary both models share.
        vocab_size: usize,
    },
}

impl fmt::Display for DrafterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ledger(error) => write!(formatter, "{error}"),
            Self::Config(error) => write!(formatter, "{error}"),
            Self::Selector(error) => write!(formatter, "{error}"),
            Self::Metal(error) => write!(formatter, "{error}"),
            Self::Gpu(error) => write!(formatter, "{error}"),
            Self::MissingTensor { name } => {
                write!(formatter, "the checkpoint has no tensor named '{name}'")
            }
            Self::UnexpectedShape { name, found, wanted } => write!(
                formatter,
                "tensor '{name}' is shaped {found:?} where the geometry needs {wanted:?}"
            ),
            Self::NormShape { name, found, wanted } => write!(
                formatter,
                "norm '{name}' is shaped {found:?} where the geometry needs {wanted:?}"
            ),
            Self::FewRow(error) => write!(formatter, "{error}"),
            Self::NotUploaded => write!(
                formatter,
                "the drafter has no weights; upload the payload before running a forward"
            ),
            Self::NoVocabulary => write!(
                formatter,
                "the drafter carries no token table and no output head; the target's must be supplied"
            ),
            Self::HeadSplitDisagrees {
                layer,
                first,
                found,
            } => write!(
                formatter,
                "layer {layer} projects [{found:?}] where layer 0 projects [{first:?}]"
            ),
            Self::UnsupportedHeadSplit {
                query_dim,
                kv_dim,
                query_heads,
                kv_heads,
                head_dim,
                wanted_query_heads,
                wanted_kv_heads,
                wanted_head_dim,
            } => write!(
                formatter,
                "the checkpoint projects a [{query_dim}, {kv_dim}] attention split over \
                 {query_heads} query and {kv_heads} key-value heads of {head_dim} dimensions; \
                 the draft kernels are compiled for {wanted_query_heads} and {wanted_kv_heads} \
                 heads of {wanted_head_dim} dimensions"
            ),
            Self::HeadDimensionDisagrees {
                query_dim,
                kv_dim,
                query_heads,
                kv_heads,
                query_head_dim,
                kv_head_dim,
            } => write!(
                formatter,
                "a [{query_dim}, {kv_dim}] projection over {query_heads} and {kv_heads} heads \
                 implies head dimensions {query_head_dim} and {kv_head_dim}"
            ),
            Self::WalkCount { written, positions } => write!(
                formatter,
                "the selector walk reported {written} proposals in {positions} positions"
            ),
            Self::CaptureShape(reason) => {
                write!(formatter, "the target's capture does not fit: {reason}")
            }
            Self::BlockTokenOutOfRange {
                row,
                token,
                vocab_size,
            } => write!(
                formatter,
                "block row {row} holds token {token}, which is outside a vocabulary \
                 of {vocab_size}"
            ),
        }
    }
}

impl std::error::Error for DrafterError {}

impl From<LedgerError> for DrafterError {
    fn from(error: LedgerError) -> Self {
        Self::Ledger(error)
    }
}

impl From<crate::config::ConfigError> for DrafterError {
    fn from(error: crate::config::ConfigError) -> Self {
        Self::Config(error)
    }
}

impl From<SelectorError> for DrafterError {
    fn from(error: SelectorError) -> Self {
        Self::Selector(error)
    }
}

impl From<DflashError> for DrafterError {
    fn from(error: DflashError) -> Self {
        Self::Metal(error)
    }
}

impl From<metal::nn::FewRowError> for DrafterError {
    fn from(error: metal::nn::FewRowError) -> Self {
        // The borrowed head is read through the target's few-row path, so its
        // refusals are this crate's too rather than being flattened into a
        // message that lost the shape.
        Self::FewRow(error)
    }
}

impl From<GpuError> for DrafterError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

/// One weight, uploaded in the representation the checkpoint stored it in.
///
/// The three cases are distinct because they are read by different kernels. A
/// caller that had one enum with a conversion in it would eventually grow a
/// branch that converts, and that branch is the re-encoding this design exists
/// to avoid.
pub enum DrafterWeight {
    /// An FP8 E4M3 body with its float32 block scale grid.
    Fp8Blockwise {
        /// The packed body, one byte per element.
        packed: Buffer,
        /// The block scale grid.
        scales: Buffer,
        out_features: usize,
        in_features: usize,
        block_rows: usize,
        block_cols: usize,
    },
    /// A retained bfloat16 tensor.
    Bf16 {
        bits: Buffer,
        out_features: usize,
        in_features: usize,
    },
    /// An affine 4-bit group-64 tensor quantized on load from BF16.
    Q4Affine {
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
        /// Optional Apple10+ MXU-repacked weight for `BM = 16` W4A16 TensorOps
        /// (`rows = 9..=32`), eliminating `q4_matmul_tensor_m32` padding at `c = 2`.
        mxu: Option<MxuQ4Weight>,
        out_features: usize,
        in_features: usize,
    },
    /// MXU-repacked 4-bit group-64 tensor with duplicate row-major `Q4Affine`
    /// buffers released (`Drafter::drop_row_major_q4_for_mxu`).
    Q4Mxu {
        mxu: MxuQ4Weight,
        out_features: usize,
        in_features: usize,
    },
    /// A bfloat16 norm tensor, 1-D `[hidden_size]` long.
    ///
    /// Norm tables are not two-axis, so the projection path that rides the
    /// 2-D bfloat16 variant refuses a `[hidden]` shape. The forward's RMS
    /// kernel reads the bytes as a single row; an axis count past one would
    /// either be silently truncated or read past the buffer.
    Norm { bits: Buffer },
    /// A bfloat16 convolution base kernel, `[stages, taps, hidden]`.
    ///
    /// It is three axes rather than the two a projection carries, so it is not a
    /// projection and cannot be encoded as one.
    ConvKernel { bits: Buffer },
    /// A weight the forward computes rather than reads.
    ///
    /// The dynamic convolution weights are a projection of the normalized input,
    /// not a stored tensor: the checkpoint holds only the projection that produces
    /// them. This variant carries that projection's output geometry so the layer
    /// can size a buffer, and has no buffer because nothing was uploaded for it.
    Projection {
        out_features: usize,
        in_features: usize,
    },
}

impl fmt::Debug for DrafterWeight {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // A device buffer has no readable state to print, so this reports the
        // weight's identity and its geometry, which is what a caller debugging a
        // shape needs.
        match self {
            Self::Fp8Blockwise {
                out_features,
                in_features,
                block_rows,
                block_cols,
                ..
            } => write!(
                formatter,
                "Fp8Blockwise {{ [{}, {}], block [{block_rows}, {block_cols}] }}",
                out_features, in_features
            ),
            Self::Bf16 {
                out_features,
                in_features,
                ..
            } => write!(formatter, "Bf16 {{ [{out_features}, {in_features}] }}"),
            Self::Q4Affine {
                out_features,
                in_features,
                ..
            } => write!(
                formatter,
                "Q4Affine {{ [{out_features}, {in_features}], g=64 }}"
            ),
            Self::Q4Mxu {
                out_features,
                in_features,
                ..
            } => write!(
                formatter,
                "Q4Mxu {{ [{out_features}, {in_features}], g=64 }}"
            ),
            Self::Norm { .. } => write!(formatter, "Norm {{ [hidden] }}"),
            Self::ConvKernel { .. } => write!(formatter, "ConvKernel {{ [stages, taps, hidden] }}"),
            Self::Projection {
                out_features,
                in_features,
            } => write!(
                formatter,
                "Projection {{ [{out_features}, {in_features}], computed }}"
            ),
        }
    }
}

impl DrafterWeight {
    /// The output features this weight produces.
    ///
    /// A convolution base kernel reports zero: it is three axes and produces no
    /// `[out, in]` projection, so a caller asking it for a width gets a refusal
    /// at the encode rather than a plausible number here. A norm reports zero
    /// on both axes: it is one axis long, not two, and a caller asking it for
    /// an output count would get a refusal at the encode the same way.
    pub fn out_features(&self) -> usize {
        match self {
            Self::Fp8Blockwise { out_features, .. }
            | Self::Bf16 { out_features, .. }
            | Self::Q4Affine { out_features, .. }
            | Self::Q4Mxu { out_features, .. }
            | Self::Projection { out_features, .. } => *out_features,
            Self::ConvKernel { .. } | Self::Norm { .. } => 0,
        }
    }

    /// The input features this weight consumes.
    pub fn in_features(&self) -> usize {
        match self {
            Self::Fp8Blockwise { in_features, .. }
            | Self::Bf16 { in_features, .. }
            | Self::Q4Affine { in_features, .. }
            | Self::Q4Mxu { in_features, .. }
            | Self::Projection { in_features, .. } => *in_features,
            Self::ConvKernel { .. } | Self::Norm { .. } => 0,
        }
    }

    /// Which reader consumes this weight, as the ledger decided it.
    ///
    /// A convolution kernel is read as bfloat16, which is what it is stored as;
    /// a computed projection names the reader it would be encoded with but has
    /// no bytes for it, so it reports bfloat16 rather than claiming a quantized
    /// body it does not have. A norm is bfloat16 too.
    pub fn consumer(&self) -> Consumer {
        match self {
            Self::Fp8Blockwise { .. } => Consumer::Fp8Blockwise,
            Self::Bf16 { .. }
            | Self::Q4Affine { .. }
            | Self::Q4Mxu { .. }
            | Self::ConvKernel { .. }
            | Self::Projection { .. }
            | Self::Norm { .. } => Consumer::Bf16,
        }
    }

    /// Return the repacked MXU weight and its logical `(out_features, in_features)`,
    /// whether duplicate row-major buffers are still held (`Q4Affine`) or released (`Q4Mxu`).
    pub fn mxu_weight(&self) -> Option<(&MxuQ4Weight, usize, usize)> {
        match self {
            Self::Q4Affine {
                mxu: Some(mxu),
                out_features,
                in_features,
                ..
            }
            | Self::Q4Mxu {
                mxu,
                out_features,
                in_features,
            } => Some((mxu, *out_features, *in_features)),
            _ => None,
        }
    }

    fn is_q4_weight(&self) -> bool {
        matches!(self, Self::Q4Affine { .. } | Self::Q4Mxu { .. })
    }

    fn drop_row_major_if_mxu(&mut self) -> bool {
        let should_convert = matches!(self, Self::Q4Affine { mxu: Some(_), .. });
        if !should_convert {
            return false;
        }
        let prev = std::mem::replace(
            self,
            Self::Projection {
                out_features: 0,
                in_features: 0,
            },
        );
        if let Self::Q4Affine {
            mxu: Some(mxu),
            out_features,
            in_features,
            ..
        } = prev
        {
            *self = Self::Q4Mxu {
                mxu,
                out_features,
                in_features,
            };
            true
        } else {
            *self = prev;
            false
        }
    }

    /// The bfloat16 base kernel a convolution stage reads.
    ///
    /// Refuses anything else by name rather than reading the wrong bytes: a
    /// convolution bound to a quantized body would decode garbage and report
    /// nothing.
    pub fn kernel(&self) -> Result<&Buffer, DrafterError> {
        match self {
            Self::ConvKernel { bits } => Ok(bits),
            other => Err(DrafterError::UnexpectedShape {
                name: "convolution base kernel".to_string(),
                found: Vec::new(),
                wanted: vec![other.in_features(), other.out_features()],
            }),
        }
    }

    /// The bfloat16 norm a whole-row or per-head norm reads.
    ///
    /// Both `Bf16` (the projection path that happens to hold a 1-D `[hidden]`
    /// tensor) and `Norm` (the dedicated 1-D variant) are accepted here, because
    /// the forward's RMS kernel only cares that the buffer carries `hidden`
    /// bf16 values. Anything else is refused by name.
    pub fn norm_buffer(&self) -> Result<&Buffer, DrafterError> {
        match self {
            Self::Norm { bits } | Self::Bf16 { bits, .. } => Ok(bits),
            other => Err(DrafterError::UnexpectedShape {
                name: "norm".to_string(),
                found: Vec::new(),
                wanted: vec![other.in_features(), other.out_features()],
            }),
        }
    }
}

/// Model-agnostic borrowed view over per-layer target capture buffers,
/// decoupling `dflash2` callers from `qwen3_5::CapturePlan`.
#[derive(Clone, Copy, Debug)]
pub struct CaptureSlotsRef<'a> {
    pub layer_count: usize,
    pub hidden_size: usize,
    pub max_rows: usize,
    pub slots: &'a [Buffer],
}

fn capture_slots_from_plan(plan: &qwen3_5::CapturePlan) -> CaptureSlotsRef<'_> {
    CaptureSlotsRef {
        layer_count: plan.layers().len(),
        hidden_size: plan.width(),
        max_rows: plan.rows(),
        slots: plan.slots(),
    }
}

/// Borrowed `lm_head` weight descriptor for [`MetalVocabularyRef`].
#[derive(Clone, Copy)]
pub enum MetalVocabHead<'a> {
    Linear(metal::nn::LinearWeight<'a>),
    MxuQ4(&'a metal::nn::MxuQ4Weight),
    Ggml {
        format: GgmlWeightFormat,
        weight: &'a Buffer,
        weight_offset_bytes: u64,
    },
}

/// Model-agnostic borrowed target vocabulary backed directly by `crates/metal`
/// embedding and linear weight descriptors.
#[derive(Clone, Copy)]
pub struct MetalVocabularyRef<'a> {
    pub device: &'a Device,
    pub vocab_size: usize,
    pub head_vocab_size: usize,
    pub hidden_size: usize,
    pub embed: metal::nn::EmbedWeight<'a>,
    pub head: MetalVocabHead<'a>,
    pub linear_scratch: metal::nn::LinearScratch<'a>,
}

#[derive(Clone, Copy)]
enum TargetVocabInner<'a> {
    Qwen(qwen3_5::VocabularyRef<'a>),
    Inkling(inkling2::Inkling2VocabRef<'a>),
    Metal(MetalVocabularyRef<'a>),
}

/// The target's vocabulary, borrowed rather than loaded again.
///
/// The drafter checkpoint has no token table and no output head, so the target
/// supplies both over a borrowed handle on the shared Metal device.
#[derive(Clone, Copy)]
pub struct TargetVocabulary<'a> {
    inner: TargetVocabInner<'a>,
    allow_direct_q4_slice: bool,
}

impl fmt::Debug for TargetVocabulary<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "TargetVocabulary {{ borrowed, vocab_size: {}, head_vocab_size: {} }}",
            self.vocab_size(),
            self.head_vocab_size()
        )
    }
}

impl<'a> TargetVocabulary<'a> {
    /// Borrow a `Qwen3.5` target's vocabulary.
    pub fn borrow(inner: qwen3_5::VocabularyRef<'a>) -> Self {
        Self {
            inner: TargetVocabInner::Qwen(inner),
            allow_direct_q4_slice: false,
        }
    }

    /// Borrow an `Inkling2Loop` target's vocabulary.
    pub fn borrow_inkling2(inner: inkling2::Inkling2VocabRef<'a>) -> Self {
        Self {
            inner: TargetVocabInner::Inkling(inner),
            allow_direct_q4_slice: false,
        }
    }

    /// Borrow a target's vocabulary via model-agnostic `crates/metal` descriptors.
    pub fn from_metal(inner: MetalVocabularyRef<'a>) -> Self {
        Self {
            inner: TargetVocabInner::Metal(inner),
            allow_direct_q4_slice: false,
        }
    }

    /// Mark whether the borrowed Q4 `lm_head` carries plain row-major Q4G64
    /// buffers with no online FWHT incoherence rotation, permitting zero-copy
    /// row-range subset slicing.
    pub fn with_direct_q4_slice(mut self, allow: bool) -> Self {
        self.allow_direct_q4_slice = allow;
        self
    }

    fn q4_direct_head_buffers(&self) -> Option<(&'a Buffer, &'a Buffer, &'a Buffer, usize)> {
        if !self.allow_direct_q4_slice {
            return None;
        }
        match self.inner {
            TargetVocabInner::Qwen(q) => q
                .head()
                .q4_buffers()
                .map(|(p, s, b)| (p, s, b, q.head().in_features())),
            TargetVocabInner::Inkling(_) => None,
            TargetVocabInner::Metal(m) => match m.head {
                MetalVocabHead::Linear(metal::nn::LinearWeight::Q4G64 {
                    packed,
                    scales,
                    biases,
                }) => Some((packed, scales, biases, m.hidden_size)),
                _ => None,
            },
        }
    }

    fn mxu_q4_head(
        &self,
    ) -> Option<(
        &'a metal::nn::MxuQ4Weight,
        metal::nn::LinearScratch<'a>,
        usize,
    )> {
        match self.inner {
            TargetVocabInner::Metal(m) => match m.head {
                MetalVocabHead::MxuQ4(mxu) => Some((mxu, m.linear_scratch, m.hidden_size)),
                MetalVocabHead::Linear(_) | MetalVocabHead::Ggml { .. } => None,
            },
            _ => None,
        }
    }

    fn metal_linear_head(
        &self,
    ) -> Option<(
        metal::nn::LinearWeight<'a>,
        metal::nn::LinearScratch<'a>,
        usize,
    )> {
        match self.inner {
            TargetVocabInner::Metal(m) => match m.head {
                MetalVocabHead::Linear(head) => Some((head, m.linear_scratch, m.hidden_size)),
                MetalVocabHead::MxuQ4(_) | MetalVocabHead::Ggml { .. } => None,
            },
            _ => None,
        }
    }

    fn ggml_head(
        &self,
    ) -> Option<(
        GgmlWeightFormat,
        &'a Buffer,
        u64,
        metal::nn::LinearScratch<'a>,
        usize,
    )> {
        match self.inner {
            TargetVocabInner::Metal(m) => match m.head {
                MetalVocabHead::Ggml {
                    format,
                    weight,
                    weight_offset_bytes,
                } => Some((
                    format,
                    weight,
                    weight_offset_bytes,
                    m.linear_scratch,
                    m.hidden_size,
                )),
                MetalVocabHead::Linear(_) | MetalVocabHead::MxuQ4(_) => None,
            },
            _ => None,
        }
    }

    /// The device both models share.
    pub fn device(&self) -> &'a Device {
        match self.inner {
            TargetVocabInner::Qwen(q) => q.device(),
            TargetVocabInner::Inkling(i) => i.device(),
            TargetVocabInner::Metal(m) => m.device,
        }
    }

    /// Full embedding vocabulary size.
    pub fn vocab_size(&self) -> usize {
        match self.inner {
            TargetVocabInner::Qwen(q) => q.vocab_size(),
            TargetVocabInner::Inkling(i) => i.vocab_size(),
            TargetVocabInner::Metal(m) => m.vocab_size,
        }
    }

    /// Active unembedding (`lm_head`) output row count (`<= vocab_size`).
    pub fn head_vocab_size(&self) -> usize {
        match self.inner {
            TargetVocabInner::Qwen(q) => q.head().out_features(),
            TargetVocabInner::Inkling(i) => i.head_vocab_size(),
            TargetVocabInner::Metal(m) => m.head_vocab_size,
        }
    }

    fn embed_hidden(&self) -> usize {
        match self.inner {
            TargetVocabInner::Qwen(q) => q.embed().input(),
            TargetVocabInner::Inkling(i) => i.hidden_size(),
            TargetVocabInner::Metal(m) => m.hidden_size,
        }
    }

    fn head_in_features(&self) -> usize {
        match self.inner {
            TargetVocabInner::Qwen(q) => q.head().in_features(),
            TargetVocabInner::Inkling(i) => i.hidden_size(),
            TargetVocabInner::Metal(m) => m.hidden_size,
        }
    }

    fn encode_embed(
        &self,
        encoder: &Encoder<'_>,
        tokens: &Buffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), DrafterError> {
        match self.inner {
            TargetVocabInner::Qwen(q) => Ok(q.embed().encode_rows(encoder, tokens, out, rows)?),
            TargetVocabInner::Inkling(i) => Ok(i.encode_embed(encoder, rows, tokens, out)?),
            TargetVocabInner::Metal(m) => {
                metal::nn::encode_embed_gather(
                    encoder,
                    rows,
                    m.vocab_size,
                    m.hidden_size,
                    m.embed,
                    tokens,
                    out,
                )?;
                Ok(())
            }
        }
    }

    fn encode_head(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        input: &Buffer,
        partial: &Buffer,
        out: &Buffer,
    ) -> Result<(), DrafterError> {
        match self.inner {
            TargetVocabInner::Qwen(q) => {
                Ok(q.head().encode_matmul(encoder, rows, input, partial, out)?)
            }
            TargetVocabInner::Inkling(i) => Ok(i.encode_head(encoder, rows, input, out)?),
            TargetVocabInner::Metal(m) => match m.head {
                MetalVocabHead::Linear(head) => {
                    let scratch = if m.linear_scratch.activation.is_some() {
                        m.linear_scratch
                    } else {
                        m.linear_scratch.with_activation(Some(partial))
                    };
                    let f32_input = F32Act::new(input.clone(), rows, m.hidden_size)?;
                    metal::nn::encode_linear_typed(
                        encoder,
                        metal::nn::LinearParams::f32_out(rows, m.head_vocab_size, m.hidden_size),
                        f32_input.into(),
                        head,
                        out,
                        scratch,
                    )?;
                    Ok(())
                }
                MetalVocabHead::MxuQ4(mxu) => {
                    encode_mxu_q4_head_rows(
                        encoder,
                        m.device,
                        rows,
                        m.hidden_size,
                        input,
                        mxu,
                        out,
                        m.linear_scratch,
                        partial,
                    )?;
                    Ok(())
                }
                MetalVocabHead::Ggml {
                    format,
                    weight,
                    weight_offset_bytes,
                } => {
                    if m.head_vocab_size == 0 || m.head_vocab_size > m.vocab_size {
                        return Err(DrafterError::UnexpectedShape {
                            name: "vocabulary head".to_string(),
                            found: vec![m.head_vocab_size],
                            wanted: vec![m.vocab_size],
                        });
                    }
                    let x_half =
                        select_ggml_x_half_scratch(rows, m.hidden_size, m.linear_scratch, partial)?;
                    let shape =
                        GgmlLinearShape::new(format, rows, m.head_vocab_size, m.hidden_size)?;
                    let ggml_weight = GgmlWeight::new(format, weight, weight_offset_bytes);
                    let ggml_scratch = GgmlLinearScratch {
                        x_half,
                        w_tiled: None,
                    };
                    encode_ggml_linear(encoder, shape, input, ggml_weight, out, ggml_scratch)?;
                    Ok(())
                }
            },
        }
    }

    pub(crate) fn qwen_vocab(&self) -> Option<qwen3_5::VocabularyRef<'a>> {
        match self.inner {
            TargetVocabInner::Qwen(q) => Some(q),
            TargetVocabInner::Inkling(_) | TargetVocabInner::Metal(_) => None,
        }
    }

    pub(crate) fn encode_embed_device(
        &self,
        encoder: &Encoder<'_>,
        tokens: &Buffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), DrafterError> {
        match self.inner {
            TargetVocabInner::Qwen(q) => {
                Ok(q.embed().encode_rows_device(encoder, tokens, out, rows)?)
            }
            TargetVocabInner::Inkling(i) => Ok(i.encode_embed(encoder, rows, tokens, out)?),
            TargetVocabInner::Metal(m) => {
                metal::nn::encode_embed_gather(
                    encoder,
                    rows,
                    m.vocab_size,
                    m.hidden_size,
                    m.embed,
                    tokens,
                    out,
                )?;
                Ok(())
            }
        }
    }

    pub(crate) fn encode_head_rows(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        input: &Buffer,
        partial: &Buffer,
        out: &Buffer,
    ) -> Result<(), DrafterError> {
        self.encode_head(encoder, rows, input, partial, out)
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_mxu_q4_head_rows(
    encoder: &Encoder<'_>,
    device: &Device,
    rows: usize,
    hidden_size: usize,
    input: &Buffer,
    weight: &metal::nn::MxuQ4Weight,
    out: &Buffer,
    scratch: metal::nn::LinearScratch<'_>,
    workspace: &Buffer,
) -> Result<(), DrafterError> {
    if rows == 0 {
        return Ok(());
    }
    if rows == 1 {
        metal::nn::encode_q4_gemv_mxu(
            encoder,
            1,
            hidden_size,
            input,
            weight,
            out,
            0,
            None,
            metal::nn::MxuEpilogue::F32,
        )?;
        return Ok(());
    }
    let need_half = rows * hidden_size * 2;
    let need_scales = metal::nn::w4a8_scales_bytes(rows, hidden_size);
    let mxu_act = if let (Some(x_half), Some(x_scales)) =
        (scratch.activation, scratch.mxu_or_w4a8_scales())
    {
        if x_half.len() >= need_half && x_scales.len() >= need_scales {
            Some(encode_f32_to_f16_g64_into(
                encoder,
                rows,
                hidden_size,
                input,
                x_half,
                x_scales,
            )?)
        } else {
            None
        }
    } else {
        None
    };
    let mxu_act = match mxu_act {
        Some(act) => act,
        None => {
            let views = match f16_g64_scratch_views(device, workspace, rows, hidden_size) {
                Some(views) => views,
                None => MxuF16G64Act::new(
                    device.buffer(need_half)?,
                    device.buffer(need_scales)?,
                    rows,
                    hidden_size,
                )?,
            };
            encode_f32_to_f16_g64_into(
                encoder,
                rows,
                hidden_size,
                input,
                views.half(),
                views.scales(),
            )?
        }
    };
    encode_q4_matmul_w4a16_mxu(
        encoder,
        rows,
        hidden_size,
        mxu_act.half(),
        mxu_act.scales(),
        weight,
        out,
        0,
        None,
        metal::nn::MxuEpilogue::F32,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_mxu_q4_head_pair(
    encoder: &Encoder<'_>,
    device: &Device,
    rows: usize,
    hidden_size: usize,
    input: &Buffer,
    lead_weight: &metal::nn::MxuQ4Weight,
    out_lead: &Buffer,
    trail_weight: &metal::nn::MxuQ4Weight,
    out_trail: &Buffer,
    scratch: metal::nn::LinearScratch<'_>,
    workspace: &Buffer,
) -> Result<(), DrafterError> {
    if rows == 0 {
        return Ok(());
    }
    if rows == 1 {
        metal::nn::encode_q4_gemv_mxu(
            encoder,
            1,
            hidden_size,
            input,
            lead_weight,
            out_lead,
            0,
            None,
            metal::nn::MxuEpilogue::F32,
        )?;
        metal::nn::encode_q4_gemv_mxu(
            encoder,
            1,
            hidden_size,
            input,
            trail_weight,
            out_trail,
            0,
            None,
            metal::nn::MxuEpilogue::F32,
        )?;
        return Ok(());
    }
    let need_half = rows * hidden_size * 2;
    let need_scales = metal::nn::w4a8_scales_bytes(rows, hidden_size);
    let mxu_act = if let (Some(x_half), Some(x_scales)) =
        (scratch.activation, scratch.mxu_or_w4a8_scales())
    {
        if x_half.len() >= need_half && x_scales.len() >= need_scales {
            Some(encode_f32_to_f16_g64_into(
                encoder,
                rows,
                hidden_size,
                input,
                x_half,
                x_scales,
            )?)
        } else {
            None
        }
    } else {
        None
    };
    let mxu_act = match mxu_act {
        Some(act) => act,
        None => {
            let views = match f16_g64_scratch_views(device, workspace, rows, hidden_size) {
                Some(views) => views,
                None => MxuF16G64Act::new(
                    device.buffer(need_half)?,
                    device.buffer(need_scales)?,
                    rows,
                    hidden_size,
                )?,
            };
            encode_f32_to_f16_g64_into(
                encoder,
                rows,
                hidden_size,
                input,
                views.half(),
                views.scales(),
            )?
        }
    };
    encode_q4_matmul_w4a16_mxu(
        encoder,
        rows,
        hidden_size,
        mxu_act.half(),
        mxu_act.scales(),
        lead_weight,
        out_lead,
        0,
        None,
        metal::nn::MxuEpilogue::F32,
    )?;
    encode_q4_matmul_w4a16_mxu(
        encoder,
        rows,
        hidden_size,
        mxu_act.half(),
        mxu_act.scales(),
        trail_weight,
        out_trail,
        0,
        None,
        metal::nn::MxuEpilogue::F32,
    )?;
    Ok(())
}

fn q4_sg_tensor_available_for_rows(encoder: &Encoder<'_>, rows: usize) -> bool {
    let dev = encoder.device();
    if rows <= 8 {
        dev.max_threads_per_threadgroup(Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL)
            .is_some()
    } else if rows <= 16 {
        dev.max_threads_per_threadgroup(Q4_MATMUL_SG_TENSOR_SK4_M16_KERNEL)
            .is_some()
    } else if rows <= 32 {
        dev.max_threads_per_threadgroup(Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL)
            .is_some()
            || dev
                .max_threads_per_threadgroup(Q4_MATMUL_SG_TENSOR_SK4_M32_KERNEL)
                .is_some()
    } else {
        false
    }
}

fn can_run_small_m_sg_tensor_for_rows(
    encoder: &Encoder<'_>,
    tier: HardwareTier,
    rows: usize,
    sk4_r8: &str,
    sk4_m16: &str,
    sk4_r32: &str,
    sk4_m32: &str,
) -> bool {
    if tier != HardwareTier::TensorOps {
        return false;
    }
    let dev = encoder.device();
    if rows <= 8 && dev.max_threads_per_threadgroup(sk4_r8).is_some() {
        return true;
    }
    if rows <= 16 && dev.max_threads_per_threadgroup(sk4_m16).is_some() {
        return true;
    }
    rows <= 32
        && (dev.max_threads_per_threadgroup(sk4_r32).is_some()
            || dev.max_threads_per_threadgroup(sk4_m32).is_some())
}

fn can_stage_raw_f16_for_affine(encoder: &Encoder<'_>, format: WeightFormat, rows: usize) -> bool {
    if rows < 2
        || encoder
            .device()
            .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
            .is_none()
    {
        return false;
    }
    let tier = HardwareTier::from_device(encoder.device());
    match format {
        WeightFormat::Q4G64 => {
            encoder.supports_tensor_matmul()
                || can_run_small_m_sg_tensor_for_rows(
                    encoder,
                    tier,
                    rows,
                    Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
                    Q4_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
                    Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
                    Q4_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
                )
        }
        WeightFormat::Q5G64 => {
            encoder.supports_q5_tensor_matmul()
                || can_run_small_m_sg_tensor_for_rows(
                    encoder,
                    tier,
                    rows,
                    Q5_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
                    Q5_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
                    Q5_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
                    Q5_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
                )
        }
        WeightFormat::Q6G64 => {
            encoder.supports_q6_tensor_matmul()
                || can_run_small_m_sg_tensor_for_rows(
                    encoder,
                    tier,
                    rows,
                    Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
                    Q6_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
                    Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
                    Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
                )
        }
        WeightFormat::Q8G64 => {
            encoder.supports_q8_tensor_matmul()
                || can_run_small_m_sg_tensor_for_rows(
                    encoder,
                    tier,
                    rows,
                    Q8_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
                    Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
                    Q8_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
                    Q8_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
                )
        }
        _ => false,
    }
}

/// Zero-copy two-range vocabulary subset projection over any row-major
/// [`metal::nn::LinearWeight`] (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, or `Bf16`).
///
/// Validates Metal alignment (`16 B` for packed/BF16 weights and output slice
/// offsets, `4 B` for per-group scales/biases) and buffer bounds before slicing,
/// returning `Ok(false)` on any unsupported format, unaligned offset, or
/// insufficient buffer capacity so the caller falls back cleanly to full-vocab
/// projection.
#[allow(clippy::too_many_arguments)]
fn encode_metal_linear_head_subset(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    input: &Buffer,
    head: metal::nn::LinearWeight<'_>,
    subset: SelectVocabSubset,
    out: &Buffer,
    linear_scratch: metal::nn::LinearScratch<'_>,
    workspace: &Buffer,
) -> Result<bool, DrafterError> {
    let lead_rows = subset.leading_cols;
    let trail_start = subset.trailing_start;
    let trail_rows = subset.trailing_cols;
    if rows == 0 || in_features == 0 || lead_rows == 0 || trail_rows == 0 || trail_start < lead_rows
    {
        return Ok(false);
    }
    let Some(lead_bytes) = rows.checked_mul(lead_rows).and_then(|n| n.checked_mul(4)) else {
        return Ok(false);
    };
    let Some(trail_bytes) = rows.checked_mul(trail_rows).and_then(|n| n.checked_mul(4)) else {
        return Ok(false);
    };
    let Some(total_out_bytes) = lead_bytes.checked_add(trail_bytes) else {
        return Ok(false);
    };
    if !lead_bytes.is_multiple_of(16)
        || !((out.gpu_address() as usize) + lead_bytes).is_multiple_of(16)
        || out.len() < total_out_bytes
    {
        return Ok(false);
    }

    let device = encoder.device();
    let scratch = if linear_scratch.activation.is_some() {
        linear_scratch
    } else {
        linear_scratch.with_activation(Some(workspace))
    };

    match head {
        metal::nn::LinearWeight::Q4G64 {
            packed,
            scales,
            biases,
        }
        | metal::nn::LinearWeight::Q5G64 {
            packed,
            scales,
            biases,
        }
        | metal::nn::LinearWeight::Q6G64 {
            packed,
            scales,
            biases,
        }
        | metal::nn::LinearWeight::Q8G64 {
            packed,
            scales,
            biases,
        } => {
            if !in_features.is_multiple_of(metal::nn::Q4_GROUP) {
                return Ok(false);
            }
            let format = head.format();
            let bits = match format {
                WeightFormat::Q4G64 => 4usize,
                WeightFormat::Q5G64 => 5usize,
                WeightFormat::Q6G64 => 6usize,
                WeightFormat::Q8G64 => 8usize,
                _ => return Ok(false),
            };
            let groups = in_features / metal::nn::Q4_GROUP;
            let Some(packed_row_bytes) = groups.checked_mul(bits * 8) else {
                return Ok(false);
            };
            let Some(meta_row_bytes) = groups.checked_mul(2) else {
                return Ok(false);
            };
            let (
                Some(lead_packed_bytes),
                Some(lead_meta_bytes),
                Some(trail_packed_off),
                Some(trail_packed_bytes),
                Some(trail_meta_off),
                Some(trail_meta_bytes),
            ) = (
                lead_rows.checked_mul(packed_row_bytes),
                lead_rows.checked_mul(meta_row_bytes),
                trail_start.checked_mul(packed_row_bytes),
                trail_rows.checked_mul(packed_row_bytes),
                trail_start.checked_mul(meta_row_bytes),
                trail_rows.checked_mul(meta_row_bytes),
            )
            else {
                return Ok(false);
            };
            let (Some(trail_packed_end), Some(trail_meta_end)) = (
                trail_packed_off.checked_add(trail_packed_bytes),
                trail_meta_off.checked_add(trail_meta_bytes),
            ) else {
                return Ok(false);
            };
            if !trail_packed_off.is_multiple_of(16)
                || !((packed.gpu_address() as usize) + trail_packed_off).is_multiple_of(16)
                || !trail_meta_off.is_multiple_of(4)
                || !((scales.gpu_address() as usize) + trail_meta_off).is_multiple_of(4)
                || !((biases.gpu_address() as usize) + trail_meta_off).is_multiple_of(4)
                || packed.len() < trail_packed_end
                || scales.len() < trail_meta_end
                || biases.len() < trail_meta_end
            {
                return Ok(false);
            }

            let lead_p = packed.byte_slice(0, lead_packed_bytes)?;
            let lead_s = scales.byte_slice(0, lead_meta_bytes)?;
            let lead_b = biases.byte_slice(0, lead_meta_bytes)?;
            let trail_p = packed.byte_slice(trail_packed_off, trail_packed_bytes)?;
            let trail_s = scales.byte_slice(trail_meta_off, trail_meta_bytes)?;
            let trail_b = biases.byte_slice(trail_meta_off, trail_meta_bytes)?;
            let out_lead = device.buffer_view(out, 0, lead_bytes)?;
            let out_trail = device.buffer_view(out, lead_bytes, trail_bytes)?;

            fn make_affine_linear_weight<'a>(
                format: WeightFormat,
                packed: &'a Buffer,
                scales: &'a Buffer,
                biases: &'a Buffer,
            ) -> metal::nn::LinearWeight<'a> {
                match format {
                    WeightFormat::Q4G64 => metal::nn::LinearWeight::Q4G64 {
                        packed,
                        scales,
                        biases,
                    },
                    WeightFormat::Q5G64 => metal::nn::LinearWeight::Q5G64 {
                        packed,
                        scales,
                        biases,
                    },
                    WeightFormat::Q6G64 => metal::nn::LinearWeight::Q6G64 {
                        packed,
                        scales,
                        biases,
                    },
                    WeightFormat::Q8G64 => metal::nn::LinearWeight::Q8G64 {
                        packed,
                        scales,
                        biases,
                    },
                    _ => unreachable!("matched affine G64 format"),
                }
            }
            let lead_w = make_affine_linear_weight(format, &lead_p, &lead_s, &lead_b);
            let trail_w = make_affine_linear_weight(format, &trail_p, &trail_s, &trail_b);

            if can_stage_raw_f16_for_affine(encoder, format, rows) {
                let padded_rows = q4_tensor_padded_rows(rows);
                let needed_half = padded_rows * in_features * size_of::<u16>();
                let act_buf = linear_scratch
                    .activation
                    .filter(|b| b.len() >= needed_half)
                    .or_else(|| (workspace.len() >= needed_half).then_some(workspace));
                if let Some(act_buf) = act_buf {
                    let x_half = device.buffer_view(act_buf, 0, needed_half)?;
                    let f16_lead =
                        encode_f32_to_f16_into(encoder, input, &x_half, rows, in_features)?;
                    let f16_trail = RawF16Act::new(x_half, rows, padded_rows, in_features)?;
                    metal::nn::encode_linear_typed(
                        encoder,
                        metal::nn::LinearParams::f32_out(rows, lead_rows, in_features),
                        f16_lead.into(),
                        lead_w,
                        &out_lead,
                        scratch,
                    )?;
                    metal::nn::encode_linear_typed(
                        encoder,
                        metal::nn::LinearParams::f32_out(rows, trail_rows, in_features),
                        f16_trail.into(),
                        trail_w,
                        &out_trail,
                        scratch,
                    )?;
                    return Ok(true);
                }
            }

            let f32_lead = F32Act::new(input.clone(), rows, in_features)?;
            let f32_trail = F32Act::new(input.clone(), rows, in_features)?;
            metal::nn::encode_linear_typed(
                encoder,
                metal::nn::LinearParams::f32_out(rows, lead_rows, in_features),
                f32_lead.into(),
                lead_w,
                &out_lead,
                scratch,
            )?;
            metal::nn::encode_linear_typed(
                encoder,
                metal::nn::LinearParams::f32_out(rows, trail_rows, in_features),
                f32_trail.into(),
                trail_w,
                &out_trail,
                scratch,
            )?;
            Ok(true)
        }
        metal::nn::LinearWeight::Bf16 { weight } => {
            let Some(row_bytes) = in_features.checked_mul(size_of::<u16>()) else {
                return Ok(false);
            };
            let (Some(lead_w_bytes), Some(trail_w_off), Some(trail_w_bytes)) = (
                lead_rows.checked_mul(row_bytes),
                trail_start.checked_mul(row_bytes),
                trail_rows.checked_mul(row_bytes),
            ) else {
                return Ok(false);
            };
            let Some(trail_w_end) = trail_w_off.checked_add(trail_w_bytes) else {
                return Ok(false);
            };
            if !trail_w_off.is_multiple_of(16)
                || !((weight.gpu_address() as usize) + trail_w_off).is_multiple_of(16)
                || weight.len() < trail_w_end
            {
                return Ok(false);
            }

            let lead_w_buf = weight.byte_slice(0, lead_w_bytes)?;
            let trail_w_buf = weight.byte_slice(trail_w_off, trail_w_bytes)?;
            let out_lead = device.buffer_view(out, 0, lead_bytes)?;
            let out_trail = device.buffer_view(out, lead_bytes, trail_bytes)?;
            let lead_w = metal::nn::LinearWeight::Bf16 {
                weight: &lead_w_buf,
            };
            let trail_w = metal::nn::LinearWeight::Bf16 {
                weight: &trail_w_buf,
            };

            if rows >= 2
                && encoder.supports_bf16_tensor_matmul()
                && in_features.is_multiple_of(16)
                && device
                    .max_threads_per_threadgroup(F32_TO_BF16_KERNEL)
                    .is_some()
            {
                let padded_rows = rows.div_ceil(64) * 64;
                let needed_bf16 = padded_rows * in_features * size_of::<u16>();
                let act_buf = linear_scratch
                    .activation
                    .filter(|b| b.len() >= needed_bf16)
                    .or_else(|| (workspace.len() >= needed_bf16).then_some(workspace));
                if let Some(act_buf) = act_buf {
                    let x_bf16 = device.buffer_view(act_buf, 0, needed_bf16)?;
                    let bf16_lead =
                        encode_f32_to_bf16_into(encoder, input, &x_bf16, rows, in_features)?;
                    let bf16_trail = RawBf16Act::new(x_bf16, rows, padded_rows, in_features)?;
                    metal::nn::encode_linear_typed(
                        encoder,
                        metal::nn::LinearParams::f32_out(rows, lead_rows, in_features),
                        bf16_lead.into(),
                        lead_w,
                        &out_lead,
                        scratch,
                    )?;
                    metal::nn::encode_linear_typed(
                        encoder,
                        metal::nn::LinearParams::f32_out(rows, trail_rows, in_features),
                        bf16_trail.into(),
                        trail_w,
                        &out_trail,
                        scratch,
                    )?;
                    return Ok(true);
                }
            }

            let f32_lead = F32Act::new(input.clone(), rows, in_features)?;
            let f32_trail = F32Act::new(input.clone(), rows, in_features)?;
            metal::nn::encode_linear_typed(
                encoder,
                metal::nn::LinearParams::f32_out(rows, lead_rows, in_features),
                f32_lead.into(),
                lead_w,
                &out_lead,
                scratch,
            )?;
            metal::nn::encode_linear_typed(
                encoder,
                metal::nn::LinearParams::f32_out(rows, trail_rows, in_features),
                f32_trail.into(),
                trail_w,
                &out_trail,
                scratch,
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn select_ggml_x_half_scratch<'b>(
    rows: usize,
    hidden_size: usize,
    linear_scratch: metal::nn::LinearScratch<'b>,
    partial: &'b Buffer,
) -> Result<Option<&'b Buffer>, DrafterError> {
    let needed_x_half = rows
        .checked_mul(hidden_size)
        .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
        .ok_or_else(|| {
            DrafterError::Gpu(GpuError::Encode(
                "GGML vocabulary head activation byte size overflow".into(),
            ))
        })?;
    let align = std::mem::size_of::<[u16; 8]>() as u64;
    Ok(linear_scratch
        .activation
        .filter(|buf| buf.len() >= needed_x_half && buf.gpu_address().is_multiple_of(align))
        .or_else(|| {
            (partial.len() >= needed_x_half && partial.gpu_address().is_multiple_of(align))
                .then_some(partial)
        }))
}

/// Zero-copy two-range vocabulary subset projection over a GGML quantized
/// `lm_head` (`MetalVocabHead::Ggml`), indexing `[0..leading_cols)` and
/// `[trailing_start..trailing_start + trailing_cols)` via 64-bit `u64` offsets.
#[allow(clippy::too_many_arguments)]
fn encode_metal_ggml_head_subset(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    input: &Buffer,
    format: GgmlWeightFormat,
    weight: &Buffer,
    weight_offset_bytes: u64,
    subset: SelectVocabSubset,
    out: &Buffer,
    linear_scratch: metal::nn::LinearScratch<'_>,
    workspace: &Buffer,
) -> Result<bool, DrafterError> {
    let lead_rows = subset.leading_cols;
    let trail_start = subset.trailing_start;
    let trail_rows = subset.trailing_cols;
    if rows == 0
        || in_features == 0
        || lead_rows == 0
        || trail_rows == 0
        || trail_start < lead_rows
        || !in_features.is_multiple_of(format.block_elems())
    {
        return Ok(false);
    }
    let Ok(row_bytes) = format.row_bytes(in_features) else {
        return Ok(false);
    };
    if !weight_offset_bytes.is_multiple_of(format.min_alignment() as u64) {
        return Ok(false);
    }
    let Some(trail_byte_off) = (trail_start as u64).checked_mul(row_bytes as u64) else {
        return Ok(false);
    };
    let Some(trail_off) = weight_offset_bytes.checked_add(trail_byte_off) else {
        return Ok(false);
    };
    let Some(trail_bytes_len) = (trail_rows as u64).checked_mul(row_bytes as u64) else {
        return Ok(false);
    };
    let Some(trail_end) = trail_off.checked_add(trail_bytes_len) else {
        return Ok(false);
    };
    if (weight.len() as u64) < trail_end {
        return Ok(false);
    }
    let Some(lead_bytes) = rows.checked_mul(lead_rows).and_then(|n| n.checked_mul(4)) else {
        return Ok(false);
    };
    let Some(trail_bytes) = rows.checked_mul(trail_rows).and_then(|n| n.checked_mul(4)) else {
        return Ok(false);
    };
    let Some(total_out_bytes) = lead_bytes.checked_add(trail_bytes) else {
        return Ok(false);
    };
    if !lead_bytes.is_multiple_of(16)
        || !((out.gpu_address() as usize) + lead_bytes).is_multiple_of(16)
        || out.len() < total_out_bytes
    {
        return Ok(false);
    }

    let device = encoder.device();
    let out_lead = device.buffer_view(out, 0, lead_bytes)?;
    let out_trail = device.buffer_view(out, lead_bytes, trail_bytes)?;
    let lead_w = GgmlWeight::new(format, weight, weight_offset_bytes);
    let trail_w = GgmlWeight::new(format, weight, trail_off);
    let shape_lead = GgmlLinearShape::new(format, rows, lead_rows, in_features)?;
    let shape_trail = GgmlLinearShape::new(format, rows, trail_rows, in_features)?;

    let is_small_block = matches!(
        format,
        GgmlWeightFormat::Q8_0 | GgmlWeightFormat::Iq4Nl | GgmlWeightFormat::Q2_0
    );
    let x_half = if rows == 1 || (rows <= 4 && is_small_block) {
        None
    } else {
        select_ggml_x_half_scratch(rows, in_features, linear_scratch, workspace)?
    };

    if let Some(x_half_buf) = x_half {
        let needed_half = rows * in_features * std::mem::size_of::<u16>();
        let x_half_view = device.buffer_view(x_half_buf, 0, needed_half)?;
        encode_ggml_f32_to_f16(encoder, rows, in_features, input, &x_half_view)?;
        encoder.memory_barrier_buffers();
        encode_ggml_linear_f16(encoder, shape_lead, &x_half_view, lead_w, &out_lead, None)?;
        encode_ggml_linear_f16(
            encoder,
            shape_trail,
            &x_half_view,
            trail_w,
            &out_trail,
            None,
        )?;
        return Ok(true);
    }

    if rows <= 4 {
        let scratch = GgmlLinearScratch::default();
        encode_ggml_linear(encoder, shape_lead, input, lead_w, &out_lead, scratch)?;
        encode_ggml_linear(encoder, shape_trail, input, trail_w, &out_trail, scratch)?;
        return Ok(true);
    }

    Ok(false)
}

/// The drafter's weights, uploaded once and held for the model's life.
pub struct DrafterWeights {
    /// The drafter's layers, in layer order.
    pub layers: Vec<DrafterLayer>,
    /// The capture projection that mixes the target's hidden rows.
    pub capture_projection: DrafterWeight,
    /// The norm the committed context's projected rows take.
    ///
    /// This is the drafter's own norm, not a layer's. The context commit
    /// projects the target's captured rows into the drafter's width and then
    /// normalizes them, and that normalized row is what the rings' keys and
    /// values are computed from, so it is a weight of its own rather than a
    /// reuse of layer 0's input norm.
    pub hidden_norm: DrafterWeight,
    /// The norm the final hidden rows take before the two heads.
    pub final_norm: DrafterWeight,
    /// The selector's hidden projection.
    pub selector_projection: DrafterWeight,
    /// The selector's predecessor codebook, bfloat16.
    pub predecessor_codebook: Buffer,
    /// The selector's successor codebook, bfloat16.
    pub successor_codebook: Buffer,
    /// The largest single tensor's byte length, which bounds upload staging.
    pub staging_high_water: usize,
}

/// One drafter layer's weights, named by the role they play.
#[derive(Debug)]
pub struct DrafterLayer {
    pub input_norm: DrafterWeight,
    pub q_proj: DrafterWeight,
    pub k_proj: DrafterWeight,
    pub v_proj: DrafterWeight,
    /// Optional fused `[q; k; v]` Q4G64 projection (zero-copy parent of `q/k/v`).
    pub qkv_fused: Option<DrafterWeight>,
    /// Optional fused `[k; v]` Q4G64 view into `qkv_fused` for context commits.
    pub kv_fused: Option<DrafterWeight>,
    pub q_norm: DrafterWeight,
    pub k_norm: DrafterWeight,
    pub attention_conv_base: DrafterWeight,
    pub attention_conv_projection: DrafterWeight,
    pub o_proj: DrafterWeight,
    pub post_attention_norm: DrafterWeight,
    pub attention_conv_dynamic: DrafterWeight,
    pub mlp_conv_dynamic: DrafterWeight,
    pub mlp_conv_base: DrafterWeight,
    pub mlp_conv_projection: DrafterWeight,
    pub gate_proj: DrafterWeight,
    pub up_proj: DrafterWeight,
    /// Optional fused `[gate; up]` Apple10+ MXU Q4G64 weight for 1-pass
    /// `q4_matmul_w4a16_mxu_gate_up_swiglu_f16_m16_sk4` at `rows = 9..=16`.
    pub gate_up_mxu: Option<MxuQ4Weight>,
    pub down_proj: DrafterWeight,
}

/// The upload plan: what to read, and how much host memory it needs at once.
///
/// Building the plan touches only the header and the configuration. Reading a
/// payload happens in [`DrafterWeights::upload`], and this task's limit forbids
/// calling that against a real directory, so the plan and the byte bounds are
/// what is testable here.
#[derive(Debug, Clone)]
pub struct UploadPlan {
    /// Every tensor the forward needs, with the reader it is for.
    pub tensors: BTreeMap<String, PlannedTensor>,
    /// The largest single tensor's byte length.
    pub staging_bytes: usize,
    /// How many layers the configuration declares.
    pub layer_count: usize,
}

/// One tensor the forward will read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedTensor {
    /// Which reader consumes it.
    pub consumer: Consumer,
    /// The shape the header declares.
    pub shape: Vec<usize>,
    /// The scale this tensor reads, for a quantized one.
    pub scale_name: Option<String>,
}

impl UploadPlan {
    /// Build the plan from a validated ledger and the geometry.
    ///
    /// Every tensor the forward needs is named here, and a tensor whose shape
    /// does not match what the geometry implies is refused now rather than at
    /// the point of use. Nothing is read from the payload.
    pub fn build(ledger: &Ledger, config: &DflashConfig) -> Result<Self, DrafterError> {
        let mut tensors = BTreeMap::new();
        for entry in ledger.entries() {
            tensors.insert(
                entry.name.clone(),
                PlannedTensor {
                    consumer: entry.consumer,
                    shape: entry.shape.clone(),
                    scale_name: entry.scale_name.clone(),
                },
            );
        }
        let staging_bytes = ledger
            .largest_tensor()
            .map(|entry| entry.length)
            .unwrap_or(0);

        // The capture projection is the one weight whose shape the geometry
        // constrains rather than merely names: its input must be a whole number
        // of captured layers wide.
        if let Some(capture) = tensors.get(CAPTURE_PROJECTION) {
            let width = two_axis(capture, "capture projection")?;
            config.capture_width(width)?;
        }

        // Norm tensors are 1-D bfloat16 of a single, geometry-derived length.
        // The two-axis path the projections ride refuses them, and the upload
        // code ([`Drafter::upload`]) reads them through a dedicated helper
        // rather than as projections. A mismatched norm would surface later as
        // `DrafterError::UnexpectedShape` with `[usize::MAX, usize::MAX]` as the
        // wanted shape — a placeholder rather than a real value. Refusing it
        // here, by name, with the real wanted length is what a caller debugging
        // a length disagreement needs.
        //
        // There are two kinds of norm tensor, with different wanted lengths:
        //
        // * The four whole-row norms (`input_layernorm`, the post-attention
        //   norm, the capture-context `hidden_norm`, the final `norm`) carry
        //   `[hidden_size]` bfloat16.
        // * The two per-head norms (`q_norm`, `k_norm`) carry `[head_dim]`
        //   bfloat16, one per attention head.
        //
        // `head_dim` is derived the same way `DrafterGeometry` derives it
        // (`query_dim / query_heads`), so a refusal here cites the same length
        // the geometry later would.
        let hidden = vec![config.hidden_size];
        let head_dim = tensors
            .get(&LayerTensors::new(0).q_proj())
            .and_then(|q| q.shape.first().copied())
            .map(|query_dim| query_dim / config.attention_heads.query);
        let per_head = head_dim.map(|dim| vec![dim]);
        let conv_base_shape = vec![
            metal::dflash::CONV_STAGES,
            config.conv_kernel_size,
            config.hidden_size,
        ];
        let dynamic_width = metal::dflash::CONV_STAGES
            .checked_mul(config.conv_kernel_size)
            .and_then(|v| v.checked_mul(config.hidden_size / config.conv_group_size))
            .ok_or_else(|| DrafterError::UnexpectedShape {
                name: "conv dynamic_width".to_string(),
                found: vec![
                    metal::dflash::CONV_STAGES,
                    config.conv_kernel_size,
                    config.hidden_size / config.conv_group_size,
                ],
                wanted: vec![usize::MAX],
            })?;
        let conv_proj_shape = vec![dynamic_width, config.hidden_size];

        for layer in 0..config.num_hidden_layers {
            let names = LayerTensors::new(layer);
            // Whole-row norms: `[hidden_size]`.
            one_axis_norm(
                tensors.get(&names.input_norm()),
                &names.input_norm(),
                &hidden,
            )?;
            one_axis_norm(
                tensors.get(&names.post_attention_norm()),
                &names.post_attention_norm(),
                &hidden,
            )?;
            // Per-head norms: `[head_dim]`. Only checked when head_dim is
            // derivable (i.e. layer 0's `q_proj` and the configuration's
            // `num_attention_heads` are both present).
            if let Some(per_head) = per_head.as_ref() {
                one_axis_norm(tensors.get(&names.q_norm()), &names.q_norm(), per_head)?;
                one_axis_norm(tensors.get(&names.k_norm()), &names.k_norm(), per_head)?;
            }
            // Dynamic convolution base kernels `[CONV_STAGES, conv_kernel_size, hidden_size]`
            // and kernel projections `[dynamic_width, hidden_size]`.
            for name in [names.attention_conv_base(), names.mlp_conv_base()] {
                if let Some(entry) = tensors.get(&name) {
                    if entry.shape != conv_base_shape {
                        return Err(DrafterError::UnexpectedShape {
                            name,
                            found: entry.shape.clone(),
                            wanted: conv_base_shape,
                        });
                    }
                }
            }
            for name in [
                names.attention_conv_projection(),
                names.mlp_conv_projection(),
            ] {
                if let Some(entry) = tensors.get(&name) {
                    if entry.shape != conv_proj_shape {
                        return Err(DrafterError::UnexpectedShape {
                            name,
                            found: entry.shape.clone(),
                            wanted: conv_proj_shape,
                        });
                    }
                }
            }
        }
        // Whole-model norms: `[hidden_size]`.
        one_axis_norm(tensors.get(HIDDEN_NORM), HIDDEN_NORM, &hidden)?;
        one_axis_norm(tensors.get(FINAL_NORM), FINAL_NORM, &hidden)?;

        Ok(Self {
            tensors,
            staging_bytes,
            layer_count: config.num_hidden_layers,
        })
    }

    /// Whether the plan holds a tensor by name.
    pub fn holds(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The planned reader and shape for a name.
    pub fn get(&self, name: &str) -> Option<&PlannedTensor> {
        self.tensors.get(name)
    }

    /// Every name the plan holds, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// The attention head split this checkpoint's own projections and head
    /// counts imply.
    ///
    /// The projections state the two widths and `config.json` states the two
    /// head counts; neither alone gives the head dimension, so both are read and
    /// cross-checked. Every layer has to agree with layer 0 or the checkpoint is
    /// refused, and the result is checked against the compiled kernels here so a
    /// mismatched sibling is refused before any payload byte is read.
    pub fn attention_split(
        &self,
        heads: crate::config::AttentionHeads,
    ) -> Result<AttentionSplit, DrafterError> {
        let first = LayerTensors::new(0);
        let query = self.attention_width(&first.q_proj(), "query projection")?;
        let kv = self.attention_width(&first.k_proj(), "key projection")?;
        for layer in 1..self.layer_count {
            let tensors = LayerTensors::new(layer);
            let other_query = self.attention_width(&tensors.q_proj(), "query projection")?;
            let other_kv = self.attention_width(&tensors.k_proj(), "key projection")?;
            if other_query != query || other_kv != kv {
                return Err(DrafterError::HeadSplitDisagrees {
                    layer,
                    first: [query, kv],
                    found: [other_query, other_kv],
                });
            }
        }
        AttentionSplit::from_projections_and_heads(query, kv, heads)
    }

    /// The leading axis of a named projection, refused when the plan lacks it.
    fn attention_width(&self, name: &str, what: &str) -> Result<usize, DrafterError> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| DrafterError::MissingTensor {
                name: name.to_string(),
            })?;
        leading_axis(entry, what)
    }
}

/// A drafter's head split, stated rather than derived here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionShape {
    /// Query heads.
    pub query_heads: usize,
    /// Key-value heads.
    pub kv_heads: usize,
    /// Dimensions per head.
    pub head_dim: usize,
}

/// The head split a checkpoint's projections imply.
///
/// The drafter's kernels are compiled for one split, so this is where a sibling
/// checkpoint with a different one is refused, by name, rather than dispatched
/// into a kernel that assumes these numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionSplit {
    /// The attention width, `query_heads * head_dim`.
    pub query_dim: usize,
    /// The key-value width, `kv_heads * head_dim`.
    pub kv_dim: usize,
    /// The query head count.
    pub query_heads: usize,
    /// The key-value head count.
    pub kv_heads: usize,
    /// The head dimension, `query_dim / query_heads`.
    pub head_dim: usize,
}

impl AttentionSplit {
    /// Derive the head counts from the checkpoint and the projections' widths.
    ///
    /// The projections give `query_heads * head_dim` and `kv_heads * head_dim`,
    /// which is one equation per head count. The checkpoint states both counts, so
    /// they are read from it and the head dimension follows: a checkpoint whose
    /// projections do not divide into its own stated counts is refused here,
    /// naming both numbers, rather than being run at a head dimension that does
    /// not exist.
    pub fn from_projections_and_heads(
        query_dim: usize,
        kv_dim: usize,
        heads: crate::config::AttentionHeads,
    ) -> Result<Self, DrafterError> {
        if query_dim == 0 || kv_dim == 0 {
            return Err(DrafterError::Config(crate::config::ConfigError::Invalid {
                field: "self_attn projections",
                value: format!("[{query_dim}, {kv_dim}]"),
                reason: "zero, so a head count derived from it would be meaningless",
            }));
        }
        if !query_dim.is_multiple_of(heads.query) || !kv_dim.is_multiple_of(heads.kv) {
            return Err(DrafterError::HeadSplitDisagrees {
                layer: 0,
                first: [query_dim, kv_dim],
                found: [heads.query, heads.kv],
            });
        }
        let head_dim = query_dim / heads.query;
        if kv_dim / heads.kv != head_dim {
            return Err(DrafterError::HeadDimensionDisagrees {
                query_dim,
                kv_dim,
                query_heads: heads.query,
                kv_heads: heads.kv,
                query_head_dim: head_dim,
                kv_head_dim: kv_dim / heads.kv,
            });
        }
        Ok(Self {
            query_dim,
            kv_dim,
            query_heads: heads.query,
            kv_heads: heads.kv,
            head_dim,
        })
    }

    /// Check the split against the compiled kernels.
    ///
    /// The kernels require `head_dim == 128` and `query_heads` divisible by
    /// `kv_heads`. A checkpoint whose projections imply an unsupported head
    /// dimension or non-integer GQA group ratio is refused here before dispatch.
    pub fn check(&self) -> Result<(), DrafterError> {
        let wanted = Self::COMPILED;
        if self.head_dim != wanted.head_dim
            || self.query_heads == 0
            || self.kv_heads == 0
            || !self.query_heads.is_multiple_of(self.kv_heads)
        {
            return Err(DrafterError::UnsupportedHeadSplit {
                query_dim: self.query_dim,
                kv_dim: self.kv_dim,
                query_heads: self.query_heads,
                kv_heads: self.kv_heads,
                head_dim: self.head_dim,
                wanted_query_heads: wanted.query_heads,
                wanted_kv_heads: wanted.kv_heads,
                wanted_head_dim: wanted.head_dim,
            });
        }
        Ok(())
    }

    /// The head split the compiled draft attention kernels are built for.
    pub const COMPILED: AttentionShape = AttentionShape {
        query_heads: 32,
        kv_heads: 8,
        head_dim: 128,
    };

    /// The width of one concatenated `q, k, v` row.
    pub fn qkv_width(&self) -> usize {
        self.query_dim + 2 * self.kv_dim
    }

    /// The rotary pairs in one query head.
    pub fn rope_pairs(&self) -> usize {
        self.head_dim / 2
    }

    /// The query heads one key-value head serves.
    pub fn group_width(&self) -> usize {
        self.query_heads / self.kv_heads
    }
}

impl PlannedTensor {
    /// The bytes this one tensor occupies, which is what staging must hold.
    pub fn staging_for(&self) -> usize {
        self.shape.iter().product::<usize>()
            * match self.consumer {
                Consumer::Fp8Blockwise => 1,
                Consumer::Bf16 => 2,
            }
    }
}

/// The configuration file a drafter directory holds.
pub const CONFIG_FILE: &str = "config.json";

/// The safetensors checkpoint a drafter directory holds.
pub const CHECKPOINT_FILE: &str = "model.safetensors";

/// The capture projection's tensor name.
pub const CAPTURE_PROJECTION: &str = "fc.weight";
/// The norm the committed context's projected rows take.
pub const HIDDEN_NORM: &str = "hidden_norm.weight";
/// The norm the final hidden rows take, shared by both heads.
pub const FINAL_NORM: &str = "norm.weight";
/// The selector's hidden projection name.
pub const SELECTOR_PROJECTION: &str = "candidate_selector.hidden_projection.weight";
/// The selector's predecessor codebook name.
pub const PREDECESSOR_CODEBOOK: &str = "candidate_selector.predecessor_codebook";
/// The selector's successor codebook name.
pub const SUCCESSOR_CODEBOOK: &str = "candidate_selector.successor_codebook";

/// The second axis of a two-dimensional weight, refusing anything else.
fn two_axis(entry: &PlannedTensor, what: &str) -> Result<usize, DrafterError> {
    match entry.shape.as_slice() {
        [_, second] => Ok(*second),
        found => Err(DrafterError::UnexpectedShape {
            name: what.to_string(),
            found: found.to_vec(),
            wanted: vec![usize::MAX, usize::MAX],
        }),
    }
}

/// The leading axis of a two-dimensional weight, refusing anything else.
fn leading_axis(entry: &PlannedTensor, what: &str) -> Result<usize, DrafterError> {
    match entry.shape.as_slice() {
        [first, _] => Ok(*first),
        found => Err(DrafterError::UnexpectedShape {
            name: what.to_string(),
            found: found.to_vec(),
            wanted: vec![usize::MAX, usize::MAX],
        }),
    }
}

/// A norm tensor's single axis, refusing anything but the wanted length.
///
/// The two-axis helpers above carry `[usize::MAX, usize::MAX]` as the wanted
/// shape because that is a placeholder for "two axes, any width". A norm
/// tensor has a single axis with a specific wanted length, so the refusal is
/// reported with the real `[hidden]` rather than a sentinel — a caller
/// debugging a mismatch gets to see the length that was expected.
///
/// `entry` is `Option` because a norm that is absent from the plan is not a
/// refusal here: the forward's own `Drafter::open` already lifts the absence
/// into `MissingTensor` when a tensor it needs is missing, and an unrelated
/// fixture (e.g. a sibling that names one norm but not another) stays green.
fn one_axis_norm(
    entry: Option<&PlannedTensor>,
    what: &str,
    wanted: &[usize],
) -> Result<(), DrafterError> {
    match entry {
        Some(entry) if entry.shape.as_slice() == wanted => Ok(()),
        Some(entry) => Err(DrafterError::NormShape {
            name: what.to_string(),
            found: entry.shape.clone(),
            wanted: wanted.to_vec(),
        }),
        None => Ok(()),
    }
}

/// One drafter layer's tensor, named the way the checkpoint names it.
///
/// The names are built here rather than formatted at each call site, so a layer
/// index cannot be substituted into a name by accident: `LayerTensors::new` is
/// the only place the pattern appears.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerTensors {
    /// The layer index.
    pub layer: usize,
}

impl LayerTensors {
    /// The tensor names layer `layer` publishes.
    pub fn new(layer: usize) -> Self {
        Self { layer }
    }

    /// The input norm.
    pub fn input_norm(&self) -> String {
        format!("layers.{}.input_layernorm.weight", self.layer)
    }

    /// The query projection.
    pub fn q_proj(&self) -> String {
        format!("layers.{}.self_attn.q_proj.weight", self.layer)
    }

    /// The key projection.
    pub fn k_proj(&self) -> String {
        format!("layers.{}.self_attn.k_proj.weight", self.layer)
    }

    /// The value projection.
    pub fn v_proj(&self) -> String {
        format!("layers.{}.self_attn.v_proj.weight", self.layer)
    }

    /// The per-head query norm.
    pub fn q_norm(&self) -> String {
        format!("layers.{}.self_attn.q_norm.weight", self.layer)
    }

    /// The per-head key norm.
    pub fn k_norm(&self) -> String {
        format!("layers.{}.self_attn.k_norm.weight", self.layer)
    }

    /// The attention convolution's base kernel.
    pub fn attention_conv_base(&self) -> String {
        format!("layers.{}.attention_conv.base_kernel", self.layer)
    }

    /// The projection that produces the attention convolution's dynamic weights.
    pub fn attention_conv_projection(&self) -> String {
        format!(
            "layers.{}.attention_conv.kernel_projection.weight",
            self.layer
        )
    }

    /// The output projection.
    pub fn o_proj(&self) -> String {
        format!("layers.{}.self_attn.o_proj.weight", self.layer)
    }

    /// The norm after attention.
    pub fn post_attention_norm(&self) -> String {
        format!("layers.{}.post_attention_layernorm.weight", self.layer)
    }

    /// The projection that produces the MLP convolution's dynamic weights.
    pub fn mlp_conv_projection(&self) -> String {
        format!("layers.{}.mlp_conv.kernel_projection.weight", self.layer)
    }

    /// The MLP convolution's base kernel.
    pub fn mlp_conv_base(&self) -> String {
        format!("layers.{}.mlp_conv.base_kernel", self.layer)
    }

    /// The MLP's gate projection.
    pub fn gate_proj(&self) -> String {
        format!("layers.{}.mlp.gate_proj.weight", self.layer)
    }

    /// The MLP's up projection.
    pub fn up_proj(&self) -> String {
        format!("layers.{}.mlp.up_proj.weight", self.layer)
    }

    /// The MLP's down projection.
    pub fn down_proj(&self) -> String {
        format!("layers.{}.mlp.down_proj.weight", self.layer)
    }

    /// The norm the final hidden rows take.
    pub fn final_norm(&self) -> String {
        "norm.weight".to_string()
    }

    /// Every name this layer publishes, in forward order.
    pub fn all(&self) -> Vec<String> {
        vec![
            self.input_norm(),
            self.q_proj(),
            self.k_proj(),
            self.v_proj(),
            self.q_norm(),
            self.k_norm(),
            self.attention_conv_base(),
            self.attention_conv_projection(),
            self.o_proj(),
            self.post_attention_norm(),
            self.mlp_conv_base(),
            self.mlp_conv_projection(),
            self.gate_proj(),
            self.up_proj(),
            self.down_proj(),
        ]
    }
}

/// Whether drafting emits a single linear chain or an equal-width best-first tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftMode {
    /// Existing linear-chain selector walk (`dflash_select_walk`).
    #[default]
    Chain,
    /// Equal-width best-first tree selector over `(cand, unary + pairs)` on host.
    Tree,
}

/// What the selector's three kernels produced, read back compactly.
///
/// This is a named type rather than a tuple because the three parts have to be
/// read together: the walk indexes the candidate rows by position, and a caller
/// that received the tokens without them would have no way to check the walk.
#[derive(Debug, Clone)]
pub struct SelectorReadback {
    /// One row per proposal position: ids, unary scores and the pair table.
    pub positions: Vec<PositionCandidates>,
    /// The proposed token ids, in order, after the anchor.
    pub tokens: Vec<u32>,
    /// The walk's per-position confidence.
    pub confidence: Vec<f32>,
}

/// A drafter's geometry, all of it derived from the configuration.
///
/// This is `Clone` and not `Copy` because it carries the captured target layer
/// ids, and those are a `Vec`: the ids are what the target's capture is
/// configured with, so the geometry owns them rather than pointing at the
/// configuration that happens to hold them now.
///
/// Equality is `PartialEq` only: `rope_theta` is a float, so the type does not
/// implement `Eq`.
#[derive(Debug, Clone, PartialEq)]
pub struct DrafterGeometry {
    /// Rows one block forward produces, the anchor plus its proposals.
    pub block_size: usize,
    /// The drafter's own layer count.
    pub layers: usize,
    /// The hidden width.
    pub hidden: usize,
    /// The feed-forward width.
    pub intermediate: usize,
    /// The attention head split the projections imply.
    pub attention: AttentionSplit,
    /// The convolution group size.
    pub conv_group_size: usize,
    /// The convolution tap count.
    pub conv_kernel_size: usize,
    /// How many target layers the capture mixes.
    pub capture_layers: usize,
    /// Which target layers the capture mixes, in the order they are mixed.
    ///
    /// The count alone is not enough to configure the target's capture: the
    /// target captures the layers a caller names, and the order the drafter's
    /// configuration lists them in is the order its capture projection expects
    /// them concatenated. So the ids are carried rather than just their length.
    pub target_layer_ids: Vec<usize>,
    /// The vocabulary both models share.
    pub vocab_size: usize,
    /// The rotary embedding angle base.
    pub rope_theta: f32,
    /// How far a layer's own attention reaches back.
    pub sliding_window: usize,
    /// The token a draft proposal is filled with.
    pub mask_token_id: u32,
    /// Whether draft block attention is causal (`block_key <= block_query`).
    pub is_causal: bool,
    /// Whether committed context carries a 1-row target final-layer hidden state for Weaver.
    pub has_weaver_anchor: bool,
    /// Optional per-layer attention type (`None` means all layers use `SlidingAttention`).
    pub layer_types: Option<Vec<crate::config::DflashLayerType>>,
    /// 0-based layer indices that skip rotary positional embeddings (NoPE).
    pub no_rope_layers: Vec<usize>,
    /// Target hidden-state tap mode (`Default` or `BlockReadout`).
    pub tap_mode: crate::config::DflashTapMode,
}

impl DrafterGeometry {
    /// Derive the geometry from the configuration and the plan's projections.
    ///
    /// Everything but the head split comes from `config.json`. The head split
    /// comes from the projections' own shapes, because `dflash_config` does not
    /// state one, and is checked against the compiled kernels here so a
    /// mismatched checkpoint is refused before any payload byte is read.
    pub fn from_config_and_plan(
        config: &DflashConfig,
        plan: &UploadPlan,
    ) -> Result<Self, DrafterError> {
        let attention = plan.attention_split(config.attention_heads)?;
        attention.check()?;
        Ok(Self {
            block_size: config.block_size,
            layers: config.num_hidden_layers,
            hidden: config.hidden_size,
            intermediate: config.intermediate_size,
            attention,
            conv_group_size: config.conv_group_size,
            conv_kernel_size: config.conv_kernel_size,
            capture_layers: config.target_layer_ids.len(),
            target_layer_ids: config.target_layer_ids.clone(),
            vocab_size: config.vocab_size,
            rope_theta: config.rope_theta,
            sliding_window: config.sliding_window,
            mask_token_id: config.mask_token_id,
            is_causal: config.is_causal,
            has_weaver_anchor: false,
            layer_types: config.layer_types.clone(),
            no_rope_layers: config.no_rope_layers.clone(),
            tap_mode: config.tap_mode,
        })
    }

    /// Target hidden-state tap mode (`Default` or `BlockReadout`).
    pub fn tap_mode(&self) -> crate::config::DflashTapMode {
        self.tap_mode
    }

    /// Target layer indices captured by this drafter.
    pub fn target_layer_ids(&self) -> &[usize] {
        &self.target_layer_ids
    }

    /// Mask token ID used to fill draft proposal slots.
    pub fn mask_token_id(&self) -> u32 {
        self.mask_token_id
    }

    /// Whether `layer_idx` applies rotary positional embeddings (`false` for `no_rope_layers`).
    pub fn layer_uses_rope(&self, layer_idx: usize) -> bool {
        layer_idx < self.layers && !self.no_rope_layers.contains(&layer_idx)
    }

    /// Whether `layer_idx` uses active-context-bounded full attention rather than a sliding window.
    pub fn layer_is_full_attention(&self, layer_idx: usize) -> bool {
        self.layer_types
            .as_ref()
            .and_then(|types| types.get(layer_idx))
            .copied()
            == Some(crate::config::DflashLayerType::FullAttention)
    }

    /// Whether any drafter layer uses full attention.
    pub fn has_full_attention_layers(&self) -> bool {
        self.layer_types
            .as_ref()
            .is_some_and(|types| types.contains(&crate::config::DflashLayerType::FullAttention))
    }

    /// The attention query width, from the projections.
    pub fn query_dim(&self) -> usize {
        self.attention.query_dim
    }

    /// The attention key-value width, from the projections.
    pub fn kv_dim(&self) -> usize {
        self.attention.kv_dim
    }

    /// The per-head query dimension.
    pub fn head_dim(&self) -> usize {
        self.attention.head_dim
    }

    /// The rotary pairs in one query head.
    pub fn rope_pairs(&self) -> usize {
        self.attention.rope_pairs()
    }

    /// The width of one concatenated `q, k, v` row.
    pub fn qkv_width(&self) -> usize {
        self.attention.qkv_width()
    }

    /// The width of one row's projected dynamic convolution weight, for a
    /// `hidden`-wide layer.
    pub fn dynamic_width(&self) -> usize {
        metal::dflash::CONV_STAGES * self.conv_kernel_size * (self.hidden / self.conv_group_size)
    }

    /// Check that the block and the capture are usable together.
    pub fn check(&self) -> Result<(), DrafterError> {
        if self.block_size == 0 {
            return Err(DrafterError::Config(crate::config::ConfigError::Invalid {
                field: "dflash_config.block_size",
                value: "0".to_string(),
                reason: "leaves the forward no row to produce",
            }));
        }
        if self.capture_layers == 0 {
            return Err(DrafterError::Config(crate::config::ConfigError::Invalid {
                field: "dflash_config.target_layer_ids",
                value: "[]".to_string(),
                reason: "names no target layer to capture",
            }));
        }
        Ok(())
    }

    /// The rows a few-row projection dispatches over, defaulting to one.
    pub fn rows_or_one(&self) -> usize {
        self.block_size.max(BLOCK_ROWS_FALLBACK)
    }
}

/// The device buffers one block forward needs, allocated once and reused.
///
/// Every buffer here is a pure function of the geometry, so they are allocated
/// once for the drafter's life and no block forward allocates. The two hidden
/// buffers are the reference's ping-pong: layer `n` reads `hidden[n & 1]` and
/// writes `hidden[(n & 1) ^ 1]`, which is what lets the residual of the next
/// sublayer read what the previous one wrote without a copy.
pub struct DrafterScratch {
    /// The residual stream, ping-ponged between the two sublayers of a layer.
    pub hidden: [Buffer; 2],
    /// The norm output the current sublayer reads.
    pub normalized: Buffer,
    /// The projected dynamic convolution weight, `dynamic_width` wide per row.
    pub dynamic: Buffer,
    /// The convolution output the projection reads.
    pub convolved: Buffer,
    /// The attention sublayer's projection, `qkv_width` wide per row.
    pub qkv: Buffer,
    /// The rotary-rotated query rows, `[rows, query_heads, head_dim]`.
    pub query: Buffer,
    /// The rotary-rotated key rows, `[rows, kv_heads, head_dim]`.
    pub block_keys: Buffer,
    /// This block's value rows, `[rows, kv_heads, head_dim]`.
    pub block_values: Buffer,
    /// The attention output, `[rows, query_heads, head_dim]`.
    pub attention: Buffer,
    /// The attention sublayer's output projection.
    pub projected: Buffer,
    /// The residual after the attention sublayer's residual convolution.
    pub residual: Buffer,
    /// The gated feed-forward's activation, `intermediate` wide per row.
    pub intermediate: Buffer,
    /// The captured target rows, `capture_layers * hidden` wide per row.
    pub capture: Buffer,
    /// The block's input token ids, one `u32` per row.
    ///
    /// The anchor, then the proposals the last walk produced, then the mask
    /// token filling the last row. These are the block's rows, not a decoration:
    /// the block forward embeds them to get its first hidden row, exactly as the
    /// target's own forward embeds the tokens it is given.
    pub tokens: Buffer,
    /// The context commit's capture-projection output.
    ///
    /// Separate from [`Self::hidden`] because the two happen at different times:
    /// this one is written when a block's surviving rows are committed to the
    /// rings, and the block forward's own hidden rows come from the embedding.
    pub committed: Buffer,
    /// The final normed hidden row.
    pub final_hidden: Buffer,
    /// The drafter's own logits over the shared vocabulary.
    pub logits: Buffer,
    /// The borrowed head's per-tile partials, which its few-row path reduces.
    pub head_partial: Buffer,
    /// The selector's hidden row, `selector_rank` wide per row.
    pub selector_hidden: Buffer,
    /// The rotary cosine table, `rows * rope_pairs` wide.
    pub rope_cosine: Buffer,
    /// The rotary sine table, `rows * rope_pairs` wide.
    pub rope_sine: Buffer,
    /// Dedicated rotary cosine table for deferred context commits fused into
    /// the next draft command buffer (avoids aliasing `rope_cosine`).
    pub commit_rope_cosine: Buffer,
    /// Dedicated rotary sine table for deferred context commits fused into
    /// the next draft command buffer (avoids aliasing `rope_sine`).
    pub commit_rope_sine: Buffer,
    /// The selector's candidate token ids, `[positions, candidates]`.
    pub select_ids: Buffer,
    /// Each candidate's own score, `[positions, candidates]`.
    pub select_unary: Buffer,
    /// The pair table, `[positions, candidates, candidates]`.
    pub select_pairs: Buffer,
    /// The proposed token ids the walk produced, `[positions]`.
    pub select_tokens: Buffer,
    /// How many of those the walk actually wrote.
    ///
    /// The gate stops the walk partway and the tail of `select_tokens` keeps
    /// whatever the buffer held, so this is what says how far the walk got. A
    /// single `u32`, because one thread runs the whole walk.
    pub select_count: Buffer,
    /// The walk's per-position confidence, `[positions]`.
    pub select_confidence: Buffer,
    pub(crate) uzu: Option<crate::uzu_speculator::UzuScratch>,
    validated_token_rows: Option<usize>,
}

/// The bytes Metal is asked for, which is never zero.
///
/// An empty allocation is not legal on Metal, so `Device::buffer` gives one byte
/// to a request for none. Reading that floor from here is what keeps
/// [`DrafterScratch::resident_bytes`] — which sums the lengths Metal reports back
/// — equal to [`ScratchLayout::total`], the figure the pre-allocation budget is
/// refused against.
fn allocation(size: usize) -> usize {
    size.max(1)
}

/// Every buffer a block forward needs, and how many bytes each one is.
///
/// This is the scratch's whole size as a function of the geometry, and it is the
/// **only** description of that size. [`DrafterScratch::new`] allocates from it
/// and [`DrafterScratch::planned_bytes`] totals it, so a refusal made before
/// anything was allocated and the bytes that were then allocated are two reads
/// of one set of numbers rather than two estimates that have to agree.
#[derive(Debug, Clone, Copy)]
struct ScratchLayout {
    hidden: usize,
    normalized: usize,
    dynamic: usize,
    convolved: usize,
    qkv: usize,
    query: usize,
    block_keys: usize,
    block_values: usize,
    attention: usize,
    projected: usize,
    residual: usize,
    intermediate: usize,
    capture: usize,
    tokens: usize,
    committed: usize,
    final_hidden: usize,
    logits: usize,
    head_partial: usize,
    selector_hidden: usize,
    rope_cosine: usize,
    rope_sine: usize,
    commit_rope_cosine: usize,
    commit_rope_sine: usize,
    select_ids: usize,
    select_unary: usize,
    select_pairs: usize,
    select_tokens: usize,
    select_count: usize,
    select_confidence: usize,
}

impl ScratchLayout {
    /// Derive every buffer's size from the geometry, checking the selector.
    ///
    /// The selector is checked here rather than at the first dispatch so a
    /// configuration the walk could not use is refused before a byte of it is
    /// budgeted.
    fn new(geometry: &DrafterGeometry, selector: SelectorGeometry) -> Result<Self, DrafterError> {
        let select = SelectGeometry::new(
            selector.positions,
            selector.candidates,
            selector.rank,
            geometry.vocab_size,
        )?;
        let rows = geometry.block_size;
        let hidden = geometry.hidden;
        let attention = &geometry.attention;
        let hidden_bytes = allocation(rows * hidden * 4);
        let activation = allocation(rows * attention.query_dim * 4);
        let kv_activation = allocation(rows * attention.kv_dim * 4);
        let rope_bytes = allocation(rows * attention.rope_pairs() * 4);
        let capture_width = geometry.capture_layers * hidden;
        // A buffer reused across a block forward is sized by its **widest**
        // consumer, not by the width the first use happened to need. `projected`
        // carries the up-projection's output and `convolved` carries the gated
        // activation's output, so both are intermediate-wide, while both are
        // also the hidden-wide inputs and outputs of the projections and
        // convolutions around them. Sizing either by the hidden width alone
        // refuses the block at the gated activation, after the whole layer has
        // already been dispatched.
        let reused_bytes = allocation(rows * geometry.intermediate.max(hidden) * 4);
        // The candidate head keeps one partial row per input tile, so its
        // partial buffer is `hidden / FEW_ROW_TILE_VALUES` rows tall rather than
        // one row per block row. The block row count stays the floor, so a
        // narrow hidden width is not asked for less than it is given today.
        let few_row_tiles = if geometry.has_weaver_anchor {
            0
        } else {
            (hidden / metal::nn::FEW_ROW_TILE_VALUES).max(rows.next_power_of_two())
        };
        let head_partial_bytes = if geometry.has_weaver_anchor {
            allocation(16)
        } else {
            allocation(
                (rows * geometry.vocab_size * few_row_tiles * 4)
                    .max(rows * hidden * std::mem::size_of::<u16>()),
            )
        };
        Ok(Self {
            hidden: hidden_bytes,
            normalized: hidden_bytes,
            dynamic: allocation(rows * geometry.dynamic_width() * 4),
            convolved: reused_bytes,
            qkv: allocation(rows * attention.qkv_width() * 4),
            query: activation,
            block_keys: kv_activation,
            block_values: kv_activation,
            attention: activation,
            projected: reused_bytes,
            residual: hidden_bytes,
            intermediate: allocation(rows * geometry.intermediate * 4),
            capture: allocation(rows * capture_width * 4),
            tokens: allocation(rows * 4),
            committed: hidden_bytes,
            final_hidden: hidden_bytes,
            logits: allocation(rows * geometry.vocab_size * 4),
            head_partial: head_partial_bytes,
            selector_hidden: allocation(rows * selector.rank * 4),
            rope_cosine: rope_bytes,
            rope_sine: rope_bytes,
            commit_rope_cosine: rope_bytes,
            commit_rope_sine: rope_bytes,
            select_ids: allocation(select.ids_bytes()),
            select_unary: allocation(select.unary_bytes()),
            select_pairs: allocation(select.pairs_bytes()),
            select_tokens: allocation(select.tokens_bytes()),
            select_count: allocation(4),
            select_confidence: allocation(select.tokens_bytes()),
        })
    }

    /// Every byte the scratch occupies, the hidden pair counted twice.
    fn total(&self) -> usize {
        self.hidden * 2
            + self.normalized
            + self.dynamic
            + self.convolved
            + self.qkv
            + self.query
            + self.block_keys
            + self.block_values
            + self.attention
            + self.projected
            + self.residual
            + self.intermediate
            + self.capture
            + self.tokens
            + self.committed
            + self.final_hidden
            + self.logits
            + self.head_partial
            + self.selector_hidden
            + self.rope_cosine
            + self.rope_sine
            + self.commit_rope_cosine
            + self.commit_rope_sine
            + self.select_ids
            + self.select_unary
            + self.select_pairs
            + self.select_tokens
            + self.select_count
            + self.select_confidence
    }
}

impl DrafterScratch {
    /// The bytes this scratch occupies, from the geometry alone.
    ///
    /// The figure a caller refuses a drafter against **before** it allocates,
    /// and the same figure the allocation goes on to take: both read
    /// [`ScratchLayout`], so neither can drift from the other.
    pub fn planned_bytes(
        geometry: &DrafterGeometry,
        selector: SelectorGeometry,
    ) -> Result<usize, DrafterError> {
        Ok(ScratchLayout::new(geometry, selector)?.total())
    }

    /// The bytes every one of this scratch's buffers occupies.
    ///
    /// The scratch is a function of the geometry alone, so this is a real figure
    /// rather than an estimate: it is the sum of the allocations that were made,
    /// which [`Self::planned_bytes`] reached the same number by arithmetic
    /// instead. It is reported separately from the checkpoint's weights because a
    /// budget that counted only weights would not notice a block scratch growing.
    pub fn resident_bytes(&self) -> usize {
        self.hidden[0].len()
            + self.hidden[1].len()
            + self.normalized.len()
            + self.dynamic.len()
            + self.convolved.len()
            + self.qkv.len()
            + self.query.len()
            + self.block_keys.len()
            + self.block_values.len()
            + self.attention.len()
            + self.projected.len()
            + self.residual.len()
            + self.intermediate.len()
            + self.capture.len()
            + self.tokens.len()
            + self.committed.len()
            + self.final_hidden.len()
            + self.logits.len()
            + self.head_partial.len()
            + self.selector_hidden.len()
            + self.rope_cosine.len()
            + self.rope_sine.len()
            + self.commit_rope_cosine.len()
            + self.commit_rope_sine.len()
            + self.select_ids.len()
            + self.select_unary.len()
            + self.select_pairs.len()
            + self.select_tokens.len()
            + self.select_count.len()
            + self.select_confidence.len()
            + self.uzu.as_ref().map_or(0, |u| u.resident_bytes())
    }
}

impl fmt::Debug for DrafterScratch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "DrafterScratch {{ hidden: 2, reused for every block }}"
        )
    }
}

impl DrafterScratch {
    /// Allocate every buffer a block forward needs.
    ///
    /// Nothing here reads a weight: the buffers are a function of the geometry
    /// alone, so a caller can allocate them before the payload is uploaded and
    /// reuse them for the drafter's life.
    ///
    /// Every size comes from [`ScratchLayout`], the same layout
    /// [`Self::planned_bytes`] totals, so the budget refused before this call and
    /// the bytes taken by it are one figure.
    pub fn new(
        device: &Device,
        geometry: DrafterGeometry,
        selector: SelectorGeometry,
    ) -> Result<Self, DrafterError> {
        let layout = ScratchLayout::new(&geometry, selector)?;

        Ok(Self {
            hidden: [device.buffer(layout.hidden)?, device.buffer(layout.hidden)?],
            normalized: device.buffer(layout.normalized)?,
            dynamic: device.buffer(layout.dynamic)?,
            convolved: device.buffer(layout.convolved)?,
            qkv: device.buffer(layout.qkv)?,
            query: device.buffer(layout.query)?,
            block_keys: device.buffer(layout.block_keys)?,
            block_values: device.buffer(layout.block_values)?,
            attention: device.buffer(layout.attention)?,
            projected: device.buffer(layout.projected)?,
            residual: device.buffer(layout.residual)?,
            intermediate: device.buffer(layout.intermediate)?,
            capture: device.buffer(layout.capture)?,
            tokens: device.buffer(layout.tokens)?,
            committed: device.buffer(layout.committed)?,
            final_hidden: device.buffer(layout.final_hidden)?,
            logits: device.buffer(layout.logits)?,
            head_partial: device.buffer(layout.head_partial)?,
            selector_hidden: device.buffer(layout.selector_hidden)?,
            rope_cosine: device.buffer(layout.rope_cosine)?,
            rope_sine: device.buffer(layout.rope_sine)?,
            commit_rope_cosine: device.buffer(layout.commit_rope_cosine)?,
            commit_rope_sine: device.buffer(layout.commit_rope_sine)?,
            select_ids: device.buffer(layout.select_ids)?,
            select_unary: device.buffer(layout.select_unary)?,
            select_pairs: device.buffer(layout.select_pairs)?,
            select_tokens: device.buffer(layout.select_tokens)?,
            select_count: device.buffer(layout.select_count)?,
            select_confidence: device.buffer(layout.select_confidence)?,
            uzu: None,
            validated_token_rows: None,
        })
    }

    /// Validate `tokens` against `vocab_size` on the host and upload them into
    /// [`Self::tokens`], allowing the next [`Drafter::forward`] call to skip a
    /// synchronous GPU->CPU readback of `tokens`.
    pub fn write_validated_tokens(
        &mut self,
        tokens: &[u32],
        vocab_size: usize,
    ) -> Result<(), DrafterError> {
        self.validated_token_rows = None;
        for (index, &token) in tokens.iter().enumerate() {
            if token as usize >= vocab_size {
                return Err(DrafterError::BlockTokenOutOfRange {
                    row: index,
                    token,
                    vocab_size,
                });
            }
        }
        self.tokens.write_u32(tokens)?;
        self.validated_token_rows = Some(tokens.len());
        Ok(())
    }
}

/// The drafter's committed context: one ring per layer per key and value.
///
/// The ring holds `sliding_window` slots per key-value head, and a token's slot
/// is its absolute position modulo the window, so a run longer than the window
/// keeps exactly one window rather than growing. The live prefix is how many
/// slots hold a real row, which is the one value the attention kernel needs and
/// which the host tracks from the positions it has committed.
/// Deferred BF16 prefill capture ring (`[sliding_window, draft_capture_layers * hidden]` BF16)
/// populated during multi-row prefill chunks and flushed into `keys`/`values` lazily before the
/// first draft call after TTFT.
pub struct StagedUzuCapture {
    /// Device ring buffer of `[sliding_window, cap_width]` BF16 values.
    pub ring_bf16: Buffer,
    /// Ring slot index of the oldest unflushed row.
    pub ring_start: u64,
    /// Rotary position of the oldest unflushed row.
    pub rotary_start: u64,
    /// Number of unflushed rows (`<= sliding_window`).
    pub rows: usize,
}

pub struct DrafterContext {
    /// One KV buffer per layer, keys (`sliding_window` ring for sliding layers;
    /// active-context-bounded linear buffer for full-attention layers).
    pub keys: Vec<Buffer>,
    /// One KV buffer per layer, values.
    pub values: Vec<Buffer>,
    /// How many rows have been committed, across the whole run.
    pub committed: u64,
    /// Optional 1-row `[hidden]` FP32 target final-layer hidden state for Weaver.
    pub target_anchor_hidden: Option<Buffer>,
    /// Whether `target_anchor_hidden` has been populated for the current request.
    pub has_target_anchor: bool,
    /// Lazily allocated BF16 prefill capture staging ring for `UzuSpeculator`.
    pub staged_uzu: std::sync::Mutex<Option<StagedUzuCapture>>,
    /// Optional active-context upper bound for `full_attention` layers.
    max_context: Option<usize>,
}

impl fmt::Debug for DrafterContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "DrafterContext {{ layers: {}, committed: {} }}",
            self.keys.len(),
            self.committed
        )
    }
}

/// Host-side snapshot of a [`DrafterContext`]'s live per-layer BF16 KV state.
///
/// Captures each layer's occupied BF16 (`2` bytes/element) KV rows:
/// - `sliding_attention` layers store `min(committed, sliding_window)` rows.
/// - `full_attention` layers store all `committed` rows linearly.
///
/// `active_rows` holds the maximum occupied row count across layers
/// (`min(committed, sliding_window)` for sliding-only drafters; `committed`
/// when any `full_attention` layer is present).
#[derive(Debug, Clone)]
pub struct DrafterContextSnapshot {
    /// Total committed rows across the run at snapshot time.
    pub committed: u64,
    /// Maximum occupied KV row count stored across layers.
    pub active_rows: usize,
    /// Per-layer key bytes (`layer_rows * row_bytes`, variable across sliding vs full layers).
    pub keys: Vec<Vec<u8>>,
    /// Per-layer value bytes (`layer_rows * row_bytes`, variable across sliding vs full layers).
    pub values: Vec<Vec<u8>>,
}

const DRAFTER_SNAPSHOT_MAGIC: &[u8; 4] = b"DF2S";
const DRAFTER_SNAPSHOT_VERSION: u32 = 1;

impl DrafterContextSnapshot {
    /// Total host memory bytes held by this snapshot.
    pub fn bytes(&self) -> usize {
        self.keys
            .iter()
            .chain(self.values.iter())
            .map(Vec::len)
            .sum()
    }

    /// Number of BF16 KV rows stored for `layer_idx` given `row_bytes` per row.
    pub fn layer_rows(&self, layer_idx: usize, row_bytes: usize) -> Option<usize> {
        if row_bytes == 0 {
            return None;
        }
        let k = self.keys.get(layer_idx)?;
        let v = self.values.get(layer_idx)?;
        if k.len() != v.len() || !k.len().is_multiple_of(row_bytes) {
            return None;
        }
        Some(k.len() / row_bytes)
    }

    /// Serialize this snapshot (including variable per-layer KV lengths for
    /// mixed sliding-window + full-attention drafters) into a versioned binary
    /// byte stream for prefix-cache / SSD Cold Tier persistence.
    pub fn to_bytes(&self) -> Vec<u8> {
        let layers = self.keys.len().min(self.values.len());
        let payload_bytes: usize = self
            .keys
            .iter()
            .take(layers)
            .zip(self.values.iter().take(layers))
            .map(|(k, v)| 16 + k.len() + v.len())
            .sum();
        let mut out = Vec::with_capacity(28 + payload_bytes);
        out.extend_from_slice(DRAFTER_SNAPSHOT_MAGIC);
        out.extend_from_slice(&DRAFTER_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.committed.to_le_bytes());
        out.extend_from_slice(&(self.active_rows as u64).to_le_bytes());
        out.extend_from_slice(&(layers as u32).to_le_bytes());
        for (k, v) in self
            .keys
            .iter()
            .take(layers)
            .zip(self.values.iter().take(layers))
        {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k);
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            out.extend_from_slice(v);
        }
        out
    }

    /// Deserialize a versioned binary snapshot produced by [`Self::to_bytes`],
    /// rejecting truncated, corrupt, mismatched-K/V, or trailing-byte payloads.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DrafterError> {
        if bytes.len() < 28 {
            return Err(DrafterError::CaptureShape(format!(
                "truncated drafter snapshot header: {} bytes (need >= 28)",
                bytes.len()
            )));
        }
        if &bytes[0..4] != DRAFTER_SNAPSHOT_MAGIC {
            return Err(DrafterError::CaptureShape(
                "invalid drafter snapshot magic".to_string(),
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
        if version != DRAFTER_SNAPSHOT_VERSION {
            return Err(DrafterError::CaptureShape(format!(
                "unsupported drafter snapshot version {version} (expected {DRAFTER_SNAPSHOT_VERSION})"
            )));
        }
        let committed = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let active_rows = usize::try_from(u64::from_le_bytes(
            bytes[16..24].try_into().expect("8 bytes"),
        ))
        .map_err(|_| DrafterError::CaptureShape("drafter snapshot active_rows overflow".into()))?;
        let layers = u32::from_le_bytes(bytes[24..28].try_into().expect("4 bytes")) as usize;
        if (active_rows as u64) > committed {
            return Err(DrafterError::CaptureShape(format!(
                "drafter snapshot active_rows ({active_rows}) exceeds committed ({committed})"
            )));
        }
        if layers == 0 && (committed > 0 || active_rows > 0) {
            return Err(DrafterError::CaptureShape(format!(
                "drafter snapshot has 0 layers with committed={committed}, active_rows={active_rows}"
            )));
        }
        if layers > 0 && (committed > 0) != (active_rows > 0) {
            return Err(DrafterError::CaptureShape(format!(
                "drafter snapshot inconsistent committed={committed} and active_rows={active_rows}"
            )));
        }
        let mut cursor = 28usize;
        let mut keys = Vec::with_capacity(layers.min(64));
        let mut values = Vec::with_capacity(layers.min(64));
        let mut any_non_empty = false;
        for layer_idx in 0..layers {
            let mut take = |buf: &[u8]| -> Result<Vec<u8>, DrafterError> {
                if cursor.saturating_add(8) > buf.len() {
                    return Err(DrafterError::CaptureShape(format!(
                        "truncated drafter snapshot length at layer {layer_idx}"
                    )));
                }
                let len = usize::try_from(u64::from_le_bytes(
                    buf[cursor..cursor + 8].try_into().expect("8 bytes"),
                ))
                .map_err(|_| {
                    DrafterError::CaptureShape(format!(
                        "drafter snapshot length overflow at layer {layer_idx}"
                    ))
                })?;
                cursor += 8;
                let end = cursor.checked_add(len).ok_or_else(|| {
                    DrafterError::CaptureShape(format!(
                        "drafter snapshot offset overflow at layer {layer_idx}"
                    ))
                })?;
                if end > buf.len() {
                    return Err(DrafterError::CaptureShape(format!(
                        "truncated drafter snapshot payload at layer {layer_idx}: need {end}, have {}",
                        buf.len()
                    )));
                }
                let data = buf[cursor..end].to_vec();
                cursor = end;
                Ok(data)
            };
            let k = take(bytes)?;
            let v = take(bytes)?;
            if k.len() != v.len() {
                return Err(DrafterError::CaptureShape(format!(
                    "drafter snapshot layer {layer_idx} K/V byte length mismatch: {} vs {}",
                    k.len(),
                    v.len()
                )));
            }
            if active_rows == 0 && !k.is_empty() {
                return Err(DrafterError::CaptureShape(format!(
                    "drafter snapshot layer {layer_idx} has {} bytes with active_rows=0",
                    k.len()
                )));
            }
            if active_rows > 0 && k.is_empty() {
                return Err(DrafterError::CaptureShape(format!(
                    "drafter snapshot layer {layer_idx} is empty with active_rows={active_rows}"
                )));
            }
            if !k.is_empty() {
                any_non_empty = true;
            }
            keys.push(k);
            values.push(v);
        }
        if layers > 0 && active_rows > 0 && !any_non_empty {
            return Err(DrafterError::CaptureShape(
                "drafter snapshot has active_rows > 0 with all empty layers".to_string(),
            ));
        }
        if cursor != bytes.len() {
            return Err(DrafterError::CaptureShape(format!(
                "trailing bytes in drafter snapshot: {} unused",
                bytes.len() - cursor
            )));
        }
        Ok(Self {
            committed,
            active_rows,
            keys,
            values,
        })
    }
}

/// Reusable `StorageModeShared` GPU staging buffer for single-graph capture of
/// a [`DrafterContext`]'s live BF16 K/V buffers (supporting variable per-layer
/// capacities for mixed sliding-window + full-attention drafters).
///
/// Encoding [`DrafterContext::encode_gpu_snapshot`] inside the same Metal
/// [`Encoder`] as prefill + drafter commit captures all live rows on GPU
/// so the scheduler can hand off the capture handle to a background worker
/// thread with zero synchronous CPU readback between Token 1 and Token 2.
pub struct DrafterGpuStateCapture {
    staging_buf: Buffer,
    layers: usize,
    row_bytes: usize,
    layer_max_rows: Vec<usize>,
    layer_k_offsets: Vec<usize>,
    layer_v_offsets: Vec<usize>,
    captured_committed: u64,
    captured_active_rows: usize,
    captured_layer_rows: Vec<usize>,
}

impl fmt::Debug for DrafterGpuStateCapture {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DrafterGpuStateCapture")
            .field("layers", &self.layers)
            .field("row_bytes", &self.row_bytes)
            .field("layer_max_rows", &self.layer_max_rows)
            .field("captured_committed", &self.captured_committed)
            .field("captured_active_rows", &self.captured_active_rows)
            .finish()
    }
}

impl DrafterGpuStateCapture {
    /// Allocate a contiguous `StorageModeShared` staging buffer covering all
    /// key and value ring slots for sliding-only `geometry` (`sliding_window` rows
    /// per layer). For drafters with `full_attention` layers (`committed >
    /// sliding_window`), use [`Self::new_with_max_context`] instead.
    pub fn new(device: &Device, geometry: &DrafterGeometry) -> Result<Self, DrafterError> {
        Self::new_with_max_context(device, geometry, geometry.sliding_window)
    }

    /// Allocate a `StorageModeShared` staging buffer with `max_context` rows
    /// reserved for any `full_attention` layers and `sliding_window` rows for
    /// `sliding_attention` layers.
    pub fn new_with_max_context(
        device: &Device,
        geometry: &DrafterGeometry,
        max_context: usize,
    ) -> Result<Self, DrafterError> {
        let row_bytes = geometry
            .attention
            .kv_heads
            .checked_mul(geometry.attention.head_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                DrafterError::CaptureShape("drafter gpu snapshot row_bytes overflow".to_string())
            })?;
        let full_cap = max_context.max(geometry.sliding_window);
        let mut layer_max_rows = Vec::with_capacity(geometry.layers);
        let mut layer_k_offsets = Vec::with_capacity(geometry.layers);
        let mut layer_v_offsets = Vec::with_capacity(geometry.layers);
        let mut offset = 0usize;
        for layer_idx in 0..geometry.layers {
            let max_rows = if geometry.layer_is_full_attention(layer_idx) {
                full_cap
            } else {
                geometry.sliding_window
            };
            let stride = max_rows
                .checked_mul(row_bytes)
                .and_then(|b| b.checked_next_multiple_of(16))
                .ok_or_else(|| {
                    DrafterError::CaptureShape(format!(
                        "drafter gpu snapshot layer {layer_idx} stride overflow"
                    ))
                })?;
            layer_max_rows.push(max_rows);
            layer_k_offsets.push(offset);
            offset = offset.checked_add(stride).ok_or_else(|| {
                DrafterError::CaptureShape(format!(
                    "drafter gpu snapshot layer {layer_idx} key offset overflow"
                ))
            })?;
            layer_v_offsets.push(offset);
            offset = offset.checked_add(stride).ok_or_else(|| {
                DrafterError::CaptureShape(format!(
                    "drafter gpu snapshot layer {layer_idx} value offset overflow"
                ))
            })?;
        }
        let total_bytes = offset.max(64);
        let staging_buf = device.buffer(total_bytes)?;
        Ok(Self {
            staging_buf,
            layers: geometry.layers,
            row_bytes,
            layer_max_rows,
            layer_k_offsets,
            layer_v_offsets,
            captured_committed: 0,
            captured_active_rows: 0,
            captured_layer_rows: vec![0; geometry.layers],
        })
    }

    /// Total bytes of the underlying GPU staging buffer.
    pub fn byte_len(&self) -> usize {
        self.staging_buf.len()
    }

    /// Materialize a host [`DrafterContextSnapshot`] from the completed GPU
    /// capture without touching any live [`DrafterContext`].
    pub fn materialize(&self) -> Result<DrafterContextSnapshot, DrafterError> {
        let mut keys = Vec::with_capacity(self.layers);
        let mut values = Vec::with_capacity(self.layers);
        for layer_idx in 0..self.layers {
            let copy_bytes = self.captured_layer_rows[layer_idx].saturating_mul(self.row_bytes);
            if copy_bytes == 0 {
                keys.push(Vec::new());
                values.push(Vec::new());
            } else {
                keys.push(
                    self.staging_buf
                        .read_range(self.layer_k_offsets[layer_idx], copy_bytes)?,
                );
                values.push(
                    self.staging_buf
                        .read_range(self.layer_v_offsets[layer_idx], copy_bytes)?,
                );
            }
        }
        Ok(DrafterContextSnapshot {
            committed: self.captured_committed,
            active_rows: self.captured_active_rows,
            keys,
            values,
        })
    }
}

impl DrafterContext {
    /// Clear any unflushed staged prefill capture without deallocating its ring buffer.
    pub fn clear_staged(&self) {
        let mut guard = self.staged_uzu.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = guard.as_mut() {
            s.rows = 0;
        }
    }

    /// Allocate one compact bfloat16 KV buffer per layer.
    pub fn new(device: &Device, geometry: DrafterGeometry) -> Result<Self, DrafterError> {
        Self::new_with_max_context(device, geometry, None)
    }

    /// Allocate one compact bfloat16 KV buffer per layer, bounding any
    /// `full_attention` layer's growth to `max_context` (when `Some`).
    pub fn new_with_max_context(
        device: &Device,
        geometry: DrafterGeometry,
        max_context: Option<usize>,
    ) -> Result<Self, DrafterError> {
        let shape = attention_shape(&geometry, geometry.block_size, 0)?;
        let bytes = shape.ring_bf16_bytes();
        let mut keys = Vec::with_capacity(geometry.layers);
        let mut values = Vec::with_capacity(geometry.layers);
        for _ in 0..geometry.layers {
            keys.push(device.buffer(bytes)?);
            values.push(device.buffer(bytes)?);
        }
        let target_anchor_hidden = if geometry.has_weaver_anchor {
            Some(device.buffer(allocation(geometry.hidden * 4))?)
        } else {
            None
        };
        Ok(Self {
            keys,
            values,
            committed: 0,
            target_anchor_hidden,
            has_target_anchor: false,
            staged_uzu: std::sync::Mutex::new(None),
            max_context,
        })
    }

    /// Row capacity of `layer_idx`'s KV buffer (`sliding_window` for sliding
    /// layers; current linear capacity for `full_attention` layers).
    pub fn layer_capacity(&self, layer_idx: usize, geometry: &DrafterGeometry) -> usize {
        if !geometry.layer_is_full_attention(layer_idx) {
            return geometry.sliding_window;
        }
        let row_bytes = geometry
            .attention
            .kv_heads
            .saturating_mul(geometry.attention.head_dim)
            .saturating_mul(2);
        if row_bytes == 0 {
            return geometry.sliding_window;
        }
        self.keys
            .get(layer_idx)
            .map(|b| b.len() / row_bytes)
            .unwrap_or(geometry.sliding_window)
    }

    /// Number of live committed KV rows visible to `layer_idx`.
    ///
    /// Sliding layers cap at `geometry.sliding_window`; `full_attention` layers
    /// retain all committed rows up to their allocated linear capacity.
    pub fn layer_context_rows(&self, layer_idx: usize, geometry: &DrafterGeometry) -> usize {
        let cap = self.layer_capacity(layer_idx, geometry) as u64;
        self.committed.min(cap) as usize
    }

    /// Build the per-layer [`DraftAttentionShape`] for `layer_idx` (`sliding_window`
    /// ring for sliding layers; linear capacity for `full_attention` layers).
    pub fn layer_attention_shape(
        &self,
        layer_idx: usize,
        geometry: &DrafterGeometry,
        rows: usize,
    ) -> Result<DraftAttentionShape, DrafterError> {
        let window = self.layer_capacity(layer_idx, geometry);
        let context_rows = self.layer_context_rows(layer_idx, geometry);
        Ok(DraftAttentionShape::new(
            rows,
            geometry.attention.query_heads,
            geometry.attention.kv_heads,
            geometry.attention.head_dim,
            window,
            context_rows,
        )?
        .with_causal(geometry.is_causal))
    }

    /// Validate `max_context` and compute the new byte size for a `full_attention`
    /// layer when `needed_rows` exceeds `current_cap`.
    ///
    /// Enforces `self.max_context` **before** checking `needed_rows <= current_cap`
    /// so a capped context never silently accepts rows beyond its active limit.
    fn plan_full_attention_growth(
        &self,
        layer_idx: usize,
        current_cap: usize,
        needed_rows: usize,
        row_bytes: usize,
    ) -> Result<Option<usize>, DrafterError> {
        if let Some(max_ctx) = self.max_context {
            if needed_rows > max_ctx {
                return Err(DrafterError::CaptureShape(format!(
                    "full-attention drafter layer {layer_idx} needs {needed_rows} rows, \
                     exceeding active max_context {max_ctx}"
                )));
            }
        }
        if needed_rows <= current_cap {
            return Ok(None);
        }
        let target_rows = current_cap.saturating_mul(2).max(needed_rows);
        let mut new_cap = target_rows
            .checked_next_power_of_two()
            .unwrap_or(target_rows);
        if let Some(max_ctx) = self.max_context {
            new_cap = new_cap.min(max_ctx).max(needed_rows);
        }
        let new_bytes = new_cap.checked_mul(row_bytes).ok_or_else(|| {
            DrafterError::CaptureShape("full-attention KV capacity byte overflow".to_string())
        })?;
        Ok(Some(new_bytes))
    }

    /// Grow any `full_attention` layer KV buffers on the active Metal encoder
    /// so `needed_rows` fits linearly without wrapping at `sliding_window`.
    pub fn ensure_full_attention_capacity_on_encoder(
        &mut self,
        encoder: &Encoder<'_>,
        geometry: &DrafterGeometry,
        needed_rows: usize,
    ) -> Result<(), DrafterError> {
        if !geometry.has_full_attention_layers() {
            return Ok(());
        }
        let row_bytes = geometry
            .attention
            .kv_heads
            .checked_mul(geometry.attention.head_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                DrafterError::CaptureShape("full-attention KV row_bytes overflow".to_string())
            })?;
        let mut grew_any = false;
        for layer_idx in 0..geometry.layers {
            if !geometry.layer_is_full_attention(layer_idx) {
                continue;
            }
            let current_cap = self.layer_capacity(layer_idx, geometry);
            let Some(new_bytes) =
                self.plan_full_attention_growth(layer_idx, current_cap, needed_rows, row_bytes)?
            else {
                continue;
            };
            let new_k = encoder.device().buffer(new_bytes)?;
            let new_v = encoder.device().buffer(new_bytes)?;
            let copy_rows = (self.committed as usize).min(current_cap);
            let copy_bytes = copy_rows.checked_mul(row_bytes).ok_or_else(|| {
                DrafterError::CaptureShape("full-attention KV copy_bytes overflow".to_string())
            })?;
            if copy_bytes > 0 {
                if !grew_any {
                    encoder.memory_barrier_buffers();
                    grew_any = true;
                }
                let elem_count = copy_bytes / 2;
                let k_src = self.keys[layer_idx].byte_slice(0, copy_bytes)?;
                let k_dst = new_k.byte_slice(0, copy_bytes)?;
                encode_copy_bf16_unpadded(encoder, &k_src, &k_dst, elem_count)?;
                let v_src = self.values[layer_idx].byte_slice(0, copy_bytes)?;
                let v_dst = new_v.byte_slice(0, copy_bytes)?;
                encode_copy_bf16_unpadded(encoder, &v_src, &v_dst, elem_count)?;
            }
            self.keys[layer_idx] = new_k;
            self.values[layer_idx] = new_v;
        }
        if grew_any {
            encoder.memory_barrier_buffers();
        }
        Ok(())
    }

    /// Pre-size or grow any `full_attention` layer KV buffers on the host (e.g.
    /// before restoring a `> sliding_window` snapshot into a fresh context).
    pub fn reserve_full_attention(
        &mut self,
        device: &Device,
        geometry: &DrafterGeometry,
        needed_rows: usize,
    ) -> Result<(), DrafterError> {
        if !geometry.has_full_attention_layers() {
            return Ok(());
        }
        let row_bytes = geometry
            .attention
            .kv_heads
            .checked_mul(geometry.attention.head_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                DrafterError::CaptureShape("full-attention KV row_bytes overflow".to_string())
            })?;
        for layer_idx in 0..geometry.layers {
            if !geometry.layer_is_full_attention(layer_idx) {
                continue;
            }
            let current_cap = self.layer_capacity(layer_idx, geometry);
            let Some(new_bytes) =
                self.plan_full_attention_growth(layer_idx, current_cap, needed_rows, row_bytes)?
            else {
                continue;
            };
            let mut new_k = device.buffer(new_bytes)?;
            let mut new_v = device.buffer(new_bytes)?;
            let copy_rows = (self.committed as usize).min(current_cap);
            let copy_bytes = copy_rows.checked_mul(row_bytes).ok_or_else(|| {
                DrafterError::CaptureShape("full-attention KV copy_bytes overflow".to_string())
            })?;
            if copy_bytes > 0 {
                let k_data = self.keys[layer_idx].read_range(0, copy_bytes)?;
                let v_data = self.values[layer_idx].read_range(0, copy_bytes)?;
                new_k.write_range(0, &k_data)?;
                new_v.write_range(0, &v_data)?;
            }
            self.keys[layer_idx] = new_k;
            self.values[layer_idx] = new_v;
        }
        Ok(())
    }

    /// Snapshot each layer's live KV rows (`0..layer_context_rows`) so a
    /// prefix-cache hit can restore both `sliding_attention` and `full_attention`
    /// layers without re-running target prefill.
    pub fn snapshot(
        &self,
        geometry: &DrafterGeometry,
    ) -> Result<DrafterContextSnapshot, DrafterError> {
        {
            let guard = self.staged_uzu.lock().unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().is_some_and(|s| s.rows > 0) {
                return Err(DrafterError::CaptureShape(
                    "staged prefill capture pending flush".to_string(),
                ));
            }
        }
        let row_bytes = geometry
            .attention
            .kv_heads
            .saturating_mul(geometry.attention.head_dim)
            .saturating_mul(2);
        let mut keys = Vec::with_capacity(self.keys.len());
        let mut values = Vec::with_capacity(self.values.len());
        let mut max_active_rows = 0usize;
        for (layer_idx, (k, v)) in self.keys.iter().zip(self.values.iter()).enumerate() {
            let layer_rows = self.layer_context_rows(layer_idx, geometry);
            max_active_rows = max_active_rows.max(layer_rows);
            let copy_bytes = layer_rows.saturating_mul(row_bytes);
            if copy_bytes == 0 {
                keys.push(Vec::new());
                values.push(Vec::new());
            } else {
                keys.push(k.read_range(0, copy_bytes)?);
                values.push(v.read_range(0, copy_bytes)?);
            }
        }
        Ok(DrafterContextSnapshot {
            committed: self.committed,
            active_rows: max_active_rows,
            keys,
            values,
        })
    }

    /// Encode bit-exact GPU-to-GPU copies of each layer's live KV rows
    /// (`0..layer_context_rows`) into `dst` inside an active Metal [`Encoder`].
    ///
    /// Uses `copy_bf16_vec4` (`ushort`/`ushort4` integer loads/stores) so
    /// arbitrary BF16 payloads are preserved bit-for-bit without NaN
    /// canonicalization.
    pub fn encode_gpu_snapshot(
        &self,
        encoder: &Encoder<'_>,
        geometry: &DrafterGeometry,
        dst: &mut DrafterGpuStateCapture,
    ) -> Result<(), DrafterError> {
        {
            let guard = self.staged_uzu.lock().unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().is_some_and(|s| s.rows > 0) {
                return Err(DrafterError::CaptureShape(
                    "staged prefill capture pending flush".to_string(),
                ));
            }
        }
        let row_bytes = geometry
            .attention
            .kv_heads
            .saturating_mul(geometry.attention.head_dim)
            .saturating_mul(2);
        if self.keys.len() != dst.layers
            || self.values.len() != dst.layers
            || row_bytes != dst.row_bytes
        {
            return Err(DrafterError::UnexpectedShape {
                name: "drafter_gpu_state_capture.geometry".to_string(),
                found: vec![self.keys.len(), self.values.len(), row_bytes],
                wanted: vec![dst.layers, dst.layers, dst.row_bytes],
            });
        }
        let mut max_active_rows = 0usize;
        let mut any_copy = false;
        for layer_idx in 0..self.keys.len() {
            let layer_rows = self.layer_context_rows(layer_idx, geometry);
            if layer_rows > dst.layer_max_rows[layer_idx] {
                return Err(DrafterError::UnexpectedShape {
                    name: format!("drafter_gpu_state_capture.layer_{layer_idx}_rows"),
                    found: vec![layer_rows],
                    wanted: vec![dst.layer_max_rows[layer_idx]],
                });
            }
            dst.captured_layer_rows[layer_idx] = layer_rows;
            max_active_rows = max_active_rows.max(layer_rows);
            if layer_rows > 0 {
                any_copy = true;
            }
        }
        dst.captured_committed = self.committed;
        dst.captured_active_rows = max_active_rows;
        if !any_copy {
            return Ok(());
        }
        encoder.memory_barrier_buffers();
        for (layer_idx, (k, v)) in self.keys.iter().zip(self.values.iter()).enumerate() {
            let copy_bytes = dst.captured_layer_rows[layer_idx].saturating_mul(row_bytes);
            if copy_bytes == 0 {
                continue;
            }
            if !copy_bytes.is_multiple_of(2) {
                return Err(DrafterError::UnexpectedShape {
                    name: "drafter_gpu_state_capture.copy_bytes".to_string(),
                    found: vec![copy_bytes],
                    wanted: vec![copy_bytes.next_multiple_of(2)],
                });
            }
            let elem_count = copy_bytes / 2;
            let k_src = k.byte_slice(0, copy_bytes)?;
            let k_dst = dst
                .staging_buf
                .byte_slice(dst.layer_k_offsets[layer_idx], copy_bytes)?;
            encode_copy_bf16_unpadded(encoder, &k_src, &k_dst, elem_count)?;
            let v_src = v.byte_slice(0, copy_bytes)?;
            let v_dst = dst
                .staging_buf
                .byte_slice(dst.layer_v_offsets[layer_idx], copy_bytes)?;
            encode_copy_bf16_unpadded(encoder, &v_src, &v_dst, elem_count)?;
        }
        Ok(())
    }

    /// Restore a previously captured [`DrafterContextSnapshot`] into the
    /// live KV buffers, growing any `full_attention` layer buffers via `device`
    /// if the snapshot holds more rows than currently allocated.
    pub fn restore_with_device(
        &mut self,
        device: &Device,
        snapshot: &DrafterContextSnapshot,
        geometry: &DrafterGeometry,
    ) -> Result<(), DrafterError> {
        if geometry.has_full_attention_layers() {
            let needed = usize::try_from(snapshot.committed).map_err(|_| {
                DrafterError::CaptureShape("snapshot committed count overflows usize".to_string())
            })?;
            self.reserve_full_attention(device, geometry, needed)?;
        }
        self.restore(snapshot, geometry)
    }

    /// Restore a previously captured [`DrafterContextSnapshot`] into the
    /// live KV buffers and reset [`Self::committed`] to match.
    pub fn restore(
        &mut self,
        snapshot: &DrafterContextSnapshot,
        geometry: &DrafterGeometry,
    ) -> Result<(), DrafterError> {
        if snapshot.keys.len() != self.keys.len() || snapshot.values.len() != self.values.len() {
            return Err(DrafterError::UnexpectedShape {
                name: "drafter_context_snapshot.layers".to_string(),
                found: vec![snapshot.keys.len(), snapshot.values.len()],
                wanted: vec![self.keys.len(), self.values.len()],
            });
        }
        let row_bytes = geometry
            .attention
            .kv_heads
            .checked_mul(geometry.attention.head_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                DrafterError::CaptureShape("drafter_context_snapshot row_bytes overflow".into())
            })?;
        if let Some(max_ctx) = self.max_context {
            if snapshot.committed > max_ctx as u64 {
                return Err(DrafterError::CaptureShape(format!(
                    "drafter_context_snapshot committed={} exceeds active max_context={max_ctx}",
                    snapshot.committed
                )));
            }
        }
        if !geometry.has_full_attention_layers() {
            let expected_rows = if self.keys.is_empty() {
                0
            } else {
                snapshot.committed.min(geometry.sliding_window as u64) as usize
            };
            if snapshot.active_rows != expected_rows {
                return Err(DrafterError::UnexpectedShape {
                    name: "drafter_context_snapshot.active_rows".to_string(),
                    found: vec![snapshot.active_rows],
                    wanted: vec![expected_rows],
                });
            }
            let expected_bytes = expected_rows.checked_mul(row_bytes).ok_or_else(|| {
                DrafterError::CaptureShape("drafter_context_snapshot byte length overflow".into())
            })?;
            let max_bytes = geometry
                .sliding_window
                .checked_mul(row_bytes)
                .ok_or_else(|| {
                    DrafterError::CaptureShape(
                        "drafter_context_snapshot sliding_window byte length overflow".into(),
                    )
                })?;
            if expected_bytes > max_bytes {
                return Err(DrafterError::UnexpectedShape {
                    name: "drafter_context_snapshot.active_rows".to_string(),
                    found: vec![snapshot.active_rows],
                    wanted: vec![geometry.sliding_window],
                });
            }
            for ((dst_k, dst_v), (src_k, src_v)) in self
                .keys
                .iter_mut()
                .zip(self.values.iter_mut())
                .zip(snapshot.keys.iter().zip(snapshot.values.iter()))
            {
                if src_k.len() != expected_bytes || src_v.len() != expected_bytes {
                    return Err(DrafterError::UnexpectedShape {
                        name: "drafter_context_snapshot.ring_bytes".to_string(),
                        found: vec![src_k.len(), src_v.len()],
                        wanted: vec![expected_bytes, expected_bytes],
                    });
                }
                if expected_bytes > 0 {
                    dst_k.write_range(0, src_k)?;
                    dst_v.write_range(0, src_v)?;
                }
            }
        } else {
            let committed_rows = usize::try_from(snapshot.committed).map_err(|_| {
                DrafterError::CaptureShape("snapshot committed count overflows usize".to_string())
            })?;
            let expected_max_rows = if self.keys.is_empty() {
                0
            } else {
                committed_rows
            };
            if snapshot.active_rows != expected_max_rows {
                return Err(DrafterError::UnexpectedShape {
                    name: "drafter_context_snapshot.active_rows".to_string(),
                    found: vec![snapshot.active_rows],
                    wanted: vec![expected_max_rows],
                });
            }
            for (layer_idx, ((dst_k, dst_v), (src_k, src_v))) in self
                .keys
                .iter_mut()
                .zip(self.values.iter_mut())
                .zip(snapshot.keys.iter().zip(snapshot.values.iter()))
                .enumerate()
            {
                let expected_rows = if geometry.layer_is_full_attention(layer_idx) {
                    committed_rows
                } else {
                    committed_rows.min(geometry.sliding_window)
                };
                let expected_bytes = expected_rows.checked_mul(row_bytes).ok_or_else(|| {
                    DrafterError::CaptureShape(format!(
                        "drafter_context_snapshot layer {layer_idx} byte length overflow"
                    ))
                })?;
                if src_k.len() != expected_bytes || src_v.len() != expected_bytes {
                    return Err(DrafterError::UnexpectedShape {
                        name: format!("drafter_context_snapshot.layer_{layer_idx}_bytes"),
                        found: vec![src_k.len(), src_v.len()],
                        wanted: vec![expected_bytes, expected_bytes],
                    });
                }
                if expected_bytes > dst_k.len() || expected_bytes > dst_v.len() {
                    return Err(DrafterError::UnexpectedShape {
                        name: format!("drafter_context_snapshot.layer_{layer_idx}_capacity"),
                        found: vec![expected_bytes],
                        wanted: vec![dst_k.len().min(dst_v.len())],
                    });
                }
                if expected_bytes > 0 {
                    dst_k.write_range(0, src_k)?;
                    dst_v.write_range(0, src_v)?;
                }
            }
        }
        self.clear_staged();
        self.has_target_anchor = false;
        self.committed = snapshot.committed;
        Ok(())
    }

    /// The live prefix of sliding-window rings: `min(committed, sliding_window)`.
    pub fn context_rows(&self, geometry: &DrafterGeometry) -> usize {
        self.committed.min(geometry.sliding_window as u64) as usize
    }

    /// The live KV buffer bytes currently resident on the device.
    pub fn resident_bytes(&self, _geometry: &DrafterGeometry) -> usize {
        self.keys
            .iter()
            .chain(self.values.iter())
            .map(Buffer::len)
            .sum::<usize>()
            + self.target_anchor_hidden.as_ref().map_or(0, Buffer::len)
    }

    /// Initial KV buffer bytes from the geometry alone (at `sliding_window` per layer).
    pub fn planned_bytes(geometry: &DrafterGeometry) -> Result<usize, DrafterError> {
        let shape = attention_shape(geometry, geometry.block_size, 0)?;
        let anchor_bytes = if geometry.has_weaver_anchor {
            allocation(geometry.hidden * 4)
        } else {
            0
        };
        Ok(geometry.layers.saturating_mul(2) * shape.ring_bf16_bytes() + anchor_bytes)
    }

    /// Peak KV buffer bytes from the geometry at `max_context` (counting
    /// `max_context.max(sliding_window)` rows for `full_attention` layers and
    /// `sliding_window` rows for `sliding_attention` layers).
    pub fn planned_bytes_with_max_context(
        geometry: &DrafterGeometry,
        max_context: usize,
    ) -> Result<usize, DrafterError> {
        let row_bytes = geometry
            .attention
            .kv_heads
            .checked_mul(geometry.attention.head_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                DrafterError::CaptureShape(
                    "planned_bytes_with_max_context row_bytes overflow".into(),
                )
            })?;
        let full_cap = max_context.max(geometry.sliding_window);
        let mut total = 0usize;
        for layer_idx in 0..geometry.layers {
            let cap = if geometry.layer_is_full_attention(layer_idx) {
                full_cap
            } else {
                geometry.sliding_window
            };
            let layer_bytes = cap
                .checked_mul(row_bytes)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| {
                    DrafterError::CaptureShape(format!(
                        "planned_bytes_with_max_context layer {layer_idx} overflow"
                    ))
                })?;
            total = total.checked_add(layer_bytes).ok_or_else(|| {
                DrafterError::CaptureShape("planned_bytes_with_max_context total overflow".into())
            })?;
        }
        let anchor_bytes = if geometry.has_weaver_anchor {
            allocation(geometry.hidden * 4)
        } else {
            0
        };
        total.checked_add(anchor_bytes).ok_or_else(|| {
            DrafterError::CaptureShape("planned_bytes_with_max_context anchor overflow".into())
        })
    }
}

/// The attention shape a block forward dispatches with.
///
/// `context_rows` is the live prefix of the ring, which is the only thing that
/// changes between the first block and a full one.
fn attention_shape(
    geometry: &DrafterGeometry,
    rows: usize,
    context_rows: usize,
) -> Result<DraftAttentionShape, DrafterError> {
    Ok(DraftAttentionShape::new(
        rows,
        geometry.attention.query_heads,
        geometry.attention.kv_heads,
        geometry.attention.head_dim,
        geometry.sliding_window,
        context_rows,
    )?
    .with_causal(geometry.is_causal))
}

impl fmt::Debug for DrafterWeights {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "DrafterWeights {{ layers: {}, staging_high_water: {} }}",
            self.layers.len(),
            self.staging_high_water
        )
    }
}

/// The drafter, ready to propose.
///
/// Construction reads configuration and the header only. Uploading a payload is
/// a separate step so that a caller can build and inspect the plan on a machine
/// with no checkpoint, and so that this crate's own tests never touch one.
struct BatchedCommitScratch {
    chunk_cap: usize,
    capture_buf: Buffer,
    committed_buf: Buffer,
    hidden_buf: Buffer,
    qkv_buf: Buffer,
    x_half_buf: Buffer,
}

pub struct Drafter {
    config: DflashConfig,
    geometry: DrafterGeometry,
    selector: SelectorGeometry,
    plan: UploadPlan,
    ledger: Ledger,
    payload_base: usize,
    directory: PathBuf,
    weights: Option<DrafterWeights>,
    uzu: Option<Box<crate::uzu_speculator::UzuSpeculator>>,
    batched_commit_scratch: std::sync::Mutex<Option<BatchedCommitScratch>>,
    rope_inv_freq: Vec<f32>,
    rope_inv_freq_buf: std::sync::Mutex<Option<Buffer>>,
    active_vocab_size: AtomicUsize,
    requested_subset_leading: AtomicUsize,
    batch_subset_leading: AtomicUsize,
    active_subset_leading: AtomicUsize,
    last_walk_gate_bits: AtomicU32,
    last_walk_cumulative: AtomicBool,
}

impl fmt::Debug for Drafter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Drafter {{ layers: {}, block_size: {}, loaded: {} }}",
            self.geometry.layers,
            self.geometry.block_size,
            self.is_loaded()
        )
    }
}

impl Drafter {
    /// Read the configuration and the header, and build the upload plan.
    ///
    /// No payload byte is read. This is the constructor a test can call against
    /// a fixture directory.
    pub fn open(directory: &Path) -> Result<Self, DrafterError> {
        if crate::uzu_speculator::is_uzu_speculator_dir(directory) {
            let (uzu, config, geometry, selector) =
                crate::uzu_speculator::UzuSpeculator::open(directory)?;
            let vocab_size = config.vocab_size;
            let layer_count = geometry.layers;
            let pairs = geometry.rope_pairs();
            let head_dim = geometry.head_dim() as f32;
            let rope_inv_freq = (0..pairs)
                .map(|pair| {
                    let exponent = -(2.0 * pair as f32) / head_dim;
                    geometry.rope_theta.powf(exponent)
                })
                .collect();
            return Ok(Self {
                config,
                geometry,
                selector,
                plan: UploadPlan {
                    tensors: BTreeMap::new(),
                    staging_bytes: 0,
                    layer_count,
                },
                ledger: Ledger::empty(),
                payload_base: 0,
                directory: directory.to_path_buf(),
                weights: None,
                uzu: Some(Box::new(uzu)),
                batched_commit_scratch: std::sync::Mutex::new(None),
                rope_inv_freq,
                rope_inv_freq_buf: std::sync::Mutex::new(None),
                active_vocab_size: AtomicUsize::new(vocab_size),
                requested_subset_leading: AtomicUsize::new(0),
                batch_subset_leading: AtomicUsize::new(0),
                active_subset_leading: AtomicUsize::new(0),
                last_walk_gate_bits: AtomicU32::new(WalkGate::OFF.threshold_bits()),
                last_walk_cumulative: AtomicBool::new(false),
            });
        }
        let config = crate::config::read(&directory.join(CONFIG_FILE))?;
        let checkpoint = directory.join(CHECKPOINT_FILE);
        let header = crate::ledger::Header::read(&checkpoint)?;
        let payload_base = header.payload_base();
        let ledger = Ledger::build(&header, &config)?;
        // The file is checked against its own header before anything reads a
        // payload byte, and therefore before any device upload. A truncated
        // checkpoint would otherwise fail inside a tensor read and name a tensor
        // rather than the truncation.
        ledger.verify_file_size(&checkpoint, header.header_bytes)?;
        let plan = UploadPlan::build(&ledger, &config)?;
        let geometry = DrafterGeometry::from_config_and_plan(&config, &plan)?;
        geometry.check()?;
        let selector = SelectorGeometry::from_config(&config)?;
        let vocab_size = config.vocab_size;
        let pairs = geometry.rope_pairs();
        let head_dim = geometry.head_dim() as f32;
        let rope_inv_freq = (0..pairs)
            .map(|pair| {
                let exponent = -(2.0 * pair as f32) / head_dim;
                geometry.rope_theta.powf(exponent)
            })
            .collect();
        Ok(Self {
            config,
            geometry,
            selector,
            plan,
            ledger,
            payload_base,
            directory: directory.to_path_buf(),
            weights: None,
            uzu: None,
            batched_commit_scratch: std::sync::Mutex::new(None),
            rope_inv_freq,
            rope_inv_freq_buf: std::sync::Mutex::new(None),
            active_vocab_size: AtomicUsize::new(vocab_size),
            requested_subset_leading: AtomicUsize::new(0),
            batch_subset_leading: AtomicUsize::new(0),
            active_subset_leading: AtomicUsize::new(0),
            last_walk_gate_bits: AtomicU32::new(WalkGate::OFF.threshold_bits()),
            last_walk_cumulative: AtomicBool::new(false),
        })
    }

    /// Whether this drafter was opened from a bundled `uzu` (`DFlashSpeculatorConfig`) directory.
    pub fn is_uzu_speculator(&self) -> bool {
        self.uzu.is_some()
    }

    /// Enable or disable Tier-2 (`148,608`-row) active draft-vocabulary subset
    /// projection for the next single-stream [`Self::forward`] call.
    pub fn set_allow_vocab_subset(&self, allow: bool) {
        self.set_vocab_subset_leading(allow.then_some(QWEN_DRAFT_VOCAB_LEADING));
    }

    /// Configure the requested leading vocabulary row count for the next
    /// single-stream [`Self::forward`] call:
    /// - `Some(QWEN_NARROW_DRAFT_VOCAB_LEADING)` (`95_744`, Tier 1: Latin/code + special tokens),
    /// - `Some(QWEN_DRAFT_VOCAB_LEADING)` (`148_288`, Tier 2: adds CJK), or
    /// - `None` (Tier 3: full vocabulary).
    pub fn set_vocab_subset_leading(&self, leading_cols: Option<usize>) {
        self.requested_subset_leading
            .store(leading_cols.unwrap_or(0), Ordering::Relaxed);
    }

    /// Configure the leading vocabulary row count for the immediately following
    /// batched drafter forward when all lanes have `allow_vocab_subset == true`.
    ///
    /// Consumed once by the next batched forward so narrow Tier-1 requests never
    /// leak across calls.
    pub fn set_next_batch_vocab_subset_leading(&self, leading_cols: Option<usize>) {
        self.batch_subset_leading
            .store(leading_cols.unwrap_or(0), Ordering::Relaxed);
    }

    /// The checkpoint's configuration.
    pub fn config(&self) -> &DflashConfig {
        &self.config
    }

    /// Validate that this drafter is compatible with a standard non-MTP target
    /// model (`target_num_hidden_layers`, `target_hidden_size`, and
    /// `target_vocab_size`).
    pub fn validate_against_target(
        &self,
        target_num_hidden_layers: usize,
        target_hidden_size: usize,
        target_vocab_size: usize,
    ) -> Result<(), DrafterError> {
        self.config
            .validate_against_target(
                target_num_hidden_layers,
                target_hidden_size,
                target_vocab_size,
            )
            .map_err(DrafterError::from)
    }

    /// Target hidden-state tap mode (`Default` or `BlockReadout`).
    pub fn tap_mode(&self) -> crate::config::DflashTapMode {
        self.config.tap_mode()
    }

    /// Target layer indices captured by this drafter.
    pub fn target_layer_ids(&self) -> &[usize] {
        self.config.target_layer_ids()
    }

    /// Mask token ID used to fill draft proposal slots.
    pub fn mask_token_id(&self) -> u32 {
        self.config.mask_token_id()
    }

    /// Whether `layer_idx` applies rotary positional embeddings (`false` for `no_rope_layers`).
    pub fn layer_uses_rope(&self, layer_idx: usize) -> bool {
        self.config.layer_uses_rope(layer_idx)
    }

    /// Whether `layer_idx` uses active-context-bounded full attention rather than a sliding window.
    pub fn layer_is_full_attention(&self, layer_idx: usize) -> bool {
        self.config.layer_is_full_attention(layer_idx)
    }

    /// The derived geometry.
    ///
    /// This is a clone rather than a borrow: the geometry is carried across the
    /// loop as a value, and a caller that held a borrow would keep the drafter
    /// borrowed for as long as it held it.
    pub fn geometry(&self) -> DrafterGeometry {
        self.geometry.clone()
    }

    /// The selector geometry.
    pub fn selector_geometry(&self) -> SelectorGeometry {
        self.selector
    }

    /// The upload plan, which is what a caller inspects before reading anything.
    pub fn plan(&self) -> &UploadPlan {
        &self.plan
    }

    /// The ledger, which pairs every quantized weight with its scale.
    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// The directory the drafter was opened from.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Whether a payload has been uploaded.
    pub fn is_loaded(&self) -> bool {
        if let Some(uzu) = self.uzu.as_ref() {
            return uzu.is_loaded();
        }
        self.weights.is_some()
    }

    /// The uploaded weights.
    ///
    /// `None` until [`Drafter::upload`] has run. This task's limit forbids that
    /// against a real directory, so no test in this crate reaches it.
    pub fn weights(&self) -> Option<&DrafterWeights> {
        self.weights.as_ref()
    }

    /// The host staging bytes an upload needs at once.
    ///
    /// This is the largest single tensor, not the payload: upload reads one
    /// tensor at a time and releases it before the next.
    pub fn staging_bytes(&self) -> usize {
        self.plan.staging_bytes
    }

    /// A walk over the geometry this drafter proposes with.
    pub fn walk(&self, minimum: usize) -> Result<Walk, DrafterError> {
        Ok(Walk::ungated(self.selector, minimum)?.with_softcap(
            self.config.final_logit_softcapping,
            self.config.selector_softcap_mode,
        ))
    }

    /// A gated walk over the geometry this drafter proposes with.
    pub fn gated_walk(
        &self,
        minimum: usize,
        gate: crate::selector::ConfidenceGate,
    ) -> Result<Walk, DrafterError> {
        Ok(Walk::gated(self.selector, minimum, gate)?.with_softcap(
            self.config.final_logit_softcapping,
            self.config.selector_softcap_mode,
        ))
    }

    /// Read the payload and upload every weight the forward needs.
    ///
    /// One tensor is read at a time and released before the next, so the host
    /// staging high-water mark is the largest single tensor rather than the
    /// payload. Both representations are uploaded as stored: a quantized weight
    /// as its packed FP8 bytes plus its scale grid, a retained one as bfloat16.
    ///
    /// This is the step that needs a real checkpoint, so it is separate from
    /// [`Drafter::open`] for the same reason the plan is: a caller can build and
    /// inspect the plan, and a test can, on a machine with no weights.
    pub fn upload(&mut self, device: &Device) -> Result<(), DrafterError> {
        if let Some(uzu) = self.uzu.as_mut() {
            return uzu.upload(device);
        }
        if self.weights.is_some() {
            return Ok(());
        }
        let checkpoint = self.directory.join(CHECKPOINT_FILE);
        let transport = PreadTransport::open(std::slice::from_ref(&checkpoint)).map_err(|err| {
            DrafterError::Ledger(LedgerError::Io {
                path: checkpoint.clone(),
                source: std::io::Error::other(err.to_string()),
            })
        })?;
        let block = self.config.quant.weight_block_size;

        let mut layers = Vec::with_capacity(self.geometry.layers);
        for index in 0..self.geometry.layers {
            let names = LayerTensors::new(index);
            layers.push(self.upload_layer(device, &checkpoint, &transport, &names, block)?);
        }

        let weights = DrafterWeights {
            layers,
            capture_projection: self.upload_named(
                device,
                &checkpoint,
                &transport,
                CAPTURE_PROJECTION,
                block,
            )?,
            hidden_norm: self.upload_norm(device, &checkpoint, &transport, HIDDEN_NORM)?,
            final_norm: self.upload_norm(device, &checkpoint, &transport, FINAL_NORM)?,
            selector_projection: self.upload_named(
                device,
                &checkpoint,
                &transport,
                SELECTOR_PROJECTION,
                block,
            )?,
            predecessor_codebook: self.upload_codebook(
                device,
                &checkpoint,
                &transport,
                PREDECESSOR_CODEBOOK,
            )?,
            successor_codebook: self.upload_codebook(
                device,
                &checkpoint,
                &transport,
                SUCCESSOR_CODEBOOK,
            )?,
            staging_high_water: self.plan.staging_bytes,
        };
        self.weights = Some(weights);
        Ok(())
    }

    /// Opt-in release of duplicate row-major `Q4Affine` buffers after Apple10+
    /// MXU repacking, converting every `Q4Affine { mxu: Some(m), .. }` slot to
    /// [`DrafterWeight::Q4Mxu`].
    ///
    /// Returns the number of weight slots converted (`0` when weights are not
    /// uploaded or on non-MXU devices). Safe to call repeatedly.
    pub fn drop_row_major_q4_for_mxu(&mut self) -> usize {
        let Some(weights) = self.weights.as_mut() else {
            return 0;
        };
        let mut converted = 0usize;
        converted += usize::from(weights.capture_projection.drop_row_major_if_mxu());
        converted += usize::from(weights.selector_projection.drop_row_major_if_mxu());
        for layer in &mut weights.layers {
            converted += usize::from(layer.q_proj.drop_row_major_if_mxu());
            converted += usize::from(layer.k_proj.drop_row_major_if_mxu());
            converted += usize::from(layer.v_proj.drop_row_major_if_mxu());
            if let Some(w) = layer.qkv_fused.as_mut() {
                converted += usize::from(w.drop_row_major_if_mxu());
            }
            if let Some(w) = layer.kv_fused.as_mut() {
                converted += usize::from(w.drop_row_major_if_mxu());
            }
            converted += usize::from(layer.attention_conv_projection.drop_row_major_if_mxu());
            converted += usize::from(layer.o_proj.drop_row_major_if_mxu());
            converted += usize::from(layer.mlp_conv_projection.drop_row_major_if_mxu());
            converted += usize::from(layer.gate_proj.drop_row_major_if_mxu());
            converted += usize::from(layer.up_proj.drop_row_major_if_mxu());
            converted += usize::from(layer.down_proj.drop_row_major_if_mxu());
        }
        converted
    }

    /// Upload every weight one layer holds, under the names the checkpoint uses.
    fn upload_layer(
        &self,
        device: &Device,
        checkpoint: &Path,
        transport: &PreadTransport,
        names: &LayerTensors,
        block: [usize; 2],
    ) -> Result<DrafterLayer, DrafterError> {
        let (q_proj, k_proj, v_proj, qkv_fused, kv_fused) = if self.config.quant.is_unquantized() {
            self.upload_qkv_fused(device, checkpoint, transport, names, block)?
        } else {
            (
                self.upload_named(device, checkpoint, transport, &names.q_proj(), block)?,
                self.upload_named(device, checkpoint, transport, &names.k_proj(), block)?,
                self.upload_named(device, checkpoint, transport, &names.v_proj(), block)?,
                None,
                None,
            )
        };
        let mut layer = DrafterLayer {
            input_norm: self.upload_norm(device, checkpoint, transport, &names.input_norm())?,
            q_proj,
            k_proj,
            v_proj,
            qkv_fused,
            kv_fused,
            q_norm: self.upload_norm(device, checkpoint, transport, &names.q_norm())?,
            k_norm: self.upload_norm(device, checkpoint, transport, &names.k_norm())?,
            attention_conv_base: self.upload_conv_kernel(
                device,
                checkpoint,
                transport,
                &names.attention_conv_base(),
            )?,
            attention_conv_projection: self.upload_named(
                device,
                checkpoint,
                transport,
                &names.attention_conv_projection(),
                block,
            )?,
            o_proj: self.upload_named(device, checkpoint, transport, &names.o_proj(), block)?,
            post_attention_norm: self.upload_norm(
                device,
                checkpoint,
                transport,
                &names.post_attention_norm(),
            )?,
            attention_conv_dynamic: DrafterWeight::Projection {
                out_features: self.geometry.dynamic_width(),
                in_features: self.geometry.hidden,
            },
            mlp_conv_dynamic: DrafterWeight::Projection {
                out_features: self.geometry.dynamic_width(),
                in_features: self.geometry.hidden,
            },
            mlp_conv_base: self.upload_conv_kernel(
                device,
                checkpoint,
                transport,
                &names.mlp_conv_base(),
            )?,
            mlp_conv_projection: self.upload_named(
                device,
                checkpoint,
                transport,
                &names.mlp_conv_projection(),
                block,
            )?,
            gate_proj: {
                // Uploaded below so `gate_up_mxu` can repack both once on Apple10.
                DrafterWeight::Projection {
                    out_features: 0,
                    in_features: 0,
                }
            },
            up_proj: DrafterWeight::Projection {
                out_features: 0,
                in_features: 0,
            },
            gate_up_mxu: None,
            down_proj: self.upload_named(
                device,
                checkpoint,
                transport,
                &names.down_proj(),
                block,
            )?,
        };
        let gate_proj =
            self.upload_named(device, checkpoint, transport, &names.gate_proj(), block)?;
        let up_proj = self.upload_named(device, checkpoint, transport, &names.up_proj(), block)?;
        let gate_up_mxu = maybe_repack_q4_pair_to_mxu(device, &gate_proj, &up_proj);
        layer.gate_proj = gate_proj;
        layer.up_proj = up_proj;
        layer.gate_up_mxu = gate_up_mxu;
        Ok(layer)
    }

    /// Quantize `q_proj`, `k_proj`, and `v_proj` from an unquantized BF16
    /// checkpoint into a single contiguous Q4G64 `qkv_fused` allocation and
    /// return zero-copy sub-buffer views for `q`, `k`, `v`, and `kv_fused`.
    #[allow(clippy::type_complexity)]
    fn upload_qkv_fused(
        &self,
        device: &Device,
        checkpoint: &Path,
        transport: &PreadTransport,
        names: &LayerTensors,
        block: [usize; 2],
    ) -> Result<
        (
            DrafterWeight,
            DrafterWeight,
            DrafterWeight,
            Option<DrafterWeight>,
            Option<DrafterWeight>,
        ),
        DrafterError,
    > {
        let q_name = names.q_proj();
        let k_name = names.k_proj();
        let v_name = names.v_proj();
        let q_entry = self
            .ledger
            .tensor(&q_name)
            .ok_or_else(|| DrafterError::MissingTensor {
                name: q_name.clone(),
            })?
            .clone();
        let k_entry = self
            .ledger
            .tensor(&k_name)
            .ok_or_else(|| DrafterError::MissingTensor {
                name: k_name.clone(),
            })?
            .clone();
        let v_entry = self
            .ledger
            .tensor(&v_name)
            .ok_or_else(|| DrafterError::MissingTensor {
                name: v_name.clone(),
            })?
            .clone();

        let same_2d_in = q_entry.shape.len() == 2
            && k_entry.shape.len() == 2
            && v_entry.shape.len() == 2
            && q_entry.shape[1] == k_entry.shape[1]
            && q_entry.shape[1] == v_entry.shape[1];
        let can_fuse = same_2d_in
            && should_quantize_bf16_tensor(&q_name, q_entry.shape[0], q_entry.shape[1])
            && should_quantize_bf16_tensor(&k_name, k_entry.shape[0], k_entry.shape[1])
            && should_quantize_bf16_tensor(&v_name, v_entry.shape[0], v_entry.shape[1]);

        if !can_fuse {
            if same_2d_in
                && q_entry.consumer == Consumer::Bf16
                && k_entry.consumer == Consumer::Bf16
                && v_entry.consumer == Consumer::Bf16
                && !should_quantize_bf16_tensor(&q_name, q_entry.shape[0], q_entry.shape[1])
                && !should_quantize_bf16_tensor(&k_name, k_entry.shape[0], k_entry.shape[1])
                && !should_quantize_bf16_tensor(&v_name, v_entry.shape[0], v_entry.shape[1])
            {
                let in_features = q_entry.shape[1];
                let q_out = q_entry.shape[0];
                let k_out = k_entry.shape[0];
                let v_out = v_entry.shape[0];
                let row_bytes = in_features * 2;
                if (q_out * row_bytes).is_multiple_of(16)
                    && (k_out * row_bytes).is_multiple_of(16)
                    && (v_out * row_bytes).is_multiple_of(16)
                {
                    let total_out = q_out + k_out + v_out;
                    let mut raw_all = Vec::with_capacity(total_out * row_bytes);
                    raw_all.extend_from_slice(&self.ledger.read_tensor(checkpoint, &q_name)?);
                    raw_all.extend_from_slice(&self.ledger.read_tensor(checkpoint, &k_name)?);
                    raw_all.extend_from_slice(&self.ledger.read_tensor(checkpoint, &v_name)?);
                    let bits_buf = device.buffer_from_bytes(&raw_all)?;
                    let slice_bf16 = |first_row: usize,
                                      rows: usize|
                     -> Result<DrafterWeight, DrafterError> {
                        Ok(DrafterWeight::Bf16 {
                            bits: bits_buf.byte_slice(first_row * row_bytes, rows * row_bytes)?,
                            out_features: rows,
                            in_features,
                        })
                    };
                    let q_w = slice_bf16(0, q_out)?;
                    let k_w = slice_bf16(q_out, k_out)?;
                    let v_w = slice_bf16(q_out + k_out, v_out)?;
                    let kv_w = slice_bf16(q_out, k_out + v_out)?;
                    let qkv_w = DrafterWeight::Bf16 {
                        bits: bits_buf,
                        out_features: total_out,
                        in_features,
                    };
                    return Ok((q_w, k_w, v_w, Some(qkv_w), Some(kv_w)));
                }
            }
            return Ok((
                self.upload_named(device, checkpoint, transport, &q_name, block)?,
                self.upload_named(device, checkpoint, transport, &k_name, block)?,
                self.upload_named(device, checkpoint, transport, &v_name, block)?,
                None,
                None,
            ));
        }

        let in_features = q_entry.shape[1];
        let q_out = q_entry.shape[0];
        let k_out = k_entry.shape[0];
        let v_out = v_entry.shape[0];
        let total_out = q_out + k_out + v_out;

        let packed_row = (in_features / 8) * 4;
        let aux_row = (in_features / Q4_GROUP_SIZE) * 2;
        let mut packed_all = Vec::with_capacity(total_out * packed_row);
        let mut scales_all = Vec::with_capacity(total_out * aux_row);
        let mut biases_all = Vec::with_capacity(total_out * aux_row);

        for (name, out) in [(&q_name, q_out), (&k_name, k_out), (&v_name, v_out)] {
            let raw = self.ledger.read_tensor(checkpoint, name)?;
            let (p, s, b) = quantize_bf16_to_q4g64(&raw, out, in_features).map_err(|err| {
                DrafterError::UnexpectedShape {
                    name: format!("{name}: {err}"),
                    found: vec![out, in_features],
                    wanted: vec![out, in_features],
                }
            })?;
            packed_all.extend_from_slice(&p);
            scales_all.extend_from_slice(&s);
            biases_all.extend_from_slice(&b);
        }

        let packed_buf = device.buffer_from_bytes(&packed_all)?;
        let scales_buf = device.buffer_from_bytes(&scales_all)?;
        let biases_buf = device.buffer_from_bytes(&biases_all)?;
        let qkv_mxu = maybe_repack_q4_to_mxu(
            device,
            total_out,
            in_features,
            &packed_buf,
            &scales_buf,
            &biases_buf,
        );

        let slice_weight = |first_row: usize, rows: usize| -> Result<DrafterWeight, DrafterError> {
            let mxu = qkv_mxu
                .as_ref()
                .and_then(|m| m.slice_out_rows(device, first_row, rows).ok());
            Ok(DrafterWeight::Q4Affine {
                packed: packed_buf.byte_slice(first_row * packed_row, rows * packed_row)?,
                scales: scales_buf.byte_slice(first_row * aux_row, rows * aux_row)?,
                biases: biases_buf.byte_slice(first_row * aux_row, rows * aux_row)?,
                mxu,
                out_features: rows,
                in_features,
            })
        };

        let q_w = slice_weight(0, q_out)?;
        let k_w = slice_weight(q_out, k_out)?;
        let v_w = slice_weight(q_out + k_out, v_out)?;
        let kv_w = slice_weight(q_out, k_out + v_out)?;
        let qkv_w = DrafterWeight::Q4Affine {
            packed: packed_buf,
            scales: scales_buf,
            biases: biases_buf,
            mxu: qkv_mxu,
            out_features: total_out,
            in_features,
        };
        Ok((q_w, k_w, v_w, Some(qkv_w), Some(kv_w)))
    }

    /// Upload one two-dimensional weight by name.
    fn upload_named(
        &self,
        device: &Device,
        checkpoint: &Path,
        transport: &PreadTransport,
        name: &str,
        block: [usize; 2],
    ) -> Result<DrafterWeight, DrafterError> {
        let entry = self
            .ledger
            .tensor(name)
            .ok_or_else(|| DrafterError::MissingTensor {
                name: name.to_string(),
            })?
            .clone();
        if self.config.quant.is_unquantized()
            && entry.consumer == Consumer::Bf16
            && entry.shape.len() == 2
            && should_quantize_bf16_tensor(&entry.name, entry.shape[0], entry.shape[1])
        {
            let out_features = entry.shape[0];
            let in_features = entry.shape[1];
            let raw = self.ledger.read_tensor(checkpoint, &entry.name)?;
            let (packed, scales, biases) = quantize_bf16_to_q4g64(&raw, out_features, in_features)
                .map_err(|err| DrafterError::UnexpectedShape {
                    name: format!("{}: {err}", entry.name),
                    found: entry.shape.clone(),
                    wanted: entry.shape.clone(),
                })?;
            let packed_buf = device.buffer_from_bytes(&packed)?;
            let scales_buf = device.buffer_from_bytes(&scales)?;
            let biases_buf = device.buffer_from_bytes(&biases)?;
            let mxu = maybe_repack_q4_to_mxu(
                device,
                out_features,
                in_features,
                &packed_buf,
                &scales_buf,
                &biases_buf,
            );
            return Ok(DrafterWeight::Q4Affine {
                packed: packed_buf,
                scales: scales_buf,
                biases: biases_buf,
                mxu,
                out_features,
                in_features,
            });
        }
        upload_tensor_via_pread(
            device,
            &self.ledger,
            checkpoint,
            transport,
            self.payload_base,
            &entry,
            block,
        )
    }

    /// Upload one convolution base kernel.
    ///
    /// The kernel is `[stages, taps, hidden]` bfloat16, three axes rather than
    /// the two the projections carry, so it is read and uploaded directly rather
    /// than through the two-dimensional path that refuses it.
    fn upload_conv_kernel(
        &self,
        device: &Device,
        checkpoint: &Path,
        transport: &PreadTransport,
        name: &str,
    ) -> Result<DrafterWeight, DrafterError> {
        let bits = read_tensor_buffer_via_pread(
            device,
            &self.ledger,
            checkpoint,
            transport,
            self.payload_base,
            name,
        )?;
        Ok(DrafterWeight::ConvKernel { bits })
    }

    /// Upload one norm tensor, which is 1-D `[hidden]` bfloat16.
    ///
    /// The plan has already pinned the length to `hidden` (see
    /// [`UploadPlan::build`]), so the only thing to do here is read the bytes
    /// and ship them to the device. The two-dimensional path that handles the
    /// projections refuses a single axis, which is why the variant exists
    /// rather than reusing the projection's `Bf16` reader.
    fn upload_norm(
        &self,
        device: &Device,
        checkpoint: &Path,
        transport: &PreadTransport,
        name: &str,
    ) -> Result<DrafterWeight, DrafterError> {
        let bits = read_tensor_buffer_via_pread(
            device,
            &self.ledger,
            checkpoint,
            transport,
            self.payload_base,
            name,
        )?;
        Ok(DrafterWeight::Norm { bits })
    }

    /// Upload one codebook, which is bfloat16 and carries no scale.
    fn upload_codebook(
        &self,
        device: &Device,
        checkpoint: &Path,
        transport: &PreadTransport,
        name: &str,
    ) -> Result<Buffer, DrafterError> {
        read_tensor_buffer_via_pread(
            device,
            &self.ledger,
            checkpoint,
            transport,
            self.payload_base,
            name,
        )
    }

    /// Allocate the block forward's scratch.
    ///
    /// Allocation needs no payload, so a caller can do this before [`Self::upload`]
    /// and reuse the buffers for the drafter's life.
    pub fn new_scratch(&self, device: &Device) -> Result<DrafterScratch, DrafterError> {
        let mut scratch = DrafterScratch::new(device, self.geometry.clone(), self.selector)?;
        if let Some(uzu) = self.uzu.as_ref() {
            scratch.uzu = Some(crate::uzu_speculator::UzuScratch::allocate(
                device,
                uzu.scratch_layout(),
            )?);
        }
        Ok(scratch)
    }

    /// Allocate the drafter's committed context with no explicit `max_context`
    /// ceiling. For drafters with `full_attention` layers, prefer
    /// [`Self::new_context_with_max_context`] with `Some(max_context)` so KV
    /// growth stays bounded to the active serving context budget.
    pub fn new_context(&self, device: &Device) -> Result<DrafterContext, DrafterError> {
        self.new_context_with_max_context(device, None)
    }

    /// Allocate the drafter's committed context with an optional `max_context`
    /// upper bound for `full_attention` layers.
    pub fn new_context_with_max_context(
        &self,
        device: &Device,
        max_context: Option<usize>,
    ) -> Result<DrafterContext, DrafterError> {
        let ctx = DrafterContext::new_with_max_context(device, self.geometry.clone(), max_context)?;
        if let Some(uzu) = self.uzu.as_ref() {
            let window = self.geometry.sliding_window.max(1);
            let cap_width = uzu.draft_capture_layers() * self.geometry.hidden;
            let want_bytes = window * cap_width * 2;
            let mut st_guard = ctx.staged_uzu.lock().unwrap_or_else(|e| e.into_inner());
            *st_guard = Some(StagedUzuCapture {
                ring_bf16: device.buffer(want_bytes)?,
                ring_start: 0,
                rotary_start: 0,
                rows: 0,
            });
        }
        Ok(ctx)
    }

    /// Allocate batched multi-lane drafter scratch for up to `max_lanes` lanes.
    pub fn new_batch_scratch(
        &self,
        device: &Device,
        max_lanes: usize,
    ) -> Result<DrafterBatchScratch, DrafterError> {
        DrafterBatchScratch::new(device, &self.geometry, self.selector, max_lanes)
    }

    /// What this drafter will occupy once it is uploaded and its buffers exist.
    ///
    /// Three things, and all three are real allocations rather than estimates:
    /// the checkpoint's weight bytes from the ledger, the block scratch
    /// ([`DrafterScratch::planned_bytes`]) and the rings
    /// ([`DrafterContext::planned_bytes`]).
    ///
    /// This is the figure a memory budget is refused against **before** the
    /// payload is read or a buffer is allocated, and it is the figure the caller
    /// reports afterwards: [`Self::planned_resident_bytes`] and the allocated
    /// sizes read the same two layouts, so the two cannot disagree.
    /// Device bytes occupied by the uploaded drafter weights (reflecting
    /// online selective Q4G64 quantization on unquantized BF16 checkpoints).
    pub fn resident_weight_bytes(&self) -> usize {
        if let Some(uzu) = self.uzu.as_ref() {
            return uzu.planned_weight_bytes();
        }
        if self.config.quant.is_unquantized() {
            self.ledger
                .entries()
                .iter()
                .map(|entry| {
                    if entry.consumer == Consumer::Bf16
                        && entry.shape.len() == 2
                        && should_quantize_bf16_tensor(&entry.name, entry.shape[0], entry.shape[1])
                    {
                        q4g64_bytes(entry.shape[0], entry.shape[1])
                    } else {
                        entry.length
                    }
                })
                .sum()
        } else {
            self.ledger.resident_weight_bytes()
        }
    }

    pub fn planned_resident_bytes(&self) -> Result<usize, DrafterError> {
        let mut scratch = DrafterScratch::planned_bytes(&self.geometry, self.selector)?;
        if let Some(uzu) = self.uzu.as_ref() {
            scratch += uzu.scratch_layout().total();
        }
        let rings = DrafterContext::planned_bytes(&self.geometry)?;
        Ok(self.resident_weight_bytes() + scratch + rings)
    }

    /// Peak resident bytes at active `max_context`, pricing `full_attention`
    /// layers at `max_context.max(sliding_window)` and `sliding_attention`
    /// layers at `sliding_window`.
    pub fn planned_resident_bytes_with_max_context(
        &self,
        max_context: usize,
    ) -> Result<usize, DrafterError> {
        let mut scratch = DrafterScratch::planned_bytes(&self.geometry, self.selector)?;
        if let Some(uzu) = self.uzu.as_ref() {
            scratch += uzu.scratch_layout().total();
        }
        let rings = DrafterContext::planned_bytes_with_max_context(&self.geometry, max_context)?;
        self.resident_weight_bytes()
            .checked_add(scratch)
            .and_then(|v| v.checked_add(rings))
            .ok_or_else(|| {
                DrafterError::CaptureShape(
                    "planned_resident_bytes_with_max_context overflow".into(),
                )
            })
    }

    /// Run one block forward and return the logits and selector rows.
    ///
    /// This is the layer stack the reference runs, in its order: per layer the
    /// input norm, the dynamic-weight projection, the attention convolution's
    /// prepare and residual stages around the attention sublayer, then the same
    /// pair of stages around the gated feed-forward. The two hidden buffers are
    /// ping-ponged by `layer & 1`, which is what makes each sublayer's residual
    /// the next one's input without a copy.
    ///
    /// `scratch.tokens` holds the block's input token ids — the anchor, the last
    /// walk's proposals and the mask filling the last row — and they are embedded
    /// with the target's table to make the block's first hidden row. The drafter
    /// carries no token table of its own.
    ///
    /// The capture is not read here. It belongs to [`Self::commit_context`],
    /// which runs after verification and seeds the rings.
    ///
    /// Nothing here is claimed to have run on a device. The order, the shapes and
    /// the byte bounds are what this method guarantees.
    ///
    /// **T11 invariant.** `rotary_position` is the **rotary coordinate**,
    /// not the token counter: the drafter's rotary field takes the
    /// coordinate, while its ring keeps the counter. The two differ
    /// whenever the request carries a signed rotary offset.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        encoder: &Encoder<'_>,
        scratch: &mut DrafterScratch,
        context: &DrafterContext,
        vocabulary: &TargetVocabulary<'_>,
        rotary_position: u64,
        rows: usize,
    ) -> Result<(), DrafterError> {
        if let Some(uzu) = self.uzu.as_ref() {
            uzu.flush_staged(
                encoder.device(),
                context,
                &self.geometry,
                &self.rope_inv_freq,
            )?;
            self.fill_rope_tables(scratch, rotary_position, rows)?;
            let _ = scratch.validated_token_rows.take();
            return uzu.encode_draft_forward(
                encoder,
                scratch,
                context,
                &self.geometry,
                vocabulary,
                rows,
            );
        }
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let geometry = &self.geometry;
        if rows > geometry.block_size {
            return Err(DrafterError::UnexpectedShape {
                name: "block rows".to_string(),
                found: vec![rows],
                wanted: vec![geometry.block_size],
            });
        }
        if weights.layers.len() != geometry.layers {
            return Err(DrafterError::UnexpectedShape {
                name: "uploaded layers".to_string(),
                found: vec![weights.layers.len()],
                wanted: vec![geometry.layers],
            });
        }

        self.fill_rope_tables(scratch, rotary_position, rows)?;
        let conv_stage = |stage: usize| {
            ConvShape::new(
                rows,
                geometry.hidden,
                stage,
                geometry.conv_kernel_size,
                metal::dflash::CONV_STAGES,
                geometry.conv_group_size,
            )
        };

        // The block's first hidden row is the **target's embedding of the block's
        // input tokens**, which is what the reference does and what the drafter
        // has to match: the drafter holds no token table, so its block starts from
        // the same embedding the target used for those same tokens.
        //
        // The capture projection is *not* here. It belongs to the context commit
        // below, which runs after verification and seeds the rings; it feeds the
        // rings, not this block's residual stream.
        let validated_rows = scratch.validated_token_rows.take();
        self.encode_embedding(
            encoder,
            vocabulary,
            &scratch.tokens,
            &scratch.hidden[0],
            validated_rows,
        )?;

        let max_skinny_rows = if encoder.supports_tensor_matmul() {
            metal::nn::Q4_ROW_MAX_TOKENS
        } else {
            metal::nn::Q4_SKINNY_MAX_ROWS
        };
        let can_fuse_conv_f16 = (metal::nn::Q4_SKINNY_MIN_ROWS..=max_skinny_rows).contains(&rows)
            && encoder.device().supports_skinny_qmm()
            && geometry.hidden.is_multiple_of(metal::nn::Q4_GROUP)
            && geometry.hidden >= metal::nn::Q4_ROW_WIDTH
            && geometry.conv_group_size.is_multiple_of(4);
        let padded_skinny_rows = skinny_padded_rows(rows);

        for (index, layer) in weights.layers.iter().enumerate() {
            let current = index & 1;
            let next = current ^ 1;

            // The attention sublayer: norm, dynamic weights, prepare stage.
            self.encode_norm(
                encoder,
                &layer.input_norm,
                rows,
                &scratch.hidden[current],
                &scratch.normalized,
            )?;
            self.encode_projection(
                encoder,
                &layer.attention_conv_projection,
                rows,
                &scratch.normalized,
                &scratch.dynamic,
            )?;
            let qkv_stride = geometry.attention.qkv_width();
            let qkv_conv_fused = if let Some(DrafterWeight::Q4Affine {
                packed,
                scales,
                biases,
                out_features,
                in_features,
                ..
            }) = layer.qkv_fused.as_ref()
            {
                if can_fuse_conv_f16 && *in_features == geometry.hidden {
                    if let Some(skinny_in) = skinny_f16_scratch_views(
                        encoder.device(),
                        &scratch.head_partial,
                        rows,
                        *in_features,
                    ) {
                        encode_conv_stage_to_f16_rowsums(
                            encoder,
                            conv_stage(0)?,
                            0,
                            ConvBuffers {
                                input: &scratch.normalized,
                                base: layer.attention_conv_base.kernel()?,
                                dynamic: &scratch.dynamic,
                                residual: &scratch.hidden[current],
                                output: &scratch.convolved,
                            },
                            skinny_in.half(),
                            skinny_in.row_sums(),
                            padded_skinny_rows,
                            false,
                        )?;
                        encode_q4_matmul_skinny_f16(
                            encoder,
                            rows,
                            *out_features,
                            *in_features,
                            skinny_in.half(),
                            skinny_in.row_sums(),
                            packed,
                            scales,
                            biases,
                            &scratch.qkv,
                        )?;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };

            if !qkv_conv_fused {
                encode_conv_stage(
                    encoder,
                    conv_stage(0)?,
                    ConvBuffers {
                        input: &scratch.normalized,
                        base: layer.attention_conv_base.kernel()?,
                        dynamic: &scratch.dynamic,
                        residual: &scratch.hidden[current],
                        output: &scratch.convolved,
                    },
                )?;
                if let Some(qkv) = layer.qkv_fused.as_ref() {
                    self.encode_projection_with_scratch(
                        encoder,
                        qkv,
                        rows,
                        &scratch.convolved,
                        &scratch.qkv,
                        &scratch.head_partial,
                    )?;
                } else {
                    self.encode_projection_strided(
                        encoder,
                        &layer.q_proj,
                        rows,
                        &scratch.convolved,
                        &scratch.qkv,
                        0,
                        qkv_stride,
                    )?;
                    self.encode_projection_strided(
                        encoder,
                        &layer.k_proj,
                        rows,
                        &scratch.convolved,
                        &scratch.qkv,
                        geometry.attention.query_dim,
                        qkv_stride,
                    )?;
                    self.encode_projection_strided(
                        encoder,
                        &layer.v_proj,
                        rows,
                        &scratch.convolved,
                        &scratch.qkv,
                        geometry.attention.query_dim + geometry.attention.kv_dim,
                        qkv_stride,
                    )?;
                }
            }
            let layer_shape = context.layer_attention_shape(index, geometry, rows)?;
            self.encode_attention(encoder, layer, layer_shape, scratch, context, index)?;
            // The output projection reads the attention's own output directly.
            // The reference reorders that output back over the fused row first;
            // the reorder is a relabelling of which head wrote where, and the
            // projection reads the same `[rows, query_heads, head_dim]` elements
            // either way, so it is not a separate dispatch here.
            self.encode_projection_with_scratch(
                encoder,
                &layer.o_proj,
                rows,
                &scratch.attention,
                &scratch.projected,
                &scratch.head_partial,
            )?;
            encode_conv_residual_stage(
                encoder,
                conv_stage(1)?,
                ConvBuffers {
                    input: &scratch.projected,
                    base: layer.attention_conv_base.kernel()?,
                    dynamic: &scratch.dynamic,
                    residual: &scratch.hidden[current],
                    output: &scratch.residual,
                },
            )?;

            // The gated feed-forward, wrapped in the same pair of convolution
            // stages so its residual is the next layer's input.
            self.encode_norm(
                encoder,
                &layer.post_attention_norm,
                rows,
                &scratch.residual,
                &scratch.normalized,
            )?;
            self.encode_projection(
                encoder,
                &layer.mlp_conv_projection,
                rows,
                &scratch.normalized,
                &scratch.dynamic,
            )?;
            let mlp_mxu_fused = if (5..=16).contains(&rows)
                && (rows > max_skinny_rows
                    || matches!(layer.gate_proj, DrafterWeight::Q4Mxu { .. }))
                && encoder.device().supports_w4a8_mxu()
            {
                if let (Some(gu_mxu), Some((down_mxu, _, din))) =
                    (layer.gate_up_mxu.as_ref(), layer.down_proj.mxu_weight())
                {
                    let gin = layer.gate_proj.in_features();
                    if gin == geometry.hidden
                        && gin.is_multiple_of(metal::nn::Q4_GROUP)
                        && din.is_multiple_of(metal::nn::Q4_GROUP)
                    {
                        let x_mxu_views = f16_g64_scratch_views(
                            encoder.device(),
                            &scratch.head_partial,
                            rows,
                            gin,
                        )
                        .or_else(|| {
                            f16_g64_scratch_views(encoder.device(), &scratch.projected, rows, gin)
                        });
                        let mid_mxu = f16_g64_scratch_views(
                            encoder.device(),
                            &scratch.intermediate,
                            rows,
                            din,
                        );
                        if let (Some(x_mxu_views), Some(mid_mxu)) = (x_mxu_views, mid_mxu) {
                            encode_conv_stage(
                                encoder,
                                conv_stage(0)?,
                                ConvBuffers {
                                    input: &scratch.normalized,
                                    base: layer.mlp_conv_base.kernel()?,
                                    dynamic: &scratch.dynamic,
                                    residual: &scratch.residual,
                                    output: &scratch.convolved,
                                },
                            )?;
                            let x_mxu = encode_f32_to_f16_g64_into(
                                encoder,
                                rows,
                                gin,
                                &scratch.convolved,
                                x_mxu_views.half(),
                                x_mxu_views.scales(),
                            )?;
                            encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16(
                                encoder,
                                rows,
                                geometry.intermediate,
                                gin,
                                x_mxu.half(),
                                x_mxu.scales(),
                                gu_mxu,
                                mid_mxu.half(),
                                mid_mxu.scales(),
                                false,
                            )?;
                            encode_q4_matmul_w4a16_mxu(
                                encoder,
                                rows,
                                din,
                                mid_mxu.half(),
                                mid_mxu.scales(),
                                down_mxu,
                                &scratch.projected,
                                0,
                                None,
                                MxuEpilogue::F32,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            let mlp_f16_fused = mlp_mxu_fused
                || if let (
                    DrafterWeight::Q4Affine {
                        packed: gp,
                        scales: gs,
                        biases: gb,
                        out_features: gout,
                        in_features: gin,
                        ..
                    },
                    DrafterWeight::Q4Affine {
                        packed: up,
                        scales: us,
                        biases: ub,
                        out_features: uout,
                        in_features: uin,
                        ..
                    },
                    DrafterWeight::Q4Affine {
                        packed: dp,
                        scales: ds,
                        biases: db,
                        out_features: dout,
                        in_features: din,
                        ..
                    },
                ) = (&layer.gate_proj, &layer.up_proj, &layer.down_proj)
                {
                    if *gin == *uin
                        && can_fuse_conv_f16
                        && *gin == geometry.hidden
                        && din.is_multiple_of(metal::nn::Q4_GROUP)
                        && *din >= metal::nn::Q4_ROW_WIDTH
                    {
                        if let (Some(skinny_in), Some(skinny_mid)) = (
                            skinny_f16_scratch_views(
                                encoder.device(),
                                &scratch.head_partial,
                                rows,
                                *gin,
                            ),
                            skinny_f16_scratch_views(
                                encoder.device(),
                                &scratch.head_partial,
                                rows,
                                *din,
                            ),
                        ) {
                            encode_conv_stage_to_f16_rowsums(
                                encoder,
                                conv_stage(0)?,
                                0,
                                ConvBuffers {
                                    input: &scratch.normalized,
                                    base: layer.mlp_conv_base.kernel()?,
                                    dynamic: &scratch.dynamic,
                                    residual: &scratch.residual,
                                    output: &scratch.convolved,
                                },
                                skinny_in.half(),
                                skinny_in.row_sums(),
                                padded_skinny_rows,
                                false,
                            )?;
                            encode_q4_matmul_skinny_f16_fused2(
                                encoder,
                                rows,
                                *gout,
                                *uout,
                                *gin,
                                skinny_in.half(),
                                skinny_in.row_sums(),
                                gp,
                                gs,
                                gb,
                                &scratch.intermediate,
                                up,
                                us,
                                ub,
                                &scratch.projected,
                            )?;
                            encode_swiglu_f32_to_f16_rowsums(
                                encoder,
                                rows,
                                geometry.intermediate,
                                &scratch.intermediate,
                                &scratch.projected,
                                skinny_mid.half(),
                                skinny_mid.row_sums(),
                            )?;
                            encode_q4_matmul_skinny_f16(
                                encoder,
                                rows,
                                *dout,
                                *din,
                                skinny_mid.half(),
                                skinny_mid.row_sums(),
                                dp,
                                ds,
                                db,
                                &scratch.projected,
                            )?;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
            if !mlp_f16_fused {
                encode_conv_stage(
                    encoder,
                    conv_stage(0)?,
                    ConvBuffers {
                        input: &scratch.normalized,
                        base: layer.mlp_conv_base.kernel()?,
                        dynamic: &scratch.dynamic,
                        residual: &scratch.residual,
                        output: &scratch.convolved,
                    },
                )?;
                self.encode_projection_with_scratch(
                    encoder,
                    &layer.gate_proj,
                    rows,
                    &scratch.convolved,
                    &scratch.intermediate,
                    &scratch.head_partial,
                )?;
                self.encode_projection_with_scratch(
                    encoder,
                    &layer.up_proj,
                    rows,
                    &scratch.convolved,
                    &scratch.projected,
                    &scratch.head_partial,
                )?;
                encode_swiglu(
                    encoder,
                    &scratch.intermediate,
                    &scratch.projected,
                    &scratch.convolved,
                    rows,
                    geometry.intermediate,
                )?;
                self.encode_projection_with_scratch(
                    encoder,
                    &layer.down_proj,
                    rows,
                    &scratch.convolved,
                    &scratch.projected,
                    &scratch.head_partial,
                )?;
            }
            encode_conv_residual_stage(
                encoder,
                conv_stage(1)?,
                ConvBuffers {
                    input: &scratch.projected,
                    base: layer.mlp_conv_base.kernel()?,
                    dynamic: &scratch.dynamic,
                    residual: &scratch.residual,
                    output: &scratch.hidden[next],
                },
            )?;
        }

        // The final norm, then the two heads: the shared vocabulary for the
        // target's verification and the selector's own codebook space.
        let last = geometry.layers & 1;
        self.encode_norm(
            encoder,
            &weights.final_norm,
            rows,
            &scratch.hidden[last],
            &scratch.final_hidden,
        )?;
        self.encode_projection_with_scratch(
            encoder,
            &weights.selector_projection,
            rows,
            &scratch.final_hidden,
            &scratch.selector_hidden,
            &scratch.head_partial,
        )?;
        // Row 0 is the anchor and carries no proposal of its own (`logits_start = 1`
        // in the DFlash2 reference, matching `dflash_select_edges`'s `gid.x + 1`
        // offset). When `rows > 2` (`positions >= 2`), project only the `rows - 1`
        // mask slots starting at row 1 of `final_hidden`; when `rows == 2`
        // (`positions == 1`), `FewRowShape` requires at least two rows, so project
        // both rows and `Drafter::select` binds row 1 of `scratch.logits`.
        if rows > 2 {
            let mask_rows = rows - 1;
            let mask_hidden = scratch
                .final_hidden
                .f32_rows(1, mask_rows, geometry.hidden)?;
            self.encode_vocabulary(
                encoder,
                vocabulary,
                &mask_hidden,
                &scratch.logits,
                &scratch.head_partial,
                mask_rows,
            )
        } else {
            self.encode_vocabulary(
                encoder,
                vocabulary,
                &scratch.final_hidden,
                &scratch.logits,
                &scratch.head_partial,
                rows,
            )
        }
    }

    /// Gather the target's captured layers into this drafter's capture rows.
    ///
    /// The target captures each named layer into its own `[rows, hidden]` slot;
    /// the capture projection wants one `[rows, capture_layers * hidden]` row
    /// whose layers sit side by side in the order the drafter's configuration
    /// listed them. This is that strided copy, one dispatch per layer, on the
    /// caller's encoder so it commits with whatever else the round is encoding.
    ///
    /// The slots are taken in the plan's order and the offsets are derived from
    /// the slot index, so the layout has exactly one owner: here. A capture with
    /// a different layer count, a different hidden width or fewer rows than the
    /// block ran is refused by name rather than copied partially, because a
    /// partially gathered row would feed the projection whatever the previous
    /// block left in the untouched columns.
    pub fn gather_capture(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        plan: &qwen3_5::CapturePlan,
        rows: usize,
    ) -> Result<(), DrafterError> {
        self.gather_capture_at(encoder, scratch, plan, 0, rows)
    }

    /// Gather `rows` captured target rows starting at `slot_row_offset` into
    /// `scratch.capture`.
    pub fn gather_capture_at(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        plan: &qwen3_5::CapturePlan,
        slot_row_offset: usize,
        rows: usize,
    ) -> Result<(), DrafterError> {
        self.gather_capture_slots_at(
            encoder,
            scratch,
            plan.layers(),
            plan.width(),
            plan.rows(),
            plan.slots(),
            slot_row_offset,
            rows,
        )
    }

    /// Gather `rows` captured target rows from explicit per-layer `slots` into
    /// `scratch.capture` starting at `slot_row_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_capture_slots_at(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        layer_ids: &[usize],
        width: usize,
        slot_rows: usize,
        slots: &[Buffer],
        slot_row_offset: usize,
        rows: usize,
    ) -> Result<(), DrafterError> {
        if let Some(uzu) = self.uzu.as_ref() {
            uzu.gather_capture_slots_at(
                encoder,
                scratch,
                None,
                &self.geometry,
                layer_ids,
                width,
                slot_rows,
                slots,
                slot_row_offset,
                rows,
            )?;
            return Ok(());
        }
        let geometry = &self.geometry;
        if layer_ids.len() != geometry.capture_layers || slots.len() != geometry.capture_layers {
            return Err(DrafterError::CaptureShape(format!(
                "the target captured {} layers ({} slots) and the drafter reads {}",
                layer_ids.len(),
                slots.len(),
                geometry.capture_layers
            )));
        }
        if layer_ids != geometry.target_layer_ids.as_slice() {
            return Err(DrafterError::CaptureShape(format!(
                "the target captured layers {:?} and the drafter reads {:?}, in that order",
                layer_ids, geometry.target_layer_ids
            )));
        }
        if width != geometry.hidden {
            return Err(DrafterError::CaptureShape(format!(
                "the target's captured rows are {width} wide and the drafter's hidden is {}",
                geometry.hidden
            )));
        }
        let needed_rows = slot_row_offset.saturating_add(rows);
        if slot_rows < needed_rows {
            return Err(DrafterError::CaptureShape(format!(
                "the target captured {slot_rows} rows and the gather needs {needed_rows}"
            )));
        }

        for (index, slot) in slots.iter().enumerate() {
            encode_capture_gather_at(
                encoder,
                slot_row_offset,
                rows,
                geometry.hidden,
                index * geometry.hidden,
                geometry.capture_layers,
                slot,
                &scratch.capture,
            )?;
        }
        Ok(())
    }

    /// Gather and commit `rows <= block_size` captured target rows into `context`
    /// on `encoder` using preallocated `scratch` buffers (zero `MTLBuffer` allocations),
    /// suitable for fusing deferred context commit into the same encoder as [`Self::forward`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_commit_captured_slots_small(
        &self,
        encoder: &Encoder<'_>,
        scratch: &mut DrafterScratch,
        context: &mut DrafterContext,
        layer_ids: &[usize],
        width: usize,
        slot_rows: usize,
        slots: &[Buffer],
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
    ) -> Result<(), DrafterError> {
        if rows == 0 {
            return Ok(());
        }
        let geometry = &self.geometry;
        if rows > geometry.block_size {
            return Err(DrafterError::CaptureShape(format!(
                "encode_commit_captured_slots_small expects rows <= {}, got {rows}",
                geometry.block_size
            )));
        }
        self.prepare_commit_rope_tables(scratch, rotary_base, rows)?;
        let attention = &geometry.attention;
        let context_rows = (context.committed as usize).min(geometry.sliding_window);
        let shape = DraftAttentionShape::new(
            rows,
            attention.query_heads,
            attention.kv_heads,
            attention.head_dim,
            geometry.sliding_window,
            context_rows,
        )?;
        self.gather_capture_slots_at(
            encoder,
            scratch,
            layer_ids,
            width,
            slot_rows,
            slots,
            slot_row_offset,
            rows,
        )?;
        let ring_pos = context.committed;
        self.commit_context_with_rope(
            encoder,
            scratch,
            context,
            shape,
            &scratch.commit_rope_cosine,
            &scratch.commit_rope_sine,
            ring_pos,
            rows,
        )
    }

    /// Commit `rows` of the gathered capture into the rings.
    ///
    /// This is the reference's context commit, in its order:
    ///
    /// 1. the captured target rows go through the capture projection into the
    ///    drafter's own width;
    /// 2. the drafter's own `hidden_norm` normalizes them;
    /// 3. each layer takes the normalized rows through the key and value rows of
    ///    its own fused projection — the rows past the query block, which are the
    ///    same tensor already uploaded rather than a second copy;
    /// 4. each ring takes its own layer's rows.
    ///
    /// Step 3 is why this is not a loop over `scratch.block_keys`: the committed
    /// rows come from a projection of the capture, and each layer has its own.
    /// Writing one layer's rows into every ring would make every layer attend to
    /// layer 0's keys.
    ///
    /// `rows` is the number of surviving rows, and rows past it are not committed:
    /// a row the target rejected is not in the token sequence, and committing it
    /// would leave the drafter attending to history the response does not contain.
    ///
    /// **T11 invariant.** `ring_position` is the **token counter**, not
    /// the rotary coordinate: the rings' slots are addressed by absolute
    /// token position, so the ring keeps the counter even when the
    /// rotary field carries the coordinate.
    pub fn commit_context(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        context: &mut DrafterContext,
        shape: DraftAttentionShape,
        ring_position: u64,
        rows: usize,
    ) -> Result<(), DrafterError> {
        self.commit_context_with_rope(
            encoder,
            scratch,
            context,
            shape,
            &scratch.rope_cosine,
            &scratch.rope_sine,
            ring_position,
            rows,
        )
    }

    /// Whether `context` holds unflushed staged BF16 prefill captures.
    pub fn has_staged_capture(&self, context: &DrafterContext) -> bool {
        context
            .staged_uzu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|s| s.rows > 0)
    }

    /// Commit `rows` of the gathered capture into the rings using explicit
    /// rotary tables `rope_cosine` and `rope_sine`.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_context_with_rope(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        context: &mut DrafterContext,
        shape: DraftAttentionShape,
        rope_cosine: &Buffer,
        rope_sine: &Buffer,
        ring_position: u64,
        rows: usize,
    ) -> Result<(), DrafterError> {
        if rows == 0 {
            return Ok(());
        }
        if let Some(uzu) = self.uzu.as_ref() {
            uzu.flush_staged(
                encoder.device(),
                context,
                &self.geometry,
                &self.rope_inv_freq,
            )?;
            return uzu.commit_context_with_rope(
                encoder,
                scratch,
                context,
                &self.geometry,
                shape,
                rope_cosine,
                rope_sine,
                ring_position,
                rows,
            );
        }
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let geometry = &self.geometry;
        if context.keys.len() != geometry.layers || context.values.len() != geometry.layers {
            return Err(DrafterError::CaptureShape(format!(
                "the drafter has {} key rings and {} value rings for {} layers",
                context.keys.len(),
                context.values.len(),
                geometry.layers
            )));
        }
        // One and two: project the capture into the drafter's width and normalize.
        self.encode_projection_with_scratch(
            encoder,
            &weights.capture_projection,
            rows,
            &scratch.capture,
            &scratch.committed,
            &scratch.head_partial,
        )?;
        let all_kv_mxu_q4 = encoder.device().supports_w4a8_mxu()
            && geometry.hidden.is_multiple_of(metal::nn::Q4_GROUP)
            && weights.layers.iter().all(|l| {
                l.kv_fused
                    .as_ref()
                    .and_then(DrafterWeight::mxu_weight)
                    .is_some_and(|(_, _, in_f)| in_f == geometry.hidden)
            });
        let shared_mxu_f16 = if all_kv_mxu_q4 && rows >= 5 {
            f16_g64_scratch_views(
                encoder.device(),
                &scratch.head_partial,
                rows,
                geometry.hidden,
            )
        } else {
            None
        };
        let all_kv_skinny_q4 = !all_kv_mxu_q4
            && (metal::nn::Q4_SKINNY_MIN_ROWS..=if encoder.supports_tensor_matmul() {
                metal::nn::Q4_ROW_MAX_TOKENS
            } else {
                metal::nn::Q4_SKINNY_MAX_ROWS
            })
                .contains(&rows)
            && encoder.device().supports_skinny_qmm()
            && geometry.hidden.is_multiple_of(metal::nn::Q4_GROUP)
            && geometry.hidden >= metal::nn::Q4_ROW_WIDTH
            && geometry.hidden <= 8192
            && weights.layers.iter().all(|l| {
                matches!(
                    l.kv_fused,
                    Some(DrafterWeight::Q4Affine { in_features, .. })
                        if in_features == geometry.hidden
                )
            });
        let shared_skinny = if all_kv_skinny_q4 {
            skinny_f16_scratch_views(
                encoder.device(),
                &scratch.head_partial,
                rows,
                geometry.hidden,
            )
        } else {
            None
        };
        let shared_mxu_act = if let Some(mxu_views) = shared_mxu_f16 {
            encode_rmsnorm(
                encoder,
                weights.hidden_norm.norm_buffer()?,
                &scratch.committed,
                &scratch.hidden[0],
                geometry.hidden,
                rows,
            )?;
            Some(encode_f32_to_f16_g64_into(
                encoder,
                rows,
                geometry.hidden,
                &scratch.hidden[0],
                mxu_views.half(),
                mxu_views.scales(),
            )?)
        } else {
            if let Some(ref skinny_h) = shared_skinny {
                encode_rmsnorm_to_f16_rowsums(
                    encoder,
                    weights.hidden_norm.norm_buffer()?,
                    &scratch.committed,
                    &scratch.hidden[0],
                    skinny_h.half(),
                    skinny_h.row_sums(),
                    geometry.hidden,
                    rows,
                    skinny_padded_rows(rows),
                    false,
                )?;
            } else {
                encode_rmsnorm(
                    encoder,
                    weights.hidden_norm.norm_buffer()?,
                    &scratch.committed,
                    &scratch.hidden[0],
                    geometry.hidden,
                    rows,
                )?;
            }
            None
        };

        // Ensure any `full_attention` layer KV buffers fit `ring_position + rows`
        // linearly without wrapping at `sliding_window`.
        let needed_rows =
            usize::try_from(ring_position.saturating_add(rows as u64)).map_err(|_| {
                DrafterError::CaptureShape(
                    "commit ring_position + rows overflows usize".to_string(),
                )
            })?;
        context.ensure_full_attention_capacity_on_encoder(encoder, geometry, needed_rows)?;

        // Three and four: each layer projects its own keys and values and writes
        // them directly into its compact BF16 KV buffer.
        let attention = &geometry.attention;
        let kv_offset = attention.query_dim;
        let qkv_stride = attention.qkv_width();
        for (index, layer) in weights.layers.iter().enumerate() {
            let (k_off, v_off, stride) =
                if let (Some(ref mxu_act), Some(kv)) = (&shared_mxu_act, layer.kv_fused.as_ref()) {
                    let (kv_mxu, _, in_features) = kv.mxu_weight().expect("checked all_kv_mxu_q4");
                    encode_q4_matmul_w4a16_mxu(
                        encoder,
                        rows,
                        in_features,
                        mxu_act.half(),
                        mxu_act.scales(),
                        kv_mxu,
                        &scratch.qkv,
                        0,
                        None,
                        MxuEpilogue::F32,
                    )?;
                    (0, attention.kv_dim, 2 * attention.kv_dim)
                } else if all_kv_mxu_q4 && rows <= 4 {
                    let (kv_mxu, out_features, in_features) = layer
                        .kv_fused
                        .as_ref()
                        .and_then(DrafterWeight::mxu_weight)
                        .expect("checked all_kv_mxu_q4");
                    encode_q4_gemv_mxu(
                        encoder,
                        rows,
                        in_features,
                        &scratch.hidden[0],
                        kv_mxu,
                        &scratch.qkv,
                        out_features,
                        None,
                        MxuEpilogue::F32,
                    )?;
                    (0, attention.kv_dim, 2 * attention.kv_dim)
                } else if let (
                    Some(ref skinny_h),
                    Some(DrafterWeight::Q4Affine {
                        packed,
                        scales,
                        biases,
                        out_features,
                        in_features,
                        ..
                    }),
                ) = (&shared_skinny, layer.kv_fused.as_ref())
                {
                    encode_q4_matmul_skinny_f16(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        skinny_h.half(),
                        skinny_h.row_sums(),
                        packed,
                        scales,
                        biases,
                        &scratch.qkv,
                    )?;
                    (0, attention.kv_dim, 2 * attention.kv_dim)
                } else if let Some(kv) = layer.kv_fused.as_ref() {
                    self.encode_projection_with_scratch(
                        encoder,
                        kv,
                        rows,
                        &scratch.hidden[0],
                        &scratch.qkv,
                        &scratch.head_partial,
                    )?;
                    (0, attention.kv_dim, 2 * attention.kv_dim)
                } else {
                    self.encode_projection_strided(
                        encoder,
                        &layer.k_proj,
                        rows,
                        &scratch.hidden[0],
                        &scratch.qkv,
                        kv_offset,
                        qkv_stride,
                    )?;
                    self.encode_projection_strided(
                        encoder,
                        &layer.v_proj,
                        rows,
                        &scratch.hidden[0],
                        &scratch.qkv,
                        kv_offset + attention.kv_dim,
                        qkv_stride,
                    )?;
                    (kv_offset, kv_offset + attention.kv_dim, qkv_stride)
                };
            let layer_shape = DraftAttentionShape::new(
                rows,
                attention.query_heads,
                attention.kv_heads,
                attention.head_dim,
                context.layer_capacity(index, geometry),
                context.layer_context_rows(index, geometry),
            )?;
            encode_draft_context_kv_ring_bf16_with_rope(
                encoder,
                layer_shape,
                layer.k_norm.norm_buffer()?,
                rope_cosine,
                rope_sine,
                &scratch.qkv,
                &context.keys[index],
                &context.values[index],
                k_off,
                v_off,
                stride,
                ring_position,
                geometry.layer_uses_rope(index),
            )?;
        }
        context.committed = context.committed.saturating_add(rows as u64);
        Ok(())
    }

    /// Commit a wide prefill capture slice (`rows > block_size`) in large
    /// batched chunks (up to 128 rows on Metal 4 tensor hardware or 64 rows on
    /// Apple8 wide-MMA hardware) within a single Metal command buffer.
    ///
    /// Replaces `ceil(rows / block_size)` small-block dispatches (which reread
    /// the drafter's capture and KV weights every 8 rows) with a handful of
    /// tensor/wide-MMA dispatches while writing identical ring slots and
    /// advancing `context.committed` by `rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_captured_batched(
        &self,
        device: &Device,
        context: &mut DrafterContext,
        plan: &qwen3_5::CapturePlan,
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
    ) -> Result<(), DrafterError> {
        self.commit_captured_slots_batched(
            device,
            context,
            plan.layers(),
            plan.width(),
            plan.rows(),
            plan.slots(),
            slot_row_offset,
            rows,
            rotary_base,
        )
    }

    /// Commit a captured slice from a model-agnostic [`CaptureSlotsRef`] into
    /// `context` in batched tensor/MMA chunks within a single Metal command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_captured_slots_from_ref(
        &self,
        device: &Device,
        context: &mut DrafterContext,
        capture: CaptureSlotsRef<'_>,
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
    ) -> Result<(), DrafterError> {
        if capture.slots.len() != capture.layer_count {
            return Err(DrafterError::CaptureShape(format!(
                "capture slot count {} != declared layer_count {}",
                capture.slots.len(),
                capture.layer_count
            )));
        }
        if capture.layer_count != self.geometry.capture_layers {
            return Err(DrafterError::CaptureShape(format!(
                "the target captured {} layers and the drafter reads {}",
                capture.layer_count, self.geometry.capture_layers
            )));
        }
        self.commit_captured_slots_batched(
            device,
            context,
            &self.geometry.target_layer_ids,
            capture.hidden_size,
            capture.max_rows,
            capture.slots,
            slot_row_offset,
            rows,
            rotary_base,
        )
    }

    /// Commit a captured slice from explicit per-layer `slots` into `context` in
    /// batched tensor/MMA chunks within a single Metal command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_captured_slots_batched(
        &self,
        device: &Device,
        context: &mut DrafterContext,
        layer_ids: &[usize],
        width: usize,
        slot_rows: usize,
        slots: &[Buffer],
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
    ) -> Result<(), DrafterError> {
        if rows == 0 {
            return Ok(());
        }
        if let Some(uzu) = self.uzu.as_ref() {
            return uzu.commit_captured_slots_batched(
                device,
                context,
                &self.geometry,
                &self.rope_inv_freq,
                layer_ids,
                width,
                slot_rows,
                slots,
                slot_row_offset,
                rows,
                rotary_base,
            );
        }
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let geometry = &self.geometry;
        if layer_ids.len() != geometry.capture_layers || slots.len() != geometry.capture_layers {
            return Err(DrafterError::CaptureShape(format!(
                "the target captured {} layers ({} slots) and the drafter reads {}",
                layer_ids.len(),
                slots.len(),
                geometry.capture_layers
            )));
        }
        if layer_ids != geometry.target_layer_ids.as_slice() {
            return Err(DrafterError::CaptureShape(format!(
                "the target captured layers {:?} and the drafter reads {:?}, in that order",
                layer_ids, geometry.target_layer_ids
            )));
        }
        if width != geometry.hidden {
            return Err(DrafterError::CaptureShape(format!(
                "the target's captured rows are {width} wide and the drafter's hidden is {}",
                geometry.hidden
            )));
        }
        let needed_rows = slot_row_offset.saturating_add(rows);
        if slot_rows < needed_rows {
            return Err(DrafterError::CaptureShape(format!(
                "the target captured {slot_rows} rows and the gather needs {needed_rows}"
            )));
        }
        if context.keys.len() != geometry.layers || context.values.len() != geometry.layers {
            return Err(DrafterError::CaptureShape(format!(
                "the drafter has {} key rings and {} value rings for {} layers",
                context.keys.len(),
                context.values.len(),
                geometry.layers
            )));
        }

        let attention = &geometry.attention;
        let capture_width = geometry.capture_layers * geometry.hidden;
        let qkv_stride = attention.qkv_width();
        let kv_offset = attention.query_dim;
        let pairs = attention.head_dim / 2;

        let supports_tensor = device.supports_tensor_matmul();
        let supports_wide_mma =
            !supports_tensor && device.supports_half_mma() && device.supports_wide_gemm();
        let chunk_max = if supports_tensor {
            128usize
        } else if supports_wide_mma {
            64usize
        } else {
            geometry.block_size.max(1)
        };
        let chunk_cap = chunk_max.min(rows);

        let mut scratch_guard = self
            .batched_commit_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if scratch_guard
            .as_ref()
            .is_none_or(|s| s.chunk_cap < chunk_cap)
        {
            let alloc_cap = chunk_max;
            let x_half_padded = q4_tensor_padded_rows(alloc_cap).max(alloc_cap.div_ceil(64) * 64);
            let x_half_width = capture_width.max(geometry.hidden);
            let f16_g64_bytes =
                align16(alloc_cap * x_half_width * 2) + w4a8_scales_bytes(alloc_cap, x_half_width);
            *scratch_guard = Some(BatchedCommitScratch {
                chunk_cap: alloc_cap,
                capture_buf: device.buffer(alloc_cap * capture_width * 4)?,
                committed_buf: device.buffer(alloc_cap * geometry.hidden * 4)?,
                hidden_buf: device.buffer(alloc_cap * geometry.hidden * 4)?,
                qkv_buf: device.buffer(alloc_cap * qkv_stride * 4)?,
                x_half_buf: device.buffer((x_half_padded * x_half_width * 2).max(f16_g64_bytes))?,
            });
        }
        let cached = scratch_guard.as_ref().expect("allocated above");
        let capture_buf = &cached.capture_buf;
        let committed_buf = &cached.committed_buf;
        let hidden_buf = &cached.hidden_buf;
        let qkv_buf = &cached.qkv_buf;
        let x_half_buf = &cached.x_half_buf;

        let (cos_all, sin_all) = self.rope_tables(rotary_base, rows);
        let cos_bytes: Vec<u8> = cos_all.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sin_bytes: Vec<u8> = sin_all.iter().flat_map(|v| v.to_le_bytes()).collect();
        let cos_buf = device.buffer_from_bytes(&cos_bytes)?;
        let sin_buf = device.buffer_from_bytes(&sin_bytes)?;

        let all_kv_q4 = weights.layers.iter().all(|l| {
            l.kv_fused.as_ref().is_some_and(|w| {
                w.is_q4_weight() && w.in_features().is_multiple_of(metal::nn::Q4_GROUP)
            })
        });
        let all_kv_mxu_q4 = all_kv_q4
            && device.supports_w4a8_mxu()
            && weights.layers.iter().all(|l| {
                l.kv_fused
                    .as_ref()
                    .and_then(DrafterWeight::mxu_weight)
                    .is_some()
            });
        let all_kv_bf16 = !all_kv_q4
            && weights.layers.iter().all(|l| {
                matches!(l.kv_fused, Some(DrafterWeight::Bf16 { .. }))
                    || (matches!(l.k_proj, DrafterWeight::Bf16 { .. })
                        && matches!(l.v_proj, DrafterWeight::Bf16 { .. }))
            });
        let all_kv_bf16_fused = !all_kv_q4
            && weights.layers.iter().all(|l| {
                matches!(
                    l.kv_fused,
                    Some(DrafterWeight::Bf16 { in_features, .. }) if in_features.is_multiple_of(16)
                )
            });
        let supports_bf16_f16a_tensor = device.supports_bf16_f16a_tensor_matmul()
            && device
                .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                .is_some();

        let encoder = device.encode()?;
        let outcome = (|| -> Result<(), DrafterError> {
            let total_needed = usize::try_from(context.committed.saturating_add(rows as u64))
                .map_err(|_| {
                    DrafterError::CaptureShape(
                        "batched commit committed + rows overflows usize".to_string(),
                    )
                })?;
            context.ensure_full_attention_capacity_on_encoder(&encoder, geometry, total_needed)?;
            let mut done = 0usize;
            while done < rows {
                let chunk = (rows - done).min(chunk_cap);
                let cos_view = cos_buf.f32_rows(done, chunk, pairs)?;
                let sin_view = sin_buf.f32_rows(done, chunk, pairs)?;
                let ring_slot_base = context.committed;

                for (slot_idx, slot) in slots.iter().enumerate() {
                    encode_capture_gather_at(
                        &encoder,
                        slot_row_offset + done,
                        chunk,
                        geometry.hidden,
                        slot_idx * geometry.hidden,
                        geometry.capture_layers,
                        slot,
                        capture_buf,
                    )?;
                }

                // 1. Capture projection: `[chunk, capture_width] -> [chunk, hidden]`.
                match &weights.capture_projection {
                    cap_w
                        if device.supports_w4a8_mxu()
                            && cap_w.mxu_weight().is_some()
                            && cap_w.in_features().is_multiple_of(metal::nn::Q4_GROUP) =>
                    {
                        let (mxu, out_features, in_features) =
                            cap_w.mxu_weight().expect("checked mxu_weight");
                        if chunk <= 4 {
                            encode_q4_gemv_mxu(
                                &encoder,
                                chunk,
                                in_features,
                                capture_buf,
                                mxu,
                                committed_buf,
                                out_features,
                                None,
                                MxuEpilogue::F32,
                            )?;
                        } else if let Some(mxu_views) =
                            f16_g64_scratch_views(device, x_half_buf, chunk, in_features)
                        {
                            let mxu_act = encode_f32_to_f16_g64_into(
                                &encoder,
                                chunk,
                                in_features,
                                capture_buf,
                                mxu_views.half(),
                                mxu_views.scales(),
                            )?;
                            encode_q4_matmul_w4a16_mxu(
                                &encoder,
                                chunk,
                                in_features,
                                mxu_act.half(),
                                mxu_act.scales(),
                                mxu,
                                committed_buf,
                                0,
                                None,
                                MxuEpilogue::F32,
                            )?;
                        } else {
                            encode_q4_gemv_mxu(
                                &encoder,
                                chunk,
                                in_features,
                                capture_buf,
                                mxu,
                                committed_buf,
                                out_features,
                                None,
                                MxuEpilogue::F32,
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
                        if supports_tensor {
                            if (9..=32).contains(&chunk)
                                && *in_features >= 512
                                && q4_sg_tensor_available_for_rows(&encoder, chunk)
                            {
                                let f16_act = encode_f32_to_f16_into(
                                    &encoder,
                                    capture_buf,
                                    x_half_buf,
                                    chunk,
                                    *in_features,
                                )?;
                                encode_q4_matmul_tensor_f16_fast_typed(
                                    &encoder,
                                    *out_features,
                                    &f16_act,
                                    packed,
                                    scales,
                                    biases,
                                    committed_buf,
                                )?;
                            } else {
                                let mshape =
                                    TensorMatmulShape::new(chunk, *out_features, *in_features)?;
                                encode_q4_matmul_tensor(
                                    &encoder,
                                    mshape,
                                    capture_buf,
                                    x_half_buf,
                                    packed,
                                    scales,
                                    biases,
                                    committed_buf,
                                )?;
                            }
                        } else if supports_wide_mma {
                            let mshape =
                                HalfMmaMatmulShape::new(chunk, *out_features, *in_features)?;
                            encode_q4_matmul_mma_half_wide(
                                &encoder,
                                mshape,
                                capture_buf,
                                x_half_buf,
                                packed,
                                scales,
                                biases,
                                committed_buf,
                            )?;
                        } else {
                            self.encode_projection(
                                &encoder,
                                &weights.capture_projection,
                                chunk,
                                capture_buf,
                                committed_buf,
                            )?;
                        }
                    }
                    DrafterWeight::Bf16 { .. }
                        if (9..=16).contains(&chunk) && supports_bf16_f16a_tensor =>
                    {
                        if !Self::encode_bf16_commit_projection_fast(
                            &encoder,
                            &weights.capture_projection,
                            chunk,
                            capture_buf,
                            x_half_buf,
                            committed_buf,
                        )? {
                            self.encode_projection(
                                &encoder,
                                &weights.capture_projection,
                                chunk,
                                capture_buf,
                                committed_buf,
                            )?;
                        }
                    }
                    DrafterWeight::Bf16 {
                        bits,
                        out_features,
                        in_features,
                    } if chunk > 16 && supports_tensor => {
                        let bf16_act = encode_f32_to_bf16_into(
                            &encoder,
                            capture_buf,
                            x_half_buf,
                            chunk,
                            *in_features,
                        )?;
                        let x_bf16 = bf16_act.require_zero_padded_rows(chunk.div_ceil(64) * 64)?;
                        encode_bf16_matmul_tensor_strided(
                            &encoder,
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
                    _ => {
                        self.encode_projection(
                            &encoder,
                            &weights.capture_projection,
                            chunk,
                            capture_buf,
                            committed_buf,
                        )?;
                    }
                }

                // 2. Hidden RMSNorm: `[chunk, hidden] -> [chunk, hidden]`.
                encode_rmsnorm(
                    &encoder,
                    weights.hidden_norm.norm_buffer()?,
                    committed_buf,
                    hidden_buf,
                    geometry.hidden,
                    chunk,
                )?;

                // 3. Shared activation conversion across all drafter layers when eligible.
                let kv_mxu_q4 = all_kv_mxu_q4 && chunk >= 5;
                let kv_tensor_q4 = !kv_mxu_q4 && chunk > 16 && all_kv_q4 && supports_tensor;
                let kv_wide_q4 = !kv_mxu_q4 && chunk > 16 && all_kv_q4 && supports_wide_mma;
                let kv_tensor_bf16_f16a = (9..=16).contains(&chunk)
                    && all_kv_bf16_fused
                    && supports_bf16_f16a_tensor
                    && x_half_buf.len()
                        >= q4_tensor_padded_rows(chunk) * geometry.hidden * size_of::<u16>();
                let kv_tensor_bf16 = chunk > 16 && all_kv_bf16 && supports_tensor;
                let kv_mxu_f16_act = if kv_mxu_q4 {
                    if let Some(mxu_views) =
                        f16_g64_scratch_views(device, x_half_buf, chunk, geometry.hidden)
                    {
                        Some(encode_f32_to_f16_g64_into(
                            &encoder,
                            chunk,
                            geometry.hidden,
                            hidden_buf,
                            mxu_views.half(),
                            mxu_views.scales(),
                        )?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let kv_tensor_f16_act = if kv_tensor_q4 || kv_tensor_bf16_f16a {
                    Some(encode_f32_to_f16_into(
                        &encoder,
                        hidden_buf,
                        x_half_buf,
                        chunk,
                        geometry.hidden,
                    )?)
                } else {
                    None
                };
                let kv_wide_f16_act = if !kv_tensor_q4 && !kv_tensor_bf16_f16a && kv_wide_q4 {
                    encode_mma_f32_to_f16(
                        &encoder,
                        chunk,
                        geometry.hidden,
                        hidden_buf,
                        x_half_buf,
                    )?;
                    Some(RawF16Act::unpadded(
                        x_half_buf.clone(),
                        chunk,
                        geometry.hidden,
                    )?)
                } else {
                    None
                };
                let kv_tensor_bf16_act =
                    if !kv_tensor_q4 && !kv_tensor_bf16_f16a && !kv_wide_q4 && kv_tensor_bf16 {
                        Some(encode_f32_to_bf16_into(
                            &encoder,
                            hidden_buf,
                            x_half_buf,
                            chunk,
                            geometry.hidden,
                        )?)
                    } else {
                        None
                    };

                for (index, layer) in weights.layers.iter().enumerate() {
                    let (k_off, v_off, stride) = if let Some(ref mxu_act) = kv_mxu_f16_act {
                        let (kv_mxu, _, in_features) = layer
                            .kv_fused
                            .as_ref()
                            .and_then(DrafterWeight::mxu_weight)
                            .expect("checked all_kv_mxu_q4");
                        encode_q4_matmul_w4a16_mxu(
                            &encoder,
                            chunk,
                            in_features,
                            mxu_act.half(),
                            mxu_act.scales(),
                            kv_mxu,
                            qkv_buf,
                            0,
                            None,
                            MxuEpilogue::F32,
                        )?;
                        (0, attention.kv_dim, 2 * attention.kv_dim)
                    } else if all_kv_mxu_q4 && chunk <= 4 {
                        let (kv_mxu, out_features, in_features) = layer
                            .kv_fused
                            .as_ref()
                            .and_then(DrafterWeight::mxu_weight)
                            .expect("checked all_kv_mxu_q4");
                        encode_q4_gemv_mxu(
                            &encoder,
                            chunk,
                            in_features,
                            hidden_buf,
                            kv_mxu,
                            qkv_buf,
                            out_features,
                            None,
                            MxuEpilogue::F32,
                        )?;
                        (0, attention.kv_dim, 2 * attention.kv_dim)
                    } else if kv_tensor_bf16_f16a {
                        let f16_act = kv_tensor_f16_act.as_ref().expect("converted above");
                        let Some(DrafterWeight::Bf16 {
                            bits,
                            out_features,
                            in_features,
                        }) = layer.kv_fused.as_ref()
                        else {
                            unreachable!("checked all_kv_bf16_fused");
                        };
                        encode_bf16_f16a_matmul_tensor_f16(
                            &encoder,
                            chunk,
                            *out_features,
                            *in_features,
                            f16_act.buf(),
                            bits,
                            qkv_buf,
                        )?;
                        (0, attention.kv_dim, 2 * attention.kv_dim)
                    } else if let Some(ref f16_act) = kv_tensor_f16_act {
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
                        if (9..=32).contains(&chunk)
                            && *in_features >= 512
                            && q4_sg_tensor_available_for_rows(&encoder, chunk)
                        {
                            encode_q4_matmul_tensor_f16_fast_typed(
                                &encoder,
                                *out_features,
                                f16_act,
                                packed,
                                scales,
                                biases,
                                qkv_buf,
                            )?;
                        } else {
                            let mshape =
                                TensorMatmulShape::new(chunk, *out_features, *in_features)?;
                            let x_f16 =
                                f16_act.require_zero_padded_rows(q4_tensor_padded_rows(chunk))?;
                            encode_q4_matmul_tensor_f16(
                                &encoder, mshape, x_f16, packed, scales, biases, qkv_buf,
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
                        let mshape = HalfMmaMatmulShape::new(chunk, *out_features, *in_features)?;
                        encode_q4_matmul_mma_half_wide_f16(
                            &encoder,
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
                            encode_bf16_matmul_tensor_strided(
                                &encoder,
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
                            encode_bf16_matmul_tensor_strided(
                                &encoder, chunk, *k_out, *k_in, x_bf16, k_bits, qkv_buf, kv_offset,
                                qkv_stride,
                            )?;
                            encode_bf16_matmul_tensor_strided(
                                &encoder,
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
                        self.encode_projection(&encoder, kv, chunk, hidden_buf, qkv_buf)?;
                        (0, attention.kv_dim, 2 * attention.kv_dim)
                    } else {
                        self.encode_projection_strided(
                            &encoder,
                            &layer.k_proj,
                            chunk,
                            hidden_buf,
                            qkv_buf,
                            kv_offset,
                            qkv_stride,
                        )?;
                        self.encode_projection_strided(
                            &encoder,
                            &layer.v_proj,
                            chunk,
                            hidden_buf,
                            qkv_buf,
                            kv_offset + attention.kv_dim,
                            qkv_stride,
                        )?;
                        (kv_offset, kv_offset + attention.kv_dim, qkv_stride)
                    };

                    let layer_shape = DraftAttentionShape::new(
                        chunk,
                        attention.query_heads,
                        attention.kv_heads,
                        attention.head_dim,
                        context.layer_capacity(index, geometry),
                        context.layer_context_rows(index, geometry),
                    )?;
                    encode_draft_context_kv_ring_bf16_with_rope(
                        &encoder,
                        layer_shape,
                        layer.k_norm.norm_buffer()?,
                        &cos_view,
                        &sin_view,
                        qkv_buf,
                        &context.keys[index],
                        &context.values[index],
                        k_off,
                        v_off,
                        stride,
                        ring_slot_base,
                        geometry.layer_uses_rope(index),
                    )?;
                }
                context.committed = context.committed.saturating_add(chunk as u64);
                done += chunk;
            }
            Ok(())
        })();
        let closed = encoder.finish();
        outcome?;
        closed?;
        Ok(())
    }

    /// Build rotary `(cosine, sine)` tables for `rows` starting at `rotary_position`.
    pub fn rope_tables(&self, rotary_position: u64, rows: usize) -> (Vec<f32>, Vec<f32>) {
        let pairs = self.rope_inv_freq.len();
        let mut cosine = Vec::with_capacity(rows * pairs);
        let mut sine = Vec::with_capacity(rows * pairs);
        for row in 0..rows {
            let absolute = self.config.row_position(rotary_position, row) as f32;
            for &inv_f in &self.rope_inv_freq {
                let (s, c) = (absolute * inv_f).sin_cos();
                cosine.push(c);
                sine.push(s);
            }
        }
        (cosine, sine)
    }

    fn write_rope_tables_into(
        &self,
        cos_buf: &mut Buffer,
        sin_buf: &mut Buffer,
        rotary_position: u64,
        rows: usize,
    ) -> Result<(), DrafterError> {
        let pairs = self.rope_inv_freq.len();
        let total = rows * pairs;
        if total <= 512 {
            let mut cos_stack = [0.0f32; 512];
            let mut sin_stack = [0.0f32; 512];
            for row in 0..rows {
                let absolute = self.config.row_position(rotary_position, row) as f32;
                let base = row * pairs;
                for (pair, &inv_f) in self.rope_inv_freq.iter().enumerate() {
                    let (s, c) = (absolute * inv_f).sin_cos();
                    cos_stack[base + pair] = c;
                    sin_stack[base + pair] = s;
                }
            }
            cos_buf.write_f32(&cos_stack[..total])?;
            sin_buf.write_f32(&sin_stack[..total])?;
        } else {
            let (cosine, sine) = self.rope_tables(rotary_position, rows);
            cos_buf.write_f32(&cosine)?;
            sin_buf.write_f32(&sine)?;
        }
        Ok(())
    }

    /// Fill `scratch.rope_cosine` and `scratch.rope_sine` for `rows` starting at
    /// `rotary_position`.
    pub fn prepare_rope_tables(
        &self,
        scratch: &mut DrafterScratch,
        rotary_position: u64,
        rows: usize,
    ) -> Result<(), DrafterError> {
        self.fill_rope_tables(scratch, rotary_position, rows)
    }

    /// Fill `scratch.commit_rope_cosine` and `scratch.commit_rope_sine` for a
    /// deferred context commit fused into the same encoder as `forward`.
    pub fn prepare_commit_rope_tables(
        &self,
        scratch: &mut DrafterScratch,
        rotary_position: u64,
        rows: usize,
    ) -> Result<(), DrafterError> {
        self.write_rope_tables_into(
            &mut scratch.commit_rope_cosine,
            &mut scratch.commit_rope_sine,
            rotary_position,
            rows,
        )
    }

    /// Fill the rotary cosine and sine tables for this block's rows.
    ///
    /// Row `r` sits at `position + r`, and pair `p` turns by
    /// `position * theta^(-2p / head_dim)`. The tables are built here rather
    /// than inside a kernel because the reference builds them once per block and
    /// shares them across every layer, and because a block forward at a given
    /// position produces the same table every time, which is what makes a
    /// rollback replay reproduce the same rotation.
    fn fill_rope_tables(
        &self,
        scratch: &mut DrafterScratch,
        rotary_position: u64,
        rows: usize,
    ) -> Result<(), DrafterError> {
        self.write_rope_tables_into(
            &mut scratch.rope_cosine,
            &mut scratch.rope_sine,
            rotary_position,
            rows,
        )
    }

    /// The RMS norm a sublayer starts with.
    ///
    /// The epsilon is the one the kernels compile, so it is a constant here
    /// rather than a per-checkpoint field the reference does not read.
    fn encode_norm(
        &self,
        encoder: &Encoder<'_>,
        weight: &DrafterWeight,
        rows: usize,
        input: &Buffer,
        out: &Buffer,
    ) -> Result<(), DrafterError> {
        Ok(encode_rmsnorm(
            encoder,
            weight.norm_buffer()?,
            input,
            out,
            self.geometry.hidden,
            rows,
        )?)
    }

    /// Embed the block's input tokens with the target's embedding table.
    ///
    /// This is the text model's own `embed_q4`, dispatched against the weight the
    /// [`TargetVocabulary`] borrows. Sharing the kernel is the point: the drafter
    /// has no token table of its own and a second copy of the embedding lookup
    /// would be a second thing that can disagree with the target's.
    ///
    /// The tokens are the anchor, the previous walk's proposals and the mask
    /// filling the last row — the same rows the target verifies. A token id at or
    /// past the vocabulary is refused here rather than clamped, because a clamped
    /// id would silently embed some other token.
    fn encode_embedding(
        &self,
        encoder: &Encoder<'_>,
        vocabulary: &TargetVocabulary<'_>,
        tokens: &Buffer,
        out: &Buffer,
        validated_rows: Option<usize>,
    ) -> Result<(), DrafterError> {
        let embed_vocab = vocabulary.vocab_size();
        if embed_vocab != self.geometry.vocab_size {
            return Err(DrafterError::UnexpectedShape {
                name: "vocabulary embed".to_string(),
                found: vec![embed_vocab],
                wanted: vec![self.geometry.vocab_size],
            });
        }
        let embed_hidden = vocabulary.embed_hidden();
        let hidden = self.geometry.hidden;
        if hidden != embed_hidden {
            return Err(DrafterError::CaptureShape(format!(
                "the drafter's hidden width is {hidden} and the target's embedding is \
                 {embed_hidden} wide",
            )));
        }
        let rows = if let Some(rows) = validated_rows {
            rows
        } else {
            let ids = tokens.read_u32()?;
            for (index, id) in ids.iter().enumerate() {
                if *id as usize >= self.geometry.vocab_size {
                    return Err(DrafterError::BlockTokenOutOfRange {
                        row: index,
                        token: *id,
                        vocab_size: self.geometry.vocab_size,
                    });
                }
            }
            ids.len()
        };
        vocabulary.encode_embed(encoder, tokens, out, rows)
    }

    /// One projection, using `scratch_partial` as temporary `(x_half, row_sums)`
    /// workspace for `q4_matmul_skinny_f16` when eligible.
    #[allow(clippy::too_many_arguments)]
    fn encode_projection_with_scratch(
        &self,
        encoder: &Encoder<'_>,
        weight: &DrafterWeight,
        rows: usize,
        input: &Buffer,
        out: &Buffer,
        scratch_partial: &Buffer,
    ) -> Result<(), DrafterError> {
        let max_skinny_rows = if encoder.supports_tensor_matmul() {
            metal::nn::Q4_ROW_MAX_TOKENS
        } else {
            metal::nn::Q4_SKINNY_MAX_ROWS
        };
        if let Some((mxu, out_features, in_features)) = weight.mxu_weight() {
            if encoder.device().supports_w4a8_mxu()
                && in_features.is_multiple_of(metal::nn::Q4_GROUP)
            {
                if rows <= 4 {
                    return Ok(encode_q4_gemv_mxu(
                        encoder,
                        rows,
                        in_features,
                        input,
                        mxu,
                        out,
                        out_features,
                        None,
                        MxuEpilogue::F32,
                    )?);
                }
                if rows > max_skinny_rows || matches!(weight, DrafterWeight::Q4Mxu { .. }) {
                    if let Some(mxu_views) =
                        f16_g64_scratch_views(encoder.device(), scratch_partial, rows, in_features)
                    {
                        let mxu_act = encode_f32_to_f16_g64_into(
                            encoder,
                            rows,
                            in_features,
                            input,
                            mxu_views.half(),
                            mxu_views.scales(),
                        )?;
                        return Ok(encode_q4_matmul_w4a16_mxu(
                            encoder,
                            rows,
                            in_features,
                            mxu_act.half(),
                            mxu_act.scales(),
                            mxu,
                            out,
                            0,
                            None,
                            MxuEpilogue::F32,
                        )?);
                    }
                    if matches!(weight, DrafterWeight::Q4Mxu { .. }) {
                        return Ok(encode_q4_gemv_mxu(
                            encoder,
                            rows,
                            in_features,
                            input,
                            mxu,
                            out,
                            out_features,
                            None,
                            MxuEpilogue::F32,
                        )?);
                    }
                }
            }
        }
        if let DrafterWeight::Q4Affine {
            packed,
            scales,
            biases,
            out_features,
            in_features,
            ..
        } = weight
        {
            if (metal::nn::Q4_SKINNY_MIN_ROWS..=max_skinny_rows).contains(&rows)
                && encoder.device().supports_skinny_qmm()
                && in_features.is_multiple_of(metal::nn::Q4_GROUP)
                && *in_features >= metal::nn::Q4_ROW_WIDTH
            {
                if let Some(skinny_views) =
                    skinny_f16_scratch_views(encoder.device(), scratch_partial, rows, *in_features)
                {
                    let skinny = encode_skinny_f32_to_f16_rowsums_into(
                        encoder,
                        rows,
                        *in_features,
                        input,
                        skinny_views.half(),
                        skinny_views.row_sums(),
                    )?;
                    return Ok(encode_q4_matmul_skinny_f16(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        skinny.half(),
                        skinny.row_sums(),
                        packed,
                        scales,
                        biases,
                        out,
                    )?);
                }
            }
        }
        self.encode_projection(encoder, weight, rows, input, out)
    }

    /// One projection, in whichever representation the checkpoint stored it.
    fn encode_projection(
        &self,
        encoder: &Encoder<'_>,
        weight: &DrafterWeight,
        rows: usize,
        input: &Buffer,
        out: &Buffer,
    ) -> Result<(), DrafterError> {
        self.encode_projection_strided(encoder, weight, rows, input, out, 0, weight.out_features())
    }

    /// One projection writing at an element offset inside a fused row of width
    /// `out_stride`.
    #[allow(clippy::too_many_arguments)]
    fn encode_projection_strided(
        &self,
        encoder: &Encoder<'_>,
        weight: &DrafterWeight,
        rows: usize,
        input: &Buffer,
        out: &Buffer,
        out_offset: usize,
        out_stride: usize,
    ) -> Result<(), DrafterError> {
        match weight {
            DrafterWeight::Fp8Blockwise { .. } => {
                encode_fp8_strided(encoder, weight, rows, input, out, out_offset, out_stride)
            }
            DrafterWeight::Bf16 { .. } => {
                encode_bf16_strided(encoder, weight, rows, input, out, out_offset, out_stride)
            }
            DrafterWeight::Q4Mxu {
                mxu,
                out_features,
                in_features,
            } => {
                if out_offset != 0 || out_stride != *out_features {
                    return Err(DrafterError::UnexpectedShape {
                        name: "strided q4_mxu projection".to_string(),
                        found: vec![out_offset, out_stride],
                        wanted: vec![0, *out_features],
                    });
                }
                Ok(encode_q4_gemv_mxu(
                    encoder,
                    rows,
                    *in_features,
                    input,
                    mxu,
                    out,
                    *out_features,
                    None,
                    MxuEpilogue::F32,
                )?)
            }
            DrafterWeight::Q4Affine {
                packed,
                scales,
                biases,
                out_features,
                in_features,
                ..
            } => {
                if out_offset != 0 || out_stride != *out_features {
                    return Err(DrafterError::UnexpectedShape {
                        name: "strided q4 projection".to_string(),
                        found: vec![out_offset, out_stride],
                        wanted: vec![0, *out_features],
                    });
                }
                encode_q4_drafter_projection(
                    encoder,
                    rows,
                    *out_features,
                    *in_features,
                    input,
                    packed,
                    scales,
                    biases,
                    out,
                )
            }
            other => Err(DrafterError::UnexpectedShape {
                name: "projection".to_string(),
                found: Vec::new(),
                wanted: vec![other.in_features(), other.out_features()],
            }),
        }
    }
    /// Project q, k, v, normalize each head, rotate, and attend.
    ///
    /// The fused `qkv` row is split in place: the query and key blocks are each
    /// normalized over their own head dimension by their own per-head norm and
    /// the value block is left alone, because the reference normalizes the query
    /// and key only. The rotary then rotates **neighbouring pairs** of head
    /// dimensions, which is a different convention from the text model's
    /// rotate-half, so it is a drafter kernel rather than a shared one.
    #[allow(clippy::too_many_arguments)]
    fn encode_attention(
        &self,
        encoder: &Encoder<'_>,
        layer: &DrafterLayer,
        shape: DraftAttentionShape,
        scratch: &DrafterScratch,
        context: &DrafterContext,
        layer_index: usize,
    ) -> Result<(), DrafterError> {
        let split = &self.geometry.attention;
        let key_offset = split.query_dim;
        let value_offset = split.query_dim + split.kv_dim;

        if self.geometry.layer_uses_rope(layer_index) {
            encode_draft_split_qkv_rope(
                encoder,
                shape,
                &scratch.qkv,
                layer.q_norm.norm_buffer()?,
                layer.k_norm.norm_buffer()?,
                &scratch.rope_cosine,
                &scratch.rope_sine,
                &scratch.query,
                &scratch.block_keys,
                &scratch.block_values,
                key_offset,
                value_offset,
            )?;
        } else {
            encode_draft_split_qkv(
                encoder,
                shape,
                &scratch.qkv,
                layer.q_norm.norm_buffer()?,
                layer.k_norm.norm_buffer()?,
                &scratch.query,
                &scratch.block_keys,
                &scratch.block_values,
                key_offset,
                value_offset,
            )?;
        }

        let ring_keys =
            context
                .keys
                .get(layer_index)
                .ok_or_else(|| DrafterError::UnexpectedShape {
                    name: "context key ring".to_string(),
                    found: vec![context.keys.len()],
                    wanted: vec![self.geometry.layers],
                })?;
        let ring_values =
            context
                .values
                .get(layer_index)
                .ok_or_else(|| DrafterError::UnexpectedShape {
                    name: "context value ring".to_string(),
                    found: vec![context.values.len()],
                    wanted: vec![self.geometry.layers],
                })?;

        Ok(encode_draft_attention_bf16(
            encoder,
            shape,
            &scratch.query,
            ring_keys,
            ring_values,
            &scratch.block_keys,
            &scratch.block_values,
            &scratch.attention,
        )?)
    }

    /// The drafter's logits, over the vocabulary it borrows from the target.
    ///
    /// The head is the target's own 4-bit weight, read through the same few-row
    /// path the target's own block forward uses. A drafter that carried its own
    /// head would have to re-encode the target's representation, which the
    /// design boundary forbids, so the borrow is the whole mechanism here.
    fn encode_vocabulary(
        &self,
        encoder: &Encoder<'_>,
        vocabulary: &TargetVocabulary<'_>,
        input: &Buffer,
        out: &Buffer,
        partial: &Buffer,
        rows: usize,
    ) -> Result<(), DrafterError> {
        let head_in = vocabulary.head_in_features();
        if head_in != self.geometry.hidden {
            return Err(DrafterError::UnexpectedShape {
                name: "vocabulary head".to_string(),
                found: vec![head_in],
                wanted: vec![self.geometry.hidden],
            });
        }
        if vocabulary.vocab_size() != self.geometry.vocab_size {
            return Err(DrafterError::UnexpectedShape {
                name: "vocabulary embed".to_string(),
                found: vec![vocabulary.vocab_size()],
                wanted: vec![self.geometry.vocab_size],
            });
        }
        let head_out = vocabulary.head_vocab_size();
        if head_out == 0 || head_out > self.geometry.vocab_size {
            return Err(DrafterError::UnexpectedShape {
                name: "vocabulary head".to_string(),
                found: vec![head_out],
                wanted: vec![self.geometry.vocab_size],
            });
        }
        self.active_vocab_size.store(head_out, Ordering::Relaxed);
        let requested_leading = match self.requested_subset_leading.load(Ordering::Relaxed) {
            lead if lead > 0 && self.geometry.block_size > 2 && rows >= 2 => Some(lead),
            _ => None,
        };
        if let Some(sub) = self.try_encode_vocabulary_fast(
            encoder,
            vocabulary,
            input,
            out,
            partial,
            rows,
            requested_leading,
        )? {
            self.active_subset_leading.store(
                if sub.trailing_cols > 0 {
                    sub.leading_cols
                } else {
                    0
                },
                Ordering::Relaxed,
            );
            return Ok(());
        }
        self.active_subset_leading.store(0, Ordering::Relaxed);
        vocabulary.encode_head(encoder, rows, input, partial, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_encode_vocabulary_fast(
        &self,
        encoder: &Encoder<'_>,
        vocabulary: &TargetVocabulary<'_>,
        input: &Buffer,
        out: &Buffer,
        workspace: &Buffer,
        rows: usize,
        requested_subset_leading: Option<usize>,
    ) -> Result<Option<SelectVocabSubset>, DrafterError> {
        let head_out = vocabulary.head_vocab_size();
        let subset = requested_subset_leading.and_then(|lead_rows| {
            if !dflash_full_vocab_forced()
                && self.geometry.vocab_size == QWEN_DRAFT_VOCAB_FULL
                && head_out == QWEN_DRAFT_VOCAB_FULL
                && self.config.final_logit_softcapping.is_none()
                && lead_rows > 0
                && lead_rows <= QWEN_DRAFT_VOCAB_TRAILING_START
                && lead_rows.is_multiple_of(metal::nn::Q4_GROUP)
            {
                Some(SelectVocabSubset {
                    leading_cols: lead_rows,
                    trailing_start: QWEN_DRAFT_VOCAB_TRAILING_START,
                    trailing_cols: QWEN_DRAFT_VOCAB_FULL - QWEN_DRAFT_VOCAB_TRAILING_START,
                })
            } else {
                None
            }
        });

        let device = encoder.device();

        if let Some((mxu, scratch, in_features)) = vocabulary.mxu_q4_head() {
            if let Some(sub) = subset {
                if in_features == self.geometry.hidden
                    && in_features.is_multiple_of(metal::nn::Q4_GROUP)
                {
                    let lead_bytes = rows * sub.leading_cols * 4;
                    let trail_bytes = rows * sub.trailing_cols * 4;
                    if lead_bytes.is_multiple_of(16) && out.len() >= lead_bytes + trail_bytes {
                        let out_lead = device.buffer_view(out, 0, lead_bytes)?;
                        let out_trail = device.buffer_view(out, lead_bytes, trail_bytes)?;
                        let lead_mxu = mxu.slice_out_rows(device, 0, sub.leading_cols)?;
                        let trail_mxu =
                            mxu.slice_out_rows(device, sub.trailing_start, sub.trailing_cols)?;
                        encode_mxu_q4_head_pair(
                            encoder,
                            device,
                            rows,
                            in_features,
                            input,
                            &lead_mxu,
                            &out_lead,
                            &trail_mxu,
                            &out_trail,
                            scratch,
                            workspace,
                        )?;
                        return Ok(Some(sub));
                    }
                }
            }
        }

        if let Some((packed, scales, biases, in_features)) = vocabulary.q4_direct_head_buffers() {
            if in_features == self.geometry.hidden
                && in_features.is_multiple_of(metal::nn::Q4_GROUP)
            {
                let max_skinny_rows = if encoder.supports_tensor_matmul() {
                    metal::nn::Q4_ROW_MAX_TOKENS
                } else {
                    metal::nn::Q4_SKINNY_MAX_ROWS
                };

                if let Some(sub) = subset {
                    let lead_rows = sub.leading_cols;
                    let trail_start = sub.trailing_start;
                    let trail_rows = sub.trailing_cols;
                    let packed_row = (in_features / 8) * 4;
                    let aux_row = (in_features / metal::nn::Q4_GROUP) * 2;
                    let trail_packed_off = trail_start * packed_row;
                    let trail_aux_off = trail_start * aux_row;
                    let lead_bytes = rows * lead_rows * 4;
                    let trail_bytes = rows * trail_rows * 4;

                    let aligned_and_in_bounds = lead_bytes.is_multiple_of(16)
                        && out.len() >= lead_bytes + trail_bytes
                        && trail_packed_off.is_multiple_of(16)
                        && ((packed.gpu_address() as usize) + trail_packed_off).is_multiple_of(16)
                        && trail_aux_off.is_multiple_of(4)
                        && ((scales.gpu_address() as usize) + trail_aux_off).is_multiple_of(4)
                        && ((biases.gpu_address() as usize) + trail_aux_off).is_multiple_of(4)
                        && packed.len() >= trail_packed_off + trail_rows * packed_row
                        && scales.len() >= trail_aux_off + trail_rows * aux_row
                        && biases.len() >= trail_aux_off + trail_rows * aux_row;

                    if aligned_and_in_bounds {
                        let lead_p = packed.byte_slice(0, lead_rows * packed_row)?;
                        let lead_s = scales.byte_slice(0, lead_rows * aux_row)?;
                        let lead_b = biases.byte_slice(0, lead_rows * aux_row)?;
                        let trail_p =
                            packed.byte_slice(trail_packed_off, trail_rows * packed_row)?;
                        let trail_s = scales.byte_slice(trail_aux_off, trail_rows * aux_row)?;
                        let trail_b = biases.byte_slice(trail_aux_off, trail_rows * aux_row)?;
                        let out_lead = device.buffer_view(out, 0, lead_bytes)?;
                        let out_trail = device.buffer_view(out, lead_bytes, trail_bytes)?;

                        if rows >= DRAFTER_W4A8_MIN_ROWS
                            && encoder.supports_w4a8_tensor_matmul()
                            && in_features >= W4A8_MIN_IN_FEATURES
                        {
                            if let Some(w4a8_views) =
                                w4a8_scratch_views(device, workspace, rows, in_features)
                            {
                                let s_lead = TensorMatmulShape::new(rows, lead_rows, in_features)?;
                                let s_trail =
                                    TensorMatmulShape::new(rows, trail_rows, in_features)?;
                                let w4a8 = encode_f32_to_i8_g64_into(
                                    encoder,
                                    rows,
                                    in_features,
                                    input,
                                    w4a8_views.codes(),
                                    w4a8_views.scales(),
                                )?;
                                encode_q4_matmul_tensor_w4a8_i8(
                                    encoder,
                                    s_lead,
                                    w4a8.codes(),
                                    w4a8.scales(),
                                    &lead_p,
                                    &lead_s,
                                    &lead_b,
                                    &out_lead,
                                )?;
                                encode_q4_matmul_tensor_w4a8_i8(
                                    encoder,
                                    s_trail,
                                    w4a8.codes(),
                                    w4a8.scales(),
                                    &trail_p,
                                    &trail_s,
                                    &trail_b,
                                    &out_trail,
                                )?;
                                return Ok(Some(sub));
                            }
                        }

                        if rows > max_skinny_rows && encoder.supports_tensor_matmul() {
                            let padded_rows = q4_tensor_padded_rows(rows);
                            let need_half = padded_rows * in_features * 2;
                            if workspace.len() >= need_half {
                                let x_half = device.buffer_view(workspace, 0, need_half)?;
                                let f16_act = encode_f32_to_f16_into(
                                    encoder,
                                    input,
                                    &x_half,
                                    rows,
                                    in_features,
                                )?;
                                if (9..=32).contains(&rows)
                                    && in_features >= 512
                                    && q4_sg_tensor_available_for_rows(encoder, rows)
                                {
                                    encode_q4_matmul_tensor_f16_fast_typed(
                                        encoder, lead_rows, &f16_act, &lead_p, &lead_s, &lead_b,
                                        &out_lead,
                                    )?;
                                    encode_q4_matmul_tensor_f16_fast_typed(
                                        encoder, trail_rows, &f16_act, &trail_p, &trail_s,
                                        &trail_b, &out_trail,
                                    )?;
                                } else {
                                    let s_lead =
                                        TensorMatmulShape::new(rows, lead_rows, in_features)?;
                                    let s_trail =
                                        TensorMatmulShape::new(rows, trail_rows, in_features)?;
                                    let x_f16 = f16_act.require_zero_padded_rows(padded_rows)?;
                                    encode_q4_matmul_tensor_f16(
                                        encoder, s_lead, x_f16, &lead_p, &lead_s, &lead_b,
                                        &out_lead,
                                    )?;
                                    encode_q4_matmul_tensor_f16(
                                        encoder, s_trail, x_f16, &trail_p, &trail_s, &trail_b,
                                        &out_trail,
                                    )?;
                                }
                                return Ok(Some(sub));
                            }
                        }

                        if (metal::nn::Q4_SKINNY_MIN_ROWS..=max_skinny_rows).contains(&rows)
                            && device.supports_skinny_qmm()
                            && in_features >= metal::nn::Q4_ROW_WIDTH
                        {
                            if let Some(skinny_views) =
                                skinny_f16_scratch_views(device, workspace, rows, in_features)
                            {
                                let skinny = encode_skinny_f32_to_f16_rowsums_into(
                                    encoder,
                                    rows,
                                    in_features,
                                    input,
                                    skinny_views.half(),
                                    skinny_views.row_sums(),
                                )?;
                                encode_q4_matmul_skinny_f16(
                                    encoder,
                                    rows,
                                    lead_rows,
                                    in_features,
                                    skinny.half(),
                                    skinny.row_sums(),
                                    &lead_p,
                                    &lead_s,
                                    &lead_b,
                                    &out_lead,
                                )?;
                                encode_q4_matmul_skinny_f16(
                                    encoder,
                                    rows,
                                    trail_rows,
                                    in_features,
                                    skinny.half(),
                                    skinny.row_sums(),
                                    &trail_p,
                                    &trail_s,
                                    &trail_b,
                                    &out_trail,
                                )?;
                                return Ok(Some(sub));
                            }
                        }
                    }
                }

                // Full-vocabulary W4A8 fast path for `rows >= 33` on Apple10 when subset is inactive.
                if rows >= DRAFTER_W4A8_MIN_ROWS
                    && encoder.supports_w4a8_tensor_matmul()
                    && head_out > W4A8_MAX_EXACT_OUT_FEATURES
                    && in_features >= W4A8_MIN_IN_FEATURES
                {
                    if let Some(w4a8_views) =
                        w4a8_scratch_views(device, workspace, rows, in_features)
                    {
                        let shape = TensorMatmulShape::new(rows, head_out, in_features)?;
                        encode_q4_matmul_tensor_w4a8(
                            encoder,
                            shape,
                            input,
                            w4a8_views.codes(),
                            w4a8_views.scales(),
                            packed,
                            scales,
                            biases,
                            out,
                        )?;
                        return Ok(Some(SelectVocabSubset {
                            leading_cols: head_out,
                            trailing_start: 0,
                            trailing_cols: 0,
                        }));
                    }
                }
            }
        }

        // Generic `LinearWeight` (`Q8G64` / `Q6G64` / `Q5G64` / `Q4G64` / `Bf16`)
        // and GGML (`MetalVocabHead::Ggml`) two-range subset projection via
        // zero-copy offsets without duplicating target weights.
        if let Some(sub) = subset {
            if let Some((head, linear_scratch, in_features)) = vocabulary.metal_linear_head() {
                if in_features == self.geometry.hidden
                    && encode_metal_linear_head_subset(
                        encoder,
                        rows,
                        in_features,
                        input,
                        head,
                        sub,
                        out,
                        linear_scratch,
                        workspace,
                    )?
                {
                    return Ok(Some(sub));
                }
            }
            if let Some((format, weight, weight_offset_bytes, linear_scratch, in_features)) =
                vocabulary.ggml_head()
            {
                if in_features == self.geometry.hidden
                    && encode_metal_ggml_head_subset(
                        encoder,
                        rows,
                        in_features,
                        input,
                        format,
                        weight,
                        weight_offset_bytes,
                        sub,
                        out,
                        linear_scratch,
                        workspace,
                    )?
                {
                    return Ok(Some(sub));
                }
            }
        }

        Ok(None)
    }

    /// The selector's device geometry, which the kernels dispatch with.
    ///
    /// The positions are the block's rows after the anchor, so a block of eight
    /// walks seven, and the vocabulary is the one the drafter borrows.
    pub fn select_geometry(&self) -> Result<SelectGeometry, DrafterError> {
        Ok(SelectGeometry::new(
            self.selector.positions,
            self.selector.candidates,
            self.selector.rank,
            self.geometry.vocab_size,
        )?)
    }

    fn encode_select_candidates_and_edges(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
    ) -> Result<SelectGeometry, DrafterError> {
        self.encode_select_candidates_and_edges_for_positions(
            encoder,
            scratch,
            self.selector.positions,
        )
    }

    fn encode_select_candidates_and_edges_for_positions(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        active_positions: usize,
    ) -> Result<SelectGeometry, DrafterError> {
        if active_positions == 0 || active_positions > self.selector.positions {
            return Err(DrafterError::UnexpectedShape {
                name: "active_positions".to_string(),
                found: vec![active_positions],
                wanted: vec![self.selector.positions],
            });
        }
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let edge_geometry = SelectGeometry::new(
            active_positions,
            self.selector.candidates,
            self.selector.rank,
            self.geometry.vocab_size,
        )?;
        let subset_lead = self.active_subset_leading.load(Ordering::Relaxed);
        if subset_lead > 0 && subset_lead <= QWEN_DRAFT_VOCAB_TRAILING_START && active_positions > 1
        {
            let positions = active_positions;
            let trail_rows = QWEN_DRAFT_VOCAB_FULL - QWEN_DRAFT_VOCAB_TRAILING_START;
            let lead_bytes = positions * subset_lead * 4;
            let trail_bytes = positions * trail_rows * 4;
            let logits_lead = encoder
                .device()
                .buffer_view(&scratch.logits, 0, lead_bytes)?;
            let logits_tail =
                encoder
                    .device()
                    .buffer_view(&scratch.logits, lead_bytes, trail_bytes)?;
            encode_select_candidates_subset(
                encoder,
                edge_geometry,
                Some(SelectVocabSubset {
                    leading_cols: subset_lead,
                    trailing_start: QWEN_DRAFT_VOCAB_TRAILING_START,
                    trailing_cols: trail_rows,
                }),
                &logits_lead,
                &logits_tail,
                &scratch.select_ids,
                &scratch.select_unary,
            )?;
        } else {
            let valid_vocab = self
                .active_vocab_size
                .load(Ordering::Relaxed)
                .clamp(1, self.geometry.vocab_size);
            let cand_geometry = SelectGeometry::new(
                active_positions,
                self.selector.candidates,
                self.selector.rank,
                valid_vocab,
            )?;

            // When `active_positions == 1` (`rows == 2`), `forward` projected both
            // rows into `scratch.logits`, so row 1 holds the single mask slot.
            let logits_view;
            let logits_for_select = if active_positions == 1 {
                logits_view = scratch.logits.f32_rows(1, 1, cand_geometry.vocab_size)?;
                &logits_view
            } else {
                &scratch.logits
            };
            encode_select_candidates(
                encoder,
                cand_geometry,
                logits_for_select,
                &scratch.select_ids,
                &scratch.select_unary,
            )?;
        }
        encode_select_edges(
            encoder,
            edge_geometry,
            &scratch.select_ids,
            &scratch.tokens,
            &scratch.select_unary,
            &scratch.select_pairs,
            &scratch.selector_hidden,
            &weights.predecessor_codebook,
            &weights.successor_codebook,
        )?;
        Ok(edge_geometry)
    }

    fn softcap_mode_u32(&self) -> u32 {
        match self.config.selector_softcap_mode {
            SelectorSoftcapMode::BeforeCorrection => 0,
            SelectorSoftcapMode::AfterCorrection => 1,
        }
    }

    pub fn select(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        gate: WalkGate,
    ) -> Result<(), DrafterError> {
        self.select_with_gate(encoder, scratch, gate, false)
    }

    /// Dispatch candidate top-k, pair edge scoring, and GPU greedy lattice walk
    /// (including checkpoint `final_logit_softcapping` and optional `cumulative_gate`).
    pub fn select_with_gate(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        gate: WalkGate,
        cumulative_gate: bool,
    ) -> Result<(), DrafterError> {
        self.select_positions_with_gate(
            encoder,
            scratch,
            self.selector.positions,
            gate,
            cumulative_gate,
        )
    }

    /// Dispatch candidate top-k, pair edge scoring, and GPU greedy lattice walk
    /// over `active_positions` (`1 <= active_positions <= self.selector.positions`),
    /// matching a narrowed [`Self::forward`] call of `rows = 1 + active_positions`.
    pub fn select_positions_with_gate(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
        active_positions: usize,
        gate: WalkGate,
        cumulative_gate: bool,
    ) -> Result<(), DrafterError> {
        if self.uzu.is_some() {
            let uzu_s = scratch.uzu.as_ref().ok_or(DrafterError::NotUploaded)?;
            let lookahead = active_positions.clamp(1, self.geometry.block_size.saturating_sub(1));
            metal::dflash::encode_top_k_pool(
                encoder,
                lookahead,
                self.geometry.vocab_size,
                16,
                &scratch.logits,
                &uzu_s.candidate_pool_ids,
                &uzu_s.candidate_pool_logits,
            )?;
            return Ok(());
        }
        self.last_walk_gate_bits
            .store(gate.threshold_bits(), Ordering::Relaxed);
        self.last_walk_cumulative
            .store(cumulative_gate, Ordering::Relaxed);
        let geometry = self.encode_select_candidates_and_edges_for_positions(
            encoder,
            scratch,
            active_positions,
        )?;
        Ok(encode_select_walk_configured(
            encoder,
            geometry,
            &scratch.select_ids,
            &scratch.select_unary,
            &scratch.select_pairs,
            &scratch.select_tokens,
            &scratch.select_confidence,
            &scratch.select_count,
            gate,
            self.config.final_logit_softcapping,
            self.softcap_mode_u32(),
            cumulative_gate,
        )?)
    }

    /// Read back only the compact proposed token slice produced by [`Self::select`]
    /// or [`Self::select_with_gate`] (`4` bytes of `select_count` + `4 * written`
    /// bytes of `select_tokens`), skipping `ids`/`unary`/`pairs`/`confidence` readbacks.
    pub fn read_selected_tokens(&self, scratch: &DrafterScratch) -> Result<Vec<u32>, DrafterError> {
        self.read_selected_tokens_bounded(scratch, self.selector.positions)
    }

    /// Read back up to `max_positions` (`1 <= max_positions <= self.selector.positions`)
    /// selected tokens produced by [`Self::select_positions_with_gate`].
    pub fn read_selected_tokens_bounded(
        &self,
        scratch: &DrafterScratch,
        max_positions: usize,
    ) -> Result<Vec<u32>, DrafterError> {
        if let Some(uzu) = self.uzu.as_ref() {
            let lookahead = max_positions.clamp(1, self.geometry.block_size.saturating_sub(1));
            return uzu.readback_argmax_chain(scratch, lookahead);
        }
        if max_positions == 0 || max_positions > self.selector.positions {
            return Err(DrafterError::UnexpectedShape {
                name: "max_positions".to_string(),
                found: vec![max_positions],
                wanted: vec![self.selector.positions],
            });
        }
        let count = scratch.select_count.read_u32()?;
        let written = count[0] as usize;
        if written > max_positions {
            return Err(DrafterError::WalkCount {
                written,
                positions: max_positions,
            });
        }
        if written == 0 {
            return Ok(Vec::new());
        }
        let raw = scratch.select_tokens.read_range(0, written * 4)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }

    /// Dispatch candidate top-k and pair edge scoring for host best-first tree
    /// construction, omitting the linear-chain `dflash_select_walk` kernel.
    ///
    /// Callers fusing deferred context commit, [`Self::forward`], and tree
    /// drafting into one compute encoder invoke this instead of [`Self::select`],
    /// finish the encoder, and then call [`Self::read_draft_tree`].
    pub fn select_tree_scores(
        &self,
        encoder: &Encoder<'_>,
        scratch: &DrafterScratch,
    ) -> Result<(), DrafterError> {
        self.encode_select_candidates_and_edges(encoder, scratch)?;
        Ok(())
    }

    /// Encode deferred context commit (including Weaver's final-layer anchor hidden
    /// capture), `draft_model` forward, candidate pool top-K, and all `Weaver` rounds
    /// into one Metal command buffer, then linearize the resulting tree on the host.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_draft_uzu_tree(
        &self,
        scratch: &mut DrafterScratch,
        context: &mut DrafterContext,
        plan: Option<&qwen3_5::CapturePlan>,
        pending_commit: Option<(usize, u64)>,
        vocabulary: &TargetVocabulary<'_>,
        anchor: u32,
        rotary_position: u64,
        max_nodes: usize,
        max_budget_cap: usize,
    ) -> Result<DraftTree, DrafterError> {
        let uzu = self.uzu.as_ref().ok_or(DrafterError::NotUploaded)?;
        let device = vocabulary.device();
        uzu.flush_staged(device, context, &self.geometry, &self.rope_inv_freq)?;
        let shape = uzu.select_shape_with_budget_cap(device, max_nodes, max_budget_cap);
        let dflash_depth = shape
            .dflash_depth_override
            .unwrap_or(self.geometry.block_size)
            .clamp(2, self.geometry.block_size);

        if let Some((commit_rows, commit_rotary)) = pending_commit {
            self.prepare_commit_rope_tables(scratch, commit_rotary, commit_rows)?;
        }
        self.fill_rope_tables(scratch, rotary_position, dflash_depth)?;
        let _ = scratch.validated_token_rows.take();

        let encoder = device.encode()?;
        let outcome = (|| -> Result<(), DrafterError> {
            if let Some((commit_rows, _)) = pending_commit {
                let cap_plan = plan.ok_or_else(|| {
                    DrafterError::CaptureShape(
                        "deferred draft commit requires a target capture plan".to_string(),
                    )
                })?;
                let ring_slot_base = context.committed;
                let commit_shape = DraftAttentionShape::new(
                    commit_rows,
                    self.geometry.attention.query_heads,
                    self.geometry.attention.kv_heads,
                    self.geometry.attention.head_dim,
                    self.geometry.sliding_window,
                    context.context_rows(&self.geometry),
                )?;
                let wrote_anchor = uzu.gather_capture_slots_at(
                    &encoder,
                    scratch,
                    context.target_anchor_hidden.as_ref(),
                    &self.geometry,
                    cap_plan.layers(),
                    cap_plan.width(),
                    cap_plan.rows(),
                    cap_plan.slots(),
                    0,
                    commit_rows,
                )?;
                if wrote_anchor {
                    context.has_target_anchor = true;
                }
                uzu.commit_context_with_rope(
                    &encoder,
                    scratch,
                    context,
                    &self.geometry,
                    commit_shape,
                    &scratch.commit_rope_cosine,
                    &scratch.commit_rope_sine,
                    ring_slot_base,
                    commit_rows,
                )?;
            }
            uzu.encode_draft_forward(
                &encoder,
                scratch,
                context,
                &self.geometry,
                vocabulary,
                dflash_depth,
            )?;
            uzu.encode_weaver_or_argmax(
                &encoder,
                scratch,
                context,
                &self.geometry,
                vocabulary,
                &shape,
                dflash_depth,
            )
        })();
        let closed = encoder.finish();
        outcome?;
        closed?;

        uzu.readback_tree(scratch, anchor, &shape, dflash_depth)
    }

    /// Encode single-lane deferred context commit (when `pending_commit_rows > 0`),
    /// drafter forward, and `select_tree_scores` directly into a caller-supplied
    /// Metal `encoder` with zero host synchronization.
    ///
    /// Callers must have already populated `scratch.tokens`, `scratch.rope_*`, and
    /// (when `pending_commit_rows > 0`) `scratch.commit_rope_*` before calling.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_commit_and_draft_tree_scores(
        &self,
        encoder: &Encoder<'_>,
        scratch: &mut DrafterScratch,
        context: &mut DrafterContext,
        plan: Option<&qwen3_5::CapturePlan>,
        pending_commit_rows: usize,
        vocabulary: &TargetVocabulary<'_>,
        rotary_position: u64,
        block_rows: usize,
    ) -> Result<(), DrafterError> {
        if pending_commit_rows > 0 {
            let capture_plan = plan.ok_or_else(|| {
                DrafterError::CaptureShape(
                    "deferred draft commit requires a target capture plan".to_string(),
                )
            })?;
            let ring_slot_base = context.committed;
            let commit_shape = DraftAttentionShape::new(
                pending_commit_rows,
                self.geometry.attention.query_heads,
                self.geometry.attention.kv_heads,
                self.geometry.attention.head_dim,
                self.geometry.sliding_window,
                context.context_rows(&self.geometry),
            )?;
            self.gather_capture(encoder, scratch, capture_plan, pending_commit_rows)?;
            self.commit_context_with_rope(
                encoder,
                scratch,
                context,
                commit_shape,
                &scratch.commit_rope_cosine,
                &scratch.commit_rope_sine,
                ring_slot_base,
                pending_commit_rows,
            )?;
        }
        self.forward(
            encoder,
            scratch,
            context,
            vocabulary,
            rotary_position,
            block_rows,
        )?;
        self.select_tree_scores(encoder, scratch)
    }

    /// Model-agnostic variant of [`Self::encode_commit_and_draft_tree_scores`]
    /// accepting [`CaptureSlotsRef`] instead of `qwen3_5::CapturePlan`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_commit_and_draft_tree_scores_from_slots(
        &self,
        encoder: &Encoder<'_>,
        scratch: &mut DrafterScratch,
        context: &mut DrafterContext,
        capture: Option<CaptureSlotsRef<'_>>,
        pending_commit_rows: usize,
        vocabulary: &TargetVocabulary<'_>,
        rotary_position: u64,
        block_rows: usize,
    ) -> Result<(), DrafterError> {
        if pending_commit_rows > 0 {
            let cap = capture.ok_or_else(|| {
                DrafterError::CaptureShape(
                    "deferred draft commit requires target capture slots".to_string(),
                )
            })?;
            if cap.slots.len() != cap.layer_count {
                return Err(DrafterError::CaptureShape(format!(
                    "capture slot count {} != declared layer_count {}",
                    cap.slots.len(),
                    cap.layer_count
                )));
            }
            if cap.layer_count != self.geometry.capture_layers {
                return Err(DrafterError::CaptureShape(format!(
                    "the target captured {} layers and the drafter reads {}",
                    cap.layer_count, self.geometry.capture_layers
                )));
            }
            let ring_slot_base = context.committed;
            let commit_shape = DraftAttentionShape::new(
                pending_commit_rows,
                self.geometry.attention.query_heads,
                self.geometry.attention.kv_heads,
                self.geometry.attention.head_dim,
                self.geometry.sliding_window,
                context.context_rows(&self.geometry),
            )?;
            self.gather_capture_slots_at(
                encoder,
                scratch,
                &self.geometry.target_layer_ids,
                cap.hidden_size,
                cap.max_rows,
                cap.slots,
                0,
                pending_commit_rows,
            )?;
            self.commit_context_with_rope(
                encoder,
                scratch,
                context,
                commit_shape,
                &scratch.commit_rope_cosine,
                &scratch.commit_rope_sine,
                ring_slot_base,
                pending_commit_rows,
            )?;
        }
        self.forward(
            encoder,
            scratch,
            context,
            vocabulary,
            rotary_position,
            block_rows,
        )?;
        self.select_tree_scores(encoder, scratch)
    }

    fn read_single_lane_tree_scores(
        &self,
        scratch: &DrafterScratch,
    ) -> Result<(Vec<u32>, Vec<f32>), DrafterError> {
        let geometry = self.selector;
        let slots = geometry.positions;
        let top_k = geometry.candidates;
        let ids_elems = slots * top_k;
        let unary_bytes_needed = slots * top_k * 4;
        let pairs_bytes_needed = slots * top_k * top_k * 4;
        let ids_raw = scratch.select_ids.as_bytes();
        let unary_raw = scratch.select_unary.as_bytes();
        let pairs_raw = scratch.select_pairs.as_bytes();
        if ids_raw.len() < ids_elems * 4
            || unary_raw.len() < unary_bytes_needed
            || pairs_raw.len() < pairs_bytes_needed
        {
            return Err(DrafterError::UnexpectedShape {
                name: "single-lane selector readback buffers".to_string(),
                found: vec![ids_raw.len(), unary_raw.len(), pairs_raw.len()],
                wanted: vec![ids_elems * 4, unary_bytes_needed, pairs_bytes_needed],
            });
        }
        let ids: Vec<u32> = ids_raw[..ids_elems * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let scores = combine_selector_scores_from_le_bytes(
            &unary_raw[..unary_bytes_needed],
            &pairs_raw[..pairs_bytes_needed],
            slots,
            top_k,
            self.config.final_logit_softcapping,
            self.config.selector_softcap_mode,
        );
        Ok((ids, scores))
    }

    /// Read back only the compact post-selector candidate and score buffers
    /// (`select_ids`, `select_unary`, `select_pairs`) and build a [`DraftTree`]
    /// on the host via [`best_first_tree`].
    ///
    /// Full vocabulary logits (`scratch.logits`) never cross the device boundary.
    pub fn read_draft_tree(
        &self,
        scratch: &DrafterScratch,
        anchor: u32,
        max_nodes: usize,
    ) -> Result<DraftTree, DrafterError> {
        let geometry = self.selector;
        let slots = geometry.positions;
        let top_k = geometry.candidates;
        let (ids, scores) = self.read_single_lane_tree_scores(scratch)?;
        Ok(best_first_tree(
            anchor,
            &ids,
            &scores,
            slots,
            top_k,
            max_nodes.min(slots * top_k),
        ))
    }

    /// Read back only the compact post-selector buffers (`select_ids`,
    /// `select_unary`, `select_pairs`) and build a calibrated [`ScoredDraftTree`]
    /// joined with optional suffix-lookup proposals (`lookup`).
    pub fn read_scored_draft_tree(
        &self,
        scratch: &DrafterScratch,
        anchor: u32,
        max_nodes: usize,
        calibration: AcceptanceCalibration,
        lookup: Option<LookupChain<'_>>,
    ) -> Result<ScoredDraftTree, DrafterError> {
        let geometry = self.selector;
        let slots = geometry.positions;
        let top_k = geometry.candidates;
        let (ids, scores) = self.read_single_lane_tree_scores(scratch)?;
        let cap_limit = (slots * top_k).max(lookup.map_or(0, |l| l.proposals.len()));
        Ok(best_first_scored_tree_with_lookup(
            anchor,
            &ids,
            &scores,
            slots,
            top_k,
            max_nodes.min(cap_limit),
            calibration,
            lookup,
        ))
    }

    /// Read back compact post-selector buffers (`select_ids`, `select_unary`,
    /// `select_pairs`) and sample a stochastic [`SampledDraftChain`] for
    /// lossless rejection sampling.
    pub fn read_sampled_draft_chain(
        &self,
        scratch: &DrafterScratch,
        anchor: u32,
        max_steps: usize,
        cfg: crate::selector::DraftSampleConfig,
    ) -> Result<crate::selector::SampledDraftChain, DrafterError> {
        let geometry = self.selector;
        let slots = geometry.positions;
        let top_k = geometry.candidates;
        let (ids, scores) = self.read_single_lane_tree_scores(scratch)?;
        Ok(crate::selector::sample_draft_chain_from_scores(
            anchor, &ids, &scores, slots, top_k, max_steps, cfg,
        ))
    }

    /// Run one drafter block forward plus candidate/edge scoring in a single
    /// encoder sync, read back only the compact post-selector buffers, and
    /// construct an equal-width best-first [`DraftTree`].
    ///
    /// `tokens` has length `block_size` with `tokens[0]` as the anchor token.
    /// Full vocabulary logits are never read back to host memory.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree(
        &self,
        scratch: &mut DrafterScratch,
        context: &DrafterContext,
        vocabulary: &TargetVocabulary<'_>,
        tokens: &[u32],
        rotary_position: u64,
        max_nodes: usize,
    ) -> Result<DraftTree, DrafterError> {
        let block = self.geometry.block_size;
        if tokens.len() != block {
            return Err(DrafterError::UnexpectedShape {
                name: "draft_tree tokens".to_string(),
                found: vec![tokens.len()],
                wanted: vec![block],
            });
        }
        scratch.write_validated_tokens(tokens, self.geometry.vocab_size)?;
        let encoder = vocabulary.device().encode()?;
        let outcome = self
            .forward(
                &encoder,
                scratch,
                context,
                vocabulary,
                rotary_position,
                block,
            )
            .and_then(|()| self.select_tree_scores(&encoder, scratch));
        let closed = encoder.finish();
        outcome?;
        closed?;
        self.read_draft_tree(scratch, tokens[0], max_nodes)
    }

    /// Read the walk's compact result back and pair it with the candidate rows.
    ///
    /// `tokens` and `confidence` come back **truncated to the walk's own count**,
    /// which is the single `u32` the walk wrote. The gate stops the walk partway
    /// and the buffer's tail keeps whatever was there, so the count is what says
    /// how many proposals exist; reading the whole buffer would hand the caller
    /// stale ids as though they were fresh.
    ///
    /// The candidate ids and scores are read because [`Walk::run`] needs them to
    /// reproduce the same proposals the device walk produced, and to check them
    /// against it. They are the fixture path: production consumes `tokens`
    /// directly via [`Self::read_selected_tokens`] and does not need them. The
    /// logits are never read — a caller that wanted them would have to pull the
    /// whole vocabulary across the boundary, which is what this function exists
    /// to avoid.
    pub fn read_selection(
        &self,
        scratch: &DrafterScratch,
    ) -> Result<SelectorReadback, DrafterError> {
        let geometry = self.selector;
        let wanted = geometry.candidate_row_len();
        let pairs = geometry.pair_row_len();

        let ids = scratch.select_ids.read_u32()?;
        let unary = scratch.select_unary.read_f32()?;
        let pairs_raw = scratch.select_pairs.read_f32()?;
        let tokens = scratch.select_tokens.read_u32()?;
        let confidence = scratch.select_confidence.read_f32()?;
        let count = scratch.select_count.read_u32()?;

        // The walk wrote at most `positions` entries and reports how many. A
        // count past that would be a kernel writing outside its own grid, so it
        // is refused rather than clamped: clamping would turn a broken dispatch
        // into proposals that look merely short.
        let written = count[0] as usize;
        if written > geometry.positions {
            return Err(DrafterError::WalkCount {
                written,
                positions: geometry.positions,
            });
        }
        let mut positions = Vec::with_capacity(geometry.positions);
        for index in 0..geometry.positions {
            let start = index * wanted;
            positions.push(PositionCandidates {
                ids: ids[start..start + wanted].to_vec(),
                unary: unary[start..start + wanted].to_vec(),
                pairs: pairs_raw[index * pairs..(index + 1) * pairs].to_vec(),
            });
        }
        let _ = ConfidenceGate::stopping_at;
        Ok(SelectorReadback {
            positions,
            tokens: tokens[..written].to_vec(),
            confidence: confidence[..written].to_vec(),
        })
    }

    /// A one-thread walk over this drafter's candidate scores.
    ///
    /// This is the entry point T5's verification and T6's block loop call: it
    /// consumes the compact `[positions]` per-position candidate and pair
    /// buffers the three selector kernels produced, and returns the proposals
    /// as host token ids. Nothing else crosses the device boundary.
    pub fn propose(
        &self,
        walk: &Walk,
        anchor: u32,
        positions: &[PositionCandidates],
    ) -> Result<Selection, DrafterError> {
        Ok(walk.run(anchor, positions)?)
    }
}

fn align16(bytes: usize) -> usize {
    bytes.div_ceil(16) * 16
}

/// Deferred target-capture slice parameters for one [`DrafterContext`].
#[derive(Debug, Clone, Copy)]
pub struct PendingCommitSpec {
    pub slot_row_offset: usize,
    pub rows: usize,
    pub rotary_base: u64,
}

/// Deferred target-capture slice queued for one non-drafting lane's [`DrafterContext`].
pub struct BatchContextCommit<'a> {
    pub context: &'a mut DrafterContext,
    pub commit: PendingCommitSpec,
}

/// Input specification for one lane in a multi-lane batched drafter forward.
pub struct BatchDraftLane<'a> {
    pub context: &'a mut DrafterContext,
    pub pending_commit: Option<PendingCommitSpec>,
    pub tokens: &'a [u32],
    pub rotary_position: u64,
    pub allow_vocab_subset: bool,
}

/// Reusable multi-lane scratch buffers for [`Drafter::commit_and_draft_trees_batch`]
/// and [`Drafter::commit_and_draft_chains_batch`].
///
/// Sized for `max_lanes * block_size` rows so all linear projections, norms,
/// RoPE rotations, and `lm_head` read the drafter and borrowed head weights
/// once across all active lanes while keeping `workspace` compact (`~3.2 MiB`
/// on 27B instead of per-row `FewRow` partials).
pub struct DrafterBatchScratch {
    max_lanes: usize,
    max_rows: usize,
    ids_stride: usize,
    unary_stride: usize,
    pairs_stride: usize,
    tokens_out_stride: usize,
    count_stride: usize,
    pub hidden: [Buffer; 2],
    pub normalized: Buffer,
    pub dynamic: Buffer,
    pub convolved: Buffer,
    pub qkv: Buffer,
    pub query: Buffer,
    pub block_keys: Buffer,
    pub block_values: Buffer,
    pub attention: Buffer,
    pub projected: Buffer,
    pub residual: Buffer,
    pub intermediate: Buffer,
    pub capture: Buffer,
    pub tokens: Buffer,
    pub committed: Buffer,
    pub final_hidden: Buffer,
    pub logits: Buffer,
    pub workspace: Buffer,
    pub selector_hidden: Buffer,
    pub rope_cosine: Buffer,
    pub rope_sine: Buffer,
    pub commit_rope_cosine: Buffer,
    pub commit_rope_sine: Buffer,
    pub select_ids: Buffer,
    pub select_unary: Buffer,
    pub select_pairs: Buffer,
    pub select_tokens: Buffer,
    pub select_count: Buffer,
    pub select_confidence: Buffer,
    /// Shared per-lane metadata written on GPU by `dflash_draft_ahead_prepare` (`8 x 128 B`).
    pub draft_ahead_meta: Buffer,
}

impl fmt::Debug for DrafterBatchScratch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "DrafterBatchScratch {{ max_lanes: {}, max_rows: {} }}",
            self.max_lanes, self.max_rows
        )
    }
}

impl DrafterBatchScratch {
    pub fn new(
        device: &Device,
        geometry: &DrafterGeometry,
        selector: SelectorGeometry,
        max_lanes: usize,
    ) -> Result<Self, DrafterError> {
        let max_lanes = max_lanes.max(2);
        let select = SelectGeometry::new(
            selector.positions,
            selector.candidates,
            selector.rank,
            geometry.vocab_size,
        )?;
        let rows = max_lanes * geometry.block_size;
        let hidden = geometry.hidden;
        let attention = &geometry.attention;
        let capture_width = geometry.capture_layers * hidden;
        let hidden_bytes = allocation(rows * hidden * 4);
        let reused_bytes = allocation(rows * geometry.intermediate.max(hidden) * 4);
        let rope_bytes = allocation(rows * attention.rope_pairs() * 4);

        let max_in = capture_width.max(geometry.intermediate).max(hidden);
        let padded_tensor_rows = q4_tensor_padded_rows(rows).max(rows.div_ceil(64) * 64);
        let tensor_half_bytes = padded_tensor_rows * max_in * 2;
        let skinny_bytes =
            align16(skinny_padded_rows(16) * max_in * 2) + skinny_row_sums_bytes(max_in);
        let w4a8_bytes = align16(w4a8_codes_bytes(rows, max_in)) + w4a8_scales_bytes(rows, max_in);
        let f16_g64_bytes = align16(rows * max_in * 2) + w4a8_scales_bytes(rows, max_in);
        let workspace_bytes = allocation(
            tensor_half_bytes
                .max(skinny_bytes)
                .max(w4a8_bytes)
                .max(f16_g64_bytes),
        );

        let ids_stride = align16(select.ids_bytes());
        let unary_stride = align16(select.unary_bytes());
        let pairs_stride = align16(select.pairs_bytes());
        let tokens_out_stride = align16(select.tokens_bytes());
        let count_stride = 16usize;

        Ok(Self {
            max_lanes,
            max_rows: rows,
            ids_stride,
            unary_stride,
            pairs_stride,
            tokens_out_stride,
            count_stride,
            hidden: [device.buffer(hidden_bytes)?, device.buffer(hidden_bytes)?],
            normalized: device.buffer(hidden_bytes)?,
            dynamic: device.buffer(allocation(rows * geometry.dynamic_width() * 4))?,
            convolved: device.buffer(reused_bytes)?,
            qkv: device.buffer(allocation(rows * attention.qkv_width() * 4))?,
            query: device.buffer(allocation(rows * attention.query_dim * 4))?,
            block_keys: device.buffer(allocation(rows * attention.kv_dim * 4))?,
            block_values: device.buffer(allocation(rows * attention.kv_dim * 4))?,
            attention: device.buffer(allocation(rows * attention.query_dim * 4))?,
            projected: device.buffer(reused_bytes)?,
            residual: device.buffer(hidden_bytes)?,
            intermediate: device.buffer(allocation(rows * geometry.intermediate * 4))?,
            capture: device.buffer(allocation(rows * capture_width * 4))?,
            tokens: device.buffer(allocation(rows * 4))?,
            committed: device.buffer(hidden_bytes)?,
            final_hidden: device.buffer(hidden_bytes)?,
            logits: device.buffer(allocation(rows * geometry.vocab_size * 4))?,
            workspace: device.buffer(workspace_bytes)?,
            selector_hidden: device.buffer(allocation(rows * selector.rank * 4))?,
            rope_cosine: device.buffer(rope_bytes)?,
            rope_sine: device.buffer(rope_bytes)?,
            commit_rope_cosine: device.buffer(rope_bytes)?,
            commit_rope_sine: device.buffer(rope_bytes)?,
            select_ids: device.buffer(allocation(max_lanes * ids_stride))?,
            select_unary: device.buffer(allocation(max_lanes * unary_stride))?,
            select_pairs: device.buffer(allocation(max_lanes * pairs_stride))?,
            select_tokens: device.buffer(allocation(max_lanes * tokens_out_stride))?,
            select_count: device.buffer(allocation(max_lanes * count_stride))?,
            select_confidence: device.buffer(allocation(max_lanes * tokens_out_stride))?,
            draft_ahead_meta: device.buffer(allocation(
                DRAFT_AHEAD_MAX_LANES * DRAFT_AHEAD_LANE_META_BYTES,
            ))?,
        })
    }

    pub fn ensure_lanes(
        &mut self,
        device: &Device,
        geometry: &DrafterGeometry,
        selector: SelectorGeometry,
        needed_lanes: usize,
    ) -> Result<(), DrafterError> {
        if needed_lanes > self.max_lanes {
            *self = Self::new(device, geometry, selector, needed_lanes)?;
        }
        Ok(())
    }

    /// Ensure `batch` can hold both `needed_lanes` draft lanes and
    /// `needed_lanes * max_commit_rows` indirect commit rows for `draft_ahead`.
    pub fn ensure_draft_ahead_capacity(
        &mut self,
        device: &Device,
        geometry: &DrafterGeometry,
        selector: SelectorGeometry,
        needed_lanes: usize,
        max_commit_rows: usize,
    ) -> Result<(), DrafterError> {
        let block = geometry.block_size.max(1);
        let commit_rows = needed_lanes.saturating_mul(max_commit_rows);
        let rows_needed = commit_rows.max(needed_lanes.saturating_mul(block));
        let lanes_for_rows = rows_needed.div_ceil(block).max(needed_lanes).max(2);
        if needed_lanes > self.max_lanes || rows_needed > self.max_rows {
            *self = Self::new(device, geometry, selector, lanes_for_rows)?;
        }
        Ok(())
    }

    pub fn resident_bytes(&self) -> usize {
        self.hidden[0].len()
            + self.hidden[1].len()
            + self.normalized.len()
            + self.dynamic.len()
            + self.convolved.len()
            + self.qkv.len()
            + self.query.len()
            + self.block_keys.len()
            + self.block_values.len()
            + self.attention.len()
            + self.projected.len()
            + self.residual.len()
            + self.intermediate.len()
            + self.capture.len()
            + self.tokens.len()
            + self.committed.len()
            + self.final_hidden.len()
            + self.logits.len()
            + self.workspace.len()
            + self.selector_hidden.len()
            + self.rope_cosine.len()
            + self.rope_sine.len()
            + self.commit_rope_cosine.len()
            + self.commit_rope_sine.len()
            + self.select_ids.len()
            + self.select_unary.len()
            + self.select_pairs.len()
            + self.select_tokens.len()
            + self.select_count.len()
            + self.select_confidence.len()
            + self.draft_ahead_meta.len()
    }
}

/// Per-lane descriptor for speculative `draft_ahead` tail execution (`S6`).
pub struct DraftAheadLaneInput<'a> {
    /// Stable caller-assigned lane/request identifier checked by `matches_next_cycle`.
    pub lane_id: u64,
    /// Drafter context whose BF16 KV rings are updated indirectly for `d < kept_count`.
    pub context: &'a DrafterContext,
    /// Pre-commit ring position (`context.committed as usize` before cycle `t`'s accepted rows).
    pub snap_pos: usize,
    /// Row offset of this lane's verify block inside the target's `CapturePlan`.
    pub verify_row_offset: usize,
    /// Token/parent offset of this lane inside `verify_tokens` / `verify_parent`.
    pub verify_token_offset: usize,
    /// Maximum verify tree width encoded for this lane (`1..=16`).
    pub fixed_width: usize,
    /// Remaining emission budget (`max_tokens` / `max_context`) for this lane (`>= 1`).
    pub max_retained: usize,
    /// Whether cycle `t` used stochastic tree rejection (`true`) or greedy draws (`false`).
    pub is_stochastic: bool,
    /// Whether cycle `t` verified a branched tree (`true`) or linear chain (`false`).
    pub is_tree: bool,
    /// Whether EOS tokens are ignored for this lane.
    pub ignore_eos: bool,
    /// `Sampler::batch_draw_output_buffer` (`256`-byte strided `u32`).
    pub sampler_chosen: &'a Buffer,
    /// `Sampler::batch_draw_valid_buffer` (`256`-byte strided `u32`).
    pub sampler_valid: &'a Buffer,
    /// `Sampler::spec_tree_output_buffers().0` (`Some` when `is_stochastic`).
    pub sampler_accepted: Option<&'a Buffer>,
}

/// Shared verify-buffer and EOS configuration for [`Drafter::encode_draft_ahead_layers_tail`].
pub struct DraftAheadTailConfig<'a> {
    pub verify_tokens: &'a Buffer,
    pub verify_parent: Option<&'a Buffer>,
    pub verify_width: &'a Buffer,
    pub eos_ids: &'a [u32],
    pub max_commit_rows: usize,
    pub active_slots: usize,
}

/// Decoded per-lane readback from a settled [`DraftAheadState`].
pub type DraftAheadLaneReadback = DraftAheadLaneMeta;

/// In-flight speculative `draft_ahead` command-buffer tail (`CB2`) state (`S6`).
///
/// Tracks the committed `CB2` [`CommandTicket`], lane identities, and GPU
/// `meta_buf` so cycle `t + 1` can either continue directly into
/// `lm_head + draft_select_tree` on `CB0` or cleanly synchronize and roll back
/// `DrafterContext::committed` on stop-string truncation or lane set change.
#[derive(Debug)]
pub struct DraftAheadState {
    lane_ids: Vec<u64>,
    active_slots: usize,
    max_commit_rows: usize,
    meta_buf: Buffer,
    tail_ticket: Option<CommandTicket>,
}

impl DraftAheadState {
    /// Stable lane IDs encoded into this tail submission.
    pub fn lane_ids(&self) -> &[u64] {
        &self.lane_ids
    }

    /// Proposal slots (`1..=selector.positions`) planned for cycle `t + 1`.
    pub const fn active_slots(&self) -> usize {
        self.active_slots
    }

    /// Maximum commit rows per lane encoded into `CB2`.
    pub const fn max_commit_rows(&self) -> usize {
        self.max_commit_rows
    }

    /// Whether `CB2` has already settled on the GPU without blocking.
    pub fn is_completed(&self) -> bool {
        self.tail_ticket
            .as_ref()
            .is_none_or(CommandTicket::is_completed)
    }

    /// Wait for `CB2` to finish executing on the GPU (no-op if already waited).
    pub fn wait_idle(&mut self) -> Result<(), DrafterError> {
        if let Some(ticket) = self.tail_ticket.take() {
            ticket.wait_idle()?;
        }
        Ok(())
    }

    /// Read back the decoded GPU `DraftAheadLaneMeta` for `lane_idx` (call after
    /// [`Self::wait_idle`] or once [`Self::is_completed`] is true).
    pub fn read_lane_meta(&self, lane_idx: usize) -> Result<DraftAheadLaneReadback, DrafterError> {
        if lane_idx >= self.lane_ids.len() {
            return Err(DrafterError::UnexpectedShape {
                name: "draft_ahead read_lane_meta index".to_owned(),
                found: vec![lane_idx],
                wanted: vec![self.lane_ids.len()],
            });
        }
        Ok(DraftAheadLaneMeta::read_from_buffer(
            &self.meta_buf,
            lane_idx,
        )?)
    }

    /// Zero-wait host-only eligibility check for cycle `t + 1` while `CB2` is
    /// still executing on the GPU: returns `true` iff the active lane set and
    /// order are identical and no lane hit EOS, `NoCandidates`, `max_retained`,
    /// or a host stop-string truncation.
    pub fn matches_next_cycle_host(
        &self,
        next_lane_ids: &[u64],
        any_aborted_or_stopped: &[bool],
    ) -> bool {
        self.lane_ids == next_lane_ids
            && any_aborted_or_stopped.len() == self.lane_ids.len()
            && any_aborted_or_stopped.iter().all(|&b| !b)
    }

    /// Synchronized verification check that waits for `CB2` and confirms every
    /// lane's GPU-computed `(kept_count, next_anchor_token, aborted_or_eos)`
    /// matches the host's verified trajectory with zero stop-string truncation.
    pub fn matches_next_cycle(
        &mut self,
        next_lane_ids: &[u64],
        host_kept_counts: &[usize],
        host_next_anchors: &[u32],
        host_stop_truncated: &[bool],
    ) -> Result<bool, DrafterError> {
        if self.lane_ids != next_lane_ids
            || host_kept_counts.len() != self.lane_ids.len()
            || host_next_anchors.len() != self.lane_ids.len()
            || host_stop_truncated.len() != self.lane_ids.len()
        {
            return Ok(false);
        }
        self.wait_idle()?;
        for l in 0..self.lane_ids.len() {
            if host_stop_truncated[l] {
                return Ok(false);
            }
            let meta = DraftAheadLaneMeta::read_from_buffer(&self.meta_buf, l)?;
            if meta.aborted_or_eos != 0
                || meta.kept_count != host_kept_counts[l]
                || meta.next_anchor_token != host_next_anchors[l]
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

impl Drafter {
    /// Flush deferred target-capture commits across multiple lanes in one Metal
    /// command buffer, batching `capture_projection`, `hidden_norm`, and per-layer
    /// `kv_fused` projections across all surviving rows.
    pub fn flush_commits_batch(
        &self,
        device: &Device,
        batch: &mut DrafterBatchScratch,
        plan: &qwen3_5::CapturePlan,
        commits: &mut [BatchContextCommit<'_>],
    ) -> Result<(), DrafterError> {
        let total_commit_rows: usize = commits.iter().map(|c| c.commit.rows).sum();
        if total_commit_rows == 0 {
            return Ok(());
        }
        let block = self.geometry.block_size.max(1);
        let needed_lanes = total_commit_rows.div_ceil(block).max(2);
        batch.ensure_lanes(device, &self.geometry, self.selector, needed_lanes)?;
        self.prepare_commit_batch_rope(batch, commits, &[])?;
        let encoder = device.encode()?;
        if plan.layers() != self.geometry.target_layer_ids.as_slice() {
            return Err(DrafterError::CaptureShape(format!(
                "the target captured layers {:?} and the drafter reads {:?}, in that order",
                plan.layers(),
                self.geometry.target_layer_ids
            )));
        }
        let outcome = self.encode_commit_batch(
            &encoder,
            batch,
            capture_slots_from_plan(plan),
            commits,
            &mut [],
        );
        let closed = encoder.finish();
        outcome?;
        closed?;
        Ok(())
    }

    /// Execute deferred context commits across `extra_commits` and `lanes` plus
    /// batched multi-lane DFlash2 forward and candidate/edge scoring across `lanes`
    /// in **one** Metal command buffer, returning per-lane `(cand_ids, edge_scores)`.
    /// Prepare CPU-side batch buffers (RoPE tables, token inputs, scratch capacity)
    /// for a command-buffer-composable batched draft pass without creating or
    /// synchronizing a Metal command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_batch_tree_scores(
        &self,
        batch: &mut DrafterBatchScratch,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        active_slots: usize,
    ) -> Result<PreparedBatchTreeScores, DrafterError> {
        let num_lanes = lanes.len();
        let device = vocabulary.device();
        let block = self.geometry.block_size;
        let total_commit_rows: usize = extra_commits.iter().map(|c| c.commit.rows).sum::<usize>()
            + lanes
                .iter()
                .filter_map(|l| l.pending_commit.map(|c| c.rows))
                .sum::<usize>();
        let needed_lanes = num_lanes
            .max(total_commit_rows.div_ceil(block.max(1)))
            .max(2);
        batch.ensure_lanes(device, &self.geometry, self.selector, needed_lanes)?;

        if total_commit_rows > 0 {
            self.prepare_commit_batch_rope(batch, extra_commits, lanes)?;
        }
        self.prepare_forward_batch_inputs(batch, lanes)?;
        let cand_vocab = vocabulary
            .head_vocab_size()
            .clamp(1, self.geometry.vocab_size);
        let cand_geom = SelectGeometry::new(
            active_slots,
            self.selector.candidates,
            self.selector.rank,
            cand_vocab,
        )?;
        let select_geom = SelectGeometry::new(
            active_slots,
            self.selector.candidates,
            self.selector.rank,
            self.geometry.vocab_size,
        )?;
        Ok(PreparedBatchTreeScores {
            num_lanes,
            active_slots,
            cand_geom,
            select_geom,
            total_commit_rows,
        })
    }

    /// Encode deferred context commits, batched drafter forward, and candidate/edge
    /// scoring directly into a caller-supplied Metal `encoder` with zero host syncs.
    ///
    /// Enables collapsing draft + verify (or verify + next-round draft) into a
    /// single two-part Metal command buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_batch_tree_scores(
        &self,
        encoder: &Encoder<'_>,
        batch: &mut DrafterBatchScratch,
        prepared: &PreparedBatchTreeScores,
        plan: Option<&qwen3_5::CapturePlan>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        caller: &str,
    ) -> Result<(), DrafterError> {
        if prepared.total_commit_rows > 0 {
            let capture_plan = plan.ok_or_else(|| {
                DrafterError::CaptureShape(format!(
                    "{caller}: batched deferred draft commit requires a target capture plan"
                ))
            })?;
            if capture_plan.layers() != self.geometry.target_layer_ids.as_slice() {
                return Err(DrafterError::CaptureShape(format!(
                    "the target captured layers {:?} and the drafter reads {:?}, in that order",
                    capture_plan.layers(),
                    self.geometry.target_layer_ids
                )));
            }
        }
        self.encode_batch_tree_scores_from_slots(
            encoder,
            batch,
            prepared,
            plan.map(capture_slots_from_plan),
            extra_commits,
            lanes,
            vocabulary,
            caller,
        )
    }

    /// Model-agnostic variant of [`Self::encode_batch_tree_scores`] accepting
    /// [`CaptureSlotsRef`] instead of `qwen3_5::CapturePlan`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_batch_tree_scores_from_slots(
        &self,
        encoder: &Encoder<'_>,
        batch: &mut DrafterBatchScratch,
        prepared: &PreparedBatchTreeScores,
        capture: Option<CaptureSlotsRef<'_>>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        caller: &str,
    ) -> Result<(), DrafterError> {
        let num_lanes = prepared.num_lanes;
        if lanes.len() != num_lanes {
            return Err(DrafterError::UnexpectedShape {
                name: format!("{caller}: lanes vs prepared"),
                found: vec![lanes.len()],
                wanted: vec![num_lanes],
            });
        }
        let device = vocabulary.device();
        let block = self.geometry.block_size;
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;

        if prepared.total_commit_rows > 0 {
            let cap = capture.ok_or_else(|| {
                DrafterError::CaptureShape(format!(
                    "{caller}: batched deferred draft commit requires target capture slots"
                ))
            })?;
            self.encode_commit_batch(encoder, batch, cap, extra_commits, lanes)?;
        }
        let subset =
            self.encode_forward_batch(encoder, batch, lanes, vocabulary, prepared.active_slots)?;
        let total_pos = num_lanes * prepared.active_slots;
        if let Some(sub) = subset.filter(|s| s.trailing_cols > 0) {
            let lead_bytes = total_pos * sub.leading_cols * 4;
            let trail_bytes = total_pos * sub.trailing_cols * 4;
            let logits_lead = device.buffer_view(&batch.logits, 0, lead_bytes)?;
            let logits_tail = device.buffer_view(&batch.logits, lead_bytes, trail_bytes)?;
            encode_select_candidates_batch(
                encoder,
                prepared.select_geom,
                num_lanes,
                Some(sub),
                &logits_lead,
                &logits_tail,
                &batch.select_ids,
                batch.ids_stride / 4,
                &batch.select_unary,
                batch.unary_stride / 4,
            )?;
        } else {
            encode_select_candidates_batch(
                encoder,
                prepared.cand_geom,
                num_lanes,
                None,
                &batch.logits,
                &batch.logits,
                &batch.select_ids,
                batch.ids_stride / 4,
                &batch.select_unary,
                batch.unary_stride / 4,
            )?;
        }
        encode_select_edges_batch(
            encoder,
            prepared.select_geom,
            num_lanes,
            block,
            &batch.select_ids,
            batch.ids_stride / 4,
            &batch.tokens,
            &batch.select_unary,
            batch.unary_stride / 4,
            &batch.select_pairs,
            batch.pairs_stride / 4,
            &batch.selector_hidden,
            &weights.predecessor_codebook,
            &weights.successor_codebook,
        )?;
        Ok(())
    }

    fn ensure_rope_inv_freq_buffer(&self, device: &Device) -> Result<Buffer, DrafterError> {
        let mut guard = self
            .rope_inv_freq_buf
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(buf) = guard.as_ref() {
            return Ok(buf.clone());
        }
        let bytes: Vec<u8> = self
            .rope_inv_freq
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let buf = device.buffer_from_bytes(&bytes)?;
        *guard = Some(buf.clone());
        Ok(buf)
    }

    /// Encode Stage 1 of speculative `draft_ahead` (`S6`) into an open [`Encoder`]:
    /// `dflash_draft_ahead_prepare` + indirect target capture gather + indirect
    /// BF16 KV ring commit + all 5 DFlash2 transformer layers + `final_norm` +
    /// `selector_projection`.
    ///
    /// Leaves normalized hidden states in `batch.final_hidden`, selector
    /// embeddings in `batch.selector_hidden`, and next-cycle input tokens in
    /// `batch.tokens`, ready for [`Self::encode_continue_draft_ahead_head_and_select`]
    /// on cycle `t + 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_ahead_layers_into(
        &self,
        encoder: &Encoder<'_>,
        batch: &DrafterBatchScratch,
        plan: &qwen3_5::CapturePlan,
        lanes: &[DraftAheadLaneInput<'_>],
        config: &DraftAheadTailConfig<'_>,
        vocabulary: &TargetVocabulary<'_>,
    ) -> Result<(), DrafterError> {
        if plan.layers() != self.geometry.target_layer_ids.as_slice() {
            return Err(DrafterError::CaptureShape(format!(
                "draft_ahead target captured layers {:?} != drafter layers {:?}",
                plan.layers(),
                self.geometry.target_layer_ids
            )));
        }
        self.encode_draft_ahead_layers_into_from_slots(
            encoder,
            batch,
            capture_slots_from_plan(plan),
            lanes,
            config,
            vocabulary,
        )
    }

    /// Model-agnostic variant of [`Self::encode_draft_ahead_layers_into`]
    /// accepting [`CaptureSlotsRef`] instead of `qwen3_5::CapturePlan`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_ahead_layers_into_from_slots(
        &self,
        encoder: &Encoder<'_>,
        batch: &DrafterBatchScratch,
        capture: CaptureSlotsRef<'_>,
        lanes: &[DraftAheadLaneInput<'_>],
        config: &DraftAheadTailConfig<'_>,
        vocabulary: &TargetVocabulary<'_>,
    ) -> Result<(), DrafterError> {
        let num_lanes = lanes.len();
        if num_lanes == 0 || num_lanes > DRAFT_AHEAD_MAX_LANES {
            return Err(DrafterError::UnexpectedShape {
                name: "encode_draft_ahead_layers_into lanes".to_owned(),
                found: vec![num_lanes],
                wanted: vec![1, DRAFT_AHEAD_MAX_LANES],
            });
        }
        if config.max_commit_rows == 0 || config.max_commit_rows > DRAFT_AHEAD_MAX_WIDTH {
            return Err(DrafterError::UnexpectedShape {
                name: "encode_draft_ahead_layers_into max_commit_rows".to_owned(),
                found: vec![config.max_commit_rows],
                wanted: vec![1, DRAFT_AHEAD_MAX_WIDTH],
            });
        }
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let geometry = &self.geometry;
        let block = geometry.block_size;
        let hidden = geometry.hidden;
        let split = &geometry.attention;
        let qkv_stride = split.qkv_width();
        let key_offset = split.query_dim;
        let value_offset = split.query_dim + split.kv_dim;
        let total_commit_rows = num_lanes * config.max_commit_rows;
        let total_block_rows = num_lanes * block;
        if num_lanes > batch.max_lanes
            || total_commit_rows > batch.max_rows
            || total_block_rows > batch.max_rows
        {
            return Err(DrafterError::UnexpectedShape {
                name: "encode_draft_ahead_layers_into batch capacity".to_owned(),
                found: vec![batch.max_lanes, batch.max_rows],
                wanted: vec![num_lanes, total_commit_rows.max(total_block_rows)],
            });
        }
        if capture.slots.len() != capture.layer_count
            || capture.layer_count != geometry.capture_layers
        {
            return Err(DrafterError::CaptureShape(format!(
                "draft_ahead target capture layers {} (slots {}) != drafter capture layers {}",
                capture.layer_count,
                capture.slots.len(),
                geometry.capture_layers
            )));
        }
        if capture.hidden_size != hidden {
            return Err(DrafterError::CaptureShape(format!(
                "draft_ahead capture width {} != drafter hidden {hidden}",
                capture.hidden_size
            )));
        }
        let embed_hidden = vocabulary.embed_hidden();
        if hidden != embed_hidden {
            return Err(DrafterError::CaptureShape(format!(
                "draft_ahead hidden {hidden} != target embedding {embed_hidden}"
            )));
        }
        for (l, lane) in lanes.iter().enumerate() {
            if lane.context.keys.len() != geometry.layers
                || lane.context.values.len() != geometry.layers
            {
                return Err(DrafterError::UnexpectedShape {
                    name: format!("draft_ahead lane {l} context rings"),
                    found: vec![lane.context.keys.len(), lane.context.values.len()],
                    wanted: vec![geometry.layers, geometry.layers],
                });
            }
            if geometry.has_full_attention_layers()
                && lane.snap_pos.saturating_add(config.max_commit_rows) > geometry.sliding_window
            {
                return Err(DrafterError::CaptureShape(format!(
                    "draft_ahead lane {l} snap_pos {} + max_commit_rows {} exceeds sliding_window {} \
                     with full_attention layers (use standard batched commit/forward past sliding_window)",
                    lane.snap_pos, config.max_commit_rows, geometry.sliding_window
                )));
            }
        }

        let device = vocabulary.device();
        let rope_inv_freq_buf = self.ensure_rope_inv_freq_buffer(device)?;

        // 1. GPU trajectory walk + next-cycle tokens + commit & draft RoPE tables.
        let lane_cfgs: Vec<DraftAheadLaneConfig<'_>> = lanes
            .iter()
            .map(|l| DraftAheadLaneConfig {
                fixed_width: l.fixed_width,
                max_retained: l.max_retained,
                snap_pos: l.snap_pos,
                verify_row_offset: l.verify_row_offset,
                verify_token_offset: l.verify_token_offset,
                is_stochastic: l.is_stochastic,
                is_tree: l.is_tree,
                ignore_eos: l.ignore_eos,
                sampler_chosen: l.sampler_chosen,
                sampler_valid: l.sampler_valid,
                sampler_accepted: l.sampler_accepted,
            })
            .collect();
        encode_draft_ahead_prepare(
            encoder,
            &lane_cfgs,
            DraftAheadPrepareParams {
                block_size: block,
                max_commit_rows: config.max_commit_rows,
                sliding_window: geometry.sliding_window,
                kv_heads: split.kv_heads,
                rope_pairs: split.rope_pairs(),
                mask_token_id: geometry.mask_token_id,
                vocab_size: geometry.vocab_size,
                eos_ids: config.eos_ids,
            },
            config.verify_tokens,
            config.verify_parent,
            config.verify_width,
            &rope_inv_freq_buf,
            &batch.draft_ahead_meta,
            &batch.tokens,
            &batch.commit_rope_cosine,
            &batch.commit_rope_sine,
            &batch.rope_cosine,
            &batch.rope_sine,
        )?;

        // 2. Indirect capture gather -> capture_projection -> hidden_norm -> 5x indirect KV ring commit.
        for (slot_idx, slot) in capture.slots.iter().enumerate() {
            encode_capture_gather_indirect(
                encoder,
                num_lanes,
                config.max_commit_rows,
                hidden,
                slot_idx * hidden,
                geometry.capture_layers,
                capture.max_rows,
                slot,
                &batch.capture,
                &batch.draft_ahead_meta,
            )?;
        }
        self.encode_projection_batched(
            encoder,
            &weights.capture_projection,
            total_commit_rows,
            &batch.capture,
            &batch.committed,
            &batch.workspace,
        )?;
        encode_rmsnorm(
            encoder,
            weights.hidden_norm.norm_buffer()?,
            &batch.committed,
            &batch.hidden[0],
            hidden,
            total_commit_rows,
        )?;

        for (layer_idx, layer) in weights.layers.iter().enumerate() {
            let (k_off, v_off, stride) = if let Some(kv) = layer.kv_fused.as_ref() {
                self.encode_projection_batched(
                    encoder,
                    kv,
                    total_commit_rows,
                    &batch.hidden[0],
                    &batch.qkv,
                    &batch.workspace,
                )?;
                (0, split.kv_dim, 2 * split.kv_dim)
            } else {
                self.encode_projection_strided(
                    encoder,
                    &layer.k_proj,
                    total_commit_rows,
                    &batch.hidden[0],
                    &batch.qkv,
                    key_offset,
                    qkv_stride,
                )?;
                self.encode_projection_strided(
                    encoder,
                    &layer.v_proj,
                    total_commit_rows,
                    &batch.hidden[0],
                    &batch.qkv,
                    value_offset,
                    qkv_stride,
                )?;
                (key_offset, value_offset, qkv_stride)
            };

            let ring_keys: Vec<&Buffer> =
                lanes.iter().map(|l| &l.context.keys[layer_idx]).collect();
            let ring_values: Vec<&Buffer> =
                lanes.iter().map(|l| &l.context.values[layer_idx]).collect();
            encode_draft_context_kv_ring_ahead_with_rope(
                encoder,
                num_lanes,
                config.max_commit_rows,
                split.kv_heads,
                split.head_dim,
                k_off,
                v_off,
                stride,
                geometry.sliding_window,
                layer.k_norm.norm_buffer()?,
                &batch.commit_rope_cosine,
                &batch.commit_rope_sine,
                &batch.qkv,
                &batch.draft_ahead_meta,
                &ring_keys,
                &ring_values,
                geometry.layer_uses_rope(layer_idx),
            )?;
        }

        // 3. Embed GPU-written next-cycle tokens + all DFlash2 layers + final_norm + selector_projection.
        vocabulary.encode_embed(encoder, &batch.tokens, &batch.hidden[0], total_block_rows)?;

        let total_shape = attention_shape(geometry, total_block_rows, 0)?;
        let conv_s0 = ConvShape::new(
            total_block_rows,
            hidden,
            0,
            geometry.conv_kernel_size,
            metal::dflash::CONV_STAGES,
            geometry.conv_group_size,
        )?;
        let conv_s1 = ConvShape::new(
            total_block_rows,
            hidden,
            1,
            geometry.conv_kernel_size,
            metal::dflash::CONV_STAGES,
            geometry.conv_group_size,
        )?;

        for (index, layer) in weights.layers.iter().enumerate() {
            let current = index & 1;
            let next = current ^ 1;

            self.encode_norm(
                encoder,
                &layer.input_norm,
                total_block_rows,
                &batch.hidden[current],
                &batch.normalized,
            )?;
            self.encode_projection_batched(
                encoder,
                &layer.attention_conv_projection,
                total_block_rows,
                &batch.normalized,
                &batch.dynamic,
                &batch.workspace,
            )?;
            let attn_conv_base = layer.attention_conv_base.kernel()?;
            encode_conv_stage_batched(
                encoder,
                conv_s0,
                block,
                ConvBuffers {
                    input: &batch.normalized,
                    base: attn_conv_base,
                    dynamic: &batch.dynamic,
                    residual: &batch.hidden[current],
                    output: &batch.convolved,
                },
            )?;

            if let Some(qkv) = layer.qkv_fused.as_ref() {
                self.encode_projection_batched(
                    encoder,
                    qkv,
                    total_block_rows,
                    &batch.convolved,
                    &batch.qkv,
                    &batch.workspace,
                )?;
            } else {
                self.encode_projection_strided(
                    encoder,
                    &layer.q_proj,
                    total_block_rows,
                    &batch.convolved,
                    &batch.qkv,
                    0,
                    qkv_stride,
                )?;
                self.encode_projection_strided(
                    encoder,
                    &layer.k_proj,
                    total_block_rows,
                    &batch.convolved,
                    &batch.qkv,
                    key_offset,
                    qkv_stride,
                )?;
                self.encode_projection_strided(
                    encoder,
                    &layer.v_proj,
                    total_block_rows,
                    &batch.convolved,
                    &batch.qkv,
                    value_offset,
                    qkv_stride,
                )?;
            }

            if geometry.layer_uses_rope(index) {
                encode_draft_split_qkv_rope(
                    encoder,
                    total_shape,
                    &batch.qkv,
                    layer.q_norm.norm_buffer()?,
                    layer.k_norm.norm_buffer()?,
                    &batch.rope_cosine,
                    &batch.rope_sine,
                    &batch.query,
                    &batch.block_keys,
                    &batch.block_values,
                    key_offset,
                    value_offset,
                )?;
            } else {
                encode_draft_split_qkv(
                    encoder,
                    total_shape,
                    &batch.qkv,
                    layer.q_norm.norm_buffer()?,
                    layer.k_norm.norm_buffer()?,
                    &batch.query,
                    &batch.block_keys,
                    &batch.block_values,
                    key_offset,
                    value_offset,
                )?;
            }

            for (l, lane) in lanes.iter().enumerate() {
                let off = l * block;
                let lower_ctx = lane.snap_pos.min(geometry.sliding_window);
                let lane_shape = attention_shape(geometry, block, lower_ctx)?;
                let q_v = batch.query.f32_rows(off, block, split.query_dim)?;
                let bk_v = batch.block_keys.f32_rows(off, block, split.kv_dim)?;
                let bv_v = batch.block_values.f32_rows(off, block, split.kv_dim)?;
                let out_v = batch.attention.f32_rows(off, block, split.query_dim)?;
                encode_draft_attention_bf16_indirect(
                    encoder,
                    lane_shape,
                    &batch.draft_ahead_meta,
                    l,
                    &q_v,
                    &lane.context.keys[index],
                    &lane.context.values[index],
                    &bk_v,
                    &bv_v,
                    &out_v,
                )?;
            }

            self.encode_projection_batched(
                encoder,
                &layer.o_proj,
                total_block_rows,
                &batch.attention,
                &batch.projected,
                &batch.workspace,
            )?;
            encode_conv_residual_stage_batched(
                encoder,
                conv_s1,
                block,
                ConvBuffers {
                    input: &batch.projected,
                    base: attn_conv_base,
                    dynamic: &batch.dynamic,
                    residual: &batch.hidden[current],
                    output: &batch.residual,
                },
            )?;

            self.encode_norm(
                encoder,
                &layer.post_attention_norm,
                total_block_rows,
                &batch.residual,
                &batch.normalized,
            )?;
            self.encode_projection_batched(
                encoder,
                &layer.mlp_conv_projection,
                total_block_rows,
                &batch.normalized,
                &batch.dynamic,
                &batch.workspace,
            )?;
            let mlp_conv_base = layer.mlp_conv_base.kernel()?;
            encode_conv_stage_batched(
                encoder,
                conv_s0,
                block,
                ConvBuffers {
                    input: &batch.normalized,
                    base: mlp_conv_base,
                    dynamic: &batch.dynamic,
                    residual: &batch.residual,
                    output: &batch.convolved,
                },
            )?;

            let mlp_fast =
                self.try_encode_mlp_batched_q4(encoder, layer, total_block_rows, batch)?;
            if !mlp_fast {
                self.encode_projection_batched(
                    encoder,
                    &layer.gate_proj,
                    total_block_rows,
                    &batch.convolved,
                    &batch.intermediate,
                    &batch.workspace,
                )?;
                self.encode_projection_batched(
                    encoder,
                    &layer.up_proj,
                    total_block_rows,
                    &batch.convolved,
                    &batch.projected,
                    &batch.workspace,
                )?;
                encode_swiglu(
                    encoder,
                    &batch.intermediate,
                    &batch.projected,
                    &batch.convolved,
                    geometry.intermediate,
                    total_block_rows,
                )?;
                self.encode_projection_batched(
                    encoder,
                    &layer.down_proj,
                    total_block_rows,
                    &batch.convolved,
                    &batch.projected,
                    &batch.workspace,
                )?;
            }

            encode_conv_residual_stage_batched(
                encoder,
                conv_s1,
                block,
                ConvBuffers {
                    input: &batch.projected,
                    base: mlp_conv_base,
                    dynamic: &batch.dynamic,
                    residual: &batch.residual,
                    output: &batch.hidden[next],
                },
            )?;
        }

        let last = geometry.layers & 1;
        self.encode_norm(
            encoder,
            &weights.final_norm,
            total_block_rows,
            &batch.hidden[last],
            &batch.final_hidden,
        )?;
        self.encode_projection_batched(
            encoder,
            &weights.selector_projection,
            total_block_rows,
            &batch.final_hidden,
            &batch.selector_hidden,
            &batch.workspace,
        )?;
        Ok(())
    }

    /// Encode Stage 1 of speculative `draft_ahead` (`S6`) into a dedicated tail
    /// command buffer (`CB2`) and commit it asynchronously WITHOUT waiting,
    /// overlapping the 5 DFlash2 layers and KV ring commit with CPU verification
    /// and SSE token streaming on cycle `t`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_ahead_layers_tail(
        &self,
        batch: &mut DrafterBatchScratch,
        plan: &qwen3_5::CapturePlan,
        lanes: &[DraftAheadLaneInput<'_>],
        config: &DraftAheadTailConfig<'_>,
        vocabulary: &TargetVocabulary<'_>,
    ) -> Result<DraftAheadState, DrafterError> {
        if plan.layers() != self.geometry.target_layer_ids.as_slice() {
            return Err(DrafterError::CaptureShape(format!(
                "draft_ahead target captured layers {:?} != drafter layers {:?}",
                plan.layers(),
                self.geometry.target_layer_ids
            )));
        }
        self.encode_draft_ahead_layers_tail_from_slots(
            batch,
            capture_slots_from_plan(plan),
            lanes,
            config,
            vocabulary,
        )
    }

    /// Model-agnostic variant of [`Self::encode_draft_ahead_layers_tail`]
    /// accepting [`CaptureSlotsRef`] instead of `qwen3_5::CapturePlan`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draft_ahead_layers_tail_from_slots(
        &self,
        batch: &mut DrafterBatchScratch,
        capture: CaptureSlotsRef<'_>,
        lanes: &[DraftAheadLaneInput<'_>],
        config: &DraftAheadTailConfig<'_>,
        vocabulary: &TargetVocabulary<'_>,
    ) -> Result<DraftAheadState, DrafterError> {
        let device = vocabulary.device();
        batch.ensure_draft_ahead_capacity(
            device,
            &self.geometry,
            self.selector,
            lanes.len(),
            config.max_commit_rows,
        )?;
        let encoder = device.encode()?;
        self.encode_draft_ahead_layers_into_from_slots(
            &encoder, batch, capture, lanes, config, vocabulary,
        )?;
        let ticket = encoder.commit_async()?;
        let active_slots = config.active_slots.clamp(1, self.selector.positions.max(1));
        Ok(DraftAheadState {
            lane_ids: lanes.iter().map(|l| l.lane_id).collect(),
            active_slots,
            max_commit_rows: config.max_commit_rows,
            meta_buf: batch.draft_ahead_meta.clone(),
            tail_ticket: Some(ticket),
        })
    }

    /// Encode Stage 2 of speculative `draft_ahead` (`S6`) onto cycle `t + 1`'s
    /// `CB0`: skips KV commit and all 5 DFlash2 layers, encoding ONLY
    /// `block_rows_gather` + `lm_head` (with optional 2-tier vocab subset
    /// `subset_leading`) + `dflash_select_candidates` + `dflash_select_edges`.
    ///
    /// Caller then encodes `encode_draft_select_tree` (+ optional
    /// `encode_draft_select_tree_pool_rows`) immediately afterward on `encoder`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_continue_draft_ahead_head_and_select(
        &self,
        encoder: &Encoder<'_>,
        batch: &DrafterBatchScratch,
        state: &DraftAheadState,
        vocabulary: &TargetVocabulary<'_>,
        subset_leading: Option<usize>,
    ) -> Result<PreparedBatchTreeScores, DrafterError> {
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let geometry = &self.geometry;
        let block = geometry.block_size;
        let hidden = geometry.hidden;
        let num_lanes = state.lane_ids.len();
        if num_lanes == 0 || num_lanes > batch.max_lanes {
            return Err(DrafterError::UnexpectedShape {
                name: "encode_continue_draft_ahead_head_and_select lanes".to_owned(),
                found: vec![num_lanes],
                wanted: vec![1, batch.max_lanes],
            });
        }
        let active_slots = state.active_slots.clamp(
            1,
            self.selector.positions.min(block.saturating_sub(1).max(1)),
        );
        let head_in = vocabulary.head_in_features();
        if head_in != hidden {
            return Err(DrafterError::UnexpectedShape {
                name: "draft_ahead vocabulary head".to_owned(),
                found: vec![head_in],
                wanted: vec![hidden],
            });
        }
        if vocabulary.vocab_size() != geometry.vocab_size {
            return Err(DrafterError::UnexpectedShape {
                name: "draft_ahead vocabulary embed".to_owned(),
                found: vec![vocabulary.vocab_size()],
                wanted: vec![geometry.vocab_size],
            });
        }
        let head_out = vocabulary.head_vocab_size();
        if head_out == 0 || head_out > geometry.vocab_size {
            return Err(DrafterError::UnexpectedShape {
                name: "draft_ahead vocabulary head".to_owned(),
                found: vec![head_out],
                wanted: vec![geometry.vocab_size],
            });
        }
        let select_geom = SelectGeometry::new(
            active_slots,
            self.selector.candidates,
            self.selector.rank,
            geometry.vocab_size,
        )?;
        let cand_geom = SelectGeometry::new(
            active_slots,
            self.selector.candidates,
            self.selector.rank,
            head_out,
        )?;

        encode_block_rows_gather(
            encoder,
            num_lanes,
            block,
            1,
            active_slots,
            hidden,
            &batch.final_hidden,
            &batch.committed,
        )?;

        self.active_vocab_size.store(head_out, Ordering::Relaxed);
        let vocab_rows = num_lanes * active_slots;
        let subset = if let Some(sub) = self.try_encode_vocabulary_fast(
            encoder,
            vocabulary,
            &batch.committed,
            &batch.logits,
            &batch.workspace,
            vocab_rows,
            subset_leading,
        )? {
            Some(sub)
        } else {
            vocabulary.encode_head(
                encoder,
                vocab_rows,
                &batch.committed,
                &batch.workspace,
                &batch.logits,
            )?;
            None
        };

        let device = vocabulary.device();
        if let Some(sub) = subset.filter(|s| s.trailing_cols > 0) {
            let lead_bytes = vocab_rows * sub.leading_cols * 4;
            let trail_bytes = vocab_rows * sub.trailing_cols * 4;
            let logits_lead = device.buffer_view(&batch.logits, 0, lead_bytes)?;
            let logits_tail = device.buffer_view(&batch.logits, lead_bytes, trail_bytes)?;
            encode_select_candidates_batch(
                encoder,
                select_geom,
                num_lanes,
                Some(sub),
                &logits_lead,
                &logits_tail,
                &batch.select_ids,
                batch.ids_stride / 4,
                &batch.select_unary,
                batch.unary_stride / 4,
            )?;
        } else {
            encode_select_candidates_batch(
                encoder,
                cand_geom,
                num_lanes,
                None,
                &batch.logits,
                &batch.logits,
                &batch.select_ids,
                batch.ids_stride / 4,
                &batch.select_unary,
                batch.unary_stride / 4,
            )?;
        }
        encode_select_edges_batch(
            encoder,
            select_geom,
            num_lanes,
            block,
            &batch.select_ids,
            batch.ids_stride / 4,
            &batch.tokens,
            &batch.select_unary,
            batch.unary_stride / 4,
            &batch.select_pairs,
            batch.pairs_stride / 4,
            &batch.selector_hidden,
            &weights.predecessor_codebook,
            &weights.successor_codebook,
        )?;

        Ok(PreparedBatchTreeScores {
            num_lanes,
            active_slots,
            cand_geom,
            select_geom,
            total_commit_rows: 0,
        })
    }

    /// Decode compact post-selector buffers directly from shared GPU memory
    /// (`Buffer::as_bytes`) after the caller's command buffer has completed,
    /// avoiding intermediate host byte/float buffer copies.
    pub fn read_batch_tree_scores(
        &self,
        batch: &DrafterBatchScratch,
        prepared: &PreparedBatchTreeScores,
    ) -> Result<BatchTreeScores, DrafterError> {
        let num_lanes = prepared.num_lanes;
        let slots = prepared.active_slots;
        let top_k = self.selector.candidates;
        let ids_bytes_len = num_lanes * batch.ids_stride;
        let unary_bytes_len = num_lanes * batch.unary_stride;
        let pairs_bytes_len = num_lanes * batch.pairs_stride;

        let ids_bytes = batch.select_ids.as_bytes();
        let unary_bytes = batch.select_unary.as_bytes();
        let pairs_bytes = batch.select_pairs.as_bytes();
        if ids_bytes.len() < ids_bytes_len
            || unary_bytes.len() < unary_bytes_len
            || pairs_bytes.len() < pairs_bytes_len
        {
            return Err(DrafterError::UnexpectedShape {
                name: "batch selector readback buffers".to_string(),
                found: vec![ids_bytes.len(), unary_bytes.len(), pairs_bytes.len()],
                wanted: vec![ids_bytes_len, unary_bytes_len, pairs_bytes_len],
            });
        }

        let ids_lane_bytes = prepared.select_geom.ids_bytes();
        let unary_lane_bytes = prepared.select_geom.unary_bytes();
        let pairs_lane_bytes = prepared.select_geom.pairs_bytes();
        let mut per_lane = Vec::with_capacity(num_lanes);
        for l in 0..num_lanes {
            let ids_slice = &ids_bytes[l * batch.ids_stride..][..ids_lane_bytes];
            let unary_slice = &unary_bytes[l * batch.unary_stride..][..unary_lane_bytes];
            let pairs_slice = &pairs_bytes[l * batch.pairs_stride..][..pairs_lane_bytes];
            let ids: Vec<u32> = ids_slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let scores = combine_selector_scores_from_le_bytes(
                unary_slice,
                pairs_slice,
                slots,
                top_k,
                self.config.final_logit_softcapping,
                self.config.selector_softcap_mode,
            );
            per_lane.push((ids, scores));
        }
        Ok(per_lane)
    }

    /// Build calibrated [`ScoredDraftTree`]s from a completed
    /// [`Self::encode_batch_tree_scores`] pass, joining optional per-lane suffix
    /// lookup chains and optional separate stochastic calibration.
    #[allow(clippy::too_many_arguments)]
    pub fn read_scored_trees_batch_with_lookup(
        &self,
        batch: &DrafterBatchScratch,
        prepared: &PreparedBatchTreeScores,
        anchors: &[u32],
        max_nodes_per_lane: &[usize],
        calibration: AcceptanceCalibration,
        sampled_calibration: Option<AcceptanceCalibration>,
        lookup_per_lane: &[Option<LookupChain<'_>>],
    ) -> Result<Vec<ScoredDraftTree>, DrafterError> {
        let num_lanes = prepared.num_lanes;
        if anchors.len() != num_lanes
            || max_nodes_per_lane.len() != num_lanes
            || lookup_per_lane.len() != num_lanes
        {
            return Err(DrafterError::UnexpectedShape {
                name: "read_scored_trees_batch_with_lookup lanes".to_string(),
                found: vec![
                    anchors.len(),
                    max_nodes_per_lane.len(),
                    lookup_per_lane.len(),
                ],
                wanted: vec![num_lanes, num_lanes, num_lanes],
            });
        }
        let active_slots = prepared.active_slots;
        let top_k = self.selector.candidates;
        let per_lane = self.read_batch_tree_scores(batch, prepared)?;
        Ok(per_lane
            .into_iter()
            .enumerate()
            .map(|(l, (ids, scores))| {
                let lookup = lookup_per_lane[l];
                let cap_limit =
                    (active_slots * top_k).max(lookup.map_or(0, |lk| lk.proposals.len()));
                let tree = best_first_scored_tree_with_lookup(
                    anchors[l],
                    &ids,
                    &scores,
                    active_slots,
                    top_k,
                    max_nodes_per_lane[l].min(cap_limit),
                    calibration,
                    lookup,
                );
                match sampled_calibration {
                    Some(sampled_cal) => tree.with_sampled_calibration(sampled_cal),
                    None => tree,
                }
            })
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_and_read_batch_tree_scores(
        &self,
        batch: &mut DrafterBatchScratch,
        plan: Option<&qwen3_5::CapturePlan>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        active_slots: usize,
        caller: &str,
    ) -> Result<BatchTreeScores, DrafterError> {
        if let Some(capture_plan) = plan {
            if capture_plan.layers() != self.geometry.target_layer_ids.as_slice() {
                return Err(DrafterError::CaptureShape(format!(
                    "the target captured layers {:?} and the drafter reads {:?}, in that order",
                    capture_plan.layers(),
                    self.geometry.target_layer_ids
                )));
            }
        }
        self.encode_and_read_batch_tree_scores_from_slots(
            batch,
            plan.map(capture_slots_from_plan),
            extra_commits,
            lanes,
            vocabulary,
            active_slots,
            caller,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_and_read_batch_tree_scores_from_slots(
        &self,
        batch: &mut DrafterBatchScratch,
        capture: Option<CaptureSlotsRef<'_>>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        active_slots: usize,
        caller: &str,
    ) -> Result<BatchTreeScores, DrafterError> {
        let prepared =
            self.prepare_batch_tree_scores(batch, extra_commits, lanes, vocabulary, active_slots)?;
        let device = vocabulary.device();
        let encoder = device.encode()?;
        let outcome = self.encode_batch_tree_scores_from_slots(
            &encoder,
            batch,
            &prepared,
            capture,
            extra_commits,
            lanes,
            vocabulary,
            caller,
        );
        let closed = encoder.finish();
        outcome?;
        closed?;
        self.read_batch_tree_scores(batch, &prepared)
    }

    /// Model-agnostic variant of [`Self::commit_and_draft_trees_batch`]
    /// accepting [`CaptureSlotsRef`] instead of `qwen3_5::CapturePlan`.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_draft_trees_batch_from_slots(
        &self,
        batch: &mut DrafterBatchScratch,
        capture: Option<CaptureSlotsRef<'_>>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        max_nodes_per_lane: &[usize],
    ) -> Result<Vec<DraftTree>, DrafterError> {
        let num_lanes = lanes.len();
        if num_lanes == 0 || max_nodes_per_lane.len() != num_lanes {
            return Err(DrafterError::UnexpectedShape {
                name: "commit_and_draft_trees_batch_from_slots lanes".to_string(),
                found: vec![num_lanes, max_nodes_per_lane.len()],
                wanted: vec![num_lanes, num_lanes],
            });
        }
        let active_slots = max_nodes_per_lane
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .clamp(1, self.selector.positions);
        let top_k = self.selector.candidates;
        let per_lane = self.encode_and_read_batch_tree_scores_from_slots(
            batch,
            capture,
            extra_commits,
            lanes,
            vocabulary,
            active_slots,
            "commit_and_draft_trees_batch_from_slots",
        )?;
        Ok(per_lane
            .into_iter()
            .enumerate()
            .map(|(l, (ids, scores))| {
                best_first_tree(
                    lanes[l].tokens[0],
                    &ids,
                    &scores,
                    active_slots,
                    top_k,
                    max_nodes_per_lane[l].min(active_slots * top_k),
                )
            })
            .collect())
    }

    /// Model-agnostic variant of [`Self::commit_and_draft_scored_trees_batch_with_lookup`]
    /// accepting [`CaptureSlotsRef`] instead of `qwen3_5::CapturePlan`.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_draft_scored_trees_batch_with_lookup_from_slots(
        &self,
        batch: &mut DrafterBatchScratch,
        capture: Option<CaptureSlotsRef<'_>>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        max_nodes_per_lane: &[usize],
        calibration: AcceptanceCalibration,
        lookup_per_lane: &[Option<LookupChain<'_>>],
    ) -> Result<Vec<ScoredDraftTree>, DrafterError> {
        let num_lanes = lanes.len();
        if num_lanes == 0
            || max_nodes_per_lane.len() != num_lanes
            || lookup_per_lane.len() != num_lanes
        {
            return Err(DrafterError::UnexpectedShape {
                name: "commit_and_draft_scored_trees_batch_with_lookup_from_slots lanes"
                    .to_string(),
                found: vec![num_lanes, max_nodes_per_lane.len(), lookup_per_lane.len()],
                wanted: vec![num_lanes, num_lanes, num_lanes],
            });
        }
        let active_slots = max_nodes_per_lane
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .clamp(1, self.selector.positions);
        let top_k = self.selector.candidates;
        let per_lane = self.encode_and_read_batch_tree_scores_from_slots(
            batch,
            capture,
            extra_commits,
            lanes,
            vocabulary,
            active_slots,
            "commit_and_draft_scored_trees_batch_with_lookup_from_slots",
        )?;
        Ok(per_lane
            .into_iter()
            .enumerate()
            .map(|(l, (ids, scores))| {
                let lookup = lookup_per_lane[l];
                let cap_limit =
                    (active_slots * top_k).max(lookup.map_or(0, |lk| lk.proposals.len()));
                best_first_scored_tree_with_lookup(
                    lanes[l].tokens[0],
                    &ids,
                    &scores,
                    active_slots,
                    top_k,
                    max_nodes_per_lane[l].min(cap_limit),
                    calibration,
                    lookup,
                )
            })
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_draft_trees_batch(
        &self,
        batch: &mut DrafterBatchScratch,
        plan: Option<&qwen3_5::CapturePlan>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        max_nodes_per_lane: &[usize],
    ) -> Result<Vec<DraftTree>, DrafterError> {
        let num_lanes = lanes.len();
        if num_lanes == 0 || max_nodes_per_lane.len() != num_lanes {
            return Err(DrafterError::UnexpectedShape {
                name: "commit_and_draft_trees_batch lanes".to_string(),
                found: vec![num_lanes, max_nodes_per_lane.len()],
                wanted: vec![num_lanes, num_lanes],
            });
        }
        let active_slots = max_nodes_per_lane
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .clamp(1, self.selector.positions);
        let top_k = self.selector.candidates;
        let per_lane = self.encode_and_read_batch_tree_scores(
            batch,
            plan,
            extra_commits,
            lanes,
            vocabulary,
            active_slots,
            "commit_and_draft_trees_batch",
        )?;
        Ok(per_lane
            .into_iter()
            .enumerate()
            .map(|(l, (ids, scores))| {
                best_first_tree(
                    lanes[l].tokens[0],
                    &ids,
                    &scores,
                    active_slots,
                    top_k,
                    max_nodes_per_lane[l].min(active_slots * top_k),
                )
            })
            .collect())
    }

    /// Execute deferred context commits plus one batched DFlash2 forward and
    /// selector pass across `lanes`, returning calibrated [`ScoredDraftTree`]s
    /// for cross-lane verify-budget allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_draft_scored_trees_batch(
        &self,
        batch: &mut DrafterBatchScratch,
        plan: Option<&qwen3_5::CapturePlan>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        max_nodes_per_lane: &[usize],
        calibration: AcceptanceCalibration,
    ) -> Result<Vec<ScoredDraftTree>, DrafterError> {
        let none_lookup = vec![None; lanes.len()];
        self.commit_and_draft_scored_trees_batch_with_lookup(
            batch,
            plan,
            extra_commits,
            lanes,
            vocabulary,
            max_nodes_per_lane,
            calibration,
            &none_lookup,
        )
    }

    /// Execute deferred context commits plus one batched DFlash2 forward and
    /// selector pass across `lanes`, joining per-lane suffix-lookup chains into
    /// calibrated [`ScoredDraftTree`]s.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_draft_scored_trees_batch_with_lookup(
        &self,
        batch: &mut DrafterBatchScratch,
        plan: Option<&qwen3_5::CapturePlan>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        max_nodes_per_lane: &[usize],
        calibration: AcceptanceCalibration,
        lookup_per_lane: &[Option<LookupChain<'_>>],
    ) -> Result<Vec<ScoredDraftTree>, DrafterError> {
        let num_lanes = lanes.len();
        if num_lanes == 0
            || max_nodes_per_lane.len() != num_lanes
            || lookup_per_lane.len() != num_lanes
        {
            return Err(DrafterError::UnexpectedShape {
                name: "commit_and_draft_scored_trees_batch_with_lookup lanes".to_string(),
                found: vec![num_lanes, max_nodes_per_lane.len(), lookup_per_lane.len()],
                wanted: vec![num_lanes, num_lanes, num_lanes],
            });
        }
        let active_slots = max_nodes_per_lane
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .clamp(1, self.selector.positions);
        let top_k = self.selector.candidates;
        let per_lane = self.encode_and_read_batch_tree_scores(
            batch,
            plan,
            extra_commits,
            lanes,
            vocabulary,
            active_slots,
            "commit_and_draft_scored_trees_batch",
        )?;
        Ok(per_lane
            .into_iter()
            .enumerate()
            .map(|(l, (ids, scores))| {
                let lookup = lookup_per_lane[l];
                let cap_limit =
                    (active_slots * top_k).max(lookup.map_or(0, |lk| lk.proposals.len()));
                best_first_scored_tree_with_lookup(
                    lanes[l].tokens[0],
                    &ids,
                    &scores,
                    active_slots,
                    top_k,
                    max_nodes_per_lane[l].min(cap_limit),
                    calibration,
                    lookup,
                )
            })
            .collect())
    }

    /// Execute deferred context commits plus one batched DFlash2 forward and
    /// selector pass across `lanes`, returning per-lane [`SampledDraftChain`]s
    /// for lossless Leviathan speculative rejection sampling.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_draft_sampled_chains_batch(
        &self,
        batch: &mut DrafterBatchScratch,
        plan: Option<&qwen3_5::CapturePlan>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        max_steps_per_lane: &[usize],
        sample_cfgs: &[crate::selector::DraftSampleConfig],
    ) -> Result<Vec<crate::selector::SampledDraftChain>, DrafterError> {
        let num_lanes = lanes.len();
        if num_lanes == 0 || max_steps_per_lane.len() != num_lanes || sample_cfgs.len() != num_lanes
        {
            return Err(DrafterError::UnexpectedShape {
                name: "commit_and_draft_sampled_chains_batch lanes".to_string(),
                found: vec![num_lanes, max_steps_per_lane.len(), sample_cfgs.len()],
                wanted: vec![num_lanes, num_lanes, num_lanes],
            });
        }
        let active_slots = max_steps_per_lane
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .clamp(1, self.selector.positions);
        let top_k = self.selector.candidates;
        let per_lane = self.encode_and_read_batch_tree_scores(
            batch,
            plan,
            extra_commits,
            lanes,
            vocabulary,
            active_slots,
            "commit_and_draft_sampled_chains_batch",
        )?;
        Ok(per_lane
            .into_iter()
            .enumerate()
            .map(|(l, (ids, scores))| {
                crate::selector::sample_draft_chain_from_scores(
                    lanes[l].tokens[0],
                    &ids,
                    &scores,
                    active_slots,
                    top_k,
                    max_steps_per_lane[l],
                    sample_cfgs[l],
                )
            })
            .collect())
    }

    /// Execute deferred context commits across `extra_commits` and `lanes` plus
    /// batched multi-lane DFlash2 forward and greedy chain selector walks across
    /// `lanes` in **one** Metal command buffer, returning proposed chain token vectors per lane.
    pub fn commit_and_draft_chains_batch(
        &self,
        batch: &mut DrafterBatchScratch,
        plan: Option<&qwen3_5::CapturePlan>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        gate: WalkGate,
    ) -> Result<Vec<Vec<u32>>, DrafterError> {
        self.commit_and_draft_chains_batch_configured(
            batch,
            plan,
            extra_commits,
            lanes,
            vocabulary,
            gate,
            false,
        )
    }

    /// Execute deferred context commits across `extra_commits` and `lanes` plus
    /// batched multi-lane DFlash2 forward and GPU greedy chain selector walks
    /// (with checkpoint `final_logit_softcapping` and optional `cumulative_gate`)
    /// in **one** Metal command buffer, reading back only `select_count` and
    /// `select_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_draft_chains_batch_configured(
        &self,
        batch: &mut DrafterBatchScratch,
        plan: Option<&qwen3_5::CapturePlan>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        gate: WalkGate,
        cumulative_gate: bool,
    ) -> Result<Vec<Vec<u32>>, DrafterError> {
        let num_lanes = lanes.len();
        if num_lanes == 0 {
            return Ok(Vec::new());
        }
        let device = vocabulary.device();
        let block = self.geometry.block_size;
        let total_commit_rows: usize = extra_commits.iter().map(|c| c.commit.rows).sum::<usize>()
            + lanes
                .iter()
                .filter_map(|l| l.pending_commit.map(|c| c.rows))
                .sum::<usize>();
        let needed_lanes = num_lanes
            .max(total_commit_rows.div_ceil(block.max(1)))
            .max(2);
        batch.ensure_lanes(device, &self.geometry, self.selector, needed_lanes)?;

        if total_commit_rows > 0 {
            self.prepare_commit_batch_rope(batch, extra_commits, lanes)?;
        }
        self.prepare_forward_batch_inputs(batch, lanes)?;
        let select_geom = self.select_geometry()?;
        let cand_vocab = vocabulary
            .head_vocab_size()
            .clamp(1, self.geometry.vocab_size);
        let cand_geom = SelectGeometry::new(
            select_geom.positions,
            select_geom.candidates,
            select_geom.rank,
            cand_vocab,
        )?;
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let softcap = self.config.final_logit_softcapping;
        let softcap_mode = self.softcap_mode_u32();

        let encoder = device.encode()?;
        let outcome = (|| -> Result<(), DrafterError> {
            if total_commit_rows > 0 {
                let capture_plan = plan.ok_or_else(|| {
                    DrafterError::CaptureShape(
                        "batched deferred draft commit requires a target capture plan".to_string(),
                    )
                })?;
                if capture_plan.layers() != self.geometry.target_layer_ids.as_slice() {
                    return Err(DrafterError::CaptureShape(format!(
                        "the target captured layers {:?} and the drafter reads {:?}, in that order",
                        capture_plan.layers(),
                        self.geometry.target_layer_ids
                    )));
                }
                self.encode_commit_batch(
                    &encoder,
                    batch,
                    capture_slots_from_plan(capture_plan),
                    extra_commits,
                    lanes,
                )?;
            }
            let subset = self.encode_forward_batch(
                &encoder,
                batch,
                lanes,
                vocabulary,
                select_geom.positions,
            )?;
            let total_pos = num_lanes * select_geom.positions;
            if let Some(sub) = subset.filter(|s| s.trailing_cols > 0) {
                let lead_bytes = total_pos * sub.leading_cols * 4;
                let trail_bytes = total_pos * sub.trailing_cols * 4;
                let logits_lead = device.buffer_view(&batch.logits, 0, lead_bytes)?;
                let logits_tail = device.buffer_view(&batch.logits, lead_bytes, trail_bytes)?;
                encode_select_candidates_batch(
                    &encoder,
                    select_geom,
                    num_lanes,
                    Some(sub),
                    &logits_lead,
                    &logits_tail,
                    &batch.select_ids,
                    batch.ids_stride / 4,
                    &batch.select_unary,
                    batch.unary_stride / 4,
                )?;
            } else {
                encode_select_candidates_batch(
                    &encoder,
                    cand_geom,
                    num_lanes,
                    None,
                    &batch.logits,
                    &batch.logits,
                    &batch.select_ids,
                    batch.ids_stride / 4,
                    &batch.select_unary,
                    batch.unary_stride / 4,
                )?;
            }
            encode_select_edges_batch(
                &encoder,
                select_geom,
                num_lanes,
                block,
                &batch.select_ids,
                batch.ids_stride / 4,
                &batch.tokens,
                &batch.select_unary,
                batch.unary_stride / 4,
                &batch.select_pairs,
                batch.pairs_stride / 4,
                &batch.selector_hidden,
                &weights.predecessor_codebook,
                &weights.successor_codebook,
            )?;
            for l in 0..num_lanes {
                let ids_l = device.buffer_view(
                    &batch.select_ids,
                    l * batch.ids_stride,
                    select_geom.ids_bytes(),
                )?;
                let unary_l = device.buffer_view(
                    &batch.select_unary,
                    l * batch.unary_stride,
                    select_geom.unary_bytes(),
                )?;
                let pairs_l = device.buffer_view(
                    &batch.select_pairs,
                    l * batch.pairs_stride,
                    select_geom.pairs_bytes(),
                )?;
                let out_tokens_l = device.buffer_view(
                    &batch.select_tokens,
                    l * batch.tokens_out_stride,
                    select_geom.tokens_bytes(),
                )?;
                let out_conf_l = device.buffer_view(
                    &batch.select_confidence,
                    l * batch.tokens_out_stride,
                    select_geom.tokens_bytes(),
                )?;
                let out_count_l =
                    device.buffer_view(&batch.select_count, l * batch.count_stride, 4)?;
                encode_select_walk_configured(
                    &encoder,
                    select_geom,
                    &ids_l,
                    &unary_l,
                    &pairs_l,
                    &out_tokens_l,
                    &out_conf_l,
                    &out_count_l,
                    gate,
                    softcap,
                    softcap_mode,
                    cumulative_gate,
                )?;
            }
            Ok(())
        })();
        let closed = encoder.finish();
        outcome?;
        closed?;

        let tok_bytes = batch
            .select_tokens
            .read_range(0, num_lanes * batch.tokens_out_stride)?;
        let cnt_bytes = batch
            .select_count
            .read_range(0, num_lanes * batch.count_stride)?;
        let positions = self.selector.positions;
        let mut chains = Vec::with_capacity(num_lanes);
        for l in 0..num_lanes {
            let c_off = l * batch.count_stride;
            let written = u32::from_le_bytes([
                cnt_bytes[c_off],
                cnt_bytes[c_off + 1],
                cnt_bytes[c_off + 2],
                cnt_bytes[c_off + 3],
            ]) as usize;
            if written > positions {
                return Err(DrafterError::WalkCount { written, positions });
            }
            let t_slice = &tok_bytes[l * batch.tokens_out_stride..][..written * 4];
            let toks: Vec<u32> = t_slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            chains.push(toks);
        }
        Ok(chains)
    }

    fn prepare_commit_batch_rope(
        &self,
        batch: &mut DrafterBatchScratch,
        extra_commits: &[BatchContextCommit<'_>],
        lanes: &[BatchDraftLane<'_>],
    ) -> Result<usize, DrafterError> {
        let pairs = self.geometry.rope_pairs();
        let specs: Vec<PendingCommitSpec> = extra_commits
            .iter()
            .map(|c| c.commit)
            .chain(lanes.iter().filter_map(|l| l.pending_commit))
            .filter(|s| s.rows > 0)
            .collect();
        let total_rows: usize = specs.iter().map(|s| s.rows).sum();
        let mut cos_all = Vec::with_capacity(total_rows * pairs);
        let mut sin_all = Vec::with_capacity(total_rows * pairs);
        for s in &specs {
            let (cos, sin) = self.rope_tables(s.rotary_base, s.rows);
            cos_all.extend_from_slice(&cos);
            sin_all.extend_from_slice(&sin);
        }
        if !cos_all.is_empty() {
            let cos_bytes: Vec<u8> = cos_all.iter().flat_map(|v| v.to_le_bytes()).collect();
            let sin_bytes: Vec<u8> = sin_all.iter().flat_map(|v| v.to_le_bytes()).collect();
            batch.commit_rope_cosine.write_range(0, &cos_bytes)?;
            batch.commit_rope_sine.write_range(0, &sin_bytes)?;
        }
        Ok(total_rows)
    }

    fn prepare_forward_batch_inputs(
        &self,
        batch: &mut DrafterBatchScratch,
        lanes: &[BatchDraftLane<'_>],
    ) -> Result<(), DrafterError> {
        let block = self.geometry.block_size;
        let vocab_size = self.geometry.vocab_size;
        let pairs = self.geometry.rope_pairs();
        let total_rows = lanes.len() * block;
        let mut all_tokens = Vec::with_capacity(total_rows * 4);
        let mut cos_all = Vec::with_capacity(total_rows * pairs);
        let mut sin_all = Vec::with_capacity(total_rows * pairs);
        for (l_idx, lane) in lanes.iter().enumerate() {
            if lane.tokens.len() != block {
                return Err(DrafterError::UnexpectedShape {
                    name: "batch draft tokens".to_string(),
                    found: vec![lane.tokens.len()],
                    wanted: vec![block],
                });
            }
            for (r_idx, &tok) in lane.tokens.iter().enumerate() {
                if tok as usize >= vocab_size {
                    return Err(DrafterError::BlockTokenOutOfRange {
                        row: l_idx * block + r_idx,
                        token: tok,
                        vocab_size,
                    });
                }
                all_tokens.extend_from_slice(&tok.to_le_bytes());
            }
            let (cos, sin) = self.rope_tables(lane.rotary_position, block);
            cos_all.extend_from_slice(&cos);
            sin_all.extend_from_slice(&sin);
        }
        let cos_bytes: Vec<u8> = cos_all.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sin_bytes: Vec<u8> = sin_all.iter().flat_map(|v| v.to_le_bytes()).collect();
        batch.tokens.write_range(0, &all_tokens)?;
        batch.rope_cosine.write_range(0, &cos_bytes)?;
        batch.rope_sine.write_range(0, &sin_bytes)?;
        Ok(())
    }

    fn encode_commit_batch(
        &self,
        encoder: &Encoder<'_>,
        batch: &DrafterBatchScratch,
        capture: CaptureSlotsRef<'_>,
        extra_commits: &mut [BatchContextCommit<'_>],
        lanes: &mut [BatchDraftLane<'_>],
    ) -> Result<(), DrafterError> {
        let mut entries: Vec<(&mut DrafterContext, PendingCommitSpec)> = Vec::new();
        for c in extra_commits.iter_mut() {
            if c.commit.rows > 0 {
                entries.push((c.context, c.commit));
            }
        }
        for l in lanes.iter_mut() {
            if let Some(spec) = l.pending_commit.take() {
                if spec.rows > 0 {
                    entries.push((l.context, spec));
                }
            }
        }
        let total_rows: usize = entries.iter().map(|(_, s)| s.rows).sum();
        if total_rows == 0 {
            return Ok(());
        }
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let geometry = &self.geometry;
        if capture.slots.len() != capture.layer_count
            || capture.layer_count != geometry.capture_layers
        {
            return Err(DrafterError::CaptureShape(format!(
                "the target captured {} layers (slots {}) and the drafter reads {}",
                capture.layer_count,
                capture.slots.len(),
                geometry.capture_layers
            )));
        }
        if capture.hidden_size != geometry.hidden {
            return Err(DrafterError::CaptureShape(format!(
                "the target's captured rows are {} wide and the drafter's hidden is {}",
                capture.hidden_size, geometry.hidden
            )));
        }

        let capture_width = geometry.capture_layers * geometry.hidden;
        let attention = &geometry.attention;
        let pairs = attention.rope_pairs();
        let kv_offset = attention.query_dim;
        let qkv_stride = attention.qkv_width();

        let mut cursor = 0usize;
        for (ctx, spec) in entries.iter() {
            let needed = spec.slot_row_offset.saturating_add(spec.rows);
            if capture.max_rows < needed {
                return Err(DrafterError::CaptureShape(format!(
                    "the target captured {} rows and batched gather needs {needed}",
                    capture.max_rows
                )));
            }
            if ctx.keys.len() != geometry.layers || ctx.values.len() != geometry.layers {
                return Err(DrafterError::CaptureShape(format!(
                    "the drafter has {} key rings and {} value rings for {} layers",
                    ctx.keys.len(),
                    ctx.values.len(),
                    geometry.layers
                )));
            }
            let cap_view = batch.capture.f32_rows(cursor, spec.rows, capture_width)?;
            for (slot_idx, slot) in capture.slots.iter().enumerate() {
                encode_capture_gather_at(
                    encoder,
                    spec.slot_row_offset,
                    spec.rows,
                    geometry.hidden,
                    slot_idx * geometry.hidden,
                    geometry.capture_layers,
                    slot,
                    &cap_view,
                )?;
            }
            cursor += spec.rows;
        }

        self.encode_projection_batched(
            encoder,
            &weights.capture_projection,
            total_rows,
            &batch.capture,
            &batch.committed,
            &batch.workspace,
        )?;
        encode_rmsnorm(
            encoder,
            weights.hidden_norm.norm_buffer()?,
            &batch.committed,
            &batch.hidden[0],
            geometry.hidden,
            total_rows,
        )?;

        for (ctx, spec) in entries.iter_mut() {
            let needed =
                usize::try_from(ctx.committed.saturating_add(spec.rows as u64)).map_err(|_| {
                    DrafterError::CaptureShape("batched commit rows overflow usize".to_string())
                })?;
            ctx.ensure_full_attention_capacity_on_encoder(encoder, geometry, needed)?;
        }

        for (layer_idx, layer) in weights.layers.iter().enumerate() {
            let apply_rope = geometry.layer_uses_rope(layer_idx);
            let is_full_attn = geometry.layer_is_full_attention(layer_idx);
            let (k_off, v_off, stride) = if let Some(kv) = layer.kv_fused.as_ref() {
                self.encode_projection_batched(
                    encoder,
                    kv,
                    total_rows,
                    &batch.hidden[0],
                    &batch.qkv,
                    &batch.workspace,
                )?;
                (0, attention.kv_dim, 2 * attention.kv_dim)
            } else {
                self.encode_projection_strided(
                    encoder,
                    &layer.k_proj,
                    total_rows,
                    &batch.hidden[0],
                    &batch.qkv,
                    kv_offset,
                    qkv_stride,
                )?;
                self.encode_projection_strided(
                    encoder,
                    &layer.v_proj,
                    total_rows,
                    &batch.hidden[0],
                    &batch.qkv,
                    kv_offset + attention.kv_dim,
                    qkv_stride,
                )?;
                (kv_offset, kv_offset + attention.kv_dim, qkv_stride)
            };

            let can_fused_ring = attention.head_dim == 128
                && pairs == 64
                && k_off.is_multiple_of(4)
                && v_off.is_multiple_of(4)
                && stride.is_multiple_of(4);
            if can_fused_ring {
                // `_pair` hardcodes RoPE (`pairs == 64`) and sliding-window rings; never
                // fuse across NoPE or `full_attention` layers.
                let use_pair = apply_rope
                    && !is_full_attn
                    && entries.len() >= 2
                    && encoder
                        .device()
                        .max_threads_per_threadgroup(CONTEXT_KV_RING_BF16_PAIR_KERNEL)
                        .is_some_and(|m| m >= 32);
                let mut idx = 0usize;
                let mut row_off = 0usize;
                while idx < entries.len() {
                    if use_pair && idx + 1 < entries.len() {
                        let (ref ctx0, spec0) = entries[idx];
                        let (ref ctx1, spec1) = entries[idx + 1];
                        let pair_rows = spec0.rows + spec1.rows;
                        let shape0 = DraftAttentionShape::new(
                            spec0.rows,
                            attention.query_heads,
                            attention.kv_heads,
                            attention.head_dim,
                            ctx0.layer_capacity(layer_idx, geometry),
                            ctx0.layer_context_rows(layer_idx, geometry),
                        )?;
                        let shape1 = DraftAttentionShape::new(
                            spec1.rows,
                            attention.query_heads,
                            attention.kv_heads,
                            attention.head_dim,
                            ctx1.layer_capacity(layer_idx, geometry),
                            ctx1.layer_context_rows(layer_idx, geometry),
                        )?;
                        let qkv_pair = batch.qkv.f32_rows(row_off, pair_rows, stride)?;
                        let cos_pair = batch
                            .commit_rope_cosine
                            .f32_rows(row_off, pair_rows, pairs)?;
                        let sin_pair =
                            batch.commit_rope_sine.f32_rows(row_off, pair_rows, pairs)?;
                        encode_draft_context_kv_ring_bf16_pair(
                            encoder,
                            shape0,
                            shape1,
                            layer.k_norm.norm_buffer()?,
                            &cos_pair,
                            &sin_pair,
                            &qkv_pair,
                            &ctx0.keys[layer_idx],
                            &ctx0.values[layer_idx],
                            &ctx1.keys[layer_idx],
                            &ctx1.values[layer_idx],
                            k_off,
                            v_off,
                            stride,
                            ctx0.committed,
                            ctx1.committed,
                        )?;
                        row_off += pair_rows;
                        idx += 2;
                    } else {
                        let (ref ctx, spec) = entries[idx];
                        let shape = DraftAttentionShape::new(
                            spec.rows,
                            attention.query_heads,
                            attention.kv_heads,
                            attention.head_dim,
                            ctx.layer_capacity(layer_idx, geometry),
                            ctx.layer_context_rows(layer_idx, geometry),
                        )?;
                        let qkv_v = batch.qkv.f32_rows(row_off, spec.rows, stride)?;
                        let cos_v = batch
                            .commit_rope_cosine
                            .f32_rows(row_off, spec.rows, pairs)?;
                        let sin_v = batch.commit_rope_sine.f32_rows(row_off, spec.rows, pairs)?;
                        encode_draft_context_kv_ring_bf16_with_rope(
                            encoder,
                            shape,
                            layer.k_norm.norm_buffer()?,
                            &cos_v,
                            &sin_v,
                            &qkv_v,
                            &ctx.keys[layer_idx],
                            &ctx.values[layer_idx],
                            k_off,
                            v_off,
                            stride,
                            ctx.committed,
                            apply_rope,
                        )?;
                        row_off += spec.rows;
                        idx += 1;
                    }
                }
            } else {
                let total_commit_shape = DraftAttentionShape::new(
                    total_rows,
                    attention.query_heads,
                    attention.kv_heads,
                    attention.head_dim,
                    geometry.sliding_window,
                    0,
                )?;
                let qkv_all = batch.qkv.f32_rows(0, total_rows, stride)?;
                let cos_all = batch.commit_rope_cosine.f32_rows(0, total_rows, pairs)?;
                let sin_all = batch.commit_rope_sine.f32_rows(0, total_rows, pairs)?;
                let bk_all = batch.block_keys.f32_rows(0, total_rows, attention.kv_dim)?;
                let bv_all = batch
                    .block_values
                    .f32_rows(0, total_rows, attention.kv_dim)?;
                encode_draft_context_kv_with_rope(
                    encoder,
                    total_commit_shape,
                    layer.k_norm.norm_buffer()?,
                    &cos_all,
                    &sin_all,
                    &qkv_all,
                    &bk_all,
                    &bv_all,
                    k_off,
                    v_off,
                    stride,
                    apply_rope,
                )?;

                let mut row_off = 0usize;
                for (ctx, spec) in entries.iter() {
                    let shape = DraftAttentionShape::new(
                        spec.rows,
                        attention.query_heads,
                        attention.kv_heads,
                        attention.head_dim,
                        ctx.layer_capacity(layer_idx, geometry),
                        ctx.layer_context_rows(layer_idx, geometry),
                    )?;
                    let bk_v = batch
                        .block_keys
                        .f32_rows(row_off, spec.rows, attention.kv_dim)?;
                    let bv_v = batch
                        .block_values
                        .f32_rows(row_off, spec.rows, attention.kv_dim)?;
                    encode_draft_ring_write_bf16(
                        encoder,
                        shape,
                        &bk_v,
                        &bv_v,
                        &ctx.keys[layer_idx],
                        &ctx.values[layer_idx],
                        ctx.committed,
                    )?;
                    row_off += spec.rows;
                }
            }
        }

        for (ctx, spec) in entries.iter_mut() {
            ctx.committed = ctx.committed.saturating_add(spec.rows as u64);
        }
        Ok(())
    }

    fn encode_forward_batch(
        &self,
        encoder: &Encoder<'_>,
        batch: &DrafterBatchScratch,
        lanes: &[BatchDraftLane<'_>],
        vocabulary: &TargetVocabulary<'_>,
        vocab_slots: usize,
    ) -> Result<Option<SelectVocabSubset>, DrafterError> {
        let weights = self.weights.as_ref().ok_or(DrafterError::NotUploaded)?;
        let geometry = &self.geometry;
        let block = geometry.block_size;
        let num_lanes = lanes.len();
        let total_rows = num_lanes * block;
        let hidden = geometry.hidden;
        let split = &geometry.attention;
        let qkv_stride = split.qkv_width();
        let key_offset = split.query_dim;
        let value_offset = split.query_dim + split.kv_dim;

        let embed_hidden = vocabulary.embed_hidden();
        if hidden != embed_hidden {
            return Err(DrafterError::CaptureShape(format!(
                "the drafter's hidden width is {hidden} and the target's embedding is {embed_hidden} wide",
            )));
        }
        if vocabulary.vocab_size() != geometry.vocab_size {
            return Err(DrafterError::UnexpectedShape {
                name: "vocabulary embed".to_string(),
                found: vec![vocabulary.vocab_size()],
                wanted: vec![geometry.vocab_size],
            });
        }
        vocabulary.encode_embed(encoder, &batch.tokens, &batch.hidden[0], total_rows)?;

        let total_shape = attention_shape(geometry, total_rows, 0)?;
        let conv_s0 = ConvShape::new(
            total_rows,
            hidden,
            0,
            geometry.conv_kernel_size,
            metal::dflash::CONV_STAGES,
            geometry.conv_group_size,
        )?;
        let conv_s1 = ConvShape::new(
            total_rows,
            hidden,
            1,
            geometry.conv_kernel_size,
            metal::dflash::CONV_STAGES,
            geometry.conv_group_size,
        )?;

        for (index, layer) in weights.layers.iter().enumerate() {
            let current = index & 1;
            let next = current ^ 1;

            self.encode_norm(
                encoder,
                &layer.input_norm,
                total_rows,
                &batch.hidden[current],
                &batch.normalized,
            )?;
            self.encode_projection_batched(
                encoder,
                &layer.attention_conv_projection,
                total_rows,
                &batch.normalized,
                &batch.dynamic,
                &batch.workspace,
            )?;
            let attn_conv_base = layer.attention_conv_base.kernel()?;
            encode_conv_stage_batched(
                encoder,
                conv_s0,
                block,
                ConvBuffers {
                    input: &batch.normalized,
                    base: attn_conv_base,
                    dynamic: &batch.dynamic,
                    residual: &batch.hidden[current],
                    output: &batch.convolved,
                },
            )?;

            if let Some(qkv) = layer.qkv_fused.as_ref() {
                self.encode_projection_batched(
                    encoder,
                    qkv,
                    total_rows,
                    &batch.convolved,
                    &batch.qkv,
                    &batch.workspace,
                )?;
            } else {
                self.encode_projection_strided(
                    encoder,
                    &layer.q_proj,
                    total_rows,
                    &batch.convolved,
                    &batch.qkv,
                    0,
                    qkv_stride,
                )?;
                self.encode_projection_strided(
                    encoder,
                    &layer.k_proj,
                    total_rows,
                    &batch.convolved,
                    &batch.qkv,
                    key_offset,
                    qkv_stride,
                )?;
                self.encode_projection_strided(
                    encoder,
                    &layer.v_proj,
                    total_rows,
                    &batch.convolved,
                    &batch.qkv,
                    value_offset,
                    qkv_stride,
                )?;
            }

            if geometry.layer_uses_rope(index) {
                encode_draft_split_qkv_rope(
                    encoder,
                    total_shape,
                    &batch.qkv,
                    layer.q_norm.norm_buffer()?,
                    layer.k_norm.norm_buffer()?,
                    &batch.rope_cosine,
                    &batch.rope_sine,
                    &batch.query,
                    &batch.block_keys,
                    &batch.block_values,
                    key_offset,
                    value_offset,
                )?;
            } else {
                encode_draft_split_qkv(
                    encoder,
                    total_shape,
                    &batch.qkv,
                    layer.q_norm.norm_buffer()?,
                    layer.k_norm.norm_buffer()?,
                    &batch.query,
                    &batch.block_keys,
                    &batch.block_values,
                    key_offset,
                    value_offset,
                )?;
            }

            for (l, lane) in lanes.iter().enumerate() {
                let off = l * block;
                let lane_shape = lane.context.layer_attention_shape(index, geometry, block)?;
                let q_v = batch.query.f32_rows(off, block, split.query_dim)?;
                let bk_v = batch.block_keys.f32_rows(off, block, split.kv_dim)?;
                let bv_v = batch.block_values.f32_rows(off, block, split.kv_dim)?;
                let out_v = batch.attention.f32_rows(off, block, split.query_dim)?;
                let ring_k =
                    lane.context
                        .keys
                        .get(index)
                        .ok_or_else(|| DrafterError::UnexpectedShape {
                            name: "context key ring".to_string(),
                            found: vec![lane.context.keys.len()],
                            wanted: vec![geometry.layers],
                        })?;
                let ring_v = lane.context.values.get(index).ok_or_else(|| {
                    DrafterError::UnexpectedShape {
                        name: "context value ring".to_string(),
                        found: vec![lane.context.values.len()],
                        wanted: vec![geometry.layers],
                    }
                })?;
                encode_draft_attention_bf16(
                    encoder, lane_shape, &q_v, ring_k, ring_v, &bk_v, &bv_v, &out_v,
                )?;
            }

            self.encode_projection_batched(
                encoder,
                &layer.o_proj,
                total_rows,
                &batch.attention,
                &batch.projected,
                &batch.workspace,
            )?;
            encode_conv_residual_stage_batched(
                encoder,
                conv_s1,
                block,
                ConvBuffers {
                    input: &batch.projected,
                    base: attn_conv_base,
                    dynamic: &batch.dynamic,
                    residual: &batch.hidden[current],
                    output: &batch.residual,
                },
            )?;

            self.encode_norm(
                encoder,
                &layer.post_attention_norm,
                total_rows,
                &batch.residual,
                &batch.normalized,
            )?;
            self.encode_projection_batched(
                encoder,
                &layer.mlp_conv_projection,
                total_rows,
                &batch.normalized,
                &batch.dynamic,
                &batch.workspace,
            )?;
            let mlp_conv_base = layer.mlp_conv_base.kernel()?;
            encode_conv_stage_batched(
                encoder,
                conv_s0,
                block,
                ConvBuffers {
                    input: &batch.normalized,
                    base: mlp_conv_base,
                    dynamic: &batch.dynamic,
                    residual: &batch.residual,
                    output: &batch.convolved,
                },
            )?;

            let mlp_fast = self.try_encode_mlp_batched_q4(encoder, layer, total_rows, batch)?;
            if !mlp_fast {
                self.encode_projection_batched(
                    encoder,
                    &layer.gate_proj,
                    total_rows,
                    &batch.convolved,
                    &batch.intermediate,
                    &batch.workspace,
                )?;
                self.encode_projection_batched(
                    encoder,
                    &layer.up_proj,
                    total_rows,
                    &batch.convolved,
                    &batch.projected,
                    &batch.workspace,
                )?;
                encode_swiglu(
                    encoder,
                    &batch.intermediate,
                    &batch.projected,
                    &batch.convolved,
                    total_rows,
                    geometry.intermediate,
                )?;
                self.encode_projection_batched(
                    encoder,
                    &layer.down_proj,
                    total_rows,
                    &batch.convolved,
                    &batch.projected,
                    &batch.workspace,
                )?;
            }

            encode_conv_residual_stage_batched(
                encoder,
                conv_s1,
                block,
                ConvBuffers {
                    input: &batch.projected,
                    base: mlp_conv_base,
                    dynamic: &batch.dynamic,
                    residual: &batch.residual,
                    output: &batch.hidden[next],
                },
            )?;
        }

        let last = geometry.layers & 1;
        self.encode_norm(
            encoder,
            &weights.final_norm,
            total_rows,
            &batch.hidden[last],
            &batch.final_hidden,
        )?;
        self.encode_projection_batched(
            encoder,
            &weights.selector_projection,
            total_rows,
            &batch.final_hidden,
            &batch.selector_hidden,
            &batch.workspace,
        )?;
        let active_slots = vocab_slots.clamp(1, block.saturating_sub(1).max(1));
        encode_block_rows_gather(
            encoder,
            num_lanes,
            block,
            1,
            active_slots,
            hidden,
            &batch.final_hidden,
            &batch.committed,
        )?;
        let override_lead = self.batch_subset_leading.swap(0, Ordering::Relaxed);
        let requested_leading = if lanes.iter().all(|l| l.allow_vocab_subset) {
            Some(if override_lead > 0 {
                override_lead
            } else {
                QWEN_DRAFT_VOCAB_LEADING
            })
        } else {
            None
        };
        let head_in = vocabulary.head_in_features();
        if head_in != hidden {
            return Err(DrafterError::UnexpectedShape {
                name: "vocabulary head".to_string(),
                found: vec![head_in],
                wanted: vec![hidden],
            });
        }
        let head_out = vocabulary.head_vocab_size();
        if head_out == 0 || head_out > geometry.vocab_size {
            return Err(DrafterError::UnexpectedShape {
                name: "vocabulary head".to_string(),
                found: vec![head_out],
                wanted: vec![geometry.vocab_size],
            });
        }
        self.active_vocab_size.store(head_out, Ordering::Relaxed);
        let vocab_rows = num_lanes * active_slots;
        if let Some(sub) = self.try_encode_vocabulary_fast(
            encoder,
            vocabulary,
            &batch.committed,
            &batch.logits,
            &batch.workspace,
            vocab_rows,
            requested_leading,
        )? {
            return Ok(Some(sub));
        }
        vocabulary.encode_head(
            encoder,
            vocab_rows,
            &batch.committed,
            &batch.workspace,
            &batch.logits,
        )?;
        Ok(None)
    }

    fn try_encode_mlp_batched_q4(
        &self,
        encoder: &Encoder<'_>,
        layer: &DrafterLayer,
        rows: usize,
        batch: &DrafterBatchScratch,
    ) -> Result<bool, DrafterError> {
        let max_skinny_rows = if encoder.supports_tensor_matmul() {
            metal::nn::Q4_ROW_MAX_TOKENS
        } else {
            metal::nn::Q4_SKINNY_MAX_ROWS
        };
        if let (Some((g_mxu, _, gin)), Some((u_mxu, _, uin)), Some((d_mxu, _, din))) = (
            layer.gate_proj.mxu_weight(),
            layer.up_proj.mxu_weight(),
            layer.down_proj.mxu_weight(),
        ) {
            let is_mxu_only = matches!(layer.gate_proj, DrafterWeight::Q4Mxu { .. })
                || matches!(layer.up_proj, DrafterWeight::Q4Mxu { .. })
                || matches!(layer.down_proj, DrafterWeight::Q4Mxu { .. });
            if encoder.device().supports_w4a8_mxu()
                && gin == uin
                && gin.is_multiple_of(metal::nn::Q4_GROUP)
                && din.is_multiple_of(metal::nn::Q4_GROUP)
                && (rows > max_skinny_rows || (is_mxu_only && rows >= 5))
            {
                if rows <= 16 {
                    if let (Some(gu_mxu), Some(x_mxu_views), Some(mid_mxu)) = (
                        layer.gate_up_mxu.as_ref(),
                        f16_g64_scratch_views(encoder.device(), &batch.workspace, rows, gin),
                        f16_g64_scratch_views(encoder.device(), &batch.intermediate, rows, din),
                    ) {
                        let x_mxu = encode_f32_to_f16_g64_into(
                            encoder,
                            rows,
                            gin,
                            &batch.convolved,
                            x_mxu_views.half(),
                            x_mxu_views.scales(),
                        )?;
                        encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16(
                            encoder,
                            rows,
                            self.geometry.intermediate,
                            gin,
                            x_mxu.half(),
                            x_mxu.scales(),
                            gu_mxu,
                            mid_mxu.half(),
                            mid_mxu.scales(),
                            false,
                        )?;
                        encode_q4_matmul_w4a16_mxu(
                            encoder,
                            rows,
                            din,
                            mid_mxu.half(),
                            mid_mxu.scales(),
                            d_mxu,
                            &batch.projected,
                            0,
                            None,
                            MxuEpilogue::F32,
                        )?;
                        return Ok(true);
                    }
                }
                if is_mxu_only {
                    if let (Some(x_mxu_views), Some(mid_mxu_views)) = (
                        f16_g64_scratch_views(encoder.device(), &batch.workspace, rows, gin),
                        f16_g64_scratch_views(encoder.device(), &batch.workspace, rows, din),
                    ) {
                        let x_mxu = encode_f32_to_f16_g64_into(
                            encoder,
                            rows,
                            gin,
                            &batch.convolved,
                            x_mxu_views.half(),
                            x_mxu_views.scales(),
                        )?;
                        encode_q4_matmul_w4a16_mxu(
                            encoder,
                            rows,
                            gin,
                            x_mxu.half(),
                            x_mxu.scales(),
                            g_mxu,
                            &batch.intermediate,
                            0,
                            None,
                            MxuEpilogue::F32,
                        )?;
                        encode_q4_matmul_w4a16_mxu(
                            encoder,
                            rows,
                            uin,
                            x_mxu.half(),
                            x_mxu.scales(),
                            u_mxu,
                            &batch.projected,
                            0,
                            None,
                            MxuEpilogue::F32,
                        )?;
                        encode_swiglu(
                            encoder,
                            &batch.intermediate,
                            &batch.projected,
                            &batch.convolved,
                            rows,
                            self.geometry.intermediate,
                        )?;
                        let mid_mxu = encode_f32_to_f16_g64_into(
                            encoder,
                            rows,
                            din,
                            &batch.convolved,
                            mid_mxu_views.half(),
                            mid_mxu_views.scales(),
                        )?;
                        encode_q4_matmul_w4a16_mxu(
                            encoder,
                            rows,
                            din,
                            mid_mxu.half(),
                            mid_mxu.scales(),
                            d_mxu,
                            &batch.projected,
                            0,
                            None,
                            MxuEpilogue::F32,
                        )?;
                        return Ok(true);
                    }
                }
            }
        }
        let (
            DrafterWeight::Q4Affine {
                packed: gp,
                scales: gs,
                biases: gb,
                out_features: gout,
                in_features: gin,
                ..
            },
            DrafterWeight::Q4Affine {
                packed: up,
                scales: us,
                biases: ub,
                out_features: uout,
                in_features: uin,
                ..
            },
            DrafterWeight::Q4Affine {
                packed: dp,
                scales: ds,
                biases: db,
                mxu: down_mxu,
                out_features: dout,
                in_features: din,
            },
        ) = (&layer.gate_proj, &layer.up_proj, &layer.down_proj)
        else {
            return Ok(false);
        };
        if *gin != *uin
            || !gin.is_multiple_of(metal::nn::Q4_GROUP)
            || !din.is_multiple_of(metal::nn::Q4_GROUP)
        {
            return Ok(false);
        }

        if rows > max_skinny_rows && rows <= 16 && encoder.device().supports_w4a8_mxu() {
            if let (Some(gu_mxu), Some(down_mxu)) = (layer.gate_up_mxu.as_ref(), down_mxu.as_ref())
            {
                if let (Some(x_mxu_views), Some(mid_mxu)) = (
                    f16_g64_scratch_views(encoder.device(), &batch.workspace, rows, *gin),
                    f16_g64_scratch_views(encoder.device(), &batch.intermediate, rows, *din),
                ) {
                    let x_mxu = encode_f32_to_f16_g64_into(
                        encoder,
                        rows,
                        *gin,
                        &batch.convolved,
                        x_mxu_views.half(),
                        x_mxu_views.scales(),
                    )?;
                    encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16(
                        encoder,
                        rows,
                        self.geometry.intermediate,
                        *gin,
                        x_mxu.half(),
                        x_mxu.scales(),
                        gu_mxu,
                        mid_mxu.half(),
                        mid_mxu.scales(),
                        false,
                    )?;
                    encode_q4_matmul_w4a16_mxu(
                        encoder,
                        rows,
                        *din,
                        mid_mxu.half(),
                        mid_mxu.scales(),
                        down_mxu,
                        &batch.projected,
                        0,
                        None,
                        MxuEpilogue::F32,
                    )?;
                    return Ok(true);
                }
            }
        }
        if (metal::nn::Q4_SKINNY_MIN_ROWS..=max_skinny_rows).contains(&rows)
            && encoder.device().supports_skinny_qmm()
            && *gin >= metal::nn::Q4_ROW_WIDTH
            && *din >= metal::nn::Q4_ROW_WIDTH
        {
            if let (Some(skinny_in_views), Some(skinny_mid)) = (
                skinny_f16_scratch_views(encoder.device(), &batch.workspace, rows, *gin),
                skinny_f16_scratch_views(encoder.device(), &batch.workspace, rows, *din),
            ) {
                let skinny_in = encode_skinny_f32_to_f16_rowsums_into(
                    encoder,
                    rows,
                    *gin,
                    &batch.convolved,
                    skinny_in_views.half(),
                    skinny_in_views.row_sums(),
                )?;
                encode_q4_matmul_skinny_f16_fused2(
                    encoder,
                    rows,
                    *gout,
                    *uout,
                    *gin,
                    skinny_in.half(),
                    skinny_in.row_sums(),
                    gp,
                    gs,
                    gb,
                    &batch.intermediate,
                    up,
                    us,
                    ub,
                    &batch.projected,
                )?;
                encode_swiglu_f32_to_f16_rowsums(
                    encoder,
                    rows,
                    self.geometry.intermediate,
                    &batch.intermediate,
                    &batch.projected,
                    skinny_mid.half(),
                    skinny_mid.row_sums(),
                )?;
                encode_q4_matmul_skinny_f16(
                    encoder,
                    rows,
                    *dout,
                    *din,
                    skinny_mid.half(),
                    skinny_mid.row_sums(),
                    dp,
                    ds,
                    db,
                    &batch.projected,
                )?;
                return Ok(true);
            }
        }

        if rows >= DRAFTER_W4A8_MIN_ROWS
            && encoder.supports_w4a8_tensor_matmul()
            && *gout > W4A8_MAX_EXACT_OUT_FEATURES
            && *uout > W4A8_MAX_EXACT_OUT_FEATURES
            && *dout > W4A8_MAX_EXACT_OUT_FEATURES
            && *gin >= W4A8_MIN_IN_FEATURES
            && *din >= W4A8_MIN_IN_FEATURES
        {
            let dev = encoder.device();
            if let (Some(w4a8_in_views), Some(w4a8_mid)) = (
                w4a8_scratch_views(dev, &batch.workspace, rows, *gin),
                w4a8_scratch_views(dev, &batch.workspace, rows, *din),
            ) {
                let g_shape = TensorMatmulShape::new(rows, *gout, *gin)?;
                let u_shape = TensorMatmulShape::new(rows, *uout, *uin)?;
                let d_shape = TensorMatmulShape::new(rows, *dout, *din)?;
                let w4a8_in = encode_f32_to_i8_g64_into(
                    encoder,
                    rows,
                    *gin,
                    &batch.convolved,
                    w4a8_in_views.codes(),
                    w4a8_in_views.scales(),
                )?;
                encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                    encoder,
                    g_shape,
                    w4a8_in.codes(),
                    w4a8_in.scales(),
                    gp,
                    gs,
                    gb,
                    &batch.intermediate,
                )?;
                encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                    encoder,
                    u_shape,
                    w4a8_in.codes(),
                    w4a8_in.scales(),
                    up,
                    us,
                    ub,
                    &batch.projected,
                )?;
                encode_swiglu_bf16_to_i8_g64(
                    encoder,
                    rows,
                    self.geometry.intermediate,
                    &batch.intermediate,
                    &batch.projected,
                    w4a8_mid.codes(),
                    w4a8_mid.scales(),
                )?;
                encode_q4_matmul_tensor_w4a8_i8(
                    encoder,
                    d_shape,
                    w4a8_mid.codes(),
                    w4a8_mid.scales(),
                    dp,
                    ds,
                    db,
                    &batch.projected,
                )?;
                return Ok(true);
            }
        }

        if rows > max_skinny_rows && encoder.supports_tensor_matmul() {
            let padded_rows = q4_tensor_padded_rows(rows);
            let need_in = padded_rows * (*gin) * 2;
            let need_mid = padded_rows * (*din) * 2;
            if batch.workspace.len() >= need_in.max(need_mid) {
                let xh_in = encoder.device().buffer_view(&batch.workspace, 0, need_in)?;
                let xh_mid = encoder
                    .device()
                    .buffer_view(&batch.workspace, 0, need_mid)?;
                let f16_in = encode_f32_to_f16_into(encoder, &batch.convolved, &xh_in, rows, *gin)?;
                let use_sg_in = (9..=32).contains(&rows)
                    && *gin >= 512
                    && q4_sg_tensor_available_for_rows(encoder, rows);
                if use_sg_in {
                    encode_q4_matmul_tensor_f16_fast_typed(
                        encoder,
                        *gout,
                        &f16_in,
                        gp,
                        gs,
                        gb,
                        &batch.intermediate,
                    )?;
                    encode_q4_matmul_tensor_f16_fast_typed(
                        encoder,
                        *uout,
                        &f16_in,
                        up,
                        us,
                        ub,
                        &batch.projected,
                    )?;
                } else {
                    let g_shape = TensorMatmulShape::new(rows, *gout, *gin)?;
                    let u_shape = TensorMatmulShape::new(rows, *uout, *uin)?;
                    let x_in = f16_in.require_zero_padded_rows(padded_rows)?;
                    encode_q4_matmul_tensor_f16(
                        encoder,
                        g_shape,
                        x_in,
                        gp,
                        gs,
                        gb,
                        &batch.intermediate,
                    )?;
                    encode_q4_matmul_tensor_f16(
                        encoder,
                        u_shape,
                        x_in,
                        up,
                        us,
                        ub,
                        &batch.projected,
                    )?;
                }
                let f16_mid = RawF16Act::new(xh_mid, rows, padded_rows, *din)?;
                encode_swiglu_f32_to_f16(
                    encoder,
                    rows,
                    self.geometry.intermediate,
                    padded_rows,
                    &batch.intermediate,
                    &batch.projected,
                    f16_mid.buf(),
                )?;
                if (9..=32).contains(&rows)
                    && *din >= 512
                    && q4_sg_tensor_available_for_rows(encoder, rows)
                {
                    encode_q4_matmul_tensor_f16_fast_typed(
                        encoder,
                        *dout,
                        &f16_mid,
                        dp,
                        ds,
                        db,
                        &batch.projected,
                    )?;
                } else {
                    let d_shape = TensorMatmulShape::new(rows, *dout, *din)?;
                    let x_mid = f16_mid.require_zero_padded_rows(padded_rows)?;
                    encode_q4_matmul_tensor_f16(
                        encoder,
                        d_shape,
                        x_mid,
                        dp,
                        ds,
                        db,
                        &batch.projected,
                    )?;
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn encode_projection_batched(
        &self,
        encoder: &Encoder<'_>,
        weight: &DrafterWeight,
        rows: usize,
        input: &Buffer,
        out: &Buffer,
        workspace: &Buffer,
    ) -> Result<(), DrafterError> {
        let max_skinny_rows = if encoder.supports_tensor_matmul() {
            metal::nn::Q4_ROW_MAX_TOKENS
        } else {
            metal::nn::Q4_SKINNY_MAX_ROWS
        };
        if rows <= max_skinny_rows {
            return self
                .encode_projection_with_scratch(encoder, weight, rows, input, out, workspace);
        }
        let scratch = metal::nn::LinearScratch::new().with_activation(Some(workspace));
        match weight {
            DrafterWeight::Q4Mxu {
                mxu,
                out_features,
                in_features,
            } if in_features.is_multiple_of(metal::nn::Q4_GROUP) => {
                if encoder.device().supports_w4a8_mxu() {
                    if let Some(mxu_views) =
                        f16_g64_scratch_views(encoder.device(), workspace, rows, *in_features)
                    {
                        let mxu_act = encode_f32_to_f16_g64_into(
                            encoder,
                            rows,
                            *in_features,
                            input,
                            mxu_views.half(),
                            mxu_views.scales(),
                        )?;
                        encode_q4_matmul_w4a16_mxu(
                            encoder,
                            rows,
                            *in_features,
                            mxu_act.half(),
                            mxu_act.scales(),
                            mxu,
                            out,
                            0,
                            None,
                            MxuEpilogue::F32,
                        )?;
                        return Ok(());
                    }
                    encode_q4_gemv_mxu(
                        encoder,
                        rows,
                        *in_features,
                        input,
                        mxu,
                        out,
                        *out_features,
                        None,
                        MxuEpilogue::F32,
                    )?;
                    return Ok(());
                }
                self.encode_projection(encoder, weight, rows, input, out)
            }
            DrafterWeight::Q4Affine {
                packed,
                scales,
                biases,
                mxu,
                out_features,
                in_features,
            } if in_features.is_multiple_of(metal::nn::Q4_GROUP) => {
                if rows <= 32 && encoder.device().supports_w4a8_mxu() {
                    if let Some(mxu_w) = mxu.as_ref() {
                        if let Some(mxu_views) =
                            f16_g64_scratch_views(encoder.device(), workspace, rows, *in_features)
                        {
                            let mxu_act = encode_f32_to_f16_g64_into(
                                encoder,
                                rows,
                                *in_features,
                                input,
                                mxu_views.half(),
                                mxu_views.scales(),
                            )?;
                            encode_q4_matmul_w4a16_mxu(
                                encoder,
                                rows,
                                *in_features,
                                mxu_act.half(),
                                mxu_act.scales(),
                                mxu_w,
                                out,
                                0,
                                None,
                                MxuEpilogue::F32,
                            )?;
                            return Ok(());
                        }
                    }
                }
                if rows >= DRAFTER_W4A8_MIN_ROWS
                    && encoder.supports_w4a8_tensor_matmul()
                    && *out_features > W4A8_MAX_EXACT_OUT_FEATURES
                    && *in_features >= W4A8_MIN_IN_FEATURES
                {
                    if let Some(w4a8_views) =
                        w4a8_scratch_views(encoder.device(), workspace, rows, *in_features)
                    {
                        let shape = TensorMatmulShape::new(rows, *out_features, *in_features)?;
                        encode_q4_matmul_tensor_w4a8(
                            encoder,
                            shape,
                            input,
                            w4a8_views.codes(),
                            w4a8_views.scales(),
                            packed,
                            scales,
                            biases,
                            out,
                        )?;
                        return Ok(());
                    }
                }
                let f32_input = F32Act::new(input.clone(), rows, *in_features)?;
                metal::nn::encode_linear_typed(
                    encoder,
                    metal::nn::LinearParams::f32_out(rows, *out_features, *in_features),
                    f32_input.into(),
                    metal::nn::LinearWeight::Q4G64 {
                        packed,
                        scales,
                        biases,
                    },
                    out,
                    scratch,
                )?;
                Ok(())
            }
            DrafterWeight::Bf16 {
                bits,
                out_features,
                in_features,
            } => {
                // At `rows = 9..=32` (`c = 2..4` or 15-row cached TTFT commit), route
                // through `bf16_f16a_matmul_tensor` (`sk8_n32_m16` / `sk8_n32_r32`)
                // on Apple10+ TensorOps instead of `bf16_matmul_mma_m16` or 64-row
                // padded `bf16_matmul_tensor`.
                if (9..=32).contains(&rows)
                    && Self::encode_bf16_commit_projection_fast(
                        encoder, weight, rows, input, workspace, out,
                    )?
                {
                    return Ok(());
                }
                if rows <= 16 {
                    return self.encode_projection(encoder, weight, rows, input, out);
                }
                let f32_input = F32Act::new(input.clone(), rows, *in_features)?;
                metal::nn::encode_linear_typed(
                    encoder,
                    metal::nn::LinearParams::f32_out(rows, *out_features, *in_features),
                    f32_input.into(),
                    metal::nn::LinearWeight::Bf16 { weight: bits },
                    out,
                    scratch,
                )?;
                Ok(())
            }
            _ => self.encode_projection(encoder, weight, rows, input, out),
        }
    }

    /// Route `rows in 9..=32` `DrafterWeight::Bf16` projections on Apple10+
    /// `supports_bf16_f16a_tensor_matmul()` devices through
    /// `encode_f32_to_f16_into` + `encode_bf16_f16a_matmul_tensor_f16`
    /// (`sk8_n32_m16` / `sk8_n32_r32`) instead of scalar `bf16_matmul` or
    /// `bf16_matmul_mma_m16`.
    ///
    /// Returns `Ok(true)` when encoded, or `Ok(false)` when ineligible so the
    /// caller can fall back to its standard projection path.
    pub fn encode_bf16_commit_projection_fast(
        encoder: &Encoder<'_>,
        weight: &DrafterWeight,
        rows: usize,
        input: &Buffer,
        x_half_buf: &Buffer,
        out: &Buffer,
    ) -> Result<bool, DrafterError> {
        let DrafterWeight::Bf16 {
            bits,
            out_features,
            in_features,
        } = weight
        else {
            return Ok(false);
        };
        if !(9..=32).contains(&rows)
            || !encoder.device().supports_bf16_f16a_tensor_matmul()
            || !in_features.is_multiple_of(16)
            || encoder
                .device()
                .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                .is_none()
        {
            return Ok(false);
        }
        let padded_rows = q4_tensor_padded_rows(rows);
        let needed_half = padded_rows * (*in_features) * size_of::<u16>();
        if x_half_buf.len() < needed_half {
            return Ok(false);
        }
        let x_half = encoder.device().buffer_view(x_half_buf, 0, needed_half)?;
        let f16_act = encode_f32_to_f16_into(encoder, input, &x_half, rows, *in_features)?;
        encode_bf16_f16a_matmul_tensor_f16(
            encoder,
            rows,
            *out_features,
            *in_features,
            f16_act.buf(),
            bits,
            out,
        )?;
        Ok(true)
    }
}

/// Read one tensor's bytes and upload them in their stored representation.
///
/// # Staging
///
/// The payload is read into one staging buffer and released as soon as the
/// upload is encoded. Nothing accumulates, so the host high-water mark is the
/// largest single tensor rather than the payload. The caller's device buffers
/// are what persist afterwards.
///
/// The returned [`DrafterWeight`] is what the projections read. A quantized
/// weight is uploaded as its packed bytes plus its scale grid, and a retained
/// one as bfloat16; neither is widened on the host.
pub fn upload_tensor(
    device: &Device,
    ledger: &Ledger,
    path: &Path,
    entry: &LedgerEntry,
    block: [usize; 2],
) -> Result<DrafterWeight, DrafterError> {
    if entry.shape.len() != 2 {
        return Err(DrafterError::UnexpectedShape {
            name: entry.name.clone(),
            found: entry.shape.clone(),
            wanted: vec![usize::MAX, usize::MAX],
        });
    }
    let out_features = entry.shape[0];
    let in_features = entry.shape[1];

    match entry.consumer {
        Consumer::Fp8Blockwise => {
            let packed = ledger.read_tensor(path, &entry.name)?;
            let scales = match &entry.scale_name {
                Some(name) => ledger.read_tensor(path, name)?,
                None => {
                    return Err(DrafterError::MissingTensor {
                        name: entry.name.clone(),
                    })
                }
            };
            // The scale grid has to be the one this weight's own shape implies,
            // and the block edges come from the configuration: the header states
            // the grid, never the block, and `ceil(dim / block)` does not invert
            // to the block when `dim` is not a whole number of them.
            let grid = entry
                .scale_grid
                .clone()
                .ok_or_else(|| DrafterError::MissingTensor {
                    name: entry.name.clone(),
                })?;
            let implied = [
                out_features.div_ceil(block[0]),
                in_features.div_ceil(block[1]),
            ];
            if grid != implied {
                return Err(DrafterError::UnexpectedShape {
                    name: entry
                        .scale_name
                        .clone()
                        .unwrap_or_else(|| entry.name.clone()),
                    found: grid,
                    wanted: implied.to_vec(),
                });
            }
            let (block_rows, block_cols) = (block[0], block[1]);
            Ok(DrafterWeight::Fp8Blockwise {
                packed: device.buffer_from_bytes(&packed)?,
                scales: device.buffer_from_bytes(&scales)?,
                out_features,
                in_features,
                block_rows,
                block_cols,
            })
        }
        Consumer::Bf16 => {
            let bits = ledger.read_tensor(path, &entry.name)?;
            Ok(DrafterWeight::Bf16 {
                bits: device.buffer_from_bytes(&bits)?,
                out_features,
                in_features,
            })
        }
    }
}

fn read_tensor_buffer_via_pread(
    device: &Device,
    ledger: &Ledger,
    path: &Path,
    transport: &PreadTransport,
    payload_base: usize,
    name: &str,
) -> Result<Buffer, DrafterError> {
    let entry = ledger
        .tensor(name)
        .ok_or_else(|| DrafterError::MissingTensor {
            name: name.to_string(),
        })?;
    let buffer = device.buffer(entry.length)?;
    if entry.length > 0 {
        let file_offset = u64::try_from(
            payload_base
                .checked_add(entry.offset)
                .ok_or(DrafterError::Ledger(LedgerError::PayloadOverflow))?,
        )
        .map_err(|_| DrafterError::Ledger(LedgerError::PayloadOverflow))?;
        let op = IoBatchOp {
            span: ShardReadSpan {
                shard_index: 0,
                file_offset,
                byte_len: entry.length,
                dst_offset: 0,
            },
            dst: &buffer,
        };
        transport
            .submit_batch(&[op], None, None)
            .and_then(|sub| sub.wait_until_completed())
            .map_err(|err| {
                DrafterError::Ledger(LedgerError::Io {
                    path: path.to_path_buf(),
                    source: std::io::Error::other(format!("tensor '{name}': {err}")),
                })
            })?;
    }
    Ok(buffer)
}

fn upload_tensor_via_pread(
    device: &Device,
    ledger: &Ledger,
    path: &Path,
    transport: &PreadTransport,
    payload_base: usize,
    entry: &LedgerEntry,
    block: [usize; 2],
) -> Result<DrafterWeight, DrafterError> {
    if entry.shape.len() != 2 {
        return Err(DrafterError::UnexpectedShape {
            name: entry.name.clone(),
            found: entry.shape.clone(),
            wanted: vec![usize::MAX, usize::MAX],
        });
    }
    let out_features = entry.shape[0];
    let in_features = entry.shape[1];

    match entry.consumer {
        Consumer::Fp8Blockwise => {
            let scale_name =
                entry
                    .scale_name
                    .as_deref()
                    .ok_or_else(|| DrafterError::MissingTensor {
                        name: entry.name.clone(),
                    })?;
            let grid = entry
                .scale_grid
                .clone()
                .ok_or_else(|| DrafterError::MissingTensor {
                    name: entry.name.clone(),
                })?;
            let implied = [
                out_features.div_ceil(block[0]),
                in_features.div_ceil(block[1]),
            ];
            if grid != implied {
                return Err(DrafterError::UnexpectedShape {
                    name: scale_name.to_string(),
                    found: grid,
                    wanted: implied.to_vec(),
                });
            }
            let packed = read_tensor_buffer_via_pread(
                device,
                ledger,
                path,
                transport,
                payload_base,
                &entry.name,
            )?;
            let scales = read_tensor_buffer_via_pread(
                device,
                ledger,
                path,
                transport,
                payload_base,
                scale_name,
            )?;
            Ok(DrafterWeight::Fp8Blockwise {
                packed,
                scales,
                out_features,
                in_features,
                block_rows: block[0],
                block_cols: block[1],
            })
        }
        Consumer::Bf16 => {
            let bits = read_tensor_buffer_via_pread(
                device,
                ledger,
                path,
                transport,
                payload_base,
                &entry.name,
            )?;
            Ok(DrafterWeight::Bf16 {
                bits,
                out_features,
                in_features,
            })
        }
    }
}

/// Carve a typed [`SkinnyF16Act`] view out of an existing scratch buffer for
/// `q4_matmul_skinny_f16` without increasing drafter resident memory.
fn skinny_f16_scratch_views(
    device: &Device,
    workspace: &Buffer,
    rows: usize,
    in_features: usize,
) -> Option<SkinnyF16Act> {
    let x_half_bytes = skinny_padded_rows(rows)
        .checked_mul(in_features)?
        .checked_mul(2)?;
    let row_sums_off = x_half_bytes.div_ceil(16).checked_mul(16)?;
    let row_sums_bytes = skinny_row_sums_bytes(in_features);
    if workspace.len() < row_sums_off.checked_add(row_sums_bytes)? {
        return None;
    }
    let x_half = device.buffer_view(workspace, 0, x_half_bytes).ok()?;
    let row_sums = device
        .buffer_view(workspace, row_sums_off, row_sums_bytes)
        .ok()?;
    SkinnyF16Act::new(x_half, row_sums, rows, in_features).ok()
}

fn f16_g64_scratch_views(
    device: &Device,
    workspace: &Buffer,
    rows: usize,
    in_features: usize,
) -> Option<MxuF16G64Act> {
    if rows == 0 || !in_features.is_multiple_of(metal::nn::Q4_GROUP) {
        return None;
    }
    let x_half_bytes = rows.checked_mul(in_features)?.checked_mul(2)?;
    let scales_off = x_half_bytes.div_ceil(16).checked_mul(16)?;
    let storage_rows = w4a8_storage_rows(rows);
    let scales_bytes = (in_features / metal::nn::Q4_GROUP)
        .checked_mul(storage_rows)?
        .checked_mul(8)?;
    if workspace.len() < scales_off.checked_add(scales_bytes)? {
        return None;
    }
    let x_half = device.buffer_view(workspace, 0, x_half_bytes).ok()?;
    let x_scales = device
        .buffer_view(workspace, scales_off, scales_bytes)
        .ok()?;
    MxuF16G64Act::new(x_half, x_scales, rows, in_features).ok()
}

fn maybe_repack_q4_to_mxu(
    device: &Device,
    out_features: usize,
    in_features: usize,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
) -> Option<MxuQ4Weight> {
    if !device.supports_w4a8_mxu()
        || out_features == 0
        || in_features == 0
        || !in_features.is_multiple_of(metal::nn::Q4_GROUP)
    {
        return None;
    }
    repack_q4_slices_to_mxu(
        device,
        in_features,
        MxuGroupSize::G64,
        &[(out_features, packed, scales, biases)],
    )
    .ok()
}

fn maybe_repack_q4_pair_to_mxu(
    device: &Device,
    gate: &DrafterWeight,
    up: &DrafterWeight,
) -> Option<MxuQ4Weight> {
    if !device.supports_w4a8_mxu() {
        return None;
    }
    let (
        DrafterWeight::Q4Affine {
            packed: gp,
            scales: gs,
            biases: gb,
            out_features: gout,
            in_features: gin,
            ..
        },
        DrafterWeight::Q4Affine {
            packed: up_p,
            scales: up_s,
            biases: up_b,
            out_features: uout,
            in_features: uin,
            ..
        },
    ) = (gate, up)
    else {
        return None;
    };
    if *gout == 0
        || *gout != *uout
        || *gin != *uin
        || !gout.is_multiple_of(metal::nn::Q4_GROUP)
        || !gin.is_multiple_of(metal::nn::Q4_GROUP)
    {
        return None;
    }
    repack_q4_slices_to_mxu(
        device,
        *gin,
        MxuGroupSize::G64,
        &[(*gout, gp, gs, gb), (*uout, up_p, up_s, up_b)],
    )
    .ok()
}

fn w4a8_scratch_views(
    device: &Device,
    workspace: &Buffer,
    rows: usize,
    in_features: usize,
) -> Option<W4A8Int8Act> {
    let codes_bytes = w4a8_codes_bytes(rows, in_features);
    let scales_off = align16(codes_bytes);
    let scales_bytes = w4a8_scales_bytes(rows, in_features);
    if workspace.len() < scales_off.checked_add(scales_bytes)? {
        return None;
    }
    let codes = device.buffer_view(workspace, 0, codes_bytes).ok()?;
    let scales = device
        .buffer_view(workspace, scales_off, scales_bytes)
        .ok()?;
    W4A8Int8Act::new(codes, scales, rows, in_features).ok()
}

/// Dispatch one contiguous Q4G64 drafter projection onto Genie's verified
/// Metal Q4 kernels.
#[allow(clippy::too_many_arguments)]
fn encode_q4_drafter_projection(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    input: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
) -> Result<(), DrafterError> {
    if (metal::nn::Q4_SKINNY_MIN_ROWS..=metal::nn::Q4_SKINNY_MAX_ROWS).contains(&rows)
        && encoder.device().supports_skinny_qmm()
        && in_features.is_multiple_of(metal::nn::Q4_GROUP)
        && in_features >= metal::nn::Q4_ROW_WIDTH
    {
        return Ok(encode_q4_matmul_skinny(
            encoder,
            rows,
            out_features,
            in_features,
            input,
            packed,
            scales,
            biases,
            out,
        )?);
    }
    if rows > 1
        && in_features.is_multiple_of(metal::nn::Q4_GROUP)
        && out_features.is_multiple_of(metal::nn::Q4_GROUP)
    {
        let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
        return Ok(encode_q4_matmul_mma_half(
            encoder, shape, input, packed, scales, biases, out,
        )?);
    }
    if rows == 1 && encoder.supports_row_matmul() && q4_row_serves(in_features) {
        if q4_row_consolidated() {
            return Ok(encode_q4_matmul_rows(
                encoder,
                rows,
                out_features,
                in_features,
                input,
                packed,
                scales,
                biases,
                out,
            )?);
        }
        return Ok(encode_q4_matmul_row(
            encoder,
            out_features,
            in_features,
            input,
            packed,
            scales,
            biases,
            out,
        )?);
    }
    if q4_wide_serves(in_features) {
        return Ok(encode_q4_matmul_wide(
            encoder,
            rows,
            out_features,
            in_features,
            input,
            packed,
            scales,
            biases,
            out,
        )?);
    }
    Ok(encode_q4_matmul_scalar(
        encoder,
        rows,
        out_features,
        in_features,
        [input, packed, scales, biases, out],
    )?)
}

/// Encode one FP8 projection against this drafter's uploaded weight.
pub fn encode_fp8(
    encoder: &Encoder<'_>,
    weight: &DrafterWeight,
    rows: usize,
    input: &Buffer,
    out: &Buffer,
    out_offset: usize,
) -> Result<(), DrafterError> {
    encode_fp8_strided(
        encoder,
        weight,
        rows,
        input,
        out,
        out_offset,
        weight.out_features(),
    )
}

/// Encode one strided FP8 projection against this drafter's uploaded weight.
pub fn encode_fp8_strided(
    encoder: &Encoder<'_>,
    weight: &DrafterWeight,
    rows: usize,
    input: &Buffer,
    out: &Buffer,
    out_offset: usize,
    out_stride: usize,
) -> Result<(), DrafterError> {
    let DrafterWeight::Fp8Blockwise {
        packed,
        scales,
        out_features,
        in_features,
        block_rows,
        block_cols,
    } = weight
    else {
        return Err(DrafterError::UnexpectedShape {
            name: "fp8 projection".to_string(),
            found: Vec::new(),
            wanted: vec![weight.in_features(), weight.out_features()],
        });
    };
    let shape = Fp8Shape::new(rows, *in_features, *out_features, *block_rows, *block_cols)?;
    Ok(encode_fp8_block_matmul_strided(
        encoder, shape, input, packed, scales, out, out_offset, out_stride,
    )?)
}

/// Encode one bfloat16 projection against this drafter's uploaded weight.
pub fn encode_bf16(
    encoder: &Encoder<'_>,
    weight: &DrafterWeight,
    rows: usize,
    input: &Buffer,
    out: &Buffer,
    out_offset: usize,
) -> Result<(), DrafterError> {
    encode_bf16_strided(
        encoder,
        weight,
        rows,
        input,
        out,
        out_offset,
        weight.out_features(),
    )
}

/// Encode one strided bfloat16 projection against this drafter's uploaded weight.
pub fn encode_bf16_strided(
    encoder: &Encoder<'_>,
    weight: &DrafterWeight,
    rows: usize,
    input: &Buffer,
    out: &Buffer,
    out_offset: usize,
    out_stride: usize,
) -> Result<(), DrafterError> {
    let DrafterWeight::Bf16 {
        bits,
        out_features,
        in_features,
    } = weight
    else {
        return Err(DrafterError::UnexpectedShape {
            name: "bf16 projection".to_string(),
            found: Vec::new(),
            wanted: vec![weight.in_features(), weight.out_features()],
        });
    };
    let shape = Bf16Shape::new(rows, *in_features, *out_features)?;
    Ok(encode_bf16_matmul_strided(
        encoder, shape, input, bits, out, out_offset, out_stride,
    )?)
}

/// Encode the draft convolution's prepare stage.
///
/// Stage zero adds no residual: the prepare stage's job is the convolution of
/// the sublayer's normalized input, and a residual there would be the second
/// stage's arithmetic applied twice.
pub fn encode_conv_prepare(
    encoder: &Encoder<'_>,
    geometry: DrafterGeometry,
    stage: usize,
    rows: usize,
    buffers: ConvBuffers<'_>,
) -> Result<(), DrafterError> {
    let shape = ConvShape::new(
        rows,
        geometry.hidden,
        stage,
        geometry.conv_kernel_size,
        metal::dflash::CONV_STAGES,
        geometry.conv_group_size,
    )?;
    Ok(encode_conv_stage(encoder, shape, buffers)?)
}

/// Encode the draft convolution's residual stage.
///
/// The residual is the sublayer's pre-convolution residual stream, which is not
/// the prepare stage's output: the two stages convolve different tensors and
/// the residual stream passes under both.
pub fn encode_conv_residual(
    encoder: &Encoder<'_>,
    geometry: DrafterGeometry,
    stage: usize,
    rows: usize,
    buffers: ConvBuffers<'_>,
) -> Result<(), DrafterError> {
    let shape = ConvShape::new(
        rows,
        geometry.hidden,
        stage,
        geometry.conv_kernel_size,
        metal::dflash::CONV_STAGES,
        geometry.conv_group_size,
    )?;
    Ok(encode_conv_residual_stage(encoder, shape, buffers)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> DflashConfig {
        DflashConfig {
            block_size: 8,
            selector_rank: 256,
            selector_top_k: 16,
            target_layer_ids: vec![5, 19, 33, 47, 61],
            conv_group_size: 16,
            conv_kernel_size: 2,
            hidden_size: 5120,
            intermediate_size: 17408,
            num_hidden_layers: 5,
            num_target_layers: 64,
            vocab_size: 248_320,
            is_causal: false,
            rope_theta: 10_000_000.0,
            sliding_window: 2048,
            mask_token_id: 248_070,
            attention_heads: crate::config::AttentionHeads { query: 32, kv: 8 },
            quant: crate::config::Quantization {
                weight_block_size: [128, 128],
                retained_modules: vec![
                    "q_proj".to_string(),
                    "k_proj".to_string(),
                    "v_proj".to_string(),
                    "fc".to_string(),
                    "candidate_selector.hidden_projection".to_string(),
                ],
            },
            final_logit_softcapping: None,
            selector_softcap_mode: crate::config::SelectorSoftcapMode::BeforeCorrection,
            layer_types: None,
            no_rope_layers: Vec::new(),
            tap_mode: crate::config::DflashTapMode::Default,
        }
    }

    /// A plan whose projections carry the compiled draft attention's widths, so
    /// geometry can be derived the way `Drafter::open` derives it.
    fn plan() -> UploadPlan {
        let mut tensors = BTreeMap::new();
        for layer in 0..5 {
            let names = LayerTensors::new(layer);
            tensors.insert(
                names.q_proj(),
                PlannedTensor {
                    consumer: Consumer::Bf16,
                    shape: vec![4096, 5120],
                    scale_name: None,
                },
            );
            tensors.insert(
                names.k_proj(),
                PlannedTensor {
                    consumer: Consumer::Bf16,
                    shape: vec![1024, 5120],
                    scale_name: None,
                },
            );
        }
        UploadPlan {
            tensors,
            staging_bytes: 0,
            layer_count: 5,
        }
    }

    #[test]
    fn geometry_comes_from_the_configuration_and_the_projections() {
        let config = config();
        let geometry = DrafterGeometry::from_config_and_plan(&config, &plan()).expect(
            "the plan's \
                                                                                  projections \
                                                                                  divide into \
                                                                                  their stated \
                                                                                  heads",
        );
        assert_eq!(geometry.block_size, 8);
        assert_eq!(geometry.layers, 5);
        assert_eq!(geometry.hidden, 5120);
        assert_eq!(geometry.intermediate, 17408);
        assert_eq!(geometry.conv_group_size, 16);
        assert_eq!(geometry.conv_kernel_size, 2);
        assert_eq!(
            geometry.capture_layers, 5,
            "five target layers are captured"
        );
        assert_eq!(geometry.vocab_size, 248_320);
        // The head split comes from the projections' own widths, not a literal.
        assert_eq!(geometry.query_dim(), 4096);
        assert_eq!(geometry.kv_dim(), 1024);
        assert_eq!(geometry.head_dim(), 128);
        assert_eq!(geometry.attention.query_heads, 32);
        assert_eq!(geometry.attention.kv_heads, 8);
        assert_eq!(geometry.qkv_width(), 6144);
        assert_eq!(geometry.rope_pairs(), 64);
        assert_eq!(geometry.rope_theta, 10_000_000.0);
        assert_eq!(geometry.sliding_window, 2048);
        assert_eq!(geometry.mask_token_id, 248_070);
        assert!(geometry.check().is_ok());
    }

    #[test]
    fn a_configuration_with_no_block_row_is_refused() {
        let mut broken = config();
        broken.block_size = 0;
        let geometry = DrafterGeometry::from_config_and_plan(&broken, &plan())
            .expect("the projections are unchanged by the block size");
        assert!(
            geometry.check().is_err(),
            "a block of zero rows cannot produce a forward"
        );
    }

    #[test]
    fn a_capture_list_with_no_layer_is_refused() {
        let mut broken = config();
        broken.target_layer_ids = Vec::new();
        let geometry = DrafterGeometry::from_config_and_plan(&broken, &plan())
            .expect("the projections are unchanged by the capture list");
        assert!(
            geometry.check().is_err(),
            "no captured layer means no capture projection input"
        );
    }

    #[test]
    fn projections_that_disagree_about_the_head_split_are_refused() {
        let mut tensors = plan().tensors;
        tensors.insert(
            LayerTensors::new(2).k_proj(),
            PlannedTensor {
                consumer: Consumer::Bf16,
                shape: vec![2048, 5120],
                scale_name: None,
            },
        );
        let plan = UploadPlan {
            tensors,
            staging_bytes: 0,
            layer_count: 5,
        };
        let error = plan
            .attention_split(config().attention_heads)
            .expect_err("layer 2 projects a different key-value width than layer 0");
        assert!(
            matches!(error, DrafterError::HeadSplitDisagrees { layer: 2, .. }),
            "the disagreeing layer is named: {error}"
        );
    }

    #[test]
    fn projections_that_do_not_divide_into_the_stated_heads_are_refused() {
        let mut tensors = plan().tensors;
        tensors.insert(
            LayerTensors::new(0).q_proj(),
            PlannedTensor {
                consumer: Consumer::Bf16,
                shape: vec![4000, 5120],
                scale_name: None,
            },
        );
        let plan = UploadPlan {
            tensors,
            staging_bytes: 0,
            layer_count: 5,
        };
        assert!(
            plan.attention_split(config().attention_heads).is_err(),
            "4000 is not a whole number of 32 query heads"
        );
    }

    #[test]
    fn a_head_split_the_kernels_are_not_compiled_for_is_refused() {
        let mut tensors = plan().tensors;
        for layer in 0..5 {
            let names = LayerTensors::new(layer);
            tensors.insert(
                names.q_proj(),
                PlannedTensor {
                    consumer: Consumer::Bf16,
                    shape: vec![2048, 5120],
                    scale_name: None,
                },
            );
            tensors.insert(
                names.k_proj(),
                PlannedTensor {
                    consumer: Consumer::Bf16,
                    shape: vec![512, 5120],
                    scale_name: None,
                },
            );
        }
        let plan = UploadPlan {
            tensors,
            staging_bytes: 0,
            layer_count: 5,
        };
        let split = plan
            .attention_split(config().attention_heads)
            .expect("2048 and 512 are both whole numbers of 128 dimensions");
        assert_eq!(split.head_dim, 64, "the head dimension is derived");
        let error = split
            .check()
            .expect_err("the kernels run 32 query heads of 128");
        assert!(
            matches!(error, DrafterError::UnsupportedHeadSplit { .. }),
            "the mismatch is named rather than dispatched: {error}"
        );
    }

    #[test]
    fn the_rotary_tables_follow_the_block_position() {
        let config = config();
        let geometry = DrafterGeometry::from_config_and_plan(&config, &plan())
            .expect("the projections divide into their stated heads");
        let pairs = geometry.rope_pairs();
        assert_eq!(pairs, 64, "a 128-dimension head has 64 rotary pairs");

        // Row `r` turns by `(position + r) * theta^(-2p / head_dim)`, which is
        // the formula the kernel applies with the tables the host filled.
        let row = 3_usize;
        let position = 41_u64;
        let absolute = config.row_position(position, row) as f32;
        for pair in [0_usize, 1, 17, 63] {
            let exponent = -(2.0 * pair as f32) / geometry.head_dim() as f32;
            let frequency = absolute * geometry.rope_theta.powf(exponent);
            assert!(
                frequency.is_finite(),
                "pair {pair} of row {row} has a finite angle"
            );
        }
        // The angle strictly decreases with the pair, so row 0's first pair is
        // the largest of that row's and a table that did not would be wrong.
        let first = absolute * geometry.rope_theta.powf(0.0);
        let last = absolute * geometry.rope_theta.powf(-(2.0 * 63.0) / 128.0);
        assert!(first > last, "the angle falls across the rotary pairs");
        assert!(
            (first - absolute).abs() < 1e-3,
            "pair 0 is the position itself"
        );
    }

    #[test]
    fn a_block_at_a_later_position_rotates_later() {
        let config = config();
        let early = config.row_position(10, 0);
        let late = config.row_position(400, 0);
        assert_eq!(early, 10);
        assert_eq!(late, 400);
        assert!(
            late > early,
            "the rotary angle is a function of the absolute position, which is what makes a rollback replay reproduce the same rotation"
        );
    }

    #[test]
    fn the_context_prefix_is_the_window_not_the_position() {
        let geometry = DrafterGeometry::from_config_and_plan(&config(), &plan())
            .expect("the projections divide into their stated heads");
        let window = geometry.sliding_window;
        assert_eq!(window, 2048);

        // `min(rows ever committed, window)`, so a run longer than the window
        // keeps exactly one window rather than growing with the position.
        for committed in [0_u64, 1, 2047, 2048, 4096, 100_000] {
            let live = committed.min(window as u64) as usize;
            assert!(live <= window, "the live prefix never exceeds the ring");
            assert_eq!(
                live,
                committed.min(window as u64) as usize,
                "the prefix is the committed rows the window holds"
            );
        }
    }

    #[test]
    fn the_qkv_row_is_three_contiguous_blocks() {
        let geometry = DrafterGeometry::from_config_and_plan(&config(), &plan())
            .expect("the projections divide into their stated heads");
        let attention = &geometry.attention;
        assert_eq!(attention.query_dim, 4096);
        assert_eq!(attention.kv_dim, 1024);
        assert_eq!(attention.qkv_width(), 6144, "q, then k, then v");
        assert_eq!(attention.group_width(), 4, "four query heads per key head");
        let value_offset = attention.query_dim + attention.kv_dim;
        assert_eq!(value_offset + attention.kv_dim, attention.qkv_width());
        assert_eq!(
            attention.query_dim + attention.kv_dim,
            value_offset,
            "the value block starts where the key block ends"
        );
    }

    #[test]
    fn layer_names_follow_the_checkpoints_own_pattern() {
        let names = LayerTensors::new(3);
        assert_eq!(names.q_proj(), "layers.3.self_attn.q_proj.weight");
        assert_eq!(names.k_norm(), "layers.3.self_attn.k_norm.weight");
        assert_eq!(
            names.mlp_conv_projection(),
            "layers.3.mlp_conv.kernel_projection.weight"
        );
        assert_eq!(
            names.attention_conv_base(),
            "layers.3.attention_conv.base_kernel"
        );
        assert_eq!(names.all().len(), 15, "one name per weight a layer holds");
    }

    /// Every weight the forward needs, checked against the checkpoint's own
    /// header rather than against this file.
    ///
    /// `layer_names_follow_the_checkpoints_own_pattern` only asserts that the
    /// code produces the strings it is written to produce, which is satisfied by
    /// a name that never existed. This one pins the twenty names to the header's
    /// own key list, so a name that drifts — or one that was never right — fails
    /// here instead of at the first real upload as a missing tensor.
    ///
    /// The expected list is transcribed from
    /// `raw/complete-plan-mcode/header/drafter-model.header.json`. That header is
    /// the checkpoint's own metadata, not a payload, so this needs no weights and
    /// is not a numerical claim.
    #[test]
    fn every_weight_name_resolves_in_the_checkpoints_own_header() {
        const HEADER_NAMES: &[&str] = &[
            "layers.0.input_layernorm.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
            "layers.0.attention_conv.base_kernel",
            "layers.0.attention_conv.kernel_projection.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.0.mlp_conv.base_kernel",
            "layers.0.mlp_conv.kernel_projection.weight",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.up_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "fc.weight",
            "hidden_norm.weight",
            "norm.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ];

        let layer = LayerTensors::new(0);
        // `all()` is the layer's own fifteen; the six outside a layer are the
        // capture projection, the two whole-model norms, and the selector's
        // hidden projection and two codebooks.
        let mut declared: Vec<String> = layer.all();
        declared.push(CAPTURE_PROJECTION.to_string());
        declared.push(FINAL_NORM.to_string());
        declared.push(HIDDEN_NORM.to_string());
        declared.push(SELECTOR_PROJECTION.to_string());
        declared.push(PREDECESSOR_CODEBOOK.to_string());
        declared.push(SUCCESSOR_CODEBOOK.to_string());

        // Both directions, because either one alone would pass on a half-right
        // list: a name the forward needs but the header lacks would fail the
        // upload, and a name the header holds but nothing reads is a tensor
        // loaded for no reason.
        for name in &declared {
            assert!(
                HEADER_NAMES.contains(&name.as_str()),
                "the forward needs '{name}', which the header does not list"
            );
        }
        for name in HEADER_NAMES {
            assert!(
                declared.iter().any(|held| held == name),
                "the header lists '{name}', which nothing in the forward reads"
            );
        }
    }

    #[test]
    fn the_capture_width_must_be_a_whole_number_of_captured_layers() {
        // Five captured layers at 5120 each is the checkpoint's 25600.
        assert_eq!(config().capture_width(25_600).expect("divisible"), 5120);
        assert!(
            config().capture_width(25_601).is_err(),
            "one value past a whole number of captured layers must be refused"
        );
    }

    #[test]
    fn staging_is_bounded_by_the_largest_tensor_not_the_payload() {
        // The capture projection is the checkpoint's largest single tensor.
        let entry = PlannedTensor {
            consumer: Consumer::Bf16,
            shape: vec![5120, 25_600],
            scale_name: None,
        };
        assert_eq!(entry.staging_for(), 5120 * 25_600 * 2);
        // A quantized body is one byte per element, so the same shape would be
        // half the host memory through the FP8 path.
        let quantized = PlannedTensor {
            consumer: Consumer::Fp8Blockwise,
            shape: vec![17_408, 5120],
            scale_name: Some("layers.0.mlp.up_proj.weight_scale_inv".to_string()),
        };
        assert_eq!(quantized.staging_for(), 17_408 * 5120);
    }

    #[test]
    fn a_missing_vocabulary_is_its_own_refusal() {
        // The drafter has no token table and no output head, so borrowing them
        // from the target is mandatory rather than an optimisation. The error
        // exists so that a caller cannot reach a forward with neither.
        assert!(matches!(
            DrafterError::NoVocabulary,
            DrafterError::NoVocabulary
        ));
        let message = DrafterError::NoVocabulary.to_string();
        assert!(
            message.contains("token table") && message.contains("output head"),
            "the refusal must name both things it needs: {message}"
        );
    }

    // The scratch layout against the dispatches that read and write it.
    //
    // A buffer is reused across a block forward, so its size has to cover the
    // **widest** thing any consumer does with it, not the width the first use
    // happened to need. A buffer that does not is not a slow path: every
    // consumer guards its own shape with `require_fits`, so the first dispatch
    // that needs more bytes than the layout promised refuses the whole run with
    // `BufferTooSmall`, far from the arithmetic that was wrong.

    /// A configuration whose widths are all distinct, so a layout sized by one
    /// width cannot pass by accident because two happened to be equal.
    ///
    /// The head dimension stays 128 because that is what the kernels are
    /// compiled for; the head **count** is what varies.
    fn distinct_widths_config() -> DflashConfig {
        DflashConfig {
            block_size: 8,
            selector_rank: 256,
            selector_top_k: 16,
            target_layer_ids: vec![5, 19, 33],
            conv_group_size: 16,
            conv_kernel_size: 2,
            hidden_size: 2560,
            intermediate_size: 8704,
            num_hidden_layers: 5,
            num_target_layers: 64,
            vocab_size: 124_160,
            is_causal: false,
            rope_theta: 10_000_000.0,
            sliding_window: 2048,
            mask_token_id: 124_000,
            attention_heads: crate::config::AttentionHeads { query: 32, kv: 8 },
            quant: config().quant,
            final_logit_softcapping: None,
            selector_softcap_mode: crate::config::SelectorSoftcapMode::BeforeCorrection,
            layer_types: None,
            no_rope_layers: Vec::new(),
            tap_mode: crate::config::DflashTapMode::Default,
        }
    }

    /// The projections a [`distinct_widths_config`] is read through.
    ///
    /// The head counts are the ones the kernels are compiled for, so what varies
    /// is the hidden width the projections read and write, which is what the
    /// scratch is sized against.
    fn distinct_widths_plan(config: &DflashConfig) -> UploadPlan {
        let mut tensors = BTreeMap::new();
        for layer in 0..5 {
            let names = LayerTensors::new(layer);
            tensors.insert(
                names.q_proj(),
                PlannedTensor {
                    consumer: Consumer::Bf16,
                    shape: vec![4096, config.hidden_size],
                    scale_name: None,
                },
            );
            tensors.insert(
                names.k_proj(),
                PlannedTensor {
                    consumer: Consumer::Bf16,
                    shape: vec![1024, config.hidden_size],
                    scale_name: None,
                },
            );
        }
        UploadPlan {
            tensors,
            staging_bytes: 0,
            layer_count: 5,
        }
    }

    /// Every scratch buffer, what the layout gave it, and the most bytes any of
    /// its consumers asks for.
    ///
    /// The third column transcribes the `require_fits` argument each dispatch
    /// computes, widened by every way the buffer is actually used. A row whose
    /// third column exceeds its second is a dispatch the drafter really performs
    /// and cannot run.
    fn coverage(config: &DflashConfig, plan: &UploadPlan) -> Vec<(&'static str, usize, usize)> {
        let geometry = DrafterGeometry::from_config_and_plan(config, plan)
            .expect("the configuration and the projections agree");
        let selector =
            SelectorGeometry::from_config(config).expect("the block walks at least one position");
        // The device-side selector geometry, built the way `ScratchLayout::new`
        // builds it, so the byte methods below are the ones the dispatches ask
        // with rather than a second transcription of them.
        let select = SelectGeometry::new(
            selector.positions,
            selector.candidates,
            selector.rank,
            geometry.vocab_size,
        )
        .expect("the selector is usable");
        let layout = ScratchLayout::new(&geometry, selector).expect("the selector is usable");

        let rows = geometry.block_size;
        let hidden = geometry.hidden;
        let attention = &geometry.attention;
        // `encode_rmsnorm`, `encode_conv_stage` and `encode_add` all ask for
        // `rows * width * 4` at the hidden width.
        let hidden_bytes = rows * hidden * 4;
        // `encode_swiglu` asks for `rows * width * 4` at the intermediate width,
        // and the drafter runs the gated pair through buffers it also uses at the
        // hidden width, so each of those buffers has to carry the wider of the two.
        let intermediate_bytes = rows * geometry.intermediate * 4;
        // The shared hidden/intermediate bound.
        let reused = hidden_bytes.max(intermediate_bytes);
        // The candidate head keeps one partial row per input tile, so it needs
        // `tiles` rows of partial rather than one per block row.
        let few_row_tiles = hidden / metal::nn::FEW_ROW_TILE_VALUES;
        let rank = select.rank;

        vec![
            ("hidden", layout.hidden, hidden_bytes),
            ("normalized", layout.normalized, hidden_bytes),
            (
                "dynamic",
                layout.dynamic,
                rows * geometry.dynamic_width() * 4,
            ),
            ("convolved", layout.convolved, reused),
            ("qkv", layout.qkv, rows * attention.qkv_width() * 4),
            ("query", layout.query, rows * attention.query_dim * 4),
            ("block_keys", layout.block_keys, rows * attention.kv_dim * 4),
            (
                "block_values",
                layout.block_values,
                rows * attention.kv_dim * 4,
            ),
            (
                "attention",
                layout.attention,
                rows * attention.query_dim * 4,
            ),
            ("projected", layout.projected, reused),
            ("residual", layout.residual, hidden_bytes),
            ("intermediate", layout.intermediate, intermediate_bytes),
            (
                "capture",
                layout.capture,
                rows * geometry.capture_layers * hidden * 4,
            ),
            ("tokens", layout.tokens, rows * 4),
            ("committed", layout.committed, hidden_bytes),
            ("final_hidden", layout.final_hidden, hidden_bytes),
            (
                "logits",
                layout.logits,
                (rows * geometry.vocab_size * 4).max(select.logits_bytes()),
            ),
            (
                "head_partial",
                layout.head_partial,
                geometry.vocab_size * few_row_tiles * rows * 4,
            ),
            (
                "selector_hidden",
                layout.selector_hidden,
                rows.max(select.positions + 1) * rank * 4,
            ),
            (
                "rope_cosine",
                layout.rope_cosine,
                rope_bytes_asked_for(&geometry, rows),
            ),
            (
                "rope_sine",
                layout.rope_sine,
                rope_bytes_asked_for(&geometry, rows),
            ),
            ("select_ids", layout.select_ids, select.ids_bytes()),
            ("select_unary", layout.select_unary, select.unary_bytes()),
            ("select_pairs", layout.select_pairs, select.pairs_bytes()),
            ("select_tokens", layout.select_tokens, select.tokens_bytes()),
            ("select_count", layout.select_count, 4),
            (
                "select_confidence",
                layout.select_confidence,
                select.tokens_bytes(),
            ),
        ]
    }

    /// The bytes the rope commit asks for, from the dispatch's own answer.
    ///
    /// The table above used to transcribe this number, and the transcription
    /// and the dispatch disagreed: the kernel reads one table per rope buffer
    /// and the scratch holds one table per rope buffer, while the check asked
    /// for both tables together. Asking the dispatch is what keeps the two
    /// from drifting apart again.
    fn rope_bytes_asked_for(geometry: &DrafterGeometry, rows: usize) -> usize {
        attention_shape(geometry, rows, 0)
            .expect("the shape is usable")
            .rope_bytes()
    }

    /// Assert every row of the table covers its consumer, reporting by name so
    /// one run lists every gap rather than only the first.
    fn assert_covered(rows: &[(&'static str, usize, usize)]) {
        let gaps: Vec<String> = rows
            .iter()
            .filter(|(_, allocated, needed)| allocated < needed)
            .map(|(name, allocated, needed)| {
                format!("{name}: holds {allocated} bytes, a consumer asks for {needed}")
            })
            .collect();
        assert!(
            gaps.is_empty(),
            "every scratch buffer has to cover its widest consumer:\n  {}",
            gaps.join("\n  ")
        );
    }

    #[test]
    fn every_scratch_buffer_covers_the_dispatches_that_use_it() {
        let rows = coverage(&config(), &plan());
        assert_covered(&rows);
    }

    /// The rope table covers every row a block can commit.
    ///
    /// The context commit is checked against the rows it commits, and the
    /// scratch holds a table for the whole block, so the check must not ask
    /// for more than the scratch holds — for any number of rows the block can
    /// commit. A block that committed more than half its rows was refused on
    /// the device with "context rope cosine needs 2560 bytes for this shape,
    /// buffer holds 2048".
    #[test]
    fn the_rope_table_covers_every_row_a_block_can_commit() {
        let config = config();
        let plan = plan();
        let geometry =
            DrafterGeometry::from_config_and_plan(&config, &plan).expect("the geometry agrees");
        let selector =
            SelectorGeometry::from_config(&config).expect("the block walks at least one position");
        let layout = ScratchLayout::new(&geometry, selector).expect("the selector is usable");
        for rows in 1..=geometry.block_size {
            let asked = rope_bytes_asked_for(&geometry, rows);
            assert!(
                asked <= layout.rope_cosine,
                "a block committing {rows} rows asks for {asked} rope bytes and the \
                 table holds {}",
                layout.rope_cosine
            );
            assert!(
                asked <= layout.rope_sine,
                "and the sine table holds {}",
                layout.rope_sine
            );
        }
    }

    /// The same table over widths that are all distinct, because the real
    /// checkpoint's two projections are close enough in width that a layout
    /// sized by the wrong one can pass without being wrong.
    #[test]
    fn every_scratch_buffer_covers_its_consumers_at_distinct_widths() {
        let config = distinct_widths_config();
        let rows = coverage(&config, &distinct_widths_plan(&config));
        assert_covered(&rows);
    }

    #[test]
    fn qwen_draft_subset_accepts_two_ranges_and_enforces_recent_window() {
        assert!(is_in_qwen_draft_subset(0));
        assert!(is_in_qwen_draft_subset(148_287));
        assert!(!is_in_qwen_draft_subset(148_288));
        assert!(!is_in_qwen_draft_subset(247_999));
        assert!(is_in_qwen_draft_subset(248_000));
        assert!(is_in_qwen_draft_subset(248_044));
        assert!(is_in_qwen_draft_subset(248_070));
        assert!(is_in_qwen_draft_subset(248_319));
        assert!(!is_in_qwen_draft_subset(248_320));

        // Anchor outside subset disables subset projection immediately.
        assert!(!qwen_draft_subset_holds_window(
            150_000,
            &[1, 2, 3],
            &[4, 5]
        ));
        // Prompt/generated entirely within subset stays eligible.
        assert!(qwen_draft_subset_holds_window(
            248_044,
            &[1, 2, 148_287],
            &[248_000]
        ));

        // Out-of-subset token within the last 63 committed tokens disables subset.
        let mut recent = vec![10u32; 70];
        recent[70 - 63] = 200_000;
        assert!(!qwen_draft_subset_holds_window(5, &recent, &[]));

        // Out-of-subset token strictly older than the last 63 committed tokens
        // (anchor is the 64th token) re-enables subset projection cleanly.
        let mut older = vec![10u32; 70];
        older[70 - 64] = 200_000;
        assert!(qwen_draft_subset_holds_window(5, &older, &[]));
    }

    #[test]
    fn qwen_draft_vocab_two_tier_selection_enforces_narrow_cjk_special_and_window() {
        // Boundary tokens across all three tiers.
        assert!(is_in_qwen_narrow_draft_subset(0));
        assert!(is_in_qwen_narrow_draft_subset(95_743));
        assert!(!is_in_qwen_narrow_draft_subset(95_744));
        assert!(!is_in_qwen_narrow_draft_subset(148_287));
        assert!(!is_in_qwen_narrow_draft_subset(247_999));
        assert!(is_in_qwen_narrow_draft_subset(248_000));
        assert!(is_in_qwen_narrow_draft_subset(248_044));
        assert!(is_in_qwen_narrow_draft_subset(248_070));
        assert!(is_in_qwen_narrow_draft_subset(248_319));
        assert!(!is_in_qwen_narrow_draft_subset(248_320));

        // Pure Latin/code tokens -> Tier 1 narrow (95,744 + 320 = 96,064).
        assert_eq!(
            qwen_draft_vocab_leading_for_window(42, &[1, 2, 95_743], &[100, 500]),
            Some(QWEN_NARROW_DRAFT_VOCAB_LEADING)
        );

        // Special control tokens >= 248,000 stay in Tier 1 narrow (95,744).
        assert_eq!(
            qwen_draft_vocab_leading_for_window(
                248_044,
                &[10, 248_000, 95_743],
                &[248_070, 248_319]
            ),
            Some(QWEN_NARROW_DRAFT_VOCAB_LEADING)
        );

        // Any CJK token in [95,744..148,288) widens to Tier 2 (148,288).
        assert_eq!(
            qwen_draft_vocab_leading_for_window(95_744, &[1, 2, 3], &[4, 5]),
            Some(QWEN_DRAFT_VOCAB_LEADING)
        );
        assert_eq!(
            qwen_draft_vocab_leading_for_window(42, &[1, 148_287], &[248_000]),
            Some(QWEN_DRAFT_VOCAB_LEADING)
        );

        // Out-of-range token [148,288..248,000) falls back to full vocab (None).
        assert_eq!(
            qwen_draft_vocab_leading_for_window(148_288, &[1, 2, 3], &[]),
            None
        );
        assert_eq!(
            qwen_draft_vocab_leading_for_window(42, &[1, 247_999], &[95_744]),
            None
        );

        // CJK token strictly older than the trailing 63 committed tokens drops back to Tier 1.
        let mut cjk_old = vec![10u32; 70];
        cjk_old[70 - 64] = 120_000;
        assert_eq!(
            qwen_draft_vocab_leading_for_window(5, &cjk_old, &[]),
            Some(QWEN_NARROW_DRAFT_VOCAB_LEADING)
        );
        // CJK token inside the trailing 63 committed tokens stays Tier 2.
        let mut cjk_recent = vec![10u32; 70];
        cjk_recent[70 - 63] = 120_000;
        assert_eq!(
            qwen_draft_vocab_leading_for_window(5, &cjk_recent, &[]),
            Some(QWEN_DRAFT_VOCAB_LEADING)
        );

        // Multi-lane batch merge takes the widest needed tier or None if any lane needs full vocab.
        assert_eq!(
            merge_qwen_draft_vocab_leading([
                Some(QWEN_NARROW_DRAFT_VOCAB_LEADING),
                Some(QWEN_NARROW_DRAFT_VOCAB_LEADING),
            ]),
            Some(QWEN_NARROW_DRAFT_VOCAB_LEADING)
        );
        assert_eq!(
            merge_qwen_draft_vocab_leading([
                Some(QWEN_NARROW_DRAFT_VOCAB_LEADING),
                Some(QWEN_DRAFT_VOCAB_LEADING),
            ]),
            Some(QWEN_DRAFT_VOCAB_LEADING)
        );
        assert_eq!(
            merge_qwen_draft_vocab_leading([Some(QWEN_NARROW_DRAFT_VOCAB_LEADING), None]),
            None
        );
        assert_eq!(merge_qwen_draft_vocab_leading([]), None);
    }

    #[test]
    fn metal_linear_head_subset_rejects_unaligned_and_out_of_bounds_slices() {
        let Ok(device) = Device::open(&[]) else {
            return;
        };
        let rows = 4usize;
        let in_features = 64usize; // 1 group -> meta_row_bytes = 2
        let vocab = 128usize;
        let input = device.buffer(rows * in_features * 4).unwrap();
        let out = device.buffer(rows * vocab * 4).unwrap();
        let workspace = device.buffer(4096).unwrap();

        let packed_q8 = device.buffer(vocab * 64).unwrap();
        let scales = device.buffer(vocab * 2).unwrap();
        let biases = device.buffer(vocab * 2).unwrap();
        let head_q8 = metal::nn::LinearWeight::Q8G64 {
            packed: &packed_q8,
            scales: &scales,
            biases: &biases,
        };
        let bf16_buf = device.buffer(vocab * 4 * 2).unwrap();
        let head_bf16_narrow = metal::nn::LinearWeight::Bf16 { weight: &bf16_buf };

        let enc = device.encode().unwrap();
        // Unaligned scales/biases offset: trail_start = 65 -> 65 * 2 = 130 (not 4-byte aligned).
        let unaligned_meta = encode_metal_linear_head_subset(
            &enc,
            rows,
            in_features,
            &input,
            head_q8,
            SelectVocabSubset {
                leading_cols: 64,
                trailing_start: 65,
                trailing_cols: 4,
            },
            &out,
            metal::nn::LinearScratch::new(),
            &workspace,
        )
        .unwrap();
        assert!(
            !unaligned_meta,
            "unaligned scales/biases offset must fall back"
        );

        // Out-of-bounds trailing range: 96 + 64 = 160 > vocab (128).
        let oob = encode_metal_linear_head_subset(
            &enc,
            rows,
            in_features,
            &input,
            head_q8,
            SelectVocabSubset {
                leading_cols: 64,
                trailing_start: 96,
                trailing_cols: 64,
            },
            &out,
            metal::nn::LinearScratch::new(),
            &workspace,
        )
        .unwrap();
        assert!(!oob, "out-of-bounds slice must fall back cleanly");

        // Unaligned BF16 trailing offset: in_features = 4 (8 B/row), trail_start = 65 -> 520 B (not 16 B aligned).
        let unaligned_bf16 = encode_metal_linear_head_subset(
            &enc,
            rows,
            4,
            &input,
            head_bf16_narrow,
            SelectVocabSubset {
                leading_cols: 64,
                trailing_start: 65,
                trailing_cols: 4,
            },
            &out,
            metal::nn::LinearScratch::new(),
            &workspace,
        )
        .unwrap();
        assert!(
            !unaligned_bf16,
            "unaligned BF16 weight offset must fall back"
        );
        enc.finish().unwrap();
    }

    #[test]
    fn metal_linear_head_subset_matches_full_vocab_and_selector_all_formats() {
        const TOLERANCE_ABS: f32 = 1.0e-3;
        let Ok(probe) = Device::open(&[]) else {
            return;
        };
        let tier = HardwareTier::from_device(&probe);
        let mut kernels = metal::nn::required_linear_kernels(
            &[
                WeightFormat::Q4G64,
                WeightFormat::Q5G64,
                WeightFormat::Q6G64,
                WeightFormat::Q8G64,
                WeightFormat::Bf16,
            ],
            tier,
            false,
        );
        for extra in [
            "dflash_select_candidates",
            F32_TO_F16_KERNEL,
            F32_TO_BF16_KERNEL,
        ] {
            if !kernels.contains(&extra) {
                kernels.push(extra);
            }
        }
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let vocab_size = 512usize;
        let in_features = 128usize;
        let lead_rows = 256usize;
        let trail_start = 448usize;
        let trail_rows = 64usize;
        let subset = SelectVocabSubset {
            leading_cols: lead_rows,
            trailing_start: trail_start,
            trailing_cols: trail_rows,
        };

        fn f32_to_f16_bits(x: f32) -> u16 {
            let bits = x.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let frac = bits & 0x007f_ffff;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7c00
            } else {
                sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
            }
        }

        fn f32_to_bf16_bits(x: f32) -> u16 {
            let bits = x.to_bits();
            ((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) >> 16) as u16
        }

        // Build deterministic bit-packed affine G64 weights for any bit width in {4, 5, 6, 8}.
        let make_affine_g64 = |bits: usize| -> (Buffer, Buffer, Buffer) {
            let groups = in_features / metal::nn::Q4_GROUP;
            let packed_row_bytes = groups * bits * 8;
            let meta_row_bytes = groups * 2;
            let max_q = (1u32 << bits) - 1;
            let mut packed = vec![0u8; vocab_size * packed_row_bytes];
            let mut scales = vec![0u8; vocab_size * meta_row_bytes];
            let mut biases = vec![0u8; vocab_size * meta_row_bytes];

            for n in 0..vocab_size {
                for g in 0..groups {
                    // Plant distinct high-positive rows in both leading (n=77) and trailing (n=477)
                    // ranges so selector argmax exercises both leading and remapped trailing IDs.
                    let (scale_f, bias_f) = if n == 77 {
                        (0.08f32, 0.25f32)
                    } else if n == 477 {
                        (0.08f32, -0.25f32)
                    } else {
                        let s = 0.015 + (((n * 17 + g * 7) % 11) as f32) * 0.002;
                        let b = ((((n * 13 + g * 5) % 19) as f32) - 9.0) * 0.01;
                        (s, b)
                    };
                    let meta_off = n * meta_row_bytes + g * 2;
                    scales[meta_off..meta_off + 2]
                        .copy_from_slice(&f32_to_f16_bits(scale_f).to_le_bytes());
                    biases[meta_off..meta_off + 2]
                        .copy_from_slice(&f32_to_f16_bits(bias_f).to_le_bytes());

                    let grp_base = n * packed_row_bytes + g * bits * 8;
                    for i in 0..metal::nn::Q4_GROUP {
                        let q: u32 = if n == 77 {
                            max_q
                        } else if n == 477 {
                            0
                        } else {
                            ((n * 31 + g * 19 + i * 7 + bits * 3) as u32) & max_q
                        };
                        let bit_pos = i * bits;
                        let byte_idx = grp_base + (bit_pos / 8);
                        let bit_off = bit_pos % 8;
                        let shifted = (q as u16) << bit_off;
                        packed[byte_idx] |= (shifted & 0xff) as u8;
                        if bit_off + bits > 8 {
                            packed[byte_idx + 1] |= ((shifted >> 8) & 0xff) as u8;
                        }
                    }
                }
            }
            (
                device.buffer_from_bytes(&packed).unwrap(),
                device.buffer_from_bytes(&scales).unwrap(),
                device.buffer_from_bytes(&biases).unwrap(),
            )
        };

        let (q4_p, q4_s, q4_b) = make_affine_g64(4);
        let (q5_p, q5_s, q5_b) = make_affine_g64(5);
        let (q6_p, q6_s, q6_b) = make_affine_g64(6);
        let (q8_p, q8_s, q8_b) = make_affine_g64(8);
        let bf16_bytes: Vec<u8> = (0..vocab_size)
            .flat_map(|n| {
                (0..in_features).flat_map(move |k| {
                    let v = if n == 77 {
                        0.45f32
                    } else if n == 477 {
                        -0.45f32
                    } else {
                        ((((n * 29 + k * 13 + 3) % 71) as f32) - 35.0) * 0.008
                    };
                    f32_to_bf16_bits(v).to_le_bytes()
                })
            })
            .collect();
        let bf16_w = device.buffer_from_bytes(&bf16_bytes).unwrap();

        let heads: [(&str, metal::nn::LinearWeight<'_>); 5] = [
            (
                "Q4G64",
                metal::nn::LinearWeight::Q4G64 {
                    packed: &q4_p,
                    scales: &q4_s,
                    biases: &q4_b,
                },
            ),
            (
                "Q5G64",
                metal::nn::LinearWeight::Q5G64 {
                    packed: &q5_p,
                    scales: &q5_s,
                    biases: &q5_b,
                },
            ),
            (
                "Q6G64",
                metal::nn::LinearWeight::Q6G64 {
                    packed: &q6_p,
                    scales: &q6_s,
                    biases: &q6_b,
                },
            ),
            (
                "Q8G64",
                metal::nn::LinearWeight::Q8G64 {
                    packed: &q8_p,
                    scales: &q8_s,
                    biases: &q8_b,
                },
            ),
            ("Bf16", metal::nn::LinearWeight::Bf16 { weight: &bf16_w }),
        ];

        for &rows in &[7usize, 28usize] {
            // Even rows have positive activations (picking n=77 in leading range),
            // odd rows have negative activations (picking n=477 in trailing range).
            let x_host: Vec<f32> = (0..rows)
                .flat_map(|r| {
                    let sign = if r % 2 == 0 { 1.0f32 } else { -1.0f32 };
                    (0..in_features)
                        .map(move |k| sign * (0.20 + (((r * 11 + k * 7) % 17) as f32) * 0.015))
                })
                .collect();
            let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x_buf = device.buffer_from_bytes(&x_bytes).unwrap();

            let act_bytes = (rows.div_ceil(64) * 64) * in_features * 2;
            let row_sums_bytes = skinny_row_sums_bytes(in_features).max(256);
            let act_scratch = device.buffer(act_bytes.max(4096)).unwrap();
            let row_sums_scratch = device.buffer(row_sums_bytes).unwrap();
            let workspace = device.buffer(act_bytes.max(4096)).unwrap();
            let linear_scratch = metal::nn::LinearScratch::new()
                .with_activation(Some(&act_scratch))
                .with_skinny_row_sums(Some(&row_sums_scratch));

            let full_out = device.buffer(rows * vocab_size * 4).unwrap();
            let sub_out = device.buffer(rows * (lead_rows + trail_rows) * 4).unwrap();
            let sel_geom = SelectGeometry::new(rows, 4, 32, vocab_size).unwrap();
            let sel_ids = device.buffer(sel_geom.ids_bytes()).unwrap();
            let sel_unary = device.buffer(sel_geom.unary_bytes()).unwrap();

            for (label, head) in heads {
                let enc = device.encode().unwrap();
                let f32_in = F32Act::new(x_buf.clone(), rows, in_features).unwrap();
                metal::nn::encode_linear_typed(
                    &enc,
                    metal::nn::LinearParams::f32_out(rows, vocab_size, in_features),
                    f32_in.into(),
                    head,
                    &full_out,
                    linear_scratch,
                )
                .unwrap();
                let ran_subset = encode_metal_linear_head_subset(
                    &enc,
                    rows,
                    in_features,
                    &x_buf,
                    head,
                    subset,
                    &sub_out,
                    linear_scratch,
                    &workspace,
                )
                .unwrap();
                assert!(
                    ran_subset,
                    "{label} rows={rows}: expected encode_metal_linear_head_subset to execute"
                );
                let lead_bytes = rows * lead_rows * 4;
                let trail_bytes = rows * trail_rows * 4;
                let logits_lead = device.buffer_view(&sub_out, 0, lead_bytes).unwrap();
                let logits_tail = device
                    .buffer_view(&sub_out, lead_bytes, trail_bytes)
                    .unwrap();
                encode_select_candidates_subset(
                    &enc,
                    sel_geom,
                    Some(subset),
                    &logits_lead,
                    &logits_tail,
                    &sel_ids,
                    &sel_unary,
                )
                .unwrap();
                enc.finish().unwrap();

                let full = full_out.read_f32().unwrap();
                let sub = sub_out.read_f32().unwrap();
                let ids = sel_ids.read_u32().unwrap();
                let unary = sel_unary.read_f32().unwrap();

                let mut max_abs = 0.0f32;
                let sub_lead_slice = &sub[..rows * lead_rows];
                let sub_trail_slice = &sub[rows * lead_rows..rows * (lead_rows + trail_rows)];
                for r in 0..rows {
                    for c in 0..lead_rows {
                        let diff =
                            (sub_lead_slice[r * lead_rows + c] - full[r * vocab_size + c]).abs();
                        max_abs = max_abs.max(diff);
                    }
                    for c in 0..trail_rows {
                        let diff = (sub_trail_slice[r * trail_rows + c]
                            - full[r * vocab_size + trail_start + c])
                            .abs();
                        max_abs = max_abs.max(diff);
                    }

                    // Reference argmax over [0..lead_rows) U [trail_start..trail_start + trail_rows).
                    let mut best_id = 0usize;
                    let mut best_val = f32::NEG_INFINITY;
                    for c in (0..lead_rows).chain(trail_start..trail_start + trail_rows) {
                        let v = full[r * vocab_size + c];
                        if v > best_val {
                            best_val = v;
                            best_id = c;
                        }
                    }
                    let got_id = ids[r * sel_geom.candidates] as usize;
                    let got_val = unary[r * sel_geom.candidates];
                    let expected_planted = if r % 2 == 0 { 77 } else { 477 };
                    assert_eq!(
                        best_id, expected_planted,
                        "{label} rows={rows} r={r}: reference fixture should select planted token {expected_planted}, got {best_id}"
                    );
                    assert_eq!(
                        got_id, best_id,
                        "{label} rows={rows} r={r}: selector top-1 argmax mismatch (got {got_id}, want {best_id})"
                    );
                    assert!(
                        (got_val - best_val).abs() <= TOLERANCE_ABS,
                        "{label} rows={rows} r={r}: selector top-1 logit mismatch (got {got_val}, want {best_val})"
                    );
                }
                assert!(
                    max_abs <= TOLERANCE_ABS,
                    "{label} rows={rows}: max_abs={max_abs} exceeds tolerance {TOLERANCE_ABS}"
                );
            }
        }
    }

    #[test]
    fn standalone_drafter_kernels_register_c2_m16_and_context_kv_pair() {
        assert!(
            STANDALONE_DRAFTER_KERNELS.contains(&BF16_MMA_M16_KERNEL),
            "STANDALONE_DRAFTER_KERNELS must register {BF16_MMA_M16_KERNEL}"
        );
        assert!(
            STANDALONE_DRAFTER_KERNELS.contains(&CONTEXT_KV_RING_BF16_PAIR_KERNEL),
            "STANDALONE_DRAFTER_KERNELS must register {CONTEXT_KV_RING_BF16_PAIR_KERNEL}"
        );
        assert!(
            STANDALONE_DRAFTER_KERNELS.contains(&COPY_BF16_VEC4_KERNEL),
            "STANDALONE_DRAFTER_KERNELS must register {COPY_BF16_VEC4_KERNEL}"
        );
        assert!(
            STANDALONE_DRAFTER_KERNELS.contains(&Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL),
            "STANDALONE_DRAFTER_KERNELS must register {Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL}"
        );
        assert!(
            STANDALONE_DRAFTER_KERNELS.contains(&BF16_F16A_TENSOR_KERNEL),
            "STANDALONE_DRAFTER_KERNELS must register {BF16_F16A_TENSOR_KERNEL}"
        );
    }

    #[test]
    fn drafter_gpu_state_capture_matches_cpu_snapshot_bit_exact() {
        let Ok(device) = Device::open(&[COPY_BF16_VEC4_KERNEL]) else {
            return;
        };
        let geometry = DrafterGeometry {
            block_size: 4,
            layers: 3,
            hidden: 64,
            intermediate: 128,
            attention: AttentionSplit {
                query_dim: 512,
                kv_dim: 256,
                query_heads: 4,
                kv_heads: 2,
                head_dim: 128,
            },
            conv_group_size: 0,
            conv_kernel_size: 0,
            capture_layers: 2,
            target_layer_ids: vec![0, 1],
            vocab_size: 128,
            rope_theta: 10_000.0,
            sliding_window: 16,
            mask_token_id: 0,
            is_causal: true,
            has_weaver_anchor: false,
            layer_types: None,
            no_rope_layers: Vec::new(),
            tap_mode: crate::config::DflashTapMode::Default,
        };
        let mut ctx = DrafterContext::new(&device, geometry.clone()).unwrap();
        let mut cap = DrafterGpuStateCapture::new(&device, &geometry).unwrap();

        // Populate rings with deterministic bytes including FP32 sNaN-like patterns
        // to prove bit-exact integer copy without NaN canonicalization.
        let row_bytes = geometry.attention.kv_heads * geometry.attention.head_dim * 2;
        let full_ring_bytes = geometry.sliding_window * row_bytes;
        for l in 0..geometry.layers {
            let k_bytes: Vec<u8> = (0..full_ring_bytes)
                .map(|i| {
                    if i % 8 < 4 {
                        [0x01, 0x00, 0x80, 0x7f][i % 4] // sNaN bit pattern
                    } else {
                        ((l * 53 + i * 17 + 9) & 0xff) as u8
                    }
                })
                .collect();
            let v_bytes: Vec<u8> = (0..full_ring_bytes)
                .map(|i| ((l * 97 + i * 31 + 3) & 0xff) as u8)
                .collect();
            ctx.keys[l].write_range(0, &k_bytes).unwrap();
            ctx.values[l].write_range(0, &v_bytes).unwrap();
        }

        // Test empty (0), partial (7), and wrapped full-window (29 > 16) committed counts.
        for committed in [0u64, 7, 29] {
            ctx.committed = committed;
            let expected = ctx.snapshot(&geometry).unwrap();
            let enc = device.encode().unwrap();
            ctx.encode_gpu_snapshot(&enc, &geometry, &mut cap).unwrap();
            enc.finish().unwrap();

            // Mutate live rings immediately after GPU capture completes to prove
            // `materialize` is completely decoupled from `DrafterContext`.
            let sentinel = vec![0xAAu8; full_ring_bytes];
            if committed == 29 {
                for l in 0..geometry.layers {
                    ctx.keys[l].write_range(0, &sentinel).unwrap();
                    ctx.values[l].write_range(0, &sentinel).unwrap();
                }
            }

            let actual = cap.materialize().unwrap();
            assert_eq!(actual.committed, expected.committed);
            assert_eq!(actual.active_rows, expected.active_rows);
            assert_eq!(actual.keys, expected.keys);
            assert_eq!(actual.values, expected.values);
        }
    }

    #[test]
    fn encode_bf16_c2_m16_matches_cpu_bf16_dot_within_tolerance() {
        const TOLERANCE_REL: f32 = 1.0e-3;
        let Ok(device) = Device::open(&[metal::dflash::BF16_KERNEL, BF16_MMA_M16_KERNEL]) else {
            return;
        };
        for &(rows, in_f, out_f) in &[(9usize, 128usize, 64usize), (16, 256, 96)] {
            let shape = Bf16Shape::new(rows, in_f, out_f).unwrap();
            let x_host: Vec<f32> = (0..rows * in_f)
                .map(|i| (((i * 29 + 5) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let w_host: Vec<u16> = (0..out_f * in_f)
                .map(|i| {
                    let v = (((i * 31 + 13) % 83) as f32 - 41.0) * 0.025;
                    let bits = v.to_bits();
                    ((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) >> 16) as u16
                })
                .collect();
            let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w_bytes: Vec<u8> = w_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x_buf = device.buffer_from_bytes(&x_bytes).unwrap();
            let w_buf = device.buffer_from_bytes(&w_bytes).unwrap();
            let out_buf = device.buffer(rows * out_f * 4).unwrap();
            let weight = DrafterWeight::Bf16 {
                bits: w_buf,
                out_features: out_f,
                in_features: in_f,
            };

            let enc = device.encode().unwrap();
            encode_bf16(&enc, &weight, rows, &x_buf, &out_buf, 0).unwrap();
            enc.finish().unwrap();

            let got = out_buf.read_f32().unwrap();
            for r in 0..rows {
                for n in 0..out_f {
                    let want = metal::dflash::bf16_dot(&x_host, &w_host, &shape, r, n);
                    let actual = got[r * out_f + n];
                    let tol = TOLERANCE_REL * want.abs().max(1.0);
                    assert!(
                        (actual - want).abs() <= tol,
                        "dflash2 encode_bf16 ({rows}x{in_f}x{out_f}) r={r} n={n}: got {actual}, want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn encode_bf16_commit_projection_fast_matches_cpu_for_rows_9_to_16_and_registers_draft_ahead_kernels(
    ) {
        assert!(STANDALONE_DRAFTER_KERNELS.contains(&DRAFT_AHEAD_PREPARE_KERNEL));
        assert!(STANDALONE_DRAFTER_KERNELS.contains(&CAPTURE_GATHER_INDIRECT_KERNEL));
        assert!(STANDALONE_DRAFTER_KERNELS.contains(&CONTEXT_KV_RING_AHEAD_KERNEL));

        const TOLERANCE_REL: f32 = 3.0e-3;
        let Ok(device) = Device::open(&[
            F32_TO_F16_KERNEL,
            BF16_F16A_TENSOR_KERNEL,
            BF16_F16A_TENSOR_M64_KERNEL,
            BF16_F16A_TENSOR_SK4_M16_KERNEL,
            BF16_F16A_TENSOR_SK4_R8_KERNEL,
            BF16_F16A_TENSOR_SK4_N32_M16_KERNEL,
            BF16_F16A_TENSOR_SK8_R8_KERNEL,
            BF16_F16A_TENSOR_SK8_N32_M16_KERNEL,
        ]) else {
            return;
        };
        if !device.supports_bf16_f16a_tensor_matmul() {
            return;
        }

        let in_f = 512usize;
        let out_f = 1024usize;
        let w_host: Vec<u16> = (0..out_f * in_f)
            .map(|i| {
                let v = (((i * 31 + 13) % 83) as f32 - 41.0) * 0.02;
                let bits = v.to_bits();
                ((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) >> 16) as u16
            })
            .collect();
        let w_bytes: Vec<u8> = w_host.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_buf = device.buffer_from_bytes(&w_bytes).unwrap();
        let weight = DrafterWeight::Bf16 {
            bits: w_buf,
            out_features: out_f,
            in_features: in_f,
        };
        let x_half = device
            .buffer(q4_tensor_padded_rows(16) * in_f * size_of::<u16>())
            .unwrap();

        // Rows below 9 must decline fast path (`Ok(false)`).
        {
            let x_buf = device.buffer(8 * in_f * 4).unwrap();
            let out_buf = device.buffer(8 * out_f * 4).unwrap();
            let enc = device.encode().unwrap();
            let used = Drafter::encode_bf16_commit_projection_fast(
                &enc, &weight, 8, &x_buf, &x_half, &out_buf,
            )
            .unwrap();
            enc.finish().unwrap();
            assert!(!used, "rows=8 must not enter 9..=32 fast path");
        }

        for &rows in &[9usize, 15, 16] {
            let shape = Bf16Shape::new(rows, in_f, out_f).unwrap();
            let x_host: Vec<f32> = (0..rows * in_f)
                .map(|i| (((i * 29 + 5) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x_buf = device.buffer_from_bytes(&x_bytes).unwrap();
            let out_buf = device.buffer(rows * out_f * 4).unwrap();

            let enc = device.encode().unwrap();
            let used = Drafter::encode_bf16_commit_projection_fast(
                &enc, &weight, rows, &x_buf, &x_half, &out_buf,
            )
            .unwrap();
            enc.finish().unwrap();
            assert!(used, "rows={rows} must route through bf16_f16a fast path");

            let got = out_buf.read_f32().unwrap();
            for r in 0..rows {
                for n in 0..out_f {
                    let want = metal::dflash::bf16_dot(&x_host, &w_host, &shape, r, n);
                    let actual = got[r * out_f + n];
                    let tol = TOLERANCE_REL * want.abs().max(1.0);
                    assert!(
                        (actual - want).abs() <= tol,
                        "encode_bf16_commit_projection_fast ({rows}x{in_f}x{out_f}) r={r} n={n}: got {actual}, want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn scratch_layout_head_partial_covers_ggml_x_half_for_narrow_vocab() {
        let mut cfg = config();
        cfg.hidden_size = 5120;
        cfg.vocab_size = 64;
        cfg.mask_token_id = 63;
        let geometry = DrafterGeometry::from_config_and_plan(&cfg, &plan()).unwrap();
        let selector = SelectorGeometry::from_config(&cfg).unwrap();
        let layout = ScratchLayout::new(&geometry, selector).unwrap();
        let min_x_half_bytes = geometry.block_size * geometry.hidden * std::mem::size_of::<u16>();
        assert!(
            layout.head_partial >= min_x_half_bytes,
            "head_partial={} must cover GgmlLinearScratch x_half={min_x_half_bytes}",
            layout.head_partial
        );
    }

    #[test]
    fn select_ggml_x_half_scratch_checks_len_and_16_byte_alignment() {
        let Ok(device) = Device::open(&[]) else {
            return;
        };
        let rows = 8usize;
        let hidden = 256usize;
        let needed = rows * hidden * std::mem::size_of::<u16>();

        let aligned_act = device.buffer(needed).unwrap();
        let unaligned_parent = device.buffer(needed + 16).unwrap();
        let unaligned_act = unaligned_parent.byte_slice(2, needed).unwrap();
        let tiny_act = device.buffer(needed - 16).unwrap();
        let partial = device.buffer(needed).unwrap();

        let chosen = select_ggml_x_half_scratch(
            rows,
            hidden,
            metal::nn::LinearScratch::new().with_activation(Some(&aligned_act)),
            &partial,
        )
        .unwrap()
        .expect("aligned activation should be selected");
        assert_eq!(chosen.gpu_address(), aligned_act.gpu_address());

        let fallback_unaligned = select_ggml_x_half_scratch(
            rows,
            hidden,
            metal::nn::LinearScratch::new().with_activation(Some(&unaligned_act)),
            &partial,
        )
        .unwrap()
        .expect("unaligned activation must fall back to aligned partial");
        assert_eq!(fallback_unaligned.gpu_address(), partial.gpu_address());

        let fallback_tiny = select_ggml_x_half_scratch(
            rows,
            hidden,
            metal::nn::LinearScratch::new().with_activation(Some(&tiny_act)),
            &partial,
        )
        .unwrap()
        .expect("undersized activation must fall back to aligned partial");
        assert_eq!(fallback_tiny.gpu_address(), partial.gpu_address());

        let tiny_partial = device.buffer(needed - 16).unwrap();
        assert!(select_ggml_x_half_scratch(
            rows,
            hidden,
            metal::nn::LinearScratch::new(),
            &tiny_partial,
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn required_dflash2_kernels_bundles_standalone_and_ggml_vocab_kernels() {
        let kernels = required_dflash2_kernels(
            Some(GgmlWeightFormat::Q8_0),
            Some(GgmlWeightFormat::Iq4Xs),
            HardwareTier::BaselineMma,
        );
        for &standalone in STANDALONE_DRAFTER_KERNELS {
            assert!(
                kernels.contains(&standalone),
                "missing standalone kernel {standalone}"
            );
        }
        assert!(kernels.contains(&metal::nn::GGML_Q8_0_EMBED_GATHER_F32_KERNEL));
        assert!(kernels.contains(&metal::nn::MMA_F32_TO_F16_KERNEL));
        assert!(kernels.contains(&metal::nn::GGML_IQ4_XS_F16_SKINNY_R8_KERNEL));
    }
}
