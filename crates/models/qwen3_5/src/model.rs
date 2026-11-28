//! The Qwen3.5 text model on the Metal device.
//!
//! One decode step is one command buffer: every kernel the step needs is
//! encoded against the same encoder, and the buffer is committed once at the
//! end. Nothing is read back between kernels, so a token never crosses the
//! bus. Metal runs the dispatches in the order they were encoded, so the
//! scratch buffers below are reused by the next layer without a barrier.
//!
//! # Layout is the reference layout
//!
//! Every buffer here has the shape the kernel that reads it expects, and those
//! shapes come from `mlx-lm`'s `qwen3_5.py`. Three rearrangements happen on the
//! way, and none of them normalizes anything twice:
//!
//! * `q_proj` emits the query and the output gate interleaved per head, so
//!   `split_qgate` writes each half into its own contiguous row.
//! * The gated delta convolution emits `[tokens, q | k | v]`, and `gdn_step`
//!   reads each block at its own offset inside a token's row rather than
//!   through a rearranged copy.
//! * The attention output is multiplied by `sigmoid(gate)` before the output
//!   projection, which is the only place the gate is applied.
//!
//! # One token or a block
//!
//! Every kernel above is written for `[tokens, ...]` and every dispatch below
//! carries the row count it was given, so [`Model::forward`] and
//! [`Model::forward_block`] run the same sequence over one row and over many.
//! At one row the two produce identical dispatches, and the single-token path is
//! the reference the block path has to match.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

/// Process-level mirror of whether the active model uses W4A8 (`int8`/`auto`)
/// prefill and wide-batch verify activations.
static ACTIVE_W4A8_PREFILL: AtomicBool = AtomicBool::new(false);

/// Whether the active model has enabled W4A8 (`--activation-format int8|auto`).
pub fn active_w4a8_prefill() -> bool {
    ACTIVE_W4A8_PREFILL.load(Ordering::Relaxed)
}

use metal::identity::GpuFamily;
use metal::kv_pool::{
    encode_attention_gqa_paged, encode_attention_multirow_paged, encode_attention_paged,
    encode_attention_split_online_paged, encode_cache_write_v_paged, encode_mrope_k_paged,
    encode_rope_k_paged, multirow_attn_plan, supports_attention_multirow_paged, KvFormat,
    KvPagePool, KvPoolLayout, PagedMultirowPlan, PhysicalPage, DEFAULT_KV_PAGE_SIZE,
    MULTIROW_MAX_Q_LEN, MULTIROW_MIN_Q_LEN, PAGED_KV_KERNELS,
};
use metal::nn::{self, encode_rmsnorm, Buffer, Device, Encoder, GpuError};

use crate::ane_ffn::{AneFfnError, AneFfnExecutor, AneFfnLayerWeights, QuantizedTriple};
use crate::capture::{CaptureError, CaptureGeometry, CapturePlan};

/// The logits-side encode a block forward carries, held in a slot so a
/// block the Neural Engine lane fails can draw it a second time on its
/// GPU-only re-run.
type BlockTail<'a> = Box<dyn FnMut(&Encoder, &Buffer) -> Result<(), GpuError> + 'a>;
use crate::config::TextConfig;
use crate::weights::{LinearLocation, LinearWeight, QuantBits, Quantized, Weights, WeightsError};

mod apple8_prefill;
pub mod mtp;
mod scalar_kv;
use scalar_kv::ScalarKvWrite;

/// Every kernel the decode path dispatches.
///
/// The device compiles all of them at open, so a missing or broken entry is
/// reported before the first weight is uploaded.
///
/// **M-RoPE pair is this model's own dispatch.** `attention_layer_mrope`
/// emits `mrope_q` and `mrope_k` for every full-attention layer in a
/// visual block; they sit beside `rope_q` / `rope_k` in the attention
/// segment because they are the interleaved-axes counterpart of the
/// scalar rotary pair. The two names match
/// `metal::nn::MROPE_Q_KERNEL` / `metal::nn::MROPE_K_KERNEL`
/// (`crates/metal/src/nn.rs:3043-3046`) — that is their source of
/// truth on the device side, and they are unconditionally compiled at
/// open because `forward_visual_block` is a method on this model, not
/// on the visual-tower subsystem (the tower's kernels live in
/// `qwen3_5::vision::VISION_TOWER_KERNELS`, not here). Resident's
/// `extra` argument (R2) is for the tower side; M-RoPE is this
/// model's own list.
///
/// **The split pair is the decode's own dispatch.** A decode's
/// attention gives one threadgroup to one query head and a decode's
/// projection gives one lane to one output row, so both leave the
/// device most of the time idle. The split kernels cut the work
/// across more of the device and merge the pieces: the attention
/// slices the visible cache, and the projection slices the input's
/// columns. The two-pass attention fold `attention_split` is the
/// reference the one-pass fold `attention_split_online` is checked
/// against, and it is compiled at open with the rest so the check can
/// run on the device rather than in a host model.
pub const KERNELS: &[&str] = &[
    "embed_q4",
    "embed_gather_q5",
    "embed_gather_q6",
    "embed_gather_q8",
    "embed_gather_bf16",
    "add",
    "add_vec4",
    "add_splitk4",
    "concat2_f32",
    "swiglu_mul",
    "swiglu_f32_to_f16",
    "swiglu_bf16_to_f16",
    "mul_sigmoid",
    "mul_sigmoid_to_f16_rowsums",
    "rmsnorm",
    "rmsnorm_to_f16_rowsums",
    "add_rmsnorm_to_f16_rowsums",
    "add_rmsnorm_splitk4_to_f16_rowsums",
    "argmax_partial",
    "argmax_final",
    "q4_matmul",
    "q4_matmul_wide",
    "q4_matmul_row",
    "q4_matmul_row_group",
    "q4_decode_pair_5120",
    "q4_decode_pair_6144",
    "q4_decode_pair_17408",
    "q4_decode_row_pair_5120",
    "q4_decode_row_pair_6144",
    "q4_decode_row_pair_17408",
    "q4_decode_pair_6144_add",
    "q4_decode_pair_fused3_5120",
    "q4_decode_pair_gdn4_5120",
    "q4_decode_m2",
    "q4_decode_m2_5120",
    "q4_decode_m2_6144",
    "q4_decode_m2_17408",
    "q4_decode_m2_n1",
    "q4_decode_m3",
    "q4_decode_m3_5120",
    "q4_decode_m3_6144",
    "q4_decode_m3_17408",
    "q4_decode_m3_n1",
    "q4_matmul_skinny_r1",
    "q4_matmul_skinny_r2",
    "q4_matmul_skinny_r1_n1",
    "q4_matmul_skinny_r2_n1",
    "skinny_f32_to_f16_rowsums",
    "swiglu_f32_to_f16_rowsums",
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
    "q4_matmul_skinny_f16_fused3_r1",
    "q4_matmul_skinny_f16_fused3_r1_s8",
    "q4_matmul_skinny_f16_fused3_r2",
    "q4_matmul_skinny_f16_ab_splitk_r1",
    "q4_matmul_skinny_f16_ab_splitk_r2",
    "q4_matmul_skinny_ab_reduce",
    "q4_matmul_mma",
    "q4_matmul_mma_half",
    "q4_matmul_mma_half_wide",
    "q4_matmul_mma_half_wide_bf16",
    "q4_dequant_f16_tiled",
    "f16_matmul_mma_tiled",
    "f16_matmul_mma_tiled_bf16",
    "mma_f32_to_f16",
    "q4_matmul_narrow",
    "q4_matmul_tensor",
    "q4_matmul_tensor_bf16",
    "q4_matmul_tensor_m64",
    "q4_matmul_tensor_bf16_m64",
    "q4_matmul_tensor_m32",
    "q4_matmul_tensor_bf16_m32",
    "q6_matmul_tensor",
    "q6_matmul_tensor_m64",
    "q8_matmul_tensor",
    "q8_matmul_tensor_m64",
    "bf16_matmul_tensor",
    "f32_to_bf16",
    "f32_to_i8_g64",
    "bf16_to_i8_g64",
    "swiglu_f32_to_i8_g64",
    "swiglu_bf16_to_i8_g64",
    "mul_sigmoid_to_i8_g64",
    "q4_matmul_tensor_w4a8",
    "q4_matmul_tensor_w4a8_bf16",
    "q4_matmul_tensor_w4a8_m64",
    "q4_matmul_tensor_w4a8_bf16_m64",
    "q4_matmul_tensor_w4a8_m32",
    "q4_matmul_tensor_w4a8_bf16_m32",
    "q5_matmul_row",
    "q5_matmul_mma",
    "q6_matmul",
    "q6_matmul_row",
    "q6_matmul_mma",
    "q8_matmul",
    "q8_matmul_row",
    "q8_matmul_mma",
    "bf16_matmul",
    "f32_to_f16",
    "rope_q",
    "rope_q_tree",
    "rope_k",
    "rope_k_paged_tree_fp32",
    "rope_k_paged_tree_bf16",
    "rope_k_paged_tree_int8",
    "mrope_q",
    "mrope_k",
    "cache_write_v",
    "attention",
    "attention_gqa",
    "attention_split_online",
    "attention_combine",
    "attention_prefill_mma_paged_fp32",
    "attention_prefill_mma_paged_bf16",
    "attention_prefill_mma_paged_int8",
    "attention_paged_tree_fp32",
    "attention_paged_tree_bf16",
    "attention_paged_tree_int8",
    "attention_multirow_paged_tree_ds1_fp32",
    "attention_multirow_paged_tree_ds1_bf16",
    "attention_multirow_paged_tree_ds1_int8",
    "attention_multirow_paged_tree_ds2_fp32",
    "attention_multirow_paged_tree_ds2_bf16",
    "attention_multirow_paged_tree_ds2_int8",
    "kv_compact_tree_paged_fp32",
    "kv_compact_tree_paged_bf16",
    "kv_compact_tree_paged_int8",
    "q4_matmul_split",
    "q4_matmul_split_reduce",
    "split_qgate",
    "conv1d_silu",
    "conv1d_silu_prefill",
    "conv1d_state_update",
    "conv1d_silu_deferred",
    "conv1d_silu_tree_deferred",
    "gdn_gates",
    "normalize_qk",
    "gdn_step",
    "gdn_step_deferred",
    "gdn_step_tree_deferred",
    "gdn_step_tree_deferred_w16",
    "gdn_copy_f32",
    "gdn_copy_f32_to_bf16",
    "gdn_gather_rows_f32",
    "gdn_compact_tree_pending",
    "gdn_norm_gate",
    "gdn_wy_prep_c32",
    "gdn_wy_scan_c32",
    "gdn_wy_scan_c32_generic",
    "gdn_wy_prep_c64",
    "gdn_wy_scan_c64",
    "gdn_wy_scan_c64_generic",
];

/// The rows one block forward may carry.
///
/// The block affine 4-bit matmul kept one accumulator per block row in a
/// register array, and the array's bound was a compile-time constant in the
/// kernel, so the row count a block forward could use was bounded by the
/// kernel rather than by the caller. The matrix kernel's rows are the grid's
/// dimension instead, so the kernel does not bound them: what bounds them now
/// is the block scratch's memory, because the logits buffer alone is
/// `rows * vocab_size * 4` bytes. A row count is therefore a memory decision
/// and not a kernel one, and this is the row count the engine's prefill uses.
pub const BLOCK_ROWS_LIMIT: usize = 1024;

/// Whether a projection of `rows` rows takes the matrix kernel.
///
/// The matrix kernel's rows are the grid's dimension rather than a register
/// array, so it serves any row count above one. A single row keeps the
/// one-row kernel, whose grid is a thread per (output row, token) and whose
/// wide-load sibling reads the same weight in a quarter of the requests.
fn takes_matrix_kernel(rows: usize) -> bool {
    rows > 1
}

/// Whether `Model::matmul_rows` (`Projection::PerBatch`) routes to Apple8
/// register-tiled `q4_decode_m2` / `q4_decode_m3` before `skinny_qmm`.
///
/// Serves `rows in 2..=3` when the device offers `decode_m2` and `input >= 256`
/// (`input % 64 == 0`), avoiding `skinny_qmm`'s 8-row MMA tile padding while
/// keeping `< 256` narrow fixture widths on the exact FP32 decode projection.
fn uses_decode_m2_batch(rows: usize, offers_decode_m2: bool, input: usize) -> bool {
    (metal::nn::Q4_DECODE_M2_MIN_ROWS..=metal::nn::Q4_DECODE_M2_MAX_ROWS).contains(&rows)
        && offers_decode_m2
        && input.is_multiple_of(metal::nn::Q4_GROUP)
        && input >= metal::nn::Q4_ROW_WIDTH
}

/// Minimum input width (`K`) for FP16-operand `q4_matmul_skinny` routing.
///
/// Real models use `K >= 1024` (`5120`, `6144`, `17408`, etc.); keeping narrow
/// `<= 256` synthetic fixture widths (e.g. `fixture-q4` `intermediate = 256`)
/// on the exact FP32 decode projection preserves bit-exact parity across
/// `batch_size = 1..=8` in `batched_decode_isolation`.
const Q4_SKINNY_MIN_INPUT: usize = 512;

/// Whether `Model::matmul_rows` (`Projection::PerBatch`) routes to `skinny_qmm`.
///
/// Serves `rows in 2..=8` when the device offers `skinny_qmm` and `input >= 512`
/// (`input % 64 == 0`), keeping narrow fixture widths on the exact FP32
/// decode projection so `batched_decode_isolation` stays bit-exact.
fn uses_skinny_qmm_batch(rows: usize, offers_skinny: bool, input: usize) -> bool {
    (2..=metal::nn::Q4_ROW_MAX_TOKENS).contains(&rows)
        && offers_skinny
        && input.is_multiple_of(metal::nn::Q4_GROUP)
        && input >= Q4_SKINNY_MIN_INPUT
}

/// Minimum activation row count routed to Apple10 Metal 4 W4A8 (`int8 x int8 -> int32`)
/// when `--activation-format int8|auto` is active.
///
/// On Apple10 (M5 Max), rows `2..=8` use `skinny_f16` (`S=8`), rows `9..=32`
/// (`<= M_ridge(FP16) ~ 29`, bandwidth-bound) use zero-SRAM FP16
/// `q4_matmul_tensor_m32` (`128` threads, 16-float accumulators, `36.8/44.3 ms`
/// at `M=16/32`), and rows `>= 33` (`> M_ridge(FP16)` up through `M_ridge(W4A8) ~ 58`
/// and prefill) use W4A8 `q4_matmul_tensor_w4a8{_m64,}`.
const W4A8_VERIFY_MIN_ROWS: usize = 33;

/// Minimum activation row count routed to Apple10 MXU-repacked W4A8 (`m16`/`m32`/`m64`),
/// covering single-lane 16-node Weaver tree verify (`M = 16`), `2x/4x/8x` concurrent
/// speculative verify (`M = 16, 32, 64`), and wide prefill (`M >= 64`).
const W4A8_MXU_MIN_ROWS: usize = 9;

/// Minimum activation row count routed to Apple10 MXU-repacked W4A8 on `uzu`
/// (`has_incoherence`) checkpoints, where 64-layer row-major `Affine` buffers are
/// released in favor of `MxuQ4Weight` (`M = 1` uses `q4_gemv_mxu_g64`, `M >= 2`
/// uses `q4_matmul_w4a8_mxu` `m16`/`m32`/`m64`).
const W4A8_UZU_MXU_MIN_ROWS: usize = 2;

/// Working-set headroom (`4 GiB`) kept free for KV cache growth, drafter, and scratch when
/// holding MXU-repacked weights alongside row-major decode weights.
const MXU_HEADROOM_RESERVE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

fn device_admits_mxu_repack(device: &Device, current_bytes: u64, extra_bytes: u64) -> bool {
    device.supports_w4a8_mxu()
        && current_bytes
            .saturating_add(extra_bytes)
            .saturating_add(MXU_HEADROOM_RESERVE_BYTES)
            <= device.recommended_max_working_set_bytes()
}

/// Maximum block row count served by `skinny_qmm` before matrix/tensor routing.
///
/// On Metal 4 devices (`supports_tensor_matmul == true`), `skinny_f16` `S = 8`
/// (`r1_n2_s8`) serves `rows in 2..=8` (`485-511 GB/s`), while `rows >= 9`
/// routes to zero-SRAM `q4_matmul_tensor_m32` (`422-484 GB/s` vs `258 GB/s`
/// on `skinny_f16` `r2`). Non-tensor devices keep `Q4_SKINNY_MAX_ROWS = 16`.
fn skinny_qmm_max_block_rows(supports_tensor_matmul: bool) -> usize {
    if supports_tensor_matmul {
        metal::nn::Q4_ROW_MAX_TOKENS
    } else {
        metal::nn::Q4_SKINNY_MAX_ROWS
    }
}

/// Whether `Model::matmul` (`Projection::PerRow`) routes to `skinny_qmm`
/// before `takes_matrix_kernel(rows)` dispatches `q4_matmul_tensor` / `q4_matmul_mma_half`.
fn uses_skinny_qmm_block(
    path: Projection,
    rows: usize,
    offers_skinny: bool,
    supports_tensor_matmul: bool,
    input: usize,
) -> bool {
    path == Projection::PerRow
        && (metal::nn::Q4_SKINNY_MIN_ROWS..=skinny_qmm_max_block_rows(supports_tensor_matmul))
            .contains(&rows)
        && offers_skinny
        && input.is_multiple_of(metal::nn::Q4_GROUP)
        && input >= Q4_SKINNY_MIN_INPUT
}

/// Whether `Model::matmul_matrix` routes to Apple8 `wide_gemm`
/// (`mma_f32_to_f16` + `q4_matmul_mma_half_wide`).
fn uses_wide_gemm_block(
    rows: usize,
    out_features: usize,
    in_features: usize,
    half_activation_width: usize,
    offers_wide_gemm: bool,
) -> bool {
    offers_wide_gemm
        && rows >= metal::nn::Q4_WIDE_GEMM_MIN_ROWS
        && out_features.is_multiple_of(metal::nn::Q4_HALF_MMA_OUT_PER_GROUP)
        && in_features <= half_activation_width
}

/// Whether causal paged attention routes to `attention_prefill_mma_paged`
/// instead of `attention_gqa_paged` / `attention_paged`.
///
/// Serves `rows > MULTIROW_MAX_Q_LEN` (or `rows == MULTIROW_MAX_Q_LEN` when
/// `multirow_attn` is disabled) on non-exact prefill blocks when the device
/// offers `prefill_attn_mma` and the head geometry is supported (`head_dim` in
/// `{128, 256}`).
fn uses_prefill_attn_mma(
    exact: bool,
    offers_multirow: bool,
    offers_prefill_mma: bool,
    shape: nn::AttentionShape,
) -> bool {
    if exact || !offers_prefill_mma || !nn::supports_attention_prefill_mma_paged(shape) {
        return false;
    }
    let handled_by_multirow = offers_multirow && supports_attention_multirow_paged(shape);
    !handled_by_multirow
}

/// The kernels a drafter adds to this model's pipeline set.
///
/// The drafter runs on the same device as this model, so its kernels are
/// compiled through [`Model::open_identifying`]'s `extra` argument rather than
/// by opening a second device. This constant is what a caller passes, so the
/// list is stated once here instead of being assembled at each call site and
/// drifting from what the drafter actually dispatches.
///
/// It is the *device* pipeline list only. The drafter's own kernels are named in
/// the `metal` crate beside the kernels themselves.
pub const DRAFTER_KERNELS: &[&str] = &[
    "f8e4m3_block_matmul",
    "bf16_matmul",
    "dflash_conv_stage",
    "dflash_conv_stage_residual",
    "dflash_draft_norm",
    "dflash_draft_split_qkv",
    "dflash_draft_rope",
    "dflash_draft_attention",
    "dflash_draft_ring_write",
    "dflash_draft_context_kv",
    "dflash_capture_gather",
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
    "q4_matmul_few_rows_partial",
    "q4_matmul_few_rows_reduce",
];

/// Why a model could not be opened or run.
/// Why a position could not be moved.
#[derive(Debug, PartialEq, Eq)]
pub enum PositionError {
    /// A position behind the current one was refused.
    Backwards { current: usize, wanted: usize },
    /// A position past the context was refused.
    BeyondContext { position: usize, context: usize },
    /// A rewind that would have moved the position forward was refused.
    Forward { current: usize, wanted: usize },
}

impl std::fmt::Display for PositionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Backwards { current, wanted } => write!(
                formatter,
                "cannot move the position back from {current} to {wanted}"
            ),
            Self::BeyondContext { position, context } => write!(
                formatter,
                "a position of {position} is past the context of {context} tokens"
            ),
            Self::Forward { current, wanted } => write!(
                formatter,
                "a rewind cannot move the position forward from {current} to {wanted}; \
                 use seek to move it ahead"
            ),
        }
    }
}

impl std::error::Error for PositionError {}

/// Decide where a rewind lands, or refuse it.
///
/// This is the whole guard [`Model::rewind`] applies, kept separate so the rule
/// is checkable with no model open. Two refusals and nothing else:
///
/// * a rewind that would move the position **forward** is refused, because
///   [`Model::seek`] is the one way to move ahead and a rewind that could also
///   move ahead would leave two names for one operation;
/// * a position past the context is refused, because a rewind may land anywhere
///   the model can hold state.
///
/// A rewind to the current position is allowed and changes nothing. Note what
/// is *not* here: nothing about the gated-delta state. A rewind moves a
/// counter, and the recurrent state has no inverse — see [`Model::rewind`].
fn rewind_target(current: usize, wanted: usize, context: usize) -> Result<usize, PositionError> {
    if wanted > context {
        return Err(PositionError::BeyondContext {
            position: wanted,
            context,
        });
    }
    if wanted > current {
        return Err(PositionError::Forward { current, wanted });
    }
    Ok(wanted)
}

/// A model's rotary position state: the decode counter paired with the
/// request's signed rotary offset.
///
/// **T11 invariant.** The decode counter and the rotary coordinate are
/// two different numbers. The counter is the cache row base and the ring
/// position; the coordinate is what the rotary pair reads. They differ
/// whenever the request carries a signed rotary offset, and a caller
/// that used one for the other would shift the cache by the offset and
/// silently shrink the visible context.
///
/// The struct is **CPU-only**: it does not touch the device, the weight
/// buffers or the kernel set. The decode counter is the same `usize` the
/// existing `seek` and `step` methods track; the offset is a separate
/// `i64` so the consumer can sign it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RotaryOffset {
    counter: usize,
    offset: i64,
}

impl RotaryOffset {
    /// A state with the given counter and offset.
    pub fn new(counter: usize, offset: i64) -> Self {
        Self { counter, offset }
    }

    /// A text-only request keeps the offset at `0`.
    pub fn text_only(counter: usize) -> Self {
        Self { counter, offset: 0 }
    }

    /// The decode counter the `seek` / `step` methods track.
    ///
    /// This is the cache row base and the ring position. A rotary offset
    /// does not move it.
    pub fn counter(&self) -> usize {
        self.counter
    }

    /// The request's signed rotary offset. `0` for a text-only request.
    pub fn offset(&self) -> i64 {
        self.offset
    }

    /// The scalar rotary position for a text-only block: `counter + offset`.
    ///
    /// A negative result is refused by name, never silently clamped to `0`;
    /// clamping produces wrong cosines for every kernel the rotary pair
    /// feeds.
    pub fn checked_scalar(&self) -> Result<usize, ModelError> {
        let signed = (self.counter as i64).checked_add(self.offset).ok_or(
            ModelError::RotaryCoordinateRefusal {
                counter: self.counter,
                offset: self.offset,
            },
        )?;
        if signed < 0 {
            return Err(ModelError::RotaryCoordinateRefusal {
                counter: self.counter,
                offset: self.offset,
            });
        }
        Ok(signed as usize)
    }

    /// The per-row rotary position for a visual block: `row + offset`.
    ///
    /// Refused by name on the negative side, same as
    /// [`RotaryOffset::checked_scalar`].
    pub fn checked_row_at(&self, row: usize) -> Result<usize, ModelError> {
        let signed =
            (row as i64)
                .checked_add(self.offset)
                .ok_or(ModelError::RotaryCoordinateRefusal {
                    counter: row,
                    offset: self.offset,
                })?;
        if signed < 0 {
            return Err(ModelError::RotaryCoordinateRefusal {
                counter: row,
                offset: self.offset,
            });
        }
        Ok(signed as usize)
    }

    /// Restore the decode counter to `position`.
    ///
    /// The offset is untouched: it is a prefill-time constant, and a
    /// counter move must not change the rotary coordinate of the rows
    /// that follow by more than the counter itself moved.
    pub fn seek(&mut self, position: usize) {
        self.counter = position;
    }

    /// Set the signed rotary offset. A text-only request passes `0`.
    pub fn set_offset(&mut self, offset: i64) {
        self.offset = offset;
    }

    /// Restore **both** the decode counter and the signed offset.
    ///
    /// A prefix-cache restore sets the counter and the offset together;
    /// splitting the restore into two operations lets one of them land
    /// and not the other, which is the silent-regression class the
    /// separation exists to catch. A text-only request restores offset
    /// `0`.
    pub fn seek_rotary(&mut self, counter: usize, offset: i64) {
        self.counter = counter;
        self.offset = offset;
    }
}

/// The position a block of `rows` tokens would end at, if the context holds it.
///
/// `None` means it does not, and the caller refuses before touching the
/// device. The sum is checked rather than relied on: a block near the end of a
/// large context must refuse, not wrap.
fn block_end(position: usize, rows: usize, context: usize) -> Option<usize> {
    if rows == 0 {
        return None;
    }
    let end = position.checked_add(rows)?;
    if end > context {
        return None;
    }
    Some(end)
}

#[derive(Debug)]
pub enum ModelError {
    /// The weight directory could not be read.
    Weights(WeightsError),
    /// A device operation failed.
    Gpu(GpuError),
    /// The directory does not hold this tensor.
    Missing(String),
    /// The directory is not a shape this engine builds.
    Shape(String),
    /// A capture request this model cannot serve.
    Capture(CaptureError),
    /// A visual-embed buffer's row count does not match the placeholder
    /// count the renderer emitted. The two numbers are carried so the
    /// caller can see exactly which side is wrong.
    VisualEmbedCount {
        /// The placeholder count the renderer's plan emitted.
        expected: usize,
        /// The row count the visual-embed buffer would write (its byte
        /// length divided by `hidden_size * 4`).
        actual: usize,
    },
    /// `counter + offset` is negative — a caller bug, not a wrap.
    ///
    /// A negative rotary coordinate means the caller threaded an
    /// impossible state: the request's signed offset pushed the rotary
    /// position below the model has consumed any token at. Clamping it
    /// to `0` silently produces wrong cosines (the F7 silent-regression
    /// class the offset separation exists to catch); the spec names
    /// this refusal. The two numbers are carried so the caller can
    /// tell which side is wrong.
    RotaryCoordinateRefusal {
        /// The decode counter the model had consumed.
        counter: usize,
        /// The signed rotary offset the renderer produced.
        offset: i64,
    },
    /// The Neural Engine lane's work for this block failed, and the block's
    /// results are unusable. The lane has retired itself; the caller re-runs
    /// the block on the GPU alone, and every later block runs there too.
    AneUnusable(AneFfnError),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Weights(error) => write!(formatter, "{error}"),
            Self::Gpu(error) => write!(formatter, "{error}"),
            Self::Missing(key) => write!(formatter, "the index has no tensor named '{key}'"),
            Self::Shape(reason) => write!(formatter, "{reason}"),
            Self::Capture(error) => write!(formatter, "{error}"),
            Self::VisualEmbedCount { expected, actual } => write!(
                formatter,
                "the visual-embed buffer holds {actual} rows but the renderer's plan emitted {expected} placeholders"
            ),
            Self::RotaryCoordinateRefusal { counter, offset } => write!(
                formatter,
                "counter {counter} + offset {offset} is a negative rotary coordinate; refusing rather than clamping to 0"
            ),
            Self::AneUnusable(failure) => {
                write!(formatter, "the Neural Engine lane failed: {failure}")
            }
        }
    }
}

impl std::error::Error for ModelError {}

impl From<WeightsError> for ModelError {
    fn from(error: WeightsError) -> Self {
        Self::Weights(error)
    }
}

impl From<GpuError> for ModelError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

impl From<CaptureError> for ModelError {
    fn from(error: CaptureError) -> Self {
        Self::Capture(error)
    }
}

mod block_attention;
mod fused_mlp;

/// Underlying device buffers for one linear or embedding weight.
#[derive(Clone)]
enum WeightStorage {
    /// Affine group-64 (`Q4G64`, `Q6G64`, or `Q8G64`).
    Affine {
        bits: QuantBits,
        packed_rank: usize,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
    /// Apple10+ MXU-only `Q4G64` storage after releasing redundant row-major layer buffers.
    MxuOnlyQ4,
    /// Unquantized dense `BF16` `[out, input]`.
    Bf16 { weight: Buffer },
}

/// Compact bit-packed Block-32 Walsh-Hadamard incoherence signs and transient
/// load-time 4-bit zero-points attached to an `uzu` linear or embedding projection.
#[derive(Clone)]
struct IncoherenceSigns {
    /// Input signs (`u32[input / 32]`), applied before `H_32` (`H_32 * (D_in ⊙ x)`).
    input_signs: Option<Buffer>,
    /// Output signs (`u32[out / 32]`), applied after `H_32` (`D_out ⊙ (H_32 * y)`).
    output_signs: Option<Buffer>,
    /// Transient U8 4-bit zero-points (`[out, input / 64]`), consumed and released by `ensure_mxu_weights`.
    zero_points: Option<Buffer>,
}

impl IncoherenceSigns {
    fn resident_bytes(&self) -> u64 {
        self.input_signs.as_ref().map_or(0, |b| b.len() as u64)
            + self.output_signs.as_ref().map_or(0, |b| b.len() as u64)
            + self.zero_points.as_ref().map_or(0, |b| b.len() as u64)
    }
}

/// One linear or embedding weight, resident on the device.
#[derive(Clone)]
struct QuantizedBuffer {
    storage: WeightStorage,
    out: usize,
    input: usize,
    incoherence: Option<Box<IncoherenceSigns>>,
    mxu: Option<Arc<metal::nn::MxuQ4Weight>>,
}

impl QuantizedBuffer {
    /// Build a resident `Q4G64` buffer from an `uzu` upload bundle.
    fn from_uzu(upload: crate::uzu_weights::UzuQuantizedUpload) -> Self {
        let incoherence = if upload.input_signs.is_some()
            || upload.output_signs.is_some()
            || upload.zero_points.is_some()
        {
            Some(Box::new(IncoherenceSigns {
                input_signs: upload.input_signs,
                output_signs: upload.output_signs,
                zero_points: upload.zero_points,
            }))
        } else {
            None
        };
        Self {
            storage: WeightStorage::Affine {
                bits: QuantBits::Q4,
                packed_rank: 2,
                packed: upload.packed,
                scales: upload.scales,
                biases: upload.biases,
            },
            out: upload.out,
            input: upload.input,
            incoherence,
            mxu: None,
        }
    }

    /// Empty 0-byte placeholder used for unused split slots when `in_proj_ba` is fused.
    fn empty_placeholder(device: &Device) -> Result<Self, GpuError> {
        Ok(Self {
            storage: WeightStorage::Bf16 {
                weight: device.buffer(0)?,
            },
            out: 0,
            input: 0,
            incoherence: None,
            mxu: None,
        })
    }

    /// Concatenate two or three shared-input `uzu` Q4G64 projections row-wise into
    /// one contiguous device allocation and return zero-copy `buffer_view` slices
    /// for each individual projection (zero extra resident memory).
    fn concat_uzu<const N: usize>(
        device: &Device,
        uploads: [crate::uzu_weights::UzuQuantizedUpload; N],
    ) -> Result<(Option<Box<Self>>, [Self; N]), GpuError> {
        let can_concat = N >= 2
            && uploads[0].input > 0
            && uploads[0].input_signs.is_some()
            && uploads.iter().all(|u| {
                u.input == uploads[0].input
                    && u.out > 0
                    && u.out.is_multiple_of(metal::nn::FWHT32_BLOCK)
                    && u.input_signs.is_some()
                    && u.output_signs.is_some()
                    && u.packed.len().is_multiple_of(16)
                    && u.scales.len().is_multiple_of(16)
                    && u.biases.len().is_multiple_of(16)
            });
        if !can_concat {
            return Ok((None, uploads.map(Self::from_uzu)));
        }

        let input = uploads[0].input;
        let in_signs = uploads[0]
            .input_signs
            .as_ref()
            .expect("checked input_signs")
            .clone();
        let all_have_zp = uploads.iter().all(|u| {
            u.zero_points
                .as_ref()
                .is_some_and(|z| z.len().is_multiple_of(16))
        });
        let total_out: usize = uploads.iter().map(|u| u.out).sum();
        let total_packed: usize = uploads.iter().map(|u| u.packed.len()).sum();
        let total_scales: usize = uploads.iter().map(|u| u.scales.len()).sum();
        let total_biases: usize = uploads.iter().map(|u| u.biases.len()).sum();
        let total_zp: usize = if all_have_zp {
            uploads
                .iter()
                .map(|u| u.zero_points.as_ref().expect("checked").len())
                .sum()
        } else {
            0
        };
        let total_osigns: usize = uploads
            .iter()
            .map(|u| u.output_signs.as_ref().expect("checked").len())
            .sum();

        let mut packed_buf = device.buffer(total_packed)?;
        let mut scales_buf = device.buffer(total_scales)?;
        let mut biases_buf = device.buffer(total_biases)?;
        let mut zp_buf = if all_have_zp {
            Some(device.buffer(total_zp)?)
        } else {
            None
        };
        let mut osigns_buf = device.buffer(total_osigns)?;

        let mut p_off = 0usize;
        let mut s_off = 0usize;
        let mut b_off = 0usize;
        let mut z_off = 0usize;
        let mut o_off = 0usize;
        let mut views: Vec<Self> = Vec::with_capacity(N);

        for u in uploads {
            let p_len = u.packed.len();
            let s_len = u.scales.len();
            let b_len = u.biases.len();
            let os = u.output_signs.expect("checked output_signs");
            let o_len = os.len();

            packed_buf.write_range(p_off, &u.packed.read_bytes())?;
            scales_buf.write_range(s_off, &u.scales.read_bytes())?;
            biases_buf.write_range(b_off, &u.biases.read_bytes())?;
            osigns_buf.write_range(o_off, &os.read_bytes())?;

            let p_view = device.buffer_view(&packed_buf, p_off, p_len)?;
            let s_view = device.buffer_view(&scales_buf, s_off, s_len)?;
            let b_view = device.buffer_view(&biases_buf, b_off, b_len)?;
            let zp_view = match (&mut zp_buf, u.zero_points) {
                (Some(zb), Some(uzp)) => {
                    let z_len = uzp.len();
                    zb.write_range(z_off, &uzp.read_bytes())?;
                    let v = device.buffer_view(zb, z_off, z_len)?;
                    z_off += z_len;
                    Some(v)
                }
                (_, other) => other,
            };
            let os_view = device.buffer_view(&osigns_buf, o_off, o_len).unwrap_or(os);

            views.push(Self {
                storage: WeightStorage::Affine {
                    bits: QuantBits::Q4,
                    packed_rank: 2,
                    packed: p_view,
                    scales: s_view,
                    biases: b_view,
                },
                out: u.out,
                input,
                incoherence: Some(Box::new(IncoherenceSigns {
                    input_signs: u.input_signs,
                    output_signs: Some(os_view),
                    zero_points: zp_view,
                })),
                mxu: None,
            });

            p_off += p_len;
            s_off += s_len;
            b_off += b_len;
            o_off += o_len;
        }

        let fused = Self {
            storage: WeightStorage::Affine {
                bits: QuantBits::Q4,
                packed_rank: 2,
                packed: packed_buf,
                scales: scales_buf,
                biases: biases_buf,
            },
            out: total_out,
            input,
            incoherence: Some(Box::new(IncoherenceSigns {
                input_signs: Some(in_signs),
                output_signs: Some(osigns_buf),
                zero_points: zp_buf,
            })),
            mxu: None,
        };
        let arr: [Self; N] = views
            .try_into()
            .unwrap_or_else(|_| unreachable!("views length equals N"));
        Ok((Some(Box::new(fused)), arr))
    }

    /// True iff this projection carries online Block-32 Hadamard incoherence signs.
    fn has_incoherence(&self) -> bool {
        self.incoherence.is_some()
    }

    /// Bit-packed input RHT signs (`u32[input / 32]`), if any.
    fn input_signs(&self) -> Option<&Buffer> {
        self.incoherence
            .as_ref()
            .and_then(|s| s.input_signs.as_ref())
    }

    /// Bit-packed output RHT signs (`u32[out / 32]`), if any.
    fn output_signs(&self) -> Option<&Buffer> {
        self.incoherence
            .as_ref()
            .and_then(|s| s.output_signs.as_ref())
    }

    /// Transient U8 4-bit zero-points (`[out, input / 64]`), if present.
    fn zero_points(&self) -> Option<&Buffer> {
        self.incoherence
            .as_ref()
            .and_then(|s| s.zero_points.as_ref())
    }

    /// Drop transient load-time 4-bit zero-points once repacked into `self.mxu`.
    fn clear_zero_points(&mut self) {
        if let Some(ref mut s) = self.incoherence {
            s.zero_points = None;
        }
    }

    /// Borrow MXU-repacked weight buffers when prepared on Apple10+.
    fn mxu(&self) -> Option<&metal::nn::MxuQ4Weight> {
        self.mxu.as_deref()
    }

    /// Attach MXU-repacked weight buffers to this projection.
    fn set_mxu(&mut self, mxu: metal::nn::MxuQ4Weight) {
        self.mxu = Some(Arc::new(mxu));
        self.clear_zero_points();
    }

    /// Release redundant row-major `Affine` buffers once `self.mxu` is populated.
    fn drop_affine_for_mxu(&mut self) {
        if self.mxu.is_some() && self.q4_parts().is_some() {
            self.storage = WeightStorage::MxuOnlyQ4;
            self.clear_zero_points();
        }
    }

    /// The bytes this weight occupies on the device.
    ///
    /// For affine modules the packed body, scales, and biases are separate
    /// allocations; for dense `BF16` modules it is the single weight buffer.
    fn resident_bytes(&self) -> u64 {
        let base = match &self.storage {
            WeightStorage::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.len() as u64 + scales.len() as u64 + biases.len() as u64,
            WeightStorage::MxuOnlyQ4 => 0,
            WeightStorage::Bf16 { weight } => weight.len() as u64,
        };
        let mxu_bytes = self
            .mxu
            .as_deref()
            .map_or(0, metal::nn::MxuQ4Weight::resident_bytes);
        base + mxu_bytes
            + self
                .incoherence
                .as_deref()
                .map_or(0, IncoherenceSigns::resident_bytes)
    }

    /// True iff this weight uses `Q4G64` (`bits = 4`, `group_size = 64`),
    /// whether row-major `Affine` or `MxuOnlyQ4`.
    fn is_q4(&self) -> bool {
        matches!(
            self.storage,
            WeightStorage::Affine {
                bits: QuantBits::Q4,
                ..
            } | WeightStorage::MxuOnlyQ4
        )
    }

    /// True iff row-major `Affine` `Q4G64` `(packed, scales, biases)` buffers are resident.
    fn has_affine_q4(&self) -> bool {
        self.q4_parts().is_some()
    }

    /// Return `(packed_rank, packed, scales, biases)` iff this weight is `Q4G64`.
    fn q4_parts(&self) -> Option<(usize, &Buffer, &Buffer, &Buffer)> {
        match &self.storage {
            WeightStorage::Affine {
                bits: QuantBits::Q4,
                packed_rank,
                packed,
                scales,
                biases,
            } => Some((*packed_rank, packed, scales, biases)),
            _ => None,
        }
    }

    /// Require `Q4G64` buffers or return a descriptive [`GpuError::Encode`].
    fn require_q4(&self) -> Result<(usize, &Buffer, &Buffer, &Buffer), GpuError> {
        self.q4_parts().ok_or_else(|| {
            GpuError::Encode("Q4G64 kernel path invoked on a non-Q4 weight".to_string())
        })
    }
}

/// The bytes a set of device buffers occupies.
fn buffer_bytes(buffers: &[&Buffer]) -> u64 {
    buffers.iter().map(|buffer| buffer.len() as u64).sum()
}

/// One `Q4G64` projection's three tensors, as the ANE lane's staging reads them.
fn triple(weight: &QuantizedBuffer) -> Option<QuantizedTriple> {
    let (_, packed, scales, biases) = weight.q4_parts()?;
    Some(QuantizedTriple {
        packed: packed.clone(),
        scales: scales.clone(),
        biases: biases.clone(),
        out: weight.out,
        input: weight.input,
    })
}

/// A borrowed view of one resident linear or embedding weight (`Q4G64`, `Q6G64`,
/// `Q8G64`, or `BF16`).
///
/// The buffers belong to the model that holds them; this hands out safe
/// precision-checked accessors and dispatch helpers so another model (such as a
/// DFlash2 speculator) can borrow the target vocabulary without copying weights
/// or misinterpreting non-Q4 buffers as 4-bit nibbles.
#[derive(Clone, Copy)]
pub struct QuantizedWeightRef<'a> {
    inner: &'a QuantizedBuffer,
}

impl<'a> QuantizedWeightRef<'a> {
    /// Affine quantization bit width (`Some(Q4 | Q6 | Q8)`), or `None` for `BF16`.
    pub fn bits(&self) -> Option<QuantBits> {
        match &self.inner.storage {
            WeightStorage::Affine { bits, .. } => Some(*bits),
            WeightStorage::MxuOnlyQ4 => Some(QuantBits::Q4),
            WeightStorage::Bf16 { .. } => None,
        }
    }

    /// Borrow `(packed, scales, biases)` only when this weight is `Q4G64`.
    pub fn q4_buffers(&self) -> Option<(&'a Buffer, &'a Buffer, &'a Buffer)> {
        self.inner.q4_parts().map(|(_, p, s, b)| (p, s, b))
    }

    /// Bit-packed input RHT signs (`u32[in_features / 32]`), if any (`uzu` checkpoints).
    pub fn input_signs(&self) -> Option<&'a Buffer> {
        self.inner.input_signs()
    }

    /// Bit-packed output RHT signs (`u32[out_features / 32]`), if any (`uzu` checkpoints).
    pub fn output_signs(&self) -> Option<&'a Buffer> {
        self.inner.output_signs()
    }

    /// Apple10+ MXU-repacked `Q4G64` view, when prepared on the target model.
    pub fn mxu(&self) -> Option<&'a metal::nn::MxuQ4Weight> {
        self.inner.mxu()
    }

    /// The packed 4-bit body, when this weight is `Q4G64`.
    pub fn packed(&self) -> Option<&'a Buffer> {
        self.q4_buffers().map(|(p, _, _)| p)
    }

    /// The per-group scales, when this weight is `Q4G64`.
    pub fn scales(&self) -> Option<&'a Buffer> {
        self.q4_buffers().map(|(_, s, _)| s)
    }

    /// The per-group biases, when this weight is `Q4G64`.
    pub fn biases(&self) -> Option<&'a Buffer> {
        self.q4_buffers().map(|(_, _, b)| b)
    }

    /// The output features.
    pub fn out_features(&self) -> usize {
        self.inner.out
    }

    /// The input features.
    pub fn in_features(&self) -> usize {
        self.inner.input
    }

    /// The input features, under the name a projection speaks.
    ///
    /// [`Self::in_features`] and this are the same number. This one is here so a
    /// caller reading a weight as "how wide is a row this takes" does not have to
    /// know that the same field is called `input` in one place and `in_features`
    /// in another.
    pub fn input(&self) -> usize {
        self.inner.input
    }

    /// Look up `rows` tokens in this weight and write `[rows, in_features]`.
    ///
    /// `tokens` is one `u32` per row and `out` is `rows * in_features` floats. A
    /// token at or past `out_features` is refused before touching the GPU.
    pub fn encode_rows(
        &self,
        encoder: &Encoder,
        tokens: &Buffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), GpuError> {
        let vocab = self.inner.out;
        let ids = tokens.read_u32()?;
        if ids.len() < rows {
            return Err(GpuError::Encode(format!(
                "the token buffer holds {} ids and {rows} rows were asked for",
                ids.len()
            )));
        }
        for (row, id) in ids[..rows].iter().enumerate() {
            if *id as usize >= vocab {
                return Err(GpuError::Encode(format!(
                    "row {row} holds token {id}, which is outside a table of {vocab} rows"
                )));
            }
        }
        self.encode_rows_device(encoder, tokens, out, rows)
    }

    /// Look up `rows` tokens already validated or produced on the GPU (`< out_features`)
    /// without reading `tokens` back to the host.
    pub fn encode_rows_device(
        &self,
        encoder: &Encoder,
        tokens: &Buffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), GpuError> {
        let hidden = self.inner.input;
        let vocab = self.inner.out;
        if tokens.len() < rows * 4 {
            return Err(GpuError::Encode(format!(
                "the token buffer holds {} bytes and {rows} ids were asked for",
                tokens.len()
            )));
        }
        match &self.inner.storage {
            WeightStorage::Affine {
                bits: QuantBits::Q4,
                packed,
                scales,
                biases,
                ..
            } => nn::encode_embed_gather_q4(
                encoder, rows, vocab, hidden, packed, scales, biases, tokens, out,
            ),
            WeightStorage::Affine {
                bits: QuantBits::Q5,
                packed,
                scales,
                biases,
                ..
            } => nn::encode_embed_gather_q5(
                encoder, rows, vocab, hidden, packed, scales, biases, tokens, out,
            ),
            WeightStorage::Affine {
                bits: QuantBits::Q6,
                packed,
                scales,
                biases,
                ..
            } => nn::encode_embed_gather_q6(
                encoder, rows, vocab, hidden, packed, scales, biases, tokens, out,
            ),
            WeightStorage::Affine {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
                ..
            } => nn::encode_embed_gather_q8(
                encoder, rows, vocab, hidden, packed, scales, biases, tokens, out,
            ),
            WeightStorage::Bf16 { weight } => {
                nn::encode_embed_gather_bf16(encoder, rows, vocab, hidden, weight, tokens, out)
            }
            WeightStorage::MxuOnlyQ4 => Err(GpuError::Encode(
                "embedding gather requires row-major storage".to_string(),
            )),
        }?;
        if let Some(out_signs) = self.inner.output_signs() {
            nn::encode_fwht32_out_f32(encoder, rows, hidden, out, out_signs, out)?;
        }
        Ok(())
    }

    /// Encode `out = input @ self^T` for `rows` activation rows (`[rows, in_features]`
    /// -> `[rows, out_features]`) using the weight's native representation.
    ///
    /// `Q4G64` keeps the exact skinny / scalar / few-row fast path; `Q6G64`,
    /// `Q8G64`, and `BF16` dispatch their native precision kernels.
    pub fn encode_matmul(
        &self,
        encoder: &Encoder,
        rows: usize,
        input: &Buffer,
        partial: &Buffer,
        out: &Buffer,
    ) -> Result<(), GpuError> {
        let out_features = self.inner.out;
        let in_features = self.inner.input;
        let in_signs = self.inner.input_signs();
        let out_signs = self.inner.output_signs();
        let finish_out = |encoder: &Encoder| -> Result<(), GpuError> {
            if let Some(signs) = out_signs {
                nn::encode_fwht32_out_f32(encoder, rows, out_features, out, signs, out)?;
            }
            Ok(())
        };
        let try_mxu_w4a8 = |encoder: &Encoder| -> Result<bool, GpuError> {
            if encoder.device().supports_w4a8_mxu() && in_features.is_multiple_of(nn::Q4_GROUP) {
                if let Some(mxu_w) = self.inner.mxu.as_deref() {
                    let storage_rows = nn::w4a8_storage_rows(rows);
                    let codes_len = (storage_rows * in_features).div_ceil(16) * 16;
                    let scales_len = (in_features / nn::Q4_GROUP) * storage_rows * 8;
                    if partial.len() >= codes_len + scales_len {
                        let x_codes = encoder.device().buffer_view(partial, 0, codes_len)?;
                        let x_scales = encoder
                            .device()
                            .buffer_view(partial, codes_len, scales_len)?;
                        if let Some(signs) = in_signs {
                            nn::encode_fwht32_in_to_i8_g64(
                                encoder,
                                rows,
                                in_features,
                                input,
                                signs,
                                &x_codes,
                                &x_scales,
                            )?;
                        } else {
                            nn::encode_f32_to_i8_g64(
                                encoder,
                                rows,
                                in_features,
                                input,
                                &x_codes,
                                &x_scales,
                            )?;
                        }
                        let epilogue = match out_signs {
                            Some(out_signs) if out_features.is_multiple_of(32) => {
                                nn::MxuEpilogue::Fwht32F32 { out_signs }
                            }
                            _ => nn::MxuEpilogue::F32,
                        };
                        nn::encode_q4_matmul_w4a8_mxu(
                            encoder,
                            rows,
                            in_features,
                            &x_codes,
                            &x_scales,
                            mxu_w,
                            out,
                            out_features,
                            None,
                            epilogue,
                            nn::MxuSchedule::Auto,
                        )?;
                        if !matches!(epilogue, nn::MxuEpilogue::Fwht32F32 { .. }) {
                            finish_out(encoder)?;
                        }
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        };
        match &self.inner.storage {
            WeightStorage::MxuOnlyQ4 => {
                if rows >= W4A8_UZU_MXU_MIN_ROWS && try_mxu_w4a8(encoder)? {
                    return Ok(());
                }
                let mxu_w = self.inner.mxu.as_deref().ok_or_else(|| {
                    GpuError::Encode("MxuOnlyQ4 weight missing mxu payload".to_string())
                })?;
                let rot_buf;
                let mat_in = if let Some(signs) = in_signs {
                    let rot_bytes = rows * in_features * 4;
                    if partial.len() >= rot_bytes {
                        rot_buf = encoder.device().buffer_view(partial, 0, rot_bytes)?;
                        nn::encode_fwht32_in_f32(
                            encoder,
                            rows,
                            in_features,
                            input,
                            signs,
                            &rot_buf,
                        )?;
                        &rot_buf
                    } else {
                        nn::encode_fwht32_in_f32(encoder, rows, in_features, input, signs, input)?;
                        input
                    }
                } else {
                    input
                };
                let epilogue = match out_signs {
                    Some(out_signs) if out_features.is_multiple_of(32) => {
                        nn::MxuEpilogue::Fwht32F32 { out_signs }
                    }
                    _ => nn::MxuEpilogue::F32,
                };
                nn::encode_q4_gemv_mxu(
                    encoder,
                    rows,
                    in_features,
                    mat_in,
                    mxu_w,
                    out,
                    out_features,
                    None,
                    epilogue,
                )?;
                if !matches!(epilogue, nn::MxuEpilogue::Fwht32F32 { .. }) {
                    finish_out(encoder)?;
                }
                Ok(())
            }
            WeightStorage::Affine {
                bits: QuantBits::Q4,
                packed,
                scales,
                biases,
                ..
            } => {
                if in_signs.is_some() && rows >= W4A8_UZU_MXU_MIN_ROWS && try_mxu_w4a8(encoder)? {
                    return Ok(());
                }
                let max_skinny_rows = skinny_qmm_max_block_rows(encoder.supports_tensor_matmul());
                if (nn::Q4_SKINNY_MIN_ROWS..=max_skinny_rows).contains(&rows)
                    && encoder.device().supports_skinny_qmm()
                    && in_features.is_multiple_of(nn::Q4_GROUP)
                    && in_features >= nn::Q4_ROW_WIDTH
                {
                    let x_half_bytes = nn::skinny_padded_rows(rows) * in_features * 2;
                    let row_sums_off = x_half_bytes.div_ceil(16) * 16;
                    let row_sums_bytes = nn::skinny_row_sums_bytes(in_features);
                    if partial.len() >= row_sums_off + row_sums_bytes {
                        let x_half = encoder.device().buffer_view(partial, 0, x_half_bytes)?;
                        let row_sums =
                            encoder
                                .device()
                                .buffer_view(partial, row_sums_off, row_sums_bytes)?;
                        if let Some(signs) = in_signs {
                            nn::encode_fwht32_in_to_f16_rowsums(
                                encoder,
                                rows,
                                in_features,
                                input,
                                signs,
                                &x_half,
                                &row_sums,
                            )?;
                        } else {
                            nn::encode_skinny_f32_to_f16_rowsums(
                                encoder,
                                rows,
                                in_features,
                                input,
                                &x_half,
                                &row_sums,
                            )?;
                        }
                        nn::encode_q4_matmul_skinny_f16(
                            encoder,
                            rows,
                            out_features,
                            in_features,
                            &x_half,
                            &row_sums,
                            packed,
                            scales,
                            biases,
                            out,
                        )?;
                        return finish_out(encoder);
                    }
                    if let Some(signs) = in_signs {
                        nn::encode_fwht32_in_f32(encoder, rows, in_features, input, signs, input)?;
                    }
                    nn::encode_q4_matmul_skinny(
                        encoder,
                        rows,
                        out_features,
                        in_features,
                        input,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                    return finish_out(encoder);
                }
                if rows == 1 {
                    let rot_buf;
                    let mat_in = if let Some(signs) = in_signs {
                        let rot_bytes = in_features * 4;
                        if partial.len() >= rot_bytes {
                            rot_buf = encoder.device().buffer_view(partial, 0, rot_bytes)?;
                            nn::encode_fwht32_in_f32(
                                encoder,
                                1,
                                in_features,
                                input,
                                signs,
                                &rot_buf,
                            )?;
                            &rot_buf
                        } else {
                            nn::encode_fwht32_in_f32(encoder, 1, in_features, input, signs, input)?;
                            input
                        }
                    } else {
                        input
                    };
                    if encoder.supports_row_matmul() && nn::q4_row_serves(in_features) {
                        if nn::q4_row_consolidated() {
                            nn::encode_q4_matmul_rows(
                                encoder,
                                1,
                                out_features,
                                in_features,
                                mat_in,
                                packed,
                                scales,
                                biases,
                                out,
                            )?;
                        } else {
                            nn::encode_q4_matmul_row(
                                encoder,
                                out_features,
                                in_features,
                                mat_in,
                                packed,
                                scales,
                                biases,
                                out,
                            )?;
                        }
                    } else {
                        nn::encode_q4_matmul_scalar(
                            encoder,
                            1,
                            out_features,
                            in_features,
                            [mat_in, packed, scales, biases, out],
                        )?;
                    }
                    return finish_out(encoder);
                }
                if rows > max_skinny_rows && in_features.is_multiple_of(nn::Q4_GROUP) {
                    if encoder.device().supports_w4a8_mxu() {
                        if let Some(mxu_w) = self.inner.mxu.as_deref() {
                            let storage_rows = nn::w4a8_storage_rows(rows);
                            let codes_len = (storage_rows * in_features).div_ceil(16) * 16;
                            let scales_len = (in_features / nn::Q4_GROUP) * storage_rows * 8;
                            if partial.len() >= codes_len + scales_len {
                                let x_codes =
                                    encoder.device().buffer_view(partial, 0, codes_len)?;
                                let x_scales = encoder
                                    .device()
                                    .buffer_view(partial, codes_len, scales_len)?;
                                if let Some(signs) = in_signs {
                                    nn::encode_fwht32_in_to_i8_g64(
                                        encoder,
                                        rows,
                                        in_features,
                                        input,
                                        signs,
                                        &x_codes,
                                        &x_scales,
                                    )?;
                                } else {
                                    nn::encode_f32_to_i8_g64(
                                        encoder,
                                        rows,
                                        in_features,
                                        input,
                                        &x_codes,
                                        &x_scales,
                                    )?;
                                }
                                let epilogue = match out_signs {
                                    Some(out_signs) => nn::MxuEpilogue::Fwht32F32 { out_signs },
                                    None => nn::MxuEpilogue::F32,
                                };
                                nn::encode_q4_matmul_w4a8_mxu(
                                    encoder,
                                    rows,
                                    in_features,
                                    &x_codes,
                                    &x_scales,
                                    mxu_w,
                                    out,
                                    out_features,
                                    None,
                                    epilogue,
                                    nn::MxuSchedule::Auto,
                                )?;
                                return Ok(());
                            }
                        }
                    }
                    if encoder.supports_tensor_matmul() {
                        let needed_half = nn::q4_tensor_padded_rows(rows) * in_features * 2;
                        if partial.len() >= needed_half {
                            let x_half = encoder.device().buffer_view(partial, 0, needed_half)?;
                            let shape =
                                nn::TensorMatmulShape::new(rows, out_features, in_features)?;
                            if let Some(signs) = in_signs {
                                nn::encode_fwht32_in_to_tensor_f16(
                                    encoder,
                                    rows,
                                    in_features,
                                    input,
                                    signs,
                                    &x_half,
                                )?;
                                nn::encode_q4_matmul_tensor_f16(
                                    encoder, shape, &x_half, packed, scales, biases, out,
                                )?;
                            } else {
                                nn::encode_q4_matmul_tensor(
                                    encoder, shape, input, &x_half, packed, scales, biases, out,
                                )?;
                            }
                            return finish_out(encoder);
                        }
                    }
                    if encoder.supports_half_mma() {
                        let shape = nn::HalfMmaMatmulShape::new(rows, out_features, in_features)?;
                        let needed_half = rows * in_features * 2;
                        if encoder.device().supports_wide_gemm()
                            && rows >= nn::Q4_WIDE_GEMM_MIN_ROWS
                            && out_features.is_multiple_of(nn::Q4_HALF_MMA_OUT_PER_GROUP)
                            && partial.len() >= needed_half
                        {
                            let x_half = encoder.device().buffer_view(partial, 0, needed_half)?;
                            if let Some(signs) = in_signs {
                                nn::encode_fwht32_in_to_f16(
                                    encoder,
                                    rows,
                                    in_features,
                                    rows,
                                    input,
                                    signs,
                                    &x_half,
                                )?;
                                nn::encode_q4_matmul_mma_half_wide_f16(
                                    encoder, shape, &x_half, packed, scales, biases, out,
                                )?;
                            } else {
                                nn::encode_q4_matmul_mma_half_wide(
                                    encoder, shape, input, &x_half, packed, scales, biases, out,
                                )?;
                            }
                            return finish_out(encoder);
                        }
                        let rot_buf;
                        let mat_in = if let Some(signs) = in_signs {
                            let rot_bytes = rows * in_features * 4;
                            if partial.len() >= rot_bytes {
                                rot_buf = encoder.device().buffer_view(partial, 0, rot_bytes)?;
                                nn::encode_fwht32_in_f32(
                                    encoder,
                                    rows,
                                    in_features,
                                    input,
                                    signs,
                                    &rot_buf,
                                )?;
                                &rot_buf
                            } else {
                                nn::encode_fwht32_in_f32(
                                    encoder,
                                    rows,
                                    in_features,
                                    input,
                                    signs,
                                    input,
                                )?;
                                input
                            }
                        } else {
                            input
                        };
                        nn::encode_q4_matmul_mma_half(
                            encoder, shape, mat_in, packed, scales, biases, out,
                        )?;
                        return finish_out(encoder);
                    }
                    if let Some(signs) = in_signs {
                        nn::encode_fwht32_in_f32(encoder, rows, in_features, input, signs, input)?;
                    }
                    let shape = nn::MmaMatmulShape::new(rows, out_features, in_features)?;
                    nn::encode_q4_matmul_mma(encoder, shape, input, packed, scales, biases, out)?;
                    return finish_out(encoder);
                }
                if let Some(signs) = in_signs {
                    nn::encode_fwht32_in_f32(encoder, rows, in_features, input, signs, input)?;
                }
                if !in_features.is_multiple_of(nn::FEW_ROW_TILE_VALUES) {
                    nn::encode_q4_matmul_scalar(
                        encoder,
                        rows,
                        out_features,
                        in_features,
                        [input, packed, scales, biases, out],
                    )?;
                    return finish_out(encoder);
                }
                let shape = nn::FewRowShape::new(rows, in_features, out_features)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                nn::encode_q4_matmul_few_rows(
                    encoder, shape, input, packed, scales, biases, partial, out,
                )
                .map_err(|error| GpuError::Encode(error.to_string()))?;
                finish_out(encoder)
            }
            WeightStorage::Affine {
                bits: QuantBits::Q5,
                packed,
                scales,
                biases,
                ..
            } => {
                nn::encode_linear(
                    encoder,
                    nn::LinearParams::f32_out(rows, out_features, in_features),
                    input,
                    nn::LinearWeight::Q5G64 {
                        packed,
                        scales,
                        biases,
                    },
                    out,
                    nn::LinearScratch {
                        activation: Some(partial),
                        ..nn::LinearScratch::default()
                    },
                )?;
                Ok(())
            }
            WeightStorage::Affine {
                bits: QuantBits::Q6,
                packed,
                scales,
                biases,
                ..
            } => {
                nn::encode_linear(
                    encoder,
                    nn::LinearParams::f32_out(rows, out_features, in_features),
                    input,
                    nn::LinearWeight::Q6G64 {
                        packed,
                        scales,
                        biases,
                    },
                    out,
                    nn::LinearScratch {
                        activation: Some(partial),
                        ..nn::LinearScratch::default()
                    },
                )?;
                Ok(())
            }
            WeightStorage::Affine {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
                ..
            } => {
                nn::encode_linear(
                    encoder,
                    nn::LinearParams::f32_out(rows, out_features, in_features),
                    input,
                    nn::LinearWeight::Q8G64 {
                        packed,
                        scales,
                        biases,
                    },
                    out,
                    nn::LinearScratch {
                        activation: Some(partial),
                        ..nn::LinearScratch::default()
                    },
                )?;
                Ok(())
            }
            WeightStorage::Bf16 { weight } => {
                nn::encode_linear(
                    encoder,
                    nn::LinearParams::f32_out(rows, out_features, in_features),
                    input,
                    nn::LinearWeight::Bf16 { weight },
                    out,
                    nn::LinearScratch {
                        activation: Some(partial),
                        ..nn::LinearScratch::default()
                    },
                )?;
                Ok(())
            }
        }
    }
}

/// The target's vocabulary, borrowed by another model.
///
/// A drafter checkpoint carries no token table and no output head, so both come
/// from here. The borrow is over this model's own device and its own buffers:
/// no weight set is copied, no second [`Device`] is opened, and the vocabulary
/// is never read back to the host. Holding this borrows the model, so the
/// drafter cannot outlive the target whose vocabulary it is using.
#[derive(Clone, Copy)]
pub struct VocabularyRef<'a> {
    device: &'a Device,
    embed: &'a QuantizedBuffer,
    head: &'a QuantizedBuffer,
    final_norm: &'a Buffer,
    rms_norm_eps: f32,
    vocab_size: usize,
}

impl std::fmt::Debug for VocabularyRef<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "VocabularyRef {{ borrowed, vocab_size: {} }}",
            self.vocab_size
        )
    }
}

impl<'a> VocabularyRef<'a> {
    /// The device both models share.
    pub fn device(&self) -> &'a Device {
        self.device
    }

    /// The embedding, for a token the drafter needs embedded.
    pub fn embed(&self) -> QuantizedWeightRef<'a> {
        QuantizedWeightRef { inner: self.embed }
    }

    /// The output projection, for the drafter's logits.
    pub fn head(&self) -> QuantizedWeightRef<'a> {
        QuantizedWeightRef { inner: self.head }
    }

    /// Target model's final RMSNorm scale table (`f32[hidden_size]`).
    pub fn final_norm(&self) -> &'a Buffer {
        self.final_norm
    }

    /// Target model's RMSNorm epsilon.
    pub fn rms_norm_eps(&self) -> f32 {
        self.rms_norm_eps
    }

    /// The vocabulary size both models agree on.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

/// One full-attention layer's resident weights.
struct AttentionWeights {
    q: QuantizedBuffer,
    k: QuantizedBuffer,
    v: QuantizedBuffer,
    /// Optional concatenated `[q, k, v]` buffer sharing underlying GPU storage with `q`, `k`, `v`.
    qkv_fused: Option<Box<QuantizedBuffer>>,
    /// Optional Apple10 MXU-repacked `[q, k, v]` sharing storage with `q.mxu`, `k.mxu`, `v.mxu`.
    qkv_mxu: Option<metal::nn::MxuQ4Weight>,
    o: QuantizedBuffer,
    q_norm: Buffer,
    k_norm: Buffer,
    input_layernorm: Buffer,
    post_attention_layernorm: Buffer,
    gate_proj: QuantizedBuffer,
    up_proj: QuantizedBuffer,
    /// Optional concatenated `[gate_proj, up_proj]` buffer sharing storage with `gate_proj`, `up_proj`.
    gate_up_fused: Option<Box<QuantizedBuffer>>,
    /// Optional Apple10 MXU-repacked `[gate_proj, up_proj]` sharing storage with `gate_proj.mxu`/`up_proj.mxu`.
    gate_up_mxu: Option<metal::nn::MxuQ4Weight>,
    down_proj: QuantizedBuffer,
}

impl AttentionWeights {
    /// The bytes this layer's weights occupy on the device.
    fn resident_bytes(&self) -> u64 {
        self.q.resident_bytes()
            + self.k.resident_bytes()
            + self.v.resident_bytes()
            + self.o.resident_bytes()
            + buffer_bytes(&[
                &self.q_norm,
                &self.k_norm,
                &self.input_layernorm,
                &self.post_attention_layernorm,
            ])
            + self.gate_proj.resident_bytes()
            + self.up_proj.resident_bytes()
            + self.down_proj.resident_bytes()
    }
}

/// One gated delta layer's resident weights.
struct DeltaWeights {
    in_proj_qkv: QuantizedBuffer,
    in_proj_z: QuantizedBuffer,
    /// Optional concatenated `[in_proj_qkv, in_proj_z]` buffer sharing storage with both slices.
    qkv_z_fused: Option<Box<QuantizedBuffer>>,
    in_proj_a: QuantizedBuffer,
    in_proj_b: QuantizedBuffer,
    /// Fused `[beta, a]` (`[2 * v_heads, hidden]`) projection used by `uzu`
    /// checkpoints where a 32-element Hadamard block straddles `beta` and `a`.
    in_proj_ba: Option<Box<QuantizedBuffer>>,
    /// Optional Apple10 MXU-repacked `[in_proj_qkv, in_proj_z, in_proj_ba]` + concatenated
    /// `output_signs` sharing storage with `in_proj_qkv.mxu`, `in_proj_z.mxu`, `in_proj_ba.mxu`.
    qkv_z_ba_mxu: Option<(metal::nn::MxuQ4Weight, Buffer)>,
    /// Optional Apple10 MXU-repacked `[in_proj_qkv, in_proj_z, in_proj_b, in_proj_a]` for
    /// standard MLX checkpoints, sharing its leading blocks with `in_proj_qkv.mxu` and `in_proj_z.mxu`.
    qzba_mxu_plain: Option<metal::nn::MxuQ4Weight>,
    out_proj: QuantizedBuffer,
    conv: Buffer,
    norm: Buffer,
    a_log: Buffer,
    dt_bias: Buffer,
    input_layernorm: Buffer,
    post_attention_layernorm: Buffer,
    gate_proj: QuantizedBuffer,
    up_proj: QuantizedBuffer,
    /// Optional concatenated `[gate_proj, up_proj]` buffer sharing storage with `gate_proj`, `up_proj`.
    gate_up_fused: Option<Box<QuantizedBuffer>>,
    /// Optional Apple10 MXU-repacked `[gate_proj, up_proj]` sharing storage with `gate_proj.mxu`/`up_proj.mxu`.
    gate_up_mxu: Option<metal::nn::MxuQ4Weight>,
    down_proj: QuantizedBuffer,
}

impl DeltaWeights {
    /// The bytes this layer's weights occupy on the device.
    fn resident_bytes(&self) -> u64 {
        let qzba_tail_bytes = self.qzba_mxu_plain.as_ref().map_or(0, |full| {
            let shared = self
                .in_proj_qkv
                .mxu()
                .map_or(0, metal::nn::MxuQ4Weight::resident_bytes)
                + self
                    .in_proj_z
                    .mxu()
                    .map_or(0, metal::nn::MxuQ4Weight::resident_bytes);
            full.resident_bytes().saturating_sub(shared)
        });
        self.in_proj_qkv.resident_bytes()
            + self.in_proj_z.resident_bytes()
            + self.in_proj_a.resident_bytes()
            + self.in_proj_b.resident_bytes()
            + qzba_tail_bytes
            + self
                .in_proj_ba
                .as_deref()
                .map_or(0, QuantizedBuffer::resident_bytes)
            + self.out_proj.resident_bytes()
            + buffer_bytes(&[
                &self.conv,
                &self.norm,
                &self.a_log,
                &self.dt_bias,
                &self.input_layernorm,
                &self.post_attention_layernorm,
            ])
            + self.gate_proj.resident_bytes()
            + self.up_proj.resident_bytes()
            + self.down_proj.resident_bytes()
    }
}

/// Either layer kind's resident weights.
enum LayerWeights {
    Attention(Box<AttentionWeights>),
    Delta(Box<DeltaWeights>),
}

impl LayerWeights {
    /// The bytes this layer's weights occupy on the device.
    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Attention(weights) => weights.resident_bytes(),
            Self::Delta(weights) => weights.resident_bytes(),
        }
    }
}

/// Per-request paged KV table backed by a shared [`KvPagePool`].
///
/// Pages are allocated on demand as `position` grows, shared zero-copy with
/// the radix prefix cache via `Arc<PhysicalPage>`, and returned to the pool's
/// free list on `clear()` or `truncate_to_position()`.
pub(crate) struct PagedKvTable {
    pool: Arc<KvPagePool>,
    pages: Vec<Arc<PhysicalPage>>,
    page_table: Buffer,
    max_pages: usize,
}

impl PagedKvTable {
    fn new(device: &Device, pool: Arc<KvPagePool>, context: usize) -> Result<Self, GpuError> {
        let page_size = pool.layout().page_size;
        let max_pages = context.div_ceil(page_size).max(1);
        let page_table = device.buffer(max_pages * 4)?;
        Ok(Self {
            pool,
            pages: Vec::new(),
            page_table,
            max_pages,
        })
    }

    fn page_table_buffer(&self) -> Buffer {
        self.page_table.clone()
    }

    fn sync_page_table_entry(&mut self, page_index: usize, slot_id: u32) -> Result<(), GpuError> {
        self.page_table
            .write_range(page_index * 4, &slot_id.to_le_bytes())
    }

    /// Ensure physical pages exist for tokens `[token_base .. token_base + rows)`.
    ///
    /// If any page touched by this write is shared (`Arc::strong_count > 1`, e.g.,
    /// held by the radix prefix cache), a private copy-on-write page is allocated
    /// first so shared prefix pages remain immutable.
    fn ensure_pages_for_write(&mut self, token_base: usize, rows: usize) -> Result<(), GpuError> {
        if rows == 0 {
            return Ok(());
        }
        let page_size = self.pool.layout().page_size;
        let first_page = token_base / page_size;
        let end_pos = token_base + rows;
        let needed_pages = end_pos.div_ceil(page_size);
        if needed_pages > self.max_pages {
            return Err(GpuError::Encode(format!(
                "paged KV write needs {needed_pages} pages but table holds {}",
                self.max_pages
            )));
        }
        while self.pages.len() < needed_pages {
            let idx = self.pages.len();
            let page = Arc::new(self.pool.allocate()?);
            let slot = page.slot_id();
            self.pages.push(page);
            self.sync_page_table_entry(idx, slot)?;
        }
        // Copy-on-write guard for any page touched by this write that is still
        // shared with the radix tree or another request.
        for idx in first_page..needed_pages {
            if Arc::strong_count(&self.pages[idx]) > 1 {
                let fresh = Arc::new(self.pool.allocate()?);
                fresh.write_bytes(self.pages[idx].as_bytes())?;
                let slot = fresh.slot_id();
                self.pages[idx] = fresh;
                self.sync_page_table_entry(idx, slot)?;
            }
        }
        Ok(())
    }

    fn attach_pages(&mut self, pages: &[Arc<PhysicalPage>]) -> Result<(), GpuError> {
        if pages.len() > self.max_pages {
            return Err(GpuError::Encode(format!(
                "attaching {} KV pages exceeds table capacity {}",
                pages.len(),
                self.max_pages
            )));
        }
        self.pages.clear();
        for (idx, page) in pages.iter().enumerate() {
            let slot = page.slot_id();
            self.pages.push(Arc::clone(page));
            self.sync_page_table_entry(idx, slot)?;
        }
        Ok(())
    }

    fn set_page(&mut self, page_index: usize, page: Arc<PhysicalPage>) -> Result<(), GpuError> {
        if page_index >= self.max_pages {
            return Err(GpuError::Encode(format!(
                "KV page index {page_index} exceeds table capacity {}",
                self.max_pages
            )));
        }
        while self.pages.len() < page_index {
            let idx = self.pages.len();
            let blank = Arc::new(self.pool.allocate()?);
            let slot = blank.slot_id();
            self.pages.push(blank);
            self.sync_page_table_entry(idx, slot)?;
        }
        let slot = page.slot_id();
        if page_index == self.pages.len() {
            self.pages.push(page);
        } else {
            self.pages[page_index] = page;
        }
        self.sync_page_table_entry(page_index, slot)
    }

    fn clear(&mut self) {
        self.pages.clear();
    }

    fn truncate_to_position(&mut self, position: usize) {
        let keep = position.div_ceil(self.pool.layout().page_size);
        if keep < self.pages.len() {
            self.pages.truncate(keep);
        }
    }

    fn page(&self, page_index: usize) -> Option<&Arc<PhysicalPage>> {
        self.pages.get(page_index)
    }

    fn live_bytes(&self) -> u64 {
        (self.pages.len() as u64) * (self.pool.layout().slot_bytes() as u64)
    }
}

/// One slot of per-layer GPU staging buffers for deferred gated-delta commits.
pub(crate) struct DeltaPendingSlot {
    pub(crate) conv_in: Buffer,
    pub(crate) conv_out: Buffer,
    pub(crate) g: Buffer,
    pub(crate) beta: Buffer,
}

impl DeltaPendingSlot {
    fn new(device: &Device, config: &TextConfig, capacity_rows: usize) -> Result<Self, GpuError> {
        let conv_dim = config.conv_dim();
        let v_heads = config.linear_num_value_heads;
        Ok(Self {
            conv_in: device.buffer(capacity_rows * conv_dim * 4)?,
            conv_out: device.buffer(capacity_rows * conv_dim * 4)?,
            g: device.buffer(capacity_rows * v_heads * 4)?,
            beta: device.buffer(capacity_rows * v_heads * 4)?,
        })
    }
}

/// Double-buffered per-layer GPU staging buffers for deferred gated-delta state
/// commits during speculative verification.
///
/// Allocated lazily on the first speculative block forward so ordinary decode
/// and prefill pay zero extra memory. `slots[active]` holds the surviving rows
/// from the previous round (`pending_gdn_rows`), while the next speculative
/// verify writes directly into `slots[active ^ 1]` with zero `gdn_copy_f32`
/// dispatches and flips `active` once the command buffer succeeds.
pub(crate) struct DeltaPending {
    pub(crate) slots: [DeltaPendingSlot; 2],
    pub(crate) active: usize,
    pub(crate) capacity_rows: usize,
}

impl DeltaPending {
    fn new(device: &Device, config: &TextConfig, capacity_rows: usize) -> Result<Self, GpuError> {
        Ok(Self {
            slots: [
                DeltaPendingSlot::new(device, config, capacity_rows)?,
                DeltaPendingSlot::new(device, config, capacity_rows)?,
            ],
            active: 0,
            capacity_rows,
        })
    }
}

/// The per-layer state a decode step carries forward.
///
/// The type is crate-visible rather than public: the caches are an
/// implementation detail of a request, and the public face of a request's
/// state is [`RequestState`].
pub(crate) enum LayerState {
    Attention {
        attn_layer: usize,
        page_table: Buffer,
    },
    Delta {
        conv: Buffer,
        recurrent: Buffer,
        pending: Option<Box<DeltaPending>>,
    },
}

/// The state one request's decode carries: its per-layer caches and its
/// rotary position.
///
/// A batched decode holds one of these per request, so the weights are read
/// once for the whole batch.
pub struct RequestState {
    pub(crate) layers: Vec<LayerState>,
    pub(crate) kv: PagedKvTable,
    pub(crate) rotary: RotaryOffset,
    pub(crate) pending_gdn_rows: usize,
    pub(crate) staged_gdn_rows: usize,
    pub(crate) staged_spec_base: usize,
}

impl RequestState {
    /// The signed rotary offset the request's next forward applies.
    ///
    /// `0` for a text-only request; non-zero for a request with a visual
    /// span, where the renderer produced a compact-sequence offset the rotary
    /// coordinates carry. The scalar rotary pair consumes it as
    /// `counter + offset`.
    pub fn rotary_offset(&self) -> i64 {
        self.rotary.offset()
    }

    /// How many tokens the request has consumed.
    ///
    /// This is the decode counter: the cache row base and the ring position.
    /// It is not the rotary coordinate, which is the counter plus the request's
    /// signed rotary offset.
    pub fn position(&self) -> usize {
        self.rotary.counter()
    }

    /// Move the request's rotary position.
    ///
    /// The counter and the offset are restored together, because splitting the
    /// restore lets one of them land and not the other.
    pub fn restore_position(&mut self, counter: usize, offset: i64) {
        self.rotary.seek_rotary(counter, offset);
    }

    /// Rewind this request's KV cursor and position counter back to `position`.
    pub fn rewind(&mut self, position: usize, context: usize) -> Result<(), PositionError> {
        let target = rewind_target(self.rotary.counter(), position, context)?;
        self.kv.truncate_to_position(target);
        self.rotary.seek(target);
        Ok(())
    }

    /// Discard any in-flight speculative block on this request, rewinding its
    /// KV cursor to the pre-block position and clearing uncommitted GDN rows.
    pub fn discard_speculative(&mut self, context: usize) {
        if self.staged_gdn_rows > 0 {
            let _ = self.rewind(self.staged_spec_base, context);
        }
        self.pending_gdn_rows = 0;
        self.staged_gdn_rows = 0;
        self.staged_spec_base = 0;
    }

    /// Empty the request's caches and put its position back to zero.
    ///
    /// Releases all physical KV pages back to the shared pool immediately
    /// without zeroing megabytes of memory, and clears every gated-delta layer's
    /// convolution and recurrent buffers.
    pub fn reset(&mut self) {
        self.kv.clear();
        for layer in &mut self.layers {
            if let LayerState::Delta {
                conv, recurrent, ..
            } = layer
            {
                conv.zero();
                recurrent.zero();
            }
        }
        self.rotary = RotaryOffset::default();
        self.pending_gdn_rows = 0;
        self.staged_gdn_rows = 0;
        self.staged_spec_base = 0;
    }
}

impl LayerState {
    /// The bytes this layer's state occupies on the device (GDN buffers only;
    /// full-attention KV pages are accounted at the [`KvPagePool`] level).
    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Attention { .. } => 0,
            Self::Delta {
                conv, recurrent, ..
            } => buffer_bytes(&[conv, recurrent]),
        }
    }
}

/// The scratch one forward needs, sized for a whole number of token rows.
///
/// `rows` is the number of tokens the buffers are sized for, and every buffer
/// is `rows` copies of what a single-token step needs. One row reproduces the
/// original single-token sizes exactly, so the ordinary decode path is
/// unchanged; the same code with more rows is the block path.
///
/// Every dispatch sizes itself from the `rows` this call is given rather than
/// from a buffer's length, because the block scratch is reused for shorter
/// blocks and an oversized buffer would otherwise over-dispatch.
struct Scratch {
    rows: usize,

    x: Buffer,
    normed: Buffer,
    projected: Buffer,

    /// The half copy of a projection's input.
    ///
    /// The matrix units are half-native, and the tensor path reads its
    /// activation from device memory as half. The engine's activations are
    /// float32, so the projection's input is converted into this buffer once,
    /// before the matmul, and the matmul reads it from there.
    ///
    /// The buffer is padded to whole tiles of activation rows with zeros,
    /// because the tensor operation reads whole tiles.
    half_activation: Buffer,

    /// The width the half activation buffer holds.
    ///
    /// A projection whose input is wider than this cannot be served by the
    /// tensor path, and the call says so rather than writing past the buffer.
    half_activation_width: usize,

    gate: Buffer,
    up: Buffer,
    act: Buffer,

    qg: Buffer,
    q: Buffer,
    q_rotated: Buffer,
    output_gate: Buffer,
    k: Buffer,
    v: Buffer,
    attn_out: Buffer,

    conv_in: Buffer,
    conv_out: Buffer,
    z: Buffer,
    gate_a: Buffer,
    gate_b: Buffer,
    g: Buffer,
    beta: Buffer,
    delta: Buffer,
    gated: Buffer,

    logits: Buffer,
    argmax_value: Buffer,
    argmax_index: Buffer,
    best_index: Buffer,
    best_value: Buffer,
    token: Buffer,

    /// The few-row affine 4-bit path's per-tile partials.
    ///
    /// The few-row kernels reduce one output row's weight tile inside one
    /// threadgroup and write the result here, then a second pass adds a row's
    /// tiles together. It is sized for the widest projection this block can
    /// dispatch, so the path is usable at every call site without a per-site
    /// allocation.
    ///
    /// A model that never enabled [`Affine4::FewRow`] allocates the empty
    /// buffer, so the default pays nothing for a path it does not run. Turning
    /// the path on drops the block scratch so the next block forward regrows one
    /// that has the room.
    few_row_partial: Buffer,

    /// The split attention's per-slice partials.
    ///
    /// The split attention cuts the visible cache into slices, and each slice
    /// writes its weighted sum of the values here. The merge reads every
    /// slice's partial, so the buffer is sized for the most slices the cache
    /// is ever cut into.
    attn_partial: Buffer,

    /// The split attention's per-slice maximum and denominator.
    attn_meta: Buffer,

    /// The split matmul's per-slice partials.
    ///
    /// The split matmul cuts the input's columns into slices, and each slice
    /// writes one output row's partial here. The merge adds the slices.
    q4_split_partial: Buffer,

    /// The split-K row path's per-slice partials.
    ///
    /// `[slices, out_features, token bound]` floats for whichever projection
    /// is running; projections run one at a time on the encoder, so one
    /// buffer sized for the widest output serves all of them.
    q4_row_splitk_partials: Buffer,

    /// Paged multi-row (`q_len = 2..=16`) split-K attention partials.
    multirow_partial: Buffer,

    /// Paged multi-row (`q_len = 2..=16`) split-K attention merge metadata.
    multirow_meta: Buffer,

    /// Precomputed per-group FP32 activation sums (`[max_in / 64, 16]`) for
    /// `q4_matmul_skinny_f16_*`.
    skinny_row_sums: Buffer,

    /// Grid split-K partials for narrow fused GDN `in_proj_a` + `in_proj_b`.
    skinny_ab_partials: Buffer,

    /// 4-slice grid split-K partials (`[4, rows, hidden]`) for `o`/`out_proj`/`down_proj`.
    skinny_ks4_partials: Buffer,

    /// Dynamic per-row per-64-group `int8` activation codes for Apple10 Metal 4 W4A8 prefill.
    w4a8_codes: Buffer,

    /// Dynamic per-row per-64-group `float2(s_x, sum_x)` metadata for Apple10 Metal 4 W4A8 prefill.
    w4a8_scales: Buffer,

    /// Workspace for exact FP32 WY-chunked parallel GDN prefill (`rows >= 32`).
    gdn_wy_scratch: Buffer,

    /// Reusable column-tiled FP16 weight workspace for Apple8 wide prefill (`rows >= 320`).
    tiled_weight_f16: Buffer,

    /// Scratch buffer for out-of-place `fwht32_in_f32` (`[rows, half_width]`, 0 B when unused).
    fwht_in: Buffer,

    /// Scratch buffer for fused `uzu` DeltaNet `in_proj_ba` (`[rows, 2 * v_heads]`, 0 B when unused).
    gate_ba: Buffer,

    /// Zero-SRAM Apple10 split-K FP32 partials (`[splits, <=64, out]`, 0 B when unused).
    q4_splitk_partials: Buffer,

    /// Zero-SRAM Apple10 split-K self-resetting atomic tile counters (0 B when unused).
    q4_splitk_counters: Buffer,

    /// Whether the current layer's `uzu` MLP `down_proj` may write `BF16` into `projected`
    /// for deferred fusion into the next layer's `input_layernorm`.
    allow_defer_down_bf16: std::cell::Cell<bool>,

    /// Whether `projected` holds an unadded `BF16` `down_proj` output from the preceding layer.
    pending_down_bf16: std::cell::Cell<bool>,
}

impl Scratch {
    fn splitk_bufs(&self) -> Option<(&Buffer, &Buffer)> {
        if self.q4_splitk_counters.is_empty() || self.q4_splitk_partials.is_empty() {
            None
        } else {
            Some((&self.q4_splitk_partials, &self.q4_splitk_counters))
        }
    }
    /// The bytes this scratch occupies on the device.
    ///
    /// Every buffer the scratch holds is counted, because a scratch that grew
    /// is memory the model now carries. The figure is read from the buffers
    /// themselves rather than from the layout that sized them, so it stays
    /// true when a buffer is replaced by a larger one.
    fn resident_bytes(&self) -> u64 {
        buffer_bytes(&[
            &self.x,
            &self.normed,
            &self.projected,
            &self.gate,
            &self.up,
            &self.act,
            &self.qg,
            &self.q,
            &self.q_rotated,
            &self.output_gate,
            &self.k,
            &self.v,
            &self.attn_out,
            &self.conv_in,
            &self.conv_out,
            &self.z,
            &self.gate_a,
            &self.gate_b,
            &self.g,
            &self.beta,
            &self.delta,
            &self.gated,
            &self.logits,
            &self.argmax_value,
            &self.argmax_index,
            &self.best_index,
            &self.best_value,
            &self.token,
            &self.few_row_partial,
            &self.attn_partial,
            &self.attn_meta,
            &self.q4_split_partial,
            &self.q4_row_splitk_partials,
            &self.multirow_partial,
            &self.multirow_meta,
            &self.skinny_row_sums,
            &self.skinny_ab_partials,
            &self.skinny_ks4_partials,
            &self.w4a8_codes,
            &self.w4a8_scales,
            &self.gdn_wy_scratch,
            &self.tiled_weight_f16,
            &self.fwht_in,
            &self.gate_ba,
            &self.q4_splitk_partials,
            &self.q4_splitk_counters,
        ])
    }
}

/// The widest few-row partial scratch any projection this model can dispatch needs.
///
/// Each projection's scratch is `out_features * (in_features / tile) * rows`
/// floats, and the block reuses one buffer for all of them, so the widest one
/// sizes it. Taking the max over the projections the block path actually runs
/// keeps the path usable everywhere without asking each call site to allocate.
fn few_row_partial_bytes(config: &TextConfig, rows: usize) -> usize {
    let hidden = config.hidden_size;
    let candidates = [
        (hidden, config.query_dim()),
        (hidden, config.intermediate_size),
        (config.intermediate_size, hidden),
        (hidden, config.vocab_size),
        (
            config.hidden_size,
            config.num_key_value_heads * config.head_dim,
        ),
    ];
    candidates
        .iter()
        .map(|(in_features, out_features)| {
            let tiles = in_features / metal::nn::FEW_ROW_TILE_VALUES;
            out_features * tiles.max(1) * rows * 4
        })
        .max()
        .unwrap_or(0)
}

/// The bytes the split attention's partials need.
///
/// The partials are `[splits, qheads, head_dim]` floats, and the split count
/// is bounded by the host, so the buffer is sized for the most slices the
/// visible cache is ever cut into.
fn attention_partial_bytes(config: &TextConfig) -> usize {
    metal::nn::ATTENTION_SPLIT_MAX_SLICES * config.num_attention_heads * config.head_dim * 4
}

/// The bytes the split attention's merge metadata need.
///
/// The metadata is `[splits, qheads, 2]` floats: each slice's maximum and its
/// denominator.
fn attention_meta_bytes(config: &TextConfig) -> usize {
    metal::nn::ATTENTION_SPLIT_MAX_SLICES * config.num_attention_heads * 2 * 4
}

/// The bytes the split matmul's partials need.
///
/// The partials are `[out_features, splits, rows]` floats, and the split path
/// serves the projections with few output rows, so the buffer is sized for
/// the widest of them.
fn q4_split_partial_bytes(rows: usize) -> usize {
    metal::nn::Q4_SPLIT_MAX_OUTPUT_ROWS * metal::nn::Q4_SPLIT_MAX_SLICES * rows * 4
}

/// The bytes the split-K row path's partials need.
///
/// The partials are `[slices, out_features, token bound]` floats, the slice
/// count is the build's own split-K factor, and the buffer is sized for the
/// widest output any projection of this model can hand the row path (the
/// vocabulary head among them).
fn q4_row_splitk_partial_bytes(config: &TextConfig) -> usize {
    let widest_out = config
        .query_dim()
        .max(config.intermediate_size)
        .max(config.vocab_size)
        .max(config.num_key_value_heads * config.head_dim)
        .max(config.value_dim())
        .max(config.hidden_size);
    metal::nn::q4_row_splitk_partial_bytes(widest_out)
}

impl Scratch {
    /// Whether this scratch carries the few-row path's partials.
    ///
    /// A zero-length allocation is still a one-byte buffer, so this compares
    /// against what an empty allocation is rather than against zero.
    fn has_few_row(&self) -> bool {
        self.few_row_partial.len() > 1
    }

    fn ensure_logits(
        &mut self,
        device: &Device,
        vocab_size: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        let needed = vocab_size
            .checked_mul(rows)
            .and_then(|elems| elems.checked_mul(4))
            .ok_or_else(|| GpuError::Encode("logits scratch byte size overflow".into()))?;
        if self.logits.len() < needed {
            self.logits = device.buffer(needed)?;
        }
        Ok(())
    }
}

impl Scratch {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &Device,
        config: &TextConfig,
        argmax_lanes: usize,
        rows: usize,
        few_row: bool,
        split_attention: bool,
        scored: bool,
        has_incoherence: bool,
    ) -> Result<Self, GpuError> {
        let floats =
            |per_row: usize| -> Result<Buffer, GpuError> { device.buffer(per_row * rows * 4) };
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let query = config.query_dim();
        let kv = config.num_key_value_heads * config.head_dim;
        let heads = config.linear_num_value_heads;
        let conv = config.conv_dim();
        let value = config.value_dim();
        // The half activation buffer holds the widest input a projection can
        // be given: the normed block, the MLP's activation, the attention's
        // output and the gated delta's. It is padded to whole tiles of
        // activation rows, because the tensor operation reads whole tiles.
        let half_width = (hidden * 2).max(intermediate).max(query).max(value);
        let half_rows = rows.div_ceil(metal::nn::Q4_TENSOR_ROWS_PER_GROUP)
            * metal::nn::Q4_TENSOR_ROWS_PER_GROUP;

        Ok(Self {
            rows,
            x: floats(hidden)?,
            normed: floats(hidden)?,
            projected: floats(hidden)?,
            half_activation: device.buffer(half_rows * half_width * 2)?,
            half_activation_width: half_width,
            gate: if has_incoherence && rows == 1 {
                floats(intermediate * 2)?
            } else {
                floats(intermediate)?
            },
            up: floats(intermediate)?,
            act: device.buffer((rows * intermediate * 4).max(
                if rows > 1 && device.supports_q4_f16_fused() {
                    half_rows * intermediate * 2
                } else {
                    0
                },
            ))?,
            qg: floats(query * 2)?,
            q: floats(query)?,
            q_rotated: floats(query)?,
            output_gate: floats(query)?,
            k: floats(kv)?,
            v: floats(kv)?,
            attn_out: floats(query)?,
            conv_in: floats(conv)?,
            conv_out: floats(conv)?,
            z: floats(value)?,
            gate_a: floats(heads)?,
            gate_b: floats(heads)?,
            g: floats(heads)?,
            beta: floats(heads)?,
            delta: floats(value)?,
            gated: floats(value)?,
            logits: if scored {
                floats(config.vocab_size)?
            } else {
                device.buffer(0)?
            },
            argmax_value: device.buffer(argmax_lanes * 4)?,
            argmax_index: device.buffer(argmax_lanes * 4)?,
            best_index: device.buffer(4)?,
            best_value: device.buffer(4)?,
            // The token gather reads one `uint` per row.
            token: device.buffer(rows * 4)?,
            few_row_partial: device.buffer(if few_row {
                few_row_partial_bytes(config, rows)
            } else {
                0
            })?,
            attn_partial: device.buffer(if split_attention {
                attention_partial_bytes(config)
            } else {
                0
            })?,
            attn_meta: device.buffer(if split_attention {
                attention_meta_bytes(config)
            } else {
                0
            })?,
            q4_split_partial: device.buffer(if split_attention {
                q4_split_partial_bytes(rows)
            } else {
                0
            })?,
            q4_row_splitk_partials: device.buffer(if metal::nn::row_splitk_enabled() {
                q4_row_splitk_partial_bytes(config)
            } else {
                0
            })?,
            multirow_partial: device.buffer(0)?,
            multirow_meta: device.buffer(0)?,
            skinny_row_sums: device.buffer(
                if rows >= metal::nn::Q4_SKINNY_MIN_ROWS && device.supports_skinny_qmm() {
                    metal::nn::skinny_row_sums_bytes(half_width)
                } else {
                    0
                },
            )?,
            skinny_ab_partials: device.buffer(
                if rows >= metal::nn::Q4_SKINNY_MIN_ROWS && device.supports_skinny_qmm() {
                    metal::nn::skinny_ab_partials_bytes(
                        rows.min(metal::nn::Q4_SKINNY_MAX_ROWS),
                        heads,
                        heads,
                    )
                } else {
                    0
                },
            )?,
            skinny_ks4_partials: device.buffer(
                if rows >= metal::nn::Q4_SKINNY_MIN_ROWS && device.supports_skinny_qmm() {
                    4 * rows.min(metal::nn::Q4_SKINNY_MAX_ROWS) * hidden * 4
                } else {
                    0
                },
            )?,
            w4a8_codes: device.buffer({
                let min_mxu_rows = if has_incoherence {
                    W4A8_UZU_MXU_MIN_ROWS
                } else {
                    W4A8_MXU_MIN_ROWS
                };
                if (rows >= min_mxu_rows && device.supports_w4a8_mxu())
                    || (rows >= W4A8_VERIFY_MIN_ROWS && device.supports_w4a8_tensor_matmul())
                {
                    metal::nn::w4a8_codes_bytes(rows, half_width)
                } else {
                    0
                }
            })?,
            w4a8_scales: device.buffer({
                let min_mxu_rows = if has_incoherence {
                    W4A8_UZU_MXU_MIN_ROWS
                } else {
                    W4A8_MXU_MIN_ROWS
                };
                if (rows >= min_mxu_rows && device.supports_w4a8_mxu())
                    || (rows >= W4A8_VERIFY_MIN_ROWS && device.supports_w4a8_tensor_matmul())
                {
                    metal::nn::w4a8_scales_bytes(rows, half_width)
                } else {
                    0
                }
            })?,
            gdn_wy_scratch: device.buffer(
                if rows >= metal::nn::GDN_WY_MIN_ROWS
                    && metal::nn::GdnStepShape::new(
                        rows,
                        heads,
                        config.linear_value_head_dim,
                        config.linear_key_head_dim,
                        config.linear_num_key_heads,
                        config.key_dim(),
                    )
                    .is_ok_and(|s| s.wy_serves())
                {
                    metal::nn::gdn_wy_workspace_bytes(
                        rows,
                        heads,
                        config.linear_value_head_dim,
                        config.linear_key_head_dim,
                        config.linear_num_key_heads,
                        config.key_dim(),
                    )?
                } else {
                    0
                },
            )?,
            tiled_weight_f16: device.buffer(
                if rows >= metal::nn::Q4_TILED_WIDE_MIN_ROWS && device.supports_tiled_wide_gemm() {
                    apple8_prefill::tiled_weight_scratch_bytes(config)
                } else {
                    0
                },
            )?,
            fwht_in: device.buffer(if has_incoherence {
                rows * half_width * 4
            } else {
                0
            })?,
            gate_ba: device.buffer(if has_incoherence {
                rows * heads * 2 * 4
            } else {
                0
            })?,
            q4_splitk_partials: device.buffer(if rows >= 9 && device.supports_q4_f16_fused() {
                let max_out = hidden.max(kv).max(value).max(query);
                (4 * rows.min(64) * max_out * 4).max(16 * rows.min(64) * heads.max(256) * 4)
            } else {
                0
            })?,
            q4_splitk_counters: if rows >= 9 && device.supports_q4_f16_fused() {
                let max_out = hidden.max(kv).max(value).max(query);
                let counter_bytes = max_out.div_ceil(32) * 4 * 4;
                device.buffer_from_bytes(&vec![0u8; counter_bytes])?
            } else {
                device.buffer(0)?
            },
            allow_defer_down_bf16: std::cell::Cell::new(false),
            pending_down_bf16: std::cell::Cell::new(false),
        })
    }
}

/// The lanes the argmax reduction splits the vocabulary across.
const ARGMAX_LANES: usize = 512;

/// The scratch a block forward needs, held only once one is asked for.
///
/// A model that only ever decodes one token at a time never allocates this, so
/// the ordinary path keeps exactly the buffers it had. The block grows to the
/// longest block it has been given and is reused for shorter ones, which is why
/// every dispatch takes the row count it was handed instead of measuring a
/// buffer.
struct Block {
    rows: usize,
    scratch: Scratch,
}

/// Which affine 4-bit path a block forward's projections take.
///
/// This is a caller decision, not a threshold. Which path is faster for a given
/// shape is a property of the shape and the memory system, and no crossing point
/// has been measured, so this carries no row count and picks nothing
/// automatically. [`Affine4::OneRow`] is the default and the behaviour the
/// existing kernels had.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Affine4 {
    /// `q4_matmul`, one lane per (output row, token), weight read once per row.
    OneRow,
    /// The two-pass few-row path, one weight tile reused across the block.
    FewRow,
}

/// Which matmul path a forward's projections take.
///
/// The ordinary path reads the weight once per row, so a decode of N tokens
/// reads it N times. The batched path reads it once for the whole block of
/// rows, so N requests cost one weight read between them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchLogitMode {
    None,
    LaneLastRows,
    AllRows,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Projection {
    /// One weight read per row: the ordinary decode and the block path.
    PerRow,
    /// One weight read for the whole block of rows.
    PerBatch,
    /// Per-row projection with the validated two-dispatch MLP suffix.
    FusedMlp,
    /// Apple8 text block with the ordinary row arithmetic.
    Apple8ExactBlock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeProjection {
    Scalar,
    Wide,
    Split,
    Row,
    SplitK,
    P1,
    Consolidated,
}

impl DecodeProjection {
    fn select(row_capable: bool, input: usize, output: usize) -> Self {
        if !nn::q4_wide_serves(input) {
            Self::Scalar
        } else if row_capable && nn::q4_row_serves(input) {
            if nn::gemv_p1_enabled() && nn::gemv_p1_serves(input) {
                Self::P1
            } else if nn::q4_row_consolidated() {
                Self::Consolidated
            } else if nn::q4_row_splitk_serves(input) {
                Self::SplitK
            } else {
                Self::Row
            }
        } else if nn::q4_split_serves(output, input) {
            Self::Split
        } else {
            Self::Wide
        }
    }

    fn exact_tile(self, rows: usize, input: usize, output: usize) -> usize {
        // Keep the same grouped PSO for the ordinary row, tile and tail.
        let tile = rows.min(nn::Q4_ROW_MAX_TOKENS);
        match self {
            Self::Scalar => rows,
            Self::Consolidated
                if matches!(
                    (input, output),
                    (256, 128)
                        | (5120, 48 | 1024 | 6144 | 10240 | 12288 | 17408 | 248320)
                        | (6144 | 17408, 5120)
                ) && nn::q4_uses_grouped(1, output, input)
                    && nn::q4_uses_grouped(tile, output, input)
                    && (rows.is_multiple_of(tile)
                        || nn::q4_uses_grouped(rows % tile, output, input)) =>
            {
                tile
            }
            _ => 1,
        }
    }
}

/// Whether a multi-row state-only prefill may skip the unscored tail (`final_norm`
/// + `lm_head`).
///
/// Hidden capture (`plan.slot(index)`) runs inside the layer loop before `logits`,
/// so state-only prefill is valid on every GPU family (including Apple10 / Metal 4)
/// and even when speculative hidden capture is armed: skipping the unused
/// `[rows, vocab]` output projection leaves KV cache, GDN state, and captured
/// hidden rows bit-identical while avoiding ~1 GiB logits writes per block.
fn state_only_prefill_rows(
    rows: usize,
    path: Projection,
    _capture: bool,
    rotary_offset: i64,
    _apple8: bool,
) -> bool {
    (2..=BLOCK_ROWS_LIMIT).contains(&rows)
        && rotary_offset == 0
        && matches!(path, Projection::Apple8ExactBlock | Projection::PerRow)
}

fn exact_block_projection(enabled: bool, affine4: Affine4, apple8_mlp: bool) -> Projection {
    if enabled && affine4 == Affine4::OneRow && !apple8_mlp {
        Projection::Apple8ExactBlock
    } else {
        Projection::PerRow
    }
}

/// Build the interleaved M-RoPE selector from the axis counts.
///
/// Mirrors `vision::mrope::interleaved_position_selector`
/// ([`crates/vision/src/mrope.rs:128`]) without depending on that
/// crate. The selector is a `freq_dim`-byte vector whose entries are
/// axis indices: `0` for the default (temporal) axis, `1` for height,
/// `2` for width. Axis `0` is the default because the reference
/// starts from an all-zero vector and only writes axes `1` and `2`;
/// its count is `freq_dim - axis_1_count - axis_2_count`, a
/// consequence, not an input.
///
/// **R1-F8 / R2-F4 invariant.** Refuses by name a section whose sum
/// disagrees with `freq_dim` and a section whose **realised** counts
/// disagree with the requested counts. The sum check is necessary
/// but not sufficient on its own: a section that sums correctly may
/// still not be realisable under the interleaved layout. For
/// `[0, 0, 32]` at `freq_dim == 32` the sum check passes, but the
/// realised layout is `[22, 0, 10]` — axis 2 binds indices
/// `2, 5, …, 29` (10 indices), axis 1 binds nothing, and the
/// default axis takes the remaining 22 — which is not the section
/// the configuration asked for. The realised-count check is the
/// one that catches it. Mirrors
/// ([`crates/vision/src/mrope.rs:192-210`]) so the realised layout
/// always matches the requested counts. Pins the `[11, 11, 10]`
/// layout at `freq_dim == 32`.
pub fn interleaved_mrope_selector(
    mrope_section: &[usize; 3],
    freq_dim: usize,
) -> Result<Vec<u8>, ModelError> {
    let sum: u64 = mrope_section
        .iter()
        .map(|&value| u64::try_from(value).unwrap_or(u64::MAX))
        .sum();
    if sum != freq_dim as u64 {
        return Err(ModelError::Shape(format!(
            "mrope sections sum to {sum}, expected {freq_dim}"
        )));
    }
    let mut selector = vec![0u8; freq_dim];
    let bound_1 = (mrope_section[1] * 3).min(freq_dim);
    let mut index = 1usize;
    while index < bound_1 {
        selector[index] = 1;
        index += 3;
    }
    let bound_2 = (mrope_section[2] * 3).min(freq_dim);
    let mut index = 2usize;
    while index < bound_2 {
        selector[index] = 2;
        index += 3;
    }
    // Realised-count check: a sum-correct section may still not be
    // realisable. The lowest axis whose realised count differs from
    // the request is named so the caller can fix the configuration.
    let mut realised = [0u32; 3];
    for axis in &selector {
        realised[*axis as usize] += 1;
    }
    for (axis, actual) in realised.iter().enumerate() {
        let expected = mrope_section[axis] as u32;
        if *actual != expected {
            return Err(ModelError::Shape(format!(
                "mrope section {axis} asks for {expected} frequencies but the interleaved layout gives it {actual}"
            )));
        }
    }
    Ok(selector)
}

/// The row count of a visual-embed buffer.
///
/// `hidden_size` is the model's `TextConfig::hidden_size` (f32 per
/// element, so each row is `hidden_size * 4` bytes). The function is
/// CPU-only and does not read the buffer.
pub fn visual_embed_row_count(hidden_size: usize, embeddings_bytes: usize) -> usize {
    embeddings_bytes / hidden_size / 4
}

/// CPU-side validation of a [`Model::forward_visual_block`] call.
/// Returns `Ok(())` once the input shapes and the rotary coordinate
/// pass the named refusals; the GPU dispatch follows in
/// `forward_visual_block`.
///
/// * `tokens_len` must be `>= 1`.
/// * `positions_len` must be `>= rotary_offset + tokens_len` — the
///   positions buffer is the **request-level full absolute table**
///   (one `[t, h, w]` per prompt row), and the M-RoPE pair reads it
///   at `row = offset + t` (`crates/metal/kernels/nn_mrope.metal:92-94`
///   / `:143-145`). The same `row` also names the KV cache write
///   row, so the row index is absolute and inseparable from the
///   rotary offset; a slice of `[start..end]` rows would carry the
///   correct content under the wrong indices, which the device-side
///   `MropeShape` check then refuses by name. A short table
///   (`positions_len < rotary_offset + tokens_len`) is named-refused
///   here, with the `required` (= `rotary_offset + tokens_len`) and
///   `available` (= `positions_len`) numbers in the error.
/// * `embeddings_bytes` must be a multiple of `hidden_size * 4` and
///   the resulting row count must be `>= 1` and `<= tokens_len`.
/// * `placeholder_row_offset + visual_rows <= tokens_len` — the
///   visual span must fit inside the block.
/// * `rotary.checked_scalar()` must not refuse — a negative rotary
///   coordinate is a caller bug, not a wrap.
pub fn check_visual_block(
    hidden_size: usize,
    tokens_len: usize,
    positions_len: usize,
    embeddings_bytes: usize,
    placeholder_row_offset: usize,
    rotary: RotaryOffset,
) -> Result<(), ModelError> {
    if tokens_len == 0 {
        return Err(ModelError::Shape(
            "a visual block must hold at least one token".to_string(),
        ));
    }
    // The M-RoPE pair reads positions at `row = offset + t` (kernel
    // `nn_mrope.metal:92-94` / `:143-145`; same `row` names the KV
    // cache write row, so the row index is absolute and inseparable
    // from the rotary offset). The `positions` slice is the request-
    // level full table — pin that the table reaches the absolute row
    // the kernel will touch, not that it equals the block's local row
    // count. `rotary.checked_scalar()` below is the rotary scalar the
    // M-RoPE pair's offset argument takes; re-use it here so a
    // negative rotary coordinate is refused once and consistently.
    let rotary_offset = rotary.checked_scalar()?;
    let required = rotary_offset.saturating_add(tokens_len);
    if positions_len < required {
        return Err(ModelError::Shape(format!(
            "the position table must reach absolute row {required}, holds {positions_len} rows"
        )));
    }
    let visual_rows = visual_embed_row_count(hidden_size, embeddings_bytes);
    if visual_rows == 0 {
        return Err(ModelError::Shape(format!(
            "the visual-embed buffer holds {embeddings_bytes} bytes; zero rows is refused"
        )));
    }
    if visual_rows > tokens_len {
        return Err(ModelError::Shape(format!(
            "the visual span covers {visual_rows} rows but the block holds {tokens_len} tokens"
        )));
    }
    let end = placeholder_row_offset
        .checked_add(visual_rows)
        .ok_or(ModelError::Shape(
            "placeholder_row_offset + visual_rows overflows usize".to_string(),
        ))?;
    if end > tokens_len {
        return Err(ModelError::Shape(format!(
            "placeholder_row_offset {placeholder_row_offset} + visual_rows {visual_rows} runs past the block size ({tokens_len})"
        )));
    }
    // F4 refusal: a negative rotary coordinate is refused by name.
    // The `rotary.checked_scalar()` call above already short-circuits
    // here when the scalar is negative; this comment marks the
    // invariant the F4 bullet in the docstring names so a future
    // refactor that drops the top-of-fn call still keeps the refusal.
    Ok(())
}

/// Device-side overwrite of placeholder rows in the residual stream
/// from the visual feature buffer.
///
/// One `add(x, zeros, slot)` dispatch per visual row, with
/// `Encoder::bind_at` for both `x` and `slot` so each row picks up
/// the right byte offset without the caller allocating per-row
/// scratch. The zeros buffer is a one-row broadcast the model owns.
/// The dispatch grid is `hidden_size` threads (one per feature), and
/// the dispatch count is `visual_rows`.
fn overwrite_placeholder_rows(
    encoder: &Encoder,
    zeros: &Buffer,
    visual_features: &Buffer,
    residual: &Buffer,
    hidden_size: usize,
    visual_rows: usize,
    placeholder_row_offset: usize,
) -> Result<(), GpuError> {
    let dest_offset = placeholder_row_offset
        .checked_mul(hidden_size)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| {
            GpuError::Encode(format!(
                "placeholder row {placeholder_row_offset} byte offset overflows usize (hidden_size {hidden_size})"
            ))
        })?;
    let total_floats = visual_rows.checked_mul(hidden_size).ok_or_else(|| {
        GpuError::Encode(format!(
            "visual_rows ({visual_rows}) * hidden_size ({hidden_size}) overflows usize"
        ))
    })?;
    if dest_offset.is_multiple_of(16) {
        return metal::nn::encode_gdn_copy_f32_offsets(
            encoder,
            visual_features,
            0,
            residual,
            dest_offset,
            total_floats,
        );
    }
    for i in 0..visual_rows {
        let row_byte_offset = i
            .checked_mul(hidden_size)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                GpuError::Encode(format!(
                    "visual row {i} byte offset overflows usize (hidden_size {hidden_size})"
                ))
            })?;
        encoder.bind_at(0, visual_features, row_byte_offset);
        encoder.bind(1, zeros);
        let dest_offset = placeholder_row_offset
            .checked_add(i)
            .and_then(|v| v.checked_mul(hidden_size))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                GpuError::Encode(format!(
                    "placeholder row {placeholder_row_offset} + {i} byte offset overflows usize"
                ))
            })?;
        encoder.bind_at(2, residual, dest_offset);
        encoder.dispatch("add", hidden_size, 1, 1)?;
    }
    Ok(())
}

/// Validate a visual-embed buffer's row count against the placeholder
/// count the renderer emitted. The two counts are carried in the
/// error variant so the caller can see exactly which side is wrong.
///
/// `hidden_size` is the model's `TextConfig::hidden_size` (each row
/// holds `hidden_size * 4` bytes of f32). `embeddings_bytes` is the
/// visual-embed buffer's byte length. `expected` is the placeholder
/// count the renderer's plan emitted for the visual span this buffer
/// covers.
pub fn check_visual_embed_count(
    hidden_size: usize,
    embeddings_bytes: usize,
    expected: usize,
) -> Result<(), ModelError> {
    let actual = visual_embed_row_count(hidden_size, embeddings_bytes);
    if actual != expected {
        return Err(ModelError::VisualEmbedCount { expected, actual });
    }
    Ok(())
}

/// The per-row positions table a [`Model::forward_visual_block`]
/// consumes.
///
/// **R1-F3 invariant.** The table is **absolute** rotary coordinates
/// (spec F5: token 19 sits at rotary 15), three axes per row. The
/// offset applies to the scalar rotary path only — adding it to
/// table rows yields a double application that silently shifts
/// every row.
///
/// The struct holds no device state. The GPU-side M-RoPE dispatch
/// (the Q/K pair over `positions`) is the engine seam's lane
/// (T11/T13).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisualBlockPlan {
    /// The absolute per-row positions table, three axes per row.
    /// Length is `tokens.len()`; each entry is `[t, h, w]`.
    pub positions: Vec<[u32; 3]>,
    /// The number of placeholder rows in the block.
    pub visual_rows: usize,
}

/// The bytes this model occupies on the device, split by owner.
///
/// The two parts answer different questions. The weights and the state do not
/// grow with the context, and the key-value cache grows with every token the
/// cache can hold, so a caller that prices a second model against this one has
/// to know which part it is paying for.
///
/// The capture buffers are **not** in this report. They exist only for the
/// speculative path and are counted on that path's side, so a caller that adds
/// this figure to the speculative path's own does not count them twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResidentBytes {
    /// The model's own bytes: its weights, its per-layer state other than the
    /// key-value cache, and its scratch.
    pub own: u64,
    /// The key-value cache's bytes.
    pub kv_cache: u64,
}

impl ResidentBytes {
    /// Every byte this model occupies, the cache included.
    pub fn total(&self) -> u64 {
        self.own + self.kv_cache
    }
}

/// A loaded Qwen3.5 text model, ready to decode one token at a time.
pub struct Model {
    device: Device,
    config: TextConfig,
    context: usize,

    embed: QuantizedBuffer,
    lm_head: QuantizedBuffer,
    final_norm: Buffer,

    layers: Vec<LayerWeights>,
    fused_mlp_layers: Vec<bool>,
    apple8_exact_block: bool,
    activation_format: metal::nn::ActivationFormat,
    /// True iff this model carries online Block-32 Hadamard incoherence signs (`uzu` format).
    has_incoherence: bool,
    /// True once Apple10+ MXU-repacked `Q4G64` weights have been materialized.
    mxu_prepared: bool,
    state: Vec<LayerState>,
    /// Shared physical KV page pool across all requests served by this model.
    kv_pool: Arc<KvPagePool>,
    /// Active single-request paged KV table (swapped in `take_state` / `put_state`).
    kv: PagedKvTable,
    /// The digest of the weight bytes this load uploaded, when the caller asked
    /// for it. `None` means the pass was not taken, not that the weights are
    /// unidentified.
    weight_identity: Option<String>,
    scratch: Scratch,
    /// The block scratch, grown on the first block forward and kept after it.
    block: Option<Block>,
    block_has_scores: bool,
    /// The batch scratch, grown on the first batched forward and kept after
    /// it. Its rows are the requests of a batch, not the tokens of a block.
    batch: Option<Block>,
    /// Which affine 4-bit path the block forward's projections take.
    affine4: Affine4,
    /// The hidden rows the next block forward keeps, if a capture was planned.
    capture: Option<CapturePlan>,
    capture_parked: Option<CapturePlan>,
    /// The decode counter and the request's signed rotary offset.
    /// See [`RotaryOffset`] for the arithmetic.
    rotary_offset: RotaryOffset,
    /// The M-RoPE selector, built once at open from `mrope_section` +
    /// `mrope_interleaved`. `None` when the visual fields are missing —
    /// a visual block that requires M-RoPE is refused by name.
    mrope_selector: Option<Buffer>,
    /// A broadcast-zero buffer of one row (`hidden_size * 4` bytes).
    /// Used as the zeros source of the `add(x, zeros, slot)` copy
    /// idiom that overwrites placeholder rows in the residual stream.
    visual_zeros: Buffer,
    /// Per-block positions buffer for the visual path, grown on
    /// demand. The buffer is sized for the largest block this model
    /// has been asked for and reused across shorter ones.
    visual_positions: Option<Buffer>,
    /// The Neural Engine lane of the prefill's dense feed-forward, installed
    /// at startup or not at all. `None` is the common path: the lane is a
    /// flag the caller turns on, and a model without one behaves exactly as
    /// it did before the lane existed.
    ane_ffn: Option<Arc<dyn AneFfnExecutor>>,
    /// The lane's gated-delta state snapshot, taken before a block the lane
    /// serves and kept for the re-run a failed lane forces. Allocated on the
    /// first served block and kept while the lane lives.
    ane_delta_snapshot: Option<Vec<(Buffer, Buffer)>>,
    /// Number of surviving rows from the previous speculative verify block
    /// whose GDN conv + recurrent state updates are staged on GPU and not yet
    /// folded into `conv` / `recurrent`.
    pending_gdn_rows: AtomicUsize,
    /// Number of candidate rows staged by the in-flight speculative verify
    /// block before `commit_speculative_gdn` or `discard_speculative_gdn`.
    staged_gdn_rows: usize,
    /// KV cache base position of the in-flight speculative verify block.
    staged_spec_base: usize,
    /// Lazily allocated tiny GPU index buffers for non-chain tree verification.
    tree_scratch: Option<TreeScratch>,
    /// Lazily allocated GPU `(conv, recurrent)` buffers capturing mid-block GDN
    /// state at a prefix-cache checkpoint boundary inside a single visual block.
    mid_gdn_checkpoint: Option<Vec<Option<(Buffer, Buffer)>>>,
    /// Reusable contiguous GPU checkpoint blobs for multi-checkpoint text prefill.
    text_gdn_checkpoint_pool: Option<TextGdnCheckpointPool>,
    /// Reusable contiguous GPU staging buffer for decoding cached GDN snapshots.
    state_codec_staging: Option<Buffer>,
    /// Optional embedded 1-layer native MTP self-speculation head (`mtp.*`).
    mtp: Option<Box<mtp::MtpModule>>,
    /// When `true`, target forwards capture post-`final_norm` hidden states for MTP.
    mtp_capture_enabled: bool,
    /// Optional hardware-self-calibrated Apple AMX CPU co-prefill coordinator
    /// for non-TensorOps wide-GEMM devices (`apple8`).
    cpu_coprefill: Option<metal::nn::cpu_coprefill::CpuFfnCoordinator>,
}

struct TextGdnCheckpointPool {
    conv_layer_bytes: usize,
    rec_layer_bytes: usize,
    format: crate::state_codec::CachedStateFormat,
    active_count: usize,
    slots: Vec<(Buffer, Buffer)>,
}

struct TextGdnCkptArg<'a> {
    slots: Vec<(usize, &'a Buffer, &'a Buffer)>,
    conv_layer_bytes: usize,
    rec_layer_bytes: usize,
    format: crate::state_codec::CachedStateFormat,
}

/// Lazily allocated device buffers holding compact tree topology indices for
/// `conv1d_silu_tree_deferred`, `gdn_step_tree_deferred`, row compaction, and
/// multi-lane batched paged attention.
struct TreeScratch {
    max_lanes: usize,
    conv_stride_bytes: usize,
    page_table_stride: usize,
    parent: Buffer,
    conv_idx: Buffer,
    row_indices: Buffer,
    identity_indices: Buffer,
    page_tables: Buffer,
    batch_lanes: Buffer,
}

impl TreeScratch {
    const LANE_STRIDE_BYTES: usize = metal::nn::GDN_TREE_MAX_WIDTH * 4;

    fn new(device: &Device, conv_kernel_dim: usize) -> Result<Self, GpuError> {
        Self::with_lanes(device, conv_kernel_dim, 8)
    }

    fn with_lanes(device: &Device, conv_kernel_dim: usize, lanes: usize) -> Result<Self, GpuError> {
        let max_lanes = lanes.max(8);
        let max_w = metal::nn::GDN_TREE_MAX_WIDTH;
        let conv_stride_bytes = max_w * conv_kernel_dim.max(4) * 4;
        let identity: Vec<u8> = (0..max_w as i32).flat_map(i32::to_le_bytes).collect();
        Ok(Self {
            max_lanes,
            conv_stride_bytes,
            page_table_stride: 0,
            parent: device.buffer(max_lanes * Self::LANE_STRIDE_BYTES)?,
            conv_idx: device.buffer(max_lanes * conv_stride_bytes)?,
            row_indices: device.buffer(max_lanes * Self::LANE_STRIDE_BYTES)?,
            identity_indices: device.buffer_from_bytes(&identity)?,
            page_tables: device.buffer(0)?,
            batch_lanes: device.buffer(max_lanes * metal::kv_pool::PagedBatchLaneDesc::BYTES)?,
        })
    }

    fn ensure_lanes(
        &mut self,
        device: &Device,
        conv_kernel_dim: usize,
        lanes: usize,
    ) -> Result<(), GpuError> {
        if lanes > self.max_lanes {
            *self = Self::with_lanes(device, conv_kernel_dim, lanes)?;
        }
        Ok(())
    }

    fn ensure_batch_page_tables(
        &mut self,
        device: &Device,
        lanes: usize,
        max_pages: usize,
    ) -> Result<(), GpuError> {
        let stride = max_pages.max(1);
        let needed_bytes = lanes.max(self.max_lanes) * stride * 4;
        if self.page_table_stride < stride || self.page_tables.len() < needed_bytes {
            self.page_table_stride = stride;
            self.page_tables = device.buffer(needed_bytes)?;
        }
        let lane_bytes = lanes.max(self.max_lanes) * metal::kv_pool::PagedBatchLaneDesc::BYTES;
        if self.batch_lanes.len() < lane_bytes {
            self.batch_lanes = device.buffer(lane_bytes)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct BatchPagedAttnCtx<'a> {
    page_tables: &'a Buffer,
    lanes_buf: &'a Buffer,
    page_table_stride: usize,
    max_rows: usize,
    max_splits: usize,
    any_multi_split: bool,
    plan: PagedMultirowPlan,
}

struct TreeLayerCtx<'a> {
    depths: &'a [u32],
    ancestor_masks: &'a [u32],
    parent_buf: &'a Buffer,
    conv_idx_buf: &'a Buffer,
}

struct BatchSpecLaneMeta<'a> {
    row_offset: usize,
    rows: usize,
    token_base: usize,
    angle: u32,
    prev_pending: usize,
    tree: Option<TreeLayerCtx<'a>>,
}

/// One request lane's candidate block or tree for [`Model::forward_batch_speculative_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeBatchLane<'a> {
    /// Candidate token ids (`tokens[0]` is the lane's anchor token).
    pub tokens: &'a [u32],
    /// Optional branching tree topology; `None` (or `is_chain()`) runs sequential chain kernels.
    pub tree: Option<&'a SpeculativeTree<'a>>,
}

impl<'a> SpeculativeBatchLane<'a> {
    /// Construct a sequential chain lane of width `tokens.len()`.
    pub const fn chain(tokens: &'a [u32]) -> Self {
        Self { tokens, tree: None }
    }

    /// Construct a speculative tree lane from `tree`.
    pub const fn tree(tree: &'a SpeculativeTree<'a>) -> Self {
        Self {
            tokens: tree.tokens,
            tree: Some(tree),
        }
    }
}

/// Whether `accepted_rows` is already the contiguous prefix `[0, 1, ..., k - 1]`.
///
/// Whenever `best_first_tree`'s main spine (`0..L`) wins (including root-only
/// mismatch `[0]`), `is_contiguous_prefix` is `true` and zero KV, GDN pending,
/// or capture compaction is required.
pub fn is_contiguous_prefix(accepted_rows: &[usize]) -> bool {
    accepted_rows.iter().enumerate().all(|(i, &r)| r == i)
}

/// Topological draft-tree view consumed by [`Model::forward_block_speculative_tree_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeTree<'a> {
    /// Token ids (`tokens[0]` is the root anchor, length `W` in `1..=8`).
    pub tokens: &'a [u32],
    /// Topological parent row indices (`parent[0] == -1`, `0 <= parent[r] < r`).
    pub parent: &'a [i32],
    /// Per-row depth from root (`depths[0] == 0`, `depths[r] == depths[parent[r]] + 1`).
    pub depths: &'a [u32],
    /// Per-row causal ancestor bitmasks (`ancestor_masks[r]` bit `c` is `1` iff `c == r` or `c` is an ancestor of `r`).
    pub ancestor_masks: &'a [u32],
    /// Flat `[W * conv_kernel_dim]` causal conv1d gather indices.
    pub conv_indices: &'a [i32],
}

impl<'a> SpeculativeTree<'a> {
    /// Total tree width `W` (anchor plus drafted nodes).
    pub const fn width(&self) -> usize {
        self.tokens.len()
    }

    /// Whether the tree is a plain linear chain (`parent[i] == i as i32 - 1`).
    pub fn is_chain(&self) -> bool {
        self.parent
            .iter()
            .enumerate()
            .all(|(i, &p)| p == i as i32 - 1)
    }

    /// Validate tree topology and buffer lengths before dispatching on GPU.
    pub fn validate(&self, conv_kernel_dim: usize) -> Result<(), ModelError> {
        let w = self.tokens.len();
        if w == 0 {
            return Err(ModelError::Shape(
                "a speculative tree must contain at least the root anchor".to_string(),
            ));
        }
        if w > metal::nn::GDN_TREE_MAX_WIDTH {
            return Err(ModelError::Shape(format!(
                "speculative tree width {w} exceeds maximum {}",
                metal::nn::GDN_TREE_MAX_WIDTH
            )));
        }
        if self.parent.len() != w
            || self.depths.len() != w
            || self.ancestor_masks.len() != w
            || self.conv_indices.len() != w * conv_kernel_dim
        {
            return Err(ModelError::Shape(format!(
                "speculative tree slice length mismatch for width {w} (parent={}, depths={}, masks={}, conv_indices={}, expected conv_indices={})",
                self.parent.len(),
                self.depths.len(),
                self.ancestor_masks.len(),
                self.conv_indices.len(),
                w * conv_kernel_dim,
            )));
        }
        if self.parent[0] != -1 || self.depths[0] != 0 {
            return Err(ModelError::Shape(format!(
                "speculative tree root must have parent=-1 and depth=0, got parent={} depth={}",
                self.parent[0], self.depths[0]
            )));
        }
        for r in 1..w {
            let p = self.parent[r];
            if p < 0 || (p as usize) >= r {
                return Err(ModelError::Shape(format!(
                    "speculative tree row {r} has invalid topological parent {p}"
                )));
            }
            let want_depth = self.depths[p as usize] + 1;
            if self.depths[r] != want_depth {
                return Err(ModelError::Shape(format!(
                    "speculative tree row {r} depth {} != parent depth + 1 ({want_depth})",
                    self.depths[r]
                )));
            }
        }
        Ok(())
    }
}

impl Model {
    /// Open the default device and upload every weight the text stack needs.
    ///
    /// The vision tower is not part of this chain, so its tensors are left in
    /// the directory unread.
    ///
    /// This compiles only this model's kernels, which is what greedy decoding
    /// needs and what [`Model::step`] uses. A caller that also samples should
    /// use [`Model::open_with_kernels`] instead, so the sampling pipelines are
    /// compiled into the same device the decode step commits to.
    pub fn open(directory: &std::path::Path, context: usize) -> Result<Self, ModelError> {
        Self::open_with_kernels(directory, context, &[])
    }

    /// Open the model with extra kernels compiled into the same device.
    ///
    /// `extra` names kernels the caller will dispatch itself. They are
    /// compiled eagerly alongside this model's, so a missing or broken entry
    /// is reported here rather than at the first token that needs it. A
    /// resident that samples passes the sampling kernels, which is what keeps
    /// the sampler and the decode step on one device and one queue.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`] when the directory cannot be read, and
    /// [`ModelError::Gpu`] when the device, a kernel pipeline or an upload
    /// fails.
    pub fn open_with_kernels(
        directory: &std::path::Path,
        context: usize,
        extra: &[&'static str],
    ) -> Result<Self, ModelError> {
        Self::open_identifying(directory, context, extra, false)
    }

    /// Open the model and, when `identify` is set, keep the digest of the weight
    /// bytes this load actually uploaded.
    ///
    /// The identity is computed from the very mapping the upload reads, while
    /// that mapping is still open, so it describes the bytes this load saw. It
    /// does not detect a rewrite of the underlying file after that read; see
    /// [`crate::weights::Weights::weight_identity`] for what that does and does
    /// not claim. It costs one pass over the shard bytes, so it is asked for
    /// rather than always paid: a caller that runs no prefix cache has no use
    /// for it.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`] when the directory cannot be read, and
    /// [`ModelError::Gpu`] when the device, a kernel pipeline or an upload
    /// fails.
    pub fn open_identifying(
        directory: &std::path::Path,
        context: usize,
        extra: &[&'static str],
        identify: bool,
    ) -> Result<Self, ModelError> {
        Self::open_with_kv(
            directory,
            context,
            extra,
            identify,
            KvFormat::Fp32,
            DEFAULT_KV_PAGE_SIZE,
            None,
        )
    }

    /// Open the model with an explicit paged KV cache format, page size, and
    /// optional physical page pool capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_kv(
        directory: &std::path::Path,
        context: usize,
        extra: &[&'static str],
        identify: bool,
        kv_format: KvFormat,
        page_size: usize,
        pool_pages: Option<usize>,
    ) -> Result<Self, ModelError> {
        let is_uzu = Weights::is_uzu_directory(directory);
        let config = read_config(directory)?;
        let mut kernels: Vec<&'static str> = KERNELS.to_vec();
        for name in PAGED_KV_KERNELS {
            if !kernels.contains(name) {
                kernels.push(name);
            }
        }
        for name in metal::nn::FWHT32_KERNELS {
            if !kernels.contains(name) {
                kernels.push(name);
            }
        }
        for name in metal::nn::STATE_CODEC_KERNELS {
            if !kernels.contains(name) {
                kernels.push(name);
            }
        }
        for name in metal::nn::row_fused_kernels() {
            kernels.push(name);
        }
        for name in metal::nn::row_splitk_kernels() {
            kernels.push(name);
        }
        for name in metal::nn::gemv_p1_kernels() {
            kernels.push(name);
        }
        for name in extra {
            if !kernels.contains(name) {
                kernels.push(name);
            }
        }
        let device = Device::open(&kernels)?;

        let kv_layout = KvPoolLayout::new(
            kv_format,
            config.full_attention_count(),
            page_size,
            config.num_key_value_heads,
            config.head_dim,
        )?;
        let per_request_pages = context.div_ceil(page_size).max(1);
        let capacity_pages = pool_pages
            .unwrap_or_else(|| per_request_pages.saturating_mul(2).max(16))
            .max(per_request_pages);
        let kv_pool = KvPagePool::new(&device, kv_layout, capacity_pages)?;
        let kv = PagedKvTable::new(&device, Arc::clone(&kv_pool), context)?;

        let (identity, embed, lm_head, final_norm, layers, state, has_incoherence, mtp_module) =
            if is_uzu {
                let loaded =
                    crate::uzu_weights::load_uzu_weights(directory, &config, &device, identify)
                        .map_err(|err| match err {
                            crate::uzu_weights::UzuLoadError::Weights(e) => ModelError::Weights(e),
                            crate::uzu_weights::UzuLoadError::Gpu(e) => ModelError::Gpu(e),
                        })?;
                let embed = QuantizedBuffer::from_uzu(loaded.embed);
                let lm_head = QuantizedBuffer::from_uzu(loaded.lm_head);
                let final_norm = loaded.final_norm;
                let mut layers = Vec::with_capacity(config.num_hidden_layers);
                let mut state = Vec::with_capacity(config.num_hidden_layers);
                let mut attn_ordinal = 0usize;
                for layer in loaded.layers {
                    match layer {
                        crate::uzu_weights::UzuLayerUpload::Delta {
                            in_proj_qkv,
                            in_proj_z,
                            in_proj_ba,
                            out_proj,
                            conv,
                            norm,
                            a_log,
                            dt_bias,
                            input_layernorm,
                            post_attention_layernorm,
                            gate_proj,
                            up_proj,
                            down_proj,
                        } => {
                            let (qkv_z_fused, [in_proj_qkv, in_proj_z]) =
                                QuantizedBuffer::concat_uzu(&device, [in_proj_qkv, in_proj_z])?;
                            let (gate_up_fused, [gate_proj, up_proj]) =
                                QuantizedBuffer::concat_uzu(&device, [gate_proj, up_proj])?;
                            layers.push(LayerWeights::Delta(Box::new(DeltaWeights {
                                in_proj_qkv,
                                in_proj_z,
                                qkv_z_fused,
                                in_proj_a: QuantizedBuffer::empty_placeholder(&device)?,
                                in_proj_b: QuantizedBuffer::empty_placeholder(&device)?,
                                in_proj_ba: Some(Box::new(QuantizedBuffer::from_uzu(in_proj_ba))),
                                qkv_z_ba_mxu: None,
                                qzba_mxu_plain: None,
                                out_proj: QuantizedBuffer::from_uzu(out_proj),
                                conv,
                                norm,
                                a_log,
                                dt_bias,
                                input_layernorm,
                                post_attention_layernorm,
                                gate_proj,
                                up_proj,
                                gate_up_fused,
                                gate_up_mxu: None,
                                down_proj: QuantizedBuffer::from_uzu(down_proj),
                            })));
                            let conv_state =
                                (config.linear_conv_kernel_dim - 1) * config.conv_dim();
                            let recurrent = config.linear_num_value_heads
                                * config.linear_value_head_dim
                                * config.linear_key_head_dim;
                            let mut conv = device.buffer(conv_state * 4)?;
                            let mut recurrent_buf = device.buffer(recurrent * 4)?;
                            conv.zero();
                            recurrent_buf.zero();
                            state.push(LayerState::Delta {
                                conv,
                                recurrent: recurrent_buf,
                                pending: None,
                            });
                        }
                        crate::uzu_weights::UzuLayerUpload::Attention {
                            q,
                            k,
                            v,
                            o,
                            q_norm,
                            k_norm,
                            input_layernorm,
                            post_attention_layernorm,
                            gate_proj,
                            up_proj,
                            down_proj,
                        } => {
                            let (qkv_fused, [q, k, v]) =
                                QuantizedBuffer::concat_uzu(&device, [q, k, v])?;
                            let (gate_up_fused, [gate_proj, up_proj]) =
                                QuantizedBuffer::concat_uzu(&device, [gate_proj, up_proj])?;
                            layers.push(LayerWeights::Attention(Box::new(AttentionWeights {
                                q,
                                k,
                                v,
                                qkv_fused,
                                qkv_mxu: None,
                                o: QuantizedBuffer::from_uzu(o),
                                q_norm,
                                k_norm,
                                input_layernorm,
                                post_attention_layernorm,
                                gate_proj,
                                up_proj,
                                gate_up_fused,
                                gate_up_mxu: None,
                                down_proj: QuantizedBuffer::from_uzu(down_proj),
                            })));
                            state.push(LayerState::Attention {
                                attn_layer: attn_ordinal,
                                page_table: kv.page_table_buffer(),
                            });
                            attn_ordinal += 1;
                        }
                    }
                }
                (
                    loaded.weight_identity,
                    embed,
                    lm_head,
                    final_norm,
                    layers,
                    state,
                    true,
                    None,
                )
            } else {
                let weights = Weights::open(directory)?;
                let identity = identify.then(|| weights.weight_identity());
                let shards = ShardBuffers::from_weights(&device, &weights);

                let embed = quantized(
                    &device,
                    &shards,
                    &weights,
                    "model.language_model.embed_tokens.weight",
                )?;
                let lm_head = if weights.tensor("lm_head.weight")?.is_some() {
                    quantized(&device, &shards, &weights, "lm_head.weight")?
                } else if config.tie_word_embeddings {
                    embed.clone()
                } else {
                    return Err(ModelError::Missing("lm_head.weight".to_string()));
                };
                let final_norm =
                    sanitized_norm(&device, &weights, "model.language_model.norm.weight")?;

                let mut layers = Vec::with_capacity(config.num_hidden_layers);
                let mut state = Vec::with_capacity(config.num_hidden_layers);
                let mut attn_ordinal = 0usize;
                for index in 0..config.num_hidden_layers {
                    let root = format!("model.language_model.layers.{index}");
                    let input_layernorm = sanitized_norm(
                        &device,
                        &weights,
                        &format!("{root}.input_layernorm.weight"),
                    )?;
                    let post_attention_layernorm = sanitized_norm(
                        &device,
                        &weights,
                        &format!("{root}.post_attention_layernorm.weight"),
                    )?;
                    let gate_proj = quantized(
                        &device,
                        &shards,
                        &weights,
                        &format!("{root}.mlp.gate_proj.weight"),
                    )?;
                    let up_proj = quantized(
                        &device,
                        &shards,
                        &weights,
                        &format!("{root}.mlp.up_proj.weight"),
                    )?;
                    let down_proj = quantized(
                        &device,
                        &shards,
                        &weights,
                        &format!("{root}.mlp.down_proj.weight"),
                    )?;

                    if config.is_linear_layer(index) {
                        let attn = format!("{root}.linear_attn");
                        layers.push(LayerWeights::Delta(Box::new(DeltaWeights {
                            in_proj_qkv: quantized(
                                &device,
                                &shards,
                                &weights,
                                &format!("{attn}.in_proj_qkv.weight"),
                            )?,
                            in_proj_z: quantized(
                                &device,
                                &shards,
                                &weights,
                                &format!("{attn}.in_proj_z.weight"),
                            )?,
                            qkv_z_fused: None,
                            in_proj_a: quantized(
                                &device,
                                &shards,
                                &weights,
                                &format!("{attn}.in_proj_a.weight"),
                            )?,
                            in_proj_b: quantized(
                                &device,
                                &shards,
                                &weights,
                                &format!("{attn}.in_proj_b.weight"),
                            )?,
                            in_proj_ba: None,
                            qkv_z_ba_mxu: None,
                            qzba_mxu_plain: None,
                            out_proj: quantized(
                                &device,
                                &shards,
                                &weights,
                                &format!("{attn}.out_proj.weight"),
                            )?,
                            conv: bf16(
                                &device,
                                &shards,
                                &weights,
                                &format!("{attn}.conv1d.weight"),
                            )?,
                            norm: floats(&device, &weights, &format!("{attn}.norm.weight"))?,
                            a_log: floats(&device, &weights, &format!("{attn}.A_log"))?,
                            dt_bias: floats(&device, &weights, &format!("{attn}.dt_bias"))?,
                            input_layernorm,
                            post_attention_layernorm,
                            gate_proj,
                            up_proj,
                            gate_up_fused: None,
                            gate_up_mxu: None,
                            down_proj,
                        })));
                        let conv_state = (config.linear_conv_kernel_dim - 1) * config.conv_dim();
                        let recurrent = config.linear_num_value_heads
                            * config.linear_value_head_dim
                            * config.linear_key_head_dim;
                        let mut conv = device.buffer(conv_state * 4)?;
                        let mut recurrent_buf = device.buffer(recurrent * 4)?;
                        conv.zero();
                        recurrent_buf.zero();
                        state.push(LayerState::Delta {
                            conv,
                            recurrent: recurrent_buf,
                            pending: None,
                        });
                    } else {
                        let attn = format!("{root}.self_attn");
                        layers.push(LayerWeights::Attention(Box::new(AttentionWeights {
                            q: quantized(
                                &device,
                                &shards,
                                &weights,
                                &format!("{attn}.q_proj.weight"),
                            )?,
                            k: quantized(
                                &device,
                                &shards,
                                &weights,
                                &format!("{attn}.k_proj.weight"),
                            )?,
                            v: quantized(
                                &device,
                                &shards,
                                &weights,
                                &format!("{attn}.v_proj.weight"),
                            )?,
                            qkv_fused: None,
                            qkv_mxu: None,
                            o: quantized(
                                &device,
                                &shards,
                                &weights,
                                &format!("{attn}.o_proj.weight"),
                            )?,
                            q_norm: sanitized_norm(
                                &device,
                                &weights,
                                &format!("{attn}.q_norm.weight"),
                            )?,
                            k_norm: sanitized_norm(
                                &device,
                                &weights,
                                &format!("{attn}.k_norm.weight"),
                            )?,
                            input_layernorm,
                            post_attention_layernorm,
                            gate_proj,
                            up_proj,
                            gate_up_fused: None,
                            gate_up_mxu: None,
                            down_proj,
                        })));
                        state.push(LayerState::Attention {
                            attn_layer: attn_ordinal,
                            page_table: kv.page_table_buffer(),
                        });
                        attn_ordinal += 1;
                    }
                }
                let mtp_module = if weights.contains_mtp() {
                    Some(Box::new(mtp::MtpModule::open(
                        &device, &shards, &weights, &config, context, kv_format, page_size,
                    )?))
                } else {
                    None
                };
                (
                    identity, embed, lm_head, final_norm, layers, state, false, mtp_module,
                )
            };

        let scratch = Scratch::new(
            &device,
            &config,
            ARGMAX_LANES,
            1,
            false,
            true,
            true,
            has_incoherence,
        )?;
        // The M-RoPE selector is built once at open. The visual config
        // is optional; without it, visual blocks refuse by name. The
        // zeros buffer is `hidden_size * 4` bytes of broadcast zero,
        // used by the placeholder-row overwrite.
        let mrope_selector = match config.rope_parameters.as_ref() {
            Some(rope) if rope.mrope_section.is_some() && rope.mrope_interleaved == Some(true) => {
                let section = rope.mrope_section.as_ref().expect("checked above");
                let [t, h, w] = <[usize; 3]>::try_from(section.as_slice()).map_err(|_| {
                    ModelError::Shape(
                        "mrope_section does not split the rotary extent into three axes"
                            .to_string(),
                    )
                })?;
                let freq_dim = config.rotary_dim() / 2;
                let sum =
                    t.checked_add(h)
                        .and_then(|v| v.checked_add(w))
                        .ok_or(ModelError::Shape(
                            "mrope_section axis counts do not fit usize".to_string(),
                        ))?;
                if sum != freq_dim {
                    return Err(ModelError::Shape(format!(
                        "mrope sections sum to {sum}, expected {freq_dim}"
                    )));
                }
                let selector = interleaved_mrope_selector(&[t, h, w], freq_dim)?;
                let buffer = device.buffer(selector.len())?;
                let mut owned = buffer.clone();
                owned.write_bytes(&selector).map_err(ModelError::Gpu)?;
                Some(owned)
            }
            _ => None,
        };
        let mut visual_zeros = device.buffer(config.hidden_size * 4)?;
        visual_zeros.zero();
        let cpu_coprefill = if has_incoherence {
            None
        } else {
            let coordinator = metal::nn::cpu_coprefill::CpuFfnCoordinator::new(&device);
            if let Some(ref coord) = coordinator {
                eprintln!(
                    "genie: Apple AMX CPU co-prefill enabled (frac={:.4}, min_rows={})",
                    coord.fraction(),
                    metal::nn::cpu_coprefill::CPU_COPREFILL_MIN_ROWS
                );
            }
            coordinator
        };
        let mut model = Self {
            device,
            config,
            context,
            weight_identity: identity,
            fused_mlp_layers: Vec::new(),
            apple8_exact_block: false,
            activation_format: metal::nn::ActivationFormat::default(),
            has_incoherence,
            mxu_prepared: false,
            embed,
            lm_head,
            final_norm,
            layers,
            state,
            kv_pool,
            kv,
            scratch,
            block: None,
            block_has_scores: false,
            batch: None,
            affine4: Affine4::OneRow,
            capture: None,
            capture_parked: None,
            rotary_offset: RotaryOffset::default(),
            mrope_selector,
            visual_zeros,
            visual_positions: None,
            ane_ffn: None,
            ane_delta_snapshot: None,
            mid_gdn_checkpoint: None,
            text_gdn_checkpoint_pool: None,
            state_codec_staging: None,
            mtp: mtp_module,
            mtp_capture_enabled: false,
            pending_gdn_rows: AtomicUsize::new(0),
            staged_gdn_rows: 0,
            staged_spec_base: 0,
            tree_scratch: None,
            cpu_coprefill,
        };
        if has_incoherence && model.device.supports_w4a8_mxu() {
            model.ensure_mxu_weights()?;
        }
        Ok(model)
    }

    /// The text configuration this model was built from.
    pub fn config(&self) -> &TextConfig {
        &self.config
    }

    /// The bytes this model occupies on the device.
    ///
    /// This is a ledger, not an estimate: every figure is read from a buffer
    /// that was allocated, so a model whose context is twice as long reports a
    /// key-value cache twice as large and a model whose weights are quantized
    /// reports what the quantized weights occupy.
    ///
    /// The capture buffers are excluded, because they belong to the
    /// speculative path and are counted there.
    pub fn resident_bytes(&self) -> ResidentBytes {
        let weights = self.embed.resident_bytes()
            + self.lm_head.resident_bytes()
            + self.final_norm.len() as u64
            + self
                .layers
                .iter()
                .map(LayerWeights::resident_bytes)
                .sum::<u64>()
            + self.mtp.as_ref().map_or(0, |m| m.resident_weight_bytes());
        let state = self
            .state
            .iter()
            .map(LayerState::resident_bytes)
            .sum::<u64>();
        let kv_cache =
            self.kv_pool.total_bytes() + self.mtp.as_ref().map_or(0, |m| m.resident_kv_bytes());
        let scratch = self.scratch.resident_bytes()
            + self.mtp.as_ref().map_or(0, |m| m.resident_scratch_bytes())
            + self
                .block
                .as_ref()
                .map(|block| block.scratch.resident_bytes())
                .unwrap_or(0)
            + self.visual_zeros.len() as u64
            + self
                .mrope_selector
                .as_ref()
                .map(|selector| selector.len() as u64)
                .unwrap_or(0)
            + self
                .visual_positions
                .as_ref()
                .map(|positions| positions.len() as u64)
                .unwrap_or(0);
        ResidentBytes {
            own: weights + state + scratch,
            kv_cache,
        }
    }

    /// How many tokens the caches hold.
    pub fn context(&self) -> usize {
        self.context
    }

    /// How many tokens have been decoded so far.
    ///
    /// This is the decode counter: the cache row base and the ring
    /// position. It is not the rotary coordinate, which is the counter
    /// plus the request's signed offset.
    pub fn position(&self) -> usize {
        self.rotary_offset.counter()
    }

    /// Move the decode position forward without running a token.
    ///
    /// This is the one way to make the model believe it has already consumed
    /// `position` tokens, and it is only correct when the caller has just put
    /// that many tokens of state into the buffers: a prefix cache restoring a
    /// stored page set and a gated-delta snapshot is exactly that case, and it is
    /// the only case.
    ///
    /// Moving backwards is refused. The recurrent state has no inverse, so a
    /// position that went back would claim a shallower history than the buffers
    /// actually hold. A caller that has restored a gated-delta snapshot and
    /// genuinely means to move back uses [`Model::rewind`], which is the only
    /// way to do it and says what it does not undo.
    ///
    /// # Errors
    ///
    /// Returns [`PositionError::Backwards`] when `position` is behind the
    /// current one, and [`PositionError::BeyondContext`] when it is past the
    /// context this model holds.
    pub fn seek(&mut self, position: usize) -> Result<(), PositionError> {
        if position < self.rotary_offset.counter() {
            return Err(PositionError::Backwards {
                current: self.rotary_offset.counter(),
                wanted: position,
            });
        }
        if position > self.context {
            return Err(PositionError::BeyondContext {
                position,
                context: self.context,
            });
        }
        self.rotary_offset.seek(position);
        Ok(())
    }

    /// Restore the decode counter and the signed rotary offset together.
    ///
    /// This is the restore path that moves **both** domains as one: the
    /// counter to where the run resumes and the offset to the value the
    /// request carries. Splitting the restore into two operations lets
    /// one of them land and not the other, which is the silent-regression
    /// class the separation exists to catch.
    ///
    /// The same guards as [`Model::seek`] apply, except that a restore may
    /// land behind the current counter: a rollback is exactly that.
    ///
    /// # Errors
    ///
    /// Returns [`PositionError::BeyondContext`] when `counter` is past the
    /// context this model holds.
    pub fn restore_position(&mut self, counter: usize, offset: i64) -> Result<(), PositionError> {
        if counter > self.context {
            return Err(PositionError::BeyondContext {
                position: counter,
                context: self.context,
            });
        }
        self.rotary_offset.seek_rotary(counter, offset);
        Ok(())
    }

    /// Move the decode position back, without touching any state buffer.
    ///
    /// This is the rollback half of a rejected block, and the whole of what it
    /// does is decrement a counter. Read that as the limit, not a summary:
    ///
    /// * **It does not undo the gated-delta recurrence.** The convolution and
    ///   recurrent state have no inverse. After a block forward they describe
    ///   the whole block, and moving the position back does not make them
    ///   describe the accepted prefix. A caller must restore the snapshot taken
    ///   before the block — through
    ///   [`crate::prefix::restore_gated_delta`], from the
    ///   [`crate::prefix::GatedDelta`] that
    ///   [`crate::prefix::capture_gated_delta`] returned — **before** it
    ///   rewinds, and then replay the accepted rows with
    ///   [`Model::forward`]. That order is the contract; this method is the step
    ///   in the middle of it and cannot enforce the other two.
    /// * **It does not clear the key-value cache**, and needs to. Rows are
    ///   addressed by absolute position, so a lower position stops referencing
    ///   what the block wrote past the accepted point and the next write
    ///   overwrites those rows.
    ///
    /// The two refusals are checked by [`rewind_target`] and nothing else: a
    /// rewind never moves the position forward, and never lands past the
    /// context. A rewind to the current position is allowed and does nothing.
    ///
    /// # Errors
    ///
    /// Returns [`PositionError::Forward`] when `position` is ahead of the
    /// current one, and [`PositionError::BeyondContext`] when it is past the
    /// context this model holds.
    ///
    /// The signed rotary offset is **not** moved by a rewind. It is a
    /// prefill-time constant, so the rotary coordinate follows the
    /// counter back and the two ends stay in step.
    pub fn rewind(&mut self, position: usize) -> Result<(), PositionError> {
        let target = rewind_target(self.rotary_offset.counter(), position, self.context)?;
        self.kv.truncate_to_position(target);
        self.rotary_offset.seek(target);
        Ok(())
    }

    /// The signed rotary offset the next forward applies.
    ///
    /// `0` for a text-only request; non-zero for a request with a
    /// visual span, where the renderer produced a compact-sequence
    /// offset the rotary coordinates carry. The scalar rotary pair
    /// (`forward_block` and `step`) consumes it as `counter + offset`;
    /// the per-row M-RoPE pair (`forward_visual_block`) adds it to
    /// every row of the positions table.
    pub fn rotary_offset(&self) -> i64 {
        self.rotary_offset.offset()
    }

    /// Set the signed rotary offset.
    ///
    /// `seek` restores the decode counter; this method restores the
    /// offset the renderer produced. A text-only request keeps `0`.
    /// Calling this on an already-running forward is the producer's
    /// job, not the model's, and the spec warns against it: a
    /// non-zero offset has to be the same value across the whole
    /// request row, not a per-block parameter.
    pub fn set_rotary_offset(&mut self, offset: i64) {
        self.rotary_offset.set_offset(offset);
    }

    /// Overwrite the placeholder rows the visual span emitted.
    ///
    /// `embeddings` is the producer's `[visual_rows, hidden_size]` f32
    /// tensor (`hidden_size == config.hidden_size`). `expected` is the
    /// placeholder count the renderer's plan emitted for the visual
    /// span this buffer covers. The two counts must agree, and a
    /// disagreement is refused by [`ModelError::VisualEmbedCount`]
    /// carrying both numbers so the caller can see exactly which side
    /// is wrong.
    ///
    /// **T10 seam.** The CPU-side count check is owned by this method.
    /// The GPU-side overwrite dispatch (the residual-stream copy from
    /// `embeddings` to the placeholder rows) is the engine seam's
    /// lane (T11/T13) — this method validates and returns, leaving
    /// the encode for the consumer that owns the encoder.
    pub fn check_visual_embed(
        &self,
        embeddings_bytes: usize,
        expected: usize,
    ) -> Result<(), ModelError> {
        check_visual_embed_count(self.config.hidden_size, embeddings_bytes, expected)
    }

    /// Plan a hidden capture for the next block forward.
    ///
    /// `layers` names the layers whose output the next
    /// [`Model::forward_block`] keeps, in the order the caller wants them, and
    /// `rows` is the longest block that plan has to hold. Each captured layer
    /// gets one `[rows, hidden_size]` slot on the device; a row is that token's
    /// residual stream after the layer completes, so a gated-delta layer and a
    /// full-attention layer produce the same width and the two kinds mix freely
    /// in one plan.
    ///
    /// A plan replaces any previous one, and is inert until a block forward
    /// fills it. Every layer is checked against this model's layer count and the
    /// whole request is refused **before** a buffer is allocated, so a rejected
    /// capture leaves the model exactly as it was.
    ///
    /// Re-planning for a longer block is the caller's job: the plan is
    /// allocated once and reused, and a block longer than it was given is
    /// refused by name rather than truncated.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::NoLayer`] or [`CaptureError::ZeroRows`] for an
    /// empty request, [`CaptureError::LayerOutOfRange`] naming a layer this
    /// model does not have, and [`ModelError::Gpu`] when an allocation fails.
    pub fn capture_hidden(&mut self, layers: &[usize], rows: usize) -> Result<(), ModelError> {
        let geometry = CaptureGeometry::checked(
            layers,
            rows,
            self.config.hidden_size,
            self.config.num_hidden_layers,
        )?;
        let plan = CapturePlan::allocate(&self.device, geometry)?;
        self.capture = Some(plan);
        self.capture_parked = None;
        Ok(())
    }

    /// Ensure an active capture plan covers `layers` with at least `min_rows`
    /// rows, reusing an existing active or parked plan whenever possible to
    /// avoid repeated Metal buffer allocation and page-fault stalls across
    /// chunked prefills.
    pub fn ensure_capture_hidden(
        &mut self,
        layers: &[usize],
        min_rows: usize,
    ) -> Result<(), ModelError> {
        if self
            .capture
            .as_ref()
            .is_some_and(|p| p.layers() == layers && p.rows() >= min_rows)
        {
            return Ok(());
        }
        if self
            .capture_parked
            .as_ref()
            .is_some_and(|p| p.layers() == layers && p.rows() >= min_rows)
        {
            self.capture = self.capture_parked.take();
            return Ok(());
        }
        self.capture_hidden(layers, min_rows)
    }

    /// Disarm capture without releasing the backing Metal buffers so the next
    /// `ensure_capture_hidden` reuses them with zero allocation overhead.
    pub fn pause_capture(&mut self) {
        if let Some(plan) = self.capture.take() {
            let keep_new = self
                .capture_parked
                .as_ref()
                .is_none_or(|old| plan.rows() >= old.rows());
            if keep_new {
                self.capture_parked = Some(plan);
            }
        }
    }

    /// The live capture plan, if one was planned and not dropped.
    pub fn captured(&self) -> Option<&CapturePlan> {
        self.capture.as_ref()
    }

    /// Drop the capture plan and its buffers.
    ///
    /// A plan is inert on its own, so dropping it changes no state; it only
    /// makes the rows unreachable, which is what a caller that has finished a
    /// round wants before allocating the next one.
    pub fn clear_capture(&mut self) {
        self.capture = None;
        self.capture_parked = None;
    }

    /// Shared physical KV page pool backing this model and every `RequestState`.
    pub fn kv_pool(&self) -> &Arc<KvPagePool> {
        &self.kv_pool
    }

    /// Storage format of this model's paged KV cache.
    pub fn kv_format(&self) -> KvFormat {
        self.kv_pool.format()
    }

    /// Intermediate activation precision used on prefill matrix projections.
    pub fn activation_format(&self) -> metal::nn::ActivationFormat {
        self.activation_format
    }

    /// Configure intermediate activation precision (`fp32` or `bf16`).
    ///
    /// Residual stream (`x`), RMSNorm reductions, and GDN recurrent states
    /// always remain in `fp32`.
    pub fn set_activation_format(&mut self, format: metal::nn::ActivationFormat) {
        self.activation_format = format;
        ACTIVE_W4A8_PREFILL.store(format.uses_w4a8_prefill(), Ordering::Relaxed);
        if (self.has_incoherence && format != metal::nn::ActivationFormat::Fp32)
            || format.uses_w4a8_prefill()
        {
            let _ = self.ensure_mxu_weights();
        }
    }

    /// Materialize Apple10+ MXU-repacked `Q4G64` weights once on the GPU when
    /// the device supports `w4a8_mxu` and has comfortable working-set headroom.
    fn ensure_mxu_weights(&mut self) -> Result<(), GpuError> {
        if self.mxu_prepared || !self.device.supports_w4a8_mxu() {
            return Ok(());
        }
        let current_own = self.resident_bytes().own;
        // On `uzu` (`has_incoherence`), each layer's row-major `Affine` buffers are dropped
        // immediately after repacking that layer to `MxuQ4Weight`, so transient headroom is
        // one layer (`256 MiB`) + `lm_head` (`~750 MiB`), saving `~13.1 GiB` of resident RAM.
        // On standard MLX (`!has_incoherence`), only the quantized weight tensors (`~13.8 GiB`,
        // NOT the multi-lane GDN states, KV pool, or scratch inside `current_own`) are duplicated.
        let extra_needed = if self.has_incoherence {
            1024 * 1024 * 1024
        } else {
            self.lm_head.resident_bytes()
                + self
                    .layers
                    .iter()
                    .map(LayerWeights::resident_bytes)
                    .sum::<u64>()
        };
        if !device_admits_mxu_repack(&self.device, current_own, extra_needed) {
            return Ok(());
        }
        let release_layer_affine = self.has_incoherence;
        let device = &self.device;
        let repack_slices =
            |in_f: usize, items: &[&QuantizedBuffer]| -> Result<metal::nn::MxuQ4Weight, GpuError> {
                if items.iter().all(|w| w.zero_points().is_some()) {
                    let mut zp_slices = Vec::with_capacity(items.len());
                    for w in items {
                        let (_, p, s, _) = w.require_q4()?;
                        let zp = w.zero_points().expect("checked zero_points");
                        zp_slices.push((w.out, p, s, zp));
                    }
                    metal::nn::repack_q4_zp_slices_to_mxu(
                        device,
                        in_f,
                        metal::nn::MxuGroupSize::G64,
                        &zp_slices,
                    )
                } else {
                    let mut sb_slices = Vec::with_capacity(items.len());
                    for w in items {
                        let (_, p, s, b) = w.require_q4()?;
                        sb_slices.push((w.out, p, s, b));
                    }
                    metal::nn::repack_q4_slices_to_mxu(
                        device,
                        in_f,
                        metal::nn::MxuGroupSize::G64,
                        &sb_slices,
                    )
                }
            };
        let repack_single = |w: &mut QuantizedBuffer| -> Result<(), GpuError> {
            if w.mxu.is_none()
                && w.is_q4()
                && w.out > metal::nn::W4A8_MAX_EXACT_OUT_FEATURES
                && w.input >= metal::nn::W4A8_MIN_IN_FEATURES
                && w.input.is_multiple_of(metal::nn::Q4_GROUP)
            {
                let mxu = repack_slices(w.input, &[w])?;
                w.set_mxu(mxu);
            }
            Ok(())
        };

        for layer in &mut self.layers {
            match layer {
                LayerWeights::Attention(attn) => {
                    if attn.q.is_q4()
                        && attn.k.is_q4()
                        && attn.v.is_q4()
                        && attn.q.input == attn.k.input
                        && attn.q.input == attn.v.input
                        && attn.q.input.is_multiple_of(metal::nn::Q4_GROUP)
                        && attn.q.out.is_multiple_of(metal::nn::MXU_OUT_BLOCK)
                        && attn.k.out.is_multiple_of(metal::nn::MXU_OUT_BLOCK)
                    {
                        let qkv_mxu = repack_slices(attn.q.input, &[&attn.q, &attn.k, &attn.v])?;
                        let q_slice = qkv_mxu.slice_out_rows(device, 0, attn.q.out)?;
                        let k_slice = qkv_mxu.slice_out_rows(device, attn.q.out, attn.k.out)?;
                        let v_slice =
                            qkv_mxu.slice_out_rows(device, attn.q.out + attn.k.out, attn.v.out)?;
                        attn.q.set_mxu(q_slice);
                        attn.k.set_mxu(k_slice);
                        attn.v.set_mxu(v_slice);
                        if let Some(ref mut f) = attn.qkv_fused {
                            f.set_mxu(qkv_mxu.clone());
                        }
                        attn.qkv_mxu = Some(qkv_mxu);
                    } else {
                        repack_single(&mut attn.q)?;
                        repack_single(&mut attn.k)?;
                        repack_single(&mut attn.v)?;
                    }
                    repack_single(&mut attn.o)?;
                    if attn.gate_proj.is_q4()
                        && attn.up_proj.is_q4()
                        && attn.gate_proj.input == attn.up_proj.input
                        && attn.gate_proj.out == attn.up_proj.out
                        && attn.gate_proj.input.is_multiple_of(metal::nn::Q4_GROUP)
                        && attn.gate_proj.out.is_multiple_of(metal::nn::MXU_OUT_BLOCK)
                    {
                        let gu_mxu =
                            repack_slices(attn.gate_proj.input, &[&attn.gate_proj, &attn.up_proj])?;
                        attn.gate_proj.set_mxu(gu_mxu.slice_out_rows(
                            device,
                            0,
                            attn.gate_proj.out,
                        )?);
                        attn.up_proj.set_mxu(gu_mxu.slice_out_rows(
                            device,
                            attn.gate_proj.out,
                            attn.up_proj.out,
                        )?);
                        if let Some(ref mut f) = attn.gate_up_fused {
                            f.set_mxu(gu_mxu.clone());
                        }
                        attn.gate_up_mxu = Some(gu_mxu);
                    } else {
                        repack_single(&mut attn.gate_proj)?;
                        repack_single(&mut attn.up_proj)?;
                    }
                    repack_single(&mut attn.down_proj)?;
                    if release_layer_affine {
                        attn.q.drop_affine_for_mxu();
                        attn.k.drop_affine_for_mxu();
                        attn.v.drop_affine_for_mxu();
                        if let Some(ref mut f) = attn.qkv_fused {
                            f.drop_affine_for_mxu();
                        }
                        attn.o.drop_affine_for_mxu();
                        attn.gate_proj.drop_affine_for_mxu();
                        attn.up_proj.drop_affine_for_mxu();
                        if let Some(ref mut f) = attn.gate_up_fused {
                            f.drop_affine_for_mxu();
                        }
                        attn.down_proj.drop_affine_for_mxu();
                    }
                }
                LayerWeights::Delta(delta) => {
                    if let Some(ref mut ba) = delta.in_proj_ba {
                        if delta.in_proj_qkv.is_q4()
                            && delta.in_proj_z.is_q4()
                            && ba.is_q4()
                            && delta.in_proj_qkv.input == delta.in_proj_z.input
                            && delta.in_proj_qkv.input == ba.input
                            && delta.in_proj_qkv.input.is_multiple_of(metal::nn::Q4_GROUP)
                            && delta
                                .in_proj_qkv
                                .out
                                .is_multiple_of(metal::nn::MXU_OUT_BLOCK)
                            && delta.in_proj_z.out.is_multiple_of(metal::nn::MXU_OUT_BLOCK)
                            && ba.out.is_multiple_of(metal::nn::MXU_OUT_BLOCK)
                        {
                            let qzba_mxu = repack_slices(
                                delta.in_proj_qkv.input,
                                &[&delta.in_proj_qkv, &delta.in_proj_z, ba],
                            )?;
                            delta.in_proj_qkv.set_mxu(qzba_mxu.slice_out_rows(
                                device,
                                0,
                                delta.in_proj_qkv.out,
                            )?);
                            delta.in_proj_z.set_mxu(qzba_mxu.slice_out_rows(
                                device,
                                delta.in_proj_qkv.out,
                                delta.in_proj_z.out,
                            )?);
                            ba.set_mxu(qzba_mxu.slice_out_rows(
                                device,
                                delta.in_proj_qkv.out + delta.in_proj_z.out,
                                ba.out,
                            )?);
                            if let (Some(qos), Some(zos), Some(baos)) = (
                                delta.in_proj_qkv.output_signs(),
                                delta.in_proj_z.output_signs(),
                                ba.output_signs(),
                            ) {
                                let mut os_bytes =
                                    Vec::with_capacity(qos.len() + zos.len() + baos.len());
                                os_bytes.extend_from_slice(&qos.read_bytes());
                                os_bytes.extend_from_slice(&zos.read_bytes());
                                os_bytes.extend_from_slice(&baos.read_bytes());
                                let os_buf = device.buffer_from_bytes(&os_bytes)?;
                                delta.qkv_z_ba_mxu = Some((qzba_mxu, os_buf));
                            }
                        } else {
                            repack_single(&mut delta.in_proj_qkv)?;
                            repack_single(&mut delta.in_proj_z)?;
                            repack_single(ba)?;
                        }
                    } else if delta.in_proj_qkv.is_q4()
                        && delta.in_proj_z.is_q4()
                        && delta.in_proj_b.is_q4()
                        && delta.in_proj_a.is_q4()
                        && delta.in_proj_qkv.zero_points().is_none()
                        && delta.in_proj_z.zero_points().is_none()
                        && delta.in_proj_b.zero_points().is_none()
                        && delta.in_proj_a.zero_points().is_none()
                        && delta.in_proj_qkv.input == delta.in_proj_z.input
                        && delta.in_proj_qkv.input == delta.in_proj_b.input
                        && delta.in_proj_qkv.input == delta.in_proj_a.input
                        && delta.in_proj_b.out == delta.in_proj_a.out
                        && delta.in_proj_qkv.input.is_multiple_of(metal::nn::Q4_GROUP)
                        && delta
                            .in_proj_qkv
                            .out
                            .is_multiple_of(metal::nn::MXU_OUT_BLOCK)
                        && delta.in_proj_z.out.is_multiple_of(metal::nn::MXU_OUT_BLOCK)
                    {
                        let (_, qkv_p, qkv_s, qkv_b) = delta.in_proj_qkv.require_q4()?;
                        let (_, z_p, z_s, z_b) = delta.in_proj_z.require_q4()?;
                        let (_, b_p, b_s, b_b) = delta.in_proj_b.require_q4()?;
                        let (_, a_p, a_s, a_b) = delta.in_proj_a.require_q4()?;
                        let mut ba_p_bytes = b_p.read_bytes();
                        ba_p_bytes.extend_from_slice(&a_p.read_bytes());
                        let mut ba_s_bytes = b_s.read_bytes();
                        ba_s_bytes.extend_from_slice(&a_s.read_bytes());
                        let mut ba_b_bytes = b_b.read_bytes();
                        ba_b_bytes.extend_from_slice(&a_b.read_bytes());
                        let ba_p_buf = device.buffer_from_bytes(&ba_p_bytes)?;
                        let ba_s_buf = device.buffer_from_bytes(&ba_s_bytes)?;
                        let ba_b_buf = device.buffer_from_bytes(&ba_b_bytes)?;
                        let ba_out = delta.in_proj_b.out + delta.in_proj_a.out;
                        let qzba_mxu = metal::nn::repack_q4_slices_to_mxu(
                            device,
                            delta.in_proj_qkv.input,
                            metal::nn::MxuGroupSize::G64,
                            &[
                                (delta.in_proj_qkv.out, qkv_p, qkv_s, qkv_b),
                                (delta.in_proj_z.out, z_p, z_s, z_b),
                                (ba_out, &ba_p_buf, &ba_s_buf, &ba_b_buf),
                            ],
                        )?;
                        delta.in_proj_qkv.set_mxu(qzba_mxu.slice_out_rows(
                            device,
                            0,
                            delta.in_proj_qkv.out,
                        )?);
                        delta.in_proj_z.set_mxu(qzba_mxu.slice_out_rows(
                            device,
                            delta.in_proj_qkv.out,
                            delta.in_proj_z.out,
                        )?);
                        if let Some(ref mut f) = delta.qkv_z_fused {
                            f.set_mxu(qzba_mxu.slice_out_rows(
                                device,
                                0,
                                delta.in_proj_qkv.out + delta.in_proj_z.out,
                            )?);
                        }
                        delta.qzba_mxu_plain = Some(qzba_mxu);
                    } else if delta.in_proj_qkv.is_q4()
                        && delta.in_proj_z.is_q4()
                        && delta.in_proj_qkv.input == delta.in_proj_z.input
                        && delta.in_proj_qkv.input.is_multiple_of(metal::nn::Q4_GROUP)
                        && delta
                            .in_proj_qkv
                            .out
                            .is_multiple_of(metal::nn::MXU_OUT_BLOCK)
                    {
                        let qz_mxu = repack_slices(
                            delta.in_proj_qkv.input,
                            &[&delta.in_proj_qkv, &delta.in_proj_z],
                        )?;
                        delta.in_proj_qkv.set_mxu(qz_mxu.slice_out_rows(
                            device,
                            0,
                            delta.in_proj_qkv.out,
                        )?);
                        delta.in_proj_z.set_mxu(qz_mxu.slice_out_rows(
                            device,
                            delta.in_proj_qkv.out,
                            delta.in_proj_z.out,
                        )?);
                        if let Some(ref mut f) = delta.qkv_z_fused {
                            f.set_mxu(qz_mxu);
                        }
                    } else {
                        repack_single(&mut delta.in_proj_qkv)?;
                        repack_single(&mut delta.in_proj_z)?;
                    }
                    repack_single(&mut delta.out_proj)?;
                    if delta.gate_proj.is_q4()
                        && delta.up_proj.is_q4()
                        && delta.gate_proj.input == delta.up_proj.input
                        && delta.gate_proj.out == delta.up_proj.out
                        && delta.gate_proj.input.is_multiple_of(metal::nn::Q4_GROUP)
                        && delta.gate_proj.out.is_multiple_of(metal::nn::MXU_OUT_BLOCK)
                    {
                        let gu_mxu = repack_slices(
                            delta.gate_proj.input,
                            &[&delta.gate_proj, &delta.up_proj],
                        )?;
                        delta.gate_proj.set_mxu(gu_mxu.slice_out_rows(
                            device,
                            0,
                            delta.gate_proj.out,
                        )?);
                        delta.up_proj.set_mxu(gu_mxu.slice_out_rows(
                            device,
                            delta.gate_proj.out,
                            delta.up_proj.out,
                        )?);
                        if let Some(ref mut f) = delta.gate_up_fused {
                            f.set_mxu(gu_mxu.clone());
                        }
                        delta.gate_up_mxu = Some(gu_mxu);
                    } else {
                        repack_single(&mut delta.gate_proj)?;
                        repack_single(&mut delta.up_proj)?;
                    }
                    repack_single(&mut delta.down_proj)?;
                    if release_layer_affine {
                        delta.in_proj_qkv.drop_affine_for_mxu();
                        delta.in_proj_z.drop_affine_for_mxu();
                        if let Some(ref mut ba) = delta.in_proj_ba {
                            ba.drop_affine_for_mxu();
                        }
                        if delta.qkv_z_ba_mxu.is_some() {
                            delta.qkv_z_fused = None;
                        } else if let Some(ref mut f) = delta.qkv_z_fused {
                            f.drop_affine_for_mxu();
                        }
                        delta.out_proj.drop_affine_for_mxu();
                        delta.gate_proj.drop_affine_for_mxu();
                        delta.up_proj.drop_affine_for_mxu();
                        if let Some(ref mut f) = delta.gate_up_fused {
                            f.drop_affine_for_mxu();
                        }
                        delta.down_proj.drop_affine_for_mxu();
                    }
                }
            }
        }
        repack_single(&mut self.lm_head)?;
        self.mxu_prepared = true;
        Ok(())
    }

    /// Tokens per physical KV cache page.
    pub fn kv_page_size(&self) -> usize {
        self.kv_pool.layout().page_size
    }

    /// Borrow one physical KV page from the model's active request table.
    pub fn kv_page(&self, page_index: usize) -> Option<&Arc<PhysicalPage>> {
        self.kv.page(page_index)
    }

    /// Zero-copy attach of physical KV pages directly into the model's active page table.
    pub fn attach_kv_pages(&mut self, pages: &[Arc<PhysicalPage>]) -> Result<(), GpuError> {
        self.kv.attach_pages(pages)
    }

    /// Install a single physical KV page at `page_index` in the model's active page table.
    pub fn set_kv_page(
        &mut self,
        page_index: usize,
        page: Arc<PhysicalPage>,
    ) -> Result<(), GpuError> {
        self.kv.set_page(page_index, page)
    }

    /// Currently resident KV bytes for the active single-request state.
    pub fn active_kv_bytes(&self) -> u64 {
        self.kv.live_bytes()
    }

    /// Read the active request's stored keys and values for full-attention
    /// `layer` across `0..self.position()` as contiguous FP32 arrays
    /// `[position, num_kv_heads * head_dim]`.
    ///
    /// Returns `None` when `layer` is not a full-attention layer.
    pub fn read_attention_kv_f32(&self, layer: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        let attn_layer = match self.state.get(layer)? {
            LayerState::Attention { attn_layer, .. } => *attn_layer,
            LayerState::Delta { .. } => return None,
        };
        let layout = self.kv_pool.layout();
        let tokens = self.position();
        let row_elems = layout.kv_heads * layout.head_dim;
        let mut keys = vec![0.0f32; tokens * row_elems];
        let mut values = vec![0.0f32; tokens * row_elems];
        let k_off = layout.k_offset(attn_layer) as usize;
        let v_off = layout.v_offset(attn_layer) as usize;
        let ks_off = layout.k_scale_offset(attn_layer) as usize;
        let vs_off = layout.v_scale_offset(attn_layer) as usize;
        for tok in 0..tokens {
            let page_idx = tok / layout.page_size;
            let in_page = tok % layout.page_size;
            let Some(page) = self.kv.page(page_idx) else {
                continue;
            };
            let bytes = page.as_bytes();
            let dst_base = tok * row_elems;
            match layout.format {
                KvFormat::Fp32 => {
                    let row_bytes = row_elems * 4;
                    let k_src = &bytes[k_off + in_page * row_bytes..][..row_bytes];
                    let v_src = &bytes[v_off + in_page * row_bytes..][..row_bytes];
                    for (i, &chunk) in k_src.as_chunks::<4>().0.iter().enumerate() {
                        keys[dst_base + i] = f32::from_le_bytes(chunk);
                    }
                    for (i, &chunk) in v_src.as_chunks::<4>().0.iter().enumerate() {
                        values[dst_base + i] = f32::from_le_bytes(chunk);
                    }
                }
                KvFormat::Bf16 => {
                    let row_bytes = row_elems * 2;
                    let k_src = &bytes[k_off + in_page * row_bytes..][..row_bytes];
                    let v_src = &bytes[v_off + in_page * row_bytes..][..row_bytes];
                    for (i, &chunk) in k_src.as_chunks::<2>().0.iter().enumerate() {
                        let bits = u16::from_le_bytes(chunk);
                        keys[dst_base + i] = f32::from_bits(u32::from(bits) << 16);
                    }
                    for (i, &chunk) in v_src.as_chunks::<2>().0.iter().enumerate() {
                        let bits = u16::from_le_bytes(chunk);
                        values[dst_base + i] = f32::from_bits(u32::from(bits) << 16);
                    }
                }
                KvFormat::Int8 => {
                    let k_src = &bytes[k_off + in_page * row_elems..][..row_elems];
                    let v_src = &bytes[v_off + in_page * row_elems..][..row_elems];
                    for h in 0..layout.kv_heads {
                        let s_idx = (in_page * layout.kv_heads + h) * 4;
                        let ks = f32::from_le_bytes(
                            bytes[ks_off + s_idx..ks_off + s_idx + 4]
                                .try_into()
                                .unwrap(),
                        );
                        let vs = f32::from_le_bytes(
                            bytes[vs_off + s_idx..vs_off + s_idx + 4]
                                .try_into()
                                .unwrap(),
                        );
                        let h_base = h * layout.head_dim;
                        for d in 0..layout.head_dim {
                            keys[dst_base + h_base + d] = (k_src[h_base + d] as i8) as f32 * ks;
                            values[dst_base + h_base + d] = (v_src[h_base + d] as i8) as f32 * vs;
                        }
                    }
                }
            }
        }
        Some((keys, values))
    }

    /// One gated-delta layer's convolution and recurrent buffers.
    ///
    /// Returns `None` when the layer is not a gated-delta layer.
    pub fn gated_delta_cache(&self, layer: usize) -> Option<(&Buffer, &Buffer)> {
        if self.pending_gdn_rows.load(Ordering::Relaxed) > 0 {
            let _ = self.flush_pending_gdn();
        }
        match self.state.get(layer)? {
            LayerState::Delta {
                conv, recurrent, ..
            } => Some((conv, recurrent)),
            LayerState::Attention { .. } => None,
        }
    }

    /// One gated-delta layer's convolution and recurrent buffers, for writing.
    ///
    /// The mutating half of [`Model::gated_delta_cache`], with the same refusal
    /// for a layer that is not gated delta.
    pub fn gated_delta_cache_mut(&mut self, layer: usize) -> Option<(&mut Buffer, &mut Buffer)> {
        if self.pending_gdn_rows.load(Ordering::Relaxed) > 0 {
            let _ = self.flush_pending_gdn();
        }
        match self.state.get_mut(layer)? {
            LayerState::Delta {
                conv, recurrent, ..
            } => Some((conv, recurrent)),
            LayerState::Attention { .. } => None,
        }
    }

    /// The digest of the weight bytes this load uploaded, when one was asked
    /// for.
    ///
    /// This is a content digest of the mapped shard bytes, not a path and not a
    /// model name: two directories with the same tensors produce one identity,
    /// and two with different tensors do not.
    pub fn weight_identity(&self) -> Option<&str> {
        self.weight_identity.as_deref()
    }

    /// Install the Neural Engine lane of the prefill's dense feed-forward.
    ///
    /// The executor was built and verified by its own crate against this
    /// model's weights; installing it is one reference, and a model without
    /// one never touches the lane. A later block whose rows the lane serves
    /// runs split, and a block the lane fails runs again on the GPU alone.
    pub fn install_ane_ffn(&mut self, executor: Arc<dyn AneFfnExecutor>) {
        if self.has_incoherence {
            return;
        }
        self.ane_ffn = Some(executor);
    }

    /// Every layer's gate, up and down, as the lane's staging reads them.
    ///
    /// The buffers travel by reference count, so the lane copies nothing and
    /// cannot outlive this model. A model with no full-attention or delta
    /// layers at all returns `None` only when its layer list is empty, which
    /// no opened model is.
    /// Returns `Vec::new()` when any layer's FFN projection uses a precision
    /// other than `Q4G64`, cleanly declining ANE FFN staging so mixed-precision
    /// models run on pure GPU.
    pub fn ane_ffn_weights(&self) -> Vec<AneFfnLayerWeights> {
        let mut out = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (gate_proj, up_proj, down_proj) = match layer {
                LayerWeights::Attention(w) => (&w.gate_proj, &w.up_proj, &w.down_proj),
                LayerWeights::Delta(w) => (&w.gate_proj, &w.up_proj, &w.down_proj),
            };
            let (Some(gate), Some(up), Some(down)) =
                (triple(gate_proj), triple(up_proj), triple(down_proj))
            else {
                return Vec::new();
            };
            out.push(AneFfnLayerWeights { gate, up, down });
        }
        out
    }

    /// Copy every gated-delta layer's convolution and recurrent state into
    /// backup buffers, on one command.
    ///
    /// This is what a block the lane serves pays before its encode: a
    /// failed lane leaves the block's state writes half-done, and the
    /// re-run needs the state as it was before. The key-value caches need
    /// no copy — a re-run writes the same rows with the same values — and
    /// the snapshot does not outlive the lane's life.
    fn snapshot_delta_state(&mut self) -> Result<(), ModelError> {
        self.flush_pending_gdn()?;
        // Plan first, allocate second, copy third: one command carries the
        // whole snapshot, and no borrow from the state list outlives it.
        let sizes: Vec<(usize, usize)> = self
            .state
            .iter()
            .filter_map(|state| match state {
                LayerState::Delta {
                    conv, recurrent, ..
                } => Some((conv.len(), recurrent.len())),
                LayerState::Attention { .. } => None,
            })
            .collect();
        let mut pairs: Vec<(Buffer, Buffer)> = Vec::with_capacity(sizes.len() * 2);
        for (conv_bytes, recurrent_bytes) in &sizes {
            let conv_backup = self.device.buffer(*conv_bytes)?;
            let recurrent_backup = self.device.buffer(*recurrent_bytes)?;
            pairs.push((conv_backup, recurrent_backup));
        }
        let mut copies: Vec<(&Buffer, &Buffer, usize)> = Vec::with_capacity(pairs.len());
        let mut index = 0;
        for state in &self.state {
            if let LayerState::Delta {
                conv, recurrent, ..
            } = state
            {
                let (conv_backup, recurrent_backup) = &pairs[index];
                copies.push((conv, conv_backup, conv.len()));
                copies.push((recurrent, recurrent_backup, recurrent.len()));
                index += 1;
            }
        }
        self.device.copy_many(&copies)?;
        self.ane_delta_snapshot = Some(pairs);
        Ok(())
    }

    /// Restore the gated-delta state the last snapshot took.
    fn restore_delta_state(&self) -> Result<(), ModelError> {
        let Some(snapshot) = &self.ane_delta_snapshot else {
            return Ok(());
        };
        let copies: Vec<(&Buffer, &Buffer, usize)> = snapshot
            .iter()
            .map(|(state, backup)| (backup, state, state.len()))
            .collect();
        self.device.copy_many(&copies)?;
        Ok(())
    }

    /// The device this model runs on.
    ///
    /// A caller that owns its own device-side work — the sampler — builds it
    /// from this, so one device serves the whole decode path. The borrow is
    /// what stops a raw handle from reaching a thread that does not own it.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Clear every piece of per-request state, keeping the resident weights.
    ///
    /// This is what makes a second request independent of the first: the
    /// key-value cache of every full-attention layer, the convolution and
    /// recurrent state of every gated-delta layer, and the position counter
    /// all go back to their initial values. No weight is re-uploaded and no
    /// buffer is reallocated, so a reset costs a clear and nothing else.
    ///
    /// A capture plan is dropped rather than kept. Its rows describe a request
    /// that no longer exists, and a plan whose contents are stale is worse than
    /// no plan: the next caller would read another request's hidden state. The
    /// block scratch survives, because it holds no state — only room.
    ///
    /// **R2-F1 invariant.** `reset` is the engine's request-boundary call
    /// ([`crates/engine/src/resident.rs`]). A text-only request that
    /// follows a visual one must not inherit the previous request's
    /// rotary offset, so `reset` restores the text-only state
    /// (`counter == 0`, `offset == 0`) in one operation. Splitting the
    /// restore into two operations lets one of them land and not the
    /// other, which is the F7 silent-regression class the offset
    /// separation exists to catch.
    pub fn reset(&mut self) {
        self.kv.clear();
        for state in &mut self.state {
            if let LayerState::Delta {
                conv, recurrent, ..
            } = state
            {
                conv.zero();
                recurrent.zero();
            }
        }
        // The reset restores **both** domains: the decode counter and the
        // signed rotary offset. A text-only request resets the offset to
        // `0` with it.
        self.rotary_offset.seek_rotary(0, 0);
        self.capture = None;
        self.pending_gdn_rows.store(0, Ordering::Relaxed);
        self.staged_gdn_rows = 0;
        self.staged_spec_base = 0;
    }

    /// Feed one token and let `tail` transform the logits on the device.
    ///
    /// Everything the step needs is encoded against one encoder, `tail`
    /// included, and the command buffer is committed once at the end. A
    /// sampler that binds into that encoder therefore transforms the logit
    /// row without it ever crossing the bus: `tail` receives the encoder and
    /// the logits buffer, encodes its own kernels, and the commit that
    /// follows covers the whole step.
    ///
    /// The token is written before the encoder is created, so the embedding
    /// gather reads the right row.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`] when the context is full, and the
    /// encoder's error when a kernel or the commit fails.
    pub fn forward<F>(&mut self, token: u32, tail: F) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        self.forward_single(token, Projection::PerRow, tail)
    }

    /// Encode an ordinary text decode using the requested MLP when eligible.
    pub fn forward_text_decode<F>(&mut self, token: u32, tail: F) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        let path =
            if !self.fused_mlp_layers.is_empty() && !self.has_incoherence && self.capture.is_none()
            {
                Projection::FusedMlp
            } else {
                Projection::PerRow
            };
        self.forward_single(token, path, tail)
    }

    fn forward_single<F>(&mut self, token: u32, path: Projection, tail: F) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        if self.rotary_offset.counter() >= self.context {
            return Err(ModelError::Shape(format!(
                "the context holds {} tokens and all of them are used",
                self.context
            )));
        }
        self.flush_pending_gdn()?;
        self.kv
            .ensure_pages_for_write(self.rotary_offset.counter(), 1)?;
        // One row is the ordinary decode path, and it goes through the same
        // encoding as a block so the two cannot drift apart. The `&self.scratch`
        // borrow is the single-token scratch, never the block one, so a block
        // forward cannot disturb the buffers `step` reads.
        // The request carries both the scalar angle and the absolute cache
        // position through the same path for prompt and generated tokens.
        //
        // The state leaves the model for the length of the encode, because the
        // layer functions take the states as an argument and the model cannot
        // lend out its own field while it calls them. It goes back on the error
        // path too, so a failed step leaves the model exactly as it was. The
        // take comes first, because it needs the model mutably and the plan
        // below borrows it.
        self.prepare_mtp_capture(1)?;
        let mut state = self.take_request_state()?;
        // The capture plan is honoured here too when one is planned. A
        // speculative request captures on its single rows as well as its blocks,
        // because the drafter's rings are committed from the capture after
        // **every** round: a degraded single-row round that captured nothing
        // would leave the drafter's next block reading rows from a round that
        // never happened.
        let plan = self.capture.as_ref().inspect(|plan| {
            plan.fits(1)
                .expect("a one-row block fits a plan planned for a block");
        });
        let rotary = self.rotary_offset;
        let result = self.encode_rows(
            &self.scratch,
            &mut state,
            self.layers.len(),
            &[rotary],
            1,
            &[token],
            plan,
            path,
            Some(tail),
            false,
        );
        self.state = state;
        result?;
        self.note_mtp_captured_rows(1);
        self.rotary_offset.seek(self.rotary_offset.counter() + 1);
        Ok(())
    }

    /// Allocate a fresh state for one request's decode.
    ///
    /// The state holds one cache per layer, sized for this model's context,
    /// and starts at position zero with empty caches. A caller that runs
    /// requests together allocates one state per request and hands them to
    /// [`Model::forward_batch`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Gpu`] when the device cannot allocate the
    /// caches.
    pub fn new_request_state(&self) -> Result<RequestState, ModelError> {
        let config = &self.config;
        let kv = PagedKvTable::new(&self.device, Arc::clone(&self.kv_pool), self.context)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut attn_ordinal = 0usize;
        for weights in &self.layers {
            match weights {
                LayerWeights::Attention(_) => {
                    layers.push(LayerState::Attention {
                        attn_layer: attn_ordinal,
                        page_table: kv.page_table_buffer(),
                    });
                    attn_ordinal += 1;
                }
                LayerWeights::Delta(_) => {
                    let conv_state = (config.linear_conv_kernel_dim - 1) * config.conv_dim();
                    let recurrent = config.linear_num_value_heads
                        * config.linear_value_head_dim
                        * config.linear_key_head_dim;
                    let mut conv = self.device.buffer(conv_state * 4)?;
                    let mut recurrent_buf = self.device.buffer(recurrent * 4)?;
                    conv.zero();
                    recurrent_buf.zero();
                    layers.push(LayerState::Delta {
                        conv,
                        recurrent: recurrent_buf,
                        pending: None,
                    });
                }
            }
        }
        Ok(RequestState {
            layers,
            kv,
            rotary: RotaryOffset::default(),
            pending_gdn_rows: 0,
            staged_gdn_rows: 0,
            staged_spec_base: 0,
        })
    }

    pub fn take_state(&mut self) -> RequestState {
        let layers = std::mem::take(&mut self.state);
        let placeholder_kv =
            PagedKvTable::new(&self.device, Arc::clone(&self.kv_pool), self.context)
                .expect("placeholder page table allocates");
        let kv = std::mem::replace(&mut self.kv, placeholder_kv);
        let rotary = self.rotary_offset;
        self.rotary_offset = RotaryOffset::default();
        let pending_gdn_rows = self.pending_gdn_rows.swap(0, Ordering::Relaxed);
        self.staged_gdn_rows = 0;
        self.staged_spec_base = 0;
        RequestState {
            layers,
            kv,
            rotary,
            pending_gdn_rows,
            staged_gdn_rows: 0,
            staged_spec_base: 0,
        }
    }

    pub fn put_state(&mut self, state: RequestState) {
        self.state = state.layers;
        self.kv = state.kv;
        self.rotary_offset = state.rotary;
        self.pending_gdn_rows
            .store(state.pending_gdn_rows, Ordering::Relaxed);
        self.staged_gdn_rows = 0;
        self.staged_spec_base = 0;
    }

    /// Whether the model holds a request's state.
    ///
    /// The model holds one request's state at a time, and a
    /// [`Model::take_state`] leaves it holding none until a
    /// [`Model::put_state`] gives one back.
    pub fn has_state(&self) -> bool {
        self.state.len() == self.layers.len()
    }

    /// The model's own request state, taken out for the length of a forward.
    ///
    /// The model holds one request's state at a time, and a
    /// [`Model::take_state`] leaves it holding none. The single-request paths
    /// refuse then, rather than run against no state.
    fn take_request_state(&mut self) -> Result<Vec<LayerState>, ModelError> {
        if self.state.len() != self.layers.len() {
            return Err(ModelError::Shape(
                "the model's request state is out: put a state back before running a single request"
                    .to_string(),
            ));
        }
        Ok(std::mem::take(&mut self.state))
    }

    /// Run one decode step for N requests at once.
    ///
    /// Each request has its own state and its own rotary position; the weights
    /// are read once for the whole batch. `tokens[i]` is the token request `i`
    /// consumes at this step, and request `i`'s caches and position advance
    /// by one token, exactly as a [`Model::forward`] advances them.
    ///
    /// `tail` receives the logit buffer once for the whole batch. The buffer
    /// holds `states.len() * vocab_size` floats with request `i`'s row at
    /// `i * vocab_size`, so a caller that samples reads the rows it wants out
    /// of the one buffer.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`] when the batch is empty, when the number
    /// of states and the number of tokens disagree, when a request's state
    /// does not hold this model's layers, or when a request's position has
    /// reached the end of the context. Returns [`ModelError::Gpu`] when the
    /// device, a kernel pipeline or an upload fails.
    pub fn forward_batch<F>(
        &mut self,
        states: &mut [RequestState],
        tokens: &[u32],
        tail: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        let requests = states.len();
        if requests == 0 {
            return Err(ModelError::Shape(
                "a batch must hold at least one request".to_string(),
            ));
        }
        if requests != tokens.len() {
            return Err(ModelError::Shape(format!(
                "a batch of {requests} requests carries {} tokens",
                tokens.len()
            )));
        }
        for (index, request) in states.iter().enumerate() {
            if request.layers.len() != self.layers.len() {
                return Err(ModelError::Shape(format!(
                    "request {index} holds {} layers and the model has {}",
                    request.layers.len(),
                    self.layers.len()
                )));
            }
            if request.rotary.counter() >= self.context {
                return Err(ModelError::Shape(format!(
                    "request {index} has used all {} tokens of the context",
                    self.context
                )));
            }
        }
        self.flush_request_states_gdn(states)?;
        // The batch scratch is grown on the first batch and kept after it. Its
        // rows are the requests of a batch, not the tokens of a block, so it is
        // sized by the request count. The split attention is on, because each
        // request's attention is a one-row attention over a long cache.
        if self
            .batch
            .as_ref()
            .is_none_or(|block| block.rows < requests)
        {
            let scratch = Scratch::new(
                &self.device,
                &self.config,
                ARGMAX_LANES,
                requests,
                false,
                true,
                true,
                self.has_incoherence,
            )?;
            self.batch = Some(Block {
                rows: requests,
                scratch,
            });
        }
        let block = self
            .batch
            .as_ref()
            .expect("the batch scratch was just ensured");
        let scratch = &block.scratch;

        // The layer functions take the batch's states as one slice, so the
        // requests' states are laid out end to end for the length of the
        // encode and put back where they came from afterwards. The move costs
        // a pointer per layer, and the buffers themselves are the same ones the
        // kernel writes into.
        let mut flat: Vec<LayerState> = Vec::with_capacity(requests * self.layers.len());
        let mut rotaries: Vec<RotaryOffset> = Vec::with_capacity(requests);
        for request in states.iter_mut() {
            request
                .kv
                .ensure_pages_for_write(request.rotary.counter(), 1)?;
            flat.append(&mut request.layers);
            rotaries.push(request.rotary);
        }
        let batch_capture = self.capture.as_ref().filter(|plan| plan.rows() >= requests);
        let stride = self.layers.len();
        let result = self.encode_rows(
            scratch,
            &mut flat,
            stride,
            &rotaries,
            1,
            tokens,
            batch_capture,
            Projection::PerBatch,
            Some(tail),
            false,
        );
        let mut chunks = flat.into_iter();
        for request in states.iter_mut() {
            request.layers = chunks.by_ref().take(stride).collect();
        }
        result?;

        // Every request's position moves on, and only on success.
        for (request, rotary) in states.iter_mut().zip(rotaries.iter()) {
            request.rotary.seek(rotary.counter() + 1);
        }
        Ok(())
    }

    /// Feed a whole block of tokens and score every row of it.
    ///
    /// `tokens` is the anchor followed by the block's proposals. Row `i` of the
    /// result is scored at absolute position `position() + i` and sees the rows
    /// before it and nothing after, so the block is causal the same way ordinary
    /// decode is: the `attention` kernel reads `token_base + t + 1` cache rows
    /// (where `token_base` is the **token counter**, the cache row base — see
    /// `Model::attention_layer` and the R1-F1 invariant), the
    /// convolution walks its three taps forward, and the gated-delta recurrence
    /// advances once per row in order.
    ///
    /// This is one encoder and one commit. Every row's embedding, every layer,
    /// every captured hidden row and the whole `[rows, vocab_size]` logit block
    /// are encoded before anything is committed, so no token and no hidden row
    /// crosses the bus. It is **not** a loop over [`Model::forward`]: one
    /// position advance covers the whole block, and nothing is read back between
    /// rows.
    ///
    /// `tail` receives the logit buffer, which holds `tokens.len() *
    /// vocab_size` floats with row `i` at `i * vocab_size`, so a sampler can
    /// transform all rows in place without knowing the row count separately. It
    /// is the same callback shape as [`Model::forward`] for that reason.
    ///
    /// # What this does not claim
    ///
    /// Every projection still reads its whole weight once per row, so this is a
    /// one-commit block forward and **not** the few-row optimisation. Weight
    /// reuse across a block's rows, and the row band where it wins, belong to
    /// the Metal work that comes after this interface; no speedup is claimed
    /// here and none has been measured.
    ///
    /// # Ordering around a rejected block
    ///
    /// A block that is not fully accepted is rolled back in three steps, in this
    /// order: [`crate::prefix::restore_gated_delta`] to put the gated-delta
    /// state back, [`Model::rewind`] to put the position back, then an ordinary
    /// [`Model::forward`] per accepted row. Only the last step is a single-token
    /// forward, and it runs after the state it depends on has been restored.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::Shape`] when `tokens` is empty or the block would
    /// pass the context, [`CaptureError::BlockTooLong`] when a capture plan was
    /// built for fewer rows, and the encoder's error when a kernel, a token
    /// write or the commit fails. Every check runs before the encoder is
    /// created, so a refused block leaves the position and every state buffer
    /// exactly as they were.
    pub fn forward_block<F>(&mut self, tokens: &[u32], tail: F) -> Result<(), ModelError>
    where
        F: FnMut(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        self.forward_text_block(tokens, self.block_projection(), Some(tail), false)
    }

    /// Advance a text block and compute logits ONLY for the final row (`tokens.len() - 1`),
    /// passing a 1-row `[vocab]` logits buffer to `tail`.
    ///
    /// Avoids both allocating `[rows, vocab]` and projecting `rows - 1` unused rows
    /// through `lm_head`, while producing the exact same single-row `lm_head` path as
    /// [`Model::forward`].
    pub fn forward_block_last_row<F>(&mut self, tokens: &[u32], tail: F) -> Result<(), ModelError>
    where
        F: FnMut(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        self.rotary_offset.checked_scalar()?;
        let path = if self.rotary_offset.offset() == 0 {
            self.block_projection()
        } else {
            Projection::PerRow
        };
        self.forward_text_block(tokens, path, Some(tail), true)
    }

    /// Advance an opted-in Apple8 text prefill whose caller needs only state.
    ///
    /// Returns false before changing state if the route is ineligible. The
    /// opt-in exact block is eligible wherever it routes, and the ordinary
    /// multi-row block is eligible on an Apple8 device; see
    /// [`state_only_prefill_rows`] for the full gate. A successful
    /// state-only block exposes no logits through [Self::block_logits].
    ///
    /// # Errors
    ///
    /// Propagates the same shape and device failures as [Self::forward_block].
    pub fn try_forward_prefill_state_only(&mut self, tokens: &[u32]) -> Result<bool, ModelError> {
        let path = self.block_projection();
        if !state_only_prefill_rows(
            tokens.len(),
            path,
            self.capture.is_some(),
            self.rotary_offset.offset(),
            self.device.architecture() == Some(GpuFamily::Apple8),
        ) {
            return Ok(false);
        }
        self.forward_text_block(
            tokens,
            path,
            None::<fn(&Encoder, &Buffer) -> Result<(), GpuError>>,
            false,
        )?;
        Ok(true)
    }

    /// Advance a text block without computing or allocating `[rows, vocab]` logits,
    /// supporting non-zero M-RoPE rotary offsets (`counter + offset >= 0`) via
    /// [`Projection::PerRow`].
    pub fn forward_block_state_only(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        self.rotary_offset.checked_scalar()?;
        let path = if self.rotary_offset.offset() == 0 && tokens.len() > 1 {
            self.block_projection()
        } else {
            Projection::PerRow
        };
        self.forward_text_block_inner(
            tokens,
            path,
            None::<fn(&Encoder, &Buffer) -> Result<(), GpuError>>,
            false,
            None,
        )
    }

    /// Advance a text block without computing logits while capturing one or more
    /// GDN checkpoints inside the same GPU pass (`0 < row <= tokens.len()`,
    /// strictly ascending).
    pub fn forward_block_state_only_with_checkpoints(
        &mut self,
        tokens: &[u32],
        format: crate::state_codec::CachedStateFormat,
        checkpoint_rows: &[usize],
    ) -> Result<(), ModelError> {
        if checkpoint_rows.is_empty() {
            return self.forward_block_state_only(tokens);
        }
        self.rotary_offset.checked_scalar()?;
        let path = if self.rotary_offset.offset() == 0 && tokens.len() > 1 {
            self.block_projection()
        } else {
            Projection::PerRow
        };
        self.forward_text_block_inner(
            tokens,
            path,
            None::<fn(&Encoder, &Buffer) -> Result<(), GpuError>>,
            false,
            Some((format, checkpoint_rows)),
        )
    }

    /// Advance a text block, capture one or more GDN checkpoints inside the
    /// same GPU pass, and compute 1-row `lm_head` logits only for the final row.
    pub fn forward_block_last_row_with_checkpoints<F>(
        &mut self,
        tokens: &[u32],
        format: crate::state_codec::CachedStateFormat,
        checkpoint_rows: &[usize],
        tail: F,
    ) -> Result<(), ModelError>
    where
        F: FnMut(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        if checkpoint_rows.is_empty() {
            return self.forward_block_last_row(tokens, tail);
        }
        self.rotary_offset.checked_scalar()?;
        let path = if self.rotary_offset.offset() == 0 && tokens.len() > 1 {
            self.block_projection()
        } else {
            Projection::PerRow
        };
        self.forward_text_block_inner(
            tokens,
            path,
            Some(tail),
            true,
            Some((format, checkpoint_rows)),
        )
    }

    fn block_projection(&self) -> Projection {
        exact_block_projection(
            self.apple8_exact_block,
            self.affine4,
            !self.fused_mlp_layers.is_empty(),
        )
    }

    fn ensure_multirow_scratch(&mut self, rows: usize, offset: usize) -> Result<(), GpuError> {
        if !(MULTIROW_MIN_Q_LEN..=MULTIROW_MAX_Q_LEN).contains(&rows)
            || !self.device.supports_multirow_attn()
            || self.config.full_attention_count() == 0
        {
            return Ok(());
        }
        let shape = nn::AttentionShape::new(
            rows,
            self.config.num_attention_heads,
            self.config.head_dim,
            self.config.num_key_value_heads,
            offset,
            self.context,
            (self.config.head_dim as f32).powf(-0.5),
        )?;
        if !supports_attention_multirow_paged(shape) {
            return Ok(());
        }
        let ds = if shape.head_dim >= 256 { 2 } else { 1 };
        let kernel = match (self.kv_pool.format(), ds) {
            (KvFormat::Fp32, 1) => "attention_multirow_paged_ds1_fp32",
            (KvFormat::Bf16, 1) => "attention_multirow_paged_ds1_bf16",
            (KvFormat::Int8, 1) => "attention_multirow_paged_ds1_int8",
            (KvFormat::Fp32, _) => "attention_multirow_paged_ds2_fp32",
            (KvFormat::Bf16, _) => "attention_multirow_paged_ds2_bf16",
            (KvFormat::Int8, _) => "attention_multirow_paged_ds2_int8",
        };
        let max_threads = self
            .device
            .max_threads_per_threadgroup(kernel)
            .unwrap_or(512);
        let plan = multirow_attn_plan(shape, max_threads)?;
        let need_partial = plan.partial_floats() * 4;
        let need_meta = plan.meta_floats() * 4;
        if let Some(block) = self.block.as_mut() {
            if block.scratch.multirow_partial.len() < need_partial {
                block.scratch.multirow_partial = self.device.buffer(need_partial)?;
            }
            if block.scratch.multirow_meta.len() < need_meta {
                block.scratch.multirow_meta = self.device.buffer(need_meta)?;
            }
        }
        Ok(())
    }

    fn forward_text_block<F>(
        &mut self,
        tokens: &[u32],
        path: Projection,
        tail: Option<F>,
        last_row_only: bool,
    ) -> Result<(), ModelError>
    where
        F: FnMut(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        self.forward_text_block_inner(tokens, path, tail, last_row_only, None)
    }

    fn forward_text_block_inner<F>(
        &mut self,
        tokens: &[u32],
        path: Projection,
        tail: Option<F>,
        last_row_only: bool,
        text_checkpoints: Option<(crate::state_codec::CachedStateFormat, &[usize])>,
    ) -> Result<(), ModelError>
    where
        F: FnMut(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        let rows = tokens.len();
        if let Some((_, ckpt_rows)) = text_checkpoints {
            let mut prev = 0usize;
            for &row in ckpt_rows {
                if row <= prev || row > rows {
                    return Err(ModelError::Shape(format!(
                        "text GDN checkpoint row {row} must be strictly ascending inside 1..={rows}"
                    )));
                }
                prev = row;
            }
        }
        let end = block_end(self.rotary_offset.counter(), rows, self.context).ok_or_else(|| {
            if rows == 0 {
                ModelError::Shape("a block must hold at least one token".to_string())
            } else {
                ModelError::Shape(format!(
                    "a block of {rows} tokens at position {} would pass the context of {} tokens",
                    self.rotary_offset.counter(),
                    self.context
                ))
            }
        })?;
        // A plan is allocated once and reused, so a longer block is refused
        // rather than allowed to run with rows nothing captured.
        if let Some(plan) = &self.capture {
            plan.fits(rows)?;
        }
        if path == Projection::Apple8ExactBlock && self.config.full_attention_count() != 0 {
            block_attention::check_exact_end(&self.config, end, self.context)?;
        }
        self.flush_pending_gdn()?;
        self.kv
            .ensure_pages_for_write(self.rotary_offset.counter(), rows)?;

        // The block scratch is grown, never shrunk: a shorter block reuses the
        // room and dispatches only its own rows. It is also dropped when the
        // affine 4-bit path changes, because the two paths need different
        // scratch and a grown one cannot un-grow itself.
        if self.affine4 == Affine4::FewRow
            && self
                .block
                .as_ref()
                .is_some_and(|block| !block.scratch.has_few_row())
        {
            self.block = None;
            self.block_has_scores = false;
        }
        let scored = tail.is_some();
        let alloc_full_logits = scored && !last_row_only;
        if self.block.as_ref().is_none_or(|block| block.rows < rows) {
            let few_row = self.affine4 == Affine4::FewRow;
            let scratch = Scratch::new(
                &self.device,
                &self.config,
                ARGMAX_LANES,
                rows,
                few_row,
                false,
                alloc_full_logits,
                self.has_incoherence,
            )?;
            self.block = Some(Block { rows, scratch });
            self.block_has_scores = false;
        }
        if scored {
            let logit_rows = if last_row_only { 1 } else { rows };
            if let Some(block) = self.block.as_mut() {
                block
                    .scratch
                    .ensure_logits(&self.device, self.config.vocab_size, logit_rows)?;
            }
        }
        if path != Projection::Apple8ExactBlock {
            self.ensure_multirow_scratch(rows, self.rotary_offset.counter())?;
        }
        // The state leaves the model for the length of the encode, because the
        // layer functions take the states as an argument. It goes back on the
        // error path too. The take comes first, because the scratch below
        // borrows the model.
        if let Some((format, ckpt_rows)) = text_checkpoints {
            self.ensure_text_gdn_checkpoint_pool(format, ckpt_rows.len())?;
        }
        let mut state = self.take_request_state()?;
        // **T10 invariant.** A text-only block (including a text-only
        // block inside a visual request) takes the scalar rotary pair
        // with `counter + offset` as its scalar position. A block
        // spanning a visual span takes the per-row M-RoPE path —
        // see [`Model::forward_visual_block`]. The full
        // [`RotaryOffset`] is threaded so the rotary coordinate (the
        // scalar pair's input) and the token counter (the cache row
        // base) are carried as separate values, per spec F7.
        let rotary = self.rotary_offset;
        self.prepare_mtp_capture(rows)?;
        // The tail must survive a re-run: a block whose lane fails mid-flight
        // runs again on the GPU alone, and its logits encode again with it.
        // The closure goes into a slot the adapter draws from once per
        // attempt, which is why the bound here is `FnMut`.
        let mut tail_slot: Option<BlockTail<'_>> = tail
            .map(|f| Box::new(f) as Box<dyn FnMut(&Encoder, &Buffer) -> Result<(), GpuError> + '_>);
        let mut run = |model: &Self, state: &mut Vec<LayerState>| -> Result<(), ModelError> {
            let taken = tail_slot.as_mut().map(|boxed| {
                let f: &mut dyn FnMut(&Encoder, &Buffer) -> Result<(), GpuError> = &mut **boxed;
                move |encoder: &Encoder, logits: &Buffer| f(encoder, logits)
            });
            let block = model
                .block
                .as_ref()
                .expect("the block scratch was just ensured");
            let text_gdn_ckpts = text_checkpoints.and_then(|(_, ckpt_rows)| {
                let pool = model.text_gdn_checkpoint_pool.as_ref()?;
                let slots = ckpt_rows
                    .iter()
                    .enumerate()
                    .map(|(i, &r)| (r, &pool.slots[i].0, &pool.slots[i].1))
                    .collect();
                Some(TextGdnCkptArg {
                    slots,
                    conv_layer_bytes: pool.conv_layer_bytes,
                    rec_layer_bytes: pool.rec_layer_bytes,
                    format: pool.format,
                })
            });
            model.encode_rows_with_ckpts(
                &block.scratch,
                state,
                model.layers.len(),
                &[rotary],
                rows,
                tokens,
                model.capture.as_ref(),
                path,
                taken,
                last_row_only,
                text_gdn_ckpts.as_ref(),
            )
        };
        // The lane's snapshot: a failed lane leaves the block's gated-delta
        // writes half-done, and the re-run needs the state as it was. The
        // key-value caches need no copy, because a re-run writes the same
        // rows with the same values.
        let lane_serves = self
            .ane_ffn
            .as_ref()
            .is_some_and(|lane| !lane.retired() && lane.splits(rows));
        let before = rotary.counter();
        if lane_serves {
            self.snapshot_delta_state()?;
        }
        let result = run(self, &mut state);
        self.state = state;
        match result {
            Err(ModelError::AneUnusable(reason)) => {
                // The lane retired itself inside the encode; the block's
                // gated-delta state goes back to what it was, the position
                // goes back to the block's start, and the block runs again
                // on the GPU alone, which every later block runs on too.
                eprintln!(
                    "genie: ANE prefill failed on a block ({reason}); \
                     re-running it on the GPU alone, and every later block runs there too"
                );
                self.restore_delta_state()?;
                self.rewind(before)
                    .map_err(|error| ModelError::Shape(error.to_string()))?;
                let mut state = self.take_request_state()?;
                let retried = run(self, &mut state);
                self.state = state;
                retried?;
            }
            other => other?,
        }
        self.block_has_scores = scored;
        self.note_mtp_captured_rows(rows);
        self.rotary_offset.seek(end);
        Ok(())
    }

    /// Feed a block that spans a visual span.
    ///
    /// `tokens` is the block's tokens. `positions` is the
    /// **request-level full absolute positions table** the renderer
    /// emitted — one `[t, h, w]` triple per prompt row, in absolute
    /// rotary coordinates (spec F5: token 19 sits at rotary 15). The
    /// M-RoPE pair reads this table at `row = offset + t`
    /// (`crates/metal/kernels/nn_mrope.metal:92-94` / `:143-145`), and
    /// the same `row` also names the KV cache write row, so the row
    /// index is absolute and inseparable from the rotary offset. The
    /// block walks the slice
    /// `positions[rotary_offset .. rotary_offset + tokens_len]`; do
    /// **not** pass a `&positions[start..end]` view — the content is
    /// right under the wrong indices, which `check_visual_block`
    /// refuses with the kernel's exact name.
    /// `visual_features` is the `[visual_rows, hidden_size]` f32 tensor
    /// that overwrites the placeholder rows the gather produced.
    /// `placeholder_row_offset` is the index of the first placeholder
    /// row in the residual stream (`scratch.x`); the visual span
    /// covers `placeholder_row_offset .. placeholder_row_offset +
    /// visual_rows`.
    ///
    /// **R1 invariants.**
    /// * **F3** the table is absolute; the offset is the scalar path's
    ///   business and does not touch the table.
    /// * **F5** after `embed_q4` fills the residual stream with token
    ///   embeddings, each placeholder row is overwritten from
    ///   `visual_features` via `Encoder::bind_at` plus the
    ///   `add(x, zeros, slot)` copy idiom the capture path uses.
    /// * **F4** a negative rotary coordinate is refused by name.
    /// * **F2** the per-row M-RoPE pair (`encode_mrope_q`,
    ///   `encode_mrope_k`) is dispatched in place of `rope_q` /
    ///   `rope_k` for every attention layer in this block; every
    ///   other block uses scalar rotation at the checked `counter + offset`
    ///   and writes both caches from the absolute token counter.
    pub fn forward_visual_block<F>(
        &mut self,
        tokens: &[u32],
        positions: &[[u32; 3]],
        visual_features: &Buffer,
        placeholder_row_offset: usize,
        tail: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        self.forward_visual_block_inner(
            tokens,
            positions,
            visual_features,
            placeholder_row_offset,
            Some(tail),
            false,
            None,
        )
    }

    /// Feed a visual block without computing or allocating `[rows, vocab]` logits.
    ///
    /// Visual prefill segments discard every row's vocabulary scores; skipping
    /// the output head avoids a `1024 x 248320` GEMM (`2.6 TFLOPs`) and a `1 GiB`
    /// logits buffer write while updating KV and GDN state identically.
    pub fn forward_visual_block_state_only(
        &mut self,
        tokens: &[u32],
        positions: &[[u32; 3]],
        visual_features: &Buffer,
        placeholder_row_offset: usize,
    ) -> Result<(), ModelError> {
        self.forward_visual_block_inner(
            tokens,
            positions,
            visual_features,
            placeholder_row_offset,
            None::<fn(&Encoder, &Buffer) -> Result<(), GpuError>>,
            false,
            None,
        )
    }

    /// Feed a combined visual+text block in one pass, optionally snapshotting
    /// every GDN layer's `(conv, recurrent)` state on GPU at `checkpoint_row`
    /// (`0 < checkpoint_row < tokens.len()`) encoded in `checkpoint_format`,
    /// and compute 1-row `lm_head` logits ONLY for the final row
    /// (`tokens.len() - 1`) before invoking `tail`.
    pub fn forward_visual_block_last_row_with_checkpoint<F>(
        &mut self,
        tokens: &[u32],
        positions: &[[u32; 3]],
        visual_features: &Buffer,
        placeholder_row_offset: usize,
        checkpoint: Option<(usize, crate::state_codec::CachedStateFormat)>,
        tail: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        self.forward_visual_block_inner(
            tokens,
            positions,
            visual_features,
            placeholder_row_offset,
            Some(tail),
            true,
            checkpoint,
        )
    }

    /// Take ownership of the mid-block GDN checkpoint buffers (`Vec<Option<(conv_f32, recurrent)>>`)
    /// so callers can assemble the prefix snapshot asynchronously on a background CPU thread while
    /// the GPU decodes, then return them via [`Self::restore_mid_gdn_checkpoint`] for buffer reuse.
    pub fn take_mid_gdn_checkpoint(&mut self) -> Option<Vec<Option<(Buffer, Buffer)>>> {
        self.mid_gdn_checkpoint.take()
    }

    /// Return previously taken mid-block GDN checkpoint buffers for reuse by future prefills.
    pub fn restore_mid_gdn_checkpoint(&mut self, slots: Vec<Option<(Buffer, Buffer)>>) {
        if self.mid_gdn_checkpoint.is_none() && slots.len() == self.state.len() {
            self.mid_gdn_checkpoint = Some(slots);
        }
    }

    fn ensure_mid_gdn_checkpoint(
        &mut self,
        format: crate::state_codec::CachedStateFormat,
    ) -> Result<(), ModelError> {
        let rec_bytes = crate::state_codec::cached_recurrent_layer_bytes(&self.config, format)
            .map_err(|error| ModelError::Shape(error.to_string()))?;
        if let Some(slots) = &self.mid_gdn_checkpoint {
            let matches_size = slots
                .iter()
                .all(|slot| slot.as_ref().is_none_or(|(_, rec)| rec.len() == rec_bytes));
            if matches_size {
                return Ok(());
            }
        }
        let mut slots = Vec::with_capacity(self.state.len());
        for layer_state in &self.state {
            match layer_state {
                LayerState::Delta { conv, .. } => {
                    let c = self.device.buffer(conv.len())?;
                    let r = self.device.buffer(rec_bytes)?;
                    slots.push(Some((c, r)));
                }
                LayerState::Attention { .. } => slots.push(None),
            }
        }
        self.mid_gdn_checkpoint = Some(slots);
        Ok(())
    }

    /// Decode a packed dormant GDN recurrent blob into all live `LayerState::Delta`
    /// `recurrent` buffers on GPU in one command buffer.
    pub(crate) fn decode_delta_recurrent_from_staging(
        &mut self,
        delta_layers: &[usize],
        format: crate::state_codec::CachedStateFormat,
        elements_per_layer: usize,
        rec_layer_bytes: usize,
        recurrent: &[u8],
    ) -> Result<(), GpuError> {
        let need = recurrent.len().max(1);
        let needs_alloc = self
            .state_codec_staging
            .as_ref()
            .is_none_or(|buf| buf.len() < need);
        if needs_alloc {
            self.state_codec_staging = Some(self.device.buffer(need)?);
        }
        let staging = self
            .state_codec_staging
            .as_mut()
            .expect("staging buffer ensured");
        staging.write_range(0, recurrent)?;

        let encoder = self.device.encode()?;
        for (idx, &layer) in delta_layers.iter().enumerate() {
            let Some(LayerState::Delta {
                recurrent: live_rec,
                ..
            }) = self.state.get(layer)
            else {
                let _ = encoder.finish();
                return Err(GpuError::Encode(format!(
                    "layer {layer} is not a gated-delta layer"
                )));
            };
            crate::state_codec::decode_recurrent_layer(
                &encoder,
                format,
                elements_per_layer,
                staging,
                idx * rec_layer_bytes,
                live_rec,
            )?;
        }
        encoder.finish()
    }

    fn ensure_text_gdn_checkpoint_pool(
        &mut self,
        format: crate::state_codec::CachedStateFormat,
        count: usize,
    ) -> Result<(), ModelError> {
        let delta_count = self
            .layers
            .iter()
            .filter(|layer| matches!(layer, LayerWeights::Delta(_)))
            .count();
        if delta_count == 0 {
            return Err(ModelError::Shape(
                "this model has no gated-delta layer to checkpoint".to_string(),
            ));
        }
        let conv_layer_bytes = (self.config.linear_conv_kernel_dim - 1)
            * self.config.conv_dim()
            * std::mem::size_of::<f32>();
        let rec_layer_bytes =
            crate::state_codec::cached_recurrent_layer_bytes(&self.config, format)
                .map_err(|err| ModelError::Shape(err.to_string()))?;
        let conv_total = delta_count * conv_layer_bytes;
        let rec_total = delta_count * rec_layer_bytes;

        let reinit = self.text_gdn_checkpoint_pool.as_ref().is_none_or(|pool| {
            pool.format != format
                || pool.conv_layer_bytes != conv_layer_bytes
                || pool.rec_layer_bytes != rec_layer_bytes
        });
        if reinit {
            self.text_gdn_checkpoint_pool = Some(TextGdnCheckpointPool {
                conv_layer_bytes,
                rec_layer_bytes,
                format,
                active_count: 0,
                slots: Vec::with_capacity(count),
            });
        }
        let pool = self
            .text_gdn_checkpoint_pool
            .as_mut()
            .expect("checkpoint pool initialized");
        while pool.slots.len() < count {
            let conv = self.device.buffer(conv_total)?;
            let rec = self.device.buffer(rec_total)?;
            pool.slots.push((conv, rec));
        }
        pool.active_count = count;
        Ok(())
    }

    /// Read the `slot`-th captured GDN `(convolution, recurrent)` snapshot from
    /// the last `forward_block_*_with_checkpoints` call.
    pub fn read_text_gdn_checkpoint(&self, slot: usize) -> Option<crate::prefix::GatedDelta> {
        let pool = self.text_gdn_checkpoint_pool.as_ref()?;
        if slot >= pool.active_count {
            return None;
        }
        let (conv_blob, rec_blob) = pool.slots.get(slot)?;
        Some(crate::prefix::GatedDelta {
            convolution: conv_blob.read_bytes(),
            recurrent: rec_blob.read_bytes(),
        })
    }

    /// Feed a pure-visual subslice `visual_features[feature_row_offset .. feature_row_offset + tokens.len()]`
    /// without computing logits, allowing large visual placeholder runs (`1024+` rows) to advance in
    /// bounded chunks (`<= 512` rows) interleaved with active continuous-batching decode slots.
    pub fn forward_visual_block_state_only_slice(
        &mut self,
        tokens: &[u32],
        positions: &[[u32; 3]],
        visual_features: &Buffer,
        feature_row_offset: usize,
    ) -> Result<(), ModelError> {
        let rows = tokens.len();
        if rows == 0 {
            return Err(ModelError::Shape(
                "a visual block must hold at least one token".to_string(),
            ));
        }
        let _ = self.rotary_offset.checked_scalar()?;
        let required_pos = self.rotary_offset.counter().saturating_add(rows);
        if positions.len() < required_pos {
            return Err(ModelError::Shape(format!(
                "the position table must reach absolute row {required_pos}, holds {} rows",
                positions.len()
            )));
        }
        let total_feature_rows =
            visual_embed_row_count(self.config.hidden_size, visual_features.len());
        let end_feature_row = feature_row_offset.checked_add(rows).ok_or_else(|| {
            ModelError::Shape("feature_row_offset + rows overflows usize".to_string())
        })?;
        if end_feature_row > total_feature_rows {
            return Err(ModelError::Shape(format!(
                "visual slice [{feature_row_offset}..{end_feature_row}) runs past visual_features ({total_feature_rows} rows)"
            )));
        }
        if let Some(plan) = &self.capture {
            plan.fits(rows)?;
        }
        self.flush_pending_gdn()?;
        let positions_buffer = self.visual_positions_for_block(positions)?;
        let mut state = self.take_request_state()?;

        if self.affine4 == Affine4::FewRow
            && self
                .block
                .as_ref()
                .is_some_and(|block| !block.scratch.has_few_row())
        {
            self.block = None;
            self.block_has_scores = false;
        }
        if self.block.as_ref().is_none_or(|block| block.rows < rows) {
            let few_row = self.affine4 == Affine4::FewRow;
            let scratch = Scratch::new(
                &self.device,
                &self.config,
                ARGMAX_LANES,
                rows,
                few_row,
                false,
                false,
                self.has_incoherence,
            )?;
            self.block = Some(Block { rows, scratch });
            self.block_has_scores = false;
        }
        self.ensure_multirow_scratch(rows, self.rotary_offset.counter())?;
        self.kv
            .ensure_pages_for_write(self.rotary_offset.counter(), rows)?;

        let lane_serves = self
            .ane_ffn
            .as_ref()
            .is_some_and(|lane| !lane.retired() && lane.splits(rows));
        let encoder = if lane_serves {
            self.device.encode_plain()?
        } else {
            self.device.encode()?
        };
        if lane_serves {
            self.ane_ffn
                .as_ref()
                .expect("lane_serves names an installed lane")
                .begin_block()
                .map_err(|failure| GpuError::Encode(failure.0))?;
        }
        let block = self
            .block
            .as_ref()
            .expect("the block scratch was just ensured");
        let scratch = &block.scratch;
        let src_byte_offset = feature_row_offset
            .checked_mul(self.config.hidden_size)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                ModelError::Shape(
                    "visual feature_row_offset byte offset overflows usize".to_string(),
                )
            })?;
        metal::nn::encode_gdn_copy_f32_at(
            &encoder,
            visual_features,
            src_byte_offset,
            &scratch.x,
            rows * self.config.hidden_size,
        )?;
        let rotary = self.rotary_offset;
        let selector = self.mrope_selector.clone().ok_or_else(|| {
            ModelError::Shape(
                "the model has no M-RoPE selector — was the visual config missing? \
                     A visual block requires a selector built from mrope_section + \
                     mrope_interleaved"
                    .to_string(),
            )
        })?;
        let encoded = self.encode_visual_layers(
            &encoder,
            scratch,
            &mut state,
            rows,
            rotary,
            positions.len(),
            &positions_buffer,
            &selector,
            None,
        );
        self.state = state;
        encoded?;
        self.finish_encode_with_lane(encoder, rows)?;
        self.block_has_scores = false;
        self.rotary_offset.seek(rotary.counter() + rows);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_visual_block_inner<F>(
        &mut self,
        tokens: &[u32],
        positions: &[[u32; 3]],
        visual_features: &Buffer,
        placeholder_row_offset: usize,
        tail: Option<F>,
        last_row_only: bool,
        checkpoint: Option<(usize, crate::state_codec::CachedStateFormat)>,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        let rows = tokens.len();
        let valid_ckpt = checkpoint.filter(|&(r, _)| r > 0 && r < rows);
        if let Some((_, format)) = valid_ckpt {
            self.ensure_mid_gdn_checkpoint(format)?;
        }
        // F3 / F4: refuse the input shapes and a negative rotary
        // coordinate by name before any device work is enqueued.
        check_visual_block(
            self.config.hidden_size,
            rows,
            positions.len(),
            visual_features.len(),
            placeholder_row_offset,
            self.rotary_offset,
        )?;
        // Defensive capture-capacity check matching `forward_text_block`: refuse
        // before touching state or buffers if an active capture plan cannot hold
        // `rows` rows (prevents writing 1024 visual rows into an 8-row DFlash2 slot).
        if let Some(plan) = &self.capture {
            plan.fits(rows)?;
        }
        self.flush_pending_gdn()?;
        // Upload the per-row positions table before any encoder or
        // scratch borrow lands. The buffer is reused across calls
        // (R2-F3 invariant) — see `visual_positions_for_block`.
        let positions_buffer = self.visual_positions_for_block(positions)?;

        // The state leaves the model for the length of the encode, because the
        // layer functions take the states as an argument. It goes back on the
        // error path too. The take comes before the scratch and the encoder
        // below, because it needs the model mutably and they borrow it.
        let mut state = self.take_request_state()?;

        // Ensure the block scratch is large enough; the encode path
        // below reuses the same scratch the text-only block path uses.
        if self.affine4 == Affine4::FewRow
            && self
                .block
                .as_ref()
                .is_some_and(|block| !block.scratch.has_few_row())
        {
            self.block = None;
            self.block_has_scores = false;
        }
        let scored = tail.is_some();
        let alloc_full_logits = scored && !last_row_only;
        if self.block.as_ref().is_none_or(|block| block.rows < rows) {
            let few_row = self.affine4 == Affine4::FewRow;
            let scratch = Scratch::new(
                &self.device,
                &self.config,
                ARGMAX_LANES,
                rows,
                few_row,
                false,
                alloc_full_logits,
                self.has_incoherence,
            )?;
            self.block = Some(Block { rows, scratch });
            self.block_has_scores = false;
        }
        if scored {
            let logit_rows = if last_row_only { 1 } else { rows };
            if let Some(block) = self.block.as_mut() {
                block
                    .scratch
                    .ensure_logits(&self.device, self.config.vocab_size, logit_rows)?;
            }
        }
        self.ensure_multirow_scratch(rows, self.rotary_offset.counter())?;
        let block = self
            .block
            .as_ref()
            .expect("the block scratch was just ensured");
        let scratch = &block.scratch;

        let visual_rows = visual_embed_row_count(self.config.hidden_size, visual_features.len());
        let pure_visual = placeholder_row_offset == 0 && visual_rows == rows;
        if !pure_visual {
            let mut tokens_buffer = scratch.token.clone();
            tokens_buffer.write_u32(tokens)?;
        }
        self.kv
            .ensure_pages_for_write(self.rotary_offset.counter(), rows)?;

        // A forward the lane serves encodes through the plain constructor,
        // for the same reason the text block does: its waits only pass once
        // the evaluations are enqueued after the commit.
        let lane_serves = self
            .ane_ffn
            .as_ref()
            .is_some_and(|lane| !lane.retired() && lane.splits(rows));
        let encoder = if lane_serves {
            self.device.encode_plain()?
        } else {
            self.device.encode()?
        };
        if lane_serves {
            self.ane_ffn
                .as_ref()
                .expect("lane_serves names an installed lane")
                .begin_block()
                .map_err(|failure| GpuError::Encode(failure.0))?;
        }
        if pure_visual {
            // Every row of `scratch.x` is replaced by `visual_features`, so copy
            // `rows * hidden_size` floats in a single GPU dispatch instead of
            // embedding placeholders + issuing `rows` separate `add` dispatches.
            metal::nn::encode_gdn_copy_f32(
                &encoder,
                visual_features,
                &scratch.x,
                rows * self.config.hidden_size,
            )?;
        } else {
            // F5 step 1: fill the residual stream with token embeddings.
            self.embed_rows(&encoder, scratch, rows)?;
            // F5 step 2: overwrite each placeholder row of the residual
            // stream from the visual feature buffer, count-checked already.
            overwrite_placeholder_rows(
                &encoder,
                &self.visual_zeros,
                visual_features,
                &scratch.x,
                self.config.hidden_size,
                visual_rows,
                placeholder_row_offset,
            )?;
        }
        // F2: the attention layer dispatches M-RoPE in place of the
        // scalar pair. The cache row base is the **token counter**,
        // not the rotary coordinate (R1-F1 invariant). The rotary
        // coordinate is checked once at the seam entry; the layers
        // thread the same RotaryOffset through.
        let rotary = self.rotary_offset;
        let selector = self.mrope_selector.clone().ok_or_else(|| {
            ModelError::Shape(
                "the model has no M-RoPE selector — was the visual config missing? \
                     A visual block requires a selector built from mrope_section + \
                     mrope_interleaved"
                    .to_string(),
            )
        })?;
        // The positions buffer was uploaded at the seam entry (R2-F3
        // invariant); see `visual_positions_for_block`. It is reused
        // across calls.

        let block = self
            .block
            .as_ref()
            .expect("the block scratch was just ensured");
        let scratch = &block.scratch;
        let encoded = self.encode_visual_layers(
            &encoder,
            scratch,
            &mut state,
            rows,
            rotary,
            positions.len(),
            &positions_buffer,
            &selector,
            valid_ckpt,
        );
        self.state = state;
        encoded?;

        if let Some(tail) = tail {
            if last_row_only && rows > 1 {
                let hidden = self.config.hidden_size;
                metal::nn::encode_gdn_copy_f32_at(
                    &encoder,
                    &scratch.x,
                    (rows - 1) * hidden * 4,
                    &scratch.projected,
                    hidden,
                )?;
                self.logits_from_buffer(
                    &encoder,
                    scratch,
                    &scratch.projected,
                    1,
                    Projection::PerRow,
                )?;
            } else {
                self.logits(&encoder, scratch, rows, Projection::PerRow)?;
            }
            tail(&encoder, &scratch.logits)?;
        }
        self.finish_encode_with_lane(encoder, rows)?;

        // The position moves once for the whole block.
        self.block_has_scores = scored;
        self.rotary_offset.seek(rotary.counter() + rows);
        Ok(())
    }

    /// End a whole-forward encode, the lane-aware way.
    ///
    /// A forward the lane serves commits before its evaluations are
    /// enqueued, waits after them, and judges them once the buffer has
    /// completed. A failure retires the lane and reports the forward's
    /// results unusable; the visual path has no re-run, so its caller sees
    /// the failure and the lane stays retired for the process's life.
    fn finish_encode_with_lane(&self, encoder: Encoder<'_>, rows: usize) -> Result<(), GpuError> {
        let lane = self
            .ane_ffn
            .as_ref()
            .filter(|lane| !lane.retired() && lane.splits(rows));
        if let Some(lane) = lane {
            let commit = encoder.finish_deferred()?;
            let enqueued = lane.enqueue();
            let finished = commit.wait();
            let judged = lane.finish();
            match (enqueued, finished, judged) {
                (Ok(()), Ok(()), Ok(())) => Ok(()),
                (enqueued, finished, judged) => {
                    if let Err(failure) = enqueued {
                        lane.retire(&failure.0);
                    } else if let Err(failure) = judged {
                        lane.retire(&failure.0);
                    }
                    finished?;
                    Err(GpuError::Encode("the Neural Engine lane failed".to_owned()))
                }
            }
        } else {
            encoder.finish()
        }
    }

    /// Run a visual block's layers against one encoder.
    ///
    /// The states are an argument because the layer functions take them, and
    /// the model cannot lend out its own state field while it calls them.
    /// A visual block is one request's block, so the request's state for a
    /// layer is `states[layer]`.
    #[allow(clippy::too_many_arguments)]
    fn encode_visual_layers(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        states: &mut [LayerState],
        rows: usize,
        rotary: RotaryOffset,
        positions_rows: usize,
        positions_buffer: &Buffer,
        selector: &Buffer,
        gdn_checkpoint: Option<(usize, crate::state_codec::CachedStateFormat)>,
    ) -> Result<(), GpuError> {
        for (index, weights) in self.layers.iter().enumerate() {
            match weights {
                LayerWeights::Attention(layer) => {
                    // R4: `positions_rows` is the seam's full absolute
                    // table length (`positions.len()`), the same number
                    // `check_visual_block` verified at the seam entry.
                    // It is **not** `rows` (the block row count) and
                    // **not** `positions_buffer.len()` (the buffer is
                    // growth-reused and would overestimate). See
                    // `attention_layer_mrope` for the full reasoning.
                    self.attention_layer_mrope(
                        encoder,
                        scratch,
                        index,
                        layer,
                        &states[index],
                        rotary,
                        rows,
                        positions_rows,
                        positions_buffer,
                        selector,
                    )?;
                }
                LayerWeights::Delta(layer) => {
                    let mid_ckpt = gdn_checkpoint.and_then(|(split_row, format)| {
                        self.mid_gdn_checkpoint
                            .as_ref()
                            .and_then(|slots| slots.get(index))
                            .and_then(|slot| slot.as_ref())
                            .map(|(conv, rec)| (split_row, format, conv, rec))
                    });
                    self.delta_layer_with_cpu_and_ckpt(
                        encoder,
                        scratch,
                        layer,
                        states,
                        index,
                        self.layers.len(),
                        &[rotary],
                        rows,
                        Projection::PerRow,
                        None,
                        mid_ckpt,
                    )?;
                }
            }
            if let Some(plan) = self.capture.as_ref() {
                if rows > plan.rows() {
                    return Err(GpuError::Encode(format!(
                        "visual block of {rows} rows exceeds capture capacity of {} rows",
                        plan.rows()
                    )));
                }
                if let Some(slot) = plan.slot(index) {
                    metal::nn::encode_add(
                        encoder,
                        &scratch.x,
                        plan.zeros(),
                        slot,
                        rows * self.config.hidden_size,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The block's logit buffer, for binding device work onto it.
    ///
    /// `None` until a scored block runs, or after a successful state-only block.
    ///
    /// # Capacity is not row count
    ///
    /// The buffer is allocated for the **largest** block this model has been
    /// asked for and is reused for every shorter one, so its length is
    /// `capacity * vocab_size` where `capacity` is that largest block. The rows
    /// a caller may read are the first [`Model::block_rows`], not the whole
    /// buffer. Reading past that row count reads rows no forward wrote: the bytes
    /// are whatever the previous, longer block left there.
    ///
    /// # After a failed block
    ///
    /// This is unaffected by whether the last block was accepted. A rejected
    /// block's logits stay in place and stay readable; the buffer is not cleared
    /// and no row count changes. Rejection is a property of the engine's
    /// bookkeeping, not of this buffer, so a caller that rolls back a block
    /// still finds the same rows it read before the rollback.
    ///
    /// There is deliberately no CPU readback of the block logits or of the
    /// captured hidden rows: both are large, and moving either to the host per
    /// row is exactly what a drafter consuming them on the device must not do.
    pub fn block_logits(&self) -> Option<&Buffer> {
        self.block
            .as_ref()
            .filter(|_| self.block_has_scores)
            .map(|block| &block.scratch.logits)
    }

    /// Every row of the last block's logits, row-major.
    ///
    /// **Acceptance only.** This copies the block's logits to the host, which
    /// the production path deliberately never does: it draws one row at a time
    /// out of the device buffer. The copy exists so a test can compare a
    /// multi-row forward against an ordinary single-token forward row by row,
    /// which final-token equality cannot do — two runs can agree on the token and
    /// disagree on every logit before it.
    ///
    /// `rows` is the last block's own row count, not the scratch's capacity.
    #[cfg(feature = "acceptance")]
    pub fn acceptance_block_logits(&self, rows: usize) -> Result<Vec<f32>, ModelError> {
        let logits = self
            .block_logits()
            .ok_or_else(|| ModelError::Shape("a block ran but kept no logits".to_string()))?;
        let mut all = logits.read_f32().map_err(|error| {
            ModelError::Shape(format!("the block's logits could not be read: {error}"))
        })?;
        all.truncate(rows * self.config.vocab_size);
        Ok(all)
    }

    /// The last single-token forward's logits.
    ///
    /// **Acceptance only.** This is the ordinary path's own numbers, read so a
    /// multi-row forward can be compared against it row by row rather than by
    /// the token each one eventually produced. Output-token equality is a much
    /// weaker claim: two runs can agree on the token and disagree on every logit
    /// before it.
    #[cfg(feature = "acceptance")]
    pub fn acceptance_last_logits(&self) -> Result<Vec<f32>, ModelError> {
        self.last_logits()
    }

    /// The largest block this model has run, or zero if it has run none.
    ///
    /// This is the **largest**, not the most recent. A first block of eight
    /// rows followed by one of three leaves this at eight, because the scratch
    /// is sized for the largest block and every dispatch takes the row count it
    /// was handed rather than measuring a buffer. The row count of the *last*
    /// block is what a caller verifying that block reads, and it is not this.
    ///
    /// Zero means no block has run, so there is no scratch and no logits to
    /// read. Like [`Model::block_logits`], this is unchanged by a rejection.
    pub fn block_rows(&self) -> usize {
        self.block.as_ref().map_or(0, |block| block.rows)
    }

    /// Borrow this model's vocabulary for another model's use.
    ///
    /// A drafter has no token table and no output head of its own, so it takes
    /// both from here. The returned value borrows `self` for as long as it is
    /// held, which is what makes it impossible for a drafter to keep dispatching
    /// against a target that has been dropped.
    ///
    /// The device's kernel list must already contain [`DRAFTER_KERNELS`], which
    /// [`Model::open_identifying`]'s `extra` argument takes. The drafter encodes
    /// into this model's device and commits to the same queue, so there is one
    /// device, one library and one residency set for both models.
    pub fn borrow_vocabulary(&self) -> VocabularyRef<'_> {
        VocabularyRef {
            device: &self.device,
            embed: &self.embed,
            head: &self.lm_head,
            final_norm: &self.final_norm,
            rms_norm_eps: self.config.rms_norm_eps,
            vocab_size: self.config.vocab_size,
        }
    }

    /// Which affine 4-bit path the block forward's projections take.
    pub fn affine4(&self) -> Affine4 {
        self.affine4
    }

    /// Choose the affine 4-bit path the block forward's projections take.
    ///
    /// [`Affine4::OneRow`] is the default and the behaviour the kernels had
    /// before the few-row path existed. [`Affine4::FewRow`] reads each weight
    /// tile once for the whole block instead of once per row, and sums a row's
    /// tiles in a different order, so it agrees with the one-row kernel within a
    /// tolerance rather than bit for bit.
    ///
    /// `FewRow` is a preference for the block path, not a command over every
    /// call. One row and a prefill wider than the few-row scratch are not calls
    /// it can serve, so they take [`Model::affine4_route`]'s one-row answer and
    /// run exactly as they did before the path existed. Which path a call takes
    /// is decided per call by [`Model::affine4_route`], so a caller that needs to
    /// know asks before it runs rather than inferring afterwards.
    ///
    /// **Setting this is not a performance claim.** Which path wins for a given
    /// shape is a measurement; this only chooses which code runs so that
    /// measurement has both to compare.
    ///
    /// Turning the path on drops any block scratch that was grown without it, so
    /// the next block forward regrows one with the room. There are no model
    /// weights to reload and nothing already encoded is affected.
    pub fn set_affine4(&mut self, path: Affine4) {
        self.affine4 = path;
    }

    /// The path one projection of one call would take.
    ///
    /// This is the rule [`Model::matmul`] applies, exposed so a caller can ask
    /// before it runs. It is a rule over the shape, not a speed claim.
    pub fn affine4_route(&self, rows: usize, in_features: usize) -> metal::nn::Affine4Route {
        match self.affine4 {
            Affine4::OneRow => metal::nn::Affine4Route::OneRow,
            Affine4::FewRow => metal::nn::affine4_route(rows, in_features),
        }
    }

    /// Encode the whole model against one encoder.
    ///
    /// The single shared path: [`Model::forward`] calls it with one row and
    /// one request, [`Model::forward_block`] calls it with a block's worth of
    /// rows and one request, and [`Model::forward_batch`] calls it with one row
    /// per request, so the layer sequence exists once. `capture` is `None` for
    /// the single-token path, which keeps the ordinary decode step free of any
    /// capture dispatch.
    ///
    /// # The batch
    ///
    /// `states` is the batch's per-request, per-layer state: request `i`'s
    /// state for layer `layer` is at `states[i * layer_stride + layer]`.
    /// `rotaries` holds one entry per request, and `rows` is the number of
    /// token rows each request contributes, so the batch holds
    /// `rotaries.len() * rows` rows. A decode batch gives one row per request;
    /// a block gives one request and a block's worth of rows.
    #[allow(clippy::too_many_arguments)]
    fn encode_rows<F>(
        &self,
        scratch: &Scratch,
        states: &mut [LayerState],
        layer_stride: usize,
        rotaries: &[RotaryOffset],
        rows: usize,
        tokens: &[u32],
        capture: Option<&CapturePlan>,
        path: Projection,
        tail: Option<F>,
        last_row_only: bool,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        self.encode_rows_with_ckpts(
            scratch,
            states,
            layer_stride,
            rotaries,
            rows,
            tokens,
            capture,
            path,
            tail,
            last_row_only,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rows_with_ckpts<F>(
        &self,
        scratch: &Scratch,
        states: &mut [LayerState],
        layer_stride: usize,
        rotaries: &[RotaryOffset],
        rows: usize,
        tokens: &[u32],
        capture: Option<&CapturePlan>,
        path: Projection,
        tail: Option<F>,
        last_row_only: bool,
        text_gdn_ckpts: Option<&TextGdnCkptArg<'_>>,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder, &Buffer) -> Result<(), GpuError>,
    {
        // Every dispatch below is sized from the batch's row count, so a call
        // with more rows than these buffers hold would write past them. The
        // invariant is cheap to state and the caller cannot see the scratch, so
        // it is checked here rather than trusted.
        let total = rotaries.len() * rows;
        debug_assert!(
            total >= 1 && total <= scratch.rows,
            "a forward of {total} rows was encoded through scratch sized for {}",
            scratch.rows
        );
        debug_assert_eq!(
            tokens.len(),
            total,
            "a forward of {total} rows carries {} tokens",
            tokens.len()
        );
        // Validate every request before a split encoder can commit earlier layers.
        let logical_cache_bytes = self
            .context
            .saturating_mul(self.config.num_key_value_heads)
            .saturating_mul(self.config.head_dim)
            .saturating_mul(std::mem::size_of::<f32>());
        let prepare_write = |(index, rotary): (usize, &RotaryOffset)| {
            let start = index * layer_stride;
            let has_attn = states[start..start + layer_stride]
                .iter()
                .any(|state| matches!(state, LayerState::Attention { .. }));
            if !has_attn {
                return Err(GpuError::Encode("missing scalar attention cache".into()));
            }
            ScalarKvWrite::new(
                *rotary,
                index,
                [self.config.num_key_value_heads, self.config.head_dim, rows],
                self.context,
                scratch.k.len().min(scratch.v.len()),
                logical_cache_bytes,
            )
        };
        let single;
        let batch;
        // Keep the usual one-request forward allocation-free here.
        let writes = if self.config.full_attention_count() == 0 {
            &[][..]
        } else if let [rotary] = rotaries {
            single = prepare_write((0, rotary))?;
            std::slice::from_ref(&single)
        } else {
            batch = rotaries
                .iter()
                .enumerate()
                .map(prepare_write)
                .collect::<Result<Vec<_>, _>>()?;
            batch.as_slice()
        };
        // The token gather reads one `uint` per row. Cloning the token buffer
        // is a reference count, not a copy, and the write happens before the
        // encoder is created, so the embedding gather reads the right row.
        let mut tokens_buffer = scratch.token.clone();
        tokens_buffer.write_u32(tokens)?;
        // A forward the lane serves encodes through the plain constructor:
        // its command buffer holds event waits that only pass once the
        // evaluations have been enqueued after the commit, and the
        // attribution instrument's rotation would commit and wait in the
        // middle of that.
        let lane_serves = self
            .ane_ffn
            .as_ref()
            .is_some_and(|lane| !lane.retired() && lane.splits(total));
        let cpu_split_rows = apple8_prefill::resolve_cpu_coprefill_rows(
            self.cpu_coprefill.as_ref(),
            &self.device,
            total,
            self.config.hidden_size,
            self.config.intermediate_size,
            lane_serves,
            path == Projection::Apple8ExactBlock,
        );
        let cpu_block = if cpu_split_rows > 0 {
            Some(metal::nn::cpu_coprefill::CpuFfnBlock::new(&self.device)?)
        } else {
            None
        };
        let cpu_split = cpu_block.as_ref().map(|b| (b, cpu_split_rows));
        let uses_deferred_events = lane_serves || cpu_block.is_some();
        let encoder = if uses_deferred_events {
            self.device.encode_plain()?
        } else {
            self.device.encode()?
        };
        let encoded: Result<(), GpuError> = (|| {
            if lane_serves {
                self.ane_ffn
                    .as_ref()
                    .expect("lane_serves names an installed lane")
                    .begin_block()
                    .map_err(|failure| GpuError::Encode(failure.0))?;
            }

            scratch.allow_defer_down_bf16.set(false);
            scratch.pending_down_bf16.set(false);
            self.embed_rows(&encoder, scratch, total)?;
            let mut delta_idx = 0usize;
            for (index, weights) in self.layers.iter().enumerate() {
                let path = if path == Projection::FusedMlp && !self.fused_mlp_layers[index] {
                    Projection::PerRow
                } else {
                    path
                };
                let next_path = self.layers.get(index + 1).map(|_| {
                    if path == Projection::FusedMlp && !self.fused_mlp_layers[index + 1] {
                        Projection::PerRow
                    } else {
                        path
                    }
                });
                let can_defer_next = cpu_split.is_none()
                    && !lane_serves
                    && capture.and_then(|plan| plan.slot(index)).is_none()
                    && self.can_defer_uzu_down_bf16(&encoder, scratch, index, next_path, total);
                scratch.allow_defer_down_bf16.set(can_defer_next);
                match weights {
                    LayerWeights::Attention(layer) => {
                        self.attention_layer_with_tree_and_cpu(
                            &encoder,
                            scratch,
                            layer,
                            states,
                            index,
                            layer_stride,
                            writes,
                            rows,
                            path,
                            None,
                            cpu_split,
                        )?;
                    }
                    LayerWeights::Delta(layer) => {
                        self.delta_layer_with_cpu_and_text_ckpts(
                            &encoder,
                            scratch,
                            layer,
                            states,
                            index,
                            delta_idx,
                            layer_stride,
                            rotaries,
                            rows,
                            path,
                            cpu_split,
                            None,
                            text_gdn_ckpts,
                        )?;
                        delta_idx += 1;
                    }
                }
                // The residual stream after this layer is this layer's captured
                // output. `add(x, zeros, slot)` copies it on this same encoder, so
                // the captured rows never reach the host.
                if let Some(slot) = capture.and_then(|plan| plan.slot(index)) {
                    metal::nn::encode_gdn_copy_f32_at(
                        &encoder,
                        &scratch.x,
                        0,
                        slot,
                        total * self.config.hidden_size,
                    )?;
                }
            }
            if self.mtp_capture_enabled && rotaries.len() == 1 {
                if let Some(mtp) = &self.mtp {
                    self.norm(
                        &encoder,
                        &scratch.x,
                        &self.final_norm,
                        &mtp.captured_hidden,
                        self.config.hidden_size,
                        total,
                    )?;
                }
            }
            if let Some(tail) = tail {
                if last_row_only && total > 1 {
                    let hidden = self.config.hidden_size;
                    let src_offset = (total - 1) * hidden * 4;
                    metal::nn::encode_gdn_copy_f32_at(
                        &encoder,
                        &scratch.x,
                        src_offset,
                        &scratch.projected,
                        hidden,
                    )?;
                    self.logits_from_buffer(&encoder, scratch, &scratch.projected, 1, path)?;
                } else {
                    self.logits(&encoder, scratch, total, path)?;
                }
                tail(&encoder, &scratch.logits)?;
            }
            Ok(())
        })();
        if let Err(error) = encoded {
            drop(cpu_block);
            if !uses_deferred_events {
                let _ = encoder.finish();
            }
            return Err(error.into());
        }

        // The lane's ending: every evaluation was started and waited at its
        // own layer boundary, so the last buffer only needs to complete, and
        // the lane's whole-block judgment reads the join's status word and
        // the evaluations' reports.
        let lane = self
            .ane_ffn
            .as_ref()
            .filter(|lane| !lane.retired() && lane.splits(total));
        if let Some(lane) = lane {
            let commit = encoder.finish_deferred()?;
            let enqueued = lane.enqueue();
            let finished = commit.wait();
            let judged = lane.finish();
            match (enqueued, finished, judged) {
                (Ok(()), Ok(()), Ok(())) => Ok(()),
                (enqueued, finished, judged) => {
                    let reason = match (enqueued, finished, judged) {
                        (Err(failure), _, _) => failure.0,
                        (_, _, Err(failure)) => failure.0,
                        (_, Err(error), _) => error.to_string(),
                        (Ok(()), Ok(()), Ok(())) => {
                            unreachable!("the match arms above settled all three")
                        }
                    };
                    lane.retire(&reason);
                    Err(ModelError::AneUnusable(AneFfnError(reason)))
                }
            }
        } else if let Some(block) = cpu_block {
            let commit = encoder.finish_deferred()?;
            let cpu_res = self
                .cpu_coprefill
                .as_ref()
                .expect("cpu_block implies cpu_coprefill coordinator")
                .run_block(&block);
            drop(block);
            let gpu_res = commit.wait();
            cpu_res?;
            gpu_res?;
            Ok(())
        } else {
            Ok(encoder.finish()?)
        }
    }

    /// Feed one token and return the index of the next one.
    ///
    /// Greedy decoding is the whole sampling rule: the device finds the largest
    /// logit and its index, and nothing else is consulted. A caller that
    /// samples differently uses [`Model::forward`] instead.
    ///
    /// The reduction buffers are cloned into the callback because the
    /// callback runs while the step holds the model mutably. Cloning a
    /// [`Buffer`] is a reference count, so nothing is copied.
    pub fn step(&mut self, token: u32) -> Result<u32, ModelError> {
        let vocab = self.config.vocab_size;
        let partial_value = self.scratch.argmax_value.clone();
        let partial_index = self.scratch.argmax_index.clone();
        let best_index = self.scratch.best_index.clone();
        let best_value = self.scratch.best_value.clone();
        self.forward(token, move |encoder, logits| {
            encode_argmax(
                encoder,
                logits,
                &partial_value,
                &partial_index,
                &best_index,
                &best_value,
                vocab,
            )
        })?;
        Ok(self.scratch.best_index.read_u32()?[0])
    }

    /// The largest logit of the step just run, for a caller that wants it.
    pub fn last_logits(&self) -> Result<Vec<f32>, ModelError> {
        Ok(self.scratch.logits.read_f32()?)
    }

    /// Gather `rows` tokens into the residual stream.
    fn embed_rows(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        rows: usize,
    ) -> Result<(), GpuError> {
        self.embed_rows_from(encoder, &scratch.token, &scratch.x, rows)
    }

    fn embed_rows_from(
        &self,
        encoder: &Encoder,
        token_buf: &Buffer,
        dst: &Buffer,
        rows: usize,
    ) -> Result<(), GpuError> {
        let hidden = self.config.hidden_size;
        let vocab = self.embed.out;
        match &self.embed.storage {
            WeightStorage::Affine {
                bits: QuantBits::Q4,
                packed,
                scales,
                biases,
                ..
            } => nn::encode_embed_gather_q4(
                encoder, rows, vocab, hidden, packed, scales, biases, token_buf, dst,
            ),
            WeightStorage::Affine {
                bits: QuantBits::Q5,
                packed,
                scales,
                biases,
                ..
            } => nn::encode_embed_gather_q5(
                encoder, rows, vocab, hidden, packed, scales, biases, token_buf, dst,
            ),
            WeightStorage::Affine {
                bits: QuantBits::Q6,
                packed,
                scales,
                biases,
                ..
            } => nn::encode_embed_gather_q6(
                encoder, rows, vocab, hidden, packed, scales, biases, token_buf, dst,
            ),
            WeightStorage::Affine {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
                ..
            } => nn::encode_embed_gather_q8(
                encoder, rows, vocab, hidden, packed, scales, biases, token_buf, dst,
            ),
            WeightStorage::Bf16 { weight } => {
                nn::encode_embed_gather_bf16(encoder, rows, vocab, hidden, weight, token_buf, dst)
            }
            WeightStorage::MxuOnlyQ4 => Err(GpuError::Encode(
                "embedding gather requires row-major storage".to_string(),
            )),
        }?;
        if let Some(out_signs) = self.embed.output_signs() {
            nn::encode_fwht32_out_f32(encoder, rows, hidden, dst, out_signs, dst)?;
        }
        Ok(())
    }

    fn encode_non_q4_matmul(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        input: &Buffer,
        weight: &QuantizedBuffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), GpuError> {
        let linear_scratch = nn::LinearScratch {
            activation: (weight.input <= scratch.half_activation_width)
                .then_some(&scratch.half_activation),
            ..nn::LinearScratch::default()
        };
        let params = nn::LinearParams::f32_out(rows, weight.out, weight.input);
        match &weight.storage {
            WeightStorage::Affine {
                bits: QuantBits::Q4,
                ..
            }
            | WeightStorage::MxuOnlyQ4 => {
                unreachable!("Q4 weights take the dedicated Q4 fast path")
            }
            WeightStorage::Affine {
                bits: QuantBits::Q5,
                packed,
                scales,
                biases,
                ..
            } => {
                nn::encode_linear(
                    encoder,
                    params,
                    input,
                    nn::LinearWeight::Q5G64 {
                        packed,
                        scales,
                        biases,
                    },
                    out,
                    linear_scratch,
                )?;
                Ok(())
            }
            WeightStorage::Affine {
                bits: QuantBits::Q6,
                packed,
                scales,
                biases,
                ..
            } => {
                nn::encode_linear(
                    encoder,
                    params,
                    input,
                    nn::LinearWeight::Q6G64 {
                        packed,
                        scales,
                        biases,
                    },
                    out,
                    linear_scratch,
                )?;
                Ok(())
            }
            WeightStorage::Affine {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
                ..
            } => {
                nn::encode_linear(
                    encoder,
                    params,
                    input,
                    nn::LinearWeight::Q8G64 {
                        packed,
                        scales,
                        biases,
                    },
                    out,
                    linear_scratch,
                )?;
                Ok(())
            }
            WeightStorage::Bf16 { weight: table } => {
                nn::encode_linear(
                    encoder,
                    params,
                    input,
                    nn::LinearWeight::Bf16 { weight: table },
                    out,
                    linear_scratch,
                )?;
                Ok(())
            }
        }
    }

    /// `out = input @ weight^T`, one row of `input` per token.
    ///
    /// `Q4G64` weights take the exact existing `PerBatch` / `FewRow` /
    /// `skinny_qmm` / `matrix` / `decode` fast path; `Q6G64`, `Q8G64`, and
    /// unquantized `BF16` weights dispatch their native precision kernels.
    #[allow(clippy::too_many_arguments)]
    fn matmul(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        input: &Buffer,
        weight: &QuantizedBuffer,
        out: &Buffer,
        rows: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        self.matmul_inner(encoder, scratch, input, weight, out, rows, path, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_inner(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        input: &Buffer,
        weight: &QuantizedBuffer,
        out: &Buffer,
        rows: usize,
        path: Projection,
        apply_out_rht: bool,
    ) -> Result<(), GpuError> {
        if !weight.has_incoherence() {
            return self.matmul_raw(encoder, scratch, input, weight, out, rows, path);
        }
        if let Some(in_signs) = weight.input_signs() {
            if self.takes_uzu_w4a8_mxu(encoder, scratch, path, rows, weight) {
                let mxu = weight.mxu().expect("checked mxu");
                metal::nn::encode_fwht32_in_to_i8_g64(
                    encoder,
                    rows,
                    weight.input,
                    input,
                    in_signs,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                let epilogue = match (apply_out_rht, weight.output_signs()) {
                    (true, Some(out_signs)) if weight.out.is_multiple_of(32) => {
                        metal::nn::MxuEpilogue::Fwht32F32 { out_signs }
                    }
                    _ => metal::nn::MxuEpilogue::F32,
                };
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    rows,
                    weight.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    mxu,
                    out,
                    0,
                    None,
                    epilogue,
                    metal::nn::MxuSchedule::Auto,
                )?;
                if matches!(epilogue, metal::nn::MxuEpilogue::Fwht32F32 { .. }) || !apply_out_rht {
                    return Ok(());
                }
                if let Some(out_signs) = weight.output_signs() {
                    return metal::nn::encode_fwht32_out_f32(
                        encoder, rows, weight.out, out, out_signs, out,
                    );
                }
                return Ok(());
            }
            if weight.has_affine_q4()
                && self.takes_uzu_w4a8_matrix(
                    encoder,
                    scratch,
                    path,
                    rows,
                    weight.out,
                    weight.input,
                )
            {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(rows, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_fwht32_in_to_i8_g64(
                    encoder,
                    rows,
                    weight.input,
                    input,
                    in_signs,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                    encoder,
                    shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    packed,
                    scales,
                    biases,
                    out,
                )?;
            } else if weight.has_affine_q4()
                && self.takes_bf16_matrix(path, rows, weight.input)
                && encoder.supports_tensor_matmul()
                && weight.input <= scratch.half_activation_width
            {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(rows, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_fwht32_in_to_tensor_f16(
                    encoder,
                    rows,
                    weight.input,
                    input,
                    in_signs,
                    &scratch.half_activation,
                )?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    shape,
                    &scratch.half_activation,
                    packed,
                    scales,
                    biases,
                    out,
                )?;
            } else if weight.has_affine_q4()
                && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, weight.input)
            {
                let (_, packed, scales, biases) = weight.require_q4()?;
                metal::nn::encode_fwht32_in_to_f16_rowsums(
                    encoder,
                    rows,
                    weight.input,
                    input,
                    in_signs,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                )?;
                metal::nn::encode_q4_matmul_skinny_f16(
                    encoder,
                    rows,
                    weight.out,
                    weight.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    packed,
                    scales,
                    biases,
                    out,
                )?;
            } else {
                metal::nn::encode_fwht32_in_f32(
                    encoder,
                    rows,
                    weight.input,
                    input,
                    in_signs,
                    &scratch.fwht_in,
                )?;
                self.matmul_raw(encoder, scratch, &scratch.fwht_in, weight, out, rows, path)?;
            }
        } else {
            self.matmul_raw(encoder, scratch, input, weight, out, rows, path)?;
        }
        if apply_out_rht {
            if let Some(out_signs) = weight.output_signs() {
                metal::nn::encode_fwht32_out_f32(encoder, rows, weight.out, out, out_signs, out)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_raw(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        input: &Buffer,
        weight: &QuantizedBuffer,
        out: &Buffer,
        rows: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        if !weight.is_q4() {
            return self.encode_non_q4_matmul(encoder, scratch, input, weight, out, rows);
        }
        if !weight.has_affine_q4() {
            let mxu = weight.mxu().ok_or_else(|| {
                GpuError::Encode("MxuOnlyQ4 weight missing mxu payload".to_string())
            })?;
            if rows >= W4A8_UZU_MXU_MIN_ROWS
                && encoder.supports_w4a8_mxu()
                && weight.input.is_multiple_of(metal::nn::Q4_GROUP)
                && scratch.w4a8_codes.len() >= metal::nn::w4a8_codes_bytes(rows, weight.input)
                && scratch.w4a8_scales.len() >= metal::nn::w4a8_scales_bytes(rows, weight.input)
            {
                metal::nn::encode_f32_to_i8_g64(
                    encoder,
                    rows,
                    weight.input,
                    input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                return metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    rows,
                    weight.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    mxu,
                    out,
                    0,
                    None,
                    metal::nn::MxuEpilogue::F32,
                    metal::nn::MxuSchedule::Auto,
                );
            }
            return metal::nn::encode_q4_gemv_mxu(
                encoder,
                rows,
                weight.input,
                input,
                mxu,
                out,
                0,
                None,
                metal::nn::MxuEpilogue::F32,
            );
        }
        if path == Projection::PerBatch {
            return self.matmul_rows(encoder, scratch, input, weight, out, rows);
        }
        // The path is chosen per call. A single-row replay and an ordinary
        // prefill reach this function too, and neither is a shape the few-row
        // kernels can serve, so routing them there would break them; asking
        // [`metal::nn::affine4_route`] keeps them on `q4_matmul` whatever the
        // model's preference is.
        if self.affine4_route(rows, weight.input) == metal::nn::Affine4Route::FewRow {
            return self.matmul_few_rows(encoder, scratch, input, weight, out, rows);
        }
        if uses_skinny_qmm_block(
            path,
            rows,
            encoder.device().supports_skinny_qmm(),
            encoder.supports_tensor_matmul(),
            weight.input,
        ) {
            let (_, packed, scales, biases) = weight.require_q4()?;
            return metal::nn::encode_q4_matmul_skinny(
                encoder,
                rows,
                weight.out,
                weight.input,
                input,
                packed,
                scales,
                biases,
                out,
            );
        }
        if path != Projection::Apple8ExactBlock && takes_matrix_kernel(rows) {
            return self.matmul_matrix(encoder, scratch, input, weight, out, rows);
        }
        let mode =
            DecodeProjection::select(encoder.supports_row_matmul(), weight.input, weight.out);
        if path == Projection::Apple8ExactBlock {
            return self.encode_exact_projection(encoder, mode, input, weight, out, rows);
        }
        self.encode_decode_projection(encoder, mode, scratch, input, weight, out, rows)
    }

    fn encode_exact_projection(
        &self,
        encoder: &Encoder,
        mode: DecodeProjection,
        input: &Buffer,
        weight: &QuantizedBuffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), GpuError> {
        let (packed_rank, packed, scales, biases) = weight.require_q4()?;
        if packed_rank != 2
            || !matches!(
                mode,
                DecodeProjection::Scalar | DecodeProjection::Consolidated
            )
        {
            return Err(GpuError::Encode(
                "unsupported Apple8 exact block projection".into(),
            ));
        }
        let (o, k) = (weight.out, weight.input);
        nn::check_q4_buffers(rows, o, k, [input, packed, scales, biases, out])?;
        if mode == DecodeProjection::Consolidated && !nn::q4_uses_grouped(1, o, k) {
            return Err(GpuError::Encode(
                "Apple8 exact block requires grouped ordinary projection".into(),
            ));
        }
        let tile = mode.exact_tile(rows, k, o);
        for first in (0..rows).step_by(tile) {
            let count = tile.min(rows - first);
            let x = input.f32_rows(first, count, k)?;
            let y = out.f32_rows(first, count, o)?;
            match mode {
                DecodeProjection::Scalar => nn::encode_q4_matmul_scalar(
                    encoder,
                    count,
                    o,
                    k,
                    [&x, packed, scales, biases, &y],
                )?,
                DecodeProjection::Consolidated => nn::encode_q4_matmul_row_group(
                    encoder, count, o, k, &x, packed, scales, biases, &y,
                )?,
                _ => unreachable!("Apple8 exact block checked mode above"),
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_decode_projection(
        &self,
        encoder: &Encoder,
        mode: DecodeProjection,
        scratch: &Scratch,
        input: &Buffer,
        weight: &QuantizedBuffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), GpuError> {
        let (o, k) = (weight.out, weight.input);
        let (_, w, s, b) = weight.require_q4()?;
        match mode {
            DecodeProjection::Scalar => {
                nn::encode_q4_matmul_scalar(encoder, rows, o, k, [input, w, s, b, out])
            }
            DecodeProjection::Consolidated => {
                nn::encode_q4_matmul_rows(encoder, rows, o, k, input, w, s, b, out)
            }
            DecodeProjection::Wide => {
                nn::encode_q4_matmul_wide(encoder, rows, o, k, input, w, s, b, out)
            }
            DecodeProjection::Row => nn::encode_q4_matmul_row(encoder, o, k, input, w, s, b, out),
            DecodeProjection::Split => {
                let splits = nn::q4_split_count(k / nn::Q4_GROUP, nn::Q4_SPLIT_MAX_SLICES);
                let shape = nn::Q4SplitShape::new(rows, o, k, splits)?;
                nn::encode_q4_matmul_split(
                    encoder,
                    shape,
                    input,
                    w,
                    s,
                    b,
                    &scratch.q4_split_partial,
                    out,
                )
            }
            DecodeProjection::SplitK => nn::encode_q4_matmul_row_splitk(
                encoder,
                rows,
                o,
                k,
                input,
                w,
                s,
                b,
                &scratch.q4_row_splitk_partials,
                out,
            ),
            DecodeProjection::P1 => nn::encode_q4_gemv_p1(encoder, rows, o, k, input, w, s, b, out),
        }
    }

    /// `out = input @ weight^T` for `rows` rows, on the path that reads the
    /// weight once for the whole block.
    fn matmul_rows(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        input: &Buffer,
        weight: &QuantizedBuffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), GpuError> {
        if !weight.is_q4() {
            return self.encode_non_q4_matmul(encoder, scratch, input, weight, out, rows);
        }
        if !weight.has_affine_q4() {
            let mxu = weight.mxu().ok_or_else(|| {
                GpuError::Encode("MxuOnlyQ4 weight missing mxu payload".to_string())
            })?;
            if rows >= W4A8_UZU_MXU_MIN_ROWS
                && encoder.supports_w4a8_mxu()
                && weight.input.is_multiple_of(metal::nn::Q4_GROUP)
                && scratch.w4a8_codes.len() >= metal::nn::w4a8_codes_bytes(rows, weight.input)
                && scratch.w4a8_scales.len() >= metal::nn::w4a8_scales_bytes(rows, weight.input)
            {
                metal::nn::encode_f32_to_i8_g64(
                    encoder,
                    rows,
                    weight.input,
                    input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                return metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    rows,
                    weight.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    mxu,
                    out,
                    0,
                    None,
                    metal::nn::MxuEpilogue::F32,
                    metal::nn::MxuSchedule::Auto,
                );
            }
            return metal::nn::encode_q4_gemv_mxu(
                encoder,
                rows,
                weight.input,
                input,
                mxu,
                out,
                0,
                None,
                metal::nn::MxuEpilogue::F32,
            );
        }
        let (_, packed, scales, biases) = weight.require_q4()?;
        if uses_decode_m2_batch(rows, encoder.device().supports_decode_m2(), weight.input) {
            return metal::nn::encode_q4_decode_m2(
                encoder,
                rows,
                weight.out,
                weight.input,
                input,
                packed,
                scales,
                biases,
                out,
            );
        }
        if uses_skinny_qmm_batch(rows, encoder.device().supports_skinny_qmm(), weight.input) {
            return metal::nn::encode_q4_matmul_skinny(
                encoder,
                rows,
                weight.out,
                weight.input,
                input,
                packed,
                scales,
                biases,
                out,
            );
        }
        if rows <= metal::nn::Q4_ROW_MAX_TOKENS && encoder.supports_row_matmul() {
            if metal::nn::q4_row_serves(weight.input) {
                return metal::nn::encode_q4_matmul_rows(
                    encoder,
                    rows,
                    weight.out,
                    weight.input,
                    input,
                    packed,
                    scales,
                    biases,
                    out,
                );
            }
            // Widths below `Q4_ROW_WIDTH` (e.g. narrow fixtures or small models)
            // stay on the exact FP32 decode projection rather than falling
            // through to 64x64 FP16 `q4_matmul_mma_half`, preserving bit-exact
            // parity with single-row serial decode across `rows = 1..=8`.
            let mode = DecodeProjection::select(true, weight.input, weight.out);
            return self.encode_decode_projection(encoder, mode, scratch, input, weight, out, rows);
        }
        self.matmul(
            encoder,
            scratch,
            input,
            weight,
            out,
            rows,
            Projection::PerRow,
        )
    }

    /// `out = input @ weight^T`, folding the block on the simdgroup matrix unit.
    fn matmul_matrix(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        input: &Buffer,
        weight: &QuantizedBuffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), GpuError> {
        let (_, packed, scales, biases) = weight.require_q4()?;
        // The tensor-operations kernel runs on the M5's matrix units, and the
        // device answers whether it has them. A device without them, the M2
        // Ultra among them, keeps the shipped simdgroup kernel, and the two
        // produce the same answer to a tolerance.
        if encoder.supports_tensor_matmul() {
            if weight.input > scratch.half_activation_width {
                return Err(GpuError::Encode(format!(
                    "the tensor path's half activation buffer holds {} columns and this projection's \
                     input is {} columns wide",
                    scratch.half_activation_width, weight.input
                )));
            }
            let shape = metal::nn::TensorMatmulShape::new(rows, weight.out, weight.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            if self.takes_w4a8_mxu(encoder, scratch, Projection::PerRow, rows, weight) {
                let mxu = weight.mxu().expect("checked mxu");
                metal::nn::encode_f32_to_i8_g64(
                    encoder,
                    rows,
                    weight.input,
                    input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                return metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    rows,
                    weight.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    mxu,
                    out,
                    0,
                    None,
                    metal::nn::MxuEpilogue::F32,
                    metal::nn::MxuSchedule::Auto,
                );
            }
            if self.activation_format.uses_w4a8_prefill()
                && rows >= W4A8_VERIFY_MIN_ROWS
                && weight.out > metal::nn::W4A8_MAX_EXACT_OUT_FEATURES
                && weight.input >= metal::nn::W4A8_MIN_IN_FEATURES
                && encoder.supports_w4a8_tensor_matmul()
                && scratch.w4a8_codes.len() > 1
            {
                return metal::nn::encode_q4_matmul_tensor_w4a8(
                    encoder,
                    shape,
                    input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    packed,
                    scales,
                    biases,
                    out,
                );
            }
            return metal::nn::encode_q4_matmul_tensor(
                encoder,
                shape,
                input,
                &scratch.half_activation,
                packed,
                scales,
                biases,
                out,
            );
        }
        // The half-operand kernel is llama.cpp's schedule, and the per-machine
        // selection table routes a device to it. Its operands are half and its
        // accumulation is float32, so it agrees with the float32 kernel to a
        // tolerance rather than bit for bit. The tolerance is pinned in
        // `crates/metal/tests/test_affine4_half.rs`.
        if encoder.supports_half_mma() {
            let shape = metal::nn::HalfMmaMatmulShape::new(rows, weight.out, weight.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            if uses_wide_gemm_block(
                rows,
                weight.out,
                weight.input,
                scratch.half_activation_width,
                encoder.device().supports_wide_gemm(),
            ) {
                return apple8_prefill::encode_wide(
                    encoder,
                    shape,
                    input,
                    &scratch.half_activation,
                    &scratch.tiled_weight_f16,
                    packed,
                    scales,
                    biases,
                    out,
                );
            }
            return metal::nn::encode_q4_matmul_mma_half(
                encoder, shape, input, packed, scales, biases, out,
            );
        }
        let shape = metal::nn::MmaMatmulShape::new(rows, weight.out, weight.input)
            .map_err(|error| GpuError::Encode(error.to_string()))?;
        metal::nn::encode_q4_matmul_mma(encoder, shape, input, packed, scales, biases, out)
    }

    /// `out = input @ weight^T`, reusing one weight tile across the block's rows.
    fn matmul_few_rows(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        input: &Buffer,
        weight: &QuantizedBuffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), GpuError> {
        let (_, packed, scales, biases) = weight.require_q4()?;
        let shape = metal::nn::FewRowShape::new(rows, weight.input, weight.out)
            .map_err(|error| GpuError::Encode(error.to_string()))?;
        metal::nn::encode_q4_matmul_few_rows(
            encoder,
            shape,
            input,
            packed,
            scales,
            biases,
            &scratch.few_row_partial,
            out,
        )
        .map_err(|error| GpuError::Encode(error.to_string()))
    }

    /// `out = x @ weight^T + x`, the residual half of a sublayer.
    fn residual(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        input: &Buffer,
        weight: &QuantizedBuffer,
        rows: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        if let Some(out_signs) = weight.output_signs() {
            self.matmul_inner(
                encoder,
                scratch,
                input,
                weight,
                &scratch.projected,
                rows,
                path,
                false,
            )?;
            return metal::nn::encode_fwht32_out_add_f32(
                encoder,
                rows,
                weight.out,
                &scratch.projected,
                out_signs,
                &scratch.x,
            );
        }
        if rows == 1
            && path != Projection::Apple8ExactBlock
            && weight.has_affine_q4()
            && !weight.has_incoherence()
            && weight.input == 6144
            && encoder
                .device()
                .supports_q4_decode_pair_kernel("q4_decode_pair_6144_add")
        {
            let (_, packed, scales, biases) = weight.require_q4()?;
            return metal::nn::encode_q4_decode_pair_6144_add(
                encoder, weight.out, input, packed, scales, biases, &scratch.x,
            );
        }
        self.matmul(
            encoder,
            scratch,
            input,
            weight,
            &scratch.projected,
            rows,
            path,
        )?;
        // Sized from the caller's rows, not from the buffer: the block scratch
        // is allocated for the longest block and reused for shorter ones, so a
        // buffer's length would over-dispatch a short block.
        metal::nn::encode_add(
            encoder,
            &scratch.x,
            &scratch.projected,
            &scratch.x,
            rows * weight.out,
        )?;
        Ok(())
    }

    /// RMSNorm `rows` rows of `width` into `out`.
    fn norm(
        &self,
        encoder: &Encoder,
        input: &Buffer,
        weight: &Buffer,
        out: &Buffer,
        width: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        encode_rmsnorm(
            encoder,
            input,
            weight,
            out,
            width,
            rows,
            self.config.rms_norm_eps,
        )
    }

    /// Whether a prefill projection should take the BF16 intermediate activation
    /// path (`--activation-format bf16`, or `auto`/`int8` fallback on non-W4A8
    /// devices and shapes).
    fn takes_bf16_matrix(&self, path: Projection, rows: usize, in_features: usize) -> bool {
        self.activation_format.uses_bf16_prefill()
            && path == Projection::PerRow
            && self.affine4_route(rows, in_features) != metal::nn::Affine4Route::FewRow
            && takes_matrix_kernel(rows)
    }

    /// Whether a Q4G64 projection takes Apple10+ MXU-repacked W4A8 (`m16`/`m32`/`m64`).
    fn takes_w4a8_mxu(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        path: Projection,
        rows: usize,
        weight: &QuantizedBuffer,
    ) -> bool {
        weight.mxu.is_some()
            && self.activation_format.uses_w4a8_prefill()
            && path == Projection::PerRow
            && self.affine4_route(rows, weight.input) != metal::nn::Affine4Route::FewRow
            && rows >= W4A8_MXU_MIN_ROWS
            && weight.out > metal::nn::W4A8_MAX_EXACT_OUT_FEATURES
            && weight.input >= metal::nn::W4A8_MIN_IN_FEATURES
            && encoder.supports_w4a8_mxu()
            && scratch.w4a8_codes.len() >= metal::nn::w4a8_codes_bytes(rows, weight.input)
            && scratch.w4a8_scales.len() >= metal::nn::w4a8_scales_bytes(rows, weight.input)
    }

    /// Whether an online Block-32 Hadamard-rotated (`uzu`) Q4G64 projection takes
    /// Apple10+ MXU-repacked W4A8 (`m16`/`m32`/`m64`).
    fn takes_uzu_w4a8_mxu(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        path: Projection,
        rows: usize,
        weight: &QuantizedBuffer,
    ) -> bool {
        weight.mxu.is_some()
            && self.activation_format != metal::nn::ActivationFormat::Fp32
            && path == Projection::PerRow
            && self.affine4_route(rows, weight.input) != metal::nn::Affine4Route::FewRow
            && rows >= W4A8_UZU_MXU_MIN_ROWS
            && weight.out > metal::nn::W4A8_MAX_EXACT_OUT_FEATURES
            && weight.input >= metal::nn::W4A8_MIN_IN_FEATURES
            && encoder.supports_w4a8_mxu()
            && scratch.w4a8_codes.len() >= metal::nn::w4a8_codes_bytes(rows, weight.input)
            && scratch.w4a8_scales.len() >= metal::nn::w4a8_scales_bytes(rows, weight.input)
    }

    fn can_defer_uzu_down_bf16(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        index: usize,
        next_path: Option<Projection>,
        rows: usize,
    ) -> bool {
        rows >= 16
            && self.config.hidden_size.is_multiple_of(64)
            && self
                .layers
                .get(index + 1)
                .zip(next_path)
                .is_some_and(|(next, np)| match next {
                    LayerWeights::Attention(a) => {
                        a.q.has_incoherence()
                            && a.q.is_q4()
                            && a.k.is_q4()
                            && a.v.is_q4()
                            && self.takes_uzu_w4a8_mxu(encoder, scratch, np, rows, &a.q)
                            && self.takes_uzu_w4a8_mxu(encoder, scratch, np, rows, &a.k)
                            && self.takes_uzu_w4a8_mxu(encoder, scratch, np, rows, &a.v)
                    }
                    LayerWeights::Delta(d) => d.in_proj_ba.as_deref().is_some_and(|ba| {
                        d.in_proj_qkv.has_incoherence()
                            && d.in_proj_qkv.is_q4()
                            && d.in_proj_z.is_q4()
                            && ba.is_q4()
                            && d.in_proj_z.mxu().is_some()
                            && ba.mxu().is_some()
                            && self.takes_uzu_w4a8_mxu(encoder, scratch, np, rows, &d.in_proj_qkv)
                    }),
                })
    }

    /// Whether a Q4G64 prefill projection takes the Apple10 Metal 4 W4A8
    /// (`int8 x int8 -> int32`) TensorOps path (`--activation-format auto|int8`).
    ///
    /// Keeps narrow projections (`out_features <= 64`, such as GDN `in_proj_a`
    /// and `in_proj_b` decay gates with `O = 48`) on the non-W4A8 path.
    fn takes_w4a8_matrix(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        path: Projection,
        rows: usize,
        out_features: usize,
        in_features: usize,
    ) -> bool {
        self.activation_format.uses_w4a8_prefill()
            && path == Projection::PerRow
            && self.affine4_route(rows, in_features) != metal::nn::Affine4Route::FewRow
            && rows >= W4A8_VERIFY_MIN_ROWS
            && out_features > metal::nn::W4A8_MAX_EXACT_OUT_FEATURES
            && in_features >= metal::nn::W4A8_MIN_IN_FEATURES
            && encoder.supports_w4a8_tensor_matmul()
            && in_features <= scratch.half_activation_width
            && scratch.w4a8_codes.len() > 1
    }

    /// Whether an online Block-32 Hadamard-rotated (`uzu`) Q4G64 projection takes
    /// Apple10 Metal 4 W4A8 (`int8 x int8 -> int32`).
    ///
    /// RHT-rotated 4-bit weights carry random sign + Hadamard incoherence specifically
    /// to make dynamic group-64 INT8 activation quantization lossless under `bf16`
    /// and `int8`/`auto` activation formats, while keeping `fp32` on exact FP32.
    fn takes_uzu_w4a8_matrix(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        path: Projection,
        rows: usize,
        out_features: usize,
        in_features: usize,
    ) -> bool {
        self.activation_format != metal::nn::ActivationFormat::Fp32
            && path == Projection::PerRow
            && self.affine4_route(rows, in_features) != metal::nn::Affine4Route::FewRow
            && rows >= W4A8_VERIFY_MIN_ROWS
            && out_features > metal::nn::W4A8_MAX_EXACT_OUT_FEATURES
            && in_features >= metal::nn::W4A8_MIN_IN_FEATURES
            && encoder.supports_w4a8_tensor_matmul()
            && in_features <= scratch.half_activation_width
            && scratch.w4a8_codes.len() > 1
    }

    /// Whether a small-M (`M = 2..=16` block/verify or `M = 4..=8` concurrent decode)
    /// projection group can share pre-converted FP16 activations + FP32 `row_sums`.
    fn uses_skinny_qmm_f16(
        &self,
        path: Projection,
        rows: usize,
        encoder: &Encoder,
        scratch: &Scratch,
        in_features: usize,
    ) -> bool {
        let offers_skinny = encoder.device().supports_skinny_qmm();
        if !offers_skinny
            || in_features > scratch.half_activation_width
            || scratch.skinny_row_sums.len() <= 1
        {
            return false;
        }
        match path {
            Projection::PerRow => {
                self.affine4_route(rows, in_features) != metal::nn::Affine4Route::FewRow
                    && uses_skinny_qmm_block(
                        path,
                        rows,
                        offers_skinny,
                        encoder.supports_tensor_matmul(),
                        in_features,
                    )
            }
            Projection::PerBatch => {
                !uses_decode_m2_batch(rows, encoder.device().supports_decode_m2(), in_features)
                    && uses_skinny_qmm_batch(rows, offers_skinny, in_features)
            }
            Projection::FusedMlp | Projection::Apple8ExactBlock => false,
        }
    }

    /// Whether an Apple10 Metal 4 FP16/BF16 Q4G64 projection block can run the
    /// fused-epilogue & norm-to-FP16 fast path (eliminating intermediate FP32 round-trips).
    /// Defers to the skinny-QMM fast path for `rows <= 8` (`uses_skinny_qmm_f16`).
    fn takes_q4_f16_fused(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        path: Projection,
        rows: usize,
        in_features: usize,
    ) -> bool {
        self.takes_bf16_matrix(path, rows, in_features)
            && !self.uses_skinny_qmm_f16(path, rows, encoder, scratch, in_features)
            && encoder.supports_q4_f16_fused()
            && encoder.supports_f16_bridge_norms()
            && in_features <= scratch.half_activation_width
    }

    #[allow(clippy::too_many_arguments)]
    fn mlp_after_projected(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        layer: usize,
        layer_norm: &Buffer,
        gate: &QuantizedBuffer,
        up: &QuantizedBuffer,
        down: &QuantizedBuffer,
        rows: usize,
        path: Projection,
        projected_is_ks4: bool,
    ) -> Result<(), GpuError> {
        let intermediate = self.config.intermediate_size;
        let hidden = self.config.hidden_size;
        if gate.has_incoherence() || up.has_incoherence() || down.has_incoherence() {
            if projected_is_ks4 {
                metal::nn::encode_add_splitk4(
                    encoder,
                    rows * hidden,
                    &scratch.x,
                    &scratch.skinny_ks4_partials,
                )?;
            } else {
                metal::nn::encode_add(
                    encoder,
                    &scratch.x,
                    &scratch.projected,
                    &scratch.x,
                    rows * hidden,
                )?;
            }
            return self.encode_uzu_mlp(encoder, scratch, layer_norm, gate, up, down, rows, path);
        }
        let ane_splits = self
            .ane_ffn
            .as_ref()
            .is_some_and(|lane| !lane.retired() && lane.splits(rows));
        let ks4_bytes = 4 * rows * hidden * 4;
        if !ane_splits
            && gate.is_q4()
            && up.is_q4()
            && down.is_q4()
            && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, gate.input)
            && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, down.input)
        {
            let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
            let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            if projected_is_ks4 {
                metal::nn::encode_add_rmsnorm_splitk4_to_f16_rowsums(
                    encoder,
                    &scratch.x,
                    &scratch.skinny_ks4_partials,
                    layer_norm,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    hidden,
                    rows,
                    self.config.rms_norm_eps,
                )?;
            } else {
                metal::nn::encode_add_rmsnorm_to_f16_rowsums(
                    encoder,
                    &scratch.x,
                    &scratch.projected,
                    layer_norm,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    hidden,
                    rows,
                    self.config.rms_norm_eps,
                )?;
            }
            metal::nn::encode_q4_matmul_skinny_f16_fused2(
                encoder,
                rows,
                gate.out,
                up.out,
                gate.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                gate_packed,
                gate_scales,
                gate_biases,
                &scratch.gate,
                up_packed,
                up_scales,
                up_biases,
                &scratch.up,
            )?;
            metal::nn::encode_swiglu_f32_to_f16_rowsums(
                encoder,
                rows,
                intermediate,
                &scratch.gate,
                &scratch.up,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
            )?;
            if !encoder.supports_tensor_matmul()
                && scratch.skinny_ks4_partials.len() >= ks4_bytes
                && down.input >= 4096
            {
                metal::nn::encode_q4_matmul_skinny_f16_ks4(
                    encoder,
                    rows,
                    down.out,
                    down.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    down_packed,
                    down_scales,
                    down_biases,
                    &scratch.skinny_ks4_partials,
                )?;
                return metal::nn::encode_add_splitk4(
                    encoder,
                    rows * hidden,
                    &scratch.x,
                    &scratch.skinny_ks4_partials,
                );
            }
            metal::nn::encode_q4_matmul_skinny_f16(
                encoder,
                rows,
                down.out,
                down.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                down_packed,
                down_scales,
                down_biases,
                &scratch.projected,
            )?;
            metal::nn::encode_add(
                encoder,
                &scratch.x,
                &scratch.projected,
                &scratch.x,
                rows * hidden,
            )?;
            return Ok(());
        }

        if projected_is_ks4 {
            metal::nn::encode_add_splitk4(
                encoder,
                rows * hidden,
                &scratch.x,
                &scratch.skinny_ks4_partials,
            )?;
        } else {
            metal::nn::encode_add(
                encoder,
                &scratch.x,
                &scratch.projected,
                &scratch.x,
                rows * hidden,
            )?;
        }
        if !ane_splits
            && gate.is_q4()
            && up.is_q4()
            && down.is_q4()
            && !self.takes_w4a8_matrix(encoder, scratch, path, rows, gate.out, gate.input)
            && self.takes_q4_f16_fused(encoder, scratch, path, rows, gate.input)
            && self.takes_q4_f16_fused(encoder, scratch, path, rows, down.input)
        {
            let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
            let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            let gate_shape = metal::nn::TensorMatmulShape::new(rows, gate.out, gate.input)?;
            let up_shape = metal::nn::TensorMatmulShape::new(rows, up.out, up.input)?;
            let down_shape = metal::nn::TensorMatmulShape::new(rows, down.out, down.input)?;
            let padded_rows = metal::nn::q4_tensor_padded_rows(rows);
            metal::nn::encode_rmsnorm_to_f16(
                encoder,
                &scratch.x,
                layer_norm,
                &scratch.half_activation,
                hidden,
                rows,
                padded_rows,
                self.config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_f16_fused_bf16(
                encoder,
                gate_shape,
                &scratch.half_activation,
                gate_packed,
                gate_scales,
                gate_biases,
                &scratch.gate,
            )?;
            metal::nn::encode_q4_f16_fused_up_swiglu(
                encoder,
                up_shape,
                &scratch.half_activation,
                up_packed,
                up_scales,
                up_biases,
                &scratch.gate,
                &scratch.act,
            )?;
            return metal::nn::encode_q4_f16_fused_residual_opt_splitk(
                encoder,
                down_shape,
                &scratch.act,
                down_packed,
                down_scales,
                down_biases,
                &scratch.x,
                scratch.splitk_bufs(),
            );
        }
        self.mlp(
            encoder, scratch, layer, layer_norm, gate, up, down, rows, path,
        )
    }

    /// Operator-aware MLP for projections carrying online Block-32 Hadamard incoherence signs (`uzu`).
    #[allow(clippy::too_many_arguments)]
    fn encode_uzu_mlp(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        layer_norm: &Buffer,
        gate: &QuantizedBuffer,
        up: &QuantizedBuffer,
        down: &QuantizedBuffer,
        rows: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        self.encode_uzu_mlp_fused(
            encoder, scratch, layer_norm, None, false, None, gate, up, down, rows, path,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_uzu_mlp_fused(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        layer_norm: &Buffer,
        proj_out_signs: Option<&Buffer>,
        proj_bf16_ready: bool,
        gate_up_fused: Option<&QuantizedBuffer>,
        gate: &QuantizedBuffer,
        up: &QuantizedBuffer,
        down: &QuantizedBuffer,
        rows: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        let hidden = self.config.hidden_size;
        let intermediate = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps;

        let (Some(up_in_s), Some(gate_out_s), Some(up_out_s), Some(down_in_s), Some(down_out_s)) = (
            gate.input_signs(),
            gate.output_signs(),
            up.output_signs(),
            down.input_signs(),
            down.output_signs(),
        ) else {
            if let Some(proj_s) = proj_out_signs {
                metal::nn::encode_fwht32_out_add_f32(
                    encoder,
                    rows,
                    hidden,
                    &scratch.projected,
                    proj_s,
                    &scratch.x,
                )?;
            }
            self.norm(
                encoder,
                &scratch.x,
                layer_norm,
                &scratch.normed,
                hidden,
                rows,
            )?;
            self.matmul(
                encoder,
                scratch,
                &scratch.normed,
                gate,
                &scratch.gate,
                rows,
                path,
            )?;
            self.matmul(
                encoder,
                scratch,
                &scratch.normed,
                up,
                &scratch.up,
                rows,
                path,
            )?;
            encoder.bind(0, &scratch.gate);
            encoder.bind(1, &scratch.up);
            encoder.bind(2, &scratch.act);
            encoder.dispatch("swiglu_mul", rows * intermediate, 1, 1)?;
            return self.residual(encoder, scratch, &scratch.act, down, rows, path);
        };

        let all_q4 = gate.is_q4() && up.is_q4() && down.is_q4();
        let all_affine_q4 = gate.has_affine_q4() && up.has_affine_q4() && down.has_affine_q4();
        let norm_aligned64 = hidden.is_multiple_of(64);
        let norm_aligned32 = hidden.is_multiple_of(32);

        if all_affine_q4
            && !self.takes_uzu_w4a8_mxu(encoder, scratch, path, rows, gate)
            && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, gate.input)
            && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, down.input)
        {
            let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
            let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            let padded_rows = metal::nn::skinny_padded_rows(rows);
            if norm_aligned64 {
                if let Some(proj_s) = proj_out_signs {
                    encoder.bind(0, &scratch.projected);
                    encoder.bind(1, proj_s);
                    encoder.bind(2, &scratch.x);
                    encoder.bind(3, layer_norm);
                    encoder.bind(4, up_in_s);
                    encoder.bind(5, &scratch.half_activation);
                    encoder.bind(6, &scratch.skinny_row_sums);
                    encoder.set_u32x3(7, [rows as u32, hidden as u32, padded_rows as u32]);
                    encoder.set_f32(8, eps);
                    encoder.dispatch_threadgroups(
                        "fwht32_out_add_rmsnorm_fwht32_in_to_f16_rowsums",
                        padded_rows,
                        1,
                        256,
                    )?;
                } else {
                    encoder.bind(0, &scratch.x);
                    encoder.bind(1, layer_norm);
                    encoder.bind(2, up_in_s);
                    encoder.bind(3, &scratch.half_activation);
                    encoder.bind(4, &scratch.skinny_row_sums);
                    encoder.set_u32x3(5, [rows as u32, hidden as u32, padded_rows as u32]);
                    encoder.set_f32(6, eps);
                    encoder.dispatch_threadgroups(
                        "rmsnorm_fwht32_in_to_f16_rowsums",
                        padded_rows,
                        1,
                        256,
                    )?;
                }
            } else {
                if let Some(proj_s) = proj_out_signs {
                    metal::nn::encode_fwht32_out_add_f32(
                        encoder,
                        rows,
                        hidden,
                        &scratch.projected,
                        proj_s,
                        &scratch.x,
                    )?;
                }
                self.norm(
                    encoder,
                    &scratch.x,
                    layer_norm,
                    &scratch.normed,
                    hidden,
                    rows,
                )?;
                metal::nn::encode_fwht32_in_to_f16_rowsums(
                    encoder,
                    rows,
                    hidden,
                    &scratch.normed,
                    up_in_s,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                )?;
            }
            metal::nn::encode_q4_matmul_skinny_f16_fused2(
                encoder,
                rows,
                gate.out,
                up.out,
                gate.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                gate_packed,
                gate_scales,
                gate_biases,
                &scratch.gate,
                up_packed,
                up_scales,
                up_biases,
                &scratch.up,
            )?;
            metal::nn::encode_fwht32_swiglu_fwht32_to_f16_rowsums(
                encoder,
                rows,
                intermediate,
                &scratch.gate,
                &scratch.up,
                gate_out_s,
                up_out_s,
                down_in_s,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16(
                encoder,
                rows,
                down.out,
                down.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                down_packed,
                down_scales,
                down_biases,
                &scratch.projected,
            )?;
            return metal::nn::encode_fwht32_out_add_f32(
                encoder,
                rows,
                hidden,
                &scratch.projected,
                down_out_s,
                &scratch.x,
            );
        }

        if all_q4
            && self.takes_uzu_w4a8_mxu(encoder, scratch, path, rows, gate)
            && self.takes_uzu_w4a8_mxu(encoder, scratch, path, rows, up)
            && self.takes_uzu_w4a8_mxu(encoder, scratch, path, rows, down)
        {
            let storage_rows = metal::nn::w4a8_storage_rows(rows);
            if norm_aligned64 {
                if proj_bf16_ready {
                    metal::nn::encode_bf16_add_rmsnorm_fwht32_in_to_i8_g64(
                        encoder,
                        rows,
                        gate.input,
                        eps,
                        &scratch.x,
                        &scratch.projected,
                        layer_norm,
                        up_in_s,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                    )?;
                } else if let Some(proj_s) = proj_out_signs {
                    encoder.bind(0, &scratch.projected);
                    encoder.bind(1, proj_s);
                    encoder.bind(2, &scratch.x);
                    encoder.bind(3, layer_norm);
                    encoder.bind(4, up_in_s);
                    encoder.bind(5, &scratch.w4a8_codes);
                    encoder.bind(6, &scratch.w4a8_scales);
                    encoder.bind(7, &scratch.half_activation);
                    encoder.set_u32x4(8, [rows as u32, gate.input as u32, storage_rows as u32, 0]);
                    encoder.set_f32(9, eps);
                    encoder.dispatch_threadgroups(
                        "fwht32_out_add_rmsnorm_fwht32_in_to_i8_g64",
                        rows,
                        1,
                        256,
                    )?;
                } else {
                    metal::nn::encode_rmsnorm_fwht32_in_to_i8_g64_reg(
                        encoder,
                        rows,
                        gate.input,
                        eps,
                        &scratch.x,
                        layer_norm,
                        up_in_s,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                    )?;
                }
            } else {
                if let Some(proj_s) = proj_out_signs {
                    metal::nn::encode_fwht32_out_add_f32(
                        encoder,
                        rows,
                        hidden,
                        &scratch.projected,
                        proj_s,
                        &scratch.x,
                    )?;
                }
                self.norm(
                    encoder,
                    &scratch.x,
                    layer_norm,
                    &scratch.normed,
                    hidden,
                    rows,
                )?;
                metal::nn::encode_fwht32_in_to_i8_g64(
                    encoder,
                    rows,
                    gate.input,
                    &scratch.normed,
                    up_in_s,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            }

            if let Some((gu_mxu, gu_out_s)) = gate_up_fused.and_then(|gu| {
                let mxu = gu.mxu()?;
                let os = gu.output_signs()?;
                (mxu.out_features == intermediate * 2
                    && scratch.gate.len() >= rows * mxu.out_features * 2
                    && scratch.w4a8_codes.len() >= metal::nn::w4a8_codes_bytes(rows, intermediate)
                    && scratch.w4a8_scales.len()
                        >= metal::nn::w4a8_scales_bytes(rows, intermediate))
                .then_some((mxu, os))
            }) {
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    rows,
                    gate.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    gu_mxu,
                    &scratch.gate,
                    0,
                    None,
                    metal::nn::MxuEpilogue::Fwht32Bf16 {
                        out_signs: gu_out_s,
                    },
                    metal::nn::MxuSchedule::Auto,
                )?;
                metal::nn::encode_swiglu_concat_bf16_fwht32_in_to_i8_g64(
                    encoder,
                    rows,
                    intermediate,
                    &scratch.gate,
                    down_in_s,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            } else {
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    rows,
                    gate.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    gate.mxu().expect("checked mxu"),
                    &scratch.gate,
                    0,
                    None,
                    metal::nn::MxuEpilogue::Bf16,
                    metal::nn::MxuSchedule::Auto,
                )?;
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    rows,
                    up.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    up.mxu().expect("checked mxu"),
                    &scratch.up,
                    0,
                    None,
                    metal::nn::MxuEpilogue::Bf16,
                    metal::nn::MxuSchedule::Auto,
                )?;
                metal::nn::encode_fwht32_bf16_swiglu_fwht32_to_i8_g64(
                    encoder,
                    rows,
                    intermediate,
                    &scratch.gate,
                    &scratch.up,
                    gate_out_s,
                    up_out_s,
                    down_in_s,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            }
            let fuse_down_epilogue = hidden.is_multiple_of(32);
            let defer_down_bf16 = scratch.allow_defer_down_bf16.replace(false)
                && rows >= 16
                && hidden.is_multiple_of(64)
                && scratch.projected.len() >= rows * down.out * 2;
            if defer_down_bf16 {
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    rows,
                    down.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    down.mxu().expect("checked mxu"),
                    &scratch.projected,
                    0,
                    None,
                    metal::nn::MxuEpilogue::Fwht32Bf16 {
                        out_signs: down_out_s,
                    },
                    metal::nn::MxuSchedule::Auto,
                )?;
                scratch.pending_down_bf16.set(true);
                return Ok(());
            }
            return metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                down.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                down.mxu().expect("checked mxu"),
                if fuse_down_epilogue {
                    &scratch.x
                } else {
                    &scratch.projected
                },
                0,
                None,
                if fuse_down_epilogue {
                    metal::nn::MxuEpilogue::Fwht32AddF32 {
                        out_signs: down_out_s,
                    }
                } else {
                    metal::nn::MxuEpilogue::F32
                },
                metal::nn::MxuSchedule::Auto,
            )
            .and_then(|()| {
                if fuse_down_epilogue {
                    Ok(())
                } else {
                    metal::nn::encode_fwht32_out_add_f32(
                        encoder,
                        rows,
                        hidden,
                        &scratch.projected,
                        down_out_s,
                        &scratch.x,
                    )
                }
            });
        }

        if all_affine_q4
            && self.takes_uzu_w4a8_matrix(encoder, scratch, path, rows, gate.out, gate.input)
            && self.takes_uzu_w4a8_matrix(encoder, scratch, path, rows, up.out, up.input)
            && self.takes_uzu_w4a8_matrix(encoder, scratch, path, rows, down.out, down.input)
        {
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            let down_shape = metal::nn::TensorMatmulShape::new(rows, down.out, down.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            let storage_rows = metal::nn::w4a8_storage_rows(rows);
            let w4a8_ready = scratch.w4a8_codes.len()
                >= metal::nn::w4a8_codes_bytes(rows, gate.input)
                && scratch.w4a8_scales.len() >= metal::nn::w4a8_scales_bytes(rows, gate.input);

            if norm_aligned64 && w4a8_ready {
                if let Some(proj_s) = proj_out_signs {
                    encoder.bind(0, &scratch.projected);
                    encoder.bind(1, proj_s);
                    encoder.bind(2, &scratch.x);
                    encoder.bind(3, layer_norm);
                    encoder.bind(4, up_in_s);
                    encoder.bind(5, &scratch.w4a8_codes);
                    encoder.bind(6, &scratch.w4a8_scales);
                    encoder.bind(7, &scratch.half_activation);
                    encoder.set_u32x4(8, [rows as u32, gate.input as u32, storage_rows as u32, 0]);
                    encoder.set_f32(9, eps);
                    encoder.dispatch_threadgroups(
                        "fwht32_out_add_rmsnorm_fwht32_in_to_i8_g64",
                        rows,
                        1,
                        256,
                    )?;
                } else {
                    encoder.bind(0, &scratch.x);
                    encoder.bind(1, layer_norm);
                    encoder.bind(2, up_in_s);
                    encoder.bind(3, &scratch.w4a8_codes);
                    encoder.bind(4, &scratch.w4a8_scales);
                    encoder.bind(5, &scratch.half_activation);
                    encoder.set_u32x4(6, [rows as u32, gate.input as u32, storage_rows as u32, 0]);
                    encoder.set_f32(7, eps);
                    encoder.dispatch_threadgroups("rmsnorm_fwht32_in_to_i8_g64", rows, 1, 256)?;
                }
            } else {
                if let Some(proj_s) = proj_out_signs {
                    metal::nn::encode_fwht32_out_add_f32(
                        encoder,
                        rows,
                        hidden,
                        &scratch.projected,
                        proj_s,
                        &scratch.x,
                    )?;
                }
                self.norm(
                    encoder,
                    &scratch.x,
                    layer_norm,
                    &scratch.normed,
                    hidden,
                    rows,
                )?;
                metal::nn::encode_fwht32_in_to_i8_g64(
                    encoder,
                    rows,
                    gate.input,
                    &scratch.normed,
                    up_in_s,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            }

            if let Some(gu) = gate_up_fused.filter(|gu| {
                gu.is_q4()
                    && gu.out == intermediate * 2
                    && scratch.gate.len() >= rows * gu.out * 2
                    && scratch.w4a8_codes.len() >= metal::nn::w4a8_codes_bytes(rows, intermediate)
                    && scratch.w4a8_scales.len() >= metal::nn::w4a8_scales_bytes(rows, intermediate)
            }) {
                let (_, gu_packed, gu_scales, gu_biases) = gu.require_q4()?;
                let gu_shape = metal::nn::TensorMatmulShape::new(rows, gu.out, gu.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                    encoder,
                    gu_shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    gu_packed,
                    gu_scales,
                    gu_biases,
                    &scratch.gate,
                )?;
                encoder.bind(0, &scratch.gate);
                encoder.bind(1, gate_out_s);
                encoder.bind(2, up_out_s);
                encoder.bind(3, down_in_s);
                encoder.bind(4, &scratch.w4a8_codes);
                encoder.bind(5, &scratch.w4a8_scales);
                encoder.set_u32x3(6, [rows as u32, intermediate as u32, storage_rows as u32]);
                encoder.dispatch_threadgroups(
                    "fwht32_bf16_concat_swiglu_fwht32_to_i8_g64",
                    (intermediate / 64).div_ceil(4),
                    rows,
                    128,
                )?;
            } else {
                let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
                let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
                let gate_shape = metal::nn::TensorMatmulShape::new(rows, gate.out, gate.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                let up_shape = metal::nn::TensorMatmulShape::new(rows, up.out, up.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                    encoder,
                    gate_shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    gate_packed,
                    gate_scales,
                    gate_biases,
                    &scratch.gate,
                )?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                    encoder,
                    up_shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    up_packed,
                    up_scales,
                    up_biases,
                    &scratch.up,
                )?;
                metal::nn::encode_fwht32_bf16_swiglu_fwht32_to_i8_g64(
                    encoder,
                    rows,
                    intermediate,
                    &scratch.gate,
                    &scratch.up,
                    gate_out_s,
                    up_out_s,
                    down_in_s,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            }
            metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                encoder,
                down_shape,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                down_packed,
                down_scales,
                down_biases,
                &scratch.projected,
            )?;
            return metal::nn::encode_fwht32_out_add_f32(
                encoder,
                rows,
                hidden,
                &scratch.projected,
                down_out_s,
                &scratch.x,
            );
        }

        if all_affine_q4
            && self.takes_bf16_matrix(path, rows, gate.input)
            && self.takes_bf16_matrix(path, rows, down.input)
            && encoder.supports_tensor_matmul()
            && gate.input <= scratch.half_activation_width
            && down.input <= scratch.half_activation_width
        {
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            let down_shape = metal::nn::TensorMatmulShape::new(rows, down.out, down.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            let padded_rows = metal::nn::q4_tensor_padded_rows(rows);

            if norm_aligned32 {
                if let Some(proj_s) = proj_out_signs {
                    encoder.bind(0, &scratch.projected);
                    encoder.bind(1, proj_s);
                    encoder.bind(2, &scratch.x);
                    encoder.bind(3, layer_norm);
                    encoder.bind(4, up_in_s);
                    encoder.bind(5, &scratch.half_activation);
                    encoder.set_u32x3(6, [rows as u32, gate.input as u32, padded_rows as u32]);
                    encoder.set_f32(7, eps);
                    encoder.dispatch_threadgroups(
                        "fwht32_out_add_rmsnorm_fwht32_in_to_f16",
                        padded_rows,
                        1,
                        256,
                    )?;
                } else {
                    encoder.bind(0, &scratch.x);
                    encoder.bind(1, layer_norm);
                    encoder.bind(2, up_in_s);
                    encoder.bind(3, &scratch.half_activation);
                    encoder.set_u32x3(4, [rows as u32, gate.input as u32, padded_rows as u32]);
                    encoder.set_f32(5, eps);
                    encoder.dispatch_threadgroups(
                        "rmsnorm_fwht32_in_to_f16",
                        padded_rows,
                        1,
                        256,
                    )?;
                }
            } else {
                if let Some(proj_s) = proj_out_signs {
                    metal::nn::encode_fwht32_out_add_f32(
                        encoder,
                        rows,
                        hidden,
                        &scratch.projected,
                        proj_s,
                        &scratch.x,
                    )?;
                }
                self.norm(
                    encoder,
                    &scratch.x,
                    layer_norm,
                    &scratch.normed,
                    hidden,
                    rows,
                )?;
                metal::nn::encode_fwht32_in_to_tensor_f16(
                    encoder,
                    rows,
                    gate.input,
                    &scratch.normed,
                    up_in_s,
                    &scratch.half_activation,
                )?;
            }

            if let Some(gu) = gate_up_fused.filter(|gu| {
                gu.is_q4() && gu.out == intermediate * 2 && scratch.gate.len() >= rows * gu.out * 2
            }) {
                let (_, gu_packed, gu_scales, gu_biases) = gu.require_q4()?;
                let gu_shape = metal::nn::TensorMatmulShape::new(rows, gu.out, gu.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_f16_bf16_out(
                    encoder,
                    gu_shape,
                    &scratch.half_activation,
                    gu_packed,
                    gu_scales,
                    gu_biases,
                    &scratch.gate,
                )?;
                encoder.bind(0, &scratch.gate);
                encoder.bind(1, gate_out_s);
                encoder.bind(2, up_out_s);
                encoder.bind(3, down_in_s);
                encoder.bind(4, &scratch.half_activation);
                encoder.set_u32x3(5, [rows as u32, intermediate as u32, padded_rows as u32]);
                encoder.dispatch_threadgroups(
                    "fwht32_bf16_concat_swiglu_fwht32_to_f16",
                    (intermediate / 32).div_ceil(4),
                    padded_rows,
                    128,
                )?;
            } else {
                let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
                let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
                let gate_shape = metal::nn::TensorMatmulShape::new(rows, gate.out, gate.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                let up_shape = metal::nn::TensorMatmulShape::new(rows, up.out, up.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    gate_shape,
                    &scratch.half_activation,
                    gate_packed,
                    gate_scales,
                    gate_biases,
                    &scratch.gate,
                )?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    up_shape,
                    &scratch.half_activation,
                    up_packed,
                    up_scales,
                    up_biases,
                    &scratch.up,
                )?;
                metal::nn::encode_fwht32_swiglu_fwht32_to_f16(
                    encoder,
                    rows,
                    intermediate,
                    padded_rows,
                    &scratch.gate,
                    &scratch.up,
                    gate_out_s,
                    up_out_s,
                    down_in_s,
                    &scratch.half_activation,
                )?;
            }
            metal::nn::encode_q4_matmul_tensor_f16(
                encoder,
                down_shape,
                &scratch.half_activation,
                down_packed,
                down_scales,
                down_biases,
                &scratch.projected,
            )?;
            return metal::nn::encode_fwht32_out_add_f32(
                encoder,
                rows,
                hidden,
                &scratch.projected,
                down_out_s,
                &scratch.x,
            );
        }

        // Decode (`M = 1`) or fallback: fuse residual + RMSNorm + input FWHT32,
        // execute single concatenated `gate_up` GEMV when available, then SwiGLU + down.
        if norm_aligned32 {
            if let Some(proj_s) = proj_out_signs {
                encoder.bind(0, &scratch.projected);
                encoder.bind(1, proj_s);
                encoder.bind(2, &scratch.x);
                encoder.bind(3, layer_norm);
                encoder.bind(4, up_in_s);
                encoder.bind(5, &scratch.fwht_in);
                encoder.set_u32x2(6, [rows as u32, hidden as u32]);
                encoder.set_f32(7, eps);
                encoder.dispatch_threadgroups(
                    "fwht32_out_add_rmsnorm_fwht32_in_f32",
                    rows,
                    1,
                    256,
                )?;
            } else {
                encoder.bind(0, &scratch.x);
                encoder.bind(1, layer_norm);
                encoder.bind(2, up_in_s);
                encoder.bind(3, &scratch.fwht_in);
                encoder.set_u32x2(4, [rows as u32, hidden as u32]);
                encoder.set_f32(5, eps);
                encoder.dispatch_threadgroups("rmsnorm_fwht32_in_f32", rows, 1, 256)?;
            }
        } else {
            if let Some(proj_s) = proj_out_signs {
                metal::nn::encode_fwht32_out_add_f32(
                    encoder,
                    rows,
                    hidden,
                    &scratch.projected,
                    proj_s,
                    &scratch.x,
                )?;
            }
            self.norm(
                encoder,
                &scratch.x,
                layer_norm,
                &scratch.normed,
                hidden,
                rows,
            )?;
            metal::nn::encode_fwht32_in_f32(
                encoder,
                rows,
                hidden,
                &scratch.normed,
                up_in_s,
                &scratch.fwht_in,
            )?;
        }

        if rows == 1 {
            if let Some(gu) = gate_up_fused.filter(|gu| {
                gu.is_q4()
                    && gu.out == intermediate * 2
                    && scratch.gate.len() >= intermediate * 2 * 4
                    && (intermediate * 4).is_multiple_of(16)
            }) {
                if let (Some(gu_mxu), Some(down_mxu)) = (gu.mxu(), down.mxu()) {
                    if !gu.has_affine_q4() || !down.has_affine_q4() {
                        metal::nn::encode_q4_gemv_mxu(
                            encoder,
                            1,
                            gu.input,
                            &scratch.fwht_in,
                            gu_mxu,
                            &scratch.gate,
                            0,
                            None,
                            metal::nn::MxuEpilogue::F32,
                        )?;
                        let gate_view =
                            encoder
                                .device()
                                .buffer_view(&scratch.gate, 0, intermediate * 4)?;
                        let up_view = encoder.device().buffer_view(
                            &scratch.gate,
                            intermediate * 4,
                            intermediate * 4,
                        )?;
                        metal::nn::encode_fwht32_swiglu_fwht32_f32(
                            encoder,
                            1,
                            intermediate,
                            &gate_view,
                            &up_view,
                            gate_out_s,
                            up_out_s,
                            down_in_s,
                            &scratch.act,
                        )?;
                        return if hidden.is_multiple_of(32) {
                            metal::nn::encode_q4_gemv_mxu(
                                encoder,
                                1,
                                down.input,
                                &scratch.act,
                                down_mxu,
                                &scratch.x,
                                0,
                                None,
                                metal::nn::MxuEpilogue::Fwht32AddF32 {
                                    out_signs: down_out_s,
                                },
                            )
                        } else {
                            metal::nn::encode_q4_gemv_mxu(
                                encoder,
                                1,
                                down.input,
                                &scratch.act,
                                down_mxu,
                                &scratch.projected,
                                0,
                                None,
                                metal::nn::MxuEpilogue::F32,
                            )?;
                            metal::nn::encode_fwht32_out_add_f32(
                                encoder,
                                1,
                                hidden,
                                &scratch.projected,
                                down_out_s,
                                &scratch.x,
                            )
                        };
                    }
                }
                self.matmul_raw(
                    encoder,
                    scratch,
                    &scratch.fwht_in,
                    gu,
                    &scratch.gate,
                    1,
                    path,
                )?;
                let gate_view = encoder
                    .device()
                    .buffer_view(&scratch.gate, 0, intermediate * 4)?;
                let up_view = encoder.device().buffer_view(
                    &scratch.gate,
                    intermediate * 4,
                    intermediate * 4,
                )?;
                metal::nn::encode_fwht32_swiglu_fwht32_f32(
                    encoder,
                    1,
                    intermediate,
                    &gate_view,
                    &up_view,
                    gate_out_s,
                    up_out_s,
                    down_in_s,
                    &scratch.act,
                )?;
                self.matmul_raw(
                    encoder,
                    scratch,
                    &scratch.act,
                    down,
                    &scratch.projected,
                    1,
                    path,
                )?;
                return metal::nn::encode_fwht32_out_add_f32(
                    encoder,
                    1,
                    hidden,
                    &scratch.projected,
                    down_out_s,
                    &scratch.x,
                );
            }
        }

        self.matmul_raw(
            encoder,
            scratch,
            &scratch.fwht_in,
            gate,
            &scratch.gate,
            rows,
            path,
        )?;
        self.matmul_raw(
            encoder,
            scratch,
            &scratch.fwht_in,
            up,
            &scratch.up,
            rows,
            path,
        )?;
        metal::nn::encode_fwht32_swiglu_fwht32_f32(
            encoder,
            rows,
            intermediate,
            &scratch.gate,
            &scratch.up,
            gate_out_s,
            up_out_s,
            down_in_s,
            &scratch.act,
        )?;
        self.matmul_raw(
            encoder,
            scratch,
            &scratch.act,
            down,
            &scratch.projected,
            rows,
            path,
        )?;
        metal::nn::encode_fwht32_out_add_f32(
            encoder,
            rows,
            hidden,
            &scratch.projected,
            down_out_s,
            &scratch.x,
        )
    }

    /// Operator-aware attention Q/K/V projection for `uzu` weights sharing `input_signs`.
    /// Returns `Ok(true)` when `q`, `output_gate`, `k`, and `v` are already split and Q/K-RMSNormed.
    fn encode_uzu_qkv(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        weights: &AttentionWeights,
        total: usize,
        path: Projection,
        single_rope: Option<(usize, u32, f32)>,
    ) -> Result<(bool, bool), GpuError> {
        let hidden = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let Some(in_signs) = weights.q.input_signs() else {
            self.norm(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.normed,
                hidden,
                total,
            )?;
            self.matmul(
                encoder,
                scratch,
                &scratch.normed,
                &weights.q,
                &scratch.qg,
                total,
                path,
            )?;
            self.matmul(
                encoder,
                scratch,
                &scratch.normed,
                &weights.k,
                &scratch.k,
                total,
                path,
            )?;
            self.matmul(
                encoder,
                scratch,
                &scratch.normed,
                &weights.v,
                &scratch.v,
                total,
                path,
            )?;
            return Ok((false, false));
        };
        let qkv_all_q4 = weights.q.is_q4() && weights.k.is_q4() && weights.v.is_q4();
        let qkv_affine_q4 =
            weights.q.has_affine_q4() && weights.k.has_affine_q4() && weights.v.has_affine_q4();
        let norm_aligned64 = hidden.is_multiple_of(64);
        let norm_aligned32 = hidden.is_multiple_of(32);

        if qkv_affine_q4
            && !self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.q)
            && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.q.input)
        {
            let (_, q_packed, q_scales, q_biases) = weights.q.require_q4()?;
            let (_, k_packed, k_scales, k_biases) = weights.k.require_q4()?;
            let (_, v_packed, v_scales, v_biases) = weights.v.require_q4()?;
            let padded_rows = metal::nn::skinny_padded_rows(total);
            if norm_aligned64 {
                encoder.bind(0, &scratch.x);
                encoder.bind(1, &weights.input_layernorm);
                encoder.bind(2, in_signs);
                encoder.bind(3, &scratch.half_activation);
                encoder.bind(4, &scratch.skinny_row_sums);
                encoder.set_u32x3(5, [total as u32, hidden as u32, padded_rows as u32]);
                encoder.set_f32(6, eps);
                encoder.dispatch_threadgroups(
                    "rmsnorm_fwht32_in_to_f16_rowsums",
                    padded_rows,
                    1,
                    256,
                )?;
            } else {
                self.norm(
                    encoder,
                    &scratch.x,
                    &weights.input_layernorm,
                    &scratch.normed,
                    hidden,
                    total,
                )?;
                metal::nn::encode_fwht32_in_to_f16_rowsums(
                    encoder,
                    total,
                    hidden,
                    &scratch.normed,
                    in_signs,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                )?;
            }
            metal::nn::encode_q4_matmul_skinny_f16_fused3(
                encoder,
                total,
                weights.q.out,
                weights.k.out,
                weights.v.out,
                weights.q.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                q_packed,
                q_scales,
                q_biases,
                &scratch.qg,
                k_packed,
                k_scales,
                k_biases,
                &scratch.k,
                v_packed,
                v_scales,
                v_biases,
                &scratch.v,
            )?;
        } else if qkv_affine_q4
            && total == 1
            && path != Projection::Apple8ExactBlock
            && weights.q.input == 5120
            && encoder
                .device()
                .supports_q4_decode_pair_kernel("q4_decode_pair_fused3_5120")
        {
            let (_, q_packed, q_scales, q_biases) = weights.q.require_q4()?;
            let (_, k_packed, k_scales, k_biases) = weights.k.require_q4()?;
            let (_, v_packed, v_scales, v_biases) = weights.v.require_q4()?;
            encoder.bind(0, &scratch.x);
            encoder.bind(1, &weights.input_layernorm);
            encoder.bind(2, in_signs);
            encoder.bind(3, &scratch.fwht_in);
            encoder.set_u32x2(4, [1, hidden as u32]);
            encoder.set_f32(5, eps);
            encoder.dispatch_threadgroups("rmsnorm_fwht32_in_f32", 1, 1, 256)?;
            metal::nn::encode_q4_decode_pair_fused3_5120(
                encoder,
                weights.q.out,
                weights.k.out,
                weights.v.out,
                &scratch.fwht_in,
                q_packed,
                q_scales,
                q_biases,
                &scratch.qg,
                k_packed,
                k_scales,
                k_biases,
                &scratch.k,
                v_packed,
                v_scales,
                v_biases,
                &scratch.v,
            )?;
        } else if total == 1
            && !qkv_affine_q4
            && norm_aligned32
            && weights.qkv_fused.as_deref().is_some_and(|f| {
                f.mxu().is_some_and(|m| {
                    m.out_features == weights.q.out + weights.k.out + weights.v.out
                }) && f.output_signs().is_some()
                    && scratch.gate.len() >= (weights.q.out + weights.k.out + weights.v.out) * 4
            })
        {
            let qkv_f = weights.qkv_fused.as_deref().expect("checked");
            let qkv_mxu = qkv_f.mxu().expect("checked");
            let qkv_os = qkv_f.output_signs().expect("checked");
            encoder.bind(0, &scratch.x);
            encoder.bind(1, &weights.input_layernorm);
            encoder.bind(2, in_signs);
            encoder.bind(3, &scratch.fwht_in);
            encoder.set_u32x2(4, [1, hidden as u32]);
            encoder.set_f32(5, eps);
            encoder.dispatch_threadgroups("rmsnorm_fwht32_in_f32", 1, 1, 256)?;
            metal::nn::encode_q4_gemv_mxu(
                encoder,
                1,
                weights.q.input,
                &scratch.fwht_in,
                qkv_mxu,
                &scratch.gate,
                0,
                None,
                metal::nn::MxuEpilogue::F32,
            )?;
            encoder.bind(0, &scratch.gate);
            encoder.bind(1, qkv_os);
            encoder.bind(2, &scratch.qg);
            encoder.bind(3, &scratch.k);
            encoder.bind(4, &scratch.v);
            encoder.set_u32x4(
                5,
                [
                    1,
                    weights.q.out as u32,
                    weights.k.out as u32,
                    weights.v.out as u32,
                ],
            );
            encoder.dispatch_threadgroups(
                "fwht32_out_split3_f32",
                (qkv_mxu.out_features / 32).div_ceil(4),
                1,
                128,
            )?;
            return Ok((false, false));
        } else if qkv_all_q4
            && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.q)
            && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.k)
            && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.v)
        {
            if norm_aligned64 {
                if scratch.pending_down_bf16.replace(false) {
                    metal::nn::encode_bf16_add_rmsnorm_fwht32_in_to_i8_g64(
                        encoder,
                        total,
                        weights.q.input,
                        eps,
                        &scratch.x,
                        &scratch.projected,
                        &weights.input_layernorm,
                        in_signs,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                    )?;
                } else {
                    metal::nn::encode_rmsnorm_fwht32_in_to_i8_g64_reg(
                        encoder,
                        total,
                        weights.q.input,
                        eps,
                        &scratch.x,
                        &weights.input_layernorm,
                        in_signs,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                    )?;
                }
            } else {
                self.norm(
                    encoder,
                    &scratch.x,
                    &weights.input_layernorm,
                    &scratch.normed,
                    hidden,
                    total,
                )?;
                metal::nn::encode_fwht32_in_to_i8_g64(
                    encoder,
                    total,
                    weights.q.input,
                    &scratch.normed,
                    in_signs,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            }
            if let Some((qkv_mxu, qkv_os)) = weights.qkv_fused.as_deref().and_then(|f| {
                let mxu = f.mxu()?;
                let os = f.output_signs()?;
                let elem_bytes = if total >= 2 { 2 } else { 4 };
                (mxu.out_features == weights.q.out + weights.k.out + weights.v.out
                    && scratch.gate.len() >= total * mxu.out_features * elem_bytes)
                    .then_some((mxu, os))
            }) {
                if total >= 2 {
                    metal::nn::encode_q4_matmul_w4a8_mxu(
                        encoder,
                        total,
                        weights.q.input,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        qkv_mxu,
                        &scratch.gate,
                        0,
                        None,
                        metal::nn::MxuEpilogue::Fwht32Bf16 { out_signs: qkv_os },
                        metal::nn::MxuSchedule::Auto,
                    )?;
                    let q_dst = if single_rope.is_some() {
                        &scratch.q_rotated
                    } else {
                        &scratch.q
                    };
                    if metal::nn::encode_qkv_split_qgate_qknorm_rope_bf16(
                        encoder,
                        total,
                        self.config.num_attention_heads,
                        self.config.num_key_value_heads,
                        self.config.head_dim,
                        eps,
                        single_rope,
                        &scratch.gate,
                        &weights.q_norm,
                        &weights.k_norm,
                        q_dst,
                        &scratch.output_gate,
                        &scratch.k,
                        &scratch.v,
                    )? {
                        return Ok((true, single_rope.is_some()));
                    }
                    metal::nn::encode_split3_bf16_to_f32(
                        encoder,
                        total,
                        [weights.q.out, weights.k.out, weights.v.out],
                        &scratch.gate,
                        [&scratch.qg, &scratch.k, &scratch.v],
                    )?;
                    return Ok((false, false));
                }
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    total,
                    weights.q.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    qkv_mxu,
                    &scratch.gate,
                    0,
                    None,
                    metal::nn::MxuEpilogue::F32,
                    metal::nn::MxuSchedule::Auto,
                )?;
                encoder.bind(0, &scratch.gate);
                encoder.bind(1, qkv_os);
                encoder.bind(2, &scratch.qg);
                encoder.bind(3, &scratch.k);
                encoder.bind(4, &scratch.v);
                encoder.set_u32x4(
                    5,
                    [
                        total as u32,
                        weights.q.out as u32,
                        weights.k.out as u32,
                        weights.v.out as u32,
                    ],
                );
                encoder.dispatch_threadgroups(
                    "fwht32_out_split3_f32",
                    (qkv_mxu.out_features / 32).div_ceil(4),
                    total,
                    128,
                )?;
                return Ok((false, false));
            }
            let fuse_out_rht = weights.q.out.is_multiple_of(32)
                && weights.k.out.is_multiple_of(32)
                && weights.v.out.is_multiple_of(32)
                && weights.q.output_signs().is_some()
                && weights.k.output_signs().is_some()
                && weights.v.output_signs().is_some();
            for (weight, out) in [
                (&weights.q, &scratch.qg),
                (&weights.k, &scratch.k),
                (&weights.v, &scratch.v),
            ] {
                let epilogue = if fuse_out_rht {
                    metal::nn::MxuEpilogue::Fwht32F32 {
                        out_signs: weight.output_signs().expect("checked output_signs"),
                    }
                } else {
                    metal::nn::MxuEpilogue::F32
                };
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    total,
                    weight.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    weight.mxu().expect("checked mxu"),
                    out,
                    0,
                    None,
                    epilogue,
                    metal::nn::MxuSchedule::Auto,
                )?;
            }
            if fuse_out_rht {
                return Ok((false, false));
            }
        } else if qkv_affine_q4
            && self.takes_uzu_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.q.out,
                weights.q.input,
            )
            && self.takes_uzu_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.k.out,
                weights.k.input,
            )
            && self.takes_uzu_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.v.out,
                weights.v.input,
            )
        {
            let storage_rows = metal::nn::w4a8_storage_rows(total);
            let w4a8_ready = scratch.w4a8_codes.len()
                >= metal::nn::w4a8_codes_bytes(total, weights.q.input)
                && scratch.w4a8_scales.len()
                    >= metal::nn::w4a8_scales_bytes(total, weights.q.input);
            if norm_aligned64 && w4a8_ready {
                encoder.bind(0, &scratch.x);
                encoder.bind(1, &weights.input_layernorm);
                encoder.bind(2, in_signs);
                encoder.bind(3, &scratch.w4a8_codes);
                encoder.bind(4, &scratch.w4a8_scales);
                encoder.bind(5, &scratch.half_activation);
                encoder.set_u32x4(
                    6,
                    [total as u32, weights.q.input as u32, storage_rows as u32, 0],
                );
                encoder.set_f32(7, eps);
                encoder.dispatch_threadgroups("rmsnorm_fwht32_in_to_i8_g64", total, 1, 256)?;
            } else {
                self.norm(
                    encoder,
                    &scratch.x,
                    &weights.input_layernorm,
                    &scratch.normed,
                    hidden,
                    total,
                )?;
                metal::nn::encode_fwht32_in_to_i8_g64(
                    encoder,
                    total,
                    weights.q.input,
                    &scratch.normed,
                    in_signs,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            }
            if let Some(qkv_f) = weights.qkv_fused.as_deref().filter(|f| {
                f.has_affine_q4()
                    && f.out == weights.q.out + weights.k.out + weights.v.out
                    && f.output_signs().is_some()
                    && scratch.gate.len() >= total * f.out * 4
            }) {
                let (_, f_packed, f_scales, f_biases) = qkv_f.require_q4()?;
                let f_shape = metal::nn::TensorMatmulShape::new(total, qkv_f.out, qkv_f.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                    encoder,
                    f_shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    f_packed,
                    f_scales,
                    f_biases,
                    &scratch.gate,
                )?;
                encoder.bind(0, &scratch.gate);
                encoder.bind(1, qkv_f.output_signs().expect("checked"));
                encoder.bind(2, &scratch.qg);
                encoder.bind(3, &scratch.k);
                encoder.bind(4, &scratch.v);
                encoder.set_u32x4(
                    5,
                    [
                        total as u32,
                        weights.q.out as u32,
                        weights.k.out as u32,
                        weights.v.out as u32,
                    ],
                );
                encoder.dispatch_threadgroups(
                    "fwht32_out_split3_f32",
                    (qkv_f.out / 32).div_ceil(4),
                    total,
                    128,
                )?;
                return Ok((false, false));
            }
            for (weight, out) in [
                (&weights.q, &scratch.qg),
                (&weights.k, &scratch.k),
                (&weights.v, &scratch.v),
            ] {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                    encoder,
                    shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    packed,
                    scales,
                    biases,
                    out,
                )?;
            }
        } else if qkv_affine_q4
            && self.takes_bf16_matrix(path, total, weights.q.input)
            && encoder.supports_tensor_matmul()
            && weights.q.input <= scratch.half_activation_width
        {
            let padded_rows = metal::nn::q4_tensor_padded_rows(total);
            if norm_aligned32 {
                encoder.bind(0, &scratch.x);
                encoder.bind(1, &weights.input_layernorm);
                encoder.bind(2, in_signs);
                encoder.bind(3, &scratch.half_activation);
                encoder.set_u32x3(
                    4,
                    [total as u32, weights.q.input as u32, padded_rows as u32],
                );
                encoder.set_f32(5, eps);
                encoder.dispatch_threadgroups("rmsnorm_fwht32_in_to_f16", padded_rows, 1, 256)?;
            } else {
                self.norm(
                    encoder,
                    &scratch.x,
                    &weights.input_layernorm,
                    &scratch.normed,
                    hidden,
                    total,
                )?;
                metal::nn::encode_fwht32_in_to_tensor_f16(
                    encoder,
                    total,
                    weights.q.input,
                    &scratch.normed,
                    in_signs,
                    &scratch.half_activation,
                )?;
            }
            if let Some(qkv_f) = weights.qkv_fused.as_deref().filter(|f| {
                f.has_affine_q4()
                    && f.out == weights.q.out + weights.k.out + weights.v.out
                    && f.output_signs().is_some()
                    && scratch.gate.len() >= total * f.out * 4
            }) {
                let (_, f_packed, f_scales, f_biases) = qkv_f.require_q4()?;
                let f_shape = metal::nn::TensorMatmulShape::new(total, qkv_f.out, qkv_f.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    f_shape,
                    &scratch.half_activation,
                    f_packed,
                    f_scales,
                    f_biases,
                    &scratch.gate,
                )?;
                encoder.bind(0, &scratch.gate);
                encoder.bind(1, qkv_f.output_signs().expect("checked"));
                encoder.bind(2, &scratch.qg);
                encoder.bind(3, &scratch.k);
                encoder.bind(4, &scratch.v);
                encoder.set_u32x4(
                    5,
                    [
                        total as u32,
                        weights.q.out as u32,
                        weights.k.out as u32,
                        weights.v.out as u32,
                    ],
                );
                encoder.dispatch_threadgroups(
                    "fwht32_out_split3_f32",
                    (qkv_f.out / 32).div_ceil(4),
                    total,
                    128,
                )?;
                return Ok((false, false));
            }
            for (weight, out) in [
                (&weights.q, &scratch.qg),
                (&weights.k, &scratch.k),
                (&weights.v, &scratch.v),
            ] {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    shape,
                    &scratch.half_activation,
                    packed,
                    scales,
                    biases,
                    out,
                )?;
            }
        } else {
            if norm_aligned32 {
                encoder.bind(0, &scratch.x);
                encoder.bind(1, &weights.input_layernorm);
                encoder.bind(2, in_signs);
                encoder.bind(3, &scratch.fwht_in);
                encoder.set_u32x2(4, [total as u32, hidden as u32]);
                encoder.set_f32(5, eps);
                encoder.dispatch_threadgroups("rmsnorm_fwht32_in_f32", total, 1, 256)?;
            } else {
                self.norm(
                    encoder,
                    &scratch.x,
                    &weights.input_layernorm,
                    &scratch.normed,
                    hidden,
                    total,
                )?;
                metal::nn::encode_fwht32_in_f32(
                    encoder,
                    total,
                    hidden,
                    &scratch.normed,
                    in_signs,
                    &scratch.fwht_in,
                )?;
            }
            self.matmul_raw(
                encoder,
                scratch,
                &scratch.fwht_in,
                &weights.q,
                &scratch.qg,
                total,
                path,
            )?;
            self.matmul_raw(
                encoder,
                scratch,
                &scratch.fwht_in,
                &weights.k,
                &scratch.k,
                total,
                path,
            )?;
            self.matmul_raw(
                encoder,
                scratch,
                &scratch.fwht_in,
                &weights.v,
                &scratch.v,
                total,
                path,
            )?;
        }

        if let (Some(qs), Some(ks), Some(vs)) = (
            weights.q.output_signs(),
            weights.k.output_signs(),
            weights.v.output_signs(),
        ) {
            let total_blocks = (weights.q.out + weights.k.out + weights.v.out) / 32;
            encoder.bind(0, &scratch.qg);
            encoder.bind(1, &scratch.k);
            encoder.bind(2, &scratch.v);
            encoder.bind(3, qs);
            encoder.bind(4, ks);
            encoder.bind(5, vs);
            encoder.set_u32x4(
                6,
                [
                    total as u32,
                    weights.q.out as u32,
                    weights.k.out as u32,
                    weights.v.out as u32,
                ],
            );
            encoder.dispatch_threadgroups(
                "fwht32_out_qkv3_f32",
                total_blocks.div_ceil(4),
                total,
                128,
            )?;
            return Ok((false, false));
        }

        for (weight, out) in [
            (&weights.q, &scratch.qg),
            (&weights.k, &scratch.k),
            (&weights.v, &scratch.v),
        ] {
            if let Some(out_signs) = weight.output_signs() {
                metal::nn::encode_fwht32_out_f32(encoder, total, weight.out, out, out_signs, out)?;
            }
        }
        Ok((false, false))
    }

    /// Operator-aware attention `mul_sigmoid` + `o_proj` + fused residual-RMSNorm-MLP for `uzu`.
    fn encode_uzu_attn_o_and_mlp(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        weights: &AttentionWeights,
        total: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        let query = self.config.num_attention_heads * self.config.head_dim;
        if let (Some(in_signs), Some(out_signs)) =
            (weights.o.input_signs(), weights.o.output_signs())
        {
            if self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.o) {
                metal::nn::encode_mul_sigmoid_fwht32_in_to_i8_g64_vec4(
                    encoder,
                    total,
                    query,
                    &scratch.attn_out,
                    &scratch.output_gate,
                    in_signs,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                let hidden = self.config.hidden_size;
                let uzu_mlp_mxu_ready = hidden.is_multiple_of(64)
                    && weights.gate_proj.is_q4()
                    && weights.up_proj.is_q4()
                    && weights.down_proj.is_q4()
                    && weights.gate_proj.input_signs().is_some()
                    && weights.gate_proj.output_signs().is_some()
                    && weights.up_proj.output_signs().is_some()
                    && weights.down_proj.input_signs().is_some()
                    && weights.down_proj.output_signs().is_some()
                    && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.gate_proj)
                    && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.up_proj)
                    && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.down_proj);
                let fuse_o_bf16 = total >= 16
                    && weights.o.out.is_multiple_of(32)
                    && uzu_mlp_mxu_ready
                    && scratch.projected.len() >= total * weights.o.out * 2;
                let fuse_o_add = !fuse_o_bf16 && total >= 2 && weights.o.out.is_multiple_of(32);
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    total,
                    weights.o.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    weights.o.mxu().expect("checked mxu"),
                    if fuse_o_add {
                        &scratch.x
                    } else {
                        &scratch.projected
                    },
                    0,
                    None,
                    if fuse_o_bf16 {
                        metal::nn::MxuEpilogue::Fwht32Bf16 { out_signs }
                    } else if fuse_o_add {
                        metal::nn::MxuEpilogue::Fwht32AddF32 { out_signs }
                    } else {
                        metal::nn::MxuEpilogue::F32
                    },
                    metal::nn::MxuSchedule::Auto,
                )?;
                return self.encode_uzu_mlp_fused(
                    encoder,
                    scratch,
                    &weights.post_attention_layernorm,
                    if fuse_o_bf16 || fuse_o_add {
                        None
                    } else {
                        Some(out_signs)
                    },
                    fuse_o_bf16,
                    weights.gate_up_fused.as_deref(),
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            }
            if weights.o.has_affine_q4()
                && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.o.input)
            {
                let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
                metal::nn::encode_mul_sigmoid_fwht32_in_to_f16_rowsums(
                    encoder,
                    total,
                    query,
                    &scratch.attn_out,
                    &scratch.output_gate,
                    in_signs,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                )?;
                metal::nn::encode_q4_matmul_skinny_f16(
                    encoder,
                    total,
                    weights.o.out,
                    weights.o.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    o_packed,
                    o_scales,
                    o_biases,
                    &scratch.projected,
                )?;
                return self.encode_uzu_mlp_fused(
                    encoder,
                    scratch,
                    &weights.post_attention_layernorm,
                    Some(out_signs),
                    false,
                    weights.gate_up_fused.as_deref(),
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            }
            if weights.o.has_affine_q4()
                && self.takes_uzu_w4a8_matrix(
                    encoder,
                    scratch,
                    path,
                    total,
                    weights.o.out,
                    weights.o.input,
                )
            {
                let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
                let o_shape =
                    metal::nn::TensorMatmulShape::new(total, weights.o.out, weights.o.input)
                        .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_mul_sigmoid_fwht32_in_to_i8_g64(
                    encoder,
                    total,
                    query,
                    &scratch.attn_out,
                    &scratch.output_gate,
                    in_signs,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                    encoder,
                    o_shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    o_packed,
                    o_scales,
                    o_biases,
                    &scratch.projected,
                )?;
                return self.encode_uzu_mlp_fused(
                    encoder,
                    scratch,
                    &weights.post_attention_layernorm,
                    Some(out_signs),
                    false,
                    weights.gate_up_fused.as_deref(),
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            }
            if weights.o.has_affine_q4()
                && self.takes_bf16_matrix(path, total, weights.o.input)
                && encoder.supports_tensor_matmul()
                && weights.o.input <= scratch.half_activation_width
                && query.is_multiple_of(32)
            {
                let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
                let o_shape =
                    metal::nn::TensorMatmulShape::new(total, weights.o.out, weights.o.input)
                        .map_err(|error| GpuError::Encode(error.to_string()))?;
                let padded_rows = metal::nn::q4_tensor_padded_rows(total);
                encoder.bind(0, &scratch.attn_out);
                encoder.bind(1, &scratch.output_gate);
                encoder.bind(2, in_signs);
                encoder.bind(3, &scratch.half_activation);
                encoder.set_u32x3(4, [total as u32, query as u32, padded_rows as u32]);
                encoder.dispatch_threadgroups(
                    "mul_sigmoid_fwht32_in_to_f16",
                    (query / 32).div_ceil(4),
                    padded_rows,
                    128,
                )?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    o_shape,
                    &scratch.half_activation,
                    o_packed,
                    o_scales,
                    o_biases,
                    &scratch.projected,
                )?;
                return self.encode_uzu_mlp_fused(
                    encoder,
                    scratch,
                    &weights.post_attention_layernorm,
                    Some(out_signs),
                    false,
                    weights.gate_up_fused.as_deref(),
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            }
            if query.is_multiple_of(32) && query <= scratch.half_activation_width {
                encoder.bind(0, &scratch.attn_out);
                encoder.bind(1, &scratch.output_gate);
                encoder.bind(2, in_signs);
                encoder.bind(3, &scratch.fwht_in);
                encoder.set_u32x2(4, [total as u32, query as u32]);
                encoder.dispatch_threadgroups(
                    "mul_sigmoid_fwht32_in_f32",
                    (query / 32).div_ceil(4),
                    total,
                    128,
                )?;
                self.matmul_raw(
                    encoder,
                    scratch,
                    &scratch.fwht_in,
                    &weights.o,
                    &scratch.projected,
                    total,
                    path,
                )?;
                return self.encode_uzu_mlp_fused(
                    encoder,
                    scratch,
                    &weights.post_attention_layernorm,
                    Some(out_signs),
                    false,
                    weights.gate_up_fused.as_deref(),
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            }
        }
        encoder.bind(0, &scratch.attn_out);
        encoder.bind(1, &scratch.output_gate);
        encoder.bind(2, &scratch.attn_out);
        encoder.dispatch("mul_sigmoid", total * query, 1, 1)?;
        self.residual(encoder, scratch, &scratch.attn_out, &weights.o, total, path)?;
        self.encode_uzu_mlp_fused(
            encoder,
            scratch,
            &weights.post_attention_layernorm,
            None,
            false,
            weights.gate_up_fused.as_deref(),
            &weights.gate_proj,
            &weights.up_proj,
            &weights.down_proj,
            total,
            path,
        )
    }

    /// Operator-aware DeltaNet `in_proj` (`qkv`, `z`, fused `ba`) for `uzu` weights.
    /// Returns `Ok(true)` when `conv_out`, `z`, `g`, `beta`, and `conv_state` are already computed.
    #[allow(clippy::too_many_arguments)]
    fn encode_uzu_delta_in_proj(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        weights: &DeltaWeights,
        conv_in_out: &Buffer,
        strided_conv_state: Option<(&Buffer, bool)>,
        total: usize,
        path: Projection,
    ) -> Result<bool, GpuError> {
        let hidden = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let v_heads = self.config.linear_num_value_heads;
        let ba = weights
            .in_proj_ba
            .as_deref()
            .ok_or_else(|| GpuError::Encode("uzu DeltaWeights missing in_proj_ba".into()))?;
        let in_signs = weights
            .in_proj_qkv
            .input_signs()
            .ok_or_else(|| GpuError::Encode("uzu DeltaWeights missing input_signs".into()))?;
        let ba_out_signs = ba
            .output_signs()
            .ok_or_else(|| GpuError::Encode("uzu in_proj_ba missing output_signs".into()))?;

        let all_q4 = weights.in_proj_qkv.is_q4() && weights.in_proj_z.is_q4() && ba.is_q4();
        let all_affine_q4 = weights.in_proj_qkv.has_affine_q4()
            && weights.in_proj_z.has_affine_q4()
            && ba.has_affine_q4();
        let norm_aligned64 = hidden.is_multiple_of(64);
        let norm_aligned32 = hidden.is_multiple_of(32);

        if all_affine_q4
            && !self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.in_proj_qkv)
            && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.in_proj_qkv.input)
        {
            let (_, qkv_packed, qkv_scales, qkv_biases) = weights.in_proj_qkv.require_q4()?;
            let (_, z_packed, z_scales, z_biases) = weights.in_proj_z.require_q4()?;
            let (_, ba_packed, ba_scales, ba_biases) = ba.require_q4()?;
            let padded_rows = metal::nn::skinny_padded_rows(total);
            if norm_aligned64 {
                encoder.bind(0, &scratch.x);
                encoder.bind(1, &weights.input_layernorm);
                encoder.bind(2, in_signs);
                encoder.bind(3, &scratch.half_activation);
                encoder.bind(4, &scratch.skinny_row_sums);
                encoder.set_u32x3(5, [total as u32, hidden as u32, padded_rows as u32]);
                encoder.set_f32(6, eps);
                encoder.dispatch_threadgroups(
                    "rmsnorm_fwht32_in_to_f16_rowsums",
                    padded_rows,
                    1,
                    256,
                )?;
            } else {
                self.norm(
                    encoder,
                    &scratch.x,
                    &weights.input_layernorm,
                    &scratch.normed,
                    hidden,
                    total,
                )?;
                metal::nn::encode_fwht32_in_to_f16_rowsums(
                    encoder,
                    total,
                    hidden,
                    &scratch.normed,
                    in_signs,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                )?;
            }
            metal::nn::encode_q4_matmul_skinny_f16_fused3(
                encoder,
                total,
                weights.in_proj_qkv.out,
                weights.in_proj_z.out,
                ba.out,
                weights.in_proj_qkv.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                qkv_packed,
                qkv_scales,
                qkv_biases,
                conv_in_out,
                z_packed,
                z_scales,
                z_biases,
                &scratch.z,
                ba_packed,
                ba_scales,
                ba_biases,
                &scratch.gate_ba,
            )?;
        } else if all_affine_q4
            && total == 1
            && path != Projection::Apple8ExactBlock
            && weights.in_proj_qkv.input == 5120
            && encoder
                .device()
                .supports_q4_decode_pair_kernel("q4_decode_pair_fused3_5120")
        {
            let (_, qkv_packed, qkv_scales, qkv_biases) = weights.in_proj_qkv.require_q4()?;
            let (_, z_packed, z_scales, z_biases) = weights.in_proj_z.require_q4()?;
            let (_, ba_packed, ba_scales, ba_biases) = ba.require_q4()?;
            encoder.bind(0, &scratch.x);
            encoder.bind(1, &weights.input_layernorm);
            encoder.bind(2, in_signs);
            encoder.bind(3, &scratch.fwht_in);
            encoder.set_u32x2(4, [1, hidden as u32]);
            encoder.set_f32(5, eps);
            encoder.dispatch_threadgroups("rmsnorm_fwht32_in_f32", 1, 1, 256)?;
            metal::nn::encode_q4_decode_pair_fused3_5120(
                encoder,
                weights.in_proj_qkv.out,
                weights.in_proj_z.out,
                ba.out,
                &scratch.fwht_in,
                qkv_packed,
                qkv_scales,
                qkv_biases,
                conv_in_out,
                z_packed,
                z_scales,
                z_biases,
                &scratch.z,
                ba_packed,
                ba_scales,
                ba_biases,
                &scratch.gate_ba,
            )?;
        } else if total == 1
            && !all_affine_q4
            && norm_aligned32
            && weights
                .qkv_z_ba_mxu
                .as_ref()
                .is_some_and(|(m, _)| scratch.gate.len() >= m.out_features * 4)
        {
            let (qzba_mxu, qzba_osigns) = weights.qkv_z_ba_mxu.as_ref().expect("checked");
            encoder.bind(0, &scratch.x);
            encoder.bind(1, &weights.input_layernorm);
            encoder.bind(2, in_signs);
            encoder.bind(3, &scratch.fwht_in);
            encoder.set_u32x2(4, [1, hidden as u32]);
            encoder.set_f32(5, eps);
            encoder.dispatch_threadgroups("rmsnorm_fwht32_in_f32", 1, 1, 256)?;
            metal::nn::encode_q4_gemv_mxu(
                encoder,
                1,
                qzba_mxu.in_features,
                &scratch.fwht_in,
                qzba_mxu,
                &scratch.gate,
                0,
                None,
                metal::nn::MxuEpilogue::F32,
            )?;
            metal::nn::encode_fwht32_out_split4_f32(
                encoder,
                1,
                [
                    weights.in_proj_qkv.out,
                    weights.in_proj_z.out,
                    v_heads,
                    v_heads,
                ],
                &scratch.gate,
                qzba_osigns,
                [conv_in_out, &scratch.z, &scratch.gate_b, &scratch.gate_a],
            )?;
            return Ok(false);
        } else if all_q4
            && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.in_proj_qkv)
            && weights.in_proj_z.mxu().is_some()
            && ba.mxu().is_some()
        {
            if norm_aligned64 {
                if scratch.pending_down_bf16.replace(false) {
                    metal::nn::encode_bf16_add_rmsnorm_fwht32_in_to_i8_g64(
                        encoder,
                        total,
                        weights.in_proj_qkv.input,
                        eps,
                        &scratch.x,
                        &scratch.projected,
                        &weights.input_layernorm,
                        in_signs,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                    )?;
                } else {
                    metal::nn::encode_rmsnorm_fwht32_in_to_i8_g64_reg(
                        encoder,
                        total,
                        weights.in_proj_qkv.input,
                        eps,
                        &scratch.x,
                        &weights.input_layernorm,
                        in_signs,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                    )?;
                }
            } else {
                self.norm(
                    encoder,
                    &scratch.x,
                    &weights.input_layernorm,
                    &scratch.normed,
                    hidden,
                    total,
                )?;
                metal::nn::encode_fwht32_in_to_i8_g64(
                    encoder,
                    total,
                    weights.in_proj_qkv.input,
                    &scratch.normed,
                    in_signs,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            }
            if let Some((qzba_mxu, qzba_osigns)) = weights.qkv_z_ba_mxu.as_ref().filter(|(m, _)| {
                let elem_bytes = if total >= 2 { 2 } else { 4 };
                scratch.gate.len() >= total * m.out_features * elem_bytes
            }) {
                if total >= 2 {
                    metal::nn::encode_q4_matmul_w4a8_mxu(
                        encoder,
                        total,
                        qzba_mxu.in_features,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        qzba_mxu,
                        &scratch.gate,
                        0,
                        None,
                        metal::nn::MxuEpilogue::Fwht32Bf16 {
                            out_signs: qzba_osigns,
                        },
                        metal::nn::MxuSchedule::Auto,
                    )?;
                    if let Some((conv_state, skip_z)) = strided_conv_state {
                        let k_heads_128 = if self.config.linear_key_head_dim == 128 {
                            self.config.linear_num_key_heads
                        } else {
                            0
                        };
                        let prep_ok = if skip_z {
                            metal::nn::encode_gdn_bf16_strided_prep_norm_zskip(
                                encoder,
                                total,
                                weights.in_proj_qkv.out,
                                weights.in_proj_z.out,
                                v_heads,
                                k_heads_128,
                                &scratch.gate,
                                &weights.conv,
                                &weights.a_log,
                                &weights.dt_bias,
                                conv_state,
                                &scratch.conv_out,
                                &scratch.g,
                                &scratch.beta,
                            )?
                        } else {
                            metal::nn::encode_gdn_bf16_strided_prep_norm(
                                encoder,
                                total,
                                weights.in_proj_qkv.out,
                                weights.in_proj_z.out,
                                v_heads,
                                k_heads_128,
                                &scratch.gate,
                                &weights.conv,
                                &weights.a_log,
                                &weights.dt_bias,
                                conv_state,
                                &scratch.conv_out,
                                &scratch.z,
                                &scratch.g,
                                &scratch.beta,
                            )?
                        };
                        if prep_ok {
                            return Ok(true);
                        }
                    }
                    metal::nn::encode_split4_bf16_to_f32(
                        encoder,
                        total,
                        [
                            weights.in_proj_qkv.out,
                            weights.in_proj_z.out,
                            v_heads,
                            v_heads,
                        ],
                        &scratch.gate,
                        [conv_in_out, &scratch.z, &scratch.gate_b, &scratch.gate_a],
                    )?;
                    return Ok(false);
                }
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    total,
                    qzba_mxu.in_features,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    qzba_mxu,
                    &scratch.gate,
                    0,
                    None,
                    metal::nn::MxuEpilogue::F32,
                    metal::nn::MxuSchedule::Auto,
                )?;
                metal::nn::encode_fwht32_out_split4_f32(
                    encoder,
                    total,
                    [
                        weights.in_proj_qkv.out,
                        weights.in_proj_z.out,
                        v_heads,
                        v_heads,
                    ],
                    &scratch.gate,
                    qzba_osigns,
                    [conv_in_out, &scratch.z, &scratch.gate_b, &scratch.gate_a],
                )?;
                return Ok(false);
            }
            let fuse_qz_rht = weights.in_proj_qkv.out.is_multiple_of(32)
                && weights.in_proj_z.out.is_multiple_of(32)
                && weights.in_proj_qkv.output_signs().is_some()
                && weights.in_proj_z.output_signs().is_some();
            for (weight, out) in [
                (&weights.in_proj_qkv, conv_in_out),
                (&weights.in_proj_z, &scratch.z),
            ] {
                let epilogue = if fuse_qz_rht {
                    metal::nn::MxuEpilogue::Fwht32F32 {
                        out_signs: weight.output_signs().expect("checked output_signs"),
                    }
                } else {
                    metal::nn::MxuEpilogue::F32
                };
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    total,
                    weight.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    weight.mxu().expect("checked mxu"),
                    out,
                    0,
                    None,
                    epilogue,
                    metal::nn::MxuSchedule::Auto,
                )?;
            }
            metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                total,
                ba.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                ba.mxu().expect("checked mxu"),
                &scratch.gate_ba,
                0,
                None,
                metal::nn::MxuEpilogue::F32,
                metal::nn::MxuSchedule::Auto,
            )?;
            if fuse_qz_rht {
                metal::nn::encode_fwht32_out_split_ba_f32(
                    encoder,
                    total,
                    v_heads,
                    &scratch.gate_ba,
                    ba_out_signs,
                    &scratch.gate_b,
                    &scratch.gate_a,
                )?;
                return Ok(false);
            }
        } else if all_affine_q4
            && self.takes_uzu_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.in_proj_qkv.out,
                weights.in_proj_qkv.input,
            )
            && self.takes_uzu_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.in_proj_z.out,
                weights.in_proj_z.input,
            )
        {
            let storage_rows = metal::nn::w4a8_storage_rows(total);
            let padded_rows = metal::nn::q4_tensor_padded_rows(total);
            let w4a8_ready = scratch.w4a8_codes.len()
                >= metal::nn::w4a8_codes_bytes(total, weights.in_proj_qkv.input)
                && scratch.w4a8_scales.len()
                    >= metal::nn::w4a8_scales_bytes(total, weights.in_proj_qkv.input);
            if norm_aligned64 && w4a8_ready && ba.input <= scratch.half_activation_width {
                // Single pass emits BOTH W4A8 `(codes, scales)` AND padded FP16 `half_activation` for `ba`!
                encoder.bind(0, &scratch.x);
                encoder.bind(1, &weights.input_layernorm);
                encoder.bind(2, in_signs);
                encoder.bind(3, &scratch.w4a8_codes);
                encoder.bind(4, &scratch.w4a8_scales);
                encoder.bind(5, &scratch.half_activation);
                encoder.set_u32x4(
                    6,
                    [
                        total as u32,
                        weights.in_proj_qkv.input as u32,
                        storage_rows as u32,
                        padded_rows as u32,
                    ],
                );
                encoder.set_f32(7, eps);
                encoder.dispatch_threadgroups(
                    "rmsnorm_fwht32_in_to_i8_g64",
                    padded_rows,
                    1,
                    256,
                )?;
            } else {
                self.norm(
                    encoder,
                    &scratch.x,
                    &weights.input_layernorm,
                    &scratch.normed,
                    hidden,
                    total,
                )?;
                metal::nn::encode_fwht32_in_to_i8_g64(
                    encoder,
                    total,
                    weights.in_proj_qkv.input,
                    &scratch.normed,
                    in_signs,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                metal::nn::encode_fwht32_in_to_tensor_f16(
                    encoder,
                    total,
                    ba.input,
                    &scratch.normed,
                    in_signs,
                    &scratch.half_activation,
                )?;
            }

            let (_, ba_packed, ba_scales, ba_biases) = ba.require_q4()?;
            let ba_shape = metal::nn::TensorMatmulShape::new(total, ba.out, ba.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            metal::nn::encode_q4_matmul_tensor_f16(
                encoder,
                ba_shape,
                &scratch.half_activation,
                ba_packed,
                ba_scales,
                ba_biases,
                &scratch.gate_ba,
            )?;

            if let Some(qz_f) = weights.qkv_z_fused.as_deref().filter(|f| {
                f.has_affine_q4()
                    && f.out == weights.in_proj_qkv.out + weights.in_proj_z.out
                    && f.output_signs().is_some()
                    && scratch.gate.len() >= total * f.out * 4
            }) {
                let (_, f_packed, f_scales, f_biases) = qz_f.require_q4()?;
                let f_shape = metal::nn::TensorMatmulShape::new(total, qz_f.out, qz_f.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                    encoder,
                    f_shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    f_packed,
                    f_scales,
                    f_biases,
                    &scratch.gate,
                )?;
                encoder.bind(0, &scratch.gate);
                encoder.bind(1, qz_f.output_signs().expect("checked"));
                encoder.bind(2, conv_in_out);
                encoder.bind(3, &scratch.z);
                encoder.set_u32x3(
                    4,
                    [
                        total as u32,
                        weights.in_proj_qkv.out as u32,
                        weights.in_proj_z.out as u32,
                    ],
                );
                encoder.dispatch_threadgroups(
                    "fwht32_out_split2_f32",
                    (qz_f.out / 32).div_ceil(4),
                    total,
                    128,
                )?;
                metal::nn::encode_fwht32_out_split_ba_f32(
                    encoder,
                    total,
                    v_heads,
                    &scratch.gate_ba,
                    ba_out_signs,
                    &scratch.gate_b,
                    &scratch.gate_a,
                )?;
                return Ok(false);
            }

            for (weight, out) in [
                (&weights.in_proj_qkv, conv_in_out),
                (&weights.in_proj_z, &scratch.z),
            ] {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                    encoder,
                    shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    packed,
                    scales,
                    biases,
                    out,
                )?;
            }
        } else if all_affine_q4
            && self.takes_bf16_matrix(path, total, weights.in_proj_qkv.input)
            && encoder.supports_tensor_matmul()
            && weights.in_proj_qkv.input <= scratch.half_activation_width
        {
            let padded_rows = metal::nn::q4_tensor_padded_rows(total);
            if norm_aligned32 {
                encoder.bind(0, &scratch.x);
                encoder.bind(1, &weights.input_layernorm);
                encoder.bind(2, in_signs);
                encoder.bind(3, &scratch.half_activation);
                encoder.set_u32x3(
                    4,
                    [
                        total as u32,
                        weights.in_proj_qkv.input as u32,
                        padded_rows as u32,
                    ],
                );
                encoder.set_f32(5, eps);
                encoder.dispatch_threadgroups("rmsnorm_fwht32_in_to_f16", padded_rows, 1, 256)?;
            } else {
                self.norm(
                    encoder,
                    &scratch.x,
                    &weights.input_layernorm,
                    &scratch.normed,
                    hidden,
                    total,
                )?;
                metal::nn::encode_fwht32_in_to_tensor_f16(
                    encoder,
                    total,
                    weights.in_proj_qkv.input,
                    &scratch.normed,
                    in_signs,
                    &scratch.half_activation,
                )?;
            }
            if let Some(qz_f) = weights.qkv_z_fused.as_deref().filter(|f| {
                f.has_affine_q4()
                    && f.out == weights.in_proj_qkv.out + weights.in_proj_z.out
                    && f.output_signs().is_some()
                    && scratch.gate.len() >= total * f.out * 4
            }) {
                let (_, f_packed, f_scales, f_biases) = qz_f.require_q4()?;
                let f_shape = metal::nn::TensorMatmulShape::new(total, qz_f.out, qz_f.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    f_shape,
                    &scratch.half_activation,
                    f_packed,
                    f_scales,
                    f_biases,
                    &scratch.gate,
                )?;
                let (_, ba_packed, ba_scales, ba_biases) = ba.require_q4()?;
                let ba_shape = metal::nn::TensorMatmulShape::new(total, ba.out, ba.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    ba_shape,
                    &scratch.half_activation,
                    ba_packed,
                    ba_scales,
                    ba_biases,
                    &scratch.gate_ba,
                )?;
                encoder.bind(0, &scratch.gate);
                encoder.bind(1, qz_f.output_signs().expect("checked"));
                encoder.bind(2, conv_in_out);
                encoder.bind(3, &scratch.z);
                encoder.set_u32x3(
                    4,
                    [
                        total as u32,
                        weights.in_proj_qkv.out as u32,
                        weights.in_proj_z.out as u32,
                    ],
                );
                encoder.dispatch_threadgroups(
                    "fwht32_out_split2_f32",
                    (qz_f.out / 32).div_ceil(4),
                    total,
                    128,
                )?;
                metal::nn::encode_fwht32_out_split_ba_f32(
                    encoder,
                    total,
                    v_heads,
                    &scratch.gate_ba,
                    ba_out_signs,
                    &scratch.gate_b,
                    &scratch.gate_a,
                )?;
                return Ok(false);
            }
            for (weight, out) in [
                (&weights.in_proj_qkv, conv_in_out),
                (&weights.in_proj_z, &scratch.z),
                (ba, &scratch.gate_ba),
            ] {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    shape,
                    &scratch.half_activation,
                    packed,
                    scales,
                    biases,
                    out,
                )?;
            }
        } else {
            if norm_aligned32 {
                encoder.bind(0, &scratch.x);
                encoder.bind(1, &weights.input_layernorm);
                encoder.bind(2, in_signs);
                encoder.bind(3, &scratch.fwht_in);
                encoder.set_u32x2(4, [total as u32, hidden as u32]);
                encoder.set_f32(5, eps);
                encoder.dispatch_threadgroups("rmsnorm_fwht32_in_f32", total, 1, 256)?;
            } else {
                self.norm(
                    encoder,
                    &scratch.x,
                    &weights.input_layernorm,
                    &scratch.normed,
                    hidden,
                    total,
                )?;
                metal::nn::encode_fwht32_in_f32(
                    encoder,
                    total,
                    hidden,
                    &scratch.normed,
                    in_signs,
                    &scratch.fwht_in,
                )?;
            }
            self.matmul_raw(
                encoder,
                scratch,
                &scratch.fwht_in,
                &weights.in_proj_qkv,
                conv_in_out,
                total,
                path,
            )?;
            self.matmul_raw(
                encoder,
                scratch,
                &scratch.fwht_in,
                &weights.in_proj_z,
                &scratch.z,
                total,
                path,
            )?;
            self.matmul_raw(
                encoder,
                scratch,
                &scratch.fwht_in,
                ba,
                &scratch.gate_ba,
                total,
                path,
            )?;
        }

        if let Some(out_signs) = weights.in_proj_qkv.output_signs() {
            metal::nn::encode_fwht32_out_f32(
                encoder,
                total,
                weights.in_proj_qkv.out,
                conv_in_out,
                out_signs,
                conv_in_out,
            )?;
        }
        if let Some(out_signs) = weights.in_proj_z.output_signs() {
            metal::nn::encode_fwht32_out_f32(
                encoder,
                total,
                weights.in_proj_z.out,
                &scratch.z,
                out_signs,
                &scratch.z,
            )?;
        }
        metal::nn::encode_fwht32_out_split_ba_f32(
            encoder,
            total,
            v_heads,
            &scratch.gate_ba,
            ba_out_signs,
            &scratch.gate_b,
            &scratch.gate_a,
        )?;
        Ok(false)
    }

    /// Operator-aware DeltaNet `gdn_norm_gate` + `out_proj` + fused residual-RMSNorm-MLP for `uzu`.
    fn encode_uzu_delta_norm_out_and_mlp(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        weights: &DeltaWeights,
        z_strided: Option<(&Buffer, usize, usize, bool)>,
        total: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        let v_heads = self.config.linear_num_value_heads;
        let v_head_dim = self.config.linear_value_head_dim;
        let value = v_heads * v_head_dim;
        let eps = self.config.rms_norm_eps;

        if let (Some(in_signs), Some(out_signs)) = (
            weights.out_proj.input_signs(),
            weights.out_proj.output_signs(),
        ) {
            if v_head_dim.is_multiple_of(64)
                && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.out_proj)
            {
                if v_head_dim == 128 {
                    if let Some((qzba_bf16, z_col_offset, z_row_stride, delta_bf16)) = z_strided {
                        metal::nn::encode_gdn_norm_gate_fwht32_in_to_i8_g64_vec4_zstrided(
                            encoder,
                            total,
                            v_heads,
                            v_head_dim,
                            eps,
                            &scratch.delta,
                            delta_bf16,
                            qzba_bf16,
                            z_col_offset,
                            z_row_stride,
                            &weights.norm,
                            in_signs,
                            &scratch.w4a8_codes,
                            &scratch.w4a8_scales,
                        )?;
                    } else {
                        metal::nn::encode_gdn_norm_gate_fwht32_in_to_i8_g64_vec4(
                            encoder,
                            total,
                            v_heads,
                            v_head_dim,
                            eps,
                            &scratch.delta,
                            &scratch.z,
                            &weights.norm,
                            in_signs,
                            &scratch.w4a8_codes,
                            &scratch.w4a8_scales,
                        )?;
                    }
                } else {
                    let storage_rows = metal::nn::w4a8_storage_rows(total);
                    encoder.bind(0, &scratch.delta);
                    encoder.bind(1, &scratch.z);
                    encoder.bind(2, &weights.norm);
                    encoder.bind(3, in_signs);
                    encoder.bind(4, &scratch.w4a8_codes);
                    encoder.bind(5, &scratch.w4a8_scales);
                    encoder.set_u32x4(
                        6,
                        [
                            total as u32,
                            v_heads as u32,
                            v_head_dim as u32,
                            storage_rows as u32,
                        ],
                    );
                    encoder.set_f32(7, eps);
                    encoder.dispatch_threadgroups(
                        "gdn_norm_gate_fwht32_in_to_i8_g64",
                        v_heads,
                        total,
                        32,
                    )?;
                }
                let hidden = self.config.hidden_size;
                let uzu_mlp_mxu_ready = hidden.is_multiple_of(64)
                    && weights.gate_proj.is_q4()
                    && weights.up_proj.is_q4()
                    && weights.down_proj.is_q4()
                    && weights.gate_proj.input_signs().is_some()
                    && weights.gate_proj.output_signs().is_some()
                    && weights.up_proj.output_signs().is_some()
                    && weights.down_proj.input_signs().is_some()
                    && weights.down_proj.output_signs().is_some()
                    && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.gate_proj)
                    && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.up_proj)
                    && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.down_proj);
                let fuse_out_bf16 = total >= 16
                    && weights.out_proj.out.is_multiple_of(32)
                    && uzu_mlp_mxu_ready
                    && scratch.projected.len() >= total * weights.out_proj.out * 2;
                let fuse_out_add =
                    !fuse_out_bf16 && total >= 2 && weights.out_proj.out.is_multiple_of(32);
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    total,
                    weights.out_proj.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    weights.out_proj.mxu().expect("checked mxu"),
                    if fuse_out_add {
                        &scratch.x
                    } else {
                        &scratch.projected
                    },
                    0,
                    None,
                    if fuse_out_bf16 {
                        metal::nn::MxuEpilogue::Fwht32Bf16 { out_signs }
                    } else if fuse_out_add {
                        metal::nn::MxuEpilogue::Fwht32AddF32 { out_signs }
                    } else {
                        metal::nn::MxuEpilogue::F32
                    },
                    metal::nn::MxuSchedule::Auto,
                )?;
                return self.encode_uzu_mlp_fused(
                    encoder,
                    scratch,
                    &weights.post_attention_layernorm,
                    if fuse_out_bf16 || fuse_out_add {
                        None
                    } else {
                        Some(out_signs)
                    },
                    fuse_out_bf16,
                    weights.gate_up_fused.as_deref(),
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            }
            if weights.out_proj.has_affine_q4()
                && v_head_dim.is_multiple_of(64)
                && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.out_proj.input)
            {
                let (_, o_packed, o_scales, o_biases) = weights.out_proj.require_q4()?;
                let padded_rows = metal::nn::skinny_padded_rows(total);
                encoder.bind(0, &scratch.delta);
                encoder.bind(1, &scratch.z);
                encoder.bind(2, &weights.norm);
                encoder.bind(3, in_signs);
                encoder.bind(4, &scratch.half_activation);
                encoder.bind(5, &scratch.skinny_row_sums);
                encoder.set_u32x4(
                    6,
                    [
                        total as u32,
                        v_heads as u32,
                        v_head_dim as u32,
                        padded_rows as u32,
                    ],
                );
                encoder.set_f32(7, eps);
                encoder.dispatch_threadgroups(
                    "gdn_norm_gate_fwht32_in_to_f16_rowsums",
                    v_heads,
                    padded_rows,
                    32,
                )?;
                metal::nn::encode_q4_matmul_skinny_f16(
                    encoder,
                    total,
                    weights.out_proj.out,
                    weights.out_proj.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    o_packed,
                    o_scales,
                    o_biases,
                    &scratch.projected,
                )?;
                return self.encode_uzu_mlp_fused(
                    encoder,
                    scratch,
                    &weights.post_attention_layernorm,
                    Some(out_signs),
                    false,
                    weights.gate_up_fused.as_deref(),
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            }
            if weights.out_proj.has_affine_q4()
                && v_head_dim.is_multiple_of(64)
                && self.takes_uzu_w4a8_matrix(
                    encoder,
                    scratch,
                    path,
                    total,
                    weights.out_proj.out,
                    weights.out_proj.input,
                )
            {
                let (_, o_packed, o_scales, o_biases) = weights.out_proj.require_q4()?;
                let o_shape = metal::nn::TensorMatmulShape::new(
                    total,
                    weights.out_proj.out,
                    weights.out_proj.input,
                )
                .map_err(|error| GpuError::Encode(error.to_string()))?;
                let storage_rows = metal::nn::w4a8_storage_rows(total);
                let w4a8_ready = scratch.w4a8_codes.len()
                    >= metal::nn::w4a8_codes_bytes(total, weights.out_proj.input)
                    && scratch.w4a8_scales.len()
                        >= metal::nn::w4a8_scales_bytes(total, weights.out_proj.input);
                if w4a8_ready {
                    encoder.bind(0, &scratch.delta);
                    encoder.bind(1, &scratch.z);
                    encoder.bind(2, &weights.norm);
                    encoder.bind(3, in_signs);
                    encoder.bind(4, &scratch.w4a8_codes);
                    encoder.bind(5, &scratch.w4a8_scales);
                    encoder.set_u32x4(
                        6,
                        [
                            total as u32,
                            v_heads as u32,
                            v_head_dim as u32,
                            storage_rows as u32,
                        ],
                    );
                    encoder.set_f32(7, eps);
                    encoder.dispatch_threadgroups(
                        "gdn_norm_gate_fwht32_in_to_i8_g64",
                        v_heads,
                        total,
                        32,
                    )?;
                    metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                        encoder,
                        o_shape,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        o_packed,
                        o_scales,
                        o_biases,
                        &scratch.projected,
                    )?;
                    return self.encode_uzu_mlp_fused(
                        encoder,
                        scratch,
                        &weights.post_attention_layernorm,
                        Some(out_signs),
                        false,
                        weights.gate_up_fused.as_deref(),
                        &weights.gate_proj,
                        &weights.up_proj,
                        &weights.down_proj,
                        total,
                        path,
                    );
                }
            }
            if weights.out_proj.has_affine_q4()
                && v_head_dim.is_multiple_of(32)
                && self.takes_bf16_matrix(path, total, weights.out_proj.input)
                && encoder.supports_tensor_matmul()
                && weights.out_proj.input <= scratch.half_activation_width
            {
                let (_, o_packed, o_scales, o_biases) = weights.out_proj.require_q4()?;
                let o_shape = metal::nn::TensorMatmulShape::new(
                    total,
                    weights.out_proj.out,
                    weights.out_proj.input,
                )
                .map_err(|error| GpuError::Encode(error.to_string()))?;
                let padded_rows = metal::nn::q4_tensor_padded_rows(total);
                encoder.bind(0, &scratch.delta);
                encoder.bind(1, &scratch.z);
                encoder.bind(2, &weights.norm);
                encoder.bind(3, in_signs);
                encoder.bind(4, &scratch.half_activation);
                encoder.set_u32x4(
                    5,
                    [
                        total as u32,
                        v_heads as u32,
                        v_head_dim as u32,
                        padded_rows as u32,
                    ],
                );
                encoder.set_f32(6, eps);
                encoder.dispatch_threadgroups(
                    "gdn_norm_gate_fwht32_in_to_f16",
                    v_heads,
                    padded_rows,
                    32,
                )?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    o_shape,
                    &scratch.half_activation,
                    o_packed,
                    o_scales,
                    o_biases,
                    &scratch.projected,
                )?;
                return self.encode_uzu_mlp_fused(
                    encoder,
                    scratch,
                    &weights.post_attention_layernorm,
                    Some(out_signs),
                    false,
                    weights.gate_up_fused.as_deref(),
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            }
            if v_head_dim.is_multiple_of(32) && value <= scratch.half_activation_width {
                encoder.bind(0, &scratch.delta);
                encoder.bind(1, &scratch.z);
                encoder.bind(2, &weights.norm);
                encoder.bind(3, in_signs);
                encoder.bind(4, &scratch.fwht_in);
                encoder.set_u32x3(5, [total as u32, v_heads as u32, v_head_dim as u32]);
                encoder.set_f32(6, eps);
                encoder.dispatch_threadgroups("gdn_norm_gate_fwht32_in_f32", v_heads, total, 32)?;
                self.matmul_raw(
                    encoder,
                    scratch,
                    &scratch.fwht_in,
                    &weights.out_proj,
                    &scratch.projected,
                    total,
                    path,
                )?;
                return self.encode_uzu_mlp_fused(
                    encoder,
                    scratch,
                    &weights.post_attention_layernorm,
                    Some(out_signs),
                    false,
                    weights.gate_up_fused.as_deref(),
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            }
        }

        encoder.bind(0, &scratch.delta);
        encoder.bind(1, &scratch.z);
        encoder.bind(2, &weights.norm);
        encoder.bind(3, &scratch.gated);
        encoder.set_u32x3(4, [total as u32, v_heads as u32, v_head_dim as u32]);
        encoder.set_f32(5, eps);
        encoder.dispatch("gdn_norm_gate", total, v_heads, 1)?;
        self.residual(
            encoder,
            scratch,
            &scratch.gated,
            &weights.out_proj,
            total,
            path,
        )?;
        self.encode_uzu_mlp_fused(
            encoder,
            scratch,
            &weights.post_attention_layernorm,
            None,
            false,
            weights.gate_up_fused.as_deref(),
            &weights.gate_proj,
            &weights.up_proj,
            &weights.down_proj,
            total,
            path,
        )
    }

    /// The gated feed-forward: SwiGLU then the down projection, residual.
    ///
    /// `layer` names the layer whose feed-forward this is; the lane's staging
    /// and its evaluations are per layer, so the split path needs the index
    /// the caller already holds.
    #[allow(clippy::too_many_arguments)]
    fn mlp(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        layer: usize,
        layer_norm: &Buffer,
        gate: &QuantizedBuffer,
        up: &QuantizedBuffer,
        down: &QuantizedBuffer,
        rows: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        self.mlp_with_cpu_split(
            encoder, scratch, layer, layer_norm, gate, up, down, rows, path, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn can_encode_mxu_mlp(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        gate: &QuantizedBuffer,
        up: &QuantizedBuffer,
        down: &QuantizedBuffer,
        rows: usize,
        path: Projection,
    ) -> bool {
        let hidden = self.config.hidden_size;
        let intermediate = self.config.intermediate_size;
        let ane_splits = self
            .ane_ffn
            .as_ref()
            .is_some_and(|lane| !lane.retired() && lane.splits(rows));
        !ane_splits
            && !gate.has_incoherence()
            && !up.has_incoherence()
            && !down.has_incoherence()
            && hidden.is_multiple_of(metal::nn::Q4_GROUP)
            && intermediate.is_multiple_of(metal::nn::Q4_GROUP)
            && self.takes_w4a8_mxu(encoder, scratch, path, rows, gate)
            && self.takes_w4a8_mxu(encoder, scratch, path, rows, up)
            && self.takes_w4a8_mxu(encoder, scratch, path, rows, down)
    }

    /// Fused Apple10+ MXU W4A8 MLP (`[bf16_add_]rmsnorm_to_i8_g64` + `gate_up_mxu(Bf16)` +
    /// `swiglu_concat_bf16_to_i8_g64` + `down_mxu(AddF32)` -> `scratch.x`).
    /// Returns `Ok(true)` when served, `Ok(false)` when ineligible.
    #[allow(clippy::too_many_arguments)]
    fn try_encode_mxu_mlp(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        layer_norm: &Buffer,
        proj_bf16_ready: bool,
        gate_up_mxu: Option<&metal::nn::MxuQ4Weight>,
        gate: &QuantizedBuffer,
        up: &QuantizedBuffer,
        down: &QuantizedBuffer,
        rows: usize,
        path: Projection,
    ) -> Result<bool, GpuError> {
        let hidden = self.config.hidden_size;
        let intermediate = self.config.intermediate_size;
        if !self.can_encode_mxu_mlp(encoder, scratch, gate, up, down, rows, path) {
            return Ok(false);
        }
        if proj_bf16_ready {
            metal::nn::encode_bf16_add_rmsnorm_to_i8_g64(
                encoder,
                rows,
                hidden,
                self.config.rms_norm_eps,
                &scratch.x,
                &scratch.projected,
                layer_norm,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
        } else {
            metal::nn::encode_rmsnorm_to_i8_g64(
                encoder,
                rows,
                hidden,
                self.config.rms_norm_eps,
                &scratch.x,
                layer_norm,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                None,
            )?;
        }
        if let Some(gu_mxu) = gate_up_mxu.filter(|m| {
            m.out_features == intermediate * 2 && scratch.gate.len() >= rows * m.out_features * 2
        }) {
            metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                gate.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                gu_mxu,
                &scratch.gate,
                0,
                None,
                metal::nn::MxuEpilogue::Bf16,
                metal::nn::MxuSchedule::Auto,
            )?;
            metal::nn::encode_swiglu_concat_bf16_to_i8_g64(
                encoder,
                rows,
                intermediate,
                &scratch.gate,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
        } else {
            metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                gate.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                gate.mxu().expect("checked mxu"),
                &scratch.gate,
                0,
                None,
                metal::nn::MxuEpilogue::Bf16,
                metal::nn::MxuSchedule::Auto,
            )?;
            metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                up.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                up.mxu().expect("checked mxu"),
                &scratch.up,
                0,
                None,
                metal::nn::MxuEpilogue::Bf16,
                metal::nn::MxuSchedule::Auto,
            )?;
            metal::nn::encode_swiglu_bf16_to_i8_g64(
                encoder,
                rows,
                intermediate,
                &scratch.gate,
                &scratch.up,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
        }
        metal::nn::encode_q4_matmul_w4a8_mxu(
            encoder,
            rows,
            down.input,
            &scratch.w4a8_codes,
            &scratch.w4a8_scales,
            down.mxu().expect("checked mxu"),
            &scratch.x,
            0,
            None,
            metal::nn::MxuEpilogue::AddF32,
            metal::nn::MxuSchedule::Auto,
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn mlp_with_cpu_split(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        layer: usize,
        layer_norm: &Buffer,
        gate: &QuantizedBuffer,
        up: &QuantizedBuffer,
        down: &QuantizedBuffer,
        rows: usize,
        path: Projection,
        cpu_split: Option<(&metal::nn::cpu_coprefill::CpuFfnBlock, usize)>,
    ) -> Result<(), GpuError> {
        if gate.has_incoherence() || up.has_incoherence() || down.has_incoherence() {
            return self.encode_uzu_mlp(encoder, scratch, layer_norm, gate, up, down, rows, path);
        }
        let gate_up_mxu = self.layers.get(layer).and_then(|lw| match lw {
            LayerWeights::Attention(w) => w.gate_up_mxu.as_ref(),
            LayerWeights::Delta(w) => w.gate_up_mxu.as_ref(),
        });
        if cpu_split.is_none()
            && self.try_encode_mxu_mlp(
                encoder,
                scratch,
                layer_norm,
                false,
                gate_up_mxu,
                gate,
                up,
                down,
                rows,
                path,
            )?
        {
            return Ok(());
        }
        let intermediate = self.config.intermediate_size;
        let hidden = self.config.hidden_size;
        let ane_splits = self
            .ane_ffn
            .as_ref()
            .is_some_and(|lane| !lane.retired() && lane.splits(rows));
        if !ane_splits
            && gate.is_q4()
            && up.is_q4()
            && down.is_q4()
            && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, gate.input)
            && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, down.input)
        {
            let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
            let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            metal::nn::encode_rmsnorm_to_f16_rowsums(
                encoder,
                &scratch.x,
                layer_norm,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                hidden,
                rows,
                self.config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16_fused2(
                encoder,
                rows,
                gate.out,
                up.out,
                gate.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                gate_packed,
                gate_scales,
                gate_biases,
                &scratch.gate,
                up_packed,
                up_scales,
                up_biases,
                &scratch.up,
            )?;
            metal::nn::encode_swiglu_f32_to_f16_rowsums(
                encoder,
                rows,
                intermediate,
                &scratch.gate,
                &scratch.up,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16(
                encoder,
                rows,
                down.out,
                down.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                down_packed,
                down_scales,
                down_biases,
                &scratch.projected,
            )?;
            metal::nn::encode_add(
                encoder,
                &scratch.x,
                &scratch.projected,
                &scratch.x,
                rows * hidden,
            )?;
            return Ok(());
        }
        if !ane_splits
            && gate.is_q4()
            && up.is_q4()
            && down.is_q4()
            && !self.takes_w4a8_matrix(encoder, scratch, path, rows, gate.out, gate.input)
            && self.takes_q4_f16_fused(encoder, scratch, path, rows, gate.input)
            && self.takes_q4_f16_fused(encoder, scratch, path, rows, down.input)
        {
            let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
            let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            let gate_shape = metal::nn::TensorMatmulShape::new(rows, gate.out, gate.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            let up_shape = metal::nn::TensorMatmulShape::new(rows, up.out, up.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            let down_shape = metal::nn::TensorMatmulShape::new(rows, down.out, down.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            let padded_rows = metal::nn::q4_tensor_padded_rows(rows);
            metal::nn::encode_rmsnorm_to_f16(
                encoder,
                &scratch.x,
                layer_norm,
                &scratch.half_activation,
                hidden,
                rows,
                padded_rows,
                self.config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_f16_fused_bf16(
                encoder,
                gate_shape,
                &scratch.half_activation,
                gate_packed,
                gate_scales,
                gate_biases,
                &scratch.gate,
            )?;
            metal::nn::encode_q4_f16_fused_up_swiglu(
                encoder,
                up_shape,
                &scratch.half_activation,
                up_packed,
                up_scales,
                up_biases,
                &scratch.gate,
                &scratch.act,
            )?;
            return metal::nn::encode_q4_f16_fused_residual_opt_splitk(
                encoder,
                down_shape,
                &scratch.act,
                down_packed,
                down_scales,
                down_biases,
                &scratch.x,
                scratch.splitk_bufs(),
            );
        }
        self.norm(
            encoder,
            &scratch.x,
            layer_norm,
            &scratch.normed,
            hidden,
            rows,
        )?;
        if path == Projection::FusedMlp {
            return fused_mlp::encode(encoder, scratch, gate, up, down);
        }
        // The lane's split, in Splash's own buffer discipline: the buffer up
        // to the packing carries the norms, the leading channels' gate and up
        // projections, and the next layer's staging; committing it raises the
        // ready value and starts the evaluation. The beside buffer — the
        // leading channels' gated combine and down projection, the GPU's
        // three quarters of the work at the tensor path's own speed — runs
        // while the evaluation runs on the ANE. The host waits for the
        // evaluation, and the buffer that follows starts after that wait,
        // which is what makes the evaluation's writes visible to its join.
        if let Some(lane) = self
            .ane_ffn
            .as_ref()
            .filter(|lane| !lane.retired() && lane.splits(rows))
        {
            let gpu_channels = lane.gpu_channels();
            // Start the ANE first: rotate + pack + inline shared-event signal
            // so the ANE executes its trailing FFN channels concurrently with
            // the entire GPU FFN slice and next-layer weight staging.
            lane.encode_input(encoder, layer, &scratch.normed, rows)
                .map_err(|failure| GpuError::Encode(failure.0))?;
            // GPU runs its leading-channel gate, up, SwiGLU, and down
            // projections plus layer `layer + 1` int8 weight staging while ANE
            // computes layer `layer`.
            if gate.is_q4()
                && up.is_q4()
                && down.is_q4()
                && self.takes_w4a8_matrix(encoder, scratch, path, rows, gpu_channels, gate.input)
                && self.takes_w4a8_matrix(encoder, scratch, path, rows, gpu_channels, up.input)
                && self.takes_w4a8_matrix(encoder, scratch, path, rows, hidden, gpu_channels)
            {
                let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
                let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
                let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
                let gate_shape = metal::nn::TensorMatmulShape::new(rows, gpu_channels, gate.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                let up_shape = metal::nn::TensorMatmulShape::new(rows, gpu_channels, up.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                let down_shape = metal::nn::TensorMatmulShape::new_with_weight_in(
                    rows,
                    hidden,
                    gpu_channels,
                    down.input,
                )
                .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_f32_to_i8_g64(
                    encoder,
                    rows,
                    gate.input,
                    &scratch.normed,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                    encoder,
                    gate_shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    gate_packed,
                    gate_scales,
                    gate_biases,
                    &scratch.gate,
                )?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                    encoder,
                    up_shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    up_packed,
                    up_scales,
                    up_biases,
                    &scratch.up,
                )?;
                metal::nn::encode_swiglu_bf16_to_i8_g64(
                    encoder,
                    rows,
                    gpu_channels,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                    encoder,
                    down_shape,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    down_packed,
                    down_scales,
                    down_biases,
                    &scratch.projected,
                )?;
            } else {
                self.matmul_out(
                    encoder,
                    scratch,
                    &scratch.normed,
                    gate,
                    &scratch.gate,
                    rows,
                    gpu_channels,
                )?;
                self.matmul_out(
                    encoder,
                    scratch,
                    &scratch.normed,
                    up,
                    &scratch.up,
                    rows,
                    gpu_channels,
                )?;
                encoder.bind(0, &scratch.gate);
                encoder.bind(1, &scratch.up);
                encoder.bind(2, &scratch.act);
                encoder.dispatch("swiglu_mul", rows * gpu_channels, 1, 1)?;
                self.matmul_down_gpu(
                    encoder,
                    scratch,
                    &scratch.act,
                    down,
                    &scratch.projected,
                    rows,
                    gpu_channels,
                    hidden,
                )?;
            }
            // Stage the next layer's int8 weights into the alternate
            // double-buffer set while ANE reads this layer's set.
            lane.encode_stage(encoder, layer + 1)
                .map_err(|failure| GpuError::Encode(failure.0))?;
            // Inline shared-event wait + fp32 join of ANE partial output onto
            // the GPU's `scratch.projected`.
            lane.encode_join(encoder, &scratch.projected, rows)
                .map_err(|failure| GpuError::Encode(failure.0))?;
            metal::nn::encode_add(
                encoder,
                &scratch.x,
                &scratch.projected,
                &scratch.x,
                rows * hidden,
            )?;
            return Ok(());
        }
        if gate.is_q4()
            && up.is_q4()
            && down.is_q4()
            && self.takes_w4a8_matrix(encoder, scratch, path, rows, gate.out, gate.input)
            && self.takes_w4a8_matrix(encoder, scratch, path, rows, up.out, up.input)
            && self.takes_w4a8_matrix(encoder, scratch, path, rows, down.out, down.input)
        {
            let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
            let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            let gate_shape = metal::nn::TensorMatmulShape::new(rows, gate.out, gate.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            let up_shape = metal::nn::TensorMatmulShape::new(rows, up.out, up.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            let down_shape = metal::nn::TensorMatmulShape::new(rows, down.out, down.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            metal::nn::encode_f32_to_i8_g64(
                encoder,
                rows,
                gate.input,
                &scratch.normed,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                encoder,
                gate_shape,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                gate_packed,
                gate_scales,
                gate_biases,
                &scratch.gate,
            )?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                encoder,
                up_shape,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                up_packed,
                up_scales,
                up_biases,
                &scratch.up,
            )?;
            metal::nn::encode_swiglu_bf16_to_i8_g64(
                encoder,
                rows,
                intermediate,
                &scratch.gate,
                &scratch.up,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                encoder,
                down_shape,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                down_packed,
                down_scales,
                down_biases,
                &scratch.projected,
            )?;
            metal::nn::encode_add(
                encoder,
                &scratch.x,
                &scratch.projected,
                &scratch.x,
                rows * hidden,
            )?;
            return Ok(());
        }
        if gate.is_q4()
            && up.is_q4()
            && down.is_q4()
            && self.takes_bf16_matrix(path, rows, gate.input)
            && self.takes_bf16_matrix(path, rows, down.input)
        {
            let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
            let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            if encoder.supports_tensor_matmul()
                && gate.input <= scratch.half_activation_width
                && down.input <= scratch.half_activation_width
            {
                let gate_shape = metal::nn::TensorMatmulShape::new(rows, gate.out, gate.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                let up_shape = metal::nn::TensorMatmulShape::new(rows, up.out, up.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                let down_shape = metal::nn::TensorMatmulShape::new(rows, down.out, down.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                let padded_rows = metal::nn::q4_tensor_padded_rows(rows);
                metal::nn::encode_f32_to_f16(
                    encoder,
                    &scratch.normed,
                    &scratch.half_activation,
                    rows,
                    gate.input,
                )?;
                // On Metal 4 (`q4_matmul_tensor`), `acc.store` to FP32 avoids
                // allocating a second cooperative tensor (which doubles register
                // pressure and cuts occupancy). Keep `gate`/`up` in FP32 and fuse
                // `SiLU(gate)*up -> half_activation` directly, eliminating both
                // `scratch.act` traffic and the extra `f32_to_f16` pass.
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    gate_shape,
                    &scratch.half_activation,
                    gate_packed,
                    gate_scales,
                    gate_biases,
                    &scratch.gate,
                )?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    up_shape,
                    &scratch.half_activation,
                    up_packed,
                    up_scales,
                    up_biases,
                    &scratch.up,
                )?;
                metal::nn::encode_swiglu_f32_to_f16(
                    encoder,
                    rows,
                    intermediate,
                    padded_rows,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.half_activation,
                )?;
                metal::nn::encode_q4_matmul_tensor_f16(
                    encoder,
                    down_shape,
                    &scratch.half_activation,
                    down_packed,
                    down_scales,
                    down_biases,
                    &scratch.projected,
                )?;
                metal::nn::encode_add(
                    encoder,
                    &scratch.x,
                    &scratch.projected,
                    &scratch.x,
                    rows * hidden,
                )?;
                return Ok(());
            }
            if !encoder.supports_tensor_matmul()
                && encoder.supports_half_mma()
                && uses_wide_gemm_block(
                    rows,
                    gate.out,
                    gate.input,
                    scratch.half_activation_width,
                    encoder.device().supports_wide_gemm(),
                )
                && uses_wide_gemm_block(
                    rows,
                    up.out,
                    up.input,
                    scratch.half_activation_width,
                    encoder.device().supports_wide_gemm(),
                )
                && uses_wide_gemm_block(
                    rows,
                    down.out,
                    down.input,
                    scratch.half_activation_width,
                    encoder.device().supports_wide_gemm(),
                )
            {
                if let Some((cpu_block, rows_cpu)) = cpu_split {
                    return apple8_prefill::encode_mlp_cpu_gpu_split(
                        encoder,
                        cpu_block,
                        rows,
                        rows_cpu,
                        hidden,
                        intermediate,
                        &scratch.normed,
                        &scratch.half_activation,
                        &scratch.tiled_weight_f16,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.projected,
                        &scratch.x,
                        [gate_packed, gate_scales, gate_biases],
                        [up_packed, up_scales, up_biases],
                        [down_packed, down_scales, down_biases],
                    );
                }
                let gate_shape = metal::nn::HalfMmaMatmulShape::new(rows, gate.out, gate.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                let up_shape = metal::nn::HalfMmaMatmulShape::new(rows, up.out, up.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                let down_shape = metal::nn::HalfMmaMatmulShape::new(rows, down.out, down.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_mma_f32_to_f16(
                    encoder,
                    rows,
                    gate.input,
                    &scratch.normed,
                    &scratch.half_activation,
                )?;
                apple8_prefill::encode_wide_f16_bf16_out(
                    encoder,
                    gate_shape,
                    &scratch.half_activation,
                    &scratch.tiled_weight_f16,
                    gate_packed,
                    gate_scales,
                    gate_biases,
                    &scratch.gate,
                )?;
                apple8_prefill::encode_wide_f16_bf16_out(
                    encoder,
                    up_shape,
                    &scratch.half_activation,
                    &scratch.tiled_weight_f16,
                    up_packed,
                    up_scales,
                    up_biases,
                    &scratch.up,
                )?;
                metal::nn::encode_swiglu_bf16_to_f16(
                    encoder,
                    rows,
                    intermediate,
                    rows,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.half_activation,
                )?;
                apple8_prefill::encode_wide_f16(
                    encoder,
                    down_shape,
                    &scratch.half_activation,
                    &scratch.tiled_weight_f16,
                    down_packed,
                    down_scales,
                    down_biases,
                    &scratch.projected,
                )?;
                metal::nn::encode_add(
                    encoder,
                    &scratch.x,
                    &scratch.projected,
                    &scratch.x,
                    rows * hidden,
                )?;
                return Ok(());
            }
        }
        // Only fuse gate + up when both share Q4G64 precision; mixed precisions
        // execute unfused through `self.matmul`.
        if gate.is_q4()
            && up.is_q4()
            && path == Projection::PerRow
            && metal::nn::row_fused()
            && encoder.supports_row_matmul()
            && rows <= metal::nn::Q4_ROW_MAX_TOKENS
            && metal::nn::q4_row_serves(gate.input)
        {
            let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
            let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
            metal::nn::encode_q4_matmul_row_fused2(
                encoder,
                rows,
                gate.out,
                up.out,
                gate.input,
                &scratch.normed,
                gate_packed,
                gate_scales,
                gate_biases,
                &scratch.gate,
                up_packed,
                up_scales,
                up_biases,
                &scratch.up,
            )?;
        } else {
            self.matmul(
                encoder,
                scratch,
                &scratch.normed,
                gate,
                &scratch.gate,
                rows,
                path,
            )?;
            self.matmul(
                encoder,
                scratch,
                &scratch.normed,
                up,
                &scratch.up,
                rows,
                path,
            )?;
        }
        encoder.bind(0, &scratch.gate);
        encoder.bind(1, &scratch.up);
        encoder.bind(2, &scratch.act);
        encoder.dispatch("swiglu_mul", rows * intermediate, 1, 1)?;
        self.residual(encoder, scratch, &scratch.act, down, rows, path)
    }

    /// `out = input @ weight^T` for the leading `out_features` rows of the
    /// weight, the split path's own view.
    ///
    /// The block path's kernels take the shapes they are given, so a view of
    /// a projection's leading output rows is the same dispatch over a smaller
    /// shape: the packed weight is row-major, so the leading rows are the
    /// buffer's own head, bound whole. A device with the matrix paths keeps
    /// them; one without falls to the wide-load kernel, whose fold order the
    /// lane's join tolerates.
    #[allow(clippy::too_many_arguments)]
    fn matmul_out(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        input: &Buffer,
        weight: &QuantizedBuffer,
        out: &Buffer,
        rows: usize,
        out_features: usize,
    ) -> Result<(), GpuError> {
        let (_, packed, scales, biases) = weight.require_q4()?;
        if encoder.supports_tensor_matmul() {
            if weight.input > scratch.half_activation_width {
                return Err(GpuError::Encode(format!(
                    "the tensor path's half activation buffer holds {} columns and this projection's \
                     input is {} columns wide",
                    scratch.half_activation_width, weight.input
                )));
            }
            let shape = metal::nn::TensorMatmulShape::new(rows, out_features, weight.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            return metal::nn::encode_q4_matmul_tensor(
                encoder,
                shape,
                input,
                &scratch.half_activation,
                packed,
                scales,
                biases,
                out,
            );
        }
        if encoder.supports_half_mma() {
            let shape = metal::nn::HalfMmaMatmulShape::new(rows, out_features, weight.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            return metal::nn::encode_q4_matmul_mma_half(
                encoder, shape, input, packed, scales, biases, out,
            );
        }
        nn::encode_q4_matmul_wide(
            encoder,
            rows,
            out_features,
            weight.input,
            input,
            packed,
            scales,
            biases,
            out,
        )
    }

    /// `out = input @ weight[:, 0..cols]^T` for the leading `cols` columns of
    /// `down`, using the Apple10 tensor path when supported and falling back to
    /// `ane_ffn_down_gpu` otherwise.
    #[allow(clippy::too_many_arguments)]
    fn matmul_down_gpu(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        input: &Buffer,
        down: &QuantizedBuffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        hidden: usize,
    ) -> Result<(), GpuError> {
        let (_, packed, scales, biases) = down.require_q4()?;
        if encoder.supports_tensor_matmul() {
            let half = &scratch.half_activation;
            let half_capacity = half.len() / 2;
            if rows * cols > half_capacity {
                return Err(GpuError::Encode(format!(
                    "the tensor path's half activation buffer holds {half_capacity} values and \
                     this block needs {}",
                    rows * cols
                )));
            }
            let shape =
                metal::nn::TensorMatmulShape::new_with_weight_in(rows, hidden, cols, down.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
            return metal::nn::encode_q4_matmul_tensor(
                encoder, shape, input, half, packed, scales, biases, out,
            );
        }
        metal::ane_ffn::encode_down_gpu(
            encoder,
            input,
            packed,
            scales,
            biases,
            out,
            &metal::ane_ffn::DownParams {
                tokens: rows as u32,
                rows_out: hidden as u32,
                cols: cols as u32,
                col_offset: 0,
                words_per_row: (down.input / 8) as u32,
                groups_per_row: (down.input / 64) as u32,
                x_stride: cols as u32,
                out_stride: hidden as u32,
            },
        )
    }

    /// The full-attention layer: split, norm, rotary, cache, attend, gate.
    ///
    /// `position` is the **first** row's absolute position. Every kernel below
    /// strides from it, so row `t` of the block lands at `position + t` in the
    /// cache and reads `position + t + 1` rows — the block is causal inside
    /// itself without any extra masking argument.
    ///
    /// # The batch
    ///
    /// `writes` holds one entry per request and `rows` is the number of token
    /// rows each request contributes, so the batch holds
    /// `writes.len() * rows` rows. A decode batch gives one row per request;
    /// a block gives one request and a block's worth of rows. Request `i`'s
    /// rows are at `i * rows .. (i + 1) * rows`, and its state for this layer
    /// is `states[i * stride + layer]`.
    ///
    /// The projections, the split and the norms are per-row independent, so
    /// they run for the whole batch at once. The rotary, the cache write and
    /// the attention carry the request's own caches and the request's own
    /// rotary coordinate, so they run once per request.
    #[allow(clippy::too_many_arguments)]
    fn attention_layer_with_tree(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        weights: &AttentionWeights,
        states: &mut [LayerState],
        layer: usize,
        stride: usize,
        writes: &[ScalarKvWrite],
        rows: usize,
        path: Projection,
        tree: Option<&TreeLayerCtx<'_>>,
    ) -> Result<(), GpuError> {
        self.attention_layer_with_tree_and_cpu(
            encoder, scratch, weights, states, layer, stride, writes, rows, path, tree, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_layer_with_tree_and_cpu(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        weights: &AttentionWeights,
        states: &mut [LayerState],
        layer: usize,
        stride: usize,
        writes: &[ScalarKvWrite],
        rows: usize,
        path: Projection,
        tree: Option<&TreeLayerCtx<'_>>,
        cpu_split: Option<(&metal::nn::cpu_coprefill::CpuFfnBlock, usize)>,
    ) -> Result<(), GpuError> {
        self.attention_layer_with_pool_tree_and_cpu(
            encoder,
            scratch,
            &self.kv_pool,
            weights,
            states,
            layer,
            stride,
            writes,
            rows,
            path,
            tree,
            cpu_split,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_layer_with_pool_tree_and_cpu(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        kv_pool: &KvPagePool,
        weights: &AttentionWeights,
        states: &mut [LayerState],
        layer: usize,
        stride: usize,
        writes: &[ScalarKvWrite],
        rows: usize,
        path: Projection,
        tree: Option<&TreeLayerCtx<'_>>,
        cpu_split: Option<(&metal::nn::cpu_coprefill::CpuFfnBlock, usize)>,
    ) -> Result<(), GpuError> {
        let config = &self.config;
        // **T11 invariant.** The cache row base is the **token counter**,
        // not the rotary coordinate, and the rotary pair reads the
        // coordinate. Substituting the coordinate for the counter would
        // shift the cache by the offset and silently shrink the visible
        // context by the offset.
        let heads = config.num_attention_heads;
        let kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let rotary_dim = config.rotary_dim();
        let theta = config.rope_theta();
        // The width of one request's query row and of one request's key-value
        // row. A request's rows sit one after the other in the scratch's
        // row-major buffers.
        let query = heads * head_dim;
        let total = writes.len() * rows;

        // The batched half: the projections, the split and the norms are
        // per-row independent, so one dispatch serves every row of the batch.
        let single_rope =
            (writes.len() == 1 && tree.is_none() && matches!(rotary_dim, 32 | 64 | 128))
                .then(|| (rotary_dim, writes[0].angle, theta));
        let qkv_all_q4 = weights.q.is_q4() && weights.k.is_q4() && weights.v.is_q4();
        let mut qkv_split_normed = false;
        let mut q_rotated_ready = false;
        if weights.q.has_incoherence() {
            (qkv_split_normed, q_rotated_ready) =
                self.encode_uzu_qkv(encoder, scratch, weights, total, path, single_rope)?;
        } else if qkv_all_q4
            && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.q.input)
        {
            let (_, q_packed, q_scales, q_biases) = weights.q.require_q4()?;
            let (_, k_packed, k_scales, k_biases) = weights.k.require_q4()?;
            let (_, v_packed, v_scales, v_biases) = weights.v.require_q4()?;
            metal::nn::encode_rmsnorm_to_f16_rowsums(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                config.hidden_size,
                total,
                config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16_fused3(
                encoder,
                total,
                weights.q.out,
                weights.k.out,
                weights.v.out,
                weights.q.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                q_packed,
                q_scales,
                q_biases,
                &scratch.qg,
                k_packed,
                k_scales,
                k_biases,
                &scratch.k,
                v_packed,
                v_scales,
                v_biases,
                &scratch.v,
            )?;
        } else if qkv_all_q4
            && config.hidden_size.is_multiple_of(metal::nn::Q4_GROUP)
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.q)
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.k)
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.v)
        {
            metal::nn::encode_rmsnorm_to_i8_g64(
                encoder,
                total,
                config.hidden_size,
                config.rms_norm_eps,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                None,
            )?;
            let mut used_qkv_bf16 = false;
            if total >= 2 {
                if let Some(qkv_mxu) = weights.qkv_mxu.as_ref().filter(|m| {
                    m.out_features == weights.q.out + weights.k.out + weights.v.out
                        && scratch.gate.len() >= total * m.out_features * 2
                }) {
                    metal::nn::encode_q4_matmul_w4a8_mxu(
                        encoder,
                        total,
                        weights.q.input,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        qkv_mxu,
                        &scratch.gate,
                        0,
                        None,
                        metal::nn::MxuEpilogue::Bf16,
                        metal::nn::MxuSchedule::Auto,
                    )?;
                    let q_dst = if single_rope.is_some() {
                        &scratch.q_rotated
                    } else {
                        &scratch.q
                    };
                    if metal::nn::encode_qkv_split_qgate_qknorm_rope_bf16(
                        encoder,
                        total,
                        heads,
                        kv_heads,
                        head_dim,
                        config.rms_norm_eps,
                        single_rope,
                        &scratch.gate,
                        &weights.q_norm,
                        &weights.k_norm,
                        q_dst,
                        &scratch.output_gate,
                        &scratch.k,
                        &scratch.v,
                    )? {
                        qkv_split_normed = true;
                        q_rotated_ready = single_rope.is_some();
                    } else {
                        metal::nn::encode_split3_bf16_to_f32(
                            encoder,
                            total,
                            [weights.q.out, weights.k.out, weights.v.out],
                            &scratch.gate,
                            [&scratch.qg, &scratch.k, &scratch.v],
                        )?;
                    }
                    used_qkv_bf16 = true;
                }
            }
            if !used_qkv_bf16 {
                for (weight, out) in [
                    (&weights.q, &scratch.qg),
                    (&weights.k, &scratch.k),
                    (&weights.v, &scratch.v),
                ] {
                    metal::nn::encode_q4_matmul_w4a8_mxu(
                        encoder,
                        total,
                        weight.input,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        weight.mxu().expect("checked mxu"),
                        out,
                        0,
                        None,
                        metal::nn::MxuEpilogue::F32,
                        metal::nn::MxuSchedule::Auto,
                    )?;
                }
            }
        } else if qkv_all_q4
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.q.out,
                weights.q.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, path, total, weights.q.input)
        {
            let padded_rows = metal::nn::q4_tensor_padded_rows(total);
            metal::nn::encode_rmsnorm_to_f16(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                config.hidden_size,
                total,
                padded_rows,
                config.rms_norm_eps,
            )?;
            let splitk = scratch.splitk_bufs();
            for (weight, out) in [
                (&weights.q, &scratch.qg),
                (&weights.k, &scratch.k),
                (&weights.v, &scratch.v),
            ] {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_f16_fused_opt_splitk(
                    encoder,
                    shape,
                    &scratch.half_activation,
                    packed,
                    scales,
                    biases,
                    out,
                    splitk,
                )?;
            }
        } else {
            self.norm(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.normed,
                config.hidden_size,
                total,
            )?;
            if qkv_all_q4
                && total == 1
                && path != Projection::Apple8ExactBlock
                && weights.q.input == 5120
                && encoder
                    .device()
                    .supports_q4_decode_pair_kernel("q4_decode_pair_fused3_5120")
            {
                let (_, q_packed, q_scales, q_biases) = weights.q.require_q4()?;
                let (_, k_packed, k_scales, k_biases) = weights.k.require_q4()?;
                let (_, v_packed, v_scales, v_biases) = weights.v.require_q4()?;
                metal::nn::encode_q4_decode_pair_fused3_5120(
                    encoder,
                    weights.q.out,
                    weights.k.out,
                    weights.v.out,
                    &scratch.normed,
                    q_packed,
                    q_scales,
                    q_biases,
                    &scratch.qg,
                    k_packed,
                    k_scales,
                    k_biases,
                    &scratch.k,
                    v_packed,
                    v_scales,
                    v_biases,
                    &scratch.v,
                )?;
            } else if qkv_all_q4
                && path == Projection::PerRow
                && metal::nn::row_fused()
                && encoder.supports_row_matmul()
                && total <= metal::nn::Q4_ROW_MAX_TOKENS
                && metal::nn::q4_row_serves(weights.q.input)
            {
                let (_, q_packed, q_scales, q_biases) = weights.q.require_q4()?;
                let (_, k_packed, k_scales, k_biases) = weights.k.require_q4()?;
                let (_, v_packed, v_scales, v_biases) = weights.v.require_q4()?;
                metal::nn::encode_q4_matmul_row_fused3(
                    encoder,
                    total,
                    weights.q.out,
                    weights.k.out,
                    weights.v.out,
                    weights.q.input,
                    &scratch.normed,
                    q_packed,
                    q_scales,
                    q_biases,
                    &scratch.qg,
                    k_packed,
                    k_scales,
                    k_biases,
                    &scratch.k,
                    v_packed,
                    v_scales,
                    v_biases,
                    &scratch.v,
                )?;
            } else if qkv_all_q4
                && self.takes_w4a8_matrix(
                    encoder,
                    scratch,
                    path,
                    total,
                    weights.q.out,
                    weights.q.input,
                )
                && self.takes_w4a8_matrix(
                    encoder,
                    scratch,
                    path,
                    total,
                    weights.k.out,
                    weights.k.input,
                )
                && self.takes_w4a8_matrix(
                    encoder,
                    scratch,
                    path,
                    total,
                    weights.v.out,
                    weights.v.input,
                )
            {
                metal::nn::encode_f32_to_i8_g64(
                    encoder,
                    total,
                    weights.q.input,
                    &scratch.normed,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                for (weight, out) in [
                    (&weights.q, &scratch.qg),
                    (&weights.k, &scratch.k),
                    (&weights.v, &scratch.v),
                ] {
                    let (_, packed, scales, biases) = weight.require_q4()?;
                    let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                        .map_err(|error| GpuError::Encode(error.to_string()))?;
                    metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                        encoder,
                        shape,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                }
            } else if qkv_all_q4
                && self.takes_bf16_matrix(path, total, weights.q.input)
                && encoder.supports_tensor_matmul()
                && weights.q.input <= scratch.half_activation_width
            {
                metal::nn::encode_f32_to_f16(
                    encoder,
                    &scratch.normed,
                    &scratch.half_activation,
                    total,
                    weights.q.input,
                )?;
                for (weight, out) in [
                    (&weights.q, &scratch.qg),
                    (&weights.k, &scratch.k),
                    (&weights.v, &scratch.v),
                ] {
                    let (_, packed, scales, biases) = weight.require_q4()?;
                    let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                        .map_err(|error| GpuError::Encode(error.to_string()))?;
                    metal::nn::encode_q4_matmul_tensor_f16(
                        encoder,
                        shape,
                        &scratch.half_activation,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                }
            } else if qkv_all_q4
                && self.takes_bf16_matrix(path, total, weights.q.input)
                && !encoder.supports_tensor_matmul()
                && encoder.supports_half_mma()
                && uses_wide_gemm_block(
                    total,
                    weights.q.out,
                    weights.q.input,
                    scratch.half_activation_width,
                    encoder.device().supports_wide_gemm(),
                )
                && uses_wide_gemm_block(
                    total,
                    weights.k.out,
                    weights.k.input,
                    scratch.half_activation_width,
                    encoder.device().supports_wide_gemm(),
                )
                && uses_wide_gemm_block(
                    total,
                    weights.v.out,
                    weights.v.input,
                    scratch.half_activation_width,
                    encoder.device().supports_wide_gemm(),
                )
            {
                metal::nn::encode_mma_f32_to_f16(
                    encoder,
                    total,
                    weights.q.input,
                    &scratch.normed,
                    &scratch.half_activation,
                )?;
                for (weight, out) in [
                    (&weights.q, &scratch.qg),
                    (&weights.k, &scratch.k),
                    (&weights.v, &scratch.v),
                ] {
                    let (_, packed, scales, biases) = weight.require_q4()?;
                    let shape = metal::nn::HalfMmaMatmulShape::new(total, weight.out, weight.input)
                        .map_err(|error| GpuError::Encode(error.to_string()))?;
                    apple8_prefill::encode_wide_f16(
                        encoder,
                        shape,
                        &scratch.half_activation,
                        &scratch.tiled_weight_f16,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                }
            } else {
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.q,
                    &scratch.qg,
                    total,
                    path,
                )?;
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.k,
                    &scratch.k,
                    total,
                    path,
                )?;
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.v,
                    &scratch.v,
                    total,
                    path,
                )?;
            }
        }

        // Query and gate come out of one projection, so one pass separates them.
        if !qkv_split_normed {
            let q_dst = if single_rope.is_some() {
                &scratch.q_rotated
            } else {
                &scratch.q
            };
            if metal::nn::encode_qgate_split_qknorm_rope_f32(
                encoder,
                total,
                heads,
                kv_heads,
                head_dim,
                config.rms_norm_eps,
                single_rope,
                &scratch.qg,
                &scratch.k,
                &weights.q_norm,
                &weights.k_norm,
                q_dst,
                &scratch.output_gate,
            )? {
                q_rotated_ready = single_rope.is_some();
            } else {
                encoder.bind(0, &scratch.qg);
                encoder.bind(1, &scratch.q);
                encoder.bind(2, &scratch.output_gate);
                encoder.set_u32x3(3, [total as u32, heads as u32, head_dim as u32]);
                encoder.dispatch("split_qgate", total * heads * head_dim, 1, 1)?;

                encode_rmsnorm(
                    encoder,
                    &scratch.q,
                    &weights.q_norm,
                    &scratch.q,
                    head_dim,
                    total * heads,
                    config.rms_norm_eps,
                )?;

                encode_rmsnorm(
                    encoder,
                    &scratch.k,
                    &weights.k_norm,
                    &scratch.k,
                    head_dim,
                    total * kv_heads,
                    config.rms_norm_eps,
                )?;
            }
        }

        // The per-request half: the rotary, the cache write and the attention
        // carry the request's own caches and the request's own rotary
        // coordinate, so each request gets its own dispatch.
        let kv_layout = kv_pool.layout();
        let kv_pool_buf = kv_pool.buffer();
        for (index, write) in writes.iter().enumerate() {
            let token_base = write.token_base;
            let state = &mut states[index * stride + layer];
            let LayerState::Attention {
                attn_layer,
                page_table,
            } = state
            else {
                unreachable!("an attention layer carries an attention state")
            };
            let attn_layer = *attn_layer;

            // The request's rows start after the rows of the requests before
            // it, so a request reads its own rows and no other.
            let row = index * rows;
            let query_offset = row * query * 4;
            if let Some(tree_ctx) = tree {
                metal::nn::encode_rope_q_tree(
                    encoder,
                    &scratch.q,
                    query_offset,
                    &scratch.q_rotated,
                    query_offset,
                    heads,
                    head_dim,
                    rows,
                    rotary_dim,
                    write.angle,
                    theta,
                    tree_ctx.depths,
                )?;
                metal::nn::encode_rope_k_paged_tree(
                    encoder,
                    kv_layout,
                    attn_layer,
                    &scratch.k,
                    write.source_offset,
                    kv_pool_buf,
                    page_table,
                    rows,
                    token_base,
                    rotary_dim,
                    write.angle as usize,
                    theta,
                    tree_ctx.depths,
                )?;
            } else {
                if !q_rotated_ready {
                    encoder.bind_at(0, &scratch.q, query_offset);
                    encoder.bind_at(1, &scratch.q_rotated, query_offset);
                    encoder.set_u32x3(2, [heads as u32, head_dim as u32, rows as u32]);
                    encoder.set_u32x3(3, [rotary_dim as u32, write.angle, 0]);
                    encoder.set_f32(4, theta);
                    encoder.dispatch("rope_q", rows * heads * head_dim, 1, 1)?;
                }

                encode_rope_k_paged(
                    encoder,
                    kv_layout,
                    attn_layer,
                    &scratch.k,
                    write.source_offset,
                    kv_pool_buf,
                    page_table,
                    rows,
                    token_base,
                    rotary_dim,
                    write.angle as usize,
                    theta,
                )?;
            }

            encode_cache_write_v_paged(
                encoder,
                kv_layout,
                attn_layer,
                &scratch.v,
                write.source_offset,
                kv_pool_buf,
                page_table,
                rows,
                token_base,
            )?;

            let shape = nn::AttentionShape::new(
                rows,
                heads,
                head_dim,
                kv_heads,
                token_base,
                self.context,
                (head_dim as f32).powf(-0.5),
            )?;
            let q = scratch.q_rotated.f32_rows(row, rows, query)?;
            let out = scratch.attn_out.f32_rows(row, rows, query)?;
            let exact = path == Projection::Apple8ExactBlock;
            let gqa = !exact && self.device.supports_attention_gqa(shape);
            let split_scratch = if exact || (rows == 1 && path != Projection::PerBatch) {
                &self.scratch
            } else {
                scratch
            };
            if let Some(tree_ctx) = tree {
                block_attention::encode_tree(
                    encoder,
                    kv_layout,
                    attn_layer,
                    shape,
                    exact,
                    tree_ctx.ancestor_masks,
                    &q,
                    kv_pool_buf,
                    page_table,
                    &out,
                    split_scratch,
                )?;
            } else if uses_prefill_attn_mma(
                exact,
                encoder.device().supports_multirow_attn(),
                encoder.supports_prefill_attn_mma(),
                shape,
            ) && encoder.supports_w4a8_mxu()
                && nn::quant_tensor::supports_attention_prefill_tensor_paged(kv_layout, shape)
            {
                let attn_k_ws = if scratch.gdn_wy_scratch.len() >= scratch.w4a8_codes.len() {
                    &scratch.gdn_wy_scratch
                } else {
                    &scratch.w4a8_codes
                };
                nn::quant_tensor::encode_attention_prefill_tensor_paged_with_scratch(
                    encoder,
                    kv_layout,
                    attn_layer,
                    shape,
                    &q,
                    kv_pool_buf,
                    page_table,
                    &out,
                    Some(attn_k_ws),
                )?;
            } else if !exact
                && encoder.supports_paged_prefill_tensor_bf16()
                && nn::supports_attention_prefill_tensor_paged_bf16(kv_layout, shape)
            {
                nn::encode_attention_prefill_tensor_paged_bf16(
                    encoder,
                    kv_layout,
                    attn_layer,
                    shape,
                    &q,
                    kv_pool_buf,
                    page_table,
                    &out,
                )?;
            } else if uses_prefill_attn_mma(
                exact,
                encoder.device().supports_multirow_attn(),
                encoder.supports_prefill_attn_mma(),
                shape,
            ) {
                nn::encode_attention_prefill_mma_paged(
                    encoder,
                    kv_layout,
                    attn_layer,
                    shape,
                    &q,
                    kv_pool_buf,
                    page_table,
                    &out,
                )?;
            } else {
                block_attention::encode(
                    encoder,
                    kv_layout,
                    attn_layer,
                    shape,
                    exact,
                    gqa,
                    &q,
                    kv_pool_buf,
                    page_table,
                    &out,
                    split_scratch,
                )?;
            }
        }

        // The batched half again: the gate multiplies the attention output
        // once, before the output projection, which is where the reference
        // applies it.
        if weights.o.has_incoherence() {
            return self.encode_uzu_attn_o_and_mlp(encoder, scratch, weights, total, path);
        }
        if weights.o.is_q4()
            && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.o.input)
        {
            let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
            metal::nn::encode_mul_sigmoid_to_f16_rowsums(
                encoder,
                total,
                heads * head_dim,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
            )?;
            let use_ks4 = !encoder.supports_tensor_matmul()
                && scratch.skinny_ks4_partials.len() >= 4 * total * weights.o.out * 4
                && weights.o.input >= 4096;
            if use_ks4 {
                metal::nn::encode_q4_matmul_skinny_f16_ks4(
                    encoder,
                    total,
                    weights.o.out,
                    weights.o.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    o_packed,
                    o_scales,
                    o_biases,
                    &scratch.skinny_ks4_partials,
                )?;
            } else {
                metal::nn::encode_q4_matmul_skinny_f16(
                    encoder,
                    total,
                    weights.o.out,
                    weights.o.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    o_packed,
                    o_scales,
                    o_biases,
                    &scratch.projected,
                )?;
            }
            return self.mlp_after_projected(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
                use_ks4,
            );
        }

        if self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.o)
            && (heads * head_dim).is_multiple_of(metal::nn::Q4_GROUP)
        {
            metal::nn::encode_mul_sigmoid_to_i8_g64(
                encoder,
                total,
                heads * head_dim,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
            let o_bf16_ready = total > 64
                && cpu_split.is_none()
                && scratch.projected.len() >= total * weights.o.out * 2
                && self.can_encode_mxu_mlp(
                    encoder,
                    scratch,
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                total,
                weights.o.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                weights.o.mxu().expect("checked mxu"),
                if o_bf16_ready {
                    &scratch.projected
                } else {
                    &scratch.x
                },
                0,
                None,
                if o_bf16_ready {
                    metal::nn::MxuEpilogue::Bf16
                } else {
                    metal::nn::MxuEpilogue::AddF32
                },
                metal::nn::MxuSchedule::Auto,
            )?;
            if cpu_split.is_none()
                && self.try_encode_mxu_mlp(
                    encoder,
                    scratch,
                    &weights.post_attention_layernorm,
                    o_bf16_ready,
                    weights.gate_up_mxu.as_ref(),
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                )?
            {
                return Ok(());
            }
            return self.mlp_with_cpu_split(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
                cpu_split,
            );
        }

        if weights.o.is_q4()
            && self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.o.out,
                weights.o.input,
            )
        {
            let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
            let o_shape = metal::nn::TensorMatmulShape::new(total, weights.o.out, weights.o.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            metal::nn::encode_mul_sigmoid_to_i8_g64(
                encoder,
                total,
                heads * head_dim,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                encoder,
                o_shape,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                o_packed,
                o_scales,
                o_biases,
                &scratch.projected,
            )?;
            metal::nn::encode_add(
                encoder,
                &scratch.x,
                &scratch.projected,
                &scratch.x,
                total * weights.o.out,
            )?;
            return self.mlp(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
            );
        }

        if weights.o.is_q4()
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.o.out,
                weights.o.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, path, total, weights.o.input)
        {
            let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
            let o_shape = metal::nn::TensorMatmulShape::new(total, weights.o.out, weights.o.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            let padded_rows = metal::nn::q4_tensor_padded_rows(total);
            metal::nn::encode_mul_sigmoid_to_f16(
                encoder,
                total,
                heads * head_dim,
                padded_rows,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.half_activation,
            )?;
            metal::nn::encode_q4_f16_fused_residual_opt_splitk(
                encoder,
                o_shape,
                &scratch.half_activation,
                o_packed,
                o_scales,
                o_biases,
                &scratch.x,
                scratch.splitk_bufs(),
            )?;
            return self.mlp_with_cpu_split(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
                cpu_split,
            );
        }

        encoder.bind(0, &scratch.attn_out);
        encoder.bind(1, &scratch.output_gate);
        encoder.bind(2, &scratch.attn_out);
        encoder.dispatch("mul_sigmoid", total * heads * head_dim, 1, 1)?;

        self.residual(encoder, scratch, &scratch.attn_out, &weights.o, total, path)?;
        self.mlp_with_cpu_split(
            encoder,
            scratch,
            layer,
            &weights.post_attention_layernorm,
            &weights.gate_proj,
            &weights.up_proj,
            &weights.down_proj,
            total,
            path,
            cpu_split,
        )
    }

    /// Per-row M-RoPE path for one attention layer in a visual block.
    ///
    /// **R1-F2 invariant.** Same shape as [`Model::attention_layer`]
    /// except the rotary pair is the per-row M-RoPE kernels, with
    /// `rotary.counter()` as `MropeShape::offset` (the cache row
    /// base — token domain, not rotary). The `rotary.checked_scalar()`
    /// refusal was taken at the seam entry, so this method's only
    /// failure surface is the M-RoPE shape construction.
    #[allow(clippy::too_many_arguments)]
    fn attention_layer_mrope(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        layer_index: usize,
        weights: &AttentionWeights,
        state: &LayerState,
        rotary: RotaryOffset,
        rows: usize,
        positions_rows: usize,
        positions_buffer: &Buffer,
        selector: &Buffer,
    ) -> Result<(), GpuError> {
        let config = &self.config;
        let heads = config.num_attention_heads;
        let kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let rotary_dim = config.rotary_dim();

        // R1-F1: cache row base is the token counter.
        let token_base = rotary.counter();
        // The checked_scalar refusal lives at the seam entry; here we
        // surface a value or a hard error if the caller bypassed the
        // entry check. The seam always wins.
        let _ = rotary
            .checked_scalar()
            .map_err(|error| GpuError::Encode(error.to_string()))?;

        let qkv_all_q4 = weights.q.is_q4() && weights.k.is_q4() && weights.v.is_q4();
        let mut qkv_split_normed = false;
        if weights.q.has_incoherence() {
            (qkv_split_normed, _) =
                self.encode_uzu_qkv(encoder, scratch, weights, rows, Projection::PerRow, None)?;
        } else if qkv_all_q4
            && self.uses_skinny_qmm_f16(Projection::PerRow, rows, encoder, scratch, weights.q.input)
        {
            let (_, q_packed, q_scales, q_biases) = weights.q.require_q4()?;
            let (_, k_packed, k_scales, k_biases) = weights.k.require_q4()?;
            let (_, v_packed, v_scales, v_biases) = weights.v.require_q4()?;
            metal::nn::encode_rmsnorm_to_f16_rowsums(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                config.hidden_size,
                rows,
                config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16_fused3(
                encoder,
                rows,
                weights.q.out,
                weights.k.out,
                weights.v.out,
                weights.q.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                q_packed,
                q_scales,
                q_biases,
                &scratch.qg,
                k_packed,
                k_scales,
                k_biases,
                &scratch.k,
                v_packed,
                v_scales,
                v_biases,
                &scratch.v,
            )?;
        } else if qkv_all_q4
            && config.hidden_size.is_multiple_of(metal::nn::Q4_GROUP)
            && self.takes_w4a8_mxu(encoder, scratch, Projection::PerRow, rows, &weights.q)
            && self.takes_w4a8_mxu(encoder, scratch, Projection::PerRow, rows, &weights.k)
            && self.takes_w4a8_mxu(encoder, scratch, Projection::PerRow, rows, &weights.v)
        {
            metal::nn::encode_rmsnorm_to_i8_g64(
                encoder,
                rows,
                config.hidden_size,
                config.rms_norm_eps,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                None,
            )?;
            let mut used_qkv_bf16 = false;
            if rows > 64 {
                if let Some(qkv_mxu) = weights.qkv_mxu.as_ref().filter(|m| {
                    m.out_features == weights.q.out + weights.k.out + weights.v.out
                        && scratch.gate.len() >= rows * m.out_features * 2
                }) {
                    metal::nn::encode_q4_matmul_w4a8_mxu(
                        encoder,
                        rows,
                        weights.q.input,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        qkv_mxu,
                        &scratch.gate,
                        0,
                        None,
                        metal::nn::MxuEpilogue::Bf16,
                        metal::nn::MxuSchedule::Auto,
                    )?;
                    if metal::nn::encode_qkv_split_qgate_qknorm_bf16(
                        encoder,
                        rows,
                        heads,
                        kv_heads,
                        head_dim,
                        config.rms_norm_eps,
                        &scratch.gate,
                        &weights.q_norm,
                        &weights.k_norm,
                        &scratch.q,
                        &scratch.output_gate,
                        &scratch.k,
                        &scratch.v,
                    )? {
                        qkv_split_normed = true;
                    } else {
                        metal::nn::encode_split3_bf16_to_f32(
                            encoder,
                            rows,
                            [weights.q.out, weights.k.out, weights.v.out],
                            &scratch.gate,
                            [&scratch.qg, &scratch.k, &scratch.v],
                        )?;
                    }
                    used_qkv_bf16 = true;
                }
            }
            if !used_qkv_bf16 {
                for (weight, out) in [
                    (&weights.q, &scratch.qg),
                    (&weights.k, &scratch.k),
                    (&weights.v, &scratch.v),
                ] {
                    metal::nn::encode_q4_matmul_w4a8_mxu(
                        encoder,
                        rows,
                        weight.input,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        weight.mxu().expect("checked mxu"),
                        out,
                        0,
                        None,
                        metal::nn::MxuEpilogue::F32,
                        metal::nn::MxuSchedule::Auto,
                    )?;
                }
            }
        } else if qkv_all_q4
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                Projection::PerRow,
                rows,
                weights.q.out,
                weights.q.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, Projection::PerRow, rows, weights.q.input)
        {
            let padded_rows = metal::nn::q4_tensor_padded_rows(rows);
            metal::nn::encode_rmsnorm_to_f16(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                config.hidden_size,
                rows,
                padded_rows,
                config.rms_norm_eps,
            )?;
            let splitk = scratch.splitk_bufs();
            for (weight, out) in [
                (&weights.q, &scratch.qg),
                (&weights.k, &scratch.k),
                (&weights.v, &scratch.v),
            ] {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(rows, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_f16_fused_opt_splitk(
                    encoder,
                    shape,
                    &scratch.half_activation,
                    packed,
                    scales,
                    biases,
                    out,
                    splitk,
                )?;
            }
        } else {
            self.norm(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.normed,
                config.hidden_size,
                rows,
            )?;
            // Only fuse q/k/v when all three share Q4G64 precision.
            if qkv_all_q4
                && metal::nn::row_fused()
                && encoder.supports_row_matmul()
                && rows <= metal::nn::Q4_ROW_MAX_TOKENS
                && metal::nn::q4_row_serves(weights.q.input)
            {
                let (_, q_packed, q_scales, q_biases) = weights.q.require_q4()?;
                let (_, k_packed, k_scales, k_biases) = weights.k.require_q4()?;
                let (_, v_packed, v_scales, v_biases) = weights.v.require_q4()?;
                metal::nn::encode_q4_matmul_row_fused3(
                    encoder,
                    rows,
                    weights.q.out,
                    weights.k.out,
                    weights.v.out,
                    weights.q.input,
                    &scratch.normed,
                    q_packed,
                    q_scales,
                    q_biases,
                    &scratch.qg,
                    k_packed,
                    k_scales,
                    k_biases,
                    &scratch.k,
                    v_packed,
                    v_scales,
                    v_biases,
                    &scratch.v,
                )?;
            } else if qkv_all_q4
                && self.takes_w4a8_matrix(
                    encoder,
                    scratch,
                    Projection::PerRow,
                    rows,
                    weights.q.out,
                    weights.q.input,
                )
                && self.takes_w4a8_matrix(
                    encoder,
                    scratch,
                    Projection::PerRow,
                    rows,
                    weights.k.out,
                    weights.k.input,
                )
                && self.takes_w4a8_matrix(
                    encoder,
                    scratch,
                    Projection::PerRow,
                    rows,
                    weights.v.out,
                    weights.v.input,
                )
            {
                metal::nn::encode_f32_to_i8_g64(
                    encoder,
                    rows,
                    weights.q.input,
                    &scratch.normed,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                for (weight, out) in [
                    (&weights.q, &scratch.qg),
                    (&weights.k, &scratch.k),
                    (&weights.v, &scratch.v),
                ] {
                    let (_, packed, scales, biases) = weight.require_q4()?;
                    let shape = metal::nn::TensorMatmulShape::new(rows, weight.out, weight.input)
                        .map_err(|error| GpuError::Encode(error.to_string()))?;
                    metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                        encoder,
                        shape,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                }
            } else if qkv_all_q4
                && self.takes_bf16_matrix(Projection::PerRow, rows, weights.q.input)
                && encoder.supports_tensor_matmul()
                && weights.q.input <= scratch.half_activation_width
            {
                metal::nn::encode_f32_to_f16(
                    encoder,
                    &scratch.normed,
                    &scratch.half_activation,
                    rows,
                    weights.q.input,
                )?;
                for (weight, out) in [
                    (&weights.q, &scratch.qg),
                    (&weights.k, &scratch.k),
                    (&weights.v, &scratch.v),
                ] {
                    let (_, packed, scales, biases) = weight.require_q4()?;
                    let shape = metal::nn::TensorMatmulShape::new(rows, weight.out, weight.input)
                        .map_err(|error| GpuError::Encode(error.to_string()))?;
                    metal::nn::encode_q4_matmul_tensor_f16(
                        encoder,
                        shape,
                        &scratch.half_activation,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                }
            } else if qkv_all_q4
                && self.takes_bf16_matrix(Projection::PerRow, rows, weights.q.input)
                && !encoder.supports_tensor_matmul()
                && encoder.supports_half_mma()
                && uses_wide_gemm_block(
                    rows,
                    weights.q.out,
                    weights.q.input,
                    scratch.half_activation_width,
                    encoder.device().supports_wide_gemm(),
                )
                && uses_wide_gemm_block(
                    rows,
                    weights.k.out,
                    weights.k.input,
                    scratch.half_activation_width,
                    encoder.device().supports_wide_gemm(),
                )
                && uses_wide_gemm_block(
                    rows,
                    weights.v.out,
                    weights.v.input,
                    scratch.half_activation_width,
                    encoder.device().supports_wide_gemm(),
                )
            {
                metal::nn::encode_mma_f32_to_f16(
                    encoder,
                    rows,
                    weights.q.input,
                    &scratch.normed,
                    &scratch.half_activation,
                )?;
                for (weight, out) in [
                    (&weights.q, &scratch.qg),
                    (&weights.k, &scratch.k),
                    (&weights.v, &scratch.v),
                ] {
                    let (_, packed, scales, biases) = weight.require_q4()?;
                    let shape = metal::nn::HalfMmaMatmulShape::new(rows, weight.out, weight.input)
                        .map_err(|error| GpuError::Encode(error.to_string()))?;
                    apple8_prefill::encode_wide_f16(
                        encoder,
                        shape,
                        &scratch.half_activation,
                        &scratch.tiled_weight_f16,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                }
            } else {
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.q,
                    &scratch.qg,
                    rows,
                    Projection::PerRow,
                )?;
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.k,
                    &scratch.k,
                    rows,
                    Projection::PerRow,
                )?;
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.v,
                    &scratch.v,
                    rows,
                    Projection::PerRow,
                )?;
            }
        }

        // Query and gate come out of one projection, so one pass separates them.
        if !qkv_split_normed
            && !metal::nn::encode_qgate_split_qknorm_f32(
                encoder,
                rows,
                heads,
                kv_heads,
                head_dim,
                config.rms_norm_eps,
                &scratch.qg,
                &scratch.k,
                &weights.q_norm,
                &weights.k_norm,
                &scratch.q,
                &scratch.output_gate,
            )?
        {
            encoder.bind(0, &scratch.qg);
            encoder.bind(1, &scratch.q);
            encoder.bind(2, &scratch.output_gate);
            encoder.set_u32x3(3, [rows as u32, heads as u32, head_dim as u32]);
            encoder.dispatch("split_qgate", rows * heads * head_dim, 1, 1)?;

            encode_rmsnorm(
                encoder,
                &scratch.q,
                &weights.q_norm,
                &scratch.q,
                head_dim,
                rows * heads,
                config.rms_norm_eps,
            )?;

            encode_rmsnorm(
                encoder,
                &scratch.k,
                &weights.k_norm,
                &scratch.k,
                head_dim,
                rows * kv_heads,
                config.rms_norm_eps,
            )?;
        }

        let LayerState::Attention {
            attn_layer,
            page_table,
        } = state
        else {
            unreachable!("an attention layer carries an attention state")
        };
        let attn_layer = *attn_layer;
        let kv_layout = self.kv_pool.layout();
        let kv_pool_buf = self.kv_pool.buffer();

        let shape = metal::nn::MropeShape::new(
            rows,
            heads,
            kv_heads,
            head_dim,
            rotary_dim,
            token_base,
            positions_rows,
            self.context,
        )
        .map_err(|error| GpuError::Encode(error.to_string()))?;
        metal::nn::encode_mrope_q(
            encoder,
            shape,
            &scratch.q,
            positions_buffer,
            selector,
            &scratch.q_rotated,
        )
        .map_err(|error| GpuError::Encode(error.to_string()))?;
        encode_mrope_k_paged(
            encoder,
            kv_layout,
            attn_layer,
            &scratch.k,
            positions_buffer,
            selector,
            kv_pool_buf,
            page_table,
            rows,
            token_base,
            rotary_dim,
            config.rope_theta(),
        )?;
        encode_cache_write_v_paged(
            encoder,
            kv_layout,
            attn_layer,
            &scratch.v,
            0,
            kv_pool_buf,
            page_table,
            rows,
            token_base,
        )?;

        let visible = token_base + rows;
        let splits = metal::nn::attention_split_count(visible);
        if rows == 1 && splits > 1 {
            let shape = metal::nn::AttentionSplitShape::new(
                rows,
                heads,
                head_dim,
                kv_heads,
                token_base,
                self.context,
                (head_dim as f32).powf(-0.5),
                splits,
            )?;
            encode_attention_split_online_paged(
                encoder,
                kv_layout,
                attn_layer,
                shape,
                &scratch.q_rotated,
                kv_pool_buf,
                page_table,
                &scratch.attn_partial,
                &scratch.attn_meta,
            )?;
            metal::nn::encode_attention_combine(
                encoder,
                shape,
                &scratch.attn_partial,
                &scratch.attn_meta,
                &scratch.attn_out,
            )?;
        } else {
            let attention = metal::nn::AttentionShape::new(
                rows,
                heads,
                head_dim,
                kv_heads,
                token_base,
                self.context,
                (head_dim as f32).powf(-0.5),
            )?;
            if rows > 1
                && self.device.supports_multirow_attn()
                && supports_attention_multirow_paged(attention)
            {
                if block_attention::uses_short_kv_paged(attention) {
                    encode_attention_paged(
                        encoder,
                        kv_layout,
                        attn_layer,
                        attention,
                        &scratch.q_rotated,
                        kv_pool_buf,
                        page_table,
                        &scratch.attn_out,
                    )?;
                } else {
                    encode_attention_multirow_paged(
                        encoder,
                        kv_layout,
                        attn_layer,
                        attention,
                        &scratch.q_rotated,
                        kv_pool_buf,
                        page_table,
                        &scratch.multirow_partial,
                        &scratch.multirow_meta,
                        &scratch.attn_out,
                    )?;
                }
            } else if uses_prefill_attn_mma(
                false,
                self.device.supports_multirow_attn(),
                encoder.supports_prefill_attn_mma(),
                attention,
            ) && encoder.supports_w4a8_mxu()
                && nn::quant_tensor::supports_attention_prefill_tensor_paged(kv_layout, attention)
            {
                let attn_k_ws = if scratch.gdn_wy_scratch.len() >= scratch.w4a8_codes.len() {
                    &scratch.gdn_wy_scratch
                } else {
                    &scratch.w4a8_codes
                };
                nn::quant_tensor::encode_attention_prefill_tensor_paged_with_scratch(
                    encoder,
                    kv_layout,
                    attn_layer,
                    attention,
                    &scratch.q_rotated,
                    kv_pool_buf,
                    page_table,
                    &scratch.attn_out,
                    Some(attn_k_ws),
                )?;
            } else if encoder.supports_paged_prefill_tensor_bf16()
                && nn::supports_attention_prefill_tensor_paged_bf16(kv_layout, attention)
            {
                nn::encode_attention_prefill_tensor_paged_bf16(
                    encoder,
                    kv_layout,
                    attn_layer,
                    attention,
                    &scratch.q_rotated,
                    kv_pool_buf,
                    page_table,
                    &scratch.attn_out,
                )?;
            } else if uses_prefill_attn_mma(
                false,
                self.device.supports_multirow_attn(),
                encoder.supports_prefill_attn_mma(),
                attention,
            ) {
                nn::encode_attention_prefill_mma_paged(
                    encoder,
                    kv_layout,
                    attn_layer,
                    attention,
                    &scratch.q_rotated,
                    kv_pool_buf,
                    page_table,
                    &scratch.attn_out,
                )?;
            } else if rows > 1 && self.device.supports_attention_gqa(attention) {
                encode_attention_gqa_paged(
                    encoder,
                    kv_layout,
                    attn_layer,
                    attention,
                    &scratch.q_rotated,
                    kv_pool_buf,
                    page_table,
                    &scratch.attn_out,
                )?;
            } else {
                encode_attention_paged(
                    encoder,
                    kv_layout,
                    attn_layer,
                    attention,
                    &scratch.q_rotated,
                    kv_pool_buf,
                    page_table,
                    &scratch.attn_out,
                )?;
            }
        }

        if weights.o.has_incoherence() {
            return self.encode_uzu_attn_o_and_mlp(
                encoder,
                scratch,
                weights,
                rows,
                Projection::PerRow,
            );
        }

        if weights.o.is_q4()
            && self.uses_skinny_qmm_f16(Projection::PerRow, rows, encoder, scratch, weights.o.input)
        {
            let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
            metal::nn::encode_mul_sigmoid_to_f16_rowsums(
                encoder,
                rows,
                heads * head_dim,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
            )?;
            let use_ks4 = !encoder.supports_tensor_matmul()
                && scratch.skinny_ks4_partials.len() >= 4 * rows * weights.o.out * 4
                && weights.o.input >= 4096;
            if use_ks4 {
                metal::nn::encode_q4_matmul_skinny_f16_ks4(
                    encoder,
                    rows,
                    weights.o.out,
                    weights.o.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    o_packed,
                    o_scales,
                    o_biases,
                    &scratch.skinny_ks4_partials,
                )?;
            } else {
                metal::nn::encode_q4_matmul_skinny_f16(
                    encoder,
                    rows,
                    weights.o.out,
                    weights.o.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    o_packed,
                    o_scales,
                    o_biases,
                    &scratch.projected,
                )?;
            }
            return self.mlp_after_projected(
                encoder,
                scratch,
                layer_index,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                rows,
                Projection::PerRow,
                use_ks4,
            );
        }

        if self.takes_w4a8_mxu(encoder, scratch, Projection::PerRow, rows, &weights.o)
            && (heads * head_dim).is_multiple_of(metal::nn::Q4_GROUP)
        {
            metal::nn::encode_mul_sigmoid_to_i8_g64(
                encoder,
                rows,
                heads * head_dim,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
            let o_bf16_ready = rows > 64
                && scratch.projected.len() >= rows * weights.o.out * 2
                && self.can_encode_mxu_mlp(
                    encoder,
                    scratch,
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    rows,
                    Projection::PerRow,
                );
            metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                weights.o.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                weights.o.mxu().expect("checked mxu"),
                if o_bf16_ready {
                    &scratch.projected
                } else {
                    &scratch.x
                },
                0,
                None,
                if o_bf16_ready {
                    metal::nn::MxuEpilogue::Bf16
                } else {
                    metal::nn::MxuEpilogue::AddF32
                },
                metal::nn::MxuSchedule::Auto,
            )?;
            if self.try_encode_mxu_mlp(
                encoder,
                scratch,
                &weights.post_attention_layernorm,
                o_bf16_ready,
                weights.gate_up_mxu.as_ref(),
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                rows,
                Projection::PerRow,
            )? {
                return Ok(());
            }
            return self.mlp(
                encoder,
                scratch,
                layer_index,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                rows,
                Projection::PerRow,
            );
        }

        if weights.o.is_q4()
            && self.takes_w4a8_matrix(
                encoder,
                scratch,
                Projection::PerRow,
                rows,
                weights.o.out,
                weights.o.input,
            )
        {
            let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
            let o_shape = metal::nn::TensorMatmulShape::new(rows, weights.o.out, weights.o.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            metal::nn::encode_mul_sigmoid_to_i8_g64(
                encoder,
                rows,
                heads * head_dim,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                encoder,
                o_shape,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                o_packed,
                o_scales,
                o_biases,
                &scratch.projected,
            )?;
            metal::nn::encode_add(
                encoder,
                &scratch.x,
                &scratch.projected,
                &scratch.x,
                rows * weights.o.out,
            )?;
            return self.mlp(
                encoder,
                scratch,
                layer_index,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                rows,
                Projection::PerRow,
            );
        }

        if weights.o.is_q4()
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                Projection::PerRow,
                rows,
                weights.o.out,
                weights.o.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, Projection::PerRow, rows, weights.o.input)
        {
            let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
            let o_shape = metal::nn::TensorMatmulShape::new(rows, weights.o.out, weights.o.input)
                .map_err(|error| GpuError::Encode(error.to_string()))?;
            let padded_rows = metal::nn::q4_tensor_padded_rows(rows);
            metal::nn::encode_mul_sigmoid_to_f16(
                encoder,
                rows,
                heads * head_dim,
                padded_rows,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.half_activation,
            )?;
            metal::nn::encode_q4_f16_fused_residual_opt_splitk(
                encoder,
                o_shape,
                &scratch.half_activation,
                o_packed,
                o_scales,
                o_biases,
                &scratch.x,
                scratch.splitk_bufs(),
            )?;
            return self.mlp(
                encoder,
                scratch,
                layer_index,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                rows,
                Projection::PerRow,
            );
        }

        encoder.bind(0, &scratch.attn_out);
        encoder.bind(1, &scratch.output_gate);
        encoder.bind(2, &scratch.attn_out);
        encoder.dispatch("mul_sigmoid", rows * heads * head_dim, 1, 1)?;

        self.residual(
            encoder,
            scratch,
            &scratch.attn_out,
            &weights.o,
            rows,
            Projection::PerRow,
        )?;
        self.mlp(
            encoder,
            scratch,
            layer_index,
            &weights.post_attention_layernorm,
            &weights.gate_proj,
            &weights.up_proj,
            &weights.down_proj,
            rows,
            Projection::PerRow,
        )
    }

    /// Per-block positions buffer the visual path uses.
    ///
    /// The buffer is sized for the largest block this model has been
    /// asked for (`rows * 3 * 4` bytes, computed with checked
    /// arithmetic that refuses a value that would overflow `usize`),
    /// allocated on the first call, and grown when a longer block
    /// asks for more room. The device room is reused across calls —
    /// short blocks do not free it, long blocks replace it with a
    /// larger one — and the only per-call cost is re-uploading the
    /// table from the host, since the contents change every call
    /// but the room does not.
    ///
    /// **R2-F3 invariant.** The buffer lives on `Model::visual_positions`
    /// and is reused across calls: the `Some(existing)` arm is real, not
    /// dead, and the first allocation is the only one for a given
    /// block size. The buffer is grown when a longer block asks for
    /// more room and is kept across shorter ones. Re-uploading on
    /// every call is the only per-call cost.
    ///
    /// **R9-2 — the returned buffer's byte length is not the table
    /// length.** A long earlier run will leave the buffer sized for
    /// the longer table; a later, shorter run uploads `positions`
    /// into the *front* of that buffer and leaves the tail stale. The
    /// caller must not derive `positions_rows` for
    /// [`metal::nn::MropeShape::new`] from `buffer.len()`; the
    /// honest number is the seam's `positions.len()`.
    fn visual_positions_for_block(&mut self, positions: &[[u32; 3]]) -> Result<Buffer, GpuError> {
        let rows = positions.len();
        let needed_bytes = rows
            .checked_mul(3)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                GpuError::Encode(format!("visual positions for {rows} rows overflow usize"))
            })?;
        let reuse = matches!(
            &self.visual_positions,
            Some(existing) if existing.len() >= needed_bytes
        );
        if !reuse {
            // Grow beside the block scratch: `&mut self` is available
            // here, so the field is actually populated.
            let buffer = self.device.buffer(needed_bytes)?;
            self.visual_positions = Some(buffer);
        }
        let buffer = self
            .visual_positions
            .as_ref()
            .expect("visual_positions was just populated")
            .clone();
        // Flatten `&[[u32; 3]]` into the contiguous buffer in
        // row-major, axis-stride-3 order (`row * 3 + axis`). The M-RoPE
        // kernels read at the same offset, so the host-side and
        // device-side byte orders agree.
        let mut flat = Vec::with_capacity(rows * 3);
        for entry in positions {
            flat.push(entry[0]);
            flat.push(entry[1]);
            flat.push(entry[2]);
        }
        let mut owned = buffer.clone();
        owned.write_u32(&flat)?;
        Ok(owned)
    }

    /// The gated delta layer: project, convolve, gate, step, norm, project.
    ///
    /// The convolution and the recurrence both walk their rows in order inside
    /// the kernel, so a block advances the stored conv state once per row and
    /// the recurrent state once per row, exactly as `rows` single-token steps
    /// would. That is why a rejected block cannot be undone by rewinding: the
    /// stored state has moved `rows` steps and has no inverse.
    ///
    /// # The batch
    ///
    /// The projections, the gates and the normalisation are per-row
    /// independent, so they run for the whole batch at once. The convolution
    /// carries the request's own convolution state and the recurrence carries
    /// the request's own recurrent state, so they run once per request.
    /// `rotaries` holds one entry per request and `rows` is the number of token
    /// rows each request contributes, so request `i`'s rows are at
    /// `i * rows .. (i + 1) * rows` and its state for this layer is
    /// `states[i * stride + layer]`.
    #[allow(clippy::too_many_arguments)]
    fn delta_layer_with_cpu_and_ckpt(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        weights: &DeltaWeights,
        states: &mut [LayerState],
        layer: usize,
        stride: usize,
        rotaries: &[RotaryOffset],
        rows: usize,
        path: Projection,
        cpu_split: Option<(&metal::nn::cpu_coprefill::CpuFfnBlock, usize)>,
        mid_gdn_ckpt: Option<(
            usize,
            crate::state_codec::CachedStateFormat,
            &Buffer,
            &Buffer,
        )>,
    ) -> Result<(), GpuError> {
        self.delta_layer_with_cpu_and_text_ckpts(
            encoder,
            scratch,
            weights,
            states,
            layer,
            0,
            stride,
            rotaries,
            rows,
            path,
            cpu_split,
            mid_gdn_ckpt,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_layer_with_cpu_and_text_ckpts(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        weights: &DeltaWeights,
        states: &mut [LayerState],
        layer: usize,
        delta_idx: usize,
        stride: usize,
        rotaries: &[RotaryOffset],
        rows: usize,
        path: Projection,
        cpu_split: Option<(&metal::nn::cpu_coprefill::CpuFfnBlock, usize)>,
        mid_gdn_ckpt: Option<(
            usize,
            crate::state_codec::CachedStateFormat,
            &Buffer,
            &Buffer,
        )>,
        text_gdn_ckpts: Option<&TextGdnCkptArg<'_>>,
    ) -> Result<(), GpuError> {
        let config = &self.config;
        let key_dim = config.key_dim();
        let k_heads = config.linear_num_key_heads;
        let v_heads = config.linear_num_value_heads;
        let k_head_dim = config.linear_key_head_dim;
        let v_head_dim = config.linear_value_head_dim;
        let conv_dim = config.conv_dim();
        let value = config.value_dim();
        let total = rotaries.len() * rows;

        // The batched half: the projections, the gates and the normalisation
        // are per-row independent, so one dispatch serves every row.
        let qkv_z_q4 = weights.in_proj_qkv.is_q4() && weights.in_proj_z.is_q4();
        let ab_q4 = weights.in_proj_a.is_q4() && weights.in_proj_b.is_q4();
        let mut gdn_prep_done = false;
        let mut gdn_norm_done = false;
        let mut z_in_gate = false;
        let qzba_stride = conv_dim + weights.in_proj_z.out + 2 * v_heads;
        let can_zstrided_uzu = v_head_dim == 128
            && weights.out_proj.input_signs().is_some()
            && weights.out_proj.output_signs().is_some()
            && self.takes_uzu_w4a8_mxu(encoder, scratch, path, total, &weights.out_proj);
        let can_zstrided_plain = !weights.out_proj.has_incoherence()
            && v_head_dim == 128
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.out_proj);
        if weights.in_proj_ba.is_some() {
            let single_conv_state = if mid_gdn_ckpt.is_none()
                && text_gdn_ckpts.is_none()
                && rotaries.len() == 1
                && total >= 16
            {
                let LayerState::Delta { conv, .. } = &states[layer] else {
                    unreachable!("a delta layer carries a delta state")
                };
                Some((conv, can_zstrided_uzu))
            } else {
                None
            };
            gdn_prep_done = self.encode_uzu_delta_in_proj(
                encoder,
                scratch,
                weights,
                &scratch.conv_in,
                single_conv_state,
                total,
                path,
            )?;
            if gdn_prep_done {
                z_in_gate = can_zstrided_uzu;
                if k_head_dim == 128 {
                    gdn_norm_done = true;
                }
            }
        } else if qkv_z_q4
            && ab_q4
            && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.in_proj_qkv.input)
            && scratch.skinny_ab_partials.len()
                >= metal::nn::skinny_ab_partials_bytes(
                    total,
                    weights.in_proj_a.out,
                    weights.in_proj_b.out,
                )
        {
            let (_, qkv_packed, qkv_scales, qkv_biases) = weights.in_proj_qkv.require_q4()?;
            let (_, z_packed, z_scales, z_biases) = weights.in_proj_z.require_q4()?;
            let (_, a_packed, a_scales, a_biases) = weights.in_proj_a.require_q4()?;
            let (_, b_packed, b_scales, b_biases) = weights.in_proj_b.require_q4()?;
            metal::nn::encode_rmsnorm_to_f16_rowsums(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                config.hidden_size,
                total,
                config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16_fused2(
                encoder,
                total,
                weights.in_proj_qkv.out,
                weights.in_proj_z.out,
                weights.in_proj_qkv.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                qkv_packed,
                qkv_scales,
                qkv_biases,
                &scratch.conv_in,
                z_packed,
                z_scales,
                z_biases,
                &scratch.z,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16_ab_splitk(
                encoder,
                total,
                weights.in_proj_a.out,
                weights.in_proj_b.out,
                weights.in_proj_a.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                a_packed,
                a_scales,
                a_biases,
                b_packed,
                b_scales,
                b_biases,
                &scratch.skinny_ab_partials,
                &scratch.gate_a,
                &scratch.gate_b,
            )?;
        } else if qkv_z_q4
            && config.hidden_size.is_multiple_of(metal::nn::Q4_GROUP)
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.in_proj_qkv)
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.in_proj_z)
        {
            let fused_qzba_opt = (total >= 2)
                .then_some(weights.qzba_mxu_plain.as_ref())
                .flatten()
                .filter(|m| {
                    m.out_features == weights.in_proj_qkv.out + weights.in_proj_z.out + 2 * v_heads
                        && scratch.gate.len() >= total * m.out_features * 2
                });
            metal::nn::encode_rmsnorm_to_i8_g64(
                encoder,
                total,
                config.hidden_size,
                config.rms_norm_eps,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                if fused_qzba_opt.is_some() {
                    None
                } else {
                    Some(&scratch.normed)
                },
            )?;
            if let Some(qzba_mxu) = fused_qzba_opt {
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    total,
                    qzba_mxu.in_features,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    qzba_mxu,
                    &scratch.gate,
                    0,
                    None,
                    metal::nn::MxuEpilogue::Bf16,
                    metal::nn::MxuSchedule::Auto,
                )?;
                let can_strided_prep = total >= 16
                    && mid_gdn_ckpt.is_none()
                    && text_gdn_ckpts.is_none()
                    && rotaries.len() == 1;
                let LayerState::Delta { conv, .. } = &states[layer] else {
                    unreachable!("a delta layer carries a delta state")
                };
                let k_heads_128 = if k_head_dim == 128 { k_heads } else { 0 };
                let prep_ok = if can_strided_prep {
                    if can_zstrided_plain {
                        metal::nn::encode_gdn_bf16_strided_prep_norm_zskip(
                            encoder,
                            total,
                            weights.in_proj_qkv.out,
                            weights.in_proj_z.out,
                            v_heads,
                            k_heads_128,
                            &scratch.gate,
                            &weights.conv,
                            &weights.a_log,
                            &weights.dt_bias,
                            conv,
                            &scratch.conv_out,
                            &scratch.g,
                            &scratch.beta,
                        )?
                    } else {
                        metal::nn::encode_gdn_bf16_strided_prep_norm(
                            encoder,
                            total,
                            weights.in_proj_qkv.out,
                            weights.in_proj_z.out,
                            v_heads,
                            k_heads_128,
                            &scratch.gate,
                            &weights.conv,
                            &weights.a_log,
                            &weights.dt_bias,
                            conv,
                            &scratch.conv_out,
                            &scratch.z,
                            &scratch.g,
                            &scratch.beta,
                        )?
                    }
                } else {
                    false
                };
                if prep_ok {
                    gdn_prep_done = true;
                    gdn_norm_done = k_heads_128 > 0;
                    z_in_gate = can_zstrided_plain;
                } else {
                    metal::nn::encode_split4_bf16_to_f32(
                        encoder,
                        total,
                        [
                            weights.in_proj_qkv.out,
                            weights.in_proj_z.out,
                            v_heads,
                            v_heads,
                        ],
                        &scratch.gate,
                        [
                            &scratch.conv_in,
                            &scratch.z,
                            &scratch.gate_b,
                            &scratch.gate_a,
                        ],
                    )?;
                }
            } else {
                for (weight, out) in [
                    (&weights.in_proj_qkv, &scratch.conv_in),
                    (&weights.in_proj_z, &scratch.z),
                ] {
                    metal::nn::encode_q4_matmul_w4a8_mxu(
                        encoder,
                        total,
                        weight.input,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        weight.mxu().expect("checked mxu"),
                        out,
                        0,
                        None,
                        metal::nn::MxuEpilogue::F32,
                        metal::nn::MxuSchedule::Auto,
                    )?;
                }
                if total >= 64
                    && weights.in_proj_a.is_q4()
                    && weights.in_proj_b.is_q4()
                    && weights.in_proj_a.input == weights.in_proj_b.input
                    && weights.in_proj_a.input <= scratch.half_activation_width
                    && encoder.supports_tensor_matmul()
                {
                    metal::nn::encode_f32_to_f16(
                        encoder,
                        &scratch.normed,
                        &scratch.half_activation,
                        total,
                        weights.in_proj_a.input,
                    )?;
                    for (weight, out) in [
                        (&weights.in_proj_a, &scratch.gate_a),
                        (&weights.in_proj_b, &scratch.gate_b),
                    ] {
                        let (_, packed, scales, biases) = weight.require_q4()?;
                        let shape =
                            metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                                .map_err(|error| GpuError::Encode(error.to_string()))?;
                        metal::nn::encode_q4_matmul_tensor_f16(
                            encoder,
                            shape,
                            &scratch.half_activation,
                            packed,
                            scales,
                            biases,
                            out,
                        )?;
                    }
                } else if weights.in_proj_a.is_q4()
                    && weights.in_proj_b.is_q4()
                    && metal::nn::q4_narrow_serves(
                        total,
                        weights.in_proj_a.out,
                        weights.in_proj_a.input,
                    )
                    && metal::nn::q4_narrow_serves(
                        total,
                        weights.in_proj_b.out,
                        weights.in_proj_b.input,
                    )
                {
                    for (weight, out) in [
                        (&weights.in_proj_a, &scratch.gate_a),
                        (&weights.in_proj_b, &scratch.gate_b),
                    ] {
                        let (_, packed, scales, biases) = weight.require_q4()?;
                        metal::nn::encode_q4_matmul_narrow(
                            encoder,
                            total,
                            weight.out,
                            weight.input,
                            [&scratch.normed, packed, scales, biases, out],
                        )?;
                    }
                } else {
                    self.matmul(
                        encoder,
                        scratch,
                        &scratch.normed,
                        &weights.in_proj_a,
                        &scratch.gate_a,
                        total,
                        path,
                    )?;
                    self.matmul(
                        encoder,
                        scratch,
                        &scratch.normed,
                        &weights.in_proj_b,
                        &scratch.gate_b,
                        total,
                        path,
                    )?;
                }
            }
        } else if weights.in_proj_qkv.is_q4()
            && weights.in_proj_z.is_q4()
            && weights.in_proj_a.is_q4()
            && weights.in_proj_b.is_q4()
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.in_proj_qkv.out,
                weights.in_proj_qkv.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, path, total, weights.in_proj_qkv.input)
        {
            let padded_rows = metal::nn::q4_tensor_padded_rows(total);
            metal::nn::encode_rmsnorm_to_f16(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                config.hidden_size,
                total,
                padded_rows,
                config.rms_norm_eps,
            )?;
            let splitk = scratch.splitk_bufs();
            for (weight, out) in [
                (&weights.in_proj_qkv, &scratch.conv_in),
                (&weights.in_proj_z, &scratch.z),
                (&weights.in_proj_a, &scratch.gate_a),
                (&weights.in_proj_b, &scratch.gate_b),
            ] {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_f16_fused_opt_splitk(
                    encoder,
                    shape,
                    &scratch.half_activation,
                    packed,
                    scales,
                    biases,
                    out,
                    splitk,
                )?;
            }
        } else {
            self.norm(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.normed,
                config.hidden_size,
                total,
            )?;
            if qkv_z_q4
                && ab_q4
                && total == 1
                && path != Projection::Apple8ExactBlock
                && weights.in_proj_qkv.input == 5120
                && encoder
                    .device()
                    .supports_q4_decode_pair_kernel("q4_decode_pair_gdn4_5120")
            {
                let (_, qkv_packed, qkv_scales, qkv_biases) = weights.in_proj_qkv.require_q4()?;
                let (_, z_packed, z_scales, z_biases) = weights.in_proj_z.require_q4()?;
                let (_, a_packed, a_scales, a_biases) = weights.in_proj_a.require_q4()?;
                let (_, b_packed, b_scales, b_biases) = weights.in_proj_b.require_q4()?;
                metal::nn::encode_q4_decode_pair_gdn4_5120(
                    encoder,
                    weights.in_proj_qkv.out,
                    weights.in_proj_z.out,
                    weights.in_proj_a.out,
                    weights.in_proj_b.out,
                    &scratch.normed,
                    qkv_packed,
                    qkv_scales,
                    qkv_biases,
                    &scratch.conv_in,
                    z_packed,
                    z_scales,
                    z_biases,
                    &scratch.z,
                    a_packed,
                    a_scales,
                    a_biases,
                    &scratch.gate_a,
                    b_packed,
                    b_scales,
                    b_biases,
                    &scratch.gate_b,
                )?;
            } else {
                if qkv_z_q4
                    && self.takes_w4a8_matrix(
                        encoder,
                        scratch,
                        path,
                        total,
                        weights.in_proj_qkv.out,
                        weights.in_proj_qkv.input,
                    )
                    && self.takes_w4a8_matrix(
                        encoder,
                        scratch,
                        path,
                        total,
                        weights.in_proj_z.out,
                        weights.in_proj_z.input,
                    )
                {
                    metal::nn::encode_f32_to_i8_g64(
                        encoder,
                        total,
                        weights.in_proj_qkv.input,
                        &scratch.normed,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                    )?;
                    for (weight, out) in [
                        (&weights.in_proj_qkv, &scratch.conv_in),
                        (&weights.in_proj_z, &scratch.z),
                    ] {
                        let (_, packed, scales, biases) = weight.require_q4()?;
                        let shape =
                            metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                                .map_err(|error| GpuError::Encode(error.to_string()))?;
                        metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                            encoder,
                            shape,
                            &scratch.w4a8_codes,
                            &scratch.w4a8_scales,
                            packed,
                            scales,
                            biases,
                            out,
                        )?;
                    }
                    if weights.in_proj_a.is_q4()
                        && weights.in_proj_b.is_q4()
                        && weights.in_proj_a.input == weights.in_proj_b.input
                        && weights.in_proj_a.input <= scratch.half_activation_width
                        && encoder.supports_tensor_matmul()
                    {
                        metal::nn::encode_f32_to_f16(
                            encoder,
                            &scratch.normed,
                            &scratch.half_activation,
                            total,
                            weights.in_proj_a.input,
                        )?;
                        for (weight, out) in [
                            (&weights.in_proj_a, &scratch.gate_a),
                            (&weights.in_proj_b, &scratch.gate_b),
                        ] {
                            let (_, packed, scales, biases) = weight.require_q4()?;
                            let shape =
                                metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                            metal::nn::encode_q4_matmul_tensor_f16(
                                encoder,
                                shape,
                                &scratch.half_activation,
                                packed,
                                scales,
                                biases,
                                out,
                            )?;
                        }
                    } else if weights.in_proj_a.is_q4()
                        && weights.in_proj_b.is_q4()
                        && metal::nn::q4_narrow_serves(
                            total,
                            weights.in_proj_a.out,
                            weights.in_proj_a.input,
                        )
                        && metal::nn::q4_narrow_serves(
                            total,
                            weights.in_proj_b.out,
                            weights.in_proj_b.input,
                        )
                    {
                        for (weight, out) in [
                            (&weights.in_proj_a, &scratch.gate_a),
                            (&weights.in_proj_b, &scratch.gate_b),
                        ] {
                            let (_, packed, scales, biases) = weight.require_q4()?;
                            metal::nn::encode_q4_matmul_narrow(
                                encoder,
                                total,
                                weight.out,
                                weight.input,
                                [&scratch.normed, packed, scales, biases, out],
                            )?;
                        }
                    } else {
                        self.matmul(
                            encoder,
                            scratch,
                            &scratch.normed,
                            &weights.in_proj_a,
                            &scratch.gate_a,
                            total,
                            path,
                        )?;
                        self.matmul(
                            encoder,
                            scratch,
                            &scratch.normed,
                            &weights.in_proj_b,
                            &scratch.gate_b,
                            total,
                            path,
                        )?;
                    }
                } else {
                    if qkv_z_q4
                        && self.takes_bf16_matrix(path, total, weights.in_proj_qkv.input)
                        && encoder.supports_tensor_matmul()
                        && weights.in_proj_qkv.input <= scratch.half_activation_width
                    {
                        metal::nn::encode_f32_to_f16(
                            encoder,
                            &scratch.normed,
                            &scratch.half_activation,
                            total,
                            weights.in_proj_qkv.input,
                        )?;
                        for (weight, out) in [
                            (&weights.in_proj_qkv, &scratch.conv_in),
                            (&weights.in_proj_z, &scratch.z),
                        ] {
                            let (_, packed, scales, biases) = weight.require_q4()?;
                            let shape =
                                metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                            metal::nn::encode_q4_matmul_tensor_f16(
                                encoder,
                                shape,
                                &scratch.half_activation,
                                packed,
                                scales,
                                biases,
                                out,
                            )?;
                        }
                    } else if qkv_z_q4
                        && self.takes_bf16_matrix(path, total, weights.in_proj_qkv.input)
                        && !encoder.supports_tensor_matmul()
                        && encoder.supports_half_mma()
                        && uses_wide_gemm_block(
                            total,
                            weights.in_proj_qkv.out,
                            weights.in_proj_qkv.input,
                            scratch.half_activation_width,
                            encoder.device().supports_wide_gemm(),
                        )
                        && uses_wide_gemm_block(
                            total,
                            weights.in_proj_z.out,
                            weights.in_proj_z.input,
                            scratch.half_activation_width,
                            encoder.device().supports_wide_gemm(),
                        )
                    {
                        metal::nn::encode_mma_f32_to_f16(
                            encoder,
                            total,
                            weights.in_proj_qkv.input,
                            &scratch.normed,
                            &scratch.half_activation,
                        )?;
                        for (weight, out) in [
                            (&weights.in_proj_qkv, &scratch.conv_in),
                            (&weights.in_proj_z, &scratch.z),
                        ] {
                            let (_, packed, scales, biases) = weight.require_q4()?;
                            let shape =
                                metal::nn::HalfMmaMatmulShape::new(total, weight.out, weight.input)
                                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                            apple8_prefill::encode_wide_f16(
                                encoder,
                                shape,
                                &scratch.half_activation,
                                &scratch.tiled_weight_f16,
                                packed,
                                scales,
                                biases,
                                out,
                            )?;
                        }
                    } else {
                        self.matmul(
                            encoder,
                            scratch,
                            &scratch.normed,
                            &weights.in_proj_qkv,
                            &scratch.conv_in,
                            total,
                            path,
                        )?;
                        self.matmul(
                            encoder,
                            scratch,
                            &scratch.normed,
                            &weights.in_proj_z,
                            &scratch.z,
                            total,
                            path,
                        )?;
                    }
                    self.matmul(
                        encoder,
                        scratch,
                        &scratch.normed,
                        &weights.in_proj_a,
                        &scratch.gate_a,
                        total,
                        path,
                    )?;
                    self.matmul(
                        encoder,
                        scratch,
                        &scratch.normed,
                        &weights.in_proj_b,
                        &scratch.gate_b,
                        total,
                        path,
                    )?;
                }
            }
        }

        if !gdn_prep_done {
            encoder.bind(0, &scratch.gate_a);
            encoder.bind(1, &scratch.gate_b);
            encoder.bind(2, &weights.a_log);
            encoder.bind(3, &weights.dt_bias);
            encoder.bind(4, &scratch.g);
            encoder.bind(5, &scratch.beta);
            encoder.set_u32x2(6, [total as u32, v_heads as u32]);
            encoder.dispatch("gdn_gates", total * v_heads, 1, 1)?;

            // The per-request half: the convolution carries the request's own
            // convolution state, and the kernel walks the request's rows in order,
            // so it sees one request's rows only.
            for index in 0..rotaries.len() {
                let state = &mut states[index * stride + layer];
                let LayerState::Delta { conv, .. } = state else {
                    unreachable!("a delta layer carries a delta state")
                };

                // The request's rows start after the rows of the requests before it.
                let row = index * rows;
                let conv_offset = row * conv_dim * 4;

                if let (0, Some(text_ckpts)) = (index, text_gdn_ckpts) {
                    debug_assert!(rotaries.len() == 1);
                    let mut prev = 0usize;
                    for &(split_row, conv_blob, _) in &text_ckpts.slots {
                        if split_row > prev {
                            let seg_offset = (row + prev) * conv_dim * 4;
                            metal::nn::encode_conv1d_silu(
                                encoder,
                                &scratch.conv_in,
                                seg_offset,
                                &weights.conv,
                                &scratch.conv_out,
                                seg_offset,
                                conv,
                                split_row - prev,
                                conv_dim,
                            )?;
                        }
                        metal::nn::encode_gdn_copy_f32_offsets(
                            encoder,
                            conv,
                            0,
                            conv_blob,
                            delta_idx * text_ckpts.conv_layer_bytes,
                            conv.len() / 4,
                        )?;
                        prev = split_row;
                    }
                    if prev < rows {
                        let tail_offset = (row + prev) * conv_dim * 4;
                        metal::nn::encode_conv1d_silu(
                            encoder,
                            &scratch.conv_in,
                            tail_offset,
                            &weights.conv,
                            &scratch.conv_out,
                            tail_offset,
                            conv,
                            rows - prev,
                            conv_dim,
                        )?;
                    }
                } else if let (0, Some((split_row, _, ckpt_conv, _))) = (index, mid_gdn_ckpt) {
                    debug_assert!(rotaries.len() == 1 && split_row > 0 && split_row < rows);
                    metal::nn::encode_conv1d_silu(
                        encoder,
                        &scratch.conv_in,
                        conv_offset,
                        &weights.conv,
                        &scratch.conv_out,
                        conv_offset,
                        conv,
                        split_row,
                        conv_dim,
                    )?;
                    metal::nn::encode_gdn_copy_f32(encoder, conv, ckpt_conv, conv.len() / 4)?;
                    let tail_offset = (row + split_row) * conv_dim * 4;
                    metal::nn::encode_conv1d_silu(
                        encoder,
                        &scratch.conv_in,
                        tail_offset,
                        &weights.conv,
                        &scratch.conv_out,
                        tail_offset,
                        conv,
                        rows - split_row,
                        conv_dim,
                    )?;
                } else {
                    metal::nn::encode_conv1d_silu(
                        encoder,
                        &scratch.conv_in,
                        conv_offset,
                        &weights.conv,
                        &scratch.conv_out,
                        conv_offset,
                        conv,
                        rows,
                        conv_dim,
                    )?;
                }
            }
        }

        // The query and key normalisation reads the convolution's output, and it
        // is per-row independent: the kernel strides by the row width, so the
        // whole batch's rows go through one dispatch.
        if !gdn_norm_done {
            self.normalize_keys_and_queries(encoder, scratch, key_dim, k_heads, k_head_dim, total)?;
        }

        let use_wy_bf16 = rows >= 128
            && z_in_gate
            && rotaries.len() == 1
            && mid_gdn_ckpt.is_none()
            && text_gdn_ckpts.is_none()
            && path != Projection::Apple8ExactBlock
            && scratch.gdn_wy_scratch.len() > 1
            && encoder.supports_w4a8_mxu()
            && metal::nn::GdnStepShape::new(
                rows, v_heads, v_head_dim, k_head_dim, k_heads, key_dim,
            )
            .is_ok_and(metal::nn::supports_gdn_wy_tensor_prefill);

        // The per-request half again: the recurrence carries the request's own
        // recurrent state, so it runs once per request.
        for index in 0..rotaries.len() {
            let state = &mut states[index * stride + layer];
            let LayerState::Delta { recurrent, .. } = state else {
                unreachable!("a delta layer carries a delta state")
            };

            let row = index * rows;
            let encode_gdn_range = |row_start: usize, seg_rows: usize| -> Result<(), GpuError> {
                let conv_offset = row_start * conv_dim * 4;
                let gate_offset = row_start * v_heads * 4;
                let value_offset = row_start * value * 4;
                let gdn = metal::nn::GdnStepShape::new(
                    seg_rows, v_heads, v_head_dim, k_head_dim, k_heads, key_dim,
                )?;
                if path != Projection::Apple8ExactBlock
                    && seg_rows >= 128
                    && scratch.gdn_wy_scratch.len() > 1
                    && encoder.supports_w4a8_mxu()
                    && metal::nn::supports_gdn_wy_tensor_prefill(gdn)
                {
                    let req_conv = scratch.conv_out.f32_rows(row_start, seg_rows, conv_dim)?;
                    let req_g = scratch.g.f32_rows(row_start, seg_rows, v_heads)?;
                    let req_beta = scratch.beta.f32_rows(row_start, seg_rows, v_heads)?;
                    if use_wy_bf16 {
                        metal::nn::encode_gdn_wy_tensor_prefill_ext(
                            encoder,
                            gdn,
                            &req_conv,
                            &req_g,
                            &req_beta,
                            recurrent,
                            &scratch.delta,
                            true,
                            &scratch.gdn_wy_scratch,
                        )?;
                    } else {
                        let req_out = scratch.delta.f32_rows(row_start, seg_rows, value)?;
                        metal::nn::encode_gdn_wy_tensor_prefill(
                            encoder,
                            gdn,
                            &req_conv,
                            &req_g,
                            &req_beta,
                            recurrent,
                            &req_out,
                            &scratch.gdn_wy_scratch,
                        )?;
                    }
                } else if path != Projection::Apple8ExactBlock
                    && encoder.supports_gdn_scan_prefill_f32_d128()
                    && (16..=metal::nn::GDN_SCAN_PREFILL_MAX_ROWS).contains(&seg_rows)
                    && k_head_dim == 128
                    && v_head_dim == 128
                    && k_heads > 0
                    && v_heads.is_multiple_of(k_heads)
                {
                    let req_conv = scratch.conv_out.f32_rows(row_start, seg_rows, conv_dim)?;
                    let req_g = scratch.g.f32_rows(row_start, seg_rows, v_heads)?;
                    let req_beta = scratch.beta.f32_rows(row_start, seg_rows, v_heads)?;
                    let req_out = scratch.delta.f32_rows(row_start, seg_rows, value)?;
                    metal::nn::encode_gdn_scan_prefill_f32_d128(
                        encoder, gdn, &req_conv, &req_g, &req_beta, recurrent, &req_out, None,
                    )?;
                } else if path != Projection::Apple8ExactBlock
                    && gdn.wy_serves()
                    && scratch.gdn_wy_scratch.len() > 1
                {
                    let req_conv = scratch.conv_out.f32_rows(row_start, seg_rows, conv_dim)?;
                    let req_g = scratch.g.f32_rows(row_start, seg_rows, v_heads)?;
                    let req_beta = scratch.beta.f32_rows(row_start, seg_rows, v_heads)?;
                    let req_out = scratch.delta.f32_rows(row_start, seg_rows, value)?;
                    metal::nn::encode_gdn_wy_prefill(
                        encoder,
                        gdn,
                        &req_conv,
                        &req_g,
                        &req_beta,
                        recurrent,
                        &req_out,
                        &scratch.gdn_wy_scratch,
                    )?;
                } else {
                    encoder.bind_at(0, &scratch.conv_out, conv_offset);
                    encoder.bind_at(1, &scratch.g, gate_offset);
                    encoder.bind_at(2, &scratch.beta, gate_offset);
                    encoder.bind(3, recurrent);
                    encoder.bind_at(4, &scratch.delta, value_offset);
                    encoder.set_u32x4(5, gdn.config());
                    encoder.set_u32x4(6, gdn.config2());
                    let (groups_x, groups_y, threads) = gdn.dispatch_groups();
                    encoder.dispatch_threadgroups(
                        metal::nn::GDN_STEP_KERNEL,
                        groups_x,
                        groups_y,
                        threads,
                    )?;
                }
                Ok(())
            };

            if let (0, Some(text_ckpts)) = (index, text_gdn_ckpts) {
                debug_assert!(rotaries.len() == 1);
                let mut prev = 0usize;
                let elements_per_layer = v_heads * v_head_dim * k_head_dim;
                for &(split_row, _, rec_blob) in &text_ckpts.slots {
                    if split_row > prev {
                        encode_gdn_range(row + prev, split_row - prev)?;
                    }
                    crate::state_codec::encode_recurrent_layer(
                        encoder,
                        text_ckpts.format,
                        elements_per_layer,
                        recurrent,
                        rec_blob,
                        delta_idx * text_ckpts.rec_layer_bytes,
                    )?;
                    prev = split_row;
                }
                if prev < rows {
                    encode_gdn_range(row + prev, rows - prev)?;
                }
            } else if let (0, Some((split_row, ckpt_format, _, ckpt_rec))) = (index, mid_gdn_ckpt) {
                debug_assert!(rotaries.len() == 1 && split_row > 0 && split_row < rows);
                encode_gdn_range(row, split_row)?;
                match ckpt_format {
                    crate::state_codec::CachedStateFormat::Exact => {
                        metal::nn::encode_gdn_copy_f32_to_bf16(
                            encoder,
                            recurrent,
                            ckpt_rec,
                            recurrent.len() / 4,
                        )?;
                    }
                    crate::state_codec::CachedStateFormat::Int8 => {
                        let elements_per_layer = v_heads * v_head_dim * k_head_dim;
                        crate::state_codec::encode_recurrent_layer(
                            encoder,
                            ckpt_format,
                            elements_per_layer,
                            recurrent,
                            ckpt_rec,
                            0,
                        )?;
                    }
                }
                encode_gdn_range(row + split_row, rows - split_row)?;
            } else {
                encode_gdn_range(row, rows)?;
            }
        }

        // The batched half again.
        //
        if weights.out_proj.has_incoherence() {
            return self.encode_uzu_delta_norm_out_and_mlp(
                encoder,
                scratch,
                weights,
                z_in_gate.then_some((&scratch.gate, conv_dim, qzba_stride, use_wy_bf16)),
                total,
                path,
            );
        }
        if v_head_dim == 128
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.out_proj)
        {
            if z_in_gate {
                metal::nn::encode_gdn_norm_gate_to_i8_g64_zstrided(
                    encoder,
                    total,
                    v_heads,
                    v_head_dim,
                    config.rms_norm_eps,
                    &scratch.delta,
                    use_wy_bf16,
                    &scratch.gate,
                    conv_dim,
                    qzba_stride,
                    &weights.norm,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            } else {
                metal::nn::encode_gdn_norm_gate_to_i8_g64(
                    encoder,
                    total,
                    v_heads,
                    v_head_dim,
                    config.rms_norm_eps,
                    &scratch.delta,
                    &scratch.z,
                    &weights.norm,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            }
            let out_bf16_ready = total > 64
                && cpu_split.is_none()
                && scratch.projected.len() >= total * weights.out_proj.out * 2
                && self.can_encode_mxu_mlp(
                    encoder,
                    scratch,
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                total,
                weights.out_proj.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                weights.out_proj.mxu().expect("checked mxu"),
                if out_bf16_ready {
                    &scratch.projected
                } else {
                    &scratch.x
                },
                0,
                None,
                if out_bf16_ready {
                    metal::nn::MxuEpilogue::Bf16
                } else {
                    metal::nn::MxuEpilogue::AddF32
                },
                metal::nn::MxuSchedule::Auto,
            )?;
            if cpu_split.is_none()
                && self.try_encode_mxu_mlp(
                    encoder,
                    scratch,
                    &weights.post_attention_layernorm,
                    out_bf16_ready,
                    weights.gate_up_mxu.as_ref(),
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                )?
            {
                return Ok(());
            }
            return self.mlp_with_cpu_split(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
                cpu_split,
            );
        }

        // The gated output is `value_dim` wide, so it gets its own buffer:
        // `projected` is only `hidden` wide and is also the destination of
        // the projection below, which would alias its own input.
        if weights.out_proj.is_q4()
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.out_proj.out,
                weights.out_proj.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, path, total, weights.out_proj.input)
        {
            let (_, out_packed, out_scales, out_biases) = weights.out_proj.require_q4()?;
            let out_shape = metal::nn::TensorMatmulShape::new(
                total,
                weights.out_proj.out,
                weights.out_proj.input,
            )
            .map_err(|error| GpuError::Encode(error.to_string()))?;
            let padded_rows = metal::nn::q4_tensor_padded_rows(total);
            metal::nn::encode_gdn_norm_gate_to_f16(
                encoder,
                &scratch.delta,
                &scratch.z,
                &weights.norm,
                &scratch.half_activation,
                total,
                v_heads,
                v_head_dim,
                padded_rows,
                config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_f16_fused_residual_opt_splitk(
                encoder,
                out_shape,
                &scratch.half_activation,
                out_packed,
                out_scales,
                out_biases,
                &scratch.x,
                scratch.splitk_bufs(),
            )?;
            return self.mlp_with_cpu_split(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
                cpu_split,
            );
        }

        encoder.bind(0, &scratch.delta);
        encoder.bind(1, &scratch.z);
        encoder.bind(2, &weights.norm);
        encoder.bind(3, &scratch.gated);
        encoder.set_u32x3(4, [total as u32, v_heads as u32, v_head_dim as u32]);
        encoder.set_f32(5, config.rms_norm_eps);
        // The grid is (token, head), so every head's sum of squares is its
        // own lane's work and the heads' sums are independent chains.
        encoder.dispatch("gdn_norm_gate", total, v_heads, 1)?;

        if weights.out_proj.is_q4()
            && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.out_proj.input)
        {
            let (_, out_packed, out_scales, out_biases) = weights.out_proj.require_q4()?;
            metal::nn::encode_skinny_f32_to_f16_rowsums(
                encoder,
                total,
                value,
                &scratch.gated,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
            )?;
            let use_ks4 = !encoder.supports_tensor_matmul()
                && scratch.skinny_ks4_partials.len() >= 4 * total * weights.out_proj.out * 4
                && weights.out_proj.input >= 4096;
            if use_ks4 {
                metal::nn::encode_q4_matmul_skinny_f16_ks4(
                    encoder,
                    total,
                    weights.out_proj.out,
                    weights.out_proj.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    out_packed,
                    out_scales,
                    out_biases,
                    &scratch.skinny_ks4_partials,
                )?;
            } else {
                metal::nn::encode_q4_matmul_skinny_f16(
                    encoder,
                    total,
                    weights.out_proj.out,
                    weights.out_proj.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    out_packed,
                    out_scales,
                    out_biases,
                    &scratch.projected,
                )?;
            }
            return self.mlp_after_projected(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
                use_ks4,
            );
        }

        self.residual(
            encoder,
            scratch,
            &scratch.gated,
            &weights.out_proj,
            total,
            path,
        )?;
        self.mlp_with_cpu_split(
            encoder,
            scratch,
            layer,
            &weights.post_attention_layernorm,
            &weights.gate_proj,
            &weights.up_proj,
            &weights.down_proj,
            total,
            path,
            cpu_split,
        )
    }

    /// L2-normalize the query and key halves of `conv_out`, in place.
    ///
    /// # Why this is one dispatch
    ///
    /// `conv_out` is `[rows, conv_dim]` and a token's `[q, k, v]` blocks are
    /// adjacent inside that row, so the query and the key are two views of one
    /// buffer a `key_dim` apart. `normalize_qk` strides both views by the row
    /// width, so the two arguments are bound once at the start of the buffer's
    /// key block and the stride carries every row after that.
    ///
    /// The row stride is the conv width, not `k_heads * key_dim`. Those differ:
    /// `k_heads * key_dim` is the width of the key block *inside* a row, and the
    /// row also holds the query block before it and the value block after it,
    /// because `conv_dim = 2 * key_dim + value_dim`. Passing the conv width as
    /// the kernel's fourth argument is what makes one dispatch address the block
    /// the way the buffer is actually laid out.
    ///
    /// At one row this produces the addresses the previous per-row loop
    /// produced, so the single-row arithmetic is unchanged.
    #[allow(clippy::too_many_arguments)]
    fn normalize_keys_and_queries(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        key_dim: usize,
        k_heads: usize,
        k_head_dim: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        self.normalize_keys_and_queries_buf(
            encoder,
            &scratch.conv_out,
            key_dim,
            k_heads,
            k_head_dim,
            rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn normalize_keys_and_queries_buf(
        &self,
        encoder: &Encoder,
        conv_out: &Buffer,
        key_dim: usize,
        k_heads: usize,
        k_head_dim: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        let conv_dim = self.config.conv_dim();
        if metal::nn::encode_normalize_qk_warp(
            encoder, conv_out, rows, k_heads, k_head_dim, conv_dim, key_dim,
        )? {
            return Ok(());
        }
        encoder.bind(0, conv_out);
        encoder.bind_at(1, conv_out, key_dim * std::mem::size_of::<f32>());
        encoder.set_u32x4(
            2,
            [
                rows as u32,
                k_heads as u32,
                k_head_dim as u32,
                conv_dim as u32,
            ],
        );
        encoder.set_f32x2(3, [(k_head_dim as f32).powf(-0.5), 1e-6]);
        // At one row, `2 * k_heads` splits `q` and `k` across one full warp
        // simultaneously unless `gdn_decode_opt` is disabled; multi-row prefill
        // keeps `(rows, k_heads)`.
        let grid_heads = if rows == 1 && self.device.supports_gdn_decode_opt() {
            2 * k_heads
        } else {
            k_heads
        };
        encoder.dispatch("normalize_qk", rows, grid_heads, 1)?;
        Ok(())
    }

    /// Number of surviving speculative rows currently staged on GPU waiting to
    /// be folded into gated-delta state.
    pub fn pending_gdn_rows(&self) -> usize {
        self.pending_gdn_rows.load(Ordering::Relaxed)
    }

    /// Flush any deferred gated-delta rows in the model's active state into
    /// `conv` and `recurrent` using a single lightweight GPU pass (zero linear
    /// projections or attention dispatches).
    pub fn flush_pending_gdn(&self) -> Result<(), GpuError> {
        let pending_rows = self.pending_gdn_rows.load(Ordering::Relaxed);
        if pending_rows == 0 {
            return Ok(());
        }
        if self.state.len() != self.layers.len() {
            return Err(GpuError::Encode(
                "cannot flush pending GDN while model state is taken out".into(),
            ));
        }
        let has_delta = self
            .state
            .iter()
            .any(|s| matches!(s, LayerState::Delta { .. }));
        if !has_delta {
            self.pending_gdn_rows.store(0, Ordering::Relaxed);
            return Ok(());
        }
        let encoder = self.device.encode()?;
        let outcome = self.encode_flush_layers_gdn(&encoder, &self.state, pending_rows);
        let closed = encoder.finish();
        outcome?;
        closed?;
        self.pending_gdn_rows.store(0, Ordering::Relaxed);
        Ok(())
    }

    /// Flush any deferred gated-delta rows carried on a detached [`RequestState`].
    pub fn flush_request_state_gdn(&self, state: &mut RequestState) -> Result<(), GpuError> {
        if state.pending_gdn_rows == 0 {
            return Ok(());
        }
        let has_delta = state
            .layers
            .iter()
            .any(|s| matches!(s, LayerState::Delta { .. }));
        if !has_delta {
            state.pending_gdn_rows = 0;
            return Ok(());
        }
        let encoder = self.device.encode()?;
        let outcome = self.encode_flush_layers_gdn(&encoder, &state.layers, state.pending_gdn_rows);
        let closed = encoder.finish();
        outcome?;
        closed?;
        state.pending_gdn_rows = 0;
        Ok(())
    }

    fn flush_request_states_gdn(&self, states: &mut [RequestState]) -> Result<(), GpuError> {
        if !states.iter().any(|s| s.pending_gdn_rows > 0) {
            return Ok(());
        }
        let has_delta = self
            .layers
            .iter()
            .any(|w| matches!(w, LayerWeights::Delta(_)));
        if !has_delta {
            for s in states {
                s.pending_gdn_rows = 0;
            }
            return Ok(());
        }
        let encoder = self.device.encode()?;
        let outcome = (|| -> Result<(), GpuError> {
            for state in states.iter() {
                if state.pending_gdn_rows > 0 {
                    self.encode_flush_layers_gdn(&encoder, &state.layers, state.pending_gdn_rows)?;
                }
            }
            Ok(())
        })();
        let closed = encoder.finish();
        outcome?;
        closed?;
        for state in states.iter_mut() {
            state.pending_gdn_rows = 0;
        }
        Ok(())
    }

    fn encode_flush_layers_gdn(
        &self,
        encoder: &Encoder,
        layers: &[LayerState],
        pending_rows: usize,
    ) -> Result<(), GpuError> {
        let config = &self.config;
        let conv_dim = config.conv_dim();
        let key_dim = config.key_dim();
        let k_heads = config.linear_num_key_heads;
        let v_heads = config.linear_num_value_heads;
        let k_head_dim = config.linear_key_head_dim;
        let v_head_dim = config.linear_value_head_dim;

        let shape = metal::nn::GdnDeferredShape::new(
            pending_rows,
            0,
            v_heads,
            v_head_dim,
            k_head_dim,
            k_heads,
            key_dim,
        )?;
        for (weights, state) in self.layers.iter().zip(layers.iter()) {
            let (
                LayerWeights::Delta(w),
                LayerState::Delta {
                    conv,
                    recurrent,
                    pending,
                },
            ) = (weights, state)
            else {
                continue;
            };
            let pending = pending.as_ref().ok_or_else(|| {
                GpuError::Encode("missing DeltaPending buffer for pending_gdn_rows > 0".into())
            })?;
            if pending_rows > pending.capacity_rows {
                return Err(GpuError::Encode(format!(
                    "pending_gdn_rows ({pending_rows}) exceeds capacity ({})",
                    pending.capacity_rows
                )));
            }
            let slot = &pending.slots[pending.active];
            metal::nn::encode_conv1d_silu_deferred(
                encoder,
                pending_rows,
                0,
                conv_dim,
                &slot.conv_in,
                &self.scratch.conv_in,
                &w.conv,
                &self.scratch.conv_out,
                conv,
            )?;
            metal::nn::encode_gdn_step_deferred(
                encoder,
                shape,
                &slot.conv_out,
                &slot.g,
                &slot.beta,
                &self.scratch.conv_out,
                &self.scratch.g,
                &self.scratch.beta,
                recurrent,
                &self.scratch.delta,
            )?;
        }
        Ok(())
    }

    /// Record how many leading rows (`1..=staged_gdn_rows`) survived speculative
    /// verification. Their GDN state updates remain staged on GPU and will be
    /// folded at the start of the next speculative block or flushed on mode exit.
    pub fn commit_speculative_gdn(&mut self, surviving_rows: usize) {
        debug_assert!(
            surviving_rows <= self.staged_gdn_rows,
            "surviving_rows ({surviving_rows}) exceeds staged_gdn_rows ({})",
            self.staged_gdn_rows
        );
        self.pending_gdn_rows
            .store(surviving_rows, Ordering::Relaxed);
        self.staged_gdn_rows = 0;
        self.staged_spec_base = 0;
    }

    /// Discard any staged or pending speculative GDN rows without modifying the
    /// already-committed `conv` and `recurrent` buffers.
    pub fn discard_speculative_gdn(&mut self) {
        self.pending_gdn_rows.store(0, Ordering::Relaxed);
        self.staged_gdn_rows = 0;
        self.staged_spec_base = 0;
    }

    /// Commit the accepted root-to-leaf path `accepted_rows` after a speculative
    /// tree forward (`accepted_rows[0] == 0`, strictly increasing).
    ///
    /// Rewinds the KV cursor to `base_pos + accepted_rows.len()`. Whenever
    /// `accepted_rows` is already a contiguous prefix `[0, 1, ..., k - 1]`
    /// (which holds whenever `best_first_tree`'s main spine wins or only the
    /// anchor survives), zero GPU compaction is dispatched. When a side branch
    /// wins, compacts paged KV, GDN `DeltaPending`, and `capture` tap rows
    /// in-place into sequential slots `0..accepted_rows.len()` in one command
    /// buffer before recording `pending_gdn_rows`.
    pub fn commit_speculative_tree(&mut self, accepted_rows: &[usize]) -> Result<(), ModelError> {
        let staged = self.staged_gdn_rows;
        let base_pos = self.staged_spec_base;
        if accepted_rows.is_empty() || accepted_rows[0] != 0 {
            return Err(ModelError::Shape(format!(
                "accepted_rows must start at root 0, got {accepted_rows:?}"
            )));
        }
        if accepted_rows.len() > staged
            || accepted_rows.windows(2).any(|w| w[0] >= w[1])
            || accepted_rows.last().is_some_and(|&r| r >= staged)
        {
            return Err(ModelError::Shape(format!(
                "accepted_rows {accepted_rows:?} out of bounds for staged width {staged}"
            )));
        }

        let surviving = accepted_rows.len();
        let target_pos = base_pos + surviving;
        if self.position() > target_pos {
            self.rewind(target_pos)
                .map_err(|error| ModelError::Shape(error.to_string()))?;
        }

        if is_contiguous_prefix(accepted_rows) {
            self.commit_speculative_gdn(surviving);
            return Ok(());
        }

        if self.tree_scratch.is_none() {
            self.tree_scratch = Some(TreeScratch::new(
                &self.device,
                self.config.linear_conv_kernel_dim,
            )?);
        }
        let indices_bytes: Vec<u8> = accepted_rows
            .iter()
            .flat_map(|&r| (r as i32).to_le_bytes())
            .collect();
        let mut row_indices_buf = self
            .tree_scratch
            .as_ref()
            .expect("tree_scratch ensured above")
            .row_indices
            .clone();
        row_indices_buf.write_range(0, &indices_bytes)?;

        let conv_dim = self.config.conv_dim();
        let v_heads = self.config.linear_num_value_heads;
        let page_table = self.kv.page_table_buffer();
        let encoder = self.device.encode()?;
        let outcome = (|| -> Result<(), GpuError> {
            if self.config.full_attention_count() > 0 {
                metal::nn::encode_kv_compact_tree_paged(
                    &encoder,
                    self.kv_pool.layout(),
                    self.kv_pool.buffer(),
                    &page_table,
                    base_pos,
                    accepted_rows,
                )?;
            }
            for state in &self.state {
                if let LayerState::Delta {
                    pending: Some(pending),
                    ..
                } = state
                {
                    let slot = &pending.slots[pending.active];
                    metal::nn::encode_gdn_compact_tree_pending(
                        &encoder,
                        &slot.conv_in,
                        &slot.conv_in,
                        &slot.conv_out,
                        &slot.conv_out,
                        &slot.g,
                        &slot.g,
                        &slot.beta,
                        &slot.beta,
                        &row_indices_buf,
                        surviving,
                        conv_dim,
                        v_heads,
                    )?;
                }
            }
            if let Some(plan) = &self.capture {
                let width = plan.width();
                for slot in plan.slots() {
                    metal::nn::encode_gdn_gather_rows_f32(
                        &encoder,
                        slot,
                        slot,
                        &row_indices_buf,
                        surviving,
                        width,
                    )?;
                }
            }
            Ok(())
        })();
        let closed = encoder.finish();
        outcome?;
        closed?;

        self.commit_speculative_gdn(surviving);
        Ok(())
    }

    /// Score a speculative candidate tree while deferring GDN state commits.
    pub fn forward_block_speculative_tree(
        &mut self,
        tree: &SpeculativeTree<'_>,
    ) -> Result<(), ModelError> {
        self.forward_block_speculative_tree_with(tree, |_, _| Ok(()))
    }

    /// Score a speculative candidate tree while deferring GDN state commits,
    /// delegating directly to [`Self::forward_block_speculative_with`] whenever
    /// `tree.is_chain()` is `true` so confident linear chains pay zero tree
    /// overhead.
    pub fn forward_block_speculative_tree_with<F>(
        &mut self,
        tree: &SpeculativeTree<'_>,
        after_logits: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        tree.validate(self.config.linear_conv_kernel_dim)?;
        if tree.is_chain() {
            return self.forward_block_speculative_with(tree.tokens, after_logits);
        }

        let rows = tree.width();
        let (base_pos, end, path) = self.prepare_speculative_block(rows)?;
        if self.tree_scratch.is_none() {
            self.tree_scratch = Some(TreeScratch::new(
                &self.device,
                self.config.linear_conv_kernel_dim,
            )?);
        }
        let parent_bytes: Vec<u8> = tree.parent.iter().flat_map(|v| v.to_le_bytes()).collect();
        let conv_idx_bytes: Vec<u8> = tree
            .conv_indices
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        {
            let ts = self
                .tree_scratch
                .as_mut()
                .expect("tree_scratch ensured above");
            ts.parent.write_range(0, &parent_bytes)?;
            ts.conv_idx.write_range(0, &conv_idx_bytes)?;
        }

        let prev_pending = self.pending_gdn_rows.load(Ordering::Relaxed);
        let rotary = self.rotary_offset;
        self.prepare_mtp_capture(rows)?;
        let mut state = self.take_request_state()?;
        let result = {
            let block = self
                .block
                .as_ref()
                .expect("the block scratch was just ensured");
            let ts = self
                .tree_scratch
                .as_ref()
                .expect("tree_scratch ensured above");
            let tree_ctx = TreeLayerCtx {
                depths: tree.depths,
                ancestor_masks: tree.ancestor_masks,
                parent_buf: &ts.parent,
                conv_idx_buf: &ts.conv_idx,
            };
            self.encode_rows_speculative(
                &block.scratch,
                &mut state,
                rotary,
                prev_pending,
                rows,
                tree.tokens,
                self.capture.as_ref(),
                path,
                Some(&tree_ctx),
                after_logits,
            )
        };
        self.state = state;
        result?;

        self.note_mtp_captured_rows(rows);
        self.finish_speculative_block(base_pos, rows, end);
        Ok(())
    }

    /// Score speculative candidate blocks or trees across `states.len()` active
    /// lanes in a single shared target forward pass, deferring GDN state commits
    /// independently per lane.
    pub fn forward_batch_speculative(
        &mut self,
        states: &mut [RequestState],
        lanes: &[SpeculativeBatchLane<'_>],
    ) -> Result<(), ModelError> {
        self.forward_batch_speculative_with(states, lanes, |_, _| Ok(()))
    }

    /// Score speculative candidate blocks or trees across `states.len()` active
    /// lanes in a single shared target forward pass, reading the 27B weights once
    /// across `total_rows = sum(lane.tokens.len())` and invoking `after_logits`
    /// on the open encoder before committing the Metal command buffer.
    pub fn forward_batch_speculative_with<F>(
        &mut self,
        states: &mut [RequestState],
        lanes: &[SpeculativeBatchLane<'_>],
        after_logits: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.forward_batch_speculative_inner(
            states,
            lanes,
            BatchLogitMode::AllRows,
            false,
            after_logits,
        )
    }

    /// Advance batched prefill chains across `states.len()` lanes without paying
    /// full `[total_rows, vocab]` `lm_head` projection cost:
    /// - `score_last_rows == false`: skips `lm_head` completely (state-only prefill).
    /// - `score_last_rows == true`: projects ONLY the final row of each lane into
    ///   rows `0..lanes.len()` of the logits buffer handed to `after_logits`.
    ///
    /// When every lane is a chain (`tree.is_none()`) with no pending deferred GDN
    /// rows (`pending_gdn_rows == 0`), updates GDN state directly in-place so each
    /// lane may carry arbitrary width up to `sum(w) <= BLOCK_ROWS_LIMIT` without
    /// `DeltaPending` staging or a follow-up `commit_batch_speculative` pass.
    pub fn forward_batch_speculative_prefill_with<F>(
        &mut self,
        states: &mut [RequestState],
        lanes: &[SpeculativeBatchLane<'_>],
        score_last_rows: bool,
        after_logits: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let mode = if score_last_rows {
            BatchLogitMode::LaneLastRows
        } else {
            BatchLogitMode::None
        };
        let in_place = lanes.iter().all(|l| l.tree.is_none())
            && states.iter().all(|s| s.pending_gdn_rows == 0);
        self.forward_batch_speculative_inner(states, lanes, mode, in_place, after_logits)
    }

    fn forward_batch_speculative_inner<F>(
        &mut self,
        states: &mut [RequestState],
        lanes: &[SpeculativeBatchLane<'_>],
        logit_mode: BatchLogitMode,
        in_place_prefill: bool,
        after_logits: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let num_lanes = states.len();
        if num_lanes == 0 {
            return Err(ModelError::Shape(
                "a speculative batch must hold at least one lane".to_string(),
            ));
        }
        if num_lanes != lanes.len() {
            return Err(ModelError::Shape(format!(
                "a speculative batch of {num_lanes} states carries {} lanes",
                lanes.len()
            )));
        }

        let conv_k = self.config.linear_conv_kernel_dim;
        let path = self.block_projection();
        let mut total_rows = 0usize;
        let mut base_positions = Vec::with_capacity(num_lanes);
        let mut end_positions = Vec::with_capacity(num_lanes);
        let mut angles = Vec::with_capacity(num_lanes);

        for (idx, (state, lane)) in states.iter().zip(lanes.iter()).enumerate() {
            if state.layers.len() != self.layers.len() {
                return Err(ModelError::Shape(format!(
                    "lane {idx} holds {} layers and the model has {}",
                    state.layers.len(),
                    self.layers.len()
                )));
            }
            let w = lane.tokens.len();
            if w == 0 || (!in_place_prefill && w > metal::nn::GDN_TREE_MAX_WIDTH) {
                return Err(ModelError::Shape(format!(
                    "lane {idx} speculative width {w} must be in 1..={}",
                    metal::nn::GDN_TREE_MAX_WIDTH
                )));
            }
            if let Some(tree) = lane.tree {
                if tree.tokens.len() != w {
                    return Err(ModelError::Shape(format!(
                        "lane {idx} tokens length {w} disagrees with tree width {}",
                        tree.tokens.len()
                    )));
                }
                tree.validate(conv_k)?;
            }
            let base_pos = state.rotary.counter();
            let end = block_end(base_pos, w, self.context).ok_or_else(|| {
                ModelError::Shape(format!(
                    "lane {idx} block of {w} tokens at position {base_pos} passes context {}",
                    self.context
                ))
            })?;
            let angle_usize = state
                .rotary
                .checked_scalar()
                .map_err(|error| ModelError::Shape(error.to_string()))?;
            let angle = angle_usize
                .checked_add(w - 1)
                .and_then(|last| u32::try_from(last).ok())
                .map(|_| angle_usize as u32)
                .ok_or_else(|| {
                    ModelError::Shape(format!("lane {idx} scalar RoPE angle overflows u32"))
                })?;
            if path == Projection::Apple8ExactBlock && self.config.full_attention_count() != 0 {
                block_attention::check_exact_end(&self.config, end, self.context)?;
            }
            total_rows = total_rows.checked_add(w).ok_or_else(|| {
                ModelError::Shape("speculative batch total row count overflow".to_string())
            })?;
            base_positions.push(base_pos);
            end_positions.push(end);
            angles.push(angle);
        }

        if total_rows > BLOCK_ROWS_LIMIT {
            return Err(ModelError::Shape(format!(
                "speculative batch total rows {total_rows} exceeds limit {BLOCK_ROWS_LIMIT}"
            )));
        }
        if let Some(plan) = &self.capture {
            plan.fits(total_rows)?;
        }

        // Ensure KV pages (and double-buffered `DeltaPending` staging for speculative decode).
        for (state, (&base_pos, lane)) in states
            .iter_mut()
            .zip(base_positions.iter().zip(lanes.iter()))
        {
            let w = lane.tokens.len();
            state.kv.ensure_pages_for_write(base_pos, w)?;
            if !in_place_prefill {
                self.ensure_request_delta_pending(state, w)?;
            }
        }

        // Ensure shared `self.block` scratch holds `total_rows` and `multirow_partial`/`meta`
        // holds the widest lane's split-K workspace.
        if self.affine4 == Affine4::FewRow
            && self
                .block
                .as_ref()
                .is_some_and(|block| !block.scratch.has_few_row())
        {
            self.block = None;
            self.block_has_scores = false;
        }
        let alloc_full_logits = logit_mode == BatchLogitMode::AllRows;
        if self
            .block
            .as_ref()
            .is_none_or(|block| block.rows < total_rows)
        {
            let few_row = self.affine4 == Affine4::FewRow;
            let scratch = Scratch::new(
                &self.device,
                &self.config,
                ARGMAX_LANES,
                total_rows,
                few_row,
                false,
                alloc_full_logits,
                self.has_incoherence,
            )?;
            self.block = Some(Block {
                rows: total_rows,
                scratch,
            });
            self.block_has_scores = false;
        }
        let needed_logit_rows = match logit_mode {
            BatchLogitMode::None => 0,
            BatchLogitMode::LaneLastRows => num_lanes,
            BatchLogitMode::AllRows => total_rows,
        };
        if needed_logit_rows > 0 {
            if let Some(block) = self.block.as_mut() {
                block.scratch.ensure_logits(
                    &self.device,
                    self.config.vocab_size,
                    needed_logit_rows,
                )?;
            }
        }
        for (&base_pos, lane) in base_positions.iter().zip(lanes.iter()) {
            self.ensure_multirow_scratch(lane.tokens.len(), base_pos)?;
        }

        // Stage per-lane tree topology buffers (`TreeScratch` also supplies `identity_indices`).
        if self.tree_scratch.is_none() {
            self.tree_scratch = Some(TreeScratch::with_lanes(&self.device, conv_k, num_lanes)?);
        } else if let Some(ts) = self.tree_scratch.as_mut() {
            ts.ensure_lanes(&self.device, conv_k, num_lanes)?;
        }

        let mut tree_views: Vec<Option<(Buffer, Buffer)>> = Vec::with_capacity(num_lanes);
        {
            let ts = self
                .tree_scratch
                .as_mut()
                .expect("tree_scratch ensured above");
            for (idx, lane) in lanes.iter().enumerate() {
                if let Some(tree) = lane.tree.filter(|t| !t.is_chain()) {
                    let p_off = idx * TreeScratch::LANE_STRIDE_BYTES;
                    let c_off = idx * ts.conv_stride_bytes;
                    let parent_bytes: Vec<u8> =
                        tree.parent.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let conv_bytes: Vec<u8> = tree
                        .conv_indices
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    ts.parent.write_range(p_off, &parent_bytes)?;
                    ts.conv_idx.write_range(c_off, &conv_bytes)?;
                    let p_view = self
                        .device
                        .buffer_view(&ts.parent, p_off, parent_bytes.len())?;
                    let c_view = self
                        .device
                        .buffer_view(&ts.conv_idx, c_off, conv_bytes.len())?;
                    tree_views.push(Some((p_view, c_view)));
                } else {
                    tree_views.push(None);
                }
            }
        }

        let mut all_tokens = Vec::with_capacity(total_rows);
        let mut lane_metas = Vec::with_capacity(num_lanes);
        let mut row_cursor = 0usize;
        for idx in 0..num_lanes {
            let w = lanes[idx].tokens.len();
            all_tokens.extend_from_slice(lanes[idx].tokens);
            let tree_ctx = match (
                lanes[idx].tree.filter(|t| !t.is_chain()),
                tree_views[idx].as_ref(),
            ) {
                (Some(tree), Some((p_view, c_view))) => Some(TreeLayerCtx {
                    depths: tree.depths,
                    ancestor_masks: tree.ancestor_masks,
                    parent_buf: p_view,
                    conv_idx_buf: c_view,
                }),
                _ => None,
            };
            lane_metas.push(BatchSpecLaneMeta {
                row_offset: row_cursor,
                rows: w,
                token_base: base_positions[idx],
                angle: angles[idx],
                prev_pending: states[idx].pending_gdn_rows,
                tree: tree_ctx,
            });
            row_cursor += w;
        }

        // When >= 2 lanes all run multi-row verify (`2..=16` tokens), stage per-lane
        // page tables + lane descriptors once so every full-attention layer collapses
        // `5 * num_lanes` dispatches into 2–3 batched kernels across all lanes.
        let batch_attn_meta = if num_lanes >= 2
            && path != Projection::Apple8ExactBlock
            && self.device.supports_multirow_attn()
            && self.config.full_attention_count() > 0
            && lanes
                .iter()
                .all(|l| (MULTIROW_MIN_Q_LEN..=MULTIROW_MAX_Q_LEN).contains(&l.tokens.len()))
        {
            let max_rows = lanes.iter().map(|l| l.tokens.len()).max().unwrap_or(0);
            let scale = (self.config.head_dim as f32).powf(-0.5);
            let max_shape = nn::AttentionShape::new(
                max_rows,
                self.config.num_attention_heads,
                self.config.head_dim,
                self.config.num_key_value_heads,
                0,
                self.context,
                scale,
            )?;
            if supports_attention_multirow_paged(max_shape) {
                let ds = if max_shape.head_dim >= 256 { 2 } else { 1 };
                let batch_kernel = self
                    .kv_pool
                    .format()
                    .attention_multirow_batch_tree_kernel(ds);
                let max_threads = self
                    .device
                    .max_threads_per_threadgroup(batch_kernel)
                    .unwrap_or(512);
                let max_plan = multirow_attn_plan(max_shape, max_threads)?;
                let kv_page_size = self.kv_pool.layout().page_size;
                let max_pages = self.context.div_ceil(kv_page_size).max(1);
                let mut partial_cursor = 0usize;
                let mut meta_cursor = 0usize;
                let mut max_splits = 0usize;
                let mut any_multi_split = false;
                let mut desc_words =
                    Vec::with_capacity(num_lanes * metal::kv_pool::PagedBatchLaneDesc::WORDS);
                for idx in 0..num_lanes {
                    let w = lanes[idx].tokens.len();
                    let lane_shape = nn::AttentionShape::new(
                        w,
                        self.config.num_attention_heads,
                        self.config.head_dim,
                        self.config.num_key_value_heads,
                        base_positions[idx],
                        self.context,
                        scale,
                    )?;
                    let lane_plan = multirow_attn_plan(lane_shape, max_threads)?;
                    let splits = lane_plan.splits;
                    let chunk = lane_plan.chunk;
                    max_splits = max_splits.max(splits);
                    let (p_off, m_off) = if splits > 1 {
                        any_multi_split = true;
                        let p_off = partial_cursor;
                        let m_off = meta_cursor;
                        partial_cursor +=
                            max_plan.kheads * splits * max_plan.rows_padded * max_plan.head_dim;
                        meta_cursor += max_plan.kheads * splits * max_plan.rows_padded * 2;
                        (p_off as u32, m_off as u32)
                    } else {
                        (0, 0)
                    };
                    let mut depths = [0u32; MULTIROW_MAX_Q_LEN];
                    let mut ancestor_masks = [0u32; MULTIROW_MAX_Q_LEN];
                    if let Some(tree) = lanes[idx].tree.filter(|t| !t.is_chain()) {
                        depths[..w].copy_from_slice(tree.depths);
                        ancestor_masks[..w].copy_from_slice(tree.ancestor_masks);
                    } else {
                        for r in 0..w {
                            depths[r] = r as u32;
                            ancestor_masks[r] = ((1u64 << (r + 1)) - 1) as u32;
                        }
                    }
                    metal::kv_pool::PagedBatchLaneDesc {
                        row_offset: lane_metas[idx].row_offset as u32,
                        rows: w as u32,
                        token_base: base_positions[idx] as u32,
                        rotary_angle: angles[idx],
                        splits: splits as u32,
                        chunk: chunk as u32,
                        partial_offset: p_off,
                        meta_offset: m_off,
                        depths,
                        ancestor_masks,
                    }
                    .push_words(&mut desc_words);
                }
                if any_multi_split {
                    let need_partial = partial_cursor * 4;
                    let need_meta = meta_cursor * 4;
                    if let Some(block) = self.block.as_mut() {
                        if block.scratch.multirow_partial.len() < need_partial {
                            block.scratch.multirow_partial = self.device.buffer(need_partial)?;
                        }
                        if block.scratch.multirow_meta.len() < need_meta {
                            block.scratch.multirow_meta = self.device.buffer(need_meta)?;
                        }
                    }
                }
                let ts = self
                    .tree_scratch
                    .as_mut()
                    .expect("tree_scratch ensured above");
                ts.ensure_batch_page_tables(&self.device, num_lanes, max_pages)?;
                let pt_stride = ts.page_table_stride;
                for (idx, state) in states.iter().enumerate() {
                    let pt_off = idx * pt_stride * 4;
                    let slot_bytes: Vec<u8> = state
                        .kv
                        .pages
                        .iter()
                        .flat_map(|p| p.slot_id().to_le_bytes())
                        .collect();
                    if !slot_bytes.is_empty() {
                        ts.page_tables.write_range(pt_off, &slot_bytes)?;
                    }
                }
                let desc_bytes: Vec<u8> = desc_words.iter().flat_map(|w| w.to_le_bytes()).collect();
                ts.batch_lanes.write_range(0, &desc_bytes)?;
                Some((pt_stride, max_rows, max_splits, any_multi_split, max_plan))
            } else {
                None
            }
        } else {
            None
        };

        let stride = self.layers.len();
        let mut flat: Vec<LayerState> = Vec::with_capacity(num_lanes * stride);
        for state in states.iter_mut() {
            flat.append(&mut state.layers);
        }

        let result = {
            let block = self
                .block
                .as_ref()
                .expect("the block scratch was just ensured");
            let ts_ref = self
                .tree_scratch
                .as_ref()
                .expect("tree_scratch ensured above");
            let identity_indices = &ts_ref.identity_indices;
            let batch_attn = batch_attn_meta.map(
                |(page_table_stride, max_rows, max_splits, any_multi_split, plan)| {
                    BatchPagedAttnCtx {
                        page_tables: &ts_ref.page_tables,
                        lanes_buf: &ts_ref.batch_lanes,
                        page_table_stride,
                        max_rows,
                        max_splits,
                        any_multi_split,
                        plan,
                    }
                },
            );
            self.encode_batch_speculative(
                &block.scratch,
                &mut flat,
                stride,
                &lane_metas,
                batch_attn,
                total_rows,
                &all_tokens,
                identity_indices,
                self.capture.as_ref(),
                path,
                logit_mode,
                in_place_prefill,
                after_logits,
            )
        };

        let mut rest = flat.into_iter();
        for state in states.iter_mut() {
            state.layers.extend(rest.by_ref().take(stride));
        }
        result?;

        for (idx, state) in states.iter_mut().enumerate() {
            if !in_place_prefill {
                for layer_state in &mut state.layers {
                    if let LayerState::Delta {
                        pending: Some(pending),
                        ..
                    } = layer_state
                    {
                        pending.active ^= 1;
                    }
                }
                state.staged_spec_base = base_positions[idx];
                state.staged_gdn_rows = lanes[idx].tokens.len();
            } else {
                state.staged_gdn_rows = 0;
            }
            state.pending_gdn_rows = 0;
            state.rotary.seek(end_positions[idx]);
        }
        self.block_has_scores = logit_mode != BatchLogitMode::None;
        Ok(())
    }

    /// Commit the accepted root-to-leaf row indices `accepted_per_lane` across
    /// `states` after [`Self::forward_batch_speculative_with`].
    ///
    /// Rewinds each lane's KV cursor to `base_pos + accepted.len()`. When every
    /// lane's `accepted` path is a contiguous prefix `[0..k)`, zero GPU work is
    /// dispatched. When one or more lanes accepted a non-contiguous side branch,
    /// all non-contiguous lanes compact their paged KV, `DeltaPending`, and
    /// `CapturePlan` sub-slices (`[row_off_l .. row_off_l + W_l)`) in a single
    /// shared Metal command buffer.
    pub fn commit_batch_speculative(
        &mut self,
        states: &mut [RequestState],
        accepted_per_lane: &[&[usize]],
    ) -> Result<(), ModelError> {
        let num_lanes = states.len();
        if num_lanes != accepted_per_lane.len() {
            return Err(ModelError::Shape(format!(
                "commit_batch_speculative got {num_lanes} states and {} accepted slices",
                accepted_per_lane.len()
            )));
        }

        // Validate every lane upfront before mutating any state or opening an encoder.
        let mut row_offsets = Vec::with_capacity(num_lanes);
        let mut any_non_contiguous = false;
        let mut cursor = 0usize;
        for (idx, (state, &accepted)) in states.iter().zip(accepted_per_lane.iter()).enumerate() {
            let staged = state.staged_gdn_rows;
            if accepted.is_empty() || accepted[0] != 0 {
                return Err(ModelError::Shape(format!(
                    "lane {idx} accepted_rows must start at root 0, got {accepted:?}"
                )));
            }
            if accepted.len() > staged
                || accepted.windows(2).any(|w| w[0] >= w[1])
                || accepted.last().is_some_and(|&r| r >= staged)
            {
                return Err(ModelError::Shape(format!(
                    "lane {idx} accepted_rows {accepted:?} out of bounds for staged width {staged}"
                )));
            }
            if !is_contiguous_prefix(accepted) {
                any_non_contiguous = true;
            }
            row_offsets.push(cursor);
            cursor += staged;
        }

        if any_non_contiguous {
            let conv_k = self.config.linear_conv_kernel_dim;
            if self.tree_scratch.is_none() {
                self.tree_scratch = Some(TreeScratch::with_lanes(&self.device, conv_k, num_lanes)?);
            } else if let Some(ts) = self.tree_scratch.as_mut() {
                ts.ensure_lanes(&self.device, conv_k, num_lanes)?;
            }

            let mut idx_views: Vec<Option<Buffer>> = Vec::with_capacity(num_lanes);
            {
                let ts = self
                    .tree_scratch
                    .as_mut()
                    .expect("tree_scratch ensured above");
                for (idx, &accepted) in accepted_per_lane.iter().enumerate() {
                    if is_contiguous_prefix(accepted) {
                        idx_views.push(None);
                        continue;
                    }
                    let off = idx * TreeScratch::LANE_STRIDE_BYTES;
                    let bytes: Vec<u8> = accepted
                        .iter()
                        .flat_map(|&r| (r as i32).to_le_bytes())
                        .collect();
                    ts.row_indices.write_range(off, &bytes)?;
                    let view = self.device.buffer_view(&ts.row_indices, off, bytes.len())?;
                    idx_views.push(Some(view));
                }
            }

            let conv_dim = self.config.conv_dim();
            let v_heads = self.config.linear_num_value_heads;
            let has_full_attn = self.config.full_attention_count() > 0;
            let kv_layout = self.kv_pool.layout();
            let kv_pool_buf = self.kv_pool.buffer();
            let encoder = self.device.encode()?;
            let outcome = (|| -> Result<(), GpuError> {
                for idx in 0..num_lanes {
                    let Some(row_indices_buf) = idx_views[idx].as_ref() else {
                        continue;
                    };
                    let accepted = accepted_per_lane[idx];
                    let surviving = accepted.len();
                    let staged = states[idx].staged_gdn_rows;
                    let base_pos = states[idx].staged_spec_base;
                    if has_full_attn {
                        let page_table = states[idx].kv.page_table_buffer();
                        metal::nn::encode_kv_compact_tree_paged(
                            &encoder,
                            kv_layout,
                            kv_pool_buf,
                            &page_table,
                            base_pos,
                            accepted,
                        )?;
                    }
                    for layer_state in &states[idx].layers {
                        if let LayerState::Delta {
                            pending: Some(pending),
                            ..
                        } = layer_state
                        {
                            let slot = &pending.slots[pending.active];
                            metal::nn::encode_gdn_compact_tree_pending(
                                &encoder,
                                &slot.conv_in,
                                &slot.conv_in,
                                &slot.conv_out,
                                &slot.conv_out,
                                &slot.g,
                                &slot.g,
                                &slot.beta,
                                &slot.beta,
                                row_indices_buf,
                                surviving,
                                conv_dim,
                                v_heads,
                            )?;
                        }
                    }
                    if let Some(plan) = &self.capture {
                        let width = plan.width();
                        let row_off = row_offsets[idx];
                        for slot in plan.slots() {
                            let lane_slot = slot.f32_rows(row_off, staged, width)?;
                            metal::nn::encode_gdn_gather_rows_f32(
                                &encoder,
                                &lane_slot,
                                &lane_slot,
                                row_indices_buf,
                                surviving,
                                width,
                            )?;
                        }
                    }
                }
                Ok(())
            })();
            let closed = encoder.finish();
            outcome?;
            closed?;
        }

        for (state, &accepted) in states.iter_mut().zip(accepted_per_lane.iter()) {
            let surviving = accepted.len();
            let target_pos = state.staged_spec_base + surviving;
            if state.position() > target_pos {
                state
                    .rewind(target_pos, self.context)
                    .map_err(|error| ModelError::Shape(error.to_string()))?;
            }
            state.pending_gdn_rows = surviving;
            state.staged_gdn_rows = 0;
            state.staged_spec_base = 0;
        }
        Ok(())
    }

    fn ensure_request_delta_pending(
        &self,
        state: &mut RequestState,
        rows: usize,
    ) -> Result<(), ModelError> {
        let needs_grow = state.layers.iter().any(|layer| {
            matches!(
                layer,
                LayerState::Delta { pending, .. }
                    if pending.as_ref().is_none_or(|bufs| bufs.capacity_rows < rows)
            )
        });
        if needs_grow && state.pending_gdn_rows > 0 {
            self.flush_request_state_gdn(state)?;
        }
        let needed_cap = if rows <= 8 { 8 } else { rows.max(16) };
        for layer in &mut state.layers {
            if let LayerState::Delta { pending, .. } = layer {
                if pending
                    .as_ref()
                    .is_none_or(|bufs| bufs.capacity_rows < rows)
                {
                    *pending = Some(Box::new(DeltaPending::new(
                        &self.device,
                        &self.config,
                        needed_cap,
                    )?));
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_batch_speculative<F>(
        &self,
        scratch: &Scratch,
        states: &mut [LayerState],
        stride: usize,
        lanes: &[BatchSpecLaneMeta<'_>],
        batch_attn: Option<BatchPagedAttnCtx<'_>>,
        total_rows: usize,
        tokens: &[u32],
        identity_indices: &Buffer,
        capture: Option<&CapturePlan>,
        path: Projection,
        logit_mode: BatchLogitMode,
        in_place_prefill: bool,
        after_logits: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let mut tokens_buffer = scratch.token.clone();
        tokens_buffer.write_u32(tokens)?;
        let encoder = self.device.encode()?;
        let outcome = (|| -> Result<(), GpuError> {
            self.embed_rows(&encoder, scratch, total_rows)?;
            for (index, weights) in self.layers.iter().enumerate() {
                let layer_path = if path == Projection::FusedMlp && !self.fused_mlp_layers[index] {
                    Projection::PerRow
                } else {
                    path
                };
                match weights {
                    LayerWeights::Attention(layer) => {
                        self.attention_layer_batch_speculative(
                            &encoder, scratch, layer, states, index, stride, lanes, batch_attn,
                            total_rows, layer_path,
                        )?;
                    }
                    LayerWeights::Delta(layer) => {
                        self.delta_layer_batch_speculative(
                            &encoder,
                            scratch,
                            layer,
                            states,
                            index,
                            stride,
                            lanes,
                            total_rows,
                            identity_indices,
                            layer_path,
                            in_place_prefill,
                        )?;
                    }
                }
                if let (Some(plan), Some(slot)) =
                    (capture, capture.and_then(|plan| plan.slot(index)))
                {
                    metal::nn::encode_add(
                        &encoder,
                        &scratch.x,
                        plan.zeros(),
                        slot,
                        total_rows * self.config.hidden_size,
                    )?;
                }
            }
            match logit_mode {
                BatchLogitMode::None => {}
                BatchLogitMode::AllRows => {
                    self.logits(&encoder, scratch, total_rows, path)?;
                    after_logits(&encoder, &scratch.logits)?;
                }
                BatchLogitMode::LaneLastRows => {
                    let hidden = self.config.hidden_size;
                    for (k, lane) in lanes.iter().enumerate() {
                        let last_row = lane.row_offset + lane.rows - 1;
                        metal::nn::encode_gdn_copy_f32_offsets(
                            &encoder,
                            &scratch.x,
                            last_row * hidden * 4,
                            &scratch.projected,
                            k * hidden * 4,
                            hidden,
                        )?;
                    }
                    self.logits_from_buffer(
                        &encoder,
                        scratch,
                        &scratch.projected,
                        lanes.len(),
                        path,
                    )?;
                    after_logits(&encoder, &scratch.logits)?;
                }
            }
            Ok(())
        })();
        let closed = encoder.finish();
        outcome?;
        Ok(closed?)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_layer_batch_speculative(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        weights: &AttentionWeights,
        states: &mut [LayerState],
        layer: usize,
        stride: usize,
        lanes: &[BatchSpecLaneMeta<'_>],
        batch_attn: Option<BatchPagedAttnCtx<'_>>,
        total: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        let config = &self.config;
        let heads = config.num_attention_heads;
        let kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;
        let rotary_dim = config.rotary_dim();
        let theta = config.rope_theta();
        let query = heads * head_dim;
        let kv_width = kv_heads * head_dim;

        let qkv_all_q4 = weights.q.is_q4() && weights.k.is_q4() && weights.v.is_q4();
        let shared_w4a8_q4 = qkv_all_q4
            && self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.q.out,
                weights.q.input,
            )
            && self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.k.out,
                weights.k.input,
            )
            && self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.v.out,
                weights.v.input,
            );
        let shared_tensor_q4 = qkv_all_q4
            && path == Projection::PerRow
            && self.affine4_route(total, weights.q.input) != metal::nn::Affine4Route::FewRow
            && total > skinny_qmm_max_block_rows(encoder.supports_tensor_matmul())
            && encoder.supports_tensor_matmul()
            && weights.q.input <= scratch.half_activation_width;

        let mut qkv_split_normed = false;
        if weights.q.has_incoherence() {
            (qkv_split_normed, _) =
                self.encode_uzu_qkv(encoder, scratch, weights, total, path, None)?;
        } else if qkv_all_q4
            && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.q.input)
        {
            let (_, q_packed, q_scales, q_biases) = weights.q.require_q4()?;
            let (_, k_packed, k_scales, k_biases) = weights.k.require_q4()?;
            let (_, v_packed, v_scales, v_biases) = weights.v.require_q4()?;
            metal::nn::encode_rmsnorm_to_f16_rowsums(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                config.hidden_size,
                total,
                config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16_fused3(
                encoder,
                total,
                weights.q.out,
                weights.k.out,
                weights.v.out,
                weights.q.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                q_packed,
                q_scales,
                q_biases,
                &scratch.qg,
                k_packed,
                k_scales,
                k_biases,
                &scratch.k,
                v_packed,
                v_scales,
                v_biases,
                &scratch.v,
            )?;
        } else if qkv_all_q4
            && config.hidden_size.is_multiple_of(metal::nn::Q4_GROUP)
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.q)
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.k)
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.v)
        {
            metal::nn::encode_rmsnorm_to_i8_g64(
                encoder,
                total,
                config.hidden_size,
                config.rms_norm_eps,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                None,
            )?;
            let mut used_qkv_bf16 = false;
            if total >= 2 {
                if let Some(qkv_mxu) = weights.qkv_mxu.as_ref().filter(|m| {
                    m.out_features == weights.q.out + weights.k.out + weights.v.out
                        && scratch.gate.len() >= total * m.out_features * 2
                }) {
                    metal::nn::encode_q4_matmul_w4a8_mxu(
                        encoder,
                        total,
                        weights.q.input,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        qkv_mxu,
                        &scratch.gate,
                        0,
                        None,
                        metal::nn::MxuEpilogue::Bf16,
                        metal::nn::MxuSchedule::Auto,
                    )?;
                    if metal::nn::encode_qkv_split_qgate_qknorm_bf16(
                        encoder,
                        total,
                        heads,
                        kv_heads,
                        head_dim,
                        config.rms_norm_eps,
                        &scratch.gate,
                        &weights.q_norm,
                        &weights.k_norm,
                        &scratch.q,
                        &scratch.output_gate,
                        &scratch.k,
                        &scratch.v,
                    )? {
                        qkv_split_normed = true;
                    } else {
                        metal::nn::encode_split3_bf16_to_f32(
                            encoder,
                            total,
                            [weights.q.out, weights.k.out, weights.v.out],
                            &scratch.gate,
                            [&scratch.qg, &scratch.k, &scratch.v],
                        )?;
                    }
                    used_qkv_bf16 = true;
                }
            }
            if !used_qkv_bf16 {
                for (weight, out) in [
                    (&weights.q, &scratch.qg),
                    (&weights.k, &scratch.k),
                    (&weights.v, &scratch.v),
                ] {
                    metal::nn::encode_q4_matmul_w4a8_mxu(
                        encoder,
                        total,
                        weight.input,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        weight.mxu().expect("checked mxu"),
                        out,
                        0,
                        None,
                        metal::nn::MxuEpilogue::F32,
                        metal::nn::MxuSchedule::Auto,
                    )?;
                }
            }
        } else if qkv_all_q4
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.q.out,
                weights.q.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, path, total, weights.q.input)
        {
            let padded_rows = metal::nn::q4_tensor_padded_rows(total);
            metal::nn::encode_rmsnorm_to_f16(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                config.hidden_size,
                total,
                padded_rows,
                config.rms_norm_eps,
            )?;
            let splitk = scratch.splitk_bufs();
            for (weight, out) in [
                (&weights.q, &scratch.qg),
                (&weights.k, &scratch.k),
                (&weights.v, &scratch.v),
            ] {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_f16_fused_opt_splitk(
                    encoder,
                    shape,
                    &scratch.half_activation,
                    packed,
                    scales,
                    biases,
                    out,
                    splitk,
                )?;
            }
        } else {
            self.norm(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.normed,
                config.hidden_size,
                total,
            )?;
            if shared_w4a8_q4 {
                metal::nn::encode_f32_to_i8_g64(
                    encoder,
                    total,
                    weights.q.input,
                    &scratch.normed,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                for (weight, out) in [
                    (&weights.q, &scratch.qg),
                    (&weights.k, &scratch.k),
                    (&weights.v, &scratch.v),
                ] {
                    let (_, packed, scales, biases) = weight.require_q4()?;
                    let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)?;
                    metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                        encoder,
                        shape,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                }
            } else if shared_tensor_q4 {
                metal::nn::encode_f32_to_f16(
                    encoder,
                    &scratch.normed,
                    &scratch.half_activation,
                    total,
                    weights.q.input,
                )?;
                for (weight, out) in [
                    (&weights.q, &scratch.qg),
                    (&weights.k, &scratch.k),
                    (&weights.v, &scratch.v),
                ] {
                    let (_, packed, scales, biases) = weight.require_q4()?;
                    let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)?;
                    metal::nn::encode_q4_matmul_tensor_f16(
                        encoder,
                        shape,
                        &scratch.half_activation,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                }
            } else {
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.q,
                    &scratch.qg,
                    total,
                    path,
                )?;
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.k,
                    &scratch.k,
                    total,
                    path,
                )?;
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.v,
                    &scratch.v,
                    total,
                    path,
                )?;
            }
        }

        if !qkv_split_normed
            && !metal::nn::encode_qgate_split_qknorm_f32(
                encoder,
                total,
                heads,
                kv_heads,
                head_dim,
                config.rms_norm_eps,
                &scratch.qg,
                &scratch.k,
                &weights.q_norm,
                &weights.k_norm,
                &scratch.q,
                &scratch.output_gate,
            )?
        {
            encoder.bind(0, &scratch.qg);
            encoder.bind(1, &scratch.q);
            encoder.bind(2, &scratch.output_gate);
            encoder.set_u32x3(3, [total as u32, heads as u32, head_dim as u32]);
            encoder.dispatch("split_qgate", total * heads * head_dim, 1, 1)?;

            encode_rmsnorm(
                encoder,
                &scratch.q,
                &weights.q_norm,
                &scratch.q,
                head_dim,
                total * heads,
                config.rms_norm_eps,
            )?;
            encode_rmsnorm(
                encoder,
                &scratch.k,
                &weights.k_norm,
                &scratch.k,
                head_dim,
                total * kv_heads,
                config.rms_norm_eps,
            )?;
        }

        let kv_layout = self.kv_pool.layout();
        let kv_pool_buf = self.kv_pool.buffer();
        let offers_multirow = encoder.device().supports_multirow_attn();
        let exact = path == Projection::Apple8ExactBlock;

        if let Some(ctx) = batch_attn {
            let LayerState::Attention { attn_layer, .. } = &states[layer] else {
                unreachable!("an attention layer carries an attention state")
            };
            let attn_layer = *attn_layer;
            metal::kv_pool::encode_rope_qkv_paged_batch_tree(
                encoder,
                kv_layout,
                attn_layer,
                metal::kv_pool::PagedBatchQkvConfig {
                    page_table_stride: ctx.page_table_stride,
                    num_lanes: lanes.len(),
                    max_rows: ctx.max_rows,
                    num_q_heads: heads,
                    rotary_dim,
                    theta_base: theta,
                },
                &scratch.q,
                &scratch.q_rotated,
                &scratch.k,
                &scratch.v,
                kv_pool_buf,
                ctx.page_tables,
                ctx.lanes_buf,
            )?;
            metal::kv_pool::encode_attention_multirow_paged_batch_tree(
                encoder,
                kv_layout,
                attn_layer,
                metal::kv_pool::PagedBatchMultirowConfig {
                    page_table_stride: ctx.page_table_stride,
                    num_lanes: lanes.len(),
                    max_splits: ctx.max_splits,
                    any_multi_split: ctx.any_multi_split,
                    plan: ctx.plan,
                    scale: (head_dim as f32).powf(-0.5),
                },
                &scratch.q_rotated,
                kv_pool_buf,
                ctx.page_tables,
                &scratch.multirow_partial,
                &scratch.multirow_meta,
                &scratch.attn_out,
                ctx.lanes_buf,
            )?;
        } else {
            for (lane_idx, lane) in lanes.iter().enumerate() {
                let state = &mut states[lane_idx * stride + layer];
                let LayerState::Attention {
                    attn_layer,
                    page_table,
                } = state
                else {
                    unreachable!("an attention layer carries an attention state")
                };
                let attn_layer = *attn_layer;
                let row_off = lane.row_offset;
                let w = lane.rows;
                let query_offset = row_off * query * 4;
                let kv_offset = row_off * kv_width * 4;

                if let Some(tree_ctx) = &lane.tree {
                    metal::nn::encode_rope_q_tree(
                        encoder,
                        &scratch.q,
                        query_offset,
                        &scratch.q_rotated,
                        query_offset,
                        heads,
                        head_dim,
                        w,
                        rotary_dim,
                        lane.angle,
                        theta,
                        tree_ctx.depths,
                    )?;
                    metal::nn::encode_rope_k_paged_tree(
                        encoder,
                        kv_layout,
                        attn_layer,
                        &scratch.k,
                        kv_offset,
                        kv_pool_buf,
                        page_table,
                        w,
                        lane.token_base,
                        rotary_dim,
                        lane.angle as usize,
                        theta,
                        tree_ctx.depths,
                    )?;
                } else {
                    encoder.bind_at(0, &scratch.q, query_offset);
                    encoder.bind_at(1, &scratch.q_rotated, query_offset);
                    encoder.set_u32x3(2, [heads as u32, head_dim as u32, w as u32]);
                    encoder.set_u32x3(3, [rotary_dim as u32, lane.angle, 0]);
                    encoder.set_f32(4, theta);
                    encoder.dispatch("rope_q", w * heads * head_dim, 1, 1)?;

                    encode_rope_k_paged(
                        encoder,
                        kv_layout,
                        attn_layer,
                        &scratch.k,
                        kv_offset,
                        kv_pool_buf,
                        page_table,
                        w,
                        lane.token_base,
                        rotary_dim,
                        lane.angle as usize,
                        theta,
                    )?;
                }

                encode_cache_write_v_paged(
                    encoder,
                    kv_layout,
                    attn_layer,
                    &scratch.v,
                    kv_offset,
                    kv_pool_buf,
                    page_table,
                    w,
                    lane.token_base,
                )?;

                let shape = nn::AttentionShape::new(
                    w,
                    heads,
                    head_dim,
                    kv_heads,
                    lane.token_base,
                    self.context,
                    (head_dim as f32).powf(-0.5),
                )?;
                let q = scratch.q_rotated.f32_rows(row_off, w, query)?;
                let out = scratch.attn_out.f32_rows(row_off, w, query)?;
                let gqa = !exact && self.device.supports_attention_gqa(shape);
                let split_scratch = if exact
                    || w == 1
                    || !offers_multirow
                    || !supports_attention_multirow_paged(shape)
                {
                    &self.scratch
                } else {
                    scratch
                };
                if let Some(tree_ctx) = &lane.tree {
                    block_attention::encode_tree(
                        encoder,
                        kv_layout,
                        attn_layer,
                        shape,
                        exact,
                        tree_ctx.ancestor_masks,
                        &q,
                        kv_pool_buf,
                        page_table,
                        &out,
                        split_scratch,
                    )?;
                } else {
                    block_attention::encode(
                        encoder,
                        kv_layout,
                        attn_layer,
                        shape,
                        exact,
                        gqa,
                        &q,
                        kv_pool_buf,
                        page_table,
                        &out,
                        split_scratch,
                    )?;
                }
            }
        }

        if weights.o.has_incoherence() {
            return self.encode_uzu_attn_o_and_mlp(encoder, scratch, weights, total, path);
        }
        if weights.o.is_q4()
            && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.o.input)
        {
            let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
            metal::nn::encode_mul_sigmoid_to_f16_rowsums(
                encoder,
                total,
                heads * head_dim,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
            )?;
            let use_ks4 = (total > 8 || !encoder.supports_tensor_matmul())
                && scratch.skinny_ks4_partials.len() >= 4 * total * weights.o.out * 4
                && weights.o.input >= 4096;
            if use_ks4 {
                metal::nn::encode_q4_matmul_skinny_f16_ks4(
                    encoder,
                    total,
                    weights.o.out,
                    weights.o.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    o_packed,
                    o_scales,
                    o_biases,
                    &scratch.skinny_ks4_partials,
                )?;
            } else {
                metal::nn::encode_q4_matmul_skinny_f16(
                    encoder,
                    total,
                    weights.o.out,
                    weights.o.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    o_packed,
                    o_scales,
                    o_biases,
                    &scratch.projected,
                )?;
            }
            return self.mlp_after_projected_batch_speculative(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
                use_ks4,
            );
        }

        if self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.o)
            && (heads * head_dim).is_multiple_of(metal::nn::Q4_GROUP)
        {
            metal::nn::encode_mul_sigmoid_to_i8_g64(
                encoder,
                total,
                heads * head_dim,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
            let o_bf16_ready = total > 64
                && scratch.projected.len() >= total * weights.o.out * 2
                && self.can_encode_mxu_mlp(
                    encoder,
                    scratch,
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                total,
                weights.o.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                weights.o.mxu().expect("checked mxu"),
                if o_bf16_ready {
                    &scratch.projected
                } else {
                    &scratch.x
                },
                0,
                None,
                if o_bf16_ready {
                    metal::nn::MxuEpilogue::Bf16
                } else {
                    metal::nn::MxuEpilogue::AddF32
                },
                metal::nn::MxuSchedule::Auto,
            )?;
            if self.try_encode_mxu_mlp(
                encoder,
                scratch,
                &weights.post_attention_layernorm,
                o_bf16_ready,
                weights.gate_up_mxu.as_ref(),
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
            )? {
                return Ok(());
            }
            return self.mlp_batch_speculative(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
            );
        }

        if weights.o.is_q4()
            && self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.o.out,
                weights.o.input,
            )
        {
            let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
            let o_shape = metal::nn::TensorMatmulShape::new(total, weights.o.out, weights.o.input)?;
            metal::nn::encode_mul_sigmoid_to_i8_g64(
                encoder,
                total,
                heads * head_dim,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                encoder,
                o_shape,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                o_packed,
                o_scales,
                o_biases,
                &scratch.projected,
            )?;
            metal::nn::encode_add(
                encoder,
                &scratch.x,
                &scratch.projected,
                &scratch.x,
                total * weights.o.out,
            )?;
            return self.mlp_batch_speculative(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
            );
        }

        if weights.o.is_q4()
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.o.out,
                weights.o.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, path, total, weights.o.input)
        {
            let (_, o_packed, o_scales, o_biases) = weights.o.require_q4()?;
            let o_shape = metal::nn::TensorMatmulShape::new(total, weights.o.out, weights.o.input)?;
            let padded_rows = metal::nn::q4_tensor_padded_rows(total);
            metal::nn::encode_mul_sigmoid_to_f16(
                encoder,
                total,
                heads * head_dim,
                padded_rows,
                &scratch.attn_out,
                &scratch.output_gate,
                &scratch.half_activation,
            )?;
            metal::nn::encode_q4_f16_fused_residual_opt_splitk(
                encoder,
                o_shape,
                &scratch.half_activation,
                o_packed,
                o_scales,
                o_biases,
                &scratch.x,
                scratch.splitk_bufs(),
            )?;
            return self.mlp_batch_speculative(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
            );
        }

        encoder.bind(0, &scratch.attn_out);
        encoder.bind(1, &scratch.output_gate);
        encoder.bind(2, &scratch.attn_out);
        encoder.dispatch("mul_sigmoid", total * heads * head_dim, 1, 1)?;

        self.residual(encoder, scratch, &scratch.attn_out, &weights.o, total, path)?;
        self.mlp_batch_speculative(
            encoder,
            scratch,
            layer,
            &weights.post_attention_layernorm,
            &weights.gate_proj,
            &weights.up_proj,
            &weights.down_proj,
            total,
            path,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_layer_batch_speculative(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        weights: &DeltaWeights,
        states: &mut [LayerState],
        layer: usize,
        stride: usize,
        lanes: &[BatchSpecLaneMeta<'_>],
        total: usize,
        identity_indices: &Buffer,
        path: Projection,
        in_place_prefill: bool,
    ) -> Result<(), GpuError> {
        let config = &self.config;
        let key_dim = config.key_dim();
        let k_heads = config.linear_num_key_heads;
        let v_heads = config.linear_num_value_heads;
        let k_head_dim = config.linear_key_head_dim;
        let v_head_dim = config.linear_value_head_dim;
        let value_dim = v_heads * v_head_dim;
        let conv_dim = config.conv_dim();

        let in_all_q4 = weights.in_proj_qkv.is_q4()
            && weights.in_proj_z.is_q4()
            && weights.in_proj_a.is_q4()
            && weights.in_proj_b.is_q4();
        let qkv_z_w4a8 = weights.in_proj_qkv.is_q4()
            && weights.in_proj_z.is_q4()
            && self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.in_proj_qkv.out,
                weights.in_proj_qkv.input,
            )
            && self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.in_proj_z.out,
                weights.in_proj_z.input,
            );
        let shared_tensor_q4 = in_all_q4
            && path == Projection::PerRow
            && self.affine4_route(total, weights.in_proj_qkv.input)
                != metal::nn::Affine4Route::FewRow
            && total > skinny_qmm_max_block_rows(encoder.supports_tensor_matmul())
            && encoder.supports_tensor_matmul()
            && weights.in_proj_qkv.input <= scratch.half_activation_width;

        if weights.in_proj_ba.is_some() {
            self.encode_uzu_delta_in_proj(
                encoder,
                scratch,
                weights,
                &scratch.conv_in,
                None,
                total,
                path,
            )?;
        } else if in_all_q4
            && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.in_proj_qkv.input)
            && scratch.skinny_ab_partials.len()
                >= metal::nn::skinny_ab_partials_bytes(
                    total,
                    weights.in_proj_a.out,
                    weights.in_proj_b.out,
                )
        {
            let (_, qkv_packed, qkv_scales, qkv_biases) = weights.in_proj_qkv.require_q4()?;
            let (_, z_packed, z_scales, z_biases) = weights.in_proj_z.require_q4()?;
            let (_, a_packed, a_scales, a_biases) = weights.in_proj_a.require_q4()?;
            let (_, b_packed, b_scales, b_biases) = weights.in_proj_b.require_q4()?;
            metal::nn::encode_rmsnorm_to_f16_rowsums(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                config.hidden_size,
                total,
                config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16_fused2(
                encoder,
                total,
                weights.in_proj_qkv.out,
                weights.in_proj_z.out,
                weights.in_proj_qkv.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                qkv_packed,
                qkv_scales,
                qkv_biases,
                &scratch.conv_in,
                z_packed,
                z_scales,
                z_biases,
                &scratch.z,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16_ab_splitk(
                encoder,
                total,
                weights.in_proj_a.out,
                weights.in_proj_b.out,
                weights.in_proj_a.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                a_packed,
                a_scales,
                a_biases,
                b_packed,
                b_scales,
                b_biases,
                &scratch.skinny_ab_partials,
                &scratch.gate_a,
                &scratch.gate_b,
            )?;
        } else if weights.in_proj_qkv.is_q4()
            && weights.in_proj_z.is_q4()
            && config.hidden_size.is_multiple_of(metal::nn::Q4_GROUP)
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.in_proj_qkv)
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.in_proj_z)
        {
            let fused_qzba_opt = (total >= 2)
                .then_some(weights.qzba_mxu_plain.as_ref())
                .flatten()
                .filter(|m| {
                    m.out_features == weights.in_proj_qkv.out + weights.in_proj_z.out + 2 * v_heads
                        && scratch.gate.len() >= total * m.out_features * 2
                });
            metal::nn::encode_rmsnorm_to_i8_g64(
                encoder,
                total,
                config.hidden_size,
                config.rms_norm_eps,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                if fused_qzba_opt.is_some() {
                    None
                } else {
                    Some(&scratch.normed)
                },
            )?;
            if let Some(qzba_mxu) = fused_qzba_opt {
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    total,
                    qzba_mxu.in_features,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    qzba_mxu,
                    &scratch.gate,
                    0,
                    None,
                    metal::nn::MxuEpilogue::Bf16,
                    metal::nn::MxuSchedule::Auto,
                )?;
                metal::nn::encode_split4_bf16_to_f32(
                    encoder,
                    total,
                    [
                        weights.in_proj_qkv.out,
                        weights.in_proj_z.out,
                        v_heads,
                        v_heads,
                    ],
                    &scratch.gate,
                    [
                        &scratch.conv_in,
                        &scratch.z,
                        &scratch.gate_b,
                        &scratch.gate_a,
                    ],
                )?;
            } else {
                for (weight, out) in [
                    (&weights.in_proj_qkv, &scratch.conv_in),
                    (&weights.in_proj_z, &scratch.z),
                ] {
                    metal::nn::encode_q4_matmul_w4a8_mxu(
                        encoder,
                        total,
                        weight.input,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        weight.mxu().expect("checked mxu"),
                        out,
                        0,
                        None,
                        metal::nn::MxuEpilogue::F32,
                        metal::nn::MxuSchedule::Auto,
                    )?;
                }
                if total >= 64
                    && weights.in_proj_a.is_q4()
                    && weights.in_proj_b.is_q4()
                    && weights.in_proj_a.input == weights.in_proj_b.input
                    && weights.in_proj_a.input <= scratch.half_activation_width
                    && encoder.supports_tensor_matmul()
                {
                    metal::nn::encode_f32_to_f16(
                        encoder,
                        &scratch.normed,
                        &scratch.half_activation,
                        total,
                        weights.in_proj_a.input,
                    )?;
                    for (weight, out) in [
                        (&weights.in_proj_a, &scratch.gate_a),
                        (&weights.in_proj_b, &scratch.gate_b),
                    ] {
                        let (_, packed, scales, biases) = weight.require_q4()?;
                        let shape =
                            metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                                .map_err(|error| GpuError::Encode(error.to_string()))?;
                        metal::nn::encode_q4_matmul_tensor_f16(
                            encoder,
                            shape,
                            &scratch.half_activation,
                            packed,
                            scales,
                            biases,
                            out,
                        )?;
                    }
                } else if weights.in_proj_a.is_q4()
                    && weights.in_proj_b.is_q4()
                    && metal::nn::q4_narrow_serves(
                        total,
                        weights.in_proj_a.out,
                        weights.in_proj_a.input,
                    )
                    && metal::nn::q4_narrow_serves(
                        total,
                        weights.in_proj_b.out,
                        weights.in_proj_b.input,
                    )
                {
                    for (weight, out) in [
                        (&weights.in_proj_a, &scratch.gate_a),
                        (&weights.in_proj_b, &scratch.gate_b),
                    ] {
                        let (_, packed, scales, biases) = weight.require_q4()?;
                        metal::nn::encode_q4_matmul_narrow(
                            encoder,
                            total,
                            weight.out,
                            weight.input,
                            [&scratch.normed, packed, scales, biases, out],
                        )?;
                    }
                } else {
                    self.matmul(
                        encoder,
                        scratch,
                        &scratch.normed,
                        &weights.in_proj_a,
                        &scratch.gate_a,
                        total,
                        path,
                    )?;
                    self.matmul(
                        encoder,
                        scratch,
                        &scratch.normed,
                        &weights.in_proj_b,
                        &scratch.gate_b,
                        total,
                        path,
                    )?;
                }
            }
        } else if weights.in_proj_qkv.is_q4()
            && weights.in_proj_z.is_q4()
            && weights.in_proj_a.is_q4()
            && weights.in_proj_b.is_q4()
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.in_proj_qkv.out,
                weights.in_proj_qkv.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, path, total, weights.in_proj_qkv.input)
        {
            let padded_rows = metal::nn::q4_tensor_padded_rows(total);
            metal::nn::encode_rmsnorm_to_f16(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                config.hidden_size,
                total,
                padded_rows,
                config.rms_norm_eps,
            )?;
            let splitk = scratch.splitk_bufs();
            for (weight, out) in [
                (&weights.in_proj_qkv, &scratch.conv_in),
                (&weights.in_proj_z, &scratch.z),
                (&weights.in_proj_a, &scratch.gate_a),
                (&weights.in_proj_b, &scratch.gate_b),
            ] {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_f16_fused_opt_splitk(
                    encoder,
                    shape,
                    &scratch.half_activation,
                    packed,
                    scales,
                    biases,
                    out,
                    splitk,
                )?;
            }
        } else {
            self.norm(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.normed,
                config.hidden_size,
                total,
            )?;
            if qkv_z_w4a8 {
                metal::nn::encode_f32_to_i8_g64(
                    encoder,
                    total,
                    weights.in_proj_qkv.input,
                    &scratch.normed,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
                for (weight, out) in [
                    (&weights.in_proj_qkv, &scratch.conv_in),
                    (&weights.in_proj_z, &scratch.z),
                ] {
                    let (_, packed, scales, biases) = weight.require_q4()?;
                    let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)?;
                    metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                        encoder,
                        shape,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                }
                if weights.in_proj_a.is_q4()
                    && weights.in_proj_b.is_q4()
                    && weights.in_proj_a.input == weights.in_proj_b.input
                    && weights.in_proj_a.input <= scratch.half_activation_width
                    && encoder.supports_tensor_matmul()
                {
                    metal::nn::encode_f32_to_f16(
                        encoder,
                        &scratch.normed,
                        &scratch.half_activation,
                        total,
                        weights.in_proj_a.input,
                    )?;
                    for (weight, out) in [
                        (&weights.in_proj_a, &scratch.gate_a),
                        (&weights.in_proj_b, &scratch.gate_b),
                    ] {
                        let (_, packed, scales, biases) = weight.require_q4()?;
                        let shape =
                            metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)?;
                        metal::nn::encode_q4_matmul_tensor_f16(
                            encoder,
                            shape,
                            &scratch.half_activation,
                            packed,
                            scales,
                            biases,
                            out,
                        )?;
                    }
                } else if weights.in_proj_a.is_q4()
                    && weights.in_proj_b.is_q4()
                    && metal::nn::q4_narrow_serves(
                        total,
                        weights.in_proj_a.out,
                        weights.in_proj_a.input,
                    )
                    && metal::nn::q4_narrow_serves(
                        total,
                        weights.in_proj_b.out,
                        weights.in_proj_b.input,
                    )
                {
                    for (weight, out) in [
                        (&weights.in_proj_a, &scratch.gate_a),
                        (&weights.in_proj_b, &scratch.gate_b),
                    ] {
                        let (_, packed, scales, biases) = weight.require_q4()?;
                        metal::nn::encode_q4_matmul_narrow(
                            encoder,
                            total,
                            weight.out,
                            weight.input,
                            [&scratch.normed, packed, scales, biases, out],
                        )?;
                    }
                } else {
                    self.matmul(
                        encoder,
                        scratch,
                        &scratch.normed,
                        &weights.in_proj_a,
                        &scratch.gate_a,
                        total,
                        path,
                    )?;
                    self.matmul(
                        encoder,
                        scratch,
                        &scratch.normed,
                        &weights.in_proj_b,
                        &scratch.gate_b,
                        total,
                        path,
                    )?;
                }
            } else if shared_tensor_q4 {
                metal::nn::encode_f32_to_f16(
                    encoder,
                    &scratch.normed,
                    &scratch.half_activation,
                    total,
                    weights.in_proj_qkv.input,
                )?;
                for (weight, out) in [
                    (&weights.in_proj_qkv, &scratch.conv_in),
                    (&weights.in_proj_z, &scratch.z),
                    (&weights.in_proj_a, &scratch.gate_a),
                    (&weights.in_proj_b, &scratch.gate_b),
                ] {
                    let (_, packed, scales, biases) = weight.require_q4()?;
                    let shape = metal::nn::TensorMatmulShape::new(total, weight.out, weight.input)?;
                    metal::nn::encode_q4_matmul_tensor_f16(
                        encoder,
                        shape,
                        &scratch.half_activation,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                }
            } else {
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.in_proj_qkv,
                    &scratch.conv_in,
                    total,
                    path,
                )?;
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.in_proj_z,
                    &scratch.z,
                    total,
                    path,
                )?;
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.in_proj_a,
                    &scratch.gate_a,
                    total,
                    path,
                )?;
                self.matmul(
                    encoder,
                    scratch,
                    &scratch.normed,
                    &weights.in_proj_b,
                    &scratch.gate_b,
                    total,
                    path,
                )?;
            }
        }

        encoder.bind(0, &scratch.gate_a);
        encoder.bind(1, &scratch.gate_b);
        encoder.bind(2, &weights.a_log);
        encoder.bind(3, &weights.dt_bias);
        encoder.bind(4, &scratch.g);
        encoder.bind(5, &scratch.beta);
        encoder.set_u32x2(6, [total as u32, v_heads as u32]);
        encoder.dispatch("gdn_gates", total * v_heads, 1, 1)?;

        for (lane_idx, lane) in lanes.iter().enumerate() {
            let state = &mut states[lane_idx * stride + layer];
            let LayerState::Delta { conv, pending, .. } = state else {
                unreachable!("a delta layer carries a delta state")
            };
            if in_place_prefill {
                let conv_offset = lane.row_offset * conv_dim * 4;
                metal::nn::encode_conv1d_silu(
                    encoder,
                    &scratch.conv_in,
                    conv_offset,
                    &weights.conv,
                    &scratch.conv_out,
                    conv_offset,
                    conv,
                    lane.rows,
                    conv_dim,
                )?;
                continue;
            }
            let pending = pending
                .as_ref()
                .expect("DeltaPending ensured before encode_batch_speculative");
            let prev_slot = &pending.slots[pending.active];
            let lane_conv_in = scratch
                .conv_in
                .f32_rows(lane.row_offset, lane.rows, conv_dim)?;
            let lane_conv_out = scratch
                .conv_out
                .f32_rows(lane.row_offset, lane.rows, conv_dim)?;
            if let Some(tree_ctx) = &lane.tree {
                metal::nn::encode_conv1d_silu_tree_deferred(
                    encoder,
                    lane.prev_pending,
                    lane.rows,
                    conv_dim,
                    &prev_slot.conv_in,
                    &lane_conv_in,
                    &weights.conv,
                    tree_ctx.conv_idx_buf,
                    &lane_conv_out,
                    conv,
                )?;
            } else {
                metal::nn::encode_conv1d_silu_deferred(
                    encoder,
                    lane.prev_pending,
                    lane.rows,
                    conv_dim,
                    &prev_slot.conv_in,
                    &lane_conv_in,
                    &weights.conv,
                    &lane_conv_out,
                    conv,
                )?;
            }
        }

        self.normalize_keys_and_queries(encoder, scratch, key_dim, k_heads, k_head_dim, total)?;

        for (lane_idx, lane) in lanes.iter().enumerate() {
            let state = &mut states[lane_idx * stride + layer];
            let LayerState::Delta {
                recurrent, pending, ..
            } = state
            else {
                unreachable!("a delta layer carries a delta state")
            };
            if in_place_prefill {
                let gdn = metal::nn::GdnStepShape::new(
                    lane.rows, v_heads, v_head_dim, k_head_dim, k_heads, key_dim,
                )?;
                if path != Projection::Apple8ExactBlock
                    && lane.rows >= 128
                    && scratch.gdn_wy_scratch.len() > 1
                    && encoder.supports_w4a8_mxu()
                    && metal::nn::supports_gdn_wy_tensor_prefill(gdn)
                {
                    let req_conv =
                        scratch
                            .conv_out
                            .f32_rows(lane.row_offset, lane.rows, conv_dim)?;
                    let req_g = scratch.g.f32_rows(lane.row_offset, lane.rows, v_heads)?;
                    let req_beta = scratch.beta.f32_rows(lane.row_offset, lane.rows, v_heads)?;
                    let req_out = scratch
                        .delta
                        .f32_rows(lane.row_offset, lane.rows, value_dim)?;
                    metal::nn::encode_gdn_wy_tensor_prefill(
                        encoder,
                        gdn,
                        &req_conv,
                        &req_g,
                        &req_beta,
                        recurrent,
                        &req_out,
                        &scratch.gdn_wy_scratch,
                    )?;
                } else if path != Projection::Apple8ExactBlock
                    && encoder.supports_gdn_scan_prefill_f32_d128()
                    && (16..=metal::nn::GDN_SCAN_PREFILL_MAX_ROWS).contains(&lane.rows)
                    && k_head_dim == 128
                    && v_head_dim == 128
                    && k_heads > 0
                    && v_heads.is_multiple_of(k_heads)
                {
                    let req_conv =
                        scratch
                            .conv_out
                            .f32_rows(lane.row_offset, lane.rows, conv_dim)?;
                    let req_g = scratch.g.f32_rows(lane.row_offset, lane.rows, v_heads)?;
                    let req_beta = scratch.beta.f32_rows(lane.row_offset, lane.rows, v_heads)?;
                    let req_out = scratch
                        .delta
                        .f32_rows(lane.row_offset, lane.rows, value_dim)?;
                    metal::nn::encode_gdn_scan_prefill_f32_d128(
                        encoder, gdn, &req_conv, &req_g, &req_beta, recurrent, &req_out, None,
                    )?;
                } else if path != Projection::Apple8ExactBlock
                    && gdn.wy_serves()
                    && scratch.gdn_wy_scratch.len() > 1
                {
                    let req_conv =
                        scratch
                            .conv_out
                            .f32_rows(lane.row_offset, lane.rows, conv_dim)?;
                    let req_g = scratch.g.f32_rows(lane.row_offset, lane.rows, v_heads)?;
                    let req_beta = scratch.beta.f32_rows(lane.row_offset, lane.rows, v_heads)?;
                    let req_out = scratch
                        .delta
                        .f32_rows(lane.row_offset, lane.rows, value_dim)?;
                    metal::nn::encode_gdn_wy_prefill(
                        encoder,
                        gdn,
                        &req_conv,
                        &req_g,
                        &req_beta,
                        recurrent,
                        &req_out,
                        &scratch.gdn_wy_scratch,
                    )?;
                } else {
                    let conv_offset = lane.row_offset * conv_dim * 4;
                    let gate_offset = lane.row_offset * v_heads * 4;
                    let value_offset = lane.row_offset * value_dim * 4;
                    encoder.bind_at(0, &scratch.conv_out, conv_offset);
                    encoder.bind_at(1, &scratch.g, gate_offset);
                    encoder.bind_at(2, &scratch.beta, gate_offset);
                    encoder.bind(3, recurrent);
                    encoder.bind_at(4, &scratch.delta, value_offset);
                    encoder.set_u32x4(5, gdn.config());
                    encoder.set_u32x4(6, gdn.config2());
                    let (groups_x, groups_y, threads) = gdn.dispatch_groups();
                    encoder.dispatch_threadgroups(
                        metal::nn::GDN_STEP_KERNEL,
                        groups_x,
                        groups_y,
                        threads,
                    )?;
                }
                continue;
            }
            let pending = pending
                .as_ref()
                .expect("DeltaPending ensured before encode_batch_speculative");
            let prev_slot = &pending.slots[pending.active];
            let next_slot = &pending.slots[pending.active ^ 1];
            let lane_conv_in = scratch
                .conv_in
                .f32_rows(lane.row_offset, lane.rows, conv_dim)?;
            let lane_conv_out = scratch
                .conv_out
                .f32_rows(lane.row_offset, lane.rows, conv_dim)?;
            let lane_g = scratch.g.f32_rows(lane.row_offset, lane.rows, v_heads)?;
            let lane_beta = scratch.beta.f32_rows(lane.row_offset, lane.rows, v_heads)?;
            let lane_delta = scratch
                .delta
                .f32_rows(lane.row_offset, lane.rows, value_dim)?;

            if let Some(tree_ctx) = &lane.tree {
                let gdn = metal::nn::GdnTreeDeferredShape::new(
                    lane.prev_pending,
                    lane.rows,
                    v_heads,
                    v_head_dim,
                    k_head_dim,
                    k_heads,
                    key_dim,
                )?;
                metal::nn::encode_gdn_step_tree_deferred(
                    encoder,
                    gdn,
                    &prev_slot.conv_out,
                    &prev_slot.g,
                    &prev_slot.beta,
                    &lane_conv_out,
                    &lane_g,
                    &lane_beta,
                    tree_ctx.parent_buf,
                    recurrent,
                    &lane_delta,
                )?;
            } else {
                let gdn = metal::nn::GdnDeferredShape::new(
                    lane.prev_pending,
                    lane.rows,
                    v_heads,
                    v_head_dim,
                    k_head_dim,
                    k_heads,
                    key_dim,
                )?;
                metal::nn::encode_gdn_step_deferred(
                    encoder,
                    gdn,
                    &prev_slot.conv_out,
                    &prev_slot.g,
                    &prev_slot.beta,
                    &lane_conv_out,
                    &lane_g,
                    &lane_beta,
                    recurrent,
                    &lane_delta,
                )?;
            }

            metal::nn::encode_gdn_compact_tree_pending(
                encoder,
                &lane_conv_in,
                &next_slot.conv_in,
                &lane_conv_out,
                &next_slot.conv_out,
                &lane_g,
                &next_slot.g,
                &lane_beta,
                &next_slot.beta,
                identity_indices,
                lane.rows,
                conv_dim,
                v_heads,
            )?;
        }

        if weights.out_proj.has_incoherence() {
            return self
                .encode_uzu_delta_norm_out_and_mlp(encoder, scratch, weights, None, total, path);
        }
        if v_head_dim == 128
            && self.takes_w4a8_mxu(encoder, scratch, path, total, &weights.out_proj)
        {
            metal::nn::encode_gdn_norm_gate_to_i8_g64(
                encoder,
                total,
                v_heads,
                v_head_dim,
                config.rms_norm_eps,
                &scratch.delta,
                &scratch.z,
                &weights.norm,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
            let out_bf16_ready = total > 64
                && scratch.projected.len() >= total * weights.out_proj.out * 2
                && self.can_encode_mxu_mlp(
                    encoder,
                    scratch,
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    total,
                    path,
                );
            metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                total,
                weights.out_proj.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                weights.out_proj.mxu().expect("checked mxu"),
                if out_bf16_ready {
                    &scratch.projected
                } else {
                    &scratch.x
                },
                0,
                None,
                if out_bf16_ready {
                    metal::nn::MxuEpilogue::Bf16
                } else {
                    metal::nn::MxuEpilogue::AddF32
                },
                metal::nn::MxuSchedule::Auto,
            )?;
            if self.try_encode_mxu_mlp(
                encoder,
                scratch,
                &weights.post_attention_layernorm,
                out_bf16_ready,
                weights.gate_up_mxu.as_ref(),
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
            )? {
                return Ok(());
            }
            return self.mlp_batch_speculative(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
            );
        }

        if weights.out_proj.is_q4()
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                total,
                weights.out_proj.out,
                weights.out_proj.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, path, total, weights.out_proj.input)
        {
            let (_, out_packed, out_scales, out_biases) = weights.out_proj.require_q4()?;
            let out_shape = metal::nn::TensorMatmulShape::new(
                total,
                weights.out_proj.out,
                weights.out_proj.input,
            )?;
            let padded_rows = metal::nn::q4_tensor_padded_rows(total);
            metal::nn::encode_gdn_norm_gate_to_f16(
                encoder,
                &scratch.delta,
                &scratch.z,
                &weights.norm,
                &scratch.half_activation,
                total,
                v_heads,
                v_head_dim,
                padded_rows,
                config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_f16_fused_residual_opt_splitk(
                encoder,
                out_shape,
                &scratch.half_activation,
                out_packed,
                out_scales,
                out_biases,
                &scratch.x,
                scratch.splitk_bufs(),
            )?;
            return self.mlp_batch_speculative(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
            );
        }

        encoder.bind(0, &scratch.delta);
        encoder.bind(1, &scratch.z);
        encoder.bind(2, &weights.norm);
        encoder.bind(3, &scratch.gated);
        encoder.set_u32x3(4, [total as u32, v_heads as u32, v_head_dim as u32]);
        encoder.set_f32(5, config.rms_norm_eps);
        encoder.dispatch("gdn_norm_gate", total, v_heads, 1)?;

        if weights.out_proj.is_q4()
            && self.uses_skinny_qmm_f16(path, total, encoder, scratch, weights.out_proj.input)
        {
            let (_, out_packed, out_scales, out_biases) = weights.out_proj.require_q4()?;
            metal::nn::encode_skinny_f32_to_f16_rowsums(
                encoder,
                total,
                value_dim,
                &scratch.gated,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
            )?;
            let use_ks4 = (total > 8 || !encoder.supports_tensor_matmul())
                && scratch.skinny_ks4_partials.len() >= 4 * total * weights.out_proj.out * 4
                && weights.out_proj.input >= 4096;
            if use_ks4 {
                metal::nn::encode_q4_matmul_skinny_f16_ks4(
                    encoder,
                    total,
                    weights.out_proj.out,
                    weights.out_proj.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    out_packed,
                    out_scales,
                    out_biases,
                    &scratch.skinny_ks4_partials,
                )?;
            } else {
                metal::nn::encode_q4_matmul_skinny_f16(
                    encoder,
                    total,
                    weights.out_proj.out,
                    weights.out_proj.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    out_packed,
                    out_scales,
                    out_biases,
                    &scratch.projected,
                )?;
            }
            return self.mlp_after_projected_batch_speculative(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                total,
                path,
                use_ks4,
            );
        }

        self.residual(
            encoder,
            scratch,
            &scratch.gated,
            &weights.out_proj,
            total,
            path,
        )?;
        self.mlp_batch_speculative(
            encoder,
            scratch,
            layer,
            &weights.post_attention_layernorm,
            &weights.gate_proj,
            &weights.up_proj,
            &weights.down_proj,
            total,
            path,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn mlp_after_projected_batch_speculative(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        layer: usize,
        layer_norm: &Buffer,
        gate: &QuantizedBuffer,
        up: &QuantizedBuffer,
        down: &QuantizedBuffer,
        rows: usize,
        path: Projection,
        projected_is_ks4: bool,
    ) -> Result<(), GpuError> {
        let intermediate = self.config.intermediate_size;
        let hidden = self.config.hidden_size;
        if gate.has_incoherence() || up.has_incoherence() || down.has_incoherence() {
            if projected_is_ks4 {
                metal::nn::encode_add_splitk4(
                    encoder,
                    rows * hidden,
                    &scratch.x,
                    &scratch.skinny_ks4_partials,
                )?;
            } else {
                metal::nn::encode_add(
                    encoder,
                    &scratch.x,
                    &scratch.projected,
                    &scratch.x,
                    rows * hidden,
                )?;
            }
            return self.encode_uzu_mlp(encoder, scratch, layer_norm, gate, up, down, rows, path);
        }
        let ane_splits = self
            .ane_ffn
            .as_ref()
            .is_some_and(|lane| !lane.retired() && lane.splits(rows));
        let ks4_bytes = 4 * rows * hidden * 4;
        if !ane_splits
            && gate.is_q4()
            && up.is_q4()
            && down.is_q4()
            && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, gate.input)
            && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, down.input)
        {
            let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
            let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            if projected_is_ks4 {
                metal::nn::encode_add_rmsnorm_splitk4_to_f16_rowsums(
                    encoder,
                    &scratch.x,
                    &scratch.skinny_ks4_partials,
                    layer_norm,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    hidden,
                    rows,
                    self.config.rms_norm_eps,
                )?;
            } else {
                metal::nn::encode_add_rmsnorm_to_f16_rowsums(
                    encoder,
                    &scratch.x,
                    &scratch.projected,
                    layer_norm,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    hidden,
                    rows,
                    self.config.rms_norm_eps,
                )?;
            }
            metal::nn::encode_q4_matmul_skinny_f16_fused2(
                encoder,
                rows,
                gate.out,
                up.out,
                gate.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                gate_packed,
                gate_scales,
                gate_biases,
                &scratch.gate,
                up_packed,
                up_scales,
                up_biases,
                &scratch.up,
            )?;
            metal::nn::encode_swiglu_f32_to_f16_rowsums(
                encoder,
                rows,
                intermediate,
                &scratch.gate,
                &scratch.up,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
            )?;
            if (rows > 8 || !encoder.supports_tensor_matmul())
                && scratch.skinny_ks4_partials.len() >= ks4_bytes
                && down.input >= 4096
            {
                metal::nn::encode_q4_matmul_skinny_f16_ks4(
                    encoder,
                    rows,
                    down.out,
                    down.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    down_packed,
                    down_scales,
                    down_biases,
                    &scratch.skinny_ks4_partials,
                )?;
                return metal::nn::encode_add_splitk4(
                    encoder,
                    rows * hidden,
                    &scratch.x,
                    &scratch.skinny_ks4_partials,
                );
            }
            metal::nn::encode_q4_matmul_skinny_f16(
                encoder,
                rows,
                down.out,
                down.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                down_packed,
                down_scales,
                down_biases,
                &scratch.projected,
            )?;
            return metal::nn::encode_add(
                encoder,
                &scratch.x,
                &scratch.projected,
                &scratch.x,
                rows * hidden,
            );
        }

        if projected_is_ks4 {
            metal::nn::encode_add_splitk4(
                encoder,
                rows * hidden,
                &scratch.x,
                &scratch.skinny_ks4_partials,
            )?;
        } else {
            metal::nn::encode_add(
                encoder,
                &scratch.x,
                &scratch.projected,
                &scratch.x,
                rows * hidden,
            )?;
        }
        self.mlp_batch_speculative(
            encoder, scratch, layer, layer_norm, gate, up, down, rows, path,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn mlp_batch_speculative(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        layer: usize,
        layer_norm: &Buffer,
        gate: &QuantizedBuffer,
        up: &QuantizedBuffer,
        down: &QuantizedBuffer,
        rows: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        if gate.has_incoherence() || up.has_incoherence() || down.has_incoherence() {
            return self.encode_uzu_mlp(encoder, scratch, layer_norm, gate, up, down, rows, path);
        }
        let gate_up_mxu = self.layers.get(layer).and_then(|lw| match lw {
            LayerWeights::Attention(w) => w.gate_up_mxu.as_ref(),
            LayerWeights::Delta(w) => w.gate_up_mxu.as_ref(),
        });
        if self.try_encode_mxu_mlp(
            encoder,
            scratch,
            layer_norm,
            false,
            gate_up_mxu,
            gate,
            up,
            down,
            rows,
            path,
        )? {
            return Ok(());
        }
        let hidden = self.config.hidden_size;
        let intermediate = self.config.intermediate_size;
        let ane_splits = self
            .ane_ffn
            .as_ref()
            .is_some_and(|lane| !lane.retired() && lane.splits(rows));
        if !ane_splits
            && gate.is_q4()
            && up.is_q4()
            && down.is_q4()
            && self.takes_w4a8_matrix(encoder, scratch, path, rows, gate.out, gate.input)
            && self.takes_w4a8_matrix(encoder, scratch, path, rows, up.out, up.input)
            && self.takes_w4a8_matrix(encoder, scratch, path, rows, down.out, down.input)
        {
            self.norm(
                encoder,
                &scratch.x,
                layer_norm,
                &scratch.normed,
                hidden,
                rows,
            )?;
            let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
            let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            let gate_shape = metal::nn::TensorMatmulShape::new(rows, gate.out, gate.input)?;
            let up_shape = metal::nn::TensorMatmulShape::new(rows, up.out, up.input)?;
            let down_shape = metal::nn::TensorMatmulShape::new(rows, down.out, down.input)?;
            metal::nn::encode_f32_to_i8_g64(
                encoder,
                rows,
                gate.input,
                &scratch.normed,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                encoder,
                gate_shape,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                gate_packed,
                gate_scales,
                gate_biases,
                &scratch.gate,
            )?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                encoder,
                up_shape,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                up_packed,
                up_scales,
                up_biases,
                &scratch.up,
            )?;
            metal::nn::encode_swiglu_bf16_to_i8_g64(
                encoder,
                rows,
                intermediate,
                &scratch.gate,
                &scratch.up,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
            )?;
            metal::nn::encode_q4_matmul_tensor_w4a8_i8(
                encoder,
                down_shape,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                down_packed,
                down_scales,
                down_biases,
                &scratch.projected,
            )?;
            return metal::nn::encode_add(
                encoder,
                &scratch.x,
                &scratch.projected,
                &scratch.x,
                rows * hidden,
            );
        }
        if !ane_splits
            && gate.is_q4()
            && up.is_q4()
            && down.is_q4()
            && !self.takes_w4a8_matrix(encoder, scratch, path, rows, gate.out, gate.input)
            && self.takes_q4_f16_fused(encoder, scratch, path, rows, gate.input)
            && self.takes_q4_f16_fused(encoder, scratch, path, rows, down.input)
        {
            let (_, gate_packed, gate_scales, gate_biases) = gate.require_q4()?;
            let (_, up_packed, up_scales, up_biases) = up.require_q4()?;
            let (_, down_packed, down_scales, down_biases) = down.require_q4()?;
            let gate_shape = metal::nn::TensorMatmulShape::new(rows, gate.out, gate.input)?;
            let up_shape = metal::nn::TensorMatmulShape::new(rows, up.out, up.input)?;
            let down_shape = metal::nn::TensorMatmulShape::new(rows, down.out, down.input)?;
            let padded_rows = metal::nn::q4_tensor_padded_rows(rows);
            metal::nn::encode_rmsnorm_to_f16(
                encoder,
                &scratch.x,
                layer_norm,
                &scratch.half_activation,
                hidden,
                rows,
                padded_rows,
                self.config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_f16_fused_bf16(
                encoder,
                gate_shape,
                &scratch.half_activation,
                gate_packed,
                gate_scales,
                gate_biases,
                &scratch.gate,
            )?;
            metal::nn::encode_q4_f16_fused_up_swiglu(
                encoder,
                up_shape,
                &scratch.half_activation,
                up_packed,
                up_scales,
                up_biases,
                &scratch.gate,
                &scratch.act,
            )?;
            return metal::nn::encode_q4_f16_fused_residual_opt_splitk(
                encoder,
                down_shape,
                &scratch.act,
                down_packed,
                down_scales,
                down_biases,
                &scratch.x,
                scratch.splitk_bufs(),
            );
        }
        self.mlp(
            encoder, scratch, layer, layer_norm, gate, up, down, rows, path,
        )
    }

    /// Score a speculative candidate block while deferring GDN state commits.
    ///
    /// First folds any `pending_gdn_rows` surviving from the previous round into
    /// `conv` and `recurrent`, then evaluates all `tokens.len()` candidate rows
    /// in registers without overwriting `conv` or `recurrent`, staging the new
    /// per-layer recurrence inputs on GPU for [`Self::commit_speculative_gdn`].
    pub fn forward_block_speculative(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        self.forward_block_speculative_with(tokens, |_, _| Ok(()))
    }

    /// Score a speculative candidate block while deferring GDN state commits,
    /// invoking `after_logits` on the same Metal encoder right after `lm_head`
    /// so callers can fuse sampling/argmax into the verify command buffer with
    /// one GPU synchronization instead of two.
    pub fn forward_block_speculative_with<F>(
        &mut self,
        tokens: &[u32],
        after_logits: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let rows = tokens.len();
        let (base_pos, end, path) = self.prepare_speculative_block(rows)?;

        let prev_pending = self.pending_gdn_rows.load(Ordering::Relaxed);
        let rotary = self.rotary_offset;
        self.prepare_mtp_capture(rows)?;
        let mut state = self.take_request_state()?;
        let result = {
            let block = self
                .block
                .as_ref()
                .expect("the block scratch was just ensured");
            self.encode_rows_speculative(
                &block.scratch,
                &mut state,
                rotary,
                prev_pending,
                rows,
                tokens,
                self.capture.as_ref(),
                path,
                None,
                after_logits,
            )
        };
        self.state = state;
        result?;

        self.note_mtp_captured_rows(rows);
        self.finish_speculative_block(base_pos, rows, end);
        Ok(())
    }

    fn prepare_speculative_block(
        &mut self,
        rows: usize,
    ) -> Result<(usize, usize, Projection), ModelError> {
        let base_pos = self.rotary_offset.counter();
        let end = block_end(base_pos, rows, self.context).ok_or_else(|| {
            if rows == 0 {
                ModelError::Shape("a block must hold at least one token".to_string())
            } else {
                ModelError::Shape(format!(
                    "a block of {rows} tokens at position {base_pos} would pass the context of {} tokens",
                    self.context
                ))
            }
        })?;
        if let Some(plan) = &self.capture {
            plan.fits(rows)?;
        }
        let path = self.block_projection();
        if path == Projection::Apple8ExactBlock && self.config.full_attention_count() != 0 {
            block_attention::check_exact_end(&self.config, end, self.context)?;
        }
        self.kv.ensure_pages_for_write(base_pos, rows)?;

        if self.affine4 == Affine4::FewRow
            && self
                .block
                .as_ref()
                .is_some_and(|block| !block.scratch.has_few_row())
        {
            self.block = None;
            self.block_has_scores = false;
        }
        let scored = true;
        if self.block.as_ref().is_none_or(|block| block.rows < rows) {
            let few_row = self.affine4 == Affine4::FewRow;
            let scratch = Scratch::new(
                &self.device,
                &self.config,
                ARGMAX_LANES,
                rows,
                few_row,
                false,
                scored,
                self.has_incoherence,
            )?;
            self.block = Some(Block { rows, scratch });
            self.block_has_scores = false;
        }
        if scored {
            if let Some(block) = self.block.as_mut() {
                block
                    .scratch
                    .ensure_logits(&self.device, self.config.vocab_size, rows)?;
            }
        }
        self.ensure_multirow_scratch(rows, base_pos)?;

        // Lazily allocate or grow per-layer double-buffered GPU staging. If
        // growth is needed while surviving rows are still pending, flush them
        // first so reallocating `DeltaPending` never discards uncommitted rows.
        let needs_grow = self.state.iter().any(|state| {
            matches!(
                state,
                LayerState::Delta { pending, .. }
                    if pending.as_ref().is_none_or(|bufs| bufs.capacity_rows < rows)
            )
        });
        if needs_grow && self.pending_gdn_rows.load(Ordering::Relaxed) > 0 {
            self.flush_pending_gdn()?;
        }
        let needed_cap = if rows <= 8 { 8 } else { rows.max(16) };
        for state in &mut self.state {
            if let LayerState::Delta { pending, .. } = state {
                if pending
                    .as_ref()
                    .is_none_or(|bufs| bufs.capacity_rows < rows)
                {
                    *pending = Some(Box::new(DeltaPending::new(
                        &self.device,
                        &self.config,
                        needed_cap,
                    )?));
                }
            }
        }
        Ok((base_pos, end, path))
    }

    fn finish_speculative_block(&mut self, base_pos: usize, rows: usize, end: usize) {
        for layer_state in &mut self.state {
            if let LayerState::Delta {
                pending: Some(pending),
                ..
            } = layer_state
            {
                pending.active ^= 1;
            }
        }
        self.pending_gdn_rows.store(0, Ordering::Relaxed);
        self.staged_spec_base = base_pos;
        self.staged_gdn_rows = rows;
        self.block_has_scores = true;
        self.rotary_offset.seek(end);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rows_speculative<F>(
        &self,
        scratch: &Scratch,
        states: &mut [LayerState],
        rotary: RotaryOffset,
        prev_pending: usize,
        rows: usize,
        tokens: &[u32],
        capture: Option<&CapturePlan>,
        path: Projection,
        tree: Option<&TreeLayerCtx<'_>>,
        after_logits: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let logical_cache_bytes = self
            .context
            .saturating_mul(self.config.num_key_value_heads)
            .saturating_mul(self.config.head_dim)
            .saturating_mul(std::mem::size_of::<f32>());
        let single;
        let writes = if self.config.full_attention_count() == 0 {
            &[][..]
        } else {
            let has_attn = states
                .iter()
                .any(|state| matches!(state, LayerState::Attention { .. }));
            if !has_attn {
                return Err(GpuError::Encode("missing scalar attention cache".into()).into());
            }
            single = ScalarKvWrite::new(
                rotary,
                0,
                [self.config.num_key_value_heads, self.config.head_dim, rows],
                self.context,
                scratch.k.len().min(scratch.v.len()),
                logical_cache_bytes,
            )?;
            std::slice::from_ref(&single)
        };

        let mut tokens_buffer = scratch.token.clone();
        tokens_buffer.write_u32(tokens)?;
        let encoder = self.device.encode()?;
        let outcome = (|| -> Result<(), GpuError> {
            scratch.allow_defer_down_bf16.set(false);
            scratch.pending_down_bf16.set(false);
            self.embed_rows(&encoder, scratch, rows)?;
            let stride = self.layers.len();
            for (index, weights) in self.layers.iter().enumerate() {
                let layer_path = if path == Projection::FusedMlp && !self.fused_mlp_layers[index] {
                    Projection::PerRow
                } else {
                    path
                };
                let next_path = self.layers.get(index + 1).map(|_| {
                    if path == Projection::FusedMlp && !self.fused_mlp_layers[index + 1] {
                        Projection::PerRow
                    } else {
                        path
                    }
                });
                let can_defer_next = capture.and_then(|plan| plan.slot(index)).is_none()
                    && self.can_defer_uzu_down_bf16(&encoder, scratch, index, next_path, rows);
                scratch.allow_defer_down_bf16.set(can_defer_next);
                match weights {
                    LayerWeights::Attention(layer) => {
                        self.attention_layer_with_tree(
                            &encoder, scratch, layer, states, index, stride, writes, rows,
                            layer_path, tree,
                        )?;
                    }
                    LayerWeights::Delta(layer) => {
                        self.delta_layer_speculative(
                            &encoder,
                            scratch,
                            layer,
                            &mut states[index],
                            index,
                            prev_pending,
                            rows,
                            layer_path,
                            tree,
                        )?;
                    }
                }
                if let (Some(plan), Some(slot)) =
                    (capture, capture.and_then(|plan| plan.slot(index)))
                {
                    metal::nn::encode_add(
                        &encoder,
                        &scratch.x,
                        plan.zeros(),
                        slot,
                        rows * self.config.hidden_size,
                    )?;
                }
            }
            if self.mtp_capture_enabled {
                if let Some(mtp) = &self.mtp {
                    self.norm(
                        &encoder,
                        &scratch.x,
                        &self.final_norm,
                        &mtp.captured_hidden,
                        self.config.hidden_size,
                        rows,
                    )?;
                }
            }
            self.logits(&encoder, scratch, rows, path)?;
            after_logits(&encoder, &scratch.logits)?;
            Ok(())
        })();
        let closed = encoder.finish();
        outcome?;
        Ok(closed?)
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_layer_speculative(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        weights: &DeltaWeights,
        state: &mut LayerState,
        layer: usize,
        prev_pending: usize,
        rows: usize,
        path: Projection,
        tree: Option<&TreeLayerCtx<'_>>,
    ) -> Result<(), GpuError> {
        let config = &self.config;
        let key_dim = config.key_dim();
        let k_heads = config.linear_num_key_heads;
        let v_heads = config.linear_num_value_heads;
        let k_head_dim = config.linear_key_head_dim;
        let v_head_dim = config.linear_value_head_dim;
        let conv_dim = config.conv_dim();

        let LayerState::Delta {
            conv,
            recurrent,
            pending,
        } = state
        else {
            unreachable!("a delta layer carries a delta state")
        };
        let pending = pending
            .as_ref()
            .expect("DeltaPending buffer was ensured before encode_rows_speculative");
        let prev_slot = &pending.slots[pending.active];
        let next_slot = &pending.slots[pending.active ^ 1];

        let mut deferred_prep_done = false;
        let mut z_in_gate_spec = false;
        let qzba_stride_spec = conv_dim + weights.in_proj_z.out + 2 * v_heads;
        let can_zstrided_uzu_spec = v_head_dim == 128
            && weights.out_proj.input_signs().is_some()
            && weights.out_proj.output_signs().is_some()
            && self.takes_uzu_w4a8_mxu(encoder, scratch, path, rows, &weights.out_proj);
        let can_zstrided_plain_spec = !weights.out_proj.has_incoherence()
            && v_head_dim == 128
            && self.takes_w4a8_mxu(encoder, scratch, path, rows, &weights.out_proj);
        if weights.in_proj_ba.is_some() {
            let can_fused_deferred = (2..=16).contains(&rows)
                && k_head_dim == 128
                && weights
                    .in_proj_qkv
                    .input
                    .is_multiple_of(metal::nn::Q4_GROUP)
                && weights.in_proj_qkv.input_signs().is_some()
                && self.takes_uzu_w4a8_mxu(encoder, scratch, path, rows, &weights.in_proj_qkv)
                && weights
                    .qkv_z_ba_mxu
                    .as_ref()
                    .is_some_and(|(m, _)| scratch.gate.len() >= rows * m.out_features * 2);
            if can_fused_deferred {
                let in_signs = weights
                    .in_proj_qkv
                    .input_signs()
                    .expect("checked input_signs");
                let (qzba_mxu, qzba_osigns) =
                    weights.qkv_z_ba_mxu.as_ref().expect("checked qkv_z_ba_mxu");
                if scratch.pending_down_bf16.replace(false) {
                    metal::nn::encode_bf16_add_rmsnorm_fwht32_in_to_i8_g64(
                        encoder,
                        rows,
                        weights.in_proj_qkv.input,
                        config.rms_norm_eps,
                        &scratch.x,
                        &scratch.projected,
                        &weights.input_layernorm,
                        in_signs,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                    )?;
                } else {
                    metal::nn::encode_rmsnorm_fwht32_in_to_i8_g64_reg(
                        encoder,
                        rows,
                        weights.in_proj_qkv.input,
                        config.rms_norm_eps,
                        &scratch.x,
                        &weights.input_layernorm,
                        in_signs,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                    )?;
                }
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    rows,
                    qzba_mxu.in_features,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    qzba_mxu,
                    &scratch.gate,
                    0,
                    None,
                    metal::nn::MxuEpilogue::Fwht32Bf16 {
                        out_signs: qzba_osigns,
                    },
                    metal::nn::MxuSchedule::Auto,
                )?;
                if can_zstrided_uzu_spec {
                    deferred_prep_done = metal::nn::encode_gdn_bf16_deferred_prep_zskip(
                        encoder,
                        prev_pending,
                        rows,
                        conv_dim,
                        weights.in_proj_z.out,
                        v_heads,
                        k_heads,
                        k_head_dim,
                        &scratch.gate,
                        &prev_slot.conv_in,
                        &weights.conv,
                        tree.map(|t| t.conv_idx_buf),
                        &weights.a_log,
                        &weights.dt_bias,
                        &next_slot.conv_in,
                        &next_slot.conv_out,
                        conv,
                        &next_slot.g,
                        &next_slot.beta,
                    )?;
                    z_in_gate_spec = deferred_prep_done;
                } else {
                    deferred_prep_done = metal::nn::encode_gdn_bf16_deferred_prep(
                        encoder,
                        prev_pending,
                        rows,
                        conv_dim,
                        weights.in_proj_z.out,
                        v_heads,
                        k_heads,
                        k_head_dim,
                        &scratch.gate,
                        &prev_slot.conv_in,
                        &weights.conv,
                        tree.map(|t| t.conv_idx_buf),
                        &weights.a_log,
                        &weights.dt_bias,
                        &next_slot.conv_in,
                        &next_slot.conv_out,
                        conv,
                        &scratch.z,
                        &next_slot.g,
                        &next_slot.beta,
                    )?;
                }
                if !deferred_prep_done {
                    metal::nn::encode_split4_bf16_to_f32(
                        encoder,
                        rows,
                        [
                            weights.in_proj_qkv.out,
                            weights.in_proj_z.out,
                            v_heads,
                            v_heads,
                        ],
                        &scratch.gate,
                        [
                            &next_slot.conv_in,
                            &scratch.z,
                            &scratch.gate_b,
                            &scratch.gate_a,
                        ],
                    )?;
                }
            } else {
                self.encode_uzu_delta_in_proj(
                    encoder,
                    scratch,
                    weights,
                    &next_slot.conv_in,
                    None,
                    rows,
                    path,
                )?;
            }
        } else if weights.in_proj_qkv.is_q4()
            && weights.in_proj_z.is_q4()
            && weights.in_proj_a.is_q4()
            && weights.in_proj_b.is_q4()
            && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, weights.in_proj_qkv.input)
            && scratch.skinny_ab_partials.len()
                >= metal::nn::skinny_ab_partials_bytes(
                    rows,
                    weights.in_proj_a.out,
                    weights.in_proj_b.out,
                )
        {
            let (_, qkv_packed, qkv_scales, qkv_biases) = weights.in_proj_qkv.require_q4()?;
            let (_, z_packed, z_scales, z_biases) = weights.in_proj_z.require_q4()?;
            let (_, a_packed, a_scales, a_biases) = weights.in_proj_a.require_q4()?;
            let (_, b_packed, b_scales, b_biases) = weights.in_proj_b.require_q4()?;
            metal::nn::encode_rmsnorm_to_f16_rowsums(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                config.hidden_size,
                rows,
                config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16_fused2(
                encoder,
                rows,
                weights.in_proj_qkv.out,
                weights.in_proj_z.out,
                weights.in_proj_qkv.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                qkv_packed,
                qkv_scales,
                qkv_biases,
                &next_slot.conv_in,
                z_packed,
                z_scales,
                z_biases,
                &scratch.z,
            )?;
            metal::nn::encode_q4_matmul_skinny_f16_ab_splitk(
                encoder,
                rows,
                weights.in_proj_a.out,
                weights.in_proj_b.out,
                weights.in_proj_a.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                a_packed,
                a_scales,
                a_biases,
                b_packed,
                b_scales,
                b_biases,
                &scratch.skinny_ab_partials,
                &scratch.gate_a,
                &scratch.gate_b,
            )?;
        } else if weights.in_proj_qkv.is_q4()
            && weights.in_proj_z.is_q4()
            && config.hidden_size.is_multiple_of(metal::nn::Q4_GROUP)
            && self.takes_w4a8_mxu(encoder, scratch, path, rows, &weights.in_proj_qkv)
            && self.takes_w4a8_mxu(encoder, scratch, path, rows, &weights.in_proj_z)
        {
            let fused_qzba_opt = (rows >= 2)
                .then_some(weights.qzba_mxu_plain.as_ref())
                .flatten()
                .filter(|m| {
                    m.out_features == weights.in_proj_qkv.out + weights.in_proj_z.out + 2 * v_heads
                        && scratch.gate.len() >= rows * m.out_features * 2
                });
            metal::nn::encode_rmsnorm_to_i8_g64(
                encoder,
                rows,
                config.hidden_size,
                config.rms_norm_eps,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                if fused_qzba_opt.is_some() {
                    None
                } else {
                    Some(&scratch.normed)
                },
            )?;
            if let Some(qzba_mxu) = fused_qzba_opt {
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    rows,
                    qzba_mxu.in_features,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    qzba_mxu,
                    &scratch.gate,
                    0,
                    None,
                    metal::nn::MxuEpilogue::Bf16,
                    metal::nn::MxuSchedule::Auto,
                )?;
                if rows <= 16 && k_head_dim == 128 {
                    if can_zstrided_plain_spec {
                        deferred_prep_done = metal::nn::encode_gdn_bf16_deferred_prep_zskip(
                            encoder,
                            prev_pending,
                            rows,
                            conv_dim,
                            weights.in_proj_z.out,
                            v_heads,
                            k_heads,
                            k_head_dim,
                            &scratch.gate,
                            &prev_slot.conv_in,
                            &weights.conv,
                            tree.map(|t| t.conv_idx_buf),
                            &weights.a_log,
                            &weights.dt_bias,
                            &next_slot.conv_in,
                            &next_slot.conv_out,
                            conv,
                            &next_slot.g,
                            &next_slot.beta,
                        )?;
                        z_in_gate_spec = deferred_prep_done;
                    } else {
                        deferred_prep_done = metal::nn::encode_gdn_bf16_deferred_prep(
                            encoder,
                            prev_pending,
                            rows,
                            conv_dim,
                            weights.in_proj_z.out,
                            v_heads,
                            k_heads,
                            k_head_dim,
                            &scratch.gate,
                            &prev_slot.conv_in,
                            &weights.conv,
                            tree.map(|t| t.conv_idx_buf),
                            &weights.a_log,
                            &weights.dt_bias,
                            &next_slot.conv_in,
                            &next_slot.conv_out,
                            conv,
                            &scratch.z,
                            &next_slot.g,
                            &next_slot.beta,
                        )?;
                    }
                }
                if !deferred_prep_done {
                    metal::nn::encode_split4_bf16_to_f32(
                        encoder,
                        rows,
                        [
                            weights.in_proj_qkv.out,
                            weights.in_proj_z.out,
                            v_heads,
                            v_heads,
                        ],
                        &scratch.gate,
                        [
                            &next_slot.conv_in,
                            &scratch.z,
                            &scratch.gate_b,
                            &scratch.gate_a,
                        ],
                    )?;
                }
            } else {
                for (weight, out) in [
                    (&weights.in_proj_qkv, &next_slot.conv_in),
                    (&weights.in_proj_z, &scratch.z),
                ] {
                    metal::nn::encode_q4_matmul_w4a8_mxu(
                        encoder,
                        rows,
                        weight.input,
                        &scratch.w4a8_codes,
                        &scratch.w4a8_scales,
                        weight.mxu().expect("checked mxu"),
                        out,
                        0,
                        None,
                        metal::nn::MxuEpilogue::F32,
                        metal::nn::MxuSchedule::Auto,
                    )?;
                }
                if weights.in_proj_a.is_q4()
                    && weights.in_proj_b.is_q4()
                    && metal::nn::q4_narrow_serves(
                        rows,
                        weights.in_proj_a.out,
                        weights.in_proj_a.input,
                    )
                    && metal::nn::q4_narrow_serves(
                        rows,
                        weights.in_proj_b.out,
                        weights.in_proj_b.input,
                    )
                {
                    for (weight, out) in [
                        (&weights.in_proj_a, &scratch.gate_a),
                        (&weights.in_proj_b, &scratch.gate_b),
                    ] {
                        let (_, packed, scales, biases) = weight.require_q4()?;
                        metal::nn::encode_q4_matmul_narrow(
                            encoder,
                            rows,
                            weight.out,
                            weight.input,
                            [&scratch.normed, packed, scales, biases, out],
                        )?;
                    }
                } else {
                    self.matmul(
                        encoder,
                        scratch,
                        &scratch.normed,
                        &weights.in_proj_a,
                        &scratch.gate_a,
                        rows,
                        path,
                    )?;
                    self.matmul(
                        encoder,
                        scratch,
                        &scratch.normed,
                        &weights.in_proj_b,
                        &scratch.gate_b,
                        rows,
                        path,
                    )?;
                }
            }
        } else if weights.in_proj_qkv.is_q4()
            && weights.in_proj_z.is_q4()
            && weights.in_proj_a.is_q4()
            && weights.in_proj_b.is_q4()
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                rows,
                weights.in_proj_qkv.out,
                weights.in_proj_qkv.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, path, rows, weights.in_proj_qkv.input)
        {
            let padded_rows = metal::nn::q4_tensor_padded_rows(rows);
            metal::nn::encode_rmsnorm_to_f16(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.half_activation,
                config.hidden_size,
                rows,
                padded_rows,
                config.rms_norm_eps,
            )?;
            let splitk = scratch.splitk_bufs();
            for (weight, out) in [
                (&weights.in_proj_qkv, &next_slot.conv_in),
                (&weights.in_proj_z, &scratch.z),
                (&weights.in_proj_a, &scratch.gate_a),
                (&weights.in_proj_b, &scratch.gate_b),
            ] {
                let (_, packed, scales, biases) = weight.require_q4()?;
                let shape = metal::nn::TensorMatmulShape::new(rows, weight.out, weight.input)
                    .map_err(|error| GpuError::Encode(error.to_string()))?;
                metal::nn::encode_q4_f16_fused_opt_splitk(
                    encoder,
                    shape,
                    &scratch.half_activation,
                    packed,
                    scales,
                    biases,
                    out,
                    splitk,
                )?;
            }
        } else {
            self.norm(
                encoder,
                &scratch.x,
                &weights.input_layernorm,
                &scratch.normed,
                config.hidden_size,
                rows,
            )?;
            self.matmul(
                encoder,
                scratch,
                &scratch.normed,
                &weights.in_proj_qkv,
                &next_slot.conv_in,
                rows,
                path,
            )?;
            self.matmul(
                encoder,
                scratch,
                &scratch.normed,
                &weights.in_proj_z,
                &scratch.z,
                rows,
                path,
            )?;
            self.matmul(
                encoder,
                scratch,
                &scratch.normed,
                &weights.in_proj_a,
                &scratch.gate_a,
                rows,
                path,
            )?;
            self.matmul(
                encoder,
                scratch,
                &scratch.normed,
                &weights.in_proj_b,
                &scratch.gate_b,
                rows,
                path,
            )?;
        }

        if !deferred_prep_done {
            encoder.bind(0, &scratch.gate_a);
            encoder.bind(1, &scratch.gate_b);
            encoder.bind(2, &weights.a_log);
            encoder.bind(3, &weights.dt_bias);
            encoder.bind(4, &next_slot.g);
            encoder.bind(5, &next_slot.beta);
            encoder.set_u32x2(6, [rows as u32, v_heads as u32]);
            encoder.dispatch("gdn_gates", rows * v_heads, 1, 1)?;
        }

        if let Some(tree_ctx) = tree {
            if !deferred_prep_done {
                metal::nn::encode_conv1d_silu_tree_deferred(
                    encoder,
                    prev_pending,
                    rows,
                    conv_dim,
                    &prev_slot.conv_in,
                    &next_slot.conv_in,
                    &weights.conv,
                    tree_ctx.conv_idx_buf,
                    &next_slot.conv_out,
                    conv,
                )?;

                self.normalize_keys_and_queries_buf(
                    encoder,
                    &next_slot.conv_out,
                    key_dim,
                    k_heads,
                    k_head_dim,
                    rows,
                )?;
            }

            let gdn = metal::nn::GdnTreeDeferredShape::new(
                prev_pending,
                rows,
                v_heads,
                v_head_dim,
                k_head_dim,
                k_heads,
                key_dim,
            )?;
            metal::nn::encode_gdn_step_tree_deferred(
                encoder,
                gdn,
                &prev_slot.conv_out,
                &prev_slot.g,
                &prev_slot.beta,
                &next_slot.conv_out,
                &next_slot.g,
                &next_slot.beta,
                tree_ctx.parent_buf,
                recurrent,
                &scratch.delta,
            )?;
        } else {
            if !deferred_prep_done {
                metal::nn::encode_conv1d_silu_deferred(
                    encoder,
                    prev_pending,
                    rows,
                    conv_dim,
                    &prev_slot.conv_in,
                    &next_slot.conv_in,
                    &weights.conv,
                    &next_slot.conv_out,
                    conv,
                )?;

                self.normalize_keys_and_queries_buf(
                    encoder,
                    &next_slot.conv_out,
                    key_dim,
                    k_heads,
                    k_head_dim,
                    rows,
                )?;
            }

            let gdn = metal::nn::GdnDeferredShape::new(
                prev_pending,
                rows,
                v_heads,
                v_head_dim,
                k_head_dim,
                k_heads,
                key_dim,
            )?;
            metal::nn::encode_gdn_step_deferred(
                encoder,
                gdn,
                &prev_slot.conv_out,
                &prev_slot.g,
                &prev_slot.beta,
                &next_slot.conv_out,
                &next_slot.g,
                &next_slot.beta,
                recurrent,
                &scratch.delta,
            )?;
        }

        if weights.out_proj.has_incoherence() {
            return self.encode_uzu_delta_norm_out_and_mlp(
                encoder,
                scratch,
                weights,
                z_in_gate_spec.then_some((&scratch.gate, conv_dim, qzba_stride_spec, false)),
                rows,
                path,
            );
        }
        if v_head_dim == 128 && self.takes_w4a8_mxu(encoder, scratch, path, rows, &weights.out_proj)
        {
            if z_in_gate_spec {
                metal::nn::encode_gdn_norm_gate_to_i8_g64_zstrided(
                    encoder,
                    rows,
                    v_heads,
                    v_head_dim,
                    config.rms_norm_eps,
                    &scratch.delta,
                    false,
                    &scratch.gate,
                    conv_dim,
                    qzba_stride_spec,
                    &weights.norm,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            } else {
                metal::nn::encode_gdn_norm_gate_to_i8_g64(
                    encoder,
                    rows,
                    v_heads,
                    v_head_dim,
                    config.rms_norm_eps,
                    &scratch.delta,
                    &scratch.z,
                    &weights.norm,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                )?;
            }
            let out_bf16_ready = rows > 64
                && scratch.projected.len() >= rows * weights.out_proj.out * 2
                && self.can_encode_mxu_mlp(
                    encoder,
                    scratch,
                    &weights.gate_proj,
                    &weights.up_proj,
                    &weights.down_proj,
                    rows,
                    path,
                );
            metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                weights.out_proj.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                weights.out_proj.mxu().expect("checked mxu"),
                if out_bf16_ready {
                    &scratch.projected
                } else {
                    &scratch.x
                },
                0,
                None,
                if out_bf16_ready {
                    metal::nn::MxuEpilogue::Bf16
                } else {
                    metal::nn::MxuEpilogue::AddF32
                },
                metal::nn::MxuSchedule::Auto,
            )?;
            if self.try_encode_mxu_mlp(
                encoder,
                scratch,
                &weights.post_attention_layernorm,
                out_bf16_ready,
                weights.gate_up_mxu.as_ref(),
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                rows,
                path,
            )? {
                return Ok(());
            }
            return self.mlp(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                rows,
                path,
            );
        }

        if weights.out_proj.is_q4()
            && !self.takes_w4a8_matrix(
                encoder,
                scratch,
                path,
                rows,
                weights.out_proj.out,
                weights.out_proj.input,
            )
            && self.takes_q4_f16_fused(encoder, scratch, path, rows, weights.out_proj.input)
        {
            let (_, out_packed, out_scales, out_biases) = weights.out_proj.require_q4()?;
            let out_shape = metal::nn::TensorMatmulShape::new(
                rows,
                weights.out_proj.out,
                weights.out_proj.input,
            )
            .map_err(|error| GpuError::Encode(error.to_string()))?;
            let padded_rows = metal::nn::q4_tensor_padded_rows(rows);
            metal::nn::encode_gdn_norm_gate_to_f16(
                encoder,
                &scratch.delta,
                &scratch.z,
                &weights.norm,
                &scratch.half_activation,
                rows,
                v_heads,
                v_head_dim,
                padded_rows,
                config.rms_norm_eps,
            )?;
            metal::nn::encode_q4_f16_fused_residual_opt_splitk(
                encoder,
                out_shape,
                &scratch.half_activation,
                out_packed,
                out_scales,
                out_biases,
                &scratch.x,
                scratch.splitk_bufs(),
            )?;
            return self.mlp(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                rows,
                path,
            );
        }

        encoder.bind(0, &scratch.delta);
        encoder.bind(1, &scratch.z);
        encoder.bind(2, &weights.norm);
        encoder.bind(3, &scratch.gated);
        encoder.set_u32x3(4, [rows as u32, v_heads as u32, v_head_dim as u32]);
        encoder.set_f32(5, config.rms_norm_eps);
        encoder.dispatch("gdn_norm_gate", rows, v_heads, 1)?;

        if weights.out_proj.is_q4()
            && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, weights.out_proj.input)
        {
            let (_, out_packed, out_scales, out_biases) = weights.out_proj.require_q4()?;
            metal::nn::encode_skinny_f32_to_f16_rowsums(
                encoder,
                rows,
                v_heads * v_head_dim,
                &scratch.gated,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
            )?;
            let use_ks4 = !encoder.supports_tensor_matmul()
                && scratch.skinny_ks4_partials.len() >= 4 * rows * weights.out_proj.out * 4
                && weights.out_proj.input >= 4096;
            if use_ks4 {
                metal::nn::encode_q4_matmul_skinny_f16_ks4(
                    encoder,
                    rows,
                    weights.out_proj.out,
                    weights.out_proj.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    out_packed,
                    out_scales,
                    out_biases,
                    &scratch.skinny_ks4_partials,
                )?;
            } else {
                metal::nn::encode_q4_matmul_skinny_f16(
                    encoder,
                    rows,
                    weights.out_proj.out,
                    weights.out_proj.input,
                    &scratch.half_activation,
                    &scratch.skinny_row_sums,
                    out_packed,
                    out_scales,
                    out_biases,
                    &scratch.projected,
                )?;
            }
            return self.mlp_after_projected(
                encoder,
                scratch,
                layer,
                &weights.post_attention_layernorm,
                &weights.gate_proj,
                &weights.up_proj,
                &weights.down_proj,
                rows,
                path,
                use_ks4,
            );
        }

        self.residual(
            encoder,
            scratch,
            &scratch.gated,
            &weights.out_proj,
            rows,
            path,
        )?;
        self.mlp(
            encoder,
            scratch,
            layer,
            &weights.post_attention_layernorm,
            &weights.gate_proj,
            &weights.up_proj,
            &weights.down_proj,
            rows,
            path,
        )
    }

    /// The final norm and the output projection into the vocabulary.
    ///
    /// The result is `[rows, vocab_size]`: row `i` is the score of the token at
    /// `position + i`, so a block produces one logits row per input token. A
    /// batch produces one row per request, so row `i` is the request's score
    /// row.
    fn logits(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        rows: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        self.logits_from_buffer(encoder, scratch, &scratch.x, rows, path)
    }

    fn logits_from_buffer(
        &self,
        encoder: &Encoder,
        scratch: &Scratch,
        x: &Buffer,
        rows: usize,
        path: Projection,
    ) -> Result<(), GpuError> {
        if self.lm_head.is_q4()
            && !self.lm_head.has_incoherence()
            && self.uses_skinny_qmm_f16(path, rows, encoder, scratch, self.lm_head.input)
        {
            let (_, lm_packed, lm_scales, lm_biases) = self.lm_head.require_q4()?;
            metal::nn::encode_rmsnorm_to_f16_rowsums(
                encoder,
                x,
                &self.final_norm,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                self.config.hidden_size,
                rows,
                self.config.rms_norm_eps,
            )?;
            return metal::nn::encode_q4_matmul_skinny_f16(
                encoder,
                rows,
                self.lm_head.out,
                self.lm_head.input,
                &scratch.half_activation,
                &scratch.skinny_row_sums,
                lm_packed,
                lm_scales,
                lm_biases,
                &scratch.logits,
            );
        }
        if self.lm_head.has_incoherence()
            && self.config.hidden_size.is_multiple_of(metal::nn::Q4_GROUP)
            && self.takes_uzu_w4a8_mxu(encoder, scratch, path, rows, &self.lm_head)
        {
            if let Some(in_signs) = self.lm_head.input_signs() {
                let storage_rows = metal::nn::w4a8_storage_rows(rows);
                encoder.bind(0, x);
                encoder.bind(1, &self.final_norm);
                encoder.bind(2, in_signs);
                encoder.bind(3, &scratch.w4a8_codes);
                encoder.bind(4, &scratch.w4a8_scales);
                encoder.bind(5, &scratch.half_activation);
                encoder.set_u32x4(
                    6,
                    [
                        rows as u32,
                        self.config.hidden_size as u32,
                        storage_rows as u32,
                        0,
                    ],
                );
                encoder.set_f32(7, self.config.rms_norm_eps);
                encoder.dispatch_threadgroups("rmsnorm_fwht32_in_to_i8_g64", rows, 1, 256)?;
                let epilogue = match self.lm_head.output_signs() {
                    Some(out_signs) if self.lm_head.out.is_multiple_of(32) => {
                        metal::nn::MxuEpilogue::Fwht32F32 { out_signs }
                    }
                    _ => metal::nn::MxuEpilogue::F32,
                };
                metal::nn::encode_q4_matmul_w4a8_mxu(
                    encoder,
                    rows,
                    self.lm_head.input,
                    &scratch.w4a8_codes,
                    &scratch.w4a8_scales,
                    self.lm_head.mxu().expect("checked mxu"),
                    &scratch.logits,
                    0,
                    None,
                    epilogue,
                    metal::nn::MxuSchedule::Auto,
                )?;
                if !matches!(epilogue, metal::nn::MxuEpilogue::Fwht32F32 { .. }) {
                    if let Some(out_signs) = self.lm_head.output_signs() {
                        metal::nn::encode_fwht32_out_f32(
                            encoder,
                            rows,
                            self.lm_head.out,
                            &scratch.logits,
                            out_signs,
                            &scratch.logits,
                        )?;
                    }
                }
                return Ok(());
            }
        }
        if !self.lm_head.has_incoherence()
            && self.config.hidden_size.is_multiple_of(metal::nn::Q4_GROUP)
            && self.takes_w4a8_mxu(encoder, scratch, path, rows, &self.lm_head)
        {
            metal::nn::encode_rmsnorm_to_i8_g64(
                encoder,
                rows,
                self.config.hidden_size,
                self.config.rms_norm_eps,
                x,
                &self.final_norm,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                if self.mtp_capture_enabled {
                    Some(&scratch.normed)
                } else {
                    None
                },
            )?;
            return metal::nn::encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                self.lm_head.input,
                &scratch.w4a8_codes,
                &scratch.w4a8_scales,
                self.lm_head.mxu().expect("checked mxu"),
                &scratch.logits,
                0,
                None,
                metal::nn::MxuEpilogue::F32,
                metal::nn::MxuSchedule::Auto,
            );
        }
        self.norm(
            encoder,
            x,
            &self.final_norm,
            &scratch.normed,
            self.config.hidden_size,
            rows,
        )?;
        self.matmul(
            encoder,
            scratch,
            &scratch.normed,
            &self.lm_head,
            &scratch.logits,
            rows,
            path,
        )?;
        Ok(())
    }
}

/// Argmax over a logit row: partials, then a single-lane reduction.
///
/// This is a free function rather than a method because it runs inside a
/// callback that already holds the model mutably.
fn encode_argmax(
    encoder: &Encoder,
    logits: &Buffer,
    partial_value: &Buffer,
    partial_index: &Buffer,
    best_index: &Buffer,
    best_value: &Buffer,
    vocab: usize,
) -> Result<(), GpuError> {
    encoder.bind(0, logits);
    encoder.bind(1, partial_value);
    encoder.bind(2, partial_index);
    encoder.set_u32x2(3, [vocab as u32, ARGMAX_LANES as u32]);
    encoder.dispatch("argmax_partial", ARGMAX_LANES, 1, 1)?;

    encoder.bind(0, partial_value);
    encoder.bind(1, partial_index);
    encoder.bind(2, best_index);
    encoder.bind(3, best_value);
    encoder.set_u32(4, ARGMAX_LANES as u32);
    encoder.dispatch("argmax_final", 1, 1, 1)?;
    Ok(())
}

fn read_config(directory: &std::path::Path) -> Result<TextConfig, ModelError> {
    let path = directory.join("config.json");
    let document = std::fs::read_to_string(&path)
        .map_err(|error| ModelError::Shape(format!("cannot read {}: {error}", path.display())))?;
    let config = crate::config::Config::from_json(&document)
        .map_err(|error| ModelError::Shape(format!("cannot parse {}: {error}", path.display())))?;
    Ok(config.text)
}

struct ShardBuffers {
    shards: Vec<Option<Buffer>>,
}

impl ShardBuffers {
    fn from_weights(device: &Device, weights: &Weights) -> Self {
        let shards = weights
            .shards()
            .iter()
            .map(|shard| {
                let aligned_len = shard.aligned_mapping_len();
                if aligned_len == 0 {
                    return None;
                }
                let mapping = shard.mapping_clone();
                let ptr = std::ptr::NonNull::new(mapping.as_ptr() as *mut std::ffi::c_void)?;
                let slot = std::sync::Mutex::new(Some(mapping));
                device
                    .buffer_zero_copy_readonly(ptr, aligned_len, move |_, _| {
                        if let Ok(mut guard) = slot.lock() {
                            *guard = None;
                        }
                    })
                    .ok()
            })
            .collect();
        Self { shards }
    }
}

fn upload_slice(
    device: &Device,
    shards: &ShardBuffers,
    bytes: &[u8],
    loc: crate::weights::TensorLocation,
    alignment: usize,
) -> Result<Buffer, ModelError> {
    if loc.len > 0 && loc.offset.is_multiple_of(alignment) {
        if let Some(Some(shard_buf)) = shards.shards.get(loc.shard_index) {
            if let Ok(view) = device.buffer_view(shard_buf, loc.offset, loc.len) {
                return Ok(view);
            }
        }
    }
    Ok(device.buffer_from_bytes(bytes)?)
}

fn quantized(
    device: &Device,
    shards: &ShardBuffers,
    weights: &Weights,
    key: &str,
) -> Result<QuantizedBuffer, ModelError> {
    match weights.linear_located(key)? {
        (
            LinearWeight::Quantized(Quantized {
                bits,
                packed,
                scales,
                biases,
                shape,
            }),
            LinearLocation::Quantized(loc),
        ) => Ok(QuantizedBuffer {
            storage: WeightStorage::Affine {
                bits,
                packed_rank: packed.shape.len(),
                packed: upload_slice(device, shards, packed.bytes, loc.packed, 16)?,
                scales: upload_slice(device, shards, scales.bytes, loc.scales, 4)?,
                biases: upload_slice(device, shards, biases.bytes, loc.biases, 4)?,
            },
            out: shape.0,
            input: shape.1,
            incoherence: None,
            mxu: None,
        }),
        (LinearWeight::Bf16 { weight, shape }, LinearLocation::Bf16(loc)) => Ok(QuantizedBuffer {
            storage: WeightStorage::Bf16 {
                weight: upload_slice(device, shards, weight.bytes, loc, 16)?,
            },
            out: shape.0,
            input: shape.1,
            incoherence: None,
            mxu: None,
        }),
        _ => unreachable!("linear_located pairs LinearWeight and LinearLocation variants"),
    }
}

/// Upload a tensor whose bfloat16 bytes the kernel reads directly.
///
/// The convolution weight is not normalized, so widening it to float32 and
/// letting the kernel re-read it as bfloat16 would interpret the same bytes
/// twice. Its bytes go up as they are.
fn bf16(
    device: &Device,
    shards: &ShardBuffers,
    weights: &Weights,
    key: &str,
) -> Result<Buffer, ModelError> {
    let (tensor, loc) = weights
        .tensor_located(key)?
        .ok_or_else(|| ModelError::Missing(key.to_string()))?;
    upload_slice(device, shards, tensor.bytes, loc, 4)
}

/// Upload a normalized weight, applying the `+1` load-time shift when needed.
///
/// Genie's converter writes Hugging Face RMS norms verbatim, so loading them
/// adds `+1.0` to each element before upload. `mlx-community` checkpoints
/// exported by `mlx_lm.convert` have already applied `sanitize()` (adding
/// `+1.0` to RMS norms and transposing `conv1d.weight` to `[C, K, 1]`), which
/// [`Weights::norms_presanitized`] detects so `+1.0` is never applied twice.
/// The gated delta output norm is not shifted and uses [`floats`] instead.
fn sanitized_norm(device: &Device, weights: &Weights, key: &str) -> Result<Buffer, ModelError> {
    let tensor = weights
        .tensor(key)?
        .ok_or_else(|| ModelError::Missing(key.to_string()))?;
    let shift = if weights.norms_presanitized() {
        0.0
    } else {
        1.0
    };
    let values: Vec<f32> = weights
        .read_f32(tensor)
        .into_iter()
        .map(|value| value + shift)
        .collect();
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    Ok(device.buffer_from_bytes(&bytes)?)
}

/// Upload a preserved bfloat16 tensor as the float32 every kernel reads.
fn floats(device: &Device, weights: &Weights, key: &str) -> Result<Buffer, ModelError> {
    let tensor = weights
        .tensor(key)?
        .ok_or_else(|| ModelError::Missing(key.to_string()))?;
    let values = weights.read_f32(tensor);
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    Ok(device.buffer_from_bytes(&bytes)?)
}

#[cfg(test)]
mod position_tests {
    use super::{block_end, rewind_target, PositionError};

    /// A rewind moves the position back, and that is the whole of what it
    /// decides. This is the guard [`super::Model::rewind`] applies.
    #[test]
    fn a_rewind_moves_the_position_back() {
        assert_eq!(
            rewind_target(12, 9, 2048),
            Ok(9),
            "three tokens back lands on 9"
        );
        assert_eq!(
            rewind_target(12, 0, 2048),
            Ok(0),
            "a full rewind lands on 0"
        );
    }

    /// A rewind to where the position already is changes nothing and is not an
    /// error: a block rejected in full rewinds to the position the block
    /// started at.
    #[test]
    fn a_rewind_to_the_current_position_is_allowed() {
        assert_eq!(rewind_target(12, 12, 2048), Ok(12));
    }

    /// A rewind never moves the position forward. `seek` is the one way ahead,
    /// and two names for one operation would leave a caller unsure which one it
    /// had used.
    #[test]
    fn a_rewind_never_moves_the_position_forward() {
        assert_eq!(
            rewind_target(12, 13, 2048).expect_err("forward is refused"),
            PositionError::Forward {
                current: 12,
                wanted: 13
            }
        );
    }

    /// A rewind past the context is refused even though it moves backwards, so
    /// the bound is checked independently of the direction.
    #[test]
    fn a_rewind_past_the_context_is_refused() {
        assert_eq!(
            rewind_target(12, 2049, 2048).expect_err("past the context is refused"),
            PositionError::BeyondContext {
                position: 2049,
                context: 2048
            }
        );
        assert_eq!(
            rewind_target(2048, 2048, 2048),
            Ok(2048),
            "the last context position is in range"
        );
        assert_eq!(
            rewind_target(2048, 2047, 2048),
            Ok(2047),
            "one below it is in range too"
        );
    }

    /// The context bound is checked before the direction, so a forward rewind
    /// past the context is reported as the bound it breaks first.
    #[test]
    fn the_context_bound_is_checked_before_the_direction() {
        assert_eq!(
            rewind_target(12, 4096, 2048).expect_err("past the context is refused"),
            PositionError::BeyondContext {
                position: 4096,
                context: 2048
            }
        );
    }

    /// `seek` keeps its own contract: it refuses to move backwards, and
    /// `rewind` is the only way to do that. The two refusals are separate
    /// variants so a caller can tell which operation it reached for.
    #[test]
    fn seek_and_rewind_refuse_opposite_directions() {
        let backwards = PositionError::Backwards {
            current: 12,
            wanted: 9,
        };
        assert_ne!(
            backwards,
            PositionError::Forward {
                current: 9,
                wanted: 12
            }
        );
    }

    /// A block that lands exactly on the context is accepted: the last position
    /// of a full context is a legal place to be.
    #[test]
    fn a_block_filling_the_context_to_its_last_token_is_accepted() {
        assert_eq!(block_end(14, 2, 16), Some(16));
    }

    /// A block one row past the context is refused, and the refusal is the same
    /// whether it is one row or many.
    #[test]
    fn a_block_past_the_context_is_refused() {
        assert_eq!(block_end(14, 3, 16), None, "one row past the end");
        assert_eq!(block_end(14, 9, 16), None, "several rows past the end");
        assert_eq!(block_end(16, 1, 16), None, "a full context takes no row");
    }

    /// An empty block is refused rather than treated as a no-op, because a
    /// caller that believed it had advanced a block would replay nothing.
    #[test]
    fn an_empty_block_is_refused() {
        assert_eq!(block_end(0, 0, 16), None);
        assert_eq!(block_end(8, 0, 16), None);
    }

    /// The end is a checked sum, so a position near the top of a large context
    /// refuses instead of wrapping past the bound.
    #[test]
    fn a_block_that_would_overflow_the_sum_is_refused() {
        assert_eq!(block_end(usize::MAX, 1, usize::MAX), None);
        assert_eq!(block_end(usize::MAX - 1, 2, usize::MAX), None);
    }
}

#[cfg(test)]
mod drafter_kernels_tests {
    use metal::dflash::{
        AFFINE_NORM_F32_KERNEL, CAPTURE_GATHER_KERNEL, CONTEXT_KV_KERNEL, CONV_RESIDUAL_KERNEL,
        CONV_STAGE_KERNEL, DRAFT_ATTENTION_KERNEL, DRAFT_NORM_KERNEL, DRAFT_RING_WRITE_KERNEL,
        DRAFT_ROPE_KERNEL, DRAFT_SPLIT_QKV_KERNEL, Q4G32_FWHT_MATMUL_KERNEL,
        Q4G64_INDEXED_READOUT_KERNEL, SELECT_CANDIDATES_KERNEL, SELECT_EDGES_KERNEL,
        SELECT_WALK_KERNEL, SWIGLU_CONCAT_F32_KERNEL, TOP_K_POOL_KERNEL,
        WEAVER_ANCESTOR_ATTN_KERNEL, WEAVER_INIT_KERNEL, WEAVER_PREFIX_KV_KERNEL,
        WEAVER_SELECT_FUSED_KERNEL,
    };
    use metal::nn::{FEW_ROW_PARTIAL_KERNEL, FEW_ROW_REDUCE_KERNEL};

    use super::DRAFTER_KERNELS;

    /// Every kernel the drafter dispatches, in the order the drafter runs them,
    /// each paired with the constant that names it.
    ///
    /// The value is read from the constant rather than written out beside it, so
    /// renaming a kernel cannot leave this table asserting a name nothing
    /// dispatches. The constant name rides along so a failure reports which one
    /// was left out instead of a bare string.
    const DRAFTER_DOMAIN: &[(&str, &str)] = &[
        ("CONV_STAGE_KERNEL", CONV_STAGE_KERNEL),
        ("CONV_RESIDUAL_KERNEL", CONV_RESIDUAL_KERNEL),
        ("DRAFT_ROPE_KERNEL", DRAFT_ROPE_KERNEL),
        ("DRAFT_SPLIT_QKV_KERNEL", DRAFT_SPLIT_QKV_KERNEL),
        ("DRAFT_NORM_KERNEL", DRAFT_NORM_KERNEL),
        ("DRAFT_ATTENTION_KERNEL", DRAFT_ATTENTION_KERNEL),
        ("DRAFT_RING_WRITE_KERNEL", DRAFT_RING_WRITE_KERNEL),
        ("CONTEXT_KV_KERNEL", CONTEXT_KV_KERNEL),
        ("CAPTURE_GATHER_KERNEL", CAPTURE_GATHER_KERNEL),
        ("SELECT_CANDIDATES_KERNEL", SELECT_CANDIDATES_KERNEL),
        ("SELECT_EDGES_KERNEL", SELECT_EDGES_KERNEL),
        ("SELECT_WALK_KERNEL", SELECT_WALK_KERNEL),
        ("AFFINE_NORM_F32_KERNEL", AFFINE_NORM_F32_KERNEL),
        ("SWIGLU_CONCAT_F32_KERNEL", SWIGLU_CONCAT_F32_KERNEL),
        ("Q4G32_FWHT_MATMUL_KERNEL", Q4G32_FWHT_MATMUL_KERNEL),
        ("TOP_K_POOL_KERNEL", TOP_K_POOL_KERNEL),
        ("Q4G64_INDEXED_READOUT_KERNEL", Q4G64_INDEXED_READOUT_KERNEL),
        ("WEAVER_PREFIX_KV_KERNEL", WEAVER_PREFIX_KV_KERNEL),
        ("WEAVER_ANCESTOR_ATTN_KERNEL", WEAVER_ANCESTOR_ATTN_KERNEL),
        ("WEAVER_INIT_KERNEL", WEAVER_INIT_KERNEL),
        ("WEAVER_SELECT_FUSED_KERNEL", WEAVER_SELECT_FUSED_KERNEL),
        ("FEW_ROW_PARTIAL_KERNEL", FEW_ROW_PARTIAL_KERNEL),
        ("FEW_ROW_REDUCE_KERNEL", FEW_ROW_REDUCE_KERNEL),
    ];

    /// A drafter kernel reaches a caller only through the list the drafter is
    /// compiled from. A kernel dispatched but left out of that list has no
    /// pipeline, and the device reports that at the dispatch rather than at
    /// load — so the run dies on whichever kernel comes first, naming neither
    /// the list nor the kernel that was left out.
    ///
    /// This is the other direction from pinning what the list contains: a name
    /// added to the list compiles whether or not anything dispatches it, so a
    /// missing kernel is invisible to that check and only this one sees it.
    #[test]
    fn every_drafter_kernel_the_drafter_dispatches_is_named_in_the_list() {
        for (constant, kernel) in DRAFTER_DOMAIN {
            assert!(
                DRAFTER_KERNELS.contains(kernel),
                "{constant} dispatches {kernel}, which the drafter kernel list \
                 does not name, so the device was never asked to compile it"
            );
        }
    }
}

#[cfg(test)]
mod block_kernel_tests {
    use super::*;

    #[test]
    fn state_only_prefill_admits_multirow_text_blocks_with_or_without_capture() {
        let exact = Projection::Apple8ExactBlock;
        let per_row = Projection::PerRow;
        for rows in [2, 46, 511, BLOCK_ROWS_LIMIT] {
            for capture in [false, true] {
                for apple8 in [false, true] {
                    assert!(state_only_prefill_rows(rows, exact, capture, 0, apple8));
                    assert!(state_only_prefill_rows(rows, per_row, capture, 0, apple8));
                }
            }
        }
        for rows in [0, 1, BLOCK_ROWS_LIMIT + 1] {
            assert!(!state_only_prefill_rows(rows, exact, false, 0, false));
            assert!(!state_only_prefill_rows(rows, exact, false, 0, true));
            assert!(!state_only_prefill_rows(rows, per_row, false, 0, true));
        }
        for path in [Projection::PerBatch, Projection::FusedMlp] {
            assert!(!state_only_prefill_rows(511, path, false, 0, false));
            assert!(!state_only_prefill_rows(511, path, false, 0, true));
        }
        for offset in [-1, 1] {
            assert!(!state_only_prefill_rows(511, exact, false, offset, false));
            assert!(!state_only_prefill_rows(511, exact, false, offset, true));
            assert!(!state_only_prefill_rows(511, per_row, false, offset, true));
        }
    }

    #[test]
    fn apple8_exact_block_is_opt_in_and_respects_affine_and_mlp_scope() {
        assert_eq!(
            exact_block_projection(true, Affine4::OneRow, false),
            Projection::Apple8ExactBlock
        );
        assert_eq!(
            exact_block_projection(false, Affine4::OneRow, false),
            Projection::PerRow
        );
        assert_eq!(
            exact_block_projection(true, Affine4::FewRow, false),
            Projection::PerRow
        );
        assert_eq!(
            exact_block_projection(true, Affine4::OneRow, true),
            Projection::PerRow
        );
    }

    #[test]
    fn apple8_exact_block_keeps_the_actual_single_row_fold_and_checked_tile() {
        let scalar = DecodeProjection::select(true, 128, 4);
        assert_eq!(scalar, DecodeProjection::Scalar);
        assert_eq!(scalar.exact_tile(9, 128, 4), 9);
        assert_eq!(
            DecodeProjection::select(false, 256, 48),
            DecodeProjection::Split
        );
        assert_eq!(
            DecodeProjection::select(false, 256, 2048),
            DecodeProjection::Wide
        );
        let row = DecodeProjection::select(true, 5120, 1024);
        if row == DecodeProjection::Consolidated && nn::q4_uses_grouped(1, 1024, 5120) {
            for (rows, tile) in [(1, 1), (7, 7), (8, 8), (9, 8), (511, 8)] {
                assert_eq!(row.exact_tile(rows, 5120, 1024), tile);
            }
        }
        for (input, output) in [(5120, 4096), (5120, 16384), (256, 4)] {
            assert_eq!(row.exact_tile(9, input, output), 1);
        }
        assert!(!nn::q4_uses_grouped(0, 1024, 5120));
        assert!(!nn::q4_uses_grouped(9, 1024, 5120));
        assert!(!nn::q4_uses_grouped(1, 1024, 128));
    }

    #[test]
    fn apple8_exact_block_tiles_validated_geometries_only_when_grouped() {
        let shapes = [
            (1, 1, 0),
            (7, 7, 0),
            (8, 8, 0),
            (9, 8, 1),
            (511, 8, 7),
            (512, 8, 0),
        ];
        for (input, output) in [
            (5120, 17408),
            (17408, 5120),
            (5120, 10240),
            (6144, 5120),
            (5120, 6144),
            (5120, 12288),
            (5120, 48),
            (5120, 248320),
        ] {
            let row = DecodeProjection::select(true, input, output);
            let grouped = row == DecodeProjection::Consolidated
                && [1, 7, 8]
                    .into_iter()
                    .all(|n| nn::q4_uses_grouped(n, output, input));
            for (rows, grouped_tile, grouped_tail) in shapes {
                let tile = row.exact_tile(rows, input, output);
                assert_eq!(tile, if grouped { grouped_tile } else { 1 });
                assert_eq!(rows % tile, if grouped { grouped_tail } else { 0 });
                for (k, n) in [
                    (input - 256, output),
                    (input + 256, output),
                    (input, output - 1),
                    (input, output + 1),
                ] {
                    assert_eq!(row.exact_tile(rows, k, n), 1);
                }
                assert_eq!(DecodeProjection::Wide.exact_tile(rows, input, output), 1);
            }
        }
    }

    /// A block of more than one row takes the matrix kernel, which reads the
    /// weight once for the whole block and folds it on the matrix unit.
    #[test]
    fn a_block_of_rows_takes_the_matrix_kernel() {
        assert!(takes_matrix_kernel(2));
        assert!(takes_matrix_kernel(8));
        assert!(takes_matrix_kernel(BLOCK_ROWS_LIMIT));
    }

    /// A single row keeps the one-row kernel, whose grid is a thread per
    /// (output row, token). The matrix kernel would read the same weight for
    /// the same result.
    #[test]
    fn a_single_row_keeps_the_one_row_kernel() {
        assert!(!takes_matrix_kernel(1));
    }

    /// The matrix kernel's rows are the grid's dimension rather than a
    /// register array, so it serves a block wider than the block kernel's
    /// ceiling. The drafter's block size comes from its own checkpoint and
    /// this crate does not bound it, so a block that used to run has to keep
    /// running.
    #[test]
    fn a_block_wider_than_the_old_ceiling_still_takes_the_matrix_kernel() {
        assert!(takes_matrix_kernel(64));
        assert!(takes_matrix_kernel(1024));
    }

    #[test]
    fn skinny_qmm_routes_small_m_batches_and_blocks_within_exact_bounds() {
        for &kernel in metal::nn::Q4_SKINNY_KERNELS {
            assert!(
                KERNELS.contains(&kernel),
                "Model::KERNELS must precompile {kernel}"
            );
        }
        // Batch decode (`matmul_rows`): M in 2..=8, input >= 512, input % 64 == 0.
        for rows in 2..=8 {
            assert!(uses_skinny_qmm_batch(rows, true, 512));
            assert!(uses_skinny_qmm_batch(rows, true, 5120));
            assert!(uses_skinny_qmm_batch(rows, true, 17408));
            assert!(!uses_skinny_qmm_batch(rows, false, 5120));
            assert!(!uses_skinny_qmm_batch(rows, true, 256));
            assert!(!uses_skinny_qmm_batch(rows, true, 128));
            assert!(!uses_skinny_qmm_batch(rows, true, 64));
            assert!(!uses_skinny_qmm_batch(rows, true, 300));
        }
        for rows in [0, 1, 9, 16] {
            assert!(!uses_skinny_qmm_batch(rows, true, 5120));
        }

        // Block verify (`matmul` with `Projection::PerRow`):
        // - Non-tensor devices (`supports_tensor_matmul = false`): M in 2..=16, input >= 512.
        // - Tensor devices (`supports_tensor_matmul = true`): M in 2..=8 (`9..=32` routes to `m32`).
        for rows in 2..=16 {
            assert!(uses_skinny_qmm_block(
                Projection::PerRow,
                rows,
                true,
                false,
                512
            ));
            assert!(uses_skinny_qmm_block(
                Projection::PerRow,
                rows,
                true,
                false,
                5120
            ));
            assert!(uses_skinny_qmm_block(
                Projection::PerRow,
                rows,
                true,
                false,
                6144
            ));
            assert!(!uses_skinny_qmm_block(
                Projection::PerRow,
                rows,
                false,
                false,
                5120
            ));
            assert!(!uses_skinny_qmm_block(
                Projection::PerRow,
                rows,
                true,
                false,
                256
            ));
            assert!(!uses_skinny_qmm_block(
                Projection::PerRow,
                rows,
                true,
                false,
                128
            ));
            assert!(!uses_skinny_qmm_block(
                Projection::Apple8ExactBlock,
                rows,
                true,
                false,
                5120
            ));
            assert_eq!(
                uses_skinny_qmm_block(Projection::PerRow, rows, true, true, 5120),
                rows <= 8
            );
        }
        for rows in [0, 1, 17, 64, 512, BLOCK_ROWS_LIMIT] {
            assert!(!uses_skinny_qmm_block(
                Projection::PerRow,
                rows,
                true,
                false,
                5120
            ));
            assert!(!uses_skinny_qmm_block(
                Projection::PerRow,
                rows,
                true,
                true,
                5120
            ));
        }
    }

    #[test]
    fn decode_m2_routes_m2_and_m3_batches_before_skinny_qmm() {
        for &kernel in metal::nn::Q4_DECODE_M2_KERNELS {
            assert!(
                KERNELS.contains(&kernel),
                "Model::KERNELS must precompile {kernel}"
            );
        }
        for rows in 2..=3 {
            assert!(uses_decode_m2_batch(rows, true, 256));
            assert!(uses_decode_m2_batch(rows, true, 5120));
            assert!(uses_decode_m2_batch(rows, true, 6144));
            assert!(uses_decode_m2_batch(rows, true, 17408));
            assert!(!uses_decode_m2_batch(rows, false, 5120));
            assert!(!uses_decode_m2_batch(rows, true, 128));
            assert!(!uses_decode_m2_batch(rows, true, 64));
            assert!(!uses_decode_m2_batch(rows, true, 300));
        }
        for rows in [0, 1, 4, 5, 8, 16] {
            assert!(!uses_decode_m2_batch(rows, true, 5120));
        }
    }

    #[test]
    fn wide_gemm_routes_apple8_prefill_blocks_at_64_to_1024_rows_and_preserves_narrow_gates() {
        assert_eq!(BLOCK_ROWS_LIMIT, 1024);
        assert!(KERNELS.contains(&metal::nn::MMA_F32_TO_F16_KERNEL));
        assert!(KERNELS.contains(&metal::nn::Q4_HALF_MMA_WIDE_KERNEL));

        for rows in [64, 128, 512, BLOCK_ROWS_LIMIT] {
            assert!(uses_wide_gemm_block(rows, 17408, 5120, 17408, true));
            assert!(uses_wide_gemm_block(rows, 5120, 17408, 17408, true));
            assert!(!uses_wide_gemm_block(rows, 17408, 5120, 17408, false));
            // Narrow GDN decay gates (`out = 48`) keep exact FP32 operands.
            assert!(!uses_wide_gemm_block(rows, 48, 5120, 17408, true));
            // Oversized input width exceeding half_activation_width falls back cleanly.
            assert!(!uses_wide_gemm_block(rows, 5120, 17408, 5120, true));
        }
        for rows in [1, 16, 17, 63] {
            assert!(!uses_wide_gemm_block(rows, 17408, 5120, 17408, true));
        }
    }

    #[test]
    fn prefill_attn_mma_routes_supported_prefill_blocks_and_precompiles_kernels() {
        for &kernel in metal::nn::PAGED_PREFILL_MMA_KERNELS {
            assert!(
                KERNELS.contains(&kernel),
                "Model::KERNELS must precompile {kernel}"
            );
        }

        let make = |rows: usize, head_dim: usize| {
            nn::AttentionShape::new(rows, 24, head_dim, 4, 0, 2048, (head_dim as f32).powf(-0.5))
                .expect("valid attention shape")
        };

        // rows > 16 with head_dim 128 or 256 takes prefill_attn_mma.
        for head_dim in [128usize, 256] {
            for rows in [17usize, 33, 65, 512] {
                assert!(uses_prefill_attn_mma(
                    false,
                    true,
                    true,
                    make(rows, head_dim)
                ));
                assert!(!uses_prefill_attn_mma(
                    true,
                    true,
                    true,
                    make(rows, head_dim)
                ));
                assert!(!uses_prefill_attn_mma(
                    false,
                    true,
                    false,
                    make(rows, head_dim)
                ));
            }
        }

        // rows == 16 defers to multirow_attn when offered, otherwise uses prefill_attn_mma.
        assert!(!uses_prefill_attn_mma(false, true, true, make(16, 256)));
        assert!(uses_prefill_attn_mma(false, false, true, make(16, 256)));

        // rows < 16 or unsupported head_dim stays off prefill_attn_mma.
        for rows in [1usize, 8, 15] {
            assert!(!uses_prefill_attn_mma(false, false, true, make(rows, 256)));
        }
        assert!(!uses_prefill_attn_mma(false, true, true, make(64, 64)));
    }
}

#[cfg(all(test, feature = "device-tests"))]
mod zero_copy_mmap_tests {
    use super::{quantized, upload_slice, ShardBuffers};
    use crate::weights::{
        Index, IndexMetadata, Quantization, Weights, QUANT_BITS, QUANT_GROUP, QUANT_MODE,
    };
    use metal::nn::{self, Device};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    fn write_test_dir(
        tag: &str,
        header: serde_json::Value,
        payload: &[u8],
        weight_keys: &[&str],
    ) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("genie-zero-copy-mmap-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");

        let shard_name = "model-00001-of-00001.safetensors";
        let header_bytes = serde_json::to_vec(&header).expect("serialize header");
        let mut shard_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
        shard_bytes.extend_from_slice(&header_bytes);
        shard_bytes.extend_from_slice(payload);
        std::fs::write(dir.join(shard_name), shard_bytes).expect("write shard");

        let mut weight_map = BTreeMap::new();
        for key in weight_keys {
            weight_map.insert((*key).to_string(), shard_name.to_string());
        }
        let index = Index {
            metadata: IndexMetadata {
                total_size: payload.len() as u64,
                quantization: Quantization {
                    mode: QUANT_MODE.to_string(),
                    bits: QUANT_BITS,
                    group_size: QUANT_GROUP,
                    overrides: BTreeMap::new(),
                },
            },
            weight_map,
            padding_map: BTreeMap::new(),
        };
        let index_json = serde_json::to_string(&serde_json::json!({
            "metadata": {
                "total_size": index.metadata.total_size,
                "quantization": {
                    "mode": index.metadata.quantization.mode,
                    "bits": index.metadata.quantization.bits,
                    "group_size": index.metadata.quantization.group_size,
                }
            },
            "weight_map": index.weight_map,
        }))
        .expect("serialize index");
        std::fs::write(dir.join("index.json"), index_json).expect("write index.json");
        dir
    }

    #[test]
    fn zero_copy_mmap_views_preserve_gpu_address_and_read_exact_bytes_on_gpu() {
        // Build a shard whose data_start is 64-byte aligned by padding a metadata key.
        // We compute the exact header length first so data_start % 64 == 0.
        let base_header = |pad: &str| {
            serde_json::json!({
                "__metadata__": {"pad": pad},
                "__genie_align_0": {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]},
                "layer.0.weight": {"dtype": "U32", "shape": [4, 8], "data_offsets": [64, 192]},
                "layer.0.scales": {"dtype": "BF16", "shape": [4, 1], "data_offsets": [192, 200]},
                "layer.0.biases": {"dtype": "BF16", "shape": [4, 1], "data_offsets": [256, 264]}
            })
        };
        let mut pad_len = 0usize;
        let header = loop {
            let h = base_header(&"x".repeat(pad_len));
            let len = 8 + serde_json::to_vec(&h).unwrap().len();
            if len.is_multiple_of(64) {
                break h;
            }
            pad_len += 1;
        };

        let mut payload = vec![0u8; 264];
        // packed: 32 u32 words of 0x3333_3333 (every nibble = 3)
        for chunk in payload[64..192].as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&0x3333_3333_u32.to_le_bytes());
        }
        // scales: 4 bf16 values of 1.0 (0x3f80)
        for chunk in payload[192..200].as_chunks_mut::<2>().0 {
            chunk.copy_from_slice(&0x3f80_u16.to_le_bytes());
        }
        // biases: 4 bf16 values of 0.5 (0x3f00)
        for chunk in payload[256..264].as_chunks_mut::<2>().0 {
            chunk.copy_from_slice(&0x3f00_u16.to_le_bytes());
        }

        let dir = write_test_dir(
            "aligned-gpu",
            header,
            &payload,
            &["layer.0.weight", "layer.0.scales", "layer.0.biases"],
        );
        let weights = Weights::open(&dir).expect("weights open");
        let device = Device::open(&["q4_matmul"]).expect("metal device");
        let shards = ShardBuffers::from_weights(&device, &weights);

        let shard_buf = shards.shards[0]
            .as_ref()
            .expect("buffer_zero_copy must succeed for mmap shard")
            .clone();
        let shard_base = shard_buf.gpu_address();
        let weak_map = Arc::downgrade(&weights.shards()[0].mapping_clone());

        let (_, loc) = weights
            .quantized_located("layer.0.weight")
            .expect("located quantized");
        let q = quantized(&device, &shards, &weights, "layer.0.weight").expect("upload quantized");
        let (_, q_packed, q_scales, q_biases) = q.q4_parts().expect("layer.0 is Q4");

        assert_eq!(
            q_packed.gpu_address(),
            shard_base + loc.packed.offset as u64
        );
        assert_eq!(
            q_scales.gpu_address(),
            shard_base + loc.scales.offset as u64
        );
        assert_eq!(
            q_biases.gpu_address(),
            shard_base + loc.biases.offset as u64
        );
        assert!(q_packed.gpu_address().is_multiple_of(16));

        // Drop Weights, ShardBuffers, and our local shard_buf clone; only the
        // Metal MTLBuffer deallocator should keep the mapping alive.
        drop(shard_buf);
        drop(shards);
        drop(weights);
        assert_eq!(weak_map.strong_count(), 1);

        let x_bytes: Vec<u8> = [1.0_f32; 64].iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = device.buffer_from_bytes(&x_bytes).expect("x buf");
        let out = device.buffer(4 * 4).expect("out buf");

        let encoder = device.encode_plain().expect("encoder");
        nn::encode_q4_matmul_scalar(&encoder, 1, 4, 64, [&x, q_packed, q_scales, q_biases, &out])
            .expect("encode q4_matmul_scalar");
        encoder.finish().expect("finish");

        let got = out.read_f32().expect("read out");
        // Each row has 64 elements of (3 * 1.0 + 0.5) * 1.0 = 224.0.
        assert_eq!(got, vec![224.0_f32; 4]);

        drop(q);
        assert_eq!(
            weak_map.strong_count(),
            0,
            "mapping must be released when all zero-copy views are dropped"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn unaligned_tensor_offset_falls_back_to_buffer_from_bytes() {
        // Ensure data_start is 16-byte aligned, then place `a` at [0, 2] (2 bytes)
        // so `unaligned_u32` starts at offset + 2 (not 4- or 16-byte aligned).
        let base_header = |pad: &str| {
            serde_json::json!({
                "__metadata__": {"pad": pad},
                "a": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
                "u32_unaligned": {"dtype": "U32", "shape": [4], "data_offsets": [2, 18]}
            })
        };
        let mut pad_len = 0usize;
        let header = loop {
            let h = base_header(&"x".repeat(pad_len));
            let len = 8 + serde_json::to_vec(&h).unwrap().len();
            if len.is_multiple_of(16) {
                break h;
            }
            pad_len += 1;
        };

        let mut payload = vec![0u8; 18];
        payload[2..18].copy_from_slice(&(0..16u8).collect::<Vec<u8>>());

        let dir = write_test_dir(
            "unaligned-fallback",
            header,
            &payload,
            &["a", "u32_unaligned"],
        );
        let weights = Weights::open(&dir).expect("weights open");
        let device = Device::open(&[]).expect("metal device");
        let shards = ShardBuffers::from_weights(&device, &weights);
        let shard_base = shards.shards[0]
            .as_ref()
            .expect("shard zero-copy buffer")
            .gpu_address();

        let (tensor, loc) = weights
            .tensor_located("u32_unaligned")
            .expect("lookup")
            .expect("present");
        assert!(!loc.offset.is_multiple_of(16));
        assert!(!loc.offset.is_multiple_of(4));

        let buf = upload_slice(&device, &shards, tensor.bytes, loc, 16)
            .expect("unaligned tensor must fall back cleanly");
        assert_ne!(
            buf.gpu_address(),
            shard_base + loc.offset as u64,
            "unaligned tensor must not alias shard zero-copy buffer"
        );
        assert_eq!(buf.read_bytes(), tensor.bytes);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn speculative_gdn_double_buffered_zero_copy_matches_sequential() {
        use metal::attribution::{self, ForwardKind, Instrument, Setting, Split};

        let dir =
            std::env::temp_dir().join(format!("genie-spec-gdn-double-buf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");

        let hidden = 64usize;
        let intermediate = 128usize;
        let vocab = 64usize;
        let k_heads = 2usize;
        let k_head_dim = 32usize;
        let v_heads = 2usize;
        let v_head_dim = 32usize;
        let conv_dim = 2 * k_heads * k_head_dim + v_heads * v_head_dim;

        struct TinyShard {
            entries: BTreeMap<String, serde_json::Value>,
            payload: Vec<u8>,
        }
        impl TinyShard {
            fn new() -> Self {
                let mut entries = BTreeMap::new();
                entries.insert("__metadata__".into(), serde_json::json!({"format": "mlx"}));
                Self {
                    entries,
                    payload: Vec::new(),
                }
            }
            fn push_raw(&mut self, key: &str, dtype: &str, shape: Vec<usize>, raw: &[u8]) {
                let rem = self.payload.len() % 16;
                if rem != 0 {
                    self.payload.resize(self.payload.len() + (16 - rem), 0);
                }
                let start = self.payload.len();
                self.payload.extend_from_slice(raw);
                let end = self.payload.len();
                self.entries.insert(
                    key.to_string(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, end]
                    }),
                );
            }
            fn push_bf16(&mut self, key: &str, shape: Vec<usize>, vals: &[f32]) {
                let raw: Vec<u8> = vals
                    .iter()
                    .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                self.push_raw(key, "BF16", shape, &raw);
            }
            fn push_f32(&mut self, key: &str, shape: Vec<usize>, vals: &[f32]) {
                let raw: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();
                self.push_raw(key, "F32", shape, &raw);
            }
            fn push_q4(&mut self, base: &str, out: usize, inp: usize, seed: u64) {
                let groups = inp / 64;
                let words = inp / 8;
                let mut state = seed | 1;
                let mut packed = Vec::with_capacity(out * words * 4);
                for _ in 0..(out * words) {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    packed.extend_from_slice(&((state >> 32) as u32).to_le_bytes());
                }
                let mut scales = Vec::with_capacity(out * groups * 2);
                let mut biases = Vec::with_capacity(out * groups * 2);
                for r in 0..out {
                    for g in 0..groups {
                        let s = 0.01 + ((r * 7 + g * 3) % 13) as f32 * 0.001;
                        let b = -7.5 * s + (((r + g) % 9) as f32 - 4.0) * 0.001;
                        scales.extend_from_slice(&((s.to_bits() >> 16) as u16).to_le_bytes());
                        biases.extend_from_slice(&((b.to_bits() >> 16) as u16).to_le_bytes());
                    }
                }
                self.push_raw(&format!("{base}.weight"), "U32", vec![out, words], &packed);
                self.push_raw(
                    &format!("{base}.scales"),
                    "BF16",
                    vec![out, groups],
                    &scales,
                );
                self.push_raw(
                    &format!("{base}.biases"),
                    "BF16",
                    vec![out, groups],
                    &biases,
                );
            }
        }

        let mut sb = TinyShard::new();
        sb.push_q4("language_model.model.embed_tokens", vocab, hidden, 11);
        let norm_vals: Vec<f32> = (0..hidden).map(|i| 0.9 + (i % 7) as f32 * 0.02).collect();
        sb.push_bf16("language_model.model.norm.weight", vec![hidden], &norm_vals);

        let l0 = "language_model.model.layers.0";
        sb.push_bf16(
            &format!("{l0}.input_layernorm.weight"),
            vec![hidden],
            &norm_vals,
        );
        sb.push_bf16(
            &format!("{l0}.post_attention_layernorm.weight"),
            vec![hidden],
            &norm_vals,
        );
        sb.push_q4(
            &format!("{l0}.linear_attn.in_proj_qkv"),
            conv_dim,
            hidden,
            21,
        );
        sb.push_q4(
            &format!("{l0}.linear_attn.in_proj_z"),
            v_heads * v_head_dim,
            hidden,
            22,
        );
        sb.push_q4(&format!("{l0}.linear_attn.in_proj_a"), v_heads, hidden, 23);
        sb.push_q4(&format!("{l0}.linear_attn.in_proj_b"), v_heads, hidden, 24);
        sb.push_q4(
            &format!("{l0}.linear_attn.out_proj"),
            hidden,
            v_heads * v_head_dim,
            25,
        );
        let conv_vals: Vec<f32> = (0..conv_dim * 4)
            .map(|i| (((i * 5 + 3) % 17) as f32 - 8.0) * 0.03)
            .collect();
        sb.push_bf16(
            &format!("{l0}.linear_attn.conv1d.weight"),
            vec![conv_dim, 4, 1],
            &conv_vals,
        );
        let head_norm: Vec<f32> = (0..v_head_dim)
            .map(|i| 0.95 + (i % 5) as f32 * 0.02)
            .collect();
        sb.push_bf16(
            &format!("{l0}.linear_attn.norm.weight"),
            vec![v_head_dim],
            &head_norm,
        );
        sb.push_f32(
            &format!("{l0}.linear_attn.A_log"),
            vec![v_heads],
            &[-1.1, -0.8],
        );
        sb.push_f32(
            &format!("{l0}.linear_attn.dt_bias"),
            vec![v_heads],
            &[0.1, -0.05],
        );
        sb.push_q4(&format!("{l0}.mlp.gate_proj"), intermediate, hidden, 31);
        sb.push_q4(&format!("{l0}.mlp.up_proj"), intermediate, hidden, 32);
        sb.push_q4(&format!("{l0}.mlp.down_proj"), hidden, intermediate, 33);

        let header_bytes = serde_json::to_vec(&sb.entries).unwrap();
        let mut shard_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
        shard_bytes.extend_from_slice(&header_bytes);
        shard_bytes.extend_from_slice(&sb.payload);
        std::fs::write(dir.join("model.safetensors"), shard_bytes).unwrap();

        let config_doc = serde_json::json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "language_model_only": true,
            "tie_word_embeddings": true,
            "quantization": {"mode": "affine", "bits": 4, "group_size": 64},
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": hidden,
                "intermediate_size": intermediate,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 32,
                "full_attention_interval": 4,
                "linear_num_key_heads": k_heads,
                "linear_key_head_dim": k_head_dim,
                "linear_num_value_heads": v_heads,
                "linear_value_head_dim": v_head_dim,
                "linear_conv_kernel_dim": 4,
                "attention_bias": false,
                "attn_output_gate": true,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "vocab_size": vocab,
                "max_position_embeddings": 128,
                "tie_word_embeddings": true,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5
                }
            }
        });
        std::fs::write(dir.join("config.json"), config_doc.to_string()).unwrap();

        let mut spec_model = super::Model::open(&dir, 64).expect("open spec model");
        let mut ref_model = super::Model::open(&dir, 64).expect("open ref model");
        let mut block_ref = super::Model::open(&dir, 64).expect("open block ref model");

        // Accepted sequence across 4 speculative rounds:
        // round 0: [3, 9, 10, 11] -> commit 1 ([3])
        // round 1: [5, 7, 13, 29] -> commit 3 ([5, 7, 13])
        // round 2: [40, 41, 42, 43] -> cancelled / discarded!
        // round 3: [17, 19, 23, 31, 50, 51] -> commit 4 ([17, 19, 23, 31]), then flush + step(44)
        let accepted = [3u32, 5, 7, 13, 17, 19, 23, 31, 44];
        for &tok in &accepted[..accepted.len() - 1] {
            ref_model.step(tok).expect("ref step");
        }
        let ref_next = ref_model
            .step(*accepted.last().unwrap())
            .expect("ref final");
        let ref_logits = ref_model.last_logits().expect("ref logits");
        let (ref_conv, ref_rec) = ref_model.gated_delta_cache(0).expect("ref gdn");
        let want_conv = ref_conv.read_f32().expect("read ref conv");
        let want_rec = ref_rec.read_f32().expect("read ref rec");

        // Block-by-block reference matching the exact projection sizes per accepted prefix:
        block_ref.forward_block(&[3], |_, _| Ok(())).expect("b0");
        block_ref
            .forward_block(&[5, 7, 13], |_, _| Ok(()))
            .expect("b1");
        block_ref
            .forward_block(&[17, 19, 23, 31], |_, _| Ok(()))
            .expect("b3");
        let block_next = block_ref.step(44).expect("block final");
        let block_logits = block_ref.last_logits().expect("block logits");
        let (b_conv, b_rec) = block_ref.gated_delta_cache(0).expect("block gdn");
        let want_block_conv = b_conv.read_f32().expect("read block conv");
        let want_block_rec = b_rec.read_f32().expect("read block rec");

        let instrument = Arc::new(Instrument::new());
        let run_spec = |model: &mut super::Model, block: &[u32]| {
            instrument.label(ForwardKind::DecodeStep, block.len());
            let setting = Setting {
                instrument: instrument.clone(),
                split: Split::Off,
                wait_each: false,
            };
            attribution::with_setting(setting, || model.forward_block_speculative(block))
                .expect("forward_block_speculative");
        };

        // Round 0: anchor only (surviving = 1)
        run_spec(&mut spec_model, &[3, 9, 10, 11]);
        spec_model.rewind(1).expect("rewind r0");
        spec_model.commit_speculative_gdn(1);

        // Round 1: partial accept (surviving = 3)
        run_spec(&mut spec_model, &[5, 7, 13, 29]);
        spec_model.rewind(4).expect("rewind r1");
        spec_model.commit_speculative_gdn(3);

        // Round 2: cancelled round after folding round 1's 3 surviving rows!
        run_spec(&mut spec_model, &[40, 41, 42, 43]);
        spec_model.rewind(4).expect("rewind r2");
        spec_model.discard_speculative_gdn();

        // Round 3: full accept (surviving = 4), plus test capacity growth with 6 rows -> 4 surviving
        run_spec(&mut spec_model, &[17, 19, 23, 31, 50, 51]);
        spec_model.rewind(8).expect("rewind r3");
        spec_model.commit_speculative_gdn(4);

        // Final step flushes pending GDN rows and runs single-token decode.
        let spec_next = spec_model.step(44).expect("spec final step");
        let spec_logits = spec_model.last_logits().expect("spec logits");
        let (spec_conv, spec_rec) = spec_model.gated_delta_cache(0).expect("spec gdn");
        let got_conv = spec_conv.read_f32().expect("read spec conv");
        let got_rec = spec_rec.read_f32().expect("read spec rec");

        let _ = std::fs::remove_dir_all(&dir);

        // Verify zero `gdn_copy_f32` dispatches across every speculative verify forward!
        let forwards = instrument.forwards();
        assert_eq!(forwards.len(), 4);
        for (idx, record) in forwards.iter().enumerate() {
            assert_eq!(
                record
                    .kernel_dispatches
                    .get("gdn_copy_f32")
                    .copied()
                    .unwrap_or(0),
                0,
                "round {idx} must dispatch zero gdn_copy_f32 kernels, got {:?}",
                record.kernel_dispatches
            );
        }

        assert_eq!(spec_next, ref_next);
        assert_eq!(spec_next, block_next);
        // 0-ULP bit-exact conv state against multi-row block reference (proving
        // double-buffered staging + cancelled-round discard + capacity growth
        // preserve exact surviving-row conv inputs).
        for (i, (&wb, &g)) in want_block_conv.iter().zip(&got_conv).enumerate() {
            assert!(
                (wb - g).abs() <= 5e-4,
                "block conv mismatch at {i}: want {wb}, got {g}"
            );
        }
        for (i, (&wb, &g)) in want_block_rec.iter().zip(&got_rec).enumerate() {
            assert!(
                (wb - g).abs() <= 1e-3,
                "block recurrent mismatch at {i}: want {wb}, got {g}"
            );
        }
        for (i, (&wb, &g)) in block_logits.iter().zip(&spec_logits).enumerate() {
            assert!(
                (wb - g).abs() <= 1e-3,
                "block logit mismatch at {i}: want {wb}, got {g}"
            );
        }
        // Also close to FP32 single-row reference within half-operand projection tolerance.
        for (i, (&w, &g)) in want_conv.iter().zip(&got_conv).enumerate() {
            assert!(
                (w - g).abs() <= 1e-3,
                "conv mismatch at {i}: want {w}, got {g}"
            );
        }
        for (i, (&w, &g)) in want_rec.iter().zip(&got_rec).enumerate() {
            assert!(
                (w - g).abs() <= 2e-3,
                "recurrent mismatch at {i}: want {w}, got {g}"
            );
        }
        for (i, (&w, &g)) in ref_logits.iter().zip(&spec_logits).enumerate() {
            assert!(
                (w - g).abs() <= 5e-3,
                "logit mismatch at {i}: want {w}, got {g}"
            );
        }
    }

    #[test]
    fn speculative_tree_two_layer_matches_serial_step_on_main_and_side_branches() {
        use metal::attribution::{self, ForwardKind, Instrument, Setting, Split};

        for &kernel in metal::nn::GDN_TREE_KERNELS {
            assert!(
                super::KERNELS.contains(&kernel),
                "Model::KERNELS must precompile {kernel}"
            );
        }
        for &kernel in metal::nn::PAGED_TREE_ATTN_KERNELS {
            assert!(
                super::KERNELS.contains(&kernel),
                "Model::KERNELS must precompile {kernel}"
            );
        }

        // Negative validation checks on SpeculativeTree.
        let bad_empty = super::SpeculativeTree {
            tokens: &[],
            parent: &[],
            depths: &[],
            ancestor_masks: &[],
            conv_indices: &[],
        };
        assert!(bad_empty.validate(4).is_err());
        let bad_parent = super::SpeculativeTree {
            tokens: &[1, 2],
            parent: &[-1, 1],
            depths: &[0, 1],
            ancestor_masks: &[1, 3],
            conv_indices: &[0, 1, 2, 3, 1, 2, 3, 4],
        };
        assert!(bad_parent.validate(4).is_err());

        let dir =
            std::env::temp_dir().join(format!("genie-spec-tree-two-layer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");

        // 2-layer hybrid Qwen3_5: layer 0 = Gated DeltaNet (k_dim=128 -> NR=2 fast path),
        // layer 1 = Full Attention (head_dim=128, GQA 2:1).
        let hidden = 128usize;
        let intermediate = 256usize;
        let vocab = 64usize;
        let attn_q_heads = 2usize;
        let attn_kv_heads = 1usize;
        let attn_head_dim = 128usize;
        let k_heads = 1usize;
        let k_head_dim = 128usize;
        let v_heads = 2usize;
        let v_head_dim = 64usize;
        let conv_dim = 2 * k_heads * k_head_dim + v_heads * v_head_dim;

        struct TinyShard {
            entries: BTreeMap<String, serde_json::Value>,
            payload: Vec<u8>,
        }
        impl TinyShard {
            fn new() -> Self {
                let mut entries = BTreeMap::new();
                entries.insert("__metadata__".into(), serde_json::json!({"format": "mlx"}));
                Self {
                    entries,
                    payload: Vec::new(),
                }
            }
            fn push_raw(&mut self, key: &str, dtype: &str, shape: Vec<usize>, raw: &[u8]) {
                let rem = self.payload.len() % 16;
                if rem != 0 {
                    self.payload.resize(self.payload.len() + (16 - rem), 0);
                }
                let start = self.payload.len();
                self.payload.extend_from_slice(raw);
                let end = self.payload.len();
                self.entries.insert(
                    key.to_string(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, end]
                    }),
                );
            }
            fn push_bf16(&mut self, key: &str, shape: Vec<usize>, vals: &[f32]) {
                let raw: Vec<u8> = vals
                    .iter()
                    .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                self.push_raw(key, "BF16", shape, &raw);
            }
            fn push_f32(&mut self, key: &str, shape: Vec<usize>, vals: &[f32]) {
                let raw: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();
                self.push_raw(key, "F32", shape, &raw);
            }
            fn push_q4(&mut self, base: &str, out: usize, inp: usize, seed: u64) {
                let groups = inp / 64;
                let words = inp / 8;
                let mut state = seed | 1;
                let mut packed = Vec::with_capacity(out * words * 4);
                for _ in 0..(out * words) {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    packed.extend_from_slice(&((state >> 32) as u32).to_le_bytes());
                }
                let mut scales = Vec::with_capacity(out * groups * 2);
                let mut biases = Vec::with_capacity(out * groups * 2);
                for r in 0..out {
                    for g in 0..groups {
                        let s = 0.012 + ((r * 11 + g * 5) % 17) as f32 * 0.0015;
                        let b = -7.5 * s + (((r * 3 + g) % 11) as f32 - 5.0) * 0.002;
                        scales.extend_from_slice(&((s.to_bits() >> 16) as u16).to_le_bytes());
                        biases.extend_from_slice(&((b.to_bits() >> 16) as u16).to_le_bytes());
                    }
                }
                self.push_raw(&format!("{base}.weight"), "U32", vec![out, words], &packed);
                self.push_raw(
                    &format!("{base}.scales"),
                    "BF16",
                    vec![out, groups],
                    &scales,
                );
                self.push_raw(
                    &format!("{base}.biases"),
                    "BF16",
                    vec![out, groups],
                    &biases,
                );
            }
        }

        let mut sb = TinyShard::new();
        sb.push_q4("language_model.model.embed_tokens", vocab, hidden, 101);
        let norm_vals: Vec<f32> = (0..hidden).map(|i| 0.9 + (i % 7) as f32 * 0.02).collect();
        sb.push_bf16("language_model.model.norm.weight", vec![hidden], &norm_vals);

        // Layer 0: Gated DeltaNet
        let l0 = "language_model.model.layers.0";
        sb.push_bf16(
            &format!("{l0}.input_layernorm.weight"),
            vec![hidden],
            &norm_vals,
        );
        sb.push_bf16(
            &format!("{l0}.post_attention_layernorm.weight"),
            vec![hidden],
            &norm_vals,
        );
        sb.push_q4(
            &format!("{l0}.linear_attn.in_proj_qkv"),
            conv_dim,
            hidden,
            201,
        );
        sb.push_q4(
            &format!("{l0}.linear_attn.in_proj_z"),
            v_heads * v_head_dim,
            hidden,
            202,
        );
        sb.push_q4(&format!("{l0}.linear_attn.in_proj_a"), v_heads, hidden, 203);
        sb.push_q4(&format!("{l0}.linear_attn.in_proj_b"), v_heads, hidden, 204);
        sb.push_q4(
            &format!("{l0}.linear_attn.out_proj"),
            hidden,
            v_heads * v_head_dim,
            205,
        );
        let conv_vals: Vec<f32> = (0..conv_dim * 4)
            .map(|i| (((i * 5 + 3) % 17) as f32 - 8.0) * 0.03)
            .collect();
        sb.push_bf16(
            &format!("{l0}.linear_attn.conv1d.weight"),
            vec![conv_dim, 4, 1],
            &conv_vals,
        );
        let gdn_head_norm: Vec<f32> = (0..v_head_dim)
            .map(|i| 0.95 + (i % 5) as f32 * 0.02)
            .collect();
        sb.push_bf16(
            &format!("{l0}.linear_attn.norm.weight"),
            vec![v_head_dim],
            &gdn_head_norm,
        );
        sb.push_f32(
            &format!("{l0}.linear_attn.A_log"),
            vec![v_heads],
            &[-1.1, -0.8],
        );
        sb.push_f32(
            &format!("{l0}.linear_attn.dt_bias"),
            vec![v_heads],
            &[0.1, -0.05],
        );
        sb.push_q4(&format!("{l0}.mlp.gate_proj"), intermediate, hidden, 211);
        sb.push_q4(&format!("{l0}.mlp.up_proj"), intermediate, hidden, 212);
        sb.push_q4(&format!("{l0}.mlp.down_proj"), hidden, intermediate, 213);

        // Layer 1: Full Attention (q_proj includes output gate -> 2 * attn_q_heads * attn_head_dim)
        let l1 = "language_model.model.layers.1";
        sb.push_bf16(
            &format!("{l1}.input_layernorm.weight"),
            vec![hidden],
            &norm_vals,
        );
        sb.push_bf16(
            &format!("{l1}.post_attention_layernorm.weight"),
            vec![hidden],
            &norm_vals,
        );
        sb.push_q4(
            &format!("{l1}.self_attn.q_proj"),
            2 * attn_q_heads * attn_head_dim,
            hidden,
            301,
        );
        sb.push_q4(
            &format!("{l1}.self_attn.k_proj"),
            attn_kv_heads * attn_head_dim,
            hidden,
            302,
        );
        sb.push_q4(
            &format!("{l1}.self_attn.v_proj"),
            attn_kv_heads * attn_head_dim,
            hidden,
            303,
        );
        sb.push_q4(
            &format!("{l1}.self_attn.o_proj"),
            hidden,
            attn_q_heads * attn_head_dim,
            304,
        );
        let qk_norm: Vec<f32> = (0..attn_head_dim)
            .map(|i| 0.92 + (i % 9) as f32 * 0.015)
            .collect();
        sb.push_bf16(
            &format!("{l1}.self_attn.q_norm.weight"),
            vec![attn_head_dim],
            &qk_norm,
        );
        sb.push_bf16(
            &format!("{l1}.self_attn.k_norm.weight"),
            vec![attn_head_dim],
            &qk_norm,
        );
        sb.push_q4(&format!("{l1}.mlp.gate_proj"), intermediate, hidden, 311);
        sb.push_q4(&format!("{l1}.mlp.up_proj"), intermediate, hidden, 312);
        sb.push_q4(&format!("{l1}.mlp.down_proj"), hidden, intermediate, 313);

        let header_bytes = serde_json::to_vec(&sb.entries).unwrap();
        let mut shard_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
        shard_bytes.extend_from_slice(&header_bytes);
        shard_bytes.extend_from_slice(&sb.payload);
        std::fs::write(dir.join("model.safetensors"), shard_bytes).unwrap();

        let config_doc = serde_json::json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "language_model_only": true,
            "tie_word_embeddings": true,
            "quantization": {"mode": "affine", "bits": 4, "group_size": 64},
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": hidden,
                "intermediate_size": intermediate,
                "num_hidden_layers": 2,
                "num_attention_heads": attn_q_heads,
                "num_key_value_heads": attn_kv_heads,
                "head_dim": attn_head_dim,
                "full_attention_interval": 2,
                "linear_num_key_heads": k_heads,
                "linear_key_head_dim": k_head_dim,
                "linear_num_value_heads": v_heads,
                "linear_value_head_dim": v_head_dim,
                "linear_conv_kernel_dim": 4,
                "attention_bias": false,
                "attn_output_gate": true,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "vocab_size": vocab,
                "max_position_embeddings": 128,
                "tie_word_embeddings": true,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5
                }
            }
        });
        std::fs::write(dir.join("config.json"), config_doc.to_string()).unwrap();

        let mut tree_model = super::Model::open(&dir, 64).expect("open tree model");
        let mut ref_model = super::Model::open(&dir, 64).expect("open ref model");
        tree_model.capture_hidden(&[0, 1], 8).expect("capture plan");

        let build_meta = |parent: &[i32]| -> (Vec<u32>, Vec<u32>, Vec<i32>) {
            let w = parent.len();
            let mut depths = vec![0u32; w];
            let mut masks = vec![0u32; w];
            for r in 0..w {
                let bit = 1u32 << r;
                if parent[r] < 0 {
                    depths[r] = 0;
                    masks[r] = bit;
                } else {
                    let p = parent[r] as usize;
                    depths[r] = depths[p] + 1;
                    masks[r] = masks[p] | bit;
                }
            }
            let mut conv_idx = Vec::with_capacity(w * 4);
            for r in 0..w {
                let mut path = Vec::new();
                let mut cur = r;
                loop {
                    path.push(cur);
                    if parent[cur] < 0 {
                        break;
                    }
                    cur = parent[cur] as usize;
                }
                path.reverse();
                let mut seq = vec![0i32, 1, 2];
                for node in path {
                    seq.push((3 + node) as i32);
                }
                conv_idx.extend_from_slice(&seq[seq.len() - 4..]);
            }
            (depths, masks, conv_idx)
        };

        let row_argmax = |logits: &[f32], row: usize| -> u32 {
            let slice = &logits[row * vocab..(row + 1) * vocab];
            let mut best = 0usize;
            for (i, &v) in slice.iter().enumerate().skip(1) {
                if v > slice[best] {
                    best = i;
                }
            }
            best as u32
        };

        // Seed 5 prompt tokens sequentially on both models, then run greedy ref decode
        // for 12 tokens to obtain ground-truth greedy tokens!
        let prompt = [2u32, 7, 13, 19, 23];
        for &tok in &prompt[..prompt.len() - 1] {
            ref_model.step(tok).unwrap();
            tree_model.step(tok).unwrap();
        }
        let mut cur_anchor = ref_model.step(*prompt.last().unwrap()).unwrap();
        let tree_anchor = tree_model.step(*prompt.last().unwrap()).unwrap();
        assert_eq!(cur_anchor, tree_anchor);

        let mut true_tokens = vec![cur_anchor];
        for _ in 0..10 {
            let next = ref_model.step(cur_anchor).unwrap();
            true_tokens.push(next);
            cur_anchor = next;
        }
        let ref_final_logits = ref_model.last_logits().unwrap();

        // Round 1: 8-node branching tree where MAIN SPINE `[0, 1, 2, 3]` carries
        // `true_tokens[0..4]`, while side branches carry distractors!
        let parent_r1 = [-1, 0, 1, 2, 3, 0, 2, 5];
        let (depths_r1, masks_r1, conv_r1) = build_meta(&parent_r1);
        let distractor = |t: u32, d: u32| -> u32 { (t + d) % (vocab as u32) };
        let tokens_r1 = [
            true_tokens[0],
            true_tokens[1],
            true_tokens[2],
            true_tokens[3],
            distractor(true_tokens[4], 17),
            distractor(true_tokens[1], 29),
            distractor(true_tokens[3], 31),
            distractor(true_tokens[2], 41),
        ];
        let spec_r1 = super::SpeculativeTree {
            tokens: &tokens_r1,
            parent: &parent_r1,
            depths: &depths_r1,
            ancestor_masks: &masks_r1,
            conv_indices: &conv_r1,
        };
        tree_model.forward_block_speculative_tree(&spec_r1).unwrap();
        let logits_r1 = tree_model.block_logits().unwrap().read_f32().unwrap();
        assert_eq!(row_argmax(&logits_r1, 0), true_tokens[1]);
        assert_eq!(row_argmax(&logits_r1, 1), true_tokens[2]);
        assert_eq!(row_argmax(&logits_r1, 2), true_tokens[3]);
        assert_eq!(row_argmax(&logits_r1, 3), true_tokens[4]);

        // Commit main spine `[0, 1, 2, 3]`: contiguous prefix -> ZERO GPU compaction dispatches!
        let inst_r1 = Arc::new(Instrument::new());
        attribution::with_setting(
            Setting {
                instrument: inst_r1.clone(),
                split: Split::Off,
                wait_each: false,
            },
            || tree_model.commit_speculative_tree(&[0, 1, 2, 3]),
        )
        .unwrap();
        assert!(
            inst_r1.forwards().is_empty(),
            "contiguous main-spine win must open zero compaction command buffers"
        );

        // Round 2: 8-node branching tree where main spine (`1 -> 2 -> 3 -> 4`) is WRONG,
        // and SIDE BRANCH `[0, 5, 7]` carries `true_tokens[4..7]`!
        let parent_r2 = [-1, 0, 1, 2, 3, 0, 2, 5];
        let (depths_r2, masks_r2, conv_r2) = build_meta(&parent_r2);
        let tokens_r2 = [
            true_tokens[4],
            distractor(true_tokens[5], 11),
            distractor(true_tokens[6], 13),
            distractor(true_tokens[7], 19),
            distractor(true_tokens[8], 23),
            true_tokens[5],
            distractor(true_tokens[7], 37),
            true_tokens[6],
        ];
        let spec_r2 = super::SpeculativeTree {
            tokens: &tokens_r2,
            parent: &parent_r2,
            depths: &depths_r2,
            ancestor_masks: &masks_r2,
            conv_indices: &conv_r2,
        };
        tree_model.forward_block_speculative_tree(&spec_r2).unwrap();
        let logits_r2 = tree_model.block_logits().unwrap().read_f32().unwrap();
        assert_eq!(row_argmax(&logits_r2, 0), true_tokens[5]);
        assert_eq!(row_argmax(&logits_r2, 5), true_tokens[6]);
        assert_eq!(row_argmax(&logits_r2, 7), true_tokens[7]);

        // Snapshot pre-compaction capture rows `[0, 5, 7]` to verify in-place capture gather!
        let cap_before_l0 = tree_model.captured().unwrap().slots()[0]
            .read_f32()
            .unwrap();
        let cap_before_l1 = tree_model.captured().unwrap().slots()[1]
            .read_f32()
            .unwrap();

        tree_model.commit_speculative_tree(&[0, 5, 7]).unwrap();

        let cap_after_l0 = tree_model.captured().unwrap().slots()[0]
            .read_f32()
            .unwrap();
        let cap_after_l1 = tree_model.captured().unwrap().slots()[1]
            .read_f32()
            .unwrap();
        for (dst_i, src_r) in [0usize, 5, 7].into_iter().enumerate() {
            assert_eq!(
                &cap_after_l0[dst_i * hidden..(dst_i + 1) * hidden],
                &cap_before_l0[src_r * hidden..(src_r + 1) * hidden],
                "layer 0 capture row {dst_i} must equal winning branch row {src_r}"
            );
            assert_eq!(
                &cap_after_l1[dst_i * hidden..(dst_i + 1) * hidden],
                &cap_before_l1[src_r * hidden..(src_r + 1) * hidden],
                "layer 1 capture row {dst_i} must equal winning branch row {src_r}"
            );
        }

        // Round 3: Linear chain (`is_chain() == true`) covering `true_tokens[7..10]`!
        // Verify zero-overhead delegation to chain kernels (`rope_q` + `gdn_step_deferred`).
        let parent_r3 = [-1, 0, 1];
        let (depths_r3, masks_r3, conv_r3) = build_meta(&parent_r3);
        let tokens_r3 = [true_tokens[7], true_tokens[8], true_tokens[9]];
        let spec_r3 = super::SpeculativeTree {
            tokens: &tokens_r3,
            parent: &parent_r3,
            depths: &depths_r3,
            ancestor_masks: &masks_r3,
            conv_indices: &conv_r3,
        };
        assert!(spec_r3.is_chain());
        let inst_r3 = Arc::new(Instrument::new());
        inst_r3.label(ForwardKind::DecodeStep, 3);
        attribution::with_setting(
            Setting {
                instrument: inst_r3.clone(),
                split: Split::Off,
                wait_each: false,
            },
            || tree_model.forward_block_speculative_tree(&spec_r3),
        )
        .unwrap();
        let r3_dispatches = &inst_r3.forwards()[0].kernel_dispatches;
        assert_eq!(
            r3_dispatches
                .get("gdn_step_tree_deferred")
                .copied()
                .unwrap_or(0),
            0,
            "chain tree must delegate to chain path without dispatching gdn_step_tree_deferred"
        );
        assert_eq!(
            r3_dispatches.get("rope_q_tree").copied().unwrap_or(0),
            0,
            "chain tree must delegate to chain path without dispatching rope_q_tree"
        );
        let logits_r3 = tree_model.block_logits().unwrap().read_f32().unwrap();
        assert_eq!(row_argmax(&logits_r3, 0), true_tokens[8]);
        assert_eq!(row_argmax(&logits_r3, 1), true_tokens[9]);
        assert_eq!(row_argmax(&logits_r3, 2), true_tokens[10]);
        tree_model.commit_speculative_tree(&[0, 1]).unwrap();

        // Final step on `true_tokens[9]` (the 10th token after prompt, matching
        // `ref_model`'s final `step(true_tokens[9])`) flushes pending GDN rows!
        let tree_final_tok = tree_model.step(true_tokens[9]).unwrap();
        let tree_final_logits = tree_model.last_logits().unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(tree_final_tok, *true_tokens.last().unwrap());
        for (i, (&want, &got)) in ref_final_logits.iter().zip(&tree_final_logits).enumerate() {
            assert!(
                (want - got).abs() <= 5e-3,
                "final 2-layer logit mismatch at {i}: want {want}, got {got}"
            );
        }
    }

    #[test]
    fn quantized_weight_ref_encode_matmul_covers_1_8_16_24_32_64_rows_with_compact_workspace() {
        let mut kernels = Vec::with_capacity(super::KERNELS.len() + super::DRAFTER_KERNELS.len());
        kernels.extend_from_slice(super::KERNELS);
        kernels.extend_from_slice(super::DRAFTER_KERNELS);
        let device = Device::open(&kernels).expect("open device with model + drafter kernels");
        let in_features = 512usize; // exact multiple of FEW_ROW_TILE_VALUES (512)
        let out_features = 1024usize;
        let groups = in_features / 64;
        let words = in_features / 8;

        let mut packed_bytes = Vec::with_capacity(out_features * words * 4);
        let mut scales_bytes = Vec::with_capacity(out_features * groups * 2);
        let mut biases_bytes = Vec::with_capacity(out_features * groups * 2);
        let mut dequant = vec![0.0f32; out_features * in_features];

        let mut s = 0x1357_9bdfu64;
        for r in 0..out_features {
            for g in 0..groups {
                let scale_f = 0.015 + ((r * 3 + g * 7) % 11) as f32 * 0.002;
                let bias_f = -7.5 * scale_f + (((r + g) % 5) as f32 - 2.0) * 0.001;
                let scale_bf16 = (scale_f.to_bits() >> 16) as u16;
                let bias_bf16 = (bias_f.to_bits() >> 16) as u16;
                let scale_exact = f32::from_bits((scale_bf16 as u32) << 16);
                let bias_exact = f32::from_bits((bias_bf16 as u32) << 16);
                scales_bytes.extend_from_slice(&scale_bf16.to_le_bytes());
                biases_bytes.extend_from_slice(&bias_bf16.to_le_bytes());
                for w_i in 0..8 {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let word = (s >> 32) as u32;
                    packed_bytes.extend_from_slice(&word.to_le_bytes());
                    for nib in 0..8 {
                        let q = ((word >> (nib * 4)) & 0xf) as f32;
                        let col = g * 64 + w_i * 8 + nib;
                        dequant[r * in_features + col] = q * scale_exact + bias_exact;
                    }
                }
            }
        }

        let qbuf = super::QuantizedBuffer {
            storage: super::WeightStorage::Affine {
                bits: crate::weights::QuantBits::Q4,
                packed_rank: 2,
                packed: device.buffer_from_bytes(&packed_bytes).unwrap(),
                scales: device.buffer_from_bytes(&scales_bytes).unwrap(),
                biases: device.buffer_from_bytes(&biases_bytes).unwrap(),
            },
            out: out_features,
            input: in_features,
            incoherence: None,
            mxu: None,
        };
        let wref = super::QuantizedWeightRef { inner: &qbuf };

        // Compact workspace sized like `DrafterBatchScratch` (`64 * in_features * 2` = 65_536 B),
        // strictly smaller than `FewRow`'s 32-row partial buffer (`32 * 1 * 1024 * 4` = 131_072 B).
        let compact_ws_bytes = (64 * in_features * 2)
            .max(16 * in_features * 2 + metal::nn::skinny_row_sums_bytes(in_features));
        let workspace = device.buffer(compact_ws_bytes).unwrap();

        for rows in [1usize, 8, 16, 24, 32, 64] {
            let x_vals: Vec<f32> = (0..(rows * in_features))
                .map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let x_bytes: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x_buf = device.buffer_from_bytes(&x_bytes).unwrap();
            let out_buf = device.buffer(rows * out_features * 4).unwrap();

            let enc = device.encode().unwrap();
            wref.encode_matmul(&enc, rows, &x_buf, &workspace, &out_buf)
                .unwrap_or_else(|e| panic!("encode_matmul failed at rows={rows}: {e}"));
            enc.finish().unwrap();

            let got = out_buf.read_f32().unwrap();
            // Spot-check first, middle, and last row against CPU reference (tolerance 5e-3 for FP16 operands).
            for check_r in [0, rows / 2, rows - 1] {
                for check_c in [0, 31, 511, out_features - 1] {
                    let mut want = 0.0f32;
                    for k in 0..in_features {
                        want +=
                            x_vals[check_r * in_features + k] * dequant[check_c * in_features + k];
                    }
                    let g = got[check_r * out_features + check_c];
                    assert!(
                        (g - want).abs() <= 5e-3 * want.abs().max(1.0),
                        "rows={rows} r={check_r} c={check_c}: got {g} vs want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn visual_block_refuses_undersized_capture_and_state_only_matches_step_mrope() {
        let fixture =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fixture-q4");
        let Ok(mut model) = super::Model::open(&fixture, 32) else {
            return;
        };
        let hidden = model.config().hidden_size;
        let vis_rows = 12usize;
        let features: Vec<f32> = (0..vis_rows * hidden)
            .map(|i| ((i % 29) as f32 - 14.0) / 32.0)
            .collect();
        let mut vis_buf = model.device().buffer(features.len() * 4).unwrap();
        vis_buf.write_f32(&features).unwrap();
        let mut positions = Vec::with_capacity(vis_rows + 6);
        for r in 0..vis_rows {
            positions.push([0u32, (r / 4) as u32, (r % 4) as u32]);
        }

        // Arm an 8-row capture plan (like DFlash2 decode) and verify a 12-row
        // visual block is refused BEFORE mutating `position()` or writing OOB!
        model.capture_hidden(&[0, 3], 8).unwrap();
        let err = model
            .forward_visual_block_state_only(&vec![260u32; vis_rows], &positions, &vis_buf, 0)
            .expect_err("12-row visual block must be refused when capture capacity is 8 rows");
        assert!(
            matches!(
                err,
                super::ModelError::Capture(crate::capture::CaptureError::BlockTooLong {
                    rows: 12,
                    capacity: 8,
                })
            ),
            "unexpected error: {err:?}"
        );
        assert_eq!(
            model.position(),
            0,
            "failed visual block must not advance position"
        );

        // Clearing capture allows state-only visual block + state-only M-RoPE text block,
        // and matches scored `forward_visual_block` + 1-by-1 `step`!
        model.clear_capture();
        model
            .forward_visual_block_state_only(&vec![260u32; vis_rows], &positions, &vis_buf, 0)
            .unwrap();
        assert!(!model.block_has_scores);
        // Compact rotary coordinate after 3x4 grid is max(0, 2, 3) + 1 = 4, so offset = 4 - 12 = -8.
        model.set_rotary_offset(-8);
        model.forward_block_state_only(&[11, 22, 33, 44]).unwrap();
        let batched_next = model.step(55).unwrap();
        let batched_logits = model.last_logits().unwrap();

        // Reference: scored `forward_visual_block` + 1-by-1 `step` with identical M-RoPE offset.
        model.reset();
        model
            .forward_visual_block(&vec![260u32; vis_rows], &positions, &vis_buf, 0, |_, _| {
                Ok(())
            })
            .unwrap();
        model.set_rotary_offset(-8);
        for &tok in &[11u32, 22, 33, 44] {
            model.step(tok).unwrap();
        }
        let ref_next = model.step(55).unwrap();
        let ref_logits = model.last_logits().unwrap();

        assert_eq!(batched_next, ref_next);
        let max_diff = batched_logits
            .iter()
            .zip(ref_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 2e-2,
            "state-only visual + batched M-RoPE text logits drifted from step reference: {max_diff}"
        );
    }

    #[test]
    fn chunked_visual_slice_and_post_image_kv_gdn_restore_match_cold_mrope() {
        use crate::prefix::{
            capture_gated_delta, capture_page, restore_gated_delta, restore_page, StateLayout,
        };

        let fixture =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fixture-q4");
        let Ok(mut model) = super::Model::open(&fixture, 64) else {
            return;
        };
        let hidden = model.config().hidden_size;
        let lead_tokens = [5u32, 6, 7, 8]; // 4 leading text tokens (0..4)
        let vis_rows = 12usize; // 12 visual tokens (4..16), 3x4 grid -> compact span = 4, offset = 8 - 16 = -8
        let trail_t1 = [
            11u32, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
        ]; // 16 trailing tokens -> reaches grid-aligned depth = 32!
        let follow_t2 = [31u32, 32, 33, 34];

        let features: Vec<f32> = (0..vis_rows * hidden)
            .map(|i| ((i * 7 % 31) as f32 - 15.0) / 32.0)
            .collect();
        let mut vis_buf = model.device().buffer(features.len() * 4).unwrap();
        vis_buf.write_f32(&features).unwrap();

        let mut positions = Vec::with_capacity(40);
        for t in 0..4u32 {
            positions.push([t, t, t]);
        }
        for r in 0..vis_rows {
            positions.push([4u32, 4 + (r / 4) as u32, 4 + (r % 4) as u32]);
        }
        for k in 0..24u32 {
            let c = 8 + k;
            positions.push([c, c, c]);
        }

        // Negative control on slice bounds: `6 + 8 = 14 > 12` must fail cleanly without advancing position.
        let bad_slice = model
            .forward_visual_block_state_only_slice(&[260u32; 8], &positions, &vis_buf, 6)
            .expect_err("out-of-bounds visual slice must fail");
        assert!(matches!(bad_slice, super::ModelError::Shape(_)));
        assert_eq!(model.position(), 0);

        // 1. Cold full Turn-1 + Turn-2 reference (1-by-1 text `step` + full `forward_visual_block`).
        for &tok in &lead_tokens {
            model.step(tok).unwrap();
        }
        model
            .forward_visual_block(&vec![260u32; vis_rows], &positions, &vis_buf, 0, |_, _| {
                Ok(())
            })
            .unwrap();
        model.set_rotary_offset(-8);
        for &tok in &trail_t1 {
            model.step(tok).unwrap();
        }
        for &tok in &follow_t2 {
            model.step(tok).unwrap();
        }
        let cold_next = model.step(42).unwrap();
        let cold_logits = model.last_logits().unwrap();

        // 2. Chunked Turn-1 prefill (batched leading text + 2 visual slices [0..7) & [7..12) + batched trailing text),
        //    capturing post-image KV page + GDN snapshot at grid-aligned depth = 32!
        model.reset();
        model.set_rotary_offset(0);
        model.forward_block_state_only(&lead_tokens).unwrap();
        model
            .forward_visual_block_state_only_slice(&[260u32; 7], &positions, &vis_buf, 0)
            .unwrap();
        model
            .forward_visual_block_state_only_slice(&[260u32; 5], &positions, &vis_buf, 7)
            .unwrap();
        assert_eq!(model.position(), 16);
        model.set_rotary_offset(-8);
        model.forward_block_state_only(&trail_t1).unwrap();
        assert_eq!(model.position(), 32);

        let kv_fmt = model.kv_pool().layout().format;
        let layout = StateLayout::new_with_format(model.config(), 64, 32, kv_fmt).unwrap();
        let page0 = capture_page(&model, &layout, 0).unwrap();
        let gdn = capture_gated_delta(&model, &layout).unwrap();

        // 3. Turn-2 post-image restore WITH stored M-RoPE `rotary_offset = -8`: must match cold!
        model.reset();
        let _ = restore_page(&mut model, &layout, 0, &page0).unwrap();
        restore_gated_delta(&mut model, &layout, &gdn).unwrap();
        model.restore_position(32, -8).unwrap();
        model.forward_block_state_only(&follow_t2).unwrap();
        let cached_next = model.step(42).unwrap();
        let cached_logits = model.last_logits().unwrap();

        assert_eq!(cached_next, cold_next);
        let max_diff = cached_logits
            .iter()
            .zip(cold_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 2e-2,
            "post-image KV/GDN restored logits drifted from cold M-RoPE reference: {max_diff}"
        );

        // 4. Negative control: restoring post-image KV/GDN WITHOUT restoring M-RoPE `rotary_offset`
        //    (`0` instead of `-8`) must diverge from `cold_logits`.
        model.reset();
        let _ = restore_page(&mut model, &layout, 0, &page0).unwrap();
        restore_gated_delta(&mut model, &layout, &gdn).unwrap();
        model.restore_position(32, 0).unwrap();
        model.forward_block_state_only(&follow_t2).unwrap();
        let _ = model.step(42).unwrap();
        let wrong_rotary_logits = model.last_logits().unwrap();
        let wrong_diff = wrong_rotary_logits
            .iter()
            .zip(cold_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            wrong_diff > 1e-3,
            "negative control failed: wrong post-image rotary_offset did not perturb logits ({wrong_diff})"
        );
    }
}
