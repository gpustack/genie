//! The ANE lane's kernels: the host side of staging, packing and joining.
//!
//! The Neural Engine lane of a prefill's dense FFN multiplies int8 weights
//! and activations that this side produces. The activations are rotated and
//! quantized per token by [`encode_rotate`] and packed channel-major by
//! [`encode_pack`]; the weights are dequantized from the affine 4-bit form,
//! rotated and quantized per row by [`encode_stage_q4`], whose per-row scales
//! [`encode_row_scale_q4`] computes once per layer. The GPU's own part of the
//! projection runs through [`encode_down_gpu`], which covers the columns the
//! lane does not take. [`encode_join`] adds the ANE's partial down projection
//! to the GPU's own, in fp32, and flags any value that came back not finite.
//!
//! The kernels live in `crates/metal/kernels/ane_ffn.metal`, and the CPU
//! reference they are checked against is `crates/models/ane/src/stage_ref.rs`.

use std::sync::Arc;

use mtl::prelude::ProtocolObject;

use crate::nn::{ActivationFormat, Buffer, Device, Encoder, GpuError, MAX_THREADGROUP};

/// Default maximum token rows dispatched in one ANE prefill block.
pub const DEFAULT_ANE_BLOCK_ROWS_LIMIT: usize = 1024;

/// The rotation block the hidden inputs and the weight rows over them rotate
/// in.
pub const INPUT_BLOCK: usize = 128;

/// The rotation block a layer's intermediate rows rotate in.
pub const INTERMEDIATE_BLOCK: usize = 512;

/// The simdgroups one rotate threadgroup holds.
pub const ROTATE_SIMDGROUPS: usize = 4;

/// The values one rotate threadgroup covers: four simdgroups of 128 threads,
/// each covering 512 values of its row.
pub const ROTATE_GROUP: usize = INPUT_BLOCK * ROTATE_SIMDGROUPS;

/// The lanes one rotate or staging threadgroup holds.
pub const ROTATE_THREADS: usize = INPUT_BLOCK;

/// The weight rows one staging threadgroup holds.
pub const STAGE_ROWS: usize = 4;

/// The pack and join tile.
pub const TILE: usize = 32;
pub const TILE_ROWS: usize = 8;

/// The int8 magnitude every lane value is quantized against.
pub const INT8_PEAK: i32 = 127;

/// The divisor the ANE dequantizes every int8 value by.
pub const INT8_UNIT: i32 = INT8_PEAK;

/// Every kernel the lane dispatches, in the device's pipeline list order.
pub const KERNELS: &[&str] = &[
    "ane_ffn_rotate",
    "ane_ffn_pack",
    "ane_ffn_stage_q4_inputs",
    "ane_ffn_stage_q4_intermediate",
    "ane_ffn_row_scale_q4_inputs",
    "ane_ffn_row_scale_q4_intermediate",
    "ane_ffn_down_gpu",
    "ane_ffn_join",
    crate::nn::Q4_WIDE_KERNEL,
];

/// The parameters of `ane_ffn_rotate`: the row width it rotates.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RotateParams {
    pub hidden: u32,
}

/// Bind and dispatch the activation rotation for `rows` tokens of `hidden`.
///
/// One threadgroup of `ROTATE_GROUP` threads per token rotates the token's
/// whole row and scales it against its own peak; the row's token scale lands
/// in `token_scale` as the scale times the ANE's unit. `hidden` must be whole
/// rotate groups, and the blocks one simdgroup rotates must fit the kernel's
/// own bound, which the builder checks before the lane is built.
#[allow(clippy::too_many_arguments)]
pub fn encode_rotate(
    encoder: &Encoder<'_>,
    input: &Buffer,
    sign: &Buffer,
    rotated: &Buffer,
    token_scale: &Buffer,
    hidden: usize,
    rows: usize,
) -> Result<(), GpuError> {
    encoder.bind(0, input);
    encoder.bind(1, sign);
    encoder.bind(2, rotated);
    encoder.bind(3, token_scale);
    encoder.set_bytes(
        4,
        &RotateParams {
            hidden: hidden as u32,
        }
        .to_bytes(),
    );
    // One threadgroup of 128 lanes per row: the kernel reads its simdgroups
    // off the threadgroup's own size, and its `peaks` table holds four
    // entries, so the threadgroup is four simdgroups exactly.
    encoder.dispatch_threadgroups("ane_ffn_rotate", rows, 1, ROTATE_THREADS)?;
    Ok(())
}

/// The parameters of `ane_ffn_pack`: the rotated rows' width, the channel the
/// surface segment starts at, and the surface's row stride in bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackParams {
    pub hidden: u32,
    pub channel: u32,
    pub stride: u32,
}

/// Bind and dispatch the packing of `rows` rotated rows into the surface
/// segment of `width` channels at `channel`.
#[allow(clippy::too_many_arguments)]
pub fn encode_pack(
    encoder: &Encoder<'_>,
    rotated: &Buffer,
    packed: &Buffer,
    hidden: usize,
    channel: usize,
    stride: usize,
    rows: usize,
    width: usize,
) -> Result<(), GpuError> {
    encoder.bind(0, rotated);
    encoder.bind(1, packed);
    encoder.set_bytes(
        2,
        &PackParams {
            hidden: hidden as u32,
            channel: channel as u32,
            stride: stride as u32,
        }
        .to_bytes(),
    );
    encoder.dispatch_threadgroups2d("ane_ffn_pack", rows / TILE, width / TILE, TILE, TILE_ROWS)?;
    Ok(())
}

/// The parameters of the staging and row-scale kernels.
///
/// `words_per_row` and `groups_per_row` are the packed weight's full row
/// widths: a staging segment reads a subrange of each row, and the kernel
/// strides whole rows.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StageParams {
    pub words_per_row: u32,
    pub groups_per_row: u32,
    pub row: u32,
    pub input: u32,
    pub width: u32,
    pub stride: u32,
    pub scale_stride: u32,
    pub rows: u32,
}

/// Which weight matrix a staging call stages, and so which rotation block its
/// inputs rotate in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rotation {
    /// Gate's and up's rows over the hidden inputs: blocks of 128.
    Inputs,
    /// Down's rows over the intermediate: blocks of 512.
    Intermediate,
}

impl Rotation {
    fn kernel(&self, scale: bool) -> &'static str {
        match (self, scale) {
            (Rotation::Inputs, false) => "ane_ffn_stage_q4_inputs",
            (Rotation::Inputs, true) => "ane_ffn_row_scale_q4_inputs",
            (Rotation::Intermediate, false) => "ane_ffn_stage_q4_intermediate",
            (Rotation::Intermediate, true) => "ane_ffn_row_scale_q4_intermediate",
        }
    }

    fn block(&self) -> usize {
        match self {
            Rotation::Inputs => INPUT_BLOCK,
            Rotation::Intermediate => INTERMEDIATE_BLOCK,
        }
    }
}

/// Bind and dispatch the staging of one weight segment: `rows` rows over
/// `width` inputs, read from `row` and `input` in the packed weight, written
/// at the surface segment's own stride.
///
/// The arguments are the kernel's own bindings in slot order; the lane's
/// staging call passes them once, from surfaces it already holds.
#[allow(clippy::too_many_arguments)]
pub fn encode_stage_q4(
    encoder: &Encoder<'_>,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    row_scale: &Buffer,
    output: &Buffer,
    scale_out: &Buffer,
    sign: &Buffer,
    params: &StageParams,
    rotation: Rotation,
) -> Result<(), GpuError> {
    encoder.bind(0, packed);
    encoder.bind(1, scales);
    encoder.bind(2, biases);
    encoder.bind(3, row_scale);
    encoder.bind(4, output);
    encoder.bind(5, scale_out);
    encoder.bind(6, sign);
    encoder.set_bytes(7, &params.to_bytes());
    let block = rotation.block();
    // One threadgroup per (weight-row group, rotation block): 128 lanes of
    // four simdgroups, four weight rows at a time.
    encoder.dispatch_threadgroups2d(
        rotation.kernel(false),
        params.rows as usize / STAGE_ROWS,
        params.width as usize / block,
        ROTATE_THREADS,
        1,
    )?;
    Ok(())
}

/// Bind and dispatch the row-scale computation of one weight segment.
#[allow(clippy::too_many_arguments)]
pub fn encode_row_scale_q4(
    encoder: &Encoder<'_>,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    row_scale: &Buffer,
    sign: &Buffer,
    params: &StageParams,
    rotation: Rotation,
) -> Result<(), GpuError> {
    encoder.bind(0, packed);
    encoder.bind(1, scales);
    encoder.bind(2, biases);
    encoder.bind(3, row_scale);
    encoder.bind(4, sign);
    encoder.set_bytes(5, &params.to_bytes());
    encoder.dispatch_threadgroups(
        rotation.kernel(true),
        params.rows as usize / STAGE_ROWS,
        1,
        INPUT_BLOCK,
    )?;
    Ok(())
}

/// The parameters of `ane_ffn_down_gpu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DownParams {
    pub tokens: u32,
    pub rows_out: u32,
    pub cols: u32,
    pub col_offset: u32,
    pub words_per_row: u32,
    pub groups_per_row: u32,
    pub x_stride: u32,
    pub out_stride: u32,
}

/// Bind and dispatch the GPU's own part of the down projection: `tokens`
/// rows over `cols` columns read from `col_offset`, one lane per (output,
/// token) folding in the shipped kernel's group order.
pub fn encode_down_gpu(
    encoder: &Encoder<'_>,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
    params: &DownParams,
) -> Result<(), GpuError> {
    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, out);
    encoder.set_bytes(5, &params.to_bytes());
    encoder.dispatch(
        "ane_ffn_down_gpu",
        params.rows_out as usize,
        params.tokens as usize,
        1,
    )?;
    Ok(())
}

/// The parameters of `ane_ffn_join`: the residual width, the partial's row
/// stride in elements, and the rows it carries.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JoinParams {
    pub hidden: u32,
    pub stride: u32,
    pub rows: u32,
}

/// Bind and dispatch the join of the ANE's partial down projection into the
/// GPU's own, whose buffer the join accumulates into.
#[allow(clippy::too_many_arguments)]
pub fn encode_join(
    encoder: &Encoder<'_>,
    output: &Buffer,
    partial: &Buffer,
    token_scale: &Buffer,
    status: &Buffer,
    hidden: usize,
    stride: usize,
    rows: usize,
) -> Result<(), GpuError> {
    encoder.bind(0, output);
    encoder.bind(1, partial);
    encoder.bind(2, token_scale);
    encoder.bind(3, status);
    encoder.set_bytes(
        4,
        &JoinParams {
            hidden: hidden as u32,
            stride: stride as u32,
            rows: rows as u32,
        }
        .to_bytes(),
    );
    encoder.dispatch_threadgroups2d("ane_ffn_join", rows / TILE, hidden / TILE, TILE, TILE_ROWS)?;
    Ok(())
}

impl RotateParams {
    fn to_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(4);
        bytes.extend_from_slice(&self.hidden.to_le_bytes());
        bytes
    }
}

impl PackParams {
    fn to_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(12);
        for value in [self.hidden, self.channel, self.stride] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

impl StageParams {
    fn to_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(32);
        for value in [
            self.words_per_row,
            self.groups_per_row,
            self.row,
            self.input,
            self.width,
            self.stride,
            self.scale_stride,
            self.rows,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

impl DownParams {
    fn to_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(32);
        for value in [
            self.tokens,
            self.rows_out,
            self.cols,
            self.col_offset,
            self.words_per_row,
            self.groups_per_row,
            self.x_stride,
            self.out_stride,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

impl JoinParams {
    fn to_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(12);
        for value in [self.hidden, self.stride, self.rows] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

const _: () = {
    // The parameter blocks travel as bytes, so their Rust layout never meets
    // the device's; the assert only keeps a future field from silently
    // widening a block past the wide argument slot.
    assert!(std::mem::size_of::<StageParams>() <= 64);
    assert!(std::mem::size_of::<DownParams>() <= 64);
    assert!(std::mem::size_of::<RotateParams>() <= 64);
    assert!(std::mem::size_of::<PackParams>() <= 64);
    assert!(std::mem::size_of::<JoinParams>() <= 64);
    assert!(MAX_THREADGROUP >= 1024);
};

/// The event signal and wait reach the compute encoder through selectors the
/// `nn` module messages directly; this module only re-exports the event type
/// so the lane's callers name one import.
pub type SharedEvent = ProtocolObject<dyn mtl::MTLSharedEvent>;

/// Why the lane refused or failed, as its own text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AneFfnError(pub String);

impl AneFfnError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl std::fmt::Display for AneFfnError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

impl std::error::Error for AneFfnError {}

/// The Neural Engine lane of a prefill block's dense feed-forward.
///
/// Per served block the model calls [`AneFfnExecutor::begin_block`]; per
/// served layer it calls [`AneFfnExecutor::encode_input`] (rotate, pack,
/// inline signal), then its own GPU FFN slice plus [`AneFfnExecutor::encode_stage`]
/// for layer `layer + 1`, then [`AneFfnExecutor::encode_join`] (inline wait,
/// join). After committing the single command buffer deferred, the model calls
/// [`AneFfnExecutor::enqueue`], waits for the command buffer, and calls
/// [`AneFfnExecutor::finish`].
pub trait AneFfnExecutor: Send + Sync {
    /// Whether a forward of `rows` rows takes the lane right now.
    fn splits(&self, rows: usize) -> bool;

    /// Whether `layer` has eligible `Q4G64` FFN weights compiled into this executor.
    ///
    /// Defaults to `true` for uniform-layer executors; overridden by per-layer
    /// executors when mixed-precision layers (`None`) run pure GPU within an
    /// active ANE prefill block.
    fn supports_layer(&self, _layer: usize) -> bool {
        true
    }

    /// The intermediate channels the GPU keeps: the leading rows of the
    /// gate's and up's weights, and the leading inputs of down's.
    fn gpu_channels(&self) -> usize;

    /// Reset the block's own state before its first served layer.
    fn begin_block(&self) -> Result<(), AneFfnError>;

    /// Encode one layer's input rotation and packing into the lane's surfaces,
    /// then raise the shared event inline on the current command buffer and
    /// record the evaluation to be enqueued once the command buffer commits.
    fn encode_input(
        &self,
        encoder: &Encoder,
        layer: usize,
        normed: &Buffer,
        rows: usize,
    ) -> Result<(), AneFfnError>;

    /// Encode the staging of layer `next`'s int8 weights into the set that
    /// layer's evaluation reads. A `next` past the model's layers encodes
    /// nothing.
    fn encode_stage(&self, encoder: &Encoder, next: usize) -> Result<(), AneFfnError>;

    /// Wait inline on the shared event for the current layer's ANE evaluation
    /// and encode the fp32 join into `output`.
    fn encode_join(
        &self,
        encoder: &Encoder,
        output: &Buffer,
        rows: usize,
    ) -> Result<(), AneFfnError>;

    /// Enqueue every evaluation recorded during this block, immediately after
    /// the command buffer has been committed deferred.
    fn enqueue(&self) -> Result<(), AneFfnError>;

    /// The block's command buffer has completed: judge the evaluations'
    /// reports and the join's status word.
    ///
    /// An error means the block's results are unusable and the lane has
    /// retired itself; the caller re-runs the block on the GPU alone.
    fn finish(&self) -> Result<(), AneFfnError>;

    /// Retire the lane for the life of the process, with a reason. The GPU
    /// runs every later block's feed-forward alone.
    fn retire(&self, reason: &str);

    /// Whether the lane has retired.
    fn retired(&self) -> bool;

    /// Why the lane retired, the first failure's reason.
    fn reason(&self) -> Option<String>;

    /// One line of the lane's state, for a log.
    fn describe(&self) -> String;
}

/// One projection's three weight tensors, as the lane's staging reads them.
///
/// The buffers are the model's own uploads, borrowed by reference count: no
/// weight is copied, and the lane cannot outlive the model whose weights it
/// stages.
#[derive(Clone)]
pub struct QuantizedTriple {
    pub packed: Buffer,
    pub scales: Buffer,
    pub biases: Buffer,
    /// The projection's outputs (its packed rows).
    pub out: usize,
    /// The projection's inputs (its packed row width).
    pub input: usize,
}

/// One layer's gate, up and down, as the lane builds itself from them.
#[derive(Clone)]
pub struct AneFfnLayerWeights {
    pub gate: QuantizedTriple,
    pub up: QuantizedTriple,
    pub down: QuantizedTriple,
}

/// The installed lane, if one is.
pub type SharedExecutor = Arc<dyn AneFfnExecutor>;

/// Host contract implemented by any transformer model that supports
/// startup-calibrated heterogeneous ANE + GPU FFN prefill.
pub trait AneFfnHost {
    /// Metal device owning the model's weights and command queue.
    fn device(&self) -> &Device;

    /// Optional model-level reason why ANE prefill cannot be enabled (e.g.
    /// incoherence-rotated weights). Returns `None` when eligible.
    fn ane_ineligible_reason(&self) -> Option<&'static str> {
        None
    }

    /// Activation precision configured on the host (used for Apple10 Roofline
    /// gating and calibration cache fingerprinting).
    fn activation_format(&self) -> ActivationFormat {
        ActivationFormat::Fp32
    }

    /// Dense FFN `(hidden_size, intermediate_size)` dimensions.
    fn ffn_dimensions(&self) -> (usize, usize);

    /// Total transformer decoder layer count.
    fn layer_count(&self) -> usize;

    /// Per-layer `Q4G64` dense FFN weight triples (`len() == self.layer_count()`).
    ///
    /// Layers quantized with non-`Q4G64` schemes or non-dense-FFN layers return
    /// `None` at their layer index.
    fn ane_ffn_layer_weights(&self) -> Vec<Option<AneFfnLayerWeights>>;

    /// Maximum rows per prefill block supported by the model's scratch buffers.
    fn prefill_block_rows_limit(&self) -> usize {
        DEFAULT_ANE_BLOCK_ROWS_LIMIT
    }

    /// Install a calibrated [`SharedExecutor`] onto the model.
    fn install_ane_ffn(&mut self, executor: SharedExecutor);
}

/// Post-join epilogue mode for dense FFN layers executed through [`AneFfnExecutor`].
pub enum AneFfnEpilogue<'a> {
    /// Pre-norm-only architecture: GPU columns already accumulated into
    /// `residual_x`; `encode_join` adds the ANE partial directly into `residual_x`.
    DirectResidualAccumulate,
    /// Sandwich-norm architecture: `ffn_out` MUST be disjoint from `residual_x`.
    /// Runs `encode_join(ffn_out)` FIRST, then
    /// `residual_x += rmsnorm(ffn_out, post_ffn_weight, post_ffn_eps)`.
    PostNormResidualAdd {
        ffn_out: &'a Buffer,
        post_ffn_weight: &'a Buffer,
        post_ffn_eps: f32,
    },
    /// Sandwich-norm interior layer fusion: runs `encode_join(ffn_out)` FIRST,
    /// then fused `residual_x += rmsnorm(ffn_out, post_ffn_weight, post_ffn_eps)`
    /// AND `next_norm_out = rmsnorm(residual_x, next_input_weight, next_input_eps)`.
    PostNormResidualAddPrenorm {
        ffn_out: &'a Buffer,
        post_ffn_weight: &'a Buffer,
        post_ffn_eps: f32,
        next_input_weight: &'a Buffer,
        next_input_eps: f32,
        next_norm_out: &'a Buffer,
    },
}

/// Enforce the sandwich-norm join invariant (`RMSNorm(y_gpu + y_ane) != RMSNorm(y_gpu) + RMSNorm(y_ane)`):
/// verify `ffn_out` does not overlap `residual_x`, join ANE + GPU partial FFN outputs into
/// `ffn_out`, and only then dispatch post-FFN RMSNorm + FP32 residual add (+ optional next pre-norm).
pub fn encode_ane_ffn_join_epilogue(
    lane: &dyn AneFfnExecutor,
    encoder: &Encoder<'_>,
    residual_x: &Buffer,
    hidden_size: usize,
    rows: usize,
    epilogue: AneFfnEpilogue<'_>,
) -> Result<(), AneFfnError> {
    match epilogue {
        AneFfnEpilogue::DirectResidualAccumulate => lane.encode_join(encoder, residual_x, rows),
        AneFfnEpilogue::PostNormResidualAdd {
            ffn_out,
            post_ffn_weight,
            post_ffn_eps,
        } => {
            if ffn_out.overlaps(residual_x) {
                return Err(AneFfnError::new(
                    "sandwich-norm ANE FFN requires ffn_out buffer disjoint from residual_x",
                ));
            }
            lane.encode_join(encoder, ffn_out, rows)?;
            crate::nn::norm_qk::encode_rmsnorm_post_add_f32(
                encoder,
                residual_x,
                ffn_out,
                post_ffn_weight,
                hidden_size,
                rows,
                post_ffn_eps,
            )
            .map_err(|e| AneFfnError::new(e.to_string()))
        }
        AneFfnEpilogue::PostNormResidualAddPrenorm {
            ffn_out,
            post_ffn_weight,
            post_ffn_eps,
            next_input_weight,
            next_input_eps,
            next_norm_out,
        } => {
            if ffn_out.overlaps(residual_x) || next_norm_out.overlaps(residual_x) {
                return Err(AneFfnError::new(
                    "sandwich-norm ANE FFN requires ffn_out and next_norm_out disjoint from residual_x",
                ));
            }
            lane.encode_join(encoder, ffn_out, rows)?;
            crate::nn::norm_qk::encode_rmsnorm_post_add_prenorm_f32(
                encoder,
                residual_x,
                ffn_out,
                post_ffn_weight,
                next_input_weight,
                next_norm_out,
                hidden_size,
                rows,
                post_ffn_eps,
                next_input_eps,
            )
            .map_err(|e| AneFfnError::new(e.to_string()))
        }
    }
}

/// Pure live-head geometry predicate proving whether an SWA ring cache of
/// `ring_capacity` slots (`ring_capacity >= sliding_window`) has enough slack
/// to write `[before_pos .. before_pos + rows)` at the current sequence head
/// without overwriting the preceding `sliding_window` history slots needed to
/// immediately re-run a failed ANE block on GPU.
///
/// Precondition: `before_pos` is the live sequence head (no tokens beyond
/// `before_pos + rows` have been appended before the retry runs).
#[inline]
pub const fn swa_ring_supports_zero_copy_retry(
    sliding_window: usize,
    ring_capacity: usize,
    before_pos: usize,
    rows: usize,
) -> bool {
    if rows == 0 {
        return true;
    }
    if ring_capacity < sliding_window {
        return false;
    }
    if before_pos == 0 {
        return rows <= ring_capacity;
    }
    match sliding_window.checked_add(rows) {
        Some(required) => required <= ring_capacity,
        None => false,
    }
}

/// Execute one heterogeneous ANE prefill block with deterministic single-retry
/// fallback onto pure GPU if any ANE encode/evaluation/non-finite check fails
/// mid-block.
///
/// If `rollback_state()` itself returns `Err(err)`, the ANE executor remains
/// retired, the pure-GPU retry is skipped to avoid running against inconsistent
/// state, and `Err(err)` is propagated directly to the caller.
pub fn run_ane_block_retryable<T, E>(
    executor: &SharedExecutor,
    try_ane: impl FnOnce(&SharedExecutor) -> Result<T, AneFfnError>,
    rollback_state: impl FnOnce() -> Result<(), E>,
    run_pure_gpu: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    match try_ane(executor) {
        Ok(output) => Ok(output),
        Err(ane_err) => {
            executor.retire(&ane_err.to_string());
            rollback_state()?;
            run_pure_gpu()
        }
    }
}
