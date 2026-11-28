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

use mtl::prelude::ProtocolObject;

use crate::nn::{Buffer, Encoder, GpuError, MAX_THREADGROUP};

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
