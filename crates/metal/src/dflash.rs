//! The drafter device surface: the FP8 blockwise projection, the bfloat16
//! projection, and the two stages of the draft convolution.
//!
//! This module is geometry and binding. It computes the shape a checkpoint
//! implies, refuses the shapes that cannot be dispatched, binds the buffers,
//! and carries the CPU contract for each kernel so a test can check the device
//! against something readable without a GPU.
//!
//! It does not read a checkpoint and it holds no device resource. The checkpoint
//! contract lives in the model crates, which translate their own configuration
//! into the shapes below; keeping the translation there is what lets this crate
//! stay free of a dependency on any one checkpoint.
//!
//! # Every refusal names the number
//!
//! Nothing here fails silently and nothing guesses. A shape that cannot be tiled
//! is refused with the dimension, the divisor and both values, so a caller can
//! tell a bad checkpoint from a bad call without reading this file. A buffer
//! that is too small for the shape it is passed to is refused with the bytes the
//! shape needs and the bytes the buffer has.
//!
//! # What is *not* claimed
//!
//! The arithmetic here is a contract, not a result. Nothing in this file has
//! been run on a device: the checks are shapes, byte counts and CPU loops. The
//! numbers that need a real GPU — whether these kernels agree with the
//! reference, and whether either path is faster — belong to the acceptance task
//! and are recorded as open there.

use crate::nn::{Buffer, Encoder, GpuError};

/// The tap count of the draft convolution, from the checkpoint's `conv_kernel_size`.
pub const CONV_TAPS: usize = 2;

/// The stage count of the draft convolution, from the base kernel's leading axis.
pub const CONV_STAGES: usize = 2;

/// The channel group a dynamic convolution weight is shared across, from the
/// checkpoint's `conv_group_size`.
pub const CONV_GROUP_SIZE: usize = 16;

/// The kernel that reads an FP8 E4M3 weight with a float32 block scale grid.
pub const FP8_KERNEL: &str = "f8e4m3_block_matmul";

/// The kernel that reads a bfloat16 weight.
pub const BF16_KERNEL: &str = "bf16_matmul";

/// `BM = 16` BF16-weight x FP32-activation `simdgroup_matrix` matmul (`rows = 9..=16`
/// reads every BF16 weight matrix strictly once from DRAM instead of twice).
pub const BF16_MMA_M16_KERNEL: &str = "bf16_matmul_mma_m16";

/// The kernel for the convolution stage that does not add the residual.
pub const CONV_STAGE_KERNEL: &str = "dflash_conv_stage";

/// The kernel for the convolution stage that adds the residual back.
pub const CONV_RESIDUAL_KERNEL: &str = "dflash_conv_stage_residual";

/// The kernel that rotates the draft's query and key rows in place.
pub const DRAFT_ROPE_KERNEL: &str = "dflash_draft_rope";

/// The kernel that splits a fused `q, k, v` row and normalizes each head.
pub const DRAFT_SPLIT_QKV_KERNEL: &str = "dflash_draft_split_qkv";

/// The drafter's whole-row RMS norm, which reads a bfloat16 weight.
pub const DRAFT_NORM_KERNEL: &str = "dflash_draft_norm";

/// The kernel that runs the drafter's non-causal block attention.
pub const DRAFT_ATTENTION_KERNEL: &str = "dflash_draft_attention";

/// Metal 4 TensorOps Split-KV non-causal block attention over BF16 context rings
/// (`rows <= 32, repeat == 4, head_dim == 128`).
pub const DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL: &str =
    "dflash_draft_attention_bf16_tensor_gqa4_split_hd128";

/// Split-KV reduction for [`DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL`].
pub const DRAFT_ATTENTION_SPLIT_REDUCE_HD128_KERNEL: &str =
    "dflash_draft_attention_split_reduce_hd128";

/// The kernel that writes a block's key and value rows into their ring slots.
pub const DRAFT_RING_WRITE_KERNEL: &str = "dflash_draft_ring_write";

/// The kernel that lays one captured target layer into the drafter's capture row.
pub const CAPTURE_GATHER_KERNEL: &str = "dflash_capture_gather";

/// Speculative `draft_ahead` per-lane GPU trajectory walk + RoPE/token prep (`S6`).
pub const DRAFT_AHEAD_PREPARE_KERNEL: &str = "dflash_draft_ahead_prepare";

/// Speculative `draft_ahead` indirect capture gather using GPU-computed `accepted_capture_rows`.
pub const CAPTURE_GATHER_INDIRECT_KERNEL: &str = "dflash_capture_gather_indirect";

/// Speculative `draft_ahead` indirect multi-lane BF16 KV ring commit (`d >= kept_count` no-op).
pub const CONTEXT_KV_RING_AHEAD_KERNEL: &str = "dflash_draft_context_kv_ring_ahead";

/// Maximum concurrent lanes supported in one `draft_ahead` tail submission.
pub const DRAFT_AHEAD_MAX_LANES: usize = 8;

/// Maximum verify tree width per lane supported by `dflash_draft_ahead_prepare`.
pub const DRAFT_AHEAD_MAX_WIDTH: usize = 16;

/// Maximum EOS token IDs checked directly on GPU by `dflash_draft_ahead_prepare`.
pub const DRAFT_AHEAD_MAX_EOS_IDS: usize = 8;

/// Byte size of one `DraftAheadLaneMeta` record in the shared GPU metadata buffer.
pub const DRAFT_AHEAD_LANE_META_BYTES: usize = 128;

/// 16-byte-aligned byte offset of `uint2(kheads, context_rows)` inside `DraftAheadLaneMeta`.
pub const DRAFT_AHEAD_META_ATTN_SHAPE_OFFSET: usize = 16;

/// The kernel every RMS norm computes with, from the pinned ABI.
///
/// It is a constant rather than a per-checkpoint field because the reference
/// states one epsilon for the drafter's own norms and compares it exactly; a
/// checkpoint that declared a different one would be run at the wrong value
/// rather than refused, so it is not read from the configuration.
pub const RMS_EPSILON: f32 = 1e-6;

/// The gated activation, shared with the text model.
pub const SWIGLU_KERNEL: &str = "swiglu_mul";

/// The elementwise sum, shared with the text model.
pub const ADD_KERNEL: &str = "add";

/// The largest block edge the FP8 projection will tile with.
///
/// A block edge of zero would divide by zero and one would make the scale grid
/// as large as the weight. Everything above this is legal, so this is a sanity
/// bound and not a shape restriction.
const MAX_BLOCK_EDGE: usize = 512;

/// A shape the drafter kernels cannot tile or dispatch.
///
/// It wraps [`GpuError`] because an encode can fail on the device after the shape
/// has been checked, so it carries `Debug` rather than the equality the
/// shape-only refusals would otherwise want.
#[derive(Debug)]
pub enum DflashError {
    /// A dimension was zero, so the kernel would have nothing to dispatch.
    Zero {
        /// Which dimension was zero.
        field: &'static str,
    },
    /// A dimension must divide evenly by the block it is tiled against.
    NotDivisible {
        /// What the check was for.
        name: &'static str,
        /// The value that has to divide.
        value: usize,
        /// The divisor it has to divide by.
        divisor: usize,
    },
    /// A block edge outside the sanity bounds.
    BlockEdge {
        /// The block edge that was refused.
        edge: usize,
    },
    /// A buffer is too small for the shape it was passed to.
    BufferTooSmall {
        /// The argument the buffer is bound to.
        argument: &'static str,
        /// The bytes the shape needs.
        needed: usize,
        /// The bytes the buffer has.
        available: usize,
    },
    /// The stage a convolution was asked for is not one this module has a kernel for.
    UnknownStage {
        /// The stage index that was asked for.
        stage: usize,
    },
    /// A head count or head dimension the compiled kernels are not built for.
    ///
    /// The draft attention kernels are compiled for one split, so a shape with
    /// another one is refused by name rather than dispatched with a grid sized
    /// for a different row.
    UnsupportedHeads {
        /// Which count was refused.
        name: &'static str,
        /// The value the caller supplied.
        found: usize,
        /// The value the kernels are compiled for.
        wanted: usize,
    },
    /// More candidates were asked for than the scan's threadgroup list holds.
    TooManyCandidates {
        /// The count that was asked for.
        candidates: usize,
        /// The list's capacity.
        maximum: usize,
    },
    /// The live context is longer than the ring it lives in.
    ContextRowsAboveWindow {
        /// The live context rows the caller supplied.
        context_rows: usize,
        /// The ring's slot count.
        window: usize,
    },
    /// A capture layer does not land inside the capture row it is copied into.
    ///
    /// The offset has to be a whole number of hidden widths and has to leave one
    /// width before the row ends, because a layer is copied as a contiguous
    /// `[rows, hidden]` block and a half-placed one would run into its neighbour.
    CaptureOffset {
        /// Where the caller asked for this layer to start.
        column_offset: usize,
        /// The hidden width of one layer.
        hidden: usize,
        /// The whole capture row's stride.
        stride: usize,
    },
    /// A shape's byte length does not fit a `usize`.
    ///
    /// The dimensions are already validated against the checkpoint and the
    /// kernels' own bounds, so this is the last line rather than the first: it
    /// exists so a multiplication that would wrap says so instead of dispatching
    /// a grid over a negative range.
    ShapeOverflow {
        /// What was being measured.
        name: &'static str,
    },
    /// A device call failed while the shape was fine.
    Gpu(GpuError),
}

impl std::fmt::Display for DflashError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Zero { field } => {
                write!(f, "{field} must be greater than zero, got zero")
            }
            Self::NotDivisible {
                name,
                value,
                divisor,
            } => write!(f, "{name}: {value} is not a multiple of {divisor}"),
            Self::BlockEdge { edge } => {
                write!(f, "block edge {edge} is outside 1..={MAX_BLOCK_EDGE}")
            }
            Self::BufferTooSmall {
                argument,
                needed,
                available,
            } => write!(
                f,
                "{argument} needs {needed} bytes for this shape, buffer holds {available}"
            ),
            Self::UnknownStage { stage } => {
                write!(f, "convolution stage {stage} has no kernel")
            }
            Self::UnsupportedHeads {
                name,
                found,
                wanted,
            } => write!(
                f,
                "draft attention {name} is {found}; the kernels are compiled for {wanted}"
            ),
            Self::TooManyCandidates {
                candidates,
                maximum,
            } => write!(
                f,
                "the selector would keep {candidates} candidates; its threadgroup list holds {maximum}"
            ),
            Self::ContextRowsAboveWindow {
                context_rows,
                window,
            } => write!(
                f,
                "draft attention has {context_rows} live context rows in a ring of {window}"
            ),
            Self::CaptureOffset {
                column_offset,
                hidden,
                stride,
            } => write!(
                f,
                "a capture layer at column {column_offset} does not fit one width \
                 {hidden} inside a capture row of {stride}"
            ),
            Self::ShapeOverflow { name } => {
                write!(f, "the {name} byte length does not fit a usize")
            }
            Self::Gpu(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for DflashError {}

impl From<GpuError> for DflashError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error)
    }
}

/// Round `value` up to the next multiple of `divisor`, which the callers below
/// have already checked is non-zero.
fn ceil_div(value: usize, divisor: usize) -> usize {
    value.div_ceil(divisor)
}

fn require_nonzero(field: &'static str, value: usize) -> Result<(), DflashError> {
    if value == 0 {
        return Err(DflashError::Zero { field });
    }
    Ok(())
}

fn require_multiple(name: &'static str, value: usize, divisor: usize) -> Result<(), DflashError> {
    if divisor == 0 || !value.is_multiple_of(divisor) {
        return Err(DflashError::NotDivisible {
            name,
            value,
            divisor,
        });
    }
    Ok(())
}

fn require_fits(argument: &'static str, needed: usize, buffer: &Buffer) -> Result<(), DflashError> {
    let available = buffer.len();
    if available < needed {
        return Err(DflashError::BufferTooSmall {
            argument,
            needed,
            available,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The FP8 blockwise projection
// ---------------------------------------------------------------------------

/// The shape of an FP8 E4M3 weight with a float32 block scale grid.
///
/// `block_rows` and `block_cols` are the checkpoint's own `weight_block_size`,
/// passed in rather than divided out: the grid is `ceil(dim / block)` per
/// dimension, so a dimension that is not a whole number of blocks has a trailing
/// tile that a division would get wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp8Shape {
    /// Rows of activations, `[rows, in_features]`.
    pub rows: usize,
    /// The shared input width.
    pub in_features: usize,
    /// Output features, `[out_features, in_features]` of packed bytes.
    pub out_features: usize,
    /// The block edge along the output dimension.
    pub block_rows: usize,
    /// The block edge along the input dimension.
    pub block_cols: usize,
}

impl Fp8Shape {
    /// Check the shape and return the scale grid it implies.
    ///
    /// The grid is `ceil(out / block_rows)` by `ceil(in / block_cols)`. Nothing
    /// has to divide evenly: a trailing tile is legal and the kernel trims it to
    /// the real dimension, the same way the reference trims its expanded scale
    /// back to the weight's shape.
    pub fn new(
        rows: usize,
        in_features: usize,
        out_features: usize,
        block_rows: usize,
        block_cols: usize,
    ) -> Result<Self, DflashError> {
        require_nonzero("rows", rows)?;
        require_nonzero("in_features", in_features)?;
        require_nonzero("out_features", out_features)?;
        for edge in [block_rows, block_cols] {
            if edge == 0 || edge > MAX_BLOCK_EDGE {
                return Err(DflashError::BlockEdge { edge });
            }
        }
        Ok(Self {
            rows,
            in_features,
            out_features,
            block_rows,
            block_cols,
        })
    }

    /// The number of scale rows the grid holds.
    pub fn scale_rows(&self) -> usize {
        ceil_div(self.out_features, self.block_rows)
    }

    /// The number of scale columns the grid holds.
    pub fn scale_cols(&self) -> usize {
        ceil_div(self.in_features, self.block_cols)
    }

    /// Bytes the packed weight buffer has to hold: one byte per element.
    pub fn weight_bytes(&self) -> usize {
        self.out_features * self.in_features
    }

    /// Bytes the scale grid buffer has to hold, as float32.
    pub fn scale_bytes(&self) -> usize {
        self.scale_rows() * self.scale_cols() * 4
    }

    /// Bytes the activation buffer has to hold, as float32.
    pub fn input_bytes(&self) -> usize {
        self.rows * self.in_features * 4
    }

    /// Bytes the output buffer has to hold, as float32.
    pub fn output_bytes(&self) -> usize {
        self.rows * self.out_features * 4
    }

    /// The `(dims, grid)` argument pair the kernel takes.
    ///
    /// Exposed so a test can assert the grid the kernel receives is the grid
    /// this shape derived, rather than only that a dispatch succeeded.
    pub fn kernel_config(&self) -> ([u32; 4], [u32; 4]) {
        self.kernel_config_strided(self.out_features)
    }

    /// `(dims, grid)` with an explicit destination row stride (`>= out_features`).
    pub fn kernel_config_strided(&self, out_stride: usize) -> ([u32; 4], [u32; 4]) {
        let dims = [
            self.rows as u32,
            self.out_features as u32,
            self.in_features as u32,
            self.scale_rows() as u32,
        ];
        let grid = [
            self.scale_cols() as u32,
            self.block_rows as u32,
            self.block_cols as u32,
            out_stride as u32,
        ];
        (dims, grid)
    }
}

/// Decode one E4M3FN byte to f32.
///
/// E4M3FN is one sign bit, a four-bit exponent biased by seven and three
/// mantissa bits, with no infinities and one reserved NaN code. Every finite
/// code widens exactly: a subnormal is a multiple of 1/8 scaled by 2^-6, a
/// normal is `1 + m/8` scaled by a power of two, and scaling by a power of two
/// only moves the exponent, so neither product rounds.
///
/// The kernel computes the same thing; this is the copy a test compares against.
pub fn decode_e4m3(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let exponent = usize::from(byte >> 3) & 0x0F;
    let mantissa = f32::from(byte & 0x07);

    if exponent == 0 && mantissa == 0.0 {
        return 0.0 * sign;
    }
    if exponent == 15 && mantissa == 7.0 {
        return f32::NAN;
    }

    if exponent == 0 {
        sign * (mantissa / 8.0) * 2f32.powi(-6)
    } else {
        sign * (1.0 + mantissa / 8.0) * 2f32.powi(exponent as i32 - 7)
    }
}

/// One output element of the FP8 blockwise projection, on the CPU.
///
/// The reconstruction is a single multiply by the stored scale: the scale is
/// stored under a name ending in `_inv` but the value is already the reciprocal
/// the multiply needs, and taking a second one would produce finite wrong
/// numbers rather than an obvious failure. The accumulation runs in the same
/// order as the kernel so the two agree closely, not exactly.
pub fn fp8_block_dot(
    x: &[f32],
    weight: &[u8],
    scales: &[f32],
    shape: &Fp8Shape,
    row: usize,
    output: usize,
) -> f32 {
    let scale_cols = shape.scale_cols();
    let mut total = 0.0f32;
    for tile in 0..shape.scale_cols() {
        let block_row = output / shape.block_rows;
        let block_col = tile;
        let scale = scales[block_row * scale_cols + block_col];
        let begin = tile * shape.block_cols;
        let end = (begin + shape.block_cols).min(shape.in_features);
        for j in begin..end {
            let value = decode_e4m3(weight[output * shape.in_features + j]);
            total += x[row * shape.in_features + j] * (value * scale);
        }
    }
    total
}

/// Threadgroup geometry for `f8e4m3_block_matmul` and `bf16_matmul`.
const DFLASH_MATMUL_SIMDGROUPS: usize = 4;
const DFLASH_MATMUL_LANES: usize = DFLASH_MATMUL_SIMDGROUPS * 32;
const DFLASH_MATMUL_ROW_TILE: usize = 8;
/// Multi-row (`rows >= 4`) FP32 `simdgroup_matrix` fast path (`32` cols/TG, `8` simdgroups).
const DFLASH_MMA_MIN_ROWS: usize = 4;
const DFLASH_MMA_COLS_PER_TG: usize = 32;
const DFLASH_MMA_LANES: usize = 8 * 32;
/// `BM = 16` BF16 MMA tile (`16` rows x `16` cols, `SK = 4` = `128` threads/TG, `4 KiB` SRAM).
const DFLASH_BF16_M16_ROW_TILE: usize = 16;
const DFLASH_BF16_M16_COLS_PER_TG: usize = 16;
const DFLASH_BF16_M16_LANES: usize = 4 * 32;
/// `bf16_matmul_bfloat_mma` uses `SK = 4` (`128` threads/TG).
const DFLASH_BF16_BFLOAT_MMA_LANES: usize = 4 * 32;

/// Bind and dispatch the FP8 blockwise projection.
///
/// The buffers are checked against the shape before anything is bound, so a
/// caller's mismatched scratch is refused by name rather than read past.
/// `out_offset` is the element offset inside `out` the rows start at.
#[allow(clippy::too_many_arguments)]
pub fn encode_fp8_block_matmul(
    encoder: &Encoder<'_>,
    shape: Fp8Shape,
    x: &Buffer,
    weight: &Buffer,
    scales: &Buffer,
    out: &Buffer,
    out_offset: usize,
) -> Result<(), DflashError> {
    encode_fp8_block_matmul_strided(
        encoder,
        shape,
        x,
        weight,
        scales,
        out,
        out_offset,
        shape.out_features,
    )
}

/// Bind and dispatch the FP8 blockwise projection with an explicit output row
/// stride (`>= out_offset + out_features` when writing into a fused row).
#[allow(clippy::too_many_arguments)]
pub fn encode_fp8_block_matmul_strided(
    encoder: &Encoder<'_>,
    shape: Fp8Shape,
    x: &Buffer,
    weight: &Buffer,
    scales: &Buffer,
    out: &Buffer,
    out_offset: usize,
    out_stride: usize,
) -> Result<(), DflashError> {
    require_fits("x", shape.input_bytes(), x)?;
    require_fits("weight", shape.weight_bytes(), weight)?;
    require_fits("scales", shape.scale_bytes(), scales)?;
    let stride = out_stride.max(shape.out_features);
    let out_needed = shape
        .rows
        .saturating_sub(1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(out_offset))
        .and_then(|v| v.checked_add(shape.out_features))
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow { name: "fp8 out" })?;
    require_fits("out", out_needed, out)?;

    let (dims, grid) = shape.kernel_config_strided(stride);
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, scales);
    encoder.bind_at(3, out, out_offset * 4);
    encoder.set_u32x4(4, dims);
    encoder.set_u32x4(5, grid);
    let use_mma = shape.rows >= DFLASH_MMA_MIN_ROWS
        && shape.out_features >= DFLASH_MMA_COLS_PER_TG
        && shape.in_features.is_multiple_of(32)
        && shape.block_cols.is_multiple_of(32);
    let (groups_x, threads) = if use_mma {
        (
            ceil_div(shape.out_features, DFLASH_MMA_COLS_PER_TG),
            DFLASH_MMA_LANES,
        )
    } else {
        (
            ceil_div(shape.out_features, DFLASH_MATMUL_SIMDGROUPS),
            DFLASH_MATMUL_LANES,
        )
    };
    encoder.dispatch_threadgroups(
        FP8_KERNEL,
        groups_x,
        ceil_div(shape.rows, DFLASH_MATMUL_ROW_TILE),
        threads,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The bfloat16 projection
// ---------------------------------------------------------------------------

/// The shape of a bfloat16 weight, `[out_features, in_features]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16Shape {
    /// Rows of activations, `[rows, in_features]`.
    pub rows: usize,
    /// The shared input width.
    pub in_features: usize,
    /// Output features.
    pub out_features: usize,
}

impl Bf16Shape {
    /// Check the shape.
    pub fn new(rows: usize, in_features: usize, out_features: usize) -> Result<Self, DflashError> {
        require_nonzero("rows", rows)?;
        require_nonzero("in_features", in_features)?;
        require_nonzero("out_features", out_features)?;
        Ok(Self {
            rows,
            in_features,
            out_features,
        })
    }

    /// Bytes the weight buffer has to hold, as bfloat16.
    pub fn weight_bytes(&self) -> usize {
        self.out_features * self.in_features * 2
    }

    /// Bytes the activation buffer has to hold, as float32.
    pub fn input_bytes(&self) -> usize {
        self.rows * self.in_features * 4
    }

    /// Bytes the output buffer has to hold, as float32.
    pub fn output_bytes(&self) -> usize {
        self.rows * self.out_features * 4
    }

    /// The `dims` argument the kernel takes.
    pub fn kernel_config(&self) -> [u32; 3] {
        [
            self.rows as u32,
            self.out_features as u32,
            self.in_features as u32,
        ]
    }

    /// Four-word `dims` argument carrying an explicit destination row stride.
    pub fn kernel_config_strided(&self, out_stride: usize) -> [u32; 4] {
        [
            self.rows as u32,
            self.out_features as u32,
            self.in_features as u32,
            out_stride as u32,
        ]
    }
}

/// Widen one bfloat16 bit pattern to f32.
///
/// bfloat16 is the top sixteen bits of an f32, so the widening is a shift.
pub fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// One output element of the bfloat16 projection, on the CPU.
pub fn bf16_dot(x: &[f32], weight: &[u16], shape: &Bf16Shape, row: usize, output: usize) -> f32 {
    let mut total = 0.0f32;
    for j in 0..shape.in_features {
        let value = bf16_value(weight[output * shape.in_features + j]);
        total += x[row * shape.in_features + j] * value;
    }
    total
}

/// Bind and dispatch the bfloat16 projection.
pub fn encode_bf16_matmul(
    encoder: &Encoder<'_>,
    shape: Bf16Shape,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
    out_offset: usize,
) -> Result<(), DflashError> {
    encode_bf16_matmul_strided(
        encoder,
        shape,
        x,
        weight,
        out,
        out_offset,
        shape.out_features,
    )
}

/// Bind and dispatch the `BM = 16` BF16 MMA projection (`bf16_matmul_mma_m16`)
/// with an explicit output row stride (`>= out_offset + out_features`).
///
/// Requires `in_features % 32 == 0` and reads every BF16 weight matrix strictly
/// once for `rows <= 16` (`groups_y = 1`).
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_matmul_mma_m16_strided(
    encoder: &Encoder<'_>,
    shape: Bf16Shape,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
    out_offset: usize,
    out_stride: usize,
) -> Result<(), DflashError> {
    require_multiple("bf16 m16 in_features", shape.in_features, 32)?;
    require_fits("x", shape.input_bytes(), x)?;
    require_fits("weight", shape.weight_bytes(), weight)?;
    let stride = out_stride.max(shape.out_features);
    let out_needed = shape
        .rows
        .saturating_sub(1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(out_offset))
        .and_then(|v| v.checked_add(shape.out_features))
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow { name: "bf16 out" })?;
    require_fits("out", out_needed, out)?;

    let config = shape.kernel_config_strided(stride);
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind_at(2, out, out_offset * 4);
    encoder.set_u32x4(3, config);
    encoder.dispatch_threadgroups(
        BF16_MMA_M16_KERNEL,
        ceil_div(shape.out_features, DFLASH_BF16_M16_COLS_PER_TG),
        ceil_div(shape.rows, DFLASH_BF16_M16_ROW_TILE),
        DFLASH_BF16_M16_LANES,
    )?;
    Ok(())
}

/// Bind and dispatch the bfloat16 projection with an explicit output row
/// stride (`>= out_offset + out_features` when writing into a fused row).
pub fn encode_bf16_matmul_strided(
    encoder: &Encoder<'_>,
    shape: Bf16Shape,
    x: &Buffer,
    weight: &Buffer,
    out: &Buffer,
    out_offset: usize,
    out_stride: usize,
) -> Result<(), DflashError> {
    require_fits("x", shape.input_bytes(), x)?;
    require_fits("weight", shape.weight_bytes(), weight)?;
    let stride = out_stride.max(shape.out_features);
    let out_needed = shape
        .rows
        .saturating_sub(1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(out_offset))
        .and_then(|v| v.checked_add(shape.out_features))
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow { name: "bf16 out" })?;
    require_fits("out", out_needed, out)?;

    // For `rows >= 9` (e.g. `c = 2`, `rows = 9..=16`), route to `bf16_matmul_mma_m16`
    // (`BM = 16`, `groups_y = 1`) so every BF16 weight matrix is read strictly ONCE
    // from DRAM instead of twice under `DFLASH_MATMUL_ROW_TILE = 8`.
    let use_m16 = shape.rows > DFLASH_MATMUL_ROW_TILE
        && shape.out_features >= DFLASH_BF16_M16_COLS_PER_TG
        && shape.in_features.is_multiple_of(32)
        && encoder
            .device()
            .max_threads_per_threadgroup(BF16_MMA_M16_KERNEL)
            .is_some_and(|m| m >= DFLASH_BF16_M16_LANES);
    if use_m16 {
        return encode_bf16_matmul_mma_m16_strided(
            encoder, shape, x, weight, out, out_offset, stride,
        );
    }

    let config = shape.kernel_config_strided(stride);
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind_at(2, out, out_offset * 4);
    encoder.set_u32x4(3, config);
    let use_mma = shape.rows >= DFLASH_MMA_MIN_ROWS
        && shape.out_features >= DFLASH_MMA_COLS_PER_TG
        && shape.in_features.is_multiple_of(32);
    if use_mma && encoder.device().supports_bf16_bfloat_mma() {
        encoder.dispatch_threadgroups(
            crate::nn::BF16_BFLOAT_MMA_KERNEL,
            ceil_div(shape.out_features, 16),
            ceil_div(shape.rows, DFLASH_MATMUL_ROW_TILE),
            DFLASH_BF16_BFLOAT_MMA_LANES,
        )?;
        return Ok(());
    }
    let (groups_x, threads) = if use_mma {
        (
            ceil_div(shape.out_features, DFLASH_MMA_COLS_PER_TG),
            DFLASH_MMA_LANES,
        )
    } else {
        (
            ceil_div(shape.out_features, DFLASH_MATMUL_SIMDGROUPS),
            DFLASH_MATMUL_LANES,
        )
    };
    encoder.dispatch_threadgroups(
        BF16_KERNEL,
        groups_x,
        ceil_div(shape.rows, DFLASH_MATMUL_ROW_TILE),
        threads,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The candidate selector
// ---------------------------------------------------------------------------

/// One pair score on the CPU, matching what `dflash_select_edges` computes.
///
/// The edge score is a dot product of three vectors: the predecessor's codebook
/// row, the position's hidden row, and the candidate's codebook row. Both
/// codebooks are bfloat16, so both are bit-extended here exactly as the kernel
/// does.
///
/// This exists because the wrong conversion is silent. Widening a BF16 bit
/// pattern to an integer rather than a float turns `0x3f80` from 1.0 into
/// 16256.0, which is finite, so a device run shows plausible numbers and a
/// wrong answer rather than a crash.
pub fn select_edge(
    predecessor_codebook: &[u16],
    successor_codebook: &[u16],
    rank: usize,
    predecessor: usize,
    candidate: usize,
    hidden: &[f32],
) -> f32 {
    let predecessor_row = &predecessor_codebook[predecessor * rank..(predecessor + 1) * rank];
    let successor_row = &successor_codebook[candidate * rank..(candidate + 1) * rank];
    let mut score = 0.0f32;
    for dim in 0..rank {
        score += bf16_value(predecessor_row[dim]) * hidden[dim] * bf16_value(successor_row[dim]);
    }
    score
}

// ---------------------------------------------------------------------------
// The draft convolution
// ---------------------------------------------------------------------------

/// The shape of one stage of the draft convolution.
///
/// The two stages are not chained. Each convolves a different tensor, and only
/// the second adds a residual, so `stage` is part of the shape rather than a
/// runtime flag: stage 0 reads the sublayer's normalized input and adds nothing,
/// stage 1 reads the sublayer's projection and adds the sublayer's input back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvShape {
    /// Rows in the block.
    pub rows: usize,
    /// The channel count.
    pub hidden: usize,
    /// Which stage's slice of the base weight and dynamic weight to use.
    pub stage: usize,
    /// The tap count, the checkpoint's `conv_kernel_size`.
    pub taps: usize,
    /// The stage count, the base kernel's leading axis.
    pub stages: usize,
    /// The channel group a dynamic weight is shared across, the checkpoint's
    /// `conv_group_size`.
    pub group_size: usize,
}

impl ConvShape {
    /// Check the shape and return it.
    ///
    /// The hidden dimension has to divide into whole groups, because a dynamic
    /// weight is shared across `group_size` channels and a channel with no
    /// complete group has no weight to read. A stage outside the base kernel's
    /// leading axis is refused too: it would index past the weight.
    pub fn new(
        rows: usize,
        hidden: usize,
        stage: usize,
        taps: usize,
        stages: usize,
        group_size: usize,
    ) -> Result<Self, DflashError> {
        require_nonzero("rows", rows)?;
        require_nonzero("hidden", hidden)?;
        require_nonzero("taps", taps)?;
        require_nonzero("stages", stages)?;
        require_nonzero("group_size", group_size)?;
        require_multiple("hidden and conv_group_size", hidden, group_size)?;
        if stage >= stages {
            return Err(DflashError::UnknownStage { stage });
        }
        Ok(Self {
            rows,
            hidden,
            stage,
            taps,
            stages,
            group_size,
        })
    }

    /// The stage count the checkpoint's own constants describe.
    pub fn checkpoint(rows: usize, hidden: usize, stage: usize) -> Result<Self, DflashError> {
        Self::new(rows, hidden, stage, CONV_TAPS, CONV_STAGES, CONV_GROUP_SIZE)
    }

    /// The channel groups the dynamic weight is shared across.
    pub fn groups(&self) -> usize {
        self.hidden / self.group_size
    }

    /// The width of one block row of the projected dynamic weight,
    /// `stages * taps * groups`.
    pub fn dynamic_width(&self) -> usize {
        self.stages * self.taps * self.groups()
    }

    /// Where this stage's slice of a row's dynamic weight starts.
    pub fn dynamic_slice(&self) -> usize {
        self.stage * self.taps * self.groups()
    }

    /// Bytes one `[rows, hidden]` float32 buffer holds.
    pub fn hidden_bytes(&self) -> usize {
        self.rows * self.hidden * 4
    }

    /// Bytes the `[stages, taps, hidden]` bfloat16 base kernel holds.
    pub fn base_bytes(&self) -> usize {
        self.stages * self.taps * self.hidden * 2
    }

    /// Bytes the projected dynamic weight holds, as float32.
    pub fn dynamic_bytes(&self) -> usize {
        self.rows * self.dynamic_width() * 4
    }

    /// The `(shape, grouping)` argument pair both convolution kernels take.
    pub fn kernel_config(&self) -> ([u32; 4], [u32; 3]) {
        let shape = [
            self.rows as u32,
            self.hidden as u32,
            self.stage as u32,
            self.taps as u32,
        ];
        let grouping = [
            self.groups() as u32,
            self.group_size as u32,
            self.stages as u32,
        ];
        (shape, grouping)
    }
}

/// The buffers one convolution stage reads and writes.
#[derive(Clone, Copy)]
pub struct ConvBuffers<'a> {
    /// The tensor this stage convolves. Stage 0 reads the sublayer's normalized
    /// input, stage 1 reads the sublayer's projection.
    pub input: &'a Buffer,
    /// The `[stages, taps, hidden]` bfloat16 base kernel.
    pub base: &'a Buffer,
    /// The projected dynamic weight, `[rows, stages * taps * groups]`.
    pub dynamic: &'a Buffer,
    /// The sublayer's residual, added back by the residual stage only.
    ///
    /// [`encode_conv_stage`] ignores this field and binds `output` where the
    /// residual stage binds this buffer, so the two encoders agree on one
    /// `ConvBuffers` value at every call site. It is kept rather than removed
    /// because dropping it would need a second buffers type for no change to
    /// what any kernel computes.
    pub residual: &'a Buffer,
    /// Where this stage writes.
    pub output: &'a Buffer,
}

/// One element of the draft convolution, on the CPU.
///
/// Tap 0 weighs row `t` and always applies. Tap 1 weighs row `t - 1` and applies
/// only when `t > 0`, which is what keeps row 0 from reaching back into the
/// previous block. Each tap weighs a per-channel base weight plus a dynamic
/// weight shared across `group_size` channels, and the two are added.
///
/// When `residual` is given it is added at the end, matching the residual stage.
#[allow(clippy::too_many_arguments)]
pub fn conv_element(
    input: &[f32],
    base: &[u16],
    dynamic: &[f32],
    shape: &ConvShape,
    row: usize,
    channel: usize,
    residual: Option<&[f32]>,
) -> f32 {
    let groups = shape.groups();
    let group = channel / shape.group_size;
    let row_base = row * shape.dynamic_width() + shape.dynamic_slice();
    let mut total = 0.0f32;
    for tap in 0..shape.taps {
        if tap > row {
            continue;
        }
        let base_value =
            bf16_value(base[(shape.stage * shape.taps + tap) * shape.hidden + channel]);
        let dynamic_value = dynamic[row_base + tap * groups + group];
        total += (base_value + dynamic_value) * input[(row - tap) * shape.hidden + channel];
    }
    match residual {
        Some(residual) => residual[row * shape.hidden + channel] + total,
        None => total,
    }
}

/// Bind and dispatch the convolution stage that does not add the residual.
pub fn encode_conv_stage(
    encoder: &Encoder<'_>,
    shape: ConvShape,
    buffers: ConvBuffers<'_>,
) -> Result<(), DflashError> {
    encode_conv_stage_with_block(encoder, shape, 0, buffers)
}

/// Bind and dispatch the non-residual convolution stage across multiple stacked
/// blocks (`shape.rows == num_blocks * block_rows`), resetting causal taps at
/// each `block_rows` boundary so row 0 of every block reads only tap 0.
pub fn encode_conv_stage_batched(
    encoder: &Encoder<'_>,
    shape: ConvShape,
    block_rows: usize,
    buffers: ConvBuffers<'_>,
) -> Result<(), DflashError> {
    require_nonzero("conv block_rows", block_rows)?;
    require_multiple("conv rows and block_rows", shape.rows, block_rows)?;
    encode_conv_stage_with_block(encoder, shape, block_rows, buffers)
}

fn encode_conv_stage_with_block(
    encoder: &Encoder<'_>,
    shape: ConvShape,
    block_rows: usize,
    buffers: ConvBuffers<'_>,
) -> Result<(), DflashError> {
    require_fits("conv input", shape.hidden_bytes(), buffers.input)?;
    require_fits("conv base", shape.base_bytes(), buffers.base)?;
    require_fits("conv dynamic", shape.dynamic_bytes(), buffers.dynamic)?;
    require_fits("conv out", shape.hidden_bytes(), buffers.output)?;

    let (dims, grouping) = shape.kernel_config();
    encoder.bind(0, buffers.input);
    encoder.bind(1, buffers.base);
    encoder.bind(2, buffers.dynamic);
    encoder.bind(3, buffers.output);
    encoder.set_u32x4(4, dims);
    encoder.set_u32x4(
        5,
        [grouping[0], grouping[1], grouping[2], block_rows as u32],
    );
    encoder.bind(6, buffers.output);
    encoder.bind(7, buffers.output);
    if shape.hidden.is_multiple_of(4) && shape.group_size.is_multiple_of(4) {
        encoder.set_u32x2(8, [1, 0]);
        encoder.dispatch(CONV_STAGE_KERNEL, shape.hidden / 4, shape.rows, 1)?;
    } else {
        encoder.set_u32x2(8, [0, 0]);
        encoder.dispatch(CONV_STAGE_KERNEL, shape.rows * shape.hidden, 1, 1)?;
    }
    Ok(())
}

/// Bind and dispatch the non-residual convolution stage fused with the 64-channel
/// `skinny_f32_to_f16_rowsums` epilogue (`out_half` + `row_sums`, plus `buffers.output`
/// when `also_write_f32` is true).
#[allow(clippy::too_many_arguments)]
pub fn encode_conv_stage_to_f16_rowsums(
    encoder: &Encoder<'_>,
    shape: ConvShape,
    block_rows: usize,
    buffers: ConvBuffers<'_>,
    out_half: &Buffer,
    row_sums: &Buffer,
    padded_rows: usize,
    also_write_f32: bool,
) -> Result<(), DflashError> {
    if block_rows > 0 {
        require_multiple("conv rows and block_rows", shape.rows, block_rows)?;
    }
    require_multiple("conv f16 hidden", shape.hidden, 64)?;
    require_multiple("conv f16 group_size", shape.group_size, 4)?;
    if padded_rows < shape.rows || padded_rows > 16 {
        return Err(DflashError::ShapeOverflow {
            name: "conv f16 padded_rows",
        });
    }
    require_fits("conv input", shape.hidden_bytes(), buffers.input)?;
    require_fits("conv base", shape.base_bytes(), buffers.base)?;
    require_fits("conv dynamic", shape.dynamic_bytes(), buffers.dynamic)?;
    if also_write_f32 {
        require_fits("conv out", shape.hidden_bytes(), buffers.output)?;
    }
    require_fits("conv out_half", padded_rows * shape.hidden * 2, out_half)?;
    require_fits("conv row_sums", (shape.hidden / 64) * 16 * 4, row_sums)?;

    let (dims, grouping) = shape.kernel_config();
    encoder.bind(0, buffers.input);
    encoder.bind(1, buffers.base);
    encoder.bind(2, buffers.dynamic);
    encoder.bind(
        3,
        if also_write_f32 {
            buffers.output
        } else {
            buffers.input
        },
    );
    encoder.set_u32x4(4, dims);
    encoder.set_u32x4(
        5,
        [grouping[0], grouping[1], grouping[2], block_rows as u32],
    );
    encoder.bind(6, out_half);
    encoder.bind(7, row_sums);
    encoder.set_u32x2(8, [if also_write_f32 { 3 } else { 2 }, padded_rows as u32]);
    encoder.dispatch_threadgroups(
        CONV_STAGE_KERNEL,
        ceil_div(shape.hidden / 64, 4),
        padded_rows,
        64,
    )?;
    Ok(())
}

/// Bind and dispatch the convolution stage that adds the residual back.
pub fn encode_conv_residual_stage(
    encoder: &Encoder<'_>,
    shape: ConvShape,
    buffers: ConvBuffers<'_>,
) -> Result<(), DflashError> {
    encode_conv_residual_stage_with_block(encoder, shape, 0, buffers)
}

/// Bind and dispatch the residual convolution stage across multiple stacked
/// blocks (`shape.rows == num_blocks * block_rows`), resetting causal taps at
/// each `block_rows` boundary.
pub fn encode_conv_residual_stage_batched(
    encoder: &Encoder<'_>,
    shape: ConvShape,
    block_rows: usize,
    buffers: ConvBuffers<'_>,
) -> Result<(), DflashError> {
    require_nonzero("conv block_rows", block_rows)?;
    require_multiple("conv rows and block_rows", shape.rows, block_rows)?;
    encode_conv_residual_stage_with_block(encoder, shape, block_rows, buffers)
}

fn encode_conv_residual_stage_with_block(
    encoder: &Encoder<'_>,
    shape: ConvShape,
    block_rows: usize,
    buffers: ConvBuffers<'_>,
) -> Result<(), DflashError> {
    require_fits("conv input", shape.hidden_bytes(), buffers.input)?;
    require_fits("conv base", shape.base_bytes(), buffers.base)?;
    require_fits("conv dynamic", shape.dynamic_bytes(), buffers.dynamic)?;
    require_fits("conv residual", shape.hidden_bytes(), buffers.residual)?;
    require_fits("conv out", shape.hidden_bytes(), buffers.output)?;

    let (dims, grouping) = shape.kernel_config();
    encoder.bind(0, buffers.input);
    encoder.bind(1, buffers.base);
    encoder.bind(2, buffers.dynamic);
    encoder.bind(3, buffers.residual);
    encoder.bind(4, buffers.output);
    encoder.set_u32x4(5, dims);
    encoder.set_u32x4(
        6,
        [grouping[0], grouping[1], grouping[2], block_rows as u32],
    );
    if shape.hidden.is_multiple_of(4) && shape.group_size.is_multiple_of(4) {
        encoder.set_u32(7, 1);
        encoder.dispatch(CONV_RESIDUAL_KERNEL, shape.hidden / 4, shape.rows, 1)?;
    } else {
        encoder.set_u32(7, 0);
        encoder.dispatch(CONV_RESIDUAL_KERNEL, shape.rows * shape.hidden, 1, 1)?;
    }
    Ok(())
}

/// The width in elements of a row of a convolution output.
///
/// The convolution emits `[q, k, v]` as three contiguous blocks, so a row is
/// `2 * key_total + value_total` wide and the key block starts
/// `key_total` elements in. The normalization kernel needs this width to stride
/// a block of tokens in one dispatch; it is here so the caller does not have to
/// remember the layout.
pub fn conv_row_width(key_total: usize, value_total: usize) -> usize {
    2 * key_total + value_total
}

// ---------------------------------------------------------------------------
// The draft attention
// ---------------------------------------------------------------------------

/// The head split the draft attention kernels run.
///
/// These are compiled into the kernels, so a checkpoint whose projections imply
/// another split is refused by the model crate before a dispatch, not silently
/// dispatched with the wrong numbers.
pub const DRAFT_QUERY_HEADS: usize = 32;

/// The key-value head count the draft attention kernels run.
pub const DRAFT_KV_HEADS: usize = 8;

/// The head dimension the draft attention kernels run.
pub const DRAFT_HEAD_DIM: usize = 128;

/// The shape of one draft attention call.
///
/// The block is non-causal, so `rows` is the visible block width rather than a
/// causal bound, and `context_rows` is how much of the ring holds a committed
/// row. Neither is derived inside a kernel: a caller that got them wrong would
/// silently attend to the wrong rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftAttentionShape {
    /// The block's row count.
    pub rows: usize,
    /// The query head count.
    pub query_heads: usize,
    /// The key-value head count.
    pub kv_heads: usize,
    /// The head dimension.
    pub head_dim: usize,
    /// The ring's slot count, the sliding window.
    pub window: usize,
    /// How many ring slots hold a committed row.
    pub context_rows: usize,
    /// Whether block row `r` attends causally only to `0..=r` within the block.
    pub causal: bool,
}

impl DraftAttentionShape {
    /// Check the shape against the compiled kernels and return it.
    ///
    /// The head dimension (`128`) and GQA divisibility (`query_heads % kv_heads == 0`)
    /// are checked here before dispatch, and `context_rows` is refused above the
    /// window so unwritten ring slots are never read.
    pub fn new(
        rows: usize,
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: usize,
        context_rows: usize,
    ) -> Result<Self, DflashError> {
        require_nonzero("rows", rows)?;
        require_nonzero("query_heads", query_heads)?;
        require_nonzero("kv_heads", kv_heads)?;
        require_nonzero("head_dim", head_dim)?;
        require_nonzero("window", window)?;
        if head_dim != DRAFT_CONTEXT_THREADS {
            return Err(DflashError::UnsupportedHeads {
                name: "head dimension",
                found: head_dim,
                wanted: DRAFT_CONTEXT_THREADS,
            });
        }
        if head_dim != DRAFT_HEAD_DIM {
            return Err(DflashError::UnsupportedHeads {
                name: "head_dim",
                found: head_dim,
                wanted: DRAFT_HEAD_DIM,
            });
        }
        require_multiple("query_heads and kv_heads", query_heads, kv_heads)?;
        if !head_dim.is_multiple_of(2) {
            return Err(DflashError::NotDivisible {
                name: "head_dim and rotary pairs",
                value: head_dim,
                divisor: 2,
            });
        }
        if context_rows > window {
            return Err(DflashError::ContextRowsAboveWindow {
                context_rows,
                window,
            });
        }
        Ok(Self {
            rows,
            query_heads,
            kv_heads,
            head_dim,
            window,
            context_rows,
            causal: false,
        })
    }

    /// Set whether block rows attend causally (`block_key <= block_query`) within the block.
    pub const fn with_causal(mut self, causal: bool) -> Self {
        self.causal = causal;
        self
    }

    /// Bytes one `[rows, heads, head_dim]` float32 buffer holds.
    pub fn activation_bytes(&self, heads: usize) -> usize {
        self.rows * heads * self.head_dim * 4
    }

    /// Bytes one ring of `[window, kv_heads, head_dim]` floats holds.
    pub fn ring_bytes(&self) -> usize {
        self.window * self.kv_heads * self.head_dim * 4
    }

    /// Bytes one compact bfloat16 ring of `[window, kv_heads, head_dim]` holds.
    pub fn ring_bf16_bytes(&self) -> usize {
        self.window * self.kv_heads * self.head_dim * 2
    }

    /// The rotary pair count of one head, `head_dim / 2`.
    pub fn rope_pairs(&self) -> usize {
        self.head_dim / 2
    }

    /// Bytes one row's cosine table holds, `pairs` floats.
    pub fn rope_row_bytes(&self) -> usize {
        self.rope_pairs() * 4
    }

    /// Bytes one rope table holds: `rows * pairs` floats.
    ///
    /// The cosine and the sine are **two** buffers of this size, not one
    /// buffer of twice the size. The kernel reads `rope_cosine[row * pairs +
    /// pair]` and `rope_sine[row * pairs + pair]`, so each buffer holds one
    /// table of `rows * pairs` floats, and that is what the drafter allocates
    /// and fills. A check that asks for both tables together demands twice
    /// what the buffer holds, and refuses a commit whose rows are more than
    /// half the block.
    pub fn rope_bytes(&self) -> usize {
        self.rows * self.rope_row_bytes()
    }

    /// Bytes one row of a fused `[q, k, v]` projection holds.
    pub fn qkv_row_bytes(&self, qkv_width: usize) -> usize {
        qkv_width * 4
    }

    /// Bytes the block's fused `[q, k, v]` rows hold.
    pub fn qkv_bytes(&self, qkv_width: usize) -> usize {
        self.rows * self.qkv_row_bytes(qkv_width)
    }

    /// The softmax scale, `1 / sqrt(head_dim)`.
    pub fn scale(&self) -> f32 {
        (self.head_dim as f32).sqrt().recip()
    }
}

/// Threads per threadgroup for [`DRAFT_SPLIT_QKV_KERNEL`] (`1` simdgroup per head).
pub const DRAFT_SPLIT_QKV_LANES: usize = 32;

/// Bind and dispatch the split of a fused `q, k, v` row.
///
/// The two norms are per head rather than per row, so this is a drafter kernel
/// rather than the whole-row `rmsnorm` the text model uses, and they are read as
/// the bfloat16 the checkpoint stores them as. `key_offset` is the key block's
/// start within the row and `value_offset` the value block's, both in elements
/// and both derived from the head split.
///
/// The norm arguments are `head_dim` bfloat16 values, which is `head_dim * 2`
/// bytes, and the check below says so. Binding them through a `float*` would
/// make the kernel read twice as far as the buffer holds.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_split_qkv(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    qkv: &Buffer,
    query_norm: &Buffer,
    key_norm: &Buffer,
    query: &Buffer,
    keys: &Buffer,
    values: &Buffer,
    key_offset: usize,
    value_offset: usize,
) -> Result<(), DflashError> {
    let rows = shape.rows;
    let qkv_width = value_offset + shape.kv_heads * shape.head_dim;
    require_fits("draft qkv", rows * qkv_width * 4, qkv)?;
    require_fits("draft query norm", shape.head_dim * 2, query_norm)?;
    require_fits("draft key norm", shape.head_dim * 2, key_norm)?;
    require_fits(
        "draft query",
        shape.activation_bytes(shape.query_heads),
        query,
    )?;
    require_fits("draft keys", shape.activation_bytes(shape.kv_heads), keys)?;
    require_fits(
        "draft values",
        shape.activation_bytes(shape.kv_heads),
        values,
    )?;

    encoder.bind(0, qkv);
    encoder.bind(1, query_norm);
    encoder.bind(2, key_norm);
    encoder.bind(3, query);
    encoder.bind(4, keys);
    encoder.bind(5, values);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            shape.query_heads as u32,
            shape.kv_heads as u32,
            shape.head_dim as u32,
        ],
    );
    encoder.set_u32x2(7, [key_offset as u32, value_offset as u32]);
    encoder.set_f32(8, RMS_EPSILON);
    encoder.bind(9, qkv);
    encoder.bind(10, qkv);
    encoder.set_u32(11, 0);
    encoder.dispatch_threadgroups(
        DRAFT_SPLIT_QKV_KERNEL,
        rows,
        shape.query_heads + shape.kv_heads,
        DRAFT_SPLIT_QKV_LANES,
    )?;
    Ok(())
}

/// Bind and dispatch fused `q, k, v` split + per-head Q/K RMSNorm + `rotate_half`
/// RoPE in a single launch.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_split_qkv_rope(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    qkv: &Buffer,
    query_norm: &Buffer,
    key_norm: &Buffer,
    rope_cosine: &Buffer,
    rope_sine: &Buffer,
    query: &Buffer,
    keys: &Buffer,
    values: &Buffer,
    key_offset: usize,
    value_offset: usize,
) -> Result<(), DflashError> {
    let rows = shape.rows;
    let qkv_width = value_offset + shape.kv_heads * shape.head_dim;
    require_fits("draft qkv", rows * qkv_width * 4, qkv)?;
    require_fits("draft query norm", shape.head_dim * 2, query_norm)?;
    require_fits("draft key norm", shape.head_dim * 2, key_norm)?;
    require_fits("draft rope cos", shape.rope_bytes(), rope_cosine)?;
    require_fits("draft rope sin", shape.rope_bytes(), rope_sine)?;
    require_fits(
        "draft query",
        shape.activation_bytes(shape.query_heads),
        query,
    )?;
    require_fits("draft keys", shape.activation_bytes(shape.kv_heads), keys)?;
    require_fits(
        "draft values",
        shape.activation_bytes(shape.kv_heads),
        values,
    )?;

    encoder.bind(0, qkv);
    encoder.bind(1, query_norm);
    encoder.bind(2, key_norm);
    encoder.bind(3, query);
    encoder.bind(4, keys);
    encoder.bind(5, values);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            shape.query_heads as u32,
            shape.kv_heads as u32,
            shape.head_dim as u32,
        ],
    );
    encoder.set_u32x2(7, [key_offset as u32, value_offset as u32]);
    encoder.set_f32(8, RMS_EPSILON);
    encoder.bind(9, rope_cosine);
    encoder.bind(10, rope_sine);
    encoder.set_u32(11, shape.rope_pairs() as u32);
    encoder.dispatch_threadgroups(
        DRAFT_SPLIT_QKV_KERNEL,
        rows,
        shape.query_heads + shape.kv_heads,
        DRAFT_SPLIT_QKV_LANES,
    )?;
    Ok(())
}

/// Bind and dispatch the rotary rotation of `[rows, heads, head_dim]`.
///
/// The cosine and sine tables are the host's, one `pairs`-wide row per block row,
/// and are not recomputed here: the reference shares them across layers.
pub fn encode_draft_rope(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    x: &Buffer,
    cosine: &Buffer,
    sine: &Buffer,
    out: &Buffer,
    heads: usize,
) -> Result<(), DflashError> {
    let bytes = shape.activation_bytes(heads);
    require_fits("draft rope x", bytes, x)?;
    require_fits("draft rope out", bytes, out)?;
    require_fits("draft rope cos", shape.rope_bytes(), cosine)?;
    require_fits("draft rope sin", shape.rope_bytes(), sine)?;

    encoder.bind(0, x);
    encoder.bind(1, out);
    encoder.bind(2, cosine);
    encoder.bind(3, sine);
    encoder.set_u32x4(
        4,
        [
            shape.rows as u32,
            heads as u32,
            shape.head_dim as u32,
            shape.rope_pairs() as u32,
        ],
    );
    encoder.dispatch(DRAFT_ROPE_KERNEL, shape.rows * heads * shape.head_dim, 1, 1)?;
    Ok(())
}

/// Bind and dispatch the drafter's non-causal block attention.
///
/// The block's own key and value rows are passed separately from the ring,
/// because the ring holds only committed context and this block's rows have not
/// been committed yet.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_attention(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    query: &Buffer,
    ring_keys: &Buffer,
    ring_values: &Buffer,
    block_keys: &Buffer,
    block_values: &Buffer,
    out: &Buffer,
) -> Result<(), DflashError> {
    require_fits(
        "draft attention query",
        shape.activation_bytes(shape.query_heads),
        query,
    )?;
    require_fits("draft attention ring keys", shape.ring_bytes(), ring_keys)?;
    require_fits(
        "draft attention ring values",
        shape.ring_bytes(),
        ring_values,
    )?;
    require_fits(
        "draft attention block keys",
        shape.activation_bytes(shape.kv_heads),
        block_keys,
    )?;
    require_fits(
        "draft attention block values",
        shape.activation_bytes(shape.kv_heads),
        block_values,
    )?;
    require_fits(
        "draft attention out",
        shape.activation_bytes(shape.query_heads),
        out,
    )?;

    encoder.bind(0, query);
    encoder.bind(1, ring_keys);
    encoder.bind(2, ring_values);
    encoder.bind(3, block_keys);
    encoder.bind(4, block_values);
    encoder.bind(5, out);
    encoder.set_u32x4(
        6,
        [
            shape.rows as u32,
            shape.query_heads as u32,
            shape.head_dim as u32,
            shape.window as u32,
        ],
    );
    let repeat = shape.query_heads / shape.kv_heads;
    let causal_flag = if shape.causal { 4u32 } else { 0u32 };
    encoder.set_u32x2(7, [shape.kv_heads as u32, shape.context_rows as u32]);
    encoder.set_f32(8, shape.scale());
    encoder.set_u32(9, causal_flag);
    let (groups_y, threads) = if shape.head_dim == 128 && repeat >= 4 && repeat.is_multiple_of(4) {
        (shape.query_heads / 4, 256)
    } else if shape.head_dim == 128 && repeat == 3 {
        (shape.kv_heads, 256)
    } else {
        (shape.query_heads, 32)
    };
    encoder.dispatch_threadgroups(DRAFT_ATTENTION_KERNEL, shape.rows, groups_y, threads)?;
    Ok(())
}

/// Bind and dispatch the drafter's non-causal block attention over compact
/// bfloat16 context rings, tiling two query rows per threadgroup so each ring
/// slot is streamed once across `2 rows * 4 GQA heads = 8` query heads.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_attention_bf16(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    query: &Buffer,
    ring_keys: &Buffer,
    ring_values: &Buffer,
    block_keys: &Buffer,
    block_values: &Buffer,
    out: &Buffer,
) -> Result<(), DflashError> {
    require_fits(
        "draft attention query",
        shape.activation_bytes(shape.query_heads),
        query,
    )?;
    require_fits(
        "draft attention ring keys",
        shape.ring_bf16_bytes(),
        ring_keys,
    )?;
    require_fits(
        "draft attention ring values",
        shape.ring_bf16_bytes(),
        ring_values,
    )?;
    require_fits(
        "draft attention block keys",
        shape.activation_bytes(shape.kv_heads),
        block_keys,
    )?;
    require_fits(
        "draft attention block values",
        shape.activation_bytes(shape.kv_heads),
        block_values,
    )?;
    require_fits(
        "draft attention out",
        shape.activation_bytes(shape.query_heads),
        out,
    )?;

    let use_tensor_split = shape.rows <= 32
        && shape.head_dim == 128
        && shape.kv_heads > 0
        && shape.query_heads <= 64
        && shape.query_heads.is_multiple_of(shape.kv_heads * 4)
        && shape.context_rows >= 256
        && encoder
            .device()
            .max_threads_per_threadgroup(DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL)
            .is_some_and(|m| m >= 64)
        && encoder
            .device()
            .max_threads_per_threadgroup(DRAFT_ATTENTION_SPLIT_REDUCE_HD128_KERNEL)
            .is_some_and(|m| m >= 128);
    if use_tensor_split {
        let head_groups = shape.query_heads / 4;
        let row_blocks = ceil_div(shape.rows, 8);
        let visible = shape.context_rows.saturating_add(shape.rows);
        let tiles_total = ceil_div(visible, 32).max(1);
        let splits = ceil_div(128, (head_groups * row_blocks).max(1))
            .clamp(1, 16)
            .min(tiles_total);
        let (partial_v, partial_ml) = encoder.device().draft_attn_split_scratch()?;
        encoder.bind(0, query);
        encoder.bind(1, ring_keys);
        encoder.bind(2, ring_values);
        encoder.bind(3, block_keys);
        encoder.bind(4, block_values);
        encoder.bind(5, partial_v);
        encoder.bind(6, partial_ml);
        encoder.set_u32x4(
            7,
            [
                shape.rows as u32,
                shape.query_heads as u32,
                shape.head_dim as u32,
                shape.window as u32,
            ],
        );
        encoder.set_u32x4(
            8,
            [
                shape.kv_heads as u32,
                shape.context_rows as u32,
                splits as u32,
                u32::from(shape.causal),
            ],
        );
        encoder.set_f32(9, shape.scale());
        encoder.dispatch_threadgroups_3d(
            DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL,
            splits,
            head_groups,
            row_blocks,
            64,
        )?;
        encoder.bind(0, partial_v);
        encoder.bind(1, partial_ml);
        encoder.bind(2, out);
        encoder.set_u32x4(
            3,
            [
                shape.rows as u32,
                shape.query_heads as u32,
                splits as u32,
                shape.head_dim as u32,
            ],
        );
        encoder.dispatch_threadgroups(
            DRAFT_ATTENTION_SPLIT_REDUCE_HD128_KERNEL,
            shape.rows,
            shape.query_heads,
            128,
        )?;
        return Ok(());
    }

    encoder.bind(0, query);
    encoder.bind(1, ring_keys);
    encoder.bind(2, ring_values);
    encoder.bind(3, block_keys);
    encoder.bind(4, block_values);
    encoder.bind(5, out);
    encoder.set_u32x4(
        6,
        [
            shape.rows as u32,
            shape.query_heads as u32,
            shape.head_dim as u32,
            shape.window as u32,
        ],
    );
    let repeat = shape.query_heads / shape.kv_heads;
    let causal_flag = if shape.causal { 4u32 } else { 0u32 };
    encoder.set_u32x2(7, [shape.kv_heads as u32, shape.context_rows as u32]);
    encoder.set_f32(8, shape.scale());
    if shape.head_dim == 128 && repeat >= 4 && repeat.is_multiple_of(4) {
        if shape.context_rows >= 512 && shape.rows >= 4 && (shape.causal || repeat >= 8) {
            encoder.set_u32(9, 3u32 | causal_flag);
            encoder.dispatch_threadgroups(
                DRAFT_ATTENTION_KERNEL,
                shape.rows,
                shape.query_heads / 4,
                256,
            )?;
        } else {
            encoder.set_u32(9, 1u32 | causal_flag);
            encoder.dispatch_threadgroups(
                DRAFT_ATTENTION_KERNEL,
                ceil_div(shape.rows, 2),
                shape.query_heads / 4,
                256,
            )?;
        }
    } else if shape.head_dim == 128 && repeat == 3 {
        if shape.context_rows >= 512 && shape.rows >= 4 {
            encoder.set_u32(9, 3u32 | causal_flag);
            encoder.dispatch_threadgroups(
                DRAFT_ATTENTION_KERNEL,
                shape.rows,
                shape.kv_heads,
                256,
            )?;
        } else {
            encoder.set_u32(9, 1u32 | causal_flag);
            encoder.dispatch_threadgroups(
                DRAFT_ATTENTION_KERNEL,
                ceil_div(shape.rows, 2),
                shape.kv_heads,
                256,
            )?;
        }
    } else {
        encoder.set_u32(9, 2u32 | causal_flag);
        encoder.dispatch_threadgroups(DRAFT_ATTENTION_KERNEL, shape.rows, shape.query_heads, 32)?;
    }
    Ok(())
}

/// Bind and dispatch `dflash_draft_attention` over a BF16 context ring reading
/// `uint2(kv_heads, context_rows)` indirectly from `meta_buf` (`lane_idx * 128 + 16`),
/// written earlier in the same command buffer by [`encode_draft_ahead_prepare`].
///
/// When `shape.context_rows >= shape.window` (ring already saturated at
/// `sliding_window`), delegates directly to [`encode_draft_attention_bf16`] so
/// Apple10 TensorOps Split-KV attention stays active.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_attention_bf16_indirect(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    meta_buf: &Buffer,
    lane_idx: usize,
    query: &Buffer,
    ring_keys: &Buffer,
    ring_values: &Buffer,
    block_keys: &Buffer,
    block_values: &Buffer,
    out: &Buffer,
) -> Result<(), DflashError> {
    if shape.context_rows >= shape.window {
        return encode_draft_attention_bf16(
            encoder,
            shape,
            query,
            ring_keys,
            ring_values,
            block_keys,
            block_values,
            out,
        );
    }
    require_fits(
        "draft attention query",
        shape.activation_bytes(shape.query_heads),
        query,
    )?;
    require_fits(
        "draft attention ring keys",
        shape.ring_bf16_bytes(),
        ring_keys,
    )?;
    require_fits(
        "draft attention ring values",
        shape.ring_bf16_bytes(),
        ring_values,
    )?;
    require_fits(
        "draft attention block keys",
        shape.activation_bytes(shape.kv_heads),
        block_keys,
    )?;
    require_fits(
        "draft attention block values",
        shape.activation_bytes(shape.kv_heads),
        block_values,
    )?;
    require_fits(
        "draft attention out",
        shape.activation_bytes(shape.query_heads),
        out,
    )?;
    let meta_needed = (lane_idx + 1) * DRAFT_AHEAD_LANE_META_BYTES;
    require_fits("draft ahead meta", meta_needed, meta_buf)?;

    encoder.bind(0, query);
    encoder.bind(1, ring_keys);
    encoder.bind(2, ring_values);
    encoder.bind(3, block_keys);
    encoder.bind(4, block_values);
    encoder.bind(5, out);
    encoder.set_u32x4(
        6,
        [
            shape.rows as u32,
            shape.query_heads as u32,
            shape.head_dim as u32,
            shape.window as u32,
        ],
    );
    let shape_off = lane_idx * DRAFT_AHEAD_LANE_META_BYTES + DRAFT_AHEAD_META_ATTN_SHAPE_OFFSET;
    encoder.bind_at(7, meta_buf, shape_off);
    encoder.set_f32(8, shape.scale());
    let repeat = shape.query_heads / shape.kv_heads;
    let causal_flag = if shape.causal { 4u32 } else { 0u32 };
    if shape.head_dim == 128 && repeat >= 4 && repeat.is_multiple_of(4) {
        if shape.context_rows >= 512 && shape.rows >= 4 && (shape.causal || repeat >= 8) {
            encoder.set_u32(9, 3u32 | causal_flag);
            encoder.dispatch_threadgroups(
                DRAFT_ATTENTION_KERNEL,
                shape.rows,
                shape.query_heads / 4,
                256,
            )?;
        } else {
            encoder.set_u32(9, 1u32 | causal_flag);
            encoder.dispatch_threadgroups(
                DRAFT_ATTENTION_KERNEL,
                ceil_div(shape.rows, 2),
                shape.query_heads / 4,
                256,
            )?;
        }
    } else if shape.head_dim == 128 && repeat == 3 {
        if shape.context_rows >= 512 && shape.rows >= 4 {
            encoder.set_u32(9, 3u32 | causal_flag);
            encoder.dispatch_threadgroups(
                DRAFT_ATTENTION_KERNEL,
                shape.rows,
                shape.kv_heads,
                256,
            )?;
        } else {
            encoder.set_u32(9, 1u32 | causal_flag);
            encoder.dispatch_threadgroups(
                DRAFT_ATTENTION_KERNEL,
                ceil_div(shape.rows, 2),
                shape.kv_heads,
                256,
            )?;
        }
    } else {
        encoder.set_u32(9, 2u32 | causal_flag);
        encoder.dispatch_threadgroups(DRAFT_ATTENTION_KERNEL, shape.rows, shape.query_heads, 32)?;
    }
    Ok(())
}

/// Bind and dispatch the whole-row RMS norm the drafter's sublayers start with.
///
/// `weight` is the bfloat16 the checkpoint stored, one value per column, and the
/// kernel bit-extends it. The text model's own `rmsnorm` is deliberately not
/// used: that kernel takes a float32 weight because the text model widens its
/// norms on the host, and reading this checkpoint's bfloat16 through it would
/// reinterpret each pair of 16-bit patterns as one float and read twice as far
/// as the buffer holds.
pub fn encode_rmsnorm(
    encoder: &Encoder<'_>,
    weight: &Buffer,
    input: &Buffer,
    out: &Buffer,
    width: usize,
    rows: usize,
) -> Result<(), DflashError> {
    let bytes = rows * width * 4;
    require_fits("rmsnorm x", bytes, input)?;
    require_fits("rmsnorm out", bytes, out)?;
    // The norm is bfloat16, so one value is two bytes and the buffer holds
    // exactly `width` of them.
    require_fits("rmsnorm weight", width * 2, weight)?;

    encoder.bind(0, input);
    encoder.bind(1, weight);
    encoder.bind(2, out);
    encoder.set_u32x2(3, [width as u32, rows as u32]);
    encoder.set_f32(4, RMS_EPSILON);
    encoder.bind(5, out);
    encoder.bind(6, out);
    encoder.set_u32x2(7, [0, 0]);
    encoder.dispatch_threadgroups(DRAFT_NORM_KERNEL, rows, 1, 256)?;
    Ok(())
}

/// Bind and dispatch the drafter's whole-row RMSNorm fused with the 64-channel
/// `skinny_f32_to_f16_rowsums` epilogue (`out_half` + `row_sums`, plus `out`
/// when `also_write_f32` is true).
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_to_f16_rowsums(
    encoder: &Encoder<'_>,
    weight: &Buffer,
    input: &Buffer,
    out: &Buffer,
    out_half: &Buffer,
    row_sums: &Buffer,
    width: usize,
    rows: usize,
    padded_rows: usize,
    also_write_f32: bool,
) -> Result<(), DflashError> {
    require_nonzero("rmsnorm rows", rows)?;
    require_nonzero("rmsnorm width", width)?;
    require_multiple("rmsnorm f16 width", width, 64)?;
    if width > 8192 || padded_rows < rows || padded_rows > 16 {
        return Err(DflashError::ShapeOverflow {
            name: "rmsnorm f16 shape",
        });
    }
    let bytes = rows * width * 4;
    require_fits("rmsnorm x", bytes, input)?;
    if also_write_f32 {
        require_fits("rmsnorm out", bytes, out)?;
    }
    require_fits("rmsnorm weight", width * 2, weight)?;
    require_fits("rmsnorm out_half", padded_rows * width * 2, out_half)?;
    require_fits("rmsnorm row_sums", (width / 64) * 16 * 4, row_sums)?;

    encoder.bind(0, input);
    encoder.bind(1, weight);
    encoder.bind(2, if also_write_f32 { out } else { input });
    encoder.set_u32x2(3, [width as u32, rows as u32]);
    encoder.set_f32(4, RMS_EPSILON);
    encoder.bind(5, out_half);
    encoder.bind(6, row_sums);
    encoder.set_u32x2(7, [if also_write_f32 { 1 } else { 2 }, padded_rows as u32]);
    encoder.dispatch_threadgroups(DRAFT_NORM_KERNEL, padded_rows, 1, 256)?;
    Ok(())
}

/// Bind and dispatch the gated activation over `[rows, width]`.
///
/// The gate and the plain projection are separate buffers here rather than one
/// fused gate-up output, because the drafter's checkpoint stores them as two
/// weights and neither is re-encoded into the other's layout.
pub fn encode_swiglu(
    encoder: &Encoder<'_>,
    gate: &Buffer,
    plain: &Buffer,
    out: &Buffer,
    rows: usize,
    width: usize,
) -> Result<(), DflashError> {
    let bytes = rows * width * 4;
    require_fits("swiglu gate", bytes, gate)?;
    require_fits("swiglu plain", bytes, plain)?;
    require_fits("swiglu out", bytes, out)?;

    encoder.bind(0, gate);
    encoder.bind(1, plain);
    encoder.bind(2, out);
    encoder.dispatch(SWIGLU_KERNEL, rows * width, 1, 1)?;
    Ok(())
}

/// Bind and dispatch the elementwise sum the residual stream needs.
pub fn encode_add(
    encoder: &Encoder<'_>,
    lhs: &Buffer,
    rhs: &Buffer,
    out: &Buffer,
    elements: usize,
) -> Result<(), DflashError> {
    let bytes = elements * 4;
    require_fits("add lhs", bytes, lhs)?;
    require_fits("add rhs", bytes, rhs)?;
    require_fits("add out", bytes, out)?;

    encoder.bind(0, lhs);
    encoder.bind(1, rhs);
    encoder.bind(2, out);
    encoder.dispatch(ADD_KERNEL, elements, 1, 1)?;
    Ok(())
}

/// Bind and dispatch the write of a block's rows into their ring slots.
///
/// `position` is the block's **first** row's absolute position, so row `r` lands
/// at `position + r`, and the slot it takes is that position modulo the window.
pub fn encode_draft_ring_write(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    keys: &Buffer,
    values: &Buffer,
    ring_keys: &Buffer,
    ring_values: &Buffer,
    position: u64,
) -> Result<(), DflashError> {
    require_fits(
        "draft ring keys",
        shape.activation_bytes(shape.kv_heads),
        keys,
    )?;
    require_fits(
        "draft ring values",
        shape.activation_bytes(shape.kv_heads),
        values,
    )?;
    require_fits("draft ring out keys", shape.ring_bytes(), ring_keys)?;
    require_fits("draft ring out values", shape.ring_bytes(), ring_values)?;

    encoder.bind(0, keys);
    encoder.bind(1, values);
    encoder.bind(2, ring_keys);
    encoder.bind(3, ring_values);
    encoder.set_u32x4(
        4,
        [
            shape.rows as u32,
            shape.kv_heads as u32,
            shape.head_dim as u32,
            shape.window as u32,
        ],
    );
    encoder.set_u32(5, position as u32);
    encoder.set_u32(6, 0);
    encoder.dispatch(
        DRAFT_RING_WRITE_KERNEL,
        shape.rows * shape.kv_heads * shape.head_dim,
        1,
        1,
    )?;
    Ok(())
}

/// Bind and dispatch the write of a block's rows into compact bfloat16 ring slots
/// (rounding float32 inputs via IEEE-754 round-to-nearest-even).
pub fn encode_draft_ring_write_bf16(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    keys: &Buffer,
    values: &Buffer,
    ring_keys: &Buffer,
    ring_values: &Buffer,
    position: u64,
) -> Result<(), DflashError> {
    require_fits(
        "draft ring keys",
        shape.activation_bytes(shape.kv_heads),
        keys,
    )?;
    require_fits(
        "draft ring values",
        shape.activation_bytes(shape.kv_heads),
        values,
    )?;
    require_fits("draft ring out keys", shape.ring_bf16_bytes(), ring_keys)?;
    require_fits(
        "draft ring out values",
        shape.ring_bf16_bytes(),
        ring_values,
    )?;

    encoder.bind(0, keys);
    encoder.bind(1, values);
    encoder.bind(2, ring_keys);
    encoder.bind(3, ring_values);
    encoder.set_u32x4(
        4,
        [
            shape.rows as u32,
            shape.kv_heads as u32,
            shape.head_dim as u32,
            shape.window as u32,
        ],
    );
    encoder.set_u32(5, position as u32);
    encoder.set_u32(6, 1);
    let per_row = shape.kv_heads * shape.head_dim;
    if per_row.is_multiple_of(4) {
        encoder.dispatch(DRAFT_RING_WRITE_KERNEL, per_row / 4, shape.rows, 1)?;
    } else {
        encoder.dispatch(DRAFT_RING_WRITE_KERNEL, shape.rows * per_row, 1, 1)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rope buffers hold one table each.
    ///
    /// The kernel reads `rope_cosine[row * pairs + pair]` and
    /// `rope_sine[row * pairs + pair]`, so each buffer holds one table of
    /// `rows * pairs` floats: the cosine and the sine are **two** buffers of
    /// that size, not one buffer of twice the size. A check that asks for both
    /// tables together demands twice what the buffer holds and refuses a
    /// commit whose rows are more than half the block.
    #[test]
    fn a_rope_buffer_holds_one_table() {
        let shape =
            DraftAttentionShape::new(5, DRAFT_QUERY_HEADS, DRAFT_KV_HEADS, DRAFT_HEAD_DIM, 8, 0)
                .expect("the shape is usable");
        assert_eq!(
            shape.rope_bytes(),
            5 * shape.rope_pairs() * 4,
            "the buffer holds one table of rows * pairs floats"
        );
        assert_eq!(shape.rope_bytes(), shape.rows * shape.rope_row_bytes());
    }

    #[test]
    fn a_bfloat16_codebook_row_reads_as_a_float_not_as_an_integer() {
        let rank = 4;
        let predecessors = vec![BF16_ONE; rank];
        let successors = vec![BF16_ONE; rank];
        let hidden = vec![1.0f32; rank];

        let score = select_edge(&predecessors, &successors, rank, 0, 0, &hidden);
        assert_eq!(score, 4.0, "one times one times one, summed four times");

        // The defect this replaces: widening the same pattern to an integer
        // would give 16256 per dimension, which is finite and therefore silent.
        let as_integer = BF16_ONE as f32;
        assert_eq!(as_integer, 16256.0);
        assert!(
            (score - as_integer * 4.0).abs() > 1.0,
            "the two conversions are not close, which is why the kernel has to be explicit"
        );
        assert_eq!(
            bf16_value(BF16_ONE),
            1.0,
            "the bit extension is what the kernel uses"
        );
    }

    #[test]
    fn a_pair_score_depends_on_both_rows_and_the_hidden_row() {
        let rank = 3;
        let predecessors = vec![BF16_ONE; rank];
        // Three candidate rows, so two all-ones rows and one zeroed row.
        let successors = vec![BF16_ONE; 3 * rank];
        let hidden = vec![1.0f32; rank];

        // Two candidate rows are all ones, so the scores agree; a third token
        // whose row is zero scores nothing, which is what makes the pair term a
        // per-token quantity rather than a constant.
        let mut zeroed = successors.clone();
        zeroed[2 * rank..3 * rank].fill(0);
        let first = select_edge(&predecessors, &successors, rank, 0, 0, &hidden);
        let second = select_edge(&predecessors, &successors, rank, 0, 1, &hidden);
        let third = select_edge(&predecessors, &zeroed, rank, 0, 2, &hidden);
        assert_eq!(
            first, second,
            "the same row scores the same at one position"
        );
        assert_eq!(first, 3.0);
        assert_eq!(third, 0.0, "a zeroed codebook row contributes nothing");

        // The hidden row scales the whole score.
        let halved = vec![0.5f32; rank];
        assert!(
            (select_edge(&predecessors, &successors, rank, 0, 0, &halved) - first * 0.5).abs()
                < 1e-6
        );
    }

    /// The bfloat16 bit pattern of one, for tests that want a weight of one.
    const BF16_ONE: u16 = 0x3F80;

    #[test]
    fn e4m3_decodes_the_documented_codes() {
        // Zero in both signs.
        assert_eq!(decode_e4m3(0x00), 0.0);
        assert_eq!(decode_e4m3(0x80), 0.0);
        // The smallest normal is 2^-6.
        assert_eq!(decode_e4m3(0x08), 2f32.powi(-6));
        // The smallest subnormal is 2^-9.
        assert_eq!(decode_e4m3(0x01), 2f32.powi(-9));
        // A full mantissa is 1.875.
        assert_eq!(decode_e4m3(0x0F), 1.875 * 2f32.powi(-6));
        // 0x38 is exponent 7, mantissa 0: one.
        assert_eq!(decode_e4m3(0x38), 1.0);
        // The sign bit is a sign, and only a sign.
        assert_eq!(decode_e4m3(0xB8), -1.0);
        assert_eq!(decode_e4m3(0x80 | 0x0F), -(1.875 * 2f32.powi(-6)));
        // The reserved code is NaN, not the largest finite value.
        assert!(decode_e4m3(0x7F).is_nan());
        assert!(decode_e4m3(0xFF).is_nan());
    }

    #[test]
    fn e4m3_widening_is_exact() {
        // Every finite code is exactly representable in f32, so each one is its
        // own reconstruction at scale one. This is what makes a tolerance the
        // right check and not bit equality.
        for byte in 0u16..=255 {
            let byte = byte as u8;
            let decoded = decode_e4m3(byte);
            if decoded.is_nan() {
                continue;
            }
            assert_eq!(
                decoded,
                decode_e4m3(byte),
                "byte {byte:#04x} was not stable"
            );
            assert!(decoded.is_finite());
        }
    }

    #[test]
    fn e4m3_magnitude_matches_the_bit_layout() {
        for exponent in 0u16..16 {
            for mantissa in 0u16..8 {
                // The one reserved code, which is NaN and has no magnitude.
                if exponent == 15 && mantissa == 7 {
                    continue;
                }
                let byte = (exponent << 3 | mantissa) as u8;
                let decoded = decode_e4m3(byte);
                let expected = if exponent == 0 {
                    f32::from(mantissa as u8) / 8.0 * 2f32.powi(-6)
                } else {
                    (1.0 + f32::from(mantissa as u8) / 8.0) * 2f32.powi(exponent as i32 - 7)
                };
                assert_eq!(decoded.abs(), expected, "byte {byte:#04x}");
                assert_eq!(decoded.abs(), (-decode_e4m3(byte | 0x80)).abs());
            }
        }
    }

    #[test]
    fn e4m3_reserved_code_is_the_only_nan() {
        let nans = (0u16..=255)
            .filter(|byte| decode_e4m3(*byte as u8).is_nan())
            .collect::<Vec<_>>();
        assert_eq!(nans, vec![0x7F, 0xFF], "E4M3FN reserves two codes");
    }

    #[test]
    fn bf16_widening_is_a_shift() {
        assert_eq!(bf16_value(0x3F80), 1.0);
        assert_eq!(bf16_value(0x4000), 2.0);
        assert_eq!(bf16_value(0x0000), 0.0);
        assert_eq!(bf16_value(0xC000), -2.0);
    }

    #[test]
    fn fp8_scale_grid_is_a_ceiling_not_a_division() {
        // 6 output features over a block of 4 is two scale rows, the second
        // holding one real block and two absent ones.
        let shape = Fp8Shape::new(2, 6, 6, 4, 4).expect("shape is tileable");
        assert_eq!(shape.scale_rows(), 2);
        assert_eq!(shape.scale_cols(), 2);
        let (dims, grid) = shape.kernel_config();
        assert_eq!(dims, [2, 6, 6, 2]);
        assert_eq!(grid[0], 2, "scale columns are passed, not divided out");
        assert_eq!(grid[1], 4);
        assert_eq!(grid[2], 4);
    }

    #[test]
    fn fp8_trailing_tile_stops_at_the_real_dimension() {
        // The last scale column covers inputs 4..8 but only 4 and 5 exist, so the
        // reference loop must not read past them. The reserved NaN code placed
        // right after the weight turns an over-read into a NaN the test catches.
        let shape = Fp8Shape::new(1, 6, 1, 1, 4).expect("shape is tileable");
        let x = [1.0f32; 6];
        let mut weight = vec![0u8; 8];
        weight[6] = 0x7F;
        weight[7] = 0x7F;
        for value in &mut weight[..6] {
            *value = 0x38; // one
        }
        let scales = [1.0f32, 1.0];
        let value = fp8_block_dot(&x, &weight, &scales, &shape, 0, 0);
        assert_eq!(value, 6.0, "the trailing tile must stop at input 6");
    }

    #[test]
    fn fp8_multiplies_by_the_stored_scale_once() {
        // The scale is stored already inverted. Multiplying a second time would
        // quarter this result and still leave a plausible looking number.
        let shape = Fp8Shape::new(1, 4, 1, 1, 4).expect("shape is tileable");
        let x = [1.0f32; 4];
        let weight = [0x38u8; 4];
        let scales = [0.25f32];
        assert_eq!(fp8_block_dot(&x, &weight, &scales, &shape, 0, 0), 1.0);
    }

    #[test]
    fn fp8_each_block_row_gets_its_own_scale() {
        // Two output features over a block of one row each, so each row picks its
        // scale out of the grid. Reading one scale for both would halve the
        // second output element.
        let shape = Fp8Shape::new(1, 4, 2, 1, 4).expect("shape is tileable");
        let x = [1.0f32; 4];
        let weight = [0x38u8, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38];
        let scales = [1.0f32, 0.5];
        assert_eq!(fp8_block_dot(&x, &weight, &scales, &shape, 0, 0), 4.0);
        assert_eq!(fp8_block_dot(&x, &weight, &scales, &shape, 0, 1), 2.0);
    }

    #[test]
    fn fp8_refuses_a_zero_dimension_by_name() {
        assert!(matches!(
            Fp8Shape::new(0, 4, 4, 2, 2).expect_err("zero rows cannot dispatch"),
            DflashError::Zero { field: "rows" }
        ));
    }

    #[test]
    fn fp8_refuses_a_degenerate_block_edge() {
        assert!(matches!(
            Fp8Shape::new(1, 4, 4, 0, 2).expect_err("a zero block edge divides by zero"),
            DflashError::BlockEdge { edge: 0 }
        ));
        assert!(matches!(
            Fp8Shape::new(1, 4, 4, 2, MAX_BLOCK_EDGE + 1)
                .expect_err("an oversized block edge is refused"),
            DflashError::BlockEdge { edge } if edge == MAX_BLOCK_EDGE + 1
        ));
    }

    #[test]
    fn fp8_byte_counts_match_the_element_counts() {
        let shape = Fp8Shape::new(3, 8, 4, 2, 2).expect("shape is tileable");
        assert_eq!(shape.weight_bytes(), 4 * 8);
        assert_eq!(shape.input_bytes(), 3 * 8 * 4);
        assert_eq!(shape.output_bytes(), 3 * 4 * 4);
        assert_eq!(shape.scale_bytes(), 2 * 4 * 4);
    }

    #[test]
    fn conv_dynamic_width_is_stages_times_taps_times_groups() {
        let shape = ConvShape::checkpoint(4, 5120, 1).expect("checkpoint geometry is valid");
        assert_eq!(shape.groups(), 320);
        assert_eq!(shape.dynamic_width(), 2 * 2 * 320);
        assert_eq!(shape.dynamic_slice(), 2 * 320);
        assert_eq!(shape.base_bytes(), 2 * 2 * 5120 * 2);
        assert_eq!(shape.hidden_bytes(), 4 * 5120 * 4);
    }

    #[test]
    fn conv_stage_zero_and_one_read_different_slices() {
        let prepare = ConvShape::checkpoint(4, 5120, 0).expect("checkpoint geometry is valid");
        let residual = ConvShape::checkpoint(4, 5120, 1).expect("checkpoint geometry is valid");
        assert_eq!(prepare.dynamic_slice(), 0);
        assert_eq!(residual.dynamic_slice(), 640);
        assert_eq!(prepare.dynamic_width(), residual.dynamic_width());
    }

    #[test]
    fn conv_row_zero_takes_one_tap() {
        // Two rows so the tap has somewhere to reach from. Row 0's second tap
        // must not read row -1, which would be a row of the previous block.
        let shape = ConvShape::new(2, 1, 0, 2, 2, 1).expect("geometry is valid");
        let input = [10.0f32, 1.0];
        // Both stages, both taps, one channel, all weighting one.
        let base = vec![BF16_ONE; shape.base_bytes() / 2];
        let dynamic = vec![0.0f32; shape.dynamic_bytes() / 4];
        // Row 0: only tap 0 applies, so 10.0. Row 1: both, so 11.0.
        assert_eq!(
            conv_element(&input, &base, &dynamic, &shape, 0, 0, None),
            10.0
        );
        assert_eq!(
            conv_element(&input, &base, &dynamic, &shape, 1, 0, None),
            11.0
        );
    }

    #[test]
    fn conv_residual_adds_the_sublayer_input() {
        let shape = ConvShape::new(1, 1, 1, 2, 2, 1).expect("geometry is valid");
        let input = [4.0f32];
        let base = vec![BF16_ONE; shape.base_bytes() / 2];
        let dynamic = vec![0.0f32; shape.dynamic_bytes() / 4];
        let residual = [3.0f32];
        assert_eq!(
            conv_element(&input, &base, &dynamic, &shape, 0, 0, Some(&residual)),
            7.0
        );
        assert_eq!(
            conv_element(&input, &base, &dynamic, &shape, 0, 0, None),
            4.0
        );
    }

    #[test]
    fn conv_tap_weight_is_the_base_plus_the_shared_dynamic() {
        // group_size 2 over four channels: channels 0 and 1 share one dynamic
        // weight, and so do 2 and 3. A per-channel reading would give 0 and 1
        // different values, which this catches.
        let shape = ConvShape::new(1, 4, 0, 1, 2, 2).expect("geometry is valid");
        let input = [1.0f32, 1.0, 1.0, 1.0];
        let base = vec![0u16; shape.base_bytes() / 2];
        let dynamic = vec![2.0f32, 5.0]; // stage 0, tap 0, groups 0 and 1
        assert_eq!(
            conv_element(&input, &base, &dynamic, &shape, 0, 0, None),
            2.0
        );
        assert_eq!(
            conv_element(&input, &base, &dynamic, &shape, 0, 1, None),
            2.0
        );
        assert_eq!(
            conv_element(&input, &base, &dynamic, &shape, 0, 2, None),
            5.0
        );
        assert_eq!(
            conv_element(&input, &base, &dynamic, &shape, 0, 3, None),
            5.0
        );
    }

    #[test]
    fn conv_refuses_a_stage_outside_the_base_kernel() {
        assert!(matches!(
            ConvShape::new(1, 4, 2, 2, 2, 2).expect_err("stage 2 has no weights"),
            DflashError::UnknownStage { stage: 2 }
        ));
    }

    #[test]
    fn conv_refuses_a_hidden_that_does_not_tile_into_groups() {
        assert!(matches!(
            ConvShape::new(1, 5, 0, 2, 2, 2)
                .expect_err("five channels leave a partial group with no weight"),
            DflashError::NotDivisible {
                name: "hidden and conv_group_size",
                value: 5,
                divisor: 2
            }
        ));
    }

    #[test]
    fn conv_row_width_is_query_key_value() {
        assert_eq!(conv_row_width(1280, 5120), 7680);
        assert_eq!(conv_row_width(0, 0), 0);
    }

    #[test]
    fn bf16_byte_counts_match_the_element_counts() {
        let shape = Bf16Shape::new(2, 16, 8).expect("shape is valid");
        assert_eq!(shape.weight_bytes(), 8 * 16 * 2);
        assert_eq!(shape.input_bytes(), 2 * 16 * 4);
        assert_eq!(shape.output_bytes(), 2 * 8 * 4);
        assert_eq!(shape.kernel_config(), [2, 8, 16]);
    }

    #[test]
    fn bf16_dot_multiplies_each_channel() {
        let shape = Bf16Shape::new(1, 2, 1).expect("shape is valid");
        let x = [2.0f32, 3.0];
        let weight = [0x3F80u16, 0x4000]; // 1.0 and 2.0
        assert_eq!(bf16_dot(&x, &weight, &shape, 0, 0), 8.0);
    }

    #[cfg(feature = "device-tests")]
    mod gpu_fast_paths {
        use super::*;
        use crate::nn::Device;

        const TEST_KERNELS: &[&str] = &[
            CONV_STAGE_KERNEL,
            CONV_RESIDUAL_KERNEL,
            DRAFT_ROPE_KERNEL,
            DRAFT_SPLIT_QKV_KERNEL,
            DRAFT_NORM_KERNEL,
            DRAFT_ATTENTION_KERNEL,
            DRAFT_RING_WRITE_KERNEL,
            CAPTURE_GATHER_KERNEL,
            CONTEXT_KV_KERNEL,
            SELECT_CANDIDATES_KERNEL,
            SELECT_EDGES_KERNEL,
            SELECT_WALK_KERNEL,
            "skinny_f32_to_f16_rowsums",
        ];

        fn f32_to_bf16_rne_host(v: f32) -> u16 {
            let bits = v.to_bits();
            if (bits & 0x7F80_0000) == 0x7F80_0000 {
                return ((bits >> 16) | u32::from((bits & 0x007F_FFFF) != 0)) as u16;
            }
            let rounding = 0x7FFF + ((bits >> 16) & 1);
            ((bits + rounding) >> 16) as u16
        }

        fn f32_bytes(vals: &[f32]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn u16_bytes(vals: &[u16]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn u32_bytes(vals: &[u32]) -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        fn read_u16_vec(buf: &Buffer, count: usize) -> Vec<u16> {
            let raw = buf.read_range(0, count * 2).expect("read u16 buffer");
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect()
        }

        fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
            assert_eq!(lhs.len(), rhs.len());
            lhs.iter()
                .zip(rhs.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        }

        #[test]
        fn fused_split_qkv_rope_and_context_kv_ring_bf16_match_unfused_reference() {
            const TOLERANCE_ABS: f32 = 1.0e-5;
            let device = Device::open(TEST_KERNELS).expect("Metal device");
            let rows = 5usize; // Odd row count exercises `has_t1 == false` tail tile!
            let window = 16usize;
            let context_rows = 6usize;
            let shape = DraftAttentionShape::new(
                rows,
                DRAFT_QUERY_HEADS,
                DRAFT_KV_HEADS,
                DRAFT_HEAD_DIM,
                window,
                context_rows,
            )
            .expect("valid shape");
            let q_dim = DRAFT_QUERY_HEADS * DRAFT_HEAD_DIM;
            let kv_dim = DRAFT_KV_HEADS * DRAFT_HEAD_DIM;
            let qkv_width = q_dim + 2 * kv_dim;
            let pairs = shape.rope_pairs();

            let qkv_host: Vec<f32> = (0..rows * qkv_width)
                .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03125)
                .collect();
            let q_norm_host: Vec<u16> = (0..DRAFT_HEAD_DIM)
                .map(|i| f32_to_bf16_rne_host(0.75 + (i as f32) * 0.005))
                .collect();
            let k_norm_host: Vec<u16> = (0..DRAFT_HEAD_DIM)
                .map(|i| f32_to_bf16_rne_host(1.25 - (i as f32) * 0.003))
                .collect();
            let cos_host: Vec<f32> = (0..rows * pairs)
                .map(|i| ((i as f32) * 0.07).cos())
                .collect();
            let sin_host: Vec<f32> = (0..rows * pairs)
                .map(|i| ((i as f32) * 0.07).sin())
                .collect();

            let qkv_buf = device.buffer_from_bytes(&f32_bytes(&qkv_host)).unwrap();
            let qn_buf = device.buffer_from_bytes(&u16_bytes(&q_norm_host)).unwrap();
            let kn_buf = device.buffer_from_bytes(&u16_bytes(&k_norm_host)).unwrap();
            let cos_buf = device.buffer_from_bytes(&f32_bytes(&cos_host)).unwrap();
            let sin_buf = device.buffer_from_bytes(&f32_bytes(&sin_host)).unwrap();

            let q_ref = device
                .buffer(shape.activation_bytes(DRAFT_QUERY_HEADS))
                .unwrap();
            let k_ref = device
                .buffer(shape.activation_bytes(DRAFT_KV_HEADS))
                .unwrap();
            let v_ref = device
                .buffer(shape.activation_bytes(DRAFT_KV_HEADS))
                .unwrap();
            let q_fast = device
                .buffer(shape.activation_bytes(DRAFT_QUERY_HEADS))
                .unwrap();
            let k_fast = device
                .buffer(shape.activation_bytes(DRAFT_KV_HEADS))
                .unwrap();
            let v_fast = device
                .buffer(shape.activation_bytes(DRAFT_KV_HEADS))
                .unwrap();

            let enc = device.encode().unwrap();
            encode_draft_split_qkv(
                &enc,
                shape,
                &qkv_buf,
                &qn_buf,
                &kn_buf,
                &q_ref,
                &k_ref,
                &v_ref,
                q_dim,
                q_dim + kv_dim,
            )
            .unwrap();
            encode_draft_rope(
                &enc,
                shape,
                &q_ref,
                &cos_buf,
                &sin_buf,
                &q_ref,
                DRAFT_QUERY_HEADS,
            )
            .unwrap();
            encode_draft_rope(
                &enc,
                shape,
                &k_ref,
                &cos_buf,
                &sin_buf,
                &k_ref,
                DRAFT_KV_HEADS,
            )
            .unwrap();
            encode_draft_split_qkv_rope(
                &enc,
                shape,
                &qkv_buf,
                &qn_buf,
                &kn_buf,
                &cos_buf,
                &sin_buf,
                &q_fast,
                &k_fast,
                &v_fast,
                q_dim,
                q_dim + kv_dim,
            )
            .unwrap();
            enc.finish().unwrap();

            let q_ref_v = q_ref.read_f32().unwrap();
            let q_fast_v = q_fast.read_f32().unwrap();
            let k_ref_v = k_ref.read_f32().unwrap();
            let k_fast_v = k_fast.read_f32().unwrap();
            assert!(
                max_abs_diff(&q_ref_v, &q_fast_v) <= TOLERANCE_ABS,
                "fused Q split+norm+rope diverged from unfused reference"
            );
            assert!(
                max_abs_diff(&k_ref_v, &k_fast_v) <= TOLERANCE_ABS,
                "fused K split+norm+rope diverged from unfused reference"
            );
            assert_eq!(v_ref.read_f32().unwrap(), v_fast.read_f32().unwrap());

            // Negative control: perturbing one element must exceed TOLERANCE_ABS.
            let mut perturbed = q_fast_v.clone();
            perturbed[17] += 1.0e-2;
            assert!(max_abs_diff(&q_ref_v, &perturbed) > TOLERANCE_ABS);

            // Verify fused `encode_draft_context_kv_ring_bf16` vs `context_kv` + `ring_write_bf16`
            // including wraparound across `window = 16` (`ring_pos = 14`, `rows = 5` -> slots 14,15,0,1,2).
            let ring_pos = 14u64;
            let rk_separate = device
                .buffer_from_bytes(&vec![0u8; shape.ring_bf16_bytes()])
                .unwrap();
            let rv_separate = device
                .buffer_from_bytes(&vec![0u8; shape.ring_bf16_bytes()])
                .unwrap();
            let rk_fused = device
                .buffer_from_bytes(&vec![0u8; shape.ring_bf16_bytes()])
                .unwrap();
            let rv_fused = device
                .buffer_from_bytes(&vec![0u8; shape.ring_bf16_bytes()])
                .unwrap();
            let tmp_k = device
                .buffer(shape.activation_bytes(DRAFT_KV_HEADS))
                .unwrap();
            let tmp_v = device
                .buffer(shape.activation_bytes(DRAFT_KV_HEADS))
                .unwrap();

            let enc = device.encode().unwrap();
            encode_draft_context_kv(
                &enc,
                shape,
                &kn_buf,
                &cos_buf,
                &sin_buf,
                &qkv_buf,
                &tmp_k,
                &tmp_v,
                q_dim,
                q_dim + kv_dim,
                qkv_width,
            )
            .unwrap();
            encode_draft_ring_write_bf16(
                &enc,
                shape,
                &tmp_k,
                &tmp_v,
                &rk_separate,
                &rv_separate,
                ring_pos,
            )
            .unwrap();
            encode_draft_context_kv_ring_bf16(
                &enc,
                shape,
                &kn_buf,
                &cos_buf,
                &sin_buf,
                &qkv_buf,
                &rk_fused,
                &rv_fused,
                q_dim,
                q_dim + kv_dim,
                qkv_width,
                ring_pos,
            )
            .unwrap();
            enc.finish().unwrap();

            let rk_sep_u16 = read_u16_vec(&rk_separate, window * kv_dim);
            let rk_fus_u16 = read_u16_vec(&rk_fused, window * kv_dim);
            for (&a, &b) in rk_sep_u16.iter().zip(rk_fus_u16.iter()) {
                assert!(
                    (bf16_value(a) - bf16_value(b)).abs() <= 2.0e-2,
                    "BF16 context_kv ring mismatch: {} vs {}",
                    bf16_value(a),
                    bf16_value(b)
                );
            }
            assert_eq!(
                read_u16_vec(&rv_separate, window * kv_dim),
                read_u16_vec(&rv_fused, window * kv_dim)
            );

            // Verify 2-row shared-KV BF16 `encode_draft_attention_bf16` vs widened FP32 ring reference
            // on odd `rows = 5` (`context_rows = 6`).
            let rk_bf16_host: Vec<u16> = (0..window * kv_dim)
                .map(|i| f32_to_bf16_rne_host((((i * 13 + 7) % 89) as f32 - 44.0) * 0.02))
                .collect();
            let rv_bf16_host: Vec<u16> = (0..window * kv_dim)
                .map(|i| f32_to_bf16_rne_host((((i * 29 + 5) % 83) as f32 - 41.0) * 0.02))
                .collect();
            let rk_f32_host: Vec<f32> = rk_bf16_host.iter().copied().map(bf16_value).collect();
            let rv_f32_host: Vec<f32> = rv_bf16_host.iter().copied().map(bf16_value).collect();

            let rk_bf16_buf = device.buffer_from_bytes(&u16_bytes(&rk_bf16_host)).unwrap();
            let rv_bf16_buf = device.buffer_from_bytes(&u16_bytes(&rv_bf16_host)).unwrap();
            let rk_f32_buf = device.buffer_from_bytes(&f32_bytes(&rk_f32_host)).unwrap();
            let rv_f32_buf = device.buffer_from_bytes(&f32_bytes(&rv_f32_host)).unwrap();
            let out_ref = device
                .buffer(shape.activation_bytes(DRAFT_QUERY_HEADS))
                .unwrap();
            let out_bf16 = device
                .buffer(shape.activation_bytes(DRAFT_QUERY_HEADS))
                .unwrap();

            let enc = device.encode().unwrap();
            encode_draft_attention(
                &enc,
                shape,
                &q_fast,
                &rk_f32_buf,
                &rv_f32_buf,
                &k_fast,
                &v_fast,
                &out_ref,
            )
            .unwrap();
            encode_draft_attention_bf16(
                &enc,
                shape,
                &q_fast,
                &rk_bf16_buf,
                &rv_bf16_buf,
                &k_fast,
                &v_fast,
                &out_bf16,
            )
            .unwrap();
            enc.finish().unwrap();

            let attn_diff =
                max_abs_diff(&out_ref.read_f32().unwrap(), &out_bf16.read_f32().unwrap());
            assert!(
                attn_diff <= TOLERANCE_ABS,
                "2-row shared-KV BF16 draft attention diverged from widened FP32 ring: {attn_diff}"
            );
        }

        #[test]
        fn bf16_tensor_split_draft_attention_matches_fp32_reference() {
            const TOLERANCE_ABS: f32 = 5.0e-3;
            let device = Device::open(&[DRAFT_ATTENTION_KERNEL]).expect("Metal device");
            let qheads = 32usize;
            let kheads = 8usize;
            let head_dim = 128usize;
            let window = 2048usize;
            let kv_dim = kheads * head_dim;
            let q_dim = qheads * head_dim;

            let rk_bf16_host: Vec<u16> = (0..window * kv_dim)
                .map(|i| f32_to_bf16_rne_host((((i * 13 + 7) % 89) as f32 - 44.0) * 0.025))
                .collect();
            let rv_bf16_host: Vec<u16> = (0..window * kv_dim)
                .map(|i| f32_to_bf16_rne_host((((i * 29 + 5) % 83) as f32 - 41.0) * 0.025))
                .collect();
            let rk_f32_host: Vec<f32> = rk_bf16_host.iter().copied().map(bf16_value).collect();
            let rv_f32_host: Vec<f32> = rv_bf16_host.iter().copied().map(bf16_value).collect();
            let rk_bf16_buf = device.buffer_from_bytes(&u16_bytes(&rk_bf16_host)).unwrap();
            let rv_bf16_buf = device.buffer_from_bytes(&u16_bytes(&rv_bf16_host)).unwrap();
            let rk_f32_buf = device.buffer_from_bytes(&f32_bytes(&rk_f32_host)).unwrap();
            let rv_f32_buf = device.buffer_from_bytes(&f32_bytes(&rv_f32_host)).unwrap();

            for &(rows, context_rows) in &[(1usize, 257usize), (5, 513), (7, 2048), (8, 2048)] {
                let q_host: Vec<f32> = (0..rows * q_dim)
                    .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03)
                    .collect();
                let bk_host: Vec<f32> = (0..rows * kv_dim)
                    .map(|i| (((i * 23 + 11) % 79) as f32 - 39.0) * 0.03)
                    .collect();
                let bv_host: Vec<f32> = (0..rows * kv_dim)
                    .map(|i| (((i * 31 + 19) % 73) as f32 - 36.0) * 0.03)
                    .collect();
                let q_buf = device.buffer_from_bytes(&f32_bytes(&q_host)).unwrap();
                let bk_buf = device.buffer_from_bytes(&f32_bytes(&bk_host)).unwrap();
                let bv_buf = device.buffer_from_bytes(&f32_bytes(&bv_host)).unwrap();
                let shape =
                    DraftAttentionShape::new(rows, qheads, kheads, head_dim, window, context_rows)
                        .unwrap();
                let out_ref = device.buffer(shape.activation_bytes(qheads)).unwrap();
                let out_fast = device.buffer(shape.activation_bytes(qheads)).unwrap();

                let enc = device.encode().unwrap();
                encode_draft_attention(
                    &enc,
                    shape,
                    &q_buf,
                    &rk_f32_buf,
                    &rv_f32_buf,
                    &bk_buf,
                    &bv_buf,
                    &out_ref,
                )
                .unwrap();
                encode_draft_attention_bf16(
                    &enc,
                    shape,
                    &q_buf,
                    &rk_bf16_buf,
                    &rv_bf16_buf,
                    &bk_buf,
                    &bv_buf,
                    &out_fast,
                )
                .unwrap();
                enc.finish().unwrap();

                let diff =
                    max_abs_diff(&out_ref.read_f32().unwrap(), &out_fast.read_f32().unwrap());
                assert!(
                    diff <= TOLERANCE_ABS,
                    "tensor split draft attention diverged at rows={rows} context={context_rows}: {diff}"
                );
            }
        }

        #[test]
        fn gqa8_and_causal_bf16_draft_attention_matches_fp64_reference() {
            // Exact FP64 CPU reference for arbitrary GQA ratios and causal/non-causal blocks.
            const TOLERANCE_ABS: f32 = 2.0e-4;
            let device = Device::open(&[DRAFT_ATTENTION_KERNEL]).expect("Metal device");
            let head_dim = 128usize;
            let window = 64usize;
            let scale = (head_dim as f64).sqrt().recip();

            for &(qheads, kheads) in &[(16usize, 2usize), (8, 4)] {
                let repeat = qheads / kheads;
                let kv_dim = kheads * head_dim;
                let q_dim = qheads * head_dim;
                let rk_bf16_host: Vec<u16> = (0..window * kv_dim)
                    .map(|i| f32_to_bf16_rne_host((((i * 13 + 7) % 89) as f32 - 44.0) * 0.025))
                    .collect();
                let rv_bf16_host: Vec<u16> = (0..window * kv_dim)
                    .map(|i| f32_to_bf16_rne_host((((i * 29 + 5) % 83) as f32 - 41.0) * 0.025))
                    .collect();
                let rk_f32_host: Vec<f32> = rk_bf16_host.iter().copied().map(bf16_value).collect();
                let rv_f32_host: Vec<f32> = rv_bf16_host.iter().copied().map(bf16_value).collect();
                let rk_bf16_buf = device.buffer_from_bytes(&u16_bytes(&rk_bf16_host)).unwrap();
                let rv_bf16_buf = device.buffer_from_bytes(&u16_bytes(&rv_bf16_host)).unwrap();

                for &(rows, context_rows) in &[(7usize, 0usize), (8, 19)] {
                    let q_host: Vec<f32> = (0..rows * q_dim)
                        .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03)
                        .collect();
                    let bk_host: Vec<f32> = (0..rows * kv_dim)
                        .map(|i| (((i * 23 + 11) % 79) as f32 - 39.0) * 0.03)
                        .collect();
                    let bv_host: Vec<f32> = (0..rows * kv_dim)
                        .map(|i| (((i * 31 + 19) % 73) as f32 - 36.0) * 0.03)
                        .collect();
                    let q_buf = device.buffer_from_bytes(&f32_bytes(&q_host)).unwrap();
                    let bk_buf = device.buffer_from_bytes(&f32_bytes(&bk_host)).unwrap();
                    let bv_buf = device.buffer_from_bytes(&f32_bytes(&bv_host)).unwrap();

                    for causal in [false, true] {
                        let shape = DraftAttentionShape::new(
                            rows,
                            qheads,
                            kheads,
                            head_dim,
                            window,
                            context_rows,
                        )
                        .unwrap()
                        .with_causal(causal);
                        let out_buf = device.buffer(shape.activation_bytes(qheads)).unwrap();
                        let enc = device.encode().unwrap();
                        encode_draft_attention_bf16(
                            &enc,
                            shape,
                            &q_buf,
                            &rk_bf16_buf,
                            &rv_bf16_buf,
                            &bk_buf,
                            &bv_buf,
                            &out_buf,
                        )
                        .unwrap();
                        enc.finish().unwrap();
                        let gpu = out_buf.read_f32().unwrap();

                        let mut cpu = vec![0.0f32; rows * q_dim];
                        for r in 0..rows {
                            let vis = if causal {
                                context_rows + r + 1
                            } else {
                                context_rows + rows
                            };
                            for h in 0..qheads {
                                let kvh = h / repeat;
                                let q_slice = &q_host[(r * qheads + h) * head_dim..][..head_dim];
                                let mut scores = Vec::with_capacity(vis);
                                let mut max_s = f64::NEG_INFINITY;
                                for j in 0..vis {
                                    let k_slice = if j < context_rows {
                                        &rk_f32_host[(j * kheads + kvh) * head_dim..][..head_dim]
                                    } else {
                                        &bk_host[((j - context_rows) * kheads + kvh) * head_dim..]
                                            [..head_dim]
                                    };
                                    let dot: f64 = q_slice
                                        .iter()
                                        .zip(k_slice.iter())
                                        .map(|(&a, &b)| (a as f64) * (b as f64))
                                        .sum();
                                    let s = dot * scale;
                                    if s > max_s {
                                        max_s = s;
                                    }
                                    scores.push(s);
                                }
                                let mut acc = vec![0.0f64; head_dim];
                                let mut den = 0.0f64;
                                for (j, &s) in scores.iter().enumerate() {
                                    let w = (s - max_s).exp();
                                    den += w;
                                    let v_slice = if j < context_rows {
                                        &rv_f32_host[(j * kheads + kvh) * head_dim..][..head_dim]
                                    } else {
                                        &bv_host[((j - context_rows) * kheads + kvh) * head_dim..]
                                            [..head_dim]
                                    };
                                    for d in 0..head_dim {
                                        acc[d] += w * (v_slice[d] as f64);
                                    }
                                }
                                let out_slice = &mut cpu[(r * qheads + h) * head_dim..][..head_dim];
                                for d in 0..head_dim {
                                    out_slice[d] = (acc[d] / den) as f32;
                                }
                            }
                        }

                        let diff = max_abs_diff(&cpu, &gpu);
                        assert!(
                            diff <= TOLERANCE_ABS,
                            "GQA ({qheads},{kheads}) rows={rows} ctx={context_rows} causal={causal} diff={diff}"
                        );
                    }
                }
            }
        }

        #[test]
        fn gqa8_causal_bf16_tensor_split_draft_attention_matches_fp64_reference() {
            // BF16 Q/K/V MMA tolerance vs FP64 CPU reference for Apple10 Metal 4 TensorOps
            // Split-KV draft attention (`gqa = 8` and `gqa = 4`, `causal = true/false`,
            // aligned and unaligned `context_rows >= 256`).
            const TOLERANCE_ABS: f32 = 8.0e-3;
            let device = Device::open(&[
                DRAFT_ATTENTION_KERNEL,
                DRAFT_ATTENTION_BF16_TENSOR_GQA4_SPLIT_HD128_KERNEL,
                DRAFT_ATTENTION_SPLIT_REDUCE_HD128_KERNEL,
            ])
            .expect("Metal device");
            let head_dim = 128usize;
            let window = 544usize;
            let scale = (head_dim as f64).sqrt().recip();

            for &(qheads, kheads) in &[(16usize, 2usize), (8, 2)] {
                let repeat = qheads / kheads;
                let kv_dim = kheads * head_dim;
                let q_dim = qheads * head_dim;
                let rk_bf16_host: Vec<u16> = (0..window * kv_dim)
                    .map(|i| f32_to_bf16_rne_host((((i * 13 + 7) % 89) as f32 - 44.0) * 0.025))
                    .collect();
                let rv_bf16_host: Vec<u16> = (0..window * kv_dim)
                    .map(|i| f32_to_bf16_rne_host((((i * 29 + 5) % 83) as f32 - 41.0) * 0.025))
                    .collect();
                let rk_f32_host: Vec<f32> = rk_bf16_host.iter().copied().map(bf16_value).collect();
                let rv_f32_host: Vec<f32> = rv_bf16_host.iter().copied().map(bf16_value).collect();
                let rk_bf16_buf = device.buffer_from_bytes(&u16_bytes(&rk_bf16_host)).unwrap();
                let rv_bf16_buf = device.buffer_from_bytes(&u16_bytes(&rv_bf16_host)).unwrap();

                for &(rows, context_rows) in &[(8usize, 512usize), (8, 517), (5, 511)] {
                    let q_host: Vec<f32> = (0..rows * q_dim)
                        .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03)
                        .collect();
                    let bk_host: Vec<f32> = (0..rows * kv_dim)
                        .map(|i| (((i * 23 + 11) % 79) as f32 - 39.0) * 0.03)
                        .collect();
                    let bv_host: Vec<f32> = (0..rows * kv_dim)
                        .map(|i| (((i * 31 + 19) % 73) as f32 - 36.0) * 0.03)
                        .collect();
                    let q_buf = device.buffer_from_bytes(&f32_bytes(&q_host)).unwrap();
                    let bk_buf = device.buffer_from_bytes(&f32_bytes(&bk_host)).unwrap();
                    let bv_buf = device.buffer_from_bytes(&f32_bytes(&bv_host)).unwrap();

                    for causal in [false, true] {
                        let shape = DraftAttentionShape::new(
                            rows,
                            qheads,
                            kheads,
                            head_dim,
                            window,
                            context_rows,
                        )
                        .unwrap()
                        .with_causal(causal);
                        let out_buf = device.buffer(shape.activation_bytes(qheads)).unwrap();
                        let enc = device.encode().unwrap();
                        encode_draft_attention_bf16(
                            &enc,
                            shape,
                            &q_buf,
                            &rk_bf16_buf,
                            &rv_bf16_buf,
                            &bk_buf,
                            &bv_buf,
                            &out_buf,
                        )
                        .unwrap();
                        enc.finish().unwrap();
                        let gpu = out_buf.read_f32().unwrap();

                        let mut cpu = vec![0.0f32; rows * q_dim];
                        for r in 0..rows {
                            let vis = if causal {
                                context_rows + r + 1
                            } else {
                                context_rows + rows
                            };
                            for h in 0..qheads {
                                let kvh = h / repeat;
                                let q_slice = &q_host[(r * qheads + h) * head_dim..][..head_dim];
                                let mut scores = Vec::with_capacity(vis);
                                let mut max_s = f64::NEG_INFINITY;
                                for j in 0..vis {
                                    let k_slice = if j < context_rows {
                                        &rk_f32_host[(j * kheads + kvh) * head_dim..][..head_dim]
                                    } else {
                                        &bk_host[((j - context_rows) * kheads + kvh) * head_dim..]
                                            [..head_dim]
                                    };
                                    let dot: f64 = q_slice
                                        .iter()
                                        .zip(k_slice.iter())
                                        .map(|(&a, &b)| (a as f64) * (b as f64))
                                        .sum();
                                    let s = dot * scale;
                                    if s > max_s {
                                        max_s = s;
                                    }
                                    scores.push(s);
                                }
                                let mut acc = vec![0.0f64; head_dim];
                                let mut den = 0.0f64;
                                for (j, &s) in scores.iter().enumerate() {
                                    let w = (s - max_s).exp();
                                    den += w;
                                    let v_slice = if j < context_rows {
                                        &rv_f32_host[(j * kheads + kvh) * head_dim..][..head_dim]
                                    } else {
                                        &bv_host[((j - context_rows) * kheads + kvh) * head_dim..]
                                            [..head_dim]
                                    };
                                    for d in 0..head_dim {
                                        acc[d] += w * (v_slice[d] as f64);
                                    }
                                }
                                let out_slice = &mut cpu[(r * qheads + h) * head_dim..][..head_dim];
                                for d in 0..head_dim {
                                    out_slice[d] = (acc[d] / den) as f32;
                                }
                            }
                        }

                        let diff = max_abs_diff(&cpu, &gpu);
                        assert!(
                            diff <= TOLERANCE_ABS,
                            "tensor split GQA ({qheads},{kheads}) rows={rows} ctx={context_rows} causal={causal} diff={diff}"
                        );
                    }
                }
            }
        }

        #[test]
        fn bf16_matmul_mma_m16_matches_cpu_reference_across_c2_shapes() {
            const TOLERANCE_REL: f32 = 1.0e-3;
            let device = Device::open(&[BF16_KERNEL, BF16_MMA_M16_KERNEL]).expect("Metal device");

            for &(rows, in_f, out_f, out_offset, out_stride) in &[
                (9usize, 128usize, 64usize, 0usize, 64usize),
                (10, 256, 48, 0, 48),
                (12, 512, 37, 0, 37),
                (15, 256, 80, 16, 128),
                (16, 1024, 128, 0, 128),
                (17, 128, 32, 0, 32),
            ] {
                let shape = Bf16Shape::new(rows, in_f, out_f).unwrap();
                let x_host: Vec<f32> = (0..rows * in_f)
                    .map(|i| (((i * 19 + 7) % 101) as f32 - 50.0) * 0.025)
                    .collect();
                let w_host: Vec<u16> = (0..out_f * in_f)
                    .map(|i| f32_to_bf16_rne_host((((i * 23 + 11) % 89) as f32 - 44.0) * 0.02))
                    .collect();
                let x_buf = device.buffer_from_bytes(&f32_bytes(&x_host)).unwrap();
                let w_buf = device.buffer_from_bytes(&u16_bytes(&w_host)).unwrap();
                let out_elems = (rows - 1) * out_stride + out_offset + out_f;
                let out_direct = device.buffer_from_bytes(&vec![0u8; out_elems * 4]).unwrap();
                let out_routed = device.buffer_from_bytes(&vec![0u8; out_elems * 4]).unwrap();

                let enc = device.encode().unwrap();
                encode_bf16_matmul_mma_m16_strided(
                    &enc,
                    shape,
                    &x_buf,
                    &w_buf,
                    &out_direct,
                    out_offset,
                    out_stride,
                )
                .unwrap();
                encode_bf16_matmul_strided(
                    &enc,
                    shape,
                    &x_buf,
                    &w_buf,
                    &out_routed,
                    out_offset,
                    out_stride,
                )
                .unwrap();
                enc.finish().unwrap();

                let got_direct = out_direct.read_f32().unwrap();
                let got_routed = out_routed.read_f32().unwrap();
                assert_eq!(
                    got_direct, got_routed,
                    "encode_bf16_matmul_strided must route rows={rows} to bf16_matmul_mma_m16"
                );
                for r in 0..rows {
                    for n in 0..out_f {
                        let want = bf16_dot(&x_host, &w_host, &shape, r, n);
                        let actual = got_direct[r * out_stride + out_offset + n];
                        let tol = TOLERANCE_REL * want.abs().max(1.0);
                        assert!(
                            (actual - want).abs() <= tol,
                            "bf16_matmul_mma_m16 ({rows}x{in_f}x{out_f}) r={r} n={n}: got {actual}, want {want}"
                        );
                    }
                }
            }
        }

        #[test]
        fn draft_context_kv_ring_bf16_pair_matches_single_lane_ring_writes_bit_exact() {
            let device = Device::open(&[CONTEXT_KV_KERNEL, CONTEXT_KV_RING_BF16_PAIR_KERNEL])
                .expect("Metal device");
            let qheads = 16usize;
            let kheads = 4usize;
            let head_dim = 128usize;
            let q_dim = qheads * head_dim;
            let kv_dim = kheads * head_dim;
            let qkv_width = q_dim + 2 * kv_dim;
            let pairs = head_dim / 2;
            let rows0 = 5usize;
            let rows1 = 7usize;
            let total_rows = rows0 + rows1;
            let window0 = 16usize;
            let window1 = 24usize;
            let ring_pos0 = 13u64;
            let ring_pos1 = 21u64;

            let qkv_host: Vec<f32> = (0..total_rows * qkv_width)
                .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03)
                .collect();
            let kn_host: Vec<u16> = (0..head_dim)
                .map(|i| f32_to_bf16_rne_host(0.75 + (i as f32) * 0.005))
                .collect();
            let cos_host: Vec<f32> = (0..total_rows * pairs)
                .map(|i| ((i as f32) * 0.037).cos())
                .collect();
            let sin_host: Vec<f32> = (0..total_rows * pairs)
                .map(|i| ((i as f32) * 0.037).sin())
                .collect();

            let qkv_buf = device.buffer_from_bytes(&f32_bytes(&qkv_host)).unwrap();
            let kn_buf = device.buffer_from_bytes(&u16_bytes(&kn_host)).unwrap();
            let cos_buf = device.buffer_from_bytes(&f32_bytes(&cos_host)).unwrap();
            let sin_buf = device.buffer_from_bytes(&f32_bytes(&sin_host)).unwrap();

            let shape0 =
                DraftAttentionShape::new(rows0, qheads, kheads, head_dim, window0, 0).unwrap();
            let shape1 =
                DraftAttentionShape::new(rows1, qheads, kheads, head_dim, window1, 0).unwrap();

            let rk0_ref = device
                .buffer_from_bytes(&vec![0u8; shape0.ring_bf16_bytes()])
                .unwrap();
            let rv0_ref = device
                .buffer_from_bytes(&vec![0u8; shape0.ring_bf16_bytes()])
                .unwrap();
            let rk1_ref = device
                .buffer_from_bytes(&vec![0u8; shape1.ring_bf16_bytes()])
                .unwrap();
            let rv1_ref = device
                .buffer_from_bytes(&vec![0u8; shape1.ring_bf16_bytes()])
                .unwrap();

            let rk0_pair = device
                .buffer_from_bytes(&vec![0u8; shape0.ring_bf16_bytes()])
                .unwrap();
            let rv0_pair = device
                .buffer_from_bytes(&vec![0u8; shape0.ring_bf16_bytes()])
                .unwrap();
            let rk1_pair = device
                .buffer_from_bytes(&vec![0u8; shape1.ring_bf16_bytes()])
                .unwrap();
            let rv1_pair = device
                .buffer_from_bytes(&vec![0u8; shape1.ring_bf16_bytes()])
                .unwrap();

            let qkv0 = device
                .buffer_view(&qkv_buf, 0, rows0 * qkv_width * 4)
                .unwrap();
            let qkv1 = device
                .buffer_view(&qkv_buf, rows0 * qkv_width * 4, rows1 * qkv_width * 4)
                .unwrap();
            let cos0 = device.buffer_view(&cos_buf, 0, rows0 * pairs * 4).unwrap();
            let cos1 = device
                .buffer_view(&cos_buf, rows0 * pairs * 4, rows1 * pairs * 4)
                .unwrap();
            let sin0 = device.buffer_view(&sin_buf, 0, rows0 * pairs * 4).unwrap();
            let sin1 = device
                .buffer_view(&sin_buf, rows0 * pairs * 4, rows1 * pairs * 4)
                .unwrap();

            let enc = device.encode().unwrap();
            encode_draft_context_kv_ring_bf16(
                &enc,
                shape0,
                &kn_buf,
                &cos0,
                &sin0,
                &qkv0,
                &rk0_ref,
                &rv0_ref,
                q_dim,
                q_dim + kv_dim,
                qkv_width,
                ring_pos0,
            )
            .unwrap();
            encode_draft_context_kv_ring_bf16(
                &enc,
                shape1,
                &kn_buf,
                &cos1,
                &sin1,
                &qkv1,
                &rk1_ref,
                &rv1_ref,
                q_dim,
                q_dim + kv_dim,
                qkv_width,
                ring_pos1,
            )
            .unwrap();
            encode_draft_context_kv_ring_bf16_pair(
                &enc,
                shape0,
                shape1,
                &kn_buf,
                &cos_buf,
                &sin_buf,
                &qkv_buf,
                &rk0_pair,
                &rv0_pair,
                &rk1_pair,
                &rv1_pair,
                q_dim,
                q_dim + kv_dim,
                qkv_width,
                ring_pos0,
                ring_pos1,
            )
            .unwrap();
            enc.finish().unwrap();

            assert_eq!(
                read_u16_vec(&rk0_ref, window0 * kv_dim),
                read_u16_vec(&rk0_pair, window0 * kv_dim)
            );
            assert_eq!(
                read_u16_vec(&rv0_ref, window0 * kv_dim),
                read_u16_vec(&rv0_pair, window0 * kv_dim)
            );
            assert_eq!(
                read_u16_vec(&rk1_ref, window1 * kv_dim),
                read_u16_vec(&rk1_pair, window1 * kv_dim)
            );
            assert_eq!(
                read_u16_vec(&rv1_ref, window1 * kv_dim),
                read_u16_vec(&rv1_pair, window1 * kv_dim)
            );
        }

        #[test]
        fn fused_norm_and_conv_f16_rowsums_match_standalone_skinny_conversion() {
            const TOLERANCE_ABS: f32 = 2.0e-4;
            let device = Device::open(TEST_KERNELS).expect("Metal device");
            // Width 192 = 3 * 64 (`g64_count = 3`, non-multiple of 4) exercises simdgroup tail safety!
            let hidden = 192usize;
            let rows = 5usize;
            let padded_rows = 8usize;
            let x_host: Vec<f32> = (0..rows * hidden)
                .map(|i| (((i * 19 + 11) % 101) as f32 - 50.0) * 0.05)
                .collect();
            let w_host: Vec<u16> = (0..hidden)
                .map(|i| f32_to_bf16_rne_host(0.8 + (i as f32) * 0.002))
                .collect();
            let x_buf = device.buffer_from_bytes(&f32_bytes(&x_host)).unwrap();
            let w_buf = device.buffer_from_bytes(&u16_bytes(&w_host)).unwrap();
            let out_ref = device.buffer(rows * hidden * 4).unwrap();
            let out_fused = device.buffer(rows * hidden * 4).unwrap();
            let half_bytes = padded_rows * hidden * 2;
            let sums_bytes = (hidden / 64) * 16 * 4;
            let half_ref = device.buffer_from_bytes(&vec![0xFFu8; half_bytes]).unwrap();
            let sums_ref = device.buffer_from_bytes(&vec![0xFFu8; sums_bytes]).unwrap();
            let half_fused = device.buffer_from_bytes(&vec![0xAAu8; half_bytes]).unwrap();
            let sums_fused = device.buffer_from_bytes(&vec![0xAAu8; sums_bytes]).unwrap();

            let enc = device.encode().unwrap();
            encode_rmsnorm(&enc, &w_buf, &x_buf, &out_ref, hidden, rows).unwrap();
            crate::nn::encode_skinny_f32_to_f16_rowsums(
                &enc, rows, hidden, &out_ref, &half_ref, &sums_ref,
            )
            .unwrap();
            encode_rmsnorm_to_f16_rowsums(
                &enc,
                &w_buf,
                &x_buf,
                &out_fused,
                &half_fused,
                &sums_fused,
                hidden,
                rows,
                padded_rows,
                true,
            )
            .unwrap();
            enc.finish().unwrap();

            assert!(
                max_abs_diff(&out_ref.read_f32().unwrap(), &out_fused.read_f32().unwrap()) <= 1e-5
            );
            assert_eq!(
                read_u16_vec(&half_ref, padded_rows * hidden),
                read_u16_vec(&half_fused, padded_rows * hidden)
            );
            assert!(
                max_abs_diff(
                    &sums_ref.read_f32().unwrap(),
                    &sums_fused.read_f32().unwrap()
                ) <= TOLERANCE_ABS
            );

            // Fused `encode_conv_stage_to_f16_rowsums` vs `encode_conv_stage` + `skinny_f32_to_f16_rowsums`.
            let cshape = ConvShape::checkpoint(rows, hidden, 0).unwrap();
            let base_host: Vec<u16> = (0..cshape.base_bytes() / 2)
                .map(|i| f32_to_bf16_rne_host((((i * 7 + 3) % 31) as f32 - 15.0) * 0.04))
                .collect();
            let dyn_host: Vec<f32> = (0..cshape.dynamic_bytes() / 4)
                .map(|i| (((i * 11 + 5) % 29) as f32 - 14.0) * 0.03)
                .collect();
            let base_buf = device.buffer_from_bytes(&u16_bytes(&base_host)).unwrap();
            let dyn_buf = device.buffer_from_bytes(&f32_bytes(&dyn_host)).unwrap();
            let conv_ref = device.buffer(rows * hidden * 4).unwrap();
            let conv_fused = device.buffer(rows * hidden * 4).unwrap();
            let chalf_ref = device.buffer(half_bytes).unwrap();
            let csums_ref = device.buffer(sums_bytes).unwrap();
            let chalf_fused = device.buffer(half_bytes).unwrap();
            let csums_fused = device.buffer(sums_bytes).unwrap();

            let enc = device.encode().unwrap();
            encode_conv_stage(
                &enc,
                cshape,
                ConvBuffers {
                    input: &out_ref,
                    base: &base_buf,
                    dynamic: &dyn_buf,
                    residual: &x_buf,
                    output: &conv_ref,
                },
            )
            .unwrap();
            crate::nn::encode_skinny_f32_to_f16_rowsums(
                &enc, rows, hidden, &conv_ref, &chalf_ref, &csums_ref,
            )
            .unwrap();
            encode_conv_stage_to_f16_rowsums(
                &enc,
                cshape,
                0,
                ConvBuffers {
                    input: &out_ref,
                    base: &base_buf,
                    dynamic: &dyn_buf,
                    residual: &x_buf,
                    output: &conv_fused,
                },
                &chalf_fused,
                &csums_fused,
                padded_rows,
                true,
            )
            .unwrap();
            enc.finish().unwrap();

            assert!(
                max_abs_diff(
                    &conv_ref.read_f32().unwrap(),
                    &conv_fused.read_f32().unwrap()
                ) <= 1e-5
            );
            assert_eq!(
                read_u16_vec(&chalf_ref, padded_rows * hidden),
                read_u16_vec(&chalf_fused, padded_rows * hidden)
            );
            assert!(
                max_abs_diff(
                    &csums_ref.read_f32().unwrap(),
                    &csums_fused.read_f32().unwrap()
                ) <= TOLERANCE_ABS
            );
        }

        #[test]
        fn single_barrier_select_candidates_handles_adversarial_lane_refill_and_softcap_walk() {
            let device = Device::open(TEST_KERNELS).expect("Metal device");
            let vocab = 8192usize;
            let positions = 3usize;
            let top_k = 16usize;
            let geom = SelectGeometry::new(positions, top_k, 32, vocab).unwrap();

            // Place all 16 winning logits onto lane 0's `float4` stride (`q = k * 512`) so
            // lane 0 must exhaust its top-4 register cache 4 times in a row!
            let mut logits = vec![-5.0f32; positions * vocab];
            let mut expected_ids = Vec::new();
            for p in 0..positions {
                let mut row_pairs: Vec<(f32, u32)> = Vec::new();
                for k in 0..10usize {
                    let q = k * SELECT_CANDIDATE_LANES;
                    for c in 0..2usize {
                        let idx = q * 4 + c;
                        if idx < vocab {
                            let val = 100.0 - (k * 2 + c) as f32 * 0.5 + (p as f32);
                            logits[p * vocab + idx] = val;
                        }
                    }
                }
                for (id, &v) in logits[p * vocab..(p + 1) * vocab].iter().enumerate() {
                    row_pairs.push((v, id as u32));
                }
                row_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                expected_ids.extend(row_pairs.iter().take(top_k).map(|x| x.1));
            }

            let logits_buf = device.buffer_from_bytes(&f32_bytes(&logits)).unwrap();
            let ids_buf = device.buffer(geom.ids_bytes()).unwrap();
            let unary_buf = device.buffer(geom.unary_bytes()).unwrap();

            let enc = device.encode().unwrap();
            encode_select_candidates(&enc, geom, &logits_buf, &ids_buf, &unary_buf).unwrap();
            enc.finish().unwrap();

            assert_eq!(
                ids_buf.read_u32().unwrap(),
                expected_ids,
                "single-barrier top-16 must refill accurately when >4 winners hit one lane"
            );

            // Verify GPU `encode_select_walk_configured` softcap (`BeforeCorrection` and
            // `AfterCorrection`) + `cumulative_gate` against exact CPU float32 reference.
            let cand_ids: Vec<u32> = (0..positions * top_k).map(|i| (i + 10) as u32).collect();
            let unary: Vec<f32> = (0..positions * top_k)
                .map(|i| {
                    let c = i % top_k;
                    // Candidate 0 has huge unary (60.0 -> saturates softcap 30.0) and negative pair;
                    // candidate 1 has moderate unary (25.0) + positive pair (8.0) so softcap flips winner!
                    if c == 0 {
                        60.0
                    } else if c == 1 {
                        25.0
                    } else {
                        -10.0 - c as f32
                    }
                })
                .collect();
            let mut pairs = vec![0.0f32; positions * top_k * top_k];
            for p in 0..positions {
                for pred in 0..top_k {
                    pairs[(p * top_k + pred) * top_k] = -1.0;
                    pairs[(p * top_k + pred) * top_k + 1] = 8.0;
                }
            }
            let ids_b = device.buffer_from_bytes(&u32_bytes(&cand_ids)).unwrap();
            let unary_b = device.buffer_from_bytes(&f32_bytes(&unary)).unwrap();
            let pairs_b = device.buffer_from_bytes(&f32_bytes(&pairs)).unwrap();
            let tok_plain = device.buffer(geom.tokens_bytes()).unwrap();
            let conf_plain = device.buffer(geom.tokens_bytes()).unwrap();
            let cnt_plain = device.buffer(4).unwrap();
            let tok_cap = device.buffer(geom.tokens_bytes()).unwrap();
            let conf_cap = device.buffer(geom.tokens_bytes()).unwrap();
            let cnt_cap = device.buffer(4).unwrap();

            let tok_noncum = device.buffer(geom.tokens_bytes()).unwrap();
            let conf_noncum = device.buffer(geom.tokens_bytes()).unwrap();
            let cnt_noncum = device.buffer(4).unwrap();

            let enc = device.encode().unwrap();
            encode_select_walk(
                &enc,
                geom,
                &ids_b,
                &unary_b,
                &pairs_b,
                &tok_plain,
                &conf_plain,
                &cnt_plain,
                WalkGate::OFF,
            )
            .unwrap();
            // With softcap = 30.0 (`BeforeCorrection`):
            // cand 0: 30 * tanh(2.0) - 1.0 = 28.92 - 1.0 = 27.92
            // cand 1: 30 * tanh(25/30) + 8.0 = 20.47 + 8.0 = 28.47 -> cand 1 wins!
            // Single-step confidence is sigmoid(28.47 - 27.92) ~ 0.634 (>= 0.50 at every step),
            // whereas cumulative confidence is 0.634^1 = 0.634, 0.634^2 = 0.402 (< 0.50 -> stops at 1)!
            encode_select_walk_configured(
                &enc,
                geom,
                &ids_b,
                &unary_b,
                &pairs_b,
                &tok_noncum,
                &conf_noncum,
                &cnt_noncum,
                WalkGate::stopping_at(0.50),
                Some(30.0),
                0,
                false,
            )
            .unwrap();
            encode_select_walk_configured(
                &enc,
                geom,
                &ids_b,
                &unary_b,
                &pairs_b,
                &tok_cap,
                &conf_cap,
                &cnt_cap,
                WalkGate::stopping_at(0.50),
                Some(30.0),
                0,
                true,
            )
            .unwrap();
            enc.finish().unwrap();

            let plain_toks = tok_plain.read_u32().unwrap();
            let cap_toks = tok_cap.read_u32().unwrap();
            let noncum_cnt = cnt_noncum.read_u32().unwrap()[0] as usize;
            let cap_cnt = cnt_cap.read_u32().unwrap()[0] as usize;
            let cap_conf = conf_cap.read_f32().unwrap();
            assert_eq!(plain_toks[0], cand_ids[0], "unsoftcapped picks candidate 0");
            assert_eq!(cap_toks[0], cand_ids[1], "softcapped picks candidate 1");
            assert_eq!(
                noncum_cnt, 3,
                "non-cumulative gate at 0.50 keeps all 3 steps"
            );
            assert_eq!(
                cap_cnt, 1,
                "cumulative confidence gate must truncate at position 1"
            );
            assert!(cap_conf[0] > 0.50 && cap_conf[1] < 0.50);
        }

        #[test]
        fn select_candidates_top32_fast_path_matches_cpu_reference() {
            let device = Device::open(TEST_KERNELS).expect("Metal device");
            // Large unaligned vocab (131_075) + 262_144 vocab across keep = 8, 16, 24, 32,
            // exercising exact ties, -inf, NaN, and adversarial same-lane refill (>8 winners).
            for &(vocab, positions, top_k) in &[
                (262_144usize, 2usize, 32usize),
                (131_075usize, 3usize, 24usize),
                (131_075usize, 2usize, 16usize),
                (65_539usize, 2usize, 8usize),
            ] {
                let geom = SelectGeometry::new(positions, top_k, 256, vocab).unwrap();
                let mut logits: Vec<f32> = (0..positions * vocab)
                    .map(|i| {
                        let v =
                            ((i.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)) >> 16) as u16;
                        (f32::from(v) / 65535.0) * 20.0 - 15.0
                    })
                    .collect();

                // Position 0: exact ties + NaN + -inf.
                if vocab > 10_000 {
                    logits[9001] = 42.0;
                    logits[123] = 42.0;
                    logits[5000] = 42.0;
                    logits[77] = f32::NAN;
                    logits[88] = f32::NEG_INFINITY;
                }
                // Position 1: adversarial >8 winners in lane 3 (`idx % 512 == 3` or `float4` lane 0).
                if positions > 1 && vocab > 12 * SELECT_CANDIDATE_LANES * 4 {
                    for k in 0..11usize {
                        let idx = k * SELECT_CANDIDATE_LANES * 4;
                        logits[vocab + idx] = 200.0 - (k as f32) * 0.25;
                    }
                }
                // Position 2: mostly -inf with 3 finite entries and 1 NaN.
                if positions > 2 {
                    for v in 0..vocab {
                        logits[2 * vocab + v] = f32::NEG_INFINITY;
                    }
                    logits[2 * vocab + 11] = f32::NAN;
                    logits[2 * vocab + 4_444] = -2.5;
                    logits[2 * vocab + 1_111] = -2.5;
                    logits[2 * vocab + 2_222] = -9.0;
                }

                let logits_buf = device.buffer_from_bytes(&f32_bytes(&logits)).unwrap();
                let ids_buf = device.buffer(geom.ids_bytes()).unwrap();
                let unary_buf = device.buffer(geom.unary_bytes()).unwrap();

                let enc = device.encode().unwrap();
                encode_select_candidates(&enc, geom, &logits_buf, &ids_buf, &unary_buf).unwrap();
                enc.finish().unwrap();

                let got_ids = ids_buf.read_u32().unwrap();
                let got_unary = unary_buf.read_f32().unwrap();

                for p in 0..positions {
                    let mut pairs: Vec<(usize, f32)> = logits[p * vocab..(p + 1) * vocab]
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|(_, v)| !v.is_nan())
                        .collect();
                    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

                    for k in 0..top_k {
                        let (want_id, want_score) = pairs
                            .get(k)
                            .map(|&(id, val)| (id as u32, val))
                            .unwrap_or((vocab as u32, f32::NEG_INFINITY));
                        assert_eq!(
                            got_ids[p * top_k + k],
                            want_id,
                            "vocab={vocab} top_k={top_k} pos={p} rank={k} id mismatch"
                        );
                        assert_eq!(
                            got_unary[p * top_k + k].to_bits(),
                            want_score.to_bits(),
                            "vocab={vocab} top_k={top_k} pos={p} rank={k} score mismatch"
                        );
                    }
                }
            }
        }

        #[test]
        fn select_edges_rank256_fast_path_matches_cpu_reference() {
            const TOL_REL: f32 = 1.0e-5;
            let device = Device::open(TEST_KERNELS).expect("Metal device");
            let rank = 256usize;
            let vocab = 1_024usize;
            let positions = 4usize;
            let block = positions + 1;

            let pred_cb: Vec<u16> = (0..vocab * rank)
                .map(|i| f32_to_bf16_rne_host((((i * 17 + 5) % 97) as f32 - 48.0) * 0.02))
                .collect();
            let succ_cb: Vec<u16> = (0..vocab * rank)
                .map(|i| f32_to_bf16_rne_host((((i * 29 + 11) % 89) as f32 - 44.0) * 0.02))
                .collect();
            let pred_buf = device.buffer_from_bytes(&u16_bytes(&pred_cb)).unwrap();
            let succ_buf = device.buffer_from_bytes(&u16_bytes(&succ_cb)).unwrap();

            for &candidates in &[8usize, 16, 24, 32, 64] {
                let geom = SelectGeometry::new(positions, candidates, rank, vocab).unwrap();
                let ids: Vec<u32> = (0..positions * candidates)
                    .map(|i| ((i * 37 + 13) % vocab) as u32)
                    .collect();
                let anchor_tokens: Vec<u32> =
                    (0..block).map(|i| ((i * 53 + 7) % vocab) as u32).collect();
                let unary = vec![0.0f32; positions * candidates];
                let hidden: Vec<f32> = (0..block * rank)
                    .map(|i| (((i * 13 + 3) % 79) as f32 - 39.0) * 0.03)
                    .collect();

                let ids_buf = device.buffer_from_bytes(&u32_bytes(&ids)).unwrap();
                let anchor_buf = device
                    .buffer_from_bytes(&u32_bytes(&anchor_tokens))
                    .unwrap();
                let unary_buf = device.buffer_from_bytes(&f32_bytes(&unary)).unwrap();
                let pairs_buf = device.buffer(geom.pairs_bytes()).unwrap();
                let hidden_buf = device.buffer_from_bytes(&f32_bytes(&hidden)).unwrap();

                let enc = device.encode().unwrap();
                encode_select_edges(
                    &enc,
                    geom,
                    &ids_buf,
                    &anchor_buf,
                    &unary_buf,
                    &pairs_buf,
                    &hidden_buf,
                    &pred_buf,
                    &succ_buf,
                )
                .unwrap();
                enc.finish().unwrap();

                let got_pairs = pairs_buf.read_f32().unwrap();
                for p in 0..positions {
                    let h_row = &hidden[(p + 1) * rank..(p + 2) * rank];
                    let table =
                        &got_pairs[p * candidates * candidates..(p + 1) * candidates * candidates];
                    for pred_i in 0..candidates {
                        let pred_tok = if p == 0 {
                            anchor_tokens[0] as usize
                        } else {
                            ids[(p - 1) * candidates + pred_i] as usize
                        };
                        for cand_j in 0..candidates {
                            let cand_tok = ids[p * candidates + cand_j] as usize;
                            let want =
                                select_edge(&pred_cb, &succ_cb, rank, pred_tok, cand_tok, h_row);
                            let got = table[pred_i * candidates + cand_j];
                            let tol = TOL_REL * want.abs().max(1.0);
                            assert!(
                                (got - want).abs() <= tol,
                                "select_edges cands={candidates} p={p} pred={pred_i} cand={cand_j}: got {got}, want {want}"
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The candidate selector
// ---------------------------------------------------------------------------

/// The kernel that keeps the configured candidates of each position.
pub const SELECT_CANDIDATES_KERNEL: &str = "dflash_select_candidates";

/// The kernel that scores every ordered candidate pair at a position.
pub const SELECT_EDGES_KERNEL: &str = "dflash_select_edges";

/// The kernel that walks the lattice greedily.
pub const SELECT_WALK_KERNEL: &str = "dflash_select_walk";

/// Threads per threadgroup the candidate and edge kernels use.
///
/// A full simdgroup, because both kernels reduce across one: the candidate
/// kernel folds lane maxima with `simd_shuffle_xor` and the edge kernel gives
/// each simdgroup its own predecessor.
pub const SELECT_LANES: usize = 32;

/// The simdgroup width both selector kernels reduce across.
pub const SELECT_SIMDGROUPS: usize = 32;

/// Both selector kernels assume a whole number of simdgroups per threadgroup.
///
/// This is checked rather than assumed: a dispatch that is not a whole number of
/// simdgroups would have the last group partially populated, and the reduction
/// across it would read lanes that were never written.
const _: () = assert!(SELECT_LANES.is_multiple_of(SELECT_SIMDGROUPS));
const _: () = assert!(SELECT_LANES > 0);

/// The most candidates one position may keep.
///
/// The scan holds its list in a threadgroup array of this length, so this is a
/// capacity the kernel has rather than a tuning choice.
pub const SELECT_MAX_CANDIDATES: usize = 64;

/// The geometry one selector walk needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectGeometry {
    /// Positions walked, the block's rows after the anchor.
    pub positions: usize,
    /// Candidates kept per position.
    pub candidates: usize,
    /// The codebook rank.
    pub rank: usize,
    /// The vocabulary the candidate ids index into.
    pub vocab_size: usize,
}

impl SelectGeometry {
    /// Check the geometry.
    pub fn new(
        positions: usize,
        candidates: usize,
        rank: usize,
        vocab_size: usize,
    ) -> Result<Self, DflashError> {
        require_nonzero("positions", positions)?;
        require_nonzero("candidates", candidates)?;
        require_nonzero("rank", rank)?;
        require_nonzero("vocab_size", vocab_size)?;
        if !rank.is_multiple_of(32) {
            return Err(DflashError::NotDivisible {
                name: "selector rank and the simdgroup width",
                value: rank,
                divisor: 32,
            });
        }
        // The candidate scan keeps its list in a threadgroup array of this
        // length. A wider configuration would leave slots nothing writes and the
        // edge kernel would then score pairs against candidates that were never
        // chosen, so it is refused here rather than producing a plausible list
        // with undefined entries at the tail.
        if candidates > SELECT_MAX_CANDIDATES {
            return Err(DflashError::TooManyCandidates {
                candidates,
                maximum: SELECT_MAX_CANDIDATES,
            });
        }
        Ok(Self {
            positions,
            candidates,
            rank,
            vocab_size,
        })
    }

    /// Bytes a `[positions, vocab_size]` float32 logit block holds.
    pub fn logits_bytes(&self) -> usize {
        self.positions * self.vocab_size * 4
    }

    /// Bytes the per-position candidate ids hold, as `u32`.
    pub fn ids_bytes(&self) -> usize {
        self.positions * self.candidates * 4
    }

    /// Bytes the per-position unary scores hold, as float32.
    pub fn unary_bytes(&self) -> usize {
        self.positions * self.candidates * 4
    }

    /// Bytes the full pair table holds, as float32.
    pub fn pairs_bytes(&self) -> usize {
        self.positions * self.candidates * self.candidates * 4
    }

    /// Bytes one codebook holds, as bfloat16.
    pub fn codebook_bytes(&self) -> usize {
        self.vocab_size * self.rank * 2
    }

    /// Bytes the selector's hidden rows hold, as float32.
    pub fn hidden_bytes(&self) -> usize {
        (self.positions + 1) * self.rank * 4
    }

    /// Bytes the proposed tokens hold, as `u32`.
    pub fn tokens_bytes(&self) -> usize {
        self.positions * 4
    }
}

/// The confidence gate as the kernel sees it.
///
/// The threshold travels as a `uint` bit pattern rather than a `float` because
/// the kernel's fourth argument slot is one packed vector of `uint`s; the caller
/// reads the bits back with `threshold_bits`. Passing the float bits and reading
/// them as float in the kernel is the same value, and it keeps this crate's
/// argument setters to the closed set they already document.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkGate {
    /// The confidence below which the walk stops.
    pub threshold: f32,
}

impl WalkGate {
    /// No gate: the walk runs every position.
    pub const OFF: WalkGate = WalkGate {
        threshold: f32::NEG_INFINITY,
    };

    /// The threshold's bit pattern for the kernel's argument slot.
    pub fn threshold_bits(&self) -> u32 {
        self.threshold.to_bits()
    }

    /// A walk that stops as soon as a position's confidence falls below
    /// `threshold`.
    ///
    /// The gate only truncates: it never changes which token a position picks,
    /// only how many survive. A non-finite threshold is [`WalkGate::OFF`], so a
    /// caller that has no confidence to state does not dispatch a gate.
    pub fn stopping_at(threshold: f32) -> Self {
        if threshold.is_finite() {
            Self { threshold }
        } else {
            Self::OFF
        }
    }
}

/// Threads per threadgroup the candidate ranking kernel uses (`16` simdgroups).
pub const SELECT_CANDIDATE_LANES: usize = 512;

/// Threads per threadgroup the coalesced pair-edge kernel uses (`8` simdgroups).
pub const SELECT_EDGE_LANES: usize = 256;

const _: () = assert!(SELECT_CANDIDATE_LANES.is_multiple_of(SELECT_SIMDGROUPS));
const _: () = assert!(SELECT_EDGE_LANES.is_multiple_of(SELECT_SIMDGROUPS));

/// Two-range active vocabulary subset `[0..leading_cols) U [trailing_start..trailing_start + trailing_cols)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectVocabSubset {
    /// Leading contiguous vocabulary rows `[0..leading_cols)`.
    pub leading_cols: usize,
    /// First vocabulary token ID of the trailing range.
    pub trailing_start: usize,
    /// Number of vocabulary rows in the trailing range (`0` means single contiguous range).
    pub trailing_cols: usize,
}

/// Bind and dispatch the candidate scan for every position.
///
/// The ids come out best-first, which the walk's tie-break relies on: an exact
/// tie resolves toward the lower index, and the lower index is the higher logit.
pub fn encode_select_candidates(
    encoder: &Encoder<'_>,
    geometry: SelectGeometry,
    logits: &Buffer,
    ids: &Buffer,
    unary: &Buffer,
) -> Result<(), DflashError> {
    encode_select_candidates_subset(encoder, geometry, None, logits, logits, ids, unary)
}

/// Bind and dispatch single-lane candidate top-k over either a full vocabulary
/// (`subset == None`) or a two-range active subset (`logits_lead` + `logits_tail`).
pub fn encode_select_candidates_subset(
    encoder: &Encoder<'_>,
    geometry: SelectGeometry,
    subset: Option<SelectVocabSubset>,
    logits_lead: &Buffer,
    logits_tail: &Buffer,
    ids: &Buffer,
    unary: &Buffer,
) -> Result<(), DflashError> {
    encode_select_candidates_batch(
        encoder,
        geometry,
        1,
        subset,
        logits_lead,
        logits_tail,
        ids,
        geometry.ids_bytes() / 4,
        unary,
        geometry.unary_bytes() / 4,
    )
}

/// Bind and dispatch candidate top-k across `batch_lanes * geometry.positions`
/// rows in one launch, supporting strided per-lane `ids`/`unary` outputs and an
/// optional two-range active vocabulary subset.
#[allow(clippy::too_many_arguments)]
pub fn encode_select_candidates_batch(
    encoder: &Encoder<'_>,
    geometry: SelectGeometry,
    batch_lanes: usize,
    subset: Option<SelectVocabSubset>,
    logits_lead: &Buffer,
    logits_tail: &Buffer,
    ids: &Buffer,
    ids_lane_stride_elems: usize,
    unary: &Buffer,
    unary_lane_stride_elems: usize,
) -> Result<(), DflashError> {
    require_nonzero("batch_lanes", batch_lanes)?;
    let total_positions =
        batch_lanes
            .checked_mul(geometry.positions)
            .ok_or(DflashError::ShapeOverflow {
                name: "select batch positions",
            })?;
    let (lead_cols, trail_start, trail_cols) = match subset {
        Some(sub) => {
            require_nonzero("subset leading_cols", sub.leading_cols)?;
            if sub.trailing_cols > 0
                && (sub.trailing_start < sub.leading_cols
                    || sub.trailing_start + sub.trailing_cols > geometry.vocab_size)
            {
                return Err(DflashError::ShapeOverflow {
                    name: "select vocabulary subset",
                });
            }
            (sub.leading_cols, sub.trailing_start, sub.trailing_cols)
        }
        None => (geometry.vocab_size, 0, 0),
    };
    require_fits("logits", total_positions * lead_cols * 4, logits_lead)?;
    if trail_cols > 0 {
        require_fits("logits tail", total_positions * trail_cols * 4, logits_tail)?;
    }
    let ids_needed = batch_lanes
        .saturating_sub(1)
        .saturating_mul(ids_lane_stride_elems * 4)
        + geometry.ids_bytes();
    let unary_needed = batch_lanes
        .saturating_sub(1)
        .saturating_mul(unary_lane_stride_elems * 4)
        + geometry.unary_bytes();
    require_fits("candidate ids", ids_needed, ids)?;
    require_fits("unary scores", unary_needed, unary)?;

    encoder.bind(0, logits_lead);
    encoder.bind(1, ids);
    encoder.bind(2, unary);
    encoder.set_u32x4(
        3,
        [
            geometry.positions as u32,
            lead_cols as u32,
            geometry.candidates as u32,
            SELECT_CANDIDATE_LANES as u32,
        ],
    );
    encoder.bind(
        4,
        if trail_cols > 0 {
            logits_tail
        } else {
            logits_lead
        },
    );
    encoder.set_u32x4(
        5,
        [
            trail_start as u32,
            trail_cols as u32,
            if batch_lanes > 1 {
                ids_lane_stride_elems as u32
            } else {
                0
            },
            if batch_lanes > 1 {
                unary_lane_stride_elems as u32
            } else {
                0
            },
        ],
    );
    encoder.dispatch_threadgroups(
        SELECT_CANDIDATES_KERNEL,
        geometry.positions,
        batch_lanes,
        SELECT_CANDIDATE_LANES,
    )?;
    Ok(())
}

/// Predecessor-tile grid count (`groups_y`) for `dflash_select_edges`:
/// eligible shapes (`candidates` in `8..=64` divisible by `8`, `rank == 256`,
/// `SELECT_EDGE_LANES >= 256`) split predecessors into `candidates / 8` tiles.
fn select_edges_pred_tiles(geometry: SelectGeometry) -> usize {
    if geometry.candidates >= 8
        && geometry.candidates <= SELECT_MAX_CANDIDATES
        && geometry.candidates.is_multiple_of(8)
        && geometry.rank == 256
        && SELECT_EDGE_LANES >= 256
    {
        geometry.candidates / 8
    } else {
        1
    }
}

/// Bind and dispatch the pair table for every position.
///
/// `anchor_tokens` is the block's own token rows; the shader reads `anchor_tokens[0]`
/// as the predecessor of position zero's candidates. Every later position's
/// predecessor is the previous position's candidate list, which the shader reads
/// out of `ids` itself.
#[allow(clippy::too_many_arguments)]
pub fn encode_select_edges(
    encoder: &Encoder<'_>,
    geometry: SelectGeometry,
    ids: &Buffer,
    anchor_tokens: &Buffer,
    unary: &Buffer,
    pairs: &Buffer,
    hidden: &Buffer,
    predecessor_codebook: &Buffer,
    successor_codebook: &Buffer,
) -> Result<(), DflashError> {
    require_fits("candidate ids", geometry.ids_bytes(), ids)?;
    require_fits("block tokens", geometry.tokens_bytes(), anchor_tokens)?;
    require_fits("unary scores", geometry.unary_bytes(), unary)?;
    require_fits("pair table", geometry.pairs_bytes(), pairs)?;
    require_fits("selector hidden", geometry.hidden_bytes(), hidden)?;
    require_fits(
        "predecessor codebook",
        geometry.codebook_bytes(),
        predecessor_codebook,
    )?;
    require_fits(
        "successor codebook",
        geometry.codebook_bytes(),
        successor_codebook,
    )?;

    encoder.bind(0, ids);
    encoder.bind(1, anchor_tokens);
    encoder.bind(2, unary);
    encoder.bind(3, pairs);
    encoder.bind(4, hidden);
    encoder.bind(5, predecessor_codebook);
    encoder.bind(6, successor_codebook);
    encoder.set_u32x4(
        7,
        [
            geometry.positions as u32,
            geometry.candidates as u32,
            geometry.rank as u32,
            geometry.vocab_size as u32,
        ],
    );
    encoder.set_u32(8, SELECT_EDGE_LANES as u32);
    encoder.set_u32x4(9, [0, 0, 0, 0]);
    encoder.dispatch_threadgroups(
        SELECT_EDGES_KERNEL,
        geometry.positions,
        select_edges_pred_tiles(geometry),
        SELECT_EDGE_LANES,
    )?;
    Ok(())
}

/// Bind and dispatch the coalesced pair-edge kernel across `batch_lanes * geometry.positions`
/// positions in a single launch.
#[allow(clippy::too_many_arguments)]
pub fn encode_select_edges_batch(
    encoder: &Encoder<'_>,
    geometry: SelectGeometry,
    batch_lanes: usize,
    block_rows: usize,
    ids: &Buffer,
    ids_lane_stride_elems: usize,
    anchor_tokens: &Buffer,
    unary: &Buffer,
    unary_lane_stride_elems: usize,
    pairs: &Buffer,
    pairs_lane_stride_elems: usize,
    hidden: &Buffer,
    predecessor_codebook: &Buffer,
    successor_codebook: &Buffer,
) -> Result<(), DflashError> {
    require_nonzero("batch_lanes", batch_lanes)?;
    require_nonzero("block_rows", block_rows)?;
    if block_rows <= geometry.positions {
        return Err(DflashError::ShapeOverflow {
            name: "select edges block_rows",
        });
    }
    let ids_needed = batch_lanes
        .saturating_sub(1)
        .saturating_mul(ids_lane_stride_elems * 4)
        + geometry.ids_bytes();
    let unary_needed = batch_lanes
        .saturating_sub(1)
        .saturating_mul(unary_lane_stride_elems * 4)
        + geometry.unary_bytes();
    let pairs_needed = batch_lanes
        .saturating_sub(1)
        .saturating_mul(pairs_lane_stride_elems * 4)
        + geometry.pairs_bytes();
    let hidden_stride_elems = block_rows * geometry.rank;
    require_fits("candidate ids", ids_needed, ids)?;
    require_fits("block tokens", batch_lanes * block_rows * 4, anchor_tokens)?;
    require_fits("unary scores", unary_needed, unary)?;
    require_fits("pair table", pairs_needed, pairs)?;
    require_fits(
        "selector hidden",
        batch_lanes * hidden_stride_elems * 4,
        hidden,
    )?;
    require_fits(
        "predecessor codebook",
        geometry.codebook_bytes(),
        predecessor_codebook,
    )?;
    require_fits(
        "successor codebook",
        geometry.codebook_bytes(),
        successor_codebook,
    )?;

    encoder.bind(0, ids);
    encoder.bind(1, anchor_tokens);
    encoder.bind(2, unary);
    encoder.bind(3, pairs);
    encoder.bind(4, hidden);
    encoder.bind(5, predecessor_codebook);
    encoder.bind(6, successor_codebook);
    encoder.set_u32x4(
        7,
        [
            geometry.positions as u32,
            geometry.candidates as u32,
            geometry.rank as u32,
            geometry.vocab_size as u32,
        ],
    );
    encoder.set_u32(8, SELECT_EDGE_LANES as u32);
    encoder.set_u32x4(
        9,
        [
            block_rows as u32,
            ids_lane_stride_elems as u32,
            pairs_lane_stride_elems as u32,
            hidden_stride_elems as u32,
        ],
    );
    encoder.dispatch_threadgroups_3d(
        SELECT_EDGES_KERNEL,
        geometry.positions,
        select_edges_pred_tiles(geometry),
        batch_lanes,
        SELECT_EDGE_LANES,
    )?;
    Ok(())
}

/// Per-lane input descriptor for [`encode_draft_ahead_prepare`].
#[derive(Clone, Copy)]
pub struct DraftAheadLaneConfig<'a> {
    pub fixed_width: usize,
    pub max_retained: usize,
    pub snap_pos: usize,
    pub verify_row_offset: usize,
    pub verify_token_offset: usize,
    pub is_stochastic: bool,
    pub is_tree: bool,
    pub ignore_eos: bool,
    /// `Sampler::batch_draw_output_buffer` (`256`-byte strided `u32`).
    pub sampler_chosen: &'a Buffer,
    /// `Sampler::batch_draw_valid_buffer` (`256`-byte strided `u32`).
    pub sampler_valid: &'a Buffer,
    /// `Sampler::spec_tree_output_buffers().0` (`256`-byte strided `u32`, `Some` when stochastic).
    pub sampler_accepted: Option<&'a Buffer>,
}

/// Global geometry and EOS parameters for [`encode_draft_ahead_prepare`].
#[derive(Clone, Copy)]
pub struct DraftAheadPrepareParams<'a> {
    pub block_size: usize,
    pub max_commit_rows: usize,
    pub sliding_window: usize,
    pub kv_heads: usize,
    pub rope_pairs: usize,
    pub mask_token_id: u32,
    pub vocab_size: usize,
    pub eos_ids: &'a [u32],
}

/// Decoded per-lane metadata read back from `meta_out` after `dflash_draft_ahead_prepare`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftAheadLaneMeta {
    pub kept_count: usize,
    pub next_anchor_token: u32,
    pub aborted_or_eos: u32,
    pub draft_cache_length: u64,
    pub attn_shape_kheads: usize,
    pub attn_shape_context_rows: usize,
    pub snap_pos: u64,
    pub ring_window: usize,
    pub accepted_capture_rows: [u32; DRAFT_AHEAD_MAX_WIDTH],
}

impl DraftAheadLaneMeta {
    /// Decode one 128-byte lane record from `meta_buf` at `lane_idx`.
    pub fn read_from_buffer(meta_buf: &Buffer, lane_idx: usize) -> Result<Self, DflashError> {
        let offset = lane_idx.checked_mul(DRAFT_AHEAD_LANE_META_BYTES).ok_or(
            DflashError::ShapeOverflow {
                name: "draft_ahead_meta_offset",
            },
        )?;
        require_fits(
            "draft ahead meta",
            offset + DRAFT_AHEAD_LANE_META_BYTES,
            meta_buf,
        )?;
        let raw = meta_buf.read_range(offset, DRAFT_AHEAD_LANE_META_BYTES)?;
        let word = |idx: usize| -> u32 {
            let b = idx * 4;
            u32::from_le_bytes([raw[b], raw[b + 1], raw[b + 2], raw[b + 3]])
        };
        let mut accepted_capture_rows = [0u32; DRAFT_AHEAD_MAX_WIDTH];
        for (i, slot) in accepted_capture_rows.iter_mut().enumerate() {
            *slot = word(8 + i);
        }
        Ok(Self {
            kept_count: word(0) as usize,
            next_anchor_token: word(1),
            aborted_or_eos: word(2),
            draft_cache_length: u64::from(word(3)),
            attn_shape_kheads: word(4) as usize,
            attn_shape_context_rows: word(5) as usize,
            snap_pos: u64::from(word(6)),
            ring_window: word(7) as usize,
            accepted_capture_rows,
        })
    }
}

/// Encode `dflash_draft_ahead_prepare` (1 warp per lane) to walk target verify
/// outcomes on GPU and populate `meta_out`, next-cycle `draft_tokens_out`,
/// `commit_rope_{cos,sin}_out`, and `draft_rope_{cos,sin}_out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_ahead_prepare(
    encoder: &Encoder<'_>,
    lanes: &[DraftAheadLaneConfig<'_>],
    params: DraftAheadPrepareParams<'_>,
    verify_tokens: &Buffer,
    verify_parent: Option<&Buffer>,
    verify_width: &Buffer,
    rope_inv_freq: &Buffer,
    meta_out: &Buffer,
    draft_tokens_out: &Buffer,
    commit_rope_cos_out: &Buffer,
    commit_rope_sin_out: &Buffer,
    draft_rope_cos_out: &Buffer,
    draft_rope_sin_out: &Buffer,
) -> Result<(), DflashError> {
    let num_lanes = lanes.len();
    if num_lanes == 0 || num_lanes > DRAFT_AHEAD_MAX_LANES {
        return Err(DflashError::Gpu(GpuError::Encode(format!(
            "dflash_draft_ahead_prepare lane count {num_lanes} outside 1..={DRAFT_AHEAD_MAX_LANES}"
        ))));
    }
    if params.block_size == 0
        || params.max_commit_rows == 0
        || params.max_commit_rows > DRAFT_AHEAD_MAX_WIDTH
        || params.sliding_window == 0
        || params.kv_heads == 0
        || params.rope_pairs == 0
        || params.vocab_size == 0
    {
        return Err(DflashError::Gpu(GpuError::Encode(
            "dflash_draft_ahead_prepare requires positive geometry parameters".to_owned(),
        )));
    }
    if params.eos_ids.len() > DRAFT_AHEAD_MAX_EOS_IDS {
        return Err(DflashError::Gpu(GpuError::Encode(format!(
            "dflash_draft_ahead_prepare supports at most {DRAFT_AHEAD_MAX_EOS_IDS} eos_ids, got {}",
            params.eos_ids.len()
        ))));
    }

    require_fits("draft ahead verify_width", num_lanes * 4, verify_width)?;
    require_fits(
        "draft ahead rope_inv_freq",
        params.rope_pairs * 4,
        rope_inv_freq,
    )?;
    require_fits(
        "draft ahead meta_out",
        num_lanes * DRAFT_AHEAD_LANE_META_BYTES,
        meta_out,
    )?;
    require_fits(
        "draft ahead draft_tokens_out",
        num_lanes * params.block_size * 4,
        draft_tokens_out,
    )?;
    let commit_rope_bytes = num_lanes * params.max_commit_rows * params.rope_pairs * 4;
    let draft_rope_bytes = num_lanes * params.block_size * params.rope_pairs * 4;
    require_fits(
        "draft ahead commit_rope_cos_out",
        commit_rope_bytes,
        commit_rope_cos_out,
    )?;
    require_fits(
        "draft ahead commit_rope_sin_out",
        commit_rope_bytes,
        commit_rope_sin_out,
    )?;
    require_fits(
        "draft ahead draft_rope_cos_out",
        draft_rope_bytes,
        draft_rope_cos_out,
    )?;
    require_fits(
        "draft ahead draft_rope_sin_out",
        draft_rope_bytes,
        draft_rope_sin_out,
    )?;

    let mut is_stochastic_mask = 0u32;
    let mut is_tree_mask = 0u32;
    let mut ignore_eos_mask = 0u32;
    let mut buf = [0u8; 448];

    let put_u32 = |dst: &mut [u8], byte_off: usize, val: u32| {
        dst[byte_off..byte_off + 4].copy_from_slice(&val.to_le_bytes());
    };
    let put_u64 = |dst: &mut [u8], byte_off: usize, val: u64| {
        dst[byte_off..byte_off + 8].copy_from_slice(&val.to_le_bytes());
    };

    for (i, lane) in lanes.iter().enumerate() {
        if lane.fixed_width == 0 || lane.fixed_width > params.max_commit_rows {
            return Err(DflashError::Gpu(GpuError::Encode(format!(
                "dflash_draft_ahead_prepare lane {i} fixed_width {} outside 1..={}",
                lane.fixed_width, params.max_commit_rows
            ))));
        }
        let tok_end = (lane.verify_token_offset + lane.fixed_width) * 4;
        require_fits("draft ahead verify_tokens", tok_end, verify_tokens)?;
        if lane.is_tree {
            let par = verify_parent.ok_or_else(|| {
                DflashError::Gpu(GpuError::Encode(format!(
                    "dflash_draft_ahead_prepare lane {i} is_tree=true requires verify_parent"
                )))
            })?;
            require_fits("draft ahead verify_parent", tok_end, par)?;
            is_tree_mask |= 1u32 << i;
        }
        let sampler_bytes = lane.fixed_width * 256;
        require_fits(
            "draft ahead sampler_chosen",
            sampler_bytes,
            lane.sampler_chosen,
        )?;
        require_fits(
            "draft ahead sampler_valid",
            sampler_bytes,
            lane.sampler_valid,
        )?;
        if lane.is_stochastic {
            let acc = lane.sampler_accepted.ok_or_else(|| {
                DflashError::Gpu(GpuError::Encode(format!(
                    "dflash_draft_ahead_prepare lane {i} is_stochastic=true requires sampler_accepted"
                )))
            })?;
            require_fits("draft ahead sampler_accepted", sampler_bytes, acc)?;
            is_stochastic_mask |= 1u32 << i;
        }
        if lane.ignore_eos {
            ignore_eos_mask |= 1u32 << i;
        }

        put_u32(&mut buf, 80 + i * 4, lane.fixed_width as u32);
        put_u32(&mut buf, 112 + i * 4, lane.max_retained as u32);
        put_u32(&mut buf, 144 + i * 4, lane.snap_pos as u32);
        put_u32(&mut buf, 176 + i * 4, lane.verify_row_offset as u32);
        put_u32(&mut buf, 208 + i * 4, lane.verify_token_offset as u32);

        put_u64(&mut buf, 256 + i * 8, lane.sampler_chosen.gpu_address());
        put_u64(&mut buf, 320 + i * 8, lane.sampler_valid.gpu_address());
        encoder.use_resource_read(lane.sampler_chosen);
        encoder.use_resource_read(lane.sampler_valid);
        if let Some(acc) = lane.sampler_accepted {
            put_u64(&mut buf, 384 + i * 8, acc.gpu_address());
            encoder.use_resource_read(acc);
        }
    }

    put_u32(&mut buf, 0, num_lanes as u32);
    put_u32(&mut buf, 4, params.block_size as u32);
    put_u32(&mut buf, 8, params.max_commit_rows as u32);
    put_u32(&mut buf, 12, params.sliding_window as u32);
    put_u32(&mut buf, 16, params.kv_heads as u32);
    put_u32(&mut buf, 20, params.rope_pairs as u32);
    put_u32(&mut buf, 24, params.mask_token_id);
    put_u32(&mut buf, 28, params.vocab_size as u32);
    put_u32(&mut buf, 32, params.eos_ids.len() as u32);
    put_u32(&mut buf, 36, is_stochastic_mask);
    put_u32(&mut buf, 40, is_tree_mask);
    put_u32(&mut buf, 44, ignore_eos_mask);
    for (i, &eos) in params.eos_ids.iter().enumerate() {
        put_u32(&mut buf, 48 + i * 4, eos);
    }

    encoder.bind(0, verify_tokens);
    encoder.bind(1, verify_parent.unwrap_or(verify_tokens));
    encoder.bind(2, verify_width);
    encoder.bind(3, rope_inv_freq);
    encoder.bind(4, meta_out);
    encoder.bind(5, draft_tokens_out);
    encoder.bind(6, commit_rope_cos_out);
    encoder.bind(7, commit_rope_sin_out);
    encoder.bind(8, draft_rope_cos_out);
    encoder.bind(9, draft_rope_sin_out);
    encoder.set_inline_bytes(10, &buf);
    encoder.dispatch_threadgroups(DRAFT_AHEAD_PREPARE_KERNEL, num_lanes, 1, 32)?;
    Ok(())
}

/// Indirectly gather accepted target hidden states for one captured layer into
/// `[num_lanes * max_commit_rows, capture_layers * hidden]` using GPU-written
/// `meta[lane].accepted_capture_rows[0..kept_count]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_capture_gather_indirect(
    encoder: &Encoder<'_>,
    num_lanes: usize,
    max_commit_rows: usize,
    hidden: usize,
    column_offset: usize,
    capture_layers: usize,
    target_max_rows: usize,
    slot: &Buffer,
    capture: &Buffer,
    meta: &Buffer,
) -> Result<(), DflashError> {
    if num_lanes == 0 || max_commit_rows == 0 || hidden == 0 || capture_layers == 0 {
        return Err(DflashError::Zero {
            field: "capture_gather_indirect dimensions",
        });
    }
    require_multiple("capture_gather_indirect hidden", hidden, 4)?;
    require_multiple("capture_gather_indirect column_offset", column_offset, 4)?;
    let dst_stride = capture_layers
        .checked_mul(hidden)
        .ok_or(DflashError::ShapeOverflow {
            name: "capture_gather_indirect dst_stride",
        })?;
    if column_offset + hidden > dst_stride {
        return Err(DflashError::CaptureOffset {
            column_offset,
            hidden,
            stride: dst_stride,
        });
    }
    let total_dst_rows = num_lanes * max_commit_rows;
    require_fits(
        "capture_gather_indirect slot",
        target_max_rows * hidden * 4,
        slot,
    )?;
    require_fits(
        "capture_gather_indirect capture",
        total_dst_rows * dst_stride * 4,
        capture,
    )?;
    require_fits(
        "capture_gather_indirect meta",
        num_lanes * DRAFT_AHEAD_LANE_META_BYTES,
        meta,
    )?;

    encoder.bind(0, slot);
    encoder.bind(1, capture);
    encoder.bind(2, meta);
    encoder.set_u32x4(
        3,
        [
            num_lanes as u32,
            max_commit_rows as u32,
            hidden as u32,
            column_offset as u32,
        ],
    );
    encoder.set_u32x2(4, [dst_stride as u32, target_max_rows as u32]);
    encoder.dispatch(
        CAPTURE_GATHER_INDIRECT_KERNEL,
        hidden / 4,
        total_dst_rows,
        1,
    )?;
    Ok(())
}

/// Indirectly normalize, optionally RoPE-rotate (`apply_rope == false` for NoPE layers),
/// and write accepted context KV rows (`d < meta[lane].kept_count`) directly into `1..=8`
/// lanes' BF16 KV rings at `(snap_pos + d) % window`. Rows `d >= kept_count` are exact no-ops.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_context_kv_ring_ahead_with_rope(
    encoder: &Encoder<'_>,
    num_lanes: usize,
    max_commit_rows: usize,
    kheads: usize,
    head_dim: usize,
    key_offset: usize,
    value_offset: usize,
    qkv_width: usize,
    sliding_window: usize,
    key_norm: &Buffer,
    rope_cosine: &Buffer,
    rope_sine: &Buffer,
    qkv: &Buffer,
    meta: &Buffer,
    ring_keys: &[&Buffer],
    ring_values: &[&Buffer],
    apply_rope: bool,
) -> Result<(), DflashError> {
    if num_lanes == 0 || num_lanes > DRAFT_AHEAD_MAX_LANES {
        return Err(DflashError::Gpu(GpuError::Encode(format!(
            "dflash_draft_context_kv_ring_ahead lane count {num_lanes} outside 1..={DRAFT_AHEAD_MAX_LANES}"
        ))));
    }
    if ring_keys.len() != num_lanes || ring_values.len() != num_lanes {
        return Err(DflashError::Gpu(GpuError::Encode(
            "dflash_draft_context_kv_ring_ahead ring slice count mismatch".to_owned(),
        )));
    }
    if max_commit_rows == 0 || kheads == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(DflashError::Zero {
            field: "context_kv_ring_ahead geometry",
        });
    }
    let pairs = if apply_rope { head_dim / 2 } else { 0 };
    let total_rows = num_lanes * max_commit_rows;
    let ring_bytes = sliding_window * kheads * head_dim * 2;
    require_fits("context_kv_ring_ahead qkv", total_rows * qkv_width * 4, qkv)?;
    require_fits("context_kv_ring_ahead key_norm", head_dim * 2, key_norm)?;
    if apply_rope {
        require_fits(
            "context_kv_ring_ahead rope_cosine",
            total_rows * pairs * 4,
            rope_cosine,
        )?;
        require_fits(
            "context_kv_ring_ahead rope_sine",
            total_rows * pairs * 4,
            rope_sine,
        )?;
    }
    require_fits(
        "context_kv_ring_ahead meta",
        num_lanes * DRAFT_AHEAD_LANE_META_BYTES,
        meta,
    )?;

    let mut params = [0u8; 160];
    let put_u32 = |dst: &mut [u8], byte_off: usize, val: u32| {
        dst[byte_off..byte_off + 4].copy_from_slice(&val.to_le_bytes());
    };
    let put_u64 = |dst: &mut [u8], byte_off: usize, val: u64| {
        dst[byte_off..byte_off + 8].copy_from_slice(&val.to_le_bytes());
    };
    put_u32(&mut params, 0, num_lanes as u32);
    put_u32(&mut params, 4, max_commit_rows as u32);
    put_u32(&mut params, 8, kheads as u32);
    put_u32(&mut params, 12, head_dim as u32);
    put_u32(&mut params, 16, pairs as u32);
    put_u32(&mut params, 20, key_offset as u32);
    put_u32(&mut params, 24, value_offset as u32);
    put_u32(&mut params, 28, qkv_width as u32);
    for i in 0..num_lanes {
        require_fits("context_kv_ring_ahead ring_keys", ring_bytes, ring_keys[i])?;
        require_fits(
            "context_kv_ring_ahead ring_values",
            ring_bytes,
            ring_values[i],
        )?;
        put_u64(&mut params, 32 + i * 8, ring_keys[i].gpu_address());
        put_u64(&mut params, 96 + i * 8, ring_values[i].gpu_address());
        encoder.use_resource_read_write(ring_keys[i]);
        encoder.use_resource_read_write(ring_values[i]);
    }

    let threads = if head_dim == 128
        && (pairs == 64 || pairs == 0)
        && key_offset.is_multiple_of(4)
        && value_offset.is_multiple_of(4)
        && qkv_width.is_multiple_of(4)
    {
        32
    } else {
        DRAFT_CONTEXT_THREADS
    };

    encoder.bind(0, qkv);
    encoder.bind(1, key_norm);
    encoder.bind(2, rope_cosine);
    encoder.bind(3, rope_sine);
    encoder.bind(4, meta);
    encoder.set_inline_bytes(5, &params);
    encoder.dispatch_threadgroups(CONTEXT_KV_RING_AHEAD_KERNEL, total_rows, kheads, threads)?;
    Ok(())
}

/// Indirectly normalize, RoPE-rotate, and write accepted context KV rows
/// (`d < meta[lane].kept_count`) directly into `1..=8` lanes' BF16 KV rings at
/// `(snap_pos + d) % window`. Rows `d >= kept_count` are exact no-ops.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_context_kv_ring_ahead(
    encoder: &Encoder<'_>,
    num_lanes: usize,
    max_commit_rows: usize,
    kheads: usize,
    head_dim: usize,
    key_offset: usize,
    value_offset: usize,
    qkv_width: usize,
    sliding_window: usize,
    key_norm: &Buffer,
    rope_cosine: &Buffer,
    rope_sine: &Buffer,
    qkv: &Buffer,
    meta: &Buffer,
    ring_keys: &[&Buffer],
    ring_values: &[&Buffer],
) -> Result<(), DflashError> {
    encode_draft_context_kv_ring_ahead_with_rope(
        encoder,
        num_lanes,
        max_commit_rows,
        kheads,
        head_dim,
        key_offset,
        value_offset,
        qkv_width,
        sliding_window,
        key_norm,
        rope_cosine,
        rope_sine,
        qkv,
        meta,
        ring_keys,
        ring_values,
        true,
    )
}

/// The context commit's key and value preparation.
pub const CONTEXT_KV_KERNEL: &str = "dflash_draft_context_kv";

/// Fused 2-lane context-commit key RMSNorm + `rotate_half` RoPE + value copy +
/// direct modulo-window bfloat16 ring write (`head_dim == 128`, `pairs == 64`).
pub const CONTEXT_KV_RING_BF16_PAIR_KERNEL: &str = "dflash_draft_context_kv_ring_bf16_pair";

/// Threads per threadgroup the context commit's key and value kernel uses.
///
/// One thread per component of one head, because the key's norm is over a whole
/// head and every component of that head contributes a square to it. That is the
/// head dimension the kernels are compiled for, so a checkpoint with another one
/// is refused by [`DraftAttentionShape::new`] rather than dispatched with a
/// threadgroup that does not cover the head.
pub const DRAFT_CONTEXT_THREADS: usize = 128;

const _: () = assert!(DRAFT_CONTEXT_THREADS.is_multiple_of(32) && DRAFT_CONTEXT_THREADS > 0);

/// Bind and dispatch one context commit's key and value rows, with optional per-layer
/// RoPE bypass (`apply_rope == false` for NoPE layers).
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_context_kv_with_rope(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    key_norm: &Buffer,
    rope_cosine: &Buffer,
    rope_sine: &Buffer,
    qkv: &Buffer,
    keys: &Buffer,
    values: &Buffer,
    key_offset: usize,
    value_offset: usize,
    qkv_width: usize,
    apply_rope: bool,
) -> Result<(), DflashError> {
    require_fits("context qkv", shape.qkv_bytes(qkv_width), qkv)?;
    require_fits("context keys", shape.activation_bytes(shape.kv_heads), keys)?;
    require_fits(
        "context values",
        shape.activation_bytes(shape.kv_heads),
        values,
    )?;
    require_fits("context key norm", shape.head_dim * 2, key_norm)?;
    if apply_rope {
        require_fits("context rope cosine", shape.rope_bytes(), rope_cosine)?;
        require_fits("context rope sine", shape.rope_bytes(), rope_sine)?;
    }

    let pairs = if apply_rope { shape.rope_pairs() } else { 0 };
    encoder.bind(0, qkv);
    encoder.bind(1, key_norm);
    encoder.bind(2, rope_cosine);
    encoder.bind(3, rope_sine);
    encoder.bind(4, keys);
    encoder.bind(5, values);
    encoder.set_u32x4(
        6,
        [
            shape.rows as u32,
            shape.kv_heads as u32,
            shape.head_dim as u32,
            pairs as u32,
        ],
    );
    encoder.set_u32x3(
        7,
        [key_offset as u32, value_offset as u32, qkv_width as u32],
    );
    encoder.set_u32x2(8, [0, 0]);
    encoder.dispatch_threadgroups(
        CONTEXT_KV_KERNEL,
        shape.rows,
        shape.kv_heads,
        DRAFT_CONTEXT_THREADS,
    )?;
    Ok(())
}

/// Bind and dispatch one context commit's key and value rows.
///
/// `offsets` is `(key_offset, value_offset, qkv_width)`: the two rows come out of
/// one fused `[q, k, v]` projection at their own element offsets, and the row
/// stride is the whole fused width rather than the sum of the two, so all three
/// are passed rather than derived.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_context_kv(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    key_norm: &Buffer,
    rope_cosine: &Buffer,
    rope_sine: &Buffer,
    qkv: &Buffer,
    keys: &Buffer,
    values: &Buffer,
    key_offset: usize,
    value_offset: usize,
    qkv_width: usize,
) -> Result<(), DflashError> {
    encode_draft_context_kv_with_rope(
        encoder,
        shape,
        key_norm,
        rope_cosine,
        rope_sine,
        qkv,
        keys,
        values,
        key_offset,
        value_offset,
        qkv_width,
        true,
    )
}

/// Bind and dispatch fused context-commit key RMSNorm + optional `rotate_half` RoPE
/// (`apply_rope == false` skips RoPE for NoPE layers) + value copy + direct modulo-window
/// bfloat16 ring write in one zero-barrier simdgroup launch.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_context_kv_ring_bf16_with_rope(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    key_norm: &Buffer,
    rope_cosine: &Buffer,
    rope_sine: &Buffer,
    qkv: &Buffer,
    ring_keys: &Buffer,
    ring_values: &Buffer,
    key_offset: usize,
    value_offset: usize,
    qkv_width: usize,
    ring_position: u64,
    apply_rope: bool,
) -> Result<(), DflashError> {
    require_multiple("context key_offset", key_offset, 4)?;
    require_multiple("context value_offset", value_offset, 4)?;
    require_multiple("context qkv_width", qkv_width, 4)?;
    require_fits("context qkv", shape.qkv_bytes(qkv_width), qkv)?;
    require_fits("context ring keys", shape.ring_bf16_bytes(), ring_keys)?;
    require_fits("context ring values", shape.ring_bf16_bytes(), ring_values)?;
    require_fits("context key norm", shape.head_dim * 2, key_norm)?;
    if apply_rope {
        require_fits("context rope cosine", shape.rope_bytes(), rope_cosine)?;
        require_fits("context rope sine", shape.rope_bytes(), rope_sine)?;
    }

    let pairs = if apply_rope { shape.rope_pairs() } else { 0 };
    encoder.bind(0, qkv);
    encoder.bind(1, key_norm);
    encoder.bind(2, rope_cosine);
    encoder.bind(3, rope_sine);
    encoder.bind(4, ring_keys);
    encoder.bind(5, ring_values);
    encoder.set_u32x4(
        6,
        [
            shape.rows as u32,
            shape.kv_heads as u32,
            shape.head_dim as u32,
            pairs as u32,
        ],
    );
    encoder.set_u32x3(
        7,
        [key_offset as u32, value_offset as u32, qkv_width as u32],
    );
    encoder.set_u32x2(8, [shape.window as u32, ring_position as u32]);
    encoder.dispatch_threadgroups(CONTEXT_KV_KERNEL, shape.rows, shape.kv_heads, 32)?;
    Ok(())
}

/// Bind and dispatch fused context-commit key RMSNorm + `rotate_half` RoPE +
/// value copy + direct modulo-window bfloat16 ring write in one zero-barrier
/// simdgroup launch.
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_context_kv_ring_bf16(
    encoder: &Encoder<'_>,
    shape: DraftAttentionShape,
    key_norm: &Buffer,
    rope_cosine: &Buffer,
    rope_sine: &Buffer,
    qkv: &Buffer,
    ring_keys: &Buffer,
    ring_values: &Buffer,
    key_offset: usize,
    value_offset: usize,
    qkv_width: usize,
    ring_position: u64,
) -> Result<(), DflashError> {
    encode_draft_context_kv_ring_bf16_with_rope(
        encoder,
        shape,
        key_norm,
        rope_cosine,
        rope_sine,
        qkv,
        ring_keys,
        ring_values,
        key_offset,
        value_offset,
        qkv_width,
        ring_position,
        true,
    )
}

/// Bind and dispatch fused 2-lane context-commit key RMSNorm + `rotate_half` RoPE +
/// value copy + direct modulo-window bfloat16 ring write in one zero-barrier
/// simdgroup launch (`head_dim == 128`, `pairs == 64`).
///
/// `qkv`, `rope_cosine`, and `rope_sine` carry `shape0.rows + shape1.rows` contiguous
/// rows (`0..shape0.rows` written to `(ring_keys0, ring_values0)` at `ring_pos0`, and
/// `shape0.rows..total_rows` written to `(ring_keys1, ring_values1)` at `ring_pos1`).
#[allow(clippy::too_many_arguments)]
pub fn encode_draft_context_kv_ring_bf16_pair(
    encoder: &Encoder<'_>,
    shape0: DraftAttentionShape,
    shape1: DraftAttentionShape,
    key_norm: &Buffer,
    rope_cosine: &Buffer,
    rope_sine: &Buffer,
    qkv: &Buffer,
    ring_keys0: &Buffer,
    ring_values0: &Buffer,
    ring_keys1: &Buffer,
    ring_values1: &Buffer,
    key_offset: usize,
    value_offset: usize,
    qkv_width: usize,
    ring_pos0: u64,
    ring_pos1: u64,
) -> Result<(), DflashError> {
    if shape0.head_dim != 128 || shape1.head_dim != 128 {
        return Err(DflashError::UnsupportedHeads {
            name: "context pair head_dim",
            found: shape0.head_dim.max(shape1.head_dim),
            wanted: 128,
        });
    }
    if shape0.kv_heads != shape1.kv_heads {
        return Err(DflashError::UnsupportedHeads {
            name: "context pair kv_heads",
            found: shape1.kv_heads,
            wanted: shape0.kv_heads,
        });
    }
    require_multiple("context key_offset", key_offset, 4)?;
    require_multiple("context value_offset", value_offset, 4)?;
    require_multiple("context qkv_width", qkv_width, 4)?;
    let total_rows = shape0
        .rows
        .checked_add(shape1.rows)
        .ok_or(DflashError::ShapeOverflow {
            name: "context pair total_rows",
        })?;
    let total_qkv_bytes = total_rows
        .checked_mul(qkv_width)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow {
            name: "context pair qkv",
        })?;
    let total_rope_bytes = total_rows
        .checked_mul(shape0.rope_pairs())
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow {
            name: "context pair rope",
        })?;
    require_fits("context pair qkv", total_qkv_bytes, qkv)?;
    require_fits(
        "context pair ring keys 0",
        shape0.ring_bf16_bytes(),
        ring_keys0,
    )?;
    require_fits(
        "context pair ring values 0",
        shape0.ring_bf16_bytes(),
        ring_values0,
    )?;
    require_fits(
        "context pair ring keys 1",
        shape1.ring_bf16_bytes(),
        ring_keys1,
    )?;
    require_fits(
        "context pair ring values 1",
        shape1.ring_bf16_bytes(),
        ring_values1,
    )?;
    require_fits("context pair key norm", shape0.head_dim * 2, key_norm)?;
    require_fits("context pair rope cosine", total_rope_bytes, rope_cosine)?;
    require_fits("context pair rope sine", total_rope_bytes, rope_sine)?;

    encoder.bind(0, qkv);
    encoder.bind(1, key_norm);
    encoder.bind(2, rope_cosine);
    encoder.bind(3, rope_sine);
    encoder.bind(4, ring_keys0);
    encoder.bind(5, ring_values0);
    encoder.bind(6, ring_keys1);
    encoder.bind(7, ring_values1);
    encoder.set_u32x4(
        8,
        [
            shape0.rows as u32,
            shape1.rows as u32,
            shape0.kv_heads as u32,
            shape0.head_dim as u32,
        ],
    );
    encoder.set_u32x3(
        9,
        [key_offset as u32, value_offset as u32, qkv_width as u32],
    );
    encoder.set_u32x4(
        10,
        [
            shape0.window as u32,
            ring_pos0 as u32,
            shape1.window as u32,
            ring_pos1 as u32,
        ],
    );
    encoder.dispatch_threadgroups(
        CONTEXT_KV_RING_BF16_PAIR_KERNEL,
        total_rows,
        shape0.kv_heads,
        32,
    )?;
    Ok(())
}

/// Bind and dispatch one captured target layer into its capture slice.
///
/// `hidden` is the target's own hidden width, which is the capture row's stride
/// divided by the number of captured layers. `column_offset` is where this layer
/// starts inside the row and the caller owns the layout; this only agrees with it.
///
/// A capture that does not fit the destination is refused by name rather than
/// clipped, because a clipped capture would feed the projection a row padded with
/// whatever the previous block left there.
pub fn encode_capture_gather(
    encoder: &Encoder<'_>,
    rows: usize,
    hidden: usize,
    column_offset: usize,
    layers: usize,
    slot: &Buffer,
    capture: &Buffer,
) -> Result<(), DflashError> {
    encode_capture_gather_at(
        encoder,
        0,
        rows,
        hidden,
        column_offset,
        layers,
        slot,
        capture,
    )
}

/// Bind and dispatch one captured target layer starting at `slot_row_offset`
/// into its destination column slice `[0..rows, column_offset..column_offset + hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_capture_gather_at(
    encoder: &Encoder<'_>,
    slot_row_offset: usize,
    rows: usize,
    hidden: usize,
    column_offset: usize,
    layers: usize,
    slot: &Buffer,
    capture: &Buffer,
) -> Result<(), DflashError> {
    let stride = hidden
        .checked_mul(layers)
        .ok_or(DflashError::ShapeOverflow {
            name: "capture stride",
        })?;
    let slot_rows = slot_row_offset
        .checked_add(rows)
        .ok_or(DflashError::ShapeOverflow {
            name: "capture slot rows",
        })?;
    let slot_bytes = slot_rows
        .checked_mul(hidden)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow {
            name: "capture slot",
        })?;
    let slot_byte_offset = slot_row_offset
        .checked_mul(hidden)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow {
            name: "capture slot offset",
        })?;
    let row_bytes = rows
        .checked_mul(stride)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow {
            name: "capture row",
        })?;
    require_fits("capture slot", slot_bytes, slot)?;
    require_fits("capture row", row_bytes, capture)?;
    if !column_offset.is_multiple_of(hidden) || column_offset + hidden > stride {
        return Err(DflashError::CaptureOffset {
            column_offset,
            hidden,
            stride,
        });
    }

    encoder.bind_at(0, slot, slot_byte_offset);
    encoder.bind(1, capture);
    encoder.set_u32x4(
        2,
        [
            rows as u32,
            hidden as u32,
            column_offset as u32,
            stride as u32,
        ],
    );
    encoder.set_u32x2(3, [0, 0]);
    if hidden.is_multiple_of(4) && column_offset.is_multiple_of(4) && stride.is_multiple_of(4) {
        encoder.set_u32(4, 1);
        encoder.dispatch(CAPTURE_GATHER_KERNEL, hidden / 4, rows, 1)?;
    } else {
        encoder.set_u32(4, 0);
        encoder.dispatch(CAPTURE_GATHER_KERNEL, rows, hidden, 1)?;
    }
    Ok(())
}

/// Gather `rows_per_block` contiguous rows starting at `row_offset_in_block`
/// out of each of `num_blocks` stacked `src_block_rows`-row blocks in `src`
/// into a contiguous `[num_blocks * rows_per_block, hidden]` destination buffer.
#[allow(clippy::too_many_arguments)]
pub fn encode_block_rows_gather(
    encoder: &Encoder<'_>,
    num_blocks: usize,
    src_block_rows: usize,
    row_offset_in_block: usize,
    rows_per_block: usize,
    hidden: usize,
    src: &Buffer,
    dst: &Buffer,
) -> Result<(), DflashError> {
    require_nonzero("num_blocks", num_blocks)?;
    require_nonzero("src_block_rows", src_block_rows)?;
    require_nonzero("rows_per_block", rows_per_block)?;
    require_nonzero("hidden", hidden)?;
    if row_offset_in_block.saturating_add(rows_per_block) > src_block_rows {
        return Err(DflashError::ShapeOverflow {
            name: "block gather slice",
        });
    }
    let total_src_rows =
        num_blocks
            .checked_mul(src_block_rows)
            .ok_or(DflashError::ShapeOverflow {
                name: "block gather src rows",
            })?;
    let total_dst_rows =
        num_blocks
            .checked_mul(rows_per_block)
            .ok_or(DflashError::ShapeOverflow {
                name: "block gather dst rows",
            })?;
    require_fits("block gather src", total_src_rows * hidden * 4, src)?;
    require_fits("block gather dst", total_dst_rows * hidden * 4, dst)?;

    let src_byte_offset = row_offset_in_block * hidden * 4;
    encoder.bind_at(0, src, src_byte_offset);
    encoder.bind(1, dst);
    encoder.set_u32x4(2, [total_dst_rows as u32, hidden as u32, 0, hidden as u32]);
    encoder.set_u32x2(3, [rows_per_block as u32, src_block_rows as u32]);
    if hidden.is_multiple_of(4) {
        encoder.set_u32(4, 1);
        encoder.dispatch(CAPTURE_GATHER_KERNEL, hidden / 4, total_dst_rows, 1)?;
    } else {
        encoder.set_u32(4, 0);
        encoder.dispatch(CAPTURE_GATHER_KERNEL, total_dst_rows, hidden, 1)?;
    }
    Ok(())
}

/// Bind and dispatch the greedy lattice walk.
///
/// `gate` may only stop the walk early. The kernel's choice is an argmax over
/// the scores and reads nothing from the gate's threshold, so passing
/// [`WalkGate::OFF`] and passing a threshold that never fires produce the same
/// tokens.
///
/// `count` receives how many positions the walk actually wrote. The gate stops
/// the walk partway and the tail of `tokens` keeps whatever the buffer held, so
/// the length of a proposal list cannot be read off the buffer's contents; one
/// thread runs the whole walk, so it writes the count without an atomic.
#[allow(clippy::too_many_arguments)]
pub fn encode_select_walk(
    encoder: &Encoder<'_>,
    geometry: SelectGeometry,
    ids: &Buffer,
    unary: &Buffer,
    pairs: &Buffer,
    tokens: &Buffer,
    confidence: &Buffer,
    count: &Buffer,
    gate: WalkGate,
) -> Result<(), DflashError> {
    encode_select_walk_configured(
        encoder, geometry, ids, unary, pairs, tokens, confidence, count, gate, None, 0, false,
    )
}

/// Bind and dispatch the greedy lattice walk with optional tanh softcapping
/// (`softcap_mode`: `0` = before pair correction, `1` = after pair correction)
/// and optional cumulative path-confidence gating (`cumulative_gate = true`).
#[allow(clippy::too_many_arguments)]
pub fn encode_select_walk_configured(
    encoder: &Encoder<'_>,
    geometry: SelectGeometry,
    ids: &Buffer,
    unary: &Buffer,
    pairs: &Buffer,
    tokens: &Buffer,
    confidence: &Buffer,
    count: &Buffer,
    gate: WalkGate,
    softcap: Option<f32>,
    softcap_mode: u32,
    cumulative_gate: bool,
) -> Result<(), DflashError> {
    require_fits("candidate ids", geometry.ids_bytes(), ids)?;
    require_fits("unary scores", geometry.unary_bytes(), unary)?;
    require_fits("pair table", geometry.pairs_bytes(), pairs)?;
    require_fits("proposed tokens", geometry.tokens_bytes(), tokens)?;
    require_fits("confidence", geometry.tokens_bytes(), confidence)?;
    require_fits("walk count", 4, count)?;

    let gated = if gate.threshold.is_finite() { 1 } else { 0 };
    let softcap_bits = softcap
        .filter(|&c| c.is_finite() && c > 0.0)
        .map_or(0, f32::to_bits);
    encoder.bind(0, ids);
    encoder.bind(1, unary);
    encoder.bind(2, pairs);
    encoder.bind(3, tokens);
    encoder.bind(4, confidence);
    encoder.bind(5, count);
    encoder.set_u32x4(
        6,
        [
            geometry.positions as u32,
            geometry.candidates as u32,
            gated,
            gate.threshold_bits(),
        ],
    );
    encoder.set_u32x3(7, [softcap_bits, softcap_mode, u32::from(cumulative_gate)]);
    encoder.dispatch(SELECT_WALK_KERNEL, 1, 1, 1)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Universal Q4G32 + Block-32 FWHT + Tree-Weaver Speculator Primitives
// ---------------------------------------------------------------------------

/// Whole-row FP32 RMSNorm with FP32 scales, optional FP32 biases, and shortcut modes.
pub const AFFINE_NORM_F32_KERNEL: &str = "dflash_rmsnorm_affine_f32";

/// Row-interleaved concatenated SwiGLU (`[rows, 2 * width]` -> `[rows, width]`).
pub const SWIGLU_CONCAT_F32_KERNEL: &str = "dflash_swiglu_concat_f32";

/// Universal SIMD-parallel Q4G32 projection with optional fused `fwht32_in` / `fwht32_out` / bias.
pub const Q4G32_FWHT_MATMUL_KERNEL: &str = "dflash_q4g32_fwht_matmul";

/// Exact 4-pass 8-bit radix top-K + bitonic sort (`K <= 512`, `K` power of 2).
pub const TOP_K_POOL_KERNEL: &str = "dflash_top_k_pool";

/// 2-stage parallel exact top-K Stage 1 chunk pre-filter (`K <= 256`).
pub const TOP_K_CHUNK_STAGE1_KERNEL: &str = "dflash_top_k_chunk_stage1";

/// 2-stage parallel exact top-K Stage 2 SRAM bitonic merge (`chunks * K <= 1024`).
pub const TOP_K_CHUNK_STAGE2_KERNEL: &str = "dflash_top_k_chunk_stage2";

/// Indexed Q4G64 candidate readout (`[rows, hidden] x [pool_size] -> [rows, pool_size]`).
pub const Q4G64_INDEXED_READOUT_KERNEL: &str = "dflash_q4g64_indexed_readout";

/// Weaver prefix KV split + RoPE (`pos = 0..prefix_len`, BF16 KV).
pub const WEAVER_PREFIX_KV_KERNEL: &str = "dflash_weaver_prefix_kv";

/// Weaver ancestor attention (`head_dim == 128`, `pos = depth + 1`, BF16 KV).
pub const WEAVER_ANCESTOR_ATTN_KERNEL: &str = "dflash_weaver_ancestor_attn";

/// Fused Weaver ancestor attention + optional `fwht32_in` -> per-32-group INT8 `(codes, scales)`.
pub const WEAVER_ANCESTOR_ATTN_TO_I8_G32_KERNEL: &str = "dflash_weaver_ancestor_attn_to_i8_g32";

/// Fused Q4G64 embedding gather + `fwht32_out` + affine RMSNorm + `fwht32_in` -> INT8 `(codes, scales)`.
pub const EMBED_Q4_FWHT32_RMSNORM_TO_I8_G32_KERNEL: &str =
    "dflash_embed_q4_fwht32_rmsnorm_to_i8_g32";

/// Weaver GPU state initializer (`packed_tree`, `frontier`, `slot_ancestors`, round-0 root).
pub const WEAVER_INIT_KERNEL: &str = "dflash_weaver_init";

/// Fused Weaver child selection + next-round frontier expansion.
pub const WEAVER_SELECT_FUSED_KERNEL: &str = "dflash_weaver_select_fused";

/// Shortcut residual mode for [`encode_rmsnorm_affine_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormShortcut {
    /// Normalize `x` without touching any residual buffer.
    None,
    /// Copy `x` into `residual` and normalize `residual`.
    Copy,
    /// Update `residual += x` in place and normalize `residual`.
    Add,
}

impl NormShortcut {
    fn code(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Copy => 1,
            Self::Add => 2,
        }
    }
}

/// Encode whole-row FP32 RMSNorm with FP32 `scales`, optional FP32 `biases`, and [`NormShortcut`].
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_affine_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    width: usize,
    eps: f32,
    shortcut: NormShortcut,
    x: &Buffer,
    residual: Option<&Buffer>,
    scales: &Buffer,
    biases: Option<&Buffer>,
    out: &Buffer,
) -> Result<(), DflashError> {
    require_nonzero("rows", rows)?;
    require_nonzero("width", width)?;
    let row_bytes = rows
        .checked_mul(width)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow {
            name: "affine norm",
        })?;
    require_fits("x", row_bytes, x)?;
    require_fits("scales", width * 4, scales)?;
    require_fits("out", row_bytes, out)?;
    let res_buf = match (shortcut, residual) {
        (NormShortcut::None, _) => out,
        (NormShortcut::Copy | NormShortcut::Add, Some(buf)) => {
            require_fits("residual", row_bytes, buf)?;
            buf
        }
        (NormShortcut::Copy | NormShortcut::Add, None) => {
            return Err(DflashError::BufferTooSmall {
                argument: "residual",
                needed: row_bytes,
                available: 0,
            });
        }
    };
    let (flags, bias_buf) = match biases {
        Some(buf) => {
            require_fits("biases", width * 4, buf)?;
            (1u32, buf)
        }
        None => (0u32, scales),
    };
    encoder.bind(0, x);
    encoder.bind(1, res_buf);
    encoder.bind(2, scales);
    encoder.bind(3, bias_buf);
    encoder.bind(4, out);
    encoder.set_u32x4(5, [rows as u32, width as u32, shortcut.code(), flags]);
    encoder.set_f32(6, eps);
    encoder.dispatch_threadgroups(AFFINE_NORM_F32_KERNEL, rows, 1, 256)?;
    Ok(())
}

/// Encode row-interleaved concatenated SwiGLU (`[rows, 2 * width]` -> `[rows, width]`).
pub fn encode_swiglu_concat_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    width: usize,
    gate_up: &Buffer,
    out: &Buffer,
) -> Result<(), DflashError> {
    require_nonzero("rows", rows)?;
    require_nonzero("width", width)?;
    let in_bytes = rows
        .checked_mul(width)
        .and_then(|v| v.checked_mul(8))
        .ok_or(DflashError::ShapeOverflow {
            name: "swiglu_concat in",
        })?;
    let out_bytes = rows * width * 4;
    require_fits("gate_up", in_bytes, gate_up)?;
    require_fits("out", out_bytes, out)?;
    encoder.bind(0, gate_up);
    encoder.bind(1, out);
    encoder.set_u32x2(2, [rows as u32, width as u32]);
    encoder.dispatch(SWIGLU_CONCAT_F32_KERNEL, width, rows, 1)?;
    Ok(())
}

/// Encode universal SIMD-parallel Q4G32 projection with optional `fwht32_in`, `fwht32_out`,
/// BF16 `linear_bias`, and `add_residual`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4g32_fwht_matmul(
    encoder: &Encoder<'_>,
    rows: usize,
    out_features: usize,
    in_features: usize,
    out_stride: usize,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    in_signs: Option<&Buffer>,
    out_signs: Option<&Buffer>,
    linear_bias: Option<&Buffer>,
    add_residual: bool,
    out: &Buffer,
    out_offset: usize,
) -> Result<(), DflashError> {
    require_nonzero("rows", rows)?;
    require_nonzero("out_features", out_features)?;
    require_nonzero("in_features", in_features)?;
    require_multiple("in_features and 32", in_features, 32)?;
    require_multiple("out_features and 32", out_features, 32)?;
    let stride = out_stride.max(out_features);
    let x_bytes = rows
        .checked_mul(in_features)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow { name: "q4g32 x" })?;
    let packed_bytes = out_features
        .checked_mul(in_features / 8)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow {
            name: "q4g32 packed",
        })?;
    let sb_bytes = out_features
        .checked_mul(in_features / 32)
        .and_then(|v| v.checked_mul(2))
        .ok_or(DflashError::ShapeOverflow {
            name: "q4g32 scales",
        })?;
    let out_needed = rows
        .saturating_sub(1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(out_offset))
        .and_then(|v| v.checked_add(out_features))
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow { name: "q4g32 out" })?;
    require_fits("x", x_bytes, x)?;
    require_fits("packed", packed_bytes, packed)?;
    require_fits("scales", sb_bytes, scales)?;
    require_fits("biases", sb_bytes, biases)?;
    require_fits("out", out_needed, out)?;

    let mut flags = 0u32;
    let in_signs_buf = if let Some(buf) = in_signs {
        require_fits("in_signs", (in_features / 32) * 4, buf)?;
        flags |= 1u32;
        buf
    } else {
        packed
    };
    let out_signs_buf = if let Some(buf) = out_signs {
        require_fits("out_signs", (out_features / 32) * 4, buf)?;
        flags |= 2u32;
        buf
    } else {
        packed
    };
    let bias_buf = if let Some(buf) = linear_bias {
        require_fits("linear_bias", out_features * 2, buf)?;
        flags |= 4u32;
        buf
    } else {
        x
    };
    if add_residual {
        flags |= 16u32;
    }

    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, biases);
    encoder.bind(4, in_signs_buf);
    encoder.bind(5, out_signs_buf);
    encoder.bind(6, bias_buf);
    encoder.bind_at(7, out, out_offset * 4);
    encoder.set_u32x4(
        8,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.set_u32(9, flags);
    encoder.dispatch_threadgroups(
        Q4G32_FWHT_MATMUL_KERNEL,
        ceil_div(out_features, 32),
        ceil_div(rows, 8),
        256,
    )?;
    Ok(())
}

/// Extract exact sorted top-`pool_size` (`pool_size <= 512`, power of two) candidate token ids
/// and logits per row from `logits [rows, vocab]`.
pub fn encode_top_k_pool(
    encoder: &Encoder<'_>,
    rows: usize,
    vocab: usize,
    pool_size: usize,
    logits: &Buffer,
    ids: &Buffer,
    scores: &Buffer,
) -> Result<(), DflashError> {
    encode_top_k_pool_with_workspace(encoder, rows, vocab, pool_size, logits, None, ids, scores)
}

/// Extract exact sorted top-`pool_size` candidate token ids and logits per row, using a 2-stage
/// multi-core chunk pre-filter (`4` chunks/row) when `workspace` is supplied and `vocab >= 16384`.
#[allow(clippy::too_many_arguments)]
pub fn encode_top_k_pool_with_workspace(
    encoder: &Encoder<'_>,
    rows: usize,
    vocab: usize,
    pool_size: usize,
    logits: &Buffer,
    workspace: Option<&Buffer>,
    ids: &Buffer,
    scores: &Buffer,
) -> Result<(), DflashError> {
    require_nonzero("rows", rows)?;
    require_nonzero("vocab", vocab)?;
    require_nonzero("pool_size", pool_size)?;
    if pool_size > 512 {
        return Err(DflashError::TooManyCandidates {
            candidates: pool_size,
            maximum: 512,
        });
    }
    let logits_bytes = rows
        .checked_mul(vocab)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow {
            name: "top_k logits",
        })?;
    let out_bytes = rows * pool_size * 4;
    require_fits("logits", logits_bytes, logits)?;
    require_fits("ids", out_bytes, ids)?;
    require_fits("scores", out_bytes, scores)?;

    const CHUNKS: usize = 4;
    if let Some(ws) = workspace {
        let stage1_bytes = rows * CHUNKS * pool_size * 8;
        if vocab >= 16_384 && pool_size <= 512 && ws.len() >= stage1_bytes {
            encoder.bind(0, logits);
            encoder.bind(1, ws);
            encoder.set_u32x4(
                2,
                [rows as u32, vocab as u32, pool_size as u32, CHUNKS as u32],
            );
            encoder.dispatch_threadgroups(TOP_K_CHUNK_STAGE1_KERNEL, CHUNKS, rows, 256)?;

            encoder.bind(0, ws);
            encoder.bind(1, ids);
            encoder.bind(2, scores);
            encoder.set_u32x4(
                3,
                [
                    rows as u32,
                    vocab as u32,
                    pool_size as u32,
                    (CHUNKS * pool_size) as u32,
                ],
            );
            encoder.dispatch_threadgroups(TOP_K_CHUNK_STAGE2_KERNEL, rows, 1, 512)?;
            return Ok(());
        }
    }

    encoder.bind(0, logits);
    encoder.bind(1, ids);
    encoder.bind(2, scores);
    encoder.set_u32x3(3, [rows as u32, vocab as u32, pool_size as u32]);
    encoder.dispatch_threadgroups(TOP_K_POOL_KERNEL, rows, 1, 512)?;
    Ok(())
}

/// Encode indexed Q4G64 candidate readout (`[rows, hidden] x [rows, pool_size] -> [rows, pool_size]`).
/// Pass `id_row_stride = 0` when all `rows` share row `0` of `candidate_ids` (e.g. Weaver round 0).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4g64_indexed_readout(
    encoder: &Encoder<'_>,
    rows: usize,
    pool_size: usize,
    hidden: usize,
    vocab: usize,
    id_row_stride: usize,
    queries: &Buffer,
    candidate_ids: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    in_signs: Option<&Buffer>,
    out: &Buffer,
) -> Result<(), DflashError> {
    require_nonzero("rows", rows)?;
    require_nonzero("pool_size", pool_size)?;
    require_nonzero("hidden", hidden)?;
    require_nonzero("vocab", vocab)?;
    require_multiple("hidden and 64", hidden, 64)?;
    require_fits("queries", rows * hidden * 4, queries)?;
    let need_ids = ((rows - 1) * id_row_stride + pool_size) * 4;
    require_fits("candidate_ids", need_ids, candidate_ids)?;
    require_fits("packed", vocab * (hidden / 8) * 4, packed)?;
    require_fits("scales", vocab * (hidden / 64) * 2, scales)?;
    require_fits("biases", vocab * (hidden / 64) * 2, biases)?;
    require_fits("out", rows * pool_size * 4, out)?;

    let (has_in_fwht, signs_buf) = if let Some(buf) = in_signs {
        require_fits("in_signs", (hidden / 32) * 4, buf)?;
        (1u32, buf)
    } else {
        (0u32, packed)
    };

    encoder.bind(0, queries);
    encoder.bind(1, candidate_ids);
    encoder.bind(2, packed);
    encoder.bind(3, scales);
    encoder.bind(4, biases);
    encoder.bind(5, signs_buf);
    encoder.bind(6, out);
    encoder.set_u32x4(
        7,
        [rows as u32, pool_size as u32, hidden as u32, vocab as u32],
    );
    encoder.set_u32x2(8, [id_row_stride as u32, has_in_fwht]);
    encoder.dispatch_threadgroups(
        Q4G64_INDEXED_READOUT_KERNEL,
        ceil_div(pool_size, 8),
        rows,
        256,
    )?;
    Ok(())
}

/// Encode Weaver prefix KV split + RoPE (`pos = 0..prefix_len`, `head_dim == 128`).
#[allow(clippy::too_many_arguments)]
pub fn encode_weaver_prefix_kv(
    encoder: &Encoder<'_>,
    prefix_len: usize,
    num_heads: usize,
    head_dim: usize,
    qkv: &Buffer,
    inv_freq: &Buffer,
    prefix_k: &Buffer,
    prefix_v: &Buffer,
) -> Result<(), DflashError> {
    require_nonzero("prefix_len", prefix_len)?;
    require_nonzero("num_heads", num_heads)?;
    if head_dim != 128 {
        return Err(DflashError::UnsupportedHeads {
            name: "weaver head_dim",
            found: head_dim,
            wanted: 128,
        });
    }
    let model_dim = num_heads * head_dim;
    require_fits("qkv", prefix_len * 3 * model_dim * 4, qkv)?;
    require_fits("inv_freq", (head_dim / 2) * 4, inv_freq)?;
    let kv_bytes = prefix_len * model_dim * 2;
    require_fits("prefix_k", kv_bytes, prefix_k)?;
    require_fits("prefix_v", kv_bytes, prefix_v)?;

    encoder.bind(0, qkv);
    encoder.bind(1, inv_freq);
    encoder.bind(2, prefix_k);
    encoder.bind(3, prefix_v);
    encoder.set_u32x3(4, [prefix_len as u32, num_heads as u32, head_dim as u32]);
    encoder.dispatch_threadgroups(WEAVER_PREFIX_KV_KERNEL, num_heads, prefix_len, 32)?;
    Ok(())
}

/// Encode Weaver ancestor attention (`head_dim == 128`, `pos = depth + 1`).
#[allow(clippy::too_many_arguments)]
pub fn encode_weaver_ancestor_attn(
    encoder: &Encoder<'_>,
    rows: usize,
    prefix_len: usize,
    ancestor_stride: usize,
    node_capacity: usize,
    num_heads: usize,
    head_dim: usize,
    max_depth: usize,
    scale: f32,
    qkv: &Buffer,
    prefix_k: &Buffer,
    prefix_v: &Buffer,
    node_k: &Buffer,
    node_v: &Buffer,
    inv_freq: &Buffer,
    node_metadata: &Buffer,
    ancestor_indices: &Buffer,
    node_valid: &Buffer,
    out: &Buffer,
) -> Result<(), DflashError> {
    require_nonzero("rows", rows)?;
    require_nonzero("prefix_len", prefix_len)?;
    require_nonzero("ancestor_stride", ancestor_stride)?;
    require_nonzero("node_capacity", node_capacity)?;
    require_nonzero("num_heads", num_heads)?;
    if head_dim != 128 {
        return Err(DflashError::UnsupportedHeads {
            name: "weaver head_dim",
            found: head_dim,
            wanted: 128,
        });
    }
    let model_dim = num_heads * head_dim;
    require_fits("qkv", rows * 3 * model_dim * 4, qkv)?;
    require_fits("prefix_k", prefix_len * model_dim * 2, prefix_k)?;
    require_fits("prefix_v", prefix_len * model_dim * 2, prefix_v)?;
    require_fits("node_k", node_capacity * model_dim * 2, node_k)?;
    require_fits("node_v", node_capacity * model_dim * 2, node_v)?;
    require_fits("inv_freq", (head_dim / 2) * 4, inv_freq)?;
    require_fits("node_metadata", 3 * rows * 4, node_metadata)?;
    require_fits(
        "ancestor_indices",
        rows * ancestor_stride * 4,
        ancestor_indices,
    )?;
    require_fits("node_valid", rows * 4, node_valid)?;
    require_fits("out", rows * model_dim * 4, out)?;

    encoder.bind(0, qkv);
    encoder.bind(1, prefix_k);
    encoder.bind(2, prefix_v);
    encoder.bind(3, node_k);
    encoder.bind(4, node_v);
    encoder.bind(5, inv_freq);
    encoder.bind(6, node_metadata);
    encoder.bind(7, ancestor_indices);
    encoder.bind(8, node_valid);
    encoder.bind(9, out);
    encoder.set_u32x4(
        10,
        [
            rows as u32,
            prefix_len as u32,
            ancestor_stride as u32,
            node_capacity as u32,
        ],
    );
    encoder.set_u32x3(11, [num_heads as u32, head_dim as u32, max_depth as u32]);
    encoder.set_f32(12, scale);
    encoder.dispatch_threadgroups(WEAVER_ANCESTOR_ATTN_KERNEL, num_heads, rows, 32)?;
    Ok(())
}

/// Encode Weaver GPU tree & frontier state initialization.
#[allow(clippy::too_many_arguments)]
pub fn encode_weaver_init(
    encoder: &Encoder<'_>,
    tree_slot_count: usize,
    frontier_capacity: usize,
    ancestor_stride: usize,
    expand_per_round: usize,
    tokens: &Buffer,
    packed_tree: &Buffer,
    frontier: &Buffer,
    slot_ancestors: &Buffer,
    node_token_ids: &Buffer,
    node_metadata: &Buffer,
    node_ancestor_indices: &Buffer,
    node_valid: &Buffer,
) -> Result<(), DflashError> {
    require_nonzero("tree_slot_count", tree_slot_count)?;
    require_nonzero("frontier_capacity", frontier_capacity)?;
    require_nonzero("ancestor_stride", ancestor_stride)?;
    require_nonzero("expand_per_round", expand_per_round)?;
    require_fits("tokens", 4, tokens)?;
    require_fits("packed_tree", 6 * tree_slot_count * 4, packed_tree)?;
    require_fits("frontier", 7 * frontier_capacity * 4, frontier)?;
    require_fits(
        "slot_ancestors",
        tree_slot_count * ancestor_stride * 4,
        slot_ancestors,
    )?;
    require_fits("node_token_ids", expand_per_round * 4, node_token_ids)?;
    require_fits("node_metadata", 3 * expand_per_round * 4, node_metadata)?;
    require_fits(
        "node_ancestor_indices",
        expand_per_round * ancestor_stride * 4,
        node_ancestor_indices,
    )?;
    require_fits("node_valid", expand_per_round * 4, node_valid)?;

    encoder.bind(0, tokens);
    encoder.bind(1, packed_tree);
    encoder.bind(2, frontier);
    encoder.bind(3, slot_ancestors);
    encoder.bind(4, node_token_ids);
    encoder.bind(5, node_metadata);
    encoder.bind(6, node_ancestor_indices);
    encoder.bind(7, node_valid);
    encoder.set_u32x4(
        8,
        [
            tree_slot_count as u32,
            frontier_capacity as u32,
            ancestor_stride as u32,
            expand_per_round as u32,
        ],
    );
    encoder.dispatch_threadgroups(WEAVER_INIT_KERNEL, 1, 1, 256)?;
    Ok(())
}

/// Encode fused Weaver child selection + next-round frontier expansion.
#[allow(clippy::too_many_arguments)]
pub fn encode_weaver_select_fused(
    encoder: &Encoder<'_>,
    children_rows: usize,
    children_from_pool: bool,
    pool_size: usize,
    expand_width: usize,
    frontier_capacity: usize,
    tree_slot_count: usize,
    next_node_count: usize,
    next_batch_start: usize,
    ancestor_stride: usize,
    lookahead_count: usize,
    candidate_depth_count: usize,
    residual_logits: &Buffer,
    frontier: &Buffer,
    packed_tree: &Buffer,
    slot_ancestors: &Buffer,
    node_token_ids: &Buffer,
    node_metadata: &Buffer,
    node_ancestor_indices: &Buffer,
    node_valid: &Buffer,
    candidate_pool_ids: &Buffer,
    candidate_pool_logits: &Buffer,
    node_candidate_ids: &Buffer,
    node_candidate_logits: &Buffer,
) -> Result<(), DflashError> {
    require_nonzero("children_rows", children_rows)?;
    require_nonzero("pool_size", pool_size)?;
    require_nonzero("expand_width", expand_width)?;
    require_nonzero("frontier_capacity", frontier_capacity)?;
    require_nonzero("tree_slot_count", tree_slot_count)?;
    require_fits(
        "residual_logits",
        children_rows * pool_size * 4,
        residual_logits,
    )?;
    require_fits("frontier", 7 * frontier_capacity * 4, frontier)?;
    require_fits("packed_tree", 6 * tree_slot_count * 4, packed_tree)?;
    require_fits(
        "slot_ancestors",
        tree_slot_count * ancestor_stride * 4,
        slot_ancestors,
    )?;
    let meta_rows = children_rows.max(next_node_count).max(1);
    require_fits("node_token_ids", meta_rows * 4, node_token_ids)?;
    require_fits("node_metadata", 3 * meta_rows * 4, node_metadata)?;
    require_fits(
        "node_ancestor_indices",
        meta_rows * ancestor_stride * 4,
        node_ancestor_indices,
    )?;
    require_fits("node_valid", meta_rows * 4, node_valid)?;
    require_fits(
        "candidate_pool_ids",
        candidate_depth_count * pool_size * 4,
        candidate_pool_ids,
    )?;
    require_fits(
        "candidate_pool_logits",
        candidate_depth_count * pool_size * 4,
        candidate_pool_logits,
    )?;
    require_fits(
        "node_candidate_ids",
        meta_rows * pool_size * 4,
        node_candidate_ids,
    )?;
    require_fits(
        "node_candidate_logits",
        meta_rows * pool_size * 4,
        node_candidate_logits,
    )?;

    encoder.bind(0, residual_logits);
    encoder.bind(1, frontier);
    encoder.bind(2, packed_tree);
    encoder.bind(3, slot_ancestors);
    encoder.bind(4, node_token_ids);
    encoder.bind(5, node_metadata);
    encoder.bind(6, node_ancestor_indices);
    encoder.bind(7, node_valid);
    encoder.bind(8, candidate_pool_ids);
    encoder.bind(9, candidate_pool_logits);
    encoder.bind(10, node_candidate_ids);
    encoder.bind(11, node_candidate_logits);
    encoder.set_u32x4(
        12,
        [
            children_rows as u32,
            u32::from(children_from_pool),
            pool_size as u32,
            expand_width as u32,
        ],
    );
    encoder.set_u32x4(
        13,
        [
            frontier_capacity as u32,
            tree_slot_count as u32,
            next_node_count as u32,
            next_batch_start as u32,
        ],
    );
    encoder.set_u32x3(
        14,
        [
            ancestor_stride as u32,
            lookahead_count as u32,
            candidate_depth_count as u32,
        ],
    );
    encoder.dispatch_threadgroups(WEAVER_SELECT_FUSED_KERNEL, 1, 1, 256)?;
    Ok(())
}

/// Kernel staging `[rows, hidden]` FP32 target captures into a `[window, stride]` BF16 ring.
pub const CAPTURE_STAGE_BF16_RING_KERNEL: &str = "dflash_capture_stage_bf16_ring";
/// Kernel unstaging `[rows, stride]` rows from a `[window, stride]` BF16 ring into FP32.
pub const CAPTURE_UNSTAGE_BF16_RING_KERNEL: &str = "dflash_capture_unstage_bf16_ring";

/// Stage `[slot_row_offset .. slot_row_offset + rows, hidden]` from `slot` (`f32`) into
/// `ring_bf16` (`[window, layers * hidden]` `bf16`) at `column_offset` starting at `ring_base`.
#[allow(clippy::too_many_arguments)]
pub fn encode_capture_stage_bf16_ring(
    encoder: &Encoder<'_>,
    slot_row_offset: usize,
    rows: usize,
    hidden: usize,
    column_offset: usize,
    layers: usize,
    window: usize,
    ring_base: u64,
    slot: &Buffer,
    ring_bf16: &Buffer,
) -> Result<(), DflashError> {
    if rows == 0 {
        return Ok(());
    }
    require_nonzero("hidden", hidden)?;
    require_nonzero("window", window)?;
    let stride = hidden
        .checked_mul(layers)
        .ok_or(DflashError::ShapeOverflow {
            name: "capture stage stride",
        })?;
    let slot_rows = slot_row_offset
        .checked_add(rows)
        .ok_or(DflashError::ShapeOverflow {
            name: "capture stage slot rows",
        })?;
    let slot_bytes = slot_rows
        .checked_mul(hidden)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow {
            name: "capture stage slot bytes",
        })?;
    let slot_byte_offset = slot_row_offset
        .checked_mul(hidden)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow {
            name: "capture stage slot offset",
        })?;
    let ring_bytes = window
        .checked_mul(stride)
        .and_then(|v| v.checked_mul(2))
        .ok_or(DflashError::ShapeOverflow {
            name: "capture stage ring bytes",
        })?;
    require_fits("capture stage slot", slot_bytes, slot)?;
    require_fits("capture stage ring_bf16", ring_bytes, ring_bf16)?;
    if !column_offset.is_multiple_of(hidden) || column_offset + hidden > stride {
        return Err(DflashError::CaptureOffset {
            column_offset,
            hidden,
            stride,
        });
    }
    let vec4 =
        hidden.is_multiple_of(4) && column_offset.is_multiple_of(4) && stride.is_multiple_of(4);
    encoder.bind_at(0, slot, slot_byte_offset);
    encoder.bind(1, ring_bf16);
    encoder.set_u32x4(
        2,
        [
            rows as u32,
            hidden as u32,
            column_offset as u32,
            stride as u32,
        ],
    );
    encoder.set_u32x4(
        3,
        [
            window as u32,
            ring_base as u32,
            (ring_base >> 32) as u32,
            u32::from(vec4),
        ],
    );
    if vec4 {
        encoder.dispatch(CAPTURE_STAGE_BF16_RING_KERNEL, hidden / 4, rows, 1)?;
    } else {
        encoder.dispatch(CAPTURE_STAGE_BF16_RING_KERNEL, rows, hidden, 1)?;
    }
    Ok(())
}

/// Unstage `[0..rows, stride]` from `ring_bf16` (`[window, stride]` `bf16`) starting at
/// `ring_base` into `dst_f32` (`[rows, stride]` `f32`).
pub fn encode_capture_unstage_bf16_ring(
    encoder: &Encoder<'_>,
    rows: usize,
    stride: usize,
    window: usize,
    ring_base: u64,
    ring_bf16: &Buffer,
    dst_f32: &Buffer,
) -> Result<(), DflashError> {
    if rows == 0 {
        return Ok(());
    }
    require_nonzero("stride", stride)?;
    require_nonzero("window", window)?;
    let ring_bytes = window
        .checked_mul(stride)
        .and_then(|v| v.checked_mul(2))
        .ok_or(DflashError::ShapeOverflow {
            name: "capture unstage ring bytes",
        })?;
    let dst_bytes = rows
        .checked_mul(stride)
        .and_then(|v| v.checked_mul(4))
        .ok_or(DflashError::ShapeOverflow {
            name: "capture unstage dst bytes",
        })?;
    require_fits("capture unstage ring_bf16", ring_bytes, ring_bf16)?;
    require_fits("capture unstage dst_f32", dst_bytes, dst_f32)?;
    let vec4 = stride.is_multiple_of(4);
    encoder.bind(0, ring_bf16);
    encoder.bind(1, dst_f32);
    encoder.set_u32x4(
        2,
        [rows as u32, stride as u32, window as u32, u32::from(vec4)],
    );
    encoder.set_u32x2(3, [ring_base as u32, (ring_base >> 32) as u32]);
    if vec4 {
        encoder.dispatch(CAPTURE_UNSTAGE_BF16_RING_KERNEL, stride / 4, rows, 1)?;
    } else {
        encoder.dispatch(CAPTURE_UNSTAGE_BF16_RING_KERNEL, rows, stride, 1)?;
    }
    Ok(())
}

/// Encode fused Weaver ancestor attention (`head_dim == 128`, `pos = depth + 1`) + optional
/// `fwht32_in` (`in_signs`) -> per-32-group INT8 `(codes, scales)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_weaver_ancestor_attn_to_i8_g32(
    encoder: &Encoder<'_>,
    rows: usize,
    prefix_len: usize,
    ancestor_stride: usize,
    node_capacity: usize,
    num_heads: usize,
    head_dim: usize,
    max_depth: usize,
    storage_rows: usize,
    scale: f32,
    qkv: &Buffer,
    prefix_k: &Buffer,
    prefix_v: &Buffer,
    node_k: &Buffer,
    node_v: &Buffer,
    inv_freq: &Buffer,
    node_metadata: &Buffer,
    ancestor_indices: &Buffer,
    node_valid: &Buffer,
    in_signs: Option<&Buffer>,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), DflashError> {
    require_nonzero("rows", rows)?;
    require_nonzero("prefix_len", prefix_len)?;
    require_nonzero("ancestor_stride", ancestor_stride)?;
    require_nonzero("node_capacity", node_capacity)?;
    require_nonzero("num_heads", num_heads)?;
    if head_dim != 128 {
        return Err(DflashError::UnsupportedHeads {
            name: "weaver head_dim",
            found: head_dim,
            wanted: 128,
        });
    }
    let model_dim = num_heads * head_dim;
    require_fits("qkv", rows * 3 * model_dim * 4, qkv)?;
    require_fits("prefix_k", prefix_len * model_dim * 2, prefix_k)?;
    require_fits("prefix_v", prefix_len * model_dim * 2, prefix_v)?;
    require_fits("node_k", node_capacity * model_dim * 2, node_k)?;
    require_fits("node_v", node_capacity * model_dim * 2, node_v)?;
    require_fits("inv_freq", (head_dim / 2) * 4, inv_freq)?;
    require_fits("node_metadata", 3 * rows * 4, node_metadata)?;
    require_fits(
        "ancestor_indices",
        rows * ancestor_stride * 4,
        ancestor_indices,
    )?;
    require_fits("node_valid", rows * 4, node_valid)?;
    require_fits("codes", rows * model_dim, codes)?;
    require_fits("scales", (model_dim / 32) * storage_rows * 8, scales)?;
    let (signs_flag, signs_buf) = if let Some(s) = in_signs {
        require_fits("in_signs", (model_dim / 32) * 4, s)?;
        (0x8000_0000u32, s)
    } else {
        (0u32, inv_freq)
    };

    encoder.bind(0, qkv);
    encoder.bind(1, prefix_k);
    encoder.bind(2, prefix_v);
    encoder.bind(3, node_k);
    encoder.bind(4, node_v);
    encoder.bind(5, inv_freq);
    encoder.bind(6, node_metadata);
    encoder.bind(7, ancestor_indices);
    encoder.bind(8, node_valid);
    encoder.bind(9, signs_buf);
    encoder.bind(10, codes);
    encoder.bind(11, scales);
    encoder.set_u32x4(
        12,
        [
            rows as u32,
            prefix_len as u32,
            ancestor_stride as u32,
            node_capacity as u32,
        ],
    );
    encoder.set_u32x4(
        13,
        [
            num_heads as u32,
            head_dim as u32,
            max_depth as u32,
            (storage_rows as u32) | signs_flag,
        ],
    );
    encoder.set_f32(14, scale);
    encoder.dispatch_threadgroups(WEAVER_ANCESTOR_ATTN_TO_I8_G32_KERNEL, num_heads, rows, 32)?;
    Ok(())
}

/// Encode fused Q4G64 embedding gather + optional `fwht32_out` + affine RMSNorm + optional
/// `fwht32_in` -> per-32-group INT8 `(codes, scales)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_embed_q4_fwht32_rmsnorm_to_i8_g32(
    encoder: &Encoder<'_>,
    rows: usize,
    vocab: usize,
    hidden: usize,
    storage_rows: usize,
    eps: f32,
    packed: &Buffer,
    emb_scales: &Buffer,
    emb_biases: &Buffer,
    tokens: &Buffer,
    embed_out_signs: Option<&Buffer>,
    norm_scales: &Buffer,
    norm_biases: Option<&Buffer>,
    proj_in_signs: Option<&Buffer>,
    tmp_row: &Buffer,
    codes: &Buffer,
    out_scales: &Buffer,
) -> Result<(), DflashError> {
    if rows == 0 {
        return Ok(());
    }
    require_nonzero("vocab", vocab)?;
    require_nonzero("hidden", hidden)?;
    if !hidden.is_multiple_of(64) {
        return Err(DflashError::UnsupportedHeads {
            name: "embed hidden multiple of 64",
            found: hidden,
            wanted: hidden.div_ceil(64) * 64,
        });
    }
    require_fits("packed", vocab * (hidden / 8) * 4, packed)?;
    require_fits("emb_scales", vocab * (hidden / 64) * 2, emb_scales)?;
    require_fits("emb_biases", vocab * (hidden / 64) * 2, emb_biases)?;
    require_fits("tokens", rows * 4, tokens)?;
    require_fits("norm_scales", hidden * 4, norm_scales)?;
    require_fits("tmp_row", rows * hidden * 4, tmp_row)?;
    require_fits("codes", rows * hidden, codes)?;
    require_fits("out_scales", (hidden / 32) * storage_rows * 8, out_scales)?;

    let mut flags = 0u32;
    let emb_s_buf = if let Some(s) = embed_out_signs {
        require_fits("embed_out_signs", (hidden / 32) * 4, s)?;
        flags |= 1u32;
        s
    } else {
        norm_scales
    };
    let norm_b_buf = if let Some(b) = norm_biases {
        require_fits("norm_biases", hidden * 4, b)?;
        flags |= 2u32;
        b
    } else {
        norm_scales
    };
    let proj_s_buf = if let Some(s) = proj_in_signs {
        require_fits("proj_in_signs", (hidden / 32) * 4, s)?;
        flags |= 4u32;
        s
    } else {
        norm_scales
    };

    encoder.bind(0, packed);
    encoder.bind(1, emb_scales);
    encoder.bind(2, emb_biases);
    encoder.bind(3, tokens);
    encoder.bind(4, emb_s_buf);
    encoder.bind(5, norm_scales);
    encoder.bind(6, norm_b_buf);
    encoder.bind(7, proj_s_buf);
    encoder.bind(8, tmp_row);
    encoder.bind(9, codes);
    encoder.bind(10, out_scales);
    encoder.set_u32x4(11, [rows as u32, hidden as u32, storage_rows as u32, flags]);
    encoder.set_f32(12, eps);
    encoder.dispatch_threadgroups(EMBED_Q4_FWHT32_RMSNORM_TO_I8_G32_KERNEL, 1, rows, 256)?;
    Ok(())
}
