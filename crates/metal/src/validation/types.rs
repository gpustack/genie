//! The vocabulary the gate speaks.
//!
//! A case names an operator, a shape, a dtype and a stride. Those four facts
//! are what the gate varies, and they are also what the cache key binds: two
//! cases that agree on all of them are the same computation and may share a
//! compiled pipeline.
//!
//! The dtypes here are the ones the kernels actually serve. The quantized
//! entries are not decoration: affine 4-bit with group 64 is the layout the
//! converted target ships in, and `u8` is the byte FP8 E4M3 weights are
//! stored as.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::identity::GpuFamily;

/// The operator a case exercises.
///
/// The set is closed. Every variant names a kernel that is committed to this
/// repository, and the gate knows one independent host implementation of each
/// of them. A new operator is a new variant and a new host program, not a
/// string that means nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Operator {
    /// `scale_add`: `output[index] = input[index] * kScale + 1.0`.
    ///
    /// The one committed kernel with a function constant, so it is the one the
    /// per-key numeric validation is written against.
    ScaleAdd,
    /// `conv1d_silu`: the causal depthwise convolution with a SiLU.
    ///
    /// It reads a `[3, channels]` state and writes it back, which makes it the
    /// operator the stateful checks are written against.
    Conv1dSilu,
}

impl Operator {
    /// Every operator the gate knows.
    pub const ALL: [Operator; 2] = [Operator::ScaleAdd, Operator::Conv1dSilu];

    /// The name this operator is written under.
    pub fn name(self) -> &'static str {
        match self {
            Self::ScaleAdd => "scale_add",
            Self::Conv1dSilu => "conv1d_silu",
        }
    }

    /// The MSL entry point this operator is implemented by.
    pub fn function_name(self) -> &'static str {
        match self {
            Self::ScaleAdd => "scale_add",
            Self::Conv1dSilu => "conv1d_silu",
        }
    }

    /// Whether this operator reads and writes a state buffer.
    pub fn is_stateful(self) -> bool {
        match self {
            Self::ScaleAdd => false,
            Self::Conv1dSilu => true,
        }
    }
}

impl fmt::Display for Operator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A kernel shape: how many rows and columns the case runs over, and the tile
/// the kernel works in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct KernelShape {
    rows: usize,
    cols: usize,
    tile: usize,
}

impl KernelShape {
    /// A shape over `rows` by `cols` elements, worked in tiles of `tile`
    /// columns.
    pub fn new(rows: usize, cols: usize, tile: usize) -> Self {
        Self { rows, cols, tile }
    }

    /// How many rows the case runs over.
    pub fn rows(self) -> usize {
        self.rows
    }

    /// How many columns the case runs over.
    pub fn cols(self) -> usize {
        self.cols
    }

    /// How many columns one tile covers.
    pub fn tile(self) -> usize {
        self.tile
    }

    /// How many elements the shape holds.
    pub fn element_count(self) -> usize {
        self.rows * self.cols
    }

    /// How many tiles the columns are worked in.
    ///
    /// A shape that is not a whole number of tiles has a trailing partial
    /// tile, and that tile is the case the gate cares about.
    pub fn tile_count(self) -> usize {
        if self.tile == 0 {
            return 0;
        }
        self.cols.div_ceil(self.tile)
    }

    /// How many columns the trailing partial tile holds.
    ///
    /// Zero means the shape is a whole number of tiles.
    pub fn tail_columns(self) -> usize {
        if self.tile == 0 {
            return 0;
        }
        self.cols % self.tile
    }

    /// Whether the shape leaves a trailing partial tile.
    pub fn has_tail(self) -> bool {
        self.tail_columns() != 0
    }
}

/// The element type a case runs in.
///
/// Every entry names a layout the kernels actually serve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum KernelDtype {
    /// 32-bit float. The state, the scales and the activations.
    F32,
    /// 16-bit float.
    F16,
    /// bfloat16. The weights the drafter and the target retain.
    Bf16,
    /// 8-bit signed integer. The quantized key-value pages.
    I8,
    /// 8-bit unsigned integer. The byte FP8 E4M3 weights are stored as.
    U8,
    /// 32-bit unsigned integer.
    U32,
    /// Affine 4-bit with a scale and a bias per group of 64.
    U4Group64,
}

impl KernelDtype {
    /// The quantization group the layout uses.
    ///
    /// Sixty-four is the group the converted target ships with.
    pub const QUANT_GROUP: usize = 64;

    /// Every dtype the gate covers.
    pub const ALL: [KernelDtype; 7] = [
        KernelDtype::F32,
        KernelDtype::F16,
        KernelDtype::Bf16,
        KernelDtype::I8,
        KernelDtype::U8,
        KernelDtype::U32,
        KernelDtype::U4Group64,
    ];

    /// The name this dtype is written under.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::U32 => "u32",
            Self::U4Group64 => "u4_group64",
        }
    }

    /// How many bits one element occupies.
    pub fn size_bits(self) -> usize {
        match self {
            Self::F32 => 32,
            Self::F16 => 16,
            Self::Bf16 => 16,
            Self::I8 => 8,
            Self::U8 => 8,
            Self::U32 => 32,
            Self::U4Group64 => 4,
        }
    }

    /// Whether the layout is quantized.
    pub fn is_quantized(self) -> bool {
        matches!(self, Self::U4Group64 | Self::U8 | Self::I8)
    }

    /// The quantization group this layout uses, or zero when it has none.
    pub fn group_size(self) -> usize {
        match self {
            Self::U4Group64 => Self::QUANT_GROUP,
            _ => 0,
        }
    }
}

impl fmt::Display for KernelDtype {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// The byte stride a case's buffers are laid out with.
///
/// The stride is expressed in elements, not bytes, so a case states the shape
/// of its own memory rather than a byte count that depends on the dtype. A
/// padded stride leaves gaps between the rows, and the gaps carry a value no
/// correct program can produce, so a program that reads the wrong stride
/// cannot pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Stride {
    row: usize,
    col: usize,
}

impl Stride {
    /// A stride with the given row and column distances.
    pub fn new(row: usize, col: usize) -> Self {
        Self { row, col }
    }

    /// The stride of a buffer with no gaps.
    pub fn contiguous(cols: usize) -> Self {
        Self { row: cols, col: 1 }
    }

    /// The distance between two row starts, in elements.
    pub fn row(self) -> usize {
        self.row
    }

    /// The distance between two columns, in elements.
    pub fn col(self) -> usize {
        self.col
    }

    /// Where element `(row, column)` lives in the buffer.
    pub fn offset(self, row: usize, column: usize) -> usize {
        row * self.row + column * self.col
    }

    /// How many elements a buffer of `rows` rows holds under this stride.
    pub fn buffer_len(self, rows: usize) -> usize {
        rows * self.row
    }
}

/// The numeric tolerance one operator is checked against.
///
/// A value passes when its absolute error is within `max_abs` **or** its
/// relative error is within `max_rel`. Requiring both would fail every value
/// whose expected magnitude is near zero, which is exactly where the absolute
/// error is the meaningful measure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Threshold {
    max_abs: f32,
    max_rel: f32,
}

impl Threshold {
    /// A threshold with the given absolute and relative bounds.
    pub fn new(max_abs: f32, max_rel: f32) -> Self {
        Self { max_abs, max_rel }
    }

    /// A threshold that admits no difference at all.
    pub fn exact() -> Self {
        Self::new(0.0, 0.0)
    }

    /// The absolute bound.
    pub fn max_abs(self) -> f32 {
        self.max_abs
    }

    /// The relative bound.
    pub fn max_rel(self) -> f32 {
        self.max_rel
    }
}

/// How a non-finite value is judged.
///
/// "Must match" treats two NaNs as equal and two infinities of the same sign
/// as equal. "Ignore" leaves them out of the comparison and counts them, so a
/// report says how many were skipped rather than silently dropping them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonFinitePolicy {
    /// The candidate must produce the same non-finite value.
    MustMatch,
    /// The value is left out of the comparison and counted.
    Ignore,
}

/// The numeric policy one operator is checked under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NumericPolicy {
    nan: NonFinitePolicy,
    infinity: NonFinitePolicy,
}

impl NumericPolicy {
    /// A policy with both rules stated.
    pub fn new(nan: NonFinitePolicy, infinity: NonFinitePolicy) -> Self {
        Self { nan, infinity }
    }

    /// A policy that requires NaN and infinity to match.
    pub fn strict() -> Self {
        Self::new(NonFinitePolicy::MustMatch, NonFinitePolicy::MustMatch)
    }

    /// The rule for NaN.
    pub fn nan(self) -> NonFinitePolicy {
        self.nan
    }

    /// The rule for infinity.
    pub fn infinity(self) -> NonFinitePolicy {
        self.infinity
    }
}

impl Default for NumericPolicy {
    fn default() -> Self {
        Self::strict()
    }
}

/// The GPU family a candidate's pipeline is compiled for.
///
/// This is the same family vocabulary the pipeline key uses, so a candidate
/// key and a baseline key speak about the hardware in one language.
pub fn gpu_family_name(family: GpuFamily) -> &'static str {
    family.name()
}
