//! Single Source of Truth unified Quantization × Regime × Hardware dispatch
//! table and entrypoint for dense 2D linear projections, MoE grouped paths,
//! and embedding gathers.
//!
//! Every `(WeightFormat, RowRegime, HardwareTier)` cell is enumerated without
//! wildcards in [`resolve_linear_entry`] and materialized at compile time in
//! [`LINEAR_DISPATCH_TABLE`]. Adding a new weight format, row regime, or
//! hardware tier is a compile-time error until every cell is explicitly wired.

use std::mem::size_of;

use crate::dflash::{
    encode_bf16_matmul, encode_fp8_block_matmul, Bf16Shape, Fp8Shape, BF16_KERNEL, FP8_KERNEL,
};
use crate::metallib::{HALF_MMA_KERNEL_STEM, TENSOR_KERNEL_STEM};
use crate::routing::RoutingPlan;

use super::activation::{
    encode_f32_to_bf16_into, encode_f32_to_f16_into, encode_skinny_f32_to_f16_rowsums_into,
    ensure_disjoint_buffers, F32Act, LinearInput,
};
use super::loop_ops::{
    encode_f32_matmul_row, MOE_PLAN_INDIRECT_GEMV_E512_KERNEL,
    MOE_PLAN_TENSOR_4B_SMALL_E512_KERNEL, MOE_SCAN_4B_E512_KERNEL, MOE_SCAN_E512_KERNEL,
};
use super::moe::{
    encode_q4_matmul_tensor_f16_fast_typed, encode_q5_matmul_tensor_f16_fast_typed,
    encode_q6_matmul_tensor_f16_fast_typed, encode_q8_matmul_tensor_f16_fast_typed,
    HC_UP_GATED_MIX_Q4_G64_M16_KERNEL, HC_UP_GATED_MIX_Q5_G64_M16_KERNEL,
    HC_UP_GATED_MIX_Q6_G64_M16_KERNEL, HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
    Q4_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    Q4_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL, Q4_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_M32_KERNEL, Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL, Q4_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_R32_KERNEL, Q4_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q5_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    Q5_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL, Q5_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_M32_KERNEL, Q5_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_R8_KERNEL, Q5_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK8_R32_KERNEL, Q5_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    Q6_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL, Q6_MATMUL_SG_TENSOR_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_M16_KERNEL, Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL, Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_M16_KERNEL, Q6_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_R8_KERNEL, Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL, Q8_MATMUL_SG_TENSOR_M32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL, Q8_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_R32_KERNEL, Q8_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_M16_KERNEL, Q8_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
};
use super::quant_tensor::{
    encode_bf16_to_i8_g64_typed, encode_f16_to_i8_g64_typed, encode_f32_to_i8_g64_typed,
    encode_q6_planar_matmul_bf16a_typed, encode_q6_planar_matmul_f16a_typed,
    encode_q6_planar_matmul_tensor_w6a8_typed, encode_q8_matmul_tensor_w8a8_typed,
    encode_q8_planar_matmul_bf16a_typed, encode_q8_planar_matmul_f16a_typed,
    encode_q8_planar_matmul_tensor_w8a8_typed, PlanarQ6Weight, PlanarQ8Weight,
    F16_TO_I8_G64_KERNEL, PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_BF16_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M128_KERNEL, PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_M128_KERNEL, PLANAR_SIBLING_MATMUL_TENSOR_F16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL, Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL, Q6_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL, Q6_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL, Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL, Q6_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL, Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL, Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL, Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL, Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_M64_KERNEL, Q6_PLANAR_MATMUL_TENSOR_W6A8_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_M64_KERNEL, Q6_REPACK_PLANAR_G64_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_BF16_KERNEL, Q8_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_KERNEL, Q8_MATMUL_TENSOR_W8A8_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL, Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL, Q8_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL, Q8_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL, Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL, Q8_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL, Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL, Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL, Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL, Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL, Q8_PLANAR_MATMUL_TENSOR_W8A8_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_M64_KERNEL, Q8_REPACK_PLANAR_G64_KERNEL,
};
use super::relpos_prefill::{MOE_GATHER_X_HALF_KERNEL, Q5_TENSOR_KERNEL, Q5_TENSOR_M64_KERNEL};
use super::{
    bf16_matmul_splitk_partials_bytes, encode_bf16_matmul_mma, encode_bf16_matmul_splitk,
    encode_bf16_matmul_tensor_strided, encode_embed_gather_bf16, encode_embed_gather_q4,
    encode_embed_gather_q5, encode_embed_gather_q6, encode_embed_gather_q8, encode_fwht32_in_f32,
    encode_fwht32_in_to_f16, encode_fwht32_in_to_f16_rowsums, encode_fwht32_in_to_i8_g64,
    encode_fwht32_in_to_tensor_f16, encode_fwht32_out_f32, encode_mma_f32_to_f16,
    encode_q4_matmul_mma, encode_q4_matmul_mma_half, encode_q4_matmul_mma_half_wide,
    encode_q4_matmul_mma_half_wide_f16_bf16_out, encode_q4_matmul_rows, encode_q4_matmul_scalar,
    encode_q4_matmul_skinny_f16, encode_q4_matmul_tensor_f16, encode_q4_matmul_tensor_f16_bf16_out,
    encode_q4_matmul_tensor_w4a8, encode_q4_matmul_tensor_w4a8_bf16_out,
    encode_q4_matmul_tensor_w4a8_i8, encode_q4_matmul_tensor_w4a8_i8_bf16_out,
    encode_q5_matmul_mma, encode_q5_matmul_row, encode_q5_matmul_skinny, encode_q6_matmul_mma,
    encode_q6_matmul_row, encode_q6_matmul_skinny, encode_q8_matmul_mma, encode_q8_matmul_row,
    encode_q8_matmul_skinny, q4_tensor_padded_rows, skinny_padded_rows, skinny_row_sums_bytes,
    w4a8_codes_bytes, w4a8_scales_bytes, Bf16TileShape, Buffer, Device, Encoder, GpuError,
    HalfMmaMatmulShape, MmaMatmulShape, Range, TensorMatmulShape, BF16_BFLOAT_MMA_KERNEL,
    BF16_MMA_KERNEL, BF16_SPLITK_PARTIAL_KERNEL, BF16_SPLITK_REDUCE_KERNEL, BF16_TENSOR_KERNEL,
    BF16_TO_I8_G64_KERNEL, EMBED_GATHER_BF16_KERNEL, EMBED_GATHER_Q4_KERNEL,
    EMBED_GATHER_Q5_KERNEL, EMBED_GATHER_Q6_KERNEL, EMBED_GATHER_Q8_KERNEL, F32_TO_BF16_KERNEL,
    F32_TO_F16_KERNEL, F32_TO_I8_G64_KERNEL, FWHT32_IN_F32_KERNEL, FWHT32_IN_TO_F16_KERNEL,
    FWHT32_IN_TO_F16_ROWSUMS_KERNEL, FWHT32_IN_TO_I8_G64_KERNEL, FWHT32_OUT_F32_KERNEL,
    MMA_F32_TO_F16_KERNEL, Q4_GROUP, Q4_HALF_MMA_KERNEL, Q4_HALF_MMA_OUT_PER_GROUP,
    Q4_HALF_MMA_WIDE_BF16_KERNEL, Q4_HALF_MMA_WIDE_KERNEL, Q4_MMA_KERNEL, Q4_ROW_GROUP_KERNEL,
    Q4_ROW_KERNEL, Q4_ROW_WIDTH, Q4_SCALAR_KERNEL, Q4_TENSOR_BF16_KERNEL,
    Q4_TENSOR_BF16_M32_KERNEL, Q4_TENSOR_BF16_M64_KERNEL, Q4_TENSOR_KERNEL, Q4_TENSOR_M32_KERNEL,
    Q4_TENSOR_M64_KERNEL, Q4_TENSOR_W4A8_BF16_KERNEL, Q4_TENSOR_W4A8_BF16_M64_KERNEL,
    Q4_TENSOR_W4A8_KERNEL, Q4_TENSOR_W4A8_M32_KERNEL, Q4_TENSOR_W4A8_M64_KERNEL, Q5_MMA_KERNEL,
    Q5_ROW_KERNEL, Q5_SKINNY_KERNEL, Q6_MMA_KERNEL, Q6_ROW_KERNEL, Q6_SKINNY_KERNEL,
    Q6_TENSOR_KERNEL, Q6_TENSOR_M64_KERNEL, Q8_MMA_KERNEL, Q8_ROW_KERNEL, Q8_SKINNY_KERNEL,
    Q8_TENSOR_KERNEL, Q8_TENSOR_M64_KERNEL, SKINNY_F32_TO_F16_ROWSUMS_KERNEL,
};

/// Unquantized FP32 embedding gather kernel (`nn_core.metal`).
pub const EMBED_GATHER_F32_KERNEL: &str = "embed";

/// Dense FP32 simdgroup-row projection kernel (`nn_loop_ops.metal`).
pub const F32_ROW_KERNEL: &str = "f32_matmul_row";

/// Supported 2D linear weight storage formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightFormat {
    Q4G64,
    Q5G64,
    Q6G64,
    Q8G64,
    Bf16,
    Fp8E4M3,
    F32,
    Fwht32Q4G64,
}

impl WeightFormat {
    /// Every supported 2D linear weight format, in canonical table order.
    pub const ALL: [WeightFormat; 8] = [
        Self::Q4G64,
        Self::Q5G64,
        Self::Q6G64,
        Self::Q8G64,
        Self::Bf16,
        Self::Fp8E4M3,
        Self::F32,
        Self::Fwht32Q4G64,
    ];

    /// Short human-readable label for logs and verification reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q4G64 => "q4g64",
            Self::Q5G64 => "q5g64",
            Self::Q6G64 => "q6g64",
            Self::Q8G64 => "q8g64",
            Self::Bf16 => "bf16",
            Self::Fp8E4M3 => "fp8e4m3",
            Self::F32 => "f32",
            Self::Fwht32Q4G64 => "fwht32_q4g64",
        }
    }
}

/// Activation operand precision consumed by a linear backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActivationFormat {
    F32,
    F16,
    Bf16,
    Int8G64,
}

/// Output tensor precision written by a linear backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputFormat {
    F32,
    Bf16,
}

/// Activation batch-size (`M`) regime controlling bandwidth vs. compute tiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowRegime {
    /// Single-token decode (`M <= 1`).
    Decode,
    /// Skinny decode / short verify (`2 <= M <= 8`).
    Skinny,
    /// Small prefill / verify block (`9 <= M <= 32`).
    SmallBlock,
    /// Medium prefill / verify block (`33 <= M <= 64`).
    MedBlock,
    /// Large prefill block (`M > 64`).
    LargeBlock,
}

impl RowRegime {
    /// Every row regime in ascending `M` order.
    pub const ALL: [RowRegime; 5] = [
        Self::Decode,
        Self::Skinny,
        Self::SmallBlock,
        Self::MedBlock,
        Self::LargeBlock,
    ];

    /// Classify an activation row count into its [`RowRegime`].
    pub const fn from_rows(rows: usize) -> Self {
        if rows <= 1 {
            Self::Decode
        } else if rows <= 8 {
            Self::Skinny
        } else if rows <= 32 {
            Self::SmallBlock
        } else if rows <= 64 {
            Self::MedBlock
        } else {
            Self::LargeBlock
        }
    }

    /// Canonical unaligned/representative row count for GPU matrix verification.
    pub const fn representative_rows(self) -> usize {
        match self {
            Self::Decode => 1,
            Self::Skinny => 4,
            Self::SmallBlock => 19,
            Self::MedBlock => 49,
            Self::LargeBlock => 97,
        }
    }

    /// Short human-readable label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Skinny => "skinny",
            Self::SmallBlock => "small_block",
            Self::MedBlock => "med_block",
            Self::LargeBlock => "large_block",
        }
    }
}

/// Hardware execution tier resolved from the device's startup routing plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HardwareTier {
    /// Baseline Apple Silicon MMA (Apple7/Apple9/Metal 3/unknown).
    BaselineMma,
    /// Apple8 FP16-operand `simdgroup_matrix` prefill + skinny HMMA.
    HalfMma,
    /// Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` (FP16/BF16/W4A8).
    TensorOps,
}

impl HardwareTier {
    /// Every hardware tier in ascending capability order.
    pub const ALL: [HardwareTier; 3] = [Self::BaselineMma, Self::HalfMma, Self::TensorOps];

    /// Resolve the hardware tier from a startup [`RoutingPlan`].
    pub fn from_routing(plan: &RoutingPlan) -> Self {
        if plan.runs(TENSOR_KERNEL_STEM) {
            Self::TensorOps
        } else if plan.runs(HALF_MMA_KERNEL_STEM) {
            Self::HalfMma
        } else {
            Self::BaselineMma
        }
    }

    /// Resolve the hardware tier from an open [`Device`].
    pub fn from_device(device: &Device) -> Self {
        Self::from_routing(device.routing())
    }

    /// Short human-readable label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BaselineMma => "baseline_mma",
            Self::HalfMma => "half_mma",
            Self::TensorOps => "tensor_ops",
        }
    }
}

/// Concrete GPU backend executed for a dense 2D linear projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LinearBackend {
    Q4Scalar,
    Q4Row,
    Q4SkinnyF16,
    Q4Mma,
    Q4HalfMma,
    Q4HalfMmaWide,
    Q4TensorF16M32,
    Q4TensorF16M64,
    Q4TensorF16,
    Q4TensorW4A8M64,
    Q4TensorW4A8,
    Q5Row,
    Q5Skinny,
    Q5Mma,
    Q5TensorM64,
    Q5Tensor,
    Q6Row,
    Q6Skinny,
    Q6Mma,
    Q6TensorM64,
    Q6Tensor,
    Q6PlanarTensorM16,
    Q6PlanarTensorM64,
    Q6PlanarTensor,
    Q6PlanarTensorW6A8M64,
    Q6PlanarTensorW6A8,
    Q8Row,
    Q8Skinny,
    Q8Mma,
    Q8TensorM64,
    Q8Tensor,
    Q8TensorW8A8M64,
    Q8TensorW8A8,
    Q8PlanarTensorM16,
    Q8PlanarTensorM64,
    Q8PlanarTensor,
    Q8PlanarTensorW8A8M64,
    Q8PlanarTensorW8A8,
    Bf16Row,
    Bf16BfloatMma,
    Bf16Mma,
    Bf16Tensor,
    Fp8Block,
    F32Row,
    Fwht32Q4Row,
    Fwht32Q4SkinnyF16,
    Fwht32Q4Mma,
    Fwht32Q4HalfMma,
    Fwht32Q4HalfMmaWide,
    Fwht32Q4TensorF16M32,
    Fwht32Q4TensorF16M64,
    Fwht32Q4TensorF16,
    Fwht32Q4TensorW4A8M64,
    Fwht32Q4TensorW4A8,
}

/// Whether a cell routes to a hardware-optimal kernel or an explicit fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EntryStatus {
    /// Dedicated, hardware-optimal path for this `(weight, regime, tier)` cell.
    Optimal,
    /// Valid, verified fallback awaiting a specialized kernel on this tier.
    Fallback { reason: &'static str },
}

/// One cell of the compile-time dense 2D linear dispatch table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearDispatchEntry {
    pub weight: WeightFormat,
    pub regime: RowRegime,
    pub tier: HardwareTier,
    pub activation: ActivationFormat,
    pub output: OutputFormat,
    pub backend: LinearBackend,
    pub status: EntryStatus,
    pub required_kernels: &'static [&'static str],
}

// Required-kernel slices referenced by `resolve_linear_entry`.
const K_Q4_ROW: &[&str] = &[Q4_ROW_KERNEL, Q4_ROW_GROUP_KERNEL, Q4_SCALAR_KERNEL];
const K_Q4_SKINNY_F16: &[&str] = &[
    Q4_ROW_KERNEL,
    Q4_ROW_GROUP_KERNEL,
    SKINNY_F32_TO_F16_ROWSUMS_KERNEL,
    "q4_matmul_skinny_f16_r1",
    "q4_matmul_skinny_f16_r1_n2",
    "q4_matmul_skinny_f16_r1_n2_s8",
    "q4_matmul_skinny_f16_r1_n2_ks4",
];
const K_Q4_SKINNY_TENSOR: &[&str] = &[
    Q4_ROW_KERNEL,
    Q4_ROW_GROUP_KERNEL,
    SKINNY_F32_TO_F16_ROWSUMS_KERNEL,
    "q4_matmul_skinny_f16_r1",
    "q4_matmul_skinny_f16_r1_n2",
    "q4_matmul_skinny_f16_r1_n2_s8",
    "q4_matmul_skinny_f16_r1_n2_ks4",
    Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
];
const K_Q4_MMA: &[&str] = &[Q4_MMA_KERNEL];
const K_Q4_HALF_MMA: &[&str] = &[Q4_HALF_MMA_KERNEL];
const K_Q4_HALF_MMA_WIDE: &[&str] = &[
    Q4_HALF_MMA_KERNEL,
    MMA_F32_TO_F16_KERNEL,
    Q4_HALF_MMA_WIDE_KERNEL,
    Q4_HALF_MMA_WIDE_BF16_KERNEL,
];
const K_Q4_TENSOR_M32: &[&str] = &[
    F32_TO_F16_KERNEL,
    Q4_TENSOR_KERNEL,
    Q4_TENSOR_M32_KERNEL,
    Q4_TENSOR_BF16_M32_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q4_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    Q4_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q4_G64_M16_KERNEL,
];
const K_Q4_TENSOR_M64: &[&str] = &[
    F32_TO_F16_KERNEL,
    Q4_TENSOR_KERNEL,
    Q4_TENSOR_M64_KERNEL,
    Q4_TENSOR_BF16_M64_KERNEL,
];
const K_Q4_TENSOR: &[&str] = &[
    F32_TO_F16_KERNEL,
    Q4_TENSOR_KERNEL,
    Q4_TENSOR_BF16_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q4_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
];
const K_Q4_W4A8_M64: &[&str] = &[
    F32_TO_I8_G64_KERNEL,
    Q4_TENSOR_KERNEL,
    Q4_TENSOR_W4A8_KERNEL,
    Q4_TENSOR_W4A8_M64_KERNEL,
    Q4_TENSOR_W4A8_BF16_M64_KERNEL,
    Q4_TENSOR_W4A8_M32_KERNEL,
];
const K_Q4_W4A8: &[&str] = &[
    F32_TO_I8_G64_KERNEL,
    Q4_TENSOR_KERNEL,
    Q4_TENSOR_W4A8_KERNEL,
    Q4_TENSOR_W4A8_BF16_KERNEL,
    Q4_TENSOR_W4A8_M64_KERNEL,
    Q4_TENSOR_W4A8_M32_KERNEL,
];

const K_Q5_ROW: &[&str] = &[Q5_ROW_KERNEL];
const K_Q5_SKINNY: &[&str] = &[Q5_SKINNY_KERNEL, Q5_ROW_KERNEL];
const K_Q5_SKINNY_TENSOR: &[&str] = &[
    F32_TO_F16_KERNEL,
    Q5_SKINNY_KERNEL,
    Q5_ROW_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
];
const K_Q5_MMA: &[&str] = &[Q5_MMA_KERNEL];
const K_Q5_TENSOR_M64: &[&str] = &[
    F32_TO_F16_KERNEL,
    Q5_TENSOR_KERNEL,
    Q5_TENSOR_M64_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q5_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    Q5_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q5_G64_M16_KERNEL,
];
const K_Q5_TENSOR: &[&str] = &[
    F32_TO_F16_KERNEL,
    Q5_TENSOR_KERNEL,
    Q5_TENSOR_M64_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q5_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q5_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    Q5_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q5_G64_M16_KERNEL,
];

const K_Q6_ROW: &[&str] = &[Q6_ROW_KERNEL];
const K_Q6_SKINNY: &[&str] = &[Q6_SKINNY_KERNEL, Q6_ROW_KERNEL];
const K_Q6_SKINNY_TENSOR: &[&str] = &[
    F32_TO_F16_KERNEL,
    Q6_SKINNY_KERNEL,
    Q6_ROW_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
];
const K_Q6_MMA: &[&str] = &[Q6_MMA_KERNEL];
const K_Q6_TENSOR_M64: &[&str] = &[
    F32_TO_F16_KERNEL,
    F32_TO_BF16_KERNEL,
    F32_TO_I8_G64_KERNEL,
    BF16_TO_I8_G64_KERNEL,
    F16_TO_I8_G64_KERNEL,
    Q6_TENSOR_KERNEL,
    Q6_TENSOR_M64_KERNEL,
    super::Q6_TENSOR_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q6_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q6_G64_M16_KERNEL,
    super::Q6_TENSOR_SPLIT5_KERNEL,
    super::Q6_TENSOR_SPLIT5_M64_KERNEL,
    super::Q6_TENSOR_SPLIT5_M32_KERNEL,
    super::Q6_TENSOR_W6A8_KERNEL,
    super::Q6_TENSOR_W6A8_SPLIT5_KERNEL,
    Q6_REPACK_PLANAR_G64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_BF16_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL,
];
const K_Q6_TENSOR: &[&str] = &[
    F32_TO_F16_KERNEL,
    F32_TO_BF16_KERNEL,
    F32_TO_I8_G64_KERNEL,
    BF16_TO_I8_G64_KERNEL,
    F16_TO_I8_G64_KERNEL,
    Q6_TENSOR_KERNEL,
    Q6_TENSOR_M64_KERNEL,
    super::Q6_TENSOR_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q6_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q6_G64_M16_KERNEL,
    super::Q6_TENSOR_SPLIT5_KERNEL,
    super::Q6_TENSOR_SPLIT5_M64_KERNEL,
    super::Q6_TENSOR_SPLIT5_M32_KERNEL,
    super::Q6_TENSOR_W6A8_KERNEL,
    super::Q6_TENSOR_W6A8_SPLIT5_KERNEL,
    Q6_REPACK_PLANAR_G64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_BF16_M64_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL,
];

const K_Q8_ROW: &[&str] = &[Q8_ROW_KERNEL];
const K_Q8_SKINNY: &[&str] = &[Q8_SKINNY_KERNEL, Q8_ROW_KERNEL];
const K_Q8_SKINNY_TENSOR: &[&str] = &[
    F32_TO_F16_KERNEL,
    Q8_SKINNY_KERNEL,
    Q8_ROW_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
];
const K_Q8_MMA: &[&str] = &[Q8_MMA_KERNEL];
const K_Q8_TENSOR_M64: &[&str] = &[
    F32_TO_F16_KERNEL,
    F32_TO_BF16_KERNEL,
    Q8_TENSOR_KERNEL,
    Q8_TENSOR_M64_KERNEL,
    super::Q8_TENSOR_M32_KERNEL,
    Q8_MATMUL_SG_TENSOR_M32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
    Q8_REPACK_PLANAR_G64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_BF16_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL,
];
const K_Q8_TENSOR: &[&str] = &[
    F32_TO_F16_KERNEL,
    F32_TO_BF16_KERNEL,
    Q8_TENSOR_KERNEL,
    Q8_TENSOR_M64_KERNEL,
    super::Q8_TENSOR_M32_KERNEL,
    Q8_MATMUL_SG_TENSOR_M32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_R8_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q8_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
    Q8_REPACK_PLANAR_G64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_M64_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_BF16_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_M64_KERNEL,
    PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_BF16_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL,
];
const K_Q8_W8A8_M64: &[&str] = &[
    F32_TO_I8_G64_KERNEL,
    BF16_TO_I8_G64_KERNEL,
    F16_TO_I8_G64_KERNEL,
    F32_TO_F16_KERNEL,
    F32_TO_BF16_KERNEL,
    Q8_TENSOR_KERNEL,
    Q8_TENSOR_M64_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_BF16_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_M64_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL,
    Q8_REPACK_PLANAR_G64_KERNEL,
];
const K_Q8_W8A8: &[&str] = &[
    F32_TO_I8_G64_KERNEL,
    BF16_TO_I8_G64_KERNEL,
    F16_TO_I8_G64_KERNEL,
    F32_TO_F16_KERNEL,
    F32_TO_BF16_KERNEL,
    Q8_TENSOR_KERNEL,
    Q8_TENSOR_M64_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_BF16_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_M64_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_M64_KERNEL,
    Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL,
    Q8_REPACK_PLANAR_G64_KERNEL,
];

const K_BF16_ROW: &[&str] = &[
    BF16_KERNEL,
    BF16_SPLITK_PARTIAL_KERNEL,
    BF16_SPLITK_REDUCE_KERNEL,
];
const K_BF16_BFLOAT_MMA: &[&str] = &[
    BF16_KERNEL,
    BF16_BFLOAT_MMA_KERNEL,
    BF16_SPLITK_PARTIAL_KERNEL,
    BF16_SPLITK_REDUCE_KERNEL,
];
const K_BF16_MMA: &[&str] = &[
    BF16_MMA_KERNEL,
    BF16_KERNEL,
    BF16_SPLITK_PARTIAL_KERNEL,
    BF16_SPLITK_REDUCE_KERNEL,
];
const K_BF16_TENSOR: &[&str] = &[
    F32_TO_BF16_KERNEL,
    F32_TO_F16_KERNEL,
    BF16_TENSOR_KERNEL,
    super::BF16_F16A_TENSOR_KERNEL,
    super::BF16_F16A_TENSOR_M64_KERNEL,
    super::BF16_F16A_TENSOR_SK4_M16_KERNEL,
    BF16_KERNEL,
    BF16_SPLITK_PARTIAL_KERNEL,
    BF16_SPLITK_REDUCE_KERNEL,
];

const K_FP8_BLOCK: &[&str] = &[FP8_KERNEL];
const K_F32_ROW: &[&str] = &[F32_ROW_KERNEL];

const K_FWHT32_Q4_ROW: &[&str] = &[
    FWHT32_IN_F32_KERNEL,
    FWHT32_OUT_F32_KERNEL,
    Q4_ROW_KERNEL,
    Q4_ROW_GROUP_KERNEL,
    Q4_SCALAR_KERNEL,
];
const K_FWHT32_Q4_SKINNY_F16: &[&str] = &[
    FWHT32_IN_TO_F16_ROWSUMS_KERNEL,
    FWHT32_OUT_F32_KERNEL,
    Q4_ROW_KERNEL,
    Q4_ROW_GROUP_KERNEL,
    "q4_matmul_skinny_f16_r1",
    "q4_matmul_skinny_f16_r1_n2",
    "q4_matmul_skinny_f16_r1_n2_s8",
    "q4_matmul_skinny_f16_r1_n2_ks4",
];
const K_FWHT32_Q4_MMA: &[&str] = &[FWHT32_IN_F32_KERNEL, FWHT32_OUT_F32_KERNEL, Q4_MMA_KERNEL];
const K_FWHT32_Q4_HALF_MMA: &[&str] = &[
    FWHT32_IN_F32_KERNEL,
    FWHT32_OUT_F32_KERNEL,
    Q4_HALF_MMA_KERNEL,
];
const K_FWHT32_Q4_HALF_MMA_WIDE: &[&str] = &[
    FWHT32_IN_TO_F16_KERNEL,
    FWHT32_OUT_F32_KERNEL,
    Q4_HALF_MMA_KERNEL,
    Q4_HALF_MMA_WIDE_KERNEL,
    Q4_HALF_MMA_WIDE_BF16_KERNEL,
];
const K_FWHT32_Q4_TENSOR_M32: &[&str] = &[
    FWHT32_IN_TO_F16_KERNEL,
    FWHT32_OUT_F32_KERNEL,
    Q4_TENSOR_KERNEL,
    Q4_TENSOR_M32_KERNEL,
    Q4_TENSOR_BF16_M32_KERNEL,
];
const K_FWHT32_Q4_TENSOR_M64: &[&str] = &[
    FWHT32_IN_TO_F16_KERNEL,
    FWHT32_OUT_F32_KERNEL,
    Q4_TENSOR_KERNEL,
    Q4_TENSOR_M64_KERNEL,
    Q4_TENSOR_BF16_M64_KERNEL,
];
const K_FWHT32_Q4_TENSOR: &[&str] = &[
    FWHT32_IN_TO_F16_KERNEL,
    FWHT32_OUT_F32_KERNEL,
    Q4_TENSOR_KERNEL,
    Q4_TENSOR_BF16_KERNEL,
];
const K_FWHT32_Q4_W4A8_M64: &[&str] = &[
    FWHT32_IN_TO_I8_G64_KERNEL,
    FWHT32_OUT_F32_KERNEL,
    F32_TO_I8_G64_KERNEL,
    Q4_TENSOR_KERNEL,
    Q4_TENSOR_W4A8_KERNEL,
    Q4_TENSOR_W4A8_M64_KERNEL,
    Q4_TENSOR_W4A8_BF16_M64_KERNEL,
    Q4_TENSOR_W4A8_M32_KERNEL,
];
const K_FWHT32_Q4_W4A8: &[&str] = &[
    FWHT32_IN_TO_I8_G64_KERNEL,
    FWHT32_OUT_F32_KERNEL,
    F32_TO_I8_G64_KERNEL,
    Q4_TENSOR_KERNEL,
    Q4_TENSOR_W4A8_KERNEL,
    Q4_TENSOR_W4A8_BF16_KERNEL,
    Q4_TENSOR_W4A8_M64_KERNEL,
    Q4_TENSOR_W4A8_M32_KERNEL,
];

const fn entry(
    weight: WeightFormat,
    regime: RowRegime,
    tier: HardwareTier,
    activation: ActivationFormat,
    backend: LinearBackend,
    status: EntryStatus,
    required_kernels: &'static [&'static str],
) -> LinearDispatchEntry {
    LinearDispatchEntry {
        weight,
        regime,
        tier,
        activation,
        output: OutputFormat::F32,
        backend,
        status,
        required_kernels,
    }
}

/// Wildcard-free compile-time resolver covering all `8 × 5 × 3 = 120` cells of
/// `(WeightFormat, RowRegime, HardwareTier)`.
pub const fn resolve_linear_entry(
    weight: WeightFormat,
    regime: RowRegime,
    tier: HardwareTier,
    prefer_w4a8: bool,
) -> LinearDispatchEntry {
    use ActivationFormat as Act;
    use EntryStatus::{Fallback, Optimal};
    use HardwareTier::{BaselineMma, HalfMma, TensorOps};
    use LinearBackend as Back;
    use RowRegime::{Decode, LargeBlock, MedBlock, Skinny, SmallBlock};
    use WeightFormat::{Bf16, Fp8E4M3, Fwht32Q4G64, F32, Q4G64, Q5G64, Q6G64, Q8G64};

    match (weight, regime, tier) {
        // =====================================================================
        // 1. Q4G64 (15 cells)
        // =====================================================================
        (Q4G64, Decode, BaselineMma) => entry(
            Q4G64,
            Decode,
            BaselineMma,
            Act::F32,
            Back::Q4Row,
            Optimal,
            K_Q4_ROW,
        ),
        (Q4G64, Decode, HalfMma) => entry(
            Q4G64,
            Decode,
            HalfMma,
            Act::F32,
            Back::Q4Row,
            Optimal,
            K_Q4_ROW,
        ),
        (Q4G64, Decode, TensorOps) => entry(
            Q4G64,
            Decode,
            TensorOps,
            Act::F32,
            Back::Q4Row,
            Optimal,
            K_Q4_ROW,
        ),

        (Q4G64, Skinny, BaselineMma) => entry(
            Q4G64,
            Skinny,
            BaselineMma,
            Act::F32,
            Back::Q4Row,
            Optimal,
            K_Q4_ROW,
        ),
        (Q4G64, Skinny, HalfMma) => entry(
            Q4G64,
            Skinny,
            HalfMma,
            Act::F16,
            Back::Q4SkinnyF16,
            Optimal,
            K_Q4_SKINNY_F16,
        ),
        (Q4G64, Skinny, TensorOps) => entry(
            Q4G64,
            Skinny,
            TensorOps,
            Act::F16,
            Back::Q4SkinnyF16,
            Optimal,
            K_Q4_SKINNY_TENSOR,
        ),

        (Q4G64, SmallBlock, BaselineMma) => entry(
            Q4G64,
            SmallBlock,
            BaselineMma,
            Act::F32,
            Back::Q4Mma,
            Optimal,
            K_Q4_MMA,
        ),
        (Q4G64, SmallBlock, HalfMma) => entry(
            Q4G64,
            SmallBlock,
            HalfMma,
            Act::F32,
            Back::Q4HalfMma,
            Optimal,
            K_Q4_HALF_MMA,
        ),
        (Q4G64, SmallBlock, TensorOps) => entry(
            Q4G64,
            SmallBlock,
            TensorOps,
            Act::F16,
            Back::Q4TensorF16M32,
            Optimal,
            K_Q4_TENSOR_M32,
        ),

        (Q4G64, MedBlock, BaselineMma) => entry(
            Q4G64,
            MedBlock,
            BaselineMma,
            Act::F32,
            Back::Q4Mma,
            Optimal,
            K_Q4_MMA,
        ),
        (Q4G64, MedBlock, HalfMma) => entry(
            Q4G64,
            MedBlock,
            HalfMma,
            Act::F32,
            Back::Q4HalfMma,
            Optimal,
            K_Q4_HALF_MMA,
        ),
        (Q4G64, MedBlock, TensorOps) => {
            if prefer_w4a8 {
                entry(
                    Q4G64,
                    MedBlock,
                    TensorOps,
                    Act::Int8G64,
                    Back::Q4TensorW4A8M64,
                    Optimal,
                    K_Q4_W4A8_M64,
                )
            } else {
                entry(
                    Q4G64,
                    MedBlock,
                    TensorOps,
                    Act::F16,
                    Back::Q4TensorF16M64,
                    Optimal,
                    K_Q4_TENSOR_M64,
                )
            }
        }

        (Q4G64, LargeBlock, BaselineMma) => entry(
            Q4G64,
            LargeBlock,
            BaselineMma,
            Act::F32,
            Back::Q4Mma,
            Optimal,
            K_Q4_MMA,
        ),
        (Q4G64, LargeBlock, HalfMma) => entry(
            Q4G64,
            LargeBlock,
            HalfMma,
            Act::F16,
            Back::Q4HalfMmaWide,
            Optimal,
            K_Q4_HALF_MMA_WIDE,
        ),
        (Q4G64, LargeBlock, TensorOps) => {
            if prefer_w4a8 {
                entry(
                    Q4G64,
                    LargeBlock,
                    TensorOps,
                    Act::Int8G64,
                    Back::Q4TensorW4A8,
                    Optimal,
                    K_Q4_W4A8,
                )
            } else {
                entry(
                    Q4G64,
                    LargeBlock,
                    TensorOps,
                    Act::F16,
                    Back::Q4TensorF16,
                    Optimal,
                    K_Q4_TENSOR,
                )
            }
        }

        // =====================================================================
        // 2. Q5G64 (15 cells)
        // =====================================================================
        (Q5G64, Decode, BaselineMma) => entry(
            Q5G64,
            Decode,
            BaselineMma,
            Act::F32,
            Back::Q5Row,
            Optimal,
            K_Q5_ROW,
        ),
        (Q5G64, Decode, HalfMma) => entry(
            Q5G64,
            Decode,
            HalfMma,
            Act::F32,
            Back::Q5Row,
            Optimal,
            K_Q5_ROW,
        ),
        (Q5G64, Decode, TensorOps) => entry(
            Q5G64,
            Decode,
            TensorOps,
            Act::F32,
            Back::Q5Row,
            Optimal,
            K_Q5_ROW,
        ),

        (Q5G64, Skinny, BaselineMma) => entry(
            Q5G64,
            Skinny,
            BaselineMma,
            Act::F32,
            Back::Q5Skinny,
            Optimal,
            K_Q5_SKINNY,
        ),
        (Q5G64, Skinny, HalfMma) => entry(
            Q5G64,
            Skinny,
            HalfMma,
            Act::F32,
            Back::Q5Skinny,
            Optimal,
            K_Q5_SKINNY,
        ),
        (Q5G64, Skinny, TensorOps) => entry(
            Q5G64,
            Skinny,
            TensorOps,
            Act::F16,
            Back::Q5Skinny,
            Optimal,
            K_Q5_SKINNY_TENSOR,
        ),

        (Q5G64, SmallBlock, BaselineMma) => entry(
            Q5G64,
            SmallBlock,
            BaselineMma,
            Act::F32,
            Back::Q5Mma,
            Optimal,
            K_Q5_MMA,
        ),
        (Q5G64, SmallBlock, HalfMma) => entry(
            Q5G64,
            SmallBlock,
            HalfMma,
            Act::F32,
            Back::Q5Mma,
            Optimal,
            K_Q5_MMA,
        ),
        (Q5G64, SmallBlock, TensorOps) => entry(
            Q5G64,
            SmallBlock,
            TensorOps,
            Act::F16,
            Back::Q5TensorM64,
            Optimal,
            K_Q5_TENSOR_M64,
        ),

        (Q5G64, MedBlock, BaselineMma) => entry(
            Q5G64,
            MedBlock,
            BaselineMma,
            Act::F32,
            Back::Q5Mma,
            Optimal,
            K_Q5_MMA,
        ),
        (Q5G64, MedBlock, HalfMma) => entry(
            Q5G64,
            MedBlock,
            HalfMma,
            Act::F32,
            Back::Q5Mma,
            Optimal,
            K_Q5_MMA,
        ),
        (Q5G64, MedBlock, TensorOps) => entry(
            Q5G64,
            MedBlock,
            TensorOps,
            Act::F16,
            Back::Q5TensorM64,
            Optimal,
            K_Q5_TENSOR_M64,
        ),

        (Q5G64, LargeBlock, BaselineMma) => entry(
            Q5G64,
            LargeBlock,
            BaselineMma,
            Act::F32,
            Back::Q5Mma,
            Optimal,
            K_Q5_MMA,
        ),
        (Q5G64, LargeBlock, HalfMma) => entry(
            Q5G64,
            LargeBlock,
            HalfMma,
            Act::F32,
            Back::Q5Mma,
            Optimal,
            K_Q5_MMA,
        ),
        (Q5G64, LargeBlock, TensorOps) => entry(
            Q5G64,
            LargeBlock,
            TensorOps,
            Act::F16,
            Back::Q5Tensor,
            Optimal,
            K_Q5_TENSOR,
        ),

        // =====================================================================
        // 3. Q6G64 (15 cells)
        // =====================================================================
        (Q6G64, Decode, BaselineMma) => entry(
            Q6G64,
            Decode,
            BaselineMma,
            Act::F32,
            Back::Q6Row,
            Optimal,
            K_Q6_ROW,
        ),
        (Q6G64, Decode, HalfMma) => entry(
            Q6G64,
            Decode,
            HalfMma,
            Act::F32,
            Back::Q6Row,
            Optimal,
            K_Q6_ROW,
        ),
        (Q6G64, Decode, TensorOps) => entry(
            Q6G64,
            Decode,
            TensorOps,
            Act::F32,
            Back::Q6Row,
            Optimal,
            K_Q6_ROW,
        ),

        (Q6G64, Skinny, BaselineMma) => entry(
            Q6G64,
            Skinny,
            BaselineMma,
            Act::F32,
            Back::Q6Skinny,
            Optimal,
            K_Q6_SKINNY,
        ),
        (Q6G64, Skinny, HalfMma) => entry(
            Q6G64,
            Skinny,
            HalfMma,
            Act::F32,
            Back::Q6Skinny,
            Optimal,
            K_Q6_SKINNY,
        ),
        (Q6G64, Skinny, TensorOps) => entry(
            Q6G64,
            Skinny,
            TensorOps,
            Act::F16,
            Back::Q6Skinny,
            Optimal,
            K_Q6_SKINNY_TENSOR,
        ),

        (Q6G64, SmallBlock, BaselineMma) => entry(
            Q6G64,
            SmallBlock,
            BaselineMma,
            Act::F32,
            Back::Q6Mma,
            Optimal,
            K_Q6_MMA,
        ),
        (Q6G64, SmallBlock, HalfMma) => entry(
            Q6G64,
            SmallBlock,
            HalfMma,
            Act::F32,
            Back::Q6Mma,
            Optimal,
            K_Q6_MMA,
        ),
        (Q6G64, SmallBlock, TensorOps) => entry(
            Q6G64,
            SmallBlock,
            TensorOps,
            Act::F16,
            Back::Q6TensorM64,
            Optimal,
            K_Q6_TENSOR_M64,
        ),

        (Q6G64, MedBlock, BaselineMma) => entry(
            Q6G64,
            MedBlock,
            BaselineMma,
            Act::F32,
            Back::Q6Mma,
            Optimal,
            K_Q6_MMA,
        ),
        (Q6G64, MedBlock, HalfMma) => entry(
            Q6G64,
            MedBlock,
            HalfMma,
            Act::F32,
            Back::Q6Mma,
            Optimal,
            K_Q6_MMA,
        ),
        (Q6G64, MedBlock, TensorOps) => entry(
            Q6G64,
            MedBlock,
            TensorOps,
            Act::F16,
            Back::Q6TensorM64,
            Optimal,
            K_Q6_TENSOR_M64,
        ),

        (Q6G64, LargeBlock, BaselineMma) => entry(
            Q6G64,
            LargeBlock,
            BaselineMma,
            Act::F32,
            Back::Q6Mma,
            Optimal,
            K_Q6_MMA,
        ),
        (Q6G64, LargeBlock, HalfMma) => entry(
            Q6G64,
            LargeBlock,
            HalfMma,
            Act::F32,
            Back::Q6Mma,
            Optimal,
            K_Q6_MMA,
        ),
        (Q6G64, LargeBlock, TensorOps) => entry(
            Q6G64,
            LargeBlock,
            TensorOps,
            Act::F16,
            Back::Q6Tensor,
            Optimal,
            K_Q6_TENSOR,
        ),

        // =====================================================================
        // 4. Q8G64 (15 cells)
        // =====================================================================
        (Q8G64, Decode, BaselineMma) => entry(
            Q8G64,
            Decode,
            BaselineMma,
            Act::F32,
            Back::Q8Row,
            Optimal,
            K_Q8_ROW,
        ),
        (Q8G64, Decode, HalfMma) => entry(
            Q8G64,
            Decode,
            HalfMma,
            Act::F32,
            Back::Q8Row,
            Optimal,
            K_Q8_ROW,
        ),
        (Q8G64, Decode, TensorOps) => entry(
            Q8G64,
            Decode,
            TensorOps,
            Act::F32,
            Back::Q8Row,
            Optimal,
            K_Q8_ROW,
        ),

        (Q8G64, Skinny, BaselineMma) => entry(
            Q8G64,
            Skinny,
            BaselineMma,
            Act::F32,
            Back::Q8Skinny,
            Optimal,
            K_Q8_SKINNY,
        ),
        (Q8G64, Skinny, HalfMma) => entry(
            Q8G64,
            Skinny,
            HalfMma,
            Act::F32,
            Back::Q8Skinny,
            Optimal,
            K_Q8_SKINNY,
        ),
        (Q8G64, Skinny, TensorOps) => entry(
            Q8G64,
            Skinny,
            TensorOps,
            Act::F16,
            Back::Q8Skinny,
            Optimal,
            K_Q8_SKINNY_TENSOR,
        ),

        (Q8G64, SmallBlock, BaselineMma) => entry(
            Q8G64,
            SmallBlock,
            BaselineMma,
            Act::F32,
            Back::Q8Mma,
            Optimal,
            K_Q8_MMA,
        ),
        (Q8G64, SmallBlock, HalfMma) => entry(
            Q8G64,
            SmallBlock,
            HalfMma,
            Act::F32,
            Back::Q8Mma,
            Optimal,
            K_Q8_MMA,
        ),
        (Q8G64, SmallBlock, TensorOps) => entry(
            Q8G64,
            SmallBlock,
            TensorOps,
            Act::F16,
            Back::Q8TensorM64,
            Optimal,
            K_Q8_TENSOR_M64,
        ),

        (Q8G64, MedBlock, BaselineMma) => entry(
            Q8G64,
            MedBlock,
            BaselineMma,
            Act::F32,
            Back::Q8Mma,
            Optimal,
            K_Q8_MMA,
        ),
        (Q8G64, MedBlock, HalfMma) => entry(
            Q8G64,
            MedBlock,
            HalfMma,
            Act::F32,
            Back::Q8Mma,
            Optimal,
            K_Q8_MMA,
        ),
        (Q8G64, MedBlock, TensorOps) => {
            if prefer_w4a8 {
                entry(
                    Q8G64,
                    MedBlock,
                    TensorOps,
                    Act::Int8G64,
                    Back::Q8TensorW8A8M64,
                    Optimal,
                    K_Q8_W8A8_M64,
                )
            } else {
                entry(
                    Q8G64,
                    MedBlock,
                    TensorOps,
                    Act::F16,
                    Back::Q8TensorM64,
                    Optimal,
                    K_Q8_TENSOR_M64,
                )
            }
        }

        (Q8G64, LargeBlock, BaselineMma) => entry(
            Q8G64,
            LargeBlock,
            BaselineMma,
            Act::F32,
            Back::Q8Mma,
            Optimal,
            K_Q8_MMA,
        ),
        (Q8G64, LargeBlock, HalfMma) => entry(
            Q8G64,
            LargeBlock,
            HalfMma,
            Act::F32,
            Back::Q8Mma,
            Optimal,
            K_Q8_MMA,
        ),
        (Q8G64, LargeBlock, TensorOps) => {
            if prefer_w4a8 {
                entry(
                    Q8G64,
                    LargeBlock,
                    TensorOps,
                    Act::Int8G64,
                    Back::Q8TensorW8A8,
                    Optimal,
                    K_Q8_W8A8,
                )
            } else {
                entry(
                    Q8G64,
                    LargeBlock,
                    TensorOps,
                    Act::F16,
                    Back::Q8Tensor,
                    Optimal,
                    K_Q8_TENSOR,
                )
            }
        }

        // =====================================================================
        // 5. Bf16 (15 cells)
        // =====================================================================
        (Bf16, Decode, BaselineMma) => entry(
            Bf16,
            Decode,
            BaselineMma,
            Act::F32,
            Back::Bf16Row,
            Optimal,
            K_BF16_ROW,
        ),
        (Bf16, Decode, HalfMma) => entry(
            Bf16,
            Decode,
            HalfMma,
            Act::F32,
            Back::Bf16Row,
            Optimal,
            K_BF16_ROW,
        ),
        (Bf16, Decode, TensorOps) => entry(
            Bf16,
            Decode,
            TensorOps,
            Act::F32,
            Back::Bf16Row,
            Optimal,
            K_BF16_ROW,
        ),

        (Bf16, Skinny, BaselineMma) => entry(
            Bf16,
            Skinny,
            BaselineMma,
            Act::F32,
            Back::Bf16Row,
            Optimal,
            K_BF16_ROW,
        ),
        (Bf16, Skinny, HalfMma) => entry(
            Bf16,
            Skinny,
            HalfMma,
            Act::F32,
            Back::Bf16Row,
            Optimal,
            K_BF16_ROW,
        ),
        (Bf16, Skinny, TensorOps) => entry(
            Bf16,
            Skinny,
            TensorOps,
            Act::F32,
            Back::Bf16BfloatMma,
            Optimal,
            K_BF16_BFLOAT_MMA,
        ),

        (Bf16, SmallBlock, BaselineMma) => entry(
            Bf16,
            SmallBlock,
            BaselineMma,
            Act::F32,
            Back::Bf16Mma,
            Optimal,
            K_BF16_MMA,
        ),
        (Bf16, SmallBlock, HalfMma) => entry(
            Bf16,
            SmallBlock,
            HalfMma,
            Act::F32,
            Back::Bf16Mma,
            Optimal,
            K_BF16_MMA,
        ),
        (Bf16, SmallBlock, TensorOps) => entry(
            Bf16,
            SmallBlock,
            TensorOps,
            Act::Bf16,
            Back::Bf16Tensor,
            Optimal,
            K_BF16_TENSOR,
        ),

        (Bf16, MedBlock, BaselineMma) => entry(
            Bf16,
            MedBlock,
            BaselineMma,
            Act::F32,
            Back::Bf16Mma,
            Optimal,
            K_BF16_MMA,
        ),
        (Bf16, MedBlock, HalfMma) => entry(
            Bf16,
            MedBlock,
            HalfMma,
            Act::F32,
            Back::Bf16Mma,
            Optimal,
            K_BF16_MMA,
        ),
        (Bf16, MedBlock, TensorOps) => entry(
            Bf16,
            MedBlock,
            TensorOps,
            Act::Bf16,
            Back::Bf16Tensor,
            Optimal,
            K_BF16_TENSOR,
        ),

        (Bf16, LargeBlock, BaselineMma) => entry(
            Bf16,
            LargeBlock,
            BaselineMma,
            Act::F32,
            Back::Bf16Mma,
            Optimal,
            K_BF16_MMA,
        ),
        (Bf16, LargeBlock, HalfMma) => entry(
            Bf16,
            LargeBlock,
            HalfMma,
            Act::F32,
            Back::Bf16Mma,
            Optimal,
            K_BF16_MMA,
        ),
        (Bf16, LargeBlock, TensorOps) => entry(
            Bf16,
            LargeBlock,
            TensorOps,
            Act::Bf16,
            Back::Bf16Tensor,
            Optimal,
            K_BF16_TENSOR,
        ),

        // =====================================================================
        // 6. Fp8E4M3 (15 cells)
        // =====================================================================
        (Fp8E4M3, Decode, BaselineMma) => entry(
            Fp8E4M3,
            Decode,
            BaselineMma,
            Act::F32,
            Back::Fp8Block,
            Optimal,
            K_FP8_BLOCK,
        ),
        (Fp8E4M3, Decode, HalfMma) => entry(
            Fp8E4M3,
            Decode,
            HalfMma,
            Act::F32,
            Back::Fp8Block,
            Optimal,
            K_FP8_BLOCK,
        ),
        (Fp8E4M3, Decode, TensorOps) => entry(
            Fp8E4M3,
            Decode,
            TensorOps,
            Act::F32,
            Back::Fp8Block,
            Optimal,
            K_FP8_BLOCK,
        ),

        (Fp8E4M3, Skinny, BaselineMma) => entry(
            Fp8E4M3,
            Skinny,
            BaselineMma,
            Act::F32,
            Back::Fp8Block,
            Optimal,
            K_FP8_BLOCK,
        ),
        (Fp8E4M3, Skinny, HalfMma) => entry(
            Fp8E4M3,
            Skinny,
            HalfMma,
            Act::F32,
            Back::Fp8Block,
            Optimal,
            K_FP8_BLOCK,
        ),
        (Fp8E4M3, Skinny, TensorOps) => entry(
            Fp8E4M3,
            Skinny,
            TensorOps,
            Act::F32,
            Back::Fp8Block,
            Optimal,
            K_FP8_BLOCK,
        ),

        (Fp8E4M3, SmallBlock, BaselineMma) => entry(
            Fp8E4M3,
            SmallBlock,
            BaselineMma,
            Act::F32,
            Back::Fp8Block,
            Fallback {
                reason: "no 64x64 FP8 MMA tile; using 32-col f8e4m3_block_matmul",
            },
            K_FP8_BLOCK,
        ),
        (Fp8E4M3, SmallBlock, HalfMma) => entry(
            Fp8E4M3,
            SmallBlock,
            HalfMma,
            Act::F32,
            Back::Fp8Block,
            Fallback {
                reason: "no 64x64 FP8 half-MMA tile; using 32-col f8e4m3_block_matmul",
            },
            K_FP8_BLOCK,
        ),
        (Fp8E4M3, SmallBlock, TensorOps) => entry(
            Fp8E4M3,
            SmallBlock,
            TensorOps,
            Act::F32,
            Back::Fp8Block,
            Fallback {
                reason: "no Metal 4 FP8 TensorOps kernel; using f8e4m3_block_matmul",
            },
            K_FP8_BLOCK,
        ),

        (Fp8E4M3, MedBlock, BaselineMma) => entry(
            Fp8E4M3,
            MedBlock,
            BaselineMma,
            Act::F32,
            Back::Fp8Block,
            Fallback {
                reason: "no 64x64 FP8 MMA tile; using 32-col f8e4m3_block_matmul",
            },
            K_FP8_BLOCK,
        ),
        (Fp8E4M3, MedBlock, HalfMma) => entry(
            Fp8E4M3,
            MedBlock,
            HalfMma,
            Act::F32,
            Back::Fp8Block,
            Fallback {
                reason: "no 64x64 FP8 half-MMA tile; using 32-col f8e4m3_block_matmul",
            },
            K_FP8_BLOCK,
        ),
        (Fp8E4M3, MedBlock, TensorOps) => entry(
            Fp8E4M3,
            MedBlock,
            TensorOps,
            Act::F32,
            Back::Fp8Block,
            Fallback {
                reason: "no Metal 4 FP8 TensorOps kernel; using f8e4m3_block_matmul",
            },
            K_FP8_BLOCK,
        ),

        (Fp8E4M3, LargeBlock, BaselineMma) => entry(
            Fp8E4M3,
            LargeBlock,
            BaselineMma,
            Act::F32,
            Back::Fp8Block,
            Fallback {
                reason: "no 64x64 FP8 MMA tile; using 32-col f8e4m3_block_matmul",
            },
            K_FP8_BLOCK,
        ),
        (Fp8E4M3, LargeBlock, HalfMma) => entry(
            Fp8E4M3,
            LargeBlock,
            HalfMma,
            Act::F32,
            Back::Fp8Block,
            Fallback {
                reason: "no 64x64 FP8 half-MMA tile; using 32-col f8e4m3_block_matmul",
            },
            K_FP8_BLOCK,
        ),
        (Fp8E4M3, LargeBlock, TensorOps) => entry(
            Fp8E4M3,
            LargeBlock,
            TensorOps,
            Act::F32,
            Back::Fp8Block,
            Fallback {
                reason: "no Metal 4 FP8 TensorOps kernel; using f8e4m3_block_matmul",
            },
            K_FP8_BLOCK,
        ),

        // =====================================================================
        // 7. F32 (15 cells)
        // =====================================================================
        (F32, Decode, BaselineMma) => entry(
            F32,
            Decode,
            BaselineMma,
            Act::F32,
            Back::F32Row,
            Optimal,
            K_F32_ROW,
        ),
        (F32, Decode, HalfMma) => entry(
            F32,
            Decode,
            HalfMma,
            Act::F32,
            Back::F32Row,
            Optimal,
            K_F32_ROW,
        ),
        (F32, Decode, TensorOps) => entry(
            F32,
            Decode,
            TensorOps,
            Act::F32,
            Back::F32Row,
            Optimal,
            K_F32_ROW,
        ),

        (F32, Skinny, BaselineMma) => entry(
            F32,
            Skinny,
            BaselineMma,
            Act::F32,
            Back::F32Row,
            Optimal,
            K_F32_ROW,
        ),
        (F32, Skinny, HalfMma) => entry(
            F32,
            Skinny,
            HalfMma,
            Act::F32,
            Back::F32Row,
            Optimal,
            K_F32_ROW,
        ),
        (F32, Skinny, TensorOps) => entry(
            F32,
            Skinny,
            TensorOps,
            Act::F32,
            Back::F32Row,
            Optimal,
            K_F32_ROW,
        ),

        (F32, SmallBlock, BaselineMma) => entry(
            F32,
            SmallBlock,
            BaselineMma,
            Act::F32,
            Back::F32Row,
            Fallback {
                reason: "no tiled F32 MMA kernel; using simdgroup-row F32 matmul",
            },
            K_F32_ROW,
        ),
        (F32, SmallBlock, HalfMma) => entry(
            F32,
            SmallBlock,
            HalfMma,
            Act::F32,
            Back::F32Row,
            Fallback {
                reason: "no tiled F32 MMA kernel; using simdgroup-row F32 matmul",
            },
            K_F32_ROW,
        ),
        (F32, SmallBlock, TensorOps) => entry(
            F32,
            SmallBlock,
            TensorOps,
            Act::F32,
            Back::F32Row,
            Fallback {
                reason: "no tiled F32 TensorOps kernel; using simdgroup-row F32 matmul",
            },
            K_F32_ROW,
        ),

        (F32, MedBlock, BaselineMma) => entry(
            F32,
            MedBlock,
            BaselineMma,
            Act::F32,
            Back::F32Row,
            Fallback {
                reason: "no tiled F32 MMA kernel; using simdgroup-row F32 matmul",
            },
            K_F32_ROW,
        ),
        (F32, MedBlock, HalfMma) => entry(
            F32,
            MedBlock,
            HalfMma,
            Act::F32,
            Back::F32Row,
            Fallback {
                reason: "no tiled F32 MMA kernel; using simdgroup-row F32 matmul",
            },
            K_F32_ROW,
        ),
        (F32, MedBlock, TensorOps) => entry(
            F32,
            MedBlock,
            TensorOps,
            Act::F32,
            Back::F32Row,
            Fallback {
                reason: "no tiled F32 TensorOps kernel; using simdgroup-row F32 matmul",
            },
            K_F32_ROW,
        ),

        (F32, LargeBlock, BaselineMma) => entry(
            F32,
            LargeBlock,
            BaselineMma,
            Act::F32,
            Back::F32Row,
            Fallback {
                reason: "no tiled F32 MMA kernel; using simdgroup-row F32 matmul",
            },
            K_F32_ROW,
        ),
        (F32, LargeBlock, HalfMma) => entry(
            F32,
            LargeBlock,
            HalfMma,
            Act::F32,
            Back::F32Row,
            Fallback {
                reason: "no tiled F32 MMA kernel; using simdgroup-row F32 matmul",
            },
            K_F32_ROW,
        ),
        (F32, LargeBlock, TensorOps) => entry(
            F32,
            LargeBlock,
            TensorOps,
            Act::F32,
            Back::F32Row,
            Fallback {
                reason: "no tiled F32 TensorOps kernel; using simdgroup-row F32 matmul",
            },
            K_F32_ROW,
        ),

        // =====================================================================
        // 8. Fwht32Q4G64 (15 cells)
        // =====================================================================
        (Fwht32Q4G64, Decode, BaselineMma) => entry(
            Fwht32Q4G64,
            Decode,
            BaselineMma,
            Act::F32,
            Back::Fwht32Q4Row,
            Optimal,
            K_FWHT32_Q4_ROW,
        ),
        (Fwht32Q4G64, Decode, HalfMma) => entry(
            Fwht32Q4G64,
            Decode,
            HalfMma,
            Act::F32,
            Back::Fwht32Q4Row,
            Optimal,
            K_FWHT32_Q4_ROW,
        ),
        (Fwht32Q4G64, Decode, TensorOps) => entry(
            Fwht32Q4G64,
            Decode,
            TensorOps,
            Act::F32,
            Back::Fwht32Q4Row,
            Optimal,
            K_FWHT32_Q4_ROW,
        ),

        (Fwht32Q4G64, Skinny, BaselineMma) => entry(
            Fwht32Q4G64,
            Skinny,
            BaselineMma,
            Act::F32,
            Back::Fwht32Q4Row,
            Optimal,
            K_FWHT32_Q4_ROW,
        ),
        (Fwht32Q4G64, Skinny, HalfMma) => entry(
            Fwht32Q4G64,
            Skinny,
            HalfMma,
            Act::F16,
            Back::Fwht32Q4SkinnyF16,
            Optimal,
            K_FWHT32_Q4_SKINNY_F16,
        ),
        (Fwht32Q4G64, Skinny, TensorOps) => entry(
            Fwht32Q4G64,
            Skinny,
            TensorOps,
            Act::F16,
            Back::Fwht32Q4SkinnyF16,
            Optimal,
            K_FWHT32_Q4_SKINNY_F16,
        ),

        (Fwht32Q4G64, SmallBlock, BaselineMma) => entry(
            Fwht32Q4G64,
            SmallBlock,
            BaselineMma,
            Act::F32,
            Back::Fwht32Q4Mma,
            Optimal,
            K_FWHT32_Q4_MMA,
        ),
        (Fwht32Q4G64, SmallBlock, HalfMma) => entry(
            Fwht32Q4G64,
            SmallBlock,
            HalfMma,
            Act::F32,
            Back::Fwht32Q4HalfMma,
            Optimal,
            K_FWHT32_Q4_HALF_MMA,
        ),
        (Fwht32Q4G64, SmallBlock, TensorOps) => entry(
            Fwht32Q4G64,
            SmallBlock,
            TensorOps,
            Act::F16,
            Back::Fwht32Q4TensorF16M32,
            Optimal,
            K_FWHT32_Q4_TENSOR_M32,
        ),

        (Fwht32Q4G64, MedBlock, BaselineMma) => entry(
            Fwht32Q4G64,
            MedBlock,
            BaselineMma,
            Act::F32,
            Back::Fwht32Q4Mma,
            Optimal,
            K_FWHT32_Q4_MMA,
        ),
        (Fwht32Q4G64, MedBlock, HalfMma) => entry(
            Fwht32Q4G64,
            MedBlock,
            HalfMma,
            Act::F32,
            Back::Fwht32Q4HalfMma,
            Optimal,
            K_FWHT32_Q4_HALF_MMA,
        ),
        (Fwht32Q4G64, MedBlock, TensorOps) => {
            if prefer_w4a8 {
                entry(
                    Fwht32Q4G64,
                    MedBlock,
                    TensorOps,
                    Act::Int8G64,
                    Back::Fwht32Q4TensorW4A8M64,
                    Optimal,
                    K_FWHT32_Q4_W4A8_M64,
                )
            } else {
                entry(
                    Fwht32Q4G64,
                    MedBlock,
                    TensorOps,
                    Act::F16,
                    Back::Fwht32Q4TensorF16M64,
                    Optimal,
                    K_FWHT32_Q4_TENSOR_M64,
                )
            }
        }

        (Fwht32Q4G64, LargeBlock, BaselineMma) => entry(
            Fwht32Q4G64,
            LargeBlock,
            BaselineMma,
            Act::F32,
            Back::Fwht32Q4Mma,
            Optimal,
            K_FWHT32_Q4_MMA,
        ),
        (Fwht32Q4G64, LargeBlock, HalfMma) => entry(
            Fwht32Q4G64,
            LargeBlock,
            HalfMma,
            Act::F16,
            Back::Fwht32Q4HalfMmaWide,
            Optimal,
            K_FWHT32_Q4_HALF_MMA_WIDE,
        ),
        (Fwht32Q4G64, LargeBlock, TensorOps) => {
            if prefer_w4a8 {
                entry(
                    Fwht32Q4G64,
                    LargeBlock,
                    TensorOps,
                    Act::Int8G64,
                    Back::Fwht32Q4TensorW4A8,
                    Optimal,
                    K_FWHT32_Q4_W4A8,
                )
            } else {
                entry(
                    Fwht32Q4G64,
                    LargeBlock,
                    TensorOps,
                    Act::F16,
                    Back::Fwht32Q4TensorF16,
                    Optimal,
                    K_FWHT32_Q4_TENSOR,
                )
            }
        }
    }
}

const fn build_linear_dispatch_table(prefer_w4a8: bool) -> [LinearDispatchEntry; 120] {
    let placeholder = resolve_linear_entry(
        WeightFormat::Q4G64,
        RowRegime::Decode,
        HardwareTier::BaselineMma,
        prefer_w4a8,
    );
    let mut table = [placeholder; 120];
    let mut idx = 0;
    let mut wi = 0;
    while wi < WeightFormat::ALL.len() {
        let mut ri = 0;
        while ri < RowRegime::ALL.len() {
            let mut ti = 0;
            while ti < HardwareTier::ALL.len() {
                table[idx] = resolve_linear_entry(
                    WeightFormat::ALL[wi],
                    RowRegime::ALL[ri],
                    HardwareTier::ALL[ti],
                    prefer_w4a8,
                );
                idx += 1;
                ti += 1;
            }
            ri += 1;
        }
        wi += 1;
    }
    table
}

/// Complete `8 × 5 × 3 = 120` compile-time linear dispatch matrix (default `prefer_w4a8 = true`).
pub const LINEAR_DISPATCH_TABLE: [LinearDispatchEntry; 120] = build_linear_dispatch_table(true);

// ---------------------------------------------------------------------------
// Parallel MoE grouped dispatch table (6 × 2 × 3 = 36 cells)
// ---------------------------------------------------------------------------

/// Supported sparse MoE expert weight formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeWeightFormat {
    Q4G64,
    Q5G64,
    Q6G64,
    Q8G64,
    Bf16,
    F32,
}

impl MoeWeightFormat {
    pub const ALL: [MoeWeightFormat; 6] = [
        Self::Q4G64,
        Self::Q5G64,
        Self::Q6G64,
        Self::Q8G64,
        Self::Bf16,
        Self::F32,
    ];

    /// Short human-readable label for logs and verification reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q4G64 => "q4g64",
            Self::Q5G64 => "q5g64",
            Self::Q6G64 => "q6g64",
            Self::Q8G64 => "q8g64",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }
}

/// Sparse MoE token-count execution regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeRegime {
    /// Decode / short-batch GPU-indirect grouped GEMV (`T <= 16`).
    IndirectGemv,
    /// Prefill 3-bucket `{64, 32, 16}` grouped GEMM (`T > 16`).
    BucketedGemm,
}

impl MoeRegime {
    pub const ALL: [MoeRegime; 2] = [Self::IndirectGemv, Self::BucketedGemm];

    pub const fn from_tokens(tokens: usize) -> Self {
        if tokens <= 16 {
            Self::IndirectGemv
        } else {
            Self::BucketedGemm
        }
    }

    /// Short human-readable label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IndirectGemv => "indirect_gemv",
            Self::BucketedGemm => "bucketed_gemm",
        }
    }
}

/// Concrete GPU backend for a sparse MoE grouped dispatch cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MoeBackend {
    IndirectGemvQ4,
    IndirectGemvQ5,
    IndirectGemvQ6,
    IndirectGemvQ8,
    IndirectGemvBf16,
    IndirectGemvF32,
    BucketedGemmQ4,
    BucketedGemmQ5,
    BucketedGemmQ6,
    BucketedGemmQ8,
    BucketedGemmBf16,
    BucketedTensorGemmQ4,
    BucketedTensorGemmQ5,
    BucketedTensorGemmQ6,
    BucketedTensorGemmQ8,
    BucketedTensorGemmBf16,
    GroupedF32,
}

/// One cell of the compile-time MoE grouped dispatch table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeDispatchEntry {
    pub weight: MoeWeightFormat,
    pub regime: MoeRegime,
    pub tier: HardwareTier,
    pub backend: MoeBackend,
    pub status: EntryStatus,
    pub required_kernels: &'static [&'static str],
}

const K_MOE_GEMV_Q4: &[&str] = &[
    "moe_plan_indirect_gemv",
    MOE_PLAN_INDIRECT_GEMV_E512_KERNEL,
    "moe_gemv_w13_situ_q4_r1",
    "moe_gemv_w2_q4_r1",
    "moe_gemv_w13_situ_q4_r8",
    "moe_gemv_w2_q4_r8",
    "moe_gemv_w13_situ_q4",
    "moe_gemv_w2_q4",
    "moe_combine_topk_f32",
];
const K_MOE_GEMV_Q5: &[&str] = &[
    "moe_plan_indirect_gemv",
    MOE_PLAN_INDIRECT_GEMV_E512_KERNEL,
    "moe_gemv_w13_situ_q5_r1",
    "moe_gemv_w2_q5_r1",
    "moe_gemv_w13_situ_q5_r8",
    "moe_gemv_w2_q5_r8",
    "moe_gemv_w13_situ_q5",
    "moe_gemv_w2_q5",
    "moe_combine_topk_f32",
];
const K_MOE_GEMV_Q6: &[&str] = &[
    "moe_plan_indirect_gemv",
    MOE_PLAN_INDIRECT_GEMV_E512_KERNEL,
    "moe_gemv_w13_situ_q6_r1",
    "moe_gemv_w2_q6_r1",
    "moe_gemv_w13_situ_q6_r8",
    "moe_gemv_w2_q6_r8",
    "moe_gemv_w13_situ_q6",
    "moe_gemv_w2_q6",
    "moe_combine_topk_f32",
];
const K_MOE_GEMV_Q8: &[&str] = &[
    "moe_plan_indirect_gemv",
    MOE_PLAN_INDIRECT_GEMV_E512_KERNEL,
    "moe_gemv_w13_situ_q8_r1",
    "moe_gemv_w2_q8_r1",
    "moe_gemv_w13_situ_q8_r8",
    "moe_gemv_w2_q8_r8",
    "moe_gemv_w13_situ_q8",
    "moe_gemv_w2_q8",
    "moe_combine_topk_f32",
];
const K_MOE_GEMV_BF16: &[&str] = &[
    "moe_plan_indirect_gemv",
    MOE_PLAN_INDIRECT_GEMV_E512_KERNEL,
    "moe_gemv_w13_situ_bf16",
    "moe_gemv_w2_bf16",
    "moe_combine_topk_f32",
];
const K_MOE_GEMV_F32: &[&str] = &[
    "moe_plan_indirect_gemv",
    MOE_PLAN_INDIRECT_GEMV_E512_KERNEL,
    "moe_gemv_w13_situ_f32",
    "moe_gemv_w2_f32",
    "moe_combine_topk_f32",
];

const K_MOE_GEMM_Q4: &[&str] = &[
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    MOE_SCAN_E512_KERNEL,
    "moe_place_tokens",
    "moe_f32_to_f16_sat",
    "moe_gemm_w13_situ_q4_m64",
    "moe_gemm_w2_q4_m64",
    "moe_gemm_w13_situ_q4_m32",
    "moe_gemm_w2_q4_m32",
    "moe_gemm_w13_situ_q4_m16",
    "moe_gemm_w2_q4_m16",
    "moe_combine_topk_f32",
];
const K_MOE_GEMM_Q5: &[&str] = &[
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    MOE_SCAN_E512_KERNEL,
    "moe_place_tokens",
    "moe_f32_to_f16_sat",
    "moe_gemm_w13_situ_q5_m64",
    "moe_gemm_w2_q5_m64",
    "moe_gemm_w13_situ_q5_m32",
    "moe_gemm_w2_q5_m32",
    "moe_gemm_w13_situ_q5_m16",
    "moe_gemm_w2_q5_m16",
    "moe_combine_topk_f32",
];
const K_MOE_GEMM_Q6: &[&str] = &[
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    MOE_SCAN_E512_KERNEL,
    "moe_place_tokens",
    "moe_f32_to_f16_sat",
    "moe_gemm_w13_situ_q6_m64",
    "moe_gemm_w2_q6_m64",
    "moe_gemm_w13_situ_q6_m32",
    "moe_gemm_w2_q6_m32",
    "moe_gemm_w13_situ_q6_m16",
    "moe_gemm_w2_q6_m16",
    "moe_combine_topk_f32",
];
const K_MOE_GEMM_Q8: &[&str] = &[
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    MOE_SCAN_E512_KERNEL,
    "moe_place_tokens",
    "moe_f32_to_f16_sat",
    "moe_gemm_w13_situ_q8_m64",
    "moe_gemm_w2_q8_m64",
    "moe_gemm_w13_situ_q8_m32",
    "moe_gemm_w2_q8_m32",
    "moe_gemm_w13_situ_q8_m16",
    "moe_gemm_w2_q8_m16",
    "moe_combine_topk_f32",
];
const K_MOE_GEMM_BF16: &[&str] = &[
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    MOE_SCAN_E512_KERNEL,
    "moe_place_tokens",
    "moe_f32_to_f16_sat",
    "moe_gemm_w13_situ_bf16_m64",
    "moe_gemm_w2_bf16_m64",
    "moe_gemm_w13_situ_bf16_m32",
    "moe_gemm_w2_bf16_m32",
    "moe_gemm_w13_situ_bf16_m16",
    "moe_gemm_w2_bf16_m16",
    "moe_combine_topk_f32",
];
const K_MOE_TENSOR_Q4: &[&str] = &[
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    MOE_SCAN_E512_KERNEL,
    "moe_scan_and_emit_buckets_4b",
    MOE_SCAN_4B_E512_KERNEL,
    MOE_PLAN_TENSOR_4B_SMALL_E512_KERNEL,
    "moe_place_tokens",
    MOE_GATHER_X_HALF_KERNEL,
    F32_TO_I8_G64_KERNEL,
    super::BF16_TO_I8_G64_KERNEL,
    "moe_gemm_w13_situ_q4_tensor_m128",
    "moe_gemm_w2_q4_tensor_m128",
    "moe_gemm_w13_situ_q4_tensor_m64",
    "moe_gemm_w2_q4_tensor_m64",
    "moe_gemm_w13_situ_q4_tensor_m32",
    "moe_gemm_w13_situ_q4_idx_tensor_m32",
    "moe_gemm_w2_q4_tensor_m32",
    "moe_gemm_w13_situ_q4_tensor_m16",
    "moe_gemm_w13_situ_q4_idx_tensor_m16",
    "moe_gemm_w2_q4_tensor_m16",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m128",
    "moe_gemm_w2_q4_w4a8_tensor_m128",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m64",
    "moe_gemm_w2_q4_w4a8_tensor_m64",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m32",
    "moe_gemm_w2_q4_w4a8_tensor_m32",
    "moe_gemm_w13_situ_q4_w4a8_tensor_m16",
    "moe_gemm_w2_q4_w4a8_tensor_m16",
    "moe_combine_topk_f32",
    "moe_combine_topk_bf16",
];
const K_MOE_TENSOR_Q5: &[&str] = &[
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    MOE_SCAN_E512_KERNEL,
    "moe_scan_and_emit_buckets_4b",
    MOE_SCAN_4B_E512_KERNEL,
    MOE_PLAN_TENSOR_4B_SMALL_E512_KERNEL,
    "moe_place_tokens",
    MOE_GATHER_X_HALF_KERNEL,
    "moe_gemm_w13_situ_q5_tensor_m64",
    "moe_gemm_w2_q5_tensor_m64",
    "moe_gemm_w13_situ_q5_tensor_m32",
    "moe_gemm_w2_q5_tensor_m32",
    "moe_gemm_w13_situ_q5_tensor_m16",
    "moe_gemm_w2_q5_tensor_m16",
    "moe_combine_topk_f32",
];
const K_MOE_TENSOR_Q6: &[&str] = &[
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    MOE_SCAN_E512_KERNEL,
    "moe_scan_and_emit_buckets_4b",
    MOE_SCAN_4B_E512_KERNEL,
    MOE_PLAN_TENSOR_4B_SMALL_E512_KERNEL,
    "moe_place_tokens",
    MOE_GATHER_X_HALF_KERNEL,
    "moe_gemm_w13_situ_q6_tensor_m64",
    "moe_gemm_w2_q6_tensor_m64",
    "moe_gemm_w13_situ_q6_tensor_m32",
    "moe_gemm_w2_q6_tensor_m32",
    "moe_gemm_w13_situ_q6_tensor_m16",
    "moe_gemm_w2_q6_tensor_m16",
    "moe_combine_topk_f32",
];
const K_MOE_TENSOR_Q8: &[&str] = &[
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    MOE_SCAN_E512_KERNEL,
    "moe_scan_and_emit_buckets_4b",
    MOE_SCAN_4B_E512_KERNEL,
    MOE_PLAN_TENSOR_4B_SMALL_E512_KERNEL,
    "moe_place_tokens",
    MOE_GATHER_X_HALF_KERNEL,
    "moe_gemm_w13_situ_q8_tensor_m64",
    "moe_gemm_w2_q8_tensor_m64",
    "moe_gemm_w13_situ_q8_tensor_m32",
    "moe_gemm_w2_q8_tensor_m32",
    "moe_gemm_w13_situ_q8_tensor_m16",
    "moe_gemm_w2_q8_tensor_m16",
    "moe_combine_topk_f32",
];
const K_MOE_TENSOR_BF16: &[&str] = &[
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    MOE_SCAN_E512_KERNEL,
    "moe_scan_and_emit_buckets_4b",
    MOE_SCAN_4B_E512_KERNEL,
    MOE_PLAN_TENSOR_4B_SMALL_E512_KERNEL,
    "moe_place_tokens",
    MOE_GATHER_X_HALF_KERNEL,
    "moe_gemm_w13_situ_bf16_tensor_m64",
    "moe_gemm_w2_bf16_tensor_m64",
    "moe_gemm_w13_situ_bf16_tensor_m32",
    "moe_gemm_w2_bf16_tensor_m32",
    "moe_gemm_w13_situ_bf16_tensor_m16",
    "moe_gemm_w2_bf16_tensor_m16",
    "moe_combine_topk_f32",
];
const K_MOE_GROUPED_F32: &[&str] = &[
    "moe_hist_experts",
    "moe_scan_and_emit_buckets",
    MOE_SCAN_E512_KERNEL,
    "moe_place_tokens",
    "moe_grouped_f32_w13_situ",
    "moe_grouped_f32_w2",
    "moe_combine_topk_f32",
];

const fn moe_entry(
    weight: MoeWeightFormat,
    regime: MoeRegime,
    tier: HardwareTier,
    backend: MoeBackend,
    status: EntryStatus,
    required_kernels: &'static [&'static str],
) -> MoeDispatchEntry {
    MoeDispatchEntry {
        weight,
        regime,
        tier,
        backend,
        status,
        required_kernels,
    }
}

/// Wildcard-free compile-time resolver covering all `6 × 2 × 3 = 36` MoE cells.
pub const fn resolve_moe_entry(
    weight: MoeWeightFormat,
    regime: MoeRegime,
    tier: HardwareTier,
) -> MoeDispatchEntry {
    use EntryStatus::{Fallback, Optimal};
    use HardwareTier::{BaselineMma, HalfMma, TensorOps};
    use MoeBackend as B;
    use MoeRegime::{BucketedGemm, IndirectGemv};
    use MoeWeightFormat::{Bf16, F32, Q4G64, Q5G64, Q6G64, Q8G64};

    const F32_MOE_FALLBACK: EntryStatus = Fallback {
        reason: "no tiled F32 MoE GEMM; using grouped row-wise F32 MoE kernel",
    };

    match (weight, regime, tier) {
        (Q4G64, IndirectGemv, BaselineMma) => moe_entry(
            Q4G64,
            IndirectGemv,
            BaselineMma,
            B::IndirectGemvQ4,
            Optimal,
            K_MOE_GEMV_Q4,
        ),
        (Q4G64, IndirectGemv, HalfMma) => moe_entry(
            Q4G64,
            IndirectGemv,
            HalfMma,
            B::IndirectGemvQ4,
            Optimal,
            K_MOE_GEMV_Q4,
        ),
        (Q4G64, IndirectGemv, TensorOps) => moe_entry(
            Q4G64,
            IndirectGemv,
            TensorOps,
            B::IndirectGemvQ4,
            Optimal,
            K_MOE_GEMV_Q4,
        ),
        (Q4G64, BucketedGemm, BaselineMma) => moe_entry(
            Q4G64,
            BucketedGemm,
            BaselineMma,
            B::BucketedGemmQ4,
            Optimal,
            K_MOE_GEMM_Q4,
        ),
        (Q4G64, BucketedGemm, HalfMma) => moe_entry(
            Q4G64,
            BucketedGemm,
            HalfMma,
            B::BucketedGemmQ4,
            Optimal,
            K_MOE_GEMM_Q4,
        ),
        (Q4G64, BucketedGemm, TensorOps) => moe_entry(
            Q4G64,
            BucketedGemm,
            TensorOps,
            B::BucketedTensorGemmQ4,
            Optimal,
            K_MOE_TENSOR_Q4,
        ),

        (Q5G64, IndirectGemv, BaselineMma) => moe_entry(
            Q5G64,
            IndirectGemv,
            BaselineMma,
            B::IndirectGemvQ5,
            Optimal,
            K_MOE_GEMV_Q5,
        ),
        (Q5G64, IndirectGemv, HalfMma) => moe_entry(
            Q5G64,
            IndirectGemv,
            HalfMma,
            B::IndirectGemvQ5,
            Optimal,
            K_MOE_GEMV_Q5,
        ),
        (Q5G64, IndirectGemv, TensorOps) => moe_entry(
            Q5G64,
            IndirectGemv,
            TensorOps,
            B::IndirectGemvQ5,
            Optimal,
            K_MOE_GEMV_Q5,
        ),
        (Q5G64, BucketedGemm, BaselineMma) => moe_entry(
            Q5G64,
            BucketedGemm,
            BaselineMma,
            B::BucketedGemmQ5,
            Optimal,
            K_MOE_GEMM_Q5,
        ),
        (Q5G64, BucketedGemm, HalfMma) => moe_entry(
            Q5G64,
            BucketedGemm,
            HalfMma,
            B::BucketedGemmQ5,
            Optimal,
            K_MOE_GEMM_Q5,
        ),
        (Q5G64, BucketedGemm, TensorOps) => moe_entry(
            Q5G64,
            BucketedGemm,
            TensorOps,
            B::BucketedTensorGemmQ5,
            Optimal,
            K_MOE_TENSOR_Q5,
        ),

        (Q6G64, IndirectGemv, BaselineMma) => moe_entry(
            Q6G64,
            IndirectGemv,
            BaselineMma,
            B::IndirectGemvQ6,
            Optimal,
            K_MOE_GEMV_Q6,
        ),
        (Q6G64, IndirectGemv, HalfMma) => moe_entry(
            Q6G64,
            IndirectGemv,
            HalfMma,
            B::IndirectGemvQ6,
            Optimal,
            K_MOE_GEMV_Q6,
        ),
        (Q6G64, IndirectGemv, TensorOps) => moe_entry(
            Q6G64,
            IndirectGemv,
            TensorOps,
            B::IndirectGemvQ6,
            Optimal,
            K_MOE_GEMV_Q6,
        ),
        (Q6G64, BucketedGemm, BaselineMma) => moe_entry(
            Q6G64,
            BucketedGemm,
            BaselineMma,
            B::BucketedGemmQ6,
            Optimal,
            K_MOE_GEMM_Q6,
        ),
        (Q6G64, BucketedGemm, HalfMma) => moe_entry(
            Q6G64,
            BucketedGemm,
            HalfMma,
            B::BucketedGemmQ6,
            Optimal,
            K_MOE_GEMM_Q6,
        ),
        (Q6G64, BucketedGemm, TensorOps) => moe_entry(
            Q6G64,
            BucketedGemm,
            TensorOps,
            B::BucketedTensorGemmQ6,
            Optimal,
            K_MOE_TENSOR_Q6,
        ),

        (Q8G64, IndirectGemv, BaselineMma) => moe_entry(
            Q8G64,
            IndirectGemv,
            BaselineMma,
            B::IndirectGemvQ8,
            Optimal,
            K_MOE_GEMV_Q8,
        ),
        (Q8G64, IndirectGemv, HalfMma) => moe_entry(
            Q8G64,
            IndirectGemv,
            HalfMma,
            B::IndirectGemvQ8,
            Optimal,
            K_MOE_GEMV_Q8,
        ),
        (Q8G64, IndirectGemv, TensorOps) => moe_entry(
            Q8G64,
            IndirectGemv,
            TensorOps,
            B::IndirectGemvQ8,
            Optimal,
            K_MOE_GEMV_Q8,
        ),
        (Q8G64, BucketedGemm, BaselineMma) => moe_entry(
            Q8G64,
            BucketedGemm,
            BaselineMma,
            B::BucketedGemmQ8,
            Optimal,
            K_MOE_GEMM_Q8,
        ),
        (Q8G64, BucketedGemm, HalfMma) => moe_entry(
            Q8G64,
            BucketedGemm,
            HalfMma,
            B::BucketedGemmQ8,
            Optimal,
            K_MOE_GEMM_Q8,
        ),
        (Q8G64, BucketedGemm, TensorOps) => moe_entry(
            Q8G64,
            BucketedGemm,
            TensorOps,
            B::BucketedTensorGemmQ8,
            Optimal,
            K_MOE_TENSOR_Q8,
        ),

        (Bf16, IndirectGemv, BaselineMma) => moe_entry(
            Bf16,
            IndirectGemv,
            BaselineMma,
            B::IndirectGemvBf16,
            Optimal,
            K_MOE_GEMV_BF16,
        ),
        (Bf16, IndirectGemv, HalfMma) => moe_entry(
            Bf16,
            IndirectGemv,
            HalfMma,
            B::IndirectGemvBf16,
            Optimal,
            K_MOE_GEMV_BF16,
        ),
        (Bf16, IndirectGemv, TensorOps) => moe_entry(
            Bf16,
            IndirectGemv,
            TensorOps,
            B::IndirectGemvBf16,
            Optimal,
            K_MOE_GEMV_BF16,
        ),
        (Bf16, BucketedGemm, BaselineMma) => moe_entry(
            Bf16,
            BucketedGemm,
            BaselineMma,
            B::BucketedGemmBf16,
            Optimal,
            K_MOE_GEMM_BF16,
        ),
        (Bf16, BucketedGemm, HalfMma) => moe_entry(
            Bf16,
            BucketedGemm,
            HalfMma,
            B::BucketedGemmBf16,
            Optimal,
            K_MOE_GEMM_BF16,
        ),
        (Bf16, BucketedGemm, TensorOps) => moe_entry(
            Bf16,
            BucketedGemm,
            TensorOps,
            B::BucketedTensorGemmBf16,
            Optimal,
            K_MOE_TENSOR_BF16,
        ),

        (F32, IndirectGemv, BaselineMma) => moe_entry(
            F32,
            IndirectGemv,
            BaselineMma,
            B::IndirectGemvF32,
            Optimal,
            K_MOE_GEMV_F32,
        ),
        (F32, IndirectGemv, HalfMma) => moe_entry(
            F32,
            IndirectGemv,
            HalfMma,
            B::IndirectGemvF32,
            Optimal,
            K_MOE_GEMV_F32,
        ),
        (F32, IndirectGemv, TensorOps) => moe_entry(
            F32,
            IndirectGemv,
            TensorOps,
            B::IndirectGemvF32,
            Optimal,
            K_MOE_GEMV_F32,
        ),
        (F32, BucketedGemm, BaselineMma) => moe_entry(
            F32,
            BucketedGemm,
            BaselineMma,
            B::GroupedF32,
            F32_MOE_FALLBACK,
            K_MOE_GROUPED_F32,
        ),
        (F32, BucketedGemm, HalfMma) => moe_entry(
            F32,
            BucketedGemm,
            HalfMma,
            B::GroupedF32,
            F32_MOE_FALLBACK,
            K_MOE_GROUPED_F32,
        ),
        (F32, BucketedGemm, TensorOps) => moe_entry(
            F32,
            BucketedGemm,
            TensorOps,
            B::GroupedF32,
            F32_MOE_FALLBACK,
            K_MOE_GROUPED_F32,
        ),
    }
}

const fn build_moe_dispatch_table() -> [MoeDispatchEntry; 36] {
    let placeholder = resolve_moe_entry(
        MoeWeightFormat::Q4G64,
        MoeRegime::IndirectGemv,
        HardwareTier::BaselineMma,
    );
    let mut table = [placeholder; 36];
    let mut idx = 0;
    let mut wi = 0;
    while wi < MoeWeightFormat::ALL.len() {
        let mut ri = 0;
        while ri < MoeRegime::ALL.len() {
            let mut ti = 0;
            while ti < HardwareTier::ALL.len() {
                table[idx] = resolve_moe_entry(
                    MoeWeightFormat::ALL[wi],
                    MoeRegime::ALL[ri],
                    HardwareTier::ALL[ti],
                );
                idx += 1;
                ti += 1;
            }
            ri += 1;
        }
        wi += 1;
    }
    table
}

/// Complete `6 × 2 × 3 = 36` compile-time MoE grouped dispatch matrix.
pub const MOE_DISPATCH_TABLE: [MoeDispatchEntry; 36] = build_moe_dispatch_table();

// ---------------------------------------------------------------------------
// Parallel embedding gather dispatch table (6 cells)
// ---------------------------------------------------------------------------

/// Supported embedding table storage formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EmbedWeightFormat {
    Q4G64,
    Q5G64,
    Q6G64,
    Q8G64,
    Bf16,
    F32,
}

impl EmbedWeightFormat {
    pub const ALL: [EmbedWeightFormat; 6] = [
        Self::Q4G64,
        Self::Q5G64,
        Self::Q6G64,
        Self::Q8G64,
        Self::Bf16,
        Self::F32,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q4G64 => "q4g64",
            Self::Q5G64 => "q5g64",
            Self::Q6G64 => "q6g64",
            Self::Q8G64 => "q8g64",
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }
}

/// One cell of the compile-time embedding gather dispatch table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbedDispatchEntry {
    pub weight: EmbedWeightFormat,
    pub kernel: &'static str,
    pub status: EntryStatus,
}

/// Wildcard-free compile-time resolver for all 6 embedding gather formats.
pub const fn resolve_embed_entry(weight: EmbedWeightFormat) -> EmbedDispatchEntry {
    let kernel = match weight {
        EmbedWeightFormat::Q4G64 => EMBED_GATHER_Q4_KERNEL,
        EmbedWeightFormat::Q5G64 => EMBED_GATHER_Q5_KERNEL,
        EmbedWeightFormat::Q6G64 => EMBED_GATHER_Q6_KERNEL,
        EmbedWeightFormat::Q8G64 => EMBED_GATHER_Q8_KERNEL,
        EmbedWeightFormat::Bf16 => EMBED_GATHER_BF16_KERNEL,
        EmbedWeightFormat::F32 => EMBED_GATHER_F32_KERNEL,
    };
    EmbedDispatchEntry {
        weight,
        kernel,
        status: EntryStatus::Optimal,
    }
}

const fn build_embed_dispatch_table() -> [EmbedDispatchEntry; 6] {
    [
        resolve_embed_entry(EmbedWeightFormat::Q4G64),
        resolve_embed_entry(EmbedWeightFormat::Q5G64),
        resolve_embed_entry(EmbedWeightFormat::Q6G64),
        resolve_embed_entry(EmbedWeightFormat::Q8G64),
        resolve_embed_entry(EmbedWeightFormat::Bf16),
        resolve_embed_entry(EmbedWeightFormat::F32),
    ]
}

/// Complete 6-cell compile-time embedding gather dispatch table.
pub const EMBED_DISPATCH_TABLE: [EmbedDispatchEntry; 6] = build_embed_dispatch_table();

// ---------------------------------------------------------------------------
// Kernel requirement collectors
// ---------------------------------------------------------------------------

/// Return the deduplicated list of Metal kernel names needed to serve every
/// [`RowRegime`] for `formats` on `tier`.
pub fn required_linear_kernels(
    formats: &[WeightFormat],
    tier: HardwareTier,
    include_w4a8: bool,
) -> Vec<&'static str> {
    let mut out = Vec::new();
    let mut push_unique = |name: &'static str| {
        if !out.contains(&name) {
            out.push(name);
        }
    };
    for &format in formats {
        for &regime in &RowRegime::ALL {
            let fp16_entry = resolve_linear_entry(format, regime, tier, false);
            for &kernel in fp16_entry.required_kernels {
                push_unique(kernel);
            }
            if include_w4a8 {
                let w4a8_entry = resolve_linear_entry(format, regime, tier, true);
                for &kernel in w4a8_entry.required_kernels {
                    push_unique(kernel);
                }
            }
        }
    }
    out
}

/// Return the deduplicated list of Metal kernel names needed for `formats`
/// embedding gathers.
pub fn required_embed_kernels(formats: &[EmbedWeightFormat]) -> Vec<&'static str> {
    let mut out = Vec::with_capacity(formats.len());
    for &format in formats {
        let kernel = resolve_embed_entry(format).kernel;
        if !out.contains(&kernel) {
            out.push(kernel);
        }
    }
    out
}

/// Return the deduplicated list of Metal kernel names needed to serve every
/// [`MoeRegime`] for `formats` on `tier`.
pub fn required_moe_kernels(formats: &[MoeWeightFormat], tier: HardwareTier) -> Vec<&'static str> {
    let mut out = Vec::new();
    for &format in formats {
        for &regime in &MoeRegime::ALL {
            let entry = resolve_moe_entry(format, regime, tier);
            for &kernel in entry.required_kernels {
                if !out.contains(&kernel) {
                    out.push(kernel);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Unified runtime entrypoints (`encode_linear` and `encode_embed_gather`)
// ---------------------------------------------------------------------------

/// Geometry and precision parameters for [`encode_linear`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearParams {
    pub rows: usize,
    pub out_features: usize,
    pub in_features: usize,
    pub output_format: OutputFormat,
    pub prefer_w4a8: bool,
}

impl LinearParams {
    /// Construct standard FP32-output parameters (`prefer_w4a8 = false`).
    pub const fn f32_out(rows: usize, out_features: usize, in_features: usize) -> Self {
        Self {
            rows,
            out_features,
            in_features,
            output_format: OutputFormat::F32,
            prefer_w4a8: false,
        }
    }

    /// Construct parameters with explicit `prefer_w4a8` preference and FP32 output.
    pub const fn with_w4a8(
        rows: usize,
        out_features: usize,
        in_features: usize,
        prefer_w4a8: bool,
    ) -> Self {
        Self {
            rows,
            out_features,
            in_features,
            output_format: OutputFormat::F32,
            prefer_w4a8,
        }
    }
}

/// Borrowed GPU weight buffers for [`encode_linear`].
#[derive(Clone, Copy)]
pub enum LinearWeight<'a> {
    Q4G64 {
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
    },
    Q5G64 {
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
    },
    Q6G64 {
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
    },
    /// 64-column planar-repacked `Q6G64` weight with packed `(scale, bias)` metadata.
    Q6G64Planar(&'a PlanarQ6Weight),
    Q8G64 {
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
    },
    /// 64-column planar-repacked `Q8G64` weight with packed `(scale, bias)` metadata.
    Q8G64Planar(&'a PlanarQ8Weight),
    Bf16 {
        weight: &'a Buffer,
    },
    Fp8E4M3 {
        weight: &'a Buffer,
        scales: &'a Buffer,
        block_rows: usize,
        block_cols: usize,
    },
    F32 {
        weight: &'a Buffer,
    },
    Fwht32Q4G64 {
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
        in_signs: &'a Buffer,
        out_signs: Option<&'a Buffer>,
    },
}

impl LinearWeight<'_> {
    pub const fn format(&self) -> WeightFormat {
        match self {
            Self::Q4G64 { .. } => WeightFormat::Q4G64,
            Self::Q5G64 { .. } => WeightFormat::Q5G64,
            Self::Q6G64 { .. } | Self::Q6G64Planar(_) => WeightFormat::Q6G64,
            Self::Q8G64 { .. } | Self::Q8G64Planar(_) => WeightFormat::Q8G64,
            Self::Bf16 { .. } => WeightFormat::Bf16,
            Self::Fp8E4M3 { .. } => WeightFormat::Fp8E4M3,
            Self::F32 { .. } => WeightFormat::F32,
            Self::Fwht32Q4G64 { .. } => WeightFormat::Fwht32Q4G64,
        }
    }
}

/// Optional reusable scratch buffers supplied to [`encode_linear_typed`] and [`encode_linear`].
#[derive(Default, Clone, Copy)]
pub struct LinearScratch<'a> {
    /// Temporary activation staging buffer (FP16 / BF16 / rotated FP32).
    pub activation: Option<&'a Buffer>,
    /// Per-64-group row sums buffer for `skinny_f16` (`skinny_row_sums_bytes(K)`).
    skinny_row_sums: Option<&'a Buffer>,
    /// Quantized `int8` activation codes for W4A8 (`w4a8_codes_bytes(M, K)`).
    pub w4a8_codes: Option<&'a Buffer>,
    /// Per-64-group `float2(s_x, sum_x)` metadata shared by mutually exclusive
    /// `W4A16_MXU` (`f16_g64`) and `W4A8` (`i8_g64`) paths (`w4a8_scales_bytes(M, K)`).
    mxu_or_w4a8_scales: Option<&'a Buffer>,
}

impl<'a> LinearScratch<'a> {
    /// Construct an empty [`LinearScratch`] with no temporary buffers attached.
    pub const fn new() -> Self {
        Self {
            activation: None,
            skinny_row_sums: None,
            w4a8_codes: None,
            mxu_or_w4a8_scales: None,
        }
    }

    /// Attach an unpopulated temporary activation staging buffer (FP16 / BF16 / rotated FP32).
    pub const fn with_activation(mut self, activation: Option<&'a Buffer>) -> Self {
        self.activation = activation;
        self
    }

    /// Attach a per-64-group skinny FP16 `row_sums` scratch buffer (`skinny_row_sums_bytes(K)`).
    pub const fn with_skinny_row_sums(mut self, skinny_row_sums: Option<&'a Buffer>) -> Self {
        self.skinny_row_sums = skinny_row_sums;
        self
    }

    /// Attach a W4A8 `int8` activation `codes` scratch buffer (`w4a8_codes_bytes(M, K)`).
    pub const fn with_w4a8_codes(mut self, w4a8_codes: Option<&'a Buffer>) -> Self {
        self.w4a8_codes = w4a8_codes;
        self
    }

    /// Attach a per-64-group `float2` metadata scratch buffer (`w4a8_scales_bytes(M, K)`)
    /// shared by mutually exclusive `W4A16_MXU` (`f16_g64`) and `W4A8` (`i8_g64`) paths.
    pub const fn with_mxu_or_w4a8_scales(mut self, scales: Option<&'a Buffer>) -> Self {
        self.mxu_or_w4a8_scales = scales;
        self
    }

    /// Borrow the skinny FP16 `row_sums` scratch buffer (`skinny_row_sums_bytes(K)`).
    pub const fn skinny_row_sums(&self) -> Option<&'a Buffer> {
        self.skinny_row_sums
    }

    /// Borrow the MXU `f16_g64` / W4A8 `i8_g64` `float2` scales scratch buffer (`w4a8_scales_bytes(M, K)`).
    pub const fn mxu_or_w4a8_scales(&self) -> Option<&'a Buffer> {
        self.mxu_or_w4a8_scales
    }
}

/// Validate [`LinearParams`] dimensions without requiring a GPU device.
pub fn validate_linear_params(format: WeightFormat, params: LinearParams) -> Result<(), GpuError> {
    if params.rows == 0 || params.out_features == 0 || params.in_features == 0 {
        return Err(GpuError::Encode(format!(
            "encode_linear({}) requires non-zero dimensions, got ({}, {}, {})",
            format.as_str(),
            params.rows,
            params.out_features,
            params.in_features
        )));
    }
    if u32::try_from(params.rows).is_err()
        || u32::try_from(params.out_features).is_err()
        || u32::try_from(params.in_features).is_err()
    {
        return Err(GpuError::Encode(format!(
            "encode_linear({}) dimensions exceed u32",
            format.as_str()
        )));
    }
    match format {
        WeightFormat::Q4G64
        | WeightFormat::Q5G64
        | WeightFormat::Q6G64
        | WeightFormat::Q8G64
        | WeightFormat::Fwht32Q4G64 => {
            if !params.in_features.is_multiple_of(Q4_GROUP) {
                return Err(GpuError::Encode(format!(
                    "encode_linear({}) requires in_features divisible by {Q4_GROUP}, got {}",
                    format.as_str(),
                    params.in_features
                )));
            }
        }
        WeightFormat::Bf16 | WeightFormat::Fp8E4M3 | WeightFormat::F32 => {}
    }
    Ok(())
}

fn require_f32_output(format: WeightFormat, params: LinearParams) -> Result<(), GpuError> {
    if params.output_format != OutputFormat::F32 {
        return Err(GpuError::Encode(format!(
            "encode_linear({}) does not support {:?} output on this backend",
            format.as_str(),
            params.output_format
        )));
    }
    Ok(())
}

fn activation_view(
    encoder: &Encoder<'_>,
    scratch: LinearScratch<'_>,
    needed_bytes: usize,
) -> Result<Option<Buffer>, GpuError> {
    let Some(buf) = scratch.activation else {
        return Ok(None);
    };
    if buf.len() < needed_bytes {
        return Ok(None);
    }
    Ok(Some(encoder.device().buffer_view(buf, 0, needed_bytes)?))
}

fn skinny_views(
    encoder: &Encoder<'_>,
    scratch: LinearScratch<'_>,
    rows: usize,
    in_features: usize,
) -> Result<Option<(Buffer, Buffer)>, GpuError> {
    let half_bytes = skinny_padded_rows(rows) * in_features * size_of::<u16>();
    let sums_bytes = skinny_row_sums_bytes(in_features);
    if let (Some(act), Some(sums)) = (scratch.activation, scratch.skinny_row_sums()) {
        if act.len() >= half_bytes && sums.len() >= sums_bytes {
            let half_view = encoder.device().buffer_view(act, 0, half_bytes)?;
            let sums_view = encoder.device().buffer_view(sums, 0, sums_bytes)?;
            ensure_disjoint_buffers(
                &half_view,
                "LinearScratch.activation",
                &sums_view,
                "LinearScratch.skinny_row_sums",
            )?;
            return Ok(Some((half_view, sums_view)));
        }
    }
    // Single packed scratch fallback: `[x_half | 16B-aligned row_sums]` inside `scratch.activation`.
    if let Some(act) = scratch.activation {
        let sums_off = half_bytes.div_ceil(16) * 16;
        if let Some(total) = sums_off.checked_add(sums_bytes) {
            if act.len() >= total {
                return Ok(Some((
                    encoder.device().buffer_view(act, 0, half_bytes)?,
                    encoder.device().buffer_view(act, sums_off, sums_bytes)?,
                )));
            }
        }
    }
    Ok(None)
}

fn w4a8_views(
    encoder: &Encoder<'_>,
    scratch: LinearScratch<'_>,
    rows: usize,
    in_features: usize,
) -> Result<Option<(Buffer, Buffer)>, GpuError> {
    let codes_bytes = w4a8_codes_bytes(rows, in_features);
    let scales_bytes = w4a8_scales_bytes(rows, in_features);
    let (Some(codes), Some(scales)) = (scratch.w4a8_codes, scratch.mxu_or_w4a8_scales()) else {
        return Ok(None);
    };
    if codes.len() < codes_bytes || scales.len() < scales_bytes {
        return Ok(None);
    }
    let codes_view = encoder.device().buffer_view(codes, 0, codes_bytes)?;
    let scales_view = encoder.device().buffer_view(scales, 0, scales_bytes)?;
    ensure_disjoint_buffers(
        &codes_view,
        "LinearScratch.w4a8_codes",
        &scales_view,
        "LinearScratch.mxu_or_w4a8_scales",
    )?;
    Ok(Some((codes_view, scales_view)))
}

fn can_run_small_m_sg_tensor(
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

fn reject_incompatible_input(
    format: WeightFormat,
    input_label: &str,
    reason: &str,
) -> Result<LinearBackend, GpuError> {
    Err(GpuError::Encode(format!(
        "encode_linear_typed({}) incompatible input {input_label}: {reason}",
        format.as_str()
    )))
}

/// Encode a dense 2D linear projection `out = input @ weight^T` from a typed
/// [`LinearInput`] view through [`LINEAR_DISPATCH_TABLE`].
///
/// Layout, precision, and zero-padded tail-row invariants come strictly from `input`.
pub fn encode_linear_typed(
    encoder: &Encoder<'_>,
    params: LinearParams,
    input: LinearInput,
    weight: LinearWeight<'_>,
    out: &Buffer,
    scratch: LinearScratch<'_>,
) -> Result<LinearBackend, GpuError> {
    let format = weight.format();
    validate_linear_params(format, params)?;
    if input.rows() != params.rows || input.cols() != params.in_features {
        return Err(GpuError::Encode(format!(
            "encode_linear_typed({}) input shape ({}, {}) != params ({}, {})",
            format.as_str(),
            input.rows(),
            input.cols(),
            params.rows,
            params.in_features
        )));
    }
    if matches!(input, LinearInput::MxuF16G64(_)) {
        return reject_incompatible_input(
            format,
            "MxuF16G64",
            "even/odd nibble-deinterleaved MXU activations cannot feed contiguous LinearWeight",
        );
    }

    let regime = RowRegime::from_rows(params.rows);
    let tier = HardwareTier::from_device(encoder.device());
    let resolved = resolve_linear_entry(format, regime, tier, params.prefer_w4a8);

    let rows = params.rows;
    let out_features = params.out_features;
    let in_features = params.in_features;

    match weight {
        LinearWeight::Q4G64 {
            packed,
            scales,
            biases,
        } => encode_linear_q4_typed(
            encoder,
            resolved.backend,
            params,
            input,
            packed,
            scales,
            biases,
            out,
            scratch,
        ),

        LinearWeight::Q5G64 {
            packed,
            scales,
            biases,
        } => {
            require_f32_output(format, params)?;
            let can_q5_tensor = encoder.supports_q5_tensor_matmul()
                || can_run_small_m_sg_tensor(
                    encoder,
                    tier,
                    rows,
                    Q5_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
                    Q5_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
                    Q5_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
                    Q5_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
                );
            match input {
                LinearInput::RawF16(f16_act) => {
                    if rows <= 1 || !can_q5_tensor {
                        return reject_incompatible_input(
                            format,
                            "RawF16",
                            "Q5G64 RawF16 requires Apple10 TensorOps with rows >= 2",
                        );
                    }
                    encode_q5_matmul_tensor_f16_fast_typed(
                        encoder,
                        out_features,
                        &f16_act,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                    let backend = match resolved.backend {
                        LinearBackend::Q5Skinny
                        | LinearBackend::Q5TensorM64
                        | LinearBackend::Q5Tensor => resolved.backend,
                        _ => LinearBackend::Q5TensorM64,
                    };
                    Ok(backend)
                }
                LinearInput::F32(f32_act) => {
                    let x = f32_act.buf();
                    match resolved.backend {
                        LinearBackend::Q5Row => {
                            encode_q5_matmul_row(
                                encoder,
                                rows,
                                out_features,
                                in_features,
                                [x, packed, scales, biases, out],
                            )?;
                            Ok(LinearBackend::Q5Row)
                        }
                        LinearBackend::Q5Skinny => {
                            if tier == HardwareTier::TensorOps
                                && can_q5_tensor
                                && encoder
                                    .device()
                                    .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                                    .is_some()
                            {
                                let needed_half =
                                    q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
                                if let Some(x_half) =
                                    activation_view(encoder, scratch, needed_half)?
                                {
                                    let f16_act = encode_f32_to_f16_into(
                                        encoder,
                                        x,
                                        &x_half,
                                        rows,
                                        in_features,
                                    )?;
                                    encode_q5_matmul_tensor_f16_fast_typed(
                                        encoder,
                                        out_features,
                                        &f16_act,
                                        packed,
                                        scales,
                                        biases,
                                        out,
                                    )?;
                                    return Ok(LinearBackend::Q5Skinny);
                                }
                            }
                            // SLOW PATH (non-TensorOps tier or FP16 activation scratch omitted): skinny HMMA.
                            if encoder.device().supports_q5_skinny() {
                                encode_q5_matmul_skinny(
                                    encoder,
                                    rows,
                                    out_features,
                                    in_features,
                                    [x, packed, scales, biases, out],
                                )?;
                                Ok(LinearBackend::Q5Skinny)
                            } else {
                                // SLOW PATH (missing q5_matmul_skinny pipeline): fall back to single-row GEMV.
                                encode_q5_matmul_row(
                                    encoder,
                                    rows,
                                    out_features,
                                    in_features,
                                    [x, packed, scales, biases, out],
                                )?;
                                Ok(LinearBackend::Q5Row)
                            }
                        }
                        LinearBackend::Q5TensorM64 | LinearBackend::Q5Tensor => {
                            let needed_half =
                                q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
                            if can_q5_tensor
                                && encoder
                                    .device()
                                    .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                                    .is_some()
                            {
                                if let Some(x_half) =
                                    activation_view(encoder, scratch, needed_half)?
                                {
                                    let f16_act = encode_f32_to_f16_into(
                                        encoder,
                                        x,
                                        &x_half,
                                        rows,
                                        in_features,
                                    )?;
                                    encode_q5_matmul_tensor_f16_fast_typed(
                                        encoder,
                                        out_features,
                                        &f16_act,
                                        packed,
                                        scales,
                                        biases,
                                        out,
                                    )?;
                                    return Ok(resolved.backend);
                                }
                            }
                            // SLOW PATH (no FP16 activation scratch or TensorOps unavailable): fall back to FP32 MMA.
                            encode_q5_matmul_mma(
                                encoder,
                                rows,
                                out_features,
                                in_features,
                                [x, packed, scales, biases, out],
                            )?;
                            Ok(LinearBackend::Q5Mma)
                        }
                        _ => {
                            encode_q5_matmul_mma(
                                encoder,
                                rows,
                                out_features,
                                in_features,
                                [x, packed, scales, biases, out],
                            )?;
                            Ok(LinearBackend::Q5Mma)
                        }
                    }
                }
                LinearInput::RawBf16(_) => {
                    reject_incompatible_input(format, "RawBf16", "Q5G64 requires F32 or RawF16")
                }
                LinearInput::SkinnyF16(_) => reject_incompatible_input(
                    format,
                    "SkinnyF16",
                    "Q5G64 does not consume row_sums",
                ),
                LinearInput::W4A8Int8(_) => reject_incompatible_input(
                    format,
                    "W4A8Int8",
                    "Q5G64 does not consume W4A8 codes",
                ),
                LinearInput::MxuF16G64(_) => unreachable!("rejected above"),
            }
        }

        LinearWeight::Q6G64 {
            packed,
            scales,
            biases,
        } => {
            require_f32_output(format, params)?;
            let can_q6_tensor = encoder.supports_q6_tensor_matmul()
                || can_run_small_m_sg_tensor(
                    encoder,
                    tier,
                    rows,
                    Q6_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
                    Q6_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
                    Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
                    Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
                );
            match input {
                LinearInput::RawF16(f16_act) => {
                    if rows <= 1 || !can_q6_tensor {
                        return reject_incompatible_input(
                            format,
                            "RawF16",
                            "Q6G64 RawF16 requires Apple10 TensorOps with rows >= 2",
                        );
                    }
                    encode_q6_matmul_tensor_f16_fast_typed(
                        encoder,
                        out_features,
                        &f16_act,
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                    let backend = match resolved.backend {
                        LinearBackend::Q6Skinny
                        | LinearBackend::Q6TensorM64
                        | LinearBackend::Q6Tensor => resolved.backend,
                        _ => LinearBackend::Q6TensorM64,
                    };
                    Ok(backend)
                }
                LinearInput::F32(f32_act) => {
                    let x = f32_act.buf();
                    match resolved.backend {
                        LinearBackend::Q6Row => {
                            encode_q6_matmul_row(
                                encoder,
                                rows,
                                out_features,
                                in_features,
                                [x, packed, scales, biases, out],
                            )?;
                            Ok(LinearBackend::Q6Row)
                        }
                        LinearBackend::Q6Skinny => {
                            if tier == HardwareTier::TensorOps
                                && can_q6_tensor
                                && encoder
                                    .device()
                                    .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                                    .is_some()
                            {
                                let needed_half =
                                    q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
                                if let Some(x_half) =
                                    activation_view(encoder, scratch, needed_half)?
                                {
                                    let f16_act = encode_f32_to_f16_into(
                                        encoder,
                                        x,
                                        &x_half,
                                        rows,
                                        in_features,
                                    )?;
                                    encode_q6_matmul_tensor_f16_fast_typed(
                                        encoder,
                                        out_features,
                                        &f16_act,
                                        packed,
                                        scales,
                                        biases,
                                        out,
                                    )?;
                                    return Ok(LinearBackend::Q6Skinny);
                                }
                            }
                            // SLOW PATH (non-TensorOps tier or FP16 activation scratch omitted): skinny HMMA.
                            if encoder.device().supports_q6_skinny() {
                                encode_q6_matmul_skinny(
                                    encoder,
                                    rows,
                                    out_features,
                                    in_features,
                                    [x, packed, scales, biases, out],
                                )?;
                                Ok(LinearBackend::Q6Skinny)
                            } else {
                                // SLOW PATH (missing q6_matmul_skinny pipeline): fall back to single-row GEMV.
                                encode_q6_matmul_row(
                                    encoder,
                                    rows,
                                    out_features,
                                    in_features,
                                    [x, packed, scales, biases, out],
                                )?;
                                Ok(LinearBackend::Q6Row)
                            }
                        }
                        LinearBackend::Q6TensorM64 | LinearBackend::Q6Tensor => {
                            let needed_half =
                                q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
                            if can_q6_tensor
                                && encoder
                                    .device()
                                    .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                                    .is_some()
                            {
                                if let Some(x_half) =
                                    activation_view(encoder, scratch, needed_half)?
                                {
                                    let f16_act = encode_f32_to_f16_into(
                                        encoder,
                                        x,
                                        &x_half,
                                        rows,
                                        in_features,
                                    )?;
                                    encode_q6_matmul_tensor_f16_fast_typed(
                                        encoder,
                                        out_features,
                                        &f16_act,
                                        packed,
                                        scales,
                                        biases,
                                        out,
                                    )?;
                                    return Ok(resolved.backend);
                                }
                            }
                            // SLOW PATH (no FP16 activation scratch or TensorOps unavailable): fall back to FP32 MMA.
                            encode_q6_matmul_mma(
                                encoder,
                                rows,
                                out_features,
                                in_features,
                                [x, packed, scales, biases, out],
                            )?;
                            Ok(LinearBackend::Q6Mma)
                        }
                        _ => {
                            encode_q6_matmul_mma(
                                encoder,
                                rows,
                                out_features,
                                in_features,
                                [x, packed, scales, biases, out],
                            )?;
                            Ok(LinearBackend::Q6Mma)
                        }
                    }
                }
                LinearInput::RawBf16(_) => {
                    reject_incompatible_input(format, "RawBf16", "Q6G64 requires F32 or RawF16")
                }
                LinearInput::SkinnyF16(_) => reject_incompatible_input(
                    format,
                    "SkinnyF16",
                    "Q6G64 does not consume row_sums",
                ),
                LinearInput::W4A8Int8(_) => reject_incompatible_input(
                    format,
                    "W4A8Int8",
                    "Q6G64 default linear path uses F16/F32",
                ),
                LinearInput::MxuF16G64(_) => unreachable!("rejected above"),
            }
        }

        LinearWeight::Q6G64Planar(planar) => {
            encode_linear_q6_planar_typed(encoder, tier, params, input, planar, out, scratch)
        }

        LinearWeight::Q8G64 {
            packed,
            scales,
            biases,
        } => encode_linear_q8_typed(
            encoder,
            tier,
            resolved.backend,
            params,
            input,
            packed,
            scales,
            biases,
            out,
            scratch,
        ),

        LinearWeight::Q8G64Planar(planar) => {
            encode_linear_q8_planar_typed(encoder, tier, params, input, planar, out, scratch)
        }

        LinearWeight::Bf16 { weight: w_bf16 } => {
            require_f32_output(format, params)?;
            encode_linear_bf16_typed(
                encoder,
                resolved.backend,
                params,
                input,
                w_bf16,
                out,
                scratch,
            )
        }

        LinearWeight::Fp8E4M3 {
            weight: w_fp8,
            scales,
            block_rows,
            block_cols,
        } => {
            require_f32_output(format, params)?;
            let LinearInput::F32(f32_act) = input else {
                return reject_incompatible_input(format, "non-F32", "Fp8E4M3 requires F32Act");
            };
            let shape = Fp8Shape::new(rows, in_features, out_features, block_rows, block_cols)
                .map_err(|e| GpuError::Encode(e.to_string()))?;
            encode_fp8_block_matmul(encoder, shape, f32_act.buf(), w_fp8, scales, out, 0)
                .map_err(|e| GpuError::Encode(e.to_string()))?;
            Ok(LinearBackend::Fp8Block)
        }

        LinearWeight::F32 { weight: w_f32 } => {
            require_f32_output(format, params)?;
            let LinearInput::F32(f32_act) = input else {
                return reject_incompatible_input(format, "non-F32", "F32 weight requires F32Act");
            };
            encode_f32_matmul_row(
                encoder,
                rows,
                out_features,
                in_features,
                f32_act.buf(),
                w_f32,
                out,
            )?;
            Ok(LinearBackend::F32Row)
        }

        LinearWeight::Fwht32Q4G64 {
            packed,
            scales,
            biases,
            in_signs,
            out_signs,
        } => encode_linear_fwht32_q4_typed(
            encoder,
            resolved.backend,
            params,
            input,
            packed,
            scales,
            biases,
            in_signs,
            out_signs,
            out,
            scratch,
        ),
    }
}

/// Encode a dense 2D linear projection `out = input @ weight^T` from an `F32`
/// activation buffer through [`LINEAR_DISPATCH_TABLE`], returning the exact
/// [`LinearBackend`] that was dispatched.
///
/// Callers supplying pre-converted activation views (`RawF16Act`, `RawBf16Act`,
/// `SkinnyF16Act`, `MxuF16G64Act`, `W4A8Int8Act`) must call [`encode_linear_typed`].
pub fn encode_linear(
    encoder: &Encoder<'_>,
    params: LinearParams,
    input: &Buffer,
    weight: LinearWeight<'_>,
    out: &Buffer,
    scratch: LinearScratch<'_>,
) -> Result<LinearBackend, GpuError> {
    validate_linear_params(weight.format(), params)?;
    let typed_input =
        LinearInput::F32(F32Act::new(input.clone(), params.rows, params.in_features)?);
    encode_linear_typed(encoder, params, typed_input, weight, out, scratch)
}

fn supports_q8_w8a8(encoder: &Encoder<'_>, tier: HardwareTier, bf16_out: bool) -> bool {
    if tier != HardwareTier::TensorOps {
        return false;
    }
    let dev = encoder.device();
    let (m128, m64) = if bf16_out {
        (
            Q8_MATMUL_TENSOR_W8A8_BF16_KERNEL,
            Q8_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL,
        )
    } else {
        (
            Q8_MATMUL_TENSOR_W8A8_KERNEL,
            Q8_MATMUL_TENSOR_W8A8_M64_KERNEL,
        )
    };
    dev.max_threads_per_threadgroup(m128).is_some()
        && dev.max_threads_per_threadgroup(m64).is_some()
}

fn supports_q8_planar_w8a8(encoder: &Encoder<'_>, tier: HardwareTier, bf16_out: bool) -> bool {
    if tier != HardwareTier::TensorOps {
        return false;
    }
    let dev = encoder.device();
    let (m128, m64) = if bf16_out {
        (
            Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL,
        )
    } else {
        (
            Q8_PLANAR_MATMUL_TENSOR_W8A8_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_W8A8_M64_KERNEL,
        )
    };
    dev.max_threads_per_threadgroup(m128).is_some()
        && dev.max_threads_per_threadgroup(m64).is_some()
}

fn supports_q6_planar_w6a8(encoder: &Encoder<'_>, tier: HardwareTier, bf16_out: bool) -> bool {
    if tier != HardwareTier::TensorOps {
        return false;
    }
    let dev = encoder.device();
    let (m128, m64) = if bf16_out {
        (
            Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_M64_KERNEL,
        )
    } else {
        (
            Q6_PLANAR_MATMUL_TENSOR_W6A8_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_W6A8_M64_KERNEL,
        )
    };
    dev.max_threads_per_threadgroup(m128).is_some()
        && dev.max_threads_per_threadgroup(m64).is_some()
}

fn encode_linear_q6_planar_typed(
    encoder: &Encoder<'_>,
    tier: HardwareTier,
    params: LinearParams,
    input: LinearInput,
    planar: &PlanarQ6Weight,
    out: &Buffer,
    scratch: LinearScratch<'_>,
) -> Result<LinearBackend, GpuError> {
    if tier != HardwareTier::TensorOps {
        return reject_incompatible_input(
            WeightFormat::Q6G64,
            "Q6G64Planar",
            "planar Q6G64 requires Apple10 TensorOps",
        );
    }
    if planar.out_features != params.out_features || planar.in_features != params.in_features {
        return Err(GpuError::Encode(format!(
            "encode_linear_typed(q6g64_planar) weight shape ({}, {}) != params ({}, {})",
            planar.out_features, planar.in_features, params.out_features, params.in_features
        )));
    }
    let rows = params.rows;
    let out_features = params.out_features;
    let in_features = params.in_features;
    let bf16_out = params.output_format == OutputFormat::Bf16;
    let can_planar_w6a8 = supports_q6_planar_w6a8(encoder, tier, bf16_out);
    let backend = if rows <= 32 {
        LinearBackend::Q6PlanarTensorM16
    } else if rows <= 64 {
        LinearBackend::Q6PlanarTensorM64
    } else {
        LinearBackend::Q6PlanarTensor
    };
    let w6a8_backend = if rows <= 64 {
        LinearBackend::Q6PlanarTensorW6A8M64
    } else {
        LinearBackend::Q6PlanarTensorW6A8
    };

    match input {
        LinearInput::W4A8Int8(w4a8_act) => {
            if !can_planar_w6a8 {
                return reject_incompatible_input(
                    WeightFormat::Q6G64,
                    "W4A8Int8",
                    "device does not support Q6G64Planar W6A8 TensorOps",
                );
            }
            encode_q6_planar_matmul_tensor_w6a8_typed(
                encoder,
                &w4a8_act,
                planar,
                out,
                out_features,
                bf16_out,
            )?;
            Ok(w6a8_backend)
        }
        LinearInput::RawBf16(bf16_act) => {
            if params.prefer_w4a8
                && rows > 32
                && can_planar_w6a8
                && encoder
                    .device()
                    .max_threads_per_threadgroup(BF16_TO_I8_G64_KERNEL)
                    .is_some()
            {
                if let Some((codes, x_scales)) = w4a8_views(encoder, scratch, rows, in_features)? {
                    let w4a8_act =
                        encode_bf16_to_i8_g64_typed(encoder, &bf16_act, &codes, &x_scales)?;
                    encode_q6_planar_matmul_tensor_w6a8_typed(
                        encoder,
                        &w4a8_act,
                        planar,
                        out,
                        out_features,
                        bf16_out,
                    )?;
                    return Ok(w6a8_backend);
                }
            }
            encode_q6_planar_matmul_bf16a_typed(
                encoder,
                &bf16_act,
                planar,
                out,
                out_features,
                bf16_out,
            )?;
            Ok(backend)
        }
        LinearInput::RawF16(f16_act) => {
            if params.prefer_w4a8
                && rows > 32
                && can_planar_w6a8
                && encoder
                    .device()
                    .max_threads_per_threadgroup(F16_TO_I8_G64_KERNEL)
                    .is_some()
            {
                if let Some((codes, x_scales)) = w4a8_views(encoder, scratch, rows, in_features)? {
                    let w4a8_act =
                        encode_f16_to_i8_g64_typed(encoder, &f16_act, &codes, &x_scales)?;
                    encode_q6_planar_matmul_tensor_w6a8_typed(
                        encoder,
                        &w4a8_act,
                        planar,
                        out,
                        out_features,
                        bf16_out,
                    )?;
                    return Ok(w6a8_backend);
                }
            }
            encode_q6_planar_matmul_f16a_typed(
                encoder,
                &f16_act,
                planar,
                out,
                out_features,
                bf16_out,
            )?;
            Ok(backend)
        }
        LinearInput::F32(f32_act) => {
            if params.prefer_w4a8
                && rows > 32
                && can_planar_w6a8
                && encoder
                    .device()
                    .max_threads_per_threadgroup(F32_TO_I8_G64_KERNEL)
                    .is_some()
            {
                if let Some((codes, x_scales)) = w4a8_views(encoder, scratch, rows, in_features)? {
                    let w4a8_act =
                        encode_f32_to_i8_g64_typed(encoder, &f32_act, &codes, &x_scales)?;
                    encode_q6_planar_matmul_tensor_w6a8_typed(
                        encoder,
                        &w4a8_act,
                        planar,
                        out,
                        out_features,
                        bf16_out,
                    )?;
                    return Ok(w6a8_backend);
                }
            }
            if encoder
                .device()
                .max_threads_per_threadgroup(F32_TO_BF16_KERNEL)
                .is_some()
            {
                let needed = rows.div_ceil(64) * 64 * in_features * size_of::<u16>();
                let Some(act_buf) = activation_view(encoder, scratch, needed)? else {
                    return reject_incompatible_input(
                        WeightFormat::Q6G64,
                        "F32",
                        "Q6G64Planar F32->BF16 requires w4a8 scratch or LinearScratch.activation (rows.div_ceil(64)*64 * in_features * 2 bytes)",
                    );
                };
                let bf16_act =
                    encode_f32_to_bf16_into(encoder, f32_act.buf(), &act_buf, rows, in_features)?;
                encode_q6_planar_matmul_bf16a_typed(
                    encoder,
                    &bf16_act,
                    planar,
                    out,
                    out_features,
                    bf16_out,
                )?;
            } else {
                let needed = q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
                let Some(act_buf) = activation_view(encoder, scratch, needed)? else {
                    return reject_incompatible_input(
                        WeightFormat::Q6G64,
                        "F32",
                        "Q6G64Planar F32->F16 requires w4a8 scratch or LinearScratch.activation (q4_tensor_padded_rows(rows) * in_features * 2 bytes)",
                    );
                };
                let f16_act =
                    encode_f32_to_f16_into(encoder, f32_act.buf(), &act_buf, rows, in_features)?;
                encode_q6_planar_matmul_f16a_typed(
                    encoder,
                    &f16_act,
                    planar,
                    out,
                    out_features,
                    bf16_out,
                )?;
            }
            Ok(backend)
        }
        LinearInput::SkinnyF16(_) => reject_incompatible_input(
            WeightFormat::Q6G64,
            "SkinnyF16",
            "Q6G64Planar consumes W4A8Int8Act, RawBf16Act, RawF16Act, or F32Act",
        ),
        LinearInput::MxuF16G64(_) => unreachable!("rejected above"),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_q8_typed(
    encoder: &Encoder<'_>,
    tier: HardwareTier,
    resolved_backend: LinearBackend,
    params: LinearParams,
    input: LinearInput,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
    scratch: LinearScratch<'_>,
) -> Result<LinearBackend, GpuError> {
    let format = WeightFormat::Q8G64;
    let rows = params.rows;
    let out_features = params.out_features;
    let in_features = params.in_features;
    let bf16_out = params.output_format == OutputFormat::Bf16;
    let can_w8a8 = supports_q8_w8a8(encoder, tier, bf16_out);
    let w8a8_backend = if rows <= 64 {
        LinearBackend::Q8TensorW8A8M64
    } else {
        LinearBackend::Q8TensorW8A8
    };
    let can_q8_tensor = encoder.supports_q8_tensor_matmul()
        || can_run_small_m_sg_tensor(
            encoder,
            tier,
            rows,
            Q8_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
            Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
            Q8_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
            Q8_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
        );

    match input {
        LinearInput::W4A8Int8(w4a8_act) => {
            if !can_w8a8 {
                return reject_incompatible_input(
                    format,
                    "W4A8Int8",
                    "device does not support Q8G64 W8A8 TensorOps",
                );
            }
            encode_q8_matmul_tensor_w8a8_typed(
                encoder,
                &w4a8_act,
                out_features,
                in_features,
                packed,
                scales,
                biases,
                out,
                bf16_out,
            )?;
            Ok(w8a8_backend)
        }
        LinearInput::RawBf16(bf16_act) => {
            if can_w8a8
                && encoder
                    .device()
                    .max_threads_per_threadgroup(BF16_TO_I8_G64_KERNEL)
                    .is_some()
            {
                if let Some((codes, x_scales)) = w4a8_views(encoder, scratch, rows, in_features)? {
                    let w4a8_act =
                        encode_bf16_to_i8_g64_typed(encoder, &bf16_act, &codes, &x_scales)?;
                    encode_q8_matmul_tensor_w8a8_typed(
                        encoder,
                        &w4a8_act,
                        out_features,
                        in_features,
                        packed,
                        scales,
                        biases,
                        out,
                        bf16_out,
                    )?;
                    return Ok(w8a8_backend);
                }
            }
            reject_incompatible_input(
                format,
                "RawBf16",
                "Q8G64 RawBf16 requires Apple10 W8A8 TensorOps with w4a8 scratch (or Q8G64Planar)",
            )
        }
        LinearInput::RawF16(f16_act) => {
            if params.prefer_w4a8
                && rows > 32
                && can_w8a8
                && encoder
                    .device()
                    .max_threads_per_threadgroup(F16_TO_I8_G64_KERNEL)
                    .is_some()
            {
                if let Some((codes, x_scales)) = w4a8_views(encoder, scratch, rows, in_features)? {
                    let w4a8_act =
                        encode_f16_to_i8_g64_typed(encoder, &f16_act, &codes, &x_scales)?;
                    encode_q8_matmul_tensor_w8a8_typed(
                        encoder,
                        &w4a8_act,
                        out_features,
                        in_features,
                        packed,
                        scales,
                        biases,
                        out,
                        bf16_out,
                    )?;
                    return Ok(w8a8_backend);
                }
            }
            require_f32_output(format, params)?;
            if rows <= 1 || !can_q8_tensor {
                return reject_incompatible_input(
                    format,
                    "RawF16",
                    "Q8G64 RawF16 requires Apple10 TensorOps with rows >= 2",
                );
            }
            encode_q8_matmul_tensor_f16_fast_typed(
                encoder,
                out_features,
                &f16_act,
                packed,
                scales,
                biases,
                out,
            )?;
            let backend = match resolved_backend {
                LinearBackend::Q8Skinny | LinearBackend::Q8TensorM64 | LinearBackend::Q8Tensor => {
                    resolved_backend
                }
                LinearBackend::Q8TensorW8A8M64 => LinearBackend::Q8TensorM64,
                LinearBackend::Q8TensorW8A8 => LinearBackend::Q8Tensor,
                _ => LinearBackend::Q8TensorM64,
            };
            Ok(backend)
        }
        LinearInput::F32(f32_act) => {
            let x = f32_act.buf();
            match resolved_backend {
                LinearBackend::Q8Row => {
                    require_f32_output(format, params)?;
                    encode_q8_matmul_row(
                        encoder,
                        rows,
                        out_features,
                        in_features,
                        [x, packed, scales, biases, out],
                    )?;
                    Ok(LinearBackend::Q8Row)
                }
                LinearBackend::Q8Skinny => {
                    require_f32_output(format, params)?;
                    if tier == HardwareTier::TensorOps
                        && can_q8_tensor
                        && encoder
                            .device()
                            .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                            .is_some()
                    {
                        let needed_half =
                            q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
                        if let Some(x_half) = activation_view(encoder, scratch, needed_half)? {
                            let f16_act =
                                encode_f32_to_f16_into(encoder, x, &x_half, rows, in_features)?;
                            encode_q8_matmul_tensor_f16_fast_typed(
                                encoder,
                                out_features,
                                &f16_act,
                                packed,
                                scales,
                                biases,
                                out,
                            )?;
                            return Ok(LinearBackend::Q8Skinny);
                        }
                    }
                    // SLOW PATH (non-TensorOps tier or FP16 activation scratch omitted): skinny HMMA.
                    if encoder.device().supports_q8_skinny() {
                        encode_q8_matmul_skinny(
                            encoder,
                            rows,
                            out_features,
                            in_features,
                            [x, packed, scales, biases, out],
                        )?;
                        Ok(LinearBackend::Q8Skinny)
                    } else {
                        // SLOW PATH (missing q8_matmul_skinny pipeline): fall back to single-row GEMV.
                        encode_q8_matmul_row(
                            encoder,
                            rows,
                            out_features,
                            in_features,
                            [x, packed, scales, biases, out],
                        )?;
                        Ok(LinearBackend::Q8Row)
                    }
                }
                LinearBackend::Q8TensorW8A8M64 | LinearBackend::Q8TensorW8A8 => {
                    if can_w8a8
                        && encoder
                            .device()
                            .max_threads_per_threadgroup(F32_TO_I8_G64_KERNEL)
                            .is_some()
                    {
                        if let Some((codes, x_scales)) =
                            w4a8_views(encoder, scratch, rows, in_features)?
                        {
                            let w4a8_act =
                                encode_f32_to_i8_g64_typed(encoder, &f32_act, &codes, &x_scales)?;
                            encode_q8_matmul_tensor_w8a8_typed(
                                encoder,
                                &w4a8_act,
                                out_features,
                                in_features,
                                packed,
                                scales,
                                biases,
                                out,
                                bf16_out,
                            )?;
                            return Ok(resolved_backend);
                        }
                    }
                    // SLOW PATH (no W8A8 codes/scales scratch or W8A8 pipeline unavailable): fall back to FP16 TensorOps or FP32 MMA.
                    require_f32_output(format, params)?;
                    let needed_half = q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
                    if can_q8_tensor
                        && encoder
                            .device()
                            .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                            .is_some()
                    {
                        if let Some(x_half) = activation_view(encoder, scratch, needed_half)? {
                            let f16_act =
                                encode_f32_to_f16_into(encoder, x, &x_half, rows, in_features)?;
                            encode_q8_matmul_tensor_f16_fast_typed(
                                encoder,
                                out_features,
                                &f16_act,
                                packed,
                                scales,
                                biases,
                                out,
                            )?;
                            let fp16_back = if rows <= 64 {
                                LinearBackend::Q8TensorM64
                            } else {
                                LinearBackend::Q8Tensor
                            };
                            return Ok(fp16_back);
                        }
                    }
                    // SLOW PATH (no FP16 activation scratch or TensorOps unavailable): fall back to FP32 MMA.
                    encode_q8_matmul_mma(
                        encoder,
                        rows,
                        out_features,
                        in_features,
                        [x, packed, scales, biases, out],
                    )?;
                    Ok(LinearBackend::Q8Mma)
                }
                LinearBackend::Q8TensorM64 | LinearBackend::Q8Tensor => {
                    require_f32_output(format, params)?;
                    let needed_half = q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
                    if can_q8_tensor
                        && encoder
                            .device()
                            .max_threads_per_threadgroup(F32_TO_F16_KERNEL)
                            .is_some()
                    {
                        if let Some(x_half) = activation_view(encoder, scratch, needed_half)? {
                            let f16_act =
                                encode_f32_to_f16_into(encoder, x, &x_half, rows, in_features)?;
                            encode_q8_matmul_tensor_f16_fast_typed(
                                encoder,
                                out_features,
                                &f16_act,
                                packed,
                                scales,
                                biases,
                                out,
                            )?;
                            return Ok(resolved_backend);
                        }
                    }
                    // SLOW PATH (no FP16 activation scratch or TensorOps unavailable): fall back to FP32 MMA.
                    encode_q8_matmul_mma(
                        encoder,
                        rows,
                        out_features,
                        in_features,
                        [x, packed, scales, biases, out],
                    )?;
                    Ok(LinearBackend::Q8Mma)
                }
                _ => {
                    require_f32_output(format, params)?;
                    encode_q8_matmul_mma(
                        encoder,
                        rows,
                        out_features,
                        in_features,
                        [x, packed, scales, biases, out],
                    )?;
                    Ok(LinearBackend::Q8Mma)
                }
            }
        }
        LinearInput::SkinnyF16(_) => reject_incompatible_input(
            format,
            "SkinnyF16",
            "Q8G64 default linear path uses F32, RawF16, RawBf16, or W4A8Int8",
        ),
        LinearInput::MxuF16G64(_) => unreachable!("rejected above"),
    }
}

fn encode_linear_q8_planar_typed(
    encoder: &Encoder<'_>,
    tier: HardwareTier,
    params: LinearParams,
    input: LinearInput,
    planar: &PlanarQ8Weight,
    out: &Buffer,
    scratch: LinearScratch<'_>,
) -> Result<LinearBackend, GpuError> {
    if tier != HardwareTier::TensorOps {
        return reject_incompatible_input(
            WeightFormat::Q8G64,
            "Q8G64Planar",
            "planar Q8G64 requires Apple10 TensorOps",
        );
    }
    if planar.out_features != params.out_features || planar.in_features != params.in_features {
        return Err(GpuError::Encode(format!(
            "encode_linear_typed(q8g64_planar) weight shape ({}, {}) != params ({}, {})",
            planar.out_features, planar.in_features, params.out_features, params.in_features
        )));
    }
    let rows = params.rows;
    let out_features = params.out_features;
    let in_features = params.in_features;
    let bf16_out = params.output_format == OutputFormat::Bf16;
    let can_planar_w8a8 = supports_q8_planar_w8a8(encoder, tier, bf16_out);
    let planar_backend = if rows <= 32 {
        LinearBackend::Q8PlanarTensorM16
    } else if rows <= 64 {
        LinearBackend::Q8PlanarTensorM64
    } else {
        LinearBackend::Q8PlanarTensor
    };
    let w8a8_backend = if rows <= 64 {
        LinearBackend::Q8PlanarTensorW8A8M64
    } else {
        LinearBackend::Q8PlanarTensorW8A8
    };

    match input {
        LinearInput::W4A8Int8(w4a8_act) => {
            if !can_planar_w8a8 {
                return reject_incompatible_input(
                    WeightFormat::Q8G64,
                    "W4A8Int8",
                    "device does not support Q8G64Planar W8A8 TensorOps",
                );
            }
            encode_q8_planar_matmul_tensor_w8a8_typed(
                encoder,
                &w4a8_act,
                planar,
                out,
                out_features,
                bf16_out,
            )?;
            Ok(w8a8_backend)
        }
        LinearInput::RawBf16(bf16_act) => {
            if params.prefer_w4a8
                && rows > 32
                && can_planar_w8a8
                && encoder
                    .device()
                    .max_threads_per_threadgroup(BF16_TO_I8_G64_KERNEL)
                    .is_some()
            {
                if let Some((codes, x_scales)) = w4a8_views(encoder, scratch, rows, in_features)? {
                    let w4a8_act =
                        encode_bf16_to_i8_g64_typed(encoder, &bf16_act, &codes, &x_scales)?;
                    encode_q8_planar_matmul_tensor_w8a8_typed(
                        encoder,
                        &w4a8_act,
                        planar,
                        out,
                        out_features,
                        bf16_out,
                    )?;
                    return Ok(w8a8_backend);
                }
            }
            encode_q8_planar_matmul_bf16a_typed(
                encoder,
                &bf16_act,
                planar,
                out,
                out_features,
                bf16_out,
            )?;
            Ok(planar_backend)
        }
        LinearInput::RawF16(f16_act) => {
            if params.prefer_w4a8
                && rows > 32
                && can_planar_w8a8
                && encoder
                    .device()
                    .max_threads_per_threadgroup(F16_TO_I8_G64_KERNEL)
                    .is_some()
            {
                if let Some((codes, x_scales)) = w4a8_views(encoder, scratch, rows, in_features)? {
                    let w4a8_act =
                        encode_f16_to_i8_g64_typed(encoder, &f16_act, &codes, &x_scales)?;
                    encode_q8_planar_matmul_tensor_w8a8_typed(
                        encoder,
                        &w4a8_act,
                        planar,
                        out,
                        out_features,
                        bf16_out,
                    )?;
                    return Ok(w8a8_backend);
                }
            }
            encode_q8_planar_matmul_f16a_typed(
                encoder,
                &f16_act,
                planar,
                out,
                out_features,
                bf16_out,
            )?;
            Ok(planar_backend)
        }
        LinearInput::F32(f32_act) => {
            if params.prefer_w4a8
                && rows > 32
                && can_planar_w8a8
                && encoder
                    .device()
                    .max_threads_per_threadgroup(F32_TO_I8_G64_KERNEL)
                    .is_some()
            {
                if let Some((codes, x_scales)) = w4a8_views(encoder, scratch, rows, in_features)? {
                    let w4a8_act =
                        encode_f32_to_i8_g64_typed(encoder, &f32_act, &codes, &x_scales)?;
                    encode_q8_planar_matmul_tensor_w8a8_typed(
                        encoder,
                        &w4a8_act,
                        planar,
                        out,
                        out_features,
                        bf16_out,
                    )?;
                    return Ok(w8a8_backend);
                }
            }
            if encoder
                .device()
                .max_threads_per_threadgroup(F32_TO_BF16_KERNEL)
                .is_some()
            {
                let needed = rows.div_ceil(64) * 64 * in_features * size_of::<u16>();
                let Some(act_buf) = activation_view(encoder, scratch, needed)? else {
                    return reject_incompatible_input(
                        WeightFormat::Q8G64,
                        "F32",
                        "Q8G64Planar F32->BF16 requires w4a8 scratch or LinearScratch.activation (rows.div_ceil(64)*64 * in_features * 2 bytes)",
                    );
                };
                let bf16_act =
                    encode_f32_to_bf16_into(encoder, f32_act.buf(), &act_buf, rows, in_features)?;
                encode_q8_planar_matmul_bf16a_typed(
                    encoder,
                    &bf16_act,
                    planar,
                    out,
                    out_features,
                    bf16_out,
                )?;
            } else {
                let needed = q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
                let Some(act_buf) = activation_view(encoder, scratch, needed)? else {
                    return reject_incompatible_input(
                        WeightFormat::Q8G64,
                        "F32",
                        "Q8G64Planar F32->F16 requires w4a8 scratch or LinearScratch.activation (q4_tensor_padded_rows(rows) * in_features * 2 bytes)",
                    );
                };
                let f16_act =
                    encode_f32_to_f16_into(encoder, f32_act.buf(), &act_buf, rows, in_features)?;
                encode_q8_planar_matmul_f16a_typed(
                    encoder,
                    &f16_act,
                    planar,
                    out,
                    out_features,
                    bf16_out,
                )?;
            }
            Ok(planar_backend)
        }
        LinearInput::SkinnyF16(_) => reject_incompatible_input(
            WeightFormat::Q8G64,
            "SkinnyF16",
            "Q8G64Planar consumes W4A8Int8Act, RawBf16Act, RawF16Act, or F32Act",
        ),
        LinearInput::MxuF16G64(_) => unreachable!("rejected above"),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_q4_typed(
    encoder: &Encoder<'_>,
    target: LinearBackend,
    params: LinearParams,
    input: LinearInput,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
    scratch: LinearScratch<'_>,
) -> Result<LinearBackend, GpuError> {
    let rows = params.rows;
    let out_features = params.out_features;
    let in_features = params.in_features;

    match input {
        LinearInput::SkinnyF16(skinny_act) => {
            require_f32_output(WeightFormat::Q4G64, params)?;
            if !encoder.device().supports_skinny_qmm() || in_features < Q4_ROW_WIDTH || rows < 2 {
                return reject_incompatible_input(
                    WeightFormat::Q4G64,
                    "SkinnyF16",
                    "skinny_f16 requires rows in 2..=16, in_features >= Q4_ROW_WIDTH, and skinny_qmm support",
                );
            }
            encode_q4_matmul_skinny_f16(
                encoder,
                rows,
                out_features,
                in_features,
                skinny_act.half(),
                skinny_act.row_sums(),
                packed,
                scales,
                biases,
                out,
            )?;
            Ok(LinearBackend::Q4SkinnyF16)
        }
        LinearInput::W4A8Int8(w4a8_act) => {
            if !encoder.supports_w4a8_tensor_matmul() {
                return reject_incompatible_input(
                    WeightFormat::Q4G64,
                    "W4A8Int8",
                    "device does not support W4A8 TensorOps",
                );
            }
            let shape = TensorMatmulShape::new(rows, out_features, in_features)?;
            match params.output_format {
                OutputFormat::F32 => encode_q4_matmul_tensor_w4a8_i8(
                    encoder,
                    shape,
                    w4a8_act.codes(),
                    w4a8_act.scales(),
                    packed,
                    scales,
                    biases,
                    out,
                )?,
                OutputFormat::Bf16 => encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                    encoder,
                    shape,
                    w4a8_act.codes(),
                    w4a8_act.scales(),
                    packed,
                    scales,
                    biases,
                    out,
                )?,
            }
            let backend = if rows <= 64 {
                LinearBackend::Q4TensorW4A8M64
            } else {
                LinearBackend::Q4TensorW4A8
            };
            Ok(backend)
        }
        LinearInput::RawF16(f16_act) => {
            let tier = HardwareTier::from_device(encoder.device());
            let can_q4_tensor = encoder.supports_tensor_matmul()
                || can_run_small_m_sg_tensor(
                    encoder,
                    tier,
                    rows,
                    Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL,
                    Q4_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
                    Q4_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
                    Q4_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
                );
            if can_q4_tensor && rows >= 2 {
                match params.output_format {
                    OutputFormat::F32 => {
                        encode_q4_matmul_tensor_f16_fast_typed(
                            encoder,
                            out_features,
                            &f16_act,
                            packed,
                            scales,
                            biases,
                            out,
                        )?;
                    }
                    OutputFormat::Bf16 => {
                        if !encoder.supports_tensor_matmul() {
                            return reject_incompatible_input(
                                WeightFormat::Q4G64,
                                "RawF16",
                                "Q4G64 Bf16 output requires cooperative q4_matmul_tensor_bf16*",
                            );
                        }
                        let x_half =
                            f16_act.require_zero_padded_rows(q4_tensor_padded_rows(rows))?;
                        let shape = TensorMatmulShape::new(rows, out_features, in_features)?;
                        encode_q4_matmul_tensor_f16_bf16_out(
                            encoder, shape, x_half, packed, scales, biases, out,
                        )?;
                    }
                }
                let backend = if rows <= 32 {
                    LinearBackend::Q4TensorF16M32
                } else if rows <= 64 {
                    LinearBackend::Q4TensorF16M64
                } else {
                    LinearBackend::Q4TensorF16
                };
                return Ok(backend);
            }
            if encoder.supports_half_mma()
                && out_features.is_multiple_of(Q4_HALF_MMA_OUT_PER_GROUP)
                && rows > 64
            {
                let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
                match params.output_format {
                    OutputFormat::F32 => super::encode_q4_matmul_mma_half_wide_f16(
                        encoder,
                        shape,
                        f16_act.buf(),
                        packed,
                        scales,
                        biases,
                        out,
                    )?,
                    OutputFormat::Bf16 => encode_q4_matmul_mma_half_wide_f16_bf16_out(
                        encoder,
                        shape,
                        f16_act.buf(),
                        packed,
                        scales,
                        biases,
                        out,
                    )?,
                }
                return Ok(LinearBackend::Q4HalfMmaWide);
            }
            reject_incompatible_input(
                WeightFormat::Q4G64,
                "RawF16",
                "no RawF16-compatible Q4G64 backend on this tier/shape",
            )
        }
        LinearInput::RawBf16(_) => reject_incompatible_input(
            WeightFormat::Q4G64,
            "RawBf16",
            "Q4G64 cannot consume RawBf16Act",
        ),
        LinearInput::MxuF16G64(_) => unreachable!("rejected above"),
        LinearInput::F32(f32_act) => encode_linear_q4_from_f32(
            encoder,
            target,
            params,
            f32_act.buf(),
            packed,
            scales,
            biases,
            out,
            scratch,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_q4_from_f32(
    encoder: &Encoder<'_>,
    target: LinearBackend,
    params: LinearParams,
    input: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    out: &Buffer,
    scratch: LinearScratch<'_>,
) -> Result<LinearBackend, GpuError> {
    let rows = params.rows;
    let out_features = params.out_features;
    let in_features = params.in_features;

    match target {
        LinearBackend::Q4Row | LinearBackend::Q4Scalar => {
            require_f32_output(WeightFormat::Q4G64, params)?;
            if encoder.supports_row_matmul() && in_features >= Q4_ROW_WIDTH {
                encode_q4_matmul_rows(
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
                Ok(LinearBackend::Q4Row)
            } else {
                // SLOW PATH (narrow K < Q4_ROW_WIDTH or row kernel unavailable): scalar Q4 fallback.
                encode_q4_matmul_scalar(
                    encoder,
                    rows,
                    out_features,
                    in_features,
                    [input, packed, scales, biases, out],
                )?;
                Ok(LinearBackend::Q4Scalar)
            }
        }
        LinearBackend::Q4SkinnyF16 => {
            // Cold-DRAM Apple10 M5 Max head-to-head (`>= 256 MiB` ring): `Q4SkinnyF16` (`S = 8`)
            // beats `f32_to_f16` + `q4_matmul_sg_tensor_sk4_r8` on ultra-wide cold `F32` inputs
            // (`248,320 x 5,120`: `509.6 vs 488.9 GB/s`; `34,816 x 5,120`: `479.5 vs 474.7 GB/s`)
            // while requiring only `8`-row scratch and preserving bit-exact `SkinnyF16Act` parity.
            // Pre-staged `RawF16Act` inputs (`rows in 2..=8`) route directly to `sg_tensor_sk{4,8}_r8`
            // in `encode_linear_q4_typed` above (`398-521 GB/s`, `1.19x-3.08x` vs `m32`).
            require_f32_output(WeightFormat::Q4G64, params)?;
            if encoder.device().supports_skinny_qmm() && in_features >= Q4_ROW_WIDTH {
                if let Some((x_half, row_sums)) = skinny_views(encoder, scratch, rows, in_features)?
                {
                    let skinny_act = encode_skinny_f32_to_f16_rowsums_into(
                        encoder,
                        rows,
                        in_features,
                        input,
                        &x_half,
                        &row_sums,
                    )?;
                    encode_q4_matmul_skinny_f16(
                        encoder,
                        rows,
                        out_features,
                        in_features,
                        skinny_act.half(),
                        skinny_act.row_sums(),
                        packed,
                        scales,
                        biases,
                        out,
                    )?;
                    return Ok(LinearBackend::Q4SkinnyF16);
                }
            }
            // SLOW PATH (no skinny_f16 scratch or narrow K): fall back to per-row GEMV.
            if encoder.supports_row_matmul() && in_features >= Q4_ROW_WIDTH {
                encode_q4_matmul_rows(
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
                Ok(LinearBackend::Q4Row)
            } else {
                encode_q4_matmul_scalar(
                    encoder,
                    rows,
                    out_features,
                    in_features,
                    [input, packed, scales, biases, out],
                )?;
                Ok(LinearBackend::Q4Scalar)
            }
        }
        LinearBackend::Q4TensorW4A8M64 | LinearBackend::Q4TensorW4A8 => {
            if encoder.supports_w4a8_tensor_matmul() {
                if let Some((codes, x_scales)) = w4a8_views(encoder, scratch, rows, in_features)? {
                    let shape = TensorMatmulShape::new(rows, out_features, in_features)?;
                    match params.output_format {
                        OutputFormat::F32 => encode_q4_matmul_tensor_w4a8(
                            encoder, shape, input, &codes, &x_scales, packed, scales, biases, out,
                        )?,
                        OutputFormat::Bf16 => encode_q4_matmul_tensor_w4a8_bf16_out(
                            encoder, shape, input, &codes, &x_scales, packed, scales, biases, out,
                        )?,
                    }
                    return Ok(target);
                }
            }
            // SLOW PATH (W4A8 scratch omitted): fall back to FP16 TensorOps.
            let fp16_target = if rows <= 32 {
                LinearBackend::Q4TensorF16M32
            } else if rows <= 64 {
                LinearBackend::Q4TensorF16M64
            } else {
                LinearBackend::Q4TensorF16
            };
            encode_linear_q4_from_f32(
                encoder,
                fp16_target,
                params,
                input,
                packed,
                scales,
                biases,
                out,
                scratch,
            )
        }
        LinearBackend::Q4TensorF16M32
        | LinearBackend::Q4TensorF16M64
        | LinearBackend::Q4TensorF16 => {
            let needed_half = q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
            if encoder.supports_tensor_matmul() {
                if let Some(x_half) = activation_view(encoder, scratch, needed_half)? {
                    let f16_act =
                        encode_f32_to_f16_into(encoder, input, &x_half, rows, in_features)?;
                    match params.output_format {
                        OutputFormat::F32 => {
                            encode_q4_matmul_tensor_f16_fast_typed(
                                encoder,
                                out_features,
                                &f16_act,
                                packed,
                                scales,
                                biases,
                                out,
                            )?;
                        }
                        OutputFormat::Bf16 => {
                            let shape = TensorMatmulShape::new(rows, out_features, in_features)?;
                            let padded =
                                f16_act.require_zero_padded_rows(q4_tensor_padded_rows(rows))?;
                            encode_q4_matmul_tensor_f16_bf16_out(
                                encoder, shape, padded, packed, scales, biases, out,
                            )?;
                        }
                    }
                    return Ok(target);
                }
            }
            // SLOW PATH (FP16 activation scratch omitted): fall back to FP32 MMA.
            require_f32_output(WeightFormat::Q4G64, params)?;
            let shape = MmaMatmulShape::new(rows, out_features, in_features)?;
            encode_q4_matmul_mma(encoder, shape, input, packed, scales, biases, out)?;
            Ok(LinearBackend::Q4Mma)
        }
        LinearBackend::Q4HalfMmaWide => {
            let needed_half = rows * in_features * size_of::<u16>();
            if encoder.supports_half_mma() && out_features.is_multiple_of(Q4_HALF_MMA_OUT_PER_GROUP)
            {
                if let Some(x_half) = activation_view(encoder, scratch, needed_half)? {
                    let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
                    match params.output_format {
                        OutputFormat::F32 => encode_q4_matmul_mma_half_wide(
                            encoder, shape, input, &x_half, packed, scales, biases, out,
                        )?,
                        OutputFormat::Bf16 => {
                            encode_mma_f32_to_f16(encoder, rows, in_features, input, &x_half)?;
                            encode_q4_matmul_mma_half_wide_f16_bf16_out(
                                encoder, shape, &x_half, packed, scales, biases, out,
                            )?;
                        }
                    }
                    return Ok(LinearBackend::Q4HalfMmaWide);
                }
            }
            // SLOW PATH (unaligned out_features or no FP16 scratch): fall back to non-wide HalfMma/Mma.
            require_f32_output(WeightFormat::Q4G64, params)?;
            if encoder.supports_half_mma() {
                let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
                encode_q4_matmul_mma_half(encoder, shape, input, packed, scales, biases, out)?;
                Ok(LinearBackend::Q4HalfMma)
            } else {
                let shape = MmaMatmulShape::new(rows, out_features, in_features)?;
                encode_q4_matmul_mma(encoder, shape, input, packed, scales, biases, out)?;
                Ok(LinearBackend::Q4Mma)
            }
        }
        LinearBackend::Q4HalfMma => {
            require_f32_output(WeightFormat::Q4G64, params)?;
            if encoder.supports_half_mma() {
                let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
                encode_q4_matmul_mma_half(encoder, shape, input, packed, scales, biases, out)?;
                Ok(LinearBackend::Q4HalfMma)
            } else {
                // SLOW PATH (HalfMma unavailable): fall back to baseline FP32 MMA.
                let shape = MmaMatmulShape::new(rows, out_features, in_features)?;
                encode_q4_matmul_mma(encoder, shape, input, packed, scales, biases, out)?;
                Ok(LinearBackend::Q4Mma)
            }
        }
        _ => {
            require_f32_output(WeightFormat::Q4G64, params)?;
            let shape = MmaMatmulShape::new(rows, out_features, in_features)?;
            encode_q4_matmul_mma(encoder, shape, input, packed, scales, biases, out)?;
            Ok(LinearBackend::Q4Mma)
        }
    }
}

fn encode_linear_bf16_typed(
    encoder: &Encoder<'_>,
    target: LinearBackend,
    params: LinearParams,
    input: LinearInput,
    weight: &Buffer,
    out: &Buffer,
    scratch: LinearScratch<'_>,
) -> Result<LinearBackend, GpuError> {
    let rows = params.rows;
    let out_features = params.out_features;
    let in_features = params.in_features;

    match input {
        LinearInput::RawBf16(bf16_act) => {
            if rows <= 1
                || !encoder.supports_bf16_tensor_matmul()
                || !in_features.is_multiple_of(16)
            {
                return reject_incompatible_input(
                    WeightFormat::Bf16,
                    "RawBf16",
                    "Bf16Tensor requires Apple10 TensorOps, rows >= 2, and 16-aligned in_features",
                );
            }
            let padded_rows = rows.div_ceil(64) * 64;
            let x_bf16 = bf16_act.require_zero_padded_rows(padded_rows)?;
            encode_bf16_matmul_tensor_strided(
                encoder,
                rows,
                out_features,
                in_features,
                x_bf16,
                weight,
                out,
                0,
                out_features,
            )?;
            Ok(LinearBackend::Bf16Tensor)
        }
        LinearInput::RawF16(_) => reject_incompatible_input(
            WeightFormat::Bf16,
            "RawF16",
            "LinearWeight::Bf16 (bf16_matmul_tensor) requires bfloat RawBf16Act or F32Act, never half RawF16Act",
        ),
        LinearInput::SkinnyF16(_) => {
            reject_incompatible_input(WeightFormat::Bf16, "SkinnyF16", "Bf16 requires RawBf16Act or F32Act")
        }
        LinearInput::W4A8Int8(_) => {
            reject_incompatible_input(WeightFormat::Bf16, "W4A8Int8", "Bf16 requires RawBf16Act or F32Act")
        }
        LinearInput::MxuF16G64(_) => unreachable!("rejected above"),
        LinearInput::F32(f32_act) => {
            let x = f32_act.buf();
            if rows <= 32
                && out_features <= 32
                && in_features >= 1024
                && in_features.is_multiple_of(4)
                && encoder.supports_bf16_splitk()
                && x.span_offset().is_multiple_of(16)
                && (x.gpu_address() as usize).is_multiple_of(16)
                && weight.span_offset().is_multiple_of(8)
                && (weight.gpu_address() as usize).is_multiple_of(8)
            {
                let partials_bytes =
                    bf16_matmul_splitk_partials_bytes(rows, out_features, in_features);
                if let Some(partials_buf) = activation_view(encoder, scratch, partials_bytes)? {
                    encode_bf16_matmul_splitk(
                        encoder,
                        rows,
                        out_features,
                        in_features,
                        x,
                        weight,
                        &partials_buf,
                        out,
                        out_features,
                    )?;
                    return Ok(LinearBackend::Bf16Row);
                }
            }
            match target {
                LinearBackend::Bf16Tensor => {
                    let padded_rows = rows.div_ceil(64) * 64;
                    let needed_bf16 = padded_rows * in_features * size_of::<u16>();
                    if encoder.supports_bf16_tensor_matmul() && in_features.is_multiple_of(16) {
                        if let Some(x_bf16_buf) = activation_view(encoder, scratch, needed_bf16)? {
                            let bf16_act = encode_f32_to_bf16_into(
                                encoder,
                                x,
                                &x_bf16_buf,
                                rows,
                                in_features,
                            )?;
                            let x_bf16 = bf16_act.require_zero_padded_rows(padded_rows)?;
                            encode_bf16_matmul_tensor_strided(
                                encoder,
                                rows,
                                out_features,
                                in_features,
                                x_bf16,
                                weight,
                                out,
                                0,
                                out_features,
                            )?;
                            return Ok(LinearBackend::Bf16Tensor);
                        }
                    }
                    // SLOW PATH (BF16 staging scratch omitted or unaligned K): fall back to BF16 MMA / Row.
                    if encoder.supports_bf16_mma() {
                        let shape = Bf16TileShape::new(rows, in_features, out_features)
                            .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_bf16_matmul_mma(encoder, shape, x, weight, out)
                            .map_err(|e| GpuError::Encode(e.to_string()))?;
                        return Ok(LinearBackend::Bf16Mma);
                    }
                    let shape = Bf16Shape::new(rows, in_features, out_features)
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    encode_bf16_matmul(encoder, shape, x, weight, out, 0)
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    Ok(LinearBackend::Bf16Row)
                }
                LinearBackend::Bf16Mma => {
                    if encoder.supports_bf16_mma() {
                        let shape = Bf16TileShape::new(rows, in_features, out_features)
                            .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_bf16_matmul_mma(encoder, shape, x, weight, out)
                            .map_err(|e| GpuError::Encode(e.to_string()))?;
                        return Ok(LinearBackend::Bf16Mma);
                    }
                    // SLOW PATH (BF16 MMA unavailable): fall back to per-row BF16 GEMV.
                    let shape = Bf16Shape::new(rows, in_features, out_features)
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    encode_bf16_matmul(encoder, shape, x, weight, out, 0)
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    Ok(LinearBackend::Bf16Row)
                }
                LinearBackend::Bf16BfloatMma => {
                    let shape = Bf16Shape::new(rows, in_features, out_features)
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    encode_bf16_matmul(encoder, shape, x, weight, out, 0)
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    let uses_bfloat_mma = rows >= 4
                        && out_features >= 32
                        && in_features.is_multiple_of(32)
                        && encoder.device().supports_bf16_bfloat_mma();
                    if uses_bfloat_mma {
                        Ok(LinearBackend::Bf16BfloatMma)
                    } else {
                        Ok(LinearBackend::Bf16Row)
                    }
                }
                _ => {
                    let shape = Bf16Shape::new(rows, in_features, out_features)
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    encode_bf16_matmul(encoder, shape, x, weight, out, 0)
                        .map_err(|e| GpuError::Encode(e.to_string()))?;
                    Ok(LinearBackend::Bf16Row)
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_fwht32_q4_typed(
    encoder: &Encoder<'_>,
    target: LinearBackend,
    params: LinearParams,
    input: LinearInput,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    in_signs: &Buffer,
    out_signs: Option<&Buffer>,
    out: &Buffer,
    scratch: LinearScratch<'_>,
) -> Result<LinearBackend, GpuError> {
    let rows = params.rows;
    let out_features = params.out_features;
    let in_features = params.in_features;

    let finish_out = |encoder: &Encoder<'_>| -> Result<(), GpuError> {
        if let Some(signs) = out_signs {
            require_f32_output(WeightFormat::Fwht32Q4G64, params)?;
            encode_fwht32_out_f32(encoder, rows, out_features, out, signs, out)?;
        }
        Ok(())
    };

    match input {
        LinearInput::SkinnyF16(skinny_act) => {
            require_f32_output(WeightFormat::Fwht32Q4G64, params)?;
            if !encoder.device().supports_skinny_qmm() || in_features < Q4_ROW_WIDTH || rows < 2 {
                return reject_incompatible_input(
                    WeightFormat::Fwht32Q4G64,
                    "SkinnyF16",
                    "fwht32 skinny_f16 requires rows in 2..=16, in_features >= Q4_ROW_WIDTH, and skinny_qmm support",
                );
            }
            encode_q4_matmul_skinny_f16(
                encoder,
                rows,
                out_features,
                in_features,
                skinny_act.half(),
                skinny_act.row_sums(),
                packed,
                scales,
                biases,
                out,
            )?;
            finish_out(encoder)?;
            Ok(LinearBackend::Fwht32Q4SkinnyF16)
        }
        LinearInput::W4A8Int8(w4a8_act) => {
            if !encoder.supports_w4a8_tensor_matmul() {
                return reject_incompatible_input(
                    WeightFormat::Fwht32Q4G64,
                    "W4A8Int8",
                    "device does not support W4A8 TensorOps",
                );
            }
            let shape = TensorMatmulShape::new(rows, out_features, in_features)?;
            match params.output_format {
                OutputFormat::F32 => encode_q4_matmul_tensor_w4a8_i8(
                    encoder,
                    shape,
                    w4a8_act.codes(),
                    w4a8_act.scales(),
                    packed,
                    scales,
                    biases,
                    out,
                )?,
                OutputFormat::Bf16 => encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                    encoder,
                    shape,
                    w4a8_act.codes(),
                    w4a8_act.scales(),
                    packed,
                    scales,
                    biases,
                    out,
                )?,
            }
            finish_out(encoder)?;
            let backend = if rows <= 64 {
                LinearBackend::Fwht32Q4TensorW4A8M64
            } else {
                LinearBackend::Fwht32Q4TensorW4A8
            };
            Ok(backend)
        }
        LinearInput::RawF16(f16_act) => {
            if encoder.supports_tensor_matmul() && rows >= 2 {
                let x_half = f16_act.require_zero_padded_rows(q4_tensor_padded_rows(rows))?;
                let shape = TensorMatmulShape::new(rows, out_features, in_features)?;
                match params.output_format {
                    OutputFormat::F32 => {
                        encode_q4_matmul_tensor_f16(
                            encoder, shape, x_half, packed, scales, biases, out,
                        )?;
                    }
                    OutputFormat::Bf16 => {
                        encode_q4_matmul_tensor_f16_bf16_out(
                            encoder, shape, x_half, packed, scales, biases, out,
                        )?;
                    }
                }
                finish_out(encoder)?;
                let backend = if rows <= 32 {
                    LinearBackend::Fwht32Q4TensorF16M32
                } else if rows <= 64 {
                    LinearBackend::Fwht32Q4TensorF16M64
                } else {
                    LinearBackend::Fwht32Q4TensorF16
                };
                return Ok(backend);
            }
            if encoder.supports_half_mma()
                && out_features.is_multiple_of(Q4_HALF_MMA_OUT_PER_GROUP)
                && rows > 64
            {
                let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
                match params.output_format {
                    OutputFormat::F32 => super::encode_q4_matmul_mma_half_wide_f16(
                        encoder,
                        shape,
                        f16_act.buf(),
                        packed,
                        scales,
                        biases,
                        out,
                    )?,
                    OutputFormat::Bf16 => super::encode_q4_matmul_mma_half_wide_f16_bf16_out(
                        encoder,
                        shape,
                        f16_act.buf(),
                        packed,
                        scales,
                        biases,
                        out,
                    )?,
                }
                finish_out(encoder)?;
                return Ok(LinearBackend::Fwht32Q4HalfMmaWide);
            }
            reject_incompatible_input(
                WeightFormat::Fwht32Q4G64,
                "RawF16",
                "no RawF16-compatible Fwht32Q4G64 backend on this tier/shape",
            )
        }
        LinearInput::RawBf16(_) => reject_incompatible_input(
            WeightFormat::Fwht32Q4G64,
            "RawBf16",
            "Fwht32Q4G64 cannot consume RawBf16Act",
        ),
        LinearInput::MxuF16G64(_) => unreachable!("rejected above"),
        LinearInput::F32(f32_act) => encode_linear_fwht32_q4(
            encoder,
            target,
            params,
            f32_act.buf(),
            packed,
            scales,
            biases,
            in_signs,
            out_signs,
            out,
            scratch,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_fwht32_q4(
    encoder: &Encoder<'_>,
    target: LinearBackend,
    params: LinearParams,
    input: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    biases: &Buffer,
    in_signs: &Buffer,
    out_signs: Option<&Buffer>,
    out: &Buffer,
    scratch: LinearScratch<'_>,
) -> Result<LinearBackend, GpuError> {
    let rows = params.rows;
    let out_features = params.out_features;
    let in_features = params.in_features;

    let finish_out = |encoder: &Encoder<'_>| -> Result<(), GpuError> {
        if let Some(signs) = out_signs {
            require_f32_output(WeightFormat::Fwht32Q4G64, params)?;
            encode_fwht32_out_f32(encoder, rows, out_features, out, signs, out)?;
        }
        Ok(())
    };

    match target {
        LinearBackend::Fwht32Q4TensorW4A8M64 | LinearBackend::Fwht32Q4TensorW4A8 => {
            if encoder.supports_w4a8_tensor_matmul() {
                if let Some((codes, x_scales)) = w4a8_views(encoder, scratch, rows, in_features)? {
                    let shape = TensorMatmulShape::new(rows, out_features, in_features)?;
                    encode_fwht32_in_to_i8_g64(
                        encoder,
                        rows,
                        in_features,
                        input,
                        in_signs,
                        &codes,
                        &x_scales,
                    )?;
                    match params.output_format {
                        OutputFormat::F32 => encode_q4_matmul_tensor_w4a8_i8(
                            encoder, shape, &codes, &x_scales, packed, scales, biases, out,
                        )?,
                        OutputFormat::Bf16 => encode_q4_matmul_tensor_w4a8_i8_bf16_out(
                            encoder, shape, &codes, &x_scales, packed, scales, biases, out,
                        )?,
                    }
                    finish_out(encoder)?;
                    return Ok(target);
                }
            }
            // SLOW PATH (W4A8 scratch omitted): fall back to FP16 rotated TensorOps.
            let fp16_target = if rows <= 32 {
                LinearBackend::Fwht32Q4TensorF16M32
            } else if rows <= 64 {
                LinearBackend::Fwht32Q4TensorF16M64
            } else {
                LinearBackend::Fwht32Q4TensorF16
            };
            encode_linear_fwht32_q4(
                encoder,
                fp16_target,
                params,
                input,
                packed,
                scales,
                biases,
                in_signs,
                out_signs,
                out,
                scratch,
            )
        }
        LinearBackend::Fwht32Q4TensorF16M32
        | LinearBackend::Fwht32Q4TensorF16M64
        | LinearBackend::Fwht32Q4TensorF16 => {
            let needed_half = q4_tensor_padded_rows(rows) * in_features * size_of::<u16>();
            if encoder.supports_tensor_matmul() {
                if let Some(x_half) = activation_view(encoder, scratch, needed_half)? {
                    let shape = TensorMatmulShape::new(rows, out_features, in_features)?;
                    encode_fwht32_in_to_tensor_f16(
                        encoder,
                        rows,
                        in_features,
                        input,
                        in_signs,
                        &x_half,
                    )?;
                    match params.output_format {
                        OutputFormat::F32 => encode_q4_matmul_tensor_f16(
                            encoder, shape, &x_half, packed, scales, biases, out,
                        )?,
                        OutputFormat::Bf16 => encode_q4_matmul_tensor_f16_bf16_out(
                            encoder, shape, &x_half, packed, scales, biases, out,
                        )?,
                    }
                    finish_out(encoder)?;
                    return Ok(target);
                }
            }
            // SLOW PATH (TensorOps unavailable or insufficient FP16 scratch): rotate to FP32 + MMA.
            require_f32_output(WeightFormat::Fwht32Q4G64, params)?;
            let needed_f32 = rows * in_features * size_of::<f32>();
            let x_rot = activation_view(encoder, scratch, needed_f32)?.ok_or_else(|| {
                GpuError::Encode(format!(
                    "encode_linear(fwht32_q4g64) requires activation scratch of at least {needed_f32} bytes"
                ))
            })?;
            encode_fwht32_in_f32(encoder, rows, in_features, input, in_signs, &x_rot)?;
            let shape = MmaMatmulShape::new(rows, out_features, in_features)?;
            encode_q4_matmul_mma(encoder, shape, &x_rot, packed, scales, biases, out)?;
            finish_out(encoder)?;
            Ok(LinearBackend::Fwht32Q4Mma)
        }
        LinearBackend::Fwht32Q4SkinnyF16 => {
            require_f32_output(WeightFormat::Fwht32Q4G64, params)?;
            if encoder.device().supports_skinny_qmm() && in_features >= Q4_ROW_WIDTH {
                if let Some((x_half, row_sums)) = skinny_views(encoder, scratch, rows, in_features)?
                {
                    encode_fwht32_in_to_f16_rowsums(
                        encoder,
                        rows,
                        in_features,
                        input,
                        in_signs,
                        &x_half,
                        &row_sums,
                    )?;
                    encode_q4_matmul_skinny_f16(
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
                    finish_out(encoder)?;
                    return Ok(LinearBackend::Fwht32Q4SkinnyF16);
                }
            }
            encode_linear_fwht32_q4(
                encoder,
                LinearBackend::Fwht32Q4Row,
                params,
                input,
                packed,
                scales,
                biases,
                in_signs,
                out_signs,
                out,
                scratch,
            )
        }
        LinearBackend::Fwht32Q4HalfMmaWide => {
            let needed_half = rows * in_features * size_of::<u16>();
            if encoder.supports_half_mma() && out_features.is_multiple_of(Q4_HALF_MMA_OUT_PER_GROUP)
            {
                if let Some(x_half) = activation_view(encoder, scratch, needed_half)? {
                    encode_fwht32_in_to_f16(
                        encoder,
                        rows,
                        in_features,
                        rows,
                        input,
                        in_signs,
                        &x_half,
                    )?;
                    let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
                    match params.output_format {
                        OutputFormat::F32 => super::encode_q4_matmul_mma_half_wide_f16(
                            encoder, shape, &x_half, packed, scales, biases, out,
                        )?,
                        OutputFormat::Bf16 => super::encode_q4_matmul_mma_half_wide_f16_bf16_out(
                            encoder, shape, &x_half, packed, scales, biases, out,
                        )?,
                    }
                    finish_out(encoder)?;
                    return Ok(LinearBackend::Fwht32Q4HalfMmaWide);
                }
            }
            encode_linear_fwht32_q4(
                encoder,
                LinearBackend::Fwht32Q4HalfMma,
                params,
                input,
                packed,
                scales,
                biases,
                in_signs,
                out_signs,
                out,
                scratch,
            )
        }
        LinearBackend::Fwht32Q4HalfMma => {
            // SLOW PATH (TensorOps unavailable or insufficient FP16 scratch): rotate to FP32 + MMA.
            require_f32_output(WeightFormat::Fwht32Q4G64, params)?;
            let needed_f32 = rows * in_features * size_of::<f32>();
            let x_rot = activation_view(encoder, scratch, needed_f32)?.ok_or_else(|| {
                GpuError::Encode(format!(
                    "encode_linear(fwht32_q4g64) requires activation scratch of at least {needed_f32} bytes"
                ))
            })?;
            encode_fwht32_in_f32(encoder, rows, in_features, input, in_signs, &x_rot)?;
            if encoder.supports_half_mma() {
                let shape = HalfMmaMatmulShape::new(rows, out_features, in_features)?;
                encode_q4_matmul_mma_half(encoder, shape, &x_rot, packed, scales, biases, out)?;
                finish_out(encoder)?;
                Ok(LinearBackend::Fwht32Q4HalfMma)
            } else {
                let shape = MmaMatmulShape::new(rows, out_features, in_features)?;
                encode_q4_matmul_mma(encoder, shape, &x_rot, packed, scales, biases, out)?;
                finish_out(encoder)?;
                Ok(LinearBackend::Fwht32Q4Mma)
            }
        }
        LinearBackend::Fwht32Q4Row => {
            // SLOW PATH (TensorOps unavailable or insufficient FP16 scratch): rotate to FP32 + MMA.
            require_f32_output(WeightFormat::Fwht32Q4G64, params)?;
            let needed_f32 = rows * in_features * size_of::<f32>();
            let x_rot = activation_view(encoder, scratch, needed_f32)?.ok_or_else(|| {
                GpuError::Encode(format!(
                    "encode_linear(fwht32_q4g64) requires activation scratch of at least {needed_f32} bytes"
                ))
            })?;
            encode_fwht32_in_f32(encoder, rows, in_features, input, in_signs, &x_rot)?;
            if encoder.supports_row_matmul() && in_features >= Q4_ROW_WIDTH {
                encode_q4_matmul_rows(
                    encoder,
                    rows,
                    out_features,
                    in_features,
                    &x_rot,
                    packed,
                    scales,
                    biases,
                    out,
                )?;
            } else {
                encode_q4_matmul_scalar(
                    encoder,
                    rows,
                    out_features,
                    in_features,
                    [&x_rot, packed, scales, biases, out],
                )?;
            }
            finish_out(encoder)?;
            Ok(LinearBackend::Fwht32Q4Row)
        }
        _ => {
            // SLOW PATH (TensorOps unavailable or insufficient FP16 scratch): rotate to FP32 + MMA.
            require_f32_output(WeightFormat::Fwht32Q4G64, params)?;
            let needed_f32 = rows * in_features * size_of::<f32>();
            let x_rot = activation_view(encoder, scratch, needed_f32)?.ok_or_else(|| {
                GpuError::Encode(format!(
                    "encode_linear(fwht32_q4g64) requires activation scratch of at least {needed_f32} bytes"
                ))
            })?;
            encode_fwht32_in_f32(encoder, rows, in_features, input, in_signs, &x_rot)?;
            let shape = MmaMatmulShape::new(rows, out_features, in_features)?;
            encode_q4_matmul_mma(encoder, shape, &x_rot, packed, scales, biases, out)?;
            finish_out(encoder)?;
            Ok(LinearBackend::Fwht32Q4Mma)
        }
    }
}

/// Bind and dispatch `embed` (`F32` table gather) with full shape, alignment,
/// and span checks.
pub fn encode_embed_gather_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    vocab: usize,
    hidden: usize,
    table: &Buffer,
    tokens: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || vocab == 0 || hidden == 0 {
        return Err(GpuError::Encode("invalid F32 embedding dimensions".into()));
    }
    let grid = rows
        .checked_mul(hidden)
        .filter(|&n| {
            u32::try_from(n).is_ok() && u32::try_from(rows).is_ok() && u32::try_from(hidden).is_ok()
        })
        .ok_or_else(|| GpuError::Encode("F32 embedding grid exceeds uint".into()))?;
    let table_bytes = vocab
        .checked_mul(hidden)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("F32 embedding table byte span overflow".into()))?;
    let tokens_bytes = rows
        .checked_mul(size_of::<u32>())
        .ok_or_else(|| GpuError::Encode("F32 embedding tokens byte span overflow".into()))?;
    let out_bytes = grid
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode("F32 embedding output byte span overflow".into()))?;

    for (slot, (span, needed)) in [
        (table.span, table_bytes),
        (tokens.span, tokens_bytes),
        (out.span, out_bytes),
    ]
    .into_iter()
    .enumerate()
    {
        if !span.start().is_multiple_of(4) {
            return Err(GpuError::Encode(format!(
                "F32 embedding binding {slot} needs a 4-byte aligned offset"
            )));
        }
        Range::check(0, needed, span.len())?;
    }

    encoder.bind(0, table);
    encoder.bind(1, tokens);
    encoder.bind(2, out);
    encoder.set_u32x2(3, [rows as u32, hidden as u32]);
    encoder.dispatch(EMBED_GATHER_F32_KERNEL, grid, 1, 1)
}

/// Borrowed GPU embedding table buffers for [`encode_embed_gather`].
#[derive(Clone, Copy)]
pub enum EmbedWeight<'a> {
    Q4G64 {
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
    },
    Q5G64 {
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
    },
    Q6G64 {
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
    },
    Q8G64 {
        packed: &'a Buffer,
        scales: &'a Buffer,
        biases: &'a Buffer,
    },
    Bf16 {
        table: &'a Buffer,
    },
    F32 {
        table: &'a Buffer,
    },
}

impl EmbedWeight<'_> {
    pub const fn format(&self) -> EmbedWeightFormat {
        match self {
            Self::Q4G64 { .. } => EmbedWeightFormat::Q4G64,
            Self::Q5G64 { .. } => EmbedWeightFormat::Q5G64,
            Self::Q6G64 { .. } => EmbedWeightFormat::Q6G64,
            Self::Q8G64 { .. } => EmbedWeightFormat::Q8G64,
            Self::Bf16 { .. } => EmbedWeightFormat::Bf16,
            Self::F32 { .. } => EmbedWeightFormat::F32,
        }
    }
}

/// Unified embedding gather entrypoint across `Q4/Q5/Q6/Q8/BF16/F32`, returning
/// the exact dispatched kernel name from [`EMBED_DISPATCH_TABLE`].
pub fn encode_embed_gather(
    encoder: &Encoder<'_>,
    rows: usize,
    vocab: usize,
    hidden: usize,
    weight: EmbedWeight<'_>,
    tokens: &Buffer,
    out: &Buffer,
) -> Result<&'static str, GpuError> {
    let entry = resolve_embed_entry(weight.format());
    match weight {
        EmbedWeight::Q4G64 {
            packed,
            scales,
            biases,
        } => encode_embed_gather_q4(
            encoder, rows, vocab, hidden, packed, scales, biases, tokens, out,
        )?,
        EmbedWeight::Q5G64 {
            packed,
            scales,
            biases,
        } => encode_embed_gather_q5(
            encoder, rows, vocab, hidden, packed, scales, biases, tokens, out,
        )?,
        EmbedWeight::Q6G64 {
            packed,
            scales,
            biases,
        } => encode_embed_gather_q6(
            encoder, rows, vocab, hidden, packed, scales, biases, tokens, out,
        )?,
        EmbedWeight::Q8G64 {
            packed,
            scales,
            biases,
        } => encode_embed_gather_q8(
            encoder, rows, vocab, hidden, packed, scales, biases, tokens, out,
        )?,
        EmbedWeight::Bf16 { table } => {
            encode_embed_gather_bf16(encoder, rows, vocab, hidden, table, tokens, out)?;
        }
        EmbedWeight::F32 { table } => {
            encode_embed_gather_f32(encoder, rows, vocab, hidden, table, tokens, out)?;
        }
    }
    Ok(entry.kernel)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use crate::identity::GpuFamily::{Apple10, Apple7, Apple8, Apple9, Metal3, Metal4};
    use crate::metallib::{
        BF16_KERNEL_FUNCTIONS, CORE_EMBED_KERNEL_FUNCTIONS, DFLASH_LINEAR_KERNEL_FUNCTIONS,
        FWHT32_KERNEL_FUNCTIONS, HALF_MMA_KERNEL_FUNCTIONS, LOOP_OPS_KERNELS,
        MOE_GROUPED_KERNEL_FUNCTIONS, Q5_KERNEL_FUNCTIONS, Q6_Q8_KERNEL_FUNCTIONS,
        ROW_KERNEL_FUNCTIONS, SHIPPED_LINEAR_KERNEL_FUNCTIONS, TENSOR_KERNEL_FUNCTIONS,
    };
    use crate::routing::{DeviceFacts, RoutingPlan};

    use super::*;

    fn is_in_metallib_registry(name: &str) -> bool {
        TENSOR_KERNEL_FUNCTIONS.contains(&name)
            || ROW_KERNEL_FUNCTIONS.contains(&name)
            || SHIPPED_LINEAR_KERNEL_FUNCTIONS.contains(&name)
            || HALF_MMA_KERNEL_FUNCTIONS.contains(&name)
            || BF16_KERNEL_FUNCTIONS.contains(&name)
            || DFLASH_LINEAR_KERNEL_FUNCTIONS.contains(&name)
            || CORE_EMBED_KERNEL_FUNCTIONS.contains(&name)
            || Q5_KERNEL_FUNCTIONS.contains(&name)
            || Q6_Q8_KERNEL_FUNCTIONS.contains(&name)
            || LOOP_OPS_KERNELS.contains(&name)
            || MOE_GROUPED_KERNEL_FUNCTIONS.contains(&name)
            || super::super::loop_ops::MOE_E512_KERNELS.contains(&name)
            || super::super::relpos_attention_split::RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS
                .contains(&name)
            || FWHT32_KERNEL_FUNCTIONS.contains(&name)
    }

    #[test]
    fn linear_dispatch_table_is_exhaustive_without_duplicates() {
        assert_eq!(
            LINEAR_DISPATCH_TABLE.len(),
            WeightFormat::ALL.len() * RowRegime::ALL.len() * HardwareTier::ALL.len()
        );
        let mut seen = HashSet::new();
        for entry in LINEAR_DISPATCH_TABLE {
            assert!(
                seen.insert((entry.weight, entry.regime, entry.tier)),
                "duplicate linear dispatch cell ({:?}, {:?}, {:?})",
                entry.weight,
                entry.regime,
                entry.tier
            );
            assert!(
                !entry.required_kernels.is_empty(),
                "cell ({:?}, {:?}, {:?}) declares no required kernels",
                entry.weight,
                entry.regime,
                entry.tier
            );
        }
        for &w in &WeightFormat::ALL {
            for &r in &RowRegime::ALL {
                for &t in &HardwareTier::ALL {
                    assert!(
                        seen.contains(&(w, r, t)),
                        "missing cell ({w:?}, {r:?}, {t:?}) from LINEAR_DISPATCH_TABLE"
                    );
                }
            }
        }
    }

    #[test]
    fn moe_and_embed_dispatch_tables_are_exhaustive() {
        assert_eq!(
            MOE_DISPATCH_TABLE.len(),
            MoeWeightFormat::ALL.len() * MoeRegime::ALL.len() * HardwareTier::ALL.len()
        );
        let mut moe_seen = HashSet::new();
        for entry in MOE_DISPATCH_TABLE {
            assert!(moe_seen.insert((entry.weight, entry.regime, entry.tier)));
            assert!(!entry.required_kernels.is_empty());
        }

        assert_eq!(EMBED_DISPATCH_TABLE.len(), EmbedWeightFormat::ALL.len());
        let mut embed_seen = HashSet::new();
        for entry in EMBED_DISPATCH_TABLE {
            assert!(embed_seen.insert(entry.weight));
            assert!(!entry.kernel.is_empty());
        }
    }

    #[test]
    fn every_dispatch_table_kernel_exists_in_metallib_registry() {
        for &prefer_w4a8 in &[false, true] {
            for &w in &WeightFormat::ALL {
                for &r in &RowRegime::ALL {
                    for &t in &HardwareTier::ALL {
                        let entry = resolve_linear_entry(w, r, t, prefer_w4a8);
                        for &kernel in entry.required_kernels {
                            assert!(
                                is_in_metallib_registry(kernel),
                                "LINEAR_DISPATCH_TABLE kernel '{kernel}' for ({w:?}, {r:?}, {t:?}, w4a8={prefer_w4a8}) is missing from metallib.rs"
                            );
                        }
                    }
                }
            }
        }
        for entry in MOE_DISPATCH_TABLE {
            for &kernel in entry.required_kernels {
                assert!(
                    is_in_metallib_registry(kernel),
                    "MOE_DISPATCH_TABLE kernel '{kernel}' is missing from metallib.rs"
                );
            }
        }
        for entry in EMBED_DISPATCH_TABLE {
            assert!(
                is_in_metallib_registry(entry.kernel),
                "EMBED_DISPATCH_TABLE kernel '{}' is missing from metallib.rs",
                entry.kernel
            );
        }
    }

    #[test]
    fn hardware_tier_from_routing_maps_chips_safely() {
        let apple10 = RoutingPlan::resolve(DeviceFacts::stated(Apple10, Metal4)).unwrap();
        assert_eq!(
            HardwareTier::from_routing(&apple10),
            HardwareTier::TensorOps
        );

        let apple8 = RoutingPlan::resolve(DeviceFacts::stated(Apple8, Metal4)).unwrap();
        assert_eq!(HardwareTier::from_routing(&apple8), HardwareTier::HalfMma);

        // Apple9 on Metal 4 must resolve to BaselineMma, never TensorOps.
        let apple9_m4 = RoutingPlan::resolve(DeviceFacts::stated(Apple9, Metal4)).unwrap();
        assert_eq!(
            HardwareTier::from_routing(&apple9_m4),
            HardwareTier::BaselineMma
        );

        let apple7_m3 = RoutingPlan::resolve(DeviceFacts::stated(Apple7, Metal3)).unwrap();
        assert_eq!(
            HardwareTier::from_routing(&apple7_m3),
            HardwareTier::BaselineMma
        );
    }

    #[test]
    fn row_regime_classification_and_representative_rows_round_trip() {
        for &regime in &RowRegime::ALL {
            assert_eq!(
                RowRegime::from_rows(regime.representative_rows()),
                regime,
                "representative_rows for {regime:?} must classify back to itself"
            );
        }
        assert_eq!(RowRegime::from_rows(1), RowRegime::Decode);
        assert_eq!(RowRegime::from_rows(2), RowRegime::Skinny);
        assert_eq!(RowRegime::from_rows(8), RowRegime::Skinny);
        assert_eq!(RowRegime::from_rows(9), RowRegime::SmallBlock);
        assert_eq!(RowRegime::from_rows(32), RowRegime::SmallBlock);
        assert_eq!(RowRegime::from_rows(33), RowRegime::MedBlock);
        assert_eq!(RowRegime::from_rows(64), RowRegime::MedBlock);
        assert_eq!(RowRegime::from_rows(65), RowRegime::LargeBlock);
    }

    #[test]
    fn required_linear_kernels_deduplicates_and_excludes_tensor_on_non_apple10() {
        for &tier in &[HardwareTier::BaselineMma, HardwareTier::HalfMma] {
            let kernels = required_linear_kernels(&WeightFormat::ALL, tier, true);
            assert!(!kernels.is_empty());
            let unique: HashSet<&str> = kernels.iter().copied().collect();
            assert_eq!(unique.len(), kernels.len(), "duplicate kernel in {tier:?}");
            for &k in &kernels {
                assert!(
                    !TENSOR_KERNEL_FUNCTIONS.contains(&k),
                    "non-Apple10 tier {tier:?} must not require tensor kernel '{k}'"
                );
            }
        }
        let a10 = required_linear_kernels(&WeightFormat::ALL, HardwareTier::TensorOps, true);
        assert!(a10.contains(&Q4_TENSOR_M32_KERNEL));
        assert!(a10.contains(&Q4_TENSOR_M64_KERNEL));
        assert!(a10.contains(&Q4_TENSOR_W4A8_KERNEL));
        assert!(a10.contains(&Q4_MATMUL_SG_TENSOR_SK4_R8_KERNEL));
        assert!(a10.contains(&Q4_MATMUL_SG_TENSOR_SK8_M16_KERNEL));
        assert!(a10.contains(&Q5_TENSOR_KERNEL));
        assert!(a10.contains(&Q5_TENSOR_M64_KERNEL));
        assert!(a10.contains(&Q5_MATMUL_SG_TENSOR_SK4_R8_KERNEL));
        assert!(a10.contains(&Q5_MATMUL_SG_TENSOR_SK8_M16_KERNEL));
        assert!(a10.contains(&Q6_TENSOR_M64_KERNEL));
        assert!(a10.contains(&Q6_MATMUL_SG_TENSOR_SK4_M16_KERNEL));
        assert!(a10.contains(&Q8_TENSOR_M64_KERNEL));
        assert!(a10.contains(&Q8_MATMUL_SG_TENSOR_SK4_R8_KERNEL));
        assert!(a10.contains(&BF16_TENSOR_KERNEL));
    }

    #[test]
    fn apple10_q5_and_moe_tensor_cells_are_optimal_with_expected_counts() {
        let linear_optimal = LINEAR_DISPATCH_TABLE
            .iter()
            .filter(|e| e.status == EntryStatus::Optimal)
            .count();
        let linear_fallback = LINEAR_DISPATCH_TABLE.len() - linear_optimal;
        assert_eq!(linear_optimal, 102);
        assert_eq!(linear_fallback, 18);

        for &tier in &HardwareTier::ALL {
            for (fmt, expected_skinny, expected_non_tensor_k, expected_tensor_k) in [
                (
                    WeightFormat::Q5G64,
                    LinearBackend::Q5Skinny,
                    K_Q5_SKINNY,
                    K_Q5_SKINNY_TENSOR,
                ),
                (
                    WeightFormat::Q6G64,
                    LinearBackend::Q6Skinny,
                    K_Q6_SKINNY,
                    K_Q6_SKINNY_TENSOR,
                ),
                (
                    WeightFormat::Q8G64,
                    LinearBackend::Q8Skinny,
                    K_Q8_SKINNY,
                    K_Q8_SKINNY_TENSOR,
                ),
            ] {
                let e = resolve_linear_entry(fmt, RowRegime::Skinny, tier, false);
                assert_eq!(e.backend, expected_skinny);
                assert_eq!(e.status, EntryStatus::Optimal);
                if tier == HardwareTier::TensorOps {
                    assert_eq!(e.activation, ActivationFormat::F16);
                    assert_eq!(e.required_kernels, expected_tensor_k);
                } else {
                    assert_eq!(e.activation, ActivationFormat::F32);
                    assert_eq!(e.required_kernels, expected_non_tensor_k);
                }
            }
        }
        assert_eq!(
            resolve_linear_entry(
                WeightFormat::Q4G64,
                RowRegime::Skinny,
                HardwareTier::HalfMma,
                false
            )
            .required_kernels,
            K_Q4_SKINNY_F16
        );
        assert_eq!(
            resolve_linear_entry(
                WeightFormat::Q4G64,
                RowRegime::Skinny,
                HardwareTier::TensorOps,
                false
            )
            .required_kernels,
            K_Q4_SKINNY_TENSOR
        );

        for (regime, expected_backend) in [
            (RowRegime::SmallBlock, LinearBackend::Q5TensorM64),
            (RowRegime::MedBlock, LinearBackend::Q5TensorM64),
            (RowRegime::LargeBlock, LinearBackend::Q5Tensor),
        ] {
            let e =
                resolve_linear_entry(WeightFormat::Q5G64, regime, HardwareTier::TensorOps, false);
            assert_eq!(e.backend, expected_backend);
            assert_eq!(e.activation, ActivationFormat::F16);
            assert_eq!(e.status, EntryStatus::Optimal);
        }

        let moe_optimal = MOE_DISPATCH_TABLE
            .iter()
            .filter(|e| e.status == EntryStatus::Optimal)
            .count();
        let moe_fallback = MOE_DISPATCH_TABLE.len() - moe_optimal;
        assert_eq!(moe_optimal, 33);
        assert_eq!(moe_fallback, 3);

        for (fmt, expected_backend) in [
            (MoeWeightFormat::Q4G64, MoeBackend::BucketedTensorGemmQ4),
            (MoeWeightFormat::Q5G64, MoeBackend::BucketedTensorGemmQ5),
            (MoeWeightFormat::Q6G64, MoeBackend::BucketedTensorGemmQ6),
            (MoeWeightFormat::Q8G64, MoeBackend::BucketedTensorGemmQ8),
            (MoeWeightFormat::Bf16, MoeBackend::BucketedTensorGemmBf16),
        ] {
            let e = resolve_moe_entry(fmt, MoeRegime::BucketedGemm, HardwareTier::TensorOps);
            assert_eq!(e.backend, expected_backend);
            assert_eq!(e.status, EntryStatus::Optimal);
        }

        for &tier in &[HardwareTier::BaselineMma, HardwareTier::HalfMma] {
            let kernels = required_moe_kernels(&MoeWeightFormat::ALL, tier);
            let unique: HashSet<&str> = kernels.iter().copied().collect();
            assert_eq!(
                unique.len(),
                kernels.len(),
                "duplicate MoE kernel in {tier:?}"
            );
            for &k in &kernels {
                assert!(
                    !TENSOR_KERNEL_FUNCTIONS.contains(&k),
                    "non-Apple10 tier {tier:?} must not require MoE tensor kernel '{k}'"
                );
            }
        }
        let a10_moe = required_moe_kernels(&MoeWeightFormat::ALL, HardwareTier::TensorOps);
        assert!(a10_moe.contains(&MOE_GATHER_X_HALF_KERNEL));
        assert!(a10_moe.contains(&"moe_gemm_w13_situ_q4_tensor_m64"));
        assert!(a10_moe.contains(&"moe_gemm_w2_q5_tensor_m32"));
        assert!(a10_moe.contains(&"moe_gemm_w13_situ_bf16_tensor_m16"));
    }

    #[test]
    fn validate_linear_params_rejects_invalid_and_unaligned_dimensions_cleanly() {
        // Zero dimensions must be rejected for every format.
        for &fmt in &WeightFormat::ALL {
            assert!(validate_linear_params(fmt, LinearParams::f32_out(0, 128, 512)).is_err());
            assert!(validate_linear_params(fmt, LinearParams::f32_out(1, 0, 512)).is_err());
            assert!(validate_linear_params(fmt, LinearParams::f32_out(1, 128, 0)).is_err());
        }
        // Group-64 quantized formats must reject non-64-aligned in_features.
        for &fmt in &[
            WeightFormat::Q4G64,
            WeightFormat::Q5G64,
            WeightFormat::Q6G64,
            WeightFormat::Q8G64,
            WeightFormat::Fwht32Q4G64,
        ] {
            assert!(
                validate_linear_params(fmt, LinearParams::f32_out(4, 128, 96)).is_err(),
                "{fmt:?} must reject K=96 (not a multiple of 64)"
            );
            assert!(
                validate_linear_params(fmt, LinearParams::f32_out(4, 128, 64)).is_ok(),
                "{fmt:?} must accept K=64"
            );
        }
        // Non-grouped formats accept non-64-aligned in_features.
        for &fmt in &[WeightFormat::Bf16, WeightFormat::Fp8E4M3, WeightFormat::F32] {
            assert!(validate_linear_params(fmt, LinearParams::f32_out(4, 128, 96)).is_ok());
        }
    }

    #[test]
    fn encode_linear_rejects_invalid_dimensions_without_panicking() {
        let Ok(device) = Device::open(&[Q4_ROW_KERNEL, Q4_SCALAR_KERNEL]) else {
            return;
        };
        let buf = device.buffer(4096).expect("small buffer");
        let enc = device.encode().expect("encoder");

        // Zero rows rejected cleanly.
        let res_zero = encode_linear(
            &enc,
            LinearParams::f32_out(0, 128, 64),
            &buf,
            LinearWeight::Q4G64 {
                packed: &buf,
                scales: &buf,
                biases: &buf,
            },
            &buf,
            LinearScratch::default(),
        );
        assert!(res_zero.is_err());

        // Misaligned K for Q4G64 rejected cleanly.
        let res_unaligned = encode_linear(
            &enc,
            LinearParams::f32_out(1, 128, 96),
            &buf,
            LinearWeight::Q4G64 {
                packed: &buf,
                scales: &buf,
                biases: &buf,
            },
            &buf,
            LinearScratch::default(),
        );
        assert!(res_unaligned.is_err());

        // Unsupported BF16 output on decode row path rejected cleanly.
        let res_bf16 = encode_linear(
            &enc,
            LinearParams {
                rows: 1,
                out_features: 128,
                in_features: 64,
                output_format: OutputFormat::Bf16,
                prefer_w4a8: false,
            },
            &buf,
            LinearWeight::Q4G64 {
                packed: &buf,
                scales: &buf,
                biases: &buf,
            },
            &buf,
            LinearScratch::default(),
        );
        assert!(res_bf16.is_err());
        enc.finish().expect("finish encoder cleanly");
    }

    #[test]
    #[ignore = "GPU microbenchmark; run with cargo test --release -p metal --lib bench_q568_decode_and_skinny -- --ignored --nocapture"]
    fn bench_q568_decode_and_skinny() {
        let mut kernels = Vec::new();
        kernels.extend_from_slice(Q5_KERNEL_FUNCTIONS);
        kernels.extend_from_slice(Q6_Q8_KERNEL_FUNCTIONS);
        let device = Device::open(&kernels).expect("open Metal device for Q5/Q6/Q8 bench");
        println!(
            "=== Q5/Q6/Q8 M=1 & M=8 Microbenchmark on {} ({:?}/{:?}) ===",
            device.name(),
            device.architecture(),
            device.metal_version()
        );

        let make_buffers = |bits: u32, n: usize, k: usize, seed: u64| -> (Buffer, Buffer, Buffer) {
            let groups = k / 64;
            let words_per_group = match bits {
                5 => 10,
                6 => 12,
                8 => 16,
                _ => unreachable!(),
            };
            let packed_bytes_len = n * groups * words_per_group * 4;
            let sb_bytes_len = n * groups * 2;
            let mut packed = vec![0u8; packed_bytes_len];
            let mut state = seed | 1;
            for chunk in packed.as_chunks_mut::<8>().0 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                chunk.copy_from_slice(&state.to_le_bytes());
            }
            // Valid non-zero bf16 scale (~0.015) and bias (~-0.12)
            let s_u16 = (0.015f32.to_bits() >> 16) as u16;
            let b_u16 = ((-0.12f32).to_bits() >> 16) as u16;
            let scales: Vec<u8> = std::iter::repeat_n(s_u16, sb_bytes_len / 2)
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let biases: Vec<u8> = std::iter::repeat_n(b_u16, sb_bytes_len / 2)
                .flat_map(|v| v.to_le_bytes())
                .collect();
            (
                device.buffer_from_bytes(&packed).unwrap(),
                device.buffer_from_bytes(&scales).unwrap(),
                device.buffer_from_bytes(&biases).unwrap(),
            )
        };

        let weight_bytes_of = |bits: u32, n: usize, k: usize| -> usize {
            let groups = k / 64;
            let group_bytes = match bits {
                5 => 44,
                6 => 52,
                8 => 68,
                _ => unreachable!(),
            };
            n * groups * group_bytes
        };

        let x_buf = device
            .buffer_from_bytes(&vec![0x3Cu8; 8 * 2304 * 4])
            .unwrap();
        let out_buf = device.buffer(8 * 200_064 * 4).unwrap();

        // 1. Per-shape cold-DRAM ring (> 256 MB total per shape) for Q5, Q6, Q8 at M=1 and M=8
        for bits in [5u32, 6, 8] {
            let fmt = match bits {
                5 => WeightFormat::Q5G64,
                6 => WeightFormat::Q6G64,
                8 => WeightFormat::Q8G64,
                _ => unreachable!(),
            };
            for &(n, k) in &[(2048usize, 2304usize), (512, 2304), (2304, 2048)] {
                let wb = weight_bytes_of(bits, n, k);
                let ring_len = (268_435_456usize / wb).max(32);
                let ring: Vec<(Buffer, Buffer, Buffer)> = (0..ring_len)
                    .map(|i| make_buffers(bits, n, k, 0x1000 + (bits as u64) * 97 + i as u64))
                    .collect();

                for &m in &[1usize, 8] {
                    // DVFS warmup (~15 ms GPU active window after CPU buffer allocation)
                    for _ in 0..16 {
                        let enc = device.encode_plain().unwrap();
                        for (p, s, b) in &ring {
                            let w = match bits {
                                5 => LinearWeight::Q5G64 {
                                    packed: p,
                                    scales: s,
                                    biases: b,
                                },
                                6 => LinearWeight::Q6G64 {
                                    packed: p,
                                    scales: s,
                                    biases: b,
                                },
                                8 => LinearWeight::Q8G64 {
                                    packed: p,
                                    scales: s,
                                    biases: b,
                                },
                                _ => unreachable!(),
                            };
                            encode_linear(
                                &enc,
                                LinearParams::f32_out(m, n, k),
                                &x_buf,
                                w,
                                &out_buf,
                                LinearScratch::default(),
                            )
                            .unwrap();
                        }
                        enc.finish().unwrap();
                    }

                    let samples = 9usize;
                    let mut times_ms = Vec::with_capacity(samples);
                    for _ in 0..samples {
                        let enc = device.encode_plain().unwrap();
                        for (p, s, b) in &ring {
                            let w = match bits {
                                5 => LinearWeight::Q5G64 {
                                    packed: p,
                                    scales: s,
                                    biases: b,
                                },
                                6 => LinearWeight::Q6G64 {
                                    packed: p,
                                    scales: s,
                                    biases: b,
                                },
                                8 => LinearWeight::Q8G64 {
                                    packed: p,
                                    scales: s,
                                    biases: b,
                                },
                                _ => unreachable!(),
                            };
                            encode_linear(
                                &enc,
                                LinearParams::f32_out(m, n, k),
                                &x_buf,
                                w,
                                &out_buf,
                                LinearScratch::default(),
                            )
                            .unwrap();
                        }
                        let t = enc.finish_timed().unwrap();
                        times_ms.push(
                            (t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0 / (ring_len as f64),
                        );
                    }
                    times_ms.sort_by(|a, b| a.total_cmp(b));
                    let med_ms = times_ms[samples / 2];
                    let gbps = (wb as f64 / 1e9) / (med_ms / 1e3);
                    println!(
                        "[SHAPE] {} M={m} [{n}, {k}]: med={:.4} ms ({:.2} GB/s weight BW, min={:.4} ms)",
                        fmt.as_str(),
                        med_ms,
                        gbps,
                        times_ms[0]
                    );
                }
            }
        }

        // 2. Full 24-phys / 48-visit (288 dispatches) schedule for Q5 and Q6 at M=1 and M=8
        let layer_shapes = [
            (2048usize, 2304usize),
            (512, 2304),
            (2048, 2304),
            (512, 2304),
            (512, 2304),
            (2304, 2048),
        ];
        let mut visit_order = Vec::with_capacity(48);
        visit_order.extend(0..6usize);
        for _ in 0..3 {
            visit_order.extend(6..18usize);
        }
        visit_order.extend(18..24usize);

        for bits in [5u32, 6] {
            let layers: Vec<[(Buffer, Buffer, Buffer); 6]> = (0..24usize)
                .map(|l| {
                    std::array::from_fn(|j| {
                        let (n, k) = layer_shapes[j];
                        make_buffers(
                            bits,
                            n,
                            k,
                            0x8000 + (bits as u64) * 313 + (l * 6 + j) as u64,
                        )
                    })
                })
                .collect();
            let visit_bytes: usize = layer_shapes
                .iter()
                .map(|&(n, k)| weight_bytes_of(bits, n, k))
                .sum();
            let total_bytes = visit_bytes * visit_order.len();

            for &m in &[1usize, 8] {
                for _ in 0..4 {
                    let enc = device.encode_plain().unwrap();
                    for &li in &visit_order {
                        for (j, &(n, k)) in layer_shapes.iter().enumerate() {
                            let (p, s, b) = &layers[li][j];
                            let w = if bits == 5 {
                                LinearWeight::Q5G64 {
                                    packed: p,
                                    scales: s,
                                    biases: b,
                                }
                            } else {
                                LinearWeight::Q6G64 {
                                    packed: p,
                                    scales: s,
                                    biases: b,
                                }
                            };
                            encode_linear(
                                &enc,
                                LinearParams::f32_out(m, n, k),
                                &x_buf,
                                w,
                                &out_buf,
                                LinearScratch::default(),
                            )
                            .unwrap();
                        }
                    }
                    enc.finish().unwrap();
                }

                let samples = 11usize;
                let mut times_ms = Vec::with_capacity(samples);
                for _ in 0..samples {
                    let enc = device.encode_plain().unwrap();
                    for &li in &visit_order {
                        for (j, &(n, k)) in layer_shapes.iter().enumerate() {
                            let (p, s, b) = &layers[li][j];
                            let w = if bits == 5 {
                                LinearWeight::Q5G64 {
                                    packed: p,
                                    scales: s,
                                    biases: b,
                                }
                            } else {
                                LinearWeight::Q6G64 {
                                    packed: p,
                                    scales: s,
                                    biases: b,
                                }
                            };
                            encode_linear(
                                &enc,
                                LinearParams::f32_out(m, n, k),
                                &x_buf,
                                w,
                                &out_buf,
                                LinearScratch::default(),
                            )
                            .unwrap();
                        }
                    }
                    let t = enc.finish_timed().unwrap();
                    times_ms.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
                }
                times_ms.sort_by(|a, b| a.total_cmp(b));
                let med_ms = times_ms[samples / 2];
                let gbps = (total_bytes as f64 / 1e9) / (med_ms / 1e3);
                println!(
                    "[288-DISPATCH] Q{bits}G64 M={m} (48 visits, {:.2} MB): med={:.3} ms ({:.2} GB/s, min={:.3} ms)",
                    total_bytes as f64 / 1e6,
                    med_ms,
                    gbps,
                    times_ms[0]
                );
            }
        }

        // 3. Q8G64 lm_head [200058, 2304] (489.74 MB) at M=1 and M=8
        {
            let (n, k) = (200_058usize, 2304usize);
            let (p, s, b) = make_buffers(8, n, k, 0xBEEF);
            let wb = weight_bytes_of(8, n, k);
            for &m in &[1usize, 8] {
                for _ in 0..5 {
                    let enc = device.encode_plain().unwrap();
                    encode_linear(
                        &enc,
                        LinearParams::f32_out(m, n, k),
                        &x_buf,
                        LinearWeight::Q8G64 {
                            packed: &p,
                            scales: &s,
                            biases: &b,
                        },
                        &out_buf,
                        LinearScratch::default(),
                    )
                    .unwrap();
                    enc.finish().unwrap();
                }
                let samples = 11usize;
                let mut times_ms = Vec::with_capacity(samples);
                for _ in 0..samples {
                    let enc = device.encode_plain().unwrap();
                    encode_linear(
                        &enc,
                        LinearParams::f32_out(m, n, k),
                        &x_buf,
                        LinearWeight::Q8G64 {
                            packed: &p,
                            scales: &s,
                            biases: &b,
                        },
                        &out_buf,
                        LinearScratch::default(),
                    )
                    .unwrap();
                    let t = enc.finish_timed().unwrap();
                    times_ms.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
                }
                times_ms.sort_by(|a, b| a.total_cmp(b));
                let med_ms = times_ms[samples / 2];
                let out_bytes = m * n * 4;
                let gbps_w = (wb as f64 / 1e9) / (med_ms / 1e3);
                let gbps_rw = ((wb + out_bytes) as f64 / 1e9) / (med_ms / 1e3);
                println!(
                    "[LM_HEAD] Q8G64 M={m} [{n}, {k}] ({:.2} MB): med={:.3} ms ({:.2} GB/s weight, {:.2} GB/s r+w, min={:.3} ms)",
                    wb as f64 / 1e6,
                    med_ms,
                    gbps_w,
                    gbps_rw,
                    times_ms[0]
                );
            }
        }
    }

    #[test]
    #[ignore = "GPU microbenchmark; run with cargo test --release -p metal --lib bench_affine_g64_small_m_tensor_vs_skinny -- --ignored --nocapture"]
    fn bench_affine_g64_small_m_tensor_vs_skinny() {
        use super::super::moe::{
            encode_q4_matmul_tensor_f16_fast, encode_q5_matmul_tensor_f16_fast,
            encode_q6_matmul_tensor_f16_fast, encode_q8_matmul_tensor_f16_fast,
            EXTRA_SMALL_M_KERNELS, Q6_MATMUL_SG_TENSOR_M32_KERNEL, Q8_MATMUL_SG_TENSOR_M32_KERNEL,
        };
        use super::super::relpos_prefill::encode_q5_matmul_tensor_f16;
        use super::super::{
            encode_q4_matmul_tensor, encode_q6_matmul_tensor_f16, encode_q8_matmul_tensor_f16,
        };

        let mut kernels = Vec::new();
        for src in [
            ROW_KERNEL_FUNCTIONS,
            SHIPPED_LINEAR_KERNEL_FUNCTIONS,
            Q5_KERNEL_FUNCTIONS,
            Q6_Q8_KERNEL_FUNCTIONS,
            TENSOR_KERNEL_FUNCTIONS,
            EXTRA_SMALL_M_KERNELS,
        ] {
            for &k in src {
                if !kernels.contains(&k) {
                    kernels.push(k);
                }
            }
        }
        let device = Device::open(&kernels).expect("open Metal device for small-M bench");
        if HardwareTier::from_device(&device) != HardwareTier::TensorOps {
            println!("skipping Apple10 small-M TensorOps benchmark on non-Apple10 device");
            return;
        }
        println!(
            "=== Affine-G64 Small-M TensorOps vs Skinny Cold-DRAM Ring Benchmark on {} ({:?}/{:?}) ===",
            device.name(),
            device.architecture(),
            device.metal_version()
        );

        // 1. Report PSO max_total_threads_per_threadgroup across all 40 templated small-M kernels.
        for bits in [4u32, 5, 6, 8] {
            for suffix in [
                "sk4_r8",
                "sk8_r8",
                "sk4_m16",
                "sk8_m16",
                "sk4_m32",
                "sk4_r32",
                "sk8_r32",
                "m16_sk8_part",
            ] {
                let name = format!("q{bits}_matmul_sg_tensor_{suffix}");
                let max_t = device.max_threads_per_threadgroup(&name).unwrap_or(0);
                println!("[PSO] {name}: max_threads_per_threadgroup={max_t}");
            }
            for name in [
                format!("q{bits}_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16"),
                format!("hc_up_gated_mix_q{bits}_g64_m16"),
            ] {
                let max_t = device.max_threads_per_threadgroup(&name).unwrap_or(0);
                println!("[PSO] {name}: max_threads_per_threadgroup={max_t}");
            }
        }

        let make_buffers = |bits: u32, n: usize, k: usize, seed: u64| -> (Buffer, Buffer, Buffer) {
            let groups = k / 64;
            let words_per_group = (bits as usize) * 2;
            let packed_bytes_len = n * groups * words_per_group * 4;
            let sb_bytes_len = n * groups * 2;
            let mut packed = vec![0u8; packed_bytes_len];
            let mut state = seed | 1;
            for chunk in packed.as_chunks_mut::<8>().0 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                chunk.copy_from_slice(&state.to_le_bytes());
            }
            let s_u16 = (0.015f32.to_bits() >> 16) as u16;
            let b_u16 = ((-0.12f32).to_bits() >> 16) as u16;
            let scales: Vec<u8> = std::iter::repeat_n(s_u16, sb_bytes_len / 2)
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let biases: Vec<u8> = std::iter::repeat_n(b_u16, sb_bytes_len / 2)
                .flat_map(|v| v.to_le_bytes())
                .collect();
            (
                device.buffer_from_bytes(&packed).unwrap(),
                device.buffer_from_bytes(&scales).unwrap(),
                device.buffer_from_bytes(&biases).unwrap(),
            )
        };
        let weight_bytes_of = |bits: u32, n: usize, k: usize| -> usize {
            let groups = k / 64;
            let group_bytes = (bits as usize) * 8 + 4;
            n * groups * group_bytes
        };

        let max_k = 17_408usize;
        let max_n = 248_320usize;
        let x_f32 = device
            .buffer_from_bytes(&vec![0x3Cu8; 32 * max_k * 4])
            .unwrap();
        let x_f16 = device
            .buffer_from_bytes(&vec![0x3Cu8; 64 * max_k * 2])
            .unwrap();
        let row_sums = device.buffer(skinny_row_sums_bytes(max_k)).unwrap();
        let out_buf = device.buffer(32 * max_n * 4).unwrap();

        let time_ring =
            |ring_len: usize, wb: usize, run_one: &dyn Fn(&Encoder<'_>, usize)| -> (f64, f64) {
                for _ in 0..16 {
                    let enc = device.encode_plain().unwrap();
                    for i in 0..ring_len {
                        run_one(&enc, i);
                    }
                    enc.finish().unwrap();
                }
                let samples = 9usize;
                let mut times_ms = Vec::with_capacity(samples);
                for _ in 0..samples {
                    let enc = device.encode_plain().unwrap();
                    for i in 0..ring_len {
                        run_one(&enc, i);
                    }
                    let t = enc.finish_timed().unwrap();
                    times_ms.push(
                        (t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0 / (ring_len as f64),
                    );
                }
                times_ms.sort_by(|a, b| a.total_cmp(b));
                let med_ms = times_ms[samples / 2];
                let gbps = (wb as f64 / 1e9) / (med_ms / 1e3);
                (med_ms, gbps)
            };

        // 2. Head-to-head non-MXU Q4G64 M in {2, 4, 8} and M in {12, 16, 24, 32}.
        for &(n, k) in &[
            (4096usize, 2048usize),
            (2048, 2048),
            (17408, 5120),
            (5120, 17408),
            (34816, 5120),
            (248320, 5120),
        ] {
            let wb = weight_bytes_of(4, n, k);
            let ring_len = if wb >= 268_435_456 {
                1
            } else {
                (268_435_456usize.div_ceil(wb)).max(16)
            };
            let ring: Vec<(Buffer, Buffer, Buffer)> = (0..ring_len)
                .map(|i| make_buffers(4, n, k, 0x4000 + i as u64))
                .collect();

            for &m in &[2usize, 4, 8] {
                let shape = TensorMatmulShape::new(m, n, k).unwrap();
                let (skinny_f32_ms, skinny_f32_gbps) = time_ring(ring_len, wb, &|enc, i| {
                    let (p, s, b) = &ring[i];
                    let sa =
                        encode_skinny_f32_to_f16_rowsums_into(enc, m, k, &x_f32, &x_f16, &row_sums)
                            .unwrap();
                    encode_q4_matmul_skinny_f16(
                        enc,
                        m,
                        n,
                        k,
                        sa.half(),
                        sa.row_sums(),
                        p,
                        s,
                        b,
                        &out_buf,
                    )
                    .unwrap();
                });
                let (skinny_pre_ms, skinny_pre_gbps) = time_ring(ring_len, wb, &|enc, i| {
                    let (p, s, b) = &ring[i];
                    encode_q4_matmul_skinny_f16(enc, m, n, k, &x_f16, &row_sums, p, s, b, &out_buf)
                        .unwrap();
                });
                let (sg_f32_ms, sg_f32_gbps) = time_ring(ring_len, wb, &|enc, i| {
                    let (p, s, b) = &ring[i];
                    let fa = encode_f32_to_f16_into(enc, &x_f32, &x_f16, m, k).unwrap();
                    encode_q4_matmul_tensor_f16_fast(enc, shape, fa.buf(), p, s, b, &out_buf)
                        .unwrap();
                });
                let (sg_pre_ms, sg_pre_gbps) = time_ring(ring_len, wb, &|enc, i| {
                    let (p, s, b) = &ring[i];
                    encode_q4_matmul_tensor_f16_fast(enc, shape, &x_f16, p, s, b, &out_buf)
                        .unwrap();
                });
                let (m32_pre_ms, m32_pre_gbps) = time_ring(ring_len, wb, &|enc, i| {
                    let (p, s, b) = &ring[i];
                    encode_q4_matmul_tensor_f16(enc, shape, &x_f16, p, s, b, &out_buf).unwrap();
                });
                println!(
                    "[Q4 M={m} {n}x{k}] skinny_s8(F32)={skinny_f32_ms:.4}ms ({skinny_f32_gbps:.1}GB/s) | sg_r8(F32)={sg_f32_ms:.4}ms ({sg_f32_gbps:.1}GB/s) || skinny_s8(pre)={skinny_pre_ms:.4}ms ({skinny_pre_gbps:.1}GB/s) | sg_r8(RawF16)={sg_pre_ms:.4}ms ({sg_pre_gbps:.1}GB/s) | m32(RawF16)={m32_pre_ms:.4}ms ({m32_pre_gbps:.1}GB/s)"
                );
            }

            for &m in &[12usize, 16, 24, 32] {
                let shape = TensorMatmulShape::new(m, n, k).unwrap();
                let (m32_f32_ms, m32_f32_gbps) = time_ring(ring_len, wb, &|enc, i| {
                    let (p, s, b) = &ring[i];
                    encode_q4_matmul_tensor(enc, shape, &x_f32, &x_f16, p, s, b, &out_buf).unwrap();
                });
                let (sg_f32_ms, sg_f32_gbps) = time_ring(ring_len, wb, &|enc, i| {
                    let (p, s, b) = &ring[i];
                    let fa = encode_f32_to_f16_into(enc, &x_f32, &x_f16, m, k).unwrap();
                    encode_q4_matmul_tensor_f16_fast(enc, shape, fa.buf(), p, s, b, &out_buf)
                        .unwrap();
                });
                let (m32_pre_ms, m32_pre_gbps) = time_ring(ring_len, wb, &|enc, i| {
                    let (p, s, b) = &ring[i];
                    encode_q4_matmul_tensor_f16(enc, shape, &x_f16, p, s, b, &out_buf).unwrap();
                });
                let (sg_pre_ms, sg_pre_gbps) = time_ring(ring_len, wb, &|enc, i| {
                    let (p, s, b) = &ring[i];
                    encode_q4_matmul_tensor_f16_fast(enc, shape, &x_f16, p, s, b, &out_buf)
                        .unwrap();
                });
                println!(
                    "[Q4 M={m} {n}x{k}] m32(F32)={m32_f32_ms:.4}ms ({m32_f32_gbps:.1}GB/s) | sg(F32)={sg_f32_ms:.4}ms ({sg_f32_gbps:.1}GB/s) || m32(RawF16)={m32_pre_ms:.4}ms ({m32_pre_gbps:.1}GB/s) | sg(RawF16)={sg_pre_ms:.4}ms ({sg_pre_gbps:.1}GB/s)"
                );
            }
        }

        // 3. Q5/Q6/Q8 small-M (M in {2, 4, 8, 16, 24, 32}) across N=4096,K=2048 & N=2048,K=2048.
        for bits in [5u32, 6, 8] {
            for &(n, k) in &[(4096usize, 2048usize), (2048, 2048)] {
                let wb = weight_bytes_of(bits, n, k);
                let ring_len = (268_435_456usize.div_ceil(wb)).max(16);
                let ring: Vec<(Buffer, Buffer, Buffer)> = (0..ring_len)
                    .map(|i| make_buffers(bits, n, k, 0x5000 + (bits as u64) * 131 + i as u64))
                    .collect();

                for &m in &[2usize, 4, 8] {
                    let shape = TensorMatmulShape::new(m, n, k).unwrap();
                    let (skinny_ms, skinny_gbps) = time_ring(ring_len, wb, &|enc, i| {
                        let (p, s, b) = &ring[i];
                        let bufs = [&x_f32, p, s, b, &out_buf];
                        match bits {
                            5 => encode_q5_matmul_skinny(enc, m, n, k, bufs).unwrap(),
                            6 => encode_q6_matmul_skinny(enc, m, n, k, bufs).unwrap(),
                            8 => encode_q8_matmul_skinny(enc, m, n, k, bufs).unwrap(),
                            _ => unreachable!(),
                        }
                    });
                    let (sg_f32_ms, sg_f32_gbps) = time_ring(ring_len, wb, &|enc, i| {
                        let (p, s, b) = &ring[i];
                        let fa = encode_f32_to_f16_into(enc, &x_f32, &x_f16, m, k).unwrap();
                        match bits {
                            5 => encode_q5_matmul_tensor_f16_fast(
                                enc,
                                shape,
                                fa.buf(),
                                p,
                                s,
                                b,
                                &out_buf,
                            )
                            .unwrap(),
                            6 => encode_q6_matmul_tensor_f16_fast(
                                enc,
                                shape,
                                fa.buf(),
                                p,
                                s,
                                b,
                                &out_buf,
                            )
                            .unwrap(),
                            8 => encode_q8_matmul_tensor_f16_fast(
                                enc,
                                shape,
                                fa.buf(),
                                p,
                                s,
                                b,
                                &out_buf,
                            )
                            .unwrap(),
                            _ => unreachable!(),
                        }
                    });
                    let (sg_pre_ms, sg_pre_gbps) = time_ring(ring_len, wb, &|enc, i| {
                        let (p, s, b) = &ring[i];
                        match bits {
                            5 => encode_q5_matmul_tensor_f16_fast(
                                enc, shape, &x_f16, p, s, b, &out_buf,
                            )
                            .unwrap(),
                            6 => encode_q6_matmul_tensor_f16_fast(
                                enc, shape, &x_f16, p, s, b, &out_buf,
                            )
                            .unwrap(),
                            8 => encode_q8_matmul_tensor_f16_fast(
                                enc, shape, &x_f16, p, s, b, &out_buf,
                            )
                            .unwrap(),
                            _ => unreachable!(),
                        }
                    });
                    println!(
                        "[Q{bits} M={m} {n}x{k}] skinny(F32)={skinny_ms:.4}ms ({skinny_gbps:.1}GB/s) | sg_r8(F32)={sg_f32_ms:.4}ms ({sg_f32_gbps:.1}GB/s) | sg_r8(RawF16)={sg_pre_ms:.4}ms ({sg_pre_gbps:.1}GB/s)"
                    );
                }

                for &m in &[16usize, 24, 32] {
                    let shape = TensorMatmulShape::new(m, n, k).unwrap();
                    let (coop_ms, coop_gbps) = time_ring(ring_len, wb, &|enc, i| {
                        let (p, s, b) = &ring[i];
                        match bits {
                            5 => encode_q5_matmul_tensor_f16(enc, shape, &x_f16, p, s, b, &out_buf)
                                .unwrap(),
                            6 => encode_q6_matmul_tensor_f16(enc, shape, &x_f16, p, s, b, &out_buf)
                                .unwrap(),
                            8 => encode_q8_matmul_tensor_f16(enc, shape, &x_f16, p, s, b, &out_buf)
                                .unwrap(),
                            _ => unreachable!(),
                        }
                    });
                    let (sg_pre_ms, sg_pre_gbps) = time_ring(ring_len, wb, &|enc, i| {
                        let (p, s, b) = &ring[i];
                        match bits {
                            5 => encode_q5_matmul_tensor_f16_fast(
                                enc, shape, &x_f16, p, s, b, &out_buf,
                            )
                            .unwrap(),
                            6 => encode_q6_matmul_tensor_f16_fast(
                                enc, shape, &x_f16, p, s, b, &out_buf,
                            )
                            .unwrap(),
                            8 => encode_q8_matmul_tensor_f16_fast(
                                enc, shape, &x_f16, p, s, b, &out_buf,
                            )
                            .unwrap(),
                            _ => unreachable!(),
                        }
                    });
                    // For Q6/Q8, also measure legacy unsplit sg_tensor_m32 for reference.
                    let legacy_str = if bits == 6 || bits == 8 {
                        let legacy_k = if bits == 6 {
                            Q6_MATMUL_SG_TENSOR_M32_KERNEL
                        } else {
                            Q8_MATMUL_SG_TENSOR_M32_KERNEL
                        };
                        let threads = if m <= 16 { 64 } else { 128 };
                        let (leg_ms, leg_gbps) = time_ring(ring_len, wb, &|enc, i| {
                            let (p, s, b) = &ring[i];
                            enc.bind(0, &x_f16);
                            enc.bind(1, p);
                            enc.bind(2, s);
                            enc.bind(3, b);
                            enc.bind(4, &out_buf);
                            enc.set_u32x4(5, shape.config());
                            enc.dispatch_threadgroups(legacy_k, n.div_ceil(64), 1, threads)
                                .unwrap();
                        });
                        format!(" | legacy_sg_m32={leg_ms:.4}ms ({leg_gbps:.1}GB/s)")
                    } else {
                        String::new()
                    };
                    println!(
                        "[Q{bits} M={m} {n}x{k}] coop_tensor(RawF16)={coop_ms:.4}ms ({coop_gbps:.1}GB/s) | sg_fast(RawF16)={sg_pre_ms:.4}ms ({sg_pre_gbps:.1}GB/s){legacy_str}"
                    );
                }
            }
        }

        // 4. Pre-T6 certified Apple10 Q8 & Q6 baseline parity checks (<= 2% delta requirement):
        //    - Q8G64 [201024, 2304] at M=10 (certified 0.905 ms) and M=16 (certified 0.920 ms)
        //    - Q8G64 [248320, 2048] at M=7 via F32+f32_to_f16 (certified 0.97 ms)
        //    - Q6G64 [8576, 2304], [6528, 2304], [2304, 3072], [1024, 2304] across 152 dispatches (1,090.25 MB, certified 2.67-2.76 ms at M=2..8)
        {
            let (n, k) = (201_024usize, 2304usize);
            let wb = weight_bytes_of(8, n, k);
            let ring_q8 = [make_buffers(8, n, k, 0x8810), make_buffers(8, n, k, 0x8811)];
            for &m in &[10usize, 16] {
                let shape = TensorMatmulShape::new(m, n, k).unwrap();
                let (ms, gbps) = time_ring(4, wb, &|enc, idx| {
                    let (p, s, b) = &ring_q8[idx & 1];
                    encode_q8_matmul_tensor_f16_fast(enc, shape, &x_f16, p, s, b, &out_buf)
                        .unwrap();
                });
                println!(
                    "[CERT Q8 M={m} {n}x{k} ({:.2}MB)] med={ms:.4}ms ({gbps:.1}GB/s)",
                    wb as f64 / 1e6
                );
            }
        }
        {
            let (n, k) = (248_320usize, 2048usize);
            let wb = weight_bytes_of(8, n, k);
            let (p, s, b) = make_buffers(8, n, k, 0x8820);
            let shape = TensorMatmulShape::new(7, n, k).unwrap();
            let (ms_f32, gbps_f32) = time_ring(1, wb, &|enc, _| {
                let fa = encode_f32_to_f16_into(enc, &x_f32, &x_f16, 7, k).unwrap();
                encode_q8_matmul_tensor_f16_fast(enc, shape, fa.buf(), &p, &s, &b, &out_buf)
                    .unwrap();
            });
            let (ms_pre, gbps_pre) = time_ring(1, wb, &|enc, _| {
                encode_q8_matmul_tensor_f16_fast(enc, shape, &x_f16, &p, &s, &b, &out_buf).unwrap();
            });
            println!(
                "[CERT Q8 M=7 {n}x{k} ({:.2}MB)] sg(F32)={ms_f32:.4}ms ({gbps_f32:.1}GB/s) | sg(RawF16)={ms_pre:.4}ms ({gbps_pre:.1}GB/s)",
                wb as f64 / 1e6
            );
        }
    }

    #[test]
    fn apple8_half_mma_and_baseline_untouched_by_mxu_w4a8() {
        for fmt in [
            WeightFormat::Q4G64,
            WeightFormat::Q5G64,
            WeightFormat::Q6G64,
            WeightFormat::Q8G64,
            WeightFormat::Bf16,
            WeightFormat::Fwht32Q4G64,
            WeightFormat::Fp8E4M3,
        ] {
            for regime in RowRegime::ALL {
                for prefer_w4a8 in [false, true] {
                    for tier in [HardwareTier::BaselineMma, HardwareTier::HalfMma] {
                        let e = resolve_linear_entry(fmt, regime, tier, prefer_w4a8);
                        for &k in e.required_kernels {
                            assert!(
                                !k.contains("mxu") && !k.contains("tensor"),
                                "tier {tier:?} ({fmt:?}, {regime:?}, w4a8={prefer_w4a8}) unexpectedly routed to tensor/mxu kernel {k}",
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn apple10_planar_w8a8_and_sibling_pipelines_stay_within_768_thread_budget_and_match_fp64_reference(
    ) {
        use crate::attribution::KernelFamily;
        use crate::nn::activation::{RawBf16Act, RawF16Act};
        use crate::nn::quant_tensor::{
            encode_planar_gate_up_swiglu_bf16a_typed, encode_planar_siblings_bf16a_typed,
            repack_q6_to_planar, repack_q8_to_planar, PlanarAffineWeight, PlanarSiblingLeg,
            PlanarSiblingWeight,
        };
        use crate::validation::q6_q8_affine::{pack_q6_words, pack_q8_words};

        let Ok(probe) = Device::open(&[]) else {
            return;
        };
        let tier = HardwareTier::from_device(&probe);
        if tier != HardwareTier::TensorOps {
            return;
        }
        drop(probe);

        let all_new_kernels = [
            F16_TO_I8_G64_KERNEL,
            Q6_REPACK_PLANAR_G64_KERNEL,
            Q8_REPACK_PLANAR_G64_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
            Q8_MATMUL_TENSOR_W8A8_KERNEL,
            Q8_MATMUL_TENSOR_W8A8_BF16_KERNEL,
            Q8_MATMUL_TENSOR_W8A8_M64_KERNEL,
            Q8_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_W8A8_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_W8A8_M64_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_W6A8_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_W6A8_M64_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_M64_KERNEL,
            PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M128_KERNEL,
            PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
            PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL,
            PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
            PLANAR_SIBLING_MATMUL_TENSOR_F16A_M128_KERNEL,
            PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
            PLANAR_SIBLING_MATMUL_TENSOR_F16A_M64_KERNEL,
            PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
            PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_M64_KERNEL,
            PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_BF16_M64_KERNEL,
            PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_M64_KERNEL,
            PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_BF16_M64_KERNEL,
        ];
        for &k in &all_new_kernels {
            assert_eq!(
                KernelFamily::classify(k),
                KernelFamily::Matmul,
                "kernel '{k}' must classify under KernelFamily::Matmul"
            );
        }

        let kernels =
            required_linear_kernels(&[WeightFormat::Q6G64, WeightFormat::Q8G64], tier, true);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        for &k in &all_new_kernels {
            let max_tg = device
                .max_threads_per_threadgroup(k)
                .unwrap_or_else(|| panic!("missing compiled pipeline for '{k}'"));
            assert!(
                max_tg >= 768,
                "kernel '{k}' max_threads_per_threadgroup={max_tg} < 768 (register spill risk)"
            );
        }

        // Unaligned N = 196 (not a multiple of 64) and unaligned M = 49 (MedBlock) & 97 (LargeBlock)
        let n = 196usize;
        let k = 256usize;
        let groups = k / 64;
        let max_m = 97usize;

        let f32_to_bf16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
        };
        let bf16_to_f64 = |b: u16| -> f64 { f32::from_bits(u32::from(b) << 16) as f64 };

        let x_bf16_u16: Vec<u16> = (0..max_m * k)
            .map(|i| {
                let v = (((i * 37 + 11) % 101) as f32 - 50.0) * 0.015625;
                f32_to_bf16(v)
            })
            .collect();
        let x_f32: Vec<f32> = x_bf16_u16
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();

        let q6_codes: Vec<u8> = (0..n * k).map(|i| ((i * 29 + 7) & 0x3F) as u8).collect();
        let q8_codes: Vec<u8> = (0..n * k).map(|i| ((i * 53 + 19) & 0xFF) as u8).collect();
        let s6_u16: Vec<u16> = (0..n * groups)
            .map(|i| f32_to_bf16(0.01 + ((i * 13) % 17) as f32 * 0.002))
            .collect();
        let b6_u16: Vec<u16> = (0..n * groups)
            .map(|i| f32_to_bf16((((i * 19) % 23) as f32 - 11.0) * 0.02))
            .collect();
        let s8_u16: Vec<u16> = (0..n * groups)
            .map(|i| f32_to_bf16(0.004 + ((i * 17) % 19) as f32 * 0.0008))
            .collect();
        let b8_u16: Vec<u16> = (0..n * groups)
            .map(|i| f32_to_bf16((((i * 23) % 29) as f32 - 14.0) * 0.02))
            .collect();

        // Exact FP64 dequantized weight matrices
        let mut w6_f64 = vec![0.0f64; n * k];
        let mut w8_f64 = vec![0.0f64; n * k];
        for r in 0..n {
            for g in 0..groups {
                let s6 = bf16_to_f64(s6_u16[r * groups + g]);
                let b6 = bf16_to_f64(b6_u16[r * groups + g]);
                let s8 = bf16_to_f64(s8_u16[r * groups + g]);
                let b8 = bf16_to_f64(b8_u16[r * groups + g]);
                for j in 0..64 {
                    let c = g * 64 + j;
                    w6_f64[r * k + c] = f64::from(q6_codes[r * k + c]) * s6 + b6;
                    w8_f64[r * k + c] = f64::from(q8_codes[r * k + c]) * s8 + b8;
                }
            }
        }

        let u32_le = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let u16_le = |w: &[u16]| -> Vec<u8> { w.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let f32_le = |w: &[f32]| -> Vec<u8> { w.iter().flat_map(|v| v.to_le_bytes()).collect() };

        let q6_packed_buf = device
            .buffer_from_bytes(&u32_le(&pack_q6_words(&q6_codes)))
            .unwrap();
        let q6_s_buf = device.buffer_from_bytes(&u16_le(&s6_u16)).unwrap();
        let q6_b_buf = device.buffer_from_bytes(&u16_le(&b6_u16)).unwrap();
        let q8_packed_buf = device
            .buffer_from_bytes(&u32_le(&pack_q8_words(&q8_codes)))
            .unwrap();
        let q8_s_buf = device.buffer_from_bytes(&u16_le(&s8_u16)).unwrap();
        let q8_b_buf = device.buffer_from_bytes(&u16_le(&b8_u16)).unwrap();

        let planar_q6 =
            repack_q6_to_planar(&device, n, k, 64, &q6_packed_buf, &q6_s_buf, &q6_b_buf).unwrap();
        let planar_q8 =
            repack_q8_to_planar(&device, n, k, 64, &q8_packed_buf, &q8_s_buf, &q8_b_buf).unwrap();

        let x_bf16_buf = device.buffer_from_bytes(&u16_le(&x_bf16_u16)).unwrap();
        let x_f32_buf = device.buffer_from_bytes(&f32_le(&x_f32)).unwrap();
        let act_scratch = device.buffer(max_m * k * 2).unwrap();
        let codes_scratch = device.buffer(w4a8_codes_bytes(max_m, k)).unwrap();
        let scales_scratch = device.buffer(w4a8_scales_bytes(max_m, k)).unwrap();
        let scratch = LinearScratch::new()
            .with_activation(Some(&act_scratch))
            .with_w4a8_codes(Some(&codes_scratch))
            .with_mxu_or_w4a8_scales(Some(&scales_scratch));

        for &m in &[49usize, 97usize] {
            let mut ref6 = vec![0.0f64; m * n];
            let mut ref8 = vec![0.0f64; m * n];
            let mut ref6_w6a8_exact = vec![0.0f64; m * n];
            let mut ref8_w8a8_exact = vec![0.0f64; m * n];
            // Exact FP64 model of group-64 symmetric int8 activation quantization (`bf16_to_i8_g64`).
            let mut x_i8 = vec![0i8; m * k];
            let mut x_sx = vec![0.0f64; m * groups];
            let mut x_sum = vec![0.0f64; m * groups];
            for r in 0..m {
                for g in 0..groups {
                    let mut amax = 0.0f32;
                    for j in 0..64 {
                        let v = f32::from_bits(u32::from(x_bf16_u16[r * k + g * 64 + j]) << 16);
                        amax = amax.max(v.abs());
                    }
                    let sx = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    let mut s_acc = 0.0f32;
                    for j in 0..64 {
                        let v = f32::from_bits(u32::from(x_bf16_u16[r * k + g * 64 + j]) << 16);
                        s_acc += v;
                        let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                        x_i8[r * k + g * 64 + j] = q;
                    }
                    x_sx[r * groups + g] = f64::from(sx);
                    x_sum[r * groups + g] = f64::from(s_acc);
                }
            }
            for r in 0..m {
                for c in 0..n {
                    let mut acc6 = 0.0f64;
                    let mut acc8 = 0.0f64;
                    let mut acc6_i8 = 0.0f64;
                    let mut acc8_i8 = 0.0f64;
                    for j in 0..k {
                        let xv = bf16_to_f64(x_bf16_u16[r * k + j]);
                        acc6 += xv * w6_f64[c * k + j];
                        acc8 += xv * w8_f64[c * k + j];
                    }
                    for g in 0..groups {
                        let sw6 = bf16_to_f64(s6_u16[c * groups + g]);
                        let bw6 = bf16_to_f64(b6_u16[c * groups + g]);
                        let sw = bf16_to_f64(s8_u16[c * groups + g]);
                        let bw = bf16_to_f64(b8_u16[c * groups + g]);
                        let mut dot6_i32 = 0i32;
                        let mut dot_i32 = 0i32;
                        for j in 0..64 {
                            let aq = i32::from(x_i8[r * k + g * 64 + j]);
                            let wq6 = i32::from(q6_codes[c * k + g * 64 + j]);
                            let wq = i32::from(q8_codes[c * k + g * 64 + j]) - 128;
                            dot6_i32 += aq * wq6;
                            dot_i32 += aq * wq;
                        }
                        acc6_i8 += f64::from(dot6_i32) * (x_sx[r * groups + g] * sw6)
                            + x_sum[r * groups + g] * bw6;
                        acc8_i8 += f64::from(dot_i32) * (x_sx[r * groups + g] * sw)
                            + x_sum[r * groups + g] * (bw + 128.0 * sw);
                    }
                    ref6[r * n + c] = acc6;
                    ref8[r * n + c] = acc8;
                    ref6_w6a8_exact[r * n + c] = acc6_i8;
                    ref8_w8a8_exact[r * n + c] = acc8_i8;
                }
            }

            let bf16_sub = x_bf16_buf.byte_slice(0, m * k * 2).unwrap();
            let raw_bf16 = RawBf16Act::unpadded(bf16_sub, m, k).unwrap();
            let out_q6 = device.buffer(m * n * 4).unwrap();
            let out_q6_planar_w6a8 = device.buffer(m * n * 4).unwrap();
            let out_q8_planar = device.buffer(m * n * 4).unwrap();
            let out_q8_w8a8 = device.buffer(m * n * 4).unwrap();
            let out_q8_planar_w8a8 = device.buffer(m * n * 4).unwrap();

            let enc = device.encode_plain().unwrap();
            let b_q6 = encode_linear_typed(
                &enc,
                LinearParams::f32_out(m, n, k),
                LinearInput::RawBf16(raw_bf16.clone()),
                LinearWeight::Q6G64Planar(&planar_q6),
                &out_q6,
                scratch,
            )
            .unwrap();
            assert_eq!(
                b_q6,
                if m <= 32 {
                    LinearBackend::Q6PlanarTensorM16
                } else if m <= 64 {
                    LinearBackend::Q6PlanarTensorM64
                } else {
                    LinearBackend::Q6PlanarTensor
                }
            );

            let b_q8p = encode_linear_typed(
                &enc,
                LinearParams::f32_out(m, n, k),
                LinearInput::RawBf16(raw_bf16.clone()),
                LinearWeight::Q8G64Planar(&planar_q8),
                &out_q8_planar,
                scratch,
            )
            .unwrap();
            assert_eq!(
                b_q8p,
                if m <= 32 {
                    LinearBackend::Q8PlanarTensorM16
                } else if m <= 64 {
                    LinearBackend::Q8PlanarTensorM64
                } else {
                    LinearBackend::Q8PlanarTensor
                }
            );

            let b_q8_w8a8 = encode_linear_typed(
                &enc,
                LinearParams::with_w4a8(m, n, k, true),
                LinearInput::RawBf16(raw_bf16.clone()),
                LinearWeight::Q8G64 {
                    packed: &q8_packed_buf,
                    scales: &q8_s_buf,
                    biases: &q8_b_buf,
                },
                &out_q8_w8a8,
                scratch,
            )
            .unwrap();
            assert_eq!(
                b_q8_w8a8,
                if m <= 64 {
                    LinearBackend::Q8TensorW8A8M64
                } else {
                    LinearBackend::Q8TensorW8A8
                }
            );

            let b_q8p_w8a8 = encode_linear_typed(
                &enc,
                LinearParams::with_w4a8(m, n, k, true),
                LinearInput::RawBf16(raw_bf16.clone()),
                LinearWeight::Q8G64Planar(&planar_q8),
                &out_q8_planar_w8a8,
                scratch,
            )
            .unwrap();
            assert_eq!(
                b_q8p_w8a8,
                if m <= 64 {
                    LinearBackend::Q8PlanarTensorW8A8M64
                } else {
                    LinearBackend::Q8PlanarTensorW8A8
                }
            );

            let b_q6p_w6a8 = encode_linear_typed(
                &enc,
                LinearParams::with_w4a8(m, n, k, true),
                LinearInput::RawBf16(raw_bf16.clone()),
                LinearWeight::Q6G64Planar(&planar_q6),
                &out_q6_planar_w6a8,
                scratch,
            )
            .unwrap();
            assert_eq!(
                b_q6p_w6a8,
                if m <= 64 {
                    LinearBackend::Q6PlanarTensorW6A8M64
                } else {
                    LinearBackend::Q6PlanarTensorW6A8
                }
            );
            enc.finish().unwrap();

            let got6 = out_q6.read_f32().unwrap();
            let got6p_w = out_q6_planar_w6a8.read_f32().unwrap();
            let got8p = out_q8_planar.read_f32().unwrap();
            let got8_w = out_q8_w8a8.read_f32().unwrap();
            let got8p_w = out_q8_planar_w8a8.read_f32().unwrap();

            // Row-major W8A8 and planar W8A8 execute identical int8xint8->int32 math -> bit-exact!
            assert_eq!(
                got8_w, got8p_w,
                "row-major W8A8 and planar W8A8 must match bit-for-bit at M={m}"
            );

            let largest6 = ref6.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
            let largest8 = ref8.iter().fold(1.0f64, |a, &v| a.max(v.abs()));
            for idx in 0..m * n {
                let d6 = (f64::from(got6[idx]) - ref6[idx]).abs();
                let d6w_exact = (f64::from(got6p_w[idx]) - ref6_w6a8_exact[idx]).abs();
                let d6w = (f64::from(got6p_w[idx]) - ref6[idx]).abs();
                let d8p = (f64::from(got8p[idx]) - ref8[idx]).abs();
                let d8w_exact = (f64::from(got8_w[idx]) - ref8_w8a8_exact[idx]).abs();
                let d8w = (f64::from(got8_w[idx]) - ref8[idx]).abs();
                assert!(d6 < 1.5e-2, "Q6 planar mismatch at M={m} idx={idx}: {d6}");
                assert!(d8p < 1.5e-2, "Q8 planar mismatch at M={m} idx={idx}: {d8p}");
                assert!(
                    d6w_exact < 5.0e-4,
                    "Q6 planar W6A8 exact int8-ref mismatch at M={m} idx={idx}: {d6w_exact} (got={}, exact={})",
                    got6p_w[idx],
                    ref6_w6a8_exact[idx]
                );
                assert!(
                    d6w <= 1.0e-2 * largest6,
                    "Q6 planar W6A8 vs unquantized FP64 mismatch at M={m} idx={idx}: {d6w} (largest={largest6})",
                );
                assert!(
                    d8w_exact < 5.0e-4,
                    "Q8 W8A8 exact int8-ref mismatch at M={m} idx={idx}: {d8w_exact} (got={}, exact={})",
                    got8_w[idx],
                    ref8_w8a8_exact[idx]
                );
                assert!(
                    d8w <= 1.0e-2 * largest8,
                    "Q8 W8A8 vs unquantized FP64 mismatch at M={m} idx={idx}: {d8w} (largest={largest8})",
                );
            }

            // Also verify 2-leg mixed (PlanarQ6 + PlanarQ8) sibling fusion and 1-pass gate|up SwiGLU!
            let out_sib0 = device.buffer(m * n * 4).unwrap();
            let out_sib1 = device.buffer(m * n * 4).unwrap();
            let out_swiglu = device.buffer(m * n * 4).unwrap();
            let legs = [
                PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarQ6(&planar_q6), &out_sib0),
                PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarQ8(&planar_q8), &out_sib1),
            ];
            let gate_aff = PlanarAffineWeight::Q6(planar_q6.clone());
            let up_aff = PlanarAffineWeight::Q8(planar_q8.clone());
            let enc2 = device.encode_plain().unwrap();
            encode_planar_siblings_bf16a_typed(&enc2, &raw_bf16, &legs, false).unwrap();
            encode_planar_gate_up_swiglu_bf16a_typed(
                &enc2,
                &raw_bf16,
                &gate_aff,
                &up_aff,
                &out_swiglu,
                n,
                false,
            )
            .unwrap();
            enc2.finish().unwrap();

            assert_eq!(out_sib0.read_f32().unwrap(), got6);
            assert_eq!(out_sib1.read_f32().unwrap(), got8p);
            let got_sw = out_swiglu.read_f32().unwrap();
            for idx in 0..m * n {
                let g_gpu = f64::from(got6[idx]);
                let u_gpu = f64::from(got8p[idx]);
                let want_gpu_sw = (g_gpu / (1.0 + (-g_gpu).exp())) * u_gpu;
                let err_gpu = (f64::from(got_sw[idx]) - want_gpu_sw).abs();
                assert!(
                    err_gpu < 5.0e-4,
                    "planar_gate_up_swiglu vs unfused GPU legs mismatch at M={m} idx={idx}: got={}, unfused={want_gpu_sw}",
                    got_sw[idx]
                );
                let g = ref6[idx];
                let u = ref8[idx];
                let want_sw = (g / (1.0 + (-g).exp())) * u;
                let err = (f64::from(got_sw[idx]) - want_sw).abs();
                assert!(
                    err <= 2.5e-2 + 1.0e-2 * want_sw.abs(),
                    "planar_gate_up_swiglu vs FP64 mismatch at M={m} idx={idx}: got={}, want={want_sw}",
                    got_sw[idx]
                );
            }
        }

        // Negative validation gate: misaligned vector buffer offsets must be rejected cleanly!
        let padded_raw = device.buffer(max_m * k * 2 + 32).unwrap();
        let mis_f16 =
            RawF16Act::unpadded(padded_raw.byte_slice(2, 49 * k * 2).unwrap(), 49, k).unwrap();
        let mis_codes = codes_scratch
            .byte_slice(4, w4a8_codes_bytes(49, k) - 4)
            .unwrap();
        let dummy_out = device.buffer(49 * n * 4).unwrap();
        let enc_bad = device.encode_plain().unwrap();
        assert!(
            encode_f16_to_i8_g64_typed(&enc_bad, &mis_f16, &codes_scratch, &scales_scratch)
                .is_err(),
            "f16_to_i8_g64 must reject 2-byte-offset (non-16B-aligned) half4 source"
        );
        assert!(
            encode_bf16_to_i8_g64_typed(
                &enc_bad,
                &RawBf16Act::unpadded(x_bf16_buf.byte_slice(0, 49 * k * 2).unwrap(), 49, k)
                    .unwrap(),
                &mis_codes,
                &scales_scratch,
            )
            .is_err(),
            "bf16_to_i8_g64 must reject 4-byte-offset (non-16B-aligned) char4 codes destination"
        );
        let mis_q8_packed = device.buffer(n * k + 16).unwrap();
        let mis_q8_slice = mis_q8_packed.byte_slice(4, n * k).unwrap();
        assert!(
            encode_linear_typed(
                &enc_bad,
                LinearParams::with_w4a8(49, n, k, true),
                LinearInput::F32(
                    F32Act::new(x_f32_buf.byte_slice(0, 49 * k * 4).unwrap(), 49, k).unwrap()
                ),
                LinearWeight::Q8G64 {
                    packed: &mis_q8_slice,
                    scales: &q8_s_buf,
                    biases: &q8_b_buf,
                },
                &dummy_out,
                scratch,
            )
            .is_err(),
            "q8_matmul_tensor_w8a8 must reject 4-byte-offset (non-8B-aligned) packed Q8 buffer"
        );
        enc_bad.finish().unwrap();
    }

    #[test]
    #[ignore = "GPU microbenchmark; run with cargo test --release -p metal --lib bench_2k_q6_q8_planar_w8a8_and_sibling_prefill -- --ignored --nocapture"]
    fn bench_2k_q6_q8_planar_w8a8_and_sibling_prefill() {
        use crate::nn::activation::{RawBf16Act, RawF16Act};
        use crate::nn::quant_tensor::{
            encode_bf16_to_i8_g64_typed, encode_planar_gate_up_swiglu_bf16a_typed,
            encode_planar_siblings_bf16a_typed, encode_q6_planar_matmul_bf16a_typed,
            encode_q6_planar_matmul_tensor_w6a8_typed, encode_q8_matmul_tensor_w8a8_typed,
            encode_q8_planar_matmul_bf16a_typed, encode_q8_planar_matmul_tensor_w8a8_typed,
            repack_q6_to_planar, repack_q8_to_planar, PlanarAffineWeight, PlanarQ6Weight,
            PlanarQ8Weight, PlanarSiblingLeg, PlanarSiblingWeight,
        };

        let probe = Device::open(&[]).expect("open Metal device");
        let tier = HardwareTier::from_device(&probe);
        if tier != HardwareTier::TensorOps {
            println!("Skipping Apple10 2K prefill benchmark on non-TensorOps device");
            return;
        }
        drop(probe);

        let kernels =
            required_linear_kernels(&[WeightFormat::Q6G64, WeightFormat::Q8G64], tier, true);
        let device = Device::open(&kernels).expect("compile Q6/Q8 + planar/W8A8 pipelines");

        const M: usize = 2048;
        const RING_TARGET_BYTES: usize = 268_435_456; // 256 MiB cold-DRAM ring

        let make_prng_bytes = |len: usize, seed: u64| -> Vec<u8> {
            let mut out = vec![0u8; len];
            let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
            for chunk in out.chunks_mut(8) {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let w = s.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
                chunk.copy_from_slice(&w[..chunk.len()]);
            }
            out
        };
        let make_bf16_scales = |count: usize| -> Vec<u8> {
            let bits = (0.015625f32.to_bits() >> 16) as u16;
            std::iter::repeat_n(bits, count)
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };

        let time_median_ms =
            |warmup: usize, samples: usize, f: &dyn Fn(&Encoder<'_>)| -> (f64, f64) {
                for _ in 0..warmup {
                    let enc = device.encode_plain().unwrap();
                    f(&enc);
                    enc.finish().unwrap();
                }
                let mut ms = Vec::with_capacity(samples);
                for _ in 0..samples {
                    let enc = device.encode_plain().unwrap();
                    f(&enc);
                    let t = enc.finish_timed().unwrap();
                    ms.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
                }
                ms.sort_by(|a, b| a.total_cmp(b));
                (ms[samples / 2], ms[0])
            };

        let max_k = 4096usize;
        let x_f32_buf = device
            .buffer_from_bytes(&vec![0x3Cu8; M * max_k * 4])
            .unwrap();
        let x_bf16_buf = device
            .buffer_from_bytes(&make_bf16_scales(M * max_k))
            .unwrap();
        let x_f16_scratch = device.buffer(M * max_k * 2).unwrap();
        let w8_codes = device.buffer(w4a8_codes_bytes(M, max_k)).unwrap();
        let w8_scales = device.buffer(w4a8_scales_bytes(M, max_k)).unwrap();

        // 1. Single-projection 2K-chunk (`M = 2048`) Q6G64: baseline (`f32_to_f16 + q6_matmul_tensor_f16` & `RawF16 + q6_matmul_tensor_f16`)
        //    vs coalesced planar `q6_planar_matmul_tensor_bf16a_m128` (`BF16` out & `F32` out).
        for &(n, k) in &[(4096usize, 4096usize), (6144, 4096)] {
            let groups = k / 64;
            let p_bytes = n * (k / 4) * 3;
            let sb_bytes = n * groups * 2;
            let slot_bytes = p_bytes + 2 * sb_bytes;
            let ring_len = (RING_TARGET_BYTES / slot_bytes).max(8);

            let mut row_ring = Vec::with_capacity(ring_len);
            let mut planar_ring: Vec<PlanarQ6Weight> = Vec::with_capacity(ring_len);
            for i in 0..ring_len {
                let p = device
                    .buffer_from_bytes(&make_prng_bytes(p_bytes, 0x6000 + i as u64))
                    .unwrap();
                let s = device
                    .buffer_from_bytes(&make_bf16_scales(n * groups))
                    .unwrap();
                let b = device
                    .buffer_from_bytes(&make_bf16_scales(n * groups))
                    .unwrap();
                let pl = repack_q6_to_planar(&device, n, k, 64, &p, &s, &b).unwrap();
                row_ring.push((p, s, b));
                planar_ring.push(pl);
            }

            let out_f32 = device.buffer(M * n * 4).unwrap();
            let out_bf16 = device.buffer(M * n * 2).unwrap();
            let x_f32_sub = x_f32_buf.byte_slice(0, M * k * 4).unwrap();
            let x_bf16 =
                RawBf16Act::new(x_bf16_buf.byte_slice(0, M * k * 2).unwrap(), M, M, k).unwrap();
            let x_f16 =
                RawF16Act::new(x_f16_scratch.byte_slice(0, M * k * 2).unwrap(), M, M, k).unwrap();
            let scratch_f16 = LinearScratch::new().with_activation(Some(&x_f16_scratch));

            let (base_f32_tot, _) = time_median_ms(3, 9, &|enc| {
                for (p, s, b) in &row_ring {
                    encode_linear(
                        enc,
                        LinearParams::f32_out(M, n, k),
                        &x_f32_sub,
                        LinearWeight::Q6G64 {
                            packed: p,
                            scales: s,
                            biases: b,
                        },
                        &out_f32,
                        scratch_f16,
                    )
                    .unwrap();
                }
            });
            let (base_f16_tot, _) = time_median_ms(3, 9, &|enc| {
                for (p, s, b) in &row_ring {
                    encode_q6_matmul_tensor_f16_fast_typed(enc, n, &x_f16, p, s, b, &out_f32)
                        .unwrap();
                }
            });
            let (planar_bf16_tot, _) = time_median_ms(3, 9, &|enc| {
                for pl in &planar_ring {
                    encode_q6_planar_matmul_bf16a_typed(enc, &x_bf16, pl, &out_bf16, n, true)
                        .unwrap();
                }
            });
            let (planar_f32_tot, _) = time_median_ms(3, 9, &|enc| {
                for pl in &planar_ring {
                    encode_q6_planar_matmul_bf16a_typed(enc, &x_bf16, pl, &out_f32, n, false)
                        .unwrap();
                }
            });
            let codes_sub = w8_codes.byte_slice(0, w4a8_codes_bytes(M, k)).unwrap();
            let scales_sub = w8_scales.byte_slice(0, w4a8_scales_bytes(M, k)).unwrap();
            let (planar_w6a8_tot, _) = time_median_ms(3, 9, &|enc| {
                for pl in &planar_ring {
                    let act =
                        encode_bf16_to_i8_g64_typed(enc, &x_bf16, &codes_sub, &scales_sub).unwrap();
                    encode_q6_planar_matmul_tensor_w6a8_typed(enc, &act, pl, &out_bf16, n, true)
                        .unwrap();
                }
            });

            let base_f32_ms = base_f32_tot / ring_len as f64;
            let base_f16_ms = base_f16_tot / ring_len as f64;
            let pl_bf16_ms = planar_bf16_tot / ring_len as f64;
            let pl_f32_ms = planar_f32_tot / ring_len as f64;
            let pl_w6a8_ms = planar_w6a8_tot / ring_len as f64;
            let red_vs_f32 = (base_f32_ms - pl_w6a8_ms) / base_f32_ms * 100.0;
            let red_vs_f16 = (base_f16_ms - pl_w6a8_ms) / base_f16_ms * 100.0;
            let tflops = (2.0 * M as f64 * n as f64 * k as f64 / 1e12) / (pl_w6a8_ms / 1e3);
            println!(
                "[2K Q6G64 M={M} {n}x{k}] base(F32->F16+rowQ6->F32)={base_f32_ms:.3}ms | base(RawF16+rowQ6->F32)={base_f16_ms:.3}ms | planar_bf16a(RawBf16->BF16)={pl_bf16_ms:.3}ms | planar_bf16a(->F32)={pl_f32_ms:.3}ms | planar_w6a8(BF16->I8->BF16)={pl_w6a8_ms:.3}ms ({tflops:.2} TFLOPS, -{red_vs_f32:.1}% vs F32, -{red_vs_f16:.1}% vs RawF16)"
            );
        }

        // 2. Sibling fusion at M = 2048: `q|k|v` (4096 + 1024 + 1024, K = 4096) & `gate|up + SwiGLU` (3072 + 3072, K = 4096)
        {
            let k = 4096usize;
            let groups = k / 64;
            let legs_n = [4096usize, 1024, 1024];
            let slot_bytes: usize = legs_n
                .iter()
                .map(|&n| n * (k / 4) * 3 + 2 * n * groups * 2)
                .sum();
            let ring_len = (RING_TARGET_BYTES / slot_bytes).max(8);

            let mut row_qkv = Vec::with_capacity(ring_len);
            let mut pl_qkv = Vec::with_capacity(ring_len);
            for i in 0..ring_len {
                let mk = |n: usize, salt: u64| {
                    let p = device
                        .buffer_from_bytes(&make_prng_bytes(
                            n * (k / 4) * 3,
                            0x7100 + i as u64 * 7 + salt,
                        ))
                        .unwrap();
                    let s = device
                        .buffer_from_bytes(&make_bf16_scales(n * groups))
                        .unwrap();
                    let b = device
                        .buffer_from_bytes(&make_bf16_scales(n * groups))
                        .unwrap();
                    let pl = repack_q6_to_planar(&device, n, k, 64, &p, &s, &b).unwrap();
                    ((p, s, b), pl)
                };
                let (r0, p0) = mk(legs_n[0], 1);
                let (r1, p1) = mk(legs_n[1], 2);
                let (r2, p2) = mk(legs_n[2], 3);
                row_qkv.push([r0, r1, r2]);
                pl_qkv.push([p0, p1, p2]);
            }

            let out_q_f32 = device.buffer(M * legs_n[0] * 4).unwrap();
            let out_k_f32 = device.buffer(M * legs_n[1] * 4).unwrap();
            let out_v_f32 = device.buffer(M * legs_n[2] * 4).unwrap();
            let out_q_bf16 = device.buffer(M * legs_n[0] * 2).unwrap();
            let out_k_bf16 = device.buffer(M * legs_n[1] * 2).unwrap();
            let out_v_bf16 = device.buffer(M * legs_n[2] * 2).unwrap();
            let x_f32_sub = x_f32_buf.byte_slice(0, M * k * 4).unwrap();
            let x_bf16 =
                RawBf16Act::new(x_bf16_buf.byte_slice(0, M * k * 2).unwrap(), M, M, k).unwrap();
            let scratch_f16 = LinearScratch::new().with_activation(Some(&x_f16_scratch));

            let (base_qkv_tot, _) = time_median_ms(3, 9, &|enc| {
                for trip in &row_qkv {
                    let fa = encode_f32_to_f16_into(enc, &x_f32_sub, &x_f16_scratch, M, k).unwrap();
                    encode_q6_matmul_tensor_f16_fast_typed(
                        enc, legs_n[0], &fa, &trip[0].0, &trip[0].1, &trip[0].2, &out_q_f32,
                    )
                    .unwrap();
                    encode_q6_matmul_tensor_f16_fast_typed(
                        enc, legs_n[1], &fa, &trip[1].0, &trip[1].1, &trip[1].2, &out_k_f32,
                    )
                    .unwrap();
                    encode_q6_matmul_tensor_f16_fast_typed(
                        enc, legs_n[2], &fa, &trip[2].0, &trip[2].1, &trip[2].2, &out_v_f32,
                    )
                    .unwrap();
                }
            });
            let (base_unfused_f32_tot, _) = time_median_ms(3, 9, &|enc| {
                for trip in &row_qkv {
                    for (idx, &n) in legs_n.iter().enumerate() {
                        let out = match idx {
                            0 => &out_q_f32,
                            1 => &out_k_f32,
                            _ => &out_v_f32,
                        };
                        encode_linear(
                            enc,
                            LinearParams::f32_out(M, n, k),
                            &x_f32_sub,
                            LinearWeight::Q6G64 {
                                packed: &trip[idx].0,
                                scales: &trip[idx].1,
                                biases: &trip[idx].2,
                            },
                            out,
                            scratch_f16,
                        )
                        .unwrap();
                    }
                }
            });
            let (fused_qkv_tot, _) = time_median_ms(3, 9, &|enc| {
                for trip in &pl_qkv {
                    let legs = [
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarQ6(&trip[0]),
                            &out_q_bf16,
                        ),
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarQ6(&trip[1]),
                            &out_k_bf16,
                        ),
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarQ6(&trip[2]),
                            &out_v_bf16,
                        ),
                    ];
                    encode_planar_siblings_bf16a_typed(enc, &x_bf16, &legs, true).unwrap();
                }
            });
            let codes_sub = w8_codes.byte_slice(0, w4a8_codes_bytes(M, k)).unwrap();
            let scales_sub = w8_scales.byte_slice(0, w4a8_scales_bytes(M, k)).unwrap();
            let (w6a8_qkv_tot, _) = time_median_ms(3, 9, &|enc| {
                for trip in &pl_qkv {
                    let act_i8 =
                        encode_bf16_to_i8_g64_typed(enc, &x_bf16, &codes_sub, &scales_sub).unwrap();
                    encode_q6_planar_matmul_tensor_w6a8_typed(
                        enc,
                        &act_i8,
                        &trip[0],
                        &out_q_bf16,
                        legs_n[0],
                        true,
                    )
                    .unwrap();
                    encode_q6_planar_matmul_tensor_w6a8_typed(
                        enc,
                        &act_i8,
                        &trip[1],
                        &out_k_bf16,
                        legs_n[1],
                        true,
                    )
                    .unwrap();
                    encode_q6_planar_matmul_tensor_w6a8_typed(
                        enc,
                        &act_i8,
                        &trip[2],
                        &out_v_bf16,
                        legs_n[2],
                        true,
                    )
                    .unwrap();
                }
            });
            let base_unfused_ms = base_unfused_f32_tot / ring_len as f64;
            let base_shared_ms = base_qkv_tot / ring_len as f64;
            let fused_ms = fused_qkv_tot / ring_len as f64;
            let w6a8_qkv_ms = w6a8_qkv_tot / ring_len as f64;
            println!(
                "[2K Q6G64 SIBLING q|k|v M={M} (4096|1024|1024)x{k}] base_3x_linear={base_unfused_ms:.3}ms | base_shared_f16_3x={base_shared_ms:.3}ms | planar_sibling_1disp(BF16)={fused_ms:.3}ms | planar_w6a8_shared_i8={w6a8_qkv_ms:.3}ms (-{:.1}% vs 3x_linear, -{:.1}% vs shared_f16)",
                (base_unfused_ms - w6a8_qkv_ms) / base_unfused_ms * 100.0,
                (base_shared_ms - w6a8_qkv_ms) / base_shared_ms * 100.0,
            );

            // Also benchmark 1-pass `gate|up + SwiGLU` (`[3072, 4096] x 2`)
            let inter = 3072usize;
            let gu_bytes = 2 * (inter * (k / 4) * 3 + 2 * inter * groups * 2);
            let gu_ring = (RING_TARGET_BYTES / gu_bytes).max(8);
            let mut row_gu = Vec::with_capacity(gu_ring);
            let mut pl_gu = Vec::with_capacity(gu_ring);
            for i in 0..gu_ring {
                let p_g = device
                    .buffer_from_bytes(&make_prng_bytes(inter * (k / 4) * 3, 0x7500 + i as u64))
                    .unwrap();
                let s_g = device
                    .buffer_from_bytes(&make_bf16_scales(inter * groups))
                    .unwrap();
                let b_g = device
                    .buffer_from_bytes(&make_bf16_scales(inter * groups))
                    .unwrap();
                let p_u = device
                    .buffer_from_bytes(&make_prng_bytes(inter * (k / 4) * 3, 0x7600 + i as u64))
                    .unwrap();
                let s_u = device
                    .buffer_from_bytes(&make_bf16_scales(inter * groups))
                    .unwrap();
                let b_u = device
                    .buffer_from_bytes(&make_bf16_scales(inter * groups))
                    .unwrap();
                let pl_g = PlanarAffineWeight::Q6(
                    repack_q6_to_planar(&device, inter, k, 64, &p_g, &s_g, &b_g).unwrap(),
                );
                let pl_u = PlanarAffineWeight::Q6(
                    repack_q6_to_planar(&device, inter, k, 64, &p_u, &s_u, &b_u).unwrap(),
                );
                row_gu.push(((p_g, s_g, b_g), (p_u, s_u, b_u)));
                pl_gu.push((pl_g, pl_u));
            }
            let out_g_f32 = device.buffer(M * inter * 4).unwrap();
            let out_u_f32 = device.buffer(M * inter * 4).unwrap();
            let out_sw_bf16 = device.buffer(M * inter * 2).unwrap();
            let (base_gu_tot, _) = time_median_ms(3, 9, &|enc| {
                for (g, u) in &row_gu {
                    encode_linear(
                        enc,
                        LinearParams::f32_out(M, inter, k),
                        &x_f32_sub,
                        LinearWeight::Q6G64 {
                            packed: &g.0,
                            scales: &g.1,
                            biases: &g.2,
                        },
                        &out_g_f32,
                        scratch_f16,
                    )
                    .unwrap();
                    encode_linear(
                        enc,
                        LinearParams::f32_out(M, inter, k),
                        &x_f32_sub,
                        LinearWeight::Q6G64 {
                            packed: &u.0,
                            scales: &u.1,
                            biases: &u.2,
                        },
                        &out_u_f32,
                        scratch_f16,
                    )
                    .unwrap();
                }
            });
            let (swiglu_1pass_tot, _) = time_median_ms(3, 9, &|enc| {
                for (g, u) in &pl_gu {
                    encode_planar_gate_up_swiglu_bf16a_typed(
                        enc,
                        &x_bf16,
                        g,
                        u,
                        &out_sw_bf16,
                        inter,
                        true,
                    )
                    .unwrap();
                }
            });
            let base_gu_ms = base_gu_tot / gu_ring as f64;
            let swiglu_ms = swiglu_1pass_tot / gu_ring as f64;
            println!(
                "[2K Q6G64 GATE|UP+SwiGLU M={M} (3072+3072)x{k}] base_2x_linear={base_gu_ms:.3}ms | planar_gate_up_swiglu_1pass(BF16)={swiglu_ms:.3}ms (-{:.1}%)",
                (base_gu_ms - swiglu_ms) / base_gu_ms * 100.0
            );
        }

        // 3. 2K-chunk (`M = 2048`) Q8G64: baseline (`f32_to_f16 + q8_matmul_tensor_f16` & `RawF16 + q8_matmul_tensor_f16`)
        //    vs planar `q8_planar_matmul_tensor_bf16a_m128` AND zero-SRAM `q8_matmul_tensor_w8a8` / `q8_planar_matmul_tensor_w8a8`!
        for &(n, k) in &[
            (4096usize, 4096usize),
            (256, 4096), // HC down projection (`[hc_lowrank + hc_count, hc * H]`)
            (4096, 256), // HC up projection (`[hc * H, hc_lowrank]`)
        ] {
            let groups = k / 64;
            let p_bytes = n * k;
            let sb_bytes = n * groups * 2;
            let slot_bytes = p_bytes + 2 * sb_bytes;
            let ring_len = (RING_TARGET_BYTES / slot_bytes).clamp(8, 256);

            let mut row_ring = Vec::with_capacity(ring_len);
            let mut planar_ring: Vec<PlanarQ8Weight> = Vec::with_capacity(ring_len);
            for i in 0..ring_len {
                let p = device
                    .buffer_from_bytes(&make_prng_bytes(p_bytes, 0x8000 + i as u64))
                    .unwrap();
                let s = device
                    .buffer_from_bytes(&make_bf16_scales(n * groups))
                    .unwrap();
                let b = device
                    .buffer_from_bytes(&make_bf16_scales(n * groups))
                    .unwrap();
                let pl = repack_q8_to_planar(&device, n, k, 64, &p, &s, &b).unwrap();
                row_ring.push((p, s, b));
                planar_ring.push(pl);
            }

            let out_f32 = device.buffer(M * n * 4).unwrap();
            let out_bf16 = device.buffer(M * n * 2).unwrap();
            let x_f32_sub = x_f32_buf.byte_slice(0, M * k * 4).unwrap();
            let x_bf16 =
                RawBf16Act::new(x_bf16_buf.byte_slice(0, M * k * 2).unwrap(), M, M, k).unwrap();
            let x_f16 =
                RawF16Act::new(x_f16_scratch.byte_slice(0, M * k * 2).unwrap(), M, M, k).unwrap();
            let codes_sub = w8_codes.byte_slice(0, w4a8_codes_bytes(M, k)).unwrap();
            let scales_sub = w8_scales.byte_slice(0, w4a8_scales_bytes(M, k)).unwrap();
            let scratch_f16 = LinearScratch::new().with_activation(Some(&x_f16_scratch));

            let (base_f32_tot, _) = time_median_ms(3, 9, &|enc| {
                for (p, s, b) in &row_ring {
                    encode_linear(
                        enc,
                        LinearParams::f32_out(M, n, k),
                        &x_f32_sub,
                        LinearWeight::Q8G64 {
                            packed: p,
                            scales: s,
                            biases: b,
                        },
                        &out_f32,
                        scratch_f16,
                    )
                    .unwrap();
                }
            });
            let (base_f16_tot, _) = time_median_ms(3, 9, &|enc| {
                for (p, s, b) in &row_ring {
                    encode_q8_matmul_tensor_f16_fast_typed(enc, n, &x_f16, p, s, b, &out_f32)
                        .unwrap();
                }
            });
            let (planar_bf16_tot, _) = time_median_ms(3, 9, &|enc| {
                for pl in &planar_ring {
                    encode_q8_planar_matmul_bf16a_typed(enc, &x_bf16, pl, &out_bf16, n, true)
                        .unwrap();
                }
            });
            let (w8a8_row_tot, _) = time_median_ms(3, 9, &|enc| {
                for (p, s, b) in &row_ring {
                    let act =
                        encode_bf16_to_i8_g64_typed(enc, &x_bf16, &codes_sub, &scales_sub).unwrap();
                    encode_q8_matmul_tensor_w8a8_typed(enc, &act, n, k, p, s, b, &out_bf16, true)
                        .unwrap();
                }
            });
            let (w8a8_planar_tot, _) = time_median_ms(3, 9, &|enc| {
                for pl in &planar_ring {
                    let act =
                        encode_bf16_to_i8_g64_typed(enc, &x_bf16, &codes_sub, &scales_sub).unwrap();
                    encode_q8_planar_matmul_tensor_w8a8_typed(enc, &act, pl, &out_bf16, n, true)
                        .unwrap();
                }
            });

            let base_f32_ms = base_f32_tot / ring_len as f64;
            let base_f16_ms = base_f16_tot / ring_len as f64;
            let pl_bf16_ms = planar_bf16_tot / ring_len as f64;
            let w8_row_ms = w8a8_row_tot / ring_len as f64;
            let w8_pl_ms = w8a8_planar_tot / ring_len as f64;
            let best_ms = w8_pl_ms.min(w8_row_ms).min(pl_bf16_ms);
            let red_vs_f32 = (base_f32_ms - best_ms) / base_f32_ms * 100.0;
            let red_vs_f16 = (base_f16_ms - best_ms) / base_f16_ms * 100.0;
            let tflops = (2.0 * M as f64 * n as f64 * k as f64 / 1e12) / (best_ms / 1e3);
            println!(
                "[2K Q8G64 M={M} {n}x{k}] base(F32->F16+rowQ8->F32)={base_f32_ms:.3}ms | base(RawF16+rowQ8->F32)={base_f16_ms:.3}ms | planar(RawBf16->BF16)={pl_bf16_ms:.3}ms | w8a8_row(BF16->I8->BF16)={w8_row_ms:.3}ms | w8a8_planar(BF16->I8->BF16)={w8_pl_ms:.3}ms (best={best_ms:.3}ms, {tflops:.2} TFLOPS, -{red_vs_f32:.1}% vs F32, -{red_vs_f16:.1}% vs RawF16)"
            );
        }

        // 4. `H = 2048` mixed 4-leg recurrence `qkv|z|b|a` (`[6144, 2048] Q6 | [4096, 2048] Q6 | [32, 2048] BF16 | [32, 2048] BF16`)
        //    and shared expert `gate|up` (`[512, 2048] Q6 | [512, 2048] Q6`) at M = 2048:
        {
            let bf16_kernels =
                required_linear_kernels(&[WeightFormat::Q6G64, WeightFormat::Bf16], tier, true);
            let dev_q6_bf16 = Device::open(&bf16_kernels).unwrap();
            let k = 2048usize;
            let groups = k / 64;
            let x_f32_2k = dev_q6_bf16
                .buffer_from_bytes(&vec![0x3Cu8; M * k * 4])
                .unwrap();
            let x_bf16_2k = dev_q6_bf16
                .buffer_from_bytes(&make_bf16_scales(M * k))
                .unwrap();
            let act_scratch_2k = dev_q6_bf16.buffer(M * k * 2).unwrap();
            let codes_2k = dev_q6_bf16.buffer(w4a8_codes_bytes(M, k)).unwrap();
            let scales_2k = dev_q6_bf16.buffer(w4a8_scales_bytes(M, k)).unwrap();
            let scratch_2k = LinearScratch::new().with_activation(Some(&act_scratch_2k));
            let raw_bf16_2k = RawBf16Act::new(x_bf16_2k.clone(), M, M, k).unwrap();

            let time_dev = |warmup: usize, samples: usize, f: &dyn Fn(&Encoder<'_>)| -> f64 {
                for _ in 0..warmup {
                    let enc = dev_q6_bf16.encode_plain().unwrap();
                    f(&enc);
                    enc.finish().unwrap();
                }
                let mut ms = Vec::with_capacity(samples);
                for _ in 0..samples {
                    let enc = dev_q6_bf16.encode_plain().unwrap();
                    f(&enc);
                    let t = enc.finish_timed().unwrap();
                    ms.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
                }
                ms.sort_by(|a, b| a.total_cmp(b));
                ms[samples / 2]
            };

            // Shared expert gate|up [512, 2048] x 2 (32 layers)
            let sh_n = 512usize;
            let sh_ring = 30usize;
            let mut sh_row = Vec::with_capacity(sh_ring);
            let mut sh_pl = Vec::with_capacity(sh_ring);
            for i in 0..sh_ring {
                let mk = |salt: u64| {
                    let p = dev_q6_bf16
                        .buffer_from_bytes(&make_prng_bytes(
                            sh_n * (k / 4) * 3,
                            0x9100 + i as u64 * 3 + salt,
                        ))
                        .unwrap();
                    let s = dev_q6_bf16
                        .buffer_from_bytes(&make_bf16_scales(sh_n * groups))
                        .unwrap();
                    let b = dev_q6_bf16
                        .buffer_from_bytes(&make_bf16_scales(sh_n * groups))
                        .unwrap();
                    let pl = repack_q6_to_planar(&dev_q6_bf16, sh_n, k, 64, &p, &s, &b).unwrap();
                    ((p, s, b), PlanarAffineWeight::Q6(pl))
                };
                let (rg, pg) = mk(1);
                let (ru, pu) = mk(2);
                sh_row.push((rg, ru));
                sh_pl.push((pg, pu));
            }
            let out_sh_g = dev_q6_bf16.buffer(M * sh_n * 4).unwrap();
            let out_sh_u = dev_q6_bf16.buffer(M * sh_n * 4).unwrap();
            let out_sh_sw = dev_q6_bf16.buffer(M * sh_n * 2).unwrap();
            let base_sh_ms = time_dev(3, 9, &|enc| {
                for (g, u) in &sh_row {
                    encode_linear(
                        enc,
                        LinearParams::f32_out(M, sh_n, k),
                        &x_f32_2k,
                        LinearWeight::Q6G64 {
                            packed: &g.0,
                            scales: &g.1,
                            biases: &g.2,
                        },
                        &out_sh_g,
                        scratch_2k,
                    )
                    .unwrap();
                    encode_linear(
                        enc,
                        LinearParams::f32_out(M, sh_n, k),
                        &x_f32_2k,
                        LinearWeight::Q6G64 {
                            packed: &u.0,
                            scales: &u.1,
                            biases: &u.2,
                        },
                        &out_sh_u,
                        scratch_2k,
                    )
                    .unwrap();
                }
            }) / sh_ring as f64;
            let fused_sh_ms = time_dev(3, 9, &|enc| {
                for (g, u) in &sh_pl {
                    encode_planar_gate_up_swiglu_bf16a_typed(
                        enc,
                        &raw_bf16_2k,
                        g,
                        u,
                        &out_sh_sw,
                        sh_n,
                        true,
                    )
                    .unwrap();
                }
            }) / sh_ring as f64;
            println!(
                "[2K Q6G64 SHARED GATE|UP+SwiGLU M={M} (512+512)x{k}] base_2x_linear={base_sh_ms:.3}ms | planar_gate_up_swiglu_1pass(BF16)={fused_sh_ms:.3}ms (-{:.1}%)",
                (base_sh_ms - fused_sh_ms) / base_sh_ms * 100.0
            );

            // GDN 4-leg `qkv|z|b|a` ([6144, 2048] Q6 | [4096, 2048] Q6 | [32, 2048] BF16 | [32, 2048] BF16) across 16 cold layers
            let gdn_ring = 16usize;
            let mut gdn_row = Vec::with_capacity(gdn_ring);
            let mut gdn_pl = Vec::with_capacity(gdn_ring);
            for i in 0..gdn_ring {
                let mk6 = |n: usize, salt: u64| {
                    let p = dev_q6_bf16
                        .buffer_from_bytes(&make_prng_bytes(
                            n * (k / 4) * 3,
                            0x9400 + i as u64 * 5 + salt,
                        ))
                        .unwrap();
                    let s = dev_q6_bf16
                        .buffer_from_bytes(&make_bf16_scales(n * groups))
                        .unwrap();
                    let b = dev_q6_bf16
                        .buffer_from_bytes(&make_bf16_scales(n * groups))
                        .unwrap();
                    let pl = repack_q6_to_planar(&dev_q6_bf16, n, k, 64, &p, &s, &b).unwrap();
                    ((p, s, b), pl)
                };
                let (rqkv, pqkv) = mk6(6144, 1);
                let (rz, pz) = mk6(4096, 2);
                let wb = dev_q6_bf16
                    .buffer_from_bytes(&make_bf16_scales(32 * k))
                    .unwrap();
                let wa = dev_q6_bf16
                    .buffer_from_bytes(&make_bf16_scales(32 * k))
                    .unwrap();
                gdn_row.push((rqkv, rz, wb.clone(), wa.clone()));
                gdn_pl.push((pqkv, pz, wb, wa));
            }
            let out_qkv_f32 = dev_q6_bf16.buffer(M * 6144 * 4).unwrap();
            let out_z_f32 = dev_q6_bf16.buffer(M * 4096 * 4).unwrap();
            let out_b_f32 = dev_q6_bf16.buffer(M * 32 * 4).unwrap();
            let out_a_f32 = dev_q6_bf16.buffer(M * 32 * 4).unwrap();
            let out_qkv_bf16 = dev_q6_bf16.buffer(M * 6144 * 2).unwrap();
            let out_z_bf16 = dev_q6_bf16.buffer(M * 4096 * 2).unwrap();
            let out_b_bf16 = dev_q6_bf16.buffer(M * 32 * 2).unwrap();
            let out_a_bf16 = dev_q6_bf16.buffer(M * 32 * 2).unwrap();

            let base_gdn_ms = time_dev(2, 7, &|enc| {
                for (qkv, z, wb, wa) in &gdn_row {
                    encode_linear(
                        enc,
                        LinearParams::f32_out(M, 6144, k),
                        &x_f32_2k,
                        LinearWeight::Q6G64 {
                            packed: &qkv.0,
                            scales: &qkv.1,
                            biases: &qkv.2,
                        },
                        &out_qkv_f32,
                        scratch_2k,
                    )
                    .unwrap();
                    encode_linear(
                        enc,
                        LinearParams::f32_out(M, 4096, k),
                        &x_f32_2k,
                        LinearWeight::Q6G64 {
                            packed: &z.0,
                            scales: &z.1,
                            biases: &z.2,
                        },
                        &out_z_f32,
                        scratch_2k,
                    )
                    .unwrap();
                    encode_linear(
                        enc,
                        LinearParams::f32_out(M, 32, k),
                        &x_f32_2k,
                        LinearWeight::Bf16 { weight: wb },
                        &out_b_f32,
                        scratch_2k,
                    )
                    .unwrap();
                    encode_linear(
                        enc,
                        LinearParams::f32_out(M, 32, k),
                        &x_f32_2k,
                        LinearWeight::Bf16 { weight: wa },
                        &out_a_f32,
                        scratch_2k,
                    )
                    .unwrap();
                }
            }) / gdn_ring as f64;
            let fused_gdn_bf16_ms = time_dev(2, 7, &|enc| {
                for (pqkv, pz, wb, wa) in &gdn_pl {
                    let legs = [
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarQ6(pqkv),
                            &out_qkv_bf16,
                        ),
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarQ6(pz),
                            &out_z_bf16,
                        ),
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::DenseBf16 {
                                weight: wb,
                                out_features: 32,
                                in_features: k,
                            },
                            &out_b_bf16,
                        ),
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::DenseBf16 {
                                weight: wa,
                                out_features: 32,
                                in_features: k,
                            },
                            &out_a_bf16,
                        ),
                    ];
                    encode_planar_siblings_bf16a_typed(enc, &raw_bf16_2k, &legs, true).unwrap();
                }
            }) / gdn_ring as f64;
            let fused_gdn_w6a8_ms = time_dev(2, 7, &|enc| {
                for (pqkv, pz, wb, wa) in &gdn_pl {
                    let act_i8 =
                        encode_bf16_to_i8_g64_typed(enc, &raw_bf16_2k, &codes_2k, &scales_2k)
                            .unwrap();
                    encode_q6_planar_matmul_tensor_w6a8_typed(
                        enc,
                        &act_i8,
                        pqkv,
                        &out_qkv_bf16,
                        6144,
                        true,
                    )
                    .unwrap();
                    encode_q6_planar_matmul_tensor_w6a8_typed(
                        enc,
                        &act_i8,
                        pz,
                        &out_z_bf16,
                        4096,
                        true,
                    )
                    .unwrap();
                    let ab_legs = [
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::DenseBf16 {
                                weight: wb,
                                out_features: 32,
                                in_features: k,
                            },
                            &out_b_bf16,
                        ),
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::DenseBf16 {
                                weight: wa,
                                out_features: 32,
                                in_features: k,
                            },
                            &out_a_bf16,
                        ),
                    ];
                    encode_planar_siblings_bf16a_typed(enc, &raw_bf16_2k, &ab_legs, true).unwrap();
                }
            }) / gdn_ring as f64;
            println!(
                "[2K Q6G64+BF16 GDN qkv|z|b|a M={M} (6144|4096|32|32)x{k}] base_4x_linear={base_gdn_ms:.3}ms | planar_sibling_1disp(BF16)={fused_gdn_bf16_ms:.3}ms (-{:.1}%) | planar_w6a8+ab_sibling={fused_gdn_w6a8_ms:.3}ms (-{:.1}%)",
                (base_gdn_ms - fused_gdn_bf16_ms) / base_gdn_ms * 100.0,
                (base_gdn_ms - fused_gdn_w6a8_ms) / base_gdn_ms * 100.0,
            );
        }
    }

    #[test]
    fn planar_m16_q6_q8_and_siblings_parity() {
        use crate::nn::quant_tensor::{
            encode_planar_siblings_bf16a_m16_typed, encode_planar_siblings_f16a_m16_typed,
            encode_q6_planar_matmul_bf16a_m16_typed, encode_q6_planar_matmul_f16a_m16_typed,
            encode_q8_planar_matmul_bf16a_m16_typed, encode_q8_planar_matmul_f16a_m16_typed,
            repack_q6_to_planar, repack_q8_to_planar, PlanarM16Schedule, PlanarSiblingLeg,
            PlanarSiblingWeight,
        };
        use crate::nn::{encode_f32_to_bf16_into, encode_f32_to_f16_into};

        let probe = Device::open(&[]).expect("open Metal device");
        let tier = HardwareTier::from_device(&probe);
        if tier != HardwareTier::TensorOps {
            return;
        }
        drop(probe);

        let kernels = required_linear_kernels(
            &[WeightFormat::Q6G64, WeightFormat::Q8G64, WeightFormat::Bf16],
            tier,
            false,
        );
        let device = Device::open(&kernels).expect("compile planar M16 pipelines");

        let k = 256usize;
        let n_q6 = 96usize;
        let n_q8 = 64usize;
        let n_bf16 = 32usize;
        let max_m = 32usize;

        let x_f32: Vec<f32> = (0..max_m * k)
            .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let make_q6 = |n: usize, seed: usize| {
            let packed_words = n * (k / 64) * 12;
            let packed: Vec<u32> = (0..packed_words)
                .map(|i| (i.wrapping_mul(2654435761) ^ seed) as u32)
                .collect();
            let sb_len = n * (k / 64);
            let scales: Vec<u16> = (0..sb_len)
                .map(|i| (((0.01 + ((i + seed) % 7) as f32 * 0.002).to_bits()) >> 16) as u16)
                .collect();
            let biases: Vec<u16> = (0..sb_len)
                .map(|i| (((-0.3 + ((i + seed) % 5) as f32 * 0.05).to_bits()) >> 16) as u16)
                .collect();
            let p_bytes: Vec<u8> = packed.iter().flat_map(|w| w.to_le_bytes()).collect();
            let s_bytes: Vec<u8> = scales.iter().flat_map(|w| w.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = biases.iter().flat_map(|w| w.to_le_bytes()).collect();
            let pb = device.buffer_from_bytes(&p_bytes).unwrap();
            let sb = device.buffer_from_bytes(&s_bytes).unwrap();
            let bb = device.buffer_from_bytes(&b_bytes).unwrap();
            let pl = repack_q6_to_planar(&device, n, k, 64, &pb, &sb, &bb).unwrap();
            (pb, sb, bb, pl)
        };
        let make_q8 = |n: usize, seed: usize| {
            let packed_words = n * (k / 64) * 16;
            let packed: Vec<u32> = (0..packed_words)
                .map(|i| (i.wrapping_mul(2246822519) ^ seed) as u32)
                .collect();
            let sb_len = n * (k / 64);
            let scales: Vec<u16> = (0..sb_len)
                .map(|i| (((0.004 + ((i + seed) % 7) as f32 * 0.001).to_bits()) >> 16) as u16)
                .collect();
            let biases: Vec<u16> = (0..sb_len)
                .map(|i| (((-0.4 + ((i + seed) % 5) as f32 * 0.04).to_bits()) >> 16) as u16)
                .collect();
            let p_bytes: Vec<u8> = packed.iter().flat_map(|w| w.to_le_bytes()).collect();
            let s_bytes: Vec<u8> = scales.iter().flat_map(|w| w.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = biases.iter().flat_map(|w| w.to_le_bytes()).collect();
            let pb = device.buffer_from_bytes(&p_bytes).unwrap();
            let sb = device.buffer_from_bytes(&s_bytes).unwrap();
            let bb = device.buffer_from_bytes(&b_bytes).unwrap();
            let pl = repack_q8_to_planar(&device, n, k, 64, &pb, &sb, &bb).unwrap();
            (pb, sb, bb, pl)
        };

        let (q6_p, q6_s, q6_b, q6_pl) = make_q6(n_q6, 17);
        let (q8_p, q8_s, q8_b, q8_pl) = make_q8(n_q8, 31);
        let bf16_w_u16: Vec<u16> = (0..n_bf16 * k)
            .map(|i| (((((i * 13 + 7) % 61) as f32 - 30.0) * 0.015).to_bits() >> 16) as u16)
            .collect();
        let bf16_w_bytes: Vec<u8> = bf16_w_u16.iter().flat_map(|w| w.to_le_bytes()).collect();
        let bf16_w = device.buffer_from_bytes(&bf16_w_bytes).unwrap();

        let x_f32_bytes: Vec<u8> = x_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_f32_buf = device.buffer_from_bytes(&x_f32_bytes).unwrap();
        let f16_scratch = device.buffer(64 * k * 2).unwrap();
        let linear_scratch_act = device.buffer(64 * k * 2).unwrap();
        let bf16_scratch = device.buffer(64 * k * 2).unwrap();
        let row_sums_scratch = device.buffer(64 * (k / 64) * 4).unwrap();

        for &m in &[2usize, 8, 16, 24, 32] {
            let x_view = device.buffer_view(&x_f32_buf, 0, m * k * 4).unwrap();
            let ref_q6 = device.buffer(m * n_q6 * 4).unwrap();
            let ref_q8 = device.buffer(m * n_q8 * 4).unwrap();
            let ref_bf16 = device.buffer(m * n_bf16 * 4).unwrap();

            let enc = device.encode_plain().unwrap();
            let raw_f16 = encode_f32_to_f16_into(&enc, &x_view, &f16_scratch, m, k).unwrap();
            let raw_bf16 = encode_f32_to_bf16_into(&enc, &x_view, &bf16_scratch, m, k).unwrap();
            let scratch = LinearScratch::new()
                .with_activation(Some(&linear_scratch_act))
                .with_skinny_row_sums(Some(&row_sums_scratch));
            encode_linear_typed(
                &enc,
                LinearParams::f32_out(m, n_q6, k),
                LinearInput::RawF16(raw_f16.clone()),
                LinearWeight::Q6G64 {
                    packed: &q6_p,
                    scales: &q6_s,
                    biases: &q6_b,
                },
                &ref_q6,
                scratch,
            )
            .unwrap();
            encode_linear_typed(
                &enc,
                LinearParams::f32_out(m, n_q8, k),
                LinearInput::RawF16(raw_f16.clone()),
                LinearWeight::Q8G64 {
                    packed: &q8_p,
                    scales: &q8_s,
                    biases: &q8_b,
                },
                &ref_q8,
                scratch,
            )
            .unwrap();
            encode_linear_typed(
                &enc,
                LinearParams::f32_out(m, n_bf16, k),
                LinearInput::F32(F32Act::new(x_view.clone(), m, k).unwrap()),
                LinearWeight::Bf16 { weight: &bf16_w },
                &ref_bf16,
                scratch,
            )
            .unwrap();
            enc.finish().unwrap();

            let want_q6 = ref_q6.read_f32().unwrap();
            let want_q8 = ref_q8.read_f32().unwrap();
            let want_bf16 = ref_bf16.read_f32().unwrap();

            for sched in [
                PlanarM16Schedule::Sk4M16,
                PlanarM16Schedule::Sk8M16,
                PlanarM16Schedule::Sk4R32,
                PlanarM16Schedule::Sk8R32,
            ] {
                let out_q6 = device.buffer(m * n_q6 * 4).unwrap();
                let out_q8 = device.buffer(m * n_q8 * 4).unwrap();
                let sib_q6 = device.buffer(m * n_q6 * 4).unwrap();
                let sib_q8 = device.buffer(m * n_q8 * 4).unwrap();
                let sib_bf16 = device.buffer(m * n_bf16 * 4).unwrap();
                let enc2 = device.encode_plain().unwrap();
                encode_q6_planar_matmul_f16a_m16_typed(
                    &enc2, &raw_f16, &q6_pl, &out_q6, n_q6, false, sched,
                )
                .unwrap();
                encode_q8_planar_matmul_f16a_m16_typed(
                    &enc2, &raw_f16, &q8_pl, &out_q8, n_q8, false, sched,
                )
                .unwrap();
                encode_planar_siblings_f16a_m16_typed(
                    &enc2,
                    &raw_f16,
                    &[
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarQ6(&q6_pl),
                            &sib_q6,
                        ),
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarQ8(&q8_pl),
                            &sib_q8,
                        ),
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::DenseBf16 {
                                weight: &bf16_w,
                                out_features: n_bf16,
                                in_features: k,
                            },
                            &sib_bf16,
                        ),
                    ],
                    false,
                    sched,
                )
                .unwrap();
                enc2.finish().unwrap();

                let check = |label: &str, got: &[f32], want: &[f32], tol: f32| {
                    let mut max_abs = 0.0f32;
                    for (g, w) in got.iter().zip(want.iter()) {
                        max_abs = max_abs.max((g - w).abs());
                    }
                    assert!(
                        max_abs <= tol,
                        "{label} M={m} sched={sched:?}: max_abs={max_abs} > {tol}"
                    );
                };
                check(
                    "q6_planar_f16a",
                    &out_q6.read_f32().unwrap(),
                    &want_q6,
                    1e-3,
                );
                check(
                    "q8_planar_f16a",
                    &out_q8.read_f32().unwrap(),
                    &want_q8,
                    1e-3,
                );
                check("sib_q6_f16a", &sib_q6.read_f32().unwrap(), &want_q6, 1e-3);
                check("sib_q8_f16a", &sib_q8.read_f32().unwrap(), &want_q8, 1e-3);
                check(
                    "sib_bf16_f16a",
                    &sib_bf16.read_f32().unwrap(),
                    &want_bf16,
                    1e-2,
                );
            }

            // Also check RawBf16Act M16 single + sibling parity.
            let out_q6_b = device.buffer(m * n_q6 * 4).unwrap();
            let out_q8_b = device.buffer(m * n_q8 * 4).unwrap();
            let sib_q6_b = device.buffer(m * n_q6 * 4).unwrap();
            let sib_q8_b = device.buffer(m * n_q8 * 4).unwrap();
            let enc3 = device.encode_plain().unwrap();
            encode_q6_planar_matmul_bf16a_m16_typed(
                &enc3, &raw_bf16, &q6_pl, &out_q6_b, n_q6, false,
            )
            .unwrap();
            encode_q8_planar_matmul_bf16a_m16_typed(
                &enc3, &raw_bf16, &q8_pl, &out_q8_b, n_q8, false,
            )
            .unwrap();
            encode_planar_siblings_bf16a_m16_typed(
                &enc3,
                &raw_bf16,
                &[
                    PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarQ6(&q6_pl), &sib_q6_b),
                    PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarQ8(&q8_pl), &sib_q8_b),
                ],
                false,
            )
            .unwrap();
            enc3.finish().unwrap();
            for (g, w) in out_q6_b
                .read_f32()
                .unwrap()
                .iter()
                .zip(sib_q6_b.read_f32().unwrap().iter())
            {
                assert!((g - w).abs() <= 1e-5, "bf16a q6 single vs sibling mismatch");
            }
            for (g, w) in out_q8_b
                .read_f32()
                .unwrap()
                .iter()
                .zip(sib_q8_b.read_f32().unwrap().iter())
            {
                assert!((g - w).abs() <= 1e-5, "bf16a q8 single vs sibling mismatch");
            }
        }
    }

    #[test]
    #[ignore = "GPU microbenchmark; run with cargo test --release -p metal --lib bench_planar_m16_q6_q8_verify -- --ignored --nocapture"]
    fn bench_planar_m16_q6_q8_verify() {
        use crate::nn::activation::RawF16Act;
        use crate::nn::quant_tensor::{
            encode_planar_siblings_f16a_m16_typed, encode_q6_planar_matmul_f16a_m16_typed,
            encode_q8_planar_matmul_f16a_m16_typed, repack_q6_to_planar, repack_q8_to_planar,
            PlanarM16Schedule, PlanarQ6Weight, PlanarQ8Weight, PlanarSiblingLeg,
            PlanarSiblingWeight,
        };

        let probe = Device::open(&[]).expect("open Metal device");
        let tier = HardwareTier::from_device(&probe);
        if tier != HardwareTier::TensorOps {
            return;
        }
        drop(probe);

        let kernels =
            required_linear_kernels(&[WeightFormat::Q6G64, WeightFormat::Q8G64], tier, false);
        let device = Device::open(&kernels).expect("compile planar M16 bench pipelines");

        const RING_TARGET_BYTES: usize = 200_000_000;
        let make_prng_bytes = |len: usize, seed: u64| -> Vec<u8> {
            let mut out = vec![0u8; len];
            let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
            for chunk in out.chunks_mut(8) {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let w = s.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
                chunk.copy_from_slice(&w[..chunk.len()]);
            }
            out
        };
        let make_bf16_scales = |count: usize| -> Vec<u8> {
            let bits = (0.015625f32.to_bits() >> 16) as u16;
            std::iter::repeat_n(bits, count)
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };
        let time_median_us = |warmup: usize, samples: usize, f: &dyn Fn(&Encoder<'_>)| -> f64 {
            for _ in 0..warmup {
                let enc = device.encode_plain().unwrap();
                f(&enc);
                enc.finish().unwrap();
            }
            let mut us = Vec::with_capacity(samples);
            for _ in 0..samples {
                let enc = device.encode_plain().unwrap();
                f(&enc);
                let t = enc.finish_timed().unwrap();
                us.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1_000_000.0);
            }
            us.sort_by(|a, b| a.total_cmp(b));
            us[samples / 2]
        };

        let max_k = 4096usize;
        let x_f16_buf = device
            .buffer_from_bytes(&make_prng_bytes(64 * max_k * 2, 1))
            .unwrap();
        let row_sums_scratch = device.buffer(64 * (max_k / 64) * 4).unwrap();
        let scratch = LinearScratch::new()
            .with_activation(Some(&x_f16_buf))
            .with_skinny_row_sums(Some(&row_sums_scratch));

        println!("\n=== MAX THREADS / TG (OCCUPANCY) ===");
        for kname in [
            Q6_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
            Q6_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
            Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
            Q6_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
            Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
            Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
            Q8_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
            Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
            PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
            PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
            PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
        ] {
            println!(
                "  {kname:<52} max_tg={:?}",
                device.max_threads_per_threadgroup(kname)
            );
        }
        println!("\n=== SINGLE Q6G64 / Q8G64 COLD-DRAM VERIFY BENCH (M5 Max) ===");
        let shapes: &[(&str, bool, usize, usize)] = &[
            ("Q6 6144x2048 (GDN qkv)", true, 6144, 2048),
            ("Q6 4096x2048 (GDN z / QSA q)", true, 4096, 2048),
            ("Q6 2048x4096 (GDN out / QSA o)", true, 2048, 4096),
            ("Q6 2048x512  (shared down)", true, 2048, 512),
            ("Q6 512x2048  (QSA k/v/idx_q)", true, 512, 2048),
            ("Q6 32x2048   (GDN a/b)", true, 32, 2048),
            ("Q8 4096x2048", false, 4096, 2048),
            ("Q8 2048x4096", false, 2048, 4096),
            ("Q8 512x2048", false, 512, 2048),
            ("Q8 32x2048", false, 32, 2048),
        ];

        for &(label, is_q6, n, k) in shapes {
            let weight_bytes = if is_q6 { n * (k / 64) * 12 * 4 } else { n * k };
            let ring_len = (RING_TARGET_BYTES / weight_bytes.max(1)).clamp(6, 48);
            let mut row_ring = Vec::with_capacity(ring_len);
            let mut pl6_ring: Vec<PlanarQ6Weight> = Vec::new();
            let mut pl8_ring: Vec<PlanarQ8Weight> = Vec::new();
            for r in 0..ring_len {
                let p = device
                    .buffer_from_bytes(&make_prng_bytes(weight_bytes, (r + 1) as u64 * 17))
                    .unwrap();
                let s = device
                    .buffer_from_bytes(&make_bf16_scales(n * (k / 64)))
                    .unwrap();
                let b = device
                    .buffer_from_bytes(&make_bf16_scales(n * (k / 64)))
                    .unwrap();
                if is_q6 {
                    pl6_ring.push(repack_q6_to_planar(&device, n, k, 64, &p, &s, &b).unwrap());
                } else {
                    pl8_ring.push(repack_q8_to_planar(&device, n, k, 64, &p, &s, &b).unwrap());
                }
                row_ring.push((p, s, b));
            }
            let out = device.buffer(64 * n * 4).unwrap();
            for &m in &[2usize, 8, 16, 24, 32] {
                let padded = q4_tensor_padded_rows(m);
                let x_act = RawF16Act::new(
                    device.buffer_view(&x_f16_buf, 0, padded * k * 2).unwrap(),
                    m,
                    padded,
                    k,
                )
                .unwrap();
                let base_us = time_median_us(2, 7, &|enc| {
                    for (p, s, b) in &row_ring {
                        let w = if is_q6 {
                            LinearWeight::Q6G64 {
                                packed: p,
                                scales: s,
                                biases: b,
                            }
                        } else {
                            LinearWeight::Q8G64 {
                                packed: p,
                                scales: s,
                                biases: b,
                            }
                        };
                        encode_linear_typed(
                            enc,
                            LinearParams::f32_out(m, n, k),
                            LinearInput::RawF16(x_act.clone()),
                            w,
                            &out,
                            scratch,
                        )
                        .unwrap();
                    }
                }) / ring_len as f64;

                let run_pl = |sched: PlanarM16Schedule| {
                    time_median_us(2, 7, &|enc| {
                        if is_q6 {
                            for pl in &pl6_ring {
                                encode_q6_planar_matmul_f16a_m16_typed(
                                    enc, &x_act, pl, &out, n, false, sched,
                                )
                                .unwrap();
                            }
                        } else {
                            for pl in &pl8_ring {
                                encode_q8_planar_matmul_f16a_m16_typed(
                                    enc, &x_act, pl, &out, n, false, sched,
                                )
                                .unwrap();
                            }
                        }
                    }) / ring_len as f64
                };
                let sk4_us = run_pl(PlanarM16Schedule::Sk4M16);
                let sk8_us = run_pl(PlanarM16Schedule::Sk8M16);
                let r32_us = run_pl(PlanarM16Schedule::Sk4R32);
                let best = sk4_us.min(sk8_us).min(r32_us);
                println!(
                    "{label:<32} M={m:2} | row_major={base_us:6.2}us | sk4_m16={sk4_us:6.2}us | sk8_m16={sk8_us:6.2}us | sk4_r32={r32_us:6.2}us | best={:+.1}%",
                    (best - base_us) / base_us * 100.0
                );
            }
        }

        println!("\n=== SIBLING-FUSED COLD-DRAM VERIFY BENCH (M5 Max) ===");
        let sib_groups: &[(&str, usize, &[usize])] = &[
            ("GDN qkv|z|a|b (Q6)", 2048, &[6144, 4096, 32, 32]),
            ("QSA q|k|v|idx_k (Q6)", 2048, &[4096, 512, 512, 128]),
        ];
        for &(label, k, outs) in sib_groups {
            let group_bytes: usize = outs.iter().map(|&n| n * (k / 64) * 12 * 4).sum();
            let ring_len = (RING_TARGET_BYTES / group_bytes).clamp(4, 16);
            let mut ring_row = Vec::with_capacity(ring_len);
            let mut ring_pl = Vec::with_capacity(ring_len);
            for r in 0..ring_len {
                let mut rows_w = Vec::new();
                let mut pls_w = Vec::new();
                for (li, &n) in outs.iter().enumerate() {
                    let wb = n * (k / 64) * 12 * 4;
                    let p = device
                        .buffer_from_bytes(&make_prng_bytes(wb, ((r * 8 + li + 1) as u64) * 29))
                        .unwrap();
                    let s = device
                        .buffer_from_bytes(&make_bf16_scales(n * (k / 64)))
                        .unwrap();
                    let b = device
                        .buffer_from_bytes(&make_bf16_scales(n * (k / 64)))
                        .unwrap();
                    pls_w.push(repack_q6_to_planar(&device, n, k, 64, &p, &s, &b).unwrap());
                    rows_w.push((n, p, s, b));
                }
                ring_row.push(rows_w);
                ring_pl.push(pls_w);
            }
            let out_bufs: Vec<Buffer> = outs
                .iter()
                .map(|&n| device.buffer(64 * n * 4).unwrap())
                .collect();

            for &m in &[2usize, 8, 16, 24, 32] {
                let padded = q4_tensor_padded_rows(m);
                let x_act = RawF16Act::new(
                    device.buffer_view(&x_f16_buf, 0, padded * k * 2).unwrap(),
                    m,
                    padded,
                    k,
                )
                .unwrap();
                let base_conc_us = time_median_us(2, 7, &|enc| {
                    for grp in &ring_row {
                        enc.with_concurrent(|| {
                            for (li, (n, p, s, b)) in grp.iter().enumerate() {
                                encode_linear_typed(
                                    enc,
                                    LinearParams::f32_out(m, *n, k),
                                    LinearInput::RawF16(x_act.clone()),
                                    LinearWeight::Q6G64 {
                                        packed: p,
                                        scales: s,
                                        biases: b,
                                    },
                                    &out_bufs[li],
                                    scratch,
                                )?;
                            }
                            Ok(())
                        })
                        .unwrap();
                    }
                }) / ring_len as f64;

                let run_sib = |sched: PlanarM16Schedule| {
                    time_median_us(2, 7, &|enc| {
                        for grp in &ring_pl {
                            let legs: Vec<PlanarSiblingLeg<'_>> = grp
                                .iter()
                                .enumerate()
                                .map(|(li, pl)| {
                                    PlanarSiblingLeg::contiguous(
                                        PlanarSiblingWeight::PlanarQ6(pl),
                                        &out_bufs[li],
                                    )
                                })
                                .collect();
                            encode_planar_siblings_f16a_m16_typed(enc, &x_act, &legs, false, sched)
                                .unwrap();
                        }
                    }) / ring_len as f64
                };
                let sk4_us = run_sib(PlanarM16Schedule::Sk4M16);
                let sk8_us = run_sib(PlanarM16Schedule::Sk8M16);
                let r32_us = run_sib(PlanarM16Schedule::Sk4R32);
                let best = sk4_us.min(sk8_us).min(r32_us);
                println!(
                    "{label:<32} M={m:2} | row_conc={base_conc_us:6.2}us | sib_sk4={sk4_us:6.2}us | sib_sk8={sk8_us:6.2}us | sib_sk4r32={r32_us:6.2}us | best={:+.1}%",
                    (best - base_conc_us) / base_conc_us * 100.0
                );
            }
        }
    }
}
