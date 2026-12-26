//! Model-agnostic host dispatch wrappers, 1:1 `#[repr(C)]` parameter structs,
//! and exact CPU FP64 references for dual-tier OCP `MXFP4` (`E2M1` nibbles +
//! per-32 `UE8M0` scales) dense linear and grouped 512-expert MoE kernels
//! (`nn_mxfp4.metal` in `genie.metallib`, `nn_mxfp4_tensor.metal` in
//! `genie-tensor.metallib`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::loop_ops::{
    check_buf_align16, check_buf_bytes, MoeActivationKind, MoeCombineParams, MoeGroupedWorkspace,
    MoePlanParams, MAX_MOE_EXPERTS, MAX_MOE_EXPERTS_BASE, MAX_MOE_TOPK,
    MOE_PLAN_INDIRECT_GEMV_E512_KERNEL, MOE_SCAN_E512_KERNEL,
};
use super::relpos_prefill::{encode_moe_gather_x_half, MoeTensorPrefillScratch};
use super::{Buffer, Encoder, GpuError};

/// OCP MXFP4 quantization group size (`32` elements per `UE8M0` scale byte).
pub const MXFP4_GROUP_SIZE: usize = 32;

/// Library stem for universal Metal 3 OCP MXFP4 kernels (`genie.metallib`).
pub const MXFP4_KERNEL_STEM: &str = "nn_mxfp4";

/// Library stem for Apple10+ Metal 4 OCP MXFP4 TensorOps kernels (`genie-tensor.metallib`).
pub const MXFP4_TENSOR_KERNEL_STEM: &str = "nn_mxfp4_tensor";

/// Universal Metal 3 single-token decode (`M = 1`, FP32 output).
pub const MXFP4_MATMUL_R1_KERNEL: &str = "mxfp4_matmul_r1";
/// Universal Metal 3 single-token decode (`M = 1`, BF16 output).
pub const MXFP4_MATMUL_R1_BF16_KERNEL: &str = "mxfp4_matmul_r1_bf16";
/// Universal Metal 3 small-batch (`M = 2..=8`) matmul.
pub const MXFP4_MATMUL_SKINNY_KERNEL: &str = "mxfp4_matmul_skinny";
/// Universal Metal 3 `simdgroup_half8x8` prefill matmul (FP32 output).
pub const MXFP4_MATMUL_MMA_KERNEL: &str = "mxfp4_matmul_mma";
/// Universal Metal 3 `simdgroup_half8x8` prefill matmul (BF16 output).
pub const MXFP4_MATMUL_MMA_BF16_KERNEL: &str = "mxfp4_matmul_mma_bf16";

/// Universal Metal 3 indirect MoE `w1` single-matrix GEMV (`M = 1`).
pub const MOE_GEMV_W1_SINGLE_MXFP4_R1_KERNEL: &str = "moe_gemv_w1_single_mxfp4_r1";
/// Universal Metal 3 high-occupancy `COLS_PER_SG = 4` (`16` cols/TG) indirect MoE `w1` GEMV (`M = 2..=4`).
pub const MOE_GEMV_W1_SINGLE_MXFP4_R4_KERNEL: &str = "moe_gemv_w1_single_mxfp4_r4";
/// Universal Metal 3 indirect MoE `w1` single-matrix GEMV (`M <= 8`).
pub const MOE_GEMV_W1_SINGLE_MXFP4_R8_KERNEL: &str = "moe_gemv_w1_single_mxfp4_r8";
/// Universal Metal 3 indirect MoE `w1` single-matrix GEMV (`M <= 16`).
pub const MOE_GEMV_W1_SINGLE_MXFP4_KERNEL: &str = "moe_gemv_w1_single_mxfp4";
/// Universal Metal 3 indirect MoE `w2` GEMV (`M = 1`).
pub const MOE_GEMV_W2_MXFP4_R1_KERNEL: &str = "moe_gemv_w2_mxfp4_r1";
/// Universal Metal 3 indirect MoE `w2` GEMV (`M <= 8`).
pub const MOE_GEMV_W2_MXFP4_R8_KERNEL: &str = "moe_gemv_w2_mxfp4_r8";
/// Universal Metal 3 indirect MoE `w2` GEMV (`M <= 16`).
pub const MOE_GEMV_W2_MXFP4_KERNEL: &str = "moe_gemv_w2_mxfp4";
/// Universal Metal 3 fused `w2` + `topk_probs` atomic-accumulate combine (`M = 1`, `16` cols/TG).
pub const MOE_GEMV_W2_COMBINE_MXFP4_R1_KERNEL: &str = "moe_gemv_w2_combine_mxfp4_r1";
/// Universal Metal 3 fused `w2` + `topk_probs` atomic-accumulate combine (`M = 2..=4`, `16` cols/TG).
pub const MOE_GEMV_W2_COMBINE_MXFP4_R4_KERNEL: &str = "moe_gemv_w2_combine_mxfp4_r4";
/// Universal Metal 3 fused `w2` + `topk_probs` atomic-accumulate combine (`M = 5..=8`, `16` cols/TG).
pub const MOE_GEMV_W2_COMBINE_MXFP4_R8_KERNEL: &str = "moe_gemv_w2_combine_mxfp4_r8";
/// Universal Metal 3 fused `w2` + `topk_probs` atomic-accumulate combine (`M <= 16`, `16` cols/TG).
pub const MOE_GEMV_W2_COMBINE_MXFP4_KERNEL: &str = "moe_gemv_w2_combine_mxfp4";
/// FP32 zero-initializer for `moe_out` before `moe_gemv_w2_combine_mxfp4_*`.
pub const MXFP4_ZERO_F32_KERNEL: &str = "mxfp4_zero_f32";

/// Universal Metal 3 bucketed MoE `w1` single-matrix GEMM (`BM = 64`).
pub const MOE_GEMM_W1_SINGLE_MXFP4_M64_KERNEL: &str = "moe_gemm_w1_single_mxfp4_m64";
/// Universal Metal 3 bucketed MoE `w1` single-matrix GEMM (`BM = 32`).
pub const MOE_GEMM_W1_SINGLE_MXFP4_M32_KERNEL: &str = "moe_gemm_w1_single_mxfp4_m32";
/// Universal Metal 3 bucketed MoE `w1` single-matrix GEMM (`BM = 16`).
pub const MOE_GEMM_W1_SINGLE_MXFP4_M16_KERNEL: &str = "moe_gemm_w1_single_mxfp4_m16";
/// Universal Metal 3 bucketed MoE `w2` GEMM (`BM = 64`).
pub const MOE_GEMM_W2_MXFP4_M64_KERNEL: &str = "moe_gemm_w2_mxfp4_m64";
/// Universal Metal 3 bucketed MoE `w2` GEMM (`BM = 32`).
pub const MOE_GEMM_W2_MXFP4_M32_KERNEL: &str = "moe_gemm_w2_mxfp4_m32";
/// Universal Metal 3 bucketed MoE `w2` GEMM (`BM = 16`).
pub const MOE_GEMM_W2_MXFP4_M16_KERNEL: &str = "moe_gemm_w2_mxfp4_m16";

/// Apple10+ Metal 4 TensorOps dense MXFP4 GEMM (`M = 9..=32`, FP32 output).
pub const MXFP4_MATMUL_TENSOR_M32_KERNEL: &str = "mxfp4_matmul_tensor_m32";
/// Apple10+ Metal 4 TensorOps dense MXFP4 GEMM (`M = 33..=64`, FP32 output).
pub const MXFP4_MATMUL_TENSOR_M64_KERNEL: &str = "mxfp4_matmul_tensor_m64";
/// Apple10+ Metal 4 TensorOps dense MXFP4 GEMM (`M > 64`, FP32 output).
pub const MXFP4_MATMUL_TENSOR_KERNEL: &str = "mxfp4_matmul_tensor";
/// Apple10+ Metal 4 TensorOps dense MXFP4 GEMM (`M = 9..=32`, BF16 output).
pub const MXFP4_MATMUL_TENSOR_BF16_M32_KERNEL: &str = "mxfp4_matmul_tensor_bf16_m32";
/// Apple10+ Metal 4 TensorOps dense MXFP4 GEMM (`M = 33..=64`, BF16 output).
pub const MXFP4_MATMUL_TENSOR_BF16_M64_KERNEL: &str = "mxfp4_matmul_tensor_bf16_m64";
/// Apple10+ Metal 4 TensorOps dense MXFP4 GEMM (`M > 64`, BF16 output).
pub const MXFP4_MATMUL_TENSOR_BF16_KERNEL: &str = "mxfp4_matmul_tensor_bf16";

/// Apple10+ Metal 4 TensorOps bucketed MoE `w1` single-matrix GEMM (`BM = 64`).
pub const MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M64_KERNEL: &str = "moe_gemm_w1_single_mxfp4_tensor_m64";
/// Apple10+ Metal 4 TensorOps bucketed MoE `w1` single-matrix GEMM (`BM = 32`).
pub const MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M32_KERNEL: &str = "moe_gemm_w1_single_mxfp4_tensor_m32";
/// Apple10+ Metal 4 TensorOps bucketed MoE `w1` single-matrix GEMM (`BM = 16`).
pub const MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M16_KERNEL: &str = "moe_gemm_w1_single_mxfp4_tensor_m16";
/// Apple10+ Metal 4 TensorOps bucketed MoE `w2` GEMM (`BM = 64`).
pub const MOE_GEMM_W2_MXFP4_TENSOR_M64_KERNEL: &str = "moe_gemm_w2_mxfp4_tensor_m64";
/// Apple10+ Metal 4 TensorOps bucketed MoE `w2` GEMM (`BM = 32`).
pub const MOE_GEMM_W2_MXFP4_TENSOR_M32_KERNEL: &str = "moe_gemm_w2_mxfp4_tensor_m32";
/// Apple10+ Metal 4 TensorOps bucketed MoE `w2` GEMM (`BM = 16`).
pub const MOE_GEMM_W2_MXFP4_TENSOR_M16_KERNEL: &str = "moe_gemm_w2_mxfp4_tensor_m16";

/// Every universal Metal 3 kernel compiled from `nn_mxfp4.metal`.
pub const MXFP4_KERNELS: &[&str] = &[
    MXFP4_MATMUL_R1_KERNEL,
    MXFP4_MATMUL_R1_BF16_KERNEL,
    MXFP4_MATMUL_SKINNY_KERNEL,
    MXFP4_MATMUL_MMA_KERNEL,
    MXFP4_MATMUL_MMA_BF16_KERNEL,
    MOE_GEMV_W1_SINGLE_MXFP4_R1_KERNEL,
    MOE_GEMV_W1_SINGLE_MXFP4_R4_KERNEL,
    MOE_GEMV_W1_SINGLE_MXFP4_R8_KERNEL,
    MOE_GEMV_W1_SINGLE_MXFP4_KERNEL,
    MOE_GEMV_W2_MXFP4_R1_KERNEL,
    MOE_GEMV_W2_MXFP4_R8_KERNEL,
    MOE_GEMV_W2_MXFP4_KERNEL,
    MOE_GEMV_W2_COMBINE_MXFP4_R1_KERNEL,
    MOE_GEMV_W2_COMBINE_MXFP4_R4_KERNEL,
    MOE_GEMV_W2_COMBINE_MXFP4_R8_KERNEL,
    MOE_GEMV_W2_COMBINE_MXFP4_KERNEL,
    MXFP4_ZERO_F32_KERNEL,
    MOE_GEMM_W1_SINGLE_MXFP4_M64_KERNEL,
    MOE_GEMM_W1_SINGLE_MXFP4_M32_KERNEL,
    MOE_GEMM_W1_SINGLE_MXFP4_M16_KERNEL,
    MOE_GEMM_W2_MXFP4_M64_KERNEL,
    MOE_GEMM_W2_MXFP4_M32_KERNEL,
    MOE_GEMM_W2_MXFP4_M16_KERNEL,
];

/// Every Apple10+ Metal 4 TensorOps kernel compiled from `nn_mxfp4_tensor.metal`.
pub const MXFP4_TENSOR_KERNELS: &[&str] = &[
    MXFP4_MATMUL_TENSOR_M32_KERNEL,
    MXFP4_MATMUL_TENSOR_M64_KERNEL,
    MXFP4_MATMUL_TENSOR_KERNEL,
    MXFP4_MATMUL_TENSOR_BF16_M32_KERNEL,
    MXFP4_MATMUL_TENSOR_BF16_M64_KERNEL,
    MXFP4_MATMUL_TENSOR_BF16_KERNEL,
    MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M64_KERNEL,
    MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M32_KERNEL,
    MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M16_KERNEL,
    MOE_GEMM_W2_MXFP4_TENSOR_M64_KERNEL,
    MOE_GEMM_W2_MXFP4_TENSOR_M32_KERNEL,
    MOE_GEMM_W2_MXFP4_TENSOR_M16_KERNEL,
];

/// Collect universal + optional Metal 4 TensorOps OCP MXFP4 kernels.
pub fn required_mxfp4_kernels(include_tensor: bool) -> Vec<&'static str> {
    let mut out = MXFP4_KERNELS.to_vec();
    if include_tensor {
        out.extend_from_slice(MXFP4_TENSOR_KERNELS);
    }
    out
}

/// OCP MXFP4 E2M1 4-bit nibble lookup table (sign-magnitude, signed zeros).
pub const FP4_E2M1_LUT: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decode one OCP `E2M1` 4-bit nibble (`0..16`) to exact `f64`.
#[inline]
pub fn fp4_e2m1_to_f64(nibble: u8) -> f64 {
    FP4_E2M1_LUT[(nibble & 0x0F) as usize]
}

/// Decode one OCP `UE8M0` exponent byte to exact `f64`.
///
/// - `e == 0` → `2^-127`
/// - `1 <= e <= 254` → `2^(e - 127)`
/// - `e == 255` → `f64::NAN`
#[inline]
pub fn ue8m0_to_f64(e: u8) -> f64 {
    match e {
        0 => 2.0_f64.powi(-127),
        255 => f64::NAN,
        _ => 2.0_f64.powi(i32::from(e) - 127),
    }
}

/// Exact FP64 reference for `ClampedSquaredRelu`:
/// `(clamp_scale * tanh(max(x, 0) / clamp_scale))^2`.
#[inline]
pub fn clamped_squared_relu_f64(x: f64, clamp_scale: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x <= 0.0 {
        return 0.0;
    }
    let v = clamp_scale * (x / clamp_scale).tanh();
    v * v
}

/// Exact FP64 reference for dense OCP MXFP4 matmul `Y[M, N] = X[M, K] @ W[N, K]^T`.
pub fn mxfp4_matmul_reference_f64(
    x: &[f64],
    packed: &[u8],
    scales: &[u8],
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> Vec<f64> {
    assert_eq!(in_features % MXFP4_GROUP_SIZE, 0);
    let num_groups = in_features / MXFP4_GROUP_SIZE;
    let packed_row_stride = in_features / 2;
    let mut out = vec![0.0_f64; rows * out_features];
    for m in 0..rows {
        let x_row = &x[m * in_features..(m + 1) * in_features];
        for n in 0..out_features {
            let w_row = &packed[n * packed_row_stride..(n + 1) * packed_row_stride];
            let s_row = &scales[n * num_groups..(n + 1) * num_groups];
            let mut acc = 0.0_f64;
            for (g, &e) in s_row.iter().enumerate() {
                let scale = ue8m0_to_f64(e);
                let mut g_dot = 0.0_f64;
                let k_base = g * MXFP4_GROUP_SIZE;
                let b_base = g * 16;
                for b in 0..16 {
                    let byte = w_row[b_base + b];
                    g_dot += x_row[k_base + 2 * b] * fp4_e2m1_to_f64(byte & 0x0F);
                    g_dot += x_row[k_base + 2 * b + 1] * fp4_e2m1_to_f64(byte >> 4);
                }
                acc += g_dot * scale;
            }
            out[m * out_features + n] = acc;
        }
    }
    out
}

metal_params! {
    /// Mirrors `struct Mxfp4LinearParams` in `nn_mxfp4.metal` and
    /// `struct Mxfp4TensorLinearParams` in `nn_mxfp4_tensor.metal`.
    struct Mxfp4LinearParams {
        rows: u32,
        out_features: u32,
        in_features: u32,
        flags: u32,
    }
}

metal_params! {
    /// Mirrors `struct Mxfp4MoeExecParams` in `nn_mxfp4.metal` and
    /// `struct Mxfp4TensorMoeParams` in `nn_mxfp4_tensor.metal`.
    struct Mxfp4MoeExecParams {
        num_tokens: u32,
        hidden_size: u32,
        intermediate_size: u32,
        act_kind: u32,
        clamp_scale: f32,
        flags: u32,
        pad0: u32,
        pad1: u32,
    }
}

/// Shape descriptor for dense OCP MXFP4 linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mxfp4LinearShape {
    pub rows: usize,
    pub out_features: usize,
    pub in_features: usize,
}

impl Mxfp4LinearShape {
    pub fn new(rows: usize, out_features: usize, in_features: usize) -> Result<Self, GpuError> {
        if rows == 0 || out_features == 0 || in_features == 0 {
            return Err(GpuError::Encode(
                "Mxfp4LinearShape requires non-zero rows, out_features, and in_features".into(),
            ));
        }
        if !in_features.is_multiple_of(MXFP4_GROUP_SIZE) {
            return Err(GpuError::Encode(format!(
                "MXFP4 in_features ({in_features}) must be a multiple of {MXFP4_GROUP_SIZE}"
            )));
        }
        Ok(Self {
            rows,
            out_features,
            in_features,
        })
    }

    pub const fn packed_bytes(self) -> usize {
        self.out_features * (self.in_features / 2)
    }

    pub const fn scale_bytes(self) -> usize {
        self.out_features * (self.in_features / MXFP4_GROUP_SIZE)
    }
}

/// Encode universal Metal 3 OCP MXFP4 dense linear (`M = 1` `_r1`, `M = 2..=8` `_skinny`,
/// `M >= 9` `_mma`) over FP32 input activations, writing FP32 or BF16 output.
pub fn encode_mxfp4_matmul_f32(
    encoder: &Encoder<'_>,
    shape: Mxfp4LinearShape,
    x: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    out: &Buffer,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    check_buf_bytes(
        x,
        shape.rows * shape.in_features * size_of::<f32>(),
        "mxfp4 x",
    )?;
    check_buf_align16(x, "mxfp4 x")?;
    check_buf_bytes(packed, shape.packed_bytes(), "mxfp4 packed")?;
    check_buf_bytes(scales, shape.scale_bytes(), "mxfp4 scales")?;
    let out_elem_bytes = if bf16_out {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    check_buf_bytes(
        out,
        shape.rows * shape.out_features * out_elem_bytes,
        "mxfp4 out",
    )?;

    let params = Mxfp4LinearParams {
        rows: shape.rows as u32,
        out_features: shape.out_features as u32,
        in_features: shape.in_features as u32,
        flags: u32::from(bf16_out),
    };

    encoder.bind(0, x);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());

    if shape.rows == 1 {
        let kernel = if bf16_out {
            MXFP4_MATMUL_R1_BF16_KERNEL
        } else {
            MXFP4_MATMUL_R1_KERNEL
        };
        let groups_x = shape.out_features.div_ceil(8);
        encoder.dispatch_threadgroups(kernel, groups_x, 1, 128)?;
        Ok(kernel)
    } else if shape.rows <= 8 {
        let groups_x = shape.out_features.div_ceil(8);
        let groups_y = shape.rows.div_ceil(8);
        encoder.dispatch_threadgroups(MXFP4_MATMUL_SKINNY_KERNEL, groups_x, groups_y, 128)?;
        Ok(MXFP4_MATMUL_SKINNY_KERNEL)
    } else {
        let kernel = if bf16_out {
            MXFP4_MATMUL_MMA_BF16_KERNEL
        } else {
            MXFP4_MATMUL_MMA_KERNEL
        };
        let groups_x = shape.out_features.div_ceil(64);
        let groups_y = shape.rows.div_ceil(32);
        encoder.dispatch_threadgroups(kernel, groups_x, groups_y, 128)?;
        Ok(kernel)
    }
}

/// Encode Apple10+ Metal 4 TensorOps OCP MXFP4 dense linear over FP16 (`half`)
/// input activations, writing FP32 or BF16 output.
pub fn encode_mxfp4_matmul_tensor_f16(
    encoder: &Encoder<'_>,
    shape: Mxfp4LinearShape,
    x_half: &Buffer,
    packed: &Buffer,
    scales: &Buffer,
    out: &Buffer,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    check_buf_bytes(
        x_half,
        shape.rows * shape.in_features * size_of::<u16>(),
        "mxfp4 tensor x_half",
    )?;
    check_buf_align16(x_half, "mxfp4 tensor x_half")?;
    check_buf_bytes(packed, shape.packed_bytes(), "mxfp4 tensor packed")?;
    check_buf_bytes(scales, shape.scale_bytes(), "mxfp4 tensor scales")?;
    let out_elem_bytes = if bf16_out {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    check_buf_bytes(
        out,
        shape.rows * shape.out_features * out_elem_bytes,
        "mxfp4 tensor out",
    )?;

    let (kernel, bm) = if shape.rows <= 32 {
        (
            if bf16_out {
                MXFP4_MATMUL_TENSOR_BF16_M32_KERNEL
            } else {
                MXFP4_MATMUL_TENSOR_M32_KERNEL
            },
            32usize,
        )
    } else if shape.rows <= 64 {
        (
            if bf16_out {
                MXFP4_MATMUL_TENSOR_BF16_M64_KERNEL
            } else {
                MXFP4_MATMUL_TENSOR_M64_KERNEL
            },
            64usize,
        )
    } else {
        (
            if bf16_out {
                MXFP4_MATMUL_TENSOR_BF16_KERNEL
            } else {
                MXFP4_MATMUL_TENSOR_KERNEL
            },
            64usize,
        )
    };

    let params = Mxfp4LinearParams {
        rows: shape.rows as u32,
        out_features: shape.out_features as u32,
        in_features: shape.in_features as u32,
        flags: u32::from(bf16_out),
    };

    encoder.bind(0, x_half);
    encoder.bind(1, packed);
    encoder.bind(2, scales);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    let groups_x = shape.out_features.div_ceil(64);
    let groups_y = shape.rows.div_ceil(bm);
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, 128)?;
    Ok(kernel)
}

#[allow(clippy::too_many_arguments)]
fn validate_mxfp4_moe_wave_buffers(
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    need_buckets: bool,
    uses_ws_inter_f32: bool,
    label: &str,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > ws.max_tokens {
        return Err(GpuError::Encode(format!(
            "{label} requires 1..={} tokens, got {num_tokens}",
            ws.max_tokens
        )));
    }
    if slot_count == 0 || slot_count > MAX_MOE_EXPERTS {
        return Err(GpuError::Encode(format!(
            "{label} requires slot_count in 1..={MAX_MOE_EXPERTS}, got {slot_count}"
        )));
    }
    if top_k == 0 || top_k > MAX_MOE_TOPK {
        return Err(GpuError::Encode(format!(
            "{label} requires top_k in 1..={MAX_MOE_TOPK}, got {top_k}"
        )));
    }
    if hidden_size == 0
        || intermediate_size == 0
        || !hidden_size.is_multiple_of(MXFP4_GROUP_SIZE)
        || !intermediate_size.is_multiple_of(MXFP4_GROUP_SIZE)
    {
        return Err(GpuError::Encode(format!(
            "{label} requires non-zero 32-aligned hidden_size ({hidden_size}) and intermediate_size ({intermediate_size})"
        )));
    }
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode(format!("{label} total_assign overflow")))?;
    if wave_assign > total_assign {
        return Err(GpuError::Encode(format!(
            "{label} wave_assign ({wave_assign}) exceeds total_assign ({total_assign})"
        )));
    }
    check_buf_bytes(
        x,
        num_tokens * hidden_size * size_of::<f32>(),
        &format!("{label} x"),
    )?;
    check_buf_align16(x, &format!("{label} x"))?;
    check_buf_bytes(
        topk_ids_buf,
        total_assign * size_of::<u32>(),
        &format!("{label} topk_ids"),
    )?;
    check_buf_bytes(
        &ws.topk_weights,
        total_assign * size_of::<f32>(),
        &format!("{label} ws.topk_weights"),
    )?;
    check_buf_bytes(
        &ws.assign_to_grouped,
        total_assign * size_of::<u32>(),
        &format!("{label} ws.assign_to_grouped"),
    )?;
    check_buf_bytes(
        &ws.active_experts,
        slot_count * size_of::<u32>(),
        &format!("{label} ws.active_experts"),
    )?;
    check_buf_bytes(
        &ws.expert_offsets,
        (slot_count + 1) * size_of::<u32>(),
        &format!("{label} ws.expert_offsets"),
    )?;
    check_buf_bytes(
        w1_packed,
        slot_count * intermediate_size * (hidden_size / 2),
        &format!("{label} w1_packed"),
    )?;
    check_buf_bytes(
        w1_scales,
        slot_count * intermediate_size * (hidden_size / MXFP4_GROUP_SIZE),
        &format!("{label} w1_scales"),
    )?;
    check_buf_bytes(
        w2_packed,
        slot_count * hidden_size * (intermediate_size / 2),
        &format!("{label} w2_packed"),
    )?;
    check_buf_bytes(
        w2_scales,
        slot_count * hidden_size * (intermediate_size / MXFP4_GROUP_SIZE),
        &format!("{label} w2_scales"),
    )?;
    if wave_assign > 0 {
        check_buf_bytes(
            &ws.grouped_tokens,
            wave_assign * size_of::<u32>(),
            &format!("{label} ws.grouped_tokens"),
        )?;
        check_buf_bytes(
            &ws.grouped_weights,
            wave_assign * size_of::<f32>(),
            &format!("{label} ws.grouped_weights"),
        )?;
        if uses_ws_inter_f32 {
            check_buf_bytes(
                &ws.inter_buf,
                wave_assign * intermediate_size * size_of::<f32>(),
                &format!("{label} ws.inter_buf"),
            )?;
            check_buf_align16(&ws.inter_buf, &format!("{label} ws.inter_buf"))?;
        }
        check_buf_bytes(
            &ws.expert_y,
            wave_assign * hidden_size * size_of::<f32>(),
            &format!("{label} ws.expert_y"),
        )?;
    }
    if need_buckets {
        check_buf_bytes(
            &ws.expert_counts,
            slot_count * size_of::<u32>(),
            &format!("{label} ws.expert_counts"),
        )?;
        let min_tiles_64 = (wave_assign / 64) + slot_count + 1;
        check_buf_bytes(
            &ws.tiles_64,
            min_tiles_64 * 16,
            &format!("{label} ws.tiles_64"),
        )?;
        check_buf_bytes(
            &ws.tiles_32,
            (slot_count + 1) * 16,
            &format!("{label} ws.tiles_32"),
        )?;
        check_buf_bytes(
            &ws.tiles_16,
            (slot_count + 1) * 16,
            &format!("{label} ws.tiles_16"),
        )?;
        check_buf_bytes(&ws.indirect_args, 18 * 4, &format!("{label} indirect_args"))?;
    } else {
        check_buf_bytes(&ws.indirect_args, 6 * 4, &format!("{label} indirect_args"))?;
    }
    Ok(())
}

/// Validate and lower a single-matrix activation supported by `mxfp4_eval_single_act`.
fn mxfp4_single_activation_raw(activation: MoeActivationKind) -> Result<(u32, f32), GpuError> {
    match activation {
        MoeActivationKind::ClampedSquaredRelu { .. } => {
            let (act_kind, clamp_scale, _) = activation.as_raw()?;
            Ok((act_kind, clamp_scale))
        }
        other => Err(GpuError::Encode(format!(
            "MXFP4 single-matrix MoE kernels do not support activation {other:?}"
        ))),
    }
}

fn encode_moe_combine_f32(
    encoder: &Encoder<'_>,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    hidden_size: usize,
    top_k: usize,
) -> Result<(), GpuError> {
    check_buf_bytes(
        out,
        num_tokens * hidden_size * size_of::<f32>(),
        "mxfp4 moe out",
    )?;
    let use_vec4 = hidden_size.is_multiple_of(4)
        && ws.expert_y.span_offset().is_multiple_of(16)
        && out.span_offset().is_multiple_of(16);
    let comb_params = MoeCombineParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        top_k: top_k as u32,
        use_vec4: u32::from(use_vec4),
    };
    encoder.bind(0, &ws.expert_y);
    encoder.bind(1, &ws.assign_to_grouped);
    encoder.bind(2, out);
    encoder.set_bytes(3, comb_params.as_bytes());
    encoder.dispatch(
        "moe_combine_topk_f32",
        if use_vec4 {
            hidden_size / 4
        } else {
            hidden_size
        },
        num_tokens,
        1,
    )
}

/// Encode partial-wave indirect single-matrix OCP MXFP4 MoE GEMV (`M <= 16`):
/// `plan -> w1 (single + act) -> w2 (weighted)`, leaving `[wave_assign, hidden_size]`
/// FP32 rows in `ws.expert_y` without running `moe_combine_topk_f32`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_mxfp4_single_indirect_gemv_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > 16 || num_tokens > ws.max_tokens {
        return Err(GpuError::Encode(format!(
            "MXFP4 indirect MoE GEMV wave requires 1..=16 tokens (ws max {}), got {num_tokens}",
            ws.max_tokens
        )));
    }
    validate_mxfp4_moe_wave_buffers(
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w2_packed,
        w2_scales,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        false,
        true,
        "mxfp4 moe gemv wave",
    )?;
    let (act_kind, clamp_scale) = mxfp4_single_activation_raw(activation)?;
    if wave_assign == 0 {
        return Ok(());
    }

    let w13_groups_x = moe_mxfp4_w1_tiles_per_expert(num_tokens, intermediate_size);
    // 1. Plan active experts & indirect dispatch grids (`w1`: 8 or 16 cols/TG, `w2`: 8 cols/TG).
    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_groups_x as u32,
        w2_groups_x: hidden_size.div_ceil(8) as u32,
        max_tile_tokens: 0,
    };
    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_tokens);
    encoder.bind(5, &ws.grouped_weights);
    encoder.bind(6, &ws.assign_to_grouped);
    encoder.bind(7, &ws.indirect_args);
    encoder.set_bytes(8, plan_params.as_bytes());
    let (plan_kernel, plan_threads) = if slot_count <= MAX_MOE_EXPERTS_BASE {
        ("moe_plan_indirect_gemv", 256)
    } else {
        (MOE_PLAN_INDIRECT_GEMV_E512_KERNEL, 512)
    };
    encoder.dispatch_threadgroups(plan_kernel, 1, 1, plan_threads)?;
    encoder.memory_barrier_buffers();

    // 2. Single-matrix w1 + activation and weighted w2 into FP32 `ws.expert_y`.
    let params = Mxfp4MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        clamp_scale,
        flags: 0,
        pad0: 0,
        pad1: 0,
    };

    let (w1_kernel, w2_kernel) = if num_tokens == 1 {
        (
            MOE_GEMV_W1_SINGLE_MXFP4_R1_KERNEL,
            MOE_GEMV_W2_MXFP4_R1_KERNEL,
        )
    } else if num_tokens <= 4 {
        (
            MOE_GEMV_W1_SINGLE_MXFP4_R4_KERNEL,
            MOE_GEMV_W2_MXFP4_R8_KERNEL,
        )
    } else if num_tokens <= 8 {
        (
            MOE_GEMV_W1_SINGLE_MXFP4_R8_KERNEL,
            MOE_GEMV_W2_MXFP4_R8_KERNEL,
        )
    } else {
        (MOE_GEMV_W1_SINGLE_MXFP4_KERNEL, MOE_GEMV_W2_MXFP4_KERNEL)
    };

    encoder.bind(0, x);
    encoder.bind(1, w1_packed);
    encoder.bind(2, w1_scales);
    encoder.bind(3, &ws.active_experts);
    encoder.bind(4, &ws.expert_offsets);
    encoder.bind(5, &ws.grouped_tokens);
    encoder.bind(6, &ws.inter_buf);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups_indirect(w1_kernel, &ws.indirect_args, 0, 128)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, &ws.inter_buf);
    encoder.bind(1, w2_packed);
    encoder.bind(2, w2_scales);
    encoder.bind(3, &ws.active_experts);
    encoder.bind(4, &ws.expert_offsets);
    encoder.bind(5, &ws.grouped_weights);
    encoder.bind(6, &ws.expert_y);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups_indirect(w2_kernel, &ws.indirect_args, 12, 128)
}

/// Encode end-to-end indirect single-matrix OCP MXFP4 MoE GEMV (`M <= 16`)
/// using an explicit `topk_ids_buf` (e.g. remapped slot IDs on a `100%`-hit
/// single streamed wave) and fusing `moe_combine_topk_f32` directly into `out`
/// (zero `wave_expert_y` scatter).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_mxfp4_single_indirect_gemv_with_ids(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("mxfp4 moe gemv total_assign overflow".into()))?;
    encode_moe_mxfp4_single_indirect_gemv_wave(
        encoder,
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w2_packed,
        w2_scales,
        ws,
        num_tokens,
        slot_count,
        top_k,
        total_assign,
        hidden_size,
        intermediate_size,
        activation,
    )?;
    encoder.memory_barrier_buffers();
    encode_moe_combine_f32(encoder, ws, out, num_tokens, hidden_size, top_k)
}

/// Exact `w1_tiles_per_expert` required by [`moe_route_remap_plan_e512_f32`] when pairing
/// with [`encode_moe_mxfp4_single_indirect_gemv_planned_combine`] (`16` cols/TG across `M = 1..=16`).
pub const fn moe_mxfp4_w1_tiles_per_expert(_num_tokens: usize, intermediate_size: usize) -> usize {
    intermediate_size.div_ceil(16)
}

/// Exact `w2_tiles_per_expert` required by [`moe_route_remap_plan_e512_f32`] when pairing
/// with `moe_gemv_w2_combine_mxfp4_*` (`16` cols/TG across all `M = 1..=16`).
pub const fn moe_mxfp4_w2_combine_tiles_per_expert(hidden_size: usize) -> usize {
    hidden_size.div_ceil(16)
}

/// Encode pre-planned single-matrix OCP MXFP4 MoE GEMV (`M <= 16`) with fused atomic `w2_combine`
/// directly into `out [num_tokens, hidden_size]`, consuming indirect args already populated by
/// `moe_route_remap_plan_e512` (zero planner launch, zero `expert_y`, zero `moe_combine_topk_f32`).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_mxfp4_single_indirect_gemv_planned_combine_buffers(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    active_experts: &Buffer,
    expert_offsets: &Buffer,
    grouped_tokens: &Buffer,
    grouped_weights: &Buffer,
    inter_buf: &Buffer,
    w1_indirect_args: &Buffer,
    w1_indirect_offset_bytes: usize,
    w2_indirect_args: &Buffer,
    w2_indirect_offset_bytes: usize,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > 16 {
        return Err(GpuError::Encode(format!(
            "MXFP4 planned combine MoE GEMV requires 1..=16 tokens, got {num_tokens}"
        )));
    }
    if slot_count == 0 || slot_count > MAX_MOE_EXPERTS || top_k == 0 || top_k > MAX_MOE_TOPK {
        return Err(GpuError::Encode(format!(
            "MXFP4 planned combine MoE GEMV invalid slot_count ({slot_count}) or top_k ({top_k})"
        )));
    }
    if hidden_size == 0
        || intermediate_size == 0
        || !hidden_size.is_multiple_of(MXFP4_GROUP_SIZE)
        || !intermediate_size.is_multiple_of(MXFP4_GROUP_SIZE)
    {
        return Err(GpuError::Encode(format!(
            "MXFP4 planned combine MoE GEMV requires non-zero 32-aligned hidden_size ({hidden_size}) and intermediate_size ({intermediate_size})"
        )));
    }
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("mxfp4 planned combine total_assign overflow".into()))?;
    check_buf_bytes(
        x,
        num_tokens * hidden_size * size_of::<f32>(),
        "mxfp4 planned combine x",
    )?;
    check_buf_align16(x, "mxfp4 planned combine x")?;
    check_buf_bytes(
        w1_packed,
        slot_count * intermediate_size * (hidden_size / 2),
        "mxfp4 planned combine w1_packed",
    )?;
    check_buf_bytes(
        w1_scales,
        slot_count * intermediate_size * (hidden_size / MXFP4_GROUP_SIZE),
        "mxfp4 planned combine w1_scales",
    )?;
    check_buf_bytes(
        w2_packed,
        slot_count * hidden_size * (intermediate_size / 2),
        "mxfp4 planned combine w2_packed",
    )?;
    check_buf_bytes(
        w2_scales,
        slot_count * hidden_size * (intermediate_size / MXFP4_GROUP_SIZE),
        "mxfp4 planned combine w2_scales",
    )?;
    if !w1_packed.span_offset().is_multiple_of(8) || !w2_packed.span_offset().is_multiple_of(8) {
        return Err(GpuError::Encode(
            "mxfp4 planned combine w1_packed/w2_packed must be 8-byte aligned".into(),
        ));
    }
    check_buf_bytes(
        active_experts,
        total_assign.min(slot_count) * size_of::<u32>(),
        "mxfp4 planned combine active_experts",
    )?;
    check_buf_bytes(
        expert_offsets,
        (total_assign.min(slot_count) + 1) * size_of::<u32>(),
        "mxfp4 planned combine expert_offsets",
    )?;
    check_buf_bytes(
        grouped_tokens,
        total_assign * size_of::<u32>(),
        "mxfp4 planned combine grouped_tokens",
    )?;
    check_buf_bytes(
        grouped_weights,
        total_assign * size_of::<f32>(),
        "mxfp4 planned combine grouped_weights",
    )?;
    check_buf_bytes(
        inter_buf,
        total_assign * intermediate_size * size_of::<f32>(),
        "mxfp4 planned combine inter_buf",
    )?;
    check_buf_align16(inter_buf, "mxfp4 planned combine inter_buf")?;
    let out_elems = num_tokens * hidden_size;
    check_buf_bytes(
        out,
        out_elems * size_of::<f32>(),
        "mxfp4 planned combine out",
    )?;
    let (act_kind, clamp_scale) = mxfp4_single_activation_raw(activation)?;

    let params = Mxfp4MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        clamp_scale,
        flags: 0,
        pad0: 0,
        pad1: 0,
    };

    let (w1_kernel, w2_kernel) = if num_tokens == 1 {
        (
            MOE_GEMV_W1_SINGLE_MXFP4_R1_KERNEL,
            MOE_GEMV_W2_COMBINE_MXFP4_R1_KERNEL,
        )
    } else if num_tokens <= 4 {
        (
            MOE_GEMV_W1_SINGLE_MXFP4_R4_KERNEL,
            MOE_GEMV_W2_COMBINE_MXFP4_R4_KERNEL,
        )
    } else if num_tokens <= 8 {
        (
            MOE_GEMV_W1_SINGLE_MXFP4_R8_KERNEL,
            MOE_GEMV_W2_COMBINE_MXFP4_R8_KERNEL,
        )
    } else {
        (
            MOE_GEMV_W1_SINGLE_MXFP4_KERNEL,
            MOE_GEMV_W2_COMBINE_MXFP4_KERNEL,
        )
    };

    // Zero `out` before atomic accumulation in `w2_combine`.
    encoder.bind(0, out);
    encoder.set_u32(1, out_elems as u32);
    encoder.dispatch_threadgroups(
        MXFP4_ZERO_F32_KERNEL,
        out_elems.div_ceil(4).div_ceil(256),
        1,
        256,
    )?;

    encoder.bind(0, x);
    encoder.bind(1, w1_packed);
    encoder.bind(2, w1_scales);
    encoder.bind(3, active_experts);
    encoder.bind(4, expert_offsets);
    encoder.bind(5, grouped_tokens);
    encoder.bind(6, inter_buf);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        w1_kernel,
        w1_indirect_args,
        w1_indirect_offset_bytes,
        128,
    )?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, inter_buf);
    encoder.bind(1, w2_packed);
    encoder.bind(2, w2_scales);
    encoder.bind(3, active_experts);
    encoder.bind(4, expert_offsets);
    encoder.bind(5, grouped_tokens);
    encoder.bind(6, grouped_weights);
    encoder.bind(7, out);
    encoder.set_bytes(8, params.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        w2_kernel,
        w2_indirect_args,
        w2_indirect_offset_bytes,
        128,
    )
}

/// Convenience wrapper for [`encode_moe_mxfp4_single_indirect_gemv_planned_combine_buffers`]
/// targeting [`MoeGroupedWorkspace`] (`w1` indirect args at offset `0`, `w2` at offset `12`).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_mxfp4_single_indirect_gemv_planned_combine(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens > ws.max_tokens {
        return Err(GpuError::Encode(format!(
            "MXFP4 planned combine MoE GEMV num_tokens ({num_tokens}) exceeds ws.max_tokens ({})",
            ws.max_tokens
        )));
    }
    encode_moe_mxfp4_single_indirect_gemv_planned_combine_buffers(
        encoder,
        x,
        w1_packed,
        w1_scales,
        w2_packed,
        w2_scales,
        &ws.active_experts,
        &ws.expert_offsets,
        &ws.grouped_tokens,
        &ws.grouped_weights,
        &ws.inter_buf,
        &ws.indirect_args,
        0,
        &ws.indirect_args,
        12,
        out,
        num_tokens,
        slot_count,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
    )
}

/// Encode end-to-end indirect single-matrix OCP MXFP4 MoE GEMV (`M <= 16`):
/// `plan -> w1 (single + act) -> w2 (weighted) -> combine_topk_f32 -> out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_mxfp4_single_indirect_gemv(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    encode_moe_mxfp4_single_indirect_gemv_with_ids(
        encoder,
        &ws.topk_ids,
        x,
        w1_packed,
        w1_scales,
        w2_packed,
        w2_scales,
        ws,
        out,
        num_tokens,
        ws.num_experts,
        ws.top_k,
        ws.hidden_size,
        ws.intermediate_size,
        activation,
    )
}

/// Encode partial-wave universal Metal 3 bucketed (`{64, 32, 16}`) single-matrix OCP MXFP4 MoE GEMM:
/// `hist -> scan/bucket -> place -> w1 (single + act) -> w2 (weighted)`, leaving
/// `[wave_assign, hidden_size]` FP32 rows in `ws.expert_y` without `moe_combine_topk_f32`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_mxfp4_single_bucketed_mma_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    validate_mxfp4_moe_wave_buffers(
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w2_packed,
        w2_scales,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        true,
        true,
        "mxfp4 moe gemm wave",
    )?;
    let (act_kind, clamp_scale) = mxfp4_single_activation_raw(activation)?;
    if wave_assign == 0 {
        return Ok(());
    }

    // 1. Deterministic 3-pass sort (`hist -> scan/bucket -> place`) with single-matrix `BN = 64`.
    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: intermediate_size.div_ceil(64) as u32,
        w2_groups_x: hidden_size.div_ceil(64) as u32,
        max_tile_tokens: 0,
    };
    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups("moe_hist_experts", slot_count, 1, 128)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.tiles_64);
    encoder.bind(3, &ws.tiles_32);
    encoder.bind(4, &ws.tiles_16);
    encoder.bind(5, &ws.indirect_args);
    encoder.set_bytes(6, plan_params.as_bytes());
    let (scan_kernel, scan_threads) = if slot_count <= MAX_MOE_EXPERTS_BASE {
        ("moe_scan_and_emit_buckets", 256)
    } else {
        (MOE_SCAN_E512_KERNEL, 512)
    };
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups("moe_place_tokens", slot_count, 1, 32)?;
    encoder.memory_barrier_buffers();

    let params = Mxfp4MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        clamp_scale,
        flags: 0,
        pad0: 0,
        pad1: 0,
    };

    let buckets = [
        (
            MOE_GEMM_W1_SINGLE_MXFP4_M64_KERNEL,
            MOE_GEMM_W2_MXFP4_M64_KERNEL,
            &ws.tiles_64,
            0usize,
            36usize,
        ),
        (
            MOE_GEMM_W1_SINGLE_MXFP4_M32_KERNEL,
            MOE_GEMM_W2_MXFP4_M32_KERNEL,
            &ws.tiles_32,
            12usize,
            48usize,
        ),
        (
            MOE_GEMM_W1_SINGLE_MXFP4_M16_KERNEL,
            MOE_GEMM_W2_MXFP4_M16_KERNEL,
            &ws.tiles_16,
            24usize,
            60usize,
        ),
    ];

    for (w1_k, _, tiles, w1_off, _) in buckets {
        encoder.bind(0, x);
        encoder.bind(1, w1_packed);
        encoder.bind(2, w1_scales);
        encoder.bind(3, tiles);
        encoder.bind(4, &ws.grouped_tokens);
        encoder.bind(5, &ws.inter_buf);
        encoder.set_bytes(6, params.as_bytes());
        encoder.dispatch_threadgroups_indirect(w1_k, &ws.indirect_args, w1_off, 128)?;
    }
    encoder.memory_barrier_buffers();

    for (_, w2_k, tiles, _, w2_off) in buckets {
        encoder.bind(0, &ws.inter_buf);
        encoder.bind(1, w2_packed);
        encoder.bind(2, w2_scales);
        encoder.bind(3, tiles);
        encoder.bind(4, &ws.grouped_weights);
        encoder.bind(5, &ws.expert_y);
        encoder.set_bytes(6, params.as_bytes());
        encoder.dispatch_threadgroups_indirect(w2_k, &ws.indirect_args, w2_off, 128)?;
    }
    Ok(())
}

/// Encode end-to-end universal Metal 3 bucketed (`{64, 32, 16}`) single-matrix
/// OCP MXFP4 MoE GEMM using an explicit `topk_ids_buf` (zero `wave_expert_y` scatter).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_mxfp4_single_bucketed_mma_with_ids(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("mxfp4 moe gemm total_assign overflow".into()))?;
    encode_moe_mxfp4_single_bucketed_mma_wave(
        encoder,
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w2_packed,
        w2_scales,
        ws,
        num_tokens,
        slot_count,
        top_k,
        total_assign,
        hidden_size,
        intermediate_size,
        activation,
    )?;
    encoder.memory_barrier_buffers();
    encode_moe_combine_f32(encoder, ws, out, num_tokens, hidden_size, top_k)
}

/// Encode end-to-end universal Metal 3 bucketed (`{64, 32, 16}`) single-matrix OCP MXFP4 MoE GEMM:
/// `hist -> scan/bucket -> place -> w1 (single + act) -> w2 (weighted) -> combine_topk_f32 -> out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_mxfp4_single_bucketed_mma(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    encode_moe_mxfp4_single_bucketed_mma_with_ids(
        encoder,
        &ws.topk_ids,
        x,
        w1_packed,
        w1_scales,
        w2_packed,
        w2_scales,
        ws,
        out,
        num_tokens,
        ws.num_experts,
        ws.top_k,
        ws.hidden_size,
        ws.intermediate_size,
        activation,
    )
}

/// Encode partial-wave Apple10+ Metal 4 TensorOps bucketed (`{64, 32, 16}`) single-matrix OCP MXFP4
/// MoE GEMM: `hist -> scan/bucket -> place -> gather_x_half(wave_assign) -> w1 -> w2`, leaving
/// `[wave_assign, hidden_size]` FP32 rows in `ws.expert_y` without `moe_combine_topk_f32`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_mxfp4_single_bucketed_tensor_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    validate_mxfp4_moe_wave_buffers(
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w2_packed,
        w2_scales,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        true,
        false,
        "mxfp4 tensor moe wave",
    )?;
    if wave_assign > scratch.max_assign()
        || hidden_size != scratch.hidden_size()
        || intermediate_size > scratch.max_inter_cols()
    {
        return Err(GpuError::Encode(
            "MoeTensorPrefillScratch incompatible with MXFP4 TensorOps MoE shape".into(),
        ));
    }
    check_buf_align16(&scratch.x_grouped_half, "mxfp4 tensor moe x_grouped_half")?;
    check_buf_align16(
        &scratch.inter_padded_half,
        "mxfp4 tensor moe inter_padded_half",
    )?;
    let (act_kind, clamp_scale) = mxfp4_single_activation_raw(activation)?;
    if wave_assign == 0 {
        return Ok(());
    }

    // 1. Deterministic 3-pass sort (`hist -> scan/bucket -> place`) + FP16 activation gather.
    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: intermediate_size.div_ceil(64) as u32,
        w2_groups_x: hidden_size.div_ceil(64) as u32,
        max_tile_tokens: 0,
    };
    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups("moe_hist_experts", slot_count, 1, 128)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.tiles_64);
    encoder.bind(3, &ws.tiles_32);
    encoder.bind(4, &ws.tiles_16);
    encoder.bind(5, &ws.indirect_args);
    encoder.set_bytes(6, plan_params.as_bytes());
    let (scan_kernel, scan_threads) = if slot_count <= MAX_MOE_EXPERTS_BASE {
        ("moe_scan_and_emit_buckets", 256)
    } else {
        (MOE_SCAN_E512_KERNEL, 512)
    };
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups("moe_place_tokens", slot_count, 1, 32)?;
    encoder.memory_barrier_buffers();

    encode_moe_gather_x_half(
        encoder,
        x,
        &ws.grouped_tokens,
        &scratch.x_grouped_half,
        wave_assign,
        hidden_size,
    )?;
    encoder.memory_barrier_buffers();

    let w1_params = Mxfp4MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        clamp_scale,
        flags: 2, // bit 1: emit FP16 inter directly for w2
        pad0: 0,
        pad1: 0,
    };
    let w2_params = Mxfp4MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        clamp_scale,
        flags: 0, // FP32 expert_y for scatter/combine
        pad0: 0,
        pad1: 0,
    };

    let buckets = [
        (
            MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M64_KERNEL,
            MOE_GEMM_W2_MXFP4_TENSOR_M64_KERNEL,
            &ws.tiles_64,
            0usize,
            36usize,
        ),
        (
            MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M32_KERNEL,
            MOE_GEMM_W2_MXFP4_TENSOR_M32_KERNEL,
            &ws.tiles_32,
            12usize,
            48usize,
        ),
        (
            MOE_GEMM_W1_SINGLE_MXFP4_TENSOR_M16_KERNEL,
            MOE_GEMM_W2_MXFP4_TENSOR_M16_KERNEL,
            &ws.tiles_16,
            24usize,
            60usize,
        ),
    ];

    for (w1_k, _, tiles, w1_off, _) in buckets {
        encoder.bind(0, &scratch.x_grouped_half);
        encoder.bind(1, w1_packed);
        encoder.bind(2, w1_scales);
        encoder.bind(3, tiles);
        encoder.bind(4, &ws.grouped_weights);
        encoder.bind(5, &scratch.inter_padded_half);
        encoder.set_bytes(6, w1_params.as_bytes());
        encoder.dispatch_threadgroups_indirect(w1_k, &ws.indirect_args, w1_off, 128)?;
    }
    encoder.memory_barrier_buffers();

    for (_, w2_k, tiles, _, w2_off) in buckets {
        encoder.bind(0, &scratch.inter_padded_half);
        encoder.bind(1, w2_packed);
        encoder.bind(2, w2_scales);
        encoder.bind(3, tiles);
        encoder.bind(4, &ws.grouped_weights);
        encoder.bind(5, &ws.expert_y);
        encoder.set_bytes(6, w2_params.as_bytes());
        encoder.dispatch_threadgroups_indirect(w2_k, &ws.indirect_args, w2_off, 128)?;
    }
    Ok(())
}

/// Encode end-to-end Apple10+ Metal 4 TensorOps bucketed (`{64, 32, 16}`) single-matrix
/// OCP MXFP4 MoE GEMM using an explicit `topk_ids_buf` (zero `wave_expert_y` scatter).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_mxfp4_single_bucketed_tensor_with_ids(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("mxfp4 tensor moe total_assign overflow".into()))?;
    encode_moe_mxfp4_single_bucketed_tensor_wave(
        encoder,
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w2_packed,
        w2_scales,
        ws,
        scratch,
        num_tokens,
        slot_count,
        top_k,
        total_assign,
        hidden_size,
        intermediate_size,
        activation,
    )?;
    encoder.memory_barrier_buffers();
    encode_moe_combine_f32(encoder, ws, out, num_tokens, hidden_size, top_k)
}

/// Encode end-to-end Apple10+ Metal 4 TensorOps bucketed (`{64, 32, 16}`) single-matrix OCP MXFP4
/// MoE GEMM: `hist -> scan/bucket -> place -> gather_x_half -> w1 (FP16 inter) -> w2 -> combine -> out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_mxfp4_single_bucketed_tensor(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    out: &Buffer,
    num_tokens: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    encode_moe_mxfp4_single_bucketed_tensor_with_ids(
        encoder,
        &ws.topk_ids,
        x,
        w1_packed,
        w1_scales,
        w2_packed,
        w2_scales,
        ws,
        scratch,
        out,
        num_tokens,
        ws.num_experts,
        ws.top_k,
        ws.hidden_size,
        ws.intermediate_size,
        activation,
    )
}

#[cfg(test)]
mod clamped_sq_relu_tests {
    use super::clamped_squared_relu_f64;
    use crate::nn::{encode_clamped_squared_relu_f32, Device, CLAMPED_SQUARED_RELU_F32_KERNEL};

    #[test]
    fn clamped_squared_relu_f32_gpu_matches_fp64_reference() {
        let Ok(dev) = Device::open(&[CLAMPED_SQUARED_RELU_F32_KERNEL]) else {
            return;
        };
        let clamp = 7.0f32;
        let mut input = vec![
            -100.0f32,
            -1.5,
            -0.0,
            0.0,
            1e-4,
            0.01,
            0.2,
            0.4374,
            0.4375,
            0.4376,
            1.0,
            3.5,
            7.0,
            25.0,
            104.9,
            105.0,
            105.1,
            1000.0,
            f32::NAN,
        ];
        // Non-multiple-of-256 tail length (275).
        for i in 0..256 {
            input.push((i as f32 - 128.0) * 0.23);
        }
        let bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buf = dev.buffer_from_bytes(&bytes).expect("upload input");
        {
            let enc = dev.encode().expect("open encoder");
            encode_clamped_squared_relu_f32(&enc, &buf, input.len(), clamp)
                .expect("encode clamped_squared_relu_f32");
            enc.finish().expect("finish");
        }
        let got = buf.read_f32().expect("read output");
        for (idx, (&x, &y)) in input.iter().zip(got.iter()).enumerate() {
            if x.is_nan() {
                assert!(y.is_nan(), "idx={idx}: expected NaN, got {y}");
            } else {
                let ref_y = clamped_squared_relu_f64(f64::from(x), f64::from(clamp)) as f32;
                let err = (y - ref_y).abs();
                let tol = 1e-5f32 + 1e-6f32 * ref_y.abs();
                assert!(
                    err <= tol,
                    "idx={idx} x={x}: gpu={y} ref={ref_y} err={err} tol={tol}"
                );
            }
        }
    }

    #[test]
    fn moe_gemv_mxfp4_r4_and_planned_w2_combine_match_fp64_reference() {
        use crate::nn::encode_moe_route_remap_plan_e512_ws;
        use crate::nn::loop_ops::{
            MoeActivationKind, MoeGroupedWorkspace, MoeScoringKind, MOE_E512_KERNELS,
        };
        let mut kernels: Vec<&'static str> = Vec::new();
        kernels.extend_from_slice(super::MXFP4_KERNELS);
        kernels.extend_from_slice(MOE_E512_KERNELS);
        kernels.extend_from_slice(&[
            "moe_plan_indirect_gemv",
            "moe_hist_experts",
            "moe_scan_and_emit_buckets",
            "moe_place_tokens",
            "moe_combine_topk_f32",
        ]);
        kernels.sort_unstable();
        kernels.dedup();
        let Ok(dev) = Device::open(&kernels) else {
            return;
        };

        const E: usize = 64;
        const D: usize = 128;
        const I: usize = 96;
        const TOP_K: usize = 4;
        const CLAMP: f32 = 16.0;

        let make_weights =
            |rows: usize, cols: usize, seed: u64, scale_base: u8| -> (Vec<u8>, Vec<u8>) {
                let mut packed = vec![0u8; rows * (cols / 2)];
                let mut scales = vec![0u8; rows * (cols / 32)];
                let mut st = seed;
                let mut next = || {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (st >> 32) as u32
                };
                for b in &mut packed {
                    *b = ((next() & 0xF) as u8) | (((next() & 0xF) as u8) << 4);
                }
                for s in &mut scales {
                    *s = scale_base + (next() % 3) as u8;
                }
                (packed, scales)
            };

        let (w1p, w1s) = make_weights(E * I, D, 0xA11CE, 125);
        let (w2p, w2s) = make_weights(E * D, I, 0xB0B00, 124);
        let w1p_b = dev.buffer_from_bytes(&w1p).unwrap();
        let w1s_b = dev.buffer_from_bytes(&w1s).unwrap();
        let w2p_b = dev.buffer_from_bytes(&w2p).unwrap();
        let w2s_b = dev.buffer_from_bytes(&w2s).unwrap();

        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let e_to_s: Vec<u32> = (0..E as u32).collect();
        let e_to_s_b = dev
            .buffer_from_bytes(
                &e_to_s
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let act = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: CLAMP,
        };

        for &m in &[1usize, 2, 3, 4, 6] {
            let x: Vec<f32> = (0..m * D)
                .map(|k| ((k as f32 * 0.17).sin()) * 0.4)
                .collect();
            let mut logits = vec![-9.0f32; m * E];
            // Ensure both cnt == 1 (disjoint experts) and cnt > 1 (shared experts across rows).
            for t in 0..m {
                logits[t * E + (t * 7) % E] = 5.0; // unique per row
                logits[t * E + 2] = 4.5; // shared across all rows
                logits[t * E + 15] = 4.0; // shared across all rows
                logits[t * E + 30 + t] = 3.5; // unique per row
            }

            let x_b = dev.buffer_from_bytes(&to_bytes(&x)).unwrap();
            let logits_b = dev.buffer_from_bytes(&to_bytes(&logits)).unwrap();
            let abort_b = dev.buffer_from_bytes(&0u32.to_le_bytes()).unwrap();
            let raw_b = dev.buffer(m * TOP_K * std::mem::size_of::<u32>()).unwrap();
            let ws_planned = MoeGroupedWorkspace::allocate(&dev, m, E, TOP_K, D, I).unwrap();
            let mut ws_wave = MoeGroupedWorkspace::allocate(&dev, m, E, TOP_K, D, I).unwrap();
            let out_planned = dev.buffer(m * D * std::mem::size_of::<f32>()).unwrap();
            let out_wave = dev.buffer(m * D * std::mem::size_of::<f32>()).unwrap();

            let enc = dev.encode().unwrap();
            encode_moe_route_remap_plan_e512_ws(
                &enc,
                &logits_b,
                None,
                &e_to_s_b,
                &abort_b,
                &raw_b,
                &ws_planned,
                m,
                E,
                TOP_K,
                MoeScoringKind::Sigmoid,
                true,
                1.0,
                super::moe_mxfp4_w1_tiles_per_expert(m, I),
                super::moe_mxfp4_w2_combine_tiles_per_expert(D),
                1,
            )
            .unwrap();
            super::encode_moe_mxfp4_single_indirect_gemv_planned_combine(
                &enc,
                &x_b,
                &w1p_b,
                &w1s_b,
                &w2p_b,
                &w2s_b,
                &ws_planned,
                &out_planned,
                m,
                E,
                TOP_K,
                D,
                I,
                act,
            )
            .unwrap();
            enc.finish().unwrap();

            let ids = raw_b.read_u32().unwrap();
            let wts = ws_planned.topk_weights.read_f32().unwrap();
            ws_wave.topk_ids.write_u32(&ids).unwrap();
            ws_wave.topk_weights.write_f32(&wts).unwrap();
            let enc2 = dev.encode().unwrap();
            super::encode_moe_mxfp4_single_indirect_gemv(
                &enc2, &x_b, &w1p_b, &w1s_b, &w2p_b, &w2s_b, &ws_wave, &out_wave, m, act,
            )
            .unwrap();
            enc2.finish().unwrap();

            // Compare both GPU paths against FP64 reference.
            let w1_p_s = I * (D / 2);
            let w1_s_s = I * (D / 32);
            let w2_p_s = D * (I / 2);
            let w2_s_s = D * (I / 32);
            let got_planned = out_planned.read_f32().unwrap();
            let got_wave = out_wave.read_f32().unwrap();

            for t in 0..m {
                let xr: Vec<f64> = x[t * D..(t + 1) * D]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let mut ref_row = vec![0.0f64; D];
                for k in 0..TOP_K {
                    let e = ids[t * TOP_K + k] as usize;
                    let wt = f64::from(wts[t * TOP_K + k]);
                    let pre = super::mxfp4_matmul_reference_f64(
                        &xr,
                        &w1p[e * w1_p_s..(e + 1) * w1_p_s],
                        &w1s[e * w1_s_s..(e + 1) * w1_s_s],
                        1,
                        I,
                        D,
                    );
                    let inter: Vec<f64> = pre
                        .iter()
                        .map(|&v| clamped_squared_relu_f64(v, f64::from(CLAMP)))
                        .collect();
                    let ye = super::mxfp4_matmul_reference_f64(
                        &inter,
                        &w2p[e * w2_p_s..(e + 1) * w2_p_s],
                        &w2s[e * w2_s_s..(e + 1) * w2_s_s],
                        1,
                        D,
                        I,
                    );
                    for d in 0..D {
                        ref_row[d] += wt * ye[d];
                    }
                }
                for d in 0..D {
                    let want = ref_row[d] as f32;
                    let tol = 1e-4 + 1e-5 * want.abs();
                    let ep = (got_planned[t * D + d] - want).abs();
                    let ew = (got_wave[t * D + d] - want).abs();
                    assert!(
                        ep <= tol,
                        "planned_combine M={m} ({t},{d}) got={} want={want} err={ep} tol={tol}",
                        got_planned[t * D + d]
                    );
                    assert!(
                        ew <= tol,
                        "wave M={m} ({t},{d}) got={} want={want} err={ew} tol={tol}",
                        got_wave[t * D + d]
                    );
                }
            }
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    #[ignore = "same-process M5 Max MXFP4 MoE GEMV throughput microbenchmark"]
    fn bench_moe_mxfp4_single_throughput() {
        use crate::nn::encode_moe_route_remap_plan_e512_ws;
        use crate::nn::loop_ops::{
            MoeActivationKind, MoeGroupedWorkspace, MoeScoringKind, MOE_E512_KERNELS,
        };
        use crate::nn::HardwareTier;
        use std::time::Instant;

        let mut kernels: Vec<&'static str> = Vec::new();
        kernels.extend_from_slice(super::MXFP4_KERNELS);
        kernels.extend_from_slice(MOE_E512_KERNELS);
        kernels.sort_unstable();
        kernels.dedup();
        let Ok(dev) = Device::open(&kernels) else {
            return;
        };

        const E: usize = 512;
        const D: usize = 768;
        const I: usize = 4096;
        const TOP_K: usize = 10;
        let act = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: 16.0,
        };

        let w1p = vec![0x35u8; E * I * (D / 2)];
        let w1s = vec![125u8; E * I * (D / 32)];
        let w2p = vec![0x53u8; E * D * (I / 2)];
        let w2s = vec![124u8; E * D * (I / 32)];
        let w1p_b = dev.buffer_from_bytes(&w1p).unwrap();
        let w1s_b = dev.buffer_from_bytes(&w1s).unwrap();
        let w2p_b = dev.buffer_from_bytes(&w2p).unwrap();
        let w2s_b = dev.buffer_from_bytes(&w2s).unwrap();
        let bytes_per_expert = (I * (D / 2) + I * (D / 32)) + (D * (I / 2) + D * (I / 32));
        eprintln!(
            "MXFP4 GPU={} tier={:?} E={E} D={D} I={I} top_k={TOP_K} expert_bytes={bytes_per_expert}",
            dev.name(),
            HardwareTier::from_device(&dev)
        );

        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let e_to_s: Vec<u32> = (0..E as u32).collect();
        let e_to_s_b = dev
            .buffer_from_bytes(
                &e_to_s
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();

        for &m in &[1usize, 2, 4, 8] {
            let x = vec![0.1f32; m * D];
            let batch = 16usize;
            let mut logits_bufs = Vec::with_capacity(batch);
            for b in 0..batch {
                let mut logits = vec![-10.0f32; m * E];
                for t in 0..m {
                    for k in 0..TOP_K {
                        let eid = (b * (m * TOP_K) + t * 17 + k * 41) % E;
                        logits[t * E + eid] = 5.0 - 0.1 * k as f32;
                    }
                }
                logits_bufs.push(dev.buffer_from_bytes(&f32_bytes(&logits)).unwrap());
            }
            let x_b = dev.buffer_from_bytes(&f32_bytes(&x)).unwrap();
            let abort_b = dev.buffer_from_bytes(&0u32.to_le_bytes()).unwrap();
            let raw_b = dev.buffer(m * TOP_K * std::mem::size_of::<u32>()).unwrap();
            let ws = MoeGroupedWorkspace::allocate(&dev, m, E, TOP_K, D, I).unwrap();
            let out_b = dev.buffer(m * D * std::mem::size_of::<f32>()).unwrap();

            for _ in 0..5 {
                let enc = dev.encode().unwrap();
                encode_moe_route_remap_plan_e512_ws(
                    &enc,
                    &logits_bufs[0],
                    None,
                    &e_to_s_b,
                    &abort_b,
                    &raw_b,
                    &ws,
                    m,
                    E,
                    TOP_K,
                    MoeScoringKind::Sigmoid,
                    true,
                    1.0,
                    super::moe_mxfp4_w1_tiles_per_expert(m, I),
                    super::moe_mxfp4_w2_combine_tiles_per_expert(D),
                    1,
                )
                .unwrap();
                super::encode_moe_mxfp4_single_indirect_gemv_planned_combine(
                    &enc, &x_b, &w1p_b, &w1s_b, &w2p_b, &w2s_b, &ws, &out_b, m, E, TOP_K, D, I, act,
                )
                .unwrap();
                enc.finish().unwrap();
            }

            let measure_median_us = |mut run_cb: Box<dyn FnMut()>| -> (f64, f64) {
                for _ in 0..8 {
                    run_cb();
                }
                let mut samples = Vec::with_capacity(21);
                for _ in 0..21 {
                    let s0 = Instant::now();
                    run_cb();
                    samples.push(s0.elapsed().as_secs_f64() * 1e6 / batch as f64);
                }
                samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
                (samples[0], samples[samples.len() / 2])
            };

            let (min_warm, us_warm) = measure_median_us(Box::new(|| {
                let enc = dev.encode().unwrap();
                for _ in 0..batch {
                    encode_moe_route_remap_plan_e512_ws(
                        &enc,
                        &logits_bufs[0],
                        None,
                        &e_to_s_b,
                        &abort_b,
                        &raw_b,
                        &ws,
                        m,
                        E,
                        TOP_K,
                        MoeScoringKind::Sigmoid,
                        true,
                        1.0,
                        super::moe_mxfp4_w1_tiles_per_expert(m, I),
                        super::moe_mxfp4_w2_combine_tiles_per_expert(D),
                        1,
                    )
                    .unwrap();
                    super::encode_moe_mxfp4_single_indirect_gemv_planned_combine(
                        &enc, &x_b, &w1p_b, &w1s_b, &w2p_b, &w2s_b, &ws, &out_b, m, E, TOP_K, D, I,
                        act,
                    )
                    .unwrap();
                    enc.memory_barrier_buffers();
                }
                enc.finish().unwrap();
            }));
            let unique_experts = (m * TOP_K).min(E);
            let bw_warm = (unique_experts * bytes_per_expert) as f64 / (us_warm * 1e3);

            let (min_cold, us_cold) = measure_median_us(Box::new(|| {
                let enc = dev.encode().unwrap();
                for lb in &logits_bufs {
                    encode_moe_route_remap_plan_e512_ws(
                        &enc,
                        lb,
                        None,
                        &e_to_s_b,
                        &abort_b,
                        &raw_b,
                        &ws,
                        m,
                        E,
                        TOP_K,
                        MoeScoringKind::Sigmoid,
                        true,
                        1.0,
                        super::moe_mxfp4_w1_tiles_per_expert(m, I),
                        super::moe_mxfp4_w2_combine_tiles_per_expert(D),
                        1,
                    )
                    .unwrap();
                    super::encode_moe_mxfp4_single_indirect_gemv_planned_combine(
                        &enc, &x_b, &w1p_b, &w1s_b, &w2p_b, &w2s_b, &ws, &out_b, m, E, TOP_K, D, I,
                        act,
                    )
                    .unwrap();
                    enc.memory_barrier_buffers();
                }
                enc.finish().unwrap();
            }));
            let bw_cold = (unique_experts * bytes_per_expert) as f64 / (us_cold * 1e3);
            let bw_cold_min = (unique_experts * bytes_per_expert) as f64 / (min_cold * 1e3);

            let (_, us_plan) = measure_median_us(Box::new(|| {
                let enc = dev.encode().unwrap();
                for lb in &logits_bufs {
                    encode_moe_route_remap_plan_e512_ws(
                        &enc,
                        lb,
                        None,
                        &e_to_s_b,
                        &abort_b,
                        &raw_b,
                        &ws,
                        m,
                        E,
                        TOP_K,
                        MoeScoringKind::Sigmoid,
                        true,
                        1.0,
                        super::moe_mxfp4_w1_tiles_per_expert(m, I),
                        super::moe_mxfp4_w2_combine_tiles_per_expert(D),
                        1,
                    )
                    .unwrap();
                    enc.memory_barrier_buffers();
                }
                enc.finish().unwrap();
            }));

            let (act_kind, clamp_scale, _) = act.as_raw().unwrap();
            let w1_params = super::Mxfp4MoeExecParams {
                num_tokens: m as u32,
                hidden_size: D as u32,
                intermediate_size: I as u32,
                act_kind,
                clamp_scale,
                flags: 0,
                pad0: 0,
                pad1: 0,
            };
            let w1_kernel = if m == 1 {
                super::MOE_GEMV_W1_SINGLE_MXFP4_R1_KERNEL
            } else if m <= 4 {
                super::MOE_GEMV_W1_SINGLE_MXFP4_R4_KERNEL
            } else if m <= 8 {
                super::MOE_GEMV_W1_SINGLE_MXFP4_R8_KERNEL
            } else {
                super::MOE_GEMV_W1_SINGLE_MXFP4_KERNEL
            };
            let (_, us_plan_w1) = measure_median_us(Box::new(|| {
                let enc = dev.encode().unwrap();
                for lb in &logits_bufs {
                    encode_moe_route_remap_plan_e512_ws(
                        &enc,
                        lb,
                        None,
                        &e_to_s_b,
                        &abort_b,
                        &raw_b,
                        &ws,
                        m,
                        E,
                        TOP_K,
                        MoeScoringKind::Sigmoid,
                        true,
                        1.0,
                        super::moe_mxfp4_w1_tiles_per_expert(m, I),
                        super::moe_mxfp4_w2_combine_tiles_per_expert(D),
                        1,
                    )
                    .unwrap();
                    enc.bind(0, &x_b);
                    enc.bind(1, &w1p_b);
                    enc.bind(2, &w1s_b);
                    enc.bind(3, &ws.active_experts);
                    enc.bind(4, &ws.expert_offsets);
                    enc.bind(5, &ws.grouped_tokens);
                    enc.bind(6, &ws.inter_buf);
                    enc.set_bytes(7, w1_params.as_bytes());
                    enc.dispatch_threadgroups_indirect(w1_kernel, &ws.indirect_args, 0, 128)
                        .unwrap();
                    enc.memory_barrier_buffers();
                }
                enc.finish().unwrap();
            }));
            let us_w1 = (us_plan_w1 - us_plan).max(0.0);
            let us_w2 = (us_cold - us_plan_w1).max(0.0);

            eprintln!(
                "MXFP4 GEMV planned_combine (16x batched) M={m}: warm={us_warm:.1} us/L (min={min_warm:.1}, ~{bw_warm:.1} GB/s) | cold={us_cold:.1} us/L (min={min_cold:.1} ~{bw_cold_min:.1} GB/s, p50 ~{bw_cold:.1} GB/s) [plan={us_plan:.1} w1={us_w1:.1} w2={us_w2:.1} us]"
            );
        }
    }
}
