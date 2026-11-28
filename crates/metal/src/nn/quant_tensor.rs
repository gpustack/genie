//! Host dispatch wrappers and layout helpers for Apple10+ Metal 4 MXU-repacked
//! W4A8 (`Q4G64` and `Q4G32`) projections, small-M split-K verify tiles,
//! single-row MXU GEMV, and fused activation quantizers (`nn_quant_tensor.metal`).

use std::mem::size_of;

use super::{w4a8_storage_rows, Buffer, Device, Encoder, GpuError, Q4_GROUP};

/// Library stem for the Apple10+ quantized tensor kernel collection.
pub const QUANT_TENSOR_KERNEL_STEM: &str = "nn_quant_tensor";

/// Output block granularity (`32` output rows) of every MXU-repacked weight tensor.
pub const MXU_OUT_BLOCK: usize = 32;

/// Group size for 32-element affine / asymmetric 4-bit weights (`Q4G32`).
pub const Q4_GROUP32: usize = 32;

pub const Q4_REPACK_W4A8_MXU_G64_KERNEL: &str = "q4_repack_w4a8_mxu_g64";
pub const Q4_REPACK_W4A8_MXU_G32_KERNEL: &str = "q4_repack_w4a8_mxu_g32";
pub const Q4_REPACK_W4A8_MXU_ZP_G64_KERNEL: &str = "q4_repack_w4a8_mxu_zp_g64";
pub const Q4_REPACK_W4A8_MXU_ZP_G32_KERNEL: &str = "q4_repack_w4a8_mxu_zp_g32";

pub const RMSNORM_TO_I8_G64_KERNEL: &str = "rmsnorm_to_i8_g64";
pub const ADD_RMSNORM_TO_I8_G64_KERNEL: &str = "add_rmsnorm_to_i8_g64";
pub const BF16_ADD_RMSNORM_TO_I8_G64_KERNEL: &str = "bf16_add_rmsnorm_to_i8_g64";
pub const RMSNORM_FWHT32_IN_TO_I8_G64_REG_KERNEL: &str = "rmsnorm_fwht32_in_to_i8_g64_reg";
pub const BF16_ADD_RMSNORM_FWHT32_IN_TO_I8_G64_KERNEL: &str =
    "bf16_add_rmsnorm_fwht32_in_to_i8_g64";
pub const SWIGLU_CONCAT_BF16_TO_I8_G64_KERNEL: &str = "swiglu_concat_bf16_to_i8_g64";
pub const SWIGLU_CONCAT_BF16_FWHT32_IN_TO_I8_G64_KERNEL: &str =
    "swiglu_concat_bf16_fwht32_in_to_i8_g64";
pub const GDN_NORM_GATE_TO_I8_G64_KERNEL: &str = "gdn_norm_gate_to_i8_g64";
pub const GDN_NORM_GATE_FWHT32_IN_TO_I8_G64_VEC4_KERNEL: &str =
    "gdn_norm_gate_fwht32_in_to_i8_g64_vec4";
pub const MUL_SIGMOID_FWHT32_IN_TO_I8_G64_VEC4_KERNEL: &str =
    "mul_sigmoid_fwht32_in_to_i8_g64_vec4";

pub const F32_TO_I8_G32_KERNEL: &str = "f32_to_i8_g32";
pub const FWHT32_IN_TO_I8_G32_KERNEL: &str = "fwht32_in_to_i8_g32";
pub const RMSNORM_AFFINE_TO_I8_G32_KERNEL: &str = "rmsnorm_affine_to_i8_g32";
pub const SWIGLU_CONCAT_BF16_FWHT32_IN_TO_I8_G32_KERNEL: &str =
    "swiglu_concat_bf16_fwht32_in_to_i8_g32";
pub const FWHT32_OUT_SPLIT4_F32_KERNEL: &str = "fwht32_out_split4_f32";
pub const SPLIT3_BF16_TO_F32_KERNEL: &str = "split3_bf16_to_f32";
pub const SPLIT4_BF16_TO_F32_KERNEL: &str = "split4_bf16_to_f32";

pub const Q4_MATMUL_W4A8_MXU_M128_KERNEL: &str = "q4_matmul_w4a8_mxu_m128";
pub const Q4_MATMUL_W4A8_MXU_M128_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_m128_bf16";
pub const Q4_MATMUL_W4A8_MXU_M128_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_m128_add";
pub const Q4_MATMUL_W4A8_MXU_M128_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_m128_fwht32";
pub const Q4_MATMUL_W4A8_MXU_M128_FWHT32_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_m128_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_M128_FWHT32_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_m128_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_M64_KERNEL: &str = "q4_matmul_w4a8_mxu_m64";
pub const Q4_MATMUL_W4A8_MXU_M64_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_m64_bf16";
pub const Q4_MATMUL_W4A8_MXU_M64_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_m64_add";
pub const Q4_MATMUL_W4A8_MXU_M64_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_m64_fwht32";
pub const Q4_MATMUL_W4A8_MXU_M64_FWHT32_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_m64_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_M64_FWHT32_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_m64_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_M64N128_KERNEL: &str = "q4_matmul_w4a8_mxu_m64n128";
pub const Q4_MATMUL_W4A8_MXU_M64N128_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_m64n128_bf16";
pub const Q4_MATMUL_W4A8_MXU_M64N128_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_m64n128_add";
pub const Q4_MATMUL_W4A8_MXU_M64N128_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_m64n128_fwht32";
pub const Q4_MATMUL_W4A8_MXU_M64N128_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_m64n128_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_M64N128_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_m64n128_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_M32N64_KERNEL: &str = "q4_matmul_w4a8_mxu_m32n64";
pub const Q4_MATMUL_W4A8_MXU_M32N64_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_m32n64_bf16";
pub const Q4_MATMUL_W4A8_MXU_M32N64_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_m32n64_add";
pub const Q4_MATMUL_W4A8_MXU_M32N64_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_m32n64_fwht32";
pub const Q4_MATMUL_W4A8_MXU_M32N64_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_m32n64_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_M32N64_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_m32n64_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_M32_KERNEL: &str = "q4_matmul_w4a8_mxu_m32";
pub const Q4_MATMUL_W4A8_MXU_M32_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_m32_bf16";
pub const Q4_MATMUL_W4A8_MXU_M32_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_m32_add";
pub const Q4_MATMUL_W4A8_MXU_M32_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_m32_fwht32";
pub const Q4_MATMUL_W4A8_MXU_M32_FWHT32_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_m32_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_M32_FWHT32_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_m32_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_M16_KERNEL: &str = "q4_matmul_w4a8_mxu_m16";
pub const Q4_MATMUL_W4A8_MXU_M16_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_m16_bf16";
pub const Q4_MATMUL_W4A8_MXU_M16_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_m16_add";
pub const Q4_MATMUL_W4A8_MXU_M16_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_m16_fwht32";
pub const Q4_MATMUL_W4A8_MXU_M16_FWHT32_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_m16_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_M16_FWHT32_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_m16_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_M16_SK8_KERNEL: &str = "q4_matmul_w4a8_mxu_m16_sk8";
pub const Q4_MATMUL_W4A8_MXU_M16_SK8_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_m16_sk8_bf16";
pub const Q4_MATMUL_W4A8_MXU_M16_SK8_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_m16_sk8_add";
pub const Q4_MATMUL_W4A8_MXU_M16_SK8_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_m16_sk8_fwht32";
pub const Q4_MATMUL_W4A8_MXU_M16_SK8_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_m16_sk8_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_M16_SK8_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_m16_sk8_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_ZP_M128_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m128";
pub const Q4_MATMUL_W4A8_MXU_ZP_M128_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m128_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M128_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m128_add";
pub const Q4_MATMUL_W4A8_MXU_ZP_M128_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m128_fwht32";
pub const Q4_MATMUL_W4A8_MXU_ZP_M128_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m128_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M128_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m128_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_ZP_M64_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m64";
pub const Q4_MATMUL_W4A8_MXU_ZP_M64_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m64_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M64_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m64_add";
pub const Q4_MATMUL_W4A8_MXU_ZP_M64_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m64_fwht32";
pub const Q4_MATMUL_W4A8_MXU_ZP_M64_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m64_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M64_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m64_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_ZP_M64N128_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m64n128";
pub const Q4_MATMUL_W4A8_MXU_ZP_M64N128_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m64n128_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M64N128_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m64n128_add";
pub const Q4_MATMUL_W4A8_MXU_ZP_M64N128_FWHT32_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m64n128_fwht32";
pub const Q4_MATMUL_W4A8_MXU_ZP_M64N128_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m64n128_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M64N128_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m64n128_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_ZP_M32N64_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m32n64";
pub const Q4_MATMUL_W4A8_MXU_ZP_M32N64_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m32n64_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M32N64_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m32n64_add";
pub const Q4_MATMUL_W4A8_MXU_ZP_M32N64_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m32n64_fwht32";
pub const Q4_MATMUL_W4A8_MXU_ZP_M32N64_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m32n64_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M32N64_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m32n64_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_ZP_M32_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m32";
pub const Q4_MATMUL_W4A8_MXU_ZP_M32_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m32_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M32_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m32_add";
pub const Q4_MATMUL_W4A8_MXU_ZP_M32_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m32_fwht32";
pub const Q4_MATMUL_W4A8_MXU_ZP_M32_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m32_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M32_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m32_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_ZP_M16_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M16_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m16_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M16_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m16_add";
pub const Q4_MATMUL_W4A8_MXU_ZP_M16_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m16_fwht32";
pub const Q4_MATMUL_W4A8_MXU_ZP_M16_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m16_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M16_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m16_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m16_sk8";
pub const Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m16_sk8_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_zp_m16_sk8_add";
pub const Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_FWHT32_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m16_sk8_fwht32";
pub const Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m16_sk8_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_zp_m16_sk8_fwht32_add";

pub const Q4_GEMV_MXU_G64_KERNEL: &str = "q4_gemv_mxu_g64";
pub const Q4_GEMV_MXU_G64_BF16_KERNEL: &str = "q4_gemv_mxu_g64_bf16";
pub const Q4_GEMV_MXU_G64_ADD_KERNEL: &str = "q4_gemv_mxu_g64_add";
pub const Q4_GEMV_MXU_G64_FWHT32_KERNEL: &str = "q4_gemv_mxu_g64_fwht32";
pub const Q4_GEMV_MXU_G64_FWHT32_BF16_KERNEL: &str = "q4_gemv_mxu_g64_fwht32_bf16";
pub const Q4_GEMV_MXU_G64_FWHT32_ADD_KERNEL: &str = "q4_gemv_mxu_g64_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_G32_M64_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m64";
pub const Q4_MATMUL_W4A8_MXU_G32_M64_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m64_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_M64_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m64_add";
pub const Q4_MATMUL_W4A8_MXU_G32_M64_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m64_fwht32";
pub const Q4_MATMUL_W4A8_MXU_G32_M64_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_m64_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_M64_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_m64_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_G32_M32_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m32";
pub const Q4_MATMUL_W4A8_MXU_G32_M32_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m32_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_M32_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m32_add";
pub const Q4_MATMUL_W4A8_MXU_G32_M32_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m32_fwht32";
pub const Q4_MATMUL_W4A8_MXU_G32_M32_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_m32_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_M32_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_m32_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_G32_M16_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m16";
pub const Q4_MATMUL_W4A8_MXU_G32_M16_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m16_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_M16_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m16_add";
pub const Q4_MATMUL_W4A8_MXU_G32_M16_FWHT32_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m16_fwht32";
pub const Q4_MATMUL_W4A8_MXU_G32_M16_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_m16_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_M16_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_m16_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_G32_M16_SK8_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m16_sk8";
pub const Q4_MATMUL_W4A8_MXU_G32_M16_SK8_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m16_sk8_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_M16_SK8_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_m16_sk8_add";
pub const Q4_MATMUL_W4A8_MXU_G32_M16_SK8_FWHT32_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_m16_sk8_fwht32";
pub const Q4_MATMUL_W4A8_MXU_G32_M16_SK8_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_m16_sk8_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_M16_SK8_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_m16_sk8_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M64_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_zp_m64";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M64_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_zp_m64_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M64_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_zp_m64_add";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M64_FWHT32_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m64_fwht32";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M64_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m64_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M64_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m64_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M32_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_zp_m32";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M32_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_zp_m32_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M32_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_zp_m32_add";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M32_FWHT32_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m32_fwht32";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M32_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m32_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M32_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m32_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_zp_m16";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_BF16_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_zp_m16_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_ADD_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_zp_m16_add";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_FWHT32_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m16_fwht32";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m16_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m16_fwht32_add";

pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_KERNEL: &str = "q4_matmul_w4a8_mxu_g32_zp_m16_sk8";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m16_sk8_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m16_sk8_add";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_FWHT32_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m16_sk8_fwht32";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_FWHT32_BF16_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m16_sk8_fwht32_bf16";
pub const Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_FWHT32_ADD_KERNEL: &str =
    "q4_matmul_w4a8_mxu_g32_zp_m16_sk8_fwht32_add";

pub const Q4_GEMV_MXU_G32_KERNEL: &str = "q4_gemv_mxu_g32";
pub const Q4_GEMV_MXU_G32_BF16_KERNEL: &str = "q4_gemv_mxu_g32_bf16";
pub const Q4_GEMV_MXU_G32_ADD_KERNEL: &str = "q4_gemv_mxu_g32_add";
pub const Q4_GEMV_MXU_G32_FWHT32_KERNEL: &str = "q4_gemv_mxu_g32_fwht32";
pub const Q4_GEMV_MXU_G32_FWHT32_BF16_KERNEL: &str = "q4_gemv_mxu_g32_fwht32_bf16";
pub const Q4_GEMV_MXU_G32_FWHT32_ADD_KERNEL: &str = "q4_gemv_mxu_g32_fwht32_add";

pub const ATTENTION_PREFILL_QUANT_K_PAGED_BF16_KERNEL: &str =
    "attention_prefill_quant_k_paged_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_HD128_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_hd128_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_HD128_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_hd128_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_HD256_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_hd256_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_HD256_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_hd256_int8";

pub const GDN_WY_PREP_TENSOR_C64_KERNEL: &str = "gdn_wy_prep_tensor_c64";
pub const GDN_WY_SCAN_TENSOR_C64_KERNEL: &str = "gdn_wy_scan_tensor_c64";
pub const CONV1D_SILU_PREFILL_VEC4_KERNEL: &str = "conv1d_silu_prefill_vec4";
pub const NORMALIZE_QK_WARP_KERNEL: &str = "normalize_qk_warp";
pub const QKV_SPLIT_QGATE_QKNORM_BF16_KERNEL: &str = "qkv_split_qgate_qknorm_bf16";
pub const QGATE_SPLIT_QKNORM_F32_KERNEL: &str = "qgate_split_qknorm_f32";
pub const CONV1D_SILU_BF16_STRIDED_KERNEL: &str = "conv1d_silu_bf16_strided";
pub const SPLIT_Z_GDN_GATES_BF16_KERNEL: &str = "split_z_gdn_gates_bf16";
pub const GDN_BF16_DEFERRED_PREP_KERNEL: &str = "gdn_bf16_deferred_prep";
pub const GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL: &str = "gdn_step_tree_wy_deferred_w16";

/// Every MSL entry point compiled from `nn_quant_tensor.metal` into `genie-tensor.metallib`.
pub const QUANT_TENSOR_KERNELS: &[&str] = &[
    Q4_REPACK_W4A8_MXU_G64_KERNEL,
    Q4_REPACK_W4A8_MXU_G32_KERNEL,
    Q4_REPACK_W4A8_MXU_ZP_G64_KERNEL,
    Q4_REPACK_W4A8_MXU_ZP_G32_KERNEL,
    RMSNORM_TO_I8_G64_KERNEL,
    ADD_RMSNORM_TO_I8_G64_KERNEL,
    BF16_ADD_RMSNORM_TO_I8_G64_KERNEL,
    RMSNORM_FWHT32_IN_TO_I8_G64_REG_KERNEL,
    BF16_ADD_RMSNORM_FWHT32_IN_TO_I8_G64_KERNEL,
    SWIGLU_CONCAT_BF16_TO_I8_G64_KERNEL,
    SWIGLU_CONCAT_BF16_FWHT32_IN_TO_I8_G64_KERNEL,
    GDN_NORM_GATE_TO_I8_G64_KERNEL,
    GDN_NORM_GATE_FWHT32_IN_TO_I8_G64_VEC4_KERNEL,
    F32_TO_I8_G32_KERNEL,
    FWHT32_IN_TO_I8_G32_KERNEL,
    RMSNORM_AFFINE_TO_I8_G32_KERNEL,
    SWIGLU_CONCAT_BF16_FWHT32_IN_TO_I8_G32_KERNEL,
    FWHT32_OUT_SPLIT4_F32_KERNEL,
    SPLIT3_BF16_TO_F32_KERNEL,
    SPLIT4_BF16_TO_F32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M128_KERNEL,
    Q4_MATMUL_W4A8_MXU_M128_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M128_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M128_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M128_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M128_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64N128_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64N128_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64N128_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64N128_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64N128_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64N128_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32N64_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32N64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32N64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32N64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32N64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32N64_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_SK8_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_SK8_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_SK8_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_SK8_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_SK8_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_SK8_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M128_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M128_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M128_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M128_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M128_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M128_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_FWHT32_ADD_KERNEL,
    Q4_GEMV_MXU_G64_KERNEL,
    Q4_GEMV_MXU_G64_BF16_KERNEL,
    Q4_GEMV_MXU_G64_ADD_KERNEL,
    Q4_GEMV_MXU_G64_FWHT32_KERNEL,
    Q4_GEMV_MXU_G64_FWHT32_BF16_KERNEL,
    Q4_GEMV_MXU_G64_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M64_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M64_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M32_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M32_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M32_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_FWHT32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_FWHT32_ADD_KERNEL,
    Q4_GEMV_MXU_G32_KERNEL,
    Q4_GEMV_MXU_G32_BF16_KERNEL,
    Q4_GEMV_MXU_G32_ADD_KERNEL,
    Q4_GEMV_MXU_G32_FWHT32_KERNEL,
    Q4_GEMV_MXU_G32_FWHT32_BF16_KERNEL,
    Q4_GEMV_MXU_G32_FWHT32_ADD_KERNEL,
    ATTENTION_PREFILL_QUANT_K_PAGED_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_HD128_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_HD128_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_HD256_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_HD256_INT8_KERNEL,
    GDN_WY_PREP_TENSOR_C64_KERNEL,
    GDN_WY_SCAN_TENSOR_C64_KERNEL,
    CONV1D_SILU_PREFILL_VEC4_KERNEL,
    NORMALIZE_QK_WARP_KERNEL,
    QKV_SPLIT_QGATE_QKNORM_BF16_KERNEL,
    QGATE_SPLIT_QKNORM_F32_KERNEL,
    CONV1D_SILU_BF16_STRIDED_KERNEL,
    SPLIT_Z_GDN_GATES_BF16_KERNEL,
    GDN_BF16_DEFERRED_PREP_KERNEL,
    GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL,
    MUL_SIGMOID_FWHT32_IN_TO_I8_G64_VEC4_KERNEL,
];

/// Quantization group size of an MXU-repacked 4-bit weight tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MxuGroupSize {
    G64,
    G32,
}

impl MxuGroupSize {
    pub const fn elements(self) -> usize {
        match self {
            Self::G64 => Q4_GROUP,
            Self::G32 => Q4_GROUP32,
        }
    }
}

/// Epilogue operation fused into an MXU W4A8 or GEMV kernel.
#[derive(Clone, Copy)]
pub enum MxuEpilogue<'a> {
    F32,
    Bf16,
    AddF32,
    Fwht32F32 { out_signs: &'a Buffer },
    Fwht32Bf16 { out_signs: &'a Buffer },
    Fwht32AddF32 { out_signs: &'a Buffer },
}

impl std::fmt::Debug for MxuEpilogue<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::F32 => write!(f, "F32"),
            Self::Bf16 => write!(f, "Bf16"),
            Self::AddF32 => write!(f, "AddF32"),
            Self::Fwht32F32 { .. } => write!(f, "Fwht32F32"),
            Self::Fwht32Bf16 { .. } => write!(f, "Fwht32Bf16"),
            Self::Fwht32AddF32 { .. } => write!(f, "Fwht32AddF32"),
        }
    }
}

impl<'a> MxuEpilogue<'a> {
    pub const fn index(self) -> usize {
        match self {
            Self::F32 => 0,
            Self::Bf16 => 1,
            Self::AddF32 => 2,
            Self::Fwht32F32 { .. } => 3,
            Self::Fwht32Bf16 { .. } => 4,
            Self::Fwht32AddF32 { .. } => 5,
        }
    }

    pub const fn is_bf16_out(self) -> bool {
        matches!(self, Self::Bf16 | Self::Fwht32Bf16 { .. })
    }

    pub const fn out_signs(self) -> Option<&'a Buffer> {
        match self {
            Self::Fwht32F32 { out_signs }
            | Self::Fwht32Bf16 { out_signs }
            | Self::Fwht32AddF32 { out_signs } => Some(out_signs),
            Self::F32 | Self::Bf16 | Self::AddF32 => None,
        }
    }
}

/// Explicit tile schedule selector for Apple10 MXU W4A8 matmuls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MxuSchedule {
    Auto,
    M16Sk8,
    M16Sk4,
    M32Sk2,
    M32N64,
    M32N128,
    M64,
    M64N128,
    M128,
}

/// Residual shortcut mode for [`encode_rmsnorm_affine_to_i8_g32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MxuNormShortcut {
    /// Normalize `x` directly without reading or updating `residual`.
    None,
    /// Copy `x` into `residual` and normalize `residual`.
    Copy,
    /// Update `residual += x` in place and normalize the sum.
    Add,
}

/// MXU-repacked 4-bit weight + packed `(scale_bf16, bias_bf16 | zp)` metadata pair.
#[derive(Clone)]
pub struct MxuQ4Weight {
    pub packed: Buffer,
    pub meta: Buffer,
    pub out_features: usize,
    pub in_features: usize,
    pub group_size: MxuGroupSize,
    pub zero_point: bool,
}

impl std::fmt::Debug for MxuQ4Weight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MxuQ4Weight")
            .field("out_features", &self.out_features)
            .field("in_features", &self.in_features)
            .field("group_size", &self.group_size)
            .field("zero_point", &self.zero_point)
            .field("packed_bytes", &self.packed.len())
            .field("meta_bytes", &self.meta.len())
            .finish()
    }
}

impl MxuQ4Weight {
    /// Total device bytes held by `packed` and `meta`.
    pub fn resident_bytes(&self) -> u64 {
        (self.packed.len() + self.meta.len()) as u64
    }

    /// Zero-copy slice along `out_features` (`first_row` must be a multiple of 32;
    /// `first_row + slice_rows < self.out_features` requires `slice_rows` to be a multiple of 32).
    pub fn slice_out_rows(
        &self,
        device: &Device,
        first_row: usize,
        slice_rows: usize,
    ) -> Result<Self, GpuError> {
        if !first_row.is_multiple_of(MXU_OUT_BLOCK) {
            return Err(GpuError::Encode(format!(
                "MxuQ4Weight::slice_out_rows first_row ({first_row}) must be a multiple of {MXU_OUT_BLOCK}"
            )));
        }
        if first_row + slice_rows > self.out_features {
            return Err(GpuError::Encode(format!(
                "MxuQ4Weight::slice_out_rows ({first_row}..{}) exceeds out_features ({})",
                first_row + slice_rows,
                self.out_features
            )));
        }
        if first_row + slice_rows < self.out_features && !slice_rows.is_multiple_of(MXU_OUT_BLOCK) {
            return Err(GpuError::Encode(format!(
                "MxuQ4Weight::slice_out_rows interior slice_rows ({slice_rows}) must be a multiple of {MXU_OUT_BLOCK}"
            )));
        }
        let first_blk = first_row / MXU_OUT_BLOCK;
        let blk_count = slice_rows.div_ceil(MXU_OUT_BLOCK);
        let k_groups = self.in_features / self.group_size.elements();
        let packed_blk_bytes = match self.group_size {
            MxuGroupSize::G64 => k_groups * 2 * 32 * 16,
            MxuGroupSize::G32 => k_groups * 32 * 16,
        };
        let meta_blk_bytes = k_groups * 32 * 4;
        let packed = device.buffer_view(
            &self.packed,
            first_blk * packed_blk_bytes,
            blk_count * packed_blk_bytes,
        )?;
        let meta = device.buffer_view(
            &self.meta,
            first_blk * meta_blk_bytes,
            blk_count * meta_blk_bytes,
        )?;
        Ok(Self {
            packed,
            meta,
            out_features: slice_rows,
            in_features: self.in_features,
            group_size: self.group_size,
            zero_point: self.zero_point,
        })
    }
}

/// Required byte sizes `(packed_bytes, meta_bytes)` for an MXU-repacked `Q4` matrix.
pub fn mxu_q4_bytes(
    out_features: usize,
    in_features: usize,
    group_size: MxuGroupSize,
) -> Result<(usize, usize), GpuError> {
    let gs = group_size.elements();
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(gs) {
        return Err(GpuError::Encode(format!(
            "mxu_q4_bytes requires non-zero out_features and {gs}-aligned in_features (got out={out_features}, in={in_features})"
        )));
    }
    let n_blocks = out_features.div_ceil(MXU_OUT_BLOCK);
    let k_groups = in_features / gs;
    let packed_per_blk = match group_size {
        MxuGroupSize::G64 => k_groups
            .checked_mul(2 * 32 * 16)
            .ok_or_else(|| GpuError::Encode("mxu g64 packed overflow".into()))?,
        MxuGroupSize::G32 => k_groups
            .checked_mul(32 * 16)
            .ok_or_else(|| GpuError::Encode("mxu g32 packed overflow".into()))?,
    };
    let packed_bytes = n_blocks
        .checked_mul(packed_per_blk)
        .ok_or_else(|| GpuError::Encode("mxu packed total overflow".into()))?;
    let meta_bytes = n_blocks
        .checked_mul(k_groups)
        .and_then(|n| n.checked_mul(32 * 4))
        .ok_or_else(|| GpuError::Encode("mxu meta total overflow".into()))?;
    Ok((packed_bytes, meta_bytes))
}

/// Required byte capacity for `Q4G32` `float2(s_x, sum_x)` metadata `[width / 32, storage_rows]`.
pub const fn w4a8_g32_scales_bytes(rows: usize, width: usize) -> usize {
    (width / Q4_GROUP32) * w4a8_storage_rows(rows) * 8
}

/// Encode load-time GPU repacking of a `Q4G64` row-major slice into `dst_packed` + `dst_meta`
/// at `dst_block_offset` (`first_dst_row / 32`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_repack_w4a8_mxu_g64(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    dst_block_offset: usize,
    src_packed: &Buffer,
    src_scales: &Buffer,
    src_biases: &Buffer,
    dst_packed: &Buffer,
    dst_meta: &Buffer,
) -> Result<(), GpuError> {
    let (need_dst_p, need_dst_m) = mxu_q4_bytes(
        dst_block_offset * MXU_OUT_BLOCK + out_features,
        in_features,
        MxuGroupSize::G64,
    )?;
    let req_src_p = out_features * (in_features / 8) * 4;
    let req_src_sb = out_features * (in_features / Q4_GROUP) * 2;
    if src_packed.len() < req_src_p
        || src_scales.len() < req_src_sb
        || src_biases.len() < req_src_sb
        || dst_packed.len() < need_dst_p
        || dst_meta.len() < need_dst_m
    {
        return Err(GpuError::Encode(
            "q4_repack_w4a8_mxu_g64 buffer too small".into(),
        ));
    }
    let k_groups = in_features / Q4_GROUP;
    let n_blocks = out_features.div_ceil(MXU_OUT_BLOCK);
    encoder.bind(0, src_packed);
    encoder.bind(1, src_scales);
    encoder.bind(2, src_biases);
    encoder.bind(3, dst_packed);
    encoder.bind(4, dst_meta);
    encoder.set_u32x4(
        5,
        [
            out_features as u32,
            in_features as u32,
            dst_block_offset as u32,
            k_groups as u32,
        ],
    );
    encoder.dispatch_threadgroups(Q4_REPACK_W4A8_MXU_G64_KERNEL, k_groups, n_blocks, 64)
}

/// Encode load-time GPU repacking of a `Q4G32` row-major slice into `dst_packed` + `dst_meta`
/// at `dst_block_offset` (`first_dst_row / 32`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_repack_w4a8_mxu_g32(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    dst_block_offset: usize,
    src_packed: &Buffer,
    src_scales: &Buffer,
    src_biases: &Buffer,
    dst_packed: &Buffer,
    dst_meta: &Buffer,
) -> Result<(), GpuError> {
    let (need_dst_p, need_dst_m) = mxu_q4_bytes(
        dst_block_offset * MXU_OUT_BLOCK + out_features,
        in_features,
        MxuGroupSize::G32,
    )?;
    let req_src_p = out_features * (in_features / 8) * 4;
    let req_src_sb = out_features * (in_features / Q4_GROUP32) * 2;
    if src_packed.len() < req_src_p
        || src_scales.len() < req_src_sb
        || src_biases.len() < req_src_sb
        || dst_packed.len() < need_dst_p
        || dst_meta.len() < need_dst_m
    {
        return Err(GpuError::Encode(
            "q4_repack_w4a8_mxu_g32 buffer too small".into(),
        ));
    }
    let k_groups32 = in_features / Q4_GROUP32;
    let n_blocks = out_features.div_ceil(MXU_OUT_BLOCK);
    encoder.bind(0, src_packed);
    encoder.bind(1, src_scales);
    encoder.bind(2, src_biases);
    encoder.bind(3, dst_packed);
    encoder.bind(4, dst_meta);
    encoder.set_u32x4(
        5,
        [
            out_features as u32,
            in_features as u32,
            dst_block_offset as u32,
            k_groups32 as u32,
        ],
    );
    encoder.dispatch_threadgroups(Q4_REPACK_W4A8_MXU_G32_KERNEL, k_groups32, n_blocks, 32)
}

/// Repack one or more `Q4` row-major slices (`[(out_f, packed, scales, biases)]`)
/// sharing `in_features` into a single contiguous [`MxuQ4Weight`] on the GPU.
pub fn repack_q4_slices_to_mxu(
    device: &Device,
    in_features: usize,
    group_size: MxuGroupSize,
    slices: &[(usize, &Buffer, &Buffer, &Buffer)],
) -> Result<MxuQ4Weight, GpuError> {
    if slices.is_empty() {
        return Err(GpuError::Encode(
            "repack_q4_slices_to_mxu requires at least one slice".into(),
        ));
    }
    let mut total_out = 0usize;
    for (idx, &(out_f, _, _, _)) in slices.iter().enumerate() {
        if out_f == 0 {
            return Err(GpuError::Encode(
                "repack_q4_slices_to_mxu slice has zero out_features".into(),
            ));
        }
        if idx + 1 < slices.len() && !out_f.is_multiple_of(MXU_OUT_BLOCK) {
            return Err(GpuError::Encode(format!(
                "repack_q4_slices_to_mxu non-final slice {idx} out_features ({out_f}) must be a multiple of {MXU_OUT_BLOCK}"
            )));
        }
        total_out = total_out
            .checked_add(out_f)
            .ok_or_else(|| GpuError::Encode("repack_q4_slices_to_mxu total_out overflow".into()))?;
    }
    let (packed_bytes, meta_bytes) = mxu_q4_bytes(total_out, in_features, group_size)?;
    let dst_packed = device.buffer(packed_bytes)?;
    let dst_meta = device.buffer(meta_bytes)?;

    let encoder = device.encode()?;
    let mut blk_off = 0usize;
    let res = (|| -> Result<(), GpuError> {
        for &(out_f, sp, ss, sb) in slices {
            match group_size {
                MxuGroupSize::G64 => encode_q4_repack_w4a8_mxu_g64(
                    &encoder,
                    out_f,
                    in_features,
                    blk_off,
                    sp,
                    ss,
                    sb,
                    &dst_packed,
                    &dst_meta,
                )?,
                MxuGroupSize::G32 => encode_q4_repack_w4a8_mxu_g32(
                    &encoder,
                    out_f,
                    in_features,
                    blk_off,
                    sp,
                    ss,
                    sb,
                    &dst_packed,
                    &dst_meta,
                )?,
            }
            blk_off += out_f / MXU_OUT_BLOCK;
        }
        Ok(())
    })();
    let fin = encoder.finish();
    res?;
    fin?;

    Ok(MxuQ4Weight {
        packed: dst_packed,
        meta: dst_meta,
        out_features: total_out,
        in_features,
        group_size,
        zero_point: false,
    })
}

/// Encode load-time GPU repacking of a `Q4G64` row-major slice with U8 4-bit `zero_points`
/// (`0..=15`) into `dst_packed` + `dst_meta` (`zero_point = true`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_repack_w4a8_mxu_zp_g64(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    dst_block_offset: usize,
    src_packed: &Buffer,
    src_scales: &Buffer,
    src_zp: &Buffer,
    dst_packed: &Buffer,
    dst_meta: &Buffer,
) -> Result<(), GpuError> {
    let (need_dst_p, need_dst_m) = mxu_q4_bytes(
        dst_block_offset * MXU_OUT_BLOCK + out_features,
        in_features,
        MxuGroupSize::G64,
    )?;
    let k_groups = in_features / Q4_GROUP;
    let req_src_p = out_features * (in_features / 8) * 4;
    let req_src_s = out_features * k_groups * 2;
    let req_src_zp = out_features * k_groups;
    if src_packed.len() < req_src_p
        || src_scales.len() < req_src_s
        || src_zp.len() < req_src_zp
        || dst_packed.len() < need_dst_p
        || dst_meta.len() < need_dst_m
    {
        return Err(GpuError::Encode(
            "q4_repack_w4a8_mxu_zp_g64 buffer too small".into(),
        ));
    }
    let n_blocks = out_features.div_ceil(MXU_OUT_BLOCK);
    encoder.bind(0, src_packed);
    encoder.bind(1, src_scales);
    encoder.bind(2, src_zp);
    encoder.bind(3, dst_packed);
    encoder.bind(4, dst_meta);
    encoder.set_u32x4(
        5,
        [
            out_features as u32,
            in_features as u32,
            dst_block_offset as u32,
            k_groups as u32,
        ],
    );
    encoder.dispatch_threadgroups(Q4_REPACK_W4A8_MXU_ZP_G64_KERNEL, k_groups, n_blocks, 64)
}

/// Encode load-time GPU repacking of a `Q4G32` row-major slice with U8 4-bit `zero_points`
/// (`0..=15`) into `dst_packed` + `dst_meta` (`zero_point = true`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_repack_w4a8_mxu_zp_g32(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    dst_block_offset: usize,
    src_packed: &Buffer,
    src_scales: &Buffer,
    src_zp: &Buffer,
    dst_packed: &Buffer,
    dst_meta: &Buffer,
) -> Result<(), GpuError> {
    let (need_dst_p, need_dst_m) = mxu_q4_bytes(
        dst_block_offset * MXU_OUT_BLOCK + out_features,
        in_features,
        MxuGroupSize::G32,
    )?;
    let k_groups32 = in_features / Q4_GROUP32;
    let req_src_p = out_features * (in_features / 8) * 4;
    let req_src_s = out_features * k_groups32 * 2;
    let req_src_zp = out_features * k_groups32;
    if src_packed.len() < req_src_p
        || src_scales.len() < req_src_s
        || src_zp.len() < req_src_zp
        || dst_packed.len() < need_dst_p
        || dst_meta.len() < need_dst_m
    {
        return Err(GpuError::Encode(
            "q4_repack_w4a8_mxu_zp_g32 buffer too small".into(),
        ));
    }
    let n_blocks = out_features.div_ceil(MXU_OUT_BLOCK);
    encoder.bind(0, src_packed);
    encoder.bind(1, src_scales);
    encoder.bind(2, src_zp);
    encoder.bind(3, dst_packed);
    encoder.bind(4, dst_meta);
    encoder.set_u32x4(
        5,
        [
            out_features as u32,
            in_features as u32,
            dst_block_offset as u32,
            k_groups32 as u32,
        ],
    );
    encoder.dispatch_threadgroups(Q4_REPACK_W4A8_MXU_ZP_G32_KERNEL, k_groups32, n_blocks, 32)
}

/// Repack one or more `Q4` row-major slices (`[(out_f, packed, scales, u8_zero_points)]`)
/// sharing `in_features` into a single contiguous zero-point-centered [`MxuQ4Weight`].
pub fn repack_q4_zp_slices_to_mxu(
    device: &Device,
    in_features: usize,
    group_size: MxuGroupSize,
    slices: &[(usize, &Buffer, &Buffer, &Buffer)],
) -> Result<MxuQ4Weight, GpuError> {
    if slices.is_empty() {
        return Err(GpuError::Encode(
            "repack_q4_zp_slices_to_mxu requires at least one slice".into(),
        ));
    }
    let mut total_out = 0usize;
    for (idx, &(out_f, _, _, _)) in slices.iter().enumerate() {
        if out_f == 0 {
            return Err(GpuError::Encode(
                "repack_q4_zp_slices_to_mxu slice has zero out_features".into(),
            ));
        }
        if idx + 1 < slices.len() && !out_f.is_multiple_of(MXU_OUT_BLOCK) {
            return Err(GpuError::Encode(format!(
                "repack_q4_zp_slices_to_mxu non-final slice {idx} out_features ({out_f}) must be a multiple of {MXU_OUT_BLOCK}"
            )));
        }
        total_out = total_out.checked_add(out_f).ok_or_else(|| {
            GpuError::Encode("repack_q4_zp_slices_to_mxu total_out overflow".into())
        })?;
    }
    let (packed_bytes, meta_bytes) = mxu_q4_bytes(total_out, in_features, group_size)?;
    let dst_packed = device.buffer(packed_bytes)?;
    let dst_meta = device.buffer(meta_bytes)?;

    let encoder = device.encode()?;
    let mut blk_off = 0usize;
    let res = (|| -> Result<(), GpuError> {
        for &(out_f, sp, ss, szp) in slices {
            match group_size {
                MxuGroupSize::G64 => encode_q4_repack_w4a8_mxu_zp_g64(
                    &encoder,
                    out_f,
                    in_features,
                    blk_off,
                    sp,
                    ss,
                    szp,
                    &dst_packed,
                    &dst_meta,
                )?,
                MxuGroupSize::G32 => encode_q4_repack_w4a8_mxu_zp_g32(
                    &encoder,
                    out_f,
                    in_features,
                    blk_off,
                    sp,
                    ss,
                    szp,
                    &dst_packed,
                    &dst_meta,
                )?,
            }
            blk_off += out_f / MXU_OUT_BLOCK;
        }
        Ok(())
    })();
    let fin = encoder.finish();
    res?;
    fin?;

    Ok(MxuQ4Weight {
        packed: dst_packed,
        meta: dst_meta,
        out_features: total_out,
        in_features,
        group_size,
        zero_point: true,
    })
}

/// Encode fused `RMSNorm(x, weight, eps) -> (codes, scales)` (plus optional FP32 `normed_out`).
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    eps: f32,
    x: &Buffer,
    weight: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
    normed_out: Option<&Buffer>,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "rmsnorm_to_i8_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if x.len() < rows * cols * 4
        || weight.len() < cols * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "rmsnorm_to_i8_g64 buffer too small".into(),
        ));
    }
    let (flags, normed_buf) = match normed_out {
        Some(buf) => {
            if buf.len() < rows * cols * 4 {
                return Err(GpuError::Encode(
                    "rmsnorm_to_i8_g64 normed_out buffer too small".into(),
                ));
            }
            (1u32, buf)
        }
        None => (0u32, x),
    };
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, codes);
    encoder.bind(3, scales);
    encoder.bind(4, normed_buf);
    encoder.set_u32x4(5, [rows as u32, cols as u32, storage_rows as u32, flags]);
    encoder.set_f32(6, eps);
    encoder.dispatch_threadgroups(RMSNORM_TO_I8_G64_KERNEL, 1, rows, 256)
}

/// Encode fused `x += projected; RMSNorm(x, weight, eps) -> (codes, scales)`
/// (plus optional FP32 `normed_out`).
#[allow(clippy::too_many_arguments)]
pub fn encode_add_rmsnorm_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    eps: f32,
    x: &Buffer,
    projected: &Buffer,
    weight: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
    normed_out: Option<&Buffer>,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "add_rmsnorm_to_i8_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if x.len() < rows * cols * 4
        || projected.len() < rows * cols * 4
        || weight.len() < cols * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "add_rmsnorm_to_i8_g64 buffer too small".into(),
        ));
    }
    let (flags, normed_buf) = match normed_out {
        Some(buf) => {
            if buf.len() < rows * cols * 4 {
                return Err(GpuError::Encode(
                    "add_rmsnorm_to_i8_g64 normed_out buffer too small".into(),
                ));
            }
            (1u32, buf)
        }
        None => (0u32, x),
    };
    encoder.bind(0, x);
    encoder.bind(1, projected);
    encoder.bind(2, weight);
    encoder.bind(3, codes);
    encoder.bind(4, scales);
    encoder.bind(5, normed_buf);
    encoder.set_u32x4(6, [rows as u32, cols as u32, storage_rows as u32, flags]);
    encoder.set_f32(7, eps);
    encoder.dispatch_threadgroups(ADD_RMSNORM_TO_I8_G64_KERNEL, 1, rows, 256)
}

/// Encode fused BF16 residual add `x += f32(projected_bf16); RMSNorm(x, weight, eps) -> (codes, scales)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_add_rmsnorm_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    eps: f32,
    x: &Buffer,
    projected_bf16: &Buffer,
    weight: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "bf16_add_rmsnorm_to_i8_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if x.len() < rows * cols * 4
        || projected_bf16.len() < rows * cols * 2
        || weight.len() < cols * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "bf16_add_rmsnorm_to_i8_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, x);
    encoder.bind(1, projected_bf16);
    encoder.bind(2, weight);
    encoder.bind(3, codes);
    encoder.bind(4, scales);
    encoder.set_u32x3(5, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.set_f32(6, eps);
    encoder.dispatch_threadgroups(BF16_ADD_RMSNORM_TO_I8_G64_KERNEL, 1, rows, 256)
}

/// Encode register-cached single-pass `RMSNorm(x, weight, eps)` + `fwht32_in` -> `(codes, scales)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_fwht32_in_to_i8_g64_reg(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    eps: f32,
    x: &Buffer,
    weight: &Buffer,
    in_signs: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "rmsnorm_fwht32_in_to_i8_g64_reg cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if x.len() < rows * cols * 4
        || weight.len() < cols * 4
        || in_signs.len() < (cols / 32) * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "rmsnorm_fwht32_in_to_i8_g64_reg buffer too small".into(),
        ));
    }
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, in_signs);
    encoder.bind(3, codes);
    encoder.bind(4, scales);
    encoder.set_u32x3(5, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.set_f32(6, eps);
    encoder.dispatch_threadgroups(RMSNORM_FWHT32_IN_TO_I8_G64_REG_KERNEL, 1, rows, 256)
}

/// Encode fused BF16 residual add `x += f32(projected_bf16)` + `RMSNorm` + `fwht32_in` -> `(codes, scales)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_add_rmsnorm_fwht32_in_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    eps: f32,
    x: &Buffer,
    projected_bf16: &Buffer,
    weight: &Buffer,
    in_signs: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "bf16_add_rmsnorm_fwht32_in_to_i8_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if x.len() < rows * cols * 4
        || projected_bf16.len() < rows * cols * 2
        || weight.len() < cols * 4
        || in_signs.len() < (cols / 32) * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "bf16_add_rmsnorm_fwht32_in_to_i8_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, x);
    encoder.bind(1, projected_bf16);
    encoder.bind(2, weight);
    encoder.bind(3, in_signs);
    encoder.bind(4, codes);
    encoder.bind(5, scales);
    encoder.set_u32x3(6, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.set_f32(7, eps);
    encoder.dispatch_threadgroups(BF16_ADD_RMSNORM_FWHT32_IN_TO_I8_G64_KERNEL, 1, rows, 256)
}

/// Encode fused `SiLU(gate) * up` over concatenated BF16 `[rows, 2 * cols]` -> `(codes, scales)`.
pub fn encode_swiglu_concat_bf16_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate_up_bf16: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "swiglu_concat_bf16_to_i8_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if gate_up_bf16.len() < rows * cols * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "swiglu_concat_bf16_to_i8_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, gate_up_bf16);
    encoder.bind(1, codes);
    encoder.bind(2, scales);
    encoder.set_u32x3(3, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        SWIGLU_CONCAT_BF16_TO_I8_G64_KERNEL,
        cols.div_ceil(8 * Q4_GROUP),
        rows.div_ceil(4),
        128,
    )
}

/// Encode fused `SiLU(gate) * up` + `fwht32_in` over unrotated concatenated BF16 `[rows, 2 * cols]`
/// -> per-64-group INT8 `(codes, scales)`.
pub fn encode_swiglu_concat_bf16_fwht32_in_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate_up_bf16: &Buffer,
    in_signs: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "swiglu_concat_bf16_fwht32_in_to_i8_g64 cols ({cols}) must be a multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if gate_up_bf16.len() < rows * cols * 4
        || in_signs.len() < (cols / 32) * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "swiglu_concat_bf16_fwht32_in_to_i8_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, gate_up_bf16);
    encoder.bind(1, in_signs);
    encoder.bind(2, codes);
    encoder.bind(3, scales);
    encoder.set_u32x3(4, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        SWIGLU_CONCAT_BF16_FWHT32_IN_TO_I8_G64_KERNEL,
        (cols / Q4_GROUP).div_ceil(8),
        rows.div_ceil(4),
        128,
    )
}

/// Encode fused GDN per-head gated RMSNorm -> per-64-group INT8 `(codes, scales)` (`head_dim == 128`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_gate_to_i8_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
    delta_out: &Buffer,
    z: &Buffer,
    norm_weight: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if head_dim != 128 || num_heads == 0 {
        return Err(GpuError::Encode(format!(
            "gdn_norm_gate_to_i8_g64 requires head_dim=128 and non-zero heads (got heads={num_heads}, head_dim={head_dim})"
        )));
    }
    let cols = num_heads * head_dim;
    let storage_rows = w4a8_storage_rows(rows);
    if delta_out.len() < rows * cols * 4
        || z.len() < rows * cols * 4
        || norm_weight.len() < head_dim * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "gdn_norm_gate_to_i8_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, delta_out);
    encoder.bind(1, z);
    encoder.bind(2, norm_weight);
    encoder.bind(3, codes);
    encoder.bind(4, scales);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            num_heads as u32,
            head_dim as u32,
            storage_rows as u32,
        ],
    );
    encoder.set_f32(6, eps);
    encoder.set_u32x2(7, [0, 0]);
    encoder.dispatch_threadgroups(
        GDN_NORM_GATE_TO_I8_G64_KERNEL,
        num_heads.div_ceil(4),
        rows,
        128,
    )
}

/// Encode fused GDN per-head gated RMSNorm -> per-64-group INT8 `(codes, scales)` reading `z`
/// directly as strided BF16 from fused `qzba_bf16` (`[rows, z_row_stride]` at `z_col_offset`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_gate_to_i8_g64_zstrided(
    encoder: &Encoder<'_>,
    rows: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
    delta_out: &Buffer,
    delta_bf16: bool,
    qzba_bf16: &Buffer,
    z_col_offset: usize,
    z_row_stride: usize,
    norm_weight: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if head_dim != 128
        || num_heads == 0
        || z_row_stride == 0
        || z_col_offset >= 0x8000_0000
        || !z_col_offset.is_multiple_of(4)
        || !z_row_stride.is_multiple_of(4)
    {
        return Err(GpuError::Encode(format!(
            "gdn_norm_gate_to_i8_g64_zstrided invalid geometry (heads={num_heads}, head_dim={head_dim}, z_off={z_col_offset}, z_stride={z_row_stride})"
        )));
    }
    let cols = num_heads * head_dim;
    let storage_rows = w4a8_storage_rows(rows);
    let delta_elem_bytes = if delta_bf16 { 2 } else { 4 };
    if z_col_offset + cols > z_row_stride
        || delta_out.len() < rows * cols * delta_elem_bytes
        || qzba_bf16.len() < rows * z_row_stride * 2
        || norm_weight.len() < head_dim * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "gdn_norm_gate_to_i8_g64_zstrided buffer too small".into(),
        ));
    }
    let z_off_flag = (z_col_offset as u32) | if delta_bf16 { 0x8000_0000 } else { 0 };
    encoder.bind(0, delta_out);
    encoder.bind(1, qzba_bf16);
    encoder.bind(2, norm_weight);
    encoder.bind(3, codes);
    encoder.bind(4, scales);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            num_heads as u32,
            head_dim as u32,
            storage_rows as u32,
        ],
    );
    encoder.set_f32(6, eps);
    encoder.set_u32x2(7, [z_off_flag, z_row_stride as u32]);
    encoder.dispatch_threadgroups(
        GDN_NORM_GATE_TO_I8_G64_KERNEL,
        num_heads.div_ceil(4),
        rows,
        128,
    )
}

/// Encode fused GDN per-head gated RMSNorm + `fwht32_in` -> per-64-group INT8 `(codes, scales)`
/// (`head_dim == 128`, `4` heads/TG, `0 B` SRAM).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_gate_fwht32_in_to_i8_g64_vec4(
    encoder: &Encoder<'_>,
    rows: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
    delta_out: &Buffer,
    z: &Buffer,
    norm_weight: &Buffer,
    in_signs: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if head_dim != 128 || num_heads == 0 {
        return Err(GpuError::Encode(format!(
            "gdn_norm_gate_fwht32_in_to_i8_g64_vec4 requires head_dim=128 and non-zero heads (got heads={num_heads}, head_dim={head_dim})"
        )));
    }
    let cols = num_heads * head_dim;
    let storage_rows = w4a8_storage_rows(rows);
    if delta_out.len() < rows * cols * 4
        || z.len() < rows * cols * 4
        || norm_weight.len() < head_dim * 4
        || in_signs.len() < (cols / 32) * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "gdn_norm_gate_fwht32_in_to_i8_g64_vec4 buffer too small".into(),
        ));
    }
    encoder.bind(0, delta_out);
    encoder.bind(1, z);
    encoder.bind(2, norm_weight);
    encoder.bind(3, in_signs);
    encoder.bind(4, codes);
    encoder.bind(5, scales);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            num_heads as u32,
            head_dim as u32,
            storage_rows as u32,
        ],
    );
    encoder.set_f32(7, eps);
    encoder.set_u32x2(8, [0, 0]);
    encoder.dispatch_threadgroups(
        GDN_NORM_GATE_FWHT32_IN_TO_I8_G64_VEC4_KERNEL,
        num_heads.div_ceil(4),
        rows,
        128,
    )
}

/// Encode fused GDN per-head gated RMSNorm + `fwht32_in` -> per-64-group INT8 `(codes, scales)`
/// reading `z` directly as strided BF16 from fused `qzba_bf16` (`[rows, z_row_stride]` at `z_col_offset`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_gate_fwht32_in_to_i8_g64_vec4_zstrided(
    encoder: &Encoder<'_>,
    rows: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
    delta_out: &Buffer,
    delta_bf16: bool,
    qzba_bf16: &Buffer,
    z_col_offset: usize,
    z_row_stride: usize,
    norm_weight: &Buffer,
    in_signs: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if head_dim != 128
        || num_heads == 0
        || z_row_stride == 0
        || z_col_offset >= 0x8000_0000
        || !z_col_offset.is_multiple_of(4)
        || !z_row_stride.is_multiple_of(4)
    {
        return Err(GpuError::Encode(format!(
            "gdn_norm_gate_fwht32_in_to_i8_g64_vec4_zstrided invalid geometry (heads={num_heads}, head_dim={head_dim}, z_off={z_col_offset}, z_stride={z_row_stride})"
        )));
    }
    let cols = num_heads * head_dim;
    let storage_rows = w4a8_storage_rows(rows);
    let delta_elem_bytes = if delta_bf16 { 2 } else { 4 };
    if z_col_offset + cols > z_row_stride
        || delta_out.len() < rows * cols * delta_elem_bytes
        || qzba_bf16.len() < rows * z_row_stride * 2
        || norm_weight.len() < head_dim * 4
        || in_signs.len() < (cols / 32) * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "gdn_norm_gate_fwht32_in_to_i8_g64_vec4_zstrided buffer too small".into(),
        ));
    }
    let z_off_flag = (z_col_offset as u32) | if delta_bf16 { 0x8000_0000 } else { 0 };
    encoder.bind(0, delta_out);
    encoder.bind(1, qzba_bf16);
    encoder.bind(2, norm_weight);
    encoder.bind(3, in_signs);
    encoder.bind(4, codes);
    encoder.bind(5, scales);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            num_heads as u32,
            head_dim as u32,
            storage_rows as u32,
        ],
    );
    encoder.set_f32(7, eps);
    encoder.set_u32x2(8, [z_off_flag, z_row_stride as u32]);
    encoder.dispatch_threadgroups(
        GDN_NORM_GATE_FWHT32_IN_TO_I8_G64_VEC4_KERNEL,
        num_heads.div_ceil(4),
        rows,
        128,
    )
}

/// Encode fused `attn_out * sigmoid(output_gate)` + `fwht32_in` -> per-64-group INT8 `(codes, scales)`
/// (`8` 64-element groups = `512` cols per `128`-thread TG, `0 B` SRAM).
#[allow(clippy::too_many_arguments)]
pub fn encode_mul_sigmoid_fwht32_in_to_i8_g64_vec4(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    attn_out: &Buffer,
    output_gate: &Buffer,
    in_signs: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "mul_sigmoid_fwht32_in_to_i8_g64_vec4 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if attn_out.len() < rows * cols * 4
        || output_gate.len() < rows * cols * 4
        || in_signs.len() < (cols / 32) * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "mul_sigmoid_fwht32_in_to_i8_g64_vec4 buffer too small".into(),
        ));
    }
    encoder.bind(0, attn_out);
    encoder.bind(1, output_gate);
    encoder.bind(2, in_signs);
    encoder.bind(3, codes);
    encoder.bind(4, scales);
    encoder.set_u32x3(5, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        MUL_SIGMOID_FWHT32_IN_TO_I8_G64_VEC4_KERNEL,
        (cols / Q4_GROUP).div_ceil(8),
        rows,
        128,
    )
}

/// Encode dynamic per-32-group FP32 -> natural INT8 `(codes, scales)`.
pub fn encode_f32_to_i8_g32(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x_f32: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP32) {
        return Err(GpuError::Encode(format!(
            "f32_to_i8_g32 cols ({cols}) must be a non-zero multiple of {Q4_GROUP32}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if x_f32.len() < rows * cols * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP32) * storage_rows * 8
    {
        return Err(GpuError::Encode("f32_to_i8_g32 buffer too small".into()));
    }
    encoder.bind(0, x_f32);
    encoder.bind(1, codes);
    encoder.bind(2, scales);
    encoder.set_u32x3(3, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        F32_TO_I8_G32_KERNEL,
        (cols / Q4_GROUP32).div_ceil(8),
        rows,
        64,
    )
}

/// Encode fused `fwht32_in` (`H_32 * (in_signs * x)`) -> per-32-group natural INT8 `(codes, scales)`.
pub fn encode_fwht32_in_to_i8_g32(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x_f32: &Buffer,
    in_signs: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP32) {
        return Err(GpuError::Encode(format!(
            "fwht32_in_to_i8_g32 cols ({cols}) must be a non-zero multiple of {Q4_GROUP32}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if x_f32.len() < rows * cols * 4
        || in_signs.len() < (cols / 32) * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP32) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "fwht32_in_to_i8_g32 buffer too small".into(),
        ));
    }
    encoder.bind(0, x_f32);
    encoder.bind(1, in_signs);
    encoder.bind(2, codes);
    encoder.bind(3, scales);
    encoder.set_u32x3(4, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        FWHT32_IN_TO_I8_G32_KERNEL,
        (cols / Q4_GROUP32).div_ceil(8),
        rows,
        64,
    )
}

/// Encode fused shortcut (`None` / `Copy` / `Add`), affine RMSNorm (`weight` and optional `bias`),
/// and optional `fwht32_in` into per-32-group natural INT8 `(codes, scales)`, with optional FP32
/// pre-RHT `normed_out` writeback.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_affine_to_i8_g32(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    eps: f32,
    shortcut: MxuNormShortcut,
    x: &Buffer,
    residual: Option<&Buffer>,
    weight: &Buffer,
    bias: Option<&Buffer>,
    in_signs: Option<&Buffer>,
    codes: &Buffer,
    scales: &Buffer,
    normed_out: Option<&Buffer>,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP32) {
        return Err(GpuError::Encode(format!(
            "rmsnorm_affine_to_i8_g32 cols ({cols}) must be a non-zero multiple of {Q4_GROUP32}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if x.len() < rows * cols * 4
        || weight.len() < cols * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP32) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "rmsnorm_affine_to_i8_g32 buffer too small".into(),
        ));
    }
    let (mut flags, res_buf) = match shortcut {
        MxuNormShortcut::None => (0u32, x),
        MxuNormShortcut::Copy => {
            let r = residual.ok_or_else(|| {
                GpuError::Encode("rmsnorm_affine_to_i8_g32 Copy requires residual buffer".into())
            })?;
            if r.len() < rows * cols * 4 {
                return Err(GpuError::Encode(
                    "rmsnorm_affine_to_i8_g32 residual buffer too small".into(),
                ));
            }
            (1u32, r)
        }
        MxuNormShortcut::Add => {
            let r = residual.ok_or_else(|| {
                GpuError::Encode("rmsnorm_affine_to_i8_g32 Add requires residual buffer".into())
            })?;
            if r.len() < rows * cols * 4 {
                return Err(GpuError::Encode(
                    "rmsnorm_affine_to_i8_g32 residual buffer too small".into(),
                ));
            }
            (2u32, r)
        }
    };
    let bias_buf = if let Some(b) = bias {
        if b.len() < cols * 4 {
            return Err(GpuError::Encode(
                "rmsnorm_affine_to_i8_g32 bias buffer too small".into(),
            ));
        }
        flags |= 4u32;
        b
    } else {
        weight
    };
    let signs_buf = if let Some(s) = in_signs {
        if s.len() < (cols / 32) * 4 {
            return Err(GpuError::Encode(
                "rmsnorm_affine_to_i8_g32 in_signs buffer too small".into(),
            ));
        }
        flags |= 8u32;
        s
    } else {
        weight
    };
    let normed_buf = if let Some(n) = normed_out {
        if n.len() < rows * cols * 4 {
            return Err(GpuError::Encode(
                "rmsnorm_affine_to_i8_g32 normed_out buffer too small".into(),
            ));
        }
        flags |= 16u32;
        n
    } else {
        x
    };

    encoder.bind(0, x);
    encoder.bind(1, res_buf);
    encoder.bind(2, weight);
    encoder.bind(3, bias_buf);
    encoder.bind(4, signs_buf);
    encoder.bind(5, codes);
    encoder.bind(6, scales);
    encoder.bind(7, normed_buf);
    encoder.set_u32x4(8, [rows as u32, cols as u32, storage_rows as u32, flags]);
    encoder.set_f32(9, eps);
    let threads = if cols <= 2048 { 128 } else { 256 };
    encoder.dispatch_threadgroups(RMSNORM_AFFINE_TO_I8_G32_KERNEL, 1, rows, threads)
}

/// Encode fused `SiLU(gate) * up` + `fwht32_in` over unrotated concatenated BF16 `[rows, 2 * cols]`
/// -> per-32-group INT8 `(codes, scales)`.
pub fn encode_swiglu_concat_bf16_fwht32_in_to_i8_g32(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate_up_bf16: &Buffer,
    in_signs: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP32) {
        return Err(GpuError::Encode(format!(
            "swiglu_concat_bf16_fwht32_in_to_i8_g32 cols ({cols}) must be a multiple of {Q4_GROUP32}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if gate_up_bf16.len() < rows * cols * 4
        || in_signs.len() < (cols / 32) * 4
        || codes.len() < rows * cols
        || scales.len() < (cols / Q4_GROUP32) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "swiglu_concat_bf16_fwht32_in_to_i8_g32 buffer too small".into(),
        ));
    }
    encoder.bind(0, gate_up_bf16);
    encoder.bind(1, in_signs);
    encoder.bind(2, codes);
    encoder.bind(3, scales);
    encoder.set_u32x3(4, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        SWIGLU_CONCAT_BF16_FWHT32_IN_TO_I8_G32_KERNEL,
        (cols / Q4_GROUP32).div_ceil(8),
        rows,
        64,
    )
}

/// Encode fused output RHT + 4-way column split (`[rows, c0 + c1 + c2 + c3]` -> `dst0..dst3`).
#[allow(clippy::too_many_arguments)]
pub fn encode_fwht32_out_split4_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: [usize; 4],
    src: &Buffer,
    out_signs: &Buffer,
    dsts: [&Buffer; 4],
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let total_cols = cols[0] + cols[1] + cols[2] + cols[3];
    if total_cols == 0 || !total_cols.is_multiple_of(MXU_OUT_BLOCK) {
        return Err(GpuError::Encode(format!(
            "fwht32_out_split4_f32 total_cols ({total_cols}) must be a non-zero multiple of {MXU_OUT_BLOCK}"
        )));
    }
    if src.len() < rows * total_cols * 4
        || out_signs.len() < (total_cols / 32) * 4
        || dsts[0].len() < rows * cols[0] * 4
        || dsts[1].len() < rows * cols[1] * 4
        || dsts[2].len() < rows * cols[2] * 4
        || dsts[3].len() < rows * cols[3] * 4
    {
        return Err(GpuError::Encode(
            "fwht32_out_split4_f32 buffer too small".into(),
        ));
    }
    encoder.bind(0, src);
    encoder.bind(1, out_signs);
    encoder.bind(2, dsts[0]);
    encoder.bind(3, dsts[1]);
    encoder.bind(4, dsts[2]);
    encoder.bind(5, dsts[3]);
    encoder.set_u32x4(
        6,
        [rows as u32, cols[0] as u32, cols[1] as u32, cols[2] as u32],
    );
    encoder.set_u32(7, cols[3] as u32);
    let blocks_per_tg = if cols.iter().all(|c| c.is_multiple_of(4)) {
        16
    } else {
        4
    };
    encoder.dispatch_threadgroups(
        FWHT32_OUT_SPLIT4_F32_KERNEL,
        (total_cols / 32).div_ceil(blocks_per_tg),
        rows,
        128,
    )
}

/// Encode BF16 3-way column split (`[rows, c0 + c1 + c2]` `BF16` -> `dst0..dst2` `F32`).
pub fn encode_split3_bf16_to_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: [usize; 3],
    src_bf16: &Buffer,
    dsts: [&Buffer; 3],
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let total_cols = cols[0] + cols[1] + cols[2];
    if total_cols == 0 {
        return Err(GpuError::Encode(
            "split3_bf16_to_f32 total_cols must be non-zero".into(),
        ));
    }
    if src_bf16.len() < rows * total_cols * 2
        || dsts[0].len() < rows * cols[0] * 4
        || dsts[1].len() < rows * cols[1] * 4
        || dsts[2].len() < rows * cols[2] * 4
    {
        return Err(GpuError::Encode(
            "split3_bf16_to_f32 buffer too small".into(),
        ));
    }
    encoder.bind(0, src_bf16);
    encoder.bind(1, dsts[0]);
    encoder.bind(2, dsts[1]);
    encoder.bind(3, dsts[2]);
    encoder.set_u32x4(
        4,
        [rows as u32, cols[0] as u32, cols[1] as u32, cols[2] as u32],
    );
    let cols_per_tg = if cols.iter().all(|c| c.is_multiple_of(4)) {
        512
    } else {
        128
    };
    encoder.dispatch_threadgroups(
        SPLIT3_BF16_TO_F32_KERNEL,
        total_cols.div_ceil(cols_per_tg),
        rows,
        128,
    )
}

/// Encode BF16 4-way column split (`[rows, c0 + c1 + c2 + c3]` `BF16` -> `dst0..dst3` `F32`).
pub fn encode_split4_bf16_to_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: [usize; 4],
    src_bf16: &Buffer,
    dsts: [&Buffer; 4],
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let total_cols = cols[0] + cols[1] + cols[2] + cols[3];
    if total_cols == 0 {
        return Err(GpuError::Encode(
            "split4_bf16_to_f32 total_cols must be non-zero".into(),
        ));
    }
    if src_bf16.len() < rows * total_cols * 2
        || dsts[0].len() < rows * cols[0] * 4
        || dsts[1].len() < rows * cols[1] * 4
        || dsts[2].len() < rows * cols[2] * 4
        || dsts[3].len() < rows * cols[3] * 4
    {
        return Err(GpuError::Encode(
            "split4_bf16_to_f32 buffer too small".into(),
        ));
    }
    encoder.bind(0, src_bf16);
    encoder.bind(1, dsts[0]);
    encoder.bind(2, dsts[1]);
    encoder.bind(3, dsts[2]);
    encoder.bind(4, dsts[3]);
    encoder.set_u32x4(
        5,
        [rows as u32, cols[0] as u32, cols[1] as u32, cols[2] as u32],
    );
    encoder.set_u32(6, cols[3] as u32);
    let cols_per_tg = if cols.iter().all(|c| c.is_multiple_of(4)) {
        512
    } else {
        128
    };
    encoder.dispatch_threadgroups(
        SPLIT4_BF16_TO_F32_KERNEL,
        total_cols.div_ceil(cols_per_tg),
        rows,
        128,
    )
}

const MXU_M128_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_M128_KERNEL,
    Q4_MATMUL_W4A8_MXU_M128_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M128_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M128_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M128_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M128_FWHT32_ADD_KERNEL,
];

const MXU_M64_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_M64_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64_FWHT32_ADD_KERNEL,
];

const MXU_M64N128_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_M64N128_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64N128_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64N128_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64N128_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64N128_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M64N128_FWHT32_ADD_KERNEL,
];

const MXU_M32N64_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_M32N64_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32N64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32N64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32N64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32N64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32N64_FWHT32_ADD_KERNEL,
];

const MXU_M32_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_M32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M32_FWHT32_ADD_KERNEL,
];

const MXU_M16_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_M16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_FWHT32_ADD_KERNEL,
];

const MXU_M16_SK8_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_M16_SK8_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_SK8_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_SK8_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_SK8_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_SK8_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_M16_SK8_FWHT32_ADD_KERNEL,
];

const MXU_ZP_M128_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_ZP_M128_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M128_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M128_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M128_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M128_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M128_FWHT32_ADD_KERNEL,
];

const MXU_ZP_M64_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_ZP_M64_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64_FWHT32_ADD_KERNEL,
];

const MXU_ZP_M64N128_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M64N128_FWHT32_ADD_KERNEL,
];

const MXU_ZP_M32N64_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32N64_FWHT32_ADD_KERNEL,
];

const MXU_ZP_M32_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_ZP_M32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M32_FWHT32_ADD_KERNEL,
];

const MXU_ZP_M16_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_ZP_M16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_FWHT32_ADD_KERNEL,
];

const MXU_ZP_M16_SK8_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_ZP_M16_SK8_FWHT32_ADD_KERNEL,
];

const MXU_GEMV_G64_TABLE: [&str; 6] = [
    Q4_GEMV_MXU_G64_KERNEL,
    Q4_GEMV_MXU_G64_BF16_KERNEL,
    Q4_GEMV_MXU_G64_ADD_KERNEL,
    Q4_GEMV_MXU_G64_FWHT32_KERNEL,
    Q4_GEMV_MXU_G64_FWHT32_BF16_KERNEL,
    Q4_GEMV_MXU_G64_FWHT32_ADD_KERNEL,
];

const MXU_G32_M64_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_G32_M64_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M64_FWHT32_ADD_KERNEL,
];

const MXU_G32_M32_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_G32_M32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M32_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M32_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M32_FWHT32_ADD_KERNEL,
];

const MXU_G32_M16_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_G32_M16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_FWHT32_ADD_KERNEL,
];

const MXU_G32_M16_SK8_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_M16_SK8_FWHT32_ADD_KERNEL,
];

const MXU_G32_ZP_M64_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M64_FWHT32_ADD_KERNEL,
];

const MXU_G32_ZP_M32_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M32_FWHT32_ADD_KERNEL,
];

const MXU_G32_ZP_M16_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_FWHT32_ADD_KERNEL,
];

const MXU_G32_ZP_M16_SK8_TABLE: [&str; 6] = [
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_ADD_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_FWHT32_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_FWHT32_BF16_KERNEL,
    Q4_MATMUL_W4A8_MXU_G32_ZP_M16_SK8_FWHT32_ADD_KERNEL,
];

const MXU_GEMV_G32_TABLE: [&str; 6] = [
    Q4_GEMV_MXU_G32_KERNEL,
    Q4_GEMV_MXU_G32_BF16_KERNEL,
    Q4_GEMV_MXU_G32_ADD_KERNEL,
    Q4_GEMV_MXU_G32_FWHT32_KERNEL,
    Q4_GEMV_MXU_G32_FWHT32_BF16_KERNEL,
    Q4_GEMV_MXU_G32_FWHT32_ADD_KERNEL,
];

fn select_auto_schedule(rows: usize, out_features: usize, in_features: usize) -> MxuSchedule {
    if rows <= 16 {
        if out_features <= 3072 || out_features >= 12288 || in_features >= 12288 {
            MxuSchedule::M16Sk8
        } else {
            MxuSchedule::M16Sk4
        }
    } else if rows <= 64 {
        MxuSchedule::M32Sk2
    } else if rows >= 193 && out_features >= 4096 {
        // Above `M_ridge(MXU W4A8) ~ 58`, cold multi-layer weights (`13.8 GiB >> SLC`) are
        // DRAM-bandwidth bound under `BM = 32` (`1.79x` DRAM/MXU) and borderline under `BM = 64`
        // (`0.90x`), whereas `M128` (`BM = 128, BN = 32`, `4x` L1 weight reuse) halves DRAM weight
        // reads (`0.45x` DRAM/MXU) while still launching `>= 320` TGs (`>= 8` waves on 40 cores).
        MxuSchedule::M128
    } else {
        MxuSchedule::M64N128
    }
}

/// Dispatch MXU-repacked `Q4G64` or `Q4G32` W4A8 matmul over pre-quantized `(x_codes, x_scales)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_w4a8_mxu(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x_codes: &Buffer,
    x_scales: &Buffer,
    weight: &MxuQ4Weight,
    out: &Buffer,
    out_stride: usize,
    out_bias_bf16: Option<&Buffer>,
    epilogue: MxuEpilogue<'_>,
    schedule: MxuSchedule,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let out_features = weight.out_features;
    let out_stride = if out_stride == 0 {
        out_features
    } else {
        out_stride
    };
    let gs = weight.group_size.elements();
    if in_features == 0
        || in_features > weight.in_features
        || !in_features.is_multiple_of(gs)
        || out_stride < out_features
    {
        return Err(GpuError::Encode(format!(
            "encode_q4_matmul_w4a8_mxu invalid dims: rows={rows}, out={out_features}, out_stride={out_stride}, in={in_features}, weight_in={}",
            weight.in_features
        )));
    }
    if let Some(signs) = epilogue.out_signs() {
        if !out_features.is_multiple_of(MXU_OUT_BLOCK) || signs.len() < (out_features / 32) * 4 {
            return Err(GpuError::Encode(
                "encode_q4_matmul_w4a8_mxu fwht32 epilogue requires 32-aligned out_features and valid out_signs".into(),
            ));
        }
    }
    let chosen = match schedule {
        MxuSchedule::Auto => {
            let auto = select_auto_schedule(rows, out_features, in_features);
            if matches!(
                auto,
                MxuSchedule::M32N64 | MxuSchedule::M64N128 | MxuSchedule::M128
            ) && x_codes.len() < super::w4a8_codes_bytes(rows, in_features)
            {
                MxuSchedule::M64
            } else {
                auto
            }
        }
        explicit => explicit,
    };
    let storage_rows = w4a8_storage_rows(rows);
    let need_codes = if matches!(chosen, MxuSchedule::M64N128 | MxuSchedule::M128) {
        super::w4a8_codes_bytes(rows, in_features)
    } else if chosen == MxuSchedule::M64 {
        rows * in_features
    } else {
        storage_rows * in_features
    };
    let need_scales = (in_features / gs) * storage_rows * 8;
    let elem_bytes = if epilogue.is_bf16_out() {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let need_out = ((rows - 1) * out_stride + out_features) * elem_bytes;
    if x_codes.len() < need_codes || x_scales.len() < need_scales || out.len() < need_out {
        return Err(GpuError::Encode(format!(
            "encode_q4_matmul_w4a8_mxu buffer too small (codes {}/{need_codes}, scales {}/{need_scales}, out {}/{need_out})",
            x_codes.len(),
            x_scales.len(),
            out.len()
        )));
    }

    let mut flags = if weight.zero_point { 2u32 } else { 0u32 };
    let bias_buf = if let Some(b) = out_bias_bf16 {
        if b.len() < out_features * 2 {
            return Err(GpuError::Encode(
                "encode_q4_matmul_w4a8_mxu out_bias_bf16 too small".into(),
            ));
        }
        flags |= 1u32;
        b
    } else {
        &weight.meta
    };
    let signs_buf = epilogue.out_signs().unwrap_or(&weight.meta);
    let k_groups_total = weight.in_features / gs;
    let epi_idx = epilogue.index();
    let zp = weight.zero_point;

    encoder.bind(0, x_codes);
    encoder.bind(1, x_scales);
    encoder.bind(2, &weight.packed);
    encoder.bind(3, &weight.meta);
    encoder.bind(4, out);
    encoder.bind(5, signs_buf);
    encoder.bind(6, bias_buf);
    encoder.set_u32x4(
        7,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            storage_rows as u32,
        ],
    );

    match weight.group_size {
        MxuGroupSize::G64 => match chosen {
            MxuSchedule::M16Sk8 => {
                let table = if zp {
                    &MXU_ZP_M16_SK8_TABLE
                } else {
                    &MXU_M16_SK8_TABLE
                };
                encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                encoder.dispatch_threadgroups(
                    table[epi_idx],
                    out_features.div_ceil(32),
                    rows.div_ceil(16),
                    256,
                )
            }
            MxuSchedule::M16Sk4 => {
                let table = if zp {
                    &MXU_ZP_M16_TABLE
                } else {
                    &MXU_M16_TABLE
                };
                encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                encoder.dispatch_threadgroups(
                    table[epi_idx],
                    out_features.div_ceil(32),
                    rows.div_ceil(16),
                    128,
                )
            }
            MxuSchedule::M32Sk2 => {
                let table = if zp {
                    &MXU_ZP_M32_TABLE
                } else {
                    &MXU_M32_TABLE
                };
                encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                encoder.dispatch_threadgroups(
                    table[epi_idx],
                    out_features.div_ceil(32),
                    rows.div_ceil(32),
                    128,
                )
            }
            MxuSchedule::M32N64 => {
                let table = if zp {
                    &MXU_ZP_M32N64_TABLE
                } else {
                    &MXU_M32N64_TABLE
                };
                let col_tiles = out_features.div_ceil(64);
                let row_tiles = rows.div_ceil(32);
                let total_tiles = col_tiles * row_tiles;
                if total_tiles >= 16 {
                    encoder.set_u32x4(
                        8,
                        [
                            out_stride as u32,
                            k_groups_total as u32,
                            flags | (16u32 << 8),
                            0,
                        ],
                    );
                    encoder.dispatch_threadgroups(table[epi_idx], 16, total_tiles.div_ceil(16), 128)
                } else {
                    encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                    encoder.dispatch_threadgroups(table[epi_idx], col_tiles, row_tiles, 128)
                }
            }
            MxuSchedule::M64 => {
                let table = if zp {
                    &MXU_ZP_M64_TABLE
                } else {
                    &MXU_M64_TABLE
                };
                let col_tiles = out_features.div_ceil(64);
                let row_tiles = rows.div_ceil(64);
                let total_tiles = col_tiles * row_tiles;
                if total_tiles >= 16 {
                    encoder.set_u32x4(
                        8,
                        [
                            out_stride as u32,
                            k_groups_total as u32,
                            flags | (16u32 << 8),
                            0,
                        ],
                    );
                    encoder.dispatch_threadgroups(table[epi_idx], 16, total_tiles.div_ceil(16), 128)
                } else {
                    encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                    encoder.dispatch_threadgroups(table[epi_idx], col_tiles, row_tiles, 128)
                }
            }
            MxuSchedule::M32N128 => {
                let table = if zp {
                    &MXU_ZP_M64N128_TABLE
                } else {
                    &MXU_M64N128_TABLE
                };
                let col_tiles = out_features.div_ceil(128);
                let row_tiles = rows.div_ceil(32);
                let total_tiles = col_tiles * row_tiles;
                let mode_flags = flags | 4u32;
                if total_tiles >= 16 {
                    encoder.set_u32x4(
                        8,
                        [
                            out_stride as u32,
                            k_groups_total as u32,
                            mode_flags | (16u32 << 8),
                            0,
                        ],
                    );
                    encoder.dispatch_threadgroups(table[epi_idx], 16, total_tiles.div_ceil(16), 128)
                } else {
                    encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, mode_flags, 0]);
                    encoder.dispatch_threadgroups(table[epi_idx], col_tiles, row_tiles, 128)
                }
            }
            MxuSchedule::M64N128 => {
                let table = if zp {
                    &MXU_ZP_M64N128_TABLE
                } else {
                    &MXU_M64N128_TABLE
                };
                let col_tiles = out_features.div_ceil(64);
                let row_tiles = rows.div_ceil(64);
                let total_tiles = col_tiles * row_tiles;
                if total_tiles >= 16 {
                    encoder.set_u32x4(
                        8,
                        [
                            out_stride as u32,
                            k_groups_total as u32,
                            flags | (16u32 << 8),
                            0,
                        ],
                    );
                    encoder.dispatch_threadgroups(table[epi_idx], 16, total_tiles.div_ceil(16), 128)
                } else {
                    encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                    encoder.dispatch_threadgroups(table[epi_idx], col_tiles, row_tiles, 128)
                }
            }
            MxuSchedule::M128 | MxuSchedule::Auto => {
                let m128_table = if zp {
                    &MXU_ZP_M128_TABLE
                } else {
                    &MXU_M128_TABLE
                };
                // Only split a tiny `<= 16`-row spillover (`e.g. 515 = 512 + 3`) where `M16`
                // costs `< 28 ms` vs `65 ms` for an extra `128`-row tile; larger tails (`35` rows)
                // are faster inside a single `M128` launch (`1x` DRAM weight sweep).
                let tail_rows = if schedule == MxuSchedule::Auto && rows > 128 {
                    let rem = rows % 128;
                    if (1..=16).contains(&rem) {
                        rem
                    } else {
                        0
                    }
                } else {
                    0
                };
                let main_rows = rows - tail_rows;
                if tail_rows > 0 {
                    encoder.set_u32x4(
                        7,
                        [
                            main_rows as u32,
                            out_features as u32,
                            in_features as u32,
                            storage_rows as u32,
                        ],
                    );
                }
                let col_tiles = out_features.div_ceil(32);
                let row_tiles = main_rows.div_ceil(128);
                let total_tiles = col_tiles * row_tiles;
                if total_tiles >= 16 {
                    encoder.set_u32x4(
                        8,
                        [
                            out_stride as u32,
                            k_groups_total as u32,
                            flags | (16u32 << 8),
                            0,
                        ],
                    );
                    encoder.dispatch_threadgroups(
                        m128_table[epi_idx],
                        16,
                        total_tiles.div_ceil(16),
                        128,
                    )?;
                } else {
                    encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                    encoder.dispatch_threadgroups(
                        m128_table[epi_idx],
                        col_tiles,
                        row_tiles,
                        128,
                    )?;
                }
                if tail_rows == 0 {
                    Ok(())
                } else {
                    encoder.bind_at(0, x_codes, main_rows * in_features);
                    encoder.bind_at(1, x_scales, main_rows * 8);
                    encoder.bind_at(4, out, main_rows * out_stride * elem_bytes);
                    encoder.set_u32x4(
                        7,
                        [
                            tail_rows as u32,
                            out_features as u32,
                            in_features as u32,
                            storage_rows as u32,
                        ],
                    );
                    if tail_rows <= 16 {
                        let use_sk8 =
                            out_features <= 3072 || out_features >= 12288 || in_features >= 12288;
                        let (tail_table, th) = match (zp, use_sk8) {
                            (true, true) => (&MXU_ZP_M16_SK8_TABLE, 256),
                            (false, true) => (&MXU_M16_SK8_TABLE, 256),
                            (true, false) => (&MXU_ZP_M16_TABLE, 128),
                            (false, false) => (&MXU_M16_TABLE, 128),
                        };
                        encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                        encoder.dispatch_threadgroups(
                            tail_table[epi_idx],
                            out_features.div_ceil(32),
                            1,
                            th,
                        )
                    } else if tail_rows <= 32 {
                        let tail_table = if zp {
                            &MXU_ZP_M32_TABLE
                        } else {
                            &MXU_M32_TABLE
                        };
                        encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                        encoder.dispatch_threadgroups(
                            tail_table[epi_idx],
                            out_features.div_ceil(32),
                            1,
                            128,
                        )
                    } else {
                        let tail_table = if zp {
                            &MXU_ZP_M64N128_TABLE
                        } else {
                            &MXU_M64N128_TABLE
                        };
                        let t_cols = out_features.div_ceil(64);
                        if t_cols >= 16 {
                            encoder.set_u32x4(
                                8,
                                [
                                    out_stride as u32,
                                    k_groups_total as u32,
                                    flags | (16u32 << 8),
                                    0,
                                ],
                            );
                            encoder.dispatch_threadgroups(
                                tail_table[epi_idx],
                                16,
                                t_cols.div_ceil(16),
                                128,
                            )
                        } else {
                            encoder
                                .set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                            encoder.dispatch_threadgroups(tail_table[epi_idx], t_cols, 1, 128)
                        }
                    }
                }
            }
        },
        MxuGroupSize::G32 => match chosen {
            MxuSchedule::M16Sk8 => {
                let table = if zp {
                    &MXU_G32_ZP_M16_SK8_TABLE
                } else {
                    &MXU_G32_M16_SK8_TABLE
                };
                encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                encoder.dispatch_threadgroups(
                    table[epi_idx],
                    out_features.div_ceil(32),
                    rows.div_ceil(16),
                    256,
                )
            }
            MxuSchedule::M16Sk4 => {
                let table = if zp {
                    &MXU_G32_ZP_M16_TABLE
                } else {
                    &MXU_G32_M16_TABLE
                };
                encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                encoder.dispatch_threadgroups(
                    table[epi_idx],
                    out_features.div_ceil(32),
                    rows.div_ceil(16),
                    128,
                )
            }
            MxuSchedule::M32Sk2 => {
                let table = if zp {
                    &MXU_G32_ZP_M32_TABLE
                } else {
                    &MXU_G32_M32_TABLE
                };
                encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                encoder.dispatch_threadgroups(
                    table[epi_idx],
                    out_features.div_ceil(32),
                    rows.div_ceil(32),
                    128,
                )
            }
            _ => {
                let table = if zp {
                    &MXU_G32_ZP_M64_TABLE
                } else {
                    &MXU_G32_M64_TABLE
                };
                let col_tiles = out_features.div_ceil(64);
                let row_tiles = rows.div_ceil(64);
                let total_tiles = col_tiles * row_tiles;
                if total_tiles >= 16 {
                    encoder.set_u32x4(
                        8,
                        [
                            out_stride as u32,
                            k_groups_total as u32,
                            flags | (16u32 << 8),
                            0,
                        ],
                    );
                    encoder.dispatch_threadgroups(table[epi_idx], 16, total_tiles.div_ceil(16), 128)
                } else {
                    encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
                    encoder.dispatch_threadgroups(table[epi_idx], col_tiles, row_tiles, 128)
                }
            }
        },
    }
}

/// Dispatch MXU-repacked `Q4G64` or `Q4G32` GEMV (`rows == 1` or tiny row count) over FP32 `x`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_gemv_mxu(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x_f32: &Buffer,
    weight: &MxuQ4Weight,
    out: &Buffer,
    out_stride: usize,
    out_bias_bf16: Option<&Buffer>,
    epilogue: MxuEpilogue<'_>,
) -> Result<(), GpuError> {
    encode_q4_gemv_mxu_ext(
        encoder,
        rows,
        in_features,
        x_f32,
        None,
        false,
        weight,
        out,
        out_stride,
        out_bias_bf16,
        epilogue,
    )
}

/// Dispatch MXU-repacked `Q4G64` or `Q4G32` GEMV with optional fused input `fwht32` (`in_signs`)
/// and optional concatenated BF16 SwiGLU (`[rows, 2 * in_features]`) input (`Q4G32`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_gemv_mxu_ext(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x: &Buffer,
    in_signs: Option<&Buffer>,
    swiglu_concat_bf16: bool,
    weight: &MxuQ4Weight,
    out: &Buffer,
    out_stride: usize,
    out_bias_bf16: Option<&Buffer>,
    epilogue: MxuEpilogue<'_>,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let out_features = weight.out_features;
    let out_stride = if out_stride == 0 {
        out_features
    } else {
        out_stride
    };
    let gs = weight.group_size.elements();
    if in_features == 0
        || in_features > weight.in_features
        || !in_features.is_multiple_of(gs)
        || out_stride < out_features
        || ((in_signs.is_some() || swiglu_concat_bf16) && weight.group_size != MxuGroupSize::G32)
    {
        return Err(GpuError::Encode(
            "encode_q4_gemv_mxu invalid dimensions".into(),
        ));
    }
    if let Some(signs) = epilogue.out_signs() {
        if !out_features.is_multiple_of(MXU_OUT_BLOCK) || signs.len() < (out_features / 32) * 4 {
            return Err(GpuError::Encode(
                "encode_q4_gemv_mxu fwht32 epilogue requires 32-aligned out_features and valid out_signs".into(),
            ));
        }
    }
    let elem_bytes = if epilogue.is_bf16_out() { 2 } else { 4 };
    let need_x = rows * in_features * 4;
    if x.len() < need_x || out.len() < ((rows - 1) * out_stride + out_features) * elem_bytes {
        return Err(GpuError::Encode(
            "encode_q4_gemv_mxu buffer too small".into(),
        ));
    }
    let mut flags = if weight.zero_point { 2u32 } else { 0u32 };
    let bias_buf = if let Some(b) = out_bias_bf16 {
        if b.len() < out_features * 2 {
            return Err(GpuError::Encode(
                "encode_q4_gemv_mxu out_bias_bf16 too small".into(),
            ));
        }
        flags |= 1u32;
        b
    } else {
        &weight.meta
    };
    let in_signs_buf = if let Some(s) = in_signs {
        if s.len() < (in_features / 32) * 4 {
            return Err(GpuError::Encode(
                "encode_q4_gemv_mxu in_signs too small".into(),
            ));
        }
        flags |= 4u32;
        s
    } else {
        &weight.meta
    };
    if swiglu_concat_bf16 {
        flags |= 8u32;
    }
    let tile_r4 = weight.group_size == MxuGroupSize::G32 && (2..=4).contains(&rows);
    if tile_r4 {
        flags |= 16u32;
    }
    let signs_buf = epilogue.out_signs().unwrap_or(&weight.meta);
    let k_groups_total = weight.in_features / gs;
    let epi_idx = epilogue.index();

    encoder.bind(0, x);
    encoder.bind(1, &weight.packed);
    encoder.bind(2, &weight.meta);
    encoder.bind(3, out);
    encoder.bind(4, signs_buf);
    encoder.bind(5, bias_buf);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            out_stride as u32,
        ],
    );
    encoder.set_u32x4(7, [k_groups_total as u32, flags, 0, 0]);
    encoder.bind(8, in_signs_buf);

    let kernel = match weight.group_size {
        MxuGroupSize::G64 => MXU_GEMV_G64_TABLE[epi_idx],
        MxuGroupSize::G32 => MXU_GEMV_G32_TABLE[epi_idx],
    };
    let groups_y = if tile_r4 { rows.div_ceil(4) } else { rows };
    encoder.dispatch_threadgroups(kernel, out_features.div_ceil(32), groups_y, 256)
}

/// Query block size (`BQ`) per threadgroup for `attention_prefill_tensor_paged_*`.
const fn prefill_attn_tensor_bq(_format: crate::kv_pool::KvFormat, _head_dim: usize) -> usize {
    64
}

/// Key block size (`BK`) per iteration for `attention_prefill_tensor_paged_*`.
const PREFILL_ATTN_TENSOR_BK: usize = 32;

/// Threads per threadgroup for `attention_prefill_tensor_paged_*`.
const fn prefill_attn_tensor_threads(_format: crate::kv_pool::KvFormat, head_dim: usize) -> usize {
    let slices = if head_dim == 256 { 2 } else { 1 };
    4 * slices * 32
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TensorPrefillPagedAttnParams {
    slot_bytes: u64,
    k_offset: u32,
    k_scale_offset: u32,
    v_offset: u32,
    v_scale_offset: u32,
    page_size: u32,
    tokens: u32,
    qheads: u32,
    kheads: u32,
    head_dim: u32,
    offset: u32,
    splits: u32,
    chunk: u32,
    scale: f32,
    _pad: u32,
}

const _: () = assert!(size_of::<TensorPrefillPagedAttnParams>() == 64);

impl TensorPrefillPagedAttnParams {
    fn as_raw_bytes(&self) -> &[u8] {
        // SAFETY: `#[repr(C)]` POD struct with explicit `_pad: u32`; all 64 bytes are initialized.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast::<u8>(), size_of::<Self>()) }
    }
}

/// Whether `layout` and `shape` satisfy the Apple10+ Metal 4 `matmul2d` paged
/// causal prefill FlashAttention contract.
pub const fn supports_attention_prefill_tensor_paged(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    super::supports_attention_prefill_mma_paged(shape)
        && layout.page_size >= PREFILL_ATTN_TENSOR_BK
        && layout.page_size.is_multiple_of(PREFILL_ATTN_TENSOR_BK)
        && matches!(
            layout.format,
            crate::kv_pool::KvFormat::Bf16 | crate::kv_pool::KvFormat::Int8
        )
}

/// Encode Apple10+ Metal 4 `matmul2d` causal paged prefill FlashAttention.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_attention_prefill_tensor_paged_with_scratch(
        encoder, layout, attn_layer, shape, q, pool, page_table, out, None,
    )
}

/// Encode Apple10+ Metal 4 `matmul2d` causal paged prefill FlashAttention with
/// optional transient scratch buffer (`k_scratch`) to amortize BF16->INT8 `K`
/// quantization once across all query blocks (`up to 96x` reuse).
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_with_scratch(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    out: &Buffer,
    k_scratch: Option<&Buffer>,
) -> Result<(), GpuError> {
    if !encoder.supports_w4a8_mxu() || !supports_attention_prefill_tensor_paged(layout, shape) {
        return Err(GpuError::Encode(format!(
            "unsupported prefill tensor paged attention shape: tokens={} qheads={} kv_heads={} head_dim={} page_size={} format={:?}",
            shape.tokens,
            shape.qheads,
            shape.kv_heads,
            shape.head_dim,
            layout.page_size,
            layout.format
        )));
    }
    let kernel = match (shape.head_dim, layout.format) {
        (128, crate::kv_pool::KvFormat::Bf16) => ATTENTION_PREFILL_TENSOR_PAGED_HD128_BF16_KERNEL,
        (128, crate::kv_pool::KvFormat::Int8) => ATTENTION_PREFILL_TENSOR_PAGED_HD128_INT8_KERNEL,
        (256, crate::kv_pool::KvFormat::Bf16) => ATTENTION_PREFILL_TENSOR_PAGED_HD256_BF16_KERNEL,
        (256, crate::kv_pool::KvFormat::Int8) => ATTENTION_PREFILL_TENSOR_PAGED_HD256_INT8_KERNEL,
        _ => {
            return Err(GpuError::Encode(format!(
                "unsupported prefill tensor paged attention head_dim={} format={:?}",
                shape.head_dim, layout.format
            )))
        }
    };
    let need_q = shape.tokens * shape.qheads * shape.head_dim * size_of::<f32>();
    let total_kv = shape.offset + shape.tokens;
    let need_pages = total_kv.div_ceil(layout.page_size);
    if q.len() < need_q || out.len() < need_q || page_table.len() < need_pages * size_of::<u32>() {
        return Err(GpuError::Encode(format!(
            "encode_attention_prefill_tensor_paged buffer too small (q {}/{need_q}, out {}/{need_q}, page_table {}/{})",
            q.len(),
            out.len(),
            page_table.len(),
            need_pages * size_of::<u32>()
        )));
    }
    let gqa = shape.qheads / shape.kv_heads;
    let q_blocks =
        (shape.tokens * gqa).div_ceil(prefill_attn_tensor_bq(layout.format, shape.head_dim));
    let total_kv_pad = total_kv.div_ceil(PREFILL_ATTN_TENSOR_BK) * PREFILL_ATTN_TENSOR_BK;
    let k_scales_bytes =
        align_up_256(total_kv_pad * shape.kv_heads * size_of::<f32>()).unwrap_or(0);
    let k_codes_bytes = align_up_256(
        total_kv_pad
            .saturating_mul(shape.kv_heads)
            .saturating_mul(shape.head_dim),
    )
    .unwrap_or(0);
    let total_ws_bytes = k_scales_bytes.saturating_add(k_codes_bytes);
    let prequant_ws = if layout.format == crate::kv_pool::KvFormat::Bf16 && q_blocks >= 2 {
        k_scratch.filter(|ws| ws.len() >= total_ws_bytes)
    } else {
        None
    };

    let mut params = TensorPrefillPagedAttnParams {
        slot_bytes: layout.slot_bytes() as u64,
        k_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        page_size: layout.page_size as u32,
        tokens: shape.tokens as u32,
        qheads: shape.qheads as u32,
        kheads: shape.kv_heads as u32,
        head_dim: shape.head_dim as u32,
        offset: shape.offset as u32,
        splits: 1,
        chunk: 0,
        scale: shape.scale,
        _pad: if prequant_ws.is_some() { 1 } else { 0 },
    };
    if let Some(ws) = prequant_ws {
        encoder.bind(0, pool);
        encoder.bind(1, page_table);
        encoder.bind_at(2, ws, k_scales_bytes);
        encoder.bind_at(3, ws, 0);
        encoder.set_bytes(4, params.as_raw_bytes());
        encoder.dispatch_threadgroups(
            ATTENTION_PREFILL_QUANT_K_PAGED_BF16_KERNEL,
            (total_kv_pad * shape.kv_heads).div_ceil(4),
            1,
            128,
        )?;
    } else {
        params._pad = 0;
    }
    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_raw_bytes());
    if layout.format == crate::kv_pool::KvFormat::Bf16 {
        if let Some(ws) = prequant_ws {
            encoder.bind_at(5, ws, k_scales_bytes);
            encoder.bind_at(6, ws, 0);
        } else {
            encoder.bind(5, pool);
            encoder.bind(6, pool);
        }
    }
    encoder.dispatch_threadgroups(
        kernel,
        shape.kv_heads,
        q_blocks,
        prefill_attn_tensor_threads(layout.format, shape.head_dim),
    )
}

const GDN_WY_TENSOR_CHUNK: usize = 64;
const GDN_WY_TENSOR_STATE_WIDTH: usize = 128;
const GDN_WY_TENSOR_BV: usize = 32;
const GDN_WY_PREP_TENSOR_THREADS: usize = 128;
const GDN_WY_SCAN_TENSOR_THREADS: usize = 256;

fn align_up_256(bytes: usize) -> Option<usize> {
    bytes.checked_add(255).map(|v| v & !255)
}

/// Whether `shape` satisfies the Apple10+ Metal 4 `matmul2d` chunk-64 WY Gated DeltaNet contract.
pub const fn supports_gdn_wy_tensor_prefill(shape: super::GdnStepShape) -> bool {
    shape.wy_serves()
        && shape.state_width == GDN_WY_TENSOR_STATE_WIDTH
        && shape.value_dim > 0
        && shape.value_dim.is_multiple_of(GDN_WY_TENSOR_BV)
        && shape.key_heads > 0
        && shape.value_heads.is_multiple_of(shape.key_heads)
}

/// Dispatch Apple10+ Metal 4 `matmul2d` chunk-64 WY parallel Gated DeltaNet prefill.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_wy_tensor_prefill(
    encoder: &Encoder<'_>,
    shape: super::GdnStepShape,
    conv: &Buffer,
    g: &Buffer,
    beta: &Buffer,
    state: &Buffer,
    out: &Buffer,
    workspace: &Buffer,
) -> Result<(), GpuError> {
    encode_gdn_wy_tensor_prefill_ext(encoder, shape, conv, g, beta, state, out, false, workspace)
}

/// Dispatch Apple10+ Metal 4 `matmul2d` chunk-64 WY parallel Gated DeltaNet prefill,
/// optionally writing `[tokens, value_heads * value_dim]` BF16 directly into `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_wy_tensor_prefill_ext(
    encoder: &Encoder<'_>,
    shape: super::GdnStepShape,
    conv: &Buffer,
    g: &Buffer,
    beta: &Buffer,
    state: &Buffer,
    out: &Buffer,
    out_bf16: bool,
    workspace: &Buffer,
) -> Result<(), GpuError> {
    if !encoder.supports_w4a8_mxu() || !supports_gdn_wy_tensor_prefill(shape) {
        return Err(GpuError::Encode(format!(
            "unsupported gdn_wy_tensor_prefill shape: tokens={} value_heads={} value_dim={} state_width={} key_heads={}",
            shape.tokens,
            shape.value_heads,
            shape.value_dim,
            shape.state_width,
            shape.key_heads
        )));
    }
    for k in [GDN_WY_PREP_TENSOR_C64_KERNEL, GDN_WY_SCAN_TENSOR_C64_KERNEL] {
        if encoder.device().max_threads_per_threadgroup(k).is_none() {
            return Err(GpuError::MissingKernel(k.to_string()));
        }
    }

    let overflow = || GpuError::Encode("gdn_wy_tensor buffer byte size overflow".into());
    let conv_stride = shape
        .key_total
        .checked_mul(2)
        .and_then(|v| v.checked_add(shape.rows()))
        .ok_or_else(overflow)?;
    if conv_stride >= 0x8000_0000 {
        return Err(GpuError::Encode(
            "gdn_wy_tensor conv_stride overflow".into(),
        ));
    }
    let conv_bytes = shape
        .tokens
        .checked_mul(conv_stride)
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(overflow)?;
    let gate_bytes = shape
        .tokens
        .checked_mul(shape.value_heads)
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(overflow)?;
    let state_bytes = shape
        .state_elements()
        .checked_mul(size_of::<f32>())
        .ok_or_else(overflow)?;
    let out_elem_bytes = if out_bf16 {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let out_bytes = shape
        .tokens
        .checked_mul(shape.rows())
        .and_then(|v| v.checked_mul(out_elem_bytes))
        .ok_or_else(overflow)?;

    for (label, buf, needed) in [
        ("conv", conv, conv_bytes),
        ("g", g, gate_bytes),
        ("beta", beta, gate_bytes),
        ("state", state, state_bytes),
        ("out", out, out_bytes),
    ] {
        if buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "gdn_wy_tensor_prefill {label} buffer too small: need {needed} bytes, got {}",
                buf.len()
            )));
        }
    }

    let num_chunks = shape.tokens.div_ceil(GDN_WY_TENSOR_CHUNK);
    let q_pack_bytes = num_chunks
        .checked_mul(shape.key_heads)
        .and_then(|v| v.checked_mul(GDN_WY_TENSOR_CHUNK * GDN_WY_TENSOR_STATE_WIDTH))
        .and_then(|v| v.checked_mul(size_of::<u16>()))
        .and_then(align_up_256)
        .ok_or_else(overflow)?;
    let k_pack_bytes = q_pack_bytes;
    let kd_t_bytes = num_chunks
        .checked_mul(shape.key_heads)
        .and_then(|v| v.checked_mul(GDN_WY_TENSOR_STATE_WIDTH * GDN_WY_TENSOR_CHUNK))
        .and_then(|v| v.checked_mul(size_of::<u16>()))
        .and_then(align_up_256)
        .ok_or_else(overflow)?;
    let qk_bytes = num_chunks
        .checked_mul(shape.value_heads)
        .and_then(|v| v.checked_mul(GDN_WY_TENSOR_CHUNK * GDN_WY_TENSOR_CHUNK))
        .and_then(|v| v.checked_mul(size_of::<u16>()))
        .and_then(align_up_256)
        .ok_or_else(overflow)?;
    let t_bytes = qk_bytes;
    let g_bytes = num_chunks
        .checked_mul(shape.value_heads)
        .and_then(|v| v.checked_mul(GDN_WY_TENSOR_CHUNK))
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .and_then(align_up_256)
        .ok_or_else(overflow)?;
    let k_off = q_pack_bytes;
    let kd_off = k_off.checked_add(k_pack_bytes).ok_or_else(overflow)?;
    let qk_off = kd_off.checked_add(kd_t_bytes).ok_or_else(overflow)?;
    let t_off = qk_off.checked_add(qk_bytes).ok_or_else(overflow)?;
    let g_off = t_off.checked_add(t_bytes).ok_or_else(overflow)?;
    let total_ws = g_off.checked_add(g_bytes).ok_or_else(overflow)?;

    if workspace.len() < total_ws || !workspace.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(format!(
            "gdn_wy_tensor_prefill workspace invalid (len={}, offset={}, needed={total_ws})",
            workspace.len(),
            workspace.span.start()
        )));
    }

    let cfg = shape.config();
    let cfg2 = [
        shape.key_heads as u32,
        num_chunks as u32,
        conv_stride as u32,
        shape.key_total as u32,
    ];

    encoder.bind(0, conv);
    encoder.bind(1, g);
    encoder.bind(2, beta);
    encoder.bind_at(3, workspace, 0);
    encoder.bind_at(4, workspace, k_off);
    encoder.bind_at(5, workspace, kd_off);
    encoder.bind_at(6, workspace, qk_off);
    encoder.bind_at(7, workspace, t_off);
    encoder.bind_at(8, workspace, g_off);
    encoder.set_u32x4(9, cfg);
    encoder.set_u32x4(10, cfg2);
    encoder.dispatch_threadgroups(
        GDN_WY_PREP_TENSOR_C64_KERNEL,
        shape.key_heads,
        num_chunks,
        GDN_WY_PREP_TENSOR_THREADS,
    )?;

    let scan_cfg2 = [
        cfg2[0],
        cfg2[1],
        cfg2[2] | if out_bf16 { 0x8000_0000 } else { 0 },
        cfg2[3],
    ];
    encoder.bind(0, conv);
    encoder.bind(1, beta);
    encoder.bind_at(2, workspace, 0);
    encoder.bind_at(3, workspace, k_off);
    encoder.bind_at(4, workspace, kd_off);
    encoder.bind_at(5, workspace, qk_off);
    encoder.bind_at(6, workspace, t_off);
    encoder.bind_at(7, workspace, g_off);
    encoder.bind(8, state);
    encoder.bind(9, out);
    encoder.set_u32x4(10, cfg);
    encoder.set_u32x4(11, scan_cfg2);
    encoder.dispatch_threadgroups(
        GDN_WY_SCAN_TENSOR_C64_KERNEL,
        shape.value_heads,
        shape.value_dim.div_ceil(GDN_WY_TENSOR_BV),
        GDN_WY_SCAN_TENSOR_THREADS,
    )
}

/// Encode coalesced warp-per-head GDN Q/K L2 normalization (`key_dim == 128`, `row_stride % 4 == 0`),
/// returning `Ok(true)` when dispatched or `Ok(false)` when caller should fall back to `normalize_qk`.
pub fn encode_normalize_qk_warp(
    encoder: &Encoder<'_>,
    conv_out: &Buffer,
    tokens: usize,
    key_heads: usize,
    key_dim: usize,
    row_stride: usize,
    k_elem_offset: usize,
) -> Result<bool, GpuError> {
    if tokens <= 1
        || key_heads == 0
        || key_dim != 128
        || !row_stride.is_multiple_of(4)
        || !k_elem_offset.is_multiple_of(4)
        || !conv_out.span.start().is_multiple_of(16)
        || !encoder.supports_w4a8_mxu()
        || encoder
            .device()
            .max_threads_per_threadgroup(NORMALIZE_QK_WARP_KERNEL)
            .is_none()
    {
        return Ok(false);
    }
    let need_bytes = tokens
        .checked_mul(row_stride)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("normalize_qk_warp byte overflow".into()))?;
    if conv_out.len() < need_bytes || k_elem_offset + key_heads * key_dim > row_stride {
        return Err(GpuError::Encode(
            "normalize_qk_warp buffer or stride out of bounds".into(),
        ));
    }
    encoder.bind(0, conv_out);
    encoder.bind_at(1, conv_out, k_elem_offset * size_of::<f32>());
    encoder.set_u32x4(
        2,
        [
            tokens as u32,
            key_heads as u32,
            key_dim as u32,
            row_stride as u32,
        ],
    );
    encoder.set_f32x2(3, [(key_dim as f32).powf(-0.5), 1e-6]);
    encoder.dispatch_threadgroups(
        NORMALIZE_QK_WARP_KERNEL,
        (2 * key_heads).div_ceil(4),
        tokens,
        128,
    )?;
    Ok(true)
}

/// Fused concatenated BF16 `[qg | k | v]` unpack + `split_qgate` + `q_norm` + `k_norm` -> FP32.
#[allow(clippy::too_many_arguments)]
pub fn encode_qkv_split_qgate_qknorm_bf16(
    encoder: &Encoder<'_>,
    rows: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f32,
    qkv_bf16: &Buffer,
    q_norm: &Buffer,
    k_norm: &Buffer,
    q_out: &Buffer,
    gate_out: &Buffer,
    k_out: &Buffer,
    v_out: &Buffer,
) -> Result<bool, GpuError> {
    encode_qkv_split_qgate_qknorm_rope_bf16(
        encoder,
        rows,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        None,
        qkv_bf16,
        q_norm,
        k_norm,
        q_out,
        gate_out,
        k_out,
        v_out,
    )
}

/// Fused concatenated BF16 `[qg | k | v]` unpack + `split_qgate` + `q_norm`
/// (+ optional partial `rope_q` when `rope` is `Some((rotary_dim, rope_offset, theta_base))`
/// with `rotary_dim` in `{32, 64, 128}`) + `k_norm` -> FP32.
#[allow(clippy::too_many_arguments)]
pub fn encode_qkv_split_qgate_qknorm_rope_bf16(
    encoder: &Encoder<'_>,
    rows: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f32,
    rope: Option<(usize, u32, f32)>,
    qkv_bf16: &Buffer,
    q_norm: &Buffer,
    k_norm: &Buffer,
    q_out: &Buffer,
    gate_out: &Buffer,
    k_out: &Buffer,
    v_out: &Buffer,
) -> Result<bool, GpuError> {
    if rows == 0 {
        return Ok(true);
    }
    let (rot_dim, rope_offset, theta_base) = match rope {
        Some((rd, off, th)) if matches!(rd, 32 | 64 | 128) && rd <= head_dim => {
            (rd as u32, off, th)
        }
        Some(_) => return Ok(false),
        None => (0u32, 0u32, 1.0f32),
    };
    if num_q_heads == 0
        || num_kv_heads == 0
        || !matches!(head_dim, 128 | 256)
        || !encoder.supports_w4a8_mxu()
        || encoder
            .device()
            .max_threads_per_threadgroup(QKV_SPLIT_QGATE_QKNORM_BF16_KERNEL)
            .is_none()
    {
        return Ok(false);
    }
    let q_cols = num_q_heads * head_dim;
    let kv_cols = num_kv_heads * head_dim;
    let src_cols = 2 * q_cols + 2 * kv_cols;
    if qkv_bf16.len() < rows * src_cols * 2
        || q_norm.len() < head_dim * 4
        || k_norm.len() < head_dim * 4
        || q_out.len() < rows * q_cols * 4
        || gate_out.len() < rows * q_cols * 4
        || k_out.len() < rows * kv_cols * 4
        || v_out.len() < rows * kv_cols * 4
    {
        return Err(GpuError::Encode(
            "qkv_split_qgate_qknorm_bf16 buffer too small".into(),
        ));
    }
    encoder.bind(0, qkv_bf16);
    encoder.bind(1, q_norm);
    encoder.bind(2, k_norm);
    encoder.bind(3, q_out);
    encoder.bind(4, gate_out);
    encoder.bind(5, k_out);
    encoder.bind(6, v_out);
    encoder.set_u32x4(
        7,
        [
            rows as u32,
            num_q_heads as u32,
            num_kv_heads as u32,
            head_dim as u32,
        ],
    );
    encoder.set_f32(8, eps);
    encoder.set_u32x2(9, [rot_dim, rope_offset]);
    encoder.set_f32(10, theta_base);
    encoder.dispatch_threadgroups(
        QKV_SPLIT_QGATE_QKNORM_BF16_KERNEL,
        (num_q_heads + 2 * num_kv_heads).div_ceil(4),
        rows,
        128,
    )?;
    Ok(true)
}

/// Fused FP32 `split_qgate` + `q_norm` + in-place `k_norm` (`head_dim` in `{128, 256}`).
#[allow(clippy::too_many_arguments)]
pub fn encode_qgate_split_qknorm_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f32,
    qg_in: &Buffer,
    k_inout: &Buffer,
    q_norm: &Buffer,
    k_norm: &Buffer,
    q_out: &Buffer,
    gate_out: &Buffer,
) -> Result<bool, GpuError> {
    encode_qgate_split_qknorm_rope_f32(
        encoder,
        rows,
        num_q_heads,
        num_kv_heads,
        head_dim,
        eps,
        None,
        qg_in,
        k_inout,
        q_norm,
        k_norm,
        q_out,
        gate_out,
    )
}

/// Fused FP32 `split_qgate` + `q_norm` (+ optional partial `rope_q` when `rope` is
/// `Some((rotary_dim, rope_offset, theta_base))` with `rotary_dim` in `{32, 64, 128}`)
/// + in-place `k_norm` (`head_dim` in `{128, 256}`).
#[allow(clippy::too_many_arguments)]
pub fn encode_qgate_split_qknorm_rope_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f32,
    rope: Option<(usize, u32, f32)>,
    qg_in: &Buffer,
    k_inout: &Buffer,
    q_norm: &Buffer,
    k_norm: &Buffer,
    q_out: &Buffer,
    gate_out: &Buffer,
) -> Result<bool, GpuError> {
    if rows == 0 {
        return Ok(true);
    }
    let (rot_dim, rope_offset, theta_base) = match rope {
        Some((rd, off, th)) if matches!(rd, 32 | 64 | 128) && rd <= head_dim => {
            (rd as u32, off, th)
        }
        Some(_) => return Ok(false),
        None => (0u32, 0u32, 1.0f32),
    };
    if rows <= 1
        || num_q_heads == 0
        || num_kv_heads == 0
        || !matches!(head_dim, 128 | 256)
        || !encoder.supports_w4a8_mxu()
        || encoder
            .device()
            .max_threads_per_threadgroup(QGATE_SPLIT_QKNORM_F32_KERNEL)
            .is_none()
    {
        return Ok(false);
    }
    let q_cols = num_q_heads * head_dim;
    let kv_cols = num_kv_heads * head_dim;
    if qg_in.len() < rows * 2 * q_cols * 4
        || k_inout.len() < rows * kv_cols * 4
        || q_norm.len() < head_dim * 4
        || k_norm.len() < head_dim * 4
        || q_out.len() < rows * q_cols * 4
        || gate_out.len() < rows * q_cols * 4
    {
        return Err(GpuError::Encode(
            "qgate_split_qknorm_f32 buffer too small".into(),
        ));
    }
    encoder.bind(0, qg_in);
    encoder.bind(1, k_inout);
    encoder.bind(2, q_norm);
    encoder.bind(3, k_norm);
    encoder.bind(4, q_out);
    encoder.bind(5, gate_out);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            num_q_heads as u32,
            num_kv_heads as u32,
            head_dim as u32,
        ],
    );
    encoder.set_f32(7, eps);
    encoder.set_u32x2(8, [rot_dim, rope_offset]);
    encoder.set_f32(9, theta_base);
    encoder.dispatch_threadgroups(
        QGATE_SPLIT_QKNORM_F32_KERNEL,
        (num_q_heads + num_kv_heads).div_ceil(4),
        rows,
        128,
    )?;
    Ok(true)
}

/// Fused strided BF16 `conv1d_silu` + `z` unpack + `gdn_gates` + `conv_state` update (`tokens >= 3`),
/// avoiding materializing and re-reading `[tokens, conv_dim]` FP32 `conv_in`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_bf16_strided_prep(
    encoder: &Encoder<'_>,
    tokens: usize,
    conv_dim: usize,
    z_cols: usize,
    num_v_heads: usize,
    qzba_bf16: &Buffer,
    conv_weight: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    conv_state: &Buffer,
    conv_out: &Buffer,
    z_out: &Buffer,
    g_out: &Buffer,
    beta_out: &Buffer,
) -> Result<bool, GpuError> {
    encode_gdn_bf16_strided_prep_norm(
        encoder,
        tokens,
        conv_dim,
        z_cols,
        num_v_heads,
        0,
        qzba_bf16,
        conv_weight,
        a_log,
        dt_bias,
        conv_state,
        conv_out,
        z_out,
        g_out,
        beta_out,
    )
}

/// Strided BF16 GDN prefill prep with optional fused per-head L2 `normalize_qk` (`k_heads_hd128 > 0`
/// when `k_head_dim == 128`, eliminating the standalone `normalize_qk_warp` DRAM round-trip).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_bf16_strided_prep_norm(
    encoder: &Encoder<'_>,
    tokens: usize,
    conv_dim: usize,
    z_cols: usize,
    num_v_heads: usize,
    k_heads_hd128: usize,
    qzba_bf16: &Buffer,
    conv_weight: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    conv_state: &Buffer,
    conv_out: &Buffer,
    z_out: &Buffer,
    g_out: &Buffer,
    beta_out: &Buffer,
) -> Result<bool, GpuError> {
    let row_stride = conv_dim + z_cols + 2 * num_v_heads;
    if tokens < 16
        || conv_dim == 0
        || z_cols == 0
        || num_v_heads == 0
        || !conv_dim.is_multiple_of(4)
        || !z_cols.is_multiple_of(4)
        || !row_stride.is_multiple_of(4)
        || (k_heads_hd128 > 0 && k_heads_hd128 * 256 > conv_dim)
        || !encoder.supports_w4a8_mxu()
        || encoder
            .device()
            .max_threads_per_threadgroup(CONV1D_SILU_BF16_STRIDED_KERNEL)
            .is_none()
        || encoder
            .device()
            .max_threads_per_threadgroup(SPLIT_Z_GDN_GATES_BF16_KERNEL)
            .is_none()
    {
        return Ok(false);
    }
    if qzba_bf16.len() < tokens * row_stride * 2
        || conv_weight.len() < conv_dim * 4 * 2
        || a_log.len() < num_v_heads * 4
        || dt_bias.len() < num_v_heads * 4
        || conv_state.len() < 3 * conv_dim * 4
        || conv_out.len() < tokens * conv_dim * 4
        || z_out.len() < tokens * z_cols * 4
        || g_out.len() < tokens * num_v_heads * 4
        || beta_out.len() < tokens * num_v_heads * 4
    {
        return Err(GpuError::Encode(
            "encode_gdn_bf16_strided_prep buffer too small".into(),
        ));
    }

    encoder.bind(0, qzba_bf16);
    encoder.bind(1, conv_weight);
    encoder.bind(2, conv_out);
    encoder.bind(3, conv_state);
    encoder.set_u32x4(
        4,
        [
            tokens as u32,
            conv_dim as u32,
            row_stride as u32,
            k_heads_hd128 as u32,
        ],
    );
    encoder.dispatch_threadgroups(
        CONV1D_SILU_BF16_STRIDED_KERNEL,
        (conv_dim / 4).div_ceil(128),
        tokens.div_ceil(8),
        128,
    )?;

    encoder.bind(0, qzba_bf16);
    encoder.bind(1, a_log);
    encoder.bind(2, dt_bias);
    encoder.bind(3, z_out);
    encoder.bind(4, g_out);
    encoder.bind(5, beta_out);
    encoder.bind(6, conv_state);
    encoder.set_u32x4(
        7,
        [
            tokens as u32,
            conv_dim as u32,
            z_cols as u32,
            num_v_heads as u32,
        ],
    );
    let max_work = (z_cols / 4 + num_v_heads).max(conv_dim / 4);
    encoder.dispatch_threadgroups(
        SPLIT_Z_GDN_GATES_BF16_KERNEL,
        max_work.div_ceil(128),
        tokens,
        128,
    )?;
    Ok(true)
}

/// Strided BF16 GDN prefill prep with fused per-head L2 `normalize_qk` and skipped `z` unpack
/// (pair with `encode_gdn_norm_gate_*_zstrided`, which reads BF16 `z` directly from `qzba_bf16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_bf16_strided_prep_norm_zskip(
    encoder: &Encoder<'_>,
    tokens: usize,
    conv_dim: usize,
    z_cols: usize,
    num_v_heads: usize,
    k_heads_hd128: usize,
    qzba_bf16: &Buffer,
    conv_weight: &Buffer,
    a_log: &Buffer,
    dt_bias: &Buffer,
    conv_state: &Buffer,
    conv_out: &Buffer,
    g_out: &Buffer,
    beta_out: &Buffer,
) -> Result<bool, GpuError> {
    let row_stride = conv_dim + z_cols + 2 * num_v_heads;
    if tokens < 16
        || conv_dim == 0
        || z_cols == 0
        || z_cols >= 0x8000_0000
        || num_v_heads == 0
        || !conv_dim.is_multiple_of(4)
        || !z_cols.is_multiple_of(4)
        || !row_stride.is_multiple_of(4)
        || (k_heads_hd128 > 0 && k_heads_hd128 * 256 > conv_dim)
        || !encoder.supports_w4a8_mxu()
        || encoder
            .device()
            .max_threads_per_threadgroup(CONV1D_SILU_BF16_STRIDED_KERNEL)
            .is_none()
        || encoder
            .device()
            .max_threads_per_threadgroup(SPLIT_Z_GDN_GATES_BF16_KERNEL)
            .is_none()
    {
        return Ok(false);
    }
    if qzba_bf16.len() < tokens * row_stride * 2
        || conv_weight.len() < conv_dim * 4 * 2
        || a_log.len() < num_v_heads * 4
        || dt_bias.len() < num_v_heads * 4
        || conv_state.len() < 3 * conv_dim * 4
        || conv_out.len() < tokens * conv_dim * 4
        || g_out.len() < tokens * num_v_heads * 4
        || beta_out.len() < tokens * num_v_heads * 4
    {
        return Err(GpuError::Encode(
            "encode_gdn_bf16_strided_prep_norm_zskip buffer too small".into(),
        ));
    }

    encoder.bind(0, qzba_bf16);
    encoder.bind(1, conv_weight);
    encoder.bind(2, conv_out);
    encoder.bind(3, conv_state);
    encoder.set_u32x4(
        4,
        [
            tokens as u32,
            conv_dim as u32,
            row_stride as u32,
            k_heads_hd128 as u32,
        ],
    );
    encoder.dispatch_threadgroups(
        CONV1D_SILU_BF16_STRIDED_KERNEL,
        (conv_dim / 4).div_ceil(128),
        tokens.div_ceil(8),
        128,
    )?;

    encoder.bind(0, qzba_bf16);
    encoder.bind(1, a_log);
    encoder.bind(2, dt_bias);
    encoder.bind(3, qzba_bf16);
    encoder.bind(4, g_out);
    encoder.bind(5, beta_out);
    encoder.bind(6, conv_state);
    encoder.set_u32x4(
        7,
        [
            tokens as u32,
            conv_dim as u32,
            (z_cols as u32) | 0x8000_0000u32,
            num_v_heads as u32,
        ],
    );
    let max_work = (conv_dim / 4).max(num_v_heads);
    encoder.dispatch_threadgroups(
        SPLIT_Z_GDN_GATES_BF16_KERNEL,
        max_work.div_ceil(128),
        tokens,
        128,
    )?;
    Ok(true)
}

/// Fused speculative-verify GDN prep (`tokens in 1..=16`, `k_head_dim == 128`):
/// combines `split4_bf16_to_f32` + `gdn_gates` + `conv1d_silu_[tree_]deferred` + `normalize_qk_warp`
/// into a single dispatch over fused BF16 `qzba` output.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_bf16_deferred_prep(
    encoder: &Encoder<'_>,
    pending_tokens: usize,
    tokens: usize,
    conv_dim: usize,
    z_cols: usize,
    num_v_heads: usize,
    num_k_heads: usize,
    k_head_dim: usize,
    qzba_bf16: &Buffer,
    pending_qkv: &Buffer,
    conv_weight: &Buffer,
    conv_idx: Option<&Buffer>,
    a_log: &Buffer,
    dt_bias: &Buffer,
    conv_in_out: &Buffer,
    conv_out: &Buffer,
    conv_state: &Buffer,
    z_out: &Buffer,
    g_out: &Buffer,
    beta_out: &Buffer,
) -> Result<bool, GpuError> {
    let row_stride = conv_dim + z_cols + 2 * num_v_heads;
    if tokens == 0
        || tokens > 16
        || conv_dim == 0
        || z_cols == 0
        || num_v_heads == 0
        || num_k_heads == 0
        || k_head_dim != 128
        || num_k_heads * 256 > conv_dim
        || !conv_dim.is_multiple_of(4)
        || !z_cols.is_multiple_of(4)
        || !row_stride.is_multiple_of(4)
        || !encoder.supports_w4a8_mxu()
        || encoder
            .device()
            .max_threads_per_threadgroup(GDN_BF16_DEFERRED_PREP_KERNEL)
            .is_none()
    {
        return Ok(false);
    }
    if qzba_bf16.len() < tokens * row_stride * 2
        || (pending_tokens > 0 && pending_qkv.len() < pending_tokens * conv_dim * 4)
        || conv_weight.len() < conv_dim * 4 * 2
        || a_log.len() < num_v_heads * 4
        || dt_bias.len() < num_v_heads * 4
        || conv_in_out.len() < tokens * conv_dim * 4
        || conv_out.len() < tokens * conv_dim * 4
        || conv_state.len() < 3 * conv_dim * 4
        || z_out.len() < tokens * z_cols * 4
        || g_out.len() < tokens * num_v_heads * 4
        || beta_out.len() < tokens * num_v_heads * 4
    {
        return Err(GpuError::Encode(
            "encode_gdn_bf16_deferred_prep buffer too small".into(),
        ));
    }
    let (flags, idx_buf) = if let Some(idx) = conv_idx {
        if idx.len() < tokens * 16 || !idx.span.start().is_multiple_of(16) {
            return Err(GpuError::Encode(
                "encode_gdn_bf16_deferred_prep conv_idx buffer invalid".into(),
            ));
        }
        (1u32, idx)
    } else {
        (0u32, a_log)
    };

    encoder.bind(0, qzba_bf16);
    encoder.bind(1, pending_qkv);
    encoder.bind(2, conv_weight);
    encoder.bind(3, idx_buf);
    encoder.bind(4, a_log);
    encoder.bind(5, dt_bias);
    encoder.bind(6, conv_in_out);
    encoder.bind(7, conv_out);
    encoder.bind(8, conv_state);
    encoder.bind(9, z_out);
    encoder.bind(10, g_out);
    encoder.bind(11, beta_out);
    encoder.set_u32x4(
        12,
        [
            pending_tokens as u32,
            tokens as u32,
            conv_dim as u32,
            z_cols as u32,
        ],
    );
    encoder.set_u32x4(13, [num_v_heads as u32, num_k_heads as u32, flags, 0]);
    let conv_groups = (conv_dim / 4).div_ceil(128);
    let gate_groups = (z_cols / 4 + num_v_heads).div_ceil(128);
    encoder.dispatch_threadgroups(
        GDN_BF16_DEFERRED_PREP_KERNEL,
        conv_groups + gate_groups,
        1,
        128,
    )?;
    Ok(true)
}

/// Fused speculative-verify GDN prep (`tokens in 1..=16`, `k_head_dim == 128`) skipping `z` unpack
/// when `encode_gdn_norm_gate_*_zstrided` reads `z` directly from `qzba_bf16`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_bf16_deferred_prep_zskip(
    encoder: &Encoder<'_>,
    pending_tokens: usize,
    tokens: usize,
    conv_dim: usize,
    z_cols: usize,
    num_v_heads: usize,
    num_k_heads: usize,
    k_head_dim: usize,
    qzba_bf16: &Buffer,
    pending_qkv: &Buffer,
    conv_weight: &Buffer,
    conv_idx: Option<&Buffer>,
    a_log: &Buffer,
    dt_bias: &Buffer,
    conv_in_out: &Buffer,
    conv_out: &Buffer,
    conv_state: &Buffer,
    g_out: &Buffer,
    beta_out: &Buffer,
) -> Result<bool, GpuError> {
    let row_stride = conv_dim + z_cols + 2 * num_v_heads;
    if tokens == 0
        || tokens > 16
        || conv_dim == 0
        || z_cols == 0
        || num_v_heads == 0
        || num_k_heads == 0
        || k_head_dim != 128
        || num_k_heads * 256 > conv_dim
        || !conv_dim.is_multiple_of(4)
        || !z_cols.is_multiple_of(4)
        || !row_stride.is_multiple_of(4)
        || !encoder.supports_w4a8_mxu()
        || encoder
            .device()
            .max_threads_per_threadgroup(GDN_BF16_DEFERRED_PREP_KERNEL)
            .is_none()
    {
        return Ok(false);
    }
    if qzba_bf16.len() < tokens * row_stride * 2
        || (pending_tokens > 0 && pending_qkv.len() < pending_tokens * conv_dim * 4)
        || conv_weight.len() < conv_dim * 4 * 2
        || a_log.len() < num_v_heads * 4
        || dt_bias.len() < num_v_heads * 4
        || conv_in_out.len() < tokens * conv_dim * 4
        || conv_out.len() < tokens * conv_dim * 4
        || conv_state.len() < 3 * conv_dim * 4
        || g_out.len() < tokens * num_v_heads * 4
        || beta_out.len() < tokens * num_v_heads * 4
    {
        return Err(GpuError::Encode(
            "encode_gdn_bf16_deferred_prep_zskip buffer too small".into(),
        ));
    }
    let (mut flags, idx_buf) = if let Some(idx) = conv_idx {
        if idx.len() < tokens * 16 || !idx.span.start().is_multiple_of(16) {
            return Err(GpuError::Encode(
                "encode_gdn_bf16_deferred_prep_zskip conv_idx buffer invalid".into(),
            ));
        }
        (1u32, idx)
    } else {
        (0u32, a_log)
    };
    flags |= 2u32;

    encoder.bind(0, qzba_bf16);
    encoder.bind(1, pending_qkv);
    encoder.bind(2, conv_weight);
    encoder.bind(3, idx_buf);
    encoder.bind(4, a_log);
    encoder.bind(5, dt_bias);
    encoder.bind(6, conv_in_out);
    encoder.bind(7, conv_out);
    encoder.bind(8, conv_state);
    encoder.bind(9, qzba_bf16);
    encoder.bind(10, g_out);
    encoder.bind(11, beta_out);
    encoder.set_u32x4(
        12,
        [
            pending_tokens as u32,
            tokens as u32,
            conv_dim as u32,
            z_cols as u32,
        ],
    );
    encoder.set_u32x4(13, [num_v_heads as u32, num_k_heads as u32, flags, 0]);
    let conv_groups = (conv_dim / 4).div_ceil(128);
    let gate_groups = num_v_heads.div_ceil(128);
    encoder.dispatch_threadgroups(
        GDN_BF16_DEFERRED_PREP_KERNEL,
        conv_groups + gate_groups,
        1,
        128,
    )?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::nn::{
        encode_f32_to_f16, encode_f32_to_i8_g64, encode_fwht32_in_f32, encode_fwht32_in_to_i8_g64,
        encode_q4_matmul_tensor_f16, encode_q4_matmul_tensor_w4a8_i8, pack_fwht32_signs,
        q4_tensor_padded_rows, w4a8_codes_bytes, w4a8_scales_bytes, TensorMatmulShape,
        Q4_TENSOR_KERNEL,
    };

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    fn bf16_bits_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn prng_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_007);
                (((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn prng_signs(len: usize, seed: u64) -> Vec<i32> {
        let mut s = seed | 3;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_007);
                if ((s >> 63) & 1) == 0 {
                    1
                } else {
                    -1
                }
            })
            .collect()
    }

    fn cpu_fwht32_in(x: &[f32], signs: &[i32], cols: usize) -> Vec<f32> {
        let rows = x.len() / cols;
        let inv = (32.0f64).sqrt().recip();
        let mut out = vec![0.0f32; x.len()];
        for r in 0..rows {
            for blk in 0..(cols / 32) {
                let base = r * cols + blk * 32;
                let mut v = [0.0f64; 32];
                for i in 0..32 {
                    v[i] = (x[base + i] as f64) * (signs[blk * 32 + i] as f64);
                }
                let mut step = 1;
                while step < 32 {
                    for i in (0..32).step_by(step * 2) {
                        for j in 0..step {
                            let a = v[i + j];
                            let b = v[i + j + step];
                            v[i + j] = a + b;
                            v[i + j + step] = a - b;
                        }
                    }
                    step *= 2;
                }
                for i in 0..32 {
                    out[base + i] = (v[i] * inv) as f32;
                }
            }
        }
        out
    }

    fn cpu_fwht32_out(y: &[f32], signs: &[i32], cols: usize) -> Vec<f32> {
        let rows = y.len() / cols;
        let inv = (32.0f64).sqrt().recip();
        let mut out = vec![0.0f32; y.len()];
        for r in 0..rows {
            for blk in 0..(cols / 32) {
                let base = r * cols + blk * 32;
                let mut v = [0.0f64; 32];
                for i in 0..32 {
                    v[i] = y[base + i] as f64;
                }
                let mut step = 1;
                while step < 32 {
                    for i in (0..32).step_by(step * 2) {
                        for j in 0..step {
                            let a = v[i + j];
                            let b = v[i + j + step];
                            v[i + j] = a + b;
                            v[i + j + step] = a - b;
                        }
                    }
                    step *= 2;
                }
                for i in 0..32 {
                    out[base + i] = (v[i] * inv * (signs[blk * 32 + i] as f64)) as f32;
                }
            }
        }
        out
    }

    fn build_q4_fixture(
        out_features: usize,
        in_features: usize,
        group_size: usize,
        seed: u64,
    ) -> (Vec<u32>, Vec<u16>, Vec<u16>, Vec<f32>) {
        let raw = prng_f32(out_features * in_features, seed, 0.25);
        let groups = in_features / group_size;
        let words_per_row = in_features / 8;
        let mut packed = vec![0u32; out_features * words_per_row];
        let mut scales = vec![0u16; out_features * groups];
        let mut biases = vec![0u16; out_features * groups];
        let mut dequant = vec![0.0f32; out_features * in_features];

        for n in 0..out_features {
            for g in 0..groups {
                let slice = &raw[n * in_features + g * group_size..][..group_size];
                let min_v = slice.iter().copied().fold(f32::INFINITY, f32::min);
                let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let s_bits = f32_to_bf16_bits(((max_v - min_v) / 15.0).max(1e-6));
                let b_bits = f32_to_bf16_bits(min_v);
                let s = bf16_bits_to_f32(s_bits);
                let b = bf16_bits_to_f32(b_bits);
                scales[n * groups + g] = s_bits;
                biases[n * groups + g] = b_bits;

                for (k, &val) in slice.iter().enumerate().take(group_size) {
                    let q = (((val - b) / s).round().clamp(0.0, 15.0)) as u32;
                    let col = g * group_size + k;
                    packed[n * words_per_row + col / 8] |= q << ((col % 8) * 4);
                    dequant[n * in_features + col] = (q as f32) * s + b;
                }
            }
        }
        (packed, scales, biases, dequant)
    }

    fn build_q4_zp_fixture(
        out_features: usize,
        in_features: usize,
        group_size: usize,
        seed: u64,
    ) -> (Vec<u32>, Vec<u16>, Vec<u8>, Vec<f32>) {
        let raw = prng_f32(out_features * in_features, seed, 0.25);
        let groups = in_features / group_size;
        let words_per_row = in_features / 8;
        let mut packed = vec![0u32; out_features * words_per_row];
        let mut scales = vec![0u16; out_features * groups];
        let mut zps = vec![0u8; out_features * groups];
        let mut dequant = vec![0.0f32; out_features * in_features];

        for n in 0..out_features {
            for g in 0..groups {
                let slice = &raw[n * in_features + g * group_size..][..group_size];
                let min_v = slice.iter().copied().fold(f32::INFINITY, f32::min);
                let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let s_raw = ((max_v - min_v) / 15.0).max(1e-6);
                let s_bits = f32_to_bf16_bits(s_raw);
                let s = bf16_bits_to_f32(s_bits);
                let zp_u8 = ((-min_v / s).round().clamp(0.0, 15.0)) as u8;
                scales[n * groups + g] = s_bits;
                zps[n * groups + g] = zp_u8;

                for (k, &val) in slice.iter().enumerate().take(group_size) {
                    let q = (((val / s) + (zp_u8 as f32)).round().clamp(0.0, 15.0)) as u32;
                    let col = g * group_size + k;
                    packed[n * words_per_row + col / 8] |= q << ((col % 8) * 4);
                    dequant[n * in_features + col] = ((q as i32 - zp_u8 as i32) as f32) * s;
                }
            }
        }
        (packed, scales, zps, dequant)
    }

    fn u32_bytes(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn u16_bytes(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn mxu_q4_g64_and_g32_numerical_parity_and_negative_control() {
        let Ok(device) = Device::open(&[
            Q4_TENSOR_KERNEL,
            crate::nn::FWHT32_IN_F32_KERNEL,
            crate::nn::FWHT32_IN_TO_I8_G64_KERNEL,
        ]) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        // 1. Verify Q4G64 across aligned & unaligned rows/cols, all schedules, and FWHT32/Add/Bias epilogues.
        for &(rows, out_features, in_features) in
            &[(1, 96, 512), (13, 96, 512), (29, 160, 512), (71, 160, 512)]
        {
            let (packed, scales, biases, w_deq) =
                build_q4_fixture(out_features, in_features, 64, 0x1234 + rows as u64);
            let x = prng_f32(rows * in_features, 0x5678 + rows as u64, 0.8);
            let in_signs = prng_signs(in_features, 0x9abc);
            let out_signs = prng_signs(out_features, 0xdef0);
            let bias_f32 = prng_f32(out_features, 0x7777, 0.2);
            let bias_bf16: Vec<u16> = bias_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
            let residual_init = prng_f32(rows * out_features, 0x8888, 0.5);

            let x_rot = cpu_fwht32_in(&x, &in_signs, in_features);
            let mut ref_rot = vec![0.0f32; rows * out_features];
            for m in 0..rows {
                for n in 0..out_features {
                    let mut sum = 0.0f64;
                    for k in 0..in_features {
                        sum += (x_rot[m * in_features + k] as f64)
                            * (w_deq[n * in_features + k] as f64);
                    }
                    ref_rot[m * out_features + n] = sum as f32;
                }
            }
            let ref_unrot = cpu_fwht32_out(&ref_rot, &out_signs, out_features);

            let b_packed = device.buffer_from_bytes(&u32_bytes(&packed)).unwrap();
            let b_scales = device.buffer_from_bytes(&u16_bytes(&scales)).unwrap();
            let b_biases = device.buffer_from_bytes(&u16_bytes(&biases)).unwrap();
            let mxu = repack_q4_slices_to_mxu(
                &device,
                in_features,
                MxuGroupSize::G64,
                &[(out_features, &b_packed, &b_scales, &b_biases)],
            )
            .unwrap();

            let b_x = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
            let b_in_signs = device
                .buffer_from_bytes(&u32_bytes(&pack_fwht32_signs(&in_signs).unwrap()))
                .unwrap();
            let b_out_signs = device
                .buffer_from_bytes(&u32_bytes(&pack_fwht32_signs(&out_signs).unwrap()))
                .unwrap();
            let b_bias = device.buffer_from_bytes(&u16_bytes(&bias_bf16)).unwrap();

            if rows == 1 {
                let b_x_rot = device.buffer(in_features * 4).unwrap();
                let b_out = device
                    .buffer_from_bytes(&f32_bytes(&residual_init))
                    .unwrap();
                let enc = device.encode().unwrap();
                encode_fwht32_in_f32(&enc, 1, in_features, &b_x, &b_in_signs, &b_x_rot).unwrap();
                encode_q4_gemv_mxu(
                    &enc,
                    1,
                    in_features,
                    &b_x_rot,
                    &mxu,
                    &b_out,
                    out_features,
                    Some(&b_bias),
                    MxuEpilogue::Fwht32AddF32 {
                        out_signs: &b_out_signs,
                    },
                )
                .unwrap();
                enc.finish().unwrap();
                let got = b_out.read_f32().unwrap();
                for i in 0..out_features {
                    let want = residual_init[i] + ref_unrot[i] + bf16_bits_to_f32(bias_bf16[i]);
                    let diff = (got[i] - want).abs();
                    assert!(
                        diff < 2e-3,
                        "gemv_mxu_g64 mismatch at col {i}: got={}, want={want}, diff={diff}",
                        got[i]
                    );
                }
            } else {
                let b_codes = device.buffer(w4a8_codes_bytes(rows, in_features)).unwrap();
                let b_x_scales = device.buffer(w4a8_scales_bytes(rows, in_features)).unwrap();
                let b_ref_w4a8 = device.buffer(rows * out_features * 4).unwrap();
                {
                    let enc = device.encode().unwrap();
                    encode_fwht32_in_to_i8_g64(
                        &enc,
                        rows,
                        in_features,
                        &b_x,
                        &b_in_signs,
                        &b_codes,
                        &b_x_scales,
                    )
                    .unwrap();
                    encode_q4_matmul_tensor_w4a8_i8(
                        &enc,
                        TensorMatmulShape::new(rows, out_features, in_features).unwrap(),
                        &b_codes,
                        &b_x_scales,
                        &b_packed,
                        &b_scales,
                        &b_biases,
                        &b_ref_w4a8,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                }
                let ref_w4a8_unrot =
                    cpu_fwht32_out(&b_ref_w4a8.read_f32().unwrap(), &out_signs, out_features);

                for &sched in &[
                    MxuSchedule::M16Sk8,
                    MxuSchedule::M16Sk4,
                    MxuSchedule::M32Sk2,
                    MxuSchedule::M64,
                    MxuSchedule::M64N128,
                    MxuSchedule::M128,
                ] {
                    let b_out = device
                        .buffer_from_bytes(&f32_bytes(&residual_init))
                        .unwrap();
                    let enc = device.encode().unwrap();
                    encode_q4_matmul_w4a8_mxu(
                        &enc,
                        rows,
                        in_features,
                        &b_codes,
                        &b_x_scales,
                        &mxu,
                        &b_out,
                        out_features,
                        Some(&b_bias),
                        MxuEpilogue::Fwht32AddF32 {
                            out_signs: &b_out_signs,
                        },
                        sched,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got = b_out.read_f32().unwrap();
                    let mut max_vs_w4a8 = 0.0f32;
                    for i in 0..(rows * out_features) {
                        let col = i % out_features;
                        let bias_v = bf16_bits_to_f32(bias_bf16[col]);
                        let want_w4a8 = residual_init[i] + ref_w4a8_unrot[i] + bias_v;
                        let want_fp32 = residual_init[i] + ref_unrot[i] + bias_v;
                        let dw = (got[i] - want_w4a8).abs();
                        max_vs_w4a8 = max_vs_w4a8.max(dw);
                        let df = (got[i] - want_fp32).abs();
                        let allow = 0.45 + 0.08 * want_fp32.abs();
                        assert!(
                            dw < 1e-4 && df <= allow,
                            "Q4G64 MXU sched={sched:?} rows={rows} idx={i} dw={dw} df={df} allow={allow} got={} want_w4a8={want_w4a8} want_fp32={want_fp32}",
                            got[i]
                        );
                    }
                    assert!(max_vs_w4a8 < 1e-4);
                }
            }
        }

        // 2. Verify Q4G32 (M=1 GEMV + M=15, 27, 65 W4A8 + FWHT32).
        for &rows in &[1usize, 15, 27, 65] {
            let out_features = 128usize;
            let in_features = 512usize;
            let (packed, scales, biases, w_deq) =
                build_q4_fixture(out_features, in_features, 32, 0x4321 + rows as u64);
            let x = prng_f32(rows * in_features, 0x8765 + rows as u64, 0.7);
            let in_signs = prng_signs(in_features, 0x1111);
            let out_signs = prng_signs(out_features, 0x2222);

            let x_rot = cpu_fwht32_in(&x, &in_signs, in_features);
            let mut ref_rot = vec![0.0f32; rows * out_features];
            for m in 0..rows {
                for n in 0..out_features {
                    let mut sum = 0.0f64;
                    for k in 0..in_features {
                        sum += (x_rot[m * in_features + k] as f64)
                            * (w_deq[n * in_features + k] as f64);
                    }
                    ref_rot[m * out_features + n] = sum as f32;
                }
            }
            let ref_unrot = cpu_fwht32_out(&ref_rot, &out_signs, out_features);

            let b_packed = device.buffer_from_bytes(&u32_bytes(&packed)).unwrap();
            let b_scales = device.buffer_from_bytes(&u16_bytes(&scales)).unwrap();
            let b_biases = device.buffer_from_bytes(&u16_bytes(&biases)).unwrap();
            let mxu = repack_q4_slices_to_mxu(
                &device,
                in_features,
                MxuGroupSize::G32,
                &[(out_features, &b_packed, &b_scales, &b_biases)],
            )
            .unwrap();
            let b_x = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
            let b_in_signs = device
                .buffer_from_bytes(&u32_bytes(&pack_fwht32_signs(&in_signs).unwrap()))
                .unwrap();
            let b_out_signs = device
                .buffer_from_bytes(&u32_bytes(&pack_fwht32_signs(&out_signs).unwrap()))
                .unwrap();
            let b_out = device.buffer(rows * out_features * 4).unwrap();

            if rows == 1 {
                let b_x_rot = device.buffer(in_features * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_fwht32_in_f32(&enc, 1, in_features, &b_x, &b_in_signs, &b_x_rot).unwrap();
                encode_q4_gemv_mxu(
                    &enc,
                    1,
                    in_features,
                    &b_x_rot,
                    &mxu,
                    &b_out,
                    out_features,
                    None,
                    MxuEpilogue::Fwht32F32 {
                        out_signs: &b_out_signs,
                    },
                )
                .unwrap();
                enc.finish().unwrap();
                let got = b_out.read_f32().unwrap();
                let max_abs = got
                    .iter()
                    .zip(ref_unrot.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_abs < 2e-3, "Q4G32 gemv max_abs={max_abs}");
            } else {
                let b_codes = device.buffer(w4a8_codes_bytes(rows, in_features)).unwrap();
                let b_x_scales = device
                    .buffer(w4a8_g32_scales_bytes(rows, in_features))
                    .unwrap();
                let enc = device.encode().unwrap();
                encode_fwht32_in_to_i8_g32(
                    &enc,
                    rows,
                    in_features,
                    &b_x,
                    &b_in_signs,
                    &b_codes,
                    &b_x_scales,
                )
                .unwrap();
                encode_q4_matmul_w4a8_mxu(
                    &enc,
                    rows,
                    in_features,
                    &b_codes,
                    &b_x_scales,
                    &mxu,
                    &b_out,
                    out_features,
                    None,
                    MxuEpilogue::Fwht32F32 {
                        out_signs: &b_out_signs,
                    },
                    MxuSchedule::Auto,
                )
                .unwrap();
                enc.finish().unwrap();
                let got = b_out.read_f32().unwrap();
                for (&g, &w) in got.iter().zip(ref_unrot.iter()) {
                    let df = (g - w).abs();
                    let allow = 0.45 + 0.08 * w.abs();
                    assert!(
                        df <= allow,
                        "Q4G32 MXU rows={rows} df={df} allow={allow} got={g} want={w}"
                    );
                }
            }
        }

        // 3. Verify fused quantizers (`add_rmsnorm_to_i8_g64`, `rmsnorm_to_i8_g64`,
        // `swiglu_concat_bf16_to_i8_g64`, `swiglu_concat_bf16_fwht32_in_to_i8_g64`,
        // `gdn_norm_gate_to_i8_g64`, `swiglu_concat_bf16_fwht32_in_to_i8_g32`).
        {
            let q_rows = 7usize;
            let q_cols = 256usize;
            let x_init = prng_f32(q_rows * q_cols, 0xaa01, 1.1);
            let proj = prng_f32(q_rows * q_cols, 0xaa02, 0.6);
            let nw: Vec<f32> = prng_f32(q_cols, 0xaa03, 0.3)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let b_x1 = device.buffer_from_bytes(&f32_bytes(&x_init)).unwrap();
            let b_proj = device.buffer_from_bytes(&f32_bytes(&proj)).unwrap();
            let b_nw = device.buffer_from_bytes(&f32_bytes(&nw)).unwrap();
            let b_norm1 = device.buffer(q_rows * q_cols * 4).unwrap();
            let b_c1 = device.buffer(w4a8_codes_bytes(q_rows, q_cols)).unwrap();
            let b_s1 = device.buffer(w4a8_scales_bytes(q_rows, q_cols)).unwrap();
            let b_c2 = device.buffer(w4a8_codes_bytes(q_rows, q_cols)).unwrap();
            let b_s2 = device.buffer(w4a8_scales_bytes(q_rows, q_cols)).unwrap();

            let mut cpu_sum = x_init.clone();
            for i in 0..cpu_sum.len() {
                cpu_sum[i] += proj[i];
            }
            let mut cpu_norm = vec![0.0f32; q_rows * q_cols];
            for r in 0..q_rows {
                let sq: f32 = (0..q_cols).map(|c| cpu_sum[r * q_cols + c].powi(2)).sum();
                let inv = (sq / (q_cols as f32) + 1e-6).sqrt().recip();
                for c in 0..q_cols {
                    cpu_norm[r * q_cols + c] = cpu_sum[r * q_cols + c] * inv * nw[c];
                }
            }
            let b_cpu_norm = device.buffer_from_bytes(&f32_bytes(&cpu_norm)).unwrap();

            let enc = device.encode().unwrap();
            encode_add_rmsnorm_to_i8_g64(
                &enc,
                q_rows,
                q_cols,
                1e-6,
                &b_x1,
                &b_proj,
                &b_nw,
                &b_c1,
                &b_s1,
                Some(&b_norm1),
            )
            .unwrap();
            encode_f32_to_i8_g64(&enc, q_rows, q_cols, &b_cpu_norm, &b_c2, &b_s2).unwrap();
            enc.finish().unwrap();
            let got_norm = b_norm1.read_f32().unwrap();
            for (a, b) in got_norm.iter().zip(cpu_norm.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "add_rmsnorm normed_out mismatch: {a} vs {b}"
                );
            }
            let got_s1 = b_s1.read_f32().unwrap();
            let got_s2 = b_s2.read_f32().unwrap();
            for (a, b) in got_s1.iter().zip(got_s2.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "add_rmsnorm scales mismatch: {a} vs {b}"
                );
            }
        }

        // 4. Verify ZeroPoint MXU repack (`repack_q4_zp_slices_to_mxu`) across G64 and G32,
        // including `GEMV`, `M16Sk8`, `M16Sk4`, `M32Sk2`, and `M64`, plus `rmsnorm_affine_to_i8_g32`.
        for &(group_size, gs_enum) in &[(64usize, MxuGroupSize::G64), (32usize, MxuGroupSize::G32)]
        {
            for &rows in &[1usize, 13, 29, 67] {
                let out_features = 160usize;
                let in_features = 512usize;
                let (packed, scales, zps, w_deq) = build_q4_zp_fixture(
                    out_features,
                    in_features,
                    group_size,
                    0x9000 + (group_size as u64) * 31 + rows as u64,
                );
                let x = prng_f32(rows * in_features, 0x9100 + rows as u64, 0.75);
                let in_signs = prng_signs(in_features, 0x3333);
                let out_signs = prng_signs(out_features, 0x4444);
                let bias_bf16: Vec<u16> = prng_f32(out_features, 0x5555, 0.15)
                    .into_iter()
                    .map(f32_to_bf16_bits)
                    .collect();
                let res_init = prng_f32(rows * out_features, 0x6666, 0.4);

                let x_rot = cpu_fwht32_in(&x, &in_signs, in_features);
                let mut ref_rot = vec![0.0f32; rows * out_features];
                for m in 0..rows {
                    for n in 0..out_features {
                        let mut sum = 0.0f64;
                        for k in 0..in_features {
                            sum += (x_rot[m * in_features + k] as f64)
                                * (w_deq[n * in_features + k] as f64);
                        }
                        ref_rot[m * out_features + n] = sum as f32;
                    }
                }
                let ref_unrot = cpu_fwht32_out(&ref_rot, &out_signs, out_features);

                let b_packed = device.buffer_from_bytes(&u32_bytes(&packed)).unwrap();
                let b_scales = device.buffer_from_bytes(&u16_bytes(&scales)).unwrap();
                let b_zps = device.buffer_from_bytes(&zps).unwrap();
                let mxu_zp = repack_q4_zp_slices_to_mxu(
                    &device,
                    in_features,
                    gs_enum,
                    &[(out_features, &b_packed, &b_scales, &b_zps)],
                )
                .unwrap();
                assert!(mxu_zp.zero_point);

                let b_x = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
                let b_in_signs = device
                    .buffer_from_bytes(&u32_bytes(&pack_fwht32_signs(&in_signs).unwrap()))
                    .unwrap();
                let b_out_signs = device
                    .buffer_from_bytes(&u32_bytes(&pack_fwht32_signs(&out_signs).unwrap()))
                    .unwrap();
                let b_bias = device.buffer_from_bytes(&u16_bytes(&bias_bf16)).unwrap();

                if rows == 1 {
                    let b_x_rot = device.buffer(in_features * 4).unwrap();
                    let b_out = device.buffer_from_bytes(&f32_bytes(&res_init)).unwrap();
                    let enc = device.encode().unwrap();
                    encode_fwht32_in_f32(&enc, 1, in_features, &b_x, &b_in_signs, &b_x_rot)
                        .unwrap();
                    encode_q4_gemv_mxu(
                        &enc,
                        1,
                        in_features,
                        &b_x_rot,
                        &mxu_zp,
                        &b_out,
                        out_features,
                        Some(&b_bias),
                        MxuEpilogue::Fwht32AddF32 {
                            out_signs: &b_out_signs,
                        },
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got = b_out.read_f32().unwrap();
                    for i in 0..out_features {
                        let want = res_init[i] + ref_unrot[i] + bf16_bits_to_f32(bias_bf16[i]);
                        let diff = (got[i] - want).abs();
                        assert!(
                            diff < 2e-3,
                            "ZP gemv {gs_enum:?} col={i} diff={diff} got={} want={want}",
                            got[i]
                        );
                    }
                } else {
                    let b_codes = device.buffer(w4a8_codes_bytes(rows, in_features)).unwrap();
                    let scale_bytes = match gs_enum {
                        MxuGroupSize::G64 => w4a8_scales_bytes(rows, in_features),
                        MxuGroupSize::G32 => w4a8_g32_scales_bytes(rows, in_features),
                    };
                    let b_x_scales = device.buffer(scale_bytes).unwrap();
                    {
                        let enc = device.encode().unwrap();
                        match gs_enum {
                            MxuGroupSize::G64 => encode_fwht32_in_to_i8_g64(
                                &enc,
                                rows,
                                in_features,
                                &b_x,
                                &b_in_signs,
                                &b_codes,
                                &b_x_scales,
                            )
                            .unwrap(),
                            MxuGroupSize::G32 => encode_fwht32_in_to_i8_g32(
                                &enc,
                                rows,
                                in_features,
                                &b_x,
                                &b_in_signs,
                                &b_codes,
                                &b_x_scales,
                            )
                            .unwrap(),
                        }
                        enc.finish().unwrap();
                    }
                    let scheds: &[MxuSchedule] = match gs_enum {
                        MxuGroupSize::G64 => &[
                            MxuSchedule::M16Sk8,
                            MxuSchedule::M16Sk4,
                            MxuSchedule::M32Sk2,
                            MxuSchedule::M32N64,
                            MxuSchedule::M64,
                            MxuSchedule::M64N128,
                            MxuSchedule::M128,
                        ],
                        MxuGroupSize::G32 => &[
                            MxuSchedule::M16Sk8,
                            MxuSchedule::M16Sk4,
                            MxuSchedule::M32Sk2,
                            MxuSchedule::M64,
                        ],
                    };
                    for &sched in scheds {
                        let b_out = device.buffer_from_bytes(&f32_bytes(&res_init)).unwrap();
                        let enc = device.encode().unwrap();
                        encode_q4_matmul_w4a8_mxu(
                            &enc,
                            rows,
                            in_features,
                            &b_codes,
                            &b_x_scales,
                            &mxu_zp,
                            &b_out,
                            out_features,
                            Some(&b_bias),
                            MxuEpilogue::Fwht32AddF32 {
                                out_signs: &b_out_signs,
                            },
                            sched,
                        )
                        .unwrap();
                        enc.finish().unwrap();
                        let got = b_out.read_f32().unwrap();
                        for i in 0..(rows * out_features) {
                            let want = res_init[i]
                                + ref_unrot[i]
                                + bf16_bits_to_f32(bias_bf16[i % out_features]);
                            let df = (got[i] - want).abs();
                            let allow = 0.40 + 0.07 * want.abs();
                            assert!(
                            df <= allow,
                            "ZP {gs_enum:?} sched={sched:?} rows={rows} idx={i} df={df} allow={allow} got={} want={want}",
                            got[i]
                        );
                        }

                        // Also verify zero-SRAM L1 in-place `Fwht32F32` and `Fwht32Bf16` epilogues.
                        let b_out_f32 = device.buffer(rows * out_features * 4).unwrap();
                        let b_out_bf16 = device.buffer(rows * out_features * 2).unwrap();
                        let enc2 = device.encode().unwrap();
                        encode_q4_matmul_w4a8_mxu(
                            &enc2,
                            rows,
                            in_features,
                            &b_codes,
                            &b_x_scales,
                            &mxu_zp,
                            &b_out_f32,
                            out_features,
                            Some(&b_bias),
                            MxuEpilogue::Fwht32F32 {
                                out_signs: &b_out_signs,
                            },
                            sched,
                        )
                        .unwrap();
                        encode_q4_matmul_w4a8_mxu(
                            &enc2,
                            rows,
                            in_features,
                            &b_codes,
                            &b_x_scales,
                            &mxu_zp,
                            &b_out_bf16,
                            out_features,
                            Some(&b_bias),
                            MxuEpilogue::Fwht32Bf16 {
                                out_signs: &b_out_signs,
                            },
                            sched,
                        )
                        .unwrap();
                        enc2.finish().unwrap();
                        let got_f32 = b_out_f32.read_f32().unwrap();
                        let raw_bf16 = b_out_bf16.read_bytes();
                        for i in 0..(rows * out_features) {
                            let want_no_res =
                                ref_unrot[i] + bf16_bits_to_f32(bias_bf16[i % out_features]);
                            let allow_no_res = 0.40 + 0.07 * want_no_res.abs();
                            let df_f32 = (got_f32[i] - want_no_res).abs();
                            let bf_bits =
                                u16::from_le_bytes([raw_bf16[2 * i], raw_bf16[2 * i + 1]]);
                            let got_bf = bf16_bits_to_f32(bf_bits);
                            let df_bf = (got_bf - want_no_res).abs();
                            assert!(
                                df_f32 <= allow_no_res && df_bf <= allow_no_res + 0.05,
                                "ZP {gs_enum:?} Fwht32 F32/BF16 sched={sched:?} rows={rows} idx={i} df_f32={df_f32} df_bf={df_bf} allow={allow_no_res}"
                            );
                        }
                    }
                }
            }
        }

        // Verify `encode_rmsnorm_affine_to_i8_g32` (`Add` shortcut + `norm_biases` + `in_signs` + `normed_out`).
        {
            let q_rows = 9usize;
            let q_cols = 256usize;
            let res_init = prng_f32(q_rows * q_cols, 0xbb01, 0.9);
            let x_add = prng_f32(q_rows * q_cols, 0xbb02, 0.7);
            let ns: Vec<f32> = prng_f32(q_cols, 0xbb03, 0.25)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let nb = prng_f32(q_cols, 0xbb04, 0.1);
            let signs = prng_signs(q_cols, 0xbb05);

            let mut cpu_sum = res_init.clone();
            for i in 0..cpu_sum.len() {
                cpu_sum[i] += x_add[i];
            }
            let mut cpu_norm = vec![0.0f32; q_rows * q_cols];
            for r in 0..q_rows {
                let sq: f32 = (0..q_cols).map(|c| cpu_sum[r * q_cols + c].powi(2)).sum();
                let inv = (sq / (q_cols as f32) + 1e-6).sqrt().recip();
                for c in 0..q_cols {
                    cpu_norm[r * q_cols + c] = cpu_sum[r * q_cols + c] * inv * ns[c] + nb[c];
                }
            }

            let b_res = device.buffer_from_bytes(&f32_bytes(&res_init)).unwrap();
            let b_x = device.buffer_from_bytes(&f32_bytes(&x_add)).unwrap();
            let b_ns = device.buffer_from_bytes(&f32_bytes(&ns)).unwrap();
            let b_nb = device.buffer_from_bytes(&f32_bytes(&nb)).unwrap();
            let b_signs = device
                .buffer_from_bytes(&u32_bytes(&pack_fwht32_signs(&signs).unwrap()))
                .unwrap();
            let b_norm_out = device.buffer(q_rows * q_cols * 4).unwrap();
            let b_c1 = device.buffer(w4a8_codes_bytes(q_rows, q_cols)).unwrap();
            let b_s1 = device
                .buffer(w4a8_g32_scales_bytes(q_rows, q_cols))
                .unwrap();
            let b_cpu_norm = device.buffer_from_bytes(&f32_bytes(&cpu_norm)).unwrap();
            let b_c2 = device.buffer(w4a8_codes_bytes(q_rows, q_cols)).unwrap();
            let b_s2 = device
                .buffer(w4a8_g32_scales_bytes(q_rows, q_cols))
                .unwrap();

            let enc = device.encode().unwrap();
            encode_rmsnorm_affine_to_i8_g32(
                &enc,
                q_rows,
                q_cols,
                1e-6,
                MxuNormShortcut::Add,
                &b_x,
                Some(&b_res),
                &b_ns,
                Some(&b_nb),
                Some(&b_signs),
                &b_c1,
                &b_s1,
                Some(&b_norm_out),
            )
            .unwrap();
            encode_fwht32_in_to_i8_g32(&enc, q_rows, q_cols, &b_cpu_norm, &b_signs, &b_c2, &b_s2)
                .unwrap();
            enc.finish().unwrap();

            for (a, b) in b_res.read_f32().unwrap().iter().zip(cpu_sum.iter()) {
                assert!((a - b).abs() < 1e-5, "residual_inout mismatch: {a} vs {b}");
            }
            for (a, b) in b_norm_out.read_f32().unwrap().iter().zip(cpu_norm.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "normed_out affine mismatch: {a} vs {b}"
                );
            }
            for (a, b) in b_s1
                .read_f32()
                .unwrap()
                .iter()
                .zip(b_s2.read_f32().unwrap().iter())
            {
                assert!(
                    (a - b).abs() < 1e-4,
                    "rmsnorm_affine_to_i8_g32 scale mismatch: {a} vs {b}"
                );
            }
        }

        // 5. Negative control: reject invalid / misaligned slice or undersized buffers.
        let dummy = device.buffer(64).unwrap();
        assert!(repack_q4_zp_slices_to_mxu(
            &device,
            512,
            MxuGroupSize::G64,
            &[(64, &dummy, &dummy, &dummy)],
        )
        .is_err());
        let bad_enc = device.encode().unwrap();
        assert!(encode_f32_to_i8_g32(
            &bad_enc, 4, 50, // not 32-aligned
            &dummy, &dummy, &dummy,
        )
        .is_err());
        assert!(encode_rmsnorm_affine_to_i8_g32(
            &bad_enc,
            4,
            64,
            1e-6,
            MxuNormShortcut::Add,
            &dummy,
            None, // missing residual_inout for Add
            &dummy,
            None,
            None,
            &dummy,
            &dummy,
            None,
        )
        .is_err());
        let _ = bad_enc.finish();
    }

    #[test]
    #[ignore = "manual microbenchmark sweep on Apple10 GPU"]
    fn microbench_mxu_w4a8_tile_sweep() {
        let device = Device::open(&[Q4_TENSOR_KERNEL]).expect("Metal device");
        if !device.supports_w4a8_mxu() {
            println!("Device {} does not support MXU W4A8", device.name());
            return;
        }
        println!("=== Apple10 MXU W4A8 Tile Sweep on {} ===", device.name());

        for &(out_features, in_features, label) in &[
            (17408usize, 5120usize, "MLP gate/up 17408x5120"),
            (34816usize, 5120usize, "MLP fused   34816x5120"),
            (5120usize, 17408usize, "MLP down     5120x17408"),
            (16480usize, 5120usize, "GDN in_all  16480x5120"),
            (5120usize, 6144usize, "Attn/GDN o   5120x6144"),
        ] {
            let b_packed = device.buffer(out_features * (in_features / 8) * 4).unwrap();
            let b_scales = device
                .buffer(out_features * (in_features / 64) * 2)
                .unwrap();
            let b_biases = device
                .buffer(out_features * (in_features / 64) * 2)
                .unwrap();
            let b_zps = device.buffer(out_features * (in_features / 64)).unwrap();
            let mxu = repack_q4_slices_to_mxu(
                &device,
                in_features,
                MxuGroupSize::G64,
                &[(out_features, &b_packed, &b_scales, &b_biases)],
            )
            .unwrap();
            let mxu_zp = repack_q4_zp_slices_to_mxu(
                &device,
                in_features,
                MxuGroupSize::G64,
                &[(out_features, &b_packed, &b_scales, &b_zps)],
            )
            .unwrap();
            let b_out_signs = device
                .buffer_from_bytes(&u32_bytes(&vec![0x5555_5555u32; out_features / 32]))
                .unwrap();

            println!("\n--- {label} ---");
            for &rows in &[4usize, 16, 32, 64, 512, 1024, 2048] {
                let x = device.buffer(rows * in_features * 4).unwrap();
                let x_half = device
                    .buffer(q4_tensor_padded_rows(rows) * in_features * 2)
                    .unwrap();
                let codes = device.buffer(w4a8_codes_bytes(rows, in_features)).unwrap();
                let x_scales = device.buffer(w4a8_scales_bytes(rows, in_features)).unwrap();
                let out = device.buffer(rows * out_features * 4).unwrap();
                let shape = TensorMatmulShape::new(rows, out_features, in_features).unwrap();

                // Prep activations once
                {
                    let enc = device.encode().unwrap();
                    encode_f32_to_f16(&enc, &x, &x_half, rows, in_features).unwrap();
                    encode_f32_to_i8_g64(&enc, rows, in_features, &x, &codes, &x_scales).unwrap();
                    enc.finish().unwrap();
                }

                let iters = if rows >= 512 { 12 } else { 40 };
                let flops = 2.0 * (rows as f64) * (out_features as f64) * (in_features as f64);

                // Baseline FP16 tensor (for M <= 64) and row-major W4A8
                let measure = |run: &dyn Fn(&Encoder<'_>)| -> f64 {
                    for _ in 0..4 {
                        let enc = device.encode().unwrap();
                        run(&enc);
                        enc.finish().unwrap();
                    }
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        let enc = device.encode().unwrap();
                        for _ in 0..4 {
                            run(&enc);
                        }
                        enc.finish().unwrap();
                    }
                    t0.elapsed().as_secs_f64() / ((iters * 4) as f64)
                };

                let dt_old_w4a8 = measure(&|enc| {
                    encode_q4_matmul_tensor_w4a8_i8(
                        enc, shape, &codes, &x_scales, &b_packed, &b_scales, &b_biases, &out,
                    )
                    .unwrap();
                });
                let dt_fp16 = if rows <= 64 {
                    Some(measure(&|enc| {
                        encode_q4_matmul_tensor_f16(
                            enc, shape, &x_half, &b_packed, &b_scales, &b_biases, &out,
                        )
                        .unwrap();
                    }))
                } else {
                    None
                };

                print!(
                    "  M={rows:4}: old_w4a8={:6.2}TF ({:5.3}ms)",
                    flops / dt_old_w4a8 / 1e12,
                    dt_old_w4a8 * 1e3
                );
                if let Some(df16) = dt_fp16 {
                    print!(
                        " | fp16={:6.2}TF ({:5.3}ms)",
                        flops / df16 / 1e12,
                        df16 * 1e3
                    );
                }

                let candidates: &[(MxuSchedule, bool, &str)] = if rows <= 16 {
                    &[
                        (MxuSchedule::M16Sk4, false, "sb_m16sk4"),
                        (MxuSchedule::M16Sk8, false, "sb_m16sk8"),
                        (MxuSchedule::M16Sk4, true, "zp_m16sk4"),
                        (MxuSchedule::M16Sk8, true, "zp_m16sk8"),
                    ]
                } else if rows <= 64 {
                    &[
                        (MxuSchedule::M32Sk2, false, "sb_m32sk2"),
                        (MxuSchedule::M64, false, "sb_m64"),
                        (MxuSchedule::M32Sk2, true, "zp_m32sk2"),
                        (MxuSchedule::M64, true, "zp_m64"),
                    ]
                } else {
                    &[
                        (MxuSchedule::M64, false, "sb_m64"),
                        (MxuSchedule::M128, false, "sb_m128"),
                        (MxuSchedule::M64N128, false, "sb_m32n128"),
                        (MxuSchedule::M64, true, "zp_m64"),
                        (MxuSchedule::M128, true, "zp_m128"),
                        (MxuSchedule::M64N128, true, "zp_m32n128"),
                    ]
                };

                for &(sched, use_zp, sname) in candidates {
                    let w = if use_zp { &mxu_zp } else { &mxu };
                    let dt = measure(&|enc| {
                        encode_q4_matmul_w4a8_mxu(
                            enc,
                            rows,
                            in_features,
                            &codes,
                            &x_scales,
                            w,
                            &out,
                            out_features,
                            None,
                            MxuEpilogue::F32,
                            sched,
                        )
                        .unwrap();
                    });
                    print!(
                        " | {sname}={:6.2}TF ({:5.3}ms)",
                        flops / dt / 1e12,
                        dt * 1e3
                    );
                }
                let fwht_sched = select_auto_schedule(rows, out_features, in_features);
                let dt_fwht = measure(&|enc| {
                    encode_q4_matmul_w4a8_mxu(
                        enc,
                        rows,
                        in_features,
                        &codes,
                        &x_scales,
                        &mxu_zp,
                        &out,
                        out_features,
                        None,
                        MxuEpilogue::Fwht32Bf16 {
                            out_signs: &b_out_signs,
                        },
                        fwht_sched,
                    )
                    .unwrap();
                });
                print!(
                    " | zp_fwht_bf16({fwht_sched:?})={:6.2}TF ({:5.3}ms)",
                    flops / dt_fwht / 1e12,
                    dt_fwht * 1e3
                );
                if rows > 64 {
                    for &(alt_sched, alt_lbl) in &[
                        (MxuSchedule::M32N64, "M32N64"),
                        (MxuSchedule::M64N128, "M64N128"),
                        (MxuSchedule::M128, "M128"),
                        (MxuSchedule::M64, "M64"),
                    ] {
                        let dt_alt = measure(&|enc| {
                            encode_q4_matmul_w4a8_mxu(
                                enc,
                                rows,
                                in_features,
                                &codes,
                                &x_scales,
                                &mxu_zp,
                                &out,
                                out_features,
                                None,
                                MxuEpilogue::Fwht32Bf16 {
                                    out_signs: &b_out_signs,
                                },
                                alt_sched,
                            )
                            .unwrap();
                        });
                        print!(
                            " | zp_fwht_bf16({alt_lbl})={:6.2}TF ({:5.3}ms)",
                            flops / dt_alt / 1e12,
                            dt_alt * 1e3
                        );
                    }
                }
                println!();
            }
        }

        // Also sweep Q4G32 Weaver & Drafter shapes at M = 4 and M = 16!
        println!("\n=== Q4G32 Weaver/Drafter Sweep ===");
        for &(out_features, in_features, label) in &[
            (2048usize, 5120usize, "Weaver embed/hs 2048x5120"),
            (6144usize, 2048usize, "Weaver qkv      6144x2048"),
            (2048usize, 2048usize, "Weaver o        2048x2048"),
            (6144usize, 2048usize, "Weaver mlp_up   6144x2048"),
            (2048usize, 3072usize, "Weaver mlp_down 2048x3072"),
            (5120usize, 2048usize, "Weaver query    5120x2048"),
            (5120usize, 25600usize, "Draft ctx_proj  5120x25600"),
            (30720usize, 5120usize, "Draft mlp_up   30720x5120"),
            (5120usize, 15360usize, "Draft mlp_down  5120x15360"),
        ] {
            let b_packed = device.buffer(out_features * (in_features / 8) * 4).unwrap();
            let b_scales = device
                .buffer(out_features * (in_features / 32) * 2)
                .unwrap();
            let b_zps = device.buffer(out_features * (in_features / 32)).unwrap();
            let mxu_zp = repack_q4_zp_slices_to_mxu(
                &device,
                in_features,
                MxuGroupSize::G32,
                &[(out_features, &b_packed, &b_scales, &b_zps)],
            )
            .unwrap();
            let b_out_signs = device
                .buffer_from_bytes(&u32_bytes(&vec![0x5555_5555u32; out_features / 32]))
                .unwrap();
            for &rows in &[4usize, 16] {
                let codes = device.buffer(w4a8_codes_bytes(rows, in_features)).unwrap();
                let x_scales = device
                    .buffer(w4a8_g32_scales_bytes(rows, in_features))
                    .unwrap();
                let out = device.buffer(rows * out_features * 4).unwrap();
                let measure = |sched: MxuSchedule| -> f64 {
                    for _ in 0..4 {
                        let enc = device.encode().unwrap();
                        encode_q4_matmul_w4a8_mxu(
                            &enc,
                            rows,
                            in_features,
                            &codes,
                            &x_scales,
                            &mxu_zp,
                            &out,
                            out_features,
                            None,
                            MxuEpilogue::Fwht32F32 {
                                out_signs: &b_out_signs,
                            },
                            sched,
                        )
                        .unwrap();
                        enc.finish().unwrap();
                    }
                    let t0 = Instant::now();
                    for _ in 0..60 {
                        let enc = device.encode().unwrap();
                        for _ in 0..8 {
                            encode_q4_matmul_w4a8_mxu(
                                &enc,
                                rows,
                                in_features,
                                &codes,
                                &x_scales,
                                &mxu_zp,
                                &out,
                                out_features,
                                None,
                                MxuEpilogue::Fwht32F32 {
                                    out_signs: &b_out_signs,
                                },
                                sched,
                            )
                            .unwrap();
                        }
                        enc.finish().unwrap();
                    }
                    t0.elapsed().as_secs_f64() / 480.0
                };
                let d_sk4 = measure(MxuSchedule::M16Sk4);
                let d_sk8 = measure(MxuSchedule::M16Sk8);
                println!(
                    "  {label} M={rows:2}: M16Sk4={:6.2}us | M16Sk8={:6.2}us",
                    d_sk4 * 1e6,
                    d_sk8 * 1e6
                );
            }
        }
    }

    #[test]
    fn attention_prefill_tensor_paged_bf16_and_int8_parity_and_negative_control() {
        use crate::kv_pool::{
            encode_cache_write_v_paged, encode_rope_k_paged, KvFormat, KvPoolLayout,
            DEFAULT_KV_PAGE_SIZE, PAGED_KV_KERNELS,
        };
        use crate::nn::{
            encode_attention_prefill_mma_paged, AttentionShape, PAGED_PREFILL_MMA_KERNELS,
        };

        let mut req: Vec<&str> = Vec::new();
        req.push(Q4_TENSOR_KERNEL);
        req.extend_from_slice(PAGED_KV_KERNELS);
        req.extend_from_slice(PAGED_PREFILL_MMA_KERNELS);
        let Ok(device) = Device::open(&req) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        // Negative control: reject unsupported Fp32 format and unaligned page_size.
        let bad_shape = AttentionShape {
            tokens: 32,
            qheads: 8,
            kv_heads: 2,
            head_dim: 128,
            offset: 0,
            capacity: 64,
            scale: (128.0f32).sqrt().recip(),
        };
        let bad_fp32_layout =
            KvPoolLayout::new(KvFormat::Fp32, 1, DEFAULT_KV_PAGE_SIZE, 2, 128).unwrap();
        assert!(!supports_attention_prefill_tensor_paged(
            bad_fp32_layout,
            bad_shape
        ));
        let bad_page_layout = KvPoolLayout::new(KvFormat::Bf16, 1, 16, 2, 128).unwrap();
        assert!(!supports_attention_prefill_tensor_paged(
            bad_page_layout,
            bad_shape
        ));

        for format in [KvFormat::Bf16, KvFormat::Int8] {
            for &head_dim in &[128usize, 256usize] {
                let qheads = 12usize;
                let kv_heads = 2usize;
                let offset = 45usize;
                let tokens = 37usize;
                let total_kv = offset + tokens;
                let layout =
                    KvPoolLayout::new(format, 2, DEFAULT_KV_PAGE_SIZE, kv_heads, head_dim).unwrap();
                let num_pages = total_kv.div_ceil(layout.page_size);

                let q_host = prng_f32(tokens * qheads * head_dim, 0x31415 + head_dim as u64, 0.25);
                let k_host = prng_f32(
                    total_kv * kv_heads * head_dim,
                    0x27182 + head_dim as u64,
                    0.25,
                );
                let v_host = prng_f32(
                    total_kv * kv_heads * head_dim,
                    0x16180 + head_dim as u64,
                    0.25,
                );
                // Permute physical pages in reverse order so non-identity `page_table` lookup is exercised.
                let page_table_host: Vec<u32> = (0..num_pages).rev().map(|p| p as u32).collect();

                let b_q = device.buffer_from_bytes(&f32_bytes(&q_host)).unwrap();
                let b_k = device.buffer_from_bytes(&f32_bytes(&k_host)).unwrap();
                let b_v = device.buffer_from_bytes(&f32_bytes(&v_host)).unwrap();
                let b_pool = device.buffer(num_pages * layout.slot_bytes()).unwrap();
                let b_pt = device
                    .buffer_from_bytes(&u32_bytes(&page_table_host))
                    .unwrap();
                let b_ref = device.buffer(tokens * qheads * head_dim * 4).unwrap();
                let b_got = device.buffer(tokens * qheads * head_dim * 4).unwrap();

                let shape = AttentionShape {
                    tokens,
                    qheads,
                    kv_heads,
                    head_dim,
                    offset,
                    capacity: num_pages * layout.page_size,
                    scale: (head_dim as f32).sqrt().recip(),
                };
                assert!(supports_attention_prefill_tensor_paged(layout, shape));

                // Reject undersized output buffer (negative control on encoder gate).
                let b_tiny = device.buffer(64).unwrap();
                {
                    let enc = device.encode().unwrap();
                    assert!(encode_attention_prefill_tensor_paged(
                        &enc, layout, 1, shape, &b_q, &b_pool, &b_pt, &b_tiny
                    )
                    .is_err());
                    enc.finish().unwrap();
                }

                let enc = device.encode().unwrap();
                encode_rope_k_paged(
                    &enc, layout, 1, &b_k, 0, &b_pool, &b_pt, total_kv, 0, 64, 0, 10_000.0,
                )
                .unwrap();
                encode_cache_write_v_paged(&enc, layout, 1, &b_v, 0, &b_pool, &b_pt, total_kv, 0)
                    .unwrap();
                encode_attention_prefill_mma_paged(
                    &enc, layout, 1, shape, &b_q, &b_pool, &b_pt, &b_ref,
                )
                .unwrap();
                encode_attention_prefill_tensor_paged(
                    &enc, layout, 1, shape, &b_q, &b_pool, &b_pt, &b_got,
                )
                .unwrap();
                enc.finish().unwrap();

                let want = b_ref.read_f32().unwrap();
                let got = b_got.read_f32().unwrap();
                if format == KvFormat::Bf16 {
                    let b_got_ws = device.buffer(tokens * qheads * head_dim * 4).unwrap();
                    let kv_pad = total_kv.div_ceil(PREFILL_ATTN_TENSOR_BK) * PREFILL_ATTN_TENSOR_BK;
                    let b_kws = device
                        .buffer(
                            align_up_256(kv_pad * kv_heads * 4).unwrap()
                                + align_up_256(kv_pad * kv_heads * head_dim).unwrap(),
                        )
                        .unwrap();
                    let enc_ws = device.encode().unwrap();
                    encode_attention_prefill_tensor_paged_with_scratch(
                        &enc_ws,
                        layout,
                        1,
                        shape,
                        &b_q,
                        &b_pool,
                        &b_pt,
                        &b_got_ws,
                        Some(&b_kws),
                    )
                    .unwrap();
                    enc_ws.finish().unwrap();
                    for (idx, (&a, &b)) in got
                        .iter()
                        .zip(b_got_ws.read_f32().unwrap().iter())
                        .enumerate()
                    {
                        assert!(
                            (a - b).abs() <= 1e-6,
                            "prequant k_scratch mismatch (hd={head_dim}, idx={idx}): inline={a}, ws={b}"
                        );
                    }
                }
                let tol = match format {
                    KvFormat::Bf16 => 2e-3,
                    KvFormat::Int8 => 4e-3,
                    KvFormat::Fp32 => unreachable!(),
                };
                let mut max_diff = 0.0f32;
                for (i, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
                    let d = (w - g).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                    assert!(
                        d <= tol,
                        "prefill tensor paged attn mismatch (fmt={format:?}, hd={head_dim}, idx={i}): got={g}, want={w}, diff={d}"
                    );
                }
                assert!(max_diff < tol);
            }
        }

        if std::env::var_os("GENIE_BENCH_MXU").is_some() {
            for format in [KvFormat::Bf16, KvFormat::Int8] {
                let qheads = 24usize;
                let kv_heads = 4usize;
                let head_dim = 256usize;
                let offset = 2048usize;
                let tokens = 1024usize;
                let total_kv = offset + tokens;
                let layout =
                    KvPoolLayout::new(format, 16, DEFAULT_KV_PAGE_SIZE, kv_heads, head_dim)
                        .unwrap();
                let num_pages = total_kv.div_ceil(layout.page_size);
                let pt_host: Vec<u32> = (0..num_pages).map(|p| p as u32).collect();
                let b_q = device.buffer(tokens * qheads * head_dim * 4).unwrap();
                let b_pool = device.buffer(num_pages * layout.slot_bytes()).unwrap();
                let b_pt = device.buffer_from_bytes(&u32_bytes(&pt_host)).unwrap();
                let b_out = device.buffer(tokens * qheads * head_dim * 4).unwrap();
                let shape = AttentionShape {
                    tokens,
                    qheads,
                    kv_heads,
                    head_dim,
                    offset,
                    capacity: num_pages * layout.page_size,
                    scale: (head_dim as f32).sqrt().recip(),
                };
                let bench = |use_tensor: bool| -> f64 {
                    for _ in 0..2 {
                        let enc = device.encode().unwrap();
                        for l in 0..16 {
                            if use_tensor {
                                encode_attention_prefill_tensor_paged(
                                    &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_out,
                                )
                                .unwrap();
                            } else {
                                encode_attention_prefill_mma_paged(
                                    &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_out,
                                )
                                .unwrap();
                            }
                        }
                        enc.finish().unwrap();
                    }
                    let t0 = Instant::now();
                    let enc = device.encode().unwrap();
                    for l in 0..16 {
                        if use_tensor {
                            encode_attention_prefill_tensor_paged(
                                &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_out,
                            )
                            .unwrap();
                        } else {
                            encode_attention_prefill_mma_paged(
                                &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_out,
                            )
                            .unwrap();
                        }
                    }
                    enc.finish().unwrap();
                    t0.elapsed().as_secs_f64() * 1e3
                };
                let mma_ms = bench(false);
                let tensor_ms = bench(true);
                println!(
                    "=== Attn 16-layer M=1024 off=2048 ({format:?}, GQA 6:1): mma={mma_ms:.2} ms -> gqa_tensor={tensor_ms:.2} ms ({:.2}x) ===",
                    mma_ms / tensor_ms
                );
            }
        }
    }

    #[test]
    fn gdn_wy_tensor_c64_parity_and_negative_control() {
        use crate::nn::{
            encode_gdn_step, encode_gdn_wy_prefill, gdn_wy_workspace_bytes, GdnStepShape,
            GDN_STEP_KERNEL, GDN_WY_PREP_C32_KERNEL, GDN_WY_SCAN_C32_KERNEL,
        };

        let Ok(device) = Device::open(&[
            Q4_TENSOR_KERNEL,
            "normalize_qk",
            GDN_STEP_KERNEL,
            GDN_WY_PREP_C32_KERNEL,
            GDN_WY_SCAN_C32_KERNEL,
        ]) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        // Negative controls: reject state_width != 128, value_dim % 32 != 0, and undersized workspace.
        let bad_sw = GdnStepShape::new(32, 6, 128, 64, 2, 128).unwrap();
        assert!(!supports_gdn_wy_tensor_prefill(bad_sw));
        let bad_vd = GdnStepShape::new(32, 6, 24, 128, 2, 256).unwrap();
        assert!(!supports_gdn_wy_tensor_prefill(bad_vd));

        for &(tokens, k_heads, v_heads, v_dim, nonzero_init, zero_decay) in &[
            (99usize, 2usize, 6usize, 128usize, true, true),
            (192usize, 4usize, 12usize, 64usize, true, false),
        ] {
            let k_dim = 128usize;
            let key_total = k_heads * k_dim;
            let val_total = v_heads * v_dim;
            let conv_dim = 2 * key_total + val_total;

            let raw_conv = prng_f32(tokens * conv_dim, 0x9911 + tokens as u64, 1.1);
            let b_conv = device.buffer_from_bytes(&f32_bytes(&raw_conv)).unwrap();
            {
                let enc = device.encode().unwrap();
                enc.bind(0, &b_conv);
                enc.bind_at(1, &b_conv, key_total * 4);
                enc.set_u32x4(
                    2,
                    [tokens as u32, k_heads as u32, k_dim as u32, conv_dim as u32],
                );
                enc.set_f32x2(3, [(k_dim as f32).powf(-0.5), 1e-6]);
                enc.dispatch("normalize_qk", tokens, k_heads, 1).unwrap();
                enc.finish().unwrap();
            }

            let mut g_vals: Vec<f32> = prng_f32(tokens * v_heads, 0x2233 + tokens as u64, 1.0)
                .into_iter()
                .map(|x| (-x.abs() * 0.35 - 0.01).exp())
                .collect();
            if zero_decay {
                g_vals[7 * v_heads] = 0.0;
                g_vals[71 * v_heads + 1] = 1.0e-38;
            }
            let beta_vals: Vec<f32> = prng_f32(tokens * v_heads, 0x4455 + tokens as u64, 2.0)
                .into_iter()
                .map(|x| 1.0 / (1.0 + (-x).exp()))
                .collect();
            let init_state = if nonzero_init {
                prng_f32(v_heads * v_dim * k_dim, 0x6677 + tokens as u64, 0.25)
            } else {
                vec![0.0f32; v_heads * v_dim * k_dim]
            };

            let b_g = device.buffer_from_bytes(&f32_bytes(&g_vals)).unwrap();
            let b_beta = device.buffer_from_bytes(&f32_bytes(&beta_vals)).unwrap();
            let b_ref_state = device.buffer_from_bytes(&f32_bytes(&init_state)).unwrap();
            let b_got_state = device.buffer_from_bytes(&f32_bytes(&init_state)).unwrap();
            let b_ref_out = device.buffer(tokens * val_total * 4).unwrap();
            let b_got_out = device.buffer(tokens * val_total * 4).unwrap();
            let ws_bytes =
                gdn_wy_workspace_bytes(tokens, v_heads, v_dim, k_dim, k_heads, key_total).unwrap();
            let b_ws = device.buffer(ws_bytes).unwrap();
            let b_tiny_ws = device.buffer(64).unwrap();

            let shape =
                GdnStepShape::new(tokens, v_heads, v_dim, k_dim, k_heads, key_total).unwrap();
            assert!(supports_gdn_wy_tensor_prefill(shape));

            {
                let enc = device.encode().unwrap();
                assert!(encode_gdn_wy_tensor_prefill(
                    &enc,
                    shape,
                    &b_conv,
                    &b_g,
                    &b_beta,
                    &b_got_state,
                    &b_got_out,
                    &b_tiny_ws
                )
                .is_err());
                enc.finish().unwrap();
            }

            {
                let enc = device.encode().unwrap();
                encode_gdn_step(
                    &enc,
                    shape,
                    &b_conv,
                    &b_g,
                    &b_beta,
                    &b_ref_state,
                    &b_ref_out,
                )
                .unwrap();
                encode_gdn_wy_tensor_prefill(
                    &enc,
                    shape,
                    &b_conv,
                    &b_g,
                    &b_beta,
                    &b_got_state,
                    &b_got_out,
                    &b_ws,
                )
                .unwrap();
                enc.finish().unwrap();
            }

            let want_out = b_ref_out.read_f32().unwrap();
            let got_out = b_got_out.read_f32().unwrap();
            let want_state = b_ref_state.read_f32().unwrap();
            let got_state = b_got_state.read_f32().unwrap();

            let mut max_out_diff = 0.0f32;
            for (i, (&w, &g)) in want_out.iter().zip(got_out.iter()).enumerate() {
                assert!(
                    w.is_finite() && g.is_finite(),
                    "non-finite out at {i}: {w} vs {g}"
                );
                let d = (w - g).abs();
                max_out_diff = max_out_diff.max(d);
                assert!(
                    d <= 1.5e-2,
                    "gdn_wy_tensor_c64 out mismatch (tokens={tokens}, idx={i}): got={g}, want={w}, diff={d}"
                );
            }
            let mut max_st_diff = 0.0f32;
            for (i, (&w, &g)) in want_state.iter().zip(got_state.iter()).enumerate() {
                assert!(
                    w.is_finite() && g.is_finite(),
                    "non-finite state at {i}: {w} vs {g}"
                );
                let d = (w - g).abs();
                max_st_diff = max_st_diff.max(d);
                assert!(
                    d <= 1.5e-2,
                    "gdn_wy_tensor_c64 state mismatch (tokens={tokens}, idx={i}): got={g}, want={w}, diff={d}"
                );
            }
            assert!(max_out_diff < 1.5e-2 && max_st_diff < 1.5e-2);
        }

        // Microbenchmark canonical `qwen3.8-27b` 1024-token GDN layer (`48` v_heads, `16` k_heads, `128` dim):
        if std::env::var_os("GENIE_BENCH_MXU").is_some() {
            let tokens = 1024usize;
            let k_heads = 16usize;
            let v_heads = 48usize;
            let k_dim = 128usize;
            let v_dim = 128usize;
            let key_total = k_heads * k_dim;
            let val_total = v_heads * v_dim;
            let conv_dim = 2 * key_total + val_total;
            let shape =
                GdnStepShape::new(tokens, v_heads, v_dim, k_dim, k_heads, key_total).unwrap();
            let b_conv = device.buffer(tokens * conv_dim * 4).unwrap();
            let b_g = device.buffer(tokens * v_heads * 4).unwrap();
            let b_beta = device.buffer(tokens * v_heads * 4).unwrap();
            let b_state = device.buffer(v_heads * v_dim * k_dim * 4).unwrap();
            let b_out = device.buffer(tokens * val_total * 4).unwrap();
            let b_ws = device
                .buffer(
                    gdn_wy_workspace_bytes(tokens, v_heads, v_dim, k_dim, k_heads, key_total)
                        .unwrap(),
                )
                .unwrap();

            let bench = |use_tensor: bool| -> f64 {
                for _ in 0..3 {
                    let enc = device.encode().unwrap();
                    for _ in 0..8 {
                        if use_tensor {
                            encode_gdn_wy_tensor_prefill(
                                &enc, shape, &b_conv, &b_g, &b_beta, &b_state, &b_out, &b_ws,
                            )
                            .unwrap();
                        } else {
                            encode_gdn_wy_prefill(
                                &enc, shape, &b_conv, &b_g, &b_beta, &b_state, &b_out, &b_ws,
                            )
                            .unwrap();
                        }
                    }
                    enc.finish().unwrap();
                }
                let t0 = Instant::now();
                let enc = device.encode().unwrap();
                for _ in 0..48 {
                    if use_tensor {
                        encode_gdn_wy_tensor_prefill(
                            &enc, shape, &b_conv, &b_g, &b_beta, &b_state, &b_out, &b_ws,
                        )
                        .unwrap();
                    } else {
                        encode_gdn_wy_prefill(
                            &enc, shape, &b_conv, &b_g, &b_beta, &b_state, &b_out, &b_ws,
                        )
                        .unwrap();
                    }
                }
                enc.finish().unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let fp32_ms = bench(false);
            let tensor_ms = bench(true);
            println!(
                "=== GDN 48-layer M=1024: fp32_wy_c32={fp32_ms:.2} ms -> tensor_wy_c64={tensor_ms:.2} ms ({:.2}x) ===",
                fp32_ms / tensor_ms
            );
        }
    }

    #[test]
    fn split_bf16_to_f32_parity_and_negative_control() {
        let Ok(device) = Device::open(QUANT_TENSOR_KERNELS) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }
        let rows = 5usize;
        for cols3 in [[256usize, 64, 64], [130, 35, 19]] {
            let total = cols3.iter().sum::<usize>();
            let raw: Vec<u16> = (0..(rows * total))
                .map(|i| f32_to_bf16_bits(((i as f32) * 0.137).sin() * 3.5))
                .collect();
            let raw_bytes: Vec<u8> = raw.iter().flat_map(|w| w.to_le_bytes()).collect();
            let src = device.buffer_from_bytes(&raw_bytes).unwrap();
            let d0 = device.buffer(rows * cols3[0] * 4).unwrap();
            let d1 = device.buffer(rows * cols3[1] * 4).unwrap();
            let d2 = device.buffer(rows * cols3[2] * 4).unwrap();

            // Negative control: undersized destination must fail cleanly.
            let tiny = device.buffer(4).unwrap();
            let enc_bad = device.encode().unwrap();
            assert!(
                encode_split3_bf16_to_f32(&enc_bad, rows, cols3, &src, [&tiny, &d1, &d2]).is_err()
            );

            let enc = device.encode().unwrap();
            encode_split3_bf16_to_f32(&enc, rows, cols3, &src, [&d0, &d1, &d2]).unwrap();
            enc.finish().unwrap();

            let g0 = d0.read_f32().unwrap();
            let g1 = d1.read_f32().unwrap();
            let g2 = d2.read_f32().unwrap();
            for r in 0..rows {
                for c in 0..cols3[0] {
                    assert_eq!(g0[r * cols3[0] + c], bf16_bits_to_f32(raw[r * total + c]));
                }
                for c in 0..cols3[1] {
                    assert_eq!(
                        g1[r * cols3[1] + c],
                        bf16_bits_to_f32(raw[r * total + cols3[0] + c])
                    );
                }
                for c in 0..cols3[2] {
                    assert_eq!(
                        g2[r * cols3[2] + c],
                        bf16_bits_to_f32(raw[r * total + cols3[0] + cols3[1] + c])
                    );
                }
            }
        }

        for cols4 in [[256usize, 128, 48, 48], [130, 66, 17, 17]] {
            let total = cols4.iter().sum::<usize>();
            let raw: Vec<u16> = (0..(rows * total))
                .map(|i| f32_to_bf16_bits(((i as f32) * 0.091).cos() * 2.75))
                .collect();
            let raw_bytes: Vec<u8> = raw.iter().flat_map(|w| w.to_le_bytes()).collect();
            let src = device.buffer_from_bytes(&raw_bytes).unwrap();
            let d0 = device.buffer(rows * cols4[0] * 4).unwrap();
            let d1 = device.buffer(rows * cols4[1] * 4).unwrap();
            let d2 = device.buffer(rows * cols4[2] * 4).unwrap();
            let d3 = device.buffer(rows * cols4[3] * 4).unwrap();

            let tiny = device.buffer(4).unwrap();
            let enc_bad = device.encode().unwrap();
            assert!(
                encode_split4_bf16_to_f32(&enc_bad, rows, cols4, &src, [&d0, &d1, &d2, &tiny])
                    .is_err()
            );

            let enc = device.encode().unwrap();
            encode_split4_bf16_to_f32(&enc, rows, cols4, &src, [&d0, &d1, &d2, &d3]).unwrap();
            enc.finish().unwrap();

            let g0 = d0.read_f32().unwrap();
            let g1 = d1.read_f32().unwrap();
            let g2 = d2.read_f32().unwrap();
            let g3 = d3.read_f32().unwrap();
            let o1 = cols4[0];
            let o2 = o1 + cols4[1];
            let o3 = o2 + cols4[2];
            for r in 0..rows {
                for c in 0..cols4[0] {
                    assert_eq!(g0[r * cols4[0] + c], bf16_bits_to_f32(raw[r * total + c]));
                }
                for c in 0..cols4[1] {
                    assert_eq!(
                        g1[r * cols4[1] + c],
                        bf16_bits_to_f32(raw[r * total + o1 + c])
                    );
                }
                for c in 0..cols4[2] {
                    assert_eq!(
                        g2[r * cols4[2] + c],
                        bf16_bits_to_f32(raw[r * total + o2 + c])
                    );
                }
                for c in 0..cols4[3] {
                    assert_eq!(
                        g3[r * cols4[3] + c],
                        bf16_bits_to_f32(raw[r * total + o3 + c])
                    );
                }
            }
        }
    }

    #[test]
    fn conv1d_silu_vec4_and_normalize_qk_warp_parity_and_negative_control() {
        let Ok(device) = Device::open(&[
            "conv1d_silu",
            "conv1d_silu_prefill",
            "conv1d_state_update",
            "normalize_qk",
        ]) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }
        // Verify `conv1d_silu_prefill_vec4` against `conv1d_silu` across `tokens = 29, channels = 64`.
        let tokens = 29usize;
        let channels = 64usize;
        let qkv_host = prng_f32(tokens * channels, 0x7101, 1.2);
        let st_init = prng_f32(3 * channels, 0x7102, 0.8);
        let w_bf16: Vec<u16> = prng_f32(channels * 4, 0x7103, 0.5)
            .into_iter()
            .map(f32_to_bf16_bits)
            .collect();
        let w_bytes: Vec<u8> = w_bf16.iter().flat_map(|w| w.to_le_bytes()).collect();

        let b_qkv = device.buffer_from_bytes(&f32_bytes(&qkv_host)).unwrap();
        let b_w = device.buffer_from_bytes(&w_bytes).unwrap();
        let b_st_ref = device.buffer_from_bytes(&f32_bytes(&st_init)).unwrap();
        let b_st_got = device.buffer_from_bytes(&f32_bytes(&st_init)).unwrap();
        let b_out_ref = device.buffer(tokens * channels * 4).unwrap();
        let b_out_got = device.buffer(tokens * channels * 4).unwrap();

        let enc = device.encode().unwrap();
        enc.bind(0, &b_qkv);
        enc.bind(1, &b_w);
        enc.bind(2, &b_out_ref);
        enc.bind(3, &b_st_ref);
        enc.set_u32x2(4, [tokens as u32, channels as u32]);
        enc.dispatch("conv1d_silu", channels, 1, 1).unwrap();
        crate::nn::encode_conv1d_silu(
            &enc, &b_qkv, 0, &b_w, &b_out_got, 0, &b_st_got, tokens, channels,
        )
        .unwrap();
        enc.finish().unwrap();

        let ref_v = b_out_ref.read_f32().unwrap();
        let got_v = b_out_got.read_f32().unwrap();
        for (i, (&r, &g)) in ref_v.iter().zip(got_v.iter()).enumerate() {
            assert!(
                (r - g).abs() <= 1e-5,
                "conv1d_silu_prefill_vec4 mismatch at {i}: got={g}, want={r}"
            );
        }
        assert_eq!(b_st_ref.read_f32().unwrap(), b_st_got.read_f32().unwrap());

        // Verify `encode_normalize_qk_warp` + negative control on undersized buffer.
        let n_tok = 19usize;
        let k_heads = 6usize;
        let k_dim = 128usize;
        let key_total = k_heads * k_dim;
        let stride = 2 * key_total + 256;
        let conv_init = prng_f32(n_tok * stride, 0x8201, 1.5);
        let b_ref = device.buffer_from_bytes(&f32_bytes(&conv_init)).unwrap();
        let b_got = device.buffer_from_bytes(&f32_bytes(&conv_init)).unwrap();
        let b_tiny = device.buffer(64).unwrap();

        {
            let enc_bad = device.encode().unwrap();
            assert!(encode_normalize_qk_warp(
                &enc_bad, &b_tiny, n_tok, k_heads, k_dim, stride, key_total
            )
            .is_err());
        }

        let enc2 = device.encode().unwrap();
        enc2.bind(0, &b_ref);
        enc2.bind_at(1, &b_ref, key_total * 4);
        enc2.set_u32x4(
            2,
            [n_tok as u32, k_heads as u32, k_dim as u32, stride as u32],
        );
        enc2.set_f32x2(3, [(k_dim as f32).powf(-0.5), 1e-6]);
        enc2.dispatch("normalize_qk", n_tok, k_heads, 1).unwrap();
        assert!(
            encode_normalize_qk_warp(&enc2, &b_got, n_tok, k_heads, k_dim, stride, key_total)
                .unwrap()
        );
        enc2.finish().unwrap();

        for (i, (&r, &g)) in b_ref
            .read_f32()
            .unwrap()
            .iter()
            .zip(b_got.read_f32().unwrap().iter())
            .enumerate()
        {
            assert!(
                (r - g).abs() <= 1e-6,
                "normalize_qk_warp mismatch at {i}: got={g}, want={r}"
            );
        }
    }

    #[test]
    fn tile_r4_gemv_and_fused_prep_kernels_parity_and_negative_control() {
        let Ok(device) = Device::open(&["split_qgate", "rmsnorm", "conv1d_silu", "gdn_gates"])
        else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        // 1. Verify `tile_r4` `q4_gemv_mxu_g32` (`rows in 2..=4`) with fused `in_signs` + `swiglu_concat_bf16` + `Fwht32AddF32`.
        for rows in [2usize, 3, 4] {
            let out_features = 96usize;
            let in_features = 256usize;
            let (packed, scales, zps, w_deq) =
                build_q4_zp_fixture(out_features, in_features, 32, 0x9100 + rows as u64);
            let gu_f32 = prng_f32(rows * 2 * in_features, 0x9200 + rows as u64, 0.9);
            let gu_bf16: Vec<u16> = gu_f32.iter().copied().map(f32_to_bf16_bits).collect();
            let in_signs = prng_signs(in_features, 0x9301);
            let out_signs = prng_signs(out_features, 0x9302);
            let bias_bf16: Vec<u16> = prng_f32(out_features, 0x9303, 0.25)
                .into_iter()
                .map(f32_to_bf16_bits)
                .collect();
            let res_init = prng_f32(rows * out_features, 0x9304, 0.4);

            let mut swiglu = vec![0.0f32; rows * in_features];
            for r in 0..rows {
                for k in 0..in_features {
                    let g = bf16_bits_to_f32(gu_bf16[r * 2 * in_features + k]);
                    let u = bf16_bits_to_f32(gu_bf16[r * 2 * in_features + in_features + k]);
                    swiglu[r * in_features + k] = (g / (1.0 + (-g).exp())) * u;
                }
            }
            let x_rot = cpu_fwht32_in(&swiglu, &in_signs, in_features);
            let mut ref_rot = vec![0.0f32; rows * out_features];
            for m in 0..rows {
                for n in 0..out_features {
                    let mut sum = 0.0f64;
                    for k in 0..in_features {
                        sum += (x_rot[m * in_features + k] as f64)
                            * (w_deq[n * in_features + k] as f64);
                    }
                    ref_rot[m * out_features + n] = sum as f32;
                }
            }
            let ref_unrot = cpu_fwht32_out(&ref_rot, &out_signs, out_features);

            let b_packed = device.buffer_from_bytes(&u32_bytes(&packed)).unwrap();
            let b_scales = device.buffer_from_bytes(&u16_bytes(&scales)).unwrap();
            let b_zps = device.buffer_from_bytes(&zps).unwrap();
            let mxu = repack_q4_zp_slices_to_mxu(
                &device,
                in_features,
                MxuGroupSize::G32,
                &[(out_features, &b_packed, &b_scales, &b_zps)],
            )
            .unwrap();
            let b_gu = device.buffer_from_bytes(&u16_bytes(&gu_bf16)).unwrap();
            let b_is = device
                .buffer_from_bytes(&u32_bytes(&pack_fwht32_signs(&in_signs).unwrap()))
                .unwrap();
            let b_os = device
                .buffer_from_bytes(&u32_bytes(&pack_fwht32_signs(&out_signs).unwrap()))
                .unwrap();
            let b_bias = device.buffer_from_bytes(&u16_bytes(&bias_bf16)).unwrap();
            let b_out = device.buffer_from_bytes(&f32_bytes(&res_init)).unwrap();

            let enc = device.encode().unwrap();
            encode_q4_gemv_mxu_ext(
                &enc,
                rows,
                in_features,
                &b_gu,
                Some(&b_is),
                true,
                &mxu,
                &b_out,
                out_features,
                Some(&b_bias),
                MxuEpilogue::Fwht32AddF32 { out_signs: &b_os },
            )
            .unwrap();
            enc.finish().unwrap();

            let got = b_out.read_f32().unwrap();
            for i in 0..(rows * out_features) {
                let want =
                    res_init[i] + ref_unrot[i] + bf16_bits_to_f32(bias_bf16[i % out_features]);
                let diff = (got[i] - want).abs();
                assert!(
                    diff < 3e-3,
                    "tile_r4 gemv mismatch rows={rows} idx={i}: got={}, want={want}, diff={diff}",
                    got[i]
                );
            }
        }

        // 2. Verify `encode_qkv_split_qgate_qknorm_bf16` & `encode_qgate_split_qknorm_f32` + negative controls.
        for head_dim in [128usize, 256] {
            let rows = 6usize;
            let qheads = 5usize;
            let kheads = 2usize;
            let eps = 1e-6f32;
            let qg_cols = qheads * 2 * head_dim;
            let kv_cols = kheads * head_dim;
            let src_cols = qg_cols + 2 * kv_cols;

            let qkv_bf16: Vec<u16> = prng_f32(rows * src_cols, 0xa100 + head_dim as u64, 1.4)
                .into_iter()
                .map(f32_to_bf16_bits)
                .collect();
            let qn = prng_f32(head_dim, 0xa201, 0.5);
            let kn = prng_f32(head_dim, 0xa202, 0.5);

            let b_qkv_bf16 = device.buffer_from_bytes(&u16_bytes(&qkv_bf16)).unwrap();
            let b_qn = device.buffer_from_bytes(&f32_bytes(&qn)).unwrap();
            let b_kn = device.buffer_from_bytes(&f32_bytes(&kn)).unwrap();

            let b_qg_ref = device.buffer(rows * qg_cols * 4).unwrap();
            let b_k_ref = device.buffer(rows * kv_cols * 4).unwrap();
            let b_v_ref = device.buffer(rows * kv_cols * 4).unwrap();
            let b_q_ref = device.buffer(rows * qheads * head_dim * 4).unwrap();
            let b_g_ref = device.buffer(rows * qheads * head_dim * 4).unwrap();

            let b_q_got1 = device.buffer(rows * qheads * head_dim * 4).unwrap();
            let b_g_got1 = device.buffer(rows * qheads * head_dim * 4).unwrap();
            let b_k_got1 = device.buffer(rows * kv_cols * 4).unwrap();
            let b_v_got1 = device.buffer(rows * kv_cols * 4).unwrap();

            // Negative control: undersized `q_out` buffer must error cleanly.
            let b_tiny = device.buffer(16).unwrap();
            {
                let enc_bad = device.encode().unwrap();
                assert!(encode_qkv_split_qgate_qknorm_bf16(
                    &enc_bad,
                    rows,
                    qheads,
                    kheads,
                    head_dim,
                    eps,
                    &b_qkv_bf16,
                    &b_qn,
                    &b_kn,
                    &b_tiny,
                    &b_g_got1,
                    &b_k_got1,
                    &b_v_got1,
                )
                .is_err());
            }

            let enc = device.encode().unwrap();
            encode_split3_bf16_to_f32(
                &enc,
                rows,
                [qg_cols, kv_cols, kv_cols],
                &b_qkv_bf16,
                [&b_qg_ref, &b_k_ref, &b_v_ref],
            )
            .unwrap();
            enc.finish().unwrap();

            // Copy un-normed `b_k_ref` for `encode_qgate_split_qknorm_f32`.
            let b_k_got2 = device
                .buffer_from_bytes(&f32_bytes(&b_k_ref.read_f32().unwrap()))
                .unwrap();
            let b_q_got2 = device.buffer(rows * qheads * head_dim * 4).unwrap();
            let b_g_got2 = device.buffer(rows * qheads * head_dim * 4).unwrap();

            {
                let enc_bad2 = device.encode().unwrap();
                assert!(encode_qgate_split_qknorm_f32(
                    &enc_bad2, rows, qheads, kheads, head_dim, eps, &b_qg_ref, &b_k_got2, &b_qn,
                    &b_kn, &b_tiny, &b_g_got2,
                )
                .is_err());
            }

            let enc2 = device.encode().unwrap();
            enc2.bind(0, &b_qg_ref);
            enc2.bind(1, &b_q_ref);
            enc2.bind(2, &b_g_ref);
            enc2.set_u32x3(3, [rows as u32, qheads as u32, head_dim as u32]);
            enc2.dispatch("split_qgate", rows * qheads * head_dim, 1, 1)
                .unwrap();
            crate::nn::encode_rmsnorm(
                &enc2,
                &b_q_ref,
                &b_qn,
                &b_q_ref,
                head_dim,
                rows * qheads,
                eps,
            )
            .unwrap();
            crate::nn::encode_rmsnorm(
                &enc2,
                &b_k_ref,
                &b_kn,
                &b_k_ref,
                head_dim,
                rows * kheads,
                eps,
            )
            .unwrap();
            assert!(encode_qkv_split_qgate_qknorm_bf16(
                &enc2,
                rows,
                qheads,
                kheads,
                head_dim,
                eps,
                &b_qkv_bf16,
                &b_qn,
                &b_kn,
                &b_q_got1,
                &b_g_got1,
                &b_k_got1,
                &b_v_got1,
            )
            .unwrap());
            assert!(encode_qgate_split_qknorm_f32(
                &enc2, rows, qheads, kheads, head_dim, eps, &b_qg_ref, &b_k_got2, &b_qn, &b_kn,
                &b_q_got2, &b_g_got2,
            )
            .unwrap());
            enc2.finish().unwrap();

            for (label, want, got) in [
                (
                    "bf16_q",
                    b_q_ref.read_f32().unwrap(),
                    b_q_got1.read_f32().unwrap(),
                ),
                (
                    "bf16_g",
                    b_g_ref.read_f32().unwrap(),
                    b_g_got1.read_f32().unwrap(),
                ),
                (
                    "bf16_k",
                    b_k_ref.read_f32().unwrap(),
                    b_k_got1.read_f32().unwrap(),
                ),
                (
                    "bf16_v",
                    b_v_ref.read_f32().unwrap(),
                    b_v_got1.read_f32().unwrap(),
                ),
                (
                    "f32_q",
                    b_q_ref.read_f32().unwrap(),
                    b_q_got2.read_f32().unwrap(),
                ),
                (
                    "f32_g",
                    b_g_ref.read_f32().unwrap(),
                    b_g_got2.read_f32().unwrap(),
                ),
                (
                    "f32_k",
                    b_k_ref.read_f32().unwrap(),
                    b_k_got2.read_f32().unwrap(),
                ),
            ] {
                for (i, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
                    assert!(
                        (w - g).abs() <= 2e-6,
                        "{label} hd={head_dim} mismatch at {i}: got={g}, want={w}"
                    );
                }
            }
        }

        // 3. Verify `encode_gdn_bf16_strided_prep` against `split4_bf16_to_f32` + `gdn_gates` + `conv1d_silu`.
        let tokens = 21usize;
        let conv_dim = 128usize;
        let z_cols = 64usize;
        let v_heads = 16usize;
        let row_stride = conv_dim + z_cols + 2 * v_heads;
        let qzba_bf16: Vec<u16> = prng_f32(tokens * row_stride, 0xb101, 1.3)
            .into_iter()
            .map(f32_to_bf16_bits)
            .collect();
        let conv_w: Vec<u16> = prng_f32(conv_dim * 4, 0xb102, 0.5)
            .into_iter()
            .map(f32_to_bf16_bits)
            .collect();
        let a_log = prng_f32(v_heads, 0xb103, 0.6);
        let dt_bias = prng_f32(v_heads, 0xb104, 0.4);
        let st_init = prng_f32(3 * conv_dim, 0xb105, 0.7);

        let b_qzba = device.buffer_from_bytes(&u16_bytes(&qzba_bf16)).unwrap();
        let b_cw = device.buffer_from_bytes(&u16_bytes(&conv_w)).unwrap();
        let b_alog = device.buffer_from_bytes(&f32_bytes(&a_log)).unwrap();
        let b_dtb = device.buffer_from_bytes(&f32_bytes(&dt_bias)).unwrap();

        let b_st_ref = device.buffer_from_bytes(&f32_bytes(&st_init)).unwrap();
        let b_cin_ref = device.buffer(tokens * conv_dim * 4).unwrap();
        let b_cout_ref = device.buffer(tokens * conv_dim * 4).unwrap();
        let b_z_ref = device.buffer(tokens * z_cols * 4).unwrap();
        let b_gb_ref = device.buffer(tokens * v_heads * 4).unwrap();
        let b_ga_ref = device.buffer(tokens * v_heads * 4).unwrap();
        let b_g_ref = device.buffer(tokens * v_heads * 4).unwrap();
        let b_beta_ref = device.buffer(tokens * v_heads * 4).unwrap();

        let b_st_got = device.buffer_from_bytes(&f32_bytes(&st_init)).unwrap();
        let b_cout_got = device.buffer(tokens * conv_dim * 4).unwrap();
        let b_z_got = device.buffer(tokens * z_cols * 4).unwrap();
        let b_g_got = device.buffer(tokens * v_heads * 4).unwrap();
        let b_beta_got = device.buffer(tokens * v_heads * 4).unwrap();

        let b_tiny = device.buffer(16).unwrap();
        {
            let enc_bad = device.encode().unwrap();
            assert!(encode_gdn_bf16_strided_prep(
                &enc_bad,
                tokens,
                conv_dim,
                z_cols,
                v_heads,
                &b_qzba,
                &b_cw,
                &b_alog,
                &b_dtb,
                &b_st_got,
                &b_tiny,
                &b_z_got,
                &b_g_got,
                &b_beta_got,
            )
            .is_err());
        }

        let enc = device.encode().unwrap();
        encode_split4_bf16_to_f32(
            &enc,
            tokens,
            [conv_dim, z_cols, v_heads, v_heads],
            &b_qzba,
            [&b_cin_ref, &b_z_ref, &b_gb_ref, &b_ga_ref],
        )
        .unwrap();
        enc.bind(0, &b_ga_ref);
        enc.bind(1, &b_gb_ref);
        enc.bind(2, &b_alog);
        enc.bind(3, &b_dtb);
        enc.bind(4, &b_g_ref);
        enc.bind(5, &b_beta_ref);
        enc.set_u32x2(6, [tokens as u32, v_heads as u32]);
        enc.dispatch("gdn_gates", tokens * v_heads, 1, 1).unwrap();
        enc.bind(0, &b_cin_ref);
        enc.bind(1, &b_cw);
        enc.bind(2, &b_cout_ref);
        enc.bind(3, &b_st_ref);
        enc.set_u32x2(4, [tokens as u32, conv_dim as u32]);
        enc.dispatch("conv1d_silu", conv_dim, 1, 1).unwrap();

        assert!(encode_gdn_bf16_strided_prep(
            &enc,
            tokens,
            conv_dim,
            z_cols,
            v_heads,
            &b_qzba,
            &b_cw,
            &b_alog,
            &b_dtb,
            &b_st_got,
            &b_cout_got,
            &b_z_got,
            &b_g_got,
            &b_beta_got,
        )
        .unwrap());
        enc.finish().unwrap();

        for (label, tol, want, got) in [
            (
                "conv_out",
                1e-5f32,
                b_cout_ref.read_f32().unwrap(),
                b_cout_got.read_f32().unwrap(),
            ),
            (
                "z",
                0.0f32,
                b_z_ref.read_f32().unwrap(),
                b_z_got.read_f32().unwrap(),
            ),
            (
                "g",
                1e-6f32,
                b_g_ref.read_f32().unwrap(),
                b_g_got.read_f32().unwrap(),
            ),
            (
                "beta",
                1e-6f32,
                b_beta_ref.read_f32().unwrap(),
                b_beta_got.read_f32().unwrap(),
            ),
            (
                "conv_state",
                0.0f32,
                b_st_ref.read_f32().unwrap(),
                b_st_got.read_f32().unwrap(),
            ),
        ] {
            for (i, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
                assert!(
                    (w - g).abs() <= tol,
                    "gdn_bf16_strided_prep {label} mismatch at {i}: got={g}, want={w}"
                );
            }
        }
    }

    #[test]
    fn mul_sigmoid_vec4_and_fused_qkv_rope_parity_and_negative_control() {
        let Ok(device) = Device::open(&[
            crate::nn::MUL_SIGMOID_FWHT32_IN_TO_I8_G64_KERNEL,
            MUL_SIGMOID_FWHT32_IN_TO_I8_G64_VEC4_KERNEL,
            QKV_SPLIT_QGATE_QKNORM_BF16_KERNEL,
            QGATE_SPLIT_QKNORM_F32_KERNEL,
            SPLIT3_BF16_TO_F32_KERNEL,
            "split_qgate",
            "rmsnorm",
            "rope_q",
        ]) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        // 1. `mul_sigmoid_fwht32_in_to_i8_g64_vec4` vs `mul_sigmoid_fwht32_in_to_i8_g64` + negative control.
        let rows = 11usize;
        let cols = 640usize;
        let attn_out = prng_f32(rows * cols, 0xc301, 1.2);
        let gate = prng_f32(rows * cols, 0xc302, 2.0);
        let signs = prng_signs(cols, 0xc303);
        let b_attn = device.buffer_from_bytes(&f32_bytes(&attn_out)).unwrap();
        let b_gate = device.buffer_from_bytes(&f32_bytes(&gate)).unwrap();
        let b_signs = device
            .buffer_from_bytes(&u32_bytes(&pack_fwht32_signs(&signs).unwrap()))
            .unwrap();
        let b_c_ref = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
        let b_s_ref = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();
        let b_c_got = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
        let b_s_got = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();
        let b_tiny = device.buffer(16).unwrap();

        {
            let enc_bad = device.encode().unwrap();
            assert!(encode_mul_sigmoid_fwht32_in_to_i8_g64_vec4(
                &enc_bad, rows, 608, // not 64-aligned
                &b_attn, &b_gate, &b_signs, &b_c_got, &b_s_got,
            )
            .is_err());
            assert!(encode_mul_sigmoid_fwht32_in_to_i8_g64_vec4(
                &enc_bad, rows, cols, &b_attn, &b_gate, &b_signs, &b_tiny, &b_s_got,
            )
            .is_err());
        }

        let enc = device.encode().unwrap();
        crate::nn::encode_mul_sigmoid_fwht32_in_to_i8_g64(
            &enc, rows, cols, &b_attn, &b_gate, &b_signs, &b_c_ref, &b_s_ref,
        )
        .unwrap();
        encode_mul_sigmoid_fwht32_in_to_i8_g64_vec4(
            &enc, rows, cols, &b_attn, &b_gate, &b_signs, &b_c_got, &b_s_got,
        )
        .unwrap();
        enc.finish().unwrap();

        let c_ref = b_c_ref.read_bytes();
        let c_got = b_c_got.read_bytes();
        for i in 0..(rows * cols) {
            let diff = ((c_ref[i] as i8 as i16) - (c_got[i] as i8 as i16)).abs();
            assert!(
                diff <= 1,
                "mul_sigmoid_vec4 code mismatch at {i}: got={}, want={}",
                c_got[i] as i8,
                c_ref[i] as i8
            );
        }
        for (i, (&w, &g)) in b_s_ref
            .read_f32()
            .unwrap()
            .iter()
            .zip(b_s_got.read_f32().unwrap().iter())
            .enumerate()
        {
            assert!(
                (w - g).abs() <= 1e-4,
                "mul_sigmoid_vec4 scale mismatch at {i}: got={g}, want={w}"
            );
        }

        // 2. Fused partial `rope_q` in `encode_qkv_split_qgate_qknorm_rope_bf16` &
        //    `encode_qgate_split_qknorm_rope_f32` vs standalone `rope_q`.
        for &(head_dim, rotary_dim) in &[(128usize, 32usize), (128, 128), (256, 64)] {
            let r_rows = 7usize;
            let qheads = 5usize;
            let kheads = 2usize;
            let eps = 1e-6f32;
            let rope_offset = 19u32;
            let theta = 10_000_000.0f32;
            let qg_cols = qheads * 2 * head_dim;
            let kv_cols = kheads * head_dim;
            let src_cols = qg_cols + 2 * kv_cols;

            let qkv_bf16: Vec<u16> = prng_f32(r_rows * src_cols, 0xd100 + (rotary_dim as u64), 1.3)
                .into_iter()
                .map(f32_to_bf16_bits)
                .collect();
            let qn = prng_f32(head_dim, 0xd201, 0.5);
            let kn = prng_f32(head_dim, 0xd202, 0.5);

            let b_qkv = device.buffer_from_bytes(&u16_bytes(&qkv_bf16)).unwrap();
            let b_qn = device.buffer_from_bytes(&f32_bytes(&qn)).unwrap();
            let b_kn = device.buffer_from_bytes(&f32_bytes(&kn)).unwrap();
            let b_qg_ref = device.buffer(r_rows * qg_cols * 4).unwrap();
            let b_k_ref = device.buffer(r_rows * kv_cols * 4).unwrap();
            let b_v_ref = device.buffer(r_rows * kv_cols * 4).unwrap();
            let b_q_unrot = device.buffer(r_rows * qheads * head_dim * 4).unwrap();
            let b_q_rot_ref = device.buffer(r_rows * qheads * head_dim * 4).unwrap();
            let b_g_ref = device.buffer(r_rows * qheads * head_dim * 4).unwrap();

            let b_q_got_bf16 = device.buffer(r_rows * qheads * head_dim * 4).unwrap();
            let b_g_got_bf16 = device.buffer(r_rows * qheads * head_dim * 4).unwrap();
            let b_k_got_bf16 = device.buffer(r_rows * kv_cols * 4).unwrap();
            let b_v_got_bf16 = device.buffer(r_rows * kv_cols * 4).unwrap();

            let enc1 = device.encode().unwrap();
            // Unsupported rotary_dim must return Ok(false) cleanly without dispatching.
            assert!(!encode_qkv_split_qgate_qknorm_rope_bf16(
                &enc1,
                r_rows,
                qheads,
                kheads,
                head_dim,
                eps,
                Some((48, rope_offset, theta)),
                &b_qkv,
                &b_qn,
                &b_kn,
                &b_q_got_bf16,
                &b_g_got_bf16,
                &b_k_got_bf16,
                &b_v_got_bf16,
            )
            .unwrap());
            encode_split3_bf16_to_f32(
                &enc1,
                r_rows,
                [qg_cols, kv_cols, kv_cols],
                &b_qkv,
                [&b_qg_ref, &b_k_ref, &b_v_ref],
            )
            .unwrap();
            enc1.finish().unwrap();

            let b_k_got_f32 = device
                .buffer_from_bytes(&f32_bytes(&b_k_ref.read_f32().unwrap()))
                .unwrap();
            let b_q_got_f32 = device.buffer(r_rows * qheads * head_dim * 4).unwrap();
            let b_g_got_f32 = device.buffer(r_rows * qheads * head_dim * 4).unwrap();

            let enc2 = device.encode().unwrap();
            enc2.bind(0, &b_qg_ref);
            enc2.bind(1, &b_q_unrot);
            enc2.bind(2, &b_g_ref);
            enc2.set_u32x3(3, [r_rows as u32, qheads as u32, head_dim as u32]);
            enc2.dispatch("split_qgate", r_rows * qheads * head_dim, 1, 1)
                .unwrap();
            crate::nn::encode_rmsnorm(
                &enc2,
                &b_q_unrot,
                &b_qn,
                &b_q_unrot,
                head_dim,
                r_rows * qheads,
                eps,
            )
            .unwrap();
            enc2.bind(0, &b_q_unrot);
            enc2.bind(1, &b_q_rot_ref);
            enc2.set_u32x3(2, [qheads as u32, head_dim as u32, r_rows as u32]);
            enc2.set_u32x3(3, [rotary_dim as u32, rope_offset, 0]);
            enc2.set_f32(4, theta);
            enc2.dispatch("rope_q", r_rows * qheads * head_dim, 1, 1)
                .unwrap();

            assert!(encode_qkv_split_qgate_qknorm_rope_bf16(
                &enc2,
                r_rows,
                qheads,
                kheads,
                head_dim,
                eps,
                Some((rotary_dim, rope_offset, theta)),
                &b_qkv,
                &b_qn,
                &b_kn,
                &b_q_got_bf16,
                &b_g_got_bf16,
                &b_k_got_bf16,
                &b_v_got_bf16,
            )
            .unwrap());
            assert!(encode_qgate_split_qknorm_rope_f32(
                &enc2,
                r_rows,
                qheads,
                kheads,
                head_dim,
                eps,
                Some((rotary_dim, rope_offset, theta)),
                &b_qg_ref,
                &b_k_got_f32,
                &b_qn,
                &b_kn,
                &b_q_got_f32,
                &b_g_got_f32,
            )
            .unwrap());
            enc2.finish().unwrap();

            let q_ref = b_q_rot_ref.read_f32().unwrap();
            for (lbl, got) in [
                ("bf16_rope_q", b_q_got_bf16.read_f32().unwrap()),
                ("f32_rope_q", b_q_got_f32.read_f32().unwrap()),
            ] {
                for (i, (&w, &g)) in q_ref.iter().zip(got.iter()).enumerate() {
                    assert!(
                        (w - g).abs() <= 5e-6,
                        "{lbl} hd={head_dim} rot={rotary_dim} mismatch at {i}: got={g}, want={w}"
                    );
                }
            }
        }
    }

    #[test]
    fn gdn_deferred_prep_and_wy_tree_parity_and_negative_control() {
        let Ok(device) = Device::open(&[
            CONV1D_SILU_BF16_STRIDED_KERNEL,
            SPLIT_Z_GDN_GATES_BF16_KERNEL,
            GDN_BF16_DEFERRED_PREP_KERNEL,
            GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL,
            GDN_NORM_GATE_TO_I8_G64_KERNEL,
            GDN_NORM_GATE_FWHT32_IN_TO_I8_G64_VEC4_KERNEL,
            NORMALIZE_QK_WARP_KERNEL,
            SPLIT4_BF16_TO_F32_KERNEL,
            "gdn_gates",
            "conv1d_silu_tree_deferred",
            "conv1d_silu_deferred",
            "gdn_step_tree_deferred_w16",
        ]) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        // 1. `encode_gdn_bf16_strided_prep_norm` vs unfused `strided_prep` + `normalize_qk_warp`.
        let k_heads = 2usize;
        let v_heads = 4usize;
        let k_hd = 128usize;
        let v_hd = 128usize;
        let key_dim = k_heads * k_hd;
        let z_cols = v_heads * v_hd;
        let conv_dim = 2 * key_dim + z_cols;
        let row_stride = conv_dim + z_cols + 2 * v_heads;
        let p_tokens = 25usize;

        let qzba_bf16: Vec<u16> = prng_f32(p_tokens * row_stride, 0xe101, 1.1)
            .into_iter()
            .map(f32_to_bf16_bits)
            .collect();
        let conv_w_bf16: Vec<u16> = prng_f32(conv_dim * 4, 0xe102, 0.4)
            .into_iter()
            .map(f32_to_bf16_bits)
            .collect();
        let a_log = prng_f32(v_heads, 0xe103, 0.8);
        let dt_bias = prng_f32(v_heads, 0xe104, 0.5);
        let init_conv = prng_f32(3 * conv_dim, 0xe105, 0.9);

        let b_qzba = device.buffer_from_bytes(&u16_bytes(&qzba_bf16)).unwrap();
        let b_cw = device.buffer_from_bytes(&u16_bytes(&conv_w_bf16)).unwrap();
        let b_alog = device.buffer_from_bytes(&f32_bytes(&a_log)).unwrap();
        let b_dtb = device.buffer_from_bytes(&f32_bytes(&dt_bias)).unwrap();

        let b_st_ref = device.buffer_from_bytes(&f32_bytes(&init_conv)).unwrap();
        let b_st_got = device.buffer_from_bytes(&f32_bytes(&init_conv)).unwrap();
        let b_co_ref = device.buffer(p_tokens * conv_dim * 4).unwrap();
        let b_co_got = device.buffer(p_tokens * conv_dim * 4).unwrap();
        let b_z_ref = device.buffer(p_tokens * z_cols * 4).unwrap();
        let b_z_got = device.buffer(p_tokens * z_cols * 4).unwrap();
        let b_g_ref = device.buffer(p_tokens * v_heads * 4).unwrap();
        let b_g_got = device.buffer(p_tokens * v_heads * 4).unwrap();
        let b_b_ref = device.buffer(p_tokens * v_heads * 4).unwrap();
        let b_b_got = device.buffer(p_tokens * v_heads * 4).unwrap();

        {
            let enc = device.encode().unwrap();
            assert!(encode_gdn_bf16_strided_prep(
                &enc, p_tokens, conv_dim, z_cols, v_heads, &b_qzba, &b_cw, &b_alog, &b_dtb,
                &b_st_ref, &b_co_ref, &b_z_ref, &b_g_ref, &b_b_ref,
            )
            .unwrap());
            assert!(encode_normalize_qk_warp(
                &enc, &b_co_ref, p_tokens, k_heads, k_hd, conv_dim, key_dim,
            )
            .unwrap());
            assert!(encode_gdn_bf16_strided_prep_norm(
                &enc, p_tokens, conv_dim, z_cols, v_heads, k_heads, &b_qzba, &b_cw, &b_alog,
                &b_dtb, &b_st_got, &b_co_got, &b_z_got, &b_g_got, &b_b_got,
            )
            .unwrap());
            enc.finish().unwrap();
        }
        for (i, (&w, &g)) in b_co_ref
            .read_f32()
            .unwrap()
            .iter()
            .zip(b_co_got.read_f32().unwrap().iter())
            .enumerate()
        {
            assert!(
                (w - g).abs() <= 2e-6,
                "strided_prep_norm mismatch at {i}: got={g}, want={w}"
            );
        }

        // 2. `encode_gdn_bf16_deferred_prep` (tree + chain + negative control).
        let t_rows = 16usize;
        let pend_rows = 3usize;
        let pending_qkv = prng_f32(pend_rows * conv_dim, 0xe201, 0.7);
        let b_pend = device.buffer_from_bytes(&f32_bytes(&pending_qkv)).unwrap();
        // Weaver-style tree taps `[t_rows, 4]` in `[0..2 (state) || 3..3+r (tree)]`.
        let mut tree_taps = Vec::with_capacity(t_rows * 4);
        let parents: [i32; 16] = [-1, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        for r in 0..t_rows {
            let mut chain = [r as i32; 4];
            let mut cur = r as i32;
            for slot in (0..4).rev() {
                if cur >= 0 {
                    chain[slot] = 3 + cur;
                    cur = parents[cur as usize];
                } else {
                    chain[slot] = (2 + cur + 1).clamp(0, 2);
                    cur -= 1;
                }
            }
            tree_taps.extend_from_slice(&chain);
        }
        let tap_bytes: Vec<u8> = tree_taps.iter().flat_map(|x| x.to_le_bytes()).collect();
        let b_taps = device.buffer_from_bytes(&tap_bytes).unwrap();
        let b_tiny = device.buffer(16).unwrap();

        let b_cin_ref = device.buffer(t_rows * conv_dim * 4).unwrap();
        let b_cin_got = device.buffer(t_rows * conv_dim * 4).unwrap();
        let b_cout_ref = device.buffer(t_rows * conv_dim * 4).unwrap();
        let b_cout_got = device.buffer(t_rows * conv_dim * 4).unwrap();
        let b_ga_ref = device.buffer(t_rows * v_heads * 4).unwrap();
        let b_gb_ref = device.buffer(t_rows * v_heads * 4).unwrap();
        let b_st_t_ref = device.buffer_from_bytes(&f32_bytes(&init_conv)).unwrap();
        let b_st_t_got = device.buffer_from_bytes(&f32_bytes(&init_conv)).unwrap();

        {
            let enc_bad = device.encode().unwrap();
            // Unsupported tokens > 16 returns Ok(false); undersized buffer returns Err.
            assert!(!encode_gdn_bf16_deferred_prep(
                &enc_bad,
                pend_rows,
                17,
                conv_dim,
                z_cols,
                v_heads,
                k_heads,
                k_hd,
                &b_qzba,
                &b_pend,
                &b_cw,
                Some(&b_taps),
                &b_alog,
                &b_dtb,
                &b_cin_got,
                &b_cout_got,
                &b_st_t_got,
                &b_z_got,
                &b_g_got,
                &b_b_got,
            )
            .unwrap());
            assert!(encode_gdn_bf16_deferred_prep(
                &enc_bad,
                pend_rows,
                t_rows,
                conv_dim,
                z_cols,
                v_heads,
                k_heads,
                k_hd,
                &b_qzba,
                &b_pend,
                &b_cw,
                Some(&b_taps),
                &b_alog,
                &b_dtb,
                &b_tiny,
                &b_cout_got,
                &b_st_t_got,
                &b_z_got,
                &b_g_got,
                &b_b_got,
            )
            .is_err());
        }

        {
            let enc = device.encode().unwrap();
            encode_split4_bf16_to_f32(
                &enc,
                t_rows,
                [conv_dim, z_cols, v_heads, v_heads],
                &b_qzba,
                [&b_cin_ref, &b_z_ref, &b_gb_ref, &b_ga_ref],
            )
            .unwrap();
            enc.bind(0, &b_ga_ref);
            enc.bind(1, &b_gb_ref);
            enc.bind(2, &b_alog);
            enc.bind(3, &b_dtb);
            enc.bind(4, &b_g_ref);
            enc.bind(5, &b_b_ref);
            enc.set_u32x2(6, [t_rows as u32, v_heads as u32]);
            enc.dispatch("gdn_gates", t_rows * v_heads, 1, 1).unwrap();
            crate::nn::encode_conv1d_silu_tree_deferred(
                &enc,
                pend_rows,
                t_rows,
                conv_dim,
                &b_pend,
                &b_cin_ref,
                &b_cw,
                &b_taps,
                &b_cout_ref,
                &b_st_t_ref,
            )
            .unwrap();
            assert!(encode_normalize_qk_warp(
                &enc,
                &b_cout_ref,
                t_rows,
                k_heads,
                k_hd,
                conv_dim,
                key_dim,
            )
            .unwrap());

            assert!(encode_gdn_bf16_deferred_prep(
                &enc,
                pend_rows,
                t_rows,
                conv_dim,
                z_cols,
                v_heads,
                k_heads,
                k_hd,
                &b_qzba,
                &b_pend,
                &b_cw,
                Some(&b_taps),
                &b_alog,
                &b_dtb,
                &b_cin_got,
                &b_cout_got,
                &b_st_t_got,
                &b_z_got,
                &b_g_got,
                &b_b_got,
            )
            .unwrap());
            enc.finish().unwrap();
        }

        for (lbl, tol, want, got) in [
            (
                "conv_in",
                0.0f32,
                b_cin_ref.read_f32().unwrap(),
                b_cin_got.read_f32().unwrap(),
            ),
            (
                "conv_out",
                2e-6f32,
                b_cout_ref.read_f32().unwrap(),
                b_cout_got.read_f32().unwrap(),
            ),
            (
                "conv_state",
                0.0f32,
                b_st_t_ref.read_f32().unwrap(),
                b_st_t_got.read_f32().unwrap(),
            ),
            (
                "z",
                0.0f32,
                b_z_ref.read_f32().unwrap()[..t_rows * z_cols].to_vec(),
                b_z_got.read_f32().unwrap()[..t_rows * z_cols].to_vec(),
            ),
            (
                "g",
                1e-6f32,
                b_g_ref.read_f32().unwrap()[..t_rows * v_heads].to_vec(),
                b_g_got.read_f32().unwrap()[..t_rows * v_heads].to_vec(),
            ),
            (
                "beta",
                1e-6f32,
                b_b_ref.read_f32().unwrap()[..t_rows * v_heads].to_vec(),
                b_b_got.read_f32().unwrap()[..t_rows * v_heads].to_vec(),
            ),
        ] {
            for (i, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
                assert!(
                    (w - g).abs() <= tol,
                    "gdn_bf16_deferred_prep {lbl} mismatch at {i}: got={g}, want={w}"
                );
            }
        }

        // 3. `gdn_step_tree_wy_deferred_w16` numerical parity vs `gdn_step_tree_deferred_w16`
        //    (including hard `g == 0.0` decay reset + negative control on threadgroup width)
        //    and `_zskip` / `_zstrided` bit-exactness vs dense FP32 `z`.
        let mut g_with_zero = b_g_got.read_f32().unwrap();
        g_with_zero[5 * v_heads + 1] = 0.0;
        let b_g_test = device.buffer_from_bytes(&f32_bytes(&g_with_zero)).unwrap();
        for tree_parents in [
            [-1i32, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7],
            [-1i32, 0, 0, 0, 0, 1, 1, 2, 3, 5, 5, 6, 7, 9, 10, 11],
        ] {
            let p_bytes: Vec<u8> = tree_parents.iter().flat_map(|x| x.to_le_bytes()).collect();
            let b_parent = device.buffer_from_bytes(&p_bytes).unwrap();
            let init_s = prng_f32(v_heads * v_hd * k_hd, 0xe301, 0.3);
            let b_s_w16 = device.buffer_from_bytes(&f32_bytes(&init_s)).unwrap();
            let b_s_wy = device.buffer_from_bytes(&f32_bytes(&init_s)).unwrap();
            let b_out_w16 = device.buffer(t_rows * z_cols * 4).unwrap();
            let b_out_wy = device.buffer(t_rows * z_cols * 4).unwrap();
            let b_pg = device
                .buffer_from_bytes(&f32_bytes(&prng_f32(pend_rows * v_heads, 0xe302, 0.8)))
                .unwrap();
            let b_pb = device
                .buffer_from_bytes(&f32_bytes(&prng_f32(pend_rows * v_heads, 0xe303, 0.5)))
                .unwrap();

            let shape = crate::nn::GdnTreeDeferredShape::new(
                pend_rows, t_rows, v_heads, v_hd, k_hd, k_heads, key_dim,
            )
            .unwrap();
            let (gx, gy, th) = shape.dispatch_groups();

            let enc = device.encode().unwrap();
            for (kname, b_s, b_out, dgx, dgy, dth) in [
                (
                    "gdn_step_tree_deferred_w16",
                    &b_s_w16,
                    &b_out_w16,
                    gx,
                    gy,
                    th,
                ),
                (
                    GDN_STEP_TREE_WY_DEFERRED_W16_KERNEL,
                    &b_s_wy,
                    &b_out_wy,
                    v_heads,
                    v_hd / 32,
                    160,
                ),
            ] {
                enc.bind(0, &b_pend);
                enc.bind(1, &b_pg);
                enc.bind(2, &b_pb);
                enc.bind(3, &b_cout_got);
                enc.bind(4, &b_g_test);
                enc.bind(5, &b_b_got);
                enc.bind(6, &b_parent);
                enc.bind(7, b_s);
                enc.bind(8, b_out);
                enc.set_u32x4(9, shape.config());
                enc.set_u32x4(10, shape.config2());
                enc.dispatch_threadgroups(kname, dgx, dgy, dth).unwrap();
            }
            enc.finish().unwrap();

            for (i, (&w, &g)) in b_out_w16
                .read_f32()
                .unwrap()
                .iter()
                .zip(b_out_wy.read_f32().unwrap().iter())
                .enumerate()
            {
                assert!(
                    (w - g).abs() <= 2e-5,
                    "wy tree output mismatch at {i}: got={g}, want={w}"
                );
            }
            assert_eq!(
                b_s_w16.read_bytes(),
                b_s_wy.read_bytes(),
                "wy tree base state must be bit-identical to w16"
            );
        }

        // 4. `_zskip` + `_zstrided` bit-exact parity + negative control on invalid stride.
        let norm_w = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(v_hd, 0xe401, 1.0)))
            .unwrap();
        let signs_vec = prng_signs(z_cols, 0xe403);
        let in_signs = device
            .buffer_from_bytes(&u32_bytes(&pack_fwht32_signs(&signs_vec).unwrap()))
            .unwrap();
        let sr = w4a8_storage_rows(t_rows);
        let b_codes_ref = device.buffer(sr * z_cols).unwrap();
        let b_codes_got = device.buffer(sr * z_cols).unwrap();
        let b_scales_ref = device.buffer((z_cols / Q4_GROUP) * sr * 8).unwrap();
        let b_scales_got = device.buffer((z_cols / Q4_GROUP) * sr * 8).unwrap();
        let b_delta = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(t_rows * z_cols, 0xe402, 0.9)))
            .unwrap();
        {
            let enc_bad = device.encode().unwrap();
            assert!(encode_gdn_norm_gate_to_i8_g64_zstrided(
                &enc_bad,
                t_rows,
                v_heads,
                v_hd,
                1e-6,
                &b_delta,
                false,
                &b_qzba,
                conv_dim,
                conv_dim,
                &norm_w,
                &b_codes_got,
                &b_scales_got,
            )
            .is_err());
        }
        {
            let enc = device.encode().unwrap();
            encode_gdn_norm_gate_fwht32_in_to_i8_g64_vec4(
                &enc,
                t_rows,
                v_heads,
                v_hd,
                1e-6,
                &b_delta,
                &b_z_got,
                &norm_w,
                &in_signs,
                &b_codes_ref,
                &b_scales_ref,
            )
            .unwrap();
            encode_gdn_norm_gate_fwht32_in_to_i8_g64_vec4_zstrided(
                &enc,
                t_rows,
                v_heads,
                v_hd,
                1e-6,
                &b_delta,
                false,
                &b_qzba,
                conv_dim,
                row_stride,
                &norm_w,
                &in_signs,
                &b_codes_got,
                &b_scales_got,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        assert_eq!(b_codes_ref.read_bytes(), b_codes_got.read_bytes());
        assert_eq!(b_scales_ref.read_bytes(), b_scales_got.read_bytes());

        // 5. BF16 `delta` (`delta_bf16 = true`) bit-exact parity vs BF16-rounded FP32 `delta`.
        let delta_raw = prng_f32(t_rows * z_cols, 0xe404, 0.9);
        let delta_bf16_u16: Vec<u16> = delta_raw.iter().copied().map(f32_to_bf16_bits).collect();
        let delta_bf16_as_f32: Vec<f32> = delta_bf16_u16
            .iter()
            .map(|&u| f32::from_bits(u32::from(u) << 16))
            .collect();
        let b_delta_bf16 = device
            .buffer_from_bytes(&u16_bytes(&delta_bf16_u16))
            .unwrap();
        let b_delta_f32_rounded = device
            .buffer_from_bytes(&f32_bytes(&delta_bf16_as_f32))
            .unwrap();
        {
            let enc = device.encode().unwrap();
            encode_gdn_norm_gate_fwht32_in_to_i8_g64_vec4(
                &enc,
                t_rows,
                v_heads,
                v_hd,
                1e-6,
                &b_delta_f32_rounded,
                &b_z_got,
                &norm_w,
                &in_signs,
                &b_codes_ref,
                &b_scales_ref,
            )
            .unwrap();
            encode_gdn_norm_gate_fwht32_in_to_i8_g64_vec4_zstrided(
                &enc,
                t_rows,
                v_heads,
                v_hd,
                1e-6,
                &b_delta_bf16,
                true,
                &b_qzba,
                conv_dim,
                row_stride,
                &norm_w,
                &in_signs,
                &b_codes_got,
                &b_scales_got,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        assert_eq!(b_codes_ref.read_bytes(), b_codes_got.read_bytes());
        assert_eq!(b_scales_ref.read_bytes(), b_scales_got.read_bytes());
        // Verify DRAM-aware auto-schedule selects M64N128 for <= 192 rows and M128 (`4x` weight reuse) for >= 193 rows.
        assert_eq!(select_auto_schedule(128, 17408, 5120), MxuSchedule::M64N128);
        assert_eq!(select_auto_schedule(472, 17408, 5120), MxuSchedule::M128);
        assert_eq!(select_auto_schedule(515, 17408, 5120), MxuSchedule::M128);
        assert_eq!(select_auto_schedule(931, 17408, 5120), MxuSchedule::M128);
        assert_eq!(select_auto_schedule(1024, 5120, 6144), MxuSchedule::M128);

        // 6. Verify `MxuSchedule::Auto` `M128 + tail` (`1..=16`, `17..=32`, `33..=64`) matches `M128` across both ZP and SB.
        let mut mxu_klist = QUANT_TENSOR_KERNELS.to_vec();
        mxu_klist.push("f32_to_i8_g64");
        let device = Device::open(&mxu_klist).unwrap();
        for zp_mode in [false, true] {
            let out_f = 4096usize;
            let in_f = 64usize;
            let mxu_w = if zp_mode {
                let (p, s, z, _) = build_q4_zp_fixture(out_f, in_f, 64, 0xe501);
                let bp = device.buffer_from_bytes(&u32_bytes(&p)).unwrap();
                let bs = device.buffer_from_bytes(&u16_bytes(&s)).unwrap();
                let bz = device.buffer_from_bytes(&z).unwrap();
                repack_q4_zp_slices_to_mxu(
                    &device,
                    in_f,
                    MxuGroupSize::G64,
                    &[(out_f, &bp, &bs, &bz)],
                )
                .unwrap()
            } else {
                let packed = vec![0x7531_eca8u32; out_f * (in_f / 8)];
                let scales = vec![f32_to_bf16_bits(0.125); out_f * (in_f / 64)];
                let biases = vec![f32_to_bf16_bits(-0.5); out_f * (in_f / 64)];
                let bp = device.buffer_from_bytes(&u32_bytes(&packed)).unwrap();
                let bs = device.buffer_from_bytes(&u16_bytes(&scales)).unwrap();
                let bb = device.buffer_from_bytes(&u16_bytes(&biases)).unwrap();
                repack_q4_slices_to_mxu(&device, in_f, MxuGroupSize::G64, &[(out_f, &bp, &bs, &bb)])
                    .unwrap()
            };
            let out_signs = device
                .buffer_from_bytes(&u32_bytes(
                    &pack_fwht32_signs(&prng_signs(out_f, 0xe502)).unwrap(),
                ))
                .unwrap();
            for tail_r in [263usize, 278, 298] {
                let x = device
                    .buffer_from_bytes(&f32_bytes(&prng_f32(
                        tail_r * in_f,
                        0xe510 + tail_r as u64,
                        1.0,
                    )))
                    .unwrap();
                let xc = device
                    .buffer(crate::nn::w4a8_codes_bytes(tail_r, in_f))
                    .unwrap();
                let xs = device.buffer(w4a8_storage_rows(tail_r) * 8).unwrap();
                let res0 = prng_f32(tail_r * out_f, 0xe520, 0.3);
                let out_ref = device.buffer_from_bytes(&f32_bytes(&res0)).unwrap();
                let out_got = device.buffer_from_bytes(&f32_bytes(&res0)).unwrap();
                let enc = device.encode().unwrap();
                crate::nn::encode_f32_to_i8_g64(&enc, tail_r, in_f, &x, &xc, &xs).unwrap();
                encode_q4_matmul_w4a8_mxu(
                    &enc,
                    tail_r,
                    in_f,
                    &xc,
                    &xs,
                    &mxu_w,
                    &out_ref,
                    out_f,
                    None,
                    MxuEpilogue::Fwht32AddF32 {
                        out_signs: &out_signs,
                    },
                    MxuSchedule::M128,
                )
                .unwrap();
                encode_q4_matmul_w4a8_mxu(
                    &enc,
                    tail_r,
                    in_f,
                    &xc,
                    &xs,
                    &mxu_w,
                    &out_got,
                    out_f,
                    None,
                    MxuEpilogue::Fwht32AddF32 {
                        out_signs: &out_signs,
                    },
                    MxuSchedule::Auto,
                )
                .unwrap();
                enc.finish().unwrap();
                for (i, (&w, &g)) in out_ref
                    .read_f32()
                    .unwrap()
                    .iter()
                    .zip(out_got.read_f32().unwrap().iter())
                    .enumerate()
                {
                    assert!(
                        (w - g).abs() <= 1e-4,
                        "Auto tail split mismatch (zp={zp_mode}, rows={tail_r}, idx={i}): got={g}, want={w}"
                    );
                }
            }
        }
    }
}
