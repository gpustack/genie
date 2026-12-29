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
pub const Q4_GEMV_MXU_HW_G64_KERNEL: &str = "q4_gemv_mxu_hw_g64";
pub const Q4_GEMV_MXU_HW_G64_BF16_KERNEL: &str = "q4_gemv_mxu_hw_g64_bf16";
pub const Q4_GEMV_MXU_HW_G64_ADD_KERNEL: &str = "q4_gemv_mxu_hw_g64_add";

pub const F32_TO_F16_G64_KERNEL: &str = "f32_to_f16_g64";
pub const RMSNORM_TO_F16_G64_KERNEL: &str = "rmsnorm_to_f16_g64";
pub const BF16_ADD_RMSNORM_TO_F16_G64_KERNEL: &str = "bf16_add_rmsnorm_to_f16_g64";
pub const SWIGLU_CONCAT_BF16_TO_F16_G64_KERNEL: &str = "swiglu_concat_bf16_to_f16_g64";
pub const SWIGLU_CONCAT_BF16_GATED_TO_F16_G64_KERNEL: &str = "swiglu_concat_bf16_gated_to_f16_g64";
pub const SWIGLU_BF16_TO_F16_G64_KERNEL: &str = "swiglu_bf16_to_f16_g64";
pub const GDN_NORM_GATE_TO_F16_G64_KERNEL: &str = "gdn_norm_gate_to_f16_g64";
pub const MUL_SIGMOID_TO_F16_G64_KERNEL: &str = "mul_sigmoid_to_f16_g64";

pub const Q4_MATMUL_W4A16_MXU_M16_KERNEL: &str = "q4_matmul_w4a16_mxu_m16";
pub const Q4_MATMUL_W4A16_MXU_M16_BF16_KERNEL: &str = "q4_matmul_w4a16_mxu_m16_bf16";
pub const Q4_MATMUL_W4A16_MXU_M16_ADD_KERNEL: &str = "q4_matmul_w4a16_mxu_m16_add";
pub const Q4_MATMUL_W4A16_MXU_M16_SK8_KERNEL: &str = "q4_matmul_w4a16_mxu_m16_sk8";
pub const Q4_MATMUL_W4A16_MXU_M16_SK8_BF16_KERNEL: &str = "q4_matmul_w4a16_mxu_m16_sk8_bf16";
pub const Q4_MATMUL_W4A16_MXU_M16_SK8_ADD_KERNEL: &str = "q4_matmul_w4a16_mxu_m16_sk8_add";
pub const Q4_MATMUL_W4A16_MXU_M16_SK8_PART_KERNEL: &str = "q4_matmul_w4a16_mxu_m16_sk8_part";
pub const Q4_MATMUL_W4A16_MXU_M32_KERNEL: &str = "q4_matmul_w4a16_mxu_m32";
pub const Q4_MATMUL_W4A16_MXU_M32_BF16_KERNEL: &str = "q4_matmul_w4a16_mxu_m32_bf16";
pub const Q4_MATMUL_W4A16_MXU_M32_ADD_KERNEL: &str = "q4_matmul_w4a16_mxu_m32_add";
pub const Q4_MATMUL_W4A16_MXU_M128_KERNEL: &str = "q4_matmul_w4a16_mxu_m128";
pub const Q4_MATMUL_W4A16_MXU_M128_BF16_KERNEL: &str = "q4_matmul_w4a16_mxu_m128_bf16";
pub const Q4_MATMUL_W4A16_MXU_M128_ADD_KERNEL: &str = "q4_matmul_w4a16_mxu_m128_add";
pub const Q4_MATMUL_W4A16_MXU_GATE_UP_SWIGLU_F16_M16_SK4_KERNEL: &str =
    "q4_matmul_w4a16_mxu_gate_up_swiglu_f16_m16_sk4";
pub const HC_UP_GATED_MIX_W4A16_MXU_M16_KERNEL: &str = "hc_up_gated_mix_w4a16_mxu_m16";
pub const HC_UP_GATED_MIX_W4A16_MXU_M16_R8_KERNEL: &str = "hc_up_gated_mix_w4a16_mxu_m16_r8";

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

pub const Q4_MATMUL_W4A8_MXU_GATE_UP_SWIGLU_I8_M16_SK4_KERNEL: &str =
    "q4_matmul_w4a8_mxu_gate_up_swiglu_i8_m16_sk4";

/// `flags` bit enabling golden-ratio staggered K-group starts across `n_block`s
/// in `mxu_q4g64_sg_16x32_splitk` (`M16Sk4`, `M16Sk8`, `M32Sk2`, `M32N64`) and
/// `q4_matmul_w4a8_mxu_gate_up_swiglu_i8_m16_sk4` so concurrent cores reuse L2/SLC
/// activations instead of colliding on `g_start`.
pub const MXU_FLAG_SPREAD_K: u32 = 1 << 3;

pub const ATTENTION_PREFILL_QUANT_K_PAGED_BF16_KERNEL: &str =
    "attention_prefill_quant_k_paged_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_HD128_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_hd128_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_HD128_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_hd128_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_HD256_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_hd256_bf16";
/// `Bf16` KV `HD = 256` unsplit causal prefill that always streams the pre-quantized
/// `INT8` `K` workspace (no inline quantization path, register-resident `out_acc`).
pub const ATTENTION_PREFILL_TENSOR_PAGED_PREQUANT_HD256_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_prequant_hd256_bf16";
/// `Bf16` KV `HD = 256` Split-KV causal prefill over the pre-quantized `INT8` `K`
/// workspace (`qk_i8`) with direct-DMA `bfloat` `V`.
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_PREQUANT_HD256_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_split_prequant_hd256_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_HD256_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_hd256_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_split_bq16_hd128_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_split_hd128_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_split_hd256_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ32_HD256_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_split_bq32_hd256_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ48_HD256_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_split_bq48_hd256_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD128_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_split_tree_hd128_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD256_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_split_tree_hd256_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ32_HD256_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_split_tree_bq32_hd256_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ48_HD256_INT8_KERNEL: &str =
    "attention_prefill_tensor_paged_split_tree_bq48_hd256_int8";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_split_bq16_hd128_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_split_hd128_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_split_hd256_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ32_HD256_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_split_bq32_hd256_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ48_HD256_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_split_bq48_hd256_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD128_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_split_tree_hd128_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD256_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_split_tree_hd256_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ32_HD256_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_split_tree_bq32_hd256_bf16";
pub const ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ48_HD256_BF16_KERNEL: &str =
    "attention_prefill_tensor_paged_split_tree_bq48_hd256_bf16";
pub const ATTENTION_TENSOR_SPLIT_COMBINE_KERNEL: &str = "attention_tensor_split_combine";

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
pub const PACK_GPU_TREE_VERIFY_INPUTS_KERNEL: &str = "pack_gpu_tree_verify_inputs";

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
    Q4_MATMUL_W4A8_MXU_GATE_UP_SWIGLU_I8_M16_SK4_KERNEL,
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
    Q4_GEMV_MXU_HW_G64_KERNEL,
    Q4_GEMV_MXU_HW_G64_BF16_KERNEL,
    Q4_GEMV_MXU_HW_G64_ADD_KERNEL,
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
    ATTENTION_PREFILL_TENSOR_PAGED_PREQUANT_HD256_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_PREQUANT_HD256_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_HD256_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ32_HD256_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ48_HD256_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD128_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD256_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ32_HD256_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ48_HD256_INT8_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ32_HD256_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ48_HD256_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD128_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD256_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ32_HD256_BF16_KERNEL,
    ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ48_HD256_BF16_KERNEL,
    ATTENTION_TENSOR_SPLIT_COMBINE_KERNEL,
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
    PACK_GPU_TREE_VERIFY_INPUTS_KERNEL,
    MUL_SIGMOID_FWHT32_IN_TO_I8_G64_VEC4_KERNEL,
    F32_TO_F16_G64_KERNEL,
    RMSNORM_TO_F16_G64_KERNEL,
    BF16_ADD_RMSNORM_TO_F16_G64_KERNEL,
    SWIGLU_CONCAT_BF16_TO_F16_G64_KERNEL,
    SWIGLU_CONCAT_BF16_GATED_TO_F16_G64_KERNEL,
    SWIGLU_BF16_TO_F16_G64_KERNEL,
    GDN_NORM_GATE_TO_F16_G64_KERNEL,
    MUL_SIGMOID_TO_F16_G64_KERNEL,
    Q4_MATMUL_W4A16_MXU_M16_KERNEL,
    Q4_MATMUL_W4A16_MXU_M16_BF16_KERNEL,
    Q4_MATMUL_W4A16_MXU_M16_ADD_KERNEL,
    Q4_MATMUL_W4A16_MXU_M16_SK8_KERNEL,
    Q4_MATMUL_W4A16_MXU_M16_SK8_BF16_KERNEL,
    Q4_MATMUL_W4A16_MXU_M16_SK8_ADD_KERNEL,
    Q4_MATMUL_W4A16_MXU_M16_SK8_PART_KERNEL,
    Q4_MATMUL_W4A16_MXU_M32_KERNEL,
    Q4_MATMUL_W4A16_MXU_M32_BF16_KERNEL,
    Q4_MATMUL_W4A16_MXU_M32_ADD_KERNEL,
    Q4_MATMUL_W4A16_MXU_M128_KERNEL,
    Q4_MATMUL_W4A16_MXU_M128_BF16_KERNEL,
    Q4_MATMUL_W4A16_MXU_M128_ADD_KERNEL,
    Q4_MATMUL_W4A16_MXU_GATE_UP_SWIGLU_F16_M16_SK4_KERNEL,
    HC_UP_GATED_MIX_W4A16_MXU_M16_KERNEL,
    HC_UP_GATED_MIX_W4A16_MXU_M16_R8_KERNEL,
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

/// Like [`encode_gdn_norm_gate_to_i8_g64_zstrided`], applying `sigmoid(z)` output gating
/// (`1 / (1 + exp(-z))`) instead of `SiLU(z)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_sigmoid_to_i8_g64_zstrided(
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
        || z_col_offset >= 0x4000_0000
        || !z_col_offset.is_multiple_of(4)
        || !z_row_stride.is_multiple_of(4)
    {
        return Err(GpuError::Encode(format!(
            "gdn_norm_sigmoid_to_i8_g64_zstrided invalid geometry (heads={num_heads}, head_dim={head_dim}, z_off={z_col_offset}, z_stride={z_row_stride})"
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
            "gdn_norm_sigmoid_to_i8_g64_zstrided buffer too small".into(),
        ));
    }
    let z_off_flag = (z_col_offset as u32) | 0x4000_0000 | if delta_bf16 { 0x8000_0000 } else { 0 };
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

const MXU_GEMV_HW_G64_TABLE: [&str; 3] = [
    Q4_GEMV_MXU_HW_G64_KERNEL,
    Q4_GEMV_MXU_HW_G64_BF16_KERNEL,
    Q4_GEMV_MXU_HW_G64_ADD_KERNEL,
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
///
/// Automatically enables golden-ratio Spread K-walk (`MXU_FLAG_SPREAD_K`) on wide/deep
/// small-`M` verify projections (`rows <= 32 && (out_features >= 12288 || in_features >= 12288)`)
/// for `Q4G64`, where concurrent cores contend on L2/SLC activations.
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
    let spread_k = rows <= 32 && (weight.out_features >= 12288 || in_features >= 12288);
    encode_q4_matmul_w4a8_mxu_opts(
        encoder,
        rows,
        in_features,
        x_codes,
        x_scales,
        weight,
        out,
        out_stride,
        out_bias_bf16,
        epilogue,
        schedule,
        spread_k,
    )
}

/// Dispatch MXU-repacked `Q4G64` or `Q4G32` W4A8 matmul with explicit `spread_k` control.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_w4a8_mxu_opts(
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
    spread_k: bool,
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
    if spread_k && weight.group_size == MxuGroupSize::G64 {
        flags |= MXU_FLAG_SPREAD_K;
    }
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

/// Dispatch fused 1-pass `Q4G64` MXU W4A8 `gate + up + SwiGLU -> i8_g64` directly into
/// `(out_codes, out_scales)` for verify-width batches (`rows <= 16`).
///
/// Expects `gate_up_weight` to hold concatenated `[gate (intermediate), up (intermediate)]`
/// MXU-repacked `Q4G64` scale-bias weights (`!zero_point`) and `intermediate % 64 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_w4a8_mxu_gate_up_swiglu_i8(
    encoder: &Encoder<'_>,
    rows: usize,
    intermediate: usize,
    in_features: usize,
    x_codes: &Buffer,
    x_scales: &Buffer,
    gate_up_weight: &MxuQ4Weight,
    out_codes: &Buffer,
    out_scales: &Buffer,
    spread_k: bool,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if gate_up_weight.group_size != MxuGroupSize::G64 || gate_up_weight.zero_point {
        return Err(GpuError::Encode(
            "encode_q4_matmul_w4a8_mxu_gate_up_swiglu_i8 requires Q4G64 scale-bias weights".into(),
        ));
    }
    if rows > 16
        || intermediate == 0
        || !intermediate.is_multiple_of(Q4_GROUP)
        || gate_up_weight.out_features != intermediate * 2
        || in_features == 0
        || in_features > gate_up_weight.in_features
        || !in_features.is_multiple_of(Q4_GROUP)
    {
        return Err(GpuError::Encode(format!(
            "encode_q4_matmul_w4a8_mxu_gate_up_swiglu_i8 invalid dims: rows={rows}, intermediate={intermediate}, in={in_features}, weight_out={}, weight_in={}",
            gate_up_weight.out_features, gate_up_weight.in_features
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    let need_in_codes = storage_rows * in_features;
    let need_in_scales = (in_features / Q4_GROUP) * storage_rows * 8;
    let need_out_codes = super::w4a8_codes_bytes(rows, intermediate);
    let need_out_scales = super::w4a8_scales_bytes(rows, intermediate);
    if x_codes.len() < need_in_codes
        || x_scales.len() < need_in_scales
        || out_codes.len() < need_out_codes
        || out_scales.len() < need_out_scales
    {
        return Err(GpuError::Encode(format!(
            "encode_q4_matmul_w4a8_mxu_gate_up_swiglu_i8 buffer too small (in_codes {}/{need_in_codes}, in_scales {}/{need_in_scales}, out_codes {}/{need_out_codes}, out_scales {}/{need_out_scales})",
            x_codes.len(),
            x_scales.len(),
            out_codes.len(),
            out_scales.len()
        )));
    }
    let k_groups_total = gate_up_weight.in_features / Q4_GROUP;
    let flags = if spread_k { MXU_FLAG_SPREAD_K } else { 0u32 };
    encoder.bind(0, x_codes);
    encoder.bind(1, x_scales);
    encoder.bind(2, &gate_up_weight.packed);
    encoder.bind(3, &gate_up_weight.meta);
    encoder.bind(4, out_codes);
    encoder.bind(5, out_scales);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            intermediate as u32,
            in_features as u32,
            storage_rows as u32,
        ],
    );
    encoder.set_u32x4(7, [k_groups_total as u32, flags, 0, 0]);
    encoder.dispatch_threadgroups(
        Q4_MATMUL_W4A8_MXU_GATE_UP_SWIGLU_I8_M16_SK4_KERNEL,
        intermediate / Q4_GROUP,
        rows.div_ceil(16),
        128,
    )
}

/// Encode `FP32 -> FP16 + per-64-group exact FP32 sum` for W4A16 MXU verify.
pub fn encode_f32_to_f16_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    x: &Buffer,
    x_half: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "f32_to_f16_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if x.len() < rows * cols * 4
        || x_half.len() < rows * cols * 2
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode("f32_to_f16_g64 buffer too small".into()));
    }
    encoder.bind(0, x);
    encoder.bind(1, x_half);
    encoder.bind(2, scales);
    encoder.set_u32x3(3, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        F32_TO_F16_G64_KERNEL,
        (cols / Q4_GROUP).div_ceil(8),
        rows.div_ceil(4),
        128,
    )
}

/// Encode fused `RMSNorm(x, weight, eps) -> (x_half, scales)` (plus optional FP32 `normed_out`).
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_to_f16_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    eps: f32,
    x: &Buffer,
    weight: &Buffer,
    x_half: &Buffer,
    scales: &Buffer,
    normed_out: Option<&Buffer>,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "rmsnorm_to_f16_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if x.len() < rows * cols * 4
        || weight.len() < cols * 4
        || x_half.len() < rows * cols * 2
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "rmsnorm_to_f16_g64 buffer too small".into(),
        ));
    }
    let (flags, normed_buf) = match normed_out {
        Some(buf) => {
            if buf.len() < rows * cols * 4 {
                return Err(GpuError::Encode(
                    "rmsnorm_to_f16_g64 normed_out buffer too small".into(),
                ));
            }
            (1u32, buf)
        }
        None => (0u32, x),
    };
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, x_half);
    encoder.bind(3, scales);
    encoder.bind(4, normed_buf);
    encoder.set_u32x4(5, [rows as u32, cols as u32, storage_rows as u32, flags]);
    encoder.set_f32(6, eps);
    encoder.dispatch_threadgroups(RMSNORM_TO_F16_G64_KERNEL, 1, rows, 256)
}

/// Encode fused `x += float(projected_bf16); RMSNorm(x, weight, eps) -> (x_half, scales)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_add_rmsnorm_to_f16_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    eps: f32,
    x: &Buffer,
    projected_bf16: &Buffer,
    weight: &Buffer,
    x_half: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "bf16_add_rmsnorm_to_f16_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if x.len() < rows * cols * 4
        || projected_bf16.len() < rows * cols * 2
        || weight.len() < cols * 4
        || x_half.len() < rows * cols * 2
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "bf16_add_rmsnorm_to_f16_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, x);
    encoder.bind(1, projected_bf16);
    encoder.bind(2, weight);
    encoder.bind(3, x_half);
    encoder.bind(4, scales);
    encoder.set_u32x3(5, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.set_f32(6, eps);
    encoder.dispatch_threadgroups(BF16_ADD_RMSNORM_TO_F16_G64_KERNEL, 1, rows, 256)
}

/// Encode fused concatenated BF16 `[gate | up]` SwiGLU -> `(x_half, scales)`.
pub fn encode_swiglu_concat_bf16_to_f16_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate_up_bf16: &Buffer,
    x_half: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "swiglu_concat_bf16_to_f16_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if gate_up_bf16.len() < rows * cols * 4
        || x_half.len() < rows * cols * 2
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "swiglu_concat_bf16_to_f16_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, gate_up_bf16);
    encoder.bind(1, x_half);
    encoder.bind(2, scales);
    encoder.set_u32x3(3, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        SWIGLU_CONCAT_BF16_TO_F16_G64_KERNEL,
        (cols / Q4_GROUP).div_ceil(8),
        rows.div_ceil(4),
        128,
    )
}

/// Encode fused concatenated BF16 `[gate | up]` SwiGLU * per-row `sigmoid(row_gate_logits[row])`
/// -> `(x_half, scales)`.
pub fn encode_swiglu_concat_bf16_gated_to_f16_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate_up_bf16: &Buffer,
    row_gate_logits: &Buffer,
    x_half: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "swiglu_concat_bf16_gated_to_f16_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if gate_up_bf16.len() < rows * cols * 4
        || row_gate_logits.len() < rows * 4
        || x_half.len() < rows * cols * 2
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "swiglu_concat_bf16_gated_to_f16_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, gate_up_bf16);
    encoder.bind(1, x_half);
    encoder.bind(2, scales);
    encoder.bind(3, row_gate_logits);
    encoder.set_u32x3(4, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        SWIGLU_CONCAT_BF16_GATED_TO_F16_G64_KERNEL,
        (cols / Q4_GROUP).div_ceil(8),
        rows.div_ceil(4),
        128,
    )
}

/// Encode fused separate BF16 `gate` + `up` SwiGLU -> `(x_half, scales)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_swiglu_bf16_to_f16_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    gate_bf16: &Buffer,
    up_bf16: &Buffer,
    x_half: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "swiglu_bf16_to_f16_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if gate_bf16.len() < rows * cols * 2
        || up_bf16.len() < rows * cols * 2
        || x_half.len() < rows * cols * 2
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "swiglu_bf16_to_f16_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, gate_bf16);
    encoder.bind(1, up_bf16);
    encoder.bind(2, x_half);
    encoder.bind(3, scales);
    encoder.set_u32x3(4, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        SWIGLU_BF16_TO_F16_G64_KERNEL,
        (cols / Q4_GROUP).div_ceil(8),
        rows.div_ceil(4),
        128,
    )
}

/// Encode fused GDN per-head gated RMSNorm -> `(x_half, scales)` (`head_dim = 128`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_gate_to_f16_g64_zstrided(
    encoder: &Encoder<'_>,
    rows: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
    delta_out: &Buffer,
    delta_is_bf16: bool,
    z: &Buffer,
    z_bf16_cfg: Option<(usize, usize)>,
    norm_weight: &Buffer,
    x_half: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if heads == 0 || head_dim != 128 {
        return Err(GpuError::Encode(format!(
            "gdn_norm_gate_to_f16_g64 requires head_dim=128 and heads>0 (got heads={heads}, head_dim={head_dim})"
        )));
    }
    let cols = heads * head_dim;
    let storage_rows = w4a8_storage_rows(rows);
    let delta_bytes = if delta_is_bf16 {
        rows * cols * 2
    } else {
        rows * cols * 4
    };
    let (z_word0, z_word1, need_z_bytes) = match z_bf16_cfg {
        Some((col_off, row_stride)) => {
            if row_stride < col_off + cols {
                return Err(GpuError::Encode(
                    "gdn_norm_gate_to_f16_g64 invalid z strided bounds".into(),
                ));
            }
            (
                (col_off as u32) | if delta_is_bf16 { 0x8000_0000 } else { 0 },
                row_stride as u32,
                rows * row_stride * 2,
            )
        }
        None => (
            if delta_is_bf16 { 0x8000_0000 } else { 0 },
            0u32,
            rows * cols * 4,
        ),
    };
    if delta_out.len() < delta_bytes
        || z.len() < need_z_bytes
        || norm_weight.len() < head_dim * 4
        || x_half.len() < rows * cols * 2
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "gdn_norm_gate_to_f16_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, delta_out);
    encoder.bind(1, z);
    encoder.bind(2, norm_weight);
    encoder.bind(3, x_half);
    encoder.bind(4, scales);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            heads as u32,
            head_dim as u32,
            storage_rows as u32,
        ],
    );
    encoder.set_f32(6, eps);
    encoder.set_u32x2(7, [z_word0, z_word1]);
    encoder.dispatch_threadgroups(
        GDN_NORM_GATE_TO_F16_G64_KERNEL,
        heads.div_ceil(4),
        rows,
        128,
    )
}

/// Like [`encode_gdn_norm_gate_to_f16_g64_zstrided`], applying `sigmoid(z)` output gating
/// (`1 / (1 + exp(-z))`) instead of `SiLU(z)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_sigmoid_to_f16_g64_zstrided(
    encoder: &Encoder<'_>,
    rows: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
    delta_out: &Buffer,
    delta_is_bf16: bool,
    z: &Buffer,
    z_bf16_cfg: Option<(usize, usize)>,
    norm_weight: &Buffer,
    x_half: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if heads == 0 || head_dim != 128 {
        return Err(GpuError::Encode(format!(
            "gdn_norm_sigmoid_to_f16_g64 requires head_dim=128 and heads>0 (got heads={heads}, head_dim={head_dim})"
        )));
    }
    let cols = heads * head_dim;
    let storage_rows = w4a8_storage_rows(rows);
    let delta_bytes = if delta_is_bf16 {
        rows * cols * 2
    } else {
        rows * cols * 4
    };
    let base_flags = 0x4000_0000u32 | if delta_is_bf16 { 0x8000_0000 } else { 0 };
    let (z_word0, z_word1, need_z_bytes) = match z_bf16_cfg {
        Some((col_off, row_stride)) => {
            if col_off >= 0x4000_0000 || row_stride < col_off + cols {
                return Err(GpuError::Encode(
                    "gdn_norm_sigmoid_to_f16_g64 invalid z strided bounds".into(),
                ));
            }
            (
                (col_off as u32) | base_flags,
                row_stride as u32,
                rows * row_stride * 2,
            )
        }
        None => (base_flags, 0u32, rows * cols * 4),
    };
    if delta_out.len() < delta_bytes
        || z.len() < need_z_bytes
        || norm_weight.len() < head_dim * 4
        || x_half.len() < rows * cols * 2
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "gdn_norm_sigmoid_to_f16_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, delta_out);
    encoder.bind(1, z);
    encoder.bind(2, norm_weight);
    encoder.bind(3, x_half);
    encoder.bind(4, scales);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            heads as u32,
            head_dim as u32,
            storage_rows as u32,
        ],
    );
    encoder.set_f32(6, eps);
    encoder.set_u32x2(7, [z_word0, z_word1]);
    encoder.dispatch_threadgroups(
        GDN_NORM_GATE_TO_F16_G64_KERNEL,
        heads.div_ceil(4),
        rows,
        128,
    )
}

/// Encode fused `plain * sigmoid(gate)` -> `(x_half, scales)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_mul_sigmoid_to_f16_g64(
    encoder: &Encoder<'_>,
    rows: usize,
    cols: usize,
    plain: &Buffer,
    gate: &Buffer,
    x_half: &Buffer,
    scales: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if cols == 0 || !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "mul_sigmoid_to_f16_g64 cols ({cols}) must be a non-zero multiple of {Q4_GROUP}"
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    if plain.len() < rows * cols * 4
        || gate.len() < rows * cols * 4
        || x_half.len() < rows * cols * 2
        || scales.len() < (cols / Q4_GROUP) * storage_rows * 8
    {
        return Err(GpuError::Encode(
            "mul_sigmoid_to_f16_g64 buffer too small".into(),
        ));
    }
    encoder.bind(0, plain);
    encoder.bind(1, gate);
    encoder.bind(2, x_half);
    encoder.bind(3, scales);
    encoder.set_u32x3(4, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(
        MUL_SIGMOID_TO_F16_G64_KERNEL,
        (cols / Q4_GROUP).div_ceil(8),
        rows.div_ceil(4),
        128,
    )
}

/// Dispatch exact-FP16 (`W4A16`) MXU-repacked `Q4G64` small-batch verify matmul (`rows <= 32`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_w4a16_mxu(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x_half: &Buffer,
    x_scales: &Buffer,
    weight: &MxuQ4Weight,
    out: &Buffer,
    out_stride: usize,
    out_bias_bf16: Option<&Buffer>,
    epilogue: MxuEpilogue<'_>,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if weight.group_size != MxuGroupSize::G64 || weight.zero_point {
        return Err(GpuError::Encode(
            "encode_q4_matmul_w4a16_mxu requires Q4G64 scale-bias MXU weights".into(),
        ));
    }
    if epilogue.out_signs().is_some() {
        return Err(GpuError::Encode(
            "encode_q4_matmul_w4a16_mxu does not support fwht32 epilogues".into(),
        ));
    }
    let out_features = weight.out_features;
    let out_stride = if out_stride == 0 {
        out_features
    } else {
        out_stride
    };
    if in_features == 0
        || in_features > weight.in_features
        || !in_features.is_multiple_of(Q4_GROUP)
        || out_stride < out_features
    {
        return Err(GpuError::Encode(format!(
            "encode_q4_matmul_w4a16_mxu invalid dims: rows={rows}, out={out_features}, out_stride={out_stride}, in={in_features}, weight_in={}",
            weight.in_features
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    let need_half = rows * in_features * 2;
    let need_scales = (in_features / Q4_GROUP) * storage_rows * 8;
    let elem_bytes = if epilogue.is_bf16_out() {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let need_out = ((rows - 1) * out_stride + out_features) * elem_bytes;
    if x_half.len() < need_half || x_scales.len() < need_scales || out.len() < need_out {
        return Err(GpuError::Encode(format!(
            "encode_q4_matmul_w4a16_mxu buffer too small (half {}/{need_half}, scales {}/{need_scales}, out {}/{need_out})",
            x_half.len(),
            x_scales.len(),
            out.len()
        )));
    }
    let spread_k = rows <= 32 && (out_features >= 12288 || in_features >= 12288);
    let mut flags = if spread_k { MXU_FLAG_SPREAD_K } else { 0u32 };
    let bias_buf = if let Some(b) = out_bias_bf16 {
        if b.len() < out_features * 2 {
            return Err(GpuError::Encode(
                "encode_q4_matmul_w4a16_mxu bias buffer too small".into(),
            ));
        }
        flags |= 1u32;
        b
    } else {
        out
    };
    let use_m16 = rows <= 16 || (rows <= 32 && out_features.div_ceil(32) <= 64);
    let use_sk8 = use_m16
        && (in_features >= 8192
            || out_features.saturating_mul(in_features) >= 5120usize * 12288usize);
    let col_tiles = out_features.div_ceil(32);
    let row_tiles_m128 = rows.div_ceil(128);
    let use_m128 = rows > 64 && col_tiles * row_tiles_m128 >= 64;
    let (kernel, gx, gy, threads) = if use_m128 {
        let k = match epilogue {
            MxuEpilogue::F32 => Q4_MATMUL_W4A16_MXU_M128_KERNEL,
            MxuEpilogue::Bf16 => Q4_MATMUL_W4A16_MXU_M128_BF16_KERNEL,
            MxuEpilogue::AddF32 => Q4_MATMUL_W4A16_MXU_M128_ADD_KERNEL,
            _ => unreachable!("checked above"),
        };
        let total_tiles = col_tiles * row_tiles_m128;
        if total_tiles >= 16 {
            flags |= 16u32 << 8;
            (k, 16, total_tiles.div_ceil(16), 128)
        } else {
            (k, col_tiles, row_tiles_m128, 128)
        }
    } else if use_sk8 {
        let k = match epilogue {
            MxuEpilogue::F32 => Q4_MATMUL_W4A16_MXU_M16_SK8_KERNEL,
            MxuEpilogue::Bf16 => Q4_MATMUL_W4A16_MXU_M16_SK8_BF16_KERNEL,
            MxuEpilogue::AddF32 => Q4_MATMUL_W4A16_MXU_M16_SK8_ADD_KERNEL,
            _ => unreachable!("checked above"),
        };
        (k, out_features.div_ceil(32), rows.div_ceil(16), 256)
    } else if use_m16 {
        let k = match epilogue {
            MxuEpilogue::F32 => Q4_MATMUL_W4A16_MXU_M16_KERNEL,
            MxuEpilogue::Bf16 => Q4_MATMUL_W4A16_MXU_M16_BF16_KERNEL,
            MxuEpilogue::AddF32 => Q4_MATMUL_W4A16_MXU_M16_ADD_KERNEL,
            _ => unreachable!("checked above"),
        };
        (k, out_features.div_ceil(32), rows.div_ceil(16), 128)
    } else {
        let k = match epilogue {
            MxuEpilogue::F32 => Q4_MATMUL_W4A16_MXU_M32_KERNEL,
            MxuEpilogue::Bf16 => Q4_MATMUL_W4A16_MXU_M32_BF16_KERNEL,
            MxuEpilogue::AddF32 => Q4_MATMUL_W4A16_MXU_M32_ADD_KERNEL,
            _ => unreachable!("checked above"),
        };
        (k, out_features.div_ceil(32), rows.div_ceil(32), 128)
    };
    let k_groups_total = weight.in_features / Q4_GROUP;
    encoder.bind(0, x_half);
    encoder.bind(1, x_scales);
    encoder.bind(2, &weight.packed);
    encoder.bind(3, &weight.meta);
    encoder.bind(4, out);
    encoder.bind(5, out);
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
    encoder.set_u32x4(8, [out_stride as u32, k_groups_total as u32, flags, 0]);
    encoder.dispatch_threadgroups(kernel, gx, gy, threads)
}

/// Dispatch cross-threadgroup 8-way Split-K (`grid = (ceil_div(out_features, 32), 8, 1)`, `TG = 128`)
/// exact-FP16 (`W4A16`) `Q4G64` partial matmul (`rows in 1..=16`) writing `[8, rows, out_stride]`
/// FP32 partials into `part_out` for narrow multi-row projections (`out_features.div_ceil(32) <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_w4a16_mxu_m16_sk8_part(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x_half: &Buffer,
    x_scales: &Buffer,
    weight: &MxuQ4Weight,
    part_out: &Buffer,
    out_stride: usize,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if rows > 16 || weight.group_size != MxuGroupSize::G64 || weight.zero_point {
        return Err(GpuError::Encode(
            "encode_q4_matmul_w4a16_mxu_m16_sk8_part requires rows <= 16 and Q4G64 scale-bias MXU weights"
                .into(),
        ));
    }
    let out_features = weight.out_features;
    let out_stride = if out_stride == 0 {
        out_features
    } else {
        out_stride
    };
    if in_features == 0
        || in_features > weight.in_features
        || !in_features.is_multiple_of(Q4_GROUP)
        || out_stride < out_features
    {
        return Err(GpuError::Encode(format!(
            "encode_q4_matmul_w4a16_mxu_m16_sk8_part invalid dims: rows={rows}, out={out_features}, out_stride={out_stride}, in={in_features}, weight_in={}",
            weight.in_features
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    let need_half = rows * in_features * 2;
    let need_scales = (in_features / Q4_GROUP) * storage_rows * 8;
    let need_part =
        (7 * rows * out_stride + (rows - 1) * out_stride + out_features) * size_of::<f32>();
    if x_half.len() < need_half || x_scales.len() < need_scales || part_out.len() < need_part {
        return Err(GpuError::Encode(format!(
            "encode_q4_matmul_w4a16_mxu_m16_sk8_part buffer too small (half {}/{need_half}, scales {}/{need_scales}, part {}/{need_part})",
            x_half.len(),
            x_scales.len(),
            part_out.len()
        )));
    }
    let k_groups_total = weight.in_features / Q4_GROUP;
    encoder.bind(0, x_half);
    encoder.bind(1, x_scales);
    encoder.bind(2, &weight.packed);
    encoder.bind(3, &weight.meta);
    encoder.bind(4, part_out);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            storage_rows as u32,
        ],
    );
    encoder.set_u32x4(6, [out_stride as u32, k_groups_total as u32, 0, 0]);
    encoder.dispatch_threadgroups(
        Q4_MATMUL_W4A16_MXU_M16_SK8_PART_KERNEL,
        out_features.div_ceil(32),
        8,
        128,
    )
}

/// Dispatch fused multi-row (`BM = 16`, `num_streams == 4`, `hidden_size % 64 == 0`)
/// exact-FP16 (`W4A16`) `Q4G64` `hc_up` projection + 4-stream sigmoid-gated mix
/// (`mixed_out` FP32 + optional `(mixed_half, mixed_scales)` FP16+sum64).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_gated_mix_w4a16_mxu_m16(
    encoder: &Encoder<'_>,
    rows: usize,
    hidden_size: usize,
    lowrank: usize,
    num_streams: usize,
    down_half: &Buffer,
    down_scales: &Buffer,
    up_weight: &MxuQ4Weight,
    normed: &Buffer,
    mixed_out: &Buffer,
    mixed_f16_out: Option<(&Buffer, &Buffer)>,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if num_streams != 4
        || hidden_size == 0
        || !hidden_size.is_multiple_of(Q4_GROUP)
        || lowrank == 0
        || !lowrank.is_multiple_of(Q4_GROUP)
        || lowrank > up_weight.in_features
        || up_weight.out_features != num_streams * hidden_size
        || up_weight.group_size != MxuGroupSize::G64
        || up_weight.zero_point
    {
        return Err(GpuError::Encode(format!(
            "encode_hc_up_gated_mix_w4a16_mxu_m16 invalid dims: rows={rows}, hidden={hidden_size}, lowrank={lowrank}, streams={num_streams}, weight=({}, {})",
            up_weight.out_features, up_weight.in_features
        )));
    }
    let down_storage_rows = w4a8_storage_rows(rows);
    let need_down_half = rows * lowrank * 2;
    let need_down_scales = (lowrank / Q4_GROUP) * down_storage_rows * 8;
    let need_normed = rows * num_streams * hidden_size * size_of::<f32>();
    let need_mixed = rows * hidden_size * size_of::<f32>();
    if down_half.len() < need_down_half
        || down_scales.len() < need_down_scales
        || normed.len() < need_normed
        || mixed_out.len() < need_mixed
    {
        return Err(GpuError::Encode(
            "encode_hc_up_gated_mix_w4a16_mxu_m16 buffer too small".into(),
        ));
    }
    let (mh_buf, ms_buf, mixed_storage_rows, flags) = if let Some((mh, ms)) = mixed_f16_out {
        let m_sr = w4a8_storage_rows(rows);
        let need_mh = rows * hidden_size * 2;
        let need_ms = (hidden_size / Q4_GROUP) * m_sr * 8;
        if mh.len() < need_mh || ms.len() < need_ms {
            return Err(GpuError::Encode(
                "encode_hc_up_gated_mix_w4a16_mxu_m16 mixed_f16_out buffer too small".into(),
            ));
        }
        (mh, ms, m_sr, 2u32)
    } else {
        (down_half, down_scales, 0usize, 0u32)
    };
    let k_groups_total = up_weight.in_features / Q4_GROUP;
    let inv_num_streams = (1.0f32 / (num_streams as f32)).to_bits();
    encoder.bind(0, down_half);
    encoder.bind(1, down_scales);
    encoder.bind(2, &up_weight.packed);
    encoder.bind(3, &up_weight.meta);
    encoder.bind(4, normed);
    encoder.bind(5, mixed_out);
    encoder.bind(6, mh_buf);
    encoder.bind(7, ms_buf);
    encoder.set_u32x4(
        8,
        [
            rows as u32,
            hidden_size as u32,
            lowrank as u32,
            down_storage_rows as u32,
        ],
    );
    encoder.set_u32x4(
        9,
        [
            k_groups_total as u32,
            mixed_storage_rows as u32,
            flags,
            inv_num_streams,
        ],
    );
    let kernel = if rows <= 8
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_UP_GATED_MIX_W4A16_MXU_M16_R8_KERNEL)
            .is_some()
    {
        HC_UP_GATED_MIX_W4A16_MXU_M16_R8_KERNEL
    } else {
        HC_UP_GATED_MIX_W4A16_MXU_M16_KERNEL
    };
    encoder.dispatch_threadgroups(kernel, hidden_size / Q4_GROUP, rows.div_ceil(16), 256)
}

/// Dispatch fused 1-pass `Q4G64` MXU W4A16 `gate + up + SwiGLU -> (out_half, out_scales)` (`rows <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    intermediate: usize,
    in_features: usize,
    x_half: &Buffer,
    x_scales: &Buffer,
    gate_up_weight: &MxuQ4Weight,
    out_half: &Buffer,
    out_scales: &Buffer,
    spread_k: bool,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if gate_up_weight.group_size != MxuGroupSize::G64 || gate_up_weight.zero_point {
        return Err(GpuError::Encode(
            "encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16 requires Q4G64 scale-bias weights"
                .into(),
        ));
    }
    if rows > 16
        || intermediate == 0
        || !intermediate.is_multiple_of(Q4_GROUP)
        || gate_up_weight.out_features != intermediate * 2
        || in_features == 0
        || in_features > gate_up_weight.in_features
        || !in_features.is_multiple_of(Q4_GROUP)
    {
        return Err(GpuError::Encode(format!(
            "encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16 invalid dims: rows={rows}, intermediate={intermediate}, in={in_features}, weight_out={}, weight_in={}",
            gate_up_weight.out_features, gate_up_weight.in_features
        )));
    }
    let storage_rows = w4a8_storage_rows(rows);
    let need_in_half = rows * in_features * 2;
    let need_in_scales = (in_features / Q4_GROUP) * storage_rows * 8;
    let need_out_half = rows * intermediate * 2;
    let need_out_scales = super::w4a8_scales_bytes(rows, intermediate);
    if x_half.len() < need_in_half
        || x_scales.len() < need_in_scales
        || out_half.len() < need_out_half
        || out_scales.len() < need_out_scales
    {
        return Err(GpuError::Encode(format!(
            "encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16 buffer too small (in_half {}/{need_in_half}, in_scales {}/{need_in_scales}, out_half {}/{need_out_half}, out_scales {}/{need_out_scales})",
            x_half.len(),
            x_scales.len(),
            out_half.len(),
            out_scales.len()
        )));
    }
    let k_groups_total = gate_up_weight.in_features / Q4_GROUP;
    let flags = if spread_k { MXU_FLAG_SPREAD_K } else { 0u32 };
    encoder.bind(0, x_half);
    encoder.bind(1, x_scales);
    encoder.bind(2, &gate_up_weight.packed);
    encoder.bind(3, &gate_up_weight.meta);
    encoder.bind(4, out_half);
    encoder.bind(5, out_scales);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            intermediate as u32,
            in_features as u32,
            storage_rows as u32,
        ],
    );
    encoder.set_u32x4(7, [k_groups_total as u32, flags, 0, 0]);
    encoder.dispatch_threadgroups(
        Q4_MATMUL_W4A16_MXU_GATE_UP_SWIGLU_F16_M16_SK4_KERNEL,
        intermediate / Q4_GROUP,
        rows.div_ceil(16),
        128,
    )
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
    let half_warp_g64 = weight.group_size == MxuGroupSize::G64
        && epilogue.out_signs().is_none()
        && rows == 1
        && (in_features / Q4_GROUP) >= 16
        && out_features.div_ceil(32) <= 400;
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
        MxuGroupSize::G64 if half_warp_g64 => MXU_GEMV_HW_G64_TABLE[epi_idx],
        MxuGroupSize::G64 => MXU_GEMV_G64_TABLE[epi_idx],
        MxuGroupSize::G32 => MXU_GEMV_G32_TABLE[epi_idx],
    };
    let groups_x = if half_warp_g64 {
        2 * out_features.div_ceil(32) - usize::from((1..=4).contains(&(out_features % 32)))
    } else {
        out_features.div_ceil(32)
    };
    let groups_y = if tile_r4 { rows.div_ceil(4) } else { rows };
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, 256)
}

/// Query block size (`BQ`) per threadgroup for `attention_prefill_tensor_paged_*`.
const PREFILL_ATTN_TENSOR_BQ: usize = 64;

/// Key block size (`BK`) per iteration for `attention_prefill_tensor_paged_*`.
const PREFILL_ATTN_TENSOR_BK: usize = 32;

/// Threads per threadgroup (`4` query bands * `DepthSlices` * `32`) for `attention_prefill_tensor_paged_*`.
const fn prefill_attn_tensor_threads(shape: super::AttentionShape) -> usize {
    if shape.head_dim == 256 {
        256
    } else {
        128
    }
}

/// Hardware threadgroup wave capacity on 40-core Apple10 GPUs:
/// - `Int8` `HD = 256` (`BQ = 64`): `160` TGs (`4` TGs/core at `8.52 KiB` SRAM + `max_threads = 1024`),
/// - `Bf16` `HD = 256` (`BQ = 64`): `120` TGs (`3` TGs/core at `10.27 KiB` SRAM),
/// - `HD = 128` (`BQ = 64`): `200` TGs (`5` TGs/core * `4` warps/TG).
const fn prefill_attn_tensor_wave_tgs(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> usize {
    if shape.head_dim == 256 {
        if matches!(layout.format, crate::kv_pool::KvFormat::Int8) {
            160
        } else {
            120
        }
    } else {
        200
    }
}

metal_params! {
    /// Mirrors `struct TensorPrefillPagedAttnParams` in `crates/metal/kernels/nn_quant_tensor.metal`.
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
}

metal_params! {
    /// Inline constant-buffer ancestor masks (`constant uint* anc_masks`) for split tree tensor attention.
    struct TreeAncMasksParams {
        masks: [u32; super::TREE_ATTN_MAX_WIDTH],
    }
}

const _: () = {
    assert!(size_of::<TensorPrefillPagedAttnParams>() == 64);
    assert!(size_of::<TreeAncMasksParams>() == super::TREE_ATTN_MAX_WIDTH * size_of::<u32>());
};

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
    let q_blocks = (shape.tokens * gqa).div_ceil(PREFILL_ATTN_TENSOR_BQ);
    let (k_scales_bytes, k_codes_bytes) = prequant_k_workspace_layout(shape);
    let total_ws_bytes = k_scales_bytes.saturating_add(k_codes_bytes);
    let prequant_ws = if layout.format == crate::kv_pool::KvFormat::Bf16 && q_blocks >= 2 {
        k_scratch.filter(|ws| ws.len() >= total_ws_bytes)
    } else {
        None
    };
    let kernel = if prequant_ws.is_some() && shape.head_dim == 256 {
        ATTENTION_PREFILL_TENSOR_PAGED_PREQUANT_HD256_BF16_KERNEL
    } else {
        kernel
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
        encode_prequant_k_bf16(encoder, pool, page_table, 0, ws, 0, shape, &params)?;
    } else {
        params._pad = 0;
    }
    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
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
        prefill_attn_tensor_threads(shape),
    )
}

/// Byte layout `(scales, codes)` of the pre-quantized `K` workspace written by
/// `attention_prefill_quant_k_paged_bf16`: `f32` per-row scales
/// `[kv_heads, pad32(total_kv)]` at offset `0`, then `int8_t` codes
/// `[kv_heads, pad32(total_kv), head_dim]` at offset `scales`, each `256`-byte aligned.
fn prequant_k_workspace_layout(shape: super::AttentionShape) -> (usize, usize) {
    let total_kv = shape.offset + shape.tokens;
    let total_kv_pad = total_kv.div_ceil(PREFILL_ATTN_TENSOR_BK) * PREFILL_ATTN_TENSOR_BK;
    let k_scales_bytes =
        align_up_256(total_kv_pad * shape.kv_heads * size_of::<f32>()).unwrap_or(0);
    let k_codes_bytes = align_up_256(
        total_kv_pad
            .saturating_mul(shape.kv_heads)
            .saturating_mul(shape.head_dim),
    )
    .unwrap_or(0);
    (k_scales_bytes, k_codes_bytes)
}

/// Encode `attention_prefill_quant_k_paged_bf16` into `ws + ws_byte_offset` using the
/// [`prequant_k_workspace_layout`] byte layout.
#[allow(clippy::too_many_arguments)]
fn encode_prequant_k_bf16(
    encoder: &Encoder<'_>,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    ws: &Buffer,
    ws_byte_offset: usize,
    shape: super::AttentionShape,
    params: &TensorPrefillPagedAttnParams,
) -> Result<(), GpuError> {
    let (k_scales_bytes, _) = prequant_k_workspace_layout(shape);
    let total_kv = shape.offset + shape.tokens;
    let total_kv_pad = total_kv.div_ceil(PREFILL_ATTN_TENSOR_BK) * PREFILL_ATTN_TENSOR_BK;
    encoder.bind(0, pool);
    encoder.bind_at(1, page_table, page_table_byte_offset);
    encoder.bind_at(2, ws, ws_byte_offset + k_scales_bytes);
    encoder.bind_at(3, ws, ws_byte_offset);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTENTION_PREFILL_QUANT_K_PAGED_BF16_KERNEL,
        (total_kv_pad * shape.kv_heads).div_ceil(4),
        1,
        128,
    )
}

/// Launch geometry and scratch sizing for Apple10+ Metal 4 Split-KV `INT8`
/// paged causal tensor FlashAttention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSplitAttnPlan {
    pub q_blocks: usize,
    pub splits: usize,
    pub chunk: usize,
    pub partial_bytes: usize,
    pub meta_bytes: usize,
}

/// Align a Split-KV `partial` or `meta` byte count up to 256 bytes for disjoint
/// multi-lane scratch sub-allocation.
pub const fn align_split_scratch_bytes(bytes: usize) -> usize {
    (bytes + 255) & !255
}

/// Maximum KV split count supported by the warp-reduced `attention_tensor_split_combine`
/// fast path (`sh_w[128]`, `4` splits/lane in warp 0).
pub const MAX_TENSOR_INT8_ATTENTION_SPLITS: usize = 128;

/// Query-band tile height (`BQ = NumBands * 16`) for Apple10+ `INT8` Split-KV
/// paged tensor FlashAttention (`HD = 256`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorSplitQueryTile {
    /// `NumBands = 2` (`BQ = 32`, `128` threads = `4` warps/TG, `6.39 KiB` SRAM, `2` barriers/page).
    Bq32,
    /// `NumBands = 3` (`BQ = 48`, `192` threads = `6` warps/TG, `6.52 KiB` SRAM).
    Bq48,
    /// `NumBands = 4` (`BQ = 64`, `256` threads = `8` warps/TG, `8.52 KiB` SRAM).
    Bq64,
}

impl TensorSplitQueryTile {
    pub const fn bq(self) -> usize {
        match self {
            Self::Bq32 => 32,
            Self::Bq48 => 48,
            Self::Bq64 => 64,
        }
    }

    pub const fn threads_hd256(self) -> usize {
        match self {
            Self::Bq32 => 128,
            Self::Bq48 => 192,
            Self::Bq64 => 256,
        }
    }

    /// Physical simultaneous threadgroup wave capacity on 40-core Apple10 (`4` TGs/core = `160` TGs).
    pub const fn wave_tgs_int8_hd256(self) -> usize {
        match self {
            Self::Bq32 => 160,
            Self::Bq48 => 160,
            Self::Bq64 => 160,
        }
    }
}

/// Default query tile for Split-KV paged tensor attention:
/// - `(KvFormat::Int8, HD = 256)`: `Bq32` (`NumBands = 2`, `128` threads = `4` warps/TG).
/// - `(KvFormat::Bf16, HD = 256)`: `Bq32` for `total_q_rows <= 64` (co-scheduled `qb`
///   blocks share `bf16` KV in L2/SLC at `452 GB/s` with half the splits/combine cost),
///   `Bq48` for `65..=96` (`W = 16` at `GQA = 6`: `qb = 2`, `-28.6%` vs `Bq64`), and
///   `Bq64` above `96`.
/// - `HD = 128`: `Bq64`.
const fn default_tensor_split_query_tile(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> TensorSplitQueryTile {
    if shape.head_dim == 256 {
        if matches!(layout.format, crate::kv_pool::KvFormat::Int8) {
            TensorSplitQueryTile::Bq32
        } else if uses_attention_prefill_tensor_paged_split_prequant(layout, shape) {
            TensorSplitQueryTile::Bq64
        } else {
            let gqa = shape.qheads / shape.kv_heads;
            let total_q_rows = shape.tokens * gqa;
            if total_q_rows <= 64 {
                TensorSplitQueryTile::Bq32
            } else if total_q_rows <= 96 {
                TensorSplitQueryTile::Bq48
            } else {
                TensorSplitQueryTile::Bq64
            }
        }
    } else {
        TensorSplitQueryTile::Bq64
    }
}

/// Compute the maximum allowable Split-KV split count for `INT8` paged tensor attention
/// under an explicit caller cap (`<= MAX_TENSOR_INT8_ATTENTION_SPLITS`).
pub const fn max_splits_for_tensor_int8(
    shape: super::AttentionShape,
    max_splits_cap: usize,
) -> usize {
    let cap = if max_splits_cap == 0 {
        1
    } else if max_splits_cap > MAX_TENSOR_INT8_ATTENTION_SPLITS {
        MAX_TENSOR_INT8_ATTENTION_SPLITS
    } else {
        max_splits_cap
    };
    let total_kv = shape.offset + shape.tokens;
    let min_chunk = 256usize;
    let max_by_kv = total_kv / min_chunk;
    let max_by_kv = if max_by_kv == 0 {
        1
    } else if max_by_kv > cap {
        cap
    } else {
        max_by_kv
    };
    let total_qh = shape.tokens * shape.qheads;
    let row_partial_bytes = total_qh * shape.head_dim * size_of::<f32>();
    let row_partial_bytes = if row_partial_bytes == 0 {
        1
    } else {
        row_partial_bytes
    };
    let max_by_mem = MAX_TENSOR_SPLIT_PARTIAL_BYTES / row_partial_bytes;
    let max_by_mem = if max_by_mem == 0 {
        1
    } else if max_by_mem > cap {
        cap
    } else {
        max_by_mem
    };
    if max_by_kv < max_by_mem {
        max_by_kv
    } else {
        max_by_mem
    }
}

const MAX_TENSOR_SPLIT_PARTIAL_BYTES: usize = 72 * 1024 * 1024;

/// Whether `layout` and `shape` satisfy the structural bounds for Apple10+
/// Metal 4 Split-KV paged causal tensor FlashAttention (`Int8` or `Bf16` KV).
pub const fn supports_attention_prefill_tensor_paged_split(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    matches!(
        layout.format,
        crate::kv_pool::KvFormat::Int8 | crate::kv_pool::KvFormat::Bf16
    ) && layout.page_size >= PREFILL_ATTN_TENSOR_BK
        && layout.page_size.is_multiple_of(PREFILL_ATTN_TENSOR_BK)
        && shape.tokens >= 2
        && (shape.head_dim == 128 || shape.head_dim == 256)
        && shape.qheads > 0
        && shape.kv_heads > 0
        && shape.qheads.is_multiple_of(shape.kv_heads)
}

/// Whether `layout` and `shape` satisfy the structural bounds for Apple10+
/// Metal 4 Split-KV `INT8` paged causal tensor FlashAttention.
pub const fn supports_attention_prefill_tensor_paged_split_int8(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    matches!(layout.format, crate::kv_pool::KvFormat::Int8)
        && supports_attention_prefill_tensor_paged_split(layout, shape)
}

/// Largest row count of the tree-masked Split-KV kernels (`anc_masks[16]`).
const MAX_SPLIT_TREE_TOKENS: usize = 16;

/// Query rows (`tokens * gqa`) above which `(KvFormat::Bf16, HD = 256)` causal
/// Split-KV leaves exact `bfloat` `Bq32`/`Bq48` tiles for the `BQ = 64`
/// pre-quantized `INT8`-`K` kernel.
const MAX_SPLIT_EXACT_BF16_Q_ROWS: usize = 96;

/// Threadgroup count a pre-quantized `INT8`-`K` Split-KV launch aims for (`4` waves
/// of `120` resident `256`-thread TGs on 40-core Apple10). More, shorter KV chunks
/// keep co-scheduled query blocks on the same SLC-resident KV pages; measured flat
/// to `+3%` between `240` and `960` TGs from `M = 24` to `M = 1024`.
const SPLIT_PREQUANT_TARGET_TGS: usize = 480;

/// Whether a `(KvFormat::Bf16, HD = 256)` causal Split-KV chunk uses the pre-quantized
/// `INT8`-`K` + `BF16`-`V` kernel (`attention_prefill_tensor_paged_split_prequant_hd256_bf16`):
/// more than `16` rows (tree-masked verify stays exact `bfloat`) and more than `96` query
/// rows. Such plans reserve the `K` workspace at the tail of the partial scratch
/// ([`TensorSplitAttnPlan::partial_bytes`]).
pub const fn uses_attention_prefill_tensor_paged_split_prequant(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    matches!(layout.format, crate::kv_pool::KvFormat::Bf16)
        && shape.head_dim == 256
        && shape.tokens > MAX_SPLIT_TREE_TOKENS
        && supports_attention_prefill_tensor_paged_split(layout, shape)
        && shape.tokens * (shape.qheads / shape.kv_heads) > MAX_SPLIT_EXACT_BF16_Q_ROWS
}

/// Whether `shape` should route to Split-KV paged tensor attention (`Int8` or
/// `Bf16` KV) instead of single-split prefill (`splits == 1`) or
/// `attention_multirow_paged`.
///
/// Activates in two regimes:
/// 1. `(total_kv >= 2048 || (shape.tokens <= 64 && shape.offset >= 1024))` when
///    the unsplit grid has fewer than one full Apple10 wave (`base_tgs < wave_tgs`,
///    covering speculative verify `W = 2..16`, short `>= 1K` cached deltas `M <= 64`,
///    and medium long-KV delta chunks `M <= 256`).
/// 2. Long-prefix delta/cold chunks (`offset >= 16_384`) when `base_tgs < 3 * wave_tgs`
///    suffers wave-quantization tail under-occupancy (`< 90%` wave utilization, e.g.
///    `M = 512` at `80%` unsplit wave utilization), while leaving `M >= 1024` and
///    short-context `0..16K` `M >= 512` chunks completely unsplit.
///    `(KvFormat::Bf16, HD = 256)` pre-quantized chunks instead split whenever
///    `offset >= 16_384` and the partial scratch cap admits `>= 2` splits: SLC-coherent
///    `qb`-inner KV chunks beat the unsplit kernel at `M = 512..1024`.
pub const fn uses_attention_prefill_tensor_paged_split(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    if !supports_attention_prefill_tensor_paged_split(layout, shape) {
        return false;
    }
    let total_kv = shape.offset + shape.tokens;
    let gqa = shape.qheads / shape.kv_heads;
    let tile = default_tensor_split_query_tile(layout, shape);
    let bq = tile.bq();
    let q_blocks = (shape.tokens * gqa).div_ceil(bq);
    let base_tgs = shape.kv_heads * q_blocks;
    let wave_tgs = prefill_attn_tensor_wave_tgs(layout, shape);
    let short_delta_eligible = shape.tokens <= 64 && shape.offset >= 1024;
    if (total_kv >= 2048 || short_delta_eligible) && base_tgs < wave_tgs {
        return true;
    }
    if uses_attention_prefill_tensor_paged_split_prequant(layout, shape) {
        return shape.offset >= 16_384
            && max_splits_for_tensor_int8(shape, MAX_TENSOR_INT8_ATTENTION_SPLITS) >= 2;
    }
    let unsplit_waves = base_tgs.div_ceil(wave_tgs);
    let tail_split_max_tgs = wave_tgs * 3;
    shape.offset >= 16_384
        && base_tgs < tail_split_max_tgs
        && base_tgs * 10 < unsplit_waves * wave_tgs * 9
}

/// Whether `shape` should route to Split-KV `INT8` paged tensor attention.
pub const fn uses_attention_prefill_tensor_paged_split_int8(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    supports_attention_prefill_tensor_paged_split_int8(layout, shape)
        && uses_attention_prefill_tensor_paged_split(layout, shape)
}

/// Compute wave-aligned Split-KV launch geometry and scratch sizes for
/// [`encode_attention_prefill_tensor_paged_split_at`].
pub fn tensor_split_attn_plan(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> Result<TensorSplitAttnPlan, GpuError> {
    let tile = default_tensor_split_query_tile(layout, shape);
    let default_cap = if shape.head_dim == 256 {
        MAX_TENSOR_INT8_ATTENTION_SPLITS
    } else {
        32usize
    };
    tensor_split_attn_plan_with_options(layout, shape, tile, default_cap)
}

/// Compute wave-aligned Split-KV launch geometry for an explicit query tile (`Bq32`/`Bq48`/`Bq64`)
/// and split-count cap (`<= MAX_TENSOR_INT8_ATTENTION_SPLITS`).
pub fn tensor_split_attn_plan_with_options(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
    tile: TensorSplitQueryTile,
    max_splits_cap: usize,
) -> Result<TensorSplitAttnPlan, GpuError> {
    if !supports_attention_prefill_tensor_paged_split(layout, shape) {
        return Err(GpuError::Encode(format!(
            "unsupported split tensor paged attention shape: tokens={} qheads={} kv_heads={} head_dim={} page_size={} format={:?}",
            shape.tokens,
            shape.qheads,
            shape.kv_heads,
            shape.head_dim,
            layout.page_size,
            layout.format
        )));
    }
    let is_int8_hd256 =
        matches!(layout.format, crate::kv_pool::KvFormat::Int8) && shape.head_dim == 256;
    let is_bf16_hd256 =
        matches!(layout.format, crate::kv_pool::KvFormat::Bf16) && shape.head_dim == 256;
    let prequant = uses_attention_prefill_tensor_paged_split_prequant(layout, shape);
    let eff_tile = if shape.head_dim == 256 && !prequant {
        tile
    } else {
        TensorSplitQueryTile::Bq64
    };
    let gqa = shape.qheads / shape.kv_heads;
    let bq = eff_tile.bq();
    let total_q_rows = shape.tokens * gqa;
    let q_blocks = total_q_rows.div_ceil(bq);
    let total_kv = shape.offset + shape.tokens;
    let base_tgs = (shape.kv_heads * q_blocks).max(1);
    let wave_tgs = if is_int8_hd256 {
        let phys_wave = eff_tile.wave_tgs_int8_hd256();
        if matches!(eff_tile, TensorSplitQueryTile::Bq32) && base_tgs < phys_wave {
            let tail_q_rows = total_q_rows.saturating_sub(q_blocks.saturating_sub(1) * bq);
            if q_blocks >= 2 && tail_q_rows <= 16 {
                // Tail `q_block` has 1 dead band (`50%` compute duration), vacating
                // `(1 / q_blocks)` of TG slots mid-wave so up to `200` TGs complete in 1 wave.
                200
            } else if !phys_wave.is_multiple_of(base_tgs) && base_tgs < 24 {
                // Non-divisible `base_tgs` (`12` at `M = 16, GQA = 6`): `192` TGs (`16` splits)
                // outperforms `156` TGs (`13` splits) via shorter per-split scan + uncongested tail.
                192
            } else {
                phys_wave
            }
        } else {
            phys_wave
        }
    } else if is_bf16_hd256 {
        // Apple10 allocates 64 KiB TG SRAM per core across resident TGs, so `9.1–10.3 KiB`
        // `bf16` Split-KV TGs fit 4 TGs/core (`160` TGs/wave) across `Bq32`, `Bq48`, and `Bq64`.
        160
    } else {
        prefill_attn_tensor_wave_tgs(layout, shape)
    };
    let splits_cap = max_splits_cap.clamp(1, MAX_TENSOR_INT8_ATTENTION_SPLITS);
    let max_splits = max_splits_for_tensor_int8(shape, splits_cap);
    let total_qh = shape.tokens * shape.qheads;

    let mut best_chunk = total_kv.max(1).div_ceil(PREFILL_ATTN_TENSOR_BK) * PREFILL_ATTN_TENSOR_BK;
    let mut best_splits = 1usize;
    let mut best_score = u64::MAX;

    let want_two_waves =
        shape.head_dim != 256 && total_kv >= 8_192 && base_tgs * max_splits >= wave_tgs * 2;
    if prequant {
        let cand = SPLIT_PREQUANT_TARGET_TGS
            .div_ceil(base_tgs)
            .clamp(1, max_splits);
        best_chunk = total_kv
            .div_ceil(cand)
            .max(1)
            .div_ceil(PREFILL_ATTN_TENSOR_BK)
            * PREFILL_ATTN_TENSOR_BK;
        best_splits = total_kv.div_ceil(best_chunk).max(1);
    }
    for cand in (1..=max_splits).filter(|_| !prequant) {
        let chunk_c = total_kv
            .div_ceil(cand)
            .max(1)
            .div_ceil(PREFILL_ATTN_TENSOR_BK)
            * PREFILL_ATTN_TENSOR_BK;
        let eff_s = total_kv.div_ceil(chunk_c).max(1);
        if eff_s > max_splits {
            continue;
        }
        let tgs = base_tgs * eff_s;
        let waves = tgs.div_ceil(wave_tgs).max(1);
        let wave_cost_ppm = ((waves as u64) * 1_000_000) / (eff_s as u64);
        let single_wave_jitter_ppm = if want_two_waves && tgs < wave_tgs * 2 {
            15_000u64
        } else {
            0u64
        };
        let combine_cost_ppm = ((base_tgs as u64) * (eff_s as u64) * 2_000) / (wave_tgs as u64);
        let score = wave_cost_ppm + single_wave_jitter_ppm + combine_cost_ppm;
        if score < best_score || (score == best_score && eff_s < best_splits) {
            best_score = score;
            best_splits = eff_s;
            best_chunk = chunk_c;
        }
    }

    let splits = best_splits;
    let chunk = best_chunk;
    let core_partial_bytes = splits * total_qh * shape.head_dim * size_of::<f32>();
    let partial_bytes = if prequant {
        let (k_scales_bytes, k_codes_bytes) = prequant_k_workspace_layout(shape);
        align_split_scratch_bytes(core_partial_bytes) + k_scales_bytes + k_codes_bytes
    } else {
        core_partial_bytes
    };
    let meta_bytes = splits * total_qh * 2 * size_of::<f32>();
    Ok(TensorSplitAttnPlan {
        q_blocks,
        splits,
        chunk,
        partial_bytes,
        meta_bytes,
    })
}

/// Build an explicit fixed-split-count plan for `INT8` `HD = 256` Split-KV attention
/// (`splits` in `1..=MAX_TENSOR_INT8_ATTENTION_SPLITS`).
pub fn tensor_split_attn_plan_fixed_splits(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
    tile: TensorSplitQueryTile,
    requested_splits: usize,
) -> Result<TensorSplitAttnPlan, GpuError> {
    if !supports_attention_prefill_tensor_paged_split_int8(layout, shape) || shape.head_dim != 256 {
        return Err(GpuError::Encode(
            "fixed-split tiled tensor attention requires Int8 HD=256".into(),
        ));
    }
    let gqa = shape.qheads / shape.kv_heads;
    let q_blocks = (shape.tokens * gqa).div_ceil(tile.bq());
    let total_kv = shape.offset + shape.tokens;
    let capped = requested_splits.clamp(1, MAX_TENSOR_INT8_ATTENTION_SPLITS);
    let chunk = total_kv
        .div_ceil(capped)
        .max(1)
        .div_ceil(PREFILL_ATTN_TENSOR_BK)
        * PREFILL_ATTN_TENSOR_BK;
    let splits = total_kv.div_ceil(chunk).max(1);
    let total_qh = shape.tokens * shape.qheads;
    Ok(TensorSplitAttnPlan {
        q_blocks,
        splits,
        chunk,
        partial_bytes: splits * total_qh * shape.head_dim * size_of::<f32>(),
        meta_bytes: splits * total_qh * 2 * size_of::<f32>(),
    })
}

/// Encode `INT8` `HD = 256` Split-KV attention (causal or tree-masked) with an explicit
/// `TensorSplitQueryTile` and precomputed `TensorSplitAttnPlan`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_int8_tiled(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    tile: TensorSplitQueryTile,
    plan: TensorSplitAttnPlan,
    anc_masks: Option<&[u32]>,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    if !encoder.supports_w4a8_mxu()
        || !supports_attention_prefill_tensor_paged_split_int8(layout, shape)
        || shape.head_dim != 256
    {
        return Err(GpuError::Encode(
            "tiled split int8 tensor attention requires Apple10+ Int8 HD=256".into(),
        ));
    }
    let need_q = shape.tokens * shape.qheads * shape.head_dim * size_of::<f32>();
    let total_kv = shape.offset + shape.tokens;
    let need_pages = total_kv.div_ceil(layout.page_size) * size_of::<u32>();
    if q.len() < need_q
        || page_table.len() < need_pages
        || partial.len() < plan.partial_bytes
        || meta.len() < plan.meta_bytes
        || out.len() < need_q
    {
        return Err(GpuError::Encode(
            "tiled split int8 tensor attention buffer too small".into(),
        ));
    }
    let params = TensorPrefillPagedAttnParams {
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
        splits: plan.splits as u32,
        chunk: plan.chunk as u32,
        scale: shape.scale,
        _pad: 0,
    };
    let kernel = match (tile, anc_masks.is_some()) {
        (TensorSplitQueryTile::Bq32, false) => {
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ32_HD256_INT8_KERNEL
        }
        (TensorSplitQueryTile::Bq48, false) => {
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ48_HD256_INT8_KERNEL
        }
        (TensorSplitQueryTile::Bq64, false) => {
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_INT8_KERNEL
        }
        (TensorSplitQueryTile::Bq32, true) => {
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ32_HD256_INT8_KERNEL
        }
        (TensorSplitQueryTile::Bq48, true) => {
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ48_HD256_INT8_KERNEL
        }
        (TensorSplitQueryTile::Bq64, true) => {
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD256_INT8_KERNEL
        }
    };
    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, partial);
    encoder.bind(4, meta);
    encoder.set_bytes(5, params.as_bytes());
    if let Some(masks) = anc_masks {
        if masks.len() != shape.tokens || shape.tokens > super::TREE_ATTN_MAX_WIDTH {
            return Err(GpuError::Encode(
                "tiled split tree attention invalid anc_masks".into(),
            ));
        }
        let mut anc_params = TreeAncMasksParams {
            masks: [0u32; super::TREE_ATTN_MAX_WIDTH],
        };
        anc_params.masks[..masks.len()].copy_from_slice(masks);
        encoder.set_bytes(6, anc_params.as_bytes());
    }
    encoder.dispatch_threadgroups(
        kernel,
        shape.kv_heads,
        plan.q_blocks * plan.splits,
        tile.threads_hd256(),
    )?;
    encode_attention_tensor_split_combine_at(
        encoder, layout, attn_layer, shape, plan, partial, 0, meta, 0, out, 0,
    )
}

/// Encode ONLY the Split-KV partial scan stage of [`encode_attention_prefill_tensor_paged_split_at`]
/// into `(partial + partial_byte_offset, meta + meta_byte_offset)` so multi-lane callers can issue
/// all lanes' Split-KV scans back-to-back without buffer-hazard barriers before combining.
/// Supports both `Int8` and `Bf16` paged KV pools.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_stage_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    partial_byte_offset: usize,
    meta: &Buffer,
    meta_byte_offset: usize,
) -> Result<TensorSplitAttnPlan, GpuError> {
    if !encoder.supports_w4a8_mxu() {
        return Err(GpuError::Encode(
            "split tensor paged attention requires Apple10+ Metal 4 MXU".to_string(),
        ));
    }
    let plan = tensor_split_attn_plan(layout, shape)?;
    let prequant = uses_attention_prefill_tensor_paged_split_prequant(layout, shape);
    encode_split_stage_with_plan(
        encoder,
        layout,
        attn_layer,
        shape,
        plan,
        prequant,
        q,
        q_byte_offset,
        pool,
        page_table,
        page_table_byte_offset,
        partial,
        partial_byte_offset,
        meta,
        meta_byte_offset,
    )?;
    Ok(plan)
}

/// Encode the causal Split-KV scan for an explicit `plan`. `prequant` selects the
/// `(KvFormat::Bf16, HD = 256)` pre-quantized `INT8`-`K` kernel, which first writes the `K`
/// workspace at `partial + partial_byte_offset + align_split_scratch_bytes(core partial)`.
#[allow(clippy::too_many_arguments)]
fn encode_split_stage_with_plan(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    plan: TensorSplitAttnPlan,
    prequant: bool,
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    partial_byte_offset: usize,
    meta: &Buffer,
    meta_byte_offset: usize,
) -> Result<(), GpuError> {
    let tile = default_tensor_split_query_tile(layout, shape);
    let (kernel, threads) = match (layout.format, shape.head_dim, tile) {
        (crate::kv_pool::KvFormat::Bf16, 256, _) if prequant => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_PREQUANT_HD256_BF16_KERNEL,
            TensorSplitQueryTile::Bq64.threads_hd256(),
        ),
        (crate::kv_pool::KvFormat::Int8, 128, _) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_INT8_KERNEL,
            prefill_attn_tensor_threads(shape),
        ),
        (crate::kv_pool::KvFormat::Int8, 256, TensorSplitQueryTile::Bq32) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ32_HD256_INT8_KERNEL,
            tile.threads_hd256(),
        ),
        (crate::kv_pool::KvFormat::Int8, 256, TensorSplitQueryTile::Bq48) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ48_HD256_INT8_KERNEL,
            tile.threads_hd256(),
        ),
        (crate::kv_pool::KvFormat::Int8, 256, TensorSplitQueryTile::Bq64) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_INT8_KERNEL,
            tile.threads_hd256(),
        ),
        (crate::kv_pool::KvFormat::Bf16, 128, _) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_BF16_KERNEL,
            prefill_attn_tensor_threads(shape),
        ),
        (crate::kv_pool::KvFormat::Bf16, 256, TensorSplitQueryTile::Bq32) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ32_HD256_BF16_KERNEL,
            tile.threads_hd256(),
        ),
        (crate::kv_pool::KvFormat::Bf16, 256, TensorSplitQueryTile::Bq48) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ48_HD256_BF16_KERNEL,
            tile.threads_hd256(),
        ),
        (crate::kv_pool::KvFormat::Bf16, 256, TensorSplitQueryTile::Bq64) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_BF16_KERNEL,
            tile.threads_hd256(),
        ),
        _ => {
            return Err(GpuError::Encode(format!(
                "unsupported split tensor paged attention head_dim={} format={:?}",
                shape.head_dim, layout.format
            )))
        }
    };
    let need_q = shape.tokens * shape.qheads * shape.head_dim * size_of::<f32>();
    let total_kv = shape.offset + shape.tokens;
    let need_pages = total_kv.div_ceil(layout.page_size) * size_of::<u32>();
    if !partial_byte_offset.is_multiple_of(16)
        || !meta_byte_offset.is_multiple_of(16)
        || q_byte_offset + need_q > q.len()
        || page_table_byte_offset + need_pages > page_table.len()
        || partial_byte_offset + plan.partial_bytes > partial.len()
        || meta_byte_offset + plan.meta_bytes > meta.len()
    {
        return Err(GpuError::Encode(format!(
            "split int8 tensor paged attention buffer too small (q {}+{need_q}/{}, pt {}+{need_pages}/{}, partial {}+{}/{}, meta {}+{}/{})",
            q_byte_offset,
            q.len(),
            page_table_byte_offset,
            page_table.len(),
            partial_byte_offset,
            plan.partial_bytes,
            partial.len(),
            meta_byte_offset,
            plan.meta_bytes,
            meta.len(),
        )));
    }
    let params = TensorPrefillPagedAttnParams {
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
        splits: plan.splits as u32,
        chunk: plan.chunk as u32,
        scale: shape.scale,
        _pad: 0,
    };
    let ws_byte_offset = partial_byte_offset
        + align_split_scratch_bytes(
            plan.splits * shape.tokens * shape.qheads * shape.head_dim * size_of::<f32>(),
        );
    if prequant {
        let (k_scales_bytes, k_codes_bytes) = prequant_k_workspace_layout(shape);
        if ws_byte_offset + k_scales_bytes + k_codes_bytes
            > partial_byte_offset + plan.partial_bytes
        {
            return Err(GpuError::Encode(format!(
                "split prequant attention plan reserves {} partial bytes, below the K workspace end {}",
                plan.partial_bytes,
                ws_byte_offset - partial_byte_offset + k_scales_bytes + k_codes_bytes
            )));
        }
        encode_prequant_k_bf16(
            encoder,
            pool,
            page_table,
            page_table_byte_offset,
            partial,
            ws_byte_offset,
            shape,
            &params,
        )?;
    }
    encoder.bind_at(0, q, q_byte_offset);
    encoder.bind(1, pool);
    encoder.bind_at(2, page_table, page_table_byte_offset);
    encoder.bind_at(3, partial, partial_byte_offset);
    encoder.bind_at(4, meta, meta_byte_offset);
    encoder.set_bytes(5, params.as_bytes());
    if prequant {
        let (k_scales_bytes, _) = prequant_k_workspace_layout(shape);
        encoder.bind_at(6, partial, ws_byte_offset + k_scales_bytes);
        encoder.bind_at(7, partial, ws_byte_offset);
    }
    encoder.dispatch_threadgroups(kernel, shape.kv_heads, plan.q_blocks * plan.splits, threads)
}

/// Encode ONLY the online base-2 softmax combine stage from `(partial + partial_byte_offset,
/// meta + meta_byte_offset)` into `out + out_byte_offset`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_tensor_split_combine_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    plan: TensorSplitAttnPlan,
    partial: &Buffer,
    partial_byte_offset: usize,
    meta: &Buffer,
    meta_byte_offset: usize,
    out: &Buffer,
    out_byte_offset: usize,
) -> Result<(), GpuError> {
    let need_out = shape.tokens * shape.qheads * shape.head_dim * size_of::<f32>();
    if !partial_byte_offset.is_multiple_of(16)
        || !meta_byte_offset.is_multiple_of(16)
        || partial_byte_offset + plan.partial_bytes > partial.len()
        || meta_byte_offset + plan.meta_bytes > meta.len()
        || out_byte_offset + need_out > out.len()
    {
        return Err(GpuError::Encode(format!(
            "split int8 combine buffer too small (out {}+{need_out}/{}, partial {}+{}/{}, meta {}+{}/{})",
            out_byte_offset,
            out.len(),
            partial_byte_offset,
            plan.partial_bytes,
            partial.len(),
            meta_byte_offset,
            plan.meta_bytes,
            meta.len(),
        )));
    }
    let params = TensorPrefillPagedAttnParams {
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
        splits: plan.splits as u32,
        chunk: plan.chunk as u32,
        scale: shape.scale,
        _pad: 0,
    };
    encoder.bind_at(0, partial, partial_byte_offset);
    encoder.bind_at(1, meta, meta_byte_offset);
    encoder.bind_at(2, out, out_byte_offset);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTENTION_TENSOR_SPLIT_COMBINE_KERNEL,
        shape.tokens * shape.qheads,
        1,
        shape.head_dim,
    )
}

/// `Int8`-only compatibility alias for [`encode_attention_prefill_tensor_paged_split_stage_at`].
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_int8_stage_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    partial_byte_offset: usize,
    meta: &Buffer,
    meta_byte_offset: usize,
) -> Result<TensorSplitAttnPlan, GpuError> {
    if !supports_attention_prefill_tensor_paged_split_int8(layout, shape) {
        return Err(GpuError::Encode(format!(
            "unsupported split int8 tensor paged attention format={:?}",
            layout.format
        )));
    }
    encode_attention_prefill_tensor_paged_split_stage_at(
        encoder,
        layout,
        attn_layer,
        shape,
        q,
        q_byte_offset,
        pool,
        page_table,
        page_table_byte_offset,
        partial,
        partial_byte_offset,
        meta,
        meta_byte_offset,
    )
}

/// Encode Apple10+ Metal 4 Split-KV paged causal tensor FlashAttention (`Int8` or
/// `Bf16` KV) plus online base-2 softmax combine into `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_attention_prefill_tensor_paged_split_at(
        encoder, layout, attn_layer, shape, q, 0, pool, page_table, 0, partial, meta, out, 0,
    )
}

/// Byte-offset variant of [`encode_attention_prefill_tensor_paged_split`]
/// for multi-lane batched Q/out/page-table slices without extra buffer views.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
    out_byte_offset: usize,
) -> Result<(), GpuError> {
    let need_out = shape.tokens * shape.qheads * shape.head_dim * size_of::<f32>();
    if out_byte_offset + need_out > out.len() {
        return Err(GpuError::Encode(format!(
            "split tensor paged attention out buffer too small ({}+{need_out}/{})",
            out_byte_offset,
            out.len()
        )));
    }
    let plan = encode_attention_prefill_tensor_paged_split_stage_at(
        encoder,
        layout,
        attn_layer,
        shape,
        q,
        q_byte_offset,
        pool,
        page_table,
        page_table_byte_offset,
        partial,
        0,
        meta,
        0,
    )?;
    encode_attention_tensor_split_combine_at(
        encoder,
        layout,
        attn_layer,
        shape,
        plan,
        partial,
        0,
        meta,
        0,
        out,
        out_byte_offset,
    )
}

/// Whether `layout` and `shape` satisfy the structural bounds for Apple10+
/// Metal 4 single-token (`tokens == 1`) GQA-shared Split-KV paged causal tensor
/// attention (`BQ = 16`, `HD = 128`, `Int8` or `Bf16` KV).
///
/// Shares each KV page load across up to `16` query heads per threadgroup
/// (`1` simdgroup / `32` threads, `<= 4.7 KiB` TG SRAM), avoiding the `GQA×`
/// DRAM bandwidth amplification of 1-Q-head-per-TG scalar split attention on
/// high-GQA (`>= 4:1`) long-context decode.
pub const fn supports_attention_decode_tensor_paged_split(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    matches!(
        layout.format,
        crate::kv_pool::KvFormat::Int8 | crate::kv_pool::KvFormat::Bf16
    ) && layout.page_size >= PREFILL_ATTN_TENSOR_BK
        && layout.page_size.is_multiple_of(PREFILL_ATTN_TENSOR_BK)
        && shape.tokens == 1
        && shape.head_dim == 128
        && shape.qheads > 0
        && shape.kv_heads > 0
        && shape.qheads.is_multiple_of(shape.kv_heads)
        && (shape.qheads / shape.kv_heads) >= 4
}

/// Minimum total KV tokens at which Apple10+ `BQ = 16` GQA-shared Split-KV
/// decode attention (`attention_prefill_tensor_paged_split_bq16_hd128_*`)
/// outperforms 1-Q-head-per-TG scalar Split-KV (`attention_split_online_paged`)
/// on 28-layer cold-DRAM 16:1 GQA (`8K`: parity `2.35 vs 2.23 ms`; `16K`: `1.44×`;
/// `64K`: `2.83×`; `96K`: `3.21×`).
pub const DECODE_TENSOR_PAGED_SPLIT_MIN_KV: usize = 8_192;

/// Whether `shape` should route single-token (`tokens == 1`) decode attention
/// to `BQ = 16` GQA-shared Split-KV paged tensor attention instead of scalar
/// 1-Q-head-per-TG Split-KV.
pub const fn uses_attention_decode_tensor_paged_split(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    supports_attention_decode_tensor_paged_split(layout, shape)
        && (shape.offset + shape.tokens) >= DECODE_TENSOR_PAGED_SPLIT_MIN_KV
}

/// Compute wave-aligned Split-KV launch geometry for single-token (`tokens == 1`)
/// `BQ = 16` GQA-shared paged tensor attention (`HD = 128`, `Bf16` or `Int8` KV).
pub fn tensor_split_decode_attn_plan(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> Result<TensorSplitAttnPlan, GpuError> {
    if !supports_attention_decode_tensor_paged_split(layout, shape) {
        return Err(GpuError::Encode(format!(
            "unsupported decode split tensor paged attention shape: tokens={} qheads={} kv_heads={} head_dim={} page_size={} format={:?}",
            shape.tokens,
            shape.qheads,
            shape.kv_heads,
            shape.head_dim,
            layout.page_size,
            layout.format
        )));
    }
    const BQ_DECODE: usize = 16;
    const DECODE_MIN_CHUNK: usize = 128;
    const DECODE_TARGET_TGS: usize = 240;

    let gqa = shape.qheads / shape.kv_heads;
    let q_blocks = gqa.div_ceil(BQ_DECODE);
    let base_tgs = (shape.kv_heads * q_blocks).max(1);
    let total_kv = (shape.offset + shape.tokens).max(1);
    let max_by_kv = (total_kv / DECODE_MIN_CHUNK).max(1);
    let target_splits = DECODE_TARGET_TGS.div_ceil(base_tgs).max(1);
    let desired_splits = target_splits
        .min(max_by_kv)
        .min(MAX_TENSOR_INT8_ATTENTION_SPLITS);
    let chunk = total_kv
        .div_ceil(desired_splits)
        .div_ceil(PREFILL_ATTN_TENSOR_BK)
        * PREFILL_ATTN_TENSOR_BK;
    let splits = total_kv.div_ceil(chunk).max(1);
    let total_qh = shape.tokens * shape.qheads;
    let partial_bytes =
        align_split_scratch_bytes(splits * total_qh * shape.head_dim * size_of::<f32>());
    let meta_bytes = align_split_scratch_bytes(splits * total_qh * 2 * size_of::<f32>());
    Ok(TensorSplitAttnPlan {
        splits,
        chunk,
        q_blocks,
        partial_bytes,
        meta_bytes,
    })
}

/// Encode ONLY the Split-KV partial scan stage of Apple10+ Metal 4 single-token
/// (`tokens == 1`) `BQ = 16` GQA-shared paged causal tensor attention into
/// `(partial + partial_byte_offset, meta + meta_byte_offset)`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_decode_tensor_paged_split_stage_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    partial_byte_offset: usize,
    meta: &Buffer,
    meta_byte_offset: usize,
) -> Result<TensorSplitAttnPlan, GpuError> {
    if !encoder.supports_w4a8_mxu() {
        return Err(GpuError::Encode(
            "decode split tensor paged attention requires Apple10+ Metal 4 MXU".to_string(),
        ));
    }
    let plan = tensor_split_decode_attn_plan(layout, shape)?;
    let kernel = match layout.format {
        crate::kv_pool::KvFormat::Bf16 => {
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_BF16_KERNEL
        }
        crate::kv_pool::KvFormat::Int8 => {
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_INT8_KERNEL
        }
        other => {
            return Err(GpuError::Encode(format!(
                "unsupported decode split tensor paged attention format={other:?}"
            )));
        }
    };
    let need_q = shape.tokens * shape.qheads * shape.head_dim * size_of::<f32>();
    let total_kv = shape.offset + shape.tokens;
    let need_pages = total_kv.div_ceil(layout.page_size) * size_of::<u32>();
    if !partial_byte_offset.is_multiple_of(16)
        || !meta_byte_offset.is_multiple_of(16)
        || q_byte_offset + need_q > q.len()
        || page_table_byte_offset + need_pages > page_table.len()
        || partial_byte_offset + plan.partial_bytes > partial.len()
        || meta_byte_offset + plan.meta_bytes > meta.len()
    {
        return Err(GpuError::Encode(format!(
            "decode split tensor paged attention buffer too small (q {}+{need_q}/{}, pt {}+{need_pages}/{}, partial {}+{}/{}, meta {}+{}/{})",
            q_byte_offset,
            q.len(),
            page_table_byte_offset,
            page_table.len(),
            partial_byte_offset,
            plan.partial_bytes,
            partial.len(),
            meta_byte_offset,
            plan.meta_bytes,
            meta.len(),
        )));
    }
    let params = TensorPrefillPagedAttnParams {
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
        splits: plan.splits as u32,
        chunk: plan.chunk as u32,
        scale: shape.scale,
        _pad: 0,
    };
    encoder.bind_at(0, q, q_byte_offset);
    encoder.bind(1, pool);
    encoder.bind_at(2, page_table, page_table_byte_offset);
    encoder.bind_at(3, partial, partial_byte_offset);
    encoder.bind_at(4, meta, meta_byte_offset);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(kernel, shape.kv_heads, plan.q_blocks * plan.splits, 32)?;
    Ok(plan)
}

/// Encode Apple10+ Metal 4 single-token (`tokens == 1`) `BQ = 16` GQA-shared
/// Split-KV paged causal tensor attention plus online base-2 softmax combine into `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_decode_tensor_paged_split(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_attention_decode_tensor_paged_split_at(
        encoder, layout, attn_layer, shape, q, 0, pool, page_table, 0, partial, meta, out, 0,
    )
}

/// Byte-offset variant of [`encode_attention_decode_tensor_paged_split`] for
/// multi-lane batched decode without extra buffer views.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_decode_tensor_paged_split_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
    out_byte_offset: usize,
) -> Result<(), GpuError> {
    let need_out = shape.tokens * shape.qheads * shape.head_dim * size_of::<f32>();
    if out_byte_offset + need_out > out.len() {
        return Err(GpuError::Encode(format!(
            "decode split tensor paged attention out buffer too small ({}+{need_out}/{})",
            out_byte_offset,
            out.len()
        )));
    }
    let plan = encode_attention_decode_tensor_paged_split_stage_at(
        encoder,
        layout,
        attn_layer,
        shape,
        q,
        q_byte_offset,
        pool,
        page_table,
        page_table_byte_offset,
        partial,
        0,
        meta,
        0,
    )?;
    encode_attention_tensor_split_combine_at(
        encoder,
        layout,
        attn_layer,
        shape,
        plan,
        partial,
        0,
        meta,
        0,
        out,
        out_byte_offset,
    )
}

/// Encode Apple10+ Metal 4 Split-KV `INT8` paged causal tensor FlashAttention
/// plus online base-2 softmax combine into `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_int8(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_attention_prefill_tensor_paged_split_int8_at(
        encoder, layout, attn_layer, shape, q, 0, pool, page_table, 0, partial, meta, out, 0,
    )
}

/// Byte-offset variant of [`encode_attention_prefill_tensor_paged_split_int8`]
/// for multi-lane batched Q/out/page-table slices without extra buffer views.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_int8_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
    out_byte_offset: usize,
) -> Result<(), GpuError> {
    if !supports_attention_prefill_tensor_paged_split_int8(layout, shape) {
        return Err(GpuError::Encode(format!(
            "unsupported split int8 tensor paged attention format={:?}",
            layout.format
        )));
    }
    encode_attention_prefill_tensor_paged_split_at(
        encoder,
        layout,
        attn_layer,
        shape,
        q,
        q_byte_offset,
        pool,
        page_table,
        page_table_byte_offset,
        partial,
        meta,
        out,
        out_byte_offset,
    )
}

/// Whether `layout` and `shape` satisfy the structural bounds for Apple10+
/// Metal 4 Split-KV paged tree-masked tensor FlashAttention (`Int8` or `Bf16` KV).
pub const fn supports_attention_prefill_tensor_paged_split_tree(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    supports_attention_prefill_tensor_paged_split(layout, shape)
        && shape.tokens <= super::TREE_ATTN_MAX_WIDTH
}

/// Whether `shape` should route speculative tree verify (`anc_masks`) to
/// Split-KV paged tensor attention (`Int8` or `Bf16` KV) instead of unsplit
/// `attention_multirow_paged_tree`.
pub const fn uses_attention_prefill_tensor_paged_split_tree(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    supports_attention_prefill_tensor_paged_split_tree(layout, shape)
        && uses_attention_prefill_tensor_paged_split(layout, shape)
}

/// Whether `layout` and `shape` satisfy the structural bounds for Apple10+
/// Metal 4 Split-KV `INT8` paged tree-masked tensor FlashAttention.
pub const fn supports_attention_prefill_tensor_paged_split_tree_int8(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    supports_attention_prefill_tensor_paged_split_int8(layout, shape)
        && shape.tokens <= super::TREE_ATTN_MAX_WIDTH
}

/// Whether `shape` should route speculative tree verify (`anc_masks`) to
/// Split-KV `INT8` paged tensor attention instead of unsplit
/// `attention_multirow_paged_tree`.
pub const fn uses_attention_prefill_tensor_paged_split_tree_int8(
    layout: crate::kv_pool::KvPoolLayout,
    shape: super::AttentionShape,
) -> bool {
    supports_attention_prefill_tensor_paged_split_tree_int8(layout, shape)
        && uses_attention_prefill_tensor_paged_split_int8(layout, shape)
}

enum TreeAncMasksArg<'a> {
    Slice(&'a [u32]),
    Buffer { buf: &'a Buffer, byte_offset: usize },
}

#[allow(clippy::too_many_arguments)]
fn encode_attention_prefill_tensor_paged_split_tree_stage_inner(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    anc_masks: TreeAncMasksArg<'_>,
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    partial_byte_offset: usize,
    meta: &Buffer,
    meta_byte_offset: usize,
) -> Result<TensorSplitAttnPlan, GpuError> {
    if !encoder.supports_w4a8_mxu() {
        return Err(GpuError::Encode(
            "split tree tensor paged attention requires Apple10+ Metal 4 MXU".to_string(),
        ));
    }
    if !supports_attention_prefill_tensor_paged_split_tree(layout, shape) {
        return Err(GpuError::Encode(format!(
            "unsupported split tree tensor paged attention shape: tokens={} (max {}) qheads={} kv_heads={} head_dim={} page_size={} format={:?}",
            shape.tokens,
            super::TREE_ATTN_MAX_WIDTH,
            shape.qheads,
            shape.kv_heads,
            shape.head_dim,
            layout.page_size,
            layout.format
        )));
    }
    let mask_params_opt = match anc_masks {
        TreeAncMasksArg::Slice(slice) => {
            if slice.len() != shape.tokens {
                return Err(GpuError::Encode(format!(
                    "split tree tensor paged attention anc_masks length {} != tokens {}",
                    slice.len(),
                    shape.tokens
                )));
            }
            let mut anc_params = TreeAncMasksParams {
                masks: [0u32; super::TREE_ATTN_MAX_WIDTH],
            };
            anc_params.masks[..slice.len()].copy_from_slice(slice);
            Some(anc_params)
        }
        TreeAncMasksArg::Buffer { buf, byte_offset } => {
            let need_masks = super::TREE_ATTN_MAX_WIDTH * size_of::<u32>();
            if !byte_offset.is_multiple_of(16) || byte_offset + need_masks > buf.len() {
                return Err(GpuError::Encode(format!(
                    "split tree tensor paged attention anc_masks buffer invalid ({byte_offset}+{need_masks}/{})",
                    buf.len()
                )));
            }
            None
        }
    };

    let plan = tensor_split_attn_plan(layout, shape)?;
    let tile = default_tensor_split_query_tile(layout, shape);
    let (kernel, threads) = match (layout.format, shape.head_dim, tile) {
        (crate::kv_pool::KvFormat::Int8, 128, _) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD128_INT8_KERNEL,
            prefill_attn_tensor_threads(shape),
        ),
        (crate::kv_pool::KvFormat::Int8, 256, TensorSplitQueryTile::Bq32) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ32_HD256_INT8_KERNEL,
            tile.threads_hd256(),
        ),
        (crate::kv_pool::KvFormat::Int8, 256, TensorSplitQueryTile::Bq48) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ48_HD256_INT8_KERNEL,
            tile.threads_hd256(),
        ),
        (crate::kv_pool::KvFormat::Int8, 256, TensorSplitQueryTile::Bq64) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD256_INT8_KERNEL,
            tile.threads_hd256(),
        ),
        (crate::kv_pool::KvFormat::Bf16, 128, _) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD128_BF16_KERNEL,
            prefill_attn_tensor_threads(shape),
        ),
        (crate::kv_pool::KvFormat::Bf16, 256, TensorSplitQueryTile::Bq32) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ32_HD256_BF16_KERNEL,
            tile.threads_hd256(),
        ),
        (crate::kv_pool::KvFormat::Bf16, 256, TensorSplitQueryTile::Bq48) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ48_HD256_BF16_KERNEL,
            tile.threads_hd256(),
        ),
        (crate::kv_pool::KvFormat::Bf16, 256, TensorSplitQueryTile::Bq64) => (
            ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD256_BF16_KERNEL,
            tile.threads_hd256(),
        ),
        _ => unreachable!("checked by supports_attention_prefill_tensor_paged_split_tree"),
    };
    let need_q = shape.tokens * shape.qheads * shape.head_dim * size_of::<f32>();
    let total_kv = shape.offset + shape.tokens;
    let need_pages = total_kv.div_ceil(layout.page_size) * size_of::<u32>();
    if !partial_byte_offset.is_multiple_of(16)
        || !meta_byte_offset.is_multiple_of(16)
        || q_byte_offset + need_q > q.len()
        || page_table_byte_offset + need_pages > page_table.len()
        || partial_byte_offset + plan.partial_bytes > partial.len()
        || meta_byte_offset + plan.meta_bytes > meta.len()
    {
        return Err(GpuError::Encode(format!(
            "split int8 tree tensor paged attention buffer too small (q {}+{need_q}/{}, pt {}+{need_pages}/{}, partial {}+{}/{}, meta {}+{}/{})",
            q_byte_offset,
            q.len(),
            page_table_byte_offset,
            page_table.len(),
            partial_byte_offset,
            plan.partial_bytes,
            partial.len(),
            meta_byte_offset,
            plan.meta_bytes,
            meta.len(),
        )));
    }
    let params = TensorPrefillPagedAttnParams {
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
        splits: plan.splits as u32,
        chunk: plan.chunk as u32,
        scale: shape.scale,
        _pad: 0,
    };
    encoder.bind_at(0, q, q_byte_offset);
    encoder.bind(1, pool);
    encoder.bind_at(2, page_table, page_table_byte_offset);
    encoder.bind_at(3, partial, partial_byte_offset);
    encoder.bind_at(4, meta, meta_byte_offset);
    encoder.set_bytes(5, params.as_bytes());
    match (anc_masks, mask_params_opt) {
        (TreeAncMasksArg::Slice(_), Some(mask_params)) => {
            encoder.set_bytes(6, mask_params.as_bytes());
        }
        (TreeAncMasksArg::Buffer { buf, byte_offset }, None) => {
            encoder.bind_at(6, buf, byte_offset);
        }
        _ => unreachable!(),
    }
    encoder.dispatch_threadgroups(kernel, shape.kv_heads, plan.q_blocks * plan.splits, threads)?;
    Ok(plan)
}

/// Encode ONLY the Split-KV partial scan stage of [`encode_attention_prefill_tensor_paged_split_tree_at`]
/// into `(partial + partial_byte_offset, meta + meta_byte_offset)` so multi-lane callers can issue
/// all lanes' tree Split-KV scans back-to-back without buffer-hazard barriers before combining.
/// Supports both `Int8` and `Bf16` paged KV pools.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_tree_stage_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    anc_masks: &[u32],
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    partial_byte_offset: usize,
    meta: &Buffer,
    meta_byte_offset: usize,
) -> Result<TensorSplitAttnPlan, GpuError> {
    encode_attention_prefill_tensor_paged_split_tree_stage_inner(
        encoder,
        layout,
        attn_layer,
        shape,
        TreeAncMasksArg::Slice(anc_masks),
        q,
        q_byte_offset,
        pool,
        page_table,
        page_table_byte_offset,
        partial,
        partial_byte_offset,
        meta,
        meta_byte_offset,
    )
}

/// GPU-buffer-backed variant of [`encode_attention_prefill_tensor_paged_split_tree_stage_at`]
/// reading `anc_masks[0..16]` directly from `(anc_masks_buf + anc_masks_byte_offset)` without
/// CPU readback between `draft_select_tree_gpu` and target tree attention.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_tree_stage_from_buf_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    anc_masks_buf: &Buffer,
    anc_masks_byte_offset: usize,
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    partial_byte_offset: usize,
    meta: &Buffer,
    meta_byte_offset: usize,
) -> Result<TensorSplitAttnPlan, GpuError> {
    encode_attention_prefill_tensor_paged_split_tree_stage_inner(
        encoder,
        layout,
        attn_layer,
        shape,
        TreeAncMasksArg::Buffer {
            buf: anc_masks_buf,
            byte_offset: anc_masks_byte_offset,
        },
        q,
        q_byte_offset,
        pool,
        page_table,
        page_table_byte_offset,
        partial,
        partial_byte_offset,
        meta,
        meta_byte_offset,
    )
}

/// Borrowed GPU buffers for [`encode_pack_gpu_tree_verify_inputs`].
#[derive(Clone, Copy)]
pub struct PackGpuTreeVerifyBuffers<'a> {
    pub verify_tokens: &'a Buffer,
    pub verify_parent: &'a Buffer,
    pub verify_depths: &'a Buffer,
    pub verify_anc_masks: &'a Buffer,
    pub verify_width: &'a Buffer,
    pub packed_tokens: &'a Buffer,
    pub parent_out: &'a Buffer,
    pub conv_idx_out: &'a Buffer,
    pub batch_lanes_out: &'a Buffer,
}

/// Encode `pack_gpu_tree_verify_inputs` (`1` simdgroup = `32` threads per lane)
/// to convert `draft_select_tree_gpu` outputs directly into contiguous token
/// IDs, per-lane parent/conv1d gather indices, and in-place `PagedBatchLaneDesc`
/// `depths`/`ancestor_masks` with zero host readback.
pub fn encode_pack_gpu_tree_verify_inputs(
    encoder: &Encoder<'_>,
    lanes: usize,
    total_rows: usize,
    conv_k: usize,
    conv_stride_elems: usize,
    batch_lane_stride_words: usize,
    buffers: PackGpuTreeVerifyBuffers<'_>,
) -> Result<(), GpuError> {
    if !encoder.supports_w4a8_mxu() {
        return Err(GpuError::Encode(
            "pack_gpu_tree_verify_inputs requires Apple10+ Metal 4 pipeline".to_string(),
        ));
    }
    if lanes == 0 {
        return Err(GpuError::Encode(
            "pack_gpu_tree_verify_inputs requires lanes >= 1".to_string(),
        ));
    }
    let max_w = super::draft_select_tree::DRAFT_SELECT_MAX_WIDTH;
    if conv_k > 0 && conv_stride_elems < max_w * conv_k {
        return Err(GpuError::Encode(format!(
            "pack_gpu_tree_verify_inputs conv_stride_elems {conv_stride_elems} < {}",
            max_w * conv_k
        )));
    }
    if batch_lane_stride_words < crate::kv_pool::PagedBatchLaneDesc::WORDS {
        return Err(GpuError::Encode(format!(
            "pack_gpu_tree_verify_inputs batch_lane_stride_words {batch_lane_stride_words} < {}",
            crate::kv_pool::PagedBatchLaneDesc::WORDS
        )));
    }
    let need_tree = lanes * max_w * size_of::<u32>();
    let need_width = lanes * size_of::<u32>();
    let need_packed = total_rows * size_of::<u32>();
    let need_conv = if conv_k > 0 {
        lanes * conv_stride_elems * size_of::<i32>()
    } else {
        0
    };
    let need_batch_lanes = lanes * batch_lane_stride_words * size_of::<u32>();
    if buffers.verify_tokens.len() < need_tree
        || buffers.verify_parent.len() < need_tree
        || buffers.verify_depths.len() < need_tree
        || buffers.verify_anc_masks.len() < need_tree
        || buffers.verify_width.len() < need_width
        || buffers.packed_tokens.len() < need_packed
        || buffers.parent_out.len() < need_tree
        || buffers.conv_idx_out.len() < need_conv
        || buffers.batch_lanes_out.len() < need_batch_lanes
    {
        return Err(GpuError::Encode(
            "pack_gpu_tree_verify_inputs buffer too small".to_string(),
        ));
    }

    encoder.bind(0, buffers.verify_tokens);
    encoder.bind(1, buffers.verify_parent);
    encoder.bind(2, buffers.verify_depths);
    encoder.bind(3, buffers.verify_anc_masks);
    encoder.bind(4, buffers.verify_width);
    encoder.bind(5, buffers.packed_tokens);
    encoder.bind(6, buffers.parent_out);
    encoder.bind(7, buffers.conv_idx_out);
    encoder.bind(8, buffers.batch_lanes_out);
    encoder.set_u32x4(
        9,
        [
            lanes as u32,
            conv_k as u32,
            conv_stride_elems as u32,
            batch_lane_stride_words as u32,
        ],
    );
    encoder.dispatch_threadgroups(PACK_GPU_TREE_VERIFY_INPUTS_KERNEL, lanes, 1, 32)
}

/// `Int8`-only compatibility alias for [`encode_attention_prefill_tensor_paged_split_tree_stage_at`].
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_tree_int8_stage_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    anc_masks: &[u32],
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    partial_byte_offset: usize,
    meta: &Buffer,
    meta_byte_offset: usize,
) -> Result<TensorSplitAttnPlan, GpuError> {
    if !supports_attention_prefill_tensor_paged_split_tree_int8(layout, shape) {
        return Err(GpuError::Encode(format!(
            "unsupported split int8 tree tensor paged attention format={:?}",
            layout.format
        )));
    }
    encode_attention_prefill_tensor_paged_split_tree_stage_at(
        encoder,
        layout,
        attn_layer,
        shape,
        anc_masks,
        q,
        q_byte_offset,
        pool,
        page_table,
        page_table_byte_offset,
        partial,
        partial_byte_offset,
        meta,
        meta_byte_offset,
    )
}

/// Encode Apple10+ Metal 4 Split-KV paged tree-masked tensor FlashAttention
/// (`Int8` or `Bf16` KV, `anc_masks`) plus online base-2 softmax combine into `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_tree(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    anc_masks: &[u32],
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_attention_prefill_tensor_paged_split_tree_at(
        encoder, layout, attn_layer, shape, anc_masks, q, 0, pool, page_table, 0, partial, meta,
        out, 0,
    )
}

/// Byte-offset variant of [`encode_attention_prefill_tensor_paged_split_tree`]
/// for multi-lane batched tree verify without extra buffer views.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_tree_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    anc_masks: &[u32],
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
    out_byte_offset: usize,
) -> Result<(), GpuError> {
    let need_out = shape.tokens * shape.qheads * shape.head_dim * size_of::<f32>();
    if out_byte_offset + need_out > out.len() {
        return Err(GpuError::Encode(format!(
            "split tree tensor paged attention out buffer too small ({}+{need_out}/{})",
            out_byte_offset,
            out.len()
        )));
    }
    let plan = encode_attention_prefill_tensor_paged_split_tree_stage_at(
        encoder,
        layout,
        attn_layer,
        shape,
        anc_masks,
        q,
        q_byte_offset,
        pool,
        page_table,
        page_table_byte_offset,
        partial,
        0,
        meta,
        0,
    )?;
    encode_attention_tensor_split_combine_at(
        encoder,
        layout,
        attn_layer,
        shape,
        plan,
        partial,
        0,
        meta,
        0,
        out,
        out_byte_offset,
    )
}

/// Encode Apple10+ Metal 4 Split-KV `INT8` paged tree-masked tensor
/// FlashAttention (`anc_masks`) plus online base-2 softmax combine into `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_tree_int8(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    anc_masks: &[u32],
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    encode_attention_prefill_tensor_paged_split_tree_int8_at(
        encoder, layout, attn_layer, shape, anc_masks, q, 0, pool, page_table, 0, partial, meta,
        out, 0,
    )
}

/// Byte-offset variant of [`encode_attention_prefill_tensor_paged_split_tree_int8`]
/// for multi-lane batched tree verify without extra buffer views.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_prefill_tensor_paged_split_tree_int8_at(
    encoder: &Encoder<'_>,
    layout: crate::kv_pool::KvPoolLayout,
    attn_layer: usize,
    shape: super::AttentionShape,
    anc_masks: &[u32],
    q: &Buffer,
    q_byte_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    page_table_byte_offset: usize,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
    out_byte_offset: usize,
) -> Result<(), GpuError> {
    if !supports_attention_prefill_tensor_paged_split_tree_int8(layout, shape) {
        return Err(GpuError::Encode(format!(
            "unsupported split int8 tree tensor paged attention format={:?}",
            layout.format
        )));
    }
    encode_attention_prefill_tensor_paged_split_tree_at(
        encoder,
        layout,
        attn_layer,
        shape,
        anc_masks,
        q,
        q_byte_offset,
        pool,
        page_table,
        page_table_byte_offset,
        partial,
        meta,
        out,
        out_byte_offset,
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
        && shape.key_heads < super::GDN_TILED_KV_FLAG as usize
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
        super::encode_gdn_key_heads(shape.key_heads, shape.tiled_kv_heads),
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

/// Like [`encode_normalize_qk_warp`], also serving single-row (`tokens >= 1`) dispatches.
pub fn encode_normalize_qk_warp_any_rows(
    encoder: &Encoder<'_>,
    conv_out: &Buffer,
    tokens: usize,
    key_heads: usize,
    key_dim: usize,
    row_stride: usize,
    k_elem_offset: usize,
) -> Result<bool, GpuError> {
    if tokens == 0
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

/// Like [`encode_qgate_split_qknorm_f32`], also serving single-row (`rows >= 1`) decode.
#[allow(clippy::too_many_arguments)]
pub fn encode_qgate_split_qknorm_any_rows_f32(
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
    if rows == 0 {
        return Ok(true);
    }
    if num_q_heads == 0
        || num_kv_heads == 0
        || !matches!(head_dim, 128 | 256)
        || !qg_in.span.start().is_multiple_of(16)
        || !k_inout.span.start().is_multiple_of(16)
        || !q_norm.span.start().is_multiple_of(16)
        || !k_norm.span.start().is_multiple_of(16)
        || !q_out.span.start().is_multiple_of(16)
        || !gate_out.span.start().is_multiple_of(16)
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
            "qgate_split_qknorm_any_rows_f32 buffer too small".into(),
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
    encoder.set_u32x2(8, [0u32, 0u32]);
    encoder.set_f32(9, 1.0f32);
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
    encode_gdn_bf16_deferred_prep_at(
        encoder,
        pending_tokens,
        tokens,
        conv_dim,
        z_cols,
        num_v_heads,
        num_k_heads,
        k_head_dim,
        qzba_bf16,
        0,
        pending_qkv,
        conv_weight,
        conv_idx,
        a_log,
        dt_bias,
        conv_in_out,
        conv_out,
        conv_state,
        z_out,
        0,
        g_out,
        beta_out,
    )
}

/// Byte-offset variant of [`encode_gdn_bf16_deferred_prep`] for multi-lane speculative verify.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_bf16_deferred_prep_at(
    encoder: &Encoder<'_>,
    pending_tokens: usize,
    tokens: usize,
    conv_dim: usize,
    z_cols: usize,
    num_v_heads: usize,
    num_k_heads: usize,
    k_head_dim: usize,
    qzba_bf16: &Buffer,
    qzba_byte_offset: usize,
    pending_qkv: &Buffer,
    conv_weight: &Buffer,
    conv_idx: Option<&Buffer>,
    a_log: &Buffer,
    dt_bias: &Buffer,
    conv_in_out: &Buffer,
    conv_out: &Buffer,
    conv_state: &Buffer,
    z_out: &Buffer,
    z_out_byte_offset: usize,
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
        || !qzba_byte_offset.is_multiple_of(8)
        || !z_out_byte_offset.is_multiple_of(16)
        || !encoder.supports_w4a8_mxu()
        || encoder
            .device()
            .max_threads_per_threadgroup(GDN_BF16_DEFERRED_PREP_KERNEL)
            .is_none()
    {
        return Ok(false);
    }
    if qzba_byte_offset + tokens * row_stride * 2 > qzba_bf16.len()
        || (pending_tokens > 0 && pending_qkv.len() < pending_tokens * conv_dim * 4)
        || conv_weight.len() < conv_dim * 4 * 2
        || a_log.len() < num_v_heads * 4
        || dt_bias.len() < num_v_heads * 4
        || conv_in_out.len() < tokens * conv_dim * 4
        || conv_out.len() < tokens * conv_dim * 4
        || conv_state.len() < 3 * conv_dim * 4
        || z_out_byte_offset + tokens * z_cols * 4 > z_out.len()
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

    encoder.bind_at(0, qzba_bf16, qzba_byte_offset);
    encoder.bind(1, pending_qkv);
    encoder.bind(2, conv_weight);
    encoder.bind(3, idx_buf);
    encoder.bind(4, a_log);
    encoder.bind(5, dt_bias);
    encoder.bind(6, conv_in_out);
    encoder.bind(7, conv_out);
    encoder.bind(8, conv_state);
    encoder.bind_at(9, z_out, z_out_byte_offset);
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
    encode_gdn_bf16_deferred_prep_zskip_at(
        encoder,
        pending_tokens,
        tokens,
        conv_dim,
        z_cols,
        num_v_heads,
        num_k_heads,
        k_head_dim,
        qzba_bf16,
        0,
        pending_qkv,
        conv_weight,
        conv_idx,
        a_log,
        dt_bias,
        conv_in_out,
        conv_out,
        conv_state,
        g_out,
        beta_out,
    )
}

/// Byte-offset variant of [`encode_gdn_bf16_deferred_prep_zskip`] for multi-lane speculative verify.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_bf16_deferred_prep_zskip_at(
    encoder: &Encoder<'_>,
    pending_tokens: usize,
    tokens: usize,
    conv_dim: usize,
    z_cols: usize,
    num_v_heads: usize,
    num_k_heads: usize,
    k_head_dim: usize,
    qzba_bf16: &Buffer,
    qzba_byte_offset: usize,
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
        || !qzba_byte_offset.is_multiple_of(8)
        || !encoder.supports_w4a8_mxu()
        || encoder
            .device()
            .max_threads_per_threadgroup(GDN_BF16_DEFERRED_PREP_KERNEL)
            .is_none()
    {
        return Ok(false);
    }
    if qzba_byte_offset + tokens * row_stride * 2 > qzba_bf16.len()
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

    encoder.bind_at(0, qzba_bf16, qzba_byte_offset);
    encoder.bind(1, pending_qkv);
    encoder.bind(2, conv_weight);
    encoder.bind(3, idx_buf);
    encoder.bind(4, a_log);
    encoder.bind(5, dt_bias);
    encoder.bind(6, conv_in_out);
    encoder.bind(7, conv_out);
    encoder.bind(8, conv_state);
    encoder.bind_at(9, qzba_bf16, qzba_byte_offset);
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

// ===========================================================================
// Planar 64-Col Q6G64 / Q8G64 Repacking, W8A8 INT8 Prefill, and Sibling Fusion
// (`nn_linear_tensor.metal`)
// ===========================================================================

/// Output column tile granularity (`64` columns) of planar `Q6G64` and `Q8G64` weights.
pub const PLANAR_TILE_COLS: usize = 64;

/// Byte alignment (`256` bytes) between sub-planes inside a single planar weight buffer.
pub const PLANAR_SECTION_ALIGNMENT: usize = 256;

pub const F16_TO_I8_G64_KERNEL: &str = "f16_to_i8_g64";
pub const Q5_REPACK_PLANAR_G64_KERNEL: &str = "q5_repack_planar_g64";
pub const Q6_REPACK_PLANAR_G64_KERNEL: &str = "q6_repack_planar_g64";
pub const Q8_REPACK_PLANAR_G64_KERNEL: &str = "q8_repack_planar_g64";

pub const Q6_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL: &str = "q6_planar_matmul_tensor_bf16a_m128";
pub const Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL: &str =
    "q6_planar_matmul_tensor_bf16a_bf16_m128";
pub const Q6_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL: &str = "q6_planar_matmul_tensor_bf16a_m64";
pub const Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL: &str =
    "q6_planar_matmul_tensor_bf16a_bf16_m64";
pub const Q6_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL: &str = "q6_planar_matmul_tensor_f16a_m128";
pub const Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL: &str =
    "q6_planar_matmul_tensor_f16a_bf16_m128";
pub const Q6_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL: &str = "q6_planar_matmul_tensor_f16a_m64";
pub const Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL: &str =
    "q6_planar_matmul_tensor_f16a_bf16_m64";
pub const Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL: &str = "q6_planar_matmul_tensor_f16a_sk4_r8";
pub const Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL: &str = "q6_planar_matmul_tensor_f16a_sk8_r8";
pub const Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL: &str =
    "q6_planar_matmul_tensor_f16a_sk4_m16";
pub const Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL: &str =
    "q6_planar_matmul_tensor_f16a_sk8_m16";
pub const Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL: &str =
    "q6_planar_matmul_tensor_f16a_sk4_r32";
pub const Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL: &str =
    "q6_planar_matmul_tensor_f16a_sk8_r32";
pub const Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL: &str =
    "q6_planar_matmul_tensor_f16a_bf16_sk8_m16";
pub const Q6_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL: &str =
    "q6_planar_matmul_tensor_bf16a_sk8_m16";
pub const Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL: &str =
    "q6_planar_matmul_tensor_bf16a_bf16_sk8_m16";

pub const Q8_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL: &str = "q8_planar_matmul_tensor_bf16a_m128";
pub const Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL: &str =
    "q8_planar_matmul_tensor_bf16a_bf16_m128";
pub const Q8_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL: &str = "q8_planar_matmul_tensor_bf16a_m64";
pub const Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL: &str =
    "q8_planar_matmul_tensor_bf16a_bf16_m64";
pub const Q8_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL: &str = "q8_planar_matmul_tensor_f16a_m128";
pub const Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL: &str =
    "q8_planar_matmul_tensor_f16a_bf16_m128";
pub const Q8_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL: &str = "q8_planar_matmul_tensor_f16a_m64";
pub const Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL: &str =
    "q8_planar_matmul_tensor_f16a_bf16_m64";
pub const Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL: &str = "q8_planar_matmul_tensor_f16a_sk4_r8";
pub const Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL: &str = "q8_planar_matmul_tensor_f16a_sk8_r8";
pub const Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL: &str =
    "q8_planar_matmul_tensor_f16a_sk4_m16";
pub const Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL: &str =
    "q8_planar_matmul_tensor_f16a_sk8_m16";
pub const Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL: &str =
    "q8_planar_matmul_tensor_f16a_sk4_r32";
pub const Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL: &str =
    "q8_planar_matmul_tensor_f16a_sk8_r32";
pub const Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL: &str =
    "q8_planar_matmul_tensor_f16a_bf16_sk8_m16";
pub const Q8_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL: &str =
    "q8_planar_matmul_tensor_bf16a_sk8_m16";
pub const Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL: &str =
    "q8_planar_matmul_tensor_bf16a_bf16_sk8_m16";

pub const Q5_MATMUL_TENSOR_W5A8_KERNEL: &str = "q5_matmul_tensor_w5a8";
pub const Q5_MATMUL_TENSOR_W5A8_BF16_KERNEL: &str = "q5_matmul_tensor_w5a8_bf16";
pub const Q5_MATMUL_TENSOR_W5A8_M64_KERNEL: &str = "q5_matmul_tensor_w5a8_m64";
pub const Q5_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL: &str = "q5_matmul_tensor_w5a8_bf16_m64";

pub const Q5_PLANAR_MATMUL_TENSOR_W5A8_KERNEL: &str = "q5_planar_matmul_tensor_w5a8";
pub const Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_KERNEL: &str = "q5_planar_matmul_tensor_w5a8_bf16";
pub const Q5_PLANAR_MATMUL_TENSOR_W5A8_M64_KERNEL: &str = "q5_planar_matmul_tensor_w5a8_m64";
pub const Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL: &str =
    "q5_planar_matmul_tensor_w5a8_bf16_m64";

pub const Q8_MATMUL_TENSOR_W8A8_KERNEL: &str = "q8_matmul_tensor_w8a8";
pub const Q8_MATMUL_TENSOR_W8A8_BF16_KERNEL: &str = "q8_matmul_tensor_w8a8_bf16";
pub const Q8_MATMUL_TENSOR_W8A8_M64_KERNEL: &str = "q8_matmul_tensor_w8a8_m64";
pub const Q8_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL: &str = "q8_matmul_tensor_w8a8_bf16_m64";

pub const Q8_PLANAR_MATMUL_TENSOR_W8A8_KERNEL: &str = "q8_planar_matmul_tensor_w8a8";
pub const Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_KERNEL: &str = "q8_planar_matmul_tensor_w8a8_bf16";
pub const Q8_PLANAR_MATMUL_TENSOR_W8A8_M64_KERNEL: &str = "q8_planar_matmul_tensor_w8a8_m64";
pub const Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL: &str =
    "q8_planar_matmul_tensor_w8a8_bf16_m64";

pub const Q6_PLANAR_MATMUL_TENSOR_W6A8_KERNEL: &str = "q6_planar_matmul_tensor_w6a8";
pub const Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_KERNEL: &str = "q6_planar_matmul_tensor_w6a8_bf16";
pub const Q6_PLANAR_MATMUL_TENSOR_W6A8_M64_KERNEL: &str = "q6_planar_matmul_tensor_w6a8_m64";
pub const Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_M64_KERNEL: &str =
    "q6_planar_matmul_tensor_w6a8_bf16_m64";

pub const PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M128_KERNEL: &str =
    "planar_sibling_matmul_tensor_bf16a_m128";
pub const PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL: &str =
    "planar_sibling_matmul_tensor_bf16a_bf16_m128";
pub const PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL: &str =
    "planar_sibling_matmul_tensor_bf16a_m64";
pub const PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL: &str =
    "planar_sibling_matmul_tensor_bf16a_bf16_m64";
pub const PLANAR_SIBLING_MATMUL_TENSOR_F16A_M128_KERNEL: &str =
    "planar_sibling_matmul_tensor_f16a_m128";
pub const PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M128_KERNEL: &str =
    "planar_sibling_matmul_tensor_f16a_bf16_m128";
pub const PLANAR_SIBLING_MATMUL_TENSOR_F16A_M64_KERNEL: &str =
    "planar_sibling_matmul_tensor_f16a_m64";
pub const PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M64_KERNEL: &str =
    "planar_sibling_matmul_tensor_f16a_bf16_m64";
pub const PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL: &str =
    "planar_sibling_matmul_tensor_f16a_sk4_r8";
pub const PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL: &str =
    "planar_sibling_matmul_tensor_f16a_sk8_r8";
pub const PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL: &str =
    "planar_sibling_matmul_tensor_f16a_sk4_m16";
pub const PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL: &str =
    "planar_sibling_matmul_tensor_f16a_sk8_m16";
pub const PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL: &str =
    "planar_sibling_matmul_tensor_f16a_sk4_r32";
pub const PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R32_KERNEL: &str =
    "planar_sibling_matmul_tensor_f16a_sk8_r32";
pub const PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL: &str =
    "planar_sibling_matmul_tensor_f16a_bf16_sk8_m16";
pub const PLANAR_SIBLING_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL: &str =
    "planar_sibling_matmul_tensor_bf16a_sk8_m16";
pub const PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL: &str =
    "planar_sibling_matmul_tensor_bf16a_bf16_sk8_m16";

pub const PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_M64_KERNEL: &str =
    "planar_gate_up_swiglu_tensor_bf16a_m64";
pub const PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_BF16_M64_KERNEL: &str =
    "planar_gate_up_swiglu_tensor_bf16a_bf16_m64";
pub const PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_M64_KERNEL: &str =
    "planar_gate_up_swiglu_tensor_f16a_m64";
pub const PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_BF16_M64_KERNEL: &str =
    "planar_gate_up_swiglu_tensor_f16a_bf16_m64";

pub const BF16_REPACK_PLANAR_G64_KERNEL: &str = "bf16_repack_planar_g64";
pub const BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL: &str =
    "bf16_planar_matmul_tensor_f16a_sk8_r8";
pub const BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL: &str =
    "bf16_planar_matmul_tensor_f16a_sk8_m16";
pub const BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL: &str =
    "bf16_planar_matmul_tensor_f16a_sk8_r32";
pub const BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL: &str =
    "bf16_planar_matmul_tensor_f16a_sk4_r8";
pub const BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL: &str =
    "bf16_planar_matmul_tensor_f16a_sk4_m16";
pub const BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL: &str =
    "bf16_planar_matmul_tensor_f16a_sk4_r32";
pub const BF16_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL: &str =
    "bf16_planar_matmul_tensor_f16a_bf16_sk8_m16";
pub const BF16_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL: &str =
    "bf16_planar_matmul_tensor_bf16a_sk8_m16";
pub const BF16_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL: &str =
    "bf16_planar_matmul_tensor_bf16a_bf16_sk8_m16";
pub const BF16_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL: &str =
    "bf16_planar_matmul_tensor_bf16a_m128";
pub const BF16_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL: &str =
    "bf16_planar_matmul_tensor_bf16a_bf16_m128";
pub const BF16_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL: &str = "bf16_planar_matmul_tensor_bf16a_m64";
pub const BF16_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL: &str =
    "bf16_planar_matmul_tensor_bf16a_bf16_m64";
pub const BF16_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL: &str = "bf16_planar_matmul_tensor_f16a_m128";
pub const BF16_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL: &str =
    "bf16_planar_matmul_tensor_f16a_bf16_m128";
pub const BF16_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL: &str = "bf16_planar_matmul_tensor_f16a_m64";
pub const BF16_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL: &str =
    "bf16_planar_matmul_tensor_f16a_bf16_m64";
pub const BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL: &str =
    "bf16_planar_sibling_matmul_tensor_f16a_sk4_r8";
pub const BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL: &str =
    "bf16_planar_sibling_matmul_tensor_f16a_sk4_m16";
pub const BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL: &str =
    "bf16_planar_sibling_matmul_tensor_f16a_sk4_r32";
pub const BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL: &str =
    "bf16_planar_sibling_matmul_tensor_f16a_sk8_r8";
pub const BF16_PLANAR_GEMV_R1_F32_KERNEL: &str = "bf16_planar_gemv_r1_f32";
pub const BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL: &str = "bf16_planar_sibling_gemv_r1_f32";
pub const BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_M16_TO_F16_KERNEL: &str =
    "bf16_planar_gate_up_swiglu_gated_tensor_f16a_sk8_m16_to_f16";
pub const BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_R32_TO_F16_KERNEL: &str =
    "bf16_planar_gate_up_swiglu_gated_tensor_f16a_sk8_r32_to_f16";
pub const HC_UP_GATED_MIX_PLANAR_Q8_R8_KERNEL: &str = "hc_up_gated_mix_planar_q8_r8";
pub const Q8_PLANAR_HC_DOWN_SILU_INJECT_TENSOR_R8_SK8_KERNEL: &str =
    "q8_planar_hc_down_silu_inject_tensor_r8_sk8";

/// All Metal 4 planar `Q6G64`/`Q8G64`, `W8A8`, and sibling fusion kernels in `nn_linear_tensor.metal`.
pub const PLANAR_W8A8_TENSOR_KERNELS: &[&str] = &[
    super::F32_TO_I8_G64_KERNEL,
    super::BF16_TO_I8_G64_KERNEL,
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
    Q5_MATMUL_TENSOR_W5A8_KERNEL,
    Q5_MATMUL_TENSOR_W5A8_BF16_KERNEL,
    Q5_MATMUL_TENSOR_W5A8_M64_KERNEL,
    Q5_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL,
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
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL,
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
    BF16_REPACK_PLANAR_G64_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL,
    BF16_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL,
    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
    BF16_PLANAR_GEMV_R1_F32_KERNEL,
    BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL,
    BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_M16_TO_F16_KERNEL,
    BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_R32_TO_F16_KERNEL,
    HC_UP_GATED_MIX_PLANAR_Q8_R8_KERNEL,
    Q8_PLANAR_HC_DOWN_SILU_INJECT_TENSOR_R8_SK8_KERNEL,
];

const fn align_up_checked(val: usize, align: usize) -> Option<usize> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

/// Byte offsets and section sizes of a single-buffer [`PlanarQ5Weight`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanarQ5Layout {
    pub out_features: usize,
    pub in_features: usize,
    pub n_tiles: usize,
    pub k_groups: usize,
    pub lo_offset: usize,
    pub lo_bytes: usize,
    pub hi_offset: usize,
    pub hi_bytes: usize,
    pub meta_offset: usize,
    pub meta_bytes: usize,
    pub total_bytes: usize,
}

/// Compute the 256-byte-aligned single-buffer layout for a 64-col planar `Q5G64` matrix.
///
/// Exact byte parity with row-major `Q5G64`: `2048 B` (`plane_lo`) + `512 B` (`plane_hi`)
/// + `256 B` (`meta`) = `2816 B / 4096 weights = 0.6875 B/weight` (`0.0%` bloat).
pub fn planar_q5_layout(
    out_features: usize,
    in_features: usize,
) -> Result<PlanarQ5Layout, GpuError> {
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "planar_q5_layout requires non-zero out_features and {Q4_GROUP}-aligned in_features (got out={out_features}, in={in_features})"
        )));
    }
    let n_tiles = out_features.div_ceil(PLANAR_TILE_COLS);
    let k_groups = in_features / Q4_GROUP;
    let tile_groups = n_tiles
        .checked_mul(k_groups)
        .ok_or_else(|| GpuError::Encode("planar_q5_layout tile_groups overflow".into()))?;
    // plane_lo: [n_tiles * 2 (sub_tile), k_groups, 2 (hk), 32 (lane)] of uint4 (16 B) = 2048 B / tile-group
    let lo_bytes = tile_groups
        .checked_mul(2 * 2 * 32 * 16)
        .ok_or_else(|| GpuError::Encode("planar_q5_layout lo_bytes overflow".into()))?;
    let hi_offset = align_up_checked(lo_bytes, PLANAR_SECTION_ALIGNMENT)
        .ok_or_else(|| GpuError::Encode("planar_q5_layout hi_offset overflow".into()))?;
    // plane_hi: [n_tiles * 2 (sub_tile), k_groups, 2 (hk), 32 (lane)] of uint (4 B) = 512 B / tile-group
    let hi_bytes = tile_groups
        .checked_mul(2 * 2 * 32 * 4)
        .ok_or_else(|| GpuError::Encode("planar_q5_layout hi_bytes overflow".into()))?;
    let meta_offset = hi_offset
        .checked_add(hi_bytes)
        .and_then(|end| align_up_checked(end, PLANAR_SECTION_ALIGNMENT))
        .ok_or_else(|| GpuError::Encode("planar_q5_layout meta_offset overflow".into()))?;
    // meta: [n_tiles * 2 (sub_tile), k_groups, 32] of uint32 (4 B) = 256 B / tile-group
    let meta_bytes = tile_groups
        .checked_mul(PLANAR_TILE_COLS * 4)
        .ok_or_else(|| GpuError::Encode("planar_q5_layout meta_bytes overflow".into()))?;
    let total_bytes = meta_offset
        .checked_add(meta_bytes)
        .ok_or_else(|| GpuError::Encode("planar_q5_layout total_bytes overflow".into()))?;
    Ok(PlanarQ5Layout {
        out_features,
        in_features,
        n_tiles,
        k_groups,
        lo_offset: 0,
        lo_bytes,
        hi_offset,
        hi_bytes,
        meta_offset,
        meta_bytes,
        total_bytes,
    })
}

/// Coalesced 64-column planar `Q5G64` GPU weight tensor (`plane_lo`, `plane_hi`, and packed `(scale, bias)` `meta`).
#[derive(Clone)]
pub struct PlanarQ5Weight {
    pub storage: Buffer,
    pub lo_offset: usize,
    pub hi_offset: usize,
    pub meta_offset: usize,
    pub out_features: usize,
    pub in_features: usize,
}

impl std::fmt::Debug for PlanarQ5Weight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanarQ5Weight")
            .field("out_features", &self.out_features)
            .field("in_features", &self.in_features)
            .field("storage_bytes", &self.storage.len())
            .field("lo_offset", &self.lo_offset)
            .field("hi_offset", &self.hi_offset)
            .field("meta_offset", &self.meta_offset)
            .finish()
    }
}

impl PlanarQ5Weight {
    /// Construct and validate a [`PlanarQ5Weight`] over `storage`.
    pub fn new(
        storage: Buffer,
        lo_offset: usize,
        hi_offset: usize,
        meta_offset: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, GpuError> {
        let w = Self {
            storage,
            lo_offset,
            hi_offset,
            meta_offset,
            out_features,
            in_features,
        };
        w.validate()?;
        Ok(w)
    }

    /// Total GPU buffer bytes occupied by this planar tensor.
    pub fn resident_bytes(&self) -> u64 {
        self.storage.len() as u64
    }

    /// Validate section bounds, non-overlap, and 16-byte vector buffer-offset alignments.
    pub fn validate(&self) -> Result<PlanarQ5Layout, GpuError> {
        let layout = planar_q5_layout(self.out_features, self.in_features)?;
        let base = self.storage.span.start();
        let lo_abs = base
            .checked_add(self.lo_offset)
            .ok_or_else(|| GpuError::Encode("PlanarQ5Weight lo_offset overflow".into()))?;
        let hi_abs = base
            .checked_add(self.hi_offset)
            .ok_or_else(|| GpuError::Encode("PlanarQ5Weight hi_offset overflow".into()))?;
        let meta_abs = base
            .checked_add(self.meta_offset)
            .ok_or_else(|| GpuError::Encode("PlanarQ5Weight meta_offset overflow".into()))?;
        if !lo_abs.is_multiple_of(16) || !hi_abs.is_multiple_of(16) || !meta_abs.is_multiple_of(16)
        {
            return Err(GpuError::Encode(format!(
                "PlanarQ5Weight vector alignment violation (base={base}, lo={}, hi={}, meta={})",
                self.lo_offset, self.hi_offset, self.meta_offset
            )));
        }
        let lo_end = self
            .lo_offset
            .checked_add(layout.lo_bytes)
            .ok_or_else(|| GpuError::Encode("PlanarQ5Weight lo span overflow".into()))?;
        let hi_end = self
            .hi_offset
            .checked_add(layout.hi_bytes)
            .ok_or_else(|| GpuError::Encode("PlanarQ5Weight hi span overflow".into()))?;
        let meta_end = self
            .meta_offset
            .checked_add(layout.meta_bytes)
            .ok_or_else(|| GpuError::Encode("PlanarQ5Weight meta span overflow".into()))?;
        if lo_end > self.hi_offset || hi_end > self.meta_offset || meta_end > self.storage.len() {
            return Err(GpuError::Encode(format!(
                "PlanarQ5Weight invalid section spans lo=[{}..{lo_end}), hi=[{}..{hi_end}), meta=[{}..{meta_end}), len={}",
                self.lo_offset,
                self.hi_offset,
                self.meta_offset,
                self.storage.len()
            )));
        }
        Ok(layout)
    }
}

/// Byte offsets and section sizes of a single-buffer [`PlanarQ6Weight`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanarQ6Layout {
    pub out_features: usize,
    pub in_features: usize,
    pub n_tiles: usize,
    pub k_groups: usize,
    pub lo_offset: usize,
    pub lo_bytes: usize,
    pub hi_offset: usize,
    pub hi_bytes: usize,
    pub meta_offset: usize,
    pub meta_bytes: usize,
    pub total_bytes: usize,
}

/// Compute the 256-byte-aligned single-buffer layout for a 64-col planar `Q6G64` matrix.
pub fn planar_q6_layout(
    out_features: usize,
    in_features: usize,
) -> Result<PlanarQ6Layout, GpuError> {
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "planar_q6_layout requires non-zero out_features and {Q4_GROUP}-aligned in_features (got out={out_features}, in={in_features})"
        )));
    }
    let n_tiles = out_features.div_ceil(PLANAR_TILE_COLS);
    let k_groups = in_features / Q4_GROUP;
    let tile_groups = n_tiles
        .checked_mul(k_groups)
        .ok_or_else(|| GpuError::Encode("planar_q6_layout tile_groups overflow".into()))?;
    // plane_lo: [n_tiles, k_groups, 2, 64] of uint4 (16 B) = 2048 B / tile-group
    let lo_bytes = tile_groups
        .checked_mul(2 * PLANAR_TILE_COLS * 16)
        .ok_or_else(|| GpuError::Encode("planar_q6_layout lo_bytes overflow".into()))?;
    let hi_offset = align_up_checked(lo_bytes, PLANAR_SECTION_ALIGNMENT)
        .ok_or_else(|| GpuError::Encode("planar_q6_layout hi_offset overflow".into()))?;
    // plane_hi: [n_tiles, k_groups, 2, 64] of uint2 (8 B) = 1024 B / tile-group
    let hi_bytes = tile_groups
        .checked_mul(2 * PLANAR_TILE_COLS * 8)
        .ok_or_else(|| GpuError::Encode("planar_q6_layout hi_bytes overflow".into()))?;
    let meta_offset = hi_offset
        .checked_add(hi_bytes)
        .and_then(|end| align_up_checked(end, PLANAR_SECTION_ALIGNMENT))
        .ok_or_else(|| GpuError::Encode("planar_q6_layout meta_offset overflow".into()))?;
    // meta: [n_tiles, k_groups, 64] of uint32 (4 B) = 256 B / tile-group
    let meta_bytes = tile_groups
        .checked_mul(PLANAR_TILE_COLS * 4)
        .ok_or_else(|| GpuError::Encode("planar_q6_layout meta_bytes overflow".into()))?;
    let total_bytes = meta_offset
        .checked_add(meta_bytes)
        .ok_or_else(|| GpuError::Encode("planar_q6_layout total_bytes overflow".into()))?;
    Ok(PlanarQ6Layout {
        out_features,
        in_features,
        n_tiles,
        k_groups,
        lo_offset: 0,
        lo_bytes,
        hi_offset,
        hi_bytes,
        meta_offset,
        meta_bytes,
        total_bytes,
    })
}

/// Byte offsets and section sizes of a single-buffer [`PlanarQ8Weight`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanarQ8Layout {
    pub out_features: usize,
    pub in_features: usize,
    pub n_tiles: usize,
    pub sub_tiles: usize,
    pub k_groups: usize,
    pub plane_offset: usize,
    pub plane_bytes: usize,
    pub meta_offset: usize,
    pub meta_bytes: usize,
    pub total_bytes: usize,
}

/// Compute the 256-byte-aligned single-buffer layout for a 64-col (`2 x 32` sub-tile) planar `Q8G64` matrix.
pub fn planar_q8_layout(
    out_features: usize,
    in_features: usize,
) -> Result<PlanarQ8Layout, GpuError> {
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "planar_q8_layout requires non-zero out_features and {Q4_GROUP}-aligned in_features (got out={out_features}, in={in_features})"
        )));
    }
    let n_tiles = out_features.div_ceil(PLANAR_TILE_COLS);
    let sub_tiles = n_tiles
        .checked_mul(2)
        .ok_or_else(|| GpuError::Encode("planar_q8_layout sub_tiles overflow".into()))?;
    let k_groups = in_features / Q4_GROUP;
    let sub_groups = sub_tiles
        .checked_mul(k_groups)
        .ok_or_else(|| GpuError::Encode("planar_q8_layout sub_groups overflow".into()))?;
    // plane: [sub_tiles, k_groups, 2 (hk), 2 (t), 32 (lane)] of uint4 (16 B) = 2048 B / sub-group
    let plane_bytes = sub_groups
        .checked_mul(4 * 32 * 16)
        .ok_or_else(|| GpuError::Encode("planar_q8_layout plane_bytes overflow".into()))?;
    let meta_offset = align_up_checked(plane_bytes, PLANAR_SECTION_ALIGNMENT)
        .ok_or_else(|| GpuError::Encode("planar_q8_layout meta_offset overflow".into()))?;
    // meta: [sub_tiles, k_groups, 32] of uint32 (4 B) = 128 B / sub-group
    let meta_bytes = sub_groups
        .checked_mul(32 * 4)
        .ok_or_else(|| GpuError::Encode("planar_q8_layout meta_bytes overflow".into()))?;
    let total_bytes = meta_offset
        .checked_add(meta_bytes)
        .ok_or_else(|| GpuError::Encode("planar_q8_layout total_bytes overflow".into()))?;
    Ok(PlanarQ8Layout {
        out_features,
        in_features,
        n_tiles,
        sub_tiles,
        k_groups,
        plane_offset: 0,
        plane_bytes,
        meta_offset,
        meta_bytes,
        total_bytes,
    })
}

/// Coalesced 64-column planar `Q6G64` GPU weight tensor (`plane_lo`, `plane_hi`, and packed `(scale, bias)` `meta`).
#[derive(Clone)]
pub struct PlanarQ6Weight {
    pub storage: Buffer,
    pub lo_offset: usize,
    pub hi_offset: usize,
    pub meta_offset: usize,
    pub out_features: usize,
    pub in_features: usize,
}

impl std::fmt::Debug for PlanarQ6Weight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanarQ6Weight")
            .field("out_features", &self.out_features)
            .field("in_features", &self.in_features)
            .field("storage_bytes", &self.storage.len())
            .field("lo_offset", &self.lo_offset)
            .field("hi_offset", &self.hi_offset)
            .field("meta_offset", &self.meta_offset)
            .finish()
    }
}

impl PlanarQ6Weight {
    /// Construct and validate a [`PlanarQ6Weight`] over `storage`.
    pub fn new(
        storage: Buffer,
        lo_offset: usize,
        hi_offset: usize,
        meta_offset: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, GpuError> {
        let w = Self {
            storage,
            lo_offset,
            hi_offset,
            meta_offset,
            out_features,
            in_features,
        };
        w.validate()?;
        Ok(w)
    }

    /// Total GPU buffer bytes occupied by this planar tensor.
    pub fn resident_bytes(&self) -> u64 {
        self.storage.len() as u64
    }

    /// Validate section bounds, non-overlap, and vector buffer-offset alignments (`uint4`/`uint2`/`uint`).
    pub fn validate(&self) -> Result<PlanarQ6Layout, GpuError> {
        let layout = planar_q6_layout(self.out_features, self.in_features)?;
        let base = self.storage.span.start();
        let lo_abs = base
            .checked_add(self.lo_offset)
            .ok_or_else(|| GpuError::Encode("PlanarQ6Weight lo_offset overflow".into()))?;
        let hi_abs = base
            .checked_add(self.hi_offset)
            .ok_or_else(|| GpuError::Encode("PlanarQ6Weight hi_offset overflow".into()))?;
        let meta_abs = base
            .checked_add(self.meta_offset)
            .ok_or_else(|| GpuError::Encode("PlanarQ6Weight meta_offset overflow".into()))?;
        if !lo_abs.is_multiple_of(16) || !hi_abs.is_multiple_of(16) || !meta_abs.is_multiple_of(16)
        {
            return Err(GpuError::Encode(format!(
                "PlanarQ6Weight vector alignment violation (base={base}, lo={}, hi={}, meta={})",
                self.lo_offset, self.hi_offset, self.meta_offset
            )));
        }
        let lo_end = self
            .lo_offset
            .checked_add(layout.lo_bytes)
            .ok_or_else(|| GpuError::Encode("PlanarQ6Weight lo span overflow".into()))?;
        let hi_end = self
            .hi_offset
            .checked_add(layout.hi_bytes)
            .ok_or_else(|| GpuError::Encode("PlanarQ6Weight hi span overflow".into()))?;
        let meta_end = self
            .meta_offset
            .checked_add(layout.meta_bytes)
            .ok_or_else(|| GpuError::Encode("PlanarQ6Weight meta span overflow".into()))?;
        if lo_end > self.hi_offset || hi_end > self.meta_offset || meta_end > self.storage.len() {
            return Err(GpuError::Encode(format!(
                "PlanarQ6Weight invalid section spans lo=[{}..{lo_end}), hi=[{}..{hi_end}), meta=[{}..{meta_end}), len={}",
                self.lo_offset,
                self.hi_offset,
                self.meta_offset,
                self.storage.len()
            )));
        }
        Ok(layout)
    }
}

/// Coalesced 64-column (`2 x 32`-col sub-tile) planar `Q8G64` GPU weight tensor
/// serving both `q8_planar_matmul_tensor_w8a8*` and `q8_planar_matmul_tensor_{bf16a,f16a}*`.
#[derive(Clone)]
pub struct PlanarQ8Weight {
    pub storage: Buffer,
    pub plane_offset: usize,
    pub meta_offset: usize,
    pub out_features: usize,
    pub in_features: usize,
}

impl std::fmt::Debug for PlanarQ8Weight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanarQ8Weight")
            .field("out_features", &self.out_features)
            .field("in_features", &self.in_features)
            .field("storage_bytes", &self.storage.len())
            .field("plane_offset", &self.plane_offset)
            .field("meta_offset", &self.meta_offset)
            .finish()
    }
}

impl PlanarQ8Weight {
    /// Construct and validate a [`PlanarQ8Weight`] over `storage`.
    pub fn new(
        storage: Buffer,
        plane_offset: usize,
        meta_offset: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, GpuError> {
        let w = Self {
            storage,
            plane_offset,
            meta_offset,
            out_features,
            in_features,
        };
        w.validate()?;
        Ok(w)
    }

    /// Total GPU buffer bytes occupied by this planar tensor.
    pub fn resident_bytes(&self) -> u64 {
        self.storage.len() as u64
    }

    /// Validate section bounds, non-overlap, and 16-byte `uint4` vector buffer-offset alignments.
    pub fn validate(&self) -> Result<PlanarQ8Layout, GpuError> {
        let layout = planar_q8_layout(self.out_features, self.in_features)?;
        let base = self.storage.span.start();
        let plane_abs = base
            .checked_add(self.plane_offset)
            .ok_or_else(|| GpuError::Encode("PlanarQ8Weight plane_offset overflow".into()))?;
        let meta_abs = base
            .checked_add(self.meta_offset)
            .ok_or_else(|| GpuError::Encode("PlanarQ8Weight meta_offset overflow".into()))?;
        if !plane_abs.is_multiple_of(16) || !meta_abs.is_multiple_of(16) {
            return Err(GpuError::Encode(format!(
                "PlanarQ8Weight vector alignment violation (base={base}, plane={}, meta={})",
                self.plane_offset, self.meta_offset
            )));
        }
        let plane_end = self
            .plane_offset
            .checked_add(layout.plane_bytes)
            .ok_or_else(|| GpuError::Encode("PlanarQ8Weight plane span overflow".into()))?;
        let meta_end = self
            .meta_offset
            .checked_add(layout.meta_bytes)
            .ok_or_else(|| GpuError::Encode("PlanarQ8Weight meta span overflow".into()))?;
        if plane_end > self.meta_offset || meta_end > self.storage.len() {
            return Err(GpuError::Encode(format!(
                "PlanarQ8Weight invalid section spans plane=[{}..{plane_end}), meta=[{}..{meta_end}), len={}",
                self.plane_offset,
                self.meta_offset,
                self.storage.len()
            )));
        }
        Ok(layout)
    }
}

/// Byte offsets and section sizes of a single-buffer [`PlanarBf16Weight`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanarBf16Layout {
    pub out_features: usize,
    pub in_features: usize,
    pub n_tiles: usize,
    pub sub_tiles: usize,
    pub k_groups: usize,
    pub plane_offset: usize,
    pub plane_bytes: usize,
    pub total_bytes: usize,
}

/// Compute the single-buffer layout for a 64-col (`2 x 32` sub-tile) planar `BF16` matrix.
pub fn planar_bf16_layout(
    out_features: usize,
    in_features: usize,
) -> Result<PlanarBf16Layout, GpuError> {
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "planar_bf16_layout requires non-zero out_features and {Q4_GROUP}-aligned in_features (got out={out_features}, in={in_features})"
        )));
    }
    let n_tiles = out_features.div_ceil(PLANAR_TILE_COLS);
    let sub_tiles = n_tiles
        .checked_mul(2)
        .ok_or_else(|| GpuError::Encode("planar_bf16_layout sub_tiles overflow".into()))?;
    let k_groups = in_features / Q4_GROUP;
    let sub_groups = sub_tiles
        .checked_mul(k_groups)
        .ok_or_else(|| GpuError::Encode("planar_bf16_layout sub_groups overflow".into()))?;
    // plane: [sub_tiles, k_groups, 4 (step16), 2 (j_half), 32 (lane)] of uint4 (16 B) = 4096 B / sub-group
    let plane_bytes = sub_groups
        .checked_mul(4 * 2 * 32 * 16)
        .ok_or_else(|| GpuError::Encode("planar_bf16_layout plane_bytes overflow".into()))?;
    Ok(PlanarBf16Layout {
        out_features,
        in_features,
        n_tiles,
        sub_tiles,
        k_groups,
        plane_offset: 0,
        plane_bytes,
        total_bytes: plane_bytes,
    })
}

/// Coalesced 64-column (`2 x 32`-col sub-tile) planar `BF16` GPU weight tensor
/// serving native `half/bfloat x bfloat -> float/bfloat` Metal 4 TensorOps kernels.
#[derive(Clone)]
pub struct PlanarBf16Weight {
    pub storage: Buffer,
    pub plane_offset: usize,
    pub out_features: usize,
    pub in_features: usize,
}

impl std::fmt::Debug for PlanarBf16Weight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanarBf16Weight")
            .field("out_features", &self.out_features)
            .field("in_features", &self.in_features)
            .field("storage_bytes", &self.storage.len())
            .field("plane_offset", &self.plane_offset)
            .finish()
    }
}

impl PlanarBf16Weight {
    /// Construct and validate a [`PlanarBf16Weight`] over `storage`.
    pub fn new(
        storage: Buffer,
        plane_offset: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, GpuError> {
        let w = Self {
            storage,
            plane_offset,
            out_features,
            in_features,
        };
        w.validate()?;
        Ok(w)
    }

    /// Total GPU buffer bytes occupied by this planar tensor.
    pub fn resident_bytes(&self) -> u64 {
        self.storage.len() as u64
    }

    /// Validate section bounds and 16-byte `uint4` buffer-offset alignment.
    pub fn validate(&self) -> Result<PlanarBf16Layout, GpuError> {
        let layout = planar_bf16_layout(self.out_features, self.in_features)?;
        let base = self.storage.span.start();
        let plane_abs = base
            .checked_add(self.plane_offset)
            .ok_or_else(|| GpuError::Encode("PlanarBf16Weight plane_offset overflow".into()))?;
        if !plane_abs.is_multiple_of(16) {
            return Err(GpuError::Encode(format!(
                "PlanarBf16Weight vector alignment violation (base={base}, plane={})",
                self.plane_offset
            )));
        }
        let plane_end = self
            .plane_offset
            .checked_add(layout.plane_bytes)
            .ok_or_else(|| GpuError::Encode("PlanarBf16Weight plane span overflow".into()))?;
        if plane_end > self.storage.len() {
            return Err(GpuError::Encode(format!(
                "PlanarBf16Weight invalid section span plane=[{}..{plane_end}), len={}",
                self.plane_offset,
                self.storage.len()
            )));
        }
        Ok(layout)
    }
}

/// Sum type over [`PlanarQ6Weight`], [`PlanarQ8Weight`], and [`PlanarBf16Weight`].
#[derive(Clone, Debug)]
pub enum PlanarAffineWeight {
    Q6(PlanarQ6Weight),
    Q8(PlanarQ8Weight),
    Bf16(PlanarBf16Weight),
}

impl PlanarAffineWeight {
    pub const fn shape(&self) -> (usize, usize) {
        match self {
            Self::Q6(w) => (w.out_features, w.in_features),
            Self::Q8(w) => (w.out_features, w.in_features),
            Self::Bf16(w) => (w.out_features, w.in_features),
        }
    }

    pub const fn out_features(&self) -> usize {
        self.shape().0
    }

    pub const fn in_features(&self) -> usize {
        self.shape().1
    }

    pub fn resident_bytes(&self) -> u64 {
        match self {
            Self::Q6(w) => w.resident_bytes(),
            Self::Q8(w) => w.resident_bytes(),
            Self::Bf16(w) => w.resident_bytes(),
        }
    }
}

/// Fast streaming CPU repacker for `Q6G64` (or `Q6G128` when `src_group_size == 128`) into a single
/// 256-byte-aligned planar buffer (`plane_lo | plane_hi | meta`).
pub fn repack_q6_planar_cpu(
    out_features: usize,
    in_features: usize,
    src_group_size: usize,
    src_packed: &[u8],
    src_scales_bf16: &[u8],
    src_biases_bf16: &[u8],
) -> Result<(PlanarQ6Layout, Vec<u8>), GpuError> {
    if src_group_size != 64 && src_group_size != 128 {
        return Err(GpuError::Encode(format!(
            "repack_q6_planar_cpu supports src_group_size 64 or 128, got {src_group_size}"
        )));
    }
    if !in_features.is_multiple_of(src_group_size) {
        return Err(GpuError::Encode(format!(
            "repack_q6_planar_cpu requires in_features ({in_features}) divisible by {src_group_size}"
        )));
    }
    let layout = planar_q6_layout(out_features, in_features)?;
    let words_per_row = layout.k_groups * 12;
    let req_packed = out_features * words_per_row * 4;
    let src_groups = in_features / src_group_size;
    let req_sb = out_features * src_groups * 2;
    if src_packed.len() < req_packed
        || src_scales_bf16.len() < req_sb
        || src_biases_bf16.len() < req_sb
    {
        return Err(GpuError::Encode(format!(
            "repack_q6_planar_cpu source buffer too small (packed {}/{req_packed}, scales {}/{req_sb}, biases {}/{req_sb})",
            src_packed.len(),
            src_scales_bf16.len(),
            src_biases_bf16.len()
        )));
    }

    let src_g_shift = usize::from(src_group_size == 128);
    let sub_tiles = layout.n_tiles * 2;
    let mut dst = vec![0u8; layout.total_bytes];
    for sub_tile in 0..sub_tiles {
        for g in 0..layout.k_groups {
            let sg_base = sub_tile * layout.k_groups + g;
            for col_in_sub in 0..32usize {
                let col = sub_tile * 32 + col_in_sub;
                if col < out_features {
                    let sb_off = (col * src_groups + (g >> src_g_shift)) * 2;
                    let s_u16 =
                        u16::from_le_bytes([src_scales_bf16[sb_off], src_scales_bf16[sb_off + 1]]);
                    let b_u16 =
                        u16::from_le_bytes([src_biases_bf16[sb_off], src_biases_bf16[sb_off + 1]]);
                    let sb_u32 = u32::from(s_u16) | (u32::from(b_u16) << 16);
                    let meta_byte = layout.meta_offset + (sg_base * 32 + col_in_sub) * 4;
                    dst[meta_byte..meta_byte + 4].copy_from_slice(&sb_u32.to_le_bytes());
                }
            }

            for hk in 0..2usize {
                for t in 0..2usize {
                    for lane in 0..32usize {
                        let qid = lane >> 2;
                        let cx = (qid & 2) | (lane & 1);
                        let cy = (qid & 4) | ((lane >> 1) & 3);
                        let sub8 = hk * 4 + t * 2 + (cx >> 1);
                        let w_off = (sub8 >> 1) * 3 + (sub8 & 1);
                        let odd_sub8 = (sub8 & 1) != 0;
                        let odd_sh = if (cx & 1) != 0 { 6u32 } else { 0u32 };

                        let mut u_arr = [0u32; 4];
                        for (q, u_slot) in u_arr.iter_mut().enumerate() {
                            let col = sub_tile * 32 + cy + 8 * q;
                            if col < out_features {
                                let o = (col * words_per_row + g * 12 + w_off) * 4;
                                let r0 = u32::from_le_bytes([
                                    src_packed[o],
                                    src_packed[o + 1],
                                    src_packed[o + 2],
                                    src_packed[o + 3],
                                ]);
                                let r1 = u32::from_le_bytes([
                                    src_packed[o + 4],
                                    src_packed[o + 5],
                                    src_packed[o + 6],
                                    src_packed[o + 7],
                                ]);
                                let v0 = (if odd_sub8 {
                                    (r0 >> 16) | (r1 << 16)
                                } else {
                                    r0
                                }) >> odd_sh;
                                let v1 = (if odd_sub8 {
                                    r1 >> 8
                                } else {
                                    (r0 >> 24) | (r1 << 8)
                                }) >> odd_sh;
                                let c0 = v0 & 0x3f;
                                let c1 = (v0 >> 12) & 0x3f;
                                let c2 = v1 & 0x3f;
                                let c3 = (v1 >> 12) & 0x3f;
                                *u_slot = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
                            }
                        }

                        let plane_idx = ((sg_base * 2 + hk) * 2 + t) * 32 + lane;
                        let lo0 = (u_arr[0] & 0x0f0f0f0f) | ((u_arr[1] & 0x0f0f0f0f) << 4);
                        let lo1 = (u_arr[2] & 0x0f0f0f0f) | ((u_arr[3] & 0x0f0f0f0f) << 4);
                        let hi0 = ((u_arr[0] & 0x30303030) >> 4)
                            | ((u_arr[1] & 0x30303030) >> 2)
                            | (u_arr[2] & 0x30303030)
                            | ((u_arr[3] & 0x30303030) << 2);
                        let lo_dst = layout.lo_offset + plane_idx * 8;
                        dst[lo_dst..lo_dst + 4].copy_from_slice(&lo0.to_le_bytes());
                        dst[lo_dst + 4..lo_dst + 8].copy_from_slice(&lo1.to_le_bytes());
                        let hi_dst = layout.hi_offset + plane_idx * 4;
                        dst[hi_dst..hi_dst + 4].copy_from_slice(&hi0.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok((layout, dst))
}

/// Fast streaming CPU repacker for `Q8G64` (or `Q8G128` when `src_group_size == 128`) into a single
/// 256-byte-aligned planar buffer (`plane | meta`).
pub fn repack_q8_planar_cpu(
    out_features: usize,
    in_features: usize,
    src_group_size: usize,
    src_packed: &[u8],
    src_scales_bf16: &[u8],
    src_biases_bf16: &[u8],
) -> Result<(PlanarQ8Layout, Vec<u8>), GpuError> {
    if src_group_size != 64 && src_group_size != 128 {
        return Err(GpuError::Encode(format!(
            "repack_q8_planar_cpu supports src_group_size 64 or 128, got {src_group_size}"
        )));
    }
    if !in_features.is_multiple_of(src_group_size) {
        return Err(GpuError::Encode(format!(
            "repack_q8_planar_cpu requires in_features ({in_features}) divisible by {src_group_size}"
        )));
    }
    let layout = planar_q8_layout(out_features, in_features)?;
    let req_packed = out_features * in_features;
    let src_groups = in_features / src_group_size;
    let req_sb = out_features * src_groups * 2;
    if src_packed.len() < req_packed
        || src_scales_bf16.len() < req_sb
        || src_biases_bf16.len() < req_sb
    {
        return Err(GpuError::Encode(format!(
            "repack_q8_planar_cpu source buffer too small (packed {}/{req_packed}, scales {}/{req_sb}, biases {}/{req_sb})",
            src_packed.len(),
            src_scales_bf16.len(),
            src_biases_bf16.len()
        )));
    }

    let src_g_shift = usize::from(src_group_size == 128);
    let mut dst = vec![0u8; layout.total_bytes];
    for sub_tile in 0..layout.sub_tiles {
        for g in 0..layout.k_groups {
            let sg_base = sub_tile * layout.k_groups + g;
            for col_in_sub in 0..32usize {
                let col = sub_tile * 32 + col_in_sub;
                if col < out_features {
                    let sb_off = (col * src_groups + (g >> src_g_shift)) * 2;
                    let s_u16 =
                        u16::from_le_bytes([src_scales_bf16[sb_off], src_scales_bf16[sb_off + 1]]);
                    let b_u16 =
                        u16::from_le_bytes([src_biases_bf16[sb_off], src_biases_bf16[sb_off + 1]]);
                    let sb_u32 = u32::from(s_u16) | (u32::from(b_u16) << 16);
                    let meta_byte = layout.meta_offset + (sg_base * 32 + col_in_sub) * 4;
                    dst[meta_byte..meta_byte + 4].copy_from_slice(&sb_u32.to_le_bytes());
                }
            }

            for hk in 0..2usize {
                for t in 0..2usize {
                    for lane in 0..32usize {
                        let qid = lane >> 2;
                        let cx = (qid & 2) | (lane & 1);
                        let cy = (qid & 4) | ((lane >> 1) & 3);
                        let odd = cx & 1;
                        let k8_base = g * 64 + hk * 32 + t * 16 + (cx >> 1) * 8;
                        let plane_idx = ((sg_base * 2 + hk) * 2 + t) * 32 + lane;
                        let dst_off = layout.plane_offset + plane_idx * 16;
                        for q in 0..4usize {
                            let col = sub_tile * 32 + cy + 8 * q;
                            if col < out_features {
                                let row_off = col * in_features + k8_base + odd;
                                let b0 = src_packed[row_off] ^ 0x80;
                                let b1 = src_packed[row_off + 2] ^ 0x80;
                                let b2 = src_packed[row_off + 4] ^ 0x80;
                                let b3 = src_packed[row_off + 6] ^ 0x80;
                                dst[dst_off + q * 4..dst_off + q * 4 + 4]
                                    .copy_from_slice(&[b0, b1, b2, b3]);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((layout, dst))
}

/// Encode load-time GPU repacking of a row-major `Q6G64` (or `Q6G128`) tensor into `dst`.
/// Encode load-time GPU repacking of a row-major `Q5G64` (or `Q5G128`) tensor into `dst`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q5_repack_planar_g64(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    src_group_size: usize,
    src_packed: &Buffer,
    src_scales: &Buffer,
    src_biases: &Buffer,
    dst: &PlanarQ5Weight,
) -> Result<(), GpuError> {
    if src_group_size != 64 && src_group_size != 128 {
        return Err(GpuError::Encode(format!(
            "encode_q5_repack_planar_g64 supports src_group_size 64 or 128, got {src_group_size}"
        )));
    }
    if !in_features.is_multiple_of(src_group_size) {
        return Err(GpuError::Encode(format!(
            "encode_q5_repack_planar_g64 requires in_features ({in_features}) divisible by {src_group_size}"
        )));
    }
    if dst.out_features != out_features || dst.in_features != in_features {
        return Err(GpuError::Encode(format!(
            "encode_q5_repack_planar_g64 dst shape ({}, {}) != ({out_features}, {in_features})",
            dst.out_features, dst.in_features
        )));
    }
    let layout = dst.validate()?;
    if !src_packed.span.start().is_multiple_of(4)
        || !src_scales.span.start().is_multiple_of(2)
        || !src_biases.span.start().is_multiple_of(2)
    {
        return Err(GpuError::Encode(
            "encode_q5_repack_planar_g64 source buffer alignment violation".into(),
        ));
    }
    let req_packed = out_features
        .checked_mul(layout.k_groups)
        .and_then(|n| n.checked_mul(10 * size_of::<u32>()))
        .ok_or_else(|| GpuError::Encode("encode_q5_repack_planar_g64 packed overflow".into()))?;
    let req_sb = out_features
        .checked_mul(in_features / src_group_size)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode("encode_q5_repack_planar_g64 scale overflow".into()))?;
    if src_packed.len() < req_packed || src_scales.len() < req_sb || src_biases.len() < req_sb {
        return Err(GpuError::Encode(
            "encode_q5_repack_planar_g64 source buffer too small".into(),
        ));
    }
    encoder.bind(0, src_packed);
    encoder.bind(1, src_scales);
    encoder.bind(2, src_biases);
    encoder.bind_at(3, &dst.storage, dst.lo_offset);
    encoder.bind_at(4, &dst.storage, dst.hi_offset);
    encoder.bind_at(5, &dst.storage, dst.meta_offset);
    encoder.set_u32x4(
        6,
        [
            out_features as u32,
            in_features as u32,
            src_group_size as u32,
            0,
        ],
    );
    encoder.dispatch_threadgroups(
        Q5_REPACK_PLANAR_G64_KERNEL,
        layout.k_groups,
        layout.n_tiles * 2,
        64,
    )
}

/// Allocate a single [`PlanarQ5Weight`] buffer and repack `src_*` on the GPU synchronously.
pub fn repack_q5_to_planar(
    device: &Device,
    out_features: usize,
    in_features: usize,
    src_group_size: usize,
    src_packed: &Buffer,
    src_scales: &Buffer,
    src_biases: &Buffer,
) -> Result<PlanarQ5Weight, GpuError> {
    let layout = planar_q5_layout(out_features, in_features)?;
    let storage = device.buffer(layout.total_bytes)?;
    let dst = PlanarQ5Weight::new(
        storage,
        layout.lo_offset,
        layout.hi_offset,
        layout.meta_offset,
        out_features,
        in_features,
    )?;
    let enc = device.encode_plain()?;
    encode_q5_repack_planar_g64(
        &enc,
        out_features,
        in_features,
        src_group_size,
        src_packed,
        src_scales,
        src_biases,
        &dst,
    )?;
    enc.finish()?;
    Ok(dst)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_q6_repack_planar_g64(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    src_group_size: usize,
    src_packed: &Buffer,
    src_scales: &Buffer,
    src_biases: &Buffer,
    dst: &PlanarQ6Weight,
) -> Result<(), GpuError> {
    if src_group_size != 64 && src_group_size != 128 {
        return Err(GpuError::Encode(format!(
            "encode_q6_repack_planar_g64 supports src_group_size 64 or 128, got {src_group_size}"
        )));
    }
    if !in_features.is_multiple_of(src_group_size) {
        return Err(GpuError::Encode(format!(
            "encode_q6_repack_planar_g64 requires in_features ({in_features}) divisible by {src_group_size}"
        )));
    }
    if dst.out_features != out_features || dst.in_features != in_features {
        return Err(GpuError::Encode(format!(
            "encode_q6_repack_planar_g64 dst shape ({}, {}) != ({out_features}, {in_features})",
            dst.out_features, dst.in_features
        )));
    }
    let layout = dst.validate()?;
    if !src_packed.span.start().is_multiple_of(4)
        || !src_scales.span.start().is_multiple_of(2)
        || !src_biases.span.start().is_multiple_of(2)
    {
        return Err(GpuError::Encode(
            "encode_q6_repack_planar_g64 source buffer alignment violation".into(),
        ));
    }
    let req_packed = out_features * layout.k_groups * 12 * 4;
    let req_sb = out_features * (in_features / src_group_size) * 2;
    if src_packed.len() < req_packed || src_scales.len() < req_sb || src_biases.len() < req_sb {
        return Err(GpuError::Encode(
            "encode_q6_repack_planar_g64 source buffer too small".into(),
        ));
    }
    encoder.bind(0, src_packed);
    encoder.bind(1, src_scales);
    encoder.bind(2, src_biases);
    encoder.bind_at(3, &dst.storage, dst.lo_offset);
    encoder.bind_at(4, &dst.storage, dst.hi_offset);
    encoder.bind_at(5, &dst.storage, dst.meta_offset);
    encoder.set_u32x4(
        6,
        [
            out_features as u32,
            in_features as u32,
            src_group_size as u32,
            0,
        ],
    );
    encoder.dispatch_threadgroups(
        Q6_REPACK_PLANAR_G64_KERNEL,
        layout.k_groups,
        layout.n_tiles * 2,
        128,
    )
}

/// Allocate a single [`PlanarQ6Weight`] buffer and repack `src_*` on the GPU synchronously.
pub fn repack_q6_to_planar(
    device: &Device,
    out_features: usize,
    in_features: usize,
    src_group_size: usize,
    src_packed: &Buffer,
    src_scales: &Buffer,
    src_biases: &Buffer,
) -> Result<PlanarQ6Weight, GpuError> {
    let layout = planar_q6_layout(out_features, in_features)?;
    let storage = device.buffer(layout.total_bytes)?;
    let dst = PlanarQ6Weight::new(
        storage,
        layout.lo_offset,
        layout.hi_offset,
        layout.meta_offset,
        out_features,
        in_features,
    )?;
    let enc = device.encode_plain()?;
    encode_q6_repack_planar_g64(
        &enc,
        out_features,
        in_features,
        src_group_size,
        src_packed,
        src_scales,
        src_biases,
        &dst,
    )?;
    enc.finish()?;
    Ok(dst)
}

/// Encode load-time GPU repacking of a row-major `Q8G64` (or `Q8G128`) tensor into `dst`.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_repack_planar_g64(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    src_group_size: usize,
    src_packed: &Buffer,
    src_scales: &Buffer,
    src_biases: &Buffer,
    dst: &PlanarQ8Weight,
) -> Result<(), GpuError> {
    if src_group_size != 64 && src_group_size != 128 {
        return Err(GpuError::Encode(format!(
            "encode_q8_repack_planar_g64 supports src_group_size 64 or 128, got {src_group_size}"
        )));
    }
    if !in_features.is_multiple_of(src_group_size) {
        return Err(GpuError::Encode(format!(
            "encode_q8_repack_planar_g64 requires in_features ({in_features}) divisible by {src_group_size}"
        )));
    }
    if dst.out_features != out_features || dst.in_features != in_features {
        return Err(GpuError::Encode(format!(
            "encode_q8_repack_planar_g64 dst shape ({}, {}) != ({out_features}, {in_features})",
            dst.out_features, dst.in_features
        )));
    }
    let layout = dst.validate()?;
    if !src_packed.span.start().is_multiple_of(4)
        || !src_scales.span.start().is_multiple_of(2)
        || !src_biases.span.start().is_multiple_of(2)
    {
        return Err(GpuError::Encode(
            "encode_q8_repack_planar_g64 source buffer alignment violation".into(),
        ));
    }
    let req_packed = out_features * layout.k_groups * 16 * 4;
    let req_sb = out_features * (in_features / src_group_size) * 2;
    if src_packed.len() < req_packed || src_scales.len() < req_sb || src_biases.len() < req_sb {
        return Err(GpuError::Encode(
            "encode_q8_repack_planar_g64 source buffer too small".into(),
        ));
    }
    encoder.bind(0, src_packed);
    encoder.bind(1, src_scales);
    encoder.bind(2, src_biases);
    encoder.bind_at(3, &dst.storage, dst.plane_offset);
    encoder.bind_at(4, &dst.storage, dst.meta_offset);
    encoder.set_u32x4(
        5,
        [
            out_features as u32,
            in_features as u32,
            src_group_size as u32,
            0,
        ],
    );
    encoder.dispatch_threadgroups(
        Q8_REPACK_PLANAR_G64_KERNEL,
        layout.k_groups,
        layout.sub_tiles,
        128,
    )
}

/// Allocate a single [`PlanarQ8Weight`] buffer and repack `src_*` on the GPU synchronously.
pub fn repack_q8_to_planar(
    device: &Device,
    out_features: usize,
    in_features: usize,
    src_group_size: usize,
    src_packed: &Buffer,
    src_scales: &Buffer,
    src_biases: &Buffer,
) -> Result<PlanarQ8Weight, GpuError> {
    let layout = planar_q8_layout(out_features, in_features)?;
    let storage = device.buffer(layout.total_bytes)?;
    let dst = PlanarQ8Weight::new(
        storage,
        layout.plane_offset,
        layout.meta_offset,
        out_features,
        in_features,
    )?;
    let enc = device.encode_plain()?;
    encode_q8_repack_planar_g64(
        &enc,
        out_features,
        in_features,
        src_group_size,
        src_packed,
        src_scales,
        src_biases,
        &dst,
    )?;
    enc.finish()?;
    Ok(dst)
}

/// Fast CPU repacker for row-major `[out_features, in_features]` (`in_features % 64 == 0`) BF16
/// weights into coalesced 64-col (`2 x 32` sub-tile) planar `BF16` layout.
pub fn repack_bf16_planar_cpu(
    out_features: usize,
    in_features: usize,
    src_bf16: &[u8],
) -> Result<(PlanarBf16Layout, Vec<u8>), GpuError> {
    let layout = planar_bf16_layout(out_features, in_features)?;
    let req_bytes = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode("repack_bf16_planar_cpu size overflow".into()))?;
    if src_bf16.len() < req_bytes {
        return Err(GpuError::Encode(format!(
            "repack_bf16_planar_cpu source buffer too small ({}/{req_bytes})",
            src_bf16.len()
        )));
    }

    let mut dst = vec![0u8; layout.total_bytes];
    for sub_tile in 0..layout.sub_tiles {
        for g in 0..layout.k_groups {
            for step in 0..4usize {
                for lane in 0..32usize {
                    let qid = lane >> 2;
                    let cx = (qid & 2) | (lane & 1);
                    let cy = (qid & 4) | ((lane >> 1) & 3);
                    let k_base = g * 64 + step * 16 + cx * 4;
                    let dst_off = (((sub_tile * layout.k_groups + g) * 4 + step) * 64 + lane) * 16;

                    for (q, chunk_off) in [0usize, 8, 16, 24].into_iter().enumerate() {
                        let col = sub_tile * 32 + cy + chunk_off;
                        if col < out_features {
                            let src_off = (col * in_features + k_base) * 2;
                            let j_half = q / 2;
                            let out_pos = dst_off + j_half * (32 * 16) + (q % 2) * 8;
                            dst[out_pos..out_pos + 8]
                                .copy_from_slice(&src_bf16[src_off..src_off + 8]);
                        }
                    }
                }
            }
        }
    }
    Ok((layout, dst))
}

/// Encode load-time GPU repacking of row-major `[out_features, in_features]` BF16 weights into
/// a pre-allocated [`PlanarBf16Weight`] (`bf16_repack_planar_g64`).
pub fn encode_bf16_repack_planar_g64(
    encoder: &Encoder<'_>,
    out_features: usize,
    in_features: usize,
    src_bf16: &Buffer,
    dst: &PlanarBf16Weight,
) -> Result<(), GpuError> {
    if dst.out_features != out_features || dst.in_features != in_features {
        return Err(GpuError::Encode(format!(
            "encode_bf16_repack_planar_g64 dst shape ({}, {}) != ({out_features}, {in_features})",
            dst.out_features, dst.in_features
        )));
    }
    let layout = dst.validate()?;
    if !src_bf16.span.start().is_multiple_of(8) {
        return Err(GpuError::Encode(
            "encode_bf16_repack_planar_g64 source buffer alignment violation (requires 8B)".into(),
        ));
    }
    let req_bytes = out_features
        .checked_mul(in_features)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode("encode_bf16_repack_planar_g64 size overflow".into()))?;
    if src_bf16.len() < req_bytes {
        return Err(GpuError::Encode(format!(
            "encode_bf16_repack_planar_g64 source buffer too small ({}/{req_bytes})",
            src_bf16.len()
        )));
    }
    super::activation::ensure_disjoint_buffers(src_bf16, "src_bf16", &dst.storage, "dst_storage")?;

    encoder.bind(0, src_bf16);
    encoder.bind_at(1, &dst.storage, dst.plane_offset);
    encoder.set_u32x4(2, [out_features as u32, in_features as u32, 0, 0]);
    encoder.dispatch_threadgroups(
        BF16_REPACK_PLANAR_G64_KERNEL,
        layout.k_groups,
        layout.sub_tiles,
        128,
    )?;
    Ok(())
}

/// Allocate a single [`PlanarBf16Weight`] buffer and repack row-major `src_bf16` on GPU synchronously.
pub fn repack_bf16_to_planar(
    device: &Device,
    out_features: usize,
    in_features: usize,
    src_bf16: &Buffer,
) -> Result<PlanarBf16Weight, GpuError> {
    let layout = planar_bf16_layout(out_features, in_features)?;
    let storage = device.buffer(layout.total_bytes)?;
    let dst = PlanarBf16Weight::new(storage, layout.plane_offset, out_features, in_features)?;
    let enc = device.encode_plain()?;
    encode_bf16_repack_planar_g64(&enc, out_features, in_features, src_bf16, &dst)?;
    enc.finish()?;
    Ok(dst)
}

fn validate_out_buffer_alignment(
    label: &str,
    out: &Buffer,
    out_byte_offset: usize,
    rows: usize,
    out_features: usize,
    out_stride: usize,
    bf16_out: bool,
) -> Result<(), GpuError> {
    if rows == 0 || out_features == 0 || out_stride < out_features {
        return Err(GpuError::Encode(format!(
            "{label} invalid output dimensions rows={rows} out_features={out_features} out_stride={out_stride}"
        )));
    }
    let elem_bytes = if bf16_out {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let req_align = if out_stride.is_multiple_of(4) {
        elem_bytes * 4
    } else {
        elem_bytes
    };
    let abs_start = out
        .span
        .start()
        .checked_add(out_byte_offset)
        .ok_or_else(|| GpuError::Encode(format!("{label} out_byte_offset overflow")))?;
    if !abs_start.is_multiple_of(req_align) {
        return Err(GpuError::Encode(format!(
            "{label} output alignment violation (abs_start={abs_start} not divisible by {req_align})"
        )));
    }
    let needed = (rows - 1)
        .checked_mul(out_stride)
        .and_then(|n| n.checked_add(out_features))
        .and_then(|n| n.checked_mul(elem_bytes))
        .and_then(|b| b.checked_add(out_byte_offset))
        .ok_or_else(|| GpuError::Encode(format!("{label} output byte span overflow")))?;
    if out.len() < needed {
        return Err(GpuError::Encode(format!(
            "{label} output buffer too small ({}/{needed})",
            out.len()
        )));
    }
    Ok(())
}

/// Quantize a typed [`super::activation::F32Act`] into [`super::activation::W4A8Int8Act`] (`f32_to_i8_g64`).
pub fn encode_f32_to_i8_g64_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::F32Act,
    codes_out: &Buffer,
    scales_out: &Buffer,
) -> Result<super::activation::W4A8Int8Act, GpuError> {
    if !x.buf().span.start().is_multiple_of(16)
        || !codes_out.span.start().is_multiple_of(16)
        || !scales_out.span.start().is_multiple_of(8)
    {
        return Err(GpuError::Encode(
            "encode_f32_to_i8_g64_typed buffer alignment violation".into(),
        ));
    }
    super::activation::encode_f32_to_i8_g64_into(
        encoder,
        x.rows(),
        x.cols(),
        x.buf(),
        codes_out,
        scales_out,
    )
}

/// Quantize a typed [`super::activation::RawBf16Act`] into [`super::activation::W4A8Int8Act`] (`bf16_to_i8_g64`).
pub fn encode_bf16_to_i8_g64_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawBf16Act,
    codes_out: &Buffer,
    scales_out: &Buffer,
) -> Result<super::activation::W4A8Int8Act, GpuError> {
    let rows = x.rows();
    let cols = x.cols();
    if !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "encode_bf16_to_i8_g64_typed requires {Q4_GROUP}-aligned cols, got {cols}"
        )));
    }
    if !x.buf().span.start().is_multiple_of(8)
        || !codes_out.span.start().is_multiple_of(16)
        || !scales_out.span.start().is_multiple_of(8)
    {
        return Err(GpuError::Encode(
            "encode_bf16_to_i8_g64_typed buffer alignment violation".into(),
        ));
    }
    super::activation::ensure_disjoint_buffers(x.buf(), "x_bf16", codes_out, "codes_out")?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_bf16", scales_out, "scales_out")?;
    let act =
        super::activation::W4A8Int8Act::new(codes_out.clone(), scales_out.clone(), rows, cols)?;
    super::encode_bf16_to_i8_g64(encoder, rows, cols, x.buf(), codes_out, scales_out)?;
    Ok(act)
}

/// Quantize a typed [`super::activation::RawF16Act`] into [`super::activation::W4A8Int8Act`] (`f16_to_i8_g64`).
pub fn encode_f16_to_i8_g64_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawF16Act,
    codes_out: &Buffer,
    scales_out: &Buffer,
) -> Result<super::activation::W4A8Int8Act, GpuError> {
    let rows = x.rows();
    let cols = x.cols();
    if !cols.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "encode_f16_to_i8_g64_typed requires {Q4_GROUP}-aligned cols, got {cols}"
        )));
    }
    if !x.buf().span.start().is_multiple_of(8)
        || !codes_out.span.start().is_multiple_of(16)
        || !scales_out.span.start().is_multiple_of(8)
    {
        return Err(GpuError::Encode(
            "encode_f16_to_i8_g64_typed buffer alignment violation".into(),
        ));
    }
    super::activation::ensure_disjoint_buffers(x.buf(), "x_f16", codes_out, "codes_out")?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_f16", scales_out, "scales_out")?;
    let act =
        super::activation::W4A8Int8Act::new(codes_out.clone(), scales_out.clone(), rows, cols)?;
    let storage_rows = act.storage_rows();
    let groups_x = (cols / Q4_GROUP).div_ceil(8);
    let groups_y = rows.div_ceil(4);
    encoder.bind(0, x.buf());
    encoder.bind(1, codes_out);
    encoder.bind(2, scales_out);
    encoder.set_u32x3(3, [rows as u32, cols as u32, storage_rows as u32]);
    encoder.dispatch_threadgroups(F16_TO_I8_G64_KERNEL, groups_x, groups_y, 128)?;
    Ok(act)
}

/// Encode coalesced planar `Q6G64` TensorOps prefill matmul consuming [`super::activation::RawBf16Act`].
pub fn encode_q6_planar_matmul_bf16a_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawBf16Act,
    weight: &PlanarQ6Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_q6_planar_matmul_bf16a_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_q6_planar_matmul_bf16a_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    let layout = weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_q6_planar_matmul_bf16a_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_bf16", out, "out")?;

    if rows <= 32 {
        let m16_kernel = if bf16_out {
            Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL
        } else {
            Q6_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL
        };
        if encoder.device.pipelines.contains_key(m16_kernel) {
            return encode_q6_planar_matmul_bf16a_m16_typed(
                encoder, x, weight, out, stride, bf16_out,
            );
        }
    }

    let (kernel, bm) = match (rows <= 64, bf16_out) {
        (true, false) => (Q6_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL, 64usize),
        (true, true) => (Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL, 64usize),
        (false, false) => (Q6_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL, 128usize),
        (false, true) => (Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL, 128usize),
    };
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.lo_offset);
    encoder.bind_at(2, &weight.storage, weight.hi_offset);
    encoder.bind_at(3, &weight.storage, weight.meta_offset);
    encoder.bind(4, out);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, layout.n_tiles, rows.div_ceil(bm), 128)?;
    Ok(kernel)
}

/// Encode coalesced planar `Q6G64` TensorOps prefill matmul consuming [`super::activation::RawF16Act`].
pub fn encode_q6_planar_matmul_f16a_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawF16Act,
    weight: &PlanarQ6Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_q6_planar_matmul_f16a_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_q6_planar_matmul_f16a_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    let layout = weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_q6_planar_matmul_f16a_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_f16", out, "out")?;

    if rows <= 32 {
        // Hardware 40-core wave boundary: `out_features > 2560` (>80 32-col sub-tiles = 2 full GPU waves)
        // saturates cores at `SK = 4`; narrower shapes use `SK = 8` for higher intra-TG K parallelism.
        let sched = if weight.out_features > 2560 {
            PlanarM16Schedule::Sk4M16
        } else {
            PlanarM16Schedule::Sk8M16
        };
        let probe = if bf16_out {
            Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL
        } else if rows <= 8 {
            match sched {
                PlanarM16Schedule::Sk4M16 => Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
                _ => Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
            }
        } else {
            match sched {
                PlanarM16Schedule::Sk4M16 => Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
                _ => Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
            }
        };
        if encoder.device.pipelines.contains_key(probe) {
            return encode_q6_planar_matmul_f16a_m16_typed(
                encoder, x, weight, out, stride, bf16_out, sched,
            );
        }
    }

    let (kernel, bm) = match (rows <= 64, bf16_out) {
        (true, false) => (Q6_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL, 64usize),
        (true, true) => (Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL, 64usize),
        (false, false) => (Q6_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL, 128usize),
        (false, true) => (Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL, 128usize),
    };
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.lo_offset);
    encoder.bind_at(2, &weight.storage, weight.hi_offset);
    encoder.bind_at(3, &weight.storage, weight.meta_offset);
    encoder.bind(4, out);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, layout.n_tiles, rows.div_ceil(bm), 128)?;
    Ok(kernel)
}

/// Encode coalesced planar `Q8G64` TensorOps prefill matmul consuming [`super::activation::RawBf16Act`].
pub fn encode_q8_planar_matmul_bf16a_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawBf16Act,
    weight: &PlanarQ8Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_q8_planar_matmul_bf16a_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_q8_planar_matmul_bf16a_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    let layout = weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_q8_planar_matmul_bf16a_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_bf16", out, "out")?;

    if rows <= 32 {
        let m16_kernel = if bf16_out {
            Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL
        } else {
            Q8_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL
        };
        if encoder.device.pipelines.contains_key(m16_kernel) {
            return encode_q8_planar_matmul_bf16a_m16_typed(
                encoder, x, weight, out, stride, bf16_out,
            );
        }
    }

    let (kernel, bm) = match (rows <= 64, bf16_out) {
        (true, false) => (Q8_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL, 64usize),
        (true, true) => (Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL, 64usize),
        (false, false) => (Q8_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL, 128usize),
        (false, true) => (Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL, 128usize),
    };
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.plane_offset);
    encoder.bind_at(2, &weight.storage, weight.meta_offset);
    encoder.bind(3, out);
    encoder.set_u32x4(
        4,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, layout.n_tiles, rows.div_ceil(bm), 128)?;
    Ok(kernel)
}

/// Encode coalesced planar `Q8G64` TensorOps prefill matmul consuming [`super::activation::RawF16Act`].
pub fn encode_q8_planar_matmul_f16a_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawF16Act,
    weight: &PlanarQ8Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_q8_planar_matmul_f16a_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_q8_planar_matmul_f16a_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    let layout = weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_q8_planar_matmul_f16a_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_f16", out, "out")?;

    if rows <= 32 {
        let sched = if weight.out_features > 2560 {
            PlanarM16Schedule::Sk4M16
        } else {
            PlanarM16Schedule::Sk8M16
        };
        let probe = if bf16_out {
            Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL
        } else if rows <= 8 {
            match sched {
                PlanarM16Schedule::Sk4M16 => Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
                _ => Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
            }
        } else {
            match sched {
                PlanarM16Schedule::Sk4M16 => Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
                _ => Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
            }
        };
        if encoder.device.pipelines.contains_key(probe) {
            return encode_q8_planar_matmul_f16a_m16_typed(
                encoder, x, weight, out, stride, bf16_out, sched,
            );
        }
    }

    let (kernel, bm) = match (rows <= 64, bf16_out) {
        (true, false) => (Q8_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL, 64usize),
        (true, true) => (Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL, 64usize),
        (false, false) => (Q8_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL, 128usize),
        (false, true) => (Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL, 128usize),
    };
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.plane_offset);
    encoder.bind_at(2, &weight.storage, weight.meta_offset);
    encoder.bind(3, out);
    encoder.set_u32x4(
        4,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, layout.n_tiles, rows.div_ceil(bm), 128)?;
    Ok(kernel)
}

/// Encode row-major `Q5G64` `W5A8` (`int8 x int8 -> int32`) TensorOps prefill matmul
/// (`q5_matmul_tensor_w5a8*`) consuming a typed [`super::activation::W4A8Int8Act`].
#[allow(clippy::too_many_arguments)]
pub fn encode_q5_matmul_tensor_w5a8_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::W4A8Int8Act,
    out_features: usize,
    weight_in: usize,
    packed: &Buffer,
    w_scales: &Buffer,
    w_biases: &Buffer,
    out: &Buffer,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    let w_in = if weight_in == 0 {
        in_features
    } else {
        weight_in
    };
    if out_features == 0
        || w_in < in_features
        || !w_in.is_multiple_of(Q4_GROUP)
        || !in_features.is_multiple_of(Q4_GROUP)
    {
        return Err(GpuError::Encode(format!(
            "encode_q5_matmul_tensor_w5a8_typed invalid dimensions out={out_features} in={in_features} weight_in={w_in} (out>0, weight_in>=in, both in and weight_in must be multiples of {Q4_GROUP})"
        )));
    }
    if !x.codes().span.start().is_multiple_of(16)
        || !x.scales().span.start().is_multiple_of(8)
        || !packed.span.start().is_multiple_of(4)
        || !w_scales.span.start().is_multiple_of(2)
        || !w_biases.span.start().is_multiple_of(2)
    {
        return Err(GpuError::Encode(
            "encode_q5_matmul_tensor_w5a8_typed buffer alignment violation".into(),
        ));
    }
    let req_packed = out_features
        .checked_mul(w_in / Q4_GROUP)
        .and_then(|n| n.checked_mul(10 * size_of::<u32>()))
        .ok_or_else(|| GpuError::Encode("q5 w5a8 packed byte overflow".into()))?;
    let req_sb = out_features
        .checked_mul(w_in / Q4_GROUP)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode("q5 w5a8 scale byte overflow".into()))?;
    if packed.len() < req_packed || w_scales.len() < req_sb || w_biases.len() < req_sb {
        return Err(GpuError::Encode(
            "encode_q5_matmul_tensor_w5a8_typed weight buffer too small".into(),
        ));
    }
    validate_out_buffer_alignment(
        "encode_q5_matmul_tensor_w5a8_typed",
        out,
        0,
        rows,
        out_features,
        out_features,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.codes(), "x.codes", out, "out")?;
    super::activation::ensure_disjoint_buffers(x.scales(), "x.scales", out, "out")?;

    let (kernel, bm, bn) = match (rows <= 64, bf16_out) {
        (true, false) => (Q5_MATMUL_TENSOR_W5A8_M64_KERNEL, 64usize, 64usize),
        (true, true) => (Q5_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL, 64usize, 64usize),
        (false, false) => (Q5_MATMUL_TENSOR_W5A8_KERNEL, 128usize, 32usize),
        (false, true) => (Q5_MATMUL_TENSOR_W5A8_BF16_KERNEL, 128usize, 32usize),
    };
    let total_tiles = out_features.div_ceil(bn) * rows.div_ceil(bm);
    let groups_x = total_tiles.min(16);
    let groups_y = total_tiles.div_ceil(16);

    encoder.bind(0, x.codes());
    encoder.bind(1, x.scales());
    encoder.bind(2, packed);
    encoder.bind(3, w_scales);
    encoder.bind(4, w_biases);
    encoder.bind(5, out);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            w_in as u32,
        ],
    );
    encoder.set_u32(7, x.storage_rows() as u32);
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, 128)?;
    Ok(kernel)
}

/// Encode row-major `Q8G64` `W8A8` (`int8 x int8 -> int32`) TensorOps prefill matmul
/// (`q8_matmul_tensor_w8a8*`) consuming a typed [`super::activation::W4A8Int8Act`].
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_matmul_tensor_w8a8_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::W4A8Int8Act,
    out_features: usize,
    weight_in: usize,
    packed: &Buffer,
    w_scales: &Buffer,
    w_biases: &Buffer,
    out: &Buffer,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    let w_in = if weight_in == 0 {
        in_features
    } else {
        weight_in
    };
    if out_features == 0 || w_in < in_features || !w_in.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "encode_q8_matmul_tensor_w8a8_typed invalid dimensions out={out_features} in={in_features} weight_in={w_in}"
        )));
    }
    if !x.codes().span.start().is_multiple_of(16)
        || !x.scales().span.start().is_multiple_of(8)
        || !packed.span.start().is_multiple_of(8)
        || !w_scales.span.start().is_multiple_of(2)
        || !w_biases.span.start().is_multiple_of(2)
    {
        return Err(GpuError::Encode(
            "encode_q8_matmul_tensor_w8a8_typed buffer alignment violation".into(),
        ));
    }
    let req_packed = out_features
        .checked_mul(w_in)
        .ok_or_else(|| GpuError::Encode("q8 w8a8 packed byte overflow".into()))?;
    let req_sb = out_features
        .checked_mul(w_in / Q4_GROUP)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode("q8 w8a8 scale byte overflow".into()))?;
    if packed.len() < req_packed || w_scales.len() < req_sb || w_biases.len() < req_sb {
        return Err(GpuError::Encode(
            "encode_q8_matmul_tensor_w8a8_typed weight buffer too small".into(),
        ));
    }
    validate_out_buffer_alignment(
        "encode_q8_matmul_tensor_w8a8_typed",
        out,
        0,
        rows,
        out_features,
        out_features,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.codes(), "x.codes", out, "out")?;
    super::activation::ensure_disjoint_buffers(x.scales(), "x.scales", out, "out")?;

    let (kernel, bm, bn) = match (rows <= 64, bf16_out) {
        (true, false) => (Q8_MATMUL_TENSOR_W8A8_M64_KERNEL, 64usize, 64usize),
        (true, true) => (Q8_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL, 64usize, 64usize),
        (false, false) => (Q8_MATMUL_TENSOR_W8A8_KERNEL, 128usize, 32usize),
        (false, true) => (Q8_MATMUL_TENSOR_W8A8_BF16_KERNEL, 128usize, 32usize),
    };
    let total_tiles = out_features.div_ceil(bn) * rows.div_ceil(bm);
    let groups_x = total_tiles.min(16);
    let groups_y = total_tiles.div_ceil(16);

    encoder.bind(0, x.codes());
    encoder.bind(1, x.scales());
    encoder.bind(2, packed);
    encoder.bind(3, w_scales);
    encoder.bind(4, w_biases);
    encoder.bind(5, out);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            out_features as u32,
            in_features as u32,
            w_in as u32,
        ],
    );
    encoder.set_u32(7, x.storage_rows() as u32);
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, 128)?;
    Ok(kernel)
}

/// Encode coalesced planar `Q8G64` `W8A8` (`int8 x int8 -> int32`) TensorOps prefill matmul
/// (`q8_planar_matmul_tensor_w8a8*`) consuming a typed [`super::activation::W4A8Int8Act`].
pub fn encode_q8_planar_matmul_tensor_w8a8_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::W4A8Int8Act,
    weight: &PlanarQ8Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_q8_planar_matmul_tensor_w8a8_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.codes().span.start().is_multiple_of(16) || !x.scales().span.start().is_multiple_of(8) {
        return Err(GpuError::Encode(
            "encode_q8_planar_matmul_tensor_w8a8_typed activation alignment violation".into(),
        ));
    }
    weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_q8_planar_matmul_tensor_w8a8_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.codes(), "x.codes", out, "out")?;
    super::activation::ensure_disjoint_buffers(x.scales(), "x.scales", out, "out")?;

    let (kernel, bm, bn) = match (rows <= 64, bf16_out) {
        (true, false) => (Q8_PLANAR_MATMUL_TENSOR_W8A8_M64_KERNEL, 64usize, 64usize),
        (true, true) => (
            Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL,
            64usize,
            64usize,
        ),
        (false, false) => (Q8_PLANAR_MATMUL_TENSOR_W8A8_KERNEL, 128usize, 32usize),
        (false, true) => (Q8_PLANAR_MATMUL_TENSOR_W8A8_BF16_KERNEL, 128usize, 32usize),
    };
    let total_tiles = weight.out_features.div_ceil(bn) * rows.div_ceil(bm);
    let groups_x = total_tiles.min(16);
    let groups_y = total_tiles.div_ceil(16);

    encoder.bind(0, x.codes());
    encoder.bind(1, x.scales());
    encoder.bind_at(2, &weight.storage, weight.plane_offset);
    encoder.bind_at(3, &weight.storage, weight.meta_offset);
    encoder.bind(4, out);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.set_u32(6, x.storage_rows() as u32);
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, 128)?;
    Ok(kernel)
}

/// Encode planar `Q5G64` centered `W5A8` (`int8 x int8 -> int32`) TensorOps prefill matmul
/// (`q5_planar_matmul_tensor_w5a8*`) consuming [`super::activation::W4A8Int8Act`] and [`PlanarQ5Weight`].
pub fn encode_q5_planar_matmul_tensor_w5a8_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::W4A8Int8Act,
    weight: &PlanarQ5Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_q5_planar_matmul_tensor_w5a8_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.codes().span.start().is_multiple_of(16) || !x.scales().span.start().is_multiple_of(8) {
        return Err(GpuError::Encode(
            "encode_q5_planar_matmul_tensor_w5a8_typed activation alignment violation".into(),
        ));
    }
    weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_q5_planar_matmul_tensor_w5a8_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.codes(), "x.codes", out, "out")?;
    super::activation::ensure_disjoint_buffers(x.scales(), "x.scales", out, "out")?;

    let (kernel, bm, bn) = match (rows <= 64, bf16_out) {
        (true, false) => (Q5_PLANAR_MATMUL_TENSOR_W5A8_M64_KERNEL, 64usize, 64usize),
        (true, true) => (
            Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL,
            64usize,
            64usize,
        ),
        (false, false) => (Q5_PLANAR_MATMUL_TENSOR_W5A8_KERNEL, 128usize, 32usize),
        (false, true) => (Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_KERNEL, 128usize, 32usize),
    };
    let total_tiles = weight.out_features.div_ceil(bn) * rows.div_ceil(bm);
    let groups_x = total_tiles.min(16);
    let groups_y = total_tiles.div_ceil(16);

    encoder.bind(0, x.codes());
    encoder.bind(1, x.scales());
    encoder.bind_at(2, &weight.storage, weight.lo_offset);
    encoder.bind_at(3, &weight.storage, weight.hi_offset);
    encoder.bind_at(4, &weight.storage, weight.meta_offset);
    encoder.bind(5, out);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.set_u32(7, x.storage_rows() as u32);
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, 128)?;
    Ok(kernel)
}

/// Encode planar `Q6G64` `W6A8` (`int8 x int8 -> int32`) TensorOps prefill matmul
/// (`q6_planar_matmul_tensor_w6a8*`) consuming [`super::activation::W4A8Int8Act`] and [`PlanarQ6Weight`].
pub fn encode_q6_planar_matmul_tensor_w6a8_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::W4A8Int8Act,
    weight: &PlanarQ6Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_q6_planar_matmul_tensor_w6a8_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.codes().span.start().is_multiple_of(16) || !x.scales().span.start().is_multiple_of(8) {
        return Err(GpuError::Encode(
            "encode_q6_planar_matmul_tensor_w6a8_typed activation alignment violation".into(),
        ));
    }
    weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_q6_planar_matmul_tensor_w6a8_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.codes(), "x.codes", out, "out")?;
    super::activation::ensure_disjoint_buffers(x.scales(), "x.scales", out, "out")?;

    let (kernel, bm, bn) = match (rows <= 64, bf16_out) {
        (true, false) => (Q6_PLANAR_MATMUL_TENSOR_W6A8_M64_KERNEL, 64usize, 64usize),
        (true, true) => (
            Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_M64_KERNEL,
            64usize,
            64usize,
        ),
        (false, false) => (Q6_PLANAR_MATMUL_TENSOR_W6A8_KERNEL, 128usize, 32usize),
        (false, true) => (Q6_PLANAR_MATMUL_TENSOR_W6A8_BF16_KERNEL, 128usize, 32usize),
    };
    let total_tiles = weight.out_features.div_ceil(bn) * rows.div_ceil(bm);
    let groups_x = total_tiles.min(16);
    let groups_y = total_tiles.div_ceil(16);

    encoder.bind(0, x.codes());
    encoder.bind(1, x.scales());
    encoder.bind_at(2, &weight.storage, weight.lo_offset);
    encoder.bind_at(3, &weight.storage, weight.hi_offset);
    encoder.bind_at(4, &weight.storage, weight.meta_offset);
    encoder.bind(5, out);
    encoder.set_u32x4(
        6,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.set_u32(7, x.storage_rows() as u32);
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, 128)?;
    Ok(kernel)
}

/// Weight operand for one leg of [`encode_planar_siblings_bf16a_typed`] / [`encode_planar_siblings_f16a_typed`].
#[derive(Clone, Copy, Debug)]
pub enum PlanarSiblingWeight<'a> {
    PlanarQ6(&'a PlanarQ6Weight),
    PlanarQ8(&'a PlanarQ8Weight),
    PlanarBf16(&'a PlanarBf16Weight),
    DenseBf16 {
        weight: &'a Buffer,
        out_features: usize,
        in_features: usize,
    },
}

/// One output projection leg in a fused multi-segment prefill sibling dispatch (`q|k|v`, `qkv|z|ab`, `gate|up`).
#[derive(Clone, Copy, Debug)]
pub struct PlanarSiblingLeg<'a> {
    pub weight: PlanarSiblingWeight<'a>,
    pub out: &'a Buffer,
    pub out_byte_offset: usize,
    pub out_stride: usize,
}

impl<'a> PlanarSiblingLeg<'a> {
    /// Construct a leg writing to a dedicated contiguous `[rows, out_features]` output buffer.
    pub const fn contiguous(weight: PlanarSiblingWeight<'a>, out: &'a Buffer) -> Self {
        Self {
            weight,
            out,
            out_byte_offset: 0,
            out_stride: 0,
        }
    }
}

metal_params! {
    /// Mirrors `struct PlanarSiblingSegDesc` in `crates/metal/kernels/nn_linear_tensor.metal`.
    #[derive(Default)]
    struct PlanarSiblingSegDescHost {
        n_cols: u32,
        out_stride: u32,
        tile_start: u32,
        tile_end_and_fmt: u32,
        hi_vec16_off: u32,
        meta_vec16_off: u32,
    }
}

metal_params! {
    /// Mirrors `struct PlanarSiblingParams` in `crates/metal/kernels/nn_linear_tensor.metal`.
    #[derive(Default)]
    struct PlanarSiblingParamsHost {
        rows: u32,
        in_features: u32,
        total_tiles: u32,
        num_segs: u32,
        segs: [PlanarSiblingSegDescHost; 4],
    }
}

metal_params! {
    /// Mirrors `struct Q8PlanarHcDownSiluInjectParams` in `crates/metal/kernels/nn_linear_tensor.metal`.
    struct Q8PlanarHcDownSiluInjectParams {
        rows: u32,
        lowrank: u32,
        num_streams: u32,
        in_features: u32,
        inv_scale: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct PlanarGateUpSwigluParams` in `crates/metal/kernels/nn_linear_tensor.metal`.
    struct PlanarGateUpSwigluParams {
        rows: u32,
        out_features: u32,
        in_features: u32,
        out_stride: u32,
        gate_fmt: u32,
        gate_hi_vec16_off: u32,
        gate_meta_vec16_off: u32,
        up_fmt: u32,
        up_hi_vec16_off: u32,
        up_meta_vec16_off: u32,
        pad0: u32,
        pad1: u32,
    }
}

const _: () = {
    assert!(size_of::<PlanarSiblingSegDescHost>() == 24);
    assert!(size_of::<PlanarSiblingParamsHost>() == 112);
    assert!(size_of::<Q8PlanarHcDownSiluInjectParams>() == 32);
    assert!(size_of::<PlanarGateUpSwigluParams>() == 48);
};

struct PreparedPlanarSiblings<'a> {
    params: PlanarSiblingParamsHost,
    w_binds: [(&'a Buffer, usize); 4],
    out_binds: [(&'a Buffer, usize); 4],
}

fn prepare_planar_siblings<'a>(
    act_buf: &Buffer,
    rows: usize,
    in_features: usize,
    legs: &[PlanarSiblingLeg<'a>],
    bf16_out: bool,
    tile_cols: usize,
) -> Result<PreparedPlanarSiblings<'a>, GpuError> {
    if legs.is_empty() || legs.len() > 4 {
        return Err(GpuError::Encode(format!(
            "encode_planar_siblings requires 1..=4 legs, got {}",
            legs.len()
        )));
    }
    if rows == 0 || in_features == 0 || !in_features.is_multiple_of(Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "encode_planar_siblings invalid input shape ({rows}, {in_features})"
        )));
    }
    if !act_buf.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_planar_siblings activation alignment violation (requires 16B)".into(),
        ));
    }

    let first_out = (legs[0].out, legs[0].out_byte_offset);
    let first_w = match legs[0].weight {
        PlanarSiblingWeight::PlanarQ6(w) => (&w.storage, w.lo_offset),
        PlanarSiblingWeight::PlanarQ8(w) => (&w.storage, w.plane_offset),
        PlanarSiblingWeight::PlanarBf16(w) => (&w.storage, w.plane_offset),
        PlanarSiblingWeight::DenseBf16 { weight, .. } => (weight, 0usize),
    };
    let mut w_binds = [first_w; 4];
    let mut out_binds = [first_out; 4];
    let mut segs = [PlanarSiblingSegDescHost::default(); 4];
    let mut tile_cursor = 0usize;

    for (i, leg) in legs.iter().enumerate() {
        let (n_cols, fmt, w_buf, w_off, hi_vec16_off, meta_vec16_off) = match leg.weight {
            PlanarSiblingWeight::PlanarQ6(w) => {
                if w.in_features != in_features {
                    return Err(GpuError::Encode(format!(
                        "encode_planar_siblings leg {i} PlanarQ6 in_features ({}) != {in_features}",
                        w.in_features
                    )));
                }
                w.validate()?;
                let hi_rel = w.hi_offset - w.lo_offset;
                let meta_rel = w.meta_offset - w.lo_offset;
                if !hi_rel.is_multiple_of(16) || !meta_rel.is_multiple_of(16) {
                    return Err(GpuError::Encode(
                        "encode_planar_siblings PlanarQ6 section offset not 16B-aligned".into(),
                    ));
                }
                (
                    w.out_features,
                    0u32,
                    &w.storage,
                    w.lo_offset,
                    (hi_rel >> 4) as u32,
                    (meta_rel >> 4) as u32,
                )
            }
            PlanarSiblingWeight::PlanarQ8(w) => {
                if w.in_features != in_features {
                    return Err(GpuError::Encode(format!(
                        "encode_planar_siblings leg {i} PlanarQ8 in_features ({}) != {in_features}",
                        w.in_features
                    )));
                }
                w.validate()?;
                let meta_rel = w.meta_offset - w.plane_offset;
                if !meta_rel.is_multiple_of(16) {
                    return Err(GpuError::Encode(
                        "encode_planar_siblings PlanarQ8 meta offset not 16B-aligned".into(),
                    ));
                }
                (
                    w.out_features,
                    1u32,
                    &w.storage,
                    w.plane_offset,
                    0u32,
                    (meta_rel >> 4) as u32,
                )
            }
            PlanarSiblingWeight::PlanarBf16(w) => {
                if w.in_features != in_features {
                    return Err(GpuError::Encode(format!(
                        "encode_planar_siblings leg {i} PlanarBf16 in_features ({}) != {in_features}",
                        w.in_features
                    )));
                }
                w.validate()?;
                (w.out_features, 3u32, &w.storage, w.plane_offset, 0u32, 0u32)
            }
            PlanarSiblingWeight::DenseBf16 {
                weight,
                out_features,
                in_features: w_in,
            } => {
                if out_features == 0 || w_in != in_features {
                    return Err(GpuError::Encode(format!(
                        "encode_planar_siblings leg {i} DenseBf16 invalid shape ({out_features}, {w_in}) for K={in_features}"
                    )));
                }
                if !weight.span.start().is_multiple_of(8)
                    || weight.len() < out_features * in_features * 2
                {
                    return Err(GpuError::Encode(format!(
                        "encode_planar_siblings leg {i} DenseBf16 alignment or size violation"
                    )));
                }
                (out_features, 2u32, weight, 0usize, 0u32, 0u32)
            }
        };

        let stride = if leg.out_stride == 0 {
            n_cols
        } else {
            leg.out_stride
        };
        validate_out_buffer_alignment(
            "encode_planar_siblings",
            leg.out,
            leg.out_byte_offset,
            rows,
            n_cols,
            stride,
            bf16_out,
        )?;
        super::activation::ensure_disjoint_buffers(act_buf, "x_act", leg.out, "leg.out")?;

        let seg_tiles = n_cols.div_ceil(tile_cols);
        let tile_start = tile_cursor;
        let tile_end = tile_start + seg_tiles;
        tile_cursor = tile_end;

        w_binds[i] = (w_buf, w_off);
        out_binds[i] = (leg.out, leg.out_byte_offset);
        segs[i] = PlanarSiblingSegDescHost {
            n_cols: n_cols as u32,
            out_stride: stride as u32,
            tile_start: tile_start as u32,
            tile_end_and_fmt: ((tile_end as u32) << 2) | (fmt & 3),
            hi_vec16_off,
            meta_vec16_off,
        };
    }

    let params = PlanarSiblingParamsHost {
        rows: rows as u32,
        in_features: in_features as u32,
        total_tiles: tile_cursor as u32,
        num_segs: legs.len() as u32,
        segs,
    };
    Ok(PreparedPlanarSiblings {
        params,
        w_binds,
        out_binds,
    })
}

/// Encode fused multi-segment sibling projections (`q|k|v`, `qkv|z|ab`, `gate|up`) reading
/// [`super::activation::RawBf16Act`] once in a single kernel launch.
pub fn encode_planar_siblings_bf16a_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawBf16Act,
    legs: &[PlanarSiblingLeg<'_>],
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    if x.rows() <= 32 {
        let probe = if bf16_out {
            PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL
        } else {
            PLANAR_SIBLING_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL
        };
        if encoder.device.pipelines.contains_key(probe) {
            return encode_planar_siblings_bf16a_m16_typed(encoder, x, legs, bf16_out);
        }
    }
    let PreparedPlanarSiblings {
        params,
        w_binds,
        out_binds,
    } = prepare_planar_siblings(
        x.buf(),
        x.rows(),
        x.cols(),
        legs,
        bf16_out,
        PLANAR_TILE_COLS,
    )?;
    let (kernel, bm) = match (x.rows() <= 64, bf16_out) {
        (true, false) => (PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M64_KERNEL, 64usize),
        (true, true) => (PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL, 64usize),
        (false, false) => (PLANAR_SIBLING_MATMUL_TENSOR_BF16A_M128_KERNEL, 128usize),
        (false, true) => (
            PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL,
            128usize,
        ),
    };
    encoder.bind(0, x.buf());
    for i in 0..4 {
        encoder.bind_at(1 + i, w_binds[i].0, w_binds[i].1);
        encoder.bind_at(5 + i, out_binds[i].0, out_binds[i].1);
    }
    encoder.set_bytes(9, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        params.total_tiles as usize,
        x.rows().div_ceil(bm),
        128,
    )?;
    Ok(kernel)
}

/// Select the small-M (`rows <= 32`) Metal 4 schedule and kernel name for an all-`PlanarBf16`
/// sibling projection based on row count and `in_features`.
///
/// Selects `sk8_r8` for `rows <= 8 && in_features >= 1024` (`k_groups >= 16`, so all 8 simdgroups
/// get >= 2 64-col K-groups for double-buffered latency hiding), and keeps `sk4_{r8,m16,r32}`
/// elsewhere (avoiding 2-pass `HAS_UPPER_HALF` reduction overhead at `M = 16..32` and keeping
/// `in_features < 1024` at >= 2 K-groups/simdgroup).
pub fn bf16_planar_sibling_m16_schedule_and_kernel(
    rows: usize,
    in_features: usize,
) -> (PlanarM16Schedule, &'static str) {
    if rows <= 8 {
        if in_features >= 1024 {
            (
                PlanarM16Schedule::Sk8M16,
                BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
            )
        } else {
            (
                PlanarM16Schedule::Sk4M16,
                BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
            )
        }
    } else if rows <= 16 {
        (
            PlanarM16Schedule::Sk4M16,
            BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
        )
    } else {
        (
            PlanarM16Schedule::Sk4R32,
            BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
        )
    }
}

/// Encode fused multi-segment sibling projections (`q|k|v`, `qkv|z|ab`, `gate|up`) reading
/// [`super::activation::RawF16Act`] once in a single kernel launch.
pub fn encode_planar_siblings_f16a_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawF16Act,
    legs: &[PlanarSiblingLeg<'_>],
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    if x.rows() <= 32 {
        let all_planar_bf16 = legs
            .iter()
            .all(|l| matches!(l.weight, PlanarSiblingWeight::PlanarBf16(_)));
        let (sched, probe) = if all_planar_bf16 && !bf16_out {
            bf16_planar_sibling_m16_schedule_and_kernel(x.rows(), x.cols())
        } else {
            let total_sub_tiles: usize = legs
                .iter()
                .map(|l| match l.weight {
                    PlanarSiblingWeight::PlanarQ6(w) => w.out_features.div_ceil(32),
                    PlanarSiblingWeight::PlanarQ8(w) => w.out_features.div_ceil(32),
                    PlanarSiblingWeight::PlanarBf16(w) => w.out_features.div_ceil(32),
                    PlanarSiblingWeight::DenseBf16 { out_features, .. } => {
                        out_features.div_ceil(32)
                    }
                })
                .sum();
            let sched = if total_sub_tiles > 80 {
                PlanarM16Schedule::Sk4M16
            } else {
                PlanarM16Schedule::Sk8M16
            };
            let probe = if bf16_out {
                PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL
            } else if x.rows() <= 8 {
                match sched {
                    PlanarM16Schedule::Sk4M16 => PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
                    _ => PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
                }
            } else {
                match sched {
                    PlanarM16Schedule::Sk4M16 => PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
                    _ => PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
                }
            };
            (sched, probe)
        };
        if encoder.device.pipelines.contains_key(probe) {
            return encode_planar_siblings_f16a_m16_typed(encoder, x, legs, bf16_out, sched);
        }
    }
    let PreparedPlanarSiblings {
        params,
        w_binds,
        out_binds,
    } = prepare_planar_siblings(
        x.buf(),
        x.rows(),
        x.cols(),
        legs,
        bf16_out,
        PLANAR_TILE_COLS,
    )?;
    let (kernel, bm) = match (x.rows() <= 64, bf16_out) {
        (true, false) => (PLANAR_SIBLING_MATMUL_TENSOR_F16A_M64_KERNEL, 64usize),
        (true, true) => (PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M64_KERNEL, 64usize),
        (false, false) => (PLANAR_SIBLING_MATMUL_TENSOR_F16A_M128_KERNEL, 128usize),
        (false, true) => (PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_M128_KERNEL, 128usize),
    };
    encoder.bind(0, x.buf());
    for i in 0..4 {
        encoder.bind_at(1 + i, w_binds[i].0, w_binds[i].1);
        encoder.bind_at(5 + i, out_binds[i].0, out_binds[i].1);
    }
    encoder.set_bytes(9, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        params.total_tiles as usize,
        x.rows().div_ceil(bm),
        128,
    )?;
    Ok(kernel)
}

/// Split-K schedule for register-direct planar `M16`/`R32` verify kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanarM16Schedule {
    /// 4 simdgroups (`128` threads), `BM = 16` (`4 KiB` `_r8` fast path when `rows <= 8`).
    Sk4M16,
    /// 8 simdgroups (`256` threads), `BM = 16` (`8 KiB` `_r8` fast path when `rows <= 8`).
    Sk8M16,
    /// 4 simdgroups (`128` threads), `BM = 32` (`2 x 16` row blocks reading weights once).
    Sk4R32,
    /// 8 simdgroups (`256` threads), `BM = 32` (`2 x 16` row blocks reading weights once).
    Sk8R32,
}

/// Encode register-direct planar `Q6G64` `M16`/`R32` verify matmul consuming [`super::activation::RawF16Act`].
pub fn encode_q6_planar_matmul_f16a_m16_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawF16Act,
    weight: &PlanarQ6Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
    schedule: PlanarM16Schedule,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_q6_planar_matmul_f16a_m16_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_q6_planar_matmul_f16a_m16_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_q6_planar_matmul_f16a_m16_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_f16", out, "out")?;

    let (kernel, bm, threads) = match (schedule, bf16_out, rows <= 8) {
        (PlanarM16Schedule::Sk4M16, false, true) => (
            Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
            16usize,
            128usize,
        ),
        (PlanarM16Schedule::Sk4M16, false, false) => (
            Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
            16usize,
            128usize,
        ),
        (PlanarM16Schedule::Sk8M16, false, true) => (
            Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
            16usize,
            256usize,
        ),
        (PlanarM16Schedule::Sk8M16, false, false) => (
            Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
            16usize,
            256usize,
        ),
        (PlanarM16Schedule::Sk4R32, false, _) => (
            Q6_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
            32usize,
            128usize,
        ),
        (PlanarM16Schedule::Sk8R32, false, _) => (
            Q6_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
            32usize,
            256usize,
        ),
        (_, true, _) => (
            Q6_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
            16usize,
            256usize,
        ),
    };
    let sub_tiles = weight.out_features.div_ceil(32);
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.lo_offset);
    encoder.bind_at(2, &weight.storage, weight.hi_offset);
    encoder.bind_at(3, &weight.storage, weight.meta_offset);
    encoder.bind(4, out);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, sub_tiles, rows.div_ceil(bm), threads)?;
    Ok(kernel)
}

/// Encode register-direct planar `Q8G64` `M16`/`R32` verify matmul consuming [`super::activation::RawF16Act`].
pub fn encode_q8_planar_matmul_f16a_m16_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawF16Act,
    weight: &PlanarQ8Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
    schedule: PlanarM16Schedule,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_q8_planar_matmul_f16a_m16_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_q8_planar_matmul_f16a_m16_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_q8_planar_matmul_f16a_m16_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_f16", out, "out")?;

    let (kernel, bm, threads) = match (schedule, bf16_out, rows <= 8) {
        (PlanarM16Schedule::Sk4M16, false, true) => (
            Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
            16usize,
            128usize,
        ),
        (PlanarM16Schedule::Sk4M16, false, false) => (
            Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
            16usize,
            128usize,
        ),
        (PlanarM16Schedule::Sk8M16, false, true) => (
            Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
            16usize,
            256usize,
        ),
        (PlanarM16Schedule::Sk8M16, false, false) => (
            Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
            16usize,
            256usize,
        ),
        (PlanarM16Schedule::Sk4R32, false, _) => (
            Q8_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
            32usize,
            128usize,
        ),
        (PlanarM16Schedule::Sk8R32, false, _) => (
            Q8_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
            32usize,
            256usize,
        ),
        (_, true, _) => (
            Q8_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
            16usize,
            256usize,
        ),
    };
    let sub_tiles = weight.out_features.div_ceil(32);
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.plane_offset);
    encoder.bind_at(2, &weight.storage, weight.meta_offset);
    encoder.bind(3, out);
    encoder.set_u32x4(
        4,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, sub_tiles, rows.div_ceil(bm), threads)?;
    Ok(kernel)
}

/// Minimum byte length of the `partials` scratch buffer required by
/// [`encode_q8_planar_hc_down_silu_inject_tensor_r8_sk8_typed`].
pub const fn q8_planar_hc_down_r8_sk8_partials_bytes(
    rows: usize,
    lowrank: usize,
    num_streams: usize,
) -> usize {
    let n_sub_tiles = (lowrank + num_streams).div_ceil(32);
    n_sub_tiles * 4 * rows * 32 * size_of::<f32>()
}

/// Minimum byte length of the zero-initialized `counters` buffer required by
/// [`encode_q8_planar_hc_down_silu_inject_tensor_r8_sk8_typed`].
pub const fn q8_planar_hc_down_r8_sk8_counters_bytes(lowrank: usize, num_streams: usize) -> usize {
    let n_sub_tiles = (lowrank + num_streams).div_ceil(32);
    n_sub_tiles * size_of::<u32>()
}

/// Encode fused 2D Split-K (`K_SPLITS = 4` x `SK = 8`, `256` threads, `8.0 KiB` TG SRAM ->
/// single-wave `36` TGs on 40 cores at `out = 288`) planar `Q8G64` hyper-connection
/// `down(+inject)` + `inv_scale` + `SiLU` -> raw FP16 `down_half` + optional `2 * sigmoid` ->
/// FP32 `inject_out` (`rows in 1..=8`).
///
/// The last-arriving threadgroup per 32-col output tile reduces its in-register `own` partial
/// with the other `3` splits from `coherent(device)` `partials` and resets
/// `counters[sub_tile] = 0` before returning, so `counters` (zero-initialized once at
/// allocation) may be reused safely across sequential HC blocks within the same command buffer.
#[allow(clippy::too_many_arguments)]
pub fn encode_q8_planar_hc_down_silu_inject_tensor_r8_sk8_typed(
    encoder: &Encoder<'_>,
    lowrank: usize,
    num_streams: usize,
    inv_scale: f32,
    x: &super::activation::RawF16Act,
    weight: &PlanarQ8Weight,
    partials: &Buffer,
    counters: &Buffer,
    down_half_out: &Buffer,
    inject_out: Option<&Buffer>,
) -> Result<super::activation::RawF16Act, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    let out_features = lowrank
        .checked_add(num_streams)
        .ok_or_else(|| GpuError::Encode("q8_planar_hc_down_r8_sk8 out_features overflow".into()))?;
    if rows == 0
        || rows > 8
        || lowrank == 0
        || !lowrank.is_multiple_of(64)
        || num_streams > 32
        || in_features == 0
        || !in_features.is_multiple_of(64)
        || weight.in_features != in_features
        || weight.out_features != out_features
        || !inv_scale.is_finite()
    {
        return Err(GpuError::Encode(format!(
            "q8_planar_hc_down_silu_inject_tensor_r8_sk8 invalid dims: rows={rows}, lowrank={lowrank}, streams={num_streams}, in={in_features}, weight=({}, {})",
            weight.out_features, weight.in_features
        )));
    }
    if (num_streams > 0) != inject_out.is_some() {
        return Err(GpuError::Encode(
            "q8_planar_hc_down_silu_inject_tensor_r8_sk8 inject_out presence must match num_streams > 0"
                .into(),
        ));
    }
    if !x.buf().span.start().is_multiple_of(16)
        || !partials.span.start().is_multiple_of(16)
        || !counters.span.start().is_multiple_of(4)
        || !down_half_out.span.start().is_multiple_of(16)
    {
        return Err(GpuError::Encode(
            "q8_planar_hc_down_silu_inject_tensor_r8_sk8 requires 16B-aligned x/partials/down_half and 4B-aligned counters"
                .into(),
        ));
    }
    weight.validate()?;

    let partials_need = q8_planar_hc_down_r8_sk8_partials_bytes(rows, lowrank, num_streams);
    let counters_need = q8_planar_hc_down_r8_sk8_counters_bytes(lowrank, num_streams);
    let down_need = rows * lowrank * size_of::<u16>();
    if partials.len() < partials_need
        || counters.len() < counters_need
        || down_half_out.len() < down_need
    {
        return Err(GpuError::Encode(
            "q8_planar_hc_down_silu_inject_tensor_r8_sk8 buffer too small".into(),
        ));
    }
    super::activation::ensure_disjoint_buffers(x.buf(), "x_f16", partials, "partials")?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_f16", down_half_out, "down_half_out")?;
    super::activation::ensure_disjoint_buffers(partials, "partials", counters, "counters")?;
    super::activation::ensure_disjoint_buffers(
        partials,
        "partials",
        down_half_out,
        "down_half_out",
    )?;
    let inj_buf = if let Some(inj) = inject_out {
        let inj_need = rows * num_streams * size_of::<f32>();
        if inj.len() < inj_need {
            return Err(GpuError::Encode(
                "q8_planar_hc_down_silu_inject_tensor_r8_sk8 inject_out buffer too small".into(),
            ));
        }
        super::activation::ensure_disjoint_buffers(down_half_out, "down_half_out", inj, "inject")?;
        inj
    } else {
        partials
    };

    let dst = super::activation::RawF16Act::unpadded(down_half_out.clone(), rows, lowrank)?;
    let params = Q8PlanarHcDownSiluInjectParams {
        rows: rows as u32,
        lowrank: lowrank as u32,
        num_streams: num_streams as u32,
        in_features: in_features as u32,
        inv_scale,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    let n_sub_tiles = out_features.div_ceil(32);
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.plane_offset);
    encoder.bind_at(2, &weight.storage, weight.meta_offset);
    encoder.bind(3, partials);
    encoder.bind(4, counters);
    encoder.bind(5, down_half_out);
    encoder.bind(6, inj_buf);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups(
        Q8_PLANAR_HC_DOWN_SILU_INJECT_TENSOR_R8_SK8_KERNEL,
        n_sub_tiles,
        4,
        256,
    )?;
    Ok(dst)
}

/// Encode fused 4-stream planar `Q8G64` hyper-connection `input_mix_up` + `sigmoid`-gated stream
/// reduction (`rows in 1..=8`, `256` threads = `4` streams x `SK = 2`, `8.0 KiB` TG SRAM,
/// single barrier), reading `norm_half` directly and optionally emitting contiguous raw FP16
/// `mixed_half`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_up_gated_mix_planar_q8_r8_typed(
    encoder: &Encoder<'_>,
    hidden_size: usize,
    inv_num_streams: f32,
    down_half: &super::activation::RawF16Act,
    up_weight: &PlanarQ8Weight,
    norm_half: &super::activation::RawF16Act,
    mixed_out: &Buffer,
    mixed_half_out: Option<&Buffer>,
) -> Result<Option<super::activation::RawF16Act>, GpuError> {
    let rows = down_half.rows();
    let lowrank = down_half.cols();
    let hc_hidden = 4usize
        .checked_mul(hidden_size)
        .ok_or_else(|| GpuError::Encode("hc_up_gated_mix_planar_q8_r8 hidden overflow".into()))?;
    if rows == 0
        || rows > 8
        || hidden_size == 0
        || !hidden_size.is_multiple_of(64)
        || lowrank == 0
        || !lowrank.is_multiple_of(64)
        || norm_half.rows() != rows
        || norm_half.cols() != hc_hidden
        || up_weight.out_features != hc_hidden
        || up_weight.in_features != lowrank
        || !inv_num_streams.is_finite()
    {
        return Err(GpuError::Encode(format!(
            "hc_up_gated_mix_planar_q8_r8 invalid dims: rows={rows}, hidden={hidden_size}, lowrank={lowrank}, norm=({}, {}), weight=({}, {})",
            norm_half.rows(),
            norm_half.cols(),
            up_weight.out_features,
            up_weight.in_features
        )));
    }
    if !down_half.buf().span.start().is_multiple_of(16)
        || !norm_half.buf().span.start().is_multiple_of(16)
        || !mixed_out.span.start().is_multiple_of(16)
    {
        return Err(GpuError::Encode(
            "hc_up_gated_mix_planar_q8_r8 requires 16B-aligned down_half, norm_half, and mixed_out"
                .into(),
        ));
    }
    up_weight.validate()?;
    let mixed_bytes = rows * hidden_size * size_of::<f32>();
    if mixed_out.len() < mixed_bytes {
        return Err(GpuError::Encode(
            "hc_up_gated_mix_planar_q8_r8 mixed_out buffer too small".into(),
        ));
    }
    super::activation::ensure_disjoint_buffers(
        down_half.buf(),
        "down_half",
        mixed_out,
        "mixed_out",
    )?;
    super::activation::ensure_disjoint_buffers(
        norm_half.buf(),
        "norm_half",
        mixed_out,
        "mixed_out",
    )?;

    let (flags, mixed_half_buf, mixed_act) = if let Some(mh) = mixed_half_out {
        if !mh.span.start().is_multiple_of(16) {
            return Err(GpuError::Encode(
                "hc_up_gated_mix_planar_q8_r8 requires 16B-aligned mixed_half_out".into(),
            ));
        }
        let mh_bytes = rows * hidden_size * size_of::<u16>();
        if mh.len() < mh_bytes {
            return Err(GpuError::Encode(
                "hc_up_gated_mix_planar_q8_r8 mixed_half_out buffer too small".into(),
            ));
        }
        super::activation::ensure_disjoint_buffers(
            down_half.buf(),
            "down_half",
            mh,
            "mixed_half_out",
        )?;
        super::activation::ensure_disjoint_buffers(
            norm_half.buf(),
            "norm_half",
            mh,
            "mixed_half_out",
        )?;
        super::activation::ensure_disjoint_buffers(mixed_out, "mixed_out", mh, "mixed_half_out")?;
        let act = super::activation::RawF16Act::unpadded(mh.clone(), rows, hidden_size)?;
        (1u32, mh, Some(act))
    } else {
        (0u32, mixed_out, None)
    };

    encoder.bind(0, down_half.buf());
    encoder.bind_at(1, &up_weight.storage, up_weight.plane_offset);
    encoder.bind_at(2, &up_weight.storage, up_weight.meta_offset);
    encoder.bind(3, norm_half.buf());
    encoder.bind(4, mixed_out);
    encoder.bind(5, mixed_half_buf);
    encoder.set_u32x4(6, [rows as u32, hidden_size as u32, lowrank as u32, flags]);
    encoder.set_f32(7, inv_num_streams);
    encoder.dispatch_threadgroups(
        HC_UP_GATED_MIX_PLANAR_Q8_R8_KERNEL,
        hidden_size / 32,
        1,
        256,
    )?;
    Ok(mixed_act)
}

/// Encode register-direct planar `Q6G64` `M16` verify matmul consuming [`super::activation::RawBf16Act`].
pub fn encode_q6_planar_matmul_bf16a_m16_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawBf16Act,
    weight: &PlanarQ6Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_q6_planar_matmul_bf16a_m16_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_q6_planar_matmul_bf16a_m16_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_q6_planar_matmul_bf16a_m16_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_bf16", out, "out")?;

    let kernel = if bf16_out {
        Q6_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL
    } else {
        Q6_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL
    };
    let sub_tiles = weight.out_features.div_ceil(32);
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.lo_offset);
    encoder.bind_at(2, &weight.storage, weight.hi_offset);
    encoder.bind_at(3, &weight.storage, weight.meta_offset);
    encoder.bind(4, out);
    encoder.set_u32x4(
        5,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, sub_tiles, rows.div_ceil(16), 256)?;
    Ok(kernel)
}

/// Encode register-direct planar `Q8G64` `M16` verify matmul consuming [`super::activation::RawBf16Act`].
pub fn encode_q8_planar_matmul_bf16a_m16_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawBf16Act,
    weight: &PlanarQ8Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_q8_planar_matmul_bf16a_m16_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_q8_planar_matmul_bf16a_m16_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_q8_planar_matmul_bf16a_m16_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_bf16", out, "out")?;

    let kernel = if bf16_out {
        Q8_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL
    } else {
        Q8_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL
    };
    let sub_tiles = weight.out_features.div_ceil(32);
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.plane_offset);
    encoder.bind_at(2, &weight.storage, weight.meta_offset);
    encoder.bind(3, out);
    encoder.set_u32x4(
        4,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, sub_tiles, rows.div_ceil(16), 256)?;
    Ok(kernel)
}

/// Encode fused multi-segment planar `M16`/`R32` sibling projections (`qkv|z|a|b`, `q|k|v|idx_k`)
/// consuming [`super::activation::RawF16Act`] in a single 32-col sub-tile grid launch.
pub fn encode_planar_siblings_f16a_m16_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawF16Act,
    legs: &[PlanarSiblingLeg<'_>],
    bf16_out: bool,
    schedule: PlanarM16Schedule,
) -> Result<&'static str, GpuError> {
    let PreparedPlanarSiblings {
        params,
        w_binds,
        out_binds,
    } = prepare_planar_siblings(x.buf(), x.rows(), x.cols(), legs, bf16_out, 32)?;
    let all_planar_bf16 = legs
        .iter()
        .all(|l| matches!(l.weight, PlanarSiblingWeight::PlanarBf16(_)));
    let (kernel, bm, threads) = if all_planar_bf16 && !bf16_out {
        match (schedule, x.rows() <= 8) {
            (PlanarM16Schedule::Sk4M16, true)
                if encoder
                    .device
                    .pipelines
                    .contains_key(BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL) =>
            {
                (
                    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
                    16usize,
                    128usize,
                )
            }
            (PlanarM16Schedule::Sk4M16, false)
                if encoder
                    .device
                    .pipelines
                    .contains_key(BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL) =>
            {
                (
                    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
                    16usize,
                    128usize,
                )
            }
            (PlanarM16Schedule::Sk4R32, _)
                if encoder
                    .device
                    .pipelines
                    .contains_key(BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL) =>
            {
                (
                    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
                    32usize,
                    128usize,
                )
            }
            (PlanarM16Schedule::Sk8M16, true)
                if encoder
                    .device
                    .pipelines
                    .contains_key(BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL) =>
            {
                (
                    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
                    16usize,
                    256usize,
                )
            }
            (PlanarM16Schedule::Sk8M16, true)
                if encoder
                    .device
                    .pipelines
                    .contains_key(PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL) =>
            {
                (
                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
                    16usize,
                    256usize,
                )
            }
            (PlanarM16Schedule::Sk8M16, false)
                if encoder
                    .device
                    .pipelines
                    .contains_key(PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL) =>
            {
                (
                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
                    16usize,
                    256usize,
                )
            }
            (PlanarM16Schedule::Sk8R32, _)
                if encoder
                    .device
                    .pipelines
                    .contains_key(PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R32_KERNEL) =>
            {
                (
                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
                    32usize,
                    256usize,
                )
            }
            (_, true)
                if encoder
                    .device
                    .pipelines
                    .contains_key(BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL) =>
            {
                (
                    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
                    16usize,
                    128usize,
                )
            }
            _ if x.rows() <= 16
                && encoder
                    .device
                    .pipelines
                    .contains_key(BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL) =>
            {
                (
                    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
                    16usize,
                    128usize,
                )
            }
            _ if encoder
                .device
                .pipelines
                .contains_key(BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL) =>
            {
                (
                    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
                    32usize,
                    128usize,
                )
            }
            _ => match (schedule, x.rows() <= 8) {
                (PlanarM16Schedule::Sk4M16, true) => (
                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
                    16usize,
                    128usize,
                ),
                (PlanarM16Schedule::Sk4M16, false) => (
                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
                    16usize,
                    128usize,
                ),
                (PlanarM16Schedule::Sk8M16, true) => (
                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
                    16usize,
                    256usize,
                ),
                (PlanarM16Schedule::Sk8M16, false) => (
                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
                    16usize,
                    256usize,
                ),
                (PlanarM16Schedule::Sk4R32, _) => (
                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
                    32usize,
                    128usize,
                ),
                (PlanarM16Schedule::Sk8R32, _) => (
                    PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
                    32usize,
                    256usize,
                ),
            },
        }
    } else {
        match (schedule, bf16_out, x.rows() <= 8) {
            (PlanarM16Schedule::Sk4M16, false, true) => (
                PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
                16usize,
                128usize,
            ),
            (PlanarM16Schedule::Sk4M16, false, false) => (
                PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
                16usize,
                128usize,
            ),
            (PlanarM16Schedule::Sk8M16, false, true) => (
                PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
                16usize,
                256usize,
            ),
            (PlanarM16Schedule::Sk8M16, false, false) => (
                PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
                16usize,
                256usize,
            ),
            (PlanarM16Schedule::Sk4R32, false, _) => (
                PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
                32usize,
                128usize,
            ),
            (PlanarM16Schedule::Sk8R32, false, _) => (
                PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
                32usize,
                256usize,
            ),
            (_, true, _) => (
                PLANAR_SIBLING_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
                16usize,
                256usize,
            ),
        }
    };
    encoder.bind(0, x.buf());
    for i in 0..4 {
        encoder.bind_at(1 + i, w_binds[i].0, w_binds[i].1);
        encoder.bind_at(5 + i, out_binds[i].0, out_binds[i].1);
    }
    encoder.set_bytes(9, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        params.total_tiles as usize,
        x.rows().div_ceil(bm),
        threads,
    )?;
    Ok(kernel)
}

/// Encode fused multi-segment planar `M16` sibling projections consuming [`super::activation::RawBf16Act`].
pub fn encode_planar_siblings_bf16a_m16_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawBf16Act,
    legs: &[PlanarSiblingLeg<'_>],
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let PreparedPlanarSiblings {
        params,
        w_binds,
        out_binds,
    } = prepare_planar_siblings(x.buf(), x.rows(), x.cols(), legs, bf16_out, 32)?;
    let kernel = if bf16_out {
        PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL
    } else {
        PLANAR_SIBLING_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL
    };
    encoder.bind(0, x.buf());
    for i in 0..4 {
        encoder.bind_at(1 + i, w_binds[i].0, w_binds[i].1);
        encoder.bind_at(5 + i, out_binds[i].0, out_binds[i].1);
    }
    encoder.set_bytes(9, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        params.total_tiles as usize,
        x.rows().div_ceil(16),
        256,
    )?;
    Ok(kernel)
}

struct PlanarAffineBindDesc<'a> {
    buf: &'a Buffer,
    base_offset: usize,
    fmt: u32,
    hi_vec16_off: u32,
    meta_vec16_off: u32,
    out_features: usize,
    in_features: usize,
}

fn unpack_planar_affine_desc(w: &PlanarAffineWeight) -> Result<PlanarAffineBindDesc<'_>, GpuError> {
    match w {
        PlanarAffineWeight::Q6(q6) => {
            q6.validate()?;
            let hi_rel = q6.hi_offset - q6.lo_offset;
            let meta_rel = q6.meta_offset - q6.lo_offset;
            if !hi_rel.is_multiple_of(16) || !meta_rel.is_multiple_of(16) {
                return Err(GpuError::Encode(
                    "PlanarQ6Weight section offset not 16B-aligned".into(),
                ));
            }
            Ok(PlanarAffineBindDesc {
                buf: &q6.storage,
                base_offset: q6.lo_offset,
                fmt: 0u32,
                hi_vec16_off: (hi_rel >> 4) as u32,
                meta_vec16_off: (meta_rel >> 4) as u32,
                out_features: q6.out_features,
                in_features: q6.in_features,
            })
        }
        PlanarAffineWeight::Q8(q8) => {
            q8.validate()?;
            let meta_rel = q8.meta_offset - q8.plane_offset;
            if !meta_rel.is_multiple_of(16) {
                return Err(GpuError::Encode(
                    "PlanarQ8Weight meta offset not 16B-aligned".into(),
                ));
            }
            Ok(PlanarAffineBindDesc {
                buf: &q8.storage,
                base_offset: q8.plane_offset,
                fmt: 1u32,
                hi_vec16_off: 0u32,
                meta_vec16_off: (meta_rel >> 4) as u32,
                out_features: q8.out_features,
                in_features: q8.in_features,
            })
        }
        PlanarAffineWeight::Bf16(_) => Err(GpuError::Encode(
            "encode_planar_gate_up_swiglu only supports PlanarQ6Weight and PlanarQ8Weight".into(),
        )),
    }
}

fn encode_planar_gate_up_swiglu_common(
    encoder: &Encoder<'_>,
    act: (&Buffer, usize, usize),
    weights: (&PlanarAffineWeight, &PlanarAffineWeight),
    out_spec: (&Buffer, usize, bool),
    kernel: &'static str,
) -> Result<&'static str, GpuError> {
    let (act_buf, rows, in_features) = act;
    let (gate, up) = weights;
    let (out, out_stride, bf16_out) = out_spec;
    if !act_buf.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_planar_gate_up_swiglu activation alignment violation (requires 16B)".into(),
        ));
    }
    let g_desc = unpack_planar_affine_desc(gate)?;
    let u_desc = unpack_planar_affine_desc(up)?;
    if g_desc.in_features != in_features
        || u_desc.in_features != in_features
        || g_desc.out_features != u_desc.out_features
    {
        return Err(GpuError::Encode(format!(
            "encode_planar_gate_up_swiglu shape mismatch: x=({rows}, {in_features}), gate=({}, {}), up=({}, {})",
            g_desc.out_features, g_desc.in_features, u_desc.out_features, u_desc.in_features
        )));
    }
    let stride = if out_stride == 0 {
        g_desc.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_planar_gate_up_swiglu",
        out,
        0,
        rows,
        g_desc.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(act_buf, "x_act", out, "out")?;

    let params = PlanarGateUpSwigluParams {
        rows: rows as u32,
        out_features: g_desc.out_features as u32,
        in_features: in_features as u32,
        out_stride: stride as u32,
        gate_fmt: g_desc.fmt,
        gate_hi_vec16_off: g_desc.hi_vec16_off,
        gate_meta_vec16_off: g_desc.meta_vec16_off,
        up_fmt: u_desc.fmt,
        up_hi_vec16_off: u_desc.hi_vec16_off,
        up_meta_vec16_off: u_desc.meta_vec16_off,
        pad0: 0,
        pad1: 0,
    };
    encoder.bind(0, act_buf);
    encoder.bind_at(1, g_desc.buf, g_desc.base_offset);
    encoder.bind_at(2, u_desc.buf, u_desc.base_offset);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        g_desc.out_features.div_ceil(32),
        rows.div_ceil(64),
        128,
    )?;
    Ok(kernel)
}

/// Encode 1-pass fused `SiLU(x @ W_gate^T) * (x @ W_up^T)` consuming [`super::activation::RawBf16Act`].
pub fn encode_planar_gate_up_swiglu_bf16a_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawBf16Act,
    gate: &PlanarAffineWeight,
    up: &PlanarAffineWeight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let kernel = if bf16_out {
        PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_BF16_M64_KERNEL
    } else {
        PLANAR_GATE_UP_SWIGLU_TENSOR_BF16A_M64_KERNEL
    };
    encode_planar_gate_up_swiglu_common(
        encoder,
        (x.buf(), x.rows(), x.cols()),
        (gate, up),
        (out, out_stride, bf16_out),
        kernel,
    )
}

/// Encode 1-pass fused `SiLU(x @ W_gate^T) * (x @ W_up^T)` consuming [`super::activation::RawF16Act`].
pub fn encode_planar_gate_up_swiglu_f16a_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawF16Act,
    gate: &PlanarAffineWeight,
    up: &PlanarAffineWeight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let kernel = if bf16_out {
        PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_BF16_M64_KERNEL
    } else {
        PLANAR_GATE_UP_SWIGLU_TENSOR_F16A_M64_KERNEL
    };
    encode_planar_gate_up_swiglu_common(
        encoder,
        (x.buf(), x.rows(), x.cols()),
        (gate, up),
        (out, out_stride, bf16_out),
        kernel,
    )
}

/// Encode register-direct native `half x bfloat -> float/bfloat` planar `BF16` `M16`/`R32` verify
/// matmul consuming [`super::activation::RawF16Act`].
pub fn encode_bf16_planar_matmul_f16a_m16_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawF16Act,
    weight: &PlanarBf16Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
    schedule: PlanarM16Schedule,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_bf16_planar_matmul_f16a_m16_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_bf16_planar_matmul_f16a_m16_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_bf16_planar_matmul_f16a_m16_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_f16", out, "out")?;

    let (kernel, bm, threads) = match (schedule, bf16_out, rows <= 8) {
        (PlanarM16Schedule::Sk4M16, false, true) => (
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
            16usize,
            128usize,
        ),
        (PlanarM16Schedule::Sk4M16, false, false) => (
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
            16usize,
            128usize,
        ),
        (PlanarM16Schedule::Sk8M16, false, true) => (
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
            16usize,
            256usize,
        ),
        (PlanarM16Schedule::Sk8M16, false, false) => (
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL,
            16usize,
            256usize,
        ),
        (PlanarM16Schedule::Sk4R32, false, _) => (
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
            32usize,
            128usize,
        ),
        (PlanarM16Schedule::Sk8R32, false, _) => (
            BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
            32usize,
            256usize,
        ),
        (_, true, _) => (
            BF16_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
            16usize,
            256usize,
        ),
    };
    let sub_tiles = weight.out_features.div_ceil(32);
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.plane_offset);
    encoder.bind(2, out);
    encoder.set_u32x4(
        3,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, sub_tiles, rows.div_ceil(bm), threads)?;
    Ok(kernel)
}

/// Encode planar `BF16` native `half x bfloat -> float/bfloat` matmul across all row regimes
/// (`rows <= 32` via register-direct `sk{4,8}_{r8,m16,r32}`; `rows > 32` via `m64`/`m128`).
pub fn encode_bf16_planar_matmul_f16a_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawF16Act,
    weight: &PlanarBf16Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_bf16_planar_matmul_f16a_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_bf16_planar_matmul_f16a_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    let layout = weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_bf16_planar_matmul_f16a_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_f16", out, "out")?;

    if rows <= 32 {
        let sched = if rows > 16 {
            if weight.out_features > 2560 {
                PlanarM16Schedule::Sk4R32
            } else {
                PlanarM16Schedule::Sk8R32
            }
        } else if weight.out_features > 2560 {
            PlanarM16Schedule::Sk4M16
        } else {
            PlanarM16Schedule::Sk8M16
        };
        let probe = match (sched, bf16_out, rows <= 8) {
            (_, true, _) => BF16_PLANAR_MATMUL_TENSOR_F16A_BF16_SK8_M16_KERNEL,
            (PlanarM16Schedule::Sk4M16, false, true) => {
                BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R8_KERNEL
            }
            (PlanarM16Schedule::Sk4M16, false, false) => {
                BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_M16_KERNEL
            }
            (PlanarM16Schedule::Sk8M16, false, true) => {
                BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R8_KERNEL
            }
            (PlanarM16Schedule::Sk8M16, false, false) => {
                BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_M16_KERNEL
            }
            (PlanarM16Schedule::Sk4R32, false, _) => BF16_PLANAR_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
            (PlanarM16Schedule::Sk8R32, false, _) => BF16_PLANAR_MATMUL_TENSOR_F16A_SK8_R32_KERNEL,
        };
        if encoder.device.pipelines.contains_key(probe) {
            return encode_bf16_planar_matmul_f16a_m16_typed(
                encoder, x, weight, out, stride, bf16_out, sched,
            );
        }
    }

    let (kernel, bm) = match (rows <= 64, bf16_out) {
        (true, false) => (BF16_PLANAR_MATMUL_TENSOR_F16A_M64_KERNEL, 64usize),
        (true, true) => (BF16_PLANAR_MATMUL_TENSOR_F16A_BF16_M64_KERNEL, 64usize),
        (false, false) => (BF16_PLANAR_MATMUL_TENSOR_F16A_M128_KERNEL, 128usize),
        (false, true) => (BF16_PLANAR_MATMUL_TENSOR_F16A_BF16_M128_KERNEL, 128usize),
    };
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.plane_offset);
    encoder.bind(2, out);
    encoder.set_u32x4(
        3,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, layout.n_tiles, rows.div_ceil(bm), 128)?;
    Ok(kernel)
}

/// Encode register-direct native `bfloat x bfloat -> float/bfloat` planar `BF16` `M16` verify
/// matmul consuming [`super::activation::RawBf16Act`].
pub fn encode_bf16_planar_matmul_bf16a_m16_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawBf16Act,
    weight: &PlanarBf16Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_bf16_planar_matmul_bf16a_m16_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_bf16_planar_matmul_bf16a_m16_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_bf16_planar_matmul_bf16a_m16_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_bf16", out, "out")?;

    let kernel = if bf16_out {
        BF16_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL
    } else {
        BF16_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL
    };
    let sub_tiles = weight.out_features.div_ceil(32);
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.plane_offset);
    encoder.bind(2, out);
    encoder.set_u32x4(
        3,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, sub_tiles, rows.div_ceil(16), 256)?;
    Ok(kernel)
}

/// Encode planar `BF16` native `bfloat x bfloat -> float/bfloat` matmul consuming [`super::activation::RawBf16Act`].
pub fn encode_bf16_planar_matmul_bf16a_typed(
    encoder: &Encoder<'_>,
    x: &super::activation::RawBf16Act,
    weight: &PlanarBf16Weight,
    out: &Buffer,
    out_stride: usize,
    bf16_out: bool,
) -> Result<&'static str, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    if in_features != weight.in_features {
        return Err(GpuError::Encode(format!(
            "encode_bf16_planar_matmul_bf16a_typed cols ({in_features}) != weight.in_features ({})",
            weight.in_features
        )));
    }
    if !x.buf().span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_bf16_planar_matmul_bf16a_typed activation alignment violation (requires 16B)"
                .into(),
        ));
    }
    let layout = weight.validate()?;
    let stride = if out_stride == 0 {
        weight.out_features
    } else {
        out_stride
    };
    validate_out_buffer_alignment(
        "encode_bf16_planar_matmul_bf16a_typed",
        out,
        0,
        rows,
        weight.out_features,
        stride,
        bf16_out,
    )?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_bf16", out, "out")?;

    if rows <= 32 {
        let probe = if bf16_out {
            BF16_PLANAR_MATMUL_TENSOR_BF16A_BF16_SK8_M16_KERNEL
        } else {
            BF16_PLANAR_MATMUL_TENSOR_BF16A_SK8_M16_KERNEL
        };
        if encoder.device.pipelines.contains_key(probe) {
            return encode_bf16_planar_matmul_bf16a_m16_typed(
                encoder, x, weight, out, stride, bf16_out,
            );
        }
    }

    let (kernel, bm) = match (rows <= 64, bf16_out) {
        (true, false) => (BF16_PLANAR_MATMUL_TENSOR_BF16A_M64_KERNEL, 64usize),
        (true, true) => (BF16_PLANAR_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL, 64usize),
        (false, false) => (BF16_PLANAR_MATMUL_TENSOR_BF16A_M128_KERNEL, 128usize),
        (false, true) => (BF16_PLANAR_MATMUL_TENSOR_BF16A_BF16_M128_KERNEL, 128usize),
    };
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &weight.storage, weight.plane_offset);
    encoder.bind(2, out);
    encoder.set_u32x4(
        3,
        [
            rows as u32,
            weight.out_features as u32,
            in_features as u32,
            stride as u32,
        ],
    );
    encoder.dispatch_threadgroups(kernel, layout.n_tiles, rows.div_ceil(bm), 128)?;
    Ok(kernel)
}

/// Encode single-token (`M = 1`) coalesced `PlanarBf16Weight` GEMV (`bf16_planar_gemv_r1_f32`)
/// consuming FP32 `x` (`16B`-aligned) and writing FP32 `out`.
pub fn encode_bf16_planar_gemv_r1_f32(
    encoder: &Encoder<'_>,
    x: &Buffer,
    weight: &PlanarBf16Weight,
    out: &Buffer,
) -> Result<&'static str, GpuError> {
    weight.validate()?;
    let in_features = weight.in_features;
    let out_features = weight.out_features;
    if !x.span.start().is_multiple_of(16) {
        return Err(GpuError::Encode(
            "encode_bf16_planar_gemv_r1_f32 activation alignment violation (requires 16B)".into(),
        ));
    }
    let req_x_bytes = in_features
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode("encode_bf16_planar_gemv_r1_f32 input overflow".into()))?;
    if x.len() < req_x_bytes {
        return Err(GpuError::Encode(format!(
            "encode_bf16_planar_gemv_r1_f32 input buffer too small ({}/{req_x_bytes})",
            x.len()
        )));
    }
    validate_out_buffer_alignment(
        "encode_bf16_planar_gemv_r1_f32",
        out,
        0,
        1,
        out_features,
        out_features,
        false,
    )?;
    super::activation::ensure_disjoint_buffers(x, "x_f32", out, "out")?;

    let sub_tiles = out_features.div_ceil(32);
    encoder.bind(0, x);
    encoder.bind_at(1, &weight.storage, weight.plane_offset);
    encoder.bind(2, out);
    encoder.set_u32x4(3, [out_features as u32, in_features as u32, 0u32, 0u32]);
    encoder.dispatch_threadgroups(BF16_PLANAR_GEMV_R1_F32_KERNEL, sub_tiles, 1, 256)?;
    Ok(BF16_PLANAR_GEMV_R1_F32_KERNEL)
}

/// Encode fused 1..=4-leg sibling `PlanarBf16Weight` `M = 1` GEMV
/// (`bf16_planar_sibling_gemv_r1_f32`), reading FP32 `x` (`16B`-aligned) once across all legs
/// and writing FP32 outputs.
pub fn encode_bf16_planar_sibling_gemv_r1_f32(
    encoder: &Encoder<'_>,
    in_features: usize,
    x: &Buffer,
    legs: &[PlanarSiblingLeg<'_>],
) -> Result<&'static str, GpuError> {
    if legs
        .iter()
        .any(|l| !matches!(l.weight, PlanarSiblingWeight::PlanarBf16(_)))
    {
        return Err(GpuError::Encode(
            "encode_bf16_planar_sibling_gemv_r1_f32 requires all legs to be PlanarBf16".into(),
        ));
    }
    let req_x_bytes = in_features.checked_mul(size_of::<f32>()).ok_or_else(|| {
        GpuError::Encode("encode_bf16_planar_sibling_gemv_r1_f32 input overflow".into())
    })?;
    if x.len() < req_x_bytes {
        return Err(GpuError::Encode(format!(
            "encode_bf16_planar_sibling_gemv_r1_f32 input buffer too small ({}/{req_x_bytes})",
            x.len()
        )));
    }
    let PreparedPlanarSiblings {
        params,
        w_binds,
        out_binds,
    } = prepare_planar_siblings(x, 1, in_features, legs, false, 32)?;
    encoder.bind(0, x);
    for i in 0..4 {
        encoder.bind_at(1 + i, w_binds[i].0, w_binds[i].1);
        encoder.bind_at(5 + i, out_binds[i].0, out_binds[i].1);
    }
    encoder.set_bytes(9, params.as_bytes());
    encoder.dispatch_threadgroups(
        BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL,
        params.total_tiles as usize,
        1,
        256,
    )?;
    Ok(BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL)
}

/// Encode fused shared-expert `PlanarBf16` `gate + up + SwiGLU` + optional per-row scalar sigmoid
/// gate -> contiguous row-major raw FP16 (`half4`) returning an unpadded [`super::activation::RawF16Act`].
#[allow(clippy::too_many_arguments)]
pub fn encode_bf16_planar_gate_up_swiglu_gated_f16a_into(
    encoder: &Encoder<'_>,
    x: &super::activation::RawF16Act,
    gate: &PlanarBf16Weight,
    up: &PlanarBf16Weight,
    shared_scalar_gate: Option<&Buffer>,
    out_half: &Buffer,
) -> Result<super::activation::RawF16Act, GpuError> {
    let rows = x.rows();
    let in_features = x.cols();
    let out_features = gate.out_features;
    if rows == 0 || rows > 32 {
        return Err(GpuError::Encode(format!(
            "encode_bf16_planar_gate_up_swiglu_gated_f16a_into requires rows in 1..=32, got {rows}"
        )));
    }
    if gate.in_features != in_features
        || up.in_features != in_features
        || up.out_features != out_features
    {
        return Err(GpuError::Encode(format!(
            "encode_bf16_planar_gate_up_swiglu_gated_f16a_into shape mismatch: x=({rows}, {in_features}), gate=({}, {}), up=({}, {})",
            gate.out_features, gate.in_features, up.out_features, up.in_features
        )));
    }
    gate.validate()?;
    up.validate()?;
    if !x.buf().span.start().is_multiple_of(8) {
        return Err(GpuError::Encode(
            "encode_bf16_planar_gate_up_swiglu_gated_f16a_into activation alignment violation (requires 8B)"
                .into(),
        ));
    }
    let out_align = if out_features.is_multiple_of(4) { 8 } else { 2 };
    if !out_half.span.start().is_multiple_of(out_align) {
        return Err(GpuError::Encode(format!(
            "encode_bf16_planar_gate_up_swiglu_gated_f16a_into out_half alignment violation (requires {out_align}B)"
        )));
    }
    let dst = super::activation::RawF16Act::unpadded(out_half.clone(), rows, out_features)?;
    super::activation::ensure_disjoint_buffers(x.buf(), "x_f16", out_half, "out_half")?;
    let (gate_buf, flags) = if let Some(sg) = shared_scalar_gate {
        if !sg.span.start().is_multiple_of(4) || sg.len() < rows * size_of::<f32>() {
            return Err(GpuError::Encode(
                "encode_bf16_planar_gate_up_swiglu_gated_f16a_into invalid shared_scalar_gate buffer"
                    .into(),
            ));
        }
        super::activation::ensure_disjoint_buffers(sg, "shared_scalar_gate", out_half, "out_half")?;
        (sg, 1u32)
    } else {
        (x.buf(), 0u32)
    };
    let (kernel, bm) = if rows > 16 {
        (
            BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_R32_TO_F16_KERNEL,
            32usize,
        )
    } else {
        (
            BF16_PLANAR_GATE_UP_SWIGLU_GATED_TENSOR_F16A_SK8_M16_TO_F16_KERNEL,
            16usize,
        )
    };
    encoder.bind(0, x.buf());
    encoder.bind_at(1, &gate.storage, gate.plane_offset);
    encoder.bind_at(2, &up.storage, up.plane_offset);
    encoder.bind(3, gate_buf);
    encoder.bind(4, out_half);
    encoder.set_u32x4(
        5,
        [rows as u32, out_features as u32, in_features as u32, flags],
    );
    encoder.dispatch_threadgroups(kernel, out_features.div_ceil(16), rows.div_ceil(bm), 256)?;
    Ok(dst)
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
                let poisoned_pool = vec![0xffu8; num_pages * layout.slot_bytes()];
                let b_pool = device.buffer_from_bytes(&poisoned_pool).unwrap();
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
                    KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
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
    fn attention_prefill_tensor_paged_split_int8_parity_and_bench() {
        use crate::kv_pool::{
            encode_attention_multirow_paged, encode_cache_write_v_paged, encode_rope_k_paged,
            KvFormat, KvPoolLayout, DEFAULT_KV_PAGE_SIZE, PAGED_KV_KERNELS,
        };
        use crate::nn::{AttentionShape, Q4_TENSOR_KERNEL};

        let mut kernels = vec![Q4_TENSOR_KERNEL];
        kernels.extend_from_slice(PAGED_KV_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        // Negative controls: reject BF16 format, tokens < 2, and undersized partial buffer.
        let bf16_layout =
            KvPoolLayout::new(KvFormat::Bf16, 1, DEFAULT_KV_PAGE_SIZE, 4, 256).unwrap();
        let int8_layout =
            KvPoolLayout::new(KvFormat::Int8, 1, DEFAULT_KV_PAGE_SIZE, 4, 256).unwrap();
        let shape_ok = AttentionShape {
            tokens: 8,
            qheads: 24,
            kv_heads: 4,
            head_dim: 256,
            offset: 4096,
            capacity: 8192,
            scale: (256.0f32).sqrt().recip(),
        };
        assert!(!supports_attention_prefill_tensor_paged_split_int8(
            bf16_layout,
            shape_ok
        ));
        assert!(uses_attention_prefill_tensor_paged_split_int8(
            int8_layout,
            shape_ok
        ));
        assert!(!uses_attention_prefill_tensor_paged_split_int8(
            int8_layout,
            AttentionShape {
                tokens: 2048,
                offset: 0,
                ..shape_ok
            }
        ));

        for &head_dim in &[128usize, 256usize] {
            let cases: &[(usize, usize)] = if head_dim == 256 {
                &[(2usize, 1024usize), (8, 4096), (28, 4096), (8, 12_515)]
            } else {
                &[(2usize, 1024usize), (8, 4096), (28, 4096)]
            };
            for &(tokens, offset) in cases {
                let qheads = 24usize;
                let kv_heads = 4usize;
                let total_kv = offset + tokens;
                let layout =
                    KvPoolLayout::new(KvFormat::Int8, 1, DEFAULT_KV_PAGE_SIZE, kv_heads, head_dim)
                        .unwrap();
                let num_pages = total_kv.div_ceil(layout.page_size);
                let page_table_host: Vec<u32> = (0..num_pages).rev().map(|p| p as u32).collect();

                let q_host = prng_f32(
                    tokens * qheads * head_dim,
                    0x517cc ^ (head_dim as u64) ^ (tokens as u64),
                    0.25,
                );
                let k_host = prng_f32(
                    total_kv * kv_heads * head_dim,
                    0x8a3b1 ^ (head_dim as u64),
                    0.25,
                );
                let v_host = prng_f32(
                    total_kv * kv_heads * head_dim,
                    0x9f12e ^ (head_dim as u64),
                    0.25,
                );
                let b_q = device.buffer_from_bytes(&f32_bytes(&q_host)).unwrap();
                let b_k = device.buffer_from_bytes(&f32_bytes(&k_host)).unwrap();
                let b_v = device.buffer_from_bytes(&f32_bytes(&v_host)).unwrap();
                // Poison the entire KV pool with `0xff` so unwritten partial-page tail slots
                // hold quiet `NaN` (`0xffff_ffff`) in `k_scale`/`v_scale` and `-1` in `int8_t`
                // `K`/`V` payloads, proving direct-DMA `qk_i8`/`pv32` tail NaN safety.
                let poisoned_pool = vec![0xffu8; num_pages * layout.slot_bytes()];
                let b_pool = device.buffer_from_bytes(&poisoned_pool).unwrap();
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
                let plan = tensor_split_attn_plan(layout, shape).unwrap();
                assert!(plan.splits >= 2, "expected multi-split plan, got {plan:?}");
                if head_dim == 256 && offset == 12_515 {
                    assert_eq!(
                        plan.splits, 25,
                        "expected 25 splits (Bq32 q_blocks=2 -> 200 TGs = 1 Apple10 5-TG/core wave)"
                    );
                }
                let b_partial = device.buffer(plan.partial_bytes).unwrap();
                let b_meta = device.buffer(plan.meta_bytes).unwrap();

                // Undersized partial buffer must be rejected.
                {
                    let tiny = device.buffer(4).unwrap();
                    let enc = device.encode().unwrap();
                    assert!(encode_attention_prefill_tensor_paged_split_int8(
                        &enc, layout, 0, shape, &b_q, &b_pool, &b_pt, &tiny, &b_meta, &b_got,
                    )
                    .is_err());
                    enc.finish().unwrap();
                }

                let b_mr_partial = device.buffer(32 * 1024 * 1024).unwrap();
                let b_mr_meta = device.buffer(1024 * 1024).unwrap();
                let enc = device.encode().unwrap();
                encode_rope_k_paged(
                    &enc, layout, 0, &b_k, 0, &b_pool, &b_pt, total_kv, 0, 64, 0, 10_000.0,
                )
                .unwrap();
                encode_cache_write_v_paged(&enc, layout, 0, &b_v, 0, &b_pool, &b_pt, total_kv, 0)
                    .unwrap();
                if tokens <= crate::kv_pool::MULTIROW_MAX_Q_LEN {
                    encode_attention_multirow_paged(
                        &enc,
                        layout,
                        0,
                        shape,
                        &b_q,
                        &b_pool,
                        &b_pt,
                        &b_mr_partial,
                        &b_mr_meta,
                        &b_ref,
                    )
                    .unwrap();
                } else {
                    encode_attention_prefill_tensor_paged(
                        &enc, layout, 0, shape, &b_q, &b_pool, &b_pt, &b_ref,
                    )
                    .unwrap();
                }
                encode_attention_prefill_tensor_paged_split_int8(
                    &enc, layout, 0, shape, &b_q, &b_pool, &b_pt, &b_partial, &b_meta, &b_got,
                )
                .unwrap();
                enc.finish().unwrap();

                let got = b_got.read_f32().unwrap();
                let expected = b_ref.read_f32().unwrap();
                let mut max_abs = 0.0f32;
                for (&g, &e) in got.iter().zip(expected.iter()) {
                    assert!(g.is_finite(), "non-finite split output");
                    max_abs = max_abs.max((g - e).abs());
                }
                assert!(
                    max_abs <= 1e-3,
                    "split INT8 tensor parity mismatch (hd={head_dim}, tokens={tokens}, off={offset}, splits={}): max_abs={max_abs}",
                    plan.splits
                );
            }
        }

        // Long-context 16-layer benchmark (`offset=46848`, `tokens={8, 28}`):
        // compares Split-KV INT8 tensor attention against unsplit tensor prefill & multirow.
        if std::env::var("GENIE_BENCH_TENSOR_ATTN").is_ok() {
            let qheads = 24usize;
            let kv_heads = 4usize;
            let head_dim = 256usize;
            let offset = 46_848usize;
            for &tokens in &[8usize, 28usize] {
                let total_kv = offset + tokens;
                let layout =
                    KvPoolLayout::new(KvFormat::Int8, 16, DEFAULT_KV_PAGE_SIZE, kv_heads, head_dim)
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
                let plan = tensor_split_attn_plan(layout, shape).unwrap();
                let b_partial = device
                    .buffer(plan.partial_bytes.max(32 * 1024 * 1024))
                    .unwrap();
                let b_meta = device.buffer(plan.meta_bytes.max(1024 * 1024)).unwrap();

                let time_it = |mode: &str| -> f64 {
                    for _ in 0..2 {
                        let enc = device.encode().unwrap();
                        for l in 0..16 {
                            match mode {
                                "split_tensor" => encode_attention_prefill_tensor_paged_split_int8(
                                    &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_partial,
                                    &b_meta, &b_out,
                                )
                                .unwrap(),
                                "unsplit_tensor" => encode_attention_prefill_tensor_paged(
                                    &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_out,
                                )
                                .unwrap(),
                                "multirow" => encode_attention_multirow_paged(
                                    &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_partial,
                                    &b_meta, &b_out,
                                )
                                .unwrap(),
                                _ => unreachable!(),
                            }
                        }
                        enc.finish().unwrap();
                    }
                    let t0 = Instant::now();
                    let enc = device.encode().unwrap();
                    for l in 0..16 {
                        match mode {
                            "split_tensor" => encode_attention_prefill_tensor_paged_split_int8(
                                &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_partial, &b_meta,
                                &b_out,
                            )
                            .unwrap(),
                            "unsplit_tensor" => encode_attention_prefill_tensor_paged(
                                &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_out,
                            )
                            .unwrap(),
                            "multirow" => encode_attention_multirow_paged(
                                &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_partial, &b_meta,
                                &b_out,
                            )
                            .unwrap(),
                            _ => unreachable!(),
                        }
                    }
                    enc.finish().unwrap();
                    t0.elapsed().as_secs_f64() * 1e3
                };
                let split_ms = time_it("split_tensor");
                if tokens <= crate::kv_pool::MULTIROW_MAX_Q_LEN {
                    let mr_ms = time_it("multirow");
                    println!(
                        "=== 16L Int8 KV=46848 M={tokens}: multirow={mr_ms:.2} ms -> split_tensor(s={})={split_ms:.2} ms ({:.2}x vs multirow) ===",
                        plan.splits,
                        mr_ms / split_ms
                    );
                } else {
                    let unsplit_ms = time_it("unsplit_tensor");
                    println!(
                        "=== 16L Int8 KV=46848 M={tokens}: unsplit={unsplit_ms:.2} ms -> split_tensor(s={})={split_ms:.2} ms ({:.2}x) ===",
                        plan.splits,
                        unsplit_ms / split_ms
                    );
                }
            }

            // Full sweep across short and long context (`M = 8, 16, 28, 145, 512`).
            for &sweep_off in &[4_096usize, 70_016usize] {
                for &tokens in &[8usize, 16, 28, 145, 512] {
                    let total_kv = sweep_off + tokens;
                    let layout = KvPoolLayout::new(
                        KvFormat::Int8,
                        16,
                        DEFAULT_KV_PAGE_SIZE,
                        kv_heads,
                        head_dim,
                    )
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
                        offset: sweep_off,
                        capacity: num_pages * layout.page_size,
                        scale: (head_dim as f32).sqrt().recip(),
                    };
                    let use_split = uses_attention_prefill_tensor_paged_split_int8(layout, shape);
                    let plan = tensor_split_attn_plan(layout, shape).unwrap();
                    let b_partial = device
                        .buffer(plan.partial_bytes.max(32 * 1024 * 1024))
                        .unwrap();
                    let b_meta = device.buffer(plan.meta_bytes.max(1024 * 1024)).unwrap();

                    let run_16l = |split_mode: bool| -> f64 {
                        for _ in 0..2 {
                            let enc = device.encode().unwrap();
                            for l in 0..16 {
                                if split_mode {
                                    encode_attention_prefill_tensor_paged_split_int8(
                                        &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_partial,
                                        &b_meta, &b_out,
                                    )
                                    .unwrap();
                                } else {
                                    encode_attention_prefill_tensor_paged(
                                        &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_out,
                                    )
                                    .unwrap();
                                }
                            }
                            enc.finish().unwrap();
                        }
                        let mut samples = [0.0f64; 5];
                        for slot in &mut samples {
                            let t0 = Instant::now();
                            let enc = device.encode().unwrap();
                            for l in 0..16 {
                                if split_mode {
                                    encode_attention_prefill_tensor_paged_split_int8(
                                        &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_partial,
                                        &b_meta, &b_out,
                                    )
                                    .unwrap();
                                } else {
                                    encode_attention_prefill_tensor_paged(
                                        &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_out,
                                    )
                                    .unwrap();
                                }
                            }
                            enc.finish().unwrap();
                            *slot = t0.elapsed().as_secs_f64() * 1e3;
                        }
                        samples.sort_by(|a, b| a.total_cmp(b));
                        samples[2]
                    };

                    let ms = run_16l(use_split);
                    println!(
                        "=== SWEEP 16L Int8 HD=256 off={sweep_off:5} M={tokens:3} mode={} splits={:2}: {ms:7.2} ms ===",
                        if use_split { "split  " } else { "unsplit" },
                        if use_split { plan.splits } else { 1 },
                    );
                }
            }

            // Pipeline occupancy readout for Int8/Bf16 split kernels.
            use mtl::MTLComputePipelineState;
            for kname in [
                ATTENTION_PREFILL_TENSOR_PAGED_HD128_INT8_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_HD256_INT8_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_INT8_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_INT8_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_INT8_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ16_HD128_BF16_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD128_BF16_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_BF16_KERNEL,
            ] {
                if let Some(pso) = device.pipelines.get(kname) {
                    println!(
                        "=== PSO {kname}: max_threads={} static_tg_mem={} ===",
                        pso.max_total_threads_per_threadgroup(),
                        pso.static_threadgroup_memory_length(),
                    );
                }
            }
        }
    }

    #[test]
    fn attention_prefill_tensor_paged_split_tree_int8_parity_and_negative_control() {
        use crate::kv_pool::{
            encode_cache_write_v_paged, encode_rope_k_paged, KvFormat, KvPoolLayout,
            DEFAULT_KV_PAGE_SIZE, PAGED_KV_KERNELS,
        };
        use crate::nn::{
            encode_attention_multirow_paged_tree, AttentionShape, PAGED_TREE_ATTN_KERNELS,
            Q4_TENSOR_KERNEL,
        };

        let mut kernels = vec![Q4_TENSOR_KERNEL];
        kernels.extend_from_slice(PAGED_KV_KERNELS);
        kernels.extend_from_slice(PAGED_TREE_ATTN_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        // Non-trivial 16-node branching speculative tree (depth 4, sibling branches).
        const TREE_ANC_MASKS: [u32; 16] = [
            0b0000_0000_0000_0001, // 0: root
            0b0000_0000_0000_0011, // 1 <- 0
            0b0000_0000_0000_0101, // 2 <- 0
            0b0000_0000_0000_1001, // 3 <- 0
            0b0000_0000_0001_0011, // 4 <- 1
            0b0000_0000_0010_0011, // 5 <- 1
            0b0000_0000_0100_0101, // 6 <- 2
            0b0000_0000_1000_0101, // 7 <- 2
            0b0000_0001_0000_1001, // 8 <- 3
            0b0000_0010_0001_0011, // 9 <- 4
            0b0000_0100_0001_0011, // 10 <- 4
            0b0000_1000_0010_0011, // 11 <- 5
            0b0001_0000_0100_0101, // 12 <- 6
            0b0010_0000_1000_0101, // 13 <- 7
            0b0100_0001_0000_1001, // 14 <- 8
            0b1000_0010_0001_0011, // 15 <- 9
        ];

        // Structural & routing negative controls.
        let bf16_layout =
            KvPoolLayout::new(KvFormat::Bf16, 1, DEFAULT_KV_PAGE_SIZE, 4, 256).unwrap();
        let int8_layout =
            KvPoolLayout::new(KvFormat::Int8, 1, DEFAULT_KV_PAGE_SIZE, 4, 256).unwrap();
        let shape_ok = AttentionShape {
            tokens: 16,
            qheads: 24,
            kv_heads: 4,
            head_dim: 256,
            offset: 4096,
            capacity: 8192,
            scale: (256.0f32).sqrt().recip(),
        };
        assert!(!supports_attention_prefill_tensor_paged_split_tree_int8(
            bf16_layout,
            shape_ok
        ));
        assert!(!supports_attention_prefill_tensor_paged_split_tree_int8(
            int8_layout,
            AttentionShape {
                tokens: 17,
                ..shape_ok
            }
        ));
        assert!(uses_attention_prefill_tensor_paged_split_tree_int8(
            int8_layout,
            shape_ok
        ));
        assert!(!uses_attention_prefill_tensor_paged_split_tree_int8(
            int8_layout,
            AttentionShape {
                offset: 512,
                ..shape_ok
            }
        ));

        // Exact FP32 CPU reference over the paged INT8 KV pool with `anc_masks`.
        let cpu_tree_ref = |q_host: &[f32],
                            pool_bytes: &[u8],
                            page_table: &[u32],
                            layout: KvPoolLayout,
                            shape: AttentionShape,
                            anc_masks: &[u32],
                            check_tokens: &[usize],
                            check_heads: &[usize]|
         -> Vec<(usize, usize, Vec<f32>)> {
            let gqa = shape.qheads / shape.kv_heads;
            let total_kv = shape.offset + shape.tokens;
            let slot_bytes = layout.slot_bytes();
            let k_off = layout.k_offset(0) as usize;
            let ks_off = layout.k_scale_offset(0) as usize;
            let v_off = layout.v_offset(0) as usize;
            let vs_off = layout.v_scale_offset(0) as usize;
            let hd = shape.head_dim;
            let mut results = Vec::with_capacity(check_tokens.len() * check_heads.len());

            for &qi in check_tokens {
                let mask = anc_masks[qi];
                for &h in check_heads {
                    let kvh = h / gqa;
                    let q_slice =
                        &q_host[(qi * shape.qheads + h) * hd..(qi * shape.qheads + h + 1) * hd];
                    let mut m_max = f32::NEG_INFINITY;
                    let mut denom = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for key in 0..total_kv {
                        let allowed =
                            key < shape.offset || (((mask >> (key - shape.offset)) & 1u32) != 0);
                        if !allowed {
                            continue;
                        }
                        let phys = page_table[key / layout.page_size] as usize;
                        let in_page = key % layout.page_size;
                        let page_base = phys * slot_bytes;
                        let head_idx = in_page * shape.kv_heads + kvh;
                        let ks_pos = page_base + ks_off + head_idx * 4;
                        let vs_pos = page_base + vs_off + head_idx * 4;
                        let k_scale =
                            f32::from_le_bytes(pool_bytes[ks_pos..ks_pos + 4].try_into().unwrap());
                        let v_scale =
                            f32::from_le_bytes(pool_bytes[vs_pos..vs_pos + 4].try_into().unwrap());
                        let k_pos = page_base + k_off + head_idx * hd;
                        let v_pos = page_base + v_off + head_idx * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            let kv = (pool_bytes[k_pos + d] as i8) as f64;
                            dot += (q_slice[d] as f64) * kv;
                        }
                        let score = (dot * (k_scale as f64) * (shape.scale as f64)) as f32;
                        if score > m_max {
                            let rsc = if m_max.is_finite() {
                                ((m_max - score) as f64).exp()
                            } else {
                                0.0
                            };
                            denom *= rsc;
                            for a in &mut acc {
                                *a *= rsc;
                            }
                            m_max = score;
                        }
                        let w = ((score - m_max) as f64).exp();
                        denom += w;
                        let wv = w * (v_scale as f64);
                        for d in 0..hd {
                            let vv = (pool_bytes[v_pos + d] as i8) as f64;
                            acc[d] += wv * vv;
                        }
                    }
                    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    let out_vec: Vec<f32> = acc.into_iter().map(|a| (a * inv) as f32).collect();
                    results.push((qi, h, out_vec));
                }
            }
            results
        };

        for &head_dim in &[128usize, 256usize] {
            for &offset in &[4096usize, 4113usize, 46_848usize] {
                let tokens = 16usize;
                let qheads = 24usize;
                let kv_heads = 4usize;
                let total_kv = offset + tokens;
                let layout =
                    KvPoolLayout::new(KvFormat::Int8, 1, DEFAULT_KV_PAGE_SIZE, kv_heads, head_dim)
                        .unwrap();
                let num_pages = total_kv.div_ceil(layout.page_size);
                // Reversed physical page table exercises non-identity paging across every split.
                let page_table_host: Vec<u32> = (0..num_pages).rev().map(|p| p as u32).collect();

                let q_host = prng_f32(
                    tokens * qheads * head_dim,
                    0x7e31a ^ (head_dim as u64) ^ (offset as u64),
                    0.25,
                );
                let mut k_host = prng_f32(
                    total_kv * kv_heads * head_dim,
                    0x2b9c4 ^ (head_dim as u64),
                    0.20,
                );
                let mut v_host = prng_f32(
                    total_kv * kv_heads * head_dim,
                    0x4d8e1 ^ (head_dim as u64),
                    0.25,
                );
                // Give tree suffix keys strong, node-distinct signal so softmax puts
                // substantial mass on visible tree nodes (making branch-mask checks
                // and corrupted-mask negative controls decisive even at KV = 46,848).
                let scale = (head_dim as f32).sqrt().recip();
                // Choose suffix K gain so visible tree nodes carry ~50% softmax mass
                // against the prefix (`score ~ ln(offset)`), making both parity and
                // corrupted-mask negative controls decisive at KV=4096 and KV=46848.
                let suffix_gain = (offset as f32).ln() / (((head_dim - 64) as f32) * 0.02 * scale);
                for ti in 0..tokens {
                    let row = offset + ti;
                    for kvh in 0..kv_heads {
                        let base = (row * kv_heads + kvh) * head_dim;
                        let q_base = (ti * qheads + kvh * (qheads / kv_heads)) * head_dim;
                        for d in 0..head_dim {
                            // Align suffix K with Q (rotary-safe on d >= 64 tail dims) and
                            // assign node-distinct V magnitudes so every branch matters.
                            if d >= 64 {
                                k_host[base + d] = q_host[q_base + d] * suffix_gain;
                            }
                            v_host[base + d] = (((ti as f32) - 7.5) * 0.03)
                                * if (d + ti) % 2 == 0 { 1.0 } else { -1.0 };
                        }
                    }
                }

                let b_q = device.buffer_from_bytes(&f32_bytes(&q_host)).unwrap();
                let b_k = device.buffer_from_bytes(&f32_bytes(&k_host)).unwrap();
                let b_v = device.buffer_from_bytes(&f32_bytes(&v_host)).unwrap();
                let poisoned_pool = vec![0xffu8; num_pages * layout.slot_bytes()];
                let b_pool = device.buffer_from_bytes(&poisoned_pool).unwrap();
                let b_pt = device
                    .buffer_from_bytes(&u32_bytes(&page_table_host))
                    .unwrap();
                let b_got = device.buffer(tokens * qheads * head_dim * 4).unwrap();
                let b_mr_ref = device.buffer(tokens * qheads * head_dim * 4).unwrap();
                let b_bad = device.buffer(tokens * qheads * head_dim * 4).unwrap();

                let shape = AttentionShape {
                    tokens,
                    qheads,
                    kv_heads,
                    head_dim,
                    offset,
                    capacity: num_pages * layout.page_size,
                    scale: (head_dim as f32).sqrt().recip(),
                };
                let plan = tensor_split_attn_plan(layout, shape).unwrap();
                assert!(plan.splits >= 2, "expected multi-split plan, got {plan:?}");
                let b_partial = device.buffer(plan.partial_bytes).unwrap();
                let b_meta = device.buffer(plan.meta_bytes).unwrap();

                // Reject mismatched anc_masks length and undersized partial buffer.
                {
                    let tiny = device.buffer(4).unwrap();
                    let enc = device.encode().unwrap();
                    assert!(encode_attention_prefill_tensor_paged_split_tree_int8(
                        &enc,
                        layout,
                        0,
                        shape,
                        &TREE_ANC_MASKS[..15],
                        &b_q,
                        &b_pool,
                        &b_pt,
                        &b_partial,
                        &b_meta,
                        &b_got,
                    )
                    .is_err());
                    assert!(encode_attention_prefill_tensor_paged_split_tree_int8(
                        &enc,
                        layout,
                        0,
                        shape,
                        &TREE_ANC_MASKS,
                        &b_q,
                        &b_pool,
                        &b_pt,
                        &tiny,
                        &b_meta,
                        &b_got,
                    )
                    .is_err());
                    enc.finish().unwrap();
                }

                // Corrupted branch masks for negative control: swap sibling branches
                // and flip ancestor bits across every tree node.
                let mut bad_masks = TREE_ANC_MASKS;
                bad_masks.reverse();
                for m in &mut bad_masks {
                    *m ^= 0x5555;
                }

                let b_mr_partial = device.buffer(32 * 1024 * 1024).unwrap();
                let b_mr_meta = device.buffer(1024 * 1024).unwrap();
                let enc = device.encode().unwrap();
                encode_rope_k_paged(
                    &enc, layout, 0, &b_k, 0, &b_pool, &b_pt, total_kv, 0, 64, 0, 10_000.0,
                )
                .unwrap();
                encode_cache_write_v_paged(&enc, layout, 0, &b_v, 0, &b_pool, &b_pt, total_kv, 0)
                    .unwrap();
                encode_attention_multirow_paged_tree(
                    &enc,
                    layout,
                    0,
                    shape,
                    &TREE_ANC_MASKS,
                    &b_q,
                    &b_pool,
                    &b_pt,
                    &b_mr_partial,
                    &b_mr_meta,
                    &b_mr_ref,
                )
                .unwrap();
                encode_attention_prefill_tensor_paged_split_tree_int8(
                    &enc,
                    layout,
                    0,
                    shape,
                    &TREE_ANC_MASKS,
                    &b_q,
                    &b_pool,
                    &b_pt,
                    &b_partial,
                    &b_meta,
                    &b_got,
                )
                .unwrap();
                encode_attention_prefill_tensor_paged_split_tree_int8(
                    &enc, layout, 0, shape, &bad_masks, &b_q, &b_pool, &b_pt, &b_partial, &b_meta,
                    &b_bad,
                )
                .unwrap();
                enc.finish().unwrap();

                let got = b_got.read_f32().unwrap();
                let mr_ref = b_mr_ref.read_f32().unwrap();
                let bad = b_bad.read_f32().unwrap();

                // 1. Full tensor parity vs GPU `attention_multirow_paged_tree`.
                let mut max_vs_mr = 0.0f32;
                for (&g, &r) in got.iter().zip(mr_ref.iter()) {
                    assert!(g.is_finite(), "non-finite split tree output");
                    max_vs_mr = max_vs_mr.max((g - r).abs());
                }
                assert!(
                    max_vs_mr <= 1e-3,
                    "split INT8 tree vs multirow_tree mismatch (hd={head_dim}, off={offset}, splits={}): max_abs={max_vs_mr}",
                    plan.splits
                );

                // 2. Exact FP32 CPU reference parity across all 16 tree nodes (one head per kv_head,
                // covering both `qb=0` and partial tail `qb=1` blocks) + corrupted-mask negative control.
                let pool_bytes = b_pool.read_bytes();
                let check_heads = [0usize, 6, 12, 18];
                let all_tokens: Vec<usize> = (0..tokens).collect();
                let sampled_tokens: [usize; 4] = [0, 5, 11, 15];
                let check_tokens: &[usize] = if offset >= 16_384 {
                    &sampled_tokens
                } else {
                    &all_tokens
                };
                let cpu_expected = cpu_tree_ref(
                    &q_host,
                    &pool_bytes,
                    &page_table_host,
                    layout,
                    shape,
                    &TREE_ANC_MASKS,
                    check_tokens,
                    &check_heads,
                );
                let mut max_vs_cpu = 0.0f32;
                let mut bad_max_vs_cpu = 0.0f32;
                for (qi, h, expected_vec) in &cpu_expected {
                    let row_off = (*qi * qheads + *h) * head_dim;
                    for d in 0..head_dim {
                        max_vs_cpu = max_vs_cpu.max((got[row_off + d] - expected_vec[d]).abs());
                        bad_max_vs_cpu =
                            bad_max_vs_cpu.max((bad[row_off + d] - expected_vec[d]).abs());
                    }
                }
                assert!(
                    max_vs_cpu <= 1e-3,
                    "split INT8 tree vs FP32 CPU reference mismatch (hd={head_dim}, off={offset}, splits={}): max_abs={max_vs_cpu}",
                    plan.splits
                );
                assert!(
                    bad_max_vs_cpu > 1e-2,
                    "negative control failed: corrupted anc_masks stayed within {bad_max_vs_cpu} of FP32 CPU reference (hd={head_dim}, off={offset})"
                );
            }
        }

        // Long-context 16-layer tree benchmark (`offset={46848, 75000}`, `tokens=16`, `HD=256`).
        if std::env::var("GENIE_BENCH_TENSOR_ATTN").is_ok() {
            let qheads = 24usize;
            let kv_heads = 4usize;
            let head_dim = 256usize;
            let tokens = 16usize;
            for &offset in &[46_848usize, 75_000usize] {
                let total_kv = offset + tokens;
                let layout =
                    KvPoolLayout::new(KvFormat::Int8, 16, DEFAULT_KV_PAGE_SIZE, kv_heads, head_dim)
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
                let plan = tensor_split_attn_plan(layout, shape).unwrap();
                let b_partial = device
                    .buffer(plan.partial_bytes.max(32 * 1024 * 1024))
                    .unwrap();
                let b_meta = device.buffer(plan.meta_bytes.max(1024 * 1024)).unwrap();

                let time_it = |split_tree: bool| -> f64 {
                    for _ in 0..2 {
                        let enc = device.encode().unwrap();
                        for l in 0..16 {
                            if split_tree {
                                encode_attention_prefill_tensor_paged_split_tree_int8(
                                    &enc,
                                    layout,
                                    l,
                                    shape,
                                    &TREE_ANC_MASKS,
                                    &b_q,
                                    &b_pool,
                                    &b_pt,
                                    &b_partial,
                                    &b_meta,
                                    &b_out,
                                )
                                .unwrap();
                            } else {
                                encode_attention_multirow_paged_tree(
                                    &enc,
                                    layout,
                                    l,
                                    shape,
                                    &TREE_ANC_MASKS,
                                    &b_q,
                                    &b_pool,
                                    &b_pt,
                                    &b_partial,
                                    &b_meta,
                                    &b_out,
                                )
                                .unwrap();
                            }
                        }
                        enc.finish().unwrap();
                    }
                    let t0 = Instant::now();
                    let enc = device.encode().unwrap();
                    for l in 0..16 {
                        if split_tree {
                            encode_attention_prefill_tensor_paged_split_tree_int8(
                                &enc,
                                layout,
                                l,
                                shape,
                                &TREE_ANC_MASKS,
                                &b_q,
                                &b_pool,
                                &b_pt,
                                &b_partial,
                                &b_meta,
                                &b_out,
                            )
                            .unwrap();
                        } else {
                            encode_attention_multirow_paged_tree(
                                &enc,
                                layout,
                                l,
                                shape,
                                &TREE_ANC_MASKS,
                                &b_q,
                                &b_pool,
                                &b_pt,
                                &b_partial,
                                &b_meta,
                                &b_out,
                            )
                            .unwrap();
                        }
                    }
                    enc.finish().unwrap();
                    t0.elapsed().as_secs_f64() * 1e3
                };
                let mr_ms = time_it(false);
                let split_ms = time_it(true);
                println!(
                    "=== 16L Int8 Tree KV={offset} M={tokens}: multirow_tree={mr_ms:.2} ms -> split_tree_tensor(s={})={split_ms:.2} ms ({:.2}x) ===",
                    plan.splits,
                    mr_ms / split_ms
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

        // Verify `tiled_kv_heads = true` (`kh = vh % key_heads`) on tiled-permuted inputs
        // matches `tiled_kv_heads = false` (`kh = vh / key_repeat`) on grouped inputs to `<= 1e-5`,
        // and diverges when `tiled_kv_heads = false` is run on tiled inputs.
        {
            let tokens = 72usize;
            let k_heads = 2usize;
            let v_heads = 4usize;
            let key_repeat = v_heads / k_heads;
            let dk = 128usize;
            let dv = 128usize;
            let key_total = k_heads * dk;
            let val_total = v_heads * dv;
            let conv_stride = 2 * key_total + val_total;
            let tiled_to_grouped = |vh_t: usize| (vh_t % k_heads) * key_repeat + (vh_t / k_heads);

            let mut conv_g = prng_f32(tokens * conv_stride, 0xA1B2_C3D4, 0.25);
            for t in 0..tokens {
                let row = &mut conv_g[t * conv_stride..(t + 1) * conv_stride];
                for kh in 0..k_heads {
                    let bias = if kh == 0 { 0.2 } else { -0.2 };
                    for d in 0..dk {
                        row[kh * dk + d] = (row[kh * dk + d] + bias) * 0.2;
                        row[key_total + kh * dk + d] = (row[key_total + kh * dk + d] - bias) * 0.2;
                    }
                }
            }
            let g_g: Vec<f32> = prng_f32(tokens * v_heads, 0xB2C3_D4E5, 0.5)
                .into_iter()
                .map(|x| (-0.05 - x.abs()).exp())
                .collect();
            let beta_g: Vec<f32> = prng_f32(tokens * v_heads, 0xC3D4_E5F6, 1.5)
                .into_iter()
                .map(|x| 1.0 / (1.0 + (-x).exp()))
                .collect();
            let state_g = prng_f32(v_heads * dv * dk, 0xD4E5_F607, 0.2);

            let mut conv_t = conv_g.clone();
            let mut g_t = vec![0.0f32; g_g.len()];
            let mut beta_t = vec![0.0f32; beta_g.len()];
            let mut state_t = vec![0.0f32; state_g.len()];
            for t in 0..tokens {
                let srow = &conv_g[t * conv_stride..(t + 1) * conv_stride];
                let drow = &mut conv_t[t * conv_stride..(t + 1) * conv_stride];
                for vh_t in 0..v_heads {
                    let vh_g = tiled_to_grouped(vh_t);
                    drow[2 * key_total + vh_t * dv..2 * key_total + (vh_t + 1) * dv]
                        .copy_from_slice(
                            &srow[2 * key_total + vh_g * dv..2 * key_total + (vh_g + 1) * dv],
                        );
                    g_t[t * v_heads + vh_t] = g_g[t * v_heads + vh_g];
                    beta_t[t * v_heads + vh_t] = beta_g[t * v_heads + vh_g];
                }
            }
            for vh_t in 0..v_heads {
                let vh_g = tiled_to_grouped(vh_t);
                state_t[vh_t * dv * dk..(vh_t + 1) * dv * dk]
                    .copy_from_slice(&state_g[vh_g * dv * dk..(vh_g + 1) * dv * dk]);
            }

            let shape_g = GdnStepShape::new(tokens, v_heads, dv, dk, k_heads, key_total).unwrap();
            let shape_t = shape_g.with_tiled_kv_heads(true);
            assert!(supports_gdn_wy_tensor_prefill(shape_t));
            let ws_bytes =
                gdn_wy_workspace_bytes(tokens, v_heads, dv, dk, k_heads, key_total).unwrap();
            let b_ws = device.buffer(ws_bytes).unwrap();
            let b_cg = device.buffer_from_bytes(&f32_bytes(&conv_g)).unwrap();
            let b_gg = device.buffer_from_bytes(&f32_bytes(&g_g)).unwrap();
            let b_bg = device.buffer_from_bytes(&f32_bytes(&beta_g)).unwrap();
            let b_sg = device.buffer_from_bytes(&f32_bytes(&state_g)).unwrap();
            let b_og = device.buffer(tokens * val_total * 4).unwrap();

            let b_ct = device.buffer_from_bytes(&f32_bytes(&conv_t)).unwrap();
            let b_gt = device.buffer_from_bytes(&f32_bytes(&g_t)).unwrap();
            let b_bt = device.buffer_from_bytes(&f32_bytes(&beta_t)).unwrap();
            let b_st = device.buffer_from_bytes(&f32_bytes(&state_t)).unwrap();
            let b_ot = device.buffer(tokens * val_total * 4).unwrap();

            let b_s_neg = device.buffer_from_bytes(&f32_bytes(&state_t)).unwrap();
            let b_o_neg = device.buffer(tokens * val_total * 4).unwrap();

            {
                let enc = device.encode().unwrap();
                encode_gdn_wy_tensor_prefill(
                    &enc, shape_g, &b_cg, &b_gg, &b_bg, &b_sg, &b_og, &b_ws,
                )
                .unwrap();
                encode_gdn_wy_tensor_prefill(
                    &enc, shape_t, &b_ct, &b_gt, &b_bt, &b_st, &b_ot, &b_ws,
                )
                .unwrap();
                encode_gdn_wy_tensor_prefill(
                    &enc, shape_g, &b_ct, &b_gt, &b_bt, &b_s_neg, &b_o_neg, &b_ws,
                )
                .unwrap();
                enc.finish().unwrap();
            }

            let out_g = b_og.read_f32().unwrap();
            let out_t = b_ot.read_f32().unwrap();
            let out_neg = b_o_neg.read_f32().unwrap();
            let st_g = b_sg.read_f32().unwrap();
            let st_t = b_st.read_f32().unwrap();

            let mut max_out = 0.0f32;
            for t in 0..tokens {
                for vh_t in 0..v_heads {
                    let vh_g = tiled_to_grouped(vh_t);
                    for d in 0..dv {
                        let a = out_t[(t * v_heads + vh_t) * dv + d];
                        let b = out_g[(t * v_heads + vh_g) * dv + d];
                        max_out = max_out.max((a - b).abs());
                    }
                }
            }
            let mut max_st = 0.0f32;
            for vh_t in 0..v_heads {
                let vh_g = tiled_to_grouped(vh_t);
                for i in 0..(dv * dk) {
                    max_st =
                        max_st.max((st_t[vh_t * dv * dk + i] - st_g[vh_g * dv * dk + i]).abs());
                }
            }
            assert!(
                max_out <= 1e-5 && max_st <= 1e-5,
                "gdn_wy_tensor_c64 tiled_kv_heads parity failed: max_out={max_out}, max_st={max_st}"
            );
            let neg_diff = out_t
                .iter()
                .zip(out_neg.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                neg_diff > 1e-3,
                "gdn_wy_tensor_c64 tiled_kv_heads negative control failed: diff={neg_diff}"
            );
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

    #[test]
    fn attention_hd256_int8_prefill_and_split_boundary_matrix_matches_cpu_reference() {
        use crate::kv_pool::{
            encode_attention_gqa_paged, KvFormat, KvPoolLayout, DEFAULT_KV_PAGE_SIZE,
            PAGED_KV_KERNELS,
        };
        use crate::nn::{AttentionShape, Q4_TENSOR_KERNEL};

        const TOLERANCE_ABS: f32 = 1.5e-2;
        const TOLERANCE_REL: f32 = 2.0e-2;

        let mut kernels = vec![Q4_TENSOR_KERNEL];
        kernels.extend_from_slice(PAGED_KV_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        let qheads = 12usize;
        let kv_heads = 2usize;
        let head_dim = 256usize;
        let scale = (head_dim as f32).sqrt().recip();
        let layout =
            KvPoolLayout::new(KvFormat::Int8, 1, DEFAULT_KV_PAGE_SIZE, kv_heads, head_dim).unwrap();

        // Negative controls: `kv_len = 0, tokens = 0` rejected by `AttentionShape::new`;
        // `tokens = 1` rejected by tensor prefill/split contracts; unaligned `partial_byte_offset`
        // and undersized buffers rejected by stage/combine helpers.
        assert!(
            AttentionShape::new(0, qheads, head_dim, kv_heads, 0, 1024, scale).is_err(),
            "zero-query shape must be rejected"
        );
        let one_tok_shape =
            AttentionShape::new(1, qheads, head_dim, kv_heads, 0, 1024, scale).unwrap();
        assert!(!supports_attention_prefill_tensor_paged(
            layout,
            one_tok_shape
        ));
        assert!(!supports_attention_prefill_tensor_paged_split_int8(
            layout,
            one_tok_shape
        ));

        // Build 256 distinct physical INT8 KV pages (8,192 physical token slots) with non-uniform
        // scales so online softmax rescales (`LAZY_MAX_STEP`) and folded `v_scale` are exercised,
        // then map 2,260 logical pages (`72,320` tokens) onto them via a non-monotonic page table.
        let num_phys_pages = 256usize;
        let max_logical_tokens = 70_033usize + 2048usize;
        let num_logical_pages = max_logical_tokens.div_ceil(layout.page_size);
        let slot_bytes = layout.slot_bytes();
        let k_off = layout.k_offset(0) as usize;
        let ks_off = layout.k_scale_offset(0) as usize;
        let v_off = layout.v_offset(0) as usize;
        let vs_off = layout.v_scale_offset(0) as usize;

        let mut pool_host = vec![0u8; num_phys_pages * slot_bytes];
        for phys in 0..num_phys_pages {
            let p_base = phys * slot_bytes;
            for ip in 0..layout.page_size {
                for kvh in 0..kv_heads {
                    let tok_id = phys * layout.page_size + ip;
                    // Periodically inject higher-scale spikes to trigger online-softmax rescales.
                    let spike = if (tok_id * 13 + kvh * 7).is_multiple_of(97) {
                        0.055f32
                    } else {
                        0.014f32
                    };
                    let ks = spike * (0.75 + ((tok_id * 5 + kvh * 3) % 11) as f32 * 0.05);
                    let vs = 0.009f32 + ((tok_id * 11 + kvh * 5) % 19) as f32 * 0.0035;
                    let sc_idx = (ip * kv_heads + kvh) * 4;
                    pool_host[p_base + ks_off + sc_idx..p_base + ks_off + sc_idx + 4]
                        .copy_from_slice(&ks.to_le_bytes());
                    pool_host[p_base + vs_off + sc_idx..p_base + vs_off + sc_idx + 4]
                        .copy_from_slice(&vs.to_le_bytes());

                    let hd_idx = (ip * kv_heads + kvh) * head_dim;
                    for d in 0..head_dim {
                        let h1 = ((tok_id as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add((d as u64) * 131 + (kvh as u64) * 17)
                            >> 56) as i32
                            - 128;
                        let h2 = ((tok_id as u64)
                            .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                            .wrapping_add((d as u64) * 257 + (kvh as u64) * 31)
                            >> 56) as i32
                            - 128;
                        let kc = h1.clamp(-127, 127) as i8;
                        let vc = h2.clamp(-127, 127) as i8;
                        pool_host[p_base + k_off + hd_idx + d] = kc as u8;
                        pool_host[p_base + v_off + hd_idx + d] = vc as u8;
                    }
                }
            }
        }

        let pt_host: Vec<u32> = (0..num_logical_pages)
            .map(|lp| ((lp * 73 + 19) % num_phys_pages) as u32)
            .collect();
        let pt_host_lane1: Vec<u32> = (0..num_logical_pages)
            .map(|lp| ((lp * 41 + 7) % num_phys_pages) as u32)
            .collect();
        let mut pt_both = pt_host.clone();
        pt_both.extend_from_slice(&pt_host_lane1);

        let max_q = 2048usize;
        let q_host = prng_f32((max_q + 32) * qheads * head_dim, 0x70a1_b2c3, 1.15);

        let b_pool = device.buffer_from_bytes(&pool_host).unwrap();
        let b_pt = device.buffer_from_bytes(&u32_bytes(&pt_both)).unwrap();
        let b_q = device.buffer_from_bytes(&f32_bytes(&q_host)).unwrap();
        let b_out = device.buffer((max_q + 32) * qheads * head_dim * 4).unwrap();
        let b_partial = device.buffer(MAX_TENSOR_SPLIT_PARTIAL_BYTES).unwrap();
        let b_meta = device.buffer(4 * 1024 * 1024).unwrap();

        // Negative control on misaligned `partial_byte_offset`.
        {
            let bad_sh =
                AttentionShape::new(8, qheads, head_dim, kv_heads, 4096, 8192, scale).unwrap();
            let enc = device.encode().unwrap();
            let err = encode_attention_prefill_tensor_paged_split_int8_stage_at(
                &enc, layout, 0, bad_sh, &b_q, 0, &b_pool, &b_pt, 0, &b_partial, 8, &b_meta, 0,
            )
            .expect_err("misaligned partial_byte_offset must be rejected");
            assert!(matches!(err, GpuError::Encode(_)));
            let _ = enc.finish();
        }

        // Exact FP32 CPU reference over all logical keys `0..k_end` using pre-decoded physical
        // slot dot products (`8,192` slots) followed by exact sequential `0..k_end` FP32 softmax
        // and weighted V accumulation over `page_table`.
        let gqa = qheads / kv_heads;
        let check_row_head = |got: &[f32],
                              q_slice: &[f32],
                              pt: &[u32],
                              qi: usize,
                              h: usize,
                              k_limit: usize,
                              tree_mask_opt: Option<(usize, u32)>,
                              ctx: &str| {
            let kvh = h / gqa;
            let q_row = &q_slice[(qi * qheads + h) * head_dim..(qi * qheads + h + 1) * head_dim];
            let num_slots = num_phys_pages * layout.page_size;
            let mut slot_logits = vec![0.0f32; num_slots];
            for phys in 0..num_phys_pages {
                let p_base = phys * slot_bytes;
                for ip in 0..layout.page_size {
                    let ks = f32::from_le_bytes(
                        pool_host[p_base + ks_off + (ip * kv_heads + kvh) * 4
                            ..p_base + ks_off + (ip * kv_heads + kvh) * 4 + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let k_ptr = &pool_host[p_base + k_off + (ip * kv_heads + kvh) * head_dim
                        ..p_base + k_off + (ip * kv_heads + kvh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_row[d] * (k_ptr[d] as i8 as f32);
                    }
                    slot_logits[phys * layout.page_size + ip] = dot * ks * scale;
                }
            }

            let mut m_max = f32::NEG_INFINITY;
            for key in 0..k_limit {
                if let Some((off, mask)) = tree_mask_opt {
                    if key >= off && ((mask >> (key - off)) & 1) == 0 {
                        continue;
                    }
                }
                let slot = (pt[key / layout.page_size] as usize) * layout.page_size
                    + (key % layout.page_size);
                m_max = m_max.max(slot_logits[slot]);
            }
            let mut slot_weights = vec![0.0f32; num_slots];
            let mut denom = 0.0f32;
            for key in 0..k_limit {
                if let Some((off, mask)) = tree_mask_opt {
                    if key >= off && ((mask >> (key - off)) & 1) == 0 {
                        continue;
                    }
                }
                let slot = (pt[key / layout.page_size] as usize) * layout.page_size
                    + (key % layout.page_size);
                let w = (slot_logits[slot] - m_max).exp();
                denom += w;
                slot_weights[slot] += w;
            }
            let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            let mut ref_out = vec![0.0f32; head_dim];
            for phys in 0..num_phys_pages {
                let p_base = phys * slot_bytes;
                for ip in 0..layout.page_size {
                    let w = slot_weights[phys * layout.page_size + ip] * inv_denom;
                    if w == 0.0 {
                        continue;
                    }
                    let vs = f32::from_le_bytes(
                        pool_host[p_base + vs_off + (ip * kv_heads + kvh) * 4
                            ..p_base + vs_off + (ip * kv_heads + kvh) * 4 + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let w_scaled = w * vs;
                    let v_ptr = &pool_host[p_base + v_off + (ip * kv_heads + kvh) * head_dim
                        ..p_base + v_off + (ip * kv_heads + kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        ref_out[d] += w_scaled * (v_ptr[d] as i8 as f32);
                    }
                }
            }

            let got_row = &got[(qi * qheads + h) * head_dim..(qi * qheads + h + 1) * head_dim];
            for d in 0..head_dim {
                let diff = (got_row[d] - ref_out[d]).abs();
                let limit = TOLERANCE_ABS.max(TOLERANCE_REL * ref_out[d].abs());
                assert!(
                    diff <= limit,
                    "{ctx} qi={qi} h={h} d={d}: got={} ref={} diff={diff} limit={limit}",
                    got_row[d],
                    ref_out[d]
                );
            }
        };

        let kv_offsets = [0usize, 1, 30, 31, 32, 33, 4096, 70_000];
        let query_counts = [1usize, 8, 16, 64, 141, 256, 512, 1024, 2048];

        for &offset in &kv_offsets {
            for &num_queries in &query_counts {
                // `offset = 30` is specifically paired with `num_queries = 1` so `total_kv = 31`
                // (`< 32` single-page partial tail) is covered alongside `offset = 31`.
                if offset == 30 && num_queries != 1 {
                    continue;
                }
                let total_kv = offset + num_queries;
                let cap = total_kv.div_ceil(layout.page_size) * layout.page_size;
                let shape = AttentionShape::new(
                    num_queries,
                    qheads,
                    head_dim,
                    kv_heads,
                    offset,
                    cap,
                    scale,
                )
                .unwrap();

                let mut sample_q = vec![0usize];
                for &cand in &[
                    1usize,
                    7,
                    8,
                    15,
                    16,
                    63,
                    64,
                    95,
                    96,
                    140,
                    num_queries / 2,
                    num_queries.saturating_sub(1),
                ] {
                    if cand < num_queries && !sample_q.contains(&cand) {
                        sample_q.push(cand);
                    }
                }

                if num_queries == 1 {
                    let enc = device.encode().unwrap();
                    encode_attention_gqa_paged(
                        &enc, layout, 0, shape, &b_q, &b_pool, &b_pt, &b_out,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got = b_out.read_f32().unwrap();
                    for &h in &[0usize, 5, 6, 11] {
                        check_row_head(
                            &got,
                            &q_host,
                            &pt_host,
                            0,
                            h,
                            offset + 1,
                            None,
                            &format!("gqa_paged(off={offset},q=1,total_kv={total_kv})"),
                        );
                    }
                    continue;
                }

                // 1. Unsplit `encode_attention_prefill_tensor_paged` when `supports_attention_prefill_tensor_paged`
                //    holds (`num_queries >= 16`).
                if supports_attention_prefill_tensor_paged(layout, shape) {
                    let enc = device.encode().unwrap();
                    encode_attention_prefill_tensor_paged(
                        &enc, layout, 0, shape, &b_q, &b_pool, &b_pt, &b_out,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got = b_out.read_f32().unwrap();
                    for &qi in &sample_q {
                        for &h in &[0usize, 7] {
                            check_row_head(
                                &got,
                                &q_host,
                                &pt_host,
                                qi,
                                h,
                                offset + qi + 1,
                                None,
                                &format!("prefill_int8(off={offset},q={num_queries})"),
                            );
                        }
                    }
                }

                // 2. Split-KV `encode_attention_prefill_tensor_paged_split_int8` whenever scratch fits.
                let plan = tensor_split_attn_plan(layout, shape).unwrap();
                if plan.partial_bytes <= b_partial.len() && plan.meta_bytes <= b_meta.len() {
                    let enc = device.encode().unwrap();
                    encode_attention_prefill_tensor_paged_split_int8(
                        &enc, layout, 0, shape, &b_q, &b_pool, &b_pt, &b_partial, &b_meta, &b_out,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got = b_out.read_f32().unwrap();
                    for &qi in &sample_q {
                        for &h in &[0usize, 7] {
                            check_row_head(
                                &got,
                                &q_host,
                                &pt_host,
                                qi,
                                h,
                                offset + qi + 1,
                                None,
                                &format!(
                                    "split_int8(off={offset},q={num_queries},splits={})",
                                    plan.splits
                                ),
                            );
                        }
                    }
                }
            }
        }

        // Verify short-context `offset = 8192, M = 512` and multi-wave `M = 1024` (`256 >= 160` TGs)
        // stay unsplit while `offset = 70_000, M = 512` (`128 < 160` TGs) uses wave-aligned Split-KV.
        let qwen_layout =
            KvPoolLayout::new(KvFormat::Int8, 1, DEFAULT_KV_PAGE_SIZE, 4, 256).unwrap();
        assert!(!uses_attention_prefill_tensor_paged_split_int8(
            qwen_layout,
            AttentionShape::new(512, 24, 256, 4, 8_192, 16_384, scale).unwrap()
        ));
        assert!(uses_attention_prefill_tensor_paged_split_int8(
            qwen_layout,
            AttentionShape::new(512, 24, 256, 4, 70_000, 81_920, scale).unwrap()
        ));
        assert!(!uses_attention_prefill_tensor_paged_split_int8(
            qwen_layout,
            AttentionShape::new(1024, 24, 256, 4, 32_768, 81_920, scale).unwrap()
        ));
        let plan_w8 = tensor_split_attn_plan(
            qwen_layout,
            AttentionShape::new(8, 24, 256, 4, 75_012, 81_920, scale).unwrap(),
        )
        .unwrap();
        assert_eq!(plan_w8.q_blocks, 2);
        assert_eq!(plan_w8.splits, 25);
        let plan_w16 = tensor_split_attn_plan(
            qwen_layout,
            AttentionShape::new(16, 24, 256, 4, 75_012, 81_920, scale).unwrap(),
        )
        .unwrap();
        assert_eq!(plan_w16.q_blocks, 3);
        assert_eq!(plan_w16.splits, 16);
        let plan_m512 = tensor_split_attn_plan(
            qwen_layout,
            AttentionShape::new(512, 24, 256, 4, 70_016, 81_920, scale).unwrap(),
        )
        .unwrap();
        assert_eq!(plan_m512.splits, 5);
        // Verify narrow-KV-head Split-KV scales past 64 splits up to `MAX_TENSOR_INT8_ATTENTION_SPLITS = 128`.
        let narrow_layout =
            KvPoolLayout::new(KvFormat::Int8, 1, DEFAULT_KV_PAGE_SIZE, 2, 256).unwrap();
        let plan_narrow = tensor_split_attn_plan(
            narrow_layout,
            AttentionShape::new(4, 12, 256, 2, 75_012, 81_920, scale).unwrap(),
        )
        .unwrap();
        assert!(
            plan_narrow.splits > 64 && plan_narrow.splits <= 100,
            "expected >64 splits for 2-KV-head Bq32 wave fill, got {}",
            plan_narrow.splits
        );
        let single_kv_layout =
            KvPoolLayout::new(KvFormat::Int8, 1, DEFAULT_KV_PAGE_SIZE, 1, 256).unwrap();
        let plan_single_kv = tensor_split_attn_plan(
            single_kv_layout,
            AttentionShape::new(4, 6, 256, 1, 65_532, 81_920, scale).unwrap(),
        )
        .unwrap();
        assert_eq!(plan_single_kv.splits, MAX_TENSOR_INT8_ATTENTION_SPLITS);

        // 3. Overlapped `c = 2` tree verify (`Lane 0: W = 8` on `BQ = 64`, `Lane 1: W = 16` on `BQ = 96`)
        //    with disjoint `(partial_off, meta_off)` across `offset = 31, 33, 4096, 70_000`.
        let masks8: [u32; 8] = [
            0b0000_0001,
            0b0000_0011,
            0b0000_0111,
            0b0000_1111,
            0b0001_0001,
            0b0011_0001,
            0b0100_0011,
            0b1000_0111,
        ];
        let mut masks16 = [0u32; 16];
        let parent16: [i32; 16] = [-1, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 8, 9, 10, 12];
        for r in 0..16 {
            let bit = 1u32 << r;
            masks16[r] = if parent16[r] < 0 {
                bit
            } else {
                masks16[parent16[r] as usize] | bit
            };
        }
        for &off0 in &[31usize, 33, 4096, 70_000] {
            let off1 = off0 + 17;
            let sh0 = AttentionShape::new(
                8,
                qheads,
                head_dim,
                kv_heads,
                off0,
                (off1 + 32).div_ceil(32) * 32,
                scale,
            )
            .unwrap();
            let sh1 = AttentionShape::new(
                16,
                qheads,
                head_dim,
                kv_heads,
                off1,
                (off1 + 32).div_ceil(32) * 32,
                scale,
            )
            .unwrap();
            let q1_elem_off = 8 * qheads * head_dim;
            let q1_byte_off = q1_elem_off * 4;
            let pt1_byte_off = num_logical_pages * 4;

            let enc = device.encode().unwrap();
            let p0 = encode_attention_prefill_tensor_paged_split_tree_int8_stage_at(
                &enc, layout, 0, sh0, &masks8, &b_q, 0, &b_pool, &b_pt, 0, &b_partial, 0, &b_meta,
                0,
            )
            .unwrap();
            let part1_off = align_split_scratch_bytes(p0.partial_bytes);
            let meta1_off = align_split_scratch_bytes(p0.meta_bytes);
            let p1 = encode_attention_prefill_tensor_paged_split_tree_int8_stage_at(
                &enc,
                layout,
                0,
                sh1,
                &masks16,
                &b_q,
                q1_byte_off,
                &b_pool,
                &b_pt,
                pt1_byte_off,
                &b_partial,
                part1_off,
                &b_meta,
                meta1_off,
            )
            .unwrap();
            encode_attention_tensor_split_combine_at(
                &enc, layout, 0, sh0, p0, &b_partial, 0, &b_meta, 0, &b_out, 0,
            )
            .unwrap();
            encode_attention_tensor_split_combine_at(
                &enc,
                layout,
                0,
                sh1,
                p1,
                &b_partial,
                part1_off,
                &b_meta,
                meta1_off,
                &b_out,
                q1_byte_off,
            )
            .unwrap();
            enc.finish().unwrap();

            let got = b_out.read_f32().unwrap();
            for &qi in &[0usize, 3, 5, 7] {
                for &h in &[0usize, 7] {
                    check_row_head(
                        &got,
                        &q_host,
                        &pt_host,
                        qi,
                        h,
                        off0 + 8,
                        Some((off0, masks8[qi])),
                        &format!("c2_tree_lane0(off={off0})"),
                    );
                }
            }
            let got1 = &got[q1_elem_off..q1_elem_off + 16 * qheads * head_dim];
            let q1_slice = &q_host[q1_elem_off..q1_elem_off + 16 * qheads * head_dim];
            for &qi in &[0usize, 7, 8, 12, 15] {
                for &h in &[0usize, 7] {
                    check_row_head(
                        got1,
                        q1_slice,
                        &pt_host_lane1,
                        qi,
                        h,
                        off1 + 16,
                        Some((off1, masks16[qi])),
                        &format!("c2_tree_lane1(off={off1})"),
                    );
                }
            }
        }
    }

    #[test]
    fn attention_prefill_tensor_paged_split_bf16_parity_tree_nan_tail_and_bench() {
        let Ok(device) = Device::open(&[crate::nn::Q4_TENSOR_KERNEL]) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }
        let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits(u32::from(h) << 16) };

        let make_tree_masks = |n: usize| -> Vec<u32> {
            // Two-branch speculative tree rooted at 0 so sibling masking is strictly exercised.
            let mut masks = vec![0u32; n];
            masks[0] = 1u32;
            for i in 1..n {
                let parent = if i == 1 || i == (n / 2).max(2) {
                    0
                } else {
                    i - 1
                };
                masks[i] = masks[parent] | (1u32 << i);
            }
            masks
        };

        for &(head_dim, qheads, kv_heads) in
            &[(128usize, 16usize, 4usize), (256usize, 24usize, 4usize)]
        {
            let layout = crate::kv_pool::KvPoolLayout::new(
                crate::kv_pool::KvFormat::Bf16,
                1,
                32,
                kv_heads,
                head_dim,
            )
            .unwrap();
            let scale = (head_dim as f32).powf(-0.5);
            let max_kv = 2112usize;
            let num_pages = max_kv.div_ceil(32);

            let mut pool_bytes = vec![0u8; num_pages * layout.slot_bytes()];
            // Poison every slot with BF16 NaN (0x7fc0) first so any unmasked tail read fails immediately.
            for chunk in pool_bytes.as_chunks_mut::<2>().0 {
                *chunk = 0x7fc0u16.to_le_bytes();
            }
            let pt_host: Vec<u32> = (0..num_pages).map(|p| (num_pages - 1 - p) as u32).collect();

            let mut kv_k_f32 = vec![0.0f32; max_kv * kv_heads * head_dim];
            let mut kv_v_f32 = vec![0.0f32; max_kv * kv_heads * head_dim];
            let write_kv_range = |pool: &mut [u8],
                                  k_ref: &mut [f32],
                                  v_ref: &mut [f32],
                                  len: usize| {
                let mut st = 0x51a7_9b3du64 ^ (head_dim as u64);
                let mut next = || -> f32 {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((st >> 40) as f32) / ((1u32 << 24) as f32);
                    (u * 2.0 - 1.0) * 0.65
                };
                let hbytes = head_dim * 2;
                let row_bytes = kv_heads * hbytes;
                for pos in 0..len {
                    let phys = pt_host[pos / 32] as usize;
                    let in_page = pos % 32;
                    let slot = phys * layout.slot_bytes();
                    for kh in 0..kv_heads {
                        let k_off =
                            slot + layout.k_offset(0) as usize + in_page * row_bytes + kh * hbytes;
                        let v_off =
                            slot + layout.v_offset(0) as usize + in_page * row_bytes + kh * hbytes;
                        let base = (pos * kv_heads + kh) * head_dim;
                        for d in 0..head_dim {
                            let kf = next();
                            let vf = next();
                            let kh16 = f32_to_bf16(kf);
                            let vh16 = f32_to_bf16(vf);
                            k_ref[base + d] = bf16_to_f32(kh16);
                            v_ref[base + d] = bf16_to_f32(vh16);
                            pool[k_off + d * 2..k_off + d * 2 + 2]
                                .copy_from_slice(&kh16.to_le_bytes());
                            pool[v_off + d * 2..v_off + d * 2 + 2]
                                .copy_from_slice(&vh16.to_le_bytes());
                        }
                    }
                }
            };

            let cpu_ref = |q_host: &[f32],
                           k_ref: &[f32],
                           v_ref: &[f32],
                           tokens: usize,
                           offset: usize,
                           masks: Option<&[u32]>|
             -> Vec<f32> {
                let gqa = qheads / kv_heads;
                let mut out = vec![0.0f32; tokens * qheads * head_dim];
                let total_kv = offset + tokens;
                for qi in 0..tokens {
                    for h in 0..qheads {
                        let kh = h / gqa;
                        let q_off = (qi * qheads + h) * head_dim;
                        let mut scores = vec![f64::NEG_INFINITY; total_kv];
                        let mut max_s = f64::NEG_INFINITY;
                        for (kp, score) in scores.iter_mut().enumerate() {
                            let allow = match masks {
                                Some(m) => kp < offset || (((m[qi] >> (kp - offset)) & 1u32) != 0),
                                None => kp <= offset + qi,
                            };
                            if !allow {
                                continue;
                            }
                            let k_off = (kp * kv_heads + kh) * head_dim;
                            let mut dot = 0.0f64;
                            for d in 0..head_dim {
                                let qb = bf16_to_f32(f32_to_bf16(q_host[q_off + d])) as f64;
                                dot += qb * (k_ref[k_off + d] as f64);
                            }
                            let s = dot * (scale as f64);
                            *score = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum = 0.0f64;
                        let mut acc = vec![0.0f64; head_dim];
                        for (kp, &score) in scores.iter().enumerate() {
                            if !score.is_finite() {
                                continue;
                            }
                            let w = (score - max_s).exp();
                            sum += w;
                            let v_off = (kp * kv_heads + kh) * head_dim;
                            for d in 0..head_dim {
                                acc[d] += w * (v_ref[v_off + d] as f64);
                            }
                        }
                        let o_off = (qi * qheads + h) * head_dim;
                        for d in 0..head_dim {
                            out[o_off + d] = (acc[d] / sum) as f32;
                        }
                    }
                }
                out
            };

            let b_pt = device.buffer_from_bytes(&u32_bytes(&pt_host)).unwrap();
            // Exercise Bq32 (W=4 -> 24 Q-rows), Bq48 (W=8 -> 48 Q-rows), and Bq64
            // (W=11, 16, 19, 32) across both causal and tree-masked BF16 Split-KV.
            for &(offset, tokens, test_tree) in &[
                (2048usize, 4usize, true),
                (2048usize, 8usize, true),
                (2048usize, 11usize, true),
                (2048usize, 16usize, true),
                (2048usize, 19usize, false),
                (2048usize, 32usize, false),
            ] {
                for chunk in pool_bytes.as_chunks_mut::<2>().0 {
                    *chunk = 0x7fc0u16.to_le_bytes();
                }
                write_kv_range(
                    &mut pool_bytes,
                    &mut kv_k_f32,
                    &mut kv_v_f32,
                    offset + tokens,
                );
                let b_pool = device.buffer_from_bytes(&pool_bytes).unwrap();

                let mut st = 0x9e37_79b9u64 ^ ((head_dim * 31 + tokens) as u64);
                let q_host: Vec<f32> = (0..tokens * qheads * head_dim)
                    .map(|_| {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let u = ((st >> 40) as f32) / ((1u32 << 24) as f32);
                        (u * 2.0 - 1.0) * 0.7
                    })
                    .collect();
                let b_q = device.buffer_from_bytes(&f32_bytes(&q_host)).unwrap();
                let shape = crate::nn::AttentionShape::new(
                    tokens, qheads, head_dim, kv_heads, offset, max_kv, scale,
                )
                .unwrap();
                assert!(supports_attention_prefill_tensor_paged_split(layout, shape));
                assert!(uses_attention_prefill_tensor_paged_split(layout, shape));
                let plan = tensor_split_attn_plan(layout, shape).unwrap();
                assert!(plan.splits >= 2);
                let b_partial = device.buffer(plan.partial_bytes).unwrap();
                let b_meta = device.buffer(plan.meta_bytes).unwrap();
                let b_out = device.buffer(tokens * qheads * head_dim * 4).unwrap();

                // 1. Causal Split-KV BF16 parity (with NaN-poisoned tail slots).
                let enc = device.encode().unwrap();
                encode_attention_prefill_tensor_paged_split(
                    &enc, layout, 0, shape, &b_q, &b_pool, &b_pt, &b_partial, &b_meta, &b_out,
                )
                .unwrap();
                enc.finish().unwrap();
                let got = b_out.read_f32().unwrap();
                let ref_causal = cpu_ref(&q_host, &kv_k_f32, &kv_v_f32, tokens, offset, None);
                let max_abs = got
                    .iter()
                    .zip(&ref_causal)
                    .map(|(a, b)| {
                        assert!(
                            a.is_finite(),
                            "non-finite BF16 split output for hd={head_dim} tokens={tokens}"
                        );
                        (a - b).abs()
                    })
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs < 3.0e-3,
                    "BF16 split causal parity failed (hd={head_dim} tokens={tokens} splits={}): max_abs={max_abs:.6}",
                    plan.splits
                );

                // 2. Tree-masked Split-KV BF16 parity + negative control.
                if test_tree {
                    let masks = make_tree_masks(tokens);
                    assert!(supports_attention_prefill_tensor_paged_split_tree(
                        layout, shape
                    ));
                    assert!(uses_attention_prefill_tensor_paged_split_tree(
                        layout, shape
                    ));
                    let enc = device.encode().unwrap();
                    encode_attention_prefill_tensor_paged_split_tree(
                        &enc, layout, 0, shape, &masks, &b_q, &b_pool, &b_pt, &b_partial, &b_meta,
                        &b_out,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got_tree = b_out.read_f32().unwrap();
                    let ref_tree =
                        cpu_ref(&q_host, &kv_k_f32, &kv_v_f32, tokens, offset, Some(&masks));
                    let max_abs_tree = got_tree
                        .iter()
                        .zip(&ref_tree)
                        .map(|(a, b)| {
                            assert!(a.is_finite(), "non-finite BF16 split tree output");
                            (a - b).abs()
                        })
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_abs_tree < 3.0e-3,
                        "BF16 split tree parity failed (hd={head_dim} tokens={tokens}): max_abs={max_abs_tree:.6}"
                    );

                    // Negative control: corrupt branch-2 root mask so it attends to branch-1 tokens.
                    let mut bad_masks = masks.clone();
                    let b2 = (tokens / 2).max(2);
                    bad_masks[b2] |= 1u32 << 1;
                    let enc = device.encode().unwrap();
                    encode_attention_prefill_tensor_paged_split_tree(
                        &enc, layout, 0, shape, &bad_masks, &b_q, &b_pool, &b_pt, &b_partial,
                        &b_meta, &b_out,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got_bad = b_out.read_f32().unwrap();
                    let diff_neg = got_bad
                        .iter()
                        .zip(&ref_tree)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        diff_neg > 1.0e-4,
                        "BF16 split tree negative control did not diverge: diff={diff_neg:.6}"
                    );
                }
            }
        }

        if std::env::var("GENIE_BENCH_TENSOR_ATTN").is_ok() {
            use mtl::MTLComputePipelineState;
            for kname in [
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ32_HD256_BF16_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ48_HD256_BF16_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_BF16_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ32_HD256_BF16_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_BQ48_HD256_BF16_KERNEL,
                ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_TREE_HD256_BF16_KERNEL,
            ] {
                if let Some(pso) = device.pipelines.get(kname) {
                    println!(
                        "=== PSO {kname}: max_threads={} static_tg_mem={} ===",
                        pso.max_total_threads_per_threadgroup(),
                        pso.static_threadgroup_memory_length(),
                    );
                }
            }
            let num_layers = 16usize;
            let qheads = 24usize;
            let kv_heads = 4usize;
            let head_dim = 256usize;
            let kv_len = 65_536usize;
            let layout = crate::kv_pool::KvPoolLayout::new(
                crate::kv_pool::KvFormat::Bf16,
                num_layers,
                32,
                kv_heads,
                head_dim,
            )
            .unwrap();
            let num_pages = kv_len.div_ceil(32);
            let b_pool = device.buffer(num_pages * layout.slot_bytes()).unwrap();
            let pt: Vec<u32> = (0..num_pages as u32).collect();
            let b_pt = device.buffer_from_bytes(&u32_bytes(&pt)).unwrap();
            let b_q = device.buffer(16 * qheads * head_dim * 4).unwrap();
            let b_out = device.buffer(16 * qheads * head_dim * 4).unwrap();
            let b_partial = device.buffer(128 * 16 * qheads * head_dim * 4).unwrap();
            let b_meta = device.buffer(128 * 16 * qheads * 2 * 4).unwrap();
            for &rows in &[4usize, 8, 10, 16] {
                let shape = crate::nn::AttentionShape::new(
                    rows,
                    qheads,
                    head_dim,
                    kv_heads,
                    kv_len - rows,
                    kv_len,
                    (head_dim as f32).powf(-0.5),
                )
                .unwrap();
                let plan = tensor_split_attn_plan(layout, shape).unwrap();
                let def_tile = default_tensor_split_query_tile(layout, shape);
                // Warmup + median of 7
                for _ in 0..3 {
                    let enc = device.encode().unwrap();
                    for l in 0..num_layers {
                        encode_attention_prefill_tensor_paged_split(
                            &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_partial, &b_meta,
                            &b_out,
                        )
                        .unwrap();
                    }
                    enc.finish().unwrap();
                }
                let mut times = Vec::new();
                for _ in 0..7 {
                    let t0 = std::time::Instant::now();
                    let enc = device.encode().unwrap();
                    for l in 0..num_layers {
                        encode_attention_prefill_tensor_paged_split(
                            &enc, layout, l, shape, &b_q, &b_pool, &b_pt, &b_partial, &b_meta,
                            &b_out,
                        )
                        .unwrap();
                    }
                    enc.finish().unwrap();
                    times.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                times.sort_by(f64::total_cmp);
                let med = times[times.len() / 2];
                let bytes_gb = (num_layers * kv_len * kv_heads * head_dim * 4) as f64 / 1e9;
                println!(
                    "BF16 16L 65K W={rows:2}: default={def_tile:?} q_blocks={} splits={:3} med={med:6.2}ms ({:5.1} GB/s)",
                    plan.q_blocks,
                    plan.splits,
                    bytes_gb / (med / 1000.0)
                );
                for (tile, kname) in [
                    (
                        TensorSplitQueryTile::Bq32,
                        ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ32_HD256_BF16_KERNEL,
                    ),
                    (
                        TensorSplitQueryTile::Bq48,
                        ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_BQ48_HD256_BF16_KERNEL,
                    ),
                    (
                        TensorSplitQueryTile::Bq64,
                        ATTENTION_PREFILL_TENSOR_PAGED_SPLIT_HD256_BF16_KERNEL,
                    ),
                ] {
                    let q_blocks = (rows * (qheads / kv_heads)).div_ceil(tile.bq());
                    for &req_s in &[20usize, 30, 40, 60, 80] {
                        let chunk = kv_len.div_ceil(req_s).div_ceil(PREFILL_ATTN_TENSOR_BK)
                            * PREFILL_ATTN_TENSOR_BK;
                        let splits = kv_len.div_ceil(chunk).max(1);
                        let p = TensorSplitAttnPlan {
                            q_blocks,
                            splits,
                            chunk,
                            partial_bytes: splits * rows * qheads * head_dim * 4,
                            meta_bytes: splits * rows * qheads * 8,
                        };
                        let mut ts = Vec::new();
                        for _ in 0..5 {
                            let t0 = std::time::Instant::now();
                            let enc = device.encode().unwrap();
                            for l in 0..num_layers {
                                let params = TensorPrefillPagedAttnParams {
                                    slot_bytes: layout.slot_bytes() as u64,
                                    k_offset: layout.k_offset(l),
                                    k_scale_offset: layout.k_scale_offset(l),
                                    v_offset: layout.v_offset(l),
                                    v_scale_offset: layout.v_scale_offset(l),
                                    page_size: layout.page_size as u32,
                                    tokens: shape.tokens as u32,
                                    qheads: shape.qheads as u32,
                                    kheads: shape.kv_heads as u32,
                                    head_dim: shape.head_dim as u32,
                                    offset: shape.offset as u32,
                                    splits: p.splits as u32,
                                    chunk: p.chunk as u32,
                                    scale: shape.scale,
                                    _pad: 0,
                                };
                                enc.bind(0, &b_q);
                                enc.bind(1, &b_pool);
                                enc.bind(2, &b_pt);
                                enc.bind(3, &b_partial);
                                enc.bind(4, &b_meta);
                                enc.set_bytes(5, params.as_bytes());
                                enc.dispatch_threadgroups(
                                    kname,
                                    kv_heads,
                                    p.q_blocks * p.splits,
                                    tile.threads_hd256(),
                                )
                                .unwrap();
                                encode_attention_tensor_split_combine_at(
                                    &enc, layout, l, shape, p, &b_partial, 0, &b_meta, 0, &b_out, 0,
                                )
                                .unwrap();
                            }
                            enc.finish().unwrap();
                            ts.push(t0.elapsed().as_secs_f64() * 1000.0);
                        }
                        ts.sort_by(f64::total_cmp);
                        let m = ts[ts.len() / 2];
                        println!(
                            "   tile={tile:?} qb={q_blocks} splits={splits:2} tgs={:3} -> {m:6.2}ms ({:5.1} GB/s)",
                            kv_heads * q_blocks * splits,
                            bytes_gb / (m / 1000.0)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn split_int8_tiled_bq32_bq48_and_splits128_parity_and_negative_control() {
        use crate::kv_pool::{
            encode_attention_paged, encode_cache_write_v_paged, encode_rope_k_paged, KvFormat,
            KvPoolLayout, DEFAULT_KV_PAGE_SIZE, PAGED_KV_KERNELS,
        };
        use crate::nn::{AttentionShape, Q4_TENSOR_KERNEL};

        let mut kernels = vec![Q4_TENSOR_KERNEL];
        kernels.extend_from_slice(PAGED_KV_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        let kv_heads = 4usize;
        let qheads = 24usize;
        let head_dim = 256usize;
        let offset = 8160usize;
        let tokens = 16usize;
        let total_kv = offset + tokens;
        let layout =
            KvPoolLayout::new(KvFormat::Int8, 1, DEFAULT_KV_PAGE_SIZE, kv_heads, head_dim).unwrap();
        let num_pages = total_kv.div_ceil(layout.page_size);
        let b_pool = device.buffer(num_pages * layout.slot_bytes()).unwrap();
        let page_ids: Vec<u32> = (0..num_pages as u32).collect();
        let pt_bytes: Vec<u8> = page_ids.iter().flat_map(|p| p.to_le_bytes()).collect();
        let b_pt = device.buffer_from_bytes(&pt_bytes).unwrap();

        let kv_elems = total_kv * kv_heads * head_dim;
        let mut s = 0x55aa_1357u64;
        let mut next_f = || -> f32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as i32 - (1 << 23)) as f32) / ((1 << 23) as f32) * 0.6
        };
        let k_vals: Vec<f32> = (0..kv_elems).map(|_| next_f()).collect();
        let v_vals: Vec<f32> = (0..kv_elems).map(|_| next_f()).collect();
        let b_k = device
            .buffer_from_bytes(
                &k_vals
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let b_v = device
            .buffer_from_bytes(
                &v_vals
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let enc = device.encode().unwrap();
        encode_rope_k_paged(
            &enc, layout, 0, &b_k, 0, &b_pool, &b_pt, total_kv, 0, 0, 0, 10000.0,
        )
        .unwrap();
        encode_cache_write_v_paged(&enc, layout, 0, &b_v, 0, &b_pool, &b_pt, total_kv, 0).unwrap();
        enc.finish().unwrap();

        let q_vals: Vec<f32> = (0..(tokens * qheads * head_dim))
            .map(|_| next_f())
            .collect();
        let b_q = device
            .buffer_from_bytes(
                &q_vals
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();

        let shape = AttentionShape {
            tokens,
            qheads,
            head_dim,
            kv_heads,
            offset,
            capacity: total_kv + 64,
            scale: (head_dim as f32).sqrt().recip(),
        };
        let out_bytes = tokens * qheads * head_dim * 4;
        let b_ref = device.buffer(out_bytes).unwrap();
        let enc = device.encode().unwrap();
        encode_attention_paged(&enc, layout, 0, shape, &b_q, &b_pool, &b_pt, &b_ref).unwrap();
        enc.finish().unwrap();
        let ref_out = b_ref.read_f32().unwrap();

        let max_plan =
            tensor_split_attn_plan_fixed_splits(layout, shape, TensorSplitQueryTile::Bq32, 128)
                .unwrap();
        assert_eq!(max_plan.splits, 128);
        let b_partial = device.buffer(max_plan.partial_bytes).unwrap();
        let b_meta = device.buffer(max_plan.meta_bytes).unwrap();
        let b_out = device.buffer(out_bytes).unwrap();

        for tile in [
            TensorSplitQueryTile::Bq32,
            TensorSplitQueryTile::Bq48,
            TensorSplitQueryTile::Bq64,
        ] {
            for splits in [40usize, 64, 96, 128] {
                let plan =
                    tensor_split_attn_plan_fixed_splits(layout, shape, tile, splits).unwrap();
                assert!(plan.splits <= splits && plan.splits >= 32);
                if splits == 128 {
                    assert_eq!(plan.splits, 128);
                }
                let enc = device.encode().unwrap();
                encode_attention_prefill_tensor_paged_split_int8_tiled(
                    &enc, layout, 0, shape, tile, plan, None, &b_q, &b_pool, &b_pt, &b_partial,
                    &b_meta, &b_out,
                )
                .unwrap();
                enc.finish().unwrap();
                let got = b_out.read_f32().unwrap();
                let max_abs = got
                    .iter()
                    .zip(&ref_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= 1.5e-2,
                    "tiled split int8 parity failed (tile={tile:?} splits={splits}): max_abs={max_abs:.6}"
                );
            }
        }

        // Tree mask parity + negative control at splits = 128 on Bq32 and Bq48.
        let mut masks = vec![0u32; tokens];
        for (i, mask) in masks.iter_mut().enumerate() {
            *mask = if i == 0 {
                1u32
            } else if i < tokens / 2 {
                (1u32 << (i + 1)) - 1
            } else {
                1u32 | (((1u32 << (i - tokens / 2 + 1)) - 1) << (tokens / 2))
            };
        }
        let plan_ref =
            tensor_split_attn_plan_fixed_splits(layout, shape, TensorSplitQueryTile::Bq64, 40)
                .unwrap();
        let enc = device.encode().unwrap();
        encode_attention_prefill_tensor_paged_split_int8_tiled(
            &enc,
            layout,
            0,
            shape,
            TensorSplitQueryTile::Bq64,
            plan_ref,
            Some(&masks),
            &b_q,
            &b_pool,
            &b_pt,
            &b_partial,
            &b_meta,
            &b_ref,
        )
        .unwrap();
        enc.finish().unwrap();
        let tree_ref = b_ref.read_f32().unwrap();
        for tile in [TensorSplitQueryTile::Bq32, TensorSplitQueryTile::Bq48] {
            let plan = tensor_split_attn_plan_fixed_splits(layout, shape, tile, 128).unwrap();
            let enc = device.encode().unwrap();
            encode_attention_prefill_tensor_paged_split_int8_tiled(
                &enc,
                layout,
                0,
                shape,
                tile,
                plan,
                Some(&masks),
                &b_q,
                &b_pool,
                &b_pt,
                &b_partial,
                &b_meta,
                &b_out,
            )
            .unwrap();
            enc.finish().unwrap();
            let got = b_out.read_f32().unwrap();
            let max_abs = got
                .iter()
                .zip(&tree_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs <= 1e-3,
                "tiled split tree parity failed (tile={tile:?} splits=128): max_abs={max_abs:.6}"
            );
        }
        // Negative control: corrupt branch-2 mask and verify output diverges.
        let mut bad_masks = masks.clone();
        bad_masks[tokens / 2] |= 1u32 << 1;
        let plan_bad =
            tensor_split_attn_plan_fixed_splits(layout, shape, TensorSplitQueryTile::Bq48, 128)
                .unwrap();
        let enc = device.encode().unwrap();
        encode_attention_prefill_tensor_paged_split_int8_tiled(
            &enc,
            layout,
            0,
            shape,
            TensorSplitQueryTile::Bq48,
            plan_bad,
            Some(&bad_masks),
            &b_q,
            &b_pool,
            &b_pt,
            &b_partial,
            &b_meta,
            &b_out,
        )
        .unwrap();
        enc.finish().unwrap();
        let got_bad = b_out.read_f32().unwrap();
        let diff_neg = got_bad
            .iter()
            .zip(&tree_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_neg > 1e-4,
            "tiled split tree negative control did not diverge: diff={diff_neg:.6}"
        );
    }

    #[test]
    fn mxu_spread_k_and_fused_gate_up_swiglu_i8_parity_and_negative_control() {
        use crate::nn::Q4_TENSOR_KERNEL;

        let Ok(device) = Device::open(&[Q4_TENSOR_KERNEL]) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        let in_features = 512usize;
        let intermediate = 512usize;
        let out_features = intermediate * 2;
        let groups = in_features / 64;
        let words = in_features / 8;

        let mut packed = Vec::with_capacity(out_features * words * 4);
        let mut scales = Vec::with_capacity(out_features * groups * 2);
        let mut biases = Vec::with_capacity(out_features * groups * 2);
        let mut s = 0x1357_9bdfu64;
        for r in 0..out_features {
            for g in 0..groups {
                let sc = 0.012 + ((r * 7 + g * 3) % 11) as f32 * 0.0015;
                let bi = -7.5 * sc + (((r + g) % 5) as f32 - 2.0) * 0.001;
                scales.extend_from_slice(&((sc.to_bits() >> 16) as u16).to_le_bytes());
                biases.extend_from_slice(&((bi.to_bits() >> 16) as u16).to_le_bytes());
                for _ in 0..8 {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    packed.extend_from_slice(&((s >> 32) as u32).to_le_bytes());
                }
            }
        }
        let b_packed = device.buffer_from_bytes(&packed).unwrap();
        let b_scales = device.buffer_from_bytes(&scales).unwrap();
        let b_biases = device.buffer_from_bytes(&biases).unwrap();
        let w_gu = repack_q4_slices_to_mxu(
            &device,
            in_features,
            MxuGroupSize::G64,
            &[(out_features, &b_packed, &b_scales, &b_biases)],
        )
        .unwrap();

        for rows in [1usize, 8, 16, 32] {
            let x_vals: Vec<f32> = (0..(rows * in_features))
                .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.025)
                .collect();
            let b_x = device
                .buffer_from_bytes(
                    &x_vals
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let b_norm = device
                .buffer_from_bytes(
                    &vec![1.0f32; in_features]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let b_codes = device
                .buffer(crate::nn::w4a8_codes_bytes(rows, in_features))
                .unwrap();
            let b_sc = device
                .buffer(crate::nn::w4a8_scales_bytes(rows, in_features))
                .unwrap();
            let enc = device.encode().unwrap();
            encode_rmsnorm_to_i8_g64(
                &enc,
                rows,
                in_features,
                1e-6,
                &b_x,
                &b_norm,
                &b_codes,
                &b_sc,
                None,
            )
            .unwrap();
            enc.finish().unwrap();

            // 1. Spread K-walk parity vs lockstep across M16Sk4, M16Sk8, M32Sk2, M32N64.
            let b_out0 = device.buffer(rows * out_features * 4).unwrap();
            let b_out1 = device.buffer(rows * out_features * 4).unwrap();
            for sched in [
                MxuSchedule::M16Sk4,
                MxuSchedule::M16Sk8,
                MxuSchedule::M32Sk2,
                MxuSchedule::M32N64,
            ] {
                let enc = device.encode().unwrap();
                encode_q4_matmul_w4a8_mxu_opts(
                    &enc,
                    rows,
                    in_features,
                    &b_codes,
                    &b_sc,
                    &w_gu,
                    &b_out0,
                    0,
                    None,
                    MxuEpilogue::F32,
                    sched,
                    false,
                )
                .unwrap();
                encode_q4_matmul_w4a8_mxu_opts(
                    &enc,
                    rows,
                    in_features,
                    &b_codes,
                    &b_sc,
                    &w_gu,
                    &b_out1,
                    0,
                    None,
                    MxuEpilogue::F32,
                    sched,
                    true,
                )
                .unwrap();
                enc.finish().unwrap();
                let o0 = b_out0.read_f32().unwrap();
                let o1 = b_out1.read_f32().unwrap();
                let max_abs = o0
                    .iter()
                    .zip(&o1)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_abs <= 1e-4,
                    "spread_k parity failed (rows={rows} sched={sched:?}): max_abs={max_abs:.6}"
                );
            }

            // 2. 1-pass fused gate+up+SwiGLU -> i8_g64 parity vs 2-pass BF16 + swiglu_concat_bf16_to_i8_g64.
            if rows <= 16 {
                let b_gu_bf16 = device.buffer(rows * out_features * 2).unwrap();
                let b_ref_codes = device
                    .buffer(crate::nn::w4a8_codes_bytes(rows, intermediate))
                    .unwrap();
                let b_ref_sc = device
                    .buffer(crate::nn::w4a8_scales_bytes(rows, intermediate))
                    .unwrap();
                let b_got_codes = device
                    .buffer(crate::nn::w4a8_codes_bytes(rows, intermediate))
                    .unwrap();
                let b_got_sc = device
                    .buffer(crate::nn::w4a8_scales_bytes(rows, intermediate))
                    .unwrap();

                let enc = device.encode().unwrap();
                encode_q4_matmul_w4a8_mxu_opts(
                    &enc,
                    rows,
                    in_features,
                    &b_codes,
                    &b_sc,
                    &w_gu,
                    &b_gu_bf16,
                    0,
                    None,
                    MxuEpilogue::Bf16,
                    MxuSchedule::M16Sk4,
                    true,
                )
                .unwrap();
                encode_swiglu_concat_bf16_to_i8_g64(
                    &enc,
                    rows,
                    intermediate,
                    &b_gu_bf16,
                    &b_ref_codes,
                    &b_ref_sc,
                )
                .unwrap();
                encode_q4_matmul_w4a8_mxu_gate_up_swiglu_i8(
                    &enc,
                    rows,
                    intermediate,
                    in_features,
                    &b_codes,
                    &b_sc,
                    &w_gu,
                    &b_got_codes,
                    &b_got_sc,
                    true,
                )
                .unwrap();
                enc.finish().unwrap();

                let dequant_i8 = |codes_buf: &Buffer, sc_buf: &Buffer| -> Vec<f32> {
                    let sr = w4a8_storage_rows(rows);
                    let cbytes = codes_buf.read_bytes();
                    let svals = sc_buf.read_f32().unwrap();
                    let mut out = vec![0.0f32; rows * intermediate];
                    for r in 0..rows {
                        for col in 0..intermediate {
                            let g = col / 64;
                            let sc = svals[(g * sr + r) * 2];
                            out[r * intermediate + col] =
                                (cbytes[r * intermediate + col] as i8) as f32 * sc;
                        }
                    }
                    out
                };
                let ref_dq = dequant_i8(&b_ref_codes, &b_ref_sc);
                let got_dq = dequant_i8(&b_got_codes, &b_got_sc);
                let (mut err2, mut ref2) = (0.0f64, 0.0f64);
                for (a, b) in got_dq.iter().zip(&ref_dq) {
                    let d = (*a - *b) as f64;
                    err2 += d * d;
                    ref2 += (*b as f64) * (*b as f64);
                }
                let rel_rms = (err2 / ref2.max(1e-12)).sqrt();
                assert!(
                    rel_rms <= 1.5e-2,
                    "1-pass gate+up+SwiGLU i8 parity failed (rows={rows}): rel_rms={rel_rms:.6}"
                );
            }
        }
    }

    #[test]
    #[ignore = "manual Apple10 GPU microbenchmark for Split-KV INT8 attention query tiles and splits<=128"]
    fn microbench_split_int8_attention_tiles_and_splits() {
        use crate::kv_pool::{
            encode_cache_write_v_paged, encode_rope_k_paged, KvFormat, KvPoolLayout,
            DEFAULT_KV_PAGE_SIZE, PAGED_KV_KERNELS,
        };
        use crate::nn::{AttentionShape, Q4_TENSOR_KERNEL};
        use std::time::Instant;

        let mut kernels = vec![Q4_TENSOR_KERNEL];
        kernels.extend_from_slice(PAGED_KV_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        let kv_heads = 4usize;
        let qheads = 24usize;
        let head_dim = 256usize;
        let max_kv = 131_072usize + 64;
        let layout =
            KvPoolLayout::new(KvFormat::Int8, 1, DEFAULT_KV_PAGE_SIZE, kv_heads, head_dim).unwrap();
        let num_pages = max_kv.div_ceil(layout.page_size);
        let b_pool = device.buffer(num_pages * layout.slot_bytes()).unwrap();
        let page_ids: Vec<u32> = (0..num_pages as u32).collect();
        let pt_bytes: Vec<u8> = page_ids.iter().flat_map(|p| p.to_le_bytes()).collect();
        let b_pt = device.buffer_from_bytes(&pt_bytes).unwrap();
        let chunk_kv = 4096usize;
        let k_vals = vec![0.1f32; chunk_kv * kv_heads * head_dim];
        let k_bytes: Vec<u8> = k_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_k = device.buffer_from_bytes(&k_bytes).unwrap();
        let enc = device.encode().unwrap();
        let mut pos = 0usize;
        while pos < max_kv {
            let n = chunk_kv.min(max_kv - pos);
            encode_rope_k_paged(
                &enc, layout, 0, &b_k, 0, &b_pool, &b_pt, n, pos, 0, 0, 10000.0,
            )
            .unwrap();
            encode_cache_write_v_paged(&enc, layout, 0, &b_k, 0, &b_pool, &b_pt, n, pos).unwrap();
            pos += n;
        }
        enc.finish().unwrap();

        let b_q = device.buffer(32 * qheads * head_dim * 4).unwrap();
        let b_out = device.buffer(32 * qheads * head_dim * 4).unwrap();
        let b_partial = device.buffer(128 * 32 * qheads * head_dim * 4).unwrap();
        let b_meta = device.buffer(128 * 32 * qheads * 2 * 4).unwrap();

        for offset in [65_536usize, 98_304, 131_072] {
            for tokens in [8usize, 16, 32] {
                let shape = AttentionShape {
                    tokens,
                    qheads,
                    head_dim,
                    kv_heads,
                    offset,
                    capacity: max_kv,
                    scale: (head_dim as f32).sqrt().recip(),
                };
                println!("=== Attn 16L HD=256 GQA=6 KV={offset} M={tokens} ===");
                for tile in [
                    TensorSplitQueryTile::Bq64,
                    TensorSplitQueryTile::Bq48,
                    TensorSplitQueryTile::Bq32,
                ] {
                    let split_set: &[usize] = match (tile, tokens) {
                        (TensorSplitQueryTile::Bq64, 8) => &[40, 60, 80, 120, 128],
                        (TensorSplitQueryTile::Bq48, 8) => &[40, 60, 80, 120, 128],
                        (TensorSplitQueryTile::Bq32, 8) => &[30, 40, 60, 80, 120],
                        (TensorSplitQueryTile::Bq64, 16) => &[20, 30, 40, 60, 80],
                        (TensorSplitQueryTile::Bq48, 16) => &[20, 30, 40, 60, 80],
                        (TensorSplitQueryTile::Bq32, 16) => &[20, 30, 40, 60, 80],
                        _ => &[10, 14, 20, 30, 40, 60],
                    };
                    let mut line = format!("  {tile:?}:");
                    for &s_req in split_set {
                        let plan = tensor_split_attn_plan_fixed_splits(layout, shape, tile, s_req)
                            .unwrap();
                        for _ in 0..2 {
                            let enc = device.encode().unwrap();
                            encode_attention_prefill_tensor_paged_split_int8_tiled(
                                &enc, layout, 0, shape, tile, plan, None, &b_q, &b_pool, &b_pt,
                                &b_partial, &b_meta, &b_out,
                            )
                            .unwrap();
                            enc.finish().unwrap();
                        }
                        let mut runs = Vec::with_capacity(5);
                        for _ in 0..5 {
                            let t0 = Instant::now();
                            let enc = device.encode().unwrap();
                            for _ in 0..16 {
                                encode_attention_prefill_tensor_paged_split_int8_tiled(
                                    &enc, layout, 0, shape, tile, plan, None, &b_q, &b_pool, &b_pt,
                                    &b_partial, &b_meta, &b_out,
                                )
                                .unwrap();
                            }
                            enc.finish().unwrap();
                            runs.push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                        runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let tgs = kv_heads * plan.q_blocks * plan.splits;
                        line.push_str(&format!(" s={}({}tg):{:.2}ms", plan.splits, tgs, runs[2]));
                    }
                    println!("{line}");
                }
            }
        }
    }

    #[test]
    #[ignore = "manual Apple10 GPU microbenchmark for small-M verify linear M=2..32"]
    fn microbench_verify_linear_small_m_ab() {
        use crate::nn::{
            encode_f32_to_f16, encode_q4_matmul_skinny_f16, encode_q4_matmul_skinny_f16_fused2,
            encode_q4_matmul_tensor_f16, encode_rmsnorm_to_f16_rowsums, TensorMatmulShape,
            Q4_F16_FUSED_KERNELS, Q4_SKINNY_KERNELS, Q4_TENSOR_KERNEL,
        };
        use std::time::Instant;

        let mut kernels = vec![Q4_TENSOR_KERNEL, "f32_to_f16", "rmsnorm_to_f16_rowsums"];
        kernels.extend_from_slice(Q4_SKINNY_KERNELS);
        kernels.extend_from_slice(Q4_F16_FUSED_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        let make_q4 = |out_f: usize, in_f: usize| -> (Buffer, Buffer, Buffer, MxuQ4Weight) {
            let p = device.buffer(out_f * (in_f / 8) * 4).unwrap();
            let sc = device.buffer(out_f * (in_f / 64) * 2).unwrap();
            let bi = device.buffer(out_f * (in_f / 64) * 2).unwrap();
            let mxu =
                repack_q4_slices_to_mxu(&device, in_f, MxuGroupSize::G64, &[(out_f, &p, &sc, &bi)])
                    .unwrap();
            (p, sc, bi, mxu)
        };

        // 1. All 4 dense 27B shapes at M = 8, 16, 32: skinny_f16 vs BF16 tensor vs MXU W4A8 (lockstep & spread_k).
        for (label, in_f, out_f) in [
            ("5120->17408", 5120usize, 17408usize),
            ("17408->5120", 17408usize, 5120usize),
            ("5120->6144", 5120usize, 6144usize),
            ("5120->12288", 5120usize, 12288usize),
        ] {
            let (p, sc, bi, mxu) = make_q4(out_f, in_f);
            let b_x = device.buffer(32 * in_f * 4).unwrap();
            let b_norm = device.buffer(in_f * 4).unwrap();
            let b_f16 = device
                .buffer(crate::nn::q4_tensor_padded_rows(32) * in_f * 2)
                .unwrap();
            let b_rs = device
                .buffer(crate::nn::skinny_row_sums_bytes(in_f))
                .unwrap();
            let b_codes = device
                .buffer(crate::nn::w4a8_codes_bytes(32, in_f))
                .unwrap();
            let b_xsc = device
                .buffer(crate::nn::w4a8_scales_bytes(32, in_f))
                .unwrap();
            let b_out = device.buffer(32 * out_f * 4).unwrap();

            for rows in [2usize, 4, 6, 8, 16, 32] {
                let enc = device.encode().unwrap();
                encode_f32_to_f16(&enc, &b_x, &b_f16, rows, in_f).unwrap();
                if rows <= 8 {
                    encode_rmsnorm_to_f16_rowsums(
                        &enc, &b_x, &b_norm, &b_f16, &b_rs, in_f, rows, 1e-6,
                    )
                    .unwrap();
                }
                encode_rmsnorm_to_i8_g64(
                    &enc, rows, in_f, 1e-6, &b_x, &b_norm, &b_codes, &b_xsc, None,
                )
                .unwrap();
                enc.finish().unwrap();

                let time_us = |f: &dyn Fn(&Encoder<'_>)| -> f64 {
                    for _ in 0..3 {
                        let enc = device.encode().unwrap();
                        f(&enc);
                        enc.finish().unwrap();
                    }
                    let mut runs = Vec::with_capacity(5);
                    for _ in 0..5 {
                        let t0 = Instant::now();
                        let enc = device.encode().unwrap();
                        for _ in 0..16 {
                            f(&enc);
                        }
                        enc.finish().unwrap();
                        runs.push(t0.elapsed().as_secs_f64() * 1e6 / 16.0);
                    }
                    runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    runs[2]
                };

                let skinny_us = if rows <= 8 {
                    time_us(&|enc| {
                        encode_q4_matmul_skinny_f16(
                            enc, rows, out_f, in_f, &b_f16, &b_rs, &p, &sc, &bi, &b_out,
                        )
                        .unwrap();
                    })
                } else {
                    0.0
                };
                let f16_m32_us = time_us(&|enc| {
                    encode_q4_matmul_tensor_f16(
                        enc,
                        TensorMatmulShape::new(rows, out_f, in_f).unwrap(),
                        &b_f16,
                        &p,
                        &sc,
                        &bi,
                        &b_out,
                    )
                    .unwrap();
                });
                let mxu_lock_us = time_us(&|enc| {
                    encode_q4_matmul_w4a8_mxu_opts(
                        enc,
                        rows,
                        in_f,
                        &b_codes,
                        &b_xsc,
                        &mxu,
                        &b_out,
                        0,
                        None,
                        MxuEpilogue::Bf16,
                        MxuSchedule::Auto,
                        false,
                    )
                    .unwrap();
                });
                let mxu_spr_us = time_us(&|enc| {
                    encode_q4_matmul_w4a8_mxu_opts(
                        enc,
                        rows,
                        in_f,
                        &b_codes,
                        &b_xsc,
                        &mxu,
                        &b_out,
                        0,
                        None,
                        MxuEpilogue::Bf16,
                        MxuSchedule::Auto,
                        true,
                    )
                    .unwrap();
                });
                println!(
                    "shape={label:12} M={rows:2}: skinny={skinny_us:6.1}us f16_m32={f16_m32_us:6.1}us mxu_lock={mxu_lock_us:6.1}us mxu_spread={mxu_spr_us:6.1}us"
                );
            }
        }

        // 2. Cold-DRAM Gate+Up+SwiGLU (3 sets x 100 MiB = 300 MiB >> SLC) at M = 8, 16, 32.
        let in_f = 5120usize;
        let inter = 17408usize;
        let sets = 3usize;
        let mut g_sets = Vec::with_capacity(sets);
        let mut u_sets = Vec::with_capacity(sets);
        let mut gu_sets = Vec::with_capacity(sets);
        for _ in 0..sets {
            let (gp, gs, gb, _) = make_q4(inter, in_f);
            let (up, us, ub, _) = make_q4(inter, in_f);
            let gu = repack_q4_slices_to_mxu(
                &device,
                in_f,
                MxuGroupSize::G64,
                &[(inter, &gp, &gs, &gb), (inter, &up, &us, &ub)],
            )
            .unwrap();
            g_sets.push((gp, gs, gb));
            u_sets.push((up, us, ub));
            gu_sets.push(gu);
        }
        let b_f16 = device
            .buffer(crate::nn::q4_tensor_padded_rows(32) * in_f * 2)
            .unwrap();
        let b_rs = device
            .buffer(crate::nn::skinny_row_sums_bytes(in_f))
            .unwrap();
        let b_codes = device
            .buffer(crate::nn::w4a8_codes_bytes(32, in_f))
            .unwrap();
        let b_xsc = device
            .buffer(crate::nn::w4a8_scales_bytes(32, in_f))
            .unwrap();
        let b_gu_out = device.buffer(32 * inter * 2 * 4).unwrap();
        let b_up_out = device.buffer(32 * inter * 4).unwrap();
        let b_out_codes = device
            .buffer(crate::nn::w4a8_codes_bytes(32, inter))
            .unwrap();
        let b_out_sc = device
            .buffer(crate::nn::w4a8_scales_bytes(32, inter))
            .unwrap();

        println!("=== Cold-DRAM Gate+Up+SwiGLU (3x100MiB >> SLC, 5120->17408x2) ===");
        for rows in [2usize, 4, 6, 8, 16, 32] {
            let bench_cold = |f: &dyn Fn(&Encoder<'_>, usize)| -> f64 {
                for _ in 0..2 {
                    let enc = device.encode().unwrap();
                    for s in 0..sets {
                        f(&enc, s);
                    }
                    enc.finish().unwrap();
                }
                let mut runs = Vec::with_capacity(5);
                for _ in 0..5 {
                    let t0 = Instant::now();
                    let enc = device.encode().unwrap();
                    for rep in 0..(sets * 4) {
                        f(&enc, rep % sets);
                    }
                    enc.finish().unwrap();
                    runs.push(t0.elapsed().as_secs_f64() * 1e6 / ((sets * 4) as f64));
                }
                runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                runs[2]
            };

            let skinny2_us = if rows <= 8 {
                bench_cold(&|enc, s| {
                    let (gp, gs, gb) = &g_sets[s];
                    let (up, us, ub) = &u_sets[s];
                    encode_q4_matmul_skinny_f16_fused2(
                        enc, rows, inter, inter, in_f, &b_f16, &b_rs, gp, gs, gb, &b_gu_out, up,
                        us, ub, &b_up_out,
                    )
                    .unwrap();
                })
            } else {
                0.0
            };
            let twopass_lock_us = bench_cold(&|enc, s| {
                encode_q4_matmul_w4a8_mxu_opts(
                    enc,
                    rows,
                    in_f,
                    &b_codes,
                    &b_xsc,
                    &gu_sets[s],
                    &b_gu_out,
                    0,
                    None,
                    MxuEpilogue::Bf16,
                    MxuSchedule::Auto,
                    false,
                )
                .unwrap();
                encode_swiglu_concat_bf16_to_i8_g64(
                    enc,
                    rows,
                    inter,
                    &b_gu_out,
                    &b_out_codes,
                    &b_out_sc,
                )
                .unwrap();
            });
            let twopass_spr_us = bench_cold(&|enc, s| {
                encode_q4_matmul_w4a8_mxu_opts(
                    enc,
                    rows,
                    in_f,
                    &b_codes,
                    &b_xsc,
                    &gu_sets[s],
                    &b_gu_out,
                    0,
                    None,
                    MxuEpilogue::Bf16,
                    MxuSchedule::Auto,
                    true,
                )
                .unwrap();
                encode_swiglu_concat_bf16_to_i8_g64(
                    enc,
                    rows,
                    inter,
                    &b_gu_out,
                    &b_out_codes,
                    &b_out_sc,
                )
                .unwrap();
            });
            let onepass_lock_us = if rows <= 16 {
                bench_cold(&|enc, s| {
                    encode_q4_matmul_w4a8_mxu_gate_up_swiglu_i8(
                        enc,
                        rows,
                        inter,
                        in_f,
                        &b_codes,
                        &b_xsc,
                        &gu_sets[s],
                        &b_out_codes,
                        &b_out_sc,
                        false,
                    )
                    .unwrap();
                })
            } else {
                0.0
            };
            let onepass_spr_us = if rows <= 16 {
                bench_cold(&|enc, s| {
                    encode_q4_matmul_w4a8_mxu_gate_up_swiglu_i8(
                        enc,
                        rows,
                        inter,
                        in_f,
                        &b_codes,
                        &b_xsc,
                        &gu_sets[s],
                        &b_out_codes,
                        &b_out_sc,
                        true,
                    )
                    .unwrap();
                })
            } else {
                0.0
            };
            println!(
                "M={rows:2}: skinny_fused2={skinny2_us:6.1}us 2pass_lock={twopass_lock_us:6.1}us 2pass_spread={twopass_spr_us:6.1}us 1pass_lock={onepass_lock_us:6.1}us 1pass_spread={onepass_spr_us:6.1}us"
            );
        }
    }

    #[test]
    fn gpu_pack_gpu_tree_verify_inputs_matches_cpu_tree_with_tail_padding() {
        let Ok(device) = Device::open(QUANT_TENSOR_KERNELS) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        // Reference CPU conv_indices matching `dflash2::selector::DraftTree::conv_indices`.
        fn cpu_conv_indices(parent: &[i32], conv_k: usize) -> Vec<i32> {
            let state_rows = conv_k - 1;
            let mut out = Vec::with_capacity(parent.len() * conv_k);
            for r in 0..parent.len() {
                let mut path = Vec::new();
                let mut cur = r as i32;
                while cur >= 0 {
                    path.push(cur as usize);
                    cur = parent[cur as usize];
                }
                path.reverse();
                let mut seq: Vec<i32> = (0..state_rows as i32).collect();
                for node in path {
                    seq.push((state_rows + node) as i32);
                }
                out.extend_from_slice(&seq[seq.len() - conv_k..]);
            }
            out
        }

        // Test 3 lanes covering:
        // - Lane 0: actual_w=10 < fixed_w=16 (branching tree + 6 padded tail slots)
        // - Lane 1: actual_w=1 < fixed_w=8  (root-only anchor + 7 padded tail slots)
        // - Lane 2: actual_w=16 == fixed_w=16 (full 16-node branching tree, zero padding)
        let lanes = 3usize;
        let conv_k = 4usize;
        let conv_stride_elems = 16 * conv_k;
        let batch_stride_words = crate::kv_pool::PagedBatchLaneDesc::WORDS;

        let fixed_widths = [16usize, 8, 16];
        let row_offsets = [0usize, 16, 24];
        let total_rows: usize = fixed_widths.iter().sum();

        let lane_specs: [(usize, Vec<u32>, Vec<i32>); 3] = [
            (
                10,
                vec![101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
                vec![-1, 0, 1, 2, 3, 1, 5, 2, 0, 8],
            ),
            (1, vec![201], vec![-1]),
            (
                16,
                (300u32..316u32).collect(),
                vec![-1, 0, 1, 2, 3, 4, 5, 1, 7, 2, 9, 0, 11, 12, 3, 14],
            ),
        ];

        let mut v_tokens = vec![999u32; lanes * 16];
        let mut v_parent = vec![-7i32; lanes * 16];
        let mut v_depths = vec![99u32; lanes * 16];
        let mut v_masks = vec![0u32; lanes * 16];
        let mut v_width = vec![0u32; lanes];

        let mut exp_packed_tokens = vec![0u32; total_rows];
        let mut exp_parent = vec![0i32; lanes * 16];
        let mut exp_depths = vec![0u32; lanes * 16];
        let mut exp_masks = vec![0u32; lanes * 16];
        let mut exp_conv = vec![0i32; lanes * conv_stride_elems];

        for l in 0..lanes {
            let (actual_w, ref toks, ref par) = lane_specs[l];
            let fixed_w = fixed_widths[l];
            let row_off = row_offsets[l];
            v_width[l] = actual_w as u32;
            let mut dep = vec![0u32; actual_w];
            let mut msk = vec![0u32; actual_w];
            msk[0] = 1;
            for r in 1..actual_w {
                let p = par[r] as usize;
                dep[r] = dep[p] + 1;
                msk[r] = msk[p] | (1u32 << r);
            }
            for r in 0..actual_w {
                v_tokens[l * 16 + r] = toks[r];
                v_parent[l * 16 + r] = par[r];
                v_depths[l * 16 + r] = dep[r];
                v_masks[l * 16 + r] = msk[r];
            }

            // Expected packed outputs (including padded tail slots r >= actual_w).
            let mut full_par = vec![0i32; fixed_w];
            for r in 0..16 {
                let active = r < actual_w;
                let p = if r == 0 {
                    -1
                } else if active {
                    par[r]
                } else {
                    0
                };
                let d = if r == 0 {
                    0
                } else if active {
                    dep[r]
                } else {
                    1
                };
                let m = if r == 0 {
                    1
                } else if active {
                    msk[r]
                } else {
                    1u32 | (1u32 << r)
                };
                exp_parent[l * 16 + r] = p;
                exp_depths[l * 16 + r] = d;
                exp_masks[l * 16 + r] = m;
                if r < fixed_w {
                    exp_packed_tokens[row_off + r] = if active { toks[r] } else { toks[0] };
                    full_par[r] = p;
                }
            }
            let lane_conv = cpu_conv_indices(&full_par, conv_k);
            exp_conv[l * conv_stride_elems..l * conv_stride_elems + fixed_w * conv_k]
                .copy_from_slice(&lane_conv);
        }

        let to_u32_bytes =
            |xs: &[u32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let to_i32_bytes =
            |xs: &[i32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };

        let mut desc_words = Vec::with_capacity(lanes * batch_stride_words);
        for l in 0..lanes {
            crate::kv_pool::PagedBatchLaneDesc {
                row_offset: row_offsets[l] as u32,
                rows: fixed_widths[l] as u32,
                token_base: (100 + l * 50) as u32,
                rotary_angle: (100 + l * 50) as u32,
                splits: 1,
                chunk: 64,
                partial_offset: 0,
                meta_offset: 0,
                depths: [0xDEAD; crate::kv_pool::MULTIROW_MAX_Q_LEN],
                ancestor_masks: [0xBEEF; crate::kv_pool::MULTIROW_MAX_Q_LEN],
            }
            .push_words(&mut desc_words);
        }

        let b_vtok = device.buffer_from_bytes(&to_u32_bytes(&v_tokens)).unwrap();
        let b_vpar = device.buffer_from_bytes(&to_i32_bytes(&v_parent)).unwrap();
        let b_vdep = device.buffer_from_bytes(&to_u32_bytes(&v_depths)).unwrap();
        let b_vmsk = device.buffer_from_bytes(&to_u32_bytes(&v_masks)).unwrap();
        let b_vwid = device.buffer_from_bytes(&to_u32_bytes(&v_width)).unwrap();
        let b_ptok = device.buffer(total_rows * 4).unwrap();
        let b_pout = device.buffer(lanes * 16 * 4).unwrap();
        let b_cout = device.buffer(lanes * conv_stride_elems * 4).unwrap();
        let b_lanes = device
            .buffer_from_bytes(&to_u32_bytes(&desc_words))
            .unwrap();

        let encoder = device.encode().unwrap();
        encode_pack_gpu_tree_verify_inputs(
            &encoder,
            lanes,
            total_rows,
            conv_k,
            conv_stride_elems,
            batch_stride_words,
            PackGpuTreeVerifyBuffers {
                verify_tokens: &b_vtok,
                verify_parent: &b_vpar,
                verify_depths: &b_vdep,
                verify_anc_masks: &b_vmsk,
                verify_width: &b_vwid,
                packed_tokens: &b_ptok,
                parent_out: &b_pout,
                conv_idx_out: &b_cout,
                batch_lanes_out: &b_lanes,
            },
        )
        .unwrap();
        encoder.finish().unwrap();

        let got_ptok = b_ptok.read_u32().unwrap();
        assert_eq!(got_ptok, exp_packed_tokens, "packed_tokens mismatch");

        let got_pout_u32 = b_pout.read_u32().unwrap();
        let got_pout: Vec<i32> = got_pout_u32.into_iter().map(|v| v as i32).collect();
        assert_eq!(got_pout, exp_parent, "parent_out mismatch");

        let got_cout_u32 = b_cout.read_u32().unwrap();
        let got_cout: Vec<i32> = got_cout_u32.into_iter().map(|v| v as i32).collect();
        for (l, &fixed_w) in fixed_widths.iter().enumerate() {
            let start = l * conv_stride_elems;
            let len = fixed_w * conv_k;
            assert_eq!(
                &got_cout[start..start + len],
                &exp_conv[start..start + len],
                "conv_idx_out mismatch on lane {l}"
            );
        }

        let got_lanes = b_lanes.read_u32().unwrap();
        for l in 0..lanes {
            let base = l * batch_stride_words;
            // Header words 0..8 must be untouched.
            assert_eq!(
                &got_lanes[base..base + 8],
                &desc_words[base..base + 8],
                "lane {l} header words corrupted"
            );
            assert_eq!(
                &got_lanes[base + 8..base + 24],
                &exp_depths[l * 16..(l + 1) * 16],
                "lane {l} depths mismatch"
            );
            assert_eq!(
                &got_lanes[base + 24..base + 40],
                &exp_masks[l * 16..(l + 1) * 16],
                "lane {l} ancestor_masks mismatch"
            );
        }

        // Negative control: rejecting lanes == 0 and undersized output buffers.
        let bad_enc = device.encode().unwrap();
        assert!(encode_pack_gpu_tree_verify_inputs(
            &bad_enc,
            0,
            total_rows,
            conv_k,
            conv_stride_elems,
            batch_stride_words,
            PackGpuTreeVerifyBuffers {
                verify_tokens: &b_vtok,
                verify_parent: &b_vpar,
                verify_depths: &b_vdep,
                verify_anc_masks: &b_vmsk,
                verify_width: &b_vwid,
                packed_tokens: &b_ptok,
                parent_out: &b_pout,
                conv_idx_out: &b_cout,
                batch_lanes_out: &b_lanes,
            },
        )
        .is_err());
        bad_enc.finish().unwrap();
    }

    #[test]
    fn q4_matmul_w4a16_mxu_matches_f32_reference_and_swiglu_across_m16_m32() {
        let Ok(device) = Device::open(&[crate::nn::Q4_TENSOR_KERNEL]) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }
        let half_to_f32 = |bits: u16| -> f32 {
            let sign = ((bits >> 15) as u32) << 31;
            let exp = ((bits >> 10) & 0x1f) as i32;
            let mant = (bits & 0x03ff) as u32;
            if exp == 0 {
                if mant == 0 {
                    f32::from_bits(sign)
                } else {
                    let mut m = mant;
                    let mut e = -14i32;
                    while (m & 0x0400) == 0 {
                        m <<= 1;
                        e -= 1;
                    }
                    m &= 0x03ff;
                    f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
                }
            } else if exp == 31 {
                f32::from_bits(sign | (0xffu32 << 23) | (mant << 13))
            } else {
                f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
            }
        };
        let in_features = 512usize;
        let out_features = 512usize;
        let k_groups = in_features / Q4_GROUP;
        let words_per_row = in_features / 8;

        // Deterministic Q4G64 affine weights (scales, biases, nibbles).
        let mut seed = 0x51a7_9e37_u64;
        let mut next_u32 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let mut packed_g = vec![0u32; out_features * words_per_row];
        let mut scales_g = vec![0u16; out_features * k_groups];
        let mut biases_g = vec![0u16; out_features * k_groups];
        let mut packed_u = vec![0u32; out_features * words_per_row];
        let mut scales_u = vec![0u16; out_features * k_groups];
        let mut biases_u = vec![0u16; out_features * k_groups];
        for v in packed_g.iter_mut().chain(packed_u.iter_mut()) {
            *v = next_u32();
        }
        for s in scales_g.iter_mut().chain(scales_u.iter_mut()) {
            let f = 0.01 + ((next_u32() % 40) as f32) * 0.002;
            *s = (f.to_bits() >> 16) as u16;
        }
        for b in biases_g.iter_mut().chain(biases_u.iter_mut()) {
            let f = -0.3 + ((next_u32() % 60) as f32) * 0.01;
            *b = (f.to_bits() >> 16) as u16;
        }

        let dequant = |p: &[u32], s: &[u16], b: &[u16]| -> Vec<f32> {
            let mut w = vec![0.0f32; out_features * in_features];
            for o in 0..out_features {
                for g in 0..k_groups {
                    let sc = f32::from_bits((s[o * k_groups + g] as u32) << 16);
                    let bi = f32::from_bits((b[o * k_groups + g] as u32) << 16);
                    for w_i in 0..8 {
                        let word = p[o * words_per_row + g * 8 + w_i];
                        for nib in 0..8 {
                            let q = ((word >> (nib * 4)) & 0xf) as f32;
                            w[o * in_features + g * 64 + w_i * 8 + nib] = q * sc + bi;
                        }
                    }
                }
            }
            w
        };
        let w_g = dequant(&packed_g, &scales_g, &biases_g);
        let w_u = dequant(&packed_u, &scales_u, &biases_u);

        let bg_p = device.buffer_from_bytes(&u32_bytes(&packed_g)).unwrap();
        let bg_s = device.buffer_from_bytes(&u16_bytes(&scales_g)).unwrap();
        let bg_b = device.buffer_from_bytes(&u16_bytes(&biases_g)).unwrap();
        let bu_p = device.buffer_from_bytes(&u32_bytes(&packed_u)).unwrap();
        let bu_s = device.buffer_from_bytes(&u16_bytes(&scales_u)).unwrap();
        let bu_b = device.buffer_from_bytes(&u16_bytes(&biases_u)).unwrap();

        let mxu_g = repack_q4_slices_to_mxu(
            &device,
            in_features,
            MxuGroupSize::G64,
            &[(out_features, &bg_p, &bg_s, &bg_b)],
        )
        .unwrap();
        let mxu_gu = repack_q4_slices_to_mxu(
            &device,
            in_features,
            MxuGroupSize::G64,
            &[
                (out_features, &bg_p, &bg_s, &bg_b),
                (out_features, &bu_p, &bu_s, &bu_b),
            ],
        )
        .unwrap();

        for &rows in &[1usize, 4, 8, 16, 24, 32, 48, 128, 133, 256] {
            let mut x = vec![0.0f32; rows * in_features];
            for v in &mut x {
                *v = ((next_u32() % 2000) as f32 - 1000.0) * 0.003;
            }
            let bx = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
            let b_half = device.buffer(rows * in_features * 2).unwrap();
            let b_scales = device.buffer(w4a8_scales_bytes(rows, in_features)).unwrap();
            let b_out = device.buffer(rows * out_features * 4).unwrap();
            let b_out_bf16 = device.buffer(rows * out_features * 2).unwrap();
            let init_res: Vec<f32> = (0..rows * out_features)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                .collect();
            let b_res = device.buffer_from_bytes(&f32_bytes(&init_res)).unwrap();

            let enc = device.encode().unwrap();
            encode_f32_to_f16_g64(&enc, rows, in_features, &bx, &b_half, &b_scales).unwrap();
            encode_q4_matmul_w4a16_mxu(
                &enc,
                rows,
                in_features,
                &b_half,
                &b_scales,
                &mxu_g,
                &b_out,
                0,
                None,
                MxuEpilogue::F32,
            )
            .unwrap();
            encode_q4_matmul_w4a16_mxu(
                &enc,
                rows,
                in_features,
                &b_half,
                &b_scales,
                &mxu_g,
                &b_out_bf16,
                0,
                None,
                MxuEpilogue::Bf16,
            )
            .unwrap();
            encode_q4_matmul_w4a16_mxu(
                &enc,
                rows,
                in_features,
                &b_half,
                &b_scales,
                &mxu_g,
                &b_res,
                0,
                None,
                MxuEpilogue::AddF32,
            )
            .unwrap();
            enc.finish().unwrap();

            let got = b_out.read_f32().unwrap();
            let got_bf16_bytes = b_out_bf16.read_bytes();
            let got_bf16: Vec<u16> = got_bf16_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            let got_res = b_res.read_f32().unwrap();
            let mut max_err = 0.0f32;
            let mut max_bf16_err = 0.0f32;
            let mut max_res_err = 0.0f32;
            for r in 0..rows {
                for o in 0..out_features {
                    let mut ref_v = 0.0f32;
                    for k in 0..in_features {
                        ref_v += x[r * in_features + k] * w_g[o * in_features + k];
                    }
                    let idx = r * out_features + o;
                    let f32_tol = 3.0e-2 + 2.0e-3 * ref_v.abs();
                    assert!(
                        (got[idx] - ref_v).abs() < f32_tol,
                        "w4a16_mxu F32 parity failed at rows={rows} r={r} o={o}: got={} ref={ref_v} diff={} tol={f32_tol}",
                        got[idx],
                        (got[idx] - ref_v).abs()
                    );
                    max_err = max_err.max((got[idx] - ref_v).abs());
                    let bf = f32::from_bits((got_bf16[idx] as u32) << 16);
                    let bf_tol = 5.0e-2 + 8.0e-3 * ref_v.abs();
                    assert!(
                        (bf - ref_v).abs() < bf_tol,
                        "w4a16_mxu Bf16 parity failed at rows={rows} r={r} o={o}: got={bf} ref={ref_v} diff={} tol={bf_tol}",
                        (bf - ref_v).abs()
                    );
                    max_bf16_err = max_bf16_err.max((bf - ref_v).abs());
                    let add_ref = init_res[idx] + ref_v;
                    let add_tol = 3.0e-2 + 2.0e-3 * add_ref.abs();
                    assert!(
                        (got_res[idx] - add_ref).abs() < add_tol,
                        "w4a16_mxu AddF32 parity failed at rows={rows} r={r} o={o}: got={} ref={add_ref} diff={} tol={add_tol}",
                        got_res[idx],
                        (got_res[idx] - add_ref).abs()
                    );
                    max_res_err = max_res_err.max((got_res[idx] - add_ref).abs());
                }
            }
            let _ = (max_err, max_bf16_err, max_res_err);

            if rows <= 16 {
                let b_gu_half = device.buffer(rows * out_features * 2).unwrap();
                let b_gu_scales = device
                    .buffer(w4a8_scales_bytes(rows, out_features))
                    .unwrap();
                let enc2 = device.encode().unwrap();
                encode_q4_matmul_w4a16_mxu_gate_up_swiglu_f16(
                    &enc2,
                    rows,
                    out_features,
                    in_features,
                    &b_half,
                    &b_scales,
                    &mxu_gu,
                    &b_gu_half,
                    &b_gu_scales,
                    true,
                )
                .unwrap();
                enc2.finish().unwrap();

                let got_h_bytes = b_gu_half.read_bytes();
                let got_h: Vec<u16> = got_h_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| u16::from_le_bytes(c))
                    .collect();
                let mut max_sw_err = 0.0f32;
                for r in 0..rows {
                    for o in 0..out_features {
                        let mut rg = 0.0f32;
                        let mut ru = 0.0f32;
                        for k in 0..in_features {
                            let xv = x[r * in_features + k];
                            rg += xv * w_g[o * in_features + k];
                            ru += xv * w_u[o * in_features + k];
                        }
                        let ref_sw = (rg / (1.0 + (-rg).exp())) * ru;
                        // `mxu_store_f16_g64_sub16` writes each 16-element tile as
                        // `[even0..7, odd0..7]` so `W4A16` matmul reads one contiguous `half4`.
                        let tile = o / 16;
                        let rem = o % 16;
                        let phys_o = tile * 16 + (rem % 2) * 8 + (rem / 2);
                        let got_sw = half_to_f32(got_h[r * out_features + phys_o]);
                        let sw_tol = 3.0e-2 + 1.0e-2 * (rg.abs() + ru.abs() + ref_sw.abs());
                        assert!(
                            (got_sw - ref_sw).abs() < sw_tol,
                            "w4a16_mxu gate_up_swiglu_f16 parity failed at rows={rows} r={r} o={o}: got={got_sw} ref={ref_sw} rg={rg} ru={ru} diff={} tol={sw_tol}",
                            (got_sw - ref_sw).abs()
                        );
                        max_sw_err = max_sw_err.max((got_sw - ref_sw).abs());
                    }
                }
                let _ = max_sw_err;
            }
        }
    }

    #[test]
    #[ignore = "manual Apple10 GPU microbenchmark for 16L long-KV INT8 split-tree attention and 48L GDN tree verify"]
    fn microbench_long_kv_split_tree_and_gdn_w16() {
        use crate::kv_pool::{
            encode_cache_write_v_paged, encode_rope_k_paged, KvFormat, KvPoolLayout,
            DEFAULT_KV_PAGE_SIZE, PAGED_KV_KERNELS,
        };
        use crate::nn::{
            encode_gdn_step_tree_deferred, AttentionShape, GdnTreeDeferredShape, GDN_TREE_KERNELS,
            Q4_TENSOR_KERNEL,
        };

        let mut kernels = vec![Q4_TENSOR_KERNEL];
        kernels.extend_from_slice(PAGED_KV_KERNELS);
        kernels.extend_from_slice(GDN_TREE_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        let num_attn_layers = 16usize;
        let num_kv_heads = 4usize;
        let num_q_heads = 24usize;
        let head_dim = 256usize;
        let max_kv = 98_304usize + 32;
        let layout = KvPoolLayout::new(
            KvFormat::Int8,
            num_attn_layers,
            DEFAULT_KV_PAGE_SIZE,
            num_kv_heads,
            head_dim,
        )
        .unwrap();
        let num_pages = max_kv.div_ceil(layout.page_size);
        let pool_bytes = num_pages * layout.slot_bytes();
        let b_pool = device.buffer(pool_bytes).unwrap();
        let page_ids: Vec<u32> = (0..num_pages as u32).collect();
        let pt_bytes: Vec<u8> = page_ids.iter().flat_map(|p| p.to_le_bytes()).collect();
        let b_pt = device.buffer_from_bytes(&pt_bytes).unwrap();

        // Populate all 16 layers with valid INT8 K/V scales on GPU.
        let chunk_kv = 8192usize;
        let k_vals = vec![0.05f32; chunk_kv * num_kv_heads * head_dim];
        let k_bytes: Vec<u8> = k_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_k = device.buffer_from_bytes(&k_bytes).unwrap();
        for layer in 0..num_attn_layers {
            let enc = device.encode().unwrap();
            let mut pos = 0usize;
            while pos < max_kv {
                let n = chunk_kv.min(max_kv - pos);
                encode_rope_k_paged(
                    &enc, layout, layer, &b_k, 0, &b_pool, &b_pt, n, pos, 0, 0, 10000.0,
                )
                .unwrap();
                encode_cache_write_v_paged(&enc, layout, layer, &b_k, 0, &b_pool, &b_pt, n, pos)
                    .unwrap();
                pos += n;
            }
            enc.finish().unwrap();
        }

        let q_vals = vec![0.05f32; 32 * num_q_heads * head_dim];
        let q_bytes: Vec<u8> = q_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_q = device.buffer_from_bytes(&q_bytes).unwrap();
        let b_out = device.buffer(32 * num_q_heads * head_dim * 4).unwrap();
        let b_partial = device
            .buffer(128 * 32 * num_q_heads * head_dim * 4)
            .unwrap();
        let b_meta = device.buffer(128 * 32 * num_q_heads * 2 * 4).unwrap();

        let full_tree_masks: [u32; 16] = [
            0b0000_0000_0000_0001,
            0b0000_0000_0000_0011,
            0b0000_0000_0000_0101,
            0b0000_0000_0000_1001,
            0b0000_0000_0001_0001,
            0b0000_0000_0010_0011,
            0b0000_0000_0100_0011,
            0b0000_0000_1000_0101,
            0b0000_0001_0000_1001,
            0b0000_0010_0010_0011,
            0b0000_0100_0010_0011,
            0b0000_1000_0100_0011,
            0b0001_0000_1000_0101,
            0b0010_0010_0010_0011,
            0b0100_0100_0010_0011,
            0b1000_1000_0100_0011,
        ];

        // DVFS warmup (>20 ms continuous GPU work).
        for _ in 0..4 {
            let enc = device.encode().unwrap();
            let warm_shape = AttentionShape {
                tokens: 16,
                qheads: num_q_heads,
                head_dim,
                kv_heads: num_kv_heads,
                offset: 65_536,
                capacity: max_kv,
                scale: (head_dim as f32).sqrt().recip(),
            };
            for layer in 0..num_attn_layers {
                encode_attention_prefill_tensor_paged_split_tree(
                    &enc,
                    layout,
                    layer,
                    warm_shape,
                    &full_tree_masks[..16],
                    &b_q,
                    &b_pool,
                    &b_pt,
                    &b_partial,
                    &b_meta,
                    &b_out,
                )
                .unwrap();
            }
            enc.finish().unwrap();
        }

        println!(
            "=== 16L Split-Tree INT8 Attention (Hq={num_q_heads}, Hkv={num_kv_heads}, HD={head_dim}, page={}) ===",
            layout.page_size
        );
        for kv_len in [8_192usize, 65_536, 98_304] {
            for rows in [4usize, 8, 10, 16, 32] {
                let offset = kv_len - rows;
                let shape = AttentionShape {
                    tokens: rows,
                    qheads: num_q_heads,
                    head_dim,
                    kv_heads: num_kv_heads,
                    offset,
                    capacity: max_kv,
                    scale: (head_dim as f32).sqrt().recip(),
                };
                let default_plan = tensor_split_attn_plan(layout, shape).unwrap();

                let mut total_samples_ms = Vec::with_capacity(7);
                for _ in 0..7 {
                    let enc = device.encode().unwrap();
                    for layer in 0..num_attn_layers {
                        if rows <= 16 {
                            encode_attention_prefill_tensor_paged_split_tree(
                                &enc,
                                layout,
                                layer,
                                shape,
                                &full_tree_masks[..rows],
                                &b_q,
                                &b_pool,
                                &b_pt,
                                &b_partial,
                                &b_meta,
                                &b_out,
                            )
                            .unwrap();
                        } else {
                            encode_attention_prefill_tensor_paged_split(
                                &enc, layout, layer, shape, &b_q, &b_pool, &b_pt, &b_partial,
                                &b_meta, &b_out,
                            )
                            .unwrap();
                        }
                    }
                    let t = enc.finish_timed().unwrap();
                    total_samples_ms.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
                }
                total_samples_ms.sort_by(|a, b| a.total_cmp(b));
                let med_total_ms = total_samples_ms[3];

                let mut combine_samples_ms = Vec::with_capacity(7);
                for _ in 0..7 {
                    let enc = device.encode().unwrap();
                    for layer in 0..num_attn_layers {
                        encode_attention_tensor_split_combine_at(
                            &enc,
                            layout,
                            layer,
                            shape,
                            default_plan,
                            &b_partial,
                            0,
                            &b_meta,
                            0,
                            &b_out,
                            0,
                        )
                        .unwrap();
                    }
                    let t = enc.finish_timed().unwrap();
                    combine_samples_ms.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
                }
                combine_samples_ms.sort_by(|a, b| a.total_cmp(b));
                let med_combine_ms = combine_samples_ms[3];

                let kv_bytes_16l = num_attn_layers * kv_len * num_kv_heads * (2 * head_dim + 2 * 4);
                let gbps = (kv_bytes_16l as f64 / 1e9) / (med_total_ms / 1e3);
                let tgs = num_kv_heads * default_plan.q_blocks * default_plan.splits;
                println!(
                    "  kv_len={kv_len:6} rows={rows:2}: total={med_total_ms:6.3} ms (min={:6.3}), combine={med_combine_ms:5.3} ms, splits={:2} (qb={}, tgs={tgs:3}), kv_bw={gbps:6.2} GB/s",
                    total_samples_ms[0], default_plan.splits, default_plan.q_blocks
                );

                if kv_len == 98_304 && (rows == 8 || rows == 10 || rows == 16) {
                    let masks = &full_tree_masks[..rows];
                    for tile in [TensorSplitQueryTile::Bq32, TensorSplitQueryTile::Bq64] {
                        let mut sweep_line = format!("    sweep {tile:?}:");
                        for &s_req in &[13usize, 16, 20, 25, 26, 30, 40] {
                            let plan =
                                tensor_split_attn_plan_fixed_splits(layout, shape, tile, s_req)
                                    .unwrap();
                            let mut s_runs = Vec::with_capacity(5);
                            for _ in 0..5 {
                                let enc = device.encode().unwrap();
                                for layer in 0..num_attn_layers {
                                    encode_attention_prefill_tensor_paged_split_int8_tiled(
                                        &enc,
                                        layout,
                                        layer,
                                        shape,
                                        tile,
                                        plan,
                                        Some(masks),
                                        &b_q,
                                        &b_pool,
                                        &b_pt,
                                        &b_partial,
                                        &b_meta,
                                        &b_out,
                                    )
                                    .unwrap();
                                }
                                let t = enc.finish_timed().unwrap();
                                s_runs.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
                            }
                            s_runs.sort_by(|a, b| a.total_cmp(b));
                            let s_tgs = num_kv_heads * plan.q_blocks * plan.splits;
                            sweep_line.push_str(&format!(
                                " s={}({}tg):{:.2}",
                                plan.splits, s_tgs, s_runs[2]
                            ));
                        }
                        println!("{sweep_line}");
                    }
                }
            }
        }

        // 48 layers of `gdn_step_tree_wy_deferred_w16` across distinct cold-SLC state buffers.
        let num_gdn_layers = 48usize;
        let num_v_heads = 48usize;
        let num_k_heads = 16usize;
        let gdn_dim = 128usize;
        let key_total = num_k_heads * gdn_dim;
        let value_total = num_v_heads * gdn_dim;
        let conv_stride = 2 * key_total + value_total;
        let state_bytes_per_layer = num_v_heads * gdn_dim * gdn_dim * 4;
        let gdn_states: Vec<Buffer> = (0..num_gdn_layers)
            .map(|_| device.buffer(state_bytes_per_layer).unwrap())
            .collect();
        let b_pend_conv = device.buffer(16 * conv_stride * 4).unwrap();
        let b_pend_g = device.buffer(16 * num_v_heads * 4).unwrap();
        let b_pend_b = device.buffer(16 * num_v_heads * 4).unwrap();
        let b_conv = device.buffer(16 * conv_stride * 4).unwrap();
        let g_vals = vec![0.95f32; 16 * num_v_heads];
        let g_bytes: Vec<u8> = g_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_g = device.buffer_from_bytes(&g_bytes).unwrap();
        let beta_vals = vec![0.1f32; 16 * num_v_heads];
        let beta_bytes: Vec<u8> = beta_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_beta = device.buffer_from_bytes(&beta_bytes).unwrap();
        let parent_arr: [i32; 16] = [-1, 0, 0, 0, 0, 1, 1, 2, 3, 5, 5, 6, 7, 9, 10, 11];
        let par_bytes: Vec<u8> = parent_arr.iter().flat_map(|p| p.to_le_bytes()).collect();
        let b_parent = device.buffer_from_bytes(&par_bytes).unwrap();
        let b_gdn_out = device.buffer(16 * value_total * 4).unwrap();

        println!(
            "=== 48L GDN Tree WY Verify (Hv={num_v_heads}, Hk={num_k_heads}, D={gdn_dim}) ==="
        );
        for pending_tokens in [0usize, 4, 8] {
            for rows in [8usize, 10, 16] {
                let gdn_shape = GdnTreeDeferredShape::new(
                    pending_tokens,
                    rows,
                    num_v_heads,
                    gdn_dim,
                    gdn_dim,
                    num_k_heads,
                    key_total,
                )
                .unwrap();
                let mut gdn_runs_ms = Vec::with_capacity(7);
                for _ in 0..7 {
                    let enc = device.encode().unwrap();
                    for state_buf in &gdn_states {
                        encode_gdn_step_tree_deferred(
                            &enc,
                            gdn_shape,
                            &b_pend_conv,
                            &b_pend_g,
                            &b_pend_b,
                            &b_conv,
                            &b_g,
                            &b_beta,
                            &b_parent,
                            state_buf,
                            &b_gdn_out,
                        )
                        .unwrap();
                    }
                    let t = enc.finish_timed().unwrap();
                    gdn_runs_ms.push((t.gpu_end_seconds - t.gpu_start_seconds) * 1000.0);
                }
                gdn_runs_ms.sort_by(|a, b| a.total_cmp(b));
                let med_ms = gdn_runs_ms[3];
                let state_rw_bytes = if pending_tokens > 0 {
                    num_gdn_layers * state_bytes_per_layer * 2
                } else {
                    num_gdn_layers * state_bytes_per_layer
                };
                let state_gbps = (state_rw_bytes as f64 / 1e9) / (med_ms / 1e3);
                println!(
                    "  pending={pending_tokens:2} rows={rows:2}: 48L={med_ms:6.3} ms (min={:6.3}), state_bw={state_gbps:6.2} GB/s",
                    gdn_runs_ms[0]
                );
            }
        }
    }

    #[test]
    fn long_kv_int8_split_tree_parity_and_rejection() {
        use crate::kv_pool::{
            encode_cache_write_v_paged, encode_rope_k_paged, KvFormat, KvPoolLayout,
            DEFAULT_KV_PAGE_SIZE, PAGED_KV_KERNELS,
        };
        use crate::nn::{AttentionShape, Q4_TENSOR_KERNEL};

        const TOLERANCE_ABS: f32 = 1.0e-3;

        let mut kernels = vec![Q4_TENSOR_KERNEL];
        kernels.extend_from_slice(PAGED_KV_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        if !device.supports_w4a8_mxu() {
            return;
        }

        let num_kv_heads = 4usize;
        let num_q_heads = 24usize;
        let head_dim = 256usize;
        let page_size = DEFAULT_KV_PAGE_SIZE; // 32
        let phys_pages = 5usize;
        let phys_tokens = phys_pages * page_size;
        let layout =
            KvPoolLayout::new(KvFormat::Int8, 1, page_size, num_kv_heads, head_dim).unwrap();
        let b_pool = device.buffer(phys_pages * layout.slot_bytes()).unwrap();

        let mut seed = 0x517cc1b7_u32;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (((seed >> 8) % 2001) as f32 - 1000.0) * 0.0008
        };

        let k_src: Vec<f32> = (0..phys_tokens * num_kv_heads * head_dim)
            .map(|_| next_f32())
            .collect();
        let v_src: Vec<f32> = (0..phys_tokens * num_kv_heads * head_dim)
            .map(|_| next_f32())
            .collect();
        let b_k = device.buffer_from_bytes(&f32_bytes(&k_src)).unwrap();
        let b_v = device.buffer_from_bytes(&f32_bytes(&v_src)).unwrap();
        let init_pt: Vec<u32> = (0..phys_pages as u32).collect();
        let init_pt_bytes: Vec<u8> = init_pt.iter().flat_map(|p| p.to_le_bytes()).collect();
        let b_init_pt = device.buffer_from_bytes(&init_pt_bytes).unwrap();

        let enc = device.encode().unwrap();
        encode_rope_k_paged(
            &enc,
            layout,
            0,
            &b_k,
            0,
            &b_pool,
            &b_init_pt,
            phys_tokens,
            0,
            0,
            0,
            10000.0,
        )
        .unwrap();
        encode_cache_write_v_paged(
            &enc,
            layout,
            0,
            &b_v,
            0,
            &b_pool,
            &b_init_pt,
            phys_tokens,
            0,
        )
        .unwrap();
        enc.finish().unwrap();

        // Read back the exact GPU-quantized INT8 codes + per-head FP32 scales for the 5 physical pages
        // so the FP64 reference evaluates the exact quantized KV pool representation across up to 98,304 tokens.
        let pool_raw = b_pool.read_bytes();
        let mut phys_k = vec![0.0f64; phys_tokens * num_kv_heads * head_dim];
        let mut phys_v = vec![0.0f64; phys_tokens * num_kv_heads * head_dim];
        for p in 0..phys_pages {
            let slot_base = p * layout.slot_bytes();
            let k_base = slot_base + layout.k_offset(0) as usize;
            let ks_base = slot_base + layout.k_scale_offset(0) as usize;
            let v_base = slot_base + layout.v_offset(0) as usize;
            let vs_base = slot_base + layout.v_scale_offset(0) as usize;
            for in_p in 0..page_size {
                let tok = p * page_size + in_p;
                for kh in 0..num_kv_heads {
                    let sc_idx = in_p * num_kv_heads + kh;
                    let k_sc = f32::from_le_bytes(
                        pool_raw[ks_base + sc_idx * 4..ks_base + (sc_idx + 1) * 4]
                            .try_into()
                            .unwrap(),
                    ) as f64;
                    let v_sc = f32::from_le_bytes(
                        pool_raw[vs_base + sc_idx * 4..vs_base + (sc_idx + 1) * 4]
                            .try_into()
                            .unwrap(),
                    ) as f64;
                    let vec_idx = (in_p * num_kv_heads + kh) * head_dim;
                    let dst_idx = (tok * num_kv_heads + kh) * head_dim;
                    for d in 0..head_dim {
                        let kc = pool_raw[k_base + vec_idx + d] as i8 as f64;
                        let vc = pool_raw[v_base + vec_idx + d] as i8 as f64;
                        phys_k[dst_idx + d] = kc * k_sc;
                        phys_v[dst_idx + d] = vc * v_sc;
                    }
                }
            }
        }

        let q_vals: Vec<f32> = (0..32 * num_q_heads * head_dim)
            .map(|_| next_f32() * 1.5)
            .collect();
        let b_q = device.buffer_from_bytes(&f32_bytes(&q_vals)).unwrap();
        let b_out = device.buffer(32 * num_q_heads * head_dim * 4).unwrap();
        let b_partial = device
            .buffer(MAX_TENSOR_INT8_ATTENTION_SPLITS * 32 * num_q_heads * head_dim * 4)
            .unwrap();
        let b_meta = device
            .buffer(MAX_TENSOR_INT8_ATTENTION_SPLITS * 32 * num_q_heads * 2 * 4)
            .unwrap();

        let tree_masks: [u32; 16] = [
            0b0000_0000_0000_0001,
            0b0000_0000_0000_0011,
            0b0000_0000_0000_0101,
            0b0000_0000_0000_1001,
            0b0000_0000_0001_0001,
            0b0000_0000_0010_0011,
            0b0000_0000_0100_0011,
            0b0000_0000_1000_0101,
            0b0000_0001_0000_1001,
            0b0000_0010_0010_0011,
            0b0000_0100_0010_0011,
            0b0000_1000_0100_0011,
            0b0001_0000_1000_0101,
            0b0010_0010_0010_0011,
            0b0100_0100_0010_0011,
            0b1000_1000_0100_0011,
        ];

        // Negative control 1: reject undersized partial buffer.
        let tiny_partial = device.buffer(64).unwrap();
        let bad_shape = AttentionShape {
            tokens: 8,
            qheads: num_q_heads,
            head_dim,
            kv_heads: num_kv_heads,
            offset: 8184,
            capacity: 8192,
            scale: (head_dim as f32).sqrt().recip(),
        };
        let bad_plan = tensor_split_attn_plan(layout, bad_shape).unwrap();
        let bad_enc = device.encode().unwrap();
        assert!(encode_attention_prefill_tensor_paged_split_int8_tiled(
            &bad_enc,
            layout,
            0,
            bad_shape,
            TensorSplitQueryTile::Bq32,
            bad_plan,
            Some(&tree_masks[..8]),
            &b_q,
            &b_pool,
            &b_init_pt,
            &tiny_partial,
            &b_meta,
            &b_out,
        )
        .is_err());
        let _ = bad_enc.finish();

        let max_pages = 98_304 / page_size;
        let mut pt_vec = vec![0u32; max_pages];
        let scale_f64 = (head_dim as f64).sqrt().recip();
        let gqa = num_q_heads / num_kv_heads;

        for &kv_len in &[128usize, 8_192, 65_536, 98_304] {
            let n_pages = kv_len / page_size;
            let mut prefix_page_counts = [0usize; 4];
            for (p, pt_slot) in pt_vec.iter_mut().enumerate().take(n_pages - 1) {
                let phys = ((p * 7 + 3) % 4) as u32;
                *pt_slot = phys;
                prefix_page_counts[phys as usize] += 1;
            }
            pt_vec[n_pages - 1] = 4;
            let pt_bytes: Vec<u8> = pt_vec[..n_pages]
                .iter()
                .flat_map(|p| p.to_le_bytes())
                .collect();
            let b_pt = device.buffer_from_bytes(&pt_bytes).unwrap();

            for &rows in &[4usize, 8, 10, 16, 32] {
                let offset = kv_len - rows;
                let shape = AttentionShape {
                    tokens: rows,
                    qheads: num_q_heads,
                    head_dim,
                    kv_heads: num_kv_heads,
                    offset,
                    capacity: kv_len,
                    scale: (head_dim as f32).sqrt().recip(),
                };
                let enc = device.encode().unwrap();
                if rows <= 16 {
                    encode_attention_prefill_tensor_paged_split_tree(
                        &enc,
                        layout,
                        0,
                        shape,
                        &tree_masks[..rows],
                        &b_q,
                        &b_pool,
                        &b_pt,
                        &b_partial,
                        &b_meta,
                        &b_out,
                    )
                    .unwrap();
                } else {
                    encode_attention_prefill_tensor_paged_split(
                        &enc, layout, 0, shape, &b_q, &b_pool, &b_pt, &b_partial, &b_meta, &b_out,
                    )
                    .unwrap();
                }
                enc.finish().unwrap();

                let got = b_out.read_f32().unwrap();
                let tail_prefix_slots = page_size - rows;
                let mut max_diff = 0.0f32;
                for (qi, &tree_mask) in tree_masks.iter().enumerate().take(rows) {
                    for qh in 0..num_q_heads {
                        let kh = qh / gqa;
                        let q_off = (qi * num_q_heads + qh) * head_dim;

                        let mut scores = [[0.0f64; 32]; 5];
                        let mut weights_mult = [[0usize; 32]; 5];
                        let mut max_sc = f64::NEG_INFINITY;
                        for phys in 0..5 {
                            for s in 0..page_size {
                                let mult = if phys < 4 {
                                    prefix_page_counts[phys]
                                } else if s < tail_prefix_slots {
                                    1
                                } else {
                                    let ti = s - tail_prefix_slots;
                                    let vis = if rows <= 16 {
                                        ((tree_mask >> ti) & 1) != 0
                                    } else {
                                        ti <= qi
                                    };
                                    usize::from(vis)
                                };
                                weights_mult[phys][s] = mult;
                                if mult > 0 {
                                    let tok = phys * page_size + s;
                                    let k_off = (tok * num_kv_heads + kh) * head_dim;
                                    let mut dot = 0.0f64;
                                    for d in 0..head_dim {
                                        dot += (q_vals[q_off + d] as f64) * phys_k[k_off + d];
                                    }
                                    let sc = dot * scale_f64;
                                    scores[phys][s] = sc;
                                    if sc > max_sc {
                                        max_sc = sc;
                                    }
                                }
                            }
                        }

                        let mut denom = 0.0f64;
                        let mut acc = [0.0f64; 256];
                        for phys in 0..5 {
                            for s in 0..page_size {
                                let mult = weights_mult[phys][s];
                                if mult == 0 {
                                    continue;
                                }
                                let w = (mult as f64) * (scores[phys][s] - max_sc).exp();
                                denom += w;
                                let tok = phys * page_size + s;
                                let v_off = (tok * num_kv_heads + kh) * head_dim;
                                for d in 0..head_dim {
                                    acc[d] += w * phys_v[v_off + d];
                                }
                            }
                        }
                        let inv_d = 1.0 / denom;
                        for d in 0..head_dim {
                            let ref_v = (acc[d] * inv_d) as f32;
                            max_diff = max_diff.max((got[q_off + d] - ref_v).abs());
                        }
                    }
                }
                assert!(
                    max_diff < TOLERANCE_ABS,
                    "INT8 split attention parity failed at kv_len={kv_len}, rows={rows}: max_diff={max_diff} >= {TOLERANCE_ABS}"
                );

                // Negative control 2: verify altering tree ancestor mask changes output above tolerance.
                if kv_len == 128 && rows == 8 {
                    let mut flipped_masks = tree_masks;
                    flipped_masks[7] = 0b1000_0000;
                    let enc2 = device.encode().unwrap();
                    encode_attention_prefill_tensor_paged_split_tree(
                        &enc2,
                        layout,
                        0,
                        shape,
                        &flipped_masks[..rows],
                        &b_q,
                        &b_pool,
                        &b_pt,
                        &b_partial,
                        &b_meta,
                        &b_out,
                    )
                    .unwrap();
                    enc2.finish().unwrap();
                    let got_flipped = b_out.read_f32().unwrap();
                    let row7_off = 7 * num_q_heads * head_dim;
                    let mask_delta = (0..num_q_heads * head_dim)
                        .map(|i| (got[row7_off + i] - got_flipped[row7_off + i]).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        mask_delta > TOLERANCE_ABS,
                        "negative control failed: tree mask perturbation did not affect row 7 (delta={mask_delta})"
                    );
                }
            }
        }
    }

    #[test]
    fn attention_decode_tensor_paged_split_bq16_hd128_parity_and_negative_control() {
        use crate::kv_pool::{
            encode_attention_split_online_paged, encode_cache_write_v_paged, encode_rope_k_paged,
            KvFormat, KvPoolLayout, PAGED_KV_KERNELS,
        };
        use crate::nn::{
            attention_split_count, encode_attention_combine, AttentionShape, AttentionSplitShape,
        };

        let mut kernels = QUANT_TENSOR_KERNELS.to_vec();
        kernels.extend_from_slice(PAGED_KV_KERNELS);
        kernels.extend_from_slice(&[
            crate::nn::ATTENTION_COMBINE_KERNEL,
            crate::nn::Q4_TENSOR_W4A8_KERNEL,
            crate::nn::Q4_TENSOR_W4A8_M64_KERNEL,
            crate::nn::Q4_TENSOR_W4A8_M32_KERNEL,
            crate::nn::F32_TO_I8_G64_KERNEL,
        ]);
        let device =
            Device::open(&kernels).expect("Device::open failed for Bq16 decode split test");
        if !device.supports_w4a8_mxu() {
            return;
        }
        let f32_buf = |vals: &[f32]| -> Buffer {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            device.buffer_from_bytes(&bytes).unwrap()
        };
        let u32_buf = |vals: &[u32]| -> Buffer {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            device.buffer_from_bytes(&bytes).unwrap()
        };

        let head_dim = 128usize;
        let page_size = 32usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // Test GQA = 4, 8, 16, 20 (multi-block) across aligned & unaligned KV lengths,
        // both Bf16 and Int8 paged KV formats, against scalar `encode_attention_split_online_paged`.
        let cases = [
            (KvFormat::Bf16, 32usize, 2usize, 513usize),
            (KvFormat::Bf16, 32usize, 2usize, 4096usize),
            (KvFormat::Bf16, 32usize, 2usize, 8219usize),
            (KvFormat::Bf16, 16usize, 4usize, 2051usize),
            (KvFormat::Bf16, 20usize, 1usize, 1037usize),
            (KvFormat::Int8, 32usize, 2usize, 513usize),
            (KvFormat::Int8, 32usize, 2usize, 4097usize),
            (KvFormat::Int8, 20usize, 1usize, 1037usize),
        ];

        for (fmt, qheads, kv_heads, total_kv) in cases {
            let offset = total_kv - 1;
            let layout = KvPoolLayout::new(fmt, 1, page_size, kv_heads, head_dim).unwrap();
            let num_pages = total_kv.div_ceil(page_size);
            let shape = AttentionShape {
                tokens: 1,
                qheads,
                kv_heads,
                head_dim,
                offset,
                capacity: num_pages * page_size,
                scale,
            };
            assert!(supports_attention_decode_tensor_paged_split(layout, shape));

            let mut seed = 0x51a7_c0de_u64
                ^ ((total_kv as u64) << 16)
                ^ ((qheads as u64) << 8)
                ^ (kv_heads as u64);
            let mut next_f32 = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
                (v - 0.5) * 1.4
            };

            let q_host: Vec<f32> = (0..qheads * head_dim).map(|_| next_f32()).collect();
            let k_host: Vec<f32> = (0..total_kv * kv_heads * head_dim)
                .map(|_| next_f32())
                .collect();
            let v_host: Vec<f32> = (0..total_kv * kv_heads * head_dim)
                .map(|_| next_f32())
                .collect();
            let pt_host: Vec<u32> = (0..num_pages as u32).rev().collect();

            let b_q = f32_buf(&q_host);
            let b_k = f32_buf(&k_host);
            let b_v = f32_buf(&v_host);
            let b_pool = device.buffer(num_pages * layout.slot_bytes()).unwrap();
            let b_pt = u32_buf(&pt_host);
            let b_out_tensor = device.buffer(qheads * head_dim * 4).unwrap();
            let b_out_ref = device.buffer(qheads * head_dim * 4).unwrap();

            // Write K (rotary_dim = 0 => verbatim quant/BF16 store) and V into paged pool.
            let enc_w = device.encode().unwrap();
            encode_rope_k_paged(
                &enc_w, layout, 0, &b_k, 0, &b_pool, &b_pt, total_kv, 0, 0, 0, 10000.0,
            )
            .unwrap();
            encode_cache_write_v_paged(&enc_w, layout, 0, &b_v, 0, &b_pool, &b_pt, total_kv, 0)
                .unwrap();
            enc_w.finish().unwrap();

            let plan = tensor_split_decode_attn_plan(layout, shape).unwrap();
            let b_partial = device.buffer(plan.partial_bytes).unwrap();
            let b_meta = device.buffer(plan.meta_bytes).unwrap();

            let enc_t = device.encode().unwrap();
            encode_attention_decode_tensor_paged_split(
                &enc_t,
                layout,
                0,
                shape,
                &b_q,
                &b_pool,
                &b_pt,
                &b_partial,
                &b_meta,
                &b_out_tensor,
            )
            .unwrap();
            enc_t.finish().unwrap();

            let ref_splits = attention_split_count(total_kv).max(2);
            let ref_chunk = total_kv.div_ceil(ref_splits);
            let split_shape = AttentionSplitShape {
                tokens: 1,
                qheads,
                kv_heads,
                head_dim,
                offset,
                capacity: shape.capacity,
                scale,
                splits: ref_splits,
                chunk: ref_chunk,
            };
            let b_ref_partial = device.buffer(ref_splits * qheads * head_dim * 4).unwrap();
            let b_ref_meta = device.buffer(ref_splits * qheads * 2 * 4).unwrap();
            let enc_r = device.encode().unwrap();
            encode_attention_split_online_paged(
                &enc_r,
                layout,
                0,
                split_shape,
                &b_q,
                &b_pool,
                &b_pt,
                &b_ref_partial,
                &b_ref_meta,
            )
            .unwrap();
            encode_attention_combine(&enc_r, split_shape, &b_ref_partial, &b_ref_meta, &b_out_ref)
                .unwrap();
            enc_r.finish().unwrap();

            let got = b_out_tensor.read_f32().unwrap();
            let expected = b_out_ref.read_f32().unwrap();
            let max_diff = got
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let tol = match fmt {
                KvFormat::Bf16 => 6e-3,
                KvFormat::Int8 => 2e-2,
                KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
            };
            assert!(
                max_diff < tol,
                "Bq16 decode split mismatch ({fmt:?}, q={qheads}, kv={kv_heads}, len={total_kv}): max_diff={max_diff} >= {tol}"
            );

            // Negative control on first case: flipping Q sign must move output well past tolerance.
            if fmt == KvFormat::Bf16 && total_kv == 513 {
                let q_neg: Vec<f32> = q_host.iter().map(|v| -v).collect();
                let b_q_neg = f32_buf(&q_neg);
                let b_out_neg = device.buffer(qheads * head_dim * 4).unwrap();
                let enc_n = device.encode().unwrap();
                encode_attention_decode_tensor_paged_split(
                    &enc_n, layout, 0, shape, &b_q_neg, &b_pool, &b_pt, &b_partial, &b_meta,
                    &b_out_neg,
                )
                .unwrap();
                enc_n.finish().unwrap();
                let neg_got = b_out_neg.read_f32().unwrap();
                let neg_delta = got
                    .iter()
                    .zip(neg_got.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    neg_delta > tol,
                    "negative control failed: negated Q produced delta={neg_delta} <= {tol}"
                );
            }
            // Verify `uses_attention_decode_tensor_paged_split` threshold gating.
            assert_eq!(
                uses_attention_decode_tensor_paged_split(layout, shape),
                total_kv >= DECODE_TENSOR_PAGED_SPLIT_MIN_KV
            );
        }
    }

    #[test]
    fn planar_bf16_layout_and_cpu_repack_cover_unaligned_n_and_zero_padding() {
        for &(out_f, in_f) in &[(32usize, 64usize), (196, 256), (256, 128)] {
            let layout = planar_bf16_layout(out_f, in_f).unwrap();
            assert_eq!(layout.n_tiles, out_f.div_ceil(64));
            assert_eq!(layout.sub_tiles, layout.n_tiles * 2);
            assert_eq!(layout.k_groups, in_f / 64);
            assert_eq!(layout.total_bytes, layout.n_tiles * 64 * in_f * 2);

            let src_u16: Vec<u16> = (0..out_f * in_f)
                .map(|i| f32_to_bf16_bits(((i * 19 + 3) % 97) as f32 * 0.01 - 0.5))
                .collect();
            let src_bytes: Vec<u8> = src_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (rep_layout, rep_bytes) = repack_bf16_planar_cpu(out_f, in_f, &src_bytes).unwrap();
            assert_eq!(rep_layout, layout);
            assert_eq!(rep_bytes.len(), layout.total_bytes);

            // Spot-check exact `matmul2d(16, 32, 16)` lane mapping and zero-padding for col >= out_f.
            for sub_tile in 0..layout.sub_tiles {
                for g in 0..layout.k_groups {
                    for step in 0..4usize {
                        for lane in 0..32usize {
                            let qid = lane >> 2;
                            let cx = (qid & 2) | (lane & 1);
                            let cy = (qid & 4) | ((lane >> 1) & 3);
                            let dst_off =
                                (((sub_tile * layout.k_groups + g) * 4 + step) * 64 + lane) * 16;
                            for (q, col_off) in [0usize, 8, 16, 24].into_iter().enumerate() {
                                let col = sub_tile * 32 + cy + col_off;
                                let j_half = q / 2;
                                let out_pos = dst_off + j_half * (32 * 16) + (q % 2) * 8;
                                let got_slice = &rep_bytes[out_pos..out_pos + 8];
                                if col < out_f {
                                    let k_base = g * 64 + step * 16 + cx * 4;
                                    let src_off = (col * in_f + k_base) * 2;
                                    assert_eq!(
                                        got_slice,
                                        &src_bytes[src_off..src_off + 8],
                                        "mismatch at sub_tile={sub_tile}, g={g}, step={step}, lane={lane}, col={col}"
                                    );
                                } else {
                                    assert_eq!(
                                        got_slice, &[0u8; 8],
                                        "tail col={col} >= out_f={out_f} must zero-pad"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // Negative controls: reject zero dimensions, non-64 in_features, and truncated buffers.
        assert!(planar_bf16_layout(0, 64).is_err());
        assert!(planar_bf16_layout(64, 0).is_err());
        assert!(planar_bf16_layout(64, 96).is_err());
        assert!(repack_bf16_planar_cpu(32, 64, &[0u8; 64]).is_err());
    }

    fn pack_q5_words_host(values: &[u8]) -> Vec<u32> {
        let mut bytes = Vec::with_capacity(values.len() * 5 / 8);
        for chunk in values.as_chunks::<8>().0 {
            let q0 = chunk[0] & 0x1F;
            let q1 = chunk[1] & 0x1F;
            let q2 = chunk[2] & 0x1F;
            let q3 = chunk[3] & 0x1F;
            let q4 = chunk[4] & 0x1F;
            let q5 = chunk[5] & 0x1F;
            let q6 = chunk[6] & 0x1F;
            let q7 = chunk[7] & 0x1F;
            bytes.push(q0 | ((q1 & 0x07) << 5));
            bytes.push((q1 >> 3) | (q2 << 2) | ((q3 & 0x01) << 7));
            bytes.push((q3 >> 1) | ((q4 & 0x0F) << 4));
            bytes.push((q4 >> 4) | (q5 << 1) | ((q6 & 0x03) << 6));
            bytes.push((q6 >> 2) | (q7 << 3));
        }
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    }

    #[test]
    fn q5_planar_matmul_tensor_w5a8_bijection_layout_and_shapes() {
        // 1. Verify exact 0.0% byte bloat: 2,816 B / 4,096 weights = 0.6875 B/weight.
        let layout64 = planar_q5_layout(64, 64).unwrap();
        assert_eq!(layout64.lo_bytes, 2048);
        assert_eq!(layout64.hi_bytes, 512);
        assert_eq!(layout64.meta_bytes, 256);
        assert_eq!(layout64.total_bytes, 2816);
        assert_eq!(layout64.hi_offset, 2048);
        assert_eq!(layout64.meta_offset, 2560);
        // Reject invalid layouts.
        assert!(planar_q5_layout(0, 64).is_err());
        assert!(planar_q5_layout(64, 0).is_err());
        assert!(planar_q5_layout(64, 96).is_err());

        let Ok(device) = Device::open(&[
            crate::nn::F32_TO_I8_G64_KERNEL,
            Q5_REPACK_PLANAR_G64_KERNEL,
            Q5_MATMUL_TENSOR_W5A8_KERNEL,
            Q5_MATMUL_TENSOR_W5A8_BF16_KERNEL,
            Q5_MATMUL_TENSOR_W5A8_M64_KERNEL,
            Q5_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_M64_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL,
        ]) else {
            return;
        };
        if !device.supports_planar_q5() {
            return;
        }
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let u16_bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let bf16_val = |bits: u16| f32::from_bits(u32::from(bits) << 16);

        // 2. 32x32x64 one-hot identity lane bijection probe across both K halves.
        for half_idx in 0..2usize {
            let (rows, out_f, in_f) = (32usize, 32usize, 64usize);
            let mut x_hot = vec![0.0f32; rows * in_f];
            for r in 0..rows {
                x_hot[r * in_f + half_idx * 32 + r] = 1.0f32;
            }
            let mut q_codes = vec![0u8; out_f * in_f];
            let mut s_u16 = vec![0u16; out_f];
            let mut b_u16 = vec![0u16; out_f];
            for o in 0..out_f {
                for k in 0..in_f {
                    q_codes[o * in_f + k] = ((o * 7 + k * 3 + 5) % 32) as u8;
                }
                s_u16[o] = f32_to_bf16_bits(0.25 + 0.015625 * (o as f32));
                b_u16[o] = f32_to_bf16_bits(-0.5 + 0.03125 * ((o % 16) as f32));
            }
            let packed = pack_q5_words_host(&q_codes);
            let x_buf = device.buffer_from_bytes(&f32_bytes(&x_hot)).unwrap();
            let p_buf = device.buffer_from_bytes(&u32_bytes(&packed)).unwrap();
            let s_buf = device.buffer_from_bytes(&u16_bytes(&s_u16)).unwrap();
            let b_buf = device.buffer_from_bytes(&u16_bytes(&b_u16)).unwrap();
            let planar =
                repack_q5_to_planar(&device, out_f, in_f, 64, &p_buf, &s_buf, &b_buf).unwrap();

            let c_buf = device.buffer(w4a8_codes_bytes(rows, in_f)).unwrap();
            let xs_buf = device.buffer(w4a8_scales_bytes(rows, in_f)).unwrap();
            let out_buf = device.buffer(rows * out_f * 4).unwrap();
            let x_act = crate::nn::F32Act::new(x_buf, rows, in_f).unwrap();
            let enc = device.encode().unwrap();
            let w4a8 = encode_f32_to_i8_g64_typed(&enc, &x_act, &c_buf, &xs_buf).unwrap();
            encode_q5_planar_matmul_tensor_w5a8_typed(&enc, &w4a8, &planar, &out_buf, 0, false)
                .unwrap();
            enc.finish().unwrap();

            let got = out_buf.read_f32().unwrap();
            let mut max_abs = 0.0f32;
            let mut max_rel = 0.0f32;
            for r in 0..rows {
                let k_hot = half_idx * 32 + r;
                for o in 0..out_f {
                    let exp = bf16_val(s_u16[o]) * f32::from(q_codes[o * in_f + k_hot])
                        + bf16_val(b_u16[o]);
                    let abs = (got[r * out_f + o] - exp).abs();
                    let rel = abs / exp.abs().max(1.0);
                    max_abs = max_abs.max(abs);
                    max_rel = max_rel.max(rel);
                }
            }
            assert!(
                max_rel <= 1.0e-5,
                "PlanarQ5 32x32x64 bijection half={half_idx} failed: max_abs={max_abs}, max_rel={max_rel}"
            );
        }

        // 3. Canonical + unaligned tail shapes (`m64` & `m128`, F32 & BF16) must match
        //    row-major `q5_matmul_tensor_w5a8` bit-for-bit / within 1e-5.
        for &(rows, out_f, in_f, bf16_out) in &[
            (48usize, 96usize, 192usize, false),
            (64, 128, 128, true),
            (131, 130, 256, false),
            (129, 192, 128, true),
        ] {
            let groups = in_f / 64;
            let mut rng = 0x5150_cafe_u64 ^ ((rows as u64) << 8) ^ (out_f as u64);
            let mut next_u64 = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                rng
            };
            let q_codes: Vec<u8> = (0..out_f * in_f)
                .map(|_| ((next_u64() >> 33) as u8) & 0x1F)
                .collect();
            let s_u16: Vec<u16> = (0..out_f * groups)
                .map(|_| {
                    let v = ((next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
                    f32_to_bf16_bits(0.01 + v * 0.05)
                })
                .collect();
            let b_u16: Vec<u16> = (0..out_f * groups)
                .map(|_| {
                    let v = ((next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
                    f32_to_bf16_bits((v - 0.5) * 0.3)
                })
                .collect();
            let x: Vec<f32> = (0..rows * in_f)
                .map(|_| {
                    let v = ((next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
                    (v - 0.5) * 1.6
                })
                .collect();

            let packed = pack_q5_words_host(&q_codes);
            let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
            let p_buf = device.buffer_from_bytes(&u32_bytes(&packed)).unwrap();
            let s_buf = device.buffer_from_bytes(&u16_bytes(&s_u16)).unwrap();
            let b_buf = device.buffer_from_bytes(&u16_bytes(&b_u16)).unwrap();
            let planar =
                repack_q5_to_planar(&device, out_f, in_f, 64, &p_buf, &s_buf, &b_buf).unwrap();

            let c_buf = device.buffer(w4a8_codes_bytes(rows, in_f)).unwrap();
            let xs_buf = device.buffer(w4a8_scales_bytes(rows, in_f)).unwrap();
            let out_bytes = rows * out_f * if bf16_out { 2 } else { 4 };
            let out_planar = device.buffer(out_bytes).unwrap();
            let out_row = device.buffer(out_bytes).unwrap();

            let x_act = crate::nn::F32Act::new(x_buf, rows, in_f).unwrap();
            let enc = device.encode().unwrap();
            let w4a8 = encode_f32_to_i8_g64_typed(&enc, &x_act, &c_buf, &xs_buf).unwrap();
            encode_q5_planar_matmul_tensor_w5a8_typed(
                &enc,
                &w4a8,
                &planar,
                &out_planar,
                0,
                bf16_out,
            )
            .unwrap();
            encode_q5_matmul_tensor_w5a8_typed(
                &enc, &w4a8, out_f, in_f, &p_buf, &s_buf, &b_buf, &out_row, bf16_out,
            )
            .unwrap();
            enc.finish().unwrap();

            if bf16_out {
                assert_eq!(
                    out_planar.read_bytes(),
                    out_row.read_bytes(),
                    "PlanarQ5 BF16 ({rows}x{out_f}x{in_f}) must match row-major W5A8 bit-for-bit"
                );
            } else {
                let got_p = out_planar.read_f32().unwrap();
                let got_r = out_row.read_f32().unwrap();
                let max_diff = got_p
                    .iter()
                    .zip(got_r.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff <= 1.0e-5,
                    "PlanarQ5 F32 ({rows}x{out_f}x{in_f}) diverged from row-major W5A8: max_diff={max_diff}"
                );
            }
        }
    }

    #[test]
    #[ignore = "Apple10 GPU microbenchmark comparing FP16, row-major W5A8, and PlanarQ5 TFLOPS"]
    fn bench_q5_planar_matmul_tensor_w5a8_tflops() {
        let Ok(device) = Device::open(&[
            crate::nn::F32_TO_F16_KERNEL,
            crate::nn::F32_TO_I8_G64_KERNEL,
            Q5_REPACK_PLANAR_G64_KERNEL,
            Q5_MATMUL_TENSOR_W5A8_KERNEL,
            Q5_MATMUL_TENSOR_W5A8_BF16_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_M64_KERNEL,
            Q5_PLANAR_MATMUL_TENSOR_W5A8_BF16_M64_KERNEL,
            crate::nn::relpos_prefill::Q5_TENSOR_KERNEL,
        ]) else {
            return;
        };
        if !device.supports_planar_q5() {
            return;
        }
        for &(m, n, k) in &[(1024usize, 12288usize, 4096usize), (1024, 4096, 12288)] {
            let groups = k / 64;
            let p_buf = device.buffer(n * groups * 10 * 4).unwrap();
            let s_buf = device.buffer(n * groups * 2).unwrap();
            let b_buf = device.buffer(n * groups * 2).unwrap();
            let planar = repack_q5_to_planar(&device, n, k, 64, &p_buf, &s_buf, &b_buf).unwrap();

            let x_f32 = device.buffer(m * k * 4).unwrap();
            let x_f16 = device.buffer(m * k * 2).unwrap();
            let c_buf = device.buffer(w4a8_codes_bytes(m, k)).unwrap();
            let xs_buf = device.buffer(w4a8_scales_bytes(m, k)).unwrap();
            let out_f32 = device.buffer(m * n * 4).unwrap();
            let out_bf16 = device.buffer(m * n * 2).unwrap();

            let x_act = crate::nn::F32Act::new(x_f32, m, k).unwrap();
            let enc0 = device.encode().unwrap();
            crate::nn::encode_f32_to_f16(&enc0, x_act.buf(), &x_f16, m, k).unwrap();
            let w4a8 = encode_f32_to_i8_g64_typed(&enc0, &x_act, &c_buf, &xs_buf).unwrap();
            enc0.finish().unwrap();

            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let measure = |f: &dyn Fn(&Encoder<'_>)| -> (f64, f64) {
                for _ in 0..8 {
                    let e = device.encode().unwrap();
                    f(&e);
                    e.finish().unwrap();
                }
                let mut times = Vec::with_capacity(20);
                for _ in 0..20 {
                    let t0 = std::time::Instant::now();
                    let e = device.encode().unwrap();
                    for _ in 0..4 {
                        f(&e);
                    }
                    e.finish().unwrap();
                    times.push(t0.elapsed().as_secs_f64() * 1e3 / 4.0);
                }
                times.sort_by(|a, b| a.total_cmp(b));
                let med_ms = times[times.len() / 2];
                let tflops = flops / (med_ms * 1e-3) / 1e12;
                (med_ms, tflops)
            };

            let (fp16_ms, fp16_tf) = measure(&|e| {
                let shape = crate::nn::TensorMatmulShape::new(m, n, k).unwrap();
                crate::nn::encode_q5_matmul_tensor_f16(
                    e, shape, &x_f16, &p_buf, &s_buf, &b_buf, &out_f32,
                )
                .unwrap();
            });
            let (rm_ms, rm_tf) = measure(&|e| {
                encode_q5_matmul_tensor_w5a8_typed(
                    e, &w4a8, n, k, &p_buf, &s_buf, &b_buf, &out_bf16, true,
                )
                .unwrap();
            });
            let (pl_f32_ms, pl_f32_tf) = measure(&|e| {
                encode_q5_planar_matmul_tensor_w5a8_typed(e, &w4a8, &planar, &out_f32, 0, false)
                    .unwrap();
            });
            let (pl_bf16_ms, pl_bf16_tf) = measure(&|e| {
                encode_q5_planar_matmul_tensor_w5a8_typed(e, &w4a8, &planar, &out_bf16, 0, true)
                    .unwrap();
            });
            eprintln!(
                "Q5 [{m}x{n}x{k}] FP16={fp16_ms:.3}ms ({fp16_tf:.2} TFLOPS) | RowW5A8_BF16={rm_ms:.3}ms ({rm_tf:.2} TFLOPS) | PlanarQ5_F32={pl_f32_ms:.3}ms ({pl_f32_tf:.2} TFLOPS) | PlanarQ5_BF16={pl_bf16_ms:.3}ms ({pl_bf16_tf:.2} TFLOPS)"
            );
        }
    }

    #[test]
    fn q5_matmul_tensor_w5a8_rejects_invalid_group_dimensions() {
        let Ok(dev) = Device::open(&[Q5_MATMUL_TENSOR_W5A8_M64_KERNEL]) else {
            return;
        };
        // Non-Q4_GROUP-aligned cols are rejected by W4A8Int8Act constructor itself.
        let codes = dev.buffer(w4a8_codes_bytes(16, 128)).unwrap();
        let scales = dev.buffer(w4a8_scales_bytes(16, 128)).unwrap();
        assert!(matches!(
            crate::nn::W4A8Int8Act::new(codes, scales, 16, 96),
            Err(GpuError::Encode(_))
        ));

        // Non-Q4_GROUP-aligned `weight_in` is rejected by `encode_q5_matmul_tensor_w5a8_typed`.
        let codes_ok = dev.buffer(w4a8_codes_bytes(16, 64)).unwrap();
        let scales_ok = dev.buffer(w4a8_scales_bytes(16, 64)).unwrap();
        let act = crate::nn::W4A8Int8Act::new(codes_ok, scales_ok, 16, 64).unwrap();
        let packed = dev.buffer(64 * 2 * 10 * size_of::<u32>()).unwrap();
        let w_scales = dev.buffer(64 * 2 * size_of::<u16>()).unwrap();
        let w_biases = dev.buffer(64 * 2 * size_of::<u16>()).unwrap();
        let out = dev.buffer(16 * 64 * size_of::<f32>()).unwrap();
        let enc = dev.encode().unwrap();
        assert!(matches!(
            encode_q5_matmul_tensor_w5a8_typed(
                &enc, &act, 64, 96, &packed, &w_scales, &w_biases, &out, false
            ),
            Err(GpuError::Encode(_))
        ));
    }
}
