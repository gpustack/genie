//! GGML dense linear projections (`Q8_0`, `Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`,
//! `IQ4_NL`, `IQ3_S`, `Q2_0`), `N`-paneled FP16 tiled dequantization feeding
//! `f16_matmul_mma_tiled`, and embedding gather.
//!
//! All GGML weight tensors live inside whole-shard `MAP_PRIVATE` Metal buffers
//! addressed via `device const uchar*` and 64-bit `u64` byte offsets so
//! `% 4 == 2` row strides (e.g. `Q8_0` `K = 288 -> 306 B/row`) and non-zero
//! shard offsets execute cleanly without misaligned `buffer_view` binds.

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::{
    Buffer, Encoder, GpuError, F16_MATMUL_MMA_TILED_KERNEL, MMA_F32_TO_F16_KERNEL,
    Q4_HALF_MMA_WIDE_LANES,
};

pub use crate::metallib::{
    GGML_DEQUANT_KERNELS, GGML_DEQUANT_KERNEL_STEM, GGML_GATE_UP_SWIGLU_KERNELS,
    GGML_LINEAR_KERNELS, GGML_LINEAR_KERNEL_STEM, GGML_LINEAR_TENSOR_KERNELS,
    GGML_LINEAR_TENSOR_KERNEL_STEM,
};

// ---------------------------------------------------------------------------
// Kernel name constants (1:1 with `nn_ggml_dequant.metal` & `nn_ggml_linear.metal`)
// ---------------------------------------------------------------------------

/// `Q8_0` `N`-paneled column-tiled `[N_panel / 64, K, 64]` FP16 dequantization kernel.
pub const GGML_Q8_0_DEQUANT_F16_TILED_KERNEL: &str = "ggml_q8_0_dequant_f16_tiled";

/// `Q5_K` `N`-paneled column-tiled `[N_panel / 64, K, 64]` FP16 dequantization kernel.
pub const GGML_Q5_K_DEQUANT_F16_TILED_KERNEL: &str = "ggml_q5_k_dequant_f16_tiled";

/// `Q6_K` `N`-paneled column-tiled `[N_panel / 64, K, 64]` FP16 dequantization kernel.
pub const GGML_Q6_K_DEQUANT_F16_TILED_KERNEL: &str = "ggml_q6_k_dequant_f16_tiled";

/// `Q4_K` `N`-paneled column-tiled `[N_panel / 64, K, 64]` FP16 dequantization kernel.
pub const GGML_Q4_K_DEQUANT_F16_TILED_KERNEL: &str = "ggml_q4_k_dequant_f16_tiled";

/// `IQ4_XS` `N`-paneled column-tiled `[N_panel / 64, K, 64]` FP16 dequantization kernel.
pub const GGML_IQ4_XS_DEQUANT_F16_TILED_KERNEL: &str = "ggml_iq4_xs_dequant_f16_tiled";

/// `IQ4_NL` `N`-paneled column-tiled `[N_panel / 64, K, 64]` FP16 dequantization kernel.
pub const GGML_IQ4_NL_DEQUANT_F16_TILED_KERNEL: &str = "ggml_iq4_nl_dequant_f16_tiled";

/// `IQ3_S` `N`-paneled column-tiled `[N_panel / 64, K, 64]` FP16 dequantization kernel.
pub const GGML_IQ3_S_DEQUANT_F16_TILED_KERNEL: &str = "ggml_iq3_s_dequant_f16_tiled";

/// `Q2_0` `N`-paneled column-tiled `[N_panel / 64, K, 64]` FP16 dequantization kernel.
pub const GGML_Q2_0_DEQUANT_F16_TILED_KERNEL: &str = "ggml_q2_0_dequant_f16_tiled";
pub const GGML_IQ3_XXS_DEQUANT_F16_TILED_KERNEL: &str = "ggml_iq3_xxs_dequant_f16_tiled";
pub const GGML_IQ2_S_DEQUANT_F16_TILED_KERNEL: &str = "ggml_iq2_s_dequant_f16_tiled";
pub const GGML_IQ2_XS_DEQUANT_F16_TILED_KERNEL: &str = "ggml_iq2_xs_dequant_f16_tiled";
pub const GGML_IQ2_XXS_DEQUANT_F16_TILED_KERNEL: &str = "ggml_iq2_xxs_dequant_f16_tiled";
pub const GGML_IQ1_M_DEQUANT_F16_TILED_KERNEL: &str = "ggml_iq1_m_dequant_f16_tiled";
pub const GGML_IQ1_S_DEQUANT_F16_TILED_KERNEL: &str = "ggml_iq1_s_dequant_f16_tiled";
pub const GGML_Q2_K_DEQUANT_F16_TILED_KERNEL: &str = "ggml_q2_k_dequant_f16_tiled";
pub const GGML_Q3_K_DEQUANT_F16_TILED_KERNEL: &str = "ggml_q3_k_dequant_f16_tiled";

/// `Q8_0` single-token / small-row FP32 decode GEMV (`_r1`).
pub const GGML_Q8_0_F32_GEMV_R1_KERNEL: &str = "ggml_q8_0_f32_gemv_r1";

/// `Q5_K` single-token / small-row FP32 decode GEMV (`_r1`).
pub const GGML_Q5_K_F32_GEMV_R1_KERNEL: &str = "ggml_q5_k_f32_gemv_r1";

/// `Q6_K` single-token / small-row FP32 decode GEMV (`_r1`).
pub const GGML_Q6_K_F32_GEMV_R1_KERNEL: &str = "ggml_q6_k_f32_gemv_r1";

/// `Q4_K` single-token / small-row FP32 decode GEMV (`_r1`).
pub const GGML_Q4_K_F32_GEMV_R1_KERNEL: &str = "ggml_q4_k_f32_gemv_r1";

/// `IQ4_XS` single-token / small-row FP32 decode GEMV (`_r1`).
pub const GGML_IQ4_XS_F32_GEMV_R1_KERNEL: &str = "ggml_iq4_xs_f32_gemv_r1";

/// `IQ4_NL` single-token / small-row FP32 decode GEMV (`_r1`).
pub const GGML_IQ4_NL_F32_GEMV_R1_KERNEL: &str = "ggml_iq4_nl_f32_gemv_r1";

/// `IQ3_S` single-token / small-row FP32 decode GEMV (`_r1`).
pub const GGML_IQ3_S_F32_GEMV_R1_KERNEL: &str = "ggml_iq3_s_f32_gemv_r1";

/// `Q2_0` single-token / small-row FP32 decode GEMV (`_r1`).
pub const GGML_Q2_0_F32_GEMV_R1_KERNEL: &str = "ggml_q2_0_f32_gemv_r1";
pub const GGML_IQ3_XXS_F32_GEMV_R1_KERNEL: &str = "ggml_iq3_xxs_f32_gemv_r1";
pub const GGML_IQ2_S_F32_GEMV_R1_KERNEL: &str = "ggml_iq2_s_f32_gemv_r1";
pub const GGML_IQ2_XS_F32_GEMV_R1_KERNEL: &str = "ggml_iq2_xs_f32_gemv_r1";
pub const GGML_IQ2_XXS_F32_GEMV_R1_KERNEL: &str = "ggml_iq2_xxs_f32_gemv_r1";
pub const GGML_IQ1_M_F32_GEMV_R1_KERNEL: &str = "ggml_iq1_m_f32_gemv_r1";
pub const GGML_IQ1_S_F32_GEMV_R1_KERNEL: &str = "ggml_iq1_s_f32_gemv_r1";
pub const GGML_Q2_K_F32_GEMV_R1_KERNEL: &str = "ggml_q2_k_f32_gemv_r1";
pub const GGML_Q3_K_F32_GEMV_R1_KERNEL: &str = "ggml_q3_k_f32_gemv_r1";

/// `Q8_0` small-batch (`2 <= M <= 4`) weight-sharing FP32 GEMV (`_r4`).
pub const GGML_Q8_0_F32_GEMV_R4_KERNEL: &str = "ggml_q8_0_f32_gemv_r4";

/// `Q5_K` small-batch (`2 <= M <= 4`) weight-sharing FP32 GEMV (`_r4`).
pub const GGML_Q5_K_F32_GEMV_R4_KERNEL: &str = "ggml_q5_k_f32_gemv_r4";

/// `IQ4_NL` small-batch (`2 <= M <= 4`) weight-sharing FP32 GEMV (`_r4`).
pub const GGML_IQ4_NL_F32_GEMV_R4_KERNEL: &str = "ggml_iq4_nl_f32_gemv_r4";

/// `Q2_0` small-batch (`2 <= M <= 4`) weight-sharing FP32 GEMV (`_r4`).
pub const GGML_Q2_0_F32_GEMV_R4_KERNEL: &str = "ggml_q2_0_f32_gemv_r4";

/// `Q8_0` small-batch (`5 <= M <= 8`) FP16-staged skinny HMMA (`_r8`).
pub const GGML_Q8_0_F16_SKINNY_R8_KERNEL: &str = "ggml_q8_0_f16_skinny_r8";

/// `Q5_K` small-batch (`5 <= M <= 8`) FP16-staged skinny HMMA (`_r8`).
pub const GGML_Q5_K_F16_SKINNY_R8_KERNEL: &str = "ggml_q5_k_f16_skinny_r8";

/// `Q6_K` small-batch (`5 <= M <= 8`) FP16-staged skinny HMMA (`_r8`).
pub const GGML_Q6_K_F16_SKINNY_R8_KERNEL: &str = "ggml_q6_k_f16_skinny_r8";

/// `Q4_K` small-batch (`5 <= M <= 8`) FP16-staged skinny HMMA (`_r8`).
pub const GGML_Q4_K_F16_SKINNY_R8_KERNEL: &str = "ggml_q4_k_f16_skinny_r8";

/// `IQ4_XS` small-batch (`5 <= M <= 8`) FP16-staged skinny HMMA (`_r8`).
pub const GGML_IQ4_XS_F16_SKINNY_R8_KERNEL: &str = "ggml_iq4_xs_f16_skinny_r8";

/// `IQ4_NL` small-batch (`5 <= M <= 8`) FP16-staged skinny HMMA (`_r8`).
pub const GGML_IQ4_NL_F16_SKINNY_R8_KERNEL: &str = "ggml_iq4_nl_f16_skinny_r8";

/// `IQ3_S` small-batch (`5 <= M <= 8`) FP16-staged skinny HMMA (`_r8`).
pub const GGML_IQ3_S_F16_SKINNY_R8_KERNEL: &str = "ggml_iq3_s_f16_skinny_r8";

/// `Q2_0` small-batch (`5 <= M <= 8`) FP16-staged skinny HMMA (`_r8`).
pub const GGML_Q2_0_F16_SKINNY_R8_KERNEL: &str = "ggml_q2_0_f16_skinny_r8";
pub const GGML_IQ3_XXS_F16_SKINNY_R8_KERNEL: &str = "ggml_iq3_xxs_f16_skinny_r8";
pub const GGML_IQ2_S_F16_SKINNY_R8_KERNEL: &str = "ggml_iq2_s_f16_skinny_r8";
pub const GGML_IQ2_XS_F16_SKINNY_R8_KERNEL: &str = "ggml_iq2_xs_f16_skinny_r8";
pub const GGML_IQ2_XXS_F16_SKINNY_R8_KERNEL: &str = "ggml_iq2_xxs_f16_skinny_r8";
pub const GGML_IQ1_M_F16_SKINNY_R8_KERNEL: &str = "ggml_iq1_m_f16_skinny_r8";
pub const GGML_IQ1_S_F16_SKINNY_R8_KERNEL: &str = "ggml_iq1_s_f16_skinny_r8";
pub const GGML_Q2_K_F16_SKINNY_R8_KERNEL: &str = "ggml_q2_k_f16_skinny_r8";
pub const GGML_Q3_K_F16_SKINNY_R8_KERNEL: &str = "ggml_q3_k_f16_skinny_r8";

/// `Q8_0` direct `64x64x32` FP16-staged HMMA (`9 <= M < 320` and `N % 64 != 0`).
pub const GGML_Q8_0_F16_MATMUL_M64_KERNEL: &str = "ggml_q8_0_f16_matmul_m64";

/// `Q5_K` direct `64x64x32` FP16-staged HMMA (`9 <= M < 320` and `N % 64 != 0`).
pub const GGML_Q5_K_F16_MATMUL_M64_KERNEL: &str = "ggml_q5_k_f16_matmul_m64";

/// `Q6_K` direct `64x64x32` FP16-staged HMMA (`9 <= M < 320` and `N % 64 != 0`).
pub const GGML_Q6_K_F16_MATMUL_M64_KERNEL: &str = "ggml_q6_k_f16_matmul_m64";

/// `Q4_K` direct `64x64x32` FP16-staged HMMA (`9 <= M < 320` and `N % 64 != 0`).
pub const GGML_Q4_K_F16_MATMUL_M64_KERNEL: &str = "ggml_q4_k_f16_matmul_m64";

/// `IQ4_XS` direct `64x64x32` FP16-staged HMMA (`9 <= M < 320` and `N % 64 != 0`).
pub const GGML_IQ4_XS_F16_MATMUL_M64_KERNEL: &str = "ggml_iq4_xs_f16_matmul_m64";

/// `IQ4_NL` direct `64x64x32` FP16-staged HMMA (`9 <= M < 320` and `N % 64 != 0`).
pub const GGML_IQ4_NL_F16_MATMUL_M64_KERNEL: &str = "ggml_iq4_nl_f16_matmul_m64";

/// `IQ3_S` direct `64x64x32` FP16-staged HMMA (`9 <= M < 320` and `N % 64 != 0`).
pub const GGML_IQ3_S_F16_MATMUL_M64_KERNEL: &str = "ggml_iq3_s_f16_matmul_m64";

/// `Q2_0` direct `64x64x32` FP16-staged HMMA (`9 <= M < 320` and `N % 64 != 0`).
pub const GGML_Q2_0_F16_MATMUL_M64_KERNEL: &str = "ggml_q2_0_f16_matmul_m64";
pub const GGML_IQ3_XXS_F16_MATMUL_M64_KERNEL: &str = "ggml_iq3_xxs_f16_matmul_m64";
pub const GGML_IQ2_S_F16_MATMUL_M64_KERNEL: &str = "ggml_iq2_s_f16_matmul_m64";
pub const GGML_IQ2_XS_F16_MATMUL_M64_KERNEL: &str = "ggml_iq2_xs_f16_matmul_m64";
pub const GGML_IQ2_XXS_F16_MATMUL_M64_KERNEL: &str = "ggml_iq2_xxs_f16_matmul_m64";
pub const GGML_IQ1_M_F16_MATMUL_M64_KERNEL: &str = "ggml_iq1_m_f16_matmul_m64";
pub const GGML_IQ1_S_F16_MATMUL_M64_KERNEL: &str = "ggml_iq1_s_f16_matmul_m64";
pub const GGML_Q2_K_F16_MATMUL_M64_KERNEL: &str = "ggml_q2_k_f16_matmul_m64";
pub const GGML_Q3_K_F16_MATMUL_M64_KERNEL: &str = "ggml_q3_k_f16_matmul_m64";

/// `Q8_0` Apple10+ Metal 4 `matmul2d` (`BM = 16`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q8_0_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_q8_0_f16_matmul_tensor_m16";

/// `Q8_0` Apple10+ Metal 4 `matmul2d` (`BM = 32`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q8_0_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_q8_0_f16_matmul_tensor_m32";

/// `Q8_0` Apple10+ Metal 4 `matmul2d` (`BM = 64`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q8_0_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_q8_0_f16_matmul_tensor_m64";

/// `Q5_K` Apple10+ Metal 4 `matmul2d` (`BM = 16`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q5_K_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_q5_k_f16_matmul_tensor_m16";

/// `Q5_K` Apple10+ Metal 4 `matmul2d` (`BM = 32`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q5_K_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_q5_k_f16_matmul_tensor_m32";

/// `Q5_K` Apple10+ Metal 4 `matmul2d` (`BM = 64`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q5_K_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_q5_k_f16_matmul_tensor_m64";

/// `Q6_K` Apple10+ Metal 4 `matmul2d` (`BM = 16`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q6_K_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_q6_k_f16_matmul_tensor_m16";

/// `Q6_K` Apple10+ Metal 4 `matmul2d` (`BM = 32`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q6_K_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_q6_k_f16_matmul_tensor_m32";

/// `Q6_K` Apple10+ Metal 4 `matmul2d` (`BM = 64`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q6_K_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_q6_k_f16_matmul_tensor_m64";

/// `Q4_K` Apple10+ Metal 4 `matmul2d` (`BM = 16`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q4_K_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_q4_k_f16_matmul_tensor_m16";

/// `Q4_K` Apple10+ Metal 4 `matmul2d` (`BM = 32`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q4_K_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_q4_k_f16_matmul_tensor_m32";

/// `Q4_K` Apple10+ Metal 4 `matmul2d` (`BM = 64`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q4_K_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_q4_k_f16_matmul_tensor_m64";

/// `IQ4_XS` Apple10+ Metal 4 `matmul2d` (`BM = 16`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_IQ4_XS_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_iq4_xs_f16_matmul_tensor_m16";

/// `IQ4_XS` Apple10+ Metal 4 `matmul2d` (`BM = 32`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_IQ4_XS_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_iq4_xs_f16_matmul_tensor_m32";

/// `IQ4_XS` Apple10+ Metal 4 `matmul2d` (`BM = 64`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_IQ4_XS_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_iq4_xs_f16_matmul_tensor_m64";

/// `IQ4_NL` Apple10+ Metal 4 `matmul2d` (`BM = 16`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_IQ4_NL_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_iq4_nl_f16_matmul_tensor_m16";

/// `IQ4_NL` Apple10+ Metal 4 `matmul2d` (`BM = 32`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_IQ4_NL_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_iq4_nl_f16_matmul_tensor_m32";

/// `IQ4_NL` Apple10+ Metal 4 `matmul2d` (`BM = 64`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_IQ4_NL_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_iq4_nl_f16_matmul_tensor_m64";

/// `IQ3_S` Apple10+ Metal 4 `matmul2d` (`BM = 16`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_IQ3_S_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_iq3_s_f16_matmul_tensor_m16";

/// `IQ3_S` Apple10+ Metal 4 `matmul2d` (`BM = 32`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_IQ3_S_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_iq3_s_f16_matmul_tensor_m32";

/// `IQ3_S` Apple10+ Metal 4 `matmul2d` (`BM = 64`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_IQ3_S_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_iq3_s_f16_matmul_tensor_m64";

/// `Q2_0` Apple10+ Metal 4 `matmul2d` (`BM = 16`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q2_0_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_q2_0_f16_matmul_tensor_m16";

/// `Q2_0` Apple10+ Metal 4 `matmul2d` (`BM = 32`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q2_0_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_q2_0_f16_matmul_tensor_m32";

/// `Q2_0` Apple10+ Metal 4 `matmul2d` (`BM = 64`, `BN = 64`, `BK = 32`, `4 KiB` `w_tile`).
pub const GGML_Q2_0_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_q2_0_f16_matmul_tensor_m64";
pub const GGML_IQ3_XXS_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_iq3_xxs_f16_matmul_tensor_m16";
pub const GGML_IQ3_XXS_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_iq3_xxs_f16_matmul_tensor_m32";
pub const GGML_IQ3_XXS_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_iq3_xxs_f16_matmul_tensor_m64";
pub const GGML_IQ2_S_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_iq2_s_f16_matmul_tensor_m16";
pub const GGML_IQ2_S_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_iq2_s_f16_matmul_tensor_m32";
pub const GGML_IQ2_S_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_iq2_s_f16_matmul_tensor_m64";
pub const GGML_IQ2_XS_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_iq2_xs_f16_matmul_tensor_m16";
pub const GGML_IQ2_XS_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_iq2_xs_f16_matmul_tensor_m32";
pub const GGML_IQ2_XS_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_iq2_xs_f16_matmul_tensor_m64";
pub const GGML_IQ2_XXS_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_iq2_xxs_f16_matmul_tensor_m16";
pub const GGML_IQ2_XXS_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_iq2_xxs_f16_matmul_tensor_m32";
pub const GGML_IQ2_XXS_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_iq2_xxs_f16_matmul_tensor_m64";
pub const GGML_IQ1_M_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_iq1_m_f16_matmul_tensor_m16";
pub const GGML_IQ1_M_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_iq1_m_f16_matmul_tensor_m32";
pub const GGML_IQ1_M_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_iq1_m_f16_matmul_tensor_m64";
pub const GGML_IQ1_S_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_iq1_s_f16_matmul_tensor_m16";
pub const GGML_IQ1_S_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_iq1_s_f16_matmul_tensor_m32";
pub const GGML_IQ1_S_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_iq1_s_f16_matmul_tensor_m64";
pub const GGML_Q2_K_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_q2_k_f16_matmul_tensor_m16";
pub const GGML_Q2_K_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_q2_k_f16_matmul_tensor_m32";
pub const GGML_Q2_K_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_q2_k_f16_matmul_tensor_m64";
pub const GGML_Q3_K_F16_MATMUL_TENSOR_M16_KERNEL: &str = "ggml_q3_k_f16_matmul_tensor_m16";
pub const GGML_Q3_K_F16_MATMUL_TENSOR_M32_KERNEL: &str = "ggml_q3_k_f16_matmul_tensor_m32";
pub const GGML_Q3_K_F16_MATMUL_TENSOR_M64_KERNEL: &str = "ggml_q3_k_f16_matmul_tensor_m64";

/// `Q8_0` embedding gather writing FP32 rows.
pub const GGML_Q8_0_EMBED_GATHER_F32_KERNEL: &str = "ggml_q8_0_embed_gather_f32";

/// `Q5_K` embedding gather writing FP32 rows.
pub const GGML_Q5_K_EMBED_GATHER_F32_KERNEL: &str = "ggml_q5_k_embed_gather_f32";

/// `Q6_K` embedding gather writing FP32 rows.
pub const GGML_Q6_K_EMBED_GATHER_F32_KERNEL: &str = "ggml_q6_k_embed_gather_f32";

/// `Q4_K` embedding gather writing FP32 rows.
pub const GGML_Q4_K_EMBED_GATHER_F32_KERNEL: &str = "ggml_q4_k_embed_gather_f32";

/// `IQ4_XS` embedding gather writing FP32 rows.
pub const GGML_IQ4_XS_EMBED_GATHER_F32_KERNEL: &str = "ggml_iq4_xs_embed_gather_f32";

/// `IQ4_NL` embedding gather writing FP32 rows.
pub const GGML_IQ4_NL_EMBED_GATHER_F32_KERNEL: &str = "ggml_iq4_nl_embed_gather_f32";

/// `IQ3_S` embedding gather writing FP32 rows.
pub const GGML_IQ3_S_EMBED_GATHER_F32_KERNEL: &str = "ggml_iq3_s_embed_gather_f32";

/// `Q2_0` embedding gather writing FP32 rows.
pub const GGML_Q2_0_EMBED_GATHER_F32_KERNEL: &str = "ggml_q2_0_embed_gather_f32";
pub const GGML_IQ3_XXS_EMBED_GATHER_F32_KERNEL: &str = "ggml_iq3_xxs_embed_gather_f32";
pub const GGML_IQ2_S_EMBED_GATHER_F32_KERNEL: &str = "ggml_iq2_s_embed_gather_f32";
pub const GGML_IQ2_XS_EMBED_GATHER_F32_KERNEL: &str = "ggml_iq2_xs_embed_gather_f32";
pub const GGML_IQ2_XXS_EMBED_GATHER_F32_KERNEL: &str = "ggml_iq2_xxs_embed_gather_f32";
pub const GGML_IQ1_M_EMBED_GATHER_F32_KERNEL: &str = "ggml_iq1_m_embed_gather_f32";
pub const GGML_IQ1_S_EMBED_GATHER_F32_KERNEL: &str = "ggml_iq1_s_embed_gather_f32";
pub const GGML_Q2_K_EMBED_GATHER_F32_KERNEL: &str = "ggml_q2_k_embed_gather_f32";
pub const GGML_Q3_K_EMBED_GATHER_F32_KERNEL: &str = "ggml_q3_k_embed_gather_f32";

/// `Q8_0` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_Q8_0_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_q8_0_f32_gemv_r1";

/// `Q5_K` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_Q5_K_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_q5_k_f32_gemv_r1";

/// `Q6_K` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_Q6_K_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_q6_k_f32_gemv_r1";

/// `Q4_K` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_Q4_K_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_q4_k_f32_gemv_r1";

/// `IQ4_XS` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_IQ4_XS_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_iq4_xs_f32_gemv_r1";

/// `IQ4_NL` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_IQ4_NL_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_iq4_nl_f32_gemv_r1";

/// `IQ3_S` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_IQ3_S_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_iq3_s_f32_gemv_r1";

/// `Q2_0` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_Q2_0_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_q2_0_f32_gemv_r1";

/// `Q5_K` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_Q5_K_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_q5_k_f16_skinny_r8";

/// `Q6_K` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_Q6_K_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_q6_k_f16_skinny_r8";

/// `Q4_K` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_Q4_K_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_q4_k_f16_skinny_r8";

/// `IQ4_XS` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_IQ4_XS_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_iq4_xs_f16_skinny_r8";

/// `IQ3_S` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_IQ3_S_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_iq3_s_f16_skinny_r8";

/// Mixed-format 256-elem super-block (`Q5_K`/`Q6_K`/`Q4_K`/`IQ4_XS`) fused dense
/// `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_SB256_MIXED_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_sb256_mixed_f32_gemv_r1";

/// Mixed-format 256-elem super-block (`Q5_K`/`Q6_K`/`Q4_K`/`IQ4_XS`) fused dense
/// `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`, `8,512 B` static TG SRAM).
pub const GGML_GATE_UP_SWIGLU_SB256_MIXED_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_sb256_mixed_f16_skinny_r8";

/// `IQ3_XXS` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_IQ3_XXS_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_iq3_xxs_f32_gemv_r1";

/// `IQ2_S` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_IQ2_S_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_iq2_s_f32_gemv_r1";

/// `IQ2_XS` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_IQ2_XS_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_iq2_xs_f32_gemv_r1";

/// `IQ2_XXS` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_IQ2_XXS_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_iq2_xxs_f32_gemv_r1";

/// `IQ1_M` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_IQ1_M_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_iq1_m_f32_gemv_r1";

/// `IQ1_S` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_IQ1_S_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_iq1_s_f32_gemv_r1";

/// `Q2_K` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_Q2_K_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_q2_k_f32_gemv_r1";

/// `Q3_K` fused dense `gate + up + SwiGLU` FP32 GEMV (`_r1`).
pub const GGML_GATE_UP_SWIGLU_Q3_K_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_q3_k_f32_gemv_r1";

/// `IQ3_XXS` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_IQ3_XXS_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_iq3_xxs_f16_skinny_r8";

/// `IQ2_S` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_IQ2_S_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_iq2_s_f16_skinny_r8";

/// `IQ2_XS` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_IQ2_XS_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_iq2_xs_f16_skinny_r8";

/// `IQ2_XXS` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_IQ2_XXS_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_iq2_xxs_f16_skinny_r8";

/// `IQ1_M` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_IQ1_M_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_iq1_m_f16_skinny_r8";

/// `IQ1_S` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_IQ1_S_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_iq1_s_f16_skinny_r8";

/// `Q2_K` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_Q2_K_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_q2_k_f16_skinny_r8";

/// `Q3_K` fused dense `gate + up + SwiGLU` coalesced skinny HMMA (`2 <= M <= 8`).
pub const GGML_GATE_UP_SWIGLU_Q3_K_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_q3_k_f16_skinny_r8";

/// General 13-format 256-elem super-block mixed fused dense `gate + up + SwiGLU`
/// FP32 GEMV (`_r1`) when either side is in `{IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS,
/// IQ2_XXS, IQ1_M, IQ1_S, Q2_K, Q3_K}`.
pub const GGML_GATE_UP_SWIGLU_SB256_LOWBIT_MIXED_F32_GEMV_R1_KERNEL: &str =
    "ggml_gate_up_swiglu_sb256_lowbit_mixed_f32_gemv_r1";

/// General 13-format 256-elem super-block mixed fused dense `gate + up + SwiGLU`
/// coalesced skinny HMMA (`2 <= M <= 8`, `8,512 B` static TG SRAM).
pub const GGML_GATE_UP_SWIGLU_SB256_LOWBIT_MIXED_F16_SKINNY_R8_KERNEL: &str =
    "ggml_gate_up_swiglu_sb256_lowbit_mixed_f16_skinny_r8";

/// `act_kind` tag for standard `SwiGlu`: `silu(g) * u`.
pub const GGML_GATE_UP_SWIGLU_ACT_SWIGLU: u32 = 0;
/// `act_kind` tag for `ClampedSwiGlu`: `min(silu(g), L) * clamp(u, -L, L)`.
pub const GGML_GATE_UP_SWIGLU_ACT_CLAMPED: u32 = 2;
/// `act_kind` tag for `PreClampedSwiGlu`: `silu(min(g, L)) * clamp(u, -L, L)`.
pub const GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED: u32 = 3;

// ---------------------------------------------------------------------------
// Block geometry & panel capacity constants
// ---------------------------------------------------------------------------

/// Elements per `Q8_0` block (`QK8_0`).
pub const GGML_Q8_0_BLOCK_ELEMS: usize = 32;
/// Byte size of one `Q8_0` block (`2 B half d + 32 B i8 qs`).
pub const GGML_Q8_0_BLOCK_BYTES: usize = 34;

/// Elements per `Q5_K` super-block (`QK_K`).
pub const GGML_Q5_K_BLOCK_ELEMS: usize = 256;
/// Byte size of one `Q5_K` super-block (`2 B d + 2 B dmin + 12 B scales + 32 B qh + 128 B qs`).
pub const GGML_Q5_K_BLOCK_BYTES: usize = 176;

/// Elements per `Q6_K` super-block (`QK_K`).
pub const GGML_Q6_K_BLOCK_ELEMS: usize = 256;
/// Byte size of one `Q6_K` super-block (`128 B ql + 64 B qh + 16 B scales + 2 B d`).
pub const GGML_Q6_K_BLOCK_BYTES: usize = 210;

/// Elements per `Q4_K` super-block (`QK_K`).
pub const GGML_Q4_K_BLOCK_ELEMS: usize = 256;
/// Byte size of one `Q4_K` super-block (`2 B d + 2 B dmin + 12 B scales + 128 B qs`).
pub const GGML_Q4_K_BLOCK_BYTES: usize = 144;

/// Elements per `IQ4_XS` super-block (`QK_K`).
pub const GGML_IQ4_XS_BLOCK_ELEMS: usize = 256;
/// Byte size of one `IQ4_XS` super-block (`2 B d + 2 B scales_h + 4 B scales_l + 128 B qs`).
pub const GGML_IQ4_XS_BLOCK_BYTES: usize = 136;

/// Elements per `IQ4_NL` block (`QK4_NL`).
pub const GGML_IQ4_NL_BLOCK_ELEMS: usize = 32;
/// Byte size of one `IQ4_NL` block (`2 B half d + 16 B qs`).
pub const GGML_IQ4_NL_BLOCK_BYTES: usize = 18;

/// Elements per `IQ3_S` super-block (`QK_K`).
pub const GGML_IQ3_S_BLOCK_ELEMS: usize = 256;
/// Byte size of one `IQ3_S` super-block (`2 B d + 64 B qs + 8 B qh + 32 B signs + 4 B scales`).
pub const GGML_IQ3_S_BLOCK_BYTES: usize = 110;

/// Elements per `Q2_0` block (`QK2_0`, `ggml_type = 42`).
pub const GGML_Q2_0_BLOCK_ELEMS: usize = 64;
/// Byte size of one `Q2_0` block (`2 B half d + 16 B qs`).
pub const GGML_Q2_0_BLOCK_BYTES: usize = 18;
pub const GGML_IQ3_XXS_BLOCK_ELEMS: usize = 256;
pub const GGML_IQ3_XXS_BLOCK_BYTES: usize = 98;
pub const GGML_IQ2_S_BLOCK_ELEMS: usize = 256;
pub const GGML_IQ2_S_BLOCK_BYTES: usize = 82;
pub const GGML_IQ2_XS_BLOCK_ELEMS: usize = 256;
pub const GGML_IQ2_XS_BLOCK_BYTES: usize = 74;
pub const GGML_IQ2_XXS_BLOCK_ELEMS: usize = 256;
pub const GGML_IQ2_XXS_BLOCK_BYTES: usize = 66;
pub const GGML_IQ1_M_BLOCK_ELEMS: usize = 256;
pub const GGML_IQ1_M_BLOCK_BYTES: usize = 56;
pub const GGML_IQ1_S_BLOCK_ELEMS: usize = 256;
pub const GGML_IQ1_S_BLOCK_BYTES: usize = 50;
pub const GGML_Q2_K_BLOCK_ELEMS: usize = 256;
pub const GGML_Q2_K_BLOCK_BYTES: usize = 84;
pub const GGML_Q3_K_BLOCK_ELEMS: usize = 256;
pub const GGML_Q3_K_BLOCK_BYTES: usize = 110;

/// Minimum row count where two-pass `N`-paneled FP16 tiled dequantization +
/// `f16_matmul_mma_tiled` activates (`M >= 320`, matching Apple8 Roofline crossover).
pub const GGML_TILED_DEQUANT_MIN_ROWS: usize = 320;

/// Maximum output columns per transient FP16 dequant panel (`<= 16,384` cols).
/// At `K = 5120`, `16,384 * 5,120 * 2 B = 160 MiB`, fitting inside Genie's
/// reusable `~180 MiB` FP16 scratch buffer.
pub const GGML_MAX_PANEL_COLS: usize = 16_384;

/// Maximum FP16 scratch bytes consumed by a single `N`-panel (`160 MiB`).
pub const GGML_MAX_PANEL_BYTES: usize = 160 * 1024 * 1024;

/// Column tile granularity required by `ggml_*_dequant_f16_tiled` and
/// `f16_matmul_mma_tiled`.
pub const GGML_TILE_COLS: usize = 64;

const GGML_DEQUANT_LANES: usize = 128;
const GGML_GEMV_LANES: usize = 128;
const GGML_SKINNY_LANES: usize = 128;
const GGML_M64_LANES: usize = 128;
const GGML_TENSOR_LANES: usize = 128;
const GGML_EMBED_Q8_LANES: usize = 128;
const GGML_EMBED_Q5_LANES: usize = 256;
const GGML_F32_TO_F16_LANES: usize = 256;

// ---------------------------------------------------------------------------
// 1:1 `#[repr(C)]` Metal constant-buffer parameter structs (`<= 128 B`)
// ---------------------------------------------------------------------------

metal_params! {
    /// Constant-buffer parameters for `ggml_{q8_0,q5_k}_dequant_f16_tiled`.
    #[derive(Debug, PartialEq, Eq)]
    pub struct GgmlDequantParams {
        pub byte_offset_lo: u32,
        pub byte_offset_hi: u32,
        pub n_panel: u32,
        pub k: u32,
        pub start_row: u32,
        pub reserved0: u32,
        pub reserved1: u32,
        pub reserved2: u32,
    }
}

metal_params! {
    /// Constant-buffer parameters for `ggml_{q8_0,q5_k}_{f32_gemv_r1,f16_skinny_r8,f16_matmul_m64}`.
    #[derive(Debug, PartialEq, Eq)]
    pub struct GgmlLinearParams {
        pub byte_offset_lo: u32,
        pub byte_offset_hi: u32,
        pub rows: u32,
        pub out_features: u32,
        pub in_features: u32,
        pub start_row: u32,
        pub out_stride: u32,
        pub reserved0: u32,
    }
}

metal_params! {
    /// Constant-buffer parameters for `ggml_{q8_0,q5_k}_embed_gather_f32`.
    #[derive(Debug, PartialEq, Eq)]
    pub struct GgmlEmbedParams {
        pub byte_offset_lo: u32,
        pub byte_offset_hi: u32,
        pub token_count: u32,
        pub hidden_size: u32,
        pub vocab_size: u32,
        pub reserved0: u32,
        pub reserved1: u32,
        pub reserved2: u32,
    }
}

metal_params! {
    /// Constant-buffer parameters for `ggml_gate_up_swiglu_*_{f32_gemv_r1,f16_skinny_r8}`.
    #[derive(Debug, PartialEq)]
    pub struct GgmlGateUpSwigluParams {
        pub out_features: u32,
        pub in_features: u32,
        pub rows: u32,
        pub act_kind: u32,
        pub gate_offset_lo: u32,
        pub gate_offset_hi: u32,
        pub up_offset_lo: u32,
        pub up_offset_hi: u32,
        pub swiglu_limit: f32,
        pub gate_fmt: u32,
        pub up_fmt: u32,
        pub _pad2: u32,
    }
}

const _: () = {
    assert!(size_of::<GgmlDequantParams>() == 32);
    assert!(size_of::<GgmlDequantParams>() <= 128);
    assert!(size_of::<GgmlLinearParams>() == 32);
    assert!(size_of::<GgmlLinearParams>() <= 128);
    assert!(size_of::<GgmlEmbedParams>() == 32);
    assert!(size_of::<GgmlEmbedParams>() <= 128);
    assert!(size_of::<GgmlGateUpSwigluParams>() == 48);
    assert!(size_of::<GgmlGateUpSwigluParams>() <= 128);
};

const fn split_u64(value: u64) -> (u32, u32) {
    (value as u32, (value >> 32) as u32)
}

// ---------------------------------------------------------------------------
// Public weight, shape, scratch, and backend types
// ---------------------------------------------------------------------------

/// Supported GGML dense block-quantized weight formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlWeightFormat {
    /// GGML `Q8_0` (`32` elements / `34 B` block: `f16 d + i8[32]`).
    Q8_0,
    /// GGML `Q5_K` (`256` elements / `176 B` super-block).
    Q5K,
    /// GGML `Q6_K` (`256` elements / `210 B` super-block).
    Q6K,
    /// GGML `Q4_K` (`256` elements / `144 B` super-block).
    Q4K,
    /// GGML `IQ4_XS` (`256` elements / `136 B` super-block).
    Iq4Xs,
    /// GGML `IQ4_NL` (`32` elements / `18 B` block).
    Iq4Nl,
    /// GGML `IQ3_S` (`256` elements / `110 B` super-block).
    Iq3S,
    /// GGML `Q2_0` (`ggml_type = 42`, `64` elements / `18 B` block).
    Q2_0,
    /// GGML `IQ3_XXS` (`256` elements / `98 B` super-block).
    Iq3Xxs,
    /// GGML `IQ2_S` (`256` elements / `82 B` super-block).
    Iq2S,
    /// GGML `IQ2_XS` (`256` elements / `74 B` super-block).
    Iq2Xs,
    /// GGML `IQ2_XXS` (`256` elements / `66 B` super-block).
    Iq2Xxs,
    /// GGML `IQ1_M` (`256` elements / `56 B` super-block).
    Iq1M,
    /// GGML `IQ1_S` (`256` elements / `50 B` super-block).
    Iq1S,
    /// GGML `Q2_K` (`256` elements / `84 B` super-block).
    Q2K,
    /// GGML `Q3_K` (`256` elements / `110 B` super-block).
    Q3K,
}

impl GgmlWeightFormat {
    /// Every supported GGML dense linear format in canonical order.
    pub const ALL: [GgmlWeightFormat; 16] = [
        Self::Q8_0,
        Self::Q5K,
        Self::Q6K,
        Self::Q4K,
        Self::Iq4Xs,
        Self::Iq4Nl,
        Self::Iq3S,
        Self::Q2_0,
        Self::Iq3Xxs,
        Self::Iq2S,
        Self::Iq2Xs,
        Self::Iq2Xxs,
        Self::Iq1M,
        Self::Iq1S,
        Self::Q2K,
        Self::Q3K,
    ];

    /// Short human-readable label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "ggml_q8_0",
            Self::Q5K => "ggml_q5_k",
            Self::Q6K => "ggml_q6_k",
            Self::Q4K => "ggml_q4_k",
            Self::Iq4Xs => "ggml_iq4_xs",
            Self::Iq4Nl => "ggml_iq4_nl",
            Self::Iq3S => "ggml_iq3_s",
            Self::Q2_0 => "ggml_q2_0",
            Self::Iq3Xxs => "ggml_iq3_xxs",
            Self::Iq2S => "ggml_iq2_s",
            Self::Iq2Xs => "ggml_iq2_xs",
            Self::Iq2Xxs => "ggml_iq2_xxs",
            Self::Iq1M => "ggml_iq1_m",
            Self::Iq1S => "ggml_iq1_s",
            Self::Q2K => "ggml_q2_k",
            Self::Q3K => "ggml_q3_k",
        }
    }

    /// Number of quantized elements per block.
    pub const fn block_elems(self) -> usize {
        match self {
            Self::Q8_0 => GGML_Q8_0_BLOCK_ELEMS,
            Self::Q5K => GGML_Q5_K_BLOCK_ELEMS,
            Self::Q6K => GGML_Q6_K_BLOCK_ELEMS,
            Self::Q4K => GGML_Q4_K_BLOCK_ELEMS,
            Self::Iq4Xs => GGML_IQ4_XS_BLOCK_ELEMS,
            Self::Iq4Nl => GGML_IQ4_NL_BLOCK_ELEMS,
            Self::Iq3S => GGML_IQ3_S_BLOCK_ELEMS,
            Self::Q2_0 => GGML_Q2_0_BLOCK_ELEMS,
            Self::Iq3Xxs => GGML_IQ3_XXS_BLOCK_ELEMS,
            Self::Iq2S => GGML_IQ2_S_BLOCK_ELEMS,
            Self::Iq2Xs => GGML_IQ2_XS_BLOCK_ELEMS,
            Self::Iq2Xxs => GGML_IQ2_XXS_BLOCK_ELEMS,
            Self::Iq1M => GGML_IQ1_M_BLOCK_ELEMS,
            Self::Iq1S => GGML_IQ1_S_BLOCK_ELEMS,
            Self::Q2K => GGML_Q2_K_BLOCK_ELEMS,
            Self::Q3K => GGML_Q3_K_BLOCK_ELEMS,
        }
    }

    /// Byte size of one quantized block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => GGML_Q8_0_BLOCK_BYTES,
            Self::Q5K => GGML_Q5_K_BLOCK_BYTES,
            Self::Q6K => GGML_Q6_K_BLOCK_BYTES,
            Self::Q4K => GGML_Q4_K_BLOCK_BYTES,
            Self::Iq4Xs => GGML_IQ4_XS_BLOCK_BYTES,
            Self::Iq4Nl => GGML_IQ4_NL_BLOCK_BYTES,
            Self::Iq3S => GGML_IQ3_S_BLOCK_BYTES,
            Self::Q2_0 => GGML_Q2_0_BLOCK_BYTES,
            Self::Iq3Xxs => GGML_IQ3_XXS_BLOCK_BYTES,
            Self::Iq2S => GGML_IQ2_S_BLOCK_BYTES,
            Self::Iq2Xs => GGML_IQ2_XS_BLOCK_BYTES,
            Self::Iq2Xxs => GGML_IQ2_XXS_BLOCK_BYTES,
            Self::Iq1M => GGML_IQ1_M_BLOCK_BYTES,
            Self::Iq1S => GGML_IQ1_S_BLOCK_BYTES,
            Self::Q2K => GGML_Q2_K_BLOCK_BYTES,
            Self::Q3K => GGML_Q3_K_BLOCK_BYTES,
        }
    }

    /// Minimum required byte alignment for base offsets and row strides.
    pub const fn min_alignment(self) -> usize {
        2
    }

    /// Wire GGUF `ggml_type` discriminant matching `blocks::gguf::GgmlType`.
    pub const fn ggml_type_id(self) -> u32 {
        match self {
            Self::Q8_0 => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::Iq1M => 29,
            Self::Q2_0 => 42,
        }
    }

    /// Exact byte stride of one weight row of `in_features` elements.
    pub fn row_bytes(self, in_features: usize) -> Result<usize, GpuError> {
        let block_elems = self.block_elems();
        if in_features == 0 || !in_features.is_multiple_of(block_elems) {
            return Err(GpuError::Encode(format!(
                "{} requires non-zero in_features divisible by {block_elems}, got {in_features}",
                self.as_str()
            )));
        }
        (in_features / block_elems)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| GpuError::Encode("GGML row byte stride overflow".into()))
    }

    /// Exact byte size of a `[rows, in_features]` GGML weight matrix.
    pub fn tensor_bytes(self, out_features: usize, in_features: usize) -> Result<usize, GpuError> {
        if out_features == 0 {
            return Err(GpuError::Encode(format!(
                "{} requires non-zero out_features",
                self.as_str()
            )));
        }
        let row_bytes = self.row_bytes(in_features)?;
        out_features
            .checked_mul(row_bytes)
            .ok_or_else(|| GpuError::Encode("GGML tensor byte size overflow".into()))
    }
}

/// Borrowed GGML dense weight tensor inside a whole-shard Metal buffer.
#[derive(Debug, Clone, Copy)]
pub struct GgmlWeight<'a> {
    pub format: GgmlWeightFormat,
    /// Whole-shard (or standalone) Metal buffer holding raw GGML bytes.
    pub buffer: &'a Buffer,
    /// 2-byte-aligned 64-bit byte offset of this tensor inside `buffer`.
    pub byte_offset: u64,
}

impl<'a> GgmlWeight<'a> {
    /// Construct a GGML weight view with an explicit 64-bit byte offset.
    pub const fn new(format: GgmlWeightFormat, buffer: &'a Buffer, byte_offset: u64) -> Self {
        Self {
            format,
            buffer,
            byte_offset,
        }
    }

    fn validate_bounds(&self, total_rows: usize, in_features: usize) -> Result<(), GpuError> {
        if !self.byte_offset.is_multiple_of(size_of::<u16>() as u64) {
            return Err(GpuError::Encode(format!(
                "{} weight byte_offset {} must be 2-byte aligned",
                self.format.as_str(),
                self.byte_offset
            )));
        }
        let needed = self.format.tensor_bytes(total_rows, in_features)? as u64;
        let end = self
            .byte_offset
            .checked_add(needed)
            .ok_or_else(|| GpuError::Encode("GGML weight byte range overflow".into()))?;
        if end > self.buffer.len() as u64 {
            return Err(GpuError::Encode(format!(
                "{} weight buffer too small: len={} < byte_offset({}) + needed({needed})",
                self.format.as_str(),
                self.buffer.len(),
                self.byte_offset
            )));
        }
        Ok(())
    }
}

/// Shape of one GGML dense 2D linear projection `[rows, in_features] x [out_features, in_features]^T`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlLinearShape {
    pub rows: usize,
    pub out_features: usize,
    pub in_features: usize,
}

impl GgmlLinearShape {
    /// Construct and validate a GGML dense linear shape.
    pub fn new(
        format: GgmlWeightFormat,
        rows: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, GpuError> {
        if rows == 0 || out_features == 0 {
            return Err(GpuError::Encode(format!(
                "{} linear projection requires non-zero rows ({rows}) and out_features ({out_features})",
                format.as_str()
            )));
        }
        let _ = format.row_bytes(in_features)?;
        Ok(Self {
            rows,
            out_features,
            in_features,
        })
    }
}

/// Scratch buffers provided to [`encode_ggml_linear`].
#[derive(Debug, Default, Clone, Copy)]
pub struct GgmlLinearScratch<'a> {
    /// FP16 activation buffer `[rows, in_features]` (`rows * in_features * 2 B`).
    /// Required when `rows >= 5`, and used when provided at `2 <= rows <= 4`
    /// for 256-element super-block formats (`Q5_K`/`Q6_K`/`Q4_K`/`IQ4_XS`/`IQ3_S`)
    /// so they share weights once via `skinny_r8` (`1 <= rows <= 4` small-block
    /// formats `Q8_0`/`IQ4_NL`/`Q2_0`, `rows == 1`, and `x_half: None` fall back
    /// to FP32 `_r1`/`_r4`).
    pub x_half: Option<&'a Buffer>,
    /// Transient FP16 column-tiled weight scratch (`<= 160 MiB`, `<= 16,384` cols/panel)
    /// used when `rows >= 320` and `encoder.supports_f16_matmul_mma_tiled()`.
    pub w_tiled: Option<&'a Buffer>,
}

/// Concrete GPU backend executed for a GGML dense linear projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlLinearBackend {
    Q8_0GemvR1,
    Q8_0GemvR4,
    Q8_0SkinnyR8,
    Q8_0MatmulM64,
    Q8_0TiledF16,
    Q8_0TensorM16,
    Q8_0TensorM32,
    Q8_0TensorM64,
    Q5KGemvR1,
    Q5KGemvR4,
    Q5KSkinnyR8,
    Q5KMatmulM64,
    Q5KTiledF16,
    Q5KTensorM16,
    Q5KTensorM32,
    Q5KTensorM64,
    Q6KGemvR1,
    Q6KGemvR4,
    Q6KSkinnyR8,
    Q6KMatmulM64,
    Q6KTiledF16,
    Q6KTensorM16,
    Q6KTensorM32,
    Q6KTensorM64,
    Q4KGemvR1,
    Q4KGemvR4,
    Q4KSkinnyR8,
    Q4KMatmulM64,
    Q4KTiledF16,
    Q4KTensorM16,
    Q4KTensorM32,
    Q4KTensorM64,
    Iq4XsGemvR1,
    Iq4XsGemvR4,
    Iq4XsSkinnyR8,
    Iq4XsMatmulM64,
    Iq4XsTiledF16,
    Iq4XsTensorM16,
    Iq4XsTensorM32,
    Iq4XsTensorM64,
    Iq4NlGemvR1,
    Iq4NlGemvR4,
    Iq4NlSkinnyR8,
    Iq4NlMatmulM64,
    Iq4NlTiledF16,
    Iq4NlTensorM16,
    Iq4NlTensorM32,
    Iq4NlTensorM64,
    Iq3SGemvR1,
    Iq3SGemvR4,
    Iq3SSkinnyR8,
    Iq3SMatmulM64,
    Iq3STiledF16,
    Iq3STensorM16,
    Iq3STensorM32,
    Iq3STensorM64,
    Q2_0GemvR1,
    Q2_0GemvR4,
    Q2_0SkinnyR8,
    Q2_0MatmulM64,
    Q2_0TiledF16,
    Q2_0TensorM16,
    Q2_0TensorM32,
    Q2_0TensorM64,
    Iq3XxsGemvR1,
    Iq3XxsGemvR4,
    Iq3XxsSkinnyR8,
    Iq3XxsMatmulM64,
    Iq3XxsTiledF16,
    Iq3XxsTensorM16,
    Iq3XxsTensorM32,
    Iq3XxsTensorM64,
    Iq2SGemvR1,
    Iq2SGemvR4,
    Iq2SSkinnyR8,
    Iq2SMatmulM64,
    Iq2STiledF16,
    Iq2STensorM16,
    Iq2STensorM32,
    Iq2STensorM64,
    Iq2XsGemvR1,
    Iq2XsGemvR4,
    Iq2XsSkinnyR8,
    Iq2XsMatmulM64,
    Iq2XsTiledF16,
    Iq2XsTensorM16,
    Iq2XsTensorM32,
    Iq2XsTensorM64,
    Iq2XxsGemvR1,
    Iq2XxsGemvR4,
    Iq2XxsSkinnyR8,
    Iq2XxsMatmulM64,
    Iq2XxsTiledF16,
    Iq2XxsTensorM16,
    Iq2XxsTensorM32,
    Iq2XxsTensorM64,
    Iq1MGemvR1,
    Iq1MGemvR4,
    Iq1MSkinnyR8,
    Iq1MMatmulM64,
    Iq1MTiledF16,
    Iq1MTensorM16,
    Iq1MTensorM32,
    Iq1MTensorM64,
    Iq1SGemvR1,
    Iq1SGemvR4,
    Iq1SSkinnyR8,
    Iq1SMatmulM64,
    Iq1STiledF16,
    Iq1STensorM16,
    Iq1STensorM32,
    Iq1STensorM64,
    Q2KGemvR1,
    Q2KGemvR4,
    Q2KSkinnyR8,
    Q2KMatmulM64,
    Q2KTiledF16,
    Q2KTensorM16,
    Q2KTensorM32,
    Q2KTensorM64,
    Q3KGemvR1,
    Q3KGemvR4,
    Q3KSkinnyR8,
    Q3KMatmulM64,
    Q3KTiledF16,
    Q3KTensorM16,
    Q3KTensorM32,
    Q3KTensorM64,
}

/// Matrix-M tile width for Apple10+ Metal 4 dense GGML `matmul2d` kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlTensorTileM {
    M16,
    M32,
    M64,
}

impl GgmlTensorTileM {
    /// Tile height (`BM`) in activation rows.
    pub const fn tile_rows(self) -> usize {
        match self {
            Self::M16 => 16,
            Self::M32 => 32,
            Self::M64 => 64,
        }
    }

    /// Select the canonical Apple10+ tile height for `rows`.
    pub const fn for_rows(rows: usize) -> Self {
        if rows <= 16 {
            Self::M16
        } else if rows <= 32 {
            Self::M32
        } else {
            Self::M64
        }
    }
}

/// Compute the maximum 64-column-aligned `N`-panel width that fits in
/// `min(scratch_bytes, GGML_MAX_PANEL_BYTES)` and `<= GGML_MAX_PANEL_COLS`.
///
/// Returns `0` when `in_features == 0` or `scratch_bytes` cannot hold even one
/// 64-column FP16 panel (`64 * in_features * 2 B`).
pub fn ggml_panel_cols(out_features: usize, in_features: usize, scratch_bytes: usize) -> usize {
    if out_features < GGML_TILE_COLS || in_features == 0 {
        return 0;
    }
    let Some(bytes_per_col) = in_features.checked_mul(size_of::<u16>()) else {
        return 0;
    };
    let budget = scratch_bytes.min(GGML_MAX_PANEL_BYTES);
    let max_cols = budget / bytes_per_col;
    let aligned = (max_cols / GGML_TILE_COLS) * GGML_TILE_COLS;
    aligned
        .min(GGML_MAX_PANEL_COLS)
        .min((out_features / GGML_TILE_COLS) * GGML_TILE_COLS)
}

/// Convert `[rows, in_features]` FP32 activations into FP16 using
/// [`MMA_F32_TO_F16_KERNEL`] (supports any `in_features % 4 == 0`, including
/// `Q8_0` `K = 288`).
pub fn encode_ggml_f32_to_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    in_features: usize,
    x_f32: &Buffer,
    x_half: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || in_features == 0 || !in_features.is_multiple_of(4) {
        return Err(GpuError::Encode(format!(
            "ggml f32_to_f16 requires non-zero rows and in_features % 4 == 0, got ({rows}, {in_features})"
        )));
    }
    let total_elems = rows
        .checked_mul(in_features)
        .ok_or_else(|| GpuError::Encode("ggml f32_to_f16 element count overflow".into()))?;
    let count4 = total_elems / 4;
    let count4_u32 = u32::try_from(count4)
        .map_err(|_| GpuError::Encode("ggml f32_to_f16 count4 exceeds u32".into()))?;
    let req_f32 = total_elems
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode("ggml f32_to_f16 f32 size overflow".into()))?;
    let req_f16 = total_elems
        .checked_mul(size_of::<u16>())
        .ok_or_else(|| GpuError::Encode("ggml f32_to_f16 f16 size overflow".into()))?;

    if !x_f32.span.start.is_multiple_of(size_of::<[f32; 4]>()) || x_f32.len() < req_f32 {
        return Err(GpuError::Encode(format!(
            "ggml f32_to_f16 x_f32 invalid (len={}, offset={}, needed={req_f32})",
            x_f32.len(),
            x_f32.span.start
        )));
    }
    if !x_half.span.start.is_multiple_of(size_of::<[u16; 8]>()) || x_half.len() < req_f16 {
        return Err(GpuError::Encode(format!(
            "ggml f32_to_f16 x_half invalid (len={}, offset={}, needed={req_f16})",
            x_half.len(),
            x_half.span.start
        )));
    }

    encoder.bind(0, x_f32);
    encoder.bind(1, x_half);
    encoder.set_u32(2, count4_u32);
    let groups = count4.div_ceil(GGML_F32_TO_F16_LANES * 2);
    encoder.dispatch_threadgroups(MMA_F32_TO_F16_KERNEL, groups, 1, GGML_F32_TO_F16_LANES)
}

/// Dequantize one 64-column-aligned `N`-panel `[start_row .. start_row + n_panel, in_features]`
/// of a `Q8_0` or `Q5_K` weight matrix into column-tiled `[n_panel / 64, in_features, 64]`
/// FP16 tiles consumed directly by [`F16_MATMUL_MMA_TILED_KERNEL`].
pub fn encode_ggml_dequant_f16_panel(
    encoder: &Encoder<'_>,
    weight: GgmlWeight<'_>,
    n_panel: usize,
    in_features: usize,
    start_row: usize,
    out_tiled: &Buffer,
) -> Result<(), GpuError> {
    if n_panel == 0 || !n_panel.is_multiple_of(GGML_TILE_COLS) || n_panel > GGML_MAX_PANEL_COLS {
        return Err(GpuError::Encode(format!(
            "ggml_dequant_f16_panel requires 64-aligned 0 < n_panel <= {GGML_MAX_PANEL_COLS}, got {n_panel}"
        )));
    }
    let total_rows = start_row
        .checked_add(n_panel)
        .ok_or_else(|| GpuError::Encode("ggml_dequant_f16_panel row range overflow".into()))?;
    weight.validate_bounds(total_rows, in_features)?;

    let req_out = n_panel
        .checked_mul(in_features)
        .and_then(|e| e.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("ggml_dequant_f16_panel out_tiled overflow".into()))?;
    if !out_tiled.span.start.is_multiple_of(size_of::<[u16; 8]>()) || out_tiled.len() < req_out {
        return Err(GpuError::Encode(format!(
            "ggml_dequant_f16_panel out_tiled invalid (len={}, offset={}, needed={req_out})",
            out_tiled.len(),
            out_tiled.span.start
        )));
    }

    let (byte_offset_lo, byte_offset_hi) = split_u64(weight.byte_offset);
    let params = GgmlDequantParams {
        byte_offset_lo,
        byte_offset_hi,
        n_panel: u32::try_from(n_panel)
            .map_err(|_| GpuError::Encode("ggml_dequant_f16_panel n_panel exceeds u32".into()))?,
        k: u32::try_from(in_features)
            .map_err(|_| GpuError::Encode("ggml_dequant_f16_panel k exceeds u32".into()))?,
        start_row: u32::try_from(start_row)
            .map_err(|_| GpuError::Encode("ggml_dequant_f16_panel start_row exceeds u32".into()))?,
        reserved0: 0,
        reserved1: 0,
        reserved2: 0,
    };

    encoder.bind(0, weight.buffer);
    encoder.bind(1, out_tiled);
    encoder.set_bytes(2, params.as_bytes());

    let (kernel, grid_y) = match weight.format {
        GgmlWeightFormat::Q8_0 => (
            GGML_Q8_0_DEQUANT_F16_TILED_KERNEL,
            in_features / GGML_Q8_0_BLOCK_ELEMS,
        ),
        GgmlWeightFormat::Q5K => (GGML_Q5_K_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Q6K => (GGML_Q6_K_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Q4K => (GGML_Q4_K_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Iq4Xs => (GGML_IQ4_XS_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Iq4Nl => (
            GGML_IQ4_NL_DEQUANT_F16_TILED_KERNEL,
            in_features / GGML_IQ4_NL_BLOCK_ELEMS,
        ),
        GgmlWeightFormat::Iq3S => (GGML_IQ3_S_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Q2_0 => (
            GGML_Q2_0_DEQUANT_F16_TILED_KERNEL,
            in_features / GGML_Q2_0_BLOCK_ELEMS,
        ),
        GgmlWeightFormat::Iq3Xxs => (GGML_IQ3_XXS_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Iq2S => (GGML_IQ2_S_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Iq2Xs => (GGML_IQ2_XS_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Iq2Xxs => (GGML_IQ2_XXS_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Iq1M => (GGML_IQ1_M_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Iq1S => (GGML_IQ1_S_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Q2K => (GGML_Q2_K_DEQUANT_F16_TILED_KERNEL, in_features / 64),
        GgmlWeightFormat::Q3K => (GGML_Q3_K_DEQUANT_F16_TILED_KERNEL, in_features / 64),
    };
    encoder.dispatch_threadgroups(kernel, n_panel / GGML_TILE_COLS, grid_y, GGML_DEQUANT_LANES)
}

struct TiledPanelShape {
    rows: usize,
    panel_cols: usize,
    in_features: usize,
    out_stride: usize,
}

fn encode_f16_matmul_mma_tiled_panel(
    encoder: &Encoder<'_>,
    panel: TiledPanelShape,
    x_half: &Buffer,
    w_tiled: &Buffer,
    out_panel: &Buffer,
) -> Result<(), GpuError> {
    let TiledPanelShape {
        rows,
        panel_cols,
        in_features,
        out_stride,
    } = panel;
    if rows == 0
        || panel_cols == 0
        || !panel_cols.is_multiple_of(GGML_TILE_COLS)
        || in_features == 0
        || !in_features.is_multiple_of(32)
    {
        return Err(GpuError::Encode(format!(
            "f16_matmul_mma_tiled_panel invalid shape (rows={rows}, panel_cols={panel_cols}, k={in_features})"
        )));
    }
    let req_x = rows
        .checked_mul(in_features)
        .and_then(|e| e.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("f16_matmul_mma_tiled_panel x_half overflow".into()))?;
    let req_w = panel_cols
        .checked_mul(in_features)
        .and_then(|e| e.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("f16_matmul_mma_tiled_panel w_tiled overflow".into()))?;
    let req_out = (rows - 1)
        .checked_mul(out_stride)
        .and_then(|e| e.checked_add(panel_cols))
        .and_then(|e| e.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("f16_matmul_mma_tiled_panel out overflow".into()))?;
    let out_align = if out_stride.is_multiple_of(2) {
        size_of::<[f32; 2]>()
    } else {
        size_of::<f32>()
    };
    for (buf, align, needed, label) in [
        (x_half, size_of::<[u16; 8]>(), req_x, "x_half"),
        (w_tiled, size_of::<[u16; 8]>(), req_w, "w_tiled"),
        (out_panel, out_align, req_out, "out_panel"),
    ] {
        if !buf.span.start.is_multiple_of(align) || buf.len() < needed {
            return Err(GpuError::Encode(format!(
                "f16_matmul_mma_tiled_panel {label} invalid (len={}, offset={}, needed={needed})",
                buf.len(),
                buf.span.start
            )));
        }
    }
    let dims_w = if out_stride == panel_cols {
        0u32
    } else {
        u32::try_from(out_stride)
            .map_err(|_| GpuError::Encode("f16_matmul_mma_tiled_panel stride exceeds u32".into()))?
    };
    encoder.bind(0, x_half);
    encoder.bind(1, w_tiled);
    encoder.bind(2, out_panel);
    encoder.set_u32x4(
        3,
        [rows as u32, panel_cols as u32, in_features as u32, dims_w],
    );
    encoder.dispatch_threadgroups(
        F16_MATMUL_MMA_TILED_KERNEL,
        panel_cols / GGML_TILE_COLS,
        rows.div_ceil(GGML_TILE_COLS),
        Q4_HALF_MMA_WIDE_LANES,
    )
}

fn encode_ggml_direct_kernel(
    encoder: &Encoder<'_>,
    kernel: &'static str,
    x_buf: &Buffer,
    weight: GgmlWeight<'_>,
    out_buf: &Buffer,
    params: GgmlLinearParams,
    dispatch: (usize, usize, usize),
) -> Result<(), GpuError> {
    let (grid_x, grid_y, threads) = dispatch;
    encoder.bind(0, x_buf);
    encoder.bind(1, weight.buffer);
    encoder.bind(2, out_buf);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(kernel, grid_x, grid_y, threads)
}

fn validate_out_buffer(out_f32: &Buffer, rows: usize, out_features: usize) -> Result<(), GpuError> {
    let req_out = rows
        .checked_mul(out_features)
        .and_then(|e| e.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("ggml linear out byte size overflow".into()))?;
    let out_align = if out_features.is_multiple_of(2) {
        size_of::<[f32; 2]>()
    } else {
        size_of::<f32>()
    };
    if !out_f32.span.start.is_multiple_of(out_align) || out_f32.len() < req_out {
        return Err(GpuError::Encode(format!(
            "ggml linear out buffer invalid (len={}, offset={}, align={out_align}, needed={req_out})",
            out_f32.len(),
            out_f32.span.start
        )));
    }
    Ok(())
}

/// Encode an Apple10+ Metal 4 single-pass `matmul2d` GGML dense linear
/// projection on pre-converted FP16 activations `x_half` (`[rows, in_features]`)
/// into FP32 `out_f32`, with explicit weight `start_row`, `out_stride`, and
/// `BM ∈ {16, 32, 64}` tile selection.
///
/// Uses a `4 KiB` (`64 × 32` `half`) `w_tile` in TG SRAM and direct hardware
/// `dextents<int32_t, 2>(32, tile_rows)` activation DMA (eliminating the
/// `<= 160 MiB` two-pass `w_tiled_scratch` round-trip on Apple10+).
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_linear_tensor_f16(
    encoder: &Encoder<'_>,
    shape: GgmlLinearShape,
    x_half: &Buffer,
    weight: GgmlWeight<'_>,
    out_f32: &Buffer,
    start_row: usize,
    out_stride: usize,
    tile_m: GgmlTensorTileM,
) -> Result<GgmlLinearBackend, GpuError> {
    if !encoder.supports_ggml_linear_tensor() {
        return Err(GpuError::Encode(
            "encode_ggml_linear_tensor_f16 requires Apple10+ Metal 4 nn_ggml_linear_tensor support"
                .into(),
        ));
    }
    let shape = GgmlLinearShape::new(
        weight.format,
        shape.rows,
        shape.out_features,
        shape.in_features,
    )?;
    let total_w_rows = start_row
        .checked_add(shape.out_features)
        .ok_or_else(|| GpuError::Encode("ggml linear tensor start_row overflow".into()))?;
    weight.validate_bounds(total_w_rows, shape.in_features)?;

    let effective_stride = if out_stride == 0 {
        shape.out_features
    } else {
        if out_stride < shape.out_features {
            return Err(GpuError::Encode(format!(
                "ggml linear tensor out_stride ({out_stride}) < out_features ({})",
                shape.out_features
            )));
        }
        out_stride
    };
    let req_out = (shape.rows - 1)
        .checked_mul(effective_stride)
        .and_then(|e| e.checked_add(shape.out_features))
        .and_then(|e| e.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("ggml linear tensor out byte size overflow".into()))?;
    let out_align = if effective_stride.is_multiple_of(2) {
        size_of::<[f32; 2]>()
    } else {
        size_of::<f32>()
    };
    if !out_f32.span.start.is_multiple_of(out_align) || out_f32.len() < req_out {
        return Err(GpuError::Encode(format!(
            "ggml linear tensor out buffer invalid (len={}, offset={}, align={out_align}, needed={req_out})",
            out_f32.len(),
            out_f32.span.start
        )));
    }

    let req_x_half = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|e| e.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("ggml linear tensor x_half size overflow".into()))?;
    if !x_half.span.start.is_multiple_of(size_of::<[u16; 8]>()) || x_half.len() < req_x_half {
        return Err(GpuError::Encode(format!(
            "ggml linear tensor x_half invalid (len={}, offset={}, needed={req_x_half})",
            x_half.len(),
            x_half.span.start
        )));
    }

    let (byte_offset_lo, byte_offset_hi) = split_u64(weight.byte_offset);
    let params = GgmlLinearParams {
        byte_offset_lo,
        byte_offset_hi,
        rows: u32::try_from(shape.rows)
            .map_err(|_| GpuError::Encode("ggml linear tensor rows exceeds u32".into()))?,
        out_features: u32::try_from(shape.out_features)
            .map_err(|_| GpuError::Encode("ggml linear tensor out_features exceeds u32".into()))?,
        in_features: u32::try_from(shape.in_features)
            .map_err(|_| GpuError::Encode("ggml linear tensor in_features exceeds u32".into()))?,
        start_row: u32::try_from(start_row)
            .map_err(|_| GpuError::Encode("ggml linear tensor start_row exceeds u32".into()))?,
        out_stride: u32::try_from(effective_stride)
            .map_err(|_| GpuError::Encode("ggml linear tensor out_stride exceeds u32".into()))?,
        reserved0: 0,
    };

    let (kernel, backend) = match (weight.format, tile_m) {
        (GgmlWeightFormat::Q8_0, GgmlTensorTileM::M16) => (
            GGML_Q8_0_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Q8_0TensorM16,
        ),
        (GgmlWeightFormat::Q8_0, GgmlTensorTileM::M32) => (
            GGML_Q8_0_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Q8_0TensorM32,
        ),
        (GgmlWeightFormat::Q8_0, GgmlTensorTileM::M64) => (
            GGML_Q8_0_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Q8_0TensorM64,
        ),
        (GgmlWeightFormat::Q5K, GgmlTensorTileM::M16) => (
            GGML_Q5_K_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Q5KTensorM16,
        ),
        (GgmlWeightFormat::Q5K, GgmlTensorTileM::M32) => (
            GGML_Q5_K_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Q5KTensorM32,
        ),
        (GgmlWeightFormat::Q5K, GgmlTensorTileM::M64) => (
            GGML_Q5_K_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Q5KTensorM64,
        ),
        (GgmlWeightFormat::Q6K, GgmlTensorTileM::M16) => (
            GGML_Q6_K_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Q6KTensorM16,
        ),
        (GgmlWeightFormat::Q6K, GgmlTensorTileM::M32) => (
            GGML_Q6_K_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Q6KTensorM32,
        ),
        (GgmlWeightFormat::Q6K, GgmlTensorTileM::M64) => (
            GGML_Q6_K_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Q6KTensorM64,
        ),
        (GgmlWeightFormat::Q4K, GgmlTensorTileM::M16) => (
            GGML_Q4_K_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Q4KTensorM16,
        ),
        (GgmlWeightFormat::Q4K, GgmlTensorTileM::M32) => (
            GGML_Q4_K_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Q4KTensorM32,
        ),
        (GgmlWeightFormat::Q4K, GgmlTensorTileM::M64) => (
            GGML_Q4_K_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Q4KTensorM64,
        ),
        (GgmlWeightFormat::Iq4Xs, GgmlTensorTileM::M16) => (
            GGML_IQ4_XS_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Iq4XsTensorM16,
        ),
        (GgmlWeightFormat::Iq4Xs, GgmlTensorTileM::M32) => (
            GGML_IQ4_XS_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Iq4XsTensorM32,
        ),
        (GgmlWeightFormat::Iq4Xs, GgmlTensorTileM::M64) => (
            GGML_IQ4_XS_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Iq4XsTensorM64,
        ),
        (GgmlWeightFormat::Iq4Nl, GgmlTensorTileM::M16) => (
            GGML_IQ4_NL_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Iq4NlTensorM16,
        ),
        (GgmlWeightFormat::Iq4Nl, GgmlTensorTileM::M32) => (
            GGML_IQ4_NL_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Iq4NlTensorM32,
        ),
        (GgmlWeightFormat::Iq4Nl, GgmlTensorTileM::M64) => (
            GGML_IQ4_NL_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Iq4NlTensorM64,
        ),
        (GgmlWeightFormat::Iq3S, GgmlTensorTileM::M16) => (
            GGML_IQ3_S_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Iq3STensorM16,
        ),
        (GgmlWeightFormat::Iq3S, GgmlTensorTileM::M32) => (
            GGML_IQ3_S_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Iq3STensorM32,
        ),
        (GgmlWeightFormat::Iq3S, GgmlTensorTileM::M64) => (
            GGML_IQ3_S_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Iq3STensorM64,
        ),
        (GgmlWeightFormat::Q2_0, GgmlTensorTileM::M16) => (
            GGML_Q2_0_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Q2_0TensorM16,
        ),
        (GgmlWeightFormat::Q2_0, GgmlTensorTileM::M32) => (
            GGML_Q2_0_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Q2_0TensorM32,
        ),
        (GgmlWeightFormat::Q2_0, GgmlTensorTileM::M64) => (
            GGML_Q2_0_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Q2_0TensorM64,
        ),
        (GgmlWeightFormat::Iq3Xxs, GgmlTensorTileM::M16) => (
            GGML_IQ3_XXS_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Iq3XxsTensorM16,
        ),
        (GgmlWeightFormat::Iq3Xxs, GgmlTensorTileM::M32) => (
            GGML_IQ3_XXS_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Iq3XxsTensorM32,
        ),
        (GgmlWeightFormat::Iq3Xxs, GgmlTensorTileM::M64) => (
            GGML_IQ3_XXS_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Iq3XxsTensorM64,
        ),
        (GgmlWeightFormat::Iq2S, GgmlTensorTileM::M16) => (
            GGML_IQ2_S_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Iq2STensorM16,
        ),
        (GgmlWeightFormat::Iq2S, GgmlTensorTileM::M32) => (
            GGML_IQ2_S_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Iq2STensorM32,
        ),
        (GgmlWeightFormat::Iq2S, GgmlTensorTileM::M64) => (
            GGML_IQ2_S_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Iq2STensorM64,
        ),
        (GgmlWeightFormat::Iq2Xs, GgmlTensorTileM::M16) => (
            GGML_IQ2_XS_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Iq2XsTensorM16,
        ),
        (GgmlWeightFormat::Iq2Xs, GgmlTensorTileM::M32) => (
            GGML_IQ2_XS_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Iq2XsTensorM32,
        ),
        (GgmlWeightFormat::Iq2Xs, GgmlTensorTileM::M64) => (
            GGML_IQ2_XS_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Iq2XsTensorM64,
        ),
        (GgmlWeightFormat::Iq2Xxs, GgmlTensorTileM::M16) => (
            GGML_IQ2_XXS_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Iq2XxsTensorM16,
        ),
        (GgmlWeightFormat::Iq2Xxs, GgmlTensorTileM::M32) => (
            GGML_IQ2_XXS_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Iq2XxsTensorM32,
        ),
        (GgmlWeightFormat::Iq2Xxs, GgmlTensorTileM::M64) => (
            GGML_IQ2_XXS_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Iq2XxsTensorM64,
        ),
        (GgmlWeightFormat::Iq1M, GgmlTensorTileM::M16) => (
            GGML_IQ1_M_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Iq1MTensorM16,
        ),
        (GgmlWeightFormat::Iq1M, GgmlTensorTileM::M32) => (
            GGML_IQ1_M_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Iq1MTensorM32,
        ),
        (GgmlWeightFormat::Iq1M, GgmlTensorTileM::M64) => (
            GGML_IQ1_M_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Iq1MTensorM64,
        ),
        (GgmlWeightFormat::Iq1S, GgmlTensorTileM::M16) => (
            GGML_IQ1_S_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Iq1STensorM16,
        ),
        (GgmlWeightFormat::Iq1S, GgmlTensorTileM::M32) => (
            GGML_IQ1_S_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Iq1STensorM32,
        ),
        (GgmlWeightFormat::Iq1S, GgmlTensorTileM::M64) => (
            GGML_IQ1_S_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Iq1STensorM64,
        ),
        (GgmlWeightFormat::Q2K, GgmlTensorTileM::M16) => (
            GGML_Q2_K_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Q2KTensorM16,
        ),
        (GgmlWeightFormat::Q2K, GgmlTensorTileM::M32) => (
            GGML_Q2_K_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Q2KTensorM32,
        ),
        (GgmlWeightFormat::Q2K, GgmlTensorTileM::M64) => (
            GGML_Q2_K_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Q2KTensorM64,
        ),
        (GgmlWeightFormat::Q3K, GgmlTensorTileM::M16) => (
            GGML_Q3_K_F16_MATMUL_TENSOR_M16_KERNEL,
            GgmlLinearBackend::Q3KTensorM16,
        ),
        (GgmlWeightFormat::Q3K, GgmlTensorTileM::M32) => (
            GGML_Q3_K_F16_MATMUL_TENSOR_M32_KERNEL,
            GgmlLinearBackend::Q3KTensorM32,
        ),
        (GgmlWeightFormat::Q3K, GgmlTensorTileM::M64) => (
            GGML_Q3_K_F16_MATMUL_TENSOR_M64_KERNEL,
            GgmlLinearBackend::Q3KTensorM64,
        ),
    };

    encode_ggml_direct_kernel(
        encoder,
        kernel,
        x_half,
        weight,
        out_f32,
        params,
        (
            shape.out_features.div_ceil(GGML_TILE_COLS),
            shape.rows.div_ceil(tile_m.tile_rows()),
            GGML_TENSOR_LANES,
        ),
    )?;
    Ok(backend)
}

/// Encode a GGML dense linear projection on pre-converted FP16 activations
/// `x_half` (`[rows, in_features]`) into FP32 `out_f32` (`[rows, out_features]`).
///
/// Automatically selects:
/// - `rows >= 9` + `encoder.supports_ggml_linear_tensor()` (Apple10+ Metal 4) ->
///   single-pass `4 KiB` `w_tile` `matmul2d` (`ggml_{q8_0,q5_k}_f16_matmul_tensor_m{16,32,64}`),
///   bypassing the two-pass `w_tiled_scratch` DRAM round-trip.
/// - `rows >= 320` + `supports_f16_matmul_mma_tiled()` + `w_tiled_scratch`
///   capable of `>= 64` columns (Apple7–Apple9) -> `N`-paneled (`<= 16,384` cols,
///   `<= 160 MiB`) `ggml_*_dequant_f16_tiled` + `f16_matmul_mma_tiled` across full
///   64-col panels, plus direct `_m64` for any remaining `< 64` unaligned tail cols.
/// - `rows >= 9` (or unaligned / no tiled scratch on Apple7–Apple9) -> direct `64x64x32` HMMA (`_m64`).
/// - `1 <= rows <= 8` -> small-batch skinny HMMA (`_r8`).
pub fn encode_ggml_linear_f16(
    encoder: &Encoder<'_>,
    shape: GgmlLinearShape,
    x_half: &Buffer,
    weight: GgmlWeight<'_>,
    out_f32: &Buffer,
    w_tiled_scratch: Option<&Buffer>,
) -> Result<GgmlLinearBackend, GpuError> {
    if shape.rows >= 9 && encoder.supports_ggml_linear_tensor() {
        return encode_ggml_linear_tensor_f16(
            encoder,
            shape,
            x_half,
            weight,
            out_f32,
            0,
            shape.out_features,
            GgmlTensorTileM::for_rows(shape.rows),
        );
    }
    encode_ggml_linear_f16_metal3(encoder, shape, x_half, weight, out_f32, w_tiled_scratch)
}

/// Encode a GGML dense linear projection on pre-converted FP16 activations
/// using the universal Metal 3.1 kernels (`_r8`, `_m64`, and `N`-paneled
/// `dequant_f16_tiled` + `f16_matmul_mma_tiled`).
///
/// Exposed for Apple7–Apple9 fallback and same-process Apple10 Roofline
/// benchmarking against [`encode_ggml_linear_tensor_f16`].
pub fn encode_ggml_linear_f16_metal3(
    encoder: &Encoder<'_>,
    shape: GgmlLinearShape,
    x_half: &Buffer,
    weight: GgmlWeight<'_>,
    out_f32: &Buffer,
    w_tiled_scratch: Option<&Buffer>,
) -> Result<GgmlLinearBackend, GpuError> {
    let shape = GgmlLinearShape::new(
        weight.format,
        shape.rows,
        shape.out_features,
        shape.in_features,
    )?;
    weight.validate_bounds(shape.out_features, shape.in_features)?;
    validate_out_buffer(out_f32, shape.rows, shape.out_features)?;

    let req_x_half = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|e| e.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("ggml linear x_half size overflow".into()))?;
    if !x_half.span.start.is_multiple_of(size_of::<[u16; 8]>()) || x_half.len() < req_x_half {
        return Err(GpuError::Encode(format!(
            "ggml linear x_half invalid (len={}, offset={}, needed={req_x_half})",
            x_half.len(),
            x_half.span.start
        )));
    }

    let (byte_offset_lo, byte_offset_hi) = split_u64(weight.byte_offset);
    let rows_u32 = u32::try_from(shape.rows)
        .map_err(|_| GpuError::Encode("ggml linear rows exceeds u32".into()))?;
    let out_u32 = u32::try_from(shape.out_features)
        .map_err(|_| GpuError::Encode("ggml linear out_features exceeds u32".into()))?;
    let in_u32 = u32::try_from(shape.in_features)
        .map_err(|_| GpuError::Encode("ggml linear in_features exceeds u32".into()))?;

    // Wide-M (`M >= 320`): N-paneled transient FP16 dequant -> `f16_matmul_mma_tiled`.
    if shape.rows >= GGML_TILED_DEQUANT_MIN_ROWS && encoder.supports_f16_matmul_mma_tiled() {
        if let Some(w_tiled) = w_tiled_scratch {
            let panel_cols = ggml_panel_cols(shape.out_features, shape.in_features, w_tiled.len());
            if panel_cols >= GGML_TILE_COLS {
                let aligned_n = (shape.out_features / GGML_TILE_COLS) * GGML_TILE_COLS;
                let tail_n = shape.out_features - aligned_n;

                let mut start_row = 0usize;
                while start_row < aligned_n {
                    let this_panel = (aligned_n - start_row).min(panel_cols);
                    encode_ggml_dequant_f16_panel(
                        encoder,
                        weight,
                        this_panel,
                        shape.in_features,
                        start_row,
                        w_tiled,
                    )?;
                    encoder.memory_barrier_buffers();
                    let byte_off = start_row * size_of::<f32>();
                    let out_panel = out_f32.byte_slice(byte_off, out_f32.len() - byte_off)?;
                    encode_f16_matmul_mma_tiled_panel(
                        encoder,
                        TiledPanelShape {
                            rows: shape.rows,
                            panel_cols: this_panel,
                            in_features: shape.in_features,
                            out_stride: shape.out_features,
                        },
                        x_half,
                        w_tiled,
                        &out_panel,
                    )?;
                    if start_row + this_panel < aligned_n {
                        encoder.memory_barrier_buffers();
                    }
                    start_row += this_panel;
                }

                if tail_n > 0 {
                    let byte_off = aligned_n * size_of::<f32>();
                    let out_tail = out_f32.byte_slice(byte_off, out_f32.len() - byte_off)?;
                    let tail_params = GgmlLinearParams {
                        byte_offset_lo,
                        byte_offset_hi,
                        rows: rows_u32,
                        out_features: tail_n as u32,
                        in_features: in_u32,
                        start_row: aligned_n as u32,
                        out_stride: out_u32,
                        reserved0: 0,
                    };
                    let m64_kernel = match weight.format {
                        GgmlWeightFormat::Q8_0 => GGML_Q8_0_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Q5K => GGML_Q5_K_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Q6K => GGML_Q6_K_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Q4K => GGML_Q4_K_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Iq4Xs => GGML_IQ4_XS_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Iq4Nl => GGML_IQ4_NL_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Iq3S => GGML_IQ3_S_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Q2_0 => GGML_Q2_0_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Iq3Xxs => GGML_IQ3_XXS_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Iq2S => GGML_IQ2_S_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Iq2Xs => GGML_IQ2_XS_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Iq2Xxs => GGML_IQ2_XXS_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Iq1M => GGML_IQ1_M_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Iq1S => GGML_IQ1_S_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Q2K => GGML_Q2_K_F16_MATMUL_M64_KERNEL,
                        GgmlWeightFormat::Q3K => GGML_Q3_K_F16_MATMUL_M64_KERNEL,
                    };
                    encode_ggml_direct_kernel(
                        encoder,
                        m64_kernel,
                        x_half,
                        weight,
                        &out_tail,
                        tail_params,
                        (
                            tail_n.div_ceil(GGML_TILE_COLS),
                            shape.rows.div_ceil(GGML_TILE_COLS),
                            GGML_M64_LANES,
                        ),
                    )?;
                }

                return Ok(match weight.format {
                    GgmlWeightFormat::Q8_0 => GgmlLinearBackend::Q8_0TiledF16,
                    GgmlWeightFormat::Q5K => GgmlLinearBackend::Q5KTiledF16,
                    GgmlWeightFormat::Q6K => GgmlLinearBackend::Q6KTiledF16,
                    GgmlWeightFormat::Q4K => GgmlLinearBackend::Q4KTiledF16,
                    GgmlWeightFormat::Iq4Xs => GgmlLinearBackend::Iq4XsTiledF16,
                    GgmlWeightFormat::Iq4Nl => GgmlLinearBackend::Iq4NlTiledF16,
                    GgmlWeightFormat::Iq3S => GgmlLinearBackend::Iq3STiledF16,
                    GgmlWeightFormat::Q2_0 => GgmlLinearBackend::Q2_0TiledF16,
                    GgmlWeightFormat::Iq3Xxs => GgmlLinearBackend::Iq3XxsTiledF16,
                    GgmlWeightFormat::Iq2S => GgmlLinearBackend::Iq2STiledF16,
                    GgmlWeightFormat::Iq2Xs => GgmlLinearBackend::Iq2XsTiledF16,
                    GgmlWeightFormat::Iq2Xxs => GgmlLinearBackend::Iq2XxsTiledF16,
                    GgmlWeightFormat::Iq1M => GgmlLinearBackend::Iq1MTiledF16,
                    GgmlWeightFormat::Iq1S => GgmlLinearBackend::Iq1STiledF16,
                    GgmlWeightFormat::Q2K => GgmlLinearBackend::Q2KTiledF16,
                    GgmlWeightFormat::Q3K => GgmlLinearBackend::Q3KTiledF16,
                });
            }
        }
    }

    let params = GgmlLinearParams {
        byte_offset_lo,
        byte_offset_hi,
        rows: rows_u32,
        out_features: out_u32,
        in_features: in_u32,
        start_row: 0,
        out_stride: out_u32,
        reserved0: 0,
    };

    if shape.rows <= 8 {
        let (kernel, backend) = match weight.format {
            GgmlWeightFormat::Q8_0 => (
                GGML_Q8_0_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Q8_0SkinnyR8,
            ),
            GgmlWeightFormat::Q5K => (
                GGML_Q5_K_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Q5KSkinnyR8,
            ),
            GgmlWeightFormat::Q6K => (
                GGML_Q6_K_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Q6KSkinnyR8,
            ),
            GgmlWeightFormat::Q4K => (
                GGML_Q4_K_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Q4KSkinnyR8,
            ),
            GgmlWeightFormat::Iq4Xs => (
                GGML_IQ4_XS_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Iq4XsSkinnyR8,
            ),
            GgmlWeightFormat::Iq4Nl => (
                GGML_IQ4_NL_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Iq4NlSkinnyR8,
            ),
            GgmlWeightFormat::Iq3S => (
                GGML_IQ3_S_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Iq3SSkinnyR8,
            ),
            GgmlWeightFormat::Q2_0 => (
                GGML_Q2_0_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Q2_0SkinnyR8,
            ),
            GgmlWeightFormat::Iq3Xxs => (
                GGML_IQ3_XXS_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Iq3XxsSkinnyR8,
            ),
            GgmlWeightFormat::Iq2S => (
                GGML_IQ2_S_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Iq2SSkinnyR8,
            ),
            GgmlWeightFormat::Iq2Xs => (
                GGML_IQ2_XS_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Iq2XsSkinnyR8,
            ),
            GgmlWeightFormat::Iq2Xxs => (
                GGML_IQ2_XXS_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Iq2XxsSkinnyR8,
            ),
            GgmlWeightFormat::Iq1M => (
                GGML_IQ1_M_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Iq1MSkinnyR8,
            ),
            GgmlWeightFormat::Iq1S => (
                GGML_IQ1_S_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Iq1SSkinnyR8,
            ),
            GgmlWeightFormat::Q2K => (
                GGML_Q2_K_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Q2KSkinnyR8,
            ),
            GgmlWeightFormat::Q3K => (
                GGML_Q3_K_F16_SKINNY_R8_KERNEL,
                GgmlLinearBackend::Q3KSkinnyR8,
            ),
        };
        let col_tile = if weight.format.block_elems() == 256 {
            8
        } else {
            16
        };
        encode_ggml_direct_kernel(
            encoder,
            kernel,
            x_half,
            weight,
            out_f32,
            params,
            (
                shape.out_features.div_ceil(col_tile),
                shape.rows.div_ceil(8),
                GGML_SKINNY_LANES,
            ),
        )?;
        Ok(backend)
    } else {
        let (kernel, backend) = match weight.format {
            GgmlWeightFormat::Q8_0 => (
                GGML_Q8_0_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Q8_0MatmulM64,
            ),
            GgmlWeightFormat::Q5K => (
                GGML_Q5_K_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Q5KMatmulM64,
            ),
            GgmlWeightFormat::Q6K => (
                GGML_Q6_K_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Q6KMatmulM64,
            ),
            GgmlWeightFormat::Q4K => (
                GGML_Q4_K_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Q4KMatmulM64,
            ),
            GgmlWeightFormat::Iq4Xs => (
                GGML_IQ4_XS_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Iq4XsMatmulM64,
            ),
            GgmlWeightFormat::Iq4Nl => (
                GGML_IQ4_NL_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Iq4NlMatmulM64,
            ),
            GgmlWeightFormat::Iq3S => (
                GGML_IQ3_S_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Iq3SMatmulM64,
            ),
            GgmlWeightFormat::Q2_0 => (
                GGML_Q2_0_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Q2_0MatmulM64,
            ),
            GgmlWeightFormat::Iq3Xxs => (
                GGML_IQ3_XXS_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Iq3XxsMatmulM64,
            ),
            GgmlWeightFormat::Iq2S => (
                GGML_IQ2_S_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Iq2SMatmulM64,
            ),
            GgmlWeightFormat::Iq2Xs => (
                GGML_IQ2_XS_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Iq2XsMatmulM64,
            ),
            GgmlWeightFormat::Iq2Xxs => (
                GGML_IQ2_XXS_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Iq2XxsMatmulM64,
            ),
            GgmlWeightFormat::Iq1M => (
                GGML_IQ1_M_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Iq1MMatmulM64,
            ),
            GgmlWeightFormat::Iq1S => (
                GGML_IQ1_S_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Iq1SMatmulM64,
            ),
            GgmlWeightFormat::Q2K => (
                GGML_Q2_K_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Q2KMatmulM64,
            ),
            GgmlWeightFormat::Q3K => (
                GGML_Q3_K_F16_MATMUL_M64_KERNEL,
                GgmlLinearBackend::Q3KMatmulM64,
            ),
        };
        encode_ggml_direct_kernel(
            encoder,
            kernel,
            x_half,
            weight,
            out_f32,
            params,
            (
                shape.out_features.div_ceil(GGML_TILE_COLS),
                shape.rows.div_ceil(GGML_TILE_COLS),
                GGML_M64_LANES,
            ),
        )?;
        Ok(backend)
    }
}

/// Encode a GGML dense linear projection on FP32 activations `x_f32`
/// (`[rows, in_features]`) into FP32 `out_f32` (`[rows, out_features]`).
///
/// Dispatch regimes across all [`GgmlWeightFormat`] variants:
/// - `M == 1`: FP32 decode GEMV (`ggml_<fmt>_f32_gemv_r1`), zero scratch required.
/// - `2 <= M <= 4`:
///   - Small-block formats (`Q8_0`/`IQ4_NL`/`Q2_0`): FP32 weight-sharing `_r4`, zero scratch required.
///   - 256-elem super-blocks (`Q5_K`/`Q6_K`/`Q4_K`/`IQ4_XS`/`IQ3_S`): `mma_f32_to_f16` ->
///     weight-sharing skinny HMMA (`ggml_<fmt>_f16_skinny_r8`) whenever `scratch.x_half` is
///     provided, falling back gracefully to FP32 `_r1` (`grid.y = rows`) when `scratch.x_half`
///     is `None`.
/// - `5 <= M <= 8`: `mma_f32_to_f16` -> skinny HMMA (`ggml_<fmt>_f16_skinny_r8`).
/// - `9 <= M < 320` (or unaligned / no tiled scratch on Metal 3.1): `mma_f32_to_f16` ->
///   direct `64x64x32` HMMA (`ggml_<fmt>_f16_matmul_m64`), or Apple10+ Metal 4
///   `ggml_<fmt>_f16_matmul_tensor_m{16,32,64}` (`M >= 9`).
/// - `M >= 320` on Metal 3.1 (with `supports_f16_matmul_mma_tiled()` and `w_tiled` scratch):
///   `mma_f32_to_f16` -> `N`-paneled `ggml_<fmt>_dequant_f16_tiled` ->
///   `f16_matmul_mma_tiled` (with automatic `_m64` tail for `N % 64 != 0`).
pub fn encode_ggml_linear(
    encoder: &Encoder<'_>,
    shape: GgmlLinearShape,
    x_f32: &Buffer,
    weight: GgmlWeight<'_>,
    out_f32: &Buffer,
    scratch: GgmlLinearScratch<'_>,
) -> Result<GgmlLinearBackend, GpuError> {
    let shape = GgmlLinearShape::new(
        weight.format,
        shape.rows,
        shape.out_features,
        shape.in_features,
    )?;
    weight.validate_bounds(shape.out_features, shape.in_features)?;
    validate_out_buffer(out_f32, shape.rows, shape.out_features)?;

    let req_x_f32 = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|e| e.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("ggml linear x_f32 size overflow".into()))?;
    if !x_f32.span.start.is_multiple_of(size_of::<[f32; 4]>()) || x_f32.len() < req_x_f32 {
        return Err(GpuError::Encode(format!(
            "ggml linear x_f32 invalid (len={}, offset={}, needed={req_x_f32})",
            x_f32.len(),
            x_f32.span.start
        )));
    }

    let is_small_block = matches!(
        weight.format,
        GgmlWeightFormat::Q8_0 | GgmlWeightFormat::Iq4Nl | GgmlWeightFormat::Q2_0
    );
    let use_f32_gemv =
        shape.rows == 1 || (shape.rows <= 4 && (is_small_block || scratch.x_half.is_none()));

    if use_f32_gemv {
        let (byte_offset_lo, byte_offset_hi) = split_u64(weight.byte_offset);
        let params = GgmlLinearParams {
            byte_offset_lo,
            byte_offset_hi,
            rows: shape.rows as u32,
            out_features: u32::try_from(shape.out_features)
                .map_err(|_| GpuError::Encode("ggml linear out_features exceeds u32".into()))?,
            in_features: u32::try_from(shape.in_features)
                .map_err(|_| GpuError::Encode("ggml linear in_features exceeds u32".into()))?,
            start_row: 0,
            out_stride: shape.out_features as u32,
            reserved0: 0,
        };
        let (kernel, backend, cols_per_tg, grid_y) = match (weight.format, shape.rows) {
            (GgmlWeightFormat::Q8_0, 1) => (
                GGML_Q8_0_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q8_0GemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Q8_0, _) => (
                GGML_Q8_0_F32_GEMV_R4_KERNEL,
                GgmlLinearBackend::Q8_0GemvR4,
                8,
                1,
            ),
            (GgmlWeightFormat::Q5K, 1) => (
                GGML_Q5_K_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q5KGemvR1,
                16,
                1,
            ),
            // Graceful FP32 fallback when `2 <= rows <= 4` without `scratch.x_half`.
            (GgmlWeightFormat::Q5K, _) => (
                GGML_Q5_K_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q5KGemvR4,
                16,
                shape.rows,
            ),
            // 256-elem super-block formats (`Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ3_S`)
            // use Option 1A coalesced `skinny_r8` when `x_half` is available; on the
            // `x_half: None` fallback path (`2 <= rows <= 4`), keep the low-VGPR `_r1`
            // schedule across `grid.y = shape.rows` (tagged `*GemvR4` in the matrix).
            (GgmlWeightFormat::Q6K, 1) => (
                GGML_Q6_K_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q6KGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Q6K, _) => (
                GGML_Q6_K_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q6KGemvR4,
                8,
                shape.rows,
            ),
            (GgmlWeightFormat::Q4K, 1) => (
                GGML_Q4_K_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q4KGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Q4K, _) => (
                GGML_Q4_K_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q4KGemvR4,
                8,
                shape.rows,
            ),
            (GgmlWeightFormat::Iq4Xs, 1) => (
                GGML_IQ4_XS_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq4XsGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Iq4Xs, _) => (
                GGML_IQ4_XS_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq4XsGemvR4,
                8,
                shape.rows,
            ),
            (GgmlWeightFormat::Iq4Nl, 1) => (
                GGML_IQ4_NL_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq4NlGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Iq4Nl, _) => (
                GGML_IQ4_NL_F32_GEMV_R4_KERNEL,
                GgmlLinearBackend::Iq4NlGemvR4,
                8,
                1,
            ),
            (GgmlWeightFormat::Iq3S, 1) => (
                GGML_IQ3_S_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq3SGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Iq3S, _) => (
                GGML_IQ3_S_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq3SGemvR4,
                8,
                shape.rows,
            ),
            (GgmlWeightFormat::Q2_0, 1) => (
                GGML_Q2_0_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q2_0GemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Q2_0, _) => (
                GGML_Q2_0_F32_GEMV_R4_KERNEL,
                GgmlLinearBackend::Q2_0GemvR4,
                8,
                1,
            ),
            (GgmlWeightFormat::Iq3Xxs, 1) => (
                GGML_IQ3_XXS_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq3XxsGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Iq3Xxs, _) => (
                GGML_IQ3_XXS_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq3XxsGemvR4,
                8,
                shape.rows,
            ),
            (GgmlWeightFormat::Iq2S, 1) => (
                GGML_IQ2_S_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq2SGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Iq2S, _) => (
                GGML_IQ2_S_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq2SGemvR4,
                8,
                shape.rows,
            ),
            (GgmlWeightFormat::Iq2Xs, 1) => (
                GGML_IQ2_XS_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq2XsGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Iq2Xs, _) => (
                GGML_IQ2_XS_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq2XsGemvR4,
                8,
                shape.rows,
            ),
            (GgmlWeightFormat::Iq2Xxs, 1) => (
                GGML_IQ2_XXS_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq2XxsGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Iq2Xxs, _) => (
                GGML_IQ2_XXS_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq2XxsGemvR4,
                8,
                shape.rows,
            ),
            (GgmlWeightFormat::Iq1M, 1) => (
                GGML_IQ1_M_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq1MGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Iq1M, _) => (
                GGML_IQ1_M_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq1MGemvR4,
                8,
                shape.rows,
            ),
            (GgmlWeightFormat::Iq1S, 1) => (
                GGML_IQ1_S_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq1SGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Iq1S, _) => (
                GGML_IQ1_S_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Iq1SGemvR4,
                8,
                shape.rows,
            ),
            (GgmlWeightFormat::Q2K, 1) => (
                GGML_Q2_K_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q2KGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Q2K, _) => (
                GGML_Q2_K_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q2KGemvR4,
                8,
                shape.rows,
            ),
            (GgmlWeightFormat::Q3K, 1) => (
                GGML_Q3_K_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q3KGemvR1,
                8,
                1,
            ),
            (GgmlWeightFormat::Q3K, _) => (
                GGML_Q3_K_F32_GEMV_R1_KERNEL,
                GgmlLinearBackend::Q3KGemvR4,
                8,
                shape.rows,
            ),
        };
        encode_ggml_direct_kernel(
            encoder,
            kernel,
            x_f32,
            weight,
            out_f32,
            params,
            (
                shape.out_features.div_ceil(cols_per_tg),
                grid_y,
                GGML_GEMV_LANES,
            ),
        )?;
        return Ok(backend);
    }

    let x_half = scratch.x_half.ok_or_else(|| {
        GpuError::Encode("ggml linear with rows >= 5 requires scratch.x_half buffer".into())
    })?;
    encode_ggml_f32_to_f16(encoder, shape.rows, shape.in_features, x_f32, x_half)?;
    encoder.memory_barrier_buffers();
    encode_ggml_linear_f16(encoder, shape, x_half, weight, out_f32, scratch.w_tiled)
}

/// Format tag matching `enum GgmlSbFmt` in `nn_ggml_linear.metal` for the 4
/// fast-path mixed-format 256-elem super-block formats (`Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`).
const fn sb256_mixed_fmt_id(format: GgmlWeightFormat) -> Option<u32> {
    match format {
        GgmlWeightFormat::Q5K => Some(0),
        GgmlWeightFormat::Q6K => Some(1),
        GgmlWeightFormat::Q4K => Some(2),
        GgmlWeightFormat::Iq4Xs => Some(3),
        _ => None,
    }
}

/// Format tag matching `enum GgmlSbFmt` (`0..=12`) in `nn_ggml_linear.metal` for
/// all 13 256-elem super-block GGML weight formats.
const fn sb256_all_fmt_id(format: GgmlWeightFormat) -> Option<u32> {
    match format {
        GgmlWeightFormat::Q5K => Some(0),
        GgmlWeightFormat::Q6K => Some(1),
        GgmlWeightFormat::Q4K => Some(2),
        GgmlWeightFormat::Iq4Xs => Some(3),
        GgmlWeightFormat::Iq3S => Some(4),
        GgmlWeightFormat::Iq3Xxs => Some(5),
        GgmlWeightFormat::Iq2S => Some(6),
        GgmlWeightFormat::Iq2Xs => Some(7),
        GgmlWeightFormat::Iq2Xxs => Some(8),
        GgmlWeightFormat::Iq1M => Some(9),
        GgmlWeightFormat::Iq1S => Some(10),
        GgmlWeightFormat::Q2K => Some(11),
        GgmlWeightFormat::Q3K => Some(12),
        _ => None,
    }
}

/// Returns `true` when `(gate, up)` can be fused by [`encode_ggml_gate_up_swiglu`]
/// (matching small-block formats `Q8_0`/`IQ4_NL`/`Q2_0`, or any pair of 256-elem
/// super-block formats across `Q5_K`..`Q3_K` and `IQ1_S`..`IQ4_XS`).
pub const fn supports_ggml_gate_up_swiglu_pair(
    gate: GgmlWeightFormat,
    up: GgmlWeightFormat,
) -> bool {
    if sb256_all_fmt_id(gate).is_some() && sb256_all_fmt_id(up).is_some() {
        return true;
    }
    matches!(
        (gate, up),
        (GgmlWeightFormat::Q8_0, GgmlWeightFormat::Q8_0)
            | (GgmlWeightFormat::Iq4Nl, GgmlWeightFormat::Iq4Nl)
            | (GgmlWeightFormat::Q2_0, GgmlWeightFormat::Q2_0)
    )
}

/// Return the deduplicated list of fused `ggml_gate_up_swiglu_*` Metal kernels
/// required for the given dense GGML weight formats, including mixed-format
/// 256-elem super-block kernels whenever two or more distinct `sb256` formats
/// are present.
pub fn required_ggml_gate_up_swiglu_kernels(formats: &[GgmlWeightFormat]) -> Vec<&'static str> {
    let mut out = Vec::with_capacity(formats.len() * 2 + 4);
    let mut push_unique = |name: &'static str| {
        if !out.contains(&name) {
            out.push(name);
        }
    };

    let mut mixed4_mask = 0u32;
    let mut all13_mask = 0u32;
    let mut has_lowbit_sb256 = false;
    for &fmt in formats {
        if let Some(id) = sb256_mixed_fmt_id(fmt) {
            mixed4_mask |= 1u32 << id;
        }
        if let Some(id) = sb256_all_fmt_id(fmt) {
            all13_mask |= 1u32 << id;
            if id >= 4 {
                has_lowbit_sb256 = true;
            }
        }
        let (r1_kernel, skinny_kernel) = match fmt {
            GgmlWeightFormat::Q8_0 => (GGML_GATE_UP_SWIGLU_Q8_0_F32_GEMV_R1_KERNEL, None),
            GgmlWeightFormat::Q5K => (
                GGML_GATE_UP_SWIGLU_Q5_K_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_Q5_K_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Q6K => (
                GGML_GATE_UP_SWIGLU_Q6_K_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_Q6_K_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Q4K => (
                GGML_GATE_UP_SWIGLU_Q4_K_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_Q4_K_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Iq4Xs => (
                GGML_GATE_UP_SWIGLU_IQ4_XS_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_IQ4_XS_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Iq4Nl => (GGML_GATE_UP_SWIGLU_IQ4_NL_F32_GEMV_R1_KERNEL, None),
            GgmlWeightFormat::Iq3S => (
                GGML_GATE_UP_SWIGLU_IQ3_S_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_IQ3_S_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Q2_0 => (GGML_GATE_UP_SWIGLU_Q2_0_F32_GEMV_R1_KERNEL, None),
            GgmlWeightFormat::Iq3Xxs => (
                GGML_GATE_UP_SWIGLU_IQ3_XXS_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_IQ3_XXS_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Iq2S => (
                GGML_GATE_UP_SWIGLU_IQ2_S_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_IQ2_S_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Iq2Xs => (
                GGML_GATE_UP_SWIGLU_IQ2_XS_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_IQ2_XS_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Iq2Xxs => (
                GGML_GATE_UP_SWIGLU_IQ2_XXS_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_IQ2_XXS_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Iq1M => (
                GGML_GATE_UP_SWIGLU_IQ1_M_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_IQ1_M_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Iq1S => (
                GGML_GATE_UP_SWIGLU_IQ1_S_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_IQ1_S_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Q2K => (
                GGML_GATE_UP_SWIGLU_Q2_K_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_Q2_K_F16_SKINNY_R8_KERNEL),
            ),
            GgmlWeightFormat::Q3K => (
                GGML_GATE_UP_SWIGLU_Q3_K_F32_GEMV_R1_KERNEL,
                Some(GGML_GATE_UP_SWIGLU_Q3_K_F16_SKINNY_R8_KERNEL),
            ),
        };
        push_unique(r1_kernel);
        if let Some(sk) = skinny_kernel {
            push_unique(sk);
        }
    }
    if mixed4_mask.count_ones() >= 2 {
        push_unique(GGML_GATE_UP_SWIGLU_SB256_MIXED_F32_GEMV_R1_KERNEL);
        push_unique(GGML_GATE_UP_SWIGLU_SB256_MIXED_F16_SKINNY_R8_KERNEL);
    }
    if has_lowbit_sb256 && all13_mask.count_ones() >= 2 {
        push_unique(GGML_GATE_UP_SWIGLU_SB256_LOWBIT_MIXED_F32_GEMV_R1_KERNEL);
        push_unique(GGML_GATE_UP_SWIGLU_SB256_LOWBIT_MIXED_F16_SKINNY_R8_KERNEL);
    }
    out
}

fn validate_gate_up_swiglu_common(
    shape: GgmlLinearShape,
    gate: GgmlWeight<'_>,
    up: GgmlWeight<'_>,
    out_f32: &Buffer,
    act_kind: u32,
    swiglu_limit: f32,
) -> Result<GgmlGateUpSwigluParams, GpuError> {
    let (gate_fmt, up_fmt) = if gate.format == up.format {
        (
            sb256_all_fmt_id(gate.format).unwrap_or(0),
            sb256_all_fmt_id(up.format).unwrap_or(0),
        )
    } else if let (Some(gf), Some(uf)) =
        (sb256_all_fmt_id(gate.format), sb256_all_fmt_id(up.format))
    {
        (gf, uf)
    } else {
        return Err(GpuError::Encode(format!(
            "ggml_gate_up_swiglu requires matching formats or mixed 256-elem super-block formats, got {} vs {}",
            gate.format.as_str(),
            up.format.as_str()
        )));
    };
    if shape.rows == 0 || shape.rows > 8 {
        return Err(GpuError::Encode(format!(
            "ggml_gate_up_swiglu requires 1 <= rows <= 8, got {}",
            shape.rows
        )));
    }
    if !matches!(
        act_kind,
        GGML_GATE_UP_SWIGLU_ACT_SWIGLU
            | GGML_GATE_UP_SWIGLU_ACT_CLAMPED
            | GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED
    ) {
        return Err(GpuError::Encode(format!(
            "ggml_gate_up_swiglu unsupported act_kind {act_kind} (expected 0, 2, or 3)"
        )));
    }
    if act_kind != GGML_GATE_UP_SWIGLU_ACT_SWIGLU
        && (!swiglu_limit.is_finite() || swiglu_limit < 0.0)
    {
        return Err(GpuError::Encode(format!(
            "ggml_gate_up_swiglu clamped act_kind {act_kind} requires finite swiglu_limit >= 0.0, got {swiglu_limit}"
        )));
    }
    let gate_shape = GgmlLinearShape::new(
        gate.format,
        shape.rows,
        shape.out_features,
        shape.in_features,
    )?;
    let _up_shape =
        GgmlLinearShape::new(up.format, shape.rows, shape.out_features, shape.in_features)?;
    gate.validate_bounds(gate_shape.out_features, gate_shape.in_features)?;
    up.validate_bounds(gate_shape.out_features, gate_shape.in_features)?;
    validate_out_buffer(out_f32, gate_shape.rows, gate_shape.out_features)?;

    let (gate_offset_lo, gate_offset_hi) = split_u64(gate.byte_offset);
    let (up_offset_lo, up_offset_hi) = split_u64(up.byte_offset);
    Ok(GgmlGateUpSwigluParams {
        out_features: u32::try_from(gate_shape.out_features)
            .map_err(|_| GpuError::Encode("ggml_gate_up_swiglu out_features exceeds u32".into()))?,
        in_features: u32::try_from(gate_shape.in_features)
            .map_err(|_| GpuError::Encode("ggml_gate_up_swiglu in_features exceeds u32".into()))?,
        rows: gate_shape.rows as u32,
        act_kind,
        gate_offset_lo,
        gate_offset_hi,
        up_offset_lo,
        up_offset_hi,
        swiglu_limit,
        gate_fmt,
        up_fmt,
        _pad2: 0,
    })
}

/// Encode a fused GGML dense `gate + up + SwiGLU` projection on pre-converted
/// FP16 activations `x_half` (`[rows, in_features]`) into FP32 `out_f32`
/// (`[rows, out_features]`) for `1 <= rows <= 8` on 256-element super-block
/// formats (matching `{Q5_K, Q6_K, Q4_K, IQ4_XS, IQ3_S}` or mixed pairs across
/// `{Q5_K, Q6_K, Q4_K, IQ4_XS}`).
///
/// Reuses Option 1A's coalesced `BM = 8, BN = 8, BK = 256, STRIDE = 264` HMMA
/// staging (`x_tile` staged once for both `gate` and `up`).
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_gate_up_swiglu_f16(
    encoder: &Encoder<'_>,
    shape: GgmlLinearShape,
    x_half: &Buffer,
    gate: GgmlWeight<'_>,
    up: GgmlWeight<'_>,
    out_f32: &Buffer,
    act_kind: u32,
    swiglu_limit: f32,
) -> Result<(), GpuError> {
    let params = validate_gate_up_swiglu_common(shape, gate, up, out_f32, act_kind, swiglu_limit)?;
    let kernel = if gate.format != up.format {
        if sb256_mixed_fmt_id(gate.format).is_some() && sb256_mixed_fmt_id(up.format).is_some() {
            GGML_GATE_UP_SWIGLU_SB256_MIXED_F16_SKINNY_R8_KERNEL
        } else {
            GGML_GATE_UP_SWIGLU_SB256_LOWBIT_MIXED_F16_SKINNY_R8_KERNEL
        }
    } else {
        match gate.format {
            GgmlWeightFormat::Q5K => GGML_GATE_UP_SWIGLU_Q5_K_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Q6K => GGML_GATE_UP_SWIGLU_Q6_K_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Q4K => GGML_GATE_UP_SWIGLU_Q4_K_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Iq4Xs => GGML_GATE_UP_SWIGLU_IQ4_XS_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Iq3S => GGML_GATE_UP_SWIGLU_IQ3_S_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Iq3Xxs => GGML_GATE_UP_SWIGLU_IQ3_XXS_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Iq2S => GGML_GATE_UP_SWIGLU_IQ2_S_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Iq2Xs => GGML_GATE_UP_SWIGLU_IQ2_XS_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Iq2Xxs => GGML_GATE_UP_SWIGLU_IQ2_XXS_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Iq1M => GGML_GATE_UP_SWIGLU_IQ1_M_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Iq1S => GGML_GATE_UP_SWIGLU_IQ1_S_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Q2K => GGML_GATE_UP_SWIGLU_Q2_K_F16_SKINNY_R8_KERNEL,
            GgmlWeightFormat::Q3K => GGML_GATE_UP_SWIGLU_Q3_K_F16_SKINNY_R8_KERNEL,
            other => {
                return Err(GpuError::Encode(format!(
                    "encode_ggml_gate_up_swiglu_f16 supports 256-elem super-block formats only, got {}",
                    other.as_str()
                )));
            }
        }
    };

    let req_x_half = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|e| e.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("ggml_gate_up_swiglu x_half size overflow".into()))?;
    if !x_half.span.start.is_multiple_of(size_of::<[u16; 8]>()) || x_half.len() < req_x_half {
        return Err(GpuError::Encode(format!(
            "ggml_gate_up_swiglu x_half invalid (len={}, offset={}, needed={req_x_half})",
            x_half.len(),
            x_half.span.start
        )));
    }

    encoder.bind(0, x_half);
    encoder.bind(1, gate.buffer);
    encoder.bind(2, up.buffer);
    encoder.bind(3, out_f32);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        shape.out_features.div_ceil(8),
        shape.rows.div_ceil(8),
        GGML_SKINNY_LANES,
    )
}

/// Encode a fused GGML dense `gate + up + SwiGLU` projection on FP32
/// activations `x_f32` (`[rows, in_features]`) into FP32 `out_f32`
/// (`[rows, out_features]`) for `1 <= rows <= 8`.
///
/// - `rows == 1` (all 8 matching formats or mixed `{Q5_K, Q6_K, Q4_K, IQ4_XS}`),
///   or `2 <= rows <= 8` on small-block formats (`Q8_0`, `IQ4_NL`, `Q2_0`) or
///   when `x_half_scratch` is `None`:
///   dispatches `ggml_gate_up_swiglu_<fmt>_f32_gemv_r1` (or `sb256_mixed`)
///   with `grid.y = rows`.
/// - `2 <= rows <= 8` on 256-element super-block formats (matching or mixed
///   `{Q5_K, Q6_K, Q4_K, IQ4_XS}`) when `x_half_scratch` is `Some(buf)`:
///   converts `x_f32 -> x_half` once via [`encode_ggml_f32_to_f16`] and
///   dispatches [`encode_ggml_gate_up_swiglu_f16`].
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_gate_up_swiglu(
    encoder: &Encoder<'_>,
    shape: GgmlLinearShape,
    x_f32: &Buffer,
    gate: GgmlWeight<'_>,
    up: GgmlWeight<'_>,
    out_f32: &Buffer,
    x_half_scratch: Option<&Buffer>,
    act_kind: u32,
    swiglu_limit: f32,
) -> Result<(), GpuError> {
    let params = validate_gate_up_swiglu_common(shape, gate, up, out_f32, act_kind, swiglu_limit)?;
    let req_x_f32 = shape
        .rows
        .checked_mul(shape.in_features)
        .and_then(|e| e.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("ggml_gate_up_swiglu x_f32 size overflow".into()))?;
    if !x_f32.span.start.is_multiple_of(size_of::<[f32; 4]>()) || x_f32.len() < req_x_f32 {
        return Err(GpuError::Encode(format!(
            "ggml_gate_up_swiglu x_f32 invalid (len={}, offset={}, needed={req_x_f32})",
            x_f32.len(),
            x_f32.span.start
        )));
    }

    if shape.rows >= 2 && gate.format.block_elems() == 256 && up.format.block_elems() == 256 {
        if let Some(x_half) = x_half_scratch {
            encode_ggml_f32_to_f16(encoder, shape.rows, shape.in_features, x_f32, x_half)?;
            encoder.memory_barrier_buffers();
            return encode_ggml_gate_up_swiglu_f16(
                encoder,
                shape,
                x_half,
                gate,
                up,
                out_f32,
                act_kind,
                swiglu_limit,
            );
        }
    }

    let kernel = if gate.format != up.format {
        if sb256_mixed_fmt_id(gate.format).is_some() && sb256_mixed_fmt_id(up.format).is_some() {
            GGML_GATE_UP_SWIGLU_SB256_MIXED_F32_GEMV_R1_KERNEL
        } else {
            GGML_GATE_UP_SWIGLU_SB256_LOWBIT_MIXED_F32_GEMV_R1_KERNEL
        }
    } else {
        match gate.format {
            GgmlWeightFormat::Q8_0 => GGML_GATE_UP_SWIGLU_Q8_0_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Q5K => GGML_GATE_UP_SWIGLU_Q5_K_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Q6K => GGML_GATE_UP_SWIGLU_Q6_K_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Q4K => GGML_GATE_UP_SWIGLU_Q4_K_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Iq4Xs => GGML_GATE_UP_SWIGLU_IQ4_XS_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Iq4Nl => GGML_GATE_UP_SWIGLU_IQ4_NL_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Iq3S => GGML_GATE_UP_SWIGLU_IQ3_S_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Q2_0 => GGML_GATE_UP_SWIGLU_Q2_0_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Iq3Xxs => GGML_GATE_UP_SWIGLU_IQ3_XXS_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Iq2S => GGML_GATE_UP_SWIGLU_IQ2_S_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Iq2Xs => GGML_GATE_UP_SWIGLU_IQ2_XS_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Iq2Xxs => GGML_GATE_UP_SWIGLU_IQ2_XXS_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Iq1M => GGML_GATE_UP_SWIGLU_IQ1_M_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Iq1S => GGML_GATE_UP_SWIGLU_IQ1_S_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Q2K => GGML_GATE_UP_SWIGLU_Q2_K_F32_GEMV_R1_KERNEL,
            GgmlWeightFormat::Q3K => GGML_GATE_UP_SWIGLU_Q3_K_F32_GEMV_R1_KERNEL,
        }
    };

    encoder.bind(0, x_f32);
    encoder.bind(1, gate.buffer);
    encoder.bind(2, up.buffer);
    encoder.bind(3, out_f32);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        shape.out_features.div_ceil(8),
        shape.rows,
        GGML_GEMV_LANES,
    )
}

/// Encode batched grouped `Q5_K` FP32 GEMV (`[rows, num_groups, in_features]`
/// -> `[rows, num_groups, out_features]`) for `1 <= rows <= 4` in a single GPU
/// dispatch along `grid.z` with zero transposes.
#[allow(clippy::too_many_arguments)]
pub fn encode_ggml_q5_k_grouped_gemv(
    encoder: &Encoder<'_>,
    rows: usize,
    num_groups: usize,
    out_features: usize,
    in_features: usize,
    x_f32: &Buffer,
    weight: GgmlWeight<'_>,
    out_f32: &Buffer,
) -> Result<(), GpuError> {
    if rows == 0 || rows > 4 || num_groups == 0 || weight.format != GgmlWeightFormat::Q5K {
        return Err(GpuError::Encode(
            "encode_ggml_q5_k_grouped_gemv requires 1 <= rows <= 4, num_groups >= 1, and Q5_K weight"
                .into(),
        ));
    }
    let _ = GgmlLinearShape::new(GgmlWeightFormat::Q5K, rows, out_features, in_features)?;
    let total_w_rows = num_groups
        .checked_mul(out_features)
        .ok_or_else(|| GpuError::Encode("grouped Q5_K out_features overflow".into()))?;
    weight.validate_bounds(total_w_rows, in_features)?;
    let total_io_rows = rows
        .checked_mul(num_groups)
        .ok_or_else(|| GpuError::Encode("grouped Q5_K io rows overflow".into()))?;
    validate_out_buffer(out_f32, total_io_rows, out_features)?;
    let req_x = total_io_rows
        .checked_mul(in_features)
        .and_then(|e| e.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("grouped Q5_K x_f32 size overflow".into()))?;
    if !x_f32.span.start.is_multiple_of(size_of::<[f32; 4]>()) || x_f32.len() < req_x {
        return Err(GpuError::Encode(format!(
            "grouped Q5_K x_f32 invalid (len={}, offset={}, needed={req_x})",
            x_f32.len(),
            x_f32.span.start
        )));
    }
    let (byte_offset_lo, byte_offset_hi) = split_u64(weight.byte_offset);
    let params = GgmlLinearParams {
        byte_offset_lo,
        byte_offset_hi,
        rows: rows as u32,
        out_features: u32::try_from(out_features)
            .map_err(|_| GpuError::Encode("grouped Q5_K out_features exceeds u32".into()))?,
        in_features: u32::try_from(in_features)
            .map_err(|_| GpuError::Encode("grouped Q5_K in_features exceeds u32".into()))?,
        start_row: 0,
        out_stride: out_features as u32,
        reserved0: u32::try_from(num_groups)
            .map_err(|_| GpuError::Encode("grouped Q5_K num_groups exceeds u32".into()))?,
    };
    encoder.bind(0, x_f32);
    encoder.bind(1, weight.buffer);
    encoder.bind(2, out_f32);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        GGML_Q5_K_F32_GEMV_R1_KERNEL,
        out_features.div_ceil(16),
        rows,
        num_groups,
        GGML_GEMV_LANES,
    )
}

/// Encode batched grouped `Q5_K` single-token GEMV (`[1, num_groups, in_features]`
/// -> `[1, num_groups, out_features]`) in a single GPU dispatch along `grid.z`.
pub fn encode_ggml_q5_k_grouped_gemv_r1(
    encoder: &Encoder<'_>,
    num_groups: usize,
    out_features: usize,
    in_features: usize,
    x_f32: &Buffer,
    weight: GgmlWeight<'_>,
    out_f32: &Buffer,
) -> Result<(), GpuError> {
    encode_ggml_q5_k_grouped_gemv(
        encoder,
        1,
        num_groups,
        out_features,
        in_features,
        x_f32,
        weight,
        out_f32,
    )
}

/// Encode a GGML embedding gather reading `token_ids` (`[token_count]` `u32`)
/// and dequantizing into FP32 rows `out_f32` (`[token_count, hidden_size]`).
pub fn encode_ggml_embed_gather(
    encoder: &Encoder<'_>,
    weight: GgmlWeight<'_>,
    token_ids: &Buffer,
    out_f32: &Buffer,
    token_count: usize,
    hidden_size: usize,
    vocab_size: usize,
) -> Result<(), GpuError> {
    if token_count == 0 || vocab_size == 0 {
        return Err(GpuError::Encode(format!(
            "ggml embed gather requires non-zero token_count ({token_count}) and vocab_size ({vocab_size})"
        )));
    }
    weight.validate_bounds(vocab_size, hidden_size)?;
    validate_out_buffer(out_f32, token_count, hidden_size)?;

    let req_ids = token_count
        .checked_mul(size_of::<u32>())
        .ok_or_else(|| GpuError::Encode("ggml embed gather token_ids size overflow".into()))?;
    if !token_ids.span.start.is_multiple_of(size_of::<u32>()) || token_ids.len() < req_ids {
        return Err(GpuError::Encode(format!(
            "ggml embed gather token_ids invalid (len={}, offset={}, needed={req_ids})",
            token_ids.len(),
            token_ids.span.start
        )));
    }

    let (byte_offset_lo, byte_offset_hi) = split_u64(weight.byte_offset);
    let params = GgmlEmbedParams {
        byte_offset_lo,
        byte_offset_hi,
        token_count: u32::try_from(token_count)
            .map_err(|_| GpuError::Encode("ggml embed gather token_count exceeds u32".into()))?,
        hidden_size: u32::try_from(hidden_size)
            .map_err(|_| GpuError::Encode("ggml embed gather hidden_size exceeds u32".into()))?,
        vocab_size: u32::try_from(vocab_size)
            .map_err(|_| GpuError::Encode("ggml embed gather vocab_size exceeds u32".into()))?,
        reserved0: 0,
        reserved1: 0,
        reserved2: 0,
    };

    encoder.bind(0, weight.buffer);
    encoder.bind(1, token_ids);
    encoder.bind(2, out_f32);
    encoder.set_bytes(3, params.as_bytes());

    match weight.format {
        GgmlWeightFormat::Q8_0 => encoder.dispatch_threadgroups(
            GGML_Q8_0_EMBED_GATHER_F32_KERNEL,
            hidden_size.div_ceil(GGML_EMBED_Q8_LANES),
            token_count,
            GGML_EMBED_Q8_LANES,
        ),
        GgmlWeightFormat::Q5K => encoder.dispatch_threadgroups(
            GGML_Q5_K_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_Q5_K_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Q6K => encoder.dispatch_threadgroups(
            GGML_Q6_K_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_Q6_K_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Q4K => encoder.dispatch_threadgroups(
            GGML_Q4_K_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_Q4_K_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Iq4Xs => encoder.dispatch_threadgroups(
            GGML_IQ4_XS_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_IQ4_XS_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Iq4Nl => encoder.dispatch_threadgroups(
            GGML_IQ4_NL_EMBED_GATHER_F32_KERNEL,
            hidden_size.div_ceil(GGML_EMBED_Q8_LANES),
            token_count,
            GGML_EMBED_Q8_LANES,
        ),
        GgmlWeightFormat::Iq3S => encoder.dispatch_threadgroups(
            GGML_IQ3_S_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_IQ3_S_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Q2_0 => encoder.dispatch_threadgroups(
            GGML_Q2_0_EMBED_GATHER_F32_KERNEL,
            hidden_size.div_ceil(GGML_EMBED_Q8_LANES),
            token_count,
            GGML_EMBED_Q8_LANES,
        ),
        GgmlWeightFormat::Iq3Xxs => encoder.dispatch_threadgroups(
            GGML_IQ3_XXS_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_IQ3_XXS_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Iq2S => encoder.dispatch_threadgroups(
            GGML_IQ2_S_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_IQ2_S_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Iq2Xs => encoder.dispatch_threadgroups(
            GGML_IQ2_XS_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_IQ2_XS_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Iq2Xxs => encoder.dispatch_threadgroups(
            GGML_IQ2_XXS_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_IQ2_XXS_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Iq1M => encoder.dispatch_threadgroups(
            GGML_IQ1_M_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_IQ1_M_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Iq1S => encoder.dispatch_threadgroups(
            GGML_IQ1_S_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_IQ1_S_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Q2K => encoder.dispatch_threadgroups(
            GGML_Q2_K_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_Q2_K_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
        GgmlWeightFormat::Q3K => encoder.dispatch_threadgroups(
            GGML_Q3_K_EMBED_GATHER_F32_KERNEL,
            hidden_size / GGML_Q3_K_BLOCK_ELEMS,
            token_count,
            GGML_EMBED_Q5_LANES,
        ),
    }
}
