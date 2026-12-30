//! Shipped Metal kernel verification suites and negative controls for:
//! 1. `ggml_dense_linear`: GGML `Q8_0`, `Q5_K`, `Q6_K`, `Q4_K`, `IQ4_XS`, `IQ4_NL`,
//!    `IQ3_S`, and `Q2_0` dense linear (`_r1` GEMV, `_r4` / `grid.y = rows`, `_r8`
//!    skinny, `_m64` direct HMMA, `N`-paneled `dequant_f16_tiled` ->
//!    `f16_matmul_mma_tiled`, Apple10 Metal 4 `matmul2d`), golden `llama.cpp`
//!    `fd36a77cf` dequant parity, unaligned `N = 324`, `% 4 == 2` row strides
//!    (`K in {64, 96, 160, 192, 256, 288, 640, 768}`), live `> 4 GiB` `u64` offsets,
//!    `0x7E00` NaN-tail isolation, PSO occupancy/SRAM checks, and embedding gather.
//! 2. `ggml_moe_iq_and_router`: GGML MoE across all 11 `GgmlMoeFormat`s (`IQ1_S`,
//!    `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`,
//!    `Q2_0`, `MXFP4`) indirect GEMV (`_r16`), grouped HMMA (`bk32_constlut_m64`
//!    `<= 5,760 B`), Apple10 Metal 4 `tensor_m64` (`<= 4,096 B`), `H = 2560,
//!    inter = 640, top_k = 10` mixed-precision `down`, `RawSplit` streamed waves,
//!    `% 4 == 2` row strides, `> 4 GiB` `u64` offsets, `0x7E00` NaN-tail &
//!    NaN-preserving `SwiGLU`, `PreClampedSwiGlu(10.0)` vs `ClampedSwiGlu(10.0)`,
//!    `SqrtSoftplus` + `noaux_tc` (`1e-20f`) router parity, and all 66 MoE PSOs.
//! 3. `hybrid_kv_twolevel_dsa_mhc_engram`: Forward+inverse YaRN RoPE round-trip,
//!    ratio-2 gated KV compression + odd-token carry, simultaneous SWA-128 +
//!    compressed KV + FP32 `attn_sinks` + grouped linear + `[T, G, D]` transpose,
//!    two-level GPU DSA (`cand_pin = +1e30f` & `-0.0f`/`+0.0f` radix keys), lagged
//!    Sinkhorn-20 4-stream mHC, and 24-head `IQ4_NL` Engram unpack + direct gate.

use std::cmp::Ordering;
use std::mem::size_of;

use metal::nn::dsa::{
    encode_dsa_twolevel_block_topk, encode_dsa_twolevel_fine_topk, encode_dsa_twolevel_score,
    encode_dsa_twolevel_score_candidates, encode_dsa_twolevel_select_candidates,
    required_dsa_kernels, DsaKeyDtype, DsaTwoLevelBlockTopkShape, DsaTwoLevelFineTopkShape,
    DsaTwoLevelScoreCandShape, DsaTwoLevelScoreShape, DsaTwoLevelSelectCandShape,
    DEFAULT_DSA_CAND_PIN,
};
use metal::nn::ihc_engram::{
    encode_engram_direct_gate_apply, encode_iq4_nl_unpack_rows, encode_mhc_post_combine,
    encode_mhc_pre_collapse, encode_mhc_sinkhorn_mixes, encode_mhc_stream_mean,
    required_ihc_engram_kernels, EngramDirectGateShape, Iq4NlOutDtype, MhcSinkhornShape,
    DEFAULT_DIRECT_ENGRAM_GATE_FLOOR, DEFAULT_DIRECT_ENGRAM_RMS_EPS, DEFAULT_MHC_EPS,
    DEFAULT_MHC_MAGNITUDE, DEFAULT_MHC_SINKHORN_ITERS, IHC_NUM_STREAMS, IQ4_NL_BLOCK_BYTES,
    IQ4_NL_BLOCK_VALUES,
};
use metal::nn::loop_ops::{
    encode_moe_route_topk, encode_moe_route_topk_configured, required_loop_ops_kernels,
    MoeActivationKind, MoeExpertWeights, MoeGroupedWorkspace, MoeRouterConfig, MoeRoutingFunc,
    MoeScoringKind,
};
use metal::nn::mla::{
    encode_grouped_linear, encode_hybrid_kv_attn, encode_kv_compress_gated_pool2,
    encode_rope_trailing_yarn_f16, encode_rope_trailing_yarn_f32, encode_transpose_gtd_to_tgd_f32,
    encode_transpose_tgd_to_gtd_f32, required_mla_kernels, yarn_cancel_mscale_attn_factor,
    GroupedLinearShape, GroupedLinearWeightDtype, HybridKvAttnMode, HybridKvAttnShape,
    HybridKvDtype, KvCompressPool2Shape, TrailingYarnRopeShape, YarnRopeConfig,
};
use metal::nn::moe::{
    encode_ggml_moe, encode_ggml_moe_grouped_hmma, encode_ggml_moe_grouped_hmma_metal3,
    encode_ggml_moe_grouped_hmma_wave, encode_ggml_moe_indirect_gemv,
    encode_ggml_moe_route_and_plan_4b_small, encode_ggml_moe_wave, encode_moe_combine_canonical,
    encode_moe_indirect_gemv_w13_with_epilogue, encode_pre_clamped_swiglu,
    required_ggml_moe_kernels, GgmlMoeFormat, GgmlMoeRouterLaunch, GgmlMoeWeightSlice,
    MoeCombineEpilogue, MoeW13Weights,
};
use metal::nn::moe_pool::MoeStreamWorkspace;
use metal::nn::relpos_prefill::MoeTensorPrefillScratch;
use metal::nn::{
    encode_ggml_dequant_f16_panel, encode_ggml_embed_gather, encode_ggml_f32_to_f16,
    encode_ggml_gate_up_swiglu, encode_ggml_linear, encode_ggml_linear_f16_metal3,
    encode_ggml_linear_tensor_f16, ggml_panel_cols, required_ggml_embed_kernels,
    required_ggml_linear_kernels, Buffer, Device, GgmlLinearBackend, GgmlLinearScratch,
    GgmlLinearShape, GgmlTensorTileM, GgmlWeight, GgmlWeightFormat, HardwareTier,
    GGML_DEQUANT_KERNELS, GGML_GATE_UP_SWIGLU_ACT_CLAMPED, GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED,
    GGML_GATE_UP_SWIGLU_ACT_SWIGLU, GGML_GATE_UP_SWIGLU_IQ3_S_F16_SKINNY_R8_KERNEL,
    GGML_GATE_UP_SWIGLU_IQ4_XS_F16_SKINNY_R8_KERNEL, GGML_GATE_UP_SWIGLU_Q4_K_F16_SKINNY_R8_KERNEL,
    GGML_GATE_UP_SWIGLU_Q5_K_F16_SKINNY_R8_KERNEL, GGML_GATE_UP_SWIGLU_Q6_K_F16_SKINNY_R8_KERNEL,
    GGML_IQ3_S_BLOCK_BYTES, GGML_IQ3_S_BLOCK_ELEMS, GGML_IQ3_S_F16_SKINNY_R8_KERNEL,
    GGML_IQ4_NL_BLOCK_BYTES, GGML_IQ4_NL_BLOCK_ELEMS, GGML_IQ4_XS_BLOCK_BYTES,
    GGML_IQ4_XS_BLOCK_ELEMS, GGML_IQ4_XS_F16_SKINNY_R8_KERNEL, GGML_LINEAR_KERNELS,
    GGML_LINEAR_TENSOR_KERNELS, GGML_Q2_0_BLOCK_BYTES, GGML_Q2_0_BLOCK_ELEMS,
    GGML_Q4_K_BLOCK_BYTES, GGML_Q4_K_BLOCK_ELEMS, GGML_Q4_K_F16_SKINNY_R8_KERNEL,
    GGML_Q5_K_BLOCK_BYTES, GGML_Q5_K_BLOCK_ELEMS, GGML_Q5_K_F16_SKINNY_R8_KERNEL,
    GGML_Q6_K_BLOCK_BYTES, GGML_Q6_K_BLOCK_ELEMS, GGML_Q6_K_F16_SKINNY_R8_KERNEL,
    GGML_Q8_0_BLOCK_BYTES, GGML_Q8_0_BLOCK_ELEMS, GGML_TILE_COLS,
};

use super::{check_parity, f32_bytes, gpu_err, open_device, prng_f32, u16_bytes, SuiteOutcome};

// ---------------------------------------------------------------------------
// Shared Deterministic Helpers
// ---------------------------------------------------------------------------

struct ParityTracker {
    inject_pending: bool,
    cases: usize,
    worst_abs: f32,
    worst_rel: f32,
}

impl ParityTracker {
    fn new(inject_perturbation: bool) -> Self {
        Self {
            inject_pending: inject_perturbation,
            cases: 0,
            worst_abs: 0.0,
            worst_rel: 0.0,
        }
    }

    fn record(
        &mut self,
        label: &str,
        want: &[f32],
        got: &mut [f32],
        tol_abs: f32,
        tol_rel: f32,
    ) -> Result<(), String> {
        let do_inject = self.inject_pending;
        self.inject_pending = false;
        let (a, r) = check_parity(label, want, got, tol_abs, tol_rel, do_inject)?;
        self.worst_abs = self.worst_abs.max(a);
        self.worst_rel = self.worst_rel.max(r);
        self.cases += 1;
        Ok(())
    }

    fn finish(self, tol_abs: f32, tol_rel: f32) -> SuiteOutcome {
        SuiteOutcome::Passed {
            cases: self.cases,
            max_abs: self.worst_abs,
            max_rel: self.worst_rel,
            tol_abs,
            tol_rel,
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_u16_vec(buf: &Buffer, count: usize) -> Result<Vec<u16>, String> {
    let raw = buf
        .read_range(0, count * 2)
        .map_err(|e| gpu_err("read u16 buffer", e))?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect())
}

fn read_u32_vec(buf: &Buffer, count: usize) -> Result<Vec<u32>, String> {
    let raw = buf
        .read_range(0, count * 4)
        .map_err(|e| gpu_err("read u32 buffer", e))?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect())
}

fn read_i32_vec(buf: &Buffer, count: usize) -> Result<Vec<i32>, String> {
    let raw = buf
        .read_range(0, count * 4)
        .map_err(|e| gpu_err("read i32 buffer", e))?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect())
}

fn read_f32_vec(buf: &Buffer, count: usize) -> Result<Vec<f32>, String> {
    let raw = buf
        .read_range(0, count * 4)
        .map_err(|e| gpu_err("read f32 buffer", e))?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn bf16_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    if abs >= 0x477F_F000 {
        return sign | 0x7C00;
    }
    if abs < 0x3300_0000 {
        return sign;
    }
    if abs < 0x3880_0000 {
        let exp = (abs >> 23) as i32;
        let shift = 113 - exp;
        let mant = (abs & 0x007F_FFFF) | 0x0080_0000;
        let half_bit = 1u32 << (shift + 12);
        let mask = (half_bit << 1) - 1;
        let rem = mant & mask;
        let mut q = mant >> (shift + 13);
        if rem > half_bit || (rem == half_bit && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let exp16 = (((abs >> 23) as i32) - 112) as u32;
    let mant23 = abs & 0x007F_FFFF;
    let rem = mant23 & 0x1FFF;
    let mut out = (exp16 << 10) | (mant23 >> 13);
    if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
        out += 1;
    }
    sign | (out as u16)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 113u32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn f16_to_f64(bits: u16) -> f64 {
    f64::from(f16_to_f32(bits))
}

fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn dot_slice_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let (ca_chunks, ca_rem) = a.as_chunks::<4>();
    let (cb_chunks, cb_rem) = b.as_chunks::<4>();
    for (ca, cb) in ca_chunks.iter().zip(cb_chunks.iter()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    for (&va, &vb) in ca_rem.iter().zip(cb_rem.iter()) {
        s0 += va * vb;
    }
    (s0 + s1) + (s2 + s3)
}

// ---------------------------------------------------------------------------
// Shared GGML LUTs
// ---------------------------------------------------------------------------

const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[rustfmt::skip]
const IQ3_S_GRID: [u16; 512] = [
    0x1111, 0x1113, 0x1115, 0x111B, 0x111F, 0x1131, 0x1133, 0x1135, 0x1139, 0x113D, 0x1151, 0x1153,
    0x115B, 0x1177, 0x1191, 0x1195, 0x119B, 0x119F, 0x11B3, 0x11B7, 0x11D1, 0x11D5, 0x11F3, 0x11F9,
    0x11FF, 0x1311, 0x1313, 0x1315, 0x1319, 0x1331, 0x1333, 0x133B, 0x1351, 0x1357, 0x135F, 0x1373,
    0x137B, 0x1399, 0x13D3, 0x13DB, 0x13F5, 0x1511, 0x1513, 0x151B, 0x151F, 0x1531, 0x1537, 0x153D,
    0x1553, 0x155B, 0x1571, 0x1579, 0x1595, 0x159B, 0x159F, 0x15B3, 0x15B7, 0x15F1, 0x15F7, 0x1717,
    0x1733, 0x173B, 0x1751, 0x1755, 0x1773, 0x1777, 0x177D, 0x1799, 0x17B1, 0x17B5, 0x17DF, 0x17F3,
    0x17FB, 0x1911, 0x1937, 0x193F, 0x1953, 0x1959, 0x1975, 0x1991, 0x1997, 0x19B3, 0x19F1, 0x1B15,
    0x1B19, 0x1B51, 0x1B55, 0x1B5D, 0x1B77, 0x1B93, 0x1B9B, 0x1B9F, 0x1BDD, 0x1BF7, 0x1D1D, 0x1D33,
    0x1D37, 0x1D73, 0x1DB5, 0x1DF3, 0x1F11, 0x1F15, 0x1F19, 0x1F51, 0x1F55, 0x1F5D, 0x1F77, 0x1FB1,
    0x1FB9, 0x3111, 0x3113, 0x3115, 0x3119, 0x3131, 0x3133, 0x3137, 0x313B, 0x313F, 0x3151, 0x3155,
    0x3173, 0x3179, 0x317D, 0x31B9, 0x31BD, 0x31D3, 0x31F5, 0x3311, 0x3313, 0x3317, 0x331D, 0x3331,
    0x3339, 0x3353, 0x3371, 0x3377, 0x3393, 0x33B1, 0x33B5, 0x33F1, 0x33FD, 0x3511, 0x3535, 0x353B,
    0x353F, 0x3551, 0x3559, 0x3575, 0x3591, 0x3597, 0x35BB, 0x35D1, 0x35F5, 0x3713, 0x3719, 0x371F,
    0x3731, 0x3737, 0x3753, 0x375F, 0x3771, 0x3779, 0x3793, 0x37D5, 0x37F1, 0x3917, 0x391B, 0x3935,
    0x3939, 0x3973, 0x3977, 0x3995, 0x399D, 0x39B1, 0x39B9, 0x3B13, 0x3B31, 0x3B37, 0x3B53, 0x3B71,
    0x3B75, 0x3BB3, 0x3D51, 0x3D59, 0x3D5F, 0x3D99, 0x3D9D, 0x3F13, 0x3F17, 0x3F31, 0x3F35, 0x3F53,
    0x3F7B, 0x3F93, 0x3FD5, 0x3FF1, 0x5111, 0x5113, 0x5117, 0x511B, 0x511F, 0x5131, 0x5135, 0x5139,
    0x513D, 0x5153, 0x5157, 0x515F, 0x5171, 0x5175, 0x5193, 0x5197, 0x519B, 0x51B1, 0x51B5, 0x51DF,
    0x51F1, 0x51F7, 0x51FB, 0x5311, 0x5315, 0x5331, 0x5337, 0x533F, 0x5355, 0x535B, 0x5373, 0x5379,
    0x5395, 0x53B3, 0x5513, 0x5519, 0x551F, 0x5553, 0x5557, 0x5571, 0x557F, 0x5593, 0x55B7, 0x55BF,
    0x55F3, 0x55F9, 0x5711, 0x5715, 0x571B, 0x5733, 0x5755, 0x5759, 0x5773, 0x5777, 0x5795, 0x57B1,
    0x57DD, 0x5913, 0x591F, 0x5951, 0x5957, 0x5975, 0x597B, 0x5993, 0x59F5, 0x59FB, 0x5B19, 0x5B33,
    0x5B55, 0x5B7F, 0x5B91, 0x5BB7, 0x5BF1, 0x5D11, 0x5D15, 0x5D1F, 0x5D53, 0x5DBB, 0x5DD3, 0x5F1B,
    0x5F33, 0x5F5D, 0x5F71, 0x5F97, 0x5FB1, 0x7115, 0x7133, 0x7137, 0x713B, 0x713F, 0x7155, 0x7173,
    0x7177, 0x717B, 0x7195, 0x7199, 0x719F, 0x71B3, 0x71D7, 0x71F3, 0x7313, 0x7317, 0x731B, 0x7339,
    0x7353, 0x7357, 0x7391, 0x73D1, 0x73F5, 0x73FD, 0x7511, 0x7535, 0x7551, 0x7575, 0x7579, 0x75B1,
    0x7713, 0x7731, 0x7739, 0x7753, 0x7757, 0x775F, 0x7771, 0x7793, 0x7797, 0x779F, 0x77BB, 0x77F7,
    0x7917, 0x7933, 0x793D, 0x7955, 0x7973, 0x79B5, 0x79D1, 0x79D9, 0x7B13, 0x7B31, 0x7B35, 0x7B5B,
    0x7B75, 0x7B99, 0x7BBD, 0x7BF7, 0x7D3D, 0x7D93, 0x7F13, 0x7F17, 0x7F51, 0x7F55, 0x7F7B, 0x9111,
    0x9119, 0x9135, 0x9151, 0x9159, 0x915F, 0x9175, 0x9193, 0x91B1, 0x91F1, 0x9315, 0x931F, 0x9333,
    0x9337, 0x9355, 0x9371, 0x937B, 0x9397, 0x93B3, 0x93BB, 0x9513, 0x9517, 0x9531, 0x953B, 0x9553,
    0x9577, 0x9591, 0x95BF, 0x95D5, 0x95F1, 0x9719, 0x9733, 0x9737, 0x9751, 0x9755, 0x9773, 0x977B,
    0x9911, 0x9915, 0x9959, 0x997F, 0x9991, 0x99F3, 0x9B1B, 0x9B1F, 0x9B53, 0x9BD5, 0x9D37, 0x9D79,
    0x9DD1, 0x9F31, 0x9F3B, 0x9F71, 0x9F97, 0x9FB3, 0xB115, 0xB131, 0xB139, 0xB155, 0xB191, 0xB199,
    0xB19F, 0xB1B5, 0xB1DD, 0xB1F9, 0xB313, 0xB317, 0xB31B, 0xB335, 0xB353, 0xB375, 0xB3F5, 0xB511,
    0xB533, 0xB557, 0xB571, 0xB57D, 0xB5B7, 0xB715, 0xB71F, 0xB731, 0xB75F, 0xB799, 0xB7B3, 0xB7DB,
    0xB7F7, 0xB913, 0xB919, 0xB951, 0xB975, 0xB99D, 0xBB35, 0xBB5D, 0xBBB3, 0xBBB7, 0xBD95, 0xBF15,
    0xBF19, 0xBF55, 0xD133, 0xD137, 0xD13B, 0xD173, 0xD177, 0xD1D1, 0xD311, 0xD351, 0xD35F, 0xD3D9,
    0xD535, 0xD579, 0xD595, 0xD5BB, 0xD5D5, 0xD5F1, 0xD711, 0xD739, 0xD753, 0xD791, 0xD95B, 0xD997,
    0xD9D5, 0xDB11, 0xDB17, 0xDB79, 0xDBD1, 0xDD1B, 0xDD91, 0xDF33, 0xDF37, 0xF111, 0xF119, 0xF11F,
    0xF151, 0xF155, 0xF17D, 0xF191, 0xF1B9, 0xF1D5, 0xF315, 0xF333, 0xF359, 0xF397, 0xF39B, 0xF513,
    0xF519, 0xF531, 0xF53D, 0xF553, 0xF571, 0xF5B3, 0xF715, 0xF775, 0xF77B, 0xF7B7, 0xF913, 0xF91B,
    0xF937, 0xF951, 0xF9B1, 0xFB55, 0xFB95, 0xFD15, 0xFD73, 0xFF11,
];

// ---------------------------------------------------------------------------
// Suite 1: ggml_dense_linear (All 8 dense & embed GGML formats)
// ---------------------------------------------------------------------------

#[rustfmt::skip]
const GOLDEN_DENSE_Q6_K_BYTES: [u8; 210] = [
    0x3D, 0x2E, 0xF1, 0x5F, 0xE1, 0x76, 0xED, 0x43, 0x8F, 0x1E, 0x52, 0xAE, 0xB3, 0x52, 0x9B, 0x3E,
    0xBB, 0x81, 0xB3, 0x34, 0xBF, 0x06, 0x69, 0xB3, 0x01, 0x52, 0x00, 0xDC, 0x72, 0xF9, 0x4C, 0xCA,
    0x18, 0xAF, 0x96, 0x94, 0xA6, 0x28, 0xF4, 0x0D, 0x5E, 0x35, 0x96, 0x0F, 0x9A, 0x69, 0xA3, 0x07,
    0x03, 0x95, 0x83, 0xDD, 0x71, 0x5C, 0x49, 0x1E, 0xBF, 0x67, 0xD8, 0x07, 0x68, 0xD2, 0x12, 0x07,
    0x67, 0x22, 0x86, 0xCD, 0x2B, 0x16, 0x2B, 0xF6, 0x64, 0xF6, 0xA1, 0xA5, 0x87, 0x5A, 0x95, 0xDB,
    0xC1, 0xBC, 0x8C, 0x7A, 0xCC, 0xBA, 0x3D, 0x87, 0x48, 0xD4, 0x25, 0x33, 0x90, 0x1F, 0x25, 0x8F,
    0x73, 0x04, 0xCD, 0xE9, 0x06, 0x16, 0x92, 0x7C, 0x1D, 0x53, 0xF1, 0x0E, 0x35, 0xF6, 0x5B, 0x91,
    0x10, 0x9F, 0xF2, 0x6E, 0xE9, 0xE0, 0xCA, 0xB0, 0x3D, 0x5A, 0xE5, 0x48, 0x62, 0x79, 0x2A, 0x99,
    0x6C, 0x74, 0x5B, 0x4C, 0x1D, 0x4B, 0x29, 0x4F, 0xD2, 0x81, 0x76, 0x39, 0x6B, 0x73, 0xFD, 0x3C,
    0x0B, 0x84, 0x60, 0x7B, 0x28, 0xAF, 0x66, 0xD0, 0x4A, 0x25, 0x01, 0x47, 0xC8, 0x47, 0x7F, 0xF7,
    0x01, 0xA1, 0x3A, 0x19, 0xBC, 0xF8, 0x12, 0xA1, 0xA0, 0x40, 0xC9, 0xB7, 0x89, 0xC3, 0x3A, 0x20,
    0xA5, 0x9E, 0x98, 0xC6, 0x2B, 0x4A, 0x38, 0x13, 0x99, 0xF2, 0xA1, 0x28, 0x5B, 0x58, 0x32, 0x6C,
    0xF0, 0xAD, 0xD2, 0xFA, 0xB0, 0xEC, 0xDD, 0x03, 0x09, 0xCD, 0x9C, 0xE3, 0x73, 0x10, 0x77, 0xE4,
    0x66, 0xA2,
];

#[rustfmt::skip]
const GOLDEN_DENSE_Q6_K_F32_BITS: [u32; 256] = [
    0xC0732400, 0xC0665800, 0x40598C00, 0xC0598C00, 0xC03FF400, 0x408CC400, 0xBF199000, 0x40732400,
    0x403FF400, 0xBECCC000, 0x3ECCC000, 0xBECCC000, 0x40732400, 0x40665800, 0xBF7FF000, 0xC0665800,
    0x41E00B98, 0xC2009E5C, 0xC1F0A428, 0x41A5F5A0, 0xC18D10C8, 0x41B68E30, 0x41155D10, 0xC1F0A428,
    0x3F84C480, 0xC16857E0, 0xC184C480, 0x41E857E0, 0xC1F8F070, 0x41CF7308, 0x41E857E0, 0x41D7BF50,
    0x415CBF00, 0xBF132A00, 0x405CBF00, 0x4137F480, 0x414A59C0, 0x40932A00, 0x40132A00, 0x41855E10,
    0xC1258F40, 0xC17856E0, 0xC0B7F480, 0x4109F760, 0x40B7F480, 0xC1538C60, 0x412EC1E0, 0x41538C60,
    0x3E665800, 0xBF532600, 0xC00B2A80, 0x3F798A00, 0x3D999000, 0x40065E00, 0xBF065E00, 0xBFACC200,
    0x3F8FF700, 0xBF2CC200, 0xBFE65800, 0xBF2CC200, 0x3F199000, 0xBF865E00, 0x3FACC200, 0xBF2CC200,
    0x403FF400, 0x418FF700, 0xBF7FF000, 0xC1D7F280, 0xBFFFF000, 0xC1C7F380, 0x415FF200, 0xC1DFF200,
    0xC0FFF000, 0xC1F7F080, 0x41A7F580, 0x41CFF300, 0x412FF500, 0x41A7F580, 0x41C7F380, 0x4197F680,
    0xC0A7F580, 0xC0BFF400, 0x402FF500, 0x4097F680, 0x402FF500, 0x00000000, 0x3FBFF400, 0xBF9FF600,
    0xC0FFF000, 0x3F9FF600, 0xC0FFF000, 0xC097F680, 0xC0C7F380, 0xC087F780, 0x409FF600, 0x40DFF200,
    0xC0D1F2E0, 0xC027F580, 0xC043F3C0, 0xC043F3C0, 0xC119F660, 0xC0C3F3C0, 0xC0EDF120, 0xC0DFF200,
    0x4112F6D0, 0x3FA7F580, 0xC043F3C0, 0xC15FF200, 0xC043F3C0, 0xC08BF740, 0x4135F4A0, 0xC15FF200,
    0x3F999000, 0xBEACC200, 0x3E999000, 0x3DE65800, 0x3F6FF100, 0xBE3FF400, 0x3EE65800, 0xBF232900,
    0x3E3FF400, 0x3F798A00, 0x3F365B00, 0x3F199000, 0xBF532600, 0x3DE65800, 0x3F0FF700, 0xBF199000,
    0x3F819180, 0x3FC98D00, 0xBF2CC200, 0x3EACC200, 0x401729C0, 0x403B2780, 0xBF9E5C80, 0x3F8FF700,
    0x40498D00, 0x403B2780, 0x3FD7F280, 0xC01729C0, 0x3F819180, 0xC03B2780, 0xBF0FF700, 0x401729C0,
    0xC118F670, 0x40F4BD80, 0xC14BF340, 0x40CBF340, 0x418EC3E0, 0x40CBF340, 0xC141C0B0, 0x416A8AF0,
    0xC0A32900, 0x40232900, 0xC0E05860, 0xC193DD28, 0x41232900, 0xC12D5B90, 0x404BF340, 0xC12D5B90,
    0xC210F6F0, 0xC20BF740, 0x4181F7E0, 0x4133F4C0, 0x41DBF240, 0x40EFF100, 0xC215F6A0, 0xC1C7F380,
    0xC1BDF420, 0xC210F6F0, 0x3F9FF600, 0xC01FF600, 0x40C7F380, 0xC201F7E0, 0x415BF240, 0xC21AF650,
    0xC0B98E00, 0x4133C190, 0x3F398E00, 0xBF398E00, 0x4050BFC0, 0x00000000, 0x4067F180, 0xC1398E00,
    0x4096C360, 0xC0FF2340, 0xC11C8FD0, 0x40398E00, 0x3F398E00, 0x4050BFC0, 0xC0FF2340, 0x4110F6F0,
    0x421576A8, 0xC037F480, 0xC209F760, 0x40B7F480, 0xC1CEF310, 0xC1C373C8, 0x41A0F5F0, 0xC1AC7538,
    0xC109F760, 0x41C373C8, 0x41FCF030, 0xC21576A8, 0x4209F760, 0x421B364C, 0xC20FB704, 0xC19576A8,
    0xC0199000, 0x3F7FF000, 0x3FCCC000, 0x409FF600, 0xC0199000, 0x40865E00, 0xC0732400, 0x3FCCC000,
    0x40199000, 0xC0B98E00, 0xBECCC000, 0xBF199000, 0x3FB32800, 0x403FF400, 0xC0665800, 0xBFCCC000,
    0x4214B6B4, 0x80000000, 0x41EDF120, 0x41D625D0, 0x80000000, 0xC1CA4028, 0x4208D10C, 0xC1268F30,
    0xBFBE5A80, 0x4182DE38, 0xC23867AC, 0x80000000, 0xC08EC3E0, 0xC23867AC, 0x42209C5C, 0x4208D10C,
    0x3EB32800, 0x40498D00, 0x40A7F580, 0x40F65700, 0xC0C98D00, 0xBF332800, 0xC0DFF200, 0xC0EB2480,
    0x3F865E00, 0x40EB2480, 0x409CC300, 0xC11CC300, 0xC05FF200, 0xC0498D00, 0xC127F580, 0xC01CC300,
];

#[rustfmt::skip]
const GOLDEN_DENSE_Q4_K_BYTES: [u8; 144] = [
    0x7B, 0x24, 0x7B, 0x20, 0x33, 0x18, 0x6D, 0x08, 0x14, 0xCC, 0x4B, 0x63, 0xC9, 0x7F, 0x2A, 0x18,
    0xB7, 0xBD, 0xF0, 0x3F, 0xA6, 0x0D, 0x3E, 0xA4, 0xD9, 0x30, 0x9E, 0x84, 0x3E, 0xB7, 0xC5, 0x26,
    0xE6, 0x3E, 0x60, 0x19, 0x0A, 0xB9, 0xBD, 0xB6, 0x8E, 0x68, 0xF4, 0x19, 0x92, 0x5E, 0x9C, 0x43,
    0xF1, 0x70, 0xBD, 0xCC, 0x96, 0x6E, 0xCC, 0xB8, 0xF2, 0xF9, 0x0A, 0x0C, 0x2C, 0xF6, 0x26, 0x71,
    0xAD, 0x8E, 0x57, 0x61, 0x37, 0x7D, 0x4F, 0x4A, 0xD4, 0x52, 0xAF, 0xFF, 0x6E, 0x9A, 0xA2, 0xD6,
    0x16, 0xBE, 0xF9, 0xF6, 0x0C, 0x01, 0x41, 0x74, 0xF3, 0xB6, 0x52, 0x67, 0x39, 0x6B, 0x27, 0x2F,
    0xFB, 0xC9, 0x97, 0x18, 0xDF, 0x19, 0x4E, 0x7C, 0xB0, 0x89, 0xE5, 0x99, 0x62, 0xB6, 0x78, 0x3F,
    0x3E, 0xA5, 0x87, 0x46, 0x82, 0x5F, 0xB1, 0xCA, 0x37, 0x2D, 0x19, 0xA5, 0x35, 0x8A, 0x65, 0x4D,
    0x54, 0x5A, 0xB3, 0x39, 0x34, 0x1A, 0x29, 0x07, 0x58, 0x74, 0x58, 0xD1, 0xD8, 0x3F, 0xD3, 0x7B,
];

#[rustfmt::skip]
const GOLDEN_DENSE_Q4_K_F32_BITS: [u32; 256] = [
    0x40C25720, 0x4136DBF0, 0xBE333800, 0x41536C10, 0x40A5C700, 0x4136DBF0, 0x41452400, 0x40594D80,
    0x40FB7760, 0xBE333800, 0x41452400, 0x40594D80, 0x41452400, 0x40C25720, 0x408936E0, 0x40A5C700,
    0x40A5C700, 0x41452400, 0xBE333800, 0x40FB7760, 0x410C03C0, 0x40FB7760, 0x4136DBF0, 0x40A5C700,
    0x41452400, 0x40DEE740, 0x40594D80, 0x40FB7760, 0x3FCE1A00, 0x41452400, 0x412893E0, 0x40202D40,
    0x40907EC0, 0x40907EC0, 0x40C642C0, 0x3F93DB00, 0x40830DC0, 0xBDD71000, 0x3F93DB00, 0x40830DC0,
    0x40AB60C0, 0x3F93DB00, 0x406B3980, 0x40505780, 0x3F93DB00, 0x40907EC0, 0x409DEFC0, 0x3F3C2E00,
    0x40B8D1C0, 0x3F93DB00, 0x401A9380, 0x3EA14C00, 0xBDD71000, 0x40907EC0, 0x40907EC0, 0x40907EC0,
    0x40505780, 0x401A9380, 0x40C642C0, 0x3EA14C00, 0x406B3980, 0x3FFF6300, 0x406B3980, 0x3FC99F00,
    0x3F30FA80, 0xBDC52400, 0x412246E8, 0x4115ACF8, 0x409422B0, 0x412EE0D8, 0x4115ACF8, 0x40C68A70,
    0x3FBD4CC0, 0x40DFBE50, 0x40F8F230, 0x4115ACF8, 0x4115ACF8, 0x409422B0, 0x409422B0, 0x3F30FA80,
    0x412246E8, 0x412EE0D8, 0x40AD5690, 0x3F30FA80, 0x40AD5690, 0x412246E8, 0x413B7AC8, 0x40F8F230,
    0x404375E0, 0x3FBD4CC0, 0x413B7AC8, 0x413B7AC8, 0x412EE0D8, 0x40F8F230, 0x3FBD4CC0, 0x409422B0,
    0x3FE59FC0, 0x3F2C7F80, 0x3F9DEFC0, 0x3FAFDBC0, 0x3F742F80, 0x3F08A780, 0x3FAFDBC0, 0x3F9DEFC0,
    0x3FE59FC0, 0x3FE59FC0, 0xBE9CD100, 0xBE9CD100, 0xBCD71000, 0x3FE59FC0, 0xBCD71000, 0x3F2C7F80,
    0x3F8C03C0, 0x3F505780, 0x3EC99F00, 0x3F08A780, 0x3DE8FC00, 0x3F2C7F80, 0x3E81EF00, 0x3E81EF00,
    0x3FC1C7C0, 0x3EC99F00, 0x3F8C03C0, 0x3FE59FC0, 0x3F08A780, 0x3F742F80, 0x3F8C03C0, 0x3FC1C7C0,
    0x3F571000, 0x40066A00, 0x3FA80480, 0x3F571000, 0x3FE48100, 0x3D571000, 0x3D571000, 0x3F066A00,
    0x3EBC2E00, 0x3F571000, 0x3E571000, 0x3F7F6300, 0x3FA80480, 0x3FD05780, 0x3F7F6300, 0x40107EC0,
    0x3FD05780, 0x3FA80480, 0x3F7F6300, 0x3F93DB00, 0x40107EC0, 0x3FA80480, 0x40066A00, 0x3FE48100,
    0xBDD71000, 0x3FA80480, 0x3F2EBD00, 0x3FA80480, 0x3E571000, 0x3F571000, 0x3F93DB00, 0x40107EC0,
    0xBE600600, 0x401A0420, 0x405D3920, 0x405D3920, 0xBEF66D00, 0xBEF66D00, 0x3F119D80, 0x3FAD9E40,
    0x405D3920, 0x401A0420, 0x3F54D280, 0x3F8C03C0, 0x3E9CD100, 0x3F8C03C0, 0x3D333800, 0x3D333800,
    0x405D3920, 0x402AD160, 0x3FF0D340, 0xBE600600, 0x403B9EA0, 0xBE600600, 0x3F119D80, 0x3FAD9E40,
    0x401A0420, 0x3FCF38C0, 0x404C6BE0, 0x3FF0D340, 0x3F8C03C0, 0x401A0420, 0x3FAD9E40, 0x3E9CD100,
    0x40C6D220, 0x400788C0, 0x4041C7C0, 0x4024A840, 0x3F40A900, 0x40D561E0, 0x3E985600, 0x408C9320,
    0x4041C7C0, 0x40B84260, 0x407C06C0, 0x400788C0, 0x400788C0, 0x408C9320, 0x400788C0, 0x40B84260,
    0x3FD4D280, 0x408C9320, 0x3F9A9380, 0x407C06C0, 0x3FD4D280, 0x408C9320, 0x407C06C0, 0x4041C7C0,
    0x405EE740, 0x3FD4D280, 0x405EE740, 0x3E985600, 0x405EE740, 0x40D561E0, 0x3F9A9380, 0x409B22E0,
    0x3E8AE500, 0x3FA02D40, 0x3F78AA80, 0x3ED29500, 0x3F78AA80, 0x3F0D2280, 0x3FB21940, 0x3FC40540,
    0x3E8AE500, 0x3E066A00, 0xBC0F6000, 0x3FA02D40, 0x3E8AE500, 0x3F78AA80, 0x3F30FA80, 0x3ED29500,
    0x3F0D2280, 0x3F0D2280, 0x3FB21940, 0x3E8AE500, 0x3E8AE500, 0xBC0F6000, 0x3E066A00, 0xBE185600,
    0x3F0D2280, 0x3F54D280, 0x3F0D2280, 0x3FD5F140, 0x3FD5F140, 0x3E8AE500, 0x3FD5F140, 0x3F54D280,
];

#[rustfmt::skip]
const GOLDEN_DENSE_IQ4_XS_BYTES: [u8; 136] = [
    0x66, 0x1E, 0x4D, 0xAD, 0x61, 0x9E, 0x27, 0x35, 0x68, 0xAB, 0xAD, 0xCA, 0x3E, 0x68, 0x89, 0xE7,
    0x4D, 0xF4, 0xAF, 0x96, 0xA6, 0xA7, 0xB1, 0xBF, 0xA5, 0x93, 0xFA, 0x2E, 0x4F, 0xFF, 0x51, 0xCA,
    0xBC, 0x8C, 0x8D, 0x5E, 0xB9, 0x95, 0x6D, 0x47, 0xAF, 0x64, 0x15, 0x3B, 0x2B, 0x8C, 0xEA, 0xBD,
    0x53, 0xFA, 0x48, 0x7A, 0x05, 0x70, 0x32, 0xFE, 0x44, 0xF5, 0xD0, 0xBC, 0x89, 0xB7, 0xBD, 0xAA,
    0xF5, 0xC2, 0xFE, 0x5C, 0x20, 0x3B, 0x6E, 0x4B, 0xC9, 0x38, 0xE0, 0xF1, 0xCD, 0xE5, 0xBD, 0x21,
    0xAA, 0x37, 0xCC, 0x73, 0xD6, 0xB8, 0x6E, 0x77, 0x42, 0x37, 0xE8, 0xFE, 0x9C, 0x04, 0x4F, 0x0C,
    0x17, 0x98, 0x26, 0xFE, 0x18, 0x9F, 0x8E, 0xD7, 0x15, 0x32, 0x84, 0x59, 0xB1, 0x43, 0x50, 0xD5,
    0xFA, 0x96, 0x45, 0x06, 0x3D, 0x39, 0xC4, 0x64, 0x97, 0x74, 0xA2, 0xF2, 0x02, 0x36, 0xCD, 0x91,
    0xA8, 0x04, 0x81, 0x49, 0xA1, 0x2F, 0xCB, 0xC0,
];

#[rustfmt::skip]
const GOLDEN_DENSE_IQ4_XS_F32_BITS: [u32; 256] = [
    0xBDBFF400, 0xC063F1C0, 0xC0CEF310, 0xC015F6A0, 0xC10577A8, 0xBDBFF400, 0xBF9BF640, 0x3F6FF100,
    0xC0CEF310, 0x4092F6D0, 0xC1297568, 0x4003F7C0, 0x4003F7C0, 0x3F6FF100, 0x411BF640, 0xC1297568,
    0x4003F7C0, 0xC015F6A0, 0xC015F6A0, 0xC09EF610, 0x40C2F3D0, 0x4003F7C0, 0xBDBFF400, 0xC10577A8,
    0x4092F6D0, 0xC1297568, 0xC015F6A0, 0xBF9BF640, 0xC015F6A0, 0xC015F6A0, 0xC063F1C0, 0xC063F1C0,
    0xC099F660, 0xC10EF710, 0x405BF240, 0x4143C090, 0x41788A10, 0x41788A10, 0xC164BE80, 0x405BF240,
    0x40E924A0, 0x40E924A0, 0x4117C350, 0x4143C090, 0x3FE4BE80, 0xC099F660, 0x4117C350, 0xBFAFF500,
    0x405BF240, 0x3FE4BE80, 0x41788A10, 0xC1368E30, 0xC0D78C20, 0x41788A10, 0xC099F660, 0x40E924A0,
    0x40A728C0, 0x3E0CC400, 0x3E0CC400, 0xC099F660, 0x40A728C0, 0x3FE4BE80, 0xC0418D80, 0xC0D78C20,
    0xC14B59B0, 0x40B05B60, 0x407BF040, 0xC088C440, 0xC088C440, 0xC0BEC0E0, 0xC033F4C0, 0xC0F856E0,
    0x40E9F160, 0xC033F4C0, 0xBDE65800, 0xC033F4C0, 0x407BF040, 0x41648B50, 0x41155D10, 0xC1202930,
    0xC033F4C0, 0x401E5C80, 0x413B2780, 0x40E9F160, 0x41155D10, 0xBDE65800, 0xC1202930, 0xC088C440,
    0x407BF040, 0xC14B59B0, 0x40B05B60, 0x3F8FF700, 0x41648B50, 0x3F8FF700, 0x40E9F160, 0xC14B59B0,
    0x40092AA0, 0x3FC3F3C0, 0x40B1C1B0, 0xC0145D20, 0xBF119080, 0x3EDFF200, 0xC0412720, 0xBF8BF740,
    0x3FC3F3C0, 0x406857E0, 0xC07923A0, 0xC0145D20, 0x40B1C1B0, 0xBFD4BF80, 0xC07923A0, 0xBFD4BF80,
    0x40092AA0, 0xC09E2950, 0xC0412720, 0xBFD4BF80, 0xBD332800, 0xBFD4BF80, 0xBFD4BF80, 0xBF8BF740,
    0xC09E2950, 0xC0145D20, 0xC09E2950, 0x3FC3F3C0, 0x406857E0, 0x4035F4A0, 0x3F765700, 0x40092AA0,
    0xBF3B2780, 0xBD665800, 0x40E48B50, 0x40BB2780, 0xC07856E0, 0x3FFBF040, 0xC07856E0, 0x40BB2780,
    0xBFB3F4C0, 0x3F0FF700, 0xC03EC0E0, 0x4069F160, 0x3F9E5C80, 0xBD665800, 0xC0A02930, 0x3F0FF700,
    0xC03EC0E0, 0x4069F160, 0xC0A02930, 0xC0CB59B0, 0xC03EC0E0, 0xC0A02930, 0xC008C440, 0x40955D10,
    0xBFB3F4C0, 0x4069F160, 0xC03EC0E0, 0x3F0FF700, 0xC07856E0, 0xC008C440, 0x3F9E5C80, 0x3F0FF700,
    0xC1155D10, 0xBF8FF700, 0x3DE65800, 0x41202930, 0x40BEC0E0, 0xC0B05B60, 0x414B59B0, 0x40BEC0E0,
    0xBF8FF700, 0x3DE65800, 0xC01E5C80, 0x41202930, 0x3DE65800, 0x414B59B0, 0x41202930, 0xBF8FF700,
    0xC0B05B60, 0xC0E9F160, 0x41202930, 0x414B59B0, 0x3FBB2780, 0xC1648B50, 0xC0B05B60, 0xC1648B50,
    0xC13B2780, 0x3FBB2780, 0xC1155D10, 0x414B59B0, 0xC13B2780, 0x3FBB2780, 0x3DE65800, 0x40F856E0,
    0xBF8BF740, 0xC025F5A0, 0xBFC3F3C0, 0x3ECFF300, 0xC04FF300, 0xC001F7E0, 0xC07DF020, 0xBF8BF740,
    0x3F47F380, 0xBF2FF500, 0xBF8BF740, 0xBF2FF500, 0x4009F760, 0x3ECFF300, 0xBFC3F3C0, 0xBFC3F3C0,
    0xC04FF300, 0xC001F7E0, 0x3CFFF000, 0xBF8BF740, 0x3F97F680, 0xBFC3F3C0, 0xBF8BF740, 0x4009F760,
    0x4061F1E0, 0x3ECFF300, 0xBFC3F3C0, 0xC07DF020, 0xC001F7E0, 0xC001F7E0, 0x3FD3F2C0, 0xBF2FF500,
    0xBE3FF400, 0xBF6B2480, 0xBFC726C0, 0xBFC726C0, 0xBFC726C0, 0xBED32600, 0x3FA58F40, 0xBFF98A00,
    0x3C999000, 0xBF6B2480, 0xBFF98A00, 0x3E798A00, 0xBFF98A00, 0x40079120, 0x3F365B00, 0xC0185CE0,
    0x3E798A00, 0xBE3FF400, 0x3EEFF100, 0x40079120, 0xC0185CE0, 0xBF9BF640, 0x3F7E5680, 0x3E798A00,
    0x3EEFF100, 0xC0185CE0, 0x3C999000, 0xBF6B2480, 0x3EEFF100, 0xBFC726C0, 0x3F7E5680, 0x3F7E5680,
];

#[rustfmt::skip]
const GOLDEN_DENSE_IQ4_NL_BYTES: [u8; 36] = [
    0xAE, 0x1F, 0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, 0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D,
    0x1E, 0x0F, 0x1F, 0x9D, 0x78, 0x6D, 0x9E, 0x24, 0x4D, 0x91, 0xB5, 0x43, 0x7E, 0xE7, 0x51, 0x08,
    0xD0, 0x1B, 0x6D, 0xEE,
];

#[rustfmt::skip]
const GOLDEN_DENSE_IQ4_NL_F32_BITS: [u32; 64] = [
    0xBF73D480, 0xBF47AC00, 0xBF1F5A80, 0xBEF99700, 0xBEBC2700, 0xBE866500, 0xBE28F400, 0xBD999800,
    0x3BF5C000, 0x3DC7AC00, 0x3E3FFE00, 0x3E91EA00, 0x3ECB8300, 0x3F047980, 0x3F2ADF80, 0x3F58F380,
    0x3F58F380, 0x3F2ADF80, 0x3F047980, 0x3ECB8300, 0x3E91EA00, 0x3E3FFE00, 0x3DC7AC00, 0x3BF5C000,
    0xBD999800, 0xBE28F400, 0xBE866500, 0xBEBC2700, 0xBEF99700, 0xBF1F5A80, 0xBF47AC00, 0xBF73D480,
    0xBBA3E000, 0xBEB0AD80, 0xBEE3E380, 0x3E7AEF00, 0xBEB0AD80, 0x3F052600, 0x3E333D00, 0x3EA66F80,
    0xBEE3E380, 0x3D4CD800, 0x3F052600, 0xBBA3E000, 0x3F229840, 0xBE429A00, 0xBEB0AD80, 0xBEE3E380,
    0x3D4CD800, 0x3DE15400, 0xBD852600, 0x3ED48680, 0x3E7AEF00, 0xBD852600, 0xBE429A00, 0x3E7AEF00,
    0x3D4CD800, 0xBEE3E380, 0x3E333D00, 0x3F229840, 0xBEB0AD80, 0x3F052600, 0x3DE15400, 0xBEE3E380,
];

#[rustfmt::skip]
const GOLDEN_DENSE_IQ3_S_BYTES: [u8; 110] = [
    0x66, 0x1A, 0x08, 0xE2, 0x78, 0x6A, 0x8E, 0x65, 0x05, 0x89, 0x4C, 0x1A, 0x67, 0xDE, 0x2E, 0x4C,
    0x78, 0x18, 0x8C, 0x60, 0x50, 0xBD, 0x8E, 0x8A, 0x89, 0x09, 0x68, 0x24, 0x29, 0x31, 0x11, 0x80,
    0x8B, 0x25, 0x13, 0x4B, 0x55, 0x51, 0x38, 0x20, 0x15, 0xD7, 0x25, 0x65, 0xE3, 0x5F, 0x8B, 0x0C,
    0xA6, 0x70, 0xCA, 0x64, 0x1A, 0x2A, 0x11, 0x11, 0x71, 0x1E, 0xCA, 0x67, 0xC6, 0xE9, 0x33, 0x78,
    0xB9, 0x9E, 0x4A, 0xD8, 0xB3, 0x54, 0x2E, 0xDD, 0xFE, 0x75, 0xE4, 0x34, 0x57, 0x82, 0xF0, 0x5A,
    0xBC, 0xEE, 0x87, 0xBB, 0x63, 0xED, 0x94, 0x97, 0xEF, 0xE3, 0x15, 0x3B, 0x7E, 0xD1, 0x5F, 0xD5,
    0x89, 0xFA, 0xAD, 0xA2, 0xE5, 0x88, 0xC0, 0x91, 0x30, 0xA4, 0xD4, 0x4C, 0x07, 0x2E,
];

#[rustfmt::skip]
const GOLDEN_DENSE_IQ3_S_F32_BITS: [u32; 256] = [
    0x3E819180, 0x3DACC200, 0xBCE65800, 0x3CE65800, 0x3EBB2780, 0xBE498D00, 0xBCE65800, 0xBED7F280,
    0x3DACC200, 0x3E498D00, 0xBCE65800, 0x3DACC200, 0xBCE65800, 0xBE498D00, 0x3DACC200, 0x3E819180,
    0xBE0FF700, 0xBDACC200, 0xBE0FF700, 0x3DACC200, 0xBE0FF700, 0x3CE65800, 0xBED7F280, 0x3CE65800,
    0x3E9E5C80, 0xBED7F280, 0x3E819180, 0x3E0FF700, 0x3CE65800, 0x3E9E5C80, 0x3DACC200, 0xBDACC200,
    0x3E819180, 0x3ED7F280, 0x3F425A40, 0x3DACC200, 0xBE819180, 0xBDACC200, 0xBE819180, 0xBDACC200,
    0x3DACC200, 0xBED7F280, 0x3FA1F5E0, 0xBDACC200, 0xBF425A40, 0x3DACC200, 0xBDACC200, 0x3FA1F5E0,
    0x3DACC200, 0x3F425A40, 0xBE819180, 0xBF1729C0, 0xBE819180, 0xBED7F280, 0x3F425A40, 0xBDACC200,
    0x3DACC200, 0xBFA1F5E0, 0xBED7F280, 0xBF425A40, 0x3DACC200, 0xBF6D8AC0, 0xBFA1F5E0, 0xBED7F280,
    0xBD9FF600, 0xBF81F7E0, 0xBF81F7E0, 0x3F33F4C0, 0x3F95F6A0, 0x3EC7F380, 0x3D9FF600, 0xBF33F4C0,
    0xBF0BF740, 0xBF33F4C0, 0x3F33F4C0, 0xBD9FF600, 0xBD9FF600, 0xBE6FF100, 0x3F95F6A0, 0xBE6FF100,
    0xBF5BF240, 0xBE6FF100, 0x3F95F6A0, 0x3F33F4C0, 0x3F0BF740, 0xBE6FF100, 0xBF81F7E0, 0x3F33F4C0,
    0xBD9FF600, 0x3F5BF240, 0xBE6FF100, 0xBE6FF100, 0x3F95F6A0, 0xBF0BF740, 0xBF5BF240, 0xBEC7F380,
    0x3E0FF700, 0x3E0FF700, 0xBED7F280, 0x3CE65800, 0xBE9E5C80, 0x3E498D00, 0x3DACC200, 0xBCE65800,
    0xBE498D00, 0xBCE65800, 0xBDACC200, 0x3E498D00, 0xBE9E5C80, 0x3E0FF700, 0x3E0FF700, 0xBCE65800,
    0xBE9E5C80, 0xBE9E5C80, 0xBEBB2780, 0xBE0FF700, 0x3DACC200, 0xBCE65800, 0xBDACC200, 0xBDACC200,
    0xBE819180, 0xBE498D00, 0x3EBB2780, 0x3E819180, 0x3E819180, 0xBE819180, 0xBDACC200, 0xBCE65800,
    0xBEA7F580, 0x3F03F7C0, 0xBD3FF400, 0x3D3FF400, 0xBED7F280, 0x3F1BF640, 0x3ED7F280, 0x3EA7F580,
    0xBE0FF700, 0xBED7F280, 0x3F1BF640, 0xBEA7F580, 0xBED7F280, 0xBED7F280, 0x3F03F7C0, 0x3EA7F580,
    0x3EA7F580, 0xBF03F7C0, 0xBE6FF100, 0xBD3FF400, 0xBEA7F580, 0xBEA7F580, 0xBD3FF400, 0x3EA7F580,
    0xBE6FF100, 0x3F1BF640, 0x3D3FF400, 0x3D3FF400, 0xBF33F4C0, 0x3F1BF640, 0xBD3FF400, 0xBE6FF100,
    0xBC199000, 0xBD0CC400, 0xBB4CC000, 0xBCB32800, 0xBC7FF000, 0x3B4CC000, 0xBD3FF400, 0x3B4CC000,
    0xBB4CC000, 0x3CE65800, 0xBB4CC000, 0x3D3FF400, 0xBCE65800, 0x3C7FF000, 0xBB4CC000, 0xBCE65800,
    0xBCE65800, 0x3CB32800, 0x3D265C00, 0xBCE65800, 0x3D0CC400, 0x3C7FF000, 0x3B4CC000, 0xBB4CC000,
    0x3B4CC000, 0xBCB32800, 0x3C7FF000, 0xBD0CC400, 0xBCB32800, 0xBB4CC000, 0xBC7FF000, 0xBCE65800,
    0xBEE7F180, 0x3E8B2A80, 0xBDB98E00, 0xBEE7F180, 0x3DB98E00, 0xBFADF520, 0x3DB98E00, 0xBF50BFC0,
    0x3E8B2A80, 0xBE8B2A80, 0x3DB98E00, 0x3F225C40, 0x3F7F2340, 0xBDB98E00, 0x3E8B2A80, 0xBF225C40,
    0xBF7F2340, 0x3F7F2340, 0xBF96C360, 0x3EE7F180, 0x3F7F2340, 0xBF7F2340, 0xBF96C360, 0xBEE7F180,
    0x3DB98E00, 0x3E8B2A80, 0x3EE7F180, 0xBF50BFC0, 0x3EE7F180, 0x3EE7F180, 0x3DB98E00, 0xBF225C40,
    0x3D9FF600, 0x3E0FF700, 0x3D9FF600, 0x3E4FF300, 0x3C7FF000, 0x3D9FF600, 0xBE6FF100, 0xBC7FF000,
    0xBE6FF100, 0x3D9FF600, 0x3D3FF400, 0x3E4FF300, 0xBD3FF400, 0x3D9FF600, 0x3D9FF600, 0xBD9FF600,
    0x3D9FF600, 0x3D3FF400, 0x3D9FF600, 0x3DDFF200, 0xBC7FF000, 0xBE6FF100, 0x3D9FF600, 0x3E0FF700,
    0x3DDFF200, 0x3E2FF500, 0xBE2FF500, 0x3E2FF500, 0x3D3FF400, 0xBD9FF600, 0x3DDFF200, 0xBD3FF400,
];

#[rustfmt::skip]
const GOLDEN_DENSE_Q2_0_BYTES: [u8; 36] = [
    0x00, 0x2C, 0xE4, 0xF5, 0xC6, 0xD7, 0xA0, 0xB1, 0x82, 0x93, 0x6C, 0x7D, 0x4E, 0x5F, 0x28, 0x39,
    0x0A, 0x1B, 0x00, 0xA8, 0x46, 0x53, 0xB3, 0xD5, 0xBC, 0xCA, 0x9B, 0x9E, 0x37, 0xBF, 0x9F, 0x55,
    0x33, 0xAC, 0x65, 0x00,
];

#[rustfmt::skip]
const GOLDEN_DENSE_Q2_0_F32_BITS: [u32; 128] = [
    0xBD800000, 0x00000000, 0x3D800000, 0x3E000000, 0x00000000, 0x00000000, 0x3E000000, 0x3E000000,
    0x3D800000, 0x00000000, 0xBD800000, 0x3E000000, 0x3E000000, 0x00000000, 0x00000000, 0x3E000000,
    0xBD800000, 0xBD800000, 0x3D800000, 0x3D800000, 0x00000000, 0xBD800000, 0x3E000000, 0x3D800000,
    0x3D800000, 0xBD800000, 0xBD800000, 0x3D800000, 0x3E000000, 0xBD800000, 0x00000000, 0x3D800000,
    0xBD800000, 0x3E000000, 0x3D800000, 0x00000000, 0x00000000, 0x3E000000, 0x3E000000, 0x00000000,
    0x3D800000, 0x3E000000, 0xBD800000, 0x00000000, 0x3E000000, 0x3E000000, 0x00000000, 0x00000000,
    0xBD800000, 0x3D800000, 0x3D800000, 0xBD800000, 0x00000000, 0x3D800000, 0x3E000000, 0xBD800000,
    0x3D800000, 0x3D800000, 0xBD800000, 0xBD800000, 0x3E000000, 0x3D800000, 0x00000000, 0xBD800000,
    0xBD000000, 0x80000000, 0x3D000000, 0x80000000, 0xBD800000, 0x3D000000, 0x80000000, 0x80000000,
    0xBD800000, 0x3D000000, 0xBD800000, 0xBD000000, 0x80000000, 0x80000000, 0x80000000, 0xBD800000,
    0x3D000000, 0xBD800000, 0xBD800000, 0xBD000000, 0xBD000000, 0xBD000000, 0x3D000000, 0xBD800000,
    0xBD800000, 0xBD000000, 0x80000000, 0xBD000000, 0xBD000000, 0xBD800000, 0x80000000, 0xBD000000,
    0xBD800000, 0x80000000, 0xBD800000, 0x3D000000, 0xBD800000, 0xBD800000, 0xBD800000, 0xBD000000,
    0xBD800000, 0xBD800000, 0x80000000, 0xBD000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
    0xBD800000, 0x3D000000, 0xBD800000, 0x3D000000, 0x3D000000, 0xBD800000, 0xBD000000, 0xBD000000,
    0x80000000, 0x80000000, 0xBD000000, 0x80000000, 0x3D000000, 0x3D000000, 0x3D000000, 0x3D000000,
];

fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

fn build_q8_0_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    let num_blocks = k / GGML_Q8_0_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_Q8_0_BLOCK_BYTES;
    let mut buf = vec![0xA5u8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for b in 0..num_blocks {
            let off = prefix_bytes + r * row_bytes + b * GGML_Q8_0_BLOCK_BYTES;
            let raw_d = ((rng.next_u32() % 41) as i32 - 20) as f32 * 0.0025;
            let d_bits = f32_to_f16_rne(if raw_d == 0.0 { 0.005 } else { raw_d });
            buf[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            for i in 0..GGML_Q8_0_BLOCK_ELEMS {
                let q = ((rng.next_u32() % 255) as i32 - 127) as i8;
                buf[off + 2 + i] = q as u8;
            }
        }
    }
    buf
}

fn build_q5_k_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    let num_sb = k / GGML_Q5_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q5_K_BLOCK_BYTES;
    let mut buf = vec![0x5Au8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = prefix_bytes + r * row_bytes + sb * GGML_Q5_K_BLOCK_BYTES;
            let d_val = 0.0004 + ((rng.next_u32() % 15) as f32) * 0.0001;
            let dmin_val = 0.0002 + ((rng.next_u32() % 13) as f32) * 0.0001;
            buf[off..off + 2].copy_from_slice(&f32_to_f16_rne(d_val).to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&f32_to_f16_rne(dmin_val).to_le_bytes());
            for s in 0..12 {
                buf[off + 4 + s] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..32 {
                buf[off + 16 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..128 {
                buf[off + 48 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

fn build_q6_k_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    let num_sb = k / GGML_Q6_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q6_K_BLOCK_BYTES;
    let mut buf = vec![0x66u8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = prefix_bytes + r * row_bytes + sb * GGML_Q6_K_BLOCK_BYTES;
            for i in 0..128 {
                buf[off + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..64 {
                buf[off + 128 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..16 {
                let sc = ((rng.next_u32() % 41) as i32 - 20) as i8;
                buf[off + 192 + i] = sc as u8;
            }
            let raw_d = ((rng.next_u32() % 21) as i32 - 10) as f32 * 0.0005;
            let d_val = if raw_d == 0.0 { 0.001 } else { raw_d };
            buf[off + 208..off + 210].copy_from_slice(&f32_to_f16_rne(d_val).to_le_bytes());
        }
    }
    buf
}

fn build_q4_k_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    let num_sb = k / GGML_Q4_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q4_K_BLOCK_BYTES;
    let mut buf = vec![0x44u8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = prefix_bytes + r * row_bytes + sb * GGML_Q4_K_BLOCK_BYTES;
            let d_val = 0.0004 + ((rng.next_u32() % 15) as f32) * 0.0001;
            let dmin_val = 0.0002 + ((rng.next_u32() % 13) as f32) * 0.0001;
            buf[off..off + 2].copy_from_slice(&f32_to_f16_rne(d_val).to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&f32_to_f16_rne(dmin_val).to_le_bytes());
            for s in 0..12 {
                buf[off + 4 + s] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..128 {
                buf[off + 16 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

fn build_iq4_xs_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    let num_sb = k / GGML_IQ4_XS_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_IQ4_XS_BLOCK_BYTES;
    let mut buf = vec![0x4Au8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = prefix_bytes + r * row_bytes + sb * GGML_IQ4_XS_BLOCK_BYTES;
            let d_val = 0.00015 + ((rng.next_u32() % 9) as f32) * 0.00005;
            buf[off..off + 2].copy_from_slice(&f32_to_f16_rne(d_val).to_le_bytes());
            let scales_h = (rng.next_u32() & 0xffff) as u16;
            buf[off + 2..off + 4].copy_from_slice(&scales_h.to_le_bytes());
            for i in 0..4 {
                buf[off + 4 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..128 {
                buf[off + 8 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

fn build_iq4_nl_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    let num_blocks = k / GGML_IQ4_NL_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_IQ4_NL_BLOCK_BYTES;
    let mut buf = vec![0x4Eu8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for b in 0..num_blocks {
            let off = prefix_bytes + r * row_bytes + b * GGML_IQ4_NL_BLOCK_BYTES;
            let raw_d = ((rng.next_u32() % 21) as i32 - 10) as f32 * 0.0004;
            let d_val = if raw_d == 0.0 { 0.0008 } else { raw_d };
            buf[off..off + 2].copy_from_slice(&f32_to_f16_rne(d_val).to_le_bytes());
            for i in 0..16 {
                buf[off + 2 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

fn build_iq3_s_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    let num_sb = k / GGML_IQ3_S_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_IQ3_S_BLOCK_BYTES;
    let mut buf = vec![0x35u8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = prefix_bytes + r * row_bytes + sb * GGML_IQ3_S_BLOCK_BYTES;
            let d_val = 0.0004 + ((rng.next_u32() % 11) as f32) * 0.0001;
            buf[off..off + 2].copy_from_slice(&f32_to_f16_rne(d_val).to_le_bytes());
            for i in 0..64 {
                buf[off + 2 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..8 {
                buf[off + 66 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..32 {
                buf[off + 74 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..4 {
                buf[off + 106 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

fn build_q2_0_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    let num_blocks = k / GGML_Q2_0_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_Q2_0_BLOCK_BYTES;
    let mut buf = vec![0x20u8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for b in 0..num_blocks {
            let off = prefix_bytes + r * row_bytes + b * GGML_Q2_0_BLOCK_BYTES;
            let raw_d = ((rng.next_u32() % 41) as i32 - 20) as f32 * 0.005;
            let d_val = if raw_d == 0.0 { 0.01 } else { raw_d };
            buf[off..off + 2].copy_from_slice(&f32_to_f16_rne(d_val).to_le_bytes());
            for i in 0..16 {
                buf[off + 2 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

fn build_ggml_dense_bytes(
    format: GgmlWeightFormat,
    rows: usize,
    k: usize,
    prefix_bytes: usize,
    seed: u64,
) -> Vec<u8> {
    match format {
        GgmlWeightFormat::Q8_0 => build_q8_0_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Q5K => build_q5_k_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Q6K => build_q6_k_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Q4K => build_q4_k_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Iq4Xs => build_iq4_xs_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Iq4Nl => build_iq4_nl_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Iq3S => build_iq3_s_bytes(rows, k, prefix_bytes, seed),
        GgmlWeightFormat::Q2_0 => build_q2_0_bytes(rows, k, prefix_bytes, seed),
    }
}

fn dequant_q8_0_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_blocks = k / GGML_Q8_0_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_Q8_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(k);
    for b in 0..num_blocks {
        let off = base_off + row * row_bytes + b * GGML_Q8_0_BLOCK_BYTES;
        let d = f16_to_f64(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        for i in 0..GGML_Q8_0_BLOCK_ELEMS {
            out.push(d * f64::from(bytes[off + 2 + i] as i8));
        }
    }
    out
}

fn dequant_q5_k_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_sb = k / GGML_Q5_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q5_K_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for sb in 0..num_sb {
        let off = base_off + row * row_bytes + sb * GGML_Q5_K_BLOCK_BYTES;
        let d = f16_to_f64(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        let dmin = f16_to_f64(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]));
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&bytes[off + 4..off + 16]);
        let qh = &bytes[off + 16..off + 48];
        let qs = &bytes[off + 48..off + 176];
        for is in 0..8 {
            let (sc, m) = get_scale_min_k4(is, &scales);
            let dl = d * f64::from(sc);
            let ml = dmin * f64::from(m);
            let p = is / 2;
            let is_hi = is & 1;
            let qh_mask = 1u8 << is;
            for l in 0..32 {
                let q_lo = if is_hi == 0 {
                    qs[p * 32 + l] & 0x0f
                } else {
                    qs[p * 32 + l] >> 4
                };
                let q_hi = if (qh[l] & qh_mask) != 0 { 16 } else { 0 };
                out[sb * 256 + is * 32 + l] = dl * f64::from(q_lo + q_hi) - ml;
            }
        }
    }
    out
}

fn dequant_q6_k_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_sb = k / GGML_Q6_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q6_K_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for sb in 0..num_sb {
        let off = base_off + row * row_bytes + sb * GGML_Q6_K_BLOCK_BYTES;
        let d = f16_to_f64(u16::from_le_bytes([bytes[off + 208], bytes[off + 209]]));
        for h in 0..2 {
            let ql = &bytes[off + h * 64..off + h * 64 + 64];
            let qh = &bytes[off + 128 + h * 32..off + 128 + h * 32 + 32];
            let sc = &bytes[off + 192 + h * 8..off + 192 + h * 8 + 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i8) - 32;
                let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;
                let base = sb * 256 + h * 128 + l;
                out[base] = d * f64::from(sc[is] as i8) * f64::from(q1);
                out[base + 32] = d * f64::from(sc[is + 2] as i8) * f64::from(q2);
                out[base + 64] = d * f64::from(sc[is + 4] as i8) * f64::from(q3);
                out[base + 96] = d * f64::from(sc[is + 6] as i8) * f64::from(q4);
            }
        }
    }
    out
}

fn dequant_q4_k_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_sb = k / GGML_Q4_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q4_K_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for sb in 0..num_sb {
        let off = base_off + row * row_bytes + sb * GGML_Q4_K_BLOCK_BYTES;
        let d = f16_to_f64(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        let dmin = f16_to_f64(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]));
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&bytes[off + 4..off + 16]);
        let qs = &bytes[off + 16..off + 144];
        for is in 0..8 {
            let (sc, m) = get_scale_min_k4(is, &scales);
            let dl = d * f64::from(sc);
            let ml = dmin * f64::from(m);
            let p = is / 2;
            let is_hi = is & 1;
            for l in 0..32 {
                let q = if is_hi == 0 {
                    qs[p * 32 + l] & 0x0f
                } else {
                    qs[p * 32 + l] >> 4
                };
                out[sb * 256 + is * 32 + l] = dl * f64::from(q) - ml;
            }
        }
    }
    out
}

fn dequant_iq4_xs_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_sb = k / GGML_IQ4_XS_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_IQ4_XS_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for sb in 0..num_sb {
        let off = base_off + row * row_bytes + sb * GGML_IQ4_XS_BLOCK_BYTES;
        let d = f16_to_f64(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        let scales_h = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
        let scales_l = &bytes[off + 4..off + 8];
        let qs = &bytes[off + 8..off + 136];
        for ib in 0..8 {
            let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f)
                | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
            let dl = d * f64::from(ls - 32);
            for j in 0..16 {
                let b = qs[ib * 16 + j];
                out[sb * 256 + ib * 32 + j] = dl * f64::from(KVALUES_IQ4_NL[usize::from(b & 0x0f)]);
                out[sb * 256 + ib * 32 + j + 16] =
                    dl * f64::from(KVALUES_IQ4_NL[usize::from(b >> 4)]);
            }
        }
    }
    out
}

fn dequant_iq4_nl_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_blocks = k / GGML_IQ4_NL_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_IQ4_NL_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for blk in 0..num_blocks {
        let off = base_off + row * row_bytes + blk * GGML_IQ4_NL_BLOCK_BYTES;
        let d = f16_to_f64(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        let qs = &bytes[off + 2..off + 18];
        for j in 0..16 {
            out[blk * 32 + j] = d * f64::from(KVALUES_IQ4_NL[usize::from(qs[j] & 0x0f)]);
            out[blk * 32 + j + 16] = d * f64::from(KVALUES_IQ4_NL[usize::from(qs[j] >> 4)]);
        }
    }
    out
}

fn dequant_iq3_s_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_sb = k / GGML_IQ3_S_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_IQ3_S_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for sb in 0..num_sb {
        let off = base_off + row * row_bytes + sb * GGML_IQ3_S_BLOCK_BYTES;
        let d = f16_to_f64(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        let qs = &bytes[off + 2..off + 66];
        let qh = &bytes[off + 66..off + 74];
        let signs = &bytes[off + 74..off + 106];
        let scales = &bytes[off + 106..off + 110];
        for ib32 in 0..8 {
            let sc_byte = scales[ib32 / 2];
            let sc4 = if ib32 % 2 == 0 {
                sc_byte & 0x0f
            } else {
                sc_byte >> 4
            };
            let db = d * f64::from(1 + 2 * i32::from(sc4));
            for q in 0..8 {
                let idx = usize::from(qs[ib32 * 8 + q]) | (usize::from((qh[ib32] >> q) & 1) << 8);
                let g = IQ3_S_GRID[idx];
                let sbyte = signs[ib32 * 4 + q / 2];
                let s_shift = (q & 1) * 4;
                for j in 0..4 {
                    let val = f64::from((g >> (4 * j)) & 0x0f);
                    let sgn = if ((sbyte >> (s_shift + j)) & 1) != 0 {
                        -1.0f64
                    } else {
                        1.0f64
                    };
                    out[sb * 256 + ib32 * 32 + q * 4 + j] = db * val * sgn;
                }
            }
        }
    }
    out
}

fn dequant_q2_0_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_blocks = k / GGML_Q2_0_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_Q2_0_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for blk in 0..num_blocks {
        let off = base_off + row * row_bytes + blk * GGML_Q2_0_BLOCK_BYTES;
        let d = f16_to_f64(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        let qs = &bytes[off + 2..off + 18];
        for j in 0..64 {
            let q = i32::from((qs[j / 4] >> ((j % 4) * 2)) & 3);
            out[blk * 64 + j] = f64::from(q - 1) * d;
        }
    }
    out
}

fn dequant_ggml_dense_row_f64(
    format: GgmlWeightFormat,
    bytes: &[u8],
    base_off: usize,
    row: usize,
    k: usize,
) -> Vec<f64> {
    match format {
        GgmlWeightFormat::Q8_0 => dequant_q8_0_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Q5K => dequant_q5_k_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Q6K => dequant_q6_k_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Q4K => dequant_q4_k_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Iq4Xs => dequant_iq4_xs_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Iq4Nl => dequant_iq4_nl_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Iq3S => dequant_iq3_s_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Q2_0 => dequant_q2_0_row_f64(bytes, base_off, row, k),
    }
}

fn expected_dense_metal3_backend(format: GgmlWeightFormat, rows: usize) -> GgmlLinearBackend {
    use GgmlLinearBackend as B;
    use GgmlWeightFormat as F;
    match (format, rows) {
        (F::Q8_0, 1) => B::Q8_0GemvR1,
        (F::Q8_0, 2..=4) => B::Q8_0GemvR4,
        (F::Q8_0, 5..=8) => B::Q8_0SkinnyR8,
        (F::Q8_0, 9..=319) => B::Q8_0MatmulM64,
        (F::Q8_0, _) => B::Q8_0TiledF16,
        (F::Q5K, 1) => B::Q5KGemvR1,
        (F::Q5K, 2..=8) => B::Q5KSkinnyR8,
        (F::Q5K, 9..=319) => B::Q5KMatmulM64,
        (F::Q5K, _) => B::Q5KTiledF16,
        (F::Q6K, 1) => B::Q6KGemvR1,
        (F::Q6K, 2..=8) => B::Q6KSkinnyR8,
        (F::Q6K, 9..=319) => B::Q6KMatmulM64,
        (F::Q6K, _) => B::Q6KTiledF16,
        (F::Q4K, 1) => B::Q4KGemvR1,
        (F::Q4K, 2..=8) => B::Q4KSkinnyR8,
        (F::Q4K, 9..=319) => B::Q4KMatmulM64,
        (F::Q4K, _) => B::Q4KTiledF16,
        (F::Iq4Xs, 1) => B::Iq4XsGemvR1,
        (F::Iq4Xs, 2..=8) => B::Iq4XsSkinnyR8,
        (F::Iq4Xs, 9..=319) => B::Iq4XsMatmulM64,
        (F::Iq4Xs, _) => B::Iq4XsTiledF16,
        (F::Iq4Nl, 1) => B::Iq4NlGemvR1,
        (F::Iq4Nl, 2..=4) => B::Iq4NlGemvR4,
        (F::Iq4Nl, 5..=8) => B::Iq4NlSkinnyR8,
        (F::Iq4Nl, 9..=319) => B::Iq4NlMatmulM64,
        (F::Iq4Nl, _) => B::Iq4NlTiledF16,
        (F::Iq3S, 1) => B::Iq3SGemvR1,
        (F::Iq3S, 2..=8) => B::Iq3SSkinnyR8,
        (F::Iq3S, 9..=319) => B::Iq3SMatmulM64,
        (F::Iq3S, _) => B::Iq3STiledF16,
        (F::Q2_0, 1) => B::Q2_0GemvR1,
        (F::Q2_0, 2..=4) => B::Q2_0GemvR4,
        (F::Q2_0, 5..=8) => B::Q2_0SkinnyR8,
        (F::Q2_0, 9..=319) => B::Q2_0MatmulM64,
        (F::Q2_0, _) => B::Q2_0TiledF16,
    }
}

fn expected_dense_tensor_backend(format: GgmlWeightFormat, rows: usize) -> GgmlLinearBackend {
    use GgmlLinearBackend as B;
    use GgmlTensorTileM as T;
    use GgmlWeightFormat as F;
    match (format, T::for_rows(rows)) {
        (F::Q8_0, T::M16) => B::Q8_0TensorM16,
        (F::Q8_0, T::M32) => B::Q8_0TensorM32,
        (F::Q8_0, T::M64) => B::Q8_0TensorM64,
        (F::Q5K, T::M16) => B::Q5KTensorM16,
        (F::Q5K, T::M32) => B::Q5KTensorM32,
        (F::Q5K, T::M64) => B::Q5KTensorM64,
        (F::Q6K, T::M16) => B::Q6KTensorM16,
        (F::Q6K, T::M32) => B::Q6KTensorM32,
        (F::Q6K, T::M64) => B::Q6KTensorM64,
        (F::Q4K, T::M16) => B::Q4KTensorM16,
        (F::Q4K, T::M32) => B::Q4KTensorM32,
        (F::Q4K, T::M64) => B::Q4KTensorM64,
        (F::Iq4Xs, T::M16) => B::Iq4XsTensorM16,
        (F::Iq4Xs, T::M32) => B::Iq4XsTensorM32,
        (F::Iq4Xs, T::M64) => B::Iq4XsTensorM64,
        (F::Iq4Nl, T::M16) => B::Iq4NlTensorM16,
        (F::Iq4Nl, T::M32) => B::Iq4NlTensorM32,
        (F::Iq4Nl, T::M64) => B::Iq4NlTensorM64,
        (F::Iq3S, T::M16) => B::Iq3STensorM16,
        (F::Iq3S, T::M32) => B::Iq3STensorM32,
        (F::Iq3S, T::M64) => B::Iq3STensorM64,
        (F::Q2_0, T::M16) => B::Q2_0TensorM16,
        (F::Q2_0, T::M32) => B::Q2_0TensorM32,
        (F::Q2_0, T::M64) => B::Q2_0TensorM64,
    }
}

pub(super) fn verify_ggml_dense_linear(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.5e-2;
    const TOL_REL: f32 = 1.5e-2;

    let mut kernels =
        required_ggml_linear_kernels(&GgmlWeightFormat::ALL, HardwareTier::BaselineMma);
    for k in required_ggml_embed_kernels(&GgmlWeightFormat::ALL) {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    for &k in GGML_DEQUANT_KERNELS
        .iter()
        .chain(GGML_LINEAR_KERNELS.iter())
    {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    let device = open_device(&kernels)?;
    if !device.supports_f16_matmul_mma_tiled() {
        return Err("supports_f16_matmul_mma_tiled must be true cross-family".to_owned());
    }

    // 0. PSO occupancy (>= 256) and static TG SRAM checks across all Metal 3.1 dense/dequant
    //    PSOs (<= 9,728 B) and Apple10+ Metal 4 tensor PSOs (<= 4,608 B).
    for &kernel in GGML_DEQUANT_KERNELS
        .iter()
        .chain(GGML_LINEAR_KERNELS.iter())
    {
        let max_tg = device
            .max_threads_per_threadgroup(kernel)
            .ok_or_else(|| format!("missing Metal 3.1 GGML PSO {kernel}"))?;
        if max_tg < 256 {
            return Err(format!(
                "{kernel} maxTotalThreadsPerThreadgroup={max_tg} < 256"
            ));
        }
        let sram = device
            .kernel_static_threadgroup_memory_length(kernel)
            .ok_or_else(|| format!("missing static TG SRAM length for {kernel}"))?;
        if sram > 9_728 {
            return Err(format!(
                "{kernel} static_threadgroup_memory_length={sram} B > 9728 B"
            ));
        }
    }
    for &kernel in &[
        GGML_Q5_K_F16_SKINNY_R8_KERNEL,
        GGML_Q6_K_F16_SKINNY_R8_KERNEL,
        GGML_Q4_K_F16_SKINNY_R8_KERNEL,
        GGML_IQ4_XS_F16_SKINNY_R8_KERNEL,
        GGML_IQ3_S_F16_SKINNY_R8_KERNEL,
        GGML_GATE_UP_SWIGLU_Q5_K_F16_SKINNY_R8_KERNEL,
        GGML_GATE_UP_SWIGLU_Q6_K_F16_SKINNY_R8_KERNEL,
        GGML_GATE_UP_SWIGLU_Q4_K_F16_SKINNY_R8_KERNEL,
        GGML_GATE_UP_SWIGLU_IQ4_XS_F16_SKINNY_R8_KERNEL,
        GGML_GATE_UP_SWIGLU_IQ3_S_F16_SKINNY_R8_KERNEL,
    ] {
        let sram = device
            .kernel_static_threadgroup_memory_length(kernel)
            .ok_or_else(|| format!("missing static TG SRAM length for {kernel}"))?;
        if sram > 9_472 {
            return Err(format!(
                "{kernel} static_threadgroup_memory_length={sram} B > 9472 B"
            ));
        }
    }
    if device.supports_ggml_linear_tensor() {
        for &kernel in GGML_LINEAR_TENSOR_KERNELS {
            let max_tg = device
                .max_threads_per_threadgroup(kernel)
                .ok_or_else(|| format!("missing Apple10 GGML linear tensor PSO {kernel}"))?;
            if max_tg < 256 {
                return Err(format!(
                    "{kernel} maxTotalThreadsPerThreadgroup={max_tg} < 256"
                ));
            }
            let sram = device
                .kernel_static_threadgroup_memory_length(kernel)
                .ok_or_else(|| format!("missing static TG SRAM length for {kernel}"))?;
            if sram > 4_608 {
                return Err(format!(
                    "{kernel} static_threadgroup_memory_length={sram} B > 4608 B"
                ));
            }
        }
    }

    let mut tracker = ParityTracker::new(inject_perturbation);

    // 1. Golden `llama.cpp` `fd36a77cf` dequant + GPU embed/dequant/linear parity across the 6 new formats.
    let golden_fixtures: &[(GgmlWeightFormat, &[u8], &[u32])] = &[
        (
            GgmlWeightFormat::Q6K,
            &GOLDEN_DENSE_Q6_K_BYTES,
            &GOLDEN_DENSE_Q6_K_F32_BITS,
        ),
        (
            GgmlWeightFormat::Q4K,
            &GOLDEN_DENSE_Q4_K_BYTES,
            &GOLDEN_DENSE_Q4_K_F32_BITS,
        ),
        (
            GgmlWeightFormat::Iq4Xs,
            &GOLDEN_DENSE_IQ4_XS_BYTES,
            &GOLDEN_DENSE_IQ4_XS_F32_BITS,
        ),
        (
            GgmlWeightFormat::Iq4Nl,
            &GOLDEN_DENSE_IQ4_NL_BYTES,
            &GOLDEN_DENSE_IQ4_NL_F32_BITS,
        ),
        (
            GgmlWeightFormat::Iq3S,
            &GOLDEN_DENSE_IQ3_S_BYTES,
            &GOLDEN_DENSE_IQ3_S_F32_BITS,
        ),
        (
            GgmlWeightFormat::Q2_0,
            &GOLDEN_DENSE_Q2_0_BYTES,
            &GOLDEN_DENSE_Q2_0_F32_BITS,
        ),
    ];

    for &(format, golden_bytes, golden_bits) in golden_fixtures {
        let k = golden_bits.len();
        let cpu_f64 = dequant_ggml_dense_row_f64(format, golden_bytes, 0, 0, k);
        for (i, &bits) in golden_bits.iter().enumerate() {
            let llama_f32 = f32::from_bits(bits);
            let diff = (cpu_f64[i] - f64::from(llama_f32)).abs();
            if diff > 1.0e-6 + 1.0e-6 * f64::from(llama_f32.abs()) {
                return Err(format!(
                    "CPU ref vs llama.cpp mismatch for {format:?} elem {i}: cpu={}, llama={llama_f32}",
                    cpu_f64[i]
                ));
            }
        }

        let byte_offset = 66usize; // % 4 == 2
        let mut padded_w = vec![0xA5u8; byte_offset];
        for _ in 0..64 {
            padded_w.extend_from_slice(golden_bytes);
        }
        let w_buf = device
            .buffer_from_bytes(&padded_w)
            .map_err(|e| gpu_err("golden w", e))?;
        let tok_ids: [u32; 2] = [0, 37];
        let tok_bytes: Vec<u8> = tok_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        let tok_buf = device
            .buffer_from_bytes(&tok_bytes)
            .map_err(|e| gpu_err("golden tok", e))?;
        let emb_out = device
            .buffer(2 * k * size_of::<f32>())
            .map_err(|e| gpu_err("golden emb out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("golden emb enc", e))?;
        encode_ggml_embed_gather(
            &enc,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            &tok_buf,
            &emb_out,
            2,
            k,
            64,
        )
        .map_err(|e| gpu_err("golden embed_gather", e))?;
        enc.finish().map_err(|e| gpu_err("golden emb fin", e))?;

        let mut got_emb = read_f32_vec(&emb_out, 2 * k)?;
        let mut want_emb = Vec::with_capacity(2 * k);
        for _ in 0..2 {
            for &bits in golden_bits {
                want_emb.push(f32::from_bits(bits));
            }
        }
        tracker.record(
            &format!("golden_llama_cpp_embed({format:?})"),
            &want_emb,
            &mut got_emb,
            2.0e-5,
            2.0e-5,
        )?;

        let out_tiled = device
            .buffer(64 * k * size_of::<u16>())
            .map_err(|e| gpu_err("golden tiled out", e))?;
        let enc = device
            .encode()
            .map_err(|e| gpu_err("golden tiled enc", e))?;
        encode_ggml_dequant_f16_panel(
            &enc,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            64,
            k,
            0,
            &out_tiled,
        )
        .map_err(|e| gpu_err("golden dequant_f16_panel", e))?;
        enc.finish().map_err(|e| gpu_err("golden tiled fin", e))?;
        let tiled_u16 = read_u16_vec(&out_tiled, 64 * k)?;
        let mut got_tiled = Vec::with_capacity(64 * k);
        let mut want_tiled = Vec::with_capacity(64 * k);
        for c in 0..64 {
            for (i, &bits) in golden_bits.iter().enumerate() {
                let elem_idx = i * GGML_TILE_COLS + c;
                got_tiled.push(f16_to_f32(tiled_u16[elem_idx]));
                want_tiled.push(f16_to_f32(f32_to_f16_rne(f32::from_bits(bits))));
            }
        }
        tracker.record(
            &format!("golden_llama_cpp_dequant_tiled({format:?})"),
            &want_tiled,
            &mut got_tiled,
            2.0e-3,
            2.0e-3,
        )?;

        let golden_f64: Vec<f64> = golden_bits
            .iter()
            .map(|&b| f64::from(f32::from_bits(b)))
            .collect();
        for &m in &[1usize, 3, 8, 16] {
            let x_f32 = prng_f32(m * k, 0xCAFE_0000 + m as u64, 0.5);
            let x_buf = device
                .buffer_from_bytes(&f32_bytes(&x_f32))
                .map_err(|e| gpu_err("golden x", e))?;
            let x_half = device
                .buffer(m * k * size_of::<u16>())
                .map_err(|e| gpu_err("golden x_half", e))?;
            let out_buf = device
                .buffer(m * 64 * size_of::<f32>())
                .map_err(|e| gpu_err("golden out", e))?;
            let enc = device.encode().map_err(|e| gpu_err("golden lin enc", e))?;
            encode_ggml_linear(
                &enc,
                GgmlLinearShape::new(format, m, 64, k).map_err(|e| gpu_err("golden shape", e))?,
                &x_buf,
                GgmlWeight::new(format, &w_buf, byte_offset as u64),
                &out_buf,
                GgmlLinearScratch {
                    x_half: Some(&x_half),
                    w_tiled: None,
                },
            )
            .map_err(|e| gpu_err("golden linear", e))?;
            enc.finish().map_err(|e| gpu_err("golden lin fin", e))?;

            let mut got = read_f32_vec(&out_buf, m * 64)?;
            let mut want = vec![0.0f32; m * 64];
            let f16_path = m >= 5;
            for r in 0..m {
                let mut acc = 0.0f64;
                for (&xv, &wv) in x_f32[r * k..(r + 1) * k].iter().zip(golden_f64.iter()) {
                    if f16_path {
                        acc +=
                            f16_to_f64(f32_to_f16_rne(xv)) * f16_to_f64(f32_to_f16_rne(wv as f32));
                    } else {
                        acc += f64::from(xv) * wv;
                    }
                }
                for c in 0..64 {
                    want[r * 64 + c] = acc as f32;
                }
            }
            let (ta, tr) = if f16_path {
                (3.0e-3, 3.0e-3)
            } else {
                (1.0e-3, 1.0e-3)
            };
            tracker.record(
                &format!("golden_llama_cpp_linear({format:?},M={m})"),
                &want,
                &mut got,
                ta,
                tr,
            )?;
        }
    }

    // 2. Direct `N`-paneled `dequant_f16_tiled` check across all 8 formats with non-zero
    //    `start_row` & `% 4 == 2` `u64` offset.
    for &(format, total_n, k, byte_offset, start_row, n_panel) in &[
        (
            GgmlWeightFormat::Q8_0,
            256usize,
            288usize,
            1026usize,
            64usize,
            128usize,
        ),
        (GgmlWeightFormat::Q5K, 256, 512, 514, 128, 128),
        (GgmlWeightFormat::Q6K, 192, 256, 514, 64, 128),
        (GgmlWeightFormat::Q4K, 192, 512, 258, 64, 128),
        (GgmlWeightFormat::Iq4Xs, 192, 256, 130, 64, 128),
        (GgmlWeightFormat::Iq4Nl, 192, 160, 1026, 64, 128),
        (GgmlWeightFormat::Iq3S, 192, 256, 770, 64, 128),
        (GgmlWeightFormat::Q2_0, 192, 192, 514, 64, 128),
    ] {
        let raw = build_ggml_dense_bytes(format, total_n, k, byte_offset, 0xA101);
        let w_buf = device
            .buffer_from_bytes(&raw)
            .map_err(|e| gpu_err("dequant w", e))?;
        let out_tiled = device
            .buffer(n_panel * k * size_of::<u16>())
            .map_err(|e| gpu_err("dequant out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("dequant enc", e))?;
        encode_ggml_dequant_f16_panel(
            &enc,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            n_panel,
            k,
            start_row,
            &out_tiled,
        )
        .map_err(|e| gpu_err("encode_ggml_dequant_f16_panel", e))?;
        enc.finish().map_err(|e| gpu_err("dequant finish", e))?;

        let raw_out = read_u16_vec(&out_tiled, n_panel * k)?;
        let mut got = Vec::with_capacity(n_panel * k);
        let mut want = Vec::with_capacity(n_panel * k);
        for local_c in 0..n_panel {
            let ref_row =
                dequant_ggml_dense_row_f64(format, &raw, byte_offset, start_row + local_c, k);
            let col_tile = local_c / GGML_TILE_COLS;
            let c_in_tile = local_c % GGML_TILE_COLS;
            for (kk, &rv) in ref_row.iter().enumerate() {
                let elem_idx = (col_tile * k + kk) * GGML_TILE_COLS + c_in_tile;
                got.push(f16_to_f32(raw_out[elem_idx]));
                want.push(f16_to_f32(f32_to_f16_rne(rv as f32)));
            }
        }
        tracker.record(
            &format!("ggml_dequant_f16_tiled({format:?},k={k},off={byte_offset})"),
            &want,
            &mut got,
            2.0e-3,
            2.0e-3,
        )?;
    }

    // 3. All 8 formats across Metal 3.1 (`_r1`, `_r4`/`grid.y=rows`, `_r8`, `_m64`,
    //    N-paneled `dequant_f16_tiled -> f16_matmul_mma_tiled`) and Apple10 Metal 4
    //    (`_tensor_m16`, `_tensor_m32`, `_tensor_m64`), covering `% 4 == 2` row strides
    //    (`K in {64, 96, 160, 192, 256, 288, 640, 768}`) and unaligned `N = 324`.
    let format_configs: &[(GgmlWeightFormat, &[usize], usize)] = &[
        (GgmlWeightFormat::Q8_0, &[96, 160, 288], 1026),
        (GgmlWeightFormat::Q5K, &[256, 768], 514),
        (GgmlWeightFormat::Q6K, &[256, 768], 514),
        (GgmlWeightFormat::Q4K, &[256, 768], 258),
        (GgmlWeightFormat::Iq4Xs, &[256, 768], 130),
        (GgmlWeightFormat::Iq4Nl, &[96, 160, 640], 1026),
        (GgmlWeightFormat::Iq3S, &[256, 768], 770),
        (GgmlWeightFormat::Q2_0, &[64, 192, 640, 768], 514),
    ];

    for (fmt_idx, &(format, ks, byte_offset)) in format_configs.iter().enumerate() {
        for (k_idx, &k) in ks.iter().enumerate() {
            let row_bytes = format.row_bytes(k).map_err(|e| gpu_err("row_bytes", e))?;
            if matches!(
                (format, k),
                (GgmlWeightFormat::Q8_0, 96 | 160 | 288)
                    | (GgmlWeightFormat::Q6K, 256 | 768)
                    | (GgmlWeightFormat::Iq4Nl, 96 | 160)
                    | (GgmlWeightFormat::Iq3S, 256 | 768)
                    | (GgmlWeightFormat::Q2_0, 64 | 192)
            ) && row_bytes % 4 != 2
            {
                return Err(format!(
                    "expected {format:?} K={k} row_bytes % 4 == 2, got {row_bytes}"
                ));
            }
            if format == GgmlWeightFormat::Q2_0 && k == 64 && row_bytes != 18 {
                return Err(format!(
                    "expected single-block Q2_0 K=64 row_bytes == 18, got {row_bytes}"
                ));
            }

            let regime_shapes: &[(usize, usize)] = if k_idx == 0 {
                &[
                    (1, 324),
                    (3, 24),
                    (8, 324),
                    (16, 128),
                    (16, 324),
                    (31, 324),
                    (65, 324),
                    (320, 324),
                ]
            } else {
                &[(1, 324), (3, 73), (8, 324), (16, 324), (320, 324)]
            };

            for (s_idx, &(m, n)) in regime_shapes.iter().enumerate() {
                let seed =
                    0x10_0000 + (fmt_idx as u64) * 1000 + (k_idx as u64) * 100 + s_idx as u64;
                let raw_w = build_ggml_dense_bytes(format, n, k, byte_offset, seed);
                let x_f32 = prng_f32(m * k, 0x30_0000 + seed, 1.0);

                let x_buf = device
                    .buffer_from_bytes(&f32_bytes(&x_f32))
                    .map_err(|e| gpu_err("x_buf", e))?;
                let w_buf = device
                    .buffer_from_bytes(&raw_w)
                    .map_err(|e| gpu_err("w_buf", e))?;
                let out_buf = device
                    .buffer(m * n * size_of::<f32>())
                    .map_err(|e| gpu_err("out_buf", e))?;
                let needs_x_half = m >= 5 || (m >= 2 && format.block_elems() == 256);
                let x_half_buf = if needs_x_half {
                    Some(
                        device
                            .buffer(m * k * size_of::<u16>())
                            .map_err(|e| gpu_err("x_half", e))?,
                    )
                } else {
                    None
                };
                // Size scratch to 128 cols so N = 324 forces 2x128 + 1x64 panels + 4-col _m64 tail.
                let w_tiled_scratch = if m >= 320 {
                    let scratch_bytes = 128 * k * size_of::<u16>();
                    if ggml_panel_cols(n, k, scratch_bytes) != 128 {
                        return Err(format!("expected 128-col panel split for n={n}, k={k}"));
                    }
                    Some(
                        device
                            .buffer(scratch_bytes)
                            .map_err(|e| gpu_err("w_tiled", e))?,
                    )
                } else {
                    None
                };

                let shape =
                    GgmlLinearShape::new(format, m, n, k).map_err(|e| gpu_err("shape", e))?;
                let enc = device.encode().map_err(|e| gpu_err("linear enc", e))?;
                let backend = encode_ggml_linear(
                    &enc,
                    shape,
                    &x_buf,
                    GgmlWeight::new(format, &w_buf, byte_offset as u64),
                    &out_buf,
                    GgmlLinearScratch {
                        x_half: x_half_buf.as_ref(),
                        w_tiled: (!device.supports_ggml_linear_tensor())
                            .then_some(w_tiled_scratch.as_ref())
                            .flatten(),
                    },
                )
                .map_err(|e| gpu_err("encode_ggml_linear", e))?;
                enc.finish().map_err(|e| gpu_err("linear finish", e))?;

                let expected_backend = if device.supports_ggml_linear_tensor() && m >= 9 {
                    expected_dense_tensor_backend(format, m)
                } else {
                    expected_dense_metal3_backend(format, m)
                };
                if backend != expected_backend {
                    return Err(format!(
                        "unexpected backend for {format:?} M={m} N={n} K={k}: got {backend:?}, expected {expected_backend:?}"
                    ));
                }

                // Also explicitly verify the universal Metal 3.1 path on Apple10 hosts for M >= 9.
                if device.supports_ggml_linear_tensor() && m >= 9 {
                    let out_m3 = device
                        .buffer(m * n * size_of::<f32>())
                        .map_err(|e| gpu_err("out_m3", e))?;
                    let enc_m3 = device.encode().map_err(|e| gpu_err("m3 enc", e))?;
                    let m3_backend = encode_ggml_linear_f16_metal3(
                        &enc_m3,
                        shape,
                        x_half_buf.as_ref().expect("x_half allocated for m >= 9"),
                        GgmlWeight::new(format, &w_buf, byte_offset as u64),
                        &out_m3,
                        w_tiled_scratch.as_ref(),
                    )
                    .map_err(|e| gpu_err("encode_ggml_linear_f16_metal3", e))?;
                    enc_m3.finish().map_err(|e| gpu_err("m3 finish", e))?;
                    let expected_m3 = expected_dense_metal3_backend(format, m);
                    if m3_backend != expected_m3 {
                        return Err(format!(
                            "unexpected Metal 3.1 backend for {format:?} M={m} N={n} K={k}: got {m3_backend:?}, expected {expected_m3:?}"
                        ));
                    }
                    let mut got_m3 = read_f32_vec(&out_m3, m * n)?;
                    let got_m4 = read_f32_vec(&out_buf, m * n)?;
                    tracker.record(
                        &format!("ggml_linear_m4_vs_m3({format:?},M={m},N={n},K={k})"),
                        &got_m4,
                        &mut got_m3,
                        3.0e-3,
                        3.0e-3,
                    )?;
                }

                let mut got = read_f32_vec(&out_buf, m * n)?;
                let w_rows: Vec<Vec<f64>> = (0..n)
                    .map(|c| dequant_ggml_dense_row_f64(format, &raw_w, byte_offset, c, k))
                    .collect();
                let mut want_f64 = vec![0.0f32; m * n];
                let mut want_f16_ops = vec![0.0f32; m * n];
                let f16_path = needs_x_half;
                for r in 0..m {
                    let x_row = &x_f32[r * k..(r + 1) * k];
                    for c in 0..n {
                        let mut acc_f64 = 0.0f64;
                        let mut acc_f16 = 0.0f64;
                        for (&xv, &wv) in x_row.iter().zip(w_rows[c].iter()) {
                            acc_f64 += f64::from(xv) * wv;
                            if f16_path {
                                let xh = f16_to_f64(f32_to_f16_rne(xv));
                                let wh = f16_to_f64(f32_to_f16_rne(wv as f32));
                                acc_f16 += xh * wh;
                            }
                        }
                        want_f64[r * n + c] = acc_f64 as f32;
                        want_f16_ops[r * n + c] = if f16_path {
                            acc_f16 as f32
                        } else {
                            acc_f64 as f32
                        };
                    }
                }

                if f16_path {
                    tracker.record(
                        &format!("ggml_linear_f16ops({format:?},M={m},N={n},K={k})"),
                        &want_f16_ops,
                        &mut got,
                        3.0e-3,
                        3.0e-3,
                    )?;
                    let (a64, r64) = check_parity(
                        &format!("ggml_linear_f64({format:?},M={m},N={n},K={k})"),
                        &want_f64,
                        &mut got,
                        TOL_ABS,
                        TOL_REL,
                        false,
                    )?;
                    tracker.worst_abs = tracker.worst_abs.max(a64);
                    tracker.worst_rel = tracker.worst_rel.max(r64);
                } else {
                    tracker.record(
                        &format!("ggml_linear_f32({format:?},M={m},N={n},K={k})"),
                        &want_f64,
                        &mut got,
                        1.0e-3,
                        1.0e-3,
                    )?;
                }
            }
        }
    }

    // 4. Apple10+ Metal 4 `matmul2d` `0x7E00` NaN-tail isolation (`BM in {16, 32, 64}`) across
    //    all 8 formats with custom `start_row` & `out_stride` sentinel guard, plus `> 4 GiB`
    //    `u64` offset rejection and live execution across all 8 formats.
    let nan_specs: &[(GgmlWeightFormat, usize, usize)] = &[
        (GgmlWeightFormat::Q8_0, 288, 1026),
        (GgmlWeightFormat::Q5K, 512, 514),
        (GgmlWeightFormat::Q6K, 256, 514),
        (GgmlWeightFormat::Q4K, 256, 258),
        (GgmlWeightFormat::Iq4Xs, 256, 130),
        (GgmlWeightFormat::Iq4Nl, 160, 1026),
        (GgmlWeightFormat::Iq3S, 256, 770),
        (GgmlWeightFormat::Q2_0, 192, 514),
    ];

    if device.supports_ggml_linear_tensor() {
        let start_row = 19usize;
        let sentinel = -77_777.5f32;
        for (f_idx, &(format, k, byte_offset)) in nan_specs.iter().enumerate() {
            for &(m, n, tile_m) in &[
                (9usize, 130usize, GgmlTensorTileM::M16),
                (31usize, 324usize, GgmlTensorTileM::M32),
                (65usize, 130usize, GgmlTensorTileM::M64),
            ] {
                let raw_w = build_ggml_dense_bytes(
                    format,
                    start_row + n + 5,
                    k,
                    byte_offset,
                    0x5500 + (f_idx as u64) * 10 + m as u64,
                );
                let x_f32 = prng_f32(m * k, 0x5600 + (f_idx as u64) * 10 + m as u64, 1.0);
                let bm = tile_m.tile_rows();
                let padded_m = m.div_ceil(bm) * bm + bm;
                let mut x_half_u16 = vec![0x7E00u16; padded_m * k];
                for (i, &v) in x_f32.iter().enumerate() {
                    x_half_u16[i] = f32_to_f16_rne(v);
                }
                let out_stride = n + 17;
                let x_half_buf = device
                    .buffer_from_bytes(&u16_bytes(&x_half_u16))
                    .map_err(|e| gpu_err("nan_tail x_half", e))?;
                let w_buf = device
                    .buffer_from_bytes(&raw_w)
                    .map_err(|e| gpu_err("nan_tail w", e))?;
                let out_buf = device
                    .buffer_from_bytes(&f32_bytes(&vec![sentinel; m * out_stride]))
                    .map_err(|e| gpu_err("nan_tail out", e))?;

                let enc = device.encode().map_err(|e| gpu_err("nan_tail enc", e))?;
                encode_ggml_linear_tensor_f16(
                    &enc,
                    GgmlLinearShape::new(format, m, n, k)
                        .map_err(|e| gpu_err("nan_tail shape", e))?,
                    &x_half_buf,
                    GgmlWeight::new(format, &w_buf, byte_offset as u64),
                    &out_buf,
                    start_row,
                    out_stride,
                    tile_m,
                )
                .map_err(|e| gpu_err("encode_ggml_linear_tensor_f16", e))?;
                enc.finish().map_err(|e| gpu_err("nan_tail finish", e))?;

                let raw_got = read_f32_vec(&out_buf, m * out_stride)?;
                let mut got = Vec::with_capacity(m * n);
                let mut want = Vec::with_capacity(m * n);
                let w_rows: Vec<Vec<f64>> = (0..n)
                    .map(|c| {
                        dequant_ggml_dense_row_f64(format, &raw_w, byte_offset, start_row + c, k)
                    })
                    .collect();
                for r in 0..m {
                    for c in 0..n {
                        let v = raw_got[r * out_stride + c];
                        if !v.is_finite() {
                            return Err(format!(
                                "0x7E00 NaN tail leaked into ({r},{c}) for {format:?} {tile_m:?}"
                            ));
                        }
                        got.push(v);
                        let mut acc = 0.0f64;
                        for (&xv, &wv) in x_f32[r * k..(r + 1) * k].iter().zip(w_rows[c].iter()) {
                            acc += f16_to_f64(f32_to_f16_rne(xv))
                                * f16_to_f64(f32_to_f16_rne(wv as f32));
                        }
                        want.push(acc as f32);
                    }
                    for c in n..out_stride {
                        if raw_got[r * out_stride + c] != sentinel {
                            return Err(format!(
                                "out_stride sentinel corrupted at ({r},{c}) for {format:?} {tile_m:?}"
                            ));
                        }
                    }
                }
                tracker.record(
                    &format!("ggml_linear_tensor_nan_tail({format:?},{tile_m:?},M={m})"),
                    &want,
                    &mut got,
                    3.0e-3,
                    3.0e-3,
                )?;
            }
        }
    }

    // > 4 GiB u64 offset rejection on small buffer + live execution across all 8 formats.
    let over_4gib: u64 = (1u64 << 32) + 1026;
    let m_big = 16usize;
    let n_big = 70usize;
    let max_tensor_bytes = nan_specs
        .iter()
        .map(|&(f, k, _)| f.tensor_bytes(n_big, k).unwrap_or(0))
        .max()
        .unwrap_or(0);
    let total_len = (over_4gib as usize) + max_tensor_bytes;
    let mut large_w = if device.max_buffer_length() >= total_len {
        Some(
            device
                .buffer(total_len)
                .map_err(|e| gpu_err("large_w", e))?,
        )
    } else {
        None
    };

    for (f_idx, &(format, k_big, _)) in nan_specs.iter().enumerate() {
        let small_w = device.buffer(4096).map_err(|e| gpu_err("small_w", e))?;
        let x_f32_big = prng_f32(m_big * k_big, 0x9980 + f_idx as u64, 1.0);
        let x_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&x_f32_big))
            .map_err(|e| gpu_err("x_f32_big", e))?;
        let x_half_big = device
            .buffer(m_big * k_big * size_of::<u16>())
            .map_err(|e| gpu_err("x_half_big", e))?;
        let out_big = device
            .buffer(m_big * n_big * size_of::<f32>())
            .map_err(|e| gpu_err("out_big", e))?;
        let enc = device.encode().map_err(|e| gpu_err("u64_lin enc", e))?;
        if encode_ggml_linear(
            &enc,
            GgmlLinearShape::new(format, 1, n_big, k_big)
                .map_err(|e| gpu_err("u64_lin shape", e))?,
            &x_f32_buf,
            GgmlWeight::new(format, &small_w, over_4gib),
            &out_big,
            GgmlLinearScratch::default(),
        )
        .is_ok()
        {
            return Err(format!(
                "high-32-bit (>4 GiB) dense GGML offset unexpectedly passed for {format:?}"
            ));
        }
        enc.finish().map_err(|e| gpu_err("u64_lin fin", e))?;

        if let Some(ref mut big_w) = large_w {
            let raw_big = build_ggml_dense_bytes(format, n_big, k_big, 0, 0x9A00 + f_idx as u64);
            big_w
                .write_range(over_4gib as usize, &raw_big)
                .map_err(|e| gpu_err("large_w write", e))?;
            let w_rows: Vec<Vec<f64>> = (0..n_big)
                .map(|c| dequant_ggml_dense_row_f64(format, &raw_big, 0, c, k_big))
                .collect();

            // Live > 4 GiB decode GEMV `_r1`
            let out_r1 = device
                .buffer(n_big * size_of::<f32>())
                .map_err(|e| gpu_err("out_r1_big", e))?;
            let enc = device.encode().map_err(|e| gpu_err("u64_r1 enc", e))?;
            encode_ggml_linear(
                &enc,
                GgmlLinearShape::new(format, 1, n_big, k_big)
                    .map_err(|e| gpu_err("u64_r1 shape", e))?,
                &x_f32_buf,
                GgmlWeight::new(format, big_w, over_4gib),
                &out_r1,
                GgmlLinearScratch::default(),
            )
            .map_err(|e| gpu_err("u64_r1", e))?;
            enc.finish().map_err(|e| gpu_err("u64_r1 fin", e))?;
            let mut got_r1 = read_f32_vec(&out_r1, n_big)?;
            let want_r1: Vec<f32> = (0..n_big)
                .map(|c| {
                    let mut acc = 0.0f64;
                    for (&xv, &wv) in x_f32_big[0..k_big].iter().zip(w_rows[c].iter()) {
                        acc += f64::from(xv) * wv;
                    }
                    acc as f32
                })
                .collect();
            tracker.record(
                &format!("ggml_r1_over_4gib_u64({format:?})"),
                &want_r1,
                &mut got_r1,
                1.0e-3,
                1.0e-3,
            )?;

            // Live > 4 GiB embed gather
            let tok_buf = device
                .buffer_from_bytes(&3u32.to_le_bytes())
                .map_err(|e| gpu_err("u64_emb tok", e))?;
            let emb_out = device
                .buffer(k_big * size_of::<f32>())
                .map_err(|e| gpu_err("u64_emb out", e))?;
            let enc = device.encode().map_err(|e| gpu_err("u64_emb enc", e))?;
            encode_ggml_embed_gather(
                &enc,
                GgmlWeight::new(format, big_w, over_4gib),
                &tok_buf,
                &emb_out,
                1,
                k_big,
                n_big,
            )
            .map_err(|e| gpu_err("u64_emb", e))?;
            enc.finish().map_err(|e| gpu_err("u64_emb fin", e))?;
            let mut got_emb = read_f32_vec(&emb_out, k_big)?;
            let want_emb: Vec<f32> = w_rows[3].iter().map(|&v| v as f32).collect();
            tracker.record(
                &format!("ggml_embed_over_4gib_u64({format:?})"),
                &want_emb,
                &mut got_emb,
                1.0e-4,
                1.0e-4,
            )?;

            // Live > 4 GiB Apple10 Metal 4 `matmul2d`
            if device.supports_ggml_linear_tensor() {
                let enc = device.encode().map_err(|e| gpu_err("u64_live enc", e))?;
                encode_ggml_f32_to_f16(&enc, m_big, k_big, &x_f32_buf, &x_half_big)
                    .map_err(|e| gpu_err("u64_live f32_to_f16", e))?;
                encode_ggml_linear_tensor_f16(
                    &enc,
                    GgmlLinearShape::new(format, m_big, n_big, k_big)
                        .map_err(|e| gpu_err("u64_live shape", e))?,
                    &x_half_big,
                    GgmlWeight::new(format, big_w, over_4gib),
                    &out_big,
                    0,
                    n_big,
                    GgmlTensorTileM::M16,
                )
                .map_err(|e| gpu_err("u64_live tensor", e))?;
                enc.finish().map_err(|e| gpu_err("u64_live fin", e))?;

                let mut got = read_f32_vec(&out_big, m_big * n_big)?;
                let mut want = vec![0.0f32; m_big * n_big];
                for r in 0..m_big {
                    for c in 0..n_big {
                        let mut acc = 0.0f64;
                        for (&xv, &wv) in x_f32_big[r * k_big..(r + 1) * k_big]
                            .iter()
                            .zip(w_rows[c].iter())
                        {
                            acc += f16_to_f64(f32_to_f16_rne(xv))
                                * f16_to_f64(f32_to_f16_rne(wv as f32));
                        }
                        want[r * n_big + c] = acc as f32;
                    }
                }
                tracker.record(
                    &format!("ggml_linear_tensor_over_4gib_u64({format:?})"),
                    &want,
                    &mut got,
                    3.0e-3,
                    3.0e-3,
                )?;
            }
        }
    }

    // 5. Embedding gather across all 8 formats including OOB safety -> 0.0.
    for (idx, &(format, vocab_size, hidden_size, byte_offset)) in [
        (GgmlWeightFormat::Q8_0, 64usize, 288usize, 1026usize),
        (GgmlWeightFormat::Q5K, 64, 512, 514),
        (GgmlWeightFormat::Q6K, 64, 256, 514),
        (GgmlWeightFormat::Q4K, 64, 512, 258),
        (GgmlWeightFormat::Iq4Xs, 64, 256, 130),
        (GgmlWeightFormat::Iq4Nl, 64, 160, 1026),
        (GgmlWeightFormat::Iq3S, 64, 256, 770),
        (GgmlWeightFormat::Q2_0, 64, 192, 514),
    ]
    .iter()
    .enumerate()
    {
        let raw_w = build_ggml_dense_bytes(
            format,
            vocab_size,
            hidden_size,
            byte_offset,
            0xE100 + idx as u64,
        );
        let token_ids: Vec<u32> = vec![0, 17, 63, 17, 99, 5];
        let token_bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();

        let w_buf = device
            .buffer_from_bytes(&raw_w)
            .map_err(|e| gpu_err("embed w", e))?;
        let tok_buf = device
            .buffer_from_bytes(&token_bytes)
            .map_err(|e| gpu_err("embed tok", e))?;
        let out_buf = device
            .buffer(token_ids.len() * hidden_size * size_of::<f32>())
            .map_err(|e| gpu_err("embed out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("embed enc", e))?;
        encode_ggml_embed_gather(
            &enc,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            &tok_buf,
            &out_buf,
            token_ids.len(),
            hidden_size,
            vocab_size,
        )
        .map_err(|e| gpu_err("encode_ggml_embed_gather", e))?;
        enc.finish().map_err(|e| gpu_err("embed finish", e))?;

        let mut got = read_f32_vec(&out_buf, token_ids.len() * hidden_size)?;
        let mut want = vec![0.0f32; token_ids.len() * hidden_size];
        for (t, &tok) in token_ids.iter().enumerate() {
            if (tok as usize) < vocab_size {
                let row = dequant_ggml_dense_row_f64(
                    format,
                    &raw_w,
                    byte_offset,
                    tok as usize,
                    hidden_size,
                );
                for (h, &v) in row.iter().enumerate() {
                    want[t * hidden_size + h] = v as f32;
                }
            }
        }
        tracker.record(
            &format!("ggml_embed_gather({format:?},k={hidden_size})"),
            &want,
            &mut got,
            1.0e-4,
            1.0e-4,
        )?;
    }

    // 5b. Coalesced `M = 4` `skinny_r8` (`BM=8, BN=8, BK=256`, all 5 256-elem super-block
    //     formats) `N = 9` tail parity and fused `encode_ggml_gate_up_swiglu` (`_r1` at `M = 1`
    //     + `skinny_r8` at `M = 4`, `act_kind in {0, 2, 3}`).
    for (f_idx, &format) in [
        GgmlWeightFormat::Q5K,
        GgmlWeightFormat::Q6K,
        GgmlWeightFormat::Q4K,
        GgmlWeightFormat::Iq4Xs,
        GgmlWeightFormat::Iq3S,
    ]
    .iter()
    .enumerate()
    {
        let (m, n, k, byte_offset) = (4usize, 9usize, 256usize, 514usize);
        let raw_w = build_ggml_dense_bytes(format, n, k, byte_offset, 0xA800 + f_idx as u64);
        let x_f32 = prng_f32(m * k, 0xA900 + f_idx as u64, 0.5);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_f32))
            .map_err(|e| gpu_err("skinny m4 x", e))?;
        let x_half = device
            .buffer(m * k * size_of::<u16>())
            .map_err(|e| gpu_err("skinny m4 xh", e))?;
        let w_buf = device
            .buffer_from_bytes(&raw_w)
            .map_err(|e| gpu_err("skinny m4 w", e))?;
        let out_buf = device
            .buffer(m * n * size_of::<f32>())
            .map_err(|e| gpu_err("skinny m4 out", e))?;
        let shape =
            GgmlLinearShape::new(format, m, n, k).map_err(|e| gpu_err("skinny m4 shape", e))?;

        let enc = device.encode().map_err(|e| gpu_err("skinny m4 enc", e))?;
        encode_ggml_linear(
            &enc,
            shape,
            &x_buf,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            &out_buf,
            GgmlLinearScratch {
                x_half: Some(&x_half),
                w_tiled: None,
            },
        )
        .map_err(|e| gpu_err("skinny m4 lin", e))?;
        enc.finish().map_err(|e| gpu_err("skinny m4 fin", e))?;

        let mut got = read_f32_vec(&out_buf, m * n)?;
        let w_rows: Vec<Vec<f64>> = (0..n)
            .map(|c| dequant_ggml_dense_row_f64(format, &raw_w, byte_offset, c, k))
            .collect();
        let mut want = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for (&xv, &wv) in x_f32[r * k..(r + 1) * k].iter().zip(w_rows[c].iter()) {
                    acc += f16_to_f64(f32_to_f16_rne(xv)) * f16_to_f64(f32_to_f16_rne(wv as f32));
                }
                want[r * n + c] = acc as f32;
            }
        }
        tracker.record(
            &format!("ggml_coalesced_skinny_r8({format:?},M=4,N=9)"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
        )?;
    }

    for (idx, &(format, m, n, k, act_kind, limit)) in [
        (
            GgmlWeightFormat::Q8_0,
            1usize,
            17usize,
            96usize,
            GGML_GATE_UP_SWIGLU_ACT_SWIGLU,
            0.0f32,
        ),
        (
            GgmlWeightFormat::Q5K,
            1,
            17,
            256,
            GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED,
            3.0,
        ),
        (
            GgmlWeightFormat::Q5K,
            4,
            17,
            256,
            GGML_GATE_UP_SWIGLU_ACT_SWIGLU,
            0.0,
        ),
        (
            GgmlWeightFormat::Q6K,
            4,
            9,
            256,
            GGML_GATE_UP_SWIGLU_ACT_CLAMPED,
            3.0,
        ),
        (
            GgmlWeightFormat::Q4K,
            4,
            17,
            256,
            GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED,
            3.0,
        ),
        (
            GgmlWeightFormat::Iq4Xs,
            4,
            9,
            256,
            GGML_GATE_UP_SWIGLU_ACT_SWIGLU,
            0.0,
        ),
        (
            GgmlWeightFormat::Iq4Nl,
            1,
            17,
            160,
            GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED,
            3.0,
        ),
        (
            GgmlWeightFormat::Iq3S,
            4,
            17,
            256,
            GGML_GATE_UP_SWIGLU_ACT_CLAMPED,
            3.0,
        ),
        (
            GgmlWeightFormat::Q2_0,
            1,
            9,
            192,
            GGML_GATE_UP_SWIGLU_ACT_SWIGLU,
            0.0,
        ),
    ]
    .iter()
    .enumerate()
    {
        let gate_off = 514usize;
        let up_off = 770usize;
        let raw_g = build_ggml_dense_bytes(format, n, k, gate_off, 0xB100 + idx as u64);
        let raw_u = build_ggml_dense_bytes(format, n, k, up_off, 0xB200 + idx as u64);
        let x_f32 = prng_f32(m * k, 0xB300 + idx as u64, 0.75);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_f32))
            .map_err(|e| gpu_err("gu x", e))?;
        let x_half = device
            .buffer(m * k * size_of::<u16>())
            .map_err(|e| gpu_err("gu xh", e))?;
        let g_buf = device
            .buffer_from_bytes(&raw_g)
            .map_err(|e| gpu_err("gu g", e))?;
        let u_buf = device
            .buffer_from_bytes(&raw_u)
            .map_err(|e| gpu_err("gu u", e))?;
        let out_buf = device
            .buffer(m * n * size_of::<f32>())
            .map_err(|e| gpu_err("gu out", e))?;
        let shape = GgmlLinearShape::new(format, m, n, k).map_err(|e| gpu_err("gu shape", e))?;
        let uses_f16 = m >= 2 && format.block_elems() == 256;

        let enc = device.encode().map_err(|e| gpu_err("gu enc", e))?;
        encode_ggml_gate_up_swiglu(
            &enc,
            shape,
            &x_buf,
            GgmlWeight::new(format, &g_buf, gate_off as u64),
            GgmlWeight::new(format, &u_buf, up_off as u64),
            &out_buf,
            if uses_f16 { Some(&x_half) } else { None },
            act_kind,
            limit,
        )
        .map_err(|e| gpu_err("encode_ggml_gate_up_swiglu", e))?;
        enc.finish().map_err(|e| gpu_err("gu fin", e))?;

        let mut got = read_f32_vec(&out_buf, m * n)?;
        let g_rows: Vec<Vec<f64>> = (0..n)
            .map(|c| dequant_ggml_dense_row_f64(format, &raw_g, gate_off, c, k))
            .collect();
        let u_rows: Vec<Vec<f64>> = (0..n)
            .map(|c| dequant_ggml_dense_row_f64(format, &raw_u, up_off, c, k))
            .collect();
        let mut want = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                for j in 0..k {
                    let xv = if uses_f16 {
                        f16_to_f64(f32_to_f16_rne(x_f32[r * k + j]))
                    } else {
                        f64::from(x_f32[r * k + j])
                    };
                    let gv = if uses_f16 {
                        f16_to_f64(f32_to_f16_rne(g_rows[c][j] as f32))
                    } else {
                        g_rows[c][j]
                    };
                    let uv = if uses_f16 {
                        f16_to_f64(f32_to_f16_rne(u_rows[c][j] as f32))
                    } else {
                        u_rows[c][j]
                    };
                    g_acc += xv * gv;
                    u_acc += xv * uv;
                }
                let act = match act_kind {
                    0 => MoeActivationKind::SwiGlu,
                    2 => MoeActivationKind::ClampedSwiGlu { limit },
                    3 => MoeActivationKind::PreClampedSwiGlu { limit },
                    _ => unreachable!(),
                };
                want[r * n + c] = eval_moe_activation_f64(g_acc, u_acc, act) as f32;
            }
        }
        tracker.record(
            &format!("ggml_gate_up_swiglu({format:?},M={m},act={act_kind})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
        )?;
    }

    // 5c. Mixed-format 256-elem super-block `encode_ggml_gate_up_swiglu` (`_r1` at `M = 1`
    //     and `skinny_r8` at `M = 4`, `act_kind in {0, 2, 3}`, `N = 640` & tail `N = 643`,
    //     `% 4 == 2` offsets).
    for (idx, &(g_fmt, u_fmt, m, n, k, act_kind, limit)) in [
        (
            GgmlWeightFormat::Iq4Xs,
            GgmlWeightFormat::Q4K,
            1usize,
            640usize,
            256usize,
            GGML_GATE_UP_SWIGLU_ACT_SWIGLU,
            0.0f32,
        ),
        (
            GgmlWeightFormat::Iq4Xs,
            GgmlWeightFormat::Q4K,
            4,
            643,
            256,
            GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED,
            3.0,
        ),
        (
            GgmlWeightFormat::Q4K,
            GgmlWeightFormat::Q6K,
            1,
            643,
            256,
            GGML_GATE_UP_SWIGLU_ACT_CLAMPED,
            3.0,
        ),
        (
            GgmlWeightFormat::Q4K,
            GgmlWeightFormat::Q6K,
            4,
            640,
            256,
            GGML_GATE_UP_SWIGLU_ACT_SWIGLU,
            0.0,
        ),
        (
            GgmlWeightFormat::Q6K,
            GgmlWeightFormat::Q5K,
            1,
            640,
            256,
            GGML_GATE_UP_SWIGLU_ACT_PRE_CLAMPED,
            3.0,
        ),
        (
            GgmlWeightFormat::Q6K,
            GgmlWeightFormat::Q5K,
            4,
            643,
            256,
            GGML_GATE_UP_SWIGLU_ACT_CLAMPED,
            3.0,
        ),
    ]
    .iter()
    .enumerate()
    {
        let gate_off = 514usize;
        let up_off = 770usize;
        let raw_g = build_ggml_dense_bytes(g_fmt, n, k, gate_off, 0xC100 + idx as u64);
        let raw_u = build_ggml_dense_bytes(u_fmt, n, k, up_off, 0xC200 + idx as u64);
        let x_f32 = prng_f32(m * k, 0xC300 + idx as u64, 0.75);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_f32))
            .map_err(|e| gpu_err("gu mixed x", e))?;
        let x_half = device
            .buffer(m * k * size_of::<u16>())
            .map_err(|e| gpu_err("gu mixed xh", e))?;
        let g_buf = device
            .buffer_from_bytes(&raw_g)
            .map_err(|e| gpu_err("gu mixed g", e))?;
        let u_buf = device
            .buffer_from_bytes(&raw_u)
            .map_err(|e| gpu_err("gu mixed u", e))?;
        let out_buf = device
            .buffer(m * n * size_of::<f32>())
            .map_err(|e| gpu_err("gu mixed out", e))?;
        let shape =
            GgmlLinearShape::new(g_fmt, m, n, k).map_err(|e| gpu_err("gu mixed shape", e))?;
        let uses_f16 = m >= 2;

        let enc = device.encode().map_err(|e| gpu_err("gu mixed enc", e))?;
        encode_ggml_gate_up_swiglu(
            &enc,
            shape,
            &x_buf,
            GgmlWeight::new(g_fmt, &g_buf, gate_off as u64),
            GgmlWeight::new(u_fmt, &u_buf, up_off as u64),
            &out_buf,
            uses_f16.then_some(&x_half),
            act_kind,
            limit,
        )
        .map_err(|e| gpu_err("encode_ggml_gate_up_swiglu mixed", e))?;
        enc.finish().map_err(|e| gpu_err("gu mixed fin", e))?;

        let mut got = read_f32_vec(&out_buf, m * n)?;
        let g_rows: Vec<Vec<f64>> = (0..n)
            .map(|c| dequant_ggml_dense_row_f64(g_fmt, &raw_g, gate_off, c, k))
            .collect();
        let u_rows: Vec<Vec<f64>> = (0..n)
            .map(|c| dequant_ggml_dense_row_f64(u_fmt, &raw_u, up_off, c, k))
            .collect();
        let mut want = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                for j in 0..k {
                    let xv = if uses_f16 {
                        f16_to_f64(f32_to_f16_rne(x_f32[r * k + j]))
                    } else {
                        f64::from(x_f32[r * k + j])
                    };
                    let gv = if uses_f16 {
                        f16_to_f64(f32_to_f16_rne(g_rows[c][j] as f32))
                    } else {
                        g_rows[c][j]
                    };
                    let uv = if uses_f16 {
                        f16_to_f64(f32_to_f16_rne(u_rows[c][j] as f32))
                    } else {
                        u_rows[c][j]
                    };
                    g_acc += xv * gv;
                    u_acc += xv * uv;
                }
                let act = match act_kind {
                    0 => MoeActivationKind::SwiGlu,
                    2 => MoeActivationKind::ClampedSwiGlu { limit },
                    3 => MoeActivationKind::PreClampedSwiGlu { limit },
                    _ => unreachable!(),
                };
                want[r * n + c] = eval_moe_activation_f64(g_acc, u_acc, act) as f32;
            }
        }
        tracker.record(
            &format!("ggml_gate_up_swiglu_mixed({g_fmt:?},{u_fmt:?},M={m},N={n},act={act_kind})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
        )?;
    }

    // 6. Inline negative-control guards: weight perturbation rejection across all 8 formats,
    //    odd byte offset, missing x_half, and invalid shape rejection.
    for (idx, &(format, k, perturb_rel_off)) in [
        (GgmlWeightFormat::Q8_0, 288usize, 1usize),
        (GgmlWeightFormat::Q5K, 512, 1),
        (GgmlWeightFormat::Q6K, 256, 209),
        (GgmlWeightFormat::Q4K, 256, 1),
        (GgmlWeightFormat::Iq4Xs, 256, 1),
        (GgmlWeightFormat::Iq4Nl, 160, 1),
        (GgmlWeightFormat::Iq3S, 256, 1),
        (GgmlWeightFormat::Q2_0, 192, 1),
    ]
    .iter()
    .enumerate()
    {
        let m = 16usize;
        let n = 64usize;
        let byte_offset = 66usize;
        let raw_w = build_ggml_dense_bytes(format, n, k, byte_offset, 0x9000 + idx as u64);
        let mut corrupted_w = raw_w.clone();
        corrupted_w[byte_offset + perturb_rel_off] ^= 0x80;

        let x_f32 = prng_f32(m * k, 0x9100 + idx as u64, 1.0);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_f32))
            .map_err(|e| gpu_err("neg x", e))?;
        let x_half = device
            .buffer(m * k * size_of::<u16>())
            .map_err(|e| gpu_err("neg x_half", e))?;
        let w_bad_buf = device
            .buffer_from_bytes(&corrupted_w)
            .map_err(|e| gpu_err("neg w", e))?;
        let out_buf = device
            .buffer(m * n * size_of::<f32>())
            .map_err(|e| gpu_err("neg out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("neg enc", e))?;
        encode_ggml_linear(
            &enc,
            GgmlLinearShape::new(format, m, n, k).map_err(|e| gpu_err("neg shape", e))?,
            &x_buf,
            GgmlWeight::new(format, &w_bad_buf, byte_offset as u64),
            &out_buf,
            GgmlLinearScratch {
                x_half: Some(&x_half),
                w_tiled: None,
            },
        )
        .map_err(|e| gpu_err("neg linear", e))?;
        enc.finish().map_err(|e| gpu_err("neg fin", e))?;

        let mut got = read_f32_vec(&out_buf, m * n)?;
        let w_rows: Vec<Vec<f64>> = (0..n)
            .map(|c| dequant_ggml_dense_row_f64(format, &raw_w, byte_offset, c, k))
            .collect();
        let mut want = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for (&xv, &wv) in x_f32[r * k..(r + 1) * k].iter().zip(w_rows[c].iter()) {
                    acc += f64::from(xv) * wv;
                }
                want[r * n + c] = acc as f32;
            }
        }
        if check_parity(
            &format!("neg_weight_perturb({format:?})"),
            &want,
            &mut got,
            TOL_ABS,
            TOL_REL,
            false,
        )
        .is_ok()
        {
            return Err(format!(
                "weight byte perturbation negative control was not rejected for {format:?}"
            ));
        }
    }

    let dummy_w = device.buffer(4096).map_err(|e| gpu_err("dummy w", e))?;
    let dummy_x = device.buffer(1024).map_err(|e| gpu_err("dummy x", e))?;
    let dummy_out = device.buffer(1024).map_err(|e| gpu_err("dummy out", e))?;
    let enc = device.encode().map_err(|e| gpu_err("guard enc", e))?;
    for &format in &GgmlWeightFormat::ALL {
        if GgmlLinearShape::new(format, 1, 64, format.block_elems() - 2).is_ok() {
            return Err(format!(
                "non-block-multiple K unexpectedly accepted for {format:?}"
            ));
        }
        if encode_ggml_linear(
            &enc,
            GgmlLinearShape::new(format, 1, 8, format.block_elems())
                .map_err(|e| gpu_err("guard shape", e))?,
            &dummy_x,
            GgmlWeight::new(format, &dummy_w, 3),
            &dummy_out,
            GgmlLinearScratch::default(),
        )
        .is_ok()
        {
            return Err(format!(
                "odd GGML byte_offset=3 unexpectedly succeeded for {format:?}"
            ));
        }
    }
    if encode_ggml_linear(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, 5, 8, 32)
            .map_err(|e| gpu_err("guard shape 5", e))?,
        &dummy_x,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &dummy_w, 0),
        &dummy_out,
        GgmlLinearScratch::default(),
    )
    .is_ok()
    {
        return Err("missing x_half for rows=5 unexpectedly succeeded".to_owned());
    }
    enc.finish().map_err(|e| gpu_err("guard finish", e))?;

    Ok(tracker.finish(TOL_ABS, TOL_REL))
}

// ---------------------------------------------------------------------------
// Suite 2: ggml_moe_iq_and_router (All 11 MoE formats + K=640 + RawSplit + Router)
// ---------------------------------------------------------------------------

const ALL_IQ_FORMATS: [GgmlMoeFormat; 5] = [
    GgmlMoeFormat::Iq1S,
    GgmlMoeFormat::Iq1M,
    GgmlMoeFormat::Iq2Xxs,
    GgmlMoeFormat::Iq2Xs,
    GgmlMoeFormat::Iq2S,
];

const NEW_MOE_FORMATS: [GgmlMoeFormat; 5] = [
    GgmlMoeFormat::Iq3Xxs,
    GgmlMoeFormat::Iq3S,
    GgmlMoeFormat::Iq4Xs,
    GgmlMoeFormat::Iq4Nl,
    GgmlMoeFormat::Q2_0,
];

#[rustfmt::skip]
static IQ3XXS_GRID: [u32; 256] = [
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
];

#[rustfmt::skip]
const GOLDEN_MOE_IQ3_XXS_BYTES: [u8; 98] = [
    0x00, 0x29, 0xb3, 0x49, 0x13, 0x27, 0x38, 0xea, 0xf6, 0xa0, 0x1e, 0x87, 0x4c, 0x14, 0x19, 0xda,
    0x4f, 0x68, 0x4c, 0x10, 0xec, 0xfe, 0x76, 0x9a, 0x7e, 0x19, 0xf8, 0x65, 0xbf, 0x9c, 0xba, 0x7c,
    0xcd, 0x57, 0x46, 0xcc, 0xd8, 0x73, 0xce, 0xd9, 0x41, 0x4a, 0x16, 0xc5, 0x2b, 0x02, 0xc8, 0xb0,
    0x62, 0xf1, 0xfd, 0x27, 0x22, 0x38, 0xac, 0xb6, 0x29, 0xdd, 0x93, 0xf7, 0x72, 0xa1, 0x27, 0x49,
    0x24, 0x2b, 0x15, 0x04, 0x08, 0x80, 0xb4, 0x96, 0x6e, 0x5f, 0xf8, 0x47, 0x54, 0x71, 0x6e, 0x68,
    0x4d, 0x25, 0xff, 0x5d, 0xea, 0xaf, 0xe9, 0x37, 0xf4, 0x63, 0x3a, 0xa3, 0x33, 0x7c, 0x67, 0xcf,
    0x78, 0xec,
];
#[rustfmt::skip]
const GOLDEN_MOE_IQ3_XXS_F32_BITS: [u32; 256] = [
    0xc124b000, 0x40e9c000, 0xbf2a0000, 0x40bf4000, 0xc0548000, 0x40548000, 0x3fff0000, 0xbfff0000,
    0x40548000, 0x4094c000, 0x3fff0000, 0xbf2a0000, 0x40e9c000, 0x40548000, 0x4094c000, 0xbf2a0000,
    0x4094c000, 0x40bf4000, 0x4124b000, 0x3f2a0000, 0x3fff0000, 0xc0548000, 0x4124b000, 0xc10a2000,
    0x3f2a0000, 0x3f2a0000, 0x4094c000, 0x4124b000, 0x3fff0000, 0x3fff0000, 0x4094c000, 0x4094c000,
    0x40408000, 0x40408000, 0xc0098000, 0x3edc0000, 0xc0778000, 0xc0d52000, 0x40974000, 0xc0098000,
    0xbedc0000, 0x3fa50000, 0xc0098000, 0xbfa50000, 0x3fa50000, 0xc0778000, 0x3fa50000, 0x3edc0000,
    0x40778000, 0xbedc0000, 0x40098000, 0xbedc0000, 0xc0098000, 0xc0778000, 0x40d52000, 0x40974000,
    0xbedc0000, 0xc0408000, 0x40098000, 0xbfa50000, 0xbfa50000, 0xc0408000, 0xbedc0000, 0x40098000,
    0x3f160000, 0x3fe10000, 0x403b8000, 0xbfe10000, 0xbfe10000, 0xc03b8000, 0xbfe10000, 0x3f160000,
    0xc0ce4000, 0xbf160000, 0xbf160000, 0xc1115000, 0x40a8c000, 0x403b8000, 0x40ce4000, 0x41115000,
    0xbfe10000, 0x3fe10000, 0x403b8000, 0x403b8000, 0xbfe10000, 0x3f160000, 0xc03b8000, 0xc0834000,
    0x3f160000, 0xbfe10000, 0x40834000, 0xc03b8000, 0x40a8c000, 0x3f160000, 0x403b8000, 0x3f160000,
    0x3faf0000, 0xbfaf0000, 0xbfaf0000, 0xc041c000, 0x3e480000, 0xbf7a0000, 0xbe480000, 0xbf7a0000,
    0x40098000, 0x3f7a0000, 0x40098000, 0x3fe10000, 0xbe480000, 0x3f160000, 0xbf7a0000, 0x3faf0000,
    0xc041c000, 0x3e480000, 0xbfaf0000, 0x3fe10000, 0xc0098000, 0xc0098000, 0x3f7a0000, 0x3f7a0000,
    0x3fe10000, 0xbf160000, 0x3f7a0000, 0xc0098000, 0x3f160000, 0xbe480000, 0x3fe10000, 0xbf160000,
    0xc0834000, 0xbf520000, 0xc01d8000, 0xc01d8000, 0xc1106000, 0xc1106000, 0xc01d8000, 0xc1106000,
    0xbf520000, 0xc1106000, 0x412aa000, 0xc1106000, 0xbf520000, 0xc14b7000, 0x401d8000, 0xc0834000,
    0xc0834000, 0x40b7c000, 0x40834000, 0xc1106000, 0x40ec4000, 0xc0834000, 0x414b7000, 0xc1106000,
    0xc0834000, 0xc0b7c000, 0xbf520000, 0xc01d8000, 0xc01d8000, 0xbf520000, 0xc0834000, 0xc01d8000,
    0xbf020000, 0x40fbe000, 0x3fc30000, 0xbf020000, 0x3f020000, 0xc0638000, 0xc0fbe000, 0x40924000,
    0xc0924000, 0xc0924000, 0xc0924000, 0xbf020000, 0x40924000, 0xbf020000, 0xbf020000, 0x3f020000,
    0x3f020000, 0x40fbe000, 0x3f020000, 0x40b2c000, 0xc0b2c000, 0x40638000, 0xbf020000, 0x40924000,
    0xc0228000, 0xbf020000, 0xbf020000, 0xc0228000, 0xc0d34000, 0x40228000, 0x3fc30000, 0xc0fbe000,
    0x403b8000, 0xbf160000, 0x40ce4000, 0xc1115000, 0xc0ce4000, 0xc03b8000, 0x40834000, 0x3f160000,
    0x40ce4000, 0xc1115000, 0xc03b8000, 0x3f160000, 0x40834000, 0x40a8c000, 0xc1115000, 0xbf160000,
    0x40834000, 0xc0834000, 0xc1115000, 0xc0834000, 0x41115000, 0x40834000, 0xc03b8000, 0x40a8c000,
    0xc0834000, 0x3fe10000, 0x40a8c000, 0x3f160000, 0x40f3c000, 0xc0a8c000, 0xbf160000, 0xc0f3c000,
    0xc0b54000, 0xc18c7800, 0xbf910000, 0x40fdc000, 0x41476000, 0xc0598000, 0xc0fdc000, 0xc18c7800,
    0x418c7800, 0xc16ba000, 0xc0598000, 0xc0b54000, 0xc0fdc000, 0x40fdc000, 0x40fdc000, 0x40fdc000,
    0xc1476000, 0xc0b54000, 0x40fdc000, 0x3f910000, 0x40b54000, 0xc0b54000, 0xc0598000, 0x40598000,
    0xc18c7800, 0xbf910000, 0x40fdc000, 0x3f910000, 0x41232000, 0xc1232000, 0xc1232000, 0x3f910000,
];
#[rustfmt::skip]
const GOLDEN_MOE_IQ3_S_BYTES: [u8; 110] = [
    0x00, 0x29, 0xbe, 0x45, 0x7c, 0x17, 0xb1, 0x9f, 0x52, 0x61, 0x3a, 0xb3, 0x08, 0x4c, 0x6e, 0x67,
    0x39, 0x00, 0xb5, 0xdb, 0x1b, 0x39, 0x24, 0x09, 0x65, 0x6e, 0x62, 0x04, 0xa3, 0xe5, 0xb8, 0x12,
    0x76, 0xb6, 0x23, 0x52, 0xf3, 0x16, 0x50, 0x07, 0x66, 0xe2, 0xdd, 0x01, 0x3c, 0x12, 0x2d, 0xc0,
    0x57, 0xc5, 0xa6, 0x73, 0xce, 0x42, 0x25, 0xe5, 0x1c, 0xa3, 0xdf, 0x95, 0xb7, 0x71, 0x0b, 0x8d,
    0xc4, 0x0d, 0xba, 0xd0, 0xe5, 0x10, 0x7e, 0x9a, 0x98, 0xfb, 0x5f, 0x2a, 0x23, 0x4d, 0xd7, 0xa9,
    0x67, 0x78, 0xdb, 0x01, 0xe2, 0x98, 0x40, 0x55, 0x94, 0x06, 0x61, 0x8e, 0x28, 0x25, 0x6f, 0x5c,
    0xf2, 0xa4, 0xc8, 0x25, 0x0a, 0x75, 0x29, 0xb8, 0x9c, 0x27, 0xdd, 0xf5, 0x46, 0xc3,
];
#[rustfmt::skip]
const GOLDEN_MOE_IQ3_S_F32_BITS: [u32; 256] = [
    0xc0a8c000, 0xc04a8000, 0xc17d2000, 0xc04a8000, 0xc04a8000, 0x404a8000, 0xc117e000, 0x40ec4000,
    0x415b6000, 0xc139a000, 0x3f870000, 0xc04a8000, 0x40ec4000, 0xc117e000, 0x417d2000, 0x40a8c000,
    0xc04a8000, 0xbf870000, 0x4117e000, 0x4139a000, 0x40a8c000, 0xc04a8000, 0x404a8000, 0x4139a000,
    0xbf870000, 0x417d2000, 0xc117e000, 0xbf870000, 0x40a8c000, 0x40ec4000, 0xbf870000, 0x4117e000,
    0xc0ec4000, 0xc17d2000, 0xc0a8c000, 0x3f870000, 0xbf870000, 0x40ec4000, 0xc139a000, 0xc04a8000,
    0xc117e000, 0x404a8000, 0x3f870000, 0xbf870000, 0x404a8000, 0xc0a8c000, 0x4117e000, 0xbf870000,
    0xc139a000, 0xc139a000, 0xc04a8000, 0x4117e000, 0x3f870000, 0xc0a8c000, 0xc17d2000, 0x3f870000,
    0x3f870000, 0x404a8000, 0x40ec4000, 0xc0ec4000, 0xc0ec4000, 0xc0a8c000, 0xc117e000, 0x40a8c000,
    0xc0b2c000, 0xc0778000, 0x40778000, 0xc0974000, 0xbedc0000, 0x3edc0000, 0xbfa50000, 0xc0098000,
    0xc0408000, 0x3fa50000, 0x3edc0000, 0x40408000, 0x3edc0000, 0x40ce4000, 0x40098000, 0x3edc0000,
    0x40974000, 0xc0408000, 0x3fa50000, 0x3edc0000, 0x40ce4000, 0xc0408000, 0xc0974000, 0xc0098000,
    0x40098000, 0x3edc0000, 0x3fa50000, 0xc0778000, 0xc0974000, 0x40974000, 0x3fa50000, 0xc0778000,
    0x40c1c000, 0x41552000, 0x417be000, 0x3f9b0000, 0x41915000, 0x3f9b0000, 0xbf9b0000, 0x3f9b0000,
    0xc0c1c000, 0x417be000, 0xc107a000, 0x40688000, 0xc0688000, 0x41552000, 0xc0688000, 0x40c1c000,
    0x40688000, 0x41552000, 0xc1552000, 0x41552000, 0xc0688000, 0x41552000, 0x3f9b0000, 0xbf9b0000,
    0x3f9b0000, 0xc0c1c000, 0xbf9b0000, 0x40688000, 0x3f9b0000, 0x40c1c000, 0x417be000, 0x40688000,
    0xbfc30000, 0x40638000, 0x3fc30000, 0x3f020000, 0x40d34000, 0xc0b2c000, 0xc0b2c000, 0x40638000,
    0x40228000, 0xc0638000, 0xc0638000, 0xc0f3c000, 0x3f020000, 0x40638000, 0x40f3c000, 0xc0228000,
    0x40228000, 0x40638000, 0x40b2c000, 0xc0638000, 0x3fc30000, 0xbfc30000, 0x40b2c000, 0x40228000,
    0xc0f3c000, 0x3f020000, 0xbfc30000, 0x40924000, 0x3fc30000, 0xc0638000, 0x3fc30000, 0x40228000,
    0xbeb40000, 0xbf870000, 0xbf870000, 0xbfe10000, 0x3fe10000, 0xc01d8000, 0xc04a8000, 0x3fe10000,
    0x3f870000, 0x3f870000, 0xc01d8000, 0xbeb40000, 0xbf870000, 0x40924000, 0xc0924000, 0x3fe10000,
    0x401d8000, 0xbfe10000, 0x3f870000, 0x401d8000, 0xc0778000, 0xc01d8000, 0xc0a8c000, 0xbf870000,
    0x40924000, 0x3fe10000, 0xc0778000, 0x3eb40000, 0x3eb40000, 0xbfe10000, 0x3f870000, 0xc0924000,
    0x40408000, 0x3e8c0000, 0x401d8000, 0xbf520000, 0x3ff50000, 0x3f520000, 0xbe8c0000, 0xbf520000,
    0xbff50000, 0x3faf0000, 0xbe8c0000, 0x3faf0000, 0x40408000, 0xc0408000, 0x3ff50000, 0x3ff50000,
    0x3f520000, 0xc0408000, 0x3e8c0000, 0xbff50000, 0x3f520000, 0x40408000, 0x3f520000, 0x3faf0000,
    0xc01d8000, 0x3e8c0000, 0xbf520000, 0x3e8c0000, 0xbe8c0000, 0xbe8c0000, 0xbfaf0000, 0x40408000,
    0xc16a6000, 0x3f7a0000, 0x3f7a0000, 0xc16a6000, 0x409c4000, 0xc09c4000, 0x3f7a0000, 0x412be000,
    0x410ca000, 0x409c4000, 0x414b2000, 0xc03b8000, 0xbf7a0000, 0xc03b8000, 0x409c4000, 0xc10ca000,
    0x40dac000, 0x412be000, 0xc12be000, 0xc09c4000, 0xbf7a0000, 0x403b8000, 0x416a6000, 0xc10ca000,
    0xbf7a0000, 0xbf7a0000, 0xc03b8000, 0x414b2000, 0x3f7a0000, 0xbf7a0000, 0x414b2000, 0x409c4000,
];
#[rustfmt::skip]
const GOLDEN_MOE_IQ4_XS_BYTES: [u8; 136] = [
    0x00, 0x29, 0xc9, 0x40, 0xe5, 0x08, 0x2b, 0x55, 0xad, 0x21, 0x57, 0xde, 0xc4, 0x84, 0xc3, 0xf5,
    0x22, 0x99, 0x1e, 0xa6, 0x4a, 0x74, 0xd2, 0x77, 0x4c, 0xc4, 0xcc, 0xa3, 0x86, 0x2e, 0xb6, 0xa8,
    0x20, 0x14, 0x01, 0xd7, 0x0e, 0xba, 0xd3, 0x35, 0x8b, 0x79, 0xa4, 0x3d, 0x4e, 0x22, 0x92, 0xcf,
    0x4c, 0x99, 0x4f, 0xbf, 0x7a, 0x4b, 0x9e, 0x14, 0x10, 0x6a, 0x2b, 0x32, 0xfd, 0x42, 0xf0, 0xd1,
    0x65, 0xee, 0x5f, 0x9c, 0xc1, 0xa0, 0x48, 0x9e, 0xc1, 0x96, 0xc7, 0x0d, 0xf1, 0x2a, 0x3f, 0xea,
    0x80, 0xcc, 0xb6, 0xa5, 0xd9, 0x82, 0x96, 0x74, 0x34, 0xa9, 0x88, 0x79, 0x1d, 0xce, 0x77, 0xe9,
    0x6b, 0x5c, 0x07, 0xa7, 0x06, 0xbe, 0x68, 0x8e, 0xa4, 0xda, 0x79, 0x22, 0x4f, 0xda, 0xb1, 0xde,
    0xe8, 0x39, 0x6c, 0xb7, 0x82, 0x83, 0x92, 0x34, 0x60, 0xa2, 0x9d, 0xed, 0xe0, 0x88, 0x03, 0x7e,
    0x9c, 0x6c, 0x6e, 0xeb, 0x48, 0xd6, 0x03, 0x06,
];
#[rustfmt::skip]
const GOLDEN_MOE_IQ4_XS_F32_BITS: [u32; 256] = [
    0xc1ed3000, 0x4232c000, 0x40898000, 0xc218f800, 0x41a87000, 0x41a87000, 0x41df7000, 0x4170a000,
    0x420ea800, 0xc0b2c000, 0xc218f800, 0x41174000, 0xc12be000, 0x41a87000, 0x420ea800, 0x40898000,
    0xc12be000, 0x420ea800, 0x4170a000, 0xc1ed3000, 0xc1b63000, 0xbedc0000, 0xc1b63000, 0xc2423800,
    0x420ea800, 0xc0b2c000, 0x4232c000, 0xc12be000, 0x41a87000, 0x40898000, 0xc1ed3000, 0x40898000,
    0x41e7e000, 0xc1d66000, 0x41e7e000, 0xc20e3000, 0xc1408000, 0x4242b000, 0xc1408000, 0x3f0c0000,
    0xc28ae800, 0xc1d66000, 0xc2638000, 0xc0af0000, 0x4242b000, 0x415ac000, 0xc20e3000, 0xc1992000,
    0xc1d66000, 0x41e7e000, 0x41e7e000, 0x415ac000, 0x3f0c0000, 0xc2359000, 0x41a64000, 0x415ac000,
    0xc2359000, 0xc2638000, 0xc28ae800, 0x4216f000, 0xc28ae800, 0x41a64000, 0x4216f000, 0xc20e3000,
    0xc20e8000, 0xc1430000, 0x4237c000, 0xc2816000, 0xc2a6e000, 0x429ba000, 0x429ba000, 0xc2d3e000,
    0xc246c000, 0xc1430000, 0xc2d3e000, 0xc2d3e000, 0xc1bb8000, 0xc20e8000, 0xc2a6e000, 0x4237c000,
    0xbf700000, 0x41160000, 0xc1bb8000, 0x4273c000, 0x4237c000, 0x429ba000, 0xc1430000, 0xc246c000,
    0x4237c000, 0xc1430000, 0x4237c000, 0xc20e8000, 0x41160000, 0x4237c000, 0xc1430000, 0x42c30000,
    0xc29ec000, 0x417a0000, 0x41be0000, 0xc24f8000, 0x422c8000, 0xc24f8000, 0xc29ec000, 0xc2820000,
    0xc1af0000, 0x425e8000, 0x428d4000, 0x42048000, 0xc2820000, 0xc29ec000, 0x3f200000, 0x425e8000,
    0xc2820000, 0xc15c0000, 0xc24f8000, 0xc2228000, 0x428d4000, 0xc1f50000, 0x428d4000, 0x422c8000,
    0xc15c0000, 0x425e8000, 0xc1af0000, 0x41020000, 0x42048000, 0x417a0000, 0xc1f50000, 0x41020000,
    0x42aaa000, 0x41906000, 0x41034000, 0xc2626800, 0x42aaa000, 0xc1a41000, 0xc2b96400, 0xc1a41000,
    0x42d05c00, 0xc22de800, 0x41906000, 0x41e5b000, 0xc12aa000, 0x42882c00, 0x41906000, 0x4220c800,
    0xc22de800, 0xc12aa000, 0xc22de800, 0x42d05c00, 0xc2b96400, 0x42882c00, 0x42554800, 0xc2920400,
    0xbf520000, 0xc22de800, 0xc1f96000, 0xc1a41000, 0xc2626800, 0xbf520000, 0xc12aa000, 0x41034000,
    0x4265b000, 0xc173c000, 0xbf960000, 0xc173c000, 0xc2a1b800, 0xc2d09800, 0x413b8000, 0xc173c000,
    0xc2322000, 0xc2787000, 0x413b8000, 0x413b8000, 0x41ce4000, 0xc2d09800, 0xbf960000, 0xc2d09800,
    0x42985800, 0xc1ea6000, 0xbf960000, 0x413b8000, 0x42f3c000, 0xc2787000, 0x413b8000, 0xc2d09800,
    0x41ce4000, 0x42241000, 0x4314d400, 0xc1ea6000, 0x4314d400, 0xc2322000, 0x41ce4000, 0xbf960000,
    0x424eb800, 0xc1d2f000, 0xc15b6000, 0x42af1400, 0xc2ee5c00, 0xc1d2f000, 0x42db6000, 0xc2bbbc00,
    0xbf870000, 0xc15b6000, 0xc25f9800, 0x4128c000, 0x42af1400, 0x42891c00, 0x42af1400, 0x424eb800,
    0xc1d2f000, 0xc2918c00, 0x4128c000, 0x42af1400, 0x424eb800, 0xc2918c00, 0xc2205000, 0xc2918c00,
    0xc2bbbc00, 0x42891c00, 0x41b9a000, 0xc2205000, 0xbf870000, 0xbf870000, 0xc15b6000, 0x42891c00,
    0x425a4800, 0x420ea800, 0xc1ed3000, 0xc1ed3000, 0x425a4800, 0xbedc0000, 0x41df7000, 0xc218f800,
    0xc1b63000, 0xc1b63000, 0xc218f800, 0xc182a000, 0xbedc0000, 0x41174000, 0x41df7000, 0x41174000,
    0x41174000, 0xc12be000, 0xc0b2c000, 0xc218f800, 0xc218f800, 0xbedc0000, 0x425a4800, 0x40898000,
    0xc0b2c000, 0x41174000, 0x41174000, 0xc218f800, 0x41a87000, 0xc1ed3000, 0x425a4800, 0x425a4800,
];
#[rustfmt::skip]
const GOLDEN_MOE_IQ4_NL_BYTES: [u8; 18] = [
    0x00, 0x29, 0xd4, 0x3b, 0x4f, 0xf8, 0xa4, 0x0b, 0x08, 0xe2, 0x74, 0x0a, 0x80, 0xbd, 0x17, 0x82,
    0x0b, 0x32,
];
#[rustfmt::skip]
const GOLDEN_MOE_IQ4_NL_F32_BITS: [u32; 32] = [
    0xbff50000, 0x3fbe0000, 0x408d4000, 0x3d200000, 0xbff50000, 0x3fbe0000, 0x3d200000, 0xc04f8000,
    0xbff50000, 0x3f7a0000, 0xc09ec000, 0x402c8000, 0xbec80000, 0xc04f8000, 0x3fbe0000, 0xc04f8000,
    0x402c8000, 0xc0228000, 0xbff50000, 0x408d4000, 0x3f7a0000, 0xc09ec000, 0xc09ec000, 0x405e8000,
    0xbec80000, 0xc09ec000, 0x3d200000, 0x3fbe0000, 0xc0820000, 0x3d200000, 0xc09ec000, 0xc0228000,
];
#[rustfmt::skip]
const GOLDEN_MOE_Q2_0_BYTES: [u8; 18] = [
    0x00, 0x29, 0xdf, 0x36, 0xb8, 0xe9, 0x1e, 0xc0, 0x64, 0xa2, 0x91, 0x36, 0x3c, 0xf5, 0x6c, 0x0f,
    0xf5, 0xcb,
];
#[rustfmt::skip]
const GOLDEN_MOE_Q2_0_F32_BITS: [u32; 64] = [
    0x3da00000, 0x3da00000, 0x00000000, 0x3da00000, 0x3d200000, 0x00000000, 0x3da00000, 0xbd200000,
    0xbd200000, 0x3d200000, 0x3da00000, 0x3d200000, 0x00000000, 0x3d200000, 0x3d200000, 0x3da00000,
    0x3d200000, 0x3da00000, 0x00000000, 0xbd200000, 0xbd200000, 0xbd200000, 0xbd200000, 0x3da00000,
    0xbd200000, 0x00000000, 0x3d200000, 0x00000000, 0x3d200000, 0xbd200000, 0x3d200000, 0x3d200000,
    0x00000000, 0xbd200000, 0x00000000, 0x3d200000, 0x3d200000, 0x00000000, 0x3da00000, 0xbd200000,
    0xbd200000, 0x3da00000, 0x3da00000, 0xbd200000, 0x00000000, 0x00000000, 0x3da00000, 0x3da00000,
    0xbd200000, 0x3da00000, 0x3d200000, 0x00000000, 0x3da00000, 0x3da00000, 0xbd200000, 0xbd200000,
    0x00000000, 0x00000000, 0x3da00000, 0x3da00000, 0x3da00000, 0x3d200000, 0xbd200000, 0x3da00000,
];

#[rustfmt::skip]
static IQ1S_GRID_2BIT: [u16; 2048] = [
    0x0000, 0x0002, 0x0005, 0x0008, 0x000a, 0x0011, 0x0015, 0x0020, 0x0022, 0x0028, 0x002a, 0x0045,
    0x0051, 0x0054, 0x0056, 0x0065, 0x0080, 0x0082, 0x0088, 0x008a, 0x0095, 0x00a0, 0x00a2, 0x00a8,
    0x00aa, 0x0104, 0x0105, 0x0111, 0x0114, 0x0116, 0x0119, 0x011a, 0x0125, 0x0141, 0x0146, 0x0149,
    0x0152, 0x0155, 0x015a, 0x0161, 0x0164, 0x0166, 0x0168, 0x0185, 0x0191, 0x0194, 0x0196, 0x01a5,
    0x0200, 0x0202, 0x0208, 0x020a, 0x0215, 0x0220, 0x0222, 0x0228, 0x022a, 0x0245, 0x0251, 0x0259,
    0x0264, 0x0269, 0x0280, 0x0282, 0x0288, 0x028a, 0x0291, 0x0295, 0x0299, 0x02a0, 0x02a2, 0x02a8,
    0x02aa, 0x0411, 0x0414, 0x0416, 0x0425, 0x0441, 0x0449, 0x0455, 0x045a, 0x0464, 0x0465, 0x0491,
    0x0499, 0x04a5, 0x0501, 0x0504, 0x0505, 0x0506, 0x0515, 0x0518, 0x051a, 0x0529, 0x0540, 0x0545,
    0x054a, 0x0550, 0x0551, 0x0554, 0x0555, 0x0556, 0x0559, 0x0560, 0x0562, 0x0565, 0x0568, 0x056a,
    0x0581, 0x0591, 0x0595, 0x0598, 0x059a, 0x05a1, 0x05a4, 0x05a5, 0x05a6, 0x05a9, 0x0614, 0x0619,
    0x0641, 0x0644, 0x0650, 0x0652, 0x0655, 0x0658, 0x0660, 0x0661, 0x0666, 0x0669, 0x0685, 0x0691,
    0x0694, 0x0699, 0x0800, 0x0802, 0x0808, 0x080a, 0x0815, 0x0820, 0x0822, 0x0828, 0x082a, 0x0845,
    0x0851, 0x0856, 0x0865, 0x0880, 0x0882, 0x0888, 0x088a, 0x0895, 0x08a0, 0x08a2, 0x08a8, 0x08aa,
    0x0905, 0x0911, 0x0914, 0x0919, 0x0924, 0x0925, 0x0941, 0x0950, 0x0951, 0x0955, 0x0961, 0x0964,
    0x0969, 0x0991, 0x0994, 0x0996, 0x0999, 0x09a5, 0x0a00, 0x0a02, 0x0a08, 0x0a0a, 0x0a15, 0x0a20,
    0x0a22, 0x0a28, 0x0a2a, 0x0a45, 0x0a51, 0x0a59, 0x0a61, 0x0a65, 0x0a80, 0x0a82, 0x0a85, 0x0a88,
    0x0a8a, 0x0a95, 0x0aa0, 0x0aa2, 0x0aa8, 0x0aaa, 0x1010, 0x1011, 0x1014, 0x1019, 0x1024, 0x1025,
    0x1041, 0x1044, 0x1050, 0x1055, 0x1058, 0x1061, 0x1064, 0x1065, 0x1069, 0x1091, 0x1094, 0x1096,
    0x10a1, 0x10a5, 0x1101, 0x1104, 0x1106, 0x1109, 0x1110, 0x1112, 0x1115, 0x1118, 0x1121, 0x1124,
    0x1129, 0x1145, 0x114a, 0x1150, 0x1151, 0x1152, 0x1154, 0x1155, 0x1156, 0x1159, 0x1160, 0x1165,
    0x1184, 0x1192, 0x1195, 0x11a1, 0x11a4, 0x1211, 0x1214, 0x1216, 0x1225, 0x1240, 0x1246, 0x1249,
    0x1252, 0x1255, 0x1258, 0x125a, 0x1264, 0x1266, 0x1285, 0x1291, 0x1294, 0x1296, 0x12a5, 0x1401,
    0x1406, 0x1409, 0x1414, 0x1415, 0x1418, 0x1419, 0x1421, 0x1426, 0x1441, 0x1445, 0x1446, 0x1448,
    0x144a, 0x1451, 0x1454, 0x1455, 0x1456, 0x1459, 0x1462, 0x1465, 0x1468, 0x1484, 0x1489, 0x1490,
    0x1494, 0x1495, 0x1498, 0x1499, 0x149a, 0x14a1, 0x14a4, 0x14a5, 0x14a9, 0x1502, 0x1505, 0x150a,
    0x1511, 0x1514, 0x1515, 0x1516, 0x1519, 0x1520, 0x1522, 0x1525, 0x1528, 0x152a, 0x1541, 0x1544,
    0x1545, 0x1546, 0x1551, 0x1552, 0x1554, 0x1555, 0x1556, 0x1559, 0x155a, 0x1561, 0x1564, 0x1565,
    0x1566, 0x1569, 0x1580, 0x1582, 0x1584, 0x1585, 0x1588, 0x158a, 0x1590, 0x1591, 0x1594, 0x1595,
    0x1596, 0x1599, 0x159a, 0x15a0, 0x15a2, 0x15a5, 0x1601, 0x1604, 0x1605, 0x1606, 0x1615, 0x1616,
    0x1618, 0x161a, 0x1621, 0x1626, 0x1640, 0x1642, 0x1644, 0x1645, 0x1648, 0x164a, 0x1651, 0x1655,
    0x1656, 0x1658, 0x1659, 0x1661, 0x1664, 0x1665, 0x1668, 0x1669, 0x166a, 0x1686, 0x168a, 0x1692,
    0x1695, 0x16a4, 0x16a9, 0x1811, 0x1816, 0x1825, 0x1841, 0x1844, 0x1846, 0x1849, 0x1850, 0x1855,
    0x1858, 0x185a, 0x1860, 0x1861, 0x1864, 0x1866, 0x1869, 0x1885, 0x1891, 0x1894, 0x18a5, 0x1910,
    0x1912, 0x1915, 0x191a, 0x1921, 0x1925, 0x1942, 0x1944, 0x1945, 0x1948, 0x1951, 0x1954, 0x1955,
    0x1956, 0x1959, 0x195a, 0x1960, 0x1965, 0x196a, 0x1989, 0x1991, 0x1992, 0x1995, 0x1998, 0x19a1,
    0x19a6, 0x19a9, 0x1a09, 0x1a16, 0x1a24, 0x1a26, 0x1a44, 0x1a46, 0x1a49, 0x1a50, 0x1a52, 0x1a55,
    0x1a58, 0x1a61, 0x1a66, 0x1a69, 0x1a85, 0x1a91, 0x1a96, 0x1a9a, 0x2000, 0x2002, 0x2008, 0x200a,
    0x2015, 0x2020, 0x2022, 0x2025, 0x2028, 0x202a, 0x2045, 0x2051, 0x2059, 0x2061, 0x2065, 0x2080,
    0x2082, 0x2088, 0x208a, 0x2095, 0x20a0, 0x20a2, 0x20a5, 0x20a8, 0x20aa, 0x2105, 0x2111, 0x2114,
    0x2119, 0x2125, 0x2142, 0x2144, 0x2149, 0x2155, 0x2158, 0x215a, 0x2161, 0x2164, 0x2165, 0x2166,
    0x2185, 0x2190, 0x2196, 0x2199, 0x21a5, 0x2201, 0x2208, 0x220a, 0x2211, 0x2215, 0x2220, 0x2222,
    0x2228, 0x222a, 0x2245, 0x2251, 0x2256, 0x2259, 0x2265, 0x2281, 0x2288, 0x228a, 0x2291, 0x2295,
    0x22a0, 0x22a2, 0x22a8, 0x22aa, 0x2405, 0x2414, 0x2416, 0x2419, 0x2425, 0x2444, 0x2445, 0x2446,
    0x2449, 0x2452, 0x2455, 0x2458, 0x245a, 0x2466, 0x2485, 0x2491, 0x2494, 0x2499, 0x24a1, 0x24a5,
    0x2509, 0x2515, 0x2521, 0x2529, 0x2540, 0x2545, 0x2548, 0x2551, 0x2554, 0x2555, 0x2559, 0x2562,
    0x2565, 0x2568, 0x2589, 0x2590, 0x2594, 0x2595, 0x2598, 0x259a, 0x25a1, 0x25a4, 0x25a6, 0x25a9,
    0x2605, 0x2610, 0x2612, 0x2619, 0x2625, 0x2641, 0x2649, 0x2655, 0x2660, 0x2661, 0x2669, 0x2684,
    0x2686, 0x2690, 0x269a, 0x2800, 0x2802, 0x2808, 0x280a, 0x2815, 0x2820, 0x2822, 0x2828, 0x282a,
    0x2845, 0x2851, 0x2854, 0x2865, 0x2880, 0x2882, 0x2888, 0x288a, 0x28a0, 0x28a2, 0x28a8, 0x28aa,
    0x2909, 0x2911, 0x2914, 0x2919, 0x2925, 0x2946, 0x2949, 0x2952, 0x2955, 0x2961, 0x2964, 0x2966,
    0x2969, 0x2985, 0x2990, 0x2996, 0x2999, 0x29a4, 0x29a5, 0x2a00, 0x2a02, 0x2a08, 0x2a0a, 0x2a20,
    0x2a22, 0x2a28, 0x2a2a, 0x2a45, 0x2a51, 0x2a56, 0x2a59, 0x2a65, 0x2a80, 0x2a82, 0x2a88, 0x2a8a,
    0x2a95, 0x2aa0, 0x2aa2, 0x2aa8, 0x2aaa, 0x4005, 0x4011, 0x4016, 0x4025, 0x4049, 0x4052, 0x4055,
    0x4058, 0x405a, 0x4061, 0x4064, 0x4066, 0x4094, 0x4099, 0x40a1, 0x40a6, 0x4100, 0x4101, 0x4104,
    0x4106, 0x4109, 0x4112, 0x4115, 0x4116, 0x4118, 0x411a, 0x4121, 0x4126, 0x4129, 0x4145, 0x4148,
    0x414a, 0x4151, 0x4154, 0x4155, 0x4156, 0x4159, 0x415a, 0x4165, 0x4168, 0x416a, 0x4181, 0x4184,
    0x4186, 0x4190, 0x4192, 0x4195, 0x41a0, 0x41a1, 0x41a2, 0x4205, 0x4211, 0x4214, 0x4216, 0x4225,
    0x4241, 0x4252, 0x4255, 0x425a, 0x4264, 0x4269, 0x4289, 0x4294, 0x42a5, 0x4401, 0x4415, 0x4419,
    0x4429, 0x4445, 0x4448, 0x444a, 0x4451, 0x4454, 0x4455, 0x4456, 0x4461, 0x4462, 0x4465, 0x4468,
    0x446a, 0x4481, 0x4486, 0x4489, 0x4490, 0x4492, 0x4495, 0x44a0, 0x44a1, 0x44a9, 0x4501, 0x4502,
    0x4505, 0x450a, 0x4511, 0x4514, 0x4515, 0x4516, 0x4519, 0x4520, 0x4525, 0x452a, 0x4541, 0x4544,
    0x4545, 0x4546, 0x4549, 0x4550, 0x4551, 0x4554, 0x4555, 0x4556, 0x4558, 0x4559, 0x4561, 0x4564,
    0x4565, 0x4566, 0x4569, 0x4582, 0x4584, 0x4585, 0x4588, 0x4591, 0x4594, 0x4595, 0x4596, 0x4599,
    0x459a, 0x45a5, 0x45a8, 0x45aa, 0x4601, 0x4605, 0x4609, 0x4614, 0x4615, 0x4618, 0x461a, 0x4621,
    0x4624, 0x4629, 0x4640, 0x4642, 0x4645, 0x4648, 0x4650, 0x4651, 0x4652, 0x4655, 0x4656, 0x4659,
    0x4662, 0x4665, 0x4668, 0x4681, 0x4685, 0x468a, 0x4694, 0x4695, 0x46a1, 0x46a4, 0x46a6, 0x4805,
    0x4811, 0x4815, 0x481a, 0x4825, 0x4842, 0x4849, 0x4850, 0x4855, 0x4858, 0x4861, 0x4864, 0x4866,
    0x4869, 0x4885, 0x4891, 0x4894, 0x4896, 0x4899, 0x48a5, 0x4901, 0x4905, 0x4906, 0x490a, 0x4910,
    0x4914, 0x4915, 0x4918, 0x4921, 0x4924, 0x4926, 0x4940, 0x4945, 0x494a, 0x4951, 0x4952, 0x4954,
    0x4955, 0x4956, 0x4959, 0x4960, 0x4962, 0x4965, 0x4966, 0x496a, 0x4986, 0x4989, 0x4992, 0x4995,
    0x4996, 0x4998, 0x49a1, 0x49a4, 0x49a6, 0x49a9, 0x4a16, 0x4a44, 0x4a46, 0x4a49, 0x4a55, 0x4a58,
    0x4a5a, 0x4a64, 0x4a69, 0x4a94, 0x4aa5, 0x5001, 0x5004, 0x5005, 0x5006, 0x5009, 0x5012, 0x5015,
    0x501a, 0x5021, 0x5024, 0x5029, 0x5040, 0x5045, 0x5048, 0x5051, 0x5054, 0x5055, 0x5056, 0x5059,
    0x5065, 0x5068, 0x5086, 0x5089, 0x5095, 0x5098, 0x50a0, 0x50a1, 0x50a6, 0x50a9, 0x5105, 0x5108,
    0x5109, 0x510a, 0x5111, 0x5114, 0x5115, 0x5116, 0x5118, 0x5119, 0x5120, 0x5125, 0x5126, 0x5128,
    0x512a, 0x5141, 0x5144, 0x5145, 0x5146, 0x5149, 0x5150, 0x5151, 0x5152, 0x5154, 0x5155, 0x5156,
    0x5158, 0x5159, 0x515a, 0x5161, 0x5164, 0x5165, 0x5166, 0x5169, 0x5182, 0x5185, 0x5191, 0x5194,
    0x5195, 0x5196, 0x5199, 0x51a0, 0x51a5, 0x51aa, 0x5201, 0x5206, 0x5212, 0x5215, 0x521a, 0x5221,
    0x5224, 0x5242, 0x5245, 0x524a, 0x5251, 0x5254, 0x5255, 0x5256, 0x5259, 0x5262, 0x5265, 0x5285,
    0x5290, 0x5292, 0x5295, 0x5299, 0x529a, 0x52a4, 0x5404, 0x5405, 0x5411, 0x5414, 0x5415, 0x5416,
    0x5418, 0x5419, 0x5421, 0x5425, 0x5428, 0x542a, 0x5441, 0x5444, 0x5445, 0x5446, 0x5449, 0x544a,
    0x5450, 0x5451, 0x5454, 0x5455, 0x5456, 0x5458, 0x5459, 0x545a, 0x5461, 0x5462, 0x5464, 0x5465,
    0x5466, 0x5469, 0x5480, 0x5488, 0x548a, 0x5491, 0x5494, 0x5495, 0x5496, 0x5499, 0x54a1, 0x54a4,
    0x54a5, 0x54aa, 0x5501, 0x5502, 0x5504, 0x5505, 0x5506, 0x5509, 0x5510, 0x5511, 0x5512, 0x5514,
    0x5515, 0x5516, 0x5519, 0x551a, 0x5521, 0x5524, 0x5525, 0x5526, 0x5529, 0x5540, 0x5541, 0x5542,
    0x5544, 0x5545, 0x5546, 0x5548, 0x5549, 0x5550, 0x5551, 0x5552, 0x5554, 0x5555, 0x5556, 0x5558,
    0x5559, 0x555a, 0x5560, 0x5561, 0x5564, 0x5565, 0x5566, 0x5568, 0x5569, 0x556a, 0x5581, 0x5584,
    0x5585, 0x5589, 0x558a, 0x5590, 0x5591, 0x5594, 0x5595, 0x5596, 0x5598, 0x5599, 0x55a1, 0x55a4,
    0x55a5, 0x55a6, 0x55a9, 0x5600, 0x5601, 0x5602, 0x5604, 0x5606, 0x5608, 0x5609, 0x5611, 0x5614,
    0x5615, 0x5618, 0x5619, 0x5620, 0x5621, 0x5622, 0x5624, 0x5625, 0x5626, 0x5628, 0x5629, 0x5641,
    0x5645, 0x5646, 0x5648, 0x5649, 0x564a, 0x5650, 0x5651, 0x5652, 0x5654, 0x5655, 0x5656, 0x5658,
    0x5659, 0x565a, 0x5661, 0x5664, 0x5665, 0x5669, 0x5682, 0x5685, 0x5686, 0x5688, 0x5689, 0x568a,
    0x5691, 0x5695, 0x569a, 0x56a2, 0x56a5, 0x56a6, 0x56a8, 0x56a9, 0x5804, 0x5805, 0x5806, 0x5809,
    0x5810, 0x5815, 0x5818, 0x5821, 0x582a, 0x5845, 0x5848, 0x584a, 0x5851, 0x5854, 0x5855, 0x5856,
    0x5858, 0x5859, 0x5860, 0x5862, 0x5864, 0x5865, 0x5882, 0x5889, 0x5890, 0x5892, 0x5895, 0x5898,
    0x58a1, 0x58a9, 0x5901, 0x5902, 0x5905, 0x590a, 0x5911, 0x5914, 0x5915, 0x5916, 0x5919, 0x5925,
    0x5941, 0x5944, 0x5945, 0x5946, 0x5949, 0x5950, 0x5951, 0x5952, 0x5954, 0x5955, 0x5956, 0x5958,
    0x5959, 0x595a, 0x5961, 0x5964, 0x5965, 0x5966, 0x5969, 0x5981, 0x5985, 0x5989, 0x5991, 0x5994,
    0x5995, 0x5996, 0x5998, 0x5999, 0x59a5, 0x5a04, 0x5a08, 0x5a15, 0x5a1a, 0x5a20, 0x5a25, 0x5a26,
    0x5a29, 0x5a45, 0x5a48, 0x5a49, 0x5a51, 0x5a55, 0x5a56, 0x5a58, 0x5a59, 0x5a62, 0x5a65, 0x5a68,
    0x5a6a, 0x5a81, 0x5a8a, 0x5a92, 0x5a95, 0x5a96, 0x5a98, 0x5a9a, 0x5aa1, 0x6005, 0x6014, 0x6016,
    0x6019, 0x6025, 0x6044, 0x6050, 0x6055, 0x6056, 0x6058, 0x605a, 0x6061, 0x6064, 0x6066, 0x6069,
    0x6081, 0x6096, 0x60a5, 0x6101, 0x6104, 0x6106, 0x6109, 0x6112, 0x6115, 0x6121, 0x6122, 0x6126,
    0x6129, 0x6145, 0x6149, 0x6151, 0x6155, 0x6156, 0x6159, 0x6165, 0x6166, 0x616a, 0x6184, 0x618a,
    0x6192, 0x6195, 0x61a1, 0x61a6, 0x61a9, 0x6211, 0x6216, 0x6219, 0x6240, 0x6241, 0x6246, 0x6255,
    0x6256, 0x6258, 0x6260, 0x6285, 0x6291, 0x6296, 0x62a5, 0x6411, 0x6412, 0x6415, 0x6416, 0x641a,
    0x6421, 0x6426, 0x6429, 0x6440, 0x6442, 0x6445, 0x6448, 0x644a, 0x6451, 0x6454, 0x6455, 0x6456,
    0x6459, 0x645a, 0x6460, 0x6462, 0x6465, 0x6484, 0x6485, 0x6489, 0x6490, 0x6492, 0x6494, 0x6495,
    0x6496, 0x6498, 0x649a, 0x64a1, 0x64a4, 0x64a9, 0x6505, 0x6508, 0x650a, 0x6511, 0x6515, 0x6516,
    0x6519, 0x6544, 0x6545, 0x6546, 0x6549, 0x6550, 0x6551, 0x6554, 0x6555, 0x6556, 0x6559, 0x6561,
    0x6564, 0x6565, 0x6566, 0x6569, 0x6586, 0x6589, 0x658a, 0x6591, 0x6595, 0x6596, 0x6599, 0x659a,
    0x65a2, 0x65a5, 0x65a6, 0x65a8, 0x6602, 0x6609, 0x6615, 0x6620, 0x6626, 0x6628, 0x6629, 0x6640,
    0x6645, 0x6648, 0x664a, 0x6651, 0x6654, 0x6655, 0x6656, 0x6658, 0x665a, 0x6660, 0x6665, 0x6668,
    0x6680, 0x6682, 0x6685, 0x668a, 0x6694, 0x6696, 0x6698, 0x6699, 0x66a0, 0x66a4, 0x66a6, 0x66aa,
    0x6816, 0x6819, 0x6825, 0x6841, 0x6852, 0x6855, 0x685a, 0x6861, 0x6869, 0x6885, 0x6891, 0x6898,
    0x68a6, 0x6901, 0x6904, 0x6910, 0x6915, 0x6921, 0x6924, 0x6926, 0x6929, 0x6940, 0x6941, 0x6945,
    0x6946, 0x6948, 0x6951, 0x6954, 0x6955, 0x6956, 0x6959, 0x6960, 0x6965, 0x696a, 0x6982, 0x6984,
    0x698a, 0x6995, 0x69a1, 0x69a4, 0x69a5, 0x69a9, 0x6a11, 0x6a16, 0x6a18, 0x6a41, 0x6a44, 0x6a49,
    0x6a50, 0x6a55, 0x6a58, 0x6a5a, 0x6a64, 0x6a65, 0x6a69, 0x6a86, 0x6a94, 0x6a98, 0x6a9a, 0x6aa6,
    0x8000, 0x8002, 0x8008, 0x800a, 0x8020, 0x8022, 0x8028, 0x802a, 0x8045, 0x8050, 0x8051, 0x8054,
    0x8056, 0x8059, 0x8065, 0x8080, 0x8082, 0x8088, 0x808a, 0x8095, 0x80a0, 0x80a2, 0x80a8, 0x80aa,
    0x8105, 0x8111, 0x8114, 0x8116, 0x8119, 0x8125, 0x8141, 0x8144, 0x8149, 0x8150, 0x8152, 0x8155,
    0x8156, 0x8158, 0x8159, 0x8164, 0x8166, 0x8169, 0x8185, 0x8189, 0x8194, 0x8196, 0x8199, 0x81a5,
    0x8200, 0x8202, 0x8208, 0x820a, 0x8215, 0x8220, 0x8222, 0x8228, 0x822a, 0x8251, 0x8254, 0x8259,
    0x8265, 0x8280, 0x8282, 0x8288, 0x828a, 0x8295, 0x82a0, 0x82a2, 0x82a8, 0x82aa, 0x8414, 0x8419,
    0x8441, 0x8444, 0x8451, 0x8455, 0x845a, 0x8461, 0x8464, 0x8469, 0x8494, 0x8499, 0x8501, 0x8509,
    0x8512, 0x8515, 0x851a, 0x8526, 0x8529, 0x8540, 0x8541, 0x8545, 0x8548, 0x8551, 0x8554, 0x8555,
    0x8556, 0x8559, 0x855a, 0x8565, 0x8566, 0x8568, 0x856a, 0x8581, 0x8584, 0x8586, 0x8589, 0x8590,
    0x8592, 0x8595, 0x8598, 0x85a6, 0x8611, 0x8616, 0x8619, 0x8625, 0x8641, 0x8644, 0x8649, 0x864a,
    0x8650, 0x8655, 0x8659, 0x865a, 0x8661, 0x8666, 0x866a, 0x8685, 0x8691, 0x869a, 0x86a4, 0x8800,
    0x8802, 0x8808, 0x880a, 0x8815, 0x8820, 0x8822, 0x8828, 0x882a, 0x8841, 0x8845, 0x8851, 0x8854,
    0x8859, 0x8865, 0x8869, 0x8880, 0x8882, 0x8888, 0x888a, 0x8895, 0x88a0, 0x88a2, 0x88a8, 0x88aa,
    0x8905, 0x8906, 0x8911, 0x8914, 0x8916, 0x8925, 0x8941, 0x8944, 0x8946, 0x8949, 0x8950, 0x8952,
    0x8955, 0x895a, 0x8961, 0x8964, 0x8985, 0x8996, 0x8999, 0x89a5, 0x8a00, 0x8a02, 0x8a08, 0x8a0a,
    0x8a15, 0x8a20, 0x8a22, 0x8a28, 0x8a2a, 0x8a45, 0x8a51, 0x8a54, 0x8a56, 0x8a80, 0x8a82, 0x8a88,
    0x8a8a, 0x8a95, 0x8aa0, 0x8aa2, 0x8aa8, 0x8aaa, 0x9005, 0x9011, 0x9016, 0x9018, 0x9019, 0x9025,
    0x9041, 0x9046, 0x9049, 0x9055, 0x9058, 0x905a, 0x9069, 0x906a, 0x9085, 0x9091, 0x9094, 0x9096,
    0x9099, 0x90a5, 0x9101, 0x9104, 0x9106, 0x9109, 0x9110, 0x9115, 0x9118, 0x911a, 0x9121, 0x9124,
    0x9126, 0x9129, 0x9140, 0x9145, 0x9150, 0x9151, 0x9154, 0x9155, 0x9156, 0x9159, 0x9162, 0x9165,
    0x9184, 0x9186, 0x9192, 0x9195, 0x9198, 0x91a1, 0x91a4, 0x91a6, 0x91a9, 0x9205, 0x9211, 0x9214,
    0x9219, 0x9225, 0x9244, 0x9246, 0x9249, 0x9250, 0x9252, 0x9255, 0x9258, 0x9266, 0x9269, 0x9285,
    0x9294, 0x9296, 0x92a9, 0x9401, 0x9404, 0x9406, 0x9410, 0x9415, 0x9418, 0x9426, 0x9440, 0x944a,
    0x9451, 0x9454, 0x9455, 0x9456, 0x9458, 0x9459, 0x9460, 0x9461, 0x9462, 0x9465, 0x9484, 0x9486,
    0x9492, 0x9494, 0x9495, 0x9498, 0x94a1, 0x94a9, 0x9500, 0x9505, 0x9508, 0x950a, 0x9510, 0x9511,
    0x9514, 0x9515, 0x9516, 0x9519, 0x9521, 0x9525, 0x9529, 0x952a, 0x9541, 0x9544, 0x9545, 0x9546,
    0x9549, 0x9550, 0x9551, 0x9552, 0x9554, 0x9555, 0x9556, 0x9558, 0x9559, 0x955a, 0x9561, 0x9564,
    0x9565, 0x9566, 0x9569, 0x9581, 0x9585, 0x9588, 0x9591, 0x9592, 0x9594, 0x9595, 0x9596, 0x9599,
    0x959a, 0x95a0, 0x95a2, 0x95a5, 0x95a8, 0x95aa, 0x9601, 0x9604, 0x9610, 0x9615, 0x9619, 0x9620,
    0x9626, 0x9629, 0x9645, 0x9648, 0x9649, 0x9651, 0x9652, 0x9655, 0x9656, 0x9659, 0x9665, 0x9668,
    0x9682, 0x9684, 0x9689, 0x968a, 0x9692, 0x9694, 0x9695, 0x96a4, 0x96a6, 0x96a9, 0x9805, 0x9816,
    0x9819, 0x9825, 0x9841, 0x9846, 0x9850, 0x9852, 0x9855, 0x9856, 0x985a, 0x9864, 0x9865, 0x9885,
    0x9891, 0x9896, 0x9899, 0x98a5, 0x9904, 0x9906, 0x9909, 0x9910, 0x9912, 0x9915, 0x9918, 0x991a,
    0x9920, 0x9921, 0x9924, 0x9926, 0x9940, 0x9942, 0x9945, 0x9948, 0x994a, 0x9951, 0x9954, 0x9955,
    0x9956, 0x9959, 0x9962, 0x9965, 0x9966, 0x996a, 0x9981, 0x9984, 0x9990, 0x9992, 0x9995, 0x999a,
    0x99a1, 0x99a6, 0x9a05, 0x9a15, 0x9a25, 0x9a44, 0x9a46, 0x9a49, 0x9a50, 0x9a55, 0x9a58, 0x9a61,
    0x9a85, 0x9a91, 0x9a94, 0x9a95, 0x9a96, 0xa000, 0xa002, 0xa008, 0xa00a, 0xa015, 0xa020, 0xa022,
    0xa028, 0xa02a, 0xa045, 0xa051, 0xa054, 0xa056, 0xa059, 0xa080, 0xa082, 0xa088, 0xa08a, 0xa095,
    0xa0a0, 0xa0a2, 0xa0a8, 0xa0aa, 0xa105, 0xa109, 0xa111, 0xa114, 0xa116, 0xa119, 0xa11a, 0xa146,
    0xa149, 0xa151, 0xa155, 0xa158, 0xa15a, 0xa161, 0xa164, 0xa185, 0xa190, 0xa192, 0xa196, 0xa199,
    0xa202, 0xa208, 0xa20a, 0xa210, 0xa219, 0xa222, 0xa228, 0xa22a, 0xa245, 0xa251, 0xa256, 0xa259,
    0xa265, 0xa280, 0xa282, 0xa288, 0xa28a, 0xa295, 0xa2a0, 0xa2a2, 0xa2a8, 0xa2aa, 0xa419, 0xa425,
    0xa441, 0xa444, 0xa450, 0xa454, 0xa455, 0xa458, 0xa45a, 0xa461, 0xa465, 0xa466, 0xa468, 0xa469,
    0xa485, 0xa506, 0xa509, 0xa510, 0xa512, 0xa515, 0xa518, 0xa526, 0xa529, 0xa542, 0xa545, 0xa551,
    0xa554, 0xa555, 0xa556, 0xa559, 0xa565, 0xa56a, 0xa581, 0xa584, 0xa585, 0xa586, 0xa589, 0xa592,
    0xa595, 0xa598, 0xa605, 0xa611, 0xa616, 0xa61a, 0xa621, 0xa625, 0xa644, 0xa646, 0xa64a, 0xa652,
    0xa655, 0xa656, 0xa658, 0xa660, 0xa662, 0xa686, 0xa690, 0xa695, 0xa696, 0xa699, 0xa6a1, 0xa6a4,
    0xa6a6, 0xa800, 0xa802, 0xa808, 0xa80a, 0xa820, 0xa822, 0xa828, 0xa82a, 0xa851, 0xa854, 0xa856,
    0xa859, 0xa880, 0xa882, 0xa888, 0xa88a, 0xa895, 0xa8a0, 0xa8a2, 0xa8a8, 0xa8aa, 0xa905, 0xa914,
    0xa919, 0xa921, 0xa925, 0xa941, 0xa950, 0xa955, 0xa95a, 0xa961, 0xa966, 0xa969, 0xa990, 0xa996,
    0xaa00, 0xaa02, 0xaa08, 0xaa0a, 0xaa20, 0xaa22, 0xaa28, 0xaa2a, 0xaa51, 0xaa54, 0xaa56, 0xaa80,
    0xaa82, 0xaa88, 0xaa8a, 0xaa95, 0xaaa0, 0xaaa2, 0xaaa8, 0xaaaa,
];

#[rustfmt::skip]
static IQ2XXS_GRID_2BIT: [u16; 256] = [
    0x0000, 0x0002, 0x0005, 0x0008, 0x000a, 0x0011, 0x0014, 0x0020, 0x0022, 0x0028, 0x002a, 0x0041,
    0x0044, 0x0050, 0x0058, 0x0061, 0x0064, 0x0080, 0x0082, 0x008a, 0x00a2, 0x0101, 0x0104, 0x0110,
    0x0115, 0x0140, 0x0184, 0x0198, 0x0200, 0x0202, 0x0222, 0x0282, 0x0401, 0x0404, 0x0410, 0x0421,
    0x0424, 0x0440, 0x0442, 0x0448, 0x0460, 0x0481, 0x0484, 0x0490, 0x04a4, 0x0500, 0x0502, 0x0508,
    0x0520, 0x0546, 0x0569, 0x0580, 0x0591, 0x0609, 0x0610, 0x0640, 0x0684, 0x06a4, 0x0800, 0x0805,
    0x0808, 0x0814, 0x0828, 0x0841, 0x0844, 0x0850, 0x0852, 0x0888, 0x0904, 0x0940, 0x0a02, 0x0a14,
    0x1001, 0x1004, 0x1010, 0x1021, 0x1040, 0x1060, 0x1084, 0x1090, 0x1095, 0x1100, 0x1108, 0x1120,
    0x1150, 0x115a, 0x1180, 0x1224, 0x1245, 0x1400, 0x1408, 0x1420, 0x1425, 0x1449, 0x1480, 0x1518,
    0x1562, 0x1600, 0x1616, 0x1801, 0x1804, 0x1810, 0x1840, 0x1881, 0x1900, 0x1905, 0x19a0, 0x1a51,
    0x2000, 0x2002, 0x200a, 0x2044, 0x2061, 0x2080, 0x2082, 0x2129, 0x2148, 0x2200, 0x2202, 0x2401,
    0x2404, 0x2410, 0x2440, 0x2456, 0x2500, 0x2541, 0x2564, 0x2690, 0x2808, 0x2820, 0x2894, 0x2a44,
    0x4001, 0x4004, 0x4010, 0x4018, 0x4021, 0x4024, 0x4040, 0x4048, 0x4056, 0x4060, 0x4081, 0x4084,
    0x4090, 0x4100, 0x4120, 0x4161, 0x4180, 0x4185, 0x4201, 0x4210, 0x4248, 0x4256, 0x4268, 0x4400,
    0x4408, 0x4420, 0x4480, 0x4499, 0x4512, 0x4524, 0x4600, 0x4801, 0x4804, 0x4810, 0x4840, 0x4845,
    0x4900, 0x4958, 0x4961, 0x4982, 0x4a45, 0x4a90, 0x5000, 0x5008, 0x5011, 0x5019, 0x5020, 0x5080,
    0x5088, 0x5104, 0x5142, 0x51a4, 0x5291, 0x5490, 0x5492, 0x550a, 0x5601, 0x5654, 0x5800, 0x5811,
    0x5819, 0x5864, 0x5940, 0x5a08, 0x6004, 0x6010, 0x6040, 0x6068, 0x6100, 0x6155, 0x6218, 0x6260,
    0x6400, 0x6405, 0x6510, 0x6512, 0x6584, 0x6842, 0x8000, 0x8002, 0x800a, 0x8041, 0x8082, 0x8104,
    0x8118, 0x8140, 0x8211, 0x8401, 0x8404, 0x8410, 0x8415, 0x8440, 0x8460, 0x8500, 0x8546, 0x8594,
    0x8609, 0x8640, 0x8660, 0x8802, 0x8904, 0x8a11, 0x9004, 0x9010, 0x9024, 0x9040, 0x90a1, 0x9116,
    0x9180, 0x9245, 0x9400, 0x9422, 0x9444, 0x9551, 0x9881, 0x9920, 0xa002, 0xa050, 0xa085, 0xa109,
    0xa200, 0xa418, 0xa850, 0xa904,
];

#[rustfmt::skip]
static IQ2XS_GRID_2BIT: [u16; 512] = [
    0x0000, 0x0002, 0x0005, 0x0008, 0x000a, 0x0011, 0x0014, 0x0016, 0x0019, 0x0020, 0x0022, 0x0025,
    0x0028, 0x0041, 0x0044, 0x0046, 0x0049, 0x0050, 0x0052, 0x0055, 0x0058, 0x0061, 0x0064, 0x0080,
    0x0082, 0x0085, 0x0088, 0x0091, 0x0094, 0x0099, 0x00a0, 0x0101, 0x0104, 0x0106, 0x0109, 0x0110,
    0x0112, 0x0115, 0x0118, 0x011a, 0x0121, 0x0124, 0x0140, 0x0142, 0x0145, 0x0148, 0x0151, 0x0154,
    0x0160, 0x0168, 0x0181, 0x0184, 0x0190, 0x0200, 0x0202, 0x0205, 0x0208, 0x0211, 0x0214, 0x0220,
    0x0241, 0x0244, 0x0250, 0x0255, 0x0280, 0x028a, 0x0401, 0x0404, 0x0406, 0x0409, 0x0410, 0x0412,
    0x0415, 0x0418, 0x0421, 0x0424, 0x0440, 0x0442, 0x0445, 0x0448, 0x0451, 0x0454, 0x0456, 0x0460,
    0x0481, 0x0484, 0x0490, 0x0500, 0x0502, 0x0505, 0x0508, 0x0511, 0x0514, 0x0520, 0x0541, 0x0544,
    0x0550, 0x0561, 0x0580, 0x0601, 0x0604, 0x0610, 0x0626, 0x0640, 0x0642, 0x0684, 0x0800, 0x0802,
    0x0805, 0x0808, 0x080a, 0x0811, 0x0814, 0x0820, 0x0825, 0x0841, 0x0844, 0x0850, 0x0858, 0x0880,
    0x08a0, 0x08aa, 0x0901, 0x0904, 0x0910, 0x0940, 0x0981, 0x0989, 0x0a00, 0x0a20, 0x0a28, 0x0a96,
    0x0aa0, 0x1001, 0x1004, 0x1006, 0x1009, 0x1010, 0x1012, 0x1015, 0x1018, 0x1021, 0x1024, 0x1040,
    0x1042, 0x1045, 0x1048, 0x1051, 0x1054, 0x1060, 0x106a, 0x1081, 0x1084, 0x1090, 0x1100, 0x1102,
    0x1105, 0x1108, 0x1111, 0x1114, 0x1120, 0x1141, 0x1144, 0x1150, 0x1180, 0x1194, 0x1196, 0x1201,
    0x1204, 0x1206, 0x1210, 0x1240, 0x1260, 0x1400, 0x1402, 0x1405, 0x1408, 0x1411, 0x1414, 0x1420,
    0x1441, 0x1444, 0x1449, 0x1450, 0x1464, 0x1480, 0x1501, 0x1504, 0x1510, 0x1540, 0x1600, 0x1614,
    0x1649, 0x1801, 0x1804, 0x1810, 0x1812, 0x1840, 0x1854, 0x1886, 0x1900, 0x1905, 0x1966, 0x1a51,
    0x1aa9, 0x2000, 0x2002, 0x2005, 0x2008, 0x200a, 0x2011, 0x2014, 0x2020, 0x2041, 0x2044, 0x2050,
    0x2080, 0x20a0, 0x2101, 0x2104, 0x2110, 0x2140, 0x2148, 0x2165, 0x2200, 0x2222, 0x2280, 0x22a8,
    0x2401, 0x2404, 0x2410, 0x2429, 0x2440, 0x2500, 0x2541, 0x2552, 0x2599, 0x2601, 0x261a, 0x26a6,
    0x2800, 0x2808, 0x280a, 0x2820, 0x2855, 0x2888, 0x28a2, 0x2968, 0x2990, 0x2a08, 0x2a20, 0x2a82,
    0x2a88, 0x2a8a, 0x4001, 0x4004, 0x4006, 0x4009, 0x4010, 0x4012, 0x4015, 0x4018, 0x4021, 0x4024,
    0x4040, 0x4042, 0x4045, 0x4048, 0x404a, 0x4051, 0x4054, 0x4060, 0x4065, 0x4081, 0x4084, 0x4090,
    0x4100, 0x4102, 0x4105, 0x4108, 0x4111, 0x4114, 0x4120, 0x4141, 0x4144, 0x4150, 0x4180, 0x4185,
    0x41a2, 0x4201, 0x4204, 0x4210, 0x4212, 0x4229, 0x4240, 0x4400, 0x4402, 0x4405, 0x4408, 0x4411,
    0x4414, 0x4419, 0x4420, 0x4441, 0x4444, 0x4450, 0x4480, 0x4494, 0x4501, 0x4504, 0x4510, 0x4524,
    0x4540, 0x459a, 0x4600, 0x460a, 0x4644, 0x4650, 0x4801, 0x4804, 0x4810, 0x4840, 0x4845, 0x4854,
    0x4862, 0x4900, 0x4911, 0x4944, 0x4950, 0x4969, 0x4a04, 0x5000, 0x5002, 0x5005, 0x5008, 0x5011,
    0x5014, 0x5020, 0x5028, 0x5041, 0x5044, 0x5050, 0x5080, 0x5101, 0x5104, 0x5110, 0x5115, 0x5140,
    0x5142, 0x5200, 0x5244, 0x52aa, 0x5401, 0x5404, 0x5410, 0x5421, 0x5440, 0x5460, 0x5481, 0x54a1,
    0x5500, 0x5508, 0x5580, 0x5588, 0x5621, 0x5668, 0x56a1, 0x5800, 0x5814, 0x5841, 0x5850, 0x5899,
    0x591a, 0x5940, 0x5942, 0x5a85, 0x6001, 0x6004, 0x6010, 0x6040, 0x6054, 0x6062, 0x6086, 0x60a9,
    0x6100, 0x6224, 0x624a, 0x6292, 0x6400, 0x6416, 0x6510, 0x6540, 0x6545, 0x65a4, 0x6801, 0x686a,
    0x6925, 0x6a06, 0x6a54, 0x6a62, 0x8000, 0x8002, 0x8005, 0x8008, 0x8011, 0x8014, 0x8020, 0x802a,
    0x8041, 0x8044, 0x8050, 0x8080, 0x8082, 0x80a8, 0x80aa, 0x8101, 0x8104, 0x8106, 0x8110, 0x8140,
    0x8151, 0x8159, 0x8200, 0x8220, 0x8280, 0x8282, 0x82a0, 0x82a8, 0x8401, 0x8404, 0x8410, 0x8412,
    0x8415, 0x8440, 0x8460, 0x8489, 0x8500, 0x8544, 0x85a5, 0x8618, 0x866a, 0x8800, 0x8808, 0x8825,
    0x885a, 0x8880, 0x8882, 0x88a8, 0x8906, 0x8a22, 0x8a80, 0x8a88, 0x8a96, 0x8aa8, 0x9001, 0x9004,
    0x9010, 0x9040, 0x9056, 0x9084, 0x9100, 0x9122, 0x9164, 0x9256, 0x9289, 0x9400, 0x9405, 0x9444,
    0x9450, 0x9458, 0x9529, 0x9590, 0x9592, 0x9641, 0x9851, 0x98a6, 0x9949, 0x9a15, 0x9a60, 0xa000,
    0xa002, 0xa008, 0xa00a, 0xa020, 0xa02a, 0xa0a0, 0xa151, 0xa159, 0xa1a6, 0xa200, 0xa202, 0xa208,
    0xa22a, 0xa280, 0xa2a0, 0xa440, 0xa495, 0xa665, 0xa698, 0xa80a, 0xa820, 0xa822, 0xa828, 0xa8a0,
    0xa8a8, 0xa904, 0xa984, 0xa986, 0xaa28, 0xaa2a, 0xaa91, 0xaaaa,
];

#[rustfmt::skip]
static IQ2S_GRID_2BIT: [u16; 1024] = [
    0x0000, 0x0002, 0x0005, 0x0008, 0x000a, 0x0011, 0x0014, 0x0016, 0x0019, 0x0020, 0x0022, 0x0025,
    0x0028, 0x0041, 0x0044, 0x0046, 0x0049, 0x0050, 0x0052, 0x0055, 0x0058, 0x0061, 0x0064, 0x0066,
    0x0069, 0x0080, 0x0082, 0x0085, 0x0088, 0x0091, 0x0094, 0x00a0, 0x00a5, 0x00aa, 0x0101, 0x0104,
    0x0106, 0x0109, 0x0110, 0x0112, 0x0115, 0x0118, 0x0121, 0x0124, 0x0140, 0x0142, 0x0145, 0x0148,
    0x0151, 0x0154, 0x0156, 0x0159, 0x0160, 0x0165, 0x0168, 0x0181, 0x0184, 0x0190, 0x0192, 0x0195,
    0x01a1, 0x01a4, 0x0200, 0x0202, 0x0205, 0x0208, 0x0211, 0x0214, 0x0220, 0x022a, 0x0241, 0x0244,
    0x0246, 0x0249, 0x0250, 0x0255, 0x0280, 0x0285, 0x028a, 0x0294, 0x02a2, 0x0401, 0x0404, 0x0406,
    0x0409, 0x0410, 0x0412, 0x0415, 0x0418, 0x0421, 0x0424, 0x0426, 0x0429, 0x0440, 0x0442, 0x0445,
    0x0448, 0x044a, 0x0451, 0x0454, 0x0456, 0x0459, 0x0460, 0x0462, 0x0465, 0x0481, 0x0484, 0x0486,
    0x0489, 0x0490, 0x0495, 0x0498, 0x04a1, 0x04a4, 0x0500, 0x0502, 0x0505, 0x0508, 0x050a, 0x0511,
    0x0514, 0x0516, 0x0519, 0x0520, 0x0525, 0x0528, 0x0541, 0x0544, 0x0546, 0x0549, 0x0550, 0x0552,
    0x0555, 0x0558, 0x0561, 0x0564, 0x0580, 0x0582, 0x0585, 0x0588, 0x0591, 0x0594, 0x05a0, 0x0601,
    0x0604, 0x0606, 0x0609, 0x0610, 0x0615, 0x0640, 0x0645, 0x0648, 0x0651, 0x0654, 0x0660, 0x0681,
    0x0684, 0x0690, 0x0800, 0x0802, 0x0805, 0x0808, 0x0811, 0x0814, 0x0816, 0x0819, 0x0820, 0x0825,
    0x082a, 0x0841, 0x0844, 0x0846, 0x0849, 0x0850, 0x0852, 0x0855, 0x0858, 0x0861, 0x0864, 0x0880,
    0x0885, 0x0894, 0x08aa, 0x0901, 0x0904, 0x0910, 0x0912, 0x0915, 0x0918, 0x0921, 0x0940, 0x0945,
    0x0948, 0x0951, 0x0954, 0x0960, 0x0981, 0x0990, 0x0a00, 0x0a11, 0x0a14, 0x0a22, 0x0a28, 0x0a2a,
    0x0a50, 0x0a99, 0x1001, 0x1004, 0x1006, 0x1009, 0x1010, 0x1012, 0x1015, 0x1018, 0x1021, 0x1024,
    0x1026, 0x1040, 0x1042, 0x1045, 0x1048, 0x1051, 0x1054, 0x1056, 0x1059, 0x1060, 0x1062, 0x1065,
    0x1068, 0x1081, 0x1084, 0x1086, 0x1090, 0x1095, 0x1098, 0x10a1, 0x10a4, 0x1100, 0x1102, 0x1105,
    0x1108, 0x110a, 0x1111, 0x1114, 0x1116, 0x1119, 0x1120, 0x1122, 0x1125, 0x1128, 0x1141, 0x1144,
    0x1146, 0x1149, 0x1150, 0x1152, 0x1155, 0x1158, 0x1161, 0x1164, 0x1180, 0x1182, 0x1185, 0x1188,
    0x1191, 0x1194, 0x1201, 0x1204, 0x1209, 0x1210, 0x1215, 0x1221, 0x1224, 0x1240, 0x1245, 0x1251,
    0x1254, 0x1281, 0x1284, 0x1290, 0x1400, 0x1402, 0x1405, 0x1408, 0x1411, 0x1414, 0x1416, 0x1419,
    0x1420, 0x1425, 0x1428, 0x1441, 0x1444, 0x1446, 0x1449, 0x1450, 0x1452, 0x1455, 0x1458, 0x1461,
    0x1464, 0x1480, 0x1482, 0x1485, 0x1488, 0x1491, 0x1494, 0x14a0, 0x1501, 0x1504, 0x1506, 0x1509,
    0x1510, 0x1512, 0x1515, 0x1518, 0x1521, 0x1524, 0x1540, 0x1542, 0x1545, 0x1548, 0x1551, 0x1554,
    0x1560, 0x1581, 0x1584, 0x1590, 0x1600, 0x1605, 0x1608, 0x1611, 0x1614, 0x1620, 0x1641, 0x1644,
    0x1650, 0x1680, 0x16aa, 0x1801, 0x1804, 0x1806, 0x1809, 0x1810, 0x1815, 0x1818, 0x1821, 0x1840,
    0x1842, 0x1845, 0x1848, 0x1851, 0x1854, 0x1860, 0x1881, 0x1884, 0x1900, 0x1902, 0x1905, 0x1908,
    0x1911, 0x1914, 0x1920, 0x1941, 0x1944, 0x1950, 0x1969, 0x19a2, 0x1a04, 0x1a10, 0x1a40, 0x1a56,
    0x2000, 0x2002, 0x2005, 0x2008, 0x2011, 0x2014, 0x2016, 0x2019, 0x2020, 0x2025, 0x202a, 0x2041,
    0x2044, 0x2050, 0x2052, 0x2055, 0x2064, 0x2080, 0x208a, 0x2094, 0x20aa, 0x2101, 0x2104, 0x2110,
    0x2112, 0x2115, 0x2121, 0x2140, 0x2142, 0x2145, 0x2151, 0x2154, 0x2160, 0x2181, 0x2184, 0x2190,
    0x2200, 0x220a, 0x2222, 0x2228, 0x222a, 0x2244, 0x2250, 0x2288, 0x228a, 0x22a8, 0x2401, 0x2404,
    0x2406, 0x2409, 0x2410, 0x2415, 0x2418, 0x2421, 0x2424, 0x2440, 0x2442, 0x2445, 0x2448, 0x2451,
    0x2454, 0x2460, 0x2481, 0x2484, 0x2490, 0x2500, 0x2505, 0x2508, 0x2511, 0x2514, 0x2520, 0x2541,
    0x2544, 0x2550, 0x2566, 0x2580, 0x2601, 0x2604, 0x2610, 0x2640, 0x2659, 0x2800, 0x2805, 0x2811,
    0x2814, 0x2841, 0x2844, 0x2850, 0x288a, 0x28aa, 0x2901, 0x2904, 0x2910, 0x2995, 0x2a0a, 0x2a22,
    0x2a64, 0x2a88, 0x2a8a, 0x4001, 0x4004, 0x4006, 0x4009, 0x4010, 0x4012, 0x4015, 0x4018, 0x401a,
    0x4021, 0x4024, 0x4026, 0x4040, 0x4042, 0x4045, 0x4048, 0x404a, 0x4051, 0x4054, 0x4056, 0x4059,
    0x4060, 0x4062, 0x4065, 0x4081, 0x4084, 0x4090, 0x4095, 0x4098, 0x40a1, 0x40a4, 0x4100, 0x4102,
    0x4105, 0x4108, 0x4111, 0x4114, 0x4116, 0x4119, 0x4120, 0x4122, 0x4125, 0x4141, 0x4144, 0x4146,
    0x4149, 0x4150, 0x4152, 0x4155, 0x4158, 0x4161, 0x4164, 0x4180, 0x4182, 0x4185, 0x4188, 0x4191,
    0x4194, 0x41a0, 0x4201, 0x4204, 0x4210, 0x4212, 0x4215, 0x4218, 0x4224, 0x4240, 0x4245, 0x4248,
    0x4251, 0x4254, 0x4260, 0x4281, 0x4284, 0x4400, 0x4402, 0x4405, 0x4408, 0x440a, 0x4411, 0x4414,
    0x4416, 0x4419, 0x4420, 0x4422, 0x4425, 0x4428, 0x4441, 0x4444, 0x4446, 0x4449, 0x4450, 0x4452,
    0x4455, 0x4458, 0x4461, 0x4464, 0x4480, 0x4482, 0x4485, 0x4488, 0x4491, 0x4494, 0x44a0, 0x4501,
    0x4504, 0x4506, 0x4509, 0x4510, 0x4512, 0x4515, 0x4518, 0x4521, 0x4524, 0x4540, 0x4542, 0x4545,
    0x4548, 0x4551, 0x4554, 0x4560, 0x456a, 0x4581, 0x4584, 0x4590, 0x4600, 0x4602, 0x4605, 0x4608,
    0x4611, 0x4614, 0x4620, 0x4641, 0x4644, 0x4650, 0x4680, 0x46a5, 0x4801, 0x4804, 0x4809, 0x4810,
    0x4812, 0x4815, 0x4818, 0x4821, 0x4824, 0x4840, 0x4842, 0x4845, 0x4848, 0x4851, 0x4854, 0x4860,
    0x4884, 0x4890, 0x4900, 0x4902, 0x4905, 0x4908, 0x4911, 0x4914, 0x4920, 0x4941, 0x4944, 0x4950,
    0x4980, 0x4996, 0x4a01, 0x4a04, 0x4a10, 0x4a40, 0x5000, 0x5002, 0x5005, 0x5008, 0x5011, 0x5014,
    0x5016, 0x5019, 0x5020, 0x5022, 0x5025, 0x5028, 0x5041, 0x5044, 0x5046, 0x5049, 0x5050, 0x5052,
    0x5055, 0x5058, 0x5061, 0x5064, 0x5080, 0x5082, 0x5085, 0x5088, 0x5091, 0x5094, 0x5101, 0x5104,
    0x5106, 0x5109, 0x5110, 0x5112, 0x5115, 0x5118, 0x5121, 0x5124, 0x5140, 0x5142, 0x5145, 0x5148,
    0x5151, 0x5154, 0x5160, 0x5181, 0x5184, 0x5190, 0x5200, 0x5205, 0x5208, 0x5211, 0x5214, 0x5220,
    0x5241, 0x5244, 0x5250, 0x5269, 0x5280, 0x5401, 0x5404, 0x5406, 0x5409, 0x5410, 0x5412, 0x5415,
    0x5418, 0x5421, 0x5424, 0x5440, 0x5442, 0x5445, 0x5448, 0x5451, 0x5454, 0x5460, 0x5481, 0x5484,
    0x5490, 0x5500, 0x5502, 0x5505, 0x5508, 0x5511, 0x5514, 0x5520, 0x5541, 0x5544, 0x5550, 0x5580,
    0x5601, 0x5604, 0x5610, 0x5626, 0x5640, 0x5800, 0x5802, 0x5805, 0x5808, 0x5811, 0x5814, 0x5820,
    0x5841, 0x5844, 0x5850, 0x585a, 0x5880, 0x5901, 0x5904, 0x5910, 0x5940, 0x5a00, 0x5a19, 0x5a85,
    0x5aa8, 0x6001, 0x6004, 0x6006, 0x6010, 0x6012, 0x6015, 0x6018, 0x6021, 0x6024, 0x6040, 0x6045,
    0x6048, 0x6051, 0x6054, 0x6060, 0x6084, 0x6090, 0x6100, 0x6102, 0x6105, 0x6108, 0x6111, 0x6114,
    0x6120, 0x6141, 0x6144, 0x6150, 0x6180, 0x6199, 0x6204, 0x6210, 0x6240, 0x6256, 0x62a1, 0x6400,
    0x6405, 0x6408, 0x6411, 0x6414, 0x6420, 0x6441, 0x6444, 0x6450, 0x6480, 0x6501, 0x6504, 0x6510,
    0x6540, 0x654a, 0x6568, 0x6592, 0x6600, 0x6694, 0x6801, 0x6804, 0x6810, 0x6865, 0x6898, 0x6900,
    0x692a, 0x6a42, 0x6aa1, 0x8000, 0x8002, 0x8005, 0x8008, 0x8011, 0x8014, 0x8019, 0x8020, 0x8025,
    0x8041, 0x8044, 0x8050, 0x8052, 0x8055, 0x8058, 0x8061, 0x8080, 0x8085, 0x8091, 0x8094, 0x8101,
    0x8104, 0x8109, 0x8110, 0x8112, 0x8115, 0x8118, 0x8121, 0x8124, 0x8140, 0x8142, 0x8145, 0x8148,
    0x8151, 0x8154, 0x8181, 0x8184, 0x8190, 0x81a9, 0x8200, 0x8205, 0x820a, 0x8211, 0x8214, 0x8241,
    0x8244, 0x8250, 0x8401, 0x8404, 0x8406, 0x8409, 0x8410, 0x8412, 0x8415, 0x8418, 0x8421, 0x8440,
    0x8442, 0x8445, 0x8448, 0x8451, 0x8454, 0x8460, 0x8481, 0x8484, 0x8490, 0x8500, 0x8502, 0x8505,
    0x8508, 0x8511, 0x8514, 0x8520, 0x8541, 0x8544, 0x8550, 0x8580, 0x858a, 0x8601, 0x8604, 0x8610,
    0x8629, 0x8640, 0x8800, 0x8805, 0x8811, 0x8814, 0x8841, 0x8844, 0x8850, 0x88a2, 0x8901, 0x8904,
    0x8940, 0x8965, 0x8a22, 0x8a58, 0x8a5a, 0x8a82, 0x8aa2, 0x9001, 0x9004, 0x9009, 0x9010, 0x9012,
    0x9015, 0x9018, 0x9024, 0x9040, 0x9042, 0x9045, 0x9048, 0x9051, 0x9054, 0x9060, 0x9081, 0x9084,
    0x9090, 0x9100, 0x9105, 0x9111, 0x9114, 0x9141, 0x9144, 0x9150, 0x915a, 0x9201, 0x9204, 0x9210,
    0x9240, 0x92a6, 0x9400, 0x9402, 0x9405, 0x9408, 0x9411, 0x9414, 0x9420, 0x9441, 0x9444, 0x9450,
    0x9480, 0x9496, 0x9501, 0x9504, 0x9510, 0x9540, 0x9598, 0x95a1, 0x9600, 0x9646, 0x9664, 0x9801,
    0x9804, 0x9810, 0x9826, 0x9840, 0x98a9, 0x9900, 0x9949, 0x9952, 0x9a90, 0xa000, 0xa005, 0xa00a,
    0xa014, 0xa022, 0xa02a, 0xa041, 0xa044, 0xa050, 0xa0a2, 0xa0aa, 0xa140, 0xa165, 0xa202, 0xa20a,
    0xa222, 0xa228, 0xa22a, 0xa282, 0xa288, 0xa28a, 0xa2a8, 0xa401, 0xa404, 0xa410, 0xa440, 0xa489,
    0xa4a4, 0xa500, 0xa519, 0xa651, 0xa80a, 0xa828, 0xa8a2, 0xa954, 0xa986, 0xaa08, 0xaa0a, 0xaa20,
    0xaa22, 0xaa28, 0xaa88, 0xaaaa,
];

fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn decode_iq2_signs(s7: u32) -> u32 {
    let m = s7 & 127;
    m | ((m.count_ones() & 1) << 7)
}

fn decode_iq2_mag(code2: u16) -> f64 {
    let c = (code2 & 3) as u32;
    f64::from(8 + 17 * c + (c >> 1))
}

const MXFP4_E2M1_F64: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn ggml_e8m0_to_f64(e: u8) -> f64 {
    if e == 255 {
        f64::INFINITY
    } else if e == 0 {
        2.0f64.powi(-127)
    } else {
        2.0f64.powi(i32::from(e) - 127)
    }
}

fn dequant_iq_row_f64(format: GgmlMoeFormat, row_bytes: &[u8], cols: usize) -> Vec<f64> {
    let blk_elems = format.block_elems();
    let nb = cols / blk_elems;
    let blk_b = format.block_bytes();
    let mut out = vec![0.0f64; cols];
    if format == GgmlMoeFormat::Mxfp4 {
        for b in 0..nb {
            let block = &row_bytes[b * blk_b..(b + 1) * blk_b];
            let scale = ggml_e8m0_to_f64(block[0]);
            let base = b * 32;
            for j in 0..16 {
                let byte = block[1 + j];
                out[base + j] = MXFP4_E2M1_F64[usize::from(byte & 0x0F)] * scale;
                out[base + j + 16] = MXFP4_E2M1_F64[usize::from(byte >> 4)] * scale;
            }
        }
        return out;
    }
    if format == GgmlMoeFormat::Iq4Nl {
        for b in 0..nb {
            let block = &row_bytes[b * blk_b..(b + 1) * blk_b];
            let d = f16_to_f64(read_u16_le(block, 0));
            let base = b * 32;
            for j in 0..16 {
                let byte = block[2 + j];
                out[base + j] = d * f64::from(KVALUES_IQ4_NL[usize::from(byte & 0x0f)]);
                out[base + j + 16] = d * f64::from(KVALUES_IQ4_NL[usize::from(byte >> 4)]);
            }
        }
        return out;
    }
    if format == GgmlMoeFormat::Q2_0 {
        for b in 0..nb {
            let block = &row_bytes[b * blk_b..(b + 1) * blk_b];
            let d = f16_to_f64(read_u16_le(block, 0));
            let base = b * 64;
            for j in 0..16 {
                let byte = block[2 + j];
                for s in 0..4 {
                    let q = i32::from((byte >> (2 * s)) & 3) - 1;
                    out[base + 4 * j + s] = d * f64::from(q);
                }
            }
        }
        return out;
    }
    if format == GgmlMoeFormat::Q1_0 {
        for b in 0..nb {
            let block = &row_bytes[b * blk_b..(b + 1) * blk_b];
            let d = f16_to_f64(read_u16_le(block, 0));
            let base = b * 128;
            for j in 0..16 {
                let byte = block[2 + j];
                for bit in 0..8 {
                    let sign = if ((byte >> bit) & 1) != 0 { 1.0 } else { -1.0 };
                    out[base + 8 * j + bit] = d * sign;
                }
            }
        }
        return out;
    }
    for sb in 0..nb {
        let block = &row_bytes[sb * blk_b..(sb + 1) * blk_b];
        let base = sb * 256;
        match format {
            GgmlMoeFormat::Iq1S => {
                let d = f16_to_f64(read_u16_le(block, 0));
                for ib32 in 0..8 {
                    let qh = u32::from(read_u16_le(block, 34 + 2 * ib32));
                    let dl = d * f64::from(2 * ((qh >> 12) & 7) + 1);
                    let delta = if (qh & 0x8000) != 0 { -0.125 } else { 0.125 };
                    for g in 0..4 {
                        let k_oct = ib32 * 4 + g;
                        let idx =
                            usize::from(block[2 + k_oct]) | ((((qh >> (3 * g)) & 7) as usize) << 8);
                        let packed = IQ1S_GRID_2BIT[idx];
                        for w in 0..8 {
                            let trit = f64::from(i32::from((packed >> (2 * w)) & 3) - 1);
                            out[base + k_oct * 8 + w] = dl * (trit + delta);
                        }
                    }
                }
            }
            GgmlMoeFormat::Iq1M => {
                let sc0 = read_u16_le(block, 48);
                let sc1 = read_u16_le(block, 50);
                let sc2 = read_u16_le(block, 52);
                let sc3 = read_u16_le(block, 54);
                let d_bits =
                    (sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000);
                let d = f16_to_f64(d_bits);
                let sc_words = [sc0, sc1, sc2, sc3];
                for il16 in 0..16 {
                    let sc_word = sc_words[il16 / 4];
                    let sub_sc = u32::from((sc_word >> (3 * (il16 & 3))) & 7);
                    let dl = d * f64::from(2 * sub_sc + 1);
                    let qh = usize::from(block[32 + il16]);
                    for oct_sub in 0..2 {
                        let qs = usize::from(block[2 * il16 + oct_sub]);
                        let idx = if oct_sub == 0 {
                            qs | ((qh << 8) & 0x0700)
                        } else {
                            qs | ((qh << 4) & 0x0700)
                        };
                        let sign_mask = if oct_sub == 0 { 0x08 } else { 0x80 };
                        let delta = if (qh & sign_mask) != 0 { -0.125 } else { 0.125 };
                        let packed = IQ1S_GRID_2BIT[idx];
                        let k_oct = il16 * 2 + oct_sub;
                        for w in 0..8 {
                            let trit = f64::from(i32::from((packed >> (2 * w)) & 3) - 1);
                            out[base + k_oct * 8 + w] = dl * (trit + delta);
                        }
                    }
                }
            }
            GgmlMoeFormat::Iq2Xxs => {
                let d = f16_to_f64(read_u16_le(block, 0));
                for ib32 in 0..8 {
                    let sub = &block[2 + 8 * ib32..10 + 8 * ib32];
                    let aux32_s = read_u32_le(sub, 4);
                    let dl = d * (0.5 + f64::from(aux32_s >> 28)) * 0.25;
                    for g in 0..4 {
                        let packed = IQ2XXS_GRID_2BIT[usize::from(sub[g])];
                        let signs = decode_iq2_signs((aux32_s >> (7 * g)) & 127);
                        let k_oct = ib32 * 4 + g;
                        for w in 0..8 {
                            let mag = decode_iq2_mag(packed >> (2 * w));
                            let sgn = if ((signs >> w) & 1) != 0 { -1.0 } else { 1.0 };
                            out[base + k_oct * 8 + w] = dl * mag * sgn;
                        }
                    }
                }
            }
            GgmlMoeFormat::Iq2Xs => {
                let d = f16_to_f64(read_u16_le(block, 0));
                for ib32 in 0..8 {
                    let sc_byte = block[66 + ib32];
                    for g in 0..4 {
                        let sc4 = f64::from((sc_byte >> (4 * (g >> 1))) & 0x0f);
                        let dl = d * (0.5 + sc4) * 0.25;
                        let q = usize::from(read_u16_le(block, 2 + 2 * (4 * ib32 + g)));
                        let packed = IQ2XS_GRID_2BIT[q & 511];
                        let signs = decode_iq2_signs((q >> 9) as u32);
                        let k_oct = 4 * ib32 + g;
                        for w in 0..8 {
                            let mag = decode_iq2_mag(packed >> (2 * w));
                            let sgn = if ((signs >> w) & 1) != 0 { -1.0 } else { 1.0 };
                            out[base + k_oct * 8 + w] = dl * mag * sgn;
                        }
                    }
                }
            }
            GgmlMoeFormat::Iq2S => {
                let d = f16_to_f64(read_u16_le(block, 0));
                for ib32 in 0..8 {
                    let sc_byte = block[74 + ib32];
                    let qh_byte = block[66 + ib32];
                    for g in 0..4 {
                        let sc4 = f64::from((sc_byte >> (4 * (g >> 1))) & 0x0f);
                        let dl = d * (0.5 + sc4) * 0.25;
                        let oct = 4 * ib32 + g;
                        let idx = usize::from(block[2 + oct])
                            | (usize::from((qh_byte >> (2 * g)) & 3) << 8);
                        let signs = u32::from(block[34 + oct]);
                        let packed = IQ2S_GRID_2BIT[idx];
                        for w in 0..8 {
                            let mag = decode_iq2_mag(packed >> (2 * w));
                            let sgn = if ((signs >> w) & 1) != 0 { -1.0 } else { 1.0 };
                            out[base + oct * 8 + w] = dl * mag * sgn;
                        }
                    }
                }
            }
            GgmlMoeFormat::Iq3Xxs => {
                let d = f16_to_f64(read_u16_le(block, 0));
                for ib32 in 0..8 {
                    let aux32 = read_u32_le(block, 66 + 4 * ib32);
                    let db = d * (0.5 + f64::from(aux32 >> 28)) * 0.5;
                    for g in 0..4 {
                        let signs = decode_iq2_signs((aux32 >> (7 * g)) & 127);
                        let grid0 = IQ3XXS_GRID[usize::from(block[2 + 8 * ib32 + 2 * g])];
                        let grid1 = IQ3XXS_GRID[usize::from(block[2 + 8 * ib32 + 2 * g + 1])];
                        let oct = 4 * ib32 + g;
                        for w in 0..4 {
                            let mag = f64::from((grid0 >> (8 * w)) & 0xff);
                            let sgn = if ((signs >> w) & 1) != 0 { -1.0 } else { 1.0 };
                            out[base + oct * 8 + w] = db * mag * sgn;
                        }
                        for w in 0..4 {
                            let mag = f64::from((grid1 >> (8 * w)) & 0xff);
                            let sgn = if ((signs >> (w + 4)) & 1) != 0 {
                                -1.0
                            } else {
                                1.0
                            };
                            out[base + oct * 8 + 4 + w] = db * mag * sgn;
                        }
                    }
                }
            }
            GgmlMoeFormat::Iq3S => {
                let d = f16_to_f64(read_u16_le(block, 0));
                for ib32 in 0..8 {
                    let sc4 = u32::from((block[106 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 0x0f);
                    let db = d * f64::from(1 + 2 * sc4);
                    let qh_byte = usize::from(block[66 + ib32]);
                    for g in 0..4 {
                        let oct = 4 * ib32 + g;
                        let signs = u32::from(block[74 + oct]);
                        let idx0 =
                            usize::from(block[2 + 2 * oct]) | (((qh_byte >> (2 * g)) & 1) << 8);
                        let idx1 = usize::from(block[2 + 2 * oct + 1])
                            | (((qh_byte >> (2 * g + 1)) & 1) << 8);
                        let g0 = IQ3_S_GRID[idx0];
                        let g1 = IQ3_S_GRID[idx1];
                        for w in 0..4 {
                            let mag = f64::from((g0 >> (4 * w)) & 0x0f);
                            let sgn = if ((signs >> w) & 1) != 0 { -1.0 } else { 1.0 };
                            out[base + oct * 8 + w] = db * mag * sgn;
                        }
                        for w in 0..4 {
                            let mag = f64::from((g1 >> (4 * w)) & 0x0f);
                            let sgn = if ((signs >> (w + 4)) & 1) != 0 {
                                -1.0
                            } else {
                                1.0
                            };
                            out[base + oct * 8 + 4 + w] = db * mag * sgn;
                        }
                    }
                }
            }
            GgmlMoeFormat::Iq4Xs => {
                let d = f16_to_f64(read_u16_le(block, 0));
                let scales_h = u32::from(read_u16_le(block, 2));
                for ib32 in 0..8 {
                    let ls = u32::from((block[4 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 0x0f)
                        | (((scales_h >> (2 * ib32)) & 3) << 4);
                    let dl = d * f64::from(ls as i32 - 32);
                    for j in 0..16 {
                        let byte = block[8 + 16 * ib32 + j];
                        out[base + 32 * ib32 + j] =
                            dl * f64::from(KVALUES_IQ4_NL[usize::from(byte & 0x0f)]);
                        out[base + 32 * ib32 + 16 + j] =
                            dl * f64::from(KVALUES_IQ4_NL[usize::from(byte >> 4)]);
                    }
                }
            }
            GgmlMoeFormat::Iq4Nl
            | GgmlMoeFormat::Q2_0
            | GgmlMoeFormat::Q1_0
            | GgmlMoeFormat::Mxfp4 => {
                unreachable!("handled above")
            }
        }
    }
    out
}

fn fill_iq_weights_periodic(
    format: GgmlMoeFormat,
    num_experts: usize,
    rows: usize,
    cols: usize,
    row_period: usize,
    seed: u64,
    scale_mag: f32,
) -> Vec<u8> {
    let unique_rows = rows.min(row_period);
    let mut rng = SplitMix64::new(seed);
    let blk_b = format.block_bytes();
    let blk_elems = format.block_elems();
    let nb = cols / blk_elems;
    let row_b = nb * blk_b;
    let mut base = vec![0u8; num_experts * unique_rows * row_b];
    for e in 0..num_experts {
        for r in 0..unique_rows {
            for sb in 0..nb {
                let off = (e * unique_rows + r) * row_b + sb * blk_b;
                let dst = &mut base[off..off + blk_b];
                for chunk in dst.chunks_mut(8) {
                    let v = rng.next_u64().to_le_bytes();
                    chunk.copy_from_slice(&v[..chunk.len()]);
                }
                if format == GgmlMoeFormat::Mxfp4 {
                    let base_e = (scale_mag.max(1e-4).log2().round() as i32 + 127).clamp(116, 134);
                    let jitter = ((rng.next_u32() % 5) as i32) - 2;
                    dst[0] = (base_e + jitter).clamp(115, 138) as u8;
                    continue;
                }
                let raw = ((rng.next_u32() % 200) as i32 - 100) as f32;
                let d_bits = f32_to_f16_rne(raw * 0.01 * scale_mag);
                match format {
                    GgmlMoeFormat::Iq1M => {
                        for i in 0..4 {
                            let sc_off = 48 + 2 * i;
                            let low12 = read_u16_le(dst, sc_off) & 0x0fff;
                            let nib = (d_bits >> (4 * i)) & 0x000f;
                            let word = low12 | (nib << 12);
                            dst[sc_off..sc_off + 2].copy_from_slice(&word.to_le_bytes());
                        }
                    }
                    _ => {
                        dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
                    }
                }
            }
        }
    }
    if unique_rows == rows {
        return base;
    }
    let mut buf = vec![0u8; num_experts * rows * row_b];
    for e in 0..num_experts {
        let src_exp = &base[e * unique_rows * row_b..(e + 1) * unique_rows * row_b];
        let dst_exp = &mut buf[e * rows * row_b..(e + 1) * rows * row_b];
        for r in 0..rows {
            let sr = r % unique_rows;
            dst_exp[r * row_b..(r + 1) * row_b]
                .copy_from_slice(&src_exp[sr * row_b..(sr + 1) * row_b]);
        }
    }
    buf
}

fn pack_poisoned_iq_buffer(
    device: &Device,
    raw: &[u8],
    num_experts: usize,
    rows: usize,
    row_stride: usize,
    base_offset: usize,
    expert_stride: usize,
) -> Result<(Buffer, u64), String> {
    let dense_exp = rows * row_stride;
    let total_bytes = base_offset + (num_experts - 1) * expert_stride + dense_exp;
    let mut host = vec![0xA5u8; total_bytes];
    for e in 0..num_experts {
        let src_start = e * dense_exp;
        let dst_start = base_offset + e * expert_stride;
        host[dst_start..dst_start + dense_exp]
            .copy_from_slice(&raw[src_start..src_start + dense_exp]);
    }
    let buf = device
        .buffer_from_bytes(&host)
        .map_err(|e| gpu_err("iq weight buf", e))?;
    Ok((buf, base_offset as u64))
}

fn eval_moe_activation_f64(gate: f64, up: f64, act: MoeActivationKind) -> f64 {
    let silu = |v: f64| v / (1.0 + (-v).exp());
    match act {
        MoeActivationKind::SwiGlu => silu(gate) * up,
        MoeActivationKind::Situ {
            gate_softcap,
            up_softcap,
        } => {
            let gs = f64::from(gate_softcap);
            let us = f64::from(up_softcap);
            let g = gs * (gate / gs).tanh() * (1.0 / (1.0 + (-gate).exp()));
            let u = us * (up / us).tanh();
            g * u
        }
        MoeActivationKind::ClampedSwiGlu { limit } => {
            let lim = f64::from(limit);
            silu(gate).min(lim) * up.clamp(-lim, lim)
        }
        MoeActivationKind::PreClampedSwiGlu { limit } => {
            let lim = f64::from(limit);
            silu(gate.min(lim)) * up.clamp(-lim, lim)
        }
        MoeActivationKind::ClampedSquaredRelu { tanh_clamp_scale } => {
            let s = f64::from(tanh_clamp_scale);
            if gate <= 0.0 {
                0.0
            } else {
                let v = s * (gate / s).tanh();
                v * v
            }
        }
        MoeActivationKind::Silu => silu(gate),
    }
}

fn cpu_route_reference(
    logits: &[f32],
    bias: Option<&[f32]>,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    config: MoeRouterConfig,
) -> (Vec<u32>, Vec<f32>) {
    let mut ids_out = vec![0u32; num_tokens * top_k];
    let mut w_out = vec![0.0f32; num_tokens * top_k];

    for tok in 0..num_tokens {
        let row = &logits[tok * num_experts..(tok + 1) * num_experts];
        let mut probs = vec![0.0f32; num_experts];
        match config.routing {
            MoeRoutingFunc::Sigmoid => {
                for e in 0..num_experts {
                    let x = row[e];
                    probs[e] = if x >= 0.0 {
                        1.0 / (1.0 + (-x).exp())
                    } else {
                        let ex = x.exp();
                        ex / (1.0 + ex)
                    };
                }
            }
            MoeRoutingFunc::Softmax => {
                let max_z = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = row.iter().map(|&x| (x - max_z).exp()).collect();
                let inv_sum = 1.0f32 / exps.iter().sum::<f32>();
                for e in 0..num_experts {
                    probs[e] = exps[e] * inv_sum;
                }
            }
            MoeRoutingFunc::SqrtSoftplus => {
                for e in 0..num_experts {
                    let x = row[e];
                    let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                    probs[e] = sp.sqrt();
                }
            }
        }

        let mut sel: Vec<f32> = (0..num_experts)
            .map(|e| bias.map_or(probs[e], |b| probs[e] + b[e]))
            .collect();

        if let Some(noaux) = config.noaux_tc {
            let group_size = num_experts / noaux.group_count;
            let mut group_scores = vec![0.0f32; noaux.group_count];
            for (g, gs) in group_scores.iter_mut().enumerate() {
                let lo = g * group_size;
                let hi = lo + group_size;
                let mut m1 = f32::NEG_INFINITY;
                let mut m2 = f32::NEG_INFINITY;
                for &v in &sel[lo..hi] {
                    if v > m1 {
                        m2 = m1;
                        m1 = v;
                    } else if v > m2 {
                        m2 = v;
                    }
                }
                *gs = m1 + if group_size > 1 { m2 } else { 0.0 };
            }
            let mut kept = vec![false; noaux.group_count];
            for _ in 0..noaux.group_used_count {
                let mut best_g = usize::MAX;
                let mut best_s = f32::NEG_INFINITY;
                for g in 0..noaux.group_count {
                    if !kept[g]
                        && (group_scores[g] > best_s || (group_scores[g] == best_s && g < best_g))
                    {
                        best_s = group_scores[g];
                        best_g = g;
                    }
                }
                kept[best_g] = true;
            }
            for e in 0..num_experts {
                if !kept[e / group_size] {
                    sel[e] = f32::NEG_INFINITY;
                }
            }
        }

        let mut chosen_probs = Vec::with_capacity(top_k);
        let mut chosen_ids = Vec::with_capacity(top_k);
        for _ in 0..top_k {
            let mut best_e = usize::MAX;
            let mut best_v = f32::NEG_INFINITY;
            for (e, &v) in sel.iter().enumerate() {
                if v > best_v || (v == best_v && e < best_e) {
                    best_v = v;
                    best_e = e;
                }
            }
            sel[best_e] = f32::NEG_INFINITY;
            chosen_ids.push(best_e as u32);
            chosen_probs.push(probs[best_e]);
        }

        let wsum: f32 = chosen_probs.iter().sum();
        let denom = match config.routing {
            MoeRoutingFunc::SqrtSoftplus => wsum + 1.0e-20f32,
            _ => wsum.max(1.0e-20f32),
        };
        let scale = if config.norm_topk_prob {
            config.route_scale / denom
        } else {
            config.route_scale
        };
        for j in 0..top_k {
            ids_out[tok * top_k + j] = chosen_ids[j];
            w_out[tok * top_k + j] = chosen_probs[j] * scale;
        }
    }

    (ids_out, w_out)
}

#[allow(clippy::too_many_arguments)]
fn eval_iq_moe_reference(
    gate_raw: &[u8],
    up_raw: &[u8],
    down_raw: &[u8],
    gate_fmt: GgmlMoeFormat,
    down_fmt: GgmlMoeFormat,
    x: &[f32],
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    w13_row_period: usize,
    w2_row_period: usize,
    activation: MoeActivationKind,
    emulate_f16: bool,
) -> Vec<f32> {
    let q16 = |v: f64| -> f64 {
        if emulate_f16 {
            f16_to_f64(f32_to_f16_rne((v as f32).clamp(-65504.0, 65504.0)))
        } else {
            v
        }
    };
    let gate_row_b = gate_fmt.row_stride_bytes(hidden_size).expect("gate stride");
    let down_row_b = down_fmt
        .row_stride_bytes(intermediate_size)
        .expect("down stride");
    let w13_u = intermediate_size.min(w13_row_period);
    let w2_u = hidden_size.min(w2_row_period);

    let mut touched = vec![false; num_experts];
    for &id in &topk_ids[..num_tokens * top_k] {
        touched[id as usize] = true;
    }

    let mut gate_mats: Vec<Option<Vec<f64>>> = vec![None; num_experts];
    let mut up_mats: Vec<Option<Vec<f64>>> = vec![None; num_experts];
    let mut down_mats: Vec<Option<Vec<f64>>> = vec![None; num_experts];
    for e in 0..num_experts {
        if !touched[e] {
            continue;
        }
        let mut gm = vec![0.0f64; w13_u * hidden_size];
        let mut um = vec![0.0f64; w13_u * hidden_size];
        for r in 0..w13_u {
            let off = (e * intermediate_size + r) * gate_row_b;
            let gr = dequant_iq_row_f64(gate_fmt, &gate_raw[off..off + gate_row_b], hidden_size);
            let ur = dequant_iq_row_f64(gate_fmt, &up_raw[off..off + gate_row_b], hidden_size);
            for (d, (&gv, &uv)) in gr.iter().zip(ur.iter()).enumerate() {
                gm[r * hidden_size + d] = q16(gv);
                um[r * hidden_size + d] = q16(uv);
            }
        }
        let mut dm = vec![0.0f64; w2_u * intermediate_size];
        for r in 0..w2_u {
            let off = (e * hidden_size + r) * down_row_b;
            let dr = dequant_iq_row_f64(
                down_fmt,
                &down_raw[off..off + down_row_b],
                intermediate_size,
            );
            for (d, &dv) in dr.iter().enumerate() {
                dm[r * intermediate_size + d] = q16(dv);
            }
        }
        gate_mats[e] = Some(gm);
        up_mats[e] = Some(um);
        down_mats[e] = Some(dm);
    }

    let mut out = vec![0.0f32; num_tokens * hidden_size];
    let mut x_row = vec![0.0f64; hidden_size];
    let mut inter = vec![0.0f64; intermediate_size];
    for tok in 0..num_tokens {
        for (k, &xv) in x[tok * hidden_size..(tok + 1) * hidden_size]
            .iter()
            .enumerate()
        {
            x_row[k] = q16(f64::from(xv));
        }
        let mut acc_out = vec![0.0f64; hidden_size];
        for slot in 0..top_k {
            let eid = topk_ids[tok * top_k + slot] as usize;
            let wt = f64::from(topk_weights[tok * top_k + slot]);
            let gm = gate_mats[eid].as_ref().expect("touched gate");
            let um = up_mats[eid].as_ref().expect("touched up");
            let dm = down_mats[eid].as_ref().expect("touched down");
            assert_eq!(
                intermediate_size % w13_u,
                0,
                "periodic reference requires intermediate_size ({intermediate_size}) % w13_u ({w13_u}) == 0"
            );
            assert_eq!(
                hidden_size % w2_u,
                0,
                "periodic reference requires hidden_size ({hidden_size}) % w2_u ({w2_u}) == 0"
            );
            for col in 0..w13_u {
                let gs = dot_slice_f64(&gm[col * hidden_size..(col + 1) * hidden_size], &x_row);
                let us = dot_slice_f64(&um[col * hidden_size..(col + 1) * hidden_size], &x_row);
                inter[col] = q16(eval_moe_activation_f64(gs, us, activation));
            }
            for col in w13_u..intermediate_size {
                inter[col] = inter[col % w13_u];
            }
            for col in 0..w2_u {
                let ds = dot_slice_f64(
                    &dm[col * intermediate_size..(col + 1) * intermediate_size],
                    &inter,
                );
                acc_out[col] += ds * wt;
            }
            for col in w2_u..hidden_size {
                acc_out[col] = acc_out[col % w2_u];
            }
        }
        for (c, &v) in acc_out.iter().enumerate() {
            out[tok * hidden_size + c] = v as f32;
        }
    }
    out
}

pub(super) fn verify_ggml_moe_iq_and_router(
    inject_perturbation: bool,
) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.5e-2;
    const TOL_REL: f32 = 1.5e-2;

    let mut kernels = required_ggml_moe_kernels();
    for &k in metal::metallib::MOE_SPLIT_GROUPED_KERNELS {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    for k in required_loop_ops_kernels() {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    let device = open_device(&kernels)?;
    if !device.supports_ggml_moe() {
        return Err("supports_ggml_moe() returned false".to_owned());
    }

    // 1. Assert PSO occupancy (>= 256) and static TG SRAM bounds across all 66 MoE PSOs
    //    (44 Metal 3.1 GEMV + grouped HMMA `<= 5,760 B`, plus 22 Apple10 Metal 4 `<= 4,096 B`).
    for fmt in GgmlMoeFormat::ALL {
        for &kernel in &[
            fmt.gemv_gate_up_kernel(),
            fmt.gemv_down_kernel(),
            fmt.grouped_gate_up_kernel(),
            fmt.grouped_down_kernel(),
        ] {
            let max_tg = device
                .max_threads_per_threadgroup(kernel)
                .ok_or_else(|| format!("missing Metal 3.1 MoE PSO {kernel}"))?;
            if max_tg < 256 {
                return Err(format!(
                    "{kernel} maxTotalThreadsPerThreadgroup={max_tg} < 256"
                ));
            }
            let sram_bytes = device
                .kernel_static_threadgroup_memory_length(kernel)
                .ok_or_else(|| format!("missing static TG SRAM for {kernel}"))?;
            let max_sram =
                if kernel == fmt.gemv_gate_up_kernel() || kernel == fmt.gemv_down_kernel() {
                    4_096
                } else {
                    5_760
                };
            if sram_bytes > max_sram {
                return Err(format!(
                    "{kernel} static_threadgroup_memory_length={sram_bytes} B exceeds {max_sram} B ceiling"
                ));
            }
        }
    }
    if device.supports_ggml_moe_tensor() {
        for fmt in GgmlMoeFormat::ALL {
            for &kernel in &[
                fmt.grouped_gate_up_tensor_kernel(),
                fmt.grouped_down_tensor_kernel(),
            ] {
                let max_tg = device
                    .max_threads_per_threadgroup(kernel)
                    .ok_or_else(|| format!("missing Apple10 GGML MoE tensor PSO {kernel}"))?;
                if max_tg < 256 {
                    return Err(format!(
                        "{kernel} maxTotalThreadsPerThreadgroup={max_tg} < 256"
                    ));
                }
                let sram_bytes = device
                    .kernel_static_threadgroup_memory_length(kernel)
                    .ok_or_else(|| format!("missing static TG SRAM for {kernel}"))?;
                if sram_bytes > 4_096 {
                    return Err(format!(
                        "{kernel} static_threadgroup_memory_length={sram_bytes} B exceeds 4096 B ceiling"
                    ));
                }
            }
        }
    }

    let mut tracker = ParityTracker::new(inject_perturbation);

    // 2. `PreClampedSwiGlu(10.0)` bounds vs `ClampedSwiGlu(10.0)` divergence.
    {
        let gates = [12.0f32, 15.0, -2.5, -80.0, 10.0, 0.5];
        let ups = [2.0f32, -12.0, 3.0, 5.0, 11.0, -0.5];
        let gate_buf = device
            .buffer_from_bytes(&f32_bytes(&gates))
            .map_err(|e| gpu_err("pre_clamped gate", e))?;
        let up_buf = device
            .buffer_from_bytes(&f32_bytes(&ups))
            .map_err(|e| gpu_err("pre_clamped up", e))?;
        let out_buf = device
            .buffer(gates.len() * 4)
            .map_err(|e| gpu_err("pre_clamped out", e))?;

        let enc = device.encode().map_err(|e| gpu_err("pre_clamped enc", e))?;
        encode_pre_clamped_swiglu(&enc, &gate_buf, &up_buf, &out_buf, gates.len(), 10.0)
            .map_err(|e| gpu_err("encode_pre_clamped_swiglu", e))?;
        enc.finish().map_err(|e| gpu_err("pre_clamped finish", e))?;
        let mut got = read_f32_vec(&out_buf, gates.len())?;
        let want: Vec<f32> = gates
            .iter()
            .zip(ups.iter())
            .map(|(&g, &u)| {
                eval_moe_activation_f64(
                    f64::from(g),
                    f64::from(u),
                    MoeActivationKind::PreClampedSwiGlu { limit: 10.0 },
                ) as f32
            })
            .collect();
        tracker.record("pre_clamped_swiglu_f32", &want, &mut got, 1.0e-5, 1.0e-5)?;
        let clamped_0 =
            eval_moe_activation_f64(12.0, 2.0, MoeActivationKind::ClampedSwiGlu { limit: 10.0 });
        if (f64::from(got[0]) - clamped_0).abs() <= 5.0e-4 {
            return Err(format!(
                "PreClampedSwiGlu(10.0) at (12,2) failed to diverge from ClampedSwiGlu(10.0): got={}",
                got[0]
            ));
        }

        // Fused `act_kind == 3` vs `act_kind == 2` inside `nn_moe_grouped.metal`.
        let hidden = 64usize;
        let inter = 4usize;
        let mut x_host = vec![0.0f32; hidden];
        x_host[0] = 1.0;
        let mut gate_f32 = vec![0.0f32; 2 * inter * hidden];
        let mut up_f32 = vec![0.0f32; 2 * inter * hidden];
        let mut down_f32 = vec![0.0f32; 2 * hidden * inter];
        gate_f32[0] = 12.0;
        up_f32[0] = 2.0;
        down_f32[0] = 1.0;

        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_host))
            .map_err(|e| gpu_err("act3 x", e))?;
        let gw_buf = device
            .buffer_from_bytes(&f32_bytes(&gate_f32))
            .map_err(|e| gpu_err("act3 gw", e))?;
        let uw_buf = device
            .buffer_from_bytes(&f32_bytes(&up_f32))
            .map_err(|e| gpu_err("act3 uw", e))?;
        let dw_buf = device
            .buffer_from_bytes(&f32_bytes(&down_f32))
            .map_err(|e| gpu_err("act3 dw", e))?;
        let mut ws = MoeGroupedWorkspace::allocate(&device, 1, 2, 1, hidden, inter)
            .map_err(|e| gpu_err("act3 ws", e))?;
        ws.topk_ids
            .write_u32(&[0])
            .map_err(|e| gpu_err("act3 ids", e))?;
        ws.topk_weights
            .write_f32(&[1.0])
            .map_err(|e| gpu_err("act3 wts", e))?;
        let out_pre = device
            .buffer(hidden * 4)
            .map_err(|e| gpu_err("act3 out_pre", e))?;
        let out_clamped = device
            .buffer(hidden * 4)
            .map_err(|e| gpu_err("act3 out_clamped", e))?;

        let enc_pre = device.encode().map_err(|e| gpu_err("act3 enc_pre", e))?;
        encode_moe_indirect_gemv_w13_with_epilogue(
            &enc_pre,
            &x_buf,
            MoeW13Weights::SplitF32 {
                gate: &gw_buf,
                up: &uw_buf,
            },
            MoeExpertWeights::F32 { weight: &dw_buf },
            &ws,
            1,
            2,
            1,
            hidden,
            inter,
            MoeActivationKind::PreClampedSwiGlu { limit: 10.0 },
            MoeCombineEpilogue::PlainOut(&out_pre),
        )
        .map_err(|e| gpu_err("act3 pre", e))?;
        enc_pre.finish().map_err(|e| gpu_err("act3 fin_pre", e))?;

        let enc_clamp = device.encode().map_err(|e| gpu_err("act3 enc_c", e))?;
        encode_moe_indirect_gemv_w13_with_epilogue(
            &enc_clamp,
            &x_buf,
            MoeW13Weights::SplitF32 {
                gate: &gw_buf,
                up: &uw_buf,
            },
            MoeExpertWeights::F32 { weight: &dw_buf },
            &ws,
            1,
            2,
            1,
            hidden,
            inter,
            MoeActivationKind::ClampedSwiGlu { limit: 10.0 },
            MoeCombineEpilogue::PlainOut(&out_clamped),
        )
        .map_err(|e| gpu_err("act3 clamp", e))?;
        enc_clamp.finish().map_err(|e| gpu_err("act3 fin_c", e))?;

        let got_pre = read_f32_vec(&out_pre, hidden)?[0];
        let got_clamp = read_f32_vec(&out_clamped, hidden)?[0];
        if (got_pre - got_clamp).abs() <= 5.0e-4 {
            return Err(format!(
                "MoE act_kind==3 ({got_pre}) did not diverge from act_kind==2 ({got_clamp})"
            ));
        }
    }

    // 3. `SqrtSoftplus` + `noaux_tc` (`1e-20f`) 384E router parity across standalone,
    //    indirect GEMV, and 4B-small planners + `Sigmoid`/`Softmax` regression check.
    {
        let num_experts = 384usize;
        let group_count = 8usize;
        let group_used_count = 4usize;
        let top_k = 6usize;
        let num_tokens = 8usize;
        let route_scale = 2.5f32;
        let hidden = 256usize;
        let inter = 256usize;

        let mut rng = SplitMix64::new(0x1234_5678_9abc_def0);
        let mut logits = vec![0.0f32; num_tokens * num_experts];
        for tok in 0..num_tokens {
            for e in 0..num_experts {
                logits[tok * num_experts + e] = match tok {
                    5 => -100.0,
                    6 => -15.5 + ((e % 17) as f32) * 0.05,
                    7 => 0.5,
                    _ => ((rng.next_u32() % 2000) as i32 - 1000) as f32 * 0.025,
                };
            }
        }
        let mut bias = vec![0.0f32; num_experts];
        for (e, b) in bias.iter_mut().enumerate() {
            *b = if e / 48 == 5 && (e % 48) < 2 {
                5.0
            } else {
                ((rng.next_u32() % 400) as i32 - 200) as f32 * 0.002
            };
        }

        let logits_buf = device
            .buffer_from_bytes(&f32_bytes(&logits))
            .map_err(|e| gpu_err("router logits", e))?;
        let bias_buf = device
            .buffer_from_bytes(&f32_bytes(&bias))
            .map_err(|e| gpu_err("router bias", e))?;
        let standalone_ids = device
            .buffer(num_tokens * top_k * 4)
            .map_err(|e| gpu_err("router ids", e))?;
        let standalone_w = device
            .buffer(num_tokens * top_k * 4)
            .map_err(|e| gpu_err("router w", e))?;
        let ws = MoeGroupedWorkspace::allocate(&device, 32, num_experts, top_k, hidden, inter)
            .map_err(|e| gpu_err("router ws", e))?;
        let scratch = MoeTensorPrefillScratch::allocate(&device, 32, num_experts, top_k)
            .map_err(|e| gpu_err("router scratch", e))?;
        let dummy_x = device
            .buffer(num_tokens * hidden * 4)
            .map_err(|e| gpu_err("dummy x", e))?;
        let dummy_gate = device
            .buffer(
                num_experts
                    * inter
                    * GgmlMoeFormat::Iq1S
                        .row_stride_bytes(hidden)
                        .map_err(|e| gpu_err("stride", e))?,
            )
            .map_err(|e| gpu_err("dummy gate", e))?;
        let dummy_down = device
            .buffer(
                num_experts
                    * hidden
                    * GgmlMoeFormat::Iq1S
                        .row_stride_bytes(inter)
                        .map_err(|e| gpu_err("stride", e))?,
            )
            .map_err(|e| gpu_err("dummy down", e))?;
        let dummy_out = device
            .buffer(num_tokens * hidden * 4)
            .map_err(|e| gpu_err("dummy out", e))?;

        for use_bias in [true, false] {
            let b_opt = use_bias.then_some(&bias_buf);
            let cfg = MoeRouterConfig::new(MoeRoutingFunc::SqrtSoftplus, route_scale, true)
                .with_noaux_tc(group_count, group_used_count);

            let enc1 = device.encode().map_err(|e| gpu_err("r1 enc", e))?;
            encode_moe_route_topk_configured(
                &enc1,
                &logits_buf,
                b_opt,
                &standalone_ids,
                &standalone_w,
                num_tokens,
                num_experts,
                top_k,
                cfg,
            )
            .map_err(|e| gpu_err("r1", e))?;
            enc1.finish().map_err(|e| gpu_err("r1 fin", e))?;
            let ids_1 = read_u32_vec(&standalone_ids, num_tokens * top_k)?;
            let mut w_1 = read_f32_vec(&standalone_w, num_tokens * top_k)?;

            let ws_gemv =
                MoeGroupedWorkspace::allocate(&device, 32, num_experts, top_k, hidden, inter)
                    .map_err(|e| gpu_err("r2 ws", e))?;
            let g_slice = GgmlMoeWeightSlice::new(&dummy_gate, GgmlMoeFormat::Iq1S, inter, hidden)
                .map_err(|e| gpu_err("r2 g", e))?;
            let d_slice = GgmlMoeWeightSlice::new(&dummy_down, GgmlMoeFormat::Iq1S, hidden, inter)
                .map_err(|e| gpu_err("r2 d", e))?;
            let enc2 = device.encode().map_err(|e| gpu_err("r2 enc", e))?;
            encode_ggml_moe_indirect_gemv(
                &enc2,
                Some(GgmlMoeRouterLaunch {
                    logits: &logits_buf,
                    bias: b_opt,
                    config: cfg,
                }),
                &dummy_x,
                g_slice,
                g_slice,
                d_slice,
                &ws_gemv,
                num_tokens,
                num_experts,
                top_k,
                hidden,
                inter,
                MoeActivationKind::PreClampedSwiGlu { limit: 10.0 },
                MoeCombineEpilogue::PlainOut(&dummy_out),
            )
            .map_err(|e| gpu_err("r2", e))?;
            enc2.finish().map_err(|e| gpu_err("r2 fin", e))?;
            let ids_2 = read_u32_vec(&ws_gemv.topk_ids, num_tokens * top_k)?;
            let w_2 = read_f32_vec(&ws_gemv.topk_weights, num_tokens * top_k)?;

            let enc3 = device.encode().map_err(|e| gpu_err("r3 enc", e))?;
            encode_ggml_moe_route_and_plan_4b_small(
                &enc3,
                GgmlMoeRouterLaunch {
                    logits: &logits_buf,
                    bias: b_opt,
                    config: cfg,
                },
                &ws,
                &scratch,
                num_tokens,
                num_experts,
                top_k,
                hidden,
                inter,
            )
            .map_err(|e| gpu_err("r3", e))?;
            enc3.finish().map_err(|e| gpu_err("r3 fin", e))?;
            let ids_3 = read_u32_vec(&ws.topk_ids, num_tokens * top_k)?;
            let w_3 = read_f32_vec(&ws.topk_weights, num_tokens * top_k)?;

            if ids_1 != ids_2 || ids_1 != ids_3 {
                return Err(format!(
                    "router 384E ID mismatch across kernels (bias={use_bias})"
                ));
            }
            for i in 0..w_1.len() {
                if w_1[i].to_bits() != w_2[i].to_bits() || w_1[i].to_bits() != w_3[i].to_bits() {
                    return Err(format!(
                        "router 384E ULP drift at [{i}] (bias={use_bias}): {} / {} / {}",
                        w_1[i], w_2[i], w_3[i]
                    ));
                }
            }

            let (ref_ids, ref_w) = cpu_route_reference(
                &logits,
                use_bias.then_some(&bias[..]),
                num_tokens,
                num_experts,
                top_k,
                cfg,
            );
            if ids_1 != ref_ids {
                return Err(format!("router 384E CPU ID mismatch (bias={use_bias})"));
            }
            tracker.record(
                &format!("sqrtsoftplus_noaux_tc_router(bias={use_bias})"),
                &ref_w,
                &mut w_1,
                1.0e-5,
                1.0e-5,
            )?;

            // Row 5 (-100) -> 0.0; Row 6 (-15.5) -> normalized to route_scale with +1e-20f.
            if !w_2[5 * top_k..6 * top_k].iter().all(|&v| v == 0.0) {
                return Err("zero-underflow router row produced non-zero weights".to_owned());
            }
            let row6_sum: f32 = w_2[6 * top_k..7 * top_k].iter().sum();
            if (row6_sum - route_scale).abs() > 1.0e-5 {
                return Err(format!(
                    "1e-20f norm row sum mismatch: expected {route_scale}, got {row6_sum}"
                ));
            }
        }

        // Regression check for Sigmoid and Softmax.
        for scoring in [MoeScoringKind::Sigmoid, MoeScoringKind::Softmax] {
            let cfg = MoeRouterConfig::new(scoring.into(), 1.5, true);
            let enc = device.encode().map_err(|e| gpu_err("reg enc", e))?;
            encode_moe_route_topk(
                &enc,
                &logits_buf,
                Some(&bias_buf),
                &standalone_ids,
                &standalone_w,
                num_tokens,
                num_experts,
                top_k,
                scoring,
                1.5,
                true,
            )
            .map_err(|e| gpu_err("reg route", e))?;
            enc.finish().map_err(|e| gpu_err("reg fin", e))?;
            let got_ids = read_u32_vec(&standalone_ids, num_tokens * top_k)?;
            let mut got_w = read_f32_vec(&standalone_w, num_tokens * top_k)?;
            let (ref_ids, ref_w) =
                cpu_route_reference(&logits, Some(&bias), num_tokens, num_experts, top_k, cfg);
            if got_ids != ref_ids {
                return Err(format!("router {scoring:?} regression ID mismatch"));
            }
            tracker.record(
                &format!("router_reg({scoring:?})"),
                &ref_w,
                &mut got_w,
                1.0e-5,
                1.0e-5,
            )?;
        }
    }

    // 4. All 5 IQ formats (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`) across GEMV (`_r16`)
    //    and grouped HMMA (`bk32_constlut_m64`) with `% 4 == 2` `K = 2304` row strides,
    //    non-zero `% 4 == 2` `base_byte_offset`, and `> 4 GiB` / high-32-bit offset validation.
    {
        let num_experts = 4usize;
        let top_k = 2usize;
        let hidden_size = 256usize;
        let intermediate_size = 2304usize;
        let max_tokens = 32usize;
        let activation = MoeActivationKind::PreClampedSwiGlu { limit: 10.0 };

        let x_host = prng_f32(max_tokens * hidden_size, 0xDEAD_BEEF, 0.45);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_host))
            .map_err(|e| gpu_err("iq x", e))?;

        let mut topk_ids = vec![0u32; max_tokens * top_k];
        let mut topk_weights = vec![0.0f32; max_tokens * top_k];
        for tok in 0..max_tokens {
            topk_ids[tok * top_k] = (tok % num_experts) as u32;
            topk_ids[tok * top_k + 1] = ((tok + 2) % num_experts) as u32;
            topk_weights[tok * top_k] = 0.65;
            topk_weights[tok * top_k + 1] = 0.35;
        }

        let mut ws = MoeGroupedWorkspace::allocate(
            &device,
            max_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
        )
        .map_err(|e| gpu_err("iq ws", e))?;

        for (fmt_idx, &fmt) in ALL_IQ_FORMATS.iter().enumerate() {
            let gate_row_b = fmt
                .row_stride_bytes(hidden_size)
                .map_err(|e| gpu_err("gate stride", e))?;
            let down_row_b = fmt
                .row_stride_bytes(intermediate_size)
                .map_err(|e| gpu_err("down stride", e))?;
            match fmt {
                GgmlMoeFormat::Iq1M => {
                    if down_row_b % 4 != 0 {
                        return Err(format!(
                            "expected IQ1_M down_row_b % 4 == 0, got {down_row_b}"
                        ));
                    }
                }
                _ => {
                    if down_row_b % 4 != 2 {
                        return Err(format!(
                            "expected {fmt:?} K=2304 down_row_b % 4 == 2, got {down_row_b}"
                        ));
                    }
                }
            }

            let scale_mag = match fmt {
                GgmlMoeFormat::Iq1S | GgmlMoeFormat::Iq1M => 0.025,
                GgmlMoeFormat::Iq2Xxs | GgmlMoeFormat::Iq2Xs | GgmlMoeFormat::Iq2S => 0.01,
                GgmlMoeFormat::Iq3Xxs | GgmlMoeFormat::Iq3S => 0.005,
                GgmlMoeFormat::Iq4Xs => 0.0006,
                GgmlMoeFormat::Iq4Nl => 0.005,
                GgmlMoeFormat::Q2_0 | GgmlMoeFormat::Q1_0 | GgmlMoeFormat::Mxfp4 => 0.03,
            };
            const ROW_PERIOD: usize = 64;
            let gate_raw = fill_iq_weights_periodic(
                fmt,
                num_experts,
                intermediate_size,
                hidden_size,
                ROW_PERIOD,
                0x100 + fmt_idx as u64,
                scale_mag,
            );
            let up_raw = fill_iq_weights_periodic(
                fmt,
                num_experts,
                intermediate_size,
                hidden_size,
                ROW_PERIOD,
                0x200 + fmt_idx as u64,
                scale_mag,
            );
            let down_raw = fill_iq_weights_periodic(
                fmt,
                num_experts,
                hidden_size,
                intermediate_size,
                ROW_PERIOD,
                0x300 + fmt_idx as u64,
                scale_mag,
            );

            let gate_exp_stride = intermediate_size * gate_row_b + 64;
            let down_exp_stride = hidden_size * down_row_b + 64;
            let (gate_buf, g_off) = pack_poisoned_iq_buffer(
                &device,
                &gate_raw,
                num_experts,
                intermediate_size,
                gate_row_b,
                130,
                gate_exp_stride,
            )?;
            let (up_buf, u_off) = pack_poisoned_iq_buffer(
                &device,
                &up_raw,
                num_experts,
                intermediate_size,
                gate_row_b,
                258,
                gate_exp_stride,
            )?;
            let (down_buf, d_off) = pack_poisoned_iq_buffer(
                &device,
                &down_raw,
                num_experts,
                hidden_size,
                down_row_b,
                66,
                down_exp_stride,
            )?;

            let gate_slice =
                GgmlMoeWeightSlice::new(&gate_buf, fmt, intermediate_size, hidden_size)
                    .map_err(|e| gpu_err("g slice", e))?
                    .with_strides(g_off, gate_exp_stride as u64, gate_row_b);
            let up_slice = GgmlMoeWeightSlice::new(&up_buf, fmt, intermediate_size, hidden_size)
                .map_err(|e| gpu_err("u slice", e))?
                .with_strides(u_off, gate_exp_stride as u64, gate_row_b);
            let down_slice =
                GgmlMoeWeightSlice::new(&down_buf, fmt, hidden_size, intermediate_size)
                    .map_err(|e| gpu_err("d slice", e))?
                    .with_strides(d_off, down_exp_stride as u64, down_row_b);

            for &(tokens, is_hmma) in &[
                (1usize, false),
                (8, false),
                (16, false),
                (17, true),
                (32, true),
            ] {
                ws.topk_ids
                    .write_u32(&topk_ids[..tokens * top_k])
                    .map_err(|e| gpu_err("write ids", e))?;
                ws.topk_weights
                    .write_f32(&topk_weights[..tokens * top_k])
                    .map_err(|e| gpu_err("write wts", e))?;
                let out_buf = device
                    .buffer(tokens * hidden_size * 4)
                    .map_err(|e| gpu_err("iq out", e))?;

                let enc = device.encode().map_err(|e| gpu_err("iq enc", e))?;
                if is_hmma {
                    if device.supports_ggml_moe_tensor() {
                        // Poison `ws.expert_y` and `ws.inter_buf` with `0x7E00` NaN before
                        // Metal 4 grouped dispatch to prove `dextents` DMA tail isolation.
                        let nan_y = [0x00u8, 0x7Eu8].repeat(ws.expert_y.len() / 2);
                        let nan_i = [0x00u8, 0x7Eu8].repeat(ws.inter_buf.len() / 2);
                        ws.expert_y
                            .write_bytes(&nan_y)
                            .map_err(|e| gpu_err("poison y", e))?;
                        ws.inter_buf
                            .write_bytes(&nan_i)
                            .map_err(|e| gpu_err("poison inter", e))?;
                    }
                    encode_ggml_moe_grouped_hmma(
                        &enc,
                        None,
                        &x_buf,
                        gate_slice,
                        up_slice,
                        down_slice,
                        &ws,
                        tokens,
                        num_experts,
                        top_k,
                        hidden_size,
                        intermediate_size,
                        activation,
                        MoeCombineEpilogue::PlainOut(&out_buf),
                    )
                    .map_err(|e| gpu_err("iq hmma", e))?;
                } else {
                    encode_ggml_moe_indirect_gemv(
                        &enc,
                        None,
                        &x_buf,
                        gate_slice,
                        up_slice,
                        down_slice,
                        &ws,
                        tokens,
                        num_experts,
                        top_k,
                        hidden_size,
                        intermediate_size,
                        activation,
                        MoeCombineEpilogue::PlainOut(&out_buf),
                    )
                    .map_err(|e| gpu_err("iq gemv", e))?;
                }
                enc.finish().map_err(|e| gpu_err("iq fin", e))?;

                let mut got = read_f32_vec(&out_buf, tokens * hidden_size)?;
                if is_hmma && !got.iter().all(|v| v.is_finite()) {
                    return Err(format!(
                        "0x7E00 NaN tail leaked in GGML MoE grouped ({fmt:?}, T={tokens})"
                    ));
                }
                let want = eval_iq_moe_reference(
                    &gate_raw,
                    &up_raw,
                    &down_raw,
                    fmt,
                    fmt,
                    &x_host,
                    &topk_ids,
                    &topk_weights,
                    tokens,
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    ROW_PERIOD,
                    ROW_PERIOD,
                    activation,
                    is_hmma,
                );
                let (ta, tr) = if is_hmma {
                    (3.0e-3, 5.0e-3)
                } else {
                    (5.0e-4, 2.0e-3)
                };
                tracker.record(
                    &format!("ggml_moe({fmt:?},hmma={is_hmma},T={tokens})"),
                    &want,
                    &mut got,
                    ta,
                    tr,
                )?;

                // On Apple10+, also verify Metal 3.1 fallback parity and 2-wave RawSplit
                // streaming parity at T = 17 for every IQ format.
                if is_hmma && tokens == 17 && device.supports_ggml_moe_tensor() {
                    let out_m3 = device
                        .buffer(tokens * hidden_size * 4)
                        .map_err(|e| gpu_err("iq m3 out", e))?;
                    let enc_m3 = device.encode().map_err(|e| gpu_err("iq m3 enc", e))?;
                    encode_ggml_moe_grouped_hmma_metal3(
                        &enc_m3,
                        None,
                        &x_buf,
                        gate_slice,
                        up_slice,
                        down_slice,
                        &ws,
                        tokens,
                        num_experts,
                        top_k,
                        hidden_size,
                        intermediate_size,
                        activation,
                        MoeCombineEpilogue::PlainOut(&out_m3),
                    )
                    .map_err(|e| gpu_err("iq hmma m3", e))?;
                    enc_m3.finish().map_err(|e| gpu_err("iq m3 fin", e))?;
                    let mut got_m3 = read_f32_vec(&out_m3, tokens * hidden_size)?;
                    tracker.record(
                        &format!("ggml_moe_m3_fallback({fmt:?},T={tokens})"),
                        &want,
                        &mut got_m3,
                        ta,
                        tr,
                    )?;

                    // 2-wave RawSplit streaming parity with NaN-poisoned buffers between waves.
                    let slot_count = num_experts / 2;
                    let total_assign = tokens * top_k;
                    let stream_ws =
                        MoeStreamWorkspace::allocate(&device, tokens, top_k, hidden_size)
                            .map_err(|e| gpu_err("stream_ws", e))?;
                    let mut wave_ids_buf = device
                        .buffer(total_assign * 4)
                        .map_err(|e| gpu_err("wave_ids", e))?;
                    let nan_y = [0x00u8, 0x7Eu8].repeat(ws.expert_y.len() / 2);
                    let nan_i = [0x00u8, 0x7Eu8].repeat(ws.inter_buf.len() / 2);
                    for wave in 0..2usize {
                        let e_lo = (wave * slot_count) as u32;
                        let e_hi = ((wave + 1) * slot_count) as u32;
                        let mut remapped = vec![u32::MAX; total_assign];
                        let mut wave_assign = 0usize;
                        for (i, &eid) in topk_ids[..total_assign].iter().enumerate() {
                            if eid >= e_lo && eid < e_hi {
                                remapped[i] = eid - e_lo;
                                wave_assign += 1;
                            }
                        }
                        wave_ids_buf
                            .write_u32(&remapped)
                            .map_err(|e| gpu_err("write wave ids", e))?;
                        ws.expert_y
                            .write_bytes(&nan_y)
                            .map_err(|e| gpu_err("wave poison y", e))?;
                        ws.inter_buf
                            .write_bytes(&nan_i)
                            .map_err(|e| gpu_err("wave poison i", e))?;

                        let w_gate = gate_slice
                            .with_offset(g_off + (e_lo as u64) * (gate_exp_stride as u64));
                        let w_up =
                            up_slice.with_offset(u_off + (e_lo as u64) * (gate_exp_stride as u64));
                        let w_down = down_slice
                            .with_offset(d_off + (e_lo as u64) * (down_exp_stride as u64));
                        let enc_w = device.encode().map_err(|e| gpu_err("wave enc", e))?;
                        encode_ggml_moe_grouped_hmma_wave(
                            &enc_w,
                            &wave_ids_buf,
                            &x_buf,
                            w_gate,
                            w_up,
                            w_down,
                            &ws,
                            tokens,
                            slot_count,
                            top_k,
                            wave_assign,
                            hidden_size,
                            intermediate_size,
                            activation,
                        )
                        .map_err(|e| gpu_err("wave hmma", e))?;
                        stream_ws
                            .encode_scatter_wave_y(
                                &enc_w,
                                &wave_ids_buf,
                                &ws.assign_to_grouped,
                                &ws.expert_y,
                                total_assign,
                                hidden_size,
                                false,
                            )
                            .map_err(|e| gpu_err("wave scatter", e))?;
                        enc_w.finish().map_err(|e| gpu_err("wave fin", e))?;
                    }
                    let out_wave = device
                        .buffer(tokens * hidden_size * 4)
                        .map_err(|e| gpu_err("out_wave", e))?;
                    let enc_c = device.encode().map_err(|e| gpu_err("wave comb enc", e))?;
                    encode_moe_combine_canonical(
                        &enc_c,
                        &stream_ws.wave_expert_y,
                        &stream_ws.identity_assign_to_grouped,
                        tokens,
                        hidden_size,
                        top_k,
                        false,
                        MoeCombineEpilogue::PlainOut(&out_wave),
                    )
                    .map_err(|e| gpu_err("wave comb", e))?;
                    enc_c.finish().map_err(|e| gpu_err("wave comb fin", e))?;
                    let mut got_wave = read_f32_vec(&out_wave, tokens * hidden_size)?;
                    tracker.record(
                        &format!("ggml_moe_rawsplit_wave({fmt:?},T={tokens})"),
                        &got,
                        &mut got_wave,
                        1.0e-4,
                        1.0e-4,
                    )?;
                }
            }

            // High-32-bit `> 4 GiB` `ulong` offset validation (must not truncate to u32).
            if fmt_idx == 0 {
                let enc = device.encode().map_err(|e| gpu_err("u64 enc", e))?;
                let high32_gate = gate_slice.with_offset((1u64 << 32) + 130);
                let dummy_out = device
                    .buffer(hidden_size * 4)
                    .map_err(|e| gpu_err("u64 out", e))?;
                if encode_ggml_moe_indirect_gemv(
                    &enc,
                    None,
                    &x_buf,
                    high32_gate,
                    up_slice,
                    down_slice,
                    &ws,
                    1,
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    activation,
                    MoeCombineEpilogue::PlainOut(&dummy_out),
                )
                .is_ok()
                {
                    return Err(
                        "high-32-bit (>4 GiB) offset unexpectedly passed bounds check".to_owned(),
                    );
                }
                let overflow_gate = gate_slice.with_offset(u64::MAX - 16);
                if encode_ggml_moe_grouped_hmma(
                    &enc,
                    None,
                    &x_buf,
                    overflow_gate,
                    up_slice,
                    down_slice,
                    &ws,
                    17,
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    activation,
                    MoeCombineEpilogue::PlainOut(&dummy_out),
                )
                .is_ok()
                {
                    return Err("u64::MAX - 16 offset overflow unexpectedly succeeded".to_owned());
                }
                enc.finish().map_err(|e| gpu_err("u64 fin", e))?;
            }
        }
    }

    // 5. End-to-end 384-expert MoE (`SqrtSoftplus` + `noaux_tc(8,4)` + `top_k=6` + `PreClampedSwiGlu(10.0)`)
    //    across GEMV (`T=1`) and grouped HMMA (`T=17`).
    {
        let num_experts = 384usize;
        let group_count = 8usize;
        let group_used_count = 4usize;
        let top_k = 6usize;
        let hidden_size = 512usize;
        let intermediate_size = 256usize;
        let max_tokens = 17usize;
        let fmt = GgmlMoeFormat::Iq2S;
        let activation = MoeActivationKind::PreClampedSwiGlu { limit: 10.0 };

        let x_host = prng_f32(max_tokens * hidden_size, 0x5555_AAAA, 0.4);
        let logits_host = prng_f32(max_tokens * num_experts, 0x5555_BBBB, 1.5);
        let bias_host = prng_f32(num_experts, 0x5555_CCCC, 0.2);

        let gate_raw = fill_iq_weights_periodic(
            fmt,
            num_experts,
            intermediate_size,
            hidden_size,
            intermediate_size,
            0x701,
            0.015,
        );
        let up_raw = fill_iq_weights_periodic(
            fmt,
            num_experts,
            intermediate_size,
            hidden_size,
            intermediate_size,
            0x702,
            0.015,
        );
        let down_raw = fill_iq_weights_periodic(
            fmt,
            num_experts,
            hidden_size,
            intermediate_size,
            hidden_size,
            0x703,
            0.015,
        );

        let router_cfg = MoeRouterConfig::new(MoeRoutingFunc::SqrtSoftplus, 2.5, true)
            .with_noaux_tc(group_count, group_used_count);
        let (all_ref_ids, all_ref_w) = cpu_route_reference(
            &logits_host,
            Some(&bias_host),
            max_tokens,
            num_experts,
            top_k,
            router_cfg,
        );

        let gate_buf = device
            .buffer_from_bytes(&gate_raw)
            .map_err(|e| gpu_err("384e g", e))?;
        let up_buf = device
            .buffer_from_bytes(&up_raw)
            .map_err(|e| gpu_err("384e u", e))?;
        let down_buf = device
            .buffer_from_bytes(&down_raw)
            .map_err(|e| gpu_err("384e d", e))?;
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_host))
            .map_err(|e| gpu_err("384e x", e))?;
        let logits_buf = device
            .buffer_from_bytes(&f32_bytes(&logits_host))
            .map_err(|e| gpu_err("384e l", e))?;
        let bias_buf = device
            .buffer_from_bytes(&f32_bytes(&bias_host))
            .map_err(|e| gpu_err("384e b", e))?;

        let gate_slice = GgmlMoeWeightSlice::new(&gate_buf, fmt, intermediate_size, hidden_size)
            .map_err(|e| gpu_err("384e gs", e))?;
        let up_slice = GgmlMoeWeightSlice::new(&up_buf, fmt, intermediate_size, hidden_size)
            .map_err(|e| gpu_err("384e us", e))?;
        let down_slice = GgmlMoeWeightSlice::new(&down_buf, fmt, hidden_size, intermediate_size)
            .map_err(|e| gpu_err("384e ds", e))?;
        let ws = MoeGroupedWorkspace::allocate(
            &device,
            max_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
        )
        .map_err(|e| gpu_err("384e ws", e))?;

        for &t in &[1usize, 17] {
            let out_buf = device
                .buffer(t * hidden_size * 4)
                .map_err(|e| gpu_err("384e out", e))?;
            let enc = device.encode().map_err(|e| gpu_err("384e enc", e))?;
            encode_ggml_moe(
                &enc,
                Some(GgmlMoeRouterLaunch {
                    logits: &logits_buf,
                    bias: Some(&bias_buf),
                    config: router_cfg,
                }),
                &x_buf,
                gate_slice,
                up_slice,
                down_slice,
                &ws,
                t,
                num_experts,
                top_k,
                hidden_size,
                intermediate_size,
                activation,
                MoeCombineEpilogue::PlainOut(&out_buf),
            )
            .map_err(|e| gpu_err("encode_ggml_moe", e))?;
            enc.finish().map_err(|e| gpu_err("384e fin", e))?;

            let mut got = read_f32_vec(&out_buf, t * hidden_size)?;
            let want = eval_iq_moe_reference(
                &gate_raw,
                &up_raw,
                &down_raw,
                fmt,
                fmt,
                &x_host,
                &all_ref_ids,
                &all_ref_w,
                t,
                num_experts,
                top_k,
                hidden_size,
                intermediate_size,
                intermediate_size,
                hidden_size,
                activation,
                t > 16,
            );
            let (ta, tr) = if t > 16 {
                (3.0e-3, 5.0e-3)
            } else {
                (5.0e-4, 2.0e-3)
            };
            tracker.record(&format!("ggml_moe_384e(T={t})"), &want, &mut got, ta, tr)?;
        }
    }

    // 6. GGML interleaved MXFP4 (`GGML_TYPE_MXFP4 = 39`, 17 B / 32 elements, split-half nibbles)
    //    across odd-stride / non-256-multiple `K` (`H = 96 -> 51 B`, `I = 2080 -> 1105 B`),
    //    GEMV (`T = 1, 5, 16`), Metal 3.1 grouped HMMA (`T = 20`), and Apple10 Metal 4 `matmul2d` (`T = 20`),
    //    plus extreme E8M0 exponents (`e ∈ {0, 114, 115, 138, 139, 254}`).
    {
        let num_experts = 4usize;
        let top_k = 3usize;
        let hidden_size = 96usize;
        let intermediate_size = 2080usize;
        let max_tokens = 20usize;
        let fmt = GgmlMoeFormat::Mxfp4;
        let activation = MoeActivationKind::PreClampedSwiGlu { limit: 10.0 };

        let x_host = prng_f32(max_tokens * hidden_size, 0x9999_1111, 0.45);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_host))
            .map_err(|e| gpu_err("mxfp4 x", e))?;
        let mut ids = vec![0u32; max_tokens * top_k];
        let mut wts = vec![0.0f32; max_tokens * top_k];
        for t in 0..max_tokens {
            ids[t * top_k] = (t % num_experts) as u32;
            ids[t * top_k + 1] = ((t + 1) % num_experts) as u32;
            ids[t * top_k + 2] = ((t + 3) % num_experts) as u32;
            wts[t * top_k] = 0.5;
            wts[t * top_k + 1] = 0.3;
            wts[t * top_k + 2] = 0.2;
        }

        const ROW_PERIOD: usize = 32;
        let mut gate_raw = fill_iq_weights_periodic(
            fmt,
            num_experts,
            intermediate_size,
            hidden_size,
            ROW_PERIOD,
            0x9101,
            0.03,
        );
        let up_raw = fill_iq_weights_periodic(
            fmt,
            num_experts,
            intermediate_size,
            hidden_size,
            ROW_PERIOD,
            0x9102,
            0.03,
        );
        let mut down_raw = fill_iq_weights_periodic(
            fmt,
            num_experts,
            hidden_size,
            intermediate_size,
            ROW_PERIOD,
            0x9103,
            0.03,
        );
        let gate_row_b = fmt
            .row_stride_bytes(hidden_size)
            .map_err(|e| gpu_err("mxfp4 gate stride", e))?;
        let down_row_b = fmt
            .row_stride_bytes(intermediate_size)
            .map_err(|e| gpu_err("mxfp4 down stride", e))?;
        if gate_row_b != 51 || down_row_b != 1105 {
            return Err(format!(
                "unexpected MXFP4 odd strides: gate={gate_row_b}, down={down_row_b}"
            ));
        }

        // Stamp extreme E8M0 exponents (`e ∈ {0, 114, 115, 138, 139, 254}`) periodically across
        // expert 0 so `make verify` actively exercises the cold FP32 extreme-`e` epilogue
        // (matching `ROW_PERIOD` so `eval_iq_moe_reference` sees identical block bytes).
        let extreme_gate_exps = [0u8, 114, 115, 138, 139, 254];
        for r in 0..intermediate_size {
            let slot = r % ROW_PERIOD;
            if slot < extreme_gate_exps.len() {
                let off = r * gate_row_b;
                gate_raw[off] = extreme_gate_exps[slot];
                gate_raw[off + 1..off + 17].fill(0);
                gate_raw[off + 1] = 0x01; // +0.5 at elem 0 (e=254 clamped by PreClampedSwiGlu(10.0))
            }
        }
        let extreme_down_exps = [0u8, 114, 115, 138, 139];
        for r in 0..hidden_size {
            let slot = r % ROW_PERIOD;
            if slot < extreme_down_exps.len() {
                let off = r * down_row_b;
                down_raw[off] = extreme_down_exps[slot];
                down_raw[off + 1..off + 17].fill(0);
                down_raw[off + 1] = 0x01; // +0.5 at elem 0
            }
        }

        // Pack at odd byte offsets and odd expert strides to verify 1-byte-safe addressing.
        let pack_odd = |raw: &[u8],
                        rows: usize,
                        row_b: usize,
                        base_off: usize,
                        pad_exp: usize|
         -> Result<(metal::nn::Buffer, u64, u64), String> {
            let exp_stride = rows * row_b + pad_exp;
            let mut full = vec![0xFFu8; base_off + num_experts * exp_stride + 64];
            for e in 0..num_experts {
                for r in 0..rows {
                    let src = (e * rows + r) * row_b;
                    let dst = base_off + e * exp_stride + r * row_b;
                    full[dst..dst + row_b].copy_from_slice(&raw[src..src + row_b]);
                }
            }
            let buf = device
                .buffer_from_bytes(&full)
                .map_err(|e| gpu_err("mxfp4 pack", e))?;
            Ok((buf, base_off as u64, exp_stride as u64))
        };
        let (gate_buf, g_off, g_exp) = pack_odd(&gate_raw, intermediate_size, gate_row_b, 131, 19)?;
        let (up_buf, u_off, u_exp) = pack_odd(&up_raw, intermediate_size, gate_row_b, 259, 19)?;
        let (down_buf, d_off, d_exp) = pack_odd(&down_raw, hidden_size, down_row_b, 67, 23)?;

        let g_slice = GgmlMoeWeightSlice::new(&gate_buf, fmt, intermediate_size, hidden_size)
            .map_err(|e| gpu_err("mxfp4 gs", e))?
            .with_strides(g_off, g_exp, gate_row_b);
        let u_slice = GgmlMoeWeightSlice::new(&up_buf, fmt, intermediate_size, hidden_size)
            .map_err(|e| gpu_err("mxfp4 us", e))?
            .with_strides(u_off, u_exp, gate_row_b);
        let d_slice = GgmlMoeWeightSlice::new(&down_buf, fmt, hidden_size, intermediate_size)
            .map_err(|e| gpu_err("mxfp4 ds", e))?
            .with_strides(d_off, d_exp, down_row_b);

        let mut ws = MoeGroupedWorkspace::allocate(
            &device,
            max_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
        )
        .map_err(|e| gpu_err("mxfp4 ws", e))?;
        let nan_x_half = vec![0x7E00u16; ws.x_half.len() / 2];
        let nan_x_half_bytes: Vec<u8> = nan_x_half.iter().flat_map(|v| v.to_le_bytes()).collect();
        let nan_expert_y = vec![0x7E00u16; ws.expert_y.len() / 2];
        let nan_expert_y_bytes: Vec<u8> =
            nan_expert_y.iter().flat_map(|v| v.to_le_bytes()).collect();

        for &t in &[1usize, 5, 16, 20] {
            ws.x_half
                .write_range(0, &nan_x_half_bytes)
                .map_err(|e| gpu_err("mxfp4 poison x_half", e))?;
            ws.expert_y
                .write_range(0, &nan_expert_y_bytes)
                .map_err(|e| gpu_err("mxfp4 poison expert_y", e))?;
            ws.topk_ids
                .write_u32(&ids[..t * top_k])
                .map_err(|e| gpu_err("mxfp4 ids", e))?;
            ws.topk_weights
                .write_f32(&wts[..t * top_k])
                .map_err(|e| gpu_err("mxfp4 wts", e))?;

            let out_buf = device
                .buffer(t * hidden_size * 4)
                .map_err(|e| gpu_err("mxfp4 out", e))?;
            let enc = device.encode().map_err(|e| gpu_err("mxfp4 enc", e))?;
            encode_ggml_moe(
                &enc,
                None,
                &x_buf,
                g_slice,
                u_slice,
                d_slice,
                &ws,
                t,
                num_experts,
                top_k,
                hidden_size,
                intermediate_size,
                activation,
                MoeCombineEpilogue::PlainOut(&out_buf),
            )
            .map_err(|e| gpu_err("mxfp4 encode_ggml_moe", e))?;
            enc.finish().map_err(|e| gpu_err("mxfp4 fin", e))?;

            let mut got = read_f32_vec(&out_buf, t * hidden_size)?;
            let want = eval_iq_moe_reference(
                &gate_raw,
                &up_raw,
                &down_raw,
                fmt,
                fmt,
                &x_host,
                &ids,
                &wts,
                t,
                num_experts,
                top_k,
                hidden_size,
                intermediate_size,
                ROW_PERIOD,
                ROW_PERIOD,
                activation,
                t > 16,
            );
            let (ta, tr) = if t > 16 {
                (5.0e-3, 1.5e-2)
            } else {
                (5.0e-4, 2.0e-3)
            };
            tracker.record(&format!("ggml_moe_mxfp4(T={t})"), &want, &mut got, ta, tr)?;

            if t > 16 && device.supports_ggml_moe_tensor() {
                let out_m3 = device
                    .buffer(t * hidden_size * 4)
                    .map_err(|e| gpu_err("mxfp4 m3 out", e))?;
                let enc_m3 = device.encode().map_err(|e| gpu_err("mxfp4 m3 enc", e))?;
                encode_ggml_moe_grouped_hmma_metal3(
                    &enc_m3,
                    None,
                    &x_buf,
                    g_slice,
                    u_slice,
                    d_slice,
                    &ws,
                    t,
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    activation,
                    MoeCombineEpilogue::PlainOut(&out_m3),
                )
                .map_err(|e| gpu_err("mxfp4 m3", e))?;
                enc_m3.finish().map_err(|e| gpu_err("mxfp4 m3 fin", e))?;
                let mut got_m3 = read_f32_vec(&out_m3, t * hidden_size)?;
                tracker.record(
                    &format!("ggml_moe_mxfp4_m3(T={t})"),
                    &want,
                    &mut got_m3,
                    ta,
                    tr,
                )?;
            }
        }
    }

    // 7. Golden `llama.cpp` `fd36a77cf` parity, `% 4 == 2` row strides, `0x7E00` NaN-tail
    //    isolation, NaN-preserving `SwiGLU`, `K = 640` mixed-precision `down` + `RawSplit`
    //    waves (`slot_count = 8 < top_k = 10`), and `> 4 GiB` offsets for `IQ3_XXS`, `IQ3_S`,
    //    `IQ4_XS`, `IQ4_NL`, `Q2_0`.
    {
        let golden_cases: [(GgmlMoeFormat, &[u8], &[u32], f32); 5] = [
            (
                GgmlMoeFormat::Iq3Xxs,
                &GOLDEN_MOE_IQ3_XXS_BYTES,
                &GOLDEN_MOE_IQ3_XXS_F32_BITS,
                0.02,
            ),
            (
                GgmlMoeFormat::Iq3S,
                &GOLDEN_MOE_IQ3_S_BYTES,
                &GOLDEN_MOE_IQ3_S_F32_BITS,
                0.02,
            ),
            (
                GgmlMoeFormat::Iq4Xs,
                &GOLDEN_MOE_IQ4_XS_BYTES,
                &GOLDEN_MOE_IQ4_XS_F32_BITS,
                0.002,
            ),
            (
                GgmlMoeFormat::Iq4Nl,
                &GOLDEN_MOE_IQ4_NL_BYTES,
                &GOLDEN_MOE_IQ4_NL_F32_BITS,
                0.05,
            ),
            (
                GgmlMoeFormat::Q2_0,
                &GOLDEN_MOE_Q2_0_BYTES,
                &GOLDEN_MOE_Q2_0_F32_BITS,
                0.25,
            ),
        ];

        for &(fmt, raw_block, golden_bits, x_scale) in &golden_cases {
            let blk = fmt.block_elems();
            let decoded = dequant_iq_row_f64(fmt, raw_block, blk);
            for (i, (&val, &exp_bits)) in decoded.iter().zip(golden_bits.iter()).enumerate() {
                let got_bits = (val as f32).to_bits();
                if got_bits != exp_bits {
                    return Err(format!(
                        "golden MoE 0-ULP mismatch for {fmt:?}[{i}]: got=0x{got_bits:08x}, exp=0x{exp_bits:08x}"
                    ));
                }
            }

            let golden_f64: Vec<f64> = golden_bits
                .iter()
                .map(|&b| f64::from(f32::from_bits(b)))
                .collect();
            let mut mat_bytes = Vec::with_capacity(blk * raw_block.len());
            for _ in 0..blk {
                mat_bytes.extend_from_slice(raw_block);
            }
            let w_buf = device
                .buffer_from_bytes(&mat_bytes)
                .map_err(|e| gpu_err("golden moe w", e))?;
            let w_slice = GgmlMoeWeightSlice::new(&w_buf, fmt, blk, blk)
                .map_err(|e| gpu_err("golden moe slice", e))?;
            let mut ws = MoeGroupedWorkspace::allocate(&device, 20, 1, 1, blk, blk)
                .map_err(|e| gpu_err("golden moe ws", e))?;
            let activation = MoeActivationKind::SwiGlu;

            let eval_golden = |x_in: &[f32], num_t: usize, emulate_f16: bool| -> Vec<f32> {
                let q16 = |v: f64| -> f64 {
                    if emulate_f16 {
                        f16_to_f64(f32_to_f16_rne((v as f32).clamp(-65504.0, 65504.0)))
                    } else {
                        v
                    }
                };
                let w_q: Vec<f64> = golden_f64.iter().map(|&v| q16(v)).collect();
                let down_sum: f64 = w_q.iter().sum();
                let mut expected = vec![0.0f32; num_t * blk];
                for tok in 0..num_t {
                    let mut dot = 0.0f64;
                    for k in 0..blk {
                        dot += w_q[k] * q16(f64::from(x_in[tok * blk + k]));
                    }
                    let act = q16(eval_moe_activation_f64(dot, dot, activation));
                    let y = (down_sum * act) as f32;
                    for c in 0..blk {
                        expected[tok * blk + c] = y;
                    }
                }
                expected
            };

            let m_grp = 20usize;
            let mut x_grp = vec![0.0f32; m_grp * blk];
            for tok in 0..m_grp {
                for k in 0..blk {
                    x_grp[tok * blk + k] =
                        (((k * 13 + tok * 7) % 19) as f32 - 9.0) * 0.05 * x_scale;
                }
            }
            let x_grp_buf = device
                .buffer_from_bytes(&f32_bytes(&x_grp))
                .map_err(|e| gpu_err("golden moe x", e))?;

            ws.topk_ids
                .write_u32(&[0u32; 8])
                .map_err(|e| gpu_err("golden gemv ids", e))?;
            ws.topk_weights
                .write_f32(&[1.0f32; 8])
                .map_err(|e| gpu_err("golden gemv wts", e))?;
            let out_gemv = device
                .buffer(8 * blk * 4)
                .map_err(|e| gpu_err("golden gemv out", e))?;
            let enc_g = device.encode().map_err(|e| gpu_err("golden gemv enc", e))?;
            encode_ggml_moe_indirect_gemv(
                &enc_g,
                None,
                &x_grp_buf,
                w_slice,
                w_slice,
                w_slice,
                &ws,
                8,
                1,
                1,
                blk,
                blk,
                activation,
                MoeCombineEpilogue::PlainOut(&out_gemv),
            )
            .map_err(|e| gpu_err("golden gemv", e))?;
            enc_g.finish().map_err(|e| gpu_err("golden gemv fin", e))?;
            let mut got_gemv = read_f32_vec(&out_gemv, 8 * blk)?;
            let want_gemv = eval_golden(&x_grp, 8, false);
            tracker.record(
                &format!("golden_moe_gemv({fmt:?})"),
                &want_gemv,
                &mut got_gemv,
                5.0e-4,
                2.0e-3,
            )?;

            ws.topk_ids
                .write_u32(&vec![0u32; m_grp])
                .map_err(|e| gpu_err("golden grp ids", e))?;
            ws.topk_weights
                .write_f32(&vec![1.0f32; m_grp])
                .map_err(|e| gpu_err("golden grp wts", e))?;
            let want_grp = eval_golden(&x_grp, m_grp, true);
            let out_m3 = device
                .buffer(m_grp * blk * 4)
                .map_err(|e| gpu_err("golden m3 out", e))?;
            let enc_m3 = device.encode().map_err(|e| gpu_err("golden m3 enc", e))?;
            encode_ggml_moe_grouped_hmma_metal3(
                &enc_m3,
                None,
                &x_grp_buf,
                w_slice,
                w_slice,
                w_slice,
                &ws,
                m_grp,
                1,
                1,
                blk,
                blk,
                activation,
                MoeCombineEpilogue::PlainOut(&out_m3),
            )
            .map_err(|e| gpu_err("golden m3", e))?;
            enc_m3.finish().map_err(|e| gpu_err("golden m3 fin", e))?;
            let mut got_m3 = read_f32_vec(&out_m3, m_grp * blk)?;
            tracker.record(
                &format!("golden_moe_m3({fmt:?})"),
                &want_grp,
                &mut got_m3,
                3.0e-3,
                5.0e-3,
            )?;

            if device.supports_ggml_moe_tensor() {
                let out_m4 = device
                    .buffer(m_grp * blk * 4)
                    .map_err(|e| gpu_err("golden m4 out", e))?;
                let enc_m4 = device.encode().map_err(|e| gpu_err("golden m4 enc", e))?;
                encode_ggml_moe_grouped_hmma(
                    &enc_m4,
                    None,
                    &x_grp_buf,
                    w_slice,
                    w_slice,
                    w_slice,
                    &ws,
                    m_grp,
                    1,
                    1,
                    blk,
                    blk,
                    activation,
                    MoeCombineEpilogue::PlainOut(&out_m4),
                )
                .map_err(|e| gpu_err("golden m4", e))?;
                enc_m4.finish().map_err(|e| gpu_err("golden m4 fin", e))?;
                let mut got_m4 = read_f32_vec(&out_m4, m_grp * blk)?;
                tracker.record(
                    &format!("golden_moe_m4({fmt:?})"),
                    &want_grp,
                    &mut got_m4,
                    3.0e-3,
                    5.0e-3,
                )?;
            }
        }
    }

    // 8. All 5 new MoE formats with `% 4 == 2` row strides (`IQ3_XXS` 98 B, `IQ3_S` 110 B,
    //    `IQ4_NL` 90 B, `Q2_0` 54 B, plus `IQ4_XS` 136 B), `0x7E00` NaN-tail isolation,
    //    NaN-preserving `SwiGLU` (`act_kind == 0`), and invalid-input negative controls.
    {
        for fmt in NEW_MOE_FORMATS {
            if fmt.min_alignment() != 2 {
                return Err(format!("expected {fmt:?} min_alignment == 2"));
            }
        }
        let shapes: [(GgmlMoeFormat, usize, usize, f32, bool); 5] = [
            (GgmlMoeFormat::Iq3Xxs, 256, 256, 0.005, true),
            (GgmlMoeFormat::Iq3S, 256, 256, 0.005, true),
            (GgmlMoeFormat::Iq4Xs, 256, 256, 0.0006, false),
            (GgmlMoeFormat::Iq4Nl, 160, 160, 0.005, true),
            (GgmlMoeFormat::Q2_0, 192, 192, 0.03, true),
        ];
        let num_experts = 6usize;
        let top_k = 2usize;
        let max_tokens = 32usize;
        let activation = MoeActivationKind::SwiGlu;

        let mut topk_ids = vec![0u32; max_tokens * top_k];
        let mut topk_w = vec![0.0f32; max_tokens * top_k];
        for t in 0..max_tokens {
            let e0 = (t * 5) % num_experts;
            let e1 = (e0 + 1 + (t % 4)) % num_experts;
            topk_ids[t * top_k] = e0 as u32;
            topk_ids[t * top_k + 1] = e1 as u32;
            topk_w[t * top_k] = 0.65;
            topk_w[t * top_k + 1] = 0.35;
        }

        for (idx, &(fmt, hidden_size, intermediate_size, scale_mag, expect_mod4_eq_2)) in
            shapes.iter().enumerate()
        {
            let gate_row_b = fmt
                .row_stride_bytes(hidden_size)
                .map_err(|e| gpu_err("new5 gate stride", e))?;
            let down_row_b = fmt
                .row_stride_bytes(intermediate_size)
                .map_err(|e| gpu_err("new5 down stride", e))?;
            if expect_mod4_eq_2 && (gate_row_b % 4 != 2 || down_row_b % 4 != 2) {
                return Err(format!(
                    "expected {fmt:?} % 4 == 2 strides, got gate={gate_row_b}, down={down_row_b}"
                ));
            }

            let x_host = prng_f32(max_tokens * hidden_size, 0xBEEF_0000 + idx as u64, 0.45);
            let x_buf = device
                .buffer_from_bytes(&f32_bytes(&x_host))
                .map_err(|e| gpu_err("new5 x", e))?;
            let gate_raw = fill_iq_weights_periodic(
                fmt,
                num_experts,
                intermediate_size,
                hidden_size,
                intermediate_size,
                0x3100 + idx as u64,
                scale_mag,
            );
            let up_raw = fill_iq_weights_periodic(
                fmt,
                num_experts,
                intermediate_size,
                hidden_size,
                intermediate_size,
                0x3200 + idx as u64,
                scale_mag,
            );
            let down_raw = fill_iq_weights_periodic(
                fmt,
                num_experts,
                hidden_size,
                intermediate_size,
                hidden_size,
                0x3300 + idx as u64,
                scale_mag,
            );

            let gate_exp_stride = intermediate_size * gate_row_b + 130;
            let down_exp_stride = hidden_size * down_row_b + 66;
            let (gate_buf, g_off) = pack_poisoned_iq_buffer(
                &device,
                &gate_raw,
                num_experts,
                intermediate_size,
                gate_row_b,
                130,
                gate_exp_stride,
            )?;
            let (up_buf, u_off) = pack_poisoned_iq_buffer(
                &device,
                &up_raw,
                num_experts,
                intermediate_size,
                gate_row_b,
                258,
                gate_exp_stride,
            )?;
            let (down_buf, d_off) = pack_poisoned_iq_buffer(
                &device,
                &down_raw,
                num_experts,
                hidden_size,
                down_row_b,
                66,
                down_exp_stride,
            )?;

            let g_slice = GgmlMoeWeightSlice::new(&gate_buf, fmt, intermediate_size, hidden_size)
                .map_err(|e| gpu_err("new5 gs", e))?
                .with_strides(g_off, gate_exp_stride as u64, gate_row_b);
            let u_slice = GgmlMoeWeightSlice::new(&up_buf, fmt, intermediate_size, hidden_size)
                .map_err(|e| gpu_err("new5 us", e))?
                .with_strides(u_off, gate_exp_stride as u64, gate_row_b);
            let d_slice = GgmlMoeWeightSlice::new(&down_buf, fmt, hidden_size, intermediate_size)
                .map_err(|e| gpu_err("new5 ds", e))?
                .with_strides(d_off, down_exp_stride as u64, down_row_b);

            let mut ws = MoeGroupedWorkspace::allocate(
                &device,
                max_tokens,
                num_experts,
                top_k,
                hidden_size,
                intermediate_size,
            )
            .map_err(|e| gpu_err("new5 ws", e))?;

            // Negative control: odd byte offset must be rejected for every 2-byte-aligned format.
            {
                let enc = device.encode().map_err(|e| gpu_err("new5 odd enc", e))?;
                if encode_ggml_moe_indirect_gemv(
                    &enc,
                    None,
                    &x_buf,
                    g_slice.with_offset(3),
                    u_slice,
                    d_slice,
                    &ws,
                    1,
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    activation,
                    MoeCombineEpilogue::PlainOut(&x_buf),
                )
                .is_ok()
                {
                    return Err(format!(
                        "odd byte offset=3 unexpectedly succeeded for {fmt:?}"
                    ));
                }
            }

            let nan_x = [0x00u8, 0x7Eu8].repeat(ws.x_half.len() / 2);
            let nan_y = [0x00u8, 0x7Eu8].repeat(ws.expert_y.len() / 2);
            let nan_inter = [0x00u8, 0x7Eu8].repeat(ws.inter_buf.len() / 2);

            for &(t, is_hmma) in &[(1usize, false), (16, false), (17, true), (32, true)] {
                ws.topk_ids
                    .write_u32(&topk_ids[..t * top_k])
                    .map_err(|e| gpu_err("new5 ids", e))?;
                ws.topk_weights
                    .write_f32(&topk_w[..t * top_k])
                    .map_err(|e| gpu_err("new5 wts", e))?;
                let out_buf = device
                    .buffer(t * hidden_size * 4)
                    .map_err(|e| gpu_err("new5 out", e))?;

                if is_hmma {
                    ws.x_half
                        .write_bytes(&nan_x)
                        .map_err(|e| gpu_err("new5 poison x", e))?;
                    ws.expert_y
                        .write_bytes(&nan_y)
                        .map_err(|e| gpu_err("new5 poison y", e))?;
                    ws.inter_buf
                        .write_bytes(&nan_inter)
                        .map_err(|e| gpu_err("new5 poison i", e))?;
                }

                let enc = device.encode().map_err(|e| gpu_err("new5 enc", e))?;
                if is_hmma {
                    encode_ggml_moe_grouped_hmma(
                        &enc,
                        None,
                        &x_buf,
                        g_slice,
                        u_slice,
                        d_slice,
                        &ws,
                        t,
                        num_experts,
                        top_k,
                        hidden_size,
                        intermediate_size,
                        activation,
                        MoeCombineEpilogue::PlainOut(&out_buf),
                    )
                    .map_err(|e| gpu_err("new5 hmma", e))?;
                } else {
                    encode_ggml_moe_indirect_gemv(
                        &enc,
                        None,
                        &x_buf,
                        g_slice,
                        u_slice,
                        d_slice,
                        &ws,
                        t,
                        num_experts,
                        top_k,
                        hidden_size,
                        intermediate_size,
                        activation,
                        MoeCombineEpilogue::PlainOut(&out_buf),
                    )
                    .map_err(|e| gpu_err("new5 gemv", e))?;
                }
                enc.finish().map_err(|e| gpu_err("new5 fin", e))?;

                let mut got = read_f32_vec(&out_buf, t * hidden_size)?;
                if !got.iter().all(|v| v.is_finite()) {
                    return Err(format!(
                        "0x7E00 NaN tail leaked in GGML MoE ({fmt:?}, hmma={is_hmma}, T={t})"
                    ));
                }
                let want = eval_iq_moe_reference(
                    &gate_raw,
                    &up_raw,
                    &down_raw,
                    fmt,
                    fmt,
                    &x_host,
                    &topk_ids,
                    &topk_w,
                    t,
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    intermediate_size,
                    hidden_size,
                    activation,
                    is_hmma,
                );
                let (ta, tr) = if is_hmma {
                    (3.0e-3, 5.0e-3)
                } else {
                    (5.0e-4, 2.0e-3)
                };
                tracker.record(
                    &format!("ggml_moe_new5({fmt:?},hmma={is_hmma},T={t})"),
                    &want,
                    &mut got,
                    ta,
                    tr,
                )?;

                if is_hmma && t == 17 && device.supports_ggml_moe_tensor() {
                    let out_m3 = device
                        .buffer(t * hidden_size * 4)
                        .map_err(|e| gpu_err("new5 m3 out", e))?;
                    let enc_m3 = device.encode().map_err(|e| gpu_err("new5 m3 enc", e))?;
                    encode_ggml_moe_grouped_hmma_metal3(
                        &enc_m3,
                        None,
                        &x_buf,
                        g_slice,
                        u_slice,
                        d_slice,
                        &ws,
                        t,
                        num_experts,
                        top_k,
                        hidden_size,
                        intermediate_size,
                        activation,
                        MoeCombineEpilogue::PlainOut(&out_m3),
                    )
                    .map_err(|e| gpu_err("new5 m3", e))?;
                    enc_m3.finish().map_err(|e| gpu_err("new5 m3 fin", e))?;
                    let mut got_m3 = read_f32_vec(&out_m3, t * hidden_size)?;
                    tracker.record(
                        &format!("ggml_moe_new5_m3_fallback({fmt:?},T={t})"),
                        &want,
                        &mut got_m3,
                        ta,
                        tr,
                    )?;
                }
            }

            // NaN-preserving `SwiGLU` (`act_kind == 0`) via weight scale `d = 0x7E00` in expert 0:
            // verifies both Metal 3.1 and Metal 4 preserve NaN on token 0 while keeping tokens
            // `1..20` finite.
            if idx == 0 {
                let t_nan = 20usize;
                let mut gate_nan_raw = gate_raw.clone();
                gate_nan_raw[0] = 0x00;
                gate_nan_raw[1] = 0x7E;
                let (gate_nan_buf, g_nan_off) = pack_poisoned_iq_buffer(
                    &device,
                    &gate_nan_raw,
                    num_experts,
                    intermediate_size,
                    gate_row_b,
                    130,
                    gate_exp_stride,
                )?;
                let g_nan_slice =
                    GgmlMoeWeightSlice::new(&gate_nan_buf, fmt, intermediate_size, hidden_size)
                        .map_err(|e| gpu_err("nan_swiglu slice", e))?
                        .with_strides(g_nan_off, gate_exp_stride as u64, gate_row_b);
                let mut ids_nan = vec![0u32; t_nan * top_k];
                ids_nan[0] = 0;
                ids_nan[1] = 1;
                for t in 1..t_nan {
                    ids_nan[t * top_k] = (1 + (t % (num_experts - 1))) as u32;
                    ids_nan[t * top_k + 1] = (1 + ((t + 1) % (num_experts - 1))) as u32;
                }
                ws.topk_ids
                    .write_u32(&ids_nan)
                    .map_err(|e| gpu_err("nan_swiglu ids", e))?;
                ws.topk_weights
                    .write_f32(&topk_w[..t_nan * top_k])
                    .map_err(|e| gpu_err("nan_swiglu wts", e))?;

                let out_m3_nan = device
                    .buffer(t_nan * hidden_size * 4)
                    .map_err(|e| gpu_err("nan_swiglu m3 out", e))?;
                let enc = device
                    .encode()
                    .map_err(|e| gpu_err("nan_swiglu m3 enc", e))?;
                encode_ggml_moe_grouped_hmma_metal3(
                    &enc,
                    None,
                    &x_buf,
                    g_nan_slice,
                    u_slice,
                    d_slice,
                    &ws,
                    t_nan,
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    MoeActivationKind::SwiGlu,
                    MoeCombineEpilogue::PlainOut(&out_m3_nan),
                )
                .map_err(|e| gpu_err("nan_swiglu m3", e))?;
                enc.finish().map_err(|e| gpu_err("nan_swiglu m3 fin", e))?;
                let got_m3_nan = read_f32_vec(&out_m3_nan, t_nan * hidden_size)?;
                if !got_m3_nan[..hidden_size].iter().any(|v| v.is_nan()) {
                    return Err(
                        "Metal 3.1 unclamped SwiGLU failed to preserve NaN on token 0".to_owned(),
                    );
                }
                if !got_m3_nan[hidden_size..].iter().all(|v| v.is_finite()) {
                    return Err("Metal 3.1 NaN on token 0 leaked into finite tokens".to_owned());
                }

                if device.supports_ggml_moe_tensor() {
                    let out_m4_nan = device
                        .buffer(t_nan * hidden_size * 4)
                        .map_err(|e| gpu_err("nan_swiglu m4 out", e))?;
                    let enc = device
                        .encode()
                        .map_err(|e| gpu_err("nan_swiglu m4 enc", e))?;
                    encode_ggml_moe_grouped_hmma(
                        &enc,
                        None,
                        &x_buf,
                        g_nan_slice,
                        u_slice,
                        d_slice,
                        &ws,
                        t_nan,
                        num_experts,
                        top_k,
                        hidden_size,
                        intermediate_size,
                        MoeActivationKind::SwiGlu,
                        MoeCombineEpilogue::PlainOut(&out_m4_nan),
                    )
                    .map_err(|e| gpu_err("nan_swiglu m4", e))?;
                    enc.finish().map_err(|e| gpu_err("nan_swiglu m4 fin", e))?;
                    let got_m4_nan = read_f32_vec(&out_m4_nan, t_nan * hidden_size)?;
                    if !got_m4_nan[..hidden_size].iter().any(|v| v.is_nan()) {
                        return Err(
                            "Metal 4 unclamped SwiGLU failed to preserve NaN on token 0".to_owned()
                        );
                    }
                    if !got_m4_nan[hidden_size..].iter().all(|v| v.is_finite()) {
                        return Err("Metal 4 NaN on token 0 leaked into finite tokens".to_owned());
                    }
                }
            }
        }

        // Negative controls: non-block-multiple K and `gate.format != up.format` mismatch.
        for &(fmt, bad_k) in &[
            (GgmlMoeFormat::Iq3Xxs, 640usize),
            (GgmlMoeFormat::Iq3S, 640),
            (GgmlMoeFormat::Iq4Xs, 640),
            (GgmlMoeFormat::Iq4Nl, 48),
            (GgmlMoeFormat::Q2_0, 96),
        ] {
            if fmt.row_stride_bytes(bad_k).is_ok() {
                return Err(format!(
                    "{fmt:?} row_stride_bytes({bad_k}) unexpectedly succeeded"
                ));
            }
        }
        let b_g = device
            .buffer(
                2 * 256
                    * GgmlMoeFormat::Iq3Xxs
                        .row_stride_bytes(256)
                        .map_err(|e| gpu_err("mismatch gs", e))?,
            )
            .map_err(|e| gpu_err("mismatch bg", e))?;
        let b_u = device
            .buffer(
                2 * 256
                    * GgmlMoeFormat::Iq3S
                        .row_stride_bytes(256)
                        .map_err(|e| gpu_err("mismatch us", e))?,
            )
            .map_err(|e| gpu_err("mismatch bu", e))?;
        let b_d = device
            .buffer(
                2 * 256
                    * GgmlMoeFormat::Iq4Nl
                        .row_stride_bytes(256)
                        .map_err(|e| gpu_err("mismatch ds", e))?,
            )
            .map_err(|e| gpu_err("mismatch bd", e))?;
        let x_b = device
            .buffer(256 * 4)
            .map_err(|e| gpu_err("mismatch x", e))?;
        let ws_m = MoeGroupedWorkspace::allocate(&device, 1, 2, 1, 256, 256)
            .map_err(|e| gpu_err("mismatch ws", e))?;
        let enc_m = device.encode().map_err(|e| gpu_err("mismatch enc", e))?;
        if encode_ggml_moe_indirect_gemv(
            &enc_m,
            None,
            &x_b,
            GgmlMoeWeightSlice::new(&b_g, GgmlMoeFormat::Iq3Xxs, 256, 256)
                .map_err(|e| gpu_err("m gs", e))?,
            GgmlMoeWeightSlice::new(&b_u, GgmlMoeFormat::Iq3S, 256, 256)
                .map_err(|e| gpu_err("m us", e))?,
            GgmlMoeWeightSlice::new(&b_d, GgmlMoeFormat::Iq4Nl, 256, 256)
                .map_err(|e| gpu_err("m ds", e))?,
            &ws_m,
            1,
            2,
            1,
            256,
            256,
            activation,
            MoeCombineEpilogue::PlainOut(&x_b),
        )
        .is_ok()
        {
            return Err("mismatched gate.format != up.format unexpectedly succeeded".to_owned());
        }
        enc_m.finish().map_err(|e| gpu_err("mismatch fin", e))?;
    }

    // 9. Exact `K = 640` MoE `down` (`IQ4_NL` 360 B/row, `Q2_0` 180 B/row) paired with
    //    mixed-precision `gate_up` (`IQ1_M`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) at
    //    `H = 2560, inter = 640, top_k = 10`, plus `RawSplit` 2-wave streaming
    //    (`encode_ggml_moe_wave` with `slot_count = 8 < top_k = 10`) and `> 4 GiB` offsets.
    {
        let hidden_size = 2560usize;
        let intermediate_size = 640usize;
        let num_experts = 16usize;
        let slot_count = 8usize;
        let top_k = 10usize;
        let max_tokens = 25usize;
        let activation = MoeActivationKind::SwiGlu;

        let x_host = prng_f32(max_tokens * hidden_size, 0x6400_2560, 0.35);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_host))
            .map_err(|e| gpu_err("k640 x", e))?;

        let mut topk_ids = vec![0u32; max_tokens * top_k];
        let mut topk_w = vec![0.0f32; max_tokens * top_k];
        for t in 0..max_tokens {
            let mut chosen = [u32::MAX; 10];
            for s in 0..top_k {
                let mut eid = ((t * 3 + s * 5) % num_experts) as u32;
                while chosen[..s].contains(&eid) {
                    eid = (eid + 1) % (num_experts as u32);
                }
                chosen[s] = eid;
                topk_ids[t * top_k + s] = eid;
                topk_w[t * top_k + s] = (s as f32 + 1.0) / 55.0;
            }
        }

        let mut ws = MoeGroupedWorkspace::allocate(
            &device,
            max_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
        )
        .map_err(|e| gpu_err("k640 ws", e))?;
        let stream_ws = MoeStreamWorkspace::allocate(&device, max_tokens, top_k, hidden_size)
            .map_err(|e| gpu_err("k640 stream_ws", e))?;
        let nan_y = [0x00u8, 0x7Eu8].repeat(ws.expert_y.len() / 2);
        let nan_inter = [0x00u8, 0x7Eu8].repeat(ws.inter_buf.len() / 2);

        let pairings: [(GgmlMoeFormat, GgmlMoeFormat, f32, f32); 7] = [
            (GgmlMoeFormat::Iq1M, GgmlMoeFormat::Iq4Nl, 0.02, 0.005),
            (GgmlMoeFormat::Iq2Xs, GgmlMoeFormat::Iq4Nl, 0.01, 0.005),
            (GgmlMoeFormat::Iq3Xxs, GgmlMoeFormat::Iq4Nl, 0.005, 0.005),
            (GgmlMoeFormat::Iq3S, GgmlMoeFormat::Iq4Nl, 0.005, 0.005),
            (GgmlMoeFormat::Iq4Xs, GgmlMoeFormat::Iq4Nl, 0.0005, 0.005),
            (GgmlMoeFormat::Iq3Xxs, GgmlMoeFormat::Q2_0, 0.005, 0.03),
            (GgmlMoeFormat::Iq4Xs, GgmlMoeFormat::Q2_0, 0.0005, 0.03),
        ];

        for (p_idx, &(gu_fmt, dn_fmt, gu_scale, dn_scale)) in pairings.iter().enumerate() {
            let down_row_b = dn_fmt
                .row_stride_bytes(intermediate_size)
                .map_err(|e| gpu_err("k640 down stride", e))?;
            let expected_down_b = match dn_fmt {
                GgmlMoeFormat::Iq4Nl => 360usize,
                GgmlMoeFormat::Q2_0 => 180usize,
                _ => unreachable!(),
            };
            if down_row_b != expected_down_b {
                return Err(format!(
                    "expected {dn_fmt:?} K=640 row_stride={expected_down_b} B, got {down_row_b} B"
                ));
            }

            const ROW_PERIOD: usize = 64;
            let gate_raw = fill_iq_weights_periodic(
                gu_fmt,
                num_experts,
                intermediate_size,
                hidden_size,
                ROW_PERIOD,
                0x6401 + p_idx as u64,
                gu_scale,
            );
            let up_raw = fill_iq_weights_periodic(
                gu_fmt,
                num_experts,
                intermediate_size,
                hidden_size,
                ROW_PERIOD,
                0x6411 + p_idx as u64,
                gu_scale,
            );
            let down_raw = fill_iq_weights_periodic(
                dn_fmt,
                num_experts,
                hidden_size,
                intermediate_size,
                ROW_PERIOD,
                0x6421 + p_idx as u64,
                dn_scale,
            );

            let gate_buf = device
                .buffer_from_bytes(&gate_raw)
                .map_err(|e| gpu_err("k640 g", e))?;
            let up_buf = device
                .buffer_from_bytes(&up_raw)
                .map_err(|e| gpu_err("k640 u", e))?;
            let down_buf = device
                .buffer_from_bytes(&down_raw)
                .map_err(|e| gpu_err("k640 d", e))?;
            let g_slice =
                GgmlMoeWeightSlice::new(&gate_buf, gu_fmt, intermediate_size, hidden_size)
                    .map_err(|e| gpu_err("k640 gs", e))?;
            let u_slice = GgmlMoeWeightSlice::new(&up_buf, gu_fmt, intermediate_size, hidden_size)
                .map_err(|e| gpu_err("k640 us", e))?;
            let d_slice =
                GgmlMoeWeightSlice::new(&down_buf, dn_fmt, hidden_size, intermediate_size)
                    .map_err(|e| gpu_err("k640 ds", e))?;

            for &m in &[1usize, 8, 25] {
                ws.topk_ids
                    .write_u32(&topk_ids[..m * top_k])
                    .map_err(|e| gpu_err("k640 ids", e))?;
                ws.topk_weights
                    .write_f32(&topk_w[..m * top_k])
                    .map_err(|e| gpu_err("k640 wts", e))?;
                ws.expert_y
                    .write_bytes(&nan_y)
                    .map_err(|e| gpu_err("k640 poison y", e))?;
                ws.inter_buf
                    .write_bytes(&nan_inter)
                    .map_err(|e| gpu_err("k640 poison i", e))?;

                let out_res = device
                    .buffer(m * hidden_size * 4)
                    .map_err(|e| gpu_err("k640 out", e))?;
                let enc = device.encode().map_err(|e| gpu_err("k640 enc", e))?;
                encode_ggml_moe(
                    &enc,
                    None,
                    &x_buf,
                    g_slice,
                    u_slice,
                    d_slice,
                    &ws,
                    m,
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    activation,
                    MoeCombineEpilogue::PlainOut(&out_res),
                )
                .map_err(|e| gpu_err("k640 encode_ggml_moe", e))?;
                enc.finish().map_err(|e| gpu_err("k640 fin", e))?;

                let mut got_res = read_f32_vec(&out_res, m * hidden_size)?;
                if !got_res.iter().all(|v| v.is_finite()) {
                    return Err(format!(
                        "K=640 resident non-finite for ({gu_fmt:?}x{dn_fmt:?}) M={m}"
                    ));
                }
                let want = eval_iq_moe_reference(
                    &gate_raw,
                    &up_raw,
                    &down_raw,
                    gu_fmt,
                    dn_fmt,
                    &x_host,
                    &topk_ids,
                    &topk_w,
                    m,
                    num_experts,
                    top_k,
                    hidden_size,
                    intermediate_size,
                    ROW_PERIOD,
                    ROW_PERIOD,
                    activation,
                    m > 16,
                );
                let (ta, tr) = if m > 16 {
                    (3.0e-3, 5.0e-3)
                } else {
                    (5.0e-4, 2.0e-3)
                };
                tracker.record(
                    &format!("ggml_moe_k640({gu_fmt:?}x{dn_fmt:?},M={m})"),
                    &want,
                    &mut got_res,
                    ta,
                    tr,
                )?;

                if m > 16 && device.supports_ggml_moe_tensor() {
                    let out_m3 = device
                        .buffer(m * hidden_size * 4)
                        .map_err(|e| gpu_err("k640 m3 out", e))?;
                    let enc_m3 = device.encode().map_err(|e| gpu_err("k640 m3 enc", e))?;
                    encode_ggml_moe_grouped_hmma_metal3(
                        &enc_m3,
                        None,
                        &x_buf,
                        g_slice,
                        u_slice,
                        d_slice,
                        &ws,
                        m,
                        num_experts,
                        top_k,
                        hidden_size,
                        intermediate_size,
                        activation,
                        MoeCombineEpilogue::PlainOut(&out_m3),
                    )
                    .map_err(|e| gpu_err("k640 m3", e))?;
                    enc_m3.finish().map_err(|e| gpu_err("k640 m3 fin", e))?;
                    let mut got_m3 = read_f32_vec(&out_m3, m * hidden_size)?;
                    tracker.record(
                        &format!("ggml_moe_k640_m3({gu_fmt:?}x{dn_fmt:?},M={m})"),
                        &want,
                        &mut got_m3,
                        ta,
                        tr,
                    )?;
                }

                // `RawSplit` 2-wave parity via `encode_ggml_moe_wave` (`slot_count = 8 < top_k = 10`)
                // at both `M = 8` (GEMV wave) and `M = 25` (grouped wave).
                if m == 8 || m == 25 {
                    let total_assign = m * top_k;
                    let mut wave_ids_buf = device
                        .buffer(total_assign * 4)
                        .map_err(|e| gpu_err("k640 wave ids", e))?;
                    let exp_b_g = g_slice.expert_stride_bytes;
                    let exp_b_u = u_slice.expert_stride_bytes;
                    let exp_b_d = d_slice.expert_stride_bytes;

                    for wave in 0..2usize {
                        let e_lo = (wave * slot_count) as u32;
                        let e_hi = ((wave + 1) * slot_count) as u32;
                        let mut remapped = vec![u32::MAX; total_assign];
                        let mut wave_assign = 0usize;
                        for (i, &eid) in topk_ids[..total_assign].iter().enumerate() {
                            if eid >= e_lo && eid < e_hi {
                                remapped[i] = eid - e_lo;
                                wave_assign += 1;
                            }
                        }
                        wave_ids_buf
                            .write_u32(&remapped)
                            .map_err(|e| gpu_err("k640 write wave ids", e))?;
                        ws.expert_y
                            .write_bytes(&nan_y)
                            .map_err(|e| gpu_err("k640 wave poison y", e))?;
                        ws.inter_buf
                            .write_bytes(&nan_inter)
                            .map_err(|e| gpu_err("k640 wave poison i", e))?;

                        let w_g = g_slice.with_offset((e_lo as u64) * exp_b_g);
                        let w_u = u_slice.with_offset((e_lo as u64) * exp_b_u);
                        let w_d = d_slice.with_offset((e_lo as u64) * exp_b_d);

                        let enc = device.encode().map_err(|e| gpu_err("k640 wave enc", e))?;
                        encode_ggml_moe_wave(
                            &enc,
                            &wave_ids_buf,
                            &x_buf,
                            w_g,
                            w_u,
                            w_d,
                            &ws,
                            m,
                            slot_count,
                            top_k,
                            wave_assign,
                            hidden_size,
                            intermediate_size,
                            activation,
                        )
                        .map_err(|e| gpu_err("k640 encode_ggml_moe_wave", e))?;
                        stream_ws
                            .encode_scatter_wave_y(
                                &enc,
                                &wave_ids_buf,
                                &ws.assign_to_grouped,
                                &ws.expert_y,
                                total_assign,
                                hidden_size,
                                false,
                            )
                            .map_err(|e| gpu_err("k640 scatter wave", e))?;
                        enc.finish().map_err(|e| gpu_err("k640 wave fin", e))?;
                    }

                    let out_wave = device
                        .buffer(m * hidden_size * 4)
                        .map_err(|e| gpu_err("k640 out_wave", e))?;
                    let enc = device.encode().map_err(|e| gpu_err("k640 comb enc", e))?;
                    encode_moe_combine_canonical(
                        &enc,
                        &stream_ws.wave_expert_y,
                        &stream_ws.identity_assign_to_grouped,
                        m,
                        hidden_size,
                        top_k,
                        false,
                        MoeCombineEpilogue::PlainOut(&out_wave),
                    )
                    .map_err(|e| gpu_err("k640 comb", e))?;
                    enc.finish().map_err(|e| gpu_err("k640 comb fin", e))?;

                    let mut got_wave = read_f32_vec(&out_wave, m * hidden_size)?;
                    if !got_wave.iter().all(|v| v.is_finite()) {
                        return Err(format!(
                            "K=640 RawSplit wave non-finite for ({gu_fmt:?}x{dn_fmt:?}) M={m}"
                        ));
                    }
                    tracker.record(
                        &format!("ggml_moe_k640_rawsplit_wave({gu_fmt:?}x{dn_fmt:?},M={m})"),
                        &got_res,
                        &mut got_wave,
                        1.0e-4,
                        1.0e-4,
                    )?;
                }
            }
        }

        // Live `> 4 GiB` `u64` offset (`(1u64 << 32) + 1026`, `% 4 == 2`) for new formats with `K = 640` `down`.
        let over_4gib: u64 = (1u64 << 32) + 1026;
        let h_big = 256usize;
        let i_big = 640usize;
        let e_big = 2usize;
        let m_big = 20usize;
        for &(gu_fmt, dn_fmt, gu_scale, dn_scale) in &[
            (
                GgmlMoeFormat::Iq3Xxs,
                GgmlMoeFormat::Iq4Nl,
                0.005f32,
                0.005f32,
            ),
            (
                GgmlMoeFormat::Iq4Xs,
                GgmlMoeFormat::Q2_0,
                0.0006f32,
                0.03f32,
            ),
        ] {
            let gate_raw =
                fill_iq_weights_periodic(gu_fmt, e_big, i_big, h_big, i_big, 0xF101, gu_scale);
            let up_raw =
                fill_iq_weights_periodic(gu_fmt, e_big, i_big, h_big, i_big, 0xF102, gu_scale);
            let down_raw =
                fill_iq_weights_periodic(dn_fmt, e_big, h_big, i_big, h_big, 0xF103, dn_scale);
            let total_bytes =
                (over_4gib as usize) + gate_raw.len() + up_raw.len() + down_raw.len() + 64;
            if device.max_buffer_length() < total_bytes {
                continue;
            }

            let gate_off = over_4gib;
            let up_off = gate_off + gate_raw.len() as u64;
            let down_off = up_off + up_raw.len() as u64;
            let mut big_buf = device
                .buffer(total_bytes)
                .map_err(|e| gpu_err("k640 big_buf", e))?;
            big_buf
                .write_range(gate_off as usize, &gate_raw)
                .map_err(|e| gpu_err("k640 big g", e))?;
            big_buf
                .write_range(up_off as usize, &up_raw)
                .map_err(|e| gpu_err("k640 big u", e))?;
            big_buf
                .write_range(down_off as usize, &down_raw)
                .map_err(|e| gpu_err("k640 big d", e))?;

            let x_big = prng_f32(m_big * h_big, 0xF200, 0.35);
            let x_big_buf = device
                .buffer_from_bytes(&f32_bytes(&x_big))
                .map_err(|e| gpu_err("k640 big x", e))?;
            let mut ws_big = MoeGroupedWorkspace::allocate(&device, m_big, e_big, 1, h_big, i_big)
                .map_err(|e| gpu_err("k640 big ws", e))?;
            let ids_big: Vec<u32> = (0..m_big).map(|t| (t % e_big) as u32).collect();
            let w_big = vec![1.0f32; m_big];
            ws_big
                .topk_ids
                .write_u32(&ids_big)
                .map_err(|e| gpu_err("k640 big ids", e))?;
            ws_big
                .topk_weights
                .write_f32(&w_big)
                .map_err(|e| gpu_err("k640 big wts", e))?;

            let g_slice = GgmlMoeWeightSlice::new(&big_buf, gu_fmt, i_big, h_big)
                .map_err(|e| gpu_err("k640 big gs", e))?
                .with_offset(gate_off);
            let u_slice = GgmlMoeWeightSlice::new(&big_buf, gu_fmt, i_big, h_big)
                .map_err(|e| gpu_err("k640 big us", e))?
                .with_offset(up_off);
            let d_slice = GgmlMoeWeightSlice::new(&big_buf, dn_fmt, h_big, i_big)
                .map_err(|e| gpu_err("k640 big ds", e))?
                .with_offset(down_off);

            let want_gemv = eval_iq_moe_reference(
                &gate_raw, &up_raw, &down_raw, gu_fmt, dn_fmt, &x_big, &ids_big, &w_big, 4, e_big,
                1, h_big, i_big, i_big, h_big, activation, false,
            );
            let out_gemv = device
                .buffer(4 * h_big * 4)
                .map_err(|e| gpu_err("k640 big out gemv", e))?;
            let enc = device
                .encode()
                .map_err(|e| gpu_err("k640 big gemv enc", e))?;
            encode_ggml_moe_indirect_gemv(
                &enc,
                None,
                &x_big_buf,
                g_slice,
                u_slice,
                d_slice,
                &ws_big,
                4,
                e_big,
                1,
                h_big,
                i_big,
                activation,
                MoeCombineEpilogue::PlainOut(&out_gemv),
            )
            .map_err(|e| gpu_err("k640 big gemv", e))?;
            enc.finish().map_err(|e| gpu_err("k640 big gemv fin", e))?;
            let mut got_gemv = read_f32_vec(&out_gemv, 4 * h_big)?;
            tracker.record(
                &format!("ggml_moe_over_4gib_gemv({gu_fmt:?}x{dn_fmt:?})"),
                &want_gemv,
                &mut got_gemv,
                5.0e-4,
                2.0e-3,
            )?;

            let want_f16 = eval_iq_moe_reference(
                &gate_raw, &up_raw, &down_raw, gu_fmt, dn_fmt, &x_big, &ids_big, &w_big, m_big,
                e_big, 1, h_big, i_big, i_big, h_big, activation, true,
            );
            let out_m3 = device
                .buffer(m_big * h_big * 4)
                .map_err(|e| gpu_err("k640 big m3 out", e))?;
            let enc_m3 = device.encode().map_err(|e| gpu_err("k640 big m3 enc", e))?;
            encode_ggml_moe_grouped_hmma_metal3(
                &enc_m3,
                None,
                &x_big_buf,
                g_slice,
                u_slice,
                d_slice,
                &ws_big,
                m_big,
                e_big,
                1,
                h_big,
                i_big,
                activation,
                MoeCombineEpilogue::PlainOut(&out_m3),
            )
            .map_err(|e| gpu_err("k640 big m3", e))?;
            enc_m3.finish().map_err(|e| gpu_err("k640 big m3 fin", e))?;
            let mut got_m3 = read_f32_vec(&out_m3, m_big * h_big)?;
            tracker.record(
                &format!("ggml_moe_over_4gib_m3({gu_fmt:?}x{dn_fmt:?})"),
                &want_f16,
                &mut got_m3,
                3.0e-3,
                5.0e-3,
            )?;

            if device.supports_ggml_moe_tensor() {
                let out_m4 = device
                    .buffer(m_big * h_big * 4)
                    .map_err(|e| gpu_err("k640 big m4 out", e))?;
                let enc_m4 = device.encode().map_err(|e| gpu_err("k640 big m4 enc", e))?;
                encode_ggml_moe_grouped_hmma(
                    &enc_m4,
                    None,
                    &x_big_buf,
                    g_slice,
                    u_slice,
                    d_slice,
                    &ws_big,
                    m_big,
                    e_big,
                    1,
                    h_big,
                    i_big,
                    activation,
                    MoeCombineEpilogue::PlainOut(&out_m4),
                )
                .map_err(|e| gpu_err("k640 big m4", e))?;
                enc_m4.finish().map_err(|e| gpu_err("k640 big m4 fin", e))?;
                let mut got_m4 = read_f32_vec(&out_m4, m_big * h_big)?;
                tracker.record(
                    &format!("ggml_moe_over_4gib_m4({gu_fmt:?}x{dn_fmt:?})"),
                    &want_f16,
                    &mut got_m4,
                    3.0e-3,
                    5.0e-3,
                )?;
            }
        }
    }

    // 10. Hot-expert `_r16` MoE GEMV multi-token (`tok_cnt = 1` and `tok_cnt = 3`) parity across
    //     `IQ1_M x IQ4_NL` (`K = 640` `down`) and `IQ3_S x Q2_0` (`K = 640` `down`).
    for (idx, &(gu_fmt, dn_fmt, gu_scale, dn_scale)) in [
        (GgmlMoeFormat::Iq1M, GgmlMoeFormat::Iq4Nl, 0.02f32, 0.005f32),
        (GgmlMoeFormat::Iq3S, GgmlMoeFormat::Q2_0, 0.005, 0.03),
    ]
    .iter()
    .enumerate()
    {
        let (h, inter, num_experts) = (256usize, 640usize, 2usize);
        let gate_raw = fill_iq_weights_periodic(
            gu_fmt,
            num_experts,
            inter,
            h,
            inter,
            0xC100 + idx as u64,
            gu_scale,
        );
        let up_raw = fill_iq_weights_periodic(
            gu_fmt,
            num_experts,
            inter,
            h,
            inter,
            0xC200 + idx as u64,
            gu_scale,
        );
        let down_raw = fill_iq_weights_periodic(
            dn_fmt,
            num_experts,
            h,
            inter,
            h,
            0xC300 + idx as u64,
            dn_scale,
        );
        let gate_buf = device
            .buffer_from_bytes(&gate_raw)
            .map_err(|e| gpu_err("hot r16 g", e))?;
        let up_buf = device
            .buffer_from_bytes(&up_raw)
            .map_err(|e| gpu_err("hot r16 u", e))?;
        let down_buf = device
            .buffer_from_bytes(&down_raw)
            .map_err(|e| gpu_err("hot r16 d", e))?;
        let g_slice = GgmlMoeWeightSlice::new(&gate_buf, gu_fmt, inter, h)
            .map_err(|e| gpu_err("hot r16 gs", e))?;
        let u_slice = GgmlMoeWeightSlice::new(&up_buf, gu_fmt, inter, h)
            .map_err(|e| gpu_err("hot r16 us", e))?;
        let d_slice = GgmlMoeWeightSlice::new(&down_buf, dn_fmt, h, inter)
            .map_err(|e| gpu_err("hot r16 ds", e))?;
        let x_host = prng_f32(3 * h, 0xC400 + idx as u64, 0.35);
        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_host))
            .map_err(|e| gpu_err("hot r16 x", e))?;
        let mut ws = MoeGroupedWorkspace::allocate(&device, 3, num_experts, 1, h, inter)
            .map_err(|e| gpu_err("hot r16 ws", e))?;

        for &tok_cnt in &[1usize, 3] {
            let ids = vec![0u32; tok_cnt];
            let weights: Vec<f32> = (0..tok_cnt).map(|t| 0.3 + 0.2 * t as f32).collect();
            ws.topk_ids
                .write_u32(&ids)
                .map_err(|e| gpu_err("hot r16 ids", e))?;
            ws.topk_weights
                .write_f32(&weights)
                .map_err(|e| gpu_err("hot r16 wts", e))?;
            let out_buf = device
                .buffer(tok_cnt * h * 4)
                .map_err(|e| gpu_err("hot r16 out", e))?;
            let enc = device.encode().map_err(|e| gpu_err("hot r16 enc", e))?;
            encode_ggml_moe_indirect_gemv(
                &enc,
                None,
                &x_buf,
                g_slice,
                u_slice,
                d_slice,
                &ws,
                tok_cnt,
                num_experts,
                1,
                h,
                inter,
                MoeActivationKind::SwiGlu,
                MoeCombineEpilogue::PlainOut(&out_buf),
            )
            .map_err(|e| gpu_err("hot r16 gemv", e))?;
            enc.finish().map_err(|e| gpu_err("hot r16 fin", e))?;
            let mut got = read_f32_vec(&out_buf, tok_cnt * h)?;
            let want = eval_iq_moe_reference(
                &gate_raw,
                &up_raw,
                &down_raw,
                gu_fmt,
                dn_fmt,
                &x_host[..tok_cnt * h],
                &ids,
                &weights,
                tok_cnt,
                num_experts,
                1,
                h,
                inter,
                inter,
                h,
                MoeActivationKind::SwiGlu,
                false,
            );
            tracker.record(
                &format!("ggml_moe_r16_hot({gu_fmt:?}x{dn_fmt:?},tok_cnt={tok_cnt},K=640)"),
                &want,
                &mut got,
                5.0e-4,
                2.0e-3,
            )?;
        }
    }

    Ok(tracker.finish(TOL_ABS, TOL_REL))
}

// ---------------------------------------------------------------------------
// Suite 3: hybrid_kv_twolevel_dsa_mhc_engram
// ---------------------------------------------------------------------------

fn cpu_yarn_rope_pair_f64(
    x0: f64,
    x1: f64,
    pos: i32,
    pair_idx: usize,
    rotary_dim: usize,
    yarn: YarnRopeConfig,
    inverse: bool,
) -> (f64, f64) {
    let freq_base = f64::from(yarn.freq_base);
    let freq_scale = f64::from(yarn.freq_scale);
    let ext_factor = f64::from(yarn.ext_factor);
    let attn_factor = f64::from(yarn.attn_factor);
    let theta_extrap =
        f64::from(pos) * freq_base.powf(-((2 * pair_idx) as f64) / (rotary_dim as f64));
    let theta_interp = freq_scale * theta_extrap;
    let mut theta = theta_interp;
    let mut mscale = attn_factor;
    if ext_factor != 0.0 {
        let corr = |n_rot: f64| -> f64 {
            (rotary_dim as f64)
                * ((yarn.orig_ctx as f64) / (n_rot * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * freq_base.ln())
        };
        let low = 0.0f64.max(corr(f64::from(yarn.beta_fast)).floor());
        let high = ((rotary_dim - 1) as f64).min(corr(f64::from(yarn.beta_slow)).ceil());
        let y = ((pair_idx as f64) - low) / 0.001f64.max(high - low);
        let ramp = 1.0 - y.clamp(0.0, 1.0);
        let ramp_mix = ramp * ext_factor;
        theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0 + 0.1 * (1.0 / freq_scale).ln();
    }
    let c = theta.cos() * mscale;
    let s = if inverse { -theta.sin() } else { theta.sin() } * mscale;
    (x0 * c - x1 * s, x0 * s + x1 * c)
}

#[allow(clippy::too_many_arguments)]
fn cpu_rope_trailing_yarn_f64(
    src: &[f64],
    tokens: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    positions: &[i32],
    yarn: YarnRopeConfig,
    inverse: bool,
) -> Vec<f64> {
    let mut dst = src.to_vec();
    let offset = head_dim - rotary_dim;
    for (t, &pos) in positions.iter().enumerate().take(tokens) {
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            for i in 0..(rotary_dim / 2) {
                let d0 = base + offset + 2 * i;
                let (o0, o1) =
                    cpu_yarn_rope_pair_f64(src[d0], src[d0 + 1], pos, i, rotary_dim, yarn, inverse);
                dst[d0] = o0;
                dst[d0 + 1] = o1;
            }
        }
    }
    dst
}

#[allow(clippy::too_many_arguments)]
fn cpu_kv_compress_pool2_f64(
    raw_all: &[f32],
    gate_all: &[f32],
    norm_w: &[f32],
    total_tokens: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_base: usize,
    eps: f64,
    yarn: YarnRopeConfig,
) -> (Vec<f64>, Vec<f64>) {
    let num_pairs = total_tokens / 2;
    let mut normed_all = vec![0.0f64; num_pairs * head_dim];
    let mut roped_all = vec![0.0f64; num_pairs * head_dim];
    for j in 0..num_pairs {
        let v0 = &raw_all[(2 * j) * head_dim..(2 * j + 1) * head_dim];
        let v1 = &raw_all[(2 * j + 1) * head_dim..(2 * j + 2) * head_dim];
        let s0 = &gate_all[(2 * j) * head_dim..(2 * j + 1) * head_dim];
        let s1 = &gate_all[(2 * j + 1) * head_dim..(2 * j + 2) * head_dim];
        let mut pooled = vec![0.0f64; head_dim];
        let mut ss = 0.0f64;
        for d in 0..head_dim {
            let l0 = f64::from(s0[d]);
            let l1 = f64::from(s1[d]);
            let mx = l0.max(l1);
            let e0 = (l0 - mx).exp();
            let e1 = (l1 - mx).exp();
            let w0 = e0 / (e0 + e1);
            let w1 = e1 / (e0 + e1);
            let pv = w0 * f64::from(v0[d]) + w1 * f64::from(v1[d]);
            pooled[d] = pv;
            ss += pv * pv;
        }
        let inv = 1.0 / (ss / (head_dim as f64) + eps).sqrt();
        let base = j * head_dim;
        for d in 0..head_dim {
            normed_all[base + d] = pooled[d] * inv * f64::from(norm_w[d]);
        }
        let pos = (pos_base + 2 * j) as i32;
        let roped = cpu_rope_trailing_yarn_f64(
            &normed_all[base..base + head_dim],
            1,
            1,
            head_dim,
            rotary_dim,
            &[pos],
            yarn,
            false,
        );
        roped_all[base..base + head_dim].copy_from_slice(&roped);
    }
    (normed_all, roped_all)
}

#[allow(clippy::too_many_arguments)]
fn cpu_hybrid_kv_attn_f64(
    q: &[f32],
    raw_kv: &[f64],
    raw_ring_capacity: usize,
    raw_row_stride: usize,
    comp_kv: Option<(&[f64], usize, usize)>,
    sparse_sel: Option<(&[i32], &[i32], usize)>,
    attn_sinks: &[f32],
    positions: &[i32],
    num_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    scale: f64,
) -> Vec<f64> {
    let tokens = positions.len();
    let mut out = vec![0.0f64; tokens * num_heads * head_dim];

    for t in 0..tokens {
        let pos_q = positions[t].max(0) as usize;
        let raw_end = pos_q + 1;
        let raw_start = raw_end.saturating_sub(sliding_window);

        let mut kv_rows: Vec<&[f64]> = Vec::new();
        for pos_k in raw_start..raw_end {
            let slot = if raw_ring_capacity > 0 {
                pos_k % raw_ring_capacity
            } else {
                pos_k
            };
            kv_rows.push(&raw_kv[slot * raw_row_stride..slot * raw_row_stride + head_dim]);
        }
        if let Some((ckv, ratio, cstride)) = comp_kv {
            let n_vis = (pos_q + 1) / ratio;
            if let Some((sel_idx, sel_cnt, sel_stride)) = sparse_sel {
                let k_sel = sel_cnt[t].max(0) as usize;
                for i in 0..k_sel {
                    let ci = sel_idx[t * sel_stride + i];
                    if ci >= 0 && (ci as usize) < n_vis {
                        let u = ci as usize;
                        kv_rows.push(&ckv[u * cstride..u * cstride + head_dim]);
                    }
                }
            } else {
                for j in 0..n_vis {
                    kv_rows.push(&ckv[j * cstride..j * cstride + head_dim]);
                }
            }
        }

        for h in 0..num_heads {
            let q_row = &q[(t * num_heads + h) * head_dim..(t * num_heads + h + 1) * head_dim];
            let sink = f64::from(attn_sinks[h]);
            let mut scores = Vec::with_capacity(kv_rows.len());
            let mut mx = if sink.is_finite() {
                sink
            } else {
                f64::NEG_INFINITY
            };
            for row in &kv_rows {
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q_row[d]) * row[d];
                }
                let sc = dot * scale;
                mx = mx.max(sc);
                scores.push(sc);
            }
            let mut denom = if sink.is_finite() {
                (sink - mx).exp()
            } else {
                0.0
            };
            let mut probs = Vec::with_capacity(scores.len());
            for &sc in &scores {
                let p = (sc - mx).exp();
                denom += p;
                probs.push(p);
            }
            let out_row =
                &mut out[(t * num_heads + h) * head_dim..(t * num_heads + h + 1) * head_dim];
            if denom > 0.0 {
                for (p, row) in probs.iter().zip(kv_rows.iter()) {
                    let w = *p / denom;
                    for d in 0..head_dim {
                        out_row[d] += w * row[d];
                    }
                }
            }
        }
    }
    out
}

fn cpu_sinkhorn_f64(logits: &[f64; 16], sinkhorn_iters: usize, eps: f64) -> [f64; 16] {
    let mut mat = [0.0f64; 16];
    for r in 0..4 {
        let mut vmax = f64::NEG_INFINITY;
        for c in 0..4 {
            vmax = vmax.max(logits[r * 4 + c]);
        }
        let mut sum = 0.0f64;
        for c in 0..4 {
            let e = (logits[r * 4 + c] - vmax).exp();
            mat[r * 4 + c] = e;
            sum += e;
        }
        for c in 0..4 {
            mat[r * 4 + c] = mat[r * 4 + c] / sum + eps;
        }
    }
    for c in 0..4 {
        let mut col_sum = eps;
        for r in 0..4 {
            col_sum += mat[r * 4 + c];
        }
        for r in 0..4 {
            mat[r * 4 + c] /= col_sum;
        }
    }
    for _ in 1..sinkhorn_iters {
        for r in 0..4 {
            let mut row_sum = eps;
            for c in 0..4 {
                row_sum += mat[r * 4 + c];
            }
            for c in 0..4 {
                mat[r * 4 + c] /= row_sum;
            }
        }
        for c in 0..4 {
            let mut col_sum = eps;
            for r in 0..4 {
                col_sum += mat[r * 4 + c];
            }
            for r in 0..4 {
                mat[r * 4 + c] /= col_sum;
            }
        }
    }
    mat
}

fn cpu_dequant_iq4_nl_row(raw: &[u8]) -> Vec<f32> {
    let nblk = raw.len() / IQ4_NL_BLOCK_BYTES;
    let mut out = vec![0.0f32; nblk * IQ4_NL_BLOCK_VALUES];
    for b in 0..nblk {
        let off = b * IQ4_NL_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
        let qs = &raw[off + 2..off + IQ4_NL_BLOCK_BYTES];
        for j in 0..16 {
            let byte = qs[j];
            out[b * 32 + j] = d * f32::from(KVALUES_IQ4_NL[usize::from(byte & 0x0F)]);
            out[b * 32 + j + 16] = d * f32::from(KVALUES_IQ4_NL[usize::from(byte >> 4)]);
        }
    }
    out
}

fn cpu_topk_sorted_f32(scores: &[f32], top_k: usize) -> Vec<i32> {
    let mut pairs: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| (i, if s == 0.0 { 0.0 } else { s }))
        .collect();
    pairs.sort_by(|&(ia, sa), &(ib, sb)| sb.total_cmp(&sa).then_with(|| ia.cmp(&ib)));
    let mut picked: Vec<i32> = pairs
        .into_iter()
        .take(top_k.min(scores.len()))
        .map(|(i, _)| i as i32)
        .collect();
    picked.sort_unstable();
    picked
}

pub(super) fn verify_hybrid_kv_twolevel_dsa_mhc_engram(
    inject_perturbation: bool,
) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 3.0e-3;
    const TOL_REL: f32 = 3.0e-3;

    let mut kernels = required_mla_kernels();
    kernels.extend(required_dsa_kernels());
    kernels.extend(required_ihc_engram_kernels());
    let device = open_device(&kernels)?;
    let mut tracker = ParityTracker::new(inject_perturbation);

    let freq_scale = 1.0f32 / 32.0f32;
    let yarn_cfg = YarnRopeConfig::yarn(
        100_000.0,
        freq_scale,
        1.0,
        yarn_cancel_mscale_attn_factor(freq_scale, 1.0),
        32.0,
        1.0,
        4096,
    );

    // 1. Forward + inverse YaRN RoPE round-trip (FP32 & FP16).
    {
        let tokens = 6usize;
        let num_heads = 8usize;
        let head_dim = 128usize;
        let rotary_dim = 64usize;
        let elems = tokens * num_heads * head_dim;

        let src_f32 = prng_f32(elems, 0xA11CE, 1.5);
        let src_f64: Vec<f64> = src_f32.iter().map(|&v| f64::from(v)).collect();
        let src_buf = device
            .buffer_from_bytes(&f32_bytes(&src_f32))
            .map_err(|e| gpu_err("rope src", e))?;
        let fwd_buf = device
            .buffer(elems * 4)
            .map_err(|e| gpu_err("rope fwd", e))?;
        let inv_buf = device
            .buffer(elems * 4)
            .map_err(|e| gpu_err("rope inv", e))?;

        let explicit_pos = vec![0i32, 2, 128, 256, 600, 4098];
        let pos_buf = device
            .buffer_from_bytes(&i32_bytes(&explicit_pos))
            .map_err(|e| gpu_err("rope pos", e))?;
        let fwd_shape = TrailingYarnRopeShape::contiguous(
            tokens, num_heads, head_dim, rotary_dim, 0, false, yarn_cfg,
        )
        .map_err(|e| gpu_err("rope fwd shape", e))?;
        let inv_shape = TrailingYarnRopeShape::contiguous(
            tokens, num_heads, head_dim, rotary_dim, 0, true, yarn_cfg,
        )
        .map_err(|e| gpu_err("rope inv shape", e))?;

        let enc = device.encode().map_err(|e| gpu_err("rope enc", e))?;
        encode_rope_trailing_yarn_f32(&enc, fwd_shape, &src_buf, Some(&pos_buf), &fwd_buf)
            .map_err(|e| gpu_err("rope fwd", e))?;
        enc.finish().map_err(|e| gpu_err("rope fin", e))?;
        let mut got_fwd = read_f32_vec(&fwd_buf, elems)?;
        let ref_fwd: Vec<f32> = cpu_rope_trailing_yarn_f64(
            &src_f64,
            tokens,
            num_heads,
            head_dim,
            rotary_dim,
            &explicit_pos,
            yarn_cfg,
            false,
        )
        .into_iter()
        .map(|v| v as f32)
        .collect();
        tracker.record(
            "rope_trailing_yarn_f32_fwd",
            &ref_fwd,
            &mut got_fwd,
            5.0e-4,
            5.0e-4,
        )?;

        let enc = device.encode().map_err(|e| gpu_err("rope rt enc", e))?;
        encode_rope_trailing_yarn_f32(&enc, inv_shape, &fwd_buf, Some(&pos_buf), &fwd_buf)
            .map_err(|e| gpu_err("rope rt", e))?;
        enc.finish().map_err(|e| gpu_err("rope rt fin", e))?;
        let mut got_rt = read_f32_vec(&fwd_buf, elems)?;
        tracker.record(
            "rope_trailing_yarn_f32_roundtrip",
            &src_f32,
            &mut got_rt,
            2.0e-5,
            2.0e-5,
        )?;

        let src_f16: Vec<u16> = src_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
        let src_f16_f64: Vec<f64> = src_f16.iter().map(|&h| f16_to_f64(h)).collect();
        let src_h_buf = device
            .buffer_from_bytes(&u16_bytes(&src_f16))
            .map_err(|e| gpu_err("rope h src", e))?;
        let dst_h_buf = device
            .buffer(elems * 2)
            .map_err(|e| gpu_err("rope h dst", e))?;
        let enc = device.encode().map_err(|e| gpu_err("rope h enc", e))?;
        encode_rope_trailing_yarn_f16(&enc, fwd_shape, &src_h_buf, Some(&pos_buf), &dst_h_buf)
            .map_err(|e| gpu_err("rope h", e))?;
        enc.finish().map_err(|e| gpu_err("rope h fin", e))?;
        let mut got_h: Vec<f32> = read_u16_vec(&dst_h_buf, elems)?
            .into_iter()
            .map(f16_to_f32)
            .collect();
        let ref_h: Vec<f32> = cpu_rope_trailing_yarn_f64(
            &src_f16_f64,
            tokens,
            num_heads,
            head_dim,
            rotary_dim,
            &explicit_pos,
            yarn_cfg,
            false,
        )
        .into_iter()
        .map(|v| v as f32)
        .collect();
        tracker.record(
            "rope_trailing_yarn_f16_fwd",
            &ref_h,
            &mut got_h,
            3.0e-3,
            3.0e-3,
        )?;

        // Inline negative control: applying forward twice != identity.
        let enc = device.encode().map_err(|e| gpu_err("rope neg enc", e))?;
        encode_rope_trailing_yarn_f32(&enc, fwd_shape, &src_buf, Some(&pos_buf), &fwd_buf)
            .map_err(|e| gpu_err("rope neg1", e))?;
        encode_rope_trailing_yarn_f32(&enc, fwd_shape, &fwd_buf, Some(&pos_buf), &inv_buf)
            .map_err(|e| gpu_err("rope neg2", e))?;
        enc.finish().map_err(|e| gpu_err("rope neg fin", e))?;
        let mut got_bad = read_f32_vec(&inv_buf, elems)?;
        if check_parity(
            "rope_fwd_twice",
            &src_f32,
            &mut got_bad,
            1.0e-3,
            1.0e-3,
            false,
        )
        .is_ok()
        {
            return Err("forward(forward(x)) YaRN RoPE unexpectedly matched x".to_owned());
        }
    }

    // 2. Ratio-2 gated KV compression + incremental odd-token carry.
    {
        let head_dim = 512usize;
        let rotary_dim = 64usize;
        let comp_row_stride = head_dim + 128;
        let total_tokens = 8usize;
        let eps = 1.0e-20f32;

        let raw_all = prng_f32(total_tokens * head_dim, 0xC0DE1, 1.2);
        let gate_all = prng_f32(total_tokens * head_dim, 0xC0DE2, 3.0);
        let norm_w = prng_f32(head_dim, 0xC0DE3, 1.0);
        let norm_w_buf = device
            .buffer_from_bytes(&f32_bytes(&norm_w))
            .map_err(|e| gpu_err("comp nw", e))?;

        let (ref_normed, ref_roped) = cpu_kv_compress_pool2_f64(
            &raw_all,
            &gate_all,
            &norm_w,
            total_tokens,
            head_dim,
            rotary_dim,
            0,
            f64::from(eps),
            yarn_cfg,
        );

        let chunks = [1usize, 1, 3, 2, 1];
        let carry_kv_buf = device.buffer(head_dim * 4).map_err(|e| gpu_err("ckv", e))?;
        let carry_score_buf = device.buffer(head_dim * 4).map_err(|e| gpu_err("csc", e))?;
        let carry_kv_f16_buf = device
            .buffer(head_dim * 4)
            .map_err(|e| gpu_err("ckv16", e))?;
        let carry_score_f16_buf = device
            .buffer(head_dim * 4)
            .map_err(|e| gpu_err("csc16", e))?;
        let comp_kv_f32_buf = device
            .buffer(4 * comp_row_stride * 4)
            .map_err(|e| gpu_err("ckv32", e))?;
        let comp_kv_f16_buf = device
            .buffer(4 * comp_row_stride * 2)
            .map_err(|e| gpu_err("ckv16 out", e))?;

        let mut collected_normed = Vec::new();
        let mut tok_cursor = 0usize;
        let mut pair_cursor = 0usize;
        let mut has_carry = false;

        for &chunk_len in &chunks {
            let raw_slice = &raw_all[tok_cursor * head_dim..(tok_cursor + chunk_len) * head_dim];
            let gate_slice = &gate_all[tok_cursor * head_dim..(tok_cursor + chunk_len) * head_dim];
            let raw_buf = device
                .buffer_from_bytes(&f32_bytes(raw_slice))
                .map_err(|e| gpu_err("chunk raw", e))?;
            let gate_buf = device
                .buffer_from_bytes(&f32_bytes(gate_slice))
                .map_err(|e| gpu_err("chunk gate", e))?;
            let shape = KvCompressPool2Shape::new(
                chunk_len,
                head_dim,
                rotary_dim,
                has_carry,
                pair_cursor * 2,
                pair_cursor,
                comp_row_stride,
                eps,
                yarn_cfg,
            )
            .map_err(|e| gpu_err("comp shape", e))?;
            let npairs = shape.num_pairs();
            let normed_out = device
                .buffer(npairs.max(1) * head_dim * 4)
                .map_err(|e| gpu_err("normed out", e))?;
            let normed_out_f16 = device
                .buffer(npairs.max(1) * head_dim * 4)
                .map_err(|e| gpu_err("normed out f16", e))?;

            let enc = device.encode().map_err(|e| gpu_err("comp enc", e))?;
            encode_kv_compress_gated_pool2(
                &enc,
                shape,
                &raw_buf,
                &gate_buf,
                &carry_kv_buf,
                &carry_score_buf,
                &norm_w_buf,
                &normed_out,
                Some((&comp_kv_f32_buf, HybridKvDtype::F32)),
            )
            .map_err(|e| gpu_err("comp f32", e))?;
            encode_kv_compress_gated_pool2(
                &enc,
                shape,
                &raw_buf,
                &gate_buf,
                &carry_kv_f16_buf,
                &carry_score_f16_buf,
                &norm_w_buf,
                &normed_out_f16,
                Some((&comp_kv_f16_buf, HybridKvDtype::F16)),
            )
            .map_err(|e| gpu_err("comp f16", e))?;
            enc.finish().map_err(|e| gpu_err("comp fin", e))?;

            if npairs > 0 {
                collected_normed.extend_from_slice(&read_f32_vec(&normed_out, npairs * head_dim)?);
            }
            has_carry = shape.has_tail_carry();
            pair_cursor += npairs;
            tok_cursor += chunk_len;
        }

        let want_normed: Vec<f32> = ref_normed.iter().map(|&v| v as f32).collect();
        tracker.record(
            "kv_compress_gated_pool2_normed",
            &want_normed,
            &mut collected_normed,
            2.0e-5,
            2.0e-5,
        )?;

        let kv_f32_all = read_f32_vec(&comp_kv_f32_buf, 4 * comp_row_stride)?;
        let kv_f16_all = read_u16_vec(&comp_kv_f16_buf, 4 * comp_row_stride)?;
        let mut got_roped_f32 = Vec::with_capacity(4 * head_dim);
        let mut got_roped_f16 = Vec::with_capacity(4 * head_dim);
        for j in 0..4 {
            got_roped_f32.extend_from_slice(
                &kv_f32_all[j * comp_row_stride..j * comp_row_stride + head_dim],
            );
            for &h in &kv_f16_all[j * comp_row_stride..j * comp_row_stride + head_dim] {
                got_roped_f16.push(f16_to_f32(h));
            }
        }
        let want_roped: Vec<f32> = ref_roped.iter().map(|&v| v as f32).collect();
        tracker.record(
            "kv_compress_gated_pool2_roped_f32",
            &want_roped,
            &mut got_roped_f32,
            2.0e-5,
            2.0e-5,
        )?;
        tracker.record(
            "kv_compress_gated_pool2_roped_f16",
            &want_roped,
            &mut got_roped_f16,
            3.0e-3,
            3.0e-3,
        )?;
    }

    // 3. Simultaneous SWA-128 + compressed KV + FP32 `attn_sinks` + grouped linear + transpose.
    {
        let num_heads = 16usize;
        let head_dim = 256usize;
        let rotary_dim = 64usize;
        let sliding_window = 128usize;
        let raw_ring_capacity = 128usize;
        let comp_row_stride = head_dim + 128;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let max_pos = 620usize;
        let max_comp_r1 = max_pos + 1;
        let max_comp_r2 = max_pos.div_ceil(2);

        let raw_full_f32 = prng_f32((max_pos + 1) * head_dim, 0xBEEF1, 0.7);
        let comp_r2_f32 = prng_f32(max_comp_r2 * comp_row_stride, 0xBEEF2, 0.7);
        let comp_r1_f32 = prng_f32(max_comp_r1 * comp_row_stride, 0xBEEF3, 0.7);
        let comp_r2_f64: Vec<f64> = comp_r2_f32.iter().map(|&v| f64::from(v)).collect();
        let comp_r1_f64: Vec<f64> = comp_r1_f32.iter().map(|&v| f64::from(v)).collect();
        let comp_r2_f16: Vec<u16> = comp_r2_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
        let comp_r2_f16_f64: Vec<f64> = comp_r2_f16.iter().map(|&h| f16_to_f64(h)).collect();

        let comp_r2_buf = device
            .buffer_from_bytes(&f32_bytes(&comp_r2_f32))
            .map_err(|e| gpu_err("cr2", e))?;
        let comp_r1_buf = device
            .buffer_from_bytes(&f32_bytes(&comp_r1_f32))
            .map_err(|e| gpu_err("cr1", e))?;
        let comp_r2_f16_buf = device
            .buffer_from_bytes(&u16_bytes(&comp_r2_f16))
            .map_err(|e| gpu_err("cr2 16", e))?;
        let sinks = prng_f32(num_heads, 0xBEEF4, 2.0);
        let sinks_buf = device
            .buffer_from_bytes(&f32_bytes(&sinks))
            .map_err(|e| gpu_err("sinks", e))?;

        for &pos in &[0usize, 127, 128, 600] {
            let mut ring_f32 = vec![0.0f32; raw_ring_capacity * head_dim];
            let raw_start = (pos + 1).saturating_sub(sliding_window);
            for p in raw_start..=pos {
                let slot = p % raw_ring_capacity;
                ring_f32[slot * head_dim..(slot + 1) * head_dim]
                    .copy_from_slice(&raw_full_f32[p * head_dim..(p + 1) * head_dim]);
            }
            let ring_f64: Vec<f64> = ring_f32.iter().map(|&v| f64::from(v)).collect();
            let ring_f16: Vec<u16> = ring_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
            let ring_f16_f64: Vec<f64> = ring_f16.iter().map(|&h| f16_to_f64(h)).collect();

            let ring_buf = device
                .buffer_from_bytes(&f32_bytes(&ring_f32))
                .map_err(|e| gpu_err("ring", e))?;
            let ring_f16_buf = device
                .buffer_from_bytes(&u16_bytes(&ring_f16))
                .map_err(|e| gpu_err("ring 16", e))?;
            let q_f32 = prng_f32(num_heads * head_dim, 0x1000 + pos as u64, 0.8);
            let q_buf = device
                .buffer_from_bytes(&f32_bytes(&q_f32))
                .map_err(|e| gpu_err("q", e))?;
            let out_buf = device
                .buffer(num_heads * head_dim * 4)
                .map_err(|e| gpu_err("out", e))?;
            let derope_buf = device
                .buffer(num_heads * head_dim * 4)
                .map_err(|e| gpu_err("derope", e))?;

            let shape = HybridKvAttnShape::new(
                1,
                num_heads,
                head_dim,
                pos,
                sliding_window,
                raw_ring_capacity,
                head_dim,
                scale,
            )
            .map_err(|e| gpu_err("hybrid shape", e))?;

            // SwaOnly
            let enc = device.encode().map_err(|e| gpu_err("swa enc", e))?;
            encode_hybrid_kv_attn(
                &enc,
                shape,
                HybridKvDtype::F32,
                HybridKvAttnMode::SwaOnly,
                &q_buf,
                &ring_buf,
                &sinks_buf,
                None,
                &out_buf,
            )
            .map_err(|e| gpu_err("swa", e))?;
            enc.finish().map_err(|e| gpu_err("swa fin", e))?;
            let mut got_swa = read_f32_vec(&out_buf, num_heads * head_dim)?;
            let ref_swa: Vec<f32> = cpu_hybrid_kv_attn_f64(
                &q_f32,
                &ring_f64,
                raw_ring_capacity,
                head_dim,
                None,
                None,
                &sinks,
                &[pos as i32],
                num_heads,
                head_dim,
                sliding_window,
                f64::from(scale),
            )
            .into_iter()
            .map(|v| v as f32)
            .collect();
            tracker.record(
                &format!("hybrid_kv_swa_only(pos={pos})"),
                &ref_swa,
                &mut got_swa,
                2.0e-5,
                2.0e-5,
            )?;

            // SwaPlusDenseComp (r=2, F32 & F16 KV) + post-MHA inverse-RoPE
            let derope_shape = TrailingYarnRopeShape::contiguous(
                1, num_heads, head_dim, rotary_dim, pos, true, yarn_cfg,
            )
            .map_err(|e| gpu_err("derope shape", e))?;
            let enc = device.encode().map_err(|e| gpu_err("dense enc", e))?;
            encode_hybrid_kv_attn(
                &enc,
                shape,
                HybridKvDtype::F32,
                HybridKvAttnMode::SwaPlusDenseComp {
                    comp_kv: &comp_r2_buf,
                    compress_ratio: 2,
                    comp_capacity: max_comp_r2,
                    comp_row_stride,
                },
                &q_buf,
                &ring_buf,
                &sinks_buf,
                None,
                &out_buf,
            )
            .map_err(|e| gpu_err("dense", e))?;
            encode_rope_trailing_yarn_f32(&enc, derope_shape, &out_buf, None, &derope_buf)
                .map_err(|e| gpu_err("derope", e))?;
            enc.finish().map_err(|e| gpu_err("dense fin", e))?;
            let mut got_r2 = read_f32_vec(&derope_buf, num_heads * head_dim)?;
            let ref_r2_mha = cpu_hybrid_kv_attn_f64(
                &q_f32,
                &ring_f64,
                raw_ring_capacity,
                head_dim,
                Some((&comp_r2_f64, 2, comp_row_stride)),
                None,
                &sinks,
                &[pos as i32],
                num_heads,
                head_dim,
                sliding_window,
                f64::from(scale),
            );
            let ref_r2: Vec<f32> = cpu_rope_trailing_yarn_f64(
                &ref_r2_mha,
                1,
                num_heads,
                head_dim,
                rotary_dim,
                &[pos as i32],
                yarn_cfg,
                true,
            )
            .into_iter()
            .map(|v| v as f32)
            .collect();
            tracker.record(
                &format!("hybrid_kv_dense_comp_f32(pos={pos})"),
                &ref_r2,
                &mut got_r2,
                2.0e-5,
                2.0e-5,
            )?;

            let enc = device.encode().map_err(|e| gpu_err("dense16 enc", e))?;
            encode_hybrid_kv_attn(
                &enc,
                shape,
                HybridKvDtype::F16,
                HybridKvAttnMode::SwaPlusDenseComp {
                    comp_kv: &comp_r2_f16_buf,
                    compress_ratio: 2,
                    comp_capacity: max_comp_r2,
                    comp_row_stride,
                },
                &q_buf,
                &ring_f16_buf,
                &sinks_buf,
                None,
                &out_buf,
            )
            .map_err(|e| gpu_err("dense16", e))?;
            enc.finish().map_err(|e| gpu_err("dense16 fin", e))?;
            let mut got_r2_16 = read_f32_vec(&out_buf, num_heads * head_dim)?;
            let ref_r2_16: Vec<f32> = cpu_hybrid_kv_attn_f64(
                &q_f32,
                &ring_f16_f64,
                raw_ring_capacity,
                head_dim,
                Some((&comp_r2_f16_f64, 2, comp_row_stride)),
                None,
                &sinks,
                &[pos as i32],
                num_heads,
                head_dim,
                sliding_window,
                f64::from(scale),
            )
            .into_iter()
            .map(|v| v as f32)
            .collect();
            tracker.record(
                &format!("hybrid_kv_dense_comp_f16(pos={pos})"),
                &ref_r2_16,
                &mut got_r2_16,
                2.0e-5,
                2.0e-5,
            )?;

            // SwaPlusSparseComp (r=1, top-512)
            let n_vis = pos + 1;
            let top_k = 512usize;
            let k_sel = n_vis.min(top_k);
            let mut sel_indices = vec![-1i32; top_k];
            if n_vis <= top_k {
                for (i, dst) in sel_indices.iter_mut().enumerate().take(n_vis) {
                    *dst = i as i32;
                }
            } else {
                for (i, dst) in sel_indices.iter_mut().enumerate().take(top_k) {
                    *dst = ((i * n_vis) / top_k) as i32;
                }
            }
            let sel_counts = vec![k_sel as i32];
            let sel_idx_buf = device
                .buffer_from_bytes(&i32_bytes(&sel_indices))
                .map_err(|e| gpu_err("sel idx", e))?;
            let sel_cnt_buf = device
                .buffer_from_bytes(&i32_bytes(&sel_counts))
                .map_err(|e| gpu_err("sel cnt", e))?;

            let enc = device.encode().map_err(|e| gpu_err("sparse enc", e))?;
            encode_hybrid_kv_attn(
                &enc,
                shape,
                HybridKvDtype::F32,
                HybridKvAttnMode::SwaPlusSparseComp {
                    comp_kv: &comp_r1_buf,
                    compress_ratio: 1,
                    comp_capacity: max_comp_r1,
                    comp_row_stride,
                    sel_indices: &sel_idx_buf,
                    sel_counts: &sel_cnt_buf,
                    sel_stride: top_k,
                },
                &q_buf,
                &ring_buf,
                &sinks_buf,
                None,
                &out_buf,
            )
            .map_err(|e| gpu_err("sparse", e))?;
            enc.finish().map_err(|e| gpu_err("sparse fin", e))?;
            let mut got_r1 = read_f32_vec(&out_buf, num_heads * head_dim)?;
            let ref_r1: Vec<f32> = cpu_hybrid_kv_attn_f64(
                &q_f32,
                &ring_f64,
                raw_ring_capacity,
                head_dim,
                Some((&comp_r1_f64, 1, comp_row_stride)),
                Some((&sel_indices, &sel_counts, top_k)),
                &sinks,
                &[pos as i32],
                num_heads,
                head_dim,
                sliding_window,
                f64::from(scale),
            )
            .into_iter()
            .map(|v| v as f32)
            .collect();
            tracker.record(
                &format!("hybrid_kv_sparse_comp(pos={pos})"),
                &ref_r1,
                &mut got_r1,
                2.0e-5,
                2.0e-5,
            )?;
        }

        // Batched M = 16 crossing SWA-128 + grouped linear + [T, G, D] transpose round-trip.
        let m_batch = 16usize;
        let p0_batch = 120usize;
        let raw_full_f64: Vec<f64> = raw_full_f32.iter().map(|&v| f64::from(v)).collect();
        let raw_linear_buf = device
            .buffer_from_bytes(&f32_bytes(&raw_full_f32))
            .map_err(|e| gpu_err("raw lin", e))?;
        let q_batch = prng_f32(m_batch * num_heads * head_dim, 0xB16, 0.8);
        let q_batch_buf = device
            .buffer_from_bytes(&f32_bytes(&q_batch))
            .map_err(|e| gpu_err("qb", e))?;
        let out_batch_buf = device
            .buffer(m_batch * num_heads * head_dim * 4)
            .map_err(|e| gpu_err("ob", e))?;
        let derope_batch_buf = device
            .buffer(m_batch * num_heads * head_dim * 4)
            .map_err(|e| gpu_err("db", e))?;
        let batch_pos: Vec<i32> = (0..m_batch).map(|t| (p0_batch + t) as i32).collect();

        let batch_shape = HybridKvAttnShape::new(
            m_batch,
            num_heads,
            head_dim,
            p0_batch,
            sliding_window,
            0,
            head_dim,
            scale,
        )
        .map_err(|e| gpu_err("bshape", e))?;
        let derope_batch_shape = TrailingYarnRopeShape::contiguous(
            m_batch, num_heads, head_dim, rotary_dim, p0_batch, true, yarn_cfg,
        )
        .map_err(|e| gpu_err("dbshape", e))?;

        let enc = device.encode().map_err(|e| gpu_err("benc", e))?;
        encode_hybrid_kv_attn(
            &enc,
            batch_shape,
            HybridKvDtype::F32,
            HybridKvAttnMode::SwaPlusDenseComp {
                comp_kv: &comp_r2_buf,
                compress_ratio: 2,
                comp_capacity: max_comp_r2,
                comp_row_stride,
            },
            &q_batch_buf,
            &raw_linear_buf,
            &sinks_buf,
            None,
            &out_batch_buf,
        )
        .map_err(|e| gpu_err("bhybrid", e))?;
        encode_rope_trailing_yarn_f32(
            &enc,
            derope_batch_shape,
            &out_batch_buf,
            None,
            &derope_batch_buf,
        )
        .map_err(|e| gpu_err("bderope", e))?;
        enc.finish().map_err(|e| gpu_err("bfin", e))?;

        let mut got_batch = read_f32_vec(&derope_batch_buf, m_batch * num_heads * head_dim)?;
        let ref_batch_mha = cpu_hybrid_kv_attn_f64(
            &q_batch,
            &raw_full_f64,
            0,
            head_dim,
            Some((&comp_r2_f64, 2, comp_row_stride)),
            None,
            &sinks,
            &batch_pos,
            num_heads,
            head_dim,
            sliding_window,
            f64::from(scale),
        );
        let ref_batch_derope: Vec<f32> = cpu_rope_trailing_yarn_f64(
            &ref_batch_mha,
            m_batch,
            num_heads,
            head_dim,
            rotary_dim,
            &batch_pos,
            yarn_cfg,
            true,
        )
        .into_iter()
        .map(|v| v as f32)
        .collect();
        tracker.record(
            "hybrid_kv_batched16_derope",
            &ref_batch_derope,
            &mut got_batch,
            2.0e-5,
            2.0e-5,
        )?;

        // Inline negative control: omitting attn_sinks (-inf) must shift output.
        let no_sinks = vec![f32::NEG_INFINITY; num_heads];
        let no_sinks_buf = device
            .buffer_from_bytes(&f32_bytes(&no_sinks))
            .map_err(|e| gpu_err("nosink", e))?;
        let enc = device.encode().map_err(|e| gpu_err("nosink enc", e))?;
        encode_hybrid_kv_attn(
            &enc,
            batch_shape,
            HybridKvDtype::F32,
            HybridKvAttnMode::SwaPlusDenseComp {
                comp_kv: &comp_r2_buf,
                compress_ratio: 2,
                comp_capacity: max_comp_r2,
                comp_row_stride,
            },
            &q_batch_buf,
            &raw_linear_buf,
            &no_sinks_buf,
            None,
            &out_batch_buf,
        )
        .map_err(|e| gpu_err("nosink call", e))?;
        enc.finish().map_err(|e| gpu_err("nosink fin", e))?;
        let mut got_nosink = read_f32_vec(&out_batch_buf, m_batch * num_heads * head_dim)?;
        let ref_batch_mha_f32: Vec<f32> = ref_batch_mha.iter().map(|&v| v as f32).collect();
        if check_parity(
            "hybrid_kv_no_sinks",
            &ref_batch_mha_f32,
            &mut got_nosink,
            1.0e-4,
            1.0e-4,
            false,
        )
        .is_ok()
        {
            return Err(
                "disabling attn_sinks (-inf) unexpectedly matched sink-enabled output".to_owned(),
            );
        }

        // Grouped linear (F32 / F16 / BF16) + [T, G, D] <-> [G, T, D] transpose.
        let o_groups = 8usize;
        let group_in_dim = (num_heads * head_dim) / o_groups;
        let o_lora_rank = 64usize;
        let gl_shape = GroupedLinearShape::new(m_batch, o_groups, group_in_dim, o_lora_rank)
            .map_err(|e| gpu_err("gl shape", e))?;
        let w_f32 = prng_f32(o_groups * o_lora_rank * group_in_dim, 0x6700, 0.15);
        let w_f16: Vec<u16> = w_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();

        let w_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&w_f32))
            .map_err(|e| gpu_err("wf32", e))?;
        let w_f16_buf = device
            .buffer_from_bytes(&u16_bytes(&w_f16))
            .map_err(|e| gpu_err("wf16", e))?;
        let w_bf16_buf = device
            .buffer_from_bytes(&u16_bytes(&w_bf16))
            .map_err(|e| gpu_err("wbf16", e))?;
        let out_gl_f32 = device
            .buffer(m_batch * o_groups * o_lora_rank * 4)
            .map_err(|e| gpu_err("og32", e))?;
        let out_gl_f16 = device
            .buffer(m_batch * o_groups * o_lora_rank * 4)
            .map_err(|e| gpu_err("og16", e))?;
        let out_gl_bf16 = device
            .buffer(m_batch * o_groups * o_lora_rank * 4)
            .map_err(|e| gpu_err("ogb", e))?;
        let gtd_buf = device
            .buffer(m_batch * o_groups * group_in_dim * 4)
            .map_err(|e| gpu_err("gtd", e))?;
        let tgd_rt_buf = device
            .buffer(m_batch * o_groups * group_in_dim * 4)
            .map_err(|e| gpu_err("tgd", e))?;

        let enc = device.encode().map_err(|e| gpu_err("gl enc", e))?;
        encode_grouped_linear(
            &enc,
            gl_shape,
            GroupedLinearWeightDtype::F32,
            &derope_batch_buf,
            &w_f32_buf,
            &out_gl_f32,
        )
        .map_err(|e| gpu_err("gl32", e))?;
        encode_grouped_linear(
            &enc,
            gl_shape,
            GroupedLinearWeightDtype::F16,
            &derope_batch_buf,
            &w_f16_buf,
            &out_gl_f16,
        )
        .map_err(|e| gpu_err("gl16", e))?;
        encode_grouped_linear(
            &enc,
            gl_shape,
            GroupedLinearWeightDtype::Bf16,
            &derope_batch_buf,
            &w_bf16_buf,
            &out_gl_bf16,
        )
        .map_err(|e| gpu_err("glb", e))?;
        encode_transpose_tgd_to_gtd_f32(
            &enc,
            m_batch,
            o_groups,
            group_in_dim,
            &derope_batch_buf,
            &gtd_buf,
        )
        .map_err(|e| gpu_err("tgd2gtd", e))?;
        encode_transpose_gtd_to_tgd_f32(
            &enc,
            m_batch,
            o_groups,
            group_in_dim,
            &gtd_buf,
            &tgd_rt_buf,
        )
        .map_err(|e| gpu_err("gtd2tgd", e))?;
        enc.finish().map_err(|e| gpu_err("gl fin", e))?;

        let ref_gl = |w_vals: &[f64]| -> Vec<f32> {
            let mut out = vec![0.0f32; m_batch * o_groups * o_lora_rank];
            for t in 0..m_batch {
                for g in 0..o_groups {
                    for o in 0..o_lora_rank {
                        let mut sum = 0.0f64;
                        for k in 0..group_in_dim {
                            let xv = f64::from(got_batch[(t * o_groups + g) * group_in_dim + k]);
                            sum += xv * w_vals[(g * o_lora_rank + o) * group_in_dim + k];
                        }
                        out[(t * o_groups + g) * o_lora_rank + o] = sum as f32;
                    }
                }
            }
            out
        };
        let w_f32_f64: Vec<f64> = w_f32.iter().map(|&v| f64::from(v)).collect();
        let w_f16_f64: Vec<f64> = w_f16.iter().map(|&h| f16_to_f64(h)).collect();
        let w_bf16_f64: Vec<f64> = w_bf16.iter().map(|&b| bf16_to_f64(b)).collect();
        let mut got_g32 = read_f32_vec(&out_gl_f32, m_batch * o_groups * o_lora_rank)?;
        let mut got_g16 = read_f32_vec(&out_gl_f16, m_batch * o_groups * o_lora_rank)?;
        let mut got_gb = read_f32_vec(&out_gl_bf16, m_batch * o_groups * o_lora_rank)?;
        tracker.record(
            "grouped_linear_f32",
            &ref_gl(&w_f32_f64),
            &mut got_g32,
            1.0e-4,
            1.0e-4,
        )?;
        tracker.record(
            "grouped_linear_f16",
            &ref_gl(&w_f16_f64),
            &mut got_g16,
            1.0e-4,
            1.0e-4,
        )?;
        tracker.record(
            "grouped_linear_bf16",
            &ref_gl(&w_bf16_f64),
            &mut got_gb,
            1.0e-4,
            1.0e-4,
        )?;

        let got_rt = read_f32_vec(&tgd_rt_buf, m_batch * o_groups * group_in_dim)?;
        if got_rt != got_batch {
            return Err(
                "transpose_tgd_to_gtd -> gtd_to_tgd round-trip was not bit-exact".to_owned(),
            );
        }
    }

    // 4. Two-level GPU DSA (`cand_pin = +1e30f` & `-0.0f`/`+0.0f` radix keys).
    {
        let tokens = 4usize;
        let num_heads = 16usize;
        let key_dim = 128usize;
        let block_size = 8usize;
        let top_k_blocks = 80usize;
        let fine_top_k = 512usize;
        let n_comp = 1027usize;
        let max_blocks = n_comp.div_ceil(block_size);
        let ik_col_offset = 512usize;
        let ik_row_stride = ik_col_offset + key_dim;

        let positions = vec![600i32, 800, 1025, 1026];
        let pos_buf = device
            .buffer_from_bytes(&i32_bytes(&positions))
            .map_err(|e| gpu_err("dsa pos", e))?;
        let iq_l20 = prng_f32(tokens * num_heads * key_dim, 0xD5A1, 0.5);
        let iw_l20 = prng_f32(tokens * num_heads, 0xD5A2, 0.3);
        let iq_l24 = prng_f32(tokens * num_heads * key_dim, 0xD5A3, 0.5);
        let iw_l24 = prng_f32(tokens * num_heads, 0xD5A4, 0.3);
        let mut ik_cache_f32 = prng_f32(n_comp * ik_row_stride, 0xD5A5, 0.5);
        for tok_idx in [599usize, 600, 799, 800, 1024, 1025, 1026] {
            for d in 0..key_dim {
                ik_cache_f32[tok_idx * ik_row_stride + ik_col_offset + d] = 0.0;
            }
        }
        let ik_cache_f16: Vec<u16> = ik_cache_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
        let ik_cache_f16_f64: Vec<f64> = ik_cache_f16.iter().map(|&h| f16_to_f64(h)).collect();

        let iq_l20_buf = device
            .buffer_from_bytes(&f32_bytes(&iq_l20))
            .map_err(|e| gpu_err("iq20", e))?;
        let iw_l20_buf = device
            .buffer_from_bytes(&f32_bytes(&iw_l20))
            .map_err(|e| gpu_err("iw20", e))?;
        let iq_l24_buf = device
            .buffer_from_bytes(&f32_bytes(&iq_l24))
            .map_err(|e| gpu_err("iq24", e))?;
        let iw_l24_buf = device
            .buffer_from_bytes(&f32_bytes(&iw_l24))
            .map_err(|e| gpu_err("iw24", e))?;
        let ik_f16_buf = device
            .buffer_from_bytes(&u16_bytes(&ik_cache_f16))
            .map_err(|e| gpu_err("ik16", e))?;

        let scores_l20_buf = device
            .buffer(tokens * n_comp * 4)
            .map_err(|e| gpu_err("sc20", e))?;
        let bscores_buf = device
            .buffer(tokens * max_blocks * 4)
            .map_err(|e| gpu_err("bsc", e))?;
        let cand_blocks_buf = device
            .buffer(tokens * top_k_blocks * 4)
            .map_err(|e| gpu_err("cb", e))?;
        let cand_counts_buf = device.buffer(tokens * 4).map_err(|e| gpu_err("cc", e))?;
        let l20_sel_buf = device
            .buffer(tokens * fine_top_k * 4)
            .map_err(|e| gpu_err("l20s", e))?;
        let l20_cnt_buf = device.buffer(tokens * 4).map_err(|e| gpu_err("l20c", e))?;

        let cand_stride = top_k_blocks * block_size;
        let cand_scores_buf = device
            .buffer(tokens * cand_stride * 4)
            .map_err(|e| gpu_err("csc", e))?;
        let cand_tids_buf = device
            .buffer(tokens * cand_stride * 4)
            .map_err(|e| gpu_err("ctid", e))?;
        let l24_sel_buf = device
            .buffer(tokens * fine_top_k * 4)
            .map_err(|e| gpu_err("l24s", e))?;
        let l24_cnt_buf = device.buffer(tokens * 4).map_err(|e| gpu_err("l24c", e))?;

        let score_shape = DsaTwoLevelScoreShape::new(
            tokens,
            num_heads,
            key_dim,
            0,
            1,
            n_comp,
            ik_row_stride,
            ik_col_offset,
            n_comp,
        )
        .map_err(|e| gpu_err("dsa score shape", e))?;
        let blk_shape = DsaTwoLevelBlockTopkShape::new(
            tokens,
            0,
            1,
            n_comp,
            n_comp,
            block_size,
            top_k_blocks,
            max_blocks,
            top_k_blocks,
        )
        .map_err(|e| gpu_err("dsa blk shape", e))?;
        let fine_shape =
            DsaTwoLevelFineTopkShape::new(tokens, 0, 1, n_comp, n_comp, fine_top_k, fine_top_k)
                .map_err(|e| gpu_err("dsa fine shape", e))?;
        let l24_score_shape = DsaTwoLevelScoreCandShape::new(
            tokens,
            num_heads,
            key_dim,
            0,
            1,
            n_comp,
            ik_row_stride,
            ik_col_offset,
            block_size,
            top_k_blocks,
            top_k_blocks,
            cand_stride,
        )
        .map_err(|e| gpu_err("dsa l24s shape", e))?;
        let l24_sel_shape = DsaTwoLevelSelectCandShape::new(
            tokens,
            block_size,
            cand_stride,
            fine_top_k,
            fine_top_k,
        )
        .map_err(|e| gpu_err("dsa l24sel shape", e))?;

        let enc = device.encode().map_err(|e| gpu_err("dsa enc", e))?;
        encode_dsa_twolevel_score(
            &enc,
            score_shape,
            DsaKeyDtype::F16,
            &iq_l20_buf,
            &iw_l20_buf,
            &ik_f16_buf,
            Some(&pos_buf),
            &scores_l20_buf,
        )
        .map_err(|e| gpu_err("dsa s1", e))?;
        encode_dsa_twolevel_block_topk(
            &enc,
            blk_shape,
            &scores_l20_buf,
            Some(&pos_buf),
            &bscores_buf,
            &cand_blocks_buf,
            &cand_counts_buf,
        )
        .map_err(|e| gpu_err("dsa bt", e))?;
        encode_dsa_twolevel_fine_topk(
            &enc,
            fine_shape,
            &scores_l20_buf,
            Some(&pos_buf),
            &l20_sel_buf,
            &l20_cnt_buf,
        )
        .map_err(|e| gpu_err("dsa ft", e))?;
        encode_dsa_twolevel_score_candidates(
            &enc,
            l24_score_shape,
            DsaKeyDtype::F16,
            &iq_l24_buf,
            &iw_l24_buf,
            &ik_f16_buf,
            &cand_blocks_buf,
            &cand_counts_buf,
            Some(&pos_buf),
            &cand_scores_buf,
            &cand_tids_buf,
        )
        .map_err(|e| gpu_err("dsa sc2", e))?;
        encode_dsa_twolevel_select_candidates(
            &enc,
            l24_sel_shape,
            &cand_scores_buf,
            &cand_tids_buf,
            &cand_counts_buf,
            &l24_sel_buf,
            &l24_cnt_buf,
        )
        .map_err(|e| gpu_err("dsa sel2", e))?;
        enc.finish().map_err(|e| gpu_err("dsa fin", e))?;

        let got_scores_l20 = read_f32_vec(&scores_l20_buf, tokens * n_comp)?;
        let got_bscores = read_f32_vec(&bscores_buf, tokens * max_blocks)?;
        let got_cblocks = read_i32_vec(&cand_blocks_buf, tokens * top_k_blocks)?;
        let got_ccounts = read_i32_vec(&cand_counts_buf, tokens)?;
        let got_l20_sel = read_i32_vec(&l20_sel_buf, tokens * fine_top_k)?;
        let got_l20_cnt = read_i32_vec(&l20_cnt_buf, tokens)?;
        let got_l24_sel = read_i32_vec(&l24_sel_buf, tokens * fine_top_k)?;
        let got_l24_cnt = read_i32_vec(&l24_cnt_buf, tokens)?;

        for t in 0..tokens {
            let n_vis = (positions[t] as usize + 1).min(n_comp);
            let n_vis_blk = n_vis.div_ceil(block_size);
            let pin_blk = (n_vis - 1) / block_size;
            let mut want_sc = Vec::with_capacity(n_vis);
            for j in 0..n_vis {
                let mut total = 0.0f64;
                for h in 0..num_heads {
                    let mut dot = 0.0f64;
                    for d in 0..key_dim {
                        dot += f64::from(iq_l20[(t * num_heads + h) * key_dim + d])
                            * ik_cache_f16_f64[j * ik_row_stride + ik_col_offset + d];
                    }
                    total += dot.max(0.0) * f64::from(iw_l20[t * num_heads + h]);
                }
                want_sc.push(total as f32);
            }
            let mut got_sc_vis = got_scores_l20[t * n_comp..t * n_comp + n_vis].to_vec();
            tracker.record(
                &format!("dsa_twolevel_score(t={t})"),
                &want_sc,
                &mut got_sc_vis,
                1.0e-4,
                1.0e-4,
            )?;

            if got_bscores[t * max_blocks + pin_blk] < DEFAULT_DSA_CAND_PIN * 0.5 {
                return Err(format!("dsa cand_pin missing on t={t} block={pin_blk}"));
            }
            let expected_cc = n_vis_blk.min(top_k_blocks);
            if got_ccounts[t] as usize != expected_cc {
                return Err(format!("dsa cand_count mismatch on t={t}"));
            }
            let gpu_cb = &got_cblocks[t * top_k_blocks..t * top_k_blocks + expected_cc];
            if !gpu_cb.contains(&(pin_blk as i32)) {
                return Err(format!(
                    "dsa cand_pin block {pin_blk} missing from cand_blocks"
                ));
            }
            let ref_cb = cpu_topk_sorted_f32(
                &got_bscores[t * max_blocks..t * max_blocks + n_vis_blk],
                top_k_blocks,
            );
            if gpu_cb != ref_cb.as_slice() {
                return Err(format!("dsa cand_blocks mismatch on t={t}"));
            }

            let expected_l20 = n_vis.min(fine_top_k);
            let gpu_l20 = &got_l20_sel[t * fine_top_k..t * fine_top_k + expected_l20];
            let ref_l20 =
                cpu_topk_sorted_f32(&got_scores_l20[t * n_comp..t * n_comp + n_vis], fine_top_k);
            if got_l20_cnt[t] as usize != expected_l20 || gpu_l20 != ref_l20.as_slice() {
                return Err(format!("dsa l20 fine top-K mismatch on t={t}"));
            }

            let mut l24_pairs: Vec<(i32, f32)> = Vec::new();
            for &blk in gpu_cb {
                for u in 0..block_size {
                    let tok_j = (blk as usize) * block_size + u;
                    if tok_j < n_vis {
                        let mut total = 0.0f64;
                        for h in 0..num_heads {
                            let mut dot = 0.0f64;
                            for d in 0..key_dim {
                                dot += f64::from(iq_l24[(t * num_heads + h) * key_dim + d])
                                    * ik_cache_f16_f64[tok_j * ik_row_stride + ik_col_offset + d];
                            }
                            total += dot.max(0.0) * f64::from(iw_l24[t * num_heads + h]);
                        }
                        l24_pairs.push((tok_j as i32, total as f32));
                    }
                }
            }
            l24_pairs.sort_by(|&(ia, sa), &(ib, sb)| {
                let na = if sa == 0.0 { 0.0 } else { sa };
                let nb = if sb == 0.0 { 0.0 } else { sb };
                nb.total_cmp(&na).then_with(|| ia.cmp(&ib))
            });
            let expected_l24 = l24_pairs.len().min(fine_top_k);
            let gpu_l24 = &got_l24_sel[t * fine_top_k..t * fine_top_k + expected_l24];
            let mut ref_l24: Vec<i32> = l24_pairs
                .iter()
                .take(expected_l24)
                .map(|&(id, _)| id)
                .collect();
            ref_l24.sort_unstable();
            if got_l24_cnt[t] as usize != expected_l24 || gpu_l24 != ref_l24.as_slice() {
                return Err(format!("dsa l24 candidate top-K mismatch on t={t}"));
            }
        }

        // `-0.0f` / `+0.0f` radix tie-break safety.
        let n_tie = 600usize;
        let k_tie = 512usize;
        let tie_scores: Vec<f32> = (0..n_tie)
            .map(|i| {
                if i < 100 {
                    10.0 + (i as f32) * 0.01
                } else if i % 2 == 0 {
                    -0.0f32
                } else {
                    0.0f32
                }
            })
            .collect();
        let tie_scores_buf = device
            .buffer_from_bytes(&f32_bytes(&tie_scores))
            .map_err(|e| gpu_err("ts", e))?;
        let tie_sel_buf = device.buffer(k_tie * 4).map_err(|e| gpu_err("tsel", e))?;
        let tie_cnt_buf = device.buffer(4).map_err(|e| gpu_err("tcnt", e))?;
        let tie_shape = DsaTwoLevelFineTopkShape::new(1, n_tie - 1, 1, n_tie, n_tie, k_tie, k_tie)
            .map_err(|e| gpu_err("tshape", e))?;
        let enc = device.encode().map_err(|e| gpu_err("tenc", e))?;
        encode_dsa_twolevel_fine_topk(
            &enc,
            tie_shape,
            &tie_scores_buf,
            None,
            &tie_sel_buf,
            &tie_cnt_buf,
        )
        .map_err(|e| gpu_err("tcall", e))?;
        enc.finish().map_err(|e| gpu_err("tfin", e))?;
        let got_tie = read_i32_vec(&tie_sel_buf, k_tie)?;
        let expected_tie: Vec<i32> = (0..k_tie as i32).collect();
        if got_tie != expected_tie {
            return Err("dsa_twolevel_fine_topk_i32 failed -0.0f/+0.0f tie-break".to_owned());
        }
    }

    // 5. Lagged Sinkhorn-20 4-stream mHC (`hidden_size = 259` non-vec4 & `512` vec4).
    {
        let tokens = 8usize;
        for &h_dim in &[259usize, 512usize] {
            let mut mixes = prng_f32(tokens * 24, 0x4C01 + h_dim as u64, 4.0);
            for t in 0..tokens {
                for (i, slot) in mixes[t * 24 + 8..(t + 1) * 24].iter_mut().enumerate() {
                    *slot = if (t + i) % 2 == 0 { 25.0 } else { -25.0 };
                }
            }
            let scale = vec![0.75f32, 1.15f32, 0.95f32];
            let base = prng_f32(24, 0x4C02, 0.8);

            let mixes_buf = device
                .buffer_from_bytes(&f32_bytes(&mixes))
                .map_err(|e| gpu_err("mx", e))?;
            let scale_buf = device
                .buffer_from_bytes(&f32_bytes(&scale))
                .map_err(|e| gpu_err("sc", e))?;
            let base_buf = device
                .buffer_from_bytes(&f32_bytes(&base))
                .map_err(|e| gpu_err("bs", e))?;
            let pre_buf = device
                .buffer(tokens * 4 * 4)
                .map_err(|e| gpu_err("pre", e))?;
            let post_buf = device
                .buffer(tokens * 4 * 4)
                .map_err(|e| gpu_err("post", e))?;
            let comb_buf = device
                .buffer(tokens * 16 * 4)
                .map_err(|e| gpu_err("comb", e))?;

            let sink_shape = MhcSinkhornShape::new(
                tokens,
                DEFAULT_MHC_SINKHORN_ITERS,
                DEFAULT_MHC_EPS,
                DEFAULT_MHC_MAGNITUDE,
            )
            .map_err(|e| gpu_err("sink shape", e))?;

            let x_init = prng_f32(tokens * IHC_NUM_STREAMS * h_dim, 0x4C03, 1.2);
            let branch = prng_f32(tokens * h_dim, 0x4C04, 1.1);
            let x_buf = device
                .buffer_from_bytes(&f32_bytes(&x_init))
                .map_err(|e| gpu_err("xb", e))?;
            let x_ip_buf = device
                .buffer_from_bytes(&f32_bytes(&x_init))
                .map_err(|e| gpu_err("xip", e))?;
            let x_out_buf = device
                .buffer(tokens * IHC_NUM_STREAMS * h_dim * 4)
                .map_err(|e| gpu_err("xo", e))?;
            let branch_buf = device
                .buffer_from_bytes(&f32_bytes(&branch))
                .map_err(|e| gpu_err("br", e))?;
            let s0_out_buf = device
                .buffer(tokens * h_dim * 4)
                .map_err(|e| gpu_err("s0", e))?;
            let pre_col_buf = device
                .buffer(tokens * h_dim * 4)
                .map_err(|e| gpu_err("pcol", e))?;
            let mean_buf = device
                .buffer(tokens * h_dim * 4)
                .map_err(|e| gpu_err("mn", e))?;

            let enc = device.encode().map_err(|e| gpu_err("mhc enc", e))?;
            encode_mhc_sinkhorn_mixes(
                &enc, sink_shape, &mixes_buf, &scale_buf, &base_buf, &pre_buf, &post_buf, &comb_buf,
            )
            .map_err(|e| gpu_err("mhc sink", e))?;
            encode_mhc_pre_collapse(&enc, tokens, h_dim, &x_buf, None, &s0_out_buf)
                .map_err(|e| gpu_err("mhc s0", e))?;
            encode_mhc_pre_collapse(&enc, tokens, h_dim, &x_buf, Some(&pre_buf), &pre_col_buf)
                .map_err(|e| gpu_err("mhc pre", e))?;
            encode_mhc_stream_mean(&enc, tokens, h_dim, &x_buf, &mean_buf)
                .map_err(|e| gpu_err("mhc mean", e))?;
            encode_mhc_post_combine(
                &enc,
                tokens,
                h_dim,
                &x_buf,
                &branch_buf,
                &post_buf,
                &comb_buf,
                &x_out_buf,
            )
            .map_err(|e| gpu_err("mhc oop", e))?;
            encode_mhc_post_combine(
                &enc,
                tokens,
                h_dim,
                &x_ip_buf,
                &branch_buf,
                &post_buf,
                &comb_buf,
                &x_ip_buf,
            )
            .map_err(|e| gpu_err("mhc ip", e))?;
            enc.finish().map_err(|e| gpu_err("mhc fin", e))?;

            let mut got_pre = read_f32_vec(&pre_buf, tokens * 4)?;
            let mut got_post = read_f32_vec(&post_buf, tokens * 4)?;
            let mut got_comb = read_f32_vec(&comb_buf, tokens * 16)?;
            let mut got_pre_col = read_f32_vec(&pre_col_buf, tokens * h_dim)?;
            let mut got_mean = read_f32_vec(&mean_buf, tokens * h_dim)?;
            let mut got_post_oop = read_f32_vec(&x_out_buf, tokens * 4 * h_dim)?;
            let got_post_ip = read_f32_vec(&x_ip_buf, tokens * 4 * h_dim)?;
            if got_post_oop != got_post_ip {
                return Err(format!(
                    "mhc_post_combine in-place vs out-of-place mismatch (H={h_dim})"
                ));
            }

            let eps64 = f64::from(DEFAULT_MHC_EPS);
            let mag64 = f64::from(DEFAULT_MHC_MAGNITUDE);
            let mut ref_pre = vec![0.0f64; tokens * 4];
            let mut ref_post = vec![0.0f64; tokens * 4];
            let mut ref_comb = vec![0.0f64; tokens * 16];
            for t in 0..tokens {
                for h in 0..4 {
                    ref_pre[t * 4 + h] = sigmoid_f64(
                        f64::from(mixes[t * 24 + h]) * f64::from(scale[0]) + f64::from(base[h]),
                    ) + eps64;
                    ref_post[t * 4 + h] = mag64
                        * sigmoid_f64(
                            f64::from(mixes[t * 24 + 4 + h]) * f64::from(scale[1])
                                + f64::from(base[4 + h]),
                        );
                }
                let mut logits = [0.0f64; 16];
                for i in 0..16 {
                    logits[i] = f64::from(mixes[t * 24 + 8 + i]) * f64::from(scale[2])
                        + f64::from(base[8 + i]);
                }
                let ds = cpu_sinkhorn_f64(&logits, DEFAULT_MHC_SINKHORN_ITERS, eps64);
                ref_comb[t * 16..(t + 1) * 16].copy_from_slice(&ds);
            }
            let want_pre: Vec<f32> = ref_pre.iter().map(|&v| v as f32).collect();
            let want_post: Vec<f32> = ref_post.iter().map(|&v| v as f32).collect();
            let want_comb: Vec<f32> = ref_comb.iter().map(|&v| v as f32).collect();
            tracker.record(
                &format!("mhc_pre(H={h_dim})"),
                &want_pre,
                &mut got_pre,
                1.0e-5,
                1.0e-5,
            )?;
            tracker.record(
                &format!("mhc_post(H={h_dim})"),
                &want_post,
                &mut got_post,
                1.0e-5,
                1.0e-5,
            )?;
            tracker.record(
                &format!("mhc_comb(H={h_dim})"),
                &want_comb,
                &mut got_comb,
                1.0e-5,
                1.0e-5,
            )?;

            let mut want_pre_col = vec![0.0f32; tokens * h_dim];
            let mut want_mean = vec![0.0f32; tokens * h_dim];
            let mut want_post_out = vec![0.0f32; tokens * 4 * h_dim];
            for t in 0..tokens {
                for d in 0..h_dim {
                    let mut ap = 0.0f64;
                    let mut am = 0.0f64;
                    for s in 0..4 {
                        let xv = f64::from(x_init[(t * 4 + s) * h_dim + d]);
                        ap += xv * ref_pre[t * 4 + s];
                        am += xv * 0.25;
                    }
                    want_pre_col[t * h_dim + d] = ap as f32;
                    want_mean[t * h_dim + d] = am as f32;
                    for idst in 0..4 {
                        let mut acc = f64::from(branch[t * h_dim + d]) * ref_post[t * 4 + idst];
                        for isrc in 0..4 {
                            acc += f64::from(x_init[(t * 4 + isrc) * h_dim + d])
                                * ref_comb[t * 16 + isrc * 4 + idst];
                        }
                        want_post_out[(t * 4 + idst) * h_dim + d] = acc as f32;
                    }
                }
            }
            tracker.record(
                &format!("mhc_pre_collapse(H={h_dim})"),
                &want_pre_col,
                &mut got_pre_col,
                1.0e-5,
                1.0e-5,
            )?;
            tracker.record(
                &format!("mhc_stream_mean(H={h_dim})"),
                &want_mean,
                &mut got_mean,
                1.0e-5,
                1.0e-5,
            )?;
            tracker.record(
                &format!("mhc_post_combine(H={h_dim})"),
                &want_post_out,
                &mut got_post_oop,
                1.0e-5,
                1.0e-5,
            )?;
        }
    }

    // 6. 24-head `IQ4_NL` unpack (`[3, 24] x 144 B -> [3, 6144]`) + direct Engram gate.
    {
        let tokens_unpack = 3usize;
        let heads = 24usize;
        let blocks_per_row = 8usize;
        let total_blocks = tokens_unpack * heads * blocks_per_row;
        let prefix_pad_bytes = 6usize;
        let mut raw_bytes = vec![0xAAu8; prefix_pad_bytes + total_blocks * IQ4_NL_BLOCK_BYTES];
        let mut rng = SplitMix64::new(0x0001_0441);
        for b in 0..total_blocks {
            let off = prefix_pad_bytes + b * IQ4_NL_BLOCK_BYTES;
            let d_f32 = (((rng.next_u32() >> 16) as i32 - 32768) as f32) * 1.0e-4;
            raw_bytes[off..off + 2].copy_from_slice(&f32_to_f16_rne(d_f32).to_le_bytes());
            for j in 0..16 {
                let lo = ((b + j) & 0x0F) as u8;
                let hi = ((b * 3 + 15 - j) & 0x0F) as u8;
                raw_bytes[off + 2 + j] = lo | (hi << 4);
            }
        }
        let raw_buf = device
            .buffer_from_bytes(&raw_bytes)
            .map_err(|e| gpu_err("iq4 raw", e))?;
        let total_vals = total_blocks * IQ4_NL_BLOCK_VALUES;
        let out_f32_buf = device
            .buffer(total_vals * 4)
            .map_err(|e| gpu_err("iq4 32", e))?;
        let out_f16_buf = device
            .buffer(total_vals * 2)
            .map_err(|e| gpu_err("iq4 16", e))?;

        let enc = device.encode().map_err(|e| gpu_err("iq4 enc", e))?;
        encode_iq4_nl_unpack_rows(
            &enc,
            total_blocks,
            Iq4NlOutDtype::F32,
            &raw_buf,
            prefix_pad_bytes,
            &out_f32_buf,
        )
        .map_err(|e| gpu_err("iq4 f32", e))?;
        encode_iq4_nl_unpack_rows(
            &enc,
            total_blocks,
            Iq4NlOutDtype::F16,
            &raw_buf,
            prefix_pad_bytes,
            &out_f16_buf,
        )
        .map_err(|e| gpu_err("iq4 f16", e))?;
        enc.finish().map_err(|e| gpu_err("iq4 fin", e))?;

        let want_unpack = cpu_dequant_iq4_nl_row(&raw_bytes[prefix_pad_bytes..]);
        let mut got_unpack_f32 = read_f32_vec(&out_f32_buf, total_vals)?;
        let mut got_unpack_f16: Vec<f32> = read_u16_vec(&out_f16_buf, total_vals)?
            .into_iter()
            .map(f16_to_f32)
            .collect();
        tracker.record(
            "iq4_nl_unpack_f32",
            &want_unpack,
            &mut got_unpack_f32,
            1.0e-6,
            1.0e-6,
        )?;
        tracker.record(
            "iq4_nl_unpack_f16",
            &want_unpack,
            &mut got_unpack_f16,
            2.0e-3,
            2.0e-3,
        )?;

        // Direct Engram gate (`fused_kv` & `separate_kv`, `keep=0.0`, `-0.0f`/`±1e-9`/zero edge cases).
        let tokens = 3usize;
        let h_dim = 512usize;
        let mut x_init = prng_f32(tokens * 4 * h_dim, 0xE961, 1.0);
        let mut kv_fused = prng_f32(tokens * 5 * h_dim, 0xE962, 1.0);
        let mut egate = prng_f32(4 * h_dim, 0xE963, 1.0);
        let keep = vec![1.0f32, 0.0f32, 1.0f32];
        for d in 0..h_dim {
            x_init[2 * 4 * h_dim + d] = 1.0;
            kv_fused[2 * 5 * h_dim + d] = 1.0;
            egate[d] = -0.0f32;
            x_init[(2 * 4 + 1) * h_dim + d] = 1.0;
            kv_fused[2 * 5 * h_dim + h_dim + d] = 1.0;
            egate[h_dim + d] = -1.0e-9f32;
            x_init[(2 * 4 + 2) * h_dim + d] = 1.0;
            kv_fused[2 * 5 * h_dim + 2 * h_dim + d] = 1.0;
            egate[2 * h_dim + d] = 1.0e-9f32;
            x_init[(2 * 4 + 3) * h_dim + d] = 0.0;
            kv_fused[2 * 5 * h_dim + 3 * h_dim + d] = 0.0;
            kv_fused[2 * 5 * h_dim + 4 * h_dim + d] = 10.0;
        }
        let mut key_sep = vec![0.0f32; tokens * 4 * h_dim];
        let mut val_sep = vec![0.0f32; tokens * h_dim];
        for t in 0..tokens {
            key_sep[t * 4 * h_dim..(t + 1) * 4 * h_dim]
                .copy_from_slice(&kv_fused[t * 5 * h_dim..t * 5 * h_dim + 4 * h_dim]);
            val_sep[t * h_dim..(t + 1) * h_dim]
                .copy_from_slice(&kv_fused[t * 5 * h_dim + 4 * h_dim..(t + 1) * 5 * h_dim]);
        }

        let x_fused_buf = device
            .buffer_from_bytes(&f32_bytes(&x_init))
            .map_err(|e| gpu_err("xf", e))?;
        let x_sep_buf = device
            .buffer_from_bytes(&f32_bytes(&x_init))
            .map_err(|e| gpu_err("xs", e))?;
        let kv_fused_buf = device
            .buffer_from_bytes(&f32_bytes(&kv_fused))
            .map_err(|e| gpu_err("kvf", e))?;
        let key_sep_buf = device
            .buffer_from_bytes(&f32_bytes(&key_sep))
            .map_err(|e| gpu_err("ks", e))?;
        let val_sep_buf = device
            .buffer_from_bytes(&f32_bytes(&val_sep))
            .map_err(|e| gpu_err("vs", e))?;
        let egate_buf = device
            .buffer_from_bytes(&f32_bytes(&egate))
            .map_err(|e| gpu_err("eg", e))?;
        let keep_buf = device
            .buffer_from_bytes(&f32_bytes(&keep))
            .map_err(|e| gpu_err("kp", e))?;

        let fused_shape = EngramDirectGateShape::fused_kv(
            tokens,
            h_dim,
            DEFAULT_DIRECT_ENGRAM_RMS_EPS,
            DEFAULT_DIRECT_ENGRAM_GATE_FLOOR,
        )
        .map_err(|e| gpu_err("fshape", e))?;
        let sep_shape = EngramDirectGateShape::separate_kv(
            tokens,
            h_dim,
            DEFAULT_DIRECT_ENGRAM_RMS_EPS,
            DEFAULT_DIRECT_ENGRAM_GATE_FLOOR,
        )
        .map_err(|e| gpu_err("sshape", e))?;

        let enc = device.encode().map_err(|e| gpu_err("eg enc", e))?;
        encode_engram_direct_gate_apply(
            &enc,
            fused_shape,
            &x_fused_buf,
            &kv_fused_buf,
            &kv_fused_buf,
            &egate_buf,
            Some(&keep_buf),
        )
        .map_err(|e| gpu_err("eg fused", e))?;
        encode_engram_direct_gate_apply(
            &enc,
            sep_shape,
            &x_sep_buf,
            &key_sep_buf,
            &val_sep_buf,
            &egate_buf,
            Some(&keep_buf),
        )
        .map_err(|e| gpu_err("eg sep", e))?;
        enc.finish().map_err(|e| gpu_err("eg fin", e))?;

        let mut got_fused = read_f32_vec(&x_fused_buf, tokens * 4 * h_dim)?;
        let got_sep = read_f32_vec(&x_sep_buf, tokens * 4 * h_dim)?;
        if got_fused != got_sep {
            return Err("engram_direct_gate_apply_f32 fused_kv vs separate_kv mismatch".to_owned());
        }
        if got_fused[4 * h_dim..8 * h_dim] != x_init[4 * h_dim..8 * h_dim] {
            return Err("engram_direct_gate_apply_f32 modified keep=0.0 token".to_owned());
        }
        let val_neg_zero = got_fused[2 * 4 * h_dim];
        let val_neg_tiny = got_fused[(2 * 4 + 1) * h_dim];
        let val_pos_tiny = got_fused[(2 * 4 + 2) * h_dim];
        if val_neg_zero.total_cmp(&val_pos_tiny) != Ordering::Equal
            && (val_neg_zero - val_pos_tiny).abs() >= 1.0e-5
        {
            return Err("engram signed-sqrt -0.0f did not match +1e-9".to_owned());
        }
        if val_neg_zero - val_neg_tiny <= 4.0e-3 {
            return Err("engram signed-sqrt -0.0f did not exceed -1e-9".to_owned());
        }

        let mut ref_x = vec![0.0f32; tokens * 4 * h_dim];
        for t in 0..tokens {
            for s in 0..4 {
                let x_slice = &x_init[(t * 4 + s) * h_dim..(t * 4 + s + 1) * h_dim];
                let k_slice = &key_sep[(t * 4 + s) * h_dim..(t * 4 + s + 1) * h_dim];
                let v_slice = &val_sep[t * h_dim..(t + 1) * h_dim];
                let g_slice = &egate[s * h_dim..(s + 1) * h_dim];
                let sx: f64 = x_slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let sk: f64 = k_slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let xi =
                    1.0 / (sx / (h_dim as f64) + f64::from(DEFAULT_DIRECT_ENGRAM_RMS_EPS)).sqrt();
                let ki =
                    1.0 / (sk / (h_dim as f64) + f64::from(DEFAULT_DIRECT_ENGRAM_RMS_EPS)).sqrt();
                let mut dot = 0.0f64;
                for d in 0..h_dim {
                    dot += (f64::from(x_slice[d]) * xi)
                        * f64::from(g_slice[d])
                        * (f64::from(k_slice[d]) * ki);
                }
                dot /= (h_dim as f64).sqrt();
                let mag = dot
                    .abs()
                    .max(f64::from(DEFAULT_DIRECT_ENGRAM_GATE_FLOOR))
                    .sqrt();
                let sgn = if dot < 0.0 { -1.0 } else { 1.0 };
                let gate = sigmoid_f64(mag * sgn) * f64::from(keep[t]);
                for d in 0..h_dim {
                    ref_x[(t * 4 + s) * h_dim + d] =
                        (f64::from(x_slice[d]) + f64::from(v_slice[d]) * gate) as f32;
                }
            }
        }
        tracker.record(
            "engram_direct_gate_apply_f32",
            &ref_x,
            &mut got_fused,
            1.0e-5,
            1.0e-5,
        )?;
    }

    Ok(tracker.finish(TOL_ABS, TOL_REL))
}
