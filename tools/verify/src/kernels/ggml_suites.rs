//! Shipped Metal kernel verification suites and negative controls for:
//! 1. `ggml_dense_linear`: GGML `Q8_0` & `Q5_K` dense linear (`_r1` GEMV, `_r8` skinny,
//!    `_m64` direct HMMA, `N`-paneled `dequant_f16_tiled` -> `f16_matmul_mma_tiled`),
//!    unaligned `N`, `% 4 == 2` row strides (`Q8_0` `K = 288`), non-zero `u64` offsets,
//!    and embedding gather.
//! 2. `ggml_moe_iq_and_router`: GGML 384-expert MoE (`IQ1_S`, `IQ1_M`, `IQ2_XXS`,
//!    `IQ2_XS`, `IQ2_S`) indirect GEMV (`_r16`), grouped HMMA (`bk32_constlut_m64`
//!    asserting `<= 9,216 B` static TG SRAM), `% 4 == 2` `K = 2304` row strides,
//!    `> 4 GiB` / high-32-bit `ulong` offset validation, `PreClampedSwiGlu(10.0)` vs
//!    `ClampedSwiGlu(10.0)`, and `SqrtSoftplus` + `noaux_tc` (`1e-20f`) router parity.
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
    encode_ggml_moe_route_and_plan_4b_small, encode_moe_combine_canonical,
    encode_moe_indirect_gemv_w13_with_epilogue, encode_pre_clamped_swiglu,
    required_ggml_moe_kernels, GgmlMoeFormat, GgmlMoeRouterLaunch, GgmlMoeWeightSlice,
    MoeCombineEpilogue, MoeW13Weights,
};
use metal::nn::moe_pool::MoeStreamWorkspace;
use metal::nn::relpos_prefill::MoeTensorPrefillScratch;
use metal::nn::{
    encode_ggml_dequant_f16_panel, encode_ggml_embed_gather, encode_ggml_f32_to_f16,
    encode_ggml_linear, encode_ggml_linear_f16_metal3, encode_ggml_linear_tensor_f16,
    ggml_panel_cols, required_ggml_embed_kernels, required_ggml_linear_kernels, Buffer, Device,
    GgmlLinearBackend, GgmlLinearScratch, GgmlLinearShape, GgmlTensorTileM, GgmlWeight,
    GgmlWeightFormat, HardwareTier, GGML_LINEAR_TENSOR_KERNELS, GGML_Q5_K_BLOCK_BYTES,
    GGML_Q5_K_BLOCK_ELEMS, GGML_Q8_0_BLOCK_BYTES, GGML_Q8_0_BLOCK_ELEMS, GGML_TILE_COLS,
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
// Suite 1: ggml_dense_linear (Q8_0 & Q5_K linear, dequant, embed)
// ---------------------------------------------------------------------------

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
        GgmlWeightFormat::Q6K
        | GgmlWeightFormat::Q4K
        | GgmlWeightFormat::Iq4Xs
        | GgmlWeightFormat::Iq4Nl
        | GgmlWeightFormat::Iq3S
        | GgmlWeightFormat::Q2_0 => unreachable!("covered in T5 verify expansion"),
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
    let device = open_device(&kernels)?;
    if !device.supports_f16_matmul_mma_tiled() {
        return Err("supports_f16_matmul_mma_tiled must be true cross-family".to_owned());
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

    // 1. Direct `N`-paneled `dequant_f16_tiled` check with non-zero `start_row` & `% 4 == 2` `u64` offset.
    for &(format, total_n, k, byte_offset, start_row, n_panel) in &[
        (
            GgmlWeightFormat::Q8_0,
            256usize,
            288usize,
            1026usize,
            64usize,
            128usize,
        ),
        (
            GgmlWeightFormat::Q5K,
            256usize,
            512usize,
            514usize,
            128usize,
            128usize,
        ),
    ] {
        let raw = match format {
            GgmlWeightFormat::Q8_0 => build_q8_0_bytes(total_n, k, byte_offset, 0xA101),
            GgmlWeightFormat::Q5K => build_q5_k_bytes(total_n, k, byte_offset, 0xA202),
            GgmlWeightFormat::Q6K
            | GgmlWeightFormat::Q4K
            | GgmlWeightFormat::Iq4Xs
            | GgmlWeightFormat::Iq4Nl
            | GgmlWeightFormat::Iq3S
            | GgmlWeightFormat::Q2_0 => unreachable!("covered in T5 verify expansion"),
        };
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

    // 2. Linear regimes across Q8_0 (`K = 288`, `row_stride = 306 B`, `% 4 == 2`) and Q5_K (`K = 512`):
    //    - M = 1 (_r1 GEMV)
    //    - M = 4, 8 (_r8 skinny)
    //    - M = 16 aligned (N = 128) & unaligned (N = 130, N % 64 != 0) (_m64 direct HMMA)
    //    - M = 320 multi-panel N-chunked dequant_f16_tiled -> f16_matmul_mma_tiled + _m64 tail
    let cases: &[(
        GgmlWeightFormat,
        usize,
        usize,
        usize,
        usize,
        GgmlLinearBackend,
    )] = &[
        (
            GgmlWeightFormat::Q8_0,
            1,
            130,
            288,
            1026,
            GgmlLinearBackend::Q8_0GemvR1,
        ),
        (
            GgmlWeightFormat::Q8_0,
            4,
            24,
            288,
            1026,
            GgmlLinearBackend::Q8_0GemvR4,
        ),
        (
            GgmlWeightFormat::Q8_0,
            8,
            130,
            288,
            1026,
            GgmlLinearBackend::Q8_0SkinnyR8,
        ),
        (
            GgmlWeightFormat::Q8_0,
            16,
            128,
            288,
            1026,
            GgmlLinearBackend::Q8_0MatmulM64,
        ),
        (
            GgmlWeightFormat::Q8_0,
            16,
            130,
            288,
            1026,
            GgmlLinearBackend::Q8_0MatmulM64,
        ),
        (
            GgmlWeightFormat::Q8_0,
            31,
            130,
            288,
            1026,
            GgmlLinearBackend::Q8_0MatmulM64,
        ),
        (
            GgmlWeightFormat::Q8_0,
            320,
            288,
            288,
            1026,
            GgmlLinearBackend::Q8_0TiledF16,
        ),
        (
            GgmlWeightFormat::Q5K,
            1,
            130,
            512,
            514,
            GgmlLinearBackend::Q5KGemvR1,
        ),
        (
            GgmlWeightFormat::Q5K,
            4,
            24,
            512,
            514,
            GgmlLinearBackend::Q5KGemvR4,
        ),
        (
            GgmlWeightFormat::Q5K,
            8,
            130,
            512,
            514,
            GgmlLinearBackend::Q5KSkinnyR8,
        ),
        (
            GgmlWeightFormat::Q5K,
            16,
            128,
            512,
            514,
            GgmlLinearBackend::Q5KMatmulM64,
        ),
        (
            GgmlWeightFormat::Q5K,
            16,
            130,
            512,
            514,
            GgmlLinearBackend::Q5KMatmulM64,
        ),
        (
            GgmlWeightFormat::Q5K,
            31,
            130,
            512,
            514,
            GgmlLinearBackend::Q5KMatmulM64,
        ),
        (
            GgmlWeightFormat::Q5K,
            320,
            288,
            512,
            514,
            GgmlLinearBackend::Q5KTiledF16,
        ),
    ];

    for (case_idx, &(format, m, n, k, byte_offset, expected_backend)) in cases.iter().enumerate() {
        let row_bytes = format.row_bytes(k).map_err(|e| gpu_err("row_bytes", e))?;
        if format == GgmlWeightFormat::Q8_0 && k == 288 && row_bytes % 4 != 2 {
            return Err(format!(
                "expected Q8_0 K=288 row_bytes % 4 == 2, got {row_bytes}"
            ));
        }

        let raw_w = match format {
            GgmlWeightFormat::Q8_0 => build_q8_0_bytes(n, k, byte_offset, 0x1000 + case_idx as u64),
            GgmlWeightFormat::Q5K => build_q5_k_bytes(n, k, byte_offset, 0x2000 + case_idx as u64),
            GgmlWeightFormat::Q6K
            | GgmlWeightFormat::Q4K
            | GgmlWeightFormat::Iq4Xs
            | GgmlWeightFormat::Iq4Nl
            | GgmlWeightFormat::Iq3S
            | GgmlWeightFormat::Q2_0 => unreachable!("covered in T5 verify expansion"),
        };
        let x_f32 = prng_f32(m * k, 0x3000 + case_idx as u64, 1.25);

        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x_f32))
            .map_err(|e| gpu_err("x_buf", e))?;
        let w_buf = device
            .buffer_from_bytes(&raw_w)
            .map_err(|e| gpu_err("w_buf", e))?;
        let out_buf = device
            .buffer(m * n * size_of::<f32>())
            .map_err(|e| gpu_err("out_buf", e))?;
        let x_half_buf = if m >= 2 {
            Some(
                device
                    .buffer(m * k * size_of::<u16>())
                    .map_err(|e| gpu_err("x_half", e))?,
            )
        } else {
            None
        };
        // Size scratch to exactly 128 cols so N = 288 forces 2 x 128-col panels + 32-col _m64 tail.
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

        let shape = GgmlLinearShape::new(format, m, n, k).map_err(|e| gpu_err("shape", e))?;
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
            match (format, GgmlTensorTileM::for_rows(m)) {
                (GgmlWeightFormat::Q8_0, GgmlTensorTileM::M16) => GgmlLinearBackend::Q8_0TensorM16,
                (GgmlWeightFormat::Q8_0, GgmlTensorTileM::M32) => GgmlLinearBackend::Q8_0TensorM32,
                (GgmlWeightFormat::Q8_0, GgmlTensorTileM::M64) => GgmlLinearBackend::Q8_0TensorM64,
                (GgmlWeightFormat::Q5K, GgmlTensorTileM::M16) => GgmlLinearBackend::Q5KTensorM16,
                (GgmlWeightFormat::Q5K, GgmlTensorTileM::M32) => GgmlLinearBackend::Q5KTensorM32,
                (GgmlWeightFormat::Q5K, GgmlTensorTileM::M64) => GgmlLinearBackend::Q5KTensorM64,
                (
                    GgmlWeightFormat::Q6K
                    | GgmlWeightFormat::Q4K
                    | GgmlWeightFormat::Iq4Xs
                    | GgmlWeightFormat::Iq4Nl
                    | GgmlWeightFormat::Iq3S
                    | GgmlWeightFormat::Q2_0,
                    _,
                ) => unreachable!("covered in T5 verify expansion"),
            }
        } else {
            expected_backend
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
            encode_ggml_linear_f16_metal3(
                &enc_m3,
                shape,
                x_half_buf.as_ref().expect("x_half allocated for m >= 9"),
                GgmlWeight::new(format, &w_buf, byte_offset as u64),
                &out_m3,
                w_tiled_scratch.as_ref(),
            )
            .map_err(|e| gpu_err("encode_ggml_linear_f16_metal3", e))?;
            enc_m3.finish().map_err(|e| gpu_err("m3 finish", e))?;
            let mut got_m3 = read_f32_vec(&out_m3, m * n)?;
            let got_m4 = read_f32_vec(&out_buf, m * n)?;
            tracker.record(
                &format!("ggml_linear_m4_vs_m3({format:?},M={m},N={n},K={k})"),
                &got_m4,
                &mut got_m3,
                2.0e-3,
                2.0e-3,
            )?;
        }

        let mut got = read_f32_vec(&out_buf, m * n)?;
        let w_rows: Vec<Vec<f64>> = (0..n)
            .map(|c| dequant_ggml_dense_row_f64(format, &raw_w, byte_offset, c, k))
            .collect();
        let mut want_f64 = vec![0.0f32; m * n];
        let mut want_f16_ops = vec![0.0f32; m * n];
        for r in 0..m {
            let x_row = &x_f32[r * k..(r + 1) * k];
            for c in 0..n {
                let mut acc_f64 = 0.0f64;
                let mut acc_f16 = 0.0f64;
                for (&xv, &wv) in x_row.iter().zip(w_rows[c].iter()) {
                    acc_f64 += f64::from(xv) * wv;
                    if m >= 2 {
                        let xh = f16_to_f64(f32_to_f16_rne(xv));
                        let wh = f16_to_f64(f32_to_f16_rne(wv as f32));
                        acc_f16 += xh * wh;
                    }
                }
                want_f64[r * n + c] = acc_f64 as f32;
                want_f16_ops[r * n + c] = if m >= 2 {
                    acc_f16 as f32
                } else {
                    acc_f64 as f32
                };
            }
        }

        if m >= 2 {
            tracker.record(
                &format!("ggml_linear_f16ops({format:?},M={m},N={n},K={k})"),
                &want_f16_ops,
                &mut got,
                3.0e-3,
                3.0e-3,
            )?;
            // Also verify against unrounded FP64 reference envelope.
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

    // 3. Apple10+ Metal 4 `matmul2d` NaN-tail isolation (`0x7E00`), custom `start_row`/
    //    `out_stride`, `w_tiled: None` at `M = 320`, and `> 4 GiB` `u64` offset checks.
    if device.supports_ggml_linear_tensor() {
        for &(format, k, byte_offset, m, n, tile_m) in &[
            (
                GgmlWeightFormat::Q8_0,
                288usize,
                1026usize,
                9usize,
                130usize,
                GgmlTensorTileM::M16,
            ),
            (
                GgmlWeightFormat::Q8_0,
                288usize,
                1026usize,
                31usize,
                73usize,
                GgmlTensorTileM::M32,
            ),
            (
                GgmlWeightFormat::Q5K,
                512usize,
                514usize,
                65usize,
                130usize,
                GgmlTensorTileM::M64,
            ),
        ] {
            let start_row = 19usize;
            let raw_w = match format {
                GgmlWeightFormat::Q8_0 => {
                    build_q8_0_bytes(start_row + n + 5, k, byte_offset, 0x5501)
                }
                GgmlWeightFormat::Q5K => {
                    build_q5_k_bytes(start_row + n + 5, k, byte_offset, 0x5502)
                }
                GgmlWeightFormat::Q6K
                | GgmlWeightFormat::Q4K
                | GgmlWeightFormat::Iq4Xs
                | GgmlWeightFormat::Iq4Nl
                | GgmlWeightFormat::Iq3S
                | GgmlWeightFormat::Q2_0 => unreachable!("covered in T5 verify expansion"),
            };
            let x_f32 = prng_f32(m * k, 0x5503 + m as u64, 1.0);
            let bm = tile_m.tile_rows();
            let padded_m = m.div_ceil(bm) * bm + bm;
            let mut x_half_u16 = vec![0x7E00u16; padded_m * k];
            for (i, &v) in x_f32.iter().enumerate() {
                x_half_u16[i] = f32_to_f16_rne(v);
            }
            let out_stride = n + 17;
            let sentinel = -77_777.5f32;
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
                GgmlLinearShape::new(format, m, n, k).map_err(|e| gpu_err("nan_tail shape", e))?,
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
                .map(|c| dequant_ggml_dense_row_f64(format, &raw_w, byte_offset, start_row + c, k))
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
                        acc +=
                            f16_to_f64(f32_to_f16_rne(xv)) * f16_to_f64(f32_to_f16_rne(wv as f32));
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

        // > 4 GiB u64 offset rejection on small buffer + live execution when max_buffer_length permits.
        let over_4gib: u64 = (1u64 << 32) + 1026;
        let k_big = 288usize;
        let n_big = 66usize;
        let m_big = 16usize;
        let small_w = device.buffer(4096).map_err(|e| gpu_err("small_w", e))?;
        let x_half_big = device
            .buffer(m_big * k_big * size_of::<u16>())
            .map_err(|e| gpu_err("x_half_big", e))?;
        let out_big = device
            .buffer(m_big * n_big * size_of::<f32>())
            .map_err(|e| gpu_err("out_big", e))?;
        let enc = device.encode().map_err(|e| gpu_err("u64_lin enc", e))?;
        if encode_ggml_linear_tensor_f16(
            &enc,
            GgmlLinearShape::new(GgmlWeightFormat::Q8_0, m_big, n_big, k_big)
                .map_err(|e| gpu_err("u64_lin shape", e))?,
            &x_half_big,
            GgmlWeight::new(GgmlWeightFormat::Q8_0, &small_w, over_4gib),
            &out_big,
            0,
            n_big,
            GgmlTensorTileM::M16,
        )
        .is_ok()
        {
            return Err("high-32-bit (>4 GiB) dense GGML offset unexpectedly passed".to_owned());
        }
        enc.finish().map_err(|e| gpu_err("u64_lin fin", e))?;

        let raw_big = build_q8_0_bytes(n_big, k_big, 0, 0x9988);
        let total_len = (over_4gib as usize) + raw_big.len();
        if device.max_buffer_length() >= total_len {
            let x_f32_big = prng_f32(m_big * k_big, 0x9989, 1.0);
            let x_f32_buf = device
                .buffer_from_bytes(&f32_bytes(&x_f32_big))
                .map_err(|e| gpu_err("x_f32_big", e))?;
            let mut large_w = device
                .buffer(total_len)
                .map_err(|e| gpu_err("large_w", e))?;
            large_w
                .write_range(over_4gib as usize, &raw_big)
                .map_err(|e| gpu_err("large_w write", e))?;

            let enc = device.encode().map_err(|e| gpu_err("u64_live enc", e))?;
            encode_ggml_f32_to_f16(&enc, m_big, k_big, &x_f32_buf, &x_half_big)
                .map_err(|e| gpu_err("u64_live f32_to_f16", e))?;
            encode_ggml_linear_tensor_f16(
                &enc,
                GgmlLinearShape::new(GgmlWeightFormat::Q8_0, m_big, n_big, k_big)
                    .map_err(|e| gpu_err("u64_live shape", e))?,
                &x_half_big,
                GgmlWeight::new(GgmlWeightFormat::Q8_0, &large_w, over_4gib),
                &out_big,
                0,
                n_big,
                GgmlTensorTileM::M16,
            )
            .map_err(|e| gpu_err("u64_live tensor", e))?;
            enc.finish().map_err(|e| gpu_err("u64_live fin", e))?;

            let mut got = read_f32_vec(&out_big, m_big * n_big)?;
            let w_rows: Vec<Vec<f64>> = (0..n_big)
                .map(|c| dequant_ggml_dense_row_f64(GgmlWeightFormat::Q8_0, &raw_big, 0, c, k_big))
                .collect();
            let mut want = vec![0.0f32; m_big * n_big];
            for r in 0..m_big {
                for c in 0..n_big {
                    let mut acc = 0.0f64;
                    for (&xv, &wv) in x_f32_big[r * k_big..(r + 1) * k_big]
                        .iter()
                        .zip(w_rows[c].iter())
                    {
                        acc +=
                            f16_to_f64(f32_to_f16_rne(xv)) * f16_to_f64(f32_to_f16_rne(wv as f32));
                    }
                    want[r * n_big + c] = acc as f32;
                }
            }
            tracker.record(
                "ggml_linear_tensor_over_4gib_u64",
                &want,
                &mut got,
                3.0e-3,
                3.0e-3,
            )?;
        }
    }

    // 4. Embedding gather (`Q8_0` & `Q5_K`) including OOB safety -> 0.0.
    for &(format, vocab_size, hidden_size, byte_offset) in &[
        (GgmlWeightFormat::Q8_0, 64usize, 288usize, 1026usize),
        (GgmlWeightFormat::Q5K, 64usize, 512usize, 514usize),
    ] {
        let raw_w = match format {
            GgmlWeightFormat::Q8_0 => {
                build_q8_0_bytes(vocab_size, hidden_size, byte_offset, 0xE101)
            }
            GgmlWeightFormat::Q5K => build_q5_k_bytes(vocab_size, hidden_size, byte_offset, 0xE202),
            GgmlWeightFormat::Q6K
            | GgmlWeightFormat::Q4K
            | GgmlWeightFormat::Iq4Xs
            | GgmlWeightFormat::Iq4Nl
            | GgmlWeightFormat::Iq3S
            | GgmlWeightFormat::Q2_0 => unreachable!("covered in T5 verify expansion"),
        };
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

    // 4. Inline invalid-input guard checks: odd byte offset & missing x_half must reject.
    let dummy_w = device.buffer(4096).map_err(|e| gpu_err("dummy w", e))?;
    let dummy_x = device.buffer(1024).map_err(|e| gpu_err("dummy x", e))?;
    let dummy_out = device.buffer(1024).map_err(|e| gpu_err("dummy out", e))?;
    let enc = device.encode().map_err(|e| gpu_err("guard enc", e))?;
    if encode_ggml_linear(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, 1, 8, 32)
            .map_err(|e| gpu_err("guard shape", e))?,
        &dummy_x,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &dummy_w, 3),
        &dummy_out,
        GgmlLinearScratch::default(),
    )
    .is_ok()
    {
        return Err("odd GGML byte_offset=3 unexpectedly succeeded".to_owned());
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
// Suite 2: ggml_moe_iq_and_router (384E IQ1/IQ2 MoE + SqrtSoftplus/noaux_tc)
// ---------------------------------------------------------------------------

const ALL_IQ_FORMATS: [GgmlMoeFormat; 5] = [
    GgmlMoeFormat::Iq1S,
    GgmlMoeFormat::Iq1M,
    GgmlMoeFormat::Iq2Xxs,
    GgmlMoeFormat::Iq2Xs,
    GgmlMoeFormat::Iq2S,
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
            GgmlMoeFormat::Mxfp4 => unreachable!("handled above"),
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
    fmt: GgmlMoeFormat,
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
    let gate_row_b = fmt.row_stride_bytes(hidden_size).expect("gate stride");
    let down_row_b = fmt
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
            let gr = dequant_iq_row_f64(fmt, &gate_raw[off..off + gate_row_b], hidden_size);
            let ur = dequant_iq_row_f64(fmt, &up_raw[off..off + gate_row_b], hidden_size);
            for (d, (&gv, &uv)) in gr.iter().zip(ur.iter()).enumerate() {
                gm[r * hidden_size + d] = q16(gv);
                um[r * hidden_size + d] = q16(uv);
            }
        }
        let mut dm = vec![0.0f64; w2_u * intermediate_size];
        for r in 0..w2_u {
            let off = (e * hidden_size + r) * down_row_b;
            let dr = dequant_iq_row_f64(fmt, &down_raw[off..off + down_row_b], intermediate_size);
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

    // 1. Assert `static_threadgroup_memory_length() <= 9216` for all 10 grouped HMMA PSOs,
    //    and on Apple10+ assert `maxTotalThreadsPerThreadgroup >= 256` and `<= 4608 B` static
    //    TG SRAM for all 10 Metal 4 `matmul2d` MoE PSOs.
    for fmt in ALL_IQ_FORMATS
        .iter()
        .copied()
        .chain(std::iter::once(GgmlMoeFormat::Mxfp4))
    {
        for &kernel in &[fmt.grouped_gate_up_kernel(), fmt.grouped_down_kernel()] {
            let sram_bytes = device
                .kernel_static_threadgroup_memory_length(kernel)
                .ok_or_else(|| format!("missing PSO for {kernel}"))?;
            if sram_bytes > 9_216 {
                return Err(format!(
                    "{kernel} static_threadgroup_memory_length={sram_bytes} B exceeds 9216 B ceiling"
                ));
            }
        }
    }
    if device.supports_ggml_moe_tensor() {
        for &kernel in metal::metallib::GGML_MOE_TENSOR_KERNELS {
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
            if sram_bytes > 4_608 {
                return Err(format!(
                    "{kernel} static_threadgroup_memory_length={sram_bytes} B exceeds 4608 B ceiling"
                ));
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
                GgmlMoeFormat::Mxfp4 => 0.03,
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

    Ok(tracker.finish(TOL_ABS, TOL_REL))
}

// ---------------------------------------------------------------------------
// Suite 3: hybrid_kv_twolevel_dsa_mhc_engram
// ---------------------------------------------------------------------------

const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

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
