//! Shipped Metal kernel verification suites:
//! - `mxfp4_linear_moe`: dual-tier OCP MXFP4 (`E2M1` + per-32 `UE8M0`) dense
//!   linear (`_r1`, `_r1_bf16`, `_skinny`, `_mma`, `_mma_bf16`, Apple10+
//!   `_tensor*`), extreme `UE8M0` scales (`0, 127, 254, 255`), signed zero,
//!   unaligned `M` / tail `N`, `0x7E00` NaN-poisoned padded activation rows,
//!   Apple10 occupancy guard, `MoeLayerSlotPool` `Single`+`Mxfp4`, and grouped
//!   512-expert single-matrix MoE GEMV/GEMM with `ClampedSquaredRelu`
//!   (`tanh_clamp_scale = 16.0`), plus negative controls.
//! - `gdp_wide_residual_dsa_mqa`: Rank-3 Gated DeltaProduct (`H = 3`, separate
//!   Q/K/V causal `conv1d` `kernel = 4`, decode/WY-prefill/speculative
//!   tree-verify + commit, Mamba2 `silu(gate)` -> `o_norm`), 3-stream Wide
//!   Residual (`read`, `read_rmsnorm`, `write`, `write_read_rmsnorm`),
//!   token-level (`block_size = 1`) NoPE (`rope_head_dim = 0`) micro-batched
//!   DSA indexer (`index_n_heads = 4`, `topk = 2048` across `2040 -> 2100`) +
//!   `KvPagePool`-backed `dsa_mqa_paged_hd256_{bf16,int8}`, and DFlash2 GQA
//!   `repeat = 3` (`24/8`, `head_dim = 128`) Split-KV + per-layer NoPE, plus
//!   negative controls.

use std::collections::HashSet;
use std::mem::size_of;

use metal::dflash::{
    encode_draft_attention_bf16, encode_draft_context_kv_ring_bf16_with_rope, DraftAttentionShape,
    CONTEXT_KV_KERNEL, DRAFT_ATTENTION_KERNEL,
};
use metal::kv_pool::{
    encode_cache_write_v_paged, KvFormat, KvPagePool, KvPoolLayout, PAGED_KV_KERNELS,
};
use metal::nn::dsa::{
    encode_dsa_mqa_paged_hd256, encode_dsa_tok_k_norm_store, encode_dsa_tok_layernorm,
    encode_dsa_tok_nope_score_and_select, encode_paged_gqa_sparse_tensor, DsaMqaPagedLaunch,
    DsaTokNopeShape, PagedGqaSparseRowDesc, PagedGqaSparseTensorLaunch, DSA_INDEXER_KERNELS,
    DSA_MQA_PAGED_KERNELS, PAGED_GQA_SPARSE_TENSOR_KERNELS,
};
use metal::nn::gdp::{
    encode_gdp_commit_state, encode_gdp_conv1d_silu, encode_gdp_step, encode_gdp_step_tree,
    encode_gdp_wy_prefill, gdp_conv1d_silu_reference_f64, gdp_step_reference_f64, GdpBuffers,
    GdpConv1dShape, GdpShape, GDP_KERNELS,
};
use metal::nn::loop_ops::{
    MoeActivationKind, MoeExpertWeights, MoeGroupedWorkspace, MOE_E512_KERNELS,
};
use metal::nn::moe_pool::{MoeLayerSlotPool, MoeSlotPrecision, MoeW13Layout};
use metal::nn::mxfp4::{
    clamped_squared_relu_f64, encode_moe_mxfp4_single_bucketed_mma,
    encode_moe_mxfp4_single_bucketed_tensor, encode_moe_mxfp4_single_indirect_gemv,
    encode_mxfp4_matmul_f32, encode_mxfp4_matmul_tensor_f16, fp4_e2m1_to_f64,
    mxfp4_matmul_reference_f64, ue8m0_to_f64, Mxfp4LinearShape, MXFP4_KERNELS,
    MXFP4_MATMUL_TENSOR_BF16_KERNEL, MXFP4_MATMUL_TENSOR_BF16_M32_KERNEL,
    MXFP4_MATMUL_TENSOR_BF16_M64_KERNEL, MXFP4_MATMUL_TENSOR_KERNEL,
    MXFP4_MATMUL_TENSOR_M32_KERNEL, MXFP4_MATMUL_TENSOR_M64_KERNEL, MXFP4_TENSOR_KERNELS,
};
use metal::nn::relpos_prefill::{MoeTensorPrefillScratch, MOE_GATHER_X_HALF_KERNEL};
use metal::nn::wide_residual::{
    encode_wide_residual_read, encode_wide_residual_read_rmsnorm, encode_wide_residual_write,
    encode_wide_residual_write_read_rmsnorm, wide_residual_read_reference_f64,
    wide_residual_write_reference_f64, WideResidualShape, WIDE_RESIDUAL_KERNELS,
};
use metal::nn::{Device, HardwareTier, F32_TO_F16_KERNEL};

use super::gated_hc_suites::f32_to_f16_bits;
use super::{check_parity, f32_bytes, gpu_err, prng_f32, u32_bytes, SuiteOutcome};

const F16_QNAN_POISON: u16 = 0x7E00;

fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

fn read_bf16_as_f32(buf: &metal::nn::Buffer) -> Vec<f32> {
    let raw = buf.read_bytes();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
        .collect()
}

fn u16_bytes(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn make_mxfp4_weights(
    out_features: usize,
    in_features: usize,
    seed: u64,
    scale_min: u8,
    scale_span: u8,
) -> (Vec<u8>, Vec<u8>) {
    let groups = in_features / 32;
    let packed_row = in_features / 2;
    let mut packed = vec![0u8; out_features * packed_row];
    let mut scales = vec![127u8; out_features * groups];
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        s.wrapping_mul(0x2545_F491_4F6C_DD1Du64)
    };
    for r in 0..out_features {
        for b in 0..packed_row {
            let lo = (next_u64() & 0xF) as u8;
            let hi = (next_u64() & 0xF) as u8;
            packed[r * packed_row + b] = lo | (hi << 4);
        }
        for g in 0..groups {
            let off = (next_u64() % u64::from(scale_span.max(1))) as u8;
            scales[r * groups + g] = scale_min.saturating_add(off);
        }
    }
    (packed, scales)
}

fn to_f64(vals: &[f32]) -> Vec<f64> {
    vals.iter().map(|&v| f64::from(v)).collect()
}

fn to_f32(vals: &[f64]) -> Vec<f32> {
    vals.iter().map(|&v| v as f32).collect()
}

#[allow(clippy::too_many_arguments)]
fn cpu_moe_single_mxfp4_ref_f64(
    x: &[f32],
    w1_packed: &[u8],
    w1_scales: &[u8],
    w2_packed: &[u8],
    w2_scales: &[u8],
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    clamp_scale: f64,
) -> Vec<f32> {
    let w1_p_stride = intermediate_size * (hidden_size / 2);
    let w1_s_stride = intermediate_size * (hidden_size / 32);
    let w2_p_stride = hidden_size * (intermediate_size / 2);
    let w2_s_stride = hidden_size * (intermediate_size / 32);
    let mut out = vec![0.0f64; num_tokens * hidden_size];
    for t in 0..num_tokens {
        let xr = to_f64(&x[t * hidden_size..(t + 1) * hidden_size]);
        for k in 0..top_k {
            let e = topk_ids[t * top_k + k] as usize;
            let wt = f64::from(topk_weights[t * top_k + k]);
            let w1p = &w1_packed[e * w1_p_stride..(e + 1) * w1_p_stride];
            let w1s = &w1_scales[e * w1_s_stride..(e + 1) * w1_s_stride];
            let pre = mxfp4_matmul_reference_f64(&xr, w1p, w1s, 1, intermediate_size, hidden_size);
            let inter: Vec<f64> = pre
                .iter()
                .map(|&v| clamped_squared_relu_f64(v, clamp_scale))
                .collect();
            let w2p = &w2_packed[e * w2_p_stride..(e + 1) * w2_p_stride];
            let w2s = &w2_scales[e * w2_s_stride..(e + 1) * w2_s_stride];
            let y_e =
                mxfp4_matmul_reference_f64(&inter, w2p, w2s, 1, hidden_size, intermediate_size);
            for d in 0..hidden_size {
                out[t * hidden_size + d] += wt * y_e[d];
            }
        }
    }
    to_f32(&out)
}

/// Suite 38: `mxfp4_linear_moe`.
pub fn verify_mxfp4_linear_moe(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.5e-2;
    const TOL_REL: f32 = 2.0e-2;

    let mut kernels: Vec<&'static str> = Vec::new();
    kernels.extend_from_slice(MXFP4_KERNELS);
    kernels.extend_from_slice(MXFP4_TENSOR_KERNELS);
    kernels.extend_from_slice(MOE_E512_KERNELS);
    kernels.extend_from_slice(&[
        F32_TO_F16_KERNEL,
        MOE_GATHER_X_HALF_KERNEL,
        "moe_plan_indirect_gemv",
        "moe_hist_experts",
        "moe_scan_and_emit_buckets",
        "moe_place_tokens",
        "moe_f32_to_f16_sat",
        "moe_combine_topk_f32",
    ]);
    kernels.sort_unstable();
    kernels.dedup();

    let device = Device::open(&kernels).map_err(|e| gpu_err("mxfp4_linear_moe Device::open", e))?;
    let tier = HardwareTier::from_device(&device);
    let is_tensor_ops = tier == HardwareTier::TensorOps;

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    // -----------------------------------------------------------------------
    // M1: Dense MXFP4 universal + Apple10 TensorOps + edge scales + 0x7E00 NaN padding
    // -----------------------------------------------------------------------
    const K: usize = 128;
    const N: usize = 131; // unaligned tail N (not a multiple of 64)
    const MAX_M: usize = 65;
    const PAD_ROWS: usize = 32;

    let (mut w_packed, mut w_scales) = make_mxfp4_weights(N, K, 0x4D58_4650, 124, 5);
    // Inject signed zero nibble (0x8) and extreme finite UE8M0 scales:
    // row 0 group 0 -> e = 0 (2^-127); row 1 group 1 -> e = 127 (1.0);
    // row 2 group 2 -> e = 138 (2^11).
    w_packed[0] = 0x80; // low=0 (+0.0), high=8 (-0.0)
    w_scales[0] = 0; // 2^-127
    w_scales[(K / 32) + 1] = 127; // 1.0
    w_scales[2 * (K / 32) + 2] = 138; // 2^11

    if inject_perturbation {
        // Negative control 1: perturb one UE8M0 scale byte by +1 and swap nibbles in one byte.
        w_scales[4 * (K / 32)] = w_scales[4 * (K / 32)].wrapping_add(1);
        let b = w_packed[5 * (K / 2)];
        w_packed[5 * (K / 2)] = b.rotate_right(4);
    }

    // Reference uses the UNPERTURBED weights when inject_perturbation is true.
    let (ref_packed, ref_scales) = {
        let (mut rp, mut rs) = make_mxfp4_weights(N, K, 0x4D58_4650, 124, 5);
        rp[0] = 0x80;
        rs[0] = 0;
        rs[(K / 32) + 1] = 127;
        rs[2 * (K / 32) + 2] = 138;
        (rp, rs)
    };

    let x_all = prng_f32(MAX_M * K, 0x1010_2020, 0.25);
    let w_packed_buf = device
        .buffer_from_bytes(&w_packed)
        .map_err(|e| gpu_err("mxfp4 w_packed", e))?;
    let w_scales_buf = device
        .buffer_from_bytes(&w_scales)
        .map_err(|e| gpu_err("mxfp4 w_scales", e))?;
    let out_f32_buf = device
        .buffer(MAX_M * N * size_of::<f32>())
        .map_err(|e| gpu_err("mxfp4 out_f32", e))?;
    let out_bf16_buf = device
        .buffer(MAX_M * N * size_of::<u16>())
        .map_err(|e| gpu_err("mxfp4 out_bf16", e))?;

    for &m in &[1usize, 2, 7, 14, 19, 23, 65] {
        let shape = Mxfp4LinearShape::new(m, N, K).map_err(|e| gpu_err("mxfp4 shape", e))?;
        let x_m_f64 = to_f64(&x_all[..m * K]);
        let ref_f64 = mxfp4_matmul_reference_f64(&x_m_f64, &ref_packed, &ref_scales, m, N, K);
        let want = to_f32(&ref_f64);

        // Pad FP32 input with NaN beyond `m` rows to verify Metal 3 kernels never read past `m`.
        let mut x_f32_padded = Vec::with_capacity((m + PAD_ROWS) * K);
        x_f32_padded.extend_from_slice(&x_all[..m * K]);
        x_f32_padded.resize((m + PAD_ROWS) * K, f32::NAN);
        let x_f32_buf = device
            .buffer_from_bytes(&f32_bytes(&x_f32_padded))
            .map_err(|e| gpu_err("mxfp4 x_f32", e))?;

        // Universal Metal 3 FP32-out
        {
            let label = format!("mxfp4_universal_f32(M={m},N={N},K={K})");
            let out_view = out_f32_buf
                .byte_slice(0, m * N * size_of::<f32>())
                .map_err(|e| gpu_err(&label, e))?;
            let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
            encode_mxfp4_matmul_f32(
                &enc,
                shape,
                &x_f32_buf,
                &w_packed_buf,
                &w_scales_buf,
                &out_view,
                false,
            )
            .map_err(|e| gpu_err(&label, e))?;
            enc.finish().map_err(|e| gpu_err(&label, e))?;
            let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
            if got.iter().any(|v| !v.is_finite()) {
                return Err(format!("{label}: non-finite output (NaN leak?)"));
            }
            let (a, r) = check_parity(&label, &want, &mut got, TOL_ABS, TOL_REL, false)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }

        // Universal Metal 3 BF16-out (decode M=1 & MMA M=19)
        if m == 1 || m == 19 {
            let label = format!("mxfp4_universal_bf16(M={m},N={N},K={K})");
            let out_view = out_bf16_buf
                .byte_slice(0, m * N * size_of::<u16>())
                .map_err(|e| gpu_err(&label, e))?;
            let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
            encode_mxfp4_matmul_f32(
                &enc,
                shape,
                &x_f32_buf,
                &w_packed_buf,
                &w_scales_buf,
                &out_view,
                true,
            )
            .map_err(|e| gpu_err(&label, e))?;
            enc.finish().map_err(|e| gpu_err(&label, e))?;
            let mut got = read_bf16_as_f32(&out_view);
            let (a, r) = check_parity(&label, &want, &mut got, 3.0e-2, 4.0e-2, false)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }

        // Apple10+ Metal 4 TensorOps with 0x7E00 NaN-poisoned padded activation rows
        if is_tensor_ops && m >= 14 {
            let mut x_f16_poisoned = Vec::with_capacity((m + PAD_ROWS) * K);
            for &v in &x_all[..m * K] {
                x_f16_poisoned.push(f32_to_f16_bits(v));
            }
            x_f16_poisoned.resize((m + PAD_ROWS) * K, F16_QNAN_POISON);
            let x_f16_buf = device
                .buffer_from_bytes(&u16_bytes(&x_f16_poisoned))
                .map_err(|e| gpu_err("mxfp4 x_f16_poisoned", e))?;

            for bf16_out in [false, true] {
                let label = format!("mxfp4_tensor(M={m},N={N},K={K},bf16={bf16_out})");
                let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
                if bf16_out {
                    let out_view = out_bf16_buf
                        .byte_slice(0, m * N * size_of::<u16>())
                        .map_err(|e| gpu_err(&label, e))?;
                    encode_mxfp4_matmul_tensor_f16(
                        &enc,
                        shape,
                        &x_f16_buf,
                        &w_packed_buf,
                        &w_scales_buf,
                        &out_view,
                        true,
                    )
                    .map_err(|e| gpu_err(&label, e))?;
                    enc.finish().map_err(|e| gpu_err(&label, e))?;
                    let mut got = read_bf16_as_f32(&out_view);
                    if got.iter().any(|v| !v.is_finite()) {
                        return Err(format!("{label}: 0x7E00 NaN leaked into valid output rows"));
                    }
                    let (a, r) = check_parity(&label, &want, &mut got, 3.0e-2, 4.0e-2, false)?;
                    worst_abs = worst_abs.max(a);
                    worst_rel = worst_rel.max(r);
                } else {
                    let out_view = out_f32_buf
                        .byte_slice(0, m * N * size_of::<f32>())
                        .map_err(|e| gpu_err(&label, e))?;
                    encode_mxfp4_matmul_tensor_f16(
                        &enc,
                        shape,
                        &x_f16_buf,
                        &w_packed_buf,
                        &w_scales_buf,
                        &out_view,
                        false,
                    )
                    .map_err(|e| gpu_err(&label, e))?;
                    enc.finish().map_err(|e| gpu_err(&label, e))?;
                    let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
                    if got.iter().any(|v| !v.is_finite()) {
                        return Err(format!("{label}: 0x7E00 NaN leaked into valid output rows"));
                    }
                    let (a, r) = check_parity(&label, &want, &mut got, TOL_ABS, TOL_REL, false)?;
                    worst_abs = worst_abs.max(a);
                    worst_rel = worst_rel.max(r);
                }
                cases += 1;
            }
        }
    }

    // Isolated extreme UE8M0 scale tests on BOTH Metal 3 and Apple10 Metal 4 TensorOps
    // dense & MoE kernels:
    // - F32 Metal 3 (`_r1`, `_skinny`): e = 0 (2^-127) with x = 2^126 -> 0.5;
    //   e = 254 (2^127) with x = 2^-126 -> 2.0; e = 255 -> NaN.
    // - F16 Metal 3 (`_mma`) & Apple10 TensorOps (`_tensor_m32`):
    //   e = 100 (2^-27, < 115) with x = 2^14 -> 2^-13;
    //   e = 150 (2^23, > 138) with x = 2^-14 -> 512.0;
    //   e = 255 -> NaN.
    {
        let mut p_one = vec![0u8; 16];
        p_one[0] = 0x02; // nibble 0 = 1.0 (code 2), rest 0.0
        let mut p_two = vec![0u8; 2 * 16];
        p_two[0] = 0x02;
        p_two[16] = 0x02;
        let p_one_b = device
            .buffer_from_bytes(&p_one)
            .map_err(|e| gpu_err("ue8m0 p_one", e))?;
        let p_two_b = device
            .buffer_from_bytes(&p_two)
            .map_err(|e| gpu_err("ue8m0 p_two", e))?;
        let s_e0_b = device
            .buffer_from_bytes(&[0u8])
            .map_err(|e| gpu_err("ue8m0 s_e0", e))?;
        let s_e254_255_b = device
            .buffer_from_bytes(&[254u8, 255u8])
            .map_err(|e| gpu_err("ue8m0 s_e254_255", e))?;
        let s_e100_b = device
            .buffer_from_bytes(&[100u8])
            .map_err(|e| gpu_err("ue8m0 s_e100", e))?;
        let s_e150_255_b = device
            .buffer_from_bytes(&[150u8, 255u8])
            .map_err(|e| gpu_err("ue8m0 s_e150_255", e))?;

        // 1. Metal 3 F32 dense (`M=1` _r1 and `M=2` _skinny): e = 0, e = 254, e = 255
        for &m_edge in &[1usize, 2] {
            let x_hi = vec![f32::from_bits(0x7E80_0000); m_edge * 32]; // 2^126
            let x_lo = vec![f32::from_bits(0x0080_0000); m_edge * 32]; // 2^-126
            let x_hi_b = device
                .buffer_from_bytes(&f32_bytes(&x_hi))
                .map_err(|e| gpu_err("ue8m0 x_hi", e))?;
            let x_lo_b = device
                .buffer_from_bytes(&f32_bytes(&x_lo))
                .map_err(|e| gpu_err("ue8m0 x_lo", e))?;
            let o1_b = device
                .buffer(m_edge * size_of::<f32>())
                .map_err(|e| gpu_err("ue8m0 o1", e))?;
            let o2_b = device
                .buffer(m_edge * 2 * size_of::<f32>())
                .map_err(|e| gpu_err("ue8m0 o2", e))?;
            let sh1 = Mxfp4LinearShape::new(m_edge, 1, 32).map_err(|e| gpu_err("sh1", e))?;
            let sh2 = Mxfp4LinearShape::new(m_edge, 2, 32).map_err(|e| gpu_err("sh2", e))?;

            let enc = device.encode().map_err(|e| gpu_err("ue8m0 f32 enc", e))?;
            encode_mxfp4_matmul_f32(&enc, sh1, &x_hi_b, &p_one_b, &s_e0_b, &o1_b, false)
                .map_err(|e| gpu_err("ue8m0 e0 disp", e))?;
            encode_mxfp4_matmul_f32(&enc, sh2, &x_lo_b, &p_two_b, &s_e254_255_b, &o2_b, false)
                .map_err(|e| gpu_err("ue8m0 e254 disp", e))?;
            enc.finish().map_err(|e| gpu_err("ue8m0 f32 fin", e))?;

            let got_e0 = o1_b.read_f32().map_err(|e| gpu_err("ue8m0 read e0", e))?;
            let got_e254 = o2_b.read_f32().map_err(|e| gpu_err("ue8m0 read e254", e))?;
            for r in 0..m_edge {
                if (got_e0[r] - 0.5).abs() > 1e-6 {
                    return Err(format!(
                        "mxfp4_ue8m0_e0(M={m_edge},row={r}): expected 0.5 (2^126 * 2^-127), got {} (ue8m0(0)={})",
                        got_e0[r],
                        ue8m0_to_f64(0)
                    ));
                }
                if (got_e254[r * 2] - 2.0).abs() > 1e-5 {
                    return Err(format!(
                        "mxfp4_ue8m0_e254(M={m_edge},row={r}): expected 2.0 (2^-126 * 2^127), got {}",
                        got_e254[r * 2]
                    ));
                }
                if !got_e254[r * 2 + 1].is_nan() {
                    return Err(format!(
                        "mxfp4_ue8m0_e255(M={m_edge},row={r}): expected NaN, got {}",
                        got_e254[r * 2 + 1]
                    ));
                }
            }
            cases += 1;
        }

        // 2. Metal 3 HMMA (`M=16` _mma) & Apple10 Metal 4 TensorOps (`M=16` _tensor_m32):
        //    e = 100 (< 115) with x = 2^14 -> 2^-13; e = 150 (> 138) with x = 2^-14 -> 512.0; e = 255 -> NaN.
        let m_f16 = 16usize;
        let x_p14_f32 = vec![16384.0f32; m_f16 * 32]; // 2^14 (exact in FP16)
        let x_m14_f32 = vec![2.0f32.powi(-14); m_f16 * 32]; // 2^-14 (exact FP16 min normal)
        let x_p14_f16: Vec<u16> = x_p14_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let x_m14_f16: Vec<u16> = x_m14_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let x_p14_f32_b = device
            .buffer_from_bytes(&f32_bytes(&x_p14_f32))
            .map_err(|e| gpu_err("ue8m0 xp14 f32", e))?;
        let x_m14_f32_b = device
            .buffer_from_bytes(&f32_bytes(&x_m14_f32))
            .map_err(|e| gpu_err("ue8m0 xm14 f32", e))?;
        let x_p14_f16_b = device
            .buffer_from_bytes(&u16_bytes(&x_p14_f16))
            .map_err(|e| gpu_err("ue8m0 xp14 f16", e))?;
        let x_m14_f16_b = device
            .buffer_from_bytes(&u16_bytes(&x_m14_f16))
            .map_err(|e| gpu_err("ue8m0 xm14 f16", e))?;
        let o1_b = device
            .buffer(m_f16 * size_of::<f32>())
            .map_err(|e| gpu_err("ue8m0 f16 o1", e))?;
        let o2_b = device
            .buffer(m_f16 * 2 * size_of::<f32>())
            .map_err(|e| gpu_err("ue8m0 f16 o2", e))?;
        let sh1 = Mxfp4LinearShape::new(m_f16, 1, 32).map_err(|e| gpu_err("f16 sh1", e))?;
        let sh2 = Mxfp4LinearShape::new(m_f16, 2, 32).map_err(|e| gpu_err("f16 sh2", e))?;
        let want_e100 = 2.0f32.powi(-13);
        let want_e150 = 512.0f32;

        // Metal 3 HMMA (_mma)
        {
            let enc = device.encode().map_err(|e| gpu_err("ue8m0 mma enc", e))?;
            encode_mxfp4_matmul_f32(&enc, sh1, &x_p14_f32_b, &p_one_b, &s_e100_b, &o1_b, false)
                .map_err(|e| gpu_err("ue8m0 mma e100", e))?;
            encode_mxfp4_matmul_f32(
                &enc,
                sh2,
                &x_m14_f32_b,
                &p_two_b,
                &s_e150_255_b,
                &o2_b,
                false,
            )
            .map_err(|e| gpu_err("ue8m0 mma e150", e))?;
            enc.finish().map_err(|e| gpu_err("ue8m0 mma fin", e))?;
            let got1 = o1_b.read_f32().map_err(|e| gpu_err("ue8m0 mma r1", e))?;
            let got2 = o2_b.read_f32().map_err(|e| gpu_err("ue8m0 mma r2", e))?;
            for r in 0..m_f16 {
                if (got1[r] - want_e100).abs() > 1e-6 {
                    return Err(format!(
                        "mxfp4_mma_ue8m0_e100(row={r}): expected {want_e100}, got {}",
                        got1[r]
                    ));
                }
                if (got2[r * 2] - want_e150).abs() > 1e-3 {
                    return Err(format!(
                        "mxfp4_mma_ue8m0_e150(row={r}): expected {want_e150}, got {}",
                        got2[r * 2]
                    ));
                }
                if !got2[r * 2 + 1].is_nan() {
                    return Err(format!(
                        "mxfp4_mma_ue8m0_e255(row={r}): expected NaN, got {}",
                        got2[r * 2 + 1]
                    ));
                }
            }
            cases += 1;
        }

        // Apple10 Metal 4 TensorOps (_tensor_m32)
        if is_tensor_ops {
            let enc = device.encode().map_err(|e| gpu_err("ue8m0 ten enc", e))?;
            encode_mxfp4_matmul_tensor_f16(
                &enc,
                sh1,
                &x_p14_f16_b,
                &p_one_b,
                &s_e100_b,
                &o1_b,
                false,
            )
            .map_err(|e| gpu_err("ue8m0 ten e100", e))?;
            encode_mxfp4_matmul_tensor_f16(
                &enc,
                sh2,
                &x_m14_f16_b,
                &p_two_b,
                &s_e150_255_b,
                &o2_b,
                false,
            )
            .map_err(|e| gpu_err("ue8m0 ten e150", e))?;
            enc.finish().map_err(|e| gpu_err("ue8m0 ten fin", e))?;
            let got1 = o1_b.read_f32().map_err(|e| gpu_err("ue8m0 ten r1", e))?;
            let got2 = o2_b.read_f32().map_err(|e| gpu_err("ue8m0 ten r2", e))?;
            for r in 0..m_f16 {
                if (got1[r] - want_e100).abs() > 1e-6 {
                    return Err(format!(
                        "mxfp4_tensor_ue8m0_e100(row={r}): expected {want_e100}, got {}",
                        got1[r]
                    ));
                }
                if (got2[r * 2] - want_e150).abs() > 1e-3 {
                    return Err(format!(
                        "mxfp4_tensor_ue8m0_e150(row={r}): expected {want_e150}, got {}",
                        got2[r * 2]
                    ));
                }
                if !got2[r * 2 + 1].is_nan() {
                    return Err(format!(
                        "mxfp4_tensor_ue8m0_e255(row={r}): expected NaN, got {}",
                        got2[r * 2 + 1]
                    ));
                }
            }
            cases += 1;
        }

        // 3. MoE extreme UE8M0 scales across Metal 3 (GEMV + MMA) & Apple10 TensorOps MoE:
        //    Expert 0: w1 e=110 (<115) with x=2^14 -> pre=2^-3=0.125 -> act=clamped_sq_relu(0.125,16) -> w2 e=140 (>138) -> out ≈ 128.0
        //    Expert 1: w1 e=255 -> NaN propagates through w1 -> w2 -> out.
        const ME: usize = 2;
        const MD: usize = 32;
        const MI: usize = 32;
        const MT: usize = 16;
        let mut mw1p = vec![0u8; ME * MI * (MD / 2)];
        let mut mw1s = vec![127u8; ME * MI * (MD / 32)];
        let mut mw2p = vec![0u8; ME * MD * (MI / 2)];
        let mut mw2s = vec![127u8; ME * MD * (MI / 32)];
        // Expert 0, row 0 of w1 and row 0 of w2: nibble 0 = 1.0 (code 2).
        mw1p[0] = 0x02;
        mw1s[0] = 110; // 2^-17 (< 115)
        mw2p[0] = 0x02;
        mw2s[0] = 140; // 2^13 (> 138)
                       // Expert 1, row 0 of w1: e = 255 -> NaN; row 0 of w2: nibble 0 = 1.0, e = 127.
        mw1p[MI * (MD / 2)] = 0x02;
        mw1s[MI] = 255;
        mw2p[MD * (MI / 2)] = 0x02;
        mw2s[MD] = 127;

        let mw1p_b = device
            .buffer_from_bytes(&mw1p)
            .map_err(|e| gpu_err("moe_e mw1p", e))?;
        let mw1s_b = device
            .buffer_from_bytes(&mw1s)
            .map_err(|e| gpu_err("moe_e mw1s", e))?;
        let mw2p_b = device
            .buffer_from_bytes(&mw2p)
            .map_err(|e| gpu_err("moe_e mw2p", e))?;
        let mw2s_b = device
            .buffer_from_bytes(&mw2s)
            .map_err(|e| gpu_err("moe_e mw2s", e))?;
        let mut mws = MoeGroupedWorkspace::allocate(&device, MT, ME, 1, MD, MI)
            .map_err(|e| gpu_err("moe_e ws", e))?;
        let mx_vals = vec![16384.0f32; MT * MD]; // 2^14
        let mx_b = device
            .buffer_from_bytes(&f32_bytes(&mx_vals))
            .map_err(|e| gpu_err("moe_e mx", e))?;
        let mo_b = device
            .buffer(MT * MD * size_of::<f32>())
            .map_err(|e| gpu_err("moe_e mo", e))?;
        let act_edge = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: 16.0,
        };
        // Route even tokens -> expert 0 (finite extreme scales), odd tokens -> expert 1 (e=255 NaN).
        let ids_16: Vec<u32> = (0..MT).map(|t| (t % 2) as u32).collect();
        let wts_16 = vec![1.0f32; MT];
        let want_e0_out = (clamped_squared_relu_f64(0.125, 16.0) * ue8m0_to_f64(140)) as f32;

        // Metal 3 indirect GEMV (T=2: token 0 -> exp 0, token 1 -> exp 1)
        mws.topk_ids
            .write_u32(&ids_16[..2])
            .map_err(|e| gpu_err("moe_e ids2", e))?;
        mws.topk_weights
            .write_f32(&wts_16[..2])
            .map_err(|e| gpu_err("moe_e wts2", e))?;
        {
            let x2 = mx_b.f32_rows(0, 2, MD).map_err(|e| gpu_err("x2", e))?;
            let o2 = mo_b.f32_rows(0, 2, MD).map_err(|e| gpu_err("o2", e))?;
            let enc = device.encode().map_err(|e| gpu_err("moe_e gemv enc", e))?;
            encode_moe_mxfp4_single_indirect_gemv(
                &enc, &x2, &mw1p_b, &mw1s_b, &mw2p_b, &mw2s_b, &mws, &o2, 2, act_edge,
            )
            .map_err(|e| gpu_err("moe_e gemv disp", e))?;
            enc.finish().map_err(|e| gpu_err("moe_e gemv fin", e))?;
            let got = o2.read_f32().map_err(|e| gpu_err("moe_e gemv read", e))?;
            if (got[0] - want_e0_out).abs() > 1e-2 {
                return Err(format!(
                    "moe_gemv_ue8m0_extreme: expected {want_e0_out}, got {}",
                    got[0]
                ));
            }
            if !got[MD].is_nan() {
                return Err(format!(
                    "moe_gemv_ue8m0_e255: expected NaN on expert 1, got {}",
                    got[MD]
                ));
            }
            cases += 1;
        }

        // Metal 3 bucketed MMA & Apple10 TensorOps MoE (T=16)
        mws.topk_ids
            .write_u32(&ids_16)
            .map_err(|e| gpu_err("moe_e ids16", e))?;
        mws.topk_weights
            .write_f32(&wts_16)
            .map_err(|e| gpu_err("moe_e wts16", e))?;
        {
            let enc = device.encode().map_err(|e| gpu_err("moe_e mma enc", e))?;
            encode_moe_mxfp4_single_bucketed_mma(
                &enc, &mx_b, &mw1p_b, &mw1s_b, &mw2p_b, &mw2s_b, &mws, &mo_b, MT, act_edge,
            )
            .map_err(|e| gpu_err("moe_e mma disp", e))?;
            enc.finish().map_err(|e| gpu_err("moe_e mma fin", e))?;
            let got = mo_b.read_f32().map_err(|e| gpu_err("moe_e mma read", e))?;
            for t in 0..MT {
                let v = got[t * MD];
                if t % 2 == 0 {
                    if (v - want_e0_out).abs() > 2e-1 {
                        return Err(format!(
                            "moe_mma_ue8m0_extreme(t={t}): expected {want_e0_out}, got {v}"
                        ));
                    }
                } else if !v.is_nan() {
                    return Err(format!(
                        "moe_mma_ue8m0_e255(t={t}): expected NaN on expert 1, got {v}"
                    ));
                }
            }
            cases += 1;
        }
        if is_tensor_ops {
            let m_ts = MoeTensorPrefillScratch::allocate_with_inter(&device, MT, 1, MD, MI)
                .map_err(|e| gpu_err("moe_e ts", e))?;
            let enc = device.encode().map_err(|e| gpu_err("moe_e ten enc", e))?;
            encode_moe_mxfp4_single_bucketed_tensor(
                &enc, &mx_b, &mw1p_b, &mw1s_b, &mw2p_b, &mw2s_b, &mws, &m_ts, &mo_b, MT, act_edge,
            )
            .map_err(|e| gpu_err("moe_e ten disp", e))?;
            enc.finish().map_err(|e| gpu_err("moe_e ten fin", e))?;
            let got = mo_b.read_f32().map_err(|e| gpu_err("moe_e ten read", e))?;
            for t in 0..MT {
                let v = got[t * MD];
                if t % 2 == 0 {
                    if (v - want_e0_out).abs() > 2e-1 {
                        return Err(format!(
                            "moe_tensor_ue8m0_extreme(t={t}): expected {want_e0_out}, got {v}"
                        ));
                    }
                } else if !v.is_nan() {
                    return Err(format!(
                        "moe_tensor_ue8m0_e255(t={t}): expected NaN on expert 1, got {v}"
                    ));
                }
            }
            cases += 1;
        }
    }

    // Apple10 VGPR / threadgroup occupancy check (maxTotalThreadsPerThreadgroup >= 256 confirms < 104 VGPRs).
    if is_tensor_ops {
        for &kname in &[
            MXFP4_MATMUL_TENSOR_M32_KERNEL,
            MXFP4_MATMUL_TENSOR_M64_KERNEL,
            MXFP4_MATMUL_TENSOR_KERNEL,
            MXFP4_MATMUL_TENSOR_BF16_M32_KERNEL,
            MXFP4_MATMUL_TENSOR_BF16_M64_KERNEL,
            MXFP4_MATMUL_TENSOR_BF16_KERNEL,
        ] {
            let max_tg = device.max_threads_per_threadgroup(kname).unwrap_or(0);
            if max_tg < 256 {
                return Err(format!(
                    "mxfp4_tensor occupancy regression on {kname}: maxTotalThreadsPerThreadgroup={max_tg} < 256"
                ));
            }
        }
        cases += 1;
    }

    // -----------------------------------------------------------------------
    // M2: MoeLayerSlotPool Single+MXFP4 + 512-Expert MoE GEMV/GEMM + ClampedSquaredRelu
    // -----------------------------------------------------------------------
    const NUM_EXPERTS: usize = 512;
    const TOP_K: usize = 8;
    const D: usize = 128;
    const INTER: usize = 64;
    const MAX_T: usize = 37;
    const CLAMP_SCALE: f32 = 16.0;

    let pool_prec = MoeSlotPrecision::from_mxfp4_geometry(D, INTER, MoeW13Layout::Single)
        .map_err(|e| gpu_err("mxfp4 pool prec", e))?;
    let pool = MoeLayerSlotPool::allocate_single(&device, NUM_EXPERTS, pool_prec)
        .map_err(|e| gpu_err("mxfp4 pool alloc", e))?;
    pool.include_in_residency(&device);

    // Populate deterministic MXFP4 single-matrix weights for all 512 experts.
    // Use scale ~ 129 (4.0) on w1 so pre-activations exceed 16.0 and exercise tanh saturation!
    let (w1_packed, w1_scales) = make_mxfp4_weights(NUM_EXPERTS * INTER, D, 0x5120_0001, 128, 2);
    let (w2_packed, w2_scales) = make_mxfp4_weights(NUM_EXPERTS * D, INTER, 0x5120_0002, 121, 2);

    let MoeExpertWeights::Mxfp4 {
        packed: pool_w1_p,
        scales: pool_w1_s,
    } = pool.w1_view().map_err(|e| gpu_err("pool w1_view", e))?
    else {
        return Err("expected Mxfp4 pool w1_view".into());
    };
    let MoeExpertWeights::Mxfp4 {
        packed: pool_w2_p,
        scales: pool_w2_s,
    } = pool.w2_view()
    else {
        return Err("expected Mxfp4 pool w2_view".into());
    };
    pool_w1_p
        .clone()
        .write_bytes(&w1_packed)
        .map_err(|e| gpu_err("write pool_w1_p", e))?;
    pool_w1_s
        .clone()
        .write_bytes(&w1_scales)
        .map_err(|e| gpu_err("write pool_w1_s", e))?;
    pool_w2_p
        .clone()
        .write_bytes(&w2_packed)
        .map_err(|e| gpu_err("write pool_w2_p", e))?;
    pool_w2_s
        .clone()
        .write_bytes(&w2_scales)
        .map_err(|e| gpu_err("write pool_w2_s", e))?;

    let mut ws = MoeGroupedWorkspace::allocate(&device, MAX_T, NUM_EXPERTS, TOP_K, D, INTER)
        .map_err(|e| gpu_err("mxfp4 moe ws", e))?;
    let tensor_scratch = if is_tensor_ops {
        Some(
            MoeTensorPrefillScratch::allocate_with_inter(&device, MAX_T, TOP_K, D, INTER)
                .map_err(|e| gpu_err("mxfp4 moe tensor_scratch", e))?,
        )
    } else {
        None
    };

    let moe_x_all = prng_f32(MAX_T * D, 0x5120_0003, 0.8);
    let moe_x_buf = device
        .buffer_from_bytes(&f32_bytes(&moe_x_all))
        .map_err(|e| gpu_err("mxfp4 moe x", e))?;
    let moe_out_buf = device
        .buffer(MAX_T * D * size_of::<f32>())
        .map_err(|e| gpu_err("mxfp4 moe out", e))?;

    let make_routing = |t_count: usize| -> (Vec<u32>, Vec<f32>) {
        let mut ids = Vec::with_capacity(t_count * TOP_K);
        let mut wts = Vec::with_capacity(t_count * TOP_K);
        for t in 0..t_count {
            let mut sum = 0.0f32;
            for k in 0..TOP_K {
                // Mix hot experts (< 16) and high-index experts (> 490) across all 512 slots.
                let e = if k < 4 {
                    ((t * 3 + k * 7) % 16) as u32
                } else {
                    (496 + ((t + k * 3) % 16)) as u32
                };
                ids.push(e);
                let w = 0.08 + 0.02 * (k as f32);
                wts.push(w);
                sum += w;
            }
            for k in 0..TOP_K {
                wts[t * TOP_K + k] /= sum;
            }
        }
        (ids, wts)
    };

    let act = MoeActivationKind::ClampedSquaredRelu {
        tanh_clamp_scale: if inject_perturbation {
            8.0
        } else {
            CLAMP_SCALE
        },
    };

    // Indirect GEMV (T = 1, 3, 5, 13)
    for &t_count in &[1usize, 3, 5, 13] {
        let (ids, wts) = make_routing(t_count);
        ws.topk_ids
            .write_u32(&ids)
            .map_err(|e| gpu_err("moe topk_ids", e))?;
        ws.topk_weights
            .write_f32(&wts)
            .map_err(|e| gpu_err("moe topk_weights", e))?;
        let x_view = moe_x_buf
            .f32_rows(0, t_count, D)
            .map_err(|e| gpu_err("moe x_view", e))?;
        let out_view = moe_out_buf
            .f32_rows(0, t_count, D)
            .map_err(|e| gpu_err("moe out_view", e))?;
        let label = format!("mxfp4_moe_indirect_gemv(E=512,T={t_count})");
        let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
        encode_moe_mxfp4_single_indirect_gemv(
            &enc, &x_view, pool_w1_p, pool_w1_s, pool_w2_p, pool_w2_s, &ws, &out_view, t_count, act,
        )
        .map_err(|e| gpu_err(&label, e))?;
        enc.finish().map_err(|e| gpu_err(&label, e))?;
        let want = cpu_moe_single_mxfp4_ref_f64(
            &moe_x_all[..t_count * D],
            &w1_packed,
            &w1_scales,
            &w2_packed,
            &w2_scales,
            &ids,
            &wts,
            t_count,
            TOP_K,
            D,
            INTER,
            f64::from(CLAMP_SCALE),
        );
        let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
        let (a, r) = check_parity(&label, &want, &mut got, 5.0e-2, 2.5e-2, false)?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;
    }

    // Bucketed MMA GEMM + Apple10 TensorOps GEMM (T = 37)
    {
        let t_count = MAX_T;
        let (ids, wts) = make_routing(t_count);
        ws.topk_ids
            .write_u32(&ids)
            .map_err(|e| gpu_err("moe37 topk_ids", e))?;
        ws.topk_weights
            .write_f32(&wts)
            .map_err(|e| gpu_err("moe37 topk_weights", e))?;
        let x_view = moe_x_buf
            .f32_rows(0, t_count, D)
            .map_err(|e| gpu_err("moe37 x_view", e))?;
        let out_view = moe_out_buf
            .f32_rows(0, t_count, D)
            .map_err(|e| gpu_err("moe37 out_view", e))?;
        let want = cpu_moe_single_mxfp4_ref_f64(
            &moe_x_all[..t_count * D],
            &w1_packed,
            &w1_scales,
            &w2_packed,
            &w2_scales,
            &ids,
            &wts,
            t_count,
            TOP_K,
            D,
            INTER,
            f64::from(CLAMP_SCALE),
        );

        let label = format!("mxfp4_moe_bucketed_mma(E=512,T={t_count})");
        let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
        encode_moe_mxfp4_single_bucketed_mma(
            &enc, &x_view, pool_w1_p, pool_w1_s, pool_w2_p, pool_w2_s, &ws, &out_view, t_count, act,
        )
        .map_err(|e| gpu_err(&label, e))?;
        enc.finish().map_err(|e| gpu_err(&label, e))?;
        let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
        let (a, r) = check_parity(&label, &want, &mut got, 8.0e-2, 3.0e-2, false)?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;

        if let Some(ts) = tensor_scratch.as_ref() {
            let label = format!("mxfp4_moe_bucketed_tensor(E=512,T={t_count})");
            let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
            encode_moe_mxfp4_single_bucketed_tensor(
                &enc, &x_view, pool_w1_p, pool_w1_s, pool_w2_p, pool_w2_s, &ws, ts, &out_view,
                t_count, act,
            )
            .map_err(|e| gpu_err(&label, e))?;
            enc.finish().map_err(|e| gpu_err(&label, e))?;
            let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
            let (a, r) = check_parity(&label, &want, &mut got, 8.0e-2, 3.0e-2, false)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }
    }

    // Verify FP4 LUT sanity (`-6.0` at code `0xF`, `+6.0` at `0x7`).
    if (fp4_e2m1_to_f64(0x7) - 6.0).abs() > 1e-12 || (fp4_e2m1_to_f64(0xF) + 6.0).abs() > 1e-12 {
        return Err("FP4 E2M1 LUT sanity mismatch".into());
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: 8.0e-2,
        tol_rel: 4.0e-2,
    })
}

/// Suite 39: `gdp_wide_residual_dsa_mqa`.
pub fn verify_gdp_wide_residual_dsa_mqa(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.5e-2;
    const TOL_REL: f32 = 2.0e-2;

    let mut kernels: Vec<&'static str> = Vec::new();
    kernels.extend_from_slice(GDP_KERNELS);
    kernels.extend_from_slice(WIDE_RESIDUAL_KERNELS);
    kernels.extend_from_slice(DSA_INDEXER_KERNELS);
    kernels.extend_from_slice(DSA_MQA_PAGED_KERNELS);
    kernels.extend_from_slice(PAGED_KV_KERNELS);
    kernels.push(DRAFT_ATTENTION_KERNEL);
    kernels.push(CONTEXT_KV_KERNEL);
    kernels.sort_unstable();
    kernels.dedup();

    let device =
        Device::open(&kernels).map_err(|e| gpu_err("gdp_wide_residual_dsa_mqa Device::open", e))?;

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    // -----------------------------------------------------------------------
    // G1: Rank-3 Gated DeltaProduct (conv1d + decode + WY prefill + tree-verify)
    // -----------------------------------------------------------------------
    {
        // G1a: Separate Q, K, V causal depthwise conv1d (kernel = 4) + SiLU
        let channels = 192usize;
        let tokens = 17usize;
        let ksize = 4usize;
        let hist_len = ksize - 1;
        let conv_in = prng_f32(tokens * channels, 0x6D00_0001, 0.5);
        let conv_w = prng_f32(channels * ksize, 0x6D00_0002, 0.4);
        let init_hist = prng_f32(channels * hist_len, 0x6D00_0004, 0.3);

        let mut ref_hist_f64 = to_f64(&init_hist);
        let ref_out_f64 = gdp_conv1d_silu_reference_f64(
            &to_f64(&conv_in),
            &to_f64(&conv_w),
            &mut ref_hist_f64,
            channels,
            tokens,
            ksize,
        );
        let ref_out = to_f32(&ref_out_f64);
        let ref_hist = to_f32(&ref_hist_f64);

        let in_buf = device
            .buffer_from_bytes(&f32_bytes(&conv_in))
            .map_err(|e| gpu_err("gdp conv in", e))?;
        let w_buf = device
            .buffer_from_bytes(&f32_bytes(&conv_w))
            .map_err(|e| gpu_err("gdp conv w", e))?;
        let state_buf = device
            .buffer_from_bytes(&f32_bytes(&init_hist))
            .map_err(|e| gpu_err("gdp conv state", e))?;
        let out_buf = device
            .buffer(tokens * channels * size_of::<f32>())
            .map_err(|e| gpu_err("gdp conv out", e))?;

        let cshape = GdpConv1dShape::contiguous(channels, tokens, ksize)
            .map_err(|e| gpu_err("gdp conv shape", e))?;
        let enc = device.encode().map_err(|e| gpu_err("gdp conv enc", e))?;
        encode_gdp_conv1d_silu(&enc, cshape, &in_buf, &w_buf, &state_buf, &out_buf, None)
            .map_err(|e| gpu_err("gdp conv dispatch", e))?;
        enc.finish().map_err(|e| gpu_err("gdp conv finish", e))?;

        let mut got_out = out_buf
            .read_f32()
            .map_err(|e| gpu_err("gdp conv read", e))?;
        let mut got_hist = state_buf
            .read_f32()
            .map_err(|e| gpu_err("gdp conv hist read", e))?;
        let (a, r) = check_parity(
            "gdp_conv1d_silu_out",
            &ref_out,
            &mut got_out,
            1e-4,
            1e-4,
            false,
        )?;
        let (a2, r2) = check_parity(
            "gdp_conv1d_silu_hist",
            &ref_hist,
            &mut got_hist,
            1e-4,
            1e-4,
            false,
        )?;
        worst_abs = worst_abs.max(a).max(a2);
        worst_rel = worst_rel.max(r).max(r2);
        cases += 2;
    }

    // G1b: Rank-3 GDP decode (M=1), WY prefill (M=65), general dk=64/dv=32, tree-verify + commit
    {
        const NUM_HEADS: usize = 4;
        const DK: usize = 128;
        const DV: usize = 64;
        const H_RANK: usize = 3;
        const T_PREFILL: usize = 65; // non-multiple of chunk size 8
        const EPS: f32 = 1e-6;

        let q = prng_f32(T_PREFILL * NUM_HEADS * DK, 0x6D01_0001, 0.4);
        let k_orig = prng_f32(T_PREFILL * H_RANK * NUM_HEADS * DK, 0x6D01_0002, 0.4);
        let v_orig = prng_f32(T_PREFILL * H_RANK * NUM_HEADS * DV, 0x6D01_0003, 0.4);
        let gate = prng_f32(T_PREFILL * NUM_HEADS * DV, 0x6D01_0004, 0.6);
        let decay = prng_f32(T_PREFILL * NUM_HEADS, 0x6D01_0005, 0.8);
        let beta = prng_f32(T_PREFILL * H_RANK * NUM_HEADS, 0x6D01_0006, 0.7);
        let a_log: Vec<f32> = (0..NUM_HEADS).map(|h| -1.2 - 0.15 * (h as f32)).collect();
        let dt_bias: Vec<f32> = (0..NUM_HEADS).map(|h| 0.25 + 0.05 * (h as f32)).collect();
        let o_norm = prng_f32(NUM_HEADS * DV, 0x6D01_0007, 1.0);
        let init_state = prng_f32(NUM_HEADS * DV * DK, 0x6D01_0008, 0.15);

        // If negative control: reverse Householder order (h = 2 -> 1 -> 0) in GPU K/V/beta
        // (layout `[tokens, num_heads, num_householder, dk/dv/1]`) to prove non-commutativity!
        let (k_gpu, v_gpu, beta_gpu) = if inject_perturbation {
            let mut kg = k_orig.clone();
            let mut vg = v_orig.clone();
            let mut bg = beta.clone();
            for t in 0..T_PREFILL {
                for head in 0..NUM_HEADS {
                    for h in 0..H_RANK {
                        let rh = H_RANK - 1 - h;
                        let k_src = (t * NUM_HEADS * H_RANK + head * H_RANK + rh) * DK;
                        let k_dst = (t * NUM_HEADS * H_RANK + head * H_RANK + h) * DK;
                        kg[k_dst..k_dst + DK].copy_from_slice(&k_orig[k_src..k_src + DK]);
                        let v_src = (t * NUM_HEADS * H_RANK + head * H_RANK + rh) * DV;
                        let v_dst = (t * NUM_HEADS * H_RANK + head * H_RANK + h) * DV;
                        vg[v_dst..v_dst + DV].copy_from_slice(&v_orig[v_src..v_src + DV]);
                        let b_src = t * NUM_HEADS * H_RANK + head * H_RANK + rh;
                        let b_dst = t * NUM_HEADS * H_RANK + head * H_RANK + h;
                        bg[b_dst] = beta[b_src];
                    }
                }
            }
            (kg, vg, bg)
        } else {
            (k_orig.clone(), v_orig.clone(), beta.clone())
        };

        let q_f64 = to_f64(&q);
        let k_orig_f64 = to_f64(&k_orig);
        let v_orig_f64 = to_f64(&v_orig);
        let gate_f64 = to_f64(&gate);
        let decay_f64 = to_f64(&decay);
        let beta_f64 = to_f64(&beta);
        let a_log_f64 = to_f64(&a_log);
        let dt_bias_f64 = to_f64(&dt_bias);
        let o_norm_f64 = to_f64(&o_norm);
        let init_state_f64 = to_f64(&init_state);

        let mut ref_state_prefill_f64 = init_state_f64.clone();
        let ref_out_prefill = to_f32(&gdp_step_reference_f64(
            &q_f64,
            &k_orig_f64,
            &v_orig_f64,
            &gate_f64,
            &decay_f64,
            &beta_f64,
            &a_log_f64,
            &dt_bias_f64,
            &o_norm_f64,
            &mut ref_state_prefill_f64,
            NUM_HEADS,
            DK,
            DV,
            H_RANK,
            T_PREFILL,
            f64::from(EPS),
        ));
        let ref_state_prefill = to_f32(&ref_state_prefill_f64);

        let q_buf = device
            .buffer_from_bytes(&f32_bytes(&q))
            .map_err(|e| gpu_err("gdp q", e))?;
        let k_buf = device
            .buffer_from_bytes(&f32_bytes(&k_gpu))
            .map_err(|e| gpu_err("gdp k", e))?;
        let v_buf = device
            .buffer_from_bytes(&f32_bytes(&v_gpu))
            .map_err(|e| gpu_err("gdp v", e))?;
        let gate_buf = device
            .buffer_from_bytes(&f32_bytes(&gate))
            .map_err(|e| gpu_err("gdp gate", e))?;
        let decay_buf = device
            .buffer_from_bytes(&f32_bytes(&decay))
            .map_err(|e| gpu_err("gdp decay", e))?;
        let beta_buf = device
            .buffer_from_bytes(&f32_bytes(&beta_gpu))
            .map_err(|e| gpu_err("gdp beta", e))?;
        let a_log_buf = device
            .buffer_from_bytes(&f32_bytes(&a_log))
            .map_err(|e| gpu_err("gdp a_log", e))?;
        let dt_bias_buf = device
            .buffer_from_bytes(&f32_bytes(&dt_bias))
            .map_err(|e| gpu_err("gdp dt_bias", e))?;
        let o_norm_buf = device
            .buffer_from_bytes(&f32_bytes(&o_norm))
            .map_err(|e| gpu_err("gdp o_norm", e))?;

        // 1. Decode (M=1) fast path (dk=128, dv=64)
        {
            let mut ref_s1_f64 = init_state_f64.clone();
            let ref_o1 = to_f32(&gdp_step_reference_f64(
                &q_f64[..NUM_HEADS * DK],
                &k_orig_f64[..H_RANK * NUM_HEADS * DK],
                &v_orig_f64[..H_RANK * NUM_HEADS * DV],
                &gate_f64[..NUM_HEADS * DV],
                &decay_f64[..NUM_HEADS],
                &beta_f64[..H_RANK * NUM_HEADS],
                &a_log_f64,
                &dt_bias_f64,
                &o_norm_f64,
                &mut ref_s1_f64,
                NUM_HEADS,
                DK,
                DV,
                H_RANK,
                1,
                f64::from(EPS),
            ));
            let ref_s1 = to_f32(&ref_s1_f64);
            let s_buf = device
                .buffer_from_bytes(&f32_bytes(&init_state))
                .map_err(|e| gpu_err("gdp dec state", e))?;
            let o_buf = device
                .buffer(NUM_HEADS * DV * size_of::<f32>())
                .map_err(|e| gpu_err("gdp dec out", e))?;
            let shape1 = GdpShape::contiguous(NUM_HEADS, DK, DV, H_RANK, 1, EPS)
                .map_err(|e| gpu_err("gdp shape1", e))?;
            let enc = device.encode().map_err(|e| gpu_err("gdp dec enc", e))?;
            encode_gdp_step(
                &enc,
                shape1,
                GdpBuffers {
                    q: &q_buf,
                    k: &k_buf,
                    v: &v_buf,
                    gate: &gate_buf,
                    decay: &decay_buf,
                    beta: &beta_buf,
                    a_log: &a_log_buf,
                    dt_bias: &dt_bias_buf,
                    o_norm: &o_norm_buf,
                    state: &s_buf,
                    output: &o_buf,
                    snap_states: None,
                },
            )
            .map_err(|e| gpu_err("gdp dec dispatch", e))?;
            enc.finish().map_err(|e| gpu_err("gdp dec finish", e))?;
            let mut got_o1 = o_buf.read_f32().map_err(|e| gpu_err("gdp dec read o", e))?;
            let mut got_s1 = s_buf.read_f32().map_err(|e| gpu_err("gdp dec read s", e))?;
            let (a, r) = check_parity("gdp_step_r1_out", &ref_o1, &mut got_o1, 2e-3, 2e-3, false)?;
            let (a2, r2) =
                check_parity("gdp_step_r1_state", &ref_s1, &mut got_s1, 2e-3, 2e-3, false)?;
            worst_abs = worst_abs.max(a).max(a2);
            worst_rel = worst_rel.max(r).max(r2);
            cases += 2;
        }

        // 2. Chunked WY Prefill (M=65, H=3 -> L=24 micro-steps/chunk)
        {
            let s_buf = device
                .buffer_from_bytes(&f32_bytes(&init_state))
                .map_err(|e| gpu_err("gdp wy state", e))?;
            let o_buf = device
                .buffer(T_PREFILL * NUM_HEADS * DV * size_of::<f32>())
                .map_err(|e| gpu_err("gdp wy out", e))?;
            let shape_wy = GdpShape::contiguous(NUM_HEADS, DK, DV, H_RANK, T_PREFILL, EPS)
                .map_err(|e| gpu_err("gdp shape_wy", e))?;
            let enc = device.encode().map_err(|e| gpu_err("gdp wy enc", e))?;
            encode_gdp_wy_prefill(
                &enc,
                shape_wy,
                GdpBuffers {
                    q: &q_buf,
                    k: &k_buf,
                    v: &v_buf,
                    gate: &gate_buf,
                    decay: &decay_buf,
                    beta: &beta_buf,
                    a_log: &a_log_buf,
                    dt_bias: &dt_bias_buf,
                    o_norm: &o_norm_buf,
                    state: &s_buf,
                    output: &o_buf,
                    snap_states: None,
                },
            )
            .map_err(|e| gpu_err("gdp wy dispatch", e))?;
            enc.finish().map_err(|e| gpu_err("gdp wy finish", e))?;
            let mut got_o = o_buf.read_f32().map_err(|e| gpu_err("gdp wy read o", e))?;
            let mut got_s = s_buf.read_f32().map_err(|e| gpu_err("gdp wy read s", e))?;
            let (a, r) = check_parity(
                "gdp_wy_prefill_m65_out",
                &ref_out_prefill,
                &mut got_o,
                5e-3,
                5e-3,
                false,
            )?;
            let (a2, r2) = check_parity(
                "gdp_wy_prefill_m65_state",
                &ref_state_prefill,
                &mut got_s,
                5e-3,
                5e-3,
                false,
            )?;
            worst_abs = worst_abs.max(a).max(a2);
            worst_rel = worst_rel.max(r).max(r2);
            cases += 2;
        }

        // 3. Speculative tree-verify (7-node branching tree) + snapshot commit
        {
            let parents: [i32; 7] = [-1, 0, 0, 1, 1, 2, 4];
            let num_nodes = parents.len();
            let state_elems = NUM_HEADS * DV * DK;
            let s_buf = device
                .buffer_from_bytes(&f32_bytes(&init_state))
                .map_err(|e| gpu_err("gdp tree state", e))?;
            let o_buf = device
                .buffer(num_nodes * NUM_HEADS * DV * size_of::<f32>())
                .map_err(|e| gpu_err("gdp tree out", e))?;
            let snap_buf = device
                .buffer(num_nodes * state_elems * size_of::<f32>())
                .map_err(|e| gpu_err("gdp tree snaps", e))?;
            let mut shape_tree = GdpShape::contiguous(NUM_HEADS, DK, DV, H_RANK, num_nodes, EPS)
                .map_err(|e| gpu_err("gdp tree shape", e))?;
            shape_tree.snap_stride = state_elems;

            let enc = device.encode().map_err(|e| gpu_err("gdp tree enc", e))?;
            encode_gdp_step_tree(
                &enc,
                shape_tree,
                GdpBuffers {
                    q: &q_buf,
                    k: &k_buf,
                    v: &v_buf,
                    gate: &gate_buf,
                    decay: &decay_buf,
                    beta: &beta_buf,
                    a_log: &a_log_buf,
                    dt_bias: &dt_bias_buf,
                    o_norm: &o_norm_buf,
                    state: &s_buf,
                    output: &o_buf,
                    snap_states: Some(&snap_buf),
                },
                &parents,
            )
            .map_err(|e| gpu_err("gdp tree dispatch", e))?;
            // Commit node 6 (path 0 -> 1 -> 4 -> 6) into live state buffer.
            encode_gdp_commit_state(&enc, &snap_buf, &s_buf, state_elems, state_elems, 6)
                .map_err(|e| gpu_err("gdp commit dispatch", e))?;
            enc.finish().map_err(|e| gpu_err("gdp tree finish", e))?;

            // Build exact FP64 reference per tree node.
            let mut node_states: Vec<Vec<f64>> = Vec::with_capacity(num_nodes);
            let mut ref_tree_out = Vec::with_capacity(num_nodes * NUM_HEADS * DV);
            for (n, &par) in parents.iter().enumerate() {
                let mut st = if par < 0 {
                    init_state_f64.clone()
                } else {
                    node_states[par as usize].clone()
                };
                let o_n = gdp_step_reference_f64(
                    &q_f64[n * NUM_HEADS * DK..(n + 1) * NUM_HEADS * DK],
                    &k_orig_f64[n * H_RANK * NUM_HEADS * DK..(n + 1) * H_RANK * NUM_HEADS * DK],
                    &v_orig_f64[n * H_RANK * NUM_HEADS * DV..(n + 1) * H_RANK * NUM_HEADS * DV],
                    &gate_f64[n * NUM_HEADS * DV..(n + 1) * NUM_HEADS * DV],
                    &decay_f64[n * NUM_HEADS..(n + 1) * NUM_HEADS],
                    &beta_f64[n * H_RANK * NUM_HEADS..(n + 1) * H_RANK * NUM_HEADS],
                    &a_log_f64,
                    &dt_bias_f64,
                    &o_norm_f64,
                    &mut st,
                    NUM_HEADS,
                    DK,
                    DV,
                    H_RANK,
                    1,
                    f64::from(EPS),
                );
                ref_tree_out.extend(o_n.into_iter().map(|v| v as f32));
                node_states.push(st);
            }

            let mut got_to = o_buf
                .read_f32()
                .map_err(|e| gpu_err("gdp tree read o", e))?;
            let mut got_cs = s_buf
                .read_f32()
                .map_err(|e| gpu_err("gdp commit read s", e))?;
            let ref_node6_state = to_f32(&node_states[6]);
            let (a, r) = check_parity(
                "gdp_step_tree_out",
                &ref_tree_out,
                &mut got_to,
                3e-3,
                3e-3,
                false,
            )?;
            let (a2, r2) = check_parity(
                "gdp_commit_node6_state",
                &ref_node6_state,
                &mut got_cs,
                3e-3,
                3e-3,
                false,
            )?;
            worst_abs = worst_abs.max(a).max(a2);
            worst_rel = worst_rel.max(r).max(r2);
            cases += 2;
        }
    }

    // -----------------------------------------------------------------------
    // G2: 3-Stream Wide Residual (`read`, `read_rmsnorm`, `write`, `write_read_rmsnorm`)
    // -----------------------------------------------------------------------
    {
        const NUM_STREAMS: usize = 3;
        const HIDDEN: usize = 256;
        const MAX_FORGET: f32 = 0.05;
        const EPS: f32 = 1e-6;

        for &tokens in &[1usize, 19] {
            let wshape = WideResidualShape::new(HIDDEN, tokens, NUM_STREAMS)
                .map_err(|e| gpu_err("wres shape", e))?;
            let init_streams = prng_f32(
                tokens * NUM_STREAMS * HIDDEN,
                0x7700_0001 + tokens as u64,
                0.7,
            );
            let update = prng_f32(tokens * HIDDEN, 0x7700_0002 + tokens as u64, 0.5);
            let extra = prng_f32(tokens * HIDDEN, 0x7700_0003 + tokens as u64, 0.3);
            let read_logit = vec![0.4f32, -0.3, 0.8];
            let write_logit = vec![-0.2f32, 0.5, -0.6];
            let ret_logit = vec![1.2f32, -0.5, 0.3];
            let norm_w = prng_f32(HIDDEN, 0x7700_0004, 1.0);

            let st_buf = device
                .buffer_from_bytes(&f32_bytes(&init_streams))
                .map_err(|e| gpu_err("wres st", e))?;
            let up_buf = device
                .buffer_from_bytes(&f32_bytes(&update))
                .map_err(|e| gpu_err("wres up", e))?;
            let ex_buf = device
                .buffer_from_bytes(&f32_bytes(&extra))
                .map_err(|e| gpu_err("wres ex", e))?;
            let rl_buf = device
                .buffer_from_bytes(&f32_bytes(&read_logit))
                .map_err(|e| gpu_err("wres rl", e))?;
            let wl_buf = device
                .buffer_from_bytes(&f32_bytes(&write_logit))
                .map_err(|e| gpu_err("wres wl", e))?;
            let ret_buf = device
                .buffer_from_bytes(&f32_bytes(&ret_logit))
                .map_err(|e| gpu_err("wres ret", e))?;
            let nw_buf = device
                .buffer_from_bytes(&f32_bytes(&norm_w))
                .map_err(|e| gpu_err("wres nw", e))?;
            let out_buf = device
                .buffer(tokens * HIDDEN * size_of::<f32>())
                .map_err(|e| gpu_err("wres out", e))?;

            // Standalone read + read_rmsnorm + write + fused write_read_rmsnorm
            let init_streams_f64 = to_f64(&init_streams);
            let update_f64 = to_f64(&update);
            let extra_f64 = to_f64(&extra);
            let read_logit_f64 = to_f64(&read_logit);
            let write_logit_f64 = to_f64(&write_logit);
            let ret_logit_f64 = to_f64(&ret_logit);
            let norm_w_f64 = to_f64(&norm_w);

            let ref_read = to_f32(&wide_residual_read_reference_f64(
                &init_streams_f64,
                &read_logit_f64,
                None,
                HIDDEN,
                tokens,
                f64::from(EPS),
            ));
            let ref_read_norm = to_f32(&wide_residual_read_reference_f64(
                &init_streams_f64,
                &read_logit_f64,
                Some(&norm_w_f64),
                HIDDEN,
                tokens,
                f64::from(EPS),
            ));
            let enc = device.encode().map_err(|e| gpu_err("wres enc1", e))?;
            encode_wide_residual_read(&enc, wshape, &st_buf, &rl_buf, &out_buf)
                .map_err(|e| gpu_err("wres read", e))?;
            enc.finish().map_err(|e| gpu_err("wres fin1", e))?;
            let mut got = out_buf.read_f32().map_err(|e| gpu_err("wres r1", e))?;
            let (a, r) = check_parity(
                &format!("wide_residual_read(T={tokens})"),
                &ref_read,
                &mut got,
                1e-4,
                1e-4,
                false,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;

            let enc = device.encode().map_err(|e| gpu_err("wres enc2", e))?;
            encode_wide_residual_read_rmsnorm(
                &enc, wshape, &st_buf, &rl_buf, &nw_buf, &out_buf, EPS,
            )
            .map_err(|e| gpu_err("wres read_norm", e))?;
            enc.finish().map_err(|e| gpu_err("wres fin2", e))?;
            let mut got = out_buf.read_f32().map_err(|e| gpu_err("wres r2", e))?;
            let (a, r) = check_parity(
                &format!("wide_residual_read_rmsnorm(T={tokens})"),
                &ref_read_norm,
                &mut got,
                2e-4,
                2e-4,
                false,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;

            let mut ref_st_f64 = init_streams_f64.clone();
            wide_residual_write_reference_f64(
                &mut ref_st_f64,
                &update_f64,
                Some(&extra_f64),
                &write_logit_f64,
                &ret_logit_f64,
                HIDDEN,
                tokens,
                f64::from(MAX_FORGET),
            );
            let ref_st = to_f32(&ref_st_f64);
            let ref_post_norm = to_f32(&wide_residual_read_reference_f64(
                &ref_st_f64,
                &read_logit_f64,
                Some(&norm_w_f64),
                HIDDEN,
                tokens,
                f64::from(EPS),
            ));

            // Check standalone write on a copy, then fused write_read_rmsnorm on st_buf.
            let st_buf2 = device
                .buffer_from_bytes(&f32_bytes(&init_streams))
                .map_err(|e| gpu_err("wres st2", e))?;
            let enc = device.encode().map_err(|e| gpu_err("wres enc3", e))?;
            encode_wide_residual_write(
                &enc,
                wshape,
                &st_buf2,
                &up_buf,
                Some(&ex_buf),
                &wl_buf,
                &ret_buf,
                MAX_FORGET,
            )
            .map_err(|e| gpu_err("wres write", e))?;
            encode_wide_residual_write_read_rmsnorm(
                &enc,
                wshape,
                &st_buf,
                &up_buf,
                Some(&ex_buf),
                &wl_buf,
                &ret_buf,
                &rl_buf,
                &nw_buf,
                &out_buf,
                MAX_FORGET,
                EPS,
            )
            .map_err(|e| gpu_err("wres fused", e))?;
            enc.finish().map_err(|e| gpu_err("wres fin3", e))?;
            let mut got_st2 = st_buf2
                .read_f32()
                .map_err(|e| gpu_err("wres read st2", e))?;
            let mut got_st = st_buf.read_f32().map_err(|e| gpu_err("wres read st", e))?;
            let mut got_out = out_buf
                .read_f32()
                .map_err(|e| gpu_err("wres read out", e))?;
            let (a1, r1) = check_parity(
                &format!("wide_residual_write(T={tokens})"),
                &ref_st,
                &mut got_st2,
                1e-4,
                1e-4,
                false,
            )?;
            let (a2, r2) = check_parity(
                &format!("wide_residual_fused_streams(T={tokens})"),
                &ref_st,
                &mut got_st,
                1e-4,
                1e-4,
                false,
            )?;
            let (a3, r3) = check_parity(
                &format!("wide_residual_fused_out(T={tokens})"),
                &ref_post_norm,
                &mut got_out,
                2e-4,
                2e-4,
                false,
            )?;
            worst_abs = worst_abs.max(a1).max(a2).max(a3);
            worst_rel = worst_rel.max(r1).max(r2).max(r3);
            cases += 3;
        }
    }

    // -----------------------------------------------------------------------
    // G3: Token-Level NoPE DSA Indexer (`topk = 2048` across `2040 -> 2100`)
    //     + `KvPagePool`-backed `dsa_mqa_paged_hd256_{bf16,int8}`
    // -----------------------------------------------------------------------
    {
        const IDX_HEADS: usize = 4;
        const IDX_DIM: usize = 128;
        const TOPK: usize = 2048;
        const START_POS: usize = 2040;
        const Q_TOKENS: usize = 60; // crosses 2040 -> 2099 (total_keys = 2100 > 2048)
        const TOTAL_KEYS: usize = START_POS + Q_TOKENS;
        const MICRO_BATCH: usize = 16;

        let k_raw = prng_f32(TOTAL_KEYS * IDX_DIM, 0xD5A0_0001, 0.5);
        let ln_w = prng_f32(IDX_DIM, 0xD5A0_0002, 1.0);
        let ln_b = prng_f32(IDX_DIM, 0xD5A0_0003, 0.05);
        let q_idx = prng_f32(Q_TOKENS * IDX_HEADS * IDX_DIM, 0xD5A0_0004, 0.5);
        let q_weights = prng_f32(Q_TOKENS * IDX_HEADS, 0xD5A0_0005, 0.5);

        let k_raw_buf = device
            .buffer_from_bytes(&f32_bytes(&k_raw))
            .map_err(|e| gpu_err("dsa k_raw", e))?;
        let ln_w_buf = device
            .buffer_from_bytes(&f32_bytes(&ln_w))
            .map_err(|e| gpu_err("dsa ln_w", e))?;
        let ln_b_buf = device
            .buffer_from_bytes(&f32_bytes(&ln_b))
            .map_err(|e| gpu_err("dsa ln_b", e))?;
        let k_cache_buf = device
            .buffer(TOTAL_KEYS * IDX_DIM * size_of::<u16>())
            .map_err(|e| gpu_err("dsa k_cache", e))?;
        let ln_out_buf = device
            .buffer(Q_TOKENS * IDX_DIM * size_of::<f32>())
            .map_err(|e| gpu_err("dsa ln_out", e))?;
        let q_idx_buf = device
            .buffer_from_bytes(&f32_bytes(&q_idx))
            .map_err(|e| gpu_err("dsa q_idx", e))?;
        let q_w_buf = device
            .buffer_from_bytes(&f32_bytes(&q_weights))
            .map_err(|e| gpu_err("dsa q_w", e))?;
        // Micro-batched scratch: only `MICRO_BATCH * score_stride` floats (never `Q_TOKENS * TOTAL_KEYS`).
        let dsa_shape = DsaTokNopeShape::new(Q_TOKENS, IDX_HEADS, START_POS, 0, TOPK, MICRO_BATCH)
            .map_err(|e| gpu_err("dsa tok shape", e))?;
        let score_scratch = device
            .buffer(dsa_shape.scratch_bytes())
            .map_err(|e| gpu_err("dsa score_scratch", e))?;
        let sel_idx_buf = device
            .buffer(Q_TOKENS * TOPK * size_of::<i32>())
            .map_err(|e| gpu_err("dsa sel_idx", e))?;
        let key_counts_buf = device
            .buffer(Q_TOKENS * size_of::<u32>())
            .map_err(|e| gpu_err("dsa key_counts", e))?;

        let enc = device.encode().map_err(|e| gpu_err("dsa tok enc", e))?;
        encode_dsa_tok_layernorm(
            &enc,
            &k_raw_buf
                .byte_slice(0, Q_TOKENS * IDX_DIM * size_of::<f32>())
                .map_err(|e| gpu_err("dsa ln slice", e))?,
            &ln_w_buf,
            &ln_b_buf,
            &ln_out_buf,
            Q_TOKENS,
            IDX_DIM,
            1e-6,
        )
        .map_err(|e| gpu_err("dsa tok ln", e))?;
        encode_dsa_tok_k_norm_store(
            &enc,
            &k_raw_buf,
            &ln_w_buf,
            &ln_b_buf,
            &k_cache_buf,
            TOTAL_KEYS,
            0,
            0,
            1e-6,
        )
        .map_err(|e| gpu_err("dsa tok k_store", e))?;
        encode_dsa_tok_nope_score_and_select(
            &enc,
            dsa_shape,
            &q_idx_buf,
            &q_w_buf,
            &k_cache_buf,
            &score_scratch,
            &sel_idx_buf,
            &key_counts_buf,
        )
        .map_err(|e| gpu_err("dsa tok score_select", e))?;
        enc.finish().map_err(|e| gpu_err("dsa tok fin", e))?;

        // CPU FP64 check on LayerNorm + exact key_counts across 2040 -> 2099 + top-2048 set on last token.
        let mut ref_k_norm = vec![0.0f64; TOTAL_KEYS * IDX_DIM];
        for t in 0..TOTAL_KEYS {
            let row = &k_raw[t * IDX_DIM..(t + 1) * IDX_DIM];
            let mu = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (IDX_DIM as f64);
            let var = row
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mu;
                    d * d
                })
                .sum::<f64>()
                / (IDX_DIM as f64);
            let inv = 1.0 / (var + 1e-6).sqrt();
            for d in 0..IDX_DIM {
                ref_k_norm[t * IDX_DIM + d] =
                    (f64::from(row[d]) - mu) * inv * f64::from(ln_w[d]) + f64::from(ln_b[d]);
            }
        }
        let ref_ln_f32: Vec<f32> = ref_k_norm[..Q_TOKENS * IDX_DIM]
            .iter()
            .map(|&v| v as f32)
            .collect();
        let mut got_ln = ln_out_buf
            .read_f32()
            .map_err(|e| gpu_err("dsa read ln", e))?;
        let (a, r) = check_parity(
            "dsa_tok_layernorm",
            &ref_ln_f32,
            &mut got_ln,
            2e-4,
            2e-4,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;

        let got_counts = key_counts_buf
            .read_u32()
            .map_err(|e| gpu_err("dsa read counts", e))?;
        for (t, &got_c) in got_counts.iter().enumerate().take(Q_TOKENS) {
            let seq_len = START_POS + t + 1;
            let want_c = seq_len.min(TOPK) as u32;
            if got_c != want_c {
                return Err(format!(
                    "dsa_tok_select key_counts[{t}]: expected {want_c}, got {got_c}"
                ));
            }
        }
        // Check last token (t = 59, seq_len = 2100 > 2048): every selected index must be valid,
        // distinct, and have score >= the 2048th largest FP64 score (minus tiny FP16 rounding margin).
        let sel_raw = sel_idx_buf.read_bytes();
        let last_t = Q_TOKENS - 1;
        let last_off = last_t * TOPK * size_of::<i32>();
        let got_sel: Vec<i32> = sel_raw[last_off..last_off + TOPK * size_of::<i32>()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        let unique: HashSet<i32> = got_sel.iter().copied().collect();
        if unique.len() != TOPK
            || got_sel
                .iter()
                .any(|&idx| idx < 0 || idx >= TOTAL_KEYS as i32)
        {
            return Err(format!(
                "dsa_tok_select(seq_len=2100,topk=2048): invalid/duplicate indices (unique={})",
                unique.len()
            ));
        }
        let inv_sqrt_d = 1.0 / (IDX_DIM as f64).sqrt();
        let inv_sqrt_h = 1.0 / (IDX_HEADS as f64).sqrt();
        let mut cpu_scores = vec![0.0f64; TOTAL_KEYS];
        for j in 0..TOTAL_KEYS {
            let mut sc = 0.0f64;
            for h in 0..IDX_HEADS {
                let mut dot = 0.0f64;
                for d in 0..IDX_DIM {
                    dot += f64::from(q_idx[(last_t * IDX_HEADS + h) * IDX_DIM + d])
                        * ref_k_norm[j * IDX_DIM + d];
                }
                let r_val = (dot * inv_sqrt_d).max(0.0);
                sc += (f64::from(q_weights[last_t * IDX_HEADS + h]) * inv_sqrt_h) * r_val;
            }
            cpu_scores[j] = sc;
        }
        let mut sorted_scores = cpu_scores.clone();
        sorted_scores.sort_by(|a, b| b.total_cmp(a));
        let kth_score = sorted_scores[TOPK - 1];
        for &idx in &got_sel {
            if cpu_scores[idx as usize] + 2e-2 < kth_score {
                return Err(format!(
                    "dsa_tok_select: selected idx {idx} has score {} < kth_score {kth_score}",
                    cpu_scores[idx as usize]
                ));
            }
        }
        cases += 1;

        // G3a-det: Tied-score (0.0f / identical NoPE keys) determinism + NaN-key rejection test
        // in `dsa_tok_select_topk_i32`.
        {
            const TIE_KEYS: usize = 2560;
            const TIE_TOPK: usize = 2048;
            const TIE_Q: usize = 2;
            const TIE_P0: usize = TIE_KEYS - TIE_Q;
            let tie_shape = DsaTokNopeShape::new(TIE_Q, IDX_HEADS, TIE_P0, 0, TIE_TOPK, 16)
                .map_err(|e| gpu_err("dsa tie shape", e))?;
            let zero_q = vec![0.0f32; TIE_Q * IDX_HEADS * IDX_DIM];
            let one_w = vec![1.0f32; TIE_Q * IDX_HEADS];
            let zero_k_f16 = vec![0u16; TIE_KEYS * IDX_DIM];
            let zq_b = device
                .buffer_from_bytes(&f32_bytes(&zero_q))
                .map_err(|e| gpu_err("dsa tie q", e))?;
            let ow_b = device
                .buffer_from_bytes(&f32_bytes(&one_w))
                .map_err(|e| gpu_err("dsa tie w", e))?;
            let zk_b = device
                .buffer_from_bytes(&u16_bytes(&zero_k_f16))
                .map_err(|e| gpu_err("dsa tie k", e))?;
            let t_scr = device
                .buffer(tie_shape.scratch_bytes())
                .map_err(|e| gpu_err("dsa tie scr", e))?;
            let t_cnt = device
                .buffer(TIE_Q * size_of::<u32>())
                .map_err(|e| gpu_err("dsa tie cnt", e))?;

            let mut prev_sel: Option<Vec<i32>> = None;
            for run in 0..3 {
                let t_idx = device
                    .buffer(TIE_Q * TIE_TOPK * size_of::<i32>())
                    .map_err(|e| gpu_err("dsa tie idx", e))?;
                let enc = device.encode().map_err(|e| gpu_err("dsa tie enc", e))?;
                encode_dsa_tok_nope_score_and_select(
                    &enc, tie_shape, &zq_b, &ow_b, &zk_b, &t_scr, &t_idx, &t_cnt,
                )
                .map_err(|e| gpu_err("dsa tie disp", e))?;
                enc.finish().map_err(|e| gpu_err("dsa tie fin", e))?;
                let raw = t_idx.read_bytes();
                let got: Vec<i32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| i32::from_le_bytes(c))
                    .collect();
                // Deterministic prefix-scan tie-breaker must emit exact ascending `0..TIE_TOPK`.
                for t in 0..TIE_Q {
                    let slice = &got[t * TIE_TOPK..(t + 1) * TIE_TOPK];
                    for (pos, &val) in slice.iter().enumerate() {
                        if val != pos as i32 {
                            return Err(format!(
                                "dsa_tok_select_tie_determinism(run={run},t={t},pos={pos}): expected {pos}, got {val}"
                            ));
                        }
                    }
                }
                if let Some(prev) = &prev_sel {
                    if *prev != got {
                        return Err(format!(
                            "dsa_tok_select_tie_determinism: run {run} differed from prior run"
                        ));
                    }
                }
                prev_sel = Some(got);
            }
            cases += 1;

            // NaN-key rejection: poison keys 0..4 with FP16 QNaN (0x7E00) while keys 4..64 are
            // valid finite keys; top-16 must NEVER select any NaN key.
            const NAN_KEYS: usize = 64;
            const NAN_TOPK: usize = 16;
            let nan_shape = DsaTokNopeShape::new(1, IDX_HEADS, NAN_KEYS - 1, 0, NAN_TOPK, 16)
                .map_err(|e| gpu_err("dsa nan shape", e))?;
            let nan_q = vec![1.0f32; IDX_HEADS * IDX_DIM];
            let nan_w = vec![1.0f32; IDX_HEADS];
            let mut nan_k_f16 = vec![f32_to_f16_bits(0.25); NAN_KEYS * IDX_DIM];
            for bad in 0..4 {
                for d in 0..IDX_DIM {
                    nan_k_f16[bad * IDX_DIM + d] = F16_QNAN_POISON;
                }
            }
            let nq_b = device
                .buffer_from_bytes(&f32_bytes(&nan_q))
                .map_err(|e| gpu_err("dsa nan q", e))?;
            let nw_b = device
                .buffer_from_bytes(&f32_bytes(&nan_w))
                .map_err(|e| gpu_err("dsa nan w", e))?;
            let nk_b = device
                .buffer_from_bytes(&u16_bytes(&nan_k_f16))
                .map_err(|e| gpu_err("dsa nan k", e))?;
            let n_scr = device
                .buffer(nan_shape.scratch_bytes())
                .map_err(|e| gpu_err("dsa nan scr", e))?;
            let n_idx = device
                .buffer(NAN_TOPK * size_of::<i32>())
                .map_err(|e| gpu_err("dsa nan idx", e))?;
            let n_cnt = device
                .buffer(size_of::<u32>())
                .map_err(|e| gpu_err("dsa nan cnt", e))?;
            let enc = device.encode().map_err(|e| gpu_err("dsa nan enc", e))?;
            encode_dsa_tok_nope_score_and_select(
                &enc, nan_shape, &nq_b, &nw_b, &nk_b, &n_scr, &n_idx, &n_cnt,
            )
            .map_err(|e| gpu_err("dsa nan disp", e))?;
            enc.finish().map_err(|e| gpu_err("dsa nan fin", e))?;
            let raw = n_idx.read_bytes();
            let got: Vec<i32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            if got.iter().any(|&idx| (0..4).contains(&idx)) {
                return Err(format!(
                    "dsa_tok_select_nan_rejection: NaN key ranked into top-{NAN_TOPK}: {got:?}"
                ));
            }
            cases += 1;
        }

        // G3b: Paged MQA `dsa_mqa_paged_hd256_{bf16,int8}` on `KvPagePool` (`16 Q / 1 KV`, `hd = 256`, NoPE)
        const MQA_Q_HEADS: usize = 16;
        const MQA_KV_HEADS: usize = 1;
        const MQA_HD: usize = 256;
        const MQA_PAGE_SIZE: usize = 16;
        const MQA_NUM_PAGES: usize = 6; // 96 positions capacity
        const MQA_CONTEXT: usize = 73; // unaligned context length across 5 pages
        const MQA_TOPK: usize = 37;

        let page_table: Vec<u32> = vec![4, 1, 5, 0, 2, 3]; // shuffled non-contiguous physical pages
        let pt_buf = device
            .buffer_from_bytes(&u32_bytes(&page_table))
            .map_err(|e| gpu_err("mqa pt", e))?;
        let k_mqa = prng_f32(MQA_CONTEXT * MQA_HD, 0xD5A1_0001, 0.35);
        let v_mqa = prng_f32(MQA_CONTEXT * MQA_HD, 0xD5A1_0002, 0.35);
        let v_mqa_buf = device
            .buffer_from_bytes(&f32_bytes(&v_mqa))
            .map_err(|e| gpu_err("mqa v", e))?;

        for format in [KvFormat::Bf16, KvFormat::Int8] {
            let layout = KvPoolLayout::new(format, 1, MQA_PAGE_SIZE, MQA_KV_HEADS, MQA_HD)
                .map_err(|e| gpu_err("mqa layout", e))?;
            let pool = KvPagePool::new(&device, layout, MQA_NUM_PAGES)
                .map_err(|e| gpu_err("mqa pool", e))?;
            // Write K and V into the shuffled physical pages.
            let enc = device
                .encode()
                .map_err(|e| gpu_err("mqa kv write enc", e))?;
            encode_cache_write_v_paged(
                &enc,
                layout,
                0,
                &v_mqa_buf,
                0,
                pool.buffer(),
                &pt_buf,
                MQA_CONTEXT,
                0,
            )
            .map_err(|e| gpu_err("mqa write v", e))?;
            enc.finish().map_err(|e| gpu_err("mqa kv write fin", e))?;

            // Populate K pages in the pool buffer directly with exact format encoding.
            let mut pool_bytes = pool.buffer().read_bytes();
            let k_base_off = layout.k_offset(0) as usize;
            let ks_base_off = layout.k_scale_offset(0) as usize;
            for pos in 0..MQA_CONTEXT {
                let phys = page_table[pos / MQA_PAGE_SIZE] as usize;
                let in_page = pos % MQA_PAGE_SIZE;
                let slot_base = phys * layout.slot_bytes();
                let src = &k_mqa[pos * MQA_HD..(pos + 1) * MQA_HD];
                match format {
                    KvFormat::Bf16 => {
                        let dst_off = slot_base + k_base_off + in_page * MQA_HD * size_of::<u16>();
                        for (d, &val) in src.iter().enumerate() {
                            let b = f32_to_bf16_bits(val).to_le_bytes();
                            pool_bytes[dst_off + d * 2] = b[0];
                            pool_bytes[dst_off + d * 2 + 1] = b[1];
                        }
                    }
                    KvFormat::Int8 => {
                        let amax = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                        let inv = 1.0 / scale;
                        let dst_off = slot_base + k_base_off + in_page * MQA_HD;
                        for (d, &val) in src.iter().enumerate() {
                            let qv = (val * inv).round().clamp(-127.0, 127.0) as i8;
                            pool_bytes[dst_off + d] = qv as u8;
                        }
                        let sc_off = slot_base + ks_base_off + in_page * size_of::<f32>();
                        pool_bytes[sc_off..sc_off + 4].copy_from_slice(&scale.to_le_bytes());
                    }
                    KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
                }
            }
            pool.buffer()
                .clone()
                .write_bytes(&pool_bytes)
                .map_err(|e| gpu_err("mqa write k pool", e))?;

            for &mqa_tokens in &[1usize, 5, 19] {
                let q_mqa = prng_f32(
                    mqa_tokens * MQA_Q_HEADS * MQA_HD,
                    0xD5A2_0000 + mqa_tokens as u64,
                    0.35,
                );
                let p0 = MQA_CONTEXT - mqa_tokens;
                let mut sel_indices = vec![0i32; mqa_tokens * MQA_TOPK];
                let mut counts = vec![0u32; mqa_tokens];
                for t in 0..mqa_tokens {
                    let seq_len = p0 + t + 1;
                    let c = MQA_TOPK.min(seq_len - (t % 5));
                    counts[t] = c as u32;
                    for i in 0..c {
                        sel_indices[t * MQA_TOPK + i] = ((i * 2 + t) % seq_len) as i32;
                    }
                }
                let mut sel_gpu = sel_indices.clone();
                if inject_perturbation && format == KvFormat::Bf16 && mqa_tokens == 1 {
                    // Negative control: perturb top-k token index 0 -> different causal KV token!
                    sel_gpu[0] = (sel_gpu[0] + 17) % (p0 + 1) as i32;
                }
                let q_b = device
                    .buffer_from_bytes(&f32_bytes(&q_mqa))
                    .map_err(|e| gpu_err("mqa q_b", e))?;
                let sel_bytes: Vec<u8> = sel_gpu.iter().flat_map(|v| v.to_le_bytes()).collect();
                let sel_b = device
                    .buffer_from_bytes(&sel_bytes)
                    .map_err(|e| gpu_err("mqa sel_b", e))?;
                let cnt_b = device
                    .buffer_from_bytes(&u32_bytes(&counts))
                    .map_err(|e| gpu_err("mqa cnt_b", e))?;
                let out_b = device
                    .buffer(mqa_tokens * MQA_Q_HEADS * MQA_HD * size_of::<f32>())
                    .map_err(|e| gpu_err("mqa out_b", e))?;

                let scale = 1.0f32 / (MQA_HD as f32).sqrt();
                let label = format!("dsa_mqa_paged_hd256({format:?},T={mqa_tokens})");
                let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
                encode_dsa_mqa_paged_hd256(
                    &enc,
                    &layout,
                    DsaMqaPagedLaunch {
                        layer: 0,
                        qheads: MQA_Q_HEADS,
                        tokens: mqa_tokens,
                        q_stride: MQA_Q_HEADS * MQA_HD,
                        out_stride: MQA_Q_HEADS * MQA_HD,
                        p0: MQA_CONTEXT - mqa_tokens,
                        topk: MQA_TOPK,
                        use_indices: true,
                        scale,
                    },
                    &q_b,
                    pool.buffer(),
                    &pt_buf,
                    &sel_b,
                    &cnt_b,
                    &out_b,
                )
                .map_err(|e| gpu_err(&label, e))?;
                enc.finish().map_err(|e| gpu_err(&label, e))?;

                // Exact FP64 MQA reference
                let mut want = vec![0.0f32; mqa_tokens * MQA_Q_HEADS * MQA_HD];
                for t in 0..mqa_tokens {
                    let c = counts[t] as usize;
                    for qh in 0..MQA_Q_HEADS {
                        let qr = &q_mqa
                            [(t * MQA_Q_HEADS + qh) * MQA_HD..(t * MQA_Q_HEADS + qh + 1) * MQA_HD];
                        let mut logits = vec![0.0f64; c];
                        let mut mx = f64::NEG_INFINITY;
                        for i in 0..c {
                            let pos = sel_indices[t * MQA_TOPK + i] as usize;
                            let kr = &k_mqa[pos * MQA_HD..(pos + 1) * MQA_HD];
                            let mut dot = 0.0f64;
                            for d in 0..MQA_HD {
                                dot += f64::from(qr[d]) * f64::from(kr[d]);
                            }
                            let l = dot * f64::from(scale);
                            logits[i] = l;
                            mx = mx.max(l);
                        }
                        let mut sum_w = 0.0f64;
                        let mut acc = vec![0.0f64; MQA_HD];
                        for i in 0..c {
                            let w = (logits[i] - mx).exp();
                            sum_w += w;
                            let pos = sel_indices[t * MQA_TOPK + i] as usize;
                            let vr = &v_mqa[pos * MQA_HD..(pos + 1) * MQA_HD];
                            for d in 0..MQA_HD {
                                acc[d] += w * f64::from(vr[d]);
                            }
                        }
                        for d in 0..MQA_HD {
                            want[(t * MQA_Q_HEADS + qh) * MQA_HD + d] = (acc[d] / sum_w) as f32;
                        }
                    }
                }
                let mut got = out_b.read_f32().map_err(|e| gpu_err(&label, e))?;
                let (t_abs, t_rel) = match format {
                    KvFormat::Bf16 => (1.0e-2, 2.0e-2),
                    KvFormat::Int8 => (2.5e-2, 3.5e-2),
                    KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
                };
                let (a, r) = check_parity(&label, &want, &mut got, t_abs, t_rel, false)?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // G3c: Tier-1 General Metal 4 Paged GQA/MQA Sparse+Dense Attention
    //      (`HD in {128, 256}`, `Bf16` & `Int8`, multiple `(q_heads, kv_heads)`
    //      shapes, dense + sparse + shuffled pages + `-1` sentinels + all-`-1`
    //      split + out-of-range causal indices + per-KV-head indices +
    //      multi-lane `PagedGqaSparseRowDesc`)
    // -----------------------------------------------------------------------
    if device.supports_paged_gqa_sparse_tensor() {
        for &kname in PAGED_GQA_SPARSE_TENSOR_KERNELS {
            let max_tg = device
                .max_threads_per_threadgroup(kname)
                .ok_or_else(|| format!("missing Metal 4 pipeline {kname}"))?;
            if max_tg < 768 {
                return Err(format!(
                    "{kname} crossed occupancy ceiling: max_threads_per_threadgroup={max_tg} < 768"
                ));
            }
        }

        // Helper to write K and V into shuffled `KvPagePool` pages for any `(kv_heads, head_dim, format)`.
        let fill_kv_pool = |pool: &KvPagePool,
                            layout: &KvPoolLayout,
                            page_table: &[u32],
                            k_data: &[f32],
                            v_data: &[f32],
                            total_pos: usize|
         -> Result<(), String> {
            let kv_heads = layout.kv_heads;
            let hd = layout.head_dim;
            let page_size = layout.page_size;
            let mut bytes = pool.buffer().read_bytes();
            let k_off_base = layout.k_offset(0) as usize;
            let v_off_base = layout.v_offset(0) as usize;
            let ks_off_base = layout.k_scale_offset(0) as usize;
            let vs_off_base = layout.v_scale_offset(0) as usize;
            for pos in 0..total_pos {
                let phys = page_table[pos / page_size] as usize;
                let in_page = pos % page_size;
                let slot_base = phys * layout.slot_bytes();
                for kvh in 0..kv_heads {
                    let k_src =
                        &k_data[(pos * kv_heads + kvh) * hd..(pos * kv_heads + kvh + 1) * hd];
                    let v_src =
                        &v_data[(pos * kv_heads + kvh) * hd..(pos * kv_heads + kvh + 1) * hd];
                    let head_slot = in_page * kv_heads + kvh;
                    match layout.format {
                        KvFormat::Bf16 => {
                            let kd = slot_base + k_off_base + head_slot * hd * 2;
                            let vd = slot_base + v_off_base + head_slot * hd * 2;
                            for d in 0..hd {
                                let kb = f32_to_bf16_bits(k_src[d]).to_le_bytes();
                                bytes[kd + d * 2] = kb[0];
                                bytes[kd + d * 2 + 1] = kb[1];
                                let vb = f32_to_bf16_bits(v_src[d]).to_le_bytes();
                                bytes[vd + d * 2] = vb[0];
                                bytes[vd + d * 2 + 1] = vb[1];
                            }
                        }
                        KvFormat::Int8 => {
                            let k_amax = k_src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                            let k_sc = if k_amax > 0.0 { k_amax / 127.0 } else { 1.0 };
                            let v_amax = v_src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                            let v_sc = if v_amax > 0.0 { v_amax / 127.0 } else { 1.0 };
                            let kd = slot_base + k_off_base + head_slot * hd;
                            let vd = slot_base + v_off_base + head_slot * hd;
                            for d in 0..hd {
                                bytes[kd + d] =
                                    (k_src[d] / k_sc).round().clamp(-127.0, 127.0) as i8 as u8;
                                bytes[vd + d] =
                                    (v_src[d] / v_sc).round().clamp(-127.0, 127.0) as i8 as u8;
                            }
                            let ks = slot_base + ks_off_base + head_slot * 4;
                            let vs = slot_base + vs_off_base + head_slot * 4;
                            bytes[ks..ks + 4].copy_from_slice(&k_sc.to_le_bytes());
                            bytes[vs..vs + 4].copy_from_slice(&v_sc.to_le_bytes());
                        }
                        KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
                    }
                }
            }
            pool.buffer()
                .clone()
                .write_bytes(&bytes)
                .map_err(|e| gpu_err("pgqa write pool", e))
        };

        // Exact FP64 causal reference supporting dense, sparse (`-1` sentinels, causal
        // `pos < seq_len`), shared & per-KV-head `topk_indices`, and arbitrary `(q_heads, kv_heads)`.
        #[allow(clippy::too_many_arguments)]
        let pgqa_ref_f64 = |q_data: &[f32],
                            k_data: &[f32],
                            v_data: &[f32],
                            seq_lens: &[usize],
                            topk_rows: &[usize],
                            topk_indices: Option<&[i32]>,
                            topk: usize,
                            index_kv_heads: usize,
                            q_heads: usize,
                            kv_heads: usize,
                            hd: usize,
                            scale: f32|
         -> Vec<f32> {
            let tokens = seq_lens.len();
            let group_size = q_heads / kv_heads;
            let mut want = vec![0.0f32; tokens * q_heads * hd];
            for t in 0..tokens {
                let seq_len = seq_lens[t];
                let is_sparse = topk_indices.is_some() && seq_len > topk;
                let attend_len = if is_sparse { topk } else { seq_len };
                let tr = topk_rows[t];
                for qh in 0..q_heads {
                    let kvh = qh / group_size;
                    let qr = &q_data[(t * q_heads + qh) * hd..(t * q_heads + qh + 1) * hd];
                    let mut valid_pos = Vec::new();
                    let mut logits = Vec::new();
                    let mut mx = f64::NEG_INFINITY;
                    for j in 0..attend_len {
                        let raw_pos = if let Some(idx_slice) = topk_indices.filter(|_| is_sparse) {
                            let base = if index_kv_heads > 1 {
                                (tr * kv_heads + kvh) * topk
                            } else {
                                tr * topk
                            };
                            idx_slice[base + j]
                        } else {
                            j as i32
                        };
                        if raw_pos < 0 || (raw_pos as usize) >= seq_len {
                            continue;
                        }
                        let pos = raw_pos as usize;
                        let kr =
                            &k_data[(pos * kv_heads + kvh) * hd..(pos * kv_heads + kvh + 1) * hd];
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += f64::from(qr[d]) * f64::from(kr[d]);
                        }
                        let l = dot * f64::from(scale);
                        mx = mx.max(l);
                        valid_pos.push(pos);
                        logits.push(l);
                    }
                    if valid_pos.is_empty() {
                        continue;
                    }
                    let mut sum_w = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for (idx_i, &pos) in valid_pos.iter().enumerate() {
                        let w = (logits[idx_i] - mx).exp();
                        sum_w += w;
                        let vr =
                            &v_data[(pos * kv_heads + kvh) * hd..(pos * kv_heads + kvh + 1) * hd];
                        for d in 0..hd {
                            acc[d] += w * f64::from(vr[d]);
                        }
                    }
                    for d in 0..hd {
                        want[(t * q_heads + qh) * hd + d] = (acc[d] / sum_w) as f32;
                    }
                }
            }
            want
        };

        // 1. Matrix sweep: HD in {128, 256} x Format in {Bf16, Int8} x Shapes {(16,1), (16,2), (12,1), (8,8)}
        //    covering dense, sparse, shuffled pages, `-1` sentinels, all-`-1` split, and out-of-range causal indices!
        const PGQA_PAGE_SIZE: usize = 32;
        const PGQA_NUM_PAGES: usize = 8; // 256 tokens capacity
        const PGQA_CTX: usize = 211; // > 192 so sparse (topk=192) triggers 3 splits of 64 keys!
        const PGQA_TOPK: usize = 192;
        let shuffled_pt: Vec<u32> = vec![6, 2, 7, 0, 4, 1, 5, 3];
        let shuffled_pt_buf = device
            .buffer_from_bytes(&u32_bytes(&shuffled_pt))
            .map_err(|e| gpu_err("pgqa pt", e))?;

        for &hd in &[128usize, 256] {
            let scale = 1.0f32 / (hd as f32).sqrt();
            for &format in &[KvFormat::Bf16, KvFormat::Int8] {
                let (t_abs, t_rel) = match format {
                    KvFormat::Bf16 => (1.5e-2, 2.5e-2),
                    KvFormat::Int8 => (3.0e-2, 4.0e-2),
                    KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
                };
                for &(q_heads, kv_heads, index_kv_heads) in &[
                    (16usize, 1usize, 1usize),
                    (16, 2, 2), // per-KV-head sparse indices!
                    (12, 1, 1), // partial Q tile (< 16)
                    (8, 8, 1),  // MHA (group_size = 1) with shared indices
                ] {
                    let layout = KvPoolLayout::new(format, 1, PGQA_PAGE_SIZE, kv_heads, hd)
                        .map_err(|e| gpu_err("pgqa layout", e))?;
                    let pool = KvPagePool::new(&device, layout, PGQA_NUM_PAGES)
                        .map_err(|e| gpu_err("pgqa pool", e))?;
                    let seed_base = (hd as u64) * 1000
                        + (q_heads as u64) * 31
                        + (kv_heads as u64) * 7
                        + if format == KvFormat::Int8 { 500 } else { 0 };
                    let k_data = prng_f32(PGQA_CTX * kv_heads * hd, 0xA000_0000 + seed_base, 0.35);
                    let v_data = prng_f32(PGQA_CTX * kv_heads * hd, 0xB000_0000 + seed_base, 0.35);
                    fill_kv_pool(&pool, &layout, &shuffled_pt, &k_data, &v_data, PGQA_CTX)?;

                    // 1a. Dense causal (`tokens = 1` Split-KV when `base_tgs < 64`, `seq_len = 211`)
                    {
                        let tokens = 1usize;
                        let p0 = PGQA_CTX - 1;
                        let q_data = prng_f32(tokens * q_heads * hd, 0xC000_0000 + seed_base, 0.35);
                        let q_buf = device
                            .buffer_from_bytes(&f32_bytes(&q_data))
                            .map_err(|e| gpu_err("pgqa dense q", e))?;
                        let out_buf = device
                            .buffer(tokens * q_heads * hd * size_of::<f32>())
                            .map_err(|e| gpu_err("pgqa dense out", e))?;
                        let label = format!(
                            "paged_gqa_sparse_dense(hd={hd},{format:?},qh={q_heads},kvh={kv_heads})"
                        );
                        let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
                        encode_paged_gqa_sparse_tensor(
                            &enc,
                            &layout,
                            PagedGqaSparseTensorLaunch {
                                layer: 0,
                                q_heads,
                                kv_heads,
                                head_dim: hd,
                                tokens,
                                q_stride: q_heads * hd,
                                out_stride: q_heads * hd,
                                p0,
                                max_seq_len: p0 + tokens,
                                topk: 0,
                                use_indices: false,
                                use_key_counts: false,
                                index_kv_heads: 1,
                                scale,
                            },
                            &q_buf,
                            pool.buffer(),
                            &shuffled_pt_buf,
                            None,
                            None,
                            None,
                            &out_buf,
                        )
                        .map_err(|e| gpu_err(&label, e))?;
                        enc.finish().map_err(|e| gpu_err(&label, e))?;

                        let want = pgqa_ref_f64(
                            &q_data,
                            &k_data,
                            &v_data,
                            &[p0 + 1],
                            &[0],
                            None,
                            0,
                            1,
                            q_heads,
                            kv_heads,
                            hd,
                            scale,
                        );
                        let mut got = out_buf.read_f32().map_err(|e| gpu_err(&label, e))?;
                        let (a, r) = check_parity(&label, &want, &mut got, t_abs, t_rel, false)?;
                        worst_abs = worst_abs.max(a);
                        worst_rel = worst_rel.max(r);
                        cases += 1;
                    }

                    // 1b. Sparse causal with `-1` sentinels, an ENTIRE all-`-1` split (`64..128`),
                    //     an entire all-`-1` row (`t = 1`), and out-of-range causal indices (`>= seq_len`)!
                    {
                        let tokens = 3usize;
                        let p0 = PGQA_CTX - tokens; // seq_lens = [209, 210, 211], all > topk=192
                        let q_data = prng_f32(tokens * q_heads * hd, 0xD000_0000 + seed_base, 0.35);
                        let mut indices = vec![-1i32; tokens * index_kv_heads * PGQA_TOPK];
                        for t in 0..tokens {
                            let seq_len = p0 + t + 1;
                            for ikv in 0..index_kv_heads {
                                let base = (t * index_kv_heads + ikv) * PGQA_TOPK;
                                if t == 1 {
                                    // Row 1: ALL `-1` sentinels across all splits -> must output exact `0.0f` (zero NaNs!).
                                    continue;
                                }
                                for j in 0..PGQA_TOPK {
                                    if (64..128).contains(&j) {
                                        // Split 1 (`64..128`): ALL `-1` sentinels -> tests empty-split NaN guard!
                                        indices[base + j] = -1;
                                    } else if j % 11 == 0 {
                                        indices[base + j] = -1;
                                    } else if j % 17 == 0 {
                                        // Out-of-range future causal index -> must be masked (`pos >= seq_len`)!
                                        indices[base + j] = (seq_len + (j % 5)) as i32;
                                    } else {
                                        indices[base + j] =
                                            ((j * 3 + ikv * 29 + t * 7) % seq_len) as i32;
                                    }
                                }
                            }
                        }
                        let mut gpu_indices = indices.clone();
                        if inject_perturbation
                            && hd == 128
                            && format == KvFormat::Bf16
                            && q_heads == 16
                            && kv_heads == 2
                        {
                            // Negative control: swap valid sparse index 1 on row 0 KV head 0.
                            gpu_indices[1] = ((gpu_indices[1] + 23) % (p0 + 1) as i32).max(0);
                        }
                        let q_buf = device
                            .buffer_from_bytes(&f32_bytes(&q_data))
                            .map_err(|e| gpu_err("pgqa sparse q", e))?;
                        let idx_bytes: Vec<u8> =
                            gpu_indices.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let idx_buf = device
                            .buffer_from_bytes(&idx_bytes)
                            .map_err(|e| gpu_err("pgqa sparse idx", e))?;
                        let out_buf = device
                            .buffer(tokens * q_heads * hd * size_of::<f32>())
                            .map_err(|e| gpu_err("pgqa sparse out", e))?;
                        let label = format!(
                            "paged_gqa_sparse_edge(hd={hd},{format:?},qh={q_heads},kvh={kv_heads},ikv={index_kv_heads})"
                        );
                        let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
                        encode_paged_gqa_sparse_tensor(
                            &enc,
                            &layout,
                            PagedGqaSparseTensorLaunch {
                                layer: 0,
                                q_heads,
                                kv_heads,
                                head_dim: hd,
                                tokens,
                                q_stride: q_heads * hd,
                                out_stride: q_heads * hd,
                                p0,
                                max_seq_len: p0 + tokens,
                                topk: PGQA_TOPK,
                                use_indices: true,
                                use_key_counts: false,
                                index_kv_heads,
                                scale,
                            },
                            &q_buf,
                            pool.buffer(),
                            &shuffled_pt_buf,
                            Some(&idx_buf),
                            None,
                            None,
                            &out_buf,
                        )
                        .map_err(|e| gpu_err(&label, e))?;
                        enc.finish().map_err(|e| gpu_err(&label, e))?;

                        let seq_lens: Vec<usize> = (0..tokens).map(|t| p0 + t + 1).collect();
                        let topk_rows: Vec<usize> = (0..tokens).collect();
                        let want = pgqa_ref_f64(
                            &q_data,
                            &k_data,
                            &v_data,
                            &seq_lens,
                            &topk_rows,
                            Some(&indices),
                            PGQA_TOPK,
                            index_kv_heads,
                            q_heads,
                            kv_heads,
                            hd,
                            scale,
                        );
                        let mut got = out_buf.read_f32().map_err(|e| gpu_err(&label, e))?;
                        // Verify all-`-1` row (`t = 1`) has zero NaNs and exact zeros.
                        let row1_start = q_heads * hd;
                        let row1_end = 2 * q_heads * hd;
                        if got[row1_start..row1_end].iter().any(|&v| v != 0.0) {
                            return Err(format!(
                                "{label}: all-(-1) row must produce exact 0.0f without NaNs"
                            ));
                        }
                        let (a, r) = check_parity(&label, &want, &mut got, t_abs, t_rel, false)?;
                        worst_abs = worst_abs.max(a);
                        worst_rel = worst_rel.max(r);
                        cases += 1;
                    }
                }
            }
        }

        // 2. Multi-lane ragged `PagedGqaSparseRowDesc` (`HD = 256`, `16 Q / 2 KV`, `Bf16`):
        //    3 lanes sharing one `KvPagePool` with disjoint `page_table_offset`s,
        //    mixing dense (`seq_len = 45 <= topk=96`) and sparse (`seq_len = 135, 160 > 96`).
        {
            const R_Q: usize = 16;
            const R_KV: usize = 2;
            const R_HD: usize = 256;
            const R_TOPK: usize = 96;
            const R_PAGE: usize = 32;
            let layout = KvPoolLayout::new(KvFormat::Bf16, 1, R_PAGE, R_KV, R_HD)
                .map_err(|e| gpu_err("pgqa ragged layout", e))?;
            // 13 physical pages: lane 0 uses 2 pages (45 tok), lane 1 uses 5 pages (135 tok), lane 2 uses 6 pages (160 tok).
            let lane_lens = [45usize, 135, 160];
            let lane_pts: [Vec<u32>; 3] =
                [vec![11, 3], vec![8, 1, 12, 4, 0], vec![6, 9, 2, 10, 5, 7]];
            let pool =
                KvPagePool::new(&device, layout, 13).map_err(|e| gpu_err("pgqa ragged pool", e))?;

            let mut lane_ks = Vec::new();
            let mut lane_vs = Vec::new();
            let mut combined_pt = Vec::new();
            let mut pt_offsets = Vec::new();
            for lane in 0..3 {
                pt_offsets.push(combined_pt.len() as u32);
                combined_pt.extend_from_slice(&lane_pts[lane]);
                let k_l = prng_f32(lane_lens[lane] * R_KV * R_HD, 0xE100 + lane as u64, 0.35);
                let v_l = prng_f32(lane_lens[lane] * R_KV * R_HD, 0xE200 + lane as u64, 0.35);
                fill_kv_pool(&pool, &layout, &lane_pts[lane], &k_l, &v_l, lane_lens[lane])?;
                lane_ks.push(k_l);
                lane_vs.push(v_l);
            }

            // 4 query rows across 3 lanes: [lane 0 (dense), lane 1 (sparse), lane 2 (sparse), lane 1 (sparse, seq-1)]
            let row_lanes = [0usize, 1, 2, 1];
            let row_seqs = [45usize, 135, 160, 120];
            let row_topk_rows = [0usize, 1, 2, 3];
            let row_descs: Vec<PagedGqaSparseRowDesc> = (0..4)
                .map(|r| PagedGqaSparseRowDesc {
                    seq_len: row_seqs[r] as u32,
                    page_table_offset: pt_offsets[row_lanes[r]],
                    topk_row: row_topk_rows[r] as u32,
                    pad0: 0,
                })
                .collect();
            let rd_bytes: Vec<u8> = row_descs.iter().flat_map(|d| d.to_bytes()).collect();
            let rd_buf = device
                .buffer_from_bytes(&rd_bytes)
                .map_err(|e| gpu_err("pgqa ragged rd", e))?;
            let pt_buf = device
                .buffer_from_bytes(&u32_bytes(&combined_pt))
                .map_err(|e| gpu_err("pgqa ragged pt", e))?;

            let q_data = prng_f32(4 * R_Q * R_HD, 0xE300, 0.35);
            let q_buf = device
                .buffer_from_bytes(&f32_bytes(&q_data))
                .map_err(|e| gpu_err("pgqa ragged q", e))?;
            let mut indices = vec![-1i32; 4 * R_TOPK];
            for r in 0..4 {
                let s = row_seqs[r];
                for j in 0..R_TOPK {
                    indices[r * R_TOPK + j] = if j % 13 == 0 {
                        -1
                    } else if j % 19 == 0 {
                        (s + 3) as i32
                    } else {
                        ((j * 5 + r * 11) % s) as i32
                    };
                }
            }
            let idx_bytes: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
            let idx_buf = device
                .buffer_from_bytes(&idx_bytes)
                .map_err(|e| gpu_err("pgqa ragged idx", e))?;
            let out_buf = device
                .buffer(4 * R_Q * R_HD * size_of::<f32>())
                .map_err(|e| gpu_err("pgqa ragged out", e))?;
            let scale = 1.0f32 / (R_HD as f32).sqrt();
            let label = "paged_gqa_sparse_multilane_ragged_hd256_bf16";
            let enc = device.encode().map_err(|e| gpu_err(label, e))?;
            encode_paged_gqa_sparse_tensor(
                &enc,
                &layout,
                PagedGqaSparseTensorLaunch {
                    layer: 0,
                    q_heads: R_Q,
                    kv_heads: R_KV,
                    head_dim: R_HD,
                    tokens: 4,
                    q_stride: R_Q * R_HD,
                    out_stride: R_Q * R_HD,
                    p0: 0,
                    max_seq_len: 160,
                    topk: R_TOPK,
                    use_indices: true,
                    use_key_counts: false,
                    index_kv_heads: 1,
                    scale,
                },
                &q_buf,
                pool.buffer(),
                &pt_buf,
                Some(&idx_buf),
                None,
                Some(&rd_buf),
                &out_buf,
            )
            .map_err(|e| gpu_err(label, e))?;
            enc.finish().map_err(|e| gpu_err(label, e))?;

            let mut want = Vec::with_capacity(4 * R_Q * R_HD);
            for r in 0..4 {
                let lane = row_lanes[r];
                let q_slice = &q_data[r * R_Q * R_HD..(r + 1) * R_Q * R_HD];
                let row_want = pgqa_ref_f64(
                    q_slice,
                    &lane_ks[lane],
                    &lane_vs[lane],
                    &[row_seqs[r]],
                    &[row_topk_rows[r]],
                    Some(&indices),
                    R_TOPK,
                    1,
                    R_Q,
                    R_KV,
                    R_HD,
                    scale,
                );
                want.extend_from_slice(&row_want);
            }
            let mut got = out_buf.read_f32().map_err(|e| gpu_err(label, e))?;
            let (a, r) = check_parity(label, &want, &mut got, 1.5e-2, 2.5e-2, false)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }
    }

    // -----------------------------------------------------------------------
    // G4: DFlash2 Draft Attention GQA repeat=3 (24 Q / 8 KV, hd=128) Split-KV + NoPE
    // -----------------------------------------------------------------------
    {
        const DF_QHEADS: usize = 24;
        const DF_KVHEADS: usize = 8; // repeat = 3
        const DF_HD: usize = 128;
        const DF_WINDOW: usize = 64;
        const DF_CTX: usize = 41; // non-aligned context rows in BF16 ring

        let key_norm_f32 = prng_f32(DF_HD, 0xDF00_0001, 1.0);
        let key_norm_bf16: Vec<u16> = key_norm_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let key_norm_buf = device
            .buffer_from_bytes(&u16_bytes(&key_norm_bf16))
            .map_err(|e| gpu_err("dflash kn", e))?;

        // Non-trivial RoPE angles (theta != 0) so apply_rope=true vs apply_rope=false differ sharply!
        let mut rope_cos = vec![0.0f32; DF_CTX * (DF_HD / 2)];
        let mut rope_sin = vec![0.0f32; DF_CTX * (DF_HD / 2)];
        for r in 0..DF_CTX {
            for p in 0..(DF_HD / 2) {
                let ang = (r as f32 + 1.0) * (0.37 + 0.03 * (p as f32));
                rope_cos[r * (DF_HD / 2) + p] = ang.cos();
                rope_sin[r * (DF_HD / 2) + p] = ang.sin();
            }
        }
        let cos_buf = device
            .buffer_from_bytes(&f32_bytes(&rope_cos))
            .map_err(|e| gpu_err("dflash cos", e))?;
        let sin_buf = device
            .buffer_from_bytes(&f32_bytes(&rope_sin))
            .map_err(|e| gpu_err("dflash sin", e))?;

        let qkv_width = 2 * DF_KVHEADS * DF_HD;
        let ctx_qkv = prng_f32(DF_CTX * qkv_width, 0xDF00_0002, 0.5);
        let ctx_qkv_buf = device
            .buffer_from_bytes(&f32_bytes(&ctx_qkv))
            .map_err(|e| gpu_err("dflash ctx_qkv", e))?;

        for &apply_rope in &[false, true] {
            let gpu_apply_rope = if inject_perturbation && !apply_rope {
                // Negative control: inject RoPE on a NoPE layer!
                true
            } else {
                apply_rope
            };

            let ctx_shape = DraftAttentionShape {
                rows: DF_CTX,
                query_heads: DF_QHEADS,
                kv_heads: DF_KVHEADS,
                head_dim: DF_HD,
                window: DF_WINDOW,
                context_rows: DF_CTX,
                causal: false,
            };
            let ring_k_buf = device
                .buffer(ctx_shape.ring_bf16_bytes())
                .map_err(|e| gpu_err("dflash ring_k", e))?;
            let ring_v_buf = device
                .buffer(ctx_shape.ring_bf16_bytes())
                .map_err(|e| gpu_err("dflash ring_v", e))?;

            let enc = device.encode().map_err(|e| gpu_err("dflash kv enc", e))?;
            encode_draft_context_kv_ring_bf16_with_rope(
                &enc,
                ctx_shape,
                &key_norm_buf,
                &cos_buf,
                &sin_buf,
                &ctx_qkv_buf,
                &ring_k_buf,
                &ring_v_buf,
                0,
                DF_KVHEADS * DF_HD,
                qkv_width,
                0,
                gpu_apply_rope,
            )
            .map_err(|e| gpu_err("dflash kv dispatch", e))?;
            enc.finish().map_err(|e| gpu_err("dflash kv fin", e))?;

            // Build exact FP64 context K (RMSNorm + optional RoPE) and V.
            let mut ref_rk = vec![0.0f64; DF_CTX * DF_KVHEADS * DF_HD];
            let mut ref_rv = vec![0.0f64; DF_CTX * DF_KVHEADS * DF_HD];
            for r in 0..DF_CTX {
                for kh in 0..DF_KVHEADS {
                    let k_off = r * qkv_width + kh * DF_HD;
                    let v_off = r * qkv_width + (DF_KVHEADS + kh) * DF_HD;
                    let mut ss = 0.0f64;
                    for d in 0..DF_HD {
                        let v = f64::from(ctx_qkv[k_off + d]);
                        ss += v * v;
                    }
                    let inv = 1.0 / (ss / (DF_HD as f64) + 1e-6).sqrt();
                    let mut kn = vec![0.0f64; DF_HD];
                    for d in 0..DF_HD {
                        let nw = f64::from(bf16_bits_to_f32(key_norm_bf16[d]));
                        kn[d] = f64::from(ctx_qkv[k_off + d]) * inv * nw;
                    }
                    if apply_rope {
                        let half = DF_HD / 2;
                        for p in 0..half {
                            let c = f64::from(rope_cos[r * half + p]);
                            let s = f64::from(rope_sin[r * half + p]);
                            let a = kn[p];
                            let b = kn[p + half];
                            kn[p] = a * c - b * s;
                            kn[p + half] = a * s + b * c;
                        }
                    }
                    for d in 0..DF_HD {
                        ref_rk[(r * DF_KVHEADS + kh) * DF_HD + d] = kn[d];
                        ref_rv[(r * DF_KVHEADS + kh) * DF_HD + d] = f64::from(ctx_qkv[v_off + d]);
                    }
                }
            }

            // Now run GQA repeat=3 (24 Q / 8 KV, hd=128) Split-KV draft attention for rows=1 and rows=8.
            for &rows in &[1usize, 8] {
                let attn_shape = DraftAttentionShape {
                    rows,
                    query_heads: DF_QHEADS,
                    kv_heads: DF_KVHEADS,
                    head_dim: DF_HD,
                    window: DF_WINDOW,
                    context_rows: DF_CTX,
                    causal: false,
                };
                let q_df = prng_f32(rows * DF_QHEADS * DF_HD, 0xDF01_0000 + rows as u64, 0.35);
                let bk_df = prng_f32(rows * DF_KVHEADS * DF_HD, 0xDF02_0000 + rows as u64, 0.35);
                let bv_df = prng_f32(rows * DF_KVHEADS * DF_HD, 0xDF03_0000 + rows as u64, 0.35);
                let q_b = device
                    .buffer_from_bytes(&f32_bytes(&q_df))
                    .map_err(|e| gpu_err("df q", e))?;
                let bk_b = device
                    .buffer_from_bytes(&f32_bytes(&bk_df))
                    .map_err(|e| gpu_err("df bk", e))?;
                let bv_b = device
                    .buffer_from_bytes(&f32_bytes(&bv_df))
                    .map_err(|e| gpu_err("df bv", e))?;
                let out_b = device
                    .buffer(rows * DF_QHEADS * DF_HD * size_of::<f32>())
                    .map_err(|e| gpu_err("df out", e))?;

                let label = format!("dflash_gqa3_splitkv(rows={rows},apply_rope={apply_rope})");
                let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
                encode_draft_attention_bf16(
                    &enc,
                    attn_shape,
                    &q_b,
                    &ring_k_buf,
                    &ring_v_buf,
                    &bk_b,
                    &bv_b,
                    &out_b,
                )
                .map_err(|e| gpu_err(&label, e))?;
                enc.finish().map_err(|e| gpu_err(&label, e))?;

                let scale = 1.0 / (DF_HD as f64).sqrt();
                let total_kv = DF_CTX + rows;
                let mut want = vec![0.0f32; rows * DF_QHEADS * DF_HD];
                for r in 0..rows {
                    for qh in 0..DF_QHEADS {
                        let kh = qh / 3;
                        let qr =
                            &q_df[(r * DF_QHEADS + qh) * DF_HD..(r * DF_QHEADS + qh + 1) * DF_HD];
                        let mut logits = vec![0.0f64; total_kv];
                        let mut mx = f64::NEG_INFINITY;
                        for j in 0..DF_CTX {
                            let kr = &ref_rk
                                [(j * DF_KVHEADS + kh) * DF_HD..(j * DF_KVHEADS + kh + 1) * DF_HD];
                            let mut dot = 0.0f64;
                            for d in 0..DF_HD {
                                dot += f64::from(qr[d]) * kr[d];
                            }
                            let l = dot * scale;
                            logits[j] = l;
                            mx = mx.max(l);
                        }
                        for j in 0..rows {
                            let kr = &bk_df
                                [(j * DF_KVHEADS + kh) * DF_HD..(j * DF_KVHEADS + kh + 1) * DF_HD];
                            let mut dot = 0.0f64;
                            for d in 0..DF_HD {
                                dot += f64::from(qr[d]) * f64::from(kr[d]);
                            }
                            let l = dot * scale;
                            logits[DF_CTX + j] = l;
                            mx = mx.max(l);
                        }
                        let mut sum_w = 0.0f64;
                        let mut acc = vec![0.0f64; DF_HD];
                        for j in 0..DF_CTX {
                            let w = (logits[j] - mx).exp();
                            sum_w += w;
                            let vr = &ref_rv
                                [(j * DF_KVHEADS + kh) * DF_HD..(j * DF_KVHEADS + kh + 1) * DF_HD];
                            for d in 0..DF_HD {
                                acc[d] += w * vr[d];
                            }
                        }
                        for j in 0..rows {
                            let w = (logits[DF_CTX + j] - mx).exp();
                            sum_w += w;
                            let vr = &bv_df
                                [(j * DF_KVHEADS + kh) * DF_HD..(j * DF_KVHEADS + kh + 1) * DF_HD];
                            for d in 0..DF_HD {
                                acc[d] += w * f64::from(vr[d]);
                            }
                        }
                        for d in 0..DF_HD {
                            want[(r * DF_QHEADS + qh) * DF_HD + d] = (acc[d] / sum_w) as f32;
                        }
                    }
                }
                let mut got = out_b.read_f32().map_err(|e| gpu_err(&label, e))?;
                let (a, r) = check_parity(&label, &want, &mut got, TOL_ABS, TOL_REL, false)?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: 2.5e-2,
        tol_rel: 3.5e-2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp4_linear_moe_passes_clean_and_rejects_negative_control() {
        assert!(
            verify_mxfp4_linear_moe(false).is_ok(),
            "clean mxfp4_linear_moe must pass"
        );
        let neg = verify_mxfp4_linear_moe(true);
        assert!(
            neg.is_err(),
            "perturbed mxfp4_linear_moe negative control must fail"
        );
    }

    #[test]
    fn gdp_wide_residual_dsa_mqa_passes_clean_and_rejects_negative_control() {
        assert!(
            verify_gdp_wide_residual_dsa_mqa(false).is_ok(),
            "clean gdp_wide_residual_dsa_mqa must pass"
        );
        let neg = verify_gdp_wide_residual_dsa_mqa(true);
        assert!(
            neg.is_err(),
            "perturbed gdp_wide_residual_dsa_mqa negative control must fail"
        );
    }
}
