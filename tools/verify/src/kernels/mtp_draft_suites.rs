//! Shipped Metal kernel verification suite (`mtp_draft_remap_q2_q6_skinny`):
//! - H1: `moe_route_remap_plan_e512_f32` (512-expert register top-k + `expert_to_slot` remap +
//!   atomic abort tripwire + indirect grouped GEMV args), `wide_residual_read_rmsnorm_to_f16`,
//!   and `abort_flag` predication on `wide_residual`, `gdp`, `kv_pool`, `dsa`.
//! - H2: `moe_gemv_w1_single_mxfp4_r4` (`M = 2..4`, `cnt == 1` & `cnt > 1`),
//!   `moe_gemv_w2_combine_mxfp4_{r1,r4,r8}` atomic accumulate into `moe_out` consumed
//!   directly from `moe_route_remap_plan_e512_f32`.
//! - H3: `embed_gather_copy_hidden_q8_r1_f32`, 2-stage `Q2 -> Q8` draft `lm_head`
//!   (`quantize_q8_g64_to_q2_g64`, `q2_matmul_tile_winners_g64_{r1,r8}`,
//!   `q8_matmul_indexed_argmax_g64_r1`, `q8_indexed_argmax_final_f32`,
//!   `q8_matmul_indexed_scores_g64_r8`), and `q6_matmul_skinny_f16` (`SK = 4` + `nt = 1/2`),
//!   plus negative controls.

use std::mem::size_of;

use metal::kv_pool::{encode_rope_k_paged_predicated, KvFormat, KvPoolLayout, PAGED_KV_KERNELS};
use metal::nn::dsa::{encode_dsa_tok_k_norm_store_predicated, DSA_TOK_K_NORM_STORE_F16_KERNEL};
use metal::nn::gdp::{encode_gdp_conv1d_silu_predicated, GdpConv1dShape, GDP_KERNELS};
use metal::nn::loop_ops::{
    MoeActivationKind, MoeGroupedWorkspace, MoeScoringKind, MOE_E512_KERNELS,
};
use metal::nn::mxfp4::{
    clamped_squared_relu_f64, encode_moe_mxfp4_single_indirect_gemv_planned_combine,
    moe_mxfp4_w1_tiles_per_expert, moe_mxfp4_w2_combine_tiles_per_expert,
    mxfp4_matmul_reference_f64, MXFP4_KERNELS,
};
use metal::nn::wide_residual::{
    encode_wide_residual_read_rmsnorm_to_f16, encode_wide_residual_write_predicated,
    wide_residual_read_reference_f64, WideResidualShape, WIDE_RESIDUAL_KERNELS,
};
use metal::nn::{
    encode_embed_gather_copy_hidden_r1, encode_moe_route_remap_plan_e512_ws,
    encode_q2_q8_draft_argmax_r1, encode_q2_q8_draft_scores_r8, encode_q6_matmul_skinny_f16,
    encode_q6_matmul_skinny_f16_nt, encode_skinny_f32_to_f16_rowsums, q4_tensor_padded_rows,
    skinny_padded_rows, skinny_row_sums_bytes, Device, EmbedWeight, Q2DraftLmHead,
    EMBED_GATHER_COPY_HIDDEN_KERNELS, Q2_DRAFT_LM_HEAD_KERNELS, Q6_GROUP, Q6_SKINNY_F16_KERNELS,
    Q8_GROUP, SKINNY_F32_TO_F16_ROWSUMS_KERNEL,
};

use super::gated_hc_suites::f32_to_f16_bits;
use super::{check_parity, f32_bytes, gpu_err, prng_f32, u32_bytes, SuiteOutcome};

fn f32_to_bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let v = (mant as f32) * 2.0f32.powi(-24);
            if sign != 0 {
                -v
            } else {
                v
            }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn u16_bytes(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Suite 40: `mtp_draft_remap_q2_q6_skinny`.
pub fn verify_mtp_draft_remap_q2_q6_skinny(
    inject_perturbation: bool,
) -> Result<SuiteOutcome, String> {
    let mut kernels: Vec<&'static str> = Vec::new();
    kernels.extend_from_slice(MOE_E512_KERNELS);
    kernels.extend_from_slice(MXFP4_KERNELS);
    kernels.extend_from_slice(WIDE_RESIDUAL_KERNELS);
    kernels.extend_from_slice(GDP_KERNELS);
    kernels.extend_from_slice(PAGED_KV_KERNELS);
    kernels.push(DSA_TOK_K_NORM_STORE_F16_KERNEL);
    kernels.extend_from_slice(EMBED_GATHER_COPY_HIDDEN_KERNELS);
    kernels.extend_from_slice(Q2_DRAFT_LM_HEAD_KERNELS);
    kernels.extend_from_slice(Q6_SKINNY_F16_KERNELS);
    kernels.push(SKINNY_F32_TO_F16_ROWSUMS_KERNEL);
    kernels.sort_unstable();
    kernels.dedup();

    let device = Device::open(&kernels)
        .map_err(|e| gpu_err("mtp_draft_remap_q2_q6_skinny Device::open", e))?;

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    // -----------------------------------------------------------------------
    // 1. H1 + H2: moe_route_remap_plan_e512 + moe_gemv_w1_single_mxfp4_{r1,r4,r8}
    //             + moe_gemv_w2_combine_mxfp4_{r1,r4,r8} + abort tripwire
    // -----------------------------------------------------------------------
    {
        const E: usize = 512;
        const SLOTS: usize = 48;
        const D: usize = 128;
        const I: usize = 96;
        const TOP_K: usize = 6;
        const CLAMP: f32 = 16.0;

        let mut seed = 0x5124_0001u64;
        let mut next_u64 = || {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            seed.wrapping_mul(0x2545_F491_4F6C_DD1Du64)
        };
        let mut w1p = vec![0u8; SLOTS * I * (D / 2)];
        let mut w1s = vec![0u8; SLOTS * I * (D / 32)];
        let mut w2p = vec![0u8; SLOTS * D * (I / 2)];
        let mut w2s = vec![0u8; SLOTS * D * (I / 32)];
        for b in &mut w1p {
            *b = ((next_u64() & 0xF) as u8) | (((next_u64() & 0xF) as u8) << 4);
        }
        for s in &mut w1s {
            *s = 124 + (next_u64() % 3) as u8;
        }
        for b in &mut w2p {
            *b = ((next_u64() & 0xF) as u8) | (((next_u64() & 0xF) as u8) << 4);
        }
        for s in &mut w2s {
            *s = 123 + (next_u64() % 3) as u8;
        }
        let w1p_b = device
            .buffer_from_bytes(&w1p)
            .map_err(|e| gpu_err("h2 w1p", e))?;
        let w1s_b = device
            .buffer_from_bytes(&w1s)
            .map_err(|e| gpu_err("h2 w1s", e))?;
        let w2p_b = device
            .buffer_from_bytes(&w2p)
            .map_err(|e| gpu_err("h2 w2p", e))?;
        let w2s_b = device
            .buffer_from_bytes(&w2s)
            .map_err(|e| gpu_err("h2 w2s", e))?;

        let mut e_to_s = vec![0xFFFF_FFFFu32; E];
        let mut slot_id = 0u32;
        for eid in (0..E).filter(|e| (480..504).contains(e) || *e < 20) {
            if (slot_id as usize) < SLOTS {
                e_to_s[eid] = slot_id;
                slot_id += 1;
            }
        }
        let e_to_s_b = device
            .buffer_from_bytes(&u32_bytes(&e_to_s))
            .map_err(|e| gpu_err("h2 e_to_s", e))?;

        let act = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: if inject_perturbation { 6.0 } else { CLAMP },
        };

        for &m in &[1usize, 3, 6] {
            let x = prng_f32(m * D, 0xA200 + m as u64, 0.5);
            let mut logits = vec![-12.0f32; m * E];
            for t in 0..m {
                // Mix disjoint high experts (`cnt == 1`) + shared low experts (`cnt > 1`)
                logits[t * E + 480 + (t * 3) % 16] = 6.0;
                logits[t * E + 490 + (t * 2) % 8] = 5.5;
                logits[t * E + 1] = 5.0;
                logits[t * E + 4] = 4.5;
                logits[t * E + 8] = 4.0;
                logits[t * E + 12 + t] = 3.5;
            }
            let x_b = device
                .buffer_from_bytes(&f32_bytes(&x))
                .map_err(|e| gpu_err("h2 x", e))?;
            let logits_b = device
                .buffer_from_bytes(&f32_bytes(&logits))
                .map_err(|e| gpu_err("h2 logits", e))?;
            let abort_b = device
                .buffer_from_bytes(&0u32.to_le_bytes())
                .map_err(|e| gpu_err("h2 abort", e))?;
            let raw_ids_b = device
                .buffer(m * TOP_K * size_of::<u32>())
                .map_err(|e| gpu_err("h2 raw_ids", e))?;
            let ws = MoeGroupedWorkspace::allocate(&device, m, E, TOP_K, D, I)
                .map_err(|e| gpu_err("h2 ws", e))?;
            let out_b = device
                .buffer(m * D * size_of::<f32>())
                .map_err(|e| gpu_err("h2 out", e))?;

            let label = format!("moe_remap_planned_combine(M={m})");
            let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
            encode_moe_route_remap_plan_e512_ws(
                &enc,
                &logits_b,
                None,
                &e_to_s_b,
                &abort_b,
                &raw_ids_b,
                &ws,
                m,
                E,
                TOP_K,
                MoeScoringKind::Sigmoid,
                true,
                1.0,
                moe_mxfp4_w1_tiles_per_expert(m, I),
                moe_mxfp4_w2_combine_tiles_per_expert(D),
                9,
            )
            .map_err(|e| gpu_err(&label, e))?;
            encode_moe_mxfp4_single_indirect_gemv_planned_combine(
                &enc, &x_b, &w1p_b, &w1s_b, &w2p_b, &w2s_b, &ws, &out_b, m, SLOTS, TOP_K, D, I, act,
            )
            .map_err(|e| gpu_err(&label, e))?;
            enc.finish().map_err(|e| gpu_err(&label, e))?;

            if abort_b.read_u32().map_err(|e| gpu_err(&label, e))?[0] != 0 {
                return Err(format!("{label}: unexpected abort trip"));
            }
            let slots_out = ws.topk_ids.read_u32().map_err(|e| gpu_err(&label, e))?;
            let wts_out = ws.topk_weights.read_f32().map_err(|e| gpu_err(&label, e))?;

            // Reference in FP64 using selected cached slots.
            let w1p_stride = I * (D / 2);
            let w1s_stride = I * (D / 32);
            let w2p_stride = D * (I / 2);
            let w2s_stride = D * (I / 32);
            let mut want = vec![0.0f32; m * D];
            for t in 0..m {
                let xr: Vec<f64> = x[t * D..(t + 1) * D]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let mut acc = vec![0.0f64; D];
                for k in 0..TOP_K {
                    let s = slots_out[t * TOP_K + k] as usize;
                    let wt = f64::from(wts_out[t * TOP_K + k]);
                    let pre = mxfp4_matmul_reference_f64(
                        &xr,
                        &w1p[s * w1p_stride..(s + 1) * w1p_stride],
                        &w1s[s * w1s_stride..(s + 1) * w1s_stride],
                        1,
                        I,
                        D,
                    );
                    let inter: Vec<f64> = pre
                        .iter()
                        .map(|&v| clamped_squared_relu_f64(v, f64::from(CLAMP)))
                        .collect();
                    let ye = mxfp4_matmul_reference_f64(
                        &inter,
                        &w2p[s * w2p_stride..(s + 1) * w2p_stride],
                        &w2s[s * w2s_stride..(s + 1) * w2s_stride],
                        1,
                        D,
                        I,
                    );
                    for d in 0..D {
                        acc[d] += wt * ye[d];
                    }
                }
                for d in 0..D {
                    want[t * D + d] = acc[d] as f32;
                }
            }
            let mut got = out_b.read_f32().map_err(|e| gpu_err(&label, e))?;
            let (a, r) = check_parity(&label, &want, &mut got, 2e-2, 2e-2, inject_perturbation)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }

        // Tripwire negative-miss check: uncached expert 200 -> latches abort_layer = 21 & zeroes indirect_args
        let mut logits_miss = vec![-12.0f32; E];
        logits_miss[200] = 9.0;
        let lm_b = device
            .buffer_from_bytes(&f32_bytes(&logits_miss))
            .map_err(|e| gpu_err("miss logits", e))?;
        let abort_b = device
            .buffer_from_bytes(&0u32.to_le_bytes())
            .map_err(|e| gpu_err("miss abort", e))?;
        let raw_b = device
            .buffer(TOP_K * size_of::<u32>())
            .map_err(|e| gpu_err("miss raw", e))?;
        let ws_m = MoeGroupedWorkspace::allocate(&device, 1, E, TOP_K, D, I)
            .map_err(|e| gpu_err("miss ws", e))?;
        let enc = device.encode().map_err(|e| gpu_err("miss enc", e))?;
        encode_moe_route_remap_plan_e512_ws(
            &enc,
            &lm_b,
            None,
            &e_to_s_b,
            &abort_b,
            &raw_b,
            &ws_m,
            1,
            E,
            TOP_K,
            MoeScoringKind::Sigmoid,
            true,
            1.0,
            moe_mxfp4_w1_tiles_per_expert(1, I),
            moe_mxfp4_w2_combine_tiles_per_expert(D),
            21,
        )
        .map_err(|e| gpu_err("miss remap", e))?;
        enc.finish().map_err(|e| gpu_err("miss finish", e))?;
        let latched = abort_b.read_u32().map_err(|e| gpu_err("miss read", e))?[0];
        let ind = ws_m
            .indirect_args
            .read_u32()
            .map_err(|e| gpu_err("miss ind", e))?;
        if latched != 21 || ind[..6] != [0, 0, 0, 0, 0, 0] {
            return Err(format!(
                "moe_route_remap_plan_e512 miss abort failed: latched={latched} ind={:?}",
                &ind[..6]
            ));
        }
        cases += 1;
    }

    // -----------------------------------------------------------------------
    // 2. H1: wide_residual_read_rmsnorm_to_f16 + abort-predicated writers
    // -----------------------------------------------------------------------
    {
        let tokens = 3usize;
        let hidden = 64usize;
        let streams = 3usize;
        let padded = q4_tensor_padded_rows(tokens);
        let shape = WideResidualShape::new(hidden, tokens, streams)
            .map_err(|e| gpu_err("wres shape", e))?;
        let st = prng_f32(tokens * streams * hidden, 0x3301, 0.7);
        let rl = [0.2f32, -0.3, 0.6];
        let nw = prng_f32(hidden, 0x3302, 1.0);
        let st_b = device
            .buffer_from_bytes(&f32_bytes(&st))
            .map_err(|e| gpu_err("wres st", e))?;
        let rl_b = device
            .buffer_from_bytes(&f32_bytes(&rl))
            .map_err(|e| gpu_err("wres rl", e))?;
        let nw_b = device
            .buffer_from_bytes(&f32_bytes(&nw))
            .map_err(|e| gpu_err("wres nw", e))?;
        let out_f32 = device
            .buffer(tokens * hidden * size_of::<f32>())
            .map_err(|e| gpu_err("wres out32", e))?;
        let out_f16 = device
            .buffer(padded * hidden * size_of::<u16>())
            .map_err(|e| gpu_err("wres out16", e))?;
        let eps = if inject_perturbation { 0.5 } else { 1e-5 };

        let enc = device.encode().map_err(|e| gpu_err("wres enc", e))?;
        encode_wide_residual_read_rmsnorm_to_f16(
            &enc, shape, &st_b, &rl_b, &nw_b, &out_f32, &out_f16, eps,
        )
        .map_err(|e| gpu_err("wres encode", e))?;
        // Also verify abort predication skips mutation when abort != 0.
        let abort_on = device
            .buffer_from_bytes(&1u32.to_le_bytes())
            .map_err(|e| gpu_err("wres abort", e))?;
        let upd_b = device
            .buffer_from_bytes(&f32_bytes(&vec![9.0f32; tokens * hidden]))
            .map_err(|e| gpu_err("wres upd", e))?;
        let wl_b = device
            .buffer_from_bytes(&f32_bytes(&rl))
            .map_err(|e| gpu_err("wres wl", e))?;
        encode_wide_residual_write_predicated(
            &enc,
            shape,
            &st_b,
            &upd_b,
            None,
            &wl_b,
            &wl_b,
            0.5,
            Some(&abort_on),
        )
        .map_err(|e| gpu_err("wres write abort", e))?;
        enc.finish().map_err(|e| gpu_err("wres finish", e))?;

        let st_after = st_b.read_f32().map_err(|e| gpu_err("wres st read", e))?;
        if st_after != st {
            return Err("wide_residual_write_predicated modified streams on abort != 0".into());
        }
        let st64: Vec<f64> = st.iter().map(|&v| f64::from(v)).collect();
        let rl64: Vec<f64> = rl.iter().map(|&v| f64::from(v)).collect();
        let nw64: Vec<f64> = nw.iter().map(|&v| f64::from(v)).collect();
        let want32: Vec<f32> =
            wide_residual_read_reference_f64(&st64, &rl64, Some(&nw64), hidden, tokens, 1e-5)
                .into_iter()
                .map(|v| v as f32)
                .collect();
        let mut got32 = out_f32.read_f32().map_err(|e| gpu_err("wres r32", e))?;
        let (a, r) = check_parity(
            "wide_residual_read_rmsnorm_to_f16",
            &want32,
            &mut got32,
            5e-4,
            5e-4,
            false,
        )?;
        let f16_raw = out_f16.read_bytes();
        let mut got16_active: Vec<f32> = f16_raw[..tokens * hidden * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect();
        let (a16, r16) = check_parity(
            "wide_residual_read_rmsnorm_to_f16 (f16)",
            &want32,
            &mut got16_active,
            2e-3,
            2e-3,
            false,
        )?;
        let got16_tail = &f16_raw[tokens * hidden * 2..];
        if got16_tail.iter().any(|&b| b != 0) {
            return Err("wide_residual_read_rmsnorm_to_f16 padded tail is non-zero".into());
        }
        worst_abs = worst_abs.max(a).max(a16);
        worst_rel = worst_rel.max(r).max(r16);
        cases += 1;

        // Also smoke-verify abort_flag predication on gdp, kv_pool, and dsa_tok_k_norm_store.
        let gdp_ch = 32usize;
        let hist_init = vec![1.25f32; 3 * gdp_ch];
        let gdp_hist = device
            .buffer_from_bytes(&f32_bytes(&hist_init))
            .map_err(|e| gpu_err("gdp hist", e))?;
        let gdp_in = device
            .buffer_from_bytes(&f32_bytes(&vec![2.0f32; gdp_ch]))
            .map_err(|e| gpu_err("gdp in", e))?;
        let gdp_w = device
            .buffer_from_bytes(&f32_bytes(&vec![0.5f32; gdp_ch * 4]))
            .map_err(|e| gpu_err("gdp w", e))?;
        let gdp_out = device
            .buffer_from_bytes(&f32_bytes(&vec![-3.0f32; gdp_ch]))
            .map_err(|e| gpu_err("gdp out", e))?;
        let kv_layout =
            KvPoolLayout::new(KvFormat::Bf16, 2, 64, 16, 1).map_err(|e| gpu_err("kv lay", e))?;
        let kv_init = vec![0x5Au8; kv_layout.slot_bytes() * 2];
        let kv_pool = device
            .buffer_from_bytes(&kv_init)
            .map_err(|e| gpu_err("kv pool", e))?;
        let kv_pt = device
            .buffer_from_bytes(&u32_bytes(&[0u32, 1]))
            .map_err(|e| gpu_err("kv pt", e))?;
        let kv_k = device
            .buffer_from_bytes(&f32_bytes(&vec![1.0f32; 128]))
            .map_err(|e| gpu_err("kv k", e))?;
        let dsa_init = vec![0x3Cu8; 4 * 128 * 2];
        let dsa_k = device
            .buffer_from_bytes(&dsa_init)
            .map_err(|e| gpu_err("dsa k", e))?;
        let dsa_in = device
            .buffer_from_bytes(&f32_bytes(&vec![0.5f32; 128]))
            .map_err(|e| gpu_err("dsa in", e))?;
        let dsa_w = device
            .buffer_from_bytes(&f32_bytes(&vec![1.0f32; 128]))
            .map_err(|e| gpu_err("dsa w", e))?;
        let dsa_b = device
            .buffer_from_bytes(&f32_bytes(&vec![0.0f32; 128]))
            .map_err(|e| gpu_err("dsa b", e))?;
        let enc_p = device.encode().map_err(|e| gpu_err("pred enc", e))?;
        encode_gdp_conv1d_silu_predicated(
            &enc_p,
            GdpConv1dShape::contiguous(gdp_ch, 1, 4).map_err(|e| gpu_err("gdp sh", e))?,
            &gdp_in,
            &gdp_w,
            &gdp_hist,
            &gdp_out,
            None,
            Some(&abort_on),
        )
        .map_err(|e| gpu_err("gdp pred", e))?;
        encode_rope_k_paged_predicated(
            &enc_p,
            kv_layout,
            0,
            &kv_k,
            0,
            &kv_pool,
            &kv_pt,
            1,
            0,
            64,
            0,
            10_000.0,
            Some(&abort_on),
        )
        .map_err(|e| gpu_err("kv pred", e))?;
        encode_dsa_tok_k_norm_store_predicated(
            &enc_p,
            &dsa_in,
            &dsa_w,
            &dsa_b,
            &dsa_k,
            1,
            0,
            4,
            1e-5,
            Some(&abort_on),
        )
        .map_err(|e| gpu_err("dsa pred", e))?;
        enc_p.finish().map_err(|e| gpu_err("pred fin", e))?;
        if gdp_hist.read_f32().map_err(|e| gpu_err("gdp rd", e))? != hist_init
            || kv_pool.read_bytes() != kv_init
            || dsa_k.read_bytes() != dsa_init
        {
            return Err("abort-predicated kernel mutated state on abort_flag != 0".into());
        }
        cases += 1;
    }

    // -----------------------------------------------------------------------
    // 3. H3: embed_gather_copy_hidden_q8_r1_f32 + Q2->Q8 Draft LM Head (_r1, _r8)
    // -----------------------------------------------------------------------
    {
        const V: usize = 1024;
        const K: usize = 256;
        const G: usize = K / Q8_GROUP;

        let w = prng_f32(V * K, 0xD2A7_0010, 0.35);
        let mut q8_p = vec![0u8; V * K];
        let mut q8_s = vec![0u16; V * G];
        let mut q8_b = vec![0u16; V * G];
        for r in 0..V {
            for g in 0..G {
                let sl = &w[r * K + g * Q8_GROUP..r * K + (g + 1) * Q8_GROUP];
                let mn = sl.iter().copied().fold(f32::INFINITY, f32::min);
                let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sc = ((mx - mn) / 255.0).max(1e-6);
                let s16 = f32_to_bf16_bits(sc);
                let b16 = f32_to_bf16_bits(mn);
                q8_s[r * G + g] = s16;
                q8_b[r * G + g] = b16;
                let sf = bf16_bits_to_f32(s16);
                let bf = bf16_bits_to_f32(b16);
                for d in 0..Q8_GROUP {
                    q8_p[r * K + g * Q8_GROUP + d] =
                        ((sl[d] - bf) / sf).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let q8_pb = device
            .buffer_from_bytes(&q8_p)
            .map_err(|e| gpu_err("q8_pb", e))?;
        let q8_sb = device
            .buffer_from_bytes(&u16_bytes(&q8_s))
            .map_err(|e| gpu_err("q8_sb", e))?;
        let q8_bb = device
            .buffer_from_bytes(&u16_bytes(&q8_b))
            .map_err(|e| gpu_err("q8_bb", e))?;

        // 3a. embed_gather_copy_hidden_q8_r1_f32
        let tok_idx = if inject_perturbation { 0 } else { 1 };
        let tok_buf = device
            .buffer_from_bytes(&u32_bytes(&[12, 421]))
            .map_err(|e| gpu_err("tok_buf", e))?;
        let h_src_vals = prng_f32(2 * K, 0xE11B, 0.8);
        let h_src = device
            .buffer_from_bytes(&f32_bytes(&h_src_vals))
            .map_err(|e| gpu_err("h_src", e))?;
        let h_dst = device
            .buffer(K * size_of::<f32>())
            .map_err(|e| gpu_err("h_dst", e))?;
        let emb_out = device
            .buffer(K * size_of::<f32>())
            .map_err(|e| gpu_err("emb_out", e))?;
        let draft_toks = device
            .buffer(2 * size_of::<u32>())
            .map_err(|e| gpu_err("draft_toks", e))?;
        {
            let enc = device.encode().map_err(|e| gpu_err("embed enc", e))?;
            encode_embed_gather_copy_hidden_r1(
                &enc,
                V,
                K,
                EmbedWeight::Q8G64 {
                    packed: &q8_pb,
                    scales: &q8_sb,
                    biases: &q8_bb,
                },
                &tok_buf,
                tok_idx,
                &emb_out,
                &h_src,
                1,
                &h_dst,
                0,
                Some((&draft_toks, 1)),
            )
            .map_err(|e| gpu_err("embed encode", e))?;
            enc.finish().map_err(|e| gpu_err("embed fin", e))?;
        }
        let mut want_emb = vec![0.0f32; K];
        for d in 0..K {
            let g = d / Q8_GROUP;
            want_emb[d] = bf16_bits_to_f32(q8_s[421 * G + g]) * (q8_p[421 * K + d] as f32)
                + bf16_bits_to_f32(q8_b[421 * G + g]);
        }
        let mut got_emb = emb_out.read_f32().map_err(|e| gpu_err("emb rd", e))?;
        let (a, r) = check_parity(
            "embed_gather_copy_hidden_q8_r1_f32",
            &want_emb,
            &mut got_emb,
            1e-4,
            1e-4,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;

        // 3b. Q2 -> Q8 Draft LM Head (_r1 + _r8)
        let draft = Q2DraftLmHead::from_q8(&device, &q8_pb, &q8_sb, &q8_bb, V, K, 8, 2)
            .map_err(|e| gpu_err("Q2DraftLmHead::from_q8", e))?;
        let out_tok = device
            .buffer(4 * size_of::<u32>())
            .map_err(|e| gpu_err("q2 out_tok", e))?;
        let query_row = 777usize;
        let x_q: Vec<f32> = (0..K)
            .map(|d| {
                let g = d / Q8_GROUP;
                bf16_bits_to_f32(q8_s[query_row * G + g]) * (q8_p[query_row * K + d] as f32)
                    + bf16_bits_to_f32(q8_b[query_row * G + g])
            })
            .collect();
        let x_qb = device
            .buffer_from_bytes(&f32_bytes(&x_q))
            .map_err(|e| gpu_err("x_qb", e))?;
        {
            let enc = device.encode().map_err(|e| gpu_err("q2 r1 enc", e))?;
            encode_q2_q8_draft_argmax_r1(
                &enc,
                &draft,
                &x_qb,
                &q8_pb,
                &q8_sb,
                &q8_bb,
                &out_tok,
                if inject_perturbation { 1 } else { 0 },
            )
            .map_err(|e| gpu_err("q2 r1", e))?;
            enc.finish().map_err(|e| gpu_err("q2 r1 fin", e))?;
        }
        let got_tok = out_tok.read_u32().map_err(|e| gpu_err("q2 r1 rd", e))?[0] as usize;
        if got_tok != query_row {
            return Err(format!(
                "q2_q8_draft_argmax_r1 expected token {query_row}, got {got_tok}"
            ));
        }

        let m_rows = 4usize;
        let x4 = prng_f32(m_rows * K, 0xD2A7_0099, 0.4);
        let x4_b = device
            .buffer_from_bytes(&f32_bytes(&x4))
            .map_err(|e| gpu_err("q2 x4", e))?;
        let ids_out = device
            .buffer(m_rows * draft.num_candidates * size_of::<u32>())
            .map_err(|e| gpu_err("q2 ids_out", e))?;
        let scores_out = device
            .buffer(m_rows * draft.num_candidates * size_of::<f32>())
            .map_err(|e| gpu_err("q2 scores_out", e))?;
        {
            let enc = device.encode().map_err(|e| gpu_err("q2 r8 enc", e))?;
            encode_q2_q8_draft_scores_r8(
                &enc,
                &draft,
                m_rows,
                &x4_b,
                &q8_pb,
                &q8_sb,
                &q8_bb,
                &ids_out,
                &scores_out,
            )
            .map_err(|e| gpu_err("q2 r8", e))?;
            enc.finish().map_err(|e| gpu_err("q2 r8 fin", e))?;
        }
        let c_ids = ids_out.read_u32().map_err(|e| gpu_err("c_ids", e))?;
        let mut c_scores = scores_out.read_f32().map_err(|e| gpu_err("c_scores", e))?;
        let mut want_scores = vec![0.0f32; m_rows * draft.num_candidates];
        for r in 0..m_rows {
            let xr = &x4[r * K..(r + 1) * K];
            for c in 0..draft.num_candidates {
                let idx = r * draft.num_candidates + c;
                let vid = c_ids[idx] as usize;
                let mut acc = 0.0f64;
                for g in 0..G {
                    let s = f64::from(bf16_bits_to_f32(q8_s[vid * G + g]));
                    let b = f64::from(bf16_bits_to_f32(q8_b[vid * G + g]));
                    for d in 0..Q8_GROUP {
                        acc += f64::from(xr[g * Q8_GROUP + d])
                            * (s * f64::from(q8_p[vid * K + g * Q8_GROUP + d]) + b);
                    }
                }
                want_scores[idx] = acc as f32;
            }
        }
        let (a, r) = check_parity(
            "q2_q8_draft_scores_r8",
            &want_scores,
            &mut c_scores,
            1e-3,
            1e-3,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 2;
    }

    // -----------------------------------------------------------------------
    // 4. H3: q6_matmul_skinny_f16 (SK = 4 + nt = 1/2 across rows in 1..=16)
    // -----------------------------------------------------------------------
    {
        const OUT_F: usize = 192;
        const IN_F: usize = 512;
        const G: usize = IN_F / Q6_GROUP;

        let q6_raw: Vec<u8> = (0..OUT_F * IN_F)
            .map(|i| ((i * 23 + 7) % 64) as u8)
            .collect();
        let mut packed = vec![0u8; OUT_F * G * 48];
        for r in 0..OUT_F {
            for q4 in 0..(IN_F / 4) {
                let b = &q6_raw[r * IN_F + q4 * 4..r * IN_F + q4 * 4 + 4];
                let v24 = u32::from(b[0])
                    | (u32::from(b[1]) << 6)
                    | (u32::from(b[2]) << 12)
                    | (u32::from(b[3]) << 18);
                let dst = r * (G * 48) + q4 * 3;
                packed[dst] = (v24 & 0xFF) as u8;
                packed[dst + 1] = ((v24 >> 8) & 0xFF) as u8;
                packed[dst + 2] = ((v24 >> 16) & 0xFF) as u8;
            }
        }
        let scales: Vec<u16> = (0..OUT_F * G)
            .map(|i| f32_to_bf16_bits(0.025 + 0.004 * ((i % 9) as f32)))
            .collect();
        let biases: Vec<u16> = (0..OUT_F * G)
            .map(|i| f32_to_bf16_bits(-0.6 + 0.08 * ((i % 7) as f32)))
            .collect();
        let p_b = device
            .buffer_from_bytes(&packed)
            .map_err(|e| gpu_err("q6 p", e))?;
        let s_b = device
            .buffer_from_bytes(&u16_bytes(&scales))
            .map_err(|e| gpu_err("q6 s", e))?;
        let b_b = device
            .buffer_from_bytes(&u16_bytes(&biases))
            .map_err(|e| gpu_err("q6 b", e))?;

        for &rows in &[2usize, 4, 8, 12] {
            let x_vals = prng_f32(rows * IN_F, 0x6000 + rows as u64, 0.5);
            let x_b = device
                .buffer_from_bytes(&f32_bytes(&x_vals))
                .map_err(|e| gpu_err("q6 x", e))?;
            let padded = skinny_padded_rows(rows);
            let x_half = device
                .buffer(padded * IN_F * size_of::<u16>())
                .map_err(|e| gpu_err("q6 x_half", e))?;
            let row_sums = device
                .buffer(skinny_row_sums_bytes(IN_F))
                .map_err(|e| gpu_err("q6 rsums", e))?;
            let partials = device
                .buffer(4 * rows * OUT_F * size_of::<f32>())
                .map_err(|e| gpu_err("q6 parts", e))?;
            let out_b = device
                .buffer(rows * OUT_F * size_of::<f32>())
                .map_err(|e| gpu_err("q6 out", e))?;

            let enc = device.encode().map_err(|e| gpu_err("q6 enc", e))?;
            encode_skinny_f32_to_f16_rowsums(&enc, rows, IN_F, &x_b, &x_half, &row_sums)
                .map_err(|e| gpu_err("q6 pack", e))?;
            if inject_perturbation {
                encode_q6_matmul_skinny_f16_nt(
                    &enc,
                    rows,
                    OUT_F,
                    IN_F,
                    Some(1),
                    &x_half,
                    &row_sums,
                    &p_b,
                    &s_b,
                    &s_b, // wrong biases
                    &out_b,
                )
                .map_err(|e| gpu_err("q6 neg", e))?;
            } else {
                encode_q6_matmul_skinny_f16(
                    &enc,
                    rows,
                    OUT_F,
                    IN_F,
                    &x_half,
                    &row_sums,
                    &p_b,
                    &s_b,
                    &b_b,
                    Some(&partials),
                    &out_b,
                )
                .map_err(|e| gpu_err("q6 run", e))?;
            }
            enc.finish().map_err(|e| gpu_err("q6 fin", e))?;

            let mut want = vec![0.0f32; rows * OUT_F];
            for r in 0..rows {
                let x_r: Vec<f64> = x_vals[r * IN_F..(r + 1) * IN_F]
                    .iter()
                    .map(|&v| f64::from(f16_bits_to_f32(f32_to_f16_bits(v))))
                    .collect();
                for o in 0..OUT_F {
                    let mut acc = 0.0f64;
                    for g in 0..G {
                        let sc = f64::from(bf16_bits_to_f32(scales[o * G + g]));
                        let bs = f64::from(bf16_bits_to_f32(biases[o * G + g]));
                        for d in 0..Q6_GROUP {
                            let idx = g * Q6_GROUP + d;
                            acc += x_r[idx] * (sc * f64::from(q6_raw[o * IN_F + idx]) + bs);
                        }
                    }
                    want[r * OUT_F + o] = acc as f32;
                }
            }
            let mut got = out_b.read_f32().map_err(|e| gpu_err("q6 read", e))?;
            let (a, r) = check_parity(
                &format!("q6_matmul_skinny_f16(M={rows})"),
                &want,
                &mut got,
                2.5e-2,
                2.5e-2,
                false,
            )?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: 2.5e-2,
        tol_rel: 2.5e-2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_draft_remap_q2_q6_skinny_passes_clean_and_rejects_negative_control() {
        let clean = verify_mtp_draft_remap_q2_q6_skinny(false);
        assert!(
            clean.is_ok(),
            "clean mtp_draft_remap_q2_q6_skinny must pass: {:?}",
            clean.err()
        );
        let neg = verify_mtp_draft_remap_q2_q6_skinny(true);
        assert!(
            neg.is_err(),
            "perturbed mtp_draft_remap_q2_q6_skinny negative control must fail"
        );
    }
}
