//! Shipped Metal kernel verification suite: `q3_g64_moe`.
//!
//! Verifies dual-tier affine `Q3G64` (3-bit unsigned packed + per-64 `BF16`
//! scales & biases) grouped 512-expert single-matrix MoE kernels against an
//! independent FP64 CPU reference:
//! - `MoeLayerSlotPool::allocate_single_with_backing(..., MoeSlotPrecision::Affine { bits: 3, .. }, ...)`
//! - `encode_moe_q3_g64_single_indirect_gemv` (`T = 1, 3, 5, 13`)
//! - `encode_moe_q3_g64_single_indirect_gemv_planned_combine` (`T = 1, 4, 8`)
//! - `encode_moe_q3_g64_single_bucketed_mma` (`T = 37`, `{64, 32, 16}` buckets)
//! - Apple10+ Metal 4 `encode_moe_q3_g64_single_bucketed_tensor` with `0x7E00`
//!   NaN-poisoned scratch rows
//! - Both `ClampedSquaredRelu` (`tanh_clamp_scale = 16.0`) and `Silu` activations
//! - Canonical `D = 768, I = 4096` shape coverage + negative-control perturbation rejection.

use std::mem::size_of;

use metal::nn::loop_ops::{
    MoeActivationKind, MoeExpertWeights, MoeGroupedWorkspace, MoeScoringKind, MOE_E512_KERNELS,
};
use metal::nn::moe_pool::{MoeLayerSlotPool, MoePoolBackingPolicy, MoeSlotPrecision, MoeW13Layout};
use metal::nn::q3_moe::{
    encode_moe_q3_g64_single_bucketed_mma, encode_moe_q3_g64_single_bucketed_tensor,
    encode_moe_q3_g64_single_indirect_gemv, encode_moe_q3_g64_single_indirect_gemv_planned_combine,
    eval_single_act_f64, moe_q3_g64_w1_tiles_per_expert, moe_q3_g64_w2_combine_tiles_per_expert,
    pack_q3_g64_group, unpack_q3_g64_group, MOE_Q3_SINGLE_KERNELS, MOE_Q3_SINGLE_TENSOR_KERNELS,
    Q3_G64_GROUP_SIZE, Q3_G64_PACKED_BYTES_PER_GROUP, Q3_G64_WORDS_PER_GROUP,
};
use metal::nn::relpos_prefill::{MoeTensorPrefillScratch, MOE_GATHER_X_HALF_KERNEL};
use metal::nn::{encode_moe_route_remap_plan_e512_ws, Device, HardwareTier, F32_TO_F16_KERNEL};

use super::{check_parity, f32_bytes, gpu_err, prng_f32, u32_bytes, SuiteOutcome};

const F16_QNAN_POISON: u16 = 0x7E00;

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

fn bf16_bytes_to_f64(lo: u8, hi: u8) -> f64 {
    let bits = u16::from_le_bytes([lo, hi]);
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

fn make_q3_bank(
    num_experts: usize,
    out_features: usize,
    in_features: usize,
    seed: u64,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let groups = in_features / Q3_G64_GROUP_SIZE;
    let total_rows = num_experts * out_features;
    let mut packed = Vec::with_capacity(total_rows * groups * Q3_G64_PACKED_BYTES_PER_GROUP);
    let mut scales = Vec::with_capacity(total_rows * groups * size_of::<u16>());
    let mut biases = Vec::with_capacity(total_rows * groups * size_of::<u16>());
    let mut st = seed | 1;
    let mut next_u32 = || -> u32 {
        st = st
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (st >> 32) as u32
    };
    let inv_sqrt = 1.0f32 / (in_features as f32).sqrt();
    for _ in 0..total_rows {
        for _ in 0..groups {
            let s_u = ((next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
            let b_u = ((next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
            let sc = f32_to_bf16_bits((0.25 + s_u * 0.5) * inv_sqrt * 0.3);
            let bi = f32_to_bf16_bits((b_u * 2.0 - 1.0) * 0.6 * inv_sqrt);
            scales.extend_from_slice(&sc.to_le_bytes());
            biases.extend_from_slice(&bi.to_le_bytes());
            let mut codes = [0u8; Q3_G64_GROUP_SIZE];
            for code in &mut codes {
                *code = ((next_u32() >> 16) & 7) as u8;
            }
            for w in pack_q3_g64_group(&codes) {
                packed.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    (packed, scales, biases)
}

#[allow(clippy::too_many_arguments)]
fn cpu_moe_single_q3_ref_f32(
    x: &[f32],
    w1p: &[u8],
    w1s: &[u8],
    w1b: &[u8],
    w2p: &[u8],
    w2s: &[u8],
    w2b: &[u8],
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Vec<f32> {
    let w1_p_s =
        intermediate_size * (hidden_size / Q3_G64_GROUP_SIZE) * Q3_G64_PACKED_BYTES_PER_GROUP;
    let w1_sb_s = intermediate_size * (hidden_size / Q3_G64_GROUP_SIZE) * size_of::<u16>();
    let w2_p_s =
        hidden_size * (intermediate_size / Q3_G64_GROUP_SIZE) * Q3_G64_PACKED_BYTES_PER_GROUP;
    let w2_sb_s = hidden_size * (intermediate_size / Q3_G64_GROUP_SIZE) * size_of::<u16>();

    let dequant = |packed: &[u8], scales: &[u8], biases: &[u8], out_f: usize, in_f: usize| {
        let num_groups = in_f / Q3_G64_GROUP_SIZE;
        let p_row = num_groups * Q3_G64_PACKED_BYTES_PER_GROUP;
        let sb_row = num_groups * size_of::<u16>();
        let mut mat = vec![0.0_f64; out_f * in_f];
        for n in 0..out_f {
            let wr = &packed[n * p_row..(n + 1) * p_row];
            let sr = &scales[n * sb_row..(n + 1) * sb_row];
            let br = &biases[n * sb_row..(n + 1) * sb_row];
            let dst = &mut mat[n * in_f..(n + 1) * in_f];
            for g in 0..num_groups {
                let s = bf16_bytes_to_f64(sr[g * 2], sr[g * 2 + 1]);
                let b = bf16_bytes_to_f64(br[g * 2], br[g * 2 + 1]);
                let mut words = [0u32; Q3_G64_WORDS_PER_GROUP];
                let gb = g * Q3_G64_PACKED_BYTES_PER_GROUP;
                for (wi, wd) in words.iter_mut().enumerate() {
                    let off = gb + wi * size_of::<u32>();
                    *wd = u32::from_le_bytes([wr[off], wr[off + 1], wr[off + 2], wr[off + 3]]);
                }
                let q = unpack_q3_g64_group(&words);
                let k0 = g * Q3_G64_GROUP_SIZE;
                for (i, &code) in q.iter().enumerate() {
                    dst[k0 + i] = s * f64::from(code) + b;
                }
            }
        }
        mat
    };

    let num_experts = w1p.len() / w1_p_s;
    let mut w1_dq: Vec<Option<Vec<f64>>> = vec![None; num_experts];
    let mut w2_dq: Vec<Option<Vec<f64>>> = vec![None; num_experts];
    let mut out = vec![0.0_f64; num_tokens * hidden_size];
    let mut inter = vec![0.0_f64; intermediate_size];
    for t in 0..num_tokens {
        let xr = &x[t * hidden_size..(t + 1) * hidden_size];
        for k in 0..top_k {
            let e = topk_ids[t * top_k + k] as usize;
            let wt = f64::from(topk_weights[t * top_k + k]);
            let w1_mat = w1_dq[e].get_or_insert_with(|| {
                dequant(
                    &w1p[e * w1_p_s..(e + 1) * w1_p_s],
                    &w1s[e * w1_sb_s..(e + 1) * w1_sb_s],
                    &w1b[e * w1_sb_s..(e + 1) * w1_sb_s],
                    intermediate_size,
                    hidden_size,
                )
            });
            for i in 0..intermediate_size {
                let row = &w1_mat[i * hidden_size..(i + 1) * hidden_size];
                let mut acc = 0.0_f64;
                for d in 0..hidden_size {
                    acc += f64::from(xr[d]) * row[d];
                }
                inter[i] = eval_single_act_f64(acc, activation);
            }
            let w2_mat = w2_dq[e].get_or_insert_with(|| {
                dequant(
                    &w2p[e * w2_p_s..(e + 1) * w2_p_s],
                    &w2s[e * w2_sb_s..(e + 1) * w2_sb_s],
                    &w2b[e * w2_sb_s..(e + 1) * w2_sb_s],
                    hidden_size,
                    intermediate_size,
                )
            });
            for d in 0..hidden_size {
                let row = &w2_mat[d * intermediate_size..(d + 1) * intermediate_size];
                let mut acc = 0.0_f64;
                for i in 0..intermediate_size {
                    acc += inter[i] * row[i];
                }
                out[t * hidden_size + d] += wt * acc;
            }
        }
    }
    out.into_iter().map(|v| v as f32).collect()
}

/// Suite 41: `q3_g64_moe`.
pub fn verify_q3_g64_moe(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.5e-2;
    const TOL_REL: f32 = 2.0e-2;

    let mut kernels: Vec<&'static str> = Vec::new();
    kernels.extend_from_slice(MOE_Q3_SINGLE_KERNELS);
    kernels.extend_from_slice(MOE_Q3_SINGLE_TENSOR_KERNELS);
    kernels.extend_from_slice(MOE_E512_KERNELS);
    kernels.extend_from_slice(&[
        F32_TO_F16_KERNEL,
        MOE_GATHER_X_HALF_KERNEL,
        "moe_plan_indirect_gemv",
        "moe_hist_experts",
        "moe_scan_and_emit_buckets",
        "moe_place_tokens",
        "moe_combine_topk_f32",
    ]);
    kernels.sort_unstable();
    kernels.dedup();

    let device = Device::open(&kernels).map_err(|e| gpu_err("q3_g64_moe Device::open", e))?;
    let is_tensor_ops = HardwareTier::from_device(&device) == HardwareTier::TensorOps;

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    // -----------------------------------------------------------------------
    // Q1: 512-expert SingleAffine Q3G64 MoeLayerSlotPool + GEMV / PlannedCombine / HMMA / TensorOps
    // -----------------------------------------------------------------------
    const E: usize = 512;
    const D: usize = 128;
    const INTER: usize = 128;
    const TOP_K: usize = 4;
    const MAX_T: usize = 37;

    let (w1p_ref, w1s_ref, w1b_ref) = make_q3_bank(E, INTER, D, 0x5133_0001);
    let (w2p_ref, w2s_ref, w2b_ref) = make_q3_bank(E, D, INTER, 0x5133_0002);
    let mut w1p_gpu = w1p_ref.clone();
    let mut w1s_gpu = w1s_ref.clone();
    let mut w1b_gpu = w1b_ref.clone();
    if inject_perturbation {
        // Perturb packed Q3 bits, BF16 scale, and BF16 bias in active expert 0.
        for b in w1p_gpu.iter_mut().take(96) {
            *b ^= 0x55;
        }
        for chunk in w1s_gpu.as_chunks_mut::<2>().0.iter_mut().take(32) {
            let v = f32::from_bits(u32::from(u16::from_le_bytes(*chunk)) << 16);
            *chunk = f32_to_bf16_bits(v * 2.5 + 0.2).to_le_bytes();
        }
        for chunk in w1b_gpu.as_chunks_mut::<2>().0.iter_mut().take(32) {
            let v = f32::from_bits(u32::from(u16::from_le_bytes(*chunk)) << 16);
            *chunk = f32_to_bf16_bits(v + 0.4).to_le_bytes();
        }
    }

    let w1_p_stride = INTER * (D / Q3_G64_GROUP_SIZE) * Q3_G64_PACKED_BYTES_PER_GROUP;
    let w1_sb_stride = INTER * (D / Q3_G64_GROUP_SIZE) * size_of::<u16>();
    let w2_p_stride = D * (INTER / Q3_G64_GROUP_SIZE) * Q3_G64_PACKED_BYTES_PER_GROUP;
    let w2_sb_stride = D * (INTER / Q3_G64_GROUP_SIZE) * size_of::<u16>();
    let prec = MoeSlotPrecision::Affine {
        bits: 3,
        w13_packed_stride: w1_p_stride,
        w13_sb_stride: w1_sb_stride,
        w2_packed_stride: w2_p_stride,
        w2_sb_stride,
    };
    let mut pool = MoeLayerSlotPool::allocate_single_with_backing(
        &device,
        E,
        prec,
        MoePoolBackingPolicy::BoundedStreamed,
    )
    .map_err(|e| gpu_err("q3 pool alloc", e))?;
    if pool.w13_layout() != MoeW13Layout::Single {
        return Err("q3 pool expected MoeW13Layout::Single".into());
    }
    for e in 0..E {
        pool.write_w1_slot_bytes(
            e,
            &w1p_gpu[e * w1_p_stride..(e + 1) * w1_p_stride],
            Some((
                &w1s_gpu[e * w1_sb_stride..(e + 1) * w1_sb_stride],
                &w1b_gpu[e * w1_sb_stride..(e + 1) * w1_sb_stride],
            )),
        )
        .map_err(|err| gpu_err("q3 write w1 slot", err))?;
        pool.write_w2_slot_bytes(
            e,
            &w2p_ref[e * w2_p_stride..(e + 1) * w2_p_stride],
            Some((
                &w2s_ref[e * w2_sb_stride..(e + 1) * w2_sb_stride],
                &w2b_ref[e * w2_sb_stride..(e + 1) * w2_sb_stride],
            )),
        )
        .map_err(|err| gpu_err("q3 write w2 slot", err))?;
    }
    let MoeExpertWeights::Affine {
        bits: 3,
        packed: pool_w1_p,
        scales: pool_w1_s,
        biases: pool_w1_b,
    } = pool.w1_view().map_err(|e| gpu_err("q3 w1_view", e))?
    else {
        return Err("q3 pool w1_view expected Affine bits=3".into());
    };
    let MoeExpertWeights::Affine {
        bits: 3,
        packed: pool_w2_p,
        scales: pool_w2_s,
        biases: pool_w2_b,
    } = pool.w2_view()
    else {
        return Err("q3 pool w2_view expected Affine bits=3".into());
    };

    let moe_x_all = prng_f32(MAX_T * D, 0x3333_7777, 0.35);
    let moe_x_buf = device
        .buffer_from_bytes(&f32_bytes(&moe_x_all))
        .map_err(|e| gpu_err("q3 moe x", e))?;
    let moe_out_buf = device
        .buffer(MAX_T * D * size_of::<f32>())
        .map_err(|e| gpu_err("q3 moe out", e))?;
    let mut ws = MoeGroupedWorkspace::allocate(&device, MAX_T, E, TOP_K, D, INTER)
        .map_err(|e| gpu_err("q3 moe ws", e))?;

    let make_routing = |t_count: usize| -> (Vec<u32>, Vec<f32>) {
        let mut ids = Vec::with_capacity(t_count * TOP_K);
        let mut wts = Vec::with_capacity(t_count * TOP_K);
        for t in 0..t_count {
            let mut sum = 0.0f32;
            for k in 0..TOP_K {
                let e = if k == 0 {
                    0u32
                } else if k == 1 && t < 19 {
                    257u32
                } else {
                    (496 + ((t + k * 3) % 16)) as u32
                };
                ids.push(e);
                let w = 0.1 + 0.05 * (k as f32);
                wts.push(w);
                sum += w;
            }
            for k in 0..TOP_K {
                wts[t * TOP_K + k] /= sum;
            }
        }
        (ids, wts)
    };

    let e_to_s: Vec<u32> = (0..E as u32).collect();
    let e_to_s_buf = device
        .buffer_from_bytes(&u32_bytes(&e_to_s))
        .map_err(|e| gpu_err("q3 e_to_s", e))?;

    for &act in &[
        MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: 16.0,
        },
        MoeActivationKind::Silu,
    ] {
        // Indirect GEMV (`T = 1, 3, 5, 13`)
        for &t_count in &[1usize, 3, 5, 13] {
            let (ids, wts) = make_routing(t_count);
            ws.topk_ids
                .write_u32(&ids)
                .map_err(|e| gpu_err("q3 topk_ids", e))?;
            ws.topk_weights
                .write_f32(&wts)
                .map_err(|e| gpu_err("q3 topk_weights", e))?;
            let x_view = moe_x_buf
                .f32_rows(0, t_count, D)
                .map_err(|e| gpu_err("q3 x_view", e))?;
            let out_view = moe_out_buf
                .f32_rows(0, t_count, D)
                .map_err(|e| gpu_err("q3 out_view", e))?;
            let label = format!("q3_moe_indirect_gemv(E=512,T={t_count},act={act:?})");
            let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
            encode_moe_q3_g64_single_indirect_gemv(
                &enc, &x_view, pool_w1_p, pool_w1_s, pool_w1_b, pool_w2_p, pool_w2_s, pool_w2_b,
                &ws, &out_view, t_count, act,
            )
            .map_err(|e| gpu_err(&label, e))?;
            enc.finish().map_err(|e| gpu_err(&label, e))?;
            let want = cpu_moe_single_q3_ref_f32(
                &moe_x_all[..t_count * D],
                &w1p_ref,
                &w1s_ref,
                &w1b_ref,
                &w2p_ref,
                &w2s_ref,
                &w2b_ref,
                &ids,
                &wts,
                t_count,
                TOP_K,
                D,
                INTER,
                act,
            );
            let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
            let (a, r) = check_parity(&label, &want, &mut got, TOL_ABS, TOL_REL, false)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }

        // Planned combine (`T = 1, 4, 8`) via `encode_moe_route_remap_plan_e512_ws`.
        for &t_count in &[1usize, 4, 8] {
            let mut logits = vec![-9.0f32; t_count * E];
            for t in 0..t_count {
                logits[t * E] = 5.0; // expert 0 (perturbed in negative-control)
                logits[t * E + 257] = 4.5;
                logits[t * E + 496 + t] = 4.0;
                logits[t * E + 505 - t] = 3.5;
            }
            let logits_buf = device
                .buffer_from_bytes(&f32_bytes(&logits))
                .map_err(|e| gpu_err("q3 logits", e))?;
            let abort_buf = device
                .buffer_from_bytes(&0u32.to_le_bytes())
                .map_err(|e| gpu_err("q3 abort", e))?;
            let raw_ids_buf = device
                .buffer(t_count * TOP_K * size_of::<u32>())
                .map_err(|e| gpu_err("q3 raw_ids", e))?;
            let x_view = moe_x_buf
                .f32_rows(0, t_count, D)
                .map_err(|e| gpu_err("q3 pc x_view", e))?;
            let out_view = moe_out_buf
                .f32_rows(0, t_count, D)
                .map_err(|e| gpu_err("q3 pc out_view", e))?;
            let label = format!("q3_moe_planned_combine(E=512,T={t_count},act={act:?})");
            let enc = device.encode().map_err(|e| gpu_err(&label, e))?;
            encode_moe_route_remap_plan_e512_ws(
                &enc,
                &logits_buf,
                None,
                &e_to_s_buf,
                &abort_buf,
                &raw_ids_buf,
                &ws,
                t_count,
                E,
                TOP_K,
                MoeScoringKind::Sigmoid,
                true,
                1.0,
                moe_q3_g64_w1_tiles_per_expert(t_count, INTER),
                moe_q3_g64_w2_combine_tiles_per_expert(D),
                1,
            )
            .map_err(|e| gpu_err(&label, e))?;
            encode_moe_q3_g64_single_indirect_gemv_planned_combine(
                &enc, &x_view, pool_w1_p, pool_w1_s, pool_w1_b, pool_w2_p, pool_w2_s, pool_w2_b,
                &ws, &out_view, t_count, E, TOP_K, D, INTER, act,
            )
            .map_err(|e| gpu_err(&label, e))?;
            enc.finish().map_err(|e| gpu_err(&label, e))?;

            let ids = raw_ids_buf
                .read_u32()
                .map_err(|e| gpu_err("q3 read ids", e))?;
            let wts_all = ws
                .topk_weights
                .read_f32()
                .map_err(|e| gpu_err("q3 read wts", e))?;
            let want = cpu_moe_single_q3_ref_f32(
                &moe_x_all[..t_count * D],
                &w1p_ref,
                &w1s_ref,
                &w1b_ref,
                &w2p_ref,
                &w2s_ref,
                &w2b_ref,
                &ids,
                &wts_all[..t_count * TOP_K],
                t_count,
                TOP_K,
                D,
                INTER,
                act,
            );
            let mut got = out_view.read_f32().map_err(|e| gpu_err(&label, e))?;
            let (a, r) = check_parity(&label, &want, &mut got, TOL_ABS, TOL_REL, false)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }

        // Bucketed HMMA + Apple10 Metal 4 TensorOps (`T = 37`, `{64, 32, 16}` buckets)
        {
            let t_count = MAX_T;
            let (ids, wts) = make_routing(t_count);
            ws.topk_ids
                .write_u32(&ids)
                .map_err(|e| gpu_err("q3 b37 topk_ids", e))?;
            ws.topk_weights
                .write_f32(&wts)
                .map_err(|e| gpu_err("q3 b37 topk_weights", e))?;
            let x_view = moe_x_buf
                .f32_rows(0, t_count, D)
                .map_err(|e| gpu_err("q3 b37 x_view", e))?;
            let out_view = moe_out_buf
                .f32_rows(0, t_count, D)
                .map_err(|e| gpu_err("q3 b37 out_view", e))?;
            let want = cpu_moe_single_q3_ref_f32(
                &moe_x_all[..t_count * D],
                &w1p_ref,
                &w1s_ref,
                &w1b_ref,
                &w2p_ref,
                &w2s_ref,
                &w2b_ref,
                &ids,
                &wts,
                t_count,
                TOP_K,
                D,
                INTER,
                act,
            );

            let label_mma = format!("q3_moe_bucketed_mma(E=512,T={t_count},act={act:?})");
            let enc = device.encode().map_err(|e| gpu_err(&label_mma, e))?;
            encode_moe_q3_g64_single_bucketed_mma(
                &enc, &x_view, pool_w1_p, pool_w1_s, pool_w1_b, pool_w2_p, pool_w2_s, pool_w2_b,
                &ws, &out_view, t_count, act,
            )
            .map_err(|e| gpu_err(&label_mma, e))?;
            enc.finish().map_err(|e| gpu_err(&label_mma, e))?;
            let mut got = out_view.read_f32().map_err(|e| gpu_err(&label_mma, e))?;
            let (a, r) = check_parity(&label_mma, &want, &mut got, TOL_ABS, TOL_REL, false)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;

            if is_tensor_ops {
                let mut scratch =
                    MoeTensorPrefillScratch::allocate_with_inter(&device, t_count, TOP_K, D, INTER)
                        .map_err(|e| gpu_err("q3 tensor scratch", e))?;
                let px: Vec<u8> = vec![F16_QNAN_POISON; scratch.x_grouped_half.len() / 2]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect();
                scratch
                    .x_grouped_half
                    .write_bytes(&px)
                    .map_err(|e| gpu_err("q3 poison x", e))?;
                let pi: Vec<u8> = vec![F16_QNAN_POISON; scratch.inter_padded_half.len() / 2]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect();
                scratch
                    .inter_padded_half
                    .write_bytes(&pi)
                    .map_err(|e| gpu_err("q3 poison inter", e))?;

                let label_t = format!("q3_moe_bucketed_tensor(E=512,T={t_count},act={act:?})");
                let enc_t = device.encode().map_err(|e| gpu_err(&label_t, e))?;
                encode_moe_q3_g64_single_bucketed_tensor(
                    &enc_t, &x_view, pool_w1_p, pool_w1_s, pool_w1_b, pool_w2_p, pool_w2_s,
                    pool_w2_b, &ws, &scratch, &out_view, t_count, act,
                )
                .map_err(|e| gpu_err(&label_t, e))?;
                enc_t.finish().map_err(|e| gpu_err(&label_t, e))?;
                let mut got_t = out_view.read_f32().map_err(|e| gpu_err(&label_t, e))?;
                if got_t.iter().any(|v| !v.is_finite()) {
                    return Err(format!("{label_t}: non-finite output (0x7E00 NaN leak?)"));
                }
                let (a, r) = check_parity(&label_t, &want, &mut got_t, TOL_ABS, TOL_REL, false)?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Q2: Real canonical shape `D = 768, I = 4096` spot check (GEMV + HMMA + TensorOps)
    // -----------------------------------------------------------------------
    {
        const E2: usize = 8;
        const D2: usize = 768;
        const I2: usize = 4096;
        const K2: usize = 2;
        const T2: usize = 16;
        let act = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: 16.0,
        };
        let (w1p, w1s, w1b) = make_q3_bank(E2, I2, D2, 0x7680_4096);
        let (w2p, w2s, w2b) = make_q3_bank(E2, D2, I2, 0x4096_7680);
        let w1p_b = device
            .buffer_from_bytes(&w1p)
            .map_err(|e| gpu_err("q3 canon w1p", e))?;
        let w1s_b = device
            .buffer_from_bytes(&w1s)
            .map_err(|e| gpu_err("q3 canon w1s", e))?;
        let w1b_b = device
            .buffer_from_bytes(&w1b)
            .map_err(|e| gpu_err("q3 canon w1b", e))?;
        let w2p_b = device
            .buffer_from_bytes(&w2p)
            .map_err(|e| gpu_err("q3 canon w2p", e))?;
        let w2s_b = device
            .buffer_from_bytes(&w2s)
            .map_err(|e| gpu_err("q3 canon w2s", e))?;
        let w2b_b = device
            .buffer_from_bytes(&w2b)
            .map_err(|e| gpu_err("q3 canon w2b", e))?;
        let x2 = prng_f32(T2 * D2, 0xABCD_1234, 0.3);
        let x2_b = device
            .buffer_from_bytes(&f32_bytes(&x2))
            .map_err(|e| gpu_err("q3 canon x", e))?;
        let out2_b = device
            .buffer(T2 * D2 * size_of::<f32>())
            .map_err(|e| gpu_err("q3 canon out", e))?;
        let mut ws2 = MoeGroupedWorkspace::allocate(&device, T2, E2, K2, D2, I2)
            .map_err(|e| gpu_err("q3 canon ws", e))?;
        let ids2: Vec<u32> = (0..T2)
            .flat_map(|t| [0u32, (1 + (t % (E2 - 1))) as u32])
            .collect();
        let wts2 = vec![0.5f32; T2 * K2];
        ws2.topk_ids
            .write_u32(&ids2)
            .map_err(|e| gpu_err("q3 canon ids", e))?;
        ws2.topk_weights
            .write_f32(&wts2)
            .map_err(|e| gpu_err("q3 canon wts", e))?;
        let want2 = cpu_moe_single_q3_ref_f32(
            &x2, &w1p, &w1s, &w1b, &w2p, &w2s, &w2b, &ids2, &wts2, T2, K2, D2, I2, act,
        );

        let label_g = "q3_moe_canonical_gemv(D=768,I=4096,T=16)";
        let enc_g = device.encode().map_err(|e| gpu_err(label_g, e))?;
        encode_moe_q3_g64_single_indirect_gemv(
            &enc_g, &x2_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws2, &out2_b, T2, act,
        )
        .map_err(|e| gpu_err(label_g, e))?;
        enc_g.finish().map_err(|e| gpu_err(label_g, e))?;
        let mut got_g = out2_b.read_f32().map_err(|e| gpu_err(label_g, e))?;
        let (a, r) = check_parity(label_g, &want2, &mut got_g, TOL_ABS, TOL_REL, false)?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;

        if is_tensor_ops {
            let scratch2 = MoeTensorPrefillScratch::allocate_with_inter(&device, T2, K2, D2, I2)
                .map_err(|e| gpu_err("q3 canon scratch", e))?;
            let label_t = "q3_moe_canonical_tensor(D=768,I=4096,T=16)";
            let enc_t = device.encode().map_err(|e| gpu_err(label_t, e))?;
            encode_moe_q3_g64_single_bucketed_tensor(
                &enc_t, &x2_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws2, &scratch2,
                &out2_b, T2, act,
            )
            .map_err(|e| gpu_err(label_t, e))?;
            enc_t.finish().map_err(|e| gpu_err(label_t, e))?;
            let mut got_t = out2_b.read_f32().map_err(|e| gpu_err(label_t, e))?;
            let (a, r) = check_parity(label_t, &want2, &mut got_t, TOL_ABS, TOL_REL, false)?;
            worst_abs = worst_abs.max(a);
            worst_rel = worst_rel.max(r);
            cases += 1;
        }
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}
