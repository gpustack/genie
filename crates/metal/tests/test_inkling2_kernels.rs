//! GPU verification, unaligned-tail parity, negative controls, and M5 Max
//! microbenchmarks for `nn_loop_ops.metal` and `nn_moe_grouped.metal`.

use std::time::Instant;

use metal::metallib::{
    kernel_serves_family, LOOP_OPS_KERNELS, LOOP_OPS_KERNEL_STEM, MOE_GROUPED_KERNEL_FUNCTIONS,
    MOE_GROUPED_KERNEL_STEM,
};
use metal::nn::loop_ops::{
    encode_attn_res_mix, encode_attn_res_mix_q_major, encode_bf16_matmul_row_f32, encode_kv_prep,
    encode_logit_softcap, encode_loop_controller_apply, encode_loop_controller_mix,
    encode_loop_rms_concat, encode_moe_bucketed_gemm, encode_moe_indirect_gemv,
    encode_moe_route_topk, encode_relpos_attention, encode_shortconv, encode_situ,
    encode_situ_gate_up, encode_swa_ring_update, required_loop_ops_kernels, MoeActivationKind,
    MoeExpertWeights, MoeGroupedWorkspace, MoeScoringKind, RelPosAttentionLaunch, ShortConvLaunch,
};
use metal::nn::{Buffer, Device};

fn open_test_device() -> Device {
    let kernels = required_loop_ops_kernels();
    Device::open(&kernels).expect("open default Metal device with Inkling-2 kernels")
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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn prng_f32(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn check_scaled_tol(actual: &[f32], reference: &[f32], tol_scaled: f32) -> (f32, f32, bool) {
    assert_eq!(actual.len(), reference.len());
    let max_ref = reference
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()))
        .max(1.0e-5);
    let mut max_abs = 0.0f32;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        if !a.is_finite() || !r.is_finite() {
            return (f32::INFINITY, f32::INFINITY, false);
        }
        max_abs = max_abs.max((a - r).abs());
    }
    let scaled = max_abs / max_ref;
    (max_abs, scaled, scaled <= tol_scaled)
}

// ---------------------------------------------------------------------------
// Exact FP64 CPU Oracles
// ---------------------------------------------------------------------------

fn situ_f64(gate: f64, up: f64, beta: f64, lb: f64) -> f64 {
    if gate.is_nan() || up.is_nan() {
        return f64::NAN;
    }
    let sig = 1.0 / (1.0 + (-gate).exp());
    let gt = (gate / beta).clamp(-15.0, 15.0).tanh();
    let ut = (up / lb).clamp(-15.0, 15.0).tanh();
    (beta * gt * sig) * (lb * ut)
}

fn rms_norm_f64_vec(x: &[f32], eps: f32) -> Vec<f64> {
    let d = x.len();
    let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let inv_rms = 1.0 / (sum_sq / (d as f64) + f64::from(eps)).sqrt();
    x.iter().map(|&v| f64::from(v) * inv_rms).collect()
}

fn l2_clip_f64_vec(x: &[f32], scale: Option<&[f32]>, threshold: Option<f32>) -> Vec<f64> {
    let mut v: Vec<f64> = match scale {
        Some(sc) => x
            .iter()
            .zip(sc.iter())
            .map(|(&xv, &sv)| f64::from(xv) * f64::from(sv))
            .collect(),
        None => x.iter().map(|&xv| f64::from(xv)).collect(),
    };
    if let Some(th) = threshold {
        let sum_sq: f64 = v.iter().map(|&e| e * e).sum();
        let fac = (f64::from(th) / (sum_sq.sqrt() + 1.0e-6)).min(1.0);
        for e in &mut v {
            *e *= fac;
        }
    }
    v
}

#[test]
fn sidecars_and_metallib_entries_register_all_loop_ops_and_moe_kernels() {
    for stem in [LOOP_OPS_KERNEL_STEM, MOE_GROUPED_KERNEL_STEM] {
        for family in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
            assert!(
                kernel_serves_family(stem, family),
                "{stem} must serve {family}"
            );
        }
    }
    assert!(!LOOP_OPS_KERNELS.is_empty());
    assert!(
        LOOP_OPS_KERNELS.contains(&"bf16_matmul_f32_mma_r8"),
        "missing bf16_matmul_f32_mma_r8"
    );
    assert!(!MOE_GROUPED_KERNEL_FUNCTIONS.is_empty());
    assert!(
        MOE_GROUPED_KERNEL_FUNCTIONS.contains(&"moe_block_coreset_mask_f32"),
        "missing moe_block_coreset_mask_f32"
    );
    let req = required_loop_ops_kernels();
    for k in [
        "moe_scatter_wave_y_f32",
        "moe_scatter_wave_y_bf16",
        "moe_interleave_w13_slots",
    ] {
        assert!(MOE_GROUPED_KERNEL_FUNCTIONS.contains(&k), "missing {k}");
        assert!(req.contains(&k), "required_loop_ops_kernels missing {k}");
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn situ_and_logit_softcap_match_fp64_oracle_on_tails_subnormals_extremes_and_nan() {
    let device = open_test_device();

    // Unaligned tail shape (7 x 19 = 133 elements) + subnormal/zero/extreme/NaN edge values.
    let rows = 7usize;
    let cols = 19usize;
    let count = rows * cols;
    let mut gate = prng_f32(count, 0x1111_2222, 18.0);
    let mut up = prng_f32(count, 0x3333_4444, 60.0);
    gate[0] = 0.0;
    up[0] = 3.5;
    gate[1] = f32::from_bits(1); // smallest positive subnormal (~1.4e-45)
    up[1] = f32::from_bits(7);
    gate[2] = 1_000.0;
    up[2] = 1_000.0;
    gate[3] = -1_000.0;
    up[3] = 1_000.0;
    gate[4] = f32::NAN;
    up[4] = 1.0;

    let mut interleaved = Vec::with_capacity(count * 2);
    let mut want = Vec::with_capacity(count);
    for i in 0..count {
        interleaved.push(gate[i]);
        interleaved.push(up[i]);
        want.push(situ_f64(f64::from(gate[i]), f64::from(up[i]), 4.0, 25.0) as f32);
    }

    let g_buf = device.buffer_from_bytes(&f32_bytes(&gate)).unwrap();
    let u_buf = device.buffer_from_bytes(&f32_bytes(&up)).unwrap();
    let gu_buf = device.buffer_from_bytes(&f32_bytes(&interleaved)).unwrap();
    let out_split = device.buffer(count * 4).unwrap();
    let out_inter = device.buffer(count * 4).unwrap();

    let enc = device.encode().unwrap();
    encode_situ(&enc, &g_buf, &u_buf, &out_split, rows, cols, 4.0, 25.0).unwrap();
    encode_situ_gate_up(&enc, &gu_buf, &out_inter, rows, cols, 4.0, 25.0).unwrap();
    enc.finish().unwrap();

    let got_split = out_split.read_f32().unwrap();
    let got_inter = out_inter.read_f32().unwrap();
    assert!(
        got_split[4].is_nan() && want[4].is_nan(),
        "NaN must propagate"
    );
    assert!(got_inter[4].is_nan(), "interleaved SITU must propagate NaN");
    assert_eq!(got_split[0], 0.0);
    assert!((got_split[2] - 100.0).abs() <= 1e-5);
    assert!(got_split[3].abs() <= 1e-12);

    // Reference: exact FP64 SITU oracle, tolerance 2e-5 across [-100, 100] range.
    for i in (0..count).filter(|&idx| idx != 4) {
        let diff_s = (got_split[i] - want[i]).abs();
        let diff_i = (got_inter[i] - want[i]).abs();
        assert!(
            diff_s <= 2e-5 && diff_i <= 2e-5,
            "idx {i}: got_split={}, got_inter={}, want={}",
            got_split[i],
            got_inter[i],
            want[i]
        );
    }

    // Softcap test (unaligned 53 elements) + negative control.
    let z = prng_f32(53, 0x9999, 90.0);
    let z_buf = device.buffer_from_bytes(&f32_bytes(&z)).unwrap();
    let sc_buf = device.buffer(53 * 4).unwrap();
    let enc = device.encode().unwrap();
    encode_logit_softcap(&enc, &z_buf, &sc_buf, 53, 30.0).unwrap();
    enc.finish().unwrap();
    let got_sc = sc_buf.read_f32().unwrap();
    let want_sc: Vec<f32> = z
        .iter()
        .map(|&v| (30.0 * (f64::from(v) / 30.0).tanh()) as f32)
        .collect();
    assert!(max_abs_diff(&got_sc, &want_sc) <= 1e-5);

    // Negative controls: perturbed output & invalid softcaps rejected.
    let mut perturbed = got_sc.clone();
    perturbed[17] += 0.05;
    assert!(max_abs_diff(&perturbed, &want_sc) > 1e-2);
    let enc = device.encode().unwrap();
    assert!(encode_situ(&enc, &g_buf, &u_buf, &out_split, 0, cols, 4.0, 25.0).is_err());
    assert!(encode_situ(&enc, &g_buf, &u_buf, &out_split, rows, cols, -1.0, 25.0).is_err());
    enc.finish().unwrap();
}

#[cfg(feature = "device-tests")]
#[test]
fn shortconv_4tap_static_dynamic_prefill_wraparound_and_o1_speculative_rollback() {
    let device = open_test_device();

    // Unaligned channel width C = 20 (divisible by 4 heads -> head_dim = 5, unaligned to vec4)
    // and static-only unaligned prime C = 19.
    for (c, heads_opt) in [(19usize, None), (20usize, Some(4usize))] {
        let k = 4usize;
        let spec_cap = 8usize;
        let ring_slots = (k - 1) + spec_cap + 1; // 12 slots
        let static_w = prng_f32(c * k, 0xabcd_0000 + c as u64, 0.6);

        // Prefill 17 tokens (> ring_slots = 12) to exercise full ring wraparound!
        let prefill_t = 17usize;
        let x_pre = prng_f32(prefill_t * c, 0x1234 + c as u64, 2.0);
        let dyn_pre = heads_opt.map(|h| prng_f32(prefill_t * h * k, 0x5678, 0.5));

        let sw_buf = device.buffer_from_bytes(&f32_bytes(&static_w)).unwrap();
        let ring_gpu = device.buffer(ring_slots * c * 4).unwrap();
        let x_pre_buf = device.buffer_from_bytes(&f32_bytes(&x_pre)).unwrap();
        let dyn_pre_buf = dyn_pre
            .as_ref()
            .map(|d| device.buffer_from_bytes(&f32_bytes(d)).unwrap());
        let out_pre_buf = device.buffer(prefill_t * c * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_shortconv(
            &enc,
            ShortConvLaunch {
                tokens: prefill_t,
                channels: c,
                kernel_size: k,
                ring_slots,
                step_offset: 0,
                plain_scale: false,
            },
            &x_pre_buf,
            &ring_gpu,
            &sw_buf,
            dyn_pre_buf.as_ref().zip(heads_opt),
            &out_pre_buf,
        )
        .unwrap();
        enc.finish().unwrap();
        let got_pre = out_pre_buf.read_f32().unwrap();

        // Exact FP64 token-by-token CPU oracle across prefill + speculative verify + rollback!
        let cpu_step = |hist: &[Vec<f32>], cur: &[f32], dt_opt: Option<&[f32]>| -> Vec<f32> {
            let terms = if dt_opt.is_some() { 2 * k + 1 } else { k + 1 };
            let scale = 1.0 / (terms as f64).sqrt();
            let hd = heads_opt.map(|h| c / h).unwrap_or(c);
            (0..c)
                .map(|ch| {
                    let sw = &static_w[ch * k..(ch + 1) * k];
                    let mut acc = 0.0f64;
                    for lag in 0..k {
                        let sample = if lag == 0 {
                            f64::from(cur[ch])
                        } else if hist.len() >= lag {
                            f64::from(hist[hist.len() - lag][ch])
                        } else {
                            0.0
                        };
                        let mut tap = f64::from(sw[k - 1 - lag]);
                        if let Some(dt) = dt_opt {
                            tap += f64::from(dt[(ch / hd) * k + lag]);
                        }
                        acc += sample * tap;
                    }
                    ((f64::from(cur[ch]) + acc) * scale) as f32
                })
                .collect()
        };

        let mut oracle_hist: Vec<Vec<f32>> = Vec::new();
        let mut want_pre = Vec::with_capacity(prefill_t * c);
        for b in 0..prefill_t {
            let cur = &x_pre[b * c..(b + 1) * c];
            let dt = dyn_pre
                .as_ref()
                .zip(heads_opt)
                .map(|(d, h)| &d[b * h * k..(b + 1) * h * k]);
            want_pre.extend(cpu_step(&oracle_hist, cur, dt));
            oracle_hist.push(cur.to_vec());
        }
        // Reference: exact FP64 FIR oracle, tolerance 2e-6.
        let diff_pre = max_abs_diff(&got_pre, &want_pre);
        assert!(diff_pre <= 2e-6, "c={c} prefill max_abs={diff_pre}");

        // Speculative verify W = 5 tokens (2 accepted + 3 bogus rejected), then O(1) rollback
        // by simply passing `step_offset = prefill_t + 2` for continuation!
        let w_spec = 5usize;
        let accept_k = 2usize;
        let mut x_draft = prng_f32(w_spec * c, 0x7777, 1.8);
        for item in &mut x_draft[(accept_k * c)..(w_spec * c)] {
            *item = 99.0;
        }
        let dyn_draft = heads_opt.map(|h| prng_f32(w_spec * h * k, 0x8888, 0.5));
        let xd_buf = device.buffer_from_bytes(&f32_bytes(&x_draft)).unwrap();
        let dd_buf = dyn_draft
            .as_ref()
            .map(|d| device.buffer_from_bytes(&f32_bytes(d)).unwrap());
        let od_buf = device.buffer(w_spec * c * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_shortconv(
            &enc,
            ShortConvLaunch {
                tokens: w_spec,
                channels: c,
                kernel_size: k,
                ring_slots,
                step_offset: prefill_t,
                plain_scale: false,
            },
            &xd_buf,
            &ring_gpu,
            &sw_buf,
            dd_buf.as_ref().zip(heads_opt),
            &od_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        // Advance CPU oracle by ONLY `accept_k = 2` tokens!
        for b in 0..accept_k {
            oracle_hist.push(x_draft[b * c..(b + 1) * c].to_vec());
        }

        // Continuation step at `step_offset = prefill_t + accept_k` (zero replay!):
        let x_cont = prng_f32(3 * c, 0x4321, 1.5);
        let dyn_cont = heads_opt.map(|h| prng_f32(3 * h * k, 0x8765, 0.4));
        let xc_buf = device.buffer_from_bytes(&f32_bytes(&x_cont)).unwrap();
        let dc_buf = dyn_cont
            .as_ref()
            .map(|d| device.buffer_from_bytes(&f32_bytes(d)).unwrap());
        let oc_buf = device.buffer(3 * c * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_shortconv(
            &enc,
            ShortConvLaunch {
                tokens: 3,
                channels: c,
                kernel_size: k,
                ring_slots,
                step_offset: prefill_t + accept_k,
                plain_scale: false,
            },
            &xc_buf,
            &ring_gpu,
            &sw_buf,
            dc_buf.as_ref().zip(heads_opt),
            &oc_buf,
        )
        .unwrap();
        enc.finish().unwrap();
        let got_cont = oc_buf.read_f32().unwrap();

        let mut want_cont = Vec::with_capacity(3 * c);
        for b in 0..3 {
            let cur = &x_cont[b * c..(b + 1) * c];
            let dt = dyn_cont
                .as_ref()
                .zip(heads_opt)
                .map(|(d, h)| &d[b * h * k..(b + 1) * h * k]);
            want_cont.extend(cpu_step(&oracle_hist, cur, dt));
            oracle_hist.push(cur.to_vec());
        }
        assert!(
            max_abs_diff(&got_cont, &want_cont) <= 2e-6,
            "ShortConv O(1) rollback diverged"
        );

        // Two consecutive single-token (`tokens == 1`) decode steps verifying fused ring write:
        let x_dec = prng_f32(2 * c, 0x9123 + c as u64, 1.4);
        let dyn_dec = heads_opt.map(|h| prng_f32(2 * h * k, 0x9456, 0.35));
        for step in 0..2 {
            let cur = &x_dec[step * c..(step + 1) * c];
            let dt = dyn_dec
                .as_ref()
                .zip(heads_opt)
                .map(|(d, h)| &d[step * h * k..(step + 1) * h * k]);
            let xd1 = device.buffer_from_bytes(&f32_bytes(cur)).unwrap();
            let dd1 = dt.map(|d| device.buffer_from_bytes(&f32_bytes(d)).unwrap());
            let od1 = device.buffer(c * 4).unwrap();
            let enc = device.encode().unwrap();
            encode_shortconv(
                &enc,
                ShortConvLaunch {
                    tokens: 1,
                    channels: c,
                    kernel_size: k,
                    ring_slots,
                    step_offset: prefill_t + accept_k + 3 + step,
                    plain_scale: false,
                },
                &xd1,
                &ring_gpu,
                &sw_buf,
                dd1.as_ref().zip(heads_opt),
                &od1,
            )
            .unwrap();
            enc.finish().unwrap();
            let got1 = od1.read_f32().unwrap();
            let want1 = cpu_step(&oracle_hist, cur, dt);
            oracle_hist.push(cur.to_vec());
            assert!(
                max_abs_diff(&got1, &want1) <= 2e-6,
                "ShortConv fused tokens=1 step {step} diverged"
            );
        }
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn swa_1024_and_global_attention_match_fp64_oracle_with_relpos_sinks_clipping_and_tails() {
    let device = open_test_device();

    // Case A: SWA-1024 with T = 1100 > W = 1024 (tests dual ring + batch KV wraparound at real W=1024!).
    // Case B: Unaligned head_dim = 37, d_rel = 13, global causal + log_scale (`n_floor = 4, alpha = 0.15`).
    for (is_swa, start_pos, num_q, h_q, h_kv, hd, d_rel, rel_ext, win) in [
        (
            true, 200usize, 900usize, 6usize, 2usize, 64usize, 16usize, 1024usize, 1024usize,
        ),
        (
            false, 5usize, 11usize, 6usize, 3usize, 37usize, 13usize, 8usize, 0usize,
        ),
    ] {
        let q_dim = h_q * hd;
        let kv_dim = h_kv * hd;
        let r_dim = h_q * d_rel;
        let total_len = start_pos + num_q;

        let k_raw = prng_f32(total_len * kv_dim, 0x101 + hd as u64, 3.0);
        let v_raw = prng_f32(total_len * kv_dim, 0x202 + hd as u64, 2.0);

        // Prep all KV vectors via `kv_prep_f32` and verify against FP64 clip/norm!
        let kr_buf = device.buffer_from_bytes(&f32_bytes(&k_raw)).unwrap();
        let vr_buf = device.buffer_from_bytes(&f32_bytes(&v_raw)).unwrap();
        let kp_buf = device.buffer(total_len * kv_dim * 4).unwrap();
        let vp_buf = device.buffer(total_len * kv_dim * 4).unwrap();
        let enc = device.encode().unwrap();
        encode_kv_prep(
            &enc, &kr_buf, &vr_buf, &kp_buf, &vp_buf, total_len, h_kv, hd, 22.627417, 1e-6,
        )
        .unwrap();
        enc.finish().unwrap();
        let k_prepped = kp_buf.read_f32().unwrap();
        let v_prepped = vp_buf.read_f32().unwrap();

        // Populate history (`0..start_pos`) in SWA ring or global cache:
        let hist_cap = if is_swa { win } else { total_len };
        let k_hist_buf = device.buffer(hist_cap * kv_dim * 4).unwrap();
        let v_hist_buf = device.buffer(hist_cap * kv_dim * 4).unwrap();
        if start_pos > 0 {
            let kh_in = kp_buf.f32_rows(0, start_pos, kv_dim).unwrap();
            let vh_in = vp_buf.f32_rows(0, start_pos, kv_dim).unwrap();
            let enc = device.encode().unwrap();
            if is_swa {
                encode_swa_ring_update(
                    &enc,
                    &kh_in,
                    &vh_in,
                    &k_hist_buf,
                    &v_hist_buf,
                    start_pos,
                    kv_dim,
                    win,
                    0,
                )
                .unwrap();
            } else {
                metal::nn::loop_ops::encode_kv_global_append(
                    &enc,
                    &kh_in,
                    &vh_in,
                    &k_hist_buf,
                    &v_hist_buf,
                    start_pos,
                    kv_dim,
                    hist_cap,
                    0,
                )
                .unwrap();
            }
            enc.finish().unwrap();
        }

        let k_batch_buf = kp_buf.f32_rows(start_pos, num_q, kv_dim).unwrap();
        let v_batch_buf = vp_buf.f32_rows(start_pos, num_q, kv_dim).unwrap();

        let q = prng_f32(num_q * q_dim, 0x303, 8.0);
        let q_scale: Vec<f32> = (0..q_dim).map(|i| 0.8 + ((i % 17) as f32) * 0.03).collect();
        let r_queries = prng_f32(num_q * r_dim, 0x404, 4.0);
        let r_scale: Vec<f32> = (0..r_dim).map(|i| 0.9 + ((i % 11) as f32) * 0.02).collect();
        let rel_proj = prng_f32(d_rel * rel_ext, 0x505, 0.35);
        let sinks = prng_f32(num_q * h_q, 0x606, 1.5);
        let gate = prng_f32(num_q * q_dim, 0x707, 2.5);

        let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
        let qsc_buf = device.buffer_from_bytes(&f32_bytes(&q_scale)).unwrap();
        let rq_buf = device.buffer_from_bytes(&f32_bytes(&r_queries)).unwrap();
        let rsc_buf = device.buffer_from_bytes(&f32_bytes(&r_scale)).unwrap();
        let rp_buf = device.buffer_from_bytes(&f32_bytes(&rel_proj)).unwrap();
        let sk_buf = device.buffer_from_bytes(&f32_bytes(&sinks)).unwrap();
        let gt_buf = device.buffer_from_bytes(&f32_bytes(&gate)).unwrap();
        let out_buf = device.buffer(num_q * q_dim * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_relpos_attention(
            &enc,
            RelPosAttentionLaunch {
                num_queries: num_q,
                num_q_heads: h_q,
                num_kv_heads: h_kv,
                head_dim: hd,
                start_pos,
                window_size: is_swa.then_some(win),
                q: &q_buf,
                k_hist: &k_hist_buf,
                v_hist: &v_hist_buf,
                k_batch: &k_batch_buf,
                v_batch: &v_batch_buf,
                qk_clip: Some((22.627417, Some(&qsc_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(metal::nn::loop_ops::RelPosBiasLaunch {
                    r_queries: &rq_buf,
                    rel_proj: &rp_buf,
                    rel_dim: d_rel,
                    rel_extent: rel_ext,
                    clip_threshold: Some(8.0),
                    clip_scale: Some(&rsc_buf),
                }),
                sinks: Some(&sk_buf),
                attn_gate: Some(&gt_buf),
                log_scale: (!is_swa).then_some((4, 0.15)),
                out: &out_buf,
            },
        )
        .unwrap();
        enc.finish().unwrap();
        let got = out_buf.read_f32().unwrap();

        // Exact FP64 attention reference on spot-checked queries (first, wraparound boundary, last):
        let check_qis: Vec<usize> = if num_q > 20 {
            vec![0, 1, 823, 824, 825, num_q - 2, num_q - 1]
        } else {
            (0..num_q).collect()
        };
        let n_rep = h_q / h_kv;
        let inv_sqrt_hd = 1.0 / (hd as f64).sqrt();
        for qi in check_qis {
            let pos = start_pos + qi;
            let tau = if !is_swa {
                1.0 + 0.15 * (((pos + 1) as f64 / 4.0).max(1.0)).ln()
            } else {
                1.0
            };
            let k_end = pos + 1;
            let k_start = if is_swa { k_end.saturating_sub(win) } else { 0 };
            for h in 0..h_q {
                let kvh = h / n_rep;
                let mut qh = l2_clip_f64_vec(
                    &q[qi * q_dim + h * hd..qi * q_dim + (h + 1) * hd],
                    Some(&q_scale[h * hd..(h + 1) * hd]),
                    Some(22.627417),
                );
                let mut rh = l2_clip_f64_vec(
                    &r_queries[qi * r_dim + h * d_rel..qi * r_dim + (h + 1) * d_rel],
                    Some(&r_scale[h * d_rel..(h + 1) * d_rel]),
                    Some(8.0),
                );
                for v in &mut qh {
                    *v *= tau;
                }
                for v in &mut rh {
                    *v *= tau;
                }

                let sink = f64::from(sinks[qi * h_q + h]);
                let mut max_s = sink;
                let mut scores = Vec::with_capacity(k_end - k_start);
                for kp in k_start..k_end {
                    let ks = &k_prepped[kp * kv_dim + kvh * hd..kp * kv_dim + (kvh + 1) * hd];
                    let dot: f64 = qh
                        .iter()
                        .zip(ks.iter())
                        .map(|(&a, &b)| a * f64::from(b))
                        .sum();
                    let dist = pos - kp;
                    let rb: f64 = if dist < rel_ext {
                        (0..d_rel)
                            .map(|rc| rh[rc] * f64::from(rel_proj[rc * rel_ext + dist]))
                            .sum()
                    } else {
                        0.0
                    };
                    let sc = dot * inv_sqrt_hd + rb;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }

                let mut denom = (sink - max_s).exp();
                let mut acc_v = vec![0.0f64; hd];
                for (idx, kp) in (k_start..k_end).enumerate() {
                    let w = (scores[idx] - max_s).exp();
                    denom += w;
                    let vs = &v_prepped[kp * kv_dim + kvh * hd..kp * kv_dim + (kvh + 1) * hd];
                    for j in 0..hd {
                        acc_v[j] += w * f64::from(vs[j]);
                    }
                }
                for j in 0..hd {
                    let g = f64::from(gate[qi * q_dim + h * hd + j]);
                    let sig = 1.0 / (1.0 + (-g).exp());
                    let want = (acc_v[j] / denom * sig) as f32;
                    let actual = got[qi * q_dim + h * hd + j];
                    let diff = (actual - want).abs();
                    assert!(
                        diff <= 2e-5,
                        "is_swa={is_swa} qi={qi} h={h} j={j}: got {actual}, want {want}, diff {diff}"
                    );
                }
            }
        }
    }

    // Sink-dominated (+80.0) check -> output ~ 0, plus negative control rejecting invalid GQA ratio.
    let q_tiny = device.buffer_from_bytes(&f32_bytes(&[1.0f32; 8])).unwrap();
    let kv_tiny = device.buffer_from_bytes(&f32_bytes(&[2.0f32; 4])).unwrap();
    let big_sink = device.buffer_from_bytes(&f32_bytes(&[80.0f32; 2])).unwrap();
    let out_tiny = device.buffer(8 * 4).unwrap();
    let enc = device.encode().unwrap();
    encode_relpos_attention(
        &enc,
        RelPosAttentionLaunch {
            num_queries: 1,
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            start_pos: 0,
            window_size: Some(4),
            q: &q_tiny,
            k_hist: &kv_tiny,
            v_hist: &kv_tiny,
            k_batch: &kv_tiny,
            v_batch: &kv_tiny,
            qk_clip: None,
            value_rms_norm_eps: None,
            rel_pos: None,
            sinks: Some(&big_sink),
            attn_gate: None,
            log_scale: None,
            out: &out_tiny,
        },
    )
    .unwrap();
    enc.finish().unwrap();
    for v in out_tiny.read_f32().unwrap() {
        assert!(v.abs() < 1e-12, "expected ~0 under +80 sink, got {v}");
    }

    let enc = device.encode().unwrap();
    assert!(encode_relpos_attention(
        &enc,
        RelPosAttentionLaunch {
            num_queries: 1,
            num_q_heads: 3,
            num_kv_heads: 2,
            head_dim: 4,
            start_pos: 0,
            window_size: None,
            q: &q_tiny,
            k_hist: &kv_tiny,
            v_hist: &kv_tiny,
            k_batch: &kv_tiny,
            v_batch: &kv_tiny,
            qk_clip: None,
            value_rms_norm_eps: None,
            rel_pos: None,
            sinks: None,
            attn_gate: None,
            log_scale: None,
            out: &out_tiny,
        },
    )
    .is_err());
    enc.finish().unwrap();
}

#[cfg(feature = "device-tests")]
#[test]
fn rank64_loop_controller_and_depth_attn_res_match_fp64_oracles_with_unaligned_tails() {
    let device = open_test_device();

    // 1. Rank-64 Loop Controller on BOTH real rank=64 & unaligned tail D=73, rank=19 (FP32 + BF16 + apply):
    for (rows, d, rank) in [(5usize, 256usize, 64usize), (3usize, 73usize, 19usize)] {
        let cur = prng_f32(rows * d, 0x1000 + d as u64, 1.7);
        let msg = prng_f32(rows * d, 0x2000 + d as u64, 1.3);
        let w_down = prng_f32(rank * 2 * d, 0x3000, 0.2);
        let wf_bf16: Vec<u16> = prng_f32(d * rank, 0x4000, 0.35)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect();
        let wg_bf16: Vec<u16> = prng_f32(d * rank, 0x5000, 0.35)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect();
        let wf_f32: Vec<f32> = wf_bf16.iter().map(|&b| bf16_to_f64(b) as f32).collect();
        let wg_f32: Vec<f32> = wg_bf16.iter().map(|&b| bf16_to_f64(b) as f32).collect();

        let cur_b = device.buffer_from_bytes(&f32_bytes(&cur)).unwrap();
        let msg_b = device.buffer_from_bytes(&f32_bytes(&msg)).unwrap();
        let concat_b = device.buffer(rows * 2 * d * 4).unwrap();
        let wd_b = device.buffer_from_bytes(&f32_bytes(&w_down)).unwrap();
        let gate_b = device.buffer(rows * rank * 4).unwrap();
        let wf_f32_b = device.buffer_from_bytes(&f32_bytes(&wf_f32)).unwrap();
        let wg_f32_b = device.buffer_from_bytes(&f32_bytes(&wg_f32)).unwrap();
        let wf_bf16_b = device.buffer_from_bytes(&u16_bytes(&wf_bf16)).unwrap();
        let wg_bf16_b = device.buffer_from_bytes(&u16_bytes(&wg_bf16)).unwrap();
        let f_pre_b = device.buffer(rows * d * 4).unwrap();
        let g_pre_b = device.buffer(rows * d * 4).unwrap();
        let out_f32_b = device.buffer(rows * d * 4).unwrap();
        let out_bf16_b = device.buffer(rows * d * 4).unwrap();
        let out_apply_b = device.buffer(rows * d * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_loop_rms_concat(&enc, &cur_b, &msg_b, &concat_b, rows, d, 1e-6).unwrap();
        metal::nn::loop_ops::encode_f32_matmul_row(
            &enc,
            rows,
            rank,
            2 * d,
            &concat_b,
            &wd_b,
            &gate_b,
        )
        .unwrap();
        encode_loop_controller_mix(
            &enc, &cur_b, &msg_b, &gate_b, &wf_f32_b, &wg_f32_b, &out_f32_b, rows, d, rank, false,
        )
        .unwrap();
        encode_loop_controller_mix(
            &enc,
            &cur_b,
            &msg_b,
            &gate_b,
            &wf_bf16_b,
            &wg_bf16_b,
            &out_bf16_b,
            rows,
            d,
            rank,
            true,
        )
        .unwrap();
        metal::nn::loop_ops::encode_f32_matmul_row(
            &enc, rows, d, rank, &gate_b, &wf_f32_b, &f_pre_b,
        )
        .unwrap();
        metal::nn::loop_ops::encode_f32_matmul_row(
            &enc, rows, d, rank, &gate_b, &wg_f32_b, &g_pre_b,
        )
        .unwrap();
        encode_loop_controller_apply(
            &enc,
            &cur_b,
            &msg_b,
            &f_pre_b,
            &g_pre_b,
            &out_apply_b,
            rows * d,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_f32 = out_f32_b.read_f32().unwrap();
        let got_bf16 = out_bf16_b.read_f32().unwrap();
        let got_apply = out_apply_b.read_f32().unwrap();

        // Exact FP64 controller oracle:
        let mut want = vec![0.0f32; rows * d];
        for b in 0..rows {
            let cn = rms_norm_f64_vec(&cur[b * d..(b + 1) * d], 1e-6);
            let mn = rms_norm_f64_vec(&msg[b * d..(b + 1) * d], 1e-6);
            let mut gate = vec![0.0f64; rank];
            for r in 0..rank {
                let wr = &w_down[r * 2 * d..(r + 1) * 2 * d];
                let d0: f64 = wr[..d]
                    .iter()
                    .zip(cn.iter())
                    .map(|(&w, &x)| f64::from(w) * x)
                    .sum();
                let d1: f64 = wr[d..]
                    .iter()
                    .zip(mn.iter())
                    .map(|(&w, &x)| f64::from(w) * x)
                    .sum();
                gate[r] = d0 + d1;
            }
            for col in 0..d {
                let fd: f64 = wf_f32[col * rank..(col + 1) * rank]
                    .iter()
                    .zip(gate.iter())
                    .map(|(&w, &g)| f64::from(w) * g)
                    .sum();
                let gd: f64 = wg_f32[col * rank..(col + 1) * rank]
                    .iter()
                    .zip(gate.iter())
                    .map(|(&w, &g)| f64::from(w) * g)
                    .sum();
                want[b * d + col] = ((1.0 - fd.tanh()) * f64::from(cur[b * d + col])
                    + gd.tanh() * f64::from(msg[b * d + col]))
                    as f32;
            }
        }
        assert!(max_abs_diff(&got_f32, &want) <= 1e-5);
        assert!(max_abs_diff(&got_bf16, &want) <= 1e-5);
        assert!(max_abs_diff(&got_apply, &want) <= 1e-5);
    }

    // 2. Depth `attn_res` across 0 blocks & 4 blocks, 1/3/4 queries, normalized & raw,
    //    unaligned D=67 & vec4-aligned D=128, in BOTH legacy `[rows, n_q, D]` and `q_major` `[n_q, rows, D]` layouts:
    for (num_blocks, num_q, norm_vals, d) in [
        (0usize, 1usize, true, 67usize),
        (4usize, 4usize, true, 67usize),
        (3usize, 3usize, false, 128usize),
        (4usize, 4usize, true, 128usize),
    ] {
        let rows = 4usize;
        let blocks_vec = prng_f32(
            num_blocks.max(1) * rows * d,
            0x6100 + num_blocks as u64,
            1.5,
        );
        let cur = prng_f32(rows * d, 0x6200, 1.2);
        let queries = prng_f32(num_q * d, 0x6300, 0.4);

        let blk_b = device.buffer_from_bytes(&f32_bytes(&blocks_vec)).unwrap();
        let cur_b = device.buffer_from_bytes(&f32_bytes(&cur)).unwrap();
        let q_b = device.buffer_from_bytes(&f32_bytes(&queries)).unwrap();
        let out_b = device.buffer(rows * num_q * d * 4).unwrap();
        let out_qm_b = device.buffer(rows * num_q * d * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_attn_res_mix(
            &enc,
            (num_blocks > 0).then_some(&blk_b),
            num_blocks,
            &cur_b,
            &q_b,
            &out_b,
            rows,
            d,
            num_q,
            norm_vals,
            1e-6,
        )
        .unwrap();
        encode_attn_res_mix_q_major(
            &enc,
            (num_blocks > 0).then_some(&blk_b),
            num_blocks,
            &cur_b,
            &q_b,
            &out_qm_b,
            rows,
            d,
            num_q,
            norm_vals,
            1e-6,
        )
        .unwrap();
        enc.finish().unwrap();
        let got = out_b.read_f32().unwrap();
        let got_qm = out_qm_b.read_f32().unwrap();

        let inv_sqrt_d = 1.0 / (d as f64).sqrt();
        let mut want = vec![0.0f32; rows * num_q * d];
        let mut want_qm = vec![0.0f32; rows * num_q * d];
        for b in 0..rows {
            let mut raw_s: Vec<Vec<f64>> = Vec::with_capacity(num_blocks + 1);
            let mut nrm_s: Vec<Vec<f64>> = Vec::with_capacity(num_blocks + 1);
            for s in 0..num_blocks {
                let sl = &blocks_vec[(s * rows + b) * d..(s * rows + b + 1) * d];
                raw_s.push(sl.iter().map(|&v| f64::from(v)).collect());
                nrm_s.push(rms_norm_f64_vec(sl, 1e-6));
            }
            let csl = &cur[b * d..(b + 1) * d];
            raw_s.push(csl.iter().map(|&v| f64::from(v)).collect());
            nrm_s.push(rms_norm_f64_vec(csl, 1e-6));

            let vals = if norm_vals { &nrm_s } else { &raw_s };
            for qi in 0..num_q {
                let qv = &queries[qi * d..(qi + 1) * d];
                let scores: Vec<f64> = nrm_s
                    .iter()
                    .map(|ks| {
                        ks.iter()
                            .zip(qv.iter())
                            .map(|(&sv, &q)| sv * f64::from(q))
                            .sum::<f64>()
                            * inv_sqrt_d
                    })
                    .collect();
                let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
                let denom: f64 = exps.iter().sum();
                for i in 0..d {
                    let sum: f64 = exps
                        .iter()
                        .zip(vals.iter())
                        .map(|(&e, vs)| (e / denom) * vs[i])
                        .sum();
                    want[(b * num_q + qi) * d + i] = sum as f32;
                    want_qm[(qi * rows + b) * d + i] = sum as f32;
                }
            }
        }
        let diff = max_abs_diff(&got, &want);
        assert!(
            diff <= 1e-5,
            "AttnRes legacy blocks={num_blocks} q={num_q} d={d} max_abs={diff}"
        );
        let diff_qm = max_abs_diff(&got_qm, &want_qm);
        assert!(
            diff_qm <= 1e-5,
            "AttnRes q_major blocks={num_blocks} q={num_q} d={d} max_abs={diff_qm}"
        );
    }

    // 3. Narrow split-K and wide `bf16_matmul_row_f32` across M=1 and M=5 (including tail K):
    for (rows, out_f, in_f) in [(1usize, 16usize, 320usize), (5, 64, 323), (1, 300, 260)] {
        let x = prng_f32(rows * in_f, 0x7100 + out_f as u64, 1.3);
        let w_u16: Vec<u16> = prng_f32(out_f * in_f, 0x7200 + in_f as u64, 0.25)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect();
        let xb = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
        let wb = device.buffer_from_bytes(&u16_bytes(&w_u16)).unwrap();
        let ob = device.buffer(rows * out_f * 4).unwrap();
        let enc = device.encode().unwrap();
        encode_bf16_matmul_row_f32(&enc, rows, out_f, in_f, &xb, &wb, &ob).unwrap();
        enc.finish().unwrap();
        let got = ob.read_f32().unwrap();
        let mut want = vec![0.0f32; rows * out_f];
        for r in 0..rows {
            for n in 0..out_f {
                let s: f64 = (0..in_f)
                    .map(|k| f64::from(x[r * in_f + k]) * bf16_to_f64(w_u16[n * in_f + k]))
                    .sum();
                want[r * out_f + n] = s as f32;
            }
        }
        let diff = max_abs_diff(&got, &want);
        assert!(
            diff <= 2e-5,
            "bf16_matmul_row ({rows}x{out_f}x{in_f}) max_abs={diff}"
        );
    }
}

// ---------------------------------------------------------------------------
// Affine Quantization Fixture Helpers for MoE (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`)
// ---------------------------------------------------------------------------

fn pack_affine_codes(codes: &[u8], bits: u32) -> Vec<u32> {
    let bytes: Vec<u8> = match bits {
        4 => codes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[c0, c1]| (c0 & 0x0F) | ((c1 & 0x0F) << 4))
            .collect(),
        5 => {
            let mut out = Vec::with_capacity(codes.len() * 5 / 8);
            for &[c0, c1, c2, c3, c4, c5, c6, c7] in codes.as_chunks::<8>().0 {
                out.push(c0 | ((c1 & 0x07) << 5));
                out.push((c1 >> 3) | (c2 << 2) | ((c3 & 0x01) << 7));
                out.push((c3 >> 1) | ((c4 & 0x0F) << 4));
                out.push((c4 >> 4) | (c5 << 1) | ((c6 & 0x03) << 6));
                out.push((c6 >> 2) | (c7 << 3));
            }
            out
        }
        6 => {
            let mut out = Vec::with_capacity(codes.len() * 3 / 4);
            for &[c0, c1, c2, c3] in codes.as_chunks::<4>().0 {
                out.push(c0 | ((c1 & 0x03) << 6));
                out.push((c1 >> 2) | ((c2 & 0x0F) << 4));
                out.push((c2 >> 4) | (c3 << 2));
            }
            out
        }
        8 => codes.to_vec(),
        _ => unreachable!(),
    };
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

struct ExpertAffineFixture {
    packed: Buffer,
    scales: Buffer,
    biases: Buffer,
    dequant_f32: Vec<f32>,
}

impl ExpertAffineFixture {
    fn generate(
        device: &Device,
        bits: u32,
        num_experts: usize,
        out_f: usize,
        in_f: usize,
        seed: u64,
    ) -> Self {
        assert_eq!(in_f % 64, 0);
        let groups = in_f / 64;
        let qmax = (1u32 << bits) - 1;
        let total_rows = num_experts * out_f;

        let mut state = seed | 1;
        let mut next_u32 = || -> u32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 32) as u32
        };

        let mut all_words = Vec::new();
        let mut all_scales = Vec::with_capacity(total_rows * groups);
        let mut all_biases = Vec::with_capacity(total_rows * groups);
        let mut dequant_f32 = Vec::with_capacity(total_rows * in_f);

        let w_scale = 1.0 / (in_f as f32).sqrt();
        for _r in 0..total_rows {
            let mut row_codes = Vec::with_capacity(in_f);
            for _g in 0..groups {
                let s_u = ((next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
                let b_u = ((next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
                let sc = f32_to_bf16_rne((0.4 + s_u * 1.2) * w_scale / (qmax as f32 * 0.5));
                let bi = f32_to_bf16_rne((b_u * 2.0 - 1.0) * 0.35 * w_scale);
                all_scales.push(sc);
                all_biases.push(bi);
                let sc_f = bf16_to_f64(sc);
                let bi_f = bf16_to_f64(bi);
                for _k in 0..64 {
                    let q = ((next_u32() >> 16) & qmax) as u8;
                    row_codes.push(q);
                    dequant_f32.push((f64::from(q) * sc_f + bi_f) as f32);
                }
            }
            all_words.extend(pack_affine_codes(&row_codes, bits));
        }

        Self {
            packed: device.buffer_from_bytes(&u32_bytes(&all_words)).unwrap(),
            scales: device.buffer_from_bytes(&u16_bytes(&all_scales)).unwrap(),
            biases: device.buffer_from_bytes(&u16_bytes(&all_biases)).unwrap(),
            dequant_f32,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_moe_oracle_f64(
    x: &[f32],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w13: &[f32],
    w2: &[f32],
    num_tokens: usize,
    top_k: usize,
    d: usize,
    inter: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; num_tokens * d];
    let w13_stride = 2 * inter * d;
    let w2_stride = d * inter;
    for t in 0..num_tokens {
        let xt = &x[t * d..(t + 1) * d];
        let mut accum = vec![0.0f64; d];
        for k in 0..top_k {
            let eid = topk_ids[t * top_k + k] as usize;
            let rw = f64::from(topk_weights[t * top_k + k]);
            let w13_e = &w13[eid * w13_stride..(eid + 1) * w13_stride];
            let w2_e = &w2[eid * w2_stride..(eid + 1) * w2_stride];
            let mut act = vec![0.0f64; inter];
            for j in 0..inter {
                let g: f64 = w13_e[2 * j * d..(2 * j + 1) * d]
                    .iter()
                    .zip(xt.iter())
                    .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                    .sum();
                let u: f64 = w13_e[(2 * j + 1) * d..(2 * j + 2) * d]
                    .iter()
                    .zip(xt.iter())
                    .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
                    .sum();
                act[j] = situ_f64(g, u, 4.0, 25.0);
            }
            for col in 0..d {
                let y: f64 = w2_e[col * inter..(col + 1) * inter]
                    .iter()
                    .zip(act.iter())
                    .map(|(&w, &av)| f64::from(w) * av)
                    .sum();
                accum[col] += rw * y;
            }
        }
        for col in 0..d {
            out[t * d + col] = accum[col] as f32;
        }
    }
    out
}

#[cfg(feature = "device-tests")]
#[test]
fn moe_router_indirect_gemv_and_bucketed_gemm_match_fp64_oracle_across_q4_q5_q6_q8_bf16() {
    let device = open_test_device();

    // 1. Router exact tie-breaking + bias test:
    {
        let logits = [
            -2.0f32, 1.0, -1.0, 1.0, 1.0, -3.0, // tok 0: exact tie on 1, 3, 4 -> [1, 3]
            0.2f32, 0.5, -1.0, 0.4, -0.5, -0.2, // tok 1: bias lifts 5 above 1 -> [5, 1]
        ];
        let bias = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.6];
        let l_buf = device.buffer_from_bytes(&f32_bytes(&logits)).unwrap();
        let b_buf = device.buffer_from_bytes(&f32_bytes(&bias)).unwrap();
        let ids_buf = device.buffer(4 * 4).unwrap();
        let wts_buf = device.buffer(4 * 4).unwrap();
        let enc = device.encode().unwrap();
        encode_moe_route_topk(
            &enc,
            &l_buf,
            Some(&b_buf),
            &ids_buf,
            &wts_buf,
            2,
            6,
            2,
            MoeScoringKind::Sigmoid,
            8.0,
            true,
        )
        .unwrap();
        enc.finish().unwrap();
        let ids = ids_buf.read_u32().unwrap();
        let wts = wts_buf.read_f32().unwrap();
        assert_eq!(ids, vec![1, 3, 5, 1]);
        assert!((wts[0] - 4.0).abs() <= 1e-6 && (wts[1] - 4.0).abs() <= 1e-6);
        assert!((wts[2] + wts[3] - 8.0).abs() <= 1e-5);
    }

    // 2. Indirect Grouped MoE GEMV (M=1 & M=5) AND Virtual-Layer-First 3-Bucket Grouped GEMM
    //    (T=75 -> 75*4=300 assignments across 8 experts -> hits m64, m32, and m16 buckets!)
    //    across Q4G64, Q5G64, Q6G64, Q8G64!
    let num_experts = 8usize;
    let top_k = 4usize;
    let d = 128usize;
    let inter = 64usize;
    let max_t = 75usize;
    let situ = MoeActivationKind::Situ {
        gate_softcap: 4.0,
        up_softcap: 25.0,
    };

    let ws = MoeGroupedWorkspace::allocate(&device, max_t, num_experts, top_k, d, inter).unwrap();
    let x_all = prng_f32(max_t * d, 0x7000, 1.4);
    // Construct biased router logits so different experts land in 0, <16, 17..32, 33..48, >=64 buckets!
    let mut logits_all = prng_f32(max_t * num_experts, 0x7100, 1.2);
    for t in 0..max_t {
        logits_all[t * num_experts] += 4.0; // ~75 tokens -> 64 + 16 bucket!
        logits_all[t * num_experts + 1] += if t < 38 { 3.5 } else { -4.0 }; // ~38 -> 32 + 16 bucket!
        logits_all[t * num_experts + 2] += if t < 24 { 3.5 } else { -4.0 }; // ~24 -> 32 bucket!
        logits_all[t * num_experts + 7] -= 8.0; // 0 tokens -> inactive expert!
    }
    let router_bias = prng_f32(num_experts, 0x7200, 0.15);

    let x_buf = device.buffer_from_bytes(&f32_bytes(&x_all)).unwrap();
    let l_buf = device.buffer_from_bytes(&f32_bytes(&logits_all)).unwrap();
    let b_buf = device.buffer_from_bytes(&f32_bytes(&router_bias)).unwrap();

    for bits in [4u32, 5, 6, 8] {
        let w13_fix = ExpertAffineFixture::generate(
            &device,
            bits,
            num_experts,
            2 * inter,
            d,
            0x8000 + bits as u64,
        );
        let w2_fix = ExpertAffineFixture::generate(
            &device,
            bits,
            num_experts,
            d,
            inter,
            0x9000 + bits as u64,
        );
        let w13_ref = MoeExpertWeights::Affine {
            bits,
            packed: &w13_fix.packed,
            scales: &w13_fix.scales,
            biases: &w13_fix.biases,
        };
        let w2_ref = MoeExpertWeights::Affine {
            bits,
            packed: &w2_fix.packed,
            scales: &w2_fix.scales,
            biases: &w2_fix.biases,
        };

        // Check M = 1 (decode `_m1`), M = 5 & M = 8 (verify `_m8`), M = 12 (general `_m16`),
        // and T = 75 (Bucketed GEMM):
        for &m in &[1usize, 5, 8, 12, max_t] {
            let out_buf = device.buffer(m * d * 4).unwrap();
            let enc = device.encode().unwrap();
            encode_moe_route_topk(
                &enc,
                &l_buf,
                Some(&b_buf),
                &ws.topk_ids,
                &ws.topk_weights,
                m,
                num_experts,
                top_k,
                MoeScoringKind::Sigmoid,
                8.0,
                true,
            )
            .unwrap();
            if m <= 16 {
                encode_moe_indirect_gemv(&enc, &x_buf, w13_ref, w2_ref, &ws, &out_buf, m, situ)
                    .unwrap();
            } else {
                encode_moe_bucketed_gemm(&enc, &x_buf, w13_ref, w2_ref, &ws, &out_buf, m, situ)
                    .unwrap();
            }
            enc.finish().unwrap();

            let ids = ws.topk_ids.read_u32().unwrap();
            let wts = ws.topk_weights.read_f32().unwrap();
            let got = out_buf.read_f32().unwrap();
            let want = cpu_moe_oracle_f64(
                &x_all[..m * d],
                &ids[..m * top_k],
                &wts[..m * top_k],
                &w13_fix.dequant_f32,
                &w2_fix.dequant_f32,
                m,
                top_k,
                d,
                inter,
            );

            // Reference: exact FP64 MoE oracle; GEMV is pure FP32 (`1e-4`), GEMM uses FP16 HMMA (`3e-3`).
            let tol = if m <= 16 { 1.0e-4 } else { 3.0e-3 };
            let (max_abs, scaled, ok) = check_scaled_tol(&got, &want, tol);
            assert!(
                ok,
                "Q{bits}G64 m={m} MoE failed: max_abs={max_abs:.6}, scaled={scaled:.6} > {tol}"
            );
        }
    }

    // 3. Dense BF16 unaligned-tail test (`D = 73, inter = 53`) across BOTH Indirect GEMV and Bucketed GEMM!
    {
        let d_tail = 73usize;
        let inter_tail = 53usize;
        let t_tail = 37usize;
        let ws_bf =
            MoeGroupedWorkspace::allocate(&device, t_tail, 6, 2, d_tail, inter_tail).unwrap();
        let x_bf = prng_f32(t_tail * d_tail, 0xa100, 1.3);
        let l_bf = prng_f32(t_tail * 6, 0xa200, 1.5);
        let w13_u16: Vec<u16> = prng_f32(6 * 2 * inter_tail * d_tail, 0xa300, 0.15)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect();
        let w2_u16: Vec<u16> = prng_f32(6 * d_tail * inter_tail, 0xa400, 0.15)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect();
        let w13_deq: Vec<f32> = w13_u16.iter().map(|&b| bf16_to_f64(b) as f32).collect();
        let w2_deq: Vec<f32> = w2_u16.iter().map(|&b| bf16_to_f64(b) as f32).collect();

        let xb = device.buffer_from_bytes(&f32_bytes(&x_bf)).unwrap();
        let lb = device.buffer_from_bytes(&f32_bytes(&l_bf)).unwrap();
        let w13_b = device.buffer_from_bytes(&u16_bytes(&w13_u16)).unwrap();
        let w2_b = device.buffer_from_bytes(&u16_bytes(&w2_u16)).unwrap();

        for &m in &[3usize, t_tail] {
            let out_b = device.buffer(m * d_tail * 4).unwrap();
            let enc = device.encode().unwrap();
            encode_moe_route_topk(
                &enc,
                &lb,
                None,
                &ws_bf.topk_ids,
                &ws_bf.topk_weights,
                m,
                6,
                2,
                MoeScoringKind::Sigmoid,
                8.0,
                true,
            )
            .unwrap();
            if m <= 16 {
                encode_moe_indirect_gemv(
                    &enc,
                    &xb,
                    MoeExpertWeights::Bf16 { weight: &w13_b },
                    MoeExpertWeights::Bf16 { weight: &w2_b },
                    &ws_bf,
                    &out_b,
                    m,
                    situ,
                )
                .unwrap();
            } else {
                encode_moe_bucketed_gemm(
                    &enc,
                    &xb,
                    MoeExpertWeights::Bf16 { weight: &w13_b },
                    MoeExpertWeights::Bf16 { weight: &w2_b },
                    &ws_bf,
                    &out_b,
                    m,
                    situ,
                )
                .unwrap();
            }
            enc.finish().unwrap();

            let ids = ws_bf.topk_ids.read_u32().unwrap();
            let wts = ws_bf.topk_weights.read_f32().unwrap();
            let got = out_b.read_f32().unwrap();
            let want = cpu_moe_oracle_f64(
                &x_bf[..m * d_tail],
                &ids[..m * 2],
                &wts[..m * 2],
                &w13_deq,
                &w2_deq,
                m,
                2,
                d_tail,
                inter_tail,
            );
            let tol = if m <= 16 { 1.0e-4 } else { 3.0e-3 };
            let (_, scaled, ok) = check_scaled_tol(&got, &want, tol);
            assert!(ok, "BF16 unaligned tail m={m} scaled={scaled} > {tol}");

            // Negative control: perturbing one output slot must trip the tolerance gate!
            let mut bad = got.clone();
            bad[0] += 0.5;
            assert!(!check_scaled_tol(&bad, &want, tol).2);
        }

        // Negative control: unaligned affine in_features (73 % 64 != 0) & misaligned indirect offset rejected!
        let enc = device.encode().unwrap();
        assert!(encode_moe_indirect_gemv(
            &enc,
            &xb,
            MoeExpertWeights::Affine {
                bits: 4,
                packed: &w13_b,
                scales: &w13_b,
                biases: &w13_b,
            },
            MoeExpertWeights::Bf16 { weight: &w2_b },
            &ws_bf,
            &xb,
            1,
            situ,
        )
        .is_err());
        assert!(enc
            .dispatch_threadgroups_indirect("moe_gemv_w2_bf16", &ws_bf.indirect_args, 2, 128)
            .is_err());
        enc.finish().unwrap();
    }
}

/// Same-process uncontended microbenchmark on `Inkling-2-Mini` geometry
/// (`E = 128`, `top_k = 8`, `D = 2304`, `inter = 1152`):
/// - `Indirect Grouped MoE GEMV` (`M = 1`)
/// - `Virtual-Layer-First Bucketed Grouped MoE GEMM` (`T = 512` and `T = 2048`)
///
/// Run with: `cargo test --release -p metal bench_loop_ops_moe -- --ignored --nocapture`
#[cfg(feature = "device-tests")]
#[test]
#[ignore = "full-shape 128-expert microbenchmark; run with --release --ignored --nocapture"]
fn bench_loop_ops_moe_m5_max() {
    let device = open_test_device();
    println!(
        "=== Inkling-2-Mini MoE Microbenchmark on {} ({:?}/{:?}) ===",
        device.name(),
        device.architecture(),
        device.metal_version()
    );

    let num_experts = 128usize;
    let top_k = 8usize;
    let d = 2304usize;
    let inter = 1152usize;
    let max_t = 2048usize;
    let situ = MoeActivationKind::Situ {
        gate_softcap: 4.0,
        up_softcap: 25.0,
    };

    let ws = MoeGroupedWorkspace::allocate(&device, max_t, num_experts, top_k, d, inter).unwrap();
    let x_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(max_t * d, 0xb100, 1.0)))
        .unwrap();
    let logits_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(max_t * num_experts, 0xb200, 1.0)))
        .unwrap();
    let bias_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(num_experts, 0xb300, 0.1)))
        .unwrap();
    let out_buf = device.buffer(max_t * d * 4).unwrap();

    for bits in [4u32, 5, 8] {
        let w13_fix = ExpertAffineFixture::generate(
            &device,
            bits,
            num_experts,
            2 * inter,
            d,
            0xc000 + bits as u64,
        );
        let w2_fix = ExpertAffineFixture::generate(
            &device,
            bits,
            num_experts,
            d,
            inter,
            0xd000 + bits as u64,
        );
        let w13_ref = MoeExpertWeights::Affine {
            bits,
            packed: &w13_fix.packed,
            scales: &w13_fix.scales,
            biases: &w13_fix.biases,
        };
        let w2_ref = MoeExpertWeights::Affine {
            bits,
            packed: &w2_fix.packed,
            scales: &w2_fix.scales,
            biases: &w2_fix.biases,
        };

        // Active weight bytes read at M=1 (8 distinct experts, w13=[2304,2304] + w2=[2304,1152] per expert):
        let group_bytes = (bits as usize * 8) + 4; // packed + bf16 scale + bf16 bias per 64 weights
        let per_expert_weights = (2 * inter * d) + (d * inter);
        let active_bytes_m1 = (top_k * (per_expert_weights / 64) * group_bytes) as f64;

        // Warmup + measure M = 1 Indirect GEMV (20 dispatches per command buffer to amortize host commit):
        for _ in 0..8 {
            let enc = device.encode().unwrap();
            encode_moe_route_topk(
                &enc,
                &logits_buf,
                Some(&bias_buf),
                &ws.topk_ids,
                &ws.topk_weights,
                1,
                num_experts,
                top_k,
                MoeScoringKind::Sigmoid,
                8.0,
                true,
            )
            .unwrap();
            encode_moe_indirect_gemv(&enc, &x_buf, w13_ref, w2_ref, &ws, &out_buf, 1, situ)
                .unwrap();
            enc.finish().unwrap();
        }
        let batch_reps = 20usize;
        let mut best_gemv_ms = f64::INFINITY;
        for _ in 0..10 {
            let enc = device.encode_plain().unwrap();
            for _ in 0..batch_reps {
                encode_moe_route_topk(
                    &enc,
                    &logits_buf,
                    Some(&bias_buf),
                    &ws.topk_ids,
                    &ws.topk_weights,
                    1,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    8.0,
                    true,
                )
                .unwrap();
                encode_moe_indirect_gemv(&enc, &x_buf, w13_ref, w2_ref, &ws, &out_buf, 1, situ)
                    .unwrap();
            }
            let t0 = Instant::now();
            let timing = enc.finish_timed().unwrap();
            let gpu_ms =
                (timing.gpu_end_seconds - timing.gpu_start_seconds) * 1000.0 / (batch_reps as f64);
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0 / (batch_reps as f64);
            best_gemv_ms = best_gemv_ms.min(if gpu_ms > 0.0 { gpu_ms } else { wall_ms });
        }
        let bw_gbs = (active_bytes_m1 / 1e9) / (best_gemv_ms / 1e3);
        println!(
            "[MEASURED] Q{bits}G64 Indirect Grouped MoE GEMV (M=1, E=128, top_k=8): {:.4} ms/layer ({:.2} GB/s effective weight BW, {:.2} ms / 48 virtual layers)",
            best_gemv_ms,
            bw_gbs,
            best_gemv_ms * 48.0
        );

        // Warmup + measure M = 8 Indirect GEMV (speculative verify):
        for _ in 0..8 {
            let enc = device.encode().unwrap();
            encode_moe_route_topk(
                &enc,
                &logits_buf,
                Some(&bias_buf),
                &ws.topk_ids,
                &ws.topk_weights,
                8,
                num_experts,
                top_k,
                MoeScoringKind::Sigmoid,
                8.0,
                true,
            )
            .unwrap();
            encode_moe_indirect_gemv(&enc, &x_buf, w13_ref, w2_ref, &ws, &out_buf, 8, situ)
                .unwrap();
            enc.finish().unwrap();
        }
        let ids_m8 = ws.topk_ids.read_u32().unwrap();
        let mut unique_m8 = ids_m8[..8 * top_k].to_vec();
        unique_m8.sort_unstable();
        unique_m8.dedup();
        let active_bytes_m8 = (unique_m8.len() * (per_expert_weights / 64) * group_bytes) as f64;
        let mut best_gemv8_ms = f64::INFINITY;
        for _ in 0..10 {
            let enc = device.encode_plain().unwrap();
            for _ in 0..10 {
                encode_moe_route_topk(
                    &enc,
                    &logits_buf,
                    Some(&bias_buf),
                    &ws.topk_ids,
                    &ws.topk_weights,
                    8,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    8.0,
                    true,
                )
                .unwrap();
                encode_moe_indirect_gemv(&enc, &x_buf, w13_ref, w2_ref, &ws, &out_buf, 8, situ)
                    .unwrap();
            }
            let timing = enc.finish_timed().unwrap();
            let gpu_ms = (timing.gpu_end_seconds - timing.gpu_start_seconds) * 1000.0 / 10.0;
            best_gemv8_ms = best_gemv8_ms.min(gpu_ms);
        }
        let bw8_gbs = (active_bytes_m8 / 1e9) / (best_gemv8_ms / 1e3);
        println!(
            "[MEASURED] Q{bits}G64 Indirect Grouped MoE GEMV (M=8, E=128, top_k=8, {} unique experts): {:.4} ms/layer ({:.2} GB/s effective weight BW, {:.2} ms / 48 virtual layers)",
            unique_m8.len(),
            best_gemv8_ms,
            bw8_gbs,
            best_gemv8_ms * 48.0
        );

        // Warmup + measure T = 512 and T = 2048 Virtual-Layer-First Bucketed Grouped GEMM:
        for &t in &[512usize, 2048] {
            for _ in 0..4 {
                let enc = device.encode_plain().unwrap();
                encode_moe_route_topk(
                    &enc,
                    &logits_buf,
                    Some(&bias_buf),
                    &ws.topk_ids,
                    &ws.topk_weights,
                    t,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    8.0,
                    true,
                )
                .unwrap();
                encode_moe_bucketed_gemm(&enc, &x_buf, w13_ref, w2_ref, &ws, &out_buf, t, situ)
                    .unwrap();
                enc.finish().unwrap();
            }
            let mut best_gemm_ms = f64::INFINITY;
            for _ in 0..8 {
                let enc = device.encode_plain().unwrap();
                encode_moe_route_topk(
                    &enc,
                    &logits_buf,
                    Some(&bias_buf),
                    &ws.topk_ids,
                    &ws.topk_weights,
                    t,
                    num_experts,
                    top_k,
                    MoeScoringKind::Sigmoid,
                    8.0,
                    true,
                )
                .unwrap();
                encode_moe_bucketed_gemm(&enc, &x_buf, w13_ref, w2_ref, &ws, &out_buf, t, situ)
                    .unwrap();
                let timing = enc.finish_timed().unwrap();
                let gpu_ms = (timing.gpu_end_seconds - timing.gpu_start_seconds) * 1000.0;
                best_gemm_ms = best_gemm_ms.min(gpu_ms);
            }
            // Total FLOPs per virtual MoE layer = 2 * (T * top_k) * (2*inter*D + D*inter) = 6 * T * top_k * D * inter
            let flops = 6.0 * (t as f64) * (top_k as f64) * (d as f64) * (inter as f64);
            let tflops = (flops / 1e12) / (best_gemm_ms / 1e3);
            let all_experts_bytes = (num_experts * (per_expert_weights / 64) * group_bytes) as f64;
            let eff_bw = (all_experts_bytes / 1e9) / (best_gemm_ms / 1e3);
            println!(
                "[MEASURED] Q{bits}G64 Virtual-Layer-First Grouped MoE GEMM (T={t}, E=128, top_k=8): {:.3} ms/layer ({:.2} TFLOPS, {:.2} GB/s weight BW, {:.3} s / 48 virtual layers)",
                best_gemm_ms,
                tflops,
                eff_bw,
                (best_gemm_ms * 48.0) / 1000.0
            );
        }
    }
}

#[cfg(feature = "device-tests")]
#[test]
fn bf16_kv_attention_and_split_gqa_match_fp64_oracle_and_negative_controls() {
    use metal::nn::loop_ops::{
        encode_kv_global_append_bf16, encode_relpos_attention_bf16_kv,
        encode_relpos_attention_bf16_kv_split, encode_relpos_attention_bf16_kv_split_configured,
        encode_swa_ring_update_bf16, RelPosAttnSplitScratch, RelPosBiasLaunch,
    };

    let device = open_test_device();
    let bf16_round = |v: f32| -> f32 { f32::from_bits(u32::from(f32_to_bf16_rne(v)) << 16) };

    // Cover:
    // 1. M=1 Local SWA-1024 with ring wraparound (start=1100 > W=1024), GQA=3 (24Q/8KV, HD=128) -> splits > 1
    // 2. M=8 Global causal (start=620), GQA=3 (24Q/8KV, HD=128) + log_scale -> mq_split (splits > 1)
    // 3. M=1 Global short context (start=40 < 128), GQA=4 (16Q/4KV, HD=128) -> splits == 1 direct write
    // 4. M=5 SWA-64 wraparound (start=100, unaligned M=5), GQA=2 (8Q/4KV, HD=128) -> mq_split (splits == 1 & > 1)
    // 5. M=4 Global MHA (GQA=1, HD=128, no rel_pos, no sinks, no gate) -> mq_split
    // 6. Unaligned tail HD=37, d_rel=13 (fallback to `attn_relpos_bf16_kv`)
    let cases = [
        (
            true, 1100usize, 1usize, 24usize, 8usize, 128usize, 16usize, 1024usize, 1024usize,
            true, true, true,
        ),
        (false, 620, 8, 24, 8, 128, 16, 1024, 0, true, true, true),
        (false, 40, 1, 16, 4, 128, 16, 256, 0, true, true, true),
        (true, 100, 5, 8, 4, 128, 16, 128, 64, true, true, true),
        (false, 200, 4, 4, 4, 128, 0, 0, 0, false, false, false),
        (false, 11, 5, 6, 3, 37, 13, 16, 0, true, true, true),
    ];

    for (
        ci,
        (
            is_swa,
            start_pos,
            num_q,
            h_q,
            h_kv,
            hd,
            d_rel,
            rel_ext,
            win,
            use_rel,
            use_sinks,
            use_gate,
        ),
    ) in cases.into_iter().enumerate()
    {
        let q_dim = h_q * hd;
        let kv_dim = h_kv * hd;
        let r_dim = h_q * d_rel.max(1);
        let total_len = start_pos + num_q;
        let seed = 0x5500 + (ci as u64) * 0x100;

        let k_raw = prng_f32(total_len * kv_dim, seed + 1, 2.5);
        let v_raw = prng_f32(total_len * kv_dim, seed + 2, 2.0);
        let kr_buf = device.buffer_from_bytes(&f32_bytes(&k_raw)).unwrap();
        let vr_buf = device.buffer_from_bytes(&f32_bytes(&v_raw)).unwrap();
        let kp_buf = device.buffer(total_len * kv_dim * 4).unwrap();
        let vp_buf = device.buffer(total_len * kv_dim * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_kv_prep(
            &enc, &kr_buf, &vr_buf, &kp_buf, &vp_buf, total_len, h_kv, hd, 22.627417, 1e-6,
        )
        .unwrap();
        enc.finish().unwrap();
        let k_prepped = kp_buf.read_f32().unwrap();
        let v_prepped = vp_buf.read_f32().unwrap();

        // Populate BF16 history (`0..start_pos`, 2 B/elem) via `*_bf16` write kernels:
        let hist_cap = if is_swa { win } else { total_len };
        let k_hist_buf = device.buffer(hist_cap * kv_dim * 2).unwrap();
        let v_hist_buf = device.buffer(hist_cap * kv_dim * 2).unwrap();
        if start_pos > 0 {
            let kh_in = kp_buf.f32_rows(0, start_pos, kv_dim).unwrap();
            let vh_in = vp_buf.f32_rows(0, start_pos, kv_dim).unwrap();
            let enc = device.encode().unwrap();
            if is_swa {
                encode_swa_ring_update_bf16(
                    &enc,
                    &kh_in,
                    &vh_in,
                    &k_hist_buf,
                    &v_hist_buf,
                    start_pos,
                    kv_dim,
                    win,
                    0,
                )
                .unwrap();
            } else {
                encode_kv_global_append_bf16(
                    &enc,
                    &kh_in,
                    &vh_in,
                    &k_hist_buf,
                    &v_hist_buf,
                    start_pos,
                    kv_dim,
                    hist_cap,
                    0,
                )
                .unwrap();
            }
            enc.finish().unwrap();
        }

        let k_batch_buf = kp_buf.f32_rows(start_pos, num_q, kv_dim).unwrap();
        let v_batch_buf = vp_buf.f32_rows(start_pos, num_q, kv_dim).unwrap();

        let q = prng_f32(num_q * q_dim, seed + 3, 6.0);
        let q_scale: Vec<f32> = (0..q_dim).map(|i| 0.8 + ((i % 17) as f32) * 0.03).collect();
        let r_queries = prng_f32(num_q * r_dim, seed + 4, 3.0);
        let r_scale: Vec<f32> = (0..r_dim).map(|i| 0.9 + ((i % 11) as f32) * 0.02).collect();
        let rel_proj = prng_f32(d_rel.max(1) * rel_ext.max(1), seed + 5, 0.25);
        let sinks = prng_f32(num_q * h_q, seed + 6, 1.5);
        let gate = prng_f32(num_q * q_dim, seed + 7, 2.5);

        let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
        let qsc_buf = device.buffer_from_bytes(&f32_bytes(&q_scale)).unwrap();
        let rq_buf = device.buffer_from_bytes(&f32_bytes(&r_queries)).unwrap();
        let rsc_buf = device.buffer_from_bytes(&f32_bytes(&r_scale)).unwrap();
        let rp_buf = device.buffer_from_bytes(&f32_bytes(&rel_proj)).unwrap();
        let sk_buf = device.buffer_from_bytes(&f32_bytes(&sinks)).unwrap();
        let gt_buf = device.buffer_from_bytes(&f32_bytes(&gate)).unwrap();
        let out_single = device.buffer(num_q * q_dim * 4).unwrap();
        let out_split = device.buffer(num_q * q_dim * 4).unwrap();
        let out_sq_split = device.buffer(num_q * q_dim * 4).unwrap();

        let max_slots = 128usize;
        let pv_buf = device.buffer(max_slots * h_q * 128 * 4).unwrap();
        let ml_buf = device.buffer(max_slots * h_q * 2 * 4).unwrap();
        let scratch = RelPosAttnSplitScratch {
            partial_v: &pv_buf,
            partial_ml: &ml_buf,
            max_slots_per_head: max_slots,
        };

        let base_cfg = RelPosAttentionLaunch {
            num_queries: num_q,
            num_q_heads: h_q,
            num_kv_heads: h_kv,
            head_dim: hd,
            start_pos,
            window_size: is_swa.then_some(win),
            q: &q_buf,
            k_hist: &k_hist_buf,
            v_hist: &v_hist_buf,
            k_batch: &k_batch_buf,
            v_batch: &v_batch_buf,
            qk_clip: Some((22.627417, Some(&qsc_buf), false)),
            value_rms_norm_eps: None,
            rel_pos: use_rel.then_some(RelPosBiasLaunch {
                r_queries: &rq_buf,
                rel_proj: &rp_buf,
                rel_dim: d_rel,
                rel_extent: rel_ext,
                clip_threshold: Some(8.0),
                clip_scale: Some(&rsc_buf),
            }),
            sinks: use_sinks.then_some(&sk_buf),
            attn_gate: use_gate.then_some(&gt_buf),
            log_scale: (!is_swa && use_rel).then_some((16, 0.15)),
            out: &out_single,
        };

        let enc = device.encode().unwrap();
        encode_relpos_attention_bf16_kv(&enc, base_cfg).unwrap();
        encode_relpos_attention_bf16_kv_split(
            &enc,
            RelPosAttentionLaunch {
                out: &out_split,
                ..base_cfg
            },
            scratch,
        )
        .unwrap();
        encode_relpos_attention_bf16_kv_split_configured(
            &enc,
            RelPosAttentionLaunch {
                out: &out_sq_split,
                ..base_cfg
            },
            scratch,
            Some(4),
        )
        .unwrap();
        enc.finish().unwrap();

        let got_single = out_single.read_f32().unwrap();
        let got_split = out_split.read_f32().unwrap();
        let got_sq_split = out_sq_split.read_f32().unwrap();

        // Exact FP64 oracle using exact BF16-rounded history (`kp < start_pos`) and FP32 batch (`kp >= start_pos`):
        let n_rep = h_q / h_kv;
        let inv_sqrt_hd = 1.0 / (hd as f64).sqrt();
        let mut max_err_single = 0.0f32;
        let mut max_err_split = 0.0f32;
        let mut max_err_sq = 0.0f32;
        for qi in 0..num_q {
            let pos = start_pos + qi;
            let tau = if !is_swa && use_rel {
                1.0 + 0.15 * (((pos + 1) as f64 / 16.0).max(1.0)).ln()
            } else {
                1.0
            };
            let k_end = pos + 1;
            let k_start = if is_swa { k_end.saturating_sub(win) } else { 0 };
            for h in 0..h_q {
                let kvh = h / n_rep;
                let mut qh = l2_clip_f64_vec(
                    &q[qi * q_dim + h * hd..qi * q_dim + (h + 1) * hd],
                    Some(&q_scale[h * hd..(h + 1) * hd]),
                    Some(22.627417),
                );
                for v in &mut qh {
                    *v *= tau;
                }
                let mut rh = if use_rel {
                    let mut v = l2_clip_f64_vec(
                        &r_queries[qi * r_dim + h * d_rel..qi * r_dim + (h + 1) * d_rel],
                        Some(&r_scale[h * d_rel..(h + 1) * d_rel]),
                        Some(8.0),
                    );
                    for x in &mut v {
                        *x *= tau;
                    }
                    v
                } else {
                    Vec::new()
                };
                let _ = &mut rh;

                let mut max_s = if use_sinks {
                    f64::from(sinks[qi * h_q + h])
                } else {
                    f64::NEG_INFINITY
                };
                let mut scores = Vec::with_capacity(k_end - k_start);
                for kp in k_start..k_end {
                    let ks = &k_prepped[kp * kv_dim + kvh * hd..kp * kv_dim + (kvh + 1) * hd];
                    let dot: f64 = qh
                        .iter()
                        .zip(ks.iter())
                        .map(|(&a, &b)| {
                            let kv = if kp < start_pos { bf16_round(b) } else { b };
                            a * f64::from(kv)
                        })
                        .sum();
                    let dist = pos - kp;
                    let rb: f64 = if use_rel && dist < rel_ext {
                        (0..d_rel)
                            .map(|rc| rh[rc] * f64::from(rel_proj[rc * rel_ext + dist]))
                            .sum()
                    } else {
                        0.0
                    };
                    let sc = dot * inv_sqrt_hd + rb;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }

                let mut denom = if use_sinks {
                    (f64::from(sinks[qi * h_q + h]) - max_s).exp()
                } else {
                    0.0
                };
                let mut acc_v = vec![0.0f64; hd];
                for (idx, kp) in (k_start..k_end).enumerate() {
                    let w = (scores[idx] - max_s).exp();
                    denom += w;
                    let vs = &v_prepped[kp * kv_dim + kvh * hd..kp * kv_dim + (kvh + 1) * hd];
                    for j in 0..hd {
                        let vv = if kp < start_pos {
                            bf16_round(vs[j])
                        } else {
                            vs[j]
                        };
                        acc_v[j] += w * f64::from(vv);
                    }
                }
                for j in 0..hd {
                    let mut want = acc_v[j] / denom;
                    if use_gate {
                        let g = f64::from(gate[qi * q_dim + h * hd + j]);
                        want *= 1.0 / (1.0 + (-g).exp());
                    }
                    let want = want as f32;
                    let off = qi * q_dim + h * hd + j;
                    max_err_single = max_err_single.max((got_single[off] - want).abs());
                    max_err_split = max_err_split.max((got_split[off] - want).abs());
                    max_err_sq = max_err_sq.max((got_sq_split[off] - want).abs());
                }
            }
        }
        eprintln!(
            "[PARITY] bf16_kv case {ci} (swa={is_swa} start={start_pos} M={num_q} Q={h_q} KV={h_kv} HD={hd}): single={max_err_single:.3e} split={max_err_split:.3e} sq_split={max_err_sq:.3e}"
        );
        // Reference: FP64 oracle over exact BF16-rounded history + FP32 batch; tolerance <= 5e-5.
        assert!(
            max_err_single <= 5e-5,
            "case {ci} single max_abs={max_err_single}"
        );
        assert!(
            max_err_split <= 5e-5,
            "case {ci} split max_abs={max_err_split}"
        );
        assert!(
            max_err_sq <= 5e-5,
            "case {ci} sq_split max_abs={max_err_sq}"
        );

        // Negative control on case 0: undersized BF16 ring buffer must be rejected.
        if ci == 0 {
            let tiny_buf = device.buffer(16).unwrap();
            let enc = device.encode().unwrap();
            let bad = RelPosAttentionLaunch {
                k_hist: &tiny_buf,
                ..base_cfg
            };
            assert!(encode_relpos_attention_bf16_kv(&enc, bad).is_err());
            assert!(encode_swa_ring_update_bf16(
                &enc,
                &k_batch_buf,
                &v_batch_buf,
                &tiny_buf,
                &v_hist_buf,
                num_q,
                kv_dim,
                win,
                start_pos
            )
            .is_err());
            enc.finish().unwrap();
        }
    }
}

/// Full-shape Inkling-2-Mini (40 local SWA-1024 + 8 global = 48 virtual visits,
/// Q=24 KV=8 HD=128 d_rel=16 rel_extent=1024) attention benchmark at T=620 and T=2048
/// for M=1 decode and M=8 verify.
#[cfg(feature = "device-tests")]
#[test]
#[ignore = "full-shape 48-visit attention microbenchmark; run with --release --ignored --nocapture"]
fn bench_relpos_bf16_kv_attention_m5_max() {
    use metal::nn::loop_ops::{
        encode_relpos_attention_bf16_kv, encode_relpos_attention_bf16_kv_split,
        encode_relpos_attention_bf16_kv_split_configured, RelPosAttnSplitScratch, RelPosBiasLaunch,
    };

    let device = open_test_device();
    let h_q = 24usize;
    let h_kv = 8usize;
    let hd = 128usize;
    let q_dim = h_q * hd;
    let kv_dim = h_kv * hd;
    let d_rel = 16usize;
    let rel_ext = 1024usize;
    let win = 1024usize;
    let local_layers = 40usize;
    let global_layers = 8usize;

    let max_m = 8usize;
    let max_t = 2048usize;

    let q_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(max_m * q_dim, 0xA1, 0.8)))
        .unwrap();
    let kb_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(max_m * kv_dim, 0xA2, 0.8)))
        .unwrap();
    let vb_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(max_m * kv_dim, 0xA3, 0.8)))
        .unwrap();
    let qsc_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(q_dim, 0xA4, 1.0)))
        .unwrap();
    let rq_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(max_m * h_q * d_rel, 0xA5, 0.5)))
        .unwrap();
    let rsc_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(h_q * d_rel, 0xA6, 1.0)))
        .unwrap();
    let rp_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(d_rel * rel_ext, 0xA7, 0.25)))
        .unwrap();
    let sk_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(max_m * h_q, 0xA8, 1.0)))
        .unwrap();
    let gt_buf = device
        .buffer_from_bytes(&f32_bytes(&prng_f32(max_m * q_dim, 0xA9, 1.0)))
        .unwrap();
    let out_buf = device.buffer(max_m * q_dim * 4).unwrap();

    // Allocate DISTINCT KV caches across layers so DRAM traffic is realistic (not L2-pinned to 1 layer!).
    let mut local_k_f32 = Vec::with_capacity(local_layers);
    let mut local_v_f32 = Vec::with_capacity(local_layers);
    let mut local_k_bf16 = Vec::with_capacity(local_layers);
    let mut local_v_bf16 = Vec::with_capacity(local_layers);
    for l in 0..local_layers {
        let vals = prng_f32(win * kv_dim, 0x1000 + l as u64, 0.6);
        let bf16: Vec<u8> = vals
            .iter()
            .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
            .collect();
        local_k_f32.push(device.buffer_from_bytes(&f32_bytes(&vals)).unwrap());
        local_v_f32.push(device.buffer_from_bytes(&f32_bytes(&vals)).unwrap());
        local_k_bf16.push(device.buffer_from_bytes(&bf16).unwrap());
        local_v_bf16.push(device.buffer_from_bytes(&bf16).unwrap());
    }
    let mut global_k_f32 = Vec::with_capacity(global_layers);
    let mut global_v_f32 = Vec::with_capacity(global_layers);
    let mut global_k_bf16 = Vec::with_capacity(global_layers);
    let mut global_v_bf16 = Vec::with_capacity(global_layers);
    for l in 0..global_layers {
        let vals = prng_f32(max_t * kv_dim, 0x2000 + l as u64, 0.6);
        let bf16: Vec<u8> = vals
            .iter()
            .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
            .collect();
        global_k_f32.push(device.buffer_from_bytes(&f32_bytes(&vals)).unwrap());
        global_v_f32.push(device.buffer_from_bytes(&f32_bytes(&vals)).unwrap());
        global_k_bf16.push(device.buffer_from_bytes(&bf16).unwrap());
        global_v_bf16.push(device.buffer_from_bytes(&bf16).unwrap());
    }

    let max_slots = 128usize;
    let pv_buf = device.buffer(max_slots * h_q * 128 * 4).unwrap();
    let ml_buf = device.buffer(max_slots * h_q * 2 * 4).unwrap();
    let scratch = RelPosAttnSplitScratch {
        partial_v: &pv_buf,
        partial_ml: &ml_buf,
        max_slots_per_head: max_slots,
    };

    for &t_ctx in &[620usize, 2048usize] {
        for &m in &[1usize, 8usize] {
            let run_pass = |mode: &str, splits_opt: Option<usize>| -> f64 {
                let mut times = Vec::new();
                for iter in 0..11 {
                    let enc = device.encode_plain().unwrap();
                    for l in 0..local_layers {
                        let (kh, vh) = if mode == "f32" {
                            (&local_k_f32[l], &local_v_f32[l])
                        } else {
                            (&local_k_bf16[l], &local_v_bf16[l])
                        };
                        let cfg = RelPosAttentionLaunch {
                            num_queries: m,
                            num_q_heads: h_q,
                            num_kv_heads: h_kv,
                            head_dim: hd,
                            start_pos: t_ctx,
                            window_size: Some(win),
                            q: &q_buf,
                            k_hist: kh,
                            v_hist: vh,
                            k_batch: &kb_buf,
                            v_batch: &vb_buf,
                            qk_clip: Some((22.627417, Some(&qsc_buf), false)),
                            value_rms_norm_eps: None,
                            rel_pos: Some(RelPosBiasLaunch {
                                r_queries: &rq_buf,
                                rel_proj: &rp_buf,
                                rel_dim: d_rel,
                                rel_extent: rel_ext,
                                clip_threshold: Some(8.0),
                                clip_scale: Some(&rsc_buf),
                            }),
                            sinks: Some(&sk_buf),
                            attn_gate: Some(&gt_buf),
                            log_scale: None,
                            out: &out_buf,
                        };
                        match mode {
                            "f32" => encode_relpos_attention(&enc, cfg).unwrap(),
                            "bf16_single" => encode_relpos_attention_bf16_kv(&enc, cfg).unwrap(),
                            "bf16_auto" => {
                                encode_relpos_attention_bf16_kv_split(&enc, cfg, scratch).unwrap()
                            }
                            _ => encode_relpos_attention_bf16_kv_split_configured(
                                &enc, cfg, scratch, splits_opt,
                            )
                            .unwrap(),
                        }
                    }
                    for l in 0..global_layers {
                        let (kh, vh) = if mode == "f32" {
                            (&global_k_f32[l], &global_v_f32[l])
                        } else {
                            (&global_k_bf16[l], &global_v_bf16[l])
                        };
                        let cfg = RelPosAttentionLaunch {
                            num_queries: m,
                            num_q_heads: h_q,
                            num_kv_heads: h_kv,
                            head_dim: hd,
                            start_pos: t_ctx,
                            window_size: None,
                            q: &q_buf,
                            k_hist: kh,
                            v_hist: vh,
                            k_batch: &kb_buf,
                            v_batch: &vb_buf,
                            qk_clip: Some((22.627417, Some(&qsc_buf), false)),
                            value_rms_norm_eps: None,
                            rel_pos: Some(RelPosBiasLaunch {
                                r_queries: &rq_buf,
                                rel_proj: &rp_buf,
                                rel_dim: d_rel,
                                rel_extent: rel_ext,
                                clip_threshold: Some(8.0),
                                clip_scale: Some(&rsc_buf),
                            }),
                            sinks: Some(&sk_buf),
                            attn_gate: Some(&gt_buf),
                            log_scale: Some((8192, 0.1)),
                            out: &out_buf,
                        };
                        match mode {
                            "f32" => encode_relpos_attention(&enc, cfg).unwrap(),
                            "bf16_single" => encode_relpos_attention_bf16_kv(&enc, cfg).unwrap(),
                            "bf16_auto" => {
                                encode_relpos_attention_bf16_kv_split(&enc, cfg, scratch).unwrap()
                            }
                            _ => encode_relpos_attention_bf16_kv_split_configured(
                                &enc, cfg, scratch, splits_opt,
                            )
                            .unwrap(),
                        }
                    }
                    let timing = enc.finish_timed().unwrap();
                    let ms = (timing.gpu_end_seconds - timing.gpu_start_seconds) * 1000.0;
                    if iter >= 4 {
                        times.push(ms);
                    }
                }
                times.sort_by(f64::total_cmp);
                times[times.len() / 2]
            };

            let f32_ms = run_pass("f32", None);
            let bf16_single_ms = run_pass("bf16_single", None);
            let bf16_auto_ms = run_pass("bf16_auto", None);
            println!(
                "[MEASURED] 48L (40 local SWA-1024 + 8 global, Q=24 KV=8 HD=128) T={t_ctx} M={m}: f32={f32_ms:.3} ms | bf16_single={bf16_single_ms:.3} ms ({:.2}x) | bf16_split_auto={bf16_auto_ms:.3} ms ({:.2}x)",
                f32_ms / bf16_single_ms,
                f32_ms / bf16_auto_ms,
            );
            for &sp in &[8usize, 12, 16, 24, 32, 48] {
                if m * sp <= max_slots {
                    let sq_ms = run_pass("sweep", Some(sp));
                    println!(
                        "    splits={sp:2}: gqa_split={sq_ms:.3} ms ({:.2}x)",
                        f32_ms / sq_ms
                    );
                }
            }
        }
    }
}
