//! Numerical parity, edge-case, negative-control, and microbenchmark suite
//! for FP32 WY-chunked parallel Gated DeltaNet (`gdn_wy_prep_*` + `gdn_wy_scan_*`).

use std::time::Instant;

use metal::nn::{
    encode_gdn_step, encode_gdn_wy_prefill, encode_gdn_wy_prefill_chunk, gdn_wy_workspace_bytes,
    Device, GdnStepShape, GdnWyChunk, GpuError, GDN_STEP_KERNEL, GDN_WY_PREP_C32_KERNEL,
    GDN_WY_PREP_C64_KERNEL, GDN_WY_SCAN_C32_GENERIC_KERNEL, GDN_WY_SCAN_C32_KERNEL,
    GDN_WY_SCAN_C64_GENERIC_KERNEL, GDN_WY_SCAN_C64_KERNEL,
};

const KERNELS: &[&str] = &[
    "normalize_qk",
    GDN_STEP_KERNEL,
    GDN_WY_PREP_C32_KERNEL,
    GDN_WY_SCAN_C32_KERNEL,
    GDN_WY_SCAN_C32_GENERIC_KERNEL,
    GDN_WY_PREP_C64_KERNEL,
    GDN_WY_SCAN_C64_KERNEL,
    GDN_WY_SCAN_C64_GENERIC_KERNEL,
];

/// Contract tolerance between FP32 WY-chunked GDN and sequential FP32 `gdn_step`.
const MAX_ABS_TOL: f32 = 1.0e-4;

fn prng_f32(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn bytes_of_f32(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    let mut worst = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value encountered (ref={x}, got={y})"
        );
        worst = worst.max((x - y).abs());
    }
    worst
}

#[allow(clippy::too_many_arguments)]
fn run_parity_case(
    device: &Device,
    tokens: usize,
    k_heads: usize,
    v_heads: usize,
    k_dim: usize,
    v_dim: usize,
    nonzero_init_state: bool,
    include_zero_decay: bool,
    seed: u64,
) -> Result<(), GpuError> {
    let key_total = k_heads * k_dim;
    let val_total = v_heads * v_dim;
    let conv_dim = 2 * key_total + val_total;

    let raw_conv = prng_f32(tokens * conv_dim, seed, 1.2);
    let conv_buf = device.buffer_from_bytes(&bytes_of_f32(&raw_conv))?;

    // Normalize Q and K in-place just as `Model::delta_layer` does before `gdn_step`.
    {
        let enc = device.encode()?;
        enc.bind(0, &conv_buf);
        enc.bind_at(1, &conv_buf, key_total * 4);
        enc.set_u32x4(
            2,
            [tokens as u32, k_heads as u32, k_dim as u32, conv_dim as u32],
        );
        enc.set_f32x2(3, [(k_dim as f32).powf(-0.5), 1e-6]);
        enc.dispatch("normalize_qk", tokens, k_heads, 1)?;
        enc.finish()?;
    }

    let mut g_vals: Vec<f32> = prng_f32(tokens * v_heads, seed + 17, 1.0)
        .into_iter()
        .map(|x| (-x.abs() * 0.35 - 0.01).exp())
        .collect();
    if include_zero_decay && tokens >= 10 {
        // Inject exact zero decay (`exp(-inf)` / hard state reset) and extreme small decay
        // to verify log-space `g_cum[i] - g_cum[j]` never produces `-inf - (-inf) = NaN`.
        g_vals[7 * v_heads] = 0.0;
        if v_heads > 1 {
            g_vals[9 * v_heads + 1] = 1.0e-38;
        }
    }
    let beta_vals: Vec<f32> = prng_f32(tokens * v_heads, seed + 31, 2.0)
        .into_iter()
        .map(|x| 1.0 / (1.0 + (-x).exp()))
        .collect();

    let init_state = if nonzero_init_state {
        prng_f32(v_heads * v_dim * k_dim, seed + 53, 0.25)
    } else {
        vec![0.0f32; v_heads * v_dim * k_dim]
    };

    let g_buf = device.buffer_from_bytes(&bytes_of_f32(&g_vals))?;
    let beta_buf = device.buffer_from_bytes(&bytes_of_f32(&beta_vals))?;

    let shape = GdnStepShape::new(tokens, v_heads, v_dim, k_dim, k_heads, key_total)?;

    // Reference: sequential FP32 `gdn_step`.
    let ref_state_buf = device.buffer_from_bytes(&bytes_of_f32(&init_state))?;
    let ref_out_buf = device.buffer(tokens * val_total * 4)?;
    {
        let enc = device.encode()?;
        encode_gdn_step(
            &enc,
            shape,
            &conv_buf,
            &g_buf,
            &beta_buf,
            &ref_state_buf,
            &ref_out_buf,
        )?;
        enc.finish()?;
    }
    let ref_out = ref_out_buf.read_f32()?;
    let ref_state = ref_state_buf.read_f32()?;

    let guard = f32::from_bits(0x4d12_3456);
    let ws_bytes = gdn_wy_workspace_bytes(tokens, v_heads, v_dim, k_dim, k_heads, key_total)?;
    let ws_buf = device.buffer(ws_bytes)?;

    for chunk in [GdnWyChunk::C32, GdnWyChunk::C64] {
        let wy_state_buf = device.buffer_from_bytes(&bytes_of_f32(&init_state))?;
        let guarded_out = vec![guard; (tokens + 4) * val_total];
        let wy_out_buf = device.buffer_from_bytes(&bytes_of_f32(&guarded_out))?;

        let enc = device.encode()?;
        encode_gdn_wy_prefill_chunk(
            &enc,
            shape,
            chunk,
            &conv_buf,
            &g_buf,
            &beta_buf,
            &wy_state_buf,
            &wy_out_buf,
            &ws_buf,
        )?;
        enc.finish()?;

        let full_out = wy_out_buf.read_f32()?;
        let wy_out = &full_out[..tokens * val_total];
        let tail_guard = &full_out[tokens * val_total..];
        assert!(
            tail_guard.iter().all(|&v| v.to_bits() == guard.to_bits()),
            "WY {chunk:?} overwrote guard rows at T={tokens} kh={k_heads} vh={v_heads} d={k_dim}x{v_dim}"
        );
        let wy_state = wy_state_buf.read_f32()?;

        let out_err = max_abs_diff(&ref_out, wy_out);
        let state_err = max_abs_diff(&ref_state, &wy_state);
        assert!(
            out_err <= MAX_ABS_TOL,
            "WY {chunk:?} output max_abs={out_err:.3e} > {MAX_ABS_TOL:.3e} \
             (T={tokens}, kh={k_heads}, vh={v_heads}, d={k_dim}x{v_dim}, init={nonzero_init_state})"
        );
        assert!(
            state_err <= MAX_ABS_TOL,
            "WY {chunk:?} state max_abs={state_err:.3e} > {MAX_ABS_TOL:.3e} \
             (T={tokens}, kh={k_heads}, vh={v_heads}, d={k_dim}x{v_dim}, init={nonzero_init_state})"
        );
    }

    // Also exercise default chunk router `encode_gdn_wy_prefill`.
    let def_state_buf = device.buffer_from_bytes(&bytes_of_f32(&init_state))?;
    let def_out_buf = device.buffer(tokens * val_total * 4)?;
    {
        let enc = device.encode()?;
        encode_gdn_wy_prefill(
            &enc,
            shape,
            &conv_buf,
            &g_buf,
            &beta_buf,
            &def_state_buf,
            &def_out_buf,
            &ws_buf,
        )?;
        enc.finish()?;
    }
    assert!(max_abs_diff(&ref_out, &def_out_buf.read_f32()?) <= MAX_ABS_TOL);
    assert!(max_abs_diff(&ref_state, &def_state_buf.read_f32()?) <= MAX_ABS_TOL);

    Ok(())
}

#[test]
fn wy_gdn_matches_sequential_gdn_step_across_aligned_unaligned_gqa_and_state(
) -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;

    // 1. Real Qwen3.8-27B GQA head geometry (`k_heads = 16, v_heads = 48, d = 128`)
    //    across aligned chunks (`32, 64, 128`) and unaligned tails (`33, 95, 130`),
    //    with both zero and non-zero initial state `S_0` + zero-decay edge cases.
    for &(tokens, nonzero_s0, zero_decay) in &[
        (32usize, false, false),
        (33, true, true),
        (64, false, false),
        (64, true, false),
        (95, true, true),
        (128, true, false),
        (130, true, false),
    ] {
        run_parity_case(
            &device,
            tokens,
            16,
            48,
            128,
            128,
            nonzero_s0,
            zero_decay,
            1000 + tokens as u64 + u64::from(nonzero_s0) * 7,
        )?;
    }

    // 2. Fixture / compact head geometry (`k_heads = 2, v_heads = 4, d = 16`)
    for &tokens in &[33usize, 64, 95, 130] {
        run_parity_case(
            &device,
            tokens,
            2,
            4,
            16,
            16,
            true,
            true,
            2000 + tokens as u64,
        )?;
    }

    Ok(())
}

#[test]
fn wy_gdn_negative_control_rejects_perturbed_output_and_invalid_buffers() -> Result<(), GpuError> {
    let ref_vec = vec![0.25f32, -0.75, 1.5, -2.0];
    let mut perturbed = ref_vec.clone();
    perturbed[2] += MAX_ABS_TOL * 10.0;
    let err = max_abs_diff(&ref_vec, &perturbed);
    assert!(
        err > MAX_ABS_TOL,
        "negative control must exceed MAX_ABS_TOL ({err} <= {MAX_ABS_TOL})"
    );

    let device = Device::open(KERNELS)?;
    let bad_shape = GdnStepShape::new(64, 4, 16, 24, 2, 48)?;
    let dummy = device.buffer(65536)?;
    let enc = device.encode()?;
    assert!(
        encode_gdn_wy_prefill(&enc, bad_shape, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy)
            .is_err(),
        "state_width=24 (not divisible by 16) must be rejected"
    );

    let ok_shape = GdnStepShape::new(64, 4, 16, 16, 2, 32)?;
    let tiny_ws = device.buffer(64)?;
    assert!(
        encode_gdn_wy_prefill(&enc, ok_shape, &dummy, &dummy, &dummy, &dummy, &dummy, &tiny_ws)
            .is_err(),
        "undersized workspace buffer must be rejected"
    );
    enc.finish()?;

    Ok(())
}

#[test]
fn wy_gdn_benchmark_c32_vs_c64_vs_sequential() -> Result<(), GpuError> {
    let device = Device::open(KERNELS)?;
    let (k_heads, v_heads, k_dim, v_dim) = (16usize, 48usize, 128usize, 128usize);
    let key_total = k_heads * k_dim;
    let val_total = v_heads * v_dim;
    let conv_dim = 2 * key_total + val_total;

    let max_t = 1024usize;
    let conv_vals = prng_f32(max_t * conv_dim, 9001, 0.5);
    let g_vals: Vec<f32> = prng_f32(max_t * v_heads, 9002, 1.0)
        .into_iter()
        .map(|x| (-x.abs() * 0.2 - 0.01).exp())
        .collect();
    let beta_vals: Vec<f32> = prng_f32(max_t * v_heads, 9003, 1.5)
        .into_iter()
        .map(|x| 1.0 / (1.0 + (-x).exp()))
        .collect();
    let init_state = prng_f32(v_heads * v_dim * k_dim, 9004, 0.1);

    let conv_buf = device.buffer_from_bytes(&bytes_of_f32(&conv_vals))?;
    let g_buf = device.buffer_from_bytes(&bytes_of_f32(&g_vals))?;
    let beta_buf = device.buffer_from_bytes(&bytes_of_f32(&beta_vals))?;
    let state_buf = device.buffer_from_bytes(&bytes_of_f32(&init_state))?;
    let out_buf = device.buffer(max_t * val_total * 4)?;
    let ws_buf = device.buffer(gdn_wy_workspace_bytes(
        max_t, v_heads, v_dim, k_dim, k_heads, key_total,
    )?)?;

    // DVFS + PSO warmup for both C32 and C64
    let warm_shape = GdnStepShape::new(512, v_heads, v_dim, k_dim, k_heads, key_total)?;
    {
        let enc = device.encode()?;
        for _ in 0..6 {
            encode_gdn_wy_prefill_chunk(
                &enc,
                warm_shape,
                GdnWyChunk::C32,
                &conv_buf,
                &g_buf,
                &beta_buf,
                &state_buf,
                &out_buf,
                &ws_buf,
            )?;
            encode_gdn_wy_prefill_chunk(
                &enc,
                warm_shape,
                GdnWyChunk::C64,
                &conv_buf,
                &g_buf,
                &beta_buf,
                &state_buf,
                &out_buf,
                &ws_buf,
            )?;
        }
        enc.finish()?;
    }

    eprintln!("\nGDN 48-layer projected prefill time ({}):", device.name());
    for &tokens in &[32usize, 64, 128, 512, 932, 1024] {
        let shape = GdnStepShape::new(tokens, v_heads, v_dim, k_dim, k_heads, key_total)?;
        let iters = 12usize;

        let t_seq = Instant::now();
        {
            let enc = device.encode()?;
            for _ in 0..iters {
                encode_gdn_step(
                    &enc, shape, &conv_buf, &g_buf, &beta_buf, &state_buf, &out_buf,
                )?;
            }
            enc.finish()?;
        }
        let seq_48_ms = (t_seq.elapsed().as_secs_f64() * 1000.0 / iters as f64) * 48.0;

        let t_c32 = Instant::now();
        {
            let enc = device.encode()?;
            for _ in 0..iters {
                encode_gdn_wy_prefill_chunk(
                    &enc,
                    shape,
                    GdnWyChunk::C32,
                    &conv_buf,
                    &g_buf,
                    &beta_buf,
                    &state_buf,
                    &out_buf,
                    &ws_buf,
                )?;
            }
            enc.finish()?;
        }
        let c32_48_ms = (t_c32.elapsed().as_secs_f64() * 1000.0 / iters as f64) * 48.0;

        let t_c64 = Instant::now();
        {
            let enc = device.encode()?;
            for _ in 0..iters {
                encode_gdn_wy_prefill_chunk(
                    &enc,
                    shape,
                    GdnWyChunk::C64,
                    &conv_buf,
                    &g_buf,
                    &beta_buf,
                    &state_buf,
                    &out_buf,
                    &ws_buf,
                )?;
            }
            enc.finish()?;
        }
        let c64_48_ms = (t_c64.elapsed().as_secs_f64() * 1000.0 / iters as f64) * 48.0;

        eprintln!(
            "  T={tokens:4}: seq={seq_48_ms:6.2} ms | WY-C32={c32_48_ms:6.2} ms ({:.2}x) | WY-C64={c64_48_ms:6.2} ms ({:.2}x)",
            seq_48_ms / c32_48_ms,
            seq_48_ms / c64_48_ms,
        );
    }

    // Split timing of prep vs scan at T=1024:
    for (label, prep_k, scan_k, c) in [
        (
            "C32",
            GDN_WY_PREP_C32_KERNEL,
            GDN_WY_SCAN_C32_KERNEL,
            32usize,
        ),
        (
            "C64",
            GDN_WY_PREP_C64_KERNEL,
            GDN_WY_SCAN_C64_KERNEL,
            64usize,
        ),
    ] {
        let tokens = 1024usize;
        let num_chunks = tokens / c;
        let cfg = [tokens as u32, v_heads as u32, k_dim as u32, v_dim as u32];
        let cfg2 = [
            k_heads as u32,
            num_chunks as u32,
            conv_dim as u32,
            key_total as u32,
        ];
        let w_bytes = (tokens * v_heads * k_dim * 4 + 255) & !255;
        let k_off = w_bytes;
        let q_off = k_off + w_bytes;
        let u_off = q_off + w_bytes;
        let m_off = u_off + ((tokens * v_heads * v_dim * 4 + 255) & !255);
        let d_off = m_off + ((num_chunks * v_heads * c * c * 4 + 255) & !255);
        let kk_off = d_off + ((num_chunks * v_heads * 4 + 255) & !255);
        let iters = 12usize;

        let tp = Instant::now();
        {
            let enc = device.encode()?;
            for _ in 0..iters {
                enc.bind(0, &conv_buf);
                enc.bind(1, &g_buf);
                enc.bind(2, &beta_buf);
                enc.bind_at(3, &ws_buf, 0);
                enc.bind_at(4, &ws_buf, k_off);
                enc.bind_at(5, &ws_buf, q_off);
                enc.bind_at(6, &ws_buf, u_off);
                enc.bind_at(7, &ws_buf, m_off);
                enc.bind_at(8, &ws_buf, d_off);
                enc.bind_at(9, &ws_buf, kk_off);
                enc.set_u32x4(10, cfg);
                enc.set_u32x4(11, cfg2);
                enc.dispatch_threadgroups(prep_k, k_heads, num_chunks, 128)?;
            }
            enc.finish()?;
        }
        let prep_ms = (tp.elapsed().as_secs_f64() * 1000.0 / iters as f64) * 48.0;

        let ts = Instant::now();
        {
            let enc = device.encode()?;
            for _ in 0..iters {
                enc.bind_at(0, &ws_buf, 0);
                enc.bind_at(1, &ws_buf, k_off);
                enc.bind_at(2, &ws_buf, q_off);
                enc.bind_at(3, &ws_buf, u_off);
                enc.bind_at(4, &ws_buf, m_off);
                enc.bind_at(5, &ws_buf, d_off);
                enc.bind(6, &state_buf);
                enc.bind(7, &out_buf);
                enc.set_u32x4(8, cfg);
                enc.set_u32x4(9, cfg2);
                enc.dispatch_threadgroups(scan_k, v_heads, v_dim.div_ceil(32), 128)?;
            }
            enc.finish()?;
        }
        let scan_ms = (ts.elapsed().as_secs_f64() * 1000.0 / iters as f64) * 48.0;
        eprintln!("  [split T=1024 {label}] prep={prep_ms:6.2} ms | scan={scan_ms:6.2} ms");
    }

    Ok(())
}
