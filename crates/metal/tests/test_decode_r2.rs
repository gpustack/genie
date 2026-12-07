//! Numerical parity, routing/override gates, validation rejection, and GPU
//! microbenchmark comparison for Apple8 `M = 2..=3` register-tiled Q4 decode
//! (`q4_decode_r2` / `q4_decode_r3`).

use std::time::Instant;

use metal::attribution::KernelFamily;
use metal::identity::GpuFamily::{Apple10, Apple7, Apple8, Apple9, Metal3, Metal4};
use metal::nn::{
    encode_q4_decode_r2, encode_q4_matmul_row_group, encode_q4_matmul_scalar,
    encode_q4_matmul_skinny, q4_decode_r2_plan, Buffer, Device, GpuError,
    Q4_DECODE_R2_17408_KERNEL, Q4_DECODE_R2_5120_KERNEL, Q4_DECODE_R2_6144_KERNEL,
    Q4_DECODE_R2_KERNEL, Q4_DECODE_R2_KERNELS, Q4_DECODE_R2_LANES, Q4_DECODE_R2_N1_KERNEL,
    Q4_DECODE_R2_N1_ROWS_PER_GROUP, Q4_DECODE_R2_ROWS_PER_GROUP, Q4_DECODE_R3_17408_KERNEL,
    Q4_DECODE_R3_5120_KERNEL, Q4_DECODE_R3_6144_KERNEL, Q4_DECODE_R3_KERNEL,
    Q4_DECODE_R3_N1_KERNEL, Q4_ROW_GROUP_KERNEL, Q4_ROW_KERNEL, Q4_TENSOR_KERNEL,
};
use metal::routing::{DeviceFacts, KernelOverrides, RoutingPlan};

/// Maximum absolute error ceiling against FP32 `q4_matmul` reference.
const MAX_ABS_TOLERANCE: f32 = 1.0e-4;

fn guard() -> f32 {
    f32::from_bits(0x4cf1_2345)
}

fn bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            unit - 0.5
        })
        .collect()
}

fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_of_u16(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_of_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct Weight {
    packed: Buffer,
    scales: Buffer,
    biases: Buffer,
}

impl Weight {
    fn build(device: &Device, out_features: usize, in_features: usize) -> Result<Self, GpuError> {
        let groups_per_row = in_features / 64;
        let words_per_row = in_features / 8;
        let pattern_rows = out_features.min(64);
        let mut pattern_words = Vec::with_capacity(pattern_rows * words_per_row);
        for row in 0..pattern_rows {
            for group in 0..groups_per_row {
                for word in 0..8usize {
                    let mut packed_word = 0u32;
                    for nibble in 0..8usize {
                        let item = word * 8 + nibble;
                        let value = ((row * 7 + group * 13 + item * 3 + 5) % 16) as u32;
                        packed_word |= value << (nibble * 4);
                    }
                    pattern_words.push(packed_word);
                }
            }
        }
        let pattern_bytes = bytes_of_u32(&pattern_words);
        let row_bytes = words_per_row * 4;
        let mut packed_bytes = Vec::with_capacity(out_features * row_bytes);
        for row in 0..out_features {
            let src_row = row % pattern_rows;
            packed_bytes
                .extend_from_slice(&pattern_bytes[src_row * row_bytes..(src_row + 1) * row_bytes]);
        }

        let mut scales = Vec::with_capacity(out_features * groups_per_row);
        let mut biases = Vec::with_capacity(out_features * groups_per_row);
        for row in 0..out_features {
            let r_mod = (row % 251) as f32;
            let r_hi = ((row / 251) % 1021) as f32;
            for group in 0..groups_per_row {
                let g = (group % 97) as f32;
                scales.push(bf16(
                    0.004 + r_mod * 0.00003 + r_hi * 0.000005 + g * 0.00004,
                ));
                biases.push(bf16(
                    (r_mod - 125.0) * 0.0001 - r_hi * 0.000005 + g * 0.00002,
                ));
            }
        }
        Ok(Self {
            packed: device.buffer_from_bytes(&packed_bytes)?,
            scales: device.buffer_from_bytes(&bytes_of_u16(&scales))?,
            biases: device.buffer_from_bytes(&bytes_of_u16(&biases))?,
        })
    }
}

fn verify_against_fp32_reference(
    reference: &[f32],
    guarded: &[f32],
    guard_pad: usize,
    max_abs_limit: f32,
) -> Result<f32, String> {
    let expected_len = reference.len() + 2 * guard_pad;
    if guarded.len() != expected_len {
        return Err(format!(
            "guarded length mismatch: expected {expected_len}, got {}",
            guarded.len()
        ));
    }
    let guard_bits = guard().to_bits();
    for (idx, &val) in guarded[..guard_pad].iter().enumerate() {
        if val.to_bits() != guard_bits {
            return Err(format!(
                "leading guard clobbered at {idx}: {:#010x}",
                val.to_bits()
            ));
        }
    }
    let candidate = &guarded[guard_pad..guard_pad + reference.len()];
    for (idx, &val) in guarded[guard_pad + reference.len()..].iter().enumerate() {
        if val.to_bits() != guard_bits {
            return Err(format!(
                "trailing guard clobbered at {idx}: {:#010x}",
                val.to_bits()
            ));
        }
    }

    let mut worst_abs = 0.0f32;
    let mut worst_idx = 0usize;
    for (idx, (&exp, &got)) in reference.iter().zip(candidate.iter()).enumerate() {
        if !exp.is_finite() || !got.is_finite() {
            return Err(format!("non-finite output at {idx}: exp={exp}, got={got}"));
        }
        let abs_err = (got - exp).abs();
        if abs_err > worst_abs {
            worst_abs = abs_err;
            worst_idx = idx;
        }
    }
    if worst_abs > max_abs_limit {
        return Err(format!(
            "max_abs_err={worst_abs:e} > {max_abs_limit:e} at idx={worst_idx} \
             (expected={}, got={})",
            reference[worst_idx], candidate[worst_idx]
        ));
    }
    Ok(worst_abs)
}

#[test]
fn parity_gate_rejects_excess_error_non_finite_and_guard_clobber() {
    let reference = [1.5f32, -2.25, 0.75, 4.0];
    let pad = 4usize;
    let mut guarded = vec![guard(); reference.len() + 2 * pad];
    guarded[pad..pad + reference.len()].copy_from_slice(&reference);
    assert_eq!(
        verify_against_fp32_reference(&reference, &guarded, pad, MAX_ABS_TOLERANCE),
        Ok(0.0)
    );

    let mut excess = guarded.clone();
    excess[pad + 1] = -2.25 + 2.0e-4;
    assert!(verify_against_fp32_reference(&reference, &excess, pad, MAX_ABS_TOLERANCE).is_err());

    let mut non_finite = guarded.clone();
    non_finite[pad] = f32::NAN;
    assert!(
        verify_against_fp32_reference(&reference, &non_finite, pad, MAX_ABS_TOLERANCE).is_err()
    );

    let mut bad_lead = guarded.clone();
    bad_lead[0] = 0.0;
    assert!(verify_against_fp32_reference(&reference, &bad_lead, pad, MAX_ABS_TOLERANCE).is_err());

    let mut bad_tail = guarded.clone();
    bad_tail[pad + reference.len()] = 0.0;
    assert!(verify_against_fp32_reference(&reference, &bad_tail, pad, MAX_ABS_TOLERANCE).is_err());
}

#[test]
fn routing_attribution_and_plan_gate_decode_r2_strictly_to_apple8() -> Result<(), GpuError> {
    for &kernel in Q4_DECODE_R2_KERNELS {
        assert_eq!(
            KernelFamily::classify(kernel),
            KernelFamily::Matmul,
            "kernel {kernel} must attribute to Matmul"
        );
    }

    assert!(KernelOverrides::parse("decode_r2").disable_decode_r2);
    assert!(KernelOverrides::parse("  DECODE_R2 ").disable_decode_r2);
    assert!(KernelOverrides::parse("decode_m2").disable_decode_r2);
    assert!(!KernelOverrides::default().disable_decode_r2);

    for arch in [
        None,
        Some(Apple7),
        Some(Apple8),
        Some(Apple9),
        Some(Apple10),
    ] {
        for metal in [None, Some(Metal3), Some(Metal4)] {
            let plan = RoutingPlan::resolve(DeviceFacts {
                architecture: arch,
                metal_version: metal,
            })
            .expect("routing resolves");
            let expected =
                matches!(arch, Some(Apple8 | Apple10)) && matches!(metal, Some(Metal3 | Metal4));
            assert_eq!(
                plan.supports_decode_r2(),
                expected,
                "arch={arch:?}, metal={metal:?}"
            );
        }
    }

    // Plan selection: narrow outputs (O <= 256), specialized K, and general K % 64 == 0.
    let p_r2_n1 = q4_decode_r2_plan(2, 48, 5120)?;
    assert_eq!(p_r2_n1.kernel, Q4_DECODE_R2_N1_KERNEL);
    assert_eq!(
        (p_r2_n1.rows_per_group, p_r2_n1.groups_x, p_r2_n1.threads),
        (Q4_DECODE_R2_N1_ROWS_PER_GROUP, 24, 64)
    );

    let p_r3_n1 = q4_decode_r2_plan(3, 256, 6144)?;
    assert_eq!(p_r3_n1.kernel, Q4_DECODE_R3_N1_KERNEL);
    assert_eq!(
        (p_r3_n1.rows_per_group, p_r3_n1.groups_x, p_r3_n1.threads),
        (Q4_DECODE_R2_N1_ROWS_PER_GROUP, 128, 64)
    );

    for (rows, k, expected_kernel) in [
        (2usize, 5120usize, Q4_DECODE_R2_5120_KERNEL),
        (2, 6144, Q4_DECODE_R2_6144_KERNEL),
        (2, 17408, Q4_DECODE_R2_17408_KERNEL),
        (2, 768, Q4_DECODE_R2_KERNEL),
        (3, 5120, Q4_DECODE_R3_5120_KERNEL),
        (3, 6144, Q4_DECODE_R3_6144_KERNEL),
        (3, 17408, Q4_DECODE_R3_17408_KERNEL),
        (3, 320, Q4_DECODE_R3_KERNEL),
    ] {
        let p = q4_decode_r2_plan(rows, 5120, k)?;
        assert_eq!(p.kernel, expected_kernel);
        assert_eq!(
            (p.rows_per_group, p.groups_x, p.threads),
            (Q4_DECODE_R2_ROWS_PER_GROUP, 640, Q4_DECODE_R2_LANES)
        );
    }

    // Real host device check: Apple8/Apple10 row-routed devices offer decode_r2.
    let device = Device::open(&[Q4_ROW_KERNEL, Q4_TENSOR_KERNEL])?;
    if matches!(device.architecture(), Some(Apple8 | Apple10)) && device.supports_row_matmul() {
        assert!(
            device.supports_decode_r2(),
            "supports_decode_r2() should be true on Apple8/Apple10 row-routed devices"
        );
    }
    Ok(())
}

#[test]
fn encode_q4_decode_r2_rejects_invalid_shapes_and_bindings() -> Result<(), GpuError> {
    let device = Device::open(&[Q4_ROW_KERNEL])?;
    let weight = Weight::build(&device, 64, 256)?;
    let x = device.buffer_from_bytes(&bytes_of_f32(&values(4 * 256, 19)))?;
    let out = device.buffer(4 * 64 * 4)?;

    for bad_rows in [0usize, 1, 4, 8, 16] {
        let enc = device.encode()?;
        let res = encode_q4_decode_r2(
            &enc,
            bad_rows,
            64,
            256,
            &x,
            &weight.packed,
            &weight.scales,
            &weight.biases,
            &out,
        );
        enc.finish()?;
        assert!(res.is_err(), "rows={bad_rows} must be rejected");
    }

    for (bad_out, bad_in) in [(0usize, 256usize), (64, 0), (64, 63), (64, 96)] {
        let enc = device.encode()?;
        let res = encode_q4_decode_r2(
            &enc,
            2,
            bad_out,
            bad_in,
            &x,
            &weight.packed,
            &weight.scales,
            &weight.biases,
            &out,
        );
        enc.finish()?;
        assert!(res.is_err(), "shape ({bad_out}, {bad_in}) must be rejected");
    }

    // Misaligned activation view (4B offset instead of 16B) must be rejected.
    let unaligned_x = device.buffer_view(&x, 4, 2 * 256 * 4)?;
    let enc = device.encode()?;
    assert!(encode_q4_decode_r2(
        &enc,
        2,
        64,
        256,
        &unaligned_x,
        &weight.packed,
        &weight.scales,
        &weight.biases,
        &out,
    )
    .is_err());
    enc.finish()?;

    // Misaligned packed weight view (4B offset instead of 16B) must be rejected.
    let big_packed = device.buffer(64 * 32 * 4 + 16)?;
    let unaligned_packed = device.buffer_view(&big_packed, 4, 64 * 32 * 4)?;
    let enc = device.encode()?;
    assert!(encode_q4_decode_r2(
        &enc,
        2,
        64,
        256,
        &x,
        &unaligned_packed,
        &weight.scales,
        &weight.biases,
        &out,
    )
    .is_err());
    enc.finish()?;

    // Short output buffer must be rejected.
    let short_out = device.buffer(2 * 64 * 4 - 4)?;
    let enc = device.encode()?;
    assert!(encode_q4_decode_r2(
        &enc,
        2,
        64,
        256,
        &x,
        &weight.packed,
        &weight.scales,
        &weight.biases,
        &short_out,
    )
    .is_err());
    enc.finish()?;

    Ok(())
}

#[test]
fn decode_r2_and_r3_match_fp32_reference_and_row_group_across_shapes() -> Result<(), GpuError> {
    let device = Device::open(&[Q4_ROW_KERNEL, Q4_ROW_GROUP_KERNEL, "q4_matmul"])?;
    let guard_pad = 32usize;

    // (out_features, in_features) covering every required Qwen3.8-27B projection,
    // unaligned output counts, untied lm_head, and general K multiple of 64.
    let shapes: &[(usize, usize)] = &[
        // Required 27B shapes:
        (17408, 5120), // 5120 -> 17408 (gate/up)
        (5120, 17408), // 17408 -> 5120 (down)
        (6144, 5120),  // 5120 -> 6144 (in_proj_z)
        (5120, 6144),  // 6144 -> 5120 (out_proj)
        (12288, 5120), // 5120 -> 12288 (in_proj_qkv / q_proj)
        (48, 5120),    // 5120 -> 48 (in_proj_a / in_proj_b, narrow n1 path)
        // Unaligned output sizes & boundaries:
        (1, 5120),
        (3, 5120),
        (47, 5120),
        (50, 5120),
        (257, 5120),
        (259, 5120),
        (1025, 5120),
        (248320, 5120), // untied lm_head (64-bit ulong indexing check)
        // General K multiple of 64 (non-1024 and non-256 multiples):
        (64, 64),
        (51, 192),
        (513, 256),
        (1025, 768),
        (515, 4096),
    ];

    let mut global_worst_abs = 0.0f32;
    for &(out_features, in_features) in shapes {
        let weight = Weight::build(&device, out_features, in_features)?;
        let x3 = values(
            3 * in_features,
            0x2026_1124u64 ^ ((out_features as u64) << 16) ^ (in_features as u64),
        );
        let x3_buf = device.buffer_from_bytes(&bytes_of_f32(&x3))?;

        for rows in [2usize, 3usize] {
            let x_view = x3_buf.f32_rows(0, rows, in_features)?;
            let ref_buf = device.buffer(rows * out_features * 4)?;
            let guarded_init = vec![guard(); rows * out_features + 2 * guard_pad];
            let guarded_buf = device.buffer_from_bytes(&bytes_of_f32(&guarded_init))?;
            let out_view =
                device.buffer_view(&guarded_buf, guard_pad * 4, rows * out_features * 4)?;

            let enc = device.encode()?;
            encode_q4_matmul_scalar(
                &enc,
                rows,
                out_features,
                in_features,
                [
                    &x_view,
                    &weight.packed,
                    &weight.scales,
                    &weight.biases,
                    &ref_buf,
                ],
            )?;
            encode_q4_decode_r2(
                &enc,
                rows,
                out_features,
                in_features,
                &x_view,
                &weight.packed,
                &weight.scales,
                &weight.biases,
                &out_view,
            )?;
            enc.finish()?;

            let reference = ref_buf.read_f32()?;
            let guarded = guarded_buf.read_f32()?;
            let worst_abs =
                verify_against_fp32_reference(&reference, &guarded, guard_pad, MAX_ABS_TOLERANCE)
                    .unwrap_or_else(|err| {
                        panic!(
                            "q4_decode_r{rows} failed FP32 parity at O={out_features}, K={in_features}: {err}"
                        )
                    });
            global_worst_abs = global_worst_abs.max(worst_abs);

            // When K % 256 == 0, also confirm bit-exact 0-ULP parity vs `q4_matmul_row_group`!
            if in_features.is_multiple_of(256) {
                let rg_buf = device.buffer(rows * out_features * 4)?;
                let enc = device.encode()?;
                encode_q4_matmul_row_group(
                    &enc,
                    rows,
                    out_features,
                    in_features,
                    &x_view,
                    &weight.packed,
                    &weight.scales,
                    &weight.biases,
                    &rg_buf,
                )?;
                enc.finish()?;
                let rg = rg_buf.read_f32()?;
                let cand = &guarded[guard_pad..guard_pad + rows * out_features];
                for (idx, (&exp, &got)) in rg.iter().zip(cand.iter()).enumerate() {
                    assert_eq!(
                        exp.to_bits(),
                        got.to_bits(),
                        "q4_decode_r{rows} bit mismatch vs row_group at O={out_features}, K={in_features}, idx={idx}: \
                         exp={exp} ({:#010x}) vs got={got} ({:#010x})",
                        exp.to_bits(),
                        got.to_bits()
                    );
                }
            }
        }
    }
    println!(
        "decode_r2/r3 parity OK across {} shapes: global_worst_abs={global_worst_abs:.3e}",
        shapes.len()
    );
    Ok(())
}

#[test]
fn decode_r2_local_gpu_timing_comparison_vs_skinny_and_row_group() -> Result<(), GpuError> {
    let device = Device::open(&[Q4_ROW_KERNEL, Q4_ROW_GROUP_KERNEL])?;
    let shapes: &[(usize, usize)] = &[
        (17408, 5120),
        (5120, 17408),
        (6144, 5120),
        (5120, 6144),
        (12288, 5120),
        (48, 5120),
    ];
    let warmup = 10usize;
    let iters = 30usize;
    let trials = 3usize;

    // Pre-build all weights before timing so CPU buffer setup does not let GPU clocks idle.
    let mut built = Vec::with_capacity(shapes.len());
    for &(out_features, in_features) in shapes {
        let weight = Weight::build(&device, out_features, in_features)?;
        let x3 = device.buffer_from_bytes(&bytes_of_f32(&values(3 * in_features, 77)))?;
        let out_buf = device.buffer(3 * out_features * 4)?;
        built.push((out_features, in_features, weight, x3, out_buf));
    }

    // Spin up GPU clocks before timing.
    {
        let (out_features, in_features, ref weight, ref x3, ref out_buf) = built[0];
        let x2 = x3.f32_rows(0, 2, in_features)?;
        let enc = device.encode()?;
        for _ in 0..80 {
            encode_q4_decode_r2(
                &enc,
                2,
                out_features,
                in_features,
                &x2,
                &weight.packed,
                &weight.scales,
                &weight.biases,
                out_buf,
            )?;
        }
        enc.finish()?;
    }

    println!(
        "Local GPU ({}) M=2..=3 microbenchmark (median of {trials}x{iters} dispatches):",
        device.name()
    );
    for (out_features, in_features, weight, x3, out_buf) in &built {
        let out_features = *out_features;
        let in_features = *in_features;
        let weight_bytes =
            (out_features * in_features / 2 + 2 * out_features * (in_features / 64) * 2) as f64;

        for rows in [2usize, 3usize] {
            let x_view = x3.f32_rows(0, rows, in_features)?;

            let bench = |kind: &str| -> Result<f64, GpuError> {
                let run_batch = |n: usize| -> Result<(), GpuError> {
                    let enc = device.encode()?;
                    for _ in 0..n {
                        match kind {
                            "decode_r" => encode_q4_decode_r2(
                                &enc,
                                rows,
                                out_features,
                                in_features,
                                &x_view,
                                &weight.packed,
                                &weight.scales,
                                &weight.biases,
                                out_buf,
                            )?,
                            "skinny" => encode_q4_matmul_skinny(
                                &enc,
                                rows,
                                out_features,
                                in_features,
                                &x_view,
                                &weight.packed,
                                &weight.scales,
                                &weight.biases,
                                out_buf,
                            )?,
                            "row_group" => encode_q4_matmul_row_group(
                                &enc,
                                rows,
                                out_features,
                                in_features,
                                &x_view,
                                &weight.packed,
                                &weight.scales,
                                &weight.biases,
                                out_buf,
                            )?,
                            _ => unreachable!(),
                        }
                    }
                    enc.finish()?;
                    Ok(())
                };
                run_batch(warmup)?;
                let mut samples = Vec::with_capacity(trials);
                for _ in 0..trials {
                    let start = Instant::now();
                    run_batch(iters)?;
                    samples.push(start.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }
                samples.sort_by(f64::total_cmp);
                Ok(samples[trials / 2])
            };

            let us_r = bench("decode_r")?;
            let us_skinny = bench("skinny")?;
            let us_rg = bench("row_group")?;
            let gbps_r = (weight_bytes / 1e9) / (us_r * 1e-6);
            println!(
                "  M={rows} ({in_features:5}->{out_features:5}): decode_r={us_r:7.1}us ({gbps_r:5.1} GB/s) | \
                 skinny={us_skinny:7.1}us ({:.2}x) | row_group={us_rg:7.1}us ({:.2}x)",
                us_skinny / us_r,
                us_rg / us_r
            );
            assert!(us_r.is_finite() && us_r > 0.0);
            assert!(us_skinny.is_finite() && us_skinny > 0.0);
            assert!(us_rg.is_finite() && us_rg > 0.0);
        }
    }
    Ok(())
}
