//! Comprehensive numerical parity, row-count invariance, routing gate, and
//! validation rejection tests for Apple8 small-M `q4_matmul_skinny` (`M = 2..=16`).

use metal::identity::GpuFamily::{Apple10, Apple7, Apple8, Apple9, Metal3, Metal4};
use metal::metallib::ROW_KERNEL_FUNCTIONS;
use metal::nn::{
    encode_add_rmsnorm_splitk4_to_f16_rowsums, encode_add_rmsnorm_to_f16_rowsums,
    encode_add_splitk4, encode_mul_sigmoid_to_f16_rowsums, encode_q4_matmul_scalar,
    encode_q4_matmul_skinny, encode_q4_matmul_skinny_f16, encode_q4_matmul_skinny_f16_ab_splitk,
    encode_q4_matmul_skinny_f16_fused2, encode_q4_matmul_skinny_f16_fused3,
    encode_q4_matmul_skinny_f16_ks4, encode_q4_matmul_skinny_f16_nt, encode_rmsnorm,
    encode_rmsnorm_to_f16_rowsums, encode_skinny_f32_to_f16_rowsums,
    encode_swiglu_f32_to_f16_rowsums, q4_skinny_plan, skinny_ab_partials_bytes, skinny_padded_rows,
    skinny_row_sums_bytes, Buffer, Device, GpuError, Q4_ROW_KERNEL, Q4_SKINNY_KERNELS,
    Q4_SKINNY_LANES, Q4_SKINNY_R1_KERNEL, Q4_SKINNY_R1_N1_KERNEL, Q4_SKINNY_R2_KERNEL,
    Q4_SKINNY_R2_N1_KERNEL, Q4_TENSOR_KERNEL,
};
use metal::routing::{DeviceFacts, KernelOverrides, RoutingPlan};

/// Projection-scaled tolerance (`<= 8e-4`, matching `q4_matmul_mma_half` /
/// `q4_matmul_tensor`) and elementwise relative ceiling (`<= 2e-2` on values
/// `>= 1%` of projection max; `<= 8e-2` in `test_affine4_half.rs`) reflecting
/// exact `[0..15]` `half` nibbles × `half(x)` products with FP32 accumulation
/// and FP32 group `scale`/`bias`.
const HALF_SCALED_TOLERANCE: f32 = 8.0e-4;
const HALF_REL_TOLERANCE: f32 = 2.0e-2;
const ROW_INVARIANCE_TOLERANCE: f32 = 0.0;

const ROW_COUNTS: &[usize] = &[2, 3, 4, 5, 6, 7, 8, 9, 12, 16];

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
            unit * 4.0 - 2.0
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

struct HostWeight {
    pattern_rows: usize,
    pattern_words: Vec<u32>,
    scales: Vec<u16>,
    biases: Vec<u16>,
    out_features: usize,
    in_features: usize,
}

impl HostWeight {
    fn generate(out_features: usize, in_features: usize) -> Self {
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

        // Distinct scales and biases across `row / 251` and `row % 251` so high
        // output rows (including row 248_319 of untied `lm_head`) carry unique
        // values that catch any 32-bit offset wraparound or clamping bug.
        let mut scales = Vec::with_capacity(out_features * groups_per_row);
        let mut biases = Vec::with_capacity(out_features * groups_per_row);
        for row in 0..out_features {
            let r_mod = (row % 251) as f32;
            let r_hi = ((row / 251) % 1021) as f32;
            for group in 0..groups_per_row {
                let g = (group % 97) as f32;
                scales.push(bf16(0.012 + r_mod * 0.0002 + r_hi * 0.00003 + g * 0.00025));
                biases.push(bf16((r_mod - 125.0) * 0.0004 - r_hi * 0.00002 + g * 0.0001));
            }
        }

        Self {
            pattern_rows,
            pattern_words,
            scales,
            biases,
            out_features,
            in_features,
        }
    }

    fn upload(&self, device: &Device) -> Result<(Buffer, Buffer, Buffer), GpuError> {
        let words_per_row = self.in_features / 8;
        let pattern_bytes = bytes_of_u32(&self.pattern_words);
        let row_bytes = words_per_row * 4;
        let mut packed_bytes = Vec::with_capacity(self.out_features * row_bytes);
        for row in 0..self.out_features {
            let src_row = row % self.pattern_rows;
            packed_bytes
                .extend_from_slice(&pattern_bytes[src_row * row_bytes..(src_row + 1) * row_bytes]);
        }
        Ok((
            device.buffer_from_bytes(&packed_bytes)?,
            device.buffer_from_bytes(&bytes_of_u16(&self.scales))?,
            device.buffer_from_bytes(&bytes_of_u16(&self.biases))?,
        ))
    }

    fn cpu_reference_elem(&self, x_row: &[f32], col: usize) -> f32 {
        let groups_per_row = self.in_features / 64;
        let words_per_row = self.in_features / 8;
        let pat_row = col % self.pattern_rows;
        let mut acc = 0.0f64;
        for g in 0..groups_per_row {
            let scale =
                f32::from_bits(u32::from(self.scales[col * groups_per_row + g]) << 16) as f64;
            let bias =
                f32::from_bits(u32::from(self.biases[col * groups_per_row + g]) << 16) as f64;
            for w in 0..8usize {
                let word = self.pattern_words[pat_row * words_per_row + g * 8 + w];
                for s in 0..8usize {
                    let nib = ((word >> (4 * s)) & 0xF) as f64;
                    let xv = x_row[g * 64 + w * 8 + s] as f64;
                    acc += xv * (nib * scale + bias);
                }
            }
        }
        acc as f32
    }
}

#[derive(Debug, Clone, Copy)]
struct ErrorStats {
    worst_rel: f32,
    worst_scaled: f32,
    worst_abs: f32,
}

fn verify_against_reference(
    reference: &[f32],
    guarded: &[f32],
    guard_pad: usize,
    rel_limit: f32,
    scaled_limit: f32,
) -> Result<ErrorStats, String> {
    let expected_guarded = reference.len() + 2 * guard_pad;
    if guarded.len() != expected_guarded {
        return Err(format!(
            "guarded length mismatch: expected {expected_guarded}, got {}",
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

    let mut largest = 0.0f32;
    for &exp in reference {
        if !exp.is_finite() {
            return Err(format!("non-finite reference value {exp}"));
        }
        largest = largest.max(exp.abs());
    }

    let mut worst_rel = 0.0f32;
    let mut worst_abs = 0.0f32;
    let mut worst_idx = 0usize;
    let rel_floor = (largest * 1.0e-2).max(1.0e-3);

    for (idx, (&exp, &got)) in reference.iter().zip(candidate.iter()).enumerate() {
        if !got.is_finite() {
            return Err(format!("non-finite candidate at {idx}: {got}"));
        }
        let abs_err = (got - exp).abs();
        if abs_err > worst_abs {
            worst_abs = abs_err;
            worst_idx = idx;
        }
        if exp.abs() >= rel_floor {
            worst_rel = worst_rel.max(abs_err / exp.abs());
        }
    }
    let worst_scaled = if largest > 0.0 {
        worst_abs / largest
    } else {
        0.0
    };
    if worst_rel > rel_limit || worst_scaled > scaled_limit {
        return Err(format!(
            "error exceeded limit (rel={rel_limit:e}, scaled={scaled_limit:e}) at {worst_idx}: \
             worst_rel={worst_rel:e}, worst_scaled={worst_scaled:e}, worst_abs={worst_abs:e} \
             (expected={}, got={})",
            reference[worst_idx], candidate[worst_idx]
        ));
    }
    Ok(ErrorStats {
        worst_rel,
        worst_scaled,
        worst_abs,
    })
}

#[test]
fn parity_gate_rejects_excess_error_and_guard_clobber() {
    let reference = [2.0f32, -4.0, 1.5, 0.75];
    let pad = 4usize;
    let mut guarded = vec![guard(); reference.len() + 2 * pad];
    guarded[pad..pad + reference.len()].copy_from_slice(&reference);
    assert!(verify_against_reference(
        &reference,
        &guarded,
        pad,
        HALF_REL_TOLERANCE,
        HALF_SCALED_TOLERANCE,
    )
    .is_ok());

    let mut bad_val = guarded.clone();
    bad_val[pad + 1] = -4.05;
    assert!(verify_against_reference(
        &reference,
        &bad_val,
        pad,
        HALF_REL_TOLERANCE,
        HALF_SCALED_TOLERANCE,
    )
    .is_err());

    let mut bad_lead = guarded.clone();
    bad_lead[0] = 0.0;
    assert!(verify_against_reference(
        &reference,
        &bad_lead,
        pad,
        HALF_REL_TOLERANCE,
        HALF_SCALED_TOLERANCE,
    )
    .is_err());

    let mut bad_tail = guarded.clone();
    bad_tail[pad + reference.len()] = 0.0;
    assert!(verify_against_reference(
        &reference,
        &bad_tail,
        pad,
        HALF_REL_TOLERANCE,
        HALF_SCALED_TOLERANCE,
    )
    .is_err());
}

#[test]
fn routing_and_plan_gate_skinny_qmm_strictly_to_apple8() -> Result<(), GpuError> {
    for &kernel in Q4_SKINNY_KERNELS {
        assert!(
            ROW_KERNEL_FUNCTIONS.contains(&kernel),
            "metallib::ROW_KERNEL_FUNCTIONS must list {kernel}"
        );
    }

    assert!(KernelOverrides::parse("skinny_qmm").disable_skinny_qmm);
    assert!(!KernelOverrides::default().disable_skinny_qmm);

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
            assert_eq!(plan.supports_skinny_qmm(), expected);
        }
    }

    // Geometry selection checks for narrow vs wide outputs and RT=1 vs RT=2.
    let p_narrow_r1 = q4_skinny_plan(8, 48, 5120)?;
    assert_eq!(p_narrow_r1.kernel, Q4_SKINNY_R1_N1_KERNEL);
    assert_eq!(
        (
            p_narrow_r1.rt,
            p_narrow_r1.nt,
            p_narrow_r1.groups_x,
            p_narrow_r1.groups_y
        ),
        (1, 1, 6, 1)
    );
    assert_eq!(p_narrow_r1.threads, Q4_SKINNY_LANES);

    let p_narrow_r2 = q4_skinny_plan(16, 1024, 5120)?;
    assert_eq!(p_narrow_r2.kernel, Q4_SKINNY_R2_N1_KERNEL);
    assert_eq!(
        (
            p_narrow_r2.rt,
            p_narrow_r2.nt,
            p_narrow_r2.groups_x,
            p_narrow_r2.groups_y
        ),
        (2, 1, 128, 1)
    );

    let p_wide_r1 = q4_skinny_plan(8, 17408, 5120)?;
    assert_eq!(p_wide_r1.kernel, Q4_SKINNY_R1_KERNEL);
    assert_eq!(
        (
            p_wide_r1.rt,
            p_wide_r1.nt,
            p_wide_r1.groups_x,
            p_wide_r1.groups_y
        ),
        (1, 2, 1088, 1)
    );

    let p_wide_r2 = q4_skinny_plan(12, 248320, 5120)?;
    assert_eq!(p_wide_r2.kernel, Q4_SKINNY_R2_KERNEL);
    assert_eq!(
        (
            p_wide_r2.rt,
            p_wide_r2.nt,
            p_wide_r2.groups_x,
            p_wide_r2.groups_y
        ),
        (2, 2, 15520, 1)
    );

    // Real device check: Apple8/Apple10 row-routed devices offer skinny_qmm.
    let device = Device::open(&[Q4_ROW_KERNEL, Q4_TENSOR_KERNEL])?;
    if matches!(device.architecture(), Some(Apple8 | Apple10)) && device.supports_row_matmul() {
        assert!(
            device.supports_skinny_qmm(),
            "supports_skinny_qmm() should be true on Apple8/Apple10 row-routed devices"
        );
    }
    Ok(())
}

#[test]
fn encode_q4_matmul_skinny_rejects_invalid_shapes_and_bindings() -> Result<(), GpuError> {
    // Opening with Q4_ROW_KERNEL alone verifies Device::open compiles all skinny QMM PSOs.
    let device = Device::open(&[Q4_ROW_KERNEL])?;
    let host_w = HostWeight::generate(64, 256);
    let (packed, scales, biases) = host_w.upload(&device)?;
    let x = device.buffer_from_bytes(&bytes_of_f32(&values(20 * 256, 17)))?;
    let out = device.buffer(20 * 64 * 4)?;

    for bad_rows in [0usize, 1, 17, 32] {
        let enc = device.encode()?;
        let res =
            encode_q4_matmul_skinny(&enc, bad_rows, 64, 256, &x, &packed, &scales, &biases, &out);
        enc.finish()?;
        assert!(res.is_err(), "rows={bad_rows} must be rejected");
    }

    for (bad_out, bad_in) in [(0usize, 256usize), (64, 0), (64, 63), (64, 96)] {
        let enc = device.encode()?;
        let res = encode_q4_matmul_skinny(
            &enc, 4, bad_out, bad_in, &x, &packed, &scales, &biases, &out,
        );
        enc.finish()?;
        assert!(res.is_err(), "shape ({bad_out}, {bad_in}) must be rejected");
    }

    // Misaligned buffer views must be rejected before encoding.
    let unaligned_x = device.buffer_view(&x, 4, 4 * 256 * 4)?;
    let enc = device.encode()?;
    assert!(encode_q4_matmul_skinny(
        &enc,
        4,
        64,
        256,
        &unaligned_x,
        &packed,
        &scales,
        &biases,
        &out
    )
    .is_err());
    enc.finish()?;

    let big_packed = device.buffer(64 * 32 * 4 + 16)?;
    let unaligned_packed = device.buffer_view(&big_packed, 4, 64 * 32 * 4)?;
    let enc = device.encode()?;
    assert!(encode_q4_matmul_skinny(
        &enc,
        4,
        64,
        256,
        &x,
        &unaligned_packed,
        &scales,
        &biases,
        &out,
    )
    .is_err());
    enc.finish()?;

    // Short output buffer must be rejected.
    let short_out = device.buffer(4 * 64 * 4 - 4)?;
    let enc = device.encode()?;
    assert!(
        encode_q4_matmul_skinny(&enc, 4, 64, 256, &x, &packed, &scales, &biases, &short_out)
            .is_err()
    );
    enc.finish()?;

    Ok(())
}

#[test]
fn skinny_qmm_matches_fp32_reference_and_is_row_count_invariant_across_shapes(
) -> Result<(), GpuError> {
    let device = Device::open(&[Q4_ROW_KERNEL, "q4_matmul"])?;
    let guard_pad = 32usize;

    let shapes: &[(usize, usize)] = &[
        (48, 5120),
        (50, 5120),
        (128, 256),
        (5120, 5120),
        (5120, 6144),
        (17408, 5120),
        (5120, 17408),
        (248320, 5120),
    ];

    let mut global_worst_rel = 0.0f32;
    let mut global_worst_scaled = 0.0f32;
    let mut global_worst_abs = 0.0f32;
    let mut global_worst_invariance_diff = 0.0f32;
    let mut global_worst_invariance_ulps = 0u32;

    for &(out_features, in_features) in shapes {
        let host_w = HostWeight::generate(out_features, in_features);
        let (packed, scales, biases) = host_w.upload(&device)?;

        // Generate one deterministic [16, in_features] activation matrix so every M
        // in ROW_COUNTS shares the exact leading rows `0..M` for row-count invariance!
        let x16 = values(
            16 * in_features,
            0x2026_1123u64 ^ ((out_features as u64) << 16) ^ (in_features as u64),
        );
        let x16_buf = device.buffer_from_bytes(&bytes_of_f32(&x16))?;

        // Spot-check CPU f64->f32 reference against GPU `q4_matmul` scalar reference
        // on leading, interior, and final tail columns (including col 248319!).
        let sample_cols: Vec<usize> = [
            0usize,
            1,
            7,
            8,
            15,
            31,
            47,
            out_features / 2,
            out_features.saturating_sub(9),
            out_features.saturating_sub(2),
            out_features - 1,
        ]
        .into_iter()
        .filter(|&c| c < out_features)
        .collect();

        let mut shape_worst_rel = 0.0f32;
        let mut shape_worst_scaled = 0.0f32;
        let mut shape_worst_abs = 0.0f32;
        let mut out_m2: Option<Vec<f32>> = None;
        let mut out_m8: Option<Vec<f32>> = None;
        let mut out_m16: Option<Vec<f32>> = None;

        for &rows in ROW_COUNTS {
            let x_view = x16_buf.f32_rows(0, rows, in_features)?;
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
                [&x_view, &packed, &scales, &biases, &ref_buf],
            )?;
            encode_q4_matmul_skinny(
                &enc,
                rows,
                out_features,
                in_features,
                &x_view,
                &packed,
                &scales,
                &biases,
                &out_view,
            )?;
            enc.finish()?;

            let reference = ref_buf.read_f32()?;
            let guarded = guarded_buf.read_f32()?;
            let stats = verify_against_reference(
                &reference,
                &guarded,
                guard_pad,
                HALF_REL_TOLERANCE,
                HALF_SCALED_TOLERANCE,
            )
            .unwrap_or_else(|err| {
                panic!("skinny_qmm failed at M={rows}, N={out_features}, K={in_features}: {err}")
            });
            assert!(stats.worst_scaled <= HALF_SCALED_TOLERANCE);

            let candidate = &guarded[guard_pad..guard_pad + rows * out_features];
            // Also verify sampled columns (including `N - 1`, testing 64-bit `ulong` offsets)
            // directly against the independent CPU `f64` reference!
            for r in [0usize, rows - 1] {
                let x_row = &x16[r * in_features..(r + 1) * in_features];
                for &col in &sample_cols {
                    let cpu_exp = host_w.cpu_reference_elem(x_row, col);
                    let got = candidate[r * out_features + col];
                    let diff = (got - cpu_exp).abs();
                    let denom = cpu_exp.abs().max(1.0);
                    assert!(
                        diff / denom <= HALF_REL_TOLERANCE,
                        "CPU f64 reference mismatch at M={rows}, r={r}, col={col} (N={out_features}, K={in_features}): \
                         cpu={cpu_exp}, got={got}, diff={diff:e}"
                    );
                }
            }

            shape_worst_rel = shape_worst_rel.max(stats.worst_rel);
            shape_worst_scaled = shape_worst_scaled.max(stats.worst_scaled);
            shape_worst_abs = shape_worst_abs.max(stats.worst_abs);

            match rows {
                2 => out_m2 = Some(candidate.to_vec()),
                8 => out_m8 = Some(candidate.to_vec()),
                16 => out_m16 = Some(candidate.to_vec()),
                _ => {}
            }
        }

        let m2 = out_m2.expect("M=2 ran");
        let m8 = out_m8.expect("M=8 ran");
        let m16 = out_m16.expect("M=16 ran");

        // Row-count invariance:
        // - Rows 0..2 at M=2 vs M=8 and M=16
        // - Rows 0..8 at M=8 vs M=16
        for idx in 0..(2 * out_features) {
            for (other_m, other_val) in [(8usize, m8[idx]), (16usize, m16[idx])] {
                let diff = (m2[idx] - other_val).abs();
                let ulps = m2[idx].to_bits().abs_diff(other_val.to_bits());
                global_worst_invariance_diff = global_worst_invariance_diff.max(diff);
                global_worst_invariance_ulps = global_worst_invariance_ulps.max(ulps);
                assert!(
                    diff <= ROW_INVARIANCE_TOLERANCE && ulps == 0,
                    "row-invariance drift between M=2 and M={other_m} at ({out_features}, {in_features}) \
                     idx={idx}: m2={:#010x} ({}) vs m{other_m}={:#010x} ({})",
                    m2[idx].to_bits(),
                    m2[idx],
                    other_val.to_bits(),
                    other_val
                );
            }
        }
        for idx in 0..(8 * out_features) {
            let diff = (m8[idx] - m16[idx]).abs();
            let ulps = m8[idx].to_bits().abs_diff(m16[idx].to_bits());
            global_worst_invariance_diff = global_worst_invariance_diff.max(diff);
            global_worst_invariance_ulps = global_worst_invariance_ulps.max(ulps);
            assert!(
                diff <= ROW_INVARIANCE_TOLERANCE && ulps == 0,
                "row-invariance drift between M=8 and M=16 at ({out_features}, {in_features}) \
                 idx={idx}: m8={:#010x} ({}) vs m16={:#010x} ({})",
                m8[idx].to_bits(),
                m8[idx],
                m16[idx].to_bits(),
                m16[idx]
            );
        }

        global_worst_rel = global_worst_rel.max(shape_worst_rel);
        global_worst_scaled = global_worst_scaled.max(shape_worst_scaled);
        global_worst_abs = global_worst_abs.max(shape_worst_abs);
        println!(
            "shape=({out_features}, {in_features}): worst_rel={shape_worst_rel:.3e}, \
             worst_scaled={shape_worst_scaled:.3e}, worst_abs={shape_worst_abs:.3e}, \
             row_invariance_ulps=0"
        );
    }

    println!(
        "SUMMARY: global_worst_rel={global_worst_rel:.3e}, \
         global_worst_scaled={global_worst_scaled:.3e}, \
         global_worst_abs={global_worst_abs:.3e}, \
         global_worst_invariance_diff={global_worst_invariance_diff:.3e}, \
         global_worst_invariance_ulps={global_worst_invariance_ulps}"
    );
    Ok(())
}

#[test]
fn skinny_f16_fused_ab_splitk_and_norm_pack_parity_and_invariance() -> Result<(), GpuError> {
    let device = Device::open(&[
        Q4_ROW_KERNEL,
        "q4_matmul",
        "rmsnorm",
        "add",
        "swiglu_mul",
        "mul_sigmoid",
    ])?;
    let guard_pad = 32usize;
    let k = 5120usize;

    let w_gate = HostWeight::generate(512, k);
    let w_up = HostWeight::generate(544, k);
    let w_v = HostWeight::generate(256, k);
    let w_a = HostWeight::generate(48, k);
    let w_b = HostWeight::generate(50, k);

    let (gp, gs, gb) = w_gate.upload(&device)?;
    let (up, us, ub) = w_up.upload(&device)?;
    let (vp, vs, vb) = w_v.upload(&device)?;
    let (ap, as_, ab) = w_a.upload(&device)?;
    let (bp, bs, bb) = w_b.upload(&device)?;

    let x16 = values(16 * k, 0x7711_2233);
    let r16 = values(16 * k, 0x8844_5566);
    let nw = values(k, 0x99aa_bbcc);
    let x16_buf = device.buffer_from_bytes(&bytes_of_f32(&x16))?;
    let r16_buf = device.buffer_from_bytes(&bytes_of_f32(&r16))?;
    let nw_buf = device.buffer_from_bytes(&bytes_of_f32(&nw))?;

    let x_half = device.buffer(16 * k * 2)?;
    let row_sums = device.buffer(skinny_row_sums_bytes(k))?;
    let ab_partials = device.buffer(skinny_ab_partials_bytes(16, 48, 50))?;

    // Negative validation checks on skinny_f16 encoders.
    {
        let short_half = device.buffer(8 * k * 2 - 2)?;
        let out_tmp = device.buffer(4 * 512 * 4)?;
        let enc = device.encode()?;
        assert!(
            encode_skinny_f32_to_f16_rowsums(&enc, 1, k, &x16_buf, &x_half, &row_sums).is_err()
        );
        assert!(
            encode_skinny_f32_to_f16_rowsums(&enc, 4, k, &x16_buf, &short_half, &row_sums).is_err()
        );
        assert!(encode_q4_matmul_skinny_f16(
            &enc,
            4,
            512,
            k,
            &short_half,
            &row_sums,
            &gp,
            &gs,
            &gb,
            &out_tmp
        )
        .is_err());
        enc.finish()?;
    }

    let mut m2_ab0: Option<Vec<f32>> = None;
    let mut m8_ab0: Option<Vec<f32>> = None;
    let mut m16_ab0: Option<Vec<f32>> = None;

    for &rows in &[2usize, 5, 8, 12, 16] {
        let pad_rows = skinny_padded_rows(rows);
        assert!(pad_rows == 8 || pad_rows == 16);

        let x_view = x16_buf.f32_rows(0, rows, k)?;
        let r_view = r16_buf.f32_rows(0, rows, k)?;

        // 1. Test `add_rmsnorm_to_f16_rowsums` + `fused3` + `ab_splitk` against FP32 reference!
        let x_work = device.buffer_from_bytes(&bytes_of_f32(&x16[..rows * k]))?;
        let x_ref = device.buffer_from_bytes(&bytes_of_f32(&x16[..rows * k]))?;
        let normed_ref = device.buffer(rows * k * 4)?;

        let ref0 = device.buffer(rows * 512 * 4)?;
        let ref1 = device.buffer(rows * 544 * 4)?;
        let ref2 = device.buffer(rows * 256 * 4)?;
        let ref_a = device.buffer(rows * 48 * 4)?;
        let ref_b = device.buffer(rows * 50 * 4)?;

        let make_guarded = |len: usize| -> Result<(Buffer, Buffer), GpuError> {
            let init = vec![guard(); len + 2 * guard_pad];
            let buf = device.buffer_from_bytes(&bytes_of_f32(&init))?;
            let view = device.buffer_view(&buf, guard_pad * 4, len * 4)?;
            Ok((buf, view))
        };
        let (g_out0, out0) = make_guarded(rows * 512)?;
        let (g_out1, out1) = make_guarded(rows * 544)?;
        let (g_out2, out2) = make_guarded(rows * 256)?;
        let (g_nt2, out_nt2) = make_guarded(rows * 512)?;
        let (g_f2_0, f2_0) = make_guarded(rows * 512)?;
        let (g_f2_1, f2_1) = make_guarded(rows * 544)?;
        let (g_a, out_a) = make_guarded(rows * 48)?;
        let (g_b, out_b) = make_guarded(rows * 50)?;

        let enc = device.encode()?;
        // Reference: add + rmsnorm + scalar matmuls.
        enc.bind(0, &x_ref);
        enc.bind(1, &r_view);
        enc.bind(2, &x_ref);
        enc.dispatch("add", rows * k, 1, 1)?;
        encode_rmsnorm(&enc, &x_ref, &nw_buf, &normed_ref, k, rows, 1.0e-6)?;
        encode_q4_matmul_scalar(&enc, rows, 512, k, [&normed_ref, &gp, &gs, &gb, &ref0])?;
        encode_q4_matmul_scalar(&enc, rows, 544, k, [&normed_ref, &up, &us, &ub, &ref1])?;
        encode_q4_matmul_scalar(&enc, rows, 256, k, [&normed_ref, &vp, &vs, &vb, &ref2])?;
        encode_q4_matmul_scalar(&enc, rows, 48, k, [&normed_ref, &ap, &as_, &ab, &ref_a])?;
        encode_q4_matmul_scalar(&enc, rows, 50, k, [&normed_ref, &bp, &bs, &bb, &ref_b])?;

        // Candidate: fused add_rmsnorm_to_f16_rowsums + NT=2 + fused2 + fused3 + ab_splitk!
        encode_add_rmsnorm_to_f16_rowsums(
            &enc, &x_work, &r_view, &nw_buf, &x_half, &row_sums, k, rows, 1.0e-6,
        )?;
        encode_q4_matmul_skinny_f16_nt(
            &enc,
            rows,
            512,
            k,
            Some(2),
            &x_half,
            &row_sums,
            &gp,
            &gs,
            &gb,
            &out_nt2,
        )?;
        encode_q4_matmul_skinny_f16_fused2(
            &enc, rows, 512, 544, k, &x_half, &row_sums, &gp, &gs, &gb, &f2_0, &up, &us, &ub, &f2_1,
        )?;
        encode_q4_matmul_skinny_f16_fused3(
            &enc, rows, 512, 544, 256, k, &x_half, &row_sums, &gp, &gs, &gb, &out0, &up, &us, &ub,
            &out1, &vp, &vs, &vb, &out2,
        )?;
        encode_q4_matmul_skinny_f16_ab_splitk(
            &enc,
            rows,
            48,
            50,
            k,
            &x_half,
            &row_sums,
            &ap,
            &as_,
            &ab,
            &bp,
            &bs,
            &bb,
            &ab_partials,
            &out_a,
            &out_b,
        )?;
        enc.finish()?;

        // Residual stream `x` must remain exact 0-ULP FP32!
        assert_eq!(x_work.read_f32()?, x_ref.read_f32()?);

        for (label, rbuf, gbuf) in [
            ("nt2", &ref0, &g_nt2),
            ("fused2_0", &ref0, &g_f2_0),
            ("fused2_1", &ref1, &g_f2_1),
            ("fused3_0", &ref0, &g_out0),
            ("fused3_1", &ref1, &g_out1),
            ("fused3_2", &ref2, &g_out2),
            ("ab_a", &ref_a, &g_a),
            ("ab_b", &ref_b, &g_b),
        ] {
            verify_against_reference(
                &rbuf.read_f32()?,
                &gbuf.read_f32()?,
                guard_pad,
                HALF_REL_TOLERANCE,
                HALF_SCALED_TOLERANCE,
            )
            .unwrap_or_else(|e| panic!("{label} failed at rows={rows}: {e}"));
        }

        // Also test rmsnorm_to_f16_rowsums, swiglu_f32_to_f16_rowsums, and mul_sigmoid_to_f16_rowsums!
        let swiglu_ref = device.buffer(rows * k * 4)?;
        let sig_ref = device.buffer(rows * k * 4)?;
        let (g_sw, out_sw) = make_guarded(rows * 512)?;
        let (g_sg, out_sg) = make_guarded(rows * 512)?;
        let (g_rn, out_rn) = make_guarded(rows * 512)?;
        let ref_sw = device.buffer(rows * 512 * 4)?;
        let ref_sg = device.buffer(rows * 512 * 4)?;
        let enc2 = device.encode()?;
        encode_rmsnorm_to_f16_rowsums(&enc2, &x_ref, &nw_buf, &x_half, &row_sums, k, rows, 1.0e-6)?;
        encode_q4_matmul_skinny_f16(
            &enc2, rows, 512, k, &x_half, &row_sums, &gp, &gs, &gb, &out_rn,
        )?;

        enc2.bind(0, &x_view);
        enc2.bind(1, &r_view);
        enc2.bind(2, &swiglu_ref);
        enc2.dispatch("swiglu_mul", rows * k, 1, 1)?;
        encode_q4_matmul_scalar(&enc2, rows, 512, k, [&swiglu_ref, &gp, &gs, &gb, &ref_sw])?;
        encode_swiglu_f32_to_f16_rowsums(&enc2, rows, k, &x_view, &r_view, &x_half, &row_sums)?;
        encode_q4_matmul_skinny_f16(
            &enc2, rows, 512, k, &x_half, &row_sums, &gp, &gs, &gb, &out_sw,
        )?;

        enc2.bind(0, &x_view);
        enc2.bind(1, &r_view);
        enc2.bind(2, &sig_ref);
        enc2.dispatch("mul_sigmoid", rows * k, 1, 1)?;
        encode_q4_matmul_scalar(&enc2, rows, 512, k, [&sig_ref, &gp, &gs, &gb, &ref_sg])?;
        encode_mul_sigmoid_to_f16_rowsums(&enc2, rows, k, &x_view, &r_view, &x_half, &row_sums)?;
        encode_q4_matmul_skinny_f16(
            &enc2, rows, 512, k, &x_half, &row_sums, &gp, &gs, &gb, &out_sg,
        )?;
        enc2.finish()?;

        for (label, rbuf, gbuf) in [
            ("rmsnorm_f16", &ref0, &g_rn),
            ("swiglu_f16", &ref_sw, &g_sw),
            ("mul_sigmoid_f16", &ref_sg, &g_sg),
        ] {
            verify_against_reference(
                &rbuf.read_f32()?,
                &gbuf.read_f32()?,
                guard_pad,
                HALF_REL_TOLERANCE,
                HALF_SCALED_TOLERANCE,
            )
            .unwrap_or_else(|e| panic!("{label} failed at rows={rows}: {e}"));
        }

        // Row-count invariance check on `ab_splitk` across M=2, M=8, M=16.
        let enc3 = device.encode()?;
        encode_skinny_f32_to_f16_rowsums(&enc3, rows, k, &x_view, &x_half, &row_sums)?;
        encode_q4_matmul_skinny_f16_ab_splitk(
            &enc3,
            rows,
            48,
            50,
            k,
            &x_half,
            &row_sums,
            &ap,
            &as_,
            &ab,
            &bp,
            &bs,
            &bb,
            &ab_partials,
            &out_a,
            &out_b,
        )?;
        enc3.finish()?;
        let got_a = g_a.read_f32()?[guard_pad..guard_pad + rows * 48].to_vec();
        match rows {
            2 => m2_ab0 = Some(got_a),
            8 => m8_ab0 = Some(got_a),
            16 => m16_ab0 = Some(got_a),
            _ => {}
        }
    }

    let a2 = m2_ab0.unwrap();
    let a8 = m8_ab0.unwrap();
    let a16 = m16_ab0.unwrap();
    for idx in 0..(2 * 48) {
        assert_eq!(
            a2[idx].to_bits(),
            a8[idx].to_bits(),
            "M=2 vs M=8 drift at {idx}"
        );
        assert_eq!(
            a2[idx].to_bits(),
            a16[idx].to_bits(),
            "M=2 vs M=16 drift at {idx}"
        );
    }
    for idx in 0..(8 * 48) {
        assert_eq!(
            a8[idx].to_bits(),
            a16[idx].to_bits(),
            "M=8 vs M=16 drift at {idx}"
        );
    }

    // Verify `ks4` + `add_splitk4` + `add_rmsnorm_splitk4_to_f16_rowsums` parity and rejections.
    {
        let rows = 8usize;
        let out_n = 512usize;
        let ks4_partials = device.buffer(4 * rows * out_n * 4)?;
        let short_partials = device.buffer(4 * rows * out_n * 4 - 16)?;
        let nw_512 = device.buffer_from_bytes(&bytes_of_f32(&nw[..out_n]))?;
        let x_init = values(rows * out_n, 0x1234_5678);
        let x_ks4_a = device.buffer_from_bytes(&bytes_of_f32(&x_init))?;
        let x_ks4_b = device.buffer_from_bytes(&bytes_of_f32(&x_init))?;
        let x_ks4_ref = device.buffer_from_bytes(&bytes_of_f32(&x_init))?;
        let proj_ref = device.buffer(rows * out_n * 4)?;
        let normed_512_ref = device.buffer(rows * out_n * 4)?;
        let x_half_512 = device.buffer(8 * out_n * 2)?;
        let row_sums_512 = device.buffer(skinny_row_sums_bytes(out_n))?;
        let w_next = HostWeight::generate(256, out_n);
        let (np, ns, nb) = w_next.upload(&device)?;
        let ref_next = device.buffer(rows * 256 * 4)?;
        let guard_init = vec![guard(); rows * 256 + 2 * guard_pad];
        let g_next = device.buffer_from_bytes(&bytes_of_f32(&guard_init))?;
        let out_next = device.buffer_view(&g_next, guard_pad * 4, rows * 256 * 4)?;
        let x_view = x16_buf.f32_rows(0, rows, k)?;

        let bad_enc = device.encode()?;
        assert!(encode_q4_matmul_skinny_f16_ks4(
            &bad_enc,
            rows,
            out_n,
            k,
            &x_half,
            &row_sums,
            &gp,
            &gs,
            &gb,
            &short_partials
        )
        .is_err());
        assert!(encode_add_splitk4(&bad_enc, rows * out_n, &x_ks4_a, &short_partials).is_err());
        assert!(encode_add_rmsnorm_splitk4_to_f16_rowsums(
            &bad_enc,
            &x_ks4_b,
            &short_partials,
            &nw_512,
            &x_half_512,
            &row_sums_512,
            out_n,
            rows,
            1.0e-6
        )
        .is_err());
        bad_enc.finish()?;

        let enc = device.encode()?;
        encode_skinny_f32_to_f16_rowsums(&enc, rows, k, &x_view, &x_half, &row_sums)?;
        encode_q4_matmul_scalar(&enc, rows, out_n, k, [&x_view, &gp, &gs, &gb, &proj_ref])?;
        enc.bind(0, &x_ks4_ref);
        enc.bind(1, &proj_ref);
        enc.bind(2, &x_ks4_ref);
        enc.dispatch("add", rows * out_n, 1, 1)?;
        encode_rmsnorm(
            &enc,
            &x_ks4_ref,
            &nw_512,
            &normed_512_ref,
            out_n,
            rows,
            1.0e-6,
        )?;
        encode_q4_matmul_scalar(
            &enc,
            rows,
            256,
            out_n,
            [&normed_512_ref, &np, &ns, &nb, &ref_next],
        )?;

        encode_q4_matmul_skinny_f16_ks4(
            &enc,
            rows,
            out_n,
            k,
            &x_half,
            &row_sums,
            &gp,
            &gs,
            &gb,
            &ks4_partials,
        )?;
        encode_add_splitk4(&enc, rows * out_n, &x_ks4_a, &ks4_partials)?;
        encode_add_rmsnorm_splitk4_to_f16_rowsums(
            &enc,
            &x_ks4_b,
            &ks4_partials,
            &nw_512,
            &x_half_512,
            &row_sums_512,
            out_n,
            rows,
            1.0e-6,
        )?;
        encode_q4_matmul_skinny_f16(
            &enc,
            rows,
            256,
            out_n,
            &x_half_512,
            &row_sums_512,
            &np,
            &ns,
            &nb,
            &out_next,
        )?;
        enc.finish()?;

        // `add_splitk4` and `add_rmsnorm_splitk4_to_f16_rowsums` must update `x` identically (0 ULPs)!
        let xa = x_ks4_a.read_f32()?;
        let xb = x_ks4_b.read_f32()?;
        let xref = x_ks4_ref.read_f32()?;
        assert_eq!(xa, xb);
        let max_ref = xref.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (idx, (&got, &exp)) in xa.iter().zip(xref.iter()).enumerate() {
            let scaled = (got - exp).abs() / max_ref;
            assert!(
                scaled <= HALF_SCALED_TOLERANCE,
                "x_ks4 residual drift at {idx}: got={got}, exp={exp}, scaled={scaled:.3e}"
            );
        }
        verify_against_reference(
            &ref_next.read_f32()?,
            &g_next.read_f32()?,
            guard_pad,
            HALF_REL_TOLERANCE,
            HALF_SCALED_TOLERANCE,
        )
        .expect("ks4 + add_rmsnorm_splitk4 parity");
    }
    Ok(())
}

#[test]
#[ignore = "microbenchmark for M2 Ultra NT=2 vs NT=4 tuning"]
fn bench_skinny_f16_nt2_vs_nt4() -> Result<(), GpuError> {
    use metal::attribution::{self, ForwardKind, Instrument, Setting, Split};
    use std::sync::Arc;

    let device = Device::open(&[Q4_ROW_KERNEL])?;
    let rows = 8usize;
    let shapes = [
        (5120usize, 6144usize),
        (5120, 17408),
        (14336, 5120),
        (16384, 5120),
        (34816, 5120),
        (248320, 5120),
    ];
    for (n, k) in shapes {
        let w = HostWeight::generate(n, k);
        let (packed, scales, biases) = w.upload(&device)?;
        let x = device.buffer_from_bytes(&bytes_of_f32(&values(rows * k, 42)))?;
        let x_half = device.buffer(8 * k * 2)?;
        let row_sums = device.buffer(skinny_row_sums_bytes(k))?;
        let out = device.buffer(rows * n * 4)?;

        let enc = device.encode()?;
        encode_skinny_f32_to_f16_rowsums(&enc, rows, k, &x, &x_half, &row_sums)?;
        encode_q4_matmul_skinny(&enc, rows, n, k, &x, &packed, &scales, &biases, &out)?;
        enc.finish()?;
        let ref_out = out.read_f32()?;

        // First measure baseline FP32-input `q4_matmul_skinny_r1`.
        {
            for _ in 0..3 {
                let enc = device.encode()?;
                encode_q4_matmul_skinny(&enc, rows, n, k, &x, &packed, &scales, &biases, &out)?;
                enc.finish()?;
            }
            let inst = Arc::new(Instrument::new());
            let iters = if n > 100_000 { 10 } else { 30 };
            for _ in 0..iters {
                inst.label(ForwardKind::DecodeStep, rows);
                attribution::with_setting(
                    Setting {
                        instrument: inst.clone(),
                        split: Split::Off,
                        wait_each: false,
                    },
                    || {
                        let enc = device.encode()?;
                        encode_q4_matmul_skinny(
                            &enc, rows, n, k, &x, &packed, &scales, &biases, &out,
                        )?;
                        enc.finish()
                    },
                )?;
            }
            let mut times: Vec<f64> = inst
                .forwards()
                .iter()
                .map(|f| f.gpu_seconds * 1e6)
                .collect();
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_us = times[times.len() / 2];
            let gb = (n as f64) * (k as f64) * 0.5625 / 1e9;
            println!(
                "M={rows} N={n:6} K={k:5} {:10}: median={med_us:7.1} us ({:6.1} GB/s)",
                "base_r1",
                gb / (med_us * 1e-6)
            );
        }

        let partials4 = device.buffer(4 * rows * n * 4)?;
        for (label, nt) in [("f16_n2_s4", 2usize), ("f16_n2_s8", 82), ("f16_n2_ks4", 42)] {
            let dst = if nt == 42 { &partials4 } else { &out };
            for _ in 0..3 {
                let enc = device.encode()?;
                encode_q4_matmul_skinny_f16_nt(
                    &enc,
                    rows,
                    n,
                    k,
                    Some(nt),
                    &x_half,
                    &row_sums,
                    &packed,
                    &scales,
                    &biases,
                    dst,
                )?;
                enc.finish()?;
            }
            if nt == 42 {
                let p_all = partials4.read_f32()?;
                let step = rows * n;
                for idx in [0usize, 1, 7, 31, n - 1, (rows - 1) * n + n - 1] {
                    let got = p_all[idx]
                        + p_all[step + idx]
                        + p_all[2 * step + idx]
                        + p_all[3 * step + idx];
                    let diff = (got - ref_out[idx]).abs();
                    assert!(
                        diff <= 5.0e-3,
                        "{label} parity mismatch at ({n},{k}) idx={idx}: got={got} want={}",
                        ref_out[idx]
                    );
                }
            } else {
                let got = out.read_f32()?;
                for idx in [0usize, 1, 7, 31, n - 1, (rows - 1) * n + n - 1] {
                    let diff = (got[idx] - ref_out[idx]).abs();
                    assert!(
                        diff <= 5.0e-3,
                        "{label} parity mismatch at ({n},{k}) idx={idx}: got={} want={}",
                        got[idx],
                        ref_out[idx]
                    );
                }
            }
            let inst = Arc::new(Instrument::new());
            let iters = if n > 100_000 { 10 } else { 30 };
            for _ in 0..iters {
                inst.label(ForwardKind::DecodeStep, rows);
                attribution::with_setting(
                    Setting {
                        instrument: inst.clone(),
                        split: Split::Off,
                        wait_each: false,
                    },
                    || {
                        let enc = device.encode()?;
                        encode_q4_matmul_skinny_f16_nt(
                            &enc,
                            rows,
                            n,
                            k,
                            Some(nt),
                            &x_half,
                            &row_sums,
                            &packed,
                            &scales,
                            &biases,
                            dst,
                        )?;
                        enc.finish()
                    },
                )?;
            }
            let mut times: Vec<f64> = inst
                .forwards()
                .iter()
                .map(|f| f.gpu_seconds * 1e6)
                .collect();
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_us = times[times.len() / 2];
            let gb = (n as f64) * (k as f64) * 0.5625 / 1e9;
            println!(
                "M={rows} N={n:6} K={k:5} {:10}: median={med_us:7.1} us ({:6.1} GB/s)",
                label,
                gb / (med_us * 1e-6)
            );
        }
        println!("---");
    }
    Ok(())
}
