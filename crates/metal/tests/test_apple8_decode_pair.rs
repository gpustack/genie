//! Apple8 single-token paired Q4 decode projections, two-simdgroup `down_add`,
//! and single-token gated-delta decode parity gates.

mod common;

use common::RawLibrary;
use metal::attribution::KernelFamily;
use metal::identity::GpuFamily::{Apple10, Apple7, Apple8, Apple9, Metal3, Metal4};
use metal::metallib::{FUSED_MLP_METALLIB, KERNEL_METALLIB};
use metal::nn::{
    encode_gdn_step, encode_q4_decode_pair, encode_q4_matmul_row_group, q4_decode_pair_kernel,
    Buffer, Device, GdnStepShape, GpuError, DOWN_ADD_KERNEL, GATE_UP_ACT_KERNEL,
    Q4_DECODE_PAIR_17408_KERNEL, Q4_DECODE_PAIR_5120_KERNEL, Q4_DECODE_PAIR_6144_KERNEL,
    Q4_DECODE_PAIR_KERNELS, Q4_DECODE_PAIR_LANES, Q4_DECODE_PAIR_ROWS_PER_GROUP,
    Q4_DECODE_ROW_PAIR_17408_KERNEL, Q4_DECODE_ROW_PAIR_5120_KERNEL,
    Q4_DECODE_ROW_PAIR_6144_KERNEL, Q4_DECODE_ROW_PAIR_MAX_OUTPUT,
    Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP, Q4_ROW_GROUP_KERNEL, Q4_ROW_KERNEL,
};
use metal::routing::{DeviceFacts, RoutingPlan};

const GOLDEN_GDN: &[u8] = include_bytes!("fixtures/genie-887762b8.metallib");

const MAX_ABS_TOLERANCE: f32 = 1.0e-5;
const FACTORED_MAX_ABS_TOLERANCE: f32 = 1.0e-3;
const FACTORED_MAX_REL_TOLERANCE: f32 = 1.0e-3;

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
                        let value = ((row * 7 + group * 13 + item * 3) % 16) as u32;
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
            let r_hi = (row / 251) as f32;
            for group in 0..groups_per_row {
                let g = group as f32;
                scales.push(bf16(0.008 + r_mod * 0.0002 + r_hi * 0.00001 + g * 0.0003));
                biases.push(bf16((r_mod - 125.0) * 0.0005 - g * 0.0001));
            }
        }
        Ok(Self {
            packed: device.buffer_from_bytes(&packed_bytes)?,
            scales: device.buffer_from_bytes(&bytes_of_u16(&scales))?,
            biases: device.buffer_from_bytes(&bytes_of_u16(&biases))?,
        })
    }
}

struct ParityCheck<'a> {
    reference: &'a [f32],
    candidate: &'a [f32],
    guarded: &'a [f32],
    guard_pad: usize,
}

fn verify_parity_and_guards(check: ParityCheck<'_>) -> Result<f32, String> {
    if check.reference.len() != check.candidate.len() {
        return Err(format!(
            "length mismatch: reference={} candidate={}",
            check.reference.len(),
            check.candidate.len()
        ));
    }
    let expected_guarded = check.candidate.len() + 2 * check.guard_pad;
    if check.guarded.len() != expected_guarded {
        return Err(format!(
            "guarded length mismatch: expected {expected_guarded}, got {}",
            check.guarded.len()
        ));
    }
    let guard_bits = guard().to_bits();
    for (idx, &val) in check.guarded[..check.guard_pad].iter().enumerate() {
        if val.to_bits() != guard_bits {
            return Err(format!(
                "leading guard clobbered at {idx}: {:#010x}",
                val.to_bits()
            ));
        }
    }
    for (idx, &val) in check.guarded[check.guard_pad + check.candidate.len()..]
        .iter()
        .enumerate()
    {
        if val.to_bits() != guard_bits {
            return Err(format!(
                "trailing guard clobbered at {idx}: {:#010x}",
                val.to_bits()
            ));
        }
    }
    let mut max_abs = 0.0f32;
    for (idx, (&exp, &got)) in check.reference.iter().zip(check.candidate).enumerate() {
        if !exp.is_finite() || !got.is_finite() {
            return Err(format!("non-finite output at {idx}: exp={exp} got={got}"));
        }
        let diff = (exp - got).abs();
        max_abs = max_abs.max(diff);
        if exp.to_bits() != got.to_bits() {
            return Err(format!(
                "bit mismatch at row {idx}: expected {:#010x} ({exp}), got {:#010x} ({got}), abs_diff={diff:e}",
                exp.to_bits(),
                got.to_bits()
            ));
        }
        if diff > MAX_ABS_TOLERANCE {
            return Err(format!(
                "tolerance exceeded at row {idx}: abs_diff={diff:e} > {MAX_ABS_TOLERANCE:e}"
            ));
        }
    }
    Ok(max_abs)
}

fn verify_numerical_parity_and_guards(
    check: ParityCheck<'_>,
    abs_tol: f32,
    rel_tol: f32,
) -> Result<(f32, f32), String> {
    if check.reference.len() != check.candidate.len() {
        return Err(format!(
            "length mismatch: reference={} candidate={}",
            check.reference.len(),
            check.candidate.len()
        ));
    }
    let expected_guarded = check.candidate.len() + 2 * check.guard_pad;
    if check.guarded.len() != expected_guarded {
        return Err(format!(
            "guarded length mismatch: expected {expected_guarded}, got {}",
            check.guarded.len()
        ));
    }
    let guard_bits = guard().to_bits();
    for (idx, &val) in check.guarded[..check.guard_pad].iter().enumerate() {
        if val.to_bits() != guard_bits {
            return Err(format!(
                "leading guard clobbered at {idx}: {:#010x}",
                val.to_bits()
            ));
        }
    }
    for (idx, &val) in check.guarded[check.guard_pad + check.candidate.len()..]
        .iter()
        .enumerate()
    {
        if val.to_bits() != guard_bits {
            return Err(format!(
                "trailing guard clobbered at {idx}: {:#010x}",
                val.to_bits()
            ));
        }
    }
    let largest = check
        .reference
        .iter()
        .fold(0.0f32, |m, v| m.max(v.abs()))
        .max(1.0);
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (idx, (&exp, &got)) in check.reference.iter().zip(check.candidate).enumerate() {
        if !exp.is_finite() || !got.is_finite() {
            return Err(format!("non-finite output at {idx}: exp={exp} got={got}"));
        }
        let diff = (exp - got).abs();
        max_abs = max_abs.max(diff);
        if exp.abs() > largest * 1.0e-3 {
            max_rel = max_rel.max(diff / exp.abs());
        }
        let rel = diff / exp.abs().max(1.0);
        if diff > abs_tol && rel > rel_tol {
            return Err(format!(
                "tolerance exceeded at row {idx}: exp={exp} got={got} abs_diff={diff:e} (limit {abs_tol:e}) rel={rel:e} (limit {rel_tol:e})"
            ));
        }
    }
    Ok((max_abs, max_rel))
}

#[test]
fn parity_gate_rejects_one_ulp_drift_and_guard_clobber() {
    let reference = [1.25f32, -0.75, 3.5, 0.125];
    let pad = 4usize;
    let mut guarded = vec![guard(); reference.len() + 2 * pad];
    guarded[pad..pad + reference.len()].copy_from_slice(&reference);
    assert_eq!(
        verify_parity_and_guards(ParityCheck {
            reference: &reference,
            candidate: &guarded[pad..pad + reference.len()],
            guarded: &guarded,
            guard_pad: pad,
        }),
        Ok(0.0)
    );
    assert_eq!(
        verify_numerical_parity_and_guards(
            ParityCheck {
                reference: &reference,
                candidate: &guarded[pad..pad + reference.len()],
                guarded: &guarded,
                guard_pad: pad,
            },
            FACTORED_MAX_ABS_TOLERANCE,
            FACTORED_MAX_REL_TOLERANCE,
        ),
        Ok((0.0, 0.0))
    );

    let mut wrong_ulp = guarded.clone();
    wrong_ulp[pad + 2] = f32::from_bits(reference[2].to_bits() + 1);
    assert!(verify_parity_and_guards(ParityCheck {
        reference: &reference,
        candidate: &wrong_ulp[pad..pad + reference.len()],
        guarded: &wrong_ulp,
        guard_pad: pad,
    })
    .is_err());

    let mut over_tol = guarded.clone();
    over_tol[pad + 2] += 10.0 * FACTORED_MAX_REL_TOLERANCE * reference[2];
    assert!(verify_numerical_parity_and_guards(
        ParityCheck {
            reference: &reference,
            candidate: &over_tol[pad..pad + reference.len()],
            guarded: &over_tol,
            guard_pad: pad,
        },
        FACTORED_MAX_ABS_TOLERANCE,
        FACTORED_MAX_REL_TOLERANCE,
    )
    .is_err());

    let mut clobbered_tail = guarded.clone();
    clobbered_tail[pad + reference.len()] = 0.0;
    assert!(verify_parity_and_guards(ParityCheck {
        reference: &reference,
        candidate: &clobbered_tail[pad..pad + reference.len()],
        guarded: &clobbered_tail,
        guard_pad: pad,
    })
    .is_err());
    assert!(verify_numerical_parity_and_guards(
        ParityCheck {
            reference: &reference,
            candidate: &clobbered_tail[pad..pad + reference.len()],
            guarded: &clobbered_tail,
            guard_pad: pad,
        },
        FACTORED_MAX_ABS_TOLERANCE,
        FACTORED_MAX_REL_TOLERANCE,
    )
    .is_err());
}

#[test]
fn routing_and_attribution_cover_apple8_paired_decode_kernels() {
    for &kernel in Q4_DECODE_PAIR_KERNELS {
        assert_eq!(
            KernelFamily::classify(kernel),
            KernelFamily::Matmul,
            "kernel {kernel} must attribute to Matmul"
        );
    }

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
            assert_eq!(
                plan.supports_q4_decode_pair(),
                matches!(arch, Some(Apple8 | Apple10)) && metal == Some(Metal4)
            );
        }
    }

    // Narrow projections (O <= 256) select the 1-row-per-simdgroup paired kernel.
    for out in [1usize, 3, 48, 50, Q4_DECODE_ROW_PAIR_MAX_OUTPUT] {
        assert_eq!(
            q4_decode_pair_kernel(1, out, 5120),
            Some((
                Q4_DECODE_ROW_PAIR_5120_KERNEL,
                Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP
            ))
        );
        assert_eq!(
            q4_decode_pair_kernel(1, out, 6144),
            Some((
                Q4_DECODE_ROW_PAIR_6144_KERNEL,
                Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP
            ))
        );
        assert_eq!(
            q4_decode_pair_kernel(1, out, 17408),
            Some((
                Q4_DECODE_ROW_PAIR_17408_KERNEL,
                Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP
            ))
        );
    }

    // Wide projections (O > 256, including untied LM head O = 248320) select the
    // 4-row-per-simdgroup paired kernel.
    for out in [
        257usize, 1024, 1025, 5120, 6144, 10240, 12288, 17408, 248320,
    ] {
        assert_eq!(
            q4_decode_pair_kernel(1, out, 5120),
            Some((Q4_DECODE_PAIR_5120_KERNEL, Q4_DECODE_PAIR_ROWS_PER_GROUP))
        );
        assert_eq!(
            q4_decode_pair_kernel(1, out, 6144),
            Some((Q4_DECODE_PAIR_6144_KERNEL, Q4_DECODE_PAIR_ROWS_PER_GROUP))
        );
        assert_eq!(
            q4_decode_pair_kernel(1, out, 17408),
            Some((Q4_DECODE_PAIR_17408_KERNEL, Q4_DECODE_PAIR_ROWS_PER_GROUP))
        );
    }

    // Multi-token decode, zero dimensions, and unspecialized K stay on row_group.
    assert_eq!(q4_decode_pair_kernel(0, 1024, 5120), None);
    assert_eq!(q4_decode_pair_kernel(2, 1024, 5120), None);
    assert_eq!(q4_decode_pair_kernel(8, 17408, 5120), None);
    assert_eq!(q4_decode_pair_kernel(1, 0, 5120), None);
    assert_eq!(q4_decode_pair_kernel(1, 1024, 256), None);
    assert_eq!(q4_decode_pair_kernel(1, 1024, 4096), None);
}

#[test]
fn paired_q4_decode_kernels_match_row_group_bit_for_bit_across_shapes() -> Result<(), GpuError> {
    // Opening with Q4_ROW_GROUP_KERNEL alone verifies Device::open also compiles
    // the paired decode fallbacks automatically.
    let device = Device::open(&[Q4_ROW_KERNEL, Q4_ROW_GROUP_KERNEL])?;
    let guard_pad = 16usize;

    let widths = [
        (
            5120usize,
            Q4_DECODE_PAIR_5120_KERNEL,
            Q4_DECODE_ROW_PAIR_5120_KERNEL,
        ),
        (
            6144usize,
            Q4_DECODE_PAIR_6144_KERNEL,
            Q4_DECODE_ROW_PAIR_6144_KERNEL,
        ),
        (
            17408usize,
            Q4_DECODE_PAIR_17408_KERNEL,
            Q4_DECODE_ROW_PAIR_17408_KERNEL,
        ),
    ];
    let outputs = [
        1usize, 3, 4, 5, 7, 8, 9, 48, 50, 256, 257, 1024, 1025, 5120, 6144, 10240, 12288, 17408,
    ];

    for (in_features, pair_kernel, row_pair_kernel) in widths {
        let max_out = *outputs.iter().max().expect("non-empty outputs");
        let shared = Weight::build(&device, max_out, in_features)?;
        let activation = values(in_features, 101 + in_features as u64);
        let x = device.buffer_from_bytes(&bytes_of_f32(&activation))?;

        for out_features in outputs {
            let packed =
                device.buffer_view(&shared.packed, 0, out_features * (in_features / 8) * 4)?;
            let scales =
                device.buffer_view(&shared.scales, 0, out_features * (in_features / 64) * 2)?;
            let biases =
                device.buffer_view(&shared.biases, 0, out_features * (in_features / 64) * 2)?;

            let ref_out = device.buffer(out_features * 4)?;
            let enc = device.encode()?;
            encode_q4_matmul_row_group(
                &enc,
                1,
                out_features,
                in_features,
                &x,
                &packed,
                &scales,
                &biases,
                &ref_out,
            )?;
            enc.finish()?;
            let reference = ref_out.read_f32()?;

            for (kernel, rows_per_group) in [
                (pair_kernel, Q4_DECODE_PAIR_ROWS_PER_GROUP),
                (row_pair_kernel, Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP),
            ] {
                let initial = vec![guard(); out_features + 2 * guard_pad];
                let guarded_buf = device.buffer_from_bytes(&bytes_of_f32(&initial))?;
                let out_view = device.buffer_view(&guarded_buf, guard_pad * 4, out_features * 4)?;

                let enc = device.encode()?;
                encode_q4_decode_pair(
                    &enc,
                    kernel,
                    rows_per_group,
                    1,
                    out_features,
                    in_features,
                    &x,
                    &packed,
                    &scales,
                    &biases,
                    &out_view,
                )?;
                enc.finish()?;

                let guarded = guarded_buf.read_f32()?;
                let candidate = &guarded[guard_pad..guard_pad + out_features];
                let (max_abs, max_rel) = verify_numerical_parity_and_guards(
                    ParityCheck {
                        reference: &reference,
                        candidate,
                        guarded: &guarded,
                        guard_pad,
                    },
                    FACTORED_MAX_ABS_TOLERANCE,
                    FACTORED_MAX_REL_TOLERANCE,
                )
                .unwrap_or_else(|err| {
                    panic!("{kernel} at O={out_features}, K={in_features} failed parity: {err}")
                });
                if out_features == max_out {
                    println!(
                        "{kernel} O={out_features} K={in_features}: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}"
                    );
                }
            }
        }
    }

    // Untied vocabulary projection shape (O = 248320, K = 5120).
    let (vocab_out, vocab_in) = (248_320usize, 5_120usize);
    let vocab_weight = Weight::build(&device, vocab_out, vocab_in)?;
    let vocab_act = values(vocab_in, 709);
    let vocab_x = device.buffer_from_bytes(&bytes_of_f32(&vocab_act))?;
    let vocab_ref_buf = device.buffer(vocab_out * 4)?;
    let enc = device.encode()?;
    encode_q4_matmul_row_group(
        &enc,
        1,
        vocab_out,
        vocab_in,
        &vocab_x,
        &vocab_weight.packed,
        &vocab_weight.scales,
        &vocab_weight.biases,
        &vocab_ref_buf,
    )?;
    enc.finish()?;
    let vocab_ref = vocab_ref_buf.read_f32()?;

    let vocab_init = vec![guard(); vocab_out + 2 * guard_pad];
    let vocab_guarded_buf = device.buffer_from_bytes(&bytes_of_f32(&vocab_init))?;
    let vocab_view = device.buffer_view(&vocab_guarded_buf, guard_pad * 4, vocab_out * 4)?;
    let enc = device.encode()?;
    encode_q4_decode_pair(
        &enc,
        Q4_DECODE_PAIR_5120_KERNEL,
        Q4_DECODE_PAIR_ROWS_PER_GROUP,
        1,
        vocab_out,
        vocab_in,
        &vocab_x,
        &vocab_weight.packed,
        &vocab_weight.scales,
        &vocab_weight.biases,
        &vocab_view,
    )?;
    enc.finish()?;
    let vocab_guarded = vocab_guarded_buf.read_f32()?;
    let (vocab_abs, vocab_rel) = verify_numerical_parity_and_guards(
        ParityCheck {
            reference: &vocab_ref,
            candidate: &vocab_guarded[guard_pad..guard_pad + vocab_out],
            guarded: &vocab_guarded,
            guard_pad,
        },
        FACTORED_MAX_ABS_TOLERANCE,
        FACTORED_MAX_REL_TOLERANCE,
    )
    .unwrap_or_else(|err| panic!("untied lm_head 248320x5120 parity failed: {err}"));
    println!("untied lm_head 248320x5120: max_abs={vocab_abs:.3e}, max_rel={vocab_rel:.3e}");

    // Edge nibble values (all-0, all-15, alternating 0/15, single hot nibble per position 0..7,
    // zero scales, zero biases, negative biases) across tail rows.
    let edge_in = 5120usize;
    let edge_out = 19usize; // exercises full 4-row groups + 3-row tail group
    let words_per_row = edge_in / 8;
    let groups_per_row = edge_in / 64;
    let mut edge_words = vec![0u32; edge_out * words_per_row];
    let mut edge_scales = vec![0u16; edge_out * groups_per_row];
    let mut edge_biases = vec![0u16; edge_out * groups_per_row];
    for row in 0..edge_out {
        for g in 0..groups_per_row {
            let (s_val, b_val) = match row % 5 {
                0 => (0.0f32, 0.0f32),
                1 => (0.125f32, 0.0f32),
                2 => (0.0f32, -0.25f32),
                3 => (0.0625f32, -0.46875f32), // zero-centered around nibble 7.5
                _ => (0.03125f32, 0.125f32),
            };
            edge_scales[row * groups_per_row + g] = bf16(s_val);
            edge_biases[row * groups_per_row + g] = bf16(b_val);
            for w in 0..8usize {
                let word = match row % 6 {
                    0 => 0x0000_0000u32,
                    1 => 0xFFFF_FFFFu32,
                    2 => 0xF0F0_F0F0u32,
                    3 => 0x0F0F_0F0Fu32,
                    4 => 15u32 << (((row + g + w) % 8) * 4),
                    _ => 0xfedc_ba98u32 ^ ((w as u32) * 0x1111_1111u32),
                };
                edge_words[row * words_per_row + g * 8 + w] = word;
            }
        }
    }
    let edge_packed = device.buffer_from_bytes(&bytes_of_u32(&edge_words))?;
    let edge_s_buf = device.buffer_from_bytes(&bytes_of_u16(&edge_scales))?;
    let edge_b_buf = device.buffer_from_bytes(&bytes_of_u16(&edge_biases))?;
    let edge_ref_buf = device.buffer(edge_out * 4)?;
    let enc = device.encode()?;
    encode_q4_matmul_row_group(
        &enc,
        1,
        edge_out,
        edge_in,
        &vocab_x,
        &edge_packed,
        &edge_s_buf,
        &edge_b_buf,
        &edge_ref_buf,
    )?;
    enc.finish()?;
    let edge_ref = edge_ref_buf.read_f32()?;
    for (kernel, rows_per_group) in [
        (Q4_DECODE_PAIR_5120_KERNEL, Q4_DECODE_PAIR_ROWS_PER_GROUP),
        (
            Q4_DECODE_ROW_PAIR_5120_KERNEL,
            Q4_DECODE_ROW_PAIR_ROWS_PER_GROUP,
        ),
    ] {
        let edge_init = vec![guard(); edge_out + 2 * guard_pad];
        let edge_guarded_buf = device.buffer_from_bytes(&bytes_of_f32(&edge_init))?;
        let edge_view = device.buffer_view(&edge_guarded_buf, guard_pad * 4, edge_out * 4)?;
        let enc = device.encode()?;
        encode_q4_decode_pair(
            &enc,
            kernel,
            rows_per_group,
            1,
            edge_out,
            edge_in,
            &vocab_x,
            &edge_packed,
            &edge_s_buf,
            &edge_b_buf,
            &edge_view,
        )?;
        enc.finish()?;
        let edge_guarded = edge_guarded_buf.read_f32()?;
        let (e_abs, e_rel) = verify_numerical_parity_and_guards(
            ParityCheck {
                reference: &edge_ref,
                candidate: &edge_guarded[guard_pad..guard_pad + edge_out],
                guarded: &edge_guarded,
                guard_pad,
            },
            FACTORED_MAX_ABS_TOLERANCE,
            FACTORED_MAX_REL_TOLERANCE,
        )
        .unwrap_or_else(|err| panic!("{kernel} edge-value parity failed: {err}"));
        println!("{kernel} edge-values O={edge_out} K={edge_in}: max_abs={e_abs:.3e}, max_rel={e_rel:.3e}");
    }

    Ok(())
}

#[test]
fn paired_q4_decode_refuses_invalid_tokens_widths_and_bindings() -> Result<(), GpuError> {
    let device = Device::open(&[Q4_ROW_KERNEL, Q4_ROW_GROUP_KERNEL])?;
    let weight = Weight::build(&device, 64, 5120)?;
    let x = device.buffer_from_bytes(&bytes_of_f32(&values(2 * 5120, 37)))?;
    let out = device.buffer(2 * 64 * 4)?;

    for bad_tokens in [0usize, 2] {
        let enc = device.encode()?;
        let res = encode_q4_decode_pair(
            &enc,
            Q4_DECODE_PAIR_5120_KERNEL,
            Q4_DECODE_PAIR_ROWS_PER_GROUP,
            bad_tokens,
            64,
            5120,
            &x,
            &weight.packed,
            &weight.scales,
            &weight.biases,
            &out,
        );
        enc.finish()?;
        assert!(res.is_err(), "tokens={bad_tokens} must be refused");
    }

    // Mismatched kernel vs in_features must be refused before encoding.
    let enc = device.encode()?;
    let mismatch = encode_q4_decode_pair(
        &enc,
        Q4_DECODE_PAIR_6144_KERNEL,
        Q4_DECODE_PAIR_ROWS_PER_GROUP,
        1,
        64,
        5120,
        &x,
        &weight.packed,
        &weight.scales,
        &weight.biases,
        &out,
    );
    enc.finish()?;
    assert!(mismatch.is_err(), "mismatched kernel width must be refused");

    // Misaligned activation buffer view (4-byte offset instead of 16-byte) must be refused.
    let unaligned_x = device.buffer_view(&x, 4, 5120 * 4)?;
    let enc = device.encode()?;
    let unaligned = encode_q4_decode_pair(
        &enc,
        Q4_DECODE_PAIR_5120_KERNEL,
        Q4_DECODE_PAIR_ROWS_PER_GROUP,
        1,
        64,
        5120,
        &unaligned_x,
        &weight.packed,
        &weight.scales,
        &weight.biases,
        &out,
    );
    enc.finish()?;
    assert!(
        unaligned.is_err(),
        "unaligned activation view must be refused"
    );

    assert_eq!(Q4_DECODE_PAIR_LANES, 64);
    Ok(())
}

#[test]
fn apple8_mlp_two_simdgroup_down_add_matches_reference_bit_for_bit() -> Result<(), GpuError> {
    let device = Device::open(&[Q4_ROW_KERNEL, Q4_ROW_GROUP_KERNEL, "swiglu_mul", "add"])?;
    let gate_up_lib = RawLibrary::open(FUSED_MLP_METALLIB, GATE_UP_ACT_KERNEL);
    let down_lib = RawLibrary::open(FUSED_MLP_METALLIB, DOWN_ADD_KERNEL);

    let (hidden, intermediate) = (5120usize, 17408usize);
    let gate = Weight::build(&device, intermediate, hidden)?;
    let up = Weight::build(&device, intermediate, hidden)?;
    let down = Weight::build(&device, hidden, intermediate)?;

    let normed_vals = values(hidden, 311);
    let residual_vals = values(hidden, 317);
    let normed = device.buffer_from_bytes(&bytes_of_f32(&normed_vals))?;

    // Reference: q4_matmul_row_group(gate) + q4_matmul_row_group(up) -> swiglu_mul -> q4_matmul_row_group(down) -> add.
    let ref_gate = device.buffer(intermediate * 4)?;
    let ref_up = device.buffer(intermediate * 4)?;
    let ref_act = device.buffer(intermediate * 4)?;
    let ref_proj = device.buffer(hidden * 4)?;
    let ref_x = device.buffer_from_bytes(&bytes_of_f32(&residual_vals))?;
    let enc = device.encode()?;
    encode_q4_matmul_row_group(
        &enc,
        1,
        intermediate,
        hidden,
        &normed,
        &gate.packed,
        &gate.scales,
        &gate.biases,
        &ref_gate,
    )?;
    encode_q4_matmul_row_group(
        &enc,
        1,
        intermediate,
        hidden,
        &normed,
        &up.packed,
        &up.scales,
        &up.biases,
        &ref_up,
    )?;
    enc.bind(0, &ref_gate);
    enc.bind(1, &ref_up);
    enc.bind(2, &ref_act);
    enc.dispatch("swiglu_mul", intermediate, 1, 1)?;
    encode_q4_matmul_row_group(
        &enc,
        1,
        hidden,
        intermediate,
        &ref_act,
        &down.packed,
        &down.scales,
        &down.biases,
        &ref_proj,
    )?;
    enc.bind(0, &ref_x);
    enc.bind(1, &ref_proj);
    enc.bind(2, &ref_x);
    enc.dispatch("add", hidden, 1, 1)?;
    enc.finish()?;
    let expected_act = ref_act.read_f32()?;
    let expected_final = ref_x.read_f32()?;

    // Candidate: FUSED_MLP_METALLIB gate_up_act (intermediate / 4 x 64) + down_add (hidden / 8 x 64).
    let guard_pad = 16usize;
    let act_init = vec![guard(); intermediate + 2 * guard_pad];
    let act_guarded = device.buffer_from_bytes(&bytes_of_f32(&act_init))?;
    let mut x_init = vec![guard(); hidden + 2 * guard_pad];
    x_init[guard_pad..guard_pad + hidden].copy_from_slice(&residual_vals);
    let x_guarded = device.buffer_from_bytes(&bytes_of_f32(&x_init))?;

    gate_up_lib.dispatch_threadgroups(
        &[
            (&normed, 0),
            (&gate.packed, 0),
            (&gate.scales, 0),
            (&gate.biases, 0),
            (&up.packed, 0),
            (&up.scales, 0),
            (&up.biases, 0),
            (&act_guarded, guard_pad * 4),
        ],
        &[],
        intermediate / 4,
        1,
        64,
    );
    down_lib.dispatch_threadgroups(
        &[
            (&act_guarded, guard_pad * 4),
            (&down.packed, 0),
            (&down.scales, 0),
            (&down.biases, 0),
            (&x_guarded, guard_pad * 4),
        ],
        &[],
        hidden / 8,
        1,
        64,
    );

    let got_act = act_guarded.read_f32()?;
    let (act_abs, act_rel) = verify_numerical_parity_and_guards(
        ParityCheck {
            reference: &expected_act,
            candidate: &got_act[guard_pad..guard_pad + intermediate],
            guarded: &got_act,
            guard_pad,
        },
        FACTORED_MAX_ABS_TOLERANCE,
        FACTORED_MAX_REL_TOLERANCE,
    )
    .unwrap_or_else(|err| panic!("gate_up_act parity failed: {err}"));
    println!("gate_up_act 17408x5120: max_abs={act_abs:.3e}, max_rel={act_rel:.3e}");

    let got_final = x_guarded.read_f32()?;
    let (down_abs, down_rel) = verify_numerical_parity_and_guards(
        ParityCheck {
            reference: &expected_final,
            candidate: &got_final[guard_pad..guard_pad + hidden],
            guarded: &got_final,
            guard_pad,
        },
        FACTORED_MAX_ABS_TOLERANCE,
        FACTORED_MAX_REL_TOLERANCE,
    )
    .unwrap_or_else(|err| panic!("2-simdgroup down_add parity failed: {err}"));
    println!("down_add (640x64) 5120x17408: max_abs={down_abs:.3e}, max_rel={down_rel:.3e}");

    // Also verify 1-simdgroup 1280x32 dispatch geometry on `down_add` produces bit-identical output.
    let mut x_init_32 = vec![guard(); hidden + 2 * guard_pad];
    x_init_32[guard_pad..guard_pad + hidden].copy_from_slice(&residual_vals);
    let x_guarded_32 = device.buffer_from_bytes(&bytes_of_f32(&x_init_32))?;
    down_lib.dispatch_threadgroups(
        &[
            (&act_guarded, guard_pad * 4),
            (&down.packed, 0),
            (&down.scales, 0),
            (&down.biases, 0),
            (&x_guarded_32, guard_pad * 4),
        ],
        &[],
        hidden / 4,
        1,
        32,
    );
    let got_final_32 = x_guarded_32.read_f32()?;
    verify_parity_and_guards(ParityCheck {
        reference: &got_final[guard_pad..guard_pad + hidden],
        candidate: &got_final_32[guard_pad..guard_pad + hidden],
        guarded: &got_final_32,
        guard_pad,
    })
    .unwrap_or_else(|err| {
        panic!("1-simdgroup (1280x32) vs 2-simdgroup (640x64) down_add mismatch: {err}")
    });

    Ok(())
}

#[test]
fn gdn_single_token_decode_paths_match_serial_and_frozen_bit_for_bit() -> Result<(), GpuError> {
    let device = Device::open(&["normalize_qk", "gdn_norm_gate", "gdn_step"])?;

    // 1. normalize_qk: parallel Q/K warp (threads.y = 2 * k_heads) vs per-head (k_heads)
    //    and serial (1) on a full [1, q | k | v] conv_out buffer, plus odd key_dim=18 fallback.
    for (k_heads, key_dim, value_total) in [(16usize, 128usize, 6144usize), (4, 18, 72)] {
        let key_total = k_heads * key_dim;
        let conv_dim = 2 * key_total + value_total;
        let initial = values(conv_dim, 503 + key_dim as u64);

        let run_norm_qk = |grid_y: usize| -> Result<Vec<f32>, GpuError> {
            let buf = device.buffer_from_bytes(&bytes_of_f32(&initial))?;
            let enc = device.encode()?;
            enc.bind(0, &buf);
            enc.bind_at(1, &buf, key_total * 4);
            enc.set_u32x4(2, [1, k_heads as u32, key_dim as u32, conv_dim as u32]);
            enc.set_f32x2(3, [(key_dim as f32).powf(-0.5), 1.0e-6]);
            enc.dispatch("normalize_qk", 1, grid_y, 1)?;
            enc.finish()?;
            buf.read_f32()
        };

        let serial = run_norm_qk(1)?;
        let per_head = run_norm_qk(k_heads)?;
        let parallel_qk = run_norm_qk(2 * k_heads)?;
        for (idx, ((&s, &h), &p)) in serial.iter().zip(&per_head).zip(&parallel_qk).enumerate() {
            assert_eq!(
                s.to_bits(),
                h.to_bits(),
                "normalize_qk per-head mismatch at {idx} (key_dim={key_dim})"
            );
            assert_eq!(
                s.to_bits(),
                p.to_bits(),
                "normalize_qk parallel-QK mismatch at {idx} (key_dim={key_dim})"
            );
        }
        // Trailing V slice inside conv_out must be completely untouched.
        for (idx, (&orig, &after)) in initial[2 * key_total..]
            .iter()
            .zip(&parallel_qk[2 * key_total..])
            .enumerate()
        {
            assert_eq!(
                orig.to_bits(),
                after.to_bits(),
                "normalize_qk touched v slice at {idx}"
            );
        }
    }

    // 2. gdn_norm_gate: aligned float4 path (value_dim=128) and scalar fallback (value_dim=18).
    for (heads, value_dim) in [(48usize, 128usize), (4, 18)] {
        let width = heads * value_dim;
        let x = values(width, 601 + value_dim as u64);
        let gate = values(width, 607 + value_dim as u64);
        let weight = values(value_dim, 613 + value_dim as u64);

        let run_gate = |grid_y: usize| -> Result<Vec<f32>, GpuError> {
            let xb = device.buffer_from_bytes(&bytes_of_f32(&x))?;
            let gb = device.buffer_from_bytes(&bytes_of_f32(&gate))?;
            let wb = device.buffer_from_bytes(&bytes_of_f32(&weight))?;
            let ob = device.buffer(width * 4)?;
            let enc = device.encode()?;
            enc.bind(0, &xb);
            enc.bind(1, &gb);
            enc.bind(2, &wb);
            enc.bind(3, &ob);
            enc.set_u32x3(4, [1, heads as u32, value_dim as u32]);
            enc.set_f32(5, 1.0e-6);
            enc.dispatch("gdn_norm_gate", 1, grid_y, 1)?;
            enc.finish()?;
            ob.read_f32()
        };

        let serial = run_gate(1)?;
        let per_head = run_gate(heads)?;
        for (idx, (&s, &p)) in serial.iter().zip(&per_head).enumerate() {
            assert_eq!(
                s.to_bits(),
                p.to_bits(),
                "gdn_norm_gate mismatch at {idx} (value_dim={value_dim})"
            );
        }
    }

    // 3. gdn_step single-token decode (tokens=1, 48 value heads, 128x128 FP32 state)
    //    against frozen 887762b8 metallib, plus GPU timing diagnostic.
    let (tokens, value_heads, value_dim, state_width, key_heads) = (1usize, 48, 128, 128, 16);
    let shape = GdnStepShape::new(
        tokens,
        value_heads,
        value_dim,
        state_width,
        key_heads,
        key_heads * state_width,
    )?;
    let state_rows = shape.rows();
    let out_width = value_heads * value_dim;
    let conv_vals = values(2 * key_heads * state_width + out_width, 701);
    let g_vals = values(value_heads, 709);
    let beta_vals = values(value_heads, 719);
    let state_init = values(state_rows * state_width, 727);

    let mut guarded_state_init = vec![guard(); (state_rows + 2) * state_width];
    guarded_state_init[state_width..state_width + state_init.len()].copy_from_slice(&state_init);
    let guarded_out_init = vec![guard(); 3 * out_width];

    let committed_state = device.buffer_from_bytes(&bytes_of_f32(&guarded_state_init))?;
    let committed_state_view = committed_state.f32_rows(1, state_rows, state_width)?;
    let committed_out = device.buffer_from_bytes(&bytes_of_f32(&guarded_out_init))?;
    let committed_out_view = committed_out.f32_rows(1, 1, out_width)?;
    let conv_buf = device.buffer_from_bytes(&bytes_of_f32(&conv_vals))?;
    let g_buf = device.buffer_from_bytes(&bytes_of_f32(&g_vals))?;
    let beta_buf = device.buffer_from_bytes(&bytes_of_f32(&beta_vals))?;

    let enc = device.encode()?;
    encode_gdn_step(
        &enc,
        shape,
        &conv_buf,
        &g_buf,
        &beta_buf,
        &committed_state_view,
        &committed_out_view,
    )?;
    enc.finish()?;

    let golden = RawLibrary::open(GOLDEN_GDN, "gdn_step");
    let frozen_state = device.buffer_from_bytes(&bytes_of_f32(&guarded_state_init))?;
    let frozen_out = device.buffer_from_bytes(&bytes_of_f32(&guarded_out_init))?;
    let args = [
        (5usize, bytes_of_u32(&shape.config())),
        (6usize, bytes_of_u32(&shape.config2())),
    ];
    golden.dispatch_threadgroups(
        &[
            (&conv_buf, 0),
            (&g_buf, 0),
            (&beta_buf, 0),
            (&frozen_state, state_width * 4),
            (&frozen_out, out_width * 4),
        ],
        &args,
        state_rows,
        1,
        metal::nn::GDN_LANES,
    );

    let got_state = committed_state.read_f32()?;
    let exp_state = frozen_state.read_f32()?;
    verify_parity_and_guards(ParityCheck {
        reference: &exp_state[state_width..state_width + state_rows * state_width],
        candidate: &got_state[state_width..state_width + state_rows * state_width],
        guarded: &got_state,
        guard_pad: state_width,
    })
    .unwrap_or_else(|err| panic!("gdn_step tokens=1 FP32 state parity failed: {err}"));

    let got_out = committed_out.read_f32()?;
    let exp_out = frozen_out.read_f32()?;
    verify_parity_and_guards(ParityCheck {
        reference: &exp_out[out_width..2 * out_width],
        candidate: &got_out[out_width..2 * out_width],
        guarded: &got_out,
        guard_pad: out_width,
    })
    .unwrap_or_else(|err| panic!("gdn_step tokens=1 output parity failed: {err}"));

    // Quick timing diagnostic comparing committed tokens=1 vs frozen 887762b8.
    let committed_raw = RawLibrary::open(KERNEL_METALLIB, "gdn_step");
    let mut new_times = Vec::with_capacity(20);
    let mut old_times = Vec::with_capacity(20);
    for rep in 0..21 {
        let t_new = committed_raw.dispatch_threadgroups(
            &[
                (&conv_buf, 0),
                (&g_buf, 0),
                (&beta_buf, 0),
                (&committed_state, state_width * 4),
                (&committed_out, out_width * 4),
            ],
            &args,
            state_rows,
            1,
            metal::nn::GDN_LANES,
        );
        let t_old = golden.dispatch_threadgroups(
            &[
                (&conv_buf, 0),
                (&g_buf, 0),
                (&beta_buf, 0),
                (&frozen_state, state_width * 4),
                (&frozen_out, out_width * 4),
            ],
            &args,
            state_rows,
            1,
            metal::nn::GDN_LANES,
        );
        if rep > 0 {
            new_times.push(t_new.0);
            old_times.push(t_old.0);
        }
    }
    new_times.sort_by(|a, b| a.total_cmp(b));
    old_times.sort_by(|a, b| a.total_cmp(b));
    println!(
        "gdn_step tokens=1 median: frozen={:.3} us, committed={:.3} us ({:.2}x)",
        old_times[10] * 1e6,
        new_times[10] * 1e6,
        old_times[10] / new_times[10]
    );

    Ok(())
}
