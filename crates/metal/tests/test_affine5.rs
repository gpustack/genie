//! Device verification, negative controls, and microbenchmarks for affine
//! 5-bit group-64 (`Q5G64`) Metal kernels (`nn_linear_q5.metal`).
//!
//! Covers all four kernels against an independent CPU `f64` reference matching
//! `mlx.core.quantize(..., group_size=64, bits=5, mode="affine")` bit-for-bit:
//! - `q5_matmul_row` (FP32 output)
//! - `q5_matmul_row_bf16` (BF16 output)
//! - `q5_matmul_mma` (`BK = 64` `simdgroup_half8x8` MMA, FP32 output)
//! - `q5_matmul_mma_bf16` (`BK = 64` `simdgroup_half8x8` MMA, BF16 output)

use std::time::Instant;

use metal::metallib::{kernel_serves_family, Q5_KERNEL_FUNCTIONS, Q5_KERNEL_STEM};
use metal::nn::{Buffer, Device, GpuError};

const Q5_GROUP: usize = 64;
const Q5_WORDS_PER_GROUP: usize = 10;
const Q5_ROW_SIMDGROUPS: usize = 4;
const Q5_ROW_TILE: usize = 8;
const Q5_NARROW_SPLIT_OUT_MAX: usize = 256;
const Q5_NARROW_SPLIT_IN_MIN: usize = 256;
const Q5_MMA_BM: usize = 64;
const Q5_MMA_BN: usize = 64;

/// Relative/scaled tolerance for FP32 `q5_matmul_row` against FP64 reference.
const ROW_F32_TOL_REL: f32 = 1.0e-3;
const ROW_F32_TOL_ABS_SCALE: f32 = 1.0e-3;

/// Tolerance for BF16 output (`7`-bit mantissa => `2^-8 ≈ 3.9e-3` rounding).
const ROW_BF16_TOL_REL: f32 = 1.0e-2;
const ROW_BF16_TOL_ABS_SCALE: f32 = 1.0e-2;

/// Scale-free tolerance for FP16-operand `q5_matmul_mma` against FP64 reference.
const MMA_F32_TOL_SCALED: f32 = 2.0e-3;

/// Scale-free tolerance for FP16-operand, BF16-output `q5_matmul_mma_bf16`.
const MMA_BF16_TOL_SCALED: f32 = 1.0e-2;

/// Pack 5-bit unsigned integers (`0..32`, length divisible by `64`) into
/// little-endian `u32` words matching `tools/convert/convert/quantize.py` and
/// `mlx.core.quantize(..., bits=5)` bit-for-bit.
///
/// Every 8 values `(q0..q7)` occupy 5 bytes:
/// - `b0 = q0 | ((q1 & 0x07) << 5)`
/// - `b1 = (q1 >> 3) | (q2 << 2) | ((q3 & 0x01) << 7)`
/// - `b2 = (q3 >> 1) | ((q4 & 0x0F) << 4)`
/// - `b3 = (q4 >> 4) | (q5 << 1) | ((q6 & 0x03) << 6)`
/// - `b4 = (q6 >> 2) | (q7 << 3)`
fn pack_q5_words(values: &[u8]) -> Vec<u32> {
    assert_eq!(
        values.len() % Q5_GROUP,
        0,
        "Q5 row length must be divisible by 64"
    );
    let mut bytes = Vec::with_capacity(values.len() * 5 / 8);
    for chunk in values.as_chunks::<8>().0 {
        let q0 = chunk[0] & 0x1F;
        let q1 = chunk[1] & 0x1F;
        let q2 = chunk[2] & 0x1F;
        let q3 = chunk[3] & 0x1F;
        let q4 = chunk[4] & 0x1F;
        let q5 = chunk[5] & 0x1F;
        let q6 = chunk[6] & 0x1F;
        let q7 = chunk[7] & 0x1F;
        bytes.push(q0 | ((q1 & 0x07) << 5));
        bytes.push((q1 >> 3) | (q2 << 2) | ((q3 & 0x01) << 7));
        bytes.push((q3 >> 1) | ((q4 & 0x0F) << 4));
        bytes.push((q4 >> 4) | (q5 << 1) | ((q6 & 0x03) << 6));
        bytes.push((q6 >> 2) | (q7 << 3));
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

/// Unpack little-endian `u32` words back into 5-bit unsigned integers (`0..32`).
fn unpack_q5_words(words: &[u32], in_features: usize) -> Vec<u8> {
    assert_eq!(in_features % Q5_GROUP, 0);
    assert_eq!(words.len(), (in_features / Q5_GROUP) * Q5_WORDS_PER_GROUP);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut out = Vec::with_capacity(in_features);
    for chunk in bytes.as_chunks::<5>().0 {
        let b0 = chunk[0];
        let b1 = chunk[1];
        let b2 = chunk[2];
        let b3 = chunk[3];
        let b4 = chunk[4];
        out.push(b0 & 0x1F);
        out.push(((b0 >> 5) & 0x07) | ((b1 & 0x03) << 3));
        out.push((b1 >> 2) & 0x1F);
        out.push(((b1 >> 7) & 0x01) | ((b2 & 0x0F) << 1));
        out.push(((b2 >> 4) & 0x0F) | ((b3 & 0x01) << 4));
        out.push((b3 >> 1) & 0x1F);
        out.push(((b3 >> 6) & 0x03) | ((b4 & 0x07) << 2));
        out.push((b4 >> 3) & 0x1F);
    }
    out
}

fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn bf16_to_f64(bits: u16) -> f64 {
    bf16_to_f32(bits) as f64
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u16_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_bf16_as_f32(buf: &Buffer) -> Vec<f32> {
    let raw = buf.read_bytes();
    assert_eq!(raw.len() % 2, 0);
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
        .collect()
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

struct Q5WeightFixture {
    out_features: usize,
    in_features: usize,
    quants: Vec<u8>,
    packed_words: Vec<u32>,
    scales: Vec<u16>,
    biases: Vec<u16>,
}

impl Q5WeightFixture {
    fn generate(out_features: usize, in_features: usize, seed: u64) -> Self {
        assert_eq!(in_features % Q5_GROUP, 0);
        let groups = in_features / Q5_GROUP;
        let words_per_row = groups * Q5_WORDS_PER_GROUP;
        let mut quants = Vec::with_capacity(out_features * in_features);
        let mut packed_words = Vec::with_capacity(out_features * words_per_row);
        let mut scales = Vec::with_capacity(out_features * groups);
        let mut biases = Vec::with_capacity(out_features * groups);

        let mut state = seed | 1;
        let mut next_u32 = || -> u32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 32) as u32
        };

        for row in 0..out_features {
            let mut row_q = Vec::with_capacity(in_features);
            for g in 0..groups {
                // Non-zero scales and non-zero signed biases to exercise both
                // `scale * dot(x, q)` and `bias * sum(x)` terms thoroughly.
                let s_unit = ((next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
                let b_unit = ((next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
                let scale = 0.005 + s_unit * 0.04;
                let bias = (b_unit * 2.0 - 1.0) * 0.45;
                scales.push(f32_to_bf16_rne(scale));
                biases.push(f32_to_bf16_rne(bias));
                for k in 0..Q5_GROUP {
                    let q = (((next_u32() >> 19) as usize + row * 7 + g * 13 + k) & 0x1F) as u8;
                    row_q.push(q);
                }
            }
            let row_words = pack_q5_words(&row_q);
            quants.extend_from_slice(&row_q);
            packed_words.extend_from_slice(&row_words);
        }

        Self {
            out_features,
            in_features,
            quants,
            packed_words,
            scales,
            biases,
        }
    }

    fn cpu_f64_matmul(&self, x: &[f32], rows: usize) -> Vec<f32> {
        assert_eq!(x.len(), rows * self.in_features);
        let groups = self.in_features / Q5_GROUP;
        let mut out = vec![0.0f32; rows * self.out_features];
        for r in 0..rows {
            let x_row = &x[r * self.in_features..(r + 1) * self.in_features];
            for n in 0..self.out_features {
                let q_row = &self.quants[n * self.in_features..(n + 1) * self.in_features];
                let mut acc = 0.0f64;
                for g in 0..groups {
                    let s = bf16_to_f64(self.scales[n * groups + g]);
                    let b = bf16_to_f64(self.biases[n * groups + g]);
                    let base = g * Q5_GROUP;
                    for k in 0..Q5_GROUP {
                        let w = (q_row[base + k] as f64) * s + b;
                        acc += (x_row[base + k] as f64) * w;
                    }
                }
                out[r * self.out_features + n] = acc as f32;
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
struct ErrorStats {
    max_abs: f32,
    max_rel: f32,
    max_scaled: f32,
    max_ref: f32,
    passed: bool,
}

fn check_row_tolerance(
    actual: &[f32],
    reference: &[f32],
    tol_rel: f32,
    tol_abs_scale: f32,
) -> ErrorStats {
    assert_eq!(actual.len(), reference.len());
    let max_ref = reference
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()))
        .max(1.0e-6);
    let abs_bound = max_ref * tol_abs_scale;
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut passed = true;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        if !a.is_finite() || !r.is_finite() {
            return ErrorStats {
                max_abs: f32::INFINITY,
                max_rel: f32::INFINITY,
                max_scaled: f32::INFINITY,
                max_ref,
                passed: false,
            };
        }
        let abs = (a - r).abs();
        let rel = if r.abs() > abs_bound {
            abs / r.abs()
        } else {
            0.0
        };
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(rel);
        if abs > abs_bound && rel > tol_rel {
            passed = false;
        }
    }
    ErrorStats {
        max_abs,
        max_rel,
        max_scaled: max_abs / max_ref,
        max_ref,
        passed,
    }
}

fn check_mma_tolerance(actual: &[f32], reference: &[f32], tol_scaled: f32) -> ErrorStats {
    assert_eq!(actual.len(), reference.len());
    let max_ref = reference
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()))
        .max(1.0e-6);
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        if !a.is_finite() || !r.is_finite() {
            return ErrorStats {
                max_abs: f32::INFINITY,
                max_rel: f32::INFINITY,
                max_scaled: f32::INFINITY,
                max_ref,
                passed: false,
            };
        }
        let abs = (a - r).abs();
        max_abs = max_abs.max(abs);
        if r.abs() > max_ref * 1.0e-2 {
            max_rel = max_rel.max(abs / r.abs());
        }
    }
    let max_scaled = max_abs / max_ref;
    ErrorStats {
        max_abs,
        max_rel,
        max_scaled,
        max_ref,
        passed: max_scaled <= tol_scaled,
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_q5_row(
    device: &Device,
    kernel: &'static str,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_buf: &Buffer,
    packed_buf: &Buffer,
    scales_buf: &Buffer,
    biases_buf: &Buffer,
    out_buf: &Buffer,
) -> Result<(), GpuError> {
    let split_k = out_features < Q5_NARROW_SPLIT_OUT_MAX && in_features >= Q5_NARROW_SPLIT_IN_MIN;
    let groups_x = if split_k {
        out_features
    } else {
        out_features.div_ceil(Q5_ROW_SIMDGROUPS)
    };
    let groups_y = rows.div_ceil(Q5_ROW_TILE);
    let encoder = device.encode()?;
    encoder.bind(0, x_buf);
    encoder.bind(1, packed_buf);
    encoder.bind(2, scales_buf);
    encoder.bind(3, biases_buf);
    encoder.bind(4, out_buf);
    encoder.set_u32x3(5, [rows as u32, out_features as u32, in_features as u32]);
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, Q5_ROW_SIMDGROUPS * 32)?;
    encoder.finish()
}

#[allow(clippy::too_many_arguments)]
fn dispatch_q5_mma(
    device: &Device,
    kernel: &'static str,
    rows: usize,
    out_features: usize,
    in_features: usize,
    x_buf: &Buffer,
    packed_buf: &Buffer,
    scales_buf: &Buffer,
    biases_buf: &Buffer,
    out_buf: &Buffer,
) -> Result<(), GpuError> {
    let groups_x = out_features.div_ceil(Q5_MMA_BN);
    let groups_y = rows.div_ceil(Q5_MMA_BM);
    let encoder = device.encode()?;
    encoder.bind(0, x_buf);
    encoder.bind(1, packed_buf);
    encoder.bind(2, scales_buf);
    encoder.bind(3, biases_buf);
    encoder.bind(4, out_buf);
    encoder.set_u32x4(5, [rows as u32, out_features as u32, in_features as u32, 0]);
    encoder.dispatch_threadgroups(kernel, groups_x, groups_y, 128)?;
    encoder.finish()
}

#[test]
fn q5_packing_matches_mlx_bitstream_and_sidecar_metadata() {
    for family in ["apple7", "apple8", "apple9", "apple10", "apple11", "mac2"] {
        assert!(
            kernel_serves_family(Q5_KERNEL_STEM, family),
            "nn_linear_q5 must declare family {family}"
        );
    }
    assert_eq!(
        Q5_KERNEL_FUNCTIONS,
        &[
            "embed_gather_q5",
            "q5_matmul_row",
            "q5_matmul_row_bf16",
            "q5_matmul_skinny",
            "q5_matmul_mma",
            "q5_matmul_mma_bf16",
        ]
    );

    // Exact 8-weight -> 5-byte reference check against tools/convert/convert/quantize.py:
    // q = [1, 2, 3, 4, 5, 6, 7, 8] ->
    //   b0 = 1 | (2 << 5) = 0x41
    //   b1 = (2 >> 3) | (3 << 2) | ((4 & 1) << 7) = 0x0C
    //   b2 = (4 >> 1) | ((5 & 0x0F) << 4) = 0x52
    //   b3 = (5 >> 4) | (6 << 1) | ((7 & 0x03) << 6) = 0xCC
    //   b4 = (7 >> 2) | (8 << 3) = 0x41
    let mut pattern64 = vec![0u8; 64];
    for (i, slot) in pattern64.iter_mut().enumerate() {
        *slot = ((i + 1) % 32) as u8;
    }
    let words = pack_q5_words(&pattern64);
    assert_eq!(words.len(), 10);
    let raw_bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(&raw_bytes[0..5], &[0x41, 0x0C, 0x52, 0xCC, 0x41]);
    assert_eq!(unpack_q5_words(&words, 64), pattern64);

    // Multi-group roundtrip across K = 64, 256, 5120 covering all 0..31 codes.
    for k in [64usize, 256, 5120] {
        let codes: Vec<u8> = (0..k).map(|i| ((i * 19 + 7) & 0x1F) as u8).collect();
        let packed = pack_q5_words(&codes);
        assert_eq!(packed.len(), (k / 64) * 10);
        assert_eq!(unpack_q5_words(&packed, k), codes);
    }
}

#[test]
fn q5_all_four_kernels_match_fp64_reference_across_shapes() {
    let device = Device::open(Q5_KERNEL_FUNCTIONS).expect("Q5 Metal device opens");

    // Exhaustive coverage over M in {1, 2, 7, 16, 33, 64, 128},
    // unaligned/aligned N in {48, 70, 128, 512}, and K in {64, 256, 5120}.
    let cases: &[(usize, usize, usize)] = &[
        (1, 48, 64),
        (1, 70, 256),
        (1, 128, 5120),
        (1, 512, 5120),
        (2, 48, 256),
        (2, 70, 64),
        (7, 70, 256),
        (7, 512, 64),
        (16, 48, 5120),
        (16, 128, 256),
        (33, 70, 256),
        (33, 512, 64),
        (64, 128, 256),
        (64, 512, 5120),
        (128, 48, 256),
        (128, 70, 5120),
        (128, 512, 256),
    ];

    for &(m, n, k) in cases {
        let seed = (m as u64) * 1_000_003 + (n as u64) * 1009 + (k as u64);
        let weight = Q5WeightFixture::generate(n, k, seed);
        let x = prng_f32(m * k, seed ^ 0xA5A5_5A5A, 1.5);
        let reference = weight.cpu_f64_matmul(&x, m);

        let x_buf = device
            .buffer_from_bytes(&f32_bytes(&x))
            .expect("x buffer uploads");
        let packed_buf = device
            .buffer_from_bytes(&u32_bytes(&weight.packed_words))
            .expect("packed buffer uploads");
        let scales_buf = device
            .buffer_from_bytes(&u16_bytes(&weight.scales))
            .expect("scales buffer uploads");
        let biases_buf = device
            .buffer_from_bytes(&u16_bytes(&weight.biases))
            .expect("biases buffer uploads");
        let out_f32 = device.buffer(m * n * 4).expect("f32 out buffer allocates");
        let out_bf16 = device.buffer(m * n * 2).expect("bf16 out buffer allocates");

        // 1. q5_matmul_row (FP32)
        dispatch_q5_row(
            &device,
            "q5_matmul_row",
            m,
            n,
            k,
            &x_buf,
            &packed_buf,
            &scales_buf,
            &biases_buf,
            &out_f32,
        )
        .expect("q5_matmul_row dispatches");
        let got = out_f32.read_f32().expect("read q5_matmul_row");
        let stats = check_row_tolerance(&got, &reference, ROW_F32_TOL_REL, ROW_F32_TOL_ABS_SCALE);
        assert!(
            stats.passed,
            "q5_matmul_row failed on ({m}, {n}, {k}): {stats:?}"
        );

        // 2. q5_matmul_row_bf16 (BF16)
        dispatch_q5_row(
            &device,
            "q5_matmul_row_bf16",
            m,
            n,
            k,
            &x_buf,
            &packed_buf,
            &scales_buf,
            &biases_buf,
            &out_bf16,
        )
        .expect("q5_matmul_row_bf16 dispatches");
        let got_bf16 = read_bf16_as_f32(&out_bf16);
        let stats = check_row_tolerance(
            &got_bf16,
            &reference,
            ROW_BF16_TOL_REL,
            ROW_BF16_TOL_ABS_SCALE,
        );
        assert!(
            stats.passed,
            "q5_matmul_row_bf16 failed on ({m}, {n}, {k}): {stats:?}"
        );

        // 3. q5_matmul_mma (FP32)
        dispatch_q5_mma(
            &device,
            "q5_matmul_mma",
            m,
            n,
            k,
            &x_buf,
            &packed_buf,
            &scales_buf,
            &biases_buf,
            &out_f32,
        )
        .expect("q5_matmul_mma dispatches");
        let got_mma = out_f32.read_f32().expect("read q5_matmul_mma");
        let stats = check_mma_tolerance(&got_mma, &reference, MMA_F32_TOL_SCALED);
        assert!(
            stats.passed,
            "q5_matmul_mma failed on ({m}, {n}, {k}): {stats:?}"
        );

        // 4. q5_matmul_mma_bf16 (BF16)
        dispatch_q5_mma(
            &device,
            "q5_matmul_mma_bf16",
            m,
            n,
            k,
            &x_buf,
            &packed_buf,
            &scales_buf,
            &biases_buf,
            &out_bf16,
        )
        .expect("q5_matmul_mma_bf16 dispatches");
        let got_mma_bf16 = read_bf16_as_f32(&out_bf16);
        let stats = check_mma_tolerance(&got_mma_bf16, &reference, MMA_BF16_TOL_SCALED);
        assert!(
            stats.passed,
            "q5_matmul_mma_bf16 failed on ({m}, {n}, {k}): {stats:?}"
        );
    }
}

#[test]
fn q5_negative_controls_reject_corrupted_output_and_shifted_bitstream() {
    let device = Device::open(Q5_KERNEL_FUNCTIONS).expect("Q5 Metal device opens");
    let (m, n, k) = (16usize, 70usize, 256usize);
    let weight = Q5WeightFixture::generate(n, k, 4242);
    let x = prng_f32(m * k, 9999, 1.5);
    let reference = weight.cpu_f64_matmul(&x, m);

    // Negative control 1: perturbed output value must fail both row and mma tolerances.
    let mut corrupted = reference.clone();
    let max_ref = reference
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()))
        .max(1.0);
    corrupted[0] += max_ref * 0.05;
    assert!(
        !check_row_tolerance(
            &corrupted,
            &reference,
            ROW_F32_TOL_REL,
            ROW_F32_TOL_ABS_SCALE
        )
        .passed,
        "row tolerance must reject perturbed output"
    );
    assert!(
        !check_mma_tolerance(&corrupted, &reference, MMA_F32_TOL_SCALED).passed,
        "mma tolerance must reject perturbed output"
    );

    // Negative control 2: shifting packed Q5 bitstream by 1 bit simulates wrong
    // bit-offset unpacking and MUST fail tolerance on real GPU dispatch.
    let bad_packed: Vec<u32> = weight
        .packed_words
        .iter()
        .map(|&w| w.rotate_left(1))
        .collect();
    let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
    let bad_packed_buf = device.buffer_from_bytes(&u32_bytes(&bad_packed)).unwrap();
    let scales_buf = device
        .buffer_from_bytes(&u16_bytes(&weight.scales))
        .unwrap();
    let biases_buf = device
        .buffer_from_bytes(&u16_bytes(&weight.biases))
        .unwrap();
    let out_f32 = device.buffer(m * n * 4).unwrap();

    dispatch_q5_row(
        &device,
        "q5_matmul_row",
        m,
        n,
        k,
        &x_buf,
        &bad_packed_buf,
        &scales_buf,
        &biases_buf,
        &out_f32,
    )
    .unwrap();
    let got_bad_row = out_f32.read_f32().unwrap();
    assert!(
        !check_row_tolerance(
            &got_bad_row,
            &reference,
            ROW_F32_TOL_REL,
            ROW_F32_TOL_ABS_SCALE
        )
        .passed,
        "q5_matmul_row must fail tolerance when bitstream is shifted"
    );

    dispatch_q5_mma(
        &device,
        "q5_matmul_mma",
        m,
        n,
        k,
        &x_buf,
        &bad_packed_buf,
        &scales_buf,
        &biases_buf,
        &out_f32,
    )
    .unwrap();
    let got_bad_mma = out_f32.read_f32().unwrap();
    assert!(
        !check_mma_tolerance(&got_bad_mma, &reference, MMA_F32_TOL_SCALED).passed,
        "q5_matmul_mma must fail tolerance when bitstream is shifted"
    );
}

#[test]
fn q5_microbenchmark_decode_bandwidth_and_prefill_tflops() {
    let device = Device::open(Q5_KERNEL_FUNCTIONS).expect("Q5 Metal device opens");
    let gpu_name = device.name();

    // 1. Decode M=1 bandwidth: 5120x5120 and 17408x5120.
    // Batch dispatches inside one command buffer to amortize CPU-GPU submit latency.
    for (n, k) in [(5120usize, 5120usize), (17408usize, 5120usize)] {
        let weight = Q5WeightFixture::generate(n, k, (n as u64) * 31 + k as u64);
        let x = prng_f32(k, 777, 1.0);
        let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
        let packed_buf = device
            .buffer_from_bytes(&u32_bytes(&weight.packed_words))
            .unwrap();
        let scales_buf = device
            .buffer_from_bytes(&u16_bytes(&weight.scales))
            .unwrap();
        let biases_buf = device
            .buffer_from_bytes(&u16_bytes(&weight.biases))
            .unwrap();
        let out_f32 = device.buffer(n * 4).unwrap();
        let out_bf16 = device.buffer(n * 2).unwrap();

        let weight_bytes =
            (n * (k / Q5_GROUP) * Q5_WORDS_PER_GROUP * 4) + (n * (k / Q5_GROUP) * 2 * 2) + (k * 4);
        let groups_x = n.div_ceil(Q5_ROW_SIMDGROUPS);

        for (kernel, out_buf, out_bytes) in [
            ("q5_matmul_row", &out_f32, n * 4),
            ("q5_matmul_row_bf16", &out_bf16, n * 2),
        ] {
            // DVFS warmup
            for _ in 0..4 {
                let enc = device.encode().unwrap();
                for _ in 0..8 {
                    enc.bind(0, &x_buf);
                    enc.bind(1, &packed_buf);
                    enc.bind(2, &scales_buf);
                    enc.bind(3, &biases_buf);
                    enc.bind(4, out_buf);
                    enc.set_u32x3(5, [1, n as u32, k as u32]);
                    enc.dispatch_threadgroups(kernel, groups_x, 1, Q5_ROW_SIMDGROUPS * 32)
                        .unwrap();
                }
                enc.finish().unwrap();
            }

            let batch = 32usize;
            let samples = 11usize;
            let mut per_call_s = Vec::with_capacity(samples);
            for _ in 0..samples {
                let t0 = Instant::now();
                let enc = device.encode().unwrap();
                for _ in 0..batch {
                    enc.bind(0, &x_buf);
                    enc.bind(1, &packed_buf);
                    enc.bind(2, &scales_buf);
                    enc.bind(3, &biases_buf);
                    enc.bind(4, out_buf);
                    enc.set_u32x3(5, [1, n as u32, k as u32]);
                    enc.dispatch_threadgroups(kernel, groups_x, 1, Q5_ROW_SIMDGROUPS * 32)
                        .unwrap();
                }
                enc.finish().unwrap();
                per_call_s.push(t0.elapsed().as_secs_f64() / (batch as f64));
            }
            per_call_s.sort_by(|a, b| a.total_cmp(b));
            let median_s = per_call_s[samples / 2];
            let total_bytes = (weight_bytes + out_bytes) as f64;
            let gbps = total_bytes / median_s / 1.0e9;
            eprintln!(
                "[Q5 BENCH] device={gpu_name} kernel={kernel} shape=1x{n}x{k} median={:.3}ms eff_bw={:.2}GB/s",
                median_s * 1.0e3,
                gbps
            );
        }
        let sample = out_f32.read_f32().unwrap();
        assert!(sample.iter().all(|v| v.is_finite()));
    }

    // 2. Prefill M=512 TFLOPS: 17408x5120.
    {
        let (m, n, k) = (512usize, 17408usize, 5120usize);
        let weight = Q5WeightFixture::generate(n, k, 202605);
        let x = prng_f32(m * k, 888, 1.0);
        let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
        let packed_buf = device
            .buffer_from_bytes(&u32_bytes(&weight.packed_words))
            .unwrap();
        let scales_buf = device
            .buffer_from_bytes(&u16_bytes(&weight.scales))
            .unwrap();
        let biases_buf = device
            .buffer_from_bytes(&u16_bytes(&weight.biases))
            .unwrap();
        let out_f32 = device.buffer(m * n * 4).unwrap();
        let out_bf16 = device.buffer(m * n * 2).unwrap();

        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let groups_x = n.div_ceil(Q5_MMA_BN);
        let groups_y = m.div_ceil(Q5_MMA_BM);

        for (kernel, out_buf) in [
            ("q5_matmul_mma", &out_f32),
            ("q5_matmul_mma_bf16", &out_bf16),
        ] {
            for _ in 0..4 {
                dispatch_q5_mma(
                    &device,
                    kernel,
                    m,
                    n,
                    k,
                    &x_buf,
                    &packed_buf,
                    &scales_buf,
                    &biases_buf,
                    out_buf,
                )
                .unwrap();
            }
            let batch = 4usize;
            let samples = 7usize;
            let mut per_call_s = Vec::with_capacity(samples);
            for _ in 0..samples {
                let t0 = Instant::now();
                let enc = device.encode().unwrap();
                for _ in 0..batch {
                    enc.bind(0, &x_buf);
                    enc.bind(1, &packed_buf);
                    enc.bind(2, &scales_buf);
                    enc.bind(3, &biases_buf);
                    enc.bind(4, out_buf);
                    enc.set_u32x4(5, [m as u32, n as u32, k as u32, 0]);
                    enc.dispatch_threadgroups(kernel, groups_x, groups_y, 128)
                        .unwrap();
                }
                enc.finish().unwrap();
                per_call_s.push(t0.elapsed().as_secs_f64() / (batch as f64));
            }
            per_call_s.sort_by(|a, b| a.total_cmp(b));
            let median_s = per_call_s[samples / 2];
            let tflops = flops / median_s / 1.0e12;
            eprintln!(
                "[Q5 BENCH] device={gpu_name} kernel={kernel} shape={m}x{n}x{k} median={:.3}ms eff={:.2}TFLOPS",
                median_s * 1.0e3,
                tflops
            );
        }
        let sample = out_f32.read_f32().unwrap();
        assert!(sample.iter().all(|v| v.is_finite()));
    }
}
