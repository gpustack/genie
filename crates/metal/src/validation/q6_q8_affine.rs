//! Device verification suite for mixed-precision `Q6G64`, `Q8G64`, and `BF16`
//! affine kernels (`q6_q8_affine`).
//!
//! Verifies `q6_matmul`, `q6_matmul_row`, `q6_matmul_mma`, `encode_q6_matmul`,
//! `q8_matmul`, `q8_matmul_row`, `q8_matmul_mma`, `encode_q8_matmul`,
//! `embed_gather_q6`, `embed_gather_q8`, and `embed_gather_bf16` against an
//! independent CPU `f64` reference matching `mlx.core.quantize` (`mode = "affine"`,
//! `group_size = 64`) bit-for-bit.

use crate::metallib::Q6_Q8_KERNEL_FUNCTIONS;
use crate::nn::{
    encode_embed_gather_bf16, encode_embed_gather_q6, encode_embed_gather_q8, encode_q6_matmul,
    encode_q6_matmul_mma, encode_q6_matmul_row, encode_q6_matmul_scalar, encode_q8_matmul,
    encode_q8_matmul_mma, encode_q8_matmul_pair, encode_q8_matmul_quad, encode_q8_matmul_row,
    encode_q8_matmul_row_pair, encode_q8_matmul_row_quad, encode_q8_matmul_row_triple,
    encode_q8_matmul_scalar, encode_q8_matmul_skinny_pair, encode_q8_matmul_skinny_quad,
    encode_q8_matmul_skinny_triple, encode_q8_matmul_triple, Buffer, Device, GpuError,
    Q8Projection,
};

/// Measured outcome of running the `q6_q8_affine` verification suite.
#[derive(Debug, Clone, Copy)]
pub struct Q6Q8VerificationOutcome {
    /// Total number of kernel/shape verification cases executed.
    pub cases: usize,
    /// Worst observed absolute deviation across all cases.
    pub max_abs: f32,
    /// Worst observed relative deviation across all cases.
    pub max_rel: f32,
    /// Configured absolute tolerance bound.
    pub tol_abs: f32,
    /// Configured relative tolerance bound.
    pub tol_rel: f32,
}

/// Pack a slice of 6-bit unsigned integers (`0..64`, length divisible by 16)
/// into little-endian `u32` words matching `mlx.core.quantize(..., bits=6)`.
///
/// Every 4 values `(q0, q1, q2, q3)` occupy 3 bytes `(b0, b1, b2)`:
/// - `b0 = (q0 & 0x3F) | ((q1 & 0x03) << 6)`
/// - `b1 = ((q1 >> 2) & 0x0F) | ((q2 & 0x0F) << 4)`
/// - `b2 = ((q2 >> 4) & 0x03) | ((q3 & 0x3F) << 2)`
pub fn pack_q6_words(values: &[u8]) -> Vec<u32> {
    assert_eq!(
        values.len() % 16,
        0,
        "Q6 row length must be divisible by 16"
    );
    let mut bytes = Vec::with_capacity(values.len() * 3 / 4);
    for &[r0, r1, r2, r3] in values.as_chunks::<4>().0 {
        let q0 = r0 & 0x3F;
        let q1 = r1 & 0x3F;
        let q2 = r2 & 0x3F;
        let q3 = r3 & 0x3F;
        bytes.push(q0 | ((q1 & 0x03) << 6));
        bytes.push((q1 >> 2) | ((q2 & 0x0F) << 4));
        bytes.push((q2 >> 4) | (q3 << 2));
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

/// Unpack a row of `in_features` 6-bit unsigned integers from `mlx` `u32` words
/// using the canonical 3-byte `(b0, b1, b2)` wire rule.
pub fn unpack_q6_words(words: &[u32], in_features: usize) -> Vec<u8> {
    assert_eq!(in_features % 64, 0);
    assert_eq!(words.len(), in_features * 3 / 16);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut out = Vec::with_capacity(in_features);
    for &[b0, b1, b2] in bytes.as_chunks::<3>().0 {
        out.push(b0 & 0x3F);
        out.push((b0 >> 6) | ((b1 & 0x0F) << 2));
        out.push((b1 >> 4) | ((b2 & 0x03) << 4));
        out.push(b2 >> 2);
    }
    out
}

/// Pack a slice of 8-bit unsigned integers (length divisible by 4) into
/// little-endian `u32` words matching `mlx.core.quantize(..., bits=8)`.
pub fn pack_q8_words(values: &[u8]) -> Vec<u32> {
    assert_eq!(values.len() % 4, 0, "Q8 row length must be divisible by 4");
    values
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

/// Unpack a row of `in_features` 8-bit unsigned integers from `mlx` `u32` words.
pub fn unpack_q8_words(words: &[u32], in_features: usize) -> Vec<u8> {
    assert_eq!(in_features % 64, 0);
    assert_eq!(words.len(), in_features / 4);
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn bf16_bits(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

fn bf16_to_f64(bits: u16) -> f64 {
    f32::from_bits(u32::from(bits) << 16) as f64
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

struct CpuAffineWeight {
    out_features: usize,
    in_features: usize,
    pattern_rows: usize,
    pattern_quants: Vec<u8>,
    packed_words: Vec<u32>,
    scales: Vec<u16>,
    biases: Vec<u16>,
}

impl CpuAffineWeight {
    fn generate(bits: u8, out_features: usize, in_features: usize, seed: u64) -> Self {
        assert!(bits == 6 || bits == 8);
        assert_eq!(in_features % 64, 0);
        let groups_per_row = in_features / 64;
        let pattern_rows = out_features.min(64);
        let q_mask: u8 = if bits == 6 { 0x3F } else { 0xFF };
        let mut state = seed | 1;
        let mut pattern_quants = Vec::with_capacity(pattern_rows * in_features);
        for _ in 0..(pattern_rows * in_features) {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            pattern_quants.push(((state >> 48) as u8) & q_mask);
        }

        let words_per_row = if bits == 6 {
            in_features * 3 / 16
        } else {
            in_features / 4
        };
        let mut packed_words = Vec::with_capacity(out_features * words_per_row);
        for row in 0..out_features {
            let pat = row % pattern_rows;
            let q_slice = &pattern_quants[pat * in_features..(pat + 1) * in_features];
            if bits == 6 {
                packed_words.extend_from_slice(&pack_q6_words(q_slice));
            } else {
                packed_words.extend_from_slice(&pack_q8_words(q_slice));
            }
        }

        let mid = if bits == 6 { 31.5f32 } else { 127.5f32 };
        let step = if bits == 6 { 0.004f32 } else { 0.001f32 };
        let mut scales = Vec::with_capacity(out_features * groups_per_row);
        let mut biases = Vec::with_capacity(out_features * groups_per_row);
        for row in 0..out_features {
            let r_mod = (row % 251) as f32;
            for g in 0..groups_per_row {
                let g_mod = (g % 97) as f32;
                let s = step * (0.6 + r_mod * 0.01 + g_mod * 0.015);
                let b = -mid * s + (r_mod - 125.0) * 0.0003 - g_mod * 0.0002;
                scales.push(bf16_bits(s));
                biases.push(bf16_bits(b));
            }
        }

        Self {
            out_features,
            in_features,
            pattern_rows,
            pattern_quants,
            packed_words,
            scales,
            biases,
        }
    }

    fn upload(&self, device: &Device) -> Result<(Buffer, Buffer, Buffer), GpuError> {
        Ok((
            device.buffer_from_bytes(&u32_bytes(&self.packed_words))?,
            device.buffer_from_bytes(&u16_bytes(&self.scales))?,
            device.buffer_from_bytes(&u16_bytes(&self.biases))?,
        ))
    }

    fn cpu_matmul_f64(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let groups_per_row = self.in_features / 64;
        let mut out = vec![0.0f32; rows * self.out_features];
        for r in 0..rows {
            let x_row = &x[r * self.in_features..(r + 1) * self.in_features];
            for col in 0..self.out_features {
                let pat = col % self.pattern_rows;
                let q_row =
                    &self.pattern_quants[pat * self.in_features..(pat + 1) * self.in_features];
                let mut acc = 0.0f64;
                for g in 0..groups_per_row {
                    let s = bf16_to_f64(self.scales[col * groups_per_row + g]);
                    let b = bf16_to_f64(self.biases[col * groups_per_row + g]);
                    let base = g * 64;
                    for e in 0..64 {
                        let w = (q_row[base + e] as f64) * s + b;
                        acc += (x_row[base + e] as f64) * w;
                    }
                }
                out[r * self.out_features + col] = acc as f32;
            }
        }
        out
    }

    fn cpu_embed_f64(&self, tokens: &[u32]) -> Vec<f32> {
        let groups_per_row = self.in_features / 64;
        let mut out = Vec::with_capacity(tokens.len() * self.in_features);
        for &tok in tokens {
            let col = tok as usize;
            let pat = col % self.pattern_rows;
            let q_row = &self.pattern_quants[pat * self.in_features..(pat + 1) * self.in_features];
            for g in 0..groups_per_row {
                let s = bf16_to_f64(self.scales[col * groups_per_row + g]);
                let b = bf16_to_f64(self.biases[col * groups_per_row + g]);
                let base = g * 64;
                for e in 0..64 {
                    out.push(((q_row[base + e] as f64) * s + b) as f32);
                }
            }
        }
        out
    }
}

fn gpu_err(context: &str, err: GpuError) -> String {
    format!("{context}: {err}")
}

fn check_parity(
    label: &str,
    reference: &[f32],
    candidate: &mut [f32],
    tol_abs: f32,
    tol_rel: f32,
    inject_perturbation: bool,
) -> Result<(f32, f32), String> {
    if reference.len() != candidate.len() {
        return Err(format!(
            "{label}: length mismatch (ref={}, got={})",
            reference.len(),
            candidate.len()
        ));
    }
    let largest = reference
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()))
        .max(1.0);
    if inject_perturbation && !candidate.is_empty() {
        candidate[0] += 10.0 + largest;
    }

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let rel_floor = (largest * 1.0e-3).max(tol_abs / tol_rel);
    for (idx, (&exp, &got)) in reference.iter().zip(candidate.iter()).enumerate() {
        if !exp.is_finite() || !got.is_finite() {
            return Err(format!(
                "{label}[{idx}]: non-finite value (ref={exp}, got={got})"
            ));
        }
        let abs_err = (got - exp).abs();
        let rel_err = if exp.abs() > rel_floor {
            abs_err / exp.abs()
        } else {
            0.0
        };
        max_abs = max_abs.max(abs_err);
        max_rel = max_rel.max(rel_err);
        if abs_err > tol_abs && (exp.abs() <= rel_floor || rel_err > tol_rel) {
            return Err(format!(
                "{label}[{idx}] did not match reference: ref={exp}, got={got}, abs={abs_err:.3e} (tol {tol_abs:.3e}), rel={rel_err:.3e} (tol {tol_rel:.3e})"
            ));
        }
    }
    Ok((max_abs, max_rel))
}

/// Run the full `q6_q8_affine` Metal verification suite against CPU `f64`
/// reference across `rows = [1, 4, 8, 32, 64]` and `in_features = [64, 128, 5120]`.
pub fn verify_q6_q8_affine(inject_perturbation: bool) -> Result<Q6Q8VerificationOutcome, String> {
    // Half-operand (`simdgroup_half8x8`) MMA and skinny kernels round FP32
    // inputs to binary16 (~5e-4 relative step) while accumulating in FP32.
    // Over K = 5120 projections this produces ~1.1e-2 worst-case abs error
    // (~2.8e-3 relative above the absolute/relative crossover floor).
    const TOLERANCE_ABS: f32 = 2.0e-2;
    const TOLERANCE_REL: f32 = 5.0e-3;

    let device = Device::open(Q6_Q8_KERNEL_FUNCTIONS).map_err(|e| gpu_err("Device::open", e))?;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;
    let mut cases = 0usize;
    let mut pending_perturb = inject_perturbation;

    // Non-trivial (out_features, in_features) pairs exercising:
    // - edge group counts: in_features = 64 (1 group), 128 (2 groups), 5120 (80 groups)
    // - narrow split-K path (`out < 256 && in >= 256`, e.g. `48 x 5120`)
    // - unaligned wide output (`259`, non-divisible by 4, 8, or 32)
    let weight_shapes: &[(usize, usize)] = &[(37, 64), (259, 128), (48, 5120), (259, 5120)];
    let row_counts: &[usize] = &[1, 4, 8, 32, 64];

    for &bits in &[6u8, 8u8] {
        for (s_idx, &(out_features, in_features)) in weight_shapes.iter().enumerate() {
            let seed = 4100 + u64::from(bits) * 100 + s_idx as u64;
            let weight = CpuAffineWeight::generate(bits, out_features, in_features, seed);
            let (packed, scales, biases) = weight
                .upload(&device)
                .map_err(|e| gpu_err("upload affine weight", e))?;

            for &rows in row_counts {
                let x_vals = prng_f32(
                    rows * in_features,
                    5100 + u64::from(bits) * 97 + (rows as u64) * 13 + s_idx as u64,
                    1.0,
                );
                let want = weight.cpu_matmul_f64(&x_vals, rows);
                let x_buf = device
                    .buffer_from_bytes(&f32_bytes(&x_vals))
                    .map_err(|e| gpu_err("x_buf", e))?;
                let out_bytes = rows * out_features * 4;

                // 1. Default precision-dispatched entry (`encode_q6_matmul` / `encode_q8_matmul`)
                let out_dispatch = device
                    .buffer(out_bytes)
                    .map_err(|e| gpu_err("out_dispatch", e))?;
                // 2. Explicit row kernel (`q6_matmul_row` / `q8_matmul_row`)
                let out_row = device
                    .buffer(out_bytes)
                    .map_err(|e| gpu_err("out_row", e))?;
                // 3. Explicit MMA kernel (`q6_matmul_mma` / `q8_matmul_mma`)
                let out_mma = device
                    .buffer(out_bytes)
                    .map_err(|e| gpu_err("out_mma", e))?;
                // 4. Scalar reference kernel (`q6_matmul` / `q8_matmul`) on compact shapes
                //    or small row counts so total suite runtime stays sub-second.
                let run_scalar = in_features <= 128 || rows <= 8;
                let out_scalar = if run_scalar {
                    Some(
                        device
                            .buffer(out_bytes)
                            .map_err(|e| gpu_err("out_scalar", e))?,
                    )
                } else {
                    None
                };

                let enc = device.encode().map_err(|e| gpu_err("encode", e))?;
                if bits == 6 {
                    encode_q6_matmul(
                        &enc,
                        rows,
                        out_features,
                        in_features,
                        [&x_buf, &packed, &scales, &biases, &out_dispatch],
                    )
                    .map_err(|e| gpu_err("encode_q6_matmul", e))?;
                    encode_q6_matmul_row(
                        &enc,
                        rows,
                        out_features,
                        in_features,
                        [&x_buf, &packed, &scales, &biases, &out_row],
                    )
                    .map_err(|e| gpu_err("encode_q6_matmul_row", e))?;
                    encode_q6_matmul_mma(
                        &enc,
                        rows,
                        out_features,
                        in_features,
                        [&x_buf, &packed, &scales, &biases, &out_mma],
                    )
                    .map_err(|e| gpu_err("encode_q6_matmul_mma", e))?;
                    if let Some(ref buf) = out_scalar {
                        encode_q6_matmul_scalar(
                            &enc,
                            rows,
                            out_features,
                            in_features,
                            [&x_buf, &packed, &scales, &biases, buf],
                        )
                        .map_err(|e| gpu_err("encode_q6_matmul_scalar", e))?;
                    }
                } else {
                    encode_q8_matmul(
                        &enc,
                        rows,
                        out_features,
                        in_features,
                        [&x_buf, &packed, &scales, &biases, &out_dispatch],
                    )
                    .map_err(|e| gpu_err("encode_q8_matmul", e))?;
                    encode_q8_matmul_row(
                        &enc,
                        rows,
                        out_features,
                        in_features,
                        [&x_buf, &packed, &scales, &biases, &out_row],
                    )
                    .map_err(|e| gpu_err("encode_q8_matmul_row", e))?;
                    encode_q8_matmul_mma(
                        &enc,
                        rows,
                        out_features,
                        in_features,
                        [&x_buf, &packed, &scales, &biases, &out_mma],
                    )
                    .map_err(|e| gpu_err("encode_q8_matmul_mma", e))?;
                    if let Some(ref buf) = out_scalar {
                        encode_q8_matmul_scalar(
                            &enc,
                            rows,
                            out_features,
                            in_features,
                            [&x_buf, &packed, &scales, &biases, buf],
                        )
                        .map_err(|e| gpu_err("encode_q8_matmul_scalar", e))?;
                    }
                }
                enc.finish().map_err(|e| gpu_err("finish matmul", e))?;

                let mut checks = vec![
                    (
                        format!("q{bits}_dispatch(r={rows},o={out_features},i={in_features})"),
                        out_dispatch,
                    ),
                    (
                        format!("q{bits}_matmul_row(r={rows},o={out_features},i={in_features})"),
                        out_row,
                    ),
                    (
                        format!("q{bits}_matmul_mma(r={rows},o={out_features},i={in_features})"),
                        out_mma,
                    ),
                ];
                if let Some(buf) = out_scalar {
                    checks.push((
                        format!("q{bits}_matmul_scalar(r={rows},o={out_features},i={in_features})"),
                        buf,
                    ));
                }

                for (label, buf) in checks {
                    let mut got = buf.read_f32().map_err(|e| gpu_err(&label, e))?;
                    let perturb = pending_perturb;
                    pending_perturb = false;
                    let (a, r) = check_parity(
                        &label,
                        &want,
                        &mut got,
                        TOLERANCE_ABS,
                        TOLERANCE_REL,
                        perturb,
                    )?;
                    worst_abs = worst_abs.max(a);
                    worst_rel = worst_rel.max(r);
                    cases += 1;
                }
            }
        }
    }

    // Embedding gather verification (`embed_gather_q6`, `embed_gather_q8`, `embed_gather_bf16`)
    // across `hidden = [64, 128, 5120]` and `rows = [1, 4, 8, 32, 64]`.
    let vocab = 73usize;
    for &hidden in &[64usize, 128, 5120] {
        let q6_table = CpuAffineWeight::generate(6, vocab, hidden, 7100 + hidden as u64);
        let q8_table = CpuAffineWeight::generate(8, vocab, hidden, 7200 + hidden as u64);
        let (q6_p, q6_s, q6_b) = q6_table
            .upload(&device)
            .map_err(|e| gpu_err("upload q6 embed", e))?;
        let (q8_p, q8_s, q8_b) = q8_table
            .upload(&device)
            .map_err(|e| gpu_err("upload q8 embed", e))?;

        let bf16_f = prng_f32(vocab * hidden, 7300 + hidden as u64, 1.5);
        let bf16_u16: Vec<u16> = bf16_f.iter().map(|&v| bf16_bits(v)).collect();
        let bf16_buf = device
            .buffer_from_bytes(&u16_bytes(&bf16_u16))
            .map_err(|e| gpu_err("upload bf16 embed", e))?;

        for &rows in row_counts {
            let tokens: Vec<u32> = (0..rows).map(|i| ((i * 19 + 7) % vocab) as u32).collect();
            let tok_buf = device
                .buffer_from_bytes(&u32_bytes(&tokens))
                .map_err(|e| gpu_err("tok_buf", e))?;
            let out_bytes = rows * hidden * 4;
            let out_q6 = device.buffer(out_bytes).map_err(|e| gpu_err("out_q6", e))?;
            let out_q8 = device.buffer(out_bytes).map_err(|e| gpu_err("out_q8", e))?;
            let out_bf16 = device
                .buffer(out_bytes)
                .map_err(|e| gpu_err("out_bf16", e))?;

            let enc = device.encode().map_err(|e| gpu_err("encode embed", e))?;
            encode_embed_gather_q6(
                &enc, rows, vocab, hidden, &q6_p, &q6_s, &q6_b, &tok_buf, &out_q6,
            )
            .map_err(|e| gpu_err("encode_embed_gather_q6", e))?;
            encode_embed_gather_q8(
                &enc, rows, vocab, hidden, &q8_p, &q8_s, &q8_b, &tok_buf, &out_q8,
            )
            .map_err(|e| gpu_err("encode_embed_gather_q8", e))?;
            encode_embed_gather_bf16(&enc, rows, vocab, hidden, &bf16_buf, &tok_buf, &out_bf16)
                .map_err(|e| gpu_err("encode_embed_gather_bf16", e))?;
            enc.finish().map_err(|e| gpu_err("finish embed", e))?;

            let want_q6 = q6_table.cpu_embed_f64(&tokens);
            let want_q8 = q8_table.cpu_embed_f64(&tokens);
            let mut want_bf16 = Vec::with_capacity(rows * hidden);
            for &tok in &tokens {
                let base = (tok as usize) * hidden;
                for h in 0..hidden {
                    want_bf16.push(bf16_to_f64(bf16_u16[base + h]) as f32);
                }
            }

            for (label, want, buf) in [
                (
                    format!("embed_gather_q6(r={rows},h={hidden})"),
                    want_q6,
                    out_q6,
                ),
                (
                    format!("embed_gather_q8(r={rows},h={hidden})"),
                    want_q8,
                    out_q8,
                ),
                (
                    format!("embed_gather_bf16(r={rows},h={hidden})"),
                    want_bf16,
                    out_bf16,
                ),
            ] {
                let mut got = buf.read_f32().map_err(|e| gpu_err(&label, e))?;
                let (a, r) = check_parity(&label, &want, &mut got, 1.0e-5, 1.0e-5, false)?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        }
    }

    // Multi-projection Q8 decode (`q8_matmul_row_{pair,triple,quad}`) and skinny
    // (`q8_matmul_skinny_{pair,triple,quad}`) verification across narrow, wide,
    // unaligned, and single-row (`out = 1`) heterogeneous leg shapes.
    for &(in_features, outs) in &[
        (64usize, [37usize, 1usize, 19usize, 8usize]),
        (2048usize, [531usize, 259usize, 32usize, 1usize]),
    ] {
        let weights: Vec<CpuAffineWeight> = outs
            .iter()
            .enumerate()
            .map(|(leg, &out_f)| {
                CpuAffineWeight::generate(
                    8,
                    out_f,
                    in_features,
                    8100 + (in_features as u64) * 17 + leg as u64,
                )
            })
            .collect();
        let mut uploaded = Vec::with_capacity(4);
        for w in &weights {
            uploaded.push(
                w.upload(&device)
                    .map_err(|e| gpu_err("upload q8 multi-proj", e))?,
            );
        }

        for &rows in &[1usize, 2, 4, 8] {
            let x_vals = prng_f32(
                rows * in_features,
                8500 + (in_features as u64) * 31 + rows as u64,
                1.0,
            );
            let x_buf = device
                .buffer_from_bytes(&f32_bytes(&x_vals))
                .map_err(|e| gpu_err("x_buf multi-proj", e))?;
            let wants: Vec<Vec<f32>> = weights
                .iter()
                .map(|w| w.cpu_matmul_f64(&x_vals, rows))
                .collect();

            let alloc_outs = |count: usize| -> Result<Vec<Buffer>, String> {
                let mut bufs = Vec::with_capacity(count);
                for &out_f in &outs[..count] {
                    bufs.push(
                        device
                            .buffer(rows * out_f * 4)
                            .map_err(|e| gpu_err("out multi-proj", e))?,
                    );
                }
                Ok(bufs)
            };

            let row2 = alloc_outs(2)?;
            let row3 = alloc_outs(3)?;
            let row4 = alloc_outs(4)?;
            let disp2 = alloc_outs(2)?;
            let disp3 = alloc_outs(3)?;
            let disp4 = alloc_outs(4)?;
            let skinny_sets = if rows >= 2 && device.supports_q8_skinny_multi_proj() {
                Some((alloc_outs(2)?, alloc_outs(3)?, alloc_outs(4)?))
            } else {
                None
            };

            fn make_leg<'a>(
                outs: &[usize; 4],
                uploaded: &'a [(Buffer, Buffer, Buffer)],
                leg: usize,
                out: &'a Buffer,
            ) -> Q8Projection<'a> {
                Q8Projection {
                    out_features: outs[leg],
                    packed: &uploaded[leg].0,
                    scales: &uploaded[leg].1,
                    biases: &uploaded[leg].2,
                    out,
                }
            }

            let enc = device
                .encode()
                .map_err(|e| gpu_err("encode multi-proj", e))?;
            encode_q8_matmul_row_pair(
                &enc,
                rows,
                in_features,
                &x_buf,
                [
                    make_leg(&outs, &uploaded, 0, &row2[0]),
                    make_leg(&outs, &uploaded, 1, &row2[1]),
                ],
            )
            .map_err(|e| gpu_err("encode_q8_matmul_row_pair", e))?;
            encode_q8_matmul_row_triple(
                &enc,
                rows,
                in_features,
                &x_buf,
                [
                    make_leg(&outs, &uploaded, 0, &row3[0]),
                    make_leg(&outs, &uploaded, 1, &row3[1]),
                    make_leg(&outs, &uploaded, 2, &row3[2]),
                ],
            )
            .map_err(|e| gpu_err("encode_q8_matmul_row_triple", e))?;
            encode_q8_matmul_row_quad(
                &enc,
                rows,
                in_features,
                &x_buf,
                [
                    make_leg(&outs, &uploaded, 0, &row4[0]),
                    make_leg(&outs, &uploaded, 1, &row4[1]),
                    make_leg(&outs, &uploaded, 2, &row4[2]),
                    make_leg(&outs, &uploaded, 3, &row4[3]),
                ],
            )
            .map_err(|e| gpu_err("encode_q8_matmul_row_quad", e))?;

            encode_q8_matmul_pair(
                &enc,
                rows,
                in_features,
                &x_buf,
                [
                    make_leg(&outs, &uploaded, 0, &disp2[0]),
                    make_leg(&outs, &uploaded, 1, &disp2[1]),
                ],
            )
            .map_err(|e| gpu_err("encode_q8_matmul_pair", e))?;
            encode_q8_matmul_triple(
                &enc,
                rows,
                in_features,
                &x_buf,
                [
                    make_leg(&outs, &uploaded, 0, &disp3[0]),
                    make_leg(&outs, &uploaded, 1, &disp3[1]),
                    make_leg(&outs, &uploaded, 2, &disp3[2]),
                ],
            )
            .map_err(|e| gpu_err("encode_q8_matmul_triple", e))?;
            encode_q8_matmul_quad(
                &enc,
                rows,
                in_features,
                &x_buf,
                [
                    make_leg(&outs, &uploaded, 0, &disp4[0]),
                    make_leg(&outs, &uploaded, 1, &disp4[1]),
                    make_leg(&outs, &uploaded, 2, &disp4[2]),
                    make_leg(&outs, &uploaded, 3, &disp4[3]),
                ],
            )
            .map_err(|e| gpu_err("encode_q8_matmul_quad", e))?;

            if let Some((ref sk2, ref sk3, ref sk4)) = skinny_sets {
                encode_q8_matmul_skinny_pair(
                    &enc,
                    rows,
                    in_features,
                    &x_buf,
                    [
                        make_leg(&outs, &uploaded, 0, &sk2[0]),
                        make_leg(&outs, &uploaded, 1, &sk2[1]),
                    ],
                )
                .map_err(|e| gpu_err("encode_q8_matmul_skinny_pair", e))?;
                encode_q8_matmul_skinny_triple(
                    &enc,
                    rows,
                    in_features,
                    &x_buf,
                    [
                        make_leg(&outs, &uploaded, 0, &sk3[0]),
                        make_leg(&outs, &uploaded, 1, &sk3[1]),
                        make_leg(&outs, &uploaded, 2, &sk3[2]),
                    ],
                )
                .map_err(|e| gpu_err("encode_q8_matmul_skinny_triple", e))?;
                encode_q8_matmul_skinny_quad(
                    &enc,
                    rows,
                    in_features,
                    &x_buf,
                    [
                        make_leg(&outs, &uploaded, 0, &sk4[0]),
                        make_leg(&outs, &uploaded, 1, &sk4[1]),
                        make_leg(&outs, &uploaded, 2, &sk4[2]),
                        make_leg(&outs, &uploaded, 3, &sk4[3]),
                    ],
                )
                .map_err(|e| gpu_err("encode_q8_matmul_skinny_quad", e))?;
            }
            enc.finish()
                .map_err(|e| gpu_err("finish q8 multi-proj", e))?;

            let mut groups_to_check: Vec<(&str, Vec<Buffer>, f32, f32)> = vec![
                ("q8_matmul_row_pair", row2, 1.0e-4, 1.0e-4),
                ("q8_matmul_row_triple", row3, 1.0e-4, 1.0e-4),
                ("q8_matmul_row_quad", row4, 1.0e-4, 1.0e-4),
                ("q8_matmul_pair", disp2, TOLERANCE_ABS, TOLERANCE_REL),
                ("q8_matmul_triple", disp3, TOLERANCE_ABS, TOLERANCE_REL),
                ("q8_matmul_quad", disp4, TOLERANCE_ABS, TOLERANCE_REL),
            ];
            if let Some((sk2, sk3, sk4)) = skinny_sets {
                groups_to_check.push(("q8_matmul_skinny_pair", sk2, TOLERANCE_ABS, TOLERANCE_REL));
                groups_to_check.push((
                    "q8_matmul_skinny_triple",
                    sk3,
                    TOLERANCE_ABS,
                    TOLERANCE_REL,
                ));
                groups_to_check.push(("q8_matmul_skinny_quad", sk4, TOLERANCE_ABS, TOLERANCE_REL));
            }

            for (prefix, bufs, tol_a, tol_r) in groups_to_check {
                for (leg, buf) in bufs.into_iter().enumerate() {
                    let label = format!(
                        "{prefix}[leg={leg}](r={rows},o={},i={in_features})",
                        outs[leg]
                    );
                    let mut got = buf.read_f32().map_err(|e| gpu_err(&label, e))?;
                    let (a, r) = check_parity(&label, &wants[leg], &mut got, tol_a, tol_r, false)?;
                    worst_abs = worst_abs.max(a);
                    worst_rel = worst_rel.max(r);
                    cases += 1;
                }
            }
        }
    }

    Ok(Q6Q8VerificationOutcome {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOLERANCE_ABS,
        tol_rel: TOLERANCE_REL,
    })
}

#[cfg(test)]
mod tests {
    use super::{pack_q6_words, pack_q8_words, unpack_q6_words, unpack_q8_words};

    #[test]
    fn q6_and_q8_pack_unpack_roundtrip_bit_for_bit() {
        let q6_vals: Vec<u8> = (0..128).map(|i| ((i * 37 + 11) & 0x3F) as u8).collect();
        let packed6 = pack_q6_words(&q6_vals);
        assert_eq!(packed6.len(), 128 * 3 / 16);
        assert_eq!(unpack_q6_words(&packed6, 128), q6_vals);

        let q8_vals: Vec<u8> = (0..128).map(|i| ((i * 73 + 29) & 0xFF) as u8).collect();
        let packed8 = pack_q8_words(&q8_vals);
        assert_eq!(packed8.len(), 128 / 4);
        assert_eq!(unpack_q8_words(&packed8, 128), q8_vals);
    }
}
