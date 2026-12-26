//! Deterministic GPU parity, alignment, N-panel, and negative-control tests
//! for GGML dense `Q8_0` and `Q5_K` kernels (`nn_ggml_dequant.metal`,
//! `nn_ggml_linear.metal`) and cross-family `f16_matmul_mma_tiled` decoupling.
//!
//! Run with Metal API validation enabled:
//! `MTL_DEBUG_LAYER=1 cargo test -p metal --test test_ggml_linear`

use std::mem::size_of;

use metal::nn::{
    encode_ggml_dequant_f16_panel, encode_ggml_embed_gather, encode_ggml_f32_to_f16,
    encode_ggml_linear, encode_ggml_linear_f16, encode_ggml_linear_f16_metal3,
    encode_ggml_linear_tensor_f16, ggml_panel_cols, required_ggml_embed_kernels,
    required_ggml_linear_kernels, Device, GgmlLinearBackend, GgmlLinearScratch, GgmlLinearShape,
    GgmlTensorTileM, GgmlWeight, GgmlWeightFormat, GpuError, HardwareTier,
    GGML_LINEAR_TENSOR_KERNELS, GGML_MAX_PANEL_COLS, GGML_Q5_K_BLOCK_BYTES, GGML_Q5_K_BLOCK_ELEMS,
    GGML_Q8_0_BLOCK_BYTES, GGML_Q8_0_BLOCK_ELEMS, GGML_TILE_COLS,
};

const TOLERANCE_F32_ABS: f64 = 1.0e-4;
const TOLERANCE_F32_REL: f64 = 2.0e-4;

// Tight parity against exact FP64 accumulation of the FP16-staged operands
// (`sum_k f64(f16(x_k)) * f64(f16(w_k))`), catching any indexing/dequant bug.
const TOLERANCE_F16_OPS_ABS: f64 = 2.0e-3;
const TOLERANCE_F16_OPS_REL: f64 = 3.0e-4;

// Analytical IEEE-754 binary16 operand-rounding envelope vs unrounded FP64
// (`6-sigma * eps_f16` scaled by `sqrt(sum_k (x_k * w_k)^2)`).
const TOLERANCE_F16_VS_F64_ABS: f64 = 2.0e-3;
const TOLERANCE_F16_VS_F64_L2: f64 = 8.0e-3;
const TOLERANCE_F16_VS_F64_REL: f64 = 5.0e-3;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | if mant != 0 { 0x7e00 } else { 0x7c00 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - new_exp) as u32;
        return sign | ((m >> shift) as u16);
    }
    let round = (mant >> 12) & 1;
    let sticky = u32::from((mant & 0x0fff) != 0);
    let lsb = (mant >> 13) & 1;
    let inc = u32::from(round != 0 && (sticky != 0 || lsb != 0));
    let h = (((new_exp as u32) << 10) | (mant >> 13)) + inc;
    sign | (h as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let f_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// Build deterministic `Q8_0` raw bytes prefixed by `prefix_bytes` poison bytes.
fn build_q8_0_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(GGML_Q8_0_BLOCK_ELEMS));
    let num_blocks = k / GGML_Q8_0_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_Q8_0_BLOCK_BYTES;
    let mut buf = vec![0xA5u8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for b in 0..num_blocks {
            let off = prefix_bytes + r * row_bytes + b * GGML_Q8_0_BLOCK_BYTES;
            let raw_d = ((rng.next_u32() % 41) as i32 - 20) as f32 * 0.0025;
            let d_bits = f32_to_f16_bits(if raw_d == 0.0 { 0.005 } else { raw_d });
            buf[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            for i in 0..GGML_Q8_0_BLOCK_ELEMS {
                let q = ((rng.next_u32() % 255) as i32 - 127) as i8;
                buf[off + 2 + i] = q as u8;
            }
        }
    }
    buf
}

/// Build deterministic `Q5_K` raw bytes prefixed by `prefix_bytes` poison bytes.
fn build_q5_k_bytes(rows: usize, k: usize, prefix_bytes: usize, seed: u64) -> Vec<u8> {
    assert!(k.is_multiple_of(GGML_Q5_K_BLOCK_ELEMS));
    let num_sb = k / GGML_Q5_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q5_K_BLOCK_BYTES;
    let mut buf = vec![0x5Au8; prefix_bytes + rows * row_bytes];
    let mut rng = SplitMix64::new(seed);
    for r in 0..rows {
        for sb in 0..num_sb {
            let off = prefix_bytes + r * row_bytes + sb * GGML_Q5_K_BLOCK_BYTES;
            let d_val = 0.0004 + ((rng.next_u32() % 15) as f32) * 0.0001;
            let dmin_val = 0.0002 + ((rng.next_u32() % 13) as f32) * 0.0001;
            buf[off..off + 2].copy_from_slice(&f32_to_f16_bits(d_val).to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(dmin_val).to_le_bytes());
            for s in 0..12 {
                buf[off + 4 + s] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..32 {
                buf[off + 16 + i] = (rng.next_u32() & 0xff) as u8;
            }
            for i in 0..128 {
                buf[off + 48 + i] = (rng.next_u32() & 0xff) as u8;
            }
        }
    }
    buf
}

fn dequant_q8_0_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_blocks = k / GGML_Q8_0_BLOCK_ELEMS;
    let row_bytes = num_blocks * GGML_Q8_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(k);
    for b in 0..num_blocks {
        let off = base_off + row * row_bytes + b * GGML_Q8_0_BLOCK_BYTES;
        let d_bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        let d = f16_bits_to_f32(d_bits) as f64;
        for i in 0..GGML_Q8_0_BLOCK_ELEMS {
            let q = bytes[off + 2 + i] as i8 as f64;
            out.push(d * q);
        }
    }
    out
}

fn dequant_q5_k_row_f64(bytes: &[u8], base_off: usize, row: usize, k: usize) -> Vec<f64> {
    let num_sb = k / GGML_Q5_K_BLOCK_ELEMS;
    let row_bytes = num_sb * GGML_Q5_K_BLOCK_BYTES;
    let mut out = vec![0.0f64; k];
    for sb in 0..num_sb {
        let off = base_off + row * row_bytes + sb * GGML_Q5_K_BLOCK_BYTES;
        let d = f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]])) as f64;
        let dmin = f16_bits_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]])) as f64;
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&bytes[off + 4..off + 16]);
        let qh = &bytes[off + 16..off + 48];
        let qs = &bytes[off + 48..off + 176];
        for is in 0..8 {
            let (sc, m) = get_scale_min_k4(is, &scales);
            let dl = d * (sc as f64);
            let ml = dmin * (m as f64);
            let p = is / 2;
            let is_hi = is & 1;
            let qh_mask = 1u8 << is;
            for l in 0..32 {
                let q_lo = if is_hi == 0 {
                    qs[p * 32 + l] & 0x0f
                } else {
                    qs[p * 32 + l] >> 4
                };
                let q_hi = if (qh[l] & qh_mask) != 0 { 16 } else { 0 };
                out[sb * 256 + is * 32 + l] = dl * ((q_lo + q_hi) as f64) - ml;
            }
        }
    }
    out
}

fn dequant_row_f64(
    format: GgmlWeightFormat,
    bytes: &[u8],
    base_off: usize,
    row: usize,
    k: usize,
) -> Vec<f64> {
    match format {
        GgmlWeightFormat::Q8_0 => dequant_q8_0_row_f64(bytes, base_off, row, k),
        GgmlWeightFormat::Q5K => dequant_q5_k_row_f64(bytes, base_off, row, k),
    }
}

fn build_x_f32(rows: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(rows * k);
    for _ in 0..(rows * k) {
        let v = ((rng.next_u32() % 201) as i32 - 100) as f32 * 0.0125;
        out.push(v);
    }
    out
}

fn buffer_from_f32_slice(dev: &Device, values: &[f32]) -> metal::nn::Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    dev.buffer_from_bytes(&bytes).unwrap()
}

fn open_ggml_device() -> Device {
    let mut kernels =
        required_ggml_linear_kernels(&GgmlWeightFormat::ALL, HardwareTier::BaselineMma);
    for k in required_ggml_embed_kernels(&GgmlWeightFormat::ALL) {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    Device::open(&kernels).expect("GGML Metal device opens cleanly")
}

fn assert_close_f32(label: &str, r: usize, c: usize, actual: f64, expected: f64, l2_norm: f64) {
    let tol = TOLERANCE_F32_ABS + TOLERANCE_F32_REL * expected.abs() + 2.0e-5 * l2_norm;
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "{label} FP32 mismatch at ({r}, {c}): got={actual}, ref={expected}, diff={}, tol={tol}",
        (actual - expected).abs()
    );
}

fn assert_close_dot(
    label: &str,
    r: usize,
    c: usize,
    actual: f64,
    x_row: &[f32],
    w_row: &[f64],
    f16_path: bool,
) {
    let mut ref_f64 = 0.0f64;
    let mut ref_f16_ops = 0.0f64;
    let mut l2_sq = 0.0f64;
    for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
        let xf = xv as f64;
        let term = xf * wv;
        ref_f64 += term;
        l2_sq += term * term;
        if f16_path {
            let xh = f16_bits_to_f32(f32_to_f16_bits(xv)) as f64;
            let wh = f16_bits_to_f32(f32_to_f16_bits(wv as f32)) as f64;
            ref_f16_ops += xh * wh;
        }
    }
    let l2_norm = l2_sq.sqrt();
    if !f16_path {
        assert_close_f32(label, r, c, actual, ref_f64, l2_norm);
        return;
    }
    let tol_ops =
        TOLERANCE_F16_OPS_ABS + TOLERANCE_F16_OPS_REL * ref_f16_ops.abs() + 1.0e-4 * l2_norm;
    assert!(
        actual.is_finite() && (actual - ref_f16_ops).abs() <= tol_ops,
        "{label} FP16-ops mismatch at ({r}, {c}): got={actual}, ref_f16_ops={ref_f16_ops}, diff={}, tol={tol_ops}",
        (actual - ref_f16_ops).abs()
    );
    let tol_f64 = TOLERANCE_F16_VS_F64_ABS
        + TOLERANCE_F16_VS_F64_L2 * l2_norm
        + TOLERANCE_F16_VS_F64_REL * ref_f64.abs();
    assert!(
        (actual - ref_f64).abs() <= tol_f64,
        "{label} FP64 envelope mismatch at ({r}, {c}): got={actual}, ref_f64={ref_f64}, diff={}, tol={tol_f64}",
        (actual - ref_f64).abs()
    );
}

fn sample_indices(len: usize, extra: &[usize]) -> Vec<usize> {
    if len <= 48 {
        return (0..len).collect();
    }
    let mut idx = vec![
        0,
        1,
        2,
        7,
        8,
        15,
        16,
        31,
        32,
        62,
        63,
        64,
        65,
        len - 2,
        len - 1,
    ];
    idx.extend_from_slice(extra);
    // Add evenly spaced interior samples.
    let step = (len / 16).max(1);
    let mut p = 0;
    while p < len {
        idx.push(p);
        p += step;
    }
    idx.retain(|&i| i < len);
    idx.sort_unstable();
    idx.dedup();
    idx
}

#[test]
fn supports_f16_matmul_mma_tiled_is_decoupled_from_apple8_wide_gemm() {
    let dev = open_ggml_device();
    assert!(
        dev.supports_f16_matmul_mma_tiled(),
        "f16_matmul_mma_tiled must be available cross-family on Apple Silicon"
    );
    let enc = dev.encode().unwrap();
    assert!(enc.supports_f16_matmul_mma_tiled());
    // On Apple10 (M5 Max), Apple8-only wide_gemm must remain false while
    // decoupled f16_matmul_mma_tiled is true.
    if dev.routing().architecture() == Some(metal::identity::GpuFamily::Apple10) {
        assert!(
            !dev.supports_wide_gemm(),
            "supports_wide_gemm must remain false on Apple10"
        );
    }
    enc.finish().unwrap();
}

#[test]
fn ggml_dequant_f16_tiled_panel_parity_with_nonzero_start_row_and_offset() {
    let dev = open_ggml_device();

    for &(format, total_n, k, byte_offset, start_row, n_panel) in &[
        (
            GgmlWeightFormat::Q8_0,
            256usize,
            288usize,
            1026usize,
            64usize,
            128usize,
        ),
        (
            GgmlWeightFormat::Q5K,
            256usize,
            512usize,
            514usize,
            128usize,
            128usize,
        ),
    ] {
        let raw = match format {
            GgmlWeightFormat::Q8_0 => build_q8_0_bytes(total_n, k, byte_offset, 0xA101),
            GgmlWeightFormat::Q5K => build_q5_k_bytes(total_n, k, byte_offset, 0xA202),
        };
        let w_buf = dev.buffer_from_bytes(&raw).unwrap();
        let out_tiled = dev.buffer(n_panel * k * size_of::<u16>()).unwrap();

        let enc = dev.encode().unwrap();
        encode_ggml_dequant_f16_panel(
            &enc,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            n_panel,
            k,
            start_row,
            &out_tiled,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_bytes = out_tiled.read_bytes();
        for local_c in 0..n_panel {
            let ref_row = dequant_row_f64(format, &raw, byte_offset, start_row + local_c, k);
            let col_tile = local_c / GGML_TILE_COLS;
            let c_in_tile = local_c % GGML_TILE_COLS;
            for (kk, &ref_val) in ref_row.iter().enumerate().take(k) {
                let elem_idx = (col_tile * k + kk) * GGML_TILE_COLS + c_in_tile;
                let h_got =
                    u16::from_le_bytes([got_bytes[elem_idx * 2], got_bytes[elem_idx * 2 + 1]]);
                let got_f64 = f16_bits_to_f32(h_got) as f64;
                let expected_f16 = f16_bits_to_f32(f32_to_f16_bits(ref_val as f32)) as f64;
                assert!(
                    (got_f64 - expected_f16).abs() <= 1.0e-3 + 1.0e-3 * expected_f16.abs(),
                    "dequant {format:?} mismatch at local_c={local_c}, k={kk}: got={got_f64}, ref={expected_f16}"
                );
            }
        }
    }
}

#[test]
fn ggml_q8_0_and_q5_k_all_regimes_unaligned_and_mod4_eq_2_parity() {
    let dev = open_ggml_device();

    // Test every M regime:
    // - M = 1 (_r1)
    // - M = 4, 8 (_r8)
    // - M = 16, 64, 128 (_m64)
    // - M = 320, 384 (N-paneled dequant_f16_tiled -> f16_matmul_mma_tiled)
    let cases: &[(
        GgmlWeightFormat,
        usize,
        usize,
        usize,
        usize,
        GgmlLinearBackend,
    )] = &[
        // Q8_0 K = 288 -> 306 B/row (% 4 == 2) + non-zero % 4 == 2 base byte_offset = 1026
        (
            GgmlWeightFormat::Q8_0,
            1,
            130,
            288,
            1026,
            GgmlLinearBackend::Q8_0GemvR1,
        ),
        (
            GgmlWeightFormat::Q8_0,
            2,
            130,
            288,
            1026,
            GgmlLinearBackend::Q8_0GemvR4,
        ),
        (
            GgmlWeightFormat::Q8_0,
            4,
            24,
            288,
            1026,
            GgmlLinearBackend::Q8_0GemvR4,
        ),
        (
            GgmlWeightFormat::Q8_0,
            8,
            130,
            288,
            1026,
            GgmlLinearBackend::Q8_0SkinnyR8,
        ),
        (
            GgmlWeightFormat::Q8_0,
            16,
            130,
            288,
            1026,
            GgmlLinearBackend::Q8_0MatmulM64,
        ),
        (
            GgmlWeightFormat::Q8_0,
            64,
            384,
            288,
            1026,
            GgmlLinearBackend::Q8_0MatmulM64,
        ),
        (
            GgmlWeightFormat::Q8_0,
            128,
            24,
            288,
            1026,
            GgmlLinearBackend::Q8_0MatmulM64,
        ),
        (
            GgmlWeightFormat::Q8_0,
            320,
            384,
            288,
            1026,
            GgmlLinearBackend::Q8_0TiledF16,
        ),
        (
            GgmlWeightFormat::Q8_0,
            384,
            130,
            288,
            1026,
            GgmlLinearBackend::Q8_0TiledF16,
        ),
        // Q5_K across all regimes + unaligned N = 24, 130, 384 + non-zero offset
        (
            GgmlWeightFormat::Q5K,
            1,
            130,
            512,
            514,
            GgmlLinearBackend::Q5KGemvR1,
        ),
        (
            GgmlWeightFormat::Q5K,
            2,
            130,
            512,
            514,
            GgmlLinearBackend::Q5KGemvR4,
        ),
        (
            GgmlWeightFormat::Q5K,
            4,
            24,
            512,
            514,
            GgmlLinearBackend::Q5KGemvR4,
        ),
        (
            GgmlWeightFormat::Q5K,
            8,
            130,
            512,
            514,
            GgmlLinearBackend::Q5KSkinnyR8,
        ),
        (
            GgmlWeightFormat::Q5K,
            16,
            130,
            512,
            514,
            GgmlLinearBackend::Q5KMatmulM64,
        ),
        (
            GgmlWeightFormat::Q5K,
            64,
            384,
            512,
            514,
            GgmlLinearBackend::Q5KMatmulM64,
        ),
        (
            GgmlWeightFormat::Q5K,
            128,
            24,
            512,
            514,
            GgmlLinearBackend::Q5KMatmulM64,
        ),
        (
            GgmlWeightFormat::Q5K,
            320,
            384,
            512,
            514,
            GgmlLinearBackend::Q5KTiledF16,
        ),
        (
            GgmlWeightFormat::Q5K,
            384,
            130,
            512,
            514,
            GgmlLinearBackend::Q5KTiledF16,
        ),
    ];

    let w_tiled_scratch = dev.buffer(4 * 1024 * 1024).unwrap();

    for (case_idx, &(format, m, n, k, byte_offset, expected_backend)) in cases.iter().enumerate() {
        let raw_w = match format {
            GgmlWeightFormat::Q8_0 => build_q8_0_bytes(n, k, byte_offset, 0x1000 + case_idx as u64),
            GgmlWeightFormat::Q5K => build_q5_k_bytes(n, k, byte_offset, 0x2000 + case_idx as u64),
        };
        let x_f32 = build_x_f32(m, k, 0x3000 + case_idx as u64);

        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
        let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
        let x_half_buf = if m >= 2 {
            Some(dev.buffer(m * k * size_of::<u16>()).unwrap())
        } else {
            None
        };

        let shape = GgmlLinearShape::new(format, m, n, k).unwrap();
        let enc = dev.encode().unwrap();
        let backend = encode_ggml_linear(
            &enc,
            shape,
            &x_buf,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            &out_buf,
            GgmlLinearScratch {
                x_half: x_half_buf.as_ref(),
                w_tiled: Some(&w_tiled_scratch),
            },
        )
        .unwrap();
        enc.finish().unwrap();

        let expected_backend = if dev.supports_ggml_linear_tensor() && m >= 9 {
            match (format, GgmlTensorTileM::for_rows(m)) {
                (GgmlWeightFormat::Q8_0, GgmlTensorTileM::M16) => GgmlLinearBackend::Q8_0TensorM16,
                (GgmlWeightFormat::Q8_0, GgmlTensorTileM::M32) => GgmlLinearBackend::Q8_0TensorM32,
                (GgmlWeightFormat::Q8_0, GgmlTensorTileM::M64) => GgmlLinearBackend::Q8_0TensorM64,
                (GgmlWeightFormat::Q5K, GgmlTensorTileM::M16) => GgmlLinearBackend::Q5KTensorM16,
                (GgmlWeightFormat::Q5K, GgmlTensorTileM::M32) => GgmlLinearBackend::Q5KTensorM32,
                (GgmlWeightFormat::Q5K, GgmlTensorTileM::M64) => GgmlLinearBackend::Q5KTensorM64,
            }
        } else {
            expected_backend
        };

        assert_eq!(
            backend, expected_backend,
            "unexpected backend for {format:?} M={m} N={n} K={k}"
        );

        let got = out_buf.read_f32().unwrap();
        assert!(
            got.iter().all(|v| v.is_finite()),
            "non-finite output for {format:?} M={m} N={n} K={k}"
        );

        let check_rows = sample_indices(m, &[0, 1, 7, 8, 63, 64, 319, 320]);
        let check_cols = sample_indices(n, &[0, 1, 15, 16, 63, 64, 127, 128, 129]);
        let f16_path = m >= 5;

        for &c in &check_cols {
            let w_row = dequant_row_f64(format, &raw_w, byte_offset, c, k);
            for &r in &check_rows {
                assert_close_dot(
                    &format!("{format:?} M={m} N={n} K={k}"),
                    r,
                    c,
                    got[r * n + c] as f64,
                    &x_f32[r * k..(r + 1) * k],
                    &w_row,
                    f16_path,
                );
            }
        }
    }
}

#[test]
fn ggml_canonical_shapes_and_multipanel_lm_head_parity() {
    let dev = open_ggml_device();

    // Canonical dense shapes across Q8_0 and Q5_K at decode (M=1) and block (M=16):
    // 5120->1280, 1280->32768, 5120->512, 8192->5120, 6144->25600.
    let canonical_shapes: &[(usize, usize)] = &[
        (5120, 1280),
        (1280, 32768),
        (5120, 512),
        (8192, 5120),
        (6144, 25600),
    ];

    for &format in &GgmlWeightFormat::ALL {
        for &(k, n) in canonical_shapes {
            let byte_offset = 64usize;
            let raw_w = match format {
                GgmlWeightFormat::Q8_0 => build_q8_0_bytes(n, k, byte_offset, (k ^ n) as u64),
                GgmlWeightFormat::Q5K => build_q5_k_bytes(n, k, byte_offset, (k ^ n ^ 0x55) as u64),
            };
            let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();

            for &m in &[1usize, 16usize] {
                let x_f32 = build_x_f32(m, k, (m * 997 + k) as u64);
                let x_buf = buffer_from_f32_slice(&dev, &x_f32);
                let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
                let x_half = if m >= 2 {
                    Some(dev.buffer(m * k * size_of::<u16>()).unwrap())
                } else {
                    None
                };

                let enc = dev.encode().unwrap();
                encode_ggml_linear(
                    &enc,
                    GgmlLinearShape::new(format, m, n, k).unwrap(),
                    &x_buf,
                    GgmlWeight::new(format, &w_buf, byte_offset as u64),
                    &out_buf,
                    GgmlLinearScratch {
                        x_half: x_half.as_ref(),
                        w_tiled: None,
                    },
                )
                .unwrap();
                enc.finish().unwrap();

                let got = out_buf.read_f32().unwrap();
                assert!(got.iter().all(|v| v.is_finite()));
                let check_rows = sample_indices(m, &[0, 1, 7, 15]);
                let check_cols = sample_indices(n, &[0, 63, 64, 511, 1279, 16383, 16384, n - 1]);
                for &c in &check_cols {
                    let w_row = dequant_row_f64(format, &raw_w, byte_offset, c, k);
                    for &r in &check_rows {
                        assert_close_dot(
                            &format!("canonical {format:?} ({k}->{n}) M={m}"),
                            r,
                            c,
                            got[r * n + c] as f64,
                            &x_f32[r * k..(r + 1) * k],
                            &w_row,
                            m >= 2,
                        );
                    }
                }
            }
        }
    }

    // Multi-panel lm_head simulation (`N > 16,384`):
    // - N = 20,000, K = 512 (panel 0: 0..16384, panel 1: 16384..19968, direct _m64 tail: 19968..20000)
    // - N = 20,032, K = 512 (panel 0: 0..16384, panel 1: 16384..20032, exact 64-col multiple)
    let m_wide = 320usize;
    let k_lm = 512usize;
    // Scratch sized for 16,384 cols x 512 x 2 B = 16 MiB (forces multi-panel split at 16,384).
    let w_tiled_scratch = dev
        .buffer(GGML_MAX_PANEL_COLS * k_lm * size_of::<u16>())
        .unwrap();
    assert_eq!(
        ggml_panel_cols(20_000, k_lm, w_tiled_scratch.len()),
        GGML_MAX_PANEL_COLS
    );

    for &format in &GgmlWeightFormat::ALL {
        for &n_lm in &[20_000usize, 20_032usize] {
            let byte_offset = 128usize;
            let raw_w = match format {
                GgmlWeightFormat::Q8_0 => {
                    build_q8_0_bytes(n_lm, k_lm, byte_offset, 0xFACE + n_lm as u64)
                }
                GgmlWeightFormat::Q5K => {
                    build_q5_k_bytes(n_lm, k_lm, byte_offset, 0xBEEF + n_lm as u64)
                }
            };
            let x_f32 = build_x_f32(m_wide, k_lm, 0xCAFE);
            let x_buf = buffer_from_f32_slice(&dev, &x_f32);
            let x_half = dev.buffer(m_wide * k_lm * size_of::<u16>()).unwrap();
            let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
            let out_buf = dev.buffer(m_wide * n_lm * size_of::<f32>()).unwrap();

            let enc = dev.encode().unwrap();
            let backend = encode_ggml_linear(
                &enc,
                GgmlLinearShape::new(format, m_wide, n_lm, k_lm).unwrap(),
                &x_buf,
                GgmlWeight::new(format, &w_buf, byte_offset as u64),
                &out_buf,
                GgmlLinearScratch {
                    x_half: Some(&x_half),
                    w_tiled: Some(&w_tiled_scratch),
                },
            )
            .unwrap();
            enc.finish().unwrap();

            let expected_backend = if dev.supports_ggml_linear_tensor() {
                match format {
                    GgmlWeightFormat::Q8_0 => GgmlLinearBackend::Q8_0TensorM64,
                    GgmlWeightFormat::Q5K => GgmlLinearBackend::Q5KTensorM64,
                }
            } else {
                match format {
                    GgmlWeightFormat::Q8_0 => GgmlLinearBackend::Q8_0TiledF16,
                    GgmlWeightFormat::Q5K => GgmlLinearBackend::Q5KTiledF16,
                }
            };
            assert_eq!(backend, expected_backend);

            // Also explicitly verify the universal Metal 3.1 multi-panel tiled path
            // on Apple10 hosts so Metal 3.1 regression coverage never goes dark.
            let got_m3 = if dev.supports_ggml_linear_tensor() {
                let out_m3 = dev.buffer(m_wide * n_lm * size_of::<f32>()).unwrap();
                let enc_m3 = dev.encode().unwrap();
                let m3_backend = encode_ggml_linear_f16_metal3(
                    &enc_m3,
                    GgmlLinearShape::new(format, m_wide, n_lm, k_lm).unwrap(),
                    &x_half,
                    GgmlWeight::new(format, &w_buf, byte_offset as u64),
                    &out_m3,
                    Some(&w_tiled_scratch),
                )
                .unwrap();
                enc_m3.finish().unwrap();
                assert_eq!(
                    m3_backend,
                    match format {
                        GgmlWeightFormat::Q8_0 => GgmlLinearBackend::Q8_0TiledF16,
                        GgmlWeightFormat::Q5K => GgmlLinearBackend::Q5KTiledF16,
                    }
                );
                let vals = out_m3.read_f32().unwrap();
                assert!(vals.iter().all(|v| v.is_finite()));
                Some(vals)
            } else {
                None
            };

            let got = out_buf.read_f32().unwrap();
            assert!(got.iter().all(|v| v.is_finite()));

            // Verify across panel boundary (16383, 16384, 16385) and unaligned tail (19967, 19968, 19999).
            let boundary_cols = [
                0,
                1,
                63,
                64,
                16_382,
                16_383,
                16_384,
                16_385,
                19_967,
                19_968,
                19_969,
                n_lm - 2,
                n_lm - 1,
            ];
            let check_rows = [0, 1, 63, 64, 191, 255, 256, 318, 319];
            for &c in &boundary_cols {
                let w_row = dequant_row_f64(format, &raw_w, byte_offset, c, k_lm);
                for &r in &check_rows {
                    assert_close_dot(
                        &format!("lm_head {format:?} N={n_lm} K={k_lm}"),
                        r,
                        c,
                        got[r * n_lm + c] as f64,
                        &x_f32[r * k_lm..(r + 1) * k_lm],
                        &w_row,
                        true,
                    );
                    if let Some(ref m3) = got_m3 {
                        assert_close_dot(
                            &format!("lm_head_m3 {format:?} N={n_lm} K={k_lm}"),
                            r,
                            c,
                            m3[r * n_lm + c] as f64,
                            &x_f32[r * k_lm..(r + 1) * k_lm],
                            &w_row,
                            true,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn ggml_embed_gather_q8_0_and_q5_k_parity_and_oob_safety() {
    let dev = open_ggml_device();

    for &(format, vocab_size, hidden_size, byte_offset) in &[
        (GgmlWeightFormat::Q8_0, 64usize, 288usize, 1026usize),
        (GgmlWeightFormat::Q5K, 64usize, 512usize, 514usize),
    ] {
        let raw_w = match format {
            GgmlWeightFormat::Q8_0 => {
                build_q8_0_bytes(vocab_size, hidden_size, byte_offset, 0xE101)
            }
            GgmlWeightFormat::Q5K => build_q5_k_bytes(vocab_size, hidden_size, byte_offset, 0xE202),
        };
        // Include duplicate tokens, boundary tokens, and one OOB token (99 -> must zero).
        let token_ids: Vec<u32> = vec![0, 17, 63, 17, 99, 5];
        let token_bytes: Vec<u8> = token_ids.iter().flat_map(|t| t.to_le_bytes()).collect();

        let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
        let tok_buf = dev.buffer_from_bytes(&token_bytes).unwrap();
        let out_buf = dev
            .buffer(token_ids.len() * hidden_size * size_of::<f32>())
            .unwrap();

        let enc = dev.encode().unwrap();
        encode_ggml_embed_gather(
            &enc,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            &tok_buf,
            &out_buf,
            token_ids.len(),
            hidden_size,
            vocab_size,
        )
        .unwrap();
        enc.finish().unwrap();

        let got = out_buf.read_f32().unwrap();
        for (t, &tok) in token_ids.iter().enumerate() {
            if (tok as usize) >= vocab_size {
                for h in 0..hidden_size {
                    assert_eq!(
                        got[t * hidden_size + h],
                        0.0,
                        "OOB token {tok} must produce 0.0 at h={h}"
                    );
                }
            } else {
                let ref_row =
                    dequant_row_f64(format, &raw_w, byte_offset, tok as usize, hidden_size);
                for h in 0..hidden_size {
                    assert_close_f32(
                        &format!("embed {format:?} tok={tok}"),
                        t,
                        h,
                        got[t * hidden_size + h] as f64,
                        ref_row[h],
                        0.0,
                    );
                }
            }
        }
    }
}

#[test]
fn ggml_negative_control_perturbation_and_invalid_inputs_rejected() {
    let dev = open_ggml_device();

    // 1. Perturbing a single weight byte MUST break FP64 parity for both Q8_0 and Q5_K.
    for &(format, k, perturb_rel_off) in &[
        (GgmlWeightFormat::Q8_0, 288usize, 10usize),
        (GgmlWeightFormat::Q5K, 512usize, 60usize),
    ] {
        let m = 16usize;
        let n = 64usize;
        let byte_offset = 66usize;
        let raw_w = match format {
            GgmlWeightFormat::Q8_0 => build_q8_0_bytes(n, k, byte_offset, 0x9001),
            GgmlWeightFormat::Q5K => build_q5_k_bytes(n, k, byte_offset, 0x9002),
        };
        let mut corrupted_w = raw_w.clone();
        corrupted_w[byte_offset + perturb_rel_off] ^= 0xFF;

        let x_f32 = build_x_f32(m, k, 0x9003);
        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
        let w_bad_buf = dev.buffer_from_bytes(&corrupted_w).unwrap();
        let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();

        let enc = dev.encode().unwrap();
        encode_ggml_linear(
            &enc,
            GgmlLinearShape::new(format, m, n, k).unwrap(),
            &x_buf,
            GgmlWeight::new(format, &w_bad_buf, byte_offset as u64),
            &out_buf,
            GgmlLinearScratch {
                x_half: Some(&x_half),
                w_tiled: None,
            },
        )
        .unwrap();
        enc.finish().unwrap();

        let got = out_buf.read_f32().unwrap();
        let w_ref = dequant_row_f64(format, &raw_w, byte_offset, 0, k);
        let mut max_err = 0.0f64;
        for r in 0..m {
            let mut ref_sum = 0.0f64;
            for kk in 0..k {
                ref_sum += (x_f32[r * k + kk] as f64) * w_ref[kk];
            }
            max_err = max_err.max((got[r * n] as f64 - ref_sum).abs());
        }
        assert!(
            max_err > TOLERANCE_F16_OPS_ABS * 5.0,
            "negative control failed for {format:?}: perturbed weight produced max_err={max_err}"
        );
    }

    // 2. Invalid shapes / odd byte offset / missing scratch must fail cleanly without panicking.
    assert!(GgmlLinearShape::new(GgmlWeightFormat::Q8_0, 0, 64, 32).is_err());
    assert!(GgmlLinearShape::new(GgmlWeightFormat::Q8_0, 1, 64, 30).is_err());
    assert!(GgmlLinearShape::new(GgmlWeightFormat::Q5K, 1, 64, 128).is_err());

    let dummy_w = dev.buffer(4096).unwrap();
    let dummy_x = dev.buffer(1024).unwrap();
    let dummy_out = dev.buffer(1024).unwrap();
    let enc = dev.encode().unwrap();
    // Odd byte_offset rejected.
    assert!(encode_ggml_linear(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, 1, 8, 32).unwrap(),
        &dummy_x,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &dummy_w, 3),
        &dummy_out,
        GgmlLinearScratch::default(),
    )
    .is_err());
    // Missing x_half for rows >= 5 rejected.
    assert!(encode_ggml_linear(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, 5, 8, 32).unwrap(),
        &dummy_x,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &dummy_w, 0),
        &dummy_out,
        GgmlLinearScratch::default(),
    )
    .is_err());
    enc.finish().unwrap();
}

#[test]
fn ggml_even_out_features_rejects_4_byte_only_out_slice_and_allows_odd() {
    let dev = open_ggml_device();
    let k = 32usize;
    let rows_m64 = 64usize;
    let rows_tiled = 320usize;
    let even_n = 64usize;
    let odd_n = 65usize;

    let raw_w = build_q8_0_bytes(odd_n, k, 0, 0xD101);
    let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
    let x_f32 = build_x_f32(rows_tiled, k, 0xD102);
    let x_buf = buffer_from_f32_slice(&dev, &x_f32);
    let x_half = dev.buffer(rows_tiled * k * size_of::<u16>()).unwrap();
    let w_tiled = dev.buffer(even_n * k * size_of::<u16>()).unwrap();

    // Allocate extra 8 bytes so a +4-byte byte_slice (`span.start % 8 == 4`) has full length.
    let out_backing = dev
        .buffer(rows_tiled * odd_n * size_of::<f32>() + size_of::<[f32; 2]>())
        .unwrap();
    let out_4byte_only = out_backing
        .byte_slice(size_of::<f32>(), rows_tiled * odd_n * size_of::<f32>())
        .unwrap();

    let enc = dev.encode().unwrap();

    // Even out_features (64) on both direct `_m64` and tiled `f16_matmul_mma_tiled`
    // paths issues `float2` stores and must reject `span.start % 8 == 4`.
    let err_direct = encode_ggml_linear(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, rows_m64, even_n, k).unwrap(),
        &x_buf,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &w_buf, 0),
        &out_4byte_only,
        GgmlLinearScratch {
            x_half: Some(&x_half),
            w_tiled: None,
        },
    );
    assert!(
        matches!(err_direct, Err(GpuError::Encode(_))),
        "expected Err(GpuError::Encode(_)) for even out_features with 4-byte-aligned out slice, got {err_direct:?}"
    );

    let err_tiled = encode_ggml_linear_f16(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, rows_tiled, even_n, k).unwrap(),
        &x_half,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &w_buf, 0),
        &out_4byte_only,
        Some(&w_tiled),
    );
    assert!(
        matches!(err_tiled, Err(GpuError::Encode(_))),
        "expected Err(GpuError::Encode(_)) for tiled even out_features with 4-byte-aligned out slice, got {err_tiled:?}"
    );

    // Odd out_features (65) uses scalar `float` stores and accepts 4-byte alignment.
    let backend_odd = encode_ggml_linear(
        &enc,
        GgmlLinearShape::new(GgmlWeightFormat::Q8_0, rows_m64, odd_n, k).unwrap(),
        &x_buf,
        GgmlWeight::new(GgmlWeightFormat::Q8_0, &w_buf, 0),
        &out_4byte_only,
        GgmlLinearScratch {
            x_half: Some(&x_half),
            w_tiled: None,
        },
    )
    .expect("odd out_features must accept 4-byte-aligned out slice");
    let expected_odd = if dev.supports_ggml_linear_tensor() {
        GgmlLinearBackend::Q8_0TensorM64
    } else {
        GgmlLinearBackend::Q8_0MatmulM64
    };
    assert_eq!(backend_odd, expected_odd);

    enc.finish().unwrap();
}

#[test]
fn ggml_q5_k_grouped_gemv_r1_and_r4_parity() {
    use metal::nn::encode_ggml_q5_k_grouped_gemv;

    let dev = open_ggml_device();
    let num_groups = 8usize;
    let in_features = 512usize;
    let out_features = 130usize;
    let byte_offset = 514usize;
    let raw_w = build_q5_k_bytes(num_groups * out_features, in_features, byte_offset, 0x9911);
    let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();

    for &rows in &[1usize, 2usize, 3usize, 4usize] {
        let x_f32 = build_x_f32(rows * num_groups, in_features, 0x7700 + rows as u64);
        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let out_buf = dev
            .buffer(rows * num_groups * out_features * size_of::<f32>())
            .unwrap();

        let enc = dev.encode().unwrap();
        encode_ggml_q5_k_grouped_gemv(
            &enc,
            rows,
            num_groups,
            out_features,
            in_features,
            &x_buf,
            GgmlWeight::new(GgmlWeightFormat::Q5K, &w_buf, byte_offset as u64),
            &out_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let got = out_buf.read_f32().unwrap();
        assert!(got.iter().all(|v| v.is_finite()));
        for g in [0usize, 3, num_groups - 1] {
            for c in [0usize, 1, 15, 16, out_features - 1] {
                let w_row = dequant_row_f64(
                    GgmlWeightFormat::Q5K,
                    &raw_w,
                    byte_offset,
                    g * out_features + c,
                    in_features,
                );
                for r in 0..rows {
                    let io_row = r * num_groups + g;
                    assert_close_dot(
                        &format!("grouped Q5K rows={rows} g={g}"),
                        r,
                        c,
                        got[io_row * out_features + c] as f64,
                        &x_f32[io_row * in_features..(io_row + 1) * in_features],
                        &w_row,
                        false,
                    );
                }
            }
        }
    }
}

#[test]
fn ggml_linear_tensor_pso_occupancy_and_sram_limits() {
    let dev = open_ggml_device();
    let enc = dev.encode().unwrap();
    assert_eq!(
        dev.supports_ggml_linear_tensor(),
        enc.supports_ggml_linear_tensor(),
        "Device and Encoder supports_ggml_linear_tensor must match symmetrically"
    );
    enc.finish().unwrap();

    if !dev.supports_ggml_linear_tensor() {
        return;
    }

    for &kernel in GGML_LINEAR_TENSOR_KERNELS {
        let max_tg = dev
            .max_threads_per_threadgroup(kernel)
            .expect("Apple10 GGML linear tensor PSO compiled");
        let sram = dev
            .kernel_static_threadgroup_memory_length(kernel)
            .expect("Apple10 GGML linear tensor PSO static TG memory");
        println!("{kernel}: max_threads_per_threadgroup={max_tg}, static_tg_mem={sram} B");
        assert!(
            max_tg >= 256,
            "{kernel} occupancy regression: maxTotalThreadsPerThreadgroup={max_tg} < 256"
        );
        assert!(
            sram <= 4_608,
            "{kernel} TG SRAM regression: static_threadgroup_memory_length={sram} > 4608"
        );
    }
}

#[test]
fn ggml_linear_tensor_all_tiles_unaligned_stride_start_row_and_nan_tail_immunity() {
    let dev = open_ggml_device();
    if !dev.supports_ggml_linear_tensor() {
        return;
    }

    // Cover every required M across all three tiles (M16, M32, M64), unaligned N,
    // % 4 == 2 row stride (Q8_0 K = 288 -> 306 B/row) & byte_offset, non-zero
    // start_row, custom out_stride with sentinel guard, and 0x7E00 NaN-poisoned
    // padded activation rows at `M..padded_M`.
    let cases: &[(
        GgmlWeightFormat,
        usize,
        usize,
        usize,
        usize,
        GgmlTensorTileM,
    )] = &[
        (
            GgmlWeightFormat::Q8_0,
            9,
            130,
            288,
            1026,
            GgmlTensorTileM::M16,
        ),
        (
            GgmlWeightFormat::Q8_0,
            16,
            73,
            288,
            1026,
            GgmlTensorTileM::M16,
        ),
        (
            GgmlWeightFormat::Q8_0,
            31,
            130,
            288,
            1026,
            GgmlTensorTileM::M32,
        ),
        (
            GgmlWeightFormat::Q8_0,
            32,
            192,
            288,
            1026,
            GgmlTensorTileM::M32,
        ),
        (
            GgmlWeightFormat::Q8_0,
            64,
            130,
            288,
            1026,
            GgmlTensorTileM::M64,
        ),
        (
            GgmlWeightFormat::Q8_0,
            129,
            130,
            288,
            1026,
            GgmlTensorTileM::M64,
        ),
        (
            GgmlWeightFormat::Q8_0,
            320,
            130,
            288,
            1026,
            GgmlTensorTileM::M64,
        ),
        (
            GgmlWeightFormat::Q8_0,
            512,
            73,
            288,
            1026,
            GgmlTensorTileM::M64,
        ),
        (
            GgmlWeightFormat::Q5K,
            9,
            130,
            512,
            514,
            GgmlTensorTileM::M16,
        ),
        (
            GgmlWeightFormat::Q5K,
            16,
            73,
            512,
            514,
            GgmlTensorTileM::M16,
        ),
        (
            GgmlWeightFormat::Q5K,
            31,
            130,
            512,
            514,
            GgmlTensorTileM::M32,
        ),
        (
            GgmlWeightFormat::Q5K,
            32,
            192,
            512,
            514,
            GgmlTensorTileM::M32,
        ),
        (
            GgmlWeightFormat::Q5K,
            64,
            130,
            512,
            514,
            GgmlTensorTileM::M64,
        ),
        (
            GgmlWeightFormat::Q5K,
            129,
            130,
            512,
            514,
            GgmlTensorTileM::M64,
        ),
        (
            GgmlWeightFormat::Q5K,
            320,
            130,
            512,
            514,
            GgmlTensorTileM::M64,
        ),
        (
            GgmlWeightFormat::Q5K,
            512,
            73,
            512,
            514,
            GgmlTensorTileM::M64,
        ),
    ];

    let start_row = 37usize;
    let sentinel = -123_456.75f32;

    for (idx, &(format, m, n, k, byte_offset, tile_m)) in cases.iter().enumerate() {
        let total_w_rows = start_row + n + 11;
        let raw_w = match format {
            GgmlWeightFormat::Q8_0 => {
                build_q8_0_bytes(total_w_rows, k, byte_offset, 0x5100 + idx as u64)
            }
            GgmlWeightFormat::Q5K => {
                build_q5_k_bytes(total_w_rows, k, byte_offset, 0x6100 + idx as u64)
            }
        };
        let x_f32 = build_x_f32(m, k, 0x7100 + idx as u64);

        // Pad `x_half` up to the next tile_m boundary (plus an extra tile) and
        // poison every row `>= m` with `0x7E00` (FP16 quiet NaN).
        let bm = tile_m.tile_rows();
        let padded_m = m.div_ceil(bm) * bm + bm;
        let mut x_half_bytes = vec![0u8; padded_m * k * size_of::<u16>()];
        for (i, &v) in x_f32.iter().enumerate() {
            let h = f32_to_f16_bits(v).to_le_bytes();
            x_half_bytes[i * 2] = h[0];
            x_half_bytes[i * 2 + 1] = h[1];
        }
        for elem in (m * k)..(padded_m * k) {
            let nan_h = 0x7E00u16.to_le_bytes();
            x_half_bytes[elem * 2] = nan_h[0];
            x_half_bytes[elem * 2 + 1] = nan_h[1];
        }

        let out_stride = n + 29;
        let out_init = vec![sentinel; m * out_stride];
        let x_half_buf = dev.buffer_from_bytes(&x_half_bytes).unwrap();
        let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
        let out_buf = buffer_from_f32_slice(&dev, &out_init);

        let enc = dev.encode().unwrap();
        encode_ggml_linear_tensor_f16(
            &enc,
            GgmlLinearShape::new(format, m, n, k).unwrap(),
            &x_half_buf,
            GgmlWeight::new(format, &w_buf, byte_offset as u64),
            &out_buf,
            start_row,
            out_stride,
            tile_m,
        )
        .unwrap();
        enc.finish().unwrap();

        let got = out_buf.read_f32().unwrap();
        // Zero NaN contamination across all output elements and sentinel columns untouched.
        for r in 0..m {
            for c in 0..n {
                assert!(
                    got[r * out_stride + c].is_finite(),
                    "0x7E00 NaN tail leaked into ({r}, {c}) for {format:?} M={m} N={n} {tile_m:?}"
                );
            }
            for c in n..out_stride {
                assert_eq!(
                    got[r * out_stride + c],
                    sentinel,
                    "out_stride sentinel overwritten at ({r}, {c}) for {format:?} M={m} N={n}"
                );
            }
        }

        let check_rows = sample_indices(m, &[0, 1, 8, 15, 16, 30, 31, 63, 64, 128, m - 1]);
        let check_cols = sample_indices(n, &[0, 1, 63, 64, n - 2, n - 1]);
        for &c in &check_cols {
            let w_row = dequant_row_f64(format, &raw_w, byte_offset, start_row + c, k);
            for &r in &check_rows {
                assert_close_dot(
                    &format!("tensor {format:?} {tile_m:?} M={m} N={n} K={k}"),
                    r,
                    c,
                    got[r * out_stride + c] as f64,
                    &x_f32[r * k..(r + 1) * k],
                    &w_row,
                    true,
                );
            }
        }
    }
}

#[test]
fn ggml_linear_tensor_no_w_tiled_scratch_and_over_4gib_u64_offset() {
    let dev = open_ggml_device();
    if !dev.supports_ggml_linear_tensor() {
        return;
    }

    // 1. M >= 320 must succeed on Apple10+ with `w_tiled: None` (zero 160 MiB scratch).
    for &(format, k) in &[
        (GgmlWeightFormat::Q8_0, 288usize),
        (GgmlWeightFormat::Q5K, 512usize),
    ] {
        let m = 320usize;
        let n = 130usize;
        let raw_w = match format {
            GgmlWeightFormat::Q8_0 => build_q8_0_bytes(n, k, 66, 0x8101),
            GgmlWeightFormat::Q5K => build_q5_k_bytes(n, k, 66, 0x8102),
        };
        let x_f32 = build_x_f32(m, k, 0x8103);
        let x_buf = buffer_from_f32_slice(&dev, &x_f32);
        let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
        let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
        let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();

        let enc = dev.encode().unwrap();
        let backend = encode_ggml_linear(
            &enc,
            GgmlLinearShape::new(format, m, n, k).unwrap(),
            &x_buf,
            GgmlWeight::new(format, &w_buf, 66),
            &out_buf,
            GgmlLinearScratch {
                x_half: Some(&x_half),
                w_tiled: None,
            },
        )
        .unwrap();
        enc.finish().unwrap();

        assert_eq!(
            backend,
            match format {
                GgmlWeightFormat::Q8_0 => GgmlLinearBackend::Q8_0TensorM64,
                GgmlWeightFormat::Q5K => GgmlLinearBackend::Q5KTensorM64,
            }
        );

        let got = out_buf.read_f32().unwrap();
        for c in [0usize, 63, 64, n - 1] {
            let w_row = dequant_row_f64(format, &raw_w, 66, c, k);
            for r in [0usize, 63, 64, 319] {
                assert_close_dot(
                    &format!("no-scratch M=320 {format:?}"),
                    r,
                    c,
                    got[r * n + c] as f64,
                    &x_f32[r * k..(r + 1) * k],
                    &w_row,
                    true,
                );
            }
        }
    }

    // 2. High-32-bit (> 4 GiB) u64 offset bounds check and live GPU execution.
    let over_4gib_off: u64 = (1u64 << 32) + 1026; // > 4 GiB and % 4 == 2
    for &(format, k) in &[
        (GgmlWeightFormat::Q8_0, 288usize),
        (GgmlWeightFormat::Q5K, 512usize),
    ] {
        let m = 16usize;
        let n = 70usize;
        let tensor_bytes = format.tensor_bytes(n, k).unwrap();
        let small_w = dev.buffer(tensor_bytes + 2048).unwrap();
        let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
        let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();

        // Must reject > 4 GiB offset against a small buffer (proves no u32 truncation).
        let enc = dev.encode().unwrap();
        let err = encode_ggml_linear_tensor_f16(
            &enc,
            GgmlLinearShape::new(format, m, n, k).unwrap(),
            &x_half,
            GgmlWeight::new(format, &small_w, over_4gib_off),
            &out_buf,
            0,
            n,
            GgmlTensorTileM::M16,
        );
        enc.finish().unwrap();
        assert!(
            matches!(err, Err(GpuError::Encode(_))),
            "high-32-bit >4 GiB offset must fail bounds check on small buffer for {format:?}"
        );

        // Execute live GPU matmul2d reading from byte_offset = (1 << 32) + 1026
        // inside a demand-paged > 4 GiB shared buffer when device maxBufferLength permits.
        let total_len = (over_4gib_off as usize) + tensor_bytes;
        if dev.max_buffer_length() >= total_len {
            let raw_w = match format {
                GgmlWeightFormat::Q8_0 => build_q8_0_bytes(n, k, 0, 0x9201),
                GgmlWeightFormat::Q5K => build_q5_k_bytes(n, k, 0, 0x9202),
            };
            let x_f32 = build_x_f32(m, k, 0x9203);
            let x_f32_buf = buffer_from_f32_slice(&dev, &x_f32);
            let mut large_w = dev.buffer(total_len).unwrap();
            large_w.write_range(over_4gib_off as usize, &raw_w).unwrap();

            let enc = dev.encode().unwrap();
            encode_ggml_f32_to_f16(&enc, m, k, &x_f32_buf, &x_half).unwrap();
            encode_ggml_linear_tensor_f16(
                &enc,
                GgmlLinearShape::new(format, m, n, k).unwrap(),
                &x_half,
                GgmlWeight::new(format, &large_w, over_4gib_off),
                &out_buf,
                0,
                n,
                GgmlTensorTileM::M16,
            )
            .unwrap();
            enc.finish().unwrap();

            let got = out_buf.read_f32().unwrap();
            for c in [0usize, 1, 63, 64, n - 1] {
                let w_row = dequant_row_f64(format, &raw_w, 0, c, k);
                for r in [0usize, 7, 15] {
                    assert_close_dot(
                        &format!(">4GiB offset {format:?}"),
                        r,
                        c,
                        got[r * n + c] as f64,
                        &x_f32[r * k..(r + 1) * k],
                        &w_row,
                        true,
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "GPU Roofline microbenchmark; run with cargo test --release -p metal --test test_ggml_linear bench_ggml_dense_metal4_vs_metal3 -- --ignored --nocapture"]
fn bench_ggml_dense_metal4_vs_metal3() {
    use std::time::Instant;

    let dev = open_ggml_device();
    assert!(
        dev.supports_ggml_linear_tensor(),
        "benchmark requires Apple10+ Metal 4 nn_ggml_linear_tensor"
    );

    const WARMUP: usize = 6;
    const ITERS: usize = 21;
    let k = 5120usize;
    let ns = [2304usize, 5120, 32768];
    let ms = [8usize, 16, 32, 64, 128, 320, 512, 1024];
    let w_tiled_scratch = dev.buffer(160 * 1024 * 1024).unwrap();

    println!(
        "{:<6} {:>6} {:>6} {:>6} | {:>10} {:>8} | {:>10} {:>8} | {:>8}",
        "fmt", "M", "N", "K", "M3_us", "M3_TF", "M4_us", "M4_TF", "speedup"
    );

    for &format in &GgmlWeightFormat::ALL {
        for &n in &ns {
            let raw_w = match format {
                GgmlWeightFormat::Q8_0 => build_q8_0_bytes(n, k, 0, 0xBEEF + n as u64),
                GgmlWeightFormat::Q5K => build_q5_k_bytes(n, k, 0, 0xCAFE + n as u64),
            };
            let w_buf = dev.buffer_from_bytes(&raw_w).unwrap();
            let weight = GgmlWeight::new(format, &w_buf, 0);

            for &m in &ms {
                let x_f32 = build_x_f32(m, k, 0x1234 + m as u64);
                let x_buf = buffer_from_f32_slice(&dev, &x_f32);
                let x_half = dev.buffer(m * k * size_of::<u16>()).unwrap();
                let out_buf = dev.buffer(m * n * size_of::<f32>()).unwrap();
                let shape = GgmlLinearShape::new(format, m, n, k).unwrap();

                let enc = dev.encode().unwrap();
                encode_ggml_f32_to_f16(&enc, m, k, &x_buf, &x_half).unwrap();
                enc.finish().unwrap();

                let time_median_us = |is_m4: bool, tile_m: GgmlTensorTileM| -> f64 {
                    let mut samples = Vec::with_capacity(ITERS);
                    for it in 0..(WARMUP + ITERS) {
                        let t0 = Instant::now();
                        let enc = dev.encode().unwrap();
                        if is_m4 {
                            encode_ggml_linear_tensor_f16(
                                &enc, shape, &x_half, weight, &out_buf, 0, n, tile_m,
                            )
                            .unwrap();
                        } else {
                            encode_ggml_linear_f16_metal3(
                                &enc,
                                shape,
                                &x_half,
                                weight,
                                &out_buf,
                                Some(&w_tiled_scratch),
                            )
                            .unwrap();
                        }
                        enc.finish().unwrap();
                        if it >= WARMUP {
                            samples.push(t0.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                    samples.sort_by(|a, b| a.total_cmp(b));
                    samples[samples.len() / 2]
                };

                let tile = GgmlTensorTileM::for_rows(m);
                let m3_us = time_median_us(false, tile);
                let m4_us = time_median_us(true, tile);
                let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
                let m3_tf = flops / (m3_us * 1e6);
                let m4_tf = flops / (m4_us * 1e6);
                let speedup = m3_us / m4_us;
                println!(
                    "{:<6} {:>6} {:>6} {:>6} | {:>10.1} {:>8.2} | {:>10.1} {:>8.2} | {:>7.2}x",
                    format.as_str(),
                    m,
                    n,
                    k,
                    m3_us,
                    m3_tf,
                    m4_us,
                    m4_tf,
                    speedup
                );
            }
        }
    }
}
