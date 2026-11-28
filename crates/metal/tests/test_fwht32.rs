//! GPU numerical parity and negative-control tests for register-only Block-32
//! Walsh-Hadamard Transform (`nn_fwht32.metal`).
//!
//! Reference: exact `f64` Sylvester Walsh-Hadamard matrix
//! `H_32[i, j] = (-1)^popcount(i & j) / sqrt(32)`, matching `uzu`'s exact sign
//! order:
//! - Input RHT:  `H_32 * (input_signs ⊙ x)`
//! - Output RHT: `output_signs ⊙ (H_32 * y)`

use metal::nn::{
    encode_f32_to_i8_g64, encode_fwht32_bf16_swiglu_fwht32_to_i8_g64, encode_fwht32_in_f32,
    encode_fwht32_in_to_f16, encode_fwht32_in_to_f16_rowsums, encode_fwht32_in_to_i8_g64,
    encode_fwht32_out_add_f32, encode_fwht32_out_f32, encode_fwht32_out_split_ba_f32,
    encode_fwht32_swiglu_fwht32_f32, encode_fwht32_swiglu_fwht32_to_f16,
    encode_fwht32_swiglu_fwht32_to_f16_rowsums, encode_mul_sigmoid_fwht32_in_to_f16_rowsums,
    encode_mul_sigmoid_fwht32_in_to_i8_g64, encode_skinny_f32_to_f16_rowsums, pack_fwht32_signs,
    skinny_padded_rows, skinny_row_sums_bytes, w4a8_codes_bytes, w4a8_scales_bytes, Buffer, Device,
    F32_TO_I8_G64_KERNEL, FWHT32_KERNELS, SKINNY_F32_TO_F16_ROWSUMS_KERNEL,
};

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

fn gen_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            let bits = (lcg_next(&mut s) >> 40) as f64 / ((1u64 << 24) as f64);
            ((bits * 2.0 - 1.0) * 3.5) as f32
        })
        .collect()
}

fn gen_signs(len: usize, seed: u64) -> Vec<i32> {
    let mut s = seed;
    (0..len)
        .map(|_| if (lcg_next(&mut s) >> 63) == 0 { 1 } else { -1 })
        .collect()
}

fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding = 0x7fffu32 + lsb;
    (bits.wrapping_add(rounding) >> 16) as u16
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

fn read_u16(buf: &Buffer) -> Vec<u16> {
    buf.read_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

/// Exact `f64` Sylvester `H_32` matrix-vector multiply over one 32-element block.
fn ref_h32_block(src: &[f64]) -> [f64; 32] {
    assert_eq!(src.len(), 32);
    let inv_sqrt32 = 1.0_f64 / 32.0_f64.sqrt();
    let mut out = [0.0_f64; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for (j, &v) in src.iter().enumerate() {
            let sign = if (i & j).count_ones() & 1 == 1 {
                -1.0_f64
            } else {
                1.0_f64
            };
            acc += sign * v;
        }
        *slot = acc * inv_sqrt32;
    }
    out
}

fn ref_fwht32_in(x: &[f32], signs: &[i32], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        for b in 0..(cols / 32) {
            let mut block = [0.0_f64; 32];
            for (l, slot) in block.iter_mut().enumerate() {
                let c = b * 32 + l;
                *slot = f64::from(x[r * cols + c]) * f64::from(signs[c]);
            }
            let y = ref_h32_block(&block);
            out[r * cols + b * 32..r * cols + b * 32 + 32].copy_from_slice(&y);
        }
    }
    out
}

fn ref_fwht32_out(x: &[f32], signs: &[i32], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        for b in 0..(cols / 32) {
            let mut block = [0.0_f64; 32];
            for (l, slot) in block.iter_mut().enumerate() {
                *slot = f64::from(x[r * cols + b * 32 + l]);
            }
            let y = ref_h32_block(&block);
            for (l, &yv) in y.iter().enumerate() {
                let c = b * 32 + l;
                out[r * cols + c] = yv * f64::from(signs[c]);
            }
        }
    }
    out
}

fn max_abs_diff(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected.iter())
        .map(|(&a, &e)| (f64::from(a) - e).abs())
        .fold(0.0_f64, f64::max)
}

fn open_fwht_device() -> Device {
    let mut kernels = FWHT32_KERNELS.to_vec();
    kernels.push(SKINNY_F32_TO_F16_ROWSUMS_KERNEL);
    kernels.push(F32_TO_I8_G64_KERNEL);
    Device::open(&kernels).expect("Metal device opens with FWHT32 kernels")
}

fn upload_f32(device: &Device, values: &[f32]) -> Buffer {
    let mut buf = device
        .buffer(std::mem::size_of_val(values))
        .expect("f32 buffer");
    buf.write_f32(values).expect("write f32");
    buf
}

fn upload_signs(device: &Device, signs: &[i32]) -> Buffer {
    let packed = pack_fwht32_signs(signs).expect("pack signs");
    let mut buf = device
        .buffer(std::mem::size_of_val(packed.as_slice()))
        .expect("signs buffer");
    buf.write_u32(&packed).expect("write signs");
    buf
}

#[test]
fn fwht32_in_and_out_match_f64_reference_and_invert() {
    let device = open_fwht_device();
    for &(rows, cols) in &[(1, 32), (1, 96), (4, 128), (19, 5120)] {
        let x = gen_f32(rows * cols, 0x1234_5678 + (rows * cols) as u64);
        let signs = gen_signs(cols, 0x9abc_def0 + cols as u64);

        let x_buf = upload_f32(&device, &x);
        let s_buf = upload_signs(&device, &signs);
        let out_in = device.buffer(rows * cols * 4).unwrap();
        let out_out = device.buffer(rows * cols * 4).unwrap();
        let roundtrip = upload_f32(&device, &x);

        let enc = device.encode().unwrap();
        encode_fwht32_in_f32(&enc, rows, cols, &x_buf, &s_buf, &out_in).unwrap();
        encode_fwht32_out_f32(&enc, rows, cols, &x_buf, &s_buf, &out_out).unwrap();
        // In-place round-trip: output_rht(input_rht(x, s), s) == x
        encode_fwht32_in_f32(&enc, rows, cols, &roundtrip, &s_buf, &roundtrip).unwrap();
        encode_fwht32_out_f32(&enc, rows, cols, &roundtrip, &s_buf, &roundtrip).unwrap();
        enc.finish().unwrap();

        let ref_in = ref_fwht32_in(&x, &signs, rows, cols);
        let ref_out = ref_fwht32_out(&x, &signs, rows, cols);
        let got_in = out_in.read_f32().unwrap();
        let got_out = out_out.read_f32().unwrap();
        let got_rt = roundtrip.read_f32().unwrap();

        let err_in = max_abs_diff(&got_in, &ref_in);
        let err_out = max_abs_diff(&got_out, &ref_out);
        let ref_x: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let err_rt = max_abs_diff(&got_rt, &ref_x);

        assert!(
            err_in < 1e-5,
            "fwht32_in_f32 ({rows}x{cols}) err={err_in:.3e} >= 1e-5"
        );
        assert!(
            err_out < 1e-5,
            "fwht32_out_f32 ({rows}x{cols}) err={err_out:.3e} >= 1e-5"
        );
        assert!(
            err_rt < 1e-5,
            "fwht32 in-place roundtrip ({rows}x{cols}) err={err_rt:.3e} >= 1e-5"
        );

        // Negative control 1: swapping input_rht vs output_rht must FAIL parity check!
        let cross_err = max_abs_diff(&got_in, &ref_out);
        assert!(
            cross_err > 0.1,
            "negative control failed: input_rht vs output_rht must diverge (got {cross_err:.3e})"
        );

        // Negative control 2: flipping a single sign bit must be detected!
        let mut bad_signs = signs.clone();
        bad_signs[0] = -bad_signs[0];
        let bad_ref = ref_fwht32_in(&x, &bad_signs, rows, cols);
        let bad_err = max_abs_diff(&got_in, &bad_ref);
        assert!(
            bad_err > 1e-2,
            "negative control failed: 1-bit sign flip went undetected (err={bad_err:.3e})"
        );
    }
}

#[test]
fn fwht32_two_sided_linear_and_residual_add_match_dense_f64() {
    let device = open_fwht_device();
    let (rows, k_dim, n_dim) = (5, 64, 96);
    let x = gen_f32(rows * k_dim, 0x101);
    let residual_init = gen_f32(rows * n_dim, 0x202);
    let w = gen_f32(n_dim * k_dim, 0x303);
    let in_signs = gen_signs(k_dim, 0x404);
    let out_signs = gen_signs(n_dim, 0x505);

    // Build rotated weight: W_rot = (H_32 * D_out) * W * (D_in * H_32)
    // Apply right factor (D_in * H_32) to each row of W, then left factor (H_32 * D_out) to each col.
    let mut w_right = vec![0.0_f64; n_dim * k_dim];
    for o in 0..n_dim {
        for b in 0..(k_dim / 32) {
            let mut blk = [0.0_f64; 32];
            for (l, slot) in blk.iter_mut().enumerate() {
                let c = b * 32 + l;
                *slot = f64::from(w[o * k_dim + c]) * f64::from(in_signs[c]);
            }
            let h = ref_h32_block(&blk);
            w_right[o * k_dim + b * 32..o * k_dim + b * 32 + 32].copy_from_slice(&h);
        }
    }
    let mut w_rot = vec![0.0_f64; n_dim * k_dim];
    for c in 0..k_dim {
        for b in 0..(n_dim / 32) {
            let mut blk = [0.0_f64; 32];
            for (l, slot) in blk.iter_mut().enumerate() {
                let o = b * 32 + l;
                *slot = w_right[o * k_dim + c] * f64::from(out_signs[o]);
            }
            let h = ref_h32_block(&blk);
            for (l, &hv) in h.iter().enumerate() {
                w_rot[(b * 32 + l) * k_dim + c] = hv;
            }
        }
    }

    // Run GPU input RHT -> CPU matmul with W_rot -> GPU output RHT + residual add
    let x_buf = upload_f32(&device, &x);
    let in_s_buf = upload_signs(&device, &in_signs);
    let out_s_buf = upload_signs(&device, &out_signs);
    let x_rot_buf = device.buffer(rows * k_dim * 4).unwrap();
    let enc = device.encode().unwrap();
    encode_fwht32_in_f32(&enc, rows, k_dim, &x_buf, &in_s_buf, &x_rot_buf).unwrap();
    enc.finish().unwrap();

    let x_rot = x_rot_buf.read_f32().unwrap();
    let mut y_rot = vec![0.0f32; rows * n_dim];
    for r in 0..rows {
        for o in 0..n_dim {
            let mut acc = 0.0_f64;
            for c in 0..k_dim {
                acc += f64::from(x_rot[r * k_dim + c]) * w_rot[o * k_dim + c];
            }
            y_rot[r * n_dim + o] = acc as f32;
        }
    }

    let y_rot_buf = upload_f32(&device, &y_rot);
    let res_buf = upload_f32(&device, &residual_init);
    let enc = device.encode().unwrap();
    encode_fwht32_out_add_f32(&enc, rows, n_dim, &y_rot_buf, &out_s_buf, &res_buf).unwrap();
    enc.finish().unwrap();

    let got = res_buf.read_f32().unwrap();
    let mut expected = vec![0.0_f64; rows * n_dim];
    for r in 0..rows {
        for o in 0..n_dim {
            let mut acc = f64::from(residual_init[r * n_dim + o]);
            for c in 0..k_dim {
                acc += f64::from(x[r * k_dim + c]) * f64::from(w[o * k_dim + c]);
            }
            expected[r * n_dim + o] = acc;
        }
    }
    let err = max_abs_diff(&got, &expected);
    assert!(
        err < 1e-4,
        "two-sided linear + fwht32_out_add_f32 err={err:.3e} >= 1e-4"
    );
}

#[test]
fn fwht32_out_split_ba_preserves_straddling_block() {
    let device = open_fwht_device();
    let (rows, v_heads) = (7, 48); // 2 * 48 = 96 = 3 * 32; block 1 straddles beta[32..48] and a[0..16]
    let total_cols = v_heads * 2;
    let ba = gen_f32(rows * total_cols, 0x7777);
    let signs = gen_signs(total_cols, 0x8888);

    let ba_buf = upload_f32(&device, &ba);
    let s_buf = upload_signs(&device, &signs);
    let b_buf = device.buffer(rows * v_heads * 4).unwrap();
    let a_buf = device.buffer(rows * v_heads * 4).unwrap();

    let enc = device.encode().unwrap();
    encode_fwht32_out_split_ba_f32(&enc, rows, v_heads, &ba_buf, &s_buf, &b_buf, &a_buf).unwrap();
    enc.finish().unwrap();

    let ref_full = ref_fwht32_out(&ba, &signs, rows, total_cols);
    let got_b = b_buf.read_f32().unwrap();
    let got_a = a_buf.read_f32().unwrap();
    let mut ref_b = Vec::with_capacity(rows * v_heads);
    let mut ref_a = Vec::with_capacity(rows * v_heads);
    for r in 0..rows {
        ref_b.extend_from_slice(&ref_full[r * total_cols..r * total_cols + v_heads]);
        ref_a.extend_from_slice(&ref_full[r * total_cols + v_heads..(r + 1) * total_cols]);
    }
    assert!(max_abs_diff(&got_b, &ref_b) < 1e-5);
    assert!(max_abs_diff(&got_a, &ref_a) < 1e-5);
}

#[test]
fn fwht32_fused_f16_skinny_and_w4a8_i8_match_unfused_kernels() {
    let device = open_fwht_device();
    let (rows, cols) = (5, 512);
    let padded_tensor = 64usize;
    let padded_skinny = skinny_padded_rows(rows);

    let mut x = gen_f32(rows * cols, 0xaaaa);
    // Inject a zero block and a subnormal/NaN block in row 4 to test edge-case parity.
    for v in &mut x[4 * cols..4 * cols + 64] {
        *v = 0.0;
    }
    x[4 * cols + 64] = f32::NAN;

    let signs = gen_signs(cols, 0xbbbb);
    let x_buf = upload_f32(&device, &x);
    let s_buf = upload_signs(&device, &signs);

    // 1. Reference unfused: fwht32_in_f32 -> {f16_rowsums, f32_to_i8_g64}
    let x_rot_buf = device.buffer(rows * cols * 4).unwrap();
    let ref_skinny_half = device.buffer(padded_skinny * cols * 2).unwrap();
    let ref_skinny_sums = device.buffer(skinny_row_sums_bytes(cols)).unwrap();
    let ref_i8_codes = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
    let ref_i8_scales = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();

    // 2. Fused kernels
    let fused_tensor_half = device.buffer(padded_tensor * cols * 2).unwrap();
    let fused_skinny_half = device.buffer(padded_skinny * cols * 2).unwrap();
    let fused_skinny_sums = device.buffer(skinny_row_sums_bytes(cols)).unwrap();
    let fused_i8_codes = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
    let fused_i8_scales = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();

    let enc = device.encode().unwrap();
    encode_fwht32_in_f32(&enc, rows, cols, &x_buf, &s_buf, &x_rot_buf).unwrap();
    encode_skinny_f32_to_f16_rowsums(
        &enc,
        rows,
        cols,
        &x_rot_buf,
        &ref_skinny_half,
        &ref_skinny_sums,
    )
    .unwrap();
    encode_f32_to_i8_g64(&enc, rows, cols, &x_rot_buf, &ref_i8_codes, &ref_i8_scales).unwrap();

    encode_fwht32_in_to_f16(
        &enc,
        rows,
        cols,
        padded_tensor,
        &x_buf,
        &s_buf,
        &fused_tensor_half,
    )
    .unwrap();
    encode_fwht32_in_to_f16_rowsums(
        &enc,
        rows,
        cols,
        &x_buf,
        &s_buf,
        &fused_skinny_half,
        &fused_skinny_sums,
    )
    .unwrap();
    encode_fwht32_in_to_i8_g64(
        &enc,
        rows,
        cols,
        &x_buf,
        &s_buf,
        &fused_i8_codes,
        &fused_i8_scales,
    )
    .unwrap();
    enc.finish().unwrap();

    // Check tensor FP16 (finite rows + zero-padded tail rows)
    let x_rot_vals = x_rot_buf.read_f32().unwrap();
    let tensor_half_u16 = read_u16(&fused_tensor_half);
    for r in 0..4 {
        for c in 0..cols {
            let got = f16_to_f32(tensor_half_u16[r * cols + c]);
            let want = x_rot_vals[r * cols + c];
            assert!(
                (got - want).abs() <= want.abs() * 1e-3 + 2e-3,
                "fwht32_in_to_f16 mismatch at ({r},{c}): got={got}, want={want}"
            );
        }
    }
    for r in rows..padded_tensor {
        for c in 0..cols {
            assert_eq!(
                tensor_half_u16[r * cols + c],
                0,
                "padded row {r} col {c} must be zero"
            );
        }
    }

    // Check skinny FP16 + row_sums
    let ref_sh = read_u16(&ref_skinny_half);
    let fus_sh = read_u16(&fused_skinny_half);
    for r in 0..4 {
        for c in 0..cols {
            assert_eq!(fus_sh[r * cols + c], ref_sh[r * cols + c]);
        }
    }
    let ref_rs = ref_skinny_sums.read_f32().unwrap();
    let fus_rs = fused_skinny_sums.read_f32().unwrap();
    for g in 0..(cols / 64) {
        for r in 0..padded_skinny {
            let idx = g * 16 + r;
            if r == 4 && g == 1 {
                assert!(fus_rs[idx].is_nan());
            } else {
                assert!(
                    (fus_rs[idx] - ref_rs[idx]).abs() < 1e-4,
                    "skinny row_sums mismatch g={g} r={r}: got={} want={}",
                    fus_rs[idx],
                    ref_rs[idx]
                );
            }
        }
    }

    // Check W4A8 INT8 codes (exact byte-for-byte!) and scales (including zero & NaN group!)
    let ref_codes = ref_i8_codes.read_bytes();
    let fus_codes = fused_i8_codes.read_bytes();
    assert_eq!(
        fus_codes, ref_codes,
        "fwht32_in_to_i8_g64 codes must match unfused fwht32_in_f32 + f32_to_i8_g64 byte-for-byte"
    );
    let ref_scales = ref_i8_scales.read_f32().unwrap();
    let fus_scales = fused_i8_scales.read_f32().unwrap();
    assert_eq!(ref_scales.len(), fus_scales.len());
    for (i, (&a, &b)) in fus_scales.iter().zip(ref_scales.iter()).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "scale[{i}] must propagate NaN");
        } else {
            assert!(
                (a - b).abs() < 1e-4,
                "scale[{i}] mismatch: got={a} want={b}"
            );
        }
    }
}

#[test]
fn fwht32_fused_mlp_swiglu_and_mul_sigmoid_bridges_match_f64_reference() {
    let device = open_fwht_device();
    let (rows, cols) = (4, 256);
    let padded_skinny = skinny_padded_rows(rows);

    let gate = gen_f32(rows * cols, 0x1111);
    let up = gen_f32(rows * cols, 0x2222);
    let gate_s = gen_signs(cols, 0x3333);
    let up_s = gen_signs(cols, 0x4444);
    let down_s = gen_signs(cols, 0x5555);

    // Exact f64 reference for fwht32_in(SiLU(fwht32_out(gate)) * fwht32_out(up))
    let g_rot = ref_fwht32_out(&gate, &gate_s, rows, cols);
    let u_rot = ref_fwht32_out(&up, &up_s, rows, cols);
    let swiglu_f32: Vec<f32> = g_rot
        .iter()
        .zip(u_rot.iter())
        .map(|(&g, &u)| ((g / (1.0 + (-g).exp())) * u) as f32)
        .collect();
    let ref_down_in = ref_fwht32_in(&swiglu_f32, &down_s, rows, cols);

    // BF16-rounded gate/up reference for W4A8 BF16 bridge
    let gate_bf16_u16: Vec<u16> = gate.iter().map(|&v| f32_to_bf16_rne(v)).collect();
    let up_bf16_u16: Vec<u16> = up.iter().map(|&v| f32_to_bf16_rne(v)).collect();
    let gate_bf16_f32: Vec<f32> = gate_bf16_u16.iter().map(|&b| bf16_to_f32(b)).collect();
    let up_bf16_f32: Vec<f32> = up_bf16_u16.iter().map(|&b| bf16_to_f32(b)).collect();
    let g_rot_bf16 = ref_fwht32_out(&gate_bf16_f32, &gate_s, rows, cols);
    let u_rot_bf16 = ref_fwht32_out(&up_bf16_f32, &up_s, rows, cols);
    let swiglu_bf16_f32: Vec<f32> = g_rot_bf16
        .iter()
        .zip(u_rot_bf16.iter())
        .map(|(&g, &u)| ((g / (1.0 + (-g).exp())) * u) as f32)
        .collect();
    let ref_bf16_down_in: Vec<f32> = ref_fwht32_in(&swiglu_bf16_f32, &down_s, rows, cols)
        .into_iter()
        .map(|v| v as f32)
        .collect();

    let gate_buf = upload_f32(&device, &gate);
    let up_buf = upload_f32(&device, &up);
    let gate_bf16_bytes: Vec<u8> = gate_bf16_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let up_bf16_bytes: Vec<u8> = up_bf16_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let gate_bf16_buf = device.buffer_from_bytes(&gate_bf16_bytes).unwrap();
    let up_bf16_buf = device.buffer_from_bytes(&up_bf16_bytes).unwrap();

    let gs_buf = upload_signs(&device, &gate_s);
    let us_buf = upload_signs(&device, &up_s);
    let ds_buf = upload_signs(&device, &down_s);

    let out_f32 = device.buffer(rows * cols * 4).unwrap();
    let out_f16 = device.buffer(64 * cols * 2).unwrap();
    let out_skinny_f16 = device.buffer(padded_skinny * cols * 2).unwrap();
    let out_skinny_sums = device.buffer(skinny_row_sums_bytes(cols)).unwrap();
    let out_i8_codes = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
    let out_i8_scales = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();
    let ref_bf16_buf = upload_f32(&device, &ref_bf16_down_in);
    let ref_i8_codes = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
    let ref_i8_scales = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();

    // Also test mul_sigmoid_fwht32_in bridges
    let ms_ref_f32: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&a, &g)| a * (1.0f32 / (1.0f32 + (-g).exp())))
        .collect();
    let ms_ref_rot: Vec<f32> = ref_fwht32_in(&ms_ref_f32, &down_s, rows, cols)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let ms_ref_buf = upload_f32(&device, &ms_ref_rot);
    let ms_skinny_f16 = device.buffer(padded_skinny * cols * 2).unwrap();
    let ms_skinny_sums = device.buffer(skinny_row_sums_bytes(cols)).unwrap();
    let ms_i8_codes = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
    let ms_i8_scales = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();
    let ms_ref_i8_codes = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
    let ms_ref_i8_scales = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();

    let enc = device.encode().unwrap();
    encode_fwht32_swiglu_fwht32_f32(
        &enc, rows, cols, &gate_buf, &up_buf, &gs_buf, &us_buf, &ds_buf, &out_f32,
    )
    .unwrap();
    encode_fwht32_swiglu_fwht32_to_f16(
        &enc, rows, cols, 64, &gate_buf, &up_buf, &gs_buf, &us_buf, &ds_buf, &out_f16,
    )
    .unwrap();
    encode_fwht32_swiglu_fwht32_to_f16_rowsums(
        &enc,
        rows,
        cols,
        &gate_buf,
        &up_buf,
        &gs_buf,
        &us_buf,
        &ds_buf,
        &out_skinny_f16,
        &out_skinny_sums,
    )
    .unwrap();
    encode_fwht32_bf16_swiglu_fwht32_to_i8_g64(
        &enc,
        rows,
        cols,
        &gate_bf16_buf,
        &up_bf16_buf,
        &gs_buf,
        &us_buf,
        &ds_buf,
        &out_i8_codes,
        &out_i8_scales,
    )
    .unwrap();
    encode_f32_to_i8_g64(
        &enc,
        rows,
        cols,
        &ref_bf16_buf,
        &ref_i8_codes,
        &ref_i8_scales,
    )
    .unwrap();

    encode_mul_sigmoid_fwht32_in_to_f16_rowsums(
        &enc,
        rows,
        cols,
        &gate_buf,
        &up_buf,
        &ds_buf,
        &ms_skinny_f16,
        &ms_skinny_sums,
    )
    .unwrap();
    encode_mul_sigmoid_fwht32_in_to_i8_g64(
        &enc,
        rows,
        cols,
        &gate_buf,
        &up_buf,
        &ds_buf,
        &ms_i8_codes,
        &ms_i8_scales,
    )
    .unwrap();
    encode_f32_to_i8_g64(
        &enc,
        rows,
        cols,
        &ms_ref_buf,
        &ms_ref_i8_codes,
        &ms_ref_i8_scales,
    )
    .unwrap();
    enc.finish().unwrap();

    let got_f32 = out_f32.read_f32().unwrap();
    assert!(
        max_abs_diff(&got_f32, &ref_down_in) < 1e-4,
        "fwht32_swiglu_fwht32_f32 err={:.3e}",
        max_abs_diff(&got_f32, &ref_down_in)
    );

    let got_f16 = read_u16(&out_f16);
    for r in 0..rows {
        for c in 0..cols {
            let v = f16_to_f32(got_f16[r * cols + c]);
            let want = ref_down_in[r * cols + c] as f32;
            assert!((v - want).abs() <= want.abs() * 1e-3 + 3e-3);
        }
    }

    // Check BF16->W4A8 codes within ±1 int8 code (FP32 rounding vs f64 reference)
    let got_c = out_i8_codes.read_bytes();
    let ref_c = ref_i8_codes.read_bytes();
    let max_code_diff = got_c
        .iter()
        .zip(ref_c.iter())
        .map(|(&a, &b)| ((a as i8) as i32 - (b as i8) as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_code_diff <= 1,
        "bf16 swiglu->i8 max code diff={max_code_diff}"
    );

    let ms_got_c = ms_i8_codes.read_bytes();
    let ms_ref_c = ms_ref_i8_codes.read_bytes();
    let ms_max_diff = ms_got_c
        .iter()
        .zip(ms_ref_c.iter())
        .map(|(&a, &b)| ((a as i8) as i32 - (b as i8) as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        ms_max_diff <= 1,
        "mul_sigmoid fwht32->i8 max code diff={ms_max_diff}"
    );

    // Check skinny mul_sigmoid half values
    let ms_half = read_u16(&ms_skinny_f16);
    for r in 0..rows {
        for c in 0..cols {
            let v = f16_to_f32(ms_half[r * cols + c]);
            let want = ms_ref_rot[r * cols + c];
            assert!((v - want).abs() <= want.abs() * 1e-3 + 2e-3);
        }
    }
}

#[test]
fn pack_fwht32_signs_rejects_invalid_inputs() {
    assert!(pack_fwht32_signs(&[]).is_err());
    assert!(pack_fwht32_signs(&[1; 31]).is_err());
    assert!(pack_fwht32_signs(&[1; 33]).is_err());
    let mut bad = vec![1; 32];
    bad[17] = 0;
    assert!(pack_fwht32_signs(&bad).is_err());
    bad[17] = 2;
    assert!(pack_fwht32_signs(&bad).is_err());
}

#[test]
#[ignore = "GPU microbenchmark; run with --release -- --ignored --nocapture"]
fn bench_fwht32_bandwidth() {
    use std::time::Instant;

    let device = open_fwht_device();
    for &(rows, cols) in &[(1usize, 5120usize), (512, 5120), (512, 17408)] {
        let x = upload_f32(&device, &gen_f32(rows * cols, 0x1001));
        let y = device.buffer(rows * cols * 4).unwrap();
        let gate_bf16 = device.buffer(rows * cols * 2).unwrap();
        let up_bf16 = device.buffer(rows * cols * 2).unwrap();
        let s0 = upload_signs(&device, &gen_signs(cols, 0x2001));
        let s1 = upload_signs(&device, &gen_signs(cols, 0x2002));
        let s2 = upload_signs(&device, &gen_signs(cols, 0x2003));
        let codes = device.buffer(w4a8_codes_bytes(rows, cols)).unwrap();
        let scales = device.buffer(w4a8_scales_bytes(rows, cols)).unwrap();

        let iters = if rows == 1 { 200 } else { 30 };
        let warmup = 5;

        // 1. Standalone fwht32_in_f32 (read 4B + write 4B = 8B/elem)
        for _ in 0..warmup {
            let enc = device.encode().unwrap();
            encode_fwht32_in_f32(&enc, rows, cols, &x, &s0, &y).unwrap();
            enc.finish().unwrap();
        }
        let t0 = Instant::now();
        let enc = device.encode().unwrap();
        for _ in 0..iters {
            encode_fwht32_in_f32(&enc, rows, cols, &x, &s0, &y).unwrap();
        }
        enc.finish().unwrap();
        let us_in = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gbs_in = (rows * cols * 8) as f64 / (us_in * 1e3);

        // 2. Fused fwht32_in_to_i8_g64 (read 4B + write 1B + 0.125B = 5.125B/elem)
        for _ in 0..warmup {
            let enc = device.encode().unwrap();
            encode_fwht32_in_to_i8_g64(&enc, rows, cols, &x, &s0, &codes, &scales).unwrap();
            enc.finish().unwrap();
        }
        let t0 = Instant::now();
        let enc = device.encode().unwrap();
        for _ in 0..iters {
            encode_fwht32_in_to_i8_g64(&enc, rows, cols, &x, &s0, &codes, &scales).unwrap();
        }
        enc.finish().unwrap();
        let us_i8 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gbs_i8 = (rows * cols) as f64 * 5.125 / (us_i8 * 1e3);

        // 3. Fused MLP bridge fwht32_bf16_swiglu_fwht32_to_i8_g64 (read 2*2B + write 1.125B = 5.125B/elem)
        for _ in 0..warmup {
            let enc = device.encode().unwrap();
            encode_fwht32_bf16_swiglu_fwht32_to_i8_g64(
                &enc, rows, cols, &gate_bf16, &up_bf16, &s0, &s1, &s2, &codes, &scales,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let t0 = Instant::now();
        let enc = device.encode().unwrap();
        for _ in 0..iters {
            encode_fwht32_bf16_swiglu_fwht32_to_i8_g64(
                &enc, rows, cols, &gate_bf16, &up_bf16, &s0, &s1, &s2, &codes, &scales,
            )
            .unwrap();
        }
        enc.finish().unwrap();
        let us_mlp = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gbs_mlp = (rows * cols) as f64 * 5.125 / (us_mlp * 1e3);

        println!(
            "shape=({rows:3}x{cols:5}): fwht32_in_f32={us_in:7.1} us ({gbs_in:5.1} GB/s) | \
             fwht32_in_to_i8_g64={us_i8:7.1} us ({gbs_i8:5.1} GB/s) | \
             fwht32_bf16_swiglu_to_i8={us_mlp:7.1} us ({gbs_mlp:5.1} GB/s)"
        );
    }
}
