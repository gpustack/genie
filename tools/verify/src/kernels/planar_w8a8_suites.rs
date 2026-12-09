//! Shipped Metal 4 kernel verification suite for 64-column planar `Q6G64`/`Q8G64`
//! repacking, `q8_matmul_tensor_w8a8` / `q8_planar_matmul_tensor_w8a8` /
//! `q6_planar_matmul_tensor_w6a8` INT8 TensorOps prefill, multi-segment sibling
//! projection fusion (`q|k|v`, `qkv|z|b|a`, `gate|up`), and 1-pass
//! `planar_gate_up_swiglu_tensor_*`.

use metal::nn::activation::{F32Act, LinearInput, RawBf16Act, RawF16Act};
use metal::nn::linear_dispatch::{
    encode_linear_typed, required_linear_kernels, HardwareTier, LinearParams, LinearScratch,
    LinearWeight, OutputFormat, WeightFormat,
};
use metal::nn::quant_tensor::{
    encode_bf16_to_i8_g64_typed, encode_f16_to_i8_g64_typed, encode_f32_to_i8_g64_typed,
    encode_planar_gate_up_swiglu_bf16a_typed, encode_planar_gate_up_swiglu_f16a_typed,
    encode_planar_siblings_bf16a_m16_typed, encode_planar_siblings_bf16a_typed,
    encode_planar_siblings_f16a_m16_typed, encode_planar_siblings_f16a_typed,
    encode_q6_planar_matmul_bf16a_m16_typed, encode_q6_planar_matmul_bf16a_typed,
    encode_q6_planar_matmul_f16a_m16_typed, encode_q6_planar_matmul_f16a_typed,
    encode_q6_planar_matmul_tensor_w6a8_typed, encode_q8_matmul_tensor_w8a8_typed,
    encode_q8_planar_matmul_bf16a_m16_typed, encode_q8_planar_matmul_bf16a_typed,
    encode_q8_planar_matmul_f16a_m16_typed, encode_q8_planar_matmul_f16a_typed,
    encode_q8_planar_matmul_tensor_w8a8_typed, repack_q6_planar_cpu, repack_q6_to_planar,
    repack_q8_planar_cpu, repack_q8_to_planar, PlanarAffineWeight, PlanarM16Schedule,
    PlanarQ6Weight, PlanarQ8Weight, PlanarSiblingLeg, PlanarSiblingWeight,
    PLANAR_W8A8_TENSOR_KERNELS,
};
use metal::nn::{
    encode_f32_to_bf16_into, encode_f32_to_f16_into, w4a8_codes_bytes, w4a8_scales_bytes,
    F32_TO_BF16_KERNEL, F32_TO_F16_KERNEL,
};
use metal::validation::q6_q8_affine::{pack_q6_words, pack_q8_words};

use super::{check_parity, f32_bytes, open_device, prng_f32, u16_bytes, u32_bytes, SuiteOutcome};

fn gpu_err(ctx: &str, err: impl std::fmt::Display) -> String {
    format!("{ctx}: {err}")
}

#[inline]
fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (f << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

fn read_bf16_as_f32(buf: &metal::nn::Buffer, count: usize) -> Result<Vec<f32>, String> {
    let raw = buf
        .read_range(0, count * 2)
        .map_err(|e| gpu_err("read_bf16_as_f32", e))?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
        .collect())
}

fn cpu_matmul_f64(x_f64: &[f64], w_f64: &[f64], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        let xr = &x_f64[r * k..(r + 1) * k];
        for c in 0..n {
            let wc = &w_f64[c * k..(c + 1) * k];
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += xr[j] * wc[j];
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

fn cpu_wxa8_exact_f64(
    x_f32: &[f32],
    w: (&[u8], &[u16], &[u16]),
    shape: (usize, usize, usize),
    group_size: usize,
    centered_128: bool,
) -> Vec<f32> {
    let (codes, scales_bf16, biases_bf16) = w;
    let (m, n, k) = shape;
    let g64 = k / 64;
    let g_shift = usize::from(group_size == 128);
    let src_groups = g64 >> g_shift;
    let mut x_i8 = vec![0i8; m * k];
    let mut x_sx = vec![0.0f64; m * g64];
    let mut x_sum = vec![0.0f64; m * g64];
    for r in 0..m {
        for g in 0..g64 {
            let mut amax = 0.0f32;
            for j in 0..64 {
                amax = amax.max(x_f32[r * k + g * 64 + j].abs());
            }
            let sx = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let mut s_acc = 0.0f32;
            for j in 0..64 {
                let v = x_f32[r * k + g * 64 + j];
                s_acc += v;
                x_i8[r * k + g * 64 + j] = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
            x_sx[r * g64 + g] = f64::from(sx);
            x_sum[r * g64 + g] = f64::from(s_acc);
        }
    }

    let offset = if centered_128 { 128i32 } else { 0i32 };
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for g in 0..g64 {
                let sg = g >> g_shift;
                let sw = f64::from(bf16_to_f32(scales_bf16[c * src_groups + sg]));
                let bw = f64::from(bf16_to_f32(biases_bf16[c * src_groups + sg]));
                let mut dot_i32 = 0i32;
                for j in 0..64 {
                    let aq = i32::from(x_i8[r * k + g * 64 + j]);
                    let wq = i32::from(codes[c * k + g * 64 + j]) - offset;
                    dot_i32 += aq * wq;
                }
                let bw_adj = if centered_128 { bw + 128.0 * sw } else { bw };
                acc += f64::from(dot_i32) * (x_sx[r * g64 + g] * sw) + x_sum[r * g64 + g] * bw_adj;
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

pub(super) fn verify_planar_q6_q8_w8a8(inject_perturbation: bool) -> Result<SuiteOutcome, String> {
    const TOL_ABS: f32 = 1.5e-2;
    const TOL_REL: f32 = 4.0e-2;

    let probe = open_device(&[])?;
    let tier = HardwareTier::from_device(&probe);
    drop(probe);
    if tier != HardwareTier::TensorOps {
        return Ok(SuiteOutcome::Skipped {
            tol_abs: TOL_ABS,
            tol_rel: TOL_REL,
        });
    }

    let mut kernels = required_linear_kernels(
        &[WeightFormat::Q6G64, WeightFormat::Q8G64, WeightFormat::Bf16],
        tier,
        true,
    );
    for &k in PLANAR_W8A8_TENSOR_KERNELS {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    for extra in [F32_TO_BF16_KERNEL, F32_TO_F16_KERNEL] {
        if !kernels.contains(&extra) {
            kernels.push(extra);
        }
    }
    let device = open_device(&kernels)?;

    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    // 1. Bit-exact CPU vs GPU planar repacking parity across Q6/Q8 x G64/G128 x aligned/unaligned N.
    for &(n, k, group_size) in &[
        (128usize, 256usize, 64usize),
        (196, 256, 64),
        (260, 256, 128),
    ] {
        let src_groups = k / group_size;
        let q6_codes: Vec<u8> = (0..n * k)
            .map(|i| ((i.wrapping_mul(31).wrapping_add(7)) & 0x3F) as u8)
            .collect();
        let q8_codes: Vec<u8> = (0..n * k)
            .map(|i| ((i.wrapping_mul(53).wrapping_add(19)) & 0xFF) as u8)
            .collect();
        let s_u16: Vec<u16> = prng_f32(n * src_groups, 9101 + n as u64, 0.02)
            .into_iter()
            .map(|v| f32_to_bf16_rne(v.abs() + 0.004))
            .collect();
        let b_u16: Vec<u16> = prng_f32(n * src_groups, 9102 + n as u64, 0.15)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect();

        let p6_bytes = u32_bytes(&pack_q6_words(&q6_codes));
        let p8_bytes = u32_bytes(&pack_q8_words(&q8_codes));
        let s_bytes = u16_bytes(&s_u16);
        let b_bytes = u16_bytes(&b_u16);

        let (_, cpu_q6) = repack_q6_planar_cpu(n, k, group_size, &p6_bytes, &s_bytes, &b_bytes)
            .map_err(|e| gpu_err("repack_q6_planar_cpu", e))?;
        let (_, cpu_q8) = repack_q8_planar_cpu(n, k, group_size, &p8_bytes, &s_bytes, &b_bytes)
            .map_err(|e| gpu_err("repack_q8_planar_cpu", e))?;

        let p6_buf = device
            .buffer_from_bytes(&p6_bytes)
            .map_err(|e| gpu_err("p6_buf", e))?;
        let p8_buf = device
            .buffer_from_bytes(&p8_bytes)
            .map_err(|e| gpu_err("p8_buf", e))?;
        let s_buf = device
            .buffer_from_bytes(&s_bytes)
            .map_err(|e| gpu_err("s_buf", e))?;
        let b_buf = device
            .buffer_from_bytes(&b_bytes)
            .map_err(|e| gpu_err("b_buf", e))?;

        let gpu_q6 = repack_q6_to_planar(&device, n, k, group_size, &p6_buf, &s_buf, &b_buf)
            .map_err(|e| gpu_err("repack_q6_to_planar", e))?;
        let gpu_q8 = repack_q8_to_planar(&device, n, k, group_size, &p8_buf, &s_buf, &b_buf)
            .map_err(|e| gpu_err("repack_q8_to_planar", e))?;

        let got_q6 = gpu_q6
            .storage
            .read_range(0, cpu_q6.len())
            .map_err(|e| gpu_err("read gpu_q6", e))?;
        let got_q8 = gpu_q8
            .storage
            .read_range(0, cpu_q8.len())
            .map_err(|e| gpu_err("read gpu_q8", e))?;
        if got_q6 != cpu_q6 {
            return Err(format!(
                "q6_repack_planar_g64 GPU vs CPU byte mismatch for ({n}, {k}, G{group_size})"
            ));
        }
        if got_q8 != cpu_q8 {
            return Err(format!(
                "q8_repack_planar_g64 GPU vs CPU byte mismatch for ({n}, {k}, G{group_size})"
            ));
        }
        cases += 2;
    }

    // 2. Planar Q6G64 / Q8G64 `matmul2d`, W8A8 (`row-major` & `planar`), W6A8 (`planar`),
    //    multi-segment sibling fusion (`PlanarQ6 + PlanarQ8 + DenseBf16`), and 1-pass `gate|up + SwiGLU`.
    let n = 196usize; // unaligned to 64
    let n_bf16 = 32usize; // GDN `b`/`a` small-N leg
    let k = 256usize;
    let groups = k / 64;
    let max_m = 97usize;

    let x_raw = prng_f32(max_m * k, 9201, 0.85);
    let x_bf16_u16: Vec<u16> = x_raw.iter().copied().map(f32_to_bf16_rne).collect();
    let x_bf16_f32: Vec<f32> = x_bf16_u16.iter().copied().map(bf16_to_f32).collect();
    let x_bf16_f64: Vec<f64> = x_bf16_f32.iter().map(|&v| f64::from(v)).collect();

    let x_f32_buf = device
        .buffer_from_bytes(&f32_bytes(&x_bf16_f32))
        .map_err(|e| gpu_err("x_f32_buf", e))?;
    let x_bf16_buf = device
        .buffer_from_bytes(&u16_bytes(&x_bf16_u16))
        .map_err(|e| gpu_err("x_bf16_buf", e))?;
    let x_f16_buf = device
        .buffer(128 * k * 2)
        .map_err(|e| gpu_err("x_f16_buf", e))?;
    {
        let enc = device.encode().map_err(|e| gpu_err("f32_to_f16 init", e))?;
        let _ = encode_f32_to_f16_into(&enc, &x_f32_buf, &x_f16_buf, max_m, k)
            .map_err(|e| gpu_err("encode_f32_to_f16_into", e))?;
        enc.finish().map_err(|e| gpu_err("f32_to_f16 finish", e))?;
    }
    let x_f16_raw_bytes = x_f16_buf
        .read_range(0, max_m * k * 2)
        .map_err(|e| gpu_err("read x_f16_buf", e))?;
    let x_f16_f32: Vec<f32> = x_f16_raw_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
        .collect();
    let x_f16_f64: Vec<f64> = x_f16_f32.iter().map(|&v| f64::from(v)).collect();

    let q6_codes: Vec<u8> = (0..n * k)
        .map(|i| ((i.wrapping_mul(29).wrapping_add(11)) & 0x3F) as u8)
        .collect();
    let q8_codes: Vec<u8> = (0..n * k)
        .map(|i| ((i.wrapping_mul(47).wrapping_add(23)) & 0xFF) as u8)
        .collect();
    let s6_u16: Vec<u16> = prng_f32(n * groups, 9202, 0.025)
        .into_iter()
        .map(|v| f32_to_bf16_rne(v.abs() + 0.005))
        .collect();
    let b6_u16: Vec<u16> = prng_f32(n * groups, 9203, 0.15)
        .into_iter()
        .map(f32_to_bf16_rne)
        .collect();
    let s8_u16: Vec<u16> = prng_f32(n * groups, 9204, 0.008)
        .into_iter()
        .map(|v| f32_to_bf16_rne(v.abs() + 0.002))
        .collect();
    let b8_u16: Vec<u16> = prng_f32(n * groups, 9205, 0.15)
        .into_iter()
        .map(f32_to_bf16_rne)
        .collect();
    let bf16_leg_u16: Vec<u16> = prng_f32(n_bf16 * k, 9206, 0.4)
        .into_iter()
        .map(f32_to_bf16_rne)
        .collect();

    let mut w6_f64 = vec![0.0f64; n * k];
    let mut w8_f64 = vec![0.0f64; n * k];
    for r in 0..n {
        for g in 0..groups {
            let s6 = f64::from(bf16_to_f32(s6_u16[r * groups + g]));
            let b6 = f64::from(bf16_to_f32(b6_u16[r * groups + g]));
            let s8 = f64::from(bf16_to_f32(s8_u16[r * groups + g]));
            let b8 = f64::from(bf16_to_f32(b8_u16[r * groups + g]));
            for j in 0..64 {
                let c = g * 64 + j;
                w6_f64[r * k + c] = f64::from(q6_codes[r * k + c]) * s6 + b6;
                w8_f64[r * k + c] = f64::from(q8_codes[r * k + c]) * s8 + b8;
            }
        }
    }
    let w_bf16_f64: Vec<f64> = bf16_leg_u16
        .iter()
        .map(|&b| f64::from(bf16_to_f32(b)))
        .collect();

    let q6_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q6_words(&q6_codes)))
        .map_err(|e| gpu_err("q6_p", e))?;
    let q6_s = device
        .buffer_from_bytes(&u16_bytes(&s6_u16))
        .map_err(|e| gpu_err("q6_s", e))?;
    let q6_b = device
        .buffer_from_bytes(&u16_bytes(&b6_u16))
        .map_err(|e| gpu_err("q6_b", e))?;
    let q8_p = device
        .buffer_from_bytes(&u32_bytes(&pack_q8_words(&q8_codes)))
        .map_err(|e| gpu_err("q8_p", e))?;
    let q8_s = device
        .buffer_from_bytes(&u16_bytes(&s8_u16))
        .map_err(|e| gpu_err("q8_s", e))?;
    let q8_b = device
        .buffer_from_bytes(&u16_bytes(&b8_u16))
        .map_err(|e| gpu_err("q8_b", e))?;
    let bf16_leg_buf = device
        .buffer_from_bytes(&u16_bytes(&bf16_leg_u16))
        .map_err(|e| gpu_err("bf16_leg_buf", e))?;

    let planar_q6: PlanarQ6Weight = repack_q6_to_planar(&device, n, k, 64, &q6_p, &q6_s, &q6_b)
        .map_err(|e| gpu_err("planar_q6", e))?;
    let planar_q8: PlanarQ8Weight = repack_q8_to_planar(&device, n, k, 64, &q8_p, &q8_s, &q8_b)
        .map_err(|e| gpu_err("planar_q8", e))?;

    let codes_scratch = device
        .buffer(w4a8_codes_bytes(max_m, k))
        .map_err(|e| gpu_err("codes_scratch", e))?;
    let scales_scratch = device
        .buffer(w4a8_scales_bytes(max_m, k))
        .map_err(|e| gpu_err("scales_scratch", e))?;
    let act_scratch = device
        .buffer(max_m * k * 2)
        .map_err(|e| gpu_err("act_scratch", e))?;
    let scratch = LinearScratch::new()
        .with_activation(Some(&act_scratch))
        .with_w4a8_codes(Some(&codes_scratch))
        .with_mxu_or_w4a8_scales(Some(&scales_scratch));

    // 2a. Unpadded NaN-tail poison test (`M = 35` inside a 64-row NaN-filled BF16 & FP16 buffer).
    {
        let m_nan = 35usize;
        let mut bf16_nan = vec![0x7FC0u16; 64 * k];
        bf16_nan[..m_nan * k].copy_from_slice(&x_bf16_u16[..m_nan * k]);
        let bf16_nan_buf = device
            .buffer_from_bytes(&u16_bytes(&bf16_nan))
            .map_err(|e| gpu_err("bf16_nan_buf", e))?;
        let raw_bf16_nan =
            RawBf16Act::unpadded(bf16_nan_buf, m_nan, k).map_err(|e| gpu_err("raw_bf16_nan", e))?;

        let out6 = device
            .buffer(m_nan * n * 4)
            .map_err(|e| gpu_err("out6 nan", e))?;
        let out8 = device
            .buffer(m_nan * n * 4)
            .map_err(|e| gpu_err("out8 nan", e))?;
        let enc = device.encode().map_err(|e| gpu_err("nan enc", e))?;
        encode_q6_planar_matmul_bf16a_typed(&enc, &raw_bf16_nan, &planar_q6, &out6, n, false)
            .map_err(|e| gpu_err("q6 nan", e))?;
        encode_q8_planar_matmul_bf16a_typed(&enc, &raw_bf16_nan, &planar_q8, &out8, n, false)
            .map_err(|e| gpu_err("q8 nan", e))?;
        enc.finish().map_err(|e| gpu_err("nan finish", e))?;

        let ref6 = cpu_matmul_f64(&x_bf16_f64[..m_nan * k], &w6_f64, m_nan, n, k);
        let ref8 = cpu_matmul_f64(&x_bf16_f64[..m_nan * k], &w8_f64, m_nan, n, k);
        let mut got6 = out6.read_f32().map_err(|e| gpu_err("read out6 nan", e))?;
        let mut got8 = out8.read_f32().map_err(|e| gpu_err("read out8 nan", e))?;
        let (a, r) = check_parity(
            "q6_planar_bf16a_unpadded_nan_tail(M=35)",
            &ref6,
            &mut got6,
            TOL_ABS,
            TOL_REL,
            inject_perturbation,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        let (a, r) = check_parity(
            "q8_planar_bf16a_unpadded_nan_tail(M=35)",
            &ref8,
            &mut got8,
            TOL_ABS,
            TOL_REL,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 2;
    }

    // 2b. Full regime sweep (`M = 49` MedBlock `m64` and `M = 97` LargeBlock `m128`)
    for &m in &[49usize, 97usize] {
        let ref6_bf16 = cpu_matmul_f64(&x_bf16_f64[..m * k], &w6_f64, m, n, k);
        let ref8_bf16 = cpu_matmul_f64(&x_bf16_f64[..m * k], &w8_f64, m, n, k);
        let ref6_f16 = cpu_matmul_f64(&x_f16_f64[..m * k], &w6_f64, m, n, k);
        let ref8_f16 = cpu_matmul_f64(&x_f16_f64[..m * k], &w8_f64, m, n, k);
        let ref_bf16_leg = cpu_matmul_f64(&x_bf16_f64[..m * k], &w_bf16_f64, m, n_bf16, k);

        let ref8_w8a8_bf16 = cpu_wxa8_exact_f64(
            &x_bf16_f32[..m * k],
            (&q8_codes, &s8_u16, &b8_u16),
            (m, n, k),
            64,
            true,
        );
        let ref8_w8a8_f16 = cpu_wxa8_exact_f64(
            &x_f16_f32[..m * k],
            (&q8_codes, &s8_u16, &b8_u16),
            (m, n, k),
            64,
            true,
        );
        let ref6_w6a8_bf16 = cpu_wxa8_exact_f64(
            &x_bf16_f32[..m * k],
            (&q6_codes, &s6_u16, &b6_u16),
            (m, n, k),
            64,
            false,
        );

        let raw_bf16 = RawBf16Act::unpadded(
            x_bf16_buf
                .byte_slice(0, m * k * 2)
                .map_err(|e| gpu_err("bf16 slice", e))?,
            m,
            k,
        )
        .map_err(|e| gpu_err("raw_bf16", e))?;
        let raw_f16 = RawF16Act::unpadded(
            x_f16_buf
                .byte_slice(0, m * k * 2)
                .map_err(|e| gpu_err("f16 slice", e))?,
            m,
            k,
        )
        .map_err(|e| gpu_err("raw_f16", e))?;
        let f32_act = F32Act::new(
            x_f32_buf
                .byte_slice(0, m * k * 4)
                .map_err(|e| gpu_err("f32 slice", e))?,
            m,
            k,
        )
        .map_err(|e| gpu_err("f32_act", e))?;

        for &bf16_out in &[false, true] {
            let elem_bytes = if bf16_out { 2 } else { 4 };
            let out_fmt = if bf16_out {
                OutputFormat::Bf16
            } else {
                OutputFormat::F32
            };
            let out_tol_abs = if bf16_out { 1.8e-2 } else { TOL_ABS };

            let out6_bf16a = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("out6_bf16a", e))?;
            let out6_f16a = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("out6_f16a", e))?;
            let out8_bf16a = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("out8_bf16a", e))?;
            let out8_f16a = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("out8_f16a", e))?;
            let out8_w8_row = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("out8_w8_row", e))?;
            let out8_w8_pl = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("out8_w8_pl", e))?;
            let out8_w8_f16 = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("out8_w8_f16", e))?;
            let out6_w6_pl = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("out6_w6_pl", e))?;

            let enc = device.encode().map_err(|e| gpu_err("sweep enc", e))?;
            encode_q6_planar_matmul_bf16a_typed(
                &enc,
                &raw_bf16,
                &planar_q6,
                &out6_bf16a,
                n,
                bf16_out,
            )
            .map_err(|e| gpu_err("q6_planar_bf16a", e))?;
            encode_q6_planar_matmul_f16a_typed(&enc, &raw_f16, &planar_q6, &out6_f16a, n, bf16_out)
                .map_err(|e| gpu_err("q6_planar_f16a", e))?;
            encode_q8_planar_matmul_bf16a_typed(
                &enc,
                &raw_bf16,
                &planar_q8,
                &out8_bf16a,
                n,
                bf16_out,
            )
            .map_err(|e| gpu_err("q8_planar_bf16a", e))?;
            encode_q8_planar_matmul_f16a_typed(&enc, &raw_f16, &planar_q8, &out8_f16a, n, bf16_out)
                .map_err(|e| gpu_err("q8_planar_f16a", e))?;

            let i8_from_bf16 =
                encode_bf16_to_i8_g64_typed(&enc, &raw_bf16, &codes_scratch, &scales_scratch)
                    .map_err(|e| gpu_err("bf16_to_i8_g64", e))?;
            encode_q8_matmul_tensor_w8a8_typed(
                &enc,
                &i8_from_bf16,
                n,
                k,
                &q8_p,
                &q8_s,
                &q8_b,
                &out8_w8_row,
                bf16_out,
            )
            .map_err(|e| gpu_err("q8_matmul_tensor_w8a8", e))?;
            encode_q8_planar_matmul_tensor_w8a8_typed(
                &enc,
                &i8_from_bf16,
                &planar_q8,
                &out8_w8_pl,
                n,
                bf16_out,
            )
            .map_err(|e| gpu_err("q8_planar_matmul_tensor_w8a8", e))?;
            encode_q6_planar_matmul_tensor_w6a8_typed(
                &enc,
                &i8_from_bf16,
                &planar_q6,
                &out6_w6_pl,
                n,
                bf16_out,
            )
            .map_err(|e| gpu_err("q6_planar_matmul_tensor_w6a8", e))?;

            let i8_from_f16 =
                encode_f16_to_i8_g64_typed(&enc, &raw_f16, &codes_scratch, &scales_scratch)
                    .map_err(|e| gpu_err("f16_to_i8_g64", e))?;
            encode_q8_matmul_tensor_w8a8_typed(
                &enc,
                &i8_from_f16,
                n,
                k,
                &q8_p,
                &q8_s,
                &q8_b,
                &out8_w8_f16,
                bf16_out,
            )
            .map_err(|e| gpu_err("q8_w8a8_from_f16", e))?;

            // Also verify `encode_linear_typed` W8A8 routing from `F32Act`.
            let out_lin_w8 = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("out_lin_w8", e))?;
            let params_w8 = LinearParams {
                rows: m,
                out_features: n,
                in_features: k,
                output_format: out_fmt,
                prefer_w4a8: true,
            };
            let _ = encode_linear_typed(
                &enc,
                params_w8,
                LinearInput::F32(f32_act.clone()),
                LinearWeight::Q8G64 {
                    packed: &q8_p,
                    scales: &q8_s,
                    biases: &q8_b,
                },
                &out_lin_w8,
                scratch,
            )
            .map_err(|e| gpu_err("encode_linear_typed Q8G64 W8A8", e))?;

            enc.finish().map_err(|e| gpu_err("sweep finish", e))?;

            let read_out = |b: &metal::nn::Buffer| -> Result<Vec<f32>, String> {
                if bf16_out {
                    read_bf16_as_f32(b, m * n)
                } else {
                    b.read_f32().map_err(|e| gpu_err("read_f32", e))
                }
            };

            let mut g6_bf = read_out(&out6_bf16a)?;
            let mut g6_f16 = read_out(&out6_f16a)?;
            let mut g8_bf = read_out(&out8_bf16a)?;
            let mut g8_f16 = read_out(&out8_f16a)?;
            let mut g8_w_row = read_out(&out8_w8_row)?;
            let g8_w_pl = read_out(&out8_w8_pl)?;
            let mut g8_w_f16 = read_out(&out8_w8_f16)?;
            let mut g6_w_pl = read_out(&out6_w6_pl)?;
            let mut g8_lin = read_out(&out_lin_w8)?;

            if g8_w_row != g8_w_pl {
                return Err(format!(
                    "row-major W8A8 vs planar W8A8 drift at M={m}, bf16_out={bf16_out}"
                ));
            }
            if g8_w_row != g8_lin {
                return Err(format!(
                    "F32->I8 W8A8 vs BF16-rounded->I8 W8A8 drift at M={m}, bf16_out={bf16_out}"
                ));
            }

            for (label, want, got, ta) in [
                ("q6_planar_bf16a", &ref6_bf16, &mut g6_bf, out_tol_abs),
                ("q6_planar_f16a", &ref6_f16, &mut g6_f16, out_tol_abs),
                ("q8_planar_bf16a", &ref8_bf16, &mut g8_bf, out_tol_abs),
                ("q8_planar_f16a", &ref8_f16, &mut g8_f16, out_tol_abs),
                (
                    "q8_w8a8_exact_bf16",
                    &ref8_w8a8_bf16,
                    &mut g8_w_row,
                    if bf16_out { 1.0e-2 } else { 1.0e-3 },
                ),
                (
                    "q8_w8a8_exact_f16",
                    &ref8_w8a8_f16,
                    &mut g8_w_f16,
                    if bf16_out { 1.0e-2 } else { 1.0e-3 },
                ),
                (
                    "q6_planar_w6a8_exact",
                    &ref6_w6a8_bf16,
                    &mut g6_w_pl,
                    if bf16_out { 1.0e-2 } else { 1.0e-3 },
                ),
                ("q8_w8a8_vs_fp64", &ref8_bf16, &mut g8_lin, 2.0e-2),
            ] {
                let (a, r) = check_parity(
                    &format!("{label}(M={m},bf16_out={bf16_out})"),
                    want,
                    got,
                    ta,
                    TOL_REL,
                    false,
                )?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }

            // 2c. 3-leg mixed sibling fusion (`PlanarQ6 | PlanarQ8 | DenseBf16`) + 1-pass `gate|up + SwiGLU`
            //     across BOTH `RawBf16Act` and `RawF16Act`.
            let sib_q6 = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("sib_q6", e))?;
            let sib_q8 = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("sib_q8", e))?;
            let sib_bf = device
                .buffer(m * n_bf16 * elem_bytes)
                .map_err(|e| gpu_err("sib_bf", e))?;
            let sib_q6_f16 = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("sib_q6_f16", e))?;
            let sib_q8_f16 = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("sib_q8_f16", e))?;
            let sib_bf_f16 = device
                .buffer(m * n_bf16 * elem_bytes)
                .map_err(|e| gpu_err("sib_bf_f16", e))?;
            let swiglu_bf16a = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("swiglu_bf16a", e))?;
            let swiglu_f16a = device
                .buffer(m * n * elem_bytes)
                .map_err(|e| gpu_err("swiglu_f16a", e))?;

            let legs_bf = [
                PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarQ6(&planar_q6), &sib_q6),
                PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarQ8(&planar_q8), &sib_q8),
                PlanarSiblingLeg::contiguous(
                    PlanarSiblingWeight::DenseBf16 {
                        weight: &bf16_leg_buf,
                        out_features: n_bf16,
                        in_features: k,
                    },
                    &sib_bf,
                ),
            ];
            let legs_f16 = [
                PlanarSiblingLeg::contiguous(
                    PlanarSiblingWeight::PlanarQ6(&planar_q6),
                    &sib_q6_f16,
                ),
                PlanarSiblingLeg::contiguous(
                    PlanarSiblingWeight::PlanarQ8(&planar_q8),
                    &sib_q8_f16,
                ),
                PlanarSiblingLeg::contiguous(
                    PlanarSiblingWeight::DenseBf16 {
                        weight: &bf16_leg_buf,
                        out_features: n_bf16,
                        in_features: k,
                    },
                    &sib_bf_f16,
                ),
            ];
            let gate_aff = PlanarAffineWeight::Q6(planar_q6.clone());
            let up_aff = PlanarAffineWeight::Q8(planar_q8.clone());

            let enc2 = device.encode().map_err(|e| gpu_err("sib enc", e))?;
            encode_planar_siblings_bf16a_typed(&enc2, &raw_bf16, &legs_bf, bf16_out)
                .map_err(|e| gpu_err("siblings_bf16a", e))?;
            encode_planar_siblings_f16a_typed(&enc2, &raw_f16, &legs_f16, bf16_out)
                .map_err(|e| gpu_err("siblings_f16a", e))?;
            encode_planar_gate_up_swiglu_bf16a_typed(
                &enc2,
                &raw_bf16,
                &gate_aff,
                &up_aff,
                &swiglu_bf16a,
                n,
                bf16_out,
            )
            .map_err(|e| gpu_err("swiglu_bf16a", e))?;
            encode_planar_gate_up_swiglu_f16a_typed(
                &enc2,
                &raw_f16,
                &gate_aff,
                &up_aff,
                &swiglu_f16a,
                n,
                bf16_out,
            )
            .map_err(|e| gpu_err("swiglu_f16a", e))?;
            enc2.finish().map_err(|e| gpu_err("sib finish", e))?;

            let mut got_sib6 = read_out(&sib_q6)?;
            let mut got_sib8 = read_out(&sib_q8)?;
            let mut got_sib_bf = if bf16_out {
                read_bf16_as_f32(&sib_bf, m * n_bf16)?
            } else {
                sib_bf.read_f32().map_err(|e| gpu_err("read sib_bf", e))?
            };
            let mut got_sib_bf_f16 = if bf16_out {
                read_bf16_as_f32(&sib_bf_f16, m * n_bf16)?
            } else {
                sib_bf_f16
                    .read_f32()
                    .map_err(|e| gpu_err("read sib_bf_f16", e))?
            };
            let ref_bf16_leg_f16 = cpu_matmul_f64(&x_f16_f64[..m * k], &w_bf16_f64, m, n_bf16, k);

            let ref_sw_bf16: Vec<f32> = ref6_bf16
                .iter()
                .zip(ref8_bf16.iter())
                .map(|(&g, &u)| {
                    let gf = f64::from(g);
                    ((gf / (1.0 + (-gf).exp())) * f64::from(u)) as f32
                })
                .collect();
            let ref_sw_f16: Vec<f32> = ref6_f16
                .iter()
                .zip(ref8_f16.iter())
                .map(|(&g, &u)| {
                    let gf = f64::from(g);
                    ((gf / (1.0 + (-gf).exp())) * f64::from(u)) as f32
                })
                .collect();
            let mut got_sw_bf = read_out(&swiglu_bf16a)?;
            let mut got_sw_f16 = read_out(&swiglu_f16a)?;

            for (label, want, got) in [
                ("sibling_leg0_q6", &ref6_bf16, &mut got_sib6),
                ("sibling_leg1_q8", &ref8_bf16, &mut got_sib8),
                ("sibling_leg2_bf16", &ref_bf16_leg, &mut got_sib_bf),
                (
                    "sibling_leg2_bf16_f16a",
                    &ref_bf16_leg_f16,
                    &mut got_sib_bf_f16,
                ),
                ("planar_gate_up_swiglu_bf16a", &ref_sw_bf16, &mut got_sw_bf),
                ("planar_gate_up_swiglu_f16a", &ref_sw_f16, &mut got_sw_f16),
            ] {
                let (a, r) = check_parity(
                    &format!("{label}(M={m},bf16_out={bf16_out})"),
                    want,
                    got,
                    out_tol_abs,
                    TOL_REL,
                    false,
                )?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        }
    }

    // 3. HC Q8G64 shapes (`[260, 512]` folded down+inject and `[512, 256]` up) on W8A8 (`M = 65`).
    for &(hc_n, hc_k) in &[(260usize, 512usize), (512, 256)] {
        let hc_m = 65usize;
        let hc_groups = hc_k / 64;
        let x_hc = prng_f32(hc_m * hc_k, 9301 + hc_n as u64, 0.75);
        let q8_hc: Vec<u8> = (0..hc_n * hc_k)
            .map(|i| ((i.wrapping_mul(41).wrapping_add(17)) & 0xFF) as u8)
            .collect();
        let s_hc: Vec<u16> = prng_f32(hc_n * hc_groups, 9302, 0.008)
            .into_iter()
            .map(|v| f32_to_bf16_rne(v.abs() + 0.002))
            .collect();
        let b_hc: Vec<u16> = prng_f32(hc_n * hc_groups, 9303, 0.12)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect();

        let ref_hc_exact =
            cpu_wxa8_exact_f64(&x_hc, (&q8_hc, &s_hc, &b_hc), (hc_m, hc_n, hc_k), 64, true);

        let x_hc_buf = device
            .buffer_from_bytes(&f32_bytes(&x_hc))
            .map_err(|e| gpu_err("x_hc_buf", e))?;
        let p_hc_buf = device
            .buffer_from_bytes(&u32_bytes(&pack_q8_words(&q8_hc)))
            .map_err(|e| gpu_err("p_hc_buf", e))?;
        let s_hc_buf = device
            .buffer_from_bytes(&u16_bytes(&s_hc))
            .map_err(|e| gpu_err("s_hc_buf", e))?;
        let b_hc_buf = device
            .buffer_from_bytes(&u16_bytes(&b_hc))
            .map_err(|e| gpu_err("b_hc_buf", e))?;
        let c_hc = device
            .buffer(w4a8_codes_bytes(hc_m, hc_k))
            .map_err(|e| gpu_err("c_hc", e))?;
        let sc_hc = device
            .buffer(w4a8_scales_bytes(hc_m, hc_k))
            .map_err(|e| gpu_err("sc_hc", e))?;
        let out_hc = device
            .buffer(hc_m * hc_n * 4)
            .map_err(|e| gpu_err("out_hc", e))?;

        let enc = device.encode().map_err(|e| gpu_err("hc enc", e))?;
        let f32_hc = F32Act::new(x_hc_buf, hc_m, hc_k).map_err(|e| gpu_err("f32_hc", e))?;
        let i8_hc = encode_f32_to_i8_g64_typed(&enc, &f32_hc, &c_hc, &sc_hc)
            .map_err(|e| gpu_err("f32_to_i8 hc", e))?;
        encode_q8_matmul_tensor_w8a8_typed(
            &enc, &i8_hc, hc_n, hc_k, &p_hc_buf, &s_hc_buf, &b_hc_buf, &out_hc, false,
        )
        .map_err(|e| gpu_err("q8_w8a8 hc", e))?;
        enc.finish().map_err(|e| gpu_err("hc finish", e))?;

        let mut got_hc = out_hc.read_f32().map_err(|e| gpu_err("read out_hc", e))?;
        let (a, r) = check_parity(
            &format!("hc_q8_w8a8({hc_m}x{hc_n}x{hc_k})"),
            &ref_hc_exact,
            &mut got_hc,
            1.0e-3,
            1.0e-2,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 1;
    }

    // 3b. Register-direct planar M16 / R8 Q6G64, Q8G64, and mixed sibling verify
    //     across `rows in {2, 8, 16, 24, 32}` (both RawF16 and RawBf16, F32 and Bf16 out).
    {
        for &m in &[2usize, 8, 16, 24, 32] {
            let ref6_f16 = cpu_matmul_f64(&x_f16_f64[..m * k], &w6_f64, m, n, k);
            let ref8_f16 = cpu_matmul_f64(&x_f16_f64[..m * k], &w8_f64, m, n, k);
            let ref_bf16_f16 = cpu_matmul_f64(&x_f16_f64[..m * k], &w_bf16_f64, m, n_bf16, k);
            let ref6_bf16 = cpu_matmul_f64(&x_bf16_f64[..m * k], &w6_f64, m, n, k);
            let ref8_bf16 = cpu_matmul_f64(&x_bf16_f64[..m * k], &w8_f64, m, n, k);
            let ref_bf16_bf16 = cpu_matmul_f64(&x_bf16_f64[..m * k], &w_bf16_f64, m, n_bf16, k);

            let raw_f16 = RawF16Act::unpadded(
                x_f16_buf
                    .byte_slice(0, m * k * 2)
                    .map_err(|e| gpu_err("m16 f16 slice", e))?,
                m,
                k,
            )
            .map_err(|e| gpu_err("m16 raw_f16", e))?;
            let raw_bf16 = RawBf16Act::unpadded(
                x_bf16_buf
                    .byte_slice(0, m * k * 2)
                    .map_err(|e| gpu_err("m16 bf16 slice", e))?,
                m,
                k,
            )
            .map_err(|e| gpu_err("m16 raw_bf16", e))?;

            let scheds = if m <= 16 {
                [PlanarM16Schedule::Sk4M16, PlanarM16Schedule::Sk8M16]
            } else {
                [PlanarM16Schedule::Sk4R32, PlanarM16Schedule::Sk8R32]
            };

            for sched in scheds {
                for &bf16_out in &[false, true] {
                    let elem_bytes = if bf16_out { 2 } else { 4 };
                    let out_tol = if bf16_out { 1.8e-2 } else { TOL_ABS };
                    let out_q6_f16 = device
                        .buffer(m * n * elem_bytes)
                        .map_err(|e| gpu_err("m16 out_q6_f16", e))?;
                    let out_q8_f16 = device
                        .buffer(m * n * elem_bytes)
                        .map_err(|e| gpu_err("m16 out_q8_f16", e))?;
                    let out_q6_bf16 = device
                        .buffer(m * n * elem_bytes)
                        .map_err(|e| gpu_err("m16 out_q6_bf16", e))?;
                    let out_q8_bf16 = device
                        .buffer(m * n * elem_bytes)
                        .map_err(|e| gpu_err("m16 out_q8_bf16", e))?;
                    let sib_q6_f16 = device
                        .buffer(m * n * elem_bytes)
                        .map_err(|e| gpu_err("m16 sib_q6_f16", e))?;
                    let sib_q8_f16 = device
                        .buffer(m * n * elem_bytes)
                        .map_err(|e| gpu_err("m16 sib_q8_f16", e))?;
                    let sib_bf16_f16 = device
                        .buffer(m * n_bf16 * elem_bytes)
                        .map_err(|e| gpu_err("m16 sib_bf16_f16", e))?;
                    let sib_q6_bf16 = device
                        .buffer(m * n * elem_bytes)
                        .map_err(|e| gpu_err("m16 sib_q6_bf16", e))?;
                    let sib_q8_bf16 = device
                        .buffer(m * n * elem_bytes)
                        .map_err(|e| gpu_err("m16 sib_q8_bf16", e))?;
                    let sib_bf16_bf16 = device
                        .buffer(m * n_bf16 * elem_bytes)
                        .map_err(|e| gpu_err("m16 sib_bf16_bf16", e))?;

                    let enc = device.encode().map_err(|e| gpu_err("m16 enc", e))?;
                    encode_q6_planar_matmul_f16a_m16_typed(
                        &enc,
                        &raw_f16,
                        &planar_q6,
                        &out_q6_f16,
                        n,
                        bf16_out,
                        sched,
                    )
                    .map_err(|e| gpu_err("q6_planar_f16a_m16", e))?;
                    encode_q8_planar_matmul_f16a_m16_typed(
                        &enc,
                        &raw_f16,
                        &planar_q8,
                        &out_q8_f16,
                        n,
                        bf16_out,
                        sched,
                    )
                    .map_err(|e| gpu_err("q8_planar_f16a_m16", e))?;
                    encode_q6_planar_matmul_bf16a_m16_typed(
                        &enc,
                        &raw_bf16,
                        &planar_q6,
                        &out_q6_bf16,
                        n,
                        bf16_out,
                    )
                    .map_err(|e| gpu_err("q6_planar_bf16a_m16", e))?;
                    encode_q8_planar_matmul_bf16a_m16_typed(
                        &enc,
                        &raw_bf16,
                        &planar_q8,
                        &out_q8_bf16,
                        n,
                        bf16_out,
                    )
                    .map_err(|e| gpu_err("q8_planar_bf16a_m16", e))?;
                    let legs_f16 = [
                        PlanarSiblingLeg {
                            weight: PlanarSiblingWeight::PlanarQ6(&planar_q6),
                            out: &sib_q6_f16,
                            out_byte_offset: 0,
                            out_stride: n,
                        },
                        PlanarSiblingLeg {
                            weight: PlanarSiblingWeight::PlanarQ8(&planar_q8),
                            out: &sib_q8_f16,
                            out_byte_offset: 0,
                            out_stride: n,
                        },
                        PlanarSiblingLeg {
                            weight: PlanarSiblingWeight::DenseBf16 {
                                weight: &bf16_leg_buf,
                                out_features: n_bf16,
                                in_features: k,
                            },
                            out: &sib_bf16_f16,
                            out_byte_offset: 0,
                            out_stride: n_bf16,
                        },
                    ];
                    encode_planar_siblings_f16a_m16_typed(
                        &enc, &raw_f16, &legs_f16, bf16_out, sched,
                    )
                    .map_err(|e| gpu_err("planar_siblings_f16a_m16", e))?;
                    let legs_bf16 = [
                        PlanarSiblingLeg {
                            weight: PlanarSiblingWeight::PlanarQ6(&planar_q6),
                            out: &sib_q6_bf16,
                            out_byte_offset: 0,
                            out_stride: n,
                        },
                        PlanarSiblingLeg {
                            weight: PlanarSiblingWeight::PlanarQ8(&planar_q8),
                            out: &sib_q8_bf16,
                            out_byte_offset: 0,
                            out_stride: n,
                        },
                        PlanarSiblingLeg {
                            weight: PlanarSiblingWeight::DenseBf16 {
                                weight: &bf16_leg_buf,
                                out_features: n_bf16,
                                in_features: k,
                            },
                            out: &sib_bf16_bf16,
                            out_byte_offset: 0,
                            out_stride: n_bf16,
                        },
                    ];
                    encode_planar_siblings_bf16a_m16_typed(&enc, &raw_bf16, &legs_bf16, bf16_out)
                        .map_err(|e| gpu_err("planar_siblings_bf16a_m16", e))?;
                    enc.finish().map_err(|e| gpu_err("m16 finish", e))?;

                    let read_out =
                        |buf: &metal::nn::Buffer, count: usize| -> Result<Vec<f32>, String> {
                            if bf16_out {
                                read_bf16_as_f32(buf, count)
                            } else {
                                buf.read_f32().map_err(|e| gpu_err("m16 read_f32", e))
                            }
                        };
                    let checks: [(&str, &metal::nn::Buffer, &[f32]); 10] = [
                        ("q6_planar_f16a_m16", &out_q6_f16, &ref6_f16),
                        ("q8_planar_f16a_m16", &out_q8_f16, &ref8_f16),
                        ("q6_planar_bf16a_m16", &out_q6_bf16, &ref6_bf16),
                        ("q8_planar_bf16a_m16", &out_q8_bf16, &ref8_bf16),
                        ("sib_q6_f16a_m16", &sib_q6_f16, &ref6_f16),
                        ("sib_q8_f16a_m16", &sib_q8_f16, &ref8_f16),
                        ("sib_bf16_f16a_m16", &sib_bf16_f16, &ref_bf16_f16),
                        ("sib_q6_bf16a_m16", &sib_q6_bf16, &ref6_bf16),
                        ("sib_q8_bf16a_m16", &sib_q8_bf16, &ref8_bf16),
                        ("sib_bf16_bf16a_m16", &sib_bf16_bf16, &ref_bf16_bf16),
                    ];
                    for (tag, buf, expected) in checks {
                        let mut got = read_out(buf, expected.len())?;
                        let label = format!("{tag}(M={m},sched={sched:?},bf16_out={bf16_out})");
                        let (a, r) =
                            check_parity(&label, expected, &mut got, out_tol, TOL_REL, false)?;
                        worst_abs = worst_abs.max(a);
                        worst_rel = worst_rel.max(r);
                        cases += 1;
                    }
                    if m == 8 && matches!(sched, PlanarM16Schedule::Sk4M16) && !bf16_out {
                        let mut pert = read_out(&sib_q6_f16, ref6_f16.len())?;
                        if check_parity(
                            "sib_q6_f16a_m16_neg_ctrl",
                            &ref6_f16,
                            &mut pert,
                            out_tol,
                            TOL_REL,
                            true,
                        )
                        .is_ok()
                        {
                            return Err(
                                "planar_siblings_f16a_m16 negative-control perturbation was not rejected"
                                    .into(),
                            );
                        }
                    }
                }
            }
        }
    }

    // 4. Negative host-wrapper vector-alignment rejection gates.
    {
        let raw_pad = device
            .buffer(64 * k * 2 + 32)
            .map_err(|e| gpu_err("raw_pad", e))?;
        let mis_f16 = RawF16Act::unpadded(
            raw_pad
                .byte_slice(2, 16 * k * 2)
                .map_err(|e| gpu_err("mis_f16 slice", e))?,
            16,
            k,
        )
        .map_err(|e| gpu_err("mis_f16", e))?;
        let ok_bf16 = RawBf16Act::unpadded(
            x_bf16_buf
                .byte_slice(0, 16 * k * 2)
                .map_err(|e| gpu_err("ok_bf16 slice", e))?,
            16,
            k,
        )
        .map_err(|e| gpu_err("ok_bf16", e))?;
        let out_pad = device
            .buffer(16 * n * 4 + 32)
            .map_err(|e| gpu_err("out_pad", e))?;
        let mis_p8 = device
            .buffer(n * k + 16)
            .map_err(|e| gpu_err("mis_p8", e))?
            .byte_slice(4, n * k)
            .map_err(|e| gpu_err("mis_p8 slice", e))?;

        let enc = device.encode().map_err(|e| gpu_err("align enc", e))?;
        if encode_f16_to_i8_g64_typed(&enc, &mis_f16, &codes_scratch, &scales_scratch).is_ok() {
            return Err("f16_to_i8_g64 accepted non-16B-aligned half4 input".into());
        }
        let i8_ok = encode_bf16_to_i8_g64_typed(&enc, &ok_bf16, &codes_scratch, &scales_scratch)
            .map_err(|e| gpu_err("i8_ok", e))?;
        if encode_q8_matmul_tensor_w8a8_typed(
            &enc, &i8_ok, n, k, &mis_p8, &q8_s, &q8_b, &out_pad, false,
        )
        .is_ok()
        {
            return Err("q8_matmul_tensor_w8a8 accepted non-8B-aligned packed Q8 weight".into());
        }
        let bad_sib_legs = [PlanarSiblingLeg {
            weight: PlanarSiblingWeight::PlanarQ6(&planar_q6),
            out: &out_pad,
            out_byte_offset: 2, // misaligned for FP32 output (requires 4B)
            out_stride: n,
        }];
        if encode_planar_siblings_bf16a_typed(&enc, &ok_bf16, &bad_sib_legs, false).is_ok() {
            return Err(
                "encode_planar_siblings_bf16a_typed accepted 2B-misaligned F32 output".into(),
            );
        }
        // Also ensure encode_f32_to_bf16_into compiles cleanly when referenced.
        let _ = encode_f32_to_bf16_into;
        enc.finish().map_err(|e| gpu_err("align finish", e))?;
        cases += 3;
    }

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}
