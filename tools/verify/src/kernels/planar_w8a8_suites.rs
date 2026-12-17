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
use metal::nn::moe::{
    encode_q4_matmul_sg_tensor_r32_sk8_part_typed, encode_q5_matmul_sg_tensor_r32_sk8_part_typed,
    encode_q6_matmul_sg_tensor_r32_sk8_part_typed, encode_q8_matmul_sg_tensor_r32_sk8_part_typed,
    EXTRA_SMALL_M_KERNELS,
};
use metal::nn::quant_tensor::{
    bf16_planar_sibling_m16_schedule_and_kernel, encode_bf16_planar_gate_up_swiglu_gated_f16a_into,
    encode_bf16_planar_gemv_r1_f32, encode_bf16_planar_matmul_bf16a_typed,
    encode_bf16_planar_matmul_f16a_m16_typed, encode_bf16_planar_matmul_f16a_typed,
    encode_bf16_planar_sibling_gemv_r1_f32, encode_bf16_repack_planar_g64,
    encode_bf16_to_i8_g64_typed, encode_f16_to_i8_g64_typed, encode_f32_to_i8_g64_typed,
    encode_hc_up_gated_mix_planar_q8_r8_typed, encode_planar_gate_up_swiglu_bf16a_typed,
    encode_planar_gate_up_swiglu_f16a_typed, encode_planar_siblings_bf16a_m16_typed,
    encode_planar_siblings_bf16a_typed, encode_planar_siblings_f16a_m16_typed,
    encode_planar_siblings_f16a_typed, encode_q6_planar_matmul_bf16a_m16_typed,
    encode_q6_planar_matmul_bf16a_typed, encode_q6_planar_matmul_f16a_m16_typed,
    encode_q6_planar_matmul_f16a_typed, encode_q6_planar_matmul_tensor_w6a8_typed,
    encode_q8_matmul_tensor_w8a8_typed, encode_q8_planar_hc_down_silu_inject_tensor_r8_sk8_typed,
    encode_q8_planar_matmul_bf16a_m16_typed, encode_q8_planar_matmul_bf16a_typed,
    encode_q8_planar_matmul_f16a_m16_typed, encode_q8_planar_matmul_f16a_typed,
    encode_q8_planar_matmul_tensor_w8a8_typed, q8_planar_hc_down_r8_sk8_counters_bytes,
    q8_planar_hc_down_r8_sk8_partials_bytes, repack_bf16_planar_cpu, repack_bf16_to_planar,
    repack_q6_planar_cpu, repack_q6_to_planar, repack_q8_planar_cpu, repack_q8_to_planar,
    PlanarAffineWeight, PlanarBf16Weight, PlanarM16Schedule, PlanarQ6Weight, PlanarQ8Weight,
    PlanarSiblingLeg, PlanarSiblingWeight, BF16_PLANAR_GEMV_R1_F32_KERNEL,
    BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL, BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL, PLANAR_W8A8_TENSOR_KERNELS,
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
        &[
            WeightFormat::Q4G64,
            WeightFormat::Q5G64,
            WeightFormat::Q6G64,
            WeightFormat::Q8G64,
            WeightFormat::Bf16,
        ],
        tier,
        true,
    );
    for &k in PLANAR_W8A8_TENSOR_KERNELS {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    for &k in EXTRA_SMALL_M_KERNELS {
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

    let (w4b_cases, w4b_abs, w4b_rel) =
        verify_bf16_planar_and_r32_sk8_part(&device, inject_perturbation, TOL_ABS, TOL_REL)?;
    cases += w4b_cases;
    worst_abs = worst_abs.max(w4b_abs);
    worst_rel = worst_rel.max(w4b_rel);

    Ok(SuiteOutcome::Passed {
        cases,
        max_abs: worst_abs,
        max_rel: worst_rel,
        tol_abs: TOL_ABS,
        tol_rel: TOL_REL,
    })
}

fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | if mant != 0 { 0x7E00 } else { 0x7C00 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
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
    let sticky = u32::from((mant & 0x0FFF) != 0);
    let lsb = (mant >> 13) & 1;
    let inc = u32::from(round != 0 && (sticky != 0 || lsb != 0));
    sign | ((((new_exp as u32) << 10) | (mant >> 13)).wrapping_add(inc) as u16)
}

fn pack_q4_words(values: &[u8]) -> Vec<u32> {
    assert!(values.len().is_multiple_of(8));
    values
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| {
            let mut word = 0u32;
            for (i, &v) in c.iter().enumerate() {
                word |= u32::from(v & 0x0F) << (i * 4);
            }
            word
        })
        .collect()
}

fn pack_q5_words(values: &[u8]) -> Vec<u32> {
    assert!(values.len().is_multiple_of(64));
    let mut words = Vec::with_capacity((values.len() / 64) * 10);
    for grp in values.as_chunks::<64>().0 {
        let mut g = [0u32; 10];
        for (i, &v) in grp.iter().enumerate() {
            let q = u32::from(v & 0x1F);
            let bit = i * 5;
            let w_idx = bit / 32;
            let b_off = bit % 32;
            g[w_idx] |= q << b_off;
            if b_off + 5 > 32 {
                g[w_idx + 1] |= q >> (32 - b_off);
            }
        }
        words.extend_from_slice(&g);
    }
    words
}

#[allow(clippy::too_many_lines)]
fn verify_bf16_planar_and_r32_sk8_part(
    device: &metal::nn::Device,
    inject_perturbation: bool,
    tol_abs: f32,
    tol_rel: f32,
) -> Result<(usize, f32, f32), String> {
    let mut cases = 0usize;
    let mut worst_abs = 0.0f32;
    let mut worst_rel = 0.0f32;

    // 1. CPU vs GPU `bf16_repack_planar_g64` bit-exact parity across aligned & unaligned shapes.
    for &(n_rep, k_rep) in &[(32usize, 64usize), (196, 256), (260, 128)] {
        let w_u16: Vec<u16> = prng_f32(n_rep * k_rep, 9401 + n_rep as u64, 0.45)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect();
        let w_bytes = u16_bytes(&w_u16);
        let (cpu_layout, cpu_bytes) = repack_bf16_planar_cpu(n_rep, k_rep, &w_bytes)
            .map_err(|e| gpu_err("repack_bf16_planar_cpu", e))?;
        let w_buf = device
            .buffer_from_bytes(&w_bytes)
            .map_err(|e| gpu_err("bf16 repack src", e))?;
        let gpu_planar = repack_bf16_to_planar(device, n_rep, k_rep, &w_buf)
            .map_err(|e| gpu_err("repack_bf16_to_planar", e))?;
        let gpu_bytes = gpu_planar
            .storage
            .read_range(0, cpu_layout.total_bytes)
            .map_err(|e| gpu_err("read gpu bf16 planar", e))?;
        if gpu_bytes != cpu_bytes {
            return Err(format!(
                "bf16_repack_planar_g64 GPU vs CPU byte mismatch for ({n_rep}, {k_rep})"
            ));
        }
        cases += 1;
    }

    // 2. Planar BF16 single-proj, 4-leg sibling (all-PlanarBf16 + mixed Q6/Q8/PlanarBf16), and
    //    fused gate+up+SwiGLU+scalar-sigmoid across `M in {1, 7, 8, 9, 15, 16, 17, 25, 32, 64, 129}`,
    //    unaligned `N`, and `0x7E00` / `0x7FC0` NaN-poisoned tail rows.
    let k = 256usize;
    let n_main = 196usize;
    let n_leg1 = 67usize;
    let n_leg2 = 35usize;
    let n_leg3 = 32usize;
    let max_m = 129usize;
    let poison_rows = 192usize;

    let x_raw = prng_f32(max_m * k, 9451, 0.75);
    let mut x_f16_u16 = vec![0x7E00u16; poison_rows * k];
    let mut x_bf16_u16 = vec![0x7FC0u16; poison_rows * k];
    for i in 0..max_m * k {
        x_f16_u16[i] = f32_to_f16_rne(x_raw[i]);
        x_bf16_u16[i] = f32_to_bf16_rne(x_raw[i]);
    }
    let x_f16_f64: Vec<f64> = x_f16_u16[..max_m * k]
        .iter()
        .map(|&h| f64::from(f16_to_f32(h)))
        .collect();
    let x_bf16_f64: Vec<f64> = x_bf16_u16[..max_m * k]
        .iter()
        .map(|&b| f64::from(bf16_to_f32(b)))
        .collect();

    let x_f16_buf = device
        .buffer_from_bytes(&u16_bytes(&x_f16_u16))
        .map_err(|e| gpu_err("w4b x_f16_buf", e))?;
    let x_bf16_buf = device
        .buffer_from_bytes(&u16_bytes(&x_bf16_u16))
        .map_err(|e| gpu_err("w4b x_bf16_buf", e))?;

    let make_bf16_planar =
        |out_f: usize, seed: u64| -> Result<(PlanarBf16Weight, Vec<f64>), String> {
            let vals_u16: Vec<u16> = prng_f32(out_f * k, seed, 0.35)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect();
            let vals_f64: Vec<f64> = vals_u16
                .iter()
                .map(|&b| f64::from(bf16_to_f32(b)))
                .collect();
            let raw_buf = device
                .buffer_from_bytes(&u16_bytes(&vals_u16))
                .map_err(|e| gpu_err("w4b bf16 src", e))?;
            let planar = repack_bf16_to_planar(device, out_f, k, &raw_buf)
                .map_err(|e| gpu_err("w4b repack bf16", e))?;
            Ok((planar, vals_f64))
        };

    let (pl_w0, w0_f64) = make_bf16_planar(n_main, 9501)?;
    let (pl_w1, w1_f64) = make_bf16_planar(n_leg1, 9502)?;
    let (pl_w2, w2_f64) = make_bf16_planar(n_leg2, 9503)?;
    let (pl_w3, w3_f64) = make_bf16_planar(n_leg3, 9504)?;
    let (pl_gate, gate_f64) = make_bf16_planar(n_main, 9505)?;
    let (pl_up, up_f64) = make_bf16_planar(n_main, 9506)?;

    // Also prepare Q6 and Q8 planar weights for mixed `FMT == 3u` sibling check.
    let q6_codes: Vec<u8> = (0..n_leg1 * k)
        .map(|i| ((i.wrapping_mul(37).wrapping_add(9)) & 0x3F) as u8)
        .collect();
    let s6_u16: Vec<u16> = prng_f32(n_leg1 * (k / 64), 9511, 0.02)
        .into_iter()
        .map(|v| f32_to_bf16_rne(v.abs() + 0.004))
        .collect();
    let b6_u16: Vec<u16> = prng_f32(n_leg1 * (k / 64), 9512, 0.12)
        .into_iter()
        .map(f32_to_bf16_rne)
        .collect();
    let mut w_q6_f64 = vec![0.0f64; n_leg1 * k];
    for r in 0..n_leg1 {
        for g in 0..(k / 64) {
            let s = f64::from(bf16_to_f32(s6_u16[r * (k / 64) + g]));
            let b = f64::from(bf16_to_f32(b6_u16[r * (k / 64) + g]));
            for j in 0..64 {
                w_q6_f64[r * k + g * 64 + j] = f64::from(q6_codes[r * k + g * 64 + j]) * s + b;
            }
        }
    }
    let pl_q6 = repack_q6_to_planar(
        device,
        n_leg1,
        k,
        64,
        &device
            .buffer_from_bytes(&u32_bytes(&pack_q6_words(&q6_codes)))
            .map_err(|e| gpu_err("w4b q6 p", e))?,
        &device
            .buffer_from_bytes(&u16_bytes(&s6_u16))
            .map_err(|e| gpu_err("w4b q6 s", e))?,
        &device
            .buffer_from_bytes(&u16_bytes(&b6_u16))
            .map_err(|e| gpu_err("w4b q6 b", e))?,
    )
    .map_err(|e| gpu_err("w4b repack q6", e))?;

    let scalar_logits = prng_f32(32, 9520, 1.5);
    let scalar_gate_buf = device
        .buffer_from_bytes(&f32_bytes(&scalar_logits))
        .map_err(|e| gpu_err("w4b scalar_gate_buf", e))?;

    for &m in &[1usize, 7, 8, 9, 15, 16, 17, 25, 32, 64, 129] {
        let raw_f16 = RawF16Act::unpadded(
            x_f16_buf
                .byte_slice(0, m * k * 2)
                .map_err(|e| gpu_err("w4b x_f16 slice", e))?,
            m,
            k,
        )
        .map_err(|e| gpu_err("w4b raw_f16", e))?;
        let raw_bf16 = RawBf16Act::unpadded(
            x_bf16_buf
                .byte_slice(0, m * k * 2)
                .map_err(|e| gpu_err("w4b x_bf16 slice", e))?,
            m,
            k,
        )
        .map_err(|e| gpu_err("w4b raw_bf16", e))?;

        let ref0_f16 = cpu_matmul_f64(&x_f16_f64[..m * k], &w0_f64, m, n_main, k);
        let ref1_f16 = cpu_matmul_f64(&x_f16_f64[..m * k], &w1_f64, m, n_leg1, k);
        let ref2_f16 = cpu_matmul_f64(&x_f16_f64[..m * k], &w2_f64, m, n_leg2, k);
        let ref3_f16 = cpu_matmul_f64(&x_f16_f64[..m * k], &w3_f64, m, n_leg3, k);
        let ref_q6_f16 = cpu_matmul_f64(&x_f16_f64[..m * k], &w_q6_f64, m, n_leg1, k);

        // 2a. Single-proj `encode_bf16_planar_matmul_f16a_typed` + `LinearWeight::Bf16Planar`.
        let out_auto = device
            .buffer(m * n_main * 4)
            .map_err(|e| gpu_err("w4b out_auto", e))?;
        let out_disp = device
            .buffer(m * n_main * 4)
            .map_err(|e| gpu_err("w4b out_disp", e))?;
        let enc = device.encode().map_err(|e| gpu_err("w4b enc single", e))?;
        let _ =
            encode_bf16_planar_matmul_f16a_typed(&enc, &raw_f16, &pl_w0, &out_auto, n_main, false)
                .map_err(|e| gpu_err("bf16_planar_f16a_typed", e))?;
        let _ = encode_linear_typed(
            &enc,
            LinearParams::f32_out(m, n_main, k),
            LinearInput::RawF16(raw_f16.clone()),
            LinearWeight::Bf16Planar(&pl_w0),
            &out_disp,
            LinearScratch::default(),
        )
        .map_err(|e| gpu_err("encode_linear_typed Bf16Planar", e))?;
        enc.finish().map_err(|e| gpu_err("w4b single finish", e))?;

        let mut got_auto = out_auto
            .read_f32()
            .map_err(|e| gpu_err("w4b read auto", e))?;
        let mut got_disp = out_disp
            .read_f32()
            .map_err(|e| gpu_err("w4b read disp", e))?;
        let (a, r) = check_parity(
            &format!("bf16_planar_f16a_auto(M={m},N={n_main})"),
            &ref0_f16,
            &mut got_auto,
            tol_abs,
            tol_rel,
            inject_perturbation && m == 17,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        let (a, r) = check_parity(
            &format!("linear_dispatch_bf16_planar(M={m},N={n_main})"),
            &ref0_f16,
            &mut got_disp,
            tol_abs,
            tol_rel,
            false,
        )?;
        worst_abs = worst_abs.max(a);
        worst_rel = worst_rel.max(r);
        cases += 2;

        // Exercise explicit small-M schedules (`Sk4M16`/`Sk8M16`/`Sk4R32`/`Sk8R32`) and fused
        // gate+up+SwiGLU+scalar-sigmoid (`m16` and `r32`).
        if m <= 32 {
            let scheds = if m <= 16 {
                [PlanarM16Schedule::Sk4M16, PlanarM16Schedule::Sk8M16]
            } else {
                [PlanarM16Schedule::Sk4R32, PlanarM16Schedule::Sk8R32]
            };
            for sched in scheds {
                let out_m16 = device
                    .buffer(m * n_main * 4)
                    .map_err(|e| gpu_err("w4b out_m16", e))?;
                let s0 = device
                    .buffer(m * n_main * 4)
                    .map_err(|e| gpu_err("w4b sib0", e))?;
                let s1 = device
                    .buffer(m * n_leg1 * 4)
                    .map_err(|e| gpu_err("w4b sib1", e))?;
                let s2 = device
                    .buffer(m * n_leg2 * 4)
                    .map_err(|e| gpu_err("w4b sib2", e))?;
                let s3 = device
                    .buffer(m * n_leg3 * 4)
                    .map_err(|e| gpu_err("w4b sib3", e))?;
                let mix0 = device
                    .buffer(m * n_main * 4)
                    .map_err(|e| gpu_err("w4b mix0", e))?;
                let mix1 = device
                    .buffer(m * n_leg1 * 4)
                    .map_err(|e| gpu_err("w4b mix1", e))?;
                let enc_m = device.encode().map_err(|e| gpu_err("w4b enc m16", e))?;
                let _ = encode_bf16_planar_matmul_f16a_m16_typed(
                    &enc_m, &raw_f16, &pl_w0, &out_m16, n_main, false, sched,
                )
                .map_err(|e| gpu_err("bf16_planar_f16a_m16", e))?;
                let _ = encode_planar_siblings_f16a_m16_typed(
                    &enc_m,
                    &raw_f16,
                    &[
                        PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(&pl_w0), &s0),
                        PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(&pl_w1), &s1),
                        PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(&pl_w2), &s2),
                        PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(&pl_w3), &s3),
                    ],
                    false,
                    sched,
                )
                .map_err(|e| gpu_err("all_bf16_planar_sib", e))?;
                let _ = encode_planar_siblings_f16a_m16_typed(
                    &enc_m,
                    &raw_f16,
                    &[
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarBf16(&pl_w0),
                            &mix0,
                        ),
                        PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarQ6(&pl_q6), &mix1),
                    ],
                    false,
                    sched,
                )
                .map_err(|e| gpu_err("mixed_fmt3_planar_sib", e))?;
                enc_m.finish().map_err(|e| gpu_err("w4b m16 finish", e))?;

                let mut got_m16 = out_m16.read_f32().map_err(|e| gpu_err("w4b r m16", e))?;
                let mut got_s0 = s0.read_f32().map_err(|e| gpu_err("w4b r s0", e))?;
                let mut got_s1 = s1.read_f32().map_err(|e| gpu_err("w4b r s1", e))?;
                let mut got_s2 = s2.read_f32().map_err(|e| gpu_err("w4b r s2", e))?;
                let mut got_s3 = s3.read_f32().map_err(|e| gpu_err("w4b r s3", e))?;
                let mut got_mix0 = mix0.read_f32().map_err(|e| gpu_err("w4b r mix0", e))?;
                let mut got_mix1 = mix1.read_f32().map_err(|e| gpu_err("w4b r mix1", e))?;
                for (tag, want, got) in [
                    ("bf16_planar_m16", &ref0_f16, &mut got_m16),
                    ("bf16_planar_sib4_leg0", &ref0_f16, &mut got_s0),
                    ("bf16_planar_sib4_leg1", &ref1_f16, &mut got_s1),
                    ("bf16_planar_sib4_leg2", &ref2_f16, &mut got_s2),
                    ("bf16_planar_sib4_leg3", &ref3_f16, &mut got_s3),
                    ("bf16_planar_mixed_fmt3_leg0", &ref0_f16, &mut got_mix0),
                    ("bf16_planar_mixed_fmt3_leg1_q6", &ref_q6_f16, &mut got_mix1),
                ] {
                    let (a, r) = check_parity(
                        &format!("{tag}(M={m},sched={sched:?})"),
                        want,
                        got,
                        tol_abs,
                        tol_rel,
                        false,
                    )?;
                    worst_abs = worst_abs.max(a);
                    worst_rel = worst_rel.max(r);
                    cases += 1;
                }
            }

            for &with_gate in &[false, true] {
                let out_gu = device
                    .buffer(m * n_main * 2)
                    .map_err(|e| gpu_err("w4b out_gu", e))?;
                let enc_gu = device.encode().map_err(|e| gpu_err("w4b enc gu", e))?;
                let _ = encode_bf16_planar_gate_up_swiglu_gated_f16a_into(
                    &enc_gu,
                    &raw_f16,
                    &pl_gate,
                    &pl_up,
                    with_gate.then_some(&scalar_gate_buf),
                    &out_gu,
                )
                .map_err(|e| gpu_err("bf16_planar_gate_up_swiglu_gated", e))?;
                enc_gu.finish().map_err(|e| gpu_err("w4b gu finish", e))?;

                let raw_gu = out_gu
                    .read_range(0, m * n_main * 2)
                    .map_err(|e| gpu_err("w4b read gu", e))?;
                let mut got_gu: Vec<f32> = raw_gu
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                    .collect();
                let ref_g = cpu_matmul_f64(&x_f16_f64[..m * k], &gate_f64, m, n_main, k);
                let ref_u = cpu_matmul_f64(&x_f16_f64[..m * k], &up_f64, m, n_main, k);
                let mut want_gu = vec![0.0f32; m * n_main];
                for r in 0..m {
                    let sg = if with_gate {
                        1.0 / (1.0 + (-f64::from(scalar_logits[r])).exp())
                    } else {
                        1.0
                    };
                    for c in 0..n_main {
                        let gv = f64::from(ref_g[r * n_main + c]);
                        let uv = f64::from(ref_u[r * n_main + c]);
                        want_gu[r * n_main + c] = ((gv / (1.0 + (-gv).exp())) * uv * sg) as f32;
                    }
                }
                let (a, r) = check_parity(
                    &format!("bf16_planar_gate_up_swiglu_gated(M={m},gate={with_gate})"),
                    &want_gu,
                    &mut got_gu,
                    1.8e-2,
                    tol_rel,
                    false,
                )?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        } else {
            // `M in {64, 129}`: verify `m64`/`m128` native `bfloat` matmul & `FMT == 3u` sibling (`F32` & `Bf16` out).
            for &bf16_out in &[false, true] {
                let elem_bytes = if bf16_out { 2 } else { 4 };
                let out_bf = device
                    .buffer(m * n_main * elem_bytes)
                    .map_err(|e| gpu_err("w4b out_bf", e))?;
                let sib_bf0 = device
                    .buffer(m * n_main * elem_bytes)
                    .map_err(|e| gpu_err("w4b sib_bf0", e))?;
                let sib_bf1 = device
                    .buffer(m * n_leg1 * elem_bytes)
                    .map_err(|e| gpu_err("w4b sib_bf1", e))?;
                let enc_b = device.encode().map_err(|e| gpu_err("w4b enc bf16a", e))?;
                let _ = encode_bf16_planar_matmul_bf16a_typed(
                    &enc_b, &raw_bf16, &pl_w0, &out_bf, n_main, bf16_out,
                )
                .map_err(|e| gpu_err("bf16_planar_bf16a", e))?;
                let _ = encode_planar_siblings_bf16a_typed(
                    &enc_b,
                    &raw_bf16,
                    &[
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarBf16(&pl_w0),
                            &sib_bf0,
                        ),
                        PlanarSiblingLeg::contiguous(
                            PlanarSiblingWeight::PlanarQ6(&pl_q6),
                            &sib_bf1,
                        ),
                    ],
                    bf16_out,
                )
                .map_err(|e| gpu_err("sib_bf16a_fmt3", e))?;
                enc_b.finish().map_err(|e| gpu_err("w4b bf16a finish", e))?;

                let read_out = |b: &metal::nn::Buffer, count: usize| -> Result<Vec<f32>, String> {
                    if bf16_out {
                        read_bf16_as_f32(b, count)
                    } else {
                        b.read_f32().map_err(|e| gpu_err("w4b read_f32", e))
                    }
                };
                let ref0_bf16 = cpu_matmul_f64(&x_bf16_f64[..m * k], &w0_f64, m, n_main, k);
                let ref_q6_bf16 = cpu_matmul_f64(&x_bf16_f64[..m * k], &w_q6_f64, m, n_leg1, k);
                let out_tol = if bf16_out { 1.8e-2 } else { tol_abs };
                let mut got_single = read_out(&out_bf, m * n_main)?;
                let mut got_sib0 = read_out(&sib_bf0, m * n_main)?;
                let mut got_sib1 = read_out(&sib_bf1, m * n_leg1)?;
                for (tag, want, got) in [
                    ("bf16_planar_bf16a", &ref0_bf16, &mut got_single),
                    ("bf16_planar_sib_bf16a_fmt3_leg0", &ref0_bf16, &mut got_sib0),
                    (
                        "bf16_planar_sib_bf16a_fmt3_leg1",
                        &ref_q6_bf16,
                        &mut got_sib1,
                    ),
                ] {
                    let (a, r) = check_parity(
                        &format!("{tag}(M={m},bf16_out={bf16_out})"),
                        want,
                        got,
                        out_tol,
                        tol_rel,
                        false,
                    )?;
                    worst_abs = worst_abs.max(a);
                    worst_rel = worst_rel.max(r);
                    cases += 1;
                }
            }
        }
    }

    // 3. `M = 17..=32` single-read 2D Split-K `q{4,5,6,8}_matmul_sg_tensor_r32_sk8_part`
    //    with unaligned `N = 35`, `out_stride = 40`, `K = 512`, and `0x7E00` NaN tail poisoning.
    {
        let n_part = 35usize;
        let stride_part = 40usize;
        let k_part = 512usize;
        let groups_part = k_part / 64;
        let xp_raw = prng_f32(32 * k_part, 9601, 0.4);
        let mut xp_f16_u16 = vec![0x7E00u16; 48 * k_part];
        for i in 0..32 * k_part {
            xp_f16_u16[i] = f32_to_f16_rne(xp_raw[i]);
        }
        let xp_f16_f64: Vec<f64> = xp_f16_u16[..32 * k_part]
            .iter()
            .map(|&h| f64::from(f16_to_f32(h)))
            .collect();
        let xp_buf = device
            .buffer_from_bytes(&u16_bytes(&xp_f16_u16))
            .map_err(|e| gpu_err("r32_sk8_part xp_buf", e))?;

        let s_p = prng_f32(n_part * groups_part, 9602, 0.02)
            .into_iter()
            .map(|v| f32_to_bf16_rne(v.abs() + 0.004))
            .collect::<Vec<_>>();
        let b_p = prng_f32(n_part * groups_part, 9603, 0.12)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect::<Vec<_>>();
        let sp_buf = device
            .buffer_from_bytes(&u16_bytes(&s_p))
            .map_err(|e| gpu_err("r32_sk8_part sp_buf", e))?;
        let bp_buf = device
            .buffer_from_bytes(&u16_bytes(&b_p))
            .map_err(|e| gpu_err("r32_sk8_part bp_buf", e))?;

        for bits in [4usize, 5, 6, 8] {
            let max_q = (1usize << bits) - 1;
            let codes: Vec<u8> = (0..n_part * k_part)
                .map(|i| ((i.wrapping_mul(29 + bits).wrapping_add(7)) & max_q) as u8)
                .collect();
            let packed_words = match bits {
                4 => pack_q4_words(&codes),
                5 => pack_q5_words(&codes),
                6 => pack_q6_words(&codes),
                8 => pack_q8_words(&codes),
                _ => unreachable!(),
            };
            let wp_buf = device
                .buffer_from_bytes(&u32_bytes(&packed_words))
                .map_err(|e| gpu_err("r32_sk8_part wp_buf", e))?;
            let mut w_f64 = vec![0.0f64; n_part * k_part];
            for r in 0..n_part {
                for g in 0..groups_part {
                    let s = f64::from(bf16_to_f32(s_p[r * groups_part + g]));
                    let b = f64::from(bf16_to_f32(b_p[r * groups_part + g]));
                    for j in 0..64 {
                        w_f64[r * k_part + g * 64 + j] =
                            f64::from(codes[r * k_part + g * 64 + j]) * s + b;
                    }
                }
            }

            for &m_part in &[17usize, 25, 32] {
                let raw_part = RawF16Act::unpadded(
                    xp_buf
                        .byte_slice(0, m_part * k_part * 2)
                        .map_err(|e| gpu_err("r32_sk8_part xp slice", e))?,
                    m_part,
                    k_part,
                )
                .map_err(|e| gpu_err("r32_sk8_part raw_part", e))?;
                let part_buf = device
                    .buffer(8 * m_part * stride_part * 4)
                    .map_err(|e| gpu_err("r32_sk8_part part_buf", e))?;
                let enc = device
                    .encode()
                    .map_err(|e| gpu_err("r32_sk8_part enc", e))?;
                match bits {
                    4 => encode_q4_matmul_sg_tensor_r32_sk8_part_typed(
                        &enc,
                        n_part,
                        stride_part,
                        &raw_part,
                        &wp_buf,
                        &sp_buf,
                        &bp_buf,
                        &part_buf,
                    ),
                    5 => encode_q5_matmul_sg_tensor_r32_sk8_part_typed(
                        &enc,
                        n_part,
                        stride_part,
                        &raw_part,
                        &wp_buf,
                        &sp_buf,
                        &bp_buf,
                        &part_buf,
                    ),
                    6 => encode_q6_matmul_sg_tensor_r32_sk8_part_typed(
                        &enc,
                        n_part,
                        stride_part,
                        &raw_part,
                        &wp_buf,
                        &sp_buf,
                        &bp_buf,
                        &part_buf,
                    ),
                    8 => encode_q8_matmul_sg_tensor_r32_sk8_part_typed(
                        &enc,
                        n_part,
                        stride_part,
                        &raw_part,
                        &wp_buf,
                        &sp_buf,
                        &bp_buf,
                        &part_buf,
                    ),
                    _ => unreachable!(),
                }
                .map_err(|e| gpu_err("encode r32_sk8_part", e))?;
                enc.finish()
                    .map_err(|e| gpu_err("r32_sk8_part finish", e))?;

                let partials = part_buf
                    .read_f32()
                    .map_err(|e| gpu_err("r32_sk8_part read", e))?;
                let mut summed = vec![0.0f32; m_part * n_part];
                for r in 0..m_part {
                    for c in 0..n_part {
                        let mut acc = 0.0f64;
                        for ks in 0..8 {
                            acc += f64::from(partials[(ks * m_part + r) * stride_part + c]);
                        }
                        summed[r * n_part + c] = acc as f32;
                    }
                }
                let want = cpu_matmul_f64(
                    &xp_f16_f64[..m_part * k_part],
                    &w_f64,
                    m_part,
                    n_part,
                    k_part,
                );
                let (a, r) = check_parity(
                    &format!("q{bits}_matmul_sg_tensor_r32_sk8_part(M={m_part},N={n_part})"),
                    &want,
                    &mut summed,
                    tol_abs,
                    tol_rel,
                    false,
                )?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        }

        // Negative controls: reject `rows <= 16` / `rows > 32` for `r32_sk8_part`,
        // misaligned `PlanarBf16Weight` / `RawF16Act`, and 1-ulp weight perturbation.
        let mis_raw = device
            .buffer(32 * k * 2 + 32)
            .map_err(|e| gpu_err("w4b neg mis_raw", e))?;
        let mis_f16 = RawF16Act::unpadded(
            mis_raw
                .byte_slice(2, 16 * k * 2)
                .map_err(|e| gpu_err("w4b neg mis_f16", e))?,
            16,
            k,
        )
        .map_err(|e| gpu_err("w4b neg RawF16Act", e))?;
        let out_neg = device
            .buffer(32 * n_main * 4)
            .map_err(|e| gpu_err("w4b neg out_neg", e))?;
        let part_neg = device
            .buffer(8 * 32 * stride_part * 4)
            .map_err(|e| gpu_err("w4b neg part_neg", e))?;
        let raw_16 = RawF16Act::unpadded(
            xp_buf
                .byte_slice(0, 16 * k_part * 2)
                .map_err(|e| gpu_err("w4b neg raw_16 slice", e))?,
            16,
            k_part,
        )
        .map_err(|e| gpu_err("w4b neg raw_16", e))?;
        let enc_neg = device.encode().map_err(|e| gpu_err("w4b neg enc", e))?;
        if encode_bf16_repack_planar_g64(&enc_neg, 64, 64, &mis_f16.buf().clone(), &pl_w0).is_ok() {
            return Err(
                "encode_bf16_repack_planar_g64 accepted misaligned/mismatched inputs".into(),
            );
        }
        if encode_bf16_planar_matmul_f16a_m16_typed(
            &enc_neg,
            &mis_f16,
            &pl_w0,
            &out_neg,
            n_main,
            false,
            PlanarM16Schedule::Sk4M16,
        )
        .is_ok()
        {
            return Err(
                "encode_bf16_planar_matmul_f16a_m16_typed accepted 2B-misaligned RawF16Act".into(),
            );
        }
        if encode_bf16_planar_gate_up_swiglu_gated_f16a_into(
            &enc_neg, &mis_f16, &pl_gate, &pl_up, None, &out_neg,
        )
        .is_ok()
        {
            return Err("encode_bf16_planar_gate_up_swiglu_gated_f16a_into accepted 2B-misaligned RawF16Act".into());
        }
        if encode_q8_matmul_sg_tensor_r32_sk8_part_typed(
            &enc_neg,
            n_part,
            stride_part,
            &raw_16,
            &sp_buf,
            &sp_buf,
            &bp_buf,
            &part_neg,
        )
        .is_ok()
        {
            return Err("encode_q8_matmul_sg_tensor_r32_sk8_part_typed accepted rows=16".into());
        }
        enc_neg.finish().map_err(|e| gpu_err("w4b neg finish", e))?;

        // Negative control: 1-ulp BF16 weight perturbation across a row of 1.0f32 (0x3F80 -> 0x3F81)
        // must fail parity against the unperturbed reference.
        let m_pert = 8usize;
        let ones_f16 = vec![f32_to_f16_rne(1.0); m_pert * k];
        let ones_f16_buf = device
            .buffer_from_bytes(&u16_bytes(&ones_f16))
            .map_err(|e| gpu_err("w4b pert x_f16", e))?;
        let ones_raw =
            RawF16Act::unpadded(ones_f16_buf, m_pert, k).map_err(|e| gpu_err("w4b pert raw", e))?;
        let unpert_u16 = vec![f32_to_bf16_rne(1.0); n_main * k];
        let mut pert_u16 = unpert_u16.clone();
        for v in pert_u16.iter_mut().take(k) {
            *v = v.wrapping_add(1);
        }
        let pert_src = device
            .buffer_from_bytes(&u16_bytes(&pert_u16))
            .map_err(|e| gpu_err("w4b pert src", e))?;
        let pert_planar = repack_bf16_to_planar(device, n_main, k, &pert_src)
            .map_err(|e| gpu_err("w4b pert planar", e))?;
        let pert_out = device
            .buffer(m_pert * n_main * 4)
            .map_err(|e| gpu_err("w4b pert out", e))?;
        let enc_p = device.encode().map_err(|e| gpu_err("w4b pert enc", e))?;
        let _ = encode_bf16_planar_matmul_f16a_m16_typed(
            &enc_p,
            &ones_raw,
            &pert_planar,
            &pert_out,
            n_main,
            false,
            PlanarM16Schedule::Sk4M16,
        )
        .map_err(|e| gpu_err("w4b pert matmul", e))?;
        enc_p.finish().map_err(|e| gpu_err("w4b pert finish", e))?;
        let mut got_pert = pert_out
            .read_f32()
            .map_err(|e| gpu_err("w4b pert read", e))?;
        let want_unpert = vec![k as f32; m_pert * n_main];
        if check_parity(
            "bf16_planar_1ulp_neg_ctrl",
            &want_unpert,
            &mut got_pert,
            1.0e-3,
            1.0e-3,
            false,
        )
        .is_ok()
        {
            return Err(
                "bf16_planar negative control failed: 1-ulp weight perturbation was not rejected"
                    .into(),
            );
        }
        cases += 5;
    }

    // 4. `bf16_planar_sibling_matmul_tensor_f16a_sk8_r8` FP64 parity + routing gate + negative control
    //    at `K = 1024` (`k_groups = 16 >= 8`, >= 2 K-groups/simdgroup) vs `K = 512` (`k_groups = 8`).
    {
        if bf16_planar_sibling_m16_schedule_and_kernel(8, 1024)
            != (
                PlanarM16Schedule::Sk8M16,
                BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL,
            )
            || bf16_planar_sibling_m16_schedule_and_kernel(8, 512)
                != (
                    PlanarM16Schedule::Sk4M16,
                    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL,
                )
            || bf16_planar_sibling_m16_schedule_and_kernel(16, 1024)
                != (
                    PlanarM16Schedule::Sk4M16,
                    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
                )
            || bf16_planar_sibling_m16_schedule_and_kernel(32, 1024)
                != (
                    PlanarM16Schedule::Sk4R32,
                    BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
                )
        {
            return Err(
                "bf16_planar_sibling_m16_schedule_and_kernel routing contract mismatch".into(),
            );
        }

        let k_sk8 = 1024usize;
        let k_sk4 = 512usize;
        let leg_ns = [195usize, 67, 35, 33];
        let max_m_sk8 = 25usize;
        let poison_m_sk8 = 48usize;

        let x_sk8_raw = prng_f32(max_m_sk8 * k_sk8, 9701, 0.55);
        let mut x_sk8_u16 = vec![0x7E00u16; poison_m_sk8 * k_sk8];
        for i in 0..max_m_sk8 * k_sk8 {
            x_sk8_u16[i] = f32_to_f16_rne(x_sk8_raw[i]);
        }
        let x_sk8_f64: Vec<f64> = x_sk8_u16[..max_m_sk8 * k_sk8]
            .iter()
            .map(|&h| f64::from(f16_to_f32(h)))
            .collect();
        let x_sk8_buf = device
            .buffer_from_bytes(&u16_bytes(&x_sk8_u16))
            .map_err(|e| gpu_err("sib_sk8 x_buf", e))?;

        let mut legs_sk8 = Vec::with_capacity(leg_ns.len());
        let mut legs_sk8_f64 = Vec::with_capacity(leg_ns.len());
        let mut legs_sk4_512 = Vec::with_capacity(leg_ns.len());
        let mut legs_sk4_512_f64 = Vec::with_capacity(leg_ns.len());
        for (li, &out_f) in leg_ns.iter().enumerate() {
            let w_u16: Vec<u16> = prng_f32(out_f * k_sk8, 9710 + li as u64, 0.35)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect();
            let w_f64: Vec<f64> = w_u16.iter().map(|&b| f64::from(bf16_to_f32(b))).collect();
            let src = device
                .buffer_from_bytes(&u16_bytes(&w_u16))
                .map_err(|e| gpu_err("sib_sk8 w_src", e))?;
            let pl = repack_bf16_to_planar(device, out_f, k_sk8, &src)
                .map_err(|e| gpu_err("sib_sk8 repack", e))?;
            legs_sk8.push(pl);
            legs_sk8_f64.push(w_f64);

            let w512_u16: Vec<u16> = prng_f32(out_f * k_sk4, 9720 + li as u64, 0.35)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect();
            let w512_f64: Vec<f64> = w512_u16
                .iter()
                .map(|&b| f64::from(bf16_to_f32(b)))
                .collect();
            let src512 = device
                .buffer_from_bytes(&u16_bytes(&w512_u16))
                .map_err(|e| gpu_err("sib_sk4_512 w_src", e))?;
            let pl512 = repack_bf16_to_planar(device, out_f, k_sk4, &src512)
                .map_err(|e| gpu_err("sib_sk4_512 repack", e))?;
            legs_sk4_512.push(pl512);
            legs_sk4_512_f64.push(w512_f64);
        }

        let out_sk8_bufs: Vec<_> = leg_ns
            .iter()
            .map(|&out_f| {
                device
                    .buffer(max_m_sk8 * out_f * 4)
                    .map_err(|e| gpu_err("sib_sk8 out", e))
            })
            .collect::<Result<Vec<_>, _>>()?;

        for &(m_case, expected_kernel) in &[
            (1usize, BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL),
            (7usize, BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL),
            (8usize, BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL),
            (
                16usize,
                BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_M16_KERNEL,
            ),
            (
                25usize,
                BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R32_KERNEL,
            ),
        ] {
            let raw_case = RawF16Act::unpadded(
                x_sk8_buf
                    .byte_slice(0, m_case * k_sk8 * 2)
                    .map_err(|e| gpu_err("sib_sk8 x slice", e))?,
                m_case,
                k_sk8,
            )
            .map_err(|e| gpu_err("sib_sk8 raw_case", e))?;
            let leg_args: Vec<PlanarSiblingLeg<'_>> = legs_sk8
                .iter()
                .zip(out_sk8_bufs.iter())
                .map(|(w, o)| PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(w), o))
                .collect();
            let enc = device.encode().map_err(|e| gpu_err("sib_sk8 enc", e))?;
            let got_kernel = encode_planar_siblings_f16a_typed(&enc, &raw_case, &leg_args, false)
                .map_err(|e| gpu_err("sib_sk8 encode", e))?;
            enc.finish().map_err(|e| gpu_err("sib_sk8 finish", e))?;
            if got_kernel != expected_kernel {
                return Err(format!(
                    "encode_planar_siblings_f16a_typed(M={m_case}, K={k_sk8}) dispatched {got_kernel}, expected {expected_kernel}"
                ));
            }
            for (li, &out_f) in leg_ns.iter().enumerate() {
                let want = cpu_matmul_f64(
                    &x_sk8_f64[..m_case * k_sk8],
                    &legs_sk8_f64[li],
                    m_case,
                    out_f,
                    k_sk8,
                );
                let all_out = out_sk8_bufs[li]
                    .read_f32()
                    .map_err(|e| gpu_err("sib_sk8 read", e))?;
                let mut got = all_out[..m_case * out_f].to_vec();
                let (a, r) = check_parity(
                    &format!("bf16_planar_sib_auto(M={m_case},K={k_sk8},leg={li})"),
                    &want,
                    &mut got,
                    tol_abs,
                    tol_rel,
                    false,
                )?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        }

        // Verify K = 512, M = 8 stays on `sk4_r8` and passes FP64 parity.
        {
            let m_512 = 8usize;
            let raw_512 = RawF16Act::unpadded(
                x_sk8_buf
                    .byte_slice(0, m_512 * k_sk4 * 2)
                    .map_err(|e| gpu_err("sib_512 x slice", e))?,
                m_512,
                k_sk4,
            )
            .map_err(|e| gpu_err("sib_512 raw", e))?;
            let leg_args: Vec<PlanarSiblingLeg<'_>> = legs_sk4_512
                .iter()
                .zip(out_sk8_bufs.iter())
                .map(|(w, o)| PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(w), o))
                .collect();
            let enc = device.encode().map_err(|e| gpu_err("sib_512 enc", e))?;
            let got_kernel = encode_planar_siblings_f16a_typed(&enc, &raw_512, &leg_args, false)
                .map_err(|e| gpu_err("sib_512 encode", e))?;
            enc.finish().map_err(|e| gpu_err("sib_512 finish", e))?;
            if got_kernel != BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL {
                return Err(format!(
                    "encode_planar_siblings_f16a_typed(M={m_512}, K={k_sk4}) dispatched {got_kernel}, expected {BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK4_R8_KERNEL}"
                ));
            }
            for (li, &out_f) in leg_ns.iter().enumerate() {
                let want = cpu_matmul_f64(
                    &x_sk8_f64[..m_512 * k_sk4],
                    &legs_sk4_512_f64[li],
                    m_512,
                    out_f,
                    k_sk4,
                );
                let all_out = out_sk8_bufs[li]
                    .read_f32()
                    .map_err(|e| gpu_err("sib_512 read", e))?;
                let mut got = all_out[..m_512 * out_f].to_vec();
                let (a, r) = check_parity(
                    &format!("bf16_planar_sib_512_sk4(M={m_512},leg={li})"),
                    &want,
                    &mut got,
                    tol_abs,
                    tol_rel,
                    false,
                )?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        }

        // Negative controls for `bf16_planar_sibling_matmul_tensor_f16a_sk8_r8`:
        // (1) 2B-misaligned RawF16Act rejected, (2) 1-ulp BF16 weight perturbation rejected.
        let mis_sk8_buf = device
            .buffer(8 * k_sk8 * 2 + 32)
            .map_err(|e| gpu_err("sib_sk8 neg mis_buf", e))?;
        let mis_sk8_act = RawF16Act::unpadded(
            mis_sk8_buf
                .byte_slice(2, 8 * k_sk8 * 2)
                .map_err(|e| gpu_err("sib_sk8 neg mis_slice", e))?,
            8,
            k_sk8,
        )
        .map_err(|e| gpu_err("sib_sk8 neg mis_act", e))?;
        let mis_legs: Vec<PlanarSiblingLeg<'_>> = legs_sk8
            .iter()
            .zip(out_sk8_bufs.iter())
            .map(|(w, o)| PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(w), o))
            .collect();
        let enc_mis = device.encode().map_err(|e| gpu_err("sib_sk8 enc_mis", e))?;
        if encode_planar_siblings_f16a_m16_typed(
            &enc_mis,
            &mis_sk8_act,
            &mis_legs,
            false,
            PlanarM16Schedule::Sk8M16,
        )
        .is_ok()
        {
            return Err(
                "encode_planar_siblings_f16a_m16_typed(Sk8M16) accepted 2B-misaligned RawF16Act"
                    .into(),
            );
        }
        enc_mis
            .finish()
            .map_err(|e| gpu_err("sib_sk8 enc_mis finish", e))?;

        let m_pert_sib = 8usize;
        let ones_sk8_f16 = vec![f32_to_f16_rne(1.0); m_pert_sib * k_sk8];
        let ones_sk8_buf = device
            .buffer_from_bytes(&u16_bytes(&ones_sk8_f16))
            .map_err(|e| gpu_err("sib_sk8 pert x", e))?;
        let ones_sk8_raw = RawF16Act::unpadded(ones_sk8_buf, m_pert_sib, k_sk8)
            .map_err(|e| gpu_err("sib_sk8 pert raw", e))?;
        let ones_w_u16 = vec![f32_to_bf16_rne(1.0); leg_ns[0] * k_sk8];
        let mut pert_leg1_u16 = vec![f32_to_bf16_rne(1.0); leg_ns[1] * k_sk8];
        for v in pert_leg1_u16.iter_mut().take(k_sk8) {
            *v = v.wrapping_add(1);
        }
        let pl_ones0 = repack_bf16_to_planar(
            device,
            leg_ns[0],
            k_sk8,
            &device
                .buffer_from_bytes(&u16_bytes(&ones_w_u16))
                .map_err(|e| gpu_err("sib_sk8 pert w0", e))?,
        )
        .map_err(|e| gpu_err("sib_sk8 pert rep0", e))?;
        let pl_pert1 = repack_bf16_to_planar(
            device,
            leg_ns[1],
            k_sk8,
            &device
                .buffer_from_bytes(&u16_bytes(&pert_leg1_u16))
                .map_err(|e| gpu_err("sib_sk8 pert w1", e))?,
        )
        .map_err(|e| gpu_err("sib_sk8 pert rep1", e))?;
        let pert_sib_legs = [
            PlanarSiblingLeg::contiguous(
                PlanarSiblingWeight::PlanarBf16(&pl_ones0),
                &out_sk8_bufs[0],
            ),
            PlanarSiblingLeg::contiguous(
                PlanarSiblingWeight::PlanarBf16(&pl_pert1),
                &out_sk8_bufs[1],
            ),
        ];
        let enc_p = device
            .encode()
            .map_err(|e| gpu_err("sib_sk8 pert enc", e))?;
        let got_p_kern = encode_planar_siblings_f16a_m16_typed(
            &enc_p,
            &ones_sk8_raw,
            &pert_sib_legs,
            false,
            PlanarM16Schedule::Sk8M16,
        )
        .map_err(|e| gpu_err("sib_sk8 pert dispatch", e))?;
        enc_p
            .finish()
            .map_err(|e| gpu_err("sib_sk8 pert finish", e))?;
        if got_p_kern != BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL {
            return Err(format!(
                "bf16_planar_sibling Sk8M16 perturbation test dispatched {got_p_kern}, expected {BF16_PLANAR_SIBLING_MATMUL_TENSOR_F16A_SK8_R8_KERNEL}"
            ));
        }
        let all_p1 = out_sk8_bufs[1]
            .read_f32()
            .map_err(|e| gpu_err("sib_sk8 pert read", e))?;
        let mut got_p1 = all_p1[..m_pert_sib * leg_ns[1]].to_vec();
        let want_p1 = vec![k_sk8 as f32; m_pert_sib * leg_ns[1]];
        if check_parity(
            "bf16_planar_sibling_sk8_r8_1ulp_neg_ctrl",
            &want_p1,
            &mut got_p1,
            1.0e-3,
            1.0e-3,
            false,
        )
        .is_ok()
        {
            return Err(
                "bf16_planar_sibling_sk8_r8 negative control failed: 1-ulp leg1 perturbation was not rejected"
                    .into(),
            );
        }
        cases += 3;
    }

    // 9. Planar `Q8G64` `_r8` hyper-connection fused kernels:
    //    `q8_planar_hc_down_silu_inject_tensor_r8_sk8` (atomic last-arrival counter reset
    //    verified across back-to-back dispatches inside ONE command buffer, Folded + MixOnly)
    //    and `hc_up_gated_mix_planar_q8_r8` (`lowrank = 256` single-group + `lowrank = 320`
    //    multi-group, reading `half4* norm_half` directly, with/without `mixed_half`).
    {
        let make_planar_q8 =
            |n_out: usize, k_in: usize, seed: u64| -> Result<(PlanarQ8Weight, Vec<f32>), String> {
                let groups = k_in / 64;
                let w_raw = prng_f32(n_out * k_in, seed, 0.25);
                let mut codes = vec![0u8; n_out * k_in];
                let mut scales = vec![0u16; n_out * groups];
                let mut biases = vec![0u16; n_out * groups];
                let mut deq = vec![0.0f32; n_out * k_in];
                for r in 0..n_out {
                    for g in 0..groups {
                        let base = r * k_in + g * 64;
                        let slice = &w_raw[base..base + 64];
                        let mn = slice.iter().copied().fold(f32::INFINITY, f32::min);
                        let mx = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let sc = ((mx - mn) / 255.0).max(1e-5);
                        let sc_bf = f32_to_bf16_rne(sc);
                        let bi_bf = f32_to_bf16_rne(mn);
                        scales[r * groups + g] = sc_bf;
                        biases[r * groups + g] = bi_bf;
                        let sc_v = bf16_to_f32(sc_bf);
                        let bi_v = bf16_to_f32(bi_bf);
                        for j in 0..64 {
                            let q = ((slice[j] - bi_v) / sc_v).round().clamp(0.0, 255.0) as u8;
                            codes[base + j] = q;
                            deq[base + j] = f32::from(q) * sc_v + bi_v;
                        }
                    }
                }
                let p_buf = device
                    .buffer_from_bytes(&u32_bytes(&pack_q8_words(&codes)))
                    .map_err(|e| gpu_err("hc_planar_q8 packed", e))?;
                let s_buf = device
                    .buffer_from_bytes(&u16_bytes(&scales))
                    .map_err(|e| gpu_err("hc_planar_q8 scales", e))?;
                let b_buf = device
                    .buffer_from_bytes(&u16_bytes(&biases))
                    .map_err(|e| gpu_err("hc_planar_q8 biases", e))?;
                let pl = repack_q8_to_planar(device, n_out, k_in, 64, &p_buf, &s_buf, &b_buf)
                    .map_err(|e| gpu_err("hc_planar_q8 repack", e))?;
                Ok((pl, deq))
            };

        let inv_scale = 0.25f32;
        for &(hidden_hc, lowrank_hc, streams_hc) in &[
            (128usize, 64usize, 4usize),
            (128usize, 256usize, 4usize),
            (128usize, 320usize, 0usize),
        ] {
            let hc_hidden = 4 * hidden_hc;
            let down_out_cols = lowrank_hc + streams_hc;
            let (down_pl, down_deq) =
                make_planar_q8(down_out_cols, hc_hidden, 0xC109_0001 ^ (lowrank_hc as u64))?;
            let (up_pl, up_deq) =
                make_planar_q8(hc_hidden, lowrank_hc, 0xC109_0101 ^ (lowrank_hc as u64))?;
            let counters_bytes = q8_planar_hc_down_r8_sk8_counters_bytes(lowrank_hc, streams_hc);
            let counters_buf = device
                .buffer_from_bytes(&vec![0u8; counters_bytes.max(64)])
                .map_err(|e| gpu_err("hc_planar_q8 counters", e))?;

            for &rows in &[1usize, 2, 7, 8] {
                let norm_f32 = prng_f32(
                    rows * hc_hidden,
                    0xC109_0200 ^ ((rows as u64) << 8) ^ (lowrank_hc as u64),
                    0.8,
                );
                let norm_f16_bits: Vec<u16> = norm_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
                let norm_q: Vec<f32> = norm_f16_bits.iter().map(|&b| f16_to_f32(b)).collect();
                let norm_buf = device
                    .buffer_from_bytes(&u16_bytes(&norm_f16_bits))
                    .map_err(|e| gpu_err("hc_planar_q8 norm_f16", e))?;
                let norm_act = RawF16Act::unpadded(norm_buf, rows, hc_hidden)
                    .map_err(|e| gpu_err("hc_planar_q8 norm_act", e))?;

                let partials_buf = device
                    .buffer(q8_planar_hc_down_r8_sk8_partials_bytes(
                        rows, lowrank_hc, streams_hc,
                    ))
                    .map_err(|e| gpu_err("hc_planar_q8 partials", e))?;
                let down_half_buf = device
                    .buffer(rows * lowrank_hc * 2)
                    .map_err(|e| gpu_err("hc_planar_q8 down_half", e))?;
                let inj_buf = device
                    .buffer((rows * streams_hc.max(1)) * 4)
                    .map_err(|e| gpu_err("hc_planar_q8 inj", e))?;
                let mixed_buf = device
                    .buffer(rows * hidden_hc * 4)
                    .map_err(|e| gpu_err("hc_planar_q8 mixed", e))?;
                let mixed_half_buf = device
                    .buffer(rows * hidden_hc * 2)
                    .map_err(|e| gpu_err("hc_planar_q8 mixed_half", e))?;

                // Encode TWO consecutive `down + up` pairs in ONE command buffer reusing the
                // SAME `counters_buf` to verify atomic last-arrival reset is race-free.
                let enc = device
                    .encode()
                    .map_err(|e| gpu_err("hc_planar_q8 enc", e))?;
                for pass in 0..2 {
                    let down_act = encode_q8_planar_hc_down_silu_inject_tensor_r8_sk8_typed(
                        &enc,
                        lowrank_hc,
                        streams_hc,
                        inv_scale,
                        &norm_act,
                        &down_pl,
                        &partials_buf,
                        &counters_buf,
                        &down_half_buf,
                        (streams_hc > 0).then_some(&inj_buf),
                    )
                    .map_err(|e| gpu_err("q8_planar_hc_down_silu_inject_tensor_r8_sk8", e))?;
                    let _ = encode_hc_up_gated_mix_planar_q8_r8_typed(
                        &enc,
                        hidden_hc,
                        inv_scale,
                        &down_act,
                        &up_pl,
                        &norm_act,
                        &mixed_buf,
                        (pass == 1).then_some(&mixed_half_buf),
                    )
                    .map_err(|e| gpu_err("hc_up_gated_mix_planar_q8_r8", e))?;
                }
                enc.finish()
                    .map_err(|e| gpu_err("hc_planar_q8 finish", e))?;

                // Verify counters were cleanly reset back to 0.
                let ctrs = counters_buf
                    .read_u32()
                    .map_err(|e| gpu_err("hc_planar_q8 read counters", e))?;
                if ctrs.iter().any(|&v| v != 0) {
                    return Err(format!(
                        "q8_planar_hc_down_silu_inject_tensor_r8_sk8 left non-zero counters: {ctrs:?}"
                    ));
                }

                // FP64 reference for down + SiLU + inject and up + sigmoid gated mix.
                let mut ref_down_f16 = vec![0.0f32; rows * lowrank_hc];
                let mut ref_inj = vec![0.0f32; rows * streams_hc];
                for r in 0..rows {
                    for c in 0..down_out_cols {
                        let mut acc = 0.0f64;
                        for kk in 0..hc_hidden {
                            acc += f64::from(norm_q[r * hc_hidden + kk])
                                * f64::from(down_deq[c * hc_hidden + kk]);
                        }
                        let raw = acc * f64::from(inv_scale);
                        if c < lowrank_hc {
                            let silu = raw / (1.0 + (-raw).exp());
                            ref_down_f16[r * lowrank_hc + c] =
                                f16_to_f32(f32_to_f16_rne(silu as f32));
                        } else {
                            let inj = 2.0 / (1.0 + (-raw).exp());
                            ref_inj[r * streams_hc + (c - lowrank_hc)] = inj as f32;
                        }
                    }
                }
                let mut ref_mixed = vec![0.0f32; rows * hidden_hc];
                for r in 0..rows {
                    for d in 0..hidden_hc {
                        let mut acc_mix = 0.0f64;
                        for s in 0..4 {
                            let u_col = s * hidden_hc + d;
                            let mut up_dot = 0.0f64;
                            for kk in 0..lowrank_hc {
                                up_dot += f64::from(ref_down_f16[r * lowrank_hc + kk])
                                    * f64::from(up_deq[u_col * lowrank_hc + kk]);
                            }
                            let gate = 1.0 / (1.0 + (-up_dot).exp());
                            acc_mix += gate * f64::from(norm_q[(r * 4 + s) * hidden_hc + d]);
                        }
                        ref_mixed[r * hidden_hc + d] = (acc_mix * f64::from(inv_scale)) as f32;
                    }
                }

                let got_down_bytes = down_half_buf.read_bytes();
                let mut got_down: Vec<f32> = got_down_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .take(rows * lowrank_hc)
                    .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                    .collect();
                let (ad, rd) = check_parity(
                    &format!(
                        "q8_planar_hc_down_r8_sk8.down(L={lowrank_hc},S={streams_hc},M={rows})"
                    ),
                    &ref_down_f16,
                    &mut got_down,
                    2.5e-2,
                    2.5e-2,
                    false,
                )?;
                worst_abs = worst_abs.max(ad);
                worst_rel = worst_rel.max(rd);
                cases += 1;

                if streams_hc > 0 {
                    let mut got_inj = inj_buf
                        .read_f32()
                        .map_err(|e| gpu_err("hc_planar_q8 read inj", e))?;
                    got_inj.truncate(rows * streams_hc);
                    let (ai, ri) = check_parity(
                        &format!("q8_planar_hc_down_r8_sk8.inject(L={lowrank_hc},M={rows})"),
                        &ref_inj,
                        &mut got_inj,
                        2.5e-2,
                        2.5e-2,
                        false,
                    )?;
                    worst_abs = worst_abs.max(ai);
                    worst_rel = worst_rel.max(ri);
                    cases += 1;
                }

                let mut got_mixed = mixed_buf
                    .read_f32()
                    .map_err(|e| gpu_err("hc_planar_q8 read mixed", e))?;
                got_mixed.truncate(rows * hidden_hc);
                let (am, rm) = check_parity(
                    &format!("hc_up_gated_mix_planar_q8_r8.mixed(L={lowrank_hc},M={rows})"),
                    &ref_mixed,
                    &mut got_mixed,
                    2.5e-2,
                    2.5e-2,
                    false,
                )?;
                worst_abs = worst_abs.max(am);
                worst_rel = worst_rel.max(rm);
                cases += 1;

                let got_mh_bytes = mixed_half_buf.read_bytes();
                let mut got_mh: Vec<f32> = got_mh_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .take(rows * hidden_hc)
                    .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                    .collect();
                let (amh, rmh) = check_parity(
                    &format!("hc_up_gated_mix_planar_q8_r8.mixed_half(L={lowrank_hc},M={rows})"),
                    &ref_mixed,
                    &mut got_mh,
                    3.0e-2,
                    3.0e-2,
                    false,
                )?;
                worst_abs = worst_abs.max(amh);
                worst_rel = worst_rel.max(rmh);
                cases += 1;

                if rows == 8 && lowrank_hc == 256 {
                    let mut pert_mixed = mixed_buf
                        .read_f32()
                        .map_err(|e| gpu_err("hc_planar_q8 neg_ctrl read", e))?;
                    pert_mixed.truncate(rows * hidden_hc);
                    if check_parity(
                        "hc_planar_q8_r8_neg_ctrl",
                        &ref_mixed,
                        &mut pert_mixed,
                        2.5e-2,
                        2.5e-2,
                        true,
                    )
                    .is_ok()
                    {
                        return Err(
                            "hc_up_gated_mix_planar_q8_r8 negative control was not rejected".into(),
                        );
                    }
                }
            }
        }

        // Edge cases for `q8_planar_hc_down_silu_inject_tensor_r8_sk8` where `k_groups = in_features / 64`
        // is NOT divisible by `K_SPLITS = 4` (`k_groups = 3 < 4` with an empty split, and `k_groups = 5`
        // with uneven contiguous K ranges across splits), reusing `counters_buf` back-to-back.
        for &(in_k_edge, lowrank_edge, streams_edge) in
            &[(192usize, 64usize, 4usize), (320usize, 128usize, 0usize)]
        {
            let down_out_cols = lowrank_edge + streams_edge;
            let (down_pl, down_deq) = make_planar_q8(
                down_out_cols,
                in_k_edge,
                0xC109_0901 ^ (in_k_edge as u64) ^ ((streams_edge as u64) << 12),
            )?;
            let counters_bytes =
                q8_planar_hc_down_r8_sk8_counters_bytes(lowrank_edge, streams_edge);
            let counters_buf = device
                .buffer_from_bytes(&vec![0u8; counters_bytes.max(64)])
                .map_err(|e| gpu_err("hc_planar_q8 edge counters", e))?;

            for &rows in &[1usize, 3, 5, 8] {
                let x_f32 = prng_f32(
                    rows * in_k_edge,
                    0xC109_0A00 ^ ((rows as u64) << 8) ^ (in_k_edge as u64),
                    0.8,
                );
                let x_f16_bits: Vec<u16> = x_f32.iter().map(|&v| f32_to_f16_rne(v)).collect();
                let x_q: Vec<f32> = x_f16_bits.iter().map(|&b| f16_to_f32(b)).collect();
                let x_buf = device
                    .buffer_from_bytes(&u16_bytes(&x_f16_bits))
                    .map_err(|e| gpu_err("hc_planar_q8 edge x_f16", e))?;
                let x_act = RawF16Act::unpadded(x_buf, rows, in_k_edge)
                    .map_err(|e| gpu_err("hc_planar_q8 edge x_act", e))?;

                let partials_buf = device
                    .buffer(q8_planar_hc_down_r8_sk8_partials_bytes(
                        rows,
                        lowrank_edge,
                        streams_edge,
                    ))
                    .map_err(|e| gpu_err("hc_planar_q8 edge partials", e))?;
                let down_half_buf = device
                    .buffer(rows * lowrank_edge * 2)
                    .map_err(|e| gpu_err("hc_planar_q8 edge down_half", e))?;
                let inj_buf = device
                    .buffer((rows * streams_edge.max(1)) * 4)
                    .map_err(|e| gpu_err("hc_planar_q8 edge inj", e))?;

                let enc = device
                    .encode()
                    .map_err(|e| gpu_err("hc_planar_q8 edge enc", e))?;
                for _ in 0..2 {
                    let _ = encode_q8_planar_hc_down_silu_inject_tensor_r8_sk8_typed(
                        &enc,
                        lowrank_edge,
                        streams_edge,
                        inv_scale,
                        &x_act,
                        &down_pl,
                        &partials_buf,
                        &counters_buf,
                        &down_half_buf,
                        (streams_edge > 0).then_some(&inj_buf),
                    )
                    .map_err(|e| gpu_err("q8_planar_hc_down_silu_inject_tensor_r8_sk8 edge", e))?;
                }
                enc.finish()
                    .map_err(|e| gpu_err("hc_planar_q8 edge finish", e))?;

                let ctrs = counters_buf
                    .read_u32()
                    .map_err(|e| gpu_err("hc_planar_q8 edge read counters", e))?;
                if ctrs.iter().any(|&v| v != 0) {
                    return Err(format!(
                        "q8_planar_hc_down_silu_inject_tensor_r8_sk8 edge(K={in_k_edge},M={rows}) left non-zero counters: {ctrs:?}"
                    ));
                }

                let mut ref_down_f16 = vec![0.0f32; rows * lowrank_edge];
                let mut ref_inj = vec![0.0f32; rows * streams_edge];
                for r in 0..rows {
                    for c in 0..down_out_cols {
                        let mut acc = 0.0f64;
                        for kk in 0..in_k_edge {
                            acc += f64::from(x_q[r * in_k_edge + kk])
                                * f64::from(down_deq[c * in_k_edge + kk]);
                        }
                        let raw = acc * f64::from(inv_scale);
                        if c < lowrank_edge {
                            let silu = raw / (1.0 + (-raw).exp());
                            ref_down_f16[r * lowrank_edge + c] =
                                f16_to_f32(f32_to_f16_rne(silu as f32));
                        } else {
                            let inj = 2.0 / (1.0 + (-raw).exp());
                            ref_inj[r * streams_edge + (c - lowrank_edge)] = inj as f32;
                        }
                    }
                }

                let got_down_bytes = down_half_buf.read_bytes();
                let mut got_down: Vec<f32> = got_down_bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .take(rows * lowrank_edge)
                    .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                    .collect();
                let (ad, rd) = check_parity(
                    &format!(
                        "q8_planar_hc_down_r8_sk8.edge_down(K={in_k_edge},L={lowrank_edge},S={streams_edge},M={rows})"
                    ),
                    &ref_down_f16,
                    &mut got_down,
                    2.5e-2,
                    2.5e-2,
                    false,
                )?;
                worst_abs = worst_abs.max(ad);
                worst_rel = worst_rel.max(rd);
                cases += 1;

                if streams_edge > 0 {
                    let mut got_inj = inj_buf
                        .read_f32()
                        .map_err(|e| gpu_err("hc_planar_q8 edge read inj", e))?;
                    got_inj.truncate(rows * streams_edge);
                    let (ai, ri) = check_parity(
                        &format!(
                            "q8_planar_hc_down_r8_sk8.edge_inject(K={in_k_edge},L={lowrank_edge},M={rows})"
                        ),
                        &ref_inj,
                        &mut got_inj,
                        2.5e-2,
                        2.5e-2,
                        false,
                    )?;
                    worst_abs = worst_abs.max(ai);
                    worst_rel = worst_rel.max(ri);
                    cases += 1;
                }
            }
        }
    }

    // 10. `PlanarBf16` `M = 1` GEMV kernels (`bf16_planar_gemv_r1_f32` &
    //     `bf16_planar_sibling_gemv_r1_f32`): FP64 parity across canonical `N=2048, K=4096`,
    //     `N=2048, K=512`, `K=64` single-group edge, unaligned `N=48`, 2-leg & 4-leg siblings
    //     (including `N_leg = 32` single sub-tile GDN `qkv|z|b|a` and QSA `q|k|v|ik`),
    //     `LinearWeight::Bf16Planar` `rows=1` F32 dispatch, plus negative controls.
    {
        let make_planar_bf16 = |n_out: usize,
                                k_in: usize,
                                seed: u64|
         -> Result<(PlanarBf16Weight, Vec<f64>), String> {
            let w_u16: Vec<u16> = prng_f32(n_out * k_in, seed, 0.25)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect();
            let w_f64: Vec<f64> = w_u16.iter().map(|&b| f64::from(bf16_to_f32(b))).collect();
            let w_buf = device
                .buffer_from_bytes(&u16_bytes(&w_u16))
                .map_err(|e| gpu_err("bf16_planar_r1 w_buf", e))?;
            let pl = repack_bf16_to_planar(device, n_out, k_in, &w_buf)
                .map_err(|e| gpu_err("bf16_planar_r1 repack", e))?;
            Ok((pl, w_f64))
        };

        // 10a. Single-matrix `bf16_planar_gemv_r1_f32` + `encode_linear_typed(F32, rows=1)`.
        for &(n_case, k_case, seed) in &[
            (2048usize, 4096usize, 9801u64),
            (2048, 512, 9802),
            (64, 64, 9803),
            (48, 128, 9804),
        ] {
            let (pl_w, w_f64) = make_planar_bf16(n_case, k_case, seed)?;
            let x_f32 = prng_f32(k_case, seed + 100, 0.4);
            let x_f64: Vec<f64> = x_f32.iter().map(|&v| f64::from(v)).collect();
            let ref_y = cpu_matmul_f64(&x_f64, &w_f64, 1, n_case, k_case);

            let x_buf = device
                .buffer_from_bytes(&f32_bytes(&x_f32))
                .map_err(|e| gpu_err("bf16_planar_r1 x_buf", e))?;
            let out_direct = device
                .buffer(n_case * 4)
                .map_err(|e| gpu_err("bf16_planar_r1 out_direct", e))?;
            let out_dispatch = device
                .buffer(n_case * 4)
                .map_err(|e| gpu_err("bf16_planar_r1 out_dispatch", e))?;

            let enc = device
                .encode()
                .map_err(|e| gpu_err("bf16_planar_r1 enc", e))?;
            let k_name = encode_bf16_planar_gemv_r1_f32(&enc, &x_buf, &pl_w, &out_direct)
                .map_err(|e| gpu_err("encode_bf16_planar_gemv_r1_f32", e))?;
            if k_name != BF16_PLANAR_GEMV_R1_F32_KERNEL {
                return Err(format!(
                    "encode_bf16_planar_gemv_r1_f32 returned {k_name}, expected {BF16_PLANAR_GEMV_R1_F32_KERNEL}"
                ));
            }
            let backend = encode_linear_typed(
                &enc,
                LinearParams::f32_out(1, n_case, k_case),
                LinearInput::F32(
                    F32Act::new(x_buf.clone(), 1, k_case)
                        .map_err(|e| gpu_err("bf16_planar_r1 F32Act", e))?,
                ),
                LinearWeight::Bf16Planar(&pl_w),
                &out_dispatch,
                LinearScratch::new(),
            )
            .map_err(|e| gpu_err("linear_dispatch bf16_planar_r1", e))?;
            if backend != metal::nn::LinearBackend::Bf16Row {
                return Err(format!(
                    "LinearWeight::Bf16Planar F32 rows=1 returned {backend:?}, expected Bf16Row"
                ));
            }
            enc.finish()
                .map_err(|e| gpu_err("bf16_planar_r1 finish", e))?;

            let mut got_direct = out_direct
                .read_f32()
                .map_err(|e| gpu_err("bf16_planar_r1 read direct", e))?;
            got_direct.truncate(n_case);
            let (a0, r0) = check_parity(
                &format!("bf16_planar_gemv_r1_f32(N={n_case},K={k_case})"),
                &ref_y,
                &mut got_direct,
                1.0e-3,
                1.0e-3,
                inject_perturbation && n_case == 2048 && k_case == 4096,
            )?;
            worst_abs = worst_abs.max(a0);
            worst_rel = worst_rel.max(r0);
            cases += 1;

            let mut got_dispatch = out_dispatch
                .read_f32()
                .map_err(|e| gpu_err("bf16_planar_r1 read dispatch", e))?;
            got_dispatch.truncate(n_case);
            let (a1, r1) = check_parity(
                &format!("linear_dispatch_bf16_planar_r1(N={n_case},K={k_case})"),
                &ref_y,
                &mut got_dispatch,
                1.0e-3,
                1.0e-3,
                false,
            )?;
            worst_abs = worst_abs.max(a1);
            worst_rel = worst_rel.max(r1);
            cases += 1;
        }

        // 10b. Fused 2-leg (`PLE key|value` / shared `gate|up`) and 4-leg (`GDN qkv|z|b|a`
        //      with `N_leg = 32` single sub-tile and `QSA q|k|v|ik`) sibling `r1` GEMV.
        for &(label, k_sib, leg_ns, seed_base) in &[
            ("ple_2leg", 512usize, &[256usize, 128][..], 9820u64),
            ("gdn_4leg_n32", 2048, &[512, 256, 32, 32], 9830),
            ("qsa_4leg", 2048, &[512, 128, 128, 64], 9840),
            ("unaligned_3leg_k64", 64, &[48, 32, 96], 9850),
        ] {
            let x_f32 = prng_f32(k_sib, seed_base + 50, 0.35);
            let x_f64: Vec<f64> = x_f32.iter().map(|&v| f64::from(v)).collect();
            let x_buf = device
                .buffer_from_bytes(&f32_bytes(&x_f32))
                .map_err(|e| gpu_err("bf16_planar_sib_r1 x_buf", e))?;

            let mut weights = Vec::with_capacity(leg_ns.len());
            let mut refs = Vec::with_capacity(leg_ns.len());
            let mut outs = Vec::with_capacity(leg_ns.len());
            for (li, &n_leg) in leg_ns.iter().enumerate() {
                let (pl, w_f64) = make_planar_bf16(n_leg, k_sib, seed_base + li as u64)?;
                refs.push(cpu_matmul_f64(&x_f64, &w_f64, 1, n_leg, k_sib));
                weights.push(pl);
                outs.push(
                    device
                        .buffer(n_leg * 4)
                        .map_err(|e| gpu_err("bf16_planar_sib_r1 out", e))?,
                );
            }
            let legs: Vec<PlanarSiblingLeg<'_>> = weights
                .iter()
                .zip(outs.iter())
                .map(|(w, o)| PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(w), o))
                .collect();

            let enc = device
                .encode()
                .map_err(|e| gpu_err("bf16_planar_sib_r1 enc", e))?;
            let k_name = encode_bf16_planar_sibling_gemv_r1_f32(&enc, k_sib, &x_buf, &legs)
                .map_err(|e| gpu_err("encode_bf16_planar_sibling_gemv_r1_f32", e))?;
            if k_name != BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL {
                return Err(format!(
                    "encode_bf16_planar_sibling_gemv_r1_f32 returned {k_name}, expected {BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL}"
                ));
            }
            enc.finish()
                .map_err(|e| gpu_err("bf16_planar_sib_r1 finish", e))?;

            for (li, (&n_leg, (ref_y, out_buf))) in
                leg_ns.iter().zip(refs.iter().zip(outs.iter())).enumerate()
            {
                let mut got = out_buf
                    .read_f32()
                    .map_err(|e| gpu_err("bf16_planar_sib_r1 read", e))?;
                got.truncate(n_leg);
                let (a, r) = check_parity(
                    &format!(
                        "bf16_planar_sibling_gemv_r1_f32.{label}(leg={li},N={n_leg},K={k_sib})"
                    ),
                    ref_y,
                    &mut got,
                    1.0e-3,
                    1.0e-3,
                    false,
                )?;
                worst_abs = worst_abs.max(a);
                worst_rel = worst_rel.max(r);
                cases += 1;
            }
        }

        // 10c. Negative controls: misaligned activation rejection, non-PlanarBf16 leg rejection,
        //      and 1-ULP weight perturbation rejection on both single and sibling `r1` kernels.
        let k_neg = 256usize;
        let n_neg = 64usize;
        let ones_x = vec![1.0f32; k_neg];
        let x_ones_buf = device
            .buffer_from_bytes(&f32_bytes(&ones_x))
            .map_err(|e| gpu_err("bf16_planar_r1 neg x", e))?;
        let x_parent = device
            .buffer((k_neg + 4) * 4)
            .map_err(|e| gpu_err("bf16_planar_r1 neg x_parent", e))?;
        let x_misaligned = device
            .buffer_view(&x_parent, 4, k_neg * 4)
            .map_err(|e| gpu_err("bf16_planar_r1 neg x_view", e))?;
        let mut w_ones = vec![f32_to_bf16_rne(1.0); n_neg * k_neg];
        let w_clean_buf = device
            .buffer_from_bytes(&u16_bytes(&w_ones))
            .map_err(|e| gpu_err("bf16_planar_r1 neg w_clean", e))?;
        let pl_clean = repack_bf16_to_planar(device, n_neg, k_neg, &w_clean_buf)
            .map_err(|e| gpu_err("bf16_planar_r1 neg repack clean", e))?;
        w_ones[33 * k_neg + 17] = w_ones[33 * k_neg + 17].wrapping_add(1);
        let w_pert_buf = device
            .buffer_from_bytes(&u16_bytes(&w_ones))
            .map_err(|e| gpu_err("bf16_planar_r1 neg w_pert", e))?;
        let pl_pert = repack_bf16_to_planar(device, n_neg, k_neg, &w_pert_buf)
            .map_err(|e| gpu_err("bf16_planar_r1 neg repack pert", e))?;
        let out_neg0 = device
            .buffer(n_neg * 4)
            .map_err(|e| gpu_err("bf16_planar_r1 neg out0", e))?;
        let out_neg1 = device
            .buffer(n_neg * 4)
            .map_err(|e| gpu_err("bf16_planar_r1 neg out1", e))?;

        let enc_bad = device
            .encode()
            .map_err(|e| gpu_err("bf16_planar_r1 neg enc_bad", e))?;
        if encode_bf16_planar_gemv_r1_f32(&enc_bad, &x_misaligned, &pl_clean, &out_neg0).is_ok() {
            return Err("encode_bf16_planar_gemv_r1_f32 accepted 4B-misaligned x".into());
        }
        if encode_bf16_planar_sibling_gemv_r1_f32(
            &enc_bad,
            k_neg,
            &x_misaligned,
            &[PlanarSiblingLeg::contiguous(
                PlanarSiblingWeight::PlanarBf16(&pl_clean),
                &out_neg0,
            )],
        )
        .is_ok()
        {
            return Err("encode_bf16_planar_sibling_gemv_r1_f32 accepted 4B-misaligned x".into());
        }
        if encode_bf16_planar_sibling_gemv_r1_f32(
            &enc_bad,
            k_neg,
            &x_ones_buf,
            &[PlanarSiblingLeg::contiguous(
                PlanarSiblingWeight::DenseBf16 {
                    weight: &w_clean_buf,
                    out_features: n_neg,
                    in_features: k_neg,
                },
                &out_neg0,
            )],
        )
        .is_ok()
        {
            return Err(
                "encode_bf16_planar_sibling_gemv_r1_f32 accepted non-PlanarBf16 leg".into(),
            );
        }
        drop(enc_bad);

        let out_neg_single = device
            .buffer(n_neg * 4)
            .map_err(|e| gpu_err("bf16_planar_r1 neg out_single", e))?;
        let enc_pert = device
            .encode()
            .map_err(|e| gpu_err("bf16_planar_r1 neg enc_pert", e))?;
        let _ = encode_bf16_planar_gemv_r1_f32(&enc_pert, &x_ones_buf, &pl_pert, &out_neg_single)
            .map_err(|e| gpu_err("bf16_planar_r1 neg single", e))?;
        let _ = encode_bf16_planar_sibling_gemv_r1_f32(
            &enc_pert,
            k_neg,
            &x_ones_buf,
            &[
                PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(&pl_clean), &out_neg0),
                PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(&pl_pert), &out_neg1),
            ],
        )
        .map_err(|e| gpu_err("bf16_planar_r1 neg sibling", e))?;
        enc_pert
            .finish()
            .map_err(|e| gpu_err("bf16_planar_r1 neg finish", e))?;

        let want_clean = vec![k_neg as f32; n_neg];
        let mut got_single_pert = out_neg_single
            .read_f32()
            .map_err(|e| gpu_err("bf16_planar_r1 neg read single", e))?;
        got_single_pert.truncate(n_neg);
        if check_parity(
            "bf16_planar_gemv_r1_1ulp_neg_ctrl",
            &want_clean,
            &mut got_single_pert,
            1.0e-5,
            1.0e-5,
            false,
        )
        .is_ok()
        {
            return Err(
                "bf16_planar_gemv_r1_f32 negative control failed: 1-ulp perturbation was not rejected"
                    .into(),
            );
        }
        let mut got_sib_pert = out_neg1
            .read_f32()
            .map_err(|e| gpu_err("bf16_planar_r1 neg read", e))?;
        got_sib_pert.truncate(n_neg);
        if check_parity(
            "bf16_planar_sibling_gemv_r1_1ulp_neg_ctrl",
            &want_clean,
            &mut got_sib_pert,
            1.0e-5,
            1.0e-5,
            false,
        )
        .is_ok()
        {
            return Err(
                "bf16_planar_sibling_gemv_r1_f32 negative control failed: 1-ulp perturbation was not rejected"
                    .into(),
            );
        }
        cases += 5;
    }

    Ok((cases, worst_abs, worst_rel))
}
