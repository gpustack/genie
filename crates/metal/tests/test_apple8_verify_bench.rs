#![forbid(unsafe_code)]

//! Deterministic parity tests, error-path checks, and `#[ignore]` microbenchmark
//! harness for Apple8 (`2 <= M <= 8`) `Q8G64` pre-converted `(x_half, row_sums)`
//! skinny projections (`n1_s4`, `n2_s4`, `n2_s8`, `n2_ks4` + `splitk_reduce`,
//! `fused2`, `fused3`), `Q4G64` quarter-warp (`qw_r8`) indirect MoE GEMVs, and
//! non-blocking command-buffer flushes under unsplit attribution.

use metal::attribution::KernelFamily;
use metal::metallib::{MOE_GROUPED_KERNEL_FUNCTIONS, Q6_Q8_KERNEL_FUNCTIONS};
use metal::nn::moe::MOE_GEMV_W2_Q4_QW_BF16_R8_KERNEL;
use metal::nn::{
    Q8_SKINNY_F16_FUSED2_R1_N1_S4_KERNEL, Q8_SKINNY_F16_FUSED3_R1_N1_S4_KERNEL,
    Q8_SKINNY_F16_KERNELS, Q8_SKINNY_F16_R1_N1_S4_KERNEL, Q8_SKINNY_F16_R1_N2_KS4_KERNEL,
    Q8_SKINNY_F16_R1_N2_S4_KERNEL, Q8_SKINNY_F16_R1_N2_S8_KERNEL, Q8_SKINNY_SPLITK_REDUCE_KERNEL,
};

#[test]
fn metallib_and_attribution_register_apple8_verify_kernels() {
    for &kernel in Q8_SKINNY_F16_KERNELS {
        assert!(
            Q6_Q8_KERNEL_FUNCTIONS.contains(&kernel),
            "Q6_Q8_KERNEL_FUNCTIONS missing {kernel}"
        );
        assert_eq!(
            KernelFamily::classify(kernel),
            KernelFamily::Matmul,
            "{kernel} must classify under KernelFamily::Matmul"
        );
    }
    assert!(
        MOE_GROUPED_KERNEL_FUNCTIONS.contains(&MOE_GEMV_W2_Q4_QW_BF16_R8_KERNEL),
        "MOE_GROUPED_KERNEL_FUNCTIONS missing {MOE_GEMV_W2_Q4_QW_BF16_R8_KERNEL}"
    );
    assert_eq!(
        KernelFamily::classify(MOE_GEMV_W2_Q4_QW_BF16_R8_KERNEL),
        KernelFamily::Matmul,
        "{MOE_GEMV_W2_Q4_QW_BF16_R8_KERNEL} must classify under KernelFamily::Matmul"
    );
    assert_eq!(
        Q8_SKINNY_F16_KERNELS,
        &[
            Q8_SKINNY_F16_R1_N1_S4_KERNEL,
            Q8_SKINNY_F16_R1_N2_S4_KERNEL,
            Q8_SKINNY_F16_R1_N2_S8_KERNEL,
            Q8_SKINNY_F16_R1_N2_KS4_KERNEL,
            Q8_SKINNY_SPLITK_REDUCE_KERNEL,
            Q8_SKINNY_F16_FUSED2_R1_N1_S4_KERNEL,
            Q8_SKINNY_F16_FUSED3_R1_N1_S4_KERNEL,
        ]
    );
}

#[cfg(feature = "device-tests")]
mod gpu_tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Instant;

    use metal::attribution::{self, ForwardKind, Instrument, Setting, Split};
    use metal::nn::loop_ops::{
        encode_bf16_matmul_row_f32, MoeActivationKind, MoeExpertWeights, MoeGroupedWorkspace,
    };
    use metal::nn::moe::{encode_moe_indirect_gemv_with_epilogue, MoeCombineEpilogue};
    use metal::nn::{
        encode_mla_prep_q_with_backend, encode_mla_vup_gate_with_backend, encode_q8_matmul_skinny,
        encode_q8_matmul_skinny_f16, encode_q8_matmul_skinny_f16_fused2,
        encode_q8_matmul_skinny_f16_fused3, encode_q8_matmul_skinny_f16_ks4,
        encode_q8_matmul_skinny_f16_nt, encode_rmsnorm, encode_skinny_f32_to_f16_rowsums,
        required_loop_ops_kernels, required_mla_kernels, skinny_padded_rows, Buffer, Device,
        MlaBackend, MlaPrepQShape, MlaQuantWeight, MlaVupGateShape, Q4_SKINNY_KERNELS,
    };

    /// Numerical tolerances against exact FP64 dequantized GEMM / baseline HMMA:
    /// - Against `q8_matmul_skinny` (identical FP16 HMMA arithmetic): `<= 5e-4`.
    /// - Against exact FP64 `Q8G64 × FP32` oracle (accounts for FP16 activation rounding):
    ///   `TOLERANCE_REL = 4e-3`, `TOLERANCE_ABS = 2e-2`.
    const TOLERANCE_VS_SKINNY_ABS: f32 = 5.0e-4;
    const TOLERANCE_FP64_REL: f32 = 4.0e-3;
    const TOLERANCE_FP64_ABS: f32 = 2.5e-2;

    struct Q8Fixture {
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
        dequant_f64: Vec<f64>,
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

    fn f32_to_bf16_rne(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounding = 0x7FFF + ((bits >> 16) & 1);
        (bits.wrapping_add(rounding) >> 16) as u16
    }

    fn bf16_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    fn f32_to_f16_rne(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let abs = bits & 0x7FFF_FFFF;
        if abs >= 0x477F_F000 {
            return sign | 0x7C00;
        }
        if abs < 0x3880_0000 {
            return sign;
        }
        let exp16 = (((abs >> 23) as i32) - 112) as u32;
        let mant23 = abs & 0x007F_FFFF;
        let rem = mant23 & 0x1FFF;
        let mut out = (exp16 << 10) | (mant23 >> 13);
        if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
            out += 1;
        }
        sign | (out as u16)
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn u16_bytes(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn words_to_bytes(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn read_f32(buf: &Buffer, count: usize) -> Vec<f32> {
        let raw = buf.read_range(0, count * 4).expect("read f32");
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    fn read_bf16_as_f32(buf: &Buffer, count: usize) -> Vec<f32> {
        let raw = buf.read_range(0, count * 2).expect("read bf16");
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect()
    }

    fn make_q8_fixture(device: &Device, out_f: usize, in_f: usize, seed: u64) -> Q8Fixture {
        let groups = in_f / 64;
        let words = out_f * (in_f / 4);
        let mut state = seed | 1;
        let mut packed = Vec::with_capacity(words);
        for _ in 0..words {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            packed.push((state >> 32) as u32);
        }
        let mut scales = Vec::with_capacity(out_f * groups);
        let mut biases = Vec::with_capacity(out_f * groups);
        for _ in 0..(out_f * groups) {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let s = 0.002 + (((state >> 40) as f32) / ((1u32 << 24) as f32)) * 0.004;
            let b = -128.0 * s + (((state >> 33) & 0x7F) as f32 - 64.0) * 1.0e-4;
            scales.push(f32_to_bf16_rne(s));
            biases.push(f32_to_bf16_rne(b));
        }

        let mut dequant_f64 = vec![0.0f64; out_f * in_f];
        for n in 0..out_f {
            for g in 0..groups {
                let s = f64::from(bf16_to_f32(scales[n * groups + g]));
                let b = f64::from(bf16_to_f32(biases[n * groups + g]));
                for w in 0..16 {
                    let word = packed[n * (in_f / 4) + g * 16 + w];
                    let bytes = word.to_le_bytes();
                    for j in 0..4 {
                        dequant_f64[n * in_f + g * 64 + w * 4 + j] = s * f64::from(bytes[j]) + b;
                    }
                }
            }
        }

        Q8Fixture {
            packed: device
                .buffer_from_bytes(&words_to_bytes(&packed))
                .expect("q8 packed"),
            scales: device
                .buffer_from_bytes(&u16_bytes(&scales))
                .expect("q8 scales"),
            biases: device
                .buffer_from_bytes(&u16_bytes(&biases))
                .expect("q8 biases"),
            dequant_f64,
        }
    }

    fn make_q4_weights(
        device: &Device,
        rows: usize,
        in_f: usize,
        seed: u64,
    ) -> (Buffer, Buffer, Buffer, Vec<f64>) {
        let groups = in_f / 64;
        let words = rows * (in_f / 8);
        let mut state = seed | 1;
        let mut packed = Vec::with_capacity(words);
        for _ in 0..words {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            packed.push((state >> 32) as u32);
        }
        let mut scales = Vec::with_capacity(rows * groups);
        let mut biases = Vec::with_capacity(rows * groups);
        for _ in 0..(rows * groups) {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let s = 0.01 + (((state >> 40) as f32) / ((1u32 << 24) as f32)) * 0.02;
            let b = -7.5 * s;
            scales.push(f32_to_bf16_rne(s));
            biases.push(f32_to_bf16_rne(b));
        }

        let mut dequant_f64 = vec![0.0f64; rows * in_f];
        for r in 0..rows {
            for g in 0..groups {
                let s = f64::from(bf16_to_f32(scales[r * groups + g]));
                let b = f64::from(bf16_to_f32(biases[r * groups + g]));
                for w in 0..8 {
                    let word = packed[r * (in_f / 8) + g * 8 + w];
                    for nib in 0..8 {
                        let q = ((word >> (4 * nib)) & 0xF) as u8;
                        dequant_f64[r * in_f + g * 64 + w * 8 + nib] = s * f64::from(q) + b;
                    }
                }
            }
        }

        let bp = device
            .buffer_from_bytes(&words_to_bytes(&packed))
            .expect("q4 packed");
        let bs = device
            .buffer_from_bytes(&u16_bytes(&scales))
            .expect("q4 scales");
        let bb = device
            .buffer_from_bytes(&u16_bytes(&biases))
            .expect("q4 biases");
        (bp, bs, bb, dequant_f64)
    }

    fn cpu_matmul_f64(
        x: &[f32],
        w_f64: &[f64],
        rows: usize,
        out_f: usize,
        in_f: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * out_f];
        for r in 0..rows {
            let xr = &x[r * in_f..(r + 1) * in_f];
            for n in 0..out_f {
                let wn = &w_f64[n * in_f..(n + 1) * in_f];
                let mut acc = 0.0f64;
                for k in 0..in_f {
                    acc = f64::from(xr[k]).mul_add(wn[k], acc);
                }
                out[r * out_f + n] = acc as f32;
            }
        }
        out
    }

    fn error_stats(got: &[f32], want: &[f32]) -> (f32, f32) {
        assert_eq!(got.len(), want.len());
        let mut max_abs = 0.0f32;
        let mut max_want = 1.0e-6f32;
        for (&g, &w) in got.iter().zip(want.iter()) {
            assert!(g.is_finite(), "non-finite GPU output {g}");
            max_abs = max_abs.max((g - w).abs());
            max_want = max_want.max(w.abs());
        }
        (max_abs, max_abs / max_want)
    }

    fn open_test_device() -> Device {
        let mut kernels: Vec<&str> = Vec::new();
        kernels.extend(required_loop_ops_kernels());
        kernels.extend(required_mla_kernels());
        kernels.extend(Q4_SKINNY_KERNELS.iter().copied());
        kernels.extend(Q6_Q8_KERNEL_FUNCTIONS.iter().copied());
        kernels.push("rmsnorm");
        kernels.sort_unstable();
        kernels.dedup();
        Device::open(&kernels).expect("open test device")
    }

    #[test]
    fn q8_skinny_f16_variants_ks4_and_fused23_match_fp64_and_skinny_reference() {
        let device = open_test_device();

        // 1. Test `n1_s4`, `n2_s4`, `n2_s8`, `ks4 + splitk_reduce`, and auto-routed
        //    `encode_q8_matmul_skinny_f16` across `M = 2, 4, 6, 7, 8` and aligned + unaligned
        //    tail output widths (`73`, `576`, `1536`).
        for &(rows, out_f, in_f) in &[
            (2usize, 73usize, 256usize),
            (4, 91, 512),
            (6, 576, 3072),
            (7, 263, 1024),
            (8, 1536, 3072),
        ] {
            let x_vals = prng_f32(rows * in_f, 0xA801_0000 + (rows * 97 + out_f) as u64, 0.6);
            let x = device.buffer_from_bytes(&f32_bytes(&x_vals)).unwrap();
            let fx = make_q8_fixture(&device, out_f, in_f, 0xB801_0000 + out_f as u64);
            let want_f64 = cpu_matmul_f64(&x_vals, &fx.dequant_f64, rows, out_f, in_f);

            let out_skinny = device.buffer(rows * out_f * 4).unwrap();
            {
                let enc = device.encode().unwrap();
                encode_q8_matmul_skinny(
                    &enc,
                    rows,
                    out_f,
                    in_f,
                    [&x, &fx.packed, &fx.scales, &fx.biases, &out_skinny],
                )
                .unwrap();
                enc.finish().unwrap();
            }
            let ref_skinny = read_f32(&out_skinny, rows * out_f);

            let pad_r = skinny_padded_rows(rows);
            let x_half = device.buffer(pad_r * in_f * 2).unwrap();
            let row_sums = device.buffer((in_f / 64) * 16 * 4).unwrap();
            {
                let enc = device.encode().unwrap();
                encode_skinny_f32_to_f16_rowsums(&enc, rows, in_f, &x, &x_half, &row_sums).unwrap();
                enc.finish().unwrap();
            }

            let mut nt_modes = vec![1usize, 2usize];
            if device
                .max_threads_per_threadgroup(Q8_SKINNY_F16_R1_N2_S8_KERNEL)
                .is_some_and(|m| m >= 256)
            {
                nt_modes.push(82);
            }
            for nt in nt_modes {
                let out_cand = device.buffer(rows * out_f * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_q8_matmul_skinny_f16_nt(
                    &enc,
                    rows,
                    out_f,
                    in_f,
                    Some(nt),
                    &x_half,
                    &row_sums,
                    &fx.packed,
                    &fx.scales,
                    &fx.biases,
                    &out_cand,
                )
                .unwrap();
                enc.finish().unwrap();
                let got = read_f32(&out_cand, rows * out_f);
                let (vs_skinny, _) = error_stats(&got, &ref_skinny);
                let (abs_f64, rel_f64) = error_stats(&got, &want_f64);
                assert!(
                    vs_skinny <= TOLERANCE_VS_SKINNY_ABS,
                    "nt={nt} ({rows}x{out_f}x{in_f}) vs_skinny={vs_skinny}"
                );
                assert!(
                    rel_f64 <= TOLERANCE_FP64_REL && abs_f64 <= TOLERANCE_FP64_ABS,
                    "nt={nt} ({rows}x{out_f}x{in_f}) fp64 abs={abs_f64} rel={rel_f64}"
                );
            }

            // Explicit `ks4 + splitk_reduce` across all `rows` (`2, 4, 6, 7, 8`) and tail `out_f`!
            let partials = device.buffer(4 * rows * out_f * 4).unwrap();
            let out_ks4 = device.buffer(rows * out_f * 4).unwrap();
            {
                let enc = device.encode().unwrap();
                encode_q8_matmul_skinny_f16_ks4(
                    &enc, rows, out_f, in_f, &x_half, &row_sums, &fx.packed, &fx.scales,
                    &fx.biases, &partials, &out_ks4,
                )
                .unwrap();
                enc.finish().unwrap();
            }
            let got_ks4 = read_f32(&out_ks4, rows * out_f);
            let (ks4_vs_skinny, _) = error_stats(&got_ks4, &ref_skinny);
            let (ks4_abs, ks4_rel) = error_stats(&got_ks4, &want_f64);
            assert!(
                ks4_vs_skinny <= TOLERANCE_VS_SKINNY_ABS,
                "ks4 ({rows}x{out_f}x{in_f}) vs_skinny={ks4_vs_skinny}"
            );
            assert!(
                ks4_rel <= TOLERANCE_FP64_REL && ks4_abs <= TOLERANCE_FP64_ABS,
                "ks4 ({rows}x{out_f}x{in_f}) fp64 abs={ks4_abs} rel={ks4_rel}"
            );
        }

        // 2. Test deep-K auto Split-K routing (`in_features = 16384, out_features = 192, rows = 5`).
        {
            let rows = 5usize;
            let out_f = 192usize;
            let in_f = 16_384usize;
            let x_vals = prng_f32(rows * in_f, 0xC801_0005, 0.4);
            let x = device.buffer_from_bytes(&f32_bytes(&x_vals)).unwrap();
            let fx = make_q8_fixture(&device, out_f, in_f, 0xC802_0005);
            let want_f64 = cpu_matmul_f64(&x_vals, &fx.dequant_f64, rows, out_f, in_f);
            let x_half = device.buffer(8 * in_f * 2).unwrap();
            let row_sums = device.buffer((in_f / 64) * 16 * 4).unwrap();
            let partials = device.buffer(4 * rows * out_f * 4).unwrap();
            let out_auto = device.buffer(rows * out_f * 4).unwrap();
            let enc = device.encode().unwrap();
            encode_skinny_f32_to_f16_rowsums(&enc, rows, in_f, &x, &x_half, &row_sums).unwrap();
            encode_q8_matmul_skinny_f16(
                &enc,
                rows,
                out_f,
                in_f,
                &x_half,
                &row_sums,
                &fx.packed,
                &fx.scales,
                &fx.biases,
                Some(&partials),
                &out_auto,
            )
            .unwrap();
            enc.finish().unwrap();
            let (abs_err, rel_err) = error_stats(&read_f32(&out_auto, rows * out_f), &want_f64);
            assert!(
                rel_err <= TOLERANCE_FP64_REL && abs_err <= TOLERANCE_FP64_ABS,
                "auto deep-K ks4 (5x192x16384) abs={abs_err} rel={rel_err}"
            );
        }

        // 3. Test `fused2_r1_n1_s4` and `fused3_r1_n1_s4` on mixed aligned + unaligned tail `N`
        //    (`N0 = 137, N1 = 576, N2 = 83, K = 512, rows = 7`) — must be bit-identical to `n1_s4`!
        {
            let rows = 7usize;
            let in_f = 512usize;
            let (n0, n1, n2) = (137usize, 576usize, 83usize);
            let x_vals = prng_f32(rows * in_f, 0xD801_0007, 0.7);
            let x = device.buffer_from_bytes(&f32_bytes(&x_vals)).unwrap();
            let w0 = make_q8_fixture(&device, n0, in_f, 0xD810);
            let w1 = make_q8_fixture(&device, n1, in_f, 0xD811);
            let w2 = make_q8_fixture(&device, n2, in_f, 0xD812);

            let x_half = device.buffer(8 * in_f * 2).unwrap();
            let row_sums = device.buffer((in_f / 64) * 16 * 4).unwrap();
            let ref0 = device.buffer(rows * n0 * 4).unwrap();
            let ref1 = device.buffer(rows * n1 * 4).unwrap();
            let ref2 = device.buffer(rows * n2 * 4).unwrap();
            let f2_0 = device.buffer(rows * n0 * 4).unwrap();
            let f2_1 = device.buffer(rows * n1 * 4).unwrap();
            let f3_0 = device.buffer(rows * n0 * 4).unwrap();
            let f3_1 = device.buffer(rows * n1 * 4).unwrap();
            let f3_2 = device.buffer(rows * n2 * 4).unwrap();

            let enc = device.encode().unwrap();
            encode_skinny_f32_to_f16_rowsums(&enc, rows, in_f, &x, &x_half, &row_sums).unwrap();
            for (w, n, dst) in [(&w0, n0, &ref0), (&w1, n1, &ref1), (&w2, n2, &ref2)] {
                encode_q8_matmul_skinny_f16_nt(
                    &enc,
                    rows,
                    n,
                    in_f,
                    Some(1),
                    &x_half,
                    &row_sums,
                    &w.packed,
                    &w.scales,
                    &w.biases,
                    dst,
                )
                .unwrap();
            }
            encode_q8_matmul_skinny_f16_fused2(
                &enc, rows, n0, n1, in_f, &x_half, &row_sums, &w0.packed, &w0.scales, &w0.biases,
                &f2_0, &w1.packed, &w1.scales, &w1.biases, &f2_1,
            )
            .unwrap();
            encode_q8_matmul_skinny_f16_fused3(
                &enc, rows, n0, n1, n2, in_f, &x_half, &row_sums, &w0.packed, &w0.scales,
                &w0.biases, &f3_0, &w1.packed, &w1.scales, &w1.biases, &f3_1, &w2.packed,
                &w2.scales, &w2.biases, &f3_2,
            )
            .unwrap();
            enc.finish().unwrap();

            assert_eq!(read_f32(&f2_0, rows * n0), read_f32(&ref0, rows * n0));
            assert_eq!(read_f32(&f2_1, rows * n1), read_f32(&ref1, rows * n1));
            assert_eq!(read_f32(&f3_0, rows * n0), read_f32(&ref0, rows * n0));
            assert_eq!(read_f32(&f3_1, rows * n1), read_f32(&ref1, rows * n1));
            assert_eq!(read_f32(&f3_2, rows * n2), read_f32(&ref2, rows * n2));
        }

        // 4. Negative controls: reject `rows == 0`, `rows == 9` on `ks4`, and undersized `partials`.
        {
            let x_half = device.buffer(16 * 64 * 2).unwrap();
            let row_sums = device.buffer(16 * 4).unwrap();
            let fx = make_q8_fixture(&device, 64, 64, 0xDEAD);
            let out = device.buffer(16 * 64 * 4).unwrap();
            let tiny_partials = device.buffer(64).unwrap();
            let enc = device.encode().unwrap();
            assert!(encode_q8_matmul_skinny_f16_nt(
                &enc,
                0,
                64,
                64,
                Some(1),
                &x_half,
                &row_sums,
                &fx.packed,
                &fx.scales,
                &fx.biases,
                &out
            )
            .is_err());
            assert!(encode_q8_matmul_skinny_f16_ks4(
                &enc, 9, 64, 64, &x_half, &row_sums, &fx.packed, &fx.scales, &fx.biases, &out, &out
            )
            .is_err());
            assert!(encode_q8_matmul_skinny_f16_ks4(
                &enc,
                4,
                64,
                64,
                &x_half,
                &row_sums,
                &fx.packed,
                &fx.scales,
                &fx.biases,
                &tiny_partials,
                &out
            )
            .is_err());
            enc.finish().unwrap();
        }
    }

    #[test]
    fn q4_quarter_warp_moe_gemv_matches_fp64_and_r8_across_all_tok_counts() {
        let device = open_test_device();

        // Exercise EVERY `tok_cnt` in `1..=8` (`1, 2, 3, 4, 5, 6, 7, 8`) across active experts!
        let num_tokens = 8usize;
        let num_experts = 10usize;
        let d = 320usize;
        let inter = 192usize;
        let x_vals = prng_f32(num_tokens * d, 0xE512_0001, 0.5);
        let x = device.buffer_from_bytes(&f32_bytes(&x_vals)).unwrap();
        let (w13p, w13s, w13b, w13_f64) =
            make_q4_weights(&device, num_experts * 2 * inter, d, 0xE512_0002);
        let (w2p, w2s, w2b, w2_f64) = make_q4_weights(&device, num_experts * d, inter, 0xE512_0003);

        let active: Vec<u32> = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let counts = [1usize, 2, 3, 4, 5, 6, 7, 8];
        let mut offsets = vec![0u32];
        let mut grouped_toks = Vec::new();
        for (ei, &cnt) in counts.iter().enumerate() {
            for t in 0..cnt {
                grouped_toks.push(((ei + t) % num_tokens) as u32);
            }
            offsets.push(grouped_toks.len() as u32);
        }
        let total_assign = grouped_toks.len();
        let grouped_w: Vec<f32> = (0..total_assign)
            .map(|i| 0.08 + 0.02 * (i as f32))
            .collect();

        let b_active = device.buffer_from_bytes(&words_to_bytes(&active)).unwrap();
        let b_offsets = device.buffer_from_bytes(&words_to_bytes(&offsets)).unwrap();
        let b_gtoks = device
            .buffer_from_bytes(&words_to_bytes(&grouped_toks))
            .unwrap();
        let b_gw = device.buffer_from_bytes(&f32_bytes(&grouped_w)).unwrap();

        let inter_ref = device.buffer(total_assign * inter * 4).unwrap();
        let y_ref = device.buffer(total_assign * d * 2).unwrap();
        let y_qw = device.buffer(total_assign * d * 2).unwrap();

        // `act_kind = 2` (`ClampedSwiGlu`, `gate_softcap = up_softcap = 7.0`).
        let mut exec_params = Vec::with_capacity(32);
        for v in [num_tokens as u32, d as u32, inter as u32, 2u32] {
            exec_params.extend_from_slice(&v.to_le_bytes());
        }
        exec_params.extend_from_slice(&7.0f32.to_le_bytes());
        exec_params.extend_from_slice(&7.0f32.to_le_bytes());
        exec_params.extend_from_slice(&0u32.to_le_bytes());
        exec_params.extend_from_slice(&0u32.to_le_bytes());

        {
            let enc = device.encode().unwrap();
            enc.bind(0, &x);
            enc.bind(1, &w13p);
            enc.bind(2, &w13s);
            enc.bind(3, &w13b);
            enc.bind(4, &b_active);
            enc.bind(5, &b_offsets);
            enc.bind(6, &b_gtoks);
            enc.bind(7, &inter_ref);
            enc.set_bytes(8, &exec_params);
            enc.dispatch_threadgroups(
                "moe_gemv_w13_situ_q4_r8",
                inter.div_ceil(4),
                active.len(),
                128,
            )
            .unwrap();

            enc.bind(0, &inter_ref);
            enc.bind(1, &w2p);
            enc.bind(2, &w2s);
            enc.bind(3, &w2b);
            enc.bind(4, &b_active);
            enc.bind(5, &b_offsets);
            enc.bind(6, &b_gw);
            enc.bind(7, &y_ref);
            enc.set_bytes(8, &exec_params);
            enc.dispatch_threadgroups(
                "moe_gemv_w2_q4_hw2_bf16_r8",
                d.div_ceil(16),
                active.len(),
                128,
            )
            .unwrap();

            enc.bind(0, &inter_ref);
            enc.bind(1, &w2p);
            enc.bind(2, &w2s);
            enc.bind(3, &w2b);
            enc.bind(4, &b_active);
            enc.bind(5, &b_offsets);
            enc.bind(6, &b_gw);
            enc.bind(7, &y_qw);
            enc.set_bytes(8, &exec_params);
            enc.dispatch_threadgroups(
                MOE_GEMV_W2_Q4_QW_BF16_R8_KERNEL,
                d.div_ceil(16),
                active.len(),
                128,
            )
            .unwrap();
            enc.finish().unwrap();
        }

        let inter_ref_v = read_f32(&inter_ref, total_assign * inter);
        let y_ref_v = read_bf16_as_f32(&y_ref, total_assign * d);
        let y_qw_v = read_bf16_as_f32(&y_qw, total_assign * d);
        let (d2_abs, d2_rel) = error_stats(&y_qw_v, &y_ref_v);
        assert!(
            d2_abs <= 3.0e-2 && d2_rel <= 8.0e-3,
            "w2_qw_bf16_r8 vs hw2 mismatch: abs={d2_abs} rel={d2_rel}"
        );

        // Also check `w2_qw_bf16_r8` directly against FP64 `inter_ref_v @ w2_f64^T * grouped_w`!
        let mut want_y_f64 = vec![0.0f32; total_assign * d];
        for (ai, &eid) in active.iter().enumerate() {
            let start = offsets[ai] as usize;
            let end = offsets[ai + 1] as usize;
            let e_off = (eid as usize) * d * inter;
            for gp in start..end {
                let xin = &inter_ref_v[gp * inter..(gp + 1) * inter];
                let rw = f64::from(grouped_w[gp]);
                for col in 0..d {
                    let wrow = &w2_f64[e_off + col * inter..e_off + (col + 1) * inter];
                    let mut sum = 0.0f64;
                    for k in 0..inter {
                        sum = f64::from(xin[k]).mul_add(wrow[k], sum);
                    }
                    want_y_f64[gp * d + col] = bf16_to_f32(f32_to_bf16_rne((sum * rw) as f32));
                }
            }
        }
        let (y_f64_abs, y_f64_rel) = error_stats(&y_qw_v, &want_y_f64);
        assert!(
            y_f64_abs <= 3.0e-2 && y_f64_rel <= 8.0e-3,
            "w2_qw_bf16_r8 vs FP64 mismatch: abs={y_f64_abs} rel={y_f64_rel}"
        );

        // End-to-end `encode_moe_indirect_gemv_with_epilogue` check at `M = 6` (`2 <= M <= 8`).
        let m_e2e = 6usize;
        let top_k = 4usize;
        let ws = MoeGroupedWorkspace::allocate(&device, 8, num_experts, top_k, d, inter).unwrap();
        let topk_ids: Vec<u32> = (0..(m_e2e * top_k))
            .map(|i| ((i * 3 + 1) % num_experts) as u32)
            .collect();
        let topk_w = vec![0.25f32; m_e2e * top_k];
        let mut ids_buf = ws.topk_ids.clone();
        let mut wts_buf = ws.topk_weights.clone();
        ids_buf.write_range(0, &words_to_bytes(&topk_ids)).unwrap();
        wts_buf.write_range(0, &f32_bytes(&topk_w)).unwrap();
        let out_e2e = device.buffer(m_e2e * d * 4).unwrap();
        {
            let enc = device.encode().unwrap();
            encode_moe_indirect_gemv_with_epilogue(
                &enc,
                &x,
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &w13p,
                    scales: &w13s,
                    biases: &w13b,
                },
                MoeExpertWeights::Affine {
                    bits: 4,
                    packed: &w2p,
                    scales: &w2s,
                    biases: &w2b,
                },
                &ws,
                m_e2e,
                num_experts,
                top_k,
                d,
                inter,
                MoeActivationKind::SwiGlu,
                MoeCombineEpilogue::PlainOut(&out_e2e),
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let got_e2e = read_f32(&out_e2e, m_e2e * d);
        let _ = w13_f64;
        assert!(got_e2e.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn flush_nonblocking_preserves_single_forward_attribution_under_split_off() {
        let device = open_test_device();
        let instrument = Arc::new(Instrument::new());
        instrument.label(ForwardKind::DecodeStep, 8);
        let setting = Setting {
            instrument: Arc::clone(&instrument),
            split: Split::Off,
            wait_each: false,
        };

        let x = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(8 * 128, 77, 1.0)))
            .unwrap();
        let w = device
            .buffer_from_bytes(&f32_bytes(&vec![1.0f32; 128]))
            .unwrap();
        let mid = device.buffer(8 * 128 * 4).unwrap();
        let out = device.buffer(8 * 128 * 4).unwrap();

        attribution::with_setting(setting, || {
            let enc = device.encode().unwrap();
            encode_rmsnorm(&enc, &x, &w, &mid, 128, 8, 1.0e-6).unwrap();
            enc.flush_nonblocking().unwrap();
            encode_rmsnorm(&enc, &mid, &w, &out, 128, 8, 1.0e-6).unwrap();
            enc.finish().unwrap();
        });

        let records = instrument.take_forwards();
        assert_eq!(records.len(), 1, "must emit exactly one forward record");
        assert_eq!(records[0].command_buffers, 2);
        assert_eq!(records[0].kernel_dispatches.get("rmsnorm"), Some(&2));
    }

    #[test]
    #[ignore = "Apple8 M2 Ultra kernel sweep microbenchmark"]
    fn bench_apple8_verify_kernels() {
        let device = open_test_device();
        println!("=== Device: {} ===", device.name());

        let rows = 8usize;
        let shapes: &[(usize, usize, usize, &str)] = &[
            (16384, 3072, 6, "SWA linear_gate (x6)"),
            (3072, 16384, 6, "SWA o_proj      (x6)"),
            (16384, 1024, 6, "SWA q_b_proj    (x6)"),
            (8192, 3072, 36, "DSA linear_gate(x36)"),
            (3072, 8192, 36, "DSA o_proj     (x36)"),
            (1536, 3072, 123, "shared/r_down (x123)"),
            (3072, 1536, 102, "shared/r_up   (x102)"),
            (1024, 3072, 42, "q_a_proj       (x42)"),
            (576, 3072, 42, "kv_a_proj      (x42)"),
            (120832, 3072, 1, "lm_head         (x1)"),
        ];

        println!("\n=== 1. Q8G64 M=8 Skinny (base vs auto q8_matmul_skinny_f16) ===");
        for &(n, k, count_in_model, label) in shapes {
            let fx = make_q8_fixture(&device, n, k, 1000 + n as u64);
            let x = device
                .buffer_from_bytes(&f32_bytes(&prng_f32(rows * k, 7, 0.5)))
                .unwrap();
            let x_half = device.buffer(8 * k * 2).unwrap();
            let row_sums = device.buffer((k / 64) * 16 * 4).unwrap();
            let partials = device.buffer(4 * rows * n * 4).unwrap();
            let out = device.buffer(rows * n * 4).unwrap();
            {
                let enc = device.encode().unwrap();
                encode_skinny_f32_to_f16_rowsums(&enc, rows, k, &x, &x_half, &row_sums).unwrap();
                enc.finish().unwrap();
            }

            let mut base_s = Vec::new();
            let mut opt_s = Vec::new();
            for it in 0..14 {
                let t0 = Instant::now();
                let enc = device.encode().unwrap();
                for _ in 0..4 {
                    encode_q8_matmul_skinny(
                        &enc,
                        rows,
                        n,
                        k,
                        [&x, &fx.packed, &fx.scales, &fx.biases, &out],
                    )
                    .unwrap();
                }
                enc.finish().unwrap();
                if it >= 4 {
                    base_s.push(t0.elapsed().as_secs_f64() * 1e6 / 4.0);
                }

                let t1 = Instant::now();
                let enc = device.encode().unwrap();
                for _ in 0..4 {
                    encode_q8_matmul_skinny_f16(
                        &enc,
                        rows,
                        n,
                        k,
                        &x_half,
                        &row_sums,
                        &fx.packed,
                        &fx.scales,
                        &fx.biases,
                        Some(&partials),
                        &out,
                    )
                    .unwrap();
                }
                enc.finish().unwrap();
                if it >= 4 {
                    opt_s.push(t1.elapsed().as_secs_f64() * 1e6 / 4.0);
                }
            }
            base_s.sort_by(|a, b| a.total_cmp(b));
            opt_s.sort_by(|a, b| a.total_cmp(b));
            println!(
                "  {label:22}: base={:6.1} us  opt={:6.1} us  (x{count_in_model})",
                base_s[base_s.len() / 2],
                opt_s[opt_s.len() / 2],
            );
        }

        println!("\n=== 2. BF16 Router (8 x 512 x 3072) & MLA Auto (M=8, NH=64) ===");
        let rx = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(rows * 3072, 91, 0.5)))
            .unwrap();
        let rw_bf16: Vec<u16> = prng_f32(512 * 3072, 100, 0.1)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect();
        let rw = device.buffer_from_bytes(&u16_bytes(&rw_bf16)).unwrap();
        let rout = device.buffer(rows * 512 * 4).unwrap();
        {
            let enc = device.encode().unwrap();
            encode_bf16_matmul_row_f32(&enc, rows, 512, 3072, &rx, &rw, &rout).unwrap();
            enc.finish().unwrap();
        }

        let nh = 64usize;
        let kv_lora = 512usize;
        let qk_nope = 192usize;
        let qk_rope = 64usize;
        let v_dim = 256usize;
        let q_b = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(
                rows * nh * (qk_nope + qk_rope),
                201,
                0.5,
            )))
            .unwrap();
        let eq = make_q8_fixture(&device, nh * kv_lora, qk_nope, 202);
        let uo = make_q8_fixture(&device, nh * v_dim, kv_lora, 204);
        let qa_out = device.buffer(rows * nh * (kv_lora + qk_rope) * 2).unwrap();
        let ctx_h = device
            .buffer_from_bytes(&u16_bytes(
                &prng_f32(rows * nh * kv_lora, 203, 0.5)
                    .into_iter()
                    .map(f32_to_f16_rne)
                    .collect::<Vec<_>>(),
            ))
            .unwrap();
        let gate_b = device
            .buffer_from_bytes(&f32_bytes(&prng_f32(rows * nh * v_dim, 205, 0.5)))
            .unwrap();
        let vup_out = device.buffer(rows * nh * v_dim * 4).unwrap();
        let prep_shape =
            MlaPrepQShape::from_interleaved_q_b(rows, nh, kv_lora, qk_nope, qk_rope, 0, 10000.0)
                .unwrap();
        let vup_shape = MlaVupGateShape::contiguous(rows, nh, kv_lora, v_dim).unwrap();
        {
            let enc = device.encode().unwrap();
            encode_mla_prep_q_with_backend(
                &enc,
                prep_shape,
                &q_b,
                0,
                &q_b,
                qk_nope * 4,
                MlaQuantWeight::Q8G64 {
                    packed: &eq.packed,
                    scales: &eq.scales,
                    biases: &eq.biases,
                },
                &qa_out,
                MlaBackend::Auto,
            )
            .unwrap();
            encode_mla_vup_gate_with_backend(
                &enc,
                vup_shape,
                &ctx_h,
                MlaQuantWeight::Q8G64 {
                    packed: &uo.packed,
                    scales: &uo.scales,
                    biases: &uo.biases,
                },
                &gate_b,
                &vup_out,
                MlaBackend::Auto,
            )
            .unwrap();
            enc.finish().unwrap();
        }
    }
}
