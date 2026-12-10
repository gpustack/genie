//! Correctness, bounds/alignment rejection, linear-dispatch routing, and
//! microbenchmark tests for the two-pass Split-K BF16 projection
//! (`bf16_matmul_splitk_partial` + `bf16_matmul_splitk_reduce`).

use metal::nn::{
    bf16_matmul_splitk_partials_bytes, bf16_matmul_splitk_splits, required_linear_kernels,
    HardwareTier, WeightFormat, BF16_SPLITK_KERNELS, BF16_SPLITK_PARTIAL_KERNEL,
    BF16_SPLITK_REDUCE_KERNEL,
};

#[test]
fn bf16_splitk_splits_and_partials_bytes_contract() {
    assert_eq!(bf16_matmul_splitk_splits(4), 1);
    assert_eq!(bf16_matmul_splitk_splits(128), 1);
    assert_eq!(bf16_matmul_splitk_splits(256), 2);
    assert_eq!(bf16_matmul_splitk_splits(1024), 8);
    assert_eq!(bf16_matmul_splitk_splits(1028), 9);
    assert_eq!(bf16_matmul_splitk_splits(2048), 16);
    assert_eq!(bf16_matmul_splitk_splits(4096), 32);
    assert_eq!(bf16_matmul_splitk_splits(8192), 64);
    assert_eq!(bf16_matmul_splitk_splits(16384), 64);

    assert_eq!(bf16_matmul_splitk_partials_bytes(1, 4, 8192), 64 * 4 * 4);
    assert_eq!(
        bf16_matmul_splitk_partials_bytes(8, 4, 8192),
        64 * 8 * 4 * 4
    );
    assert_eq!(
        bf16_matmul_splitk_partials_bytes(16, 7, 1024),
        8 * 16 * 7 * 4
    );
    assert_eq!(
        BF16_SPLITK_KERNELS,
        &[BF16_SPLITK_PARTIAL_KERNEL, BF16_SPLITK_REDUCE_KERNEL]
    );
}

#[test]
fn required_linear_kernels_includes_bf16_splitk_on_all_tiers() {
    for &tier in &HardwareTier::ALL {
        let kernels = required_linear_kernels(&[WeightFormat::Bf16], tier, false);
        assert!(
            kernels.contains(&BF16_SPLITK_PARTIAL_KERNEL),
            "tier {tier:?} missing {BF16_SPLITK_PARTIAL_KERNEL}"
        );
        assert!(
            kernels.contains(&BF16_SPLITK_REDUCE_KERNEL),
            "tier {tier:?} missing {BF16_SPLITK_REDUCE_KERNEL}"
        );
    }
}

#[cfg(feature = "device-tests")]
mod gpu_tests {
    use std::sync::Arc;
    use std::time::Instant;

    use metal::attribution::{self, ForwardKind, Instrument, KernelFamily, Setting, Split};
    use metal::dflash::{self, Bf16Shape};
    use metal::nn::{
        bf16_matmul_splitk_partials_bytes, encode_bf16_matmul_splitk, encode_linear_typed,
        required_linear_kernels, Device, F32Act, HardwareTier, LinearBackend, LinearInput,
        LinearParams, LinearScratch, LinearWeight, WeightFormat, BF16_SPLITK_KERNELS,
        BF16_SPLITK_PARTIAL_KERNEL, BF16_SPLITK_REDUCE_KERNEL,
    };

    fn prng_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9;
        (0..len)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let round = 0x7FFFu32 + ((bits >> 16) & 1);
        (bits.wrapping_add(round) >> 16) as u16
    }

    fn f32_to_le_bytes(xs: &[f32]) -> Vec<u8> {
        xs.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn u16_to_le_bytes(xs: &[u16]) -> Vec<u8> {
        xs.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn cpu_bf16_matmul_f64(
        x: &[f32],
        w_bf16: &[u16],
        rows: usize,
        out_features: usize,
        in_features: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * out_features];
        for r in 0..rows {
            let x_row = &x[r * in_features..(r + 1) * in_features];
            for n in 0..out_features {
                let w_row = &w_bf16[n * in_features..(n + 1) * in_features];
                let mut acc = 0.0f64;
                for k in 0..in_features {
                    let w = f32::from_bits(u32::from(w_row[k]) << 16) as f64;
                    acc += (x_row[k] as f64) * w;
                }
                out[r * out_features + n] = acc as f32;
            }
        }
        out
    }

    #[test]
    fn bf16_splitk_matches_fp64_reference_across_shapes() {
        let device = Device::open(BF16_SPLITK_KERNELS).expect("open device with bf16 splitk");
        assert!(
            device.supports_bf16_splitk(),
            "device must report supports_bf16_splitk() == true"
        );

        let rows_list = [1usize, 2, 5, 8, 16, 24];
        let out_list = [1usize, 4, 7, 32];
        let in_list = [1024usize, 2048, 8192];

        // Full cross-product of representative shapes plus unaligned K tail.
        let mut shapes: Vec<(usize, usize, usize)> = Vec::new();
        for &in_f in &in_list {
            for &out_f in &out_list {
                for &rows in &rows_list {
                    // Keep total matrix test time snappy while hitting every (rows, out, in) combo.
                    if in_f == 8192 && out_f == 32 && rows != 1 && rows != 16 {
                        continue;
                    }
                    shapes.push((rows, out_f, in_f));
                }
            }
        }
        // Unaligned K (multiple of 4, not a multiple of 128) + odd rows/cols.
        shapes.push((5, 7, 1028));
        shapes.push((13, 19, 4096));
        shapes.push((32, 32, 1024));

        // FP32 accumulation vs exact FP64 reference over K <= 8192 with [-0.5, 0.5] inputs.
        const TOL_ABS: f32 = 1.0e-3;
        const TOL_REL: f32 = 1.0e-3;

        for (idx, &(rows, out_f, in_f)) in shapes.iter().enumerate() {
            let x = prng_f32(rows * in_f, 100 + idx as u64, 0.5);
            let w: Vec<u16> = prng_f32(out_f * in_f, 500 + idx as u64, 0.5)
                .into_iter()
                .map(bf16_bits)
                .collect();

            let x_buf = device.buffer_from_bytes(&f32_to_le_bytes(&x)).unwrap();
            let w_buf = device.buffer_from_bytes(&u16_to_le_bytes(&w)).unwrap();
            let partials_buf = device
                .buffer(bf16_matmul_splitk_partials_bytes(rows, out_f, in_f))
                .unwrap();
            let out_buf = device.buffer(rows * out_f * 4).unwrap();

            let enc = device.encode().unwrap();
            assert!(enc.supports_bf16_splitk());
            encode_bf16_matmul_splitk(
                &enc,
                rows,
                out_f,
                in_f,
                &x_buf,
                &w_buf,
                &partials_buf,
                &out_buf,
                out_f,
            )
            .unwrap();
            enc.finish().unwrap();

            let want = cpu_bf16_matmul_f64(&x, &w, rows, out_f, in_f);
            let got = out_buf.read_f32().unwrap();
            assert_eq!(got.len(), want.len());
            for r in 0..rows {
                for n in 0..out_f {
                    let g = got[r * out_f + n];
                    let wv = want[r * out_f + n];
                    let err = (g - wv).abs();
                    let limit = TOL_ABS.max(TOL_REL * wv.abs());
                    assert!(
                        err <= limit,
                        "shape ({rows}x{out_f}x{in_f}) r={r} n={n}: got={g}, want={wv}, err={err} > {limit}"
                    );
                }
            }
        }
    }

    #[test]
    fn bf16_splitk_respects_out_stride_and_preserves_padding() {
        let device = Device::open(BF16_SPLITK_KERNELS).expect("open device with bf16 splitk");
        const SENTINEL: f32 = -9876.5;

        for &(rows, out_f, out_stride, in_f, seed) in &[
            (1usize, 4usize, 12usize, 1024usize, 701u64),
            (5, 7, 16, 1028, 702),
            (16, 4, 11, 2048, 703),
            (24, 9, 16, 4096, 704),
        ] {
            let x = prng_f32(rows * in_f, seed, 0.5);
            let w: Vec<u16> = prng_f32(out_f * in_f, seed + 100, 0.5)
                .into_iter()
                .map(bf16_bits)
                .collect();

            let x_buf = device.buffer_from_bytes(&f32_to_le_bytes(&x)).unwrap();
            let w_buf = device.buffer_from_bytes(&u16_to_le_bytes(&w)).unwrap();
            let partials_buf = device
                .buffer(bf16_matmul_splitk_partials_bytes(rows, out_f, in_f))
                .unwrap();
            let init = vec![SENTINEL; rows * out_stride];
            let out_buf = device.buffer_from_bytes(&f32_to_le_bytes(&init)).unwrap();

            let enc = device.encode().unwrap();
            encode_bf16_matmul_splitk(
                &enc,
                rows,
                out_f,
                in_f,
                &x_buf,
                &w_buf,
                &partials_buf,
                &out_buf,
                out_stride,
            )
            .unwrap();
            enc.finish().unwrap();

            let want = cpu_bf16_matmul_f64(&x, &w, rows, out_f, in_f);
            let got = out_buf.read_f32().unwrap();
            for r in 0..rows {
                for n in 0..out_stride {
                    let g = got[r * out_stride + n];
                    if n < out_f {
                        let wv = want[r * out_f + n];
                        let err = (g - wv).abs();
                        let limit = 1.0e-3f32.max(1.0e-3 * wv.abs());
                        assert!(
                            err <= limit,
                            "strided ({rows}x{out_f} stride={out_stride} in={in_f}) r={r} n={n}: got={g}, want={wv}"
                        );
                    } else {
                        assert_eq!(
                            g.to_bits(),
                            SENTINEL.to_bits(),
                            "padding overwritten at r={r} n={n}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bf16_splitk_rejects_invalid_shapes_bounds_alignment_and_aliasing() {
        let device = Device::open(BF16_SPLITK_KERNELS).expect("open device with bf16 splitk");
        let rows = 4usize;
        let out_f = 4usize;
        let in_f = 1024usize;
        let x_buf = device.buffer(rows * in_f * 4).unwrap();
        let w_buf = device.buffer(out_f * in_f * 2).unwrap();
        let partials_buf = device
            .buffer(bf16_matmul_splitk_partials_bytes(rows, out_f, in_f))
            .unwrap();
        let out_buf = device.buffer(rows * out_f * 4).unwrap();

        let enc = device.encode().unwrap();

        // Zero dimensions.
        assert!(encode_bf16_matmul_splitk(
            &enc,
            0,
            out_f,
            in_f,
            &x_buf,
            &w_buf,
            &partials_buf,
            &out_buf,
            out_f
        )
        .is_err());
        assert!(encode_bf16_matmul_splitk(
            &enc,
            rows,
            0,
            in_f,
            &x_buf,
            &w_buf,
            &partials_buf,
            &out_buf,
            out_f
        )
        .is_err());
        assert!(encode_bf16_matmul_splitk(
            &enc,
            rows,
            out_f,
            0,
            &x_buf,
            &w_buf,
            &partials_buf,
            &out_buf,
            out_f
        )
        .is_err());

        // Non-4-aligned in_features.
        let x_bad_k = device.buffer(rows * 1026 * 4).unwrap();
        let w_bad_k = device.buffer(out_f * 1026 * 2).unwrap();
        assert!(encode_bf16_matmul_splitk(
            &enc,
            rows,
            out_f,
            1026,
            &x_bad_k,
            &w_bad_k,
            &partials_buf,
            &out_buf,
            out_f
        )
        .is_err());

        // out_stride < out_features.
        assert!(encode_bf16_matmul_splitk(
            &enc,
            rows,
            out_f,
            in_f,
            &x_buf,
            &w_buf,
            &partials_buf,
            &out_buf,
            out_f - 1
        )
        .is_err());

        // Undersized buffers.
        let short_x = device.buffer(rows * in_f * 4 - 4).unwrap();
        assert!(encode_bf16_matmul_splitk(
            &enc,
            rows,
            out_f,
            in_f,
            &short_x,
            &w_buf,
            &partials_buf,
            &out_buf,
            out_f
        )
        .is_err());

        let short_w = device.buffer(out_f * in_f * 2 - 2).unwrap();
        assert!(encode_bf16_matmul_splitk(
            &enc,
            rows,
            out_f,
            in_f,
            &x_buf,
            &short_w,
            &partials_buf,
            &out_buf,
            out_f
        )
        .is_err());

        let short_p = device
            .buffer(bf16_matmul_splitk_partials_bytes(rows, out_f, in_f) - 4)
            .unwrap();
        assert!(encode_bf16_matmul_splitk(
            &enc, rows, out_f, in_f, &x_buf, &w_buf, &short_p, &out_buf, out_f
        )
        .is_err());

        let short_out = device.buffer(rows * out_f * 4 - 4).unwrap();
        assert!(encode_bf16_matmul_splitk(
            &enc,
            rows,
            out_f,
            in_f,
            &x_buf,
            &w_buf,
            &partials_buf,
            &short_out,
            out_f
        )
        .is_err());

        // out_stride > out_features but out buffer only sized for tightly packed output.
        assert!(encode_bf16_matmul_splitk(
            &enc,
            rows,
            out_f,
            in_f,
            &x_buf,
            &w_buf,
            &partials_buf,
            &out_buf,
            out_f + 4
        )
        .is_err());

        // Misaligned x (4B offset instead of 16B) and weight (4B offset instead of 8B).
        let big_x = device.buffer(rows * in_f * 4 + 16).unwrap();
        let unaligned_x = device.buffer_view(&big_x, 4, rows * in_f * 4).unwrap();
        assert!(encode_bf16_matmul_splitk(
            &enc,
            rows,
            out_f,
            in_f,
            &unaligned_x,
            &w_buf,
            &partials_buf,
            &out_buf,
            out_f
        )
        .is_err());

        let big_w = device.buffer(out_f * in_f * 2 + 16).unwrap();
        let unaligned_w = device.buffer_view(&big_w, 4, out_f * in_f * 2).unwrap();
        assert!(encode_bf16_matmul_splitk(
            &enc,
            rows,
            out_f,
            in_f,
            &x_buf,
            &unaligned_w,
            &partials_buf,
            &out_buf,
            out_f
        )
        .is_err());

        // Overlapping partials with x, weight, and out.
        assert!(encode_bf16_matmul_splitk(
            &enc, rows, out_f, in_f, &x_buf, &w_buf, &x_buf, &out_buf, out_f
        )
        .is_err());
        assert!(encode_bf16_matmul_splitk(
            &enc, rows, out_f, in_f, &x_buf, &w_buf, &w_buf, &out_buf, out_f
        )
        .is_err());
        let big_shared = device
            .buffer(bf16_matmul_splitk_partials_bytes(rows, out_f, in_f) + 64)
            .unwrap();
        assert!(encode_bf16_matmul_splitk(
            &enc,
            rows,
            out_f,
            in_f,
            &x_buf,
            &w_buf,
            &big_shared,
            &big_shared,
            out_f
        )
        .is_err());

        enc.finish().unwrap();
    }

    #[test]
    fn bf16_splitk_linear_dispatch_routing_and_fallbacks() {
        assert_eq!(
            KernelFamily::classify(BF16_SPLITK_PARTIAL_KERNEL),
            KernelFamily::Matmul
        );
        assert_eq!(
            KernelFamily::classify(BF16_SPLITK_REDUCE_KERNEL),
            KernelFamily::Matmul
        );

        let probe = Device::open(&[]).expect("probe device");
        let tier = HardwareTier::from_device(&probe);
        drop(probe);
        let kernels = required_linear_kernels(&[WeightFormat::Bf16], tier, false);
        let device = Device::open(&kernels).expect("open device with bf16 linear kernels");

        // 1) Narrow-N, wide-K with scratch -> dispatches bf16_matmul_splitk_{partial,reduce}.
        let (rows, out_f, in_f) = (8usize, 4usize, 8192usize);
        let x = prng_f32(rows * in_f, 901, 0.5);
        let w: Vec<u16> = prng_f32(out_f * in_f, 902, 0.5)
            .into_iter()
            .map(bf16_bits)
            .collect();
        let x_buf = device.buffer_from_bytes(&f32_to_le_bytes(&x)).unwrap();
        let w_buf = device.buffer_from_bytes(&u16_to_le_bytes(&w)).unwrap();
        let out_splitk = device.buffer(rows * out_f * 4).unwrap();
        let scratch_buf = device
            .buffer(bf16_matmul_splitk_partials_bytes(rows, out_f, in_f))
            .unwrap();

        let inst = Arc::new(Instrument::new());
        inst.label(ForwardKind::PrefillBlock, rows);
        let backend = attribution::with_setting(
            Setting {
                instrument: inst.clone(),
                split: Split::Kernel,
                wait_each: false,
            },
            || {
                let enc = device.encode()?;
                let b = encode_linear_typed(
                    &enc,
                    LinearParams::f32_out(rows, out_f, in_f),
                    LinearInput::F32(F32Act::new(x_buf.clone(), rows, in_f)?),
                    LinearWeight::Bf16 { weight: &w_buf },
                    &out_splitk,
                    LinearScratch::new().with_activation(Some(&scratch_buf)),
                )?;
                enc.finish()?;
                Ok::<LinearBackend, metal::nn::GpuError>(b)
            },
        )
        .unwrap();
        assert_eq!(backend, LinearBackend::Bf16Row);
        let fwds = inst.forwards();
        assert_eq!(fwds.len(), 1);
        assert!(
            fwds[0]
                .kernel_gpu_seconds
                .contains_key(BF16_SPLITK_PARTIAL_KERNEL),
            "expected splitk partial dispatch, got {:?}",
            fwds[0].kernel_gpu_seconds.keys().collect::<Vec<_>>()
        );
        assert!(
            fwds[0]
                .kernel_gpu_seconds
                .contains_key(BF16_SPLITK_REDUCE_KERNEL),
            "expected splitk reduce dispatch, got {:?}",
            fwds[0].kernel_gpu_seconds.keys().collect::<Vec<_>>()
        );

        let want = cpu_bf16_matmul_f64(&x, &w, rows, out_f, in_f);
        let got = out_splitk.read_f32().unwrap();
        for (i, (&g, &wv)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - wv).abs() <= 1.0e-3f32.max(1.0e-3 * wv.abs()),
                "linear_dispatch splitk mismatch at {i}: got={g}, want={wv}"
            );
        }

        // 2) Same shape WITHOUT scratch -> falls back gracefully without split-K.
        let out_fallback = device.buffer(rows * out_f * 4).unwrap();
        let inst_fb = Arc::new(Instrument::new());
        inst_fb.label(ForwardKind::PrefillBlock, rows);
        attribution::with_setting(
            Setting {
                instrument: inst_fb.clone(),
                split: Split::Kernel,
                wait_each: false,
            },
            || {
                let enc = device.encode()?;
                encode_linear_typed(
                    &enc,
                    LinearParams::f32_out(rows, out_f, in_f),
                    LinearInput::F32(F32Act::new(x_buf.clone(), rows, in_f)?),
                    LinearWeight::Bf16 { weight: &w_buf },
                    &out_fallback,
                    LinearScratch::new(),
                )?;
                enc.finish()
            },
        )
        .unwrap();
        let fwds_fb = inst_fb.forwards();
        assert!(
            !fwds_fb[0]
                .kernel_gpu_seconds
                .contains_key(BF16_SPLITK_PARTIAL_KERNEL),
            "no-scratch path must not dispatch split-K"
        );
        let got_fb = out_fallback.read_f32().unwrap();
        for (i, (&g, &wv)) in got_fb.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - wv).abs() <= 1.0e-3f32.max(1.0e-3 * wv.abs()),
                "no-scratch fallback mismatch at {i}: got={g}, want={wv}"
            );
        }

        // 3) Wide out_features > 32 or rows > 32 -> must NOT route to split-K.
        for &(r_case, n_case, k_case) in &[(8usize, 64usize, 1024usize), (40, 4, 1024)] {
            let x_c = device.buffer(r_case * k_case * 4).unwrap();
            let w_c = device.buffer(n_case * k_case * 2).unwrap();
            let o_c = device.buffer(r_case * n_case * 4).unwrap();
            let s_c = device.buffer(1024 * 1024).unwrap();
            let inst_c = Arc::new(Instrument::new());
            inst_c.label(ForwardKind::PrefillBlock, r_case);
            attribution::with_setting(
                Setting {
                    instrument: inst_c.clone(),
                    split: Split::Kernel,
                    wait_each: false,
                },
                || {
                    let enc = device.encode()?;
                    encode_linear_typed(
                        &enc,
                        LinearParams::f32_out(r_case, n_case, k_case),
                        LinearInput::F32(F32Act::new(x_c.clone(), r_case, k_case)?),
                        LinearWeight::Bf16 { weight: &w_c },
                        &o_c,
                        LinearScratch::new().with_activation(Some(&s_c)),
                    )?;
                    enc.finish()
                },
            )
            .unwrap();
            assert!(
                !inst_c.forwards()[0]
                    .kernel_gpu_seconds
                    .contains_key(BF16_SPLITK_PARTIAL_KERNEL),
                "shape ({r_case}x{n_case}x{k_case}) must not route to split-K"
            );
        }
    }

    #[test]
    fn bf16_splitk_microbench_narrow_n_wide_k() {
        let device = Device::open(&[
            dflash::BF16_KERNEL,
            BF16_SPLITK_PARTIAL_KERNEL,
            BF16_SPLITK_REDUCE_KERNEL,
        ])
        .expect("open device for microbench");

        const OUT_F: usize = 4;
        const IN_F: usize = 8192;
        const ITERS: usize = 200;

        // Warm up GPU DVFS clocks (~50ms sustained work).
        {
            let wx = device.buffer(16 * IN_F * 4).unwrap();
            let ww = device.buffer(OUT_F * IN_F * 2).unwrap();
            let wp = device
                .buffer(bf16_matmul_splitk_partials_bytes(16, OUT_F, IN_F))
                .unwrap();
            let wo = device.buffer(16 * OUT_F * 4).unwrap();
            for _ in 0..40 {
                let enc = device.encode().unwrap();
                for _ in 0..50 {
                    encode_bf16_matmul_splitk(&enc, 16, OUT_F, IN_F, &wx, &ww, &wp, &wo, OUT_F)
                        .unwrap();
                }
                enc.finish().unwrap();
            }
        }

        let w: Vec<u16> = prng_f32(OUT_F * IN_F, 2025, 0.5)
            .into_iter()
            .map(bf16_bits)
            .collect();
        let w_buf = device.buffer_from_bytes(&u16_to_le_bytes(&w)).unwrap();

        // Also allocate 512 distinct weight buffers (32 MiB) to model cold-DRAM layers.
        const COLD_SLABS: usize = 512;
        let w_slab_bytes = OUT_F * IN_F * 2;
        let cold_w_big = device.buffer(COLD_SLABS * w_slab_bytes).unwrap();
        let cold_ws: Vec<_> = (0..COLD_SLABS)
            .map(|i| {
                device
                    .buffer_view(&cold_w_big, i * w_slab_bytes, w_slab_bytes)
                    .unwrap()
            })
            .collect();

        for &rows in &[1usize, 8, 16] {
            let x = prng_f32(rows * IN_F, 3000 + rows as u64, 0.5);
            let x_buf = device.buffer_from_bytes(&f32_to_le_bytes(&x)).unwrap();
            let partials_buf = device
                .buffer(bf16_matmul_splitk_partials_bytes(rows, OUT_F, IN_F))
                .unwrap();
            let out_splitk = device.buffer(rows * OUT_F * 4).unwrap();
            let out_old = device.buffer(rows * OUT_F * 4).unwrap();
            let shape = Bf16Shape::new(rows, IN_F, OUT_F).unwrap();

            // Warm L2: old
            let t1 = Instant::now();
            let enc = device.encode().unwrap();
            for _ in 0..ITERS {
                dflash::encode_bf16_matmul(&enc, shape, &x_buf, &w_buf, &out_old, 0).unwrap();
            }
            enc.finish().unwrap();
            let old_warm_us = t1.elapsed().as_secs_f64() * 1.0e6 / (ITERS as f64);

            // Warm L2: splitk
            let t0 = Instant::now();
            let enc = device.encode().unwrap();
            for _ in 0..ITERS {
                encode_bf16_matmul_splitk(
                    &enc,
                    rows,
                    OUT_F,
                    IN_F,
                    &x_buf,
                    &w_buf,
                    &partials_buf,
                    &out_splitk,
                    OUT_F,
                )
                .unwrap();
            }
            enc.finish().unwrap();
            let splitk_warm_us = t0.elapsed().as_secs_f64() * 1.0e6 / (ITERS as f64);

            // Cold DRAM weights (rotating through 512 weight slabs = 32 MiB)
            let t2 = Instant::now();
            let enc = device.encode().unwrap();
            for w_slab in &cold_ws {
                dflash::encode_bf16_matmul(&enc, shape, &x_buf, w_slab, &out_old, 0).unwrap();
            }
            enc.finish().unwrap();
            let old_cold_us = t2.elapsed().as_secs_f64() * 1.0e6 / (COLD_SLABS as f64);

            let t3 = Instant::now();
            let enc = device.encode().unwrap();
            for w_slab in &cold_ws {
                encode_bf16_matmul_splitk(
                    &enc,
                    rows,
                    OUT_F,
                    IN_F,
                    &x_buf,
                    w_slab,
                    &partials_buf,
                    &out_splitk,
                    OUT_F,
                )
                .unwrap();
            }
            enc.finish().unwrap();
            let splitk_cold_us = t3.elapsed().as_secs_f64() * 1.0e6 / (COLD_SLABS as f64);

            let bytes = (rows * IN_F * 4 + OUT_F * IN_F * 2 + rows * OUT_F * 4) as f64;
            let splitk_gbs = (bytes / 1.0e9) / (splitk_cold_us / 1.0e6);
            let old_gbs = (bytes / 1.0e9) / (old_cold_us / 1.0e6);
            eprintln!(
                "[bf16_splitk bench] rows={rows:>2} out={OUT_F} in={IN_F} | \
                 warm: old={old_warm_us:>6.2} us -> splitk={splitk_warm_us:>6.2} us ({:.2}x) | \
                 cold: old={old_cold_us:>6.2} us ({old_gbs:>6.2} GB/s) -> splitk={splitk_cold_us:>6.2} us ({splitk_gbs:>6.2} GB/s) ({:.2}x)",
                old_warm_us / splitk_warm_us,
                old_cold_us / splitk_cold_us,
            );

            // Verify agreement between old and new outputs (re-run on w_buf so values match).
            let enc = device.encode().unwrap();
            encode_bf16_matmul_splitk(
                &enc,
                rows,
                OUT_F,
                IN_F,
                &x_buf,
                &w_buf,
                &partials_buf,
                &out_splitk,
                OUT_F,
            )
            .unwrap();
            dflash::encode_bf16_matmul(&enc, shape, &x_buf, &w_buf, &out_old, 0).unwrap();
            enc.finish().unwrap();
            let g_new = out_splitk.read_f32().unwrap();
            let g_old = out_old.read_f32().unwrap();
            for (i, (&a, &b)) in g_new.iter().zip(g_old.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1.0e-3f32.max(1.0e-3 * b.abs()),
                    "bench parity mismatch rows={rows} idx={i}: new={a} old={b}"
                );
            }
        }
    }
}
