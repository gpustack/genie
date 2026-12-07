//! On-device numerical parity and performance tests for paged `multirow_attn` (`q_len = 2..=16`).

use std::sync::{Arc, Mutex};
use std::time::Instant;

static GPU_TIMING_LOCK: Mutex<()> = Mutex::new(());

use metal::attribution::{self, ForwardKind, Instrument, Setting, Split};
use metal::kv_pool::{
    encode_attention_gqa_paged, encode_attention_multirow_paged, encode_attention_paged,
    encode_attention_split_online_paged, encode_cache_write_v_paged, encode_rope_k_paged,
    multirow_attn_plan, KvFormat, KvPagePool, KvPoolLayout, PAGED_KV_KERNELS,
};
use metal::nn::{
    attention_split_count, encode_attention_combine, AttentionShape, AttentionSplitShape, Device,
};
use metal::routing::KernelOverrides;

fn pseudo_random(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as u32;
            (bits as f32 / 16_777_216.0) * 2.0 - 1.0
        })
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn max_abs_err(reference: &[f32], actual: &[f32]) -> f32 {
    assert_eq!(reference.len(), actual.len());
    let mut max_abs = 0.0f32;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        assert!(a.is_finite(), "non-finite multirow output {a}");
        let d = (r - a).abs();
        if d > max_abs {
            max_abs = d;
        }
    }
    max_abs
}

fn open_multirow_device() -> Device {
    let mut kernels = vec!["attention_combine"];
    kernels.extend_from_slice(PAGED_KV_KERNELS);
    Device::open(&kernels).expect("Metal device opens with paged multirow kernels")
}

/// Build a deterministic non-contiguous/shuffled physical page table covering `total_tokens`.
fn shuffled_page_table(num_pages: usize, seed: u64) -> Vec<u32> {
    let mut slots: Vec<u32> = (0..num_pages as u32).collect();
    let mut state = seed;
    for i in (1..slots.len()).rev() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let j = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) as usize) % (i + 1);
        slots.swap(i, j);
    }
    slots
}

#[allow(clippy::too_many_arguments)]
fn run_parity_case(
    device: &Device,
    fmt: KvFormat,
    q_len: usize,
    kv_len: usize,
    qheads: usize,
    kheads: usize,
    head_dim: usize,
    page_size: usize,
) -> f32 {
    assert!(kv_len > q_len);
    let offset = kv_len - q_len;
    let rotary_dim = 64usize.min(head_dim);
    let theta = 10_000_000.0f32;
    let scale = (head_dim as f32).powf(-0.5);

    let num_pages = kv_len.div_ceil(page_size);
    let page_table = shuffled_page_table(num_pages, (kv_len as u64) ^ (q_len as u64) ^ 0x9E37_79B9);
    let pt_buf = device.buffer_from_bytes(&u32_bytes(&page_table)).unwrap();

    let layout = KvPoolLayout::new(fmt, 2, page_size, kheads, head_dim).unwrap();
    let pool = KvPagePool::new(device, layout, num_pages).unwrap();
    let attn_layer = 1usize; // non-zero layer ordinal to exercise layer offsets

    let q_data = pseudo_random(1001 + q_len as u64, q_len * qheads * head_dim);
    let k_data = pseudo_random(2002 + kv_len as u64, kv_len * kheads * head_dim);
    let v_data = pseudo_random(3003 + kv_len as u64, kv_len * kheads * head_dim);

    let q_buf = device.buffer_from_bytes(&f32_bytes(&q_data)).unwrap();
    let k_buf = device.buffer_from_bytes(&f32_bytes(&k_data)).unwrap();
    let v_buf = device.buffer_from_bytes(&f32_bytes(&v_data)).unwrap();

    // Populate the paged KV pool in chunks to handle large KV lengths cleanly.
    {
        let enc = device.encode().unwrap();
        encode_rope_k_paged(
            &enc,
            layout,
            attn_layer,
            &k_buf,
            0,
            pool.buffer(),
            &pt_buf,
            kv_len,
            0,
            rotary_dim,
            0,
            theta,
        )
        .unwrap();
        encode_cache_write_v_paged(
            &enc,
            layout,
            attn_layer,
            &v_buf,
            0,
            pool.buffer(),
            &pt_buf,
            kv_len,
            0,
        )
        .unwrap();
        enc.finish().unwrap();
    }

    let shape =
        AttentionShape::new(q_len, qheads, head_dim, kheads, offset, kv_len, scale).unwrap();
    let max_threads = device
        .max_threads_per_threadgroup(if head_dim >= 256 {
            "attention_multirow_paged_ds2_fp32"
        } else {
            "attention_multirow_paged_ds1_fp32"
        })
        .unwrap_or(512);
    let plan = multirow_attn_plan(shape, max_threads).unwrap();
    let partial = device.buffer((plan.partial_floats() * 4).max(64)).unwrap();
    let meta = device.buffer((plan.meta_floats() * 4).max(64)).unwrap();
    let out_multirow = device.buffer(q_len * qheads * head_dim * 4).unwrap();

    {
        let enc = device.encode().unwrap();
        encode_attention_multirow_paged(
            &enc,
            layout,
            attn_layer,
            shape,
            &q_buf,
            pool.buffer(),
            &pt_buf,
            &partial,
            &meta,
            &out_multirow,
        )
        .unwrap();
        enc.finish().unwrap();
    }

    // Scalar/1-row reference over the exact same paged KV pool:
    // Use split_online + combine for long contexts, or unsplit `attention_paged` for short.
    let out_ref = device.buffer(q_len * qheads * head_dim * 4).unwrap();
    let row_floats = qheads * head_dim;
    {
        let enc = device.encode().unwrap();
        if kv_len <= 1024 || head_dim < 128 {
            encode_attention_paged(
                &enc,
                layout,
                attn_layer,
                shape,
                &q_buf,
                pool.buffer(),
                &pt_buf,
                &out_ref,
            )
            .unwrap();
        } else {
            let max_splits = attention_split_count(kv_len);
            let ref_partial = device.buffer(max_splits * qheads * head_dim * 4).unwrap();
            let ref_meta = device.buffer(max_splits * qheads * 2 * 4).unwrap();
            for row in 0..q_len {
                let row_offset = offset + row;
                let splits = attention_split_count(row_offset + 1);
                let split_shape = AttentionSplitShape::new(
                    1, qheads, head_dim, kheads, row_offset, kv_len, scale, splits,
                )
                .unwrap();
                let q_row = q_buf.f32_rows(row, 1, row_floats).unwrap();
                let out_row = out_ref.f32_rows(row, 1, row_floats).unwrap();
                encode_attention_split_online_paged(
                    &enc,
                    layout,
                    attn_layer,
                    split_shape,
                    &q_row,
                    pool.buffer(),
                    &pt_buf,
                    &ref_partial,
                    &ref_meta,
                )
                .unwrap();
                encode_attention_combine(&enc, split_shape, &ref_partial, &ref_meta, &out_row)
                    .unwrap();
            }
        }
        enc.finish().unwrap();
    }

    let got = out_multirow.read_f32().unwrap();
    let want = out_ref.read_f32().unwrap();
    let err = max_abs_err(&want, &got);
    assert!(
        err <= 1e-3,
        "multirow_attn parity failed for fmt={fmt} q_len={q_len} kv_len={kv_len} head_dim={head_dim}: max_abs_err={err:.6e} > 1e-3"
    );
    err
}

#[test]
fn paged_multirow_attention_matches_scalar_reference_across_formats_and_lengths() {
    let device = open_multirow_device();
    assert!(device.supports_multirow_attn());

    // Exercise head_dim = 256 (DS = 2) with 27B GQA geometry (24 qheads, 4 kv_heads)
    // and partial last pages (page_size = 32, kv_len not divisible by 32).
    let qheads = 24usize;
    let kheads = 4usize;
    let head_dim = 256usize;
    let page_size = 32usize;

    for fmt in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
        // Short (partial last page: 141), medium (partial last page: 2061), long (16397).
        for kv_len in [141usize, 2061usize, 16397usize] {
            for q_len in [2usize, 4, 8, 12, 16] {
                let err = run_parity_case(
                    &device, fmt, q_len, kv_len, qheads, kheads, head_dim, page_size,
                );
                eprintln!(
                    "multirow_attn parity: fmt={fmt} kv_len={kv_len} q_len={q_len} max_abs_err={err:.3e}"
                );
            }
        }
    }

    // Also test 32k context (32768) for q_len = 8 across all three formats.
    for fmt in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
        let err = run_parity_case(&device, fmt, 8, 32768, qheads, kheads, head_dim, page_size);
        eprintln!("multirow_attn 32k parity: fmt={fmt} kv_len=32768 q_len=8 max_abs_err={err:.3e}");
    }

    // Also test DS = 1 (head_dim = 128 and head_dim = 32).
    for (qh, kh, hd) in [(16usize, 4usize, 128usize), (4usize, 2usize, 32usize)] {
        for fmt in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
            let err = run_parity_case(&device, fmt, 8, 2061, qh, kh, hd, 32);
            eprintln!(
                "multirow_attn ds1 parity: fmt={fmt} qheads={qh} kheads={kh} head_dim={hd} max_abs_err={err:.3e}"
            );
        }
    }
}

#[test]
fn paged_multirow_attention_respects_disable_override() {
    let device = open_multirow_device();
    assert!(device.supports_multirow_attn());
    let overrides = KernelOverrides::parse("multirow_attn");
    assert!(overrides.disable_multirow_attn);
    assert!(!KernelOverrides::default().disable_multirow_attn);
}

#[test]
fn paged_multirow_attention_synthetic_benchmark_16k_and_32k() {
    let _timing_guard = GPU_TIMING_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = open_multirow_device();
    let q_len = 8usize;
    let qheads = 24usize;
    let kheads = 4usize;
    let head_dim = 256usize;
    let page_size = 32usize;
    let scale = (head_dim as f32).powf(-0.5);
    let iters = 10usize;

    for fmt in [KvFormat::Bf16, KvFormat::Int8] {
        for kv_len in [16384usize, 32768usize] {
            let offset = kv_len - q_len;
            let num_pages = kv_len.div_ceil(page_size);
            let page_table = shuffled_page_table(num_pages, kv_len as u64);
            let pt_buf = device.buffer_from_bytes(&u32_bytes(&page_table)).unwrap();

            let layout = KvPoolLayout::new(fmt, 1, page_size, kheads, head_dim).unwrap();
            let pool = KvPagePool::new(&device, layout, num_pages).unwrap();

            let q_data = pseudo_random(77, q_len * qheads * head_dim);
            let k_data = pseudo_random(88, kv_len * kheads * head_dim);
            let v_data = pseudo_random(99, kv_len * kheads * head_dim);
            let q_buf = device.buffer_from_bytes(&f32_bytes(&q_data)).unwrap();
            let k_buf = device.buffer_from_bytes(&f32_bytes(&k_data)).unwrap();
            let v_buf = device.buffer_from_bytes(&f32_bytes(&v_data)).unwrap();

            {
                let enc = device.encode().unwrap();
                encode_rope_k_paged(
                    &enc,
                    layout,
                    0,
                    &k_buf,
                    0,
                    pool.buffer(),
                    &pt_buf,
                    kv_len,
                    0,
                    64,
                    0,
                    10_000_000.0,
                )
                .unwrap();
                encode_cache_write_v_paged(
                    &enc,
                    layout,
                    0,
                    &v_buf,
                    0,
                    pool.buffer(),
                    &pt_buf,
                    kv_len,
                    0,
                )
                .unwrap();
                enc.finish().unwrap();
            }

            let shape = AttentionShape::new(q_len, qheads, head_dim, kheads, offset, kv_len, scale)
                .unwrap();
            let max_threads = device
                .max_threads_per_threadgroup("attention_multirow_paged_ds2_bf16")
                .unwrap_or(512);
            let plan = multirow_attn_plan(shape, max_threads).unwrap();
            let partial = device.buffer((plan.partial_floats() * 4).max(64)).unwrap();
            let meta = device.buffer((plan.meta_floats() * 4).max(64)).unwrap();
            let out_multi = device.buffer(q_len * qheads * head_dim * 4).unwrap();
            let out_per_row = device.buffer(q_len * qheads * head_dim * 4).unwrap();

            // Warmup multirow enough (`16` CBs) to ramp GPU DVFS out of idle P-state
            // after host `pseudo_random` / `f32_bytes` allocation.
            for _ in 0..16 {
                let enc = device.encode().unwrap();
                encode_attention_multirow_paged(
                    &enc,
                    layout,
                    0,
                    shape,
                    &q_buf,
                    pool.buffer(),
                    &pt_buf,
                    &partial,
                    &meta,
                    &out_multi,
                )
                .unwrap();
                enc.finish().unwrap();
            }

            let t0 = Instant::now();
            for _ in 0..iters {
                let enc = device.encode().unwrap();
                encode_attention_multirow_paged(
                    &enc,
                    layout,
                    0,
                    shape,
                    &q_buf,
                    pool.buffer(),
                    &pt_buf,
                    &partial,
                    &meta,
                    &out_multi,
                )
                .unwrap();
                enc.finish().unwrap();
            }
            let multi_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            // Baseline: per-row paged GQA (or unsplit attention_paged)
            let baseline_name = if device.supports_attention_gqa(shape) {
                "attention_gqa_paged"
            } else {
                "attention_paged"
            };
            let dispatch_baseline = |enc: &metal::nn::Encoder<'_>| {
                if device.supports_attention_gqa(shape) {
                    encode_attention_gqa_paged(
                        enc,
                        layout,
                        0,
                        shape,
                        &q_buf,
                        pool.buffer(),
                        &pt_buf,
                        &out_per_row,
                    )
                    .unwrap();
                } else {
                    encode_attention_paged(
                        enc,
                        layout,
                        0,
                        shape,
                        &q_buf,
                        pool.buffer(),
                        &pt_buf,
                        &out_per_row,
                    )
                    .unwrap();
                }
            };
            for _ in 0..2 {
                let enc = device.encode().unwrap();
                dispatch_baseline(&enc);
                enc.finish().unwrap();
            }
            let t1 = Instant::now();
            for _ in 0..iters {
                let enc = device.encode().unwrap();
                dispatch_baseline(&enc);
                enc.finish().unwrap();
            }
            let baseline_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            // Also measure split-online per-row reference.
            let max_splits = attention_split_count(kv_len);
            let split_partial = device.buffer(max_splits * qheads * head_dim * 4).unwrap();
            let split_meta = device.buffer(max_splits * qheads * 2 * 4).unwrap();
            let row_floats = qheads * head_dim;
            let dispatch_split_per_row = |enc: &metal::nn::Encoder<'_>| {
                for row in 0..q_len {
                    let row_offset = offset + row;
                    let splits = attention_split_count(row_offset + 1);
                    let split_shape = AttentionSplitShape::new(
                        1, qheads, head_dim, kheads, row_offset, kv_len, scale, splits,
                    )
                    .unwrap();
                    let q_row = q_buf.f32_rows(row, 1, row_floats).unwrap();
                    let out_row = out_per_row.f32_rows(row, 1, row_floats).unwrap();
                    encode_attention_split_online_paged(
                        enc,
                        layout,
                        0,
                        split_shape,
                        &q_row,
                        pool.buffer(),
                        &pt_buf,
                        &split_partial,
                        &split_meta,
                    )
                    .unwrap();
                    encode_attention_combine(
                        enc,
                        split_shape,
                        &split_partial,
                        &split_meta,
                        &out_row,
                    )
                    .unwrap();
                }
            };
            for _ in 0..2 {
                let enc = device.encode().unwrap();
                dispatch_split_per_row(&enc);
                enc.finish().unwrap();
            }
            let t2 = Instant::now();
            for _ in 0..iters {
                let enc = device.encode().unwrap();
                dispatch_split_per_row(&enc);
                enc.finish().unwrap();
            }
            let split_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            eprintln!(
                "BENCH fmt={fmt} kv_len={kv_len} q_len={q_len}: multirow={multi_ms:.3}ms vs {baseline_name}={baseline_ms:.3}ms ({:.2}x) vs split_per_row={split_ms:.3}ms ({:.2}x)",
                baseline_ms / multi_ms,
                split_ms / multi_ms
            );
            assert!(
                multi_ms < baseline_ms && multi_ms < split_ms,
                "expected multirow ({multi_ms:.3}ms) to beat {baseline_name} ({baseline_ms:.3}ms) and split_per_row ({split_ms:.3}ms)"
            );
        }
    }
}

#[test]
fn short_kv_paged_attention_and_multirow_parity_and_latency() {
    let device = open_multirow_device();
    let q_len = 8usize;
    let qheads = 24usize;
    let kheads = 4usize;
    let head_dim = 256usize;
    let page_size = 32usize;

    for fmt in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
        for kv_len in [80usize, 256usize, 512usize] {
            let err = run_parity_case(
                &device, fmt, q_len, kv_len, qheads, kheads, head_dim, page_size,
            );
            assert!(err <= 1e-3);
        }
    }

    // Measure 16-layer short-KV (`kv_len = 80`, `q_len = 8`) latency for both
    // `attention_multirow_paged` and 1-pass `attention_paged`.
    let kv_len = 80usize;
    let offset = kv_len - q_len;
    let scale = (head_dim as f32).powf(-0.5);
    let num_pages = kv_len.div_ceil(page_size);
    let page_table = shuffled_page_table(num_pages, 80);
    let pt_buf = device.buffer_from_bytes(&u32_bytes(&page_table)).unwrap();
    let layout = KvPoolLayout::new(KvFormat::Bf16, 16, page_size, kheads, head_dim).unwrap();
    let pool = KvPagePool::new(&device, layout, num_pages).unwrap();

    let q_buf = device
        .buffer_from_bytes(&f32_bytes(&pseudo_random(11, q_len * qheads * head_dim)))
        .unwrap();
    let k_buf = device
        .buffer_from_bytes(&f32_bytes(&pseudo_random(22, kv_len * kheads * head_dim)))
        .unwrap();
    let v_buf = device
        .buffer_from_bytes(&f32_bytes(&pseudo_random(33, kv_len * kheads * head_dim)))
        .unwrap();

    {
        let enc = device.encode().unwrap();
        for layer in 0..16 {
            encode_rope_k_paged(
                &enc,
                layout,
                layer,
                &k_buf,
                0,
                pool.buffer(),
                &pt_buf,
                kv_len,
                0,
                64,
                0,
                10_000_000.0,
            )
            .unwrap();
            encode_cache_write_v_paged(
                &enc,
                layout,
                layer,
                &v_buf,
                0,
                pool.buffer(),
                &pt_buf,
                kv_len,
                0,
            )
            .unwrap();
        }
        enc.finish().unwrap();
    }

    let shape =
        AttentionShape::new(q_len, qheads, head_dim, kheads, offset, kv_len, scale).unwrap();
    let max_threads = device
        .max_threads_per_threadgroup("attention_multirow_paged_ds2_bf16")
        .unwrap_or(512);
    let plan = multirow_attn_plan(shape, max_threads).unwrap();
    let partial = device.buffer((plan.partial_floats() * 4).max(64)).unwrap();
    let meta = device.buffer((plan.meta_floats() * 4).max(64)).unwrap();
    let out_multi = device.buffer(q_len * qheads * head_dim * 4).unwrap();
    let out_paged = device.buffer(q_len * qheads * head_dim * 4).unwrap();

    let measure_gpu_ms = |run_fn: &dyn Fn(&metal::nn::Encoder<'_>)| -> f64 {
        for _ in 0..3 {
            let enc = device.encode_plain().unwrap();
            run_fn(&enc);
            enc.finish().unwrap();
        }
        let inst = Arc::new(Instrument::new());
        let iters = 15usize;
        for _ in 0..iters {
            inst.label(ForwardKind::DecodeStep, q_len);
            let setting = Setting {
                instrument: inst.clone(),
                split: Split::Off,
                wait_each: false,
            };
            attribution::with_setting(setting, || {
                let enc = device.encode().unwrap();
                run_fn(&enc);
                enc.finish()
            })
            .unwrap();
        }
        let mut samples: Vec<f64> = inst
            .forwards()
            .into_iter()
            .map(|f| f.gpu_seconds * 1000.0)
            .collect();
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    };

    let _timing_guard = GPU_TIMING_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let multi16_ms = measure_gpu_ms(&|enc| {
        for layer in 0..16 {
            encode_attention_multirow_paged(
                enc,
                layout,
                layer,
                shape,
                &q_buf,
                pool.buffer(),
                &pt_buf,
                &partial,
                &meta,
                &out_multi,
            )
            .unwrap();
        }
    });
    let paged16_ms = measure_gpu_ms(&|enc| {
        for layer in 0..16 {
            encode_attention_paged(
                enc,
                layout,
                layer,
                shape,
                &q_buf,
                pool.buffer(),
                &pt_buf,
                &out_paged,
            )
            .unwrap();
        }
    });

    eprintln!(
        "SHORT_KV 16-layer GPU kv_len=80 q_len=8: multirow16={multi16_ms:.3}ms, paged16={paged16_ms:.3}ms"
    );
    assert!(
        max_abs_err(
            &out_multi.read_f32().unwrap(),
            &out_paged.read_f32().unwrap()
        ) <= 1e-4
    );
    assert!(
        paged16_ms < 0.50 && paged16_ms < multi16_ms,
        "expected 16-layer short-KV GPU latency < 0.50ms paged (and < multirow), got multirow={multi16_ms:.3}ms paged={paged16_ms:.3}ms"
    );
}
