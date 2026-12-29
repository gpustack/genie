//! On-device numerical parity, rejection, override, and speedup tests for
//! single-pass tiled MMA causal paged prefill attention (`attention_prefill_mma_paged`).

use std::time::Instant;

use metal::kv_pool::{
    encode_attention_gqa_paged, encode_attention_paged, encode_cache_write_v_paged,
    encode_rope_k_paged, KvFormat, KvPagePool, KvPoolLayout, PAGED_KV_KERNELS,
};
use metal::nn::{
    encode_attention_prefill_mma_paged, AttentionShape, Device, PAGED_PREFILL_MMA_KERNELS,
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

fn max_abs_err(reference: &[f32], actual: &[f32]) -> Result<f32, String> {
    if reference.len() != actual.len() {
        return Err(format!(
            "length mismatch: reference={} actual={}",
            reference.len(),
            actual.len()
        ));
    }
    let mut max_abs = 0.0f32;
    for (idx, (&r, &a)) in reference.iter().zip(actual.iter()).enumerate() {
        if !a.is_finite() {
            return Err(format!("non-finite prefill MMA output {a} at index {idx}"));
        }
        let d = (r - a).abs();
        if d > max_abs {
            max_abs = d;
        }
    }
    Ok(max_abs)
}

fn verify_parity(reference: &[f32], actual: &[f32], tolerance: f32) -> Result<f32, String> {
    let err = max_abs_err(reference, actual)?;
    if err > tolerance {
        return Err(format!(
            "max_abs_err {err:.6e} exceeded tolerance {tolerance:.6e}"
        ));
    }
    Ok(err)
}

fn open_prefill_mma_device() -> Device {
    let mut kernels: Vec<&'static str> = PAGED_KV_KERNELS.to_vec();
    kernels.extend_from_slice(PAGED_PREFILL_MMA_KERNELS);
    Device::open(&kernels).expect("Metal device opens with paged prefill MMA kernels")
}

/// Build a deterministic non-sequential shuffled physical page table covering `num_pages`.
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

fn tolerance_for(fmt: KvFormat) -> f32 {
    match fmt {
        KvFormat::Fp32 | KvFormat::Bf16 => 1e-3,
        KvFormat::Int8 => 2e-3,
        // Not exercised by this test's format matrix; add a measured tolerance
        // when HqK4V3 prefill-MMA parity coverage lands.
        KvFormat::HqK4V3 => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_parity_case(
    device: &Device,
    fmt: KvFormat,
    tokens: usize,
    offset: usize,
    qheads: usize,
    kheads: usize,
    head_dim: usize,
    page_size: usize,
) -> (Vec<f32>, Vec<f32>, f32) {
    let kv_len = offset + tokens;
    let rotary_dim = 64usize.min(head_dim);
    let theta = 10_000_000.0f32;
    let scale = (head_dim as f32).powf(-0.5);

    let num_pages = kv_len.div_ceil(page_size).max(1);
    let page_table = shuffled_page_table(
        num_pages,
        (kv_len as u64) ^ ((tokens as u64) << 16) ^ 0x9E37_79B9,
    );
    let pt_buf = device.buffer_from_bytes(&u32_bytes(&page_table)).unwrap();

    let layout = KvPoolLayout::new(fmt, 2, page_size, kheads, head_dim).unwrap();
    let pool = KvPagePool::new(device, layout, num_pages).unwrap();
    let attn_layer = 1usize; // non-zero layer ordinal to exercise layer offsets

    let q_data = pseudo_random(
        1001 + tokens as u64 + offset as u64,
        tokens * qheads * head_dim,
    );
    let k_data = pseudo_random(2002 + kv_len as u64, kv_len * kheads * head_dim);
    let v_data = pseudo_random(3003 + kv_len as u64, kv_len * kheads * head_dim);

    let q_buf = device.buffer_from_bytes(&f32_bytes(&q_data)).unwrap();
    let k_buf = device.buffer_from_bytes(&f32_bytes(&k_data)).unwrap();
    let v_buf = device.buffer_from_bytes(&f32_bytes(&v_data)).unwrap();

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
        AttentionShape::new(tokens, qheads, head_dim, kheads, offset, kv_len, scale).unwrap();
    let out_mma = device.buffer(tokens * qheads * head_dim * 4).unwrap();
    let out_ref = device.buffer(tokens * qheads * head_dim * 4).unwrap();

    {
        let enc = device.encode().unwrap();
        encode_attention_prefill_mma_paged(
            &enc,
            layout,
            attn_layer,
            shape,
            &q_buf,
            pool.buffer(),
            &pt_buf,
            &out_mma,
        )
        .unwrap();
        if head_dim == 256 {
            encode_attention_gqa_paged(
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
        }
        enc.finish().unwrap();
    }

    let got = out_mma.read_f32().unwrap();
    let want = out_ref.read_f32().unwrap();
    let tol = tolerance_for(fmt);
    let err = verify_parity(&want, &got, tol).unwrap_or_else(|msg| {
        panic!(
            "prefill_attn_mma parity failed for fmt={fmt} tokens={tokens} offset={offset} head_dim={head_dim}: {msg}"
        )
    });
    (want, got, err)
}

#[test]
fn paged_prefill_mma_matches_reference_across_formats_shapes_and_offsets() {
    let device = open_prefill_mma_device();
    assert!(device.supports_prefill_attn_mma());

    let page_size = 32usize;

    // 27B geometry: head_dim = 256, qheads = 24, kheads = 4 (reference: attention_gqa_paged).
    for fmt in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
        for &(tokens, offset) in &[
            (17usize, 0usize),
            (33, 17),
            (65, 512),
            (512, 0),
            (512, 1024),
        ] {
            let (_want, _got, err) =
                run_parity_case(&device, fmt, tokens, offset, 24, 4, 256, page_size);
            eprintln!(
                "prefill_attn_mma parity hd=256: fmt={fmt} tokens={tokens} offset={offset} max_abs_err={err:.3e}"
            );
        }
    }

    // head_dim = 128, qheads = 16, kheads = 4 (reference: attention_paged).
    for fmt in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
        for &(tokens, offset) in &[(17usize, 0usize), (33, 17), (65, 512), (512, 1024)] {
            let (_want, _got, err) =
                run_parity_case(&device, fmt, tokens, offset, 16, 4, 128, page_size);
            eprintln!(
                "prefill_attn_mma parity hd=128: fmt={fmt} tokens={tokens} offset={offset} max_abs_err={err:.3e}"
            );
        }
    }
}

#[test]
fn paged_prefill_mma_parity_gate_rejects_corrupted_output() {
    let device = open_prefill_mma_device();
    let (want, mut corrupted, err) =
        run_parity_case(&device, KvFormat::Bf16, 33, 17, 24, 4, 256, 32);
    assert!(err <= 1e-3);

    // Perturb one element beyond tolerance and prove the parity gate rejects it.
    corrupted[0] += 5e-3;
    let rejection = verify_parity(&want, &corrupted, tolerance_for(KvFormat::Bf16));
    assert!(
        rejection.is_err(),
        "parity gate must reject an output perturbed by 5e-3"
    );

    // Non-finite output must also be rejected.
    corrupted[0] = f32::NAN;
    assert!(
        verify_parity(&want, &corrupted, tolerance_for(KvFormat::Bf16)).is_err(),
        "parity gate must reject NaN output"
    );
}

#[test]
fn paged_prefill_mma_respects_disable_override() {
    let device = open_prefill_mma_device();
    assert!(device.supports_prefill_attn_mma());
    let overrides = KernelOverrides::parse("prefill_attn_mma");
    assert!(overrides.disable_prefill_attn_mma);
    assert!(!KernelOverrides::default().disable_prefill_attn_mma);
}

#[test]
fn paged_prefill_mma_bf16_benchmark_vs_gqa_paged() {
    let device = open_prefill_mma_device();
    let tokens = 512usize;
    let offset = 1024usize;
    let kv_len = offset + tokens;
    let qheads = 24usize;
    let kheads = 4usize;
    let head_dim = 256usize;
    let page_size = 32usize;
    let scale = (head_dim as f32).powf(-0.5);
    let iters = 10usize;

    let num_pages = kv_len.div_ceil(page_size);
    let page_table = shuffled_page_table(num_pages, 0x51C0_CAFE);
    let pt_buf = device.buffer_from_bytes(&u32_bytes(&page_table)).unwrap();

    let layout = KvPoolLayout::new(KvFormat::Bf16, 1, page_size, kheads, head_dim).unwrap();
    let pool = KvPagePool::new(&device, layout, num_pages).unwrap();

    let q_data = pseudo_random(77, tokens * qheads * head_dim);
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

    let shape =
        AttentionShape::new(tokens, qheads, head_dim, kheads, offset, kv_len, scale).unwrap();
    let out_mma = device.buffer(tokens * qheads * head_dim * 4).unwrap();
    let out_gqa = device.buffer(tokens * qheads * head_dim * 4).unwrap();

    // Warmup both kernels thoroughly so GPU clocks reach steady boost P-state.
    for _ in 0..8 {
        let enc = device.encode().unwrap();
        encode_attention_gqa_paged(
            &enc,
            layout,
            0,
            shape,
            &q_buf,
            pool.buffer(),
            &pt_buf,
            &out_gqa,
        )
        .unwrap();
        encode_attention_prefill_mma_paged(
            &enc,
            layout,
            0,
            shape,
            &q_buf,
            pool.buffer(),
            &pt_buf,
            &out_mma,
        )
        .unwrap();
        enc.finish().unwrap();
    }

    let err = verify_parity(
        &out_gqa.read_f32().unwrap(),
        &out_mma.read_f32().unwrap(),
        1e-3,
    )
    .expect("benchmark outputs match within 1e-3");

    // Batch `iters` dispatches in a single command buffer to measure pure GPU
    // execution time without per-dispatch host sync overhead.
    let t0 = Instant::now();
    {
        let enc = device.encode().unwrap();
        for _ in 0..iters {
            encode_attention_prefill_mma_paged(
                &enc,
                layout,
                0,
                shape,
                &q_buf,
                pool.buffer(),
                &pt_buf,
                &out_mma,
            )
            .unwrap();
        }
        enc.finish().unwrap();
    }
    let mma_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t1 = Instant::now();
    {
        let enc = device.encode().unwrap();
        for _ in 0..iters {
            encode_attention_gqa_paged(
                &enc,
                layout,
                0,
                shape,
                &q_buf,
                pool.buffer(),
                &pt_buf,
                &out_gqa,
            )
            .unwrap();
        }
        enc.finish().unwrap();
    }
    let gqa_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let speedup = gqa_ms / mma_ms;
    let max_threads = device
        .max_threads_per_threadgroup("attention_prefill_mma_paged_bf16")
        .unwrap_or(0);
    eprintln!(
        "BENCH prefill_attn_mma_paged_bf16 (tokens={tokens}, offset={offset}, qheads={qheads}, kheads={kheads}, head_dim={head_dim}, max_tg_threads={max_threads}): mma={mma_ms:.3}ms vs gqa_paged={gqa_ms:.3}ms ({speedup:.2}x), max_abs_err={err:.3e}"
    );
    assert!(
        mma_ms < gqa_ms,
        "expected prefill_attn_mma ({mma_ms:.3}ms) to beat attention_gqa_paged ({gqa_ms:.3}ms)"
    );
}
