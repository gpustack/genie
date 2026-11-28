//! On-device numerical parity and pool tests for paged KV kernels.

use metal::kv_pool::{
    encode_attention_gqa_paged, encode_attention_paged, encode_attention_split_online_paged,
    encode_cache_write_v_paged, encode_mrope_k_paged, encode_rope_k_paged, KvFormat, KvPagePool,
    KvPoolLayout, PAGED_KV_KERNELS,
};
use metal::nn::{
    attention_split_count, encode_attention, encode_attention_combine, encode_attention_gqa,
    encode_attention_split, AttentionShape, AttentionSplitShape, Device,
    ATTENTION_SPLIT_ONLINE_KERNEL, MROPE_K_KERNEL,
};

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

fn rel_rms(reference: &[f32], actual: &[f32]) -> (f64, f32) {
    assert_eq!(reference.len(), actual.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        assert!(a.is_finite(), "non-finite output {a}");
        let d = (r - a).abs();
        if d > max_abs {
            max_abs = d;
        }
        diff_sq += f64::from(r - a) * f64::from(r - a);
        ref_sq += f64::from(r) * f64::from(r);
    }
    (diff_sq.sqrt() / ref_sq.sqrt().max(1e-12), max_abs)
}

fn open_paged_device() -> Device {
    let mut kernels = vec![
        "rope_k",
        MROPE_K_KERNEL,
        "cache_write_v",
        "attention",
        "attention_gqa",
        ATTENTION_SPLIT_ONLINE_KERNEL,
        "attention_combine",
    ];
    kernels.extend_from_slice(PAGED_KV_KERNELS);
    Device::open(&kernels).expect("Metal device opens with paged KV kernels")
}

#[test]
fn paged_kv_pool_allocates_shares_and_reclaims_slots() {
    let device = open_paged_device();
    let layout = KvPoolLayout::new(KvFormat::Bf16, 2, 16, 4, 64).unwrap();
    let pool = KvPagePool::new(&device, layout, 4).unwrap();
    assert_eq!(pool.capacity_pages(), 4);
    assert_eq!(pool.free_pages(), 4);

    let p0 = pool.allocate().unwrap();
    let p1 = pool.allocate().unwrap();
    assert_eq!(p0.slot_id(), 0);
    assert_eq!(p1.slot_id(), 1);
    assert_eq!(pool.used_pages(), 2);

    let payload = vec![0x5Au8; layout.slot_bytes()];
    p0.write_bytes(&payload).unwrap();
    assert_eq!(p0.as_bytes(), payload.as_slice());

    drop(p0);
    assert_eq!(pool.free_pages(), 3);
    let p2 = pool.allocate().unwrap();
    assert_eq!(p2.slot_id(), 0, "dropped slot returns to free list");
    assert_eq!(pool.used_pages(), 2);
}

#[test]
fn paged_attention_matches_contiguous_fp32_across_all_formats_and_paths() {
    let device = open_paged_device();
    let tokens = 96usize;
    let qheads = 24usize;
    let kheads = 4usize;
    let head_dim = 256usize;
    let rotary_dim = 64usize;
    let page_size = 32usize;
    let theta = 10_000_000.0f32;
    let scale = (head_dim as f32).powf(-0.5);

    let q_data = pseudo_random(101, tokens * qheads * head_dim);
    let k_data = pseudo_random(202, tokens * kheads * head_dim);
    let v_data = pseudo_random(303, tokens * kheads * head_dim);

    let q_buf = device.buffer_from_bytes(&f32_bytes(&q_data)).unwrap();
    let k_buf = device.buffer_from_bytes(&f32_bytes(&k_data)).unwrap();
    let v_buf = device.buffer_from_bytes(&f32_bytes(&v_data)).unwrap();

    // Reference contiguous FP32 caches + outputs for all 3 attention paths.
    let ref_k = device.buffer(tokens * kheads * head_dim * 4).unwrap();
    let ref_v = device.buffer(tokens * kheads * head_dim * 4).unwrap();
    let ref_unsplit = device.buffer(tokens * qheads * head_dim * 4).unwrap();
    let ref_gqa = device.buffer(tokens * qheads * head_dim * 4).unwrap();
    let ref_split = device.buffer(qheads * head_dim * 4).unwrap();

    let last_offset = tokens - 1;
    let splits = attention_split_count(tokens);
    let split_shape = AttentionSplitShape::new(
        1,
        qheads,
        head_dim,
        kheads,
        last_offset,
        tokens,
        scale,
        splits,
    )
    .unwrap();
    let partial = device.buffer(split_shape.partial_floats() * 4).unwrap();
    let meta = device.buffer(split_shape.meta_floats() * 4).unwrap();
    let last_q = q_buf.f32_rows(last_offset, 1, qheads * head_dim).unwrap();
    let attn_shape =
        AttentionShape::new(tokens, qheads, head_dim, kheads, 0, tokens, scale).unwrap();

    {
        let enc = device.encode().unwrap();
        enc.bind(0, &k_buf);
        enc.bind(1, &ref_k);
        enc.set_u32x3(2, [kheads as u32, head_dim as u32, tokens as u32]);
        enc.set_u32x2(3, [rotary_dim as u32, 0]);
        enc.set_f32(4, theta);
        enc.dispatch("rope_k", tokens * kheads * head_dim, 1, 1)
            .unwrap();

        enc.bind(0, &v_buf);
        enc.bind(1, &ref_v);
        enc.set_u32x3(2, [kheads as u32, head_dim as u32, tokens as u32]);
        enc.set_u32(3, 0);
        enc.dispatch("cache_write_v", tokens * kheads * head_dim, 1, 1)
            .unwrap();

        encode_attention(&enc, attn_shape, &q_buf, &ref_k, &ref_v, &ref_unsplit).unwrap();
        encode_attention_gqa(&enc, attn_shape, &q_buf, &ref_k, &ref_v, &ref_gqa).unwrap();
        encode_attention_split(
            &enc,
            ATTENTION_SPLIT_ONLINE_KERNEL,
            split_shape,
            &last_q,
            &ref_k,
            &ref_v,
            &partial,
            &meta,
        )
        .unwrap();
        encode_attention_combine(&enc, split_shape, &partial, &meta, &ref_split).unwrap();
        enc.finish().unwrap();
    }

    let ref_unsplit_v = ref_unsplit.read_f32().unwrap();
    let ref_gqa_v = ref_gqa.read_f32().unwrap();
    let ref_split_v = ref_split.read_f32().unwrap();

    // Test every KvFormat with a non-contiguous scrambled page table [6, 1, 4] inside a 2-layer pool!
    let scrambled_slots = [6u32, 1u32, 4u32];
    let pt_buf = device
        .buffer_from_bytes(&u32_bytes(&scrambled_slots))
        .unwrap();
    let attn_layer = 1usize; // non-zero layer ordinal to exercise layer offsets!

    for (fmt, rms_limit, abs_limit) in [
        (KvFormat::Fp32, 1e-5_f64, 1e-4_f32),
        (KvFormat::Bf16, 1.5e-2_f64, 5e-2_f32),
        (KvFormat::Int8, 3.0e-2_f64, 1e-1_f32),
    ] {
        let layout = KvPoolLayout::new(fmt, 2, page_size, kheads, head_dim).unwrap();
        let pool = KvPagePool::new(&device, layout, 8).unwrap();
        let out_unsplit = device.buffer(tokens * qheads * head_dim * 4).unwrap();
        let out_gqa = device.buffer(tokens * qheads * head_dim * 4).unwrap();
        let out_split = device.buffer(qheads * head_dim * 4).unwrap();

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
                tokens,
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
                tokens,
                0,
            )
            .unwrap();
            encode_attention_paged(
                &enc,
                layout,
                attn_layer,
                attn_shape,
                &q_buf,
                pool.buffer(),
                &pt_buf,
                &out_unsplit,
            )
            .unwrap();
            encode_attention_gqa_paged(
                &enc,
                layout,
                attn_layer,
                attn_shape,
                &q_buf,
                pool.buffer(),
                &pt_buf,
                &out_gqa,
            )
            .unwrap();
            encode_attention_split_online_paged(
                &enc,
                layout,
                attn_layer,
                split_shape,
                &last_q,
                pool.buffer(),
                &pt_buf,
                &partial,
                &meta,
            )
            .unwrap();
            encode_attention_combine(&enc, split_shape, &partial, &meta, &out_split).unwrap();
            enc.finish().unwrap();
        }

        for (name, expected, actual) in [
            ("unsplit", &ref_unsplit_v, &out_unsplit.read_f32().unwrap()),
            ("gqa", &ref_gqa_v, &out_gqa.read_f32().unwrap()),
            ("split_online", &ref_split_v, &out_split.read_f32().unwrap()),
        ] {
            let (rms, max_abs) = rel_rms(expected, actual);
            assert!(
                rms <= rms_limit && max_abs <= abs_limit,
                "{fmt} {name} exceeded tolerance: rms={rms:.6} (limit {rms_limit}), max_abs={max_abs:.6} (limit {abs_limit})"
            );
        }
    }
}

#[test]
fn paged_mrope_k_matches_contiguous_fp32() {
    let device = open_paged_device();
    let tokens = 40usize;
    let kheads = 4usize;
    let head_dim = 256usize;
    let rotary_dim = 64usize;
    let page_size = 16usize;
    let theta = 10_000_000.0f32;

    let k_data = pseudo_random(404, tokens * kheads * head_dim);
    let positions: Vec<u32> = (0..tokens as u32)
        .flat_map(|t| [t, t % 5, (t * 3) % 7])
        .collect();
    let selector: Vec<u8> = (0..(rotary_dim / 2) as u8).map(|i| i % 3).collect();

    let k_buf = device.buffer_from_bytes(&f32_bytes(&k_data)).unwrap();
    let pos_buf = device.buffer_from_bytes(&u32_bytes(&positions)).unwrap();
    let sel_buf = device.buffer_from_bytes(&selector).unwrap();
    let ref_k = device.buffer(tokens * kheads * head_dim * 4).unwrap();

    {
        let enc = device.encode().unwrap();
        enc.bind(0, &k_buf);
        enc.bind(1, &pos_buf);
        enc.bind(2, &sel_buf);
        enc.bind(3, &ref_k);
        enc.set_u32x3(4, [kheads as u32, head_dim as u32, tokens as u32]);
        enc.set_u32x2(5, [rotary_dim as u32, 0]);
        enc.set_f32(6, theta);
        enc.dispatch(MROPE_K_KERNEL, tokens * kheads * head_dim, 1, 1)
            .unwrap();
        enc.finish().unwrap();
    }

    let ref_vals = ref_k.read_f32().unwrap();
    let layout = KvPoolLayout::new(KvFormat::Fp32, 1, page_size, kheads, head_dim).unwrap();
    let pool = KvPagePool::new(&device, layout, 4).unwrap();
    let p0 = pool.allocate().unwrap();
    let p1 = pool.allocate().unwrap();
    let p2 = pool.allocate().unwrap();
    let pt_buf = device
        .buffer_from_bytes(&u32_bytes(&[p2.slot_id(), p0.slot_id(), p1.slot_id()]))
        .unwrap();

    {
        let enc = device.encode().unwrap();
        encode_mrope_k_paged(
            &enc,
            layout,
            0,
            &k_buf,
            &pos_buf,
            &sel_buf,
            pool.buffer(),
            &pt_buf,
            tokens,
            0,
            rotary_dim,
            theta,
        )
        .unwrap();
        enc.finish().unwrap();
    }

    let pages = [&p2, &p0, &p1];
    for t in 0..tokens {
        let p = pages[t / page_size];
        let in_page = t % page_size;
        let bytes = p.as_bytes();
        let row_floats = kheads * head_dim;
        let start = in_page * row_floats * 4;
        for i in 0..row_floats {
            let off = start + i * 4;
            let got = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            let want = ref_vals[t * row_floats + i];
            assert!(
                (got - want).abs() <= 1e-6,
                "mrope mismatch at t={t} i={i}: got={got} want={want}"
            );
        }
    }
}

#[test]
fn paged_split_online_and_combine_cover_short_odd_and_2k_slices() {
    let device = open_paged_device();
    let qheads = 24usize;
    let kheads = 4usize;
    let head_dim = 256usize;
    let rotary_dim = 64usize;
    let page_size = 32usize;
    let max_tokens = 2048usize;
    let theta = 10_000_000.0f32;
    let scale = (head_dim as f32).powf(-0.5);

    let q_data = pseudo_random(707, qheads * head_dim);
    let k_data = pseudo_random(808, max_tokens * kheads * head_dim);
    let v_data = pseudo_random(909, max_tokens * kheads * head_dim);

    let q_buf = device.buffer_from_bytes(&f32_bytes(&q_data)).unwrap();
    let k_buf = device.buffer_from_bytes(&f32_bytes(&k_data)).unwrap();
    let v_buf = device.buffer_from_bytes(&f32_bytes(&v_data)).unwrap();

    let layout = KvPoolLayout::new(KvFormat::Bf16, 1, page_size, kheads, head_dim).unwrap();
    let pages = max_tokens / page_size;
    let pool = KvPagePool::new(&device, layout, pages).unwrap();
    let pt: Vec<u32> = (0..pages as u32).rev().collect();
    let pt_buf = device.buffer_from_bytes(&u32_bytes(&pt)).unwrap();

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
            max_tokens,
            0,
            rotary_dim,
            0,
            theta,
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
            max_tokens,
            0,
        )
        .unwrap();
        enc.finish().unwrap();
    }

    let partial = device.buffer(64 * qheads * head_dim * 4).unwrap();
    let meta = device.buffer(64 * qheads * 2 * 4).unwrap();
    let out_ref = device.buffer(qheads * head_dim * 4).unwrap();
    let out_split = device.buffer(qheads * head_dim * 4).unwrap();

    // Cover 1-slice, 2-slice (64), 3-slice (97, leaving sg=3 empty in 4-SG combine),
    // 5-slice (160, leaving sg=5..7 empty in 8-SG combine), and 64-slice (2048).
    for visible in [32usize, 64, 97, 160, 512, 2048] {
        let splits = attention_split_count(visible);
        let attn_shape =
            AttentionShape::new(1, qheads, head_dim, kheads, visible - 1, max_tokens, scale)
                .unwrap();
        let split_shape = AttentionSplitShape::new(
            1,
            qheads,
            head_dim,
            kheads,
            visible - 1,
            max_tokens,
            scale,
            splits,
        )
        .unwrap();

        let enc = device.encode().unwrap();
        encode_attention_paged(
            &enc,
            layout,
            0,
            attn_shape,
            &q_buf,
            pool.buffer(),
            &pt_buf,
            &out_ref,
        )
        .unwrap();
        encode_attention_split_online_paged(
            &enc,
            layout,
            0,
            split_shape,
            &q_buf,
            pool.buffer(),
            &pt_buf,
            &partial,
            &meta,
        )
        .unwrap();
        encode_attention_combine(&enc, split_shape, &partial, &meta, &out_split).unwrap();
        enc.finish().unwrap();

        let expected = out_ref.read_f32().unwrap();
        let actual = out_split.read_f32().unwrap();
        let (rms, max_abs) = rel_rms(&expected, &actual);
        println!(
            "paged split+combine bf16 visible={visible} splits={splits}: rel_rms={rms:.3e}, max_abs={max_abs:.3e}"
        );
        assert!(
            rms <= 1e-5 && max_abs <= 1e-5,
            "visible={visible} splits={splits} mismatch vs unsplit bf16: rms={rms:e}, max_abs={max_abs:e}"
        );
    }

    // All-empty `-INFINITY` meta produces exact 0.0f without NaNs.
    let neg_inf_meta: Vec<f32> = (0..(4 * qheads))
        .flat_map(|_| [f32::NEG_INFINITY, 0.0f32])
        .collect();
    let empty_meta = device.buffer_from_bytes(&f32_bytes(&neg_inf_meta)).unwrap();
    let dirty_out = device
        .buffer_from_bytes(&f32_bytes(&vec![42.0f32; qheads * head_dim]))
        .unwrap();
    let empty_shape =
        AttentionSplitShape::new(1, qheads, head_dim, kheads, 127, max_tokens, scale, 4).unwrap();
    let enc = device.encode().unwrap();
    encode_attention_combine(&enc, empty_shape, &partial, &empty_meta, &dirty_out).unwrap();
    enc.finish().unwrap();
    let zeros = dirty_out.read_f32().unwrap();
    assert!(
        zeros.iter().all(|&v| v == 0.0 && v.is_finite()),
        "empty -INFINITY meta must produce finite zeros"
    );
}
