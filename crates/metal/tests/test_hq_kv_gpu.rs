//! GPU parity and edge-case tests for `nn_hq_kv.metal` (Metal 3.1+ universal)
//! and `HqK4V3` paged KV cache operations.
//!
//! Run with `MTL_DEBUG_LAYER=1 cargo test -p metal --test test_hq_kv_gpu`.

use std::mem::size_of;

use metal::hq_kv::{
    encode_attention_paged_hqk4v3, encode_attention_paged_tree_hqk4v3,
    encode_attention_split_online_paged_hqk4v3, encode_cache_write_v_paged_hqk4v3,
    encode_cache_write_v_paged_strided_hqk4v3, encode_hq_inv_rot_mul_sigmoid_f32,
    encode_hq_inv_rot_out_f32, encode_hq_rot_q_f32, encode_kv_compact_tree_paged_hqk4v3,
    encode_mrope_k_paged_hqk4v3, encode_rope_k_paged_hqk4v3, encode_rope_k_paged_tree_hqk4v3,
    hq_haar_pairs_for_head, hq_rotate_forward, hq_rotate_inverse, hq_sign_words_for_head,
    HqCodebookTables, HqHostCodec, HQ_KV_KERNELS,
};
use metal::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};
use metal::nn::{
    align_hq_kv_tensor_split_offset, encode_attention_combine,
    encode_attn_decode_tensor_paged_split_hqk4v3,
    encode_attn_decode_tensor_paged_split_hqk4v3_stage_at,
    encode_attn_hqk4v3_tensor_split_combine_at_f32, encode_attn_hqk4v3_tensor_split_combine_f32,
    encode_attn_prefill_tensor_paged_split_hqk4v3,
    encode_attn_prefill_tensor_paged_split_tree_hqk4v3,
    encode_attn_prefill_tensor_paged_split_tree_hqk4v3_stage_at, hq_kv_tensor_prefill_base_tgs,
    hq_kv_tensor_split_plan, hq_kv_tensor_split_scratch_bytes, AttentionSplitShape, Device,
    HQ_KV_TENSOR_KERNELS,
};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn normal(&mut self) -> f32 {
        let u1 = (((self.next_u64() >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64));
        let u2 = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let r = (-2.0 * u1.ln()).sqrt();
        (r * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.normal() * scale).collect()
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn apply_rope_cpu(x: &[f32], rotary_dim: usize, pos: usize, theta: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    let half = rotary_dim / 2;
    for col in 0..half {
        let freq = (pos as f32) * theta.powf(-2.0 * (col as f32) / (rotary_dim as f32));
        let c = freq.cos();
        let s = freq.sin();
        out[col] = x[col] * c - x[col + half] * s;
        out[col + half] = x[col] * s + x[col + half] * c;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn decode_pool_head_rot(
    pool_bytes: &[u8],
    layout: KvPoolLayout,
    codec: &HqHostCodec,
    attn_layer: usize,
    phys: usize,
    in_page: usize,
    kvh: usize,
    is_v: bool,
) -> Vec<f32> {
    let slot_base = phys * layout.slot_bytes();
    let head_slot = in_page * layout.kv_heads + kvh;
    let mut out = vec![0.0f32; layout.head_dim];
    if !is_v {
        let kb = layout.format.k_row_bytes(layout.head_dim);
        let d_off = slot_base + layout.k_offset(attn_layer) as usize + head_slot * kb;
        let s_off = slot_base + layout.k_scale_offset(attn_layer) as usize + head_slot * 2;
        let sc = u16::from_le_bytes([pool_bytes[s_off], pool_bytes[s_off + 1]]);
        codec.decode_k4_rotated(&pool_bytes[d_off..d_off + kb], sc, &mut out);
    } else {
        let vb = layout.format.v_row_bytes(layout.head_dim);
        let d_off = slot_base + layout.v_offset(attn_layer) as usize + head_slot * vb;
        let s_off = slot_base + layout.v_scale_offset(attn_layer) as usize + head_slot * 2;
        let sc = u16::from_le_bytes([pool_bytes[s_off], pool_bytes[s_off + 1]]);
        codec.decode_v3_rotated(&pool_bytes[d_off..d_off + vb], sc, &mut out);
    }
    out
}

fn fill_pool_with_nan_sentinel(pool: &KvPagePool) {
    let total = pool.buffer().len();
    let mut nan_bytes = vec![0u8; total];
    for chunk in nan_bytes.as_chunks_mut::<2>().0 {
        *chunk = 0x7E00u16.to_le_bytes();
    }
    pool.buffer().clone().write_bytes(&nan_bytes).unwrap();
}

#[test]
fn hq_rot_and_inv_rot_mul_sigmoid_gpu_parity() {
    let Ok(device) = Device::open(HQ_KV_KERNELS) else {
        return;
    };
    let mut rng = Rng(0x000A_11CE_0001);
    for &(head_dim, num_q_heads, num_kv_heads) in &[(128usize, 8usize, 2usize), (256, 16, 4)] {
        let rows = 5;
        let attn_layers = 2;
        let attn_layer = 1;
        let tables = HqCodebookTables::new(&device, attn_layers, num_kv_heads, head_dim).unwrap();
        let stride = num_q_heads * head_dim;
        let q = rng.vec(rows * stride, 0.8);
        let gate = rng.vec(rows * stride, 1.2);

        let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
        let rot_buf = device.buffer(rows * stride * size_of::<f32>()).unwrap();
        let inv_buf = device.buffer(rows * stride * size_of::<f32>()).unwrap();
        let gate_buf = device.buffer_from_bytes(&f32_bytes(&gate)).unwrap();
        let gated_buf = device.buffer(rows * stride * size_of::<f32>()).unwrap();

        let enc = device.encode().unwrap();
        encode_hq_rot_q_f32(
            &enc,
            &tables,
            attn_layer,
            rows,
            num_q_heads,
            &q_buf,
            0,
            stride,
            &rot_buf,
            0,
            stride,
        )
        .unwrap();
        encode_hq_inv_rot_out_f32(
            &enc,
            &tables,
            attn_layer,
            rows,
            num_q_heads,
            &rot_buf,
            0,
            stride,
            &inv_buf,
            0,
            stride,
        )
        .unwrap();
        encode_hq_inv_rot_mul_sigmoid_f32(
            &enc,
            &tables,
            attn_layer,
            rows,
            num_q_heads,
            &rot_buf,
            0,
            stride,
            &gate_buf,
            0,
            stride,
            &gated_buf,
            0,
            stride,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_rot = rot_buf.read_f32().unwrap();
        let got_inv = inv_buf.read_f32().unwrap();
        let got_gated = gated_buf.read_f32().unwrap();

        let repeat = num_q_heads / num_kv_heads;
        let mut max_rot_err = 0.0f32;
        let mut max_inv_err = 0.0f32;
        let mut max_gated_err = 0.0f32;
        for r in 0..rows {
            for qh in 0..num_q_heads {
                let kvh = qh / repeat;
                let signs = hq_sign_words_for_head(attn_layer, kvh, head_dim);
                let haar = hq_haar_pairs_for_head(attn_layer, kvh, head_dim);
                let off = r * stride + qh * head_dim;
                let mut want_rot = vec![0.0f32; head_dim];
                let mut want_inv = vec![0.0f32; head_dim];
                hq_rotate_forward(&q[off..off + head_dim], &signs, &haar, &mut want_rot);
                hq_rotate_inverse(&want_rot, &signs, &haar, &mut want_inv);
                for d in 0..head_dim {
                    max_rot_err = max_rot_err.max((got_rot[off + d] - want_rot[d]).abs());
                    max_inv_err = max_inv_err.max((got_inv[off + d] - q[off + d]).abs());
                    let sig = 1.0f32 / (1.0f32 + (-gate[off + d]).exp());
                    let want_g = want_inv[d] * sig;
                    max_gated_err = max_gated_err.max((got_gated[off + d] - want_g).abs());
                }
            }
        }
        assert!(
            max_rot_err < 1e-5 && max_inv_err < 1e-5 && max_gated_err < 1e-5,
            "hd={head_dim}: rot={max_rot_err}, inv={max_inv_err}, gated={max_gated_err}"
        );
    }
}

#[test]
fn hq_paged_write_and_dense_split_attention_gpu_parity_with_nan_tail() {
    let mut kernels = HQ_KV_KERNELS.to_vec();
    kernels.push("attention_combine");
    let Ok(device) = Device::open(&kernels) else {
        return;
    };
    let codec = HqHostCodec::new();
    let mut rng = Rng(0xBEEF_4242);

    for &(head_dim, rotary_dim, num_q_heads, num_kv_heads) in
        &[(128usize, 128usize, 8usize, 2usize), (256, 64, 16, 4)]
    {
        let page_size = 32usize;
        let num_layers = 2usize;
        let attn_layer = 1usize;
        let seq_len = 77usize; // 2 full pages + 13 partial tokens (19 unused NaN tail slots!)
        let layout = KvPoolLayout::new(
            KvFormat::HqK4V3,
            num_layers,
            page_size,
            num_kv_heads,
            head_dim,
        )
        .unwrap();
        let pool = KvPagePool::new(&device, layout, 6).unwrap();
        // Fill entire pool with 0x7E00 NaN sentinel to prove unused tail slots are never read.
        fill_pool_with_nan_sentinel(&pool);

        let page_table = [4u32, 1, 5]; // shuffled non-contiguous physical pages
        let pt_buf = device.buffer_from_bytes(&u32_bytes(&page_table)).unwrap();
        let tables = HqCodebookTables::new(&device, num_layers, num_kv_heads, head_dim).unwrap();

        let k_raw = rng.vec(seq_len * num_kv_heads * head_dim, 0.7);
        let v_raw = rng.vec(seq_len * num_kv_heads * head_dim, 0.6);
        let k_buf = device.buffer_from_bytes(&f32_bytes(&k_raw)).unwrap();
        let v_buf = device.buffer_from_bytes(&f32_bytes(&v_raw)).unwrap();

        let theta = 10_000.0f32;
        let enc = device.encode().unwrap();
        encode_rope_k_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            attn_layer,
            &k_buf,
            0,
            num_kv_heads * head_dim,
            0,
            pool.buffer(),
            &pt_buf,
            seq_len,
            0,
            rotary_dim,
            0,
            theta,
            None,
        )
        .unwrap();
        encode_cache_write_v_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            attn_layer,
            &v_buf,
            0,
            pool.buffer(),
            &pt_buf,
            seq_len,
            0,
        )
        .unwrap();
        enc.finish().unwrap();

        // 1) Verify GPU-written pool bytes decode identically to CPU HqHostCodec reference.
        let pool_bytes = pool.buffer().read_bytes();
        let mut max_k_diff = 0.0f32;
        let mut max_v_diff = 0.0f32;
        for pos in [0usize, 17, 31, 32, 63, 76] {
            let phys = page_table[pos / page_size] as usize;
            let in_page = pos % page_size;
            for kvh in 0..num_kv_heads {
                let signs = hq_sign_words_for_head(attn_layer, kvh, head_dim);
                let haar = hq_haar_pairs_for_head(attn_layer, kvh, head_dim);
                let off = (pos * num_kv_heads + kvh) * head_dim;

                let k_rope = apply_rope_cpu(&k_raw[off..off + head_dim], rotary_dim, pos, theta);
                let mut k_rot = vec![0.0f32; head_dim];
                hq_rotate_forward(&k_rope, &signs, &haar, &mut k_rot);
                let mut k_codes = vec![0u8; head_dim / 2];
                let k_sc = codec.encode_k4_rotated(&k_rot, &mut k_codes);
                let mut want_k = vec![0.0f32; head_dim];
                codec.decode_k4_rotated(&k_codes, k_sc, &mut want_k);
                let got_k = decode_pool_head_rot(
                    &pool_bytes,
                    layout,
                    &codec,
                    attn_layer,
                    phys,
                    in_page,
                    kvh,
                    false,
                );

                let mut v_rot = vec![0.0f32; head_dim];
                hq_rotate_forward(&v_raw[off..off + head_dim], &signs, &haar, &mut v_rot);
                let mut v_packed = vec![0u8; layout.format.v_row_bytes(head_dim)];
                let v_sc = codec.encode_v3_rotated(&v_rot, &mut v_packed);
                let mut want_v = vec![0.0f32; head_dim];
                codec.decode_v3_rotated(&v_packed, v_sc, &mut want_v);
                let got_v = decode_pool_head_rot(
                    &pool_bytes,
                    layout,
                    &codec,
                    attn_layer,
                    phys,
                    in_page,
                    kvh,
                    true,
                );

                for d in 0..head_dim {
                    max_k_diff = max_k_diff.max((got_k[d] - want_k[d]).abs());
                    max_v_diff = max_v_diff.max((got_v[d] - want_v[d]).abs());
                }
            }
        }
        assert!(
            max_k_diff < 1e-2 && max_v_diff < 1e-2,
            "hd={head_dim} write parity diff: k={max_k_diff}, v={max_v_diff}"
        );

        // 2) Verify abort-predicated write skips when abort_flag != 0.
        let abort_on = device.buffer_from_bytes(&1u32.to_le_bytes()).unwrap();
        let before = pool.buffer().read_bytes();
        let enc = device.encode().unwrap();
        encode_rope_k_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            attn_layer,
            &k_buf,
            0,
            num_kv_heads * head_dim,
            0,
            pool.buffer(),
            &pt_buf,
            1,
            0,
            rotary_dim,
            0,
            theta,
            Some(&abort_on),
        )
        .unwrap();
        encode_cache_write_v_paged_strided_hqk4v3(
            &enc,
            layout,
            &tables,
            attn_layer,
            &v_buf,
            0,
            num_kv_heads * head_dim,
            0,
            pool.buffer(),
            &pt_buf,
            1,
            0,
            Some(&abort_on),
        )
        .unwrap();
        enc.finish().unwrap();
        assert_eq!(pool.buffer().read_bytes(), before);

        // 3) Verify attention_paged_hqk4v3 AND attention_split_online_paged_hqk4v3 (+ combine)
        //    against exact FP64 attention over the GPU-written HqK4V3 pool.
        let q_tokens = 3usize;
        let offset = seq_len - q_tokens;
        let q_raw = rng.vec(q_tokens * num_q_heads * head_dim, 0.5);
        let q_buf = device.buffer_from_bytes(&f32_bytes(&q_raw)).unwrap();
        let q_rot_buf = device
            .buffer(q_tokens * num_q_heads * head_dim * size_of::<f32>())
            .unwrap();
        let out_direct_buf = device
            .buffer(q_tokens * num_q_heads * head_dim * size_of::<f32>())
            .unwrap();
        let out_split_buf = device
            .buffer(q_tokens * num_q_heads * head_dim * size_of::<f32>())
            .unwrap();
        let splits = 4usize;
        let partial_buf = device
            .buffer(q_tokens * num_q_heads * splits * head_dim * size_of::<f32>())
            .unwrap();
        let meta_buf = device
            .buffer(q_tokens * num_q_heads * splits * 2 * size_of::<f32>())
            .unwrap();
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let enc = device.encode().unwrap();
        encode_hq_rot_q_f32(
            &enc,
            &tables,
            attn_layer,
            q_tokens,
            num_q_heads,
            &q_buf,
            0,
            num_q_heads * head_dim,
            &q_rot_buf,
            0,
            num_q_heads * head_dim,
        )
        .unwrap();
        encode_attention_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            attn_layer,
            q_tokens,
            num_q_heads,
            offset,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &out_direct_buf,
            0,
        )
        .unwrap();
        encode_attention_split_online_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            attn_layer,
            q_tokens,
            num_q_heads,
            offset,
            splits,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &partial_buf,
            &meta_buf,
        )
        .unwrap();
        let split_shape = AttentionSplitShape::new(
            q_tokens,
            num_q_heads,
            head_dim,
            num_kv_heads,
            offset,
            6 * page_size,
            scale,
            splits,
        )
        .unwrap();
        encode_attention_combine(&enc, split_shape, &partial_buf, &meta_buf, &out_split_buf)
            .unwrap();
        enc.finish().unwrap();

        let q_rot_host = q_rot_buf.read_f32().unwrap();
        let got_direct = out_direct_buf.read_f32().unwrap();
        let got_split = out_split_buf.read_f32().unwrap();

        let repeat = num_q_heads / num_kv_heads;
        let mut max_direct_err = 0.0f32;
        let mut max_split_err = 0.0f32;
        for t in 0..q_tokens {
            let visible = offset + t + 1;
            for qh in 0..num_q_heads {
                let kvh = qh / repeat;
                let qr = &q_rot_host
                    [(t * num_q_heads + qh) * head_dim..(t * num_q_heads + qh + 1) * head_dim];
                let mut logits = vec![0.0f64; visible];
                let mut mx = f64::NEG_INFINITY;
                for pos in 0..visible {
                    let phys = page_table[pos / page_size] as usize;
                    let in_page = pos % page_size;
                    let kr = decode_pool_head_rot(
                        &pool_bytes,
                        layout,
                        &codec,
                        attn_layer,
                        phys,
                        in_page,
                        kvh,
                        false,
                    );
                    let dot: f64 = qr
                        .iter()
                        .zip(kr.iter())
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    logits[pos] = dot * f64::from(scale);
                    mx = mx.max(logits[pos]);
                }
                let mut denom = 0.0f64;
                let mut acc = vec![0.0f64; head_dim];
                for pos in 0..visible {
                    let w = (logits[pos] - mx).exp();
                    denom += w;
                    let phys = page_table[pos / page_size] as usize;
                    let in_page = pos % page_size;
                    let vr = decode_pool_head_rot(
                        &pool_bytes,
                        layout,
                        &codec,
                        attn_layer,
                        phys,
                        in_page,
                        kvh,
                        true,
                    );
                    for d in 0..head_dim {
                        acc[d] += w * f64::from(vr[d]);
                    }
                }
                let off = (t * num_q_heads + qh) * head_dim;
                for d in 0..head_dim {
                    let want = (acc[d] / denom) as f32;
                    assert!(got_direct[off + d].is_finite());
                    assert!(got_split[off + d].is_finite());
                    max_direct_err = max_direct_err.max((got_direct[off + d] - want).abs());
                    max_split_err = max_split_err.max((got_split[off + d] - want).abs());
                }
            }
        }
        assert!(
            max_direct_err < 1e-4 && max_split_err < 1e-4,
            "hd={head_dim} attn parity failed: direct={max_direct_err}, split={max_split_err}"
        );
    }
}

#[test]
fn hq_tree_attention_mrope_and_compaction_gpu_parity() {
    let Ok(device) = Device::open(HQ_KV_KERNELS) else {
        return;
    };
    let codec = HqHostCodec::new();
    let mut rng = Rng(0x7EEE_9999);

    let head_dim = 256usize;
    let rotary_dim = 64usize;
    let num_q_heads = 8usize;
    let num_kv_heads = 2usize;
    let page_size = 32usize;
    let num_layers = 2usize;
    let layout = KvPoolLayout::new(
        KvFormat::HqK4V3,
        num_layers,
        page_size,
        num_kv_heads,
        head_dim,
    )
    .unwrap();
    let pool = KvPagePool::new(&device, layout, 4).unwrap();
    fill_pool_with_nan_sentinel(&pool);
    let page_table = [2u32, 0, 3, 1];
    let pt_buf = device.buffer_from_bytes(&u32_bytes(&page_table)).unwrap();
    let tables = HqCodebookTables::new(&device, num_layers, num_kv_heads, head_dim).unwrap();

    // Write prefix [0..35) via M-RoPE on layer 0 and scalar RoPE on layer 1 (spans page boundary 32!)
    let prefix = 35usize;
    let k_pre = rng.vec(prefix * num_kv_heads * head_dim, 0.7);
    let v_pre = rng.vec(prefix * num_kv_heads * head_dim, 0.6);
    let mut positions = Vec::with_capacity(prefix * 3);
    for p in 0..prefix {
        positions.extend_from_slice(&[p as u32, (p / 2) as u32, (p % 7) as u32]);
    }
    let selector: Vec<u8> = (0..rotary_dim / 2).map(|i| (i % 3) as u8).collect();

    let k_pre_buf = device.buffer_from_bytes(&f32_bytes(&k_pre)).unwrap();
    let v_pre_buf = device.buffer_from_bytes(&f32_bytes(&v_pre)).unwrap();
    let pos_buf = device.buffer_from_bytes(&u32_bytes(&positions)).unwrap();
    let sel_buf = device.buffer_from_bytes(&selector).unwrap();

    // Speculative tree: 5 nodes with branching mask:
    // 0 (root), 1 (child of 0), 2 (child of 0), 3 (child of 1), 4 (child of 2)
    let depths = [0u32, 1, 1, 2, 2];
    let anc_masks = [
        0b00001u32, // 0
        0b00011u32, // 0,1
        0b00101u32, // 0,2
        0b01011u32, // 0,1,3
        0b10101u32, // 0,2,4
    ];
    let tree_w = depths.len();
    let k_tree = rng.vec(tree_w * num_kv_heads * head_dim, 0.7);
    let v_tree = rng.vec(tree_w * num_kv_heads * head_dim, 0.6);
    let q_tree = rng.vec(tree_w * num_q_heads * head_dim, 0.5);
    let k_tree_buf = device.buffer_from_bytes(&f32_bytes(&k_tree)).unwrap();
    let v_tree_buf = device.buffer_from_bytes(&f32_bytes(&v_tree)).unwrap();
    let q_tree_buf = device.buffer_from_bytes(&f32_bytes(&q_tree)).unwrap();
    let out_tree_buf = device
        .buffer(tree_w * num_q_heads * head_dim * size_of::<f32>())
        .unwrap();

    let enc = device.encode().unwrap();
    encode_mrope_k_paged_hqk4v3(
        &enc,
        layout,
        &tables,
        0,
        &k_pre_buf,
        &pos_buf,
        &sel_buf,
        pool.buffer(),
        &pt_buf,
        prefix,
        0,
        rotary_dim,
        10_000.0,
    )
    .unwrap();
    encode_cache_write_v_paged_hqk4v3(
        &enc,
        layout,
        &tables,
        0,
        &v_pre_buf,
        0,
        pool.buffer(),
        &pt_buf,
        prefix,
        0,
    )
    .unwrap();
    encode_rope_k_paged_hqk4v3(
        &enc,
        layout,
        &tables,
        1,
        &k_pre_buf,
        0,
        num_kv_heads * head_dim,
        0,
        pool.buffer(),
        &pt_buf,
        prefix,
        0,
        rotary_dim,
        0,
        10_000.0,
        None,
    )
    .unwrap();
    encode_cache_write_v_paged_hqk4v3(
        &enc,
        layout,
        &tables,
        1,
        &v_pre_buf,
        0,
        pool.buffer(),
        &pt_buf,
        prefix,
        0,
    )
    .unwrap();

    for l in 0..num_layers {
        encode_rope_k_paged_tree_hqk4v3(
            &enc,
            layout,
            &tables,
            l,
            &k_tree_buf,
            0,
            pool.buffer(),
            &pt_buf,
            prefix,
            rotary_dim,
            prefix,
            10_000.0,
            &depths,
        )
        .unwrap();
        encode_cache_write_v_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            l,
            &v_tree_buf,
            0,
            pool.buffer(),
            &pt_buf,
            tree_w,
            prefix,
        )
        .unwrap();
    }

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    encode_attention_paged_tree_hqk4v3(
        &enc,
        layout,
        &tables,
        0,
        num_q_heads,
        prefix,
        scale,
        &anc_masks,
        &q_tree_buf,
        0,
        pool.buffer(),
        &pt_buf,
        &out_tree_buf,
        0,
    )
    .unwrap();
    enc.finish().unwrap();

    let pool_before_compact = pool.buffer().read_bytes();
    let got_tree = out_tree_buf.read_f32().unwrap();
    let repeat = num_q_heads / num_kv_heads;
    let mut max_tree_err = 0.0f32;
    for t in 0..tree_w {
        for qh in 0..num_q_heads {
            let kvh = qh / repeat;
            let qr =
                &q_tree[(t * num_q_heads + qh) * head_dim..(t * num_q_heads + qh + 1) * head_dim];
            let mut visible_pos: Vec<usize> = (0..prefix).collect();
            for s in 0..tree_w {
                if ((anc_masks[t] >> s) & 1) != 0 {
                    visible_pos.push(prefix + s);
                }
            }
            let mut logits = Vec::with_capacity(visible_pos.len());
            let mut mx = f64::NEG_INFINITY;
            for &pos in &visible_pos {
                let phys = page_table[pos / page_size] as usize;
                let in_page = pos % page_size;
                let kr = decode_pool_head_rot(
                    &pool_before_compact,
                    layout,
                    &codec,
                    0,
                    phys,
                    in_page,
                    kvh,
                    false,
                );
                let dot: f64 = qr
                    .iter()
                    .zip(kr.iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let l = dot * f64::from(scale);
                mx = mx.max(l);
                logits.push(l);
            }
            let mut denom = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];
            for (i, &pos) in visible_pos.iter().enumerate() {
                let w = (logits[i] - mx).exp();
                denom += w;
                let phys = page_table[pos / page_size] as usize;
                let in_page = pos % page_size;
                let vr = decode_pool_head_rot(
                    &pool_before_compact,
                    layout,
                    &codec,
                    0,
                    phys,
                    in_page,
                    kvh,
                    true,
                );
                for d in 0..head_dim {
                    acc[d] += w * f64::from(vr[d]);
                }
            }
            let off = (t * num_q_heads + qh) * head_dim;
            for d in 0..head_dim {
                let want = (acc[d] / denom) as f32;
                assert!(got_tree[off + d].is_finite());
                max_tree_err = max_tree_err.max((got_tree[off + d] - want).abs());
            }
        }
    }
    assert!(
        max_tree_err < 1e-4,
        "tree attention parity failed: {max_tree_err}"
    );

    // Negative controls: compaction must reject non-zero root or non-ascending row lists.
    {
        let enc_err = device.encode().unwrap();
        for invalid in [&[1usize][..], &[0, 3, 1][..], &[0, 2, 2][..]] {
            assert!(
                encode_kv_compact_tree_paged_hqk4v3(
                    &enc_err,
                    layout,
                    pool.buffer(),
                    &pt_buf,
                    prefix,
                    invalid,
                )
                .is_err(),
                "expected error for invalid accepted_rows={invalid:?}"
            );
        }
        let _ = enc_err.finish();
    }

    // Compact accepted branch [0, 2, 4] -> positions [prefix+0, prefix+1, prefix+2] across BOTH layers.
    let accepted = [0usize, 2, 4];
    let enc = device.encode().unwrap();
    encode_kv_compact_tree_paged_hqk4v3(&enc, layout, pool.buffer(), &pt_buf, prefix, &accepted)
        .unwrap();
    enc.finish().unwrap();

    let pool_after = pool.buffer().read_bytes();
    for l in 0..num_layers {
        for (dst_i, &src_row) in accepted.iter().enumerate() {
            let src_pos = prefix + src_row;
            let dst_pos = prefix + dst_i;
            for kvh in 0..num_kv_heads {
                for is_v in [false, true] {
                    let want = decode_pool_head_rot(
                        &pool_before_compact,
                        layout,
                        &codec,
                        l,
                        page_table[src_pos / page_size] as usize,
                        src_pos % page_size,
                        kvh,
                        is_v,
                    );
                    let got = decode_pool_head_rot(
                        &pool_after,
                        layout,
                        &codec,
                        l,
                        page_table[dst_pos / page_size] as usize,
                        dst_pos % page_size,
                        kvh,
                        is_v,
                    );
                    assert_eq!(
                        got, want,
                        "compaction mismatch layer={l} dst_i={dst_i} is_v={is_v}"
                    );
                }
            }
        }
    }
}

#[test]
fn hq_tensor_apple10_decode_prefill_tree_and_pso_bounds() {
    let mut kernels = HQ_KV_KERNELS.to_vec();
    kernels.extend_from_slice(HQ_KV_TENSOR_KERNELS);
    let Ok(device) = Device::open(&kernels) else {
        return;
    };
    if !device.supports_hq_kv_tensor() {
        return;
    }

    for &k in HQ_KV_TENSOR_KERNELS {
        let max_t = device
            .max_threads_per_threadgroup(k)
            .expect("PSO must exist for HQ_KV_TENSOR_KERNELS");
        eprintln!("Apple10 HqK4V3 PSO {k}: max_threads_per_threadgroup={max_t}");
        assert!(
            max_t >= 256,
            "Apple10 HqK4V3 kernel {k} max_threads_per_threadgroup={max_t} < 256"
        );
    }

    let mut rng = Rng(0x1010_BEEF_CAFE);
    for &(head_dim, rotary_dim, num_q_heads, num_kv_heads) in &[
        (128usize, 128usize, 2usize, 2usize),
        (128, 128, 8, 2),
        (128, 128, 32, 2),
        (256, 64, 2, 2),
        (256, 64, 12, 2),
        (256, 64, 16, 2),
    ] {
        let page_size = 32usize;
        let num_layers = 1usize;
        let prefix = 149usize;
        let prefill_tokens = 53usize;
        let total_seq = prefix + prefill_tokens;
        let layout = KvPoolLayout::new(
            KvFormat::HqK4V3,
            num_layers,
            page_size,
            num_kv_heads,
            head_dim,
        )
        .unwrap();
        let pool = KvPagePool::new(&device, layout, 8).unwrap();
        fill_pool_with_nan_sentinel(&pool);
        let page_table = [6u32, 2, 7, 0, 4, 1, 5, 3];
        let pt_buf = device.buffer_from_bytes(&u32_bytes(&page_table)).unwrap();
        let tables = HqCodebookTables::new(&device, num_layers, num_kv_heads, head_dim).unwrap();

        let k_raw = rng.vec(total_seq * num_kv_heads * head_dim, 0.7);
        let v_raw = rng.vec(total_seq * num_kv_heads * head_dim, 0.6);
        let q_all = rng.vec(prefill_tokens * num_q_heads * head_dim, 0.5);
        let k_buf = device.buffer_from_bytes(&f32_bytes(&k_raw)).unwrap();
        let v_buf = device.buffer_from_bytes(&f32_bytes(&v_raw)).unwrap();
        let q_buf = device.buffer_from_bytes(&f32_bytes(&q_all)).unwrap();
        let q_rot_buf = device
            .buffer(prefill_tokens * num_q_heads * head_dim * size_of::<f32>())
            .unwrap();
        let stride = num_q_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let enc = device.encode().unwrap();
        assert!(enc.supports_hq_kv_tensor());
        encode_rope_k_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            &k_buf,
            0,
            num_kv_heads * head_dim,
            0,
            pool.buffer(),
            &pt_buf,
            total_seq,
            0,
            rotary_dim,
            0,
            10_000.0,
            None,
        )
        .unwrap();
        encode_cache_write_v_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            &v_buf,
            0,
            pool.buffer(),
            &pt_buf,
            total_seq,
            0,
        )
        .unwrap();
        encode_hq_rot_q_f32(
            &enc,
            &tables,
            0,
            prefill_tokens,
            num_q_heads,
            &q_buf,
            0,
            stride,
            &q_rot_buf,
            0,
            stride,
        )
        .unwrap();

        let ref_out_buf = device
            .buffer(prefill_tokens * stride * size_of::<f32>())
            .unwrap();
        encode_attention_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            prefill_tokens,
            num_q_heads,
            prefix,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &ref_out_buf,
            0,
        )
        .unwrap();

        let dec_tokens = 3usize;
        let dec_direct_buf = device
            .buffer(dec_tokens * stride * size_of::<f32>())
            .unwrap();
        let dec_split_buf = device
            .buffer(dec_tokens * stride * size_of::<f32>())
            .unwrap();
        let (p_bytes, s_bytes) =
            hq_kv_tensor_split_scratch_bytes(dec_tokens, num_q_heads, head_dim, 3).unwrap();
        let dec_part = device.buffer(p_bytes).unwrap();
        let dec_stats = device.buffer(s_bytes).unwrap();
        encode_attn_decode_tensor_paged_split_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            dec_tokens,
            num_q_heads,
            stride,
            stride,
            prefix,
            1,
            256,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &dec_direct_buf,
            0,
            None,
        )
        .unwrap();
        encode_attn_decode_tensor_paged_split_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            dec_tokens,
            num_q_heads,
            stride,
            stride,
            prefix,
            3,
            64,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &dec_part,
            0,
            Some(&dec_stats),
        )
        .unwrap();
        encode_attn_hqk4v3_tensor_split_combine_f32(
            &enc,
            num_q_heads,
            dec_tokens,
            head_dim,
            3,
            stride,
            &dec_part,
            &dec_stats,
            &dec_split_buf,
            0,
        )
        .unwrap();

        let pre_direct_buf = device
            .buffer(prefill_tokens * stride * size_of::<f32>())
            .unwrap();
        let pre_split_buf = device
            .buffer(prefill_tokens * stride * size_of::<f32>())
            .unwrap();
        let (pp_bytes, ps_bytes) =
            hq_kv_tensor_split_scratch_bytes(prefill_tokens, num_q_heads, head_dim, 4).unwrap();
        let pre_part = device.buffer(pp_bytes).unwrap();
        let pre_stats = device.buffer(ps_bytes).unwrap();
        encode_attn_prefill_tensor_paged_split_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            prefill_tokens,
            num_q_heads,
            stride,
            stride,
            prefix,
            1,
            256,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &pre_direct_buf,
            0,
            None,
        )
        .unwrap();
        encode_attn_prefill_tensor_paged_split_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            prefill_tokens,
            num_q_heads,
            stride,
            stride,
            prefix,
            4,
            64,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &pre_part,
            0,
            Some(&pre_stats),
        )
        .unwrap();
        encode_attn_hqk4v3_tensor_split_combine_f32(
            &enc,
            num_q_heads,
            prefill_tokens,
            head_dim,
            4,
            stride,
            &pre_part,
            &pre_stats,
            &pre_split_buf,
            0,
        )
        .unwrap();

        let anc_masks = [
            0b0_0000_0001u32,
            0b0_0000_0011,
            0b0_0000_0101,
            0b0_0000_1011,
            0b0_0001_0101,
            0b0_0010_1011,
            0b0_0101_0101,
            0b0_1000_1011,
            0b1_0001_0101,
        ];
        let tw = anc_masks.len();
        let tree_ref_buf = device.buffer(tw * stride * size_of::<f32>()).unwrap();
        let tree_tensor_buf = device.buffer(tw * stride * size_of::<f32>()).unwrap();
        let (tp_bytes, ts_bytes) =
            hq_kv_tensor_split_scratch_bytes(tw, num_q_heads, head_dim, 3).unwrap();
        let tree_part = device.buffer(tp_bytes).unwrap();
        let tree_stats = device.buffer(ts_bytes).unwrap();
        encode_attention_paged_tree_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            num_q_heads,
            prefix,
            scale,
            &anc_masks,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &tree_ref_buf,
            0,
        )
        .unwrap();
        encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            num_q_heads,
            stride,
            stride,
            prefix,
            3,
            64,
            scale,
            &anc_masks,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &tree_part,
            0,
            Some(&tree_stats),
        )
        .unwrap();
        encode_attn_hqk4v3_tensor_split_combine_f32(
            &enc,
            num_q_heads,
            tw,
            head_dim,
            3,
            stride,
            &tree_part,
            &tree_stats,
            &tree_tensor_buf,
            0,
        )
        .unwrap();

        enc.finish().unwrap();

        let ref_out = ref_out_buf.read_f32().unwrap();
        let dec_direct = dec_direct_buf.read_f32().unwrap();
        let dec_split = dec_split_buf.read_f32().unwrap();
        let pre_direct = pre_direct_buf.read_f32().unwrap();
        let pre_split = pre_split_buf.read_f32().unwrap();
        let tree_ref = tree_ref_buf.read_f32().unwrap();
        let tree_tensor = tree_tensor_buf.read_f32().unwrap();

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).fold(0.0f32, |m, (&x, &y)| {
                assert!(x.is_finite() && y.is_finite());
                m.max((x - y).abs())
            })
        };
        let d_dec1 = max_diff(&dec_direct, &ref_out[..dec_tokens * stride]);
        let d_decs = max_diff(&dec_split, &ref_out[..dec_tokens * stride]);
        let d_pre1 = max_diff(&pre_direct, &ref_out);
        let d_pres = max_diff(&pre_split, &ref_out);
        let d_tree = max_diff(&tree_tensor, &tree_ref);
        eprintln!(
            "Apple10 HqK4V3 parity (hd={head_dim}, qH={num_q_heads}, kvH={num_kv_heads}): \
             dec1={d_dec1:.5}, decs={d_decs:.5}, pre1={d_pre1:.5}, pres={d_pres:.5}, tree={d_tree:.5}"
        );
        assert!(
            d_dec1 < 5e-3 && d_decs < 5e-3 && d_pre1 < 5e-3 && d_pres < 5e-3 && d_tree < 5e-3,
            "Apple10 HqK4V3 parity failed: dec1={d_dec1}, decs={d_decs}, pre1={d_pre1}, pres={d_pres}, tree={d_tree}"
        );

        // Negative controls: reject num_splits > 64 and split_keys == 0 rather than clamping.
        let enc_err = device.encode().unwrap();
        assert!(encode_attn_decode_tensor_paged_split_hqk4v3(
            &enc_err,
            layout,
            &tables,
            0,
            1,
            num_q_heads,
            stride,
            stride,
            prefix,
            65,
            64,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &dec_part,
            0,
            Some(&dec_stats),
        )
        .is_err());
        assert!(encode_attn_decode_tensor_paged_split_hqk4v3(
            &enc_err,
            layout,
            &tables,
            0,
            1,
            num_q_heads,
            stride,
            stride,
            prefix,
            2,
            0,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &dec_part,
            0,
            Some(&dec_stats),
        )
        .is_err());
        assert!(encode_attn_hqk4v3_tensor_split_combine_f32(
            &enc_err,
            num_q_heads,
            1,
            head_dim,
            65,
            stride,
            &dec_part,
            &dec_stats,
            &dec_split_buf,
            0,
        )
        .is_err());
        let _ = enc_err.finish();
    }
}

#[test]
fn hq_tensor_apple10_overlapped_multilane_stage_combine_parity() {
    let mut kernels = HQ_KV_KERNELS.to_vec();
    kernels.extend_from_slice(HQ_KV_TENSOR_KERNELS);
    let Ok(device) = Device::open(&kernels) else {
        return;
    };
    if !device.supports_hq_kv_tensor() {
        return;
    }

    let mut rng = Rng(0x0AFE_2026_4444);
    for &(head_dim, rotary_dim, num_q_heads, num_kv_heads) in
        &[(128usize, 128usize, 16usize, 2usize), (256, 64, 16, 2)]
    {
        let page_size = 32usize;
        let num_layers = 1usize;
        let stride = num_q_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let layout = KvPoolLayout::new(
            KvFormat::HqK4V3,
            num_layers,
            page_size,
            num_kv_heads,
            head_dim,
        )
        .unwrap();
        let tables = HqCodebookTables::new(&device, num_layers, num_kv_heads, head_dim).unwrap();

        // Heterogeneous 4-lane batch: w=1 decode (ns>1), w=4 tree (ns=1), w=7 tree (ns>1), w=11 tree (ns>1).
        let lane_specs: [(usize, &[u32]); 4] = [
            (180, &[0b1]),
            (40, &[0b0001, 0b0011, 0b0101, 0b1011]),
            (
                155,
                &[
                    0b000_0001, 0b000_0011, 0b000_0101, 0b000_1011, 0b001_0101, 0b010_1011,
                    0b101_0101,
                ],
            ),
            (
                205,
                &[
                    0b000_0000_0001,
                    0b000_0000_0011,
                    0b000_0000_0101,
                    0b000_0000_1011,
                    0b000_0001_0101,
                    0b000_0010_1011,
                    0b000_0101_0101,
                    0b000_1000_1011,
                    0b001_0001_0101,
                    0b010_0010_1011,
                    0b100_0101_0101,
                ],
            ),
        ];

        let pages_per_lane = 8usize;
        let total_pages = lane_specs.len() * pages_per_lane;
        let pool = KvPagePool::new(&device, layout, total_pages).unwrap();
        fill_pool_with_nan_sentinel(&pool);

        // Assign distinct shuffled physical pages to each lane.
        let mut pt_bufs = Vec::with_capacity(lane_specs.len());
        let mut row_offsets = Vec::with_capacity(lane_specs.len());
        let mut total_rows = 0usize;
        for (l, &(start_pos, masks)) in lane_specs.iter().enumerate() {
            let w = masks.len();
            row_offsets.push(total_rows);
            total_rows += w;
            let seq_len = start_pos + w;
            assert!(seq_len <= pages_per_lane * page_size);
            let mut pt = Vec::with_capacity(pages_per_lane);
            for p in 0..pages_per_lane {
                pt.push((l * pages_per_lane + ((p * 5 + 3) % pages_per_lane)) as u32);
            }
            let pt_buf = device.buffer_from_bytes(&u32_bytes(&pt)).unwrap();

            let k_raw = rng.vec(seq_len * num_kv_heads * head_dim, 0.7);
            let v_raw = rng.vec(seq_len * num_kv_heads * head_dim, 0.6);
            let k_buf = device.buffer_from_bytes(&f32_bytes(&k_raw)).unwrap();
            let v_buf = device.buffer_from_bytes(&f32_bytes(&v_raw)).unwrap();

            let enc = device.encode().unwrap();
            encode_rope_k_paged_hqk4v3(
                &enc,
                layout,
                &tables,
                0,
                &k_buf,
                0,
                num_kv_heads * head_dim,
                0,
                pool.buffer(),
                &pt_buf,
                seq_len,
                0,
                rotary_dim,
                0,
                10_000.0,
                None,
            )
            .unwrap();
            encode_cache_write_v_paged_hqk4v3(
                &enc,
                layout,
                &tables,
                0,
                &v_buf,
                0,
                pool.buffer(),
                &pt_buf,
                seq_len,
                0,
            )
            .unwrap();
            enc.finish().unwrap();
            pt_bufs.push(pt_buf);
        }

        let q_raw = rng.vec(total_rows * stride, 0.5);
        let q_buf = device.buffer_from_bytes(&f32_bytes(&q_raw)).unwrap();
        let q_rot_buf = device
            .buffer(total_rows * stride * size_of::<f32>())
            .unwrap();
        let out_overlapped_buf = device
            .buffer(total_rows * stride * size_of::<f32>())
            .unwrap();
        let out_ref_buf = device
            .buffer(total_rows * stride * size_of::<f32>())
            .unwrap();

        let group_size = num_q_heads / num_kv_heads;
        let decode_base_tgs = num_kv_heads * group_size.div_ceil(16);
        let mut plans = Vec::with_capacity(lane_specs.len());
        let mut p_total = 0usize;
        let mut s_total = 0usize;
        for &(start_pos, masks) in &lane_specs {
            let w = masks.len();
            let base_tgs = if w == 1 {
                decode_base_tgs
            } else {
                hq_kv_tensor_prefill_base_tgs(w, num_q_heads, num_kv_heads, head_dim)
            };
            let (ns, sk) = hq_kv_tensor_split_plan(base_tgs, start_pos + w);
            let (po, so) = if ns > 1 {
                let (pb, sb) =
                    hq_kv_tensor_split_scratch_bytes(w, num_q_heads, head_dim, ns).unwrap();
                let po = p_total;
                let so = s_total;
                p_total += align_hq_kv_tensor_split_offset(pb);
                s_total += align_hq_kv_tensor_split_offset(sb);
                (po, so)
            } else {
                (0, 0)
            };
            plans.push((ns, sk, po, so));
        }
        assert!(p_total > 0 && s_total > 0);
        let shared_part = device.buffer(p_total).unwrap();
        let shared_stats = device.buffer(s_total).unwrap();

        // Negative controls: reject misaligned offsets (128 and 4) on _stage_at and _combine_at.
        {
            let enc_err = device.encode().unwrap();
            for bad_off in [128usize, 4usize] {
                assert!(encode_attn_decode_tensor_paged_split_hqk4v3_stage_at(
                    &enc_err,
                    layout,
                    &tables,
                    0,
                    1,
                    num_q_heads,
                    stride,
                    stride,
                    lane_specs[0].0,
                    3,
                    64,
                    scale,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_bufs[0],
                    &shared_part,
                    bad_off,
                    Some(&shared_stats),
                    0,
                )
                .is_err());
                assert!(encode_attn_decode_tensor_paged_split_hqk4v3_stage_at(
                    &enc_err,
                    layout,
                    &tables,
                    0,
                    1,
                    num_q_heads,
                    stride,
                    stride,
                    lane_specs[0].0,
                    3,
                    64,
                    scale,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_bufs[0],
                    &shared_part,
                    0,
                    Some(&shared_stats),
                    bad_off,
                )
                .is_err());
                assert!(encode_attn_prefill_tensor_paged_split_tree_hqk4v3_stage_at(
                    &enc_err,
                    layout,
                    &tables,
                    0,
                    num_q_heads,
                    stride,
                    stride,
                    lane_specs[2].0,
                    3,
                    64,
                    scale,
                    lane_specs[2].1,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_bufs[2],
                    &shared_part,
                    bad_off,
                    Some(&shared_stats),
                    0,
                )
                .is_err());
                assert!(encode_attn_prefill_tensor_paged_split_tree_hqk4v3_stage_at(
                    &enc_err,
                    layout,
                    &tables,
                    0,
                    num_q_heads,
                    stride,
                    stride,
                    lane_specs[2].0,
                    3,
                    64,
                    scale,
                    lane_specs[2].1,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_bufs[2],
                    &shared_part,
                    0,
                    Some(&shared_stats),
                    bad_off,
                )
                .is_err());
                assert!(encode_attn_hqk4v3_tensor_split_combine_at_f32(
                    &enc_err,
                    num_q_heads,
                    1,
                    head_dim,
                    3,
                    stride,
                    &shared_part,
                    bad_off,
                    &shared_stats,
                    0,
                    &out_overlapped_buf,
                    0,
                )
                .is_err());
                assert!(encode_attn_hqk4v3_tensor_split_combine_at_f32(
                    &enc_err,
                    num_q_heads,
                    1,
                    head_dim,
                    3,
                    stride,
                    &shared_part,
                    0,
                    &shared_stats,
                    bad_off,
                    &out_overlapped_buf,
                    0,
                )
                .is_err());
            }
            let _ = enc_err.finish();
        }

        // Run overlapped stage wave + combine wave into one shared contiguous scratch buffer.
        let enc = device.encode().unwrap();
        encode_hq_rot_q_f32(
            &enc,
            &tables,
            0,
            total_rows,
            num_q_heads,
            &q_buf,
            0,
            stride,
            &q_rot_buf,
            0,
            stride,
        )
        .unwrap();
        for (l, (&(start_pos, masks), &(ns, sk, po, so))) in
            lane_specs.iter().zip(plans.iter()).enumerate()
        {
            let q_off = row_offsets[l] * stride * size_of::<f32>();
            let (out_buf, out_off, stats_opt, stats_off) = if ns == 1 {
                (&out_overlapped_buf, q_off, None, 0)
            } else {
                (&shared_part, po, Some(&shared_stats), so)
            };
            if masks.len() == 1 {
                encode_attn_decode_tensor_paged_split_hqk4v3_stage_at(
                    &enc,
                    layout,
                    &tables,
                    0,
                    1,
                    num_q_heads,
                    stride,
                    stride,
                    start_pos,
                    ns,
                    sk,
                    scale,
                    &q_rot_buf,
                    q_off,
                    pool.buffer(),
                    &pt_bufs[l],
                    out_buf,
                    out_off,
                    stats_opt,
                    stats_off,
                )
                .unwrap();
            } else {
                encode_attn_prefill_tensor_paged_split_tree_hqk4v3_stage_at(
                    &enc,
                    layout,
                    &tables,
                    0,
                    num_q_heads,
                    stride,
                    stride,
                    start_pos,
                    ns,
                    sk,
                    scale,
                    masks,
                    &q_rot_buf,
                    q_off,
                    pool.buffer(),
                    &pt_bufs[l],
                    out_buf,
                    out_off,
                    stats_opt,
                    stats_off,
                )
                .unwrap();
            }
        }
        for (l, (&(_, masks), &(ns, _sk, po, so))) in
            lane_specs.iter().zip(plans.iter()).enumerate()
        {
            if ns <= 1 {
                continue;
            }
            encode_attn_hqk4v3_tensor_split_combine_at_f32(
                &enc,
                num_q_heads,
                masks.len(),
                head_dim,
                ns,
                stride,
                &shared_part,
                po,
                &shared_stats,
                so,
                &out_overlapped_buf,
                row_offsets[l] * stride * size_of::<f32>(),
            )
            .unwrap();
        }
        enc.finish().unwrap();

        // Independent c=1 reference calls into isolated scratch buffers.
        for (l, (&(start_pos, masks), &(ns, sk, _, _))) in
            lane_specs.iter().zip(plans.iter()).enumerate()
        {
            let w = masks.len();
            let q_off = row_offsets[l] * stride * size_of::<f32>();
            let (pb, sb) =
                hq_kv_tensor_split_scratch_bytes(w, num_q_heads, head_dim, ns.max(1)).unwrap();
            let iso_part = device.buffer(pb.max(256)).unwrap();
            let iso_stats = device.buffer(sb.max(256)).unwrap();
            let enc = device.encode().unwrap();
            if w == 1 {
                if ns == 1 {
                    encode_attn_decode_tensor_paged_split_hqk4v3(
                        &enc,
                        layout,
                        &tables,
                        0,
                        1,
                        num_q_heads,
                        stride,
                        stride,
                        start_pos,
                        1,
                        sk,
                        scale,
                        &q_rot_buf,
                        q_off,
                        pool.buffer(),
                        &pt_bufs[l],
                        &out_ref_buf,
                        q_off,
                        None,
                    )
                    .unwrap();
                } else {
                    encode_attn_decode_tensor_paged_split_hqk4v3(
                        &enc,
                        layout,
                        &tables,
                        0,
                        1,
                        num_q_heads,
                        stride,
                        stride,
                        start_pos,
                        ns,
                        sk,
                        scale,
                        &q_rot_buf,
                        q_off,
                        pool.buffer(),
                        &pt_bufs[l],
                        &iso_part,
                        0,
                        Some(&iso_stats),
                    )
                    .unwrap();
                    encode_attn_hqk4v3_tensor_split_combine_f32(
                        &enc,
                        num_q_heads,
                        1,
                        head_dim,
                        ns,
                        stride,
                        &iso_part,
                        &iso_stats,
                        &out_ref_buf,
                        q_off,
                    )
                    .unwrap();
                }
            } else if ns == 1 {
                encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
                    &enc,
                    layout,
                    &tables,
                    0,
                    num_q_heads,
                    stride,
                    stride,
                    start_pos,
                    1,
                    sk,
                    scale,
                    masks,
                    &q_rot_buf,
                    q_off,
                    pool.buffer(),
                    &pt_bufs[l],
                    &out_ref_buf,
                    q_off,
                    None,
                )
                .unwrap();
            } else {
                encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
                    &enc,
                    layout,
                    &tables,
                    0,
                    num_q_heads,
                    stride,
                    stride,
                    start_pos,
                    ns,
                    sk,
                    scale,
                    masks,
                    &q_rot_buf,
                    q_off,
                    pool.buffer(),
                    &pt_bufs[l],
                    &iso_part,
                    0,
                    Some(&iso_stats),
                )
                .unwrap();
                encode_attn_hqk4v3_tensor_split_combine_f32(
                    &enc,
                    num_q_heads,
                    w,
                    head_dim,
                    ns,
                    stride,
                    &iso_part,
                    &iso_stats,
                    &out_ref_buf,
                    q_off,
                )
                .unwrap();
            }
            enc.finish().unwrap();
        }

        let got = out_overlapped_buf.read_f32().unwrap();
        let want = out_ref_buf.read_f32().unwrap();
        let max_err = got.iter().zip(want.iter()).fold(0.0f32, |m, (&a, &b)| {
            assert!(a.is_finite() && b.is_finite());
            m.max((a - b).abs())
        });
        assert!(
            max_err < 1e-6,
            "hd={head_dim} overlapped multi-lane stage_at/combine_at mismatch: max_err={max_err}"
        );
    }
}

#[test]
#[ignore]
fn bench_hq_kv_vs_bf16_int8() {
    use metal::kv_pool::{
        encode_attention_split_online_paged, encode_cache_write_v_paged, encode_rope_k_paged,
        PAGED_KV_KERNELS,
    };
    use metal::nn::hq_kv_tensor_split_plan;
    use std::time::Instant;

    let mut kernels = HQ_KV_KERNELS.to_vec();
    kernels.extend_from_slice(HQ_KV_TENSOR_KERNELS);
    kernels.extend_from_slice(PAGED_KV_KERNELS);
    kernels.push("attention_combine");
    let device = Device::open(&kernels).expect("open device");
    let has_tensor = device.supports_hq_kv_tensor();
    eprintln!(
        "=== HqK4V3 Decode Attention Microbenchmark on {} (tensor={has_tensor}) ===",
        device.name()
    );

    let mut rng = Rng(0xBE4C_0001);
    for &(head_dim, num_q_heads, num_kv_heads) in &[(256usize, 16usize, 2usize), (128, 32, 2)] {
        let page_size = 32usize;
        let max_seq = 65_536usize;
        let max_pages = max_seq / page_size;
        let pt: Vec<u32> = (0..max_pages as u32).collect();
        let pt_buf = device.buffer_from_bytes(&u32_bytes(&pt)).unwrap();
        let stride = num_q_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q = rng.vec(stride, 0.5);
        let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
        let q_rot_buf = device.buffer(stride * size_of::<f32>()).unwrap();
        let out_buf = device.buffer(stride * size_of::<f32>()).unwrap();

        let l_bf16 =
            KvPoolLayout::new(KvFormat::Bf16, 1, page_size, num_kv_heads, head_dim).unwrap();
        let l_int8 =
            KvPoolLayout::new(KvFormat::Int8, 1, page_size, num_kv_heads, head_dim).unwrap();
        let l_hq =
            KvPoolLayout::new(KvFormat::HqK4V3, 1, page_size, num_kv_heads, head_dim).unwrap();

        let p_bf16 = KvPagePool::new(&device, l_bf16, max_pages).unwrap();
        let p_int8 = KvPagePool::new(&device, l_int8, max_pages).unwrap();
        let p_hq = KvPagePool::new(&device, l_hq, max_pages).unwrap();
        let tables = HqCodebookTables::new(&device, 1, num_kv_heads, head_dim).unwrap();

        // Populate first 1024 tokens (and zero-initialized pages rest; bandwidth is identical).
        let seed_toks = 1024usize;
        let k_seed = rng.vec(seed_toks * num_kv_heads * head_dim, 0.7);
        let v_seed = rng.vec(seed_toks * num_kv_heads * head_dim, 0.6);
        let k_buf = device.buffer_from_bytes(&f32_bytes(&k_seed)).unwrap();
        let v_buf = device.buffer_from_bytes(&f32_bytes(&v_seed)).unwrap();
        let enc = device.encode().unwrap();
        for &(lay, pool) in &[(l_bf16, p_bf16.buffer()), (l_int8, p_int8.buffer())] {
            encode_rope_k_paged(
                &enc, lay, 0, &k_buf, 0, pool, &pt_buf, seed_toks, 0, 64, 0, 10_000.0,
            )
            .unwrap();
            encode_cache_write_v_paged(&enc, lay, 0, &v_buf, 0, pool, &pt_buf, seed_toks, 0)
                .unwrap();
        }
        encode_rope_k_paged_hqk4v3(
            &enc,
            l_hq,
            &tables,
            0,
            &k_buf,
            0,
            num_kv_heads * head_dim,
            0,
            p_hq.buffer(),
            &pt_buf,
            seed_toks,
            0,
            64,
            0,
            10_000.0,
            None,
        )
        .unwrap();
        encode_cache_write_v_paged_hqk4v3(
            &enc,
            l_hq,
            &tables,
            0,
            &v_buf,
            0,
            p_hq.buffer(),
            &pt_buf,
            seed_toks,
            0,
        )
        .unwrap();
        enc.finish().unwrap();

        let (tensor_part_bytes, tensor_meta_bytes) = hq_kv_tensor_split_scratch_bytes(
            1,
            num_q_heads,
            head_dim,
            metal::nn::hq_kv_tensor::MAX_HQ_KV_TENSOR_COMBINE_SPLITS,
        )
        .unwrap();
        let part_buf = device
            .buffer(tensor_part_bytes.max(32 * stride * size_of::<f32>()))
            .unwrap();
        let meta_buf = device
            .buffer(tensor_meta_bytes.max(32 * num_q_heads * 2 * size_of::<f32>()))
            .unwrap();

        eprintln!(
            "\nGeometry: hd={head_dim}, qH={num_q_heads}, kvH={num_kv_heads} | bytes/tok/h: Bf16={} Int8={} HqK4V3={} ({:.2}x vs Bf16, {:.2}x vs Int8)",
            KvFormat::Bf16.bytes_per_token_per_head(head_dim),
            KvFormat::Int8.bytes_per_token_per_head(head_dim),
            KvFormat::HqK4V3.bytes_per_token_per_head(head_dim),
            KvFormat::Bf16.bytes_per_token_per_head(head_dim) as f64
                / KvFormat::HqK4V3.bytes_per_token_per_head(head_dim) as f64,
            KvFormat::Int8.bytes_per_token_per_head(head_dim) as f64
                / KvFormat::HqK4V3.bytes_per_token_per_head(head_dim) as f64,
        );
        eprintln!(
            "{:>8} | {:>10} {:>10} {:>10} {:>12} | {:>8} {:>8}",
            "seq_len", "Bf16(us)", "Int8(us)", "HqM3(us)", "HqTensor(us)", "vs Bf16", "vs Int8"
        );

        let warmup = 10usize;
        let iters = 40usize;
        for &seq_len in &[4_096usize, 16_384, 32_768, 65_536] {
            let offset = seq_len - 1;
            let splits_m3 = 32usize;
            let split_shape = AttentionSplitShape::new(
                1,
                num_q_heads,
                head_dim,
                num_kv_heads,
                offset,
                max_seq,
                scale,
                splits_m3,
            )
            .unwrap();

            let time_fn = |mut f: Box<dyn FnMut()>| -> f64 {
                for _ in 0..warmup {
                    f();
                }
                let t0 = Instant::now();
                for _ in 0..iters {
                    f();
                }
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };

            let bf16_us = time_fn(Box::new(|| {
                let enc = device.encode().unwrap();
                encode_attention_split_online_paged(
                    &enc,
                    l_bf16,
                    0,
                    split_shape,
                    &q_buf,
                    p_bf16.buffer(),
                    &pt_buf,
                    &part_buf,
                    &meta_buf,
                )
                .unwrap();
                encode_attention_combine(&enc, split_shape, &part_buf, &meta_buf, &out_buf)
                    .unwrap();
                enc.finish().unwrap();
            }));

            let int8_us = time_fn(Box::new(|| {
                let enc = device.encode().unwrap();
                encode_attention_split_online_paged(
                    &enc,
                    l_int8,
                    0,
                    split_shape,
                    &q_buf,
                    p_int8.buffer(),
                    &pt_buf,
                    &part_buf,
                    &meta_buf,
                )
                .unwrap();
                encode_attention_combine(&enc, split_shape, &part_buf, &meta_buf, &out_buf)
                    .unwrap();
                enc.finish().unwrap();
            }));

            let hq_m3_us = time_fn(Box::new(|| {
                let enc = device.encode().unwrap();
                encode_hq_rot_q_f32(
                    &enc,
                    &tables,
                    0,
                    1,
                    num_q_heads,
                    &q_buf,
                    0,
                    stride,
                    &q_rot_buf,
                    0,
                    stride,
                )
                .unwrap();
                encode_attention_split_online_paged_hqk4v3(
                    &enc,
                    l_hq,
                    &tables,
                    0,
                    1,
                    num_q_heads,
                    offset,
                    splits_m3,
                    scale,
                    &q_rot_buf,
                    0,
                    p_hq.buffer(),
                    &pt_buf,
                    &part_buf,
                    &meta_buf,
                )
                .unwrap();
                encode_attention_combine(&enc, split_shape, &part_buf, &meta_buf, &out_buf)
                    .unwrap();
                encode_hq_inv_rot_out_f32(
                    &enc,
                    &tables,
                    0,
                    1,
                    num_q_heads,
                    &out_buf,
                    0,
                    stride,
                    &out_buf,
                    0,
                    stride,
                )
                .unwrap();
                enc.finish().unwrap();
            }));

            let group_size = num_q_heads / num_kv_heads;
            let base_tgs = num_kv_heads * group_size.div_ceil(16);
            let (ns_t, sk_t) = hq_kv_tensor_split_plan(base_tgs, seq_len);
            let hq_t_us = if has_tensor {
                time_fn(Box::new(|| {
                    let enc = device.encode().unwrap();
                    encode_hq_rot_q_f32(
                        &enc,
                        &tables,
                        0,
                        1,
                        num_q_heads,
                        &q_buf,
                        0,
                        stride,
                        &q_rot_buf,
                        0,
                        stride,
                    )
                    .unwrap();
                    encode_attn_decode_tensor_paged_split_hqk4v3(
                        &enc,
                        l_hq,
                        &tables,
                        0,
                        1,
                        num_q_heads,
                        stride,
                        stride,
                        offset,
                        ns_t,
                        sk_t,
                        scale,
                        &q_rot_buf,
                        0,
                        p_hq.buffer(),
                        &pt_buf,
                        &part_buf,
                        0,
                        Some(&meta_buf),
                    )
                    .unwrap();
                    encode_attn_hqk4v3_tensor_split_combine_f32(
                        &enc,
                        num_q_heads,
                        1,
                        head_dim,
                        ns_t,
                        stride,
                        &part_buf,
                        &meta_buf,
                        &out_buf,
                        0,
                    )
                    .unwrap();
                    encode_hq_inv_rot_out_f32(
                        &enc,
                        &tables,
                        0,
                        1,
                        num_q_heads,
                        &out_buf,
                        0,
                        stride,
                        &out_buf,
                        0,
                        stride,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                }))
            } else {
                hq_m3_us
            };
            let best_hq = hq_m3_us.min(hq_t_us);
            eprintln!(
                "{seq_len:>8} | {bf16_us:>10.1} {int8_us:>10.1} {hq_m3_us:>10.1} {hq_t_us:>12.1} | {:>7.2}x {:>7.2}x",
                bf16_us / best_hq,
                int8_us / best_hq
            );
        }
    }
}

#[test]
fn hq_tensor_apple10_gqa_prefill_and_tree_token_gqa_sweep() {
    let mut kernels = HQ_KV_KERNELS.to_vec();
    kernels.extend_from_slice(HQ_KV_TENSOR_KERNELS);
    let Ok(device) = Device::open(&kernels) else {
        return;
    };
    if !device.supports_hq_kv_tensor() {
        return;
    }

    let make_tree_masks = |w: usize| -> Vec<u32> {
        let mut masks = vec![0u32; w];
        masks[0] = 1u32;
        for i in 1..w {
            let parent = if i == 1 || i == (w / 2).max(2) {
                0
            } else {
                i - 1
            };
            masks[i] = masks[parent] | (1u32 << i);
        }
        masks
    };

    let mut rng = Rng(0x60A0_1280_2560);
    let max_tokens = 37usize;
    let prefix = 97usize; // crosses 3 page boundaries + 1 partial token
    let total_seq = prefix + max_tokens; // 134 -> 26 NaN tail slots on page 4 + 3 poisoned pages
    let page_size = 32usize;
    let token_sweep = [1usize, 2, 3, 7, 8, 9, 15, 16, 17, 32, 37];

    // Sweep GQA in {1, 2, 4, 6, 8, 16} for HD=128 and {1, 6, 8} for HD=256.
    let geometries: &[(usize, usize, usize, usize)] = &[
        (128, 128, 2, 2),  // gqa=1
        (128, 128, 4, 2),  // gqa=2
        (128, 128, 8, 2),  // gqa=4
        (128, 128, 12, 2), // gqa=6
        (128, 128, 16, 2), // gqa=8
        (128, 128, 32, 2), // gqa=16
        (256, 64, 2, 2),   // gqa=1
        (256, 64, 12, 2),  // gqa=6
        (256, 64, 16, 2),  // gqa=8
    ];

    for &(head_dim, rotary_dim, num_q_heads, num_kv_heads) in geometries {
        let gqa = num_q_heads / num_kv_heads;
        let layout =
            KvPoolLayout::new(KvFormat::HqK4V3, 1, page_size, num_kv_heads, head_dim).unwrap();
        let pool = KvPagePool::new(&device, layout, 8).unwrap();
        fill_pool_with_nan_sentinel(&pool);
        let page_table = [5u32, 2, 7, 0, 4, 1, 6, 3];
        let pt_buf = device.buffer_from_bytes(&u32_bytes(&page_table)).unwrap();
        let tables = HqCodebookTables::new(&device, 1, num_kv_heads, head_dim).unwrap();

        let k_raw = rng.vec(total_seq * num_kv_heads * head_dim, 0.7);
        let v_raw = rng.vec(total_seq * num_kv_heads * head_dim, 0.6);
        let q_raw = rng.vec(max_tokens * num_q_heads * head_dim, 0.5);
        let k_buf = device.buffer_from_bytes(&f32_bytes(&k_raw)).unwrap();
        let v_buf = device.buffer_from_bytes(&f32_bytes(&v_raw)).unwrap();
        let q_buf = device.buffer_from_bytes(&f32_bytes(&q_raw)).unwrap();
        let stride = num_q_heads * head_dim;
        let q_rot_buf = device
            .buffer(max_tokens * stride * size_of::<f32>())
            .unwrap();
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let ref_causal_buf = device
            .buffer(max_tokens * stride * size_of::<f32>())
            .unwrap();
        let enc = device.encode().unwrap();
        encode_rope_k_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            &k_buf,
            0,
            num_kv_heads * head_dim,
            0,
            pool.buffer(),
            &pt_buf,
            total_seq,
            0,
            rotary_dim,
            0,
            10_000.0,
            None,
        )
        .unwrap();
        encode_cache_write_v_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            &v_buf,
            0,
            pool.buffer(),
            &pt_buf,
            total_seq,
            0,
        )
        .unwrap();
        encode_hq_rot_q_f32(
            &enc,
            &tables,
            0,
            max_tokens,
            num_q_heads,
            &q_buf,
            0,
            stride,
            &q_rot_buf,
            0,
            stride,
        )
        .unwrap();
        encode_attention_paged_hqk4v3(
            &enc,
            layout,
            &tables,
            0,
            max_tokens,
            num_q_heads,
            prefix,
            scale,
            &q_rot_buf,
            0,
            pool.buffer(),
            &pt_buf,
            &ref_causal_buf,
            0,
        )
        .unwrap();
        enc.finish().unwrap();
        let ref_causal = ref_causal_buf.read_f32().unwrap();

        let (pp_bytes, ps_bytes) =
            hq_kv_tensor_split_scratch_bytes(max_tokens, num_q_heads, head_dim, 3).unwrap();
        let part_buf = device.buffer(pp_bytes).unwrap();
        let stats_buf = device.buffer(ps_bytes).unwrap();
        let out_ns1_buf = device
            .buffer(max_tokens * stride * size_of::<f32>())
            .unwrap();
        let out_ns3_buf = device
            .buffer(max_tokens * stride * size_of::<f32>())
            .unwrap();
        let tree_ref_buf = device.buffer(32 * stride * size_of::<f32>()).unwrap();
        let tree_ns1_buf = device.buffer(32 * stride * size_of::<f32>()).unwrap();
        let tree_ns3_buf = device.buffer(32 * stride * size_of::<f32>()).unwrap();

        let mut worst_causal = 0.0f32;
        let mut worst_tree = 0.0f32;
        for &toks in &token_sweep {
            let enc = device.encode().unwrap();
            encode_attn_prefill_tensor_paged_split_hqk4v3(
                &enc,
                layout,
                &tables,
                0,
                toks,
                num_q_heads,
                stride,
                stride,
                prefix,
                1,
                256,
                scale,
                &q_rot_buf,
                0,
                pool.buffer(),
                &pt_buf,
                &out_ns1_buf,
                0,
                None,
            )
            .unwrap();
            encode_attn_prefill_tensor_paged_split_hqk4v3(
                &enc,
                layout,
                &tables,
                0,
                toks,
                num_q_heads,
                stride,
                stride,
                prefix,
                3,
                64,
                scale,
                &q_rot_buf,
                0,
                pool.buffer(),
                &pt_buf,
                &part_buf,
                0,
                Some(&stats_buf),
            )
            .unwrap();
            encode_attn_hqk4v3_tensor_split_combine_f32(
                &enc,
                num_q_heads,
                toks,
                head_dim,
                3,
                stride,
                &part_buf,
                &stats_buf,
                &out_ns3_buf,
                0,
            )
            .unwrap();
            enc.finish().unwrap();

            let got1 = out_ns1_buf.read_f32().unwrap();
            let got3 = out_ns3_buf.read_f32().unwrap();
            for i in 0..(toks * stride) {
                assert!(got1[i].is_finite() && got3[i].is_finite());
                worst_causal = worst_causal
                    .max((got1[i] - ref_causal[i]).abs())
                    .max((got3[i] - ref_causal[i]).abs());
            }

            if toks <= 32 {
                let masks = make_tree_masks(toks);
                let enc = device.encode().unwrap();
                encode_attention_paged_tree_hqk4v3(
                    &enc,
                    layout,
                    &tables,
                    0,
                    num_q_heads,
                    prefix,
                    scale,
                    &masks,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_buf,
                    &tree_ref_buf,
                    0,
                )
                .unwrap();
                encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
                    &enc,
                    layout,
                    &tables,
                    0,
                    num_q_heads,
                    stride,
                    stride,
                    prefix,
                    1,
                    256,
                    scale,
                    &masks,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_buf,
                    &tree_ns1_buf,
                    0,
                    None,
                )
                .unwrap();
                encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
                    &enc,
                    layout,
                    &tables,
                    0,
                    num_q_heads,
                    stride,
                    stride,
                    prefix,
                    3,
                    64,
                    scale,
                    &masks,
                    &q_rot_buf,
                    0,
                    pool.buffer(),
                    &pt_buf,
                    &part_buf,
                    0,
                    Some(&stats_buf),
                )
                .unwrap();
                encode_attn_hqk4v3_tensor_split_combine_f32(
                    &enc,
                    num_q_heads,
                    toks,
                    head_dim,
                    3,
                    stride,
                    &part_buf,
                    &stats_buf,
                    &tree_ns3_buf,
                    0,
                )
                .unwrap();
                enc.finish().unwrap();

                let tref = tree_ref_buf.read_f32().unwrap();
                let tg1 = tree_ns1_buf.read_f32().unwrap();
                let tg3 = tree_ns3_buf.read_f32().unwrap();
                for i in 0..(toks * stride) {
                    assert!(tg1[i].is_finite() && tg3[i].is_finite());
                    worst_tree = worst_tree
                        .max((tg1[i] - tref[i]).abs())
                        .max((tg3[i] - tref[i]).abs());
                }
            }
        }
        eprintln!(
            "Apple10 GQA sweep (hd={head_dim}, gqa={gqa}): max_abs causal={worst_causal:.2e}, tree={worst_tree:.2e}"
        );
        assert!(
            worst_causal < 1e-4 && worst_tree < 1e-4,
            "hd={head_dim} gqa={gqa} exceeded 1e-4 tolerance: causal={worst_causal:.2e}, tree={worst_tree:.2e}"
        );
    }
}

#[test]
#[ignore]
fn bench_hq_kv_tree_and_prefill_vs_bf16() {
    use metal::kv_pool::{encode_cache_write_v_paged, encode_rope_k_paged, PAGED_KV_KERNELS};
    use metal::nn::quant_tensor::{
        encode_attention_prefill_tensor_paged_split,
        encode_attention_prefill_tensor_paged_split_tree, tensor_split_attn_plan,
        QUANT_TENSOR_KERNELS,
    };
    use metal::nn::{AttentionShape, Q4_TENSOR_KERNEL};
    use std::time::Instant;

    let mut kernels = HQ_KV_KERNELS.to_vec();
    kernels.extend_from_slice(HQ_KV_TENSOR_KERNELS);
    kernels.extend_from_slice(PAGED_KV_KERNELS);
    kernels.extend_from_slice(QUANT_TENSOR_KERNELS);
    kernels.push(Q4_TENSOR_KERNEL);
    let device = Device::open(&kernels).expect("open device");
    assert!(
        device.supports_hq_kv_tensor() && device.supports_w4a8_mxu(),
        "Apple10 Metal 4 tensor attention required for bench_hq_kv_tree_and_prefill_vs_bf16"
    );
    eprintln!(
        "=== HqK4V3 GQA-Packed Prefill & Tree Verify vs BF16 on {} ===",
        device.name()
    );
    for &k in HQ_KV_TENSOR_KERNELS {
        eprintln!(
            "  PSO {k}: max_threads_per_threadgroup={}",
            device.max_threads_per_threadgroup(k).unwrap_or(0)
        );
    }

    let make_tree_masks = |w: usize| -> Vec<u32> {
        let mut masks = vec![0u32; w];
        masks[0] = 1u32;
        for i in 1..w {
            let parent = if i == 1 || i == (w / 2).max(2) {
                0
            } else {
                i - 1
            };
            masks[i] = masks[parent] | (1u32 << i);
        }
        masks
    };

    let mut rng = Rng(0xBE4C_73B0);
    let page_size = 32usize;
    let warmup = 10usize;
    let iters = 40usize;

    struct BenchCase {
        label: &'static str,
        is_tree: bool,
        tokens: usize,
        head_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        seqs: &'static [usize],
    }

    let cases = [
        BenchCase {
            label: "Tree verify W=16, hd=128, qH=32, kvH=2 (GQA=16)",
            is_tree: true,
            tokens: 16,
            head_dim: 128,
            num_q_heads: 32,
            num_kv_heads: 2,
            seqs: &[16_384, 65_536, 81_920],
        },
        BenchCase {
            label: "Tree verify W=16, hd=256, qH=24, kvH=4 (GQA=6)",
            is_tree: true,
            tokens: 16,
            head_dim: 256,
            num_q_heads: 24,
            num_kv_heads: 4,
            seqs: &[16_384, 65_536],
        },
        BenchCase {
            label: "Causal prefill T=512, hd=128, qH=32, kvH=2 (GQA=16)",
            is_tree: false,
            tokens: 512,
            head_dim: 128,
            num_q_heads: 32,
            num_kv_heads: 2,
            seqs: &[16_384, 65_536],
        },
    ];

    for &BenchCase {
        label,
        is_tree,
        tokens,
        head_dim,
        num_q_heads,
        num_kv_heads,
        seqs,
    } in &cases
    {
        let max_seq = *seqs.iter().max().unwrap();
        let max_pages = max_seq.div_ceil(page_size);
        let pt: Vec<u32> = (0..max_pages as u32).collect();
        let pt_buf = device.buffer_from_bytes(&u32_bytes(&pt)).unwrap();
        let stride = num_q_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q = rng.vec(tokens * stride, 0.5);
        let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
        let q_rot_buf = device.buffer(tokens * stride * size_of::<f32>()).unwrap();
        let out_buf = device.buffer(tokens * stride * size_of::<f32>()).unwrap();

        let l_bf16 =
            KvPoolLayout::new(KvFormat::Bf16, 1, page_size, num_kv_heads, head_dim).unwrap();
        let l_hq =
            KvPoolLayout::new(KvFormat::HqK4V3, 1, page_size, num_kv_heads, head_dim).unwrap();
        let p_bf16 = KvPagePool::new(&device, l_bf16, max_pages).unwrap();
        let p_hq = KvPagePool::new(&device, l_hq, max_pages).unwrap();
        let tables = HqCodebookTables::new(&device, 1, num_kv_heads, head_dim).unwrap();

        let seed_toks = 1024usize;
        let k_seed = rng.vec(seed_toks * num_kv_heads * head_dim, 0.7);
        let v_seed = rng.vec(seed_toks * num_kv_heads * head_dim, 0.6);
        let k_buf = device.buffer_from_bytes(&f32_bytes(&k_seed)).unwrap();
        let v_buf = device.buffer_from_bytes(&f32_bytes(&v_seed)).unwrap();
        let enc = device.encode().unwrap();
        encode_rope_k_paged(
            &enc,
            l_bf16,
            0,
            &k_buf,
            0,
            p_bf16.buffer(),
            &pt_buf,
            seed_toks,
            0,
            64,
            0,
            10_000.0,
        )
        .unwrap();
        encode_cache_write_v_paged(
            &enc,
            l_bf16,
            0,
            &v_buf,
            0,
            p_bf16.buffer(),
            &pt_buf,
            seed_toks,
            0,
        )
        .unwrap();
        encode_rope_k_paged_hqk4v3(
            &enc,
            l_hq,
            &tables,
            0,
            &k_buf,
            0,
            num_kv_heads * head_dim,
            0,
            p_hq.buffer(),
            &pt_buf,
            seed_toks,
            0,
            64,
            0,
            10_000.0,
            None,
        )
        .unwrap();
        encode_cache_write_v_paged_hqk4v3(
            &enc,
            l_hq,
            &tables,
            0,
            &v_buf,
            0,
            p_hq.buffer(),
            &pt_buf,
            seed_toks,
            0,
        )
        .unwrap();
        enc.finish().unwrap();

        let anc_masks = if is_tree {
            make_tree_masks(tokens)
        } else {
            Vec::new()
        };

        eprintln!("\n{label}");
        eprintln!(
            "{:>8} | {:>10} {:>12} | {:>9} | {:>14}",
            "seq_len", "BF16(us)", "HqK4V3(us)", "Speedup", "Hq(base,ns,tgs)"
        );

        for &seq_len in seqs {
            let offset = seq_len - tokens;
            let shape = AttentionShape {
                tokens,
                qheads: num_q_heads,
                head_dim,
                kv_heads: num_kv_heads,
                offset,
                capacity: max_seq,
                scale,
            };
            let bf16_plan = tensor_split_attn_plan(l_bf16, shape).unwrap();
            let bf16_part = device.buffer(bf16_plan.partial_bytes.max(256)).unwrap();
            let bf16_meta = device.buffer(bf16_plan.meta_bytes.max(256)).unwrap();

            let base_tgs =
                hq_kv_tensor_prefill_base_tgs(tokens, num_q_heads, num_kv_heads, head_dim);
            let (ns_hq, sk_hq) = hq_kv_tensor_split_plan(base_tgs, seq_len);
            let (hq_pb, hq_sb) =
                hq_kv_tensor_split_scratch_bytes(tokens, num_q_heads, head_dim, ns_hq).unwrap();
            let hq_part = device.buffer(hq_pb.max(256)).unwrap();
            let hq_stats = device.buffer(hq_sb.max(256)).unwrap();

            let time_fn = |mut f: Box<dyn FnMut()>| -> f64 {
                for _ in 0..warmup {
                    f();
                }
                let t0 = Instant::now();
                for _ in 0..iters {
                    f();
                }
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };

            let bf16_us = time_fn(Box::new(|| {
                let enc = device.encode().unwrap();
                if is_tree {
                    encode_attention_prefill_tensor_paged_split_tree(
                        &enc,
                        l_bf16,
                        0,
                        shape,
                        &anc_masks,
                        &q_buf,
                        p_bf16.buffer(),
                        &pt_buf,
                        &bf16_part,
                        &bf16_meta,
                        &out_buf,
                    )
                    .unwrap();
                } else {
                    encode_attention_prefill_tensor_paged_split(
                        &enc,
                        l_bf16,
                        0,
                        shape,
                        &q_buf,
                        p_bf16.buffer(),
                        &pt_buf,
                        &bf16_part,
                        &bf16_meta,
                        &out_buf,
                    )
                    .unwrap();
                }
                enc.finish().unwrap();
            }));

            let hq_us = time_fn(Box::new(|| {
                let enc = device.encode().unwrap();
                encode_hq_rot_q_f32(
                    &enc,
                    &tables,
                    0,
                    tokens,
                    num_q_heads,
                    &q_buf,
                    0,
                    stride,
                    &q_rot_buf,
                    0,
                    stride,
                )
                .unwrap();
                if is_tree {
                    if ns_hq == 1 {
                        encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
                            &enc,
                            l_hq,
                            &tables,
                            0,
                            num_q_heads,
                            stride,
                            stride,
                            offset,
                            1,
                            sk_hq,
                            scale,
                            &anc_masks,
                            &q_rot_buf,
                            0,
                            p_hq.buffer(),
                            &pt_buf,
                            &out_buf,
                            0,
                            None,
                        )
                        .unwrap();
                    } else {
                        encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
                            &enc,
                            l_hq,
                            &tables,
                            0,
                            num_q_heads,
                            stride,
                            stride,
                            offset,
                            ns_hq,
                            sk_hq,
                            scale,
                            &anc_masks,
                            &q_rot_buf,
                            0,
                            p_hq.buffer(),
                            &pt_buf,
                            &hq_part,
                            0,
                            Some(&hq_stats),
                        )
                        .unwrap();
                        encode_attn_hqk4v3_tensor_split_combine_f32(
                            &enc,
                            num_q_heads,
                            tokens,
                            head_dim,
                            ns_hq,
                            stride,
                            &hq_part,
                            &hq_stats,
                            &out_buf,
                            0,
                        )
                        .unwrap();
                    }
                } else if ns_hq == 1 {
                    encode_attn_prefill_tensor_paged_split_hqk4v3(
                        &enc,
                        l_hq,
                        &tables,
                        0,
                        tokens,
                        num_q_heads,
                        stride,
                        stride,
                        offset,
                        1,
                        sk_hq,
                        scale,
                        &q_rot_buf,
                        0,
                        p_hq.buffer(),
                        &pt_buf,
                        &out_buf,
                        0,
                        None,
                    )
                    .unwrap();
                } else {
                    encode_attn_prefill_tensor_paged_split_hqk4v3(
                        &enc,
                        l_hq,
                        &tables,
                        0,
                        tokens,
                        num_q_heads,
                        stride,
                        stride,
                        offset,
                        ns_hq,
                        sk_hq,
                        scale,
                        &q_rot_buf,
                        0,
                        p_hq.buffer(),
                        &pt_buf,
                        &hq_part,
                        0,
                        Some(&hq_stats),
                    )
                    .unwrap();
                    encode_attn_hqk4v3_tensor_split_combine_f32(
                        &enc,
                        num_q_heads,
                        tokens,
                        head_dim,
                        ns_hq,
                        stride,
                        &hq_part,
                        &hq_stats,
                        &out_buf,
                        0,
                    )
                    .unwrap();
                }
                encode_hq_inv_rot_out_f32(
                    &enc,
                    &tables,
                    0,
                    tokens,
                    num_q_heads,
                    &out_buf,
                    0,
                    stride,
                    &out_buf,
                    0,
                    stride,
                )
                .unwrap();
                enc.finish().unwrap();
            }));

            eprintln!(
                "{seq_len:>8} | {bf16_us:>10.1} {hq_us:>12.1} | {:>8.2}x | ({base_tgs:>3},{ns_hq:>2},{:>3})",
                bf16_us / hq_us,
                base_tgs * ns_hq
            );
        }
    }
}
