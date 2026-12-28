//! Isolated Metal GPU vs FP64 CPU reference parity and negative-control tests
//! for `nn_gated_hc.metal` (`grouped_rmsnorm_f32`, `hc_silu_scale_f32`,
//! `hc_inject_gate_f32`, `hc_gated_mix_f32`, `hc_inject_scale_add_f32`,
//! `gated_broadcast_mul_f32`, `dilated_conv1d_silu_add_f32`,
//! `scalar_sigmoid_gate_add_f32`, `block_pool_mean_f32`,
//! `block_indexer_score_f32`, and `block_sparse_gqa_f32`).

#![cfg(feature = "device-tests")]

use metal::kv_pool::KvFormat;
use metal::nn::gated_hc::{
    block_sparse_split_meta_bytes, block_sparse_split_partial_bytes, encode_block_indexer_score,
    encode_block_indexer_topk, encode_block_pool_mean, encode_block_sparse_gqa,
    encode_block_sparse_gqa_direct, encode_block_sparse_gqa_split, encode_block_sparse_gqa_tensor,
    encode_dilated_conv1d_silu_add, encode_gated_broadcast_mul,
    encode_gdn_decode_prep_bf16_batched8_f32, encode_gdn_decode_prep_bf16_strided_f32,
    encode_gdn_decode_prep_f32, encode_gdn_norm_sigmoid_f32, encode_gdn_step_batched8_r1_f32,
    encode_grouped_rmsnorm, encode_hc_down_inject_q4_g64_r1, encode_hc_down_inject_q8_g64_r1,
    encode_hc_gated_mix, encode_hc_gated_mix_bf16_to_f16_g64, encode_hc_gated_mix_to_f16_g64,
    encode_hc_inject_gate, encode_hc_inject_scale_add, encode_hc_inject_scale_add_bf16_rows,
    encode_hc_inject_scale_add_rmsnorm, encode_hc_inject_scale_add_rmsnorm_bf16_rows,
    encode_hc_inject_scale_add_rmsnorm_f16_g64, encode_hc_mxu_g64_r1, encode_hc_silu_scale,
    encode_hc_split_silu_inject_gate, encode_hc_split_silu_inject_to_f16_g64,
    encode_hc_split_silu_inject_to_f16_g64_splitk, encode_hc_up_gated_mix_q4_g64_r1,
    encode_hc_up_gated_mix_q8_g64_r1, encode_ngram_hash_splitmix64_u32,
    encode_qsa_decode_prep_bf16_batched4_f32, encode_row_cache_gather_q4g64_f32,
    encode_scalar_sigmoid_gate_add, hc_mxu_r1_part_bytes, required_gated_hc_kernels,
    BlockIndexerScoreShape, BlockIndexerTopkShape, BlockPoolMeanShape, BlockSparseGqaDirectShape,
    BlockSparseGqaShape, DilatedConvShape, GatedBroadcastMulShape, GdnDecodePrepShape,
    GroupedRmsNormShape, HcGatedMixShape, HcInjectRmsNormShape, HcSplitSiluInjectShape,
    HcUpGatedMixQ4Shape, HcUpGatedMixQ8Shape, NgramHashLaneDesc, NgramHashShape,
    QsaDecodePrepShape, RowCacheGatherQ4G64Shape, RowCacheScaleDtype, StridedUnaryScaleShape,
    NGRAM_HASH_SPLITMIX64_U32_KERNEL, ROW_CACHE_GATHER_Q4G64_F32_KERNEL, ROW_CACHE_SENTINEL_SLOT,
};
use metal::nn::{
    build_interleaved_mrope_selector, encode_f32_to_f16_g64, encode_gdn_step,
    encode_hc_up_gated_mix_w4a16_mxu_m16, encode_mrope_k, encode_mrope_q,
    encode_q4_matmul_w4a16_mxu, encode_q4_matmul_w4a16_mxu_m16_sk8_part,
    encode_q4_repack_w4a8_mxu_g64, encode_state_codec_f32_to_bf16,
    encode_state_codec_quantize_i8_b32, mxu_q4_bytes, state_codec_i8_b32_layer_bytes,
    state_codec_i8_b32_scales_offset, w4a8_scales_bytes, Buffer, Device, GdnStepShape, MropeShape,
    MxuEpilogue, MxuGroupSize, MxuQ4Weight, StateCodecShape, GDN_STEP_KERNEL, MROPE_THETA,
    QUANT_TENSOR_KERNELS, STATE_CODEC_KERNELS,
};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_to_bf16(v: f32) -> u16 {
    (v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16
}

fn bf16_to_f64(b: u16) -> f64 {
    f32::from_bits((b as u32) << 16) as f64
}

fn read_f32(buf: &Buffer, count: usize) -> Vec<f32> {
    let raw = buf.read_range(0, count * 4).expect("read f32 buffer");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn det_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((state >> 32) as u32) as f64 / (u32::MAX as f64);
        out.push((bits * 2.0 - 1.0) as f32);
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            if x.is_infinite() && y.is_infinite() && x.is_sign_positive() == y.is_sign_positive() {
                0.0
            } else {
                (x - y).abs()
            }
        })
        .fold(0.0f32, f32::max)
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[test]
fn gated_hc_kernels_match_fp64_reference_and_reject_invalid_shapes() {
    let kernels = required_gated_hc_kernels();
    let device = Device::open(&kernels).expect("open Metal device for nn_gated_hc");

    // 1. grouped_rmsnorm_f32
    let tokens = 3;
    let num_groups = 4;
    let group_dim = 128;
    let eps = 1e-6f32;
    let x = det_vec(tokens * num_groups * group_dim, 101);
    let w: Vec<f32> = det_vec(num_groups * group_dim, 102)
        .into_iter()
        .map(|v| 1.0 + 0.1 * v)
        .collect();
    let mut ref_norm = vec![0.0f32; x.len()];
    for t in 0..tokens {
        for g in 0..num_groups {
            let row = (t * num_groups + g) * group_dim;
            let sum_sq: f64 = x[row..row + group_dim]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            let inv_rms = 1.0 / (sum_sq / (group_dim as f64) + f64::from(eps)).sqrt();
            for d in 0..group_dim {
                ref_norm[row + d] =
                    (f64::from(x[row + d]) * inv_rms * f64::from(w[g * group_dim + d])) as f32;
            }
        }
    }

    let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
    let w_buf = device.buffer_from_bytes(&f32_bytes(&w)).unwrap();
    let out_buf = device.buffer(x.len() * 4).unwrap();
    let enc = device.encode().unwrap();
    encode_grouped_rmsnorm(
        &enc,
        GroupedRmsNormShape::new(tokens, num_groups, group_dim, eps).unwrap(),
        &x_buf,
        &w_buf,
        &out_buf,
    )
    .unwrap();
    enc.finish().unwrap();
    let got_norm = read_f32(&out_buf, x.len());
    let err = max_abs_diff(&got_norm, &ref_norm);
    assert!(err < 1e-5, "grouped_rmsnorm max_abs_diff={err}");

    // 2. hc_silu_scale_f32 + hc_inject_gate_f32 on folded [tokens, rank + num_streams]
    let rank = 32;
    let stride = rank + num_groups;
    let folded = det_vec(tokens * stride, 201);
    let folded_buf = device.buffer_from_bytes(&f32_bytes(&folded)).unwrap();
    let lo_buf = device.buffer(tokens * rank * 4).unwrap();
    let inj_buf = device.buffer(tokens * num_groups * 4).unwrap();
    let enc = device.encode().unwrap();
    encode_hc_silu_scale(
        &enc,
        StridedUnaryScaleShape::new(tokens, rank, stride, 0, 1.0 / (num_groups as f32)).unwrap(),
        &folded_buf,
        &lo_buf,
    )
    .unwrap();
    encode_hc_inject_gate(
        &enc,
        StridedUnaryScaleShape::new(tokens, num_groups, stride, rank, 1.0 / (num_groups as f32))
            .unwrap(),
        &folded_buf,
        &inj_buf,
    )
    .unwrap();
    enc.finish().unwrap();
    let got_lo = read_f32(&lo_buf, tokens * rank);
    let got_inj = read_f32(&inj_buf, tokens * num_groups);
    let mut ref_lo = vec![0.0f32; tokens * rank];
    let mut ref_inj = vec![0.0f32; tokens * num_groups];
    for t in 0..tokens {
        for r in 0..rank {
            ref_lo[t * rank + r] =
                silu_f64(f64::from(folded[t * stride + r]) / (num_groups as f64)) as f32;
        }
        for s in 0..num_groups {
            ref_inj[t * num_groups + s] = (2.0
                * sigmoid_f64(f64::from(folded[t * stride + rank + s]) / (num_groups as f64)))
                as f32;
        }
    }
    assert!(max_abs_diff(&got_lo, &ref_lo) < 1e-5);
    assert!(max_abs_diff(&got_inj, &ref_inj) < 1e-5);

    // 3. hc_gated_mix_f32 + hc_inject_scale_add_f32
    let up_gate = det_vec(tokens * num_groups * group_dim, 301);
    let up_buf = device.buffer_from_bytes(&f32_bytes(&up_gate)).unwrap();
    let mixed_buf = device.buffer(tokens * group_dim * 4).unwrap();
    let branch = det_vec(tokens * group_dim, 302);
    let branch_buf = device.buffer_from_bytes(&f32_bytes(&branch)).unwrap();
    let hyper_out_buf = device.buffer(x.len() * 4).unwrap();
    let enc = device.encode().unwrap();
    let hc_shape = HcGatedMixShape::new(tokens, num_groups, group_dim).unwrap();
    encode_hc_gated_mix(&enc, hc_shape, &out_buf, &up_buf, &mixed_buf).unwrap();
    encode_hc_inject_scale_add(
        &enc,
        hc_shape,
        &x_buf,
        &branch_buf,
        &inj_buf,
        &hyper_out_buf,
    )
    .unwrap();
    enc.finish().unwrap();
    let got_mixed = read_f32(&mixed_buf, tokens * group_dim);
    let got_hyper = read_f32(&hyper_out_buf, x.len());
    let mut ref_mixed = vec![0.0f32; tokens * group_dim];
    let mut ref_hyper = vec![0.0f32; x.len()];
    for t in 0..tokens {
        for d in 0..group_dim {
            let mut acc = 0.0f64;
            for s in 0..num_groups {
                let idx = (t * num_groups + s) * group_dim + d;
                acc += sigmoid_f64(f64::from(up_gate[idx])) * f64::from(ref_norm[idx]);
                ref_hyper[idx] = (f64::from(x[idx])
                    + f64::from(branch[t * group_dim + d]) * f64::from(ref_inj[t * num_groups + s]))
                    as f32;
            }
            ref_mixed[t * group_dim + d] = (acc / (num_groups as f64)) as f32;
        }
    }
    assert!(max_abs_diff(&got_mixed, &ref_mixed) < 1e-5);
    assert!(max_abs_diff(&got_hyper, &ref_hyper) < 1e-5);

    // 4. gated_broadcast_mul_f32 + dilated_conv1d_silu_add_f32 (two sequential chunks!)
    let keys = det_vec(tokens * num_groups * group_dim, 401);
    let values = det_vec(tokens * group_dim, 402);
    let keys_buf = device.buffer_from_bytes(&f32_bytes(&keys)).unwrap();
    let values_buf = device.buffer_from_bytes(&f32_bytes(&values)).unwrap();
    let gated_buf = device.buffer(x.len() * 4).unwrap();
    let enc = device.encode().unwrap();
    encode_gated_broadcast_mul(
        &enc,
        GatedBroadcastMulShape::new(tokens, num_groups, group_dim, 1e-6).unwrap(),
        &keys_buf,
        &out_buf,
        &values_buf,
        &gated_buf,
    )
    .unwrap();
    enc.finish().unwrap();
    let got_gated = read_f32(&gated_buf, x.len());
    let mut ref_gated = vec![0.0f32; x.len()];
    for t in 0..tokens {
        for s in 0..num_groups {
            let row = (t * num_groups + s) * group_dim;
            let dot: f64 = keys[row..row + group_dim]
                .iter()
                .zip(&ref_norm[row..row + group_dim])
                .map(|(&k, &q)| f64::from(k) * f64::from(q))
                .sum::<f64>()
                / (group_dim as f64).sqrt();
            let sgn = if dot > 0.0 {
                1.0
            } else if dot < 0.0 {
                -1.0
            } else {
                0.0
            };
            let g = sigmoid_f64(sgn * dot.abs().max(1e-6).sqrt());
            for d in 0..group_dim {
                ref_gated[row + d] = (g * f64::from(values[t * group_dim + d])) as f32;
            }
        }
    }
    assert!(max_abs_diff(&got_gated, &ref_gated) < 1e-5);

    // Dilated Conv1d: kernel_size = 4, dilation = 3 -> state_len = 9, verify 2 sequential chunks match 1-shot
    let channels = 64;
    let kernel_size = 4;
    let dilation = 3;
    let state_len = (kernel_size - 1) * dilation;
    let total_toks = 11;
    let split = 5;
    let conv_x = det_vec(total_toks * channels, 501);
    let conv_w = det_vec(channels * kernel_size, 502);
    let res_a = det_vec(total_toks * channels, 503);
    let res_b = det_vec(total_toks * channels, 504);

    let mut ref_conv_out = vec![0.0f32; total_toks * channels];
    for t in 0..total_toks {
        for c in 0..channels {
            let mut acc = 0.0f64;
            for k in 0..kernel_size {
                let p = (t as isize) - ((kernel_size - 1 - k) * dilation) as isize;
                let xv = if p < 0 {
                    0.0
                } else {
                    f64::from(conv_x[(p as usize) * channels + c])
                };
                acc += f64::from(conv_w[c * kernel_size + k]) * xv;
            }
            ref_conv_out[t * channels + c] = (f64::from(res_a[t * channels + c])
                + f64::from(res_b[t * channels + c])
                + silu_f64(acc)) as f32;
        }
    }

    let cw_buf = device.buffer_from_bytes(&f32_bytes(&conv_w)).unwrap();
    let state_buf = device
        .buffer_from_bytes(&vec![0u8; state_len * channels * 4])
        .unwrap();
    let x1_buf = device
        .buffer_from_bytes(&f32_bytes(&conv_x[..split * channels]))
        .unwrap();
    let ra1_buf = device
        .buffer_from_bytes(&f32_bytes(&res_a[..split * channels]))
        .unwrap();
    let rb1_buf = device
        .buffer_from_bytes(&f32_bytes(&res_b[..split * channels]))
        .unwrap();
    let o1_buf = device.buffer(split * channels * 4).unwrap();

    let x2_buf = device
        .buffer_from_bytes(&f32_bytes(&conv_x[split * channels..]))
        .unwrap();
    let ra2_buf = device
        .buffer_from_bytes(&f32_bytes(&res_a[split * channels..]))
        .unwrap();
    let rb2_buf = device
        .buffer_from_bytes(&f32_bytes(&res_b[split * channels..]))
        .unwrap();
    let o2_buf = device.buffer((total_toks - split) * channels * 4).unwrap();

    let enc = device.encode().unwrap();
    encode_dilated_conv1d_silu_add(
        &enc,
        DilatedConvShape::new(split, channels, kernel_size, dilation).unwrap(),
        &x1_buf,
        &cw_buf,
        &state_buf,
        &ra1_buf,
        &rb1_buf,
        &o1_buf,
    )
    .unwrap();
    encode_dilated_conv1d_silu_add(
        &enc,
        DilatedConvShape::new(total_toks - split, channels, kernel_size, dilation).unwrap(),
        &x2_buf,
        &cw_buf,
        &state_buf,
        &ra2_buf,
        &rb2_buf,
        &o2_buf,
    )
    .unwrap();
    enc.finish().unwrap();
    let mut got_conv = read_f32(&o1_buf, split * channels);
    got_conv.extend_from_slice(&read_f32(&o2_buf, (total_toks - split) * channels));
    assert!(max_abs_diff(&got_conv, &ref_conv_out) < 1e-5);

    // 5. scalar_sigmoid_gate_add_f32
    let mut dst_ref = det_vec(tokens * group_dim, 601);
    let src_vec = det_vec(tokens * group_dim, 602);
    let gate_vec = det_vec(tokens, 603);
    let dst_buf = device.buffer_from_bytes(&f32_bytes(&dst_ref)).unwrap();
    let src_buf = device.buffer_from_bytes(&f32_bytes(&src_vec)).unwrap();
    let gate_buf = device.buffer_from_bytes(&f32_bytes(&gate_vec)).unwrap();
    let enc = device.encode().unwrap();
    encode_scalar_sigmoid_gate_add(&enc, tokens, group_dim, &dst_buf, &src_buf, &gate_buf).unwrap();
    enc.finish().unwrap();
    for t in 0..tokens {
        let g = sigmoid_f64(f64::from(gate_vec[t]));
        for d in 0..group_dim {
            dst_ref[t * group_dim + d] = (f64::from(dst_ref[t * group_dim + d])
                + f64::from(src_vec[t * group_dim + d]) * g)
                as f32;
        }
    }
    assert!(max_abs_diff(&read_f32(&dst_buf, dst_ref.len()), &dst_ref) < 1e-5);

    // 6. Negative controls on shape validation
    assert!(GroupedRmsNormShape::new(0, 4, 64, 1e-6).is_err());
    assert!(DilatedConvShape::new(1, 64, 12, 4).is_err());
    assert!(BlockSparseGqaShape::new(1, 16, 3, 128, 4, 4, 32, 0.1).is_err());
}

#[test]
fn block_indexer_and_block_sparse_gqa_match_fp64_reference() {
    let kernels = required_gated_hc_kernels();
    let device = Device::open(&kernels).expect("open Metal device for block_sparse_gqa");

    // Sequence of 23 tokens, block_size = 4 -> 5 complete blocks (0..20) + 3 tail tokens (20..23).
    let cache_len = 23;
    let block_size = 4;
    let num_blocks = cache_len / block_size;
    let idx_heads = 4;
    let idx_dim = 128;
    let q_tokens = 3;
    let query_offset = 20;

    let raw_k = det_vec(cache_len * idx_dim, 701);
    let q_idx = det_vec(q_tokens * idx_heads * idx_dim, 702);
    let raw_k_buf = device.buffer_from_bytes(&f32_bytes(&raw_k)).unwrap();
    let pooled_k_buf = device.buffer(num_blocks * idx_dim * 4).unwrap();
    let q_idx_buf = device.buffer_from_bytes(&f32_bytes(&q_idx)).unwrap();
    let scores_buf = device.buffer(q_tokens * num_blocks * 4).unwrap();

    let enc = device.encode().unwrap();
    encode_block_pool_mean(
        &enc,
        BlockPoolMeanShape::new(num_blocks, block_size, idx_dim, 0, 0).unwrap(),
        &raw_k_buf,
        &pooled_k_buf,
    )
    .unwrap();
    encode_block_indexer_score(
        &enc,
        BlockIndexerScoreShape::new(
            q_tokens,
            idx_heads,
            idx_dim,
            num_blocks,
            block_size,
            query_offset,
        )
        .unwrap(),
        &q_idx_buf,
        &pooled_k_buf,
        &scores_buf,
    )
    .unwrap();
    enc.finish().unwrap();

    let got_pooled = read_f32(&pooled_k_buf, num_blocks * idx_dim);
    let got_scores = read_f32(&scores_buf, q_tokens * num_blocks);

    let mut ref_pooled = vec![0.0f32; num_blocks * idx_dim];
    for b in 0..num_blocks {
        for d in 0..idx_dim {
            let mut sum = 0.0f64;
            for j in 0..block_size {
                sum += f64::from(raw_k[(b * block_size + j) * idx_dim + d]);
            }
            ref_pooled[b * idx_dim + d] = (sum / (block_size as f64)) as f32;
        }
    }
    assert!(max_abs_diff(&got_pooled, &ref_pooled) < 1e-5);

    let mut ref_scores = vec![f32::NEG_INFINITY; q_tokens * num_blocks];
    for t in 0..q_tokens {
        let complete = (query_offset + t + 1) / block_size;
        for b in 0..complete.min(num_blocks) {
            let mut total = 0.0f64;
            for h in 0..idx_heads {
                let mut dot = 0.0f64;
                for d in 0..idx_dim {
                    dot += f64::from(q_idx[(t * idx_heads + h) * idx_dim + d])
                        * f64::from(ref_pooled[b * idx_dim + d]);
                }
                if dot > 0.0 {
                    total += dot;
                }
            }
            ref_scores[t * num_blocks + b] = (total / (idx_dim as f64).sqrt()) as f32;
        }
    }
    assert!(max_abs_diff(&got_scores, &ref_scores) < 1e-4);

    // Block-sparse GQA attention with head_dim = 256, num_q_heads = 16, num_kv_heads = 2,
    // topk_blocks = 3 (including a sentinel -1 slot on token 0 to verify sentinel masking!).
    let num_q_heads = 16;
    let num_kv_heads = 2;
    let head_dim = 256;
    let topk_blocks = 3;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let q = det_vec(q_tokens * num_q_heads * head_dim, 801);
    let k_cache = det_vec(cache_len * num_kv_heads * head_dim, 802);
    let v_cache = det_vec(cache_len * num_kv_heads * head_dim, 803);
    let block_indices: Vec<i32> = vec![
        0, 2, -1, // token 0: blocks 0, 2 + sentinel -1 + tail [20]
        1, 3, 4, // token 1: blocks 1, 3, 4 + tail [20, 21]
        0, 1, 4, // token 2: blocks 0, 1, 4 + tail [20, 21, 22]
    ];
    let query_ends: Vec<i32> = vec![21, 22, 23];

    let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
    let k_buf = device.buffer_from_bytes(&f32_bytes(&k_cache)).unwrap();
    let v_buf = device.buffer_from_bytes(&f32_bytes(&v_cache)).unwrap();
    let blk_buf = device
        .buffer_from_bytes(&i32_bytes(&block_indices))
        .unwrap();
    let qe_buf = device.buffer_from_bytes(&i32_bytes(&query_ends)).unwrap();
    let out_buf = device.buffer(q.len() * 4).unwrap();

    let enc = device.encode().unwrap();
    encode_block_sparse_gqa(
        &enc,
        BlockSparseGqaShape::new(
            q_tokens,
            num_q_heads,
            num_kv_heads,
            head_dim,
            topk_blocks,
            block_size,
            cache_len,
            scale,
        )
        .unwrap(),
        &q_buf,
        &k_buf,
        &v_buf,
        &blk_buf,
        &qe_buf,
        &out_buf,
    )
    .unwrap();
    enc.finish().unwrap();
    let got_out = read_f32(&out_buf, q.len());

    // FP64 reference over selected blocks + incomplete tail.
    let mut ref_out = vec![0.0f32; q.len()];
    let gqa_factor = num_q_heads / num_kv_heads;
    for t in 0..q_tokens {
        let qe = query_ends[t] as usize;
        let tail_start = (qe / block_size) * block_size;
        let mut active_keys: Vec<usize> = Vec::new();
        for slot in 0..topk_blocks {
            let blk = block_indices[t * topk_blocks + slot];
            if blk >= 0 {
                for off in 0..block_size {
                    let pos = (blk as usize) * block_size + off;
                    if pos < qe && pos < cache_len {
                        active_keys.push(pos);
                    }
                }
            }
        }
        for pos in tail_start..qe.min(cache_len) {
            active_keys.push(pos);
        }
        for qh in 0..num_q_heads {
            let kvh = qh / gqa_factor;
            let q_base = (t * num_q_heads + qh) * head_dim;
            let mut logits = Vec::with_capacity(active_keys.len());
            let mut max_l = f64::NEG_INFINITY;
            for &pos in &active_keys {
                let k_base = (pos * num_kv_heads + kvh) * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q[q_base + d]) * f64::from(k_cache[k_base + d]);
                }
                let s = dot * f64::from(scale);
                max_l = max_l.max(s);
                logits.push(s);
            }
            let exps: Vec<f64> = logits.iter().map(|&s| (s - max_l).exp()).collect();
            let sum_exp: f64 = exps.iter().sum();
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for (&pos, &w) in active_keys.iter().zip(&exps) {
                    let v_base = (pos * num_kv_heads + kvh) * head_dim;
                    acc += (w / sum_exp) * f64::from(v_cache[v_base + d]);
                }
                ref_out[q_base + d] = acc as f32;
            }
        }
    }
    let err = max_abs_diff(&got_out, &ref_out);
    assert!(err < 1e-5, "block_sparse_gqa max_abs_diff={err}");
}

fn read_i32(buf: &Buffer, len: usize) -> Vec<i32> {
    let bytes = buf.read_range(0, len * 4).expect("read i32 buffer");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

fn cpu_select_topk_ref(
    scores: &[f32],
    tokens: usize,
    num_blocks: usize,
    topk_blocks: usize,
    block_size: usize,
    query_offset: usize,
    dense_only: bool,
) -> (Vec<i32>, Vec<i32>) {
    let mut block_indices = vec![-1i32; tokens * topk_blocks];
    let mut query_ends = Vec::with_capacity(tokens);
    for t in 0..tokens {
        let qe = query_offset + t + 1;
        let complete = qe / block_size;
        query_ends.push(qe as i32);
        let dst = &mut block_indices[t * topk_blocks..(t + 1) * topk_blocks];
        if dense_only || complete <= topk_blocks {
            for (slot, blk) in dst.iter_mut().take(complete).enumerate() {
                *blk = slot as i32;
            }
        } else {
            let avail = complete.min(num_blocks);
            if avail <= topk_blocks {
                for (slot, blk) in dst.iter_mut().take(avail).enumerate() {
                    *blk = slot as i32;
                }
            } else {
                let row = &scores[t * num_blocks..(t + 1) * num_blocks];
                let mut ranked: Vec<(usize, f32)> = (0..avail).map(|b| (b, row[b])).collect();
                ranked.sort_by(|&(ia, sa), &(ib, sb)| sb.total_cmp(&sa).then_with(|| ia.cmp(&ib)));
                let mut winners: Vec<i32> = ranked
                    .into_iter()
                    .take(topk_blocks)
                    .map(|(b, _)| b as i32)
                    .collect();
                winners.sort_unstable();
                for (slot, blk) in winners.into_iter().enumerate() {
                    dst[slot] = blk;
                }
            }
        }
    }
    (block_indices, query_ends)
}

#[test]
fn block_indexer_topk_matches_cpu_exact_across_ties_signed_zero_dense_and_large_kv() {
    let kernels = required_gated_hc_kernels();
    let device = Device::open(&kernels).expect("open Metal device for block_indexer_topk");

    // Case 1: Mixed dense + sparse boundary rows, heavy ties, -0.0 vs +0.0, -inf.
    {
        let tokens = 10usize;
        let block_size = 4usize;
        let topk_blocks = 8usize;
        let query_offset = 28usize; // complete spans 7..=9 (crosses dense->sparse boundary!)
        let num_blocks = (query_offset + tokens) / block_size; // 9
        let mut scores = vec![0.0f32; tokens * num_blocks];
        for t in 0..tokens {
            for b in 0..num_blocks {
                let v = match (t + b) % 5 {
                    0 => -0.0f32,
                    1 => 0.0f32,
                    2 => 1.25f32,
                    3 => 1.25f32, // tie!
                    _ => -0.5f32,
                };
                scores[t * num_blocks + b] = v;
            }
        }
        // Force row 8 all identical scores to stress tie-breaking across all slots.
        for b in 0..num_blocks {
            scores[8 * num_blocks + b] = 0.0f32;
        }
        // Force row 9 mix of -0.0 and +0.0 to prove IEEE total_cmp ordering (+0.0 > -0.0).
        for b in 0..num_blocks {
            scores[9 * num_blocks + b] = if b % 2 == 0 { -0.0f32 } else { 0.0f32 };
        }

        let sc_buf = device.buffer_from_bytes(&f32_bytes(&scores)).unwrap();
        let blk_buf = device.buffer(tokens * topk_blocks * 4).unwrap();
        let qe_buf = device.buffer(tokens * 4).unwrap();
        let enc = device.encode().unwrap();
        encode_block_indexer_topk(
            &enc,
            BlockIndexerTopkShape::new(
                tokens,
                num_blocks,
                topk_blocks,
                block_size,
                query_offset,
                false,
            )
            .unwrap(),
            &sc_buf,
            &blk_buf,
            &qe_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_blk = read_i32(&blk_buf, tokens * topk_blocks);
        let got_qe = read_i32(&qe_buf, tokens);
        let (ref_blk, ref_qe) = cpu_select_topk_ref(
            &scores,
            tokens,
            num_blocks,
            topk_blocks,
            block_size,
            query_offset,
            false,
        );
        assert_eq!(got_qe, ref_qe, "query_ends mismatch");
        assert_eq!(got_blk, ref_blk, "block_indices mismatch on mixed/tie case");
    }

    // Case 2: Large 128K-KV boundary (`num_blocks = 4096`, cached 16-key register path,
    // `topk_blocks = 512`, heavy quantized ties) plus `num_blocks = 4608 > 4096` uncached fallback.
    for num_blocks in [4096usize, 4608usize] {
        let tokens = 6usize;
        let block_size = 4usize;
        let topk_blocks = 512usize;
        let query_offset = num_blocks * block_size - tokens;
        let mut scores: Vec<f32> = det_vec(tokens * num_blocks, 4242 + num_blocks as u64)
            .into_iter()
            .map(|v| v * 4.0)
            .collect();
        // Quantize half the scores to create massive tie buckets across radix passes.
        for s in scores.iter_mut().step_by(2) {
            *s = (*s * 4.0).round() * 0.25;
        }
        let sc_buf = device.buffer_from_bytes(&f32_bytes(&scores)).unwrap();
        let blk_buf = device.buffer(tokens * topk_blocks * 4).unwrap();
        let qe_buf = device.buffer(tokens * 4).unwrap();
        let enc = device.encode().unwrap();
        encode_block_indexer_topk(
            &enc,
            BlockIndexerTopkShape::new(
                tokens,
                num_blocks,
                topk_blocks,
                block_size,
                query_offset,
                false,
            )
            .unwrap(),
            &sc_buf,
            &blk_buf,
            &qe_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_blk = read_i32(&blk_buf, tokens * topk_blocks);
        let got_qe = read_i32(&qe_buf, tokens);
        let (ref_blk, ref_qe) = cpu_select_topk_ref(
            &scores,
            tokens,
            num_blocks,
            topk_blocks,
            block_size,
            query_offset,
            false,
        );
        assert_eq!(got_qe, ref_qe);
        assert_eq!(
            got_blk, ref_blk,
            "sparse topk=512 mismatch for num_blocks={num_blocks}"
        );
    }

    // Case 3: `dense_only = true` fast path (does not read scores).
    {
        let tokens = 8usize;
        let topk_blocks = 16usize;
        let block_size = 4usize;
        let query_offset = 12usize;
        let dummy = device.buffer(4).unwrap();
        let blk_buf = device.buffer(tokens * topk_blocks * 4).unwrap();
        let qe_buf = device.buffer(tokens * 4).unwrap();
        let enc = device.encode().unwrap();
        encode_block_indexer_topk(
            &enc,
            BlockIndexerTopkShape::new(tokens, 0, topk_blocks, block_size, query_offset, true)
                .unwrap(),
            &dummy,
            &blk_buf,
            &qe_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_blk = read_i32(&blk_buf, tokens * topk_blocks);
        let got_qe = read_i32(&qe_buf, tokens);
        let (ref_blk, ref_qe) =
            cpu_select_topk_ref(&[], tokens, 0, topk_blocks, block_size, query_offset, true);
        assert_eq!(got_qe, ref_qe);
        assert_eq!(got_blk, ref_blk);
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_block_sparse_gqa_fp64(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    block_indices: &[i32],
    query_ends: &[i32],
    tokens: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    topk_blocks: usize,
    block_size: usize,
    cache_len: usize,
    scale: f32,
) -> Vec<f32> {
    let mut ref_out = vec![0.0f32; tokens * num_q_heads * head_dim];
    let gqa = num_q_heads / num_kv_heads;
    for t in 0..tokens {
        let qe = query_ends[t] as usize;
        let tail_start = (qe / block_size) * block_size;
        let mut active_keys: Vec<usize> = Vec::new();
        for slot in 0..topk_blocks {
            let blk = block_indices[t * topk_blocks + slot];
            if blk >= 0 {
                for off in 0..block_size {
                    let pos = (blk as usize) * block_size + off;
                    if pos < qe && pos < cache_len {
                        active_keys.push(pos);
                    }
                }
            }
        }
        for pos in tail_start..qe.min(cache_len) {
            active_keys.push(pos);
        }
        for qh in 0..num_q_heads {
            let kvh = qh / gqa;
            let q_base = (t * num_q_heads + qh) * head_dim;
            let mut logits = Vec::with_capacity(active_keys.len());
            let mut max_l = f64::NEG_INFINITY;
            for &pos in &active_keys {
                let k_base = (pos * num_kv_heads + kvh) * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q[q_base + d]) * f64::from(k_cache[k_base + d]);
                }
                let s = dot * f64::from(scale);
                max_l = max_l.max(s);
                logits.push(s);
            }
            let exps: Vec<f64> = logits.iter().map(|&s| (s - max_l).exp()).collect();
            let sum_exp: f64 = exps.iter().sum();
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for (&pos, &w) in active_keys.iter().zip(&exps) {
                    let v_base = (pos * num_kv_heads + kvh) * head_dim;
                    acc += (w / sum_exp) * f64::from(v_cache[v_base + d]);
                }
                ref_out[q_base + d] = acc as f32;
            }
        }
    }
    ref_out
}

#[test]
fn direct_kv_block_sparse_gqa_split_and_tensor_match_fp64_reference() {
    let mut kernels = required_gated_hc_kernels();
    kernels.extend_from_slice(STATE_CODEC_KERNELS);
    let device = Device::open(&kernels).expect("open Metal device for direct block_sparse_gqa");

    // Test both HD=256 (16Q/2KV = 8:1 GQA, exact Qwen4 geometry) and HD=128 (8Q/2KV = 4:1)
    // across decode (`tokens = 1`) and prefill (`tokens = 12`), dense + sparse, all 3 KV formats.
    for &(head_dim, num_q_heads, num_kv_heads, tokens, cache_len, topk_blocks) in &[
        (256usize, 16usize, 2usize, 1usize, 300usize, 32usize),
        (256usize, 16usize, 2usize, 12usize, 300usize, 32usize),
        (128usize, 8usize, 2usize, 10usize, 180usize, 24usize),
        (64usize, 4usize, 2usize, 4usize, 96usize, 12usize),
    ] {
        let block_size = 4usize;
        let kv_dim = num_kv_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q: Vec<f32> = det_vec(tokens * num_q_heads * head_dim, 710 + head_dim as u64)
            .into_iter()
            .map(|v| v * 0.4)
            .collect();
        let k_f32: Vec<f32> = det_vec(cache_len * kv_dim, 720 + tokens as u64)
            .into_iter()
            .map(|v| v * 0.4)
            .collect();
        let v_f32: Vec<f32> = det_vec(cache_len * kv_dim, 730 + cache_len as u64)
            .into_iter()
            .map(|v| v * 0.4)
            .collect();

        let mut block_indices = vec![-1i32; tokens * topk_blocks];
        let mut query_ends = Vec::with_capacity(tokens);
        for t in 0..tokens {
            // Mix dense and sparse queries in the same batch.
            let qe = if t == 0 && tokens > 1 {
                19usize // dense (< topk_blocks) + non-zero tail (3 tokens)
            } else {
                cache_len - tokens + t + 1
            };
            query_ends.push(qe as i32);
            let complete = qe / block_size;
            let dst = &mut block_indices[t * topk_blocks..(t + 1) * topk_blocks];
            if complete <= topk_blocks {
                for (slot, b) in dst.iter_mut().take(complete).enumerate() {
                    *b = slot as i32;
                }
            } else {
                // Deterministic strided selection strictly ascending.
                for (slot, b) in dst.iter_mut().enumerate() {
                    *b = ((slot * complete) / topk_blocks) as i32;
                }
            }
        }

        let ref_out = cpu_block_sparse_gqa_fp64(
            &q,
            &k_f32,
            &v_f32,
            &block_indices,
            &query_ends,
            tokens,
            num_q_heads,
            num_kv_heads,
            head_dim,
            topk_blocks,
            block_size,
            cache_len,
            scale,
        );

        let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
        let k_f32_buf = device.buffer_from_bytes(&f32_bytes(&k_f32)).unwrap();
        let v_f32_buf = device.buffer_from_bytes(&f32_bytes(&v_f32)).unwrap();
        let blk_buf = device
            .buffer_from_bytes(&i32_bytes(&block_indices))
            .unwrap();
        let qe_buf = device.buffer_from_bytes(&i32_bytes(&query_ends)).unwrap();

        let max_split_slots = 64 * tokens * num_q_heads;
        let partial_buf = device
            .buffer(block_sparse_split_partial_bytes(max_split_slots, head_dim))
            .unwrap();
        let meta_buf = device
            .buffer(block_sparse_split_meta_bytes(max_split_slots))
            .unwrap();
        let out_buf = device.buffer(q.len() * 4).unwrap();

        // Encode BF16 and Int8 KV caches using the exact production state codec.
        let bf16_row_bytes = kv_dim * 2;
        let k_bf16_buf = device.buffer(cache_len * bf16_row_bytes).unwrap();
        let v_bf16_buf = device.buffer(cache_len * bf16_row_bytes).unwrap();
        let i8_row_bytes = state_codec_i8_b32_layer_bytes(kv_dim).next_multiple_of(4);
        let i8_scales_off = state_codec_i8_b32_scales_offset(kv_dim);
        let k_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
        let v_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
        {
            let enc = device.encode().unwrap();
            let bf16_shape = StateCodecShape::packed_bf16(cache_len, kv_dim).unwrap();
            encode_state_codec_f32_to_bf16(&enc, bf16_shape, &k_f32_buf, 0, &k_bf16_buf, 0)
                .unwrap();
            encode_state_codec_f32_to_bf16(&enc, bf16_shape, &v_f32_buf, 0, &v_bf16_buf, 0)
                .unwrap();
            let i8_shape = StateCodecShape {
                layers: cache_len,
                elements_per_layer: kv_dim,
                state_layer_bytes: kv_dim * 4,
                encoded_layer_bytes: i8_row_bytes,
            };
            encode_state_codec_quantize_i8_b32(&enc, i8_shape, &k_f32_buf, 0, &k_i8_buf, 0)
                .unwrap();
            encode_state_codec_quantize_i8_b32(&enc, i8_shape, &v_f32_buf, 0, &v_i8_buf, 0)
                .unwrap();
            enc.finish().unwrap();
        }

        for &(kv_format, kv_row_bytes, scales_off, k_buf, v_buf, tol) in &[
            (
                KvFormat::Fp32,
                kv_dim * 4,
                0usize,
                &k_f32_buf,
                &v_f32_buf,
                1e-5f32,
            ),
            (
                KvFormat::Bf16,
                bf16_row_bytes,
                0usize,
                &k_bf16_buf,
                &v_bf16_buf,
                2e-3f32,
            ),
            (
                KvFormat::Int8,
                i8_row_bytes,
                i8_scales_off,
                &k_i8_buf,
                &v_i8_buf,
                4e-3f32,
            ),
        ] {
            let shape = BlockSparseGqaDirectShape::new(
                tokens,
                num_q_heads,
                num_kv_heads,
                head_dim,
                topk_blocks,
                block_size,
                cache_len,
                kv_format,
                kv_row_bytes,
                scales_off,
                scale,
            )
            .unwrap();

            // 1. Auto-routed direct dispatch (exercises TensorOps on Apple10 for prefill + SIMD Split-KV for decode/FP32).
            {
                let enc = device.encode().unwrap();
                encode_block_sparse_gqa_direct(
                    &enc,
                    shape,
                    &q_buf,
                    k_buf,
                    v_buf,
                    &blk_buf,
                    &qe_buf,
                    &out_buf,
                    &partial_buf,
                    &meta_buf,
                    max_split_slots,
                )
                .unwrap();
                enc.finish().unwrap();
                let got = read_f32(&out_buf, q.len());
                let err = max_abs_diff(&got, &ref_out);
                assert!(
                    err < tol,
                    "direct HD={head_dim} T={tokens} {kv_format:?} max_abs_diff={err} >= {tol}"
                );
            }

            // 2. Explicit SIMD Split-KV with forced multi-split (`splits = 8`).
            {
                let splits = 8usize;
                let bps = topk_blocks.div_ceil(splits).max(1);
                let enc = device.encode().unwrap();
                encode_block_sparse_gqa_split(
                    &enc,
                    shape,
                    &q_buf,
                    k_buf,
                    v_buf,
                    &blk_buf,
                    &qe_buf,
                    &out_buf,
                    &partial_buf,
                    &meta_buf,
                    splits,
                    bps,
                )
                .unwrap();
                enc.finish().unwrap();
                let got = read_f32(&out_buf, q.len());
                let err = max_abs_diff(&got, &ref_out);
                assert!(
                    err < tol,
                    "simd-split(8) HD={head_dim} T={tokens} {kv_format:?} max_abs_diff={err} >= {tol}"
                );
            }

            // 3. Explicit Apple10 Metal 4 TensorOps (`splits = 1` AND `splits = 4`) when supported.
            if device.supports_block_sparse_tensor()
                && matches!(head_dim, 128 | 256)
                && matches!(kv_format, KvFormat::Bf16 | KvFormat::Int8)
            {
                for splits in [1usize, 4usize] {
                    let bps = topk_blocks.div_ceil(splits).max(1);
                    let enc = device.encode().unwrap();
                    encode_block_sparse_gqa_tensor(
                        &enc,
                        shape,
                        &q_buf,
                        k_buf,
                        v_buf,
                        &blk_buf,
                        &qe_buf,
                        &out_buf,
                        &partial_buf,
                        &meta_buf,
                        splits,
                        bps,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got = read_f32(&out_buf, q.len());
                    let err = max_abs_diff(&got, &ref_out);
                    assert!(
                        err < tol,
                        "tensor(splits={splits}) HD={head_dim} T={tokens} {kv_format:?} max_abs_diff={err} >= {tol}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "hardware microbenchmark for Apple Silicon block-sparse GQA tuning"]
fn bench_block_sparse_gqa_16k_apple10() {
    use std::time::Instant;

    let mut kernels = required_gated_hc_kernels();
    kernels.extend_from_slice(STATE_CODEC_KERNELS);
    let device = Device::open(&kernels).expect("open Metal device for microbench");

    let num_q_heads = 16usize;
    let num_kv_heads = 2usize;
    let head_dim = 256usize;
    let kv_dim = num_kv_heads * head_dim;
    let cache_len = 16_384usize;
    let block_size = 4usize;
    let topk_blocks = 512usize;
    let num_blocks = cache_len / block_size;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let k_f32: Vec<f32> = det_vec(cache_len * kv_dim, 9001)
        .into_iter()
        .map(|v| v * 0.3)
        .collect();
    let v_f32: Vec<f32> = det_vec(cache_len * kv_dim, 9002)
        .into_iter()
        .map(|v| v * 0.3)
        .collect();
    let k_f32_buf = device.buffer_from_bytes(&f32_bytes(&k_f32)).unwrap();
    let v_f32_buf = device.buffer_from_bytes(&f32_bytes(&v_f32)).unwrap();

    let bf16_row_bytes = kv_dim * 2;
    let k_bf16_buf = device.buffer(cache_len * bf16_row_bytes).unwrap();
    let v_bf16_buf = device.buffer(cache_len * bf16_row_bytes).unwrap();
    let i8_row_bytes = state_codec_i8_b32_layer_bytes(kv_dim).next_multiple_of(4);
    let i8_scales_off = state_codec_i8_b32_scales_offset(kv_dim);
    let k_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
    let v_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
    {
        let enc = device.encode().unwrap();
        let bf16_shape = StateCodecShape::packed_bf16(cache_len, kv_dim).unwrap();
        encode_state_codec_f32_to_bf16(&enc, bf16_shape, &k_f32_buf, 0, &k_bf16_buf, 0).unwrap();
        encode_state_codec_f32_to_bf16(&enc, bf16_shape, &v_f32_buf, 0, &v_bf16_buf, 0).unwrap();
        let i8_shape = StateCodecShape {
            layers: cache_len,
            elements_per_layer: kv_dim,
            state_layer_bytes: kv_dim * 4,
            encoded_layer_bytes: i8_row_bytes,
        };
        encode_state_codec_quantize_i8_b32(&enc, i8_shape, &k_f32_buf, 0, &k_i8_buf, 0).unwrap();
        encode_state_codec_quantize_i8_b32(&enc, i8_shape, &v_f32_buf, 0, &v_i8_buf, 0).unwrap();
        enc.finish().unwrap();
    }

    let max_tokens = 512usize;
    let q_all: Vec<f32> = det_vec(max_tokens * num_q_heads * head_dim, 9003)
        .into_iter()
        .map(|v| v * 0.3)
        .collect();
    let mut blk_all = vec![0i32; max_tokens * topk_blocks];
    let mut qe_all = vec![0i32; max_tokens];
    for t in 0..max_tokens {
        let qe = cache_len - max_tokens + t + 1;
        qe_all[t] = qe as i32;
        let complete = qe / block_size;
        for s in 0..topk_blocks {
            blk_all[t * topk_blocks + s] = ((s * complete + (t % 7)) % complete) as i32;
        }
        blk_all[t * topk_blocks..(t + 1) * topk_blocks].sort_unstable();
    }
    let q_buf = device.buffer_from_bytes(&f32_bytes(&q_all)).unwrap();
    let blk_buf = device.buffer_from_bytes(&i32_bytes(&blk_all)).unwrap();
    let qe_buf = device.buffer_from_bytes(&i32_bytes(&qe_all)).unwrap();
    let out_buf = device
        .buffer(max_tokens * num_q_heads * head_dim * 4)
        .unwrap();
    let max_split_slots = 128 * 16 * num_q_heads;
    let partial_buf = device
        .buffer(block_sparse_split_partial_bytes(max_split_slots, head_dim))
        .unwrap();
    let meta_buf = device
        .buffer(block_sparse_split_meta_bytes(max_split_slots))
        .unwrap();

    // Benchmark indexer score + top-k at 16K (num_blocks=4096, topk=512).
    let idx_q = det_vec(max_tokens * 4 * 128, 9004);
    let idx_k = det_vec(num_blocks * 128, 9005);
    let idx_q_buf = device.buffer_from_bytes(&f32_bytes(&idx_q)).unwrap();
    let idx_k_buf = device.buffer_from_bytes(&f32_bytes(&idx_k)).unwrap();
    let scores_buf = device.buffer(max_tokens * num_blocks * 4).unwrap();

    for &tokens in &[1usize, 512usize] {
        // Warmup
        for _ in 0..3 {
            let enc = device.encode().unwrap();
            encode_block_indexer_score(
                &enc,
                BlockIndexerScoreShape::new(tokens, 4, 128, num_blocks, 4, cache_len - tokens)
                    .unwrap(),
                &idx_q_buf,
                &idx_k_buf,
                &scores_buf,
            )
            .unwrap();
            encode_block_indexer_topk(
                &enc,
                BlockIndexerTopkShape::new(
                    tokens,
                    num_blocks,
                    topk_blocks,
                    4,
                    cache_len - tokens,
                    false,
                )
                .unwrap(),
                &scores_buf,
                &blk_buf,
                &qe_buf,
            )
            .unwrap();
            enc.finish().unwrap();
        }
        let iters = 10;
        let t0 = Instant::now();
        let enc = device.encode().unwrap();
        for _ in 0..iters {
            encode_block_indexer_score(
                &enc,
                BlockIndexerScoreShape::new(tokens, 4, 128, num_blocks, 4, cache_len - tokens)
                    .unwrap(),
                &idx_q_buf,
                &idx_k_buf,
                &scores_buf,
            )
            .unwrap();
            encode_block_indexer_topk(
                &enc,
                BlockIndexerTopkShape::new(
                    tokens,
                    num_blocks,
                    topk_blocks,
                    4,
                    cache_len - tokens,
                    false,
                )
                .unwrap(),
                &scores_buf,
                &blk_buf,
                &qe_buf,
            )
            .unwrap();
        }
        enc.finish().unwrap();
        let ms_10l = t0.elapsed().as_secs_f64() * 1000.0; // iters == 10 == 10 QSA layers!
        eprintln!("[BENCH] indexer(score+topk) 16K T={tokens:3}: {ms_10l:.2} ms (10 layers)");
    }

    for &tokens in &[1usize, 4, 8, 16, 64, 512] {
        for &(label, kv_fmt, kv_rb, sc_off, k_b, v_b) in &[
            (
                "bf16",
                KvFormat::Bf16,
                bf16_row_bytes,
                0usize,
                &k_bf16_buf,
                &v_bf16_buf,
            ),
            (
                "int8",
                KvFormat::Int8,
                i8_row_bytes,
                i8_scales_off,
                &k_i8_buf,
                &v_i8_buf,
            ),
        ] {
            let shape = BlockSparseGqaDirectShape::new(
                tokens,
                num_q_heads,
                num_kv_heads,
                head_dim,
                topk_blocks,
                block_size,
                cache_len,
                kv_fmt,
                kv_rb,
                sc_off,
                scale,
            )
            .unwrap();

            let simd_splits = if tokens == 1 {
                64
            } else if tokens <= 8 {
                128usize.div_ceil(tokens * num_kv_heads).min(64)
            } else {
                1
            };
            let simd_bps = topk_blocks.div_ceil(simd_splits);

            // Warmup + time 10 layers of SIMD Split-KV
            for _ in 0..2 {
                let enc = device.encode().unwrap();
                encode_block_sparse_gqa_split(
                    &enc,
                    shape,
                    &q_buf,
                    k_b,
                    v_b,
                    &blk_buf,
                    &qe_buf,
                    &out_buf,
                    &partial_buf,
                    &meta_buf,
                    simd_splits,
                    simd_bps,
                )
                .unwrap();
                enc.finish().unwrap();
            }
            let t0 = Instant::now();
            let enc = device.encode().unwrap();
            for _ in 0..10 {
                encode_block_sparse_gqa_split(
                    &enc,
                    shape,
                    &q_buf,
                    k_b,
                    v_b,
                    &blk_buf,
                    &qe_buf,
                    &out_buf,
                    &partial_buf,
                    &meta_buf,
                    simd_splits,
                    simd_bps,
                )
                .unwrap();
            }
            enc.finish().unwrap();
            let simd_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let tensor_splits = if tokens == 1 {
                64
            } else if tokens <= 8 {
                128usize.div_ceil(tokens * num_kv_heads).min(64)
            } else {
                1
            };
            let tensor_bps = topk_blocks.div_ceil(tensor_splits);

            // Warmup + time 10 layers of TensorOps
            for _ in 0..2 {
                let enc = device.encode().unwrap();
                encode_block_sparse_gqa_tensor(
                    &enc,
                    shape,
                    &q_buf,
                    k_b,
                    v_b,
                    &blk_buf,
                    &qe_buf,
                    &out_buf,
                    &partial_buf,
                    &meta_buf,
                    tensor_splits,
                    tensor_bps,
                )
                .unwrap();
                enc.finish().unwrap();
            }
            let t1 = Instant::now();
            let enc = device.encode().unwrap();
            for _ in 0..10 {
                encode_block_sparse_gqa_tensor(
                    &enc,
                    shape,
                    &q_buf,
                    k_b,
                    v_b,
                    &blk_buf,
                    &qe_buf,
                    &out_buf,
                    &partial_buf,
                    &meta_buf,
                    tensor_splits,
                    tensor_bps,
                )
                .unwrap();
            }
            enc.finish().unwrap();
            let tensor_ms = t1.elapsed().as_secs_f64() * 1000.0;

            eprintln!(
                "[BENCH] 16K 10L {label} T={tokens:3}: simd(s={simd_splits:2})={simd_ms:6.2} ms | tensor(s={tensor_splits:2})={tensor_ms:6.2} ms"
            );
        }
    }
}

#[test]
fn fused_hc_split_inject_rmsnorm_up_q4_and_gdn_hd128_parity_and_negative_controls() {
    let device = Device::open(&required_gated_hc_kernels()).expect("open Metal device");

    // 1. Negative controls on shape constructors.
    assert!(HcSplitSiluInjectShape::new(0, 256, 4, 260, 0.25).is_err());
    assert!(HcSplitSiluInjectShape::new(2, 256, 4, 258, 0.25).is_err());
    assert!(HcInjectRmsNormShape::new(0, 4, 2048, 1e-6).is_err());
    assert!(HcInjectRmsNormShape::new(2, 4, 2048, 0.0).is_err());
    assert!(HcUpGatedMixQ4Shape::new(4, 2048, 96).is_err());
    assert!(HcUpGatedMixQ4Shape::new(9, 2048, 256).is_err());
    assert!(GdnDecodePrepShape::new(8192, 32, 16, 64, 1e-6).is_err());

    // 2. `hc_split_silu_inject_gate_f32` vs `hc_silu_scale_f32 + hc_inject_gate_f32`.
    let tokens = 7usize;
    let lowrank = 256usize;
    let hc_count = 4usize;
    let stride = lowrank + hc_count;
    let scale = 0.25f32;
    let down_raw = det_vec(tokens * stride, 9001);
    let down_buf = device.buffer_from_bytes(&f32_bytes(&down_raw)).unwrap();
    let act_ref = device.buffer(tokens * lowrank * 4).unwrap();
    let inj_ref = device.buffer(tokens * hc_count * 4).unwrap();
    let act_fused = device.buffer(tokens * lowrank * 4).unwrap();
    let inj_fused = device.buffer(tokens * hc_count * 4).unwrap();

    let enc = device.encode().unwrap();
    encode_hc_silu_scale(
        &enc,
        StridedUnaryScaleShape::new(tokens, lowrank, stride, 0, scale).unwrap(),
        &down_buf,
        &act_ref,
    )
    .unwrap();
    encode_hc_inject_gate(
        &enc,
        StridedUnaryScaleShape::new(tokens, hc_count, stride, lowrank, scale).unwrap(),
        &down_buf,
        &inj_ref,
    )
    .unwrap();
    encode_hc_split_silu_inject_gate(
        &enc,
        HcSplitSiluInjectShape::new(tokens, lowrank, hc_count, stride, scale).unwrap(),
        &down_buf,
        &act_fused,
        &inj_fused,
    )
    .unwrap();
    enc.finish().unwrap();

    let diff_act = read_f32(&act_ref, tokens * lowrank)
        .iter()
        .zip(read_f32(&act_fused, tokens * lowrank).iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let diff_inj = read_f32(&inj_ref, tokens * hc_count)
        .iter()
        .zip(read_f32(&inj_fused, tokens * hc_count).iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_act < 1e-6, "hc_split_silu act diff {diff_act}");
    assert!(diff_inj < 1e-6, "hc_split_silu inj diff {diff_inj}");

    // 3. `hc_inject_scale_add_rmsnorm_f32` vs `hc_inject_scale_add_f32 + grouped_rmsnorm_f32`.
    let hidden = 2048usize;
    let hc_hidden = hc_count * hidden;
    let eps = 1e-6f32;
    let hyper_in = det_vec(tokens * hc_hidden, 9002);
    let branch = det_vec(tokens * hidden, 9003);
    let inj_w = det_vec(tokens * hc_count, 9004);
    let norm_w: Vec<f32> = det_vec(hc_hidden, 9005)
        .into_iter()
        .map(|v| 1.0 + 0.1 * v)
        .collect();

    let hyper_in_b = device.buffer_from_bytes(&f32_bytes(&hyper_in)).unwrap();
    let branch_b = device.buffer_from_bytes(&f32_bytes(&branch)).unwrap();
    let inj_w_b = device.buffer_from_bytes(&f32_bytes(&inj_w)).unwrap();
    let norm_w_b = device.buffer_from_bytes(&f32_bytes(&norm_w)).unwrap();
    let hyper_ref = device.buffer(tokens * hc_hidden * 4).unwrap();
    let norm_ref = device.buffer(tokens * hc_hidden * 4).unwrap();
    let hyper_fused = device.buffer(tokens * hc_hidden * 4).unwrap();
    let norm_fused = device.buffer(tokens * hc_hidden * 4).unwrap();

    let enc = device.encode().unwrap();
    encode_hc_inject_scale_add(
        &enc,
        HcGatedMixShape::new(tokens, hc_count, hidden).unwrap(),
        &hyper_in_b,
        &branch_b,
        &inj_w_b,
        &hyper_ref,
    )
    .unwrap();
    encode_grouped_rmsnorm(
        &enc,
        GroupedRmsNormShape::new(tokens, hc_count, hidden, eps).unwrap(),
        &hyper_ref,
        &norm_w_b,
        &norm_ref,
    )
    .unwrap();
    encode_hc_inject_scale_add_rmsnorm(
        &enc,
        HcInjectRmsNormShape::new(tokens, hc_count, hidden, eps).unwrap(),
        &hyper_in_b,
        &branch_b,
        &inj_w_b,
        &norm_w_b,
        &hyper_fused,
        &norm_fused,
    )
    .unwrap();
    enc.finish().unwrap();

    let diff_hyper = read_f32(&hyper_ref, tokens * hc_hidden)
        .iter()
        .zip(read_f32(&hyper_fused, tokens * hc_hidden).iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let diff_norm = read_f32(&norm_ref, tokens * hc_hidden)
        .iter()
        .zip(read_f32(&norm_fused, tokens * hc_hidden).iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_hyper < 1e-6,
        "hc_inject_rmsnorm hyper diff {diff_hyper}"
    );
    assert!(diff_norm < 5e-6, "hc_inject_rmsnorm norm diff {diff_norm}");

    // 4. `hc_up_gated_mix_q4_g64_r1_f32` vs FP64 Q4G64 dequant + gated mix.
    let x_r1 = det_vec(lowrank, 9006);
    let normed_r1 = det_vec(hc_hidden, 9007);
    let groups = lowrank / 64;
    let words_per_row = lowrank / 8;
    let mut w_words = vec![0u32; hc_hidden * words_per_row];
    for (i, w) in w_words.iter_mut().enumerate() {
        *w = (i as u32)
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add(0x1234_5678);
    }
    let scales_u16: Vec<u16> = det_vec(hc_hidden * groups, 9008)
        .into_iter()
        .map(|v| f32_to_bf16(0.02 * v.abs() + 0.005))
        .collect();
    let biases_u16: Vec<u16> = det_vec(hc_hidden * groups, 9009)
        .into_iter()
        .map(|v| f32_to_bf16(0.03 * v))
        .collect();

    let mut cpu_mixed = vec![0.0f32; hidden];
    for (d, dst) in cpu_mixed.iter_mut().enumerate().take(hidden) {
        let mut acc_stream = 0.0f64;
        for s in 0..hc_count {
            let row = s * hidden + d;
            let mut dot = 0.0f64;
            for g in 0..groups {
                let sc = bf16_to_f64(scales_u16[row * groups + g]);
                let bi = bf16_to_f64(biases_u16[row * groups + g]);
                for wi in 0..8 {
                    let word = w_words[row * words_per_row + g * 8 + wi];
                    for nib in 0..8 {
                        let q = ((word >> (nib * 4)) & 0xF) as f64;
                        let wv = sc * q + bi;
                        dot += wv * (x_r1[g * 64 + wi * 8 + nib] as f64);
                    }
                }
            }
            let gate = 1.0 / (1.0 + (-dot).exp());
            acc_stream += (normed_r1[row] as f64) * gate;
        }
        *dst = (acc_stream / (hc_count as f64)) as f32;
    }

    let mut w_bytes = Vec::with_capacity(w_words.len() * 4);
    for &w in &w_words {
        w_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut s_bytes = Vec::with_capacity(scales_u16.len() * 2);
    for &s in &scales_u16 {
        s_bytes.extend_from_slice(&s.to_le_bytes());
    }
    let mut b_bytes = Vec::with_capacity(biases_u16.len() * 2);
    for &b in &biases_u16 {
        b_bytes.extend_from_slice(&b.to_le_bytes());
    }

    let x_b = device.buffer_from_bytes(&f32_bytes(&x_r1)).unwrap();
    let n_b = device.buffer_from_bytes(&f32_bytes(&normed_r1)).unwrap();
    let wp_b = device.buffer_from_bytes(&w_bytes).unwrap();
    let ws_b = device.buffer_from_bytes(&s_bytes).unwrap();
    let wb_b = device.buffer_from_bytes(&b_bytes).unwrap();
    let mixed_gpu = device.buffer(hidden * 4).unwrap();

    let enc = device.encode().unwrap();
    encode_hc_up_gated_mix_q4_g64_r1(
        &enc,
        HcUpGatedMixQ4Shape::new(hc_count, hidden, lowrank).unwrap(),
        &x_b,
        &n_b,
        &wp_b,
        &ws_b,
        &wb_b,
        &mixed_gpu,
    )
    .unwrap();
    enc.finish().unwrap();

    let gpu_r1 = read_f32(&mixed_gpu, hidden);
    let diff_up = cpu_mixed
        .iter()
        .zip(gpu_r1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff_up < 5e-5,
        "hc_up_gated_mix_q4_g64_r1 max diff {diff_up}"
    );
    // Negative control: perturbing one element must violate tolerance.
    let mut perturbed = gpu_r1.clone();
    perturbed[0] += 0.01;
    let bad_diff = cpu_mixed
        .iter()
        .zip(perturbed.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(bad_diff >= 5e-5);

    // 5. `gdn_decode_prep_f32` + `gdn_norm_sigmoid_f32` vs FP64 CPU reference.
    let hk = 16usize;
    let hv = 32usize;
    let hd = 128usize;
    let conv_dim = 2 * hk * hd + hv * hd;
    let val_dim = hv * hd;
    let qkv_in = det_vec(conv_dim, 9010);
    let a_in = det_vec(hv, 9011);
    let b_in = det_vec(hv, 9012);
    let a_log = det_vec(hv, 9013);
    let dt_bias = det_vec(hv, 9014);
    let conv_state_init = det_vec(3 * conv_dim, 9015);
    let conv_w_u16: Vec<u16> = det_vec(conv_dim * 4, 9016)
        .into_iter()
        .map(|v| f32_to_bf16(0.25 * v))
        .collect();
    let mut conv_w_bytes = Vec::with_capacity(conv_w_u16.len() * 2);
    for &u in &conv_w_u16 {
        conv_w_bytes.extend_from_slice(&u.to_le_bytes());
    }

    let mut cpu_conv = vec![0.0f32; conv_dim];
    let mut cpu_state_after = vec![0.0f32; 3 * conv_dim];
    for c in 0..conv_dim {
        let s0 = conv_state_init[c] as f64;
        let s1 = conv_state_init[conv_dim + c] as f64;
        let s2 = conv_state_init[2 * conv_dim + c] as f64;
        let x3 = qkv_in[c] as f64;
        cpu_state_after[c] = s1 as f32;
        cpu_state_after[conv_dim + c] = s2 as f32;
        cpu_state_after[2 * conv_dim + c] = x3 as f32;
        let acc = s0 * bf16_to_f64(conv_w_u16[c * 4])
            + s1 * bf16_to_f64(conv_w_u16[c * 4 + 1])
            + s2 * bf16_to_f64(conv_w_u16[c * 4 + 2])
            + x3 * bf16_to_f64(conv_w_u16[c * 4 + 3]);
        cpu_conv[c] = (acc / (1.0 + (-acc).exp())) as f32;
    }
    let inv_sqrt_d = 1.0f64 / (hd as f64).sqrt();
    for part in 0..2 {
        let base = part * hk * hd;
        let num = if part == 0 { inv_sqrt_d } else { 1.0 };
        for h_idx in 0..hk {
            let sl = &mut cpu_conv[base + h_idx * hd..base + (h_idx + 1) * hd];
            let sum_sq: f64 = sl.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let scale_qk = num / (sum_sq + 1e-6).sqrt();
            for v in sl.iter_mut() {
                *v = ((*v as f64) * scale_qk) as f32;
            }
        }
    }
    let mut cpu_g = vec![0.0f32; hv];
    let mut cpu_beta = vec![0.0f32; hv];
    for i in 0..hv {
        let x = (a_in[i] as f64) + (dt_bias[i] as f64);
        let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
        cpu_g[i] = (-(a_log[i] as f64).exp() * sp).exp() as f32;
        cpu_beta[i] = (1.0 / (1.0 + (-(b_in[i] as f64)).exp())) as f32;
    }

    let qkv_b = device.buffer_from_bytes(&f32_bytes(&qkv_in)).unwrap();
    let a_b = device.buffer_from_bytes(&f32_bytes(&a_in)).unwrap();
    let b_b = device.buffer_from_bytes(&f32_bytes(&b_in)).unwrap();
    let alog_b = device.buffer_from_bytes(&f32_bytes(&a_log)).unwrap();
    let dt_b = device.buffer_from_bytes(&f32_bytes(&dt_bias)).unwrap();
    let cw_b = device.buffer_from_bytes(&conv_w_bytes).unwrap();
    let cs_b = device
        .buffer_from_bytes(&f32_bytes(&conv_state_init))
        .unwrap();
    let cout_b = device.buffer(conv_dim * 4).unwrap();
    let gout_b = device.buffer(hv * 4).unwrap();
    let bout_b = device.buffer(hv * 4).unwrap();

    let delta_in = det_vec(val_dim, 9017);
    let z_in = det_vec(val_dim, 9018);
    let gdn_nw: Vec<f32> = det_vec(hd, 9019)
        .into_iter()
        .map(|v| 1.0 + 0.1 * v)
        .collect();
    let mut cpu_gated = vec![0.0f32; val_dim];
    for h_idx in 0..hv {
        let base = h_idx * hd;
        let mean_sq: f64 = delta_in[base..base + hd]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / (hd as f64);
        let inv_rms = 1.0 / (mean_sq + 1e-6).sqrt();
        for d in 0..hd {
            let normed = (delta_in[base + d] as f64) * inv_rms * (gdn_nw[d] as f64);
            let sig = 1.0 / (1.0 + (-(z_in[base + d] as f64)).exp());
            cpu_gated[base + d] = (normed * sig) as f32;
        }
    }
    let delta_b = device.buffer_from_bytes(&f32_bytes(&delta_in)).unwrap();
    let z_b = device.buffer_from_bytes(&f32_bytes(&z_in)).unwrap();
    let nw_b = device.buffer_from_bytes(&f32_bytes(&gdn_nw)).unwrap();
    let gated_b = device.buffer(val_dim * 4).unwrap();

    let enc = device.encode().unwrap();
    encode_gdn_decode_prep_f32(
        &enc,
        GdnDecodePrepShape::new(conv_dim, hv, hk, hd, 1e-6).unwrap(),
        &qkv_b,
        &a_b,
        &b_b,
        &cw_b,
        &alog_b,
        &dt_b,
        &cout_b,
        &cs_b,
        &gout_b,
        &bout_b,
    )
    .unwrap();
    encode_gdn_norm_sigmoid_f32(&enc, 1, hv, hd, 1e-6, &delta_b, &z_b, None, &nw_b, &gated_b)
        .unwrap();
    enc.finish().unwrap();

    let max_d = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    assert!(max_d(&cpu_conv, &read_f32(&cout_b, conv_dim)) < 1e-5);
    assert!(max_d(&cpu_state_after, &read_f32(&cs_b, 3 * conv_dim)) < 1e-6);
    assert!(max_d(&cpu_g, &read_f32(&gout_b, hv)) < 1e-5);
    assert!(max_d(&cpu_beta, &read_f32(&bout_b, hv)) < 1e-5);
    assert!(max_d(&cpu_gated, &read_f32(&gated_b, val_dim)) < 1e-5);
}

#[test]
fn pass2_hc_down_inject_r1_and_mxu_f16_g64_epilogue_parity_and_negative_controls() {
    let mut kernels = required_gated_hc_kernels();
    for &k in QUANT_TENSOR_KERNELS {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    let device = Device::open(&kernels).expect("open Metal device");
    let max_d = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    // 1. `hc_down_inject_q4_g64_r1_f32` (both Folded `inject_streams=4` and MixOnly `inject_streams=0`).
    let lowrank = 256usize;
    let hc_count = 4usize;
    let hidden = 512usize;
    let hc_hidden = hc_count * hidden;
    let out_rows = lowrank + hc_count;
    let groups = hc_hidden / 64;
    let inv_scale = 0.25f32;
    let normed_x = det_vec(hc_hidden, 9101);
    let scales_u16: Vec<u16> = det_vec(out_rows * groups, 9102)
        .into_iter()
        .map(|v| f32_to_bf16(0.02 * v.abs() + 0.005))
        .collect();
    let biases_u16: Vec<u16> = det_vec(out_rows * groups, 9103)
        .into_iter()
        .map(|v| f32_to_bf16(0.01 * v))
        .collect();
    let mut w_words = vec![0u32; out_rows * (hc_hidden / 8)];
    for (idx, w) in w_words.iter_mut().enumerate() {
        let mut s = (idx as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(777);
        let mut packed = 0u32;
        for nib in 0..8 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let q = ((s >> 60) & 0xF) as u32;
            packed |= q << (nib * 4);
        }
        *w = packed;
    }

    let mut cpu_down = vec![0.0f32; lowrank];
    let mut cpu_inj = vec![0.0f32; hc_count];
    for r in 0..out_rows {
        let mut dot = 0.0f64;
        for g in 0..groups {
            let sc = bf16_to_f64(scales_u16[r * groups + g]);
            let bi = bf16_to_f64(biases_u16[r * groups + g]);
            for wi in 0..8 {
                let word = w_words[r * (hc_hidden / 8) + g * 8 + wi];
                for nib in 0..8 {
                    let q = ((word >> (nib * 4)) & 0xF) as f64;
                    let wv = sc * q + bi;
                    dot += wv * (normed_x[g * 64 + wi * 8 + nib] as f64);
                }
            }
        }
        let v = dot * (inv_scale as f64);
        if r < lowrank {
            cpu_down[r] = (v / (1.0 + (-v).exp())) as f32;
        } else {
            cpu_inj[r - lowrank] = (2.0 / (1.0 + (-v).exp())) as f32;
        }
    }

    let mut w_bytes = Vec::with_capacity(w_words.len() * 4);
    for &w in &w_words {
        w_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut s_bytes = Vec::with_capacity(scales_u16.len() * 2);
    for &s in &scales_u16 {
        s_bytes.extend_from_slice(&s.to_le_bytes());
    }
    let mut b_bytes = Vec::with_capacity(biases_u16.len() * 2);
    for &b in &biases_u16 {
        b_bytes.extend_from_slice(&b.to_le_bytes());
    }

    let nx_b = device.buffer_from_bytes(&f32_bytes(&normed_x)).unwrap();
    let wp_b = device.buffer_from_bytes(&w_bytes).unwrap();
    let ws_b = device.buffer_from_bytes(&s_bytes).unwrap();
    let wb_b = device.buffer_from_bytes(&b_bytes).unwrap();
    let down_b = device.buffer(lowrank * 4).unwrap();
    let inj_b = device.buffer(hc_count * 4).unwrap();

    // Negative control: unaligned input offset rejected.
    let unaligned_nx = device.buffer_view(&nx_b, 4, (hc_hidden - 1) * 4).unwrap();
    let enc_bad = device.encode().unwrap();
    assert!(encode_hc_down_inject_q4_g64_r1(
        &enc_bad,
        lowrank,
        hc_count,
        hc_hidden,
        inv_scale,
        &unaligned_nx,
        &wp_b,
        &ws_b,
        &wb_b,
        &down_b,
        Some(&inj_b),
    )
    .is_err());
    drop(enc_bad);

    let enc = device.encode().unwrap();
    encode_hc_down_inject_q4_g64_r1(
        &enc,
        lowrank,
        hc_count,
        hc_hidden,
        inv_scale,
        &nx_b,
        &wp_b,
        &ws_b,
        &wb_b,
        &down_b,
        Some(&inj_b),
    )
    .unwrap();
    enc.finish().unwrap();

    assert!(max_d(&cpu_down, &read_f32(&down_b, lowrank)) < 5e-5);
    assert!(max_d(&cpu_inj, &read_f32(&inj_b, hc_count)) < 5e-5);

    // 2. Exact MXU `(half, float2 scales)` parity against `encode_f32_to_f16_g64` for all 3 Pass-2 epilogues.
    let tokens = 6usize;
    let padded_rows = tokens.next_multiple_of(64);
    let hyper_in = det_vec(tokens * hc_hidden, 9110);
    let branch_in = det_vec(tokens * hidden, 9111);
    let inj_in = det_vec(tokens * hc_count, 9112);
    let norm_w: Vec<f32> = det_vec(hc_hidden, 9113)
        .into_iter()
        .map(|v| 1.0 + 0.1 * v)
        .collect();
    let down_raw = det_vec(tokens * (lowrank + hc_count), 9114);
    let up_raw = det_vec(tokens * hc_hidden, 9115);

    let h_b = device.buffer_from_bytes(&f32_bytes(&hyper_in)).unwrap();
    let br_b = device.buffer_from_bytes(&f32_bytes(&branch_in)).unwrap();
    let iw_b = device.buffer_from_bytes(&f32_bytes(&inj_in)).unwrap();
    let nw_b = device.buffer_from_bytes(&f32_bytes(&norm_w)).unwrap();
    let dr_b = device.buffer_from_bytes(&f32_bytes(&down_raw)).unwrap();
    let ur_b = device.buffer_from_bytes(&f32_bytes(&up_raw)).unwrap();

    let hout_ref = device.buffer(tokens * hc_hidden * 4).unwrap();
    let nout_ref = device.buffer(tokens * hc_hidden * 4).unwrap();
    let nh_ref = device.buffer(padded_rows * hc_hidden * 2).unwrap();
    let ns_ref = device.buffer(padded_rows * (hc_hidden / 64) * 8).unwrap();

    let hout_got = device.buffer(tokens * hc_hidden * 4).unwrap();
    let nout_got = device.buffer(tokens * hc_hidden * 4).unwrap();
    let nh_got = device.buffer(padded_rows * hc_hidden * 2).unwrap();
    let ns_got = device.buffer(padded_rows * (hc_hidden / 64) * 8).unwrap();

    let dact_ref = device.buffer(tokens * lowrank * 4).unwrap();
    let iout_ref = device.buffer(tokens * hc_count * 4).unwrap();
    let dh_ref = device.buffer(padded_rows * lowrank * 2).unwrap();
    let ds_ref = device.buffer(padded_rows * (lowrank / 64) * 8).unwrap();
    let dh_got = device.buffer(padded_rows * lowrank * 2).unwrap();
    let ds_got = device.buffer(padded_rows * (lowrank / 64) * 8).unwrap();
    let iout_got = device.buffer(tokens * hc_count * 4).unwrap();

    let mix_ref = device.buffer(tokens * hidden * 4).unwrap();
    let mh_ref = device.buffer(padded_rows * hidden * 2).unwrap();
    let ms_ref = device.buffer(padded_rows * (hidden / 64) * 8).unwrap();
    let mix_got = device.buffer(tokens * hidden * 4).unwrap();
    let mh_got = device.buffer(padded_rows * hidden * 2).unwrap();
    let ms_got = device.buffer(padded_rows * (hidden / 64) * 8).unwrap();

    let irms_shape = HcInjectRmsNormShape::new(tokens, hc_count, hidden, 1e-6).unwrap();
    let split_shape =
        HcSplitSiluInjectShape::new(tokens, lowrank, hc_count, lowrank + hc_count, inv_scale)
            .unwrap();
    let mix_shape = HcGatedMixShape::new(tokens, hc_count, hidden).unwrap();

    let enc = device.encode().unwrap();
    // Reference 2-kernel chains:
    encode_hc_inject_scale_add_rmsnorm(
        &enc, irms_shape, &h_b, &br_b, &iw_b, &nw_b, &hout_ref, &nout_ref,
    )
    .unwrap();
    encode_f32_to_f16_g64(&enc, tokens, hc_hidden, &nout_ref, &nh_ref, &ns_ref).unwrap();

    encode_hc_split_silu_inject_gate(&enc, split_shape, &dr_b, &dact_ref, &iout_ref).unwrap();
    encode_f32_to_f16_g64(&enc, tokens, lowrank, &dact_ref, &dh_ref, &ds_ref).unwrap();

    encode_hc_gated_mix(&enc, mix_shape, &nout_ref, &ur_b, &mix_ref).unwrap();
    encode_f32_to_f16_g64(&enc, tokens, hidden, &mix_ref, &mh_ref, &ms_ref).unwrap();

    // Fused 1-kernel Pass-2 chains:
    encode_hc_inject_scale_add_rmsnorm_f16_g64(
        &enc, irms_shape, &h_b, &br_b, &iw_b, &nw_b, &hout_got, &nout_got, &nh_got, &ns_got,
    )
    .unwrap();
    encode_hc_split_silu_inject_to_f16_g64(
        &enc,
        tokens,
        lowrank,
        hc_count,
        lowrank + hc_count,
        inv_scale,
        &dr_b,
        &dh_got,
        &ds_got,
        Some(&iout_got),
    )
    .unwrap();
    encode_hc_gated_mix_to_f16_g64(
        &enc, mix_shape, &nout_ref, &ur_b, &mix_got, &mh_got, &ms_got,
    )
    .unwrap();
    enc.finish().unwrap();

    // Bit-identical `half` buffers and exact `float2` scale sums!
    assert_eq!(
        nh_ref.read_range(0, tokens * hc_hidden * 2).unwrap(),
        nh_got.read_range(0, tokens * hc_hidden * 2).unwrap()
    );
    assert_eq!(
        dh_ref.read_range(0, tokens * lowrank * 2).unwrap(),
        dh_got.read_range(0, tokens * lowrank * 2).unwrap()
    );
    assert_eq!(
        mh_ref.read_range(0, tokens * hidden * 2).unwrap(),
        mh_got.read_range(0, tokens * hidden * 2).unwrap()
    );
    for g in 0..(hc_hidden / 64) {
        let off = g * padded_rows * 2;
        assert!(
            max_d(
                &ns_ref.read_range_f32(off * 4, tokens * 2).unwrap(),
                &ns_got.read_range_f32(off * 4, tokens * 2).unwrap(),
            ) < 1e-5
        );
    }
    for g in 0..(lowrank / 64) {
        let off = g * padded_rows * 2;
        assert!(
            max_d(
                &ds_ref.read_range_f32(off * 4, tokens * 2).unwrap(),
                &ds_got.read_range_f32(off * 4, tokens * 2).unwrap(),
            ) < 1e-5
        );
    }
    for g in 0..(hidden / 64) {
        let off = g * padded_rows * 2;
        assert!(
            max_d(
                &ms_ref.read_range_f32(off * 4, tokens * 2).unwrap(),
                &ms_got.read_range_f32(off * 4, tokens * 2).unwrap(),
            ) < 1e-5
        );
    }
    assert!(
        max_d(
            &read_f32(&iout_ref, tokens * hc_count),
            &read_f32(&iout_got, tokens * hc_count)
        ) < 1e-6
    );
    assert!(
        max_d(
            &read_f32(&mix_ref, tokens * hidden),
            &read_f32(&mix_got, tokens * hidden)
        ) < 1e-6
    );

    // 3. `encode_hc_gated_mix_bf16_to_f16_g64` parity against BF16-rounded `up_raw` reference.
    let mut up_bf16_bytes = Vec::with_capacity(up_raw.len() * 2);
    let mut up_bf16_f32 = Vec::with_capacity(up_raw.len());
    for &v in &up_raw {
        let b = f32_to_bf16(v);
        up_bf16_bytes.extend_from_slice(&b.to_le_bytes());
        up_bf16_f32.push(bf16_to_f64(b) as f32);
    }
    let ur_bf16_b = device.buffer_from_bytes(&up_bf16_bytes).unwrap();
    let ur_bf16_f32_b = device.buffer_from_bytes(&f32_bytes(&up_bf16_f32)).unwrap();
    let mix_bf16_ref = device.buffer(tokens * hidden * 4).unwrap();
    let mh_bf16_ref = device.buffer(padded_rows * hidden * 2).unwrap();
    let ms_bf16_ref = device.buffer(padded_rows * (hidden / 64) * 8).unwrap();
    let mix_bf16_got = device.buffer(tokens * hidden * 4).unwrap();
    let mh_bf16_got = device.buffer(padded_rows * hidden * 2).unwrap();
    let ms_bf16_got = device.buffer(padded_rows * (hidden / 64) * 8).unwrap();

    let enc = device.encode().unwrap();
    encode_hc_gated_mix(&enc, mix_shape, &nout_ref, &ur_bf16_f32_b, &mix_bf16_ref).unwrap();
    encode_f32_to_f16_g64(
        &enc,
        tokens,
        hidden,
        &mix_bf16_ref,
        &mh_bf16_ref,
        &ms_bf16_ref,
    )
    .unwrap();
    encode_hc_gated_mix_bf16_to_f16_g64(
        &enc,
        mix_shape,
        &nout_ref,
        &ur_bf16_b,
        &mix_bf16_got,
        &mh_bf16_got,
        &ms_bf16_got,
    )
    .unwrap();
    enc.finish().unwrap();
    assert_eq!(
        mh_bf16_ref.read_range(0, tokens * hidden * 2).unwrap(),
        mh_bf16_got.read_range(0, tokens * hidden * 2).unwrap()
    );
    assert!(
        max_d(
            &read_f32(&mix_bf16_ref, tokens * hidden),
            &read_f32(&mix_bf16_got, tokens * hidden)
        ) < 1e-6
    );
}

#[test]
fn pass3_hc_mxu_r1_and_gdn_decode_prep_bf16_strided_parity_and_negative_controls() {
    let mut kernels = required_gated_hc_kernels();
    for &k in QUANT_TENSOR_KERNELS {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    let device = Device::open(&kernels).expect("open Metal device");
    let max_d = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };

    // 1. `encode_hc_mxu_g64_r1` (Folded `inject_rows = 4` + MixOnly `inject_rows = 0`) vs row-major r1 reference.
    let hc_count = 4usize;
    let hidden = 512usize;
    let lowrank = 256usize;
    let hc_hidden = hc_count * hidden;
    let down_rows = lowrank + hc_count;
    let down_groups = hc_hidden / 64;
    let up_groups = lowrank / 64;
    let inv_scale = 0.25f32;

    let make_q4 = |rows: usize, cols: usize, seed: u64| -> (Buffer, Buffer, Buffer) {
        let groups = cols / 64;
        let sc: Vec<u16> = det_vec(rows * groups, seed)
            .into_iter()
            .map(|v| f32_to_bf16(0.02 * v.abs() + 0.004))
            .collect();
        let bi: Vec<u16> = det_vec(rows * groups, seed + 1)
            .into_iter()
            .map(|v| f32_to_bf16(0.01 * v))
            .collect();
        let mut words = vec![0u32; rows * (cols / 8)];
        for (idx, w) in words.iter_mut().enumerate() {
            let mut s = (idx as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(seed + 17);
            let mut p = 0u32;
            for nib in 0..8 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                p |= (((s >> 60) & 0xF) as u32) << (nib * 4);
            }
            *w = p;
        }
        let mut wb = Vec::with_capacity(words.len() * 4);
        for &w in &words {
            wb.extend_from_slice(&w.to_le_bytes());
        }
        let mut sb = Vec::with_capacity(sc.len() * 2);
        for &u in &sc {
            sb.extend_from_slice(&u.to_le_bytes());
        }
        let mut bb = Vec::with_capacity(bi.len() * 2);
        for &u in &bi {
            bb.extend_from_slice(&u.to_le_bytes());
        }
        let _ = (down_groups, up_groups);
        (
            device.buffer_from_bytes(&wb).unwrap(),
            device.buffer_from_bytes(&sb).unwrap(),
            device.buffer_from_bytes(&bb).unwrap(),
        )
    };

    let normed_x = det_vec(hc_hidden, 9200);
    let nx_b = device.buffer_from_bytes(&f32_bytes(&normed_x)).unwrap();
    let (dp_b, ds_b, db_b) = make_q4(down_rows, hc_hidden, 9210);
    let (up_b, us_b, ub_b) = make_q4(hc_hidden, lowrank, 9220);

    let (dpk_bytes, dmt_bytes) = mxu_q4_bytes(down_rows, hc_hidden, MxuGroupSize::G64).unwrap();
    let (upk_bytes, umt_bytes) = mxu_q4_bytes(hc_hidden, lowrank, MxuGroupSize::G64).unwrap();
    let down_mxu = MxuQ4Weight {
        packed: device.buffer(dpk_bytes).unwrap(),
        meta: device.buffer(dmt_bytes).unwrap(),
        out_features: down_rows,
        in_features: hc_hidden,
        group_size: MxuGroupSize::G64,
        zero_point: false,
    };
    let up_mxu = MxuQ4Weight {
        packed: device.buffer(upk_bytes).unwrap(),
        meta: device.buffer(umt_bytes).unwrap(),
        out_features: hc_hidden,
        in_features: lowrank,
        group_size: MxuGroupSize::G64,
        zero_point: false,
    };

    let down_ref = device.buffer(lowrank * 4).unwrap();
    let inj_ref = device.buffer(hc_count * 4).unwrap();
    let mix_ref = device.buffer(hidden * 4).unwrap();
    let part_buf = device
        .buffer(hc_mxu_r1_part_bytes(lowrank, hc_count))
        .unwrap();
    let inj_got = device.buffer(hc_count * 4).unwrap();
    let mix_got = device.buffer(hidden * 4).unwrap();

    // Negative control: missing inject_out when inject_rows > 0 must fail.
    let enc_bad = device.encode().unwrap();
    assert!(encode_hc_mxu_g64_r1(
        &enc_bad, hc_count, hidden, lowrank, hc_count, inv_scale, &nx_b, &down_mxu, &up_mxu,
        &part_buf, &mix_got, None,
    )
    .is_err());
    drop(enc_bad);

    let enc = device.encode().unwrap();
    encode_q4_repack_w4a8_mxu_g64(
        &enc,
        down_rows,
        hc_hidden,
        0,
        &dp_b,
        &ds_b,
        &db_b,
        &down_mxu.packed,
        &down_mxu.meta,
    )
    .unwrap();
    encode_q4_repack_w4a8_mxu_g64(
        &enc,
        hc_hidden,
        lowrank,
        0,
        &up_b,
        &us_b,
        &ub_b,
        &up_mxu.packed,
        &up_mxu.meta,
    )
    .unwrap();
    encode_hc_down_inject_q4_g64_r1(
        &enc,
        lowrank,
        hc_count,
        hc_hidden,
        inv_scale,
        &nx_b,
        &dp_b,
        &ds_b,
        &db_b,
        &down_ref,
        Some(&inj_ref),
    )
    .unwrap();
    encode_hc_up_gated_mix_q4_g64_r1(
        &enc,
        HcUpGatedMixQ4Shape::new(hc_count, hidden, lowrank).unwrap(),
        &down_ref,
        &nx_b,
        &up_b,
        &us_b,
        &ub_b,
        &mix_ref,
    )
    .unwrap();
    encode_hc_mxu_g64_r1(
        &enc,
        hc_count,
        hidden,
        lowrank,
        hc_count,
        inv_scale,
        &nx_b,
        &down_mxu,
        &up_mxu,
        &part_buf,
        &mix_got,
        Some(&inj_got),
    )
    .unwrap();
    enc.finish().unwrap();

    let inj_diff = max_d(&read_f32(&inj_ref, hc_count), &read_f32(&inj_got, hc_count));
    let mix_diff = max_d(&read_f32(&mix_ref, hidden), &read_f32(&mix_got, hidden));
    assert!(inj_diff < 5e-5, "hc_mxu_g64_r1 inject diff {inj_diff}");
    assert!(mix_diff < 5e-5, "hc_mxu_g64_r1 mixed diff {mix_diff}");

    // 2. `encode_gdn_decode_prep_bf16_strided_f32` multi-row parity vs `encode_gdn_decode_prep_f32`.
    let hk = 4usize;
    let hv = 8usize;
    let hd = 128usize;
    let conv_dim = 2 * hk * hd + hv * hd;
    let z_cols = hv * hd;
    let row_stride = conv_dim + z_cols + 2 * hv;
    let lanes = 3usize;

    let mut qzba_u16 = Vec::with_capacity(lanes * row_stride);
    let mut lane_qkv = Vec::new();
    let mut lane_b = Vec::new();
    let mut lane_a = Vec::new();
    for l in 0..lanes {
        let qkv_raw = det_vec(conv_dim, 9300 + l as u64);
        let z_raw = det_vec(z_cols, 9310 + l as u64);
        let b_raw = det_vec(hv, 9320 + l as u64);
        let a_raw = det_vec(hv, 9330 + l as u64);
        let mut qkv_round = Vec::with_capacity(conv_dim);
        for &v in &qkv_raw {
            let u = f32_to_bf16(v);
            qzba_u16.push(u);
            qkv_round.push(bf16_to_f64(u) as f32);
        }
        for &v in &z_raw {
            qzba_u16.push(f32_to_bf16(v));
        }
        let mut b_round = Vec::with_capacity(hv);
        for &v in &b_raw {
            let u = f32_to_bf16(v);
            qzba_u16.push(u);
            b_round.push(bf16_to_f64(u) as f32);
        }
        let mut a_round = Vec::with_capacity(hv);
        for &v in &a_raw {
            let u = f32_to_bf16(v);
            qzba_u16.push(u);
            a_round.push(bf16_to_f64(u) as f32);
        }
        lane_qkv.push(qkv_round);
        lane_b.push(b_round);
        lane_a.push(a_round);
    }
    let mut qzba_bytes = Vec::with_capacity(qzba_u16.len() * 2);
    for &u in &qzba_u16 {
        qzba_bytes.extend_from_slice(&u.to_le_bytes());
    }
    let qzba_b = device.buffer_from_bytes(&qzba_bytes).unwrap();
    let alog_b = device
        .buffer_from_bytes(&f32_bytes(&det_vec(hv, 9340)))
        .unwrap();
    let dt_b = device
        .buffer_from_bytes(&f32_bytes(&det_vec(hv, 9341)))
        .unwrap();
    let cw_u16: Vec<u16> = det_vec(conv_dim * 4, 9342)
        .into_iter()
        .map(|v| f32_to_bf16(0.25 * v))
        .collect();
    let mut cw_bytes = Vec::with_capacity(cw_u16.len() * 2);
    for &u in &cw_u16 {
        cw_bytes.extend_from_slice(&u.to_le_bytes());
    }
    let cw_b = device.buffer_from_bytes(&cw_bytes).unwrap();

    let cout_strided = device.buffer(lanes * conv_dim * 4).unwrap();
    let gout_strided = device.buffer(lanes * hv * 4).unwrap();
    let bout_strided = device.buffer(lanes * hv * 4).unwrap();
    let shape = GdnDecodePrepShape::new(conv_dim, hv, hk, hd, 1e-6).unwrap();

    // Negative control: out-of-range row_idx rejected.
    let dummy_cs = device.buffer(3 * conv_dim * 4).unwrap();
    let enc_bad = device.encode().unwrap();
    assert!(encode_gdn_decode_prep_bf16_strided_f32(
        &enc_bad,
        shape,
        lanes,
        lanes,
        z_cols,
        &qzba_b,
        &cw_b,
        &alog_b,
        &dt_b,
        &cout_strided,
        &dummy_cs,
        &gout_strided,
        &bout_strided,
    )
    .is_err());
    drop(enc_bad);

    for l in 0..lanes {
        let cs_init = det_vec(3 * conv_dim, 9350 + l as u64);
        let cs_ref = device.buffer_from_bytes(&f32_bytes(&cs_init)).unwrap();
        let cs_got = device.buffer_from_bytes(&f32_bytes(&cs_init)).unwrap();
        let qkv_b = device.buffer_from_bytes(&f32_bytes(&lane_qkv[l])).unwrap();
        let a_b = device.buffer_from_bytes(&f32_bytes(&lane_a[l])).unwrap();
        let b_b = device.buffer_from_bytes(&f32_bytes(&lane_b[l])).unwrap();
        let cout_ref = device.buffer(conv_dim * 4).unwrap();
        let gout_ref = device.buffer(hv * 4).unwrap();
        let bout_ref = device.buffer(hv * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_gdn_decode_prep_f32(
            &enc, shape, &qkv_b, &a_b, &b_b, &cw_b, &alog_b, &dt_b, &cout_ref, &cs_ref, &gout_ref,
            &bout_ref,
        )
        .unwrap();
        encode_gdn_decode_prep_bf16_strided_f32(
            &enc,
            shape,
            l,
            lanes,
            z_cols,
            &qzba_b,
            &cw_b,
            &alog_b,
            &dt_b,
            &cout_strided,
            &cs_got,
            &gout_strided,
            &bout_strided,
        )
        .unwrap();
        enc.finish().unwrap();

        let got_all_c = read_f32(&cout_strided, lanes * conv_dim);
        let got_all_g = read_f32(&gout_strided, lanes * hv);
        let got_all_b = read_f32(&bout_strided, lanes * hv);
        assert!(
            max_d(
                &read_f32(&cout_ref, conv_dim),
                &got_all_c[l * conv_dim..(l + 1) * conv_dim]
            ) < 1e-6
        );
        assert!(
            max_d(
                &read_f32(&cs_ref, 3 * conv_dim),
                &read_f32(&cs_got, 3 * conv_dim)
            ) == 0.0
        );
        assert!(max_d(&read_f32(&gout_ref, hv), &got_all_g[l * hv..(l + 1) * hv]) < 1e-6);
        assert!(max_d(&read_f32(&bout_ref, hv), &got_all_b[l * hv..(l + 1) * hv]) < 1e-6);
    }

    // 3. `encode_gdn_decode_prep_bf16_batched8_f32` + `encode_gdn_step_batched8_r1_f32`
    //    8-lane parity vs per-lane `encode_gdn_decode_prep_bf16_strided_f32` + `encode_gdn_step`,
    //    plus negative controls (duplicate row_indices, >8 lanes, tokens != 1).
    let mut gdn_kernels = required_gated_hc_kernels();
    gdn_kernels.push(GDN_STEP_KERNEL);
    let gdn_dev = Device::open(&gdn_kernels).expect("open device with gdn_step");
    let lanes8 = 8usize;
    let dv = 128usize;
    let val_dim = hv * dv;
    let mut qzba8_u16 = vec![0u16; lanes8 * row_stride];
    for l in 0..lanes8 {
        let qkv = det_vec(conv_dim, 9500 + l as u64);
        let z = det_vec(z_cols, 9520 + l as u64);
        let b = det_vec(hv, 9540 + l as u64);
        let a = det_vec(hv, 9560 + l as u64);
        let row = &mut qzba8_u16[l * row_stride..(l + 1) * row_stride];
        for c in 0..conv_dim {
            row[c] = f32_to_bf16(qkv[c]);
        }
        for c in 0..z_cols {
            row[conv_dim + c] = f32_to_bf16(z[c]);
        }
        for c in 0..hv {
            row[conv_dim + z_cols + c] = f32_to_bf16(b[c]);
            row[conv_dim + z_cols + hv + c] = f32_to_bf16(a[c]);
        }
    }
    let mut qzba8_bytes = Vec::with_capacity(qzba8_u16.len() * 2);
    for &u in &qzba8_u16 {
        qzba8_bytes.extend_from_slice(&u.to_le_bytes());
    }
    let qzba8_b = gdn_dev.buffer_from_bytes(&qzba8_bytes).unwrap();
    let cw8_b = gdn_dev.buffer_from_bytes(&cw_bytes).unwrap();
    let alog8_b = gdn_dev
        .buffer_from_bytes(&f32_bytes(&det_vec(hv, 9340)))
        .unwrap();
    let dt8_b = gdn_dev
        .buffer_from_bytes(&f32_bytes(&det_vec(hv, 9341)))
        .unwrap();

    let mut cs_ref8 = Vec::with_capacity(lanes8);
    let mut cs_got8 = Vec::with_capacity(lanes8);
    let mut st_ref8 = Vec::with_capacity(lanes8);
    let mut st_got8 = Vec::with_capacity(lanes8);
    for l in 0..lanes8 {
        let cs_init = det_vec(3 * conv_dim, 9600 + l as u64);
        let st_init = det_vec(hv * dv * hd, 9700 + l as u64);
        cs_ref8.push(gdn_dev.buffer_from_bytes(&f32_bytes(&cs_init)).unwrap());
        cs_got8.push(gdn_dev.buffer_from_bytes(&f32_bytes(&cs_init)).unwrap());
        st_ref8.push(gdn_dev.buffer_from_bytes(&f32_bytes(&st_init)).unwrap());
        st_got8.push(gdn_dev.buffer_from_bytes(&f32_bytes(&st_init)).unwrap());
    }
    let cout_ref8 = gdn_dev.buffer(lanes8 * conv_dim * 4).unwrap();
    let gout_ref8 = gdn_dev.buffer(lanes8 * hv * 4).unwrap();
    let bout_ref8 = gdn_dev.buffer(lanes8 * hv * 4).unwrap();
    let dout_ref8 = gdn_dev.buffer(lanes8 * val_dim * 4).unwrap();
    let cout_got8 = gdn_dev.buffer(lanes8 * conv_dim * 4).unwrap();
    let gout_got8 = gdn_dev.buffer(lanes8 * hv * 4).unwrap();
    let bout_got8 = gdn_dev.buffer(lanes8 * hv * 4).unwrap();
    let dout_got8 = gdn_dev.buffer(lanes8 * val_dim * 4).unwrap();

    let step_shape = GdnStepShape::new(1, hv, dv, hd, hk, hk * hd).unwrap();
    let cs_got_refs: Vec<&Buffer> = cs_got8.iter().collect();
    let st_got_refs: Vec<&Buffer> = st_got8.iter().collect();

    // Negative controls: duplicate row_indices and tokens != 1 must be rejected.
    let enc_neg = gdn_dev.encode().unwrap();
    assert!(encode_gdn_decode_prep_bf16_batched8_f32(
        &enc_neg,
        shape,
        &[0, 0],
        lanes8,
        z_cols,
        &qzba8_b,
        &cw8_b,
        &alog8_b,
        &dt8_b,
        &cs_got_refs[..2],
        &cout_got8,
        &gout_got8,
        &bout_got8,
    )
    .is_err());
    let bad_step_shape = GdnStepShape::new(2, hv, dv, hd, hk, hk * hd).unwrap();
    assert!(encode_gdn_step_batched8_r1_f32(
        &enc_neg,
        bad_step_shape,
        &[0, 1],
        lanes8,
        &cout_got8,
        &gout_got8,
        &bout_got8,
        &st_got_refs[..2],
        &dout_got8,
    )
    .is_err());
    drop(enc_neg);

    let enc8 = gdn_dev.encode().unwrap();
    let mut views = Vec::new();
    for l in 0..lanes8 {
        encode_gdn_decode_prep_bf16_strided_f32(
            &enc8,
            shape,
            l,
            lanes8,
            z_cols,
            &qzba8_b,
            &cw8_b,
            &alog8_b,
            &dt8_b,
            &cout_ref8,
            &cs_ref8[l],
            &gout_ref8,
            &bout_ref8,
        )
        .unwrap();
        let cv = gdn_dev
            .buffer_view(&cout_ref8, l * conv_dim * 4, conv_dim * 4)
            .unwrap();
        let gv = gdn_dev.buffer_view(&gout_ref8, l * hv * 4, hv * 4).unwrap();
        let bv = gdn_dev.buffer_view(&bout_ref8, l * hv * 4, hv * 4).unwrap();
        let dv_buf = gdn_dev
            .buffer_view(&dout_ref8, l * val_dim * 4, val_dim * 4)
            .unwrap();
        encode_gdn_step(&enc8, step_shape, &cv, &gv, &bv, &st_ref8[l], &dv_buf).unwrap();
        views.push((cv, gv, bv, dv_buf));
    }
    let row_indices8: Vec<usize> = (0..lanes8).collect();
    encode_gdn_decode_prep_bf16_batched8_f32(
        &enc8,
        shape,
        &row_indices8,
        lanes8,
        z_cols,
        &qzba8_b,
        &cw8_b,
        &alog8_b,
        &dt8_b,
        &cs_got_refs,
        &cout_got8,
        &gout_got8,
        &bout_got8,
    )
    .unwrap();
    encode_gdn_step_batched8_r1_f32(
        &enc8,
        step_shape,
        &row_indices8,
        lanes8,
        &cout_got8,
        &gout_got8,
        &bout_got8,
        &st_got_refs,
        &dout_got8,
    )
    .unwrap();
    enc8.finish().unwrap();
    drop(views);

    assert_eq!(
        max_d(
            &read_f32(&cout_ref8, lanes8 * conv_dim),
            &read_f32(&cout_got8, lanes8 * conv_dim),
        ),
        0.0
    );
    assert_eq!(
        max_d(
            &read_f32(&dout_ref8, lanes8 * val_dim),
            &read_f32(&dout_got8, lanes8 * val_dim),
        ),
        0.0
    );
    for l in 0..lanes8 {
        assert_eq!(
            max_d(
                &read_f32(&cs_ref8[l], 3 * conv_dim),
                &read_f32(&cs_got8[l], 3 * conv_dim),
            ),
            0.0
        );
        assert_eq!(
            max_d(
                &read_f32(&st_ref8[l], hv * dv * hd),
                &read_f32(&st_got8[l], hv * dv * hd),
            ),
            0.0
        );
    }

    // 4. `encode_hc_inject_scale_add_rmsnorm_bf16_rows` + `encode_hc_inject_scale_add_bf16_rows`
    //    (9 pre-weighted BF16 rows) parity vs explicit FP32 sum + negative control.
    let h_dim = 2048usize;
    let streams = 4usize;
    let bf16_rows = 9usize;
    let mut bf16_mat_u16 = Vec::with_capacity(bf16_rows * h_dim);
    let mut sum_f32 = vec![0.0f32; h_dim];
    for r in 0..bf16_rows {
        let rv = det_vec(h_dim, 9800 + r as u64);
        for d in 0..h_dim {
            let u = f32_to_bf16(0.125 * rv[d]);
            bf16_mat_u16.push(u);
            sum_f32[d] += bf16_to_f64(u) as f32;
        }
    }
    let mut bf16_mat_bytes = Vec::with_capacity(bf16_mat_u16.len() * 2);
    for &u in &bf16_mat_u16 {
        bf16_mat_bytes.extend_from_slice(&u.to_le_bytes());
    }
    let bf16_mat_b = device.buffer_from_bytes(&bf16_mat_bytes).unwrap();
    let sum_f32_b = device.buffer_from_bytes(&f32_bytes(&sum_f32)).unwrap();
    let hyper_in_b = device
        .buffer_from_bytes(&f32_bytes(&det_vec(streams * h_dim, 9820)))
        .unwrap();
    let inj_w_b = device
        .buffer_from_bytes(&f32_bytes(&det_vec(streams, 9821)))
        .unwrap();
    let nw_b = device
        .buffer_from_bytes(&f32_bytes(&det_vec(streams * h_dim, 9822)))
        .unwrap();
    let ho_ref = device.buffer(streams * h_dim * 4).unwrap();
    let no_ref = device.buffer(streams * h_dim * 4).unwrap();
    let ho_got = device.buffer(streams * h_dim * 4).unwrap();
    let no_got = device.buffer(streams * h_dim * 4).unwrap();
    let plain_ref = device.buffer(streams * h_dim * 4).unwrap();
    let plain_got = device.buffer(streams * h_dim * 4).unwrap();

    // Negative control: tokens > 1 with branch_bf16_rows > 0 must error.
    let bad_inj_shape = HcInjectRmsNormShape::new(2, streams, h_dim, 1e-6).unwrap();
    let enc_bad2 = device.encode().unwrap();
    assert!(encode_hc_inject_scale_add_rmsnorm_bf16_rows(
        &enc_bad2,
        bad_inj_shape,
        bf16_rows,
        &hyper_in_b,
        &bf16_mat_b,
        &inj_w_b,
        &nw_b,
        &ho_got,
        &no_got,
    )
    .is_err());
    drop(enc_bad2);

    let inj_shape = HcInjectRmsNormShape::new(1, streams, h_dim, 1e-6).unwrap();
    let mix_shape = HcGatedMixShape::new(1, streams, h_dim).unwrap();
    let enc_bf = device.encode().unwrap();
    encode_hc_inject_scale_add_rmsnorm(
        &enc_bf,
        inj_shape,
        &hyper_in_b,
        &sum_f32_b,
        &inj_w_b,
        &nw_b,
        &ho_ref,
        &no_ref,
    )
    .unwrap();
    encode_hc_inject_scale_add_rmsnorm_bf16_rows(
        &enc_bf,
        inj_shape,
        bf16_rows,
        &hyper_in_b,
        &bf16_mat_b,
        &inj_w_b,
        &nw_b,
        &ho_got,
        &no_got,
    )
    .unwrap();
    encode_hc_inject_scale_add(
        &enc_bf,
        mix_shape,
        &hyper_in_b,
        &sum_f32_b,
        &inj_w_b,
        &plain_ref,
    )
    .unwrap();
    encode_hc_inject_scale_add_bf16_rows(
        &enc_bf,
        mix_shape,
        bf16_rows,
        &hyper_in_b,
        &bf16_mat_b,
        &inj_w_b,
        &plain_got,
    )
    .unwrap();
    enc_bf.finish().unwrap();

    assert_eq!(
        max_d(
            &read_f32(&ho_ref, streams * h_dim),
            &read_f32(&ho_got, streams * h_dim)
        ),
        0.0
    );
    assert_eq!(
        max_d(
            &read_f32(&no_ref, streams * h_dim),
            &read_f32(&no_got, streams * h_dim)
        ),
        0.0
    );
    assert_eq!(
        max_d(
            &read_f32(&plain_ref, streams * h_dim),
            &read_f32(&plain_got, streams * h_dim)
        ),
        0.0
    );

    // 5. `encode_qsa_decode_prep_bf16_batched8_f32` 8-lane bit-exact parity vs
    //    `mrope_q` + `mrope_k` + `state_codec_encode_f32_to_bf16` + `idx_k` copy.
    let mut qsa_kernels = required_gated_hc_kernels();
    qsa_kernels.extend_from_slice(STATE_CODEC_KERNELS);
    qsa_kernels.extend_from_slice(&["mrope_q", "mrope_k"]);
    let qsa_dev = Device::open(&qsa_kernels).expect("open device for qsa_decode_prep");
    let nq = 16usize;
    let nkv = 2usize;
    let q_hd = 256usize;
    let rot_dim = 64usize;
    let idx_hd = 128usize;
    let q_dim = nq * q_hd;
    let kv_dim = nkv * q_hd;
    let cap = 32usize;

    let q_norm_v = det_vec(lanes8 * q_dim, 9900);
    let k_norm_v = det_vec(lanes8 * kv_dim, 9901);
    let v_raw_v = det_vec(lanes8 * kv_dim, 9902);
    let idx_v = det_vec(lanes8 * idx_hd, 9903);
    let q_norm_b = qsa_dev.buffer_from_bytes(&f32_bytes(&q_norm_v)).unwrap();
    let k_norm_b = qsa_dev.buffer_from_bytes(&f32_bytes(&k_norm_v)).unwrap();
    let v_raw_b = qsa_dev.buffer_from_bytes(&f32_bytes(&v_raw_v)).unwrap();
    let idx_b = qsa_dev.buffer_from_bytes(&f32_bytes(&idx_v)).unwrap();
    let sel_bytes = build_interleaved_mrope_selector([11, 11, 10], rot_dim).unwrap();
    let selector = qsa_dev.buffer_from_bytes(&sel_bytes).unwrap();
    let q_rot_ref = qsa_dev.buffer(lanes8 * q_dim * 4).unwrap();
    let q_rot_got = qsa_dev.buffer(lanes8 * q_dim * 4).unwrap();
    let k_tmp = qsa_dev.buffer(kv_dim * 4).unwrap();

    let mut kc_ref = Vec::new();
    let mut vc_ref = Vec::new();
    let mut ic_ref = Vec::new();
    let mut kc_got = Vec::new();
    let mut vc_got = Vec::new();
    let mut ic_got = Vec::new();
    let mut pos_bufs = Vec::new();
    let mut old_lens = Vec::new();
    let mut pos_xyz = Vec::new();

    for l in 0..lanes8 {
        let ol = 3 + l * 2;
        old_lens.push(ol);
        let p = [10 + l as i32, 20 + l as i32, 30 + l as i32];
        pos_xyz.push(p);
        let mut p_bytes = Vec::with_capacity(12);
        for c in p {
            p_bytes.extend_from_slice(&c.to_le_bytes());
        }
        pos_bufs.push(qsa_dev.buffer_from_bytes(&p_bytes).unwrap());

        let k_init = vec![0u8; cap * kv_dim * 2];
        let v_init = vec![0u8; cap * kv_dim * 2];
        let i_init = vec![0u8; cap * idx_hd * 4];
        kc_ref.push(qsa_dev.buffer_from_bytes(&k_init).unwrap());
        vc_ref.push(qsa_dev.buffer_from_bytes(&v_init).unwrap());
        ic_ref.push(qsa_dev.buffer_from_bytes(&i_init).unwrap());
        kc_got.push(qsa_dev.buffer_from_bytes(&k_init).unwrap());
        vc_got.push(qsa_dev.buffer_from_bytes(&v_init).unwrap());
        ic_got.push(qsa_dev.buffer_from_bytes(&i_init).unwrap());
    }

    let enc_qsa = qsa_dev.encode().unwrap();
    let mut qviews = Vec::new();
    for l in 0..lanes8 {
        let ol = old_lens[l];
        let qn_v = qsa_dev
            .buffer_view(&q_norm_b, l * q_dim * 4, q_dim * 4)
            .unwrap();
        let qr_v = qsa_dev
            .buffer_view(&q_rot_ref, l * q_dim * 4, q_dim * 4)
            .unwrap();
        let kn_v = qsa_dev
            .buffer_view(&k_norm_b, l * kv_dim * 4, kv_dim * 4)
            .unwrap();
        let vr_v = qsa_dev
            .buffer_view(&v_raw_b, l * kv_dim * 4, kv_dim * 4)
            .unwrap();
        let ms = MropeShape::new(1, nq, nkv, q_hd, rot_dim, 0, 1, 1).unwrap();
        encode_mrope_q(&enc_qsa, ms, &qn_v, &pos_bufs[l], &selector, &qr_v).unwrap();
        encode_mrope_k(&enc_qsa, ms, &kn_v, &pos_bufs[l], &selector, &k_tmp).unwrap();
        let sc = StateCodecShape::packed_bf16(1, kv_dim).unwrap();
        encode_state_codec_f32_to_bf16(&enc_qsa, sc, &k_tmp, 0, &kc_ref[l], ol * kv_dim * 2)
            .unwrap();
        encode_state_codec_f32_to_bf16(&enc_qsa, sc, &vr_v, 0, &vc_ref[l], ol * kv_dim * 2)
            .unwrap();
        ic_ref[l]
            .write_range(
                ol * idx_hd * 4,
                &f32_bytes(&idx_v[l * idx_hd..(l + 1) * idx_hd]),
            )
            .unwrap();
        qviews.push((qn_v, qr_v, kn_v, vr_v));
    }
    let kc_refs: Vec<&Buffer> = kc_got.iter().collect();
    let vc_refs: Vec<&Buffer> = vc_got.iter().collect();
    let ic_refs: Vec<&Buffer> = ic_got.iter().collect();
    let qsa_prep_shape =
        QsaDecodePrepShape::new(nq, nkv, q_hd, rot_dim, idx_hd, MROPE_THETA).unwrap();
    for chunk_idx in 0..2 {
        let s = chunk_idx * 4;
        let e = s + 4;
        encode_qsa_decode_prep_bf16_batched4_f32(
            &enc_qsa,
            qsa_prep_shape,
            &row_indices8[s..e],
            &old_lens[s..e],
            &pos_xyz[s..e],
            lanes8,
            &q_norm_b,
            &k_norm_b,
            &v_raw_b,
            &idx_b,
            &selector,
            &q_rot_got,
            &kc_refs[s..e],
            &vc_refs[s..e],
            &ic_refs[s..e],
        )
        .unwrap();
    }
    enc_qsa.finish().unwrap();
    drop(qviews);

    assert_eq!(
        max_d(
            &read_f32(&q_rot_ref, lanes8 * q_dim),
            &read_f32(&q_rot_got, lanes8 * q_dim)
        ),
        0.0
    );
    for l in 0..lanes8 {
        let ol = old_lens[l];
        assert_eq!(
            kc_ref[l].read_range(ol * kv_dim * 2, kv_dim * 2).unwrap(),
            kc_got[l].read_range(ol * kv_dim * 2, kv_dim * 2).unwrap()
        );
        assert_eq!(
            vc_ref[l].read_range(ol * kv_dim * 2, kv_dim * 2).unwrap(),
            vc_got[l].read_range(ol * kv_dim * 2, kv_dim * 2).unwrap()
        );
        assert_eq!(
            max_d(
                &read_f32(&ic_ref[l], cap * idx_hd),
                &read_f32(&ic_got[l], cap * idx_hd)
            ),
            0.0
        );
    }

    // 5. `encode_q4_matmul_w4a16_mxu_m16_sk8_part` + `encode_hc_split_silu_inject_to_f16_g64_splitk`
    //    multi-row (`rows = 8`) parity vs single-TG `encode_q4_matmul_w4a16_mxu` + `encode_hc_split_silu_inject_to_f16_g64`,
    //    plus negative controls (`rows > 16`, `k_splits > 8`).
    let m8 = 8usize;
    let total_down = lowrank + hc_count;
    let x8 = det_vec(m8 * hc_hidden, 9910);
    let x8_b = device.buffer_from_bytes(&f32_bytes(&x8)).unwrap();
    let x8_half = device.buffer(m8 * hc_hidden * 2).unwrap();
    let x8_scales = device.buffer(w4a8_scales_bytes(m8, hc_hidden)).unwrap();
    let down_ref8 = device.buffer(m8 * total_down * 4).unwrap();
    let down_part8 = device.buffer(8 * m8 * total_down * 4).unwrap();
    let dh_ref = device.buffer(m8 * lowrank * 2).unwrap();
    let ds_ref = device.buffer(w4a8_scales_bytes(m8, lowrank)).unwrap();
    let ij_ref = device.buffer(m8 * hc_count * 4).unwrap();
    let dh_got = device.buffer(m8 * lowrank * 2).unwrap();
    let ds_got = device.buffer(w4a8_scales_bytes(m8, lowrank)).unwrap();
    let ij_got = device.buffer(m8 * hc_count * 4).unwrap();

    let enc_bad_sk = device.encode().unwrap();
    assert!(encode_q4_matmul_w4a16_mxu_m16_sk8_part(
        &enc_bad_sk,
        17,
        hc_hidden,
        &x8_half,
        &x8_scales,
        &down_mxu,
        &down_part8,
        total_down,
    )
    .is_err());
    assert!(encode_hc_split_silu_inject_to_f16_g64_splitk(
        &enc_bad_sk,
        m8,
        lowrank,
        hc_count,
        total_down,
        9,
        inv_scale,
        &down_part8,
        &dh_got,
        &ds_got,
        Some(&ij_got),
    )
    .is_err());
    drop(enc_bad_sk);

    let enc_sk = device.encode().unwrap();
    encode_f32_to_f16_g64(&enc_sk, m8, hc_hidden, &x8_b, &x8_half, &x8_scales).unwrap();
    encode_q4_matmul_w4a16_mxu(
        &enc_sk,
        m8,
        hc_hidden,
        &x8_half,
        &x8_scales,
        &down_mxu,
        &down_ref8,
        0,
        None,
        MxuEpilogue::F32,
    )
    .unwrap();
    encode_hc_split_silu_inject_to_f16_g64(
        &enc_sk,
        m8,
        lowrank,
        hc_count,
        total_down,
        inv_scale,
        &down_ref8,
        &dh_ref,
        &ds_ref,
        Some(&ij_ref),
    )
    .unwrap();
    encode_q4_matmul_w4a16_mxu_m16_sk8_part(
        &enc_sk,
        m8,
        hc_hidden,
        &x8_half,
        &x8_scales,
        &down_mxu,
        &down_part8,
        total_down,
    )
    .unwrap();
    encode_hc_split_silu_inject_to_f16_g64_splitk(
        &enc_sk,
        m8,
        lowrank,
        hc_count,
        total_down,
        8,
        inv_scale,
        &down_part8,
        &dh_got,
        &ds_got,
        Some(&ij_got),
    )
    .unwrap();
    enc_sk.finish().unwrap();

    let ij8_diff = max_d(
        &read_f32(&ij_ref, m8 * hc_count),
        &read_f32(&ij_got, m8 * hc_count),
    );
    assert!(ij8_diff < 5e-5, "sk8_part inject diff {ij8_diff}");
    let ds8_len = w4a8_scales_bytes(m8, lowrank) / 4;
    let ds8_diff = max_d(&read_f32(&ds_ref, ds8_len), &read_f32(&ds_got, ds8_len));
    assert!(ds8_diff < 1e-3, "sk8_part down_scales diff {ds8_diff}");

    // 6. `encode_hc_up_gated_mix_w4a16_mxu_m16` multi-row (`rows = 8` and `rows = 19` tail)
    //    parity vs `encode_q4_matmul_w4a16_mxu` + `encode_hc_gated_mix_to_f16_g64`, plus negative controls.
    let m19 = 19usize;
    let dh19 = device.buffer(m19 * lowrank * 2).unwrap();
    let ds19 = device.buffer(w4a8_scales_bytes(m19, lowrank)).unwrap();
    let down19_f32 = device
        .buffer_from_bytes(&f32_bytes(&det_vec(m19 * lowrank, 9920)))
        .unwrap();
    let norm19_b = device
        .buffer_from_bytes(&f32_bytes(&det_vec(m19 * hc_count * hidden, 9921)))
        .unwrap();
    let up19_ref = device.buffer(m19 * hc_count * hidden * 4).unwrap();
    let mix19_ref = device.buffer(m19 * hidden * 4).unwrap();
    let mh19_ref = device.buffer(m19 * hidden * 2).unwrap();
    let ms19_ref = device.buffer(w4a8_scales_bytes(m19, hidden)).unwrap();
    let mix19_got = device.buffer(m19 * hidden * 4).unwrap();
    let mh19_got = device.buffer(m19 * hidden * 2).unwrap();
    let ms19_got = device.buffer(w4a8_scales_bytes(m19, hidden)).unwrap();

    let enc_bad_up = device.encode().unwrap();
    assert!(encode_hc_up_gated_mix_w4a16_mxu_m16(
        &enc_bad_up,
        m19,
        hidden,
        lowrank,
        3, // invalid num_streams != 4
        &dh19,
        &ds19,
        &up_mxu,
        &norm19_b,
        &mix19_got,
        Some((&mh19_got, &ms19_got)),
    )
    .is_err());
    drop(enc_bad_up);

    let mix19_shape = HcGatedMixShape::new(m19, hc_count, hidden).unwrap();
    let enc_up19 = device.encode().unwrap();
    encode_f32_to_f16_g64(&enc_up19, m19, lowrank, &down19_f32, &dh19, &ds19).unwrap();
    encode_q4_matmul_w4a16_mxu(
        &enc_up19,
        m19,
        lowrank,
        &dh19,
        &ds19,
        &up_mxu,
        &up19_ref,
        0,
        None,
        MxuEpilogue::F32,
    )
    .unwrap();
    encode_hc_gated_mix_to_f16_g64(
        &enc_up19,
        mix19_shape,
        &norm19_b,
        &up19_ref,
        &mix19_ref,
        &mh19_ref,
        &ms19_ref,
    )
    .unwrap();
    encode_hc_up_gated_mix_w4a16_mxu_m16(
        &enc_up19,
        m19,
        hidden,
        lowrank,
        hc_count,
        &dh19,
        &ds19,
        &up_mxu,
        &norm19_b,
        &mix19_got,
        Some((&mh19_got, &ms19_got)),
    )
    .unwrap();
    enc_up19.finish().unwrap();

    let mix19_diff = max_d(
        &read_f32(&mix19_ref, m19 * hidden),
        &read_f32(&mix19_got, m19 * hidden),
    );
    assert!(
        mix19_diff < 5e-5,
        "hc_up_gated_mix_w4a16_mxu_m16 mixed_out diff {mix19_diff}"
    );
    let ms19_len = w4a8_scales_bytes(m19, hidden) / 4;
    let ms19_diff = max_d(
        &read_f32(&ms19_ref, ms19_len),
        &read_f32(&ms19_got, ms19_len),
    );
    assert!(
        ms19_diff < 1e-3,
        "hc_up_gated_mix_w4a16_mxu_m16 mixed_scales diff {ms19_diff}"
    );

    // 6b. `rows = 5` (exercises `hc_up_gated_mix_w4a16_mxu_m16_r8` low-SRAM fast path).
    let m5 = 5usize;
    let dh5 = device.buffer(m5 * lowrank * 2).unwrap();
    let ds5 = device.buffer(w4a8_scales_bytes(m5, lowrank)).unwrap();
    let down5_f32 = device
        .buffer_from_bytes(&f32_bytes(&det_vec(m5 * lowrank, 9950)))
        .unwrap();
    let norm5_b = device
        .buffer_from_bytes(&f32_bytes(&det_vec(m5 * hc_count * hidden, 9951)))
        .unwrap();
    let up5_ref = device.buffer(m5 * hc_count * hidden * 4).unwrap();
    let mix5_ref = device.buffer(m5 * hidden * 4).unwrap();
    let mh5_ref = device.buffer(m5 * hidden * 2).unwrap();
    let ms5_ref = device.buffer(w4a8_scales_bytes(m5, hidden)).unwrap();
    let mix5_got = device.buffer(m5 * hidden * 4).unwrap();
    let mh5_got = device.buffer(m5 * hidden * 2).unwrap();
    let ms5_got = device.buffer(w4a8_scales_bytes(m5, hidden)).unwrap();

    let mix5_shape = HcGatedMixShape::new(m5, hc_count, hidden).unwrap();
    let enc_up5 = device.encode().unwrap();
    encode_f32_to_f16_g64(&enc_up5, m5, lowrank, &down5_f32, &dh5, &ds5).unwrap();
    encode_q4_matmul_w4a16_mxu(
        &enc_up5,
        m5,
        lowrank,
        &dh5,
        &ds5,
        &up_mxu,
        &up5_ref,
        0,
        None,
        MxuEpilogue::F32,
    )
    .unwrap();
    encode_hc_gated_mix_to_f16_g64(
        &enc_up5, mix5_shape, &norm5_b, &up5_ref, &mix5_ref, &mh5_ref, &ms5_ref,
    )
    .unwrap();
    encode_hc_up_gated_mix_w4a16_mxu_m16(
        &enc_up5,
        m5,
        hidden,
        lowrank,
        hc_count,
        &dh5,
        &ds5,
        &up_mxu,
        &norm5_b,
        &mix5_got,
        Some((&mh5_got, &ms5_got)),
    )
    .unwrap();
    enc_up5.finish().unwrap();

    let mix5_diff = max_d(
        &read_f32(&mix5_ref, m5 * hidden),
        &read_f32(&mix5_got, m5 * hidden),
    );
    assert!(
        mix5_diff < 5e-5,
        "hc_up_gated_mix_w4a16_mxu_m16_r8 mixed_out diff {mix5_diff}"
    );
    let ms5_len = w4a8_scales_bytes(m5, hidden) / 4;
    let ms5_diff = max_d(&read_f32(&ms5_ref, ms5_len), &read_f32(&ms5_got, ms5_len));
    assert!(
        ms5_diff < 1e-3,
        "hc_up_gated_mix_w4a16_mxu_m16_r8 mixed_scales diff {ms5_diff}"
    );
}

#[test]
fn block_indexer_score_tensor_and_qsa_multirow_int8_match_reference() {
    use metal::nn::gated_hc::{encode_qsa_multirow_prep_int8_batched4_f32, QsaMultirowLaneArg};
    use metal::nn::loop_ops::{encode_copy_f32, COPY_F32_KERNEL, COPY_VEC4_F32_KERNEL};
    use metal::nn::{MROPE_K_KERNEL, MROPE_Q_KERNEL};

    let mut kernels = required_gated_hc_kernels();
    kernels.extend_from_slice(&[
        COPY_F32_KERNEL,
        COPY_VEC4_F32_KERNEL,
        MROPE_Q_KERNEL,
        MROPE_K_KERNEL,
    ]);
    kernels.extend_from_slice(STATE_CODEC_KERNELS);
    let device = Device::open(&kernels).expect("open Metal device");

    // 1. `block_indexer_score_tensor_f32` (num_blocks = 131 >= 64, tokens = 25, non-multiple tiles).
    let tokens = 25usize;
    let num_heads = 4usize;
    let head_dim = 128usize;
    let num_blocks = 131usize;
    let block_size = 4usize;
    let query_offset = 460usize; // complete blocks range from 115..=121 (tests partial + causal skip)
    let q_idx = det_vec(tokens * num_heads * head_dim, 1201);
    let pooled_k = det_vec(num_blocks * head_dim, 1202);
    let q_buf = device.buffer_from_bytes(&f32_bytes(&q_idx)).unwrap();
    let k_buf = device.buffer_from_bytes(&f32_bytes(&pooled_k)).unwrap();
    let scores_buf = device.buffer(tokens * num_blocks * 4).unwrap();
    let enc = device.encode().unwrap();
    encode_block_indexer_score(
        &enc,
        BlockIndexerScoreShape::new(
            tokens,
            num_heads,
            head_dim,
            num_blocks,
            block_size,
            query_offset,
        )
        .unwrap(),
        &q_buf,
        &k_buf,
        &scores_buf,
    )
    .unwrap();
    enc.finish().unwrap();
    let got_scores = read_f32(&scores_buf, tokens * num_blocks);

    let f32_to_bf16_f64 = |v: f32| -> f64 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
        f64::from(f32::from_bits(rounded))
    };
    let mut max_err_fp64 = 0.0f32;
    let mut max_err_bf16_ref = 0.0f32;
    for t in 0..tokens {
        let complete = (query_offset + t + 1) / block_size;
        for b in 0..num_blocks {
            let got = got_scores[t * num_blocks + b];
            if b >= complete {
                assert!(
                    got == f32::NEG_INFINITY,
                    "expected -inf at t={t}, b={b}, got {got}"
                );
            } else {
                let mut total_fp64 = 0.0f64;
                let mut total_bf16 = 0.0f64;
                for h in 0..num_heads {
                    let mut dot_fp64 = 0.0f64;
                    let mut dot_bf16 = 0.0f64;
                    for d in 0..head_dim {
                        let qv = q_idx[(t * num_heads + h) * head_dim + d];
                        let kv = pooled_k[b * head_dim + d];
                        dot_fp64 += f64::from(qv) * f64::from(kv);
                        dot_bf16 += f32_to_bf16_f64(qv) * f32_to_bf16_f64(kv);
                    }
                    if dot_fp64 > 0.0 {
                        total_fp64 += dot_fp64;
                    }
                    if dot_bf16 > 0.0 {
                        total_bf16 += dot_bf16;
                    }
                }
                let ref_fp64 = (total_fp64 / (head_dim as f64).sqrt()) as f32;
                let ref_bf16 = (total_bf16 / (head_dim as f64).sqrt()) as f32;
                max_err_fp64 = max_err_fp64.max((got - ref_fp64).abs());
                max_err_bf16_ref = max_err_bf16_ref.max((got - ref_bf16).abs());
            }
        }
    }
    assert!(
        max_err_bf16_ref < 5e-3,
        "block_indexer_score_tensor_f32 vs bf16-rounded ref diff {max_err_bf16_ref} (fp64 diff {max_err_fp64})"
    );
    assert!(
        max_err_fp64 < 5e-2,
        "block_indexer_score_tensor_f32 vs fp64 ref diff {max_err_fp64}"
    );

    // 2. `qsa_multirow_prep_int8_batched4_f32` vs unfused mrope + state_codec_quantize_i8_b32 + copy.
    let nq = 16usize;
    let nkv = 2usize;
    let hd = 256usize;
    let rotary_dim = 64usize;
    let idx_hd = 128usize;
    let q_dim = nq * hd;
    let kv_dim = nkv * hd;
    let kv_scales_offset = state_codec_i8_b32_scales_offset(kv_dim);
    let kv_row_bytes = state_codec_i8_b32_layer_bytes(kv_dim).next_multiple_of(4);
    let theta_base = 10_000_000.0f32;
    let selector = build_interleaved_mrope_selector([11, 11, 10], rotary_dim).unwrap();
    let selector_buf = device.buffer_from_bytes(&selector).unwrap();

    // 2 lanes: lane 0 has 1 row at old_len=3, lane 1 has 7 rows at old_len=5 (total_rows=8).
    let lane_cfg = [(0usize, 1usize, 3usize), (1usize, 7usize, 5usize)];
    let total_rows = 8usize;
    let cap = 16usize;
    let q_norm = det_vec(total_rows * q_dim, 1301);
    let k_norm = det_vec(total_rows * kv_dim, 1302);
    let v_raw = det_vec(total_rows * kv_dim, 1303);
    let idx_raw = det_vec(total_rows * idx_hd, 1304);
    let q_norm_buf = device.buffer_from_bytes(&f32_bytes(&q_norm)).unwrap();
    let k_norm_buf = device.buffer_from_bytes(&f32_bytes(&k_norm)).unwrap();
    let v_raw_buf = device.buffer_from_bytes(&f32_bytes(&v_raw)).unwrap();
    let idx_raw_buf = device.buffer_from_bytes(&f32_bytes(&idx_raw)).unwrap();

    let mut pos_bufs = Vec::new();
    let mut k_ref_bufs = Vec::new();
    let mut v_ref_bufs = Vec::new();
    let mut idx_ref_bufs = Vec::new();
    let mut k_got_bufs = Vec::new();
    let mut v_got_bufs = Vec::new();
    let mut idx_got_bufs = Vec::new();
    for (li, &(_ro, _rows, _old)) in lane_cfg.iter().enumerate() {
        let mut pos_bytes = Vec::with_capacity(cap * 12);
        for p in 0..cap {
            let base = (p as i32) + (li as i32) * 17;
            pos_bytes.extend_from_slice(&base.to_le_bytes());
            pos_bytes.extend_from_slice(&(base + 1).to_le_bytes());
            pos_bytes.extend_from_slice(&(base + 2).to_le_bytes());
        }
        pos_bufs.push(device.buffer_from_bytes(&pos_bytes).unwrap());
        let zeros_kv = vec![0u8; cap * kv_row_bytes];
        let zeros_idx = vec![0u8; cap * idx_hd * 4];
        k_ref_bufs.push(device.buffer_from_bytes(&zeros_kv).unwrap());
        v_ref_bufs.push(device.buffer_from_bytes(&zeros_kv).unwrap());
        idx_ref_bufs.push(device.buffer_from_bytes(&zeros_idx).unwrap());
        k_got_bufs.push(device.buffer_from_bytes(&zeros_kv).unwrap());
        v_got_bufs.push(device.buffer_from_bytes(&zeros_kv).unwrap());
        idx_got_bufs.push(device.buffer_from_bytes(&zeros_idx).unwrap());
    }
    let q_rot_ref = device.buffer(total_rows * q_dim * 4).unwrap();
    let q_rot_got = device.buffer(total_rows * q_dim * 4).unwrap();
    let k_rot_tmp = device.buffer(total_rows * kv_dim * 4).unwrap();

    // Unfused reference path.
    let enc_ref = device.encode().unwrap();
    for (li, &(ro, rows, old_len)) in lane_cfg.iter().enumerate() {
        let q_nv = device
            .buffer_view(&q_norm_buf, ro * q_dim * 4, rows * q_dim * 4)
            .unwrap();
        let q_rv = device
            .buffer_view(&q_rot_ref, ro * q_dim * 4, rows * q_dim * 4)
            .unwrap();
        let k_nv = device
            .buffer_view(&k_norm_buf, ro * kv_dim * 4, rows * kv_dim * 4)
            .unwrap();
        let v_rv = device
            .buffer_view(&v_raw_buf, ro * kv_dim * 4, rows * kv_dim * 4)
            .unwrap();
        let idx_sv = device
            .buffer_view(&idx_raw_buf, ro * idx_hd * 4, rows * idx_hd * 4)
            .unwrap();
        let idx_dv = device
            .buffer_view(&idx_ref_bufs[li], old_len * idx_hd * 4, rows * idx_hd * 4)
            .unwrap();
        encode_copy_f32(&enc_ref, &idx_sv, &idx_dv, rows * idx_hd).unwrap();
        let q_mrope =
            MropeShape::new(rows, nq, nkv, hd, rotary_dim, old_len, old_len + rows, cap).unwrap();
        encode_mrope_q(
            &enc_ref,
            q_mrope,
            &q_nv,
            &pos_bufs[li],
            &selector_buf,
            &q_rv,
        )
        .unwrap();
        let pos_step = device
            .buffer_view(&pos_bufs[li], old_len * 12, rows * 12)
            .unwrap();
        let k_mrope = MropeShape::new(rows, nq, nkv, hd, rotary_dim, 0, rows, rows).unwrap();
        encode_mrope_k(
            &enc_ref,
            k_mrope,
            &k_nv,
            &pos_step,
            &selector_buf,
            &k_rot_tmp,
        )
        .unwrap();
        let sc_shape = StateCodecShape {
            layers: rows,
            elements_per_layer: kv_dim,
            state_layer_bytes: kv_dim * 4,
            encoded_layer_bytes: kv_row_bytes,
        };
        encode_state_codec_quantize_i8_b32(
            &enc_ref,
            sc_shape,
            &k_rot_tmp,
            0,
            &k_ref_bufs[li],
            old_len * kv_row_bytes,
        )
        .unwrap();
        encode_state_codec_quantize_i8_b32(
            &enc_ref,
            sc_shape,
            &v_rv,
            0,
            &v_ref_bufs[li],
            old_len * kv_row_bytes,
        )
        .unwrap();
    }
    enc_ref.finish().unwrap();

    // Fused Int8 batched path.
    let prep_shape = QsaDecodePrepShape::new(nq, nkv, hd, rotary_dim, idx_hd, theta_base).unwrap();
    let lanes: Vec<QsaMultirowLaneArg<'_>> = lane_cfg
        .iter()
        .enumerate()
        .map(|(li, &(ro, rows, old_len))| QsaMultirowLaneArg {
            row_offset: ro,
            rows,
            old_len,
            positions_buf: &pos_bufs[li],
            k_cache: &k_got_bufs[li],
            v_cache: &v_got_bufs[li],
            idx_raw_cache: &idx_got_bufs[li],
        })
        .collect();
    let enc_got = device.encode().unwrap();
    encode_qsa_multirow_prep_int8_batched4_f32(
        &enc_got,
        prep_shape,
        kv_row_bytes,
        kv_scales_offset,
        &lanes,
        total_rows,
        &q_norm_buf,
        &k_norm_buf,
        &v_raw_buf,
        &idx_raw_buf,
        &selector_buf,
        &q_rot_got,
    )
    .unwrap();
    enc_got.finish().unwrap();

    let q_diff = max_abs_diff(
        &read_f32(&q_rot_ref, total_rows * q_dim),
        &read_f32(&q_rot_got, total_rows * q_dim),
    );
    assert!(q_diff < 1e-6, "qsa_multirow_prep_int8 q_rot diff {q_diff}");

    for li in 0..lane_cfg.len() {
        let kr = k_ref_bufs[li].read_range(0, cap * kv_row_bytes).unwrap();
        let kg = k_got_bufs[li].read_range(0, cap * kv_row_bytes).unwrap();
        assert_eq!(
            kr, kg,
            "lane {li} Int8 k_cache must match unfused bit-for-bit"
        );

        let vr = v_ref_bufs[li].read_range(0, cap * kv_row_bytes).unwrap();
        let vg = v_got_bufs[li].read_range(0, cap * kv_row_bytes).unwrap();
        assert_eq!(
            vr, vg,
            "lane {li} Int8 v_cache must match unfused bit-for-bit"
        );

        assert_eq!(
            read_f32(&idx_ref_bufs[li], cap * idx_hd),
            read_f32(&idx_got_bufs[li], cap * idx_hd),
            "lane {li} idx_raw_cache must match bit-for-bit"
        );
    }
}

#[test]
fn speculative_tree_ple_conv_qsa_attention_and_compaction_match_reference() {
    use metal::nn::gated_hc::{
        encode_block_sparse_gqa_tree_direct, encode_dilated_conv1d_silu_add_tree,
        encode_qsa_compact_tree_kv,
    };

    let mut kernels = required_gated_hc_kernels();
    kernels.extend_from_slice(STATE_CODEC_KERNELS);
    let device = Device::open(&kernels).expect("open Metal device");

    // 1. `dilated_conv1d_silu_add_tree_f32` on a branching 6-node tree (kernel=4, dilation=3, state_len=9).
    // Tree parents: [-1, 0, 0, 1, 2, 3] -> path [0, 1, 3, 5] and path [0, 2, 4].
    let parents: [i32; 6] = [-1, 0, 0, 1, 2, 3];
    let tokens = parents.len();
    let channels = 64usize;
    let kernel_size = 4usize;
    let dilation = 3usize;
    let state_len = (kernel_size - 1) * dilation;
    let x = det_vec(tokens * channels, 1401);
    let w = det_vec(channels * kernel_size, 1402);
    let state = det_vec(state_len * channels, 1403);
    let res_a = det_vec(tokens * channels, 1404);
    let res_b = det_vec(tokens * channels, 1405);

    let mut conv_idx = vec![-1i32; tokens * kernel_size];
    for t in 0..tokens {
        for k in 0..kernel_size {
            let dist = (kernel_size - 1 - k) * dilation;
            let mut cur = t as i32;
            let mut past = 0usize;
            for _ in 0..dist {
                if cur >= 0 {
                    cur = parents[cur as usize];
                    if cur < 0 {
                        past = 1;
                    }
                } else {
                    past += 1;
                }
            }
            conv_idx[t * kernel_size + k] = if cur >= 0 {
                (state_len as i32) + cur
            } else {
                (state_len as i32) - (past as i32)
            };
        }
    }

    let x_buf = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
    let w_buf = device.buffer_from_bytes(&f32_bytes(&w)).unwrap();
    let st_buf = device.buffer_from_bytes(&f32_bytes(&state)).unwrap();
    let ra_buf = device.buffer_from_bytes(&f32_bytes(&res_a)).unwrap();
    let rb_buf = device.buffer_from_bytes(&f32_bytes(&res_b)).unwrap();
    let idx_buf = device.buffer_from_bytes(&i32_bytes(&conv_idx)).unwrap();
    let out_buf = device.buffer(tokens * channels * 4).unwrap();
    let enc = device.encode().unwrap();
    encode_dilated_conv1d_silu_add_tree(
        &enc,
        DilatedConvShape::new(tokens, channels, kernel_size, dilation).unwrap(),
        &x_buf,
        &w_buf,
        &st_buf,
        &ra_buf,
        &rb_buf,
        &idx_buf,
        &out_buf,
    )
    .unwrap();
    enc.finish().unwrap();
    let got_conv = read_f32(&out_buf, tokens * channels);
    // Verify state was not mutated and outputs match FP64 along each branch.
    assert_eq!(read_f32(&st_buf, state_len * channels), state);
    for t in 0..tokens {
        for c in 0..channels {
            let mut acc = 0.0f64;
            for k in 0..kernel_size {
                let s = conv_idx[t * kernel_size + k];
                let xv = if s < 0 {
                    0.0
                } else if (s as usize) < state_len {
                    f64::from(state[(s as usize) * channels + c])
                } else {
                    f64::from(x[((s as usize) - state_len) * channels + c])
                };
                acc += f64::from(w[c * kernel_size + k]) * xv;
            }
            let silu = acc / (1.0 + (-acc).exp());
            let expected = (f64::from(res_a[t * channels + c])
                + f64::from(res_b[t * channels + c])
                + silu) as f32;
            let got = got_conv[t * channels + c];
            assert!(
                (got - expected).abs() < 1e-5,
                "dilated_conv1d_tree mismatch at t={t}, c={c}: got={got}, expected={expected}"
            );
        }
    }

    // 2. `block_sparse_gqa_tree_direct` across FP32, BF16, and Int8 (`hd = 256`, `gqa = 8`).
    // Prefix length `tree_base = 22` -> 5 complete blocks (0..20) + 2 prefix tail tokens (20, 21)
    // + 6 tree tokens (22..28) with branching ancestor masks!
    let tree_base = 22usize;
    let cache_len = tree_base + tokens;
    let block_size = 4usize;
    let topk_blocks = 3usize;
    let nq = 16usize;
    let nkv = 2usize;
    let hd = 256usize;
    let kv_dim = nkv * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let anc_masks: [u32; 6] = [
        0b000001, // 0
        0b000011, // 1 -> {0,1}
        0b000101, // 2 -> {0,2}
        0b001011, // 3 -> {0,1,3}
        0b010101, // 4 -> {0,2,4}
        0b101011, // 5 -> {0,1,3,5}
    ];
    let q = det_vec(tokens * nq * hd, 1410);
    let k_f32 = det_vec(cache_len * kv_dim, 1411);
    let v_f32 = det_vec(cache_len * kv_dim, 1412);
    let mut blk_indices = Vec::with_capacity(tokens * topk_blocks);
    for t in 0..tokens {
        blk_indices.extend_from_slice(&[0i32, 2, if t % 2 == 0 { 4 } else { -1 }]);
    }
    let query_ends = vec![cache_len as i32; tokens];

    let q_buf = device.buffer_from_bytes(&f32_bytes(&q)).unwrap();
    let k_f32_buf = device.buffer_from_bytes(&f32_bytes(&k_f32)).unwrap();
    let v_f32_buf = device.buffer_from_bytes(&f32_bytes(&v_f32)).unwrap();
    let bi_buf = device.buffer_from_bytes(&i32_bytes(&blk_indices)).unwrap();
    let qe_buf = device.buffer_from_bytes(&i32_bytes(&query_ends)).unwrap();
    let max_split_slots = 128 * nq;
    let partial_buf = device
        .buffer(block_sparse_split_partial_bytes(max_split_slots, hd))
        .unwrap();
    let meta_buf = device
        .buffer(block_sparse_split_meta_bytes(max_split_slots))
        .unwrap();

    // Prepare BF16 and Int8 KV buffers from the exact same FP32 K/V.
    let bf16_row_bytes = kv_dim * 2;
    let k_bf16_buf = device.buffer(cache_len * bf16_row_bytes).unwrap();
    let v_bf16_buf = device.buffer(cache_len * bf16_row_bytes).unwrap();
    let i8_scales_off = state_codec_i8_b32_scales_offset(kv_dim);
    let i8_row_bytes = state_codec_i8_b32_layer_bytes(kv_dim).next_multiple_of(4);
    let k_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
    let v_i8_buf = device.buffer(cache_len * i8_row_bytes).unwrap();
    let bf16_shape = StateCodecShape {
        layers: cache_len,
        elements_per_layer: kv_dim,
        state_layer_bytes: kv_dim * 4,
        encoded_layer_bytes: bf16_row_bytes,
    };
    let enc_kv = device.encode().unwrap();
    encode_state_codec_f32_to_bf16(&enc_kv, bf16_shape, &k_f32_buf, 0, &k_bf16_buf, 0).unwrap();
    encode_state_codec_f32_to_bf16(&enc_kv, bf16_shape, &v_f32_buf, 0, &v_bf16_buf, 0).unwrap();
    let sc_shape = StateCodecShape {
        layers: cache_len,
        elements_per_layer: kv_dim,
        state_layer_bytes: kv_dim * 4,
        encoded_layer_bytes: i8_row_bytes,
    };
    encode_state_codec_quantize_i8_b32(&enc_kv, sc_shape, &k_f32_buf, 0, &k_i8_buf, 0).unwrap();
    encode_state_codec_quantize_i8_b32(&enc_kv, sc_shape, &v_f32_buf, 0, &v_i8_buf, 0).unwrap();
    enc_kv.finish().unwrap();

    // FP64 reference over selected blocks + prefix tail [20, 21] + masked tree nodes [22..28).
    let mut ref_out = vec![0.0f32; tokens * nq * hd];
    let gqa = nq / nkv;
    for t in 0..tokens {
        let mut vis = Vec::new();
        for slot in 0..topk_blocks {
            let b = blk_indices[t * topk_blocks + slot];
            if b >= 0 {
                for off in 0..block_size {
                    vis.push((b as usize) * block_size + off);
                }
            }
        }
        let tail_start = (tree_base / block_size) * block_size;
        for kp in tail_start..cache_len {
            if kp < tree_base || ((anc_masks[t] >> (kp - tree_base)) & 1) != 0 {
                vis.push(kp);
            }
        }
        for qh in 0..nq {
            let kvh = qh / gqa;
            let mut max_s = f64::NEG_INFINITY;
            let mut scores = Vec::with_capacity(vis.len());
            for &kp in &vis {
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += f64::from(q[(t * nq + qh) * hd + d])
                        * f64::from(k_f32[(kp * nkv + kvh) * hd + d]);
                }
                let s = dot * f64::from(scale);
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut sum_w = 0.0f64;
            let mut acc = vec![0.0f64; hd];
            for (&kp, &s) in vis.iter().zip(&scores) {
                let w = (s - max_s).exp();
                sum_w += w;
                for d in 0..hd {
                    acc[d] += w * f64::from(v_f32[(kp * nkv + kvh) * hd + d]);
                }
            }
            for d in 0..hd {
                ref_out[(t * nq + qh) * hd + d] = (acc[d] / sum_w) as f32;
            }
        }
    }

    for (fmt, row_b, sc_off, kb, vb, tol) in [
        (
            KvFormat::Fp32,
            kv_dim * 4,
            0,
            &k_f32_buf,
            &v_f32_buf,
            1e-4f32,
        ),
        (
            KvFormat::Bf16,
            bf16_row_bytes,
            0,
            &k_bf16_buf,
            &v_bf16_buf,
            8e-3f32,
        ),
        (
            KvFormat::Int8,
            i8_row_bytes,
            i8_scales_off,
            &k_i8_buf,
            &v_i8_buf,
            2e-2f32,
        ),
    ] {
        let out_buf = device.buffer(tokens * nq * hd * 4).unwrap();
        let shape = BlockSparseGqaDirectShape::new(
            tokens,
            nq,
            nkv,
            hd,
            topk_blocks,
            block_size,
            cache_len,
            fmt,
            row_b,
            sc_off,
            scale,
        )
        .unwrap();
        let enc_t = device.encode().unwrap();
        encode_block_sparse_gqa_tree_direct(
            &enc_t,
            shape,
            tree_base,
            &anc_masks,
            &q_buf,
            kb,
            vb,
            &bi_buf,
            &qe_buf,
            &out_buf,
            &partial_buf,
            &meta_buf,
            max_split_slots,
        )
        .unwrap();
        enc_t.finish().unwrap();
        let got = read_f32(&out_buf, tokens * nq * hd);
        let diff = max_abs_diff(&got, &ref_out);
        assert!(
            diff < tol,
            "block_sparse_gqa_tree_direct ({fmt:?}) diff {diff} >= tol {tol}"
        );
    }

    // 3. `qsa_compact_tree_kv` in-place compaction on path [0, 2, 4].
    let path = [0usize, 2, 4];
    let idx_row_bytes = 128 * 4;
    let idx_raw = det_vec(cache_len * 128, 1420);
    let idx_buf = device.buffer_from_bytes(&f32_bytes(&idx_raw)).unwrap();
    let k_before = k_bf16_buf
        .read_range(0, cache_len * bf16_row_bytes)
        .unwrap();
    let v_before = v_bf16_buf
        .read_range(0, cache_len * bf16_row_bytes)
        .unwrap();
    let enc_c = device.encode().unwrap();
    encode_qsa_compact_tree_kv(
        &enc_c,
        tree_base,
        &path,
        bf16_row_bytes,
        idx_row_bytes,
        &k_bf16_buf,
        &v_bf16_buf,
        &idx_buf,
    )
    .unwrap();
    enc_c.finish().unwrap();
    let k_after = k_bf16_buf
        .read_range(0, cache_len * bf16_row_bytes)
        .unwrap();
    let v_after = v_bf16_buf
        .read_range(0, cache_len * bf16_row_bytes)
        .unwrap();
    let idx_after = read_f32(&idx_buf, cache_len * 128);
    for (i, &node) in path.iter().enumerate() {
        let dst = (tree_base + i) * bf16_row_bytes;
        let src = (tree_base + node) * bf16_row_bytes;
        assert_eq!(
            &k_after[dst..dst + bf16_row_bytes],
            &k_before[src..src + bf16_row_bytes]
        );
        assert_eq!(
            &v_after[dst..dst + bf16_row_bytes],
            &v_before[src..src + bf16_row_bytes]
        );
        let idst = (tree_base + i) * 128;
        let isrc = (tree_base + node) * 128;
        assert_eq!(&idx_after[idst..idst + 128], &idx_raw[isrc..isrc + 128]);
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_ngram_hash_lane(
    tokens: &[u32],
    parents: Option<&[i32]>,
    prior: &[i64],
    ngram_size: usize,
    heads_per_ngram: usize,
    eos: i64,
    mults: &[i64],
    sizes: &[i64],
    offsets: &[i64],
) -> Vec<(u32, u32)> {
    let context_len = ngram_size - 1;
    let ngram_heads = (ngram_size - 1) * heads_per_ngram;
    let mut out = Vec::with_capacity(tokens.len() * ngram_heads);
    let mut window = vec![eos; ngram_size];
    for (tok_idx, &tok) in tokens.iter().enumerate() {
        window.fill(eos);
        window[0] = i64::from(tok);
        let mut cur = match parents {
            Some(p) => p[tok_idx],
            None => tok_idx as i32 - 1,
        };
        let mut past_steps = 0usize;
        for slot in window.iter_mut().take(ngram_size).skip(1) {
            let t = if cur >= 0 {
                let u = cur as usize;
                let v = i64::from(tokens[u]);
                cur = match parents {
                    Some(p) => p[u],
                    None => cur - 1,
                };
                v
            } else {
                past_steps += 1;
                if past_steps <= context_len {
                    prior[context_len - past_steps]
                } else {
                    eos
                }
            };
            if t == eos {
                break;
            }
            *slot = t;
        }
        for ngram in 2..=ngram_size {
            let mut mixed = window[0].wrapping_mul(mults[0]);
            for s in 1..ngram {
                mixed ^= window[s].wrapping_mul(mults[s]);
            }
            let head_base = (ngram - 2) * heads_per_ngram;
            for g in 0..heads_per_ngram {
                let head_idx = head_base + g;
                let local = mixed.rem_euclid(sizes[head_idx]) as u32;
                let global = (i64::from(local) + offsets[head_idx]) as u32;
                out.push((local, global));
            }
        }
    }
    out
}

#[test]
fn ngram_hash_splitmix64_u32_linear_tree_eos_multilane_parity() {
    let device = Device::open(&[NGRAM_HASH_SPLITMIX64_U32_KERNEL]).expect("open Metal device");
    let eos = 151_645i64;
    let mults = vec![
        1_234_567_890_123_457i64,
        -9_876_543_210_987_655i64,
        4_294_967_291i64,
    ];
    let sizes = vec![
        1_000_003i64,
        1_000_033,
        1_000_037,
        1_000_039,
        1_000_081,
        1_000_099,
        1_000_117,
        1_000_121,
    ];
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut acc = 0i64;
    for &s in &sizes {
        offsets.push(acc);
        acc += s;
    }

    // 1. Multi-lane linear mode with EOS reset & strided verify_tokens packing (`stride=16`).
    let mut lane_tokens = [0u32; 32];
    let lane0_toks = [10u32, 20, eos as u32, 42, 99, 123456];
    let lane1_toks = [777u32, 888, 999, eos as u32];
    lane_tokens[..lane0_toks.len()].copy_from_slice(&lane0_toks);
    lane_tokens[16..16 + lane1_toks.len()].copy_from_slice(&lane1_toks);
    let prior0 = [500i64, 600];
    let prior1 = [eos, 300];

    let total_rows = lane0_toks.len() + lane1_toks.len();
    let ngram_heads = 8usize;
    let tok_buf = device
        .buffer_from_bytes(
            &lane_tokens
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let out_rows = device.buffer(total_rows * ngram_heads * 8).unwrap();
    let out_packed = device.buffer(total_rows * 4).unwrap();

    let shape = NgramHashShape {
        ngram_size: 3,
        heads_per_ngram: 4,
        ngram_heads,
        eos_token_id: eos,
        layer_multipliers: mults.clone(),
        head_vocab_sizes: sizes.clone(),
        head_offsets: offsets.clone(),
        use_tree_parents: false,
        pack_tokens: true,
    };
    let descs = vec![
        NgramHashLaneDesc::new(0, 0, lane0_toks.len(), &prior0).unwrap(),
        NgramHashLaneDesc::new(16, lane0_toks.len(), lane1_toks.len(), &prior1).unwrap(),
    ];
    let enc = device.encode().unwrap();
    encode_ngram_hash_splitmix64_u32(
        &enc,
        &shape,
        &descs,
        &tok_buf,
        None,
        &out_rows,
        Some(&out_packed),
    )
    .unwrap();
    enc.finish().unwrap();

    let raw_packed = out_packed.read_bytes();
    let mut got_packed = Vec::with_capacity(total_rows);
    for c in raw_packed.as_chunks::<4>().0 {
        got_packed.push(u32::from_le_bytes(*c));
    }
    let mut expected_packed = lane0_toks.to_vec();
    expected_packed.extend_from_slice(&lane1_toks);
    assert_eq!(got_packed, expected_packed);

    let raw_rows = out_rows.read_bytes();
    let mut expected = cpu_ngram_hash_lane(
        &lane0_toks,
        None,
        &prior0,
        3,
        4,
        eos,
        &mults,
        &sizes,
        &offsets,
    );
    expected.extend(cpu_ngram_hash_lane(
        &lane1_toks,
        None,
        &prior1,
        3,
        4,
        eos,
        &mults,
        &sizes,
        &offsets,
    ));
    for (i, &(exp_l, exp_g)) in expected.iter().enumerate() {
        let got_l = u32::from_le_bytes(raw_rows[i * 8..i * 8 + 4].try_into().unwrap());
        let got_g = u32::from_le_bytes(raw_rows[i * 8 + 4..i * 8 + 8].try_into().unwrap());
        assert_eq!((got_l, got_g), (exp_l, exp_g), "linear mismatch at {i}");
    }

    // 2. Tree mode with branching parents and EOS on one branch.
    let tree_toks = [11u32, 22, eos as u32, 44, 55, 66];
    let tree_parents = [-1i32, 0, 0, 1, 2, 3];
    let tree_prior = [901i64, 902];
    let t_tok_buf = device
        .buffer_from_bytes(
            &tree_toks
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let t_par_buf = device.buffer_from_bytes(&i32_bytes(&tree_parents)).unwrap();
    let t_out_rows = device.buffer(tree_toks.len() * ngram_heads * 8).unwrap();
    let mut tree_shape = shape;
    tree_shape.use_tree_parents = true;
    tree_shape.pack_tokens = false;
    let t_descs = vec![NgramHashLaneDesc::new(0, 0, tree_toks.len(), &tree_prior).unwrap()];
    let enc2 = device.encode().unwrap();
    encode_ngram_hash_splitmix64_u32(
        &enc2,
        &tree_shape,
        &t_descs,
        &t_tok_buf,
        Some(&t_par_buf),
        &t_out_rows,
        None,
    )
    .unwrap();
    enc2.finish().unwrap();

    let raw_tree = t_out_rows.read_bytes();
    let exp_tree = cpu_ngram_hash_lane(
        &tree_toks,
        Some(&tree_parents),
        &tree_prior,
        3,
        4,
        eos,
        &mults,
        &sizes,
        &offsets,
    );
    for (i, &(exp_l, exp_g)) in exp_tree.iter().enumerate() {
        let got_l = u32::from_le_bytes(raw_tree[i * 8..i * 8 + 4].try_into().unwrap());
        let got_g = u32::from_le_bytes(raw_tree[i * 8 + 4..i * 8 + 8].try_into().unwrap());
        assert_eq!((got_l, got_g), (exp_l, exp_g), "tree mismatch at {i}");
    }
}

fn f32_to_bf16_u16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7FFF);
    (bits.wrapping_add(round) >> 16) as u16
}

fn bf16_u16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn f32_to_f16_u16(v: f32) -> u16 {
    // Simple deterministic finite FP16 encoder for test scales/biases.
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x03FF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn f16_u16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        f32::from_bits(sign)
    } else {
        let f_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

#[test]
fn row_cache_gather_q4g64_f32_bf16_f16_and_oob_sentinel_parity() {
    let device = Device::open(&[ROW_CACHE_GATHER_Q4G64_F32_KERNEL]).expect("open Metal device");
    let row_width = 128usize;
    let allocated_slots = 6usize;
    let words_per_row = row_width / 8;
    let groups_per_row = row_width / 64;

    let mut packed_u32 = vec![0u32; allocated_slots * words_per_row];
    for (i, w) in packed_u32.iter_mut().enumerate() {
        *w = (i as u32)
            .wrapping_mul(0x1357_9BDF)
            .wrapping_add(0x0246_8ACE);
    }

    for &scale_dtype in &[RowCacheScaleDtype::Bf16, RowCacheScaleDtype::F16] {
        let mut meta_u16 = vec![0u16; allocated_slots * groups_per_row * 2];
        for s in 0..allocated_slots {
            for g in 0..groups_per_row {
                let sc = 0.03125f32 * ((s * groups_per_row + g + 1) as f32);
                let bi = -0.25f32 + 0.0625f32 * ((s + g) as f32);
                let (sb, bb) = match scale_dtype {
                    RowCacheScaleDtype::Bf16 => (f32_to_bf16_u16(sc), f32_to_bf16_u16(bi)),
                    RowCacheScaleDtype::F16 => (f32_to_f16_u16(sc), f32_to_f16_u16(bi)),
                };
                let idx = (s * groups_per_row + g) * 2;
                meta_u16[idx] = sb;
                meta_u16[idx + 1] = bb;
            }
        }

        // Include hits, repeats, sentinel `u32::MAX`, and out-of-bounds `allocated_slots + 99`.
        let slot_ids = [
            0u32,
            5,
            ROW_CACHE_SENTINEL_SLOT,
            2,
            allocated_slots as u32,
            allocated_slots as u32 + 99,
            5,
            3,
        ];
        let slot_buf = device
            .buffer_from_bytes(
                &slot_ids
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let packed_buf = device
            .buffer_from_bytes(
                &packed_u32
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let meta_buf = device
            .buffer_from_bytes(
                &meta_u16
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let out_buf = device.buffer(slot_ids.len() * row_width * 4).unwrap();

        let shape =
            RowCacheGatherQ4G64Shape::new(slot_ids.len(), row_width, allocated_slots, scale_dtype)
                .unwrap();
        let enc = device.encode().unwrap();
        encode_row_cache_gather_q4g64_f32(&enc, shape, &slot_buf, &packed_buf, &meta_buf, &out_buf)
            .unwrap();
        enc.finish().unwrap();

        let got = read_f32(&out_buf, slot_ids.len() * row_width);
        for (row, &slot) in slot_ids.iter().enumerate() {
            for col in 0..row_width {
                let expected =
                    if slot == ROW_CACHE_SENTINEL_SLOT || (slot as usize) >= allocated_slots {
                        0.0f32
                    } else {
                        let s = slot as usize;
                        let g = col / 64;
                        let word = packed_u32[s * words_per_row + col / 8];
                        let q = ((word >> ((col & 7) * 4)) & 0xF) as f32;
                        let m_idx = (s * groups_per_row + g) * 2;
                        let (scale, bias) = match scale_dtype {
                            RowCacheScaleDtype::Bf16 => (
                                bf16_u16_to_f32(meta_u16[m_idx]),
                                bf16_u16_to_f32(meta_u16[m_idx + 1]),
                            ),
                            RowCacheScaleDtype::F16 => (
                                f16_u16_to_f32(meta_u16[m_idx]),
                                f16_u16_to_f32(meta_u16[m_idx + 1]),
                            ),
                        };
                        q.mul_add(scale, bias)
                    };
                let diff = (got[row * row_width + col] - expected).abs();
                assert!(
                    diff <= 1e-6,
                    "dtype={scale_dtype:?} row={row} slot={slot} col={col}: got={} exp={} diff={diff}",
                    got[row * row_width + col],
                    expected
                );
            }
        }
    }
}

#[test]
fn block_indexer_topk_large_context_11bit_sram_and_tie_fallback_parity() {
    use metal::nn::{encode_block_indexer_topk, BlockIndexerTopkShape, BLOCK_INDEXER_TOPK_KERNEL};

    let device = Device::open(&[BLOCK_INDEXER_TOPK_KERNEL]).expect("Metal device");
    let tokens = 4usize;
    let num_blocks = 12_000usize; // > 4096 -> exercises 11-bit SRAM + coalesced streaming scatter
    let topk_blocks = 512usize;
    let block_size = 4usize;
    let query_offset = num_blocks * block_size;

    let mut scores = vec![0.0f32; tokens * num_blocks];
    // Row 0: distinct varied scores including negatives and zeros.
    for (b, slot) in scores.iter_mut().enumerate().take(num_blocks) {
        let h = ((b as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32;
        *slot = (h / 16_777_216.0) * 100.0 - 15.0;
    }
    // Row 1: exact ties around threshold (exercises tie-breaking ascending index order).
    for b in 0..num_blocks {
        scores[num_blocks + b] = if b % 37 == 0 {
            9.5
        } else if b % 11 == 0 {
            4.25
        } else {
            (b % 13) as f32 * 0.1
        };
    }
    // Row 2: > 2048 identical top-11-bit values (forces DRAM 3x7-bit fallback path!).
    for b in 0..num_blocks {
        scores[2 * num_blocks + b] = if b < 5000 {
            1.0 + (b as f32) * 1e-6
        } else {
            0.25
        };
    }
    // Row 3: all zeros (complete tie across all 12,000 blocks -> must return 0..512).
    // (already zeroed)

    let sc_buf = device.buffer_from_bytes(&f32_bytes(&scores)).unwrap();
    let idx_buf = device.buffer(tokens * topk_blocks * 4).unwrap();
    let qe_buf = device.buffer(tokens * 4).unwrap();
    let shape = BlockIndexerTopkShape::new(
        tokens,
        num_blocks,
        topk_blocks,
        block_size,
        query_offset,
        false,
    )
    .unwrap();

    let enc = device.encode().unwrap();
    encode_block_indexer_topk(&enc, shape, &sc_buf, &idx_buf, &qe_buf).unwrap();
    enc.finish().unwrap();

    let got_idx = read_i32(&idx_buf, tokens * topk_blocks);
    for t in 0..tokens {
        let row = &scores[t * num_blocks..(t + 1) * num_blocks];
        let mut pairs: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut expected: Vec<i32> = pairs[..topk_blocks]
            .iter()
            .map(|&(i, _)| i as i32)
            .collect();
        expected.sort_unstable();
        let got_row = &got_idx[t * topk_blocks..(t + 1) * topk_blocks];
        assert_eq!(
            got_row,
            expected.as_slice(),
            "large-context block_indexer_topk_i32 mismatch at row {t}"
        );
    }
}

#[test]
fn q8_hc_splitk_and_q6_gate_up_swiglu_and_gdn_f32_batched8_parity_and_negative_controls() {
    use metal::nn::encode_f32_to_f16;
    use metal::nn::gated_hc::{
        encode_gdn_deferred_prep_bf16_batched8, encode_gdn_deferred_prep_f32_batched8,
        encode_gdn_norm_sigmoid_to_f16, encode_hc_inject_scale_add_rmsnorm_f16,
        encode_hc_split_silu_inject_to_f16_splitk, gdn_deferred_slab_bytes, GdnDeferredLaneArg,
    };
    use metal::nn::moe::{
        encode_hc_up_gated_mix_q8_g64_m16,
        encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16,
        encode_q8_matmul_sg_tensor_m16_sk8_part, HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
        Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
    };

    let mut kernels = required_gated_hc_kernels();
    for k in [
        "f32_to_f16",
        Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
        HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
        Q6_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    ] {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    let device = Device::open(&kernels).expect("open Metal device");

    let f16_to_f32 = |bits: u16| -> f32 {
        let sign = ((bits >> 15) & 1) as u32;
        let exp = ((bits >> 10) & 0x1F) as i32;
        let mant = (bits & 0x3FF) as u32;
        if exp == 0 {
            let v = (mant as f32) * 2.0f32.powi(-24);
            return if sign != 0 { -v } else { v };
        }
        if exp == 31 {
            return if mant == 0 {
                if sign != 0 {
                    f32::NEG_INFINITY
                } else {
                    f32::INFINITY
                }
            } else {
                f32::NAN
            };
        }
        let f_exp = ((exp - 15 + 127) as u32) << 23;
        let f_mant = mant << 13;
        f32::from_bits((sign << 31) | f_exp | f_mant)
    };
    let read_f16_as_f32 = |buf: &Buffer, count: usize| -> Vec<f32> {
        let raw = buf.read_range(0, count * 2).expect("read f16 buffer");
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
            .collect()
    };
    let max_d = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let pack_q6 = |vals: &[u8]| -> Vec<u8> {
        assert!(vals.len().is_multiple_of(4));
        let mut out = Vec::with_capacity((vals.len() / 4) * 3);
        for c in vals.as_chunks::<4>().0 {
            let w: u32 = (c[0] as u32)
                | ((c[1] as u32) << 6)
                | ((c[2] as u32) << 12)
                | ((c[3] as u32) << 18);
            out.push((w & 0xFF) as u8);
            out.push(((w >> 8) & 0xFF) as u8);
            out.push(((w >> 16) & 0xFF) as u8);
        }
        out
    };
    let u16_bytes = |vals: &[u16]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    // 1. `gdn_norm_sigmoid_to_f16` vs `gdn_norm_sigmoid_f32` + `f32_to_f16` (and negative control).
    {
        let rows = 14usize;
        let hv = 8usize;
        let dv = 128usize;
        let cols = hv * dv;
        let delta = det_vec(rows * cols, 4101);
        let z = det_vec(rows * cols, 4102);
        let nw = det_vec(dv, 4103);
        let delta_b = device.buffer_from_bytes(&f32_bytes(&delta)).unwrap();
        let z_b = device.buffer_from_bytes(&f32_bytes(&z)).unwrap();
        let nw_b = device.buffer_from_bytes(&f32_bytes(&nw)).unwrap();
        let out_f32 = device.buffer(rows * cols * 4).unwrap();
        let ref_f16 = device
            .buffer(metal::nn::q4_tensor_padded_rows(rows) * cols * 2)
            .unwrap();
        let got_f16 = device.buffer(rows * cols * 2).unwrap();

        let enc_bad = device.encode().unwrap();
        assert!(encode_gdn_norm_sigmoid_to_f16(
            &enc_bad, rows, hv, 64, 1e-6, &delta_b, &z_b, None, &nw_b, &got_f16
        )
        .is_err());
        drop(enc_bad);

        let enc = device.encode().unwrap();
        encode_gdn_norm_sigmoid_f32(
            &enc, rows, hv, dv, 1e-6, &delta_b, &z_b, None, &nw_b, &out_f32,
        )
        .unwrap();
        encode_f32_to_f16(&enc, &out_f32, &ref_f16, rows, cols).unwrap();
        encode_gdn_norm_sigmoid_to_f16(
            &enc, rows, hv, dv, 1e-6, &delta_b, &z_b, None, &nw_b, &got_f16,
        )
        .unwrap();
        enc.finish().unwrap();

        let ref_vals = read_f16_as_f32(&ref_f16, rows * cols);
        let got_vals = read_f16_as_f32(&got_f16, rows * cols);
        // Reference: `gdn_norm_sigmoid_f32` + `f32_to_f16`; exact FP16 match (tol 1e-4).
        assert!(
            max_d(&ref_vals, &got_vals) <= 1e-4,
            "gdn_norm_sigmoid_to_f16 mismatch: {}",
            max_d(&ref_vals, &got_vals)
        );
    }

    // 2. `gdn_deferred_prep_f32_batched8_f32` vs `gdn_deferred_prep_bf16_batched8_f32` (2 lanes,
    //    mixed `cur_slot` and `pending_tokens`, plus negative control).
    {
        let conv_dim = 1024usize; // 2*2*128 + 512
        let hk = 2usize;
        let dk = 128usize;
        let hv = 4usize;
        let cap_rows = 16usize;
        let rows0 = 7usize;
        let rows1 = 6usize;
        let total_rows = rows0 + rows1;
        let z_cols = 512usize;
        let qzba_stride = conv_dim + z_cols + 2 * hv;

        // Quantize inputs to BF16 first so FP32 and BF16 paths see bit-identical operands.
        let qkv_raw: Vec<f32> = det_vec(total_rows * conv_dim, 4201)
            .into_iter()
            .map(|v| bf16_to_f64(f32_to_bf16(v)) as f32)
            .collect();
        let a_raw: Vec<f32> = det_vec(total_rows * hv, 4202)
            .into_iter()
            .map(|v| bf16_to_f64(f32_to_bf16(v)) as f32)
            .collect();
        let b_raw: Vec<f32> = det_vec(total_rows * hv, 4203)
            .into_iter()
            .map(|v| bf16_to_f64(f32_to_bf16(v)) as f32)
            .collect();
        let mut qzba_bf16 = vec![0u16; total_rows * qzba_stride];
        for r in 0..total_rows {
            let base = r * qzba_stride;
            for c in 0..conv_dim {
                qzba_bf16[base + c] = f32_to_bf16(qkv_raw[r * conv_dim + c]);
            }
            for h in 0..hv {
                qzba_bf16[base + conv_dim + z_cols + h] = f32_to_bf16(b_raw[r * hv + h]);
                qzba_bf16[base + conv_dim + z_cols + hv + h] = f32_to_bf16(a_raw[r * hv + h]);
            }
        }
        let cw_bf16: Vec<u16> = det_vec(conv_dim * 4, 4204)
            .into_iter()
            .map(f32_to_bf16)
            .collect();
        let a_log = det_vec(hv, 4205);
        let dt_bias = det_vec(hv, 4206);
        let slab_floats = gdn_deferred_slab_bytes(cap_rows, conv_dim, hv) / 4;
        let init_cs0 = det_vec(3 * conv_dim, 4207);
        let init_cs1 = det_vec(3 * conv_dim, 4208);
        let init_slab0 = det_vec(slab_floats, 4209);
        let init_slab1 = det_vec(slab_floats, 4210);

        let qkv_b = device.buffer_from_bytes(&f32_bytes(&qkv_raw)).unwrap();
        let a_b = device.buffer_from_bytes(&f32_bytes(&a_raw)).unwrap();
        let b_b = device.buffer_from_bytes(&f32_bytes(&b_raw)).unwrap();
        let qzba_b = device.buffer_from_bytes(&u16_bytes(&qzba_bf16)).unwrap();
        let cw_b = device.buffer_from_bytes(&u16_bytes(&cw_bf16)).unwrap();
        let alog_b = device.buffer_from_bytes(&f32_bytes(&a_log)).unwrap();
        let dt_b = device.buffer_from_bytes(&f32_bytes(&dt_bias)).unwrap();
        let dummy_rec = device.buffer(64).unwrap();

        let cs0_ref = device.buffer_from_bytes(&f32_bytes(&init_cs0)).unwrap();
        let cs1_ref = device.buffer_from_bytes(&f32_bytes(&init_cs1)).unwrap();
        let slab0_ref = device.buffer_from_bytes(&f32_bytes(&init_slab0)).unwrap();
        let slab1_ref = device.buffer_from_bytes(&f32_bytes(&init_slab1)).unwrap();

        let cs0_got = device.buffer_from_bytes(&f32_bytes(&init_cs0)).unwrap();
        let cs1_got = device.buffer_from_bytes(&f32_bytes(&init_cs1)).unwrap();
        let slab0_got = device.buffer_from_bytes(&f32_bytes(&init_slab0)).unwrap();
        let slab1_got = device.buffer_from_bytes(&f32_bytes(&init_slab1)).unwrap();

        let lanes_ref = [
            GdnDeferredLaneArg {
                row_offset: 0,
                tokens: rows0,
                pending_tokens: 3,
                cap_rows,
                cur_slot: 0,
                conv_state: &cs0_ref,
                recurrent_state: &dummy_rec,
                pending_slab: &slab0_ref,
            },
            GdnDeferredLaneArg {
                row_offset: rows0,
                tokens: rows1,
                pending_tokens: 5,
                cap_rows,
                cur_slot: 1,
                conv_state: &cs1_ref,
                recurrent_state: &dummy_rec,
                pending_slab: &slab1_ref,
            },
        ];
        let lanes_got = [
            GdnDeferredLaneArg {
                conv_state: &cs0_got,
                pending_slab: &slab0_got,
                ..lanes_ref[0]
            },
            GdnDeferredLaneArg {
                conv_state: &cs1_got,
                pending_slab: &slab1_got,
                ..lanes_ref[1]
            },
        ];

        // Negative control: empty lane list must fail cleanly.
        let enc_bad = device.encode().unwrap();
        assert!(encode_gdn_deferred_prep_f32_batched8(
            &enc_bad,
            &[],
            total_rows,
            conv_dim,
            hv,
            hk,
            dk,
            &qkv_b,
            &a_b,
            &b_b,
            &cw_b,
            &alog_b,
            &dt_b
        )
        .is_err());
        drop(enc_bad);

        let enc = device.encode().unwrap();
        encode_gdn_deferred_prep_bf16_batched8(
            &enc, &lanes_ref, total_rows, conv_dim, z_cols, hv, hk, dk, &qzba_b, &cw_b, &alog_b,
            &dt_b,
        )
        .unwrap();
        encode_gdn_deferred_prep_f32_batched8(
            &enc, &lanes_got, total_rows, conv_dim, hv, hk, dk, &qkv_b, &a_b, &b_b, &cw_b, &alog_b,
            &dt_b,
        )
        .unwrap();
        enc.finish().unwrap();

        assert_eq!(
            read_f32(&cs0_ref, 3 * conv_dim),
            read_f32(&cs0_got, 3 * conv_dim)
        );
        assert_eq!(
            read_f32(&cs1_ref, 3 * conv_dim),
            read_f32(&cs1_got, 3 * conv_dim)
        );
        assert_eq!(
            read_f32(&slab0_ref, slab_floats),
            read_f32(&slab0_got, slab_floats)
        );
        assert_eq!(
            read_f32(&slab1_ref, slab_floats),
            read_f32(&slab1_got, slab_floats)
        );
    }

    // 3. Apple10 TensorOps kernels: `q8_matmul_sg_tensor_m16_sk8_part` + `hc_inject_scale_add_rmsnorm_f16`
    //    + `hc_split_silu_inject_to_f16` (`k_splits = 8`) + `hc_up_gated_mix_q8_g64_m16`
    //    + `q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16` vs exact FP64 CPU reference.
    if device.supports_q8_tensor_matmul() && device.supports_q6_tensor_matmul() {
        // 3a. End-to-end Q8G64 HC Fast Path 2b (`hc_inject_scale_add_rmsnorm_f16` ->
        //     `q8_matmul_sg_tensor_m16_sk8_part` -> `hc_split_silu_inject_to_f16` ->
        //     `hc_up_gated_mix_q8_g64_m16` with `mixed_half`) vs exact FP64 reference.
        let rows = 14usize;
        let hc_count = 4usize;
        let hidden = 256usize;
        let hc_hidden = hc_count * hidden; // 1024
        let lowrank = 256usize;
        let down_out = lowrank + hc_count; // 260 (non-multiple of 32!)
        let inv_scale = 0.25f32;
        let eps = 1e-6f32;

        let hyper = det_vec(rows * hc_hidden, 4301);
        let branch = det_vec(rows * hidden, 4302);
        let inj_in = det_vec(rows * hc_count, 4303);
        let norm_w: Vec<f32> = det_vec(hc_hidden, 4304)
            .into_iter()
            .map(|v| 1.0 + 0.1 * v)
            .collect();

        // CPU FP64 Step 1: inject + rmsnorm
        let mut cpu_normed = vec![0.0f32; rows * hc_hidden];
        for r in 0..rows {
            let mut h_row = vec![0.0f64; hc_hidden];
            let mut sq = 0.0f64;
            for s in 0..hc_count {
                let w = inj_in[r * hc_count + s] as f64;
                for d in 0..hidden {
                    let idx = s * hidden + d;
                    let v = hyper[r * hc_hidden + idx] as f64 + branch[r * hidden + d] as f64 * w;
                    h_row[idx] = v;
                    sq += v * v;
                }
            }
            let inv_rms = 1.0 / (sq / (hc_hidden as f64) + eps as f64).sqrt();
            for i in 0..hc_hidden {
                cpu_normed[r * hc_hidden + i] = (h_row[i] * inv_rms * (norm_w[i] as f64)) as f32;
            }
        }

        let q8_down: Vec<u8> = (0..down_out * hc_hidden)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) % 256) as u8)
            .collect();
        let down_groups = hc_hidden / 64;
        let down_scales: Vec<u16> = det_vec(down_out * down_groups, 4305)
            .into_iter()
            .map(|v| f32_to_bf16(0.004 * v.abs() + 1e-4))
            .collect();
        let down_biases: Vec<u16> = det_vec(down_out * down_groups, 4306)
            .into_iter()
            .map(|v| f32_to_bf16(0.02 * v))
            .collect();

        // CPU FP64 Step 2: Q8 down_and_inject + SiLU / 2*sigmoid
        let mut cpu_down = vec![0.0f64; rows * lowrank];
        let mut cpu_inj_out = vec![0.0f32; rows * hc_count];
        for r in 0..rows {
            for c in 0..down_out {
                let mut acc = 0.0f64;
                for g in 0..down_groups {
                    let s = bf16_to_f64(down_scales[c * down_groups + g]);
                    let b = bf16_to_f64(down_biases[c * down_groups + g]);
                    for j in 0..64 {
                        let k = g * 64 + j;
                        acc += (cpu_normed[r * hc_hidden + k] as f64)
                            * ((q8_down[c * hc_hidden + k] as f64) * s + b);
                    }
                }
                let scaled = acc * (inv_scale as f64);
                if c < lowrank {
                    cpu_down[r * lowrank + c] = scaled / (1.0 + (-scaled).exp());
                } else {
                    cpu_inj_out[r * hc_count + (c - lowrank)] =
                        (2.0 / (1.0 + (-scaled).exp())) as f32;
                }
            }
        }

        // CPU FP64 Step 3: Q8 input_mix_up + sigmoid gated mix
        let q8_up: Vec<u8> = (0..hc_hidden * lowrank)
            .map(|i| ((i.wrapping_mul(53).wrapping_add(7)) % 256) as u8)
            .collect();
        let up_groups = lowrank / 64;
        let up_scales: Vec<u16> = det_vec(hc_hidden * up_groups, 4307)
            .into_iter()
            .map(|v| f32_to_bf16(0.004 * v.abs() + 1e-4))
            .collect();
        let up_biases: Vec<u16> = det_vec(hc_hidden * up_groups, 4308)
            .into_iter()
            .map(|v| f32_to_bf16(0.02 * v))
            .collect();
        let mut cpu_mixed = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            for d in 0..hidden {
                let mut acc = 0.0f64;
                for s in 0..hc_count {
                    let row_w = s * hidden + d;
                    let mut u = 0.0f64;
                    for g in 0..up_groups {
                        let sc = bf16_to_f64(up_scales[row_w * up_groups + g]);
                        let bi = bf16_to_f64(up_biases[row_w * up_groups + g]);
                        for j in 0..64 {
                            let k = g * 64 + j;
                            u += cpu_down[r * lowrank + k]
                                * ((q8_up[row_w * lowrank + k] as f64) * sc + bi);
                        }
                    }
                    let gate = 1.0 / (1.0 + (-u).exp());
                    acc += gate * (cpu_normed[r * hc_hidden + row_w] as f64);
                }
                cpu_mixed[r * hidden + d] = (acc * (1.0 / hc_count as f64)) as f32;
            }
        }

        let hyper_b = device.buffer_from_bytes(&f32_bytes(&hyper)).unwrap();
        let branch_b = device.buffer_from_bytes(&f32_bytes(&branch)).unwrap();
        let inj_in_b = device.buffer_from_bytes(&f32_bytes(&inj_in)).unwrap();
        let norm_w_b = device.buffer_from_bytes(&f32_bytes(&norm_w)).unwrap();
        let hyper_out_b = device.buffer(rows * hc_hidden * 4).unwrap();
        let normed_b = device.buffer(rows * hc_hidden * 4).unwrap();
        let normed_f16_b = device.buffer(rows * hc_hidden * 2).unwrap();
        let q8_down_b = device.buffer_from_bytes(&q8_down).unwrap();
        let down_s_b = device.buffer_from_bytes(&u16_bytes(&down_scales)).unwrap();
        let down_b_b = device.buffer_from_bytes(&u16_bytes(&down_biases)).unwrap();
        let part_b = device.buffer(8 * rows * down_out * 4).unwrap();
        let down_f16_b = device.buffer(rows * lowrank * 2).unwrap();
        let inj_out_b = device.buffer(rows * hc_count * 4).unwrap();
        let q8_up_b = device.buffer_from_bytes(&q8_up).unwrap();
        let up_s_b = device.buffer_from_bytes(&u16_bytes(&up_scales)).unwrap();
        let up_b_b = device.buffer_from_bytes(&u16_bytes(&up_biases)).unwrap();
        let mixed_b = device.buffer(rows * hidden * 4).unwrap();
        let mixed_f16_b = device.buffer(rows * hidden * 2).unwrap();

        // Negative controls: bad shapes rejected cleanly.
        let enc_bad = device.encode().unwrap();
        assert!(encode_q8_matmul_sg_tensor_m16_sk8_part(
            &enc_bad,
            17,
            down_out,
            hc_hidden,
            down_out,
            &normed_f16_b,
            &q8_down_b,
            &down_s_b,
            &down_b_b,
            &part_b
        )
        .is_err());
        assert!(encode_hc_up_gated_mix_q8_g64_m16(
            &enc_bad,
            rows,
            30,
            lowrank,
            0.25,
            &down_f16_b,
            &q8_up_b,
            &up_s_b,
            &up_b_b,
            &normed_b,
            &mixed_b,
            None
        )
        .is_err());
        drop(enc_bad);

        let enc = device.encode().unwrap();
        encode_hc_inject_scale_add_rmsnorm_f16(
            &enc,
            HcInjectRmsNormShape::new(rows, hc_count, hidden, eps).unwrap(),
            &hyper_b,
            &branch_b,
            &inj_in_b,
            &norm_w_b,
            &hyper_out_b,
            &normed_b,
            &normed_f16_b,
        )
        .unwrap();
        encode_q8_matmul_sg_tensor_m16_sk8_part(
            &enc,
            rows,
            down_out,
            hc_hidden,
            down_out,
            &normed_f16_b,
            &q8_down_b,
            &down_s_b,
            &down_b_b,
            &part_b,
        )
        .unwrap();
        encode_hc_split_silu_inject_to_f16_splitk(
            &enc,
            rows,
            lowrank,
            hc_count,
            down_out,
            8,
            inv_scale,
            &part_b,
            &down_f16_b,
            Some(&inj_out_b),
        )
        .unwrap();
        encode_hc_up_gated_mix_q8_g64_m16(
            &enc,
            rows,
            hidden,
            lowrank,
            1.0 / (hc_count as f32),
            &down_f16_b,
            &q8_up_b,
            &up_s_b,
            &up_b_b,
            &normed_b,
            &mixed_b,
            Some(&mixed_f16_b),
        )
        .unwrap();
        enc.finish().unwrap();

        let got_inj = read_f32(&inj_out_b, rows * hc_count);
        let got_mixed = read_f32(&mixed_b, rows * hidden);
        let got_mixed_f16 = read_f16_as_f32(&mixed_f16_b, rows * hidden);
        // Reference: exact FP64 CPU oracle; FP16 TensorOps tolerance <= 5e-3.
        assert!(
            max_d(&cpu_inj_out, &got_inj) < 5e-3,
            "Q8 HC inject_out mismatch: {}",
            max_d(&cpu_inj_out, &got_inj)
        );
        assert!(
            max_d(&cpu_mixed, &got_mixed) < 5e-3,
            "Q8 HC mixed_out mismatch: {}",
            max_d(&cpu_mixed, &got_mixed)
        );
        assert!(
            max_d(&got_mixed, &got_mixed_f16) < 2e-3,
            "Q8 HC mixed_half vs mixed_out mismatch: {}",
            max_d(&got_mixed, &got_mixed_f16)
        );

        // 3b. `q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16` vs exact FP64 reference.
        for &(m, n, k) in &[
            (1usize, 512usize, 1024usize),
            (14, 130, 1024),
            (16, 512, 2048),
            (24, 512, 1024),
            (32, 512, 2048),
        ] {
            let x = det_vec(m * k, 4401 + m as u64);
            let x_b = device.buffer_from_bytes(&f32_bytes(&x)).unwrap();
            let x_f16_b = device
                .buffer(metal::nn::q4_tensor_padded_rows(m) * k * 2)
                .unwrap();
            let groups = k / 64;
            let q6_g: Vec<u8> = (0..n * k)
                .map(|i| ((i.wrapping_mul(29).wrapping_add(5)) % 64) as u8)
                .collect();
            let q6_u: Vec<u8> = (0..n * k)
                .map(|i| ((i.wrapping_mul(41).wrapping_add(11)) % 64) as u8)
                .collect();
            let gs: Vec<u16> = det_vec(n * groups, 4402 + n as u64)
                .into_iter()
                .map(|v| f32_to_bf16(0.008 * v.abs() + 1e-4))
                .collect();
            let gb: Vec<u16> = det_vec(n * groups, 4403 + n as u64)
                .into_iter()
                .map(|v| f32_to_bf16(0.02 * v))
                .collect();
            let us: Vec<u16> = det_vec(n * groups, 4404 + n as u64)
                .into_iter()
                .map(|v| f32_to_bf16(0.008 * v.abs() + 1e-4))
                .collect();
            let ub: Vec<u16> = det_vec(n * groups, 4405 + n as u64)
                .into_iter()
                .map(|v| f32_to_bf16(0.02 * v))
                .collect();

            let mut cpu_y = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut ag = 0.0f64;
                    let mut au = 0.0f64;
                    for g in 0..groups {
                        let s_g = bf16_to_f64(gs[c * groups + g]);
                        let b_g = bf16_to_f64(gb[c * groups + g]);
                        let s_u = bf16_to_f64(us[c * groups + g]);
                        let b_u = bf16_to_f64(ub[c * groups + g]);
                        for j in 0..64 {
                            let ki = g * 64 + j;
                            let xv = x[r * k + ki] as f64;
                            ag += xv * ((q6_g[c * k + ki] as f64) * s_g + b_g);
                            au += xv * ((q6_u[c * k + ki] as f64) * s_u + b_u);
                        }
                    }
                    cpu_y[r * n + c] = ((ag / (1.0 + (-ag).exp())) * au) as f32;
                }
            }

            let gp_b = device.buffer_from_bytes(&pack_q6(&q6_g)).unwrap();
            let gs_b = device.buffer_from_bytes(&u16_bytes(&gs)).unwrap();
            let gb_b = device.buffer_from_bytes(&u16_bytes(&gb)).unwrap();
            let up_b = device.buffer_from_bytes(&pack_q6(&q6_u)).unwrap();
            let us_b = device.buffer_from_bytes(&u16_bytes(&us)).unwrap();
            let ub_b = device.buffer_from_bytes(&u16_bytes(&ub)).unwrap();
            let out_f16_b = device.buffer(m * n * 2).unwrap();

            // Negative control: rows > 32 rejected.
            let enc_bad = device.encode().unwrap();
            assert!(encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16(
                &enc_bad, 33, n, k, &x_f16_b, &gp_b, &gs_b, &gb_b, &up_b, &us_b, &ub_b, &out_f16_b
            )
            .is_err());
            drop(enc_bad);

            let enc = device.encode().unwrap();
            encode_f32_to_f16(&enc, &x_b, &x_f16_b, m, k).unwrap();
            encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16(
                &enc, m, n, k, &x_f16_b, &gp_b, &gs_b, &gb_b, &up_b, &us_b, &ub_b, &out_f16_b,
            )
            .unwrap();
            enc.finish().unwrap();

            let got_y = read_f16_as_f32(&out_f16_b, m * n);
            let scale_max = cpu_y.iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
            let diff = max_d(&cpu_y, &got_y);
            // Reference: exact FP64 CPU oracle; FP16 TensorOps + FP16 output tolerance <= 5e-3 scaled.
            assert!(
                diff / scale_max < 5e-3,
                "q6_matmul_gate_up_swiglu ({m}x{n}x{k}) mismatch: diff={diff}, scale={scale_max}"
            );
        }
    }
}

#[test]
fn templated_q4568_small_m_typed_kernels_and_linear_dispatch_parity_and_nan_tail_controls() {
    use metal::nn::moe::{
        encode_hc_up_gated_mix_q4_g64_m16_typed, encode_hc_up_gated_mix_q5_g64_m16_typed,
        encode_hc_up_gated_mix_q6_g64_m16_typed, encode_hc_up_gated_mix_q8_g64_m16_typed,
        encode_q4_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into,
        encode_q4_matmul_sg_tensor_m16_sk8_part_typed,
        encode_q5_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into,
        encode_q5_matmul_sg_tensor_m16_sk8_part_typed,
        encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into,
        encode_q6_matmul_sg_tensor_m16_sk8_part_typed,
        encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into,
        encode_q8_matmul_sg_tensor_m16_sk8_part_typed, EXTRA_SMALL_M_KERNELS,
    };
    use metal::nn::{
        encode_f32_to_f16_into, encode_hc_split_silu_inject_to_f16_splitk_into,
        encode_linear_typed, q4_tensor_padded_rows, required_linear_kernels, skinny_row_sums_bytes,
        w4a8_codes_bytes, w4a8_scales_bytes, F32Act, HardwareTier, LinearInput, LinearParams,
        LinearScratch, LinearWeight, RawF16Act, WeightFormat,
    };

    let probe = Device::open(&required_gated_hc_kernels()).expect("open probe Metal device");
    let tier = HardwareTier::from_device(&probe);
    if tier != HardwareTier::TensorOps {
        return;
    }

    let mut kernels = required_gated_hc_kernels();
    for k in required_linear_kernels(
        &[
            WeightFormat::Q4G64,
            WeightFormat::Q5G64,
            WeightFormat::Q6G64,
            WeightFormat::Q8G64,
        ],
        tier,
        true,
    ) {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    for &k in EXTRA_SMALL_M_KERNELS {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    let device = Device::open(&kernels).expect("open Metal device for templated Q4/Q5/Q6/Q8 tests");

    fn f32_to_f16_bits(val: f32) -> u16 {
        let b = val.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32;
        let mant = b & 0x007F_FFFF;
        if exp == 255 {
            return sign | 0x7C00 | (u16::from(mant != 0) * 0x0200);
        }
        let hexp = exp - 127 + 15;
        if hexp >= 31 {
            return sign | 0x7C00;
        }
        if hexp <= 0 {
            if hexp < -10 {
                return sign;
            }
            let m = mant | 0x0080_0000;
            let shift = (14 - hexp) as u32;
            let half_m = (m >> shift) as u16;
            let round = ((m >> (shift - 1)) & 1) as u16;
            return sign | (half_m + round);
        }
        let half_m = (mant >> 13) as u16;
        let round = ((mant >> 12) & 1) as u16;
        let rest = mant & 0x0FFF;
        let inc = if round == 1 && (rest != 0 || (half_m & 1) == 1) {
            1
        } else {
            0
        };
        sign.wrapping_add(((hexp as u16) << 10) | half_m)
            .wrapping_add(inc)
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1F) as u32;
        let mant = (h & 0x03FF) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let val = (mant as f32) * (1.0f32 / (1u32 << 24) as f32);
            return if sign != 0 { -val } else { val };
        }
        if exp == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    fn read_f16_to_f32(buf: &Buffer, count: usize) -> Vec<f32> {
        let raw = buf.read_range(0, count * 2).expect("read f16 buffer");
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
            .collect()
    }

    fn u16_le_bytes(vals: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn pack_affine_g64(bits: u32, codes: &[u8]) -> Vec<u8> {
        match bits {
            4 => {
                let mut out = Vec::with_capacity(codes.len() / 2);
                for pair in codes.as_chunks::<2>().0 {
                    out.push((pair[0] & 0x0F) | ((pair[1] & 0x0F) << 4));
                }
                out
            }
            5 => {
                let mut out = Vec::with_capacity(codes.len() * 5 / 8);
                for chunk in codes.as_chunks::<8>().0 {
                    let q0 = chunk[0] & 0x1F;
                    let q1 = chunk[1] & 0x1F;
                    let q2 = chunk[2] & 0x1F;
                    let q3 = chunk[3] & 0x1F;
                    let q4 = chunk[4] & 0x1F;
                    let q5 = chunk[5] & 0x1F;
                    let q6 = chunk[6] & 0x1F;
                    let q7 = chunk[7] & 0x1F;
                    out.push(q0 | ((q1 & 0x07) << 5));
                    out.push((q1 >> 3) | (q2 << 2) | ((q3 & 0x01) << 7));
                    out.push((q3 >> 1) | ((q4 & 0x0F) << 4));
                    out.push((q4 >> 4) | (q5 << 1) | ((q6 & 0x03) << 6));
                    out.push((q6 >> 2) | (q7 << 3));
                }
                out
            }
            6 => {
                let mut out = Vec::with_capacity(codes.len() * 3 / 4);
                for chunk in codes.as_chunks::<4>().0 {
                    let w = (chunk[0] as u32 & 0x3F)
                        | ((chunk[1] as u32 & 0x3F) << 6)
                        | ((chunk[2] as u32 & 0x3F) << 12)
                        | ((chunk[3] as u32 & 0x3F) << 18);
                    out.push((w & 0xFF) as u8);
                    out.push(((w >> 8) & 0xFF) as u8);
                    out.push(((w >> 16) & 0xFF) as u8);
                }
                out
            }
            8 => codes.to_vec(),
            _ => unreachable!(),
        }
    }

    #[allow(clippy::type_complexity)]
    fn make_quant_weight(
        device: &Device,
        bits: u32,
        out_f: usize,
        in_f: usize,
        seed: u64,
    ) -> (Buffer, Buffer, Buffer, Vec<u8>, Vec<f64>) {
        let groups = in_f / 64;
        let max_q = 1u32 << bits;
        let mut state = seed | 1;
        let mut codes = Vec::with_capacity(out_f * in_f);
        for _ in 0..out_f * in_f {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            codes.push(((state >> 33) as u32 % max_q) as u8);
        }
        let scale_step = 0.08f32 / (max_q as f32);
        let scales: Vec<u16> = det_vec(out_f * groups, seed ^ 0xA11CE)
            .into_iter()
            .map(|v| f32_to_bf16(scale_step * v.abs() + 2e-4))
            .collect();
        let biases: Vec<u16> = det_vec(out_f * groups, seed ^ 0xB1A5)
            .into_iter()
            .map(|v| f32_to_bf16(0.03 * v))
            .collect();
        let mut dequant = vec![0.0f64; out_f * in_f];
        for r in 0..out_f {
            for g in 0..groups {
                let s = bf16_to_f64(scales[r * groups + g]);
                let b = bf16_to_f64(biases[r * groups + g]);
                for j in 0..64 {
                    let c = g * 64 + j;
                    dequant[r * in_f + c] = (codes[r * in_f + c] as f64) * s + b;
                }
            }
        }
        let packed_bytes = pack_affine_g64(bits, &codes);
        (
            device.buffer_from_bytes(&packed_bytes).unwrap(),
            device.buffer_from_bytes(&u16_le_bytes(&scales)).unwrap(),
            device.buffer_from_bytes(&u16_le_bytes(&biases)).unwrap(),
            packed_bytes,
            dequant,
        )
    }

    // Helper: create a 256-row FP16 buffer filled completely with `0x7E00` (f16::NAN),
    // overwriting only `[0..rows * cols]` with valid FP16 values.
    let make_poisoned_f16 = |x_f32: &[f32], rows: usize, cols: usize, cap_rows: usize| {
        let mut words = vec![0x7E00u16; cap_rows * cols];
        for (dst, &src) in words[..rows * cols].iter_mut().zip(&x_f32[..rows * cols]) {
            *dst = f32_to_f16_bits(src);
        }
        let x_quant_f64: Vec<f64> = words[..rows * cols]
            .iter()
            .map(|&h| f16_bits_to_f32(h) as f64)
            .collect();
        let buf = device.buffer_from_bytes(&u16_le_bytes(&words)).unwrap();
        (buf, x_quant_f64)
    };

    // -------------------------------------------------------------------------
    // 1. Typed `m16_sk8_part` + `hc_split_silu_inject_to_f16` + `hc_up_gated_mix_q{4,5,6,8}_g64_m16`
    //    across Q4, Q5, Q6, Q8 with `0x7E00` NaN tail rows + shape & bitstream negative controls.
    // -------------------------------------------------------------------------
    for bits in [4u32, 5, 6, 8] {
        let hc_count = 4usize;
        let hidden = 128usize;
        let hc_hidden = hc_count * hidden; // 512
        let lowrank = 128usize;
        let down_out = lowrank + hc_count; // 132 (non-multiple of 32!)
        let out_stride = 144usize; // > down_out to exercise strided partials!
        let inv_scale = 0.25f32;

        let (down_p, down_s, down_b, down_raw_bytes, down_dq) =
            make_quant_weight(&device, bits, down_out, hc_hidden, 0x7100 + bits as u64);
        let (up_p, up_s, up_b, _, up_dq) =
            make_quant_weight(&device, bits, hc_hidden, lowrank, 0x7200 + bits as u64);

        for &rows in &[7usize, 14] {
            let normed_f32 = det_vec(rows * hc_hidden, 0x7300 + (bits as u64) * 31 + rows as u64);
            let (normed_f16_poisoned, normed_f64) =
                make_poisoned_f16(&normed_f32, rows, hc_hidden, 64);
            // Quantize `normed_b` to exact FP16-rounded values so FP32 `normed` matches `normed_f16`.
            let normed_quant_f32: Vec<f32> = normed_f64.iter().map(|&v| v as f32).collect();
            let normed_b = device
                .buffer_from_bytes(&f32_bytes(&normed_quant_f32))
                .unwrap();

            // Exact `rows * hc_hidden * 2` unpadded slice AND NaN-tailed 64-row unpadded view.
            let exact_slice = normed_f16_poisoned
                .byte_slice(0, rows * hc_hidden * 2)
                .unwrap();
            let act_in_nan_buf = RawF16Act::unpadded(normed_f16_poisoned, rows, hc_hidden).unwrap();
            let act_exact = RawF16Act::unpadded(exact_slice, rows, hc_hidden).unwrap();

            let mut cpu_inj = vec![0.0f32; rows * hc_count];
            let mut cpu_down_f16 = vec![0.0f64; rows * lowrank];
            for r in 0..rows {
                for c in 0..down_out {
                    let mut acc = 0.0f64;
                    for k in 0..hc_hidden {
                        acc += normed_f64[r * hc_hidden + k] * down_dq[c * hc_hidden + k];
                    }
                    let scaled = acc * (inv_scale as f64);
                    if c < lowrank {
                        let silu = (scaled / (1.0 + (-scaled).exp())) as f32;
                        cpu_down_f16[r * lowrank + c] =
                            f16_bits_to_f32(f32_to_f16_bits(silu)) as f64;
                    } else {
                        cpu_inj[r * hc_count + (c - lowrank)] =
                            (2.0 / (1.0 + (-scaled).exp())) as f32;
                    }
                }
            }
            let mut cpu_mixed = vec![0.0f32; rows * hidden];
            for r in 0..rows {
                for d in 0..hidden {
                    let mut acc = 0.0f64;
                    for s in 0..hc_count {
                        let row_w = s * hidden + d;
                        let mut u = 0.0f64;
                        for k in 0..lowrank {
                            u += cpu_down_f16[r * lowrank + k] * up_dq[row_w * lowrank + k];
                        }
                        let gate = 1.0 / (1.0 + (-u).exp());
                        acc += gate * normed_f64[r * hc_hidden + row_w];
                    }
                    cpu_mixed[r * hidden + d] = (acc * 0.25) as f32;
                }
            }

            for act in [act_in_nan_buf, act_exact] {
                let part_b = device.buffer(8 * rows * out_stride * 4).unwrap();
                let (down_f16_poisoned, _) =
                    make_poisoned_f16(&vec![0.0; rows * lowrank], 0, lowrank, 64);
                let inj_out_b = device.buffer(rows * hc_count * 4).unwrap();
                let mixed_b = device.buffer(rows * hidden * 4).unwrap();
                let mixed_f16_b = device.buffer(rows * hidden * 2).unwrap();

                let enc = device.encode().unwrap();
                match bits {
                    4 => encode_q4_matmul_sg_tensor_m16_sk8_part_typed(
                        &enc, down_out, out_stride, &act, &down_p, &down_s, &down_b, &part_b,
                    )
                    .unwrap(),
                    5 => encode_q5_matmul_sg_tensor_m16_sk8_part_typed(
                        &enc, down_out, out_stride, &act, &down_p, &down_s, &down_b, &part_b,
                    )
                    .unwrap(),
                    6 => encode_q6_matmul_sg_tensor_m16_sk8_part_typed(
                        &enc, down_out, out_stride, &act, &down_p, &down_s, &down_b, &part_b,
                    )
                    .unwrap(),
                    8 => encode_q8_matmul_sg_tensor_m16_sk8_part_typed(
                        &enc, down_out, out_stride, &act, &down_p, &down_s, &down_b, &part_b,
                    )
                    .unwrap(),
                    _ => unreachable!(),
                }
                let down_act = encode_hc_split_silu_inject_to_f16_splitk_into(
                    &enc,
                    rows,
                    lowrank,
                    hc_count,
                    out_stride,
                    8,
                    inv_scale,
                    &part_b,
                    &down_f16_poisoned,
                    Some(&inj_out_b),
                )
                .unwrap();
                assert_eq!(down_act.rows(), rows);
                assert_eq!(down_act.zero_padded_rows(), rows);
                let mixed_act = match bits {
                    4 => encode_hc_up_gated_mix_q4_g64_m16_typed(
                        &enc,
                        hidden,
                        0.25,
                        &down_act,
                        &up_p,
                        &up_s,
                        &up_b,
                        &normed_b,
                        &mixed_b,
                        Some(&mixed_f16_b),
                    )
                    .unwrap(),
                    5 => encode_hc_up_gated_mix_q5_g64_m16_typed(
                        &enc,
                        hidden,
                        0.25,
                        &down_act,
                        &up_p,
                        &up_s,
                        &up_b,
                        &normed_b,
                        &mixed_b,
                        Some(&mixed_f16_b),
                    )
                    .unwrap(),
                    6 => encode_hc_up_gated_mix_q6_g64_m16_typed(
                        &enc,
                        hidden,
                        0.25,
                        &down_act,
                        &up_p,
                        &up_s,
                        &up_b,
                        &normed_b,
                        &mixed_b,
                        Some(&mixed_f16_b),
                    )
                    .unwrap(),
                    8 => encode_hc_up_gated_mix_q8_g64_m16_typed(
                        &enc,
                        hidden,
                        0.25,
                        &down_act,
                        &up_p,
                        &up_s,
                        &up_b,
                        &normed_b,
                        &mixed_b,
                        Some(&mixed_f16_b),
                    )
                    .unwrap(),
                    _ => unreachable!(),
                }
                .expect("mixed_half RawF16Act returned");
                assert_eq!(
                    (
                        mixed_act.rows(),
                        mixed_act.zero_padded_rows(),
                        mixed_act.cols()
                    ),
                    (rows, rows, hidden)
                );
                enc.finish().unwrap();

                let got_inj = read_f32(&inj_out_b, rows * hc_count);
                let got_mixed = read_f32(&mixed_b, rows * hidden);
                let got_mixed_f16 = read_f16_to_f32(mixed_act.buf(), rows * hidden);
                assert!(
                    got_inj.iter().all(|v| v.is_finite())
                        && got_mixed.iter().all(|v| v.is_finite())
                        && got_mixed_f16.iter().all(|v| v.is_finite()),
                    "Q{bits} HC produced NaN/Inf at rows={rows}"
                );
                // Reference: exact FP64 CPU oracle; FP16 TensorOps tolerance <= 5e-3.
                assert!(
                    max_abs_diff(&cpu_inj, &got_inj) < 5e-3,
                    "Q{bits} m16_sk8_part inject mismatch (rows={rows}): {}",
                    max_abs_diff(&cpu_inj, &got_inj)
                );
                assert!(
                    max_abs_diff(&cpu_mixed, &got_mixed) < 5e-3,
                    "Q{bits} hc_up_gated_mix mismatch (rows={rows}): {}",
                    max_abs_diff(&cpu_mixed, &got_mixed)
                );
                assert!(
                    max_abs_diff(&got_mixed, &got_mixed_f16) < 2e-3,
                    "Q{bits} hc_up_gated_mix mixed_half mismatch (rows={rows}): {}",
                    max_abs_diff(&got_mixed, &got_mixed_f16)
                );
            }
        }

        // Also test 2D M-tiled `hc_up_gated_mix_q{4,5,6,8}_g64_m16` at `rows = 35` (`grid.y = 3`)
        // with `0x7E00` NaN tail rows `35..64`.
        {
            let rows = 35usize;
            let down_src = det_vec(rows * lowrank, 0x7400 + bits as u64);
            let (down_poisoned, down_f64) = make_poisoned_f16(&down_src, rows, lowrank, 64);
            let down_act = RawF16Act::unpadded(down_poisoned, rows, lowrank).unwrap();
            let normed_f32 = det_vec(rows * hc_hidden, 0x7450 + bits as u64);
            let normed_b = device.buffer_from_bytes(&f32_bytes(&normed_f32)).unwrap();
            let mixed_b = device.buffer(rows * hidden * 4).unwrap();

            let mut cpu_mixed = vec![0.0f32; rows * hidden];
            for r in 0..rows {
                for d in 0..hidden {
                    let mut acc = 0.0f64;
                    for s in 0..hc_count {
                        let row_w = s * hidden + d;
                        let mut u = 0.0f64;
                        for k in 0..lowrank {
                            u += down_f64[r * lowrank + k] * up_dq[row_w * lowrank + k];
                        }
                        let gate = 1.0 / (1.0 + (-u).exp());
                        acc += gate * (normed_f32[r * hc_hidden + row_w] as f64);
                    }
                    cpu_mixed[r * hidden + d] = (acc * 0.25) as f32;
                }
            }

            let enc = device.encode().unwrap();
            match bits {
                4 => encode_hc_up_gated_mix_q4_g64_m16_typed(
                    &enc, hidden, 0.25, &down_act, &up_p, &up_s, &up_b, &normed_b, &mixed_b, None,
                )
                .unwrap(),
                5 => encode_hc_up_gated_mix_q5_g64_m16_typed(
                    &enc, hidden, 0.25, &down_act, &up_p, &up_s, &up_b, &normed_b, &mixed_b, None,
                )
                .unwrap(),
                6 => encode_hc_up_gated_mix_q6_g64_m16_typed(
                    &enc, hidden, 0.25, &down_act, &up_p, &up_s, &up_b, &normed_b, &mixed_b, None,
                )
                .unwrap(),
                8 => encode_hc_up_gated_mix_q8_g64_m16_typed(
                    &enc, hidden, 0.25, &down_act, &up_p, &up_s, &up_b, &normed_b, &mixed_b, None,
                )
                .unwrap(),
                _ => unreachable!(),
            };
            enc.finish().unwrap();
            let got_mixed = read_f32(&mixed_b, rows * hidden);
            assert!(got_mixed.iter().all(|v| v.is_finite()));
            assert!(
                max_abs_diff(&cpu_mixed, &got_mixed) < 5e-3,
                "Q{bits} hc_up_gated_mix M=35 mismatch: {}",
                max_abs_diff(&cpu_mixed, &got_mixed)
            );
        }

        // Shape & bitstream negative controls for `m16_sk8_part` and `hc_up_gated_mix`.
        {
            let bad_act17 =
                RawF16Act::unpadded(device.buffer(17 * hc_hidden * 2).unwrap(), 17, hc_hidden)
                    .unwrap();
            let ok_act8 =
                RawF16Act::unpadded(device.buffer(8 * hc_hidden * 2).unwrap(), 8, hc_hidden)
                    .unwrap();
            let bad_lowrank_act =
                RawF16Act::unpadded(device.buffer(8 * 96 * 2).unwrap(), 8, 96).unwrap();
            let dummy_part = device.buffer(8 * 17 * out_stride * 4).unwrap();
            let dummy_norm = device.buffer(8 * hc_hidden * 4).unwrap();
            let dummy_mix = device.buffer(8 * hidden * 4).unwrap();
            let enc_bad = device.encode().unwrap();
            let res_m17 = match bits {
                4 => encode_q4_matmul_sg_tensor_m16_sk8_part_typed(
                    &enc_bad,
                    down_out,
                    out_stride,
                    &bad_act17,
                    &down_p,
                    &down_s,
                    &down_b,
                    &dummy_part,
                ),
                5 => encode_q5_matmul_sg_tensor_m16_sk8_part_typed(
                    &enc_bad,
                    down_out,
                    out_stride,
                    &bad_act17,
                    &down_p,
                    &down_s,
                    &down_b,
                    &dummy_part,
                ),
                6 => encode_q6_matmul_sg_tensor_m16_sk8_part_typed(
                    &enc_bad,
                    down_out,
                    out_stride,
                    &bad_act17,
                    &down_p,
                    &down_s,
                    &down_b,
                    &dummy_part,
                ),
                8 => encode_q8_matmul_sg_tensor_m16_sk8_part_typed(
                    &enc_bad,
                    down_out,
                    out_stride,
                    &bad_act17,
                    &down_p,
                    &down_s,
                    &down_b,
                    &dummy_part,
                ),
                _ => unreachable!(),
            };
            assert!(res_m17.is_err(), "Q{bits} m16_sk8_part must reject rows=17");

            // Bad stride < out_features rejected.
            let res_stride = match bits {
                4 => encode_q4_matmul_sg_tensor_m16_sk8_part_typed(
                    &enc_bad,
                    down_out,
                    down_out - 1,
                    &ok_act8,
                    &down_p,
                    &down_s,
                    &down_b,
                    &dummy_part,
                ),
                5 => encode_q5_matmul_sg_tensor_m16_sk8_part_typed(
                    &enc_bad,
                    down_out,
                    down_out - 1,
                    &ok_act8,
                    &down_p,
                    &down_s,
                    &down_b,
                    &dummy_part,
                ),
                6 => encode_q6_matmul_sg_tensor_m16_sk8_part_typed(
                    &enc_bad,
                    down_out,
                    down_out - 1,
                    &ok_act8,
                    &down_p,
                    &down_s,
                    &down_b,
                    &dummy_part,
                ),
                8 => encode_q8_matmul_sg_tensor_m16_sk8_part_typed(
                    &enc_bad,
                    down_out,
                    down_out - 1,
                    &ok_act8,
                    &down_p,
                    &down_s,
                    &down_b,
                    &dummy_part,
                ),
                _ => unreachable!(),
            };
            assert!(
                res_stride.is_err(),
                "Q{bits} m16_sk8_part must reject out_stride < out_features"
            );

            // Unaligned hidden_size (30) and non-64-aligned lowrank (96) rejected by hc_up_gated_mix.
            let ok_down_act =
                RawF16Act::unpadded(device.buffer(8 * lowrank * 2).unwrap(), 8, lowrank).unwrap();
            let res_hid = match bits {
                4 => encode_hc_up_gated_mix_q4_g64_m16_typed(
                    &enc_bad,
                    30,
                    0.25,
                    &ok_down_act,
                    &up_p,
                    &up_s,
                    &up_b,
                    &dummy_norm,
                    &dummy_mix,
                    None,
                ),
                5 => encode_hc_up_gated_mix_q5_g64_m16_typed(
                    &enc_bad,
                    30,
                    0.25,
                    &ok_down_act,
                    &up_p,
                    &up_s,
                    &up_b,
                    &dummy_norm,
                    &dummy_mix,
                    None,
                ),
                6 => encode_hc_up_gated_mix_q6_g64_m16_typed(
                    &enc_bad,
                    30,
                    0.25,
                    &ok_down_act,
                    &up_p,
                    &up_s,
                    &up_b,
                    &dummy_norm,
                    &dummy_mix,
                    None,
                ),
                8 => encode_hc_up_gated_mix_q8_g64_m16_typed(
                    &enc_bad,
                    30,
                    0.25,
                    &ok_down_act,
                    &up_p,
                    &up_s,
                    &up_b,
                    &dummy_norm,
                    &dummy_mix,
                    None,
                ),
                _ => unreachable!(),
            };
            assert!(res_hid.is_err());
            let res_lr = match bits {
                4 => encode_hc_up_gated_mix_q4_g64_m16_typed(
                    &enc_bad,
                    hidden,
                    0.25,
                    &bad_lowrank_act,
                    &up_p,
                    &up_s,
                    &up_b,
                    &dummy_norm,
                    &dummy_mix,
                    None,
                ),
                5 => encode_hc_up_gated_mix_q5_g64_m16_typed(
                    &enc_bad,
                    hidden,
                    0.25,
                    &bad_lowrank_act,
                    &up_p,
                    &up_s,
                    &up_b,
                    &dummy_norm,
                    &dummy_mix,
                    None,
                ),
                6 => encode_hc_up_gated_mix_q6_g64_m16_typed(
                    &enc_bad,
                    hidden,
                    0.25,
                    &bad_lowrank_act,
                    &up_p,
                    &up_s,
                    &up_b,
                    &dummy_norm,
                    &dummy_mix,
                    None,
                ),
                8 => encode_hc_up_gated_mix_q8_g64_m16_typed(
                    &enc_bad,
                    hidden,
                    0.25,
                    &bad_lowrank_act,
                    &up_p,
                    &up_s,
                    &up_b,
                    &dummy_norm,
                    &dummy_mix,
                    None,
                ),
                _ => unreachable!(),
            };
            assert!(res_lr.is_err());
            drop(enc_bad);

            // Bitstream perturbation negative control on Q5: 1-bit shift of packed Q5 weights MUST
            // fail the 5e-3 FP64 parity gate!
            if bits == 5 {
                let mut corrupted = down_raw_bytes.clone();
                for b in &mut corrupted {
                    *b = b.rotate_left(1);
                }
                let bad_down_p = device.buffer_from_bytes(&corrupted).unwrap();
                let x_src = det_vec(7 * hc_hidden, 0x7300 + 5 * 31 + 7);
                let (x_f16_b, x_f64) = make_poisoned_f16(&x_src, 7, hc_hidden, 16);
                let act7 = RawF16Act::unpadded(x_f16_b, 7, hc_hidden).unwrap();
                let part_b = device.buffer(8 * 7 * down_out * 4).unwrap();
                let enc = device.encode().unwrap();
                encode_q5_matmul_sg_tensor_m16_sk8_part_typed(
                    &enc,
                    down_out,
                    down_out,
                    &act7,
                    &bad_down_p,
                    &down_s,
                    &down_b,
                    &part_b,
                )
                .unwrap();
                enc.finish().unwrap();
                let parts = read_f32(&part_b, 8 * 7 * down_out);
                let mut reduced0 = 0.0f32;
                for s in 0..8 {
                    reduced0 += parts[s * 7 * down_out];
                }
                let mut ref0 = 0.0f64;
                for k in 0..hc_hidden {
                    ref0 += x_f64[k] * down_dq[k];
                }
                assert!(
                    (reduced0 - ref0 as f32).abs() > 5e-2,
                    "1-bit-shifted Q5 bitstream negative control must violate parity!"
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Typed `q{4,5,6,8}_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into`
    //    across Q4, Q5, Q6, Q8 (including unaligned N=130, 0x7E00 NaN tail rows,
    //    and direct unpadded RawF16Act handoff into `encode_linear_typed`).
    // -------------------------------------------------------------------------
    for bits in [4u32, 5, 6, 8] {
        for &(m, n, k) in &[
            (2usize, 130usize, 1024usize),
            (7, 192, 1024),
            (16, 256, 512),
        ] {
            let x_src = det_vec(m * k, 0x7500 + (bits as u64) * 43 + (m * n) as u64);
            let (x_poisoned, x_f64) = make_poisoned_f16(&x_src, m, k, 32);
            let x_act = RawF16Act::unpadded(x_poisoned, m, k).unwrap();

            let (gp, gs, gb, _, g_dq) =
                make_quant_weight(&device, bits, n, k, 0x7600 + (bits as u64) * 17 + n as u64);
            let (up, us, ub, _, u_dq) =
                make_quant_weight(&device, bits, n, k, 0x7700 + (bits as u64) * 19 + n as u64);

            let mut cpu_y = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut ag = 0.0f64;
                    let mut au = 0.0f64;
                    for ki in 0..k {
                        let xv = x_f64[r * k + ki];
                        ag += xv * g_dq[c * k + ki];
                        au += xv * u_dq[c * k + ki];
                    }
                    cpu_y[r * n + c] = ((ag / (1.0 + (-ag).exp())) * au) as f32;
                }
            }

            // Pre-poison destination buffer with `0x7E00` NaN across 32 rows!
            let (out_poisoned, _) = make_poisoned_f16(&[], 0, n, 32);

            let enc = device.encode().unwrap();
            let swiglu_act = match bits {
                4 => encode_q4_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                    &enc,
                    n,
                    &x_act,
                    &gp,
                    &gs,
                    &gb,
                    &up,
                    &us,
                    &ub,
                    &out_poisoned,
                )
                .unwrap(),
                5 => encode_q5_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                    &enc,
                    n,
                    &x_act,
                    &gp,
                    &gs,
                    &gb,
                    &up,
                    &us,
                    &ub,
                    &out_poisoned,
                )
                .unwrap(),
                6 => encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                    &enc,
                    n,
                    &x_act,
                    &gp,
                    &gs,
                    &gb,
                    &up,
                    &us,
                    &ub,
                    &out_poisoned,
                )
                .unwrap(),
                8 => encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                    &enc,
                    n,
                    &x_act,
                    &gp,
                    &gs,
                    &gb,
                    &up,
                    &us,
                    &ub,
                    &out_poisoned,
                )
                .unwrap(),
                _ => unreachable!(),
            };
            assert_eq!(
                (
                    swiglu_act.rows(),
                    swiglu_act.zero_padded_rows(),
                    swiglu_act.cols()
                ),
                (m, m, n)
            );
            enc.finish().unwrap();

            let got_y = read_f16_to_f32(swiglu_act.buf(), m * n);
            assert!(got_y.iter().all(|v| v.is_finite()));
            let scale_max = cpu_y.iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
            let diff = max_abs_diff(&cpu_y, &got_y);
            // Reference: exact FP64 CPU oracle; FP16 TensorOps + FP16 output tolerance <= 5e-3 scaled.
            assert!(
                diff / scale_max < 5e-3,
                "Q{bits} gate_up_swiglu ({m}x{n}x{k}) mismatch: diff={diff}, scale={scale_max}"
            );

            // When `n % 64 == 0` (e.g. `m = 7, n = 192`), feed the unpadded `swiglu_act`
            // (whose tail rows `7..32` in `out_poisoned` are still `0x7E00` NaN!) directly into
            // `encode_linear_typed` (`down_proj`) and verify zero NaNs!
            if m == 7 && n.is_multiple_of(64) {
                let down_n = 128usize;
                let (dp, ds, db, _, d_dq) =
                    make_quant_weight(&device, bits, down_n, n, 0x7790 + bits as u64);
                let down_out_b = device.buffer(m * down_n * 4).unwrap();
                let w = match bits {
                    4 => LinearWeight::Q4G64 {
                        packed: &dp,
                        scales: &ds,
                        biases: &db,
                    },
                    5 => LinearWeight::Q5G64 {
                        packed: &dp,
                        scales: &ds,
                        biases: &db,
                    },
                    6 => LinearWeight::Q6G64 {
                        packed: &dp,
                        scales: &ds,
                        biases: &db,
                    },
                    8 => LinearWeight::Q8G64 {
                        packed: &dp,
                        scales: &ds,
                        biases: &db,
                    },
                    _ => unreachable!(),
                };
                let enc2 = device.encode().unwrap();
                encode_linear_typed(
                    &enc2,
                    LinearParams::f32_out(m, down_n, n),
                    LinearInput::RawF16(swiglu_act),
                    w,
                    &down_out_b,
                    LinearScratch::default(),
                )
                .unwrap();
                enc2.finish().unwrap();
                let got_down = read_f32(&down_out_b, m * down_n);
                assert!(
                    got_down.iter().all(|v| v.is_finite()),
                    "Q{bits} downstream sg_tensor read NaN tail from unpadded SwiGLU output!"
                );
                let mut ref_down = vec![0.0f32; m * down_n];
                for r in 0..m {
                    for c in 0..down_n {
                        let mut acc = 0.0f64;
                        for j in 0..n {
                            acc += (got_y[r * n + j] as f64) * d_dq[c * n + j];
                        }
                        ref_down[r * down_n + c] = acc as f32;
                    }
                }
                let down_scale = ref_down.iter().fold(1.0f32, |a, &v| a.max(v.abs()));
                assert!(
                    max_abs_diff(&ref_down, &got_down) / down_scale < 5e-3,
                    "Q{bits} SwiGLU -> down_proj mismatch"
                );
            }
        }

        // Negative controls: `rows = 33` and unaligned `in_features = 96` rejected.
        let act33 = RawF16Act::unpadded(device.buffer(33 * 128 * 2).unwrap(), 33, 128).unwrap();
        let act_k96 = RawF16Act::unpadded(device.buffer(4 * 96 * 2).unwrap(), 4, 96).unwrap();
        let dummy = device.buffer(64 * 128 * 4).unwrap();
        let enc_bad = device.encode().unwrap();
        for bad_act in [&act33, &act_k96] {
            let res = match bits {
                4 => encode_q4_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                    &enc_bad, 128, bad_act, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                ),
                5 => encode_q5_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                    &enc_bad, 128, bad_act, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                ),
                6 => encode_q6_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                    &enc_bad, 128, bad_act, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                ),
                8 => encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
                    &enc_bad, 128, bad_act, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                ),
                _ => unreachable!(),
            };
            assert!(res.is_err());
        }
        drop(enc_bad);
    }

    // -------------------------------------------------------------------------
    // 3. `encode_linear_typed` across Q4G64, Q5G64, Q6G64, Q8G64 and
    //    `M in {2, 7, 8, 9, 14, 16, 17, 32, 35, 140}` (both `F32Act` and `RawF16Act`,
    //    with `0x7E00` NaN tail-row poisoning on unpadded `RawF16Act`).
    //    - `(N = 130, K = 1024)` exercises narrow unaligned `sk8_r8` / `sk8_m16` / `sk8_r32` / `m64`
    //      and unpadded `M = 140` (`128 + 12`) tail split.
    //    - `(N = 4100, K = 128)` exercises wide unaligned `sk4_r8` / `sk4_m16` / `sk4_r32` / `m64`
    //      and wide `out_features >= 4096` `M = 140` (`128 + 12`) tail split.
    // -------------------------------------------------------------------------
    let m_sweep = [2usize, 7, 8, 9, 14, 16, 17, 32, 35, 140];
    let max_m = 140usize;
    for &(n, k) in &[(130usize, 1024usize), (4100, 128)] {
        let x_f32_full = det_vec(max_m * k, 0x7800 + (n ^ k) as u64);
        // Quantize `x_f32_full` to exact FP16-representable floats so `F32Act` and `RawF16Act`
        // share one exact FP64 reference `[max_m, n]`!
        let x_f16_words: Vec<u16> = x_f32_full.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let x_quant_f32: Vec<f32> = x_f16_words.iter().map(|&h| f16_bits_to_f32(h)).collect();
        let x_f32_buf = device.buffer_from_bytes(&f32_bytes(&x_quant_f32)).unwrap();

        let act_scratch = device.buffer(q4_tensor_padded_rows(max_m) * k * 2).unwrap();
        let sums_scratch = device.buffer(skinny_row_sums_bytes(k)).unwrap();
        let codes_scratch = device.buffer(w4a8_codes_bytes(max_m, k)).unwrap();
        let scales_scratch = device.buffer(w4a8_scales_bytes(max_m, k)).unwrap();
        let scratch = LinearScratch::new()
            .with_activation(Some(&act_scratch))
            .with_skinny_row_sums(Some(&sums_scratch))
            .with_w4a8_codes(Some(&codes_scratch))
            .with_mxu_or_w4a8_scales(Some(&scales_scratch));

        for bits in [4u32, 5, 6, 8] {
            let (wp, ws, wb, _, w_dq) =
                make_quant_weight(&device, bits, n, k, 0x7900 + (bits as u64) * 59 + n as u64);
            let make_lw = || match bits {
                4 => LinearWeight::Q4G64 {
                    packed: &wp,
                    scales: &ws,
                    biases: &wb,
                },
                5 => LinearWeight::Q5G64 {
                    packed: &wp,
                    scales: &ws,
                    biases: &wb,
                },
                6 => LinearWeight::Q6G64 {
                    packed: &wp,
                    scales: &ws,
                    biases: &wb,
                },
                8 => LinearWeight::Q8G64 {
                    packed: &wp,
                    scales: &ws,
                    biases: &wb,
                },
                _ => unreachable!(),
            };

            // Compute exact FP64 reference once for `[max_m, n]`.
            let mut ref_full = vec![0.0f32; max_m * n];
            for r in 0..max_m {
                let x_row = &x_quant_f32[r * k..(r + 1) * k];
                for c in 0..n {
                    let w_row = &w_dq[c * k..(c + 1) * k];
                    let mut acc = 0.0f64;
                    for j in 0..k {
                        acc += (x_row[j] as f64) * w_row[j];
                    }
                    ref_full[r * n + c] = acc as f32;
                }
            }

            for &m in &m_sweep {
                let ref_m = &ref_full[..m * n];
                let scale_max = ref_m.iter().fold(1.0f32, |a, &v| a.max(v.abs()));

                // 3a. `LinearInput::F32` parity across all `M in {2, 7, 8, 9, 14, 16, 17, 32, 35, 140}`.
                {
                    let x_sub = x_f32_buf.f32_rows(0, m, k).unwrap();
                    let f32_act = F32Act::new(x_sub, m, k).unwrap();
                    let out_b = device.buffer(m * n * 4).unwrap();
                    let enc = device.encode().unwrap();
                    encode_linear_typed(
                        &enc,
                        LinearParams::f32_out(m, n, k),
                        LinearInput::F32(f32_act),
                        make_lw(),
                        &out_b,
                        scratch,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got = read_f32(&out_b, m * n);
                    assert!(got.iter().all(|v| v.is_finite()));
                    let err = max_abs_diff(ref_m, &got);
                    assert!(
                        err / scale_max < 5e-3,
                        "Q{bits} F32 encode_linear_typed (M={m}, {n}x{k}) err={err}, scale={scale_max}"
                    );
                }

                // 3b. `LinearInput::RawF16` unpadded with `0x7E00` NaN tail rows `[m..256)`:
                //     - `M == 35` (`33..=128` cooperative `matmul_tensor_m64`) MUST reject unpadded
                //       `RawF16Act` before GPU dispatch, and succeed once zero-padded to 64 rows!
                //     - `M in {2, 7, 8, 9, 14, 16, 17, 32, 140}` MUST succeed on unpadded `RawF16Act`
                //       (both NaN-tailed 256-row buffer and exact `m * k * 2` byte slice) with zero NaNs!
                let (poisoned_256, _) = make_poisoned_f16(&x_quant_f32, m, k, 256);
                let unpadded_nan = RawF16Act::unpadded(poisoned_256.clone(), m, k).unwrap();
                let out_b = device.buffer(m * n * 4).unwrap();

                if m == 35 {
                    let enc_bad = device.encode().unwrap();
                    assert!(
                        encode_linear_typed(
                            &enc_bad,
                            LinearParams::f32_out(m, n, k),
                            LinearInput::RawF16(unpadded_nan),
                            make_lw(),
                            &out_b,
                            LinearScratch::default(),
                        )
                        .is_err(),
                        "Q{bits} cooperative matmul_tensor_m64 at M=35 must reject unpadded RawF16Act"
                    );
                    drop(enc_bad);

                    // Properly zero-padded `RawF16Act` (`zero_padded_rows = 64`) at `M = 35` succeeds!
                    let padded_buf = device.buffer(q4_tensor_padded_rows(m) * k * 2).unwrap();
                    let x_sub = x_f32_buf.f32_rows(0, m, k).unwrap();
                    let enc = device.encode().unwrap();
                    let padded_act =
                        encode_f32_to_f16_into(&enc, &x_sub, &padded_buf, m, k).unwrap();
                    encode_linear_typed(
                        &enc,
                        LinearParams::f32_out(m, n, k),
                        LinearInput::RawF16(padded_act),
                        make_lw(),
                        &out_b,
                        LinearScratch::default(),
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got = read_f32(&out_b, m * n);
                    assert!(got.iter().all(|v| v.is_finite()));
                    let err = max_abs_diff(ref_m, &got);
                    assert!(
                        err / scale_max < 5e-3,
                        "Q{bits} padded RawF16 M=35 ({n}x{k}) err={err}"
                    );
                } else {
                    let exact_view = poisoned_256.byte_slice(0, m * k * 2).unwrap();
                    let unpadded_exact = RawF16Act::unpadded(exact_view, m, k).unwrap();
                    for act in [unpadded_nan, unpadded_exact] {
                        let out_case = device.buffer(m * n * 4).unwrap();
                        let enc = device.encode().unwrap();
                        encode_linear_typed(
                            &enc,
                            LinearParams::f32_out(m, n, k),
                            LinearInput::RawF16(act),
                            make_lw(),
                            &out_case,
                            LinearScratch::default(),
                        )
                        .unwrap_or_else(|e| {
                            panic!("Q{bits} unpadded RawF16 M={m} ({n}x{k}) failed: {e}")
                        });
                        enc.finish().unwrap();
                        let got = read_f32(&out_case, m * n);
                        assert!(
                            got.iter().all(|v| v.is_finite()),
                            "Q{bits} RawF16 M={m} ({n}x{k}) read stale 0x7E00 NaN tail rows!"
                        );
                        let err = max_abs_diff(ref_m, &got);
                        assert!(
                            err / scale_max < 5e-3,
                            "Q{bits} RawF16 M={m} ({n}x{k}) err={err}, scale={scale_max}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn affine_g64_small_m_host_wrappers_reject_misaligned_views() {
    use metal::nn::moe::{
        encode_hc_up_gated_mix_q8_g64_m16_typed,
        encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into,
        encode_q8_matmul_sg_tensor_m16_sk8_part_typed, encode_q8_matmul_tensor_f16_fast_typed,
        HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
        Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
        Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL, Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
    };
    use metal::nn::{Device, GpuError, RawF16Act};

    let device = Device::open(&[
        Q8_MATMUL_SG_TENSOR_SK4_M16_KERNEL,
        Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
        HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
        Q8_MATMUL_GATE_UP_SWIGLU_SG_TENSOR_SK8_M16_TO_F16_KERNEL,
    ])
    .expect("open Metal device");

    let rows = 12usize;
    let out_features = 64usize;
    let in_features = 128usize;
    let x_bytes = rows * in_features * 2;
    let x_parent = device.buffer(x_bytes + 16).unwrap();
    let x_aligned = RawF16Act::unpadded(
        device.buffer_view(&x_parent, 0, x_bytes).unwrap(),
        rows,
        in_features,
    )
    .unwrap();
    let x_misaligned = RawF16Act::unpadded(
        device.buffer_view(&x_parent, 4, x_bytes).unwrap(),
        rows,
        in_features,
    )
    .unwrap();

    let packed_bytes = out_features * (in_features / 64) * 64;
    let packed_parent = device.buffer(packed_bytes + 16).unwrap();
    let packed_aligned = device.buffer_view(&packed_parent, 0, packed_bytes).unwrap();
    let packed_8b = device.buffer_view(&packed_parent, 8, packed_bytes).unwrap();
    let scales = device
        .buffer(out_features * (in_features / 64) * 2)
        .unwrap();
    let biases = device
        .buffer(out_features * (in_features / 64) * 2)
        .unwrap();
    let out_f32 = device.buffer(rows * out_features * 4).unwrap();
    let out_partials = device.buffer(8 * rows * out_features * 4).unwrap();
    let out_half = device.buffer(rows * out_features * 2).unwrap();

    // 1. encode_q8_matmul_tensor_f16_fast_typed: 8-byte packed and 4-byte x_half rejected.
    let enc = device.encode().unwrap();
    let err = encode_q8_matmul_tensor_f16_fast_typed(
        &enc,
        out_features,
        &x_aligned,
        &packed_8b,
        &scales,
        &biases,
        &out_f32,
    )
    .expect_err("8-byte-offset Q8 packed view must fail before dispatch");
    assert!(
        matches!(err, GpuError::Encode(ref msg) if msg.contains("16-byte aligned")),
        "expected 16-byte packed alignment error, got {err:?}"
    );
    let err = encode_q8_matmul_tensor_f16_fast_typed(
        &enc,
        out_features,
        &x_misaligned,
        &packed_aligned,
        &scales,
        &biases,
        &out_f32,
    )
    .expect_err("4-byte-offset x_half view must fail before dispatch");
    assert!(
        matches!(err, GpuError::Encode(ref msg) if msg.contains("8-byte aligned")),
        "expected 8-byte x_half alignment error, got {err:?}"
    );

    // 2. encode_q8_matmul_sg_tensor_m16_sk8_part_typed: 8-byte packed rejected.
    let err = encode_q8_matmul_sg_tensor_m16_sk8_part_typed(
        &enc,
        out_features,
        out_features,
        &x_aligned,
        &packed_8b,
        &scales,
        &biases,
        &out_partials,
    )
    .expect_err("8-byte-offset Q8 sk8_part packed view must fail");
    assert!(
        matches!(err, GpuError::Encode(ref msg) if msg.contains("16-byte aligned")),
        "expected 16-byte packed alignment error, got {err:?}"
    );

    // 3. encode_hc_up_gated_mix_q8_g64_m16_typed: 8-byte packed rejected.
    let hidden_size = 64usize;
    let lowrank = 128usize;
    let hc_packed_bytes = (4 * hidden_size) * (lowrank / 64) * 64;
    let hc_parent = device.buffer(hc_packed_bytes + 16).unwrap();
    let hc_packed_8b = device.buffer_view(&hc_parent, 8, hc_packed_bytes).unwrap();
    let hc_sb = device
        .buffer((4 * hidden_size) * (lowrank / 64) * 2)
        .unwrap();
    let normed = device.buffer(rows * 4 * hidden_size * 4).unwrap();
    let mixed_out = device.buffer(rows * hidden_size * 4).unwrap();
    let err = encode_hc_up_gated_mix_q8_g64_m16_typed(
        &enc,
        hidden_size,
        0.25,
        &x_aligned,
        &hc_packed_8b,
        &hc_sb,
        &hc_sb,
        &normed,
        &mixed_out,
        None,
    )
    .expect_err("8-byte-offset HC packed view must fail");
    assert!(
        matches!(err, GpuError::Encode(ref msg) if msg.contains("16-byte aligned")),
        "expected 16-byte packed alignment error, got {err:?}"
    );

    // 4. encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into: 8-byte up_packed rejected.
    let err = encode_q8_matmul_gate_up_swiglu_sg_tensor_sk8_m16_to_f16_into(
        &enc,
        out_features,
        &x_aligned,
        &packed_aligned,
        &scales,
        &biases,
        &packed_8b,
        &scales,
        &biases,
        &out_half,
    )
    .expect_err("8-byte-offset SwiGLU up_packed view must fail");
    assert!(
        matches!(err, GpuError::Encode(ref msg) if msg.contains("16-byte aligned")),
        "expected 16-byte up_packed alignment error, got {err:?}"
    );
    drop(enc);
}

#[test]
#[ignore]
fn bench_batched_tree_gdn_and_r8_tree_qsa_apple10() {
    use metal::nn::gated_hc::{
        block_sparse_split_meta_bytes, block_sparse_split_partial_bytes,
        block_sparse_tree_r8_partial_bytes, encode_block_sparse_gqa_tree_buf_direct,
        encode_block_sparse_gqa_tree_direct, encode_gdn_deferred_prep_tree_f32_batched8,
        encode_gdn_step_tree_wy_deferred_batched8, gdn_deferred_slab_bytes,
        required_gated_hc_kernels, BlockSparseGqaDirectShape, GdnDeferredLaneArg,
        GdnDeferredTreeLaneArg,
    };
    use metal::nn::loop_ops::{encode_copy_f32, COPY_F32_KERNEL, COPY_VEC4_F32_KERNEL};
    use metal::nn::state_codec::{
        state_codec_i8_b32_layer_bytes, state_codec_i8_b32_scales_offset, STATE_CODEC_KERNELS,
    };
    use metal::nn::{
        encode_conv1d_silu_tree_deferred, encode_gdn_step_tree_deferred,
        encode_normalize_qk_warp_any_rows, GdnTreeDeferredShape, GDN_TREE_KERNELS,
        NORMALIZE_QK_WARP_KERNEL,
    };
    use std::time::Instant;

    let mut kernels = required_gated_hc_kernels();
    kernels.extend_from_slice(GDN_TREE_KERNELS);
    kernels.extend_from_slice(STATE_CODEC_KERNELS);
    for k in [
        "gdn_gates",
        "normalize_qk",
        NORMALIZE_QK_WARP_KERNEL,
        COPY_F32_KERNEL,
        COPY_VEC4_F32_KERNEL,
    ] {
        if !kernels.contains(&k) {
            kernels.push(k);
        }
    }
    let device = Device::open(&kernels).expect("open Metal device");

    // 1. 30-layer c=2 (2 x 8 tree rows) GDN tree verify: old SLOW PATH vs batched tree WY.
    {
        let layers = 30usize;
        let hk = 16usize;
        let hv = 32usize;
        let dk = 128usize;
        let dv = 128usize;
        let key_total = hk * dk;
        let val_total = hv * dv;
        let conv_dim = 2 * key_total + val_total;
        let rows_per_lane = 8usize;
        let total_rows = 2 * rows_per_lane;
        let cap_rows = 16usize;
        let slab_bytes = gdn_deferred_slab_bytes(cap_rows, conv_dim, hv);
        let state_bytes = hv * dv * dk * 4;

        let qkv = device.buffer(total_rows * conv_dim * 4).unwrap();
        let a_b = device.buffer(total_rows * hv * 4).unwrap();
        let b_b = device.buffer(total_rows * hv * 4).unwrap();
        let cw = device.buffer(conv_dim * 4 * 2).unwrap();
        let alog = device.buffer(hv * 4).unwrap();
        let dt = device.buffer(hv * 4).unwrap();
        let conv_out = device.buffer(total_rows * conv_dim * 4).unwrap();
        let g_buf = device.buffer(total_rows * hv * 4).unwrap();
        let beta_buf = device.buffer(total_rows * hv * 4).unwrap();
        let delta_out = device.buffer(total_rows * val_total * 4).unwrap();

        let parents: [i32; 8] = [-1, 0, 1, 0, 3, 2, 4, 5];
        let conv_idx: Vec<i32> = (0..8).flat_map(|i| [0i32, 1, 2, 3 + i]).collect();
        let par_b = device.buffer_from_bytes(&i32_bytes(&parents)).unwrap();
        let cidx_b = device.buffer_from_bytes(&i32_bytes(&conv_idx)).unwrap();

        // Distinct per-layer states for both lanes so SLC is realistic across 30 layers.
        let cs0: Vec<Buffer> = (0..layers)
            .map(|_| device.buffer(3 * conv_dim * 4).unwrap())
            .collect();
        let cs1: Vec<Buffer> = (0..layers)
            .map(|_| device.buffer(3 * conv_dim * 4).unwrap())
            .collect();
        let st0: Vec<Buffer> = (0..layers)
            .map(|_| device.buffer(state_bytes).unwrap())
            .collect();
        let st1: Vec<Buffer> = (0..layers)
            .map(|_| device.buffer(state_bytes).unwrap())
            .collect();
        let sl0: Vec<Buffer> = (0..layers)
            .map(|_| device.buffer(slab_bytes).unwrap())
            .collect();
        let sl1: Vec<Buffer> = (0..layers)
            .map(|_| device.buffer(slab_bytes).unwrap())
            .collect();

        let slot_bytes = slab_bytes / 2;
        let run_old = || {
            let enc = device.encode().unwrap();
            for l in 0..layers {
                enc.bind(0, &a_b);
                enc.bind(1, &b_b);
                enc.bind(2, &alog);
                enc.bind(3, &dt);
                enc.bind(4, &g_buf);
                enc.bind(5, &beta_buf);
                enc.set_u32x2(6, [total_rows as u32, hv as u32]);
                enc.dispatch("gdn_gates", total_rows * hv, 1, 1).unwrap();
                for (lane, (cs, st, sl)) in
                    [(&cs0[l], &st0[l], &sl0[l]), (&cs1[l], &st1[l], &sl1[l])]
                        .into_iter()
                        .enumerate()
                {
                    let roff = lane * rows_per_lane;
                    let qkv_src = qkv
                        .byte_slice(roff * conv_dim * 4, rows_per_lane * conv_dim * 4)
                        .unwrap();
                    let conv_v = conv_out
                        .byte_slice(roff * conv_dim * 4, rows_per_lane * conv_dim * 4)
                        .unwrap();
                    let g_v = g_buf
                        .byte_slice(roff * hv * 4, rows_per_lane * hv * 4)
                        .unwrap();
                    let beta_v = beta_buf
                        .byte_slice(roff * hv * 4, rows_per_lane * hv * 4)
                        .unwrap();
                    let d_v = delta_out
                        .byte_slice(roff * val_total * 4, rows_per_lane * val_total * 4)
                        .unwrap();
                    let pq_cur = sl.byte_slice(0, cap_rows * conv_dim * 4).unwrap();
                    let pc_cur = sl
                        .byte_slice(cap_rows * conv_dim * 4, cap_rows * conv_dim * 4)
                        .unwrap();
                    let pg_cur = sl
                        .byte_slice(2 * cap_rows * conv_dim * 4, cap_rows * hv * 4)
                        .unwrap();
                    let pb_cur = sl
                        .byte_slice(
                            2 * cap_rows * conv_dim * 4 + cap_rows * hv * 4,
                            cap_rows * hv * 4,
                        )
                        .unwrap();
                    let pq_nxt = sl
                        .byte_slice(slot_bytes, rows_per_lane * conv_dim * 4)
                        .unwrap();
                    let pc_nxt = sl
                        .byte_slice(
                            slot_bytes + cap_rows * conv_dim * 4,
                            rows_per_lane * conv_dim * 4,
                        )
                        .unwrap();
                    let pg_nxt = sl
                        .byte_slice(
                            slot_bytes + 2 * cap_rows * conv_dim * 4,
                            rows_per_lane * hv * 4,
                        )
                        .unwrap();
                    let pb_nxt = sl
                        .byte_slice(
                            slot_bytes + 2 * cap_rows * conv_dim * 4 + cap_rows * hv * 4,
                            rows_per_lane * hv * 4,
                        )
                        .unwrap();
                    encode_copy_f32(&enc, &qkv_src, &pq_nxt, rows_per_lane * conv_dim).unwrap();
                    encode_conv1d_silu_tree_deferred(
                        &enc,
                        3,
                        rows_per_lane,
                        conv_dim,
                        &pq_cur,
                        &qkv_src,
                        &cw,
                        &cidx_b,
                        &conv_v,
                        cs,
                    )
                    .unwrap();
                    if !encode_normalize_qk_warp_any_rows(
                        &enc,
                        &conv_v,
                        rows_per_lane,
                        hk,
                        dk,
                        conv_dim,
                        key_total,
                    )
                    .unwrap()
                    {
                        enc.bind(0, &conv_v);
                        enc.bind_at(1, &conv_v, key_total * 4);
                        enc.set_u32x4(
                            2,
                            [rows_per_lane as u32, hk as u32, dk as u32, conv_dim as u32],
                        );
                        enc.set_f32x2(3, [(dk as f32).powf(-0.5), 1e-6]);
                        enc.dispatch("normalize_qk", rows_per_lane, hk, 1).unwrap();
                    }
                    encode_copy_f32(&enc, &conv_v, &pc_nxt, rows_per_lane * conv_dim).unwrap();
                    encode_copy_f32(&enc, &g_v, &pg_nxt, rows_per_lane * hv).unwrap();
                    encode_copy_f32(&enc, &beta_v, &pb_nxt, rows_per_lane * hv).unwrap();
                    let ts = GdnTreeDeferredShape::new(3, rows_per_lane, hv, dv, dk, hk, key_total)
                        .unwrap();
                    encode_gdn_step_tree_deferred(
                        &enc, ts, &pc_cur, &pg_cur, &pb_cur, &conv_v, &g_v, &beta_v, &par_b, st,
                        &d_v,
                    )
                    .unwrap();
                }
            }
            enc.finish().unwrap();
        };

        let run_new = || {
            let enc = device.encode().unwrap();
            for l in 0..layers {
                let lanes = [
                    GdnDeferredTreeLaneArg {
                        lane: GdnDeferredLaneArg {
                            row_offset: 0,
                            tokens: rows_per_lane,
                            pending_tokens: 3,
                            cap_rows,
                            cur_slot: 0,
                            conv_state: &cs0[l],
                            recurrent_state: &st0[l],
                            pending_slab: &sl0[l],
                        },
                        conv_idx: Some(&cidx_b),
                        parents: Some(&par_b),
                    },
                    GdnDeferredTreeLaneArg {
                        lane: GdnDeferredLaneArg {
                            row_offset: rows_per_lane,
                            tokens: rows_per_lane,
                            pending_tokens: 3,
                            cap_rows,
                            cur_slot: 0,
                            conv_state: &cs1[l],
                            recurrent_state: &st1[l],
                            pending_slab: &sl1[l],
                        },
                        conv_idx: Some(&cidx_b),
                        parents: Some(&par_b),
                    },
                ];
                encode_gdn_deferred_prep_tree_f32_batched8(
                    &enc, &lanes, total_rows, conv_dim, hv, hk, dk, &qkv, &a_b, &b_b, &cw, &alog,
                    &dt,
                )
                .unwrap();
                encode_gdn_step_tree_wy_deferred_batched8(
                    &enc, &lanes, total_rows, hv, dv, dk, hk, &delta_out,
                )
                .unwrap();
            }
            enc.finish().unwrap();
        };

        for _ in 0..5 {
            run_old();
            run_new();
        }
        let iters = 20;
        let t0 = Instant::now();
        for _ in 0..iters {
            run_old();
        }
        let old_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let t1 = Instant::now();
        for _ in 0..iters {
            run_new();
        }
        let new_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        eprintln!(
            "[BENCH 30L c=2 GDN Tree Verify (2x8 rows)] old_slow={old_ms:.3} ms (450 dispatches) | batched_tree_wy={new_ms:.3} ms (60 dispatches) | speedup={:.2}x",
            old_ms / new_ms
        );
    }

    // 2. 10-layer c=2 (2 distinct lanes x 8 tree rows, topk=512, Int8 & BF16) QSA tree verify:
    //    M_tok=1 vs r8 tile-union (plus cold-DRAM 64K distinct-lane KV and phase breakdown).
    {
        let layers = 10usize;
        let nq = 16usize;
        let nkv = 2usize;
        let hd = 256usize;
        let kv_dim = nkv * hd;
        let bs = 4usize;
        let topk = 512usize;
        let tokens = 8usize;
        let tree_base = 32_760usize;
        let cache_len = tree_base + tokens;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let masks: [u32; 8] = [
            0b1, 0b11, 0b101, 0b1011, 0b10101, 0b101011, 0b1000011, 0b10010101,
        ];
        let masks_bytes: Vec<u8> = masks.iter().flat_map(|v| v.to_le_bytes()).collect();

        let q = device.buffer(tokens * nq * hd * 4).unwrap();
        let out = device.buffer(tokens * nq * hd * 4).unwrap();
        let mut blks = Vec::with_capacity(tokens * topk);
        // 94% shared prefix blocks across the 8 tree tokens (realistic DFlash2 tree overlap:
        // ~480 shared + 32 divergent * 8 = ~736 unioned blocks).
        for t in 0..tokens {
            for s in 0..topk {
                let b = if s < 480 { s * 15 } else { s * 15 + t };
                blks.push(b as i32);
            }
        }
        let blk_b = device.buffer_from_bytes(&i32_bytes(&blks)).unwrap();
        let qe_b = device
            .buffer_from_bytes(&i32_bytes(&vec![cache_len as i32; tokens]))
            .unwrap();
        let mask_b = device.buffer_from_bytes(&masks_bytes).unwrap();

        let bf16_rb = kv_dim * 2;
        let i8_sc = state_codec_i8_b32_scales_offset(kv_dim);
        let i8_rb = state_codec_i8_b32_layer_bytes(kv_dim).next_multiple_of(16);
        // 2 distinct lanes x 10 layers = 20 distinct KV caches (> 48 MiB SLC -> realistic DRAM traffic).
        let k_bf16: Vec<Buffer> = (0..layers * 2)
            .map(|_| device.buffer(cache_len * bf16_rb).unwrap())
            .collect();
        let v_bf16: Vec<Buffer> = (0..layers * 2)
            .map(|_| device.buffer(cache_len * bf16_rb).unwrap())
            .collect();
        let k_i8: Vec<Buffer> = (0..layers * 2)
            .map(|_| device.buffer(cache_len * i8_rb).unwrap())
            .collect();
        let v_i8: Vec<Buffer> = (0..layers * 2)
            .map(|_| device.buffer(cache_len * i8_rb).unwrap())
            .collect();

        let max_slots = 128 * nq * 16;
        let meta = device
            .buffer(block_sparse_split_meta_bytes(max_slots))
            .unwrap();

        for (fmt, row_b, sc_off, kbs, vbs) in [
            (KvFormat::Int8, i8_rb, i8_sc, &k_i8, &v_i8),
            (KvFormat::Bf16, bf16_rb, 0usize, &k_bf16, &v_bf16),
        ] {
            let shape = BlockSparseGqaDirectShape::new(
                tokens, nq, nkv, hd, topk, bs, cache_len, fmt, row_b, sc_off, scale,
            )
            .unwrap();
            let partial_bytes = block_sparse_tree_r8_partial_bytes(shape, 16)
                .max(block_sparse_split_partial_bytes(max_slots, hd));
            let partial = device.buffer(partial_bytes).unwrap();

            let run_m1 = || {
                let enc = device.encode().unwrap();
                for idx in 0..layers * 2 {
                    encode_block_sparse_gqa_tree_direct(
                        &enc, shape, tree_base, &masks, &q, &kbs[idx], &vbs[idx], &blk_b, &qe_b,
                        &out, &partial, &meta, max_slots,
                    )
                    .unwrap();
                }
                enc.finish().unwrap();
            };
            let run_r8_splits = |forced_splits: Option<usize>| {
                let enc = device.encode().unwrap();
                for idx in 0..layers * 2 {
                    if let Some(s) = forced_splits {
                        metal::nn::gated_hc::encode_block_sparse_gqa_tree_buf_tensor_r8(
                            &enc, shape, tree_base, &mask_b, 0, &q, &kbs[idx], &vbs[idx], &blk_b,
                            &qe_b, &out, &partial, &meta, s,
                        )
                        .unwrap();
                    } else {
                        encode_block_sparse_gqa_tree_buf_direct(
                            &enc, shape, tree_base, &mask_b, 0, &q, &kbs[idx], &vbs[idx], &blk_b,
                            &qe_b, &out, &partial, &meta, max_slots,
                        )
                        .unwrap();
                    }
                }
                enc.finish().unwrap();
            };
            // Measure pre-pass only (q_bf16_r8 + tile_list_r8) across 20 calls:
            let run_prepass = || {
                let enc = device.encode().unwrap();
                let (q_off, l_off, c_off, l_stride, _) =
                    metal::nn::gated_hc::block_sparse_tree_r8_workspace_layout(shape, 16);
                let mut qp = [0u8; 20];
                qp[0..4].copy_from_slice(&(tokens as u32).to_le_bytes());
                qp[4..8].copy_from_slice(&(nq as u32).to_le_bytes());
                qp[8..12].copy_from_slice(&(nkv as u32).to_le_bytes());
                qp[12..16].copy_from_slice(&(hd as u32).to_le_bytes());
                qp[16..20].copy_from_slice(&1u32.to_le_bytes());
                let mut lp = [0u8; 24];
                lp[0..4].copy_from_slice(&(tokens as u32).to_le_bytes());
                lp[4..8].copy_from_slice(&(topk as u32).to_le_bytes());
                lp[8..12].copy_from_slice(&(bs as u32).to_le_bytes());
                lp[12..16].copy_from_slice(&(cache_len as u32).to_le_bytes());
                lp[16..20].copy_from_slice(&(l_stride as u32).to_le_bytes());
                lp[20..24].copy_from_slice(&((tree_base + 1) as u32).to_le_bytes());
                for _ in 0..layers * 2 {
                    enc.bind(0, &q);
                    enc.bind_at(1, &partial, q_off);
                    enc.set_bytes(2, &qp);
                    enc.dispatch_threadgroups("block_sparse_q_bf16_r8", nkv, 1, 256)
                        .unwrap();
                    enc.bind(0, &blk_b);
                    enc.bind(1, &qe_b);
                    enc.bind_at(2, &partial, l_off);
                    enc.bind_at(3, &partial, c_off);
                    enc.set_bytes(4, &lp);
                    enc.dispatch_threadgroups("block_sparse_tile_list_r8", 1, 1, 256)
                        .unwrap();
                }
                enc.finish().unwrap();
            };
            for _ in 0..3 {
                run_m1();
                run_r8_splits(None);
                run_prepass();
            }
            let iters = 15;
            let t0 = Instant::now();
            for _ in 0..iters {
                run_m1();
            }
            let m1_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let t1 = Instant::now();
            for _ in 0..iters {
                run_r8_splits(None);
            }
            let r8_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let t2 = Instant::now();
            for _ in 0..iters {
                run_prepass();
            }
            let pre_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let t3 = Instant::now();
            for _ in 0..iters {
                run_r8_splits(Some(20));
            }
            let r8_s20_ms = t3.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            eprintln!(
                "[BENCH 10L c=2 QSA Tree Verify ({fmt:?}, 2 distinct lanes x 8 rows, 32K KV, topk=512)] m1={m1_ms:.3} ms | r8(auto)={r8_ms:.3} ms | r8(s20)={r8_s20_ms:.3} ms | prepass(q+list)={pre_ms:.3} ms"
            );
        }
    }
}

#[test]
fn test_hc_q8_g64_r1_fused_kernels() {
    let device = match Device::open(&required_gated_hc_kernels()) {
        Ok(d) => d,
        Err(_) => return,
    };

    let pack_q8_bytes = |codes: &[u8]| -> Vec<u8> { codes.to_vec() };

    let run_down_case = |lowrank: usize,
                         inject_rows: usize,
                         in_features: usize,
                         separate_bf16: bool,
                         seed: u64| {
        let total_out = lowrank + inject_rows;
        let q8_rows = if separate_bf16 { lowrank } else { total_out };
        let groups = in_features / 64;
        let inv_scale = 0.25f32;
        let normed_x = det_vec(in_features, seed);
        let codes: Vec<u8> = (0..q8_rows * in_features)
            .map(|i| ((i.wrapping_mul(37 + seed as usize).wrapping_add(11)) & 0xFF) as u8)
            .collect();
        let scales_u16: Vec<u16> = det_vec(q8_rows * groups, seed + 1)
            .into_iter()
            .map(|v| f32_to_bf16(0.002 * v.abs() + 0.0005))
            .collect();
        let biases_u16: Vec<u16> = det_vec(q8_rows * groups, seed + 2)
            .into_iter()
            .map(|v| f32_to_bf16(0.01 * v))
            .collect();
        let inj_bf16_u16: Vec<u16> = if separate_bf16 {
            det_vec(inject_rows * in_features, seed + 3)
                .into_iter()
                .map(|v| f32_to_bf16(0.05 * v))
                .collect()
        } else {
            Vec::new()
        };

        let mut cpu_down = vec![0.0f32; lowrank];
        let mut cpu_inj = vec![0.0f32; inject_rows];
        for r in 0..total_out {
            let mut dot = 0.0f64;
            if separate_bf16 && r >= lowrank {
                let ir = r - lowrank;
                for k in 0..in_features {
                    let wv = bf16_to_f64(inj_bf16_u16[ir * in_features + k]);
                    dot += wv * (normed_x[k] as f64);
                }
            } else {
                for g in 0..groups {
                    let sc = bf16_to_f64(scales_u16[r * groups + g]);
                    let bi = bf16_to_f64(biases_u16[r * groups + g]);
                    for j in 0..64 {
                        let q = f64::from(codes[r * in_features + g * 64 + j]);
                        dot += (q * sc + bi) * (normed_x[g * 64 + j] as f64);
                    }
                }
            }
            let v = dot * (inv_scale as f64);
            if r < lowrank {
                cpu_down[r] = (v / (1.0 + (-v).exp())) as f32;
            } else {
                cpu_inj[r - lowrank] = (2.0 / (1.0 + (-v).exp())) as f32;
            }
        }

        let s_bytes: Vec<u8> = scales_u16.iter().flat_map(|s| s.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = biases_u16.iter().flat_map(|b| b.to_le_bytes()).collect();
        let inj_w_buf = separate_bf16.then(|| {
            let bytes: Vec<u8> = inj_bf16_u16.iter().flat_map(|w| w.to_le_bytes()).collect();
            device.buffer_from_bytes(&bytes).unwrap()
        });

        let nx_b = device.buffer_from_bytes(&f32_bytes(&normed_x)).unwrap();
        let wp_b = device.buffer_from_bytes(&pack_q8_bytes(&codes)).unwrap();
        let ws_b = device.buffer_from_bytes(&s_bytes).unwrap();
        let wb_b = device.buffer_from_bytes(&b_bytes).unwrap();
        let down_b = device.buffer(lowrank * 4).unwrap();
        let inj_b = (inject_rows > 0).then(|| device.buffer(inject_rows * 4).unwrap());

        let enc = device.encode().unwrap();
        encode_hc_down_inject_q8_g64_r1(
            &enc,
            lowrank,
            inject_rows,
            in_features,
            inv_scale,
            &nx_b,
            &wp_b,
            &ws_b,
            &wb_b,
            inj_w_buf.as_ref(),
            &down_b,
            inj_b.as_ref(),
        )
        .unwrap();
        enc.finish().unwrap();

        let got_down = read_f32(&down_b, lowrank);
        let down_diff = max_abs_diff(&got_down, &cpu_down);
        assert!(
            down_diff < 5e-4,
            "hc_down_inject_q8_g64_r1(L={lowrank},I={inject_rows},K={in_features},sep={separate_bf16}).down max_abs={down_diff}"
        );
        if let Some(ib) = inj_b {
            let got_inj = read_f32(&ib, inject_rows);
            let inj_diff = max_abs_diff(&got_inj, &cpu_inj);
            assert!(
                inj_diff < 5e-4,
                "hc_down_inject_q8_g64_r1(L={lowrank},I={inject_rows},K={in_features},sep={separate_bf16}).inject max_abs={inj_diff}"
            );
        }
    };

    // Folded (`total_groups >= 4`), Separate aligned (`lowrank % 4 == 0`),
    // Separate mixed-TG boundary (`lowrank = 5`), MixOnly (`inject_rows = 0`),
    // and small `< 4` groups fallback (`in_features = 128`).
    run_down_case(64, 4, 2048, false, 9501);
    run_down_case(64, 4, 2048, true, 9511);
    run_down_case(5, 4, 512, true, 9521);
    run_down_case(64, 0, 1024, false, 9531);
    run_down_case(7, 4, 128, true, 9541);
    run_down_case(7, 4, 128, false, 9551);

    // Negative controls for `encode_hc_down_inject_q8_g64_r1`.
    {
        let nx_b = device.buffer(256 * 4).unwrap();
        let wp_b = device.buffer(64 * 256).unwrap();
        let ws_b = device.buffer(64 * 4 * 2).unwrap();
        let wb_b = device.buffer(64 * 4 * 2).unwrap();
        let down_b = device.buffer(64 * 4).unwrap();
        let unaligned_nx = device.buffer_view(&nx_b, 4, 255 * 4).unwrap();
        let enc = device.encode().unwrap();
        assert!(encode_hc_down_inject_q8_g64_r1(
            &enc,
            64,
            0,
            256,
            0.25,
            &unaligned_nx,
            &wp_b,
            &ws_b,
            &wb_b,
            None,
            &down_b,
            None,
        )
        .is_err());
        assert!(encode_hc_down_inject_q8_g64_r1(
            &enc,
            64,
            0,
            256,
            0.25,
            &nx_b,
            &wp_b,
            &ws_b,
            &wb_b,
            Some(&ws_b),
            &down_b,
            None,
        )
        .is_err());
        assert!(encode_hc_down_inject_q8_g64_r1(
            &enc, 64, 4, 256, 0.25, &nx_b, &wp_b, &ws_b, &wb_b, None, &down_b, None,
        )
        .is_err());
    }

    // `hc_up_gated_mix_q8_g64_r1_f32`: test both `num_streams == 4` fast path and `num_streams == 3` general path.
    for &(num_streams, hidden, lowrank, seed) in
        &[(4usize, 513usize, 64usize, 9601u64), (3, 129, 128, 9611)]
    {
        let out_rows = num_streams * hidden;
        let groups = lowrank / 64;
        let down_act = det_vec(lowrank, seed);
        let normed = det_vec(out_rows, seed + 1);
        let codes: Vec<u8> = (0..out_rows * lowrank)
            .map(|i| ((i.wrapping_mul(53 + seed as usize).wrapping_add(7)) & 0xFF) as u8)
            .collect();
        let scales_u16: Vec<u16> = det_vec(out_rows * groups, seed + 2)
            .into_iter()
            .map(|v| f32_to_bf16(0.002 * v.abs() + 0.0005))
            .collect();
        let biases_u16: Vec<u16> = det_vec(out_rows * groups, seed + 3)
            .into_iter()
            .map(|v| f32_to_bf16(0.01 * v))
            .collect();

        let mut cpu_out = vec![0.0f32; hidden];
        let inv_streams = 1.0f64 / (num_streams as f64);
        for (d, slot) in cpu_out.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for s in 0..num_streams {
                let row = s * hidden + d;
                let mut dot = 0.0f64;
                for g in 0..groups {
                    let sc = bf16_to_f64(scales_u16[row * groups + g]);
                    let bi = bf16_to_f64(biases_u16[row * groups + g]);
                    for j in 0..64 {
                        let q = f64::from(codes[row * lowrank + g * 64 + j]);
                        dot += (q * sc + bi) * (down_act[g * 64 + j] as f64);
                    }
                }
                let gate = 1.0 / (1.0 + (-dot).exp());
                acc += gate * (normed[row] as f64);
            }
            *slot = (acc * inv_streams) as f32;
        }

        let s_bytes: Vec<u8> = scales_u16.iter().flat_map(|s| s.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = biases_u16.iter().flat_map(|b| b.to_le_bytes()).collect();
        let da_b = device.buffer_from_bytes(&f32_bytes(&down_act)).unwrap();
        let nm_b = device.buffer_from_bytes(&f32_bytes(&normed)).unwrap();
        let wp_b = device.buffer_from_bytes(&pack_q8_bytes(&codes)).unwrap();
        let ws_b = device.buffer_from_bytes(&s_bytes).unwrap();
        let wb_b = device.buffer_from_bytes(&b_bytes).unwrap();
        let out_b = device.buffer(hidden * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_hc_up_gated_mix_q8_g64_r1(
            &enc,
            HcUpGatedMixQ8Shape::new(num_streams, hidden, lowrank).unwrap(),
            &da_b,
            &nm_b,
            &wp_b,
            &ws_b,
            &wb_b,
            &out_b,
        )
        .unwrap();
        enc.finish().unwrap();

        let got = read_f32(&out_b, hidden);
        let diff = max_abs_diff(&got, &cpu_out);
        assert!(
            diff < 5e-4,
            "hc_up_gated_mix_q8_g64_r1(S={num_streams},H={hidden},L={lowrank}) max_abs={diff}"
        );
    }
}

#[test]
fn hc_inject_scale_add_rmsnorm_f32_wide_hidden_parity() {
    let kernel = metal::nn::gated_hc::HC_INJECT_SCALE_ADD_RMSNORM_KERNEL;
    let kernels = [
        metal::nn::gated_hc::HC_INJECT_SCALE_ADD_KERNEL,
        metal::nn::gated_hc::GROUPED_RMSNORM_KERNEL,
        kernel,
    ];
    let device = Device::open(&kernels).expect("open Metal device for hc_inject_scale_add_rmsnorm");
    let max_tg = device
        .max_threads_per_threadgroup(kernel)
        .expect("hc_inject_scale_add_rmsnorm_f32 PSO missing");
    let sram = device
        .kernel_static_threadgroup_memory_length(kernel)
        .expect("hc_inject_scale_add_rmsnorm_f32 static TG memory missing");
    println!("[gated_hc] {kernel}: max_threads_per_threadgroup={max_tg}, static_tg_mem={sram} B");
    assert!(
        max_tg >= 256,
        "{kernel} occupancy regression: max_threads_per_threadgroup={max_tg} < 256"
    );

    let tokens = 4usize;
    let hc_count = 4usize;
    let eps = 1e-6f32;

    // Exercise register-cached fast path (`hidden_size <= 4096`, including 2560 and 4096)
    // and the scalar fallback (`hidden_size = 4100 > 4096`) across FP32 and BF16-row branches.
    for (idx, &hidden) in [2048usize, 2560, 4096, 4100].iter().enumerate() {
        let seed = 9500 + (idx as u64) * 100;
        let hc_hidden = hc_count * hidden;
        let hyper_in = det_vec(tokens * hc_hidden, seed);
        let branch_f32 = det_vec(tokens * hidden, seed + 1);
        let inj_w = det_vec(tokens * hc_count, seed + 2);
        let norm_w: Vec<f32> = det_vec(hc_hidden, seed + 3)
            .into_iter()
            .map(|v| 1.0 + 0.1 * v)
            .collect();

        let hyper_in_b = device.buffer_from_bytes(&f32_bytes(&hyper_in)).unwrap();
        let branch_b = device.buffer_from_bytes(&f32_bytes(&branch_f32)).unwrap();
        let inj_w_b = device.buffer_from_bytes(&f32_bytes(&inj_w)).unwrap();
        let norm_w_b = device.buffer_from_bytes(&f32_bytes(&norm_w)).unwrap();
        let hyper_ref = device.buffer(tokens * hc_hidden * 4).unwrap();
        let norm_ref = device.buffer(tokens * hc_hidden * 4).unwrap();
        let hyper_fused = device.buffer(tokens * hc_hidden * 4).unwrap();
        let norm_fused = device.buffer(tokens * hc_hidden * 4).unwrap();

        let enc = device.encode().unwrap();
        encode_hc_inject_scale_add(
            &enc,
            HcGatedMixShape::new(tokens, hc_count, hidden).unwrap(),
            &hyper_in_b,
            &branch_b,
            &inj_w_b,
            &hyper_ref,
        )
        .unwrap();
        encode_grouped_rmsnorm(
            &enc,
            GroupedRmsNormShape::new(tokens, hc_count, hidden, eps).unwrap(),
            &hyper_ref,
            &norm_w_b,
            &norm_ref,
        )
        .unwrap();
        encode_hc_inject_scale_add_rmsnorm(
            &enc,
            HcInjectRmsNormShape::new(tokens, hc_count, hidden, eps).unwrap(),
            &hyper_in_b,
            &branch_b,
            &inj_w_b,
            &norm_w_b,
            &hyper_fused,
            &norm_fused,
        )
        .unwrap();
        enc.finish().unwrap();

        let diff_hyper = max_abs_diff(
            &read_f32(&hyper_ref, tokens * hc_hidden),
            &read_f32(&hyper_fused, tokens * hc_hidden),
        );
        let diff_norm = max_abs_diff(
            &read_f32(&norm_ref, tokens * hc_hidden),
            &read_f32(&norm_fused, tokens * hc_hidden),
        );
        assert!(
            diff_hyper < 1e-6,
            "hc_inject_rmsnorm f32(H={hidden}) hyper diff {diff_hyper}"
        );
        assert!(
            diff_norm < 5e-6,
            "hc_inject_rmsnorm f32(H={hidden}) norm diff {diff_norm}"
        );

        // Also verify `branch_bf16_rows = 9` (specialized 9-row fast path) and `3` (generic loop)
        // at `tokens == 1`.
        for &bf16_rows in &[9usize, 3usize] {
            let b16_u16: Vec<u16> = det_vec(bf16_rows * hidden, seed + 20 + bf16_rows as u64)
                .into_iter()
                .map(f32_to_bf16)
                .collect();
            let b16_bytes: Vec<u8> = b16_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut b_sum_f32 = vec![0.0f32; hidden];
            for r in 0..bf16_rows {
                for d in 0..hidden {
                    b_sum_f32[d] += f32::from_bits(u32::from(b16_u16[r * hidden + d]) << 16);
                }
            }

            let h1_in = device
                .buffer_from_bytes(&f32_bytes(&hyper_in[..hc_hidden]))
                .unwrap();
            let b1_f32 = device.buffer_from_bytes(&f32_bytes(&b_sum_f32)).unwrap();
            let b1_bf16 = device.buffer_from_bytes(&b16_bytes).unwrap();
            let w1_b = device
                .buffer_from_bytes(&f32_bytes(&inj_w[..hc_count]))
                .unwrap();
            let h1_ref = device.buffer(hc_hidden * 4).unwrap();
            let n1_ref = device.buffer(hc_hidden * 4).unwrap();
            let h1_got = device.buffer(hc_hidden * 4).unwrap();
            let n1_got = device.buffer(hc_hidden * 4).unwrap();

            let enc = device.encode().unwrap();
            encode_hc_inject_scale_add_rmsnorm(
                &enc,
                HcInjectRmsNormShape::new(1, hc_count, hidden, eps).unwrap(),
                &h1_in,
                &b1_f32,
                &w1_b,
                &norm_w_b,
                &h1_ref,
                &n1_ref,
            )
            .unwrap();
            encode_hc_inject_scale_add_rmsnorm_bf16_rows(
                &enc,
                HcInjectRmsNormShape::new(1, hc_count, hidden, eps).unwrap(),
                bf16_rows,
                &h1_in,
                &b1_bf16,
                &w1_b,
                &norm_w_b,
                &h1_got,
                &n1_got,
            )
            .unwrap();
            enc.finish().unwrap();

            let diff_h = max_abs_diff(&read_f32(&h1_ref, hc_hidden), &read_f32(&h1_got, hc_hidden));
            let diff_n = max_abs_diff(&read_f32(&n1_ref, hc_hidden), &read_f32(&n1_got, hc_hidden));
            assert!(
                diff_h < 2e-6,
                "hc_inject_rmsnorm bf16_rows={bf16_rows}(H={hidden}) hyper diff {diff_h}"
            );
            assert!(
                diff_n < 5e-6,
                "hc_inject_rmsnorm bf16_rows={bf16_rows}(H={hidden}) norm diff {diff_n}"
            );
        }
    }
}
